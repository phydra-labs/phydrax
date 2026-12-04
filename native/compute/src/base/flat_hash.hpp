//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Deterministic open-addressed hash map and set with linear probing and
// backward-shift deletion (no tombstones) and zero external dependencies.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace phx::compute {

inline std::size_t flat_hash_mix64(std::uint64_t x) noexcept {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return static_cast<std::size_t>(x);
}

inline std::size_t flat_hash_combine(std::size_t seed, std::size_t value) noexcept {
  const std::uint64_t mixed =
      static_cast<std::uint64_t>(seed) ^
      (static_cast<std::uint64_t>(value) + 0x9e3779b97f4a7c15ULL +
       (static_cast<std::uint64_t>(seed) << 6) + (static_cast<std::uint64_t>(seed) >> 2));
  return flat_hash_mix64(mixed);
}

template <class T, class Enable = void>
struct FlatHash {
  std::size_t operator()(const T& value) const noexcept {
    return flat_hash_mix64(static_cast<std::uint64_t>(std::hash<T>{}(value)));
  }
};

template <class T>
struct FlatHash<T, std::enable_if_t<std::is_integral_v<T> || std::is_enum_v<T>>> {
  std::size_t operator()(T value) const noexcept {
    return flat_hash_mix64(static_cast<std::uint64_t>(value));
  }
};

template <class T, std::size_t N>
struct FlatHash<std::array<T, N>> {
  std::size_t operator()(const std::array<T, N>& arr) const noexcept {
    std::size_t seed = 0x9e3779b97f4a7c15ULL ^ N;
    const FlatHash<T> elem_hash{};
    for (std::size_t i = 0; i < N; ++i) {
      seed = flat_hash_combine(seed, elem_hash(arr[i]));
    }
    return seed;
  }
};

template <class A, class B>
struct FlatHash<std::pair<A, B>> {
  std::size_t operator()(const std::pair<A, B>& p) const noexcept {
    return flat_hash_combine(FlatHash<A>{}(p.first), FlatHash<B>{}(p.second));
  }
};

template <class... Ts>
struct FlatHash<std::tuple<Ts...>> {
  std::size_t operator()(const std::tuple<Ts...>& t) const noexcept {
    std::size_t seed = 0x9e3779b97f4a7c15ULL ^ sizeof...(Ts);
    std::apply(
        [&seed](const Ts&... elems) {
          ((seed = flat_hash_combine(seed, FlatHash<Ts>{}(elems))), ...);
        },
        t);
    return seed;
  }
};

// Open-addressed hash map with linear probing, 50% max load factor, and
// backward-shift deletion. Iteration order follows table slots; consumers that
// require canonical key order must sort collected entries explicitly.
template <class K, class V, class Hash = FlatHash<K>, class KeyEqual = std::equal_to<K>>
class FlatHashMap {
 public:
  using key_type = K;
  using mapped_type = V;
  using value_type = std::pair<K, V>;
  using size_type = std::size_t;
  using hasher = Hash;
  using key_equal = KeyEqual;

 private:
  struct Slot {
    bool occupied = false;
    alignas(value_type) std::byte storage[sizeof(value_type)];

    Slot() noexcept = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&& other) noexcept(std::is_nothrow_move_constructible_v<value_type>)
        : occupied(other.occupied) {
      if (occupied) {
        std::construct_at(ptr(), std::move(*other.ptr()));
        std::destroy_at(other.ptr());
        other.occupied = false;
      }
    }
    ~Slot() {
      if (occupied) std::destroy_at(ptr());
    }

    value_type* ptr() noexcept { return std::launder(reinterpret_cast<value_type*>(storage)); }
    const value_type* ptr() const noexcept {
      return std::launder(reinterpret_cast<const value_type*>(storage));
    }
  };

  template <bool Const>
  class Iter {
   public:
    using iterator_category = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = std::conditional_t<Const, const std::pair<K, V>, std::pair<K, V>>;
    using pointer = value_type*;
    using reference = value_type&;

    Iter() noexcept = default;
    template <bool OtherConst, std::enable_if_t<Const && !OtherConst, int> = 0>
    // Intentional implicit conversion from mutable iterator to const_iterator.
    Iter(const Iter<OtherConst>& other) noexcept  // NOLINT(misc-explicit-constructor)
        : slots_(other.slots_), index_(other.index_), cap_(other.cap_) {}

    reference operator*() const noexcept { return *slots_[index_].ptr(); }
    pointer operator->() const noexcept { return slots_[index_].ptr(); }
    Iter& operator++() noexcept {
      ++index_;
      advance();
      return *this;
    }
    Iter operator++(int) noexcept {
      Iter copy = *this;
      ++(*this);
      return copy;
    }
    friend bool operator==(const Iter& a, const Iter& b) noexcept {
      return a.slots_ == b.slots_ && a.index_ == b.index_;
    }

   private:
    friend class FlatHashMap;
    using SlotPtr = std::conditional_t<Const, const Slot*, Slot*>;
    Iter(SlotPtr slots, std::size_t index, std::size_t cap) noexcept
        : slots_(slots), index_(index), cap_(cap) {
      advance();
    }
    void advance() noexcept {
      while (index_ < cap_ && !slots_[index_].occupied)
        ++index_;
    }

    SlotPtr slots_ = nullptr;
    std::size_t index_ = 0;
    std::size_t cap_ = 0;
  };

 public:
  using iterator = Iter<false>;
  using const_iterator = Iter<true>;

  FlatHashMap() = default;
  explicit FlatHashMap(std::size_t expected, const Hash& hash = Hash(),
                       const KeyEqual& equal = KeyEqual())
      : hash_(hash), equal_(equal) {
    if (expected > 0) reserve(expected);
  }

  FlatHashMap(const FlatHashMap& other) : hash_(other.hash_), equal_(other.equal_) {
    if (!other.empty()) {
      allocate(other.slots_.size());
      for (std::size_t i = 0; i < other.slots_.size(); ++i) {
        if (other.slots_[i].occupied) {
          std::construct_at(slots_[i].ptr(), *other.slots_[i].ptr());
          slots_[i].occupied = true;
        }
      }
      size_ = other.size_;
    }
  }

  FlatHashMap& operator=(const FlatHashMap& other) {
    if (this == &other) return *this;
    FlatHashMap copy(other);
    swap(copy);
    return *this;
  }

  FlatHashMap(FlatHashMap&&) noexcept = default;
  FlatHashMap& operator=(FlatHashMap&&) noexcept = default;
  ~FlatHashMap() = default;

  void swap(FlatHashMap& other) noexcept {
    slots_.swap(other.slots_);
    std::swap(size_, other.size_);
    std::swap(hash_, other.hash_);
    std::swap(equal_, other.equal_);
  }

  bool empty() const noexcept { return size_ == 0; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return slots_.size(); }

  iterator begin() noexcept { return iterator(slots_.data(), 0, slots_.size()); }
  iterator end() noexcept { return iterator(slots_.data(), slots_.size(), slots_.size()); }
  const_iterator begin() const noexcept { return const_iterator(slots_.data(), 0, slots_.size()); }
  const_iterator end() const noexcept {
    return const_iterator(slots_.data(), slots_.size(), slots_.size());
  }
  const_iterator cbegin() const noexcept { return begin(); }
  const_iterator cend() const noexcept { return end(); }

  void clear() noexcept {
    if (size_ == 0) return;
    for (Slot& slot : slots_) {
      if (slot.occupied) {
        std::destroy_at(slot.ptr());
        slot.occupied = false;
      }
    }
    size_ = 0;
  }

  void reserve(std::size_t expected) {
    if (expected == 0) return;
    constexpr std::size_t kMaxCapacity =
        (std::numeric_limits<std::size_t>::max() / sizeof(Slot)) >> 1;
    if (expected > kMaxCapacity / 2) {
      throw std::length_error("FlatHashMap capacity overflow");
    }
    std::size_t cap = slots_.empty() ? 16 : slots_.size();
    while (cap < 2 * expected) {
      if (cap > kMaxCapacity / 2) {
        throw std::length_error("FlatHashMap capacity overflow");
      }
      cap *= 2;
    }
    if (cap > slots_.size()) rehash(cap);
  }

  iterator find(const K& key) noexcept {
    if (size_ == 0) return end();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(slots_[index].ptr()->first, key)) {
        return iterator(slots_.data(), index, slots_.size());
      }
      index = (index + 1) & mask;
    }
    return end();
  }

  const_iterator find(const K& key) const noexcept {
    if (size_ == 0) return end();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(slots_[index].ptr()->first, key)) {
        return const_iterator(slots_.data(), index, slots_.size());
      }
      index = (index + 1) & mask;
    }
    return end();
  }

  bool contains(const K& key) const noexcept { return find(key) != end(); }

  template <class... Args>
  std::pair<iterator, bool> emplace(const K& key, Args&&... args) {
    ensure_for_insert();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(slots_[index].ptr()->first, key)) {
        return {iterator(slots_.data(), index, slots_.size()), false};
      }
      index = (index + 1) & mask;
    }
    std::construct_at(slots_[index].ptr(), std::piecewise_construct, std::forward_as_tuple(key),
                      std::forward_as_tuple(std::forward<Args>(args)...));
    slots_[index].occupied = true;
    ++size_;
    return {iterator(slots_.data(), index, slots_.size()), true};
  }

  template <class... Args>
  std::pair<iterator, bool> try_emplace(const K& key, Args&&... args) {
    return emplace(key, std::forward<Args>(args)...);
  }

  std::pair<iterator, bool> insert(const value_type& entry) {
    return emplace(entry.first, entry.second);
  }

  std::pair<iterator, bool> insert(value_type&& entry) {
    return emplace(entry.first, std::move(entry.second));
  }

  V& operator[](const K& key) {
    auto [it, inserted] = emplace(key);
    (void)inserted;
    return it->second;
  }

  // Backward-shift erase by key. Returns 1 if removed, 0 if absent.
  std::size_t erase(const K& key) {
    if (size_ == 0) return 0;
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(slots_[index].ptr()->first, key)) {
        erase_slot(index);
        return 1;
      }
      index = (index + 1) & mask;
    }
    return 0;
  }

 private:
  void allocate(std::size_t cap) {
    slots_.clear();
    slots_.resize(cap);
    size_ = 0;
  }

  void ensure_for_insert() {
    if (slots_.empty()) {
      allocate(16);
    } else if (2 * (size_ + 1) > slots_.size()) {
      constexpr std::size_t kMaxCapacity =
          (std::numeric_limits<std::size_t>::max() / sizeof(Slot)) >> 1;
      if (slots_.size() > kMaxCapacity / 2) {
        throw std::length_error("FlatHashMap capacity overflow");
      }
      rehash(slots_.size() * 2);
    }
  }

  void rehash(std::size_t new_cap) {
    std::vector<Slot> old_slots = std::move(slots_);
    allocate(new_cap);
    const std::size_t mask = new_cap - 1;
    for (Slot& old : old_slots) {
      if (!old.occupied) continue;
      std::size_t index = hash_(old.ptr()->first) & mask;
      while (slots_[index].occupied)
        index = (index + 1) & mask;
      std::construct_at(slots_[index].ptr(), std::move(*old.ptr()));
      slots_[index].occupied = true;
      ++size_;
    }
  }

  void erase_slot(std::size_t hole) {
    const std::size_t mask = slots_.size() - 1;
    std::size_t cur = (hole + 1) & mask;
    while (slots_[cur].occupied) {
      const std::size_t home = hash_(slots_[cur].ptr()->first) & mask;
      if (((hole - home) & mask) < ((cur - home) & mask)) {
        if constexpr (std::is_move_assignable_v<value_type>) {
          *slots_[hole].ptr() = std::move(*slots_[cur].ptr());
        } else {
          std::destroy_at(slots_[hole].ptr());
          std::construct_at(slots_[hole].ptr(), std::move(*slots_[cur].ptr()));
        }
        hole = cur;
      }
      cur = (cur + 1) & mask;
    }
    std::destroy_at(slots_[hole].ptr());
    slots_[hole].occupied = false;
    --size_;
  }

  std::vector<Slot> slots_;
  std::size_t size_ = 0;
  Hash hash_{};
  KeyEqual equal_{};
};

// Open-addressed hash set with linear probing, 50% max load factor, and
// backward-shift deletion.
template <class K, class Hash = FlatHash<K>, class KeyEqual = std::equal_to<K>>
class FlatHashSet {
 public:
  using key_type = K;
  using value_type = K;
  using size_type = std::size_t;
  using hasher = Hash;
  using key_equal = KeyEqual;

 private:
  struct Slot {
    bool occupied = false;
    alignas(K) std::byte storage[sizeof(K)];

    Slot() noexcept = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    Slot(Slot&& other) noexcept(std::is_nothrow_move_constructible_v<K>)
        : occupied(other.occupied) {
      if (occupied) {
        std::construct_at(ptr(), std::move(*other.ptr()));
        std::destroy_at(other.ptr());
        other.occupied = false;
      }
    }
    ~Slot() {
      if (occupied) std::destroy_at(ptr());
    }

    K* ptr() noexcept { return std::launder(reinterpret_cast<K*>(storage)); }
    const K* ptr() const noexcept { return std::launder(reinterpret_cast<const K*>(storage)); }
  };

  class ConstIter {
   public:
    using iterator_category = std::forward_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = const K;
    using pointer = const K*;
    using reference = const K&;

    ConstIter() noexcept = default;
    reference operator*() const noexcept { return *slots_[index_].ptr(); }
    pointer operator->() const noexcept { return slots_[index_].ptr(); }
    ConstIter& operator++() noexcept {
      ++index_;
      advance();
      return *this;
    }
    ConstIter operator++(int) noexcept {
      ConstIter copy = *this;
      ++(*this);
      return copy;
    }
    friend bool operator==(const ConstIter& a, const ConstIter& b) noexcept {
      return a.slots_ == b.slots_ && a.index_ == b.index_;
    }

   private:
    friend class FlatHashSet;
    ConstIter(const Slot* slots, std::size_t index, std::size_t cap) noexcept
        : slots_(slots), index_(index), cap_(cap) {
      advance();
    }
    void advance() noexcept {
      while (index_ < cap_ && !slots_[index_].occupied)
        ++index_;
    }

    const Slot* slots_ = nullptr;
    std::size_t index_ = 0;
    std::size_t cap_ = 0;
  };

 public:
  using iterator = ConstIter;
  using const_iterator = ConstIter;

  FlatHashSet() = default;
  explicit FlatHashSet(std::size_t expected, const Hash& hash = Hash(),
                       const KeyEqual& equal = KeyEqual())
      : hash_(hash), equal_(equal) {
    if (expected > 0) reserve(expected);
  }

  FlatHashSet(const FlatHashSet& other) : hash_(other.hash_), equal_(other.equal_) {
    if (!other.empty()) {
      allocate(other.slots_.size());
      for (std::size_t i = 0; i < other.slots_.size(); ++i) {
        if (other.slots_[i].occupied) {
          std::construct_at(slots_[i].ptr(), *other.slots_[i].ptr());
          slots_[i].occupied = true;
        }
      }
      size_ = other.size_;
    }
  }

  FlatHashSet& operator=(const FlatHashSet& other) {
    if (this == &other) return *this;
    FlatHashSet copy(other);
    swap(copy);
    return *this;
  }

  FlatHashSet(FlatHashSet&&) noexcept = default;
  FlatHashSet& operator=(FlatHashSet&&) noexcept = default;
  ~FlatHashSet() = default;

  void swap(FlatHashSet& other) noexcept {
    slots_.swap(other.slots_);
    std::swap(size_, other.size_);
    std::swap(hash_, other.hash_);
    std::swap(equal_, other.equal_);
  }

  bool empty() const noexcept { return size_ == 0; }
  std::size_t size() const noexcept { return size_; }
  std::size_t capacity() const noexcept { return slots_.size(); }

  const_iterator begin() const noexcept { return const_iterator(slots_.data(), 0, slots_.size()); }
  const_iterator end() const noexcept {
    return const_iterator(slots_.data(), slots_.size(), slots_.size());
  }
  const_iterator cbegin() const noexcept { return begin(); }
  const_iterator cend() const noexcept { return end(); }

  void clear() noexcept {
    if (size_ == 0) return;
    for (Slot& slot : slots_) {
      if (slot.occupied) {
        std::destroy_at(slot.ptr());
        slot.occupied = false;
      }
    }
    size_ = 0;
  }

  void reserve(std::size_t expected) {
    if (expected == 0) return;
    constexpr std::size_t kMaxCapacity =
        (std::numeric_limits<std::size_t>::max() / sizeof(Slot)) >> 1;
    if (expected > kMaxCapacity / 2) {
      throw std::length_error("FlatHashSet capacity overflow");
    }
    std::size_t cap = slots_.empty() ? 16 : slots_.size();
    while (cap < 2 * expected) {
      if (cap > kMaxCapacity / 2) {
        throw std::length_error("FlatHashSet capacity overflow");
      }
      cap *= 2;
    }
    if (cap > slots_.size()) rehash(cap);
  }

  const_iterator find(const K& key) const noexcept {
    if (size_ == 0) return end();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(*slots_[index].ptr(), key)) {
        return const_iterator(slots_.data(), index, slots_.size());
      }
      index = (index + 1) & mask;
    }
    return end();
  }

  bool contains(const K& key) const noexcept { return find(key) != end(); }

  std::pair<const_iterator, bool> insert(const K& key) {
    ensure_for_insert();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(*slots_[index].ptr(), key)) {
        return {const_iterator(slots_.data(), index, slots_.size()), false};
      }
      index = (index + 1) & mask;
    }
    std::construct_at(slots_[index].ptr(), key);
    slots_[index].occupied = true;
    ++size_;
    return {const_iterator(slots_.data(), index, slots_.size()), true};
  }

  std::pair<const_iterator, bool> insert(K&& key) {
    ensure_for_insert();
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(*slots_[index].ptr(), key)) {
        return {const_iterator(slots_.data(), index, slots_.size()), false};
      }
      index = (index + 1) & mask;
    }
    std::construct_at(slots_[index].ptr(), std::move(key));
    slots_[index].occupied = true;
    ++size_;
    return {const_iterator(slots_.data(), index, slots_.size()), true};
  }

  template <class... Args>
  std::pair<const_iterator, bool> emplace(Args&&... args) {
    K key(std::forward<Args>(args)...);
    return insert(std::move(key));
  }

  std::size_t erase(const K& key) {
    if (size_ == 0) return 0;
    const std::size_t mask = slots_.size() - 1;
    std::size_t index = hash_(key) & mask;
    while (slots_[index].occupied) {
      if (equal_(*slots_[index].ptr(), key)) {
        erase_slot(index);
        return 1;
      }
      index = (index + 1) & mask;
    }
    return 0;
  }

 private:
  void allocate(std::size_t cap) {
    slots_.clear();
    slots_.resize(cap);
    size_ = 0;
  }

  void ensure_for_insert() {
    if (slots_.empty()) {
      allocate(16);
    } else if (2 * (size_ + 1) > slots_.size()) {
      constexpr std::size_t kMaxCapacity =
          (std::numeric_limits<std::size_t>::max() / sizeof(Slot)) >> 1;
      if (slots_.size() > kMaxCapacity / 2) {
        throw std::length_error("FlatHashSet capacity overflow");
      }
      rehash(slots_.size() * 2);
    }
  }

  void rehash(std::size_t new_cap) {
    std::vector<Slot> old_slots = std::move(slots_);
    allocate(new_cap);
    const std::size_t mask = new_cap - 1;
    for (Slot& old : old_slots) {
      if (!old.occupied) continue;
      std::size_t index = hash_(*old.ptr()) & mask;
      while (slots_[index].occupied)
        index = (index + 1) & mask;
      std::construct_at(slots_[index].ptr(), std::move(*old.ptr()));
      slots_[index].occupied = true;
      ++size_;
    }
  }

  void erase_slot(std::size_t hole) {
    const std::size_t mask = slots_.size() - 1;
    std::size_t cur = (hole + 1) & mask;
    while (slots_[cur].occupied) {
      const std::size_t home = hash_(*slots_[cur].ptr()) & mask;
      if (((hole - home) & mask) < ((cur - home) & mask)) {
        if constexpr (std::is_move_assignable_v<K>) {
          *slots_[hole].ptr() = std::move(*slots_[cur].ptr());
        } else {
          std::destroy_at(slots_[hole].ptr());
          std::construct_at(slots_[hole].ptr(), std::move(*slots_[cur].ptr()));
        }
        hole = cur;
      }
      cur = (cur + 1) & mask;
    }
    std::destroy_at(slots_[hole].ptr());
    slots_[hole].occupied = false;
    --size_;
  }

  std::vector<Slot> slots_;
  std::size_t size_ = 0;
  Hash hash_{};
  KeyEqual equal_{};
};

}  // namespace phx::compute
