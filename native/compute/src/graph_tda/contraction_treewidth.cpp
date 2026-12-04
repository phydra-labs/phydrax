//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Unified contraction-path, hypergraph-partitioning, auto-slicing, and PGM
// elimination / junction-tree engine:
//  - phx_compute_ein_greedy_ssa: exact SSA greedy matching ein/_contract.py
//  - phx_compute_ein_optimal_dp: uint64-bitmask branch-and-bound optimal DP
//  - phx_compute_tn_hypergraph_path: recursive FM bipartitioning + Boltzmann
//    greedy + exact-DP subtree reconfiguration (deterministic via Threefry2x32)
//  - phx_compute_tn_auto_slice: greedy minimum-overhead leg slicer
//  - phx_compute_pgm_elimination_order & phx_compute_pgm_junction_tree:
//    incremental priority-queue min-fill/min-degree + maximal cliques + Kruskal

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "base/threefry.hpp"
#include "phx_graph_tda.h"

struct phx_pgm_elim_result {
  std::vector<int32_t> order;
  std::vector<int64_t> induced_offsets;
  std::vector<int32_t> induced_vars;
  std::vector<int64_t> clique_offsets;
  std::vector<int32_t> clique_vars;
  std::vector<int64_t> separator_offsets;
  std::vector<int32_t> separator_vars;
  std::vector<int32_t> parents;
};

namespace {

using phx::compute::addressable;
using phx::compute::flat_hash_combine;
using phx::compute::flat_hash_mix64;
using phx::compute::FlatHash;
using phx::compute::FlatHashMap;
using phx::compute::FlatHashSet;
using phx::compute::guarded;
using phx::compute::threefry_key;
using phx::compute::ThreefryKey;
using phx::compute::uniform_f64;

using Clock = std::chrono::steady_clock;

struct Deadline {
  bool active = false;
  bool immediate_expired = false;
  Clock::time_point limit{};

  static Deadline from_timeout(double timeout_seconds) noexcept {
    Deadline d;
    if (timeout_seconds < 0.0) {
      d.active = false;
      return d;
    }
    d.active = true;
    if (timeout_seconds <= 0.0) {
      d.immediate_expired = true;
      return d;
    }
    d.limit = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                 std::chrono::duration<double>(timeout_seconds));
    return d;
  }

  bool expired() const noexcept {
    if (!active) return false;
    if (immediate_expired) return true;
    return Clock::now() > limit;
  }
};

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) return false;
  if (a > 0) {
    if (b > 0) {
      if (a > kMax / b) return false;
    } else {
      if (b < kMin / a) return false;
    }
  } else {
    if (b > 0) {
      if (a < kMin / b) return false;
    } else {
      if (a < kMax / b) return false;
    }
  }
  out = a * b;
  return true;
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) return false;
  out = a + b;
  return true;
}

inline bool checked_sub_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) return false;
  out = a - b;
  return true;
}

// ================================================= Dynamic BitSet (for > 64 labels)

struct DynBits {
  std::vector<uint64_t> words;

  DynBits() = default;
  explicit DynBits(std::size_t num_words) : words(num_words, 0ULL) {}

  void set_bit(std::size_t bit) noexcept { words[bit >> 6U] |= (1ULL << (bit & 63U)); }
  void clear_bit(std::size_t bit) noexcept { words[bit >> 6U] &= ~(1ULL << (bit & 63U)); }
  bool test_bit(std::size_t bit) const noexcept {
    return ((words[bit >> 6U] >> (bit & 63U)) & 1ULL) != 0ULL;
  }

  bool operator==(const DynBits& other) const noexcept { return words == other.words; }
  bool operator!=(const DynBits& other) const noexcept { return words != other.words; }
};

struct DynBitsHash {
  std::size_t operator()(const DynBits& b) const noexcept {
    std::size_t seed = 0x9e3779b97f4a7c15ULL ^ b.words.size();
    for (const uint64_t w : b.words) {
      seed = flat_hash_combine(seed, flat_hash_mix64(w));
    }
    return seed;
  }
};

template <class Key>
struct KeyTraits;

template <>
struct KeyTraits<uint64_t> {
  using Hash = FlatHash<uint64_t>;
  std::size_t num_words = 1;

  explicit KeyTraits(int64_t /*num_labels*/) noexcept {}

  uint64_t zero() const noexcept { return 0ULL; }
  void set_bit(uint64_t& k, std::size_t bit) const noexcept { k |= (1ULL << bit); }
  void clear_bit(uint64_t& k, std::size_t bit) const noexcept { k &= ~(1ULL << bit); }
  bool test_bit(uint64_t k, std::size_t bit) const noexcept { return ((k >> bit) & 1ULL) != 0ULL; }
  uint64_t bit_or(uint64_t a, uint64_t b) const noexcept { return a | b; }
  uint64_t bit_and(uint64_t a, uint64_t b) const noexcept { return a & b; }
  uint64_t bit_andnot(uint64_t a, uint64_t b) const noexcept { return a & ~b; }
  std::size_t popcount(uint64_t a) const noexcept {
    return static_cast<std::size_t>(std::popcount(a));
  }

  template <class Fn>
  void for_each_bit(uint64_t a, Fn&& fn) const {
    while (a != 0ULL) {
      const auto bit = static_cast<std::size_t>(std::countr_zero(a));
      fn(bit);
      a &= (a - 1ULL);
    }
  }
};

template <>
struct KeyTraits<DynBits> {
  using Hash = DynBitsHash;
  std::size_t num_words = 0;

  explicit KeyTraits(int64_t num_labels) noexcept
      : num_words(static_cast<std::size_t>((num_labels + 63) / 64)) {}

  DynBits zero() const { return DynBits(num_words); }
  void set_bit(DynBits& k, std::size_t bit) const noexcept { k.set_bit(bit); }
  void clear_bit(DynBits& k, std::size_t bit) const noexcept { k.clear_bit(bit); }
  bool test_bit(const DynBits& k, std::size_t bit) const noexcept { return k.test_bit(bit); }

  DynBits bit_or(const DynBits& a, const DynBits& b) const {
    DynBits out(num_words);
    for (std::size_t i = 0; i < num_words; ++i)
      out.words[i] = a.words[i] | b.words[i];
    return out;
  }

  DynBits bit_and(const DynBits& a, const DynBits& b) const {
    DynBits out(num_words);
    for (std::size_t i = 0; i < num_words; ++i)
      out.words[i] = a.words[i] & b.words[i];
    return out;
  }

  DynBits bit_andnot(const DynBits& a, const DynBits& b) const {
    DynBits out(num_words);
    for (std::size_t i = 0; i < num_words; ++i)
      out.words[i] = a.words[i] & ~b.words[i];
    return out;
  }

  std::size_t popcount(const DynBits& a) const noexcept {
    std::size_t total = 0;
    for (const uint64_t w : a.words)
      total += static_cast<std::size_t>(std::popcount(w));
    return total;
  }

  template <class Fn>
  void for_each_bit(const DynBits& a, Fn&& fn) const {
    for (std::size_t w = 0; w < num_words; ++w) {
      uint64_t word = a.words[w];
      const std::size_t base = w << 6U;
      while (word != 0ULL) {
        const auto bit = static_cast<std::size_t>(std::countr_zero(word));
        fn(base + bit);
        word &= (word - 1ULL);
      }
    }
  }
};

// ================================================= Input validation

int32_t validate_contraction_inputs(int64_t num_inputs, int64_t num_labels,
                                    const int64_t* label_sizes, const int64_t* input_offsets,
                                    const int32_t* input_labels, int64_t output_count,
                                    const int32_t* output_labels, bool require_positive_dims) {
  if (num_inputs <= 0 || num_labels < 0 || output_count < 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (num_inputs > std::numeric_limits<int32_t>::max() / 2 ||
      num_labels > std::numeric_limits<int32_t>::max()) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (input_offsets == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (num_labels > 0 && label_sizes == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (output_count > 0 && output_labels == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  for (int64_t l = 0; l < num_labels; ++l) {
    if (require_positive_dims ? (label_sizes[l] < 1) : (label_sizes[l] < 0)) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
  }
  if (input_offsets[0] != 0) return PHX_COMPUTE_INVALID_INPUT;
  for (int64_t i = 0; i < num_inputs; ++i) {
    if (input_offsets[i + 1] < input_offsets[i]) return PHX_COMPUTE_INVALID_INPUT;
  }
  const int64_t total_legs = input_offsets[num_inputs];
  if (!addressable(total_legs, 1, sizeof(int32_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
  if (total_legs > 0 && input_labels == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  for (int64_t k = 0; k < total_legs; ++k) {
    if (input_labels[k] < 0 || static_cast<int64_t>(input_labels[k]) >= num_labels) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
  }
  for (int64_t k = 0; k < output_count; ++k) {
    if (output_labels[k] < 0 || static_cast<int64_t>(output_labels[k]) >= num_labels) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
  }
  return PHX_COMPUTE_OK;
}

// ================================================= Exact SSA Greedy (ein/_contract.py)

template <class Key>
int32_t ein_greedy_ssa_impl(int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
                            const int64_t* input_offsets, const int32_t* input_labels,
                            int64_t output_count, const int32_t* output_labels,
                            const Deadline& deadline, int32_t* out_ssa_left,
                            int32_t* out_ssa_right) {
  if (deadline.expired()) return PHX_COMPUTE_TIMEOUT;
  if (num_inputs <= 1) return PHX_COMPUTE_OK;

  const KeyTraits<Key> ops(num_labels);
  const auto n = static_cast<std::size_t>(num_inputs);
  const auto nl = static_cast<std::size_t>(num_labels);

  auto size_of_key = [&](const Key& key, int64_t& out_size) -> bool {
    int64_t prod = 1;
    bool ok = true;
    ops.for_each_bit(key, [&](std::size_t bit) {
      if (!ok) return;
      if (!checked_mul_i64(prod, label_sizes[bit], prod)) {
        ok = false;
      }
    });
    if (!ok) return false;
    out_size = prod;
    return true;
  };

  std::vector<Key> input_keys(n, ops.zero());
  for (std::size_t i = 0; i < n; ++i) {
    for (int64_t k = input_offsets[i]; k < input_offsets[i + 1]; ++k) {
      ops.set_bit(input_keys[i], static_cast<std::size_t>(input_labels[k]));
    }
  }
  Key output_key = ops.zero();
  for (int64_t k = 0; k < output_count; ++k) {
    ops.set_bit(output_key, static_cast<std::size_t>(output_labels[k]));
  }

  // Indices present in every operand cannot be eliminated until the final step.
  Key common_all = input_keys[0];
  for (std::size_t i = 1; i < n; ++i) {
    common_all = ops.bit_and(common_all, input_keys[i]);
  }
  const Key effective_output = ops.bit_or(output_key, common_all);

  // Store every unique key seen in remaining with a compact dense key_id.
  std::vector<Key> unique_keys;
  std::vector<int32_t> key_ssa_id;
  std::vector<int64_t> key_footprint;
  FlatHashMap<Key, int32_t, typename KeyTraits<Key>::Hash> key_to_id(n * 2);

  std::vector<int32_t> ssa_to_key_id;
  ssa_to_key_id.reserve(n * 2);
  std::vector<std::pair<int32_t, int32_t>> ssa_path;
  ssa_path.reserve(n - 1);

  auto intern_key = [&](const Key& key, int64_t& fp_out) -> int32_t {
    auto it = key_to_id.find(key);
    if (it != key_to_id.end()) {
      fp_out = key_footprint[static_cast<std::size_t>(it->second)];
      return it->second;
    }
    if (!size_of_key(key, fp_out)) return -1;
    const auto kid = static_cast<int32_t>(unique_keys.size());
    unique_keys.push_back(key);
    key_ssa_id.push_back(-1);
    key_footprint.push_back(fp_out);
    key_to_id.emplace(key, kid);
    return kid;
  };

  // Stage 1: eagerly fold identical-index-set Hadamard products.
  for (std::size_t i = 0; i < n; ++i) {
    int64_t fp = 0;
    const int32_t kid = intern_key(input_keys[i], fp);
    if (kid < 0) return PHX_COMPUTE_RANGE_ERROR;
    ssa_to_key_id.push_back(kid);
  }
  for (std::size_t i = 0; i < n; ++i) {
    if ((i & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    const int32_t kid = ssa_to_key_id[i];
    const int32_t existing = key_ssa_id[static_cast<std::size_t>(kid)];
    if (existing >= 0) {
      ssa_path.emplace_back(existing, static_cast<int32_t>(i));
      const auto merged_id = static_cast<int32_t>(ssa_to_key_id.size());
      ssa_to_key_id.push_back(kid);
      key_ssa_id[static_cast<std::size_t>(kid)] = merged_id;
    } else {
      key_ssa_id[static_cast<std::size_t>(kid)] = static_cast<int32_t>(i);
    }
  }

  // dim_to_kids[dim] holds active key_ids containing dim.
  std::vector<FlatHashSet<int32_t>> dim_to_kids(nl);
  for (std::size_t kid = 0; kid < unique_keys.size(); ++kid) {
    if (key_ssa_id[kid] < 0) continue;
    if ((kid & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    const Key contract_dims = ops.bit_andnot(unique_keys[kid], effective_output);
    ops.for_each_bit(contract_dims,
                     [&](std::size_t dim) { dim_to_kids[dim].insert(static_cast<int32_t>(kid)); });
  }

  Key ref2 = ops.zero();
  Key ref3 = ops.zero();
  for (std::size_t dim = 0; dim < nl; ++dim) {
    const std::size_t cnt = dim_to_kids[dim].size();
    if (cnt >= 2) ops.set_bit(ref2, dim);
    if (cnt >= 3) ops.set_bit(ref3, dim);
  }

  struct Candidate {
    int64_t mem_delta;
    int64_t step_flops;
    int32_t id2;
    int32_t id1;

    // Min-heap order: smallest tuple (mem_delta, step_flops, id2, id1) on top.
    bool operator>(const Candidate& o) const noexcept {
      if (mem_delta != o.mem_delta) return mem_delta > o.mem_delta;
      if (step_flops != o.step_flops) return step_flops > o.step_flops;
      if (id2 != o.id2) return id2 > o.id2;
      return id1 > o.id1;
    }
  };

  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
  std::vector<int32_t> neighbor_kids;
  std::vector<uint32_t> seen_mark;
  uint32_t seen_stamp = 0;

  auto collect_neighbors = [&](int32_t kid1, int32_t min_ssa_id) {
    neighbor_kids.clear();
    if (seen_mark.size() < unique_keys.size()) {
      seen_mark.resize(unique_keys.size(), 0);
    }
    ++seen_stamp;
    if (seen_stamp == 0) {
      std::fill(seen_mark.begin(), seen_mark.end(), 0);
      seen_stamp = 1;
    }
    seen_mark[static_cast<std::size_t>(kid1)] = seen_stamp;
    const Key contract_dims =
        ops.bit_andnot(unique_keys[static_cast<std::size_t>(kid1)], effective_output);
    ops.for_each_bit(contract_dims, [&](std::size_t dim) {
      for (const int32_t other_kid : dim_to_kids[dim]) {
        const auto uo = static_cast<std::size_t>(other_kid);
        if (seen_mark[uo] == seen_stamp) continue;
        seen_mark[uo] = seen_stamp;
        const int32_t other_id = key_ssa_id[uo];
        if (other_id >= 0 && other_id > min_ssa_id) {
          neighbor_kids.push_back(other_kid);
        }
      }
    });
  };

  auto push_best_neighbor = [&](int32_t kid1, int32_t id1, int32_t min_ssa_id) -> int32_t {
    collect_neighbors(kid1, min_ssa_id);
    if (neighbor_kids.empty()) return PHX_COMPUTE_OK;

    const Key& k1 = unique_keys[static_cast<std::size_t>(kid1)];
    const int64_t fp1 = key_footprint[static_cast<std::size_t>(kid1)];
    bool has_best = false;
    Candidate best{};

    for (std::size_t idx = 0; idx < neighbor_kids.size(); ++idx) {
      if ((idx & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
      const int32_t kid2 = neighbor_kids[idx];
      const int32_t id2 = key_ssa_id[static_cast<std::size_t>(kid2)];
      if (id2 < 0) continue;
      const Key& k2 = unique_keys[static_cast<std::size_t>(kid2)];
      const Key either = ops.bit_or(k1, k2);
      const Key two = ops.bit_and(k1, k2);
      const Key one = ops.bit_andnot(either, two);
      const Key k12 =
          ops.bit_or(ops.bit_or(ops.bit_and(either, effective_output), ops.bit_and(two, ref3)),
                     ops.bit_and(one, ref2));
      int64_t size12 = 0;
      if (!size_of_key(k12, size12)) return PHX_COMPUTE_RANGE_ERROR;
      int64_t mem_delta = 0;
      if (!checked_sub_i64(size12, fp1, mem_delta)) return PHX_COMPUTE_RANGE_ERROR;
      if (!checked_sub_i64(mem_delta, key_footprint[static_cast<std::size_t>(kid2)], mem_delta)) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const bool removed = ops.popcount(k12) < ops.popcount(either);
      int64_t either_size = 0;
      if (!size_of_key(either, either_size)) return PHX_COMPUTE_RANGE_ERROR;
      int64_t step_flops = either_size;
      if (removed) {
        if (!checked_mul_i64(either_size, 2LL, step_flops)) return PHX_COMPUTE_RANGE_ERROR;
      }
      int32_t a = id1;
      int32_t b = id2;
      if (a > b) std::swap(a, b);
      const Candidate cand{mem_delta, step_flops, b, a};
      if (!has_best || best > cand) {
        best = cand;
        has_best = true;
      }
    }
    if (has_best) {
      queue.push(best);
    }
    return PHX_COMPUTE_OK;
  };

  // Stage 2 initialization: push best neighbor with higher ssa_id for each remaining key.
  for (std::size_t kid = 0; kid < unique_keys.size(); ++kid) {
    if ((kid & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    const int32_t id1 = key_ssa_id[kid];
    if (id1 < 0) continue;
    const int32_t st = push_best_neighbor(static_cast<int32_t>(kid), id1, id1);
    if (st != PHX_COMPUTE_OK) return st;
  }

  std::size_t pops = 0;
  while (!queue.empty()) {
    if ((pops++ & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    const Candidate top = queue.top();
    queue.pop();
    const int32_t id1 = top.id1;
    const int32_t id2 = top.id2;
    const int32_t kid1 = ssa_to_key_id[static_cast<std::size_t>(id1)];
    const int32_t kid2 = ssa_to_key_id[static_cast<std::size_t>(id2)];
    const bool alive1 = key_ssa_id[static_cast<std::size_t>(kid1)] == id1;
    const bool alive2 = key_ssa_id[static_cast<std::size_t>(kid2)] == id2;
    if (!(alive1 && alive2)) {
      if (alive1) {
        const int32_t st = push_best_neighbor(kid1, id1, -1);
        if (st != PHX_COMPUTE_OK) return st;
      } else if (alive2) {
        const int32_t st = push_best_neighbor(kid2, id2, -1);
        if (st != PHX_COMPUTE_OK) return st;
      }
      continue;
    }

    const Key& k1 = unique_keys[static_cast<std::size_t>(kid1)];
    const Key& k2 = unique_keys[static_cast<std::size_t>(kid2)];
    const Key either = ops.bit_or(k1, k2);
    const Key two = ops.bit_and(k1, k2);
    const Key one = ops.bit_andnot(either, two);
    const Key k12 =
        ops.bit_or(ops.bit_or(ops.bit_and(either, effective_output), ops.bit_and(two, ref3)),
                   ops.bit_and(one, ref2));

    key_ssa_id[static_cast<std::size_t>(kid1)] = -1;
    key_ssa_id[static_cast<std::size_t>(kid2)] = -1;
    ops.for_each_bit(ops.bit_andnot(k1, effective_output),
                     [&](std::size_t dim) { dim_to_kids[dim].erase(kid1); });
    ops.for_each_bit(ops.bit_andnot(k2, effective_output),
                     [&](std::size_t dim) { dim_to_kids[dim].erase(kid2); });

    ssa_path.emplace_back(id1, id2);
    int64_t fp_active = 0;
    int32_t active_kid = intern_key(k12, fp_active);
    if (active_kid < 0) return PHX_COMPUTE_RANGE_ERROR;
    int32_t active_id = static_cast<int32_t>(ssa_to_key_id.size());
    ssa_to_key_id.push_back(active_kid);
    Key active_key = k12;

    while (key_ssa_id[static_cast<std::size_t>(active_kid)] >= 0) {
      const int32_t existing_id = key_ssa_id[static_cast<std::size_t>(active_kid)];
      key_ssa_id[static_cast<std::size_t>(active_kid)] = -1;
      ops.for_each_bit(ops.bit_andnot(active_key, effective_output),
                       [&](std::size_t dim) { dim_to_kids[dim].erase(active_kid); });
      ssa_path.emplace_back(std::min(existing_id, active_id), std::max(existing_id, active_id));

      // Strip contracted indices that no longer appear in any other remaining tensor.
      Key folded = ops.bit_and(active_key, effective_output);
      ops.for_each_bit(ops.bit_andnot(active_key, effective_output), [&](std::size_t dim) {
        if (!dim_to_kids[dim].empty()) {
          ops.set_bit(folded, dim);
        }
      });
      active_key = folded;
      active_kid = intern_key(active_key, fp_active);
      if (active_kid < 0) return PHX_COMPUTE_RANGE_ERROR;
      active_id = static_cast<int32_t>(ssa_to_key_id.size());
      ssa_to_key_id.push_back(active_kid);
    }

    key_ssa_id[static_cast<std::size_t>(active_kid)] = active_id;
    ops.for_each_bit(ops.bit_andnot(active_key, effective_output),
                     [&](std::size_t dim) { dim_to_kids[dim].insert(active_kid); });

    // Update ref2 / ref3 for all non-output dimensions touched by k1 | k2.
    ops.for_each_bit(ops.bit_andnot(either, effective_output), [&](std::size_t dim) {
      const std::size_t cnt = dim_to_kids[dim].size();
      if (cnt <= 1) {
        ops.clear_bit(ref2, dim);
        ops.clear_bit(ref3, dim);
      } else if (cnt == 2) {
        ops.set_bit(ref2, dim);
        ops.clear_bit(ref3, dim);
      } else {
        ops.set_bit(ref2, dim);
        ops.set_bit(ref3, dim);
      }
    });

    const int32_t st = push_best_neighbor(active_kid, active_id, -1);
    if (st != PHX_COMPUTE_OK) return st;
  }

  // Stage 3: greedily contract remaining disjoint/outer-product components.
  using OuterItem = std::pair<int64_t, int32_t>;
  std::priority_queue<OuterItem, std::vector<OuterItem>, std::greater<OuterItem>> final_queue;
  std::vector<Key> ssa_outer_keys(ssa_to_key_id.size(), ops.zero());
  for (std::size_t kid = 0; kid < unique_keys.size(); ++kid) {
    const int32_t ssa_id = key_ssa_id[kid];
    if (ssa_id < 0) continue;
    const Key out_part = ops.bit_and(unique_keys[kid], effective_output);
    int64_t sz = 0;
    if (!size_of_key(out_part, sz)) return PHX_COMPUTE_RANGE_ERROR;
    ssa_outer_keys[static_cast<std::size_t>(ssa_id)] = unique_keys[kid];
    final_queue.emplace(sz, ssa_id);
  }

  if (!final_queue.empty()) {
    int32_t first_id = final_queue.top().second;
    final_queue.pop();
    Key first_key = ssa_outer_keys[static_cast<std::size_t>(first_id)];
    std::size_t outer_steps = 0;
    while (!final_queue.empty()) {
      if ((outer_steps++ & 255U) == 0U && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
      const int32_t second_id = final_queue.top().second;
      final_queue.pop();
      const Key& second_key = ssa_outer_keys[static_cast<std::size_t>(second_id)];
      ssa_path.emplace_back(std::min(first_id, second_id), std::max(first_id, second_id));
      const Key combined_key = ops.bit_and(ops.bit_or(first_key, second_key), effective_output);
      const auto combined_id = static_cast<int32_t>(ssa_outer_keys.size());
      ssa_outer_keys.push_back(combined_key);
      int64_t combined_size = 0;
      if (!size_of_key(combined_key, combined_size)) return PHX_COMPUTE_RANGE_ERROR;
      final_queue.emplace(combined_size, combined_id);
      first_id = final_queue.top().second;
      final_queue.pop();
      first_key = ssa_outer_keys[static_cast<std::size_t>(first_id)];
    }
  }

  if (ssa_path.size() != n - 1) return PHX_COMPUTE_INTERNAL_ERROR;
  for (std::size_t s = 0; s < n - 1; ++s) {
    out_ssa_left[s] = ssa_path[s].first;
    out_ssa_right[s] = ssa_path[s].second;
  }
  return PHX_COMPUTE_OK;
}

// Compute exact integer FLOPs of an SSA binary path matching ein/_contract.py:_path_flops.
template <class Key>
int32_t compute_ssa_flops(int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
                          const int64_t* input_offsets, const int32_t* input_labels,
                          int64_t output_count, const int32_t* output_labels,
                          const int32_t* ssa_left, const int32_t* ssa_right, int64_t& out_flops) {
  const KeyTraits<Key> ops(num_labels);
  const auto n = static_cast<std::size_t>(num_inputs);
  const auto nl = static_cast<std::size_t>(num_labels);

  std::vector<Key> ssa_keys;
  ssa_keys.reserve(2 * n);
  std::vector<int32_t> ref_count(nl, 0);
  for (std::size_t i = 0; i < n; ++i) {
    Key k = ops.zero();
    for (int64_t p = input_offsets[i]; p < input_offsets[i + 1]; ++p) {
      ops.set_bit(k, static_cast<std::size_t>(input_labels[p]));
    }
    ops.for_each_bit(k, [&](std::size_t bit) { ++ref_count[bit]; });
    ssa_keys.push_back(k);
  }
  Key out_key = ops.zero();
  for (int64_t p = 0; p < output_count; ++p) {
    ops.set_bit(out_key, static_cast<std::size_t>(output_labels[p]));
  }

  auto size_of = [&](const Key& key, int64_t& sz) -> bool {
    int64_t prod = 1;
    bool ok = true;
    ops.for_each_bit(key, [&](std::size_t bit) {
      if (!ok) return;
      if (!checked_mul_i64(prod, label_sizes[bit], prod)) ok = false;
    });
    if (!ok) return false;
    sz = prod;
    return true;
  };

  if (n == 1) {
    const Key k0 = ssa_keys[0];
    const Key kept = ops.bit_and(k0, out_key);
    int64_t sz = 0;
    if (!size_of(k0, sz)) return PHX_COMPUTE_RANGE_ERROR;
    const bool removed = ops.popcount(kept) < ops.popcount(k0);
    if (removed) {
      if (!checked_mul_i64(sz, 2LL, out_flops)) return PHX_COMPUTE_RANGE_ERROR;
    } else {
      out_flops = sz;
    }
    return PHX_COMPUTE_OK;
  }

  int64_t total = 0;
  for (std::size_t step = 0; step + 1 < n; ++step) {
    const int32_t a = ssa_left[step];
    const int32_t b = ssa_right[step];
    const Key& ka = ssa_keys[static_cast<std::size_t>(a)];
    const Key& kb = ssa_keys[static_cast<std::size_t>(b)];
    ops.for_each_bit(ka, [&](std::size_t bit) { --ref_count[bit]; });
    ops.for_each_bit(kb, [&](std::size_t bit) { --ref_count[bit]; });

    const Key either = ops.bit_or(ka, kb);
    Key new_res = ops.zero();
    ops.for_each_bit(either, [&](std::size_t bit) {
      if (ref_count[bit] > 0 || ops.test_bit(out_key, bit)) {
        ops.set_bit(new_res, bit);
      }
    });
    const bool removed = ops.popcount(new_res) < ops.popcount(either);
    int64_t sz = 0;
    if (!size_of(either, sz)) return PHX_COMPUTE_RANGE_ERROR;
    int64_t step_flops = sz;
    if (removed) {
      if (!checked_mul_i64(sz, 2LL, step_flops)) return PHX_COMPUTE_RANGE_ERROR;
    }
    if (!checked_add_i64(total, step_flops, total)) return PHX_COMPUTE_RANGE_ERROR;
    ops.for_each_bit(new_res, [&](std::size_t bit) { ++ref_count[bit]; });
    ssa_keys.push_back(new_res);
  }
  out_flops = total;
  return PHX_COMPUTE_OK;
}

// ================================================= Optimal Bitmask DP (n <= 24)

int32_t ein_optimal_dp_u64(int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
                           const int64_t* input_offsets, const int32_t* input_labels,
                           int64_t output_count, const int32_t* output_labels,
                           const Deadline& deadline, int32_t* out_ssa_left, int32_t* out_ssa_right,
                           int64_t* out_flops) {
  const auto n = static_cast<int32_t>(num_inputs);
  const auto un = static_cast<std::size_t>(num_inputs);

  // Seed upper bound with exact greedy solution.
  std::vector<int32_t> greedy_l(un - 1);
  std::vector<int32_t> greedy_r(un - 1);
  int32_t st = ein_greedy_ssa_impl<uint64_t>(num_inputs, num_labels, label_sizes, input_offsets,
                                             input_labels, output_count, output_labels, deadline,
                                             greedy_l.data(), greedy_r.data());
  if (st != PHX_COMPUTE_OK) return st;

  int64_t best_upper = 0;
  st = compute_ssa_flops<uint64_t>(num_inputs, num_labels, label_sizes, input_offsets, input_labels,
                                   output_count, output_labels, greedy_l.data(), greedy_r.data(),
                                   best_upper);
  if (st != PHX_COMPUTE_OK) return st;
  if (best_upper == 0) {
    std::copy(greedy_l.begin(), greedy_l.end(), out_ssa_left);
    std::copy(greedy_r.begin(), greedy_r.end(), out_ssa_right);
    *out_flops = 0;
    return PHX_COMPUTE_OK;
  }

  std::vector<uint64_t> input_masks(un, 0ULL);
  for (std::size_t i = 0; i < un; ++i) {
    for (int64_t k = input_offsets[i]; k < input_offsets[i + 1]; ++k) {
      input_masks[i] |= (1ULL << static_cast<unsigned>(input_labels[k]));
    }
  }
  uint64_t output_mask = 0ULL;
  for (int64_t k = 0; k < output_count; ++k) {
    output_mask |= (1ULL << static_cast<unsigned>(output_labels[k]));
  }

  // Check if all label sizes multiply within int64 without overflow (enables branchless byte LUT).
  bool fast_lut = true;
  uint64_t zero_mask = 0ULL;
  int64_t full_prod = 1;
  for (int64_t l = 0; l < num_labels; ++l) {
    if (label_sizes[l] == 0) {
      zero_mask |= (1ULL << static_cast<unsigned>(l));
      continue;
    }
    if (!checked_mul_i64(full_prod, label_sizes[l], full_prod)) {
      fast_lut = false;
    }
  }
  int64_t byte_lut[8][256];
  if (fast_lut) {
    for (int b = 0; b < 8; ++b) {
      byte_lut[b][0] = 1;
      for (int mask = 1; mask < 256; ++mask) {
        const int lsb = std::countr_zero(static_cast<unsigned>(mask));
        const int64_t idx = static_cast<int64_t>(b * 8 + lsb);
        const int64_t dim = idx < num_labels ? label_sizes[idx] : 1;
        byte_lut[b][mask] = byte_lut[b][mask & (mask - 1)] * dim;
      }
    }
  }

  auto size_of_mask = [&](uint64_t mask, int64_t& sz) noexcept -> bool {
    if ((mask & zero_mask) != 0ULL) {
      sz = 0;
      return true;
    }
    if (fast_lut) {
      int64_t prod = byte_lut[0][mask & 0xFFU];
      uint64_t rem = mask >> 8U;
      int b = 1;
      while (rem != 0ULL) {
        const unsigned byte = static_cast<unsigned>(rem & 0xFFU);
        if (byte != 0U) prod *= byte_lut[b][byte];
        rem >>= 8U;
        ++b;
      }
      sz = prod;
      return true;
    }
    int64_t prod = 1;
    while (mask != 0ULL) {
      const auto bit = static_cast<std::size_t>(std::countr_zero(mask));
      if (!checked_mul_i64(prod, label_sizes[bit], prod)) return false;
      mask &= (mask - 1ULL);
    }
    sz = prod;
    return true;
  };

  // Split-table union_of(subset) in 2 lookups for any n <= 24 (64 KB total).
  const uint32_t all_mask = (1U << static_cast<unsigned>(n)) - 1U;
  const int32_t lo_bits = std::min<int32_t>(n, 12);
  const int32_t hi_bits = n - lo_bits;
  const uint32_t lo_size = 1U << static_cast<unsigned>(lo_bits);
  const uint32_t hi_size = 1U << static_cast<unsigned>(hi_bits);
  std::vector<uint64_t> union_lo(lo_size, 0ULL);
  std::vector<uint64_t> union_hi(hi_size, 0ULL);
  for (uint32_t m = 1; m < lo_size; ++m) {
    const unsigned lsb = static_cast<unsigned>(std::countr_zero(m));
    union_lo[m] = union_lo[m & (m - 1U)] | input_masks[lsb];
  }
  for (uint32_t m = 1; m < hi_size; ++m) {
    const unsigned lsb = static_cast<unsigned>(std::countr_zero(m));
    union_hi[m] = union_hi[m & (m - 1U)] | input_masks[static_cast<std::size_t>(lo_bits) + lsb];
  }
  const uint32_t lo_mask = lo_size - 1U;
  auto union_of = [&](uint32_t s) noexcept -> uint64_t {
    return union_lo[s & lo_mask] | union_hi[s >> static_cast<unsigned>(lo_bits)];
  };
  auto legs_of = [&](uint32_t s) noexcept -> uint64_t {
    if ((s & (s - 1U)) == 0U) {
      return input_masks[static_cast<std::size_t>(std::countr_zero(s))];
    }
    return union_of(s) & (output_mask | union_of(all_mask ^ s));
  };

  struct DpNode {
    uint32_t subset;
    int64_t cost;
    uint64_t legs;
    uint32_t left;
    uint32_t right;
  };

  std::vector<std::vector<DpNode>> levels(un + 1);
  std::vector<FlatHashMap<uint32_t, std::size_t>> level_maps(un + 1);
  levels[1].reserve(un);
  level_maps[1].reserve(un);
  for (int32_t i = 0; i < n; ++i) {
    const uint32_t bit = 1U << static_cast<unsigned>(i);
    level_maps[1].emplace(bit, static_cast<std::size_t>(i));
    levels[1].push_back(DpNode{bit, 0LL, input_masks[static_cast<std::size_t>(i)], 0U, 0U});
  }

  uint64_t checks = 0;
  for (int32_t card = 2; card <= n; ++card) {
    auto& target_vec = levels[static_cast<std::size_t>(card)];
    auto& target_map = level_maps[static_cast<std::size_t>(card)];
    for (int32_t left_sz = 1; left_sz <= card / 2; ++left_sz) {
      const int32_t right_sz = card - left_sz;
      const bool same_sz = (left_sz == right_sz);
      const auto& left_vec = levels[static_cast<std::size_t>(left_sz)];
      const auto& right_vec = levels[static_cast<std::size_t>(right_sz)];
      for (const DpNode& n1 : left_vec) {
        if (n1.cost >= best_upper) break;
        const uint32_t s1 = n1.subset;
        const int64_t c1 = n1.cost;
        const uint64_t l1 = n1.legs;
        for (const DpNode& n2 : right_vec) {
          if ((++checks & 255ULL) == 0ULL && deadline.expired()) return PHX_COMPUTE_TIMEOUT;
          int64_t base_cost = 0;
          if (!checked_add_i64(c1, n2.cost, base_cost)) continue;
          if (base_cost >= best_upper) break;
          const uint32_t s2 = n2.subset;
          if ((s1 & s2) != 0U || (same_sz && s1 >= s2)) continue;
          const uint32_t merged = s1 | s2;
          const uint64_t either = l1 | n2.legs;
          const uint64_t merged_legs = legs_of(merged);
          int64_t sz = 0;
          if (!size_of_mask(either, sz)) continue;
          int64_t step_flops = sz;
          if (either != merged_legs) {
            if (!checked_mul_i64(sz, 2LL, step_flops)) continue;
          }
          int64_t total_cost = 0;
          if (!checked_add_i64(base_cost, step_flops, total_cost)) continue;
          if (total_cost >= best_upper) continue;

          auto it = target_map.find(merged);
          if (it == target_map.end()) {
            const std::size_t idx = target_vec.size();
            target_map.emplace(merged, idx);
            target_vec.push_back(DpNode{merged, total_cost, merged_legs, s1, s2});
            if (merged == all_mask) best_upper = total_cost;
          } else if (total_cost < target_vec[it->second].cost) {
            target_vec[it->second].cost = total_cost;
            target_vec[it->second].left = s1;
            target_vec[it->second].right = s2;
            if (merged == all_mask) best_upper = total_cost;
          }
        }
      }
    }
    if (deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    if (card < n) {
      std::sort(target_vec.begin(), target_vec.end(), [](const DpNode& a, const DpNode& b) {
        return a.cost != b.cost ? a.cost < b.cost : a.subset < b.subset;
      });
      // Rebuild index map after sorting so reconstruction can look up by subset.
      target_map.clear();
      target_map.reserve(target_vec.size());
      for (std::size_t idx = 0; idx < target_vec.size(); ++idx) {
        target_map.emplace(target_vec[idx].subset, idx);
      }
    }
  }

  const auto opt_it = level_maps[un].find(all_mask);
  if (opt_it == level_maps[un].end()) {
    std::copy(greedy_l.begin(), greedy_l.end(), out_ssa_left);
    std::copy(greedy_r.begin(), greedy_r.end(), out_ssa_right);
    *out_flops = best_upper;
    return PHX_COMPUTE_OK;
  }

  int32_t next_ssa = n;
  std::size_t step_out = 0;
  auto emit_ssa = [&](auto& self, uint32_t subset) -> int32_t {
    if ((subset & (subset - 1U)) == 0U) {
      return static_cast<int32_t>(std::countr_zero(subset));
    }
    const auto card = static_cast<std::size_t>(std::popcount(subset));
    const DpNode& node = levels[card][level_maps[card].find(subset)->second];
    int32_t l_id = self(self, node.left);
    int32_t r_id = self(self, node.right);
    if (l_id > r_id) std::swap(l_id, r_id);
    out_ssa_left[step_out] = l_id;
    out_ssa_right[step_out] = r_id;
    ++step_out;
    return next_ssa++;
  };

  emit_ssa(emit_ssa, all_mask);
  *out_flops = levels[un][opt_it->second].cost;
  return PHX_COMPUTE_OK;
}

// ================================================= Hypergraph Planner & Auto-Slice

struct BinaryTreeNode {
  int32_t left = -1;   // -1 for leaf
  int32_t right = -1;  // -1 for leaf
  int32_t leaf_input = -1;
};

inline double log2_add(double a, double b) noexcept {
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  constexpr double kInvLn2 = 1.44269504088896340735992468100189214;
  if (a == kNegInf) return b;
  if (b == kNegInf) return a;
  if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<double>::infinity();
  if (a < b) std::swap(a, b);
  const double diff = b - a;
  if (diff < -60.0) return a;
  return a + std::log1p(std::exp2(diff)) * kInvLn2;
}

struct TreeMetrics {
  double total_log2_flops = -std::numeric_limits<double>::infinity();
  double max_log2_size = 0.0;
};

struct HyperNet {
  int32_t num_inputs = 0;
  int32_t num_labels = 0;
  std::vector<double> log2_dims;
  std::vector<std::vector<int32_t>> input_labels;  // sorted unique labels per input
  std::vector<uint8_t> is_output;
  std::vector<int32_t> total_label_occ;
};

void compute_tree_legs_and_metrics(const HyperNet& net, const std::vector<BinaryTreeNode>& nodes,
                                   int32_t root, std::vector<std::vector<int32_t>>& node_legs,
                                   std::vector<double>& node_step_log2_flops,
                                   TreeMetrics& metrics) {
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  node_legs.assign(nodes.size(), {});
  node_step_log2_flops.assign(nodes.size(), kNegInf);
  metrics.total_log2_flops = kNegInf;
  metrics.max_log2_size = 0.0;

  // Count how many leaves in each subtree contain each label? Simpler: track remaining occurrences
  // outside the subtree via bottom-up label counts!
  std::vector<std::vector<std::pair<int32_t, int32_t>>> sub_counts(nodes.size());

  auto dfs = [&](auto& self, int32_t u) -> void {
    const BinaryTreeNode& nd = nodes[static_cast<std::size_t>(u)];
    if (nd.left < 0) {
      const auto& labs = net.input_labels[static_cast<std::size_t>(nd.leaf_input)];
      auto& sc = sub_counts[static_cast<std::size_t>(u)];
      sc.reserve(labs.size());
      double l2 = 0.0;
      for (const int32_t l : labs) {
        sc.emplace_back(l, 1);
        l2 += net.log2_dims[static_cast<std::size_t>(l)];
      }
      node_legs[static_cast<std::size_t>(u)] = labs;
      metrics.max_log2_size = std::max(metrics.max_log2_size, l2);
      return;
    }
    self(self, nd.left);
    self(self, nd.right);

    const auto& cl = sub_counts[static_cast<std::size_t>(nd.left)];
    const auto& cr = sub_counts[static_cast<std::size_t>(nd.right)];
    auto& merged_sc = sub_counts[static_cast<std::size_t>(u)];
    merged_sc.reserve(cl.size() + cr.size());

    // Merge label counts of left and right subtrees.
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < cl.size() && j < cr.size()) {
      if (cl[i].first < cr[j].first) {
        merged_sc.push_back(cl[i++]);
      } else if (cr[j].first < cl[i].first) {
        merged_sc.push_back(cr[j++]);
      } else {
        merged_sc.emplace_back(cl[i].first, cl[i].second + cr[j].second);
        ++i;
        ++j;
      }
    }
    while (i < cl.size())
      merged_sc.push_back(cl[i++]);
    while (j < cr.size())
      merged_sc.push_back(cr[j++]);

    // Union of active legs of left and right children.
    const auto& ll = node_legs[static_cast<std::size_t>(nd.left)];
    const auto& lr = node_legs[static_cast<std::size_t>(nd.right)];
    std::vector<int32_t> either;
    either.reserve(ll.size() + lr.size());
    std::set_union(ll.begin(), ll.end(), lr.begin(), lr.end(), std::back_inserter(either));

    double either_log2 = 0.0;
    for (const int32_t l : either) {
      either_log2 += net.log2_dims[static_cast<std::size_t>(l)];
    }

    auto& out_legs = node_legs[static_cast<std::size_t>(u)];
    out_legs.reserve(either.size());
    double out_log2 = 0.0;
    // Label l stays in out_legs iff it is an output OR still occurs outside u.
    std::size_t m_idx = 0;
    for (const int32_t l : either) {
      while (m_idx < merged_sc.size() && merged_sc[m_idx].first < l)
        ++m_idx;
      const int32_t inside_cnt =
          (m_idx < merged_sc.size() && merged_sc[m_idx].first == l) ? merged_sc[m_idx].second : 0;
      if (net.is_output[static_cast<std::size_t>(l)] != 0 ||
          inside_cnt < net.total_label_occ[static_cast<std::size_t>(l)]) {
        out_legs.push_back(l);
        out_log2 += net.log2_dims[static_cast<std::size_t>(l)];
      }
    }
    const bool removed = out_legs.size() < either.size();
    const double step_log2_f = either_log2 + (removed ? 1.0 : 0.0);
    node_step_log2_flops[static_cast<std::size_t>(u)] = step_log2_f;
    metrics.total_log2_flops = log2_add(metrics.total_log2_flops, step_log2_f);
    metrics.max_log2_size = std::max(metrics.max_log2_size, out_log2);

    // Free child count tables early to keep peak memory small.
    sub_counts[static_cast<std::size_t>(nd.left)].clear();
    sub_counts[static_cast<std::size_t>(nd.right)].clear();
  };

  dfs(dfs, root);
}

// Exact small-subtree DP (k <= 8 leaves) on arbitrary leaf leg sets + external leg set.
int32_t optimal_small_subtree(const std::vector<int32_t>& leaf_nodes,
                              const std::vector<std::vector<int32_t>>& leaf_legs,
                              const std::vector<int32_t>& external_legs,
                              const std::vector<double>& log2_dims,
                              std::vector<BinaryTreeNode>& out_nodes) {
  const auto k = static_cast<int32_t>(leaf_nodes.size());
  if (k == 1) return leaf_nodes[0];

  // Compress local labels to 0..m-1.
  std::vector<int32_t> local_labels;
  for (const auto& lv : leaf_legs) {
    local_labels.insert(local_labels.end(), lv.begin(), lv.end());
  }
  std::sort(local_labels.begin(), local_labels.end());
  local_labels.erase(std::unique(local_labels.begin(), local_labels.end()), local_labels.end());
  const std::size_t m = local_labels.size();

  auto local_idx = [&](int32_t g) -> std::size_t {
    return static_cast<std::size_t>(std::lower_bound(local_labels.begin(), local_labels.end(), g) -
                                    local_labels.begin());
  };

  // Use vector<uint8_t> masks per subset (k <= 8 -> at most 255 subsets).
  const uint32_t total_masks = 1U << static_cast<unsigned>(k);
  const std::size_t num_words = (m + 63) / 64;
  std::vector<std::vector<uint64_t>> leaf_bits(static_cast<std::size_t>(k),
                                               std::vector<uint64_t>(num_words, 0ULL));
  for (int32_t i = 0; i < k; ++i) {
    for (const int32_t g : leaf_legs[static_cast<std::size_t>(i)]) {
      const std::size_t idx = local_idx(g);
      leaf_bits[static_cast<std::size_t>(i)][idx >> 6U] |= (1ULL << (idx & 63U));
    }
  }
  std::vector<uint64_t> ext_bits(num_words, 0ULL);
  for (const int32_t g : external_legs) {
    const auto it = std::lower_bound(local_labels.begin(), local_labels.end(), g);
    if (it != local_labels.end() && *it == g) {
      const auto idx = static_cast<std::size_t>(it - local_labels.begin());
      ext_bits[idx >> 6U] |= (1ULL << (idx & 63U));
    }
  }

  std::vector<std::vector<uint64_t>> sub_union(total_masks, std::vector<uint64_t>(num_words, 0ULL));
  for (uint32_t s = 1; s < total_masks; ++s) {
    const unsigned lsb = static_cast<unsigned>(std::countr_zero(s));
    const uint32_t prev = s & (s - 1U);
    for (std::size_t w = 0; w < num_words; ++w) {
      sub_union[s][w] = sub_union[prev][w] | leaf_bits[lsb][w];
    }
  }

  const uint32_t all_m = total_masks - 1U;
  std::vector<std::vector<uint64_t>> sub_legs(total_masks, std::vector<uint64_t>(num_words, 0ULL));
  for (uint32_t s = 1; s < total_masks; ++s) {
    if ((s & (s - 1U)) == 0U) {
      sub_legs[s] = sub_union[s];
    } else {
      const uint32_t comp = all_m ^ s;
      for (std::size_t w = 0; w < num_words; ++w) {
        sub_legs[s][w] = sub_union[s][w] & (ext_bits[w] | sub_union[comp][w]);
      }
    }
  }

  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  std::vector<double> dp_cost(total_masks, std::numeric_limits<double>::infinity());
  std::vector<uint32_t> dp_left(total_masks, 0U);
  std::vector<uint32_t> dp_right(total_masks, 0U);
  for (int32_t i = 0; i < k; ++i) {
    dp_cost[1U << static_cast<unsigned>(i)] = kNegInf;
  }

  for (uint32_t s = 1; s < total_masks; ++s) {
    if ((s & (s - 1U)) == 0U) continue;
    for (uint32_t s1 = (s - 1U) & s; s1 > 0U; s1 = (s1 - 1U) & s) {
      const uint32_t s2 = s ^ s1;
      if (s1 > s2) continue;
      double either_l2 = 0.0;
      bool removed = false;
      for (std::size_t w = 0; w < num_words; ++w) {
        const uint64_t ew = sub_legs[s1][w] | sub_legs[s2][w];
        if (ew != sub_legs[s][w]) removed = true;
        uint64_t tmp = ew;
        while (tmp != 0ULL) {
          const auto bit = static_cast<std::size_t>(std::countr_zero(tmp));
          either_l2 += log2_dims[static_cast<std::size_t>(local_labels[(w << 6U) + bit])];
          tmp &= (tmp - 1ULL);
        }
      }
      const double step_log2_f = either_l2 + (removed ? 1.0 : 0.0);
      const double cand = log2_add(log2_add(dp_cost[s1], dp_cost[s2]), step_log2_f);
      if (dp_left[s] == 0U || cand < dp_cost[s]) {
        dp_cost[s] = cand;
        dp_left[s] = s1;
        dp_right[s] = s2;
      }
    }
  }

  auto build_node = [&](auto& self, uint32_t s) -> int32_t {
    if ((s & (s - 1U)) == 0U) {
      return leaf_nodes[static_cast<std::size_t>(std::countr_zero(s))];
    }
    const int32_t l = self(self, dp_left[s]);
    const int32_t r = self(self, dp_right[s]);
    const auto id = static_cast<int32_t>(out_nodes.size());
    out_nodes.push_back(BinaryTreeNode{l, r, -1});
    return id;
  };
  return build_node(build_node, all_m);
}

// Fiduccia-Mattheyses hypergraph bipartition of vertex subset `verts` into `(part_a, part_b)`.
void fm_bipartition(const HyperNet& net, const std::vector<int32_t>& verts, double imbalance,
                    ThreefryKey rng_key, uint64_t& rng_counter, std::vector<int32_t>& part_a,
                    std::vector<int32_t>& part_b) {
  const std::size_t nv = verts.size();
  part_a.clear();
  part_b.clear();
  if (nv <= 1) {
    part_a = verts;
    return;
  }
  const std::size_t min_side = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::floor((0.5 - imbalance) * static_cast<double>(nv))));
  const std::size_t max_side = std::min<std::size_t>(
      nv - 1, static_cast<std::size_t>(std::ceil((0.5 + imbalance) * static_cast<double>(nv))));
  const std::size_t target_a = std::clamp<std::size_t>(nv / 2, min_side, max_side);

  // Build local hyperedges incident to `verts`.
  FlatHashMap<int32_t, int32_t> label_to_he;
  std::vector<double> he_weight;
  std::vector<std::vector<int32_t>> he_verts;
  std::vector<std::vector<int32_t>> v_hes(nv);
  for (std::size_t lv = 0; lv < nv; ++lv) {
    const int32_t inp = verts[lv];
    for (const int32_t lab : net.input_labels[static_cast<std::size_t>(inp)]) {
      auto [it, inserted] = label_to_he.try_emplace(lab, static_cast<int32_t>(he_weight.size()));
      if (inserted) {
        he_weight.push_back(std::max(1e-6, net.log2_dims[static_cast<std::size_t>(lab)]));
        he_verts.emplace_back();
      }
      const int32_t he = it->second;
      he_verts[static_cast<std::size_t>(he)].push_back(static_cast<int32_t>(lv));
      v_hes[lv].push_back(he);
    }
  }
  const std::size_t nhe = he_weight.size();

  // Randomized greedy hypergraph growing for initial partition.
  std::vector<uint8_t> side(nv, 1);  // 0 = A, 1 = B
  const std::size_t seed_v =
      static_cast<std::size_t>(uniform_f64(rng_key, rng_counter++) * static_cast<double>(nv)) % nv;
  std::vector<double> conn_score(nv, 0.0);
  std::size_t size_a = 0;

  auto add_to_a = [&](std::size_t lv) {
    side[lv] = 0;
    ++size_a;
    for (const int32_t he : v_hes[lv]) {
      const double w = he_weight[static_cast<std::size_t>(he)];
      for (const int32_t nbr : he_verts[static_cast<std::size_t>(he)]) {
        if (side[static_cast<std::size_t>(nbr)] == 1) {
          conn_score[static_cast<std::size_t>(nbr)] += w;
        }
      }
    }
  };
  add_to_a(seed_v);
  while (size_a < target_a) {
    std::size_t best_v = nv;
    double best_sc = -1.0;
    for (std::size_t lv = 0; lv < nv; ++lv) {
      if (side[lv] == 0) continue;
      // Tiny deterministic jitter breaks equal-connectivity ties cleanly.
      const double sc = conn_score[lv] + 1e-9 * uniform_f64(rng_key, rng_counter++);
      if (sc > best_sc) {
        best_sc = sc;
        best_v = lv;
      }
    }
    if (best_v == nv) break;
    add_to_a(best_v);
  }

  // Fiduccia-Mattheyses refinement passes.
  std::vector<int32_t> count_a(nhe, 0);
  std::vector<int32_t> count_b(nhe, 0);
  for (std::size_t he = 0; he < nhe; ++he) {
    for (const int32_t lv : he_verts[he]) {
      if (side[static_cast<std::size_t>(lv)] == 0) {
        ++count_a[he];
      } else {
        ++count_b[he];
      }
    }
  }

  constexpr int kMaxPasses = 8;
  std::vector<uint8_t> locked(nv, 0);
  std::vector<double> gain(nv, 0.0);
  std::vector<std::size_t> move_seq;
  move_seq.reserve(nv);

  for (int pass = 0; pass < kMaxPasses; ++pass) {
    std::fill(locked.begin(), locked.end(), 0);
    for (std::size_t lv = 0; lv < nv; ++lv) {
      double g = 0.0;
      const uint8_t s = side[lv];
      for (const int32_t he : v_hes[lv]) {
        const auto uhe = static_cast<std::size_t>(he);
        const int32_t from_c = s == 0 ? count_a[uhe] : count_b[uhe];
        const int32_t to_c = s == 0 ? count_b[uhe] : count_a[uhe];
        if (from_c == 1 && to_c > 0) g += he_weight[uhe];
        if (to_c == 0 && from_c > 1) g -= he_weight[uhe];
      }
      gain[lv] = g;
    }

    std::vector<uint8_t> work_side = side;
    std::vector<int32_t> work_ca = count_a;
    std::vector<int32_t> work_cb = count_b;
    std::size_t work_sa = size_a;
    move_seq.clear();

    double cum_gain = 0.0;
    double best_gain = 0.0;
    std::size_t best_prefix = 0;

    for (std::size_t step = 0; step < nv; ++step) {
      std::size_t best_v = nv;
      double best_g = -std::numeric_limits<double>::infinity();
      for (std::size_t lv = 0; lv < nv; ++lv) {
        if (locked[lv] != 0) continue;
        const uint8_t s = work_side[lv];
        if (s == 0 && work_sa <= min_side) continue;
        if (s == 1 && work_sa >= max_side) continue;
        if (gain[lv] > best_g) {
          best_g = gain[lv];
          best_v = lv;
        }
      }
      if (best_v == nv) break;
      locked[best_v] = 1;
      cum_gain += best_g;
      move_seq.push_back(best_v);
      const uint8_t from = work_side[best_v];
      work_side[best_v] = from == 0 ? 1 : 0;
      work_sa = from == 0 ? (work_sa - 1) : (work_sa + 1);

      for (const int32_t he : v_hes[best_v]) {
        const auto uhe = static_cast<std::size_t>(he);
        const double w = he_weight[uhe];
        int32_t& from_c = from == 0 ? work_ca[uhe] : work_cb[uhe];
        int32_t& to_c = from == 0 ? work_cb[uhe] : work_ca[uhe];
        // Update gains of unlocked vertices on this hyperedge before & after moving best_v.
        if (to_c == 0) {
          for (const int32_t nbr : he_verts[uhe]) {
            if (locked[static_cast<std::size_t>(nbr)] == 0) {
              gain[static_cast<std::size_t>(nbr)] += w;
            }
          }
        } else if (to_c == 1) {
          for (const int32_t nbr : he_verts[uhe]) {
            const auto unbr = static_cast<std::size_t>(nbr);
            if (locked[unbr] == 0 && work_side[unbr] != from) {
              gain[unbr] -= w;
            }
          }
        }
        --from_c;
        ++to_c;
        if (from_c == 0) {
          for (const int32_t nbr : he_verts[uhe]) {
            if (locked[static_cast<std::size_t>(nbr)] == 0) {
              gain[static_cast<std::size_t>(nbr)] -= w;
            }
          }
        } else if (from_c == 1) {
          for (const int32_t nbr : he_verts[uhe]) {
            const auto unbr = static_cast<std::size_t>(nbr);
            if (locked[unbr] == 0 && work_side[unbr] == from) {
              gain[unbr] += w;
            }
          }
        }
      }

      if (cum_gain > best_gain + 1e-12) {
        best_gain = cum_gain;
        best_prefix = move_seq.size();
      }
    }

    if (best_prefix == 0) break;
    for (std::size_t k = 0; k < best_prefix; ++k) {
      const std::size_t lv = move_seq[k];
      const uint8_t from = side[lv];
      side[lv] = from == 0 ? 1 : 0;
      size_a = from == 0 ? (size_a - 1) : (size_a + 1);
      for (const int32_t he : v_hes[lv]) {
        const auto uhe = static_cast<std::size_t>(he);
        if (from == 0) {
          --count_a[uhe];
          ++count_b[uhe];
        } else {
          --count_b[uhe];
          ++count_a[uhe];
        }
      }
    }
  }

  for (std::size_t lv = 0; lv < nv; ++lv) {
    if (side[lv] == 0) {
      part_a.push_back(verts[lv]);
    } else {
      part_b.push_back(verts[lv]);
    }
  }
  if (part_a.empty() || part_b.empty()) {
    part_a.assign(verts.begin(), verts.begin() + static_cast<std::ptrdiff_t>(nv / 2));
    part_b.assign(verts.begin() + static_cast<std::ptrdiff_t>(nv / 2), verts.end());
  }
}

int32_t build_fm_tree(const HyperNet& net, const std::vector<int32_t>& verts, double imbalance,
                      ThreefryKey rng_key, uint64_t& rng_counter, const Deadline& deadline,
                      std::vector<BinaryTreeNode>& nodes, bool& timed_out) {
  if (deadline.expired()) {
    timed_out = true;
    return -1;
  }
  if (verts.size() == 1) {
    const auto id = static_cast<int32_t>(nodes.size());
    nodes.push_back(BinaryTreeNode{-1, -1, verts[0]});
    return id;
  }
  if (verts.size() <= 4) {
    std::vector<int32_t> leaf_ids;
    std::vector<std::vector<int32_t>> leaf_legs;
    leaf_ids.reserve(verts.size());
    leaf_legs.reserve(verts.size());
    FlatHashMap<int32_t, int32_t> inside_counts;
    for (const int32_t inp : verts) {
      const auto id = static_cast<int32_t>(nodes.size());
      nodes.push_back(BinaryTreeNode{-1, -1, inp});
      leaf_ids.push_back(id);
      const auto& labs = net.input_labels[static_cast<std::size_t>(inp)];
      leaf_legs.push_back(labs);
      for (const int32_t l : labs)
        ++inside_counts[l];
    }
    std::vector<int32_t> ext;
    for (const auto& [lab, cnt] : inside_counts) {
      if (net.is_output[static_cast<std::size_t>(lab)] != 0 ||
          cnt < net.total_label_occ[static_cast<std::size_t>(lab)]) {
        ext.push_back(lab);
      }
    }
    std::sort(ext.begin(), ext.end());
    return optimal_small_subtree(leaf_ids, leaf_legs, ext, net.log2_dims, nodes);
  }

  std::vector<int32_t> part_a;
  std::vector<int32_t> part_b;
  fm_bipartition(net, verts, imbalance, rng_key, rng_counter, part_a, part_b);
  const int32_t la =
      build_fm_tree(net, part_a, imbalance, rng_key, rng_counter, deadline, nodes, timed_out);
  if (timed_out) return -1;
  const int32_t rb =
      build_fm_tree(net, part_b, imbalance, rng_key, rng_counter, deadline, nodes, timed_out);
  if (timed_out) return -1;
  const auto id = static_cast<int32_t>(nodes.size());
  nodes.push_back(BinaryTreeNode{la, rb, -1});
  return id;
}

// Boltzmann randomized greedy contraction tree builder.
int32_t build_boltzmann_greedy_tree(const HyperNet& net, double temperature, ThreefryKey rng_key,
                                    uint64_t& rng_counter, const Deadline& deadline,
                                    std::vector<BinaryTreeNode>& nodes, bool& timed_out) {
  const auto n = static_cast<std::size_t>(net.num_inputs);
  const auto nl = static_cast<std::size_t>(net.num_labels);
  nodes.clear();
  nodes.reserve(2 * n);

  struct LiveTensor {
    int32_t node_id;
    std::vector<int32_t> legs;
    double log2_size;
    bool alive;
  };
  std::vector<LiveTensor> live(n);
  std::vector<int32_t> rem_occ(nl, 0);
  std::vector<std::vector<int32_t>> label_live(nl);

  for (std::size_t i = 0; i < n; ++i) {
    nodes.push_back(BinaryTreeNode{-1, -1, static_cast<int32_t>(i)});
    double l2 = 0.0;
    for (const int32_t l : net.input_labels[i]) {
      l2 += net.log2_dims[static_cast<std::size_t>(l)];
      ++rem_occ[static_cast<std::size_t>(l)];
      label_live[static_cast<std::size_t>(l)].push_back(static_cast<int32_t>(i));
    }
    live[i] = LiveTensor{static_cast<int32_t>(i), net.input_labels[i], l2, true};
  }

  std::size_t alive_count = n;
  std::vector<int32_t> merged_legs;
  while (alive_count > 1) {
    if (deadline.expired()) {
      timed_out = true;
      return -1;
    }
    int32_t best_a = -1;
    int32_t best_b = -1;
    double best_score = std::numeric_limits<double>::infinity();

    // Consider all connected pairs sharing at least one label.
    FlatHashSet<uint64_t> tried_pairs;
    for (std::size_t l = 0; l < nl; ++l) {
      auto& vec = label_live[l];
      vec.erase(
          std::remove_if(vec.begin(), vec.end(),
                         [&](int32_t idx) { return !live[static_cast<std::size_t>(idx)].alive; }),
          vec.end());
      for (std::size_t i = 0; i < vec.size(); ++i) {
        const int32_t a = vec[i];
        for (std::size_t j = i + 1; j < vec.size(); ++j) {
          const int32_t b = vec[j];
          const int32_t lo = std::min(a, b);
          const int32_t hi = std::max(a, b);
          const uint64_t pk =
              (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32U) | static_cast<uint32_t>(hi);
          if (!tried_pairs.insert(pk).second) continue;

          const auto& la = live[static_cast<std::size_t>(lo)].legs;
          const auto& lb = live[static_cast<std::size_t>(hi)].legs;
          double out_l2 = 0.0;
          std::size_t p = 0;
          std::size_t q = 0;
          while (p < la.size() || q < lb.size()) {
            int32_t lab = 0;
            int32_t occ_here = 0;
            if (q >= lb.size() || (p < la.size() && la[p] < lb[q])) {
              lab = la[p++];
              occ_here = 1;
            } else if (p >= la.size() || lb[q] < la[p]) {
              lab = lb[q++];
              occ_here = 1;
            } else {
              lab = la[p++];
              ++q;
              occ_here = 2;
            }
            if (net.is_output[static_cast<std::size_t>(lab)] != 0 ||
                rem_occ[static_cast<std::size_t>(lab)] > occ_here) {
              out_l2 += net.log2_dims[static_cast<std::size_t>(lab)];
            }
          }
          double sc = out_l2 - 0.5 * (live[static_cast<std::size_t>(lo)].log2_size +
                                      live[static_cast<std::size_t>(hi)].log2_size);
          if (temperature > 0.0) {
            const double u = std::clamp(uniform_f64(rng_key, rng_counter++), 1e-12, 1.0 - 1e-12);
            const double gumbel = -std::log(-std::log(u));
            sc += temperature * gumbel;
          }
          if (sc < best_score) {
            best_score = sc;
            best_a = lo;
            best_b = hi;
          }
        }
      }
    }

    // If no connected pair exists, contract the two smallest live tensors (outer product).
    if (best_a < 0) {
      double s1 = std::numeric_limits<double>::infinity();
      double s2 = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < live.size(); ++i) {
        if (!live[i].alive) continue;
        if (live[i].log2_size < s1) {
          s2 = s1;
          best_b = best_a;
          s1 = live[i].log2_size;
          best_a = static_cast<int32_t>(i);
        } else if (live[i].log2_size < s2) {
          s2 = live[i].log2_size;
          best_b = static_cast<int32_t>(i);
        }
      }
    }

    const auto ua = static_cast<std::size_t>(best_a);
    const auto ub = static_cast<std::size_t>(best_b);
    live[ua].alive = false;
    live[ub].alive = false;
    for (const int32_t l : live[ua].legs)
      --rem_occ[static_cast<std::size_t>(l)];
    for (const int32_t l : live[ub].legs)
      --rem_occ[static_cast<std::size_t>(l)];

    merged_legs.clear();
    std::set_union(live[ua].legs.begin(), live[ua].legs.end(), live[ub].legs.begin(),
                   live[ub].legs.end(), std::back_inserter(merged_legs));
    std::vector<int32_t> out_legs;
    double out_l2 = 0.0;
    for (const int32_t l : merged_legs) {
      if (net.is_output[static_cast<std::size_t>(l)] != 0 ||
          rem_occ[static_cast<std::size_t>(l)] > 0) {
        out_legs.push_back(l);
        out_l2 += net.log2_dims[static_cast<std::size_t>(l)];
      }
    }

    const auto new_node_id = static_cast<int32_t>(nodes.size());
    nodes.push_back(BinaryTreeNode{live[ua].node_id, live[ub].node_id, -1});
    const auto new_live_idx = static_cast<int32_t>(live.size());
    for (const int32_t l : out_legs) {
      ++rem_occ[static_cast<std::size_t>(l)];
      label_live[static_cast<std::size_t>(l)].push_back(new_live_idx);
    }
    live.push_back(LiveTensor{new_node_id, std::move(out_legs), out_l2, true});
    --alive_count;
  }

  for (const auto& t : live) {
    if (t.alive) return t.node_id;
  }
  return -1;
}

// Local subtree reconfiguration: optimize connected subtrees of <= subtree_limit leaves via DP.
void reconfigure_tree(const HyperNet& net, std::vector<BinaryTreeNode>& nodes, int32_t& root,
                      int32_t subtree_limit, const Deadline& deadline) {
  if (subtree_limit < 3 || nodes.size() < 3) return;
  const auto limit = static_cast<std::size_t>(std::min<int32_t>(subtree_limit, 8));

  for (int sweep = 0; sweep < 2; ++sweep) {
    if (deadline.expired()) return;
    std::vector<std::vector<int32_t>> node_legs;
    std::vector<double> node_flops;
    TreeMetrics metrics;
    compute_tree_legs_and_metrics(net, nodes, root, node_legs, node_flops, metrics);

    // Collect internal nodes in postorder along with parent links.
    std::vector<int32_t> parent(nodes.size(), -1);
    std::vector<int32_t> internal;
    auto collect = [&](auto& self, int32_t u) -> void {
      const BinaryTreeNode& nd = nodes[static_cast<std::size_t>(u)];
      if (nd.left < 0) return;
      parent[static_cast<std::size_t>(nd.left)] = u;
      parent[static_cast<std::size_t>(nd.right)] = u;
      self(self, nd.left);
      self(self, nd.right);
      internal.push_back(u);
    };
    collect(collect, root);

    bool improved = false;
    for (const int32_t u : internal) {
      if (deadline.expired()) return;
      if (nodes[static_cast<std::size_t>(u)].left < 0) continue;
      // Expand frontier starting from u until reaching `limit` leaves.
      std::vector<int32_t> frontier = {nodes[static_cast<std::size_t>(u)].left,
                                       nodes[static_cast<std::size_t>(u)].right};
      while (frontier.size() < limit) {
        std::size_t best_pos = frontier.size();
        double best_f = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < frontier.size(); ++i) {
          const int32_t f = frontier[i];
          if (nodes[static_cast<std::size_t>(f)].left >= 0 &&
              (best_pos == frontier.size() || node_flops[static_cast<std::size_t>(f)] > best_f)) {
            best_f = node_flops[static_cast<std::size_t>(f)];
            best_pos = i;
          }
        }
        if (best_pos == frontier.size()) break;
        const int32_t exp_node = frontier[best_pos];
        frontier[best_pos] = nodes[static_cast<std::size_t>(exp_node)].left;
        frontier.push_back(nodes[static_cast<std::size_t>(exp_node)].right);
      }
      if (frontier.size() < 3) continue;

      std::vector<std::vector<int32_t>> f_legs;
      f_legs.reserve(frontier.size());
      for (const int32_t f : frontier) {
        f_legs.push_back(node_legs[static_cast<std::size_t>(f)]);
      }
      const auto& ext_legs = node_legs[static_cast<std::size_t>(u)];
      const std::size_t saved_size = nodes.size();
      const int32_t new_sub_root =
          optimal_small_subtree(frontier, f_legs, ext_legs, net.log2_dims, nodes);

      // Evaluate new subtree FLOPs directly by checking full tree cost if spliced.
      const int32_t p = parent[static_cast<std::size_t>(u)];
      int32_t saved_root = root;
      BinaryTreeNode saved_parent{};
      if (p < 0) {
        root = new_sub_root;
      } else {
        saved_parent = nodes[static_cast<std::size_t>(p)];
        if (nodes[static_cast<std::size_t>(p)].left == u) {
          nodes[static_cast<std::size_t>(p)].left = new_sub_root;
        } else {
          nodes[static_cast<std::size_t>(p)].right = new_sub_root;
        }
      }

      std::vector<std::vector<int32_t>> new_legs;
      std::vector<double> new_flops;
      TreeMetrics new_metrics;
      compute_tree_legs_and_metrics(net, nodes, root, new_legs, new_flops, new_metrics);

      if (new_metrics.total_log2_flops < metrics.total_log2_flops - 1e-12) {
        metrics = new_metrics;
        node_legs.swap(new_legs);
        node_flops.swap(new_flops);
        improved = true;
        break;  // Restart sweep cleanly after topology mutation.
      } else {
        // Revert splice.
        if (p < 0) {
          root = saved_root;
        } else {
          nodes[static_cast<std::size_t>(p)] = saved_parent;
        }
        nodes.resize(saved_size);
      }
    }
    if (!improved) break;
  }
}

void tree_to_ssa(const std::vector<BinaryTreeNode>& nodes, int32_t root, int32_t num_inputs,
                 int32_t* out_ssa_left, int32_t* out_ssa_right) {
  int32_t next_ssa = num_inputs;
  std::size_t pos = 0;
  auto emit = [&](auto& self, int32_t u) -> int32_t {
    const BinaryTreeNode& nd = nodes[static_cast<std::size_t>(u)];
    if (nd.left < 0) return nd.leaf_input;
    int32_t l = self(self, nd.left);
    int32_t r = self(self, nd.right);
    if (l > r) std::swap(l, r);
    out_ssa_left[pos] = l;
    out_ssa_right[pos] = r;
    ++pos;
    return next_ssa++;
  };
  emit(emit, root);
}

// ================================================= PGM Elimination & Junction Tree

int32_t build_junction_tree_from_scopes(int64_t num_vars,
                                        const std::vector<std::vector<int32_t>>& induced_scopes,
                                        phx_pgm_elim_result& result,
                                        phx_pgm_elim_summary& summary) {
  // Maximal clique extraction preserving first-occurrence order.
  struct VecHash {
    std::size_t operator()(const std::vector<int32_t>& v) const noexcept {
      std::size_t seed = 0x9e3779b97f4a7c15ULL ^ v.size();
      for (const int32_t x : v) {
        seed = flat_hash_combine(seed, flat_hash_mix64(static_cast<uint64_t>(x)));
      }
      return seed;
    }
  };

  std::vector<std::vector<int32_t>> cliques;
  FlatHashSet<std::vector<int32_t>, VecHash> seen_cliques;
  // Index scopes by size for faster strict-superset checking.
  std::size_t max_scope_sz = 0;
  for (const auto& s : induced_scopes) {
    max_scope_sz = std::max(max_scope_sz, s.size());
  }
  std::vector<std::vector<std::size_t>> by_size(max_scope_sz + 1);
  for (std::size_t i = 0; i < induced_scopes.size(); ++i) {
    by_size[induced_scopes[i].size()].push_back(i);
  }

  for (const auto& scope : induced_scopes) {
    if (seen_cliques.contains(scope)) continue;
    bool strict_subset = false;
    for (std::size_t sz = scope.size() + 1; sz <= max_scope_sz && !strict_subset; ++sz) {
      for (const std::size_t other_idx : by_size[sz]) {
        const auto& other = induced_scopes[other_idx];
        if (std::includes(other.begin(), other.end(), scope.begin(), scope.end())) {
          strict_subset = true;
          break;
        }
      }
    }
    if (!strict_subset) {
      seen_cliques.insert(scope);
      cliques.push_back(scope);
    }
  }

  const std::size_t ccount = cliques.size();
  if (ccount > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  // Build variable-to-cliques inverted index once; reused for positive-intersection
  // edge enumeration and running-intersection verification.
  std::vector<std::vector<int32_t>> var_cliques(static_cast<std::size_t>(num_vars));
  for (std::size_t ci = 0; ci < ccount; ++ci) {
    for (const int32_t v : cliques[ci]) {
      if (v < 0 || static_cast<int64_t>(v) >= num_vars) return PHX_COMPUTE_RANGE_ERROR;
      var_cliques[static_cast<std::size_t>(v)].push_back(static_cast<int32_t>(ci));
    }
  }

  struct WeightedEdge {
    int32_t neg_weight;
    int32_t left;
    int32_t right;
  };
  std::vector<WeightedEdge> edges;
  if (ccount >= 2) {
    std::vector<std::size_t> var_cursor(static_cast<std::size_t>(num_vars), 0);
    std::vector<int32_t> stamp(ccount, -1);
    std::vector<int32_t> inter_cnt(ccount, 0);
    std::vector<int32_t> touched;
    for (std::size_t i = 0; i < ccount; ++i) {
      const auto ii = static_cast<int32_t>(i);
      touched.clear();
      for (const int32_t v : cliques[i]) {
        const auto uv = static_cast<std::size_t>(v);
        const auto& vc = var_cliques[uv];
        std::size_t& pos = var_cursor[uv];
        while (pos < vc.size() && vc[pos] <= ii) {
          ++pos;
        }
        for (std::size_t p = pos; p < vc.size(); ++p) {
          const int32_t j = vc[p];
          const auto uj = static_cast<std::size_t>(j);
          if (stamp[uj] != ii) {
            stamp[uj] = ii;
            inter_cnt[uj] = 1;
            touched.push_back(j);
          } else {
            ++inter_cnt[uj];
          }
        }
      }
      for (const int32_t j : touched) {
        edges.push_back(WeightedEdge{-inter_cnt[static_cast<std::size_t>(j)], ii, j});
      }
    }
    std::sort(edges.begin(), edges.end(), [](const WeightedEdge& x, const WeightedEdge& y) {
      if (x.neg_weight != y.neg_weight) return x.neg_weight < y.neg_weight;
      if (x.left != y.left) return x.left < y.left;
      return x.right < y.right;
    });
  }

  std::vector<int32_t> uf(ccount);
  for (std::size_t i = 0; i < ccount; ++i)
    uf[i] = static_cast<int32_t>(i);
  auto find_uf = [&](int32_t x) noexcept -> int32_t {
    while (uf[static_cast<std::size_t>(x)] != x) {
      const int32_t p = uf[static_cast<std::size_t>(x)];
      uf[static_cast<std::size_t>(x)] = uf[static_cast<std::size_t>(p)];
      x = uf[static_cast<std::size_t>(x)];
    }
    return x;
  };

  std::vector<std::vector<int32_t>> adj(ccount);
  std::size_t selected = 0;
  for (const WeightedEdge& e : edges) {
    const int32_t rl = find_uf(e.left);
    const int32_t rr = find_uf(e.right);
    if (rl == rr) continue;
    uf[static_cast<std::size_t>(rr)] = rl;
    adj[static_cast<std::size_t>(e.left)].push_back(e.right);
    adj[static_cast<std::size_t>(e.right)].push_back(e.left);
    if (++selected + 1 == ccount) break;
  }
  // Connect remaining disconnected components with zero-weight edges (0, j) in
  // ascending j order, matching lexicographic Kruskal tie-breaking in O(C).
  if (selected + 1 < ccount) {
    for (std::size_t j = 1; j < ccount && selected + 1 < ccount; ++j) {
      const int32_t r0 = find_uf(0);
      const int32_t rj = find_uf(static_cast<int32_t>(j));
      if (r0 == rj) continue;
      uf[static_cast<std::size_t>(rj)] = r0;
      adj[0].push_back(static_cast<int32_t>(j));
      adj[j].push_back(0);
      ++selected;
    }
  }

  std::vector<int32_t> parents(ccount, -2);
  std::vector<std::vector<int32_t>> separators(ccount);
  if (ccount > 0) {
    parents[0] = -1;
    std::queue<int32_t> q;
    q.push(0);
    while (!q.empty()) {
      const int32_t p = q.front();
      q.pop();
      auto& nbrs = adj[static_cast<std::size_t>(p)];
      std::sort(nbrs.begin(), nbrs.end());
      for (const int32_t child : nbrs) {
        if (parents[static_cast<std::size_t>(child)] != -2) continue;
        parents[static_cast<std::size_t>(child)] = p;
        const auto& cc = cliques[static_cast<std::size_t>(child)];
        const auto& cp = cliques[static_cast<std::size_t>(p)];
        std::set_intersection(cc.begin(), cc.end(), cp.begin(), cp.end(),
                              std::back_inserter(separators[static_cast<std::size_t>(child)]));
        q.push(child);
      }
    }
  }

  // Verify running-intersection property for every variable.
  std::vector<uint32_t> in_var(ccount, 0);
  std::vector<uint32_t> vis_var(ccount, 0);
  uint32_t stamp = 0;
  std::queue<int32_t> bfs_q;
  for (int64_t v = 0; v < num_vars; ++v) {
    const auto& containing = var_cliques[static_cast<std::size_t>(v)];
    if (containing.size() < 2) continue;
    ++stamp;
    for (const int32_t ci : containing)
      in_var[static_cast<std::size_t>(ci)] = stamp;
    std::size_t reached = 1;
    vis_var[static_cast<std::size_t>(containing[0])] = stamp;
    bfs_q.push(containing[0]);
    while (!bfs_q.empty()) {
      const int32_t cur = bfs_q.front();
      bfs_q.pop();
      for (const int32_t nbr : adj[static_cast<std::size_t>(cur)]) {
        const auto unbr = static_cast<std::size_t>(nbr);
        if (in_var[unbr] == stamp && vis_var[unbr] != stamp) {
          vis_var[unbr] = stamp;
          ++reached;
          bfs_q.push(nbr);
        }
      }
    }
    if (reached != containing.size()) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
  }

  result.clique_offsets.resize(ccount + 1);
  result.clique_vars.clear();
  int64_t c_cursor = 0;
  for (std::size_t i = 0; i < ccount; ++i) {
    result.clique_offsets[i] = c_cursor;
    result.clique_vars.insert(result.clique_vars.end(), cliques[i].begin(), cliques[i].end());
    c_cursor += static_cast<int64_t>(cliques[i].size());
  }
  result.clique_offsets[ccount] = c_cursor;

  result.separator_offsets.resize(ccount + 1);
  result.separator_vars.clear();
  int64_t s_cursor = 0;
  for (std::size_t i = 0; i < ccount; ++i) {
    result.separator_offsets[i] = s_cursor;
    result.separator_vars.insert(result.separator_vars.end(), separators[i].begin(),
                                 separators[i].end());
    s_cursor += static_cast<int64_t>(separators[i].size());
  }
  result.separator_offsets[ccount] = s_cursor;
  result.parents = std::move(parents);

  summary.clique_count = static_cast<int64_t>(ccount);
  summary.total_clique_entries = c_cursor;
  summary.total_separator_entries = s_cursor;
  return PHX_COMPUTE_OK;
}

inline uint64_t pack_pair_u64(int32_t a, int32_t b) noexcept {
  if (a > b) std::swap(a, b);
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32U) |
         static_cast<uint64_t>(static_cast<uint32_t>(b));
}

// Incremental priority-queue min-fill / min-degree with exact distinct-edge fill.
void pgm_order_distinct_fill(int64_t num_vars, const std::vector<std::vector<int32_t>>& scopes,
                             int32_t ordering_mode, std::vector<int32_t>& out_order) {
  const auto nv = static_cast<std::size_t>(num_vars);
  std::vector<FlatHashSet<int32_t>> adj(nv);
  for (const auto& s : scopes) {
    for (std::size_t i = 0; i < s.size(); ++i) {
      const int32_t u = s[i];
      for (std::size_t j = i + 1; j < s.size(); ++j) {
        const int32_t v = s[j];
        if (u != v) {
          adj[static_cast<std::size_t>(u)].insert(v);
          adj[static_cast<std::size_t>(v)].insert(u);
        }
      }
    }
  }

  auto compute_fill = [&](int32_t v) -> int64_t {
    const auto& nbrs = adj[static_cast<std::size_t>(v)];
    const std::size_t deg = nbrs.size();
    if (deg < 2) return 0;
    std::vector<int32_t> list(nbrs.begin(), nbrs.end());
    int64_t missing = 0;
    for (std::size_t i = 0; i < deg; ++i) {
      const auto& adj_i = adj[static_cast<std::size_t>(list[i])];
      for (std::size_t j = i + 1; j < deg; ++j) {
        if (!adj_i.contains(list[j])) ++missing;
      }
    }
    return missing;
  };

  std::vector<int64_t> fill(nv, 0);
  std::vector<uint8_t> alive(nv, 1);

  struct HeapItem {
    int64_t primary;
    int64_t secondary;
    int32_t var;
    bool operator>(const HeapItem& o) const noexcept {
      if (primary != o.primary) return primary > o.primary;
      if (secondary != o.secondary) return secondary > o.secondary;
      return var > o.var;
    }
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

  auto push_var = [&](int32_t v) {
    const auto uv = static_cast<std::size_t>(v);
    const auto deg = static_cast<int64_t>(adj[uv].size());
    const int64_t f = fill[uv];
    if (ordering_mode == 0) {
      heap.push(HeapItem{f, deg, v});
    } else {
      heap.push(HeapItem{deg, f, v});
    }
  };

  for (int64_t v = 0; v < num_vars; ++v) {
    fill[static_cast<std::size_t>(v)] = compute_fill(static_cast<int32_t>(v));
    push_var(static_cast<int32_t>(v));
  }

  out_order.clear();
  out_order.reserve(nv);
  std::vector<int32_t> nbr_list;
  std::vector<std::pair<int32_t, int32_t>> fill_edges;
  std::vector<uint32_t> in_nbr(nv, 0);
  std::vector<uint32_t> dirty_mark(nv, 0);
  std::vector<int32_t> dirty_list;
  uint32_t step_stamp = 0;

  while (out_order.size() < nv) {
    const HeapItem top = heap.top();
    heap.pop();
    const int32_t v = top.var;
    const auto uv = static_cast<std::size_t>(v);
    if (alive[uv] == 0) continue;
    const auto cur_deg = static_cast<int64_t>(adj[uv].size());
    const int64_t cur_fill = fill[uv];
    const int64_t exp_p = ordering_mode == 0 ? cur_fill : cur_deg;
    const int64_t exp_s = ordering_mode == 0 ? cur_deg : cur_fill;
    if (top.primary != exp_p || top.secondary != exp_s) continue;

    alive[uv] = 0;
    out_order.push_back(v);

    ++step_stamp;
    nbr_list.assign(adj[uv].begin(), adj[uv].end());
    adj[uv].clear();
    dirty_list.clear();

    for (const int32_t u : nbr_list) {
      const auto uu = static_cast<std::size_t>(u);
      in_nbr[uu] = step_stamp;
      adj[uu].erase(v);
    }

    fill_edges.clear();
    for (std::size_t i = 0; i < nbr_list.size(); ++i) {
      const int32_t u = nbr_list[i];
      const auto& adj_u = adj[static_cast<std::size_t>(u)];
      for (std::size_t j = i + 1; j < nbr_list.size(); ++j) {
        const int32_t w = nbr_list[j];
        if (!adj_u.contains(w)) {
          fill_edges.emplace_back(u, w);
        }
      }
    }

    for (const auto& [u, w] : fill_edges) {
      const auto& small_adj =
          adj[static_cast<std::size_t>(u)].size() <= adj[static_cast<std::size_t>(w)].size()
              ? adj[static_cast<std::size_t>(u)]
              : adj[static_cast<std::size_t>(w)];
      const auto& big_adj =
          adj[static_cast<std::size_t>(u)].size() <= adj[static_cast<std::size_t>(w)].size()
              ? adj[static_cast<std::size_t>(w)]
              : adj[static_cast<std::size_t>(u)];
      for (const int32_t z : small_adj) {
        const auto uz = static_cast<std::size_t>(z);
        if (alive[uz] != 0 && in_nbr[uz] != step_stamp && big_adj.contains(z)) {
          --fill[uz];
          if (dirty_mark[uz] != step_stamp) {
            dirty_mark[uz] = step_stamp;
            dirty_list.push_back(z);
          }
        }
      }
      adj[static_cast<std::size_t>(u)].insert(w);
      adj[static_cast<std::size_t>(w)].insert(u);
    }

    for (const int32_t u : nbr_list) {
      const auto uu = static_cast<std::size_t>(u);
      fill[uu] = compute_fill(u);
      if (dirty_mark[uu] != step_stamp) {
        dirty_mark[uu] = step_stamp;
        dirty_list.push_back(u);
      }
    }
    for (const int32_t x : dirty_list) {
      push_var(x);
    }
  }
}

// Incremental priority-queue min-fill / min-degree preserving legacy scope multiplicity.
void pgm_order_preserve_multiplicity(int64_t num_vars,
                                     const std::vector<std::vector<int32_t>>& initial_scopes,
                                     int32_t ordering_mode, std::vector<int32_t>& out_order) {
  const auto nv = static_cast<std::size_t>(num_vars);
  std::vector<std::vector<int32_t>> active_scopes = initial_scopes;
  std::vector<uint8_t> scope_alive(active_scopes.size(), 1);
  std::vector<std::vector<int32_t>> var_scopes(nv);
  std::vector<FlatHashSet<int32_t>> adj(nv);
  FlatHashMap<uint64_t, int64_t> edge_mult;

  auto register_scope = [&](int32_t sid) {
    const auto& s = active_scopes[static_cast<std::size_t>(sid)];
    for (std::size_t i = 0; i < s.size(); ++i) {
      const int32_t u = s[i];
      var_scopes[static_cast<std::size_t>(u)].push_back(sid);
      for (std::size_t j = i + 1; j < s.size(); ++j) {
        const int32_t v = s[j];
        if (u != v) {
          adj[static_cast<std::size_t>(u)].insert(v);
          adj[static_cast<std::size_t>(v)].insert(u);
          ++edge_mult[pack_pair_u64(u, v)];
        }
      }
    }
  };
  for (std::size_t sid = 0; sid < active_scopes.size(); ++sid) {
    register_scope(static_cast<int32_t>(sid));
  }

  auto compute_existing = [&](int32_t v) -> int64_t {
    const auto& nbrs = adj[static_cast<std::size_t>(v)];
    const std::size_t deg = nbrs.size();
    if (deg < 2) return 0;
    std::vector<int32_t> list(nbrs.begin(), nbrs.end());
    int64_t existing = 0;
    for (std::size_t i = 0; i < deg; ++i) {
      for (std::size_t j = i + 1; j < deg; ++j) {
        const auto it = edge_mult.find(pack_pair_u64(list[i], list[j]));
        if (it != edge_mult.end()) existing += it->second;
      }
    }
    return existing;
  };

  std::vector<int64_t> existing_raw(nv, 0);
  std::vector<uint8_t> alive(nv, 1);

  auto fill_of = [&](std::size_t uv) noexcept -> int64_t {
    const auto deg = static_cast<int64_t>(adj[uv].size());
    const int64_t pairs = deg * (deg - 1) / 2;
    return pairs - std::min(existing_raw[uv], pairs);
  };

  struct HeapItem {
    int64_t primary;
    int64_t secondary;
    int32_t var;
    bool operator>(const HeapItem& o) const noexcept {
      if (primary != o.primary) return primary > o.primary;
      if (secondary != o.secondary) return secondary > o.secondary;
      return var > o.var;
    }
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

  auto push_var = [&](int32_t v) {
    const auto uv = static_cast<std::size_t>(v);
    const auto deg = static_cast<int64_t>(adj[uv].size());
    const int64_t f = fill_of(uv);
    if (ordering_mode == 0) {
      heap.push(HeapItem{f, deg, v});
    } else {
      heap.push(HeapItem{deg, f, v});
    }
  };

  for (int64_t v = 0; v < num_vars; ++v) {
    existing_raw[static_cast<std::size_t>(v)] = compute_existing(static_cast<int32_t>(v));
    push_var(static_cast<int32_t>(v));
  }

  out_order.clear();
  out_order.reserve(nv);
  std::vector<int32_t> nbr_list;
  std::vector<uint32_t> in_nbr(nv, 0);
  std::vector<uint32_t> dirty_mark(nv, 0);
  std::vector<int32_t> dirty_list;
  FlatHashMap<uint64_t, int64_t> pair_deltas;
  uint32_t step_stamp = 0;

  while (out_order.size() < nv) {
    const HeapItem top = heap.top();
    heap.pop();
    const int32_t v = top.var;
    const auto uv = static_cast<std::size_t>(v);
    if (alive[uv] == 0) continue;
    const auto cur_deg = static_cast<int64_t>(adj[uv].size());
    const int64_t cur_fill = fill_of(uv);
    const int64_t exp_p = ordering_mode == 0 ? cur_fill : cur_deg;
    const int64_t exp_s = ordering_mode == 0 ? cur_deg : cur_fill;
    if (top.primary != exp_p || top.secondary != exp_s) continue;

    alive[uv] = 0;
    out_order.push_back(v);

    ++step_stamp;
    nbr_list.assign(adj[uv].begin(), adj[uv].end());
    std::sort(nbr_list.begin(), nbr_list.end());
    adj[uv].clear();
    dirty_list.clear();
    pair_deltas.clear();

    for (const int32_t u : nbr_list) {
      const auto uu = static_cast<std::size_t>(u);
      in_nbr[uu] = step_stamp;
      adj[uu].erase(v);
    }

    // Retire all active scopes containing v.
    for (const int32_t sid : var_scopes[uv]) {
      const auto usid = static_cast<std::size_t>(sid);
      if (scope_alive[usid] == 0) continue;
      scope_alive[usid] = 0;
      const auto& s = active_scopes[usid];
      for (std::size_t i = 0; i < s.size(); ++i) {
        const int32_t a = s[i];
        for (std::size_t j = i + 1; j < s.size(); ++j) {
          const int32_t b = s[j];
          if (a == b) continue;
          const uint64_t pk = pack_pair_u64(a, b);
          auto it = edge_mult.find(pk);
          if (it != edge_mult.end()) {
            --it->second;
            if (it->second <= 0) edge_mult.erase(pk);
          }
          if (a != v && b != v) {
            pair_deltas[pk] -= 1;
          }
        }
      }
    }

    // Add new scope N(v) if nonempty.
    if (!nbr_list.empty()) {
      const auto new_sid = static_cast<int32_t>(active_scopes.size());
      active_scopes.push_back(nbr_list);
      scope_alive.push_back(1);
      for (std::size_t i = 0; i < nbr_list.size(); ++i) {
        const int32_t a = nbr_list[i];
        var_scopes[static_cast<std::size_t>(a)].push_back(new_sid);
        for (std::size_t j = i + 1; j < nbr_list.size(); ++j) {
          const int32_t b = nbr_list[j];
          const uint64_t pk = pack_pair_u64(a, b);
          ++edge_mult[pk];
          pair_deltas[pk] += 1;
          adj[static_cast<std::size_t>(a)].insert(b);
          adj[static_cast<std::size_t>(b)].insert(a);
        }
      }
    }

    // Propagate edge_mult deltas to outside common neighbors z not in N(v).
    for (const auto& [pk, delta] : pair_deltas) {
      if (delta == 0) continue;
      const auto a = static_cast<int32_t>(pk >> 32U);
      const auto b = static_cast<int32_t>(pk & 0xFFFFFFFFULL);
      const auto& small_adj =
          adj[static_cast<std::size_t>(a)].size() <= adj[static_cast<std::size_t>(b)].size()
              ? adj[static_cast<std::size_t>(a)]
              : adj[static_cast<std::size_t>(b)];
      const auto& big_adj =
          adj[static_cast<std::size_t>(a)].size() <= adj[static_cast<std::size_t>(b)].size()
              ? adj[static_cast<std::size_t>(b)]
              : adj[static_cast<std::size_t>(a)];
      for (const int32_t z : small_adj) {
        const auto uz = static_cast<std::size_t>(z);
        if (alive[uz] != 0 && in_nbr[uz] != step_stamp && big_adj.contains(z)) {
          existing_raw[uz] += delta;
          if (dirty_mark[uz] != step_stamp) {
            dirty_mark[uz] = step_stamp;
            dirty_list.push_back(z);
          }
        }
      }
    }

    for (const int32_t u : nbr_list) {
      const auto uu = static_cast<std::size_t>(u);
      existing_raw[uu] = compute_existing(u);
      if (dirty_mark[uu] != step_stamp) {
        dirty_mark[uu] = step_stamp;
        dirty_list.push_back(u);
      }
    }
    for (const int32_t x : dirty_list) {
      push_var(x);
    }
  }
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t
phx_compute_ein_greedy_ssa(int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
                           const int64_t* input_offsets, const int32_t* input_labels,
                           int64_t output_count, const int32_t* output_labels,
                           double timeout_seconds, int32_t* out_ssa_left, int32_t* out_ssa_right) {
  return guarded([&]() -> int32_t {
    if (std::isnan(timeout_seconds)) return PHX_COMPUTE_NONFINITE_INPUT;
    const int32_t valid =
        validate_contraction_inputs(num_inputs, num_labels, label_sizes, input_offsets,
                                    input_labels, output_count, output_labels, false);
    if (valid != PHX_COMPUTE_OK) return valid;
    if (num_inputs > 1 && (out_ssa_left == nullptr || out_ssa_right == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const Deadline deadline = Deadline::from_timeout(timeout_seconds);
    if (num_labels <= 64) {
      return ein_greedy_ssa_impl<uint64_t>(num_inputs, num_labels, label_sizes, input_offsets,
                                           input_labels, output_count, output_labels, deadline,
                                           out_ssa_left, out_ssa_right);
    }
    return ein_greedy_ssa_impl<DynBits>(num_inputs, num_labels, label_sizes, input_offsets,
                                        input_labels, output_count, output_labels, deadline,
                                        out_ssa_left, out_ssa_right);
  });
}

PHX_COMPUTE_API int32_t phx_compute_ein_optimal_dp(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, double timeout_seconds, int32_t* out_ssa_left,
    int32_t* out_ssa_right, int64_t* out_flops) {
  return guarded([&]() -> int32_t {
    if (out_flops == nullptr || std::isnan(timeout_seconds)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int32_t valid =
        validate_contraction_inputs(num_inputs, num_labels, label_sizes, input_offsets,
                                    input_labels, output_count, output_labels, false);
    if (valid != PHX_COMPUTE_OK) return valid;
    if (num_inputs > 24 || num_labels > 64) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if (num_inputs > 1 && (out_ssa_left == nullptr || out_ssa_right == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const Deadline deadline = Deadline::from_timeout(timeout_seconds);
    if (deadline.expired()) return PHX_COMPUTE_TIMEOUT;
    if (num_inputs == 1) {
      int64_t flops = 0;
      const int32_t st = compute_ssa_flops<uint64_t>(num_inputs, num_labels, label_sizes,
                                                     input_offsets, input_labels, output_count,
                                                     output_labels, nullptr, nullptr, flops);
      if (st != PHX_COMPUTE_OK) return st;
      *out_flops = flops;
      return PHX_COMPUTE_OK;
    }
    if (num_inputs == 2) {
      out_ssa_left[0] = 0;
      out_ssa_right[0] = 1;
      int64_t flops = 0;
      const int32_t st = compute_ssa_flops<uint64_t>(
          num_inputs, num_labels, label_sizes, input_offsets, input_labels, output_count,
          output_labels, out_ssa_left, out_ssa_right, flops);
      if (st != PHX_COMPUTE_OK) return st;
      *out_flops = flops;
      return PHX_COMPUTE_OK;
    }
    return ein_optimal_dp_u64(num_inputs, num_labels, label_sizes, input_offsets, input_labels,
                              output_count, output_labels, deadline, out_ssa_left, out_ssa_right,
                              out_flops);
  });
}

PHX_COMPUTE_API int32_t phx_compute_tn_hypergraph_path(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, int32_t max_trials, double imbalance, double temperature,
    int32_t reconfig_subtree_size, uint64_t seed, double timeout_seconds, int32_t* out_ssa_left,
    int32_t* out_ssa_right, double* out_log10_flops, double* out_log2_peak_size) {
  return guarded([&]() -> int32_t {
    if (std::isnan(timeout_seconds) || !std::isfinite(imbalance) || imbalance < 0.0 ||
        imbalance >= 0.5 || !std::isfinite(temperature) || temperature < 0.0 || max_trials < 1 ||
        reconfig_subtree_size < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int32_t valid =
        validate_contraction_inputs(num_inputs, num_labels, label_sizes, input_offsets,
                                    input_labels, output_count, output_labels, true);
    if (valid != PHX_COMPUTE_OK) return valid;
    if (num_inputs > 1 && (out_ssa_left == nullptr || out_ssa_right == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const Deadline deadline = Deadline::from_timeout(timeout_seconds);
    if (deadline.expired()) return PHX_COMPUTE_TIMEOUT;

    const auto n = static_cast<std::size_t>(num_inputs);
    const auto nl = static_cast<std::size_t>(num_labels);

    HyperNet net;
    net.num_inputs = static_cast<int32_t>(num_inputs);
    net.num_labels = static_cast<int32_t>(num_labels);
    net.log2_dims.resize(nl);
    for (std::size_t l = 0; l < nl; ++l) {
      net.log2_dims[l] = std::log2(static_cast<double>(label_sizes[l]));
    }
    net.is_output.assign(nl, 0);
    for (int64_t k = 0; k < output_count; ++k) {
      net.is_output[static_cast<std::size_t>(output_labels[k])] = 1;
    }
    net.input_labels.resize(n);
    net.total_label_occ.assign(nl, 0);
    for (std::size_t i = 0; i < n; ++i) {
      auto& labs = net.input_labels[i];
      for (int64_t k = input_offsets[i]; k < input_offsets[i + 1]; ++k) {
        labs.push_back(input_labels[k]);
      }
      std::sort(labs.begin(), labs.end());
      labs.erase(std::unique(labs.begin(), labs.end()), labs.end());
      for (const int32_t l : labs) {
        ++net.total_label_occ[static_cast<std::size_t>(l)];
      }
    }

    if (num_inputs == 1) {
      double l2 = 0.0;
      bool removed = false;
      for (const int32_t l : net.input_labels[0]) {
        l2 += net.log2_dims[static_cast<std::size_t>(l)];
        if (net.is_output[static_cast<std::size_t>(l)] == 0) {
          removed = true;
        }
      }
      const double total_log2_flops = l2 + (removed ? 1.0 : 0.0);
      if (out_log10_flops != nullptr) {
        *out_log10_flops = std::max(0.0, total_log2_flops) * std::log10(2.0);
      }
      if (out_log2_peak_size != nullptr) *out_log2_peak_size = l2;
      return PHX_COMPUTE_OK;
    }
    if (num_inputs == 2) {
      out_ssa_left[0] = 0;
      out_ssa_right[0] = 1;
      std::vector<BinaryTreeNode> nodes = {BinaryTreeNode{-1, -1, 0}, BinaryTreeNode{-1, -1, 1},
                                           BinaryTreeNode{0, 1, -1}};
      std::vector<std::vector<int32_t>> legs;
      std::vector<double> sf;
      TreeMetrics m;
      compute_tree_legs_and_metrics(net, nodes, 2, legs, sf, m);
      if (out_log10_flops != nullptr) {
        *out_log10_flops = std::max(0.0, m.total_log2_flops) * std::log10(2.0);
      }
      if (out_log2_peak_size != nullptr) *out_log2_peak_size = m.max_log2_size;
      return PHX_COMPUTE_OK;
    }

    std::vector<BinaryTreeNode> best_nodes;
    int32_t best_root = -1;
    TreeMetrics best_metrics{std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity()};

    auto consider_tree = [&](std::vector<BinaryTreeNode>& cand_nodes, int32_t cand_root) {
      std::vector<std::vector<int32_t>> legs;
      std::vector<double> sf;
      TreeMetrics m;
      compute_tree_legs_and_metrics(net, cand_nodes, cand_root, legs, sf, m);
      if (m.total_log2_flops < best_metrics.total_log2_flops ||
          (m.total_log2_flops == best_metrics.total_log2_flops &&
           m.max_log2_size < best_metrics.max_log2_size)) {
        best_metrics = m;
        best_nodes.swap(cand_nodes);
        best_root = cand_root;
      }
    };

    const ThreefryKey rng_key = threefry_key(seed);
    uint64_t rng_counter = 0;
    bool timed_out = false;

    // Trial 0: deterministic greedy baseline (temperature = 0).
    {
      std::vector<BinaryTreeNode> cand_nodes;
      const int32_t cand_root = build_boltzmann_greedy_tree(net, 0.0, rng_key, rng_counter,
                                                            deadline, cand_nodes, timed_out);
      if (timed_out) return PHX_COMPUTE_TIMEOUT;
      consider_tree(cand_nodes, cand_root);
    }

    std::vector<int32_t> all_verts(n);
    for (std::size_t i = 0; i < n; ++i)
      all_verts[i] = static_cast<int32_t>(i);

    for (int32_t trial = 1; trial < max_trials; ++trial) {
      if (deadline.expired()) break;
      std::vector<BinaryTreeNode> cand_nodes;
      int32_t cand_root = -1;
      if ((trial & 1) == 1) {
        // Recursive Fiduccia-Mattheyses hypergraph bipartitioning trial.
        cand_root = build_fm_tree(net, all_verts, imbalance, rng_key, rng_counter, deadline,
                                  cand_nodes, timed_out);
      } else {
        // Boltzmann randomized greedy trial.
        const double trial_temp = temperature * (0.25 + 0.75 * uniform_f64(rng_key, rng_counter++));
        cand_root = build_boltzmann_greedy_tree(net, trial_temp, rng_key, rng_counter, deadline,
                                                cand_nodes, timed_out);
      }
      if (timed_out) break;
      if (cand_root >= 0) {
        consider_tree(cand_nodes, cand_root);
      }
    }

    if (best_root < 0) return PHX_COMPUTE_TIMEOUT;

    if (reconfig_subtree_size >= 3 && !deadline.expired()) {
      reconfigure_tree(net, best_nodes, best_root, reconfig_subtree_size, deadline);
      std::vector<std::vector<int32_t>> legs;
      std::vector<double> sf;
      compute_tree_legs_and_metrics(net, best_nodes, best_root, legs, sf, best_metrics);
    }

    tree_to_ssa(best_nodes, best_root, static_cast<int32_t>(num_inputs), out_ssa_left,
                out_ssa_right);
    if (out_log10_flops != nullptr) {
      *out_log10_flops = std::max(0.0, best_metrics.total_log2_flops) * std::log10(2.0);
    }
    if (out_log2_peak_size != nullptr) {
      *out_log2_peak_size = best_metrics.max_log2_size;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tn_auto_slice(
    int64_t num_inputs, int64_t num_labels, const int64_t* label_sizes,
    const int64_t* input_offsets, const int32_t* input_labels, int64_t output_count,
    const int32_t* output_labels, const int32_t* ssa_left, const int32_t* ssa_right,
    int64_t target_max_elements, int64_t max_slices, int32_t max_sliced_labels,
    int32_t* out_sliced_count, int32_t* out_sliced_labels, int64_t* out_residual_max_elements,
    int64_t* out_total_slices, double* out_overhead_ratio) {
  return guarded([&]() -> int32_t {
    if (out_sliced_count == nullptr || target_max_elements < 1 || max_slices < 1 ||
        max_sliced_labels < 1) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (out_sliced_labels == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    const int32_t valid =
        validate_contraction_inputs(num_inputs, num_labels, label_sizes, input_offsets,
                                    input_labels, output_count, output_labels, true);
    if (valid != PHX_COMPUTE_OK) return valid;
    if (num_inputs > 1 && (ssa_left == nullptr || ssa_right == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const auto n = static_cast<std::size_t>(num_inputs);
    const auto nl = static_cast<std::size_t>(num_labels);
    std::vector<uint8_t> is_output(nl, 0);
    for (int64_t k = 0; k < output_count; ++k) {
      is_output[static_cast<std::size_t>(output_labels[k])] = 1;
    }

    // Replay SSA path to record every step's output legs and contraction union legs.
    std::vector<std::vector<int32_t>> ssa_legs;
    ssa_legs.reserve(2 * n);
    std::vector<int32_t> ref_count(nl, 0);
    for (std::size_t i = 0; i < n; ++i) {
      std::vector<int32_t> labs;
      for (int64_t k = input_offsets[i]; k < input_offsets[i + 1]; ++k) {
        labs.push_back(input_labels[k]);
      }
      std::sort(labs.begin(), labs.end());
      labs.erase(std::unique(labs.begin(), labs.end()), labs.end());
      for (const int32_t l : labs)
        ++ref_count[static_cast<std::size_t>(l)];
      ssa_legs.push_back(std::move(labs));
    }

    struct StepInfo {
      std::vector<int32_t> either;
      std::vector<int32_t> out;
      bool removed;
    };
    std::vector<StepInfo> steps;
    steps.reserve(n > 1 ? n - 1 : 0);
    std::vector<uint8_t> in_any_intermediate(nl, 0);

    std::vector<uint8_t> consumed(2 * n, 0);
    for (std::size_t s = 0; s + 1 < n; ++s) {
      const int32_t a = ssa_left[s];
      const int32_t b = ssa_right[s];
      if (a < 0 || b < 0 || a == b || static_cast<std::size_t>(a) >= ssa_legs.size() ||
          static_cast<std::size_t>(b) >= ssa_legs.size()) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (consumed[static_cast<std::size_t>(a)] != 0 ||
          consumed[static_cast<std::size_t>(b)] != 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
      consumed[static_cast<std::size_t>(a)] = 1;
      consumed[static_cast<std::size_t>(b)] = 1;
      const auto& la = ssa_legs[static_cast<std::size_t>(a)];
      const auto& lb = ssa_legs[static_cast<std::size_t>(b)];
      for (const int32_t l : la)
        --ref_count[static_cast<std::size_t>(l)];
      for (const int32_t l : lb)
        --ref_count[static_cast<std::size_t>(l)];

      std::vector<int32_t> either;
      std::set_union(la.begin(), la.end(), lb.begin(), lb.end(), std::back_inserter(either));
      std::vector<int32_t> out;
      for (const int32_t l : either) {
        if (is_output[static_cast<std::size_t>(l)] != 0 ||
            ref_count[static_cast<std::size_t>(l)] > 0) {
          out.push_back(l);
          in_any_intermediate[static_cast<std::size_t>(l)] = 1;
        }
      }
      const bool removed = out.size() < either.size();
      for (const int32_t l : out)
        ++ref_count[static_cast<std::size_t>(l)];
      ssa_legs.push_back(out);
      steps.push_back(StepInfo{std::move(either), std::move(out), removed});
    }

    std::vector<double> log2_dims(nl);
    for (std::size_t l = 0; l < nl; ++l) {
      log2_dims[l] = std::log2(static_cast<double>(label_sizes[l]));
    }
    const double target_log2 = std::log2(static_cast<double>(target_max_elements));

    std::vector<uint8_t> sliced(nl, 0);
    auto evaluate_state = [&](int32_t extra_slice, double& out_max_l2, int64_t& out_max_i64,
                              double& out_log2_flops, int32_t& out_over_count) {
      out_max_l2 = 0.0;
      out_max_i64 = 1;
      out_log2_flops = -std::numeric_limits<double>::infinity();
      out_over_count = 0;
      for (const StepInfo& st : steps) {
        double out_l2 = 0.0;
        int64_t out_i64 = 1;
        bool i64_ok = true;
        for (const int32_t l : st.out) {
          if (sliced[static_cast<std::size_t>(l)] != 0 || l == extra_slice) continue;
          out_l2 += log2_dims[static_cast<std::size_t>(l)];
          if (i64_ok && !checked_mul_i64(out_i64, label_sizes[l], out_i64)) {
            i64_ok = false;
            out_i64 = std::numeric_limits<int64_t>::max();
          }
        }
        if (out_l2 > out_max_l2) out_max_l2 = out_l2;
        if (out_i64 > out_max_i64) out_max_i64 = out_i64;
        if (out_i64 > target_max_elements || out_l2 > target_log2 + 1e-12) ++out_over_count;

        double either_l2 = 0.0;
        for (const int32_t l : st.either) {
          if (sliced[static_cast<std::size_t>(l)] != 0 || l == extra_slice) continue;
          either_l2 += log2_dims[static_cast<std::size_t>(l)];
        }
        out_log2_flops = log2_add(out_log2_flops, either_l2 + (st.removed ? 1.0 : 0.0));
      }
    };

    double cur_max_l2 = 0.0;
    int64_t cur_max_i64 = 1;
    double orig_log2_flops = -std::numeric_limits<double>::infinity();
    int32_t cur_over = 0;
    evaluate_state(-1, cur_max_l2, cur_max_i64, orig_log2_flops, cur_over);
    double cur_log2_flops = orig_log2_flops;

    int64_t total_slices = 1;
    std::vector<int32_t> chosen;
    chosen.reserve(static_cast<std::size_t>(max_sliced_labels));

    while (cur_max_i64 > target_max_elements &&
           static_cast<int32_t>(chosen.size()) < max_sliced_labels) {
      int32_t best_label = -1;
      double best_log2_score = std::numeric_limits<double>::infinity();
      double best_new_l2 = cur_max_l2;
      int64_t best_new_i64 = cur_max_i64;
      double best_new_log2_flops = cur_log2_flops;
      int32_t best_new_over = cur_over;

      for (std::size_t l = 0; l < nl; ++l) {
        if (sliced[l] != 0 || is_output[l] != 0 || in_any_intermediate[l] == 0) continue;
        const int64_t dim = label_sizes[l];
        if (dim <= 1) continue;
        int64_t cand_slices = 0;
        if (!checked_mul_i64(total_slices, dim, cand_slices) || cand_slices > max_slices) continue;

        double cand_l2 = 0.0;
        int64_t cand_i64 = 1;
        double cand_log2_flops = -std::numeric_limits<double>::infinity();
        int32_t cand_over = 0;
        evaluate_state(static_cast<int32_t>(l), cand_l2, cand_i64, cand_log2_flops, cand_over);
        const double l2_saved = cur_max_l2 - cand_l2;
        if (l2_saved <= 1e-12 && cand_over >= cur_over) continue;

        const double reduction_metric = l2_saved > 1e-12 ? l2_saved : 1e-6;
        const double log2_score = std::log2(static_cast<double>(cand_slices)) + cand_log2_flops -
                                  std::log2(reduction_metric);

        bool better = false;
        if (best_label < 0) {
          better = true;
        } else if (log2_score < best_log2_score - 1e-12) {
          better = true;
        } else if (std::abs(log2_score - best_log2_score) <= 1e-12) {
          if (cand_l2 < best_new_l2 - 1e-12) {
            better = true;
          } else if (std::abs(cand_l2 - best_new_l2) <= 1e-12 && dim < label_sizes[best_label]) {
            better = true;
          }
        }
        if (better) {
          best_label = static_cast<int32_t>(l);
          best_log2_score = log2_score;
          best_new_l2 = cand_l2;
          best_new_i64 = cand_i64;
          best_new_log2_flops = cand_log2_flops;
          best_new_over = cand_over;
        }
      }

      if (best_label < 0) break;
      sliced[static_cast<std::size_t>(best_label)] = 1;
      chosen.push_back(best_label);
      total_slices *= label_sizes[best_label];
      cur_max_l2 = best_new_l2;
      cur_max_i64 = best_new_i64;
      cur_log2_flops = best_new_log2_flops;
      cur_over = best_new_over;
    }

    *out_sliced_count = static_cast<int32_t>(chosen.size());
    for (std::size_t i = 0; i < chosen.size(); ++i) {
      out_sliced_labels[i] = chosen[i];
    }
    if (out_residual_max_elements != nullptr) *out_residual_max_elements = cur_max_i64;
    if (out_total_slices != nullptr) *out_total_slices = total_slices;
    if (out_overhead_ratio != nullptr) {
      *out_overhead_ratio = std::isfinite(orig_log2_flops)
                                ? std::exp2(std::log2(static_cast<double>(total_slices)) +
                                            cur_log2_flops - orig_log2_flops)
                                : 1.0;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_pgm_elimination_order(
    int64_t num_vars, int64_t num_factors, const int64_t* factor_offsets,
    const int32_t* factor_vars, const int64_t* cardinalities, int32_t ordering_mode,
    const int32_t* given_order, int32_t preserve_multiplicity, int32_t build_junction_tree,
    phx_pgm_elim_summary* out_summary, phx_pgm_elim_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (out_summary == nullptr || out_result == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vars < 0 || num_factors < 0 || num_vars > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (ordering_mode < 0 || ordering_mode > 2) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vars > 0 && cardinalities == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_factors > 0 && factor_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (ordering_mode == 2 && num_vars > 0 && given_order == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    for (int64_t v = 0; v < num_vars; ++v) {
      if (cardinalities[v] < 1) return PHX_COMPUTE_RANGE_ERROR;
    }

    std::vector<std::vector<int32_t>> initial_scopes;
    initial_scopes.reserve(static_cast<std::size_t>(num_factors + num_vars));
    if (num_factors > 0) {
      if (factor_offsets[0] != 0) return PHX_COMPUTE_INVALID_INPUT;
      for (int64_t f = 0; f < num_factors; ++f) {
        if (factor_offsets[f + 1] < factor_offsets[f]) return PHX_COMPUTE_INVALID_INPUT;
      }
      const int64_t total_fv = factor_offsets[num_factors];
      if (!addressable(total_fv, 1, sizeof(int32_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      if (total_fv > 0 && factor_vars == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      for (int64_t f = 0; f < num_factors; ++f) {
        std::vector<int32_t> s;
        for (int64_t k = factor_offsets[f]; k < factor_offsets[f + 1]; ++k) {
          const int32_t v = factor_vars[k];
          if (v < 0 || static_cast<int64_t>(v) >= num_vars) return PHX_COMPUTE_RANGE_ERROR;
          s.push_back(v);
        }
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        initial_scopes.push_back(std::move(s));
      }
    }
    for (int64_t v = 0; v < num_vars; ++v) {
      initial_scopes.push_back({static_cast<int32_t>(v)});
    }

    const auto nv = static_cast<std::size_t>(num_vars);
    std::vector<int32_t> order;
    if (num_vars == 0) {
      phx_pgm_elim_summary summary{};
      summary.treewidth = 0;
      summary.max_workspace_elements = 1;
      *out_summary = summary;
      auto res = std::make_unique<phx_pgm_elim_result>();
      res->induced_offsets.push_back(0);
      res->clique_offsets.push_back(0);
      res->separator_offsets.push_back(0);
      *out_result = res.release();
      return PHX_COMPUTE_OK;
    }

    if (ordering_mode == 2) {
      order.assign(given_order, given_order + nv);
      std::vector<uint8_t> seen(nv, 0);
      for (const int32_t v : order) {
        if (v < 0 || static_cast<int64_t>(v) >= num_vars ||
            seen[static_cast<std::size_t>(v)] != 0) {
          return PHX_COMPUTE_INVALID_INPUT;
        }
        seen[static_cast<std::size_t>(v)] = 1;
      }
    } else if (preserve_multiplicity == 0) {
      pgm_order_distinct_fill(num_vars, initial_scopes, ordering_mode, order);
    } else {
      pgm_order_preserve_multiplicity(num_vars, initial_scopes, ordering_mode, order);
    }

    // Replay elimination order to extract exact induced scopes, treewidth, and workspace.
    std::vector<std::vector<int32_t>> active = initial_scopes;
    std::vector<uint8_t> scope_alive(active.size(), 1);
    std::vector<std::vector<int32_t>> var_scopes(nv);
    for (std::size_t sid = 0; sid < active.size(); ++sid) {
      for (const int32_t v : active[sid]) {
        var_scopes[static_cast<std::size_t>(v)].push_back(static_cast<int32_t>(sid));
      }
    }

    std::vector<std::vector<int32_t>> induced(nv);
    int32_t treewidth = 0;
    int64_t max_workspace = 1;
    std::vector<uint32_t> union_mark(nv, 0);
    uint32_t mark_id = 0;

    for (std::size_t step = 0; step < nv; ++step) {
      const int32_t v = order[step];
      ++mark_id;
      std::vector<int32_t> clique;
      clique.push_back(v);
      union_mark[static_cast<std::size_t>(v)] = mark_id;
      for (const int32_t sid : var_scopes[static_cast<std::size_t>(v)]) {
        const auto usid = static_cast<std::size_t>(sid);
        if (scope_alive[usid] == 0) continue;
        scope_alive[usid] = 0;
        for (const int32_t u : active[usid]) {
          const auto uu = static_cast<std::size_t>(u);
          if (union_mark[uu] != mark_id) {
            union_mark[uu] = mark_id;
            clique.push_back(u);
          }
        }
      }
      std::sort(clique.begin(), clique.end());
      int64_t ws = 1;
      for (const int32_t u : clique) {
        if (!checked_mul_i64(ws, cardinalities[u], ws)) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
      }
      if (ws > max_workspace) max_workspace = ws;
      treewidth = std::max<int32_t>(treewidth, static_cast<int32_t>(clique.size()) - 1);

      std::vector<int32_t> rem;
      rem.reserve(clique.size() - 1);
      for (const int32_t u : clique) {
        if (u != v) rem.push_back(u);
      }
      induced[step] = std::move(clique);
      if (!rem.empty()) {
        const auto new_sid = static_cast<int32_t>(active.size());
        for (const int32_t u : rem) {
          var_scopes[static_cast<std::size_t>(u)].push_back(new_sid);
        }
        active.push_back(std::move(rem));
        scope_alive.push_back(1);
      }
    }

    auto res = std::make_unique<phx_pgm_elim_result>();
    res->order = std::move(order);
    res->induced_offsets.resize(nv + 1);
    int64_t cursor = 0;
    for (std::size_t i = 0; i < nv; ++i) {
      res->induced_offsets[i] = cursor;
      res->induced_vars.insert(res->induced_vars.end(), induced[i].begin(), induced[i].end());
      cursor += static_cast<int64_t>(induced[i].size());
    }
    res->induced_offsets[nv] = cursor;

    phx_pgm_elim_summary summary{};
    summary.treewidth = treewidth;
    summary.max_workspace_elements = max_workspace;
    summary.total_induced_entries = cursor;

    if (build_junction_tree != 0) {
      const int32_t jt_st = build_junction_tree_from_scopes(num_vars, induced, *res, summary);
      if (jt_st != PHX_COMPUTE_OK) return jt_st;
    } else {
      res->clique_offsets.push_back(0);
      res->separator_offsets.push_back(0);
    }

    *out_summary = summary;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_pgm_junction_tree(int64_t num_vars, int64_t num_scopes,
                                                      const int64_t* scope_offsets,
                                                      const int32_t* scope_vars,
                                                      phx_pgm_elim_summary* out_summary,
                                                      phx_pgm_elim_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (out_summary == nullptr || out_result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (num_vars < 0 || num_scopes < 0 || num_vars > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_scopes == 0) {
      phx_pgm_elim_summary summary{};
      *out_summary = summary;
      auto res = std::make_unique<phx_pgm_elim_result>();
      res->induced_offsets.push_back(0);
      res->clique_offsets.push_back(0);
      res->separator_offsets.push_back(0);
      *out_result = res.release();
      return PHX_COMPUTE_OK;
    }
    if (scope_offsets == nullptr || scope_offsets[0] != 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (int64_t i = 0; i < num_scopes; ++i) {
      if (scope_offsets[i + 1] < scope_offsets[i]) return PHX_COMPUTE_INVALID_INPUT;
    }
    const int64_t total = scope_offsets[num_scopes];
    if (!addressable(total, 1, sizeof(int32_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (total > 0 && scope_vars == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    std::vector<std::vector<int32_t>> scopes(static_cast<std::size_t>(num_scopes));
    for (int64_t i = 0; i < num_scopes; ++i) {
      auto& s = scopes[static_cast<std::size_t>(i)];
      for (int64_t k = scope_offsets[i]; k < scope_offsets[i + 1]; ++k) {
        const int32_t v = scope_vars[k];
        if (v < 0 || static_cast<int64_t>(v) >= num_vars) return PHX_COMPUTE_RANGE_ERROR;
        s.push_back(v);
      }
      std::sort(s.begin(), s.end());
      s.erase(std::unique(s.begin(), s.end()), s.end());
    }

    auto res = std::make_unique<phx_pgm_elim_result>();
    res->induced_offsets.push_back(0);
    phx_pgm_elim_summary summary{};
    const int32_t jt_st = build_junction_tree_from_scopes(num_vars, scopes, *res, summary);
    if (jt_st != PHX_COMPUTE_OK) return jt_st;
    *out_summary = summary;
    *out_result = res.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_pgm_elimination_copy(
    const phx_pgm_elim_result* result, int32_t* out_order, int64_t* out_induced_offsets,
    int32_t* out_induced_vars, int64_t* out_clique_offsets, int32_t* out_clique_vars,
    int64_t* out_separator_offsets, int32_t* out_separator_vars, int32_t* out_parents) {
  return guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_order != nullptr && !result->order.empty()) {
      std::copy(result->order.begin(), result->order.end(), out_order);
    }
    if (out_induced_offsets != nullptr) {
      std::copy(result->induced_offsets.begin(), result->induced_offsets.end(),
                out_induced_offsets);
      if (!result->induced_vars.empty()) {
        if (out_induced_vars == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
        std::copy(result->induced_vars.begin(), result->induced_vars.end(), out_induced_vars);
      }
    }
    if (out_clique_offsets != nullptr) {
      std::copy(result->clique_offsets.begin(), result->clique_offsets.end(), out_clique_offsets);
      if (!result->clique_vars.empty()) {
        if (out_clique_vars == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
        std::copy(result->clique_vars.begin(), result->clique_vars.end(), out_clique_vars);
      }
    }
    if (out_separator_offsets != nullptr) {
      std::copy(result->separator_offsets.begin(), result->separator_offsets.end(),
                out_separator_offsets);
      if (!result->separator_vars.empty()) {
        if (out_separator_vars == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
        std::copy(result->separator_vars.begin(), result->separator_vars.end(), out_separator_vars);
      }
    }
    if (out_parents != nullptr && !result->parents.empty()) {
      std::copy(result->parents.begin(), result->parents.end(), out_parents);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_pgm_elimination_free(phx_pgm_elim_result* result) {
  delete result;
}

}  // extern "C"
