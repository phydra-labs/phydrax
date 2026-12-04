//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Exact sparse TDA column reduction (F_2 & general F_p, with and without
// Chen-Kerber clearing), exact Elder-rule H0 union-find persistence,
// overflow-checked sparse integral Morse unit cancellation, and dense F_p
// matrix multiplication, inversion, and RREF rank.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_graph_tda.h"

struct phx_tda_reduction_result {
  int64_t num_cols = 0;
  int32_t track_transformations = 0;
  std::vector<int64_t> reduced_offsets;
  std::vector<int32_t> reduced_rows;
  std::vector<int64_t> reduced_vals;
  std::vector<int64_t> transform_offsets;
  std::vector<int32_t> transform_rows;
  std::vector<int64_t> transform_vals;
  std::vector<int32_t> pivot_rows;
  std::vector<int32_t> pivot_cols;
  std::vector<int32_t> zero_cols;
};

struct phx_tda_morse_result {
  std::vector<int32_t> rows;
  std::vector<int32_t> cols;
  std::vector<int64_t> vals;
};

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::FlatHashMap;
using phx::compute::guarded;

constexpr int64_t kMaxPrime = 2147483647LL;

inline int64_t mod_norm(int64_t value, int64_t p) noexcept {
  const int64_t rem = value % p;
  return rem < 0 ? rem + p : rem;
}

inline uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
  uint64_t result = 1;
  uint64_t cur = base % mod;
  while (exp > 0) {
    if ((exp & 1ULL) != 0ULL) {
      result = (result * cur) % mod;
    }
    cur = (cur * cur) % mod;
    exp >>= 1U;
  }
  return result;
}

// Deterministic Miller-Rabin exact for all n < 4,759,123,141 (covers all 32-bit primes).
bool is_prime_32(int64_t n) noexcept {
  if (n < 2 || n > kMaxPrime) return false;
  if (n == 2 || n == 3 || n == 5 || n == 7) return true;
  if ((n % 2) == 0 || (n % 3) == 0 || (n % 5) == 0 || (n % 7) == 0) return false;
  const uint64_t un = static_cast<uint64_t>(n);
  uint64_t d = un - 1;
  int s = 0;
  while ((d & 1ULL) == 0ULL) {
    d >>= 1U;
    ++s;
  }
  constexpr uint64_t kWitnesses[3] = {2ULL, 7ULL, 61ULL};
  for (const uint64_t a : kWitnesses) {
    if (a % un == 0ULL) continue;
    uint64_t x = mod_pow_u64(a, d, un);
    if (x == 1ULL || x == un - 1ULL) continue;
    bool composite = true;
    for (int r = 1; r < s; ++r) {
      x = (x * x) % un;
      if (x == un - 1ULL) {
        composite = false;
        break;
      }
    }
    if (composite) return false;
  }
  return true;
}

bool mod_inv(int64_t a, int64_t p, int64_t& out_inv) noexcept {
  int64_t t = 0;
  int64_t new_t = 1;
  int64_t r = p;
  int64_t new_r = mod_norm(a, p);
  while (new_r != 0) {
    const int64_t q = r / new_r;
    const int64_t tmp_t = t - q * new_t;
    t = new_t;
    new_t = tmp_t;
    const int64_t tmp_r = r - q * new_r;
    r = new_r;
    new_r = tmp_r;
  }
  if (r != 1) return false;
  out_inv = t < 0 ? t + p : t;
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

// Lookup helper for pivot -> column owner supporting both dense and huge sparse row spaces.
class PivotTable {
 public:
  PivotTable(int64_t num_rows, int64_t num_cols) {
    const int64_t dense_cap = std::max<int64_t>(4096, num_cols * 4);
    if (num_rows <= dense_cap) {
      use_dense_ = true;
      dense_.assign(static_cast<std::size_t>(num_rows), -1);
    } else {
      use_dense_ = false;
      sparse_.reserve(static_cast<std::size_t>(std::min<int64_t>(num_cols, num_rows)));
    }
  }

  int32_t get(int32_t pivot) const noexcept {
    if (use_dense_) {
      return dense_[static_cast<std::size_t>(pivot)];
    }
    const auto it = sparse_.find(pivot);
    return it == sparse_.end() ? -1 : it->second;
  }

  void set(int32_t pivot, int32_t owner) {
    if (use_dense_) {
      dense_[static_cast<std::size_t>(pivot)] = owner;
    } else {
      sparse_[pivot] = owner;
    }
    ++count_;
  }

  int64_t size() const noexcept { return count_; }

  void collect_sorted(std::vector<int32_t>& out_rows, std::vector<int32_t>& out_cols) const {
    out_rows.clear();
    out_cols.clear();
    out_rows.reserve(static_cast<std::size_t>(count_));
    out_cols.reserve(static_cast<std::size_t>(count_));
    if (use_dense_) {
      for (std::size_t r = 0; r < dense_.size(); ++r) {
        if (dense_[r] >= 0) {
          out_rows.push_back(static_cast<int32_t>(r));
          out_cols.push_back(dense_[r]);
        }
      }
    } else {
      std::vector<std::pair<int32_t, int32_t>> pairs;
      pairs.reserve(sparse_.size());
      for (const auto& entry : sparse_) {
        pairs.emplace_back(entry.first, entry.second);
      }
      std::sort(pairs.begin(), pairs.end(),
                [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
      for (const auto& entry : pairs) {
        out_rows.push_back(entry.first);
        out_cols.push_back(entry.second);
      }
    }
  }

 private:
  bool use_dense_ = true;
  int64_t count_ = 0;
  std::vector<int32_t> dense_;
  FlatHashMap<int32_t, int32_t> sparse_;
};

// Sorted-vector symmetric difference (XOR) over F_2.
void xor_sorted(std::vector<int32_t>& target, const std::vector<int32_t>& source,
                std::vector<int32_t>& scratch) {
  scratch.clear();
  scratch.reserve(target.size() + source.size());
  std::size_t i = 0;
  std::size_t j = 0;
  const std::size_t nt = target.size();
  const std::size_t ns = source.size();
  while (i < nt && j < ns) {
    const int32_t a = target[i];
    const int32_t b = source[j];
    if (a < b) {
      scratch.push_back(a);
      ++i;
    } else if (b < a) {
      scratch.push_back(b);
      ++j;
    } else {
      ++i;
      ++j;
    }
  }
  while (i < nt) {
    scratch.push_back(target[i++]);
  }
  while (j < ns) {
    scratch.push_back(source[j++]);
  }
  target.swap(scratch);
}

struct FpEntry {
  int32_t row;
  int32_t val;
};

// target <- target - factor * source (mod p), both sorted by ascending row.
void sub_scaled_fp(std::vector<FpEntry>& target, const std::vector<FpEntry>& source, int64_t factor,
                   int64_t p, std::vector<FpEntry>& scratch) {
  scratch.clear();
  scratch.reserve(target.size() + source.size());
  std::size_t i = 0;
  std::size_t j = 0;
  const std::size_t nt = target.size();
  const std::size_t ns = source.size();
  while (i < nt && j < ns) {
    const int32_t ra = target[i].row;
    const int32_t rb = source[j].row;
    if (ra < rb) {
      scratch.push_back(target[i++]);
    } else if (rb < ra) {
      const int64_t prod = (factor * static_cast<int64_t>(source[j].val)) % p;
      const int64_t val = prod == 0 ? 0 : (p - prod);
      if (val != 0) {
        scratch.push_back(FpEntry{rb, static_cast<int32_t>(val)});
      }
      ++j;
    } else {
      const int64_t prod = (factor * static_cast<int64_t>(source[j].val)) % p;
      int64_t val = static_cast<int64_t>(target[i].val) - prod;
      if (val < 0) val += p;
      if (val != 0) {
        scratch.push_back(FpEntry{ra, static_cast<int32_t>(val)});
      }
      ++i;
      ++j;
    }
  }
  while (i < nt) {
    scratch.push_back(target[i++]);
  }
  while (j < ns) {
    const int64_t prod = (factor * static_cast<int64_t>(source[j].val)) % p;
    const int64_t val = prod == 0 ? 0 : (p - prod);
    if (val != 0) {
      scratch.push_back(FpEntry{source[j].row, static_cast<int32_t>(val)});
    }
    ++j;
  }
  target.swap(scratch);
}

void normalize_f2_column(const int32_t* rows, const int64_t* vals, int64_t begin, int64_t end,
                         std::vector<int32_t>& out) {
  out.clear();
  if (begin >= end) return;
  out.reserve(static_cast<std::size_t>(end - begin));
  for (int64_t k = begin; k < end; ++k) {
    const int64_t v = vals == nullptr ? 1LL : (vals[k] & 1LL);
    if (v != 0) {
      out.push_back(rows[k]);
    }
  }
  if (out.size() <= 1) return;
  std::sort(out.begin(), out.end());
  // Coalesce duplicates mod 2.
  std::size_t write = 0;
  std::size_t read = 0;
  while (read < out.size()) {
    const int32_t r = out[read];
    std::size_t count = 0;
    while (read < out.size() && out[read] == r) {
      ++read;
      ++count;
    }
    if ((count & 1U) != 0U) {
      out[write++] = r;
    }
  }
  out.resize(write);
}

void normalize_fp_column(const int32_t* rows, const int64_t* vals, int64_t begin, int64_t end,
                         int64_t p, std::vector<FpEntry>& out) {
  out.clear();
  if (begin >= end) return;
  out.reserve(static_cast<std::size_t>(end - begin));
  for (int64_t k = begin; k < end; ++k) {
    const int64_t v = mod_norm(vals[k], p);
    if (v != 0) {
      out.push_back(FpEntry{rows[k], static_cast<int32_t>(v)});
    }
  }
  if (out.size() <= 1) return;
  std::sort(out.begin(), out.end(),
            [](const FpEntry& a, const FpEntry& b) { return a.row < b.row; });
  std::size_t write = 0;
  std::size_t read = 0;
  while (read < out.size()) {
    const int32_t r = out[read].row;
    int64_t acc = 0;
    while (read < out.size() && out[read].row == r) {
      acc += static_cast<int64_t>(out[read].val);
      if (acc >= p) acc -= p;
      ++read;
    }
    if (acc != 0) {
      out[write++] = FpEntry{r, static_cast<int32_t>(acc)};
    }
  }
  out.resize(write);
}

int32_t charge_ops(int64_t& ops, int64_t delta, int64_t max_ops,
                   phx_tda_reduction_stats& stats) noexcept {
  if (delta > max_ops - ops) {
    ops = max_ops + 1;
    stats.operations = ops;
    stats.exceeded_limit = 1;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  ops += delta;
  return PHX_COMPUTE_OK;
}

int32_t reduce_f2_impl(int64_t num_rows, int64_t num_cols, const int64_t* col_offsets,
                       const int32_t* row_indices, const int64_t* values,
                       int32_t track_transformations, int32_t use_clearing,
                       const int32_t* col_degrees, int64_t max_operations,
                       int64_t max_reduction_entries, int64_t max_representative_entries,
                       int64_t initial_operations, int64_t initial_peak_entries,
                       int64_t initial_representative_entries, phx_tda_reduction_stats* out_stats,
                       phx_tda_reduction_result** out_result) {
  const auto ncols = static_cast<std::size_t>(num_cols);
  std::vector<std::vector<int32_t>> reduced(ncols);
  std::vector<std::vector<int32_t>> transforms;
  if (track_transformations != 0) {
    transforms.resize(ncols);
  }
  PivotTable pivots(num_rows, num_cols);
  std::vector<int32_t> zero_cols;
  std::vector<int32_t> scratch;
  std::vector<int32_t> col;
  std::vector<int32_t> transform;

  int64_t ops = initial_operations;
  int64_t peak_entries = initial_peak_entries;
  int64_t rep_entries = initial_representative_entries;
  int64_t running_reduced = 0;
  int64_t running_transforms = 0;

  phx_tda_reduction_stats stats{};
  stats.operations = ops;
  stats.peak_entries = peak_entries;
  stats.representative_entries = rep_entries;

  auto process_column = [&](int32_t c_idx) -> int32_t {
    const auto c = static_cast<std::size_t>(c_idx);
    normalize_f2_column(row_indices, values, col_offsets[c], col_offsets[c + 1], col);
    if (track_transformations != 0) {
      transform.clear();
      transform.push_back(c_idx);
    }
    while (!col.empty()) {
      const int32_t pivot = col.back();
      const int32_t owner = pivots.get(pivot);
      if (owner < 0) {
        // Monic scaling count matches Python _scale(column, inverse, ...) even over F_2.
        int32_t st = charge_ops(ops, static_cast<int64_t>(col.size()), max_operations, stats);
        if (st != PHX_COMPUTE_OK) return st;
        if (track_transformations != 0) {
          st = charge_ops(ops, static_cast<int64_t>(transform.size()), max_operations, stats);
          if (st != PHX_COMPUTE_OK) return st;
        }
        pivots.set(pivot, c_idx);
        break;
      }
      const auto& owner_col = reduced[static_cast<std::size_t>(owner)];
      int32_t st = charge_ops(ops, static_cast<int64_t>(owner_col.size()), max_operations, stats);
      if (st != PHX_COMPUTE_OK) return st;
      xor_sorted(col, owner_col, scratch);
      if (track_transformations != 0) {
        const auto& owner_tr = transforms[static_cast<std::size_t>(owner)];
        st = charge_ops(ops, static_cast<int64_t>(owner_tr.size()), max_operations, stats);
        if (st != PHX_COMPUTE_OK) return st;
        xor_sorted(transform, owner_tr, scratch);
      }
    }
    if (col.empty()) {
      zero_cols.push_back(c_idx);
    }
    reduced[c] = col;
    running_reduced += static_cast<int64_t>(reduced[c].size());
    if (running_reduced > peak_entries) peak_entries = running_reduced;
    if (peak_entries > max_reduction_entries) {
      stats.operations = ops;
      stats.peak_entries = peak_entries;
      stats.representative_entries = rep_entries;
      stats.exceeded_limit = 2;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (track_transformations != 0) {
      transforms[c] = transform;
      running_transforms += static_cast<int64_t>(transforms[c].size());
      if (running_transforms > rep_entries) rep_entries = running_transforms;
      if (rep_entries > max_representative_entries) {
        stats.operations = ops;
        stats.peak_entries = peak_entries;
        stats.representative_entries = rep_entries;
        stats.exceeded_limit = 3;
        return PHX_COMPUTE_CAPACITY_EXCEEDED;
      }
    }
    return PHX_COMPUTE_OK;
  };

  if (use_clearing == 0) {
    for (int64_t c = 0; c < num_cols; ++c) {
      const int32_t st = process_column(static_cast<int32_t>(c));
      if (st != PHX_COMPUTE_OK) {
        *out_stats = stats;
        return st;
      }
    }
  } else {
    std::vector<int32_t> order(ncols);
    for (std::size_t c = 0; c < ncols; ++c) {
      order[c] = static_cast<int32_t>(c);
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int32_t da = col_degrees[a];
      const int32_t db = col_degrees[b];
      if (da != db) return da > db;
      return a < b;
    });
    std::vector<uint8_t> cleared(ncols, 0);
    for (const int32_t c_idx : order) {
      const auto c = static_cast<std::size_t>(c_idx);
      if (cleared[c] != 0) {
        zero_cols.push_back(c_idx);
        continue;
      }
      const int32_t st = process_column(c_idx);
      if (st != PHX_COMPUTE_OK) {
        *out_stats = stats;
        return st;
      }
      const auto& rc = reduced[c];
      if (!rc.empty()) {
        const int32_t piv = rc.back();
        if (piv >= 0 && static_cast<int64_t>(piv) < num_cols) {
          cleared[static_cast<std::size_t>(piv)] = 1;
        }
      }
    }
    std::sort(zero_cols.begin(), zero_cols.end());
  }

  stats.operations = ops;
  stats.peak_entries = peak_entries;
  stats.representative_entries = rep_entries;
  stats.reduced_nnz = running_reduced;
  stats.transform_nnz = running_transforms;
  stats.pivot_count = pivots.size();
  stats.zero_count = static_cast<int64_t>(zero_cols.size());
  stats.exceeded_limit = 0;
  *out_stats = stats;

  if (out_result != nullptr) {
    auto handle = std::make_unique<phx_tda_reduction_result>();
    handle->num_cols = num_cols;
    handle->track_transformations = track_transformations;
    handle->reduced_offsets.resize(ncols + 1);
    handle->reduced_rows.reserve(static_cast<std::size_t>(running_reduced));
    handle->reduced_vals.reserve(static_cast<std::size_t>(running_reduced));
    int64_t cursor = 0;
    for (std::size_t c = 0; c < ncols; ++c) {
      handle->reduced_offsets[c] = cursor;
      for (const int32_t r : reduced[c]) {
        handle->reduced_rows.push_back(r);
        handle->reduced_vals.push_back(1LL);
      }
      cursor += static_cast<int64_t>(reduced[c].size());
    }
    handle->reduced_offsets[ncols] = cursor;

    if (track_transformations != 0) {
      handle->transform_offsets.resize(ncols + 1);
      handle->transform_rows.reserve(static_cast<std::size_t>(running_transforms));
      handle->transform_vals.reserve(static_cast<std::size_t>(running_transforms));
      int64_t tcur = 0;
      for (std::size_t c = 0; c < ncols; ++c) {
        handle->transform_offsets[c] = tcur;
        for (const int32_t r : transforms[c]) {
          handle->transform_rows.push_back(r);
          handle->transform_vals.push_back(1LL);
        }
        tcur += static_cast<int64_t>(transforms[c].size());
      }
      handle->transform_offsets[ncols] = tcur;
    }

    pivots.collect_sorted(handle->pivot_rows, handle->pivot_cols);
    handle->zero_cols = std::move(zero_cols);
    *out_result = handle.release();
  }
  return PHX_COMPUTE_OK;
}

int32_t reduce_fp_impl(int64_t num_rows, int64_t num_cols, const int64_t* col_offsets,
                       const int32_t* row_indices, const int64_t* values, int64_t p,
                       int32_t track_transformations, int32_t use_clearing,
                       const int32_t* col_degrees, int64_t max_operations,
                       int64_t max_reduction_entries, int64_t max_representative_entries,
                       int64_t initial_operations, int64_t initial_peak_entries,
                       int64_t initial_representative_entries, phx_tda_reduction_stats* out_stats,
                       phx_tda_reduction_result** out_result) {
  const auto ncols = static_cast<std::size_t>(num_cols);
  std::vector<std::vector<FpEntry>> reduced(ncols);
  std::vector<std::vector<FpEntry>> transforms;
  if (track_transformations != 0) {
    transforms.resize(ncols);
  }
  PivotTable pivots(num_rows, num_cols);
  std::vector<int32_t> zero_cols;
  std::vector<FpEntry> scratch;
  std::vector<FpEntry> col;
  std::vector<FpEntry> transform;

  int64_t ops = initial_operations;
  int64_t peak_entries = initial_peak_entries;
  int64_t rep_entries = initial_representative_entries;
  int64_t running_reduced = 0;
  int64_t running_transforms = 0;

  phx_tda_reduction_stats stats{};
  stats.operations = ops;
  stats.peak_entries = peak_entries;
  stats.representative_entries = rep_entries;

  auto scale_vec = [&](std::vector<FpEntry>& vec, int64_t scale) -> int32_t {
    const int32_t st = charge_ops(ops, static_cast<int64_t>(vec.size()), max_operations, stats);
    if (st != PHX_COMPUTE_OK) return st;
    if (scale != 1) {
      for (FpEntry& entry : vec) {
        entry.val = static_cast<int32_t>((static_cast<int64_t>(entry.val) * scale) % p);
      }
    }
    return PHX_COMPUTE_OK;
  };

  auto process_column = [&](int32_t c_idx) -> int32_t {
    const auto c = static_cast<std::size_t>(c_idx);
    normalize_fp_column(row_indices, values, col_offsets[c], col_offsets[c + 1], p, col);
    if (track_transformations != 0) {
      transform.clear();
      transform.push_back(FpEntry{c_idx, 1});
    }
    while (!col.empty()) {
      const int32_t pivot = col.back().row;
      const int32_t owner = pivots.get(pivot);
      if (owner < 0) {
        int64_t inv = 0;
        if (!mod_inv(static_cast<int64_t>(col.back().val), p, inv)) {
          return PHX_COMPUTE_DEGENERATE_INPUT;
        }
        int32_t st = scale_vec(col, inv);
        if (st != PHX_COMPUTE_OK) return st;
        if (track_transformations != 0) {
          st = scale_vec(transform, inv);
          if (st != PHX_COMPUTE_OK) return st;
        }
        pivots.set(pivot, c_idx);
        break;
      }
      const int64_t factor = static_cast<int64_t>(col.back().val);
      const auto& owner_col = reduced[static_cast<std::size_t>(owner)];
      int32_t st = charge_ops(ops, static_cast<int64_t>(owner_col.size()), max_operations, stats);
      if (st != PHX_COMPUTE_OK) return st;
      sub_scaled_fp(col, owner_col, factor, p, scratch);
      if (track_transformations != 0) {
        const auto& owner_tr = transforms[static_cast<std::size_t>(owner)];
        st = charge_ops(ops, static_cast<int64_t>(owner_tr.size()), max_operations, stats);
        if (st != PHX_COMPUTE_OK) return st;
        sub_scaled_fp(transform, owner_tr, factor, p, scratch);
      }
    }
    if (col.empty()) {
      zero_cols.push_back(c_idx);
    }
    reduced[c] = col;
    running_reduced += static_cast<int64_t>(reduced[c].size());
    if (running_reduced > peak_entries) peak_entries = running_reduced;
    if (peak_entries > max_reduction_entries) {
      stats.operations = ops;
      stats.peak_entries = peak_entries;
      stats.representative_entries = rep_entries;
      stats.exceeded_limit = 2;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (track_transformations != 0) {
      transforms[c] = transform;
      running_transforms += static_cast<int64_t>(transforms[c].size());
      if (running_transforms > rep_entries) rep_entries = running_transforms;
      if (rep_entries > max_representative_entries) {
        stats.operations = ops;
        stats.peak_entries = peak_entries;
        stats.representative_entries = rep_entries;
        stats.exceeded_limit = 3;
        return PHX_COMPUTE_CAPACITY_EXCEEDED;
      }
    }
    return PHX_COMPUTE_OK;
  };

  if (use_clearing == 0) {
    for (int64_t c = 0; c < num_cols; ++c) {
      const int32_t st = process_column(static_cast<int32_t>(c));
      if (st != PHX_COMPUTE_OK) {
        *out_stats = stats;
        return st;
      }
    }
  } else {
    std::vector<int32_t> order(ncols);
    for (std::size_t c = 0; c < ncols; ++c) {
      order[c] = static_cast<int32_t>(c);
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int32_t da = col_degrees[a];
      const int32_t db = col_degrees[b];
      if (da != db) return da > db;
      return a < b;
    });
    std::vector<uint8_t> cleared(ncols, 0);
    for (const int32_t c_idx : order) {
      const auto c = static_cast<std::size_t>(c_idx);
      if (cleared[c] != 0) {
        zero_cols.push_back(c_idx);
        continue;
      }
      const int32_t st = process_column(c_idx);
      if (st != PHX_COMPUTE_OK) {
        *out_stats = stats;
        return st;
      }
      const auto& rc = reduced[c];
      if (!rc.empty()) {
        const int32_t piv = rc.back().row;
        if (piv >= 0 && static_cast<int64_t>(piv) < num_cols) {
          cleared[static_cast<std::size_t>(piv)] = 1;
        }
      }
    }
    std::sort(zero_cols.begin(), zero_cols.end());
  }

  stats.operations = ops;
  stats.peak_entries = peak_entries;
  stats.representative_entries = rep_entries;
  stats.reduced_nnz = running_reduced;
  stats.transform_nnz = running_transforms;
  stats.pivot_count = pivots.size();
  stats.zero_count = static_cast<int64_t>(zero_cols.size());
  stats.exceeded_limit = 0;
  *out_stats = stats;

  if (out_result != nullptr) {
    auto handle = std::make_unique<phx_tda_reduction_result>();
    handle->num_cols = num_cols;
    handle->track_transformations = track_transformations;
    handle->reduced_offsets.resize(ncols + 1);
    handle->reduced_rows.reserve(static_cast<std::size_t>(running_reduced));
    handle->reduced_vals.reserve(static_cast<std::size_t>(running_reduced));
    int64_t cursor = 0;
    for (std::size_t c = 0; c < ncols; ++c) {
      handle->reduced_offsets[c] = cursor;
      for (const FpEntry& entry : reduced[c]) {
        handle->reduced_rows.push_back(entry.row);
        handle->reduced_vals.push_back(static_cast<int64_t>(entry.val));
      }
      cursor += static_cast<int64_t>(reduced[c].size());
    }
    handle->reduced_offsets[ncols] = cursor;

    if (track_transformations != 0) {
      handle->transform_offsets.resize(ncols + 1);
      handle->transform_rows.reserve(static_cast<std::size_t>(running_transforms));
      handle->transform_vals.reserve(static_cast<std::size_t>(running_transforms));
      int64_t tcur = 0;
      for (std::size_t c = 0; c < ncols; ++c) {
        handle->transform_offsets[c] = tcur;
        for (const FpEntry& entry : transforms[c]) {
          handle->transform_rows.push_back(entry.row);
          handle->transform_vals.push_back(static_cast<int64_t>(entry.val));
        }
        tcur += static_cast<int64_t>(transforms[c].size());
      }
      handle->transform_offsets[ncols] = tcur;
    }

    pivots.collect_sorted(handle->pivot_rows, handle->pivot_cols);
    handle->zero_cols = std::move(zero_cols);
    *out_result = handle.release();
  }
  return PHX_COMPUTE_OK;
}

void fp_matmul_core(int64_t m, int64_t k, int64_t n, const int64_t* a, const int64_t* b, int64_t p,
                    int64_t* out_c) {
  const auto um = static_cast<std::size_t>(m);
  const auto uk = static_cast<std::size_t>(k);
  const auto un = static_cast<std::size_t>(n);
  const uint64_t up = static_cast<uint64_t>(p);
  const uint64_t max_term = (up - 1ULL) * (up - 1ULL);
  const std::size_t chunk =
      max_term == 0ULL
          ? std::numeric_limits<std::size_t>::max()
          : std::max<std::size_t>(
                1, static_cast<std::size_t>((std::numeric_limits<uint64_t>::max() - (up - 1ULL)) /
                                            max_term));

  // Normalize A and transpose B into contiguous uint64 buffers for cache locality.
  std::vector<uint64_t> a_norm(um * uk);
  for (std::size_t i = 0; i < um * uk; ++i) {
    a_norm[i] = static_cast<uint64_t>(mod_norm(a[i], p));
  }
  std::vector<uint64_t> bt_norm(un * uk);
  for (std::size_t r = 0; r < uk; ++r) {
    for (std::size_t c = 0; c < un; ++c) {
      bt_norm[c * uk + r] = static_cast<uint64_t>(mod_norm(b[r * un + c], p));
    }
  }

  for (std::size_t i = 0; i < um; ++i) {
    const uint64_t* a_row = a_norm.data() + i * uk;
    for (std::size_t j = 0; j < un; ++j) {
      const uint64_t* b_col = bt_norm.data() + j * uk;
      uint64_t acc = 0;
      std::size_t t = 0;
      while (t < uk) {
        const std::size_t block_end = std::min(uk, t + chunk);
        for (; t < block_end; ++t) {
          acc += a_row[t] * b_col[t];
        }
        acc %= up;
      }
      out_c[i * un + j] = static_cast<int64_t>(acc);
    }
  }
}

int32_t fp_inverse_core(int64_t n, const int64_t* a, int64_t p, int64_t* out_inv) {
  const auto un = static_cast<std::size_t>(n);
  const std::size_t width = 2 * un;
  std::vector<int64_t> aug(un * width, 0);
  for (std::size_t r = 0; r < un; ++r) {
    for (std::size_t c = 0; c < un; ++c) {
      aug[r * width + c] = mod_norm(a[r * un + c], p);
    }
    aug[r * width + un + r] = 1;
  }

  for (std::size_t col = 0; col < un; ++col) {
    std::size_t pivot = un;
    for (std::size_t r = col; r < un; ++r) {
      if (aug[r * width + col] != 0) {
        pivot = r;
        break;
      }
    }
    if (pivot == un) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < width; ++j) {
        std::swap(aug[col * width + j], aug[pivot * width + j]);
      }
    }
    int64_t inv_piv = 0;
    if (!mod_inv(aug[col * width + col], p, inv_piv)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    if (inv_piv != 1) {
      for (std::size_t j = col; j < width; ++j) {
        aug[col * width + j] = (aug[col * width + j] * inv_piv) % p;
      }
    }
    for (std::size_t r = 0; r < un; ++r) {
      if (r == col) continue;
      const int64_t factor = aug[r * width + col];
      if (factor == 0) continue;
      aug[r * width + col] = 0;
      for (std::size_t j = col + 1; j < width; ++j) {
        const int64_t prod = (factor * aug[col * width + j]) % p;
        int64_t diff = aug[r * width + j] - prod;
        if (diff < 0) diff += p;
        aug[r * width + j] = diff;
      }
    }
  }

  for (std::size_t r = 0; r < un; ++r) {
    for (std::size_t c = 0; c < un; ++c) {
      out_inv[r * un + c] = aug[r * width + un + c];
    }
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_tda_reduce_columns(
    int64_t num_rows, int64_t num_cols, const int64_t* col_offsets, const int32_t* row_indices,
    const int64_t* values, int64_t modulus, int32_t track_transformations, int32_t use_clearing,
    const int32_t* col_degrees, int64_t max_operations, int64_t max_reduction_entries,
    int64_t max_representative_entries, int64_t initial_operations, int64_t initial_peak_entries,
    int64_t initial_representative_entries, phx_tda_reduction_stats* out_stats,
    phx_tda_reduction_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) {
      *out_result = nullptr;
    }
    if (out_stats == nullptr || col_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_rows < 0 || num_cols < 0 || num_rows > std::numeric_limits<int32_t>::max() ||
        num_cols > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (!is_prime_32(modulus)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (max_operations <= 0 || max_reduction_entries <= 0 || max_representative_entries <= 0 ||
        initial_operations < 0 || initial_peak_entries < 0 || initial_representative_entries < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (use_clearing != 0 &&
        (track_transformations != 0 || (num_cols > 0 && col_degrees == nullptr))) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (use_clearing != 0) {
      for (int64_t c = 0; c < num_cols; ++c) {
        if (col_degrees[c] < 0) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
      }
    }
    if (!addressable(num_cols + 1, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (col_offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t c = 0; c < num_cols; ++c) {
      if (col_offsets[c + 1] < col_offsets[c]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t total_nnz = col_offsets[num_cols];
    if (!addressable(total_nnz, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (total_nnz > 0) {
      if (row_indices == nullptr || (modulus != 2 && values == nullptr)) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      for (int64_t k = 0; k < total_nnz; ++k) {
        if (row_indices[k] < 0 || static_cast<int64_t>(row_indices[k]) >= num_rows) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
      }
    }

    if (num_cols == 0) {
      phx_tda_reduction_stats stats{};
      stats.operations = initial_operations;
      stats.peak_entries = initial_peak_entries;
      stats.representative_entries = initial_representative_entries;
      *out_stats = stats;
      if (out_result != nullptr) {
        auto handle = std::make_unique<phx_tda_reduction_result>();
        handle->num_cols = 0;
        handle->track_transformations = track_transformations;
        handle->reduced_offsets.push_back(0);
        if (track_transformations != 0) {
          handle->transform_offsets.push_back(0);
        }
        *out_result = handle.release();
      }
      return PHX_COMPUTE_OK;
    }

    if (modulus == 2) {
      return reduce_f2_impl(num_rows, num_cols, col_offsets, row_indices, values,
                            track_transformations, use_clearing, col_degrees, max_operations,
                            max_reduction_entries, max_representative_entries, initial_operations,
                            initial_peak_entries, initial_representative_entries, out_stats,
                            out_result);
    }
    return reduce_fp_impl(num_rows, num_cols, col_offsets, row_indices, values, modulus,
                          track_transformations, use_clearing, col_degrees, max_operations,
                          max_reduction_entries, max_representative_entries, initial_operations,
                          initial_peak_entries, initial_representative_entries, out_stats,
                          out_result);
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_reduction_copy(
    const phx_tda_reduction_result* result, int64_t* reduced_col_offsets,
    int32_t* reduced_row_indices, int64_t* reduced_values, int64_t* transform_col_offsets,
    int32_t* transform_row_indices, int64_t* transform_values, int32_t* pivot_rows,
    int32_t* pivot_cols, int32_t* zero_cols) {
  return guarded([&]() -> int32_t {
    if (result == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (reduced_col_offsets != nullptr) {
      std::copy(result->reduced_offsets.begin(), result->reduced_offsets.end(),
                reduced_col_offsets);
      if (!result->reduced_rows.empty()) {
        if (reduced_row_indices == nullptr || reduced_values == nullptr) {
          return PHX_COMPUTE_INVALID_ARGUMENT;
        }
        std::copy(result->reduced_rows.begin(), result->reduced_rows.end(), reduced_row_indices);
        std::copy(result->reduced_vals.begin(), result->reduced_vals.end(), reduced_values);
      }
    }
    if (transform_col_offsets != nullptr) {
      if (result->track_transformations == 0) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      std::copy(result->transform_offsets.begin(), result->transform_offsets.end(),
                transform_col_offsets);
      if (!result->transform_rows.empty()) {
        if (transform_row_indices == nullptr || transform_values == nullptr) {
          return PHX_COMPUTE_INVALID_ARGUMENT;
        }
        std::copy(result->transform_rows.begin(), result->transform_rows.end(),
                  transform_row_indices);
        std::copy(result->transform_vals.begin(), result->transform_vals.end(), transform_values);
      }
    }
    if (pivot_rows != nullptr || pivot_cols != nullptr) {
      if (!result->pivot_rows.empty()) {
        if (pivot_rows == nullptr || pivot_cols == nullptr) {
          return PHX_COMPUTE_INVALID_ARGUMENT;
        }
        std::copy(result->pivot_rows.begin(), result->pivot_rows.end(), pivot_rows);
        std::copy(result->pivot_cols.begin(), result->pivot_cols.end(), pivot_cols);
      }
    }
    if (zero_cols != nullptr && !result->zero_cols.empty()) {
      std::copy(result->zero_cols.begin(), result->zero_cols.end(), zero_cols);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_tda_reduction_free(phx_tda_reduction_result* result) {
  delete result;
}

PHX_COMPUTE_API int32_t phx_compute_tda_h0_union_find(
    int64_t num_vertices, int64_t num_ambient_vertices, int64_t num_ambient_edges,
    const int32_t* ambient_to_compact_v, const double* vertex_values,
    const double* canonical_vertex_values, const int64_t* vertex_entities,
    const double* edge_values, const int64_t* edge_entities, int64_t num_incidences,
    const int32_t* incidence_vertices, const int32_t* incidence_edges, int64_t order_length,
    const int32_t* order_degrees, const int32_t* order_ambient, double* out_births,
    double* out_deaths, int64_t* out_birth_entities, int64_t* out_death_entities,
    uint8_t* out_finite, int64_t* out_count) {
  return guarded([&]() -> int32_t {
    if (out_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices < 0 || num_ambient_vertices < 0 || num_ambient_edges < 0 ||
        num_incidences < 0 || order_length < 0 ||
        num_vertices > std::numeric_limits<int32_t>::max() ||
        num_ambient_vertices > std::numeric_limits<int32_t>::max() ||
        num_ambient_edges > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (!addressable(num_vertices, 1, sizeof(double)) ||
        !addressable(num_ambient_vertices, 1, sizeof(int32_t)) ||
        !addressable(num_ambient_edges, 1, sizeof(double)) ||
        !addressable(num_incidences, 1, sizeof(int32_t)) ||
        !addressable(order_length, 1, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_vertices == 0) {
      *out_count = 0;
      return PHX_COMPUTE_OK;
    }
    if (vertex_values == nullptr || canonical_vertex_values == nullptr ||
        vertex_entities == nullptr || out_births == nullptr || out_deaths == nullptr ||
        out_birth_entities == nullptr || out_death_entities == nullptr || out_finite == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_ambient_vertices > 0 && ambient_to_compact_v == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_ambient_edges > 0 && (edge_values == nullptr || edge_entities == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_incidences > 0 && (incidence_vertices == nullptr || incidence_edges == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (order_length > 0 && (order_degrees == nullptr || order_ambient == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const auto nv = static_cast<std::size_t>(num_vertices);
    const auto nae = static_cast<std::size_t>(num_ambient_edges);

    for (std::size_t i = 0; i < nv; ++i) {
      if (!std::isfinite(vertex_values[i]) || !std::isfinite(canonical_vertex_values[i])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }

    // Group compact vertex endpoints per ambient edge.
    std::vector<int32_t> edge_deg(nae, 0);
    std::vector<int32_t> edge_v0(nae, -1);
    std::vector<int32_t> edge_v1(nae, -1);
    for (int64_t k = 0; k < num_incidences; ++k) {
      const int32_t av = incidence_vertices[k];
      const int32_t ae = incidence_edges[k];
      if (av < 0 || static_cast<int64_t>(av) >= num_ambient_vertices || ae < 0 ||
          static_cast<int64_t>(ae) >= num_ambient_edges) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const int32_t cv = ambient_to_compact_v[av];
      if (cv < 0) continue;
      if (static_cast<int64_t>(cv) >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const auto e_idx = static_cast<std::size_t>(ae);
      const int32_t deg = edge_deg[e_idx];
      if (deg == 0) {
        edge_v0[e_idx] = cv;
      } else if (deg == 1) {
        edge_v1[e_idx] = cv;
      }
      edge_deg[e_idx] = deg + 1;
    }

    std::vector<int32_t> parent(nv);
    for (std::size_t i = 0; i < nv; ++i) {
      parent[i] = static_cast<int32_t>(i);
    }
    std::vector<uint8_t> active(nv, 0);

    auto find_root = [&](int32_t x) noexcept -> int32_t {
      while (parent[static_cast<std::size_t>(x)] != x) {
        const int32_t p = parent[static_cast<std::size_t>(x)];
        parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(p)];
        x = parent[static_cast<std::size_t>(x)];
      }
      return x;
    };

    struct Record {
      double birth;
      double death;
      int64_t birth_entity;
      int64_t death_entity;
      uint8_t finite;
    };
    std::vector<Record> records;
    records.reserve(nv);

    for (int64_t k = 0; k < order_length; ++k) {
      const int32_t deg = order_degrees[k];
      const int32_t amb = order_ambient[k];
      if (deg == 0) {
        if (amb < 0 || static_cast<int64_t>(amb) >= num_ambient_vertices) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
        const int32_t cv = ambient_to_compact_v[amb];
        if (cv >= 0) {
          if (static_cast<int64_t>(cv) >= num_vertices) {
            return PHX_COMPUTE_RANGE_ERROR;
          }
          active[static_cast<std::size_t>(cv)] = 1;
        }
        continue;
      }
      if (deg != 1) continue;
      if (amb < 0 || static_cast<int64_t>(amb) >= num_ambient_edges) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const auto e_idx = static_cast<std::size_t>(amb);
      if (edge_deg[e_idx] != 2) continue;
      const int32_t u = edge_v0[e_idx];
      const int32_t v = edge_v1[e_idx];
      if (active[static_cast<std::size_t>(u)] == 0 || active[static_cast<std::size_t>(v)] == 0) {
        continue;
      }
      const int32_t left = find_root(u);
      const int32_t right = find_root(v);
      if (left == right) continue;
      const auto ul = static_cast<std::size_t>(left);
      const auto ur = static_cast<std::size_t>(right);
      const bool left_older = (canonical_vertex_values[ul] < canonical_vertex_values[ur]) ||
                              (canonical_vertex_values[ul] == canonical_vertex_values[ur] &&
                               vertex_entities[ul] <= vertex_entities[ur]);
      const int32_t older = left_older ? left : right;
      const int32_t younger = left_older ? right : left;
      parent[static_cast<std::size_t>(younger)] = older;
      const double death_val = edge_values[e_idx];
      if (!std::isfinite(death_val)) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
      records.push_back(Record{vertex_values[static_cast<std::size_t>(younger)], death_val,
                               vertex_entities[static_cast<std::size_t>(younger)],
                               edge_entities[e_idx], 1U});
    }

    for (std::size_t i = 0; i < nv; ++i) {
      if (active[i] != 0 && parent[i] == static_cast<int32_t>(i)) {
        records.push_back(Record{vertex_values[i], 0.0, vertex_entities[i], 0LL, 0U});
      }
    }

    std::stable_sort(records.begin(), records.end(), [](const Record& a, const Record& b) {
      if (a.birth != b.birth) return a.birth < b.birth;
      const int a_ess = a.finite == 0 ? 1 : 0;
      const int b_ess = b.finite == 0 ? 1 : 0;
      if (a_ess != b_ess) return a_ess < b_ess;
      return a.birth_entity < b.birth_entity;
    });

    for (std::size_t i = 0; i < records.size(); ++i) {
      out_births[i] = records[i].birth;
      out_deaths[i] = records[i].death;
      out_birth_entities[i] = records[i].birth_entity;
      out_death_entities[i] = records[i].death_entity;
      out_finite[i] = records[i].finite;
    }
    *out_count = static_cast<int64_t>(records.size());
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_morse_cancel_unit(
    int64_t num_rows, int64_t num_cols, int64_t nnz, const int32_t* rows, const int32_t* cols,
    const int64_t* vals, int32_t lower_cell, int32_t upper_cell, int64_t max_entries,
    int64_t* out_pivot, int64_t* out_nnz, phx_tda_morse_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) {
      *out_result = nullptr;
    }
    if (out_pivot == nullptr || out_nnz == nullptr || out_result == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_rows <= 0 || num_cols <= 0 || nnz < 0 || max_entries <= 0 ||
        num_rows > std::numeric_limits<int32_t>::max() ||
        num_cols > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (lower_cell < 0 || static_cast<int64_t>(lower_cell) >= num_rows || upper_cell < 0 ||
        static_cast<int64_t>(upper_cell) >= num_cols) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if (nnz > 0 && (rows == nullptr || cols == nullptr || vals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(nnz, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    auto pack_key = [](int32_t r, int32_t c) noexcept -> uint64_t {
      return (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 32U) |
             static_cast<uint64_t>(static_cast<uint32_t>(c));
    };

    // Coalesce input COO with overflow checking.
    FlatHashMap<uint64_t, int64_t> input_map(static_cast<std::size_t>(nnz));
    for (int64_t k = 0; k < nnz; ++k) {
      const int32_t r = rows[k];
      const int32_t c = cols[k];
      if (r < 0 || static_cast<int64_t>(r) >= num_rows || c < 0 ||
          static_cast<int64_t>(c) >= num_cols) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const uint64_t key = pack_key(r, c);
      auto it = input_map.find(key);
      if (it == input_map.end()) {
        if (vals[k] != 0) {
          input_map.emplace(key, vals[k]);
        }
      } else {
        int64_t sum = 0;
        if (!checked_add_i64(it->second, vals[k], sum)) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
        if (sum == 0) {
          input_map.erase(key);
        } else {
          it->second = sum;
        }
      }
    }

    const auto piv_it = input_map.find(pack_key(lower_cell, upper_cell));
    if (piv_it == input_map.end() || (piv_it->second != 1LL && piv_it->second != -1LL)) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    const int64_t pivot = piv_it->second;

    std::vector<std::pair<int32_t, int64_t>> col_u;
    std::vector<std::pair<int32_t, int64_t>> row_l;
    FlatHashMap<uint64_t, int64_t> reduced_map(input_map.size());

    for (const auto& entry : input_map) {
      const auto r = static_cast<int32_t>(entry.first >> 32U);
      const auto c = static_cast<int32_t>(entry.first & 0xFFFFFFFFULL);
      const int64_t v = entry.second;
      if (r == lower_cell && c == upper_cell) continue;
      if (c == upper_cell) {
        const int32_t nr = r < lower_cell ? r : r - 1;
        col_u.emplace_back(nr, v);
      } else if (r == lower_cell) {
        const int32_t nc = c < upper_cell ? c : c - 1;
        row_l.emplace_back(nc, v);
      } else {
        const int32_t nr = r < lower_cell ? r : r - 1;
        const int32_t nc = c < upper_cell ? c : c - 1;
        reduced_map.emplace(pack_key(nr, nc), v);
      }
    }

    if (static_cast<int64_t>(reduced_map.size()) > max_entries) {
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }

    std::sort(col_u.begin(), col_u.end());
    std::sort(row_l.begin(), row_l.end());

    for (const auto& [nr, a_val] : col_u) {
      int64_t a_piv = 0;
      if (!checked_mul_i64(a_val, pivot, a_piv)) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      for (const auto& [nc, b_val] : row_l) {
        int64_t delta = 0;
        if (!checked_mul_i64(a_piv, b_val, delta)) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
        const uint64_t key = pack_key(nr, nc);
        auto it = reduced_map.find(key);
        if (it == reduced_map.end()) {
          int64_t val = 0;
          if (!checked_sub_i64(0LL, delta, val)) {
            return PHX_COMPUTE_RANGE_ERROR;
          }
          if (val != 0) {
            if (static_cast<int64_t>(reduced_map.size()) >= max_entries) {
              return PHX_COMPUTE_CAPACITY_EXCEEDED;
            }
            reduced_map.emplace(key, val);
          }
        } else {
          int64_t val = 0;
          if (!checked_sub_i64(it->second, delta, val)) {
            return PHX_COMPUTE_RANGE_ERROR;
          }
          if (val == 0) {
            reduced_map.erase(key);
          } else {
            it->second = val;
          }
        }
      }
    }

    struct Entry {
      int32_t r;
      int32_t c;
      int64_t v;
    };
    std::vector<Entry> sorted;
    sorted.reserve(reduced_map.size());
    for (const auto& kv : reduced_map) {
      sorted.push_back(Entry{static_cast<int32_t>(kv.first >> 32U),
                             static_cast<int32_t>(kv.first & 0xFFFFFFFFULL), kv.second});
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const Entry& a, const Entry& b) { return a.r != b.r ? a.r < b.r : a.c < b.c; });

    auto handle = std::make_unique<phx_tda_morse_result>();
    handle->rows.reserve(sorted.size());
    handle->cols.reserve(sorted.size());
    handle->vals.reserve(sorted.size());
    for (const Entry& e : sorted) {
      handle->rows.push_back(e.r);
      handle->cols.push_back(e.c);
      handle->vals.push_back(e.v);
    }
    *out_pivot = pivot;
    *out_nnz = static_cast<int64_t>(sorted.size());
    *out_result = handle.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_morse_copy(const phx_tda_morse_result* result,
                                                   int32_t* out_rows, int32_t* out_cols,
                                                   int64_t* out_vals) {
  return guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!result->rows.empty()) {
      if (out_rows == nullptr || out_cols == nullptr || out_vals == nullptr) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      std::copy(result->rows.begin(), result->rows.end(), out_rows);
      std::copy(result->cols.begin(), result->cols.end(), out_cols);
      std::copy(result->vals.begin(), result->vals.end(), out_vals);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_tda_morse_free(phx_tda_morse_result* result) { delete result; }

PHX_COMPUTE_API int32_t phx_compute_tda_fp_matmul_inv(int32_t op, int64_t m, int64_t k, int64_t n,
                                                      const int64_t* a, const int64_t* b,
                                                      int64_t modulus, int64_t* out_c) {
  return guarded([&]() -> int32_t {
    if (!is_prime_32(modulus)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (m < 0 || k < 0 || n < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (op == 0) {
      if (!addressable(m, k, sizeof(int64_t)) || !addressable(k, n, sizeof(int64_t)) ||
          !addressable(m, n, sizeof(int64_t))) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (m == 0 || n == 0) return PHX_COMPUTE_OK;
      if (out_c == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (k == 0) {
        std::fill(out_c, out_c + static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0LL);
        return PHX_COMPUTE_OK;
      }
      if (a == nullptr || b == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      fp_matmul_core(m, k, n, a, b, modulus, out_c);
      return PHX_COMPUTE_OK;
    }
    if (op == 1) {
      if (m != n) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (!addressable(m, m, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      std::size_t aug_elems = 0;
      if (!checked_mul_size(static_cast<std::size_t>(m), static_cast<std::size_t>(m) * 2,
                            aug_elems)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (m == 0) return PHX_COMPUTE_OK;
      if (a == nullptr || out_c == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      return fp_inverse_core(m, a, modulus, out_c);
    }
    if (op == 2) {
      if (m != n) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (!addressable(m, k, sizeof(int64_t)) || !addressable(k, m, sizeof(int64_t)) ||
          !addressable(m, m, sizeof(int64_t))) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (m == 0) return PHX_COMPUTE_OK;
      if (out_c == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (k == 0) return PHX_COMPUTE_DEGENERATE_INPUT;
      if (a == nullptr || b == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      std::vector<int64_t> prod(static_cast<std::size_t>(m) * static_cast<std::size_t>(m));
      fp_matmul_core(m, k, m, a, b, modulus, prod.data());
      return fp_inverse_core(m, prod.data(), modulus, out_c);
    }
    return PHX_COMPUTE_INVALID_ARGUMENT;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_fp_rank(int64_t rows, int64_t cols, const int64_t* a,
                                                int64_t modulus, int64_t* out_rank,
                                                int64_t* out_rref, int32_t* out_pivots) {
  return guarded([&]() -> int32_t {
    if (out_rank == nullptr || !is_prime_32(modulus)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (rows < 0 || cols < 0 || cols > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (!addressable(rows, cols, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (rows == 0 || cols == 0) {
      *out_rank = 0;
      return PHX_COMPUTE_OK;
    }
    if (a == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const auto ur = static_cast<std::size_t>(rows);
    const auto uc = static_cast<std::size_t>(cols);
    std::vector<int64_t> mat(ur * uc);
    for (std::size_t i = 0; i < ur * uc; ++i) {
      mat[i] = mod_norm(a[i], modulus);
    }

    std::size_t rank = 0;
    for (std::size_t col = 0; col < uc && rank < ur; ++col) {
      std::size_t pivot = ur;
      for (std::size_t r = rank; r < ur; ++r) {
        if (mat[r * uc + col] != 0) {
          pivot = r;
          break;
        }
      }
      if (pivot == ur) continue;
      if (pivot != rank) {
        for (std::size_t j = col; j < uc; ++j) {
          std::swap(mat[rank * uc + j], mat[pivot * uc + j]);
        }
      }
      int64_t inv_piv = 0;
      if (!mod_inv(mat[rank * uc + col], modulus, inv_piv)) {
        return PHX_COMPUTE_DEGENERATE_INPUT;
      }
      if (inv_piv != 1) {
        for (std::size_t j = col; j < uc; ++j) {
          mat[rank * uc + j] = (mat[rank * uc + j] * inv_piv) % modulus;
        }
      }
      const std::size_t start_r = out_rref != nullptr ? 0 : (rank + 1);
      for (std::size_t r = start_r; r < ur; ++r) {
        if (r == rank) continue;
        const int64_t factor = mat[r * uc + col];
        if (factor == 0) continue;
        mat[r * uc + col] = 0;
        for (std::size_t j = col + 1; j < uc; ++j) {
          const int64_t prod = (factor * mat[rank * uc + j]) % modulus;
          int64_t diff = mat[r * uc + j] - prod;
          if (diff < 0) diff += modulus;
          mat[r * uc + j] = diff;
        }
      }
      if (out_pivots != nullptr) {
        out_pivots[rank] = static_cast<int32_t>(col);
      }
      ++rank;
    }

    *out_rank = static_cast<int64_t>(rank);
    if (out_rref != nullptr) {
      std::copy(mat.begin(), mat.end(), out_rref);
    }
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
