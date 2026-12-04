// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Checked bounded-limb exact integer Smith Normal Form (SNF) with unimodular
// transform tracking, elementary trace recording/replay, and _IntegerWork
// resource limit accounting (Layer 0, phx_geom_base).
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "phx_algebraic_cert.h"
#include "wide_integer.hpp"

namespace {

using phx::mc::checked_add;
using phx::mc::checked_multiply;
using phx::mc::divide_wide;
using phx::mc::used_limbs;
using phx::mc::WideInt;
using phx::mc::wrapping_negate;

template <std::size_t N>
bool checked_negate(const WideInt<N>& value, WideInt<N>& out) noexcept {
  if (value.zero()) {
    out = WideInt<N>{};
    return true;
  }
  const WideInt<N> neg = wrapping_negate(value);
  if (value.negative() && neg.negative()) {
    // -2^(64N-1) cannot be negated in N signed limbs.
    return false;
  }
  out = neg;
  return true;
}

template <std::size_t N>
bool checked_abs(const WideInt<N>& value, WideInt<N>& out) noexcept {
  if (!value.negative()) {
    out = value;
    return true;
  }
  return checked_negate(value, out);
}

// Python-compatible int.bit_length(): number of bits of |value| (0 for 0).
template <std::size_t N>
bool checked_bit_length(const WideInt<N>& value, int64_t& bits) noexcept {
  WideInt<N> mag;
  if (!checked_abs(value, mag)) return false;
  const std::size_t used = used_limbs(mag);
  if (used == 0) {
    bits = 0;
    return true;
  }
  bits = static_cast<int64_t>(used - 1) * 64 + (64 - std::countl_zero(mag.limb[used - 1]));
  return true;
}

template <std::size_t N>
int compare_unsigned(const WideInt<N>& a, const WideInt<N>& b) noexcept {
  for (std::size_t i = N; i-- > 0;) {
    if (a.limb[i] != b.limb[i]) return a.limb[i] < b.limb[i] ? -1 : 1;
  }
  return 0;
}

template <std::size_t N>
void subtract_unsigned_inplace(WideInt<N>& a, const WideInt<N>& b) noexcept {
  std::uint64_t borrow = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const std::uint64_t bi = b.limb[i];
    const std::uint64_t diff1 = a.limb[i] - bi;
    const std::uint64_t b1 = a.limb[i] < bi ? 1 : 0;
    const std::uint64_t diff2 = diff1 - borrow;
    const std::uint64_t b2 = diff1 < borrow ? 1 : 0;
    a.limb[i] = diff2;
    borrow = b1 + b2;
  }
}

// Unsigned division of nonnegative signed WideInt magnitudes (top bit 0):
// ua = uq * ub + ur, 0 <= ur < ub, ub > 0.
template <std::size_t N>
void unsigned_divmod(const WideInt<N>& ua, const WideInt<N>& ub, WideInt<N>& uq,
                     WideInt<N>& ur) noexcept {
  uq = WideInt<N>{};
  ur = WideInt<N>{};
  const std::size_t a_used = used_limbs(ua);
  const std::size_t b_used = used_limbs(ub);
  if (a_used == 0 || compare_unsigned(ua, ub) < 0) {
    ur = ua;
    return;
  }
  if (b_used == 1) {
    const std::uint64_t divisor = ub.limb[0];
    std::uint64_t rem = 0;
    for (std::size_t i = a_used; i-- > 0;) {
      uq.limb[i] = divide_wide(ua.limb[i], divisor, rem);
    }
    ur.limb[0] = rem;
    return;
  }
  // General multi-limb restoring binary division (at most 64*N - 1 bits).
  const std::size_t total_bits =
      (a_used - 1) * 64 + static_cast<std::size_t>(64 - std::countl_zero(ua.limb[a_used - 1]));
  for (std::size_t bit = total_bits; bit-- > 0;) {
    // Shift ur left by 1 and bring in bit `bit` of ua.
    std::uint64_t carry = (ua.limb[bit / 64] >> (bit % 64)) & 1u;
    for (std::size_t i = 0; i < N; ++i) {
      const std::uint64_t next_carry = ur.limb[i] >> 63;
      ur.limb[i] = (ur.limb[i] << 1) | carry;
      carry = next_carry;
    }
    if (compare_unsigned(ur, ub) >= 0) {
      subtract_unsigned_inplace(ur, ub);
      uq.limb[bit / 64] |= std::uint64_t{1} << (bit % 64);
    }
  }
}

// Python-compatible floor division: q = a // b, sets rem_zero = (a % b == 0).
template <std::size_t N>
bool checked_floor_div(const WideInt<N>& a, const WideInt<N>& b, WideInt<N>& q_out,
                       bool& rem_zero) noexcept {
  if (b.zero()) return false;
  WideInt<N> ua;
  WideInt<N> ub;
  if (!checked_abs(a, ua) || !checked_abs(b, ub)) return false;
  WideInt<N> uq;
  WideInt<N> ur;
  unsigned_divmod(ua, ub, uq, ur);
  rem_zero = ur.zero();
  if (a.negative() == b.negative()) {
    if (uq.negative()) return false;
    q_out = uq;
    return true;
  }
  if (rem_zero) {
    return checked_negate(uq, q_out);
  }
  WideInt<N> uq_plus_one;
  if (!checked_add(uq, WideInt<N>::from_uint64(1), uq_plus_one)) return false;
  return checked_negate(uq_plus_one, q_out);
}

// Check if a is divisible by b (b != 0).
template <std::size_t N>
bool checked_is_divisible(const WideInt<N>& a, const WideInt<N>& b, bool& divisible) noexcept {
  if (b.zero()) return false;
  if (a.zero()) {
    divisible = true;
    return true;
  }
  WideInt<N> ua;
  WideInt<N> ub;
  if (!checked_abs(a, ua) || !checked_abs(b, ub)) return false;
  WideInt<N> uq;
  WideInt<N> ur;
  unsigned_divmod(ua, ub, uq, ur);
  divisible = ur.zero();
  return true;
}

enum class StepOutcome : int32_t {
  kOk = 0,
  kRangeError = 1,
  kLimitHit = 2,
};

struct WorkTracker {
  bool enabled = false;
  int64_t max_entries = 0;
  int64_t max_operations = 0;
  int64_t max_bits = 0;
  int64_t operations = 0;
  int64_t peak_bits = 0;
  int64_t peak_dense_entries = 0;
  int64_t trace_entries = 0;
  int32_t limit_hit = PHX_MC_SNF_LIMIT_NONE;

  explicit WorkTracker(const phx_mc_snf_work_limits* limits) noexcept {
    if (limits != nullptr) {
      enabled = true;
      max_entries = limits->max_entries;
      max_operations = limits->max_operations;
      max_bits = limits->max_bits;
      operations = limits->initial_operations;
      peak_bits = limits->initial_peak_bits;
      peak_dense_entries = limits->initial_peak_dense_entries;
      trace_entries = limits->initial_trace_entries;
    }
  }

  void write_stats(phx_mc_snf_work_stats* out) const noexcept {
    if (out == nullptr) return;
    out->operations = operations;
    out->peak_bits = peak_bits;
    out->peak_dense_entries = peak_dense_entries;
    out->trace_entries = trace_entries;
    out->limit_hit = limit_hit;
  }

  StepOutcome charge(int64_t ops = 1) noexcept {
    if (!enabled) return StepOutcome::kOk;
    if (ops < 0) return StepOutcome::kRangeError;
    if (max_operations > 0 && (operations > max_operations || ops > max_operations - operations)) {
      limit_hit = PHX_MC_SNF_LIMIT_OPERATIONS;
      return StepOutcome::kLimitHit;
    }
    if (ops > std::numeric_limits<int64_t>::max() - operations) {
      return StepOutcome::kRangeError;
    }
    operations += ops;
    return StepOutcome::kOk;
  }

  StepOutcome workspace(int64_t entries) noexcept {
    if (!enabled) return StepOutcome::kOk;
    if (entries < 0) return StepOutcome::kRangeError;
    if (entries > std::numeric_limits<int64_t>::max() - trace_entries) {
      limit_hit = PHX_MC_SNF_LIMIT_ENTRIES;
      return StepOutcome::kLimitHit;
    }
    if (max_entries > 0 && entries + trace_entries > max_entries) {
      limit_hit = PHX_MC_SNF_LIMIT_ENTRIES;
      return StepOutcome::kLimitHit;
    }
    if (entries > peak_dense_entries) peak_dense_entries = entries;
    return StepOutcome::kOk;
  }

  StepOutcome retain_trace(int64_t entries) noexcept {
    if (!enabled) return StepOutcome::kOk;
    if (entries < 0) return StepOutcome::kRangeError;
    if (entries > std::numeric_limits<int64_t>::max() - trace_entries) {
      limit_hit = PHX_MC_SNF_LIMIT_ENTRIES;
      return StepOutcome::kLimitHit;
    }
    trace_entries += entries;
    return workspace(peak_dense_entries);
  }

  template <std::size_t N>
  StepOutcome check_integer(const WideInt<N>& value) noexcept {
    if (!enabled) return StepOutcome::kOk;
    int64_t bits = 0;
    if (!checked_bit_length(value, bits)) return StepOutcome::kRangeError;
    if (max_bits > 0 && bits > max_bits) {
      limit_hit = PHX_MC_SNF_LIMIT_BITS;
      return StepOutcome::kLimitHit;
    }
    if (bits > peak_bits) peak_bits = bits;
    return StepOutcome::kOk;
  }

  template <std::size_t N>
  StepOutcome checked_product(const WideInt<N>& a, const WideInt<N>& b, WideInt<N>& out) noexcept {
    if (enabled && !a.zero() && !b.zero()) {
      int64_t a_bits = 0;
      int64_t b_bits = 0;
      if (!checked_bit_length(a, a_bits) || !checked_bit_length(b, b_bits)) {
        return StepOutcome::kRangeError;
      }
      if (max_bits > 0 && a_bits + b_bits - 1 > max_bits) {
        limit_hit = PHX_MC_SNF_LIMIT_BITS;
        return StepOutcome::kLimitHit;
      }
    }
    if (!checked_multiply(a, b, out)) return StepOutcome::kRangeError;
    return check_integer(out);
  }
};

template <std::size_t N>
struct DenseMatrix {
  int64_t rows = 0;
  int64_t cols = 0;
  std::vector<WideInt<N>> data;

  DenseMatrix() = default;
  DenseMatrix(int64_t r, int64_t c)
      : rows(r), cols(c), data(static_cast<std::size_t>(r) * static_cast<std::size_t>(c)) {}

  WideInt<N>& at(int64_t r, int64_t c) noexcept {
    return data[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                static_cast<std::size_t>(c)];
  }
  const WideInt<N>& at(int64_t r, int64_t c) const noexcept {
    return data[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                static_cast<std::size_t>(c)];
  }

  static DenseMatrix identity(int64_t size) {
    DenseMatrix m(size, size);
    const WideInt<N> one = WideInt<N>::from_uint64(1);
    for (int64_t i = 0; i < size; ++i) {
      m.at(i, i) = one;
    }
    return m;
  }

  void load(const uint8_t* bytes) noexcept {
    for (std::size_t i = 0; i < data.size(); ++i) {
      data[i] = WideInt<N>::load(bytes + i * WideInt<N>::kBytes);
    }
  }

  void store(uint8_t* bytes) const noexcept {
    for (std::size_t i = 0; i < data.size(); ++i) {
      data[i].store(bytes + i * WideInt<N>::kBytes);
    }
  }
};

template <std::size_t N>
StepOutcome line_operation(DenseMatrix<N>& mat, bool transposed, int32_t kind, int64_t target,
                           int64_t source, const WideInt<N>& factor, WorkTracker& work) noexcept {
  const bool col_op = (kind == PHX_MC_SNF_COL_SWAP || kind == PHX_MC_SNF_COL_ADD);
  const bool act_on_cols = col_op != transposed;
  const int64_t width = act_on_cols ? mat.rows : mat.cols;
  const bool is_add = (kind == PHX_MC_SNF_ROW_ADD || kind == PHX_MC_SNF_COL_ADD);
  const bool is_swap = (kind == PHX_MC_SNF_ROW_SWAP || kind == PHX_MC_SNF_COL_SWAP);

  auto access = [&](int64_t line, int64_t pos) noexcept -> WideInt<N>& {
    return act_on_cols ? mat.at(pos, line) : mat.at(line, pos);
  };

  if (work.enabled) {
    const int64_t mult = is_add ? 2 : 1;
    int64_t ops = 0;
    if (!phx::mc::checked_multiply(width, mult, ops)) return StepOutcome::kRangeError;
    const StepOutcome st = work.charge(ops);
    if (st != StepOutcome::kOk) return st;
  }

  for (int64_t pos = 0; pos < width; ++pos) {
    WideInt<N>& dst = access(target, pos);
    if (is_swap) {
      WideInt<N>& src = access(source, pos);
      std::swap(dst, src);
    } else if (kind == PHX_MC_SNF_ROW_NEGATE) {
      WideInt<N> neg;
      if (!checked_negate(dst, neg)) return StepOutcome::kRangeError;
      dst = neg;
    } else {
      const WideInt<N>& src = access(source, pos);
      WideInt<N> prod;
      const StepOutcome p_st = work.checked_product(factor, src, prod);
      if (p_st != StepOutcome::kOk) return p_st;
      WideInt<N> sum;
      if (!checked_add(dst, prod, sum)) return StepOutcome::kRangeError;
      const StepOutcome c_st = work.check_integer(sum);
      if (c_st != StepOutcome::kOk) return c_st;
      dst = sum;
    }
  }
  return StepOutcome::kOk;
}

template <std::size_t N>
struct TraceRecord {
  int32_t kind;
  int32_t target;
  int32_t source;
  WideInt<N> factor;
};

template <std::size_t N>
int32_t run_snf_typed(int64_t rows, int64_t cols, const uint8_t* input_matrix,
                      bool compute_left_inv, bool compute_right_inv, bool record_trace,
                      int64_t replay_count, const int32_t* replay_meta,
                      const uint8_t* replay_factors, const phx_mc_snf_work_limits* work_limits,
                      uint8_t* out_diagonal, uint8_t* out_left, uint8_t* out_right,
                      uint8_t* out_left_inverse, uint8_t* out_right_inverse, int64_t* out_rank,
                      int64_t trace_capacity, int64_t* out_trace_count, int32_t* out_trace_meta,
                      uint8_t* out_trace_factors, phx_mc_snf_work_stats* out_stats) {
  WorkTracker work(work_limits);

  auto finish = [&](int32_t status) -> int32_t {
    work.write_stats(out_stats);
    return status;
  };
  auto map_outcome = [](StepOutcome st) noexcept -> int32_t {
    if (st == StepOutcome::kLimitHit) return PHX_MC_CAPACITY_EXCEEDED;
    if (st == StepOutcome::kRangeError) return PHX_MC_RANGE_ERROR;
    return PHX_MC_OK;
  };

  DenseMatrix<N> mat(rows, cols);
  if (rows > 0 && cols > 0) mat.load(input_matrix);

  if (work.enabled) {
    int64_t r_sq = 0;
    int64_t c_sq = 0;
    int64_t rc = 0;
    if (!phx::mc::checked_multiply(rows, rows, r_sq) ||
        !phx::mc::checked_multiply(cols, cols, c_sq) ||
        !phx::mc::checked_multiply(rows, cols, rc)) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    int64_t l_term = 0;
    int64_t r_term = 0;
    if (!phx::mc::checked_multiply(int64_t{1 + (compute_left_inv ? 1 : 0)}, r_sq, l_term) ||
        !phx::mc::checked_multiply(int64_t{1 + (compute_right_inv ? 1 : 0)}, c_sq, r_term)) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    if (l_term > std::numeric_limits<int64_t>::max() - r_term) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    const int64_t transforms = l_term + r_term;
    if (rc > std::numeric_limits<int64_t>::max() - transforms) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    StepOutcome st = work.workspace(rc + transforms);
    if (st != StepOutcome::kOk) return finish(map_outcome(st));

    int64_t rc2 = 0;
    if (!phx::mc::checked_multiply(rc, int64_t{2}, rc2) ||
        rc2 > std::numeric_limits<int64_t>::max() - transforms) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    st = work.charge(rc2 + transforms);
    if (st != StepOutcome::kOk) return finish(map_outcome(st));
    for (const auto& val : mat.data) {
      st = work.check_integer(val);
      if (st != StepOutcome::kOk) return finish(map_outcome(st));
    }
  }

  DenseMatrix<N> left = DenseMatrix<N>::identity(rows);
  DenseMatrix<N> right = DenseMatrix<N>::identity(cols);
  DenseMatrix<N> left_back = compute_left_inv ? DenseMatrix<N>::identity(rows) : DenseMatrix<N>{};
  DenseMatrix<N> right_back = compute_right_inv ? DenseMatrix<N>::identity(cols) : DenseMatrix<N>{};
  std::vector<TraceRecord<N>> trace;

  auto apply_op = [&](int32_t kind, int64_t target, int64_t source,
                      const WideInt<N>& factor) -> StepOutcome {
    if (work.enabled) {
      StepOutcome st = work.charge(1);
      if (st != StepOutcome::kOk) return st;
      st = work.check_integer(factor);
      if (st != StepOutcome::kOk) return st;
    }
    if (record_trace) {
      // Replay mode charges retain_trace(4 * replay_count) upfront before the loop.
      if (work.enabled && replay_count < 0) {
        const StepOutcome st = work.retain_trace(4);
        if (st != StepOutcome::kOk) return st;
      }
      trace.push_back({kind, static_cast<int32_t>(target), static_cast<int32_t>(source), factor});
    }
    StepOutcome st = line_operation(mat, false, kind, target, source, factor, work);
    if (st != StepOutcome::kOk) return st;
    if (kind == PHX_MC_SNF_COL_SWAP || kind == PHX_MC_SNF_COL_ADD) {
      st = line_operation(right, false, kind, target, source, factor, work);
      if (st != StepOutcome::kOk) return st;
      if (compute_right_inv) {
        const int32_t inv_kind =
            (kind == PHX_MC_SNF_COL_SWAP) ? PHX_MC_SNF_ROW_SWAP : PHX_MC_SNF_ROW_ADD;
        WideInt<N> neg_factor;
        if (!checked_negate(factor, neg_factor)) return StepOutcome::kRangeError;
        st = line_operation(right_back, false, inv_kind, source, target, neg_factor, work);
        if (st != StepOutcome::kOk) return st;
      }
    } else {
      st = line_operation(left, false, kind, target, source, factor, work);
      if (st != StepOutcome::kOk) return st;
      if (compute_left_inv) {
        if (kind == PHX_MC_SNF_ROW_NEGATE) {
          st = line_operation(left_back, true, PHX_MC_SNF_ROW_NEGATE, target, source, WideInt<N>{},
                              work);
          if (st != StepOutcome::kOk) return st;
        } else {
          const int32_t inv_kind =
              (kind == PHX_MC_SNF_ROW_SWAP) ? PHX_MC_SNF_COL_SWAP : PHX_MC_SNF_COL_ADD;
          WideInt<N> neg_factor;
          if (!checked_negate(factor, neg_factor)) return StepOutcome::kRangeError;
          st = line_operation(left_back, false, inv_kind, source, target, neg_factor, work);
          if (st != StepOutcome::kOk) return st;
        }
      }
    }
    return StepOutcome::kOk;
  };

  if (replay_count >= 0) {
    if (work.enabled) {
      int64_t trace_entries_add = 0;
      if (!phx::mc::checked_multiply(int64_t{4}, replay_count, trace_entries_add)) {
        return finish(PHX_MC_RANGE_ERROR);
      }
      const StepOutcome st = work.retain_trace(trace_entries_add);
      if (st != StepOutcome::kOk) return finish(map_outcome(st));
    }
    for (int64_t idx = 0; idx < replay_count; ++idx) {
      const int32_t kind = replay_meta[3 * idx];
      const int32_t target = replay_meta[3 * idx + 1];
      const int32_t source = replay_meta[3 * idx + 2];
      const WideInt<N> factor = WideInt<N>::load(replay_factors + idx * WideInt<N>::kBytes);
      if (kind < PHX_MC_SNF_ROW_SWAP || kind > PHX_MC_SNF_ROW_NEGATE) {
        return finish(PHX_MC_INVALID_INPUT);
      }
      const int64_t size =
          (kind == PHX_MC_SNF_COL_SWAP || kind == PHX_MC_SNF_COL_ADD) ? cols : rows;
      if (target < 0 || target >= size || source < 0 || source >= size) {
        return finish(PHX_MC_INVALID_INPUT);
      }
      bool valid = false;
      if (kind == PHX_MC_SNF_ROW_NEGATE) {
        valid = (target == source) && factor.zero();
      } else if (kind == PHX_MC_SNF_ROW_SWAP || kind == PHX_MC_SNF_COL_SWAP) {
        valid = (target != source) && factor.zero();
      } else {
        valid = (target != source) && !factor.zero();
      }
      if (!valid) return finish(PHX_MC_INVALID_INPUT);
      const StepOutcome st = apply_op(kind, target, source, factor);
      if (st != StepOutcome::kOk) return finish(map_outcome(st));
    }
  } else {
    const int64_t min_dim = std::min(rows, cols);
    const WideInt<N> zero_w{};
    const WideInt<N> one_w = WideInt<N>::from_uint64(1);
    for (int64_t pivot = 0; pivot < min_dim; ++pivot) {
      if (work.enabled) {
        int64_t scan_ops = 0;
        if (!phx::mc::checked_multiply(rows - pivot, cols - pivot, scan_ops)) {
          return finish(PHX_MC_RANGE_ERROR);
        }
        const StepOutcome st = work.charge(scan_ops);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
      }
      bool found = false;
      WideInt<N> best_mag;
      int64_t best_row = -1;
      int64_t best_col = -1;
      for (int64_t r = pivot; r < rows; ++r) {
        for (int64_t c = pivot; c < cols; ++c) {
          const WideInt<N>& entry = mat.at(r, c);
          if (entry.zero()) continue;
          WideInt<N> mag;
          if (!checked_abs(entry, mag)) return finish(PHX_MC_RANGE_ERROR);
          if (!found || compare_unsigned(mag, best_mag) < 0) {
            found = true;
            best_mag = mag;
            best_row = r;
            best_col = c;
          }
        }
      }
      if (!found) break;
      if (best_row != pivot) {
        const StepOutcome st = apply_op(PHX_MC_SNF_ROW_SWAP, pivot, best_row, zero_w);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
      }
      if (best_col != pivot) {
        const StepOutcome st = apply_op(PHX_MC_SNF_COL_SWAP, pivot, best_col, zero_w);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
      }

      while (true) {
        if (work.enabled) {
          const StepOutcome st = work.charge(rows + cols - 2 * pivot);
          if (st != StepOutcome::kOk) return finish(map_outcome(st));
        }
        bool changed = false;
        const WideInt<N> divisor = mat.at(pivot, pivot);
        for (int64_t r = pivot + 1; r < rows; ++r) {
          const WideInt<N> entry = mat.at(r, pivot);
          if (entry.zero()) continue;
          WideInt<N> q;
          bool rem_zero = false;
          if (!checked_floor_div(entry, divisor, q, rem_zero)) {
            return finish(PHX_MC_RANGE_ERROR);
          }
          if (!q.zero()) {
            WideInt<N> neg_q;
            if (!checked_negate(q, neg_q)) return finish(PHX_MC_RANGE_ERROR);
            const StepOutcome st = apply_op(PHX_MC_SNF_ROW_ADD, r, pivot, neg_q);
            if (st != StepOutcome::kOk) return finish(map_outcome(st));
          }
          if (!mat.at(r, pivot).zero()) {
            const StepOutcome st = apply_op(PHX_MC_SNF_ROW_SWAP, r, pivot, zero_w);
            if (st != StepOutcome::kOk) return finish(map_outcome(st));
          }
          changed = true;
          break;
        }
        if (changed) continue;

        for (int64_t c = pivot + 1; c < cols; ++c) {
          const WideInt<N> entry = mat.at(pivot, c);
          if (entry.zero()) continue;
          WideInt<N> q;
          bool rem_zero = false;
          if (!checked_floor_div(entry, divisor, q, rem_zero)) {
            return finish(PHX_MC_RANGE_ERROR);
          }
          if (!q.zero()) {
            WideInt<N> neg_q;
            if (!checked_negate(q, neg_q)) return finish(PHX_MC_RANGE_ERROR);
            const StepOutcome st = apply_op(PHX_MC_SNF_COL_ADD, c, pivot, neg_q);
            if (st != StepOutcome::kOk) return finish(map_outcome(st));
          }
          if (!mat.at(pivot, c).zero()) {
            const StepOutcome st = apply_op(PHX_MC_SNF_COL_SWAP, c, pivot, zero_w);
            if (st != StepOutcome::kOk) return finish(map_outcome(st));
          }
          changed = true;
          break;
        }
        if (changed) continue;

        if (work.enabled) {
          int64_t sub_ops = 0;
          if (!phx::mc::checked_multiply(rows - pivot - 1, cols - pivot - 1, sub_ops)) {
            return finish(PHX_MC_RANGE_ERROR);
          }
          const StepOutcome st = work.charge(sub_ops);
          if (st != StepOutcome::kOk) return finish(map_outcome(st));
        }
        int64_t offender = -1;
        for (int64_t r = pivot + 1; r < rows && offender < 0; ++r) {
          for (int64_t c = pivot + 1; c < cols; ++c) {
            bool div_ok = false;
            if (!checked_is_divisible(mat.at(r, c), divisor, div_ok)) {
              return finish(PHX_MC_RANGE_ERROR);
            }
            if (!div_ok) {
              offender = r;
              break;
            }
          }
        }
        if (offender < 0) break;
        const StepOutcome st = apply_op(PHX_MC_SNF_ROW_ADD, pivot, offender, one_w);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
      }

      if (mat.at(pivot, pivot).negative()) {
        const StepOutcome st = apply_op(PHX_MC_SNF_ROW_NEGATE, pivot, pivot, zero_w);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
      }
    }
  }

  if (work.enabled) {
    int64_t rc = 0;
    if (!phx::mc::checked_multiply(rows, cols, rc)) return finish(PHX_MC_RANGE_ERROR);
    const StepOutcome st = work.charge(rc);
    if (st != StepOutcome::kOk) return finish(map_outcome(st));
  }

  // Verify canonical Smith Normal Form and compute rank.
  int64_t rank = 0;
  WideInt<N> previous = WideInt<N>::from_uint64(1);
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      const WideInt<N>& entry = mat.at(r, c);
      if (entry.zero()) continue;
      bool divides = false;
      if (!checked_is_divisible(entry, previous, divides)) return finish(PHX_MC_RANGE_ERROR);
      if (r != c || r != rank || entry.negative() || !divides) {
        return finish(PHX_MC_INVALID_INPUT);
      }
      previous = entry;
      ++rank;
    }
  }

  *out_rank = rank;
  const auto trace_len = static_cast<int64_t>(trace.size());
  if (out_trace_count != nullptr) *out_trace_count = trace_len;
  if (record_trace && trace_len > trace_capacity) {
    return finish(PHX_MC_CAPACITY_EXCEEDED);
  }

  if (rows > 0 && cols > 0) mat.store(out_diagonal);
  if (rows > 0) left.store(out_left);
  if (cols > 0) right.store(out_right);
  if (compute_left_inv && rows > 0) left_back.store(out_left_inverse);
  if (compute_right_inv && cols > 0) right_back.store(out_right_inverse);
  if (record_trace) {
    for (int64_t idx = 0; idx < trace_len; ++idx) {
      const auto& rec = trace[static_cast<std::size_t>(idx)];
      out_trace_meta[3 * idx] = rec.kind;
      out_trace_meta[3 * idx + 1] = rec.target;
      out_trace_meta[3 * idx + 2] = rec.source;
      rec.factor.store(out_trace_factors + idx * WideInt<N>::kBytes);
    }
  }
  return finish(PHX_MC_OK);
}

template <std::size_t N>
int32_t run_matmul_typed(int64_t rows, int64_t inner, int64_t cols, const uint8_t* left_bytes,
                         const uint8_t* right_bytes, const phx_mc_snf_work_limits* work_limits,
                         uint8_t* out_bytes, phx_mc_snf_work_stats* out_stats) {
  WorkTracker work(work_limits);
  auto finish = [&](int32_t status) -> int32_t {
    work.write_stats(out_stats);
    return status;
  };
  auto map_outcome = [](StepOutcome st) noexcept -> int32_t {
    if (st == StepOutcome::kLimitHit) return PHX_MC_CAPACITY_EXCEEDED;
    if (st == StepOutcome::kRangeError) return PHX_MC_RANGE_ERROR;
    return PHX_MC_OK;
  };

  if (work.enabled) {
    int64_t rc = 0;
    int64_t factor = 0;
    int64_t ops = 0;
    if (!phx::mc::checked_multiply(rows, cols, rc) ||
        !phx::mc::checked_multiply(int64_t{2}, inner, factor) ||
        factor > std::numeric_limits<int64_t>::max() - 1 ||
        !phx::mc::checked_multiply(rc, factor + 1, ops)) {
      return finish(PHX_MC_RANGE_ERROR);
    }
    const StepOutcome st = work.charge(ops);
    if (st != StepOutcome::kOk) return finish(map_outcome(st));
  }

  DenseMatrix<N> left(rows, inner);
  DenseMatrix<N> right(inner, cols);
  DenseMatrix<N> out(rows, cols);
  if (rows > 0 && inner > 0) left.load(left_bytes);
  if (inner > 0 && cols > 0) right.load(right_bytes);

  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      WideInt<N> total{};
      for (int64_t k = 0; k < inner; ++k) {
        const WideInt<N>& a = left.at(r, k);
        const WideInt<N>& b = right.at(k, c);
        if (a.zero() || b.zero()) continue;
        WideInt<N> prod;
        StepOutcome st = work.checked_product(a, b, prod);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
        WideInt<N> next_total;
        if (!checked_add(total, prod, next_total)) return finish(PHX_MC_RANGE_ERROR);
        st = work.check_integer(next_total);
        if (st != StepOutcome::kOk) return finish(map_outcome(st));
        total = next_total;
      }
      out.at(r, c) = total;
    }
  }
  if (rows > 0 && cols > 0) out.store(out_bytes);
  return finish(PHX_MC_OK);
}

bool valid_word_limbs(int32_t word_limbs) noexcept {
  return word_limbs == 4 || word_limbs == 8 || word_limbs == 16;
}

bool valid_work_limits(const phx_mc_snf_work_limits* limits) noexcept {
  if (limits == nullptr) return true;
  return limits->max_entries >= 0 && limits->max_operations >= 0 && limits->max_bits >= 0 &&
         limits->initial_operations >= 0 && limits->initial_peak_bits >= 0 &&
         limits->initial_peak_dense_entries >= 0 && limits->initial_trace_entries >= 0;
}

}  // namespace

extern "C" {

int32_t phx_mc_exact_integer_snf(
    int64_t rows, int64_t cols, int32_t word_limbs, const uint8_t* input_matrix,
    int32_t compute_left_inverse, int32_t compute_right_inverse, int32_t record_trace,
    int64_t replay_count, const int32_t* replay_meta, const uint8_t* replay_factors,
    const phx_mc_snf_work_limits* work_limits, uint8_t* out_diagonal, uint8_t* out_left,
    uint8_t* out_right, uint8_t* out_left_inverse, uint8_t* out_right_inverse, int64_t* out_rank,
    int64_t trace_capacity, int64_t* out_trace_count, int32_t* out_trace_meta,
    uint8_t* out_trace_factors, phx_mc_snf_work_stats* out_stats) {
  return phx::mc::guarded([&]() -> int32_t {
    if (rows < 0 || cols < 0 || !valid_word_limbs(word_limbs) || !valid_work_limits(work_limits) ||
        out_rank == nullptr || trace_capacity < 0) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const std::size_t word_bytes = static_cast<std::size_t>(word_limbs) * 8;
    if (!phx::mc::addressable(rows, cols, word_bytes) ||
        !phx::mc::addressable(rows, rows, word_bytes) ||
        !phx::mc::addressable(cols, cols, word_bytes)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (rows > 0 && cols > 0 && (input_matrix == nullptr || out_diagonal == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (rows > 0 && out_left == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (cols > 0 && out_right == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (compute_left_inverse != 0 && rows > 0 && out_left_inverse == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (compute_right_inverse != 0 && cols > 0 && out_right_inverse == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (record_trace != 0 && out_trace_count == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (record_trace != 0 && trace_capacity > 0 &&
        (out_trace_meta == nullptr || out_trace_factors == nullptr ||
         !phx::mc::addressable(trace_capacity, 3, sizeof(int32_t)) ||
         !phx::mc::addressable(trace_capacity, 1, word_bytes))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (replay_count > 0 && (replay_meta == nullptr || replay_factors == nullptr ||
                             !phx::mc::addressable(replay_count, 3, sizeof(int32_t)) ||
                             !phx::mc::addressable(replay_count, 1, word_bytes))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (replay_count < -1) return PHX_MC_INVALID_ARGUMENT;

    const bool left_inv = compute_left_inverse != 0;
    const bool right_inv = compute_right_inverse != 0;
    const bool record = record_trace != 0;
    switch (word_limbs) {
      case 4:
        return run_snf_typed<4>(rows, cols, input_matrix, left_inv, right_inv, record, replay_count,
                                replay_meta, replay_factors, work_limits, out_diagonal, out_left,
                                out_right, out_left_inverse, out_right_inverse, out_rank,
                                trace_capacity, out_trace_count, out_trace_meta, out_trace_factors,
                                out_stats);
      case 8:
        return run_snf_typed<8>(rows, cols, input_matrix, left_inv, right_inv, record, replay_count,
                                replay_meta, replay_factors, work_limits, out_diagonal, out_left,
                                out_right, out_left_inverse, out_right_inverse, out_rank,
                                trace_capacity, out_trace_count, out_trace_meta, out_trace_factors,
                                out_stats);
      case 16:
        return run_snf_typed<16>(rows, cols, input_matrix, left_inv, right_inv, record,
                                 replay_count, replay_meta, replay_factors, work_limits,
                                 out_diagonal, out_left, out_right, out_left_inverse,
                                 out_right_inverse, out_rank, trace_capacity, out_trace_count,
                                 out_trace_meta, out_trace_factors, out_stats);
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
  });
}

int32_t phx_mc_exact_integer_matmul(int64_t rows, int64_t inner, int64_t cols, int32_t word_limbs,
                                    const uint8_t* left_matrix, const uint8_t* right_matrix,
                                    const phx_mc_snf_work_limits* work_limits, uint8_t* out_matrix,
                                    phx_mc_snf_work_stats* out_stats) {
  return phx::mc::guarded([&]() -> int32_t {
    if (rows < 0 || inner < 0 || cols < 0 || !valid_word_limbs(word_limbs) ||
        !valid_work_limits(work_limits)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const std::size_t word_bytes = static_cast<std::size_t>(word_limbs) * 8;
    if (!phx::mc::addressable(rows, inner, word_bytes) ||
        !phx::mc::addressable(inner, cols, word_bytes) ||
        !phx::mc::addressable(rows, cols, word_bytes)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (rows > 0 && inner > 0 && left_matrix == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (inner > 0 && cols > 0 && right_matrix == nullptr) return PHX_MC_INVALID_ARGUMENT;
    if (rows > 0 && cols > 0 && out_matrix == nullptr) return PHX_MC_INVALID_ARGUMENT;
    switch (word_limbs) {
      case 4:
        return run_matmul_typed<4>(rows, inner, cols, left_matrix, right_matrix, work_limits,
                                   out_matrix, out_stats);
      case 8:
        return run_matmul_typed<8>(rows, inner, cols, left_matrix, right_matrix, work_limits,
                                   out_matrix, out_stats);
      case 16:
        return run_matmul_typed<16>(rows, inner, cols, left_matrix, right_matrix, work_limits,
                                    out_matrix, out_stats);
      default:
        return PHX_MC_INVALID_ARGUMENT;
    }
  });
}

}  // extern "C"
