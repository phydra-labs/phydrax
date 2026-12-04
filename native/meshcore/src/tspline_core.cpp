// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// ASTS2D bicubic T-spline junction ray marching, cross-piece C^k trace
// continuity certification, piece Jacobian bounds, and exact local dense
// basis-transfer solving in checked bounded-limb rational arithmetic.
#include "tspline_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "bspline_extract.hpp"
#include "capi_guard.hpp"

namespace phx::mc::spline {
namespace {

constexpr int32_t kBicubicDegree = 3;
constexpr int32_t kCubicNodes = 4;
constexpr int32_t kPieceWidth = 16;

struct AxisEdge {
  int64_t fixed;
  int64_t lo;
  int64_t hi;
};

template <std::size_t N>
bool bernstein_cubic_values(const WideRat<N>& t, std::array<WideRat<N>, 4>& out) noexcept {
  const WideRat<N> one = WideRat<N>::from_int64(1);
  const WideRat<N> three = WideRat<N>::from_int64(3);
  WideRat<N> om;
  WideRat<N> om2;
  WideRat<N> om3;
  WideRat<N> t2;
  WideRat<N> t3;
  WideRat<N> tmp;
  if (!rat_sub(one, t, om) || !rat_mul(om, om, om2) || !rat_mul(om2, om, om3) ||
      !rat_mul(t, t, t2) || !rat_mul(t2, t, t3)) {
    return false;
  }
  out[0] = om3;
  if (!rat_mul(three, t, tmp) || !rat_mul(tmp, om2, out[1])) return false;
  if (!rat_mul(three, t2, tmp) || !rat_mul(tmp, om, out[2])) return false;
  out[3] = t3;
  return true;
}

template <std::size_t N>
bool differentiate_net(const std::vector<WideRat<N>>& net, int32_t rows, int32_t cols, int32_t axis,
                       std::vector<WideRat<N>>& out, int32_t& out_rows, int32_t& out_cols) {
  if (axis == 0) {
    const int32_t deg = rows - 1;
    if (deg <= 0) {
      out_rows = 1;
      out_cols = 1;
      out.assign(1, WideRat<N>{});
      return true;
    }
    const WideRat<N> scale = WideRat<N>::from_int64(deg);
    out_rows = deg;
    out_cols = cols;
    out.assign(static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(out_cols),
               WideRat<N>{});
    for (int32_t r = 0; r < deg; ++r) {
      for (int32_t c = 0; c < cols; ++c) {
        WideRat<N> diff;
        const std::size_t idx0 = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                                 static_cast<std::size_t>(c);
        const std::size_t idx1 = static_cast<std::size_t>(r + 1) * static_cast<std::size_t>(cols) +
                                 static_cast<std::size_t>(c);
        if (!rat_sub(net[idx1], net[idx0], diff) || !rat_mul(scale, diff, out[idx0])) {
          return false;
        }
      }
    }
    return true;
  }
  const int32_t deg = cols - 1;
  if (deg <= 0) {
    out_rows = 1;
    out_cols = 1;
    out.assign(1, WideRat<N>{});
    return true;
  }
  const WideRat<N> scale = WideRat<N>::from_int64(deg);
  out_rows = rows;
  out_cols = deg;
  out.assign(static_cast<std::size_t>(out_rows) * static_cast<std::size_t>(out_cols), WideRat<N>{});
  for (int32_t r = 0; r < rows; ++r) {
    for (int32_t c = 0; c < deg; ++c) {
      WideRat<N> diff;
      const std::size_t idx0 = static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(c);
      const std::size_t dst =
          static_cast<std::size_t>(r) * static_cast<std::size_t>(deg) + static_cast<std::size_t>(c);
      if (!rat_sub(net[idx0 + 1], net[idx0], diff) || !rat_mul(scale, diff, out[dst])) {
        return false;
      }
    }
  }
  return true;
}

template <std::size_t N>
bool extract_boundary_line(const std::array<WideRat<N>, 16>& coeffs, int32_t normal_axis,
                           int32_t side, int32_t deriv_order, const WideRat<N>& inv_width_pow,
                           std::array<WideRat<N>, 4>& out_line) {
  std::vector<WideRat<N>> net(coeffs.begin(), coeffs.end());
  int32_t rows = 4;
  int32_t cols = 4;
  for (int32_t d = 0; d < deriv_order; ++d) {
    std::vector<WideRat<N>> next;
    int32_t nr = 0;
    int32_t nc = 0;
    if (!differentiate_net(net, rows, cols, normal_axis, next, nr, nc)) return false;
    net = std::move(next);
    rows = nr;
    cols = nc;
  }
  const int32_t normal_extent = (normal_axis == 0) ? rows : cols;
  const int32_t normal_index = (side == 0) ? 0 : (normal_extent - 1);
  for (int32_t t = 0; t < 4; ++t) {
    const std::size_t idx =
        (normal_axis == 0)
            ? (static_cast<std::size_t>(normal_index) * static_cast<std::size_t>(cols) +
               static_cast<std::size_t>(t))
            : (static_cast<std::size_t>(t) * static_cast<std::size_t>(cols) +
               static_cast<std::size_t>(normal_index));
    if (!rat_mul(net[idx], inv_width_pow, out_line[static_cast<std::size_t>(t)])) return false;
  }
  return true;
}

template <std::size_t N>
bool dot4(const std::array<WideRat<N>, 4>& a, const std::array<WideRat<N>, 4>& b,
          WideRat<N>& out) noexcept {
  out = WideRat<N>{};
  for (std::size_t i = 0; i < 4; ++i) {
    WideRat<N> prod;
    WideRat<N> next;
    if (!rat_mul(a[i], b[i], prod) || !rat_add(out, prod, next)) return false;
    out = next;
  }
  return true;
}

template <std::size_t N>
int32_t verify_trace_continuity_impl(int64_t piece_count, int32_t continuity_order,
                                     const uint8_t* piece_bounds_num,
                                     const uint8_t* piece_bounds_den,
                                     const int64_t* piece_row_offsets, const int32_t* anchor_rows,
                                     const uint8_t* ops_num, const uint8_t* ops_den,
                                     int32_t* out_continuous) {
  const std::size_t stride = 8 * N;
  const std::size_t pc = static_cast<std::size_t>(piece_count);

  struct PieceData {
    std::array<WideRat<N>, 4> bounds{};
    WideRat<N> du{};
    WideRat<N> dv{};
    std::vector<std::pair<int32_t, std::size_t>> anchor_map;
  };

  if (piece_row_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
  for (std::size_t p = 0; p < pc; ++p) {
    if (piece_row_offsets[p + 1] < piece_row_offsets[p]) return PHX_MC_INVALID_ARGUMENT;
  }
  const int64_t total_rows = piece_row_offsets[pc];
  if (total_rows < 0) return PHX_MC_INVALID_ARGUMENT;
  if (!addressable(total_rows, 1, sizeof(int32_t)) ||
      !addressable(total_rows, kPieceWidth, stride)) {
    return PHX_MC_RANGE_ERROR;
  }
  if (total_rows > 0 && (anchor_rows == nullptr || ops_num == nullptr || ops_den == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  std::vector<PieceData> pieces(pc);
  for (std::size_t p = 0; p < pc; ++p) {
    for (std::size_t k = 0; k < 4; ++k) {
      const std::size_t off = (p * 4 + k) * stride;
      if (!rat_load(piece_bounds_num + off, piece_bounds_den + off, pieces[p].bounds[k])) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
    if (!rat_sub(pieces[p].bounds[1], pieces[p].bounds[0], pieces[p].du) ||
        !rat_sub(pieces[p].bounds[3], pieces[p].bounds[2], pieces[p].dv)) {
      return PHX_MC_RANGE_ERROR;
    }
    if (!pieces[p].du.positive() || !pieces[p].dv.positive()) return PHX_MC_INVALID_ARGUMENT;

    const int64_t begin = piece_row_offsets[p];
    const int64_t end = piece_row_offsets[p + 1];
    pieces[p].anchor_map.reserve(static_cast<std::size_t>(end - begin));
    for (int64_t r = begin; r < end; ++r) {
      if (anchor_rows[r] < 0) return PHX_MC_INVALID_ARGUMENT;
      pieces[p].anchor_map.emplace_back(anchor_rows[r], static_cast<std::size_t>(r));
    }
    std::sort(pieces[p].anchor_map.begin(), pieces[p].anchor_map.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
  }

  std::vector<std::array<WideRat<N>, 16>> ops(static_cast<std::size_t>(total_rows));
  for (int64_t r = 0; r < total_rows; ++r) {
    for (int32_t k = 0; k < kPieceWidth; ++k) {
      const std::size_t off = (static_cast<std::size_t>(r) * static_cast<std::size_t>(kPieceWidth) +
                               static_cast<std::size_t>(k)) *
                              stride;
      if (!rat_load(ops_num + off, ops_den + off,
                    ops[static_cast<std::size_t>(r)][static_cast<std::size_t>(k)])) {
        return PHX_MC_INVALID_ARGUMENT;
      }
    }
  }

  const auto find_local = [](const PieceData& piece, int32_t anchor) -> std::size_t {
    const auto it =
        std::lower_bound(piece.anchor_map.begin(), piece.anchor_map.end(), anchor,
                         [](const auto& entry, int32_t target) { return entry.first < target; });
    if (it != piece.anchor_map.end() && it->first == anchor) return it->second;
    return static_cast<std::size_t>(-1);
  };

  std::vector<int32_t> active_anchors;
  const WideRat<N> one = WideRat<N>::from_int64(1);
  const WideRat<N> inv3 = []() {
    WideRat<N> r;
    r.num = WideInt<N>::from_int64(1);
    r.den = WideInt<N>::from_uint64(3);
    return r;
  }();

  for (std::size_t i = 0; i < pc; ++i) {
    const auto& p1 = pieces[i];
    for (std::size_t j = i + 1; j < pc; ++j) {
      const auto& p2 = pieces[j];
      int32_t normal_axis = -1;
      int32_t first_side = 0;
      int32_t second_side = 0;
      WideRat<N> lower;
      WideRat<N> upper;

      const bool u_right = rat_equal(p1.bounds[1], p2.bounds[0]);
      const bool u_left = rat_equal(p2.bounds[1], p1.bounds[0]);
      const bool v_top = rat_equal(p1.bounds[3], p2.bounds[2]);
      const bool v_bot = rat_equal(p2.bounds[3], p1.bounds[2]);

      if (u_right || u_left) {
        normal_axis = 0;
        first_side = u_right ? 1 : 0;
        second_side = u_right ? 0 : 1;
        int c_lo = 0;
        int c_hi = 0;
        if (!rat_compare(p1.bounds[2], p2.bounds[2], c_lo) ||
            !rat_compare(p1.bounds[3], p2.bounds[3], c_hi)) {
          return PHX_MC_RANGE_ERROR;
        }
        lower = (c_lo >= 0) ? p1.bounds[2] : p2.bounds[2];
        upper = (c_hi <= 0) ? p1.bounds[3] : p2.bounds[3];
      } else if (v_top || v_bot) {
        normal_axis = 1;
        first_side = v_top ? 1 : 0;
        second_side = v_top ? 0 : 1;
        int c_lo = 0;
        int c_hi = 0;
        if (!rat_compare(p1.bounds[0], p2.bounds[0], c_lo) ||
            !rat_compare(p1.bounds[1], p2.bounds[1], c_hi)) {
          return PHX_MC_RANGE_ERROR;
        }
        lower = (c_lo >= 0) ? p1.bounds[0] : p2.bounds[0];
        upper = (c_hi <= 0) ? p1.bounds[1] : p2.bounds[1];
      } else {
        continue;
      }

      int cmp_lu = 0;
      if (!rat_compare(lower, upper, cmp_lu)) return PHX_MC_RANGE_ERROR;
      if (cmp_lu >= 0) continue;

      WideRat<N> span;
      if (!rat_sub(upper, lower, span)) return PHX_MC_RANGE_ERROR;

      const WideRat<N>& t1_lo = (normal_axis == 0) ? p1.bounds[2] : p1.bounds[0];
      const WideRat<N>& t1_w = (normal_axis == 0) ? p1.dv : p1.du;
      const WideRat<N>& t2_lo = (normal_axis == 0) ? p2.bounds[2] : p2.bounds[0];
      const WideRat<N>& t2_w = (normal_axis == 0) ? p2.dv : p2.du;
      const WideRat<N>& n1_w = (normal_axis == 0) ? p1.du : p1.dv;
      const WideRat<N>& n2_w = (normal_axis == 0) ? p2.du : p2.dv;

      std::array<std::array<WideRat<N>, 4>, 4> b1{};
      std::array<std::array<WideRat<N>, 4>, 4> b2{};
      for (int32_t k = 0; k < kCubicNodes; ++k) {
        WideRat<N> frac_k;
        WideRat<N> step;
        WideRat<N> coord;
        if (!rat_mul(WideRat<N>::from_int64(k), inv3, frac_k) || !rat_mul(span, frac_k, step) ||
            !rat_add(lower, step, coord)) {
          return PHX_MC_RANGE_ERROR;
        }
        WideRat<N> d1;
        WideRat<N> d2;
        WideRat<N> lt1;
        WideRat<N> lt2;
        if (!rat_sub(coord, t1_lo, d1) || !rat_div(d1, t1_w, lt1) || !rat_sub(coord, t2_lo, d2) ||
            !rat_div(d2, t2_w, lt2)) {
          return PHX_MC_RANGE_ERROR;
        }
        if (!bernstein_cubic_values(lt1, b1[static_cast<std::size_t>(k)]) ||
            !bernstein_cubic_values(lt2, b2[static_cast<std::size_t>(k)])) {
          return PHX_MC_RANGE_ERROR;
        }
      }

      std::array<WideRat<N>, 4> inv_n1{};
      std::array<WideRat<N>, 4> inv_n2{};
      inv_n1[0] = one;
      inv_n2[0] = one;
      for (int32_t d = 1; d <= continuity_order; ++d) {
        if (!rat_div(inv_n1[static_cast<std::size_t>(d - 1)], n1_w,
                     inv_n1[static_cast<std::size_t>(d)]) ||
            !rat_div(inv_n2[static_cast<std::size_t>(d - 1)], n2_w,
                     inv_n2[static_cast<std::size_t>(d)])) {
          return PHX_MC_RANGE_ERROR;
        }
      }

      active_anchors.clear();
      active_anchors.reserve(p1.anchor_map.size() + p2.anchor_map.size());
      for (const auto& entry : p1.anchor_map)
        active_anchors.push_back(entry.first);
      for (const auto& entry : p2.anchor_map)
        active_anchors.push_back(entry.first);
      std::sort(active_anchors.begin(), active_anchors.end());
      active_anchors.erase(std::unique(active_anchors.begin(), active_anchors.end()),
                           active_anchors.end());

      for (const int32_t anchor : active_anchors) {
        const std::size_t r1 = find_local(p1, anchor);
        const std::size_t r2 = find_local(p2, anchor);
        const std::size_t kMissing = static_cast<std::size_t>(-1);
        for (int32_t d = 0; d <= continuity_order; ++d) {
          std::array<WideRat<N>, 4> line1{};
          std::array<WideRat<N>, 4> line2{};
          if (r1 != kMissing) {
            if (!extract_boundary_line(ops[r1], normal_axis, first_side, d,
                                       inv_n1[static_cast<std::size_t>(d)], line1)) {
              return PHX_MC_RANGE_ERROR;
            }
          }
          if (r2 != kMissing) {
            if (!extract_boundary_line(ops[r2], normal_axis, second_side, d,
                                       inv_n2[static_cast<std::size_t>(d)], line2)) {
              return PHX_MC_RANGE_ERROR;
            }
          }
          for (int32_t k = 0; k < kCubicNodes; ++k) {
            WideRat<N> v1{};
            WideRat<N> v2{};
            if (r1 != kMissing && !dot4(line1, b1[static_cast<std::size_t>(k)], v1)) {
              return PHX_MC_RANGE_ERROR;
            }
            if (r2 != kMissing && !dot4(line2, b2[static_cast<std::size_t>(k)], v2)) {
              return PHX_MC_RANGE_ERROR;
            }
            if (!rat_equal(v1, v2)) {
              *out_continuous = 0;
              return PHX_MC_OK;
            }
          }
        }
      }
    }
  }

  *out_continuous = 1;
  return PHX_MC_OK;
}

template <std::size_t N>
bool binomial_table_small(int32_t max_n, std::vector<WideInt<N>>& out) {
  const std::size_t stride = static_cast<std::size_t>(max_n + 1);
  out.assign(stride * stride, WideInt<N>{});
  for (int32_t n = 0; n <= max_n; ++n) {
    out[static_cast<std::size_t>(n) * stride] = WideInt<N>::from_uint64(1);
    out[static_cast<std::size_t>(n) * stride + static_cast<std::size_t>(n)] =
        WideInt<N>::from_uint64(1);
    for (int32_t k = 1; k < n; ++k) {
      if (!checked_add(
              out[static_cast<std::size_t>(n - 1) * stride + static_cast<std::size_t>(k - 1)],
              out[static_cast<std::size_t>(n - 1) * stride + static_cast<std::size_t>(k)],
              out[static_cast<std::size_t>(n) * stride + static_cast<std::size_t>(k)])) {
        return false;
      }
    }
  }
  return true;
}

template <std::size_t N>
bool bernstein_product_2d_rats(const std::vector<WideRat<N>>& left, int32_t lu, int32_t lv,
                               const std::vector<WideRat<N>>& right, int32_t ru, int32_t rv,
                               const std::vector<WideInt<N>>& binom, int32_t binom_stride,
                               std::vector<WideRat<N>>& out) {
  const int32_t ou = lu + ru;
  const int32_t ov = lv + rv;
  const std::size_t bs = static_cast<std::size_t>(binom_stride);

  WideInt<N> l_den = WideInt<N>::from_uint64(1);
  for (const auto& r : left) {
    if (!wide_checked_lcm(l_den, r.den, l_den)) return false;
  }
  WideInt<N> r_den = WideInt<N>::from_uint64(1);
  for (const auto& r : right) {
    if (!wide_checked_lcm(r_den, r.den, r_den)) return false;
  }
  std::vector<WideInt<N>> lw(left.size());
  for (int32_t i = 0; i <= lu; ++i) {
    for (int32_t j = 0; j <= lv; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(lv + 1) +
                              static_cast<std::size_t>(j);
      WideInt<N> q;
      WideInt<N> scaled;
      WideInt<N> bc;
      if (!wide_exact_div_unsigned(l_den, left[idx].den, q) ||
          !checked_multiply(left[idx].num, q, scaled) ||
          !checked_multiply(binom[static_cast<std::size_t>(lu) * bs + static_cast<std::size_t>(i)],
                            binom[static_cast<std::size_t>(lv) * bs + static_cast<std::size_t>(j)],
                            bc) ||
          !checked_multiply(bc, scaled, lw[idx])) {
        return false;
      }
    }
  }
  std::vector<WideInt<N>> rw(right.size());
  for (int32_t i = 0; i <= ru; ++i) {
    for (int32_t j = 0; j <= rv; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(rv + 1) +
                              static_cast<std::size_t>(j);
      WideInt<N> q;
      WideInt<N> scaled;
      WideInt<N> bc;
      if (!wide_exact_div_unsigned(r_den, right[idx].den, q) ||
          !checked_multiply(right[idx].num, q, scaled) ||
          !checked_multiply(binom[static_cast<std::size_t>(ru) * bs + static_cast<std::size_t>(i)],
                            binom[static_cast<std::size_t>(rv) * bs + static_cast<std::size_t>(j)],
                            bc) ||
          !checked_multiply(bc, scaled, rw[idx])) {
        return false;
      }
    }
  }
  std::vector<WideInt<N>> sums(static_cast<std::size_t>(ou + 1) * static_cast<std::size_t>(ov + 1),
                               WideInt<N>{});
  for (int32_t li = 0; li <= lu; ++li) {
    for (int32_t lj = 0; lj <= lv; ++lj) {
      const std::size_t lidx = static_cast<std::size_t>(li) * static_cast<std::size_t>(lv + 1) +
                               static_cast<std::size_t>(lj);
      if (lw[lidx].zero()) continue;
      for (int32_t ri = 0; ri <= ru; ++ri) {
        for (int32_t rj = 0; rj <= rv; ++rj) {
          const std::size_t ridx = static_cast<std::size_t>(ri) * static_cast<std::size_t>(rv + 1) +
                                   static_cast<std::size_t>(rj);
          if (rw[ridx].zero()) continue;
          WideInt<N> prod;
          WideInt<N> next;
          const std::size_t dst =
              static_cast<std::size_t>(li + ri) * static_cast<std::size_t>(ov + 1) +
              static_cast<std::size_t>(lj + rj);
          if (!checked_multiply(lw[lidx], rw[ridx], prod) || !checked_add(sums[dst], prod, next)) {
            return false;
          }
          sums[dst] = next;
        }
      }
    }
  }
  WideInt<N> shared_den;
  if (!checked_multiply(l_den, r_den, shared_den)) return false;
  out.resize(sums.size());
  for (int32_t i = 0; i <= ou; ++i) {
    for (int32_t j = 0; j <= ov; ++j) {
      const std::size_t idx = static_cast<std::size_t>(i) * static_cast<std::size_t>(ov + 1) +
                              static_cast<std::size_t>(j);
      WideInt<N> bc;
      WideInt<N> full_den;
      if (!checked_multiply(binom[static_cast<std::size_t>(ou) * bs + static_cast<std::size_t>(i)],
                            binom[static_cast<std::size_t>(ov) * bs + static_cast<std::size_t>(j)],
                            bc) ||
          !checked_multiply(bc, shared_den, full_den) ||
          !rat_normalize(sums[idx], full_den, out[idx])) {
        return false;
      }
    }
  }
  return true;
}

template <std::size_t N>
bool rat_minmax(const std::vector<WideRat<N>>& values, WideRat<N>& out_min,
                WideRat<N>& out_max) noexcept {
  out_min = values[0];
  out_max = values[0];
  for (std::size_t i = 1; i < values.size(); ++i) {
    int cmin = 0;
    int cmax = 0;
    if (!rat_compare(values[i], out_min, cmin) || !rat_compare(values[i], out_max, cmax)) {
      return false;
    }
    if (cmin < 0) out_min = values[i];
    if (cmax > 0) out_max = values[i];
  }
  return true;
}

template <std::size_t N>
int32_t piece_jacobian_bounds_impl(int64_t piece_count, int32_t ambient_dim,
                                   const uint8_t* homogeneous_pieces_num,
                                   const uint8_t* homogeneous_pieces_den,
                                   const uint8_t* piece_widths_num, const uint8_t* piece_widths_den,
                                   int32_t* out_denom_positive, uint8_t* out_piece_valid,
                                   uint8_t* out_piece_denom_lower_num,
                                   uint8_t* out_piece_denom_lower_den, uint8_t* out_deriv_lower_num,
                                   uint8_t* out_deriv_lower_den, uint8_t* out_deriv_upper_num,
                                   uint8_t* out_deriv_upper_den) {
  const std::size_t stride = 8 * N;
  const std::size_t pc = static_cast<std::size_t>(piece_count);
  const std::size_t ad = static_cast<std::size_t>(ambient_dim);
  const std::size_t comps = ad + 1;

  std::vector<WideInt<N>> binom;
  constexpr int32_t kMaxDeg = 6;
  if (!binomial_table_small(kMaxDeg, binom)) return PHX_MC_RANGE_ERROR;
  const int32_t binom_stride = kMaxDeg + 1;

  bool denom_positive = true;
  std::vector<std::vector<WideRat<N>>> nets(comps, std::vector<WideRat<N>>(16));
  std::vector<WideRat<N>> denom_sq;
  std::vector<WideRat<N>> deriv_denom;
  std::vector<WideRat<N>> deriv_num;
  std::vector<WideRat<N>> prod1;
  std::vector<WideRat<N>> prod2;
  std::vector<WideRat<N>> diff;

  for (std::size_t p = 0; p < pc; ++p) {
    for (std::size_t k = 0; k < 16; ++k) {
      for (std::size_t c = 0; c < comps; ++c) {
        const std::size_t off = ((p * 16 + k) * comps + c) * stride;
        if (!rat_load(homogeneous_pieces_num + off, homogeneous_pieces_den + off, nets[c][k])) {
          return PHX_MC_INVALID_ARGUMENT;
        }
      }
    }
    const auto& denom = nets[ad];
    WideRat<N> denom_lo;
    WideRat<N> denom_hi;
    if (!rat_minmax(denom, denom_lo, denom_hi)) return PHX_MC_RANGE_ERROR;
    rat_store(denom_lo, out_piece_denom_lower_num + p * stride,
              out_piece_denom_lower_den + p * stride);

    if (!denom_lo.positive()) {
      denom_positive = false;
      out_piece_valid[p] = 0;
      continue;
    }

    if (!bernstein_product_2d_rats(denom, 3, 3, denom, 3, 3, binom, binom_stride, denom_sq)) {
      return PHX_MC_RANGE_ERROR;
    }
    WideRat<N> sq_lo;
    WideRat<N> sq_hi;
    if (!rat_minmax(denom_sq, sq_lo, sq_hi)) return PHX_MC_RANGE_ERROR;
    if (!sq_lo.positive()) {
      denom_positive = false;
      out_piece_valid[p] = 0;
      continue;
    }

    std::array<WideRat<N>, 2> widths{};
    for (std::size_t axis = 0; axis < 2; ++axis) {
      const std::size_t off = (p * 2 + axis) * stride;
      if (!rat_load(piece_widths_num + off, piece_widths_den + off, widths[axis])) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (!widths[axis].positive()) return PHX_MC_INVALID_ARGUMENT;
    }

    out_piece_valid[p] = 1;
    for (int32_t param_axis = 0; param_axis < 2; ++param_axis) {
      int32_t d_rows = 0;
      int32_t d_cols = 0;
      if (!differentiate_net(denom, 4, 4, param_axis, deriv_denom, d_rows, d_cols)) {
        return PHX_MC_RANGE_ERROR;
      }
      const WideRat<N>& width = widths[static_cast<std::size_t>(param_axis)];
      for (auto& v : deriv_denom) {
        WideRat<N> q;
        if (!rat_div(v, width, q)) return PHX_MC_RANGE_ERROR;
        v = q;
      }

      for (std::size_t phys_axis = 0; phys_axis < ad; ++phys_axis) {
        int32_t n_rows = 0;
        int32_t n_cols = 0;
        if (!differentiate_net(nets[phys_axis], 4, 4, param_axis, deriv_num, n_rows, n_cols)) {
          return PHX_MC_RANGE_ERROR;
        }
        for (auto& v : deriv_num) {
          WideRat<N> q;
          if (!rat_div(v, width, q)) return PHX_MC_RANGE_ERROR;
          v = q;
        }
        if (!bernstein_product_2d_rats(deriv_num, n_rows - 1, n_cols - 1, denom, 3, 3, binom,
                                       binom_stride, prod1) ||
            !bernstein_product_2d_rats(nets[phys_axis], 3, 3, deriv_denom, d_rows - 1, d_cols - 1,
                                       binom, binom_stride, prod2)) {
          return PHX_MC_RANGE_ERROR;
        }
        diff.resize(prod1.size());
        for (std::size_t k = 0; k < prod1.size(); ++k) {
          if (!rat_sub(prod1[k], prod2[k], diff[k])) return PHX_MC_RANGE_ERROR;
        }
        WideRat<N> num_lo;
        WideRat<N> num_hi;
        if (!rat_minmax(diff, num_lo, num_hi)) return PHX_MC_RANGE_ERROR;

        std::array<WideRat<N>, 4> quots{};
        if (!rat_div(num_lo, sq_lo, quots[0]) || !rat_div(num_lo, sq_hi, quots[1]) ||
            !rat_div(num_hi, sq_lo, quots[2]) || !rat_div(num_hi, sq_hi, quots[3])) {
          return PHX_MC_RANGE_ERROR;
        }
        WideRat<N> q_lo = quots[0];
        WideRat<N> q_hi = quots[0];
        for (std::size_t q = 1; q < 4; ++q) {
          int cmin = 0;
          int cmax = 0;
          if (!rat_compare(quots[q], q_lo, cmin) || !rat_compare(quots[q], q_hi, cmax)) {
            return PHX_MC_RANGE_ERROR;
          }
          if (cmin < 0) q_lo = quots[q];
          if (cmax > 0) q_hi = quots[q];
        }
        const std::size_t slot =
            ((p * ad + phys_axis) * 2 + static_cast<std::size_t>(param_axis)) * stride;
        rat_store(q_lo, out_deriv_lower_num + slot, out_deriv_lower_den + slot);
        rat_store(q_hi, out_deriv_upper_num + slot, out_deriv_upper_den + slot);
      }
    }
  }

  *out_denom_positive = denom_positive ? 1 : 0;
  return PHX_MC_OK;
}

template <std::size_t N>
int32_t solve_local_transfer_impl(int32_t rows, int32_t cols, int32_t rhs_count,
                                  const uint8_t* a_num, const uint8_t* a_den, const uint8_t* b_num,
                                  const uint8_t* b_den, int32_t* out_rank, int32_t* out_consistent,
                                  uint8_t* out_x_num, uint8_t* out_x_den) {
  const std::size_t stride = 8 * N;
  const std::size_t r_cnt = static_cast<std::size_t>(rows);
  const std::size_t c_cnt = static_cast<std::size_t>(cols);
  const std::size_t b_cnt = static_cast<std::size_t>(rhs_count);

  std::vector<std::vector<WideRat<N>>> a(r_cnt, std::vector<WideRat<N>>(c_cnt));
  std::vector<std::vector<WideRat<N>>> b(r_cnt, std::vector<WideRat<N>>(b_cnt));
  for (std::size_t r = 0; r < r_cnt; ++r) {
    for (std::size_t c = 0; c < c_cnt; ++c) {
      const std::size_t off = (r * c_cnt + c) * stride;
      if (!rat_load(a_num + off, a_den + off, a[r][c])) return PHX_MC_INVALID_ARGUMENT;
    }
    for (std::size_t j = 0; j < b_cnt; ++j) {
      const std::size_t off = (r * b_cnt + j) * stride;
      if (!rat_load(b_num + off, b_den + off, b[r][j])) return PHX_MC_INVALID_ARGUMENT;
    }
  }

  std::size_t rank = 0;
  for (std::size_t col = 0; col < c_cnt && rank < r_cnt; ++col) {
    std::size_t pivot = r_cnt;
    for (std::size_t r = rank; r < r_cnt; ++r) {
      if (!a[r][col].zero()) {
        pivot = r;
        break;
      }
    }
    if (pivot == r_cnt) continue;
    if (pivot != rank) {
      std::swap(a[rank], a[pivot]);
      std::swap(b[rank], b[pivot]);
    }
    const WideRat<N> pv = a[rank][col];
    a[rank][col] = WideRat<N>::from_int64(1);
    for (std::size_t c = col + 1; c < c_cnt; ++c) {
      if (!a[rank][c].zero()) {
        WideRat<N> q;
        if (!rat_div(a[rank][c], pv, q)) return PHX_MC_RANGE_ERROR;
        a[rank][c] = q;
      }
    }
    for (std::size_t j = 0; j < b_cnt; ++j) {
      if (!b[rank][j].zero()) {
        WideRat<N> q;
        if (!rat_div(b[rank][j], pv, q)) return PHX_MC_RANGE_ERROR;
        b[rank][j] = q;
      }
    }
    for (std::size_t r = 0; r < r_cnt; ++r) {
      if (r == rank || a[r][col].zero()) continue;
      const WideRat<N> factor = a[r][col];
      a[r][col] = WideRat<N>{};
      for (std::size_t c = col + 1; c < c_cnt; ++c) {
        if (a[rank][c].zero()) continue;
        WideRat<N> prod;
        WideRat<N> diff;
        if (!rat_mul(factor, a[rank][c], prod) || !rat_sub(a[r][c], prod, diff)) {
          return PHX_MC_RANGE_ERROR;
        }
        a[r][c] = diff;
      }
      for (std::size_t j = 0; j < b_cnt; ++j) {
        if (b[rank][j].zero()) continue;
        WideRat<N> prod;
        WideRat<N> diff;
        if (!rat_mul(factor, b[rank][j], prod) || !rat_sub(b[r][j], prod, diff)) {
          return PHX_MC_RANGE_ERROR;
        }
        b[r][j] = diff;
      }
    }
    ++rank;
  }

  int32_t consistent = 1;
  for (std::size_t r = rank; r < r_cnt && consistent == 1; ++r) {
    for (std::size_t j = 0; j < b_cnt; ++j) {
      if (!b[r][j].zero()) {
        consistent = 0;
        break;
      }
    }
  }

  *out_rank = static_cast<int32_t>(rank);
  *out_consistent = consistent;
  if (rank == c_cnt && consistent == 1) {
    for (std::size_t c = 0; c < c_cnt; ++c) {
      for (std::size_t j = 0; j < b_cnt; ++j) {
        const std::size_t off = (c * b_cnt + j) * stride;
        rat_store(b[c][j], out_x_num + off, out_x_den + off);
      }
    }
  }
  return PHX_MC_OK;
}

}  // namespace

int32_t tspline_junction_extensions(int64_t vertex_count, const int64_t* vertex_uv,
                                    int64_t edge_count, const int32_t* edge_verts,
                                    const uint8_t* edge_axis, const int64_t* domain_uv,
                                    int64_t max_extensions, int64_t* out_extension_count,
                                    phx_mc_tspline_extension* out_extensions,
                                    int32_t* out_analysis_suitable) {
  if (vertex_count < 0 || edge_count < 0 || max_extensions < 0 || domain_uv == nullptr ||
      out_extension_count == nullptr || out_analysis_suitable == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (vertex_count > 0 && vertex_uv == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (edge_count > 0 && (edge_verts == nullptr || edge_axis == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_extensions > 0 && out_extensions == nullptr) return PHX_MC_INVALID_ARGUMENT;

  const int64_t u0 = domain_uv[0];
  const int64_t u1 = domain_uv[1];
  const int64_t v0 = domain_uv[2];
  const int64_t v1 = domain_uv[3];
  if (u0 >= u1 || v0 >= v1) return PHX_MC_INVALID_ARGUMENT;

  const std::size_t vc = static_cast<std::size_t>(vertex_count);
  const std::size_t ec = static_cast<std::size_t>(edge_count);
  if (vertex_count > std::numeric_limits<int32_t>::max() ||
      !addressable(vertex_count, 2, sizeof(int64_t)) ||
      !addressable(edge_count, 2, sizeof(int32_t)) ||
      !addressable(max_extensions, 1, sizeof(phx_mc_tspline_extension))) {
    return PHX_MC_RANGE_ERROR;
  }

  std::vector<uint8_t> dir_mask(vc, 0);
  std::vector<AxisEdge> u_edges;
  std::vector<AxisEdge> v_edges;
  u_edges.reserve(ec);
  v_edges.reserve(ec);

  for (std::size_t e = 0; e < ec; ++e) {
    const int32_t a = edge_verts[2 * e];
    const int32_t b = edge_verts[2 * e + 1];
    const uint8_t axis = edge_axis[e];
    if (a < 0 || b < 0 || static_cast<int64_t>(a) >= vertex_count ||
        static_cast<int64_t>(b) >= vertex_count || a == b || axis > 1) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const std::size_t ua = static_cast<std::size_t>(a);
    const std::size_t ub = static_cast<std::size_t>(b);
    const int64_t au = vertex_uv[2 * ua];
    const int64_t av = vertex_uv[2 * ua + 1];
    const int64_t bu = vertex_uv[2 * ub];
    const int64_t bv = vertex_uv[2 * ub + 1];

    auto add_dir = [&](std::size_t src, int64_t su, int64_t sv, int64_t tu, int64_t tv) {
      if (tu < su) {
        dir_mask[src] |= 1u << 0;  // left
      } else if (tu > su) {
        dir_mask[src] |= 1u << 1;  // right
      } else if (tv < sv) {
        dir_mask[src] |= 1u << 2;  // down
      } else {
        dir_mask[src] |= 1u << 3;  // up
      }
    };
    add_dir(ua, au, av, bu, bv);
    add_dir(ub, bu, bv, au, av);

    if (axis == 0) {
      u_edges.push_back(AxisEdge{av, std::min(au, bu), std::max(au, bu)});
    } else {
      v_edges.push_back(AxisEdge{au, std::min(av, bv), std::max(av, bv)});
    }
  }

  std::vector<phx_mc_tspline_extension> extensions;
  std::vector<int64_t> crossings;
  std::vector<int64_t> lower;
  std::vector<int64_t> upper;

  for (std::size_t vid = 0; vid < vc; ++vid) {
    const int64_t u = vertex_uv[2 * vid];
    const int64_t v = vertex_uv[2 * vid + 1];
    if (u == u0 || u == u1 || v == v0 || v == v1) continue;
    const uint8_t mask = dir_mask[vid];
    if (std::popcount(mask) != 3) continue;

    int32_t missing = 0;
    for (int32_t d = 0; d < 4; ++d) {
      if ((mask & (uint8_t{1} << d)) == 0) {
        missing = d;
        break;
      }
    }
    const int32_t axis = (missing == 0 || missing == 1) ? 0 : 1;

    crossings.clear();
    lower.clear();
    upper.clear();

    phx_mc_tspline_extension ext{};
    ext.junction_vertex_id = static_cast<int32_t>(vid);
    ext.axis = axis;
    ext.missing_direction = missing;

    if (axis == 0) {
      for (const auto& ve : v_edges) {
        if (ve.lo <= v && v <= ve.hi) crossings.push_back(ve.fixed);
      }
      std::sort(crossings.begin(), crossings.end());
      crossings.erase(std::unique(crossings.begin(), crossings.end()), crossings.end());
      for (const int64_t val : crossings) {
        if (val < u) {
          lower.push_back(val);
        } else if (val > u) {
          upper.push_back(val);
        }
      }
      const auto& backward_values = (missing == 1) ? lower : upper;
      const auto& forward_values = (missing == 1) ? upper : lower;
      const int64_t backward = backward_values.empty() ? u
                                                       : ((missing == 1) ? backward_values.back()
                                                                         : backward_values.front());
      if (missing == 1) {
        const int64_t forward =
            forward_values.empty()
                ? u
                : forward_values[std::min<std::size_t>(1, forward_values.size() - 1)];
        ext.segment[0] = backward;
        ext.segment[1] = forward;
        ext.segment[2] = v;
        ext.segment[3] = v;
      } else {
        const int64_t forward =
            forward_values.empty()
                ? u
                : forward_values[forward_values.size() >= 2 ? forward_values.size() - 2 : 0];
        ext.segment[0] = forward;
        ext.segment[1] = backward;
        ext.segment[2] = v;
        ext.segment[3] = v;
      }
      ext.backward_crossings =
          static_cast<int32_t>(std::min<std::size_t>(1, backward_values.size()));
      ext.forward_crossings = static_cast<int32_t>(std::min<std::size_t>(2, forward_values.size()));
      if (ext.segment[0] < ext.segment[1]) extensions.push_back(ext);
    } else {
      for (const auto& ue : u_edges) {
        if (ue.lo <= u && u <= ue.hi) crossings.push_back(ue.fixed);
      }
      std::sort(crossings.begin(), crossings.end());
      crossings.erase(std::unique(crossings.begin(), crossings.end()), crossings.end());
      for (const int64_t val : crossings) {
        if (val < v) {
          lower.push_back(val);
        } else if (val > v) {
          upper.push_back(val);
        }
      }
      const auto& backward_values = (missing == 3) ? lower : upper;
      const auto& forward_values = (missing == 3) ? upper : lower;
      const int64_t backward = backward_values.empty() ? v
                                                       : ((missing == 3) ? backward_values.back()
                                                                         : backward_values.front());
      if (missing == 3) {
        const int64_t forward =
            forward_values.empty()
                ? v
                : forward_values[std::min<std::size_t>(1, forward_values.size() - 1)];
        ext.segment[0] = u;
        ext.segment[1] = u;
        ext.segment[2] = backward;
        ext.segment[3] = forward;
      } else {
        const int64_t forward =
            forward_values.empty()
                ? v
                : forward_values[forward_values.size() >= 2 ? forward_values.size() - 2 : 0];
        ext.segment[0] = u;
        ext.segment[1] = u;
        ext.segment[2] = forward;
        ext.segment[3] = backward;
      }
      ext.backward_crossings =
          static_cast<int32_t>(std::min<std::size_t>(1, backward_values.size()));
      ext.forward_crossings = static_cast<int32_t>(std::min<std::size_t>(2, forward_values.size()));
      if (ext.segment[2] < ext.segment[3]) extensions.push_back(ext);
    }
  }

  int32_t analysis_suitable = 1;
  for (std::size_t i = 0; i < extensions.size() && analysis_suitable == 1; ++i) {
    if (extensions[i].axis != 0) continue;
    const int64_t hu0 = extensions[i].segment[0];
    const int64_t hu1 = extensions[i].segment[1];
    const int64_t hv = extensions[i].segment[2];
    for (const auto& other : extensions) {
      if (other.axis != 1) continue;
      const int64_t vu = other.segment[0];
      const int64_t vv0 = other.segment[2];
      const int64_t vv1 = other.segment[3];
      if (hu0 <= vu && vu <= hu1 && vv0 <= hv && hv <= vv1) {
        analysis_suitable = 0;
        break;
      }
    }
  }

  *out_extension_count = static_cast<int64_t>(extensions.size());
  *out_analysis_suitable = analysis_suitable;
  if (static_cast<int64_t>(extensions.size()) > max_extensions) return PHX_MC_CAPACITY_EXCEEDED;
  for (std::size_t i = 0; i < extensions.size(); ++i) {
    out_extensions[i] = extensions[i];
  }
  return PHX_MC_OK;
}

int32_t tspline_verify_trace_continuity(int64_t piece_count, int32_t continuity_order,
                                        int32_t word_limbs, const uint8_t* piece_bounds_num,
                                        const uint8_t* piece_bounds_den,
                                        const int64_t* piece_row_offsets,
                                        const int32_t* anchor_rows, const uint8_t* ops_num,
                                        const uint8_t* ops_den, int32_t* out_continuous) {
  if (piece_count < 0 || continuity_order < 0 || continuity_order > kBicubicDegree ||
      piece_row_offsets == nullptr || out_continuous == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (piece_count > 0 && (piece_bounds_num == nullptr || piece_bounds_den == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (piece_count == 0) {
    *out_continuous = 1;
    return PHX_MC_OK;
  }
  if (word_limbs != 4 && word_limbs != 8 && word_limbs != 16) return PHX_MC_INVALID_ARGUMENT;
  const std::size_t stride = static_cast<std::size_t>(word_limbs) * 8;
  if (piece_count == std::numeric_limits<int64_t>::max() ||
      !addressable(piece_count + 1, 1, sizeof(int64_t)) || !addressable(piece_count, 4, stride)) {
    return PHX_MC_RANGE_ERROR;
  }
  switch (word_limbs) {
    case 4:
      return verify_trace_continuity_impl<4>(piece_count, continuity_order, piece_bounds_num,
                                             piece_bounds_den, piece_row_offsets, anchor_rows,
                                             ops_num, ops_den, out_continuous);
    case 8:
      return verify_trace_continuity_impl<8>(piece_count, continuity_order, piece_bounds_num,
                                             piece_bounds_den, piece_row_offsets, anchor_rows,
                                             ops_num, ops_den, out_continuous);
    case 16:
      return verify_trace_continuity_impl<16>(piece_count, continuity_order, piece_bounds_num,
                                              piece_bounds_den, piece_row_offsets, anchor_rows,
                                              ops_num, ops_den, out_continuous);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

int32_t tspline_piece_jacobian_bounds(int64_t piece_count, int32_t ambient_dim, int32_t word_limbs,
                                      const uint8_t* homogeneous_pieces_num,
                                      const uint8_t* homogeneous_pieces_den,
                                      const uint8_t* piece_widths_num,
                                      const uint8_t* piece_widths_den, int32_t* out_denom_positive,
                                      uint8_t* out_piece_valid, uint8_t* out_piece_denom_lower_num,
                                      uint8_t* out_piece_denom_lower_den,
                                      uint8_t* out_deriv_lower_num, uint8_t* out_deriv_lower_den,
                                      uint8_t* out_deriv_upper_num, uint8_t* out_deriv_upper_den) {
  if (piece_count < 0 || ambient_dim < 1 || out_denom_positive == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (piece_count == 0) {
    *out_denom_positive = 1;
    return PHX_MC_OK;
  }
  if (homogeneous_pieces_num == nullptr || homogeneous_pieces_den == nullptr ||
      piece_widths_num == nullptr || piece_widths_den == nullptr || out_piece_valid == nullptr ||
      out_piece_denom_lower_num == nullptr || out_piece_denom_lower_den == nullptr ||
      out_deriv_lower_num == nullptr || out_deriv_lower_den == nullptr ||
      out_deriv_upper_num == nullptr || out_deriv_upper_den == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (word_limbs != 4 && word_limbs != 8 && word_limbs != 16) return PHX_MC_INVALID_ARGUMENT;
  const std::size_t stride = static_cast<std::size_t>(word_limbs) * 8;
  const int64_t comps = static_cast<int64_t>(ambient_dim) + 1;
  if (!addressable(16, comps, stride) || !addressable(piece_count, 16 * comps, stride) ||
      !addressable(piece_count, 2, stride) ||
      !addressable(piece_count, static_cast<int64_t>(ambient_dim) * 2, stride)) {
    return PHX_MC_RANGE_ERROR;
  }
  switch (word_limbs) {
    case 4:
      return piece_jacobian_bounds_impl<4>(
          piece_count, ambient_dim, homogeneous_pieces_num, homogeneous_pieces_den,
          piece_widths_num, piece_widths_den, out_denom_positive, out_piece_valid,
          out_piece_denom_lower_num, out_piece_denom_lower_den, out_deriv_lower_num,
          out_deriv_lower_den, out_deriv_upper_num, out_deriv_upper_den);
    case 8:
      return piece_jacobian_bounds_impl<8>(
          piece_count, ambient_dim, homogeneous_pieces_num, homogeneous_pieces_den,
          piece_widths_num, piece_widths_den, out_denom_positive, out_piece_valid,
          out_piece_denom_lower_num, out_piece_denom_lower_den, out_deriv_lower_num,
          out_deriv_lower_den, out_deriv_upper_num, out_deriv_upper_den);
    case 16:
      return piece_jacobian_bounds_impl<16>(
          piece_count, ambient_dim, homogeneous_pieces_num, homogeneous_pieces_den,
          piece_widths_num, piece_widths_den, out_denom_positive, out_piece_valid,
          out_piece_denom_lower_num, out_piece_denom_lower_den, out_deriv_lower_num,
          out_deriv_lower_den, out_deriv_upper_num, out_deriv_upper_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

int32_t tspline_solve_local_transfer(int32_t rows, int32_t cols, int32_t rhs_count,
                                     int32_t word_limbs, const uint8_t* a_num, const uint8_t* a_den,
                                     const uint8_t* b_num, const uint8_t* b_den, int32_t* out_rank,
                                     int32_t* out_consistent, uint8_t* out_x_num,
                                     uint8_t* out_x_den) {
  if (rows < 0 || cols < 0 || rhs_count < 0 || out_rank == nullptr || out_consistent == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (rows > 0 && cols > 0 && (a_num == nullptr || a_den == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (rows > 0 && rhs_count > 0 && (b_num == nullptr || b_den == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (cols > 0 && rhs_count > 0 && (out_x_num == nullptr || out_x_den == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (word_limbs != 4 && word_limbs != 8 && word_limbs != 16) return PHX_MC_INVALID_ARGUMENT;
  const std::size_t stride = static_cast<std::size_t>(word_limbs) * 8;
  if (!addressable(rows, cols, stride) || !addressable(rows, rhs_count, stride) ||
      !addressable(cols, rhs_count, stride)) {
    return PHX_MC_RANGE_ERROR;
  }
  switch (word_limbs) {
    case 4:
      return solve_local_transfer_impl<4>(rows, cols, rhs_count, a_num, a_den, b_num, b_den,
                                          out_rank, out_consistent, out_x_num, out_x_den);
    case 8:
      return solve_local_transfer_impl<8>(rows, cols, rhs_count, a_num, a_den, b_num, b_den,
                                          out_rank, out_consistent, out_x_num, out_x_den);
    case 16:
      return solve_local_transfer_impl<16>(rows, cols, rhs_count, a_num, a_den, b_num, b_den,
                                           out_rank, out_consistent, out_x_num, out_x_den);
    default:
      return PHX_MC_INVALID_ARGUMENT;
  }
}

}  // namespace phx::mc::spline
