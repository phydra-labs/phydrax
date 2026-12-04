// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "bspline_extract.hpp"
#include "check.hpp"
#include "phx_tspline.h"
#include "wide_integer.hpp"

namespace {

template <std::size_t N>
void pack_rats(const std::vector<std::pair<int64_t, int64_t>>& vals, std::vector<uint8_t>& nums,
               std::vector<uint8_t>& dens) {
  const std::size_t stride = 8 * N;
  nums.assign(vals.size() * stride, 0);
  dens.assign(vals.size() * stride, 0);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    phx::mc::WideInt<N>::from_int64(vals[i].first).store(nums.data() + i * stride);
    phx::mc::WideInt<N>::from_int64(vals[i].second).store(dens.data() + i * stride);
  }
}

template <std::size_t N>
std::pair<int64_t, int64_t> unpack_rat_i64(const std::vector<uint8_t>& nums,
                                           const std::vector<uint8_t>& dens, std::size_t idx) {
  const std::size_t stride = 8 * N;
  const auto n = phx::mc::WideInt<N>::load(nums.data() + idx * stride);
  const auto d = phx::mc::WideInt<N>::load(dens.data() + idx * stride);
  return {static_cast<int64_t>(n.limb[0]), static_cast<int64_t>(d.limb[0])};
}

void test_bezier_extract_f64_and_interval() {
  // Cubic open B-spline with 6 controls and knots [0,0,0,0, 1, 2, 3,3,3,3] -> 3 spans.
  const std::array<double, 10> knots = {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0};
  const std::array<double, 12> controls = {
      0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 1.5, 3.0, 0.5, 3.5, 0.0,
  };
  int64_t span_count = 0;
  // Query capacity first.
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(6, 2, 3, knots.data(), controls.data(), 1,
                                              &span_count, nullptr,
                                              nullptr) == PHX_MC_INVALID_ARGUMENT);
  std::vector<double> small_pieces(4 * 2);
  std::vector<double> small_bounds(2);
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(6, 2, 3, knots.data(), controls.data(), 1,
                                              &span_count, small_pieces.data(),
                                              small_bounds.data()) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(span_count == 3);

  std::vector<double> pieces(3 * 4 * 2, 0.0);
  std::vector<double> bounds(3 * 2, 0.0);
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(6, 2, 3, knots.data(), controls.data(), 3,
                                              &span_count, pieces.data(),
                                              bounds.data()) == PHX_MC_OK);
  PHX_CHECK(span_count == 3);
  PHX_CHECK(bounds[0] == 0.0 && bounds[1] == 1.0);
  PHX_CHECK(bounds[2] == 1.0 && bounds[3] == 2.0);
  PHX_CHECK(bounds[4] == 2.0 && bounds[5] == 3.0);

  // Outward-rounded interval extraction must enclose point extraction everywhere.
  std::vector<double> lo_pieces(3 * 4 * 2, 0.0);
  std::vector<double> hi_pieces(3 * 4 * 2, 0.0);
  std::vector<double> iv_bounds(3 * 2, 0.0);
  int64_t iv_spans = 0;
  PHX_CHECK(phx_mc_bspline_bezier_extract_interval(
                6, 2, 3, knots.data(), controls.data(), controls.data(), 3, &iv_spans,
                lo_pieces.data(), hi_pieces.data(), iv_bounds.data()) == PHX_MC_OK);
  PHX_CHECK(iv_spans == 3);
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    PHX_CHECK(lo_pieces[i] <= pieces[i]);
    PHX_CHECK(pieces[i] <= hi_pieces[i]);
  }
  // C^0 continuity between adjacent spans at shared endpoints.
  for (std::size_t c = 0; c < 2; ++c) {
    PHX_CHECK(std::abs(pieces[(0 * 4 + 3) * 2 + c] - pieces[(1 * 4 + 0) * 2 + c]) < 1e-14);
    PHX_CHECK(std::abs(pieces[(1 * 4 + 3) * 2 + c] - pieces[(2 * 4 + 0) * 2 + c]) < 1e-14);
  }
}

void test_span_and_basis_extract_exact() {
  // Uniform cubic span on [0, 1] with local knots [-3, -2, -1, 0, 1, 2, 3, 4].
  const std::vector<std::pair<int64_t, int64_t>> local_knots = {
      {-3, 1}, {-2, 1}, {-1, 1}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {4, 1},
  };
  std::vector<uint8_t> lk_num;
  std::vector<uint8_t> lk_den;
  pack_rats<4>(local_knots, lk_num, lk_den);
  std::vector<uint8_t> out_num(16 * 32, 0);
  std::vector<uint8_t> out_den(16 * 32, 0);
  PHX_CHECK(phx_mc_bspline_span_extract_exact(3, 4, lk_num.data(), lk_den.data(), out_num.data(),
                                              out_den.data()) == PHX_MC_OK);

  // Known uniform cubic B-spline-to-Bernstein matrix C (rows=controls 0..3, cols=Bernstein 0..3):
  // row 0: [1/6, 0, 0, 0]
  // row 1: [2/3, 2/3, 1/3, 1/6]
  // row 2: [1/6, 1/3, 2/3, 2/3]
  // row 3: [0,   0,   0,   1/6]
  const std::array<std::pair<int64_t, int64_t>, 16> expected = {{
      {1, 6},
      {0, 1},
      {0, 1},
      {0, 1},
      {2, 3},
      {2, 3},
      {1, 3},
      {1, 6},
      {1, 6},
      {1, 3},
      {2, 3},
      {2, 3},
      {0, 1},
      {0, 1},
      {0, 1},
      {1, 6},
  }};
  for (std::size_t i = 0; i < 16; ++i) {
    const auto got = unpack_rat_i64<4>(out_num, out_den, i);
    PHX_CHECK(got == expected[i]);
  }

  // Single basis extraction must match row 1 of the uniform span matrix on [0, 1].
  std::vector<uint8_t> lo_n;
  std::vector<uint8_t> lo_d;
  std::vector<uint8_t> hi_n;
  std::vector<uint8_t> hi_d;
  pack_rats<4>({{0, 1}}, lo_n, lo_d);
  pack_rats<4>({{1, 1}}, hi_n, hi_d);
  std::vector<uint8_t> b_num(4 * 32, 0);
  std::vector<uint8_t> b_den(4 * 32, 0);
  PHX_CHECK(phx_mc_bspline_basis_extract_exact(8, 3, 1, 4, lk_num.data(), lk_den.data(),
                                               lo_n.data(), lo_d.data(), hi_n.data(), hi_d.data(),
                                               b_num.data(), b_den.data()) == PHX_MC_OK);
  for (std::size_t j = 0; j < 4; ++j) {
    PHX_CHECK(unpack_rat_i64<4>(b_num, b_den, j) == expected[4 + j]);
  }

  // Disjoint interval [5, 6] gives all zeros.
  pack_rats<4>({{5, 1}}, lo_n, lo_d);
  pack_rats<4>({{6, 1}}, hi_n, hi_d);
  PHX_CHECK(phx_mc_bspline_basis_extract_exact(8, 3, 1, 4, lk_num.data(), lk_den.data(),
                                               lo_n.data(), lo_d.data(), hi_n.data(), hi_d.data(),
                                               b_num.data(), b_den.data()) == PHX_MC_OK);
  for (std::size_t j = 0; j < 4; ++j) {
    PHX_CHECK(unpack_rat_i64<4>(b_num, b_den, j) == std::make_pair(int64_t{0}, int64_t{1}));
  }

  // Interval cut by interior knot [0, 2] is rejected.
  pack_rats<4>({{0, 1}}, lo_n, lo_d);
  pack_rats<4>({{2, 1}}, hi_n, hi_d);
  PHX_CHECK(phx_mc_bspline_basis_extract_exact(8, 3, 1, 4, lk_num.data(), lk_den.data(),
                                               lo_n.data(), lo_d.data(), hi_n.data(), hi_d.data(),
                                               b_num.data(), b_den.data()) == PHX_MC_INVALID_INPUT);
}

void test_bernstein_products_and_overflow() {
  // (1 - t) * t = [1, 0] * [0, 1] -> degree 2 Bernstein net [0, 1/2, 0].
  std::vector<uint8_t> l_n;
  std::vector<uint8_t> l_d;
  std::vector<uint8_t> r_n;
  std::vector<uint8_t> r_d;
  pack_rats<4>({{1, 1}, {0, 1}}, l_n, l_d);
  pack_rats<4>({{0, 1}, {1, 1}}, r_n, r_d);
  std::vector<uint8_t> out_n(3 * 32, 0);
  std::vector<uint8_t> out_d(3 * 32, 0);
  PHX_CHECK(phx_mc_bernstein_product_1d_exact(1, 1, 4, l_n.data(), l_d.data(), r_n.data(),
                                              r_d.data(), out_n.data(), out_d.data()) == PHX_MC_OK);
  PHX_CHECK(unpack_rat_i64<4>(out_n, out_d, 0) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(out_n, out_d, 1) == std::make_pair(int64_t{1}, int64_t{2}));
  PHX_CHECK(unpack_rat_i64<4>(out_n, out_d, 2) == std::make_pair(int64_t{0}, int64_t{1}));

  // 2D tensor Bernstein product of constant 2/3 and (u + v) on [0,1]^2.
  pack_rats<4>({{2, 3}}, l_n, l_d);
  pack_rats<4>({{0, 1}, {1, 1}, {1, 1}, {2, 1}}, r_n, r_d);
  std::vector<uint8_t> out2_n(4 * 32, 0);
  std::vector<uint8_t> out2_d(4 * 32, 0);
  PHX_CHECK(phx_mc_bernstein_product_2d_exact(0, 0, 1, 1, 4, l_n.data(), l_d.data(), r_n.data(),
                                              r_d.data(), out2_n.data(),
                                              out2_d.data()) == PHX_MC_OK);
  PHX_CHECK(unpack_rat_i64<4>(out2_n, out2_d, 0) == std::make_pair(int64_t{0}, int64_t{1}));
  PHX_CHECK(unpack_rat_i64<4>(out2_n, out2_d, 1) == std::make_pair(int64_t{2}, int64_t{3}));
  PHX_CHECK(unpack_rat_i64<4>(out2_n, out2_d, 2) == std::make_pair(int64_t{2}, int64_t{3}));
  PHX_CHECK(unpack_rat_i64<4>(out2_n, out2_d, 3) == std::make_pair(int64_t{4}, int64_t{3}));

  // Checked overflow in 4-limb (256-bit) arithmetic returns PHX_MC_RANGE_ERROR.
  phx::mc::WideInt<4> huge{};
  huge.limb[3] = std::uint64_t{1} << 60;  // 2^252
  const phx::mc::WideInt<4> one = phx::mc::WideInt<4>::from_uint64(1);
  std::vector<uint8_t> hn(32, 0);
  std::vector<uint8_t> hd(32, 0);
  huge.store(hn.data());
  one.store(hd.data());
  std::vector<uint8_t> on(32, 0);
  std::vector<uint8_t> od(32, 0);
  PHX_CHECK(phx_mc_bernstein_product_1d_exact(0, 0, 4, hn.data(), hd.data(), hn.data(), hd.data(),
                                              on.data(), od.data()) == PHX_MC_RANGE_ERROR);
}

void test_unclamped_many_span_and_validation() {
  // Unclamped cubic B-spline with 40 spans: f(t) = t (Greville abscissae for uniform knots 0..45)
  // For uniform knots t_i = i (i = 0..46), control_count = 43, degree = 3,
  // active domain is [3, 43] (40 spans). Greville abscissa g_i = (t_{i+1}+t_{i+2}+t_{i+3})/3 = i+2.
  // Setting P_i = i + 2 reproduces f(t) = t identically on every span [s+3, s+4],
  // so Bernstein controls on [a, a+1] must be [a, a + 1/3, a + 2/3, a + 1]!
  const int64_t control_count = 43;
  const int32_t degree = 3;
  std::vector<double> knots(static_cast<std::size_t>(control_count + degree + 1));
  for (std::size_t i = 0; i < knots.size(); ++i)
    knots[i] = static_cast<double>(i);
  std::vector<double> controls(static_cast<std::size_t>(control_count));
  for (int64_t i = 0; i < control_count; ++i)
    controls[static_cast<std::size_t>(i)] = static_cast<double>(i + 2);

  int64_t span_count = 0;
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(control_count, 1, degree, knots.data(),
                                              controls.data(), 0, &span_count, nullptr,
                                              nullptr) == PHX_MC_CAPACITY_EXCEEDED);
  PHX_CHECK(span_count == 40);

  std::vector<double> pieces(static_cast<std::size_t>(span_count * (degree + 1)));
  std::vector<double> bounds(static_cast<std::size_t>(span_count * 2));
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(control_count, 1, degree, knots.data(),
                                              controls.data(), span_count, &span_count,
                                              pieces.data(), bounds.data()) == PHX_MC_OK);
  std::vector<double> lo_pieces(pieces.size());
  std::vector<double> hi_pieces(pieces.size());
  std::vector<double> iv_bounds(bounds.size());
  int64_t iv_spans = 0;
  PHX_CHECK(phx_mc_bspline_bezier_extract_interval(control_count, 1, degree, knots.data(),
                                                   controls.data(), controls.data(), span_count,
                                                   &iv_spans, lo_pieces.data(), hi_pieces.data(),
                                                   iv_bounds.data()) == PHX_MC_OK);
  PHX_CHECK(iv_spans == 40);
  for (int64_t s = 0; s < span_count; ++s) {
    const double a = static_cast<double>(s + 3);
    PHX_CHECK(bounds[static_cast<std::size_t>(2 * s)] == a);
    PHX_CHECK(bounds[static_cast<std::size_t>(2 * s + 1)] == a + 1.0);
    for (int32_t j = 0; j <= degree; ++j) {
      const double expected = a + static_cast<double>(j) / 3.0;
      const std::size_t idx = static_cast<std::size_t>(s * (degree + 1) + j);
      PHX_CHECK(std::fabs(pieces[idx] - expected) < 1e-12);
      PHX_CHECK(lo_pieces[idx] <= expected + 1e-15);
      PHX_CHECK(hi_pieces[idx] >= expected - 1e-15);
    }
  }

  // Non-finite control point must be rejected in bezier_extract_f64.
  std::vector<double> bad_controls = controls;
  bad_controls[5] = std::numeric_limits<double>::quiet_NaN();
  PHX_CHECK(phx_mc_bspline_bezier_extract_f64(
                control_count, 1, degree, knots.data(), bad_controls.data(), span_count,
                &span_count, pieces.data(), bounds.data()) == PHX_MC_NONFINITE_INPUT);

  // Non-monotonic knots must be rejected in basis_extract_exact.
  const std::vector<std::pair<int64_t, int64_t>> bad_knots = {
      {0, 1}, {1, 1}, {3, 1}, {2, 1}, {4, 1}, {5, 1},
  };
  std::vector<uint8_t> bk_n, bk_d, lo_n, lo_d, hi_n, hi_d;
  pack_rats<4>(bad_knots, bk_n, bk_d);
  pack_rats<4>({{1, 1}}, lo_n, lo_d);
  pack_rats<4>({{2, 1}}, hi_n, hi_d);
  std::vector<uint8_t> b_n(3 * 32, 0), b_d(3 * 32, 0);
  PHX_CHECK(phx_mc_bspline_basis_extract_exact(6, 2, 1, 4, bk_n.data(), bk_d.data(), lo_n.data(),
                                               lo_d.data(), hi_n.data(), hi_d.data(), b_n.data(),
                                               b_d.data()) == PHX_MC_INVALID_INPUT);
}

}  // namespace

int main() {
  test_bezier_extract_f64_and_interval();
  test_span_and_basis_extract_exact();
  test_bernstein_products_and_overflow();
  test_unclamped_many_span_and_validation();
  return 0;
}
