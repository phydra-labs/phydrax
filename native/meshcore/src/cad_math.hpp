// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared CAD vector, 2x2 linear/interval solve, tangent-frame, and interval
// jet helpers built on geometry3.hpp, directed_interval.hpp, and cad_krawczyk.hpp.
#pragma once

#include <array>
#include <cmath>

#include "cad_krawczyk.hpp"
#include "directed_interval.hpp"
#include "geometry3.hpp"

namespace phx::mc::cad {

inline double clean_zero(double x) noexcept { return x == 0.0 ? 0.0 : x; }

inline double dot3(const double a[3], const double b[3]) noexcept {
  return geometry::dot(a, b);
}

inline void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  geometry::cross(a, b, out);
}

inline double norm3(const double v[3]) noexcept { return geometry::length(v); }

inline double dist3(const double a[3], const double b[3]) noexcept {
  return std::sqrt(geometry::squared_distance(a, b));
}

inline double dist3_upper(const double a[3], const double b[3]) noexcept {
  if (a[0] == b[0] && a[1] == b[1] && a[2] == b[2]) return 0.0;
  const std::array<double, 3> pa = {a[0], a[1], a[2]};
  const std::array<double, 3> pb = {b[0], b[1], b[2]};
  return remesh::norm_upper(remesh::enclosed_difference(pa, pb));
}

inline bool normalize3(const double v[3], double out[3]) noexcept {
  const double len = norm3(v);
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  out[0] = v[0] / len;
  out[1] = v[1] / len;
  out[2] = v[2] / len;
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

inline bool solve_2x2(double a00, double a01, double a10, double a11, double b0, double b1,
                      double& x0, double& x1) noexcept {
  const double det = a00 * a11 - a01 * a10;
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  x0 = (a11 * b0 - a01 * b1) / det;
  x1 = (a00 * b1 - a10 * b0) / det;
  return std::isfinite(x0) && std::isfinite(x1);
}

inline bool interval_solve_2x2(const Interval& a00, const Interval& a01, const Interval& a10,
                               const Interval& a11, const Interval& b0, const Interval& b1,
                               Interval& x0, Interval& x1) noexcept {
  const Interval det = remesh::subtract(remesh::multiply(a00, a11), remesh::multiply(a01, a10));
  if (interval_contains_zero(det) || !remesh::finite(det)) return false;
  const Interval n0 = remesh::subtract(remesh::multiply(a11, b0), remesh::multiply(a01, b1));
  const Interval n1 = remesh::subtract(remesh::multiply(a00, b1), remesh::multiply(a10, b0));
  return interval_div(n0, det, x0) && interval_div(n1, det, x1);
}

inline bool interval_solve_2x2(const Interval& e, const Interval& f, const Interval& g,
                               const Interval& b0, const Interval& b1, Interval& x0,
                               Interval& x1) noexcept {
  const Interval det = remesh::subtract(remesh::multiply(e, g), interval_sq(f));
  if (!(det.lower > 0.0) || !remesh::finite(det)) return false;
  const Interval n0 = remesh::subtract(remesh::multiply(g, b0), remesh::multiply(f, b1));
  const Interval n1 = remesh::subtract(remesh::multiply(e, b1), remesh::multiply(f, b0));
  return interval_div(n0, det, x0) && interval_div(n1, det, x1);
}

inline void build_tangent_frame(const double normal[3], double ea[3], double eb[3]) noexcept {
  const double ax = std::fabs(normal[0]);
  const double ay = std::fabs(normal[1]);
  const double az = std::fabs(normal[2]);
  double ref[3] = {0.0, 0.0, 0.0};
  if (ax <= ay && ax <= az) {
    ref[0] = 1.0;
  } else if (ay <= az) {
    ref[1] = 1.0;
  } else {
    ref[2] = 1.0;
  }
  double proj[3];
  const double d = dot3(ref, normal);
  for (int c = 0; c < 3; ++c) proj[c] = ref[c] - d * normal[c];
  normalize3(proj, ea);
  cross3(normal, ea, eb);
  normalize3(eb, eb);
}

inline remesh::IntervalVector jet_iv(const double* lo, const double* hi, int term) noexcept {
  return {Interval{lo[3 * term + 0], hi[3 * term + 0]},
          Interval{lo[3 * term + 1], hi[3 * term + 1]},
          Interval{lo[3 * term + 2], hi[3 * term + 2]}};
}

inline remesh::IntervalVector iv_add(const remesh::IntervalVector& a,
                                     const remesh::IntervalVector& b) noexcept {
  return {remesh::add(a[0], b[0]), remesh::add(a[1], b[1]), remesh::add(a[2], b[2])};
}

inline remesh::IntervalVector iv_sub(const remesh::IntervalVector& a,
                                     const remesh::IntervalVector& b) noexcept {
  return {remesh::subtract(a[0], b[0]), remesh::subtract(a[1], b[1]),
          remesh::subtract(a[2], b[2])};
}

inline remesh::IntervalVector iv_scale(const Interval& s,
                                       const remesh::IntervalVector& v) noexcept {
  return {remesh::multiply(s, v[0]), remesh::multiply(s, v[1]), remesh::multiply(s, v[2])};
}

}  // namespace phx::mc::cad
