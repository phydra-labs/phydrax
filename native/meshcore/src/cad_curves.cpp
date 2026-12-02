// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_curves.hpp"
#include "cad_faces.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>

namespace phx::mc::cad {
namespace {

constexpr int kDepth = 32;
constexpr int kSagDepth = 12;
constexpr std::size_t kMaxPoints = 1000000;

struct Use {
  int32_t row, face;
};
// h: the size; corner: the size without a polar trim's chart-linear span
// (the share of a corner's first segments, discretize_curves).
struct Sample {
  double s, speed, h, corner = 0;
};
// An end of a seam (a p-curve constant in u) on a polar trim line
// (cad_faces.hpp): the use, its u, the line, the face's side of it, the
// face's chart and the use's v at its parameter's two ends.
struct PolarSeam {
  std::size_t use;
  double u, line, direction;
  SphereChart chart;
  double v[2];
};

struct Context {
  const CadGeometry& geometry;
  const CurveControls& controls;
  CurveStatistics& stats;
  int32_t curve;
  const std::vector<Use>& uses;
  EvaluationWorkspace workspace{};
  double feature_size = std::numeric_limits<double>::infinity();
  bool failed = false;
  int32_t failure_status = PHX_MC_UNRESOLVED;
  // Per corner: the smallest end size of the curves meeting there (null
  // while those are measured).
  const std::vector<double>* corner_sizes = nullptr;
  // The curve's polar seam ends (polar_seam_ends), found on first use.
  std::vector<PolarSeam> polar_seams{};
  bool polar_seams_found = false;

  const std::vector<PolarSeam>& polar_seam_ends() {
    if (polar_seams_found) return polar_seams;
    polar_seams_found = true;
    for (std::size_t i = 0; i < uses.size(); ++i) {
      double ends[2][6];
      bool evaluated = true;
      for (int k = 0; k < 2; ++k) {
        const double t = use_parameter(uses[i].row, k);
        evaluated = evaluated &&
                    geometry.jets(geometry.pcurve_node(uses[i].row), &t, 1, ends[k], workspace);
      }
      if (!evaluated || ends[0][2] != 0 || ends[1][2] != 0 || ends[0][1] == ends[1][1]) continue;
      for (int k = 0; k < 2; ++k) {
        PolarSeam seam{i, ends[k][0], ends[k][1], 0, {}, {ends[0][1], ends[1][1]}};
        if (polar_trim_line(geometry, uses[i].face, seam.line, workspace, seam.chart,
                            seam.direction))
          polar_seams.push_back(seam);
      }
    }
    return polar_seams;
  }

  double parameter(double s) const {
    const double* r = geometry.model().curve_ranges + 2 * int64_t{curve};
    if (s == 0) return r[0];
    if (s == 1) return r[1];
    return r[0] + s * (r[1] - r[0]);
  }
  double use_parameter(int32_t use, double s) const {
    const double* r = geometry.model().use_ranges + 2 * int64_t{use};
    if (s == 0) return r[0];
    if (s == 1) return r[1];
    return r[0] + s * (r[1] - r[0]);
  }
  bool value(double s, double* xyz) {
    const double t = parameter(s);
    ++stats.sag_evaluations;
    ++stats.value_evaluations;
    return geometry.jets(geometry.curve_node(curve), &t, 0, xyz, workspace);
  }
  // Distance from x to the nearest pole corner of the face (infinity if none).
  double pole_distance(int32_t face, const double* x) const {
    const auto& m = geometry.model();
    double nearest = std::numeric_limits<double>::infinity();
    for (int64_t l = 0; l < m.loop_count; ++l) {
      if (m.loop_surfaces[l] != face) continue;
      for (int64_t u = m.loop_use_offsets[l]; u < m.loop_use_offsets[l + 1]; ++u) {
        if (m.use_kinds[u] != 1) continue;
        const double* p = m.corner_points + 3 * m.use_entities[u];
        nearest = std::min(nearest, std::hypot(x[0] - p[0], x[1] - p[1], x[2] - p[2]));
      }
    }
    return nearest;
  }
  Sample sample(double s) {
    const auto& m = geometry.model();
    const double t = parameter(s);
    double jet[9], speed, curvature;
    ++stats.second_order_evaluations;
    if (!geometry.jets(geometry.curve_node(curve), &t, 2, jet, workspace)) {
      failure_status = PHX_MC_INVALID_INPUT;
      failed = true;
      return {s, 0, 0};
    }
    if (!curve_differential(jet, &speed, &curvature) || !std::isfinite(curvature)) {
      failed = true;
      return {s, 0, 0};
    }
    speed *= std::abs(m.curve_ranges[2 * curve + 1] - m.curve_ranges[2 * curve]);
    double h = feature_size;
    const double theta = controls.tolerance_fraction;
    const double ct = controls.curve_tolerances[curve];
    if (curvature > 0 && std::isfinite(ct)) h = std::min(h, std::sqrt(8 * theta * ct / curvature));
    // Per face use with a jet: its normal oriented by the model (both faces
    // alike, so -n1.n2 is the wedge cosine whatever the common sense) and its
    // normal curvatures across (kappa_n) and along (kappa_t) the curve.
    double rim_normals[2][3]{}, rim_across[2]{}, rim_along[2]{};
    int rim_faces = 0;
    double polar = std::numeric_limits<double>::infinity();
    for (const Use& use : uses) {
      // The curve takes each face's boundary-layer size: its segments are
      // fixed, and a segment longer than the face's unit across the
      // curvature leaves the kernel triangles it can neither split nor meet
      // (measured on the quadric with the tangent's size instead: proximity
      // refusals where the intersection curve runs along the cylinder axis).
      // A chord of length L has the lens kappa_l L^2 / 8 (the face's chart
      // arc vs the chart chord, mapped), and the layer triangles on it keep
      // their own error within the rest of theta tol (cad_faces.hpp); with
      // layer edges L as well, kappa L^2 / 4 + kappa_l L^2 / 8 <= theta tol:
      // L <= sqrt(4 theta tol / (kappa + kappa_l / 2)). The lens share stays
      // at most kLensShare: L <= sqrt(8 alpha theta tol / kappa_l).
      double face_size = 0;
      bool resolved = false, evaluated = false;
      for (int attempt = 0; attempt < 9 && !resolved; ++attempt) {
        if (attempt && s != 0 && s != 1) break;
        const double delta =
            std::ldexp(std::sqrt(std::numeric_limits<double>::epsilon()), attempt - 1);
        const double sample_s = attempt ? (s == 0 ? delta : 1 - delta) : s;
        const double u = use_parameter(use.row, sample_s);
        double pc[6], sj[18];
        ++stats.second_order_evaluations;
        if (!geometry.jets(geometry.pcurve_node(use.row), &u, 2, pc, workspace)) continue;
        ++stats.second_order_evaluations;
        if (!geometry.jets(geometry.surface_node(use.face), pc, 2, sj, workspace)) continue;
        evaluated = true;
        SurfaceDifferential differential;
        if (!surface_differential(sj, differential)) continue;
        face_size = controls.face_sizes[use.face];
        const double kappa =
            std::max(std::abs(differential.curvatures[0]), std::abs(differential.curvatures[1]));
        const double tolerance = controls.face_tolerances[use.face];
        // kappa_l: the mapped chart arc's acceleration |DS p''| over
        // |DS p'|^2. The chord point is taken at the same parameter, so the
        // arc's deviation p - chord ~ p'' (t - a)(b - t) / 2 counts whole.
        double tangent[3], acceleration[3];
        for (int k = 0; k < 3; ++k) {
          tangent[k] = sj[3 + k] * pc[2] + sj[6 + k] * pc[3];
          acceleration[k] = sj[3 + k] * pc[4] + sj[6 + k] * pc[5];
        }
        double kappa_l =
            std::hypot(acceleration[0], acceleration[1], acceleration[2]) /
            (tangent[0] * tangent[0] + tangent[1] * tangent[1] + tangent[2] * tangent[2]);
        if (!std::isfinite(kappa_l)) kappa_l = 0;
        const double share = kappa + 0.5 * kappa_l;
        if (share > 0 && 4 * theta * tolerance < share * face_size * face_size)
          face_size = std::sqrt(4 * theta * tolerance / share);
        if (kappa_l > 0 && 8 * kLensShare * theta * tolerance < kappa_l * face_size * face_size)
          face_size = std::sqrt(8 * kLensShare * theta * tolerance / kappa_l);
        resolved = std::isfinite(face_size) && face_size > 0;
        // A polar trim line (a latitude circle cutting a sphere face's pole
        // away, cad_faces.hpp): V3 certifies the band beside it in the uv
        // chart, by the chart-linear deviation, so the trim's chords take the
        // span polar_trim_span gives in that chart, the face stage then the
        // band (polar_trim_band). The budget is the layer's, 8 theta tol: the
        // p-curve is chart-straight (no lens). The span is not a corner's
        // share: the triangles at the trim's corners are the band's, built
        // by the face stage on the trim's own chords, and a seam starting at
        // it would grade the face from the chart's anisotropy (measured: kernel
        // angle refusals beside the seam, caps below 85 deg UNRESOLVED).
        if (resolved && pc[3] == 0 && pc[5] == 0 && pc[2] != 0) {
          SphereChart chart;
          double direction = 0;
          if (polar_trim_line(geometry, use.face, pc[1], workspace, chart, direction)) {
            const double speed_u = std::hypot(sj[3], sj[4], sj[5]);
            const double speed_v = std::hypot(sj[6], sj[7], sj[8]);
            const double span =
                polar_trim_span(chart, pc[1], direction, speed_u / speed_v, 8 * theta * tolerance);
            polar = std::min(polar, span * speed_u);
          }
        }
        // A seam leaving a polar trim line sets the trim zone's rings: the
        // face stage puts one at each of its vertices in the zone (seed_poles,
        // cad_faces.cpp), so its segments are the gaps D_v of the zone's
        // rows. They take the span at their own latitude v, polar_trim_span(v)
        // |S_u|, the 3D size of the isotropic row within the chart-linear
        // bound there, which leaves the rings' pieces room within the bound
        // (C D_v^2 < budget, polar_row_span). It applies where the zone is:
        // on the line's side of the equator (past it the size would shrink
        // to 0 at the far pole, whose rows V3 certifies in its pole chart)
        // where the chart is anisotropic (|S_u|^2 < |S_v|^2 / 2, the face
        // stage's test that ends the zone at the first seam vertex past it);
        // the size table's grading carries it over that vertex. Up to the
        // equator it moved the seam's vertices by the far pole too (through
        // that grading) where no ring stands (measured: a cap below 76 deg,
        // h/r 0.78, a 32 deg seam segment beside the far pole's first ring,
        // encroachment refusal, UNRESOLVED). It is not a corner's share
        // either.
        if (resolved && pc[2] == 0 && pc[4] == 0 && pc[3] != 0) {
          const auto index = static_cast<std::size_t>(&use - uses.data());
          const double speed_u = std::hypot(sj[3], sj[4], sj[5]);
          const double speed_v = std::hypot(sj[6], sj[7], sj[8]);
          for (const PolarSeam& seam : polar_seam_ends()) {
            if (seam.use != index || seam.direction * pc[1] > 0 ||
                !(2 * speed_u * speed_u < speed_v * speed_v))
              continue;
            const double span = polar_trim_span(seam.chart, pc[1], seam.direction,
                                                speed_u / speed_v, 8 * theta * tolerance);
            polar = std::min(polar, span * speed_u);
          }
        }
        if (resolved && rim_faces < 2 && uses.size() == 2 && uses[0].face != uses[1].face) {
          const double* I = differential.first_form;
          const double* II = differential.second_form;
          const double a[2] = {pc[2], pc[3]};
          // The conormal in the chart: I-orthogonal to the tangent a.
          const double b[2] = {-(I[1] * a[0] + I[2] * a[1]), I[0] * a[0] + I[1] * a[1]};
          const auto normal_curvature = [&](const double* d) {
            return (II[0] * d[0] * d[0] + 2 * II[1] * d[0] * d[1] + II[2] * d[1] * d[1]) /
                   (I[0] * d[0] * d[0] + 2 * I[1] * d[0] * d[1] + I[2] * d[1] * d[1]);
          };
          const double sense = geometry.model().surface_orientations[use.face];
          for (int k = 0; k < 3; ++k)
            rim_normals[rim_faces][k] = sense * differential.normal[k];
          rim_across[rim_faces] = std::abs(normal_curvature(b));
          rim_along[rim_faces] = std::abs(normal_curvature(a));
          ++rim_faces;
        }
        // Within the pole ring zone of the face (pole_ring_width, the face
        // stage's owner of it) the face stage seeds fixed rings and the
        // kernel inserts no point, so no kernel triangle needs the local
        // curvature size (at a cone apex |k|max ~ 1/r would drive it to
        // zero): the curve takes the rings' size there, the request or
        // sqrt(4 theta tol / |k|max) at the face's chart middle
        // (pole_zone_curvature). The request alone left a step of 1/sqrt(theta)
        // at the zone's edge that the size table cannot resolve (measured:
        // radius-1.7 sphere, theta 0.5, h 0.02) and a seam segment longer
        // than the ring spacing beside the first ring.
        if (resolved && pole_distance(use.face, jet) < pole_ring_width(face_size)) {
          double ring = controls.face_sizes[use.face], zone_kappa = 0;
          if (!pole_zone_curvature(geometry, use.face, workspace, zone_kappa)) {
            failure_status = PHX_MC_INVALID_INPUT;
            failed = true;
            return {s, 0, 0};
          }
          if (zone_kappa > 0 && 4 * theta * tolerance < zone_kappa * ring * ring)
            ring = std::sqrt(4 * theta * tolerance / zone_kappa);
          face_size = std::max(face_size, ring);
        }
        // A proximity control scoping the face bounds it at the curve point
        // too (cad_proximity.hpp); a zero bound (a gap reaching zero without
        // a minimum_size) is refused.
        if (resolved && controls.proximity) {
          face_size = std::min(face_size, controls.proximity->size(use.face, jet));
          if (!(face_size > 0)) {
            failure_status = PHX_MC_INVALID_INPUT;
            failed = true;
            return {s, 0, 0};
          }
        }
      }
      if (!resolved) {
        if (!evaluated) failure_status = PHX_MC_INVALID_INPUT;
        failed = true;
        return {s, 0, 0};
      }
      h = std::min(h, face_size);
    }
    // Rim size (solid route). The tets on a curve edge AB lie in the meshed
    // wedge between its two boundary triangles ABC, ABD, and each such tet's
    // dihedral at AB is at most that wedge. A triangle plane leaves its
    // face's tangent plane at the curve by its chords' tilt: the chord to
    // the apex at distance s across the curve tilts by kappa_n s / 2 (a
    // normal section of curvature kappa_n), and the curve chord AB of
    // length L sits kappa_t L^2 / 8 off the face, which tilts a plane
    // reaching the apex by kappa_t L^2 / (8 s). With the first row of
    // triangles at s <= L (the face size grades from the curve spacing L),
    // a face's tilt is at most L (kappa_n / 2 + kappa_t / 8) for s near L.
    // The true wedge w (from the outward normals: cos w = -n1.n2; a reflex
    // edge reads as 2 pi - w and only refines) exceeds the target w* by the
    // margin w - w*; each face spends at most a quarter of it, so the meshed
    // wedge keeps w* + (w - w*) / 2 and the half left over is the room the
    // volume stage has to place a wedge tet that meets the target:
    // L <= (w - w*) / (2 (kappa_n + kappa_t / 4)). A wedge at or below w*
    // cannot be helped (the volume stage reports its cells as forced).
    if (controls.rim_dihedral_degrees > 0 && rim_faces == 2) {
      const double cosine =
          -(rim_normals[0][0] * rim_normals[1][0] + rim_normals[0][1] * rim_normals[1][1] +
            rim_normals[0][2] * rim_normals[1][2]);
      const double margin = std::acos(std::clamp(cosine, -1.0, 1.0)) -
                            controls.rim_dihedral_degrees * (std::numbers::pi / 180.0);
      for (int f = 0; f < 2 && margin > 0; ++f) {
        const double tilt = rim_across[f] + 0.25 * rim_along[f];
        if (std::isfinite(tilt) && tilt > 0) h = std::min(h, margin / (2 * tilt));
      }
    }
    if (!(h > 0) || !std::isfinite(h) || !(speed > 0) || !std::isfinite(speed)) failed = true;
    return {s, speed, std::min(h, polar), h};
  }
};

double density(const Sample& x) { return x.speed / x.h; }
double simpson(const Sample& a, const Sample& b, const Sample& c) {
  return (c.s - a.s) * (density(a) + 4 * density(b) + density(c)) / 6;
}

void subdivide(Context& c, const Sample& a, const Sample& b, const Sample& d, double whole,
               int depth, std::vector<Sample>& table) {
  const double left = (a.s + b.s) * 0.5, right = (b.s + d.s) * 0.5;
  if (!(left > a.s && right < d.s)) {
    c.failed = true;
    return;
  }
  const Sample l = c.sample(left), r = c.sample(right);
  if (c.failed) return;
  const double x = simpson(a, l, b), y = simpson(b, r, d);
  // Quadrature convergence alone does not control interpolation of its inverse:
  // even a linear density integrates exactly but changes within a table cell.
  const double f[5] = {density(a), density(l), density(b), density(r), density(d)};
  bool inverse_resolved = true;
  for (int i = 1; i < 5; ++i)
    if (std::abs(f[i] - f[i - 1]) > 0.1 * std::max(f[i], f[i - 1]) &&
        (d.s - a.s) * std::abs(f[i] - f[i - 1]) > 1e-8)
      inverse_resolved = false;
  if (inverse_resolved && std::abs(x + y - whole) <= 1e-8 + 0.001 * std::abs(x + y)) {
    table.push_back(l);
    table.push_back(b);
    table.push_back(r);
    table.push_back(d);
  } else if (depth == kDepth || table.size() >= kMaxPoints) {
    c.failed = true;
  } else {
    ++c.stats.simpson_subdivisions;
    subdivide(c, a, l, b, x, depth + 1, table);
    if (!c.failed) subdivide(c, b, r, d, y, depth + 1, table);
  }
}

bool discretize(Context& c, std::vector<double>& points) {
  const auto& m = c.geometry.model();
  std::vector<double> fixed{0, 1};
  int degree = 2;
  const double* cr = m.curve_ranges + 2 * c.curve;
  c.geometry.curve_breakpoints(c.geometry.curve_node(c.curve), cr[0], cr[1], fixed, degree);
  for (const Use& u : c.uses) {
    const double* r = m.use_ranges + 2 * u.row;
    c.geometry.curve_breakpoints(c.geometry.pcurve_node(u.row), r[0], r[1], fixed, degree);
  }
  // A seam (a p-curve constant in u) leaving a polar trim line (cad_faces.hpp)
  // takes a vertex at the trim's design band, D_v = aspect * the trim's span
  // (polar_trim_span): the face stage puts its band ring there, so the ring
  // chain closes on the seam and the row at the seam end lies within the
  // band (an open chain left that row reaching the seam's next vertex,
  // outside the band's bound: measured up to 2.3 theta tol of it). The band
  // height equals the trim's chord in 3D, so the segment is no shorter than
  // the trim's.
  for (const PolarSeam& seam : c.polar_seam_ends()) {
    const Use& u = c.uses[seam.use];
    const double at[2] = {seam.u, seam.line};
    double jet[9];
    if (!c.geometry.jets(c.geometry.surface_node(u.face), at, 1, jet, c.workspace)) continue;
    const double aspect = std::hypot(jet[3], jet[4], jet[5]) / std::hypot(jet[6], jet[7], jet[8]);
    const double span =
        polar_trim_span(seam.chart, seam.line, seam.direction, aspect,
                        8 * c.controls.tolerance_fraction * c.controls.face_tolerances[u.face]);
    if (!std::isfinite(span)) continue;
    const double target = seam.line + seam.direction * aspect * span;
    const double s = (target - seam.v[0]) / (seam.v[1] - seam.v[0]);
    if (s > 0 && s < 1) fixed.push_back(s);
  }
  std::sort(fixed.begin(), fixed.end());
  fixed.erase(std::unique(fixed.begin(), fixed.end()), fixed.end());
  std::vector<Sample> table;
  std::vector<std::size_t> begins, borders;
  for (std::size_t j = 1; j < fixed.size(); ++j) {
    // A degree-d polynomial's second derivative has degree d-2 and cannot
    // vanish at d-1 distinct samples unless it is identically zero. Rational
    // derivatives are not polynomials, so that argument does not carry over.
    const int panels = std::max(1, (degree - 1 + 3) / 4);
    for (int p = 0; p < panels; ++p) {
      const double a = fixed[j - 1] + (fixed[j] - fixed[j - 1]) * p / panels;
      const double b = fixed[j - 1] + (fixed[j] - fixed[j - 1]) * (p + 1) / panels;
      const double shift = std::min((b - a) * 0.25, 8 * std::numeric_limits<double>::epsilon());
      const double left = (p == 0 && j > 1) ? a + shift : a;
      const double right = (p + 1 == panels && j + 1 < fixed.size()) ? b - shift : b;
      if (!(left < b && right > a)) return false;
      Sample x = c.sample(left), y = c.sample((a + b) * 0.5), z = c.sample(right);
      x.s = a;
      z.s = b;
      if (c.failed) return false;
      if (p == 0) {
        begins.push_back(table.size());
        table.push_back(x);
      }
      subdivide(c, x, y, z, simpson(x, y, z), 0, table);
      if (c.failed) return false;
    }
    borders.push_back(table.size() - 1);
  }
  if (c.corner_sizes) {
    const auto& corners = *c.corner_sizes;
    table.front().h =
        std::min(table.front().h, corners[static_cast<std::size_t>(m.curve_corners[2 * c.curve])]);
    table.back().h = std::min(table.back().h,
                              corners[static_cast<std::size_t>(m.curve_corners[2 * c.curve + 1])]);
  }
  // Equal-integral steps in a linearly graded field can differ by exp(slope);
  // use log(g), which is also no larger than the requested Lipschitz g-1.
  const double slope = std::log(c.controls.grading);
  for (std::size_t i = 1; i < table.size(); ++i) {
    const double ds = (table[i].s - table[i - 1].s) * (table[i].speed + table[i - 1].speed) * 0.5;
    table[i].h = std::min(table[i].h, table[i - 1].h + slope * ds);
  }
  for (std::size_t i = table.size() - 1; i > 0; --i) {
    const double ds = (table[i].s - table[i - 1].s) * (table[i].speed + table[i - 1].speed) * 0.5;
    table[i - 1].h = std::min(table[i - 1].h, table[i].h + slope * ds);
  }
  struct Span {
    std::vector<double> cumulative;
    int count = 1;
  };
  std::vector<Span> spans(borders.size());
  double total = 0;
  for (std::size_t span = 0; span < borders.size(); ++span) {
    const std::size_t start = begins[span], end = borders[span];
    auto& cumulative = spans[span].cumulative;
    cumulative.resize(end - start + 1, 0);
    for (std::size_t i = start + 2; i <= end; i += 2) {
      const double left = (density(table[i - 2]) + density(table[i - 1])) * 0.5;
      const double right = (density(table[i - 1]) + density(table[i])) * 0.5;
      const double area = simpson(table[i - 2], table[i - 1], table[i]);
      cumulative[i - start - 1] = cumulative[i - start - 2] + area * left / (left + right);
      cumulative[i - start] = cumulative[i - start - 2] + area;
    }
    if (!(cumulative.back() > 0) || !std::isfinite(cumulative.back())) return false;
    if (cumulative.back() > kMaxPoints) return false;
    spans[span].count = std::max(1, static_cast<int>(std::ceil(cumulative.back())));
    total += spans[span].count;
  }
  if (total > kMaxPoints) return false;
  if (m.curve_corners[2 * c.curve] == m.curve_corners[2 * c.curve + 1] && total < 3) {
    spans.back().count += 3 - static_cast<int>(total);
    total = 3;
  }
  const int count = static_cast<int>(total);
  points.clear();
  points.reserve(static_cast<std::size_t>(count) + 1);
  points.push_back(0);
  for (std::size_t span = 0; span < spans.size(); ++span) {
    const std::size_t start = begins[span], end = borders[span];
    const int n = spans[span].count;
    std::vector<double> parameters(end - start + 1), placed(n + 1);
    for (std::size_t i = start; i <= end; ++i)
      parameters[i - start] = table[i].s;
    if (inverse_curve_table(parameters.data(), spans[span].cumulative.data(),
                            static_cast<int64_t>(parameters.size()), n, placed.data()) != PHX_MC_OK)
      return false;
    // Verify each placed interval against the same piecewise-linear integral
    // table used by inversion; bisection handles rounding at the unit bound.
    const auto& cumulative = spans[span].cumulative;
    auto integral_at = [&](double s) {
      auto it = std::lower_bound(parameters.begin(), parameters.end(), s);
      if (it == parameters.begin()) return cumulative.front();
      if (it == parameters.end()) return cumulative.back();
      const std::size_t i = static_cast<std::size_t>(it - parameters.begin());
      const double fraction = (s - parameters[i - 1]) / (parameters[i] - parameters[i - 1]);
      return cumulative[i - 1] + fraction * (cumulative[i] - cumulative[i - 1]);
    };
    for (int k = 1; k <= n; ++k) {
      double left = points.back(), value = integral_at(left);
      const double right = placed[k], end_value = integral_at(right);
      while (end_value - value > 1) {
        double mid = left + (right - left) * 0.5;
        double mid_value = integral_at(mid);
        while (mid_value - value > 1) {
          mid = left + (mid - left) * 0.5;
          if (!(mid > left)) return false;
          mid_value = integral_at(mid);
        }
        if (!(mid > left && mid < right) || points.size() >= kMaxPoints) return false;
        points.push_back(mid);
        left = mid;
        value = mid_value;
      }
      points.push_back(right);
    }
  }
  return true;
}
struct ChartSegment {
  int32_t curve, face, use, first_corner, last_corner;
  std::size_t index;
  double a[2], b[2];
};

bool chart_point(const CadGeometry& g, EvaluationWorkspace& workspace, int32_t use, double s,
                 double* uv) {
  const double* range = g.model().use_ranges + 2 * use;
  const double t = s == 0 ? range[0] : s == 1 ? range[1] : range[0] + s * (range[1] - range[0]);
  return g.jets(g.pcurve_node(use), &t, 0, uv, workspace);
}

bool feature_sizes(const CadGeometry& g, const CurveControls& controls,
                   const std::vector<std::vector<double>>& points,
                   const std::vector<std::vector<Use>>& uses, CurveStatistics& stats,
                   std::vector<double>& limits) {
  const auto& m = g.model();
  EvaluationWorkspace workspace;
  std::vector<ChartSegment> segments;
  std::vector<std::vector<double>> arc(static_cast<std::size_t>(m.use_count));
  std::vector<std::vector<double>> charts(static_cast<std::size_t>(m.use_count));
  std::vector<std::vector<double>> metrics(static_cast<std::size_t>(m.use_count));
  for (int32_t e = 0; e < m.curve_count; ++e)
    for (const Use& use : uses[e]) {
      double a[2], b[2], previous[3], next[3], jet[9];
      auto& metric = metrics[use.row];
      metric.reserve(3 * points[e].size());
      auto evaluate_surface = [&](const double* uv, double* position) {
        ++stats.first_order_evaluations;
        if (!g.jets(g.surface_node(use.face), uv, 1, jet, workspace)) return false;
        for (int k = 0; k < 3; ++k)
          position[k] = jet[k];
        const double* u = jet + 3;
        const double* v = jet + 6;
        metric.insert(metric.end(), {u[0] * u[0] + u[1] * u[1] + u[2] * u[2],
                                     u[0] * v[0] + u[1] * v[1] + u[2] * v[2],
                                     v[0] * v[0] + v[1] * v[1] + v[2] * v[2]});
        return true;
      };
      if (!chart_point(g, workspace, use.row, points[e][0], a) || !evaluate_surface(a, previous))
        return false;
      auto& distance = arc[use.row];
      distance.reserve(points[e].size());
      distance.push_back(0);
      auto& chart = charts[use.row];
      chart.reserve(2 * points[e].size());
      chart.insert(chart.end(), {a[0], a[1]});
      stats.value_evaluations += static_cast<int64_t>(points[e].size());
      for (std::size_t i = 1; i < points[e].size(); ++i) {
        if (!chart_point(g, workspace, use.row, points[e][i], b) || !evaluate_surface(b, next))
          return false;
        chart.insert(chart.end(), {b[0], b[1]});
        distance.push_back(distance.back() + std::hypot(next[0] - previous[0],
                                                        next[1] - previous[1],
                                                        next[2] - previous[2]));
        for (int k = 0; k < 3; ++k)
          previous[k] = next[k];
        segments.push_back({e,
                            use.face,
                            use.row,
                            m.curve_corners[2 * e],
                            m.curve_corners[2 * e + 1],
                            i - 1,
                            {a[0], a[1]},
                            {b[0], b[1]}});
        a[0] = b[0];
        a[1] = b[1];
      }
    }
  struct Grid {
    double lower[2], width[2];
    int side;
    std::vector<std::vector<std::size_t>> cells;
    int cell(double x, int axis) const {
      const double t = (x - lower[axis]) / width[axis];
      if (t <= 0) return 0;
      if (t >= side) return side - 1;
      return static_cast<int>(t);
    }
  };
  std::vector<Grid> grids(static_cast<std::size_t>(m.surface_count));
  for (int32_t face = 0; face < m.surface_count; ++face) {
    Grid& grid = grids[face];
    grid.lower[0] = grid.lower[1] = std::numeric_limits<double>::infinity();
    double upper[2] = {-grid.lower[0], -grid.lower[1]};
    std::size_t count = 0;
    for (const ChartSegment& s : segments)
      if (s.face == face) {
        ++count;
        for (int k = 0; k < 2; ++k) {
          grid.lower[k] = std::min(grid.lower[k], std::min(s.a[k], s.b[k]));
          upper[k] = std::max(upper[k], std::max(s.a[k], s.b[k]));
        }
      }
    if (!count) continue;
    grid.side = std::max(1, std::min(512, static_cast<int>(std::sqrt(static_cast<double>(count)))));
    for (int k = 0; k < 2; ++k) {
      grid.width[k] = (upper[k] - grid.lower[k]) / grid.side;
      if (!(grid.width[k] > 0) || !std::isfinite(grid.width[k])) grid.width[k] = 1;
    }
    grid.cells.resize(static_cast<std::size_t>(grid.side) * grid.side);
    for (std::size_t n = 0; n < segments.size(); ++n) {
      const ChartSegment& s = segments[n];
      if (s.face != face) continue;
      const int x0 = grid.cell(std::min(s.a[0], s.b[0]), 0),
                x1 = grid.cell(std::max(s.a[0], s.b[0]), 0);
      const int y0 = grid.cell(std::min(s.a[1], s.b[1]), 1),
                y1 = grid.cell(std::max(s.a[1], s.b[1]), 1);
      for (int x = x0; x <= x1; ++x)
        for (int y = y0; y <= y1; ++y)
          grid.cells[static_cast<std::size_t>(x) * grid.side + y].push_back(n);
    }
  }
  for (int32_t e = 0; e < m.curve_count; ++e)
    for (const Use& use : uses[e]) {
      const Grid& grid = grids[use.face];
      for (std::size_t i = 0; i < points[e].size(); ++i) {
        const double* uv = charts[use.row].data() + 2 * i;
        const double* metric = metrics[use.row].data() + 3 * i;
        const double E = metric[0], F = metric[1], G = metric[2];
        const double det = E * G - F * F;
        if (!std::isfinite(det) || !std::isfinite(E) || !std::isfinite(G)) return false;
        const double rx = det > 0 ? controls.face_sizes[use.face] * std::sqrt(G / det)
                                  : std::numeric_limits<double>::infinity();
        const double ry = det > 0 ? controls.face_sizes[use.face] * std::sqrt(E / det)
                                  : std::numeric_limits<double>::infinity();
        const int x0 = std::isfinite(rx) ? grid.cell(uv[0] - rx, 0) : 0;
        const int x1 = std::isfinite(rx) ? grid.cell(uv[0] + rx, 0) : grid.side - 1;
        const int y0 = std::isfinite(ry) ? grid.cell(uv[1] - ry, 1) : 0;
        const int y1 = std::isfinite(ry) ? grid.cell(uv[1] + ry, 1) : grid.side - 1;
        for (int gx = x0; gx <= x1; ++gx)
          for (int gy = y0; gy <= y1; ++gy)
            for (std::size_t row : grid.cells[static_cast<std::size_t>(gx) * grid.side + gy]) {
              const ChartSegment& segment = segments[row];
              if (segment.curve == e) {
                const auto& length = arc[use.row];
                double separation =
                    i <= segment.index
                        ? length[segment.index] - length[i]
                        : (i > segment.index + 1 ? length[i] - length[segment.index + 1] : 0);
                if (m.curve_corners[2 * e] == m.curve_corners[2 * e + 1])
                  separation = std::min(separation, length.back() - separation);
                if (separation <= 2 * controls.face_sizes[use.face]) continue;
                if (segment.index + 2 >= i && segment.index <= i + 1) continue;
                if (m.curve_corners[2 * e] == m.curve_corners[2 * e + 1] &&
                    ((i <= 1 && segment.index + 2 >= points[e].size() - 1) ||
                     (i + 2 >= points[e].size() && segment.index <= 1)))
                  continue;
              }
              // Incident edges are locally adjacent through their shared corner,
              // not a small feature merely because the first samples meet there.
              if (segment.curve != e) {
                const auto& current_arc = arc[use.row];
                const auto& other_arc = arc[segment.use];
                bool adjacent = false;
                for (int endpoint = 0; endpoint < 2; ++endpoint) {
                  const int32_t corner_id = m.curve_corners[2 * e + endpoint];
                  for (int other = 0; other < 2; ++other) {
                    if (corner_id != m.curve_corners[2 * segment.curve + other]) continue;
                    const double a =
                        endpoint ? current_arc.back() - current_arc[i] : current_arc[i];
                    const double b = other ? other_arc.back() - other_arc[segment.index + 1]
                                           : other_arc[segment.index];
                    if (a + b <= 2 * controls.face_sizes[use.face]) adjacent = true;
                  }
                }
                if (adjacent) continue;
              }
              const int corner =
                  i == 0 ? m.curve_corners[2 * e]
                         : (i + 1 == points[e].size() ? m.curve_corners[2 * e + 1] : -1);
              if (corner >= 0 && (corner == segment.first_corner || corner == segment.last_corner))
                continue;
              const double dx = segment.b[0] - segment.a[0], dy = segment.b[1] - segment.a[1];
              const double px = uv[0] - segment.a[0], py = uv[1] - segment.a[1];
              const double den = E * dx * dx + 2 * F * dx * dy + G * dy * dy;
              const double t =
                  den > 0 ? std::clamp((E * px * dx + F * (px * dy + py * dx) + G * py * dy) / den,
                                       0.0, 1.0)
                          : 0.0;
              const double x = px - t * dx, y = py - t * dy;
              const double distance =
                  std::sqrt(std::max(0.0, E * x * x + 2 * F * x * y + G * y * y));
              if (distance < controls.face_sizes[use.face]) {
                const double h = std::max(distance, controls.minimum_size);
                limits[e] = std::min(limits[e], h);
                limits[segment.curve] = std::min(limits[segment.curve], h);
              }
            }
      }
    }
  return true;
}
int32_t screen_sag(Context& c, double a, double b, const double* x, const double* y) {
  if (!c.controls.sag_check) return PHX_MC_OK;
  constexpr double q = 0.28867513459481288225;
  const double s1 = a + (b - a) * (0.5 - q), s2 = a + (b - a) * (0.5 + q);
  double p[3]{}, r[3]{};
  if (!c.value(s1, p) || !c.value(s2, r)) return PHX_MC_INVALID_INPUT;
  double tol = c.controls.curve_tolerances[c.curve];
  for (const Use& u : c.uses)
    tol = std::min(tol, c.controls.face_tolerances[u.face]);
  tol *= c.controls.tolerance_fraction;
  auto deviation = [&](const double* z) {
    const double dx = y[0] - x[0], dy = y[1] - x[1], dz = y[2] - x[2];
    const double px = z[0] - x[0], py = z[1] - x[1], pz = z[2] - x[2];
    const double length2 = dx * dx + dy * dy + dz * dz;
    const double t =
        length2 > 0 ? std::clamp((px * dx + py * dy + pz * dz) / length2, 0.0, 1.0) : 0.0;
    return std::hypot(px - t * dx, py - t * dy, pz - t * dz);
  };
  if (!(deviation(p) <= tol && deviation(r) <= tol)) return PHX_MC_UNRESOLVED;
  // Each use's lens at the segment's middle: the face's chart arc vs its
  // chart chord at the same parameter, mapped, within the lens share
  // kLensShare of the face's theta tol (both are quadratic in the segment
  // and largest about its middle).
  const double mid = (a + b) * 0.5;
  for (const Use& u : c.uses) {
    double ends[3][2], xyz[2][3];
    const double at[3] = {a, b, mid};
    for (int k = 0; k < 3; ++k) {
      const double t = c.use_parameter(u.row, at[k]);
      ++c.stats.value_evaluations;
      if (!c.geometry.jets(c.geometry.pcurve_node(u.row), &t, 0, ends[k], c.workspace))
        return PHX_MC_INVALID_INPUT;
    }
    const double chord[2] = {(ends[0][0] + ends[1][0]) * 0.5, (ends[0][1] + ends[1][1]) * 0.5};
    c.stats.value_evaluations += 2;
    if (!c.geometry.jets(c.geometry.surface_node(u.face), ends[2], 0, xyz[0], c.workspace) ||
        !c.geometry.jets(c.geometry.surface_node(u.face), chord, 0, xyz[1], c.workspace))
      return PHX_MC_INVALID_INPUT;
    if (std::hypot(xyz[0][0] - xyz[1][0], xyz[0][1] - xyz[1][1], xyz[0][2] - xyz[1][2]) >
        kLensShare * c.controls.tolerance_fraction * c.controls.face_tolerances[u.face])
      return PHX_MC_UNRESOLVED;
  }
  return PHX_MC_OK;
}

bool sag(Context& c, double a, double b, const double* x, const double* y, int depth,
         std::vector<double>& out) {
  const int32_t status = screen_sag(c, a, b, x, y);
  if (status == PHX_MC_OK) {
    out.push_back(b);
    return true;
  }
  if (status != PHX_MC_UNRESOLVED) return false;
  const double mid = (a + b) * 0.5;
  if (depth == kSagDepth || !(mid > a && mid < b) || out.size() >= kMaxPoints) {
    c.stats.unresolved.push_back({c.curve, a, b});
    out.push_back(b);
    return true;
  }
  ++c.stats.sag_splits;
  ++c.stats.sag_splits_per_curve[c.curve];
  double z[3];
  if (!c.value(mid, z)) return false;
  return sag(c, a, mid, x, z, depth + 1, out) && sag(c, mid, b, z, y, depth + 1, out);
}

}  // namespace

int32_t inverse_curve_table(const double* parameters, const double* integrals, int64_t table_count,
                            int64_t segments, double* output) {
  if (!parameters || !integrals || !output || table_count < 2 || segments < 1)
    return PHX_MC_INVALID_ARGUMENT;
  for (int64_t i = 0; i < table_count; ++i)
    if (!std::isfinite(parameters[i]) || !std::isfinite(integrals[i]) ||
        (i && (!(parameters[i] > parameters[i - 1]) || !(integrals[i] > integrals[i - 1]))))
      return PHX_MC_INVALID_INPUT;
  const double total = integrals[table_count - 1] - integrals[0];
  if (!std::isfinite(total)) return PHX_MC_UNRESOLVED;
  output[0] = parameters[0];
  int64_t i = 1;
  for (int64_t k = 1; k < segments; ++k) {
    const double target = integrals[0] + total * (static_cast<double>(k) / segments);
    while (i + 1 < table_count && integrals[i] < target)
      ++i;
    const double s =
        parameters[i - 1] + (parameters[i] - parameters[i - 1]) *
                                ((target - integrals[i - 1]) / (integrals[i] - integrals[i - 1]));
    if (!(s > output[k - 1] && s < parameters[table_count - 1])) return PHX_MC_UNRESOLVED;
    output[k] = s;
  }
  output[segments] = parameters[table_count - 1];
  return PHX_MC_OK;
}

int32_t repair_curve_sag(const CadGeometry& geometry, const CurveControls& controls, int32_t curve,
                         const std::vector<double>& input, std::vector<double>& output,
                         CurveStatistics& stats) {
  const auto& m = geometry.model();
  if (curve < 0 || curve >= m.curve_count || input.size() < 2 || !controls.curve_tolerances ||
      (m.surface_count && !controls.face_tolerances) || !(controls.tolerance_fraction > 0) ||
      !std::isfinite(controls.tolerance_fraction))
    return PHX_MC_INVALID_ARGUMENT;
  for (std::size_t i = 0; i < input.size(); ++i)
    if (!std::isfinite(input[i]) || input[i] < 0 || input[i] > 1 ||
        (i && !(input[i] > input[i - 1])))
      return PHX_MC_INVALID_INPUT;
  std::vector<Use> uses;
  for (int64_t l = 0; l < m.loop_count; ++l)
    for (int64_t u = m.loop_use_offsets[l]; u < m.loop_use_offsets[l + 1]; ++u)
      if (m.use_kinds[u] == 0 && m.use_entities[u] == curve)
        uses.push_back({static_cast<int32_t>(u), m.loop_surfaces[l]});
  if (stats.sag_splits_per_curve.size() < static_cast<std::size_t>(m.curve_count))
    stats.sag_splits_per_curve.resize(static_cast<std::size_t>(m.curve_count), 0);
  Context c{geometry, controls, stats, curve, uses};
  std::vector<double> repaired{input[0]};
  double x[3], y[3];
  if (!c.value(input[0], x)) return PHX_MC_INVALID_INPUT;
  const std::size_t before = stats.unresolved.size();
  for (std::size_t i = 1; i < input.size(); ++i) {
    if (!c.value(input[i], y) || !sag(c, input[i - 1], input[i], x, y, 0, repaired))
      return PHX_MC_INVALID_INPUT;
    for (int k = 0; k < 3; ++k)
      x[k] = y[k];
  }
  output = std::move(repaired);
  return stats.unresolved.size() == before ? PHX_MC_OK : PHX_MC_UNRESOLVED;
}

int32_t discretize_curves(const CadGeometry& geometry, const CurveControls& controls,
                          CurveDiscretization& result) {
  result = CurveDiscretization{};
  const auto& m = geometry.model();
  if ((m.surface_count && (!controls.face_sizes || !controls.face_tolerances)) ||
      (m.curve_count && !controls.curve_tolerances) ||
      !std::isfinite(controls.tolerance_fraction) || !(controls.tolerance_fraction > 0) ||
      controls.tolerance_fraction > 1 || !std::isfinite(controls.grading) || controls.grading < 1 ||
      !std::isfinite(controls.minimum_size) || !(controls.minimum_size > 0))
    return PHX_MC_INVALID_ARGUMENT;
  for (int64_t f = 0; f < m.surface_count; ++f)
    if (!(controls.face_sizes[f] > 0) || !std::isfinite(controls.face_sizes[f]) ||
        !(controls.face_tolerances[f] > 0) || std::isnan(controls.face_tolerances[f]))
      return PHX_MC_INVALID_ARGUMENT;
  for (int64_t e = 0; e < m.curve_count; ++e)
    if (!(controls.curve_tolerances[e] > 0) || std::isnan(controls.curve_tolerances[e]) ||
        m.curve_ranges[2 * e] == m.curve_ranges[2 * e + 1])
      return PHX_MC_INVALID_ARGUMENT;
  std::vector<std::vector<Use>> uses(static_cast<std::size_t>(m.curve_count));
  for (int64_t l = 0; l < m.loop_count; ++l)
    for (int64_t u = m.loop_use_offsets[l]; u < m.loop_use_offsets[l + 1]; ++u)
      if (m.use_kinds[u] == 0)
        uses[m.use_entities[u]].push_back({static_cast<int32_t>(u), m.loop_surfaces[l]});
  CurveDiscretization output;
  output.offsets.push_back(0);
  output.statistics.sag_splits_per_curve.resize(static_cast<std::size_t>(m.curve_count), 0);
  auto preserve_unresolved = [&](int32_t status) -> int32_t {
    if (status == PHX_MC_UNRESOLVED) {
      output.statistics.sag_splits_per_curve.clear();
      result.statistics = std::move(output.statistics);
    }
    return status;
  };
  std::vector<std::vector<double>> all_points(static_cast<std::size_t>(m.curve_count));
  // A corner's first segments share one size: the smallest end size of the
  // curves meeting there, graded into each curve. Unequal first segments
  // leave a corner triangle on two fixed chords that no kernel point can
  // improve (measured: 0.99 h and 0.73 h chords at an 89 deg corner of the
  // quadric, a 36.3 deg triangle at h = 0.02286).
  std::vector<double> corner_sizes(static_cast<std::size_t>(m.corner_count),
                                   std::numeric_limits<double>::infinity());
  for (int32_t e = 0; e < m.curve_count; ++e) {
    Context c{geometry, controls, output.statistics, e, uses[e]};
    for (int k = 0; k < 2; ++k) {
      const Sample end = c.sample(k);
      if (c.failed) return preserve_unresolved(c.failure_status);
      double& size = corner_sizes[static_cast<std::size_t>(m.curve_corners[2 * e + k])];
      size = std::min(size, end.corner);
    }
  }
  for (int32_t e = 0; e < m.curve_count; ++e) {
    Context c{geometry, controls, output.statistics, e, uses[e]};
    c.corner_sizes = &corner_sizes;
    if (!discretize(c, all_points[e])) return preserve_unresolved(c.failure_status);
  }
  std::vector<double> limits(static_cast<std::size_t>(m.curve_count),
                             std::numeric_limits<double>::infinity());
  if (!feature_sizes(geometry, controls, all_points, uses, output.statistics, limits))
    return PHX_MC_INVALID_INPUT;
  for (int32_t e = 0; e < m.curve_count; ++e) {
    Context c{geometry, controls, output.statistics, e, uses[e]};
    c.corner_sizes = &corner_sizes;
    auto& points = all_points[e];
    if (std::isfinite(limits[e])) {
      c.feature_size = limits[e];
      ++output.statistics.small_feature_resamples;
      if (!discretize(c, points)) return preserve_unresolved(c.failure_status);
    }
    std::vector<double> repaired;
    const int32_t status =
        repair_curve_sag(geometry, controls, e, points, repaired, output.statistics);
    if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
    output.parameters.insert(output.parameters.end(), repaired.begin(), repaired.end());
    output.offsets.push_back(static_cast<int64_t>(output.parameters.size()));
  }
  const int32_t status = output.statistics.unresolved.empty() ? PHX_MC_OK : PHX_MC_UNRESOLVED;
  result = std::move(output);
  return status;
}

namespace {

int32_t validate_refinement_input(const phx_mc_cad_model& m, const CurveControls& controls,
                                  const CurveDiscretization& initial, int64_t& max_parameters) {
  constexpr int64_t index_limit = std::numeric_limits<int32_t>::max();
  if (m.curve_count > index_limit || m.surface_count > index_limit ||
      m.corner_count > index_limit || m.loop_count > index_limit || m.use_count > index_limit)
    return PHX_MC_INDEX_RANGE_ERROR;
  if ((m.curve_count && !controls.curve_tolerances) ||
      (m.surface_count && !controls.face_tolerances) ||
      !std::isfinite(controls.tolerance_fraction) || !(controls.tolerance_fraction > 0) ||
      controls.tolerance_fraction > 1 || !std::isfinite(controls.minimum_size) ||
      !(controls.minimum_size > 0))
    return PHX_MC_INVALID_ARGUMENT;
  for (int64_t f = 0; f < m.surface_count; ++f)
    if (!(controls.face_tolerances[f] > 0)) return PHX_MC_INVALID_ARGUMENT;

  if (initial.offsets.size() != static_cast<std::size_t>(m.curve_count) + 1 ||
      initial.offsets.front() != 0 || initial.offsets.back() < 0 ||
      static_cast<uint64_t>(initial.offsets.back()) != initial.parameters.size())
    return PHX_MC_INVALID_INPUT;
  // The global surface starts with the corners and the interior samples of
  // every curve; the two endpoint parameters of each curve use corner IDs.
  max_parameters = index_limit - m.corner_count + 2 * m.curve_count;
  if (initial.offsets.back() > max_parameters) return PHX_MC_INDEX_RANGE_ERROR;
  for (int64_t e = 0; e < m.curve_count; ++e) {
    const int64_t begin = initial.offsets[e], end = initial.offsets[e + 1];
    if (end < begin || end > initial.offsets.back() || end - begin < 2) return PHX_MC_INVALID_INPUT;
    if (end - begin > static_cast<int64_t>(kMaxPoints)) return PHX_MC_UNRESOLVED;
    if (!(controls.curve_tolerances[e] > 0) || m.curve_ranges[2 * e] == m.curve_ranges[2 * e + 1])
      return PHX_MC_INVALID_ARGUMENT;
  }
  return validate_cad_curve_discretization(m, initial.view());
}

struct RequestedCurve {
  int32_t curve;
  std::span<const CurveInterval> intervals;
  std::vector<Use> uses;
};

int32_t prepare_refinement_requests(const phx_mc_cad_model& m, const CurveDiscretization& initial,
                                    std::span<const CurveInterval> intervals,
                                    std::vector<RequestedCurve>& requested) {
  for (std::size_t first = 0; first < intervals.size();) {
    const int32_t curve = intervals[first].curve;
    if (curve < 0 || curve >= m.curve_count ||
        (!requested.empty() && curve <= requested.back().curve))
      return PHX_MC_INVALID_INPUT;
    const int64_t count = initial.offsets[curve + 1] - initial.offsets[curve];
    int32_t previous = -1;
    std::size_t last = first;
    do {
      const int32_t segment = intervals[last].segment;
      if (segment <= previous || segment >= count - 1) return PHX_MC_INVALID_INPUT;
      previous = segment;
      ++last;
    } while (last < intervals.size() && intervals[last].curve == curve);
    requested.push_back({curve, intervals.subspan(first, last - first), {}});
    first = last;
  }
  for (int64_t l = 0; l < m.loop_count; ++l) {
    for (int64_t u = m.loop_use_offsets[l]; u < m.loop_use_offsets[l + 1]; ++u) {
      if (m.use_kinds[u] != 0) continue;
      const int32_t curve = m.use_entities[u];
      const auto it =
          std::lower_bound(requested.begin(), requested.end(), curve,
                           [](const RequestedCurve& r, int32_t id) { return r.curve < id; });
      if (it != requested.end() && it->curve == curve)
        it->uses.push_back({static_cast<int32_t>(u), m.loop_surfaces[l]});
    }
  }
  return requested.empty() ? PHX_MC_UNRESOLVED : PHX_MC_OK;
}

}  // namespace

int32_t refine_curve_intervals(const CadGeometry& geometry, const CurveControls& controls,
                               const CurveDiscretization& initial,
                               std::span<const CurveInterval> intervals, bool whole_curves,
                               CurveDiscretization& refined) {
  const auto& m = geometry.model();
  int64_t max_parameters = 0;
  const int32_t valid = validate_refinement_input(m, controls, initial, max_parameters);
  if (valid != PHX_MC_OK) return valid;
  std::vector<RequestedCurve> requested;
  const int32_t prepared = prepare_refinement_requests(m, initial, intervals, requested);
  if (prepared != PHX_MC_OK) return prepared;

  struct Addition {
    int64_t after;
    std::array<double, 3> quarters;
  };
  std::vector<Addition> additions;
  CurveStatistics work;
  const auto global_room = static_cast<std::size_t>((max_parameters - initial.offsets.back()) / 3);
  for (const RequestedCurve& request : requested) {
    const int32_t curve = request.curve;
    const int64_t begin = initial.offsets[curve], end = initial.offsets[curve + 1];
    const auto count = static_cast<std::size_t>(end - begin);
    const std::size_t candidates = whole_curves ? count - 1 : request.intervals.size();
    const std::size_t curve_room = (kMaxPoints - count) / 3;
    const std::size_t before = additions.size();
    const int32_t* corners = m.curve_corners + 2 * int64_t{curve};
    Context c{geometry, controls, work, curve, request.uses};
    int64_t last_evaluated = -1;
    double xyz[5][3];
    for (std::size_t j = 0; j < candidates; ++j) {
      const int64_t i =
          begin + (whole_curves ? static_cast<int64_t>(j) : request.intervals[j].segment);
      const double a = initial.parameters[i], b = initial.parameters[i + 1];
      const double s[5] = {a, std::lerp(a, b, 0.25), std::lerp(a, b, 0.5), std::lerp(a, b, 0.75),
                           b};
      if (!(s[0] < s[1] && s[1] < s[2] && s[2] < s[3] && s[3] < s[4])) continue;
      if (last_evaluated == i)
        std::copy_n(xyz[4], 3, xyz[0]);
      else if (!c.value(a, xyz[0]))
        return PHX_MC_INVALID_INPUT;
      for (int k = 1; k < 5; ++k)
        if (!c.value(s[k], xyz[k])) return PHX_MC_INVALID_INPUT;
      last_evaluated = i + 1;

      // The surface uses the model's corner position at a bank endpoint;
      // the sag screen itself still uses evaluated curve endpoint positions.
      const double* physical[5] = {
          i == begin ? m.corner_points + 3 * int64_t{corners[0]} : xyz[0],   xyz[1], xyz[2], xyz[3],
          i + 2 == end ? m.corner_points + 3 * int64_t{corners[1]} : xyz[4],
      };
      bool fits = true;
      for (int k = 0; k < 4; ++k) {
        const double* x = physical[k];
        const double* y = physical[k + 1];
        const double length = std::hypot(y[0] - x[0], y[1] - x[1], y[2] - x[2]);
        if (!std::isfinite(length)) return PHX_MC_INVALID_INPUT;
        fits = fits && length >= controls.minimum_size;
      }
      if (!fits) continue;
      if (additions.size() >= global_room) return PHX_MC_INDEX_RANGE_ERROR;
      if (additions.size() - before >= curve_room) return PHX_MC_UNRESOLVED;
      for (int k = 0; k < 4; ++k) {
        const int32_t status = screen_sag(c, s[k], s[k + 1], xyz[k], xyz[k + 1]);
        if (status != PHX_MC_OK) return status;
      }
      additions.push_back({i, {s[1], s[2], s[3]}});
    }
  }
  if (additions.empty()) return PHX_MC_UNRESOLVED;
  constexpr int64_t count_limit = std::numeric_limits<int64_t>::max();
  if (initial.statistics.value_evaluations > count_limit - work.value_evaluations ||
      initial.statistics.sag_evaluations > count_limit - work.sag_evaluations)
    return PHX_MC_INDEX_RANGE_ERROR;

  // Copy original samples without recomputing them, merging only admitted
  // insertions. Refusals never write to refined, including when it aliases initial.
  CurveDiscretization output;
  output.offsets.reserve(initial.offsets.size());
  output.parameters.reserve(initial.parameters.size() + 3 * additions.size());
  auto source = initial.parameters.cbegin();
  std::size_t next = 0;
  for (const int64_t end : initial.offsets) {
    while (next < additions.size() && additions[next].after < end) {
      const Addition& add = additions[next++];
      const auto split = initial.parameters.cbegin() + add.after + 1;
      output.parameters.insert(output.parameters.end(), source, split);
      output.parameters.insert(output.parameters.end(), add.quarters.begin(), add.quarters.end());
      source = split;
    }
    const auto stop = initial.parameters.cbegin() + end;
    output.parameters.insert(output.parameters.end(), source, stop);
    source = stop;
    output.offsets.push_back(static_cast<int64_t>(output.parameters.size()));
  }
  output.statistics = initial.statistics;
  output.statistics.value_evaluations += work.value_evaluations;
  output.statistics.sag_evaluations += work.sag_evaluations;
  refined = std::move(output);
  return PHX_MC_OK;
}
}  // namespace phx::mc::cad
