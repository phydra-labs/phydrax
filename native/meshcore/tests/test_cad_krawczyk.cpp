// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cad_geometry.hpp"
#include "cad_krawczyk.hpp"
#include "cad_subdivide.hpp"
#include "check.hpp"
#include "elementary.hpp"
#include "floating_point_mode.hpp"

namespace {

using namespace phx::mc::cad;
using phx::mc::remesh::add;
using phx::mc::remesh::Interval;
using phx::mc::remesh::multiply;
using phx::mc::remesh::point;
using phx::mc::remesh::subtract;

constexpr double kPi = 2.0 * phx::mc::elementary::constants::kHalfPi.high;
constexpr double kHalfPi = phx::mc::elementary::constants::kHalfPi.high;

struct ModelBuilder {
  std::vector<int32_t> node_kinds;
  std::vector<int64_t> int_offsets{0};
  std::vector<int64_t> ints;
  std::vector<int64_t> real_offsets{0};
  std::vector<double> reals;
  std::vector<int64_t> loop_use_offsets{0};
  std::vector<int64_t> region_surface_offsets{0};

  int32_t add_node(int32_t kind, std::initializer_list<int64_t> ivals,
                   const std::vector<double>& rvals) {
    const auto id = static_cast<int32_t>(node_kinds.size());
    node_kinds.push_back(kind);
    for (int64_t v : ivals) ints.push_back(v);
    int_offsets.push_back(static_cast<int64_t>(ints.size()));
    for (double v : rvals) reals.push_back(v);
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return id;
  }

  int32_t add_template(const char* name, std::initializer_list<double> coeffs) {
    const int32_t tid = template_index(name);
    PHX_CHECK(tid >= 0);
    const auto id = static_cast<int32_t>(node_kinds.size());
    node_kinds.push_back(PHX_MC_CAD_NODE_TEMPLATE);
    ints.push_back(tid);
    int_offsets.push_back(static_cast<int64_t>(ints.size()));
    for (double v : coeffs) reals.push_back(v);
    real_offsets.push_back(static_cast<int64_t>(reals.size()));
    return id;
  }

  int32_t add_plane(double ox, double oy, double oz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z) {
    return add_template("plane", {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z});
  }

  int32_t add_cylinder(double ox, double oy, double oz, double e1x, double e1y, double e1z,
                       double e2x, double e2y, double e2z, double ax, double ay, double az,
                       double radius) {
    return add_template("cylinder",
                        {ox, oy, oz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_sphere(double cx, double cy, double cz, double e1x, double e1y, double e1z,
                     double e2x, double e2y, double e2z, double ax, double ay, double az,
                     double radius) {
    return add_template("sphere", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, radius});
  }

  int32_t add_torus(double cx, double cy, double cz, double e1x, double e1y, double e1z, double e2x,
                    double e2y, double e2z, double ax, double ay, double az, double major_r,
                    double minor_r) {
    return add_template(
        "torus", {cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z, ax, ay, az, major_r, minor_r});
  }

  int32_t add_line3(double ox, double oy, double oz, double dx, double dy, double dz) {
    return add_template("line3", {ox, oy, oz, dx, dy, dz});
  }

  int32_t add_line2(double ox, double oy, double dx, double dy) {
    return add_template("line2", {ox, oy, dx, dy});
  }

  int32_t add_circle2(double cx, double cy, double e1x, double e1y, double e2x, double e2y,
                      double radius) {
    return add_template("circle2", {cx, cy, e1x, e1y, e2x, e2y, radius});
  }

  phx_mc_cad_model view() const {
    phx_mc_cad_model m{};
    m.node_count = static_cast<int64_t>(node_kinds.size());
    m.node_kinds = node_kinds.data();
    m.node_integer_offsets = int_offsets.data();
    m.node_integers = ints.data();
    m.node_real_offsets = real_offsets.data();
    m.node_reals = reals.data();
    m.loop_use_offsets = loop_use_offsets.data();
    m.region_surface_offsets = region_surface_offsets.data();
    return m;
  }
};

bool boxes_bit_equal(const std::vector<KrawczykBox>& a, const std::vector<KrawczykBox>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].dim != b[i].dim || a[i].status != b[i].status) return false;
    if (std::bit_cast<std::uint64_t>(a[i].contraction) !=
        std::bit_cast<std::uint64_t>(b[i].contraction)) {
      return false;
    }
    for (int32_t d = 0; d < a[i].dim; ++d) {
      if (std::bit_cast<std::uint64_t>(a[i].lower[d]) !=
              std::bit_cast<std::uint64_t>(b[i].lower[d]) ||
          std::bit_cast<std::uint64_t>(a[i].upper[d]) !=
              std::bit_cast<std::uint64_t>(b[i].upper[d]) ||
          std::bit_cast<std::uint64_t>(a[i].midpoint[d]) !=
              std::bit_cast<std::uint64_t>(b[i].midpoint[d])) {
        return false;
      }
    }
  }
  return true;
}

bool ssi_pairs_bit_equal(const std::vector<SsiBoxPair>& a, const std::vector<SsiBoxPair>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].loop_free != b[i].loop_free || a[i].tangent_excluded != b[i].tangent_excluded ||
        a[i].depth != b[i].depth) {
      return false;
    }
    for (int k = 0; k < 4; ++k) {
      if (std::bit_cast<std::uint64_t>(a[i].lo[k]) != std::bit_cast<std::uint64_t>(b[i].lo[k]) ||
          std::bit_cast<std::uint64_t>(a[i].hi[k]) != std::bit_cast<std::uint64_t>(b[i].hi[k])) {
        return false;
      }
    }
  }
  return true;
}

void test_generic_krawczyk_1d_and_4d() {
  // 1D: f(x) = x^2 - 2 = 0.
  auto eval_1d = [](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                    Interval* j_out) -> bool {
    const Interval x{lo[0], hi[0]};
    if (f_out != nullptr) f_out[0] = subtract(interval_sq(x), point(2.0));
    if (need_jac && j_out != nullptr) j_out[0] = multiply(point(2.0), x);
    return true;
  };
  {
    const double lo[1] = {2.0}, hi[1] = {3.0};
    KrawczykBox out;
    PHX_CHECK(krawczyk_step(1, lo, hi, eval_1d, out) == KrawczykStatus::kEmpty);
  }
  {
    const double lo[1] = {1.3}, hi[1] = {1.5};
    KrawczykBox out;
    PHX_CHECK(krawczyk_step(1, lo, hi, eval_1d, out) == KrawczykStatus::kUnique);
    PHX_CHECK(out.contraction < 1.0);
    const double root = std::sqrt(2.0);
    PHX_CHECK(out.lower[0] <= root && root <= out.upper[0]);
    KrawczykBox polished;
    PHX_CHECK(krawczyk_polish(1, lo, hi, 10, eval_1d, polished) == KrawczykStatus::kUnique);
    PHX_CHECK(polished.upper[0] - polished.lower[0] < 1e-13);
    PHX_CHECK(polished.lower[0] <= root && root <= polished.upper[0]);
  }
  {
    // Wide interval [0.05, 3.0] contracts upper bound without strict interior containment.
    const double lo[1] = {0.05}, hi[1] = {3.0};
    KrawczykBox out;
    const KrawczykStatus ks = krawczyk_step(1, lo, hi, eval_1d, out);
    PHX_CHECK(ks == KrawczykStatus::kContracted);
    PHX_CHECK((out.upper[0] - out.lower[0]) < (hi[0] - lo[0]));
  }

  // 4D coupled nonlinear system: x_i^2 + 0.1 * x_{(i+1)%4} - 1.1 = 0 -> root (1, 1, 1, 1).
  auto eval_4d = [](const double* lo, const double* hi, bool need_jac, Interval* f_out,
                    Interval* j_out) -> bool {
    if (f_out != nullptr) {
      for (int i = 0; i < 4; ++i) {
        const Interval xi{lo[i], hi[i]};
        const Interval xn{lo[(i + 1) % 4], hi[(i + 1) % 4]};
        f_out[i] = subtract(add(interval_sq(xi), multiply(point(0.1), xn)), point(1.1));
      }
    }
    if (need_jac && j_out != nullptr) {
      for (int k = 0; k < 16; ++k) j_out[k] = point(0.0);
      for (int i = 0; i < 4; ++i) {
        j_out[4 * i + i] = multiply(point(2.0), Interval{lo[i], hi[i]});
        j_out[4 * i + ((i + 1) % 4)] = point(0.1);
      }
    }
    return true;
  };
  const double lo4[4] = {0.9, 0.9, 0.9, 0.9}, hi4[4] = {1.1, 1.1, 1.1, 1.1};
  KrawczykBox out4;
  PHX_CHECK(krawczyk_polish(4, lo4, hi4, 8, eval_4d, out4) == KrawczykStatus::kUnique);
  PHX_CHECK(out4.contraction < 1.0);
  for (int i = 0; i < 4; ++i) {
    PHX_CHECK(out4.lower[i] <= 1.0 && 1.0 <= out4.upper[i]);
    PHX_CHECK(out4.upper[i] - out4.lower[i] < 1e-13);
  }
}

void test_specialized_evaluators_2d_to_6d() {
  ModelBuilder mb;
  const int32_t line2 = mb.add_line2(0.0, 0.5, 1.0, 0.0);
  const int32_t circle2 = mb.add_circle2(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t sphere = mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                       1.0);
  const int32_t cyl = mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                      0.5);
  const int32_t ray = mb.add_line3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t plane_xz = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
  const int32_t plane_z05 = mb.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t sphere_off = mb.add_sphere(0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                                           1.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  IntervalEvaluationWorkspace ws;
  bind_interval_workspace(ws, mb.reals.data(), mb.reals.data(),
                          static_cast<int64_t>(mb.reals.size()));

  // (a) 2D trim curves: y = 0.5 intersects unit circle at t1 = sqrt(3)/2, t2 = pi/6.
  {
    const double lo[2] = {0.8, 0.4}, hi[2] = {0.95, 0.65};
    KrawczykBox out;
    PHX_CHECK(krawczyk_trim_curves_2d(geom, line2, circle2, lo, hi, nullptr, ws, out) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(out.contraction < 1.0);
    const double x_exp = 0.5 * std::sqrt(3.0);
    PHX_CHECK(out.lower[0] <= x_exp && x_exp <= out.upper[0]);

    // With periodic shift (0, 0.5), line y=0.5 matches circle at y=0 (t1=1, t2=0).
    const double shift[2] = {0.0, 0.5};
    const double slo[2] = {0.9, -0.1}, shi[2] = {1.1, 0.1};
    KrawczykBox sout;
    PHX_CHECK(krawczyk_trim_curves_2d(geom, line2, circle2, slo, shi, shift, ws, sout) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(sout.lower[0] <= 1.0 && 1.0 <= sout.upper[0]);
    PHX_CHECK(sout.lower[1] <= 0.0 && 0.0 <= sout.upper[1]);
  }

  // (b) 2D point projection onto sphere: point (2, 0, 0) projects to (u=0, v=0).
  {
    const double pt[3] = {2.0, 0.0, 0.0};
    const double lo[2] = {-0.15, -0.15}, hi[2] = {0.15, 0.15};
    KrawczykBox out;
    PHX_CHECK(krawczyk_point_projection_2d(geom, sphere, pt, lo, hi, ws, out) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(out.lower[0] <= 0.0 && 0.0 <= out.upper[0]);
    PHX_CHECK(out.lower[1] <= 0.0 && 0.0 <= out.upper[1]);
  }

  // (c) 3D curve-surface intersection: ray (t,0,0) meets unit sphere at (t=1, u=0, v=0).
  {
    const double lo[3] = {0.85, -0.15, -0.15}, hi[3] = {1.15, 0.15, 0.15};
    KrawczykBox out;
    PHX_CHECK(krawczyk_curve_surface_3d(geom, ray, sphere, lo, hi, ws, out) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(out.lower[0] <= 1.0 && 1.0 <= out.upper[0]);
    const double empty_lo[3] = {2.0, -0.15, -0.15}, empty_hi[3] = {3.0, 0.15, 0.15};
    PHX_CHECK(krawczyk_curve_surface_3d(geom, ray, sphere, empty_lo, empty_hi, ws, out) ==
              KrawczykStatus::kEmpty);
  }

  // (d) 3D SSI slice: cylinder r=0.5 intersects unit sphere at z = +sqrt(0.75) for u1 = 0.5.
  {
    const double z_exp = std::sqrt(0.75);
    const double v2_exp = phx::mc::elementary::asin(z_exp, z_exp).lower;
    const double lo[3] = {z_exp - 0.1, 0.4, v2_exp - 0.1};
    const double hi[3] = {z_exp + 0.1, 0.6, v2_exp + 0.1};
    KrawczykBox out;
    PHX_CHECK(krawczyk_ssi_slice_3d(geom, cyl, sphere, 0, 0.5, lo, hi, ws, out) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(out.contraction < 1.0);
    PHX_CHECK(out.lower[0] <= z_exp && z_exp <= out.upper[0]);
    PHX_CHECK(out.lower[1] <= 0.5 && 0.5 <= out.upper[1]);
  }

  // (e) 5D rolling ball between plane z=0 (N1=(0,0,1)) and plane y=0 (N2=(0,-1,0), so -R*N2 = +R*y)
  // with radius R=0.5 at slice x = 1.5 -> ball center (1.5, 0.5, 0.5), contacts (1.5, 0.5, 0) and
  // (1.5, 0, 0.5), s = 0.
  {
    RollingBallConfig cfg;
    cfg.surf1 = plane_xy;
    cfg.surf2 = plane_xz;
    cfg.radius1 = 0.5;
    cfg.radius2 = -0.5;  // plane_xz normal is e1 x e2 = (1,0,0) x (0,0,1) = (0,-1,0).
    cfg.spine_curve = -1;
    cfg.p_ref[0] = 1.5, cfg.p_ref[1] = 0.0, cfg.p_ref[2] = 0.0;
    cfg.t_ref[0] = 1.0, cfg.t_ref[1] = 0.0, cfg.t_ref[2] = 0.0;
    cfg.fix_spine_param = true;
    cfg.fixed_s = 0.0;
    const double lo[5] = {1.3, 0.3, 1.3, 0.3, -0.1};
    const double hi[5] = {1.7, 0.7, 1.7, 0.7, 0.1};
    KrawczykBox out;
    PHX_CHECK(krawczyk_rolling_ball_5d(geom, cfg, lo, hi, ws, out) == KrawczykStatus::kUnique);
    PHX_CHECK(out.contraction < 1.0);
    PHX_CHECK_NEAR(out.midpoint[0], 1.5, 1e-12);
    PHX_CHECK(out.lower[0] <= 1.5 && 1.5 <= out.upper[0]);
    PHX_CHECK(out.lower[1] <= 0.5 && 0.5 <= out.upper[1]);
    PHX_CHECK(out.lower[2] <= 1.5 && 1.5 <= out.upper[2]);
    PHX_CHECK(out.lower[3] <= 0.5 && 0.5 <= out.upper[3]);
    PHX_CHECK(out.lower[4] <= 0.0 && 0.0 <= out.upper[4]);
  }

  // (f) 6D triple-surface intersection: plane z=0.5, cyl x^2+y^2=0.25, sphere (x-0.5)^2+y^2+z^2=1.
  // Solve: x^2 + y^2 = 0.25, z = 0.5 => (x-0.5)^2 + (0.25 - x^2) + 0.25 = 1
  // => 0.75 - x = 1 => x = -0.25, y = +sqrt(0.25 - 0.0625) = sqrt(3)/4, z = 0.5.
  {
    const double x_exp = -0.25;
    const double y_exp = 0.25 * std::sqrt(3.0);
    // On cyl (r=0.5): cos u2 = -0.5, sin u2 = sqrt(3)/2 => u2 = 2*pi/3, v2 = 0.5.
    const double u2_exp = (2.0 / 3.0) * kPi;
    // On sphere_off (center (0.5,0,0), r=1): (-0.75, sqrt(3)/4, 0.5) => v3 = pi/6,
    // cos u3 = -0.75 / cos(pi/6) = -sqrt(3)/2, sin u3 = 0.5 => u3 = 5*pi/6.
    const double u3_exp = (5.0 / 6.0) * kPi;
    const double v3_exp = kPi / 6.0;
    const double lo[6] = {x_exp - 0.04, y_exp - 0.04, u2_exp - 0.04,
                          0.46,         u3_exp - 0.04, v3_exp - 0.04};
    const double hi[6] = {x_exp + 0.04, y_exp + 0.04, u2_exp + 0.04,
                          0.54,         u3_exp + 0.04, v3_exp + 0.04};
    KrawczykBox out;
    PHX_CHECK(krawczyk_triple_surface_6d(geom, plane_z05, cyl, sphere_off, lo, hi, ws, out) ==
              KrawczykStatus::kUnique);
    PHX_CHECK(out.contraction < 1.0);
    PHX_CHECK(out.lower[0] <= x_exp && x_exp <= out.upper[0]);
    PHX_CHECK(out.lower[1] <= y_exp && y_exp <= out.upper[1]);
    PHX_CHECK(out.lower[3] <= 0.5 && 0.5 <= out.upper[3]);
  }
}

void test_normal_cones_and_loop_exclusion() {
  ModelBuilder mb;
  const int32_t plane_xy = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t plane_xz = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
  const int32_t plane_xy_shift = mb.add_plane(0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t sphere = mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                       1.0);
  const int32_t cyl = mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                      0.5);
  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  IntervalEvaluationWorkspace ws;
  bind_interval_workspace(ws, mb.reals.data(), mb.reals.data(),
                          static_cast<int64_t>(mb.reals.size()));

  const double uv_lo[2] = {-1.0, -1.0}, uv_hi[2] = {1.0, 1.0};
  const NormalCone c_xy = surface_normal_cone(geom, plane_xy, uv_lo, uv_hi, ws);
  const NormalCone c_xz = surface_normal_cone(geom, plane_xz, uv_lo, uv_hi, ws);
  const NormalCone c_xy2 = surface_normal_cone(geom, plane_xy_shift, uv_lo, uv_hi, ws);
  PHX_CHECK(!c_xy.degenerate && !c_xz.degenerate);
  PHX_CHECK(c_xy.half_angle_upper < 1e-6);
  PHX_CHECK(normal_cones_exclude_closed_loop(c_xy, c_xz));
  PHX_CHECK(!normal_cones_exclude_closed_loop(c_xy, c_xy2));

  // Transverse small patches on cylinder & sphere (z > 0.7): normals separated -> loop excluded.
  const double slo[2] = {0.2, 0.9}, shi[2] = {0.4, 1.1};
  const double clo[2] = {0.2, 0.7}, chi[2] = {0.4, 1.0};
  const NormalCone cs = surface_normal_cone(geom, sphere, slo, shi, ws);
  const NormalCone cc = surface_normal_cone(geom, cyl, clo, chi, ws);
  PHX_CHECK(!cs.degenerate && !cc.degenerate);
  PHX_CHECK(normal_cones_exclude_closed_loop(cs, cc));

  // Full sphere patch (including antipodal normals) cannot exclude loops.
  const double wide_lo[2] = {0.0, -1.0}, wide_hi[2] = {kPi, 1.0};
  const NormalCone cs_wide = surface_normal_cone(geom, sphere, wide_lo, wide_hi, ws);
  PHX_CHECK(!normal_cones_exclude_closed_loop(cs_wide, cc));

  // Disjoint AABBs are pruned completely by subdivide_ssi_boxes.
  SubdivideOptions opts;
  opts.max_depth = 8;
  opts.parallelism = 2;
  std::vector<SsiBoxPair> cands, lfree;
  PHX_CHECK(subdivide_ssi_boxes(geom, plane_xy, uv_lo, uv_hi, plane_xy_shift, uv_lo, uv_hi,
                                mb.reals.data(), mb.reals.data(),
                                static_cast<int64_t>(mb.reals.size()), opts, cands,
                                &lfree) == PHX_MC_OK);
  PHX_CHECK(cands.empty() && lfree.empty());

  // Intersecting orthogonal planes prune into 1 loop-free box with 0 unresolved candidates.
  PHX_CHECK(subdivide_ssi_boxes(geom, plane_xy, uv_lo, uv_hi, plane_xz, uv_lo, uv_hi,
                                mb.reals.data(), mb.reals.data(),
                                static_cast<int64_t>(mb.reals.size()), opts, cands,
                                &lfree) == PHX_MC_OK);
  PHX_CHECK(cands.empty() && lfree.size() == 1);
}

void test_singularity_deflation() {
  ModelBuilder mb;
  // 1. Hyperbolic: equal-radius orthogonal cylinders x^2 + y^2 = 1 and y^2 + z^2 = 1,
  //    X-crossing at (0, 1, 0).
  const int32_t cyl_z =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_x =
      mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);

  // 2. Elliptic: externally tangent spheres of radius 1 at (0, 0, 0),
  //    centers (0, 0, -1) and (0, 0, +1), using axis = (1, 0, 0) so (0, 0, 0) is equator v=0.
  const int32_t sph_low =
      mb.add_sphere(0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t sph_high =
      mb.add_sphere(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);

  // 3. Parabolic: cylinder x^2 + (y - 1)^2 = 1 tangent to plane y = 0 along (0, 0, z).
  const int32_t cyl_tan =
      mb.add_cylinder(0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t plane_y0 = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());

  // Hyperbolic X-crossing at u1 = pi/2, v1 = 0, u2 = 0, v2 = 0 -> point (0, 1, 0).
  {
    const double q_init[4] = {kHalfPi + 0.08, 0.06, -0.07, 0.05};
    const double blo[4] = {kHalfPi - 0.5, -0.5, -0.5, -0.5};
    const double bhi[4] = {kHalfPi + 0.5, 0.5, 0.5, 0.5};
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, cyl_z, cyl_x, q_init, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(sing.kind == SingularityKind::kHyperbolic);
    PHX_CHECK(sing.certified);
    PHX_CHECK_NEAR(sing.point[0], 0.0, 1e-11);
    PHX_CHECK_NEAR(sing.point[1], 1.0, 1e-11);
    PHX_CHECK_NEAR(sing.point[2], 0.0, 1e-11);
    // Verify both 4D branch tangents map to orthogonal 45-degree 3D crossing directions in XZ plane!
    EvaluationWorkspace pt_ws;
    double j1[9], j2[9];
    PHX_CHECK(geom.jets(cyl_z, sing.q, 1, j1, pt_ws));
    PHX_CHECK(geom.jets(cyl_x, sing.q + 2, 1, j2, pt_ws));
    double t3[2][3];
    for (int b = 0; b < 2; ++b) {
      double t1[3], t2[3];
      for (int c = 0; c < 3; ++c) {
        t1[c] = j1[3 + c] * sing.branch_tangents[b][0] + j1[6 + c] * sing.branch_tangents[b][1];
        t2[c] = j2[3 + c] * sing.branch_tangents[b][2] + j2[6 + c] * sing.branch_tangents[b][3];
        PHX_CHECK_NEAR(t1[c], t2[c], 1e-10);
        t3[b][c] = t1[c];
      }
      PHX_CHECK_NEAR(std::fabs(t3[b][0]), std::fabs(t3[b][2]), 1e-10);
      PHX_CHECK_NEAR(t3[b][1], 0.0, 1e-10);
    }
    const double dot_branches = t3[0][0] * t3[1][0] + t3[0][1] * t3[1][1] + t3[0][2] * t3[1][2];
    PHX_CHECK_NEAR(dot_branches, 0.0, 1e-10);
  }

  // Elliptic: externally tangent spheres at (0, 0, 0).
  {
    const double q_init[4] = {0.07, -0.05, -0.06, 0.04};
    const double blo[4] = {-0.5, -0.5, -0.5, -0.5};
    const double bhi[4] = {0.5, 0.5, 0.5, 0.5};
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, sph_low, sph_high, q_init, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(sing.kind == SingularityKind::kElliptic);
    PHX_CHECK(sing.certified);
    PHX_CHECK_NEAR(sing.point[0], 0.0, 1e-11);
    PHX_CHECK_NEAR(sing.point[1], 0.0, 1e-11);
    PHX_CHECK_NEAR(sing.point[2], 0.0, 1e-11);
  }

  // Parabolic: cylinder tangent to plane y=0 along (0, 0, z).
  {
    const double q_init[4] = {0.06, 0.30, 0.05, 0.34};
    const double blo[4] = {-0.5, -1.0, -0.5, -1.0};
    const double bhi[4] = {0.5, 1.0, 0.5, 1.0};
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, cyl_tan, plane_y0, q_init, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(sing.kind == SingularityKind::kParabolic);
    PHX_CHECK(sing.certified);
    PHX_CHECK_NEAR(sing.point[0], 0.0, 1e-10);
    PHX_CHECK_NEAR(sing.point[1], 0.0, 1e-10);
    // Generator direction: du1 = 0, ds = 0, dv1 == dt.
    PHX_CHECK_NEAR(sing.branch_tangents[0][0], 0.0, 1e-10);
    PHX_CHECK_NEAR(sing.branch_tangents[0][2], 0.0, 1e-10);
    PHX_CHECK_NEAR(sing.branch_tangents[0][1], sing.branch_tangents[0][3], 1e-10);
  }
}

void test_certified_ssi_marching() {
  ModelBuilder mb;
  const int32_t cyl =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5);
  const int32_t sph =
      mb.add_sphere(0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t torus =
      mb.add_torus(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.5);
  const int32_t plane_tilt = mb.add_plane(0.0, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 1.0, 0.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, mb.reals.data(), mb.reals.data(), nreals);

  // 1. Cylinder-sphere closed loop (upper branch z > 0).
  // At u1 = 0: point (0.5, 0, z) on sphere center (0.2, 0, 0) r=1 => 0.3^2 + z^2 = 1 => z = sqrt(0.91).
  {
    const double z0 = std::sqrt(0.91);
    const double v2_0 = phx::mc::elementary::asin(z0, z0).lower;
    const double q_start[4] = {0.0, z0, 0.0, v2_0};
    const double b1_lo[2] = {-8.0, -2.0}, b1_hi[2] = {8.0, 2.0};
    const double b2_lo[2] = {-8.0, -1.5}, b2_hi[2] = {8.0, 1.5};
    SsiBranch branch;
    PHX_CHECK(march_ssi_branch(geom, cyl, b1_lo, b1_hi, sph, b2_lo, b2_hi, mb.reals.data(),
                               mb.reals.data(), nreals, q_start, +1, 0.25, 256,
                               branch) == PHX_MC_OK);
    PHX_CHECK(branch.complete);
    PHX_CHECK(branch.closed);
    PHX_CHECK(branch.charts.size() >= 6);
    for (std::size_t i = 0; i < branch.charts.size(); ++i) {
      const SsiChart& ch = branch.charts[i];
      PHX_CHECK(ch.contraction < 1.0);
      if (i > 0) {
        for (int k = 0; k < 4; ++k) {
          PHX_CHECK_NEAR(ch.start[k], branch.charts[i - 1].end[k], 1e-12);
        }
      }
      // Independently re-certify the stored chart box with Krawczyk!
      double free_lo[3], free_hi[3];
      for (int k = 0, f = 0; k < 4; ++k) {
        if (k != ch.axis) {
          free_lo[f] = ch.lower[k];
          free_hi[f] = ch.upper[k];
          ++f;
        }
      }
      KrawczykBox check_box;
      PHX_CHECK(krawczyk_ssi_slice_3d(geom, cyl, sph, ch.axis, ch.lower[ch.axis], ch.upper[ch.axis],
                                      free_lo, free_hi, iv_ws,
                                      check_box) == KrawczykStatus::kUnique);
      PHX_CHECK(check_box.contraction < 1.0);
    }

    // Open-arc boundary termination on restricted u1 domain [-1.0, 8.0].
    const double open_b1_lo[2] = {-1.0, -2.0};
    SsiBranch open_branch;
    PHX_CHECK(march_ssi_branch(geom, cyl, open_b1_lo, b1_hi, sph, b2_lo, b2_hi, mb.reals.data(),
                               mb.reals.data(), nreals, q_start, +1, 0.25, 256,
                               open_branch) == PHX_MC_OK);
    PHX_CHECK(open_branch.complete);
    PHX_CHECK(!open_branch.closed);
    PHX_CHECK(!open_branch.charts.empty());
  }

  // 2. Torus intersected with tilted plane z = 0.1 * x (outer closed loop around torus).
  // At u1 = pi/2: x = 0, y = 2.5, z = 0 => v1 = 0, s = 0, t = 2.5 (exact starting point!).
  {
    const double q_start[4] = {kHalfPi, 0.0, 0.0, 2.5};
    const double b1_lo[2] = {-8.0, -1.5}, b1_hi[2] = {9.0, 1.5};
    const double b2_lo[2] = {-4.0, -4.0}, b2_hi[2] = {4.0, 4.0};
    SsiBranch branch;
    PHX_CHECK(march_ssi_branch(geom, torus, b1_lo, b1_hi, plane_tilt, b2_lo, b2_hi,
                               mb.reals.data(), mb.reals.data(), nreals, q_start, +1, 0.5, 256,
                               branch) == PHX_MC_OK);
    PHX_CHECK(branch.complete);
    PHX_CHECK(branch.closed);
    PHX_CHECK(branch.charts.size() >= 12);
    bool saw_axis_switch = false;
    for (std::size_t i = 0; i < branch.charts.size(); ++i) {
      PHX_CHECK(branch.charts[i].contraction < 1.0);
      if (i > 0 && branch.charts[i].axis != branch.charts[0].axis) saw_axis_switch = true;
    }
    PHX_CHECK(saw_axis_switch);
  }
}

void test_parallel_bit_identity() {
  ModelBuilder mb;
  const int32_t line2 = mb.add_line2(0.0, 0.5, 1.0, 0.0);
  const int32_t circle2 = mb.add_circle2(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t ray = mb.add_line3(0.0, 0.0, 0.0, 1.0, 0.2, 0.1);
  const int32_t sphere = mb.add_sphere(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
                                       1.0);
  const int32_t cyl_z =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0);
  const int32_t cyl_x =
      mb.add_cylinder(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t plane_z05 = mb.add_plane(0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
  const int32_t cyl_r05 =
      mb.add_cylinder(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5);
  const int32_t sphere_off = mb.add_sphere(0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                                           1.0, 1.0);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());

  const uint32_t workers[4] = {1u, 2u, 4u, 8u};

  // 2D trim-curve root isolation (2 roots: x = +-sqrt(3)/2).
  std::vector<KrawczykBox> ref_trim;
  for (uint32_t w : workers) {
    SubdivideOptions opts;
    opts.max_depth = 20;
    opts.parallelism = w;
    std::vector<KrawczykBox> roots, unres;
    PHX_CHECK(isolate_trim_curve_roots(geom, line2, -1.5, 1.5, circle2, 0.0, kPi, nullptr,
                                       mb.reals.data(), mb.reals.data(), nreals, opts, roots,
                                       &unres) == PHX_MC_OK);
    PHX_CHECK(roots.size() == 2);
    PHX_CHECK(unres.empty());
    if (w == 1u) {
      ref_trim = roots;
    } else {
      PHX_CHECK(boxes_bit_equal(ref_trim, roots));
    }
  }

  // 3D curve-surface root isolation (2 roots: ray pierces sphere at +-t).
  std::vector<KrawczykBox> ref_cs;
  const double s_lo[2] = {-kPi, -1.2}, s_hi[2] = {kPi, 1.2};
  for (uint32_t w : workers) {
    SubdivideOptions opts;
    opts.max_depth = 18;
    opts.parallelism = w;
    std::vector<KrawczykBox> roots, unres;
    PHX_CHECK(isolate_curve_surface_roots(geom, ray, -2.0, 2.0, sphere, s_lo, s_hi, mb.reals.data(),
                                          mb.reals.data(), nreals, opts, roots,
                                          &unres) == PHX_MC_OK);
    PHX_CHECK(roots.size() == 2);
    PHX_CHECK(unres.empty());
    if (w == 1u) {
      ref_cs = roots;
    } else {
      PHX_CHECK(boxes_bit_equal(ref_cs, roots));
    }
  }

  // 6D triple-surface root isolation (1 root in restricted quadrant).
  std::vector<KrawczykBox> ref_triple;
  const double p_lo[2] = {-0.6, 0.1}, p_hi[2] = {0.1, 0.8};
  const double c_lo[2] = {1.5, 0.2}, c_hi[2] = {2.6, 0.8};
  const double so_lo[2] = {2.1, 0.1}, so_hi[2] = {3.0, 0.9};
  for (uint32_t w : workers) {
    SubdivideOptions opts;
    opts.max_depth = 20;
    opts.parallelism = w;
    std::vector<KrawczykBox> roots, unres;
    PHX_CHECK(isolate_triple_surface_roots(geom, plane_z05, p_lo, p_hi, cyl_r05, c_lo, c_hi,
                                           sphere_off, so_lo, so_hi, mb.reals.data(),
                                           mb.reals.data(), nreals, opts, roots,
                                           &unres) == PHX_MC_OK);
    PHX_CHECK(roots.size() == 1);
    PHX_CHECK(unres.empty());
    if (w == 1u) {
      ref_triple = roots;
    } else {
      PHX_CHECK(boxes_bit_equal(ref_triple, roots));
    }
  }

  // 4D SSI box subdivision on equal-radius orthogonal cylinders (isolates X-crossing!).
  std::vector<SsiBoxPair> ref_cands, ref_lfree;
  const double b1_lo[2] = {0.8, -0.8}, b1_hi[2] = {2.4, 0.8};
  const double b2_lo[2] = {-0.8, -0.8}, b2_hi[2] = {0.8, 0.8};
  for (uint32_t w : workers) {
    SubdivideOptions opts;
    opts.max_depth = 8;
    opts.max_boxes = 2048;
    opts.parallelism = w;
    std::vector<SsiBoxPair> cands, lfree;
    PHX_CHECK(subdivide_ssi_boxes(geom, cyl_z, b1_lo, b1_hi, cyl_x, b2_lo, b2_hi, mb.reals.data(),
                                  mb.reals.data(), nreals, opts, cands, &lfree) == PHX_MC_OK);
    PHX_CHECK(!cands.empty());
    PHX_CHECK(!lfree.empty());
    if (w == 1u) {
      ref_cands = cands;
      ref_lfree = lfree;
    } else {
      PHX_CHECK(ssi_pairs_bit_equal(ref_cands, cands));
      PHX_CHECK(ssi_pairs_bit_equal(ref_lfree, lfree));
    }
  }
}

void test_interval_nan_and_singularity_soundness() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Interval sq_nan = interval_sq(Interval{-1.0, nan});
  PHX_CHECK(std::isnan(sq_nan.lower) && std::isnan(sq_nan.upper));
  const Interval hull_nan = interval_hull(Interval{0.0, 1.0}, Interval{nan, 2.0});
  PHX_CHECK(std::isnan(hull_nan.lower) && std::isnan(hull_nan.upper));
  Interval inter_out{};
  PHX_CHECK(!interval_intersect(Interval{0.0, 1.0}, Interval{nan, 2.0}, inter_out));
  PHX_CHECK_NEAR(interval_midpoint(Interval{-1.0e308, 1.0e308}), 0.0, 1.0e-12);

  ModelBuilder mb;
  // 1. Disjoint spheres separated by 1e-10 (and by 1e-15) must never certify tangency.
  const int32_t sph_lo =
      mb.add_sphere(0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t sph_gap10 =
      mb.add_sphere(0.0, 0.0, 1.0 + 1e-10, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t sph_gap15 =
      mb.add_sphere(0.0, 0.0, 1.0 + 1e-15, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);
  const int32_t sph_exact =
      mb.add_sphere(0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0);

  // 2. Two quadratic B-spline paraboloids separated by 1e-10 in z: normals align at (0,0),
  //    but surfaces do not touch -> must refute as kNone.
  auto add_quad_paraboloid = [&](double z0, double a_coeff, double b_coeff) -> int32_t {
    // Bezier quadratic patch on [-1, 1]^2: x = u, y = v, z = z0 + a*u^2 + b*v^2.
    // 1D Bezier basis on [-1, 1] for s^2 has control values (1, -1, 1).
    std::vector<double> data = {-1.0, -1.0, -1.0, 1.0, 1.0, 1.0,
                                -1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    const double u_ctrl[3] = {-1.0, 0.0, 1.0};
    const double sq_ctrl[3] = {1.0, -1.0, 1.0};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        data.push_back(u_ctrl[i]);
        data.push_back(u_ctrl[j]);
        data.push_back(z0 + a_coeff * sq_ctrl[i] + b_coeff * sq_ctrl[j]);
      }
    }
    data.insert(data.end(), 9, 1.0);
    return mb.add_node(PHX_MC_CAD_NODE_BSPLINE_SURFACE, {2, 2, 3, 3}, data);
  };
  const int32_t bsp_down = add_quad_paraboloid(0.0, -0.5, -0.5);
  const int32_t bsp_up_gap = add_quad_paraboloid(1e-10, 0.5, 0.5);
  // 3. Near-parabolic B-spline pair: z1 = 0, z2 = 0.5*u^2 + 1e-12*v^2 -> elliptic (det = 2e-12),
  //    must NOT falsely certify kParabolic!
  const int32_t bsp_flat = add_quad_paraboloid(0.0, 0.0, 0.0);
  const int32_t bsp_near_parab = add_quad_paraboloid(0.0, 0.5, 1e-12);

  CadGeometry geom;
  PHX_CHECK(geom.bind(mb.view()) == PHX_MC_OK);
  const int64_t nreals = static_cast<int64_t>(mb.reals.size());
  const double q0[4] = {0.0, 0.0, 0.0, 0.0};
  const double blo[4] = {-0.5, -0.5, -0.5, -0.5};
  const double bhi[4] = {0.5, 0.5, 0.5, 0.5};

  // Disjoint spheres (1e-10 and 1e-15 gaps) refuted as kNone.
  for (int32_t sp : {sph_gap10, sph_gap15}) {
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, sph_lo, sp, q0, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(sing.kind == SingularityKind::kNone);
    PHX_CHECK(sing.certified);
  }

  // Disjoint B-spline paraboloids (1e-10 gap) refuted as kNone (never falsely certified elliptic).
  {
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, bsp_down, bsp_up_gap, q0, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(sing.kind == SingularityKind::kNone);
    PHX_CHECK(sing.certified);
  }

  // Near-parabolic elliptic B-spline pair (det = 2e-12): never falsely certified kParabolic.
  {
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, bsp_flat, bsp_near_parab, q0, blo, bhi, mb.reals.data(),
                                      mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(!(sing.certified && sing.kind == SingularityKind::kParabolic));
  }

  // Uncertain coefficient enclosure (coeff_lo < coeff_hi) must not certify tangency.
  {
    std::vector<double> clo = mb.reals, chi = mb.reals;
    for (std::size_t i = 0; i < clo.size(); ++i) {
      clo[i] -= 1e-12;
      chi[i] += 1e-12;
    }
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, sph_lo, sph_exact, q0, blo, bhi, clo.data(), chi.data(),
                                      nreals, sing) == PHX_MC_OK);
    PHX_CHECK(!sing.certified);
  }

  // Root strictly outside [box_lo, box_hi] must not be certified.
  {
    const double q_out[4] = {0.2, 0.2, 0.2, 0.2};
    const double out_lo[4] = {0.1, 0.1, 0.1, 0.1};
    const double out_hi[4] = {0.5, 0.5, 0.5, 0.5};
    SsiSingularity sing;
    PHX_CHECK(deflate_ssi_singularity(geom, sph_lo, sph_exact, q_out, out_lo, out_hi,
                                      mb.reals.data(), mb.reals.data(), nreals, sing) == PHX_MC_OK);
    PHX_CHECK(!sing.certified || sing.kind == SingularityKind::kNone);
  }
}

}  // namespace

int main() {
  test_generic_krawczyk_1d_and_4d();
  test_specialized_evaluators_2d_to_6d();
  test_normal_cones_and_loop_exclusion();
  test_singularity_deflation();
  test_certified_ssi_marching();
  test_parallel_bit_identity();
  test_interval_nan_and_singularity_soundness();
  return phx::mc::test::finish("test_cad_krawczyk");
}
