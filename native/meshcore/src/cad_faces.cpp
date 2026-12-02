// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_faces.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>
#include <vector>

#include "cad_stored_size.hpp"
#include "chart_surface.hpp"
#include "expansion.hpp"
#include "predicates.hpp"
#include "verify_cad_pole_chart.hpp"

#include "phydrax_meshcore.h"

namespace phx::mc {

static_assert(static_cast<int32_t>(CadRefine2DRefusal::none) == PHX_MC_CAD_REFUSAL_NONE);
static_assert(static_cast<int32_t>(CadRefine2DRefusal::encroachment) ==
              PHX_MC_CAD_REFUSAL_ENCROACHMENT);
static_assert(static_cast<int32_t>(CadRefine2DRefusal::outside) == PHX_MC_CAD_REFUSAL_OUTSIDE);
static_assert(static_cast<int32_t>(CadRefine2DRefusal::proximity) == PHX_MC_CAD_REFUSAL_PROXIMITY);
static_assert(static_cast<int32_t>(CadRefine2DRefusal::nonstar) == PHX_MC_CAD_REFUSAL_NONSTAR);
static_assert(static_cast<int32_t>(CadRefine2DRefusal::excluded) == PHX_MC_CAD_REFUSAL_EXCLUDED);

int32_t validate_cad_curve_discretization(const phx_mc_cad_model& model,
                                          const CadCurveDiscretization& curves) {
  if (model.curve_count < 0 || !curves.offsets || (model.curve_count != 0 && !curves.parameters)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (curves.offsets[0] != 0) return PHX_MC_INVALID_INPUT;
  for (int64_t c = 0; c < model.curve_count; ++c) {
    const int64_t begin = curves.offsets[c];
    const int64_t end = curves.offsets[c + 1];
    if (begin < 0 || end < begin || end - begin < 2 || curves.parameters[begin] != 0.0 ||
        curves.parameters[end - 1] != 1.0) {
      return PHX_MC_INVALID_INPUT;
    }
    for (int64_t i = begin + 1; i < end; ++i) {
      if (!(curves.parameters[i - 1] < curves.parameters[i])) return PHX_MC_INVALID_INPUT;
    }
  }
  return PHX_MC_OK;
}
namespace {

struct PoleBoundary {
  int64_t use;
  int32_t first_vertex;
  int32_t count;
};

struct FaceBoundary {
  std::vector<CadFaceVertex> vertices;
  std::vector<int32_t> segments;
  std::vector<CadFaceEdge> edges;
  std::vector<std::vector<int32_t>> loops;
  std::vector<PoleBoundary> poles;
};

double use_parameter(const phx_mc_cad_model& model, int64_t use, double s) {
  const double first = model.use_ranges[2 * use];
  const double last = model.use_ranges[2 * use + 1];
  if (s == 0.0) return first;
  if (s == 1.0) return last;
  return first + s * (last - first);
}

bool chart_point(const cad::CadGeometry& geometry, int64_t use, double parameter, double interior,
                 cad::EvaluationWorkspace& workspace, std::array<double, 2>& uv) {
  return geometry.jets_in_span(geometry.pcurve_node(use), parameter, interior, 0, uv.data(),
                               workspace) &&
         std::isfinite(uv[0]) && std::isfinite(uv[1]);
}
bool chart_point(const cad::CadGeometry& geometry, int64_t use, double parameter,
                 cad::EvaluationWorkspace& workspace, std::array<double, 2>& uv) {
  return geometry.jets(geometry.pcurve_node(use), &parameter, 0, uv.data(), workspace) &&
         std::isfinite(uv[0]) && std::isfinite(uv[1]);
}

uint64_t ulp_gap(double a, double b) {
  const auto ordered = [](double value) {
    const uint64_t bits = std::bit_cast<uint64_t>(value);
    constexpr uint64_t sign = uint64_t{1} << 63;
    return bits & sign ? ~bits : bits | sign;
  };
  if (a == b) return 0;
  const uint64_t x = ordered(a), y = ordered(b);
  return x > y ? x - y : y - x;
}

// Floating point proposes the integer; expansion arithmetic alone decides
// whether the exact difference is a nonzero integer number of periods.
int exact_turn(double first, double last, double period, int64_t& turns) {
  const double ratio = (last - first) / period;
  if (!std::isfinite(ratio) || std::abs(ratio) > 0x1p52) return -1;
  const double candidate = std::nearbyint(ratio);
  if (candidate == 0.0) return 0;
  if (!(Expansion::difference(last, first) - Expansion::product(candidate, period)).is_zero())
    return 0;
  turns = static_cast<int64_t>(candidate);
  return 1;
}

int32_t check_loop_closure(const phx_mc_cad_model& model, int32_t face, int32_t loop,
                           const std::array<double, 2>& first, const std::array<double, 2>& last,
                           CadFaceMesh& result) {
  for (int axis = 0; axis < 2; ++axis) {
    const double period = model.surface_periods[2 * face + axis];
    if (!(period > 0.0) || first[axis] == last[axis]) continue;
    int64_t turns = 0;
    const int decision = exact_turn(first[axis], last[axis], period, turns);
    if (decision != 0) {
      result.failure = {
          face,
          loop,
          -1,
          axis,
          decision > 0 ? PHX_MC_CAD_FACE_PERIODIC_WRAP : PHX_MC_CAD_FACE_SHIFT_UNREPRESENTABLE,
          turns,
          0.0,
          -1,
          0,
          0,
          0,
          -1,
          -1,
          {},
          {},
          {}};
      return PHX_MC_UNRESOLVED;
    }
    ++result.periodic_corner_gaps;
    result.max_periodic_corner_gap_ulps =
        std::max(result.max_periodic_corner_gap_ulps, ulp_gap(first[axis], last[axis]));
  }
  return PHX_MC_OK;
}

// One endpoint value is chosen for each consecutive use occurrence: the end
// of the preceding use, except at the loop closure where the first start wins.
int32_t make_boundary(const cad::CadGeometry& geometry, const CadCurveDiscretization& curves,
                      int32_t face, cad::EvaluationWorkspace& workspace, FaceBoundary& boundary,
                      CadFaceMesh& result) {
  const auto& model = geometry.model();
  for (int64_t loop = 0; loop < model.loop_count; ++loop) {
    if (model.loop_surfaces[loop] != face) continue;
    const int64_t first_use = model.loop_use_offsets[loop];
    const int64_t last_use = model.loop_use_offsets[loop + 1];
    if (first_use == last_use) return PHX_MC_INVALID_INPUT;
    std::vector<int32_t> rows;
    std::array<double, 2> first_uv{}, previous_uv{};
    int32_t previous_corner = -1;
    for (int64_t use = first_use; use < last_use; ++use) {
      const bool pole = model.use_kinds[use] == 1;
      if (!pole && model.use_kinds[use] != 0) return PHX_MC_INVALID_INPUT;
      const int32_t entity = model.use_entities[use];
      if (entity < 0 || (pole ? entity >= model.corner_count : entity >= model.curve_count))
        return PHX_MC_INVALID_INPUT;
      const int64_t begin = pole ? 0 : curves.offsets[entity];
      const int64_t count = pole ? 9 : curves.offsets[entity + 1] - begin;
      const bool forward = model.use_senses[use] > 0;
      const int32_t start_corner =
          pole ? entity : model.curve_corners[2 * entity + (forward ? 0 : 1)];
      const int32_t end_corner =
          pole ? entity : model.curve_corners[2 * entity + (forward ? 1 : 0)];
      if (pole)
        boundary.poles.push_back(
            {use, static_cast<int32_t>(boundary.vertices.size()), static_cast<int32_t>(count - 1)});
      if (use != first_use && start_corner != previous_corner) return PHX_MC_INVALID_INPUT;
      std::array<Expansion, 2> shift;
      std::array<double, 2> previous_raw{};
      for (int64_t j = 0; j <= count - 1; ++j) {
        const int64_t index = forward ? j : count - 1 - j;
        const double s =
            pole ? static_cast<double>(index) / (count - 1) : curves.parameters[begin + index];
        const double parameter = use_parameter(model, use, s);
        const int64_t adjacent =
            j == count - 1 ? (forward ? index - 1 : index + 1) : (forward ? index + 1 : index - 1);
        const double adjacent_s = pole ? static_cast<double>(adjacent) / (count - 1)
                                       : curves.parameters[begin + adjacent];
        const double adjacent_parameter = use_parameter(model, use, adjacent_s);
        const double interior = std::midpoint(parameter, adjacent_parameter);
        std::array<double, 2> uv;
        if (!chart_point(geometry, use, parameter, interior, workspace, uv))
          return PHX_MC_INVALID_INPUT;
        if (j > 0 && j < count - 1) {
          for (int axis = 0; axis < 2; ++axis) {
            const double period = model.surface_periods[2 * face + axis];
            if (!(period > 0.0) || uv[axis] == previous_raw[axis]) continue;
            int64_t turns = 0;
            const int decision = exact_turn(previous_raw[axis], uv[axis], period, turns);
            if (decision != 1) {
              result.failure = {face,
                                static_cast<int32_t>(loop),
                                static_cast<int32_t>(use),
                                axis,
                                decision < 0 ? PHX_MC_CAD_FACE_SHIFT_UNREPRESENTABLE
                                             : PHX_MC_CAD_FACE_SHEET_MISMATCH,
                                turns,
                                parameter,
                                -1,
                                0,
                                0,
                                0,
                                -1,
                                -1,
                                {},
                                {},
                                {}};
              return PHX_MC_UNRESOLVED;
            }
            shift[axis] = shift[axis] - Expansion::product(static_cast<double>(turns), period);
          }
        }
        for (int axis = 0; axis < 2; ++axis) {
          const Expansion exact = Expansion(uv[axis]) + shift[axis];
          const double shifted = exact.estimate();
          if (!std::isfinite(shifted) || !(exact - Expansion(shifted)).is_zero()) {
            result.failure = {face,
                              static_cast<int32_t>(loop),
                              static_cast<int32_t>(use),
                              axis,
                              PHX_MC_CAD_FACE_SHIFT_UNREPRESENTABLE,
                              0,
                              parameter,
                              -1,
                              0,
                              0,
                              0,
                              -1,
                              -1,
                              {},
                              {},
                              {}};
            return PHX_MC_UNRESOLVED;
          }
          uv[axis] = shifted;
        }
        if (j < count - 1 &&
            !chart_point(geometry, use, adjacent_parameter, interior, workspace, previous_raw))
          return PHX_MC_INVALID_INPUT;
        if (j == 0 && use == first_use) first_uv = uv;
        if (j == 0 && use != first_use) uv = previous_uv;
        if (j == count - 1) {
          previous_uv = uv;
          previous_corner = end_corner;
          continue;
        }
        const int32_t dimension = (pole || j == 0) ? 0 : 1;
        const int32_t classification = dimension == 0 ? start_corner : entity;
        rows.push_back(static_cast<int32_t>(boundary.vertices.size()));
        boundary.vertices.push_back({uv, dimension, classification, static_cast<int32_t>(index)});
        const int64_t next_index = forward ? index + 1 : index - 1;
        const double next_s = pole ? static_cast<double>(next_index) / (count - 1)
                                   : curves.parameters[begin + next_index];
        boundary.edges.push_back(
            {{rows.back(), -1}, static_cast<int32_t>(use), pole ? -1 : entity, {s, next_s}});
      }
    }
    if (previous_corner != boundary.vertices[rows.front()].entity) return PHX_MC_INVALID_INPUT;
    const int32_t closure =
        check_loop_closure(model, face, static_cast<int32_t>(loop), first_uv, previous_uv, result);
    if (closure != PHX_MC_OK) return closure;
    for (std::size_t j = 0; j < rows.size(); ++j) {
      boundary.segments.push_back(rows[j]);
      boundary.segments.push_back(rows[(j + 1) % rows.size()]);
      boundary.edges[rows[j]].vertices[1] = rows[(j + 1) % rows.size()];
    }
    boundary.loops.push_back(std::move(rows));
  }
  return boundary.loops.empty() ? PHX_MC_INVALID_INPUT : PHX_MC_OK;
}

// Size grows at most this much per unit distance away from the boundary.
constexpr double kBoundaryGrading = 0.3;

struct BoundarySample {
  std::array<double, 3> xyz;
  double spacing;
};

// A fixed boundary chord between consecutive loop samples.
struct BoundaryChord {
  std::array<double, 3> a;
  std::array<double, 3> b;
  double length;
  // The chart chord's lens: the face's chart arc at the middle of the curve
  // segment vs the chart chord's middle, mapped (0 off a curve).
  double lens;
};

// Precomputed chord leaf stored contiguously in BVH leaf order.
struct ChordLeaf {
  std::array<double, 3> a;
  std::array<double, 3> ab;
  double norm;
  double length;
  double lens;
};

struct BoundaryNode {
  std::array<double, 3> low;
  std::array<double, 3> high;
  double spacing;  // Sample tree: minimum spacing; chord tree: maximum length.
  int32_t begin;
  int32_t end;
  int32_t left;
  int32_t right;
};

struct PoleZone {
  int axis;
  double origin;
  double direction;
  double width;
  double spacing;
  // A pole's first band takes no kernel point (the fan owns it); a trim
  // line's band is the kernel's where the ring chain leaves it open (at a
  // seam, whose vertices need not lie on a ring).
  bool pole;
};

struct FaceMetric {
  const cad::CadGeometry* geometry;
  int32_t face;
  double size;
  double tolerance;
  double theta;
  double scale_u;
  double scale_v;
  cad::EvaluationWorkspace workspace;
  std::vector<BoundarySample> boundary;
  std::vector<int32_t> boundary_order;
  std::vector<BoundaryNode> boundary_tree;
  std::vector<BoundaryChord> chords;
  std::vector<int32_t> chord_order;
  std::vector<BoundaryNode> chord_tree;
  std::vector<PoleZone> poles;
  std::vector<std::array<double, 2>>* metric_points;
  // Input boundary charts with their classified corner/curve positions, sorted
  // by chart, so the position hook agrees with assembly bit for bit.
  std::vector<std::pair<std::array<double, 2>, std::array<double, 3>>> boundary_positions;
  std::vector<std::array<double, 5>>* position_calls;
  // Solid route: pole rings follow the graded base size (seed_poles).
  bool graded_pole_rings = false;
  // Solid route: the proximity size field (null: none).
  const cad::ProximityField* proximity = nullptr;
  // Sphere chart faces with a pole whose chords span a whole turn: the
  // pole sides sigma (+1 north, -1 south) of V3's pole regions and the
  // chart (pole_boundary_split); empty otherwise.
  std::vector<double> cap_sigmas = {};
  SphereChart cap_chart = {};
  // The moves keep pole_boundary_overruns (smooth); set for a face meshed
  // again with the kernel's pole-boundary splits.
  bool pole_guard = false;
  // Contiguous BVH leaves, chord-lens summary, and constant planar frame.
  std::vector<BoundarySample> boundary_sorted = {};
  std::vector<ChordLeaf> chords_sorted = {};
  double max_chord_lens = 0.0;
  bool is_plane = false;
  std::array<double, 3> plane_origin = {};
  std::array<double, 3> plane_e1 = {};
  std::array<double, 3> plane_e2 = {};
  cad::SurfaceDifferential plane_differential = {};
};

bool surface_jet(FaceMetric& context, const double uv[2], double* jet) {
  return context.geometry->jets(context.geometry->surface_node(context.face), uv, 2, jet,
                                context.workspace);
}

int32_t build_boundary_tree(FaceMetric& context, int32_t begin, int32_t end) {
  const int32_t index = static_cast<int32_t>(context.boundary_tree.size());
  const double inf = std::numeric_limits<double>::infinity();
  BoundaryNode node{{inf, inf, inf}, {-inf, -inf, -inf}, inf, begin, end, -1, -1};
  for (int32_t i = begin; i < end; ++i) {
    const auto& sample = context.boundary[context.boundary_order[i]];
    node.spacing = std::min(node.spacing, sample.spacing);
    for (int k = 0; k < 3; ++k) {
      node.low[k] = std::min(node.low[k], sample.xyz[k]);
      node.high[k] = std::max(node.high[k], sample.xyz[k]);
    }
  }
  context.boundary_tree.push_back(node);
  if (end - begin > 8) {
    int axis = 0;
    for (int k = 1; k < 3; ++k)
      if (node.high[k] - node.low[k] > node.high[axis] - node.low[axis]) axis = k;
    const int32_t middle = begin + (end - begin) / 2;
    std::nth_element(
        context.boundary_order.begin() + begin, context.boundary_order.begin() + middle,
        context.boundary_order.begin() + end, [&](int32_t a, int32_t b) {
          const double x = context.boundary[a].xyz[axis], y = context.boundary[b].xyz[axis];
          return x != y ? x < y : a < b;
        });
    const int32_t left = build_boundary_tree(context, begin, middle);
    const int32_t right = build_boundary_tree(context, middle, end);
    context.boundary_tree[index].left = left;
    context.boundary_tree[index].right = right;
  }
  return index;
}

void finalize_boundary_tree(FaceMetric& context) {
  context.boundary_tree.clear();
  context.boundary_sorted.clear();
  if (context.boundary_order.empty()) return;
  build_boundary_tree(context, 0, static_cast<int32_t>(context.boundary_order.size()));
  context.boundary_sorted.resize(context.boundary_order.size());
  for (std::size_t i = 0; i < context.boundary_order.size(); ++i)
    context.boundary_sorted[i] =
        context.boundary[static_cast<std::size_t>(context.boundary_order[i])];
}

inline double box_distance_squared(const BoundaryNode& node, const double* point) noexcept {
  const double dx = std::max({node.low[0] - point[0], 0.0, point[0] - node.high[0]});
  const double dy = std::max({node.low[1] - point[1], 0.0, point[1] - node.high[1]});
  const double dz = std::max({node.low[2] - point[2], 0.0, point[2] - node.high[2]});
  return dx * dx + dy * dy + dz * dz;
}

void grade_boundary(const FaceMetric& context, const double* point, double& h) {
  const BoundaryNode* nodes = context.boundary_tree.data();
  const BoundarySample* samples = context.boundary_sorted.data();
  constexpr double kInvGrading = 1.0 / kBoundaryGrading;
  constexpr double kSafeUpper = 1.0 + 1e-13;
  struct Frame {
    int32_t index;
    double bound;
  };
  if (nodes[0].spacing >= h) return;
  const double root_d2 = box_distance_squared(nodes[0], point);
  const double root_slack = (h - nodes[0].spacing) * kInvGrading;
  if (root_d2 >= root_slack * root_slack * kSafeUpper) return;
  const double root_bound = nodes[0].spacing + kBoundaryGrading * std::sqrt(root_d2);
  if (root_bound >= h) return;

  Frame stack[64];
  int top = 0;
  stack[top++] = {0, root_bound};
  while (top > 0) {
    const Frame frame = stack[--top];
    if (frame.bound >= h) continue;
    const BoundaryNode& node = nodes[frame.index];
    if (node.left >= 0) {
      const BoundaryNode& left_node = nodes[node.left];
      const BoundaryNode& right_node = nodes[node.right];
      double left_bound = std::numeric_limits<double>::infinity();
      if (left_node.spacing < h) {
        const double d2 = box_distance_squared(left_node, point);
        const double slack = (h - left_node.spacing) * kInvGrading;
        if (d2 < slack * slack * kSafeUpper)
          left_bound = left_node.spacing + kBoundaryGrading * std::sqrt(d2);
      }
      double right_bound = std::numeric_limits<double>::infinity();
      if (right_node.spacing < h) {
        const double d2 = box_distance_squared(right_node, point);
        const double slack = (h - right_node.spacing) * kInvGrading;
        if (d2 < slack * slack * kSafeUpper)
          right_bound = right_node.spacing + kBoundaryGrading * std::sqrt(d2);
      }
      // Push farther child first so the tighter lower bound pops and prunes it.
      if (left_bound <= right_bound) {
        if (right_bound < h) stack[top++] = {node.right, right_bound};
        if (left_bound < h) stack[top++] = {node.left, left_bound};
      } else {
        if (left_bound < h) stack[top++] = {node.left, left_bound};
        if (right_bound < h) stack[top++] = {node.right, right_bound};
      }
      continue;
    }
    for (int32_t i = node.begin; i < node.end; ++i) {
      const BoundarySample& sample = samples[i];
      if (sample.spacing >= h) continue;
      const double dx = point[0] - sample.xyz[0];
      const double dy = point[1] - sample.xyz[1];
      const double dz = point[2] - sample.xyz[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      const double slack = (h - sample.spacing) * kInvGrading;
      if (d2 >= slack * slack * kSafeUpper) continue;
      h = std::min(h, sample.spacing + kBoundaryGrading * std::sqrt(d2));
    }
  }
}

int32_t build_chord_tree(FaceMetric& context, int32_t begin, int32_t end) {
  const int32_t index = static_cast<int32_t>(context.chord_tree.size());
  const double inf = std::numeric_limits<double>::infinity();
  BoundaryNode node{{inf, inf, inf}, {-inf, -inf, -inf}, 0.0, begin, end, -1, -1};
  for (int32_t i = begin; i < end; ++i) {
    const auto& chord = context.chords[context.chord_order[i]];
    node.spacing = std::max(node.spacing, chord.length);
    for (int k = 0; k < 3; ++k) {
      node.low[k] = std::min({node.low[k], chord.a[k], chord.b[k]});
      node.high[k] = std::max({node.high[k], chord.a[k], chord.b[k]});
    }
  }
  context.chord_tree.push_back(node);
  if (end - begin > 8) {
    int axis = 0;
    for (int k = 1; k < 3; ++k)
      if (node.high[k] - node.low[k] > node.high[axis] - node.low[axis]) axis = k;
    const int32_t middle = begin + (end - begin) / 2;
    std::nth_element(context.chord_order.begin() + begin, context.chord_order.begin() + middle,
                     context.chord_order.begin() + end, [&](int32_t a, int32_t b) {
                       const auto& p = context.chords[a];
                       const auto& q = context.chords[b];
                       const double x = p.a[axis] + p.b[axis], y = q.a[axis] + q.b[axis];
                       return x != y ? x < y : a < b;
                     });
    const int32_t left = build_chord_tree(context, begin, middle);
    const int32_t right = build_chord_tree(context, middle, end);
    context.chord_tree[index].left = left;
    context.chord_tree[index].right = right;
  }
  return index;
}

void finalize_chord_tree(FaceMetric& context) {
  context.chord_tree.clear();
  context.chords_sorted.clear();
  context.max_chord_lens = 0.0;
  if (context.chord_order.empty()) return;
  build_chord_tree(context, 0, static_cast<int32_t>(context.chord_order.size()));
  context.chords_sorted.resize(context.chord_order.size());
  for (std::size_t i = 0; i < context.chord_order.size(); ++i) {
    const BoundaryChord& chord = context.chords[static_cast<std::size_t>(context.chord_order[i])];
    const std::array<double, 3> ab{chord.b[0] - chord.a[0], chord.b[1] - chord.a[1],
                                   chord.b[2] - chord.a[2]};
    const double norm = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    context.chords_sorted[i] = {chord.a, ab, norm, chord.length, chord.lens};
    context.max_chord_lens = std::max(context.max_chord_lens, chord.lens);
  }
}

struct ChordSearch {
  double distance;
  const ChordLeaf* nearest = nullptr;
};

// Finds the nearest fixed chord within initial `search.distance` (strict),
// breaking equal-distance ties toward the longer chord. Visits the closer BVH
// child first and avoids sqrt on chords outside the current squared radius.
void chord_distance_single(const FaceMetric& context, const double* point, ChordSearch& search) {
  const BoundaryNode* nodes = context.chord_tree.data();
  const ChordLeaf* chords = context.chords_sorted.data();
  constexpr double kSafeUpper = 1.0 + 1e-13;
  double best = search.distance;
  double best2 = best * best * kSafeUpper;
  const double root_d2 = box_distance_squared(nodes[0], point);
  if (root_d2 > best2) return;

  struct Frame {
    int32_t index;
    double d2;
  };
  Frame stack[64];
  int top = 0;
  stack[top++] = {0, root_d2};
  while (top > 0) {
    const Frame frame = stack[--top];
    if (frame.d2 > best2) continue;
    const BoundaryNode& node = nodes[frame.index];
    if (node.left >= 0) {
      const double ld2 = box_distance_squared(nodes[node.left], point);
      const double rd2 = box_distance_squared(nodes[node.right], point);
      if (ld2 <= rd2) {
        if (rd2 <= best2) stack[top++] = {node.right, rd2};
        if (ld2 <= best2) stack[top++] = {node.left, ld2};
      } else {
        if (ld2 <= best2) stack[top++] = {node.left, ld2};
        if (rd2 <= best2) stack[top++] = {node.right, rd2};
      }
      continue;
    }
    for (int32_t i = node.begin; i < node.end; ++i) {
      const ChordLeaf& chord = chords[i];
      const double ap0 = point[0] - chord.a[0];
      const double ap1 = point[1] - chord.a[1];
      const double ap2 = point[2] - chord.a[2];
      const double dot = chord.ab[0] * ap0 + chord.ab[1] * ap1 + chord.ab[2] * ap2;
      const double t = std::clamp(dot / chord.norm, 0.0, 1.0);
      const double e0 = ap0 - t * chord.ab[0];
      const double e1 = ap1 - t * chord.ab[1];
      const double e2 = ap2 - t * chord.ab[2];
      const double distance2 = e0 * e0 + e1 * e1 + e2 * e2;
      if (distance2 > best2) continue;
      const double distance = std::sqrt(distance2);
      if (distance < best) {
        best = distance;
        best2 = best * best * kSafeUpper;
        search.nearest = &chord;
        search.distance = distance;
      } else if (distance == best && search.nearest && chord.length > search.nearest->length) {
        search.nearest = &chord;
      }
    }
  }
}

// Isotropic base size at a face point: the request h, graded from the
// boundary samples and floored on the nearest fixed chord. Grading from the
// nearby sample spacing asks for small triangles around a short boundary
// segment, but a neighboring long chord is fixed: every triangle on it has
// circumradius >= L/2 and no vertex may enter its diametral disk, so a size
// below L there cannot be met. The floor L - g d comes from the chord nearest
// the point only (the one a triangle there stands on, at its centroid): a
// floor taken from every chord lifted the size over a short lens-limited
// chord beside a longer one, and the kernel accepted the stretched triangle
// on it (measured: a 35.4 deg apex on a 0.35 h chord at h = 0.02286). It
// overrides the grading, never the request or the curvature sizes.
// A proximity control scoping the face lowers the request to its size at the
// point first (cad_proximity.hpp); grading and the chord floor then apply to
// that local request.
struct GradedSize {
  double size;
  double ungraded;
};

GradedSize graded_size(const FaceMetric& context, const double* jet) {
  double h = context.size;
  if (context.proximity) h = std::min(h, context.proximity->size(context.face, jet));
  const double ungraded = h;
  if (!context.boundary_tree.empty()) grade_boundary(context, jet, h);
  return {h, ungraded};
}

double chord_floor(double h, double ungraded, const ChordSearch& search) {
  return search.nearest ? std::max(h, std::min(ungraded, search.nearest->length -
                                                             kBoundaryGrading * search.distance))
                        : h;
}

double base_size(const FaceMetric& context, const double* jet) {
  const auto [h, ungraded] = graded_size(context, jet);
  if (context.chord_tree.empty() || !(context.chord_tree[0].spacing > h)) return h;
  // A chord farther than (L_max - h) / g cannot raise h.
  ChordSearch search{(context.chord_tree[0].spacing - h) / kBoundaryGrading, nullptr};
  chord_distance_single(context, jet, search);
  return chord_floor(h, ungraded, search);
}

// The fraction of tol a face point's triangles get: the boundary layer's
// theta - lens / tol next to a curve chord (the nearest chord's own lens,
// at most kLensShare theta tol, takes the rest; cad_faces.hpp), theta away
// from it. The curvature size sqrt(4 theta' tol / |k|max) is the layer's
// s_l within s_l of a chord (which holds the centroid and circumcenter of a
// triangle on it) and grows from there at the boundary grading's rate up to
// theta's s_f: a stepped size left triangles across the step whose split
// points were all too close (measured: a proximity refusal on the quadric
// at h = 0.04925). The search stops at the smallest layer's reach.
double local_theta(const FaceMetric& context, double kappa, double outer,
                   const ChordSearch& search) {
  const ChordLeaf* nearest = search.nearest;
  if (!nearest || !(nearest->lens > 0.0)) return context.theta;
  const double layer =
      context.theta - std::min(nearest->lens / context.tolerance, kLensShare * context.theta);
  const double inner = std::sqrt(4.0 * layer * context.tolerance / kappa);
  const double size = inner + kBoundaryGrading * std::max(0.0, search.distance - inner);
  return size >= outer ? context.theta : context.theta * (size * size) / (outer * outer);
}

struct MetricSizes {
  double size;
  double theta;
};

MetricSizes metric_sizes(const FaceMetric& context, const double* jet,
                         const cad::SurfaceDifferential& differential) {
  const auto [h, ungraded] = graded_size(context, jet);
  if (context.chord_tree.empty()) return {h, context.theta};
  const double length = context.chord_tree[0].spacing;
  const double kappa =
      std::max(std::abs(differential.curvatures[0]), std::abs(differential.curvatures[1]));
  const bool needs_floor = length > h;
  const bool needs_theta = kappa > 0.0 && context.max_chord_lens > 0.0;
  if (!needs_theta) {
    if (!needs_floor) return {h, context.theta};
    ChordSearch search{(length - h) / kBoundaryGrading, nullptr};
    chord_distance_single(context, jet, search);
    return {chord_floor(h, ungraded, search), context.theta};
  }
  const double outer = std::sqrt(4.0 * context.theta * context.tolerance / kappa);
  const double smallest = std::sqrt(1.0 - kLensShare) * outer;
  const double reach = smallest + (outer - smallest) / kBoundaryGrading;
  if (!needs_floor) {
    ChordSearch search{reach, nullptr};
    chord_distance_single(context, jet, search);
    return {h, local_theta(context, kappa, outer, search)};
  }
  const double floor_reach = (length - h) / kBoundaryGrading;
  ChordSearch search{std::max(floor_reach, reach), nullptr};
  chord_distance_single(context, jet, search);
  const ChordSearch floor_result =
      search.nearest && search.distance < floor_reach ? search : ChordSearch{floor_reach, nullptr};
  const ChordSearch theta_result =
      search.nearest && search.distance < reach ? search : ChordSearch{reach, nullptr};
  return {chord_floor(h, ungraded, floor_result), local_theta(context, kappa, outer, theta_result)};
}

CadMetric2D face_metric(const double chart[2], void* opaque) {
  auto& context = *static_cast<FaceMetric*>(opaque);
  const double uv[2] = {chart[0] / context.scale_u, chart[1] / context.scale_v};
  if (context.metric_points) context.metric_points->push_back({uv[0], uv[1]});
  double m[3];
  if (context.is_plane && std::isfinite(uv[0]) && std::isfinite(uv[1])) {
    const double xyz[3] = {
        context.plane_origin[0] + uv[0] * context.plane_e1[0] + uv[1] * context.plane_e2[0],
        context.plane_origin[1] + uv[0] * context.plane_e1[1] + uv[1] * context.plane_e2[1],
        context.plane_origin[2] + uv[0] * context.plane_e1[2] + uv[1] * context.plane_e2[2]};
    const auto [h, theta] = metric_sizes(context, xyz, context.plane_differential);
    cad::fidelity_metric(context.plane_differential, h, theta, context.tolerance, m, nullptr);
  } else {
    double jet[18];
    cad::SurfaceDifferential differential;
    if (!surface_jet(context, uv, jet) || !cad::surface_differential(jet, differential)) {
      const double invalid = std::numeric_limits<double>::quiet_NaN();
      return {invalid, invalid, invalid};
    }
    // Fidelity: the isotropic size intersected with the request's curvature
    // tensor (cad::fidelity_metric), at the boundary layer's share near a
    // curve.
    const auto [h, theta] = metric_sizes(context, jet, differential);
    cad::fidelity_metric(differential, h, theta, context.tolerance, m, nullptr);
  }
  return {m[0] / (context.scale_u * context.scale_u), m[1] / (context.scale_u * context.scale_v),
          m[2] / (context.scale_v * context.scale_v)};
}

// The face metric at a vertex as a row-major 3D tensor for the face stage's
// flips: lambda_2 along the k_2 principal direction, lambda_1 across it
// (normal included). False where the fidelity term does not bind (the flips
// then stay the plain 3D Delaunay test) or the jet is degenerate.
bool vertex_metric(FaceMetric& context, const double chart[2], double tensor[9]) {
  const double uv[2] = {chart[0] / context.scale_u, chart[1] / context.scale_v};
  double jet[18];
  cad::SurfaceDifferential differential;
  if (!surface_jet(context, uv, jet) || !cad::surface_differential(jet, differential)) return false;
  double m[3], lambda[2];
  const auto [h, theta] = metric_sizes(context, jet, differential);
  cad::fidelity_metric(differential, h, theta, context.tolerance, m, lambda);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      tensor[3 * i + j] = i == j ? lambda[0] : 0.0;
  const double base = 1.0 / (h * h);
  if (lambda[0] == lambda[1]) return lambda[0] != base;
  // Eigenvector of W = I^-1 II for k_2: a column of W - k_1 Id (the range of
  // the spectral projector), the longer one for conditioning.
  const double* I = differential.first_form;
  const double* II = differential.second_form;
  const double determinant = I[0] * I[2] - I[1] * I[1];
  const double a = (I[2] * II[0] - I[1] * II[1]) / determinant;
  const double b = (I[2] * II[1] - I[1] * II[2]) / determinant;
  const double c = (I[0] * II[1] - I[1] * II[0]) / determinant;
  const double d = (I[0] * II[2] - I[1] * II[1]) / determinant;
  const double k1 = differential.curvatures[0];
  double direction[2] = {a - k1, c};
  if (std::hypot(b, d - k1) > std::hypot(direction[0], direction[1])) {
    direction[0] = b;
    direction[1] = d - k1;
  }
  double e[3];
  for (int i = 0; i < 3; ++i)
    e[i] = jet[3 + i] * direction[0] + jet[6 + i] * direction[1];
  const double length = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
  if (!(length > 0.0) || !std::isfinite(length)) return false;
  for (double& x : e)
    x /= length;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      tensor[3 * i + j] += (lambda[1] - lambda[0]) * e[i] * e[j];
  return true;
}

// Chart-to-physical position of a face vertex: the classified position at an
// input boundary chart, otherwise the face's order-0 evaluation. Every final
// face position is produced here, so the kernel's 3D guards see the points
// that assembly emits.
int32_t face_position(void* opaque, const double chart[2], double xyz[3]) {
  auto& context = *static_cast<FaceMetric*>(opaque);
  const std::array<double, 2> key{chart[0], chart[1]};
  const auto found = std::lower_bound(
      context.boundary_positions.begin(), context.boundary_positions.end(), key,
      [](const auto& entry, const std::array<double, 2>& value) { return entry.first < value; });
  const double uv[2] = {chart[0] / context.scale_u, chart[1] / context.scale_v};
  if (found != context.boundary_positions.end() && found->first == key) {
    std::copy(found->second.begin(), found->second.end(), xyz);
  } else if (!context.geometry->jets(context.geometry->surface_node(context.face), uv, 0, xyz,
                                     context.workspace)) {
    return 0;
  }
  if (context.position_calls)
    context.position_calls->push_back({uv[0], uv[1], xyz[0], xyz[1], xyz[2]});
  return 1;
}

// Fast position evaluation for strictly interior vertices during smoothing
// (never equal to a classified boundary chart point).
int32_t interior_position(FaceMetric& context, const double chart[2], double xyz[3]) {
  if (context.position_calls) return face_position(&context, chart, xyz);
  const double uv[2] = {chart[0] / context.scale_u, chart[1] / context.scale_v};
  if (context.is_plane) {
    if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) return 0;
    xyz[0] = context.plane_origin[0] + uv[0] * context.plane_e1[0] + uv[1] * context.plane_e2[0];
    xyz[1] = context.plane_origin[1] + uv[0] * context.plane_e1[1] + uv[1] * context.plane_e2[1];
    xyz[2] = context.plane_origin[2] + uv[0] * context.plane_e1[2] + uv[1] * context.plane_e2[2];
    return 1;
  }
  return context.geometry->jets(context.geometry->surface_node(context.face), uv, 0, xyz,
                                context.workspace)
             ? 1
             : 0;
}

int loop_orientation(const FaceBoundary& boundary, const std::vector<int32_t>& loop) {
  std::size_t left = 0;
  for (std::size_t i = 1; i < loop.size(); ++i) {
    if (boundary.vertices[loop[i]].uv < boundary.vertices[loop[left]].uv) left = i;
  }
  const auto& p = boundary.vertices[loop[left]].uv;
  for (std::size_t before = 1; before < loop.size(); ++before) {
    const auto& a = boundary.vertices[loop[(left + loop.size() - before) % loop.size()]].uv;
    for (std::size_t after = 1; after < loop.size(); ++after) {
      const auto& b = boundary.vertices[loop[(left + after) % loop.size()]].uv;
      const int sign = orient2d(a.data(), p.data(), b.data());
      if (sign != 0) return sign;
    }
  }
  return 0;
}

bool contains(const FaceBoundary& boundary, const std::vector<int32_t>& loop,
              const std::array<double, 2>& p) {
  bool inside = false;
  for (std::size_t i = 0; i < loop.size(); ++i) {
    const auto& a = boundary.vertices[loop[i]].uv;
    const auto& b = boundary.vertices[loop[(i + 1) % loop.size()]].uv;
    const int side = orient2d(a.data(), b.data(), p.data());
    if (side == 0 && p[0] >= std::min(a[0], b[0]) && p[0] <= std::max(a[0], b[0]) &&
        p[1] >= std::min(a[1], b[1]) && p[1] <= std::max(a[1], b[1]))
      return false;
    if ((a[1] <= p[1] && p[1] < b[1] && side > 0) || (b[1] <= p[1] && p[1] < a[1] && side < 0))
      inside = !inside;
  }
  return inside;
}

bool hole_seed(const FaceBoundary& boundary, const std::vector<int32_t>& loop,
               std::array<double, 2>& seed) {
  const int orientation = loop_orientation(boundary, loop);
  if (orientation == 0) return false;
  for (std::size_t i = 0; i < loop.size(); ++i) {
    const auto& a = boundary.vertices[loop[(i + loop.size() - 1) % loop.size()]].uv;
    const auto& b = boundary.vertices[loop[i]].uv;
    const auto& c = boundary.vertices[loop[(i + 1) % loop.size()]].uv;
    if (orientation * orient2d(a.data(), b.data(), c.data()) <= 0) continue;
    for (double fraction = 0.25; fraction > 1.0e-15; fraction *= 0.5) {
      seed = {b[0] + fraction * ((a[0] - b[0]) + (c[0] - b[0])),
              b[1] + fraction * ((a[1] - b[1]) + (c[1] - b[1]))};
      if (contains(boundary, loop, seed)) return true;
    }
  }
  return false;
}

bool evaluate_position(const cad::CadGeometry& geometry, int32_t face,
                       const std::array<double, 2>& uv, cad::EvaluationWorkspace& workspace,
                       std::array<double, 3>& point) {
  return geometry.jets(geometry.surface_node(face), uv.data(), 0, point.data(), workspace);
}

bool classified_position(const cad::CadGeometry& geometry, const CadCurveDiscretization& curves,
                         int32_t face, const CadFaceVertex& vertex,
                         cad::EvaluationWorkspace& workspace, std::array<double, 3>& point) {
  const auto& model = geometry.model();
  if (vertex.dimension == 0) {
    if (vertex.entity < 0 || vertex.entity >= model.corner_count) return false;
    std::copy_n(model.corner_points + 3 * vertex.entity, 3, point.begin());
    return true;
  }
  if (vertex.dimension == 1) {
    const int32_t curve = vertex.entity;
    const double s = curves.parameters[curves.offsets[curve] + vertex.curve_index];
    const double first = model.curve_ranges[2 * curve];
    const double last = model.curve_ranges[2 * curve + 1];
    const double parameter = s == 0.0 ? first : s == 1.0 ? last : first + s * (last - first);
    return geometry.jets(geometry.curve_node(curve), &parameter, 0, point.data(), workspace);
  }
  return evaluate_position(geometry, face, vertex.uv, workspace, point);
}

double distance(const std::array<double, 3>& a, const std::array<double, 3>& b) {
  return std::hypot(std::hypot(a[0] - b[0], a[1] - b[1]), a[2] - b[2]);
}

// The lens of boundary edge `edge` (its chart chord vs the face's chart arc
// at the middle of its curve segment, mapped; the quantity the curve stage
// bounds by kLensShare theta tol); 0 for a pole edge.
bool chord_lens(const cad::CadGeometry& geometry, const FaceBoundary& boundary, int32_t face,
                int32_t edge, cad::EvaluationWorkspace& workspace, double& lens) {
  const CadFaceEdge& e = boundary.edges[static_cast<std::size_t>(edge)];
  lens = 0.0;
  if (e.curve < 0) return true;
  const auto& a = boundary.vertices[static_cast<std::size_t>(e.vertices[0])].uv;
  const auto& b = boundary.vertices[static_cast<std::size_t>(e.vertices[1])].uv;
  std::array<double, 2> arc;
  const std::array<double, 2> chord{0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])};
  std::array<double, 3> x, y;
  if (!chart_point(
          geometry, e.use,
          use_parameter(geometry.model(), e.use, 0.5 * (e.parameters[0] + e.parameters[1])),
          workspace, arc) ||
      !evaluate_position(geometry, face, arc, workspace, x) ||
      !evaluate_position(geometry, face, chord, workspace, y))
    return false;
  lens = distance(x, y);
  return std::isfinite(lens);
}

int32_t prepare_metric(const cad::CadGeometry& geometry, const CadCurveDiscretization& curves,
                       int32_t face, const FaceBoundary& boundary, FaceMetric& metric) {
  std::array<double, 2> low = boundary.vertices.front().uv;
  std::array<double, 2> high = low;
  metric.boundary.resize(boundary.vertices.size());
  for (std::size_t i = 0; i < boundary.vertices.size(); ++i) {
    const auto& uv = boundary.vertices[i].uv;
    for (int axis = 0; axis < 2; ++axis) {
      low[axis] = std::min(low[axis], uv[axis]);
      high[axis] = std::max(high[axis], uv[axis]);
    }
    if (!classified_position(geometry, curves, face, boundary.vertices[i], metric.workspace,
                             metric.boundary[i].xyz))
      return PHX_MC_INVALID_INPUT;
    metric.boundary[i].spacing = std::numeric_limits<double>::infinity();
  }
  for (const auto& loop : boundary.loops) {
    for (std::size_t i = 0; i < loop.size(); ++i) {
      const int32_t a = loop[i], b = loop[(i + 1) % loop.size()];
      const double length = distance(metric.boundary[a].xyz, metric.boundary[b].xyz);
      if (!(length > 0.0)) {
        if (boundary.vertices[a].dimension == 0 && boundary.vertices[b].dimension == 0 &&
            boundary.vertices[a].entity == boundary.vertices[b].entity)
          continue;
        return PHX_MC_INVALID_INPUT;
      }
      metric.boundary[a].spacing = std::min(metric.boundary[a].spacing, length);
      metric.boundary[b].spacing = std::min(metric.boundary[b].spacing, length);
      double lens = 0.0;
      if (!chord_lens(geometry, boundary, face, a, metric.workspace, lens))
        return PHX_MC_INVALID_INPUT;
      metric.chords.push_back({metric.boundary[a].xyz, metric.boundary[b].xyz, length, lens});
    }
  }
  // A polar trim line's vertices (polar_trim_line) do not grade the face:
  // its chords take the chart-linear span (polar_trim_span), far below the
  // face's size in 3D where the chart is anisotropic, and the trim zone's
  // rings own the face beside it at the zone spacing (measured with them
  // grading: caps below 75-85 deg 1.6-2.4x the triangles, kernel points
  // between the band ring and the next ring refused by encroachment,
  // surface UNRESOLVED).
  std::vector<double> polar_lines;
  for (const double line : {low[1], high[1]}) {
    SphereChart chart;
    double direction = 0.0;
    if (polar_trim_line(geometry, face, line, metric.workspace, chart, direction))
      polar_lines.push_back(line);
  }
  metric.boundary_order.reserve(metric.boundary.size());
  for (std::size_t i = 0; i < metric.boundary.size(); ++i)
    if (std::isfinite(metric.boundary[i].spacing) &&
        std::find(polar_lines.begin(), polar_lines.end(), boundary.vertices[i].uv[1]) ==
            polar_lines.end())
      metric.boundary_order.push_back(static_cast<int32_t>(i));
  finalize_boundary_tree(metric);
  metric.chord_order.resize(metric.chords.size());
  for (std::size_t i = 0; i < metric.chords.size(); ++i)
    metric.chord_order[i] = static_cast<int32_t>(i);
  finalize_chord_tree(metric);
  const double center[2] = {low[0] + 0.5 * (high[0] - low[0]), low[1] + 0.5 * (high[1] - low[1])};
  double jet[18];
  cad::SurfaceDifferential differential;
  if (!surface_jet(metric, center, jet) || !cad::surface_differential(jet, differential))
    return PHX_MC_INVALID_INPUT;
  const cad::Node& surface_node = geometry.node(geometry.surface_node(face));
  if (surface_node.closed == cad::ClosedForm::kPlane) {
    metric.is_plane = true;
    std::copy_n(surface_node.closed_data, 3, metric.plane_origin.begin());
    std::copy_n(surface_node.closed_data + 3, 3, metric.plane_e1.begin());
    std::copy_n(surface_node.closed_data + 6, 3, metric.plane_e2.begin());
    metric.plane_differential = differential;
  }
  const double ratio = std::sqrt(differential.first_form[0] / differential.first_form[2]);
  const int exponent = static_cast<int>(std::nearbyint(std::log2(ratio)));
  if (exponent < -512 || exponent > 512) return PHX_MC_INVALID_INPUT;
  metric.scale_u = std::ldexp(1.0, exponent);
  metric.scale_v = 1.0;
  return PHX_MC_OK;
}

bool in_pole_zone(const FaceMetric& metric, const double uv[2]) {
  for (const PoleZone& zone : metric.poles) {
    const double distance = zone.direction * (uv[zone.axis] - zone.origin);
    if (distance >= 0.0 && distance <= zone.width) return true;
  }
  return false;
}

// The kernel leaves a triangle of fixed points alone inside a zone only: a
// sphere cap's pole and trim zones face each other on one axis, and the
// triangles from one's last ring to the other's (edges to 1.44 h at cap
// below 85 deg, h/r 0.6, theta 0.9) are no zone's construction.
int32_t in_fixed_zone(void* opaque, const double point[2]) {
  const auto& metric = *static_cast<FaceMetric*>(opaque);
  const double uv[2] = {point[0] / metric.scale_u, point[1] / metric.scale_v};
  return in_pole_zone(metric, uv) ? 1 : 0;
}

int32_t admit_face_point(void* opaque, const double point[2]) {
  const auto& metric = *static_cast<FaceMetric*>(opaque);
  const double uv[2] = {point[0] / metric.scale_u, point[1] / metric.scale_v};
  for (const PoleZone& zone : metric.poles) {
    const double distance = zone.direction * (uv[zone.axis] - zone.origin);
    if (zone.pole && distance >= 0.0 && distance <= zone.spacing) return 0;
  }
  return 1;
}

// max |cos v| and max |sin v| over v between v0 and v1.
void trig_maxima(double v0, double v1, double& cosine, double& sine) {
  const double lo = std::min(v0, v1), hi = std::max(v0, v1);
  const double pi = std::numbers::pi;
  cosine = std::max(std::abs(std::cos(lo)), std::abs(std::cos(hi)));
  sine = std::max(std::abs(std::sin(lo)), std::abs(std::sin(hi)));
  if (std::ceil(lo / pi) * pi <= hi) cosine = 1.0;
  if (std::ceil((lo - 0.5 * pi) / pi) * pi + 0.5 * pi <= hi) sine = 1.0;
}

// V3 associates a pole's rows in the pole chart (x, y) = rho (cos u, sin u),
// rho = pi/2 - sigma v, when a corner lies at sigma v >= kCapLatitude (or
// at the pole), the rest of the face in uv (PoleRegion,
// verify_cad_fidelity.cpp). An edge of such a row with both corners below
// the cap is shared with a uv row, and V3 charges both rows its seam lens
// (seam_lens_bound)
//   cap = max(A, B) + |D^2 S_xy| W^2 / 8,
// A the uv-straight edge's deviation from the mesh edge, B the pole-chart-
// straight edge's, W the gap between the two edges' pole-chart images. On
// a sphere chart (cad_faces.hpp, S = o + r (cos v R(u) + sin v a)) for an
// edge of chart extents du, dv and colatitudes up to rho:
// - A <= |D^2 S[delta, delta]| / 8, delta = (du, dv) (a chart-straight
//   segment's interpolation remainder), where D^2 S[delta, delta] = -r (cos
//   v (du^2 + dv^2) R + 2 sin v du dv R' + sin v dv^2 a), R' = dR/du: with
//   R, R', a a rotation of e1, e2, a, |D^2 S| <= r f hypot(C (du^2 + dv^2),
//   2 S du dv, S dv^2), C, S the largest |cos v|, |sin v| over the edge's
//   latitudes and f as below (the per-entry bounds, |S_uu| du^2 + 2 |S_uv|
//   du dv + |S_vv| dv^2, were up to 1.5 times larger and split edges V3
//   certified on the unit sphere at h 0.2).
// - B <= |D^2 S_xy[d, d]| |c_b - c_a|^2 / 8 along the pole-chart segment,
//   d its unit direction (the same remainder for a straight segment). With
//   p = (x, y), rho = |p|, g = sin rho / rho = int_0^1 cos(rho t) dt,
//   S_xy = o + r (g(rho) (x e1 + y e2) + sigma cos rho a), so per unit d
//   with c = (p / rho) . d (the cosine to the radial direction), s^2 = 1 -
//   c^2 and t the unit normal to p:
//     D^2 (g p)[d, d] = (rho g'' c^2 + g' (1 + c^2)) p / rho + 2 g' c s t,
//     D^2 cos rho [d, d] = -(cos rho c^2 + g s^2).
//   g' = -int_0^1 t sin(rho t) dt <= 0 and g'' = -int_0^1 t^2 cos(rho t)
//   dt; for rho <= 2 (< 2.08, the first zero of g'') g'' <= 0 and g''' =
//   int_0^1 t^3 sin(rho t) dt >= 0, so |g'| grows with rho (its derivative
//   is -g'' >= 0) and |g''| falls: over the segment |g'| <= |g'(rho1)|,
//   |g''| <= |g''(rho0)|, rho0 and rho1 the least and largest colatitude
//   on it (rho1 an endpoint's, the disk being convex; rho0 the distance
//   from the pole to the segment). For any rho, |g'| <= rho / 3 and |g''|
//   <= 1 / 3 instead. The radial term is then at most rho1 G2 c^2 + G1 (1
//   + c^2) and the normal one 2 G1 c s, with c^2 at most its largest on
//   the segment (an endpoint's: along a line p0 + t d, p0 . d = 0, c = t /
//   |p0 + t d| is monotone in |t|) and c s at most 1/2. The second term is
//   at most max(|cos rho|, g) over [rho0, rho1]: |cos| at an end of it, g
//   (decreasing up to 4.49) at rho0. The two parts are the e1, e2 and a
//   coordinates of one vector (X, Y, Z), so |D^2 S_xy[d, d]| <= r f |(X, Y,
//   Z)| <= r f hypot(the first, the second), f^2 the largest eigenvalue of
//   the Gram matrix of e1, e2, a (SphereChart::frame; 1 for an orthonormal
//   frame, where the triangle inequality r (e |the first| + |a| |the
//   second|) was up to 41 % larger and split edges V3 certified). Azimuthal
//   edges (c near 0) get about a third of the bound by the largest
//   direction, r (e rho + |a|).
// - V3 bounds |D^2 S_xy[Delta, Delta]| by (|S_xx| + 2 |S_xy| + |S_yy|) W^2
//   per component over the disk of the largest colatitude; each entry is
//   at most K = r (e rho + |a|) (c = 1 above; S_xy by polarization), so
//   that term is at most 4 K W^2 / 8, with W <= sup |(P o gamma)''| / 8 =
//   sqrt(rho^2 du^4 + 4 dv^2 du^2) / 8 (V3's own expression; the endpoint
//   mismatch is zero in exact arithmetic).
double pole_seam_cap(const SphereChart& chart, double sigma, const double* p, const double* q) {
  const double du = std::abs(q[0] - p[0]), dv = std::abs(q[1] - p[1]);
  double cosine = 0.0, sine = 0.0;
  trig_maxima(p[1], q[1], cosine, sine);
  const double a = chart.radius * chart.frame *
                   std::hypot(cosine * (du * du + dv * dv), 2.0 * sine * du * dv, sine * dv * dv) /
                   8.0;
  const double half_pi = 0.5 * std::numbers::pi;
  const double rp = half_pi - sigma * p[1], rq = half_pi - sigma * q[1];
  const double rho = std::max(rp, rq);
  const double cp[2] = {rp * std::cos(p[0]), rp * std::sin(p[0])};
  const double cq[2] = {rq * std::cos(q[0]), rq * std::sin(q[0])};
  const double delta[2] = {cq[0] - cp[0], cq[1] - cp[1]};
  const double length2 = delta[0] * delta[0] + delta[1] * delta[1];
  // The least colatitude on the segment: the pole's distance to it.
  const double t = std::clamp(-(cp[0] * delta[0] + cp[1] * delta[1]) / length2, 0.0, 1.0);
  const double rho0 = std::hypot(cp[0] + t * delta[0], cp[1] + t * delta[1]);
  // The largest squared cosine to the radial direction, at an endpoint (1
  // at the pole).
  double cosine2 = 0.0;
  for (const auto& [c, r] : {std::pair{cp, rp}, std::pair{cq, rq}}) {
    const double along = c[0] * delta[0] + c[1] * delta[1];
    cosine2 = r > 0.0 ? std::max(cosine2, along * along / (r * r * length2)) : 1.0;
  }
  cosine2 = std::min(cosine2, 1.0);
  double g1 = rho / 3.0, g2 = 1.0 / 3.0;
  if (rho <= 2.0) {
    g1 = std::abs(rho * std::cos(rho) - std::sin(rho)) / (rho * rho);
    // g'' by its series below 1/8 (the closed form cancels there).
    const double r2 = rho0 * rho0;
    g2 = rho0 < 0.125 ? 1.0 / 3.0 - r2 / 10.0 + r2 * r2 / 168.0
                      : std::abs(-std::sin(rho0) / rho0 - 2.0 * std::cos(rho0) / r2 +
                                 2.0 * std::sin(rho0) / (r2 * rho0));
  }
  const double radial = rho * g2 * cosine2 + g1 * (1.0 + cosine2);
  // c s over c^2 in [0, cosine2]: largest at c^2 = min(cosine2, 1/2).
  const double normal = 2.0 * g1 * (cosine2 < 0.5 ? std::sqrt(cosine2 * (1.0 - cosine2)) : 0.5);
  const double axial = std::max({std::abs(std::cos(rho0)), std::abs(std::cos(rho)),
                                 rho0 > 0.0 ? std::sin(rho0) / rho0 : 1.0});
  const double directional = chart.radius * chart.frame * std::hypot(radial, normal, axial);
  const double b = directional * length2 / 8.0;
  const double k = chart.radius * (chart.equator * rho + chart.pole);
  const double w = std::sqrt(rho * rho * du * du * du * du + 4.0 * dv * dv * du * du) / 8.0;
  return std::max(a, b) + 4.0 * k * w * w / 8.0;
}

// An upper bound of pole_seam_cap without transcendental functions: C, S <=
// 1 in A; |c_b - c_a|^2 = (rho_a - rho_b)^2 + 2 rho_a rho_b (1 - cos du) <=
// (rho_a - rho_b)^2 + rho_a rho_b du^2, |g'| <= rho / 3, |g''| <= 1 / 3,
// c^2 <= 1 and the second term <= 1 in B (radial <= rho, normal <= rho /
// 3); the W term as there. Edges it clears skip the exact evaluation.
double pole_seam_cap_coarse(const SphereChart& chart, double sigma, const double* p,
                            const double* q) {
  const double du = std::abs(q[0] - p[0]), dv = std::abs(q[1] - p[1]);
  const double scale = chart.radius * chart.frame;
  const double a = scale * std::hypot(du * du + dv * dv, 2.0 * du * dv, dv * dv) / 8.0;
  const double half_pi = 0.5 * std::numbers::pi;
  const double rp = half_pi - sigma * p[1], rq = half_pi - sigma * q[1];
  const double rho = std::max(rp, rq);
  const double length2 = (rp - rq) * (rp - rq) + rp * rq * du * du;
  const double b = scale * std::sqrt(rho * rho * (10.0 / 9.0) + 1.0) * length2 / 8.0;
  const double k = chart.radius * (chart.equator * rho + chart.pole);
  const double w = std::sqrt(rho * rho * du * du * du * du + 4.0 * dv * dv * du * du) / 8.0;
  return std::max(a, b) + 4.0 * k * w * w / 8.0;
}

// A row of a V3 pole region (a corner at sigma v >= kCapLatitude, the exact
// binary64 predicate V3 applies): k + 1 for its region-boundary edge (both
// corners below the cap) from corner k with the largest seam cap over
// `budget`, 0 when none exceeds it (chart points a, b, c).
int32_t pole_boundary_edge(const FaceMetric& metric, const double a[2], const double b[2],
                           const double c[2], double budget) {
  const double uv[3][2] = {{a[0] / metric.scale_u, a[1] / metric.scale_v},
                           {b[0] / metric.scale_u, b[1] / metric.scale_v},
                           {c[0] / metric.scale_u, c[1] / metric.scale_v}};
  double worst = budget;
  int32_t edge = 0;
  for (const double sigma : metric.cap_sigmas) {
    bool in_cap[3], region = false;
    for (int k = 0; k < 3; ++k) {
      in_cap[k] = sigma * uv[k][1] >= cad::pole::kCapLatitude;
      region = region || in_cap[k];
    }
    if (!region) continue;
    for (int k = 0; k < 3; ++k) {
      const int j = (k + 1) % 3;
      if (in_cap[k] || in_cap[j]) continue;
      if (pole_seam_cap_coarse(metric.cap_chart, sigma, uv[k], uv[j]) <= worst) continue;
      const double cap = pole_seam_cap(metric.cap_chart, sigma, uv[k], uv[j]);
      if (cap > worst) {
        worst = cap;
        edge = k + 1;
      }
    }
  }
  return edge;
}

// The kernel's edge test (CadRefine2DInput::edge_split): the edge over
// theta tol, the face stage's design budget; only those edges are split,
// not the rows (measured with whole-row refinement: +3.0-3.6 % triangles,
// cases UNRESOLVED). Kernel edges carry no trim lens.
int32_t pole_boundary_split(void* opaque, const double a[2], const double b[2], const double c[2]) {
  const auto& metric = *static_cast<FaceMetric*>(opaque);
  return pole_boundary_edge(metric, a, b, c, metric.theta * metric.tolerance);
}

// The cells among `cells` with a region-boundary edge over tol, V3's own
// limit, which the moves after the kernel keep (held to theta tol, 7.5 % of
// the guarded moves on a cap below 50 deg, h/r 0.6, theta 0.9, were refused
// and its smoothing took 1.2 times as long).
int32_t pole_boundary_overruns(const FaceMetric& metric, const SurfaceTriangulation& surface,
                               const std::vector<int32_t>& cells) {
  int32_t overruns = 0;
  for (const int32_t cell : cells) {
    const auto& t = surface.cells[cell];
    overruns += pole_boundary_edge(metric, surface.chart(t[0]), surface.chart(t[1]),
                                   surface.chart(t[2]), metric.tolerance) != 0;
  }
  return overruns;
}

bool in_trim(const FaceBoundary& boundary, std::size_t outer, const std::array<double, 2>& uv) {
  if (!contains(boundary, boundary.loops[outer], uv)) return false;
  for (const auto& loop : boundary.loops) {
    for (std::size_t j = 0; j < loop.size(); ++j) {
      const auto& a = boundary.vertices[loop[j]].uv;
      const auto& b = boundary.vertices[loop[(j + 1) % loop.size()]].uv;
      if (orient2d(a.data(), b.data(), uv.data()) == 0 && uv[0] >= std::min(a[0], b[0]) &&
          uv[0] <= std::max(a[0], b[0]) && uv[1] >= std::min(a[1], b[1]) &&
          uv[1] <= std::max(a[1], b[1]))
        return false;
    }
  }
  for (std::size_t i = 0; i < boundary.loops.size(); ++i)
    if (i != outer && contains(boundary, boundary.loops[i], uv)) return false;
  return true;
}

int near_boundary(const FaceBoundary& boundary, FaceMetric& metric,
                  const std::array<double, 2>& uv) {
  const double p[2] = {uv[0] * metric.scale_u, uv[1] * metric.scale_v};
  const CadMetric2D m = face_metric(p, &metric);
  if (!std::isfinite(m.uu) || !std::isfinite(m.uv) || !std::isfinite(m.vv)) return -1;
  const auto dot = [&](double ax, double ay, double bx, double by) {
    return ax * (m.uu * bx + m.uv * by) + ay * (m.uv * bx + m.vv * by);
  };
  // Check vertices explicitly; the following loop handles segment interiors.
  // Half a local metric unit matches the refinement kernel's proximity floor.
  for (const CadFaceVertex& vertex : boundary.vertices) {
    const double dx = p[0] - vertex.uv[0] * metric.scale_u;
    const double dy = p[1] - vertex.uv[1] * metric.scale_v;
    if (dot(dx, dy, dx, dy) < 0.25) return 1;
  }
  for (std::size_t i = 0; i < boundary.segments.size(); i += 2) {
    const auto& a = boundary.vertices[boundary.segments[i]].uv;
    const auto& b = boundary.vertices[boundary.segments[i + 1]].uv;
    const double ax = a[0] * metric.scale_u, ay = a[1] * metric.scale_v;
    const double dx = (b[0] - a[0]) * metric.scale_u;
    const double dy = (b[1] - a[1]) * metric.scale_v;
    const double denominator = dot(dx, dy, dx, dy);
    if (!(denominator > 0.0)) continue;
    const double t = dot(p[0] - ax, p[1] - ay, dx, dy) / denominator;
    if (!(t > 0.0 && t < 1.0)) continue;
    const double ex = p[0] - ax - t * dx, ey = p[1] - ay - t * dy;
    if (dot(ex, ey, ex, ey) < 0.25) return true;
  }
  return false;
}

bool point_on_segment(const std::array<double, 2>& p, const std::array<double, 2>& a,
                      const std::array<double, 2>& b) {
  return orient2d(a.data(), b.data(), p.data()) == 0 && p[0] >= std::min(a[0], b[0]) &&
         p[0] <= std::max(a[0], b[0]) && p[1] >= std::min(a[1], b[1]) &&
         p[1] <= std::max(a[1], b[1]);
}

bool segments_meet(const std::array<double, 2>& a, const std::array<double, 2>& b,
                   const std::array<double, 2>& c, const std::array<double, 2>& d) {
  const double ab_c = orient2d(a.data(), b.data(), c.data());
  const double ab_d = orient2d(a.data(), b.data(), d.data());
  const double cd_a = orient2d(c.data(), d.data(), a.data());
  const double cd_b = orient2d(c.data(), d.data(), b.data());
  if (ab_c == 0 && point_on_segment(c, a, b)) return true;
  if (ab_d == 0 && point_on_segment(d, a, b)) return true;
  if (cd_a == 0 && point_on_segment(a, c, d)) return true;
  if (cd_b == 0 && point_on_segment(b, c, d)) return true;
  return ((ab_c > 0 && ab_d < 0) || (ab_c < 0 && ab_d > 0)) &&
         ((cd_a > 0 && cd_b < 0) || (cd_a < 0 && cd_b > 0));
}

bool point_in_triangle(const std::array<double, 2>& p, const std::array<double, 2>& a,
                       const std::array<double, 2>& b, const std::array<double, 2>& c) {
  const double x = orient2d(a.data(), b.data(), p.data());
  const double y = orient2d(b.data(), c.data(), p.data());
  const double z = orient2d(c.data(), a.data(), p.data());
  return ((x >= 0 && y >= 0 && z >= 0) || (x <= 0 && y <= 0 && z <= 0)) &&
         orient2d(a.data(), b.data(), c.data()) != 0;
}

}  // namespace

bool cad_face_segments_conflict(int32_t ai, int32_t bi, const std::array<double, 2>& a,
                                const std::array<double, 2>& b, int32_t ci, int32_t di,
                                const std::array<double, 2>& c, const std::array<double, 2>& d) {
  if (!segments_meet(a, b, c, d)) return false;
  if ((ai == ci && bi == di) || (ai == di && bi == ci)) return false;
  if (ai != ci && ai != di && bi != ci && bi != di) return true;
  // A shared endpoint is permitted only when it is the entire intersection.
  // Checking the other endpoints rejects collinear overlap and T-junctions.
  if (ai != ci && ai != di && point_on_segment(a, c, d)) return true;
  if (bi != ci && bi != di && point_on_segment(b, c, d)) return true;
  if (ci != ai && ci != bi && point_on_segment(c, a, b)) return true;
  if (di != ai && di != bi && point_on_segment(d, a, b)) return true;
  return false;
}

namespace {

bool chord_meets_triangle(const FaceBoundary& boundary, const std::array<int32_t, 3>& ids,
                          const std::array<std::array<double, 2>, 3>& uv) {
  for (const CadFaceEdge& edge : boundary.edges) {
    if (edge.curve < 0) continue;
    const int32_t p = edge.vertices[0], q = edge.vertices[1];
    const auto& puv = boundary.vertices[p].uv;
    const auto& quv = boundary.vertices[q].uv;
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3;
      if (cad_face_segments_conflict(ids[i], ids[j], uv[i], uv[j], p, q, puv, quv)) return true;
    }
    if (p != ids[0] && p != ids[1] && p != ids[2] && point_in_triangle(puv, uv[0], uv[1], uv[2]))
      return true;
    if (q != ids[0] && q != ids[1] && q != ids[2] && point_in_triangle(quv, uv[0], uv[1], uv[2]))
      return true;
  }
  return false;
}

bool chord_meets_segment(const FaceBoundary& boundary, int32_t a, int32_t b,
                         const std::array<double, 2>& auv, const std::array<double, 2>& buv) {
  for (const CadFaceEdge& edge : boundary.edges) {
    if (edge.curve < 0) continue;
    const int32_t p = edge.vertices[0], q = edge.vertices[1];
    if (cad_face_segments_conflict(a, b, auv, buv, p, q, boundary.vertices[p].uv,
                                   boundary.vertices[q].uv))
      return true;
  }
  return false;
}

// `upper` bounds the snap offset (the zone spacing on the surface route; on
// the solid route the ungraded spacing, see seed_poles).
bool pole_snap_latitude(const FaceBoundary& boundary, const PoleBoundary& pole, int axis,
                        double origin, double direction, double spacing, double upper, double width,
                        double& latitude) {
  const int32_t corner = boundary.vertices[pole.first_vertex].entity;
  bool found = false;
  Expansion common;
  for (const CadFaceEdge& edge : boundary.edges) {
    if (edge.curve < 0) continue;
    for (int k = 0; k < 2; ++k) {
      const auto& endpoint = boundary.vertices[edge.vertices[k]];
      if (endpoint.dimension != 0 || endpoint.entity != corner) continue;
      const double adjacent = boundary.vertices[edge.vertices[1 - k]].uv[axis];
      const double offset = direction * (adjacent - origin);
      if (!(offset >= 0.5 * spacing && offset <= upper && offset <= width)) return false;
      const Expansion exact = Expansion::difference(adjacent, origin);
      if (found && !(exact - common).is_zero()) return false;
      common = exact;
      latitude = adjacent;
      found = true;
    }
  }
  return found;
}

// A trim line's first ring takes the latitude of the boundary vertices next
// to the line's corners off it (a seam's first vertex) when all lie at one
// exact offset within a spacing, so the ring chain ends on them and closes
// the band between ring and trim.
bool trim_snap_latitude(const FaceBoundary& boundary, int axis, double origin, double direction,
                        double spacing, double width, double& latitude) {
  bool found = false;
  Expansion common;
  for (const CadFaceEdge& edge : boundary.edges) {
    if (edge.curve < 0) continue;
    for (int k = 0; k < 2; ++k) {
      const auto& corner = boundary.vertices[static_cast<std::size_t>(edge.vertices[k])];
      const auto& adjacent = boundary.vertices[static_cast<std::size_t>(edge.vertices[1 - k])];
      if (corner.dimension != 0 || corner.uv[axis] != origin || adjacent.uv[axis] == origin)
        continue;
      const double offset = direction * (adjacent.uv[axis] - origin);
      if (!(offset > 0.0 && offset <= spacing && offset <= width)) return false;
      const Expansion exact = Expansion::difference(adjacent.uv[axis], origin);
      if (found && !(exact - common).is_zero()) return false;
      common = exact;
      latitude = adjacent.uv[axis];
      found = true;
    }
  }
  return found;
}

int32_t seed_poles(const cad::CadGeometry& geometry, const FaceBoundary& boundary,
                   std::size_t outer, FaceMetric& metric, std::vector<double>& points,
                   std::vector<uint8_t>& fixed, std::vector<int32_t>& segments,
                   std::vector<CadPoleSectors>& sectors,
                   std::vector<std::array<int32_t, 2>>& protected_edges, int64_t& omitted) {
  bool graded = false;  // A chart band zone's last ring joined the boundary samples.
  std::array<double, 2> low = boundary.vertices.front().uv, high = low;
  for (const CadFaceVertex& vertex : boundary.vertices)
    for (int axis = 0; axis < 2; ++axis) {
      low[axis] = std::min(low[axis], vertex.uv[axis]);
      high[axis] = std::max(high[axis], vertex.uv[axis]);
    }
  // Zone anchors: each chart pole, and each polar trim line. A polar trim
  // line is a face box side along a periodic free axis that boundary curve
  // edges cover over one whole period and where the free axis's chart speed
  // is under half the zone axis's (the ratio test that ends a zone): a trim
  // circle near a sphere's cut-off pole. The chart there is as anisotropic
  // as beside a pole, and the kernel met neither size nor encroachment rules
  // in the band between the trim and the rest (measured: caps below 75-85
  // deg, h/r 0.4-0.8, surface UNRESOLVED); its rings take over as at a pole.
  struct Anchor {
    const PoleBoundary* pole;  // nullptr: a polar trim line.
    int axis;
    std::array<double, 2> start;
    std::array<double, 2> end;  // Trim line: the free axis's far end.
    // Trim line: its chords' chart spans on the free axis, sorted.
    std::vector<std::array<double, 2>> spans;
  };
  std::vector<Anchor> anchors;
  for (const PoleBoundary& pole : boundary.poles) {
    const auto& start = boundary.vertices[pole.first_vertex].uv;
    const auto& almost_end = boundary.vertices[pole.first_vertex + pole.count - 1].uv;
    const int axis =
        std::abs(start[0] - almost_end[0]) < std::abs(start[1] - almost_end[1]) ? 0 : 1;
    anchors.push_back({&pole, axis, start, start, {}});
  }
  const auto& model = geometry.model();
  for (int axis = 0; axis < 2; ++axis) {
    const int free_axis = 1 - axis;
    int64_t turns = 0;
    if (exact_turn(low[free_axis], high[free_axis],
                   model.surface_periods[2 * metric.face + free_axis], turns) != 1 ||
        turns != 1)
      continue;
    for (const double line : {low[axis], high[axis]}) {
      std::vector<std::array<double, 2>> spans;
      for (const CadFaceEdge& edge : boundary.edges) {
        if (edge.curve < 0) continue;
        const auto& a = boundary.vertices[static_cast<std::size_t>(edge.vertices[0])].uv;
        const auto& b = boundary.vertices[static_cast<std::size_t>(edge.vertices[1])].uv;
        if (a[axis] != line || b[axis] != line) continue;
        spans.push_back(
            {std::min(a[free_axis], b[free_axis]), std::max(a[free_axis], b[free_axis])});
      }
      std::sort(spans.begin(), spans.end());
      double reach = low[free_axis];
      for (const auto& span : spans)
        if (span[0] == reach) reach = span[1];
      if (spans.empty() || reach != high[free_axis]) continue;
      double uv[2];
      uv[axis] = line;
      uv[free_axis] = 0.5 * (low[free_axis] + high[free_axis]);
      double jet[18];
      if (!surface_jet(metric, uv, jet)) return PHX_MC_INVALID_INPUT;
      const double scale[2] = {metric.scale_u, metric.scale_v};
      const auto speed2 = [&](int k) {
        const double* d = jet + 3 + 3 * k;
        return (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (scale[k] * scale[k]);
      };
      if (!(speed2(free_axis) < 0.5 * speed2(axis))) continue;
      std::array<double, 2> start{}, end{};
      start[axis] = end[axis] = line;
      start[free_axis] = low[free_axis];
      end[free_axis] = high[free_axis];
      anchors.push_back({nullptr, axis, start, end, spans});
    }
  }
  for (const Anchor& anchor : anchors) {
    const auto& start = anchor.start;
    const int axis = anchor.axis;
    const int free_axis = 1 - axis;
    const double direction = (low[axis] + high[axis]) * 0.5 > start[axis] ? 1.0 : -1.0;
    double limit = direction > 0.0 ? high[axis] - start[axis] : start[axis] - low[axis];
    if (!(limit > 0.0)) return PHX_MC_INVALID_INPUT;
    // Half the distance to the nearest pole ahead on this axis (a sphere's
    // other pole). Both zones extend toward each other, and without this bound
    // each could end with a ring at the common midline: on the sphere at
    // h/r = 0.6 and theta 0.8, two rings 2 ulps apart at the equator, whose
    // zero-area strip left a boundary that tetrahedral improvement churned
    // on for minutes.
    double half_gap = std::numeric_limits<double>::infinity();
    for (const Anchor& other : anchors) {
      const double gap = direction * (other.start[axis] - start[axis]);
      if (gap > 0.0) half_gap = std::min(half_gap, 0.5 * gap);
    }
    limit = std::min(limit, half_gap);
    const double middle[2] = {0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1])};
    double jet[18];
    if (!surface_jet(metric, middle, jet)) return PHX_MC_INVALID_INPUT;
    const int derivative = axis == 0 ? 3 : 6;
    const double speed =
        std::hypot(std::hypot(jet[derivative], jet[derivative + 1]), jet[derivative + 2]);
    if (!(speed > 0.0)) return PHX_MC_INVALID_INPUT;
    // The rings are isotropic: their spacing is the face metric's smallest
    // size, the request h or the boundary layer's fidelity size
    // sqrt(4 (theta - lens / tol) tol / |k|max) (local_theta) with the
    // largest lens of the curve chords at the pole: the curves that end at
    // the pole converge there, so its zone lies in their layer (measured:
    // rings at theta's size beside lens-carrying chords left the sphere's
    // kernel triangles between them unresolved; rings at the layer size
    // beside a chart-straight seam left a 16 deg fan triangle between the
    // first ring and the seam's request-sized pole segment).
    // A trim line's zone lies in the layer of its own chords.
    double lens = 0.0;
    for (std::size_t e = 0; e < boundary.edges.size(); ++e) {
      const CadFaceEdge& edge = boundary.edges[e];
      if (edge.curve < 0) continue;
      bool at_anchor = !anchor.pole;
      for (const int32_t v : edge.vertices) {
        const CadFaceVertex& vertex = boundary.vertices[static_cast<std::size_t>(v)];
        if (anchor.pole)
          at_anchor =
              at_anchor || (vertex.dimension == 0 &&
                            vertex.entity == boundary.vertices[anchor.pole->first_vertex].entity);
        else
          at_anchor = at_anchor && vertex.uv[axis] == start[axis];
      }
      double edge_lens = 0.0;
      if (at_anchor && !chord_lens(geometry, boundary, metric.face, static_cast<int32_t>(e),
                                   metric.workspace, edge_lens))
        return PHX_MC_INVALID_INPUT;
      lens = std::max(lens, edge_lens);
    }
    const double layer =
        metric.theta - std::min(lens / metric.tolerance, kLensShare * metric.theta);
    double curvature = 0.0;
    if (!pole_zone_curvature(geometry, metric.face, metric.workspace, curvature))
      return PHX_MC_INVALID_INPUT;
    // Solid route (graded_pole_rings): a pole's rings start from the face's
    // graded base size at the pole (base_size), not the bare request: a
    // boundary there finer than h (a seam graded from a wedge-graded rim,
    // cad_curves.cpp) otherwise left a zone as wide as the face with no
    // ring, a fan of the boundary (measured: cap above 70 deg, h/r 0.4: a
    // pole triangle across two seam points, flat). A trim line keeps the
    // request: its first ring snaps to the seam's first vertex off the line
    // (trim_snap_latitude), and rings at the trim's own spacing left the dome
    // of caps below 80-85 deg UNRESOLVED. The surface route has no
    // wedge-graded rim and keeps the request.
    double size = metric.size;
    double ungraded = metric.size;
    if (anchor.pole && metric.graded_pole_rings) {
      double pole_jet[18];
      if (!surface_jet(metric, start.data(), pole_jet)) return PHX_MC_INVALID_INPUT;
      size = std::min(size, base_size(metric, pole_jet));
    }
    if (curvature > 0.0) {
      const double cap = std::sqrt(4.0 * layer * metric.tolerance / curvature);
      size = std::min(size, cap);
      ungraded = std::min(ungraded, cap);
    }
    double spacing = std::min(limit, size / speed);
    double ungraded_spacing = std::min(limit, ungraded / speed);
    if (!(spacing > 0.0)) return PHX_MC_INVALID_INPUT;
    // The last ring stays half a spacing short of the midline, so the two
    // zones' last rings are at least a spacing apart; a spacing of at most
    // 2/3 of the half gap keeps one ring.
    if (std::isfinite(half_gap)) {
      spacing = std::min(spacing, half_gap * (2.0 / 3.0));
      ungraded_spacing = std::min(ungraded_spacing, half_gap * (2.0 / 3.0));
      limit = half_gap - 0.5 * spacing;
    }
    double width = std::min(limit, pole_ring_width(spacing));
    // Length of the ring at uv[axis] (16 chords over the free axis).
    const auto ring_length = [&](std::array<double, 2> uv, const std::array<double, 2>& to,
                                 double& length) {
      std::array<double, 3> previous;
      if (!evaluate_position(geometry, metric.face, uv, metric.workspace, previous)) return false;
      length = 0.0;
      for (int i = 1; i <= 16; ++i) {
        uv[free_axis] = start[free_axis] + (to[free_axis] - start[free_axis]) * i / 16.0;
        std::array<double, 3> next;
        if (!evaluate_position(geometry, metric.face, uv, metric.workspace, next)) return false;
        length += distance(previous, next);
        previous = next;
      }
      return true;
    };
    // A trimmed pole has no pole chart: V3 associates the band between the
    // trim line and the first ring in the uv chart, where the chart-linear
    // map deviates from the surface by far more than the flat triangle does
    // (measured: band rows of caps below 50-85 deg at 0.6-0.97 theta tol of
    // true deviation, refused). On a sphere chart the band ring sits at the
    // largest band within the layer's share of tol by the chart-linear bound
    // (polar_trim_band, cad_faces.hpp) for the trim's longest chord: the
    // band ring is aligned to the trim's vertices (below), so a band
    // triangle spans one trim chord on the free axis. The zone's rings
    // follow it (below).
    double band = std::numeric_limits<double>::infinity();
    double extent = 0.0;
    const double budget = 8.0 * layer * metric.tolerance;
    SphereChart sphere;
    if (!anchor.pole && direction * start[axis] < 0.0 && axis == 1 &&
        sphere_chart(geometry, metric.face, sphere)) {
      for (const auto& span : anchor.spans)
        extent = std::max(extent, span[1] - span[0]);
      band = polar_trim_band(sphere, start[axis], direction, extent, budget);
    }
    // Whether the chart is isotropic within a factor 2 at uv[axis] = at (the
    // test that ends a zone).
    const auto isotropic = [&](double at, bool& result) {
      double uv[2] = {middle[0], middle[1]};
      uv[axis] = at;
      if (!surface_jet(metric, uv, jet)) return false;
      const double e = jet[3] * jet[3] + jet[4] * jet[4] + jet[5] * jet[5];
      const double g = jet[6] * jet[6] + jet[7] * jet[7] + jet[8] * jet[8];
      const double ratio =
          (e / (metric.scale_u * metric.scale_u)) / (g / (metric.scale_v * metric.scale_v));
      result = ratio >= 0.5 && ratio <= 2.0;
      return true;
    };
    while (width < limit) {
      bool done = false;
      if (!isotropic(start[axis] + direction * width, done)) return PHX_MC_INVALID_INPUT;
      if (done) break;
      const double next = std::min(limit, width + spacing);
      if (!(next > width)) return PHX_MC_RANGE_ERROR;
      width = next;
    }
    // Graded rings: the base size at the pole is the chord of the seam's
    // first segment (plus grading), and its latitude offset is that
    // segment's arc, longer by O(kappa^2 L^3): a first ring at the chord
    // spacing sat 2e-4 short of the seam's first vertex (h 0.2 below), the ring
    // points beside the seam were omitted by the proximity rule, and the
    // pole fan reached the second ring (measured: unit sphere, h 0.2, tol
    // 0.01: 8 oversize pole triangles, surface UNRESOLVED). The snap to that
    // vertex therefore accepts offsets up to the ungraded spacing; the ring
    // then sits on the seam vertex exactly, as on the surface route.
    // A trim line without a chart band snaps its first zone ring to the seam
    // like a pole. With one (band within the spacing) the zone's rings are
    // the band ring and then one ring at each of the seam's vertices in the
    // zone, the curve stage sizing the seam by the same chart-linear bound
    // (cad_curves.cpp). The band ring sits on the seam's first vertex off
    // the line (the curve stage places one at the design band) whenever the
    // band bound holds there, evaluated with the trim's longest chord and
    // the bounds over that band; else at polar_trim_band (the band computed
    // from the actual chords and the curve stage's design band differ by
    // their intervals: 6.7 vs 7.1 deg at a cap below 84.9 deg, h/r 0.74,
    // where the open chain left the case UNRESOLVED).
    //
    // The invariant, for every cap: each ring chain ends on seam vertices,
    // so every seam segment in the zone joins two consecutive rings and no
    // zone row reaches past the next ring; of two consecutive rings, one's
    // stops are the other's (the band ring's: the trim's vertices), so a
    // row between them spans at most one piece of the coarser ring on the
    // free axis and their gap on the zone axis; that piece is at most
    // polar_row_span over the gap, so every zone row meets the bound (A
    // D_u^2 + 2 B D_u D_v + C D_v^2) / 8 within the layer's share of tol.
    // Rings placed by the spacing or by the chart gap instead left seam
    // segments with a free side and strips between misaligned rings the
    // kernel could not join (measured: a 31 deg seam segment beside the
    // band ring, cap below 55 deg, h/r 0.74; a band ring 9 deg above the
    // first zone ring, caps below 45-50 deg; each UNRESOLVED where the
    // meshes before the band resolved). The kernel cannot mesh the zone to
    // the bound itself: the rows past the band ring need free-axis extents
    // below the band ring's pieces, and their points fall in those protected
    // pieces' diametral disks (measured with a kernel row test: 56 cases of
    // 12 random seeds of 400 caps UNRESOLVED, encroachment refusals).
    const bool chart_band = band < spacing;
    double latitude = 0.0;
    const bool snapped =
        anchor.pole ? pole_snap_latitude(
                          boundary, *anchor.pole, axis, start[axis], direction, spacing,
                          metric.graded_pole_rings ? ungraded_spacing : spacing, width, latitude)
                    : !chart_band && trim_snap_latitude(boundary, axis, start[axis], direction,
                                                        spacing, width, latitude);
    if (snapped) spacing = direction * (latitude - start[axis]);
    // The band ring's latitude, one ulp outward when rounding left it short.
    double ring = start[axis] + direction * band;
    if (direction * (ring - start[axis]) < band)
      ring = std::nextafter(ring, direction > 0.0 ? std::numeric_limits<double>::infinity()
                                                  : -std::numeric_limits<double>::infinity());
    double seam_latitude = 0.0;
    bool band_snapped = chart_band && trim_snap_latitude(boundary, axis, start[axis], direction,
                                                         spacing, width, seam_latitude);
    if (band_snapped) {
      const double offset = direction * (seam_latitude - start[axis]);
      double bound[3];
      sphere_chart_hessian(sphere, start[axis], seam_latitude, bound);
      band_snapped = bound[0] * extent * extent + 2.0 * bound[1] * extent * offset +
                         bound[2] * offset * offset <=
                     budget;
    }
    if (band_snapped) ring = seam_latitude;
    // Chart band: the zone's ring latitudes, the band ring first, then the
    // seam's vertices (on the free axis's low side) past it within the
    // width, up to the first where the chart is isotropic (the zone's end at
    // a seam vertex: rings on to the width, a spacing past it, left the last
    // ring by the equator at a third of the request per piece beside the
    // kernel's points, measured: caps below 80-84 deg, h/r 0.41-0.75,
    // proximity refusals, UNRESOLVED).
    std::vector<double> latitudes;
    if (chart_band) {
      latitudes.push_back(ring);
      for (const CadFaceVertex& vertex : boundary.vertices) {
        const double offset = direction * (vertex.uv[axis] - ring);
        if (vertex.uv[free_axis] == low[free_axis] && offset > 0.0 &&
            direction * (vertex.uv[axis] - start[axis]) <= width)
          latitudes.push_back(vertex.uv[axis]);
      }
      std::sort(latitudes.begin() + 1, latitudes.end(),
                [&](double a, double b) { return direction * (a - b) < 0.0; });
      latitudes.erase(std::unique(latitudes.begin(), latitudes.end()), latitudes.end());
      for (std::size_t k = 0; k + 1 < latitudes.size(); ++k) {
        bool done = false;
        if (!isotropic(latitudes[k], done)) return PHX_MC_INVALID_INPUT;
        if (done) {
          latitudes.resize(k + 1);
          break;
        }
      }
    }
    metric.poles.push_back({axis, start[axis], direction,
                            chart_band ? direction * (latitudes.back() - start[axis]) : width,
                            spacing, anchor.pole != nullptr});
    std::array<double, 2> end = anchor.end;
    if (anchor.pole) {
      const auto& pole = *anchor.pole;
      const double first = model.use_ranges[2 * pole.use];
      const double last = model.use_ranges[2 * pole.use + 1];
      if (!chart_point(geometry, pole.use, model.use_senses[pole.use] > 0 ? last : first,
                       metric.workspace, end))
        return PHX_MC_INVALID_INPUT;
    }
    // Solid route: each ring's point count and the step to the next ring
    // follow the graded base size at the ring, at most the zone's spacing:
    // rings beside a boundary finer than the request (a wedge-graded rim)
    // start as fine and grow at the grading rate instead of joining a fine
    // side to a coarse ring (measured: caps above 45-65 deg, solid scan 90
    // of 195 runs UNRESOLVED with rings at the zone spacing, 15 with graded
    // rings).
    double step = spacing;
    std::vector<double> stops;
    std::size_t next = 0;  // Chart band: the index of the ring after this one.
    // Chart band: polar_row_span over the gap from the previous ring to this.
    double reach = std::numeric_limits<double>::infinity();
    for (double offset = chart_band ? band : spacing;
         chart_band ? next < latitudes.size() : offset <= width; offset += step) {
      const bool band_ring = chart_band && next == 0;
      std::array<double, 2> uv = start;
      if (chart_band) {
        uv[axis] = latitudes[next++];
      } else {
        uv[axis] = snapped && offset == spacing ? latitude : start[axis] + direction * offset;
        if (!snapped && offset == spacing && direction * (uv[axis] - start[axis]) < spacing)
          uv[axis] =
              std::nextafter(uv[axis], direction > 0.0 ? std::numeric_limits<double>::infinity()
                                                       : -std::numeric_limits<double>::infinity());
      }
      if (metric.graded_pole_rings) {
        double ring_middle[2];
        ring_middle[axis] = uv[axis];
        ring_middle[free_axis] = middle[free_axis];
        if (!surface_jet(metric, ring_middle, jet)) return PHX_MC_INVALID_INPUT;
        step = std::min(spacing, base_size(metric, jet) / speed);
      }
      double length = 0.0;
      if (!ring_length(uv, end, length)) return PHX_MC_INVALID_INPUT;
      const int uniform = std::max(8, static_cast<int>(std::ceil(length / (step * speed))));
      // Free-axis stops: uniform; with a chart band, for the band ring every
      // trim vertex with each trim chord cut into equal pieces, so a band
      // triangle stands on one trim chord and the ring piece across it
      // (unaligned stops left obtuse band slivers over the stored size), and
      // for each later ring the previous ring's stops, its pieces cut into
      // one common number of equal pieces or joined a common number at a
      // time (one ring's stops are the other's, every gap's rows span at
      // most a piece of the coarser ring). A chart band ring's pieces are
      // the largest so within its desired piece, the uniform step and
      // polar_row_span over the gap to the next ring; joined pieces stay
      // within polar_row_span over the gap from the previous ring (the
      // invariant above). Cut-only pieces left the zone's last ring at a
      // fraction of the uniform step beside the kernel's coarser points
      // (measured: caps below 80-82 deg, h/r 0.41-0.60, a last ring 10 deg
      // per piece, proximity refusals, UNRESOLVED).
      if (chart_band) {
        double desired = (end[free_axis] - start[free_axis]) / uniform;
        double allowed = std::numeric_limits<double>::infinity();
        if (next < latitudes.size()) {
          allowed = polar_row_span(sphere, uv[axis], latitudes[next], budget);
          if (!(allowed > 0.0)) return PHX_MC_RANGE_ERROR;
          desired = std::min(desired, allowed);
        }
        if (band_ring) {
          for (const auto& span : anchor.spans) {
            const int pieces =
                std::max(1, static_cast<int>(std::ceil((span[1] - span[0]) / desired)));
            for (int j = 0; j < pieces; ++j)
              stops.push_back(span[0] + (span[1] - span[0]) * j / pieces);
          }
          stops.push_back(end[free_axis]);
        } else {
          double widest = 0.0;
          for (std::size_t i = 0; i + 1 < stops.size(); ++i)
            widest = std::max(widest, stops[i + 1] - stops[i]);
          std::vector<double> ring_stops;
          if (desired < widest) {
            const int cuts = static_cast<int>(std::ceil(widest / desired));
            for (std::size_t i = 0; i + 1 < stops.size(); ++i)
              for (int j = 0; j < cuts; ++j)
                ring_stops.push_back(stops[i] + (stops[i + 1] - stops[i]) * j / cuts);
          } else {
            const auto joins = static_cast<std::size_t>(
                std::max(1.0, std::floor(std::min(desired, reach) / widest)));
            for (std::size_t i = 0; i + 1 < stops.size(); i += joins)
              ring_stops.push_back(stops[i]);
          }
          ring_stops.push_back(end[free_axis]);
          stops.swap(ring_stops);
        }
        reach = allowed;
      } else {
        stops.clear();
        for (int i = 0; i <= uniform; ++i)
          stops.push_back(i == uniform ? end[free_axis]
                                       : start[free_axis] +
                                             (end[free_axis] - start[free_axis]) * i / uniform);
      }
      const int count = static_cast<int>(stops.size()) - 1;
      // The ring chain closes the band nearest the anchor: the band ring's
      // when there is one.
      const bool first_ring = band_ring || (!chart_band && offset == spacing);
      const bool snapped_ring = band_ring ? band_snapped : snapped && offset == spacing;
      std::vector<std::array<double, 2>> ring_uv;
      std::vector<int32_t> ring_rows;
      if (first_ring) {
        ring_uv.resize(static_cast<std::size_t>(count + 1));
        ring_rows.assign(static_cast<std::size_t>(count + 1), -1);
      }
      for (int i = 0; i <= count; ++i) {
        uv[free_axis] = stops[static_cast<std::size_t>(i)];
        if (first_ring) ring_uv[static_cast<std::size_t>(i)] = uv;
        if (i == 0 || i == count) {
          if (first_ring && snapped_ring) {
            for (std::size_t j = 0; j < boundary.vertices.size(); ++j)
              if (boundary.vertices[j].uv == uv) {
                ring_rows[static_cast<std::size_t>(i)] = static_cast<int32_t>(j);
                break;
              }
          }
          continue;
        }
        if (!in_trim(boundary, outer, uv)) continue;
        // A chart band's rings stand within the face metric's proximity of
        // the trim and the seam by construction (their gaps and pieces are
        // the chart bound's, finer than the metric); they are not dropped
        // for it.
        const int proximity = chart_band ? 0 : near_boundary(boundary, metric, uv);
        if (proximity < 0) return PHX_MC_INVALID_INPUT;
        if (proximity > 0) {
          ++omitted;
          continue;
        }
        if (first_ring)
          ring_rows[static_cast<std::size_t>(i)] = static_cast<int32_t>(points.size() / 2);
        points.push_back(uv[0] * metric.scale_u);
        points.push_back(uv[1] * metric.scale_v);
        fixed.push_back(1);
      }
      // A chart band zone's last ring grades the face like a boundary curve:
      // its pieces follow the chart bound over the gap before it, below the
      // face's size, and the kernel's points beyond it at that size were
      // refused next to it (measured: caps below 80-84 deg, h/r 0.45-0.75,
      // theta 0.5-0.7, a last ring of 13 deg pieces at latitude 30-43 deg,
      // proximity refusals, UNRESOLVED).
      if (chart_band && next == latitudes.size()) {
        std::vector<std::array<double, 3>> xyz(static_cast<std::size_t>(count + 1));
        for (int i = 0; i <= count; ++i) {
          uv[free_axis] = stops[static_cast<std::size_t>(i)];
          if (!evaluate_position(geometry, metric.face, uv, metric.workspace,
                                 xyz[static_cast<std::size_t>(i)]))
            return PHX_MC_INVALID_INPUT;
        }
        for (std::size_t i = 0; i < xyz.size(); ++i) {
          double piece = std::numeric_limits<double>::infinity();
          if (i > 0) piece = distance(xyz[i], xyz[i - 1]);
          if (i + 1 < xyz.size()) piece = std::min(piece, distance(xyz[i], xyz[i + 1]));
          metric.boundary_order.push_back(static_cast<int32_t>(metric.boundary.size()));
          metric.boundary.push_back({xyz[i], piece});
        }
        graded = true;
      }
      if (first_ring && !anchor.pole) {
        // A trim line's first ring chain closes the band between it and the
        // trim, whose triangles then join fixed points only, as a pole's fan;
        // open, triangles from the trim to kernel points beyond the ring
        // asked for points in the band, which admission refuses.
        for (int i = 0; i < count; ++i) {
          const int32_t a = ring_rows[static_cast<std::size_t>(i)];
          const int32_t b = ring_rows[static_cast<std::size_t>(i + 1)];
          if (a < 0 || b < 0 || chord_meets_segment(boundary, a, b, ring_uv[i], ring_uv[i + 1]))
            continue;
          segments.push_back(a);
          segments.push_back(b);
          protected_edges.push_back({a, b});
        }
      } else if (first_ring) {
        const PoleBoundary& pole = *anchor.pole;
        CadPoleSectors counts{static_cast<int32_t>(pole.use), 0, 0};
        const auto add_segment = [&](int32_t a, int32_t b) {
          for (std::size_t j = 0; j < segments.size(); j += 2)
            if ((segments[j] == a && segments[j + 1] == b) ||
                (segments[j] == b && segments[j + 1] == a))
              return;
          segments.push_back(a);
          segments.push_back(b);
        };
        const auto pole_row = [&](int i) {
          if (i == count)
            return boundary.edges[static_cast<std::size_t>(pole.first_vertex + pole.count - 1)]
                .vertices[1];
          return pole.first_vertex + i * pole.count / count;
        };
        for (int i = 0; i < count; ++i) {
          const int32_t a = ring_rows[static_cast<std::size_t>(i)];
          const int32_t b = ring_rows[static_cast<std::size_t>(i + 1)];
          if (a < 0 || b < 0 || chord_meets_segment(boundary, a, b, ring_uv[i], ring_uv[i + 1])) {
            ++counts.free;
            continue;
          }
          add_segment(a, b);
          const int32_t p = pole_row(i), q = pole_row(i + 1);
          const auto& puv = boundary.vertices[p].uv;
          const auto& quv = boundary.vertices[q].uv;
          if (chord_meets_triangle(boundary, {p, a, b}, {puv, ring_uv[i], ring_uv[i + 1]}) ||
              (p != q && chord_meets_triangle(boundary, {p, b, q}, {puv, ring_uv[i + 1], quv}))) {
            ++counts.free;
            continue;
          }
          add_segment(p, a);
          add_segment(q, b);
          if (p != q) add_segment(p, b);
          protected_edges.push_back({a, b});
          ++counts.fixed;
        }
        sectors.push_back(counts);
      }
    }
  }
  if (graded) finalize_boundary_tree(metric);
  for (std::size_t i = 0; i < boundary.vertices.size(); ++i)
    if (in_pole_zone(metric, boundary.vertices[i].uv.data())) fixed[i] = 1;
  return PHX_MC_OK;
}

// Pre-packed incident triangle for a single moving interior vertex v in
// `smooth`: cyclic ordering (v, u, w) preserves orient2d sign and keeps the
// opposite edge uw = w - u constant across all probes of v.
struct SmoothStarCell {
  int32_t cell;
  double chart_u[2];
  double chart_w[2];
  double pt_u[3];
  double pt_w[3];
  double uw[3];
  double len2_uw;
};

// Largest cosine over a vertex's star when it is <= `limit`, or infinity as
// soon as any corner exceeds `limit` or degenerates. Tests `star[hint]` first
// so repeated compass probes fail on the worst cell without evaluating the
// rest of the star; skips sqrt/division outside a narrow guard band around
// `limit` and `maximum` while returning the exact same binary64 value whenever
// the star passes.
double maximum_cosine_star(const std::vector<SmoothStarCell>& star, const double p[3], double limit,
                           std::size_t& hint) {
  const std::size_t count = star.size();
  if (count == 0) return -1.0;
  const double inf = std::numeric_limits<double>::infinity();
  const bool finite_limit = std::isfinite(limit);
  const double limit2_hi = finite_limit && limit > 0.0 ? limit * limit * (1.0 + 1e-13) : 0.0;
  double maximum = -1.0;
  double max2_lo = 0.0;
  const std::size_t start = hint < count ? hint : 0;

  const auto eval_corner = [&](double ab, double den2) noexcept -> int {
    // Returns: 1 = reject (> limit or degenerate), 0 = ok.
    if (!(den2 > 0.0)) return 1;
    if (ab <= 0.0 && maximum >= 0.0) {
      if (finite_limit && limit < 0.0) return 1;
      return 0;
    }
    if (ab > 0.0) {
      const double ab2 = ab * ab;
      if (finite_limit) {
        if (limit <= 0.0) return 1;
        if (ab2 > limit2_hi * den2) return 1;
      }
      if (maximum > 0.0 && ab2 < max2_lo * den2) return 0;
    }
    const double c = ab / std::sqrt(den2);
    if (!(c <= limit)) return 1;
    if (c > maximum) {
      maximum = c;
      max2_lo = maximum > 0.0 ? maximum * maximum * (1.0 - 1e-13) : 0.0;
    }
    return 0;
  };

  for (std::size_t step = 0; step < count; ++step) {
    const std::size_t idx = (start + step) < count ? (start + step) : (start + step - count);
    const SmoothStarCell& sc = star[idx];
    const double vu0 = sc.pt_u[0] - p[0], vu1 = sc.pt_u[1] - p[1], vu2 = sc.pt_u[2] - p[2];
    const double vw0 = sc.pt_w[0] - p[0], vw1 = sc.pt_w[1] - p[1], vw2 = sc.pt_w[2] - p[2];
    const double len2_vu = vu0 * vu0 + vu1 * vu1 + vu2 * vu2;
    const double len2_vw = vw0 * vw0 + vw1 * vw1 + vw2 * vw2;
    // Corner at v: a = u - v = vu, b = w - v = vw.
    if (eval_corner(vu0 * vw0 + vu1 * vw1 + vu2 * vw2, len2_vu * len2_vw)) {
      hint = idx;
      return inf;
    }
    // Corner at u: a = w - u = uw, b = v - u = -vu -> dot(a, b) = -dot(uw, vu).
    if (eval_corner(-(sc.uw[0] * vu0 + sc.uw[1] * vu1 + sc.uw[2] * vu2), sc.len2_uw * len2_vu)) {
      hint = idx;
      return inf;
    }
    // Corner at w: a = v - w = -vw, b = u - w = -uw -> dot(a, b) = dot(vw, uw).
    if (eval_corner(vw0 * sc.uw[0] + vw1 * sc.uw[1] + vw2 * sc.uw[2], len2_vw * sc.len2_uw)) {
      hint = idx;
      return inf;
    }
  }
  return maximum;
}

// Cells among `cells` whose stored triangle fails the kernel's stored size
// test (cad_refine2d.hpp, stored_size: half the rounding allowance, a
// constrained side of length >= sqrt(2) h exempt).
int32_t stored_size_failures(const SurfaceTriangulation& surface, const std::vector<int32_t>& cells,
                             double h) {
  int32_t failures = 0;
  for (const int32_t cell : cells) {
    const auto& t = surface.cells[cell];
    const double* p[3] = {surface.points.data() + 3 * t[0], surface.points.data() + 3 * t[1],
                          surface.points.data() + 3 * t[2]};
    bool exempt = false;
    for (int k = 0; k < 3 && !exempt; ++k) {
      if (!surface.constrained[cell][k]) continue;
      const double* a = p[(k + 1) % 3];
      const double* b = p[(k + 2) % 3];
      double length2 = 0.0;
      for (int i = 0; i < 3; ++i)
        length2 += (b[i] - a[i]) * (b[i] - a[i]);
      exempt = length2 >= 2 * h * h;
    }
    if (exempt) continue;
    failures += stored_size_fails(p[0], p[1], p[2], h);
  }
  return failures;
}

// Largest metric circumradius over cells (centroid metric, as the chart
// kernel's size test); infinity on a degenerate or invalid cell. Stops at the
// first cell past `bound`, returning that cell's radius.
double maximum_metric_radius(FaceMetric& metric, const SurfaceTriangulation& surface,
                             const std::vector<int32_t>& cells, double bound, std::size_t& hint) {
  const std::size_t count = cells.size();
  if (count == 0) return 0.0;
  const bool bounded = std::isfinite(bound);
  const double bound2_lo = bounded ? bound * bound * (1.0 - 1e-13) : 0.0;
  const std::size_t start = bounded && hint < count ? hint : 0;
  double maximum = 0.0;
  for (std::size_t step = 0; step < count; ++step) {
    const std::size_t idx = (start + step) < count ? (start + step) : (start + step - count);
    const int32_t cell = cells[idx];
    const auto& t = surface.cells[cell];
    const double* a = surface.chart(t[0]);
    const double* b = surface.chart(t[1]);
    const double* c = surface.chart(t[2]);
    const double centroid[2] = {(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0};
    const CadMetric2D m = face_metric(centroid, &metric);
    const double x = b[0] - a[0], y = b[1] - a[1], u = c[0] - a[0], v = c[1] - a[1];
    const double bx = m.uu * x + m.uv * y, by = m.uv * x + m.vv * y;
    const double cx = m.uu * u + m.uv * v, cy = m.uv * u + m.vv * v;
    const double bb = x * bx + y * by, cc = u * cx + v * cy;
    const double determinant = bx * cy - by * cx;
    const double dx = (bb * cy - cc * by) / (2 * determinant);
    const double dy = (bx * cc - cx * bb) / (2 * determinant);
    const double radius2 = dx * (m.uu * dx + m.uv * dy) + dy * (m.uv * dx + m.vv * dy);
    if (!std::isfinite(radius2)) {
      hint = idx;
      return std::numeric_limits<double>::infinity();
    }
    maximum = std::max(maximum, radius2);
    if (bounded && radius2 >= bound2_lo && std::sqrt(radius2) > bound) {
      hint = idx;
      break;
    }
  }
  return std::sqrt(maximum);
}

// Moves of free interior vertices, each guarded: the chart star stays
// positively oriented and keeps the kernel's size bound (metric circumradius
// <= 1/sqrt(2), on which the fidelity bound rests, or a star already past it).
// 1. The inverse-distance neighbor centroid (first two passes), kept when
//    the star's worst 3D angle does not drop.
// 2. Below the kernel's angle-pass target (halfway between
//    min_angle_degrees and 60), a compass search on the star's worst 3D
//    angle: eight chart directions from a quarter of the shortest incident
//    chart edge, halved four times, best strict improvement per step. This
//    lifts the fans at fixed curve vertices, which hold the smallest angles
//    after refinement (measured on the quadric: every narrow triangle had its
//    smallest angle at a curve vertex).
// 3. While the longest incident edge exceeds one in the face metric (the
//    size h; its sag is the mesh-to-surface distance), a step of 1/4, 1/8 or
//    1/16 toward its far end, the first that shortens it without the worst
//    angle dropping below the target or its current value.
// Passes revisit the vertices that moved or neighbor a move, until none
// moves (at most eight).
void smooth(FaceMetric& metric, const std::vector<uint8_t>& fixed, double min_angle_degrees,
            std::vector<CadFaceVertex>& vertices, SurfaceTriangulation& surface,
            std::vector<double>& tensors) {
  std::vector<std::vector<int32_t>> incident(vertices.size());
  for (std::size_t cell = 0; cell < surface.cells.size(); ++cell) {
    for (const int32_t v : surface.cells[cell])
      incident[v].push_back(static_cast<int32_t>(cell));
  }
  // Precompute sorted unique neighbors once (topology never changes in smooth).
  std::vector<uint32_t> neighbor_offsets(vertices.size() + 1, 0U);
  std::vector<int32_t> neighbor_ids;
  {
    std::vector<int32_t> scratch;
    for (std::size_t v = 0; v < vertices.size(); ++v) {
      neighbor_offsets[v] = static_cast<uint32_t>(neighbor_ids.size());
      if (vertices[v].dimension != 2 || fixed[v] || incident[v].empty()) continue;
      scratch.clear();
      for (const int32_t cell : incident[v])
        for (const int32_t u : surface.cells[cell])
          if (u != static_cast<int32_t>(v)) scratch.push_back(u);
      std::sort(scratch.begin(), scratch.end());
      scratch.erase(std::unique(scratch.begin(), scratch.end()), scratch.end());
      neighbor_ids.insert(neighbor_ids.end(), scratch.begin(), scratch.end());
    }
    neighbor_offsets[vertices.size()] = static_cast<uint32_t>(neighbor_ids.size());
  }
  const double target_cos = std::cos((min_angle_degrees + 60.0) * 3.14159265358979323846 / 360.0);
  // The visited vertex's chart at the visit's start.
  std::array<double, 2> visit_start{};
  // The visited star's pole_boundary_overruns at the visit's start (-1: not
  // computed yet).
  int32_t star_overruns = -1;
  std::vector<SmoothStarCell> star;
  std::size_t cosine_hint = 0;
  std::size_t radius_hint = 0;
  // The size guard for v at its current chart: false when the star's radius
  // exceeds both the kernel's bound and the star's radius at the visit start.
  // `previous_radius` (that start radius) < 0 is computed on first need;
  // infinity (a degenerate star) skips the guard.
  const auto fits = [&](std::size_t v, double& previous_radius) {
    if (!std::isfinite(previous_radius)) return true;
    constexpr double bound = 0.70710678118654752440;
    // Within the kernel's bound the move passes whatever the start was, so
    // the start radius is evaluated only past it.
    double radius = maximum_metric_radius(
        metric, surface, incident[v],
        previous_radius < 0.0 ? bound : std::max(bound, previous_radius), radius_hint);
    if (!(radius > bound)) return true;
    if (previous_radius < 0.0) {
      // The star's radius at the visit's start (no move is kept before the
      // first size check).
      const std::array<double, 2> chart{surface.charts[2 * v], surface.charts[2 * v + 1]};
      std::copy(visit_start.begin(), visit_start.end(), surface.charts.begin() + 2 * v);
      previous_radius = maximum_metric_radius(metric, surface, incident[v],
                                              std::numeric_limits<double>::infinity(), radius_hint);
      std::copy(chart.begin(), chart.end(), surface.charts.begin() + 2 * v);
      if (!std::isfinite(previous_radius)) return true;
      if (previous_radius > bound)
        radius = maximum_metric_radius(metric, surface, incident[v], previous_radius, radius_hint);
    }
    return !(radius > std::max(bound, previous_radius));
  };
  // Moves v to `chart` when the orientation holds and the star's worst cosine
  // is at most `limit` (and, with `sized`, the size guard holds); returns the
  // new worst cosine, or infinity (v unchanged).
  const auto attempt = [&](std::size_t v, const double chart[2], double limit,
                           double& previous_radius, bool sized) {
    // The chart orientation needs no surface evaluation or state write: checked first.
    for (const SmoothStarCell& sc : star) {
      if (orient2d_filtered(chart, sc.chart_u, sc.chart_w) <= 0)
        return std::numeric_limits<double>::infinity();
    }
    std::array<double, 3> xyz;
    if (!interior_position(metric, chart, xyz.data()))
      return std::numeric_limits<double>::infinity();
    const double quality = maximum_cosine_star(star, xyz.data(), limit, cosine_hint);
    if (!(quality <= limit)) return std::numeric_limits<double>::infinity();
    const std::array<double, 2> old_chart{surface.charts[2 * v], surface.charts[2 * v + 1]};
    const std::array<double, 3> old_point{surface.points[3 * v], surface.points[3 * v + 1],
                                          surface.points[3 * v + 2]};
    const auto reject = [&] {
      std::copy(old_chart.begin(), old_chart.end(), surface.charts.begin() + 2 * v);
      std::copy(old_point.begin(), old_point.end(), surface.points.begin() + 3 * v);
      return std::numeric_limits<double>::infinity();
    };
    std::copy_n(chart, 2, surface.charts.begin() + 2 * v);
    std::copy(xyz.begin(), xyz.end(), surface.points.begin() + 3 * v);
    if (sized && !fits(v, previous_radius)) return reject();
    // The stored size test may not fail on more star cells than before.
    const int32_t failures = stored_size_failures(surface, incident[v], metric.size);
    if (failures > 0) {
      std::copy(old_point.begin(), old_point.end(), surface.points.begin() + 3 * v);
      const int32_t before = stored_size_failures(surface, incident[v], metric.size);
      std::copy(xyz.begin(), xyz.end(), surface.points.begin() + 3 * v);
      if (failures > before) return reject();
    }
    // Nor may more star cells have a pole-region boundary edge over tol
    // (pole_boundary_overruns) than at the visit's start: moves after the
    // kernel's splits made new ones (measured: a cap below 55.8 deg, h/r
    // 0.53, theta 0.9, two rows V3 refused).
    if (metric.pole_guard) {
      const int32_t overruns = pole_boundary_overruns(metric, surface, incident[v]);
      if (overruns > 0 && star_overruns < 0) {
        std::copy(visit_start.begin(), visit_start.end(), surface.charts.begin() + 2 * v);
        star_overruns = pole_boundary_overruns(metric, surface, incident[v]);
        std::copy_n(chart, 2, surface.charts.begin() + 2 * v);
      }
      if (overruns > 0 && overruns > star_overruns) return reject();
    }
    vertices[v].uv = {chart[0] / metric.scale_u, chart[1] / metric.scale_v};
    return quality;
  };
  // Face metric at each vertex as a 3D tensor (vertex_metric) for the edge
  // lengths of the long-edge step; initialized by caller and refreshed when moved.
  const auto refresh = [&](std::size_t v) {
    double* tensor = tensors.data() + 9 * v;
    const double isotropic = 1.0 / (metric.size * metric.size);
    for (int k = 0; k < 9; ++k)
      tensor[k] = k % 4 == 0 ? isotropic : 0.0;
    vertex_metric(metric, surface.chart(static_cast<int32_t>(v)), tensor);
  };
  // A vertex is visited while it or a neighbor moved in the previous pass.
  std::vector<uint8_t> active(vertices.size(), 1), next(vertices.size(), 0);
  for (int pass = 0; pass < 8; ++pass) {
    bool moved = false;
    std::fill(next.begin(), next.end(), 0);
    for (std::size_t v = 0; v < vertices.size(); ++v) {
      if (vertices[v].dimension != 2 || fixed[v] || incident[v].empty() || !active[v]) continue;
      const uint32_t nb_begin = neighbor_offsets[v];
      const uint32_t nb_end = neighbor_offsets[v + 1];
      const std::array<double, 2> start{surface.charts[2 * v], surface.charts[2 * v + 1]};
      visit_start = start;
      star_overruns = -1;
      cosine_hint = 0;
      radius_hint = 0;
      star.clear();
      star.reserve(incident[v].size());
      const int32_t vi = static_cast<int32_t>(v);
      for (const int32_t cell : incident[v]) {
        const auto& t = surface.cells[cell];
        int slot = 0;
        if (t[1] == vi)
          slot = 1;
        else if (t[2] == vi)
          slot = 2;
        const int32_t u = t[(slot + 1) % 3];
        const int32_t w = t[(slot + 2) % 3];
        const double* cu = surface.chart(u);
        const double* cw = surface.chart(w);
        const double* pu = surface.points.data() + 3 * static_cast<std::size_t>(u);
        const double* pw = surface.points.data() + 3 * static_cast<std::size_t>(w);
        const double uw0 = pw[0] - pu[0], uw1 = pw[1] - pu[1], uw2 = pw[2] - pu[2];
        star.push_back({cell,
                        {cu[0], cu[1]},
                        {cw[0], cw[1]},
                        {pu[0], pu[1], pu[2]},
                        {pw[0], pw[1], pw[2]},
                        {uw0, uw1, uw2},
                        uw0 * uw0 + uw1 * uw1 + uw2 * uw2});
      }
      [&] {
        const auto p = surface.point(vi);
        double sum = 0.0, chart[2] = {}, step = std::numeric_limits<double>::infinity();
        const double* own = surface.chart(vi);
        for (uint32_t ni = nb_begin; ni < nb_end; ++ni) {
          const int32_t u = neighbor_ids[ni];
          const auto d = surface.point(u) - p;
          const double length = std::sqrt(geometry::dot(d, d));
          const double* q = surface.chart(u);
          step = std::min(step, std::hypot(q[0] - own[0], q[1] - own[1]));
          if (!(length > 0.0)) continue;
          const double weight = 1.0 / length;
          chart[0] += weight * q[0];
          chart[1] += weight * q[1];
          sum += weight;
        }
        if (!(sum > 0.0)) return;
        chart[0] /= sum;
        chart[1] /= sum;
        double quality = maximum_cosine_star(star, surface.points.data() + 3 * v,
                                             std::numeric_limits<double>::infinity(), cosine_hint);
        double previous_radius = -1.0;
        // The first two passes smooth every vertex; later passes only search.
        if (pass < 2) {
          const double after = attempt(v, chart, quality, previous_radius, true);
          if (after <= quality) quality = after;
        }
        // Compass search on the star's worst cosine from a quarter of the
        // shortest incident chart edge, halved four times, over moves whose
        // worst cosine stays <= `limit`; v returns to its saved state between
        // probes.
        const double initial_step = 0.25 * step;
        double limit = std::numeric_limits<double>::infinity();
        std::array<double, 2> saved_chart{}, saved_uv{};
        std::array<double, 3> saved_point{};
        const auto save = [&] {
          saved_chart = {surface.charts[2 * v], surface.charts[2 * v + 1]};
          saved_point = {surface.points[3 * v], surface.points[3 * v + 1],
                         surface.points[3 * v + 2]};
          saved_uv = vertices[v].uv;
        };
        const auto restore = [&] {
          std::copy(saved_chart.begin(), saved_chart.end(), surface.charts.begin() + 2 * v);
          std::copy(saved_point.begin(), saved_point.end(), surface.points.begin() + 3 * v);
          vertices[v].uv = saved_uv;
        };
        const auto search = [&] {
          double current = quality;
          double width = initial_step;
          for (int level = 0; level < 5; ++level, width *= 0.5) {
            // The move just made at this width: probing back along it returns
            // to the worse previous position.
            int back_x = 0, back_y = 0;
            for (;;) {
              save();
              double best = current;
              double best_limit =
                  std::min(limit, std::nextafter(best, -std::numeric_limits<double>::infinity()));
              std::array<double, 2> best_chart{}, best_uv{};
              std::array<double, 3> best_point{};
              int best_x = 0, best_y = 0;
              for (int dx = -1; dx <= 1; ++dx)
                for (int dy = -1; dy <= 1; ++dy) {
                  if ((dx == 0 && dy == 0) || (dx == back_x && dy == back_y && (dx || dy)))
                    continue;
                  const double probe[2] = {saved_chart[0] + dx * width,
                                           saved_chart[1] + dy * width};
                  // Only a strictly better probe can be kept, so the costlier
                  // size guard runs only for those.
                  const double after = attempt(v, probe, best_limit, previous_radius, true);
                  if (!std::isfinite(after)) continue;
                  best = after;
                  best_limit = std::min(
                      limit, std::nextafter(best, -std::numeric_limits<double>::infinity()));
                  best_chart = {probe[0], probe[1]};
                  best_point = {surface.points[3 * v], surface.points[3 * v + 1],
                                surface.points[3 * v + 2]};
                  best_uv = vertices[v].uv;
                  best_x = dx;
                  best_y = dy;
                  restore();
                }
              if (!(best < current)) break;
              std::copy(best_chart.begin(), best_chart.end(), surface.charts.begin() + 2 * v);
              std::copy(best_point.begin(), best_point.end(), surface.points.begin() + 3 * v);
              vertices[v].uv = best_uv;
              current = best;
              back_x = -best_x;
              back_y = -best_y;
            }
          }
          return current;
        };
        if (!(step > 0.0) || !std::isfinite(step)) return;
        // First the worst 3D angle, while it is below the target.
        if (quality > target_cos) quality = search();
        // Then the longest incident edge in the face metric while it exceeds
        // one (the size h): its sag is what the distance row measures. The
        // worst angle may not drop below the target or its current value.
        int32_t far = -1;
        const auto longest = [&] {
          double maximum = 0.0;
          const auto here = surface.point(vi);
          const double* s = tensors.data() + 9 * v;
          for (uint32_t ni = nb_begin; ni < nb_end; ++ni) {
            const int32_t u = neighbor_ids[ni];
            const auto e = surface.point(u) - here;
            const double d[3] = {e.x, e.y, e.z};
            const double* t = tensors.data() + 9 * static_cast<std::size_t>(u);
            double length2 = 0.0;
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j)
                length2 += 0.5 * (s[3 * i + j] + t[3 * i + j]) * d[i] * d[j];
            if (!std::isfinite(length2)) length2 = std::numeric_limits<double>::infinity();
            if (length2 > maximum) maximum = length2, far = u;
          }
          return maximum;
        };
        // A step toward the far end of the longest edge (1/4, 1/8, 1/16 of
        // it), the first that shortens the longest edge (checked before the
        // costlier size guard).
        const double current = longest();
        if (!(current > 1.0) || far < 0) return;
        limit = std::max(quality, target_cos);
        save();
        const double* target = surface.chart(far);
        for (double fraction = 0.25; fraction >= 0.0625; fraction *= 0.5) {
          const double probe[2] = {saved_chart[0] + fraction * (target[0] - saved_chart[0]),
                                   saved_chart[1] + fraction * (target[1] - saved_chart[1])};
          if (!std::isfinite(attempt(v, probe, limit, previous_radius, false))) continue;
          if (longest() < current && fits(v, previous_radius)) break;
          restore();
        }
      }();
      if (surface.charts[2 * v] == start[0] && surface.charts[2 * v + 1] == start[1]) continue;
      moved = true;
      refresh(v);
      next[v] = 1;
      for (uint32_t ni = nb_begin; ni < nb_end; ++ni)
        next[static_cast<std::size_t>(neighbor_ids[ni])] = 1;
    }
    if (!moved && pass >= 1) break;
    // The second pass smooths every vertex again.
    if (pass == 0)
      std::fill(active.begin(), active.end(), 1);
    else
      active.swap(next);
  }
}

}  // namespace

bool pole_zone_curvature(const cad::CadGeometry& geometry, int32_t face,
                         cad::EvaluationWorkspace& workspace, double& kappa) {
  const auto& model = geometry.model();
  const double inf = std::numeric_limits<double>::infinity();
  double low[2] = {inf, inf}, high[2] = {-inf, -inf};
  for (int64_t loop = 0; loop < model.loop_count; ++loop) {
    if (model.loop_surfaces[loop] != face) continue;
    for (int64_t use = model.loop_use_offsets[loop]; use < model.loop_use_offsets[loop + 1]; ++use)
      for (int k = 0; k < 2; ++k) {
        std::array<double, 2> uv;
        if (!chart_point(geometry, use, model.use_ranges[2 * use + k], workspace, uv)) return false;
        for (int axis = 0; axis < 2; ++axis) {
          low[axis] = std::min(low[axis], uv[axis]);
          high[axis] = std::max(high[axis], uv[axis]);
        }
      }
  }
  const double middle[2] = {0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1])};
  double jet[18];
  cad::SurfaceDifferential differential;
  if (!geometry.jets(geometry.surface_node(face), middle, 2, jet, workspace) ||
      !cad::surface_differential(jet, differential))
    return false;
  kappa = std::max(std::abs(differential.curvatures[0]), std::abs(differential.curvatures[1]));
  return std::isfinite(kappa);
}

namespace {

// The frame vectors e1, e2, a and radius r of a sphere chart node
// (SphereChart's families), or false.
bool sphere_frame(const cad::CadGeometry& geometry, int32_t index, double e1[3], double e2[3],
                  double a[3], double& radius) {
  static const int32_t kSphere = cad::template_index("sphere");
  static const int32_t kCircle = cad::template_index("circle3");
  const cad::Node& node = geometry.node(index);
  if (node.kind == PHX_MC_CAD_NODE_TEMPLATE) {
    if (node.integers[0] != kSphere || node.real_count != 13) return false;
    for (int i = 0; i < 3; ++i) {
      e1[i] = node.reals[3 + i];
      e2[i] = node.reals[6 + i];
      a[i] = node.reals[9 + i];
    }
    radius = node.reals[12];
    return true;
  }
  if (node.kind == PHX_MC_CAD_NODE_AFFINE && node.integers[1] == 3) {
    double x[3][3];
    if (!sphere_frame(geometry, static_cast<int32_t>(node.integers[0]), x[0], x[1], x[2], radius))
      return false;
    double* out[3] = {e1, e2, a};
    for (int v = 0; v < 3; ++v)
      for (int r = 0; r < 3; ++r)
        out[v][r] = node.reals[3 * r] * x[v][0] + node.reals[3 * r + 1] * x[v][1] +
                    node.reals[3 * r + 2] * x[v][2];
    return true;
  }
  if (node.kind != PHX_MC_CAD_NODE_REVOLUTION) return false;
  const cad::Node& curve = geometry.node(static_cast<int32_t>(node.integers[0]));
  if (curve.kind != PHX_MC_CAD_NODE_TEMPLATE || curve.integers[0] != kCircle ||
      curve.real_count != 10)
    return false;
  const double *origin = node.reals, *axis = node.reals + 3, *center = curve.reals;
  const double *first = curve.reals + 3, *second = curve.reals + 6;
  int k = -1;
  for (int i = 0; i < 3; ++i)
    if (std::abs(axis[i]) == 1.0) k = i;
  if (k < 0 || first[k] != 0.0) return false;
  for (int i = 0; i < 3; ++i)
    if (i != k && (axis[i] != 0.0 || second[i] != 0.0 || center[i] != origin[i])) return false;
  for (int i = 0; i < 3; ++i) {
    e1[i] = i == k ? 0.0 : first[i];
    e2[i] = 0.0;
    a[i] = i == k ? second[i] : 0.0;
  }
  const int p = (k + 1) % 3, q = (k + 2) % 3;
  e2[q] = axis[k] * first[p];
  e2[p] = -axis[k] * first[q];
  radius = curve.reals[9];
  return true;
}

}  // namespace

bool sphere_chart(const cad::CadGeometry& geometry, int32_t face, SphereChart& chart) {
  double e1[3], e2[3], a[3], radius = 0.0;
  if (!sphere_frame(geometry, geometry.surface_node(face), e1, e2, a, radius)) return false;
  const auto dot = [](const double* x, const double* y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  };
  const double g11 = dot(e1, e1), g12 = dot(e1, e2), g22 = dot(e2, e2);
  chart.radius = std::abs(radius);
  chart.equator = std::sqrt(0.5 * (g11 + g22) + std::hypot(0.5 * (g11 - g22), g12));
  chart.pole = std::sqrt(dot(a, a));
  const double g13 = std::abs(dot(e1, a)), g23 = std::abs(dot(e2, a));
  chart.frame = std::sqrt(
      std::max({g11 + std::abs(g12) + g13, std::abs(g12) + g22 + g23, g13 + g23 + dot(a, a)}));
  return std::isfinite(chart.radius) && std::isfinite(chart.equator) && std::isfinite(chart.pole) &&
         std::isfinite(chart.frame) && chart.radius > 0.0;
}

void sphere_chart_hessian(const SphereChart& chart, double v0, double v1, double bound[3]) {
  double cosine = 0.0, sine = 0.0;
  trig_maxima(v0, v1, cosine, sine);
  bound[0] = chart.radius * chart.equator * cosine;
  bound[1] = chart.radius * chart.equator * sine;
  bound[2] = chart.radius * (chart.equator * cosine + chart.pole * sine);
}

double polar_trim_band(const SphereChart& chart, double line, double direction, double span,
                       double budget) {
  double band = 0.0, bound[3];
  for (int pass = 0; pass < 2; ++pass) {
    sphere_chart_hessian(chart, line, line + direction * band, bound);
    const double room = budget - bound[0] * span * span;
    if (!(room > 0.0)) return std::numeric_limits<double>::infinity();
    const double linear = bound[1] * span;
    // The cancellation-free root of C b^2 + 2 B span b - room = 0.
    band = room / (linear + std::sqrt(linear * linear + bound[2] * room));
  }
  return band;
}

double polar_row_span(const SphereChart& chart, double v0, double v1, double budget) {
  double bound[3];
  sphere_chart_hessian(chart, v0, v1, bound);
  const double gap = std::abs(v1 - v0);
  const double room = budget - bound[2] * gap * gap;
  if (!(room > 0.0)) return 0.0;
  const double linear = bound[1] * gap;
  // The cancellation-free root of A D_u^2 + 2 B gap D_u - room = 0.
  return room / (linear + std::sqrt(linear * linear + bound[0] * room));
}

double polar_trim_span(const SphereChart& chart, double line, double direction, double aspect,
                       double budget) {
  double bound[3];
  // The span with D_v = aspect D_u at the bound.
  const auto span = [&]() {
    return std::sqrt(budget / (bound[0] + 2.0 * bound[1] * aspect + bound[2] * aspect * aspect));
  };
  sphere_chart_hessian(chart, line, line, bound);
  if (!(bound[0] > 0.0) || !(aspect > 0.0)) return std::numeric_limits<double>::infinity();
  const double span0 = span();
  sphere_chart_hessian(chart, line, line + direction * aspect * span0, bound);
  return span();
}

bool polar_trim_line(const cad::CadGeometry& geometry, int32_t face, double line,
                     cad::EvaluationWorkspace& workspace, SphereChart& chart, double& direction) {
  if (!sphere_chart(geometry, face, chart)) return false;
  const auto& model = geometry.model();
  const double inf = std::numeric_limits<double>::infinity();
  double low[2] = {inf, inf}, high[2] = {-inf, -inf};
  std::vector<int64_t> poles;
  for (int64_t loop = 0; loop < model.loop_count; ++loop) {
    if (model.loop_surfaces[loop] != face) continue;
    for (int64_t use = model.loop_use_offsets[loop]; use < model.loop_use_offsets[loop + 1];
         ++use) {
      if (model.use_kinds[use] == 1) poles.push_back(use);
      for (int k = 0; k < 2; ++k) {
        std::array<double, 2> uv;
        if (!chart_point(geometry, use, model.use_ranges[2 * use + k], workspace, uv)) return false;
        for (int axis = 0; axis < 2; ++axis) {
          low[axis] = std::min(low[axis], uv[axis]);
          high[axis] = std::max(high[axis], uv[axis]);
        }
      }
    }
  }
  int64_t turns = 0;
  const double period = model.surface_periods[2 * face];
  if (!(period > 0.0) || exact_turn(low[0], high[0], period, turns) != 1 || turns != 1 ||
      (line != low[1] && line != high[1]))
    return false;
  // A chart pole on the line (a pole use there) is a pole, not a trim.
  for (const int64_t use : poles) {
    std::array<double, 2> uv;
    if (!chart_point(geometry, use, model.use_ranges[2 * use], workspace, uv) || uv[1] == line)
      return false;
  }
  direction = 0.5 * (low[1] + high[1]) > line ? 1.0 : -1.0;
  if (!(direction * line < 0.0)) return false;
  // The face stage's ratio test, in its scaled chart (prepare_metric's
  // power-of-two scale of u from the first form at the box middle).
  const double middle[2] = {0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1])};
  double jet[18];
  cad::SurfaceDifferential differential;
  if (!geometry.jets(geometry.surface_node(face), middle, 2, jet, workspace) ||
      !cad::surface_differential(jet, differential))
    return false;
  const int exponent = static_cast<int>(std::nearbyint(
      std::log2(std::sqrt(differential.first_form[0] / differential.first_form[2]))));
  const double scale = std::ldexp(1.0, exponent);
  const double at[2] = {middle[0], line};
  if (!geometry.jets(geometry.surface_node(face), at, 1, jet, workspace)) return false;
  const double su = (jet[3] * jet[3] + jet[4] * jet[4] + jet[5] * jet[5]) / (scale * scale);
  const double sv = jet[6] * jet[6] + jet[7] * jet[7] + jet[8] * jet[8];
  return su < 0.5 * sv;
}

struct CadFaceStage {
  const cad::CadGeometry* geometry = nullptr;
  int32_t face = -1;
  double size = 0.0;
  FaceBoundary boundary;
  FaceMetric metric;
  std::vector<double> points;
  std::vector<double> holes;
  std::vector<uint8_t> fixed;
  std::vector<int32_t> segments;
  int64_t omitted_pole_points = 0;
  std::vector<CadPoleSectors> pole_sectors;
  std::vector<std::array<int32_t, 2>> protected_pole_edges;
  int64_t periodic_corner_gaps = 0;
  uint64_t max_periodic_corner_gap_ulps = 0;
  CadRefine2DResult refined;
  int32_t refined_status = PHX_MC_OK;
  std::vector<phx_mc_cad_face_failure> refinement_failures;
};

void CadFaceStageDeleter::operator()(CadFaceStage* stage) const noexcept { delete stage; }

namespace {

int32_t collect_refinement_failures(const cad::CadGeometry& geometry,
                                    const CadCurveDiscretization& curves, int32_t face,
                                    const FaceBoundary& boundary, const FaceMetric& metric,
                                    const CadRefine2DResult& refined,
                                    std::vector<phx_mc_cad_face_failure>& out,
                                    bool& has_curve_encroachment) {
  out.clear();
  has_curve_encroachment = false;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto& model = geometry.model();
  const auto& tri = refined.triangulation;
  out.reserve(refined.unresolved.size());
  for (const auto& failure : refined.unresolved) {
    phx_mc_cad_face_failure record{};
    record.face = face;
    record.loop = record.use = record.axis = -1;
    record.reason = PHX_MC_CAD_FACE_REFINEMENT;
    record.triangle = failure.triangle;
    record.bad_size = failure.bad_size;
    record.bad_angle = failure.bad_angle;
    record.refusal_kind = static_cast<int32_t>(failure.refusal);
    record.curve = record.curve_segment = -1;
    record.candidate_uv[0] = record.candidate_uv[1] = nan;
    record.segment_parameters[0] = record.segment_parameters[1] = nan;
    if (failure.refusal != CadRefine2DRefusal::none) {
      record.candidate_uv[0] = failure.candidate[0] / metric.scale_u;
      record.candidate_uv[1] = failure.candidate[1] / metric.scale_v;
    }
    const auto& cell = tri.triangles[static_cast<std::size_t>(failure.triangle)];
    for (int k = 0; k < 3; ++k) {
      const double* point = tri.point(cell.v[k]);
      record.triangle_uv[2 * k] = point[0] / metric.scale_u;
      record.triangle_uv[2 * k + 1] = point[1] / metric.scale_v;
    }
    if (failure.segment >= 0 && static_cast<std::size_t>(failure.segment) < boundary.edges.size()) {
      const auto& edge = boundary.edges[static_cast<std::size_t>(failure.segment)];
      record.use = edge.use;
      record.curve = edge.curve;
      record.segment_parameters[0] = edge.parameters[0];
      record.segment_parameters[1] = edge.parameters[1];
      for (int64_t loop = 0; loop < model.loop_count; ++loop)
        if (edge.use >= model.loop_use_offsets[loop] &&
            edge.use < model.loop_use_offsets[loop + 1]) {
          record.loop = static_cast<int32_t>(loop);
          break;
        }
      if (edge.curve >= 0) {
        const int64_t first = curves.offsets[edge.curve];
        const int64_t last = curves.offsets[edge.curve + 1];
        const double s = std::min(edge.parameters[0], edge.parameters[1]);
        const double* found =
            std::lower_bound(curves.parameters + first, curves.parameters + last, s);
        if (found == curves.parameters + last || *found != s ||
            found - curves.parameters - first >= last - first - 1)
          return PHX_MC_INTERNAL_ERROR;
        record.curve_segment = static_cast<int32_t>(found - curves.parameters - first);
        if (failure.refusal == CadRefine2DRefusal::encroachment) has_curve_encroachment = true;
      }
    }
    out.push_back(record);
  }
  return PHX_MC_OK;
}

CadRefine2DInput make_refine_input(CadFaceStage& stage, bool split) {
  CadRefine2DInput input;
  input.points = stage.points.data();
  input.point_count = static_cast<int32_t>(stage.points.size() / 2);
  input.segments = stage.segments.data();
  input.segment_count = static_cast<int32_t>(stage.segments.size() / 2);
  input.holes = stage.holes.data();
  input.hole_count = static_cast<int32_t>(stage.holes.size() / 2);
  input.point_cap = static_cast<int32_t>(std::min<int64_t>(
      kMaxMeshPoints, std::max<int64_t>(int64_t{input.point_count} * 100, 10000)));
  input.metric = face_metric;
  input.metric_context = &stage.metric;
  input.fixed_vertices = stage.fixed.data();
  input.admit_point = stage.metric.poles.empty() ? nullptr : admit_face_point;
  input.admit_context = &stage.metric;
  input.fixed_region = in_fixed_zone;
  input.fixed_region_context = &stage.metric;
  input.edge_split = split ? pole_boundary_split : nullptr;
  input.edge_split_context = &stage.metric;
  input.surface_position = face_position;
  input.surface_context = &stage.metric;
  input.stored_size = stage.size;
  return input;
}

int32_t postprocess_refined(CadFaceStage& stage, double min_angle_degrees,
                            SurfaceTriangulation& surface, std::vector<CadFaceVertex>& vertices,
                            std::vector<uint8_t>& mapped_fixed) {
  const auto& tri = stage.refined.triangulation;
  auto& metric = stage.metric;
  surface = SurfaceTriangulation{};
  surface.charts = tri.coordinates;
  surface.points.resize(3 * static_cast<std::size_t>(tri.vertex_count()));
  surface.normals.resize(3 * static_cast<std::size_t>(tri.vertex_count()), 0.0);
  vertices.assign(static_cast<std::size_t>(tri.vertex_count()), CadFaceVertex{});
  mapped_fixed.assign(static_cast<std::size_t>(tri.vertex_count()), 0);
  for (std::size_t i = 0; i < stage.fixed.size(); ++i) {
    const int32_t mapped = stage.refined.vertex_map[i];
    if (mapped < 0 || mapped >= tri.vertex_count()) return PHX_MC_INVALID_INPUT;
    mapped_fixed[mapped] |= stage.fixed[i];
  }
  for (int32_t i = 0; i < tri.vertex_count(); ++i) {
    const double* p = tri.point(i);
    vertices[i] = {{p[0] / metric.scale_u, p[1] / metric.scale_v}, 2, stage.face, -1};
    if (!face_position(&metric, p, surface.points.data() + 3 * i)) return PHX_MC_INVALID_INPUT;
  }
  for (std::size_t i = 0; i < stage.boundary.vertices.size(); ++i) {
    const int32_t mapped = stage.refined.vertex_map[i];
    if (mapped < 0 || mapped >= tri.vertex_count() || vertices[mapped].dimension != 2)
      return PHX_MC_INVALID_INPUT;
    // The hook's classified lookup is keyed by the input chart point.
    const double* p = tri.point(mapped);
    if (p[0] != stage.points[2 * i] || p[1] != stage.points[2 * i + 1])
      return PHX_MC_INTERNAL_ERROR;
    vertices[mapped] = stage.boundary.vertices[i];
  }
  for (std::size_t t = 0; t < tri.triangles.size(); ++t) {
    if (!tri.live[t] || !tri.region[t] || tri.is_ghost(static_cast<int32_t>(t))) continue;
    const auto& cell = tri.triangles[t];
    surface.cells.push_back({cell.v[0], cell.v[1], cell.v[2]});
    surface.constrained.push_back(
        {static_cast<int8_t>(tri.constraint(static_cast<int32_t>(t), 0) != -1),
         static_cast<int8_t>(tri.constraint(static_cast<int32_t>(t), 1) != -1),
         static_cast<int8_t>(tri.constraint(static_cast<int32_t>(t), 2) != -1)});
  }
  const int32_t prepare_status = surface.prepare();
  if (prepare_status != PHX_MC_OK) return prepare_status;
  // Where the fidelity tensor binds, the flips judge Delaunay in the face
  // metric (vertex tensors averaged by the sweep), so they keep the metric
  // shape the kernel built instead of undoing it in 3D (measured: plain 3D
  // flips left interior triangles past the theta * tol sag bound).
  // Reuse the computed tensors in `smooth` since `sweep` does not move vertices.
  std::vector<double> tensors(9 * static_cast<std::size_t>(tri.vertex_count()));
  bool binding = false;
  {
    const double isotropic = 1.0 / (metric.size * metric.size);
    for (int32_t i = 0; i < tri.vertex_count(); ++i) {
      double* tensor = tensors.data() + 9 * static_cast<std::size_t>(i);
      for (int k = 0; k < 9; ++k)
        tensor[k] = k % 4 == 0 ? isotropic : 0.0;
      binding |= vertex_metric(metric, tri.point(i), tensor);
    }
    if (binding) surface.metrics = std::move(tensors);
  }
  surface.sweep();
  if (binding) tensors = std::move(surface.metrics);
  smooth(metric, mapped_fixed, min_angle_degrees, vertices, surface, tensors);
  return stage.refined_status;
}

int32_t refine_face_stage_impl(const cad::CadGeometry& geometry,
                               const CadCurveDiscretization& curves, int32_t face, double size,
                               double tolerance, double theta,
                               std::vector<std::array<double, 2>>* metric_points,
                               std::vector<std::array<double, 5>>* position_calls,
                               bool graded_pole_rings, const cad::ProximityField* proximity,
                               CadFaceStagePtr& out_stage, CadFaceMesh& early_result,
                               bool& has_curve_encroachment) {
  out_stage.reset();
  early_result = CadFaceMesh{};
  has_curve_encroachment = false;
  if (face < 0 || face >= geometry.surface_count() || !(size > 0.0) || !(tolerance > 0.0) ||
      !(theta > 0.0) || !std::isfinite(size) || !std::isfinite(tolerance) || !std::isfinite(theta))
    return PHX_MC_INVALID_ARGUMENT;
  CadFaceStagePtr stage(new CadFaceStage{});
  stage->geometry = &geometry;
  stage->face = face;
  stage->size = size;
  cad::EvaluationWorkspace workspace;
  int32_t status = make_boundary(geometry, curves, face, workspace, stage->boundary, early_result);
  if (status != PHX_MC_OK) return status;
  stage->periodic_corner_gaps = early_result.periodic_corner_gaps;
  stage->max_periodic_corner_gap_ulps = early_result.max_periodic_corner_gap_ulps;
  stage->metric = FaceMetric{&geometry,
                             face,
                             size,
                             tolerance,
                             theta,
                             1.0,
                             1.0,
                             {},
                             {},
                             {},
                             {},
                             {},
                             {},
                             {},
                             {},
                             metric_points,
                             {},
                             position_calls,
                             graded_pole_rings,
                             proximity};
  if (position_calls) position_calls->clear();
  if (metric_points) metric_points->clear();
  status = prepare_metric(geometry, curves, face, stage->boundary, stage->metric);
  if (status != PHX_MC_OK) return status;

  auto& boundary = stage->boundary;
  auto& metric = stage->metric;
  stage->points.reserve(2 * boundary.vertices.size());
  for (const auto& vertex : boundary.vertices) {
    stage->points.push_back(vertex.uv[0] * metric.scale_u);
    stage->points.push_back(vertex.uv[1] * metric.scale_v);
  }
  std::vector<std::array<double, 2>> seeds(boundary.loops.size());
  for (std::size_t i = 0; i < boundary.loops.size(); ++i)
    if (!hole_seed(boundary, boundary.loops[i], seeds[i])) return PHX_MC_INVALID_INPUT;
  std::size_t outer = boundary.loops.size();
  for (std::size_t i = 0; i < boundary.loops.size(); ++i) {
    bool contains_all = true;
    for (std::size_t j = 0; j < boundary.loops.size(); ++j) {
      if (i == j) continue;
      bool contains_vertex = false;
      for (const int32_t row : boundary.loops[j]) {
        if (contains(boundary, boundary.loops[i], boundary.vertices[row].uv)) {
          contains_vertex = true;
          break;
        }
      }
      if (!contains_vertex) {
        contains_all = false;
        break;
      }
    }
    if (contains_all) {
      if (outer != boundary.loops.size()) return PHX_MC_INVALID_INPUT;
      outer = i;
    }
  }
  if (outer == boundary.loops.size()) return PHX_MC_INVALID_INPUT;
  for (std::size_t i = 0; i < boundary.loops.size(); ++i) {
    if (i == outer) continue;
    const auto& seed = seeds[i];
    stage->holes.push_back(seed[0] * metric.scale_u);
    stage->holes.push_back(seed[1] * metric.scale_v);
  }
  stage->fixed.assign(boundary.vertices.size(), 0);
  stage->segments = boundary.segments;
  status =
      seed_poles(geometry, boundary, outer, metric, stage->points, stage->fixed, stage->segments,
                 stage->pole_sectors, stage->protected_pole_edges, stage->omitted_pole_points);
  if (status != PHX_MC_OK) return status;
  if (stage->points.size() / 2 > static_cast<std::size_t>(kMaxMeshPoints) ||
      stage->segments.size() / 2 > static_cast<std::size_t>(kMaxMeshPoints) ||
      stage->holes.size() / 2 > static_cast<std::size_t>(kMaxMeshPoints))
    return PHX_MC_INDEX_RANGE_ERROR;
  metric.boundary_positions.resize(boundary.vertices.size());
  for (std::size_t i = 0; i < boundary.vertices.size(); ++i) {
    auto& entry = metric.boundary_positions[i];
    entry.first = {stage->points[2 * i], stage->points[2 * i + 1]};
    if (!classified_position(geometry, curves, face, boundary.vertices[i], workspace, entry.second))
      return PHX_MC_INVALID_INPUT;
  }
  std::sort(metric.boundary_positions.begin(), metric.boundary_positions.end());
  // V3's pole regions (pole_boundary_split): a sphere chart face whose
  // chords span a whole turn on u, one per pole.
  if (!boundary.poles.empty() && sphere_chart(geometry, face, metric.cap_chart)) {
    double low = boundary.vertices.front().uv[0], high = low;
    for (const CadFaceVertex& vertex : boundary.vertices) {
      low = std::min(low, vertex.uv[0]);
      high = std::max(high, vertex.uv[0]);
    }
    int64_t turns = 0;
    const double period = geometry.model().surface_periods[2 * face];
    if (period > 0.0 && exact_turn(low, high, period, turns) == 1 && turns == 1)
      for (const PoleBoundary& pole : boundary.poles)
        metric.cap_sigmas.push_back(boundary.vertices[pole.first_vertex].uv[1] > 0.0 ? 1.0 : -1.0);
  }
  CadRefine2DInput input = make_refine_input(*stage, false);
  metric.pole_guard = false;
  stage->refined = CadRefine2DResult{};
  stage->refined_status = cad_refine2d(input, stage->refined);
  if (stage->refined_status != PHX_MC_OK && stage->refined_status != PHX_MC_UNRESOLVED)
    return stage->refined_status;
  const int32_t collected =
      collect_refinement_failures(geometry, curves, face, boundary, metric, stage->refined,
                                  stage->refinement_failures, has_curve_encroachment);
  if (collected != PHX_MC_OK) return collected;
  const int32_t result_status = stage->refined_status;
  out_stage = std::move(stage);
  return result_status;
}

}  // namespace

int32_t cad_refine_face_stage(const cad::CadGeometry& geometry,
                              const CadCurveDiscretization& curves, int32_t face, double size,
                              double tolerance, double theta, CadFaceStagePtr& stage,
                              CadFaceMesh& early_result, bool& has_curve_encroachment,
                              bool graded_pole_rings, const cad::ProximityField* proximity) {
  return refine_face_stage_impl(geometry, curves, face, size, tolerance, theta, nullptr, nullptr,
                                graded_pole_rings, proximity, stage, early_result,
                                has_curve_encroachment);
}

std::size_t cad_face_stage_bytes(const CadFaceStage& stage) noexcept {
  const auto bytes = []<typename T>(const std::vector<T>& v) { return v.capacity() * sizeof(T); };
  const auto& tri = stage.refined.triangulation;
  return sizeof(stage) + bytes(stage.boundary.vertices) + bytes(stage.boundary.segments) +
         bytes(stage.boundary.edges) + bytes(stage.metric.boundary) +
         bytes(stage.metric.boundary_sorted) + bytes(stage.metric.boundary_tree) +
         bytes(stage.metric.chords) + bytes(stage.metric.chords_sorted) +
         bytes(stage.metric.chord_tree) + bytes(stage.metric.boundary_positions) +
         bytes(stage.points) + bytes(stage.holes) + bytes(stage.fixed) + bytes(stage.segments) +
         bytes(stage.refinement_failures) + bytes(tri.coordinates) + bytes(tri.triangles) +
         bytes(tri.live) + bytes(tri.region) + bytes(stage.refined.vertex_map) +
         bytes(stage.refined.unresolved);
}

const std::vector<phx_mc_cad_face_failure>& cad_face_stage_failures(
    const CadFaceStage& stage) noexcept {
  return stage.refinement_failures;
}

int32_t cad_finish_face_stage(CadFaceStage& stage, const CadCurveDiscretization& curves,
                              CadFaceMesh& result) {
  result = CadFaceMesh{};
  result.periodic_corner_gaps = stage.periodic_corner_gaps;
  result.max_periodic_corner_gap_ulps = stage.max_periodic_corner_gap_ulps;
  result.pole_sectors = std::move(stage.pole_sectors);
  result.protected_pole_edges = std::move(stage.protected_pole_edges);
  const CadRefine2DInput base_input = make_refine_input(stage, false);
  SurfaceTriangulation surface;
  std::vector<CadFaceVertex> vertices;
  std::vector<uint8_t> mapped_fixed;
  int32_t status =
      postprocess_refined(stage, base_input.min_angle_degrees, surface, vertices, mapped_fixed);
  if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
  bool rebuilt_split = false;
  // A mesh with a pole-region boundary edge over tol (V3 would charge its
  // rows that seam cap) is built again with the splits: the kernel's mesh
  // before the flips and moves has edges over the budget that they remove
  // (measured: the unit sphere at h 0.2, theta 1; splitting them changed
  // meshes V3 certified), so only the final mesh decides.
  if (!stage.metric.cap_sigmas.empty()) {
    std::vector<int32_t> cells(surface.cells.size());
    std::iota(cells.begin(), cells.end(), 0);
    if (pole_boundary_overruns(stage.metric, surface, cells) > 0) {
      CadRefine2DInput split_input = make_refine_input(stage, true);
      stage.metric.pole_guard = true;
      stage.refined = CadRefine2DResult{};
      stage.refined_status = cad_refine2d(split_input, stage.refined);
      if (stage.refined_status != PHX_MC_OK && stage.refined_status != PHX_MC_UNRESOLVED)
        return stage.refined_status;
      status = postprocess_refined(stage, split_input.min_angle_degrees, surface, vertices,
                                   mapped_fixed);
      if (status != PHX_MC_OK && status != PHX_MC_UNRESOLVED) return status;
      rebuilt_split = true;
    }
  }
  result.slivers.clear();
  result.triangles.clear();
  std::vector<std::pair<int32_t, int32_t>> pole_edges;
  for (const auto& edge : stage.boundary.edges) {
    if (edge.curve >= 0) continue;
    const int32_t a = stage.refined.vertex_map[edge.vertices[0]];
    const int32_t b = stage.refined.vertex_map[edge.vertices[1]];
    pole_edges.emplace_back(std::min(a, b), std::max(a, b));
  }
  std::sort(pole_edges.begin(), pole_edges.end());
  for (const auto& cell : surface.cells) {
    bool sliver = false;
    for (int i = 0; i < 3; ++i) {
      const int32_t a = cell[i], b = cell[(i + 1) % 3];
      if (std::binary_search(pole_edges.begin(), pole_edges.end(),
                             std::make_pair(std::min(a, b), std::max(a, b))))
        sliver = true;
    }
    if (sliver)
      result.slivers.push_back(cell);
    else
      result.triangles.push_back(cell);
  }
  if (rebuilt_split) {
    bool dummy_encroachment = false;
    const int32_t collected = collect_refinement_failures(
        *stage.geometry, curves, stage.face, stage.boundary, stage.metric, stage.refined,
        result.refinement_failures, dummy_encroachment);
    if (collected != PHX_MC_OK) return collected;
  } else {
    result.refinement_failures = std::move(stage.refinement_failures);
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  // The stored size guarantee on the emitted triangles (pole slivers aside,
  // fixed like the kernel's pole fans): a failure the kernel and the guarded
  // moves left (the 3D flips are not guarded) is a size refusal with its
  // chart triangle, and the face is unresolved.
  for (std::size_t c = 0; c < surface.cells.size(); ++c) {
    const auto& cell = surface.cells[c];
    bool sliver = false;
    for (int i = 0; i < 3; ++i) {
      const int32_t a = cell[i], b = cell[(i + 1) % 3];
      sliver |= std::binary_search(pole_edges.begin(), pole_edges.end(),
                                   std::make_pair(std::min(a, b), std::max(a, b)));
    }
    if (sliver || stored_size_failures(surface, {static_cast<int32_t>(c)}, stage.metric.size) == 0)
      continue;
    phx_mc_cad_face_failure record{};
    record.face = stage.face;
    record.loop = record.use = record.axis = -1;
    record.reason = PHX_MC_CAD_FACE_REFINEMENT;
    record.triangle = -1;
    record.bad_size = 1;
    record.refusal_kind = static_cast<int32_t>(CadRefine2DRefusal::none);
    record.curve = record.curve_segment = -1;
    record.candidate_uv[0] = record.candidate_uv[1] = nan;
    record.segment_parameters[0] = record.segment_parameters[1] = nan;
    for (int k = 0; k < 3; ++k) {
      record.triangle_uv[2 * k] = surface.chart(cell[k])[0] / stage.metric.scale_u;
      record.triangle_uv[2 * k + 1] = surface.chart(cell[k])[1] / stage.metric.scale_v;
    }
    result.refinement_failures.push_back(record);
    status = PHX_MC_UNRESOLVED;
  }
  result.vertices = std::move(vertices);
  result.boundary_edges = std::move(stage.boundary.edges);
  for (auto& edge : result.boundary_edges) {
    edge.vertices[0] = stage.refined.vertex_map[edge.vertices[0]];
    edge.vertices[1] = stage.refined.vertex_map[edge.vertices[1]];
  }
  for (auto& edge : result.protected_pole_edges) {
    edge[0] = stage.refined.vertex_map[edge[0]];
    edge[1] = stage.refined.vertex_map[edge[1]];
  }
  result.stats = stage.refined.stats;
  result.omitted_pole_points = stage.omitted_pole_points;
  return status;
}

int32_t cad_mesh_face(const cad::CadGeometry& geometry, const CadCurveDiscretization& curves,
                      int32_t face, double size, double tolerance, double theta,
                      CadFaceMesh& result, std::vector<std::array<double, 2>>* metric_points,
                      std::vector<std::array<double, 5>>* position_calls, bool graded_pole_rings,
                      const cad::ProximityField* proximity) {
  CadFaceStagePtr stage;
  bool has_curve_encroachment = false;
  const int32_t status = refine_face_stage_impl(geometry, curves, face, size, tolerance, theta,
                                                metric_points, position_calls, graded_pole_rings,
                                                proximity, stage, result, has_curve_encroachment);
  if (!stage) return status;
  return cad_finish_face_stage(*stage, curves, result);
}

}  // namespace phx::mc
