//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Exact arrangements of triangle surfaces over implicit points.
//
// Every point of the arrangement is either an input vertex or the intersection
// of three planes, each spanned by input vertices: the plane of an input
// triangle, or the plane through two input vertices parallel to a coordinate
// axis ("extruded" plane; two of them represent the line through an input
// edge).  An edge crossing a triangle's plane is a line-plane point, two
// coplanar edges cross in an edge-edge point, and two contact curves inside a
// triangle cross in a triple point of three triangle planes.  These are the
// explicit/implicit point families of M. Attene, "Indirect predicates for
// geometric constructions", Computer-Aided Design 126 (2020), and the
// arrangement follows the per-triangle construction of M. Cherchi, M. Livesu,
// R. Scateni and M. Attene, "Fast and robust mesh arrangements using
// floating-point arithmetic", ACM TOG 39(6) (2020); both are independently
// implemented here.
//
// An implicit point is carried by homogeneous coordinates (X, Y, Z, W) from
// Cramer's rule, polynomials of degree at most 7 in the input coordinates.
// Every predicate (orientation in a triangle's plane, coordinate order, point
// equality, plane side) is a polynomial sign.  It is decided by the dynamic
// forward-error filter of filtered.hpp and, when the filter cannot certify
// the sign, by exact dyadic big-integer arithmetic.  Floating-point expansions
// are not used for the fallback: triple-point predicates reach degree 20, whose
// expansion products underflow for ordinary binary64 inputs, while dyadic
// integers are exact for every finite input. Constraint topology and geometric
// classifications never depend on rounded coordinates. Publication uses exact
// nearest rounding with a rigorous max-norm bound and may choose a different
// exact-legal unconstrained cell diagonal to avoid a collapsed carrier ear.
// Remaining collapsed/inverted carriers are refused; distinct exact points
// are never merged to repair publication.
//
// Each triangle t is split independently in the coordinate plane that drops
// the dominant axis of its normal.  Its constraints are its three edges, the
// segment u ∩ plane(t) of every transversal candidate triangle u of another
// surface, and the edges of every coplanar candidate.  Constraints are split
// at every point lying in their relative interior and at every proper crossing
// (creating the triple/edge-edge points) until the planar graph is embedded;
// the part inside the closed triangle is triangulated by point insertion and
// Sloan's flip-based constraint recovery with exact orientations.  Points are
// finally welded across triangles by exact equality (candidate pairs from the
// rigorous rounding boxes), so all triangles sharing a point share one vertex.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <iterator>
#include <map>
#include <set>
#include <tuple>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "clip3d.hpp"
#include "dyadic.hpp"
#include "filtered.hpp"
#include "floating_point_mode.hpp"
#include "phydrax_meshcore.h"
#include "exact_scalar.hpp"
#include "geometry3.hpp"
#include "facet_coverage.hpp"
#include "surface_adapt.hpp"
#include "surface_certify.hpp"
#include "topology_keys.hpp"

namespace phx::mc {
bool FacetCoverageIndex::build(std::span<const std::array<int32_t, 4>> faces,
                               std::span<const int32_t> rows,
                               std::span<const FacetCoverageBounds> bounds) {
  valid_ = false;
  faces_ = {};
  rows_ = {};
  bounds_ = {};
  order_.clear();
  degenerate_.clear();
  nodes_.clear();
  if (faces.size() != rows.size() || faces.size() != bounds.size()) return false;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (rows[row] < 0 || static_cast<std::size_t>(rows[row]) != row) return false;
    for (int corner = 0; corner < 3; ++corner) {
      if (faces[row][corner] < 0) return false;
    }
  }
  faces_ = faces;
  rows_ = rows;
  bounds_ = bounds;
  order_.reserve(bounds.size());
  for (std::size_t row = 0; row < bounds.size(); ++row) {
    if (bounds[row].nondegenerate)
      order_.push_back(row);
    else
      degenerate_.push_back(row);
  }
  if (!order_.empty()) {
    nodes_.reserve(order_.size());
    build_node(0, order_.size(), 0);
  }
  valid_ = true;
  return true;
}

std::size_t FacetCoverageIndex::build_node(std::size_t begin, std::size_t end, unsigned depth) {
  const std::size_t absent = std::numeric_limits<std::size_t>::max();
  const auto& first = bounds_[order_[begin]];
  Node node{first.lower, first.upper, begin, end, absent, absent};
  for (std::size_t i = begin + 1; i < end; ++i) {
    const auto& box = bounds_[order_[i]];
    for (int axis = 0; axis < 3; ++axis) {
      node.lower[axis] = std::min(node.lower[axis], box.lower[axis]);
      node.upper[axis] = std::max(node.upper[axis], box.upper[axis]);
    }
  }
  const std::size_t slot = nodes_.size();
  nodes_.push_back(node);
  if (end - begin <= 8) return slot;
  const int axis = static_cast<int>(depth % 3);
  const std::size_t middle = begin + (end - begin) / 2;
  std::nth_element(order_.begin() + begin, order_.begin() + middle, order_.begin() + end,
                   [&](std::size_t a, std::size_t b) {
                     const double first_lower = bounds_[a].lower[axis];
                     const double second_lower = bounds_[b].lower[axis];
                     if (first_lower != second_lower) return first_lower < second_lower;
                     return a < b;
                   });
  const std::size_t left = build_node(begin, middle, depth + 1);
  const std::size_t right = build_node(middle, end, depth + 1);
  nodes_[slot].left = left;
  nodes_[slot].right = right;
  return slot;
}

void FacetCoverageIndex::collect(std::size_t slot, const std::array<double, 3>& lower,
                                 const std::array<double, 3>& upper,
                                 std::vector<std::size_t>& result) const {
  const Node& node = nodes_[slot];
  for (int axis = 0; axis < 3; ++axis) {
    if (node.upper[axis] < lower[axis] || upper[axis] < node.lower[axis]) return;
  }
  if (node.left != std::numeric_limits<std::size_t>::max()) {
    collect(node.left, lower, upper, result);
    collect(node.right, lower, upper, result);
    return;
  }
  for (std::size_t i = node.begin; i < node.end; ++i) {
    const std::size_t row = order_[i];
    const auto& box = bounds_[row];
    bool overlaps = true;
    for (int axis = 0; axis < 3 && overlaps; ++axis) {
      overlaps = !(box.upper[axis] < lower[axis] || upper[axis] < box.lower[axis]);
    }
    if (overlaps) result.push_back(row);
  }
}

void FacetCoverageIndex::candidates(const std::array<double, 3>& lower,
                                    const std::array<double, 3>& upper,
                                    std::vector<std::size_t>& result) const {
  result.assign(degenerate_.begin(), degenerate_.end());
  if (!nodes_.empty()) collect(0, lower, upper, result);
  std::sort(result.begin(), result.end());
}

namespace {

using exact::det3;
using exact::lift;

// ------------------------------------------------------------ implicit points

// kind 0: the plane through input vertices a, b, c; kind 1: the plane through
// a and b (a < b) parallel to coordinate axis `axis`.
struct PlaneDef {
  std::int64_t kind = 0;
  std::int64_t axis = 0;
  std::int64_t a = 0;
  std::int64_t b = 0;
  std::int64_t c = -1;

  std::array<std::int64_t, 5> key() const { return {kind, axis, a, b, c}; }
};

// Construction families of published points.
enum Construction : std::int8_t {
  kInputVertex = 0,
  kEdgePlane = 1,
  kEdgeEdge = 2,
  kTriplePlane = 3,
};

struct PointDef {
  bool implicit = false;
  std::int64_t vertex = -1;
  std::array<PlaneDef, 3> planes{};
};

template <class T>
void plane_value(const double* coords, const PlaneDef& plane, T normal[3], T& offset) {
  const double* a = coords + 3 * plane.a;
  const double* b = coords + 3 * plane.b;
  const T base[3] = {lift<T>(a[0]), lift<T>(a[1]), lift<T>(a[2])};
  const T first[3] = {lift<T>(b[0]) - base[0], lift<T>(b[1]) - base[1], lift<T>(b[2]) - base[2]};
  if (plane.kind == 0) {
    const double* c = coords + 3 * plane.c;
    const T second[3] = {lift<T>(c[0]) - base[0], lift<T>(c[1]) - base[1], lift<T>(c[2]) - base[2]};
    normal[0] = first[1] * second[2] - first[2] * second[1];
    normal[1] = first[2] * second[0] - first[0] * second[2];
    normal[2] = first[0] * second[1] - first[1] * second[0];
  } else {
    // first x e_axis
    const T zero = lift<T>(0.0);
    switch (plane.axis) {
      case 0:
        normal[0] = zero;
        normal[1] = first[2];
        normal[2] = -first[1];
        break;
      case 1:
        normal[0] = -first[2];
        normal[1] = zero;
        normal[2] = first[0];
        break;
      default:
        normal[0] = first[1];
        normal[1] = -first[0];
        normal[2] = zero;
        break;
    }
  }
  offset = normal[0] * base[0] + normal[1] * base[1] + normal[2] * base[2];
}

template <class T>
void homogeneous(const double* coords, const PointDef& point, T h[4]) {
  if (!point.implicit) {
    const double* x = coords + 3 * point.vertex;
    h[0] = lift<T>(x[0]);
    h[1] = lift<T>(x[1]);
    h[2] = lift<T>(x[2]);
    h[3] = lift<T>(1.0);
    return;
  }
  T n[3][3];
  T o[3];
  for (int row = 0; row < 3; ++row) {
    plane_value(coords, point.planes[row], n[row], o[row]);
  }
  h[3] = det3(n[0][0], n[0][1], n[0][2], n[1][0], n[1][1], n[1][2], n[2][0], n[2][1], n[2][2]);
  h[0] = det3(o[0], n[0][1], n[0][2], o[1], n[1][1], n[1][2], o[2], n[2][1], n[2][2]);
  h[1] = det3(n[0][0], o[0], n[0][2], n[1][0], o[1], n[1][2], n[2][0], o[2], n[2][2]);
  h[2] = det3(n[0][0], n[0][1], o[0], n[1][0], n[1][1], o[1], n[2][0], n[2][1], o[2]);
}

struct PoolPoint {
  PointDef def;
  std::int8_t construction = kInputVertex;
  Approx h[4];
  int w_sign = 1;
  std::vector<Dyadic> exact;
  double x[3] = {0.0, 0.0, 0.0};
  double bound = 0.0;  // max-norm distance of x from the exact point

  double lower(int axis) const {
    return bound == 0.0 ? x[axis] : geometry::next_down(x[axis] - bound);
  }

  double upper(int axis) const {
    return bound == 0.0 ? x[axis] : geometry::next_up(x[axis] + bound);
  }
};

// A refusal carrying its call status and the offending triangle.
struct Refusal {
  std::int32_t status;
  std::int64_t face;
};

// Point pool and exact predicates.  Pool ids [0, vertex_count) are the input
// vertices; implicit points are interned by their defining planes.
class Kernel {
 public:
  Kernel(const double* coords, std::int64_t vertex_count) : coords_(coords) {
    for (std::int64_t vertex = 0; vertex < vertex_count; ++vertex) {
      PoolPoint& point = pool_.emplace_back();
      point.def.vertex = vertex;
      homogeneous(coords_, point.def, point.h);
      for (int axis = 0; axis < 3; ++axis) {
        point.x[axis] = coords_[3 * vertex + axis];
      }
    }
  }

  std::int64_t size() const { return static_cast<std::int64_t>(pool_.size()); }
  const PoolPoint& point(std::int64_t id) const { return pool_[static_cast<std::size_t>(id)]; }
  bool is_input(std::int64_t id) const { return !pool_[static_cast<std::size_t>(id)].def.implicit; }

  std::int64_t intern(PointDef def, std::int8_t construction, std::int64_t face) {
    def.implicit = true;
    std::sort(def.planes.begin(), def.planes.end(),
              [](const PlaneDef& left, const PlaneDef& right) { return left.key() < right.key(); });
    std::array<std::int64_t, 15> key{};
    for (int row = 0; row < 3; ++row) {
      const auto part = def.planes[row].key();
      std::copy(part.begin(), part.end(), key.begin() + 5 * row);
    }
    const auto found = interned_.find(key);
    if (found != interned_.end()) {
      return found->second;
    }
    const std::int64_t id = size();
    PoolPoint& point = pool_.emplace_back();
    point.def = def;
    point.construction = construction;
    homogeneous(coords_, def, point.h);
    const int w = decide([&]<class T>() -> T { return hom<T>(id)[3]; });
    if (w == 0) {
      // Defining planes are independent by construction (proper crossings,
      // strictly separated edge ends); a singular system is a kernel defect.
      throw Refusal{PHX_MC_INTERNAL_ERROR, face};
    }
    point.w_sign = w;
    round(point, id);
    interned_.emplace(key, id);
    return id;
  }

  // Sign of det[(p_i, p_j, 1), (q_i, q_j, 1), (r_i, r_j, 1)].
  int orient2d(std::int64_t p, std::int64_t q, std::int64_t r, int i, int j) {
    const int sign = decide([&]<class T>() -> T {
      const T* a = hom<T>(p);
      const T* b = hom<T>(q);
      const T* c = hom<T>(r);
      return det3(a[i], a[j], a[3], b[i], b[j], b[3], c[i], c[j], c[3]);
    });
    return sign * w(p) * w(q) * w(r);
  }

  // Publication certification only: topology remains over the implicit
  // points. A rounded carrier must preserve its certified planar orientation.
  int rounded_orient2d(std::int64_t p, std::int64_t q, std::int64_t r, int i, int j) {
    const double* a = point(p).x;
    const double* b = point(q).x;
    const double* c = point(r).x;
    return decide([&]<class T>() -> T {
      return (lift<T>(a[i]) - lift<T>(c[i])) * (lift<T>(b[j]) - lift<T>(c[j])) -
             (lift<T>(a[j]) - lift<T>(c[j])) * (lift<T>(b[i]) - lift<T>(c[i]));
    });
  }

  // Sign of p_axis - q_axis.
  int compare(std::int64_t p, std::int64_t q, int axis) {
    const int sign = decide([&]<class T>() -> T {
      const T* a = hom<T>(p);
      const T* b = hom<T>(q);
      return a[axis] * b[3] - b[axis] * a[3];
    });
    return sign * w(p) * w(q);
  }

  bool equal(std::int64_t p, std::int64_t q) {
    if (p == q) {
      return true;
    }
    const PoolPoint& a = point(p);
    const PoolPoint& b = point(q);
    if (!a.def.implicit && !b.def.implicit) {
      return a.x[0] == b.x[0] && a.x[1] == b.x[1] && a.x[2] == b.x[2];
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (a.upper(axis) < b.lower(axis) || b.upper(axis) < a.lower(axis)) {
        return false;
      }
    }
    for (int axis = 0; axis < 3; ++axis) {
      if (compare(p, q, axis) != 0) {
        return false;
      }
    }
    return true;
  }

  // Sign of the side of input vertex `vertex` relative to a triangle plane
  // (orient3d of the plane's three vertices and the point).
  int side(const PlaneDef& plane, std::int64_t vertex) {
    return decide([&]<class T>() -> T {
      T normal[3];
      T offset;
      plane_value(coords_, plane, normal, offset);
      const double* x = coords_ + 3 * vertex;
      return normal[0] * lift<T>(x[0]) + normal[1] * lift<T>(x[1]) + normal[2] * lift<T>(x[2]) -
             offset;
    });
  }

  // Exact sign of the side of any explicit or implicit pool point relative to
  // an input triangle plane (degree <= 9 in input coordinates).
  int side_pool(const PlaneDef& plane, std::int64_t pool_id) {
    if (!pool_[static_cast<std::size_t>(pool_id)].def.implicit) {
      return side(plane, pool_[static_cast<std::size_t>(pool_id)].def.vertex);
    }
    const int sign = decide([&]<class T>() -> T {
      const T* h = hom<T>(pool_id);
      T normal[3];
      T offset;
      plane_value(coords_, plane, normal, offset);
      return normal[0] * h[0] + normal[1] * h[1] + normal[2] * h[2] - offset * h[3];
    });
    return sign * w(pool_id);
  }

  // Exact integer winding number of the open half-space strictly ahead of
  // fragment (p, q, r) along +axis, computed with symbolic (eps, eps^2)
  // perturbation and skipping faces coplanar with the centroid (side == 0).
  int winding_ahead(std::int64_t p, std::int64_t q, std::int64_t r, int axis,
                    const std::int64_t* triangles, std::size_t face_count,
                    std::vector<std::int8_t>& normal_signs) {
    const int i = (axis + 1) % 3;
    const int j = (axis + 2) % 3;
    Approx approx[4];
    centroid(p, q, r, approx);
    std::optional<std::array<Dyadic, 4>> exact;
    const auto center = [&]<class T>() -> const T* {
      if constexpr (std::is_same_v<T, Approx>) {
        return approx;
      } else {
        if (!exact) {
          exact.emplace();
          centroid(p, q, r, exact->data());
        }
        return exact->data();
      }
    };
    const int w_sign = w(p) * w(q) * w(r);
    double lower[3];
    double upper[3];
    for (int k = 0; k < 3; ++k) {
      lower[k] = std::min({point(p).lower(k), point(q).lower(k), point(r).lower(k)});
      upper[k] = std::max({point(p).upper(k), point(q).upper(k), point(r).upper(k)});
    }
    const auto edge_side = [&](const double* u, const double* v) {
      const int sign = decide([&]<class T>() -> T {
        const T* h = center.template operator()<T>();
        const T ui = lift<T>(u[i]);
        const T uj = lift<T>(u[j]);
        return (lift<T>(v[i]) - ui) * (h[j] - uj * h[3]) -
               (lift<T>(v[j]) - uj) * (h[i] - ui * h[3]);
      });
      if (sign != 0) {
        return sign * w_sign;
      }
      if (v[j] != u[j]) {
        return v[j] > u[j] ? -1 : 1;
      }
      return v[i] > u[i] ? 1 : -1;
    };
    int value = 0;
    for (std::size_t face = 0; face < face_count; ++face) {
      const std::int64_t* v = triangles + 3 * face;
      const double* corner[3] = {coords_ + 3 * v[0], coords_ + 3 * v[1], coords_ + 3 * v[2]};
      bool missed = std::max({corner[0][axis], corner[1][axis], corner[2][axis]}) < lower[axis];
      for (const int t : {i, j}) {
        missed = missed || std::max({corner[0][t], corner[1][t], corner[2][t]}) < lower[t] ||
                 std::min({corner[0][t], corner[1][t], corner[2][t]}) > upper[t];
      }
      if (missed) continue;
      const PlaneDef plane{0, 0, v[0], v[1], v[2]};
      std::int8_t& cached = normal_signs[3 * face + static_cast<std::size_t>(axis)];
      if (cached == 2) {
        double magnitude = 0.0;
        cached = static_cast<std::int8_t>(normal_sign(plane, axis, magnitude));
      }
      const int normal = cached;
      if (normal == 0 || edge_side(corner[0], corner[1]) != normal ||
          edge_side(corner[1], corner[2]) != normal || edge_side(corner[2], corner[0]) != normal) {
        continue;
      }
      const int side_val = w_sign * decide([&]<class T>() -> T {
                             const T* h = center.template operator()<T>();
                             T n[3];
                             T offset;
                             plane_value(coords_, plane, n, offset);
                             return n[0] * h[0] + n[1] * h[1] + n[2] * h[2] - offset * h[3];
                           });
      if (side_val * normal < 0) {
        value += normal;
      }
    }
    return value;
  }

  // Sign and filtered magnitude of one normal component of a triangle plane.
  int normal_sign(const PlaneDef& plane, int axis, double& magnitude) {
    Approx normal[3];
    Approx offset;
    plane_value(coords_, plane, normal, offset);
    magnitude = std::fabs(normal[axis].value);
    const int certified = normal[axis].certified_sign();
    if (certified != 2) return certified;
    Dyadic exact[3];
    Dyadic unused;
    plane_value(coords_, plane, exact, unused);
    return exact[axis].sign();
  }

  // Signs and filtered magnitudes of all three normal components in one pass.
  void normal_signs_all(const PlaneDef& plane, int signs[3], double magnitudes[3]) {
    Approx normal[3];
    Approx offset;
    plane_value(coords_, plane, normal, offset);
    bool need_exact = false;
    for (int axis = 0; axis < 3; ++axis) {
      magnitudes[axis] = std::fabs(normal[axis].value);
      signs[axis] = normal[axis].certified_sign();
      if (signs[axis] == 2) need_exact = true;
    }
    if (!need_exact) return;
    Dyadic exact[3];
    Dyadic unused;
    plane_value(coords_, plane, exact, unused);
    for (int axis = 0; axis < 3; ++axis) {
      if (signs[axis] == 2) signs[axis] = exact[axis].sign();
    }
  }

  // Exact winding number, at the centroid of pool points p, q and r, of the
  // input-vertex triangles faces[0..face_count), counted along the ray from
  // the centroid in direction +axis.  The centroid is perturbed symbolically
  // by (eps, eps^2) along the transverse axes (axis + 1, axis + 2): the
  // perturbed ray meets no triangle edge or vertex and no triangle parallel to
  // it, so a hit through a shared edge or vertex is counted exactly once and
  // the signed count is the exact winding number of a closed surface.
  // `normal_signs` caches each triangle's normal component signs (2 =
  // unknown).  Returns false when the centroid lies on one of the triangles,
  // where no winding number exists.
  bool winding(std::int64_t p, std::int64_t q, std::int64_t r, int axis,
               const std::int64_t* triangles, const std::int64_t* faces, std::size_t face_count,
               std::vector<std::int8_t>& normal_signs, int& value) {
    const int i = (axis + 1) % 3;
    const int j = (axis + 2) % 3;
    Approx approx[4];
    centroid(p, q, r, approx);
    std::optional<std::array<Dyadic, 4>> exact;
    const auto center = [&]<class T>() -> const T* {
      if constexpr (std::is_same_v<T, Approx>) {
        return approx;
      } else {
        if (!exact) {
          exact.emplace();
          centroid(p, q, r, exact->data());
        }
        return exact->data();
      }
    };
    const int w_sign = w(p) * w(q) * w(r);
    // The exact centroid lies in the hull of its exact corners.
    double lower[3];
    double upper[3];
    for (int k = 0; k < 3; ++k) {
      lower[k] = std::min({point(p).lower(k), point(q).lower(k), point(r).lower(k)});
      upper[k] = std::max({point(p).upper(k), point(q).upper(k), point(r).upper(k)});
    }
    // Sign of the perturbed projected orientation of (u, v, centroid).
    const auto edge_side = [&](const double* u, const double* v) {
      const int sign = decide([&]<class T>() -> T {
        const T* h = center.template operator()<T>();
        const T ui = lift<T>(u[i]);
        const T uj = lift<T>(u[j]);
        return (lift<T>(v[i]) - ui) * (h[j] - uj * h[3]) -
               (lift<T>(v[j]) - uj) * (h[i] - ui * h[3]);
      });
      if (sign != 0) {
        return sign * w_sign;
      }
      if (v[j] != u[j]) {
        return v[j] > u[j] ? -1 : 1;
      }
      return v[i] > u[i] ? 1 : -1;
    };
    value = 0;
    for (std::size_t index = 0; index < face_count; ++index) {
      const std::int64_t face = faces[index];
      const std::int64_t* v = triangles + 3 * face;
      const double* corner[3] = {coords_ + 3 * v[0], coords_ + 3 * v[1], coords_ + 3 * v[2]};
      bool missed = std::max({corner[0][axis], corner[1][axis], corner[2][axis]}) < lower[axis];
      for (const int t : {i, j}) {
        missed = missed || std::max({corner[0][t], corner[1][t], corner[2][t]}) < lower[t] ||
                 std::min({corner[0][t], corner[1][t], corner[2][t]}) > upper[t];
      }
      if (missed) {
        continue;
      }
      const PlaneDef plane{0, 0, v[0], v[1], v[2]};
      std::int8_t& cached = normal_signs[static_cast<std::size_t>(3 * face + axis)];
      if (cached == 2) {
        double magnitude = 0.0;
        cached = static_cast<std::int8_t>(normal_sign(plane, axis, magnitude));
      }
      const int normal = cached;
      if (normal == 0 || edge_side(corner[0], corner[1]) != normal ||
          edge_side(corner[1], corner[2]) != normal || edge_side(corner[2], corner[0]) != normal) {
        continue;
      }
      const int side = w_sign * decide([&]<class T>() -> T {
                         const T* h = center.template operator()<T>();
                         T n[3];
                         T offset;
                         plane_value(coords_, plane, n, offset);
                         return n[0] * h[0] + n[1] * h[1] + n[2] * h[2] - offset * h[3];
                       });
      if (side == 0) {
        return false;
      }
      // The hit lies ahead of the centroid exactly when the centroid is
      // behind the plane relative to the normal's axis component.
      if (side * normal < 0) {
        value += normal;
      }
    }
    return true;
  }

 private:
  template <class Eval>
  int decide(Eval&& eval) {
    const Approx filtered = eval.template operator()<Approx>();
    const int sign = filtered.certified_sign();
    return sign != 2 ? sign : eval.template operator()<Dyadic>().sign();
  }

  template <class T>
  const T* hom(std::int64_t id) {
    PoolPoint& point = pool_[static_cast<std::size_t>(id)];
    if constexpr (std::is_same_v<T, Approx>) {
      return point.h;
    } else {
      if (point.exact.empty()) {
        point.exact.resize(4);
        homogeneous(coords_, point.def, point.exact.data());
      }
      return point.exact.data();
    }
  }

  int w(std::int64_t id) const { return pool_[static_cast<std::size_t>(id)].w_sign; }

  // Homogeneous centroid (sum of corners over three) of pool points p, q, r.
  template <class T>
  void centroid(std::int64_t p, std::int64_t q, std::int64_t r, T out[4]) {
    const T* a = hom<T>(p);
    const T* b = hom<T>(q);
    const T* c = hom<T>(r);
    const T bc = b[3] * c[3];
    const T ac = a[3] * c[3];
    const T ab = a[3] * b[3];
    for (int k = 0; k < 3; ++k) {
      out[k] = a[k] * bc + b[k] * ac + c[k] * ab;
    }
    out[3] = lift<T>(3.0) * a[3] * bc;
  }

  // Bounds use directed outward operations, including gradual underflow.
  static double upward(double value) {
    return std::nextafter(value, std::numeric_limits<double>::infinity());
  }

  // A truncated 64-bit leading integer, rounded to binary64, differs from the
  // exact scaled magnitude by less than one adjacent binary64 spacing. Thus
  // nextafter brackets it even when the discarded integer tail is nonzero.
  static double quotient_bound(const Dyadic& numerator, const Dyadic& denominator) {
    if (numerator.sign() == 0) {
      return 0.0;
    }
    std::int64_t numerator_exponent = 0;
    std::int64_t denominator_exponent = 0;
    const double upper = upward(std::fabs(numerator.fraction(numerator_exponent)));
    const double lower = std::nextafter(std::fabs(denominator.fraction(denominator_exponent)), 0.0);
    const double ratio = upward(upper / lower);
    const auto shift =
        std::clamp<std::int64_t>(numerator_exponent - denominator_exponent,
                                 std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
    return upward(std::ldexp(ratio, static_cast<int>(shift)));
  }

  // A canonical correctly rounded point avoids representation-dependent ULP
  // bias between equal LPI/TPI constructions. Its max-norm bound is computed
  // from the exact residual, not a relative-error heuristic.
  void round(PoolPoint& point, std::int64_t id) {
    const Dyadic* exact = hom<Dyadic>(id);
    double bound = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      if (exact[axis].sign() == 0) {
        point.x[axis] = 0.0;
        continue;
      }
      // Outside-face intersections may exceed binary64. Their finite saturated
      // candidate and outward bound keep all rejection conservative until
      // exact clipping removes them.
      const double x = exact::rounded_quotient(exact[axis], exact[3]);
      point.x[axis] = x;
      const Dyadic residual = exact[axis] - Dyadic(x) * exact[3];
      bound = std::max(bound, quotient_bound(residual, exact[3]));
    }
    point.bound = bound;
  }

  const double* coords_;
  std::deque<PoolPoint> pool_;
  std::map<std::array<std::int64_t, 15>, std::int64_t> interned_;
};

// ------------------------------------------------------------ one triangle

// Supporting line of a constraint inside triangle t: kind 0 the line through
// input vertices a < b (lying in plane(t)), kind 1 plane(t) ∩ plane(face).
struct Line {
  int kind = 0;
  std::int64_t a = -1;
  std::int64_t b = -1;
  std::int64_t face = -1;
};

struct Segment {
  std::int64_t a = 0;
  std::int64_t b = 0;
  Line line;
  bool contact = false;
};

class LocalMesh {
 public:
  using Index = std::int64_t;
  using Triangle = std::array<Index, 3>;

  Index add(Index a, Index b, Index c) {
    if (triangles_.size() >= static_cast<std::size_t>(std::numeric_limits<Index>::max()))
      throw std::length_error("Arrangement triangle ids exceed int64 range.");
    const Index index = static_cast<Index>(triangles_.size());
    triangles_.push_back({a, b, c});
    alive_.push_back(1);
    owner_[key(a, b)] = index;
    owner_[key(b, c)] = index;
    owner_[key(c, a)] = index;
    return index;
  }

  void remove(Index index) {
    alive_[static_cast<std::size_t>(index)] = 0;
    const auto& triangle = triangles_[static_cast<std::size_t>(index)];
    for (int k = 0; k < 3; ++k) {
      const auto found = owner_.find(key(triangle[k], triangle[(k + 1) % 3]));
      if (found != owner_.end() && found->second == index) owner_.erase(found);
    }
  }

  Index find(Index u, Index v) const {
    const auto found = owner_.find(key(u, v));
    return found == owner_.end() ? -1 : found->second;
  }

  const Triangle& triangle(Index index) const {
    return triangles_[static_cast<std::size_t>(index)];
  }
  bool alive(Index index) const { return alive_[static_cast<std::size_t>(index)] != 0; }
  Index count() const { return static_cast<Index>(triangles_.size()); }

  static Index opposite(const Triangle& triangle, Index u, Index v) {
    for (Index vertex : triangle)
      if (vertex != u && vertex != v) return vertex;
    return -1;
  }

 private:
  static std::pair<Index, Index> key(Index u, Index v) { return {u, v}; }

  std::vector<Triangle> triangles_;
  std::vector<char> alive_;
  std::map<std::pair<Index, Index>, Index> owner_;
};

struct Output {
  std::vector<std::array<std::int64_t, 3>> fragments;  // pool ids
  std::vector<std::int64_t> fragment_faces;
  std::vector<std::int8_t> fragment_frames;                // sign * (dropped axis + 1)
  std::vector<std::array<std::int64_t, 2>> contact_edges;  // pool ids
  std::vector<std::array<std::int64_t, 3>> coplanar;       // fragment, face, orientation
  std::vector<std::array<std::int64_t, 3>> locations;      // pool id, face, feature code
};

class Arranger {
 public:
  Arranger(const double* coords, std::int64_t vertex_count, const std::int64_t* triangles,
           bool coverage_only = false)
      : coords_(coords),
        triangles_(triangles),
        kernel_(coords, vertex_count),
        coverage_only_(coverage_only) {}

  Kernel& kernel() { return kernel_; }
  Output& output() { return output_; }

  void face(std::int64_t t, std::span<const std::int64_t> partners) {
    face_ = t;
    const std::int64_t* corners = triangles_ + 3 * t;
    const PlaneDef plane = triangle_plane(t);
    frame(plane);
    if (partners.empty()) {
      output_.fragments.push_back({corners[0], corners[1], corners[2]});
      output_.fragment_faces.push_back(t);
      output_.fragment_frames.push_back(static_cast<std::int8_t>(face_sign_ * (axis_ + 1)));
      output_.locations.push_back({corners[0], t, 0});
      output_.locations.push_back({corners[1], t, 1});
      output_.locations.push_back({corners[2], t, 2});
      return;
    }
    points_.assign(corners, corners + 3);
    segments_.clear();
    for (int k = 0; k < 3; ++k) {
      segments_.push_back({k, (k + 1) % 3, edge_line(corners[k], corners[(k + 1) % 3]), false});
    }
    std::vector<std::int64_t> coplanar;
    for (const std::int64_t u : partners) {
      add_partner(t, plane, u, coplanar);
    }
    embed();
    clip();
    triangulate(t, coplanar);
  }

 private:
  PlaneDef triangle_plane(std::int64_t t) const {
    const std::int64_t* v = triangles_ + 3 * t;
    return {0, 0, v[0], v[1], v[2]};
  }

  PlaneDef extruded(std::int64_t a, std::int64_t b, int axis) const {
    return {1, axis, std::min(a, b), std::max(a, b), -1};
  }

  // Two independent extruded planes whose intersection is the line (a, b):
  // the axes other than the dominant axis of b - a (whose component is
  // nonzero exactly because its rounded difference is).
  void line_planes(std::int64_t a, std::int64_t b, PlaneDef* out) const {
    const std::int64_t low = std::min(a, b);
    const std::int64_t high = std::max(a, b);
    int dominant = 0;
    double largest = -1.0;
    for (int axis = 0; axis < 3; ++axis) {
      const double difference = std::fabs(coords_[3 * high + axis] - coords_[3 * low + axis]);
      if (difference > largest) {
        largest = difference;
        dominant = axis;
      }
    }
    out[0] = extruded(low, high, (dominant + 1) % 3);
    out[1] = extruded(low, high, (dominant + 2) % 3);
  }

  static Line edge_line(std::int64_t a, std::int64_t b) {
    return {0, std::min(a, b), std::max(a, b), -1};
  }

  void frame(const PlaneDef& plane) {
    int signs[3];
    double magnitudes[3];
    kernel_.normal_signs_all(plane, signs, magnitudes);
    int chosen = -1;
    int chosen_sign = 0;
    double best = -1.0;
    for (int axis = 0; axis < 3; ++axis) {
      if (signs[axis] != 0 && (chosen < 0 || magnitudes[axis] > best)) {
        best = magnitudes[axis];
        chosen = axis;
        chosen_sign = signs[axis];
      }
    }
    if (chosen < 0) {
      throw Refusal{PHX_MC_DEGENERATE_INPUT, face_};
    }
    axis_ = chosen;
    face_sign_ = chosen_sign;
    first_axis_ = (chosen + 1) % 3;
    second_axis_ = (chosen + 2) % 3;
  }

  int orient(std::int64_t p, std::int64_t q, std::int64_t r) {
    return face_sign_ * kernel_.orient2d(points_[static_cast<std::size_t>(p)],
                                         points_[static_cast<std::size_t>(q)],
                                         points_[static_cast<std::size_t>(r)], first_axis_,
                                         second_axis_);
  }

  int orient_pool(std::int64_t p, std::int64_t q, std::int64_t r) {
    return face_sign_ * kernel_.orient2d(p, q, r, first_axis_, second_axis_);
  }

  std::int64_t add_point(std::int64_t id) {
    for (std::size_t index = 0; index < points_.size(); ++index) {
      if (kernel_.equal(points_[index], id)) return static_cast<std::int64_t>(index);
    }
    points_.push_back(id);
    return static_cast<std::int64_t>(points_.size() - 1);
  }

  std::int64_t edge_plane_point(std::int64_t a, std::int64_t b, const PlaneDef& plane) {
    PointDef def;
    line_planes(a, b, def.planes.data());
    def.planes[2] = plane;
    return kernel_.intern(def, kEdgePlane, face_);
  }

  void add_partner(std::int64_t t, const PlaneDef& plane, std::int64_t u,
                   std::vector<std::int64_t>& coplanar) {
    const std::int64_t* tv = triangles_ + 3 * t;
    const std::int64_t* uv = triangles_ + 3 * u;
    const PlaneDef other = triangle_plane(u);
    int r[3];
    int s[3];
    for (int k = 0; k < 3; ++k) {
      r[k] = kernel_.side(other, tv[k]);
    }
    if ((r[0] > 0 && r[1] > 0 && r[2] > 0) || (r[0] < 0 && r[1] < 0 && r[2] < 0)) {
      return;
    }
    for (int k = 0; k < 3; ++k) {
      s[k] = kernel_.side(plane, uv[k]);
    }
    if ((s[0] > 0 && s[1] > 0 && s[2] > 0) || (s[0] < 0 && s[1] < 0 && s[2] < 0)) {
      return;
    }
    if (s[0] == 0 && s[1] == 0 && s[2] == 0) {
      coplanar.push_back(u);
      const std::int64_t local[3] = {add_point(uv[0]), add_point(uv[1]), add_point(uv[2])};
      for (int k = 0; k < 3; ++k) {
        segments_.push_back(
            {local[k], local[(k + 1) % 3], edge_line(uv[k], uv[(k + 1) % 3]), true});
      }
      return;
    }
    std::int64_t ends[3];
    int count = 0;
    int vertices = 0;
    for (int k = 0; k < 3; ++k) {
      if (s[k] == 0) {
        ends[count++] = uv[k];
        ++vertices;
      }
    }
    for (int k = 0; k < 3; ++k) {
      const int next = (k + 1) % 3;
      if (s[k] * s[next] < 0) {
        ends[count++] = edge_plane_point(uv[k], uv[next], plane);
      }
    }
    if (count == 1) {
      add_point(ends[0]);
      return;
    }
    const std::int64_t a = add_point(ends[0]);
    const std::int64_t b = add_point(ends[1]);
    if (a == b) {
      return;
    }
    const Line line = vertices == 2 ? edge_line(ends[0], ends[1]) : Line{1, -1, -1, u};
    segments_.push_back({a, b, line, true});
  }

  bool box_disjoint(std::int64_t p, std::int64_t a, std::int64_t b) const {
    const PoolPoint& x = kernel_.point(p);
    const PoolPoint& first = kernel_.point(a);
    const PoolPoint& second = kernel_.point(b);
    for (int axis = 0; axis < 3; ++axis) {
      const double low = std::min(first.lower(axis), second.lower(axis));
      const double high = std::max(first.upper(axis), second.upper(axis));
      if (x.upper(axis) < low || x.lower(axis) > high) {
        return true;
      }
    }
    return false;
  }

  bool segment_boxes_disjoint(const Segment& first, const Segment& second) const {
    const std::int64_t ids[4] = {
        points_[static_cast<std::size_t>(first.a)], points_[static_cast<std::size_t>(first.b)],
        points_[static_cast<std::size_t>(second.a)], points_[static_cast<std::size_t>(second.b)]};
    for (int axis = 0; axis < 3; ++axis) {
      double low[2];
      double high[2];
      for (int s = 0; s < 2; ++s) {
        const PoolPoint& p = kernel_.point(ids[2 * s]);
        const PoolPoint& q = kernel_.point(ids[2 * s + 1]);
        low[s] = std::min(p.lower(axis), q.lower(axis));
        high[s] = std::max(p.upper(axis), q.upper(axis));
      }
      if (high[0] < low[1] || high[1] < low[0]) {
        return true;
      }
    }
    return false;
  }

  // Whether local point p lies in the relative interior of the segment.
  bool on_open(std::int64_t p, const Segment& segment) {
    if (p == segment.a || p == segment.b) {
      return false;
    }
    const std::int64_t a = points_[static_cast<std::size_t>(segment.a)];
    const std::int64_t b = points_[static_cast<std::size_t>(segment.b)];
    const std::int64_t x = points_[static_cast<std::size_t>(p)];
    if (box_disjoint(x, a, b) || orient(segment.a, segment.b, p) != 0) {
      return false;
    }
    const int axis = kernel_.compare(a, b, first_axis_) != 0 ? first_axis_ : second_axis_;
    const int before = kernel_.compare(x, a, axis);
    return before != 0 && before == kernel_.compare(b, x, axis);
  }

  std::int64_t crossing(const Line& first, const Line& second) {
    PointDef def;
    std::int8_t construction = kTriplePlane;
    if (first.kind == 0 || second.kind == 0) {
      const Line& line = first.kind == 0 ? first : second;
      const Line& other = first.kind == 0 ? second : first;
      line_planes(line.a, line.b, def.planes.data());
      if (other.kind == 0) {
        def.planes[2] = extruded(other.a, other.b, axis_);
        construction = kEdgeEdge;
      } else {
        def.planes[2] = triangle_plane(other.face);
        construction = kEdgePlane;
      }
    } else {
      def.planes = {triangle_plane(face_), triangle_plane(first.face), triangle_plane(second.face)};
    }
    return kernel_.intern(def, construction, face_);
  }

  void split_at_points() {
    for (std::size_t s = 0; s < segments_.size(); ++s) {
      for (std::size_t p = 0; p < points_.size(); ++p) {
        if (on_open(static_cast<std::int64_t>(p), segments_[s])) {
          Segment tail = segments_[s];
          tail.a = static_cast<std::int64_t>(p);
          segments_[s].b = static_cast<std::int64_t>(p);
          segments_.push_back(tail);
          p = static_cast<std::size_t>(-1);
        }
      }
    }
    for (Segment& segment : segments_) {
      if (segment.a > segment.b) {
        std::swap(segment.a, segment.b);
      }
    }
    std::sort(segments_.begin(), segments_.end(), [](const Segment& left, const Segment& right) {
      return std::pair(left.a, left.b) < std::pair(right.a, right.b);
    });
    std::vector<Segment> unique;
    for (const Segment& segment : segments_) {
      if (!unique.empty() && unique.back().a == segment.a && unique.back().b == segment.b) {
        unique.back().contact = unique.back().contact || segment.contact;
      } else {
        unique.push_back(segment);
      }
    }
    segments_ = std::move(unique);
  }

  // Splits constraints at contained points and proper crossings until the
  // constraint graph is embedded.  Each round adds at least one new point, and
  // there are finitely many crossings of the finitely many supporting lines.
  void embed() {
    while (true) {
      split_at_points();
      const std::size_t before = points_.size();
      for (std::size_t i = 0; i < segments_.size(); ++i) {
        for (std::size_t j = i + 1; j < segments_.size(); ++j) {
          const Segment first = segments_[i];
          const Segment second = segments_[j];
          if (first.a == second.a || first.a == second.b || first.b == second.a ||
              first.b == second.b || segment_boxes_disjoint(first, second)) {
            continue;
          }
          if (orient(first.a, first.b, second.a) * orient(first.a, first.b, second.b) >= 0 ||
              orient(second.a, second.b, first.a) * orient(second.a, second.b, first.b) >= 0) {
            continue;
          }
          add_point(crossing(first.line, second.line));
        }
      }
      if (points_.size() == before) {
        return;
      }
    }
  }

  // Keeps the points in the closed triangle and the constraints between them.
  void clip() {
    std::vector<std::int64_t> renumber(points_.size(), -1);
    std::vector<std::int64_t> kept;
    for (std::size_t p = 0; p < points_.size(); ++p) {
      const std::int64_t local = static_cast<std::int64_t>(p);
      if (p < 3 ||
          (orient(0, 1, local) >= 0 && orient(1, 2, local) >= 0 && orient(2, 0, local) >= 0)) {
        renumber[p] = static_cast<std::int64_t>(kept.size());
        kept.push_back(points_[p]);
      }
    }
    std::vector<Segment> segments;
    for (Segment segment : segments_) {
      const std::int64_t a = renumber[static_cast<std::size_t>(segment.a)];
      const std::int64_t b = renumber[static_cast<std::size_t>(segment.b)];
      if (a >= 0 && b >= 0) {
        segment.a = a;
        segment.b = b;
        segments.push_back(segment);
      }
    }
    points_ = std::move(kept);
    segments_ = std::move(segments);
  }

  void insert_point(LocalMesh& mesh, std::int64_t p) {
    for (std::int64_t index = 0; index < mesh.count(); ++index) {
      if (!mesh.alive(index)) continue;
      const LocalMesh::Triangle triangle = mesh.triangle(index);
      int sides[3];
      bool outside = false;
      for (int k = 0; k < 3 && !outside; ++k) {
        sides[k] = orient(triangle[k], triangle[(k + 1) % 3], p);
        outside = sides[k] < 0;
      }
      if (outside) continue;
      const int zeros = (sides[0] == 0) + (sides[1] == 0) + (sides[2] == 0);
      if (zeros == 0) {
        mesh.remove(index);
        mesh.add(triangle[0], triangle[1], p);
        mesh.add(triangle[1], triangle[2], p);
        mesh.add(triangle[2], triangle[0], p);
        return;
      }
      if (zeros == 1) {
        const int k = sides[0] == 0 ? 0 : (sides[1] == 0 ? 1 : 2);
        const std::int64_t u = triangle[k];
        const std::int64_t v = triangle[(k + 1) % 3];
        const std::int64_t w = triangle[(k + 2) % 3];
        const std::int64_t neighbor = mesh.find(v, u);
        mesh.remove(index);
        mesh.add(u, p, w);
        mesh.add(p, v, w);
        if (neighbor >= 0) {
          const std::int64_t x = LocalMesh::opposite(mesh.triangle(neighbor), u, v);
          mesh.remove(neighbor);
          mesh.add(v, p, x);
          mesh.add(p, u, x);
        }
        return;
      }
      break;
    }
    throw Refusal{PHX_MC_INTERNAL_ERROR, face_};
  }

  bool crosses(std::int64_t a, std::int64_t b, std::int64_t u, std::int64_t v) {
    if (u == a || u == b || v == a || v == b) return false;
    return orient(a, b, u) * orient(a, b, v) < 0 && orient(u, v, a) * orient(u, v, b) < 0;
  }

  // Sloan's constraint recovery: flip crossing edges of strictly convex
  // quadrilaterals until the segment is an edge; terminates for any
  // triangulation (S. W. Sloan, Adv. Eng. Software 1993).
  void insert_segment(LocalMesh& mesh, std::int64_t a, std::int64_t b) {
    if (mesh.find(a, b) >= 0 || mesh.find(b, a) >= 0) return;
    std::deque<std::pair<std::int64_t, std::int64_t>> crossing;
    for (std::int64_t index = 0; index < mesh.count(); ++index) {
      if (!mesh.alive(index)) continue;
      const LocalMesh::Triangle triangle = mesh.triangle(index);
      for (int k = 0; k < 3; ++k) {
        const std::int64_t u = triangle[k];
        const std::int64_t v = triangle[(k + 1) % 3];
        if (u < v && crosses(a, b, u, v)) crossing.emplace_back(u, v);
      }
    }
    while (!crossing.empty()) {
      const auto [u, v] = crossing.front();
      crossing.pop_front();
      const std::int64_t first = mesh.find(u, v);
      const std::int64_t second = mesh.find(v, u);
      if (first < 0 || second < 0) throw Refusal{PHX_MC_INTERNAL_ERROR, face_};
      const std::int64_t w1 = LocalMesh::opposite(mesh.triangle(first), u, v);
      const std::int64_t w2 = LocalMesh::opposite(mesh.triangle(second), u, v);
      if (orient(w1, w2, u) * orient(w1, w2, v) >= 0) {
        crossing.emplace_back(u, v);
        continue;
      }
      mesh.remove(first);
      mesh.remove(second);
      mesh.add(w1, u, w2);
      mesh.add(w2, v, w1);
      if (crosses(a, b, w1, w2)) crossing.emplace_back(std::min(w1, w2), std::max(w1, w2));
    }
    if (mesh.find(a, b) < 0 && mesh.find(b, a) < 0) throw Refusal{PHX_MC_INTERNAL_ERROR, face_};
  }

  bool published_orientation(const LocalMesh::Triangle& triangle) {
    return face_sign_ * kernel_.rounded_orient2d(points_[static_cast<std::size_t>(triangle[0])],
                                                 points_[static_cast<std::size_t>(triangle[1])],
                                                 points_[static_cast<std::size_t>(triangle[2])],
                                                 first_axis_, second_axis_) >
           0;
  }

  bool publication_flip(LocalMesh& mesh, std::int64_t u, std::int64_t v) {
    const std::pair<std::int64_t, std::int64_t> key{std::min(u, v), std::max(u, v)};
    const auto constraint = std::lower_bound(
        segments_.begin(), segments_.end(), key,
        [](const Segment& segment, const std::pair<std::int64_t, std::int64_t>& edge) {
          return std::pair(segment.a, segment.b) < edge;
        });
    if (constraint != segments_.end() && std::pair(constraint->a, constraint->b) == key)
      return false;
    const std::int64_t first = mesh.find(u, v), second = mesh.find(v, u);
    if (first < 0 || second < 0) return false;
    const std::int64_t a = LocalMesh::opposite(mesh.triangle(first), u, v);
    const std::int64_t b = LocalMesh::opposite(mesh.triangle(second), u, v);
    const LocalMesh::Triangle left{a, u, b};
    const LocalMesh::Triangle right{b, v, a};
    if (orient(a, u, b) <= 0 || orient(b, v, a) <= 0 || !published_orientation(left) ||
        !published_orientation(right))
      return false;
    mesh.remove(first);
    mesh.remove(second);
    mesh.add(a, u, b);
    mesh.add(b, v, a);
    return true;
  }

  // Every accepted flip makes the number of bad rounded carrier ears strictly
  // decrease, so this improvement reaches a fixed point without a retry cap.
  void triangulate_publication(LocalMesh& mesh) {
    bool changed;
    do {
      changed = false;
      for (std::int64_t index = 0; index < mesh.count(); ++index) {
        if (!mesh.alive(index) || published_orientation(mesh.triangle(index))) continue;
        const auto triangle = mesh.triangle(index);
        for (int corner = 0; corner < 3; ++corner) {
          if (publication_flip(mesh, triangle[corner], triangle[(corner + 1) % 3])) {
            changed = true;
            break;
          }
        }
      }
    } while (changed);
  }

  int feature(std::int64_t p) {
    if (p < 3) return static_cast<int>(p);
    for (int k = 0; k < 3; ++k)
      if (orient(k, (k + 1) % 3, p) == 0) return 3 + (k + 2) % 3;
    return 6;
  }

  void triangulate(std::int64_t t, const std::vector<std::int64_t>& coplanar) {
    std::vector<LocalMesh::Triangle> triangles;
    bool split = points_.size() > 3;
    for (const Segment& segment : segments_) {
      split = split || !((segment.a == 0 && segment.b == 1) || (segment.a == 1 && segment.b == 2) ||
                         (segment.a == 0 && segment.b == 2));
    }
    if (split) {
      LocalMesh mesh;
      mesh.add(0, 1, 2);
      for (std::int64_t point = 3; point < static_cast<std::int64_t>(points_.size()); ++point)
        insert_point(mesh, point);
      for (const Segment& segment : segments_)
        insert_segment(mesh, segment.a, segment.b);
      if (!coverage_only_) triangulate_publication(mesh);
      for (std::int64_t index = 0; index < mesh.count(); ++index)
        if (mesh.alive(index)) triangles.push_back(mesh.triangle(index));
    } else {
      triangles.push_back({0, 1, 2});
    }
    std::vector<std::vector<char>> inside(coplanar.size());
    std::vector<int> orientation(coplanar.size());
    for (std::size_t c = 0; c < coplanar.size(); ++c) {
      const std::int64_t* uv = triangles_ + 3 * coplanar[c];
      orientation[c] = orient_pool(uv[0], uv[1], uv[2]);
      inside[c].resize(points_.size());
      for (std::size_t point = 0; point < points_.size(); ++point) {
        bool in = true;
        for (int k = 0; k < 3 && in; ++k)
          in = orientation[c] * orient_pool(uv[k], uv[(k + 1) % 3], points_[point]) >= 0;
        inside[c][point] = in ? 1 : 0;
      }
    }
    for (const auto& triangle : triangles) {
      const std::int64_t fragment = static_cast<std::int64_t>(output_.fragments.size());
      output_.fragments.push_back({points_[static_cast<std::size_t>(triangle[0])],
                                   points_[static_cast<std::size_t>(triangle[1])],
                                   points_[static_cast<std::size_t>(triangle[2])]});
      output_.fragment_faces.push_back(t);
      output_.fragment_frames.push_back(static_cast<std::int8_t>(face_sign_ * (axis_ + 1)));
      for (std::size_t c = 0; c < coplanar.size(); ++c) {
        if (inside[c][static_cast<std::size_t>(triangle[0])] &&
            inside[c][static_cast<std::size_t>(triangle[1])] &&
            inside[c][static_cast<std::size_t>(triangle[2])]) {
          output_.coplanar.push_back({fragment, coplanar[c], orientation[c]});
        }
      }
    }
    for (const Segment& segment : segments_) {
      if (segment.contact)
        output_.contact_edges.push_back({points_[static_cast<std::size_t>(segment.a)],
                                         points_[static_cast<std::size_t>(segment.b)]});
    }
    for (std::int64_t point = 0; point < static_cast<std::int64_t>(points_.size()); ++point)
      output_.locations.push_back({points_[static_cast<std::size_t>(point)], t, feature(point)});
  }

  const double* coords_;
  const std::int64_t* triangles_;
  Kernel kernel_;
  bool coverage_only_;
  Output output_;
  std::int64_t face_ = -1;
  int axis_ = 0;
  int face_sign_ = 1;
  int first_axis_ = 1;
  int second_axis_ = 2;
  std::vector<std::int64_t> points_;
  std::vector<Segment> segments_;
};

// ------------------------------------------------------------ welding

// Exact clipping of a canonical physical reference triangle by three original
// rational halfplanes. Positive denominator clearing supplies signed integers;
// this reuses the arrangement's arbitrary-integer predicates, not binary64
// representatives. The output retains original supporting-plane provenance.
struct ExactReferenceVertex {
  Dyadic x;
  Dyadic y;
  Dyadic w;
  std::array<std::int32_t, 2> support{};
};

struct ExactReferenceEntry {
  std::int32_t vertex = 0;
  std::int32_t incoming = 0;
};

using ExactReferencePlanes = std::array<std::array<Dyadic, 3>, 6>;

struct ExactReferenceClip {
  std::array<ExactReferenceVertex, 16> vertices;
  // A clipped convex polygon can repeat a point only when a crossing is an
  // already-retained zero-side endpoint. Preserve that exact construction
  // identity, rather than repeatedly comparing homogeneous cross products.
  std::array<std::int32_t, 16> identities{0, 1, 2};
  std::array<ExactReferenceEntry, 12> loop{};
  std::array<ExactReferenceEntry, 12> next{};
  std::int32_t used = 3;
  std::int32_t count = 3;
  std::int32_t next_count = 0;

  ExactReferenceClip() {
    vertices[0] = {Dyadic(0.0), Dyadic(0.0), Dyadic(1.0), {0, 1}};
    vertices[1] = {Dyadic(1.0), Dyadic(0.0), Dyadic(1.0), {1, 2}};
    vertices[2] = {Dyadic(0.0), Dyadic(1.0), Dyadic(1.0), {2, 0}};
    loop[0] = {0, 0};
    loop[1] = {1, 1};
    loop[2] = {2, 2};
  }
};

int32_t validate_reference_integers(const std::uint32_t* words, const std::int64_t* offsets,
                                    const std::int8_t* signs, std::int64_t word_count) {
  for (int scalar = 0; scalar < 18; ++scalar) {
    const std::int64_t begin = offsets[scalar], end = offsets[scalar + 1];
    if (begin < 0 || end < begin || end > word_count || signs[scalar] < -1 || signs[scalar] > 1 ||
        ((begin == end) != (signs[scalar] == 0)) || (end > begin && words[end - 1] == 0)) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  return PHX_MC_OK;
}

int32_t decode_reference_planes(const std::uint32_t* words, const std::int64_t* offsets,
                                const std::int8_t* signs, ExactReferencePlanes& planes) {
  for (int scalar = 0; scalar < 18; ++scalar) {
    const std::int64_t begin = offsets[scalar], end = offsets[scalar + 1];
    planes[scalar / 3][scalar % 3] =
        Dyadic::integer(words == nullptr ? nullptr : words + begin,
                        static_cast<std::size_t>(end - begin), signs[scalar]);
  }
  if (planes[0][0].sign() >= 0 || planes[0][1].sign() != 0 || planes[0][2].sign() != 0 ||
      planes[1][0].sign() != 0 || planes[1][1].sign() >= 0 || planes[1][2].sign() != 0 ||
      planes[2][0].sign() <= 0 || (planes[2][1] - planes[2][0]).sign() != 0 ||
      (planes[2][2] - planes[2][0]).sign() != 0) {
    return PHX_MC_INVALID_INPUT;
  }
  return PHX_MC_OK;
}

int32_t append_reference_entry(ExactReferenceClip& clip, std::int32_t& next_count,
                               ExactReferenceEntry entry) {
  if (next_count > 0 &&
      clip.identities[clip.next[next_count - 1].vertex] == clip.identities[entry.vertex]) {
    return PHX_MC_OK;
  }
  if (next_count >= static_cast<std::int32_t>(clip.next.size())) return PHX_MC_INTERNAL_ERROR;
  clip.next[next_count++] = entry;
  return PHX_MC_OK;
}

int32_t construct_reference_intersection(ExactReferenceClip& clip,
                                         const ExactReferencePlanes& planes, int incoming,
                                         int clipping) {
  if (clip.used >= static_cast<std::int32_t>(clip.vertices.size())) return PHX_MC_INTERNAL_ERROR;
  const auto& first = planes[incoming];
  const auto& second = planes[clipping];
  Dyadic determinant = first[0] * second[1] - first[1] * second[0];
  if (determinant.sign() == 0) return PHX_MC_INTERNAL_ERROR;
  Dyadic x = first[2] * second[1] - first[1] * second[2];
  Dyadic y = first[0] * second[2] - first[2] * second[0];
  if (determinant.sign() < 0) {
    determinant.negate();
    x.negate();
    y.negate();
  }
  clip.vertices[clip.used] = {
      std::move(x), std::move(y), std::move(determinant), {incoming, clipping}};
  return PHX_MC_OK;
}

int32_t clip_reference_plane(ExactReferenceClip& clip, const ExactReferencePlanes& planes,
                             int clipping) {
  std::array<int, 12> sides{};
  bool all_inside = true;
  bool all_outside = true;
  for (int slot = 0; slot < clip.count; ++slot) {
    const int vertex = clip.loop[slot].vertex;
    const auto& point = clip.vertices[vertex];
    if (vertex < 3) {
      sides[slot] = vertex == 0 ? planes[clipping][2].sign()
                                : (planes[clipping][2] - planes[clipping][vertex - 1]).sign();
    } else if (point.support[0] == clipping || point.support[1] == clipping) {
      sides[slot] = 0;
    } else {
      sides[slot] = (planes[clipping][2] * point.w - planes[clipping][0] * point.x -
                     planes[clipping][1] * point.y)
                        .sign();
    }
    all_inside = all_inside && sides[slot] >= 0;
    all_outside = all_outside && sides[slot] < 0;
  }
  if (all_inside) {
    for (int slot = 0; slot < clip.count; ++slot)
      clip.next[slot] = clip.loop[(slot + 1) % clip.count];
    clip.next_count = clip.count;
    return PHX_MC_OK;
  }
  if (all_outside) {
    clip.next_count = 0;
    return PHX_MC_OK;
  }
  std::int32_t& next_count = clip.next_count;
  next_count = 0;
  for (int slot = 0; slot < clip.count; ++slot) {
    const int following = (slot + 1) % clip.count;
    const auto& b = clip.loop[following];
    const bool a_inside = sides[slot] >= 0;
    const bool b_inside = sides[following] >= 0;
    if (a_inside != b_inside) {
      int32_t status = construct_reference_intersection(clip, planes, b.incoming, clipping);
      if (status != PHX_MC_OK) return status;
      const int endpoint = sides[slot] == 0        ? clip.loop[slot].vertex
                           : sides[following] == 0 ? b.vertex
                                                   : clip.used;
      clip.identities[clip.used] = endpoint == clip.used ? clip.used : clip.identities[endpoint];
      status =
          append_reference_entry(clip, next_count, {clip.used++, a_inside ? b.incoming : clipping});
      if (status != PHX_MC_OK) return status;
    }
    if (b_inside) {
      const int32_t status = append_reference_entry(clip, next_count, b);
      if (status != PHX_MC_OK) return status;
    }
  }
  if (next_count > 1 &&
      clip.identities[clip.next[0].vertex] == clip.identities[clip.next[next_count - 1].vertex]) {
    clip.next[0].incoming = clip.next[next_count - 1].incoming;
    --next_count;
  }
  return PHX_MC_OK;
}

int32_t clip_reference_triangle_exact(const std::uint32_t* words, std::int64_t word_count,
                                      const std::int64_t* offsets, const std::int8_t* signs,
                                      std::int32_t capacity, std::int32_t* supporting_planes,
                                      std::int32_t* edge_labels, std::int32_t* vertex_count) {
  if (offsets == nullptr || signs == nullptr || vertex_count == nullptr || word_count < 0 ||
      capacity < 0 || (word_count > 0 && words == nullptr) || offsets[0] != 0 ||
      offsets[18] != word_count || !addressable(capacity, 2, sizeof(std::int32_t)) ||
      !addressable(capacity, 1, sizeof(std::int32_t)) ||
      (capacity > 0 && (supporting_planes == nullptr || edge_labels == nullptr))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  *vertex_count = 0;
  int32_t status = validate_reference_integers(words, offsets, signs, word_count);
  if (status != PHX_MC_OK) return status;
  ExactReferencePlanes planes;
  status = decode_reference_planes(words, offsets, signs, planes);
  if (status != PHX_MC_OK) return status;
  ExactReferenceClip clip;
  for (int clipping = 3; clipping < 6 && clip.count >= 3; ++clipping) {
    status = clip_reference_plane(clip, planes, clipping);
    if (status != PHX_MC_OK) return status;
    clip.loop.swap(clip.next);
    clip.count = clip.next_count;
  }
  if (clip.count < 3) return PHX_MC_OK;
  if (clip.count > capacity) return PHX_MC_CAPACITY_EXCEEDED;
  for (int slot = 0; slot < clip.count; ++slot) {
    const auto& vertex = clip.vertices[clip.loop[slot].vertex];
    supporting_planes[2 * slot] = vertex.support[0];
    supporting_planes[2 * slot + 1] = vertex.support[1];
    edge_labels[slot] = clip.loop[(slot + 1) % clip.count].incoming;
  }
  *vertex_count = clip.count;
  return PHX_MC_OK;
}

#include "reference_tetrahedron_clip.inc"
#include "exact_tetrahedra_arrangement.inc"

// Outcome of the exact predicate facet coverage proofs.
enum class PredicateCover : std::uint8_t { kCovered, kRefused, kUnknown };

// Proves the arrangement's coverage result without building it, with exact
// orientation predicates only (one work unit each; one unit per compared
// edge pair):
//  * single row: the subject lies in one closed coplanar row and every other
//    coplanar row is weakly separated from it by one of the six edge lines;
//  * partition: the coplanar rows not weakly separated from the subject (the
//    positive-area contributors) are pairwise weakly separated, consistently
//    oriented, and no edge of their union that is not shared exactly (with
//    reversed endpoints) by two contributors meets the open subject. The open
//    subject is connected, misses the union's boundary and meets a
//    contributor's interior, so it lies inside the union; each fragment then
//    has exactly one owner.
// The same predicates decide plane membership, the projection and degenerate
// partners as the arrangement. A configuration neither proof decides (an
// overlap, a T-junction or boundary edge across the subject, a gap) is left to
// the arrangement.
PredicateCover predicate_facet_cover(const double* subject, const double* original_points,
                                     std::span<const std::array<int32_t, 4>> original_faces,
                                     std::span<const int32_t> selected,
                                     std::vector<std::size_t>& covering,
                                     std::span<const FacetCoverageBounds> bounds,
                                     const FacetCoverageIndex* index,
                                     std::vector<std::size_t>* scratch) {
  covering.clear();
  const auto corner = [&](std::size_t face, int k) {
    if (face == 0) return subject + 3 * k;
    const auto& vertices = original_faces[static_cast<std::size_t>(selected[face - 1])];
    return original_points + 3 * static_cast<std::size_t>(vertices[k]);
  };
  const std::size_t rows = selected.size();
  // Projection: the first axis whose subject normal component is nonzero, as
  // the arrangement's exact normal sign of face 0 selects it.
  int axis = -1;
  using Shape = std::array<std::array<double, 2>, 3>;
  const auto project = [&](std::size_t face) {
    Shape shape;
    for (int k = 0; k < 3; ++k) {
      shape[k][0] = corner(face, k)[(axis + 1) % 3];
      shape[k][1] = corner(face, k)[(axis + 2) % 3];
    }
    return shape;
  };
  Shape subject_shape{};
  int subject_orientation = 0;
  for (int a = 0; a < 3 && subject_orientation == 0; ++a) {
    axis = a;
    subject_shape = project(0);
    subject_orientation =
        orient2d(subject_shape[0].data(), subject_shape[1].data(), subject_shape[2].data());
  }
  if (subject_orientation == 0) return PredicateCover::kRefused;
  std::array<double, 3> subject_lower{};
  std::array<double, 3> subject_upper{};
  if (!bounds.empty()) {
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
      subject_lower[coordinate] =
          std::min({subject[coordinate], subject[3 + coordinate], subject[6 + coordinate]});
      subject_upper[coordinate] =
          std::max({subject[coordinate], subject[3 + coordinate], subject[6 + coordinate]});
    }
  }
  // A regular coplanar triangle with a disjoint closed 3D box has no
  // intersection with the subject. Its projection is separated in the
  // subject plane, so it cannot contain, cover, overlap, or share an edge
  // with the subject. Degenerate triangles must still be visited: a coplanar
  // degenerate partner refuses coverage even when it is far away.
  const auto disjoint_regular = [&](std::size_t row) {
    if (bounds.empty()) return false;
    const auto& box = bounds[static_cast<std::size_t>(selected[row - 1])];
    if (!box.nondegenerate) return false;
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
      if (box.upper[coordinate] < subject_lower[coordinate] ||
          subject_upper[coordinate] < box.lower[coordinate])
        return true;
    }
    return false;
  };
  if (index != nullptr) index->candidates(subject_lower, subject_upper, *scratch);
  const std::size_t candidate_count = index == nullptr ? rows : scratch->size();
  // A corner equal to a subject corner lies on the subject plane.
  const auto on_subject_plane = [&](const double* point) {
    for (int k = 0; k < 3; ++k) {
      const double* own = subject + 3 * k;
      if (point[0] == own[0] && point[1] == own[1] && point[2] == own[2]) return true;
    }
    return orient3d(corner(0, 0), corner(0, 1), corner(0, 2), point) == 0;
  };
  bool skipped = index != nullptr && candidate_count != rows;
  // Coplanar partners in row order; a degenerate partner refuses the face.
  std::vector<std::size_t> partners;
  std::vector<int> orientations;
  std::vector<Shape> shapes;
  partners.reserve(candidate_count);
  orientations.reserve(candidate_count);
  shapes.reserve(candidate_count);
  for (std::size_t candidate = 0; candidate < candidate_count; ++candidate) {
    const std::size_t row = index == nullptr ? candidate + 1 : (*scratch)[candidate] + 1;
    if (index == nullptr && disjoint_regular(row)) {
      skipped = true;
      continue;
    }
    bool coplanar = true;
    for (int k = 0; k < 3 && coplanar; ++k)
      coplanar = on_subject_plane(corner(row, k));
    if (!coplanar) continue;
    const Shape shape = project(row);
    const int orientation = orient2d(shape[0].data(), shape[1].data(), shape[2].data());
    if (orientation == 0) return PredicateCover::kRefused;
    partners.push_back(row);
    orientations.push_back(orientation);
    shapes.push_back(shape);
  }
  if (partners.empty()) {
    // With no retained partners, distinguish the original no-coplanar
    // refusal from the original unknown result for separated coplanar faces.
    if (skipped) {
      for (std::size_t row = 1; row <= rows; ++row) {
        if (!disjoint_regular(row)) continue;
        bool coplanar = true;
        for (int k = 0; k < 3 && coplanar; ++k) {
          coplanar = orient3d(corner(0, 0), corner(0, 1), corner(0, 2), corner(row, k)) == 0;
        }
        if (coplanar) return PredicateCover::kUnknown;
      }
    }
    return PredicateCover::kRefused;
  }
  // Whether every vertex of `second` lies weakly outside one edge line of
  // `first` (positively oriented when first_orientation > 0).
  const auto outside_edge = [&](const Shape& first, int first_orientation, const Shape& second) {
    for (int k = 0; k < 3; ++k) {
      bool outside = true;
      for (int v = 0; v < 3 && outside; ++v) {
        outside = first_orientation * orient2d(first[(k + 1) % 3].data(), first[(k + 2) % 3].data(),
                                               second[v].data()) <=
                  0;
      }
      if (outside) return true;
    }
    return false;
  };
  // Separation from the subject, decided once per partner: -1 unknown.
  std::vector<std::int8_t> separated(partners.size(), -1);
  const auto separated_from_subject = [&](std::size_t p) {
    if (separated[p] < 0) {
      separated[p] = outside_edge(subject_shape, subject_orientation, shapes[p]) ||
                             outside_edge(shapes[p], orientations[p], subject_shape)
                         ? 1
                         : 0;
    }
    return separated[p] == 1;
  };
  // Single row: closed containment of every subject vertex in one partner.
  std::size_t found = partners.size();
  for (std::size_t p = 0; p < partners.size() && found == partners.size(); ++p) {
    bool inside = true;
    for (int v = 0; v < 3 && inside; ++v) {
      for (int k = 0; k < 3 && inside; ++k) {
        inside =
            orientations[p] * orient2d(shapes[p][(k + 1) % 3].data(), shapes[p][(k + 2) % 3].data(),
                                       subject_shape[v].data()) >=
            0;
      }
    }
    if (inside) found = p;
  }
  if (found != partners.size()) {
    bool alone = true;
    for (std::size_t p = 0; p < partners.size() && alone; ++p) {
      alone = p == found || separated_from_subject(p);
    }
    if (alone) {
      covering.assign(1, partners[found] - 1);
      return PredicateCover::kCovered;
    }
  }
  // Partition: positive-area contributors in row order.
  std::vector<std::size_t> contributors;
  for (std::size_t p = 0; p < partners.size(); ++p) {
    if (!separated_from_subject(p)) contributors.push_back(p);
  }
  if (contributors.empty()) return PredicateCover::kUnknown;
  for (std::size_t i = 0; i < contributors.size(); ++i) {
    const std::size_t a = contributors[i];
    if (orientations[a] != orientations[contributors.front()]) return PredicateCover::kUnknown;
    for (std::size_t j = i + 1; j < contributors.size(); ++j) {
      const std::size_t b = contributors[j];
      if (!outside_edge(shapes[a], orientations[a], shapes[b]) &&
          !outside_edge(shapes[b], orientations[b], shapes[a])) {
        return PredicateCover::kUnknown;
      }
    }
  }
  const auto same_point = [](const double* x, const double* y) {
    return x[0] == y[0] && x[1] == y[1] && x[2] == y[2];
  };
  for (std::size_t a : contributors) {
    const std::size_t row = partners[a];
    for (int k = 0; k < 3; ++k) {
      const double* from = corner(row, (k + 1) % 3);
      const double* to = corner(row, (k + 2) % 3);
      bool shared = false;
      for (std::size_t b : contributors) {
        if (b == a) continue;
        const std::size_t other = partners[b];
        for (int j = 0; j < 3 && !shared; ++j) {
          shared = same_point(corner(other, (j + 1) % 3), to) &&
                   same_point(corner(other, (j + 2) % 3), from);
        }
        if (shared) break;
      }
      if (shared) continue;
      // The closed edge misses the open subject iff its line weakly
      // separates the subject or a subject edge line has it weakly outside.
      const double* u = shapes[a][(k + 1) % 3].data();
      const double* w = shapes[a][(k + 2) % 3].data();
      int positive = 0;
      int negative = 0;
      for (int v = 0; v < 3; ++v) {
        const int side = orient2d(u, w, subject_shape[v].data());
        positive += side > 0;
        negative += side < 0;
      }
      if (positive == 0 || negative == 0) continue;
      bool clear = false;
      for (int e = 0; e < 3 && !clear; ++e) {
        clear = subject_orientation * orient2d(subject_shape[(e + 1) % 3].data(),
                                               subject_shape[(e + 2) % 3].data(), u) <=
                0;
        if (clear) {
          clear = subject_orientation * orient2d(subject_shape[(e + 1) % 3].data(),
                                                 subject_shape[(e + 2) % 3].data(), w) <=
                  0;
        }
      }
      if (!clear) return PredicateCover::kUnknown;
    }
  }
  for (std::size_t a : contributors)
    covering.push_back(partners[a] - 1);
  return PredicateCover::kCovered;
}

// Shared admission, row validation and arrangement proof. predicate_proof
// admits the exact predicate coverage proofs before the arrangement is built.
bool facet_coverage(const double* subject, const double* original_points,
                    std::span<const std::array<int32_t, 4>> original_faces,
                    std::span<const int32_t> rows, std::vector<int32_t>& contributors,
                    bool predicate_proof, std::span<const int64_t> epochs,
                    std::span<const FacetCoverageBounds> bounds, const FacetCoverageIndex* index,
                    std::vector<std::size_t>* scratch) {
  contributors.clear();
  if (rows.empty()) return false;
  if (!bounds.empty() && bounds.size() != original_faces.size()) return false;
  const bool prepared = index != nullptr;
  if (prepared &&
      (!index->valid() || scratch == nullptr || index->faces().data() != original_faces.data() ||
       index->faces().size() != original_faces.size() || index->rows().data() != rows.data() ||
       index->rows().size() != rows.size() || index->bounds().data() != bounds.data()))
    return false;
  std::vector<int32_t> sorted;
  std::span<const int32_t> selected = rows;
  if (!prepared) {
    if (!std::is_sorted(rows.begin(), rows.end())) {
      sorted.assign(rows.begin(), rows.end());
      std::sort(sorted.begin(), sorted.end());
      selected = sorted;
    }
    if (std::adjacent_find(selected.begin(), selected.end()) != selected.end()) return false;
  }
  if (!epochs.empty() &&
      (epochs.size() != rows.size() || !std::equal(rows.begin(), rows.end(), selected.begin()) ||
       !std::is_sorted(epochs.begin(), epochs.end()) || epochs.front() < 0)) {
    return false;
  }

  const std::size_t maximum = std::numeric_limits<std::size_t>::max();
  if (selected.size() >= maximum / 9 ||
      3 * (selected.size() + 1) >
          static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::length_error("Facet coverage input exceeds addressable index range.");
  }
  const std::size_t m = 3 * (selected.size() + 1);
  for (int k = 0; k < 9; ++k) {
    if (!std::isfinite(subject[k])) return false;
  }
  if (!prepared) {
    for (int32_t row : selected) {
      if (row < 0 || static_cast<std::size_t>(row) >= original_faces.size()) return false;
      const auto& face = original_faces[static_cast<std::size_t>(row)];
      for (int corner = 0; corner < 3; ++corner) {
        if (face[corner] < 0) return false;
      }
    }
  }
  if (predicate_proof && epochs.empty()) {
    std::vector<std::size_t> covering;
    switch (predicate_facet_cover(subject, original_points, original_faces, selected, covering,
                                  bounds, index, scratch)) {
      case PredicateCover::kCovered:
        contributors.clear();
        for (std::size_t index : covering)
          contributors.push_back(selected[index]);
        return true;
      case PredicateCover::kRefused:
        return false;
      case PredicateCover::kUnknown:
        break;
    }
  }
  // The arrangement needs an owned, densely indexed coordinate bank only
  // when the direct predicate proof cannot decide.
  std::vector<double> coordinates;
  std::vector<std::int64_t> triangles;
  coordinates.reserve(3 * m);
  triangles.reserve(m);
  coordinates.insert(coordinates.end(), subject, subject + 9);
  for (std::int64_t k = 0; k < 3; ++k)
    triangles.push_back(k);
  for (int32_t row : selected) {
    const auto& face = original_faces[static_cast<std::size_t>(row)];
    for (int corner = 0; corner < 3; ++corner) {
      triangles.push_back(static_cast<std::int64_t>(coordinates.size() / 3));
      const double* point = original_points + 3 * static_cast<std::size_t>(face[corner]);
      coordinates.insert(coordinates.end(), point, point + 3);
    }
  }
  try {
    Arranger arranger(coordinates.data(), static_cast<std::int64_t>(m), triangles.data(), true);
    Kernel& kernel = arranger.kernel();
    const PlaneDef plane{0, 0, 0, 1, 2};
    int axis = -1;
    for (int a = 0; a < 3; ++a) {
      double magnitude = 0.0;
      if (kernel.normal_sign(plane, a, magnitude) != 0) {
        axis = a;
        break;
      }
    }
    if (axis < 0) return false;
    std::vector<std::int64_t> partners;
    partners.reserve(selected.size());
    for (std::size_t index = 0; index < selected.size(); ++index) {
      const auto face = static_cast<std::int64_t>(index + 1);
      const auto* corners = triangles.data() + 3 * face;
      if (kernel.side(plane, corners[0]) != 0 || kernel.side(plane, corners[1]) != 0 ||
          kernel.side(plane, corners[2]) != 0)
        continue;
      const int orientation =
          kernel.orient2d(corners[0], corners[1], corners[2], (axis + 1) % 3, (axis + 2) % 3);
      if (orientation == 0) return false;
      partners.push_back(face);
    }
    if (partners.empty()) return false;
    arranger.face(0, partners);
    const Output& out = arranger.output();
    if (out.fragments.empty()) return false;
    std::vector<int32_t> owners(out.fragments.size(), -1);
    std::vector<int64_t> owner_epochs(epochs.empty() ? 0 : out.fragments.size(), -1);
    std::vector<int64_t> owner_orientations(epochs.empty() ? 0 : out.fragments.size(), 0);
    std::set<std::pair<std::size_t, int64_t>> epoch_owners;
    int64_t source_orientation = 0;
    for (const auto& record : out.coplanar) {
      if (record[2] == 0) return false;
      const auto fragment = static_cast<std::size_t>(record[0]);
      const auto index = static_cast<std::size_t>(record[1] - 1);
      if (epochs.empty()) {
        if (owners[fragment] >= 0 || (source_orientation != 0 && record[2] != source_orientation))
          return false;
        owners[fragment] = selected[index];
        source_orientation = record[2];
        continue;
      }
      const int64_t epoch = epochs.empty() ? 0 : epochs[index];
      if (!epoch_owners.emplace(fragment, epoch).second) return false;
      if (owner_epochs[fragment] > epoch) continue;
      owners[fragment] = selected[index];
      owner_epochs[fragment] = epoch;
      owner_orientations[fragment] = record[2];
    }
    source_orientation = 0;
    for (std::size_t fragment = 0; fragment < owners.size(); ++fragment) {
      if (owners[fragment] < 0) return false;
      // Delegated rows permit public outward/native inward permutations:
      // their material-side orientation was proved by the native edit, not
      // by the host row ordering. Authored epoch-zero PLC rows retain the
      // ordinary orientation requirement.
      if (!epochs.empty() && owner_epochs[fragment] == 0) {
        const int64_t orientation = owner_orientations[fragment];
        if (source_orientation != 0 && orientation != source_orientation) return false;
        source_orientation = orientation;
      }
    }
    std::sort(owners.begin(), owners.end(), [](int32_t a, int32_t b) { return a < b; });
    owners.erase(
        std::unique(owners.begin(), owners.end(), [](int32_t a, int32_t b) { return a == b; }),
        owners.end());
    contributors = std::move(owners);
    return true;
  } catch (const Refusal& refusal) {
    if (refusal.status == PHX_MC_DEGENERATE_INPUT) return false;
    throw;
  }
}

}  // namespace

bool exact_facet_coverage(const double* subject, const double* original_points,
                          std::span<const std::array<int32_t, 4>> original_faces,
                          std::span<const int32_t> rows, std::vector<int32_t>& contributors,
                          std::span<const FacetCoverageBounds> bounds) {
  return facet_coverage(subject, original_points, original_faces, rows, contributors, true, {},
                        bounds, nullptr, nullptr);
}
bool exact_facet_coverage_prepared(const double* subject, const double* original_points,
                                   std::span<const std::array<int32_t, 4>> original_faces,
                                   const FacetCoverageIndex& index,
                                   std::vector<std::size_t>& scratch,
                                   std::vector<int32_t>& contributors) {
  return facet_coverage(subject, original_points, original_faces, index.rows(), contributors, true,
                        {}, index.bounds(), &index, &scratch);
}

bool exact_facet_coverage_by_arrangement(const double* subject, const double* original_points,
                                         std::span<const std::array<int32_t, 4>> original_faces,
                                         std::span<const int32_t> rows,
                                         std::vector<int32_t>& contributors) {
  return facet_coverage(subject, original_points, original_faces, rows, contributors, false, {}, {},
                        nullptr, nullptr);
}

bool exact_facet_history_coverage(const double* subject, const double* original_points,
                                  std::span<const std::array<int32_t, 4>> original_faces,
                                  std::span<const int32_t> rows, std::span<const int64_t> epochs,
                                  std::vector<int32_t>& contributors) {
  return facet_coverage(subject, original_points, original_faces, rows, contributors, false, epochs,
                        {}, nullptr, nullptr);
}

int relative_orient3d_exact(const double* a, const double* b, const double* c, const double* d,
                            double relative_floor, double* score) {
  const double* points[3] = {b, c, d};
  Dyadic columns[3][3], norms[3];
  for (int column = 0; column < 3; ++column) {
    for (int axis = 0; axis < 3; ++axis) {
      columns[column][axis] = Dyadic(points[column][axis]) - Dyadic(a[axis]);
      norms[column] = norms[column] + columns[column][axis] * columns[column][axis];
    }
  }
  const Dyadic determinant =
      det3(columns[0][0], columns[0][1], columns[0][2], columns[1][0], columns[1][1], columns[1][2],
           columns[2][0], columns[2][1], columns[2][2]);
  const Dyadic floor(relative_floor);
  const Dyadic numerator = determinant * determinant;
  const Dyadic threshold = floor * floor * norms[0] * norms[1] * norms[2];
  if (determinant.sign() <= 0 || threshold.sign() <= 0) {
    *score = -1.0;
    return -1;
  }
  std::int64_t ne = 0, de = 0;
  const double nf = numerator.fraction(ne), df = threshold.fraction(de);
  *score = std::ldexp(nf / df, static_cast<int>(ne - de));
  return (numerator - threshold).sign();
}

}  // namespace phx::mc

struct phx_mc_arrangement {
  std::vector<double> vertices;
  std::vector<double> bounds;
  std::vector<std::int8_t> constructions;
  std::vector<std::int64_t> origins;
  std::vector<std::int64_t> fragments;
  std::vector<std::int64_t> fragment_faces;
  std::vector<std::int64_t> contact_edges;
  std::vector<std::int64_t> coplanar;
  std::vector<std::int64_t> locations;
  std::vector<std::int64_t> published_pool;
  // Immutable input copies and the exact construction pool, retained so that
  // membership is decided on the implicit points (never on the rounded
  // publication) and never on caller memory the caller may free or mutate.
  std::vector<double> input_vertices;
  std::vector<std::int64_t> input_triangles;
  std::vector<std::int32_t> input_surfaces;
  std::unique_ptr<phx::mc::Arranger> arranger;
  std::vector<std::int64_t> fragment_components;
  std::vector<std::int32_t> component_windings;
  std::int64_t classified_component_count = 0;
  std::int64_t classified_operand_count = 0;
};

struct phx_mc_reference_tetrahedron_clip {
  phx::mc::ReferenceTetrahedronClip topology;
};

// Exact arrangement output banks own their storage through standard vectors.
struct phx_mc_tetrahedra_arrangement {
  phx::mc::TetrahedraArrangementBanks banks;
};

namespace {

using phx::mc::Kernel;

[[noreturn]] void refuse_publication(const phx::mc::Output& out, std::int64_t id) {
  for (std::size_t index = 0; index < out.fragments.size(); ++index) {
    const auto& triangle = out.fragments[index];
    if (std::find(triangle.begin(), triangle.end(), id) != triangle.end()) {
      throw phx::mc::Refusal{PHX_MC_UNRESOLVED, out.fragment_faces[index]};
    }
  }
  throw phx::mc::Refusal{PHX_MC_INTERNAL_ERROR, -1};
}

struct ArrangementPublication {
  std::vector<std::int64_t> used;
  std::vector<std::int64_t> parent;
  std::vector<std::size_t> order;
  std::vector<std::int64_t> published;
  std::vector<std::int8_t> construction;
  std::vector<std::int64_t> pool_to_root;

  std::int64_t root_index(std::int64_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= pool_to_root.size()) {
      return std::int64_t{-1};
    }
    return pool_to_root[static_cast<std::size_t>(id)];
  }

  std::int64_t map_id(std::int64_t id) const {
    const auto root = root_index(id);
    return root < 0 ? std::int64_t{-1} : published[static_cast<std::size_t>(root)];
  }
};

void prepare_publication_points(Kernel& kernel, const phx::mc::Output& out,
                                ArrangementPublication& state) {
  auto& used = state.used;
  auto& parent = state.parent;
  auto& order = state.order;
  used.reserve(3 * out.fragments.size());
  for (const auto& fragment : out.fragments) {
    used.insert(used.end(), fragment.begin(), fragment.end());
  }
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  const std::size_t n = used.size();
  parent.resize(n);
  std::iota(parent.begin(), parent.end(), 0);
  order.resize(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
    const auto& a = kernel.point(used[left]);
    const auto& b = kernel.point(used[right]);
    for (int axis = 0; axis < 3; ++axis) {
      if (a.x[axis] != b.x[axis]) {
        return a.x[axis] < b.x[axis];
      }
    }
    return left < right;
  });
}

void weld_publication_points(Kernel& kernel, ArrangementPublication& state) {
  const auto& used = state.used;
  auto& parent = state.parent;
  const auto& order = state.order;
  const std::size_t n = used.size();
  double widest = 0.0;
  for (const std::int64_t id : used) {
    widest = std::max(widest, kernel.point(id).bound);
  }
  if (widest == 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      const phx::mc::PoolPoint& p = kernel.point(used[order[i]]);
      for (std::size_t j = i + 1; j < n; ++j) {
        const phx::mc::PoolPoint& q = kernel.point(used[order[j]]);
        if (q.x[0] != p.x[0] || q.x[1] != p.x[1] || q.x[2] != p.x[2]) {
          break;
        }
        const std::int64_t a =
            phx::mc::topology::find_root(parent, static_cast<std::int64_t>(order[i]));
        const std::int64_t b =
            phx::mc::topology::find_root(parent, static_cast<std::int64_t>(order[j]));
        if (a != b) {
          parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
        }
      }
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      const phx::mc::PoolPoint& p = kernel.point(used[order[i]]);
      const double reach = phx::mc::geometry::next_up(p.upper(0) + widest);
      for (std::size_t j = i + 1; j < n; ++j) {
        const phx::mc::PoolPoint& q = kernel.point(used[order[j]]);
        if (q.x[0] > reach) {
          break;
        }
        if (kernel.is_input(used[order[i]]) && kernel.is_input(used[order[j]]) &&
            (p.x[1] != q.x[1] || p.x[2] != q.x[2] || p.x[0] != q.x[0])) {
          continue;
        }
        const std::int64_t a =
            phx::mc::topology::find_root(parent, static_cast<std::int64_t>(order[i]));
        const std::int64_t b =
            phx::mc::topology::find_root(parent, static_cast<std::int64_t>(order[j]));
        if (a != b && kernel.equal(used[order[i]], used[order[j]])) {
          parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
        }
      }
    }
  }
  // Roots are the smallest member (pool ids, input vertices first).
  for (std::size_t index = 0; index < n; ++index) {
    parent[index] = phx::mc::topology::find_root(parent, static_cast<std::int64_t>(index));
  }
  state.pool_to_root.assign(used.empty() ? 0 : static_cast<std::size_t>(used.back() + 1), -1);
  for (std::size_t index = 0; index < n; ++index) {
    state.pool_to_root[static_cast<std::size_t>(used[index])] = parent[index];
  }
}

void certify_publication_points(Kernel& kernel, const phx::mc::Output& out,
                                const ArrangementPublication& state) {
  const auto& used = state.used;
  const auto& parent = state.parent;
  const auto& order = state.order;
  const std::size_t n = used.size();
  // Different exact points must never be merged to repair a rounded carrier.
  // The root representatives retain the lexicographic coordinate ordering.
  std::size_t previous = n;
  for (const std::size_t index : order) {
    if (parent[index] != static_cast<std::int64_t>(index)) {
      continue;
    }
    const auto& point = kernel.point(used[index]);
    if (!std::isfinite(point.bound) || !std::isfinite(point.x[0]) || !std::isfinite(point.x[1]) ||
        !std::isfinite(point.x[2])) {
      refuse_publication(out, used[index]);
    }
    if (previous != n) {
      const auto& before = kernel.point(used[previous]);
      if (point.x[0] == before.x[0] && point.x[1] == before.x[1] && point.x[2] == before.x[2]) {
        refuse_publication(out, used[index]);
      }
    }
    previous = index;
  }
}

void publish_point_representatives(Kernel& kernel, ArrangementPublication& state,
                                   phx_mc_arrangement& result) {
  const auto& used = state.used;
  const auto& parent = state.parent;
  auto& published = state.published;
  auto& construction = state.construction;
  const std::size_t n = used.size();
  published.assign(n, -1);
  construction.assign(n, phx::mc::kTriplePlane);
  for (std::size_t index = 0; index < n; ++index) {
    auto& best = construction[static_cast<std::size_t>(parent[index])];
    best = std::min(best, kernel.point(used[index]).construction);
  }
  for (std::size_t index = 0; index < n; ++index) {
    const std::size_t root = static_cast<std::size_t>(parent[index]);
    if (root != index) {
      continue;
    }
    published[index] = static_cast<std::int64_t>(result.bounds.size());
    const phx::mc::PoolPoint& point = kernel.point(used[index]);
    result.vertices.insert(result.vertices.end(), point.x, point.x + 3);
    result.bounds.push_back(point.bound);
    result.constructions.push_back(construction[index]);
    result.origins.push_back(kernel.is_input(used[index]) ? point.def.vertex : -1);
    result.published_pool.push_back(used[index]);
  }
}

void publish_fragment_carrier(Kernel& kernel, const phx::mc::Output& out,
                              const ArrangementPublication& state, phx_mc_arrangement& result) {
  const auto& used = state.used;
  const auto& published = state.published;
  result.fragments.reserve(3 * out.fragments.size());
  for (std::size_t index = 0; index < out.fragments.size(); ++index) {
    const auto& fragment = out.fragments[index];
    std::array<std::int64_t, 3> representatives;
    for (int corner = 0; corner < 3; ++corner) {
      const auto root = static_cast<std::size_t>(state.root_index(fragment[corner]));
      representatives[corner] = used[root];
      result.fragments.push_back(published[root]);
    }
    if (kernel.is_input(representatives[0]) && kernel.is_input(representatives[1]) &&
        kernel.is_input(representatives[2])) {
      continue;
    }
    const int frame = out.fragment_frames[index];
    const int axis = std::abs(frame) - 1;
    const int orientation = kernel.rounded_orient2d(
        representatives[0], representatives[1], representatives[2], (axis + 1) % 3, (axis + 2) % 3);
    if (orientation != (frame > 0 ? 1 : -1)) {
      throw phx::mc::Refusal{PHX_MC_UNRESOLVED, out.fragment_faces[index]};
    }
  }
  result.fragment_faces.assign(out.fragment_faces.begin(), out.fragment_faces.end());
}

void publish_contact_relations(const phx::mc::Output& out, const ArrangementPublication& state,
                               phx_mc_arrangement& result) {
  std::vector<std::array<std::int64_t, 2>> edges;
  for (const auto& edge : out.contact_edges) {
    const std::int64_t a = state.map_id(edge[0]);
    const std::int64_t b = state.map_id(edge[1]);
    edges.push_back({std::min(a, b), std::max(a, b)});
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
  for (const auto& edge : edges) {
    result.contact_edges.insert(result.contact_edges.end(), edge.begin(), edge.end());
  }
  for (const auto& record : out.coplanar) {
    result.coplanar.insert(result.coplanar.end(), record.begin(), record.end());
  }
  std::vector<std::array<std::int64_t, 3>> locations;
  for (const auto& record : out.locations) {
    const std::int64_t vertex = state.map_id(record[0]);
    if (vertex >= 0) {
      locations.push_back({vertex, record[1], record[2]});
    }
  }
  std::sort(locations.begin(), locations.end());
  locations.erase(std::unique(locations.begin(), locations.end()), locations.end());
  for (const auto& record : locations) {
    result.locations.insert(result.locations.end(), record.begin(), record.end());
  }
}

// Pool order fixes the representative identity: input points first, then
// constructed points in creation order. Rounded carriers are certified only
// after exact welding and before any result coordinates are published.
void publish(Kernel& kernel, const phx::mc::Output& out, phx_mc_arrangement& result) {
  ArrangementPublication state;
  prepare_publication_points(kernel, out, state);
  weld_publication_points(kernel, state);
  certify_publication_points(kernel, out, state);
  publish_point_representatives(kernel, state, result);
  publish_fragment_carrier(kernel, out, state, result);
  publish_contact_relations(out, state, result);
}

// Join fragments of each operand across non-contact shared edges, then count
// exact winding numbers at each component's lowest fragment.
void classify(phx_mc_arrangement& result, std::int64_t operand_count) {
  constexpr std::int32_t kUnclassified = std::numeric_limits<std::int32_t>::min();
  Kernel& kernel = result.arranger->kernel();
  const phx::mc::Output& out = result.arranger->output();
  const std::size_t count = out.fragments.size();
  const std::size_t face_total = result.input_surfaces.size();
  if (operand_count < 1 || static_cast<std::uint64_t>(operand_count) > face_total)
    throw phx::mc::Refusal{PHX_MC_INVALID_INPUT, -1};
  const std::size_t operands = static_cast<std::size_t>(operand_count);
  std::vector<std::int64_t> face_offsets(operands + 1, 0);
  for (std::size_t face = 0; face < face_total; ++face) {
    const std::int32_t label = result.input_surfaces[face];
    if (label < 0 || label >= operand_count)
      throw phx::mc::Refusal{PHX_MC_INVALID_INPUT, static_cast<std::int64_t>(face)};
    ++face_offsets[static_cast<std::size_t>(label) + 1];
  }
  for (std::size_t operand = 0; operand < operands; ++operand) {
    if (face_offsets[operand + 1] == 0) throw phx::mc::Refusal{PHX_MC_INVALID_INPUT, -1};
    face_offsets[operand + 1] += face_offsets[operand];
  }
  std::vector<std::int64_t> operand_faces(face_total);
  {
    std::vector<std::int64_t> cursor(face_offsets.begin(), face_offsets.end() - 1);
    for (std::size_t face = 0; face < face_total; ++face) {
      const auto label = static_cast<std::size_t>(result.input_surfaces[face]);
      operand_faces[static_cast<std::size_t>(cursor[label]++)] = static_cast<std::int64_t>(face);
    }
  }
  const auto operand_of = [&](std::size_t fragment) {
    return static_cast<std::size_t>(
        result.input_surfaces[static_cast<std::size_t>(out.fragment_faces[fragment])]);
  };
  std::vector<std::array<std::int64_t, 4>> sides;
  sides.reserve(3 * count);
  for (std::size_t fragment = 0; fragment < count; ++fragment) {
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const std::int64_t a = result.fragments[3 * fragment + corner];
      const std::int64_t b = result.fragments[3 * fragment + (corner + 1) % 3];
      sides.push_back({std::min(a, b), std::max(a, b),
                       static_cast<std::int64_t>(operand_of(fragment)),
                       static_cast<std::int64_t>(fragment)});
    }
  }
  std::sort(sides.begin(), sides.end());
  const std::size_t edge_count = result.contact_edges.size() / 2;
  const auto contact = [&](std::int64_t low, std::int64_t high) {
    std::size_t first = 0, last = edge_count;
    while (first < last) {
      const std::size_t middle = first + (last - first) / 2;
      const std::int64_t a = result.contact_edges[2 * middle];
      const std::int64_t b = result.contact_edges[2 * middle + 1];
      if (a < low || (a == low && b < high))
        first = middle + 1;
      else
        last = middle;
    }
    return first < edge_count && result.contact_edges[2 * first] == low &&
           result.contact_edges[2 * first + 1] == high;
  };
  std::vector<std::int64_t> parent(count);
  std::iota(parent.begin(), parent.end(), 0);
  for (std::size_t index = 1; index < sides.size(); ++index) {
    const auto& before = sides[index - 1];
    const auto& side = sides[index];
    if (before[0] != side[0] || before[1] != side[1] || before[2] != side[2] ||
        contact(side[0], side[1]))
      continue;
    const std::int64_t a = phx::mc::topology::find_root(parent, before[3]);
    const std::int64_t b = phx::mc::topology::find_root(parent, side[3]);
    parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
  }
  std::vector<std::int64_t> representatives;
  std::vector<std::int64_t> numbering(count, -1);
  std::vector<std::int64_t> components(count, -1);
  for (std::size_t fragment = 0; fragment < count; ++fragment) {
    const auto root = static_cast<std::size_t>(
        phx::mc::topology::find_root(parent, static_cast<std::int64_t>(fragment)));
    if (numbering[root] < 0) {
      numbering[root] = static_cast<std::int64_t>(representatives.size());
      representatives.push_back(static_cast<std::int64_t>(fragment));
    }
    components[fragment] = numbering[root];
  }
  std::vector<std::array<std::int64_t, 2>> coplanar;
  coplanar.reserve(out.coplanar.size());
  for (const auto& record : out.coplanar)
    coplanar.push_back({record[0], result.input_surfaces[static_cast<std::size_t>(record[1])]});
  std::sort(coplanar.begin(), coplanar.end());
  const auto classified = [&](std::size_t fragment, std::size_t operand) {
    return operand != operand_of(fragment) &&
           !std::binary_search(coplanar.begin(), coplanar.end(),
                               std::array<std::int64_t, 2>{static_cast<std::int64_t>(fragment),
                                                           static_cast<std::int64_t>(operand)});
  };
  const std::size_t component_count = representatives.size();
  if (operands != 0 && component_count > std::numeric_limits<std::size_t>::max() / operands)
    throw phx::mc::Refusal{PHX_MC_INDEX_RANGE_ERROR, -1};
  const std::size_t entries = component_count * operands;
  std::vector<std::int32_t> windings(entries, kUnclassified);
  std::vector<std::int8_t> normal_signs(3 * face_total, 2);
  for (std::size_t component = 0; component < component_count; ++component) {
    const auto fragment = static_cast<std::size_t>(representatives[component]);
    const auto& corners = out.fragments[fragment];
    const int axis = std::abs(out.fragment_frames[fragment]) - 1;
    for (std::size_t operand = 0; operand < operands; ++operand) {
      if (!classified(fragment, operand)) continue;
      const auto first = static_cast<std::size_t>(face_offsets[operand]);
      const auto last = static_cast<std::size_t>(face_offsets[operand + 1]);
      int value = 0;
      if (!kernel.winding(corners[0], corners[1], corners[2], axis, result.input_triangles.data(),
                          operand_faces.data() + first, last - first, normal_signs, value)) {
        throw phx::mc::Refusal{PHX_MC_INTERNAL_ERROR, out.fragment_faces[fragment]};
      }
      windings[component * operands + operand] = value;
    }
  }
  result.fragment_components = std::move(components);
  result.component_windings = std::move(windings);
  result.classified_component_count = static_cast<std::int64_t>(component_count);
  result.classified_operand_count = operand_count;
}

// ------------------------------------------------ single-soup self-arrangement

struct SoupBox {
  double lo[3];
  double hi[3];
};

struct SoupMortonItem {
  std::uint64_t code;
  std::int64_t face;
};

struct SoupBvhNode {
  SoupBox box;
  std::int64_t begin;
  std::int64_t end;
  std::int64_t left;
  std::int64_t right;
};

bool soup_boxes_overlap(const SoupBox& a, const SoupBox& b) {
  for (int axis = 0; axis < 3; ++axis) {
    if (a.hi[axis] < b.lo[axis] || b.hi[axis] < a.lo[axis]) return false;
  }
  return true;
}

std::uint32_t soup_spread_bits(std::uint32_t v) {
  v = (v | (v << 16)) & 0x030000ffU;
  v = (v | (v << 8)) & 0x0300f00fU;
  v = (v | (v << 4)) & 0x030c30c3U;
  return (v | (v << 2)) & 0x09249249U;
}

std::int64_t build_soup_bvh(const std::vector<SoupBox>& boxes,
                            const std::vector<SoupMortonItem>& items,
                            std::vector<SoupBvhNode>& nodes, std::int64_t begin, std::int64_t end) {
  const std::int64_t index = static_cast<std::int64_t>(nodes.size());
  nodes.push_back({});
  SoupBox bounds = boxes[static_cast<std::size_t>(items[static_cast<std::size_t>(begin)].face)];
  for (std::int64_t i = begin + 1; i < end; ++i) {
    const SoupBox& b = boxes[static_cast<std::size_t>(items[static_cast<std::size_t>(i)].face)];
    for (int d = 0; d < 3; ++d) {
      bounds.lo[d] = std::min(bounds.lo[d], b.lo[d]);
      bounds.hi[d] = std::max(bounds.hi[d], b.hi[d]);
    }
  }
  nodes[static_cast<std::size_t>(index)] = {bounds, begin, end, -1, -1};
  if (end - begin <= 8) return index;
  const std::int64_t mid = begin + (end - begin) / 2;
  const std::int64_t left = build_soup_bvh(boxes, items, nodes, begin, mid);
  const std::int64_t right = build_soup_bvh(boxes, items, nodes, mid, end);
  nodes[static_cast<std::size_t>(index)].left = left;
  nodes[static_cast<std::size_t>(index)].right = right;
  return index;
}

bool soup_pair_needs_split(const double* vertices, const std::int64_t* triangles, std::int64_t a,
                           std::int64_t b) {
  const std::int64_t* ta = triangles + 3 * a;
  const std::int64_t* tb = triangles + 3 * b;
  const phx::mc::remesh::Triangle ida{ta[0], ta[1], ta[2]};
  const phx::mc::remesh::Triangle idb{tb[0], tb[1], tb[2]};
  std::array<phx::mc::remesh::Point, 3> pa{};
  std::array<phx::mc::remesh::Point, 3> pb{};
  for (int k = 0; k < 3; ++k) {
    for (int d = 0; d < 3; ++d) {
      pa[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)] = vertices[3 * ta[k] + d];
      pb[static_cast<std::size_t>(k)][static_cast<std::size_t>(d)] = vertices[3 * tb[k] + d];
    }
  }
  return !phx::mc::remesh::legal_triangle_contact(pa, ida, pb, idb);
}

void collect_self_overlap_partners(const double* vertices, std::int64_t triangle_count,
                                   const std::int64_t* triangles,
                                   std::vector<std::vector<std::int64_t>>& partners) {
  if (triangle_count <= 1) return;
  const auto n = static_cast<std::size_t>(triangle_count);
  std::vector<SoupBox> boxes(n);
  SoupBox global{};
  for (std::size_t t = 0; t < n; ++t) {
    SoupBox& box = boxes[t];
    for (int d = 0; d < 3; ++d) {
      const double x0 = vertices[3 * triangles[3 * t] + d];
      const double x1 = vertices[3 * triangles[3 * t + 1] + d];
      const double x2 = vertices[3 * triangles[3 * t + 2] + d];
      box.lo[d] = std::min({x0, x1, x2});
      box.hi[d] = std::max({x0, x1, x2});
      if (t == 0) {
        global.lo[d] = box.lo[d];
        global.hi[d] = box.hi[d];
      } else {
        global.lo[d] = std::min(global.lo[d], box.lo[d]);
        global.hi[d] = std::max(global.hi[d], box.hi[d]);
      }
    }
  }
  std::vector<SoupMortonItem> items(n);
  for (std::size_t t = 0; t < n; ++t) {
    std::uint32_t code = 0;
    for (int d = 0; d < 3; ++d) {
      const double span = global.hi[d] - global.lo[d];
      const double center = 0.5 * (boxes[t].lo[d] + boxes[t].hi[d]);
      const double unit = span > 0.0 ? (center - global.lo[d]) / span : 0.0;
      const auto quantized = static_cast<std::uint32_t>(std::clamp(unit * 1023.0, 0.0, 1023.0));
      code |= soup_spread_bits(quantized) << d;
    }
    items[t] = {code, static_cast<std::int64_t>(t)};
  }
  std::sort(items.begin(), items.end(), [](const SoupMortonItem& x, const SoupMortonItem& y) {
    return x.code != y.code ? x.code < y.code : x.face < y.face;
  });
  std::vector<SoupBvhNode> nodes;
  nodes.reserve(n);
  const std::int64_t root = build_soup_bvh(boxes, items, nodes, 0, triangle_count);
  std::vector<std::int64_t> stack;
  stack.reserve(128);
  for (std::int64_t t = 0; t < triangle_count; ++t) {
    const SoupBox& query = boxes[static_cast<std::size_t>(t)];
    stack.clear();
    stack.push_back(root);
    while (!stack.empty()) {
      const SoupBvhNode& node = nodes[static_cast<std::size_t>(stack.back())];
      stack.pop_back();
      if (!soup_boxes_overlap(query, node.box)) continue;
      if (node.left < 0) {
        for (std::int64_t k = node.begin; k < node.end; ++k) {
          const std::int64_t other = items[static_cast<std::size_t>(k)].face;
          if (other <= t) continue;
          if (!soup_boxes_overlap(query, boxes[static_cast<std::size_t>(other)])) continue;
          if (soup_pair_needs_split(vertices, triangles, t, other)) {
            partners[static_cast<std::size_t>(t)].push_back(other);
            partners[static_cast<std::size_t>(other)].push_back(t);
          }
        }
      } else {
        stack.push_back(node.right);
        stack.push_back(node.left);
      }
    }
  }
}

// --------------------------------------- exact 3D arrangement solid extraction

struct UniquePatch {
  std::array<std::int64_t, 3> verts{};
  std::array<std::int64_t, 3> pools{};
  std::int64_t parent_face = -1;
  std::int32_t multiplicity = 0;
  std::int8_t plane_sign = 1;
};

struct RadialEntry {
  std::int64_t tri = -1;
  std::int64_t opp_pool = -1;
  phx::mc::PlaneDef plane{};
  std::int8_t dir = 1;
  std::int8_t edge_normal_sign = 1;
};

double solid_angle_van_oosterom(const double* p, const double* a, const double* b,
                                const double* c) {
  const double ax = a[0] - p[0], ay = a[1] - p[1], az = a[2] - p[2];
  const double bx = b[0] - p[0], by = b[1] - p[1], bz = b[2] - p[2];
  const double cx = c[0] - p[0], cy = c[1] - p[1], cz = c[2] - p[2];
  const double la = std::sqrt(ax * ax + ay * ay + az * az);
  const double lb = std::sqrt(bx * bx + by * by + bz * bz);
  const double lc = std::sqrt(cx * cx + cy * cy + cz * cz);
  if (la == 0.0 || lb == 0.0 || lc == 0.0) return 0.0;
  const double det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  const double ab = ax * bx + ay * by + az * bz;
  const double bc = bx * cx + by * cy + bz * cz;
  const double ca = cx * ax + cy * ay + cz * az;
  const double denom = la * lb * lc + ab * lc + bc * la + ca * lb;
  return 2.0 * std::atan2(det, denom);
}

double generalized_winding_exact_point(const double* query, const std::vector<double>& vertices,
                                       const std::vector<std::int64_t>& triangles) {
  const std::size_t count = triangles.size() / 3;
  double total = 0.0;
  for (std::size_t f = 0; f < count; ++f) {
    const double* a = vertices.data() + 3 * triangles[3 * f];
    const double* b = vertices.data() + 3 * triangles[3 * f + 1];
    const double* c = vertices.data() + 3 * triangles[3 * f + 2];
    total += solid_angle_van_oosterom(query, a, b, c);
  }
  constexpr double kInvFourPi = 1.0 / (4.0 * 3.14159265358979323846);
  return total * kInvFourPi;
}

std::vector<UniquePatch> deduplicate_arrangement_patches(const phx_mc_arrangement& arr,
                                                         std::int64_t& canceled_fragments) {
  struct FragKey {
    std::array<std::int64_t, 3> sorted;
    std::int64_t fragment;
    std::int8_t parity;
  };
  const std::size_t count = arr.fragment_faces.size();
  std::vector<FragKey> keys;
  keys.reserve(count);
  for (std::size_t f = 0; f < count; ++f) {
    std::array<std::int64_t, 3> v = {arr.fragments[3 * f], arr.fragments[3 * f + 1],
                                     arr.fragments[3 * f + 2]};
    std::int8_t parity = 1;
    if (v[0] > v[1]) {
      std::swap(v[0], v[1]);
      parity = static_cast<std::int8_t>(-parity);
    }
    if (v[1] > v[2]) {
      std::swap(v[1], v[2]);
      parity = static_cast<std::int8_t>(-parity);
    }
    if (v[0] > v[1]) {
      std::swap(v[0], v[1]);
      parity = static_cast<std::int8_t>(-parity);
    }
    keys.push_back({v, static_cast<std::int64_t>(f), parity});
  }
  std::sort(keys.begin(), keys.end(), [](const FragKey& x, const FragKey& y) {
    return x.sorted != y.sorted ? x.sorted < y.sorted : x.fragment < y.fragment;
  });
  std::vector<UniquePatch> patches;
  canceled_fragments = 0;
  for (std::size_t i = 0; i < keys.size();) {
    std::size_t j = i + 1;
    std::int64_t sum = keys[i].parity;
    while (j < keys.size() && keys[j].sorted == keys[i].sorted) {
      sum += keys[j].parity;
      ++j;
    }
    if (sum == 0) {
      canceled_fragments += static_cast<std::int64_t>(j - i);
      i = j;
      continue;
    }
    const std::int8_t sign = sum > 0 ? 1 : -1;
    const std::int64_t rep_frag = keys[i].fragment;
    const std::int8_t rep_parity = keys[i].parity;
    UniquePatch patch;
    patch.verts = keys[i].sorted;
    if (sign < 0) std::swap(patch.verts[1], patch.verts[2]);
    for (int k = 0; k < 3; ++k) {
      patch.pools[static_cast<std::size_t>(k)] =
          arr.published_pool[static_cast<std::size_t>(patch.verts[static_cast<std::size_t>(k)])];
    }
    patch.parent_face = arr.fragment_faces[static_cast<std::size_t>(rep_frag)];
    patch.multiplicity = static_cast<std::int32_t>(std::abs(sum));
    patch.plane_sign = static_cast<std::int8_t>(sign * rep_parity);
    patches.push_back(patch);
    canceled_fragments += static_cast<std::int64_t>(j - i - 1);
    i = j;
  }
  return patches;
}

bool winding_is_inside(int value, std::int32_t rule) {
  switch (rule) {
    case PHX_MC_WINDING_NONZERO:
      return value != 0;
    case PHX_MC_WINDING_POSITIVE:
      return value > 0;
    case PHX_MC_WINDING_EVEN_ODD:
      return (value & 1) != 0;
    case PHX_MC_WINDING_GENERALIZED_HALF:
      return value > 0;
    default:
      return value != 0;
  }
}

bool generalized_is_inside(double value, std::int32_t rule) {
  switch (rule) {
    case PHX_MC_WINDING_NONZERO:
      return std::fabs(value) > 0.5;
    case PHX_MC_WINDING_POSITIVE:
    case PHX_MC_WINDING_GENERALIZED_HALF:
      return value > 0.5;
    case PHX_MC_WINDING_EVEN_ODD: {
      const long long rounded = std::llround(value);
      return (rounded & 1LL) != 0;
    }
    default:
      return value > 0.5;
  }
}

struct EdgeFanRecord {
  std::int64_t u;
  std::int64_t v;
  std::vector<RadialEntry> entries;
};

void sort_radial_fan(Kernel& kernel, std::vector<RadialEntry>& fan) {
  if (fan.size() <= 2) return;
  const RadialEntry ref = fan[0];
  std::vector<RadialEntry> upper;
  std::vector<RadialEntry> opposite;
  std::vector<RadialEntry> lower;
  for (std::size_t i = 1; i < fan.size(); ++i) {
    const int s = ref.edge_normal_sign * kernel.side_pool(ref.plane, fan[i].opp_pool);
    if (s > 0)
      upper.push_back(fan[i]);
    else if (s == 0)
      opposite.push_back(fan[i]);
    else
      lower.push_back(fan[i]);
  }
  const auto cmp = [&](const RadialEntry& a, const RadialEntry& b) {
    const int s = a.edge_normal_sign * kernel.side_pool(a.plane, b.opp_pool);
    if (s != 0) return s > 0;
    return a.tri < b.tri;
  };
  std::sort(upper.begin(), upper.end(), cmp);
  std::sort(lower.begin(), lower.end(), cmp);
  fan.clear();
  fan.push_back(ref);
  fan.insert(fan.end(), upper.begin(), upper.end());
  fan.insert(fan.end(), opposite.begin(), opposite.end());
  fan.insert(fan.end(), lower.begin(), lower.end());
}

void audit_surface_topology(std::size_t vertex_count,
                            const std::vector<phx::mc::remesh::Triangle>& triangles,
                            std::int64_t& boundary_edges, std::int64_t& nonmanifold_edges,
                            std::int64_t& nonmanifold_vertices) {
  boundary_edges = 0;
  nonmanifold_edges = 0;
  nonmanifold_vertices = 0;
  const std::size_t n = triangles.size();
  if (n == 0) return;
  struct DirEdge {
    std::int64_t u;
    std::int64_t v;
    std::int64_t corner;
    std::int8_t forward;
  };
  std::vector<DirEdge> edges;
  edges.reserve(3 * n);
  for (std::size_t t = 0; t < n; ++t) {
    for (int k = 0; k < 3; ++k) {
      const std::int64_t a = triangles[t][static_cast<std::size_t>(k)];
      const std::int64_t b = triangles[t][static_cast<std::size_t>((k + 1) % 3)];
      edges.push_back({std::min(a, b), std::max(a, b), static_cast<std::int64_t>(3 * t + k),
                       static_cast<std::int8_t>(a < b ? 1 : -1)});
    }
  }
  std::sort(edges.begin(), edges.end(), [](const DirEdge& x, const DirEdge& y) {
    if (x.u != y.u) return x.u < y.u;
    if (x.v != y.v) return x.v < y.v;
    return x.corner < y.corner;
  });
  std::vector<std::int64_t> parent(3 * n);
  std::iota(parent.begin(), parent.end(), 0);
  const auto unite = [&](std::int64_t a, std::int64_t b) {
    const std::int64_t ra = phx::mc::topology::find_root(parent, a);
    const std::int64_t rb = phx::mc::topology::find_root(parent, b);
    if (ra != rb) parent[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
  };
  const auto next_c = [](std::int64_t c) { return (c % 3 == 2) ? (c - 2) : (c + 1); };
  for (std::size_t i = 0; i < edges.size();) {
    std::size_t j = i + 1;
    while (j < edges.size() && edges[j].u == edges[i].u && edges[j].v == edges[i].v)
      ++j;
    const std::size_t deg = j - i;
    if (deg == 1) {
      ++boundary_edges;
    } else if (deg == 2) {
      if (edges[i].forward == edges[i + 1].forward) {
        ++nonmanifold_edges;
      } else {
        const std::int64_t c0 = edges[i].corner, c0n = next_c(c0);
        const std::int64_t c1 = edges[i + 1].corner, c1n = next_c(c1);
        const std::int64_t c0u = edges[i].forward > 0 ? c0 : c0n;
        const std::int64_t c0v = edges[i].forward > 0 ? c0n : c0;
        const std::int64_t c1u = edges[i + 1].forward > 0 ? c1 : c1n;
        const std::int64_t c1v = edges[i + 1].forward > 0 ? c1n : c1;
        unite(c0u, c1u);
        unite(c0v, c1v);
      }
    } else {
      ++nonmanifold_edges;
    }
    i = j;
  }
  std::vector<std::int64_t> first_root(vertex_count, -1);
  for (std::size_t t = 0; t < n; ++t) {
    for (int k = 0; k < 3; ++k) {
      const std::size_t v = static_cast<std::size_t>(triangles[t][static_cast<std::size_t>(k)]);
      const std::int64_t r =
          phx::mc::topology::find_root(parent, static_cast<std::int64_t>(3 * t + k));
      if (first_root[v] == -1)
        first_root[v] = r;
      else if (first_root[v] >= 0 && first_root[v] != r) {
        ++nonmanifold_vertices;
        first_root[v] = -2;
      }
    }
  }
}

void compact_surface_result(phx::mc::remesh::SurfaceResult& out) {
  const std::size_t old_v = out.points.size();
  std::vector<std::int64_t> remap(old_v, -1);
  std::vector<phx::mc::remesh::Point> kept;
  kept.reserve(old_v);
  for (auto& tri : out.triangles) {
    for (int k = 0; k < 3; ++k) {
      const auto v = static_cast<std::size_t>(tri[static_cast<std::size_t>(k)]);
      if (remap[v] < 0) {
        remap[v] = static_cast<std::int64_t>(kept.size());
        kept.push_back(out.points[v]);
      }
      tri[static_cast<std::size_t>(k)] = remap[v];
    }
  }
  out.points = std::move(kept);
}

int32_t extract_solid_from_arrangement(const phx_mc_arrangement& arr, std::int32_t winding_rule,
                                       bool split_pinches, phx_mc_solid_extraction_report& report,
                                       phx::mc::remesh::SurfaceResult& out) {
  report = {};
  out.points.clear();
  out.triangles.clear();
  out.carried.clear();
  if (winding_rule < PHX_MC_WINDING_NONZERO || winding_rule > PHX_MC_WINDING_GENERALIZED_HALF) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const std::vector<UniquePatch> patches =
      deduplicate_arrangement_patches(arr, report.canceled_coplanar_fragments);
  report.patch_count = static_cast<std::int64_t>(patches.size());
  if (patches.empty()) {
    report.closed = 0;
    return PHX_MC_OK;
  }
  Kernel& kernel = arr.arranger->kernel();
  const std::size_t u_count = patches.size();

  // Build radial edge fans sorted by exact indirect-predicate plane sides.
  struct RawIncident {
    std::int64_t u;
    std::int64_t v;
    RadialEntry entry;
  };
  std::vector<RawIncident> incidents;
  incidents.reserve(3 * u_count);
  for (std::size_t t = 0; t < u_count; ++t) {
    const auto& p = patches[t];
    const std::int64_t* fv = arr.input_triangles.data() + 3 * p.parent_face;
    const phx::mc::PlaneDef plane{0, 0, fv[0], fv[1], fv[2]};
    for (int k = 0; k < 3; ++k) {
      const std::int64_t a = p.verts[static_cast<std::size_t>(k)];
      const std::int64_t b = p.verts[static_cast<std::size_t>((k + 1) % 3)];
      const std::int64_t opp_pool = p.pools[static_cast<std::size_t>((k + 2) % 3)];
      const std::int8_t dir = a < b ? 1 : -1;
      const std::int8_t ens = static_cast<std::int8_t>(dir * p.plane_sign);
      incidents.push_back({std::min(a, b),
                           std::max(a, b),
                           {static_cast<std::int64_t>(t), opp_pool, plane, dir, ens}});
    }
  }
  std::sort(incidents.begin(), incidents.end(), [](const RawIncident& x, const RawIncident& y) {
    if (x.u != y.u) return x.u < y.u;
    if (x.v != y.v) return x.v < y.v;
    return x.entry.tri < y.entry.tri;
  });

  std::vector<std::int64_t> hf_parent(2 * u_count);
  std::iota(hf_parent.begin(), hf_parent.end(), 0);
  const auto unite_hf = [&](std::int64_t a, std::int64_t b) {
    const std::int64_t ra = phx::mc::topology::find_root(hf_parent, a);
    const std::int64_t rb = phx::mc::topology::find_root(hf_parent, b);
    if (ra != rb) hf_parent[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
  };

  std::vector<EdgeFanRecord> fans;
  std::vector<RadialEntry> fan_buf;
  fan_buf.reserve(8);
  std::int64_t arrangement_boundary_edges = 0;
  for (std::size_t i = 0; i < incidents.size();) {
    std::size_t j = i + 1;
    while (j < incidents.size() && incidents[j].u == incidents[i].u &&
           incidents[j].v == incidents[i].v) {
      ++j;
    }
    fan_buf.clear();
    for (std::size_t k = i; k < j; ++k)
      fan_buf.push_back(incidents[k].entry);
    sort_radial_fan(kernel, fan_buf);
    const std::size_t d = fan_buf.size();
    if (d == 1) ++arrangement_boundary_edges;
    for (std::size_t k = 0; k < d; ++k) {
      const RadialEntry& cur = fan_buf[k];
      const RadialEntry& nxt = fan_buf[(k + 1) % d];
      const std::int64_t ccw_cur = cur.dir > 0 ? (2 * cur.tri) : (2 * cur.tri + 1);
      const std::int64_t cw_nxt = nxt.dir > 0 ? (2 * nxt.tri + 1) : (2 * nxt.tri);
      unite_hf(ccw_cur, cw_nxt);
    }
    if (split_pinches && d >= 2) {
      fans.push_back({incidents[i].u, incidents[i].v, fan_buf});
    }
    i = j;
  }

  // Renumber half-face cell components deterministically.
  std::vector<std::int64_t> cell_of(2 * u_count, -1);
  std::vector<std::int64_t> root_to_cell(2 * u_count, -1);
  std::int64_t cell_count = 0;
  for (std::size_t hf = 0; hf < 2 * u_count; ++hf) {
    const auto r = static_cast<std::size_t>(
        phx::mc::topology::find_root(hf_parent, static_cast<std::int64_t>(hf)));
    if (root_to_cell[r] < 0) root_to_cell[r] = cell_count++;
    cell_of[hf] = root_to_cell[r];
  }
  report.cell_count = cell_count;

  // Dual graph adjacency between cells across unique patches.
  struct DualEdge {
    std::int64_t to;
    std::int32_t delta;
  };
  std::vector<std::vector<DualEdge>> dual(static_cast<std::size_t>(cell_count));
  std::vector<std::int64_t> cell_rep_hf(static_cast<std::size_t>(cell_count), -1);
  for (std::size_t t = 0; t < u_count; ++t) {
    const std::int64_t cf = cell_of[2 * t];
    const std::int64_t cb = cell_of[2 * t + 1];
    if (cell_rep_hf[static_cast<std::size_t>(cf)] < 0)
      cell_rep_hf[static_cast<std::size_t>(cf)] = static_cast<std::int64_t>(2 * t);
    if (cell_rep_hf[static_cast<std::size_t>(cb)] < 0)
      cell_rep_hf[static_cast<std::size_t>(cb)] = static_cast<std::int64_t>(2 * t + 1);
    dual[static_cast<std::size_t>(cf)].push_back({cb, patches[t].multiplicity});
    dual[static_cast<std::size_t>(cb)].push_back({cf, -patches[t].multiplicity});
  }

  std::vector<std::uint8_t> cell_inside(static_cast<std::size_t>(cell_count), 0);
  bool exact_succeeded =
      (arrangement_boundary_edges == 0 && winding_rule != PHX_MC_WINDING_GENERALIZED_HALF);
  if (exact_succeeded) {
    const std::size_t input_face_count = arr.input_triangles.size() / 3;
    std::vector<std::int8_t> normal_signs(3 * input_face_count, 2);
    std::vector<std::uint8_t> visited(static_cast<std::size_t>(cell_count), 0);
    std::vector<int> cell_winding(static_cast<std::size_t>(cell_count), 0);
    std::deque<std::int64_t> queue;
    for (std::int64_t c = 0; c < cell_count && exact_succeeded; ++c) {
      if (visited[static_cast<std::size_t>(c)]) continue;
      const std::int64_t hf = cell_rep_hf[static_cast<std::size_t>(c)];
      const std::size_t t = static_cast<std::size_t>(hf / 2);
      const bool is_front = (hf % 2 == 0);
      const auto& p = patches[t];
      const std::int64_t* fv = arr.input_triangles.data() + 3 * p.parent_face;
      const phx::mc::PlaneDef plane{0, 0, fv[0], fv[1], fv[2]};
      int best_axis = -1;
      int best_parent_sign = 0;
      double best_mag = -1.0;
      for (int a = 0; a < 3; ++a) {
        double mag = 0.0;
        const int s = kernel.normal_sign(plane, a, mag);
        if (s != 0 && (best_axis < 0 || mag > best_mag)) {
          best_mag = mag;
          best_axis = a;
          best_parent_sign = s;
        }
      }
      if (best_axis < 0) {
        exact_succeeded = false;
        break;
      }
      const int w_ahead =
          kernel.winding_ahead(p.pools[0], p.pools[1], p.pools[2], best_axis,
                               arr.input_triangles.data(), input_face_count, normal_signs);
      const int front_axis_sign = static_cast<int>(p.plane_sign) * best_parent_sign;
      const int seed_w = (front_axis_sign > 0) ? (is_front ? w_ahead : (w_ahead + p.multiplicity))
                                               : (is_front ? (w_ahead - p.multiplicity) : w_ahead);
      visited[static_cast<std::size_t>(c)] = 1;
      cell_winding[static_cast<std::size_t>(c)] = seed_w;
      queue.push_back(c);
      while (!queue.empty() && exact_succeeded) {
        const std::int64_t cur = queue.front();
        queue.pop_front();
        const int cur_w = cell_winding[static_cast<std::size_t>(cur)];
        for (const DualEdge& edge : dual[static_cast<std::size_t>(cur)]) {
          const int expected = cur_w + edge.delta;
          if (!visited[static_cast<std::size_t>(edge.to)]) {
            visited[static_cast<std::size_t>(edge.to)] = 1;
            cell_winding[static_cast<std::size_t>(edge.to)] = expected;
            queue.push_back(edge.to);
          } else if (cell_winding[static_cast<std::size_t>(edge.to)] != expected) {
            exact_succeeded = false;
            break;
          }
        }
      }
    }
    if (exact_succeeded) {
      for (std::int64_t c = 0; c < cell_count; ++c) {
        cell_inside[static_cast<std::size_t>(c)] =
            winding_is_inside(cell_winding[static_cast<std::size_t>(c)], winding_rule) ? 1 : 0;
      }
    }
  }

  if (!exact_succeeded) {
    report.used_generalized_winding = 1;
    // Group all bounding half-faces per arrangement cell so we pick a
    // non-degenerate representative and clamp the inward probe inside the cell.
    std::vector<std::vector<std::int64_t>> cell_hfs(static_cast<std::size_t>(cell_count));
    for (std::size_t hf = 0; hf < 2 * u_count; ++hf) {
      cell_hfs[static_cast<std::size_t>(cell_of[hf])].push_back(static_cast<std::int64_t>(hf));
    }
    double lo[3] = {arr.vertices[0], arr.vertices[1], arr.vertices[2]};
    double hi[3] = {arr.vertices[0], arr.vertices[1], arr.vertices[2]};
    const std::size_t v_count = arr.vertices.size() / 3;
    for (std::size_t v = 1; v < v_count; ++v) {
      for (int d = 0; d < 3; ++d) {
        lo[d] = std::min(lo[d], arr.vertices[3 * v + static_cast<std::size_t>(d)]);
        hi[d] = std::max(hi[d], arr.vertices[3 * v + static_cast<std::size_t>(d)]);
      }
    }
    const double diag =
        std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                  (hi[2] - lo[2]) * (hi[2] - lo[2]));
    const double base_eps = std::max(1.0e-7 * diag, 1.0e-12);
    const auto ray_hit_distance = [&](const double o[3], const double dir[3], const double* a,
                                      const double* b, const double* cv) -> double {
      const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      const double e2[3] = {cv[0] - a[0], cv[1] - a[1], cv[2] - a[2]};
      const double pvec[3] = {dir[1] * e2[2] - dir[2] * e2[1], dir[2] * e2[0] - dir[0] * e2[2],
                              dir[0] * e2[1] - dir[1] * e2[0]};
      const double det = e1[0] * pvec[0] + e1[1] * pvec[1] + e1[2] * pvec[2];
      if (!(std::fabs(det) > 0.0)) return std::numeric_limits<double>::infinity();
      const double inv_det = 1.0 / det;
      const double tvec[3] = {o[0] - a[0], o[1] - a[1], o[2] - a[2]};
      const double u = (tvec[0] * pvec[0] + tvec[1] * pvec[1] + tvec[2] * pvec[2]) * inv_det;
      constexpr double kBaryTol = 1.0e-9;
      if (u < -kBaryTol || u > 1.0 + kBaryTol) return std::numeric_limits<double>::infinity();
      const double qvec[3] = {tvec[1] * e1[2] - tvec[2] * e1[1], tvec[2] * e1[0] - tvec[0] * e1[2],
                              tvec[0] * e1[1] - tvec[1] * e1[0]};
      const double v = (dir[0] * qvec[0] + dir[1] * qvec[1] + dir[2] * qvec[2]) * inv_det;
      if (v < -kBaryTol || u + v > 1.0 + kBaryTol) return std::numeric_limits<double>::infinity();
      const double s = (e2[0] * qvec[0] + e2[1] * qvec[1] + e2[2] * qvec[2]) * inv_det;
      return (s > 0.0 && std::isfinite(s)) ? s : std::numeric_limits<double>::infinity();
    };

    for (std::int64_t c = 0; c < cell_count; ++c) {
      const auto& hfs = cell_hfs[static_cast<std::size_t>(c)];
      if (hfs.empty()) continue;
      // Pick the largest-area non-degenerate half-face of cell c, and compute cell bbox.
      double clo[3] = {std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::infinity()};
      double chi[3] = {-std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()};
      std::int64_t best_hf = -1;
      double best_nlen = 0.0;
      double best_n[3] = {0.0, 0.0, 0.0};
      for (const std::int64_t hf : hfs) {
        const auto& p = patches[static_cast<std::size_t>(hf / 2)];
        const double* a = arr.vertices.data() + 3 * p.verts[0];
        const double* b = arr.vertices.data() + 3 * p.verts[1];
        const double* cv = arr.vertices.data() + 3 * p.verts[2];
        for (const double* vtx : {a, b, cv}) {
          for (int d = 0; d < 3; ++d) {
            clo[d] = std::min(clo[d], vtx[d]);
            chi[d] = std::max(chi[d], vtx[d]);
          }
        }
        const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        const double e2[3] = {cv[0] - a[0], cv[1] - a[1], cv[2] - a[2]};
        const double n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                             e1[0] * e2[1] - e1[1] * e2[0]};
        const double nlen = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (nlen > best_nlen) {
          best_nlen = nlen;
          best_hf = hf;
          best_n[0] = n[0];
          best_n[1] = n[1];
          best_n[2] = n[2];
        }
      }
      // Fallback to parent input-face normal if all rounded fragments of cell c collapsed.
      if (best_hf < 0) {
        for (const std::int64_t hf : hfs) {
          const auto& p = patches[static_cast<std::size_t>(hf / 2)];
          const std::int64_t* fv = arr.input_triangles.data() + 3 * p.parent_face;
          const double* a = arr.input_vertices.data() + 3 * fv[0];
          const double* b = arr.input_vertices.data() + 3 * fv[1];
          const double* cv = arr.input_vertices.data() + 3 * fv[2];
          const double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
          const double e2[3] = {cv[0] - a[0], cv[1] - a[1], cv[2] - a[2]};
          const double sign = static_cast<double>(p.plane_sign);
          const double n[3] = {sign * (e1[1] * e2[2] - e1[2] * e2[1]),
                               sign * (e1[2] * e2[0] - e1[0] * e2[2]),
                               sign * (e1[0] * e2[1] - e1[1] * e2[0])};
          const double nlen = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
          if (nlen > best_nlen) {
            best_nlen = nlen;
            best_hf = hf;
            best_n[0] = n[0];
            best_n[1] = n[1];
            best_n[2] = n[2];
          }
        }
      }
      if (best_hf < 0 || !(best_nlen > 0.0)) continue;
      const std::size_t t = static_cast<std::size_t>(best_hf / 2);
      const bool is_front = (best_hf % 2 == 0);
      const auto& p = patches[t];
      const double* a = arr.vertices.data() + 3 * p.verts[0];
      const double* b = arr.vertices.data() + 3 * p.verts[1];
      const double* cv = arr.vertices.data() + 3 * p.verts[2];
      const double o[3] = {(a[0] + b[0] + cv[0]) / 3.0, (a[1] + b[1] + cv[1]) / 3.0,
                           (a[2] + b[2] + cv[2]) / 3.0};
      const double inv_nlen = is_front ? (1.0 / best_nlen) : (-1.0 / best_nlen);
      const double dir[3] = {best_n[0] * inv_nlen, best_n[1] * inv_nlen, best_n[2] * inv_nlen};
      // Clamp the inward offset to stay strictly inside thin cells by tracing
      // the inward ray against the cell's own bounding half-faces (O(u_count) total).
      double min_hit = std::numeric_limits<double>::infinity();
      for (const std::int64_t hf2 : hfs) {
        if (hf2 / 2 == best_hf / 2) continue;
        const auto& p2 = patches[static_cast<std::size_t>(hf2 / 2)];
        const double* a2 = arr.vertices.data() + 3 * p2.verts[0];
        const double* b2 = arr.vertices.data() + 3 * p2.verts[1];
        const double* c2 = arr.vertices.data() + 3 * p2.verts[2];
        const double hit = ray_hit_distance(o, dir, a2, b2, c2);
        if (hit < min_hit) min_hit = hit;
      }
      const double cell_diag =
          std::sqrt((chi[0] - clo[0]) * (chi[0] - clo[0]) + (chi[1] - clo[1]) * (chi[1] - clo[1]) +
                    (chi[2] - clo[2]) * (chi[2] - clo[2]));
      double eps = base_eps;
      if (cell_diag > 0.0 && std::isfinite(cell_diag)) {
        eps = std::min(eps, 0.1 * cell_diag);
      }
      if (std::isfinite(min_hit) && min_hit > 0.0) {
        eps = std::min(eps, 0.5 * min_hit);
      }
      const double q[3] = {o[0] + eps * dir[0], o[1] + eps * dir[1], o[2] + eps * dir[2]};
      const double w = generalized_winding_exact_point(q, arr.input_vertices, arr.input_triangles);
      cell_inside[static_cast<std::size_t>(c)] = generalized_is_inside(w, winding_rule) ? 1 : 0;
    }
  }

  // Extract outward-oriented boundary faces separating inside and outside cells.
  std::vector<std::int64_t> patch_to_out(u_count, -1);
  std::vector<std::int8_t> out_flipped;
  const std::size_t pub_v_count = arr.vertices.size() / 3;
  out.points.resize(pub_v_count);
  for (std::size_t v = 0; v < pub_v_count; ++v) {
    out.points[v] = {arr.vertices[3 * v], arr.vertices[3 * v + 1], arr.vertices[3 * v + 2]};
  }
  for (std::size_t t = 0; t < u_count; ++t) {
    const bool in_front = cell_inside[static_cast<std::size_t>(cell_of[2 * t])] != 0;
    const bool in_back = cell_inside[static_cast<std::size_t>(cell_of[2 * t + 1])] != 0;
    if (in_front == in_back) continue;
    patch_to_out[t] = static_cast<std::int64_t>(out.triangles.size());
    if (in_back && !in_front) {
      out.triangles.push_back(patches[t].verts);
      out_flipped.push_back(0);
    } else {
      out.triangles.push_back({patches[t].verts[0], patches[t].verts[2], patches[t].verts[1]});
      out_flipped.push_back(1);
    }
  }

  if (split_pinches && !out.triangles.empty()) {
    // Glue extracted triangle corners across shared radial inside-wedges only,
    // then duplicate vertices once per distinct umbrella component (0 drift).
    const std::size_t out_n = out.triangles.size();
    std::vector<std::int64_t> c_parent(3 * out_n);
    std::iota(c_parent.begin(), c_parent.end(), 0);
    const auto unite_c = [&](std::int64_t a, std::int64_t b) {
      const std::int64_t ra = phx::mc::topology::find_root(c_parent, a);
      const std::int64_t rb = phx::mc::topology::find_root(c_parent, b);
      if (ra != rb) c_parent[static_cast<std::size_t>(std::max(ra, rb))] = std::min(ra, rb);
    };
    const auto find_corner = [&](std::int64_t out_tri, std::int64_t vertex) -> std::int64_t {
      const auto& tri = out.triangles[static_cast<std::size_t>(out_tri)];
      for (int k = 0; k < 3; ++k) {
        if (tri[static_cast<std::size_t>(k)] == vertex) return 3 * out_tri + k;
      }
      return -1;
    };
    for (const EdgeFanRecord& fan : fans) {
      std::vector<std::size_t> active;
      for (std::size_t k = 0; k < fan.entries.size(); ++k) {
        if (patch_to_out[static_cast<std::size_t>(fan.entries[k].tri)] >= 0) active.push_back(k);
      }
      if (active.size() < 2) continue;
      for (std::size_t idx = 0; idx < active.size(); ++idx) {
        const RadialEntry& cur = fan.entries[active[idx]];
        const RadialEntry& nxt = fan.entries[active[(idx + 1) % active.size()]];
        const std::int64_t sector_hf = cur.dir > 0 ? (2 * cur.tri) : (2 * cur.tri + 1);
        if (cell_inside[static_cast<std::size_t>(cell_of[static_cast<std::size_t>(sector_hf)])] ==
            0)
          continue;
        const std::int64_t t1 = patch_to_out[static_cast<std::size_t>(cur.tri)];
        const std::int64_t t2 = patch_to_out[static_cast<std::size_t>(nxt.tri)];
        const std::int64_t c1u = find_corner(t1, fan.u), c2u = find_corner(t2, fan.u);
        const std::int64_t c1v = find_corner(t1, fan.v), c2v = find_corner(t2, fan.v);
        if (c1u >= 0 && c2u >= 0) unite_c(c1u, c2u);
        if (c1v >= 0 && c2v >= 0) unite_c(c1v, c2v);
      }
    }
    std::vector<std::int64_t> first_root(out.points.size(), -1);
    std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> root_vertex;
    for (std::size_t t = 0; t < out_n; ++t) {
      for (int k = 0; k < 3; ++k) {
        const std::int64_t old_v = out.triangles[t][static_cast<std::size_t>(k)];
        const std::int64_t r =
            phx::mc::topology::find_root(c_parent, static_cast<std::int64_t>(3 * t + k));
        if (first_root[static_cast<std::size_t>(old_v)] == -1) {
          first_root[static_cast<std::size_t>(old_v)] = r;
          root_vertex[{old_v, r}] = old_v;
        } else if (first_root[static_cast<std::size_t>(old_v)] != r) {
          auto it = root_vertex.find({old_v, r});
          if (it == root_vertex.end()) {
            const std::int64_t dup = static_cast<std::int64_t>(out.points.size());
            out.points.push_back(out.points[static_cast<std::size_t>(old_v)]);
            root_vertex[{old_v, r}] = dup;
            out.triangles[t][static_cast<std::size_t>(k)] = dup;
            ++report.split_pinch_vertices;
          } else {
            out.triangles[t][static_cast<std::size_t>(k)] = it->second;
          }
        }
      }
    }
  }

  compact_surface_result(out);
  audit_surface_topology(out.points.size(), out.triangles, report.boundary_edge_count,
                         report.nonmanifold_edge_count, report.nonmanifold_vertex_count);
  report.closed = (report.boundary_edge_count == 0 && !out.triangles.empty()) ? 1 : 0;
  return PHX_MC_OK;
}

}  // namespace

extern "C" {

int32_t phx_mc_arrange_triangles(int64_t vertex_count, const double* vertices,
                                 int64_t triangle_count, const int64_t* triangles,
                                 const int32_t* surfaces, int64_t pair_count, const int64_t* pairs,
                                 int64_t* failed_face, phx_mc_arrangement** result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (result == nullptr || failed_face == nullptr || vertices == nullptr ||
        triangles == nullptr || surfaces == nullptr || (pair_count > 0 && pairs == nullptr) ||
        !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(triangle_count, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(pair_count, 2, sizeof(int64_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    *result = nullptr;
    *failed_face = -1;
    for (int64_t index = 0; index < 3 * vertex_count; ++index) {
      if (!std::isfinite(vertices[index])) {
        return PHX_MC_NONFINITE_INPUT;
      }
    }
    for (int64_t index = 0; index < 3 * triangle_count; ++index) {
      if (triangles[index] < 0 || triangles[index] >= vertex_count) {
        *failed_face = index / 3;
        return PHX_MC_INVALID_INPUT;
      }
    }
    std::vector<std::vector<int64_t>> partners(static_cast<std::size_t>(triangle_count));
    for (int64_t index = 0; index < pair_count; ++index) {
      const int64_t a = pairs[2 * index];
      const int64_t b = pairs[2 * index + 1];
      if (a < 0 || b < 0 || a >= triangle_count || b >= triangle_count ||
          surfaces[a] == surfaces[b]) {
        *failed_face = a;
        return PHX_MC_INVALID_INPUT;
      }
      partners[static_cast<std::size_t>(a)].push_back(b);
      partners[static_cast<std::size_t>(b)].push_back(a);
    }
    for (auto& list : partners) {
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    auto handle = std::make_unique<phx_mc_arrangement>();
    handle->input_vertices.assign(vertices, vertices + 3 * vertex_count);
    handle->input_triangles.assign(triangles, triangles + 3 * triangle_count);
    handle->input_surfaces.assign(surfaces, surfaces + triangle_count);
    handle->arranger = std::make_unique<phx::mc::Arranger>(
        handle->input_vertices.data(), vertex_count, handle->input_triangles.data());
    phx::mc::Arranger& arranger = *handle->arranger;
    try {
      for (int64_t t = 0; t < triangle_count; ++t) {
        arranger.face(t, partners[static_cast<std::size_t>(t)]);
      }
      publish(arranger.kernel(), arranger.output(), *handle);
    } catch (const phx::mc::Refusal& refusal) {
      *failed_face = refusal.face;
      return refusal.status;
    }
    *result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_classify(phx_mc_arrangement* result, int64_t operand_count,
                                    int64_t* failed_face) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (result == nullptr || result->arranger == nullptr || failed_face == nullptr)
      return PHX_MC_INVALID_ARGUMENT;
    *failed_face = -1;
    result->fragment_components.clear();
    result->component_windings.clear();
    result->classified_component_count = 0;
    result->classified_operand_count = 0;
    try {
      classify(*result, operand_count);
    } catch (const phx::mc::Refusal& refusal) {
      *failed_face = refusal.face;
      return refusal.status;
    }
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_classification_sizes(const phx_mc_arrangement* result, int64_t* sizes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || sizes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    sizes[0] = result->classified_component_count;
    sizes[1] = result->classified_operand_count;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_export_classification(
    const phx_mc_arrangement* result, int64_t fragment_capacity, int64_t component_capacity,
    int64_t operand_capacity, int64_t* fragment_components, int32_t* component_windings) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || fragment_capacity < 0 || component_capacity < 0 ||
        operand_capacity < 0 || !phx::mc::addressable(fragment_capacity, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(component_capacity, operand_capacity, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (fragment_capacity < static_cast<int64_t>(result->fragment_components.size()) ||
        component_capacity < result->classified_component_count ||
        operand_capacity < result->classified_operand_count) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(result->fragment_components, fragment_components) ||
        !phx::mc::output_bank_valid(result->component_windings, component_windings)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(result->fragment_components, fragment_components);
    phx::mc::copy_output_bank(result->component_windings, component_windings);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_sizes(const phx_mc_arrangement* result, int64_t* sizes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || sizes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    sizes[0] = static_cast<int64_t>(result->bounds.size());
    sizes[1] = static_cast<int64_t>(result->fragment_faces.size());
    sizes[2] = static_cast<int64_t>(result->contact_edges.size() / 2);
    sizes[3] = static_cast<int64_t>(result->coplanar.size() / 3);
    sizes[4] = static_cast<int64_t>(result->locations.size() / 3);
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_export(const phx_mc_arrangement* result, int64_t vertex_capacity,
                                  int64_t fragment_capacity, int64_t contact_edge_capacity,
                                  int64_t coplanar_capacity, int64_t location_capacity,
                                  double* vertices, double* bounds, int8_t* constructions,
                                  int64_t* origins, int64_t* fragments, int64_t* fragment_faces,
                                  int64_t* contact_edges, int64_t* coplanar, int64_t* locations) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || vertex_capacity < 0 || fragment_capacity < 0 ||
        contact_edge_capacity < 0 || coplanar_capacity < 0 || location_capacity < 0 ||
        !phx::mc::addressable(vertex_capacity, 3, sizeof(double)) ||
        !phx::mc::addressable(vertex_capacity, 1, sizeof(double)) ||
        !phx::mc::addressable(vertex_capacity, 1, sizeof(int8_t)) ||
        !phx::mc::addressable(vertex_capacity, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(fragment_capacity, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(fragment_capacity, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(contact_edge_capacity, 2, sizeof(int64_t)) ||
        !phx::mc::addressable(coplanar_capacity, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(location_capacity, 3, sizeof(int64_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (vertex_capacity < static_cast<int64_t>(result->bounds.size()) ||
        fragment_capacity < static_cast<int64_t>(result->fragment_faces.size()) ||
        contact_edge_capacity < static_cast<int64_t>(result->contact_edges.size() / 2) ||
        coplanar_capacity < static_cast<int64_t>(result->coplanar.size() / 3) ||
        location_capacity < static_cast<int64_t>(result->locations.size() / 3)) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(result->vertices, vertices) ||
        !phx::mc::output_bank_valid(result->bounds, bounds) ||
        !phx::mc::output_bank_valid(result->constructions, constructions) ||
        !phx::mc::output_bank_valid(result->origins, origins) ||
        !phx::mc::output_bank_valid(result->fragments, fragments) ||
        !phx::mc::output_bank_valid(result->fragment_faces, fragment_faces) ||
        !phx::mc::output_bank_valid(result->contact_edges, contact_edges) ||
        !phx::mc::output_bank_valid(result->coplanar, coplanar) ||
        !phx::mc::output_bank_valid(result->locations, locations)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    phx::mc::copy_output_bank(result->vertices, vertices);
    phx::mc::copy_output_bank(result->bounds, bounds);
    phx::mc::copy_output_bank(result->constructions, constructions);
    phx::mc::copy_output_bank(result->origins, origins);
    phx::mc::copy_output_bank(result->fragments, fragments);
    phx::mc::copy_output_bank(result->fragment_faces, fragment_faces);
    phx::mc::copy_output_bank(result->contact_edges, contact_edges);
    phx::mc::copy_output_bank(result->coplanar, coplanar);
    phx::mc::copy_output_bank(result->locations, locations);
    return PHX_MC_OK;
  });
}

void phx_mc_arrangement_free(phx_mc_arrangement* result) { delete result; }

int32_t phx_mc_arrange_soup(int64_t vertex_count, const double* vertices, int64_t triangle_count,
                            const int64_t* triangles, int64_t pair_count, const int64_t* pairs,
                            int64_t* failed_face, phx_mc_arrangement** result) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (result == nullptr || failed_face == nullptr || vertices == nullptr ||
        triangles == nullptr || pair_count < 0 || (pair_count > 0 && pairs == nullptr) ||
        !phx::mc::addressable(vertex_count, 3, sizeof(double)) ||
        !phx::mc::addressable(triangle_count, 3, sizeof(int64_t)) ||
        !phx::mc::addressable(pair_count, 2, sizeof(int64_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    *result = nullptr;
    *failed_face = -1;
    for (int64_t index = 0; index < 3 * vertex_count; ++index) {
      if (!std::isfinite(vertices[index])) return PHX_MC_NONFINITE_INPUT;
    }
    for (int64_t index = 0; index < 3 * triangle_count; ++index) {
      if (triangles[index] < 0 || triangles[index] >= vertex_count) {
        *failed_face = index / 3;
        return PHX_MC_INVALID_INPUT;
      }
    }
    std::vector<std::vector<int64_t>> partners(static_cast<std::size_t>(triangle_count));
    if (pair_count == 0 && pairs == nullptr) {
      collect_self_overlap_partners(vertices, triangle_count, triangles, partners);
    } else {
      for (int64_t index = 0; index < pair_count; ++index) {
        const int64_t a = pairs[2 * index];
        const int64_t b = pairs[2 * index + 1];
        if (a < 0 || b < 0 || a >= triangle_count || b >= triangle_count || a == b) {
          *failed_face = a;
          return PHX_MC_INVALID_INPUT;
        }
        if (soup_pair_needs_split(vertices, triangles, a, b)) {
          partners[static_cast<std::size_t>(a)].push_back(b);
          partners[static_cast<std::size_t>(b)].push_back(a);
        }
      }
    }
    for (auto& list : partners) {
      std::sort(list.begin(), list.end());
      list.erase(std::unique(list.begin(), list.end()), list.end());
    }
    auto handle = std::make_unique<phx_mc_arrangement>();
    handle->input_vertices.assign(vertices, vertices + 3 * vertex_count);
    handle->input_triangles.assign(triangles, triangles + 3 * triangle_count);
    handle->input_surfaces.assign(static_cast<std::size_t>(triangle_count), 0);
    handle->arranger = std::make_unique<phx::mc::Arranger>(
        handle->input_vertices.data(), vertex_count, handle->input_triangles.data());
    phx::mc::Arranger& arranger = *handle->arranger;
    try {
      for (int64_t t = 0; t < triangle_count; ++t) {
        arranger.face(t, partners[static_cast<std::size_t>(t)]);
      }
      publish(arranger.kernel(), arranger.output(), *handle);
    } catch (const phx::mc::Refusal& refusal) {
      *failed_face = refusal.face;
      return refusal.status;
    }
    *result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_extract_solid(const phx_mc_arrangement* arrangement,
                                         int32_t winding_rule, int32_t split_nonmanifold_pinches,
                                         phx_mc_solid_extraction_report* report,
                                         void** out_surface) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    if (arrangement == nullptr || arrangement->arranger == nullptr || report == nullptr ||
        out_surface == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    *out_surface = nullptr;
    auto surface = std::make_unique<phx::mc::remesh::SurfaceResult>();
    const int32_t status = extract_solid_from_arrangement(
        *arrangement, winding_rule, split_nonmanifold_pinches != 0, *report, *surface);
    if (status != PHX_MC_OK) return status;
    *out_surface = surface.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_arrangement_boundary_edge_count(const phx_mc_arrangement* arrangement,
                                               int64_t* boundary_edge_count) {
  return phx::mc::guarded([&]() -> int32_t {
    if (arrangement == nullptr || boundary_edge_count == nullptr) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const std::size_t f_count = arrangement->fragment_faces.size();
    if (f_count == 0) {
      *boundary_edge_count = 0;
      return PHX_MC_OK;
    }
    const std::size_t v_count = arrangement->vertices.size() / 3;
    std::int64_t open_edges = 0;
    if (v_count <= 0xffffffffULL) {
      std::vector<std::uint64_t> keys;
      keys.reserve(3 * f_count);
      for (std::size_t f = 0; f < f_count; ++f) {
        const std::int64_t* tri = arrangement->fragments.data() + 3 * f;
        for (int k = 0; k < 3; ++k) {
          const std::int64_t a = tri[k];
          const std::int64_t b = tri[(k + 1) % 3];
          const auto u = static_cast<std::uint64_t>(std::min(a, b));
          const auto v = static_cast<std::uint64_t>(std::max(a, b));
          keys.push_back((u << 32) | v);
        }
      }
      std::sort(keys.begin(), keys.end());
      for (std::size_t i = 0; i < keys.size();) {
        std::size_t j = i + 1;
        while (j < keys.size() && keys[j] == keys[i])
          ++j;
        if (j - i == 1) ++open_edges;
        i = j;
      }
    } else {
      struct PairKey {
        std::int64_t u;
        std::int64_t v;
        bool operator<(const PairKey& o) const { return u != o.u ? u < o.u : v < o.v; }
        bool operator==(const PairKey& o) const { return u == o.u && v == o.v; }
      };
      std::vector<PairKey> keys;
      keys.reserve(3 * f_count);
      for (std::size_t f = 0; f < f_count; ++f) {
        const std::int64_t* tri = arrangement->fragments.data() + 3 * f;
        for (int k = 0; k < 3; ++k) {
          const std::int64_t a = tri[k];
          const std::int64_t b = tri[(k + 1) % 3];
          keys.push_back({std::min(a, b), std::max(a, b)});
        }
      }
      std::sort(keys.begin(), keys.end());
      for (std::size_t i = 0; i < keys.size();) {
        std::size_t j = i + 1;
        while (j < keys.size() && keys[j] == keys[i])
          ++j;
        if (j - i == 1) ++open_edges;
        i = j;
      }
    }
    *boundary_edge_count = open_edges;
    return PHX_MC_OK;
  });
}

int32_t phx_mc_clip_reference_triangle_exact(const uint32_t* words, int64_t word_count,
                                             const int64_t* offsets, const int8_t* signs,
                                             int32_t vertex_capacity, int32_t* supporting_planes,
                                             int32_t* edge_labels, int32_t* vertex_count) {
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    return phx::mc::clip_reference_triangle_exact(words, word_count, offsets, signs,
                                                  vertex_capacity, supporting_planes, edge_labels,
                                                  vertex_count);
  });
}

int32_t phx_mc_clip_reference_tetrahedron_exact(
    const phx_mc_clip_reference_tetrahedron_exact_request* request) {
  if (request == nullptr || request->result == nullptr) return PHX_MC_INVALID_ARGUMENT;
  *request->result = nullptr;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    phx::mc::ReferenceTetrahedronClip topology;
    const int32_t status = phx::mc::clip_reference_tetrahedron_exact(
        request->words, request->word_count, request->offsets, request->signs, request->plane_count,
        topology);
    if (status != PHX_MC_OK) return status;
    auto handle = std::make_unique<phx_mc_reference_tetrahedron_clip>();
    handle->topology = std::move(topology);
    *request->result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_reference_tetrahedron_clip_sizes(const phx_mc_reference_tetrahedron_clip* result,
                                                int64_t* sizes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || sizes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& topology = result->topology;
    sizes[0] = static_cast<int64_t>(topology.supporting_planes.size() / 3);
    sizes[1] = static_cast<int64_t>(topology.face_planes.size());
    sizes[2] = static_cast<int64_t>(topology.face_vertices.size());
    sizes[3] = static_cast<int64_t>(topology.incident_planes.size());
    return PHX_MC_OK;
  });
}

int32_t phx_mc_reference_tetrahedron_clip_export(
    const phx_mc_reference_tetrahedron_clip* result, int64_t vertex_capacity,
    int32_t* supporting_planes, int64_t incident_offset_capacity, int32_t* vertex_incident_offsets,
    int64_t incident_plane_capacity, int32_t* vertex_incident_planes, int64_t face_offset_capacity,
    int32_t* face_offsets, int64_t face_plane_capacity, int32_t* face_planes,
    int64_t face_vertex_capacity, int32_t* face_vertices) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || vertex_capacity < 0 || incident_offset_capacity < 0 ||
        incident_plane_capacity < 0 || face_offset_capacity < 0 || face_plane_capacity < 0 ||
        face_vertex_capacity < 0 || !phx::mc::addressable(vertex_capacity, 3, sizeof(int32_t)) ||
        !phx::mc::addressable(incident_offset_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(incident_plane_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(face_offset_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(face_plane_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(face_vertex_capacity, 1, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& topology = result->topology;
    const int64_t vertices = static_cast<int64_t>(topology.supporting_planes.size() / 3);
    const int64_t faces = static_cast<int64_t>(topology.face_planes.size());
    if (vertex_capacity < vertices ||
        incident_offset_capacity < static_cast<int64_t>(topology.incident_offsets.size()) ||
        incident_plane_capacity < static_cast<int64_t>(topology.incident_planes.size()) ||
        face_offset_capacity < static_cast<int64_t>(topology.face_offsets.size()) ||
        face_plane_capacity < faces ||
        face_vertex_capacity < static_cast<int64_t>(topology.face_vertices.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (vertex_incident_offsets == nullptr || face_offsets == nullptr ||
        (vertices > 0 && supporting_planes == nullptr) ||
        (!topology.incident_planes.empty() && vertex_incident_planes == nullptr) ||
        (faces > 0 && face_planes == nullptr) ||
        (!topology.face_vertices.empty() && face_vertices == nullptr)) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    if (!topology.supporting_planes.empty())
      std::copy(topology.supporting_planes.begin(), topology.supporting_planes.end(),
                supporting_planes);
    std::copy(topology.incident_offsets.begin(), topology.incident_offsets.end(),
              vertex_incident_offsets);
    if (!topology.incident_planes.empty())
      std::copy(topology.incident_planes.begin(), topology.incident_planes.end(),
                vertex_incident_planes);
    std::copy(topology.face_offsets.begin(), topology.face_offsets.end(), face_offsets);
    if (!topology.face_planes.empty())
      std::copy(topology.face_planes.begin(), topology.face_planes.end(), face_planes);
    if (!topology.face_vertices.empty())
      std::copy(topology.face_vertices.begin(), topology.face_vertices.end(), face_vertices);
    return PHX_MC_OK;
  });
}

void phx_mc_reference_tetrahedron_clip_free(phx_mc_reference_tetrahedron_clip* result) {
  delete result;
}

int32_t phx_mc_arrange_tetrahedra_exact(const phx_mc_arrange_tetrahedra_exact_request* request) {
  if (request == nullptr || request->result == nullptr) return PHX_MC_INVALID_ARGUMENT;
  *request->result = nullptr;
  return phx::mc::guarded([&]() -> int32_t {
    const phx::mc::GradualNearestScope mode;
    if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
    phx::mc::TetrahedraArrangementBanks banks;
    const int32_t status = phx::mc::arrange_tetrahedra_exact(request, banks);
    if (status != PHX_MC_OK) return status;
    auto handle = std::make_unique<phx_mc_tetrahedra_arrangement>();
    handle->banks = std::move(banks);
    *request->result = handle.release();
    return PHX_MC_OK;
  });
}

int32_t phx_mc_tetrahedra_arrangement_sizes(const phx_mc_tetrahedra_arrangement* result,
                                            int64_t* sizes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || sizes == nullptr) return PHX_MC_INVALID_ARGUMENT;
    const auto& banks = result->banks;
    sizes[0] = static_cast<int64_t>(banks.vertex_input_index.size());
    sizes[1] = static_cast<int64_t>(banks.vertex_words.size());
    sizes[2] = static_cast<int64_t>(banks.cell_face_offsets.size()) - 1;
    sizes[3] = static_cast<int64_t>(banks.face_planes.size());
    sizes[4] = static_cast<int64_t>(banks.face_vertices.size());
    return PHX_MC_OK;
  });
}

int32_t phx_mc_tetrahedra_arrangement_export(const phx_mc_tetrahedra_arrangement* result,
                                             int64_t vertex_capacity, int64_t vertex_word_capacity,
                                             int64_t job_offset_capacity,
                                             int64_t face_offset_capacity, int64_t face_capacity,
                                             int64_t face_entry_capacity, uint32_t* vertex_words,
                                             int64_t* vertex_word_offsets, int8_t* vertex_signs,
                                             int32_t* vertex_input_index,
                                             int64_t* cell_face_offsets, int64_t* face_offsets,
                                             int32_t* face_vertices, int32_t* face_planes) {
  return phx::mc::guarded([&]() -> int32_t {
    if (result == nullptr || vertex_capacity < 0 || vertex_word_capacity < 0 ||
        job_offset_capacity < 0 || face_offset_capacity < 0 || face_capacity < 0 ||
        face_entry_capacity < 0 ||
        vertex_capacity > (std::numeric_limits<int64_t>::max() - 1) / 4 ||
        !phx::mc::addressable(vertex_capacity, 4, sizeof(int64_t)) ||
        !phx::mc::addressable(4 * vertex_capacity + 1, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(vertex_capacity, 4, sizeof(int8_t)) ||
        !phx::mc::addressable(vertex_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(vertex_word_capacity, 1, sizeof(uint32_t)) ||
        !phx::mc::addressable(job_offset_capacity, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(face_offset_capacity, 1, sizeof(int64_t)) ||
        !phx::mc::addressable(face_capacity, 1, sizeof(int32_t)) ||
        !phx::mc::addressable(face_entry_capacity, 1, sizeof(int32_t))) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const auto& banks = result->banks;
    if (vertex_capacity < static_cast<int64_t>(banks.vertex_input_index.size()) ||
        vertex_word_capacity < static_cast<int64_t>(banks.vertex_words.size()) ||
        job_offset_capacity < static_cast<int64_t>(banks.cell_face_offsets.size()) ||
        face_offset_capacity < static_cast<int64_t>(banks.face_offsets.size()) ||
        face_capacity < static_cast<int64_t>(banks.face_planes.size()) ||
        face_entry_capacity < static_cast<int64_t>(banks.face_vertices.size())) {
      return PHX_MC_CAPACITY_EXCEEDED;
    }
    if (!phx::mc::output_bank_valid(banks.vertex_words, vertex_words) ||
        !phx::mc::output_bank_valid(banks.vertex_word_offsets, vertex_word_offsets) ||
        !phx::mc::output_bank_valid(banks.vertex_signs, vertex_signs) ||
        !phx::mc::output_bank_valid(banks.vertex_input_index, vertex_input_index) ||
        !phx::mc::output_bank_valid(banks.cell_face_offsets, cell_face_offsets) ||
        !phx::mc::output_bank_valid(banks.face_offsets, face_offsets) ||
        !phx::mc::output_bank_valid(banks.face_vertices, face_vertices) ||
        !phx::mc::output_bank_valid(banks.face_planes, face_planes))
      return PHX_MC_INVALID_ARGUMENT;
    phx::mc::copy_output_bank(banks.vertex_words, vertex_words);
    phx::mc::copy_output_bank(banks.vertex_word_offsets, vertex_word_offsets);
    phx::mc::copy_output_bank(banks.vertex_signs, vertex_signs);
    phx::mc::copy_output_bank(banks.vertex_input_index, vertex_input_index);
    phx::mc::copy_output_bank(banks.cell_face_offsets, cell_face_offsets);
    phx::mc::copy_output_bank(banks.face_offsets, face_offsets);
    phx::mc::copy_output_bank(banks.face_vertices, face_vertices);
    phx::mc::copy_output_bank(banks.face_planes, face_planes);
    return PHX_MC_OK;
  });
}

void phx_mc_tetrahedra_arrangement_free(phx_mc_tetrahedra_arrangement* result) { delete result; }

}  // extern "C"
