//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Exact source-witness validation, ancestry coverage, and orientation authority.
#include "tet_mesh.hpp"
#include "dyadic.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

#include "facet_coverage.hpp"
#include "geometry3.hpp"
#include "exact_scalar.hpp"
#include "floating_point_mode.hpp"
#include "predicates.hpp"

namespace phx::mc {
namespace {

bool same_bits(double a, double b) {
  return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

// `image` is exact, with a normal least bit when nonzero. Check that the
// image lies in the supplied carrier's round-to-nearest-even cell without
// first estimating and rounding it.
bool rounded_to(const Expansion& image, double carrier) {
  if (carrier == 0.0) return image.is_zero() && same_bits(carrier, 0.0);
  const Expansion delta = image - Expansion(carrier);
  const int direction = delta.sign();
  if (direction == 0) return true;
  const double infinity = std::numeric_limits<double>::infinity();
  const double neighbor = std::nextafter(carrier, direction > 0 ? infinity : -infinity);
  // Both endpoints are normal and within a factor of two, so their difference
  // and its half are exactly representable. This also handles powers of two,
  // where the gaps above and below differ.
  const double half_gap = (neighbor - carrier) * 0.5;
  const int beyond_midpoint = direction * (delta - Expansion(half_gap)).sign();
  return beyond_midpoint < 0 ||
         (beyond_midpoint == 0 && (std::bit_cast<std::uint64_t>(carrier) & 1U) == 0);
}

int exact_orientation(const Expansion* const points[4][3]) {
  const Expansion x0 = *points[1][0] - *points[0][0];
  const Expansion y0 = *points[1][1] - *points[0][1];
  const Expansion z0 = *points[1][2] - *points[0][2];
  const Expansion x1 = *points[2][0] - *points[0][0];
  const Expansion y1 = *points[2][1] - *points[0][1];
  const Expansion z1 = *points[2][2] - *points[0][2];
  const Expansion x2 = *points[3][0] - *points[0][0];
  const Expansion y2 = *points[3][1] - *points[0][1];
  const Expansion z2 = *points[3][2] - *points[0][2];
  return (x0 * (y1 * z2 - z1 * y2) - y0 * (x1 * z2 - z1 * x2) + z0 * (x1 * y2 - y1 * x2)).sign();
}

// These scratch records validate source witnesses only; edit ancestry is
// validated on the original change payload before it enters the mesh state.
TetEditVertex source_witness_record(std::uint64_t id, const double* carrier,
                                    const SourceWitness& witness) {
  TetEditVertex vertex{};
  vertex.id = id;
  std::copy_n(carrier, 3, vertex.carrier.begin());
  vertex.witness = witness;
  vertex.ancestry = {};
  return vertex;
}

// n = first axis x second axis of a declared plane (origin, first axis,
// second axis), exactly.
void plane_normal(const double* plane, Expansion* normal) {
  const double* u = plane + 3;
  const double* v = plane + 6;
  normal[0] = Expansion::product(u[1], v[2]) - Expansion::product(u[2], v[1]);
  normal[1] = Expansion::product(u[2], v[0]) - Expansion::product(u[0], v[2]);
  normal[2] = Expansion::product(u[0], v[1]) - Expansion::product(u[1], v[0]);
}

// Dropping the fixed coordinate is an exact orthogonal projection for a
// Cartesian plane. Cyclic tangent axes preserve the cross product sign.
int cartesian_plane_axis(const double* plane) {
  for (int axis = 0; axis < 3; ++axis) {
    if (plane[3 + axis] == 0.0 && plane[6 + axis] == 0.0) return axis;
  }
  return -1;
}

using ProjectedPoint = std::array<double, 2>;

ProjectedPoint cartesian_projection(const double* point, int axis) {
  return {point[(axis + 1) % 3], point[(axis + 2) % 3]};
}

int cartesian_orientation(const ProjectedPoint& a, const ProjectedPoint& b,
                          const ProjectedPoint& c) {
  return orient2d(a.data(), b.data(), c.data());
}

FacetCoverageBounds cartesian_bounds(const double* point, int axis) {
  const auto p = cartesian_projection(point, axis);
  return {{p[0], p[1]}, {p[0], p[1]}, true};
}

// n.(point - origin), exactly.
Expansion plane_offset(const double* plane, const Expansion* normal, const double* point) {
  return normal[0] * Expansion::difference(point[0], plane[0]) +
         normal[1] * Expansion::difference(point[1], plane[1]) +
         normal[2] * Expansion::difference(point[2], plane[2]);
}

// Sign of n.(a x b).
int triple_sign(const Expansion* n, const Expansion* a, const Expansion* b) {
  return (n[0] * (a[1] * b[2] - a[2] * b[1]) + n[1] * (a[2] * b[0] - a[0] * b[2]) +
          n[2] * (a[0] * b[1] - a[1] * b[0]))
      .sign();
}
int triple_sign(const Dyadic* n, const Expansion* a, const Expansion* b) {
  Dyadic x[3], y[3];
  for (int axis = 0; axis < 3; ++axis) {
    x[axis] = exact::to_dyadic(a[axis]);
    y[axis] = exact::to_dyadic(b[axis]);
  }
  return (n[0] * (x[1] * y[2] - x[2] * y[1]) + n[1] * (x[2] * y[0] - x[0] * y[2]) +
          n[2] * (x[0] * y[1] - x[1] * y[0]))
      .sign();
}

// Orientation of the orthogonal projections of a, b, c onto a plane of
// normal n, seen from n: projection changes b - a and c - a only by multiples
// of n, which leave n.((b - a) x (c - a)) unchanged.
template <typename Normal>
int projected_orientation(const Normal* n, const Expansion* a, const Expansion* b,
                          const Expansion* c) {
  Expansion ab[3];
  Expansion ac[3];
  for (int axis = 0; axis < 3; ++axis) {
    ab[axis] = b[axis] - a[axis];
    ac[axis] = c[axis] - a[axis];
  }
  return triple_sign(n, ab, ac);
}

// Whether the projected closed segment pq meets the open interior of the
// positively oriented projected triangle t (separating-axis test over the
// triangle's edges and the segment's line, all exact).
template <typename Point, typename Orientation>
bool meets_open_triangle(const Point& p, const Point& q, const Point* t,
                         const Orientation& orientation) {
  for (int edge = 0; edge < 3; ++edge) {
    const Point& a = t[edge];
    const Point& b = t[(edge + 1) % 3];
    if (orientation(a, b, p) <= 0 && orientation(a, b, q) <= 0) {
      return false;
    }
  }
  const int sides[3] = {orientation(p, q, t[0]), orientation(p, q, t[1]), orientation(p, q, t[2])};
  const bool nonnegative = sides[0] >= 0 && sides[1] >= 0 && sides[2] >= 0;
  const bool nonpositive = sides[0] <= 0 && sides[1] <= 0 && sides[2] <= 0;
  return !nonnegative && !nonpositive;
}

template <typename Normal>
bool segment_meets_open_triangle(const Normal* n, const Expansion* p, const Expansion* q,
                                 const Expansion* const* t) {
  return meets_open_triangle(p, q, t,
                             [n](const Expansion* a, const Expansion* b, const Expansion* c) {
                               return projected_orientation(n, a, b, c);
                             });
}

bool declared_plane_point(const double* plane, const double* parameters, Expansion* point) {
  if (!std::isfinite(parameters[0]) || !std::isfinite(parameters[1])) return false;
  for (int axis = 0; axis < 3; ++axis) {
    point[axis] = Expansion(plane[axis]) + Expansion(plane[3 + axis]).scaled(parameters[0]) +
                  Expansion(plane[6 + axis]).scaled(parameters[1]);
  }
  return true;
}
// Evaluate affine distances as exact dyadic quantities. The witness and carrier
// remain in index coordinates; only their difference is transformed.

void affine_vector(const double* matrix, const Dyadic* input, Dyadic* output) {
  for (int row = 0; row < 3; ++row) {
    output[row] = Dyadic(matrix[3 * row]) * input[0] + Dyadic(matrix[3 * row + 1]) * input[1] +
                  Dyadic(matrix[3 * row + 2]) * input[2];
  }
}

Dyadic dyadic_dot(const Dyadic* a, const Dyadic* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double upward_sqrt_quotient(const Dyadic& numerator, const Dyadic& denominator) {
  if (numerator.is_zero()) return 0.0;
  std::int64_t ne = 0, de = 0;
  const double nf = numerator.fraction(ne), df = denominator.fraction(de);
  const std::int64_t exponent = ne - de;
  const std::int64_t half = exponent >= 0 ? exponent / 2 : -((-exponent + 1) / 2);
  if (half > 1024) return std::numeric_limits<double>::infinity();
  if (half < -1075) return std::numeric_limits<double>::denorm_min();
  double result =
      std::ldexp(std::sqrt((nf / df) * (exponent - 2 * half ? 2.0 : 1.0)), static_cast<int>(half));
  if (!std::isfinite(result)) return std::numeric_limits<double>::infinity();
  while ((Dyadic(result) * Dyadic(result) * denominator - numerator).sign() < 0) {
    result = std::nextafter(result, std::numeric_limits<double>::infinity());
    if (!std::isfinite(result)) return result;
  }
  return result;
}

double affine_distance(const double* matrix, const double* carrier, const Expansion* point) {
  Dyadic difference[3], world[3];
  for (int axis = 0; axis < 3; ++axis) {
    difference[axis] = Dyadic(carrier[axis]) - exact::to_dyadic(point[axis]);
  }
  affine_vector(matrix, difference, world);
  return upward_sqrt_quotient(dyadic_dot(world, world), Dyadic(1.0));
}

// Index-space covector for physical orthogonal projection orientation.
void affine_projection_normal(const double* plane, const std::array<double, 9>& matrix,
                              Dyadic* normal) {
  Dyadic u[3], v[3], world_normal[3];
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      u[row] = u[row] + Dyadic(matrix[3 * row + column]) * Dyadic(plane[3 + column]);
      v[row] = v[row] + Dyadic(matrix[3 * row + column]) * Dyadic(plane[6 + column]);
    }
  }
  for (int axis = 0; axis < 3; ++axis) {
    const int j = (axis + 1) % 3, k = (axis + 2) % 3;
    world_normal[axis] = u[j] * v[k] - u[k] * v[j];
  }
  for (int axis = 0; axis < 3; ++axis) {
    const int j = (axis + 1) % 3, k = (axis + 2) % 3;
    for (int row = 0; row < 3; ++row) {
      const int s = (row + 1) % 3, t = (row + 2) % 3;
      normal[axis] = normal[axis] +
                     world_normal[row] * (Dyadic(matrix[3 * s + j]) * Dyadic(matrix[3 * t + k]) -
                                          Dyadic(matrix[3 * t + j]) * Dyadic(matrix[3 * s + k]));
    }
  }
}
// These two linear coordinates are constant along the projection normal.
// Their 2D orientation equals n[axis] * n dot ((b-a) x (c-a)).
FacetCoverageBounds projected_bounds(const Dyadic* normal, const Dyadic* point, int axis,
                                     const Dyadic& denominator) {
  FacetCoverageBounds result{};
  for (int coordinate = 0; coordinate < 2; ++coordinate) {
    const int other = (axis + 1 + coordinate) % 3;
    const Dyadic value = normal[axis] * point[other] - normal[other] * point[axis];
    const auto bound = exact::directed_quotient_bounds(value, denominator);
    result.lower[coordinate] = bound.lower;
    result.upper[coordinate] = bound.upper;
  }
  result.nondegenerate = true;
  return result;
}

void affine_plane_vectors(const double* plane, const double* carrier,
                          const std::array<double, 9>& matrix, Dyadic* first, Dyadic* second,
                          Dyadic* offset) {
  Dyadic u[3], v[3], r[3];
  for (int axis = 0; axis < 3; ++axis) {
    u[axis] = Dyadic(plane[3 + axis]);
    v[axis] = Dyadic(plane[6 + axis]);
    r[axis] = Dyadic(carrier[axis]) - Dyadic(plane[axis]);
  }
  affine_vector(matrix.data(), u, first);
  affine_vector(matrix.data(), v, second);
  affine_vector(matrix.data(), r, offset);
}

void dyadic_cross(const Dyadic* a, const Dyadic* b, Dyadic* result) {
  for (int axis = 0; axis < 3; ++axis) {
    const int j = (axis + 1) % 3, k = (axis + 2) % 3;
    result[axis] = a[j] * b[k] - a[k] * b[j];
  }
}

double plane_deviation(const double* plane, const Expansion* point, const double* position) {
  Expansion normal[3];
  plane_normal(plane, normal);
  return plane_offset(plane, normal, position).is_zero() ? 0.0 : outward_distance(position, point);
}
}  // namespace

double outward_affine_distance(const double* matrix, const double* position,
                               const Expansion* point) {
  return affine_distance(matrix, position, point);
}

double declared_plane_deviation(const double* plane, const double* parameters,
                                const double* position) {
  Expansion point[3];
  return declared_plane_point(plane, parameters, point) ? plane_deviation(plane, point, position)
                                                        : -1.0;
}
double TetMesh::metric_source_deviation(const double* const* corners, SourceStratum stratum,
                                        const double* parameters, const double* position) const {
  if (!metric_active_) return source_deviation(corners, stratum, parameters, position);
  Expansion point[3];
  if (!source_point(corners, stratum, parameters, point)) return -1.0;
  return on_source_entity(corners, stratum, position)
             ? 0.0
             : affine_distance(metric_.data(), position, point);
}

double TetMesh::metric_declared_plane_deviation(const double* plane, const double* parameters,
                                                const double* position) const {
  if (!metric_active_) return declared_plane_deviation(plane, parameters, position);
  Expansion point[3], normal[3];
  if (!declared_plane_point(plane, parameters, point)) return -1.0;
  plane_normal(plane, normal);
  return plane_offset(plane, normal, position).is_zero()
             ? 0.0
             : affine_distance(metric_.data(), position, point);
}

bool TetMesh::source_carrier_metric(const double* const* corners, SourceStratum stratum,
                                    const double* parameters, double* position,
                                    double& deviation) const {
  if (!metric_active_) return source_carrier(corners, stratum, parameters, position, deviation);
  Expansion point[3];
  if (!source_point(corners, stratum, parameters, point)) return false;
  for (int axis = 0; axis < 3; ++axis)
    position[axis] = nearest_double(point[axis]);
  if (!geometry::point_in_domain(position)) return false;
  deviation = on_source_entity(corners, stratum, position)
                  ? 0.0
                  : affine_distance(metric_.data(), position, point);
  return true;
}

int32_t TetMesh::prepare_implicit_source(std::shared_ptr<TetImplicitSource> source) {
  clear_implicit_facet_refusal();
  if (!source || !points_.empty() || metric_active_ || implicit_source_ || pending_implicit_source_)
    return PHX_MC_INVALID_ARGUMENT;
  pending_implicit_source_ = std::move(source);
  return PHX_MC_OK;
}

int32_t TetMesh::bind_implicit_source(std::shared_ptr<TetImplicitSource> source) {
  clear_implicit_facet_refusal();
  if (!source || implicit_source_ || metric_active_ || periodic_identity_.bound ||
      !periodic_orbits_.empty() || !quotient_cells_.empty() || !periodic_entity_maps_.empty() ||
      source->groups.empty() || !std::isfinite(source->tolerance) || !(source->tolerance > 0.0) ||
      source->source_id.empty() || source->source_revision.empty() || source->binding_id.empty() ||
      !identity_bound_ || source->frame_id.empty() || source->frame_id != frame_id_ ||
      source->source_id != source_id_ || source->source_revision != source_revision_ ||
      source->binding_id != source_map_id_ || source->value.output_count() != 1 ||
      source->gradient.output_count() != 3 ||
      (source->orientation != 0 && source->orientation != 1 && source->orientation != -1)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
    return PHX_MC_INDEX_RANGE_ERROR;
  }
  std::sort(source->groups.begin(), source->groups.end());
  if (source->groups.front() < 0 ||
      std::adjacent_find(source->groups.begin(), source->groups.end()) != source->groups.end()) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  using FaceKey = std::array<std::uint64_t, 3>;
  std::map<FaceKey, std::pair<std::int32_t, int>> exterior;
  std::map<std::int32_t, std::int32_t> group_regions;
  std::map<std::int32_t, std::int8_t> group_orientations;
  std::set<std::int32_t> seen_groups;
  for (const auto& facet : facets_) {
    if (!std::binary_search(source->groups.begin(), source->groups.end(), facet.source)) continue;
    const auto [orientation, inserted] =
        group_orientations.emplace(facet.source, facet.orientation);
    if (!inserted && orientation->second != facet.orientation) return PHX_MC_INVALID_INPUT;
    FaceKey key = facet.vertices;
    std::sort(key.begin(), key.end());
    if (!exterior.emplace(key, std::pair{facet.source, 0}).second) return PHX_MC_INVALID_INPUT;
    seen_groups.insert(facet.source);
  }
  source->group_orientations.clear();
  if (seen_groups.size() != source->groups.size()) return PHX_MC_INVALID_INPUT;
  for (const auto group : source->groups)
    source->group_orientations.push_back(group_orientations.at(group));
  for (std::size_t slot = 0; slot < complex_.tets.size(); ++slot) {
    const auto cell_slot = static_cast<std::int32_t>(slot);
    if (!complex_.live(cell_slot) || is_ghost(tet(cell_slot))) continue;
    const auto& cell = tet(cell_slot);
    for (int opposite = 0; opposite < 4; ++opposite) {
      FaceKey key{};
      int index = 0;
      for (int corner = 0; corner < 4; ++corner) {
        if (corner != opposite) key[static_cast<std::size_t>(index++)] = vertex_id(cell.v[corner]);
      }
      std::sort(key.begin(), key.end());
      auto found = exterior.find(key);
      if (found == exterior.end()) continue;
      ++found->second.second;
      const auto region = complex_.region(cell_slot);
      const auto [it, inserted] = group_regions.emplace(found->second.first, region);
      if (!inserted && it->second != region) return PHX_MC_INVALID_INPUT;
    }
  }
  for (const auto& [key, group_count] : exterior) {
    if (group_count.second != 1) return PHX_MC_INVALID_INPUT;
  }
  remesh::ZeroSetBandAdmission probe(source->value, source->gradient, source->tolerance, 1);
  int orientation = source->orientation;
  for (const auto& facet : facets_) {
    if (!std::binary_search(source->groups.begin(), source->groups.end(), facet.source)) continue;
    std::array<remesh::Point, 3> vertices{};
    for (int i = 0; i < 3; ++i) {
      const auto slot = vertex_slot(facet.vertices[static_cast<std::size_t>(i)]);
      if (!live_vertex(slot)) return PHX_MC_INVALID_INPUT;
      std::copy_n(point(slot), 3, vertices[static_cast<std::size_t>(i)].begin());
    }
    const int sign = probe.transversal_sign(vertices[0], vertices[1], vertices[2]);
    if (sign == 0) return PHX_MC_UNRESOLVED;
    if (orientation == 0) orientation = sign;
    if (sign != orientation) return PHX_MC_INVALID_INPUT;
    remesh::ZeroSetBandAdmission admission(source->value, source->gradient, source->tolerance,
                                           orientation);
    const std::array<remesh::VertexEvidence, 3> evidence{admission.evaluate(vertices[0]),
                                                         admission.evaluate(vertices[1]),
                                                         admission.evaluate(vertices[2])};
    if (!admission.admits(vertices[0], vertices[1], vertices[2], evidence)) {
      return PHX_MC_UNRESOLVED;
    }
  }
  if (!implicit_facets_embedded(facets_, source->groups)) return PHX_MC_INVALID_INPUT;
  source->orientation = orientation;
  implicit_source_ = std::move(source);
  ++generation_;
  unmet_records_.clear();
  return PHX_MC_OK;
}

bool TetMesh::implicit_facets_embedded(std::span<const TetSnapshotFacet> facets,
                                       std::span<const std::int32_t> groups,
                                       const std::unordered_set<std::uint64_t>* changed_facets,
                                       const std::unordered_set<std::uint64_t>* changed_vertices,
                                       const RelocationOverlay* overlay) const {
  struct Entry {
    std::array<std::int32_t, 3> slots;
    std::array<double, 3> lower, upper;
    bool implicit, changed;
  };
  const auto carrier = [&](std::int32_t slot) -> const double* {
    const TetEditVertex* changed = overlay == nullptr ? nullptr : overlay->find(vertex_id(slot));
    return changed == nullptr ? point(slot) : changed->carrier.data();
  };
  std::vector<Entry> entries;
  entries.reserve(facets.size());
  for (const auto& facet : facets) {
    Entry entry{};
    entry.implicit = std::binary_search(groups.begin(), groups.end(), facet.source);
    entry.changed = (changed_facets == nullptr && changed_vertices == nullptr) ||
                    (changed_facets != nullptr && changed_facets->contains(facet.id)) ||
                    (changed_vertices != nullptr &&
                     std::any_of(facet.vertices.begin(), facet.vertices.end(),
                                 [&](std::uint64_t id) { return changed_vertices->contains(id); }));
    entry.lower.fill(std::numeric_limits<double>::infinity());
    entry.upper.fill(-std::numeric_limits<double>::infinity());
    for (int corner = 0; corner < 3; ++corner) {
      const auto slot = vertex_slot(facet.vertices[static_cast<std::size_t>(corner)]);
      if (!live_vertex(slot)) return false;
      entry.slots[static_cast<std::size_t>(corner)] = slot;
      for (int axis = 0; axis < 3; ++axis) {
        const double value = carrier(slot)[axis];
        entry.lower[static_cast<std::size_t>(axis)] =
            std::min(entry.lower[static_cast<std::size_t>(axis)], value);
        entry.upper[static_cast<std::size_t>(axis)] =
            std::max(entry.upper[static_cast<std::size_t>(axis)], value);
      }
    }
    entries.push_back(entry);
  }
  std::sort(entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) { return a.lower[0] < b.lower[0]; });
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const auto& first = entries[i];
    for (std::size_t j = i + 1; j < entries.size() && entries[j].lower[0] <= first.upper[0]; ++j) {
      const auto& second = entries[j];
      if ((!first.implicit && !second.implicit) || (!first.changed && !second.changed) ||
          first.upper[1] < second.lower[1] || second.upper[1] < first.lower[1] ||
          first.upper[2] < second.lower[2] || second.upper[2] < first.lower[2])
        continue;
      std::array<remesh::Point, 3> a{}, b{};
      remesh::Triangle a_ids{}, b_ids{};
      for (int corner = 0; corner < 3; ++corner) {
        const auto row = static_cast<std::size_t>(corner);
        a_ids[row] = first.slots[row];
        b_ids[row] = second.slots[row];
        std::copy_n(carrier(first.slots[row]), 3, a[row].begin());
        std::copy_n(carrier(second.slots[row]), 3, b[row].begin());
      }
      if (!remesh::legal_triangle_contact(a, a_ids, b, b_ids)) return false;
    }
  }
  return true;
}

bool TetMesh::source_carrier_valid(const TetEditVertex& vertex) const {
  for (double coordinate : vertex.carrier) {
    if (!std::isfinite(coordinate) || !coordinate_in_domain(coordinate)) return false;
  }
  if (vertex.has_edge_parameter) {
    if (!std::isfinite(vertex.edge_parameter) ||
        !(vertex.edge_parameter > 0.0 && vertex.edge_parameter < 1.0) ||
        vertex.edge_endpoints[0] == vertex.edge_endpoints[1])
      return false;
    const std::int32_t first = vertex_slot(vertex.edge_endpoints[0]);
    const std::int32_t second = vertex_slot(vertex.edge_endpoints[1]);
    if (!live_vertex(first) || !live_vertex(second)) return false;
    const Dyadic parameter(vertex.edge_parameter);
    const Dyadic one(1.0);
    for (int axis = 0; axis < 3; ++axis) {
      const Dyadic origin(point(first)[axis]);
      const Dyadic destination(point(second)[axis]);
      const Dyadic exact_coordinate = origin + (destination - origin) * parameter;
      const double rounded = exact::rounded_quotient(exact_coordinate, one);
      if (!same_bits(rounded, vertex.carrier[static_cast<std::size_t>(axis)])) return false;
    }
  }
  if (!vertex.ancestry.empty()) {
    // At most four products fit inline. With a nonzero weight >= 2^-500
    // and an already admitted live source coordinate, every exact product
    // is an integer multiple of 2^(min_exponent - 500 - 104). No product,
    // FMA residual, or cancellation can lose a subnormal component. The
    // input magnitudes sum to at most 4 * 2^max_exponent even before the
    // weight-sum check.
    static_assert(kCoordinateMinExponent - 500 - 104 >= -1022);
    static_assert(kCoordinateMaxExponent + 4 < 1024);
    std::array<const double*, 4> source_points;
    bool inline_exact = vertex.ancestry.size() <= source_points.size() &&
                        (floating_point_mode() & kFloatingPointModeFields) == kGradualNearestMode;
    for (std::size_t row = 0; row < vertex.ancestry.size(); ++row) {
      const TetVertexAncestry& ancestor = vertex.ancestry[row];
      if (!std::isfinite(ancestor.weight) || ancestor.weight < 0.0 || ancestor.weight > 1.0)
        return false;
      for (std::size_t prior = 0; prior < row; ++prior) {
        if (vertex.ancestry[prior].source_vertex_id == ancestor.source_vertex_id) return false;
      }
      const std::int32_t source_slot = vertex_slot(ancestor.source_vertex_id);
      if (!live_vertex(source_slot)) return false;
      if (inline_exact) {
        inline_exact = ancestor.weight == 0.0 || ancestor.weight >= 0x1p-500;
        source_points[row] = point(source_slot);
      }
    }
    if (inline_exact) {
      Expansion weight_sum;
      std::array<Expansion, 3> coordinates;
      for (std::size_t row = 0; row < vertex.ancestry.size(); ++row) {
        const double weight = vertex.ancestry[row].weight;
        if (weight == 0.0) continue;
        weight_sum = weight_sum + Expansion(weight);
        for (std::size_t axis = 0; axis < 3; ++axis) {
          coordinates[axis] =
              coordinates[axis] + Expansion::product(source_points[row][axis], weight);
        }
      }
      if (!(weight_sum - Expansion(1.0)).is_zero()) return false;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (!rounded_to(coordinates[axis], vertex.carrier[axis])) return false;
      }
    } else {
      Dyadic weight_sum;
      const Dyadic one(1.0);
      std::array<Dyadic, 3> coordinates;
      for (const TetVertexAncestry& ancestor : vertex.ancestry) {
        const Dyadic weight(ancestor.weight);
        weight_sum = weight_sum + weight;
        const double* source = point(vertex_slot(ancestor.source_vertex_id));
        for (std::size_t axis = 0; axis < 3; ++axis) {
          coordinates[axis] = coordinates[axis] + Dyadic(source[axis]) * weight;
        }
      }
      if (!(weight_sum - one).is_zero()) return false;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double rounded = exact::rounded_quotient(coordinates[axis], one);
        if (!same_bits(rounded, vertex.carrier[axis])) return false;
      }
    }
  }
  const SourceWitness& witness = vertex.witness;
  if (witness.stratum == SourceStratum::kNone) {
    return witness.entity == -1 && witness.deviation == 0.0;
  }
  if (!std::isfinite(witness.deviation) || witness.deviation < 0.0) return false;
  // The exact source point S of the witness is authoritative and the carrier
  // must be its correctly rounded realization. The recorded deviation must
  // bound |carrier - S|; it may exceed the entity tolerance (which governs an
  // authored approximation) only when it is exactly the realization rounding
  // bound, i.e. the carrier is round(S) and nothing else was approximated. A
  // plane witness names the declared plane of its face row; any binary64
  // parameters address a point of it.
  double carrier[3];
  double deviation = 0.0;
  double tolerance = 0.0;
  if (witness.stratum == SourceStratum::kPlane) {
    if (!plane_carrier(witness.entity, witness.parameters, carrier, deviation)) return false;
    tolerance = source_face_tolerances_[static_cast<std::size_t>(witness.entity)];
  } else {
    const double* corners[3] = {nullptr, nullptr, nullptr};
    if (!source_parameters_valid(witness.stratum, witness.parameters) ||
        !source_corners(witness.stratum, witness.entity, corners) ||
        !source_carrier_metric(corners, witness.stratum, witness.parameters, carrier, deviation)) {
      return false;
    }
    const std::size_t row = static_cast<std::size_t>(witness.entity);
    tolerance = witness.stratum == SourceStratum::kSegment ? source_segment_tolerances_[row]
                                                           : source_face_tolerances_[row];
  }
  if (witness.deviation < deviation ||
      (witness.deviation > tolerance && witness.deviation != deviation)) {
    return false;
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (!same_bits(carrier[axis], vertex.carrier[static_cast<std::size_t>(axis)])) return false;
  }
  return true;
}

bool TetMesh::source_corners(SourceStratum stratum, std::int32_t row,
                             const double** corners) const {
  if (row < 0) return false;
  const std::size_t entity = static_cast<std::size_t>(row);
  if (stratum == SourceStratum::kSegment) {
    if (entity >= source_segments_.size() / 2) return false;
    for (std::size_t k = 0; k < 2; ++k) {
      corners[k] =
          source_points_.data() + 3 * static_cast<std::size_t>(source_segments_[2 * entity + k]);
    }
    corners[2] = nullptr;
    return true;
  }
  if (stratum == SourceStratum::kFacet) {
    if (entity >= source_faces_.size() / 3) return false;
    for (std::size_t k = 0; k < 3; ++k) {
      corners[k] =
          source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * entity + k]);
    }
    return true;
  }
  return false;
}

bool TetMesh::witness_position(const SourceWitness& witness, const double* carrier,
                               Expansion* position) const {
  if (witness.stratum == SourceStratum::kNone) {
    for (int axis = 0; axis < 3; ++axis)
      position[axis] = Expansion(carrier[axis]);
    return true;
  }
  if (witness.stratum == SourceStratum::kPlane) {
    return plane_point(witness.entity, witness.parameters, position);
  }
  const double* corners[3] = {nullptr, nullptr, nullptr};
  return source_corners(witness.stratum, witness.entity, corners) &&
         source_point(corners, witness.stratum, witness.parameters, position);
}

bool TetMesh::exact_position(std::int32_t slot, Expansion* position) const {
  return live_vertex(slot) &&
         witness_position(witnesses_[static_cast<std::size_t>(slot)], point(slot), position);
}

const double* TetMesh::face_plane(std::int32_t row) const noexcept {
  if (row < 0 || static_cast<std::size_t>(row) >= source_face_plane_tolerances_.size()) {
    return nullptr;
  }
  const double* plane = source_face_planes_.data() + 9 * static_cast<std::size_t>(row);
  return std::isnan(plane[0]) ? nullptr : plane;
}

bool TetMesh::plane_point(std::int32_t row, const double* parameters, Expansion* point) const {
  const double* plane = face_plane(row);
  return plane != nullptr && declared_plane_point(plane, parameters, point);
}

bool TetMesh::plane_carrier(std::int32_t row, const double* parameters, double* carrier,
                            double& deviation) const {
  Expansion point[3];
  if (!plane_point(row, parameters, point)) return false;
  for (int axis = 0; axis < 3; ++axis)
    carrier[axis] = nearest_double(point[axis]);
  if (!geometry::point_in_domain(carrier)) return false;
  deviation = metric_active_ ? metric_declared_plane_deviation(face_plane(row), parameters, carrier)
                             : plane_deviation(face_plane(row), point, carrier);
  return true;
}

bool TetMesh::plane_admits(std::int32_t row, const double* carrier) const {
  const double* plane = face_plane(row);
  if (plane == nullptr) return false;
  const int axis = cartesian_plane_axis(plane);
  if (axis >= 0 && carrier[axis] == plane[axis]) return true;
  Expansion normal[3];
  plane_normal(plane, normal);
  const Expansion offset = plane_offset(plane, normal, carrier);
  const int side = offset.sign();
  if (side == 0) return true;
  // The closed rounding box of coordinate k spans half the gap to each
  // neighboring binary64 value. Doubled: the plane meets the box iff
  // 2 n.(c - o) - side * sum_k |n_k| gap_k does not keep the sign of n.(c - o),
  // gap_k the gap on the side that moves c toward the plane.
  Expansion reach = offset.scaled(2.0);
  constexpr double kInfinity = std::numeric_limits<double>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    const int direction = normal[axis].sign();
    if (direction == 0) continue;
    const double value = carrier[axis];
    const double gap = direction == side ? value - std::nextafter(value, -kInfinity)
                                         : std::nextafter(value, kInfinity) - value;
    const Expansion magnitude = direction < 0 ? -normal[axis] : normal[axis];
    reach = side > 0 ? reach - magnitude.scaled(gap) : reach + magnitude.scaled(gap);
  }
  if (reach.sign() * side <= 0) return true;
  const double tolerance = source_face_plane_tolerances_[static_cast<std::size_t>(row)];
  if (!(tolerance > 0.0)) return false;
  if (metric_active_) {
    Dyadic first[3], second[3], displacement[3], world_normal[3];
    affine_plane_vectors(plane, carrier, metric_, first, second, displacement);
    dyadic_cross(first, second, world_normal);
    const Dyadic height = dyadic_dot(world_normal, displacement);
    const Dyadic bound(tolerance);
    return (height * height - dyadic_dot(world_normal, world_normal) * bound * bound).sign() <= 0;
  }
  const Expansion squared_norm =
      normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
  return (offset * offset - squared_norm * Expansion::product(tolerance, tolerance)).sign() <= 0;
}

bool TetMesh::plane_record(std::int32_t row, const double* carrier, TetPlaneRecord& record) const {
  const double* plane = face_plane(row);
  if (plane == nullptr) return false;
  Dyadic first[3];
  Dyadic second[3];
  Dyadic offset[3];
  if (metric_active_) {
    affine_plane_vectors(plane, carrier, metric_, first, second, offset);
  } else {
    for (int axis = 0; axis < 3; ++axis) {
      first[axis] = Dyadic(plane[3 + axis]);
      second[axis] = Dyadic(plane[6 + axis]);
      offset[axis] = Dyadic(carrier[axis]) - Dyadic(plane[axis]);
    }
  }
  const auto dot = [](const Dyadic* a, const Dyadic* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  const Dyadic uu = dot(first, first);
  const Dyadic uv = dot(first, second);
  const Dyadic vv = dot(second, second);
  const Dyadic ur = dot(first, offset);
  const Dyadic vr = dot(second, offset);
  // Gram determinant |u|^2 |v|^2 - (u.v)^2 = |u x v|^2, positive for a
  // declared plane.
  const Dyadic gram = uu * vv - uv * uv;
  const Dyadic normal[3] = {first[1] * second[2] - first[2] * second[1],
                            first[2] * second[0] - first[0] * second[2],
                            first[0] * second[1] - first[1] * second[0]};
  const Dyadic height = dot(normal, offset);
  record.face_row = row;
  record.parameters[0] = exact::rounded_quotient(ur * vv - vr * uv, gram);
  record.parameters[1] = exact::rounded_quotient(vr * uu - ur * uv, gram);
  record.deviation = 0.0;
  if (metric_active_) {
    record.deviation = upward_sqrt_quotient(height * height, gram);
    return true;
  }
  if (height.sign() != 0) {
    // |n.(c - o)| / |n| rounded up through an upward quotient and square root.
    const double squared = exact::directed_quotient_bounds(height * height, gram).upper;
    double distance = std::sqrt(squared);
    while ((Dyadic(distance) * Dyadic(distance) - Dyadic(squared)).sign() < 0) {
      distance = std::nextafter(distance, std::numeric_limits<double>::infinity());
    }
    record.deviation = distance;
  }
  return true;
}

void TetMesh::plane_records(std::vector<std::uint64_t>& vertex_ids,
                            std::vector<TetPlaneRecord>& records) const {
  vertex_ids.clear();
  records.clear();
  std::set<std::pair<std::uint64_t, std::int32_t>> incidences;
  for (const TetSnapshotFacet& facet : facets_) {
    const auto group = declared_groups_.find(facet.source);
    if (group == declared_groups_.end()) continue;
    for (std::uint64_t vertex : facet.vertices)
      incidences.emplace(vertex, group->second.rows.front());
  }
  for (const auto& [vertex, row] : incidences) {
    const std::int32_t slot = vertex_slot(vertex);
    TetPlaneRecord record;
    if (!live_vertex(slot) || !plane_record(row, point(slot), record)) continue;
    vertex_ids.push_back(vertex);
    records.push_back(record);
  }
}

int32_t TetMesh::install_declared_planes(std::span<const double> planes,
                                         std::span<const double> tolerances) {
  plane_refusal_.reset();
  declared_groups_.clear();
  const std::size_t face_count = source_faces_.size() / 3;
  if ((!planes.empty() && planes.size() != 9 * face_count) ||
      (!tolerances.empty() && tolerances.size() != face_count)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  source_face_planes_.assign(9 * face_count, std::numeric_limits<double>::quiet_NaN());
  source_face_plane_tolerances_.assign(face_count, 0.0);
  std::copy(planes.begin(), planes.end(), source_face_planes_.begin());
  std::copy(tolerances.begin(), tolerances.end(), source_face_plane_tolerances_.begin());
  // No declaration: every row is undeclared with a zero tolerance, which
  // every group agrees on.
  if (planes.empty() && tolerances.empty()) return PHX_MC_OK;
  std::unordered_map<std::int32_t, std::int32_t> first_rows;
  for (std::size_t row = 0; row < face_count; ++row) {
    const double* plane = source_face_planes_.data() + 9 * row;
    const double tolerance = source_face_plane_tolerances_[row];
    const auto undeclared =
        std::count_if(plane, plane + 9, [](double value) { return std::isnan(value); });
    if (!std::isfinite(tolerance) || tolerance < 0.0 || (undeclared != 0 && undeclared != 9) ||
        (undeclared == 0 &&
         !std::all_of(plane, plane + 9, [](double value) { return std::isfinite(value); }))) {
      return PHX_MC_INVALID_INPUT;
    }
    if (undeclared == 0) {
      Expansion normal[3];
      plane_normal(plane, normal);
      if (normal[0].is_zero() && normal[1].is_zero() && normal[2].is_zero()) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    const auto [first, inserted] =
        first_rows.emplace(source_face_groups_[row], static_cast<std::int32_t>(row));
    if (inserted) continue;
    // Every row of a group declares the same plane, or none does.
    const double* group_plane =
        source_face_planes_.data() + 9 * static_cast<std::size_t>(first->second);
    for (int value = 0; value < 9; ++value) {
      if (std::isnan(plane[value]) != std::isnan(group_plane[value]) ||
          (!std::isnan(plane[value]) && !same_bits(plane[value], group_plane[value]))) {
        return PHX_MC_INVALID_INPUT;
      }
    }
    if (!same_bits(tolerance,
                   source_face_plane_tolerances_[static_cast<std::size_t>(first->second)])) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  using Edge = std::array<std::int32_t, 2>;
  std::map<std::int32_t, std::map<Edge, std::vector<Edge>>> group_edges;
  for (std::size_t row = 0; row < face_count; ++row) {
    const std::int32_t plane_row = static_cast<std::int32_t>(row);
    const double* plane = face_plane(plane_row);
    if (plane == nullptr) continue;
    DeclaredGroup& group = declared_groups_[source_face_groups_[row]];
    Expansion normal[3];
    Dyadic physical_normal[3];
    if (metric_active_)
      affine_projection_normal(plane, metric_, physical_normal);
    else
      plane_normal(plane, normal);
    Expansion corners[3][3];
    for (int corner = 0; corner < 3; ++corner) {
      const double* source =
          source_points_.data() +
          3 * static_cast<std::size_t>(source_faces_[3 * row + static_cast<std::size_t>(corner)]);
      for (int axis = 0; axis < 3; ++axis)
        corners[corner][axis] = Expansion(source[axis]);
    }
    const int orientation =
        metric_active_ ? projected_orientation(physical_normal, corners[0], corners[1], corners[2])
                       : projected_orientation(normal, corners[0], corners[1], corners[2]);
    if (orientation == 0 || (group.orientation != 0 && orientation != group.orientation)) {
      return PHX_MC_INVALID_INPUT;
    }
    group.orientation = static_cast<std::int8_t>(orientation);
    group.rows.push_back(plane_row);
    auto& edges = group_edges[source_face_groups_[row]];
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const std::int32_t a = source_faces_[3 * row + corner];
      const std::int32_t b = source_faces_[3 * row + (corner + 1) % 3];
      edges[Edge{std::min(a, b), std::max(a, b)}].push_back(Edge{a, b});
    }
  }
  // The rows of a declared group triangulate their union as an oriented
  // manifold: an edge is used once (on the union's boundary) or twice in
  // opposite directions.
  for (const auto& [group, edges] : group_edges) {
    DeclaredGroup& declared = declared_groups_.at(group);
    for (const auto& [key, uses] : edges) {
      if (uses.size() == 1) {
        declared.boundary_edges.push_back(key);
      } else if (uses.size() != 2 || uses[0][0] != uses[1][1] || uses[0][1] != uses[1][0]) {
        return PHX_MC_INVALID_INPUT;
      }
    }
  }
  return PHX_MC_OK;
}

TetMesh::PreparedFacetGroup::PreparedFacetGroup(const TetMesh& mesh,
                                                const DeclaredGroup& declared) {
  mesh.prepare_declared_group(declared, *this);
}

void TetMesh::prepare_declared_group(const DeclaredGroup& declared,
                                     PreparedFacetGroup& group) const {
  if (declared.rows.empty()) return;
  const double* plane = face_plane(declared.rows.front());
  if (plane == nullptr) return;
  const int cartesian = metric_active_ ? -1 : cartesian_plane_axis(plane);
  Dyadic normal[3];
  if (metric_active_) {
    affine_projection_normal(plane, metric_, normal);
  } else if (cartesian < 0) {
    Expansion expansion[3];
    plane_normal(plane, expansion);
    for (int axis = 0; axis < 3; ++axis)
      normal[axis] = exact::to_dyadic(expansion[axis]);
  }
  int projection_axis = cartesian;
  if (projection_axis < 0) {
    projection_axis = 0;
    while (projection_axis < 3 && normal[projection_axis].sign() == 0)
      ++projection_axis;
  }
  if (projection_axis == 3) return;

  // Every declared row has a nonzero projected orientation, established by
  // install_declared_planes. Bound its three exact projected vertices once.
  group.primitives.reserve(declared.rows.size());
  group.indices.reserve(declared.rows.size());
  for (std::int32_t row : declared.rows) {
    const auto* face = source_faces_.data() + 3 * static_cast<std::size_t>(row);
    group.primitives.push_back({face[0], face[1], face[2], row});
    group.indices.push_back(static_cast<std::int32_t>(group.indices.size()));
  }
  std::unordered_map<std::int32_t, FacetCoverageBounds> vertices;
  vertices.reserve(declared.rows.size());
  group.bounds.reserve(declared.rows.size());
  const Dyadic unit(1.0);
  for (const auto& face : group.primitives) {
    FacetCoverageBounds box{};
    for (int corner = 0; corner < 3; ++corner) {
      const std::int32_t vertex = face[corner];
      auto [found, inserted] = vertices.try_emplace(vertex);
      if (inserted) {
        const double* point = source_points_.data() + 3 * static_cast<std::size_t>(vertex);
        if (cartesian >= 0) {
          found->second = cartesian_bounds(point, cartesian);
        } else {
          const Dyadic exact_point[3]{Dyadic(point[0]), Dyadic(point[1]), Dyadic(point[2])};
          found->second = projected_bounds(normal, exact_point, projection_axis, unit);
        }
      }
      if (corner == 0) {
        box = found->second;
      } else {
        for (int coordinate = 0; coordinate < 2; ++coordinate) {
          box.lower[coordinate] = std::min(box.lower[coordinate], found->second.lower[coordinate]);
          box.upper[coordinate] = std::max(box.upper[coordinate], found->second.upper[coordinate]);
        }
      }
    }
    group.bounds.push_back(box);
  }
  if (!group.coverage_index.build(group.primitives, group.indices, group.bounds)) return;
  group.declared_projection_axis = projection_axis;
  group.boundary_primitives.reserve(declared.boundary_edges.size());
  group.boundary_indices.reserve(declared.boundary_edges.size());
  group.boundary_bounds.reserve(declared.boundary_edges.size());
  for (const auto& edge : declared.boundary_edges) {
    const auto first = vertices.find(edge[0]);
    const auto second = vertices.find(edge[1]);
    if (first == vertices.end() || second == vertices.end()) return;
    FacetCoverageBounds box = first->second;
    for (int coordinate = 0; coordinate < 2; ++coordinate) {
      box.lower[coordinate] = std::min(box.lower[coordinate], second->second.lower[coordinate]);
      box.upper[coordinate] = std::max(box.upper[coordinate], second->second.upper[coordinate]);
    }
    group.boundary_primitives.push_back({edge[0], edge[1], edge[0], 0});
    group.boundary_indices.push_back(static_cast<std::int32_t>(group.boundary_indices.size()));
    group.boundary_bounds.push_back(box);
  }
  group.boundary_index.build(group.boundary_primitives, group.boundary_indices,
                             group.boundary_bounds);
}

bool TetMesh::declared_face_valid(const DeclaredGroup& group, const double* const* carriers,
                                  const SourceWitness* const* witness_records,
                                  std::int8_t orientation,
                                  const PreparedFacetGroup* prepared) const {
  // Every corner has an admitted record on the plane; the exact positions,
  // projected onto the plane, form a triangle of the facet's orientation that
  // the union of the group's rows covers: no edge of the union's boundary
  // meets its open interior, and its centroid lies in a row.
  const std::int32_t plane_row = group.rows.front();
  const double* plane = face_plane(plane_row);
  if (plane == nullptr) return false;
  const int cartesian = metric_active_ ? -1 : cartesian_plane_axis(plane);
  // A validated segment endpoint is exactly its binary64 carrier, just as
  // an unwitnessed point is. Retain the rational projection for all others.
  bool binary = cartesian >= 0;
  for (int corner = 0; binary && corner < 3; ++corner) {
    const SourceWitness& witness = *witness_records[corner];
    binary = witness.stratum == SourceStratum::kNone ||
             (witness.stratum == SourceStratum::kSegment &&
              (witness.parameters[0] == 0.0 || witness.parameters[0] == 1.0));
  }
  Expansion corners[3][3];
  for (int corner = 0; corner < 3; ++corner) {
    if (!plane_admits(plane_row, carriers[corner]) ||
        (!binary &&
         !witness_position(*witness_records[corner], carriers[corner], corners[corner]))) {
      return false;
    }
  }
  Expansion normal[3];
  Dyadic physical_normal[3];
  if (metric_active_)
    affine_projection_normal(plane, metric_, physical_normal);
  else
    plane_normal(plane, normal);
  ProjectedPoint projected[3];
  int side;
  if (binary) {
    for (int corner = 0; corner < 3; ++corner) {
      projected[corner] = cartesian_projection(carriers[corner], cartesian);
    }
    const int orientation2d = cartesian_orientation(projected[0], projected[1], projected[2]);
    side = normal[cartesian].sign() * orientation2d;
    if (orientation2d < 0) std::swap(projected[1], projected[2]);
  } else {
    side = metric_active_
               ? projected_orientation(physical_normal, corners[0], corners[1], corners[2])
               : projected_orientation(normal, corners[0], corners[1], corners[2]);
  }
  if (side == 0 || side != orientation * group.orientation) return false;
  const Expansion* triangle[3] = {corners[0], side > 0 ? corners[1] : corners[2],
                                  side > 0 ? corners[2] : corners[1]};
  const bool indexed = prepared != nullptr && prepared->declared_projection_axis >= 0 &&
                       prepared->coverage_index.valid();
  Dyadic exact_normal[3];
  if (indexed) {
    if (cartesian >= 0) {
      exact_normal[cartesian] = Dyadic(1.0);
    } else {
      for (int axis = 0; axis < 3; ++axis) {
        exact_normal[axis] =
            metric_active_ ? physical_normal[axis] : exact::to_dyadic(normal[axis]);
      }
    }
  }
  Expansion ends[2][3];
  const auto crosses_boundary = [&](const std::array<std::int32_t, 2>& edge) {
    if (binary) {
      const auto p = cartesian_projection(
          source_points_.data() + 3 * static_cast<std::size_t>(edge[0]), cartesian);
      const auto q = cartesian_projection(
          source_points_.data() + 3 * static_cast<std::size_t>(edge[1]), cartesian);
      return meets_open_triangle(p, q, projected, cartesian_orientation);
    }
    for (int end = 0; end < 2; ++end) {
      const double* source =
          source_points_.data() + 3 * static_cast<std::size_t>(edge[static_cast<std::size_t>(end)]);
      for (int axis = 0; axis < 3; ++axis)
        ends[end][axis] = Expansion(source[axis]);
    }
    return metric_active_ ? segment_meets_open_triangle(physical_normal, ends[0], ends[1], triangle)
                          : segment_meets_open_triangle(normal, ends[0], ends[1], triangle);
  };
  // A projected segment cannot meet the open triangle if their outward
  // closed boxes are disjoint. The hierarchy returns surviving edges in
  // original boundary order; their exact intersection test is unchanged.
  if (indexed && prepared->boundary_index.valid()) {
    FacetCoverageBounds triangle_bounds{};
    const Dyadic unit(1.0);
    for (int corner = 0; corner < 3; ++corner) {
      FacetCoverageBounds point_bounds;
      if (binary) {
        point_bounds = cartesian_bounds(carriers[corner], cartesian);
      } else {
        Dyadic exact_point[3];
        for (int axis = 0; axis < 3; ++axis) {
          exact_point[axis] = exact::to_dyadic(corners[corner][axis]);
        }
        point_bounds =
            projected_bounds(exact_normal, exact_point, prepared->declared_projection_axis, unit);
      }
      if (corner == 0) {
        triangle_bounds = point_bounds;
      } else {
        for (int coordinate = 0; coordinate < 2; ++coordinate) {
          triangle_bounds.lower[coordinate] =
              std::min(triangle_bounds.lower[coordinate], point_bounds.lower[coordinate]);
          triangle_bounds.upper[coordinate] =
              std::max(triangle_bounds.upper[coordinate], point_bounds.upper[coordinate]);
        }
      }
    }
    prepared->boundary_index.candidates(triangle_bounds.lower, triangle_bounds.upper,
                                        prepared->coverage_scratch);
    for (std::size_t candidate : prepared->coverage_scratch) {
      if (crosses_boundary(group.boundary_edges[candidate])) return false;
    }
  } else {
    for (const auto& edge : group.boundary_edges) {
      if (crosses_boundary(edge)) return false;
    }
  }
  // Three times the centroid, against each row's edges (p, q):
  // n.((q - p) x (3 centroid - 3 p)) has the sign of the centroid's side.
  Expansion sum[3];
  bool sum_ready = !binary;
  if (!binary) {
    for (int axis = 0; axis < 3; ++axis) {
      sum[axis] = corners[0][axis] + corners[1][axis] + corners[2][axis];
    }
  }
  const auto ensure_binary_sum = [&]() {
    if (sum_ready) return;
    for (int axis = 0; axis < 3; ++axis) {
      sum[axis] = Expansion(carriers[0][axis]) + Expansion(carriers[1][axis]) +
                  Expansion(carriers[2][axis]);
    }
    sum_ready = true;
  };
  const double bin_sum_x =
      binary ? (carriers[0][(cartesian + 1) % 3] + carriers[1][(cartesian + 1) % 3]) +
                   carriers[2][(cartesian + 1) % 3]
             : 0.0;
  const double bin_sum_y =
      binary ? (carriers[0][(cartesian + 2) % 3] + carriers[1][(cartesian + 2) % 3]) +
                   carriers[2][(cartesian + 2) % 3]
             : 0.0;
  const double bin_err_x = binary ? (std::abs(carriers[0][(cartesian + 1) % 3]) +
                                     std::abs(carriers[1][(cartesian + 1) % 3]) +
                                     std::abs(carriers[2][(cartesian + 1) % 3])) *
                                        0x1p-50
                                  : 0.0;
  const double bin_err_y = binary ? (std::abs(carriers[0][(cartesian + 2) % 3]) +
                                     std::abs(carriers[1][(cartesian + 2) % 3]) +
                                     std::abs(carriers[2][(cartesian + 2) % 3])) *
                                        0x1p-50
                                  : 0.0;
  const auto contains_centroid = [&](std::int32_t row) {
    const double* points[3];
    for (int corner = 0; corner < 3; ++corner) {
      points[corner] =
          source_points_.data() +
          3 * static_cast<std::size_t>(source_faces_[3 * static_cast<std::size_t>(row) +
                                                     static_cast<std::size_t>(corner)]);
    }
    if (binary) {
      const ProjectedPoint p[3]{cartesian_projection(points[0], cartesian),
                                cartesian_projection(points[1], cartesian),
                                cartesian_projection(points[2], cartesian)};
      // A matching primitive contains the exact centroid regardless of its
      // cyclic corner order (the source projection is nondegenerate).
      const auto matches = [&](const ProjectedPoint& q) {
        return q == projected[0] || q == projected[1] || q == projected[2];
      };
      if (matches(p[0]) && matches(p[1]) && matches(p[2])) return true;
      const int x = (cartesian + 1) % 3, y = (cartesian + 2) % 3;
      const int sense = cartesian_orientation(p[0], p[1], p[2]);
      for (int edge = 0; edge < 3; ++edge) {
        const auto& u = p[edge];
        const auto& v = p[(edge + 1) % 3];
        const double dx_f = v[0] - u[0];
        const double dy_f = v[1] - u[1];
        const double cx_f = bin_sum_x - 3.0 * u[0];
        const double cy_f = bin_sum_y - 3.0 * u[1];
        const double det_f = dx_f * cy_f - dy_f * cx_f;
        const double e_dx = (std::abs(v[0]) + std::abs(u[0])) * 0x1p-52;
        const double e_dy = (std::abs(v[1]) + std::abs(u[1])) * 0x1p-52;
        const double e_cx = bin_err_x + (4.0 * std::abs(u[0]) + std::abs(cx_f)) * 0x1p-52;
        const double e_cy = bin_err_y + (4.0 * std::abs(u[1]) + std::abs(cy_f)) * 0x1p-52;
        const double bound = 4.0 * (std::abs(dx_f) * e_cy + std::abs(cy_f) * e_dx +
                                    std::abs(dy_f) * e_cx + std::abs(cx_f) * e_dy +
                                    (std::abs(dx_f * cy_f) + std::abs(dy_f * cx_f)) * 0x1p-51);
        int sign = 0;
        if (std::isfinite(bound) && std::abs(det_f) > bound) {
          sign = det_f > 0.0 ? 1 : -1;
        } else {
          ensure_binary_sum();
          const Expansion dx = Expansion::difference(v[0], u[0]);
          const Expansion dy = Expansion::difference(v[1], u[1]);
          const Expansion cx = sum[x] - Expansion(u[0]).scaled(3.0);
          const Expansion cy = sum[y] - Expansion(u[1]).scaled(3.0);
          sign = (dx * cy - dy * cx).sign();
        }
        if (sign * sense < 0) return false;
      }
      return true;
    }
    if (group.orientation < 0) std::swap(points[1], points[2]);
    bool inside = true;
    for (int corner = 0; corner < 3 && inside; ++corner) {
      const double* p = points[corner];
      const double* q = points[(corner + 1) % 3];
      Expansion along[3];
      Expansion toward[3];
      for (int axis = 0; axis < 3; ++axis) {
        along[axis] = Expansion::difference(q[axis], p[axis]);
        toward[axis] = sum[axis] - Expansion(p[axis]).scaled(3.0);
      }
      inside = (metric_active_ ? triple_sign(physical_normal, along, toward)
                               : triple_sign(normal, along, toward)) >= 0;
    }
    return inside;
  };
  if (indexed) {
    FacetCoverageBounds centroid{};
    if (binary) {
      const double cx = bin_sum_x / 3.0;
      const double cy = bin_sum_y / 3.0;
      const double px =
          bin_err_x * 4.0 + std::abs(cx) * 0x1p-49 + std::numeric_limits<double>::min();
      const double py =
          bin_err_y * 4.0 + std::abs(cy) * 0x1p-49 + std::numeric_limits<double>::min();
      centroid.lower[0] = cx - px;
      centroid.upper[0] = cx + px;
      centroid.lower[1] = cy - py;
      centroid.upper[1] = cy + py;
      centroid.nondegenerate = true;
    } else {
      Dyadic exact_sum[3];
      for (int axis = 0; axis < 3; ++axis) {
        exact_sum[axis] = exact::to_dyadic(sum[axis]);
      }
      centroid = projected_bounds(exact_normal, exact_sum, prepared->declared_projection_axis,
                                  Dyadic(3.0));
    }
    prepared->coverage_index.candidates(centroid.lower, centroid.upper, prepared->coverage_scratch);
    for (std::size_t candidate : prepared->coverage_scratch) {
      if (contains_centroid(group.rows[candidate])) return true;
    }
    return false;
  }
  for (std::int32_t row : group.rows) {
    if (contains_centroid(row)) return true;
  }
  return false;
}

bool TetMesh::declared_split_children(std::int32_t source, const std::int32_t* parent_face,
                                      const std::array<std::int32_t, 3>& first_child,
                                      const std::array<std::int32_t, 3>& second_child) const {
  const std::int32_t start = first_child[0];
  const std::int32_t middle = first_child[1];
  const std::int32_t third = first_child[2];
  const std::int32_t end = second_child[1];
  if (second_child[0] != middle || second_child[2] != third) return false;
  std::array<std::int32_t, 3> parent{parent_face[0], parent_face[1], parent_face[2]};
  std::array<std::int32_t, 3> expected{start, end, third};
  std::sort(parent.begin(), parent.end());
  std::sort(expected.begin(), expected.end());
  if (parent != expected) return false;
  const auto group = declared_groups_.find(source);
  if (group == declared_groups_.end()) return false;
  const double* plane = face_plane(group->second.rows.front());
  if (plane == nullptr) return false;
  Expansion s[3], e[3], m[3], t[3];
  if (!exact_position(start, s) || !exact_position(end, e) || !exact_position(middle, m) ||
      !exact_position(third, t)) {
    return false;
  }
  Expansion normal[3];
  plane_normal(plane, normal);
  const Expansion height = normal[0] * (m[0] - Expansion(plane[0])) +
                           normal[1] * (m[1] - Expansion(plane[1])) +
                           normal[2] * (m[2] - Expansion(plane[2]));
  if (!height.is_zero()) return false;
  // Orientations as declared_face_valid projects them.
  Dyadic physical_normal[3];
  if (metric_active_) affine_projection_normal(plane, metric_, physical_normal);
  const auto orientation = [&](const Expansion* p, const Expansion* q, const Expansion* r) {
    return metric_active_ ? projected_orientation(physical_normal, p, q, r)
                          : projected_orientation(normal, p, q, r);
  };
  const int side = orientation(s, e, t);
  return side != 0 && orientation(s, m, t) == side && orientation(m, e, t) == side;
}

bool TetMesh::source_face_valid(const TetEditFacet& facet, const RelocationOverlay* overlay,
                                const PreparedFacetGroup* group) const {
  if (implicit_source_) implicit_source_->last_inconclusive = false;
  if (facet.source < 0 || (facet.orientation != 1 && facet.orientation != -1)) return false;
  std::array<std::int32_t, 3> slots{};
  for (int k = 0; k < 3; ++k) {
    slots[k] = vertex_slot(facet.vertices[k]);
    if (!live_vertex(slots[k])) return false;
    for (int j = 0; j < k; ++j)
      if (slots[k] == slots[j]) return false;
  }
  const auto overlay_vertex = [&](std::int32_t slot) {
    return overlay == nullptr ? nullptr : overlay->find(vertex_id(slot));
  };
  const auto carrier_at = [&](std::int32_t slot) -> const double* {
    const TetEditVertex* changed = overlay_vertex(slot);
    return changed == nullptr ? point(slot) : changed->carrier.data();
  };
  const auto witness_at = [&](std::int32_t slot) -> const SourceWitness& {
    const TetEditVertex* changed = overlay_vertex(slot);
    return changed == nullptr ? witnesses_[static_cast<std::size_t>(slot)] : changed->witness;
  };
  if (implicit_source_ && std::binary_search(implicit_source_->groups.begin(),
                                             implicit_source_->groups.end(), facet.source)) {
    const auto group = std::lower_bound(implicit_source_->groups.begin(),
                                        implicit_source_->groups.end(), facet.source);
    const auto group_row = static_cast<std::size_t>(group - implicit_source_->groups.begin());
    if (facet.orientation != implicit_source_->group_orientations[group_row]) return false;
    std::array<remesh::Point, 3> vertices{};
    for (int corner = 0; corner < 3; ++corner) {
      const auto slot = slots[static_cast<std::size_t>(corner)];
      const double* carrier = carrier_at(slot);
      if (!source_carrier_valid(
              source_witness_record(vertex_id(slot), carrier, witness_at(slot)))) {
        return false;
      }
      std::copy_n(carrier, 3, vertices[static_cast<std::size_t>(corner)].begin());
    }
    remesh::ZeroSetBandAdmission admission(
        implicit_source_->value, implicit_source_->gradient, implicit_source_->tolerance,
        implicit_source_->orientation, &implicit_source_->admissions);
    const std::array<remesh::VertexEvidence, 3> evidence{admission.evaluate(vertices[0]),
                                                         admission.evaluate(vertices[1]),
                                                         admission.evaluate(vertices[2])};
    const bool valid = admission.admits(vertices[0], vertices[1], vertices[2], evidence);
    implicit_source_->transversality_refusals += admission.refusals().transversality;
    implicit_source_->distance_refusals += admission.refusals().distance;
    if (!valid) {
      const int sign = admission.transversal_sign(vertices[0], vertices[1], vertices[2]);
      implicit_source_->last_inconclusive = sign == 0 || sign == implicit_source_->orientation;
      TetImplicitFacetRefusal refusal;
      refusal.generation = generation_;
      refusal.facet_id = facet.id;
      refusal.facet_source = facet.source;
      refusal.orientation = facet.orientation;
      refusal.vertex_ids = facet.vertices;
      refusal.points = vertices;
      refusal.transversality_refusals = admission.refusals().transversality;
      refusal.distance_refusals = admission.refusals().distance;
      refusal.status = source_face_refusal_status();
      refusal.distance_barycentric = admission.distance_barycentric();
      implicit_facet_refusal_ = refusal;
    }
    return valid;
  }
  if (const auto declared = declared_groups_.find(facet.source);
      declared != declared_groups_.end()) {
    const double* carriers[3];
    const SourceWitness* witness_records[3];
    for (int corner = 0; corner < 3; ++corner) {
      carriers[corner] = carrier_at(slots[corner]);
      witness_records[corner] = &witness_at(slots[corner]);
      if (!source_carrier_valid(source_witness_record(vertex_id(slots[corner]), carriers[corner],
                                                      *witness_records[corner]))) {
        return false;
      }
    }
    return declared_face_valid(declared->second, carriers, witness_records, facet.orientation,
                               group);
  }

  PreparedFacetGroup local;
  const bool prepared = group != nullptr;
  if (!prepared) {
    local.primitives.reserve(source_faces_.size() / 3);
    local.indices.reserve(source_faces_.size() / 3);
    for (std::size_t row = 0; row < source_faces_.size() / 3; ++row) {
      if (source_face_groups_[row] != facet.source) continue;
      local.primitives.push_back({source_faces_[3 * row], source_faces_[3 * row + 1],
                                  source_faces_[3 * row + 2], static_cast<std::int32_t>(row)});
      local.indices.push_back(static_cast<std::int32_t>(local.indices.size()));
    }
    group = &local;
  }
  const auto& primitives = group->primitives;
  const auto& rows = group->indices;
  if (rows.empty()) return false;

  double subject[9];
  bool exact_carriers = true;
  for (int vertex = 0; vertex < 3; ++vertex) {
    const std::int32_t slot = slots[vertex];
    const double* carrier = carrier_at(slot);
    std::copy_n(carrier, 3, subject + 3 * vertex);
    const SourceWitness& witness = witness_at(slot);
    if (!source_carrier_valid(source_witness_record(vertex_id(slot), carrier, witness)))
      return false;
    exact_carriers = exact_carriers && witness.deviation == 0.0;
  }
  // A subject whose corners are those of the group's only primitive is
  // exactly that primitive, so it covers the subject alone.
  const auto is_sole_primitive = [&]() {
    if (primitives.size() != 1) return false;
    for (int vertex = 0; vertex < 3; ++vertex) {
      bool matched = false;
      for (int corner = 0; corner < 3 && !matched; ++corner) {
        const double* point =
            source_points_.data() + 3 * static_cast<std::size_t>(primitives.front()[corner]);
        matched = same_bits(point[0], subject[3 * vertex]) &&
                  same_bits(point[1], subject[3 * vertex + 1]) &&
                  same_bits(point[2], subject[3 * vertex + 2]);
      }
      if (!matched) return false;
    }
    return true;
  };
  std::vector<std::int32_t> contributors;
  bool covered = false;
  if (exact_carriers && is_sole_primitive()) {
    covered = true;
    contributors.push_back(0);
  } else {
    covered = exact_carriers &&
              (group->coverage_index.valid()
                   ? exact_facet_coverage_prepared(subject, source_points_.data(), primitives,
                                                   group->coverage_index, group->coverage_scratch,
                                                   contributors)
                   : exact_facet_coverage(subject, source_points_.data(), primitives, rows,
                                          contributors, group->bounds));
  }
  if (covered && !contributors.empty()) {
    // Coverage returns local primitive rows; slot four maps each to the source bank.
    // Unrelated triangles in one authored group can have different normals.
    for (std::int32_t contributor : contributors) {
      if (contributor < 0 || static_cast<std::size_t>(contributor) >= primitives.size()) {
        return false;
      }
      const std::int32_t source_row = primitives[static_cast<std::size_t>(contributor)][3];
      if (source_row < 0 || static_cast<std::size_t>(source_row) >= source_faces_.size() / 3) {
        return false;
      }
      const std::size_t row = static_cast<std::size_t>(source_row);
      const double* primitive[3] = {
          source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row]),
          source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row + 1]),
          source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row + 2])};
      bool oriented = false;
      for (int axis = 0; axis < 3; ++axis) {
        const int first = (axis + 1) % 3;
        const int second = (axis + 2) % 3;
        const double source_a[2] = {primitive[0][first], primitive[0][second]};
        const double source_b[2] = {primitive[1][first], primitive[1][second]};
        const double source_c[2] = {primitive[2][first], primitive[2][second]};
        const int source_orientation = orient2d(source_a, source_b, source_c);
        if (source_orientation == 0) continue;
        const double carrier_a[2] = {subject[first], subject[second]};
        const double carrier_b[2] = {subject[3 + first], subject[3 + second]};
        const double carrier_c[2] = {subject[6 + first], subject[6 + second]};
        const int carrier_orientation = orient2d(carrier_a, carrier_b, carrier_c);
        if (carrier_orientation == 0 ||
            carrier_orientation != source_orientation * facet.orientation) {
          return false;
        }
        oriented = true;
        break;
      }
      if (!oriented) return false;
    }
    return true;
  }

  // Exact source positions, not rounded carriers, authorize an off-plane
  // binary64 realization. A common convex primitive contains the complete
  // source triangle; multi-primitive coverage was proved above. A carrier that
  // is only the realization rounding of its exact source point approximates
  // nothing, so only an authored deviation is held to the row tolerance.
  Expansion exact_points[3][3];
  double point_deviations[3]{};
  for (int vertex = 0; vertex < 3; ++vertex) {
    const std::int32_t slot = slots[vertex];
    const SourceWitness& witness = witness_at(slot);
    const double* carrier = carrier_at(slot);
    if (witness.stratum != SourceStratum::kNone &&
        !source_carrier_valid(source_witness_record(vertex_id(slot), carrier, witness))) {
      return false;
    }
    if (!witness_position(witness, carrier, exact_points[vertex])) return false;
    if (witness.deviation != 0.0 &&
        witness.deviation != (metric_active_
                                  ? affine_distance(metric_.data(), carrier, exact_points[vertex])
                                  : outward_distance(carrier, exact_points[vertex]))) {
      point_deviations[vertex] = witness.deviation;
    }
  }

  for (const auto& face : primitives) {
    const auto row = static_cast<std::size_t>(face[3]);
    if (point_deviations[0] > source_face_tolerances_[row] ||
        point_deviations[1] > source_face_tolerances_[row] ||
        point_deviations[2] > source_face_tolerances_[row])
      continue;
    const double* primitive[3] = {
        source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row]),
        source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row + 1]),
        source_points_.data() + 3 * static_cast<std::size_t>(source_faces_[3 * row + 2])};
    // Projected containment is valid only after exact 3D plane incidence.
    std::array<Expansion, 3> first_edge{};
    std::array<Expansion, 3> second_edge{};
    std::array<Expansion, 3> normal{};
    for (int axis = 0; axis < 3; ++axis) {
      first_edge[static_cast<std::size_t>(axis)] =
          Expansion::difference(primitive[1][axis], primitive[0][axis]);
      second_edge[static_cast<std::size_t>(axis)] =
          Expansion::difference(primitive[2][axis], primitive[0][axis]);
    }
    normal[0] = first_edge[1] * second_edge[2] - first_edge[2] * second_edge[1];
    normal[1] = first_edge[2] * second_edge[0] - first_edge[0] * second_edge[2];
    normal[2] = first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0];
    bool exact_coplanar = true;
    for (int vertex = 0; vertex < 3 && exact_coplanar; ++vertex) {
      std::array<Expansion, 3> offset{};
      for (int axis = 0; axis < 3; ++axis) {
        offset[static_cast<std::size_t>(axis)] =
            exact_points[vertex][axis] - Expansion(primitive[0][axis]);
      }
      const Expansion distance =
          normal[0] * offset[0] + normal[1] * offset[1] + normal[2] * offset[2];
      exact_coplanar = distance.is_zero();
    }
    if (!exact_coplanar) continue;
    for (int axis = 0; axis < 3; ++axis) {
      const int first = (axis + 1) % 3;
      const int second = (axis + 2) % 3;
      const double source_a[2] = {primitive[0][first], primitive[0][second]};
      const double source_b[2] = {primitive[1][first], primitive[1][second]};
      const double source_c[2] = {primitive[2][first], primitive[2][second]};
      const int source_orientation = orient2d(source_a, source_b, source_c);
      if (source_orientation == 0) continue;
      Expansion source_projection[3][2];
      for (int corner = 0; corner < 3; ++corner) {
        source_projection[corner][0] = Expansion(primitive[corner][first]);
        source_projection[corner][1] = Expansion(primitive[corner][second]);
      }
      Expansion projected[3][2];
      for (int vertex = 0; vertex < 3; ++vertex) {
        projected[vertex][0] = exact_points[vertex][first];
        projected[vertex][1] = exact_points[vertex][second];
      }
      const auto orientation = [](const Expansion* a, const Expansion* b, const Expansion* c) {
        return ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).sign();
      };
      bool inside = true;
      for (int vertex = 0; vertex < 3; ++vertex) {
        const int s0 = orientation(source_projection[0], source_projection[1], projected[vertex]);
        const int s1 = orientation(source_projection[1], source_projection[2], projected[vertex]);
        const int s2 = orientation(source_projection[2], source_projection[0], projected[vertex]);
        inside = inside && (source_orientation > 0 ? s0 >= 0 && s1 >= 0 && s2 >= 0
                                                   : s0 <= 0 && s1 <= 0 && s2 <= 0);
      }
      if (!inside) break;
      const int subject_orientation = orientation(projected[0], projected[1], projected[2]);
      if (subject_orientation != 0 &&
          subject_orientation == source_orientation * facet.orientation) {
        return true;
      }
      break;
    }
  }
  return false;
}

bool TetMesh::source_segment_valid(const TetEditSegment& segment, const RelocationOverlay* overlay,
                                   const std::vector<std::size_t>* group_rows) const {
  if (segment.source < 0 || segment.vertices[0] == segment.vertices[1]) return false;
  const std::int32_t first = vertex_slot(segment.vertices[0]);
  const std::int32_t second = vertex_slot(segment.vertices[1]);
  if (!live_vertex(first) || !live_vertex(second)) return false;
  const auto overlay_vertex = [&](std::int32_t slot) {
    return overlay == nullptr ? nullptr : overlay->find(vertex_id(slot));
  };
  const auto carrier_at = [&](std::int32_t slot) -> const double* {
    const TetEditVertex* changed = overlay_vertex(slot);
    return changed == nullptr ? point(slot) : changed->carrier.data();
  };
  const auto witness_at = [&](std::int32_t slot) -> const SourceWitness& {
    const TetEditVertex* changed = overlay_vertex(slot);
    return changed == nullptr ? witnesses_[static_cast<std::size_t>(slot)] : changed->witness;
  };
  const SourceWitness& first_witness = witness_at(first);
  const SourceWitness& second_witness = witness_at(second);
  const std::size_t count =
      group_rows == nullptr ? source_segment_groups_.size() : group_rows->size();
  for (std::size_t index = 0; index < count; ++index) {
    const std::size_t row = group_rows == nullptr ? index : (*group_rows)[index];
    if (source_segment_groups_[row] != segment.source) continue;
    const double* corners[3] = {
        source_points_.data() + 3 * static_cast<std::size_t>(source_segments_[2 * row]),
        source_points_.data() + 3 * static_cast<std::size_t>(source_segments_[2 * row + 1]),
        nullptr};
    const auto parameter_for = [&](std::int32_t slot, const SourceWitness& witness,
                                   double& parameter) {
      if (witness.stratum == SourceStratum::kSegment &&
          witness.entity == static_cast<std::int32_t>(row)) {
        if (!source_carrier_valid(
                source_witness_record(vertex_id(slot), carrier_at(slot), witness)))
          return false;
        parameter = witness.parameters[0];
        return true;
      }
      if (witness.stratum != SourceStratum::kNone || witness.entity != -1 ||
          witness.deviation != 0.0)
        return false;
      double parameters[2]{};
      const double* current_carrier = carrier_at(slot);
      source_locator(corners, SourceStratum::kSegment, current_carrier, parameters, false);
      // At parameter 0 or 1 the exact source point is that endpoint, so a
      // carrier equal to it is its own exact, on-segment rounding.
      const double* endpoint = parameters[0] == 0.0   ? corners[0]
                               : parameters[0] == 1.0 ? corners[1]
                                                      : nullptr;
      if (endpoint != nullptr && same_bits(endpoint[0], current_carrier[0]) &&
          same_bits(endpoint[1], current_carrier[1]) &&
          same_bits(endpoint[2], current_carrier[2]) &&
          geometry::point_in_domain(current_carrier)) {
        parameter = parameters[0];
        return true;
      }
      double carrier[3];
      double deviation = 0.0;
      if (!source_carrier(corners, SourceStratum::kSegment, parameters, carrier, deviation) ||
          deviation != 0.0 || !same_bits(carrier[0], current_carrier[0]) ||
          !same_bits(carrier[1], current_carrier[1]) ||
          !same_bits(carrier[2], current_carrier[2])) {
        return false;
      }
      parameter = parameters[0];
      return true;
    };
    double first_parameter = 0.0;
    double second_parameter = 0.0;
    if (parameter_for(first, first_witness, first_parameter) &&
        parameter_for(second, second_witness, second_parameter) &&
        first_parameter != second_parameter) {
      return true;
    }
  }
  return false;
}

template <bool WithRelocation>
bool TetMesh::positive_impl(const std::int32_t* vertices, const RelocationOverlay* overlay) const {
  if (vertices == nullptr) return false;
  const double* carriers[4];
  const SourceWitness* witness_records[4];
  for (int vertex = 0; vertex < 4; ++vertex) {
    const std::int32_t slot = vertices[vertex];
    if (!live_vertex(slot)) return false;
    const TetEditVertex* changed = nullptr;
    if constexpr (WithRelocation) {
      if (overlay == nullptr) return false;
      changed = overlay->find(vertex_id(slot));
      carriers[vertex] = changed == nullptr ? point(slot) : changed->carrier.data();
    } else {
      carriers[vertex] = point(slot);
    }
    witness_records[vertex] = &witnesses_[static_cast<std::size_t>(slot)];
    if constexpr (WithRelocation) {
      if (changed != nullptr) witness_records[vertex] = &changed->witness;
    }
  }
  return carriers_positive(carriers, witness_records);
}

bool TetMesh::carriers_positive(const double* const* carriers,
                                const SourceWitness* const* witness_records) const {
  // orient3d uses static error filters and exact fallback. When every witness
  // is kNone, its binary64 carriers are also the exact source points.
  if (orient3d(carriers[0], carriers[1], carriers[2], carriers[3]) <= 0) return false;
  bool all_carrier_points = true;
  for (int vertex = 0; vertex < 4; ++vertex) {
    all_carrier_points =
        all_carrier_points && witness_records[vertex]->stratum == SourceStratum::kNone;
  }
  if (all_carrier_points) return true;

  Expansion exact_storage[4][3];
  const Expansion* exact_points[4][3];
  for (int vertex = 0; vertex < 4; ++vertex) {
    if (!witness_position(*witness_records[vertex], carriers[vertex], exact_storage[vertex])) {
      return false;
    }
    for (int axis = 0; axis < 3; ++axis)
      exact_points[vertex][axis] = &exact_storage[vertex][axis];
  }
  return exact_orientation(exact_points) > 0;
}

bool TetMesh::cone_positive(const std::int32_t* vertices, int apex,
                            const TetEditVertex& point) const {
  const double* carriers[4];
  const SourceWitness* witness_records[4];
  for (int vertex = 0; vertex < 4; ++vertex) {
    if (vertex == apex) {
      carriers[vertex] = point.carrier.data();
      witness_records[vertex] = &point.witness;
      continue;
    }
    const std::int32_t slot = vertices[vertex];
    if (!live_vertex(slot)) return false;
    carriers[vertex] = this->point(slot);
    witness_records[vertex] = &witnesses_[static_cast<std::size_t>(slot)];
  }
  return carriers_positive(carriers, witness_records);
}

bool TetMesh::positive(const std::int32_t* vertices) const {
  return positive_impl<false>(vertices, nullptr);
}

bool TetMesh::positive_with_relocation(const std::int32_t* vertices,
                                       const RelocationOverlay& overlay) const {
  return positive_impl<true>(vertices, &overlay);
}

}  // namespace phx::mc
