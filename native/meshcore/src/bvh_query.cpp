//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Point traversals over one caller-built packed BVH. Formulas follow the JAX
// owners operation for operation (phydrax/_bvh.py bvh_nearest_items and
// bvh_hierarchical_sum, geometry/simplicial _closest_points_on_triangles and
// _solid_angles) so both routes take the same discrete decisions up to
// floating-point reduction order.
#include "bvh_query.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <span>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "dyadic.hpp"
#include "exact_scalar.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"
#include "predicates.hpp"
#include "rounding.hpp"
#include "wide_integer.hpp"

namespace phx::mc::bvh {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kQuietNaN = std::numeric_limits<double>::quiet_NaN();

inline double dot3(const double* u, const double* v) noexcept {
  return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
}

inline void cross3(const double* u, const double* v, double* out) noexcept {
  out[0] = u[1] * v[2] - u[2] * v[1];
  out[1] = u[2] * v[0] - u[0] * v[2];
  out[2] = u[0] * v[1] - u[1] * v[0];
}

inline void subtract3(const double* u, const double* v, double* out) noexcept {
  out[0] = u[0] - v[0];
  out[1] = u[1] - v[1];
  out[2] = u[2] - v[2];
}

inline double squared_distance3(const double* u, const double* v) noexcept {
  double difference[3];
  subtract3(u, v, difference);
  return dot3(difference, difference);
}

// Squared distance from a point to a box (aabb_dist2).
inline double box_distance(const double* point, const double* lower, const double* upper) noexcept {
  double total = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double gap =
        std::max(0.0, std::max(lower[axis] - point[axis], point[axis] - upper[axis]));
    total += gap * gap;
  }
  return total;
}

inline bool box_contains(const double* point, const double* lower, const double* upper,
                         double padding) noexcept {
  for (int axis = 0; axis < 3; ++axis) {
    if (!(point[axis] >= lower[axis] - padding && point[axis] <= upper[axis] + padding))
      return false;
  }
  return true;
}

struct Closest {
  double point[3];
  double squared;
  int8_t feature;
};

// Clamped projection onto the segment from start to end (_closest_segment);
// returns the clamped parameter.
inline double closest_on_segment(const double* point, const double* start, const double* end,
                                 double* out) noexcept {
  double direction[3];
  double offset[3];
  subtract3(end, start, direction);
  subtract3(point, start, offset);
  double parameter = dot3(offset, direction) / dot3(direction, direction);
  parameter = std::min(std::max(parameter, 0.0), 1.0);
  for (int axis = 0; axis < 3; ++axis)
    out[axis] = start[axis] + parameter * direction[axis];
  return parameter;
}

// Closest point of one triangle and its feature, as _closest_points_on_triangles.
Closest closest_on_triangle(const double* point, const double* a, const double* b,
                            const double* c) noexcept {
  double ab[3];
  double ac[3];
  double normal[3];
  subtract3(b, a, ab);
  subtract3(c, a, ac);
  cross3(ab, ac, normal);
  const double normal_squared = dot3(normal, normal);
  double offset[3];
  subtract3(point, a, offset);
  const double height = dot3(offset, normal) / normal_squared;
  double projection[3];
  for (int axis = 0; axis < 3; ++axis)
    projection[axis] = point[axis] - height * normal[axis];
  double v2[3];
  subtract3(projection, a, v2);
  const double d00 = dot3(ab, ab);
  const double d01 = dot3(ab, ac);
  const double d11 = dot3(ac, ac);
  const double d20 = dot3(v2, ab);
  const double d21 = dot3(v2, ac);
  const double denominator = d00 * d11 - d01 * d01;
  const double second = (d11 * d20 - d01 * d21) / denominator;
  const double third = (d00 * d21 - d01 * d20) / denominator;
  const double first = 1.0 - second - third;
  const bool inside = first >= 0.0 && second >= 0.0 && third >= 0.0;

  double candidates[4][3];
  std::copy(projection, projection + 3, candidates[0]);
  double parameters[4] = {0.0, 0.0, 0.0, 0.0};
  parameters[1] = closest_on_segment(point, a, b, candidates[1]);
  parameters[2] = closest_on_segment(point, b, c, candidates[2]);
  parameters[3] = closest_on_segment(point, c, a, candidates[3]);
  double squared[4];
  for (int slot = 0; slot < 4; ++slot)
    squared[slot] = squared_distance3(candidates[slot], point);
  if (!inside) squared[0] = kInfinity;
  // First minimum, NaN first as in argmin.
  int selected = 0;
  for (int slot = 1; slot < 4; ++slot) {
    if (std::isnan(squared[selected])) break;
    if (std::isnan(squared[slot]) || squared[slot] < squared[selected]) selected = slot;
  }
  Closest result{};
  std::copy(candidates[selected], candidates[selected] + 3, result.point);
  result.squared = squared[selected];
  if (selected == 0) {
    result.feature = 0;
  } else {
    // Edge (start, end) of slot s is corners (s - 1, s % 3); clamped ends are corners.
    const double parameter = parameters[selected];
    if (parameter == 0.0) {
      result.feature = static_cast<int8_t>(4 + (selected - 1));
    } else if (parameter == 1.0) {
      result.feature = static_cast<int8_t>(4 + selected % 3);
    } else {
      result.feature = static_cast<int8_t>(selected);
    }
  }
  return result;
}

struct Ranked {
  double squared;
  int32_t face;
  double point[3];
  int8_t feature;
};

// The k best (squared distance, face) of one query, ascending.
class NearestList {
 public:
  explicit NearestList(int32_t k) : k_(static_cast<std::size_t>(k)) { ranked_.reserve(k_ + 1); }

  void reset() noexcept { ranked_.clear(); }

  double worst() const noexcept { return ranked_.size() < k_ ? kInfinity : ranked_.back().squared; }

  void offer(const Ranked& candidate) {
    if (ranked_.size() == k_) {
      const Ranked& last = ranked_.back();
      if (!(candidate.squared < last.squared ||
            (candidate.squared == last.squared && candidate.face < last.face))) {
        return;
      }
      ranked_.pop_back();
    }
    auto position = ranked_.end();
    while (position != ranked_.begin()) {
      const Ranked& before = *(position - 1);
      if (before.squared < candidate.squared ||
          (before.squared == candidate.squared && before.face < candidate.face)) {
        break;
      }
      --position;
    }
    ranked_.insert(position, candidate);
  }

  const std::vector<Ranked>& ranked() const noexcept { return ranked_; }

 private:
  std::size_t k_;
  std::vector<Ranked> ranked_;
};

struct Pending {
  int64_t node;
  double bound;
};

// A lower bound of a triangle's squared distance, screening faces before the
// reference formula: the Voronoi-region closest point (Ericson, Real-Time
// Collision Detection 5.1.5) less a rounding allowance relative to the
// triangle's extent from the point. It only skips faces that cannot reach the
// current k-th distance, so it never changes a result beyond rounding ties.
inline double distance_screen(const double* p, const double* a, const double* b,
                              const double* c) noexcept {
  double ab[3];
  double ac[3];
  double ap[3];
  subtract3(b, a, ab);
  subtract3(c, a, ac);
  subtract3(p, a, ap);
  const double allowance = 0x1p-36 * (dot3(ap, ap) + dot3(ab, ab) + dot3(ac, ac));
  const double d1 = dot3(ab, ap);
  const double d2 = dot3(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) return dot3(ap, ap) - allowance;
  double bp[3];
  subtract3(p, b, bp);
  const double d3 = dot3(ab, bp);
  const double d4 = dot3(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) return dot3(bp, bp) - allowance;
  const double vc = d1 * d4 - d3 * d2;
  double q[3];
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double v = d1 / (d1 - d3);
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = ap[axis] - v * ab[axis];
    return dot3(q, q) - allowance;
  }
  double cp[3];
  subtract3(p, c, cp);
  const double d5 = dot3(ab, cp);
  const double d6 = dot3(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) return dot3(cp, cp) - allowance;
  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double w = d2 / (d2 - d6);
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = ap[axis] - w * ac[axis];
    return dot3(q, q) - allowance;
  }
  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    for (int axis = 0; axis < 3; ++axis)
      q[axis] = bp[axis] - w * (c[axis] - b[axis]);
    return dot3(q, q) - allowance;
  }
  const double denominator = 1.0 / (va + vb + vc);
  const double v = vb * denominator;
  const double w = vc * denominator;
  for (int axis = 0; axis < 3; ++axis)
    q[axis] = ap[axis] - ab[axis] * v - ac[axis] * w;
  return dot3(q, q) - allowance;
}

// Depth-first branch and bound of _nearest_items_one: the nearer child is
// visited first and a node is opened while its box distance does not exceed
// the current k-th distance.
void nearest_one(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup, const double* point,
                 NearestList& list, std::vector<Pending>& stack) {
  list.reset();
  stack.clear();
  stack.push_back({0, box_distance(point, tree.node_min, tree.node_max)});
  while (!stack.empty()) {
    const Pending pending = stack.back();
    stack.pop_back();
    if (!(pending.bound <= list.worst())) continue;
    const int64_t node = pending.node;
    const int64_t leaf = tree.leaf[node];
    if (leaf < 0) {
      const int64_t left = tree.left[node];
      const int64_t right = tree.right[node];
      const double left_bound =
          box_distance(point, tree.node_min + 3 * left, tree.node_max + 3 * left);
      const double right_bound =
          box_distance(point, tree.node_min + 3 * right, tree.node_max + 3 * right);
      if (left_bound <= right_bound) {
        stack.push_back({right, right_bound});
        stack.push_back({left, left_bound});
      } else {
        stack.push_back({left, left_bound});
        stack.push_back({right, right_bound});
      }
      continue;
    }
    const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
    for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
      const int64_t item = items[slot];
      if (item < 0) continue;
      // The item box bounds its triangle's distance from below.
      const double worst = list.worst();
      if (box_distance(point, tree.item_min + 3 * item, tree.item_max + 3 * item) > worst) {
        continue;
      }
      const int32_t* face = soup.faces + 3 * item;
      const double* a = soup.vertices + 3 * static_cast<int64_t>(face[0]);
      const double* b = soup.vertices + 3 * static_cast<int64_t>(face[1]);
      const double* c = soup.vertices + 3 * static_cast<int64_t>(face[2]);
      if (worst < kInfinity && distance_screen(point, a, b, c) > worst) continue;
      const Closest closest = closest_on_triangle(point, a, b, c);
      if (!std::isfinite(closest.squared)) continue;
      Ranked candidate{closest.squared, static_cast<int32_t>(item), {}, closest.feature};
      std::copy(closest.point, closest.point + 3, candidate.point);
      list.offer(candidate);
    }
  }
}

// Signed solid angle of one triangle seen from a point (Van Oosterom-Strackee),
// in the schedule of the JAX _solid_angles.
inline double solid_angle(const double* point, const double* first, const double* second,
                          const double* third) noexcept {
  double a[3];
  double b[3];
  double c[3];
  subtract3(first, point, a);
  subtract3(second, point, b);
  subtract3(third, point, c);
  const double length_a = std::sqrt(dot3(a, a));
  const double length_b = std::sqrt(dot3(b, b));
  const double length_c = std::sqrt(dot3(c, c));
  double bc[3];
  cross3(b, c, bc);
  const double numerator = dot3(a, bc);
  const double denominator = length_a * length_b * length_c + dot3(a, b) * length_c +
                             dot3(b, c) * length_a + dot3(c, a) * length_b;
  return 2.0 * std::atan2(numerator, denominator);
}

// Left-to-right sum over every leaf slot, padding contributing zero.
double leaf_solid_angle(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup, int64_t leaf,
                        const double* point) noexcept {
  const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
  double total = 0.0;
  for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
    const int64_t item = items[slot];
    double angle = 0.0;
    if (item >= 0) {
      const int32_t* face = soup.faces + 3 * item;
      angle = solid_angle(point, soup.vertices + 3 * static_cast<int64_t>(face[0]),
                          soup.vertices + 3 * static_cast<int64_t>(face[1]),
                          soup.vertices + 3 * static_cast<int64_t>(face[2]));
    }
    total = slot == 0 ? angle : total + angle;
  }
  return total;
}

// bvh_hierarchical_sum: `open` decides whether a node is replaced by its
// children (or summed exactly at a leaf); otherwise `far` is its contribution.
template <class Open, class Far>
double hierarchical_sum(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                        const double* point, std::vector<int64_t>& stack, Open&& open, Far&& far) {
  double total = 0.0;
  stack.clear();
  stack.push_back(0);
  while (!stack.empty()) {
    const int64_t node = stack.back();
    stack.pop_back();
    if (!open(node)) {
      total += far(node);
      continue;
    }
    const int64_t leaf = tree.leaf[node];
    if (leaf >= 0) {
      total += leaf_solid_angle(tree, soup, leaf, point);
      continue;
    }
    stack.push_back(tree.right[node]);
    stack.push_back(tree.left[node]);
  }
  return total;
}

constexpr double kFourPi = 4.0 * 3.14159265358979323846;

// Group nearby independent queries without sorting every key. The original
// row identifies the query and every result, regardless of traversal order.
constexpr std::size_t kQueryChunk = 512;

std::unique_ptr<int64_t[]> spatial_order(const double* points, int64_t count) {
  const auto size = static_cast<std::size_t>(count);
  auto order = std::make_unique_for_overwrite<int64_t[]>(size);
  if (size <= kQueryChunk) {
    std::iota(order.get(), order.get() + size, int64_t{0});
    return order;
  }
  double lower[3] = {kInfinity, kInfinity, kInfinity};
  double upper[3] = {-kInfinity, -kInfinity, -kInfinity};
  for (int64_t query = 0; query < count; ++query) {
    for (int axis = 0; axis < 3; ++axis) {
      const double value = points[3 * query + axis];
      if (!std::isfinite(value)) continue;
      lower[axis] = std::min(lower[axis], value);
      upper[axis] = std::max(upper[axis], value);
    }
  }
  constexpr std::size_t kSide = 16;
  constexpr std::size_t kBins = kSide * kSide * kSide;
  auto key = std::make_unique_for_overwrite<std::uint16_t[]>(size);
  std::array<std::size_t, kBins + 1> offsets{};
  const double extent[3] = {upper[0] - lower[0], upper[1] - lower[1], upper[2] - lower[2]};
  for (int64_t query = 0; query < count; ++query) {
    std::size_t bin = 0;
    for (int axis = 0; axis < 3; ++axis) {
      const double value = points[3 * query + axis];
      double scaled = extent[axis] > 0.0
                          ? (value - lower[axis]) / extent[axis] * static_cast<double>(kSide)
                          : 0.0;
      if (!(scaled >= 0.0)) scaled = 0.0;
      bin =
          bin * kSide + static_cast<std::size_t>(std::min(scaled, static_cast<double>(kSide - 1)));
    }
    key[query] = static_cast<std::uint16_t>(bin);
    ++offsets[bin + 1];
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  for (int64_t query = 0; query < count; ++query) {
    order[offsets[key[query]]++] = query;
  }
  return order;
}

// Prepare one order for the whole call. Chunks share it read-only, reuse local
// traversal scratch, and write disjoint output rows by original query index.
template <class RunChunk>
int32_t query_chunks(const double* points, int64_t count, int32_t parallelism,
                     const RunChunk& run_chunk) {
  if (count == 0) return PHX_MC_OK;
  const auto order = spatial_order(points, count);
  const std::span<const int64_t> queries(order.get(), static_cast<std::size_t>(count));
  if (parallelism == 1 || queries.size() <= kQueryChunk) {
    run_chunk(queries);
    return PHX_MC_OK;
  }
  return parallel_for(queries.size(),
                      ParallelRequest{kQueryChunk, static_cast<uint32_t>(parallelism)},
                      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                        const GradualNearestScope mode;
                        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                        run_chunk(queries.subspan(begin, end - begin));
                        return PHX_MC_OK;
                      });
}

}  // namespace

namespace {

bool tree_indices_valid(const phx_mc_bvh_tree_view* tree, int32_t dimension) {
  if (tree == nullptr || tree->node_count < 1 || tree->leaf_count < 0 || tree->leaf_width < 1 ||
      tree->item_count < 0 || tree->node_min == nullptr || tree->node_max == nullptr ||
      tree->left == nullptr || tree->right == nullptr || tree->leaf == nullptr ||
      (tree->leaf_count > 0 && tree->leaf_items == nullptr) ||
      (tree->item_count > 0 && (tree->item_min == nullptr || tree->item_max == nullptr)) ||
      !addressable(tree->node_count, dimension, sizeof(double)) ||
      !addressable(tree->leaf_count, tree->leaf_width, sizeof(int64_t)) ||
      !addressable(tree->item_count, dimension, sizeof(double))) {
    return false;
  }
  for (int64_t node = 0; node < tree->node_count; ++node) {
    const int64_t leaf = tree->leaf[node];
    if (leaf >= tree->leaf_count) return false;
    if (leaf < 0 && (tree->left[node] < 0 || tree->left[node] >= tree->node_count ||
                     tree->right[node] < 0 || tree->right[node] >= tree->node_count)) {
      return false;
    }
  }
  const int64_t entries = tree->leaf_count * tree->leaf_width;
  for (int64_t entry = 0; entry < entries; ++entry) {
    if (tree->leaf_items[entry] >= tree->item_count) return false;
  }
  return true;
}

// Mark each reachable node once. The exit marker records the first packed
// index after a subtree; it never addresses the borrowed node bank.
template <bool Pack>
bool walk_tree(const phx_mc_bvh_tree_view& tree, double tolerance, LocateTree& packed) {
  std::vector<uint8_t> seen(static_cast<std::size_t>(tree.node_count), 0);
  std::vector<int64_t> pending{0};
  while (!pending.empty()) {
    const int64_t node = pending.back();
    pending.pop_back();
    if constexpr (Pack) {
      if (node < 0) {
        packed.nodes[static_cast<std::size_t>(~node)].escape = packed.size;
        continue;
      }
    }
    auto& reached = seen[static_cast<std::size_t>(node)];
    if (reached != 0) return false;
    reached = 1;
    const int64_t leaf = tree.leaf[node];
    if (leaf >= 0 && (tree.left[node] != -1 || tree.right[node] != -1)) return false;
    if constexpr (Pack) {
      LocateNode& record = packed.nodes[packed.size];
      for (int axis = 0; axis < 3; ++axis) {
        record.lower[axis] = tree.node_min[3 * node + axis] - tolerance;
        record.upper[axis] = tree.node_max[3 * node + axis] + tolerance;
      }
      record.leaf = leaf;
      if (leaf < 0) pending.push_back(~static_cast<int64_t>(packed.size));
      record.escape = ++packed.size;
    }
    if (leaf < 0) {
      pending.push_back(tree.right[node]);
      pending.push_back(tree.left[node]);
    }
  }
  return true;
}

}  // namespace

bool tree_valid(const phx_mc_bvh_tree_view* tree, int32_t dimension) {
  if (!tree_indices_valid(tree, dimension)) return false;
  LocateTree unused;
  return walk_tree<false>(*tree, 0.0, unused);
}

LocateTree prepare_locate_tree(const phx_mc_bvh_tree_view* tree, double tolerance) {
  if (!tree_indices_valid(tree, 3)) return {};
  LocateTree packed{
      std::make_unique_for_overwrite<LocateNode[]>(static_cast<std::size_t>(tree->node_count))};
  if (!walk_tree<true>(*tree, tolerance, packed)) return {};
  return packed;
}

int32_t triangle_nearest(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup, int64_t count,
                         const double* points, int32_t k, const NearestOutput& output,
                         int32_t parallelism) {
  const std::size_t width = static_cast<std::size_t>(k);
  return query_chunks(points, count, parallelism, [&](std::span<const int64_t> queries) {
    NearestList list(k);
    std::vector<Pending> stack;
    stack.reserve(128);
    for (const int64_t query : queries) {
      nearest_one(tree, soup, points + 3 * query, list, stack);
      const std::vector<Ranked>& ranked = list.ranked();
      const std::size_t row = static_cast<std::size_t>(query) * width;
      for (std::size_t slot = 0; slot < width; ++slot) {
        double* point = output.closest + 3 * (row + slot);
        if (slot < ranked.size()) {
          output.faces[row + slot] = ranked[slot].face;
          output.distance_squared[row + slot] = ranked[slot].squared;
          output.features[row + slot] = ranked[slot].feature;
          std::copy(ranked[slot].point, ranked[slot].point + 3, point);
        } else {
          output.faces[row + slot] = -1;
          output.distance_squared[row + slot] = kInfinity;
          output.features[row + slot] = -1;
          std::fill(point, point + 3, kQuietNaN);
        }
      }
    }
  });
}

int32_t triangle_signed_distance(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                 const double* feature_normals, int64_t count, const double* points,
                                 double* distance, int32_t* faces, double* closest,
                                 int32_t parallelism) {
  return query_chunks(points, count, parallelism, [&](std::span<const int64_t> queries) {
    NearestList list(1);
    std::vector<Pending> stack;
    stack.reserve(128);
    for (const int64_t query : queries) {
      const double* point = points + 3 * query;
      nearest_one(tree, soup, point, list, stack);
      double* out = closest + 3 * query;
      if (list.ranked().empty()) {
        distance[query] = kQuietNaN;
        faces[query] = -1;
        std::fill(out, out + 3, kQuietNaN);
        continue;
      }
      const Ranked& best = list.ranked().front();
      double away[3];
      subtract3(point, best.point, away);
      const double* normal =
          feature_normals +
          3 * (static_cast<int64_t>(best.face) * PHX_MC_BVH_FEATURE_COUNT + best.feature);
      const double magnitude = std::sqrt(best.squared);
      distance[query] = dot3(away, normal) < 0.0 ? -magnitude : magnitude;
      faces[query] = best.face;
      std::copy(best.point, best.point + 3, out);
    }
  });
}

int32_t triangle_winding_exact(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                               const ClosingFans& fans, int64_t count, const double* points,
                               double* values, int32_t parallelism) {
  return query_chunks(points, count, parallelism, [&](std::span<const int64_t> queries) {
    std::vector<int64_t> stack;
    stack.reserve(128);
    for (const int64_t query : queries) {
      const double* point = points + 3 * query;
      const auto open = [&](int64_t node) {
        return box_contains(point, tree.node_min + 3 * node, tree.node_max + 3 * node, 0.0);
      };
      // The closing fan of a node's boundary from its box center reproduces the
      // patch's solid angle at every point outside the box.
      const auto far = [&](int64_t node) {
        const double* lower = tree.node_min + 3 * node;
        const double* upper = tree.node_max + 3 * node;
        const double apex[3] = {0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1]),
                                0.5 * (lower[2] + upper[2])};
        // Fixed-width chunks, each summed left to right with zero padding, then
        // added to the running total: the JAX closing-fan schedule.
        const int64_t start = fans.offsets[node];
        const int64_t stop = fans.offsets[node + 1];
        double total = 0.0;
        for (int64_t offset = start; offset < stop; offset += PHX_MC_WINDING_FAN_CHUNK) {
          double chunk = 0.0;
          for (int64_t lane = 0; lane < PHX_MC_WINDING_FAN_CHUNK; ++lane) {
            const int64_t edge = offset + lane;
            const double angle =
                edge < stop
                    ? solid_angle(
                          point, apex,
                          soup.vertices + 3 * static_cast<int64_t>(fans.edges[2 * edge]),
                          soup.vertices + 3 * static_cast<int64_t>(fans.edges[2 * edge + 1]))
                    : 0.0;
            chunk = lane == 0 ? angle : chunk + angle;
          }
          total = total + chunk;
        }
        return total;
      };
      values[query] = hierarchical_sum(tree, soup, point, stack, open, far) / kFourPi;
    }
  });
}

int32_t triangle_winding_dipole(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                const double* dipoles, double opening_angle, int64_t count,
                                const double* points, double* values, int32_t parallelism) {
  // Pack once per call: each record contains everything the cut test, the
  // far value, and the descent read.
  struct Node {
    double normal[3];
    double center[3];
    double reach;
    int64_t left;
    int64_t right;
    int64_t leaf;
  };
  std::vector<Node> nodes(static_cast<std::size_t>(tree.node_count));
  for (int64_t node = 0; node < tree.node_count; ++node) {
    const double* dipole = dipoles + 7 * node;
    Node& record = nodes[static_cast<std::size_t>(node)];
    std::copy(dipole, dipole + 3, record.normal);
    std::copy(dipole + 3, dipole + 6, record.center);
    record.reach = opening_angle * dipole[6];
    record.left = tree.left[node];
    record.right = tree.right[node];
    record.leaf = tree.leaf[node];
  }
  return query_chunks(points, count, parallelism, [&](std::span<const int64_t> queries) {
    std::vector<int64_t> stack;
    stack.reserve(128);
    for (const int64_t query : queries) {
      const double* point = points + 3 * query;
      double total = 0.0;
      stack.clear();
      stack.push_back(0);
      while (!stack.empty()) {
        const Node& node = nodes[static_cast<std::size_t>(stack.back())];
        stack.pop_back();
        double offset[3];
        subtract3(node.center, point, offset);
        const double distance = std::sqrt(dot3(offset, offset));
        if (!(distance <= node.reach)) {
          total += dot3(node.normal, offset) / (distance * distance * distance);
        } else if (node.leaf >= 0) {
          total += leaf_solid_angle(tree, soup, node.leaf, point);
        } else {
          stack.push_back(node.right);
          stack.push_back(node.left);
        }
      }
      values[query] = total / kFourPi;
    }
  });
}

namespace {

struct Accepted {
  int32_t cell;
  double reference[3];
};

using LocateRange = std::pair<std::size_t, std::size_t>;
constexpr std::size_t kLocatePacket = 8;

LocateRange shared_range(const LocateTree& tree, const double* points,
                         std::span<const int64_t> queries) {
  double lower[]{kInfinity, kInfinity, kInfinity};
  double upper[]{-kInfinity, -kInfinity, -kInfinity};
  for (const int64_t query : queries) {
    const double* p = points + 3 * query;
    if (!(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))) continue;
    for (int axis = 0; axis < 3; ++axis) {
      lower[axis] = std::min(lower[axis], p[axis]);
      upper[axis] = std::max(upper[axis], p[axis]);
    }
  }
  if (lower[0] > upper[0]) return {0, 0};
  const auto overlaps = [&](const LocateNode& node) {
    for (int axis = 0; axis < 3; ++axis) {
      if (!(upper[axis] >= node.lower[axis] && lower[axis] <= node.upper[axis])) return false;
    }
    return true;
  };
  std::size_t first = 0, end = tree.size;
  while (first < end) {
    const LocateNode& node = tree.nodes[first];
    if (!overlaps(node)) return {0, 0};
    // Elide this node's check only when it contains every finite query.
    if (node.leaf >= 0 || !box_contains(lower, node.lower, node.upper, 0.0) ||
        !box_contains(upper, node.lower, node.upper, 0.0))
      break;
    const std::size_t left = first + 1;
    const std::size_t right = tree.nodes[left].escape;
    const bool hits_left = overlaps(tree.nodes[left]), hits_right = overlaps(tree.nodes[right]);
    if (hits_left && hits_right) return {left, end};
    if (!hits_left && !hits_right) return {0, 0};
    if (hits_left) end = right;
    first = hits_left ? left : right;
  }
  return {first, end};
}

// Locates one finite point; returns its status.
int32_t locate_one(const LocateItems& tree, const LocateTree& packed, const double* vertices,
                   const int32_t* cells, const uint8_t* cell_mask, double tolerance,
                   const double* point, LocateRange range, std::vector<Accepted>& accepted) {
  accepted.clear();
  if (tree.item_count == 0) return PHX_MC_LOCATE_OUTSIDE;
  bool candidate_seen = false;
  bool valid_seen = false;
  for (std::size_t next = range.first; next < range.second;) {
    const LocateNode& node = packed.nodes[next];
    if (!box_contains(point, node.lower, node.upper, 0.0)) {
      next = node.escape;
      continue;
    }
    ++next;
    const int64_t leaf = node.leaf;
    if (leaf < 0) continue;
    // Screen every slot's box first without branching on earlier results, so
    // the item box loads of a leaf overlap; then resolve the hits.
    const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
    for (int64_t first = 0; first < tree.leaf_width; first += 32) {
      const int64_t last = std::min<int64_t>(tree.leaf_width, first + 32);
      uint32_t hits = 0;
      for (int64_t slot = first; slot < last; ++slot) {
        const int64_t item = std::max<int64_t>(items[slot], 0);
        const double* lower = tree.item_min + 3 * item;
        const double* upper = tree.item_max + 3 * item;
        const bool hit = (items[slot] >= 0) & (point[0] >= lower[0] - tolerance) &
                         (point[1] >= lower[1] - tolerance) & (point[2] >= lower[2] - tolerance) &
                         (point[0] <= upper[0] + tolerance) & (point[1] <= upper[1] + tolerance) &
                         (point[2] <= upper[2] + tolerance);
        hits |= static_cast<uint32_t>(hit) << (slot - first);
      }
      for (; hits != 0; hits &= hits - 1) {
        const int64_t item = items[first + std::countr_zero(hits)];
        if (cell_mask != nullptr && cell_mask[item] == 0) continue;
        candidate_seen = true;
        const int32_t* cell = cells + 4 * item;
        const double* origin = vertices + 3 * static_cast<int64_t>(cell[0]);
        double e1[3];
        double e2[3];
        double e3[3];
        double q[3];
        subtract3(vertices + 3 * static_cast<int64_t>(cell[1]), origin, e1);
        subtract3(vertices + 3 * static_cast<int64_t>(cell[2]), origin, e2);
        subtract3(vertices + 3 * static_cast<int64_t>(cell[3]), origin, e3);
        double c23[3];
        cross3(e2, e3, c23);
        const double determinant = dot3(e1, c23);
        if (!(std::isfinite(determinant) && determinant > 0.0)) continue;
        valid_seen = true;
        subtract3(point, origin, q);
        // Signed-volume ratios: r_i is the volume with q in place of e_i over det J.
        double c31[3];
        double c12[3];
        cross3(e3, e1, c31);
        cross3(e1, e2, c12);
        const double r1 = dot3(q, c23) / determinant;
        const double r2 = dot3(q, c31) / determinant;
        const double r3 = dot3(q, c12) / determinant;
        if (r1 >= -tolerance && r2 >= -tolerance && r3 >= -tolerance &&
            r1 + r2 + r3 <= 1.0 + tolerance) {
          accepted.push_back({static_cast<int32_t>(item), {r1, r2, r3}});
        }
      }
    }
  }
  if (!accepted.empty()) return PHX_MC_LOCATE_LOCATED;
  return candidate_seen && !valid_seen ? PHX_MC_LOCATE_DEGENERATE_CELL : PHX_MC_LOCATE_OUTSIDE;
}

// Residual |x(r) - point| and Frobenius condition of one cell's affine map.
void cell_evidence(const double* vertices, const int32_t* cell, const double* reference,
                   const double* point, double& residual, double& condition) noexcept {
  const double* origin = vertices + 3 * static_cast<int64_t>(cell[0]);
  double e[3][3];
  for (int column = 0; column < 3; ++column) {
    subtract3(vertices + 3 * static_cast<int64_t>(cell[column + 1]), origin, e[column]);
  }
  double mapped[3];
  for (int axis = 0; axis < 3; ++axis) {
    mapped[axis] = origin[axis] + e[0][axis] * reference[0] + e[1][axis] * reference[1] +
                   e[2][axis] * reference[2];
  }
  residual = std::sqrt(squared_distance3(mapped, point));
  double rows[3][3];
  cross3(e[1], e[2], rows[0]);
  cross3(e[2], e[0], rows[1]);
  cross3(e[0], e[1], rows[2]);
  const double determinant = dot3(e[0], rows[0]);
  const double jacobian = std::sqrt(dot3(e[0], e[0]) + dot3(e[1], e[1]) + dot3(e[2], e[2]));
  const double adjugate =
      std::sqrt(dot3(rows[0], rows[0]) + dot3(rows[1], rows[1]) + dot3(rows[2], rows[2]));
  condition = jacobian * (adjugate / determinant);
}

}  // namespace

int32_t tetrahedron_locate(const LocateItems& tree, const LocateTree& nodes, const double* vertices,
                           const int32_t* cells, const uint8_t* cell_mask, double tolerance,
                           int64_t count, const double* points, int32_t capacity,
                           const LocateOutput& output, int32_t parallelism) {
  const std::size_t width = static_cast<std::size_t>(capacity);
  return query_chunks(points, count, parallelism, [&](std::span<const int64_t> queries) {
    std::vector<Accepted> accepted;
    const auto locate = [&](int64_t query, LocateRange range) {
      const double* point = points + 3 * query;
      const std::size_t row = static_cast<std::size_t>(query) * width;
      int32_t* candidates = output.candidates + row;
      double* candidate_reference = output.candidate_reference + 3 * row;
      std::fill(candidates, candidates + width, -1);
      std::fill(candidate_reference, candidate_reference + 3 * width, 0.0);
      double* reference = output.reference + 3 * query;
      const bool finite =
          std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
      const int32_t status = finite ? locate_one(tree, nodes, vertices, cells, cell_mask, tolerance,
                                                 point, range, accepted)
                                    : PHX_MC_LOCATE_NONFINITE;
      output.status[query] = status;
      if (status != PHX_MC_LOCATE_LOCATED) {
        output.cells[query] = -1;
        output.containing[query] = 0;
        std::fill(reference, reference + 3, 0.0);
        output.residual[query] = kInfinity;
        output.condition[query] = kInfinity;
        return;
      }
      std::sort(accepted.begin(), accepted.end(),
                [](const Accepted& a, const Accepted& b) { return a.cell < b.cell; });
      output.containing[query] = static_cast<int32_t>(accepted.size());
      const std::size_t kept = std::min(width, accepted.size());
      for (std::size_t slot = 0; slot < kept; ++slot) {
        candidates[slot] = accepted[slot].cell;
        std::copy(accepted[slot].reference, accepted[slot].reference + 3,
                  candidate_reference + 3 * slot);
      }
      const Accepted& lowest = accepted.front();
      output.cells[query] = lowest.cell;
      std::copy(lowest.reference, lowest.reference + 3, reference);
      cell_evidence(vertices, cells + 4 * static_cast<int64_t>(lowest.cell), lowest.reference,
                    point, output.residual[query], output.condition[query]);
    };
    for (std::size_t first = 0; first < queries.size(); first += kLocatePacket) {
      const auto packet = queries.subspan(first, std::min(kLocatePacket, queries.size() - first));
      const auto range =
          packet.size() == 1 ? LocateRange{0, nodes.size} : shared_range(nodes, points, packet);
      for (int64_t query : packet)
        locate(query, range);
    }
  });
}

namespace {

inline bool ray_box_hit(const double* origin, const double* direction, const double* lower,
                        const double* upper, double max_distance, double tie_tolerance,
                        double& near_out) noexcept {
  double t_near = 0.0;
  double t_far = kInfinity;
  for (int axis = 0; axis < 3; ++axis) {
    const double d = direction[axis];
    if (d == 0.0) {
      if (origin[axis] < lower[axis] || origin[axis] > upper[axis]) return false;
    } else {
      const double inv = 1.0 / d;
      double lo = (lower[axis] - origin[axis]) * inv;
      double hi = (upper[axis] - origin[axis]) * inv;
      if (lo > hi) std::swap(lo, hi);
      if (lo > t_near) t_near = lo;
      if (hi < t_far) t_far = hi;
    }
  }
  const double bound = std::isfinite(max_distance)
                           ? (max_distance + tie_tolerance * std::max(1.0, std::abs(max_distance)))
                           : kInfinity;
  near_out = t_near;
  return (t_far >= t_near) && (t_near <= bound);
}

bool in_ray_tie_band(double distance, double nearest, double tolerance) noexcept {
  return std::isfinite(distance) && distance - nearest <= tolerance * std::max(1.0, nearest);
}

struct RayCandidate {
  double distance = kInfinity;
  double nearest = kInfinity;
  int32_t triangle = -1;
  int32_t entity = -1;
  double barycentric[3] = {0.0, 0.0, 0.0};
  int32_t tie_count = 0;
  bool ambiguous = false;
  double second_distance = kInfinity;
};

void merge_ray_hit(double distance, int32_t triangle, int32_t entity, double u, double v,
                   double tie_anchor, double tie_tolerance, RayCandidate& best) noexcept {
  if (!std::isfinite(tie_anchor) && distance < best.nearest) {
    best.second_distance = best.nearest;
    best.nearest = distance;
    best.triangle = -1;
    best.tie_count = 0;
    best.ambiguous = false;
  }
  const bool tied = std::isfinite(tie_anchor) ? in_ray_tie_band(distance, tie_anchor, tie_tolerance)
                                              : distance == best.nearest;
  if (!tied) {
    best.second_distance = std::min(best.second_distance, distance);
    return;
  }
  ++best.tie_count;
  best.ambiguous |= best.triangle >= 0 && best.entity != entity;
  if (best.triangle < 0 || triangle < best.triangle) {
    best.distance = distance;
    best.triangle = triangle;
    best.entity = entity;
    best.barycentric[0] = 1.0 - u - v;
    best.barycentric[1] = u;
    best.barycentric[2] = v;
  }
}

bool traverse_ray_pass(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                       const int32_t* entity_ids, const double* origin, const double* u_dir,
                       double max_distance, const RayQueryConfig& config, int32_t step_limit,
                       double tie_anchor, std::vector<int64_t>& stack, RayCandidate& best,
                       int32_t& steps, int32_t& tests) {
  const auto stack_cap = static_cast<std::size_t>(config.stack_capacity);
  stack.clear();
  stack.push_back(0);
  while (!stack.empty() && steps < step_limit) {
    const int64_t node = stack.back();
    stack.pop_back();
    ++steps;

    const double search_limit = std::min(max_distance, best.second_distance);
    double node_near = 0.0;
    if (!ray_box_hit(origin, u_dir, tree.node_min + 3 * node, tree.node_max + 3 * node,
                     search_limit, config.tie_tolerance, node_near)) {
      continue;
    }
    const int64_t leaf = tree.leaf[node];
    if (leaf >= 0) {
      const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
      for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
        const int64_t item = items[slot];
        if (item < 0) continue;
        if (tests == std::numeric_limits<int32_t>::max()) return false;
        ++tests;
        const int32_t* face = soup.faces + 3 * item;
        const double* v0 = soup.vertices + 3 * static_cast<int64_t>(face[0]);
        const double* v1 = soup.vertices + 3 * static_cast<int64_t>(face[1]);
        const double* v2 = soup.vertices + 3 * static_cast<int64_t>(face[2]);
        double e1[3], e2[3], rel[3], p[3], q[3];
        subtract3(v1, v0, e1);
        subtract3(v2, v0, e2);
        subtract3(origin, v0, rel);
        cross3(u_dir, e2, p);
        const double det = dot3(e1, p);
        const double det_scale = std::sqrt(dot3(e1, e1) * dot3(e2, e2));
        if (!(std::abs(det) > config.determinant_tolerance * det_scale)) continue;
        const double u = dot3(rel, p) / det;
        cross3(rel, e1, q);
        const double v = dot3(u_dir, q) / det;
        const double dist = dot3(e2, q) / det;
        if (!(u >= -config.barycentric_tolerance && v >= -config.barycentric_tolerance &&
              u + v <= 1.0 + config.barycentric_tolerance && dist > config.forward_tolerance &&
              dist <= max_distance && std::isfinite(dist))) {
          continue;
        }
        const int32_t tri = static_cast<int32_t>(item);
        const int32_t ent = entity_ids != nullptr ? entity_ids[item] : tri;
        merge_ray_hit(dist, tri, ent, u, v, tie_anchor, config.tie_tolerance, best);
        if (config.any_hit) return true;
      }
      continue;
    }

    const int64_t left = tree.left[node];
    const int64_t right = tree.right[node];
    double left_near = 0.0;
    double right_near = 0.0;
    const bool left_hit =
        ray_box_hit(origin, u_dir, tree.node_min + 3 * left, tree.node_max + 3 * left, search_limit,
                    config.tie_tolerance, left_near);
    const bool right_hit =
        ray_box_hit(origin, u_dir, tree.node_min + 3 * right, tree.node_max + 3 * right,
                    search_limit, config.tie_tolerance, right_near);
    const auto push_count = static_cast<std::size_t>(left_hit) + right_hit;
    if (stack.size() + push_count > stack_cap) return false;
    if (left_near <= right_near) {
      if (right_hit) stack.push_back(right);
      if (left_hit) stack.push_back(left);
    } else {
      if (left_hit) stack.push_back(left);
      if (right_hit) stack.push_back(right);
    }
  }
  return stack.empty();
}

void ray_intersect_one(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                       const int32_t* entity_ids, const double* origin, const double* direction,
                       double max_distance, const RayQueryConfig& config,
                       std::vector<int64_t>& stack, int64_t query, const RayOutput& output) {
  double* point_out = output.points + 3 * query;
  double* bary_out = output.barycentric + 3 * query;
  double* normal_out = output.normals + 3 * query;

  const auto write_failure = [&](int32_t status, int32_t tie_count, int32_t steps, int32_t tests) {
    output.triangles[query] = -1;
    output.entity_ids[query] = -1;
    output.distances[query] = 0.0;
    std::copy(origin, origin + 3, point_out);
    std::fill(bary_out, bary_out + 3, 0.0);
    std::fill(normal_out, normal_out + 3, 0.0);
    output.front_facing[query] = 0;
    output.tie_count[query] = tie_count;
    output.uniqueness_margin[query] = 0.0;
    output.traversal_steps[query] = steps;
    output.triangle_tests[query] = tests;
    output.status[query] = status;
  };

  const bool max_d_valid =
      std::isfinite(max_distance) || (std::isinf(max_distance) && max_distance > 0.0);
  const bool finite = std::isfinite(origin[0]) && std::isfinite(origin[1]) &&
                      std::isfinite(origin[2]) && std::isfinite(direction[0]) &&
                      std::isfinite(direction[1]) && std::isfinite(direction[2]) && max_d_valid;
  if (!finite) {
    write_failure(PHX_MC_RAY_NONFINITE_INPUT, 0, 0, 0);
    return;
  }
  const double scale =
      std::max({std::abs(direction[0]), std::abs(direction[1]), std::abs(direction[2])});
  if (scale == 0.0) {
    write_failure(PHX_MC_RAY_DEGENERATE_DIRECTION, 0, 0, 0);
    return;
  }
  const double scaled[3] = {direction[0] / scale, direction[1] / scale, direction[2] / scale};
  const double dir_norm = std::sqrt(dot3(scaled, scaled));
  const double u_dir[3] = {scaled[0] / dir_norm, scaled[1] / dir_norm, scaled[2] / dir_norm};
  if (max_distance <= config.forward_tolerance || tree.item_count == 0) {
    write_failure(PHX_MC_RAY_MISS, 0, 0, 0);
    return;
  }

  constexpr int64_t max_steps = std::numeric_limits<int32_t>::max();
  const int64_t passes = !config.any_hit && config.tie_tolerance > 0.0 ? 2 : 1;
  const auto automatic_steps = std::min(max_steps, passes * std::min(tree.node_count, max_steps));
  const int32_t step_limit = config.max_traversal_steps > 0 ? config.max_traversal_steps
                                                            : static_cast<int32_t>(automatic_steps);
  RayCandidate best;
  int32_t steps = 0;
  int32_t tests = 0;
  bool complete = traverse_ray_pass(tree, soup, entity_ids, origin, u_dir, max_distance, config,
                                    step_limit, kInfinity, stack, best, steps, tests);
  if (complete && !config.any_hit && config.tie_tolerance > 0.0 &&
      in_ray_tie_band(best.second_distance, best.nearest, config.tie_tolerance)) {
    const double anchor = best.nearest;
    best = {};
    complete = traverse_ray_pass(tree, soup, entity_ids, origin, u_dir, max_distance, config,
                                 step_limit, anchor, stack, best, steps, tests);
  }

  if (!complete) {
    write_failure(PHX_MC_RAY_TRAVERSAL_CAPACITY_EXHAUSTED, 0, steps, tests);
    return;
  }
  if (best.ambiguous) {
    write_failure(PHX_MC_RAY_AMBIGUOUS_HIT, best.tie_count, steps, tests);
    return;
  }
  if (!std::isfinite(best.distance) || best.triangle < 0) {
    write_failure(PHX_MC_RAY_MISS, 0, steps, tests);
    return;
  }

  const int32_t* face = soup.faces + 3 * static_cast<int64_t>(best.triangle);
  const double* v0 = soup.vertices + 3 * static_cast<int64_t>(face[0]);
  const double* v1 = soup.vertices + 3 * static_cast<int64_t>(face[1]);
  const double* v2 = soup.vertices + 3 * static_cast<int64_t>(face[2]);
  double e1[3], e2[3], area_vec[3];
  subtract3(v1, v0, e1);
  subtract3(v2, v0, e2);
  cross3(e1, e2, area_vec);
  const double area_norm = std::sqrt(dot3(area_vec, area_vec));
  if (!(area_norm > 0.0 && std::isfinite(area_norm))) {
    write_failure(PHX_MC_RAY_INVALID_GEOMETRY, best.tie_count, steps, tests);
    return;
  }
  const double unit_n[3] = {area_vec[0] / area_norm, area_vec[1] / area_norm,
                            area_vec[2] / area_norm};

  output.triangles[query] = best.triangle;
  output.entity_ids[query] = best.entity;
  output.distances[query] = best.distance;
  for (int axis = 0; axis < 3; ++axis) {
    point_out[axis] = origin[axis] + best.distance * u_dir[axis];
    bary_out[axis] = best.barycentric[axis];
    normal_out[axis] = unit_n[axis];
  }
  output.front_facing[query] = dot3(u_dir, unit_n) < 0.0 ? uint8_t{1} : uint8_t{0};
  output.tie_count[query] = best.tie_count;
  output.uniqueness_margin[query] =
      std::isfinite(best.second_distance) ? (best.second_distance - best.distance) : kInfinity;
  output.traversal_steps[query] = steps;
  output.triangle_tests[query] = tests;
  output.status[query] = PHX_MC_RAY_SUCCESS;
}

}  // namespace

int32_t triangle_ray_intersect(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                               const int32_t* entity_ids, int64_t count, const double* origins,
                               const double* directions, const double* max_distances,
                               const RayQueryConfig& config, const RayOutput& output,
                               int32_t parallelism) {
  return query_chunks(origins, count, parallelism, [&](std::span<const int64_t> queries) {
    std::vector<int64_t> stack;
    stack.reserve(
        static_cast<std::size_t>(std::min<int64_t>(tree.node_count, config.stack_capacity)));
    for (const int64_t query : queries) {
      const double max_d = max_distances != nullptr ? max_distances[query] : kInfinity;
      ray_intersect_one(tree, soup, entity_ids, origins + 3 * query, directions + 3 * query, max_d,
                        config, stack, query, output);
    }
  });
}

namespace {

// ------------------------------------------------ Point-cloud kNN over BVH

struct RankedPoint {
  double squared;
  int64_t item;
};

class NearestPointList {
 public:
  explicit NearestPointList(int32_t k) : k_(static_cast<std::size_t>(k)) {
    ranked_.reserve(k_ + 1);
  }

  void reset() noexcept { ranked_.clear(); }

  double worst() const noexcept { return ranked_.size() < k_ ? kInfinity : ranked_.back().squared; }

  void offer(double squared, int64_t item) {
    if (ranked_.size() == k_) {
      const RankedPoint& last = ranked_.back();
      if (!(squared < last.squared || (squared == last.squared && item < last.item))) {
        return;
      }
      ranked_.pop_back();
    }
    auto position = ranked_.end();
    while (position != ranked_.begin()) {
      const RankedPoint& before = *(position - 1);
      if (before.squared < squared || (before.squared == squared && before.item < item)) {
        break;
      }
      --position;
    }
    ranked_.insert(position, RankedPoint{squared, item});
  }

  const std::vector<RankedPoint>& ranked() const noexcept { return ranked_; }

 private:
  std::size_t k_;
  std::vector<RankedPoint> ranked_;
};

void nearest_points_one(const phx_mc_bvh_tree_view& tree, const double* points, const double* query,
                        int64_t query_index, bool exclude_self, NearestPointList& list,
                        std::vector<Pending>& stack) {
  list.reset();
  if (!(std::isfinite(query[0]) && std::isfinite(query[1]) && std::isfinite(query[2])) ||
      tree.item_count == 0) {
    return;
  }
  stack.clear();
  stack.push_back({0, box_distance(query, tree.node_min, tree.node_max)});
  while (!stack.empty()) {
    const Pending pending = stack.back();
    stack.pop_back();
    if (!(pending.bound <= list.worst())) continue;
    const int64_t node = pending.node;
    const int64_t leaf = tree.leaf[node];
    if (leaf < 0) {
      const int64_t left = tree.left[node];
      const int64_t right = tree.right[node];
      const double left_bound =
          box_distance(query, tree.node_min + 3 * left, tree.node_max + 3 * left);
      const double right_bound =
          box_distance(query, tree.node_min + 3 * right, tree.node_max + 3 * right);
      if (left_bound <= right_bound) {
        stack.push_back({right, right_bound});
        stack.push_back({left, left_bound});
      } else {
        stack.push_back({left, left_bound});
        stack.push_back({right, right_bound});
      }
      continue;
    }
    const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
    for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
      const int64_t item = items[slot];
      if (item < 0) continue;
      if (exclude_self && item == query_index) continue;
      const double d2 = squared_distance3(query, points + 3 * item);
      if (!std::isfinite(d2)) continue;
      if (d2 <= list.worst()) {
        list.offer(d2, item);
      }
    }
  }
}

// ------------------------------------------------ Exact Polyhedral Locator

inline Dyadic dyadic_abs(const Dyadic& v) { return v.sign() < 0 ? -v : v; }

inline int dyadic_orient2d(const double a[2], const double b[2], const double c[2]) {
  const Dyadic bx = Dyadic(b[0]) - Dyadic(a[0]);
  const Dyadic by = Dyadic(b[1]) - Dyadic(a[1]);
  const Dyadic cx = Dyadic(c[0]) - Dyadic(a[0]);
  const Dyadic cy = Dyadic(c[1]) - Dyadic(a[1]);
  return (bx * cy - by * cx).sign();
}

inline int dyadic_orient3d(const double a[3], const double b[3], const double c[3],
                           const double d[3]) {
  const Dyadic u[3] = {Dyadic(b[0]) - Dyadic(a[0]), Dyadic(b[1]) - Dyadic(a[1]),
                       Dyadic(b[2]) - Dyadic(a[2])};
  const Dyadic v[3] = {Dyadic(c[0]) - Dyadic(a[0]), Dyadic(c[1]) - Dyadic(a[1]),
                       Dyadic(c[2]) - Dyadic(a[2])};
  const Dyadic w[3] = {Dyadic(d[0]) - Dyadic(a[0]), Dyadic(d[1]) - Dyadic(a[1]),
                       Dyadic(d[2]) - Dyadic(a[2])};
  return exact::det3(u, v, w).sign();
}

inline int exact_orient2d_dispatch(const double a[2], const double b[2], const double c[2],
                                   bool fast_domain) {
  return fast_domain ? phx::mc::orient2d_filtered(a, b, c) : dyadic_orient2d(a, b, c);
}

inline int exact_orient3d_dispatch(const double a[3], const double b[3], const double c[3],
                                   const double d[3], bool fast_domain) {
  return fast_domain ? phx::mc::orient3d_filtered(a, b, c, d) : dyadic_orient3d(a, b, c, d);
}

// Symbolic perturbation of the 2D YZ edge test matching _polyhedral_locator.py:_perturbed_side.
inline int perturbed_side_2d(const double first[2], const double second[2], const double point[2],
                             bool fast_domain) {
  const int exact = exact_orient2d_dispatch(first, second, point, fast_domain);
  if (exact != 0) return exact;
  if (second[1] != first[1]) {
    return first[1] > second[1] ? 1 : -1;
  }
  if (second[0] != first[0]) {
    return second[0] > first[0] ? 1 : -1;
  }
  return 0;
}

bool cell_contains_polyhedral(const PolyhedralLocator& locator, int64_t cell_index,
                              const double* point, bool fast_domain, bool& touching_out) {
  const double* verts = locator.vertices.data();
  const int64_t begin = locator.cell_tri_offsets[static_cast<std::size_t>(cell_index)];
  const int64_t end = locator.cell_tri_offsets[static_cast<std::size_t>(cell_index + 1)];
  const double pyz[2] = {point[1], point[2]};
  int64_t crossings = 0;
  touching_out = false;
  for (int64_t t_idx = begin; t_idx < end; ++t_idx) {
    const PolyhedralTriangle& tri = locator.triangles[static_cast<std::size_t>(t_idx)];
    if (point[0] > tri.max_x || point[1] < tri.min_y || point[1] > tri.max_y ||
        point[2] < tri.min_z || point[2] > tri.max_z) {
      continue;
    }
    const double* a = verts + 3 * static_cast<int64_t>(tri.v0);
    const double* b = verts + 3 * static_cast<int64_t>(tri.v1);
    const double* c = verts + 3 * static_cast<int64_t>(tri.v2);
    const int volume = exact_orient3d_dispatch(a, b, c, point, fast_domain);
    if (volume == 0) {
      const double p2[2] = {point[tri.keep0], point[tri.keep1]};
      const double a2[2] = {a[tri.keep0], a[tri.keep1]};
      const double b2[2] = {b[tri.keep0], b[tri.keep1]};
      const double c2[2] = {c[tri.keep0], c[tri.keep1]};
      const int orient = static_cast<int>(tri.orient_keep);
      if (orient * exact_orient2d_dispatch(a2, b2, p2, fast_domain) >= 0 &&
          orient * exact_orient2d_dispatch(b2, c2, p2, fast_domain) >= 0 &&
          orient * exact_orient2d_dispatch(c2, a2, p2, fast_domain) >= 0) {
        touching_out = true;
        return true;
      }
      continue;
    }
    if (tri.orient_yz != 0 && volume == -static_cast<int>(tri.orient_yz)) {
      const double ayz[2] = {a[1], a[2]};
      const double byz[2] = {b[1], b[2]};
      const double cyz[2] = {c[1], c[2]};
      const int s0 = perturbed_side_2d(ayz, byz, pyz, fast_domain);
      if (s0 != 0) {
        const int s1 = perturbed_side_2d(byz, cyz, pyz, fast_domain);
        if (s1 == s0) {
          const int s2 = perturbed_side_2d(cyz, ayz, pyz, fast_domain);
          if (s2 == s0) {
            ++crossings;
          }
        }
      }
    }
  }
  return (crossings & 1) != 0;
}

// ------------------------------------------------ Exact Triangle Distance Bounds

using WideDist = phx::mc::WideInt<40>;  // 2560-bit signed two's complement

template <std::size_t N>
int64_t wide_bit_length(const phx::mc::WideInt<N>& value) noexcept {
  for (std::size_t idx = N; idx-- > 0;) {
    if (value.limb[idx] != 0) {
      return static_cast<int64_t>(idx * 64 +
                                  static_cast<std::size_t>(64 - std::countl_zero(value.limb[idx])));
    }
  }
  return 0;
}

template <std::size_t N>
int64_t wide_strip_trailing_zeros(phx::mc::WideInt<N>& value) noexcept {
  int64_t tz = 0;
  std::size_t first_nz = N;
  for (std::size_t idx = 0; idx < N; ++idx) {
    if (value.limb[idx] != 0) {
      tz += static_cast<int64_t>(std::countr_zero(value.limb[idx]));
      first_nz = idx;
      break;
    }
    tz += 64;
  }
  if (first_nz == N || tz == 0) return 0;
  const std::size_t word_shift = static_cast<std::size_t>(tz / 64);
  const int bit_shift = static_cast<int>(tz % 64);
  for (std::size_t dst = 0; dst < N; ++dst) {
    const std::size_t src = dst + word_shift;
    uint64_t lo = src < N ? (value.limb[src] >> bit_shift) : 0u;
    if (bit_shift != 0 && src + 1 < N) {
      lo |= value.limb[src + 1] << (64 - bit_shift);
    }
    value.limb[dst] = lo;
  }
  return tz;
}

template <std::size_t N>
double wide_top64(const phx::mc::WideInt<N>& value, int64_t& shift_out) noexcept {
  const int64_t bits = wide_bit_length(value);
  if (bits == 0) {
    shift_out = 0;
    return 0.0;
  }
  const int64_t start = std::max<int64_t>(0, bits - 64);
  shift_out = start;
  const std::size_t word = static_cast<std::size_t>(start / 64);
  const int offset = static_cast<int>(start % 64);
  uint64_t top = value.limb[word] >> offset;
  if (offset != 0 && word + 1 < N) {
    top |= value.limb[word + 1] << (64 - offset);
  }
  return static_cast<double>(top);
}

// Exact comparison of positive A * 2^s vs positive B; never overflows for any |s|.
template <std::size_t N>
int compare_shifted_positive(const phx::mc::WideInt<N>& a, int64_t s,
                             const phx::mc::WideInt<N>& b) noexcept {
  const int64_t la = wide_bit_length(a);
  const int64_t lb = wide_bit_length(b);
  if (la == 0 && lb == 0) return 0;
  if (la == 0) return -1;
  if (lb == 0) return 1;
  if (s > lb - la) return 1;
  if (s < lb - la) return -1;
  if (s >= 0) {
    phx::mc::WideInt<N> shifted{};
    (void)phx::mc::checked_shift_left(a, static_cast<int>(s), shifted);
    return phx::mc::compare(shifted, b);
  }
  phx::mc::WideInt<N> shifted{};
  (void)phx::mc::checked_shift_left(b, static_cast<int>(-s), shifted);
  return phx::mc::compare(a, shifted);
}

inline bool wide_sub(const WideDist& a, const WideDist& b, WideDist& out) noexcept {
  const WideDist neg_b = phx::mc::wrapping_negate(b);
  // Reject -2^(64N-1), whose negation wraps back to negative.
  if (b.negative() && neg_b.negative()) return false;
  return phx::mc::checked_add(a, neg_b, out);
}

inline bool wide_sub3(const WideDist a[3], const WideDist b[3], WideDist out[3]) noexcept {
  return wide_sub(a[0], b[0], out[0]) && wide_sub(a[1], b[1], out[1]) &&
         wide_sub(a[2], b[2], out[2]);
}

inline bool wide_dot3(const WideDist a[3], const WideDist b[3], WideDist& out) noexcept {
  WideDist p0{}, p1{}, p2{}, s0{};
  return phx::mc::checked_multiply(a[0], b[0], p0) && phx::mc::checked_multiply(a[1], b[1], p1) &&
         phx::mc::checked_multiply(a[2], b[2], p2) && phx::mc::checked_add(p0, p1, s0) &&
         phx::mc::checked_add(s0, p2, out);
}

inline bool wide_cross3(const WideDist a[3], const WideDist b[3], WideDist out[3]) noexcept {
  WideDist t0{}, t1{};
  if (!phx::mc::checked_multiply(a[1], b[2], t0) || !phx::mc::checked_multiply(a[2], b[1], t1) ||
      !wide_sub(t0, t1, out[0])) {
    return false;
  }
  if (!phx::mc::checked_multiply(a[2], b[0], t0) || !phx::mc::checked_multiply(a[0], b[2], t1) ||
      !wide_sub(t0, t1, out[1])) {
    return false;
  }
  if (!phx::mc::checked_multiply(a[0], b[1], t0) || !phx::mc::checked_multiply(a[1], b[0], t1) ||
      !wide_sub(t0, t1, out[2])) {
    return false;
  }
  return true;
}

struct DyadicScalar {
  int64_t sig;
  int64_t exp;
};

inline DyadicScalar split_binary64(double x) noexcept {
  if (x == 0.0) return {0, 0};
  int e = 0;
  const double frac = std::frexp(x, &e);
  const auto mag = static_cast<uint64_t>(std::ldexp(std::fabs(frac), 53));
  const int tz = std::countr_zero(mag);
  const uint64_t odd = mag >> tz;
  const int64_t sig = frac < 0.0 ? -static_cast<int64_t>(odd) : static_cast<int64_t>(odd);
  return {sig, static_cast<int64_t>(e) - 53 + tz};
}

struct ExactSqDist {
  WideDist num{};
  WideDist den{};
  int64_t exp2 = 0;
};

bool exact_point_triangle_dist_sq(const double* query_vals, bool is_centroid, const double* a_in,
                                  const double* b_in, const double* c_in,
                                  ExactSqDist& out) noexcept {
  const int q_count = is_centroid ? 9 : 3;
  const int64_t denom_q = is_centroid ? 3 : 1;
  DyadicScalar q_parts[9]{};
  DyadicScalar tri_parts[9]{};
  bool any_nonzero = false;
  int64_t min_exp = std::numeric_limits<int64_t>::max();
  for (int i = 0; i < q_count; ++i) {
    q_parts[i] = split_binary64(query_vals[i]);
    if (q_parts[i].sig != 0) {
      any_nonzero = true;
      min_exp = std::min(min_exp, q_parts[i].exp);
    }
  }
  const double* tri_ptrs[3] = {a_in, b_in, c_in};
  for (int v = 0; v < 3; ++v) {
    for (int axis = 0; axis < 3; ++axis) {
      const int slot = 3 * v + axis;
      tri_parts[slot] = split_binary64(tri_ptrs[v][axis]);
      if (tri_parts[slot].sig != 0) {
        any_nonzero = true;
        min_exp = std::min(min_exp, tri_parts[slot].exp);
      }
    }
  }
  if (!any_nonzero) {
    out.num = WideDist{};
    out.den = WideDist::from_int64(1);
    out.exp2 = 0;
    return true;
  }

  auto lift = [&](DyadicScalar ds, int64_t scale, WideDist& dst) noexcept -> bool {
    if (ds.sig == 0) {
      dst = WideDist{};
      return true;
    }
    const int64_t shift = ds.exp - min_exp;
    if (shift < 0 || shift > 180) return false;
    WideDist base{};
    if (!phx::mc::checked_multiply(WideDist::from_int64(ds.sig), WideDist::from_int64(scale),
                                   base)) {
      return false;
    }
    return phx::mc::checked_shift_left(base, static_cast<int>(shift), dst);
  };

  WideDist q_vec[3]{};
  WideDist a_vec[3]{};
  WideDist b_vec[3]{};
  WideDist c_vec[3]{};
  for (int axis = 0; axis < 3; ++axis) {
    if (is_centroid) {
      WideDist p0{}, p1{}, p2{}, sum01{};
      if (!lift(q_parts[axis], 1, p0) || !lift(q_parts[3 + axis], 1, p1) ||
          !lift(q_parts[6 + axis], 1, p2) || !phx::mc::checked_add(p0, p1, sum01) ||
          !phx::mc::checked_add(sum01, p2, q_vec[axis])) {
        return false;
      }
    } else if (!lift(q_parts[axis], 1, q_vec[axis])) {
      return false;
    }
    if (!lift(tri_parts[axis], denom_q, a_vec[axis]) ||
        !lift(tri_parts[3 + axis], denom_q, b_vec[axis]) ||
        !lift(tri_parts[6 + axis], denom_q, c_vec[axis])) {
      return false;
    }
  }

  const WideDist denom_q_sq = WideDist::from_int64(denom_q * denom_q);
  WideDist ab[3]{}, ac[3]{}, normal[3]{}, normal_sq{};
  if (!wide_sub3(b_vec, a_vec, ab) || !wide_sub3(c_vec, a_vec, ac) ||
      !wide_cross3(ab, ac, normal) || !wide_dot3(normal, normal, normal_sq)) {
    return false;
  }

  if (!normal_sq.zero()) {
    WideDist qa[3]{}, qb[3]{}, qc[3]{}, bc[3]{}, ca[3]{};
    WideDist cr0[3]{}, cr1[3]{}, cr2[3]{};
    WideDist d0{}, d1{}, d2{};
    if (!wide_sub3(q_vec, a_vec, qa) || !wide_sub3(q_vec, b_vec, qb) ||
        !wide_sub3(q_vec, c_vec, qc) || !wide_sub3(c_vec, b_vec, bc) ||
        !wide_sub3(a_vec, c_vec, ca) || !wide_cross3(ab, qa, cr0) || !wide_cross3(bc, qb, cr1) ||
        !wide_cross3(ca, qc, cr2) || !wide_dot3(cr0, normal, d0) || !wide_dot3(cr1, normal, d1) ||
        !wide_dot3(cr2, normal, d2)) {
      return false;
    }
    if (!d0.negative() && !d1.negative() && !d2.negative()) {
      WideDist height{};
      if (!wide_dot3(qa, normal, height) || !phx::mc::checked_multiply(height, height, out.num) ||
          !phx::mc::checked_multiply(normal_sq, denom_q_sq, out.den)) {
        return false;
      }
      out.exp2 = 2 * min_exp;
      if (!out.num.zero()) {
        out.exp2 += wide_strip_trailing_zeros(out.num) - wide_strip_trailing_zeros(out.den);
      } else {
        out.den = WideDist::from_int64(1);
        out.exp2 = 0;
      }
      return true;
    }
  }

  const WideDist* corners[3] = {a_vec, b_vec, c_vec};
  bool have_best = false;
  WideDist best_num{};
  WideDist best_den = WideDist::from_int64(1);
  for (int edge_idx = 0; edge_idx < 3; ++edge_idx) {
    const WideDist* s_pt = corners[edge_idx];
    const WideDist* e_pt = corners[(edge_idx + 1) % 3];
    WideDist edge[3]{}, delta[3]{}, edge_sq{};
    if (!wide_sub3(e_pt, s_pt, edge) || !wide_sub3(q_vec, s_pt, delta) ||
        !wide_dot3(edge, edge, edge_sq)) {
      return false;
    }
    WideDist cand_num{};
    WideDist cand_den = WideDist::from_int64(1);
    if (edge_sq.zero()) {
      if (!wide_dot3(delta, delta, cand_num)) return false;
    } else {
      WideDist proj{};
      if (!wide_dot3(delta, edge, proj)) return false;
      if (proj.negative() || proj.zero()) {
        if (!wide_dot3(delta, delta, cand_num)) return false;
      } else if (phx::mc::compare(proj, edge_sq) >= 0) {
        WideDist diff[3]{};
        if (!wide_sub3(q_vec, e_pt, diff) || !wide_dot3(diff, diff, cand_num)) return false;
      } else {
        WideDist d_sq{}, p_sq{}, prod{};
        if (!wide_dot3(delta, delta, d_sq) || !phx::mc::checked_multiply(proj, proj, p_sq) ||
            !phx::mc::checked_multiply(d_sq, edge_sq, prod) || !wide_sub(prod, p_sq, cand_num)) {
          return false;
        }
        cand_den = edge_sq;
      }
    }
    if (!have_best) {
      best_num = cand_num;
      best_den = cand_den;
      have_best = true;
    } else {
      WideDist lhs{}, rhs{};
      if (!phx::mc::checked_multiply(cand_num, best_den, lhs) ||
          !phx::mc::checked_multiply(best_num, cand_den, rhs)) {
        return false;
      }
      if (phx::mc::compare(lhs, rhs) < 0) {
        best_num = cand_num;
        best_den = cand_den;
      }
    }
  }
  out.num = best_num;
  if (!phx::mc::checked_multiply(best_den, denom_q_sq, out.den)) return false;
  out.exp2 = 2 * min_exp;
  if (!out.num.zero()) {
    out.exp2 += wide_strip_trailing_zeros(out.num) - wide_strip_trailing_zeros(out.den);
  } else {
    out.den = WideDist::from_int64(1);
    out.exp2 = 0;
  }
  return true;
}

bool compare_exact_sq_dist(const ExactSqDist& a, const ExactSqDist& b, int& cmp_out) noexcept {
  if (a.num.zero() && b.num.zero()) {
    cmp_out = 0;
    return true;
  }
  if (a.num.zero()) {
    cmp_out = -1;
    return true;
  }
  if (b.num.zero()) {
    cmp_out = 1;
    return true;
  }
  WideDist lhs{}, rhs{};
  if (!phx::mc::checked_multiply(a.num, b.den, lhs) ||
      !phx::mc::checked_multiply(b.num, a.den, rhs)) {
    return false;
  }
  cmp_out = compare_shifted_positive(lhs, a.exp2 - b.exp2, rhs);
  return true;
}

bool compare_double_sq_vs_exact(double r, const ExactSqDist& sq, int& cmp_out) noexcept {
  if (r == 0.0) {
    cmp_out = sq.num.zero() ? 0 : -1;
    return true;
  }
  const DyadicScalar ds = split_binary64(r);
  const auto m = static_cast<uint64_t>(ds.sig < 0 ? -ds.sig : ds.sig);
  WideDist m2{}, lhs{};
  if (!phx::mc::checked_multiply(WideDist::from_uint64(m), WideDist::from_uint64(m), m2) ||
      !phx::mc::checked_multiply(m2, sq.den, lhs)) {
    return false;
  }
  cmp_out = compare_shifted_positive(lhs, 2 * ds.exp - sq.exp2, sq.num);
  return true;
}

bool certify_sqrt_bounds(const ExactSqDist& sq, double& out_lo, double& out_hi) noexcept {
  if (sq.num.zero()) {
    out_lo = 0.0;
    out_hi = 0.0;
    return true;
  }
  int64_t s_num = 0;
  int64_t s_den = 0;
  const double raw_num = wide_top64(sq.num, s_num);
  const double raw_den = wide_top64(sq.den, s_den);
  int e_num = 0;
  int e_den = 0;
  const double f_num = std::frexp(raw_num, &e_num);
  const double f_den = std::frexp(raw_den, &e_den);
  const int64_t total_exp =
      sq.exp2 + s_num - s_den + static_cast<int64_t>(e_num) - static_cast<int64_t>(e_den);
  const int64_t half = total_exp >= 0 ? (total_exp / 2) : ((total_exp - 1) / 2);
  const int rem = static_cast<int>(total_exp - 2 * half);
  const double root_mant = std::sqrt(std::ldexp(f_num / f_den, rem));

  double lo = 0.0;
  if (half > 1030) {
    lo = std::numeric_limits<double>::max();
  } else if (half < -1080) {
    lo = geometry::next_up(0.0);
  } else {
    lo = std::ldexp(root_mant, static_cast<int>(half));
    if (!std::isfinite(lo)) lo = std::numeric_limits<double>::max();
    if (lo == 0.0) lo = geometry::next_up(0.0);
  }

  int cmp = 0;
  while (lo > 0.0) {
    if (!compare_double_sq_vs_exact(lo, sq, cmp)) return false;
    if (cmp <= 0) break;
    lo = std::max(0.0, geometry::next_down(lo));
  }
  while (lo < std::numeric_limits<double>::max()) {
    const double nxt = geometry::next_up(lo);
    if (!compare_double_sq_vs_exact(nxt, sq, cmp)) return false;
    if (cmp > 0) break;
    lo = nxt;
  }
  if (!compare_double_sq_vs_exact(lo, sq, cmp)) return false;
  double hi = (cmp == 0) ? lo : geometry::next_up(lo);
  while (std::isfinite(hi)) {
    if (!compare_double_sq_vs_exact(hi, sq, cmp)) return false;
    if (cmp >= 0) break;
    hi = geometry::next_up(hi);
  }
  out_lo = lo;
  out_hi = hi;
  return true;
}

inline double aabb_dist_lower_directed(const double* box_min, const double* box_max,
                                       const double q_lo[3], const double q_hi[3]) noexcept {
  double total = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double d1 = box_min[axis] > q_hi[axis]
                          ? std::max(0.0, geometry::next_down(box_min[axis] - q_hi[axis]))
                          : 0.0;
    const double d2 = q_lo[axis] > box_max[axis]
                          ? std::max(0.0, geometry::next_down(q_lo[axis] - box_max[axis]))
                          : 0.0;
    const double gap = std::max(d1, d2);
    if (gap == 0.0) continue;
    const double sq = std::max(0.0, geometry::next_down(gap * gap));
    if (sq == 0.0) continue;
    const double sum = total + sq;
    total = total == 0.0 ? sum : std::max(0.0, geometry::next_down(sum));
  }
  return total > 0.0 ? std::max(0.0, geometry::next_down(std::sqrt(total))) : 0.0;
}

void exact_dist_query_one(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                          bool is_centroid, const double* query_vals, int32_t hint_face,
                          bool has_cutoff, double cutoff_val, double& out_lo, double& out_hi,
                          int32_t& out_face, int32_t& out_status) {
  const int q_count = is_centroid ? 9 : 3;
  for (int i = 0; i < q_count; ++i) {
    if (!std::isfinite(query_vals[i])) {
      out_lo = kQuietNaN;
      out_hi = kQuietNaN;
      out_face = -1;
      out_status = PHX_MC_NONFINITE_INPUT;
      return;
    }
  }
  if (tree.item_count == 0) {
    out_lo = kInfinity;
    out_hi = kInfinity;
    out_face = -1;
    out_status = PHX_MC_OK;
    return;
  }

  double q_lo[3];
  double q_hi[3];
  if (is_centroid) {
    const Dyadic three(3.0);
    for (int axis = 0; axis < 3; ++axis) {
      const Dyadic sum =
          Dyadic(query_vals[axis]) + Dyadic(query_vals[3 + axis]) + Dyadic(query_vals[6 + axis]);
      const exact::QuotientBounds qb = exact::directed_quotient_bounds(sum, three);
      q_lo[axis] = qb.lower;
      q_hi[axis] = qb.upper;
    }
  } else {
    for (int axis = 0; axis < 3; ++axis) {
      q_lo[axis] = query_vals[axis];
      q_hi[axis] = query_vals[axis];
    }
  }

  auto face_corners = [&](int64_t item, const double*& a, const double*& b, const double*& c) {
    const int32_t* f = soup.faces + 3 * item;
    a = soup.vertices + 3 * static_cast<int64_t>(f[0]);
    b = soup.vertices + 3 * static_cast<int64_t>(f[1]);
    c = soup.vertices + 3 * static_cast<int64_t>(f[2]);
  };

  bool have_best = false;
  ExactSqDist best_sq{};
  int32_t best_face = -1;
  double best_lo = kInfinity;
  double best_hi = kInfinity;

  if (hint_face >= 0 && static_cast<int64_t>(hint_face) < tree.item_count) {
    const double* a = nullptr;
    const double* b = nullptr;
    const double* c = nullptr;
    face_corners(static_cast<int64_t>(hint_face), a, b, c);
    if (!exact_point_triangle_dist_sq(query_vals, is_centroid, a, b, c, best_sq) ||
        !certify_sqrt_bounds(best_sq, best_lo, best_hi)) {
      out_lo = kQuietNaN;
      out_hi = kQuietNaN;
      out_face = -1;
      out_status = PHX_MC_RANGE_ERROR;
      return;
    }
    have_best = true;
    best_face = hint_face;
    if (best_sq.num.zero() || (has_cutoff && best_lo <= cutoff_val)) {
      out_lo = 0.0;
      out_hi = best_hi;
      out_face = best_face;
      out_status = PHX_MC_OK;
      return;
    }
  }

  struct HeapEntry {
    double lower;
    int64_t node;
    bool operator>(const HeapEntry& other) const noexcept {
      return lower > other.lower || (lower == other.lower && node > other.node);
    }
  };
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> heap;
  const double root_lower = aabb_dist_lower_directed(tree.node_min, tree.node_max, q_lo, q_hi);
  if (root_lower <= best_hi) {
    heap.push({root_lower, 0});
  }

  std::vector<std::pair<double, int64_t>> leaf_candidates;
  while (!heap.empty()) {
    const HeapEntry top = heap.top();
    heap.pop();
    if (top.lower > best_hi) break;
    const int64_t leaf = tree.leaf[top.node];
    if (leaf >= 0) {
      leaf_candidates.clear();
      const int64_t* items = tree.leaf_items + leaf * tree.leaf_width;
      for (int64_t slot = 0; slot < tree.leaf_width; ++slot) {
        const int64_t item = items[slot];
        if (item < 0) continue;
        if (item == static_cast<int64_t>(hint_face)) continue;
        const double item_lo = aabb_dist_lower_directed(tree.item_min + 3 * item,
                                                        tree.item_max + 3 * item, q_lo, q_hi);
        if (item_lo <= best_hi) {
          leaf_candidates.emplace_back(item_lo, item);
        }
      }
      std::sort(leaf_candidates.begin(), leaf_candidates.end());
      for (const auto& [item_lo, item] : leaf_candidates) {
        if (item_lo > best_hi) break;
        const double* a = nullptr;
        const double* b = nullptr;
        const double* c = nullptr;
        face_corners(item, a, b, c);
        ExactSqDist cand_sq{};
        if (!exact_point_triangle_dist_sq(query_vals, is_centroid, a, b, c, cand_sq)) {
          out_lo = kQuietNaN;
          out_hi = kQuietNaN;
          out_face = -1;
          out_status = PHX_MC_RANGE_ERROR;
          return;
        }
        bool better = !have_best;
        if (!better) {
          int cmp = 0;
          if (!compare_exact_sq_dist(cand_sq, best_sq, cmp)) {
            out_lo = kQuietNaN;
            out_hi = kQuietNaN;
            out_face = -1;
            out_status = PHX_MC_RANGE_ERROR;
            return;
          }
          better = (cmp < 0) || (cmp == 0 && static_cast<int32_t>(item) < best_face);
        }
        if (better) {
          best_sq = cand_sq;
          best_face = static_cast<int32_t>(item);
          have_best = true;
          if (!certify_sqrt_bounds(best_sq, best_lo, best_hi)) {
            out_lo = kQuietNaN;
            out_hi = kQuietNaN;
            out_face = -1;
            out_status = PHX_MC_RANGE_ERROR;
            return;
          }
          if (best_sq.num.zero() || (has_cutoff && best_lo <= cutoff_val)) {
            out_lo = 0.0;
            out_hi = best_hi;
            out_face = best_face;
            out_status = PHX_MC_OK;
            return;
          }
        }
      }
    } else {
      const int64_t left = tree.left[top.node];
      const int64_t right = tree.right[top.node];
      const double left_lo =
          aabb_dist_lower_directed(tree.node_min + 3 * left, tree.node_max + 3 * left, q_lo, q_hi);
      const double right_lo = aabb_dist_lower_directed(tree.node_min + 3 * right,
                                                       tree.node_max + 3 * right, q_lo, q_hi);
      if (left_lo <= best_hi) heap.push({left_lo, left});
      if (right_lo <= best_hi) heap.push({right_lo, right});
    }
  }

  out_lo = best_lo;
  out_hi = best_hi;
  out_face = best_face;
  out_status = PHX_MC_OK;
}

// ------------------------------------------------ SBR + Keller Discovery

constexpr double kPiExact = 3.141592653589793238462643383279502884;

uint64_t fnv1a_path_hash(int32_t bounce_count, const std::vector<int32_t>& kinds,
                         const std::vector<int32_t>& faces,
                         const std::vector<int32_t>& edges) noexcept {
  uint64_t h = UINT64_C(14695981039346656037);
  constexpr uint64_t kPrime = UINT64_C(1099511628211);
  auto feed = [&](int64_t token) noexcept {
    const auto val = static_cast<uint64_t>(token);
    for (int shift = 0; shift < 64; shift += 8) {
      h ^= (val >> shift) & UINT64_C(0xFF);
      h *= kPrime;
    }
  };
  feed(static_cast<int64_t>(bounce_count));
  for (int32_t k : kinds)
    feed(static_cast<int64_t>(k));
  for (int32_t f : faces)
    feed(static_cast<int64_t>(f));
  for (int32_t e : edges)
    feed(static_cast<int64_t>(e));
  return h;
}

enum class VisStatus : int32_t {
  kClear = 0,
  kOccluded = 1,
  kUnresolved = 2,
};

VisStatus check_chain_visibility(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                 const int32_t* entity_ids, const RayQueryConfig& any_config,
                                 const double* chain, int32_t vertex_count, double vis_tol,
                                 std::vector<int64_t>& stack, int32_t& unresolved_ray_status) {
  const int32_t seg_count = vertex_count - 1;
  for (int32_t s = 0; s < seg_count; ++s) {
    double delta[3];
    subtract3(chain + 3 * static_cast<int64_t>(s + 1), chain + 3 * static_cast<int64_t>(s), delta);
    const double len = std::sqrt(dot3(delta, delta));
    if (!(len > 2.0 * vis_tol) || !std::isfinite(len)) {
      return VisStatus::kOccluded;
    }
  }

  int32_t tri_out = -1;
  int32_t ent_out = -1;
  double dist_out = 0.0;
  double pt_out[3] = {0.0, 0.0, 0.0};
  double bary_out[3] = {0.0, 0.0, 0.0};
  double norm_out[3] = {0.0, 0.0, 0.0};
  uint8_t front_out = 0;
  int32_t tie_out = 0;
  double margin_out = 0.0;
  int32_t steps_out = 0;
  int32_t tests_out = 0;
  int32_t status_out = 0;
  const RayOutput single_out{
      &tri_out,   &ent_out, &dist_out,   pt_out,     bary_out,   norm_out,
      &front_out, &tie_out, &margin_out, &steps_out, &tests_out, &status_out,
  };

  bool hit_any = false;
  int32_t first_incomplete = 0;
  for (int32_t s = 0; s < seg_count; ++s) {
    const double* start = chain + 3 * static_cast<int64_t>(s);
    const double* end = chain + 3 * static_cast<int64_t>(s + 1);
    double delta[3];
    subtract3(end, start, delta);
    const double len = std::sqrt(dot3(delta, delta));
    const double unit[3] = {delta[0] / len, delta[1] / len, delta[2] / len};
    const double origin[3] = {start[0] + vis_tol * unit[0], start[1] + vis_tol * unit[1],
                              start[2] + vis_tol * unit[2]};
    const double max_d = len - 2.0 * vis_tol;
    ray_intersect_one(tree, soup, entity_ids, origin, unit, max_d, any_config, stack, 0,
                      single_out);
    if (status_out == PHX_MC_RAY_SUCCESS) {
      hit_any = true;
    } else if (status_out != PHX_MC_RAY_MISS && first_incomplete == 0) {
      first_incomplete = status_out;
    }
  }
  if (hit_any) return VisStatus::kOccluded;
  if (first_incomplete != 0) {
    unresolved_ray_status = first_incomplete;
    return VisStatus::kUnresolved;
  }
  return VisStatus::kClear;
}

bool specular_image_chain(const double tx[3], const double rx[3], const TriangleSoup& soup,
                          const double* face_normals, std::span<const int32_t> seq, double bary_tol,
                          std::vector<double>& pts_out, std::vector<double>& norms_out,
                          std::vector<double>& images_scratch) {
  const std::size_t k = seq.size();
  images_scratch.resize((k + 1) * 3);
  std::copy(tx, tx + 3, images_scratch.data());
  for (std::size_t idx = 0; idx < k; ++idx) {
    const int64_t f_idx = static_cast<int64_t>(seq[idx]);
    const int32_t* face = soup.faces + 3 * f_idx;
    const double* v0 = soup.vertices + 3 * static_cast<int64_t>(face[0]);
    const double* n = face_normals + 3 * f_idx;
    const double* prev = images_scratch.data() + 3 * idx;
    double rel[3];
    subtract3(prev, v0, rel);
    const double proj = 2.0 * dot3(rel, n);
    double* nxt = images_scratch.data() + 3 * (idx + 1);
    for (int axis = 0; axis < 3; ++axis) {
      nxt[axis] = prev[axis] - proj * n[axis];
    }
  }

  pts_out.resize(k * 3);
  norms_out.resize(k * 3);
  double q[3] = {rx[0], rx[1], rx[2]};
  for (std::size_t step = k; step-- > 0;) {
    const int64_t f_idx = static_cast<int64_t>(seq[step]);
    const int32_t* face = soup.faces + 3 * f_idx;
    const double* v0 = soup.vertices + 3 * static_cast<int64_t>(face[0]);
    const double* v1 = soup.vertices + 3 * static_cast<int64_t>(face[1]);
    const double* v2 = soup.vertices + 3 * static_cast<int64_t>(face[2]);
    const double* n = face_normals + 3 * f_idx;
    const double* img = images_scratch.data() + 3 * (step + 1);
    double seg[3];
    subtract3(img, q, seg);
    const double denom = dot3(seg, n);
    if (!(std::abs(denom) > 1.0e-14)) return false;
    double v0q[3];
    subtract3(v0, q, v0q);
    const double t = dot3(v0q, n) / denom;
    if (!(t > 1.0e-9 && t < 1.0 - 1.0e-9)) return false;
    double p[3] = {q[0] + t * seg[0], q[1] + t * seg[1], q[2] + t * seg[2]};
    double e1[3], e2[3], rel[3];
    subtract3(v1, v0, e1);
    subtract3(v2, v0, e2);
    subtract3(p, v0, rel);
    const double d00 = dot3(e1, e1);
    const double d01 = dot3(e1, e2);
    const double d11 = dot3(e2, e2);
    const double d20 = dot3(rel, e1);
    const double d21 = dot3(rel, e2);
    const double gram = d00 * d11 - d01 * d01;
    if (!(std::abs(gram) > 1.0e-24)) return false;
    const double u = (d11 * d20 - d01 * d21) / gram;
    const double v = (d00 * d21 - d01 * d20) / gram;
    if (!(u >= -bary_tol && v >= -bary_tol && u + v <= 1.0 + bary_tol)) return false;
    std::copy(p, p + 3, pts_out.data() + 3 * step);
    std::copy(n, n + 3, norms_out.data() + 3 * step);
    std::copy(p, p + 3, q);
  }
  return true;
}

double keller_diffraction_parameter(const double tx[3], const double rx[3],
                                    const double edge_start[3], const double edge_axis[3],
                                    double edge_length) noexcept {
  double rel_tx[3], rel_rx[3];
  subtract3(tx, edge_start, rel_tx);
  subtract3(rx, edge_start, rel_rx);
  const double z_tx = dot3(rel_tx, edge_axis);
  const double z_rx = dot3(rel_rx, edge_axis);
  double perp_tx[3], perp_rx[3];
  for (int axis = 0; axis < 3; ++axis) {
    perp_tx[axis] = rel_tx[axis] - z_tx * edge_axis[axis];
    perp_rx[axis] = rel_rx[axis] - z_rx * edge_axis[axis];
  }
  const double r_tx = std::sqrt(dot3(perp_tx, perp_tx));
  const double r_rx = std::sqrt(dot3(perp_rx, perp_rx));
  const double denom = r_tx + r_rx;
  const double z_star =
      denom <= 1.0e-15 ? 0.5 * (z_tx + z_rx) : (r_rx * z_tx + r_tx * z_rx) / denom;
  return z_star / edge_length;
}

void wedge_exterior_direction(const double edge_axis[3], const double n0[3], const double nn[3],
                              bool is_free_edge, double out[3]) noexcept {
  if (is_free_edge) {
    double co[3];
    cross3(edge_axis, n0, co);
    const double c_norm = std::sqrt(dot3(co, co));
    if (c_norm > 1.0e-9) {
      out[0] = co[0] / c_norm;
      out[1] = co[1] / c_norm;
      out[2] = co[2] / c_norm;
    } else {
      std::copy(n0, n0 + 3, out);
    }
    return;
  }
  double bis[3] = {n0[0] + nn[0], n0[1] + nn[1], n0[2] + nn[2]};
  const double b_norm = std::sqrt(dot3(bis, bis));
  if (b_norm > 1.0e-9) {
    out[0] = bis[0] / b_norm;
    out[1] = bis[1] / b_norm;
    out[2] = bis[2] / b_norm;
    return;
  }
  double co[3];
  cross3(edge_axis, n0, co);
  const double c_norm = std::sqrt(dot3(co, co));
  if (c_norm > 1.0e-9) {
    out[0] = co[0] / c_norm;
    out[1] = co[1] / c_norm;
    out[2] = co[2] / c_norm;
  } else {
    std::copy(n0, n0 + 3, out);
  }
}

struct DiscoveredPath {
  int32_t bounce_count = 0;
  uint64_t hash = 0;
  std::vector<int32_t> kinds;
  std::vector<int32_t> faces;
  std::vector<int32_t> edges;
  std::vector<int32_t> objs;
  std::vector<double> pts;
  std::vector<double> norms;
};

}  // namespace

int32_t point_nearest(const phx_mc_bvh_tree_view& tree, const double* points, int64_t query_count,
                      const double* queries, int32_t k, bool exclude_self_index,
                      int64_t* out_indices, double* out_dist_sq, int32_t parallelism) {
  const auto width = static_cast<std::size_t>(k);
  return query_chunks(queries, query_count, parallelism, [&](std::span<const int64_t> batch) {
    NearestPointList list(k);
    std::vector<Pending> stack;
    stack.reserve(128);
    for (const int64_t query : batch) {
      nearest_points_one(tree, points, queries + 3 * query, query, exclude_self_index, list, stack);
      const std::vector<RankedPoint>& ranked = list.ranked();
      const std::size_t row = static_cast<std::size_t>(query) * width;
      for (std::size_t slot = 0; slot < width; ++slot) {
        if (slot < ranked.size()) {
          out_indices[row + slot] = ranked[slot].item;
          out_dist_sq[row + slot] = ranked[slot].squared;
        } else {
          out_indices[row + slot] = -1;
          out_dist_sq[row + slot] = kInfinity;
        }
      }
    }
  });
}

int32_t prepare_polyhedral_locator(int64_t vertex_count, const double* vertices, int64_t cell_count,
                                   const int64_t* cell_tri_offsets, int64_t tri_count,
                                   const int32_t* tri_vertices, const double* cell_lower,
                                   const double* cell_upper, int64_t leaf_size,
                                   PolyhedralLocator& out) {
  out = PolyhedralLocator{};
  out.cell_count = cell_count;
  const int64_t requested_leaf_width = leaf_size > 0 ? leaf_size : 8;
  out.leaf_width = std::min(requested_leaf_width, std::max<int64_t>(1, cell_count));

  bool in_domain = true;
  out.vertices.resize(static_cast<std::size_t>(vertex_count) * 3);
  for (int64_t i = 0; i < 3 * vertex_count; ++i) {
    const double v = vertices[i];
    if (!std::isfinite(v)) return PHX_MC_NONFINITE_INPUT;
    if (!phx::mc::coordinate_in_domain(v)) in_domain = false;
    out.vertices[static_cast<std::size_t>(i)] = v;
  }
  out.mesh_in_exact_domain = in_domain;

  out.cell_tri_offsets.resize(static_cast<std::size_t>(cell_count) + 1);
  if (cell_count == 0) {
    out.cell_tri_offsets[0] = 0;
    return PHX_MC_OK;
  }
  if (cell_tri_offsets[0] != 0 || cell_tri_offsets[cell_count] != tri_count) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t c = 0; c < cell_count; ++c) {
    if (cell_tri_offsets[c + 1] < cell_tri_offsets[c]) return PHX_MC_INVALID_ARGUMENT;
    out.cell_tri_offsets[static_cast<std::size_t>(c)] = cell_tri_offsets[c];
  }
  out.cell_tri_offsets[static_cast<std::size_t>(cell_count)] = tri_count;

  out.triangles.resize(static_cast<std::size_t>(tri_count));
  for (int64_t t = 0; t < tri_count; ++t) {
    const int32_t v0 = tri_vertices[3 * t];
    const int32_t v1 = tri_vertices[3 * t + 1];
    const int32_t v2 = tri_vertices[3 * t + 2];
    if (v0 < 0 || static_cast<int64_t>(v0) >= vertex_count || v1 < 0 ||
        static_cast<int64_t>(v1) >= vertex_count || v2 < 0 ||
        static_cast<int64_t>(v2) >= vertex_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const double* a = out.vertices.data() + 3 * static_cast<int64_t>(v0);
    const double* b = out.vertices.data() + 3 * static_cast<int64_t>(v1);
    const double* c = out.vertices.data() + 3 * static_cast<int64_t>(v2);

    const Dyadic ab[3] = {Dyadic(b[0]) - Dyadic(a[0]), Dyadic(b[1]) - Dyadic(a[1]),
                          Dyadic(b[2]) - Dyadic(a[2])};
    const Dyadic ac[3] = {Dyadic(c[0]) - Dyadic(a[0]), Dyadic(c[1]) - Dyadic(a[1]),
                          Dyadic(c[2]) - Dyadic(a[2])};
    const Dyadic nx = ab[1] * ac[2] - ab[2] * ac[1];
    const Dyadic ny = ab[2] * ac[0] - ab[0] * ac[2];
    const Dyadic nz = ab[0] * ac[1] - ab[1] * ac[0];
    if (nx.is_zero() && ny.is_zero() && nz.is_zero()) {
      return PHX_MC_DEGENERATE_INPUT;
    }

    const Dyadic ax = dyadic_abs(nx);
    const Dyadic ay = dyadic_abs(ny);
    const Dyadic az = dyadic_abs(nz);
    int drop = 0;
    const Dyadic* best_abs = &ax;
    if ((ay - *best_abs).sign() > 0) {
      drop = 1;
      best_abs = &ay;
    }
    if ((az - *best_abs).sign() > 0) {
      drop = 2;
    }
    const int8_t keep0 = drop == 0 ? int8_t{1} : int8_t{0};
    const int8_t keep1 = drop == 2 ? int8_t{1} : int8_t{2};
    int8_t orient_keep = 0;
    if (drop == 0) {
      orient_keep = static_cast<int8_t>(nx.sign());
    } else if (drop == 1) {
      orient_keep = static_cast<int8_t>(-ny.sign());
    } else {
      orient_keep = static_cast<int8_t>(nz.sign());
    }

    PolyhedralTriangle rec{};
    rec.v0 = v0;
    rec.v1 = v1;
    rec.v2 = v2;
    rec.keep0 = keep0;
    rec.keep1 = keep1;
    rec.orient_keep = orient_keep;
    rec.orient_yz = static_cast<int8_t>(nx.sign());
    rec.min_y = std::min({a[1], b[1], c[1]});
    rec.max_y = std::max({a[1], b[1], c[1]});
    rec.min_z = std::min({a[2], b[2], c[2]});
    rec.max_z = std::max({a[2], b[2], c[2]});
    rec.max_x = std::max({a[0], b[0], c[0]});
    out.triangles[static_cast<std::size_t>(t)] = rec;
  }

  out.cell_min.resize(static_cast<std::size_t>(cell_count) * 3);
  out.cell_max.resize(static_cast<std::size_t>(cell_count) * 3);
  if (cell_lower != nullptr && cell_upper != nullptr) {
    for (int64_t i = 0; i < 3 * cell_count; ++i) {
      const double lo = cell_lower[i];
      const double hi = cell_upper[i];
      if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) return PHX_MC_INVALID_INPUT;
      out.cell_min[static_cast<std::size_t>(i)] = lo;
      out.cell_max[static_cast<std::size_t>(i)] = hi;
    }
  } else {
    for (int64_t c = 0; c < cell_count; ++c) {
      const int64_t begin = out.cell_tri_offsets[static_cast<std::size_t>(c)];
      const int64_t end = out.cell_tri_offsets[static_cast<std::size_t>(c + 1)];
      if (begin == end) {
        for (int axis = 0; axis < 3; ++axis) {
          out.cell_min[static_cast<std::size_t>(3 * c + axis)] = 0.0;
          out.cell_max[static_cast<std::size_t>(3 * c + axis)] = 0.0;
        }
        continue;
      }
      double lo[3] = {kInfinity, kInfinity, kInfinity};
      double hi[3] = {-kInfinity, -kInfinity, -kInfinity};
      for (int64_t t = begin; t < end; ++t) {
        const PolyhedralTriangle& tri = out.triangles[static_cast<std::size_t>(t)];
        const int32_t vids[3] = {tri.v0, tri.v1, tri.v2};
        for (int32_t vid : vids) {
          const double* p = out.vertices.data() + 3 * static_cast<int64_t>(vid);
          for (int axis = 0; axis < 3; ++axis) {
            lo[axis] = std::min(lo[axis], p[axis]);
            hi[axis] = std::max(hi[axis], p[axis]);
          }
        }
      }
      for (int axis = 0; axis < 3; ++axis) {
        out.cell_min[static_cast<std::size_t>(3 * c + axis)] = geometry::next_down(lo[axis]);
        out.cell_max[static_cast<std::size_t>(3 * c + axis)] = geometry::next_up(hi[axis]);
      }
    }
  }

  const int64_t max_nodes = 2 * cell_count;
  std::vector<int64_t> order(static_cast<std::size_t>(cell_count));
  std::vector<int64_t> start(static_cast<std::size_t>(max_nodes));
  std::vector<int64_t> stop(static_cast<std::size_t>(max_nodes));
  std::vector<int64_t> left(static_cast<std::size_t>(max_nodes));
  std::vector<int64_t> right(static_cast<std::size_t>(max_nodes));
  std::vector<int64_t> level_offsets(static_cast<std::size_t>(max_nodes) + 1);
  int64_t node_count = 0;
  int64_t level_count = 0;
  const int32_t bvh_rc = phx_mc_bvh_build(
      PHX_MC_BVH_BUILD_SAH, cell_count, 3, out.cell_min.data(), out.cell_max.data(), nullptr,
      out.leaf_width, 16, order.data(), start.data(), stop.data(), left.data(), right.data(),
      level_offsets.data(), &node_count, &level_count);
  if (bvh_rc != PHX_MC_OK) return bvh_rc;

  std::vector<double> node_min(static_cast<std::size_t>(node_count) * 3, kInfinity);
  std::vector<double> node_max(static_cast<std::size_t>(node_count) * 3, -kInfinity);
  std::vector<int64_t> leaf(static_cast<std::size_t>(node_count), -1);
  int64_t leaf_count = 0;
  for (int64_t n = 0; n < node_count; ++n) {
    if (left[static_cast<std::size_t>(n)] < 0) {
      leaf[static_cast<std::size_t>(n)] = leaf_count++;
    }
  }
  if (!phx::mc::addressable(leaf_count, out.leaf_width, sizeof(int64_t))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  out.leaf_items.assign(static_cast<std::size_t>(leaf_count * out.leaf_width), -1);
  for (int64_t n = node_count; n-- > 0;) {
    const auto nu = static_cast<std::size_t>(n);
    if (leaf[nu] >= 0) {
      const int64_t leaf_idx = leaf[nu];
      const int64_t b = start[nu];
      const int64_t e = stop[nu];
      for (int64_t k = b; k < e; ++k) {
        const int64_t item = order[static_cast<std::size_t>(k)];
        out.leaf_items[static_cast<std::size_t>(leaf_idx * out.leaf_width + (k - b))] = item;
        for (int axis = 0; axis < 3; ++axis) {
          node_min[3 * nu + static_cast<std::size_t>(axis)] =
              std::min(node_min[3 * nu + static_cast<std::size_t>(axis)],
                       out.cell_min[static_cast<std::size_t>(3 * item + axis)]);
          node_max[3 * nu + static_cast<std::size_t>(axis)] =
              std::max(node_max[3 * nu + static_cast<std::size_t>(axis)],
                       out.cell_max[static_cast<std::size_t>(3 * item + axis)]);
        }
      }
    } else {
      const auto lu = static_cast<std::size_t>(left[nu]);
      const auto ru = static_cast<std::size_t>(right[nu]);
      for (int axis = 0; axis < 3; ++axis) {
        const auto ax = static_cast<std::size_t>(axis);
        node_min[3 * nu + ax] = std::min(node_min[3 * lu + ax], node_min[3 * ru + ax]);
        node_max[3 * nu + ax] = std::max(node_max[3 * lu + ax], node_max[3 * ru + ax]);
      }
    }
  }

  const phx_mc_bvh_tree_view view{
      node_count,
      leaf_count,
      out.leaf_width,
      cell_count,
      node_min.data(),
      node_max.data(),
      nullptr,
      left.data(),
      right.data(),
      leaf.data(),
      out.leaf_items.data(),
      out.cell_min.data(),
      out.cell_max.data(),
  };
  out.nodes = prepare_locate_tree(&view, 0.0);
  if (!out.nodes.nodes) return PHX_MC_INTERNAL_ERROR;
  return PHX_MC_OK;
}

int32_t polyhedral_locate(const PolyhedralLocator& locator, const uint8_t* cell_mask,
                          int64_t query_count, const double* points, int32_t max_cells_per_query,
                          int32_t parallelism, int32_t* out_counts, int32_t* out_cells,
                          int32_t* out_statuses) {
  const auto width = static_cast<std::size_t>(max_cells_per_query);
  return query_chunks(points, query_count, parallelism, [&](std::span<const int64_t> batch) {
    std::vector<int32_t> matched;
    for (const int64_t query : batch) {
      const double* point = points + 3 * query;
      if (width > 0) {
        int32_t* row = out_cells + static_cast<std::size_t>(query) * width;
        std::fill(row, row + width, -1);
      }
      if (!(std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]))) {
        out_counts[query] = 0;
        out_statuses[query] = PHX_MC_POLY_LOCATE_NONFINITE;
        continue;
      }
      if (locator.cell_count == 0 || locator.nodes.size == 0) {
        out_counts[query] = 0;
        out_statuses[query] = PHX_MC_POLY_LOCATE_OUTSIDE;
        continue;
      }
      const bool fast_domain =
          locator.mesh_in_exact_domain && phx::mc::coordinate_in_domain(point[0]) &&
          phx::mc::coordinate_in_domain(point[1]) && phx::mc::coordinate_in_domain(point[2]);
      matched.clear();
      bool any_boundary = false;
      for (std::size_t next = 0; next < locator.nodes.size;) {
        const LocateNode& node = locator.nodes.nodes[next];
        if (!box_contains(point, node.lower, node.upper, 0.0)) {
          next = node.escape;
          continue;
        }
        ++next;
        const int64_t leaf = node.leaf;
        if (leaf < 0) continue;
        const int64_t* items = locator.leaf_items.data() + leaf * locator.leaf_width;
        for (int64_t slot = 0; slot < locator.leaf_width; ++slot) {
          const int64_t item = items[slot];
          if (item < 0) continue;
          if (cell_mask != nullptr && cell_mask[item] == 0) continue;
          if (!box_contains(point, locator.cell_min.data() + 3 * item,
                            locator.cell_max.data() + 3 * item, 0.0)) {
            continue;
          }
          bool touching = false;
          if (cell_contains_polyhedral(locator, item, point, fast_domain, touching)) {
            matched.push_back(static_cast<int32_t>(item));
            any_boundary |= touching;
          }
        }
      }
      std::sort(matched.begin(), matched.end());
      matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
      out_counts[query] = static_cast<int32_t>(matched.size());
      if (matched.empty()) {
        out_statuses[query] = PHX_MC_POLY_LOCATE_OUTSIDE;
      } else {
        out_statuses[query] =
            any_boundary ? PHX_MC_POLY_LOCATE_BOUNDARY : PHX_MC_POLY_LOCATE_INTERIOR;
        const std::size_t kept = std::min(width, matched.size());
        int32_t* row = out_cells + static_cast<std::size_t>(query) * width;
        for (std::size_t slot = 0; slot < kept; ++slot) {
          row[slot] = matched[slot];
        }
      }
    }
  });
}

int32_t exact_triangle_distance_bounds(const phx_mc_bvh_tree_view& tree, const TriangleSoup& soup,
                                       int32_t query_mode, int64_t query_count,
                                       const double* queries, const int32_t* hint_faces,
                                       const double* cutoff_lower, int32_t parallelism,
                                       double* out_lower, double* out_upper,
                                       int32_t* out_nearest_faces, int32_t* out_item_status) {
  if (query_count == 0) return PHX_MC_OK;
  const bool is_centroid = (query_mode == PHX_MC_EXACT_DIST_TRIANGLE_CENTROIDS);
  const int64_t stride = is_centroid ? 9 : 3;
  const auto run_range = [&](std::size_t begin, std::size_t end) {
    for (std::size_t idx = begin; idx < end; ++idx) {
      const auto q = static_cast<int64_t>(idx);
      const int32_t hint = hint_faces != nullptr ? hint_faces[q] : -1;
      const bool has_cutoff =
          cutoff_lower != nullptr && std::isfinite(cutoff_lower[q]) && cutoff_lower[q] > 0.0;
      const double cutoff_val = has_cutoff ? cutoff_lower[q] : 0.0;
      int32_t nearest = -1;
      exact_dist_query_one(tree, soup, is_centroid, queries + q * stride, hint, has_cutoff,
                           cutoff_val, out_lower[q], out_upper[q], nearest, out_item_status[q]);
      if (out_nearest_faces != nullptr) {
        out_nearest_faces[q] = nearest;
      }
    }
  };

  const auto total = static_cast<std::size_t>(query_count);
  constexpr std::size_t kChunk = 64;
  if (parallelism == 1 || total <= kChunk) {
    run_range(0, total);
    return PHX_MC_OK;
  }
  return parallel_for(total, ParallelRequest{kChunk, static_cast<uint32_t>(parallelism)},
                      [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                        const GradualNearestScope mode;
                        if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                        run_range(begin, end);
                        return PHX_MC_OK;
                      });
}

int32_t sbr_keller_discover(const phx_mc_sbr_keller_request& req,
                            phx_mc_sbr_keller_output& output) {
  const auto mp = static_cast<std::size_t>(req.max_paths);
  const auto mb_out = static_cast<std::size_t>(req.max_bounces);
  std::fill_n(output.vertices, mp * (mb_out + 2) * 3, 0.0);
  if (mb_out > 0) {
    std::fill_n(output.normals, mp * mb_out * 3, 0.0);
    std::fill_n(output.face_indices, mp * mb_out, -1);
    std::fill_n(output.edge_indices, mp * mb_out, -1);
    std::fill_n(output.interaction_kinds, mp * mb_out, -1);
    std::fill_n(output.object_indices, mp * mb_out, -1);
  }
  std::fill_n(output.valid_mask, mp, uint8_t{0});
  std::fill_n(output.bounce_counts, mp, 0);
  std::fill_n(output.path_hashes, mp, UINT64_C(0));
  output.valid_path_count = 0;
  output.total_discovered_count = 0;
  output.discovery_overflow = 0;
  output.unresolved_ray_status = 0;

  const phx_mc_bvh_tree_view& tree = *req.tree;
  const TriangleSoup soup{req.vertices, req.faces};
  const int64_t tri_count = tree.item_count;

  // Prepare unit face normals (either borrowed from caller or computed once).
  std::vector<double> computed_normals;
  const double* face_normals = req.face_normals;
  if (face_normals == nullptr && tri_count > 0) {
    computed_normals.resize(static_cast<std::size_t>(tri_count) * 3, 0.0);
    for (int64_t f = 0; f < tri_count; ++f) {
      const int32_t* face = req.faces + 3 * f;
      const double* v0 = req.vertices + 3 * static_cast<int64_t>(face[0]);
      const double* v1 = req.vertices + 3 * static_cast<int64_t>(face[1]);
      const double* v2 = req.vertices + 3 * static_cast<int64_t>(face[2]);
      double e1[3], e2[3], area_vec[3];
      subtract3(v1, v0, e1);
      subtract3(v2, v0, e2);
      cross3(e1, e2, area_vec);
      const double len = std::sqrt(dot3(area_vec, area_vec));
      if (len > 0.0 && std::isfinite(len)) {
        computed_normals[static_cast<std::size_t>(3 * f + 0)] = area_vec[0] / len;
        computed_normals[static_cast<std::size_t>(3 * f + 1)] = area_vec[1] / len;
        computed_normals[static_cast<std::size_t>(3 * f + 2)] = area_vec[2] / len;
      }
    }
    face_normals = computed_normals.data();
  }

  auto object_id_for = [&](int32_t face_idx) noexcept -> int32_t {
    if (face_idx < 0 || static_cast<int64_t>(face_idx) >= tri_count) return -1;
    if (req.face_object_ids != nullptr) return req.face_object_ids[face_idx];
    if (req.entity_ids != nullptr) return req.entity_ids[face_idx];
    return face_idx;
  };

  const RayQueryConfig closest_cfg{
      false,
      req.stack_capacity,
      req.max_traversal_steps,
      req.determinant_tolerance,
      req.barycentric_tolerance,
      req.forward_tolerance,
      req.tie_tolerance,
  };
  const RayQueryConfig any_cfg{
      true,
      req.stack_capacity,
      req.max_traversal_steps,
      req.determinant_tolerance,
      req.barycentric_tolerance,
      req.forward_tolerance,
      req.tie_tolerance,
  };

  std::vector<DiscoveredPath> discovered;
  const double vis_tol = req.visibility_tolerance;

  // Stage 1: Line-of-Sight (0-bounce) visibility check.
  if (req.include_los != 0) {
    const double los_chain[6] = {req.tx[0], req.tx[1], req.tx[2], req.rx[0], req.rx[1], req.rx[2]};
    std::vector<int64_t> stack;
    stack.reserve(static_cast<std::size_t>(std::min<int64_t>(tree.node_count, req.stack_capacity)));
    int32_t unresolved_status = 0;
    const VisStatus vis = check_chain_visibility(tree, soup, req.entity_ids, any_cfg, los_chain, 2,
                                                 vis_tol, stack, unresolved_status);
    if (vis == VisStatus::kUnresolved) {
      output.unresolved_ray_status = unresolved_status;
      return PHX_MC_UNRESOLVED;
    }
    if (vis == VisStatus::kClear) {
      DiscoveredPath los{};
      los.bounce_count = 0;
      los.hash = fnv1a_path_hash(0, los.kinds, los.faces, los.edges);
      discovered.push_back(std::move(los));
    }
  }

  // Stage 2: SBR specular shooting + exact image-method + visibility verification.
  if (req.include_specular != 0 && req.max_bounces >= 1 && req.num_rays >= 1) {
    const auto n_rays = static_cast<std::size_t>(req.num_rays);
    const auto mb = static_cast<std::size_t>(req.max_bounces);
    std::vector<double> dirs(n_rays * 3);
    if (req.ray_directions != nullptr) {
      std::copy(req.ray_directions, req.ray_directions + n_rays * 3, dirs.data());
    } else {
      const double golden_angle = kPiExact * (3.0 - std::sqrt(5.0));
      for (std::size_t i = 0; i < n_rays; ++i) {
        const double idx = static_cast<double>(i);
        const double z = 1.0 - (2.0 * idx + 1.0) / static_cast<double>(n_rays);
        const double radius = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double theta = golden_angle * idx;
        double d[3] = {std::cos(theta) * radius, std::sin(theta) * radius, z};
        const double norm = std::sqrt(dot3(d, d));
        if (norm > 0.0) {
          d[0] /= norm;
          d[1] /= norm;
          d[2] /= norm;
        }
        std::copy(d, d + 3, dirs.data() + 3 * i);
      }
    }
    std::vector<double> origins(n_rays * 3);
    for (std::size_t i = 0; i < n_rays; ++i) {
      std::copy(req.tx, req.tx + 3, origins.data() + 3 * i);
    }
    std::vector<uint8_t> active(n_rays, uint8_t{1});
    std::vector<int32_t> visited(n_rays * mb, -1);
    std::vector<int32_t> raw_seq_data;
    std::vector<int32_t> raw_seq_len;
    raw_seq_data.reserve(n_rays * mb);
    raw_seq_len.reserve(n_rays);

    std::vector<std::size_t> active_indices;
    std::vector<double> batch_origins;
    std::vector<double> batch_dirs;
    std::vector<int32_t> r_tri, r_ent, r_tie, r_steps, r_tests, r_status;
    std::vector<double> r_dist, r_pts, r_bary, r_norms, r_margin;
    std::vector<uint8_t> r_front;

    for (std::size_t bounce = 0; bounce < mb; ++bounce) {
      active_indices.clear();
      for (std::size_t i = 0; i < n_rays; ++i) {
        if (active[i] != 0) active_indices.push_back(i);
      }
      if (active_indices.empty()) break;
      const std::size_t batch_n = active_indices.size();
      batch_origins.resize(batch_n * 3);
      batch_dirs.resize(batch_n * 3);
      for (std::size_t li = 0; li < batch_n; ++li) {
        const std::size_t ri = active_indices[li];
        std::copy(origins.data() + 3 * ri, origins.data() + 3 * ri + 3,
                  batch_origins.data() + 3 * li);
        std::copy(dirs.data() + 3 * ri, dirs.data() + 3 * ri + 3, batch_dirs.data() + 3 * li);
      }
      r_tri.resize(batch_n);
      r_ent.resize(batch_n);
      r_dist.resize(batch_n);
      r_pts.resize(batch_n * 3);
      r_bary.resize(batch_n * 3);
      r_norms.resize(batch_n * 3);
      r_front.resize(batch_n);
      r_tie.resize(batch_n);
      r_margin.resize(batch_n);
      r_steps.resize(batch_n);
      r_tests.resize(batch_n);
      r_status.resize(batch_n);
      const RayOutput batch_out{
          r_tri.data(),    r_ent.data(),   r_dist.data(),  r_pts.data(),
          r_bary.data(),   r_norms.data(), r_front.data(), r_tie.data(),
          r_margin.data(), r_steps.data(), r_tests.data(), r_status.data(),
      };
      const int32_t ray_rc = triangle_ray_intersect(
          tree, soup, req.entity_ids, static_cast<int64_t>(batch_n), batch_origins.data(),
          batch_dirs.data(), nullptr, closest_cfg, batch_out, req.parallelism);
      if (ray_rc != PHX_MC_OK) return ray_rc;

      std::fill(active.begin(), active.end(), uint8_t{0});
      for (std::size_t li = 0; li < batch_n; ++li) {
        if (r_status[li] != PHX_MC_RAY_SUCCESS) continue;
        const std::size_t ri = active_indices[li];
        const int32_t f_idx = r_tri[li];
        visited[ri * mb + bounce] = f_idx;
        const std::size_t seq_off = raw_seq_data.size();
        raw_seq_data.resize(seq_off + mb, -1);
        std::copy_n(visited.data() + ri * mb, bounce + 1, raw_seq_data.data() + seq_off);
        raw_seq_len.push_back(static_cast<int32_t>(bounce + 1));
        double n[3] = {r_norms[3 * li], r_norms[3 * li + 1], r_norms[3 * li + 2]};
        const double* d_in = dirs.data() + 3 * ri;
        if (dot3(d_in, n) > 0.0) {
          n[0] = -n[0];
          n[1] = -n[1];
          n[2] = -n[2];
        }
        const double dn = dot3(d_in, n);
        double d_out[3] = {d_in[0] - 2.0 * dn * n[0], d_in[1] - 2.0 * dn * n[1],
                           d_in[2] - 2.0 * dn * n[2]};
        const double d_norm = std::sqrt(dot3(d_out, d_out));
        if (!(d_norm > 0.0)) continue;
        d_out[0] /= d_norm;
        d_out[1] /= d_norm;
        d_out[2] /= d_norm;
        for (int axis = 0; axis < 3; ++axis) {
          origins[3 * ri + static_cast<std::size_t>(axis)] =
              r_pts[3 * li + static_cast<std::size_t>(axis)] + vis_tol * n[axis];
          dirs[3 * ri + static_cast<std::size_t>(axis)] = d_out[axis];
        }
        active[ri] = 1;
      }
    }

    std::vector<std::size_t> seq_order(raw_seq_len.size());
    std::iota(seq_order.begin(), seq_order.end(), std::size_t{0});
    const auto seq_less = [&](std::size_t a, std::size_t b) noexcept {
      const int32_t* pa = raw_seq_data.data() + a * mb;
      const int32_t* pb = raw_seq_data.data() + b * mb;
      for (std::size_t k = 0; k < mb; ++k) {
        if (pa[k] != pb[k]) return pa[k] < pb[k];
      }
      return false;
    };
    const auto seq_equal = [&](std::size_t a, std::size_t b) noexcept {
      const int32_t* pa = raw_seq_data.data() + a * mb;
      const int32_t* pb = raw_seq_data.data() + b * mb;
      return std::equal(pa, pa + mb, pb);
    };
    std::sort(seq_order.begin(), seq_order.end(), seq_less);
    seq_order.erase(std::unique(seq_order.begin(), seq_order.end(), seq_equal), seq_order.end());

    const std::size_t seq_count = seq_order.size();
    if (seq_count > 0) {
      std::vector<uint8_t> seq_keep(seq_count, uint8_t{0});
      std::vector<int32_t> seq_unres(seq_count, 0);
      std::vector<DiscoveredPath> seq_paths(seq_count);

      const auto eval_seqs = [&](std::size_t begin, std::size_t end) {
        std::vector<double> pts;
        std::vector<double> norms;
        std::vector<double> images_scratch;
        std::vector<double> chain;
        std::vector<int64_t> stack;
        stack.reserve(
            static_cast<std::size_t>(std::min<int64_t>(tree.node_count, req.stack_capacity)));
        for (std::size_t idx = begin; idx < end; ++idx) {
          const std::size_t row = seq_order[idx];
          const auto b = static_cast<std::size_t>(raw_seq_len[row]);
          const std::span<const int32_t> seq(raw_seq_data.data() + row * mb, b);
          if (!specular_image_chain(req.tx, req.rx, soup, face_normals, seq, 1.0e-6, pts, norms,
                                    images_scratch)) {
            continue;
          }
          chain.resize((b + 2) * 3);
          std::copy(req.tx, req.tx + 3, chain.data());
          std::copy(pts.begin(), pts.end(), chain.data() + 3);
          std::copy(req.rx, req.rx + 3, chain.data() + 3 * (b + 1));
          int32_t unresolved_status = 0;
          const VisStatus vis = check_chain_visibility(tree, soup, req.entity_ids, any_cfg,
                                                       chain.data(), static_cast<int32_t>(b + 2),
                                                       vis_tol, stack, unresolved_status);
          if (vis == VisStatus::kUnresolved) {
            seq_unres[idx] = unresolved_status;
            continue;
          }
          if (vis == VisStatus::kClear) {
            DiscoveredPath cand{};
            cand.bounce_count = static_cast<int32_t>(b);
            cand.kinds.assign(b, PHX_MC_PATH_INTERACTION_SPECULAR);
            cand.faces.assign(seq.begin(), seq.end());
            cand.edges.assign(b, -1);
            cand.objs.resize(b);
            for (std::size_t j = 0; j < b; ++j)
              cand.objs[j] = object_id_for(seq[j]);
            cand.pts = pts;
            cand.norms = norms;
            cand.hash = fnv1a_path_hash(cand.bounce_count, cand.kinds, cand.faces, cand.edges);
            seq_paths[idx] = std::move(cand);
            seq_keep[idx] = 1;
          }
        }
      };

      constexpr std::size_t kSeqChunk = 64;
      if (req.parallelism == 1 || seq_count <= kSeqChunk) {
        eval_seqs(0, seq_count);
      } else {
        const int32_t par_rc = parallel_for(
            seq_count, ParallelRequest{kSeqChunk, static_cast<uint32_t>(req.parallelism)},
            [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
              const GradualNearestScope mode;
              if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
              eval_seqs(begin, end);
              return PHX_MC_OK;
            });
        if (par_rc != PHX_MC_OK) return par_rc;
      }

      for (std::size_t idx = 0; idx < seq_count; ++idx) {
        if (seq_unres[idx] != 0) {
          output.unresolved_ray_status = seq_unres[idx];
          return PHX_MC_UNRESOLVED;
        }
        if (seq_keep[idx] != 0) {
          discovered.push_back(std::move(seq_paths[idx]));
        }
      }
    }
  }

  // Stage 3: Keller 1st-order wedge-edge diffraction candidates.
  if (req.include_diffraction != 0 && req.max_bounces >= 1 && req.edge_count > 0) {
    const auto n_edges = static_cast<std::size_t>(req.edge_count);
    std::vector<uint8_t> edge_keep(n_edges, uint8_t{0});
    std::vector<int32_t> edge_unres(n_edges, 0);
    std::vector<DiscoveredPath> edge_paths(n_edges);

    const auto eval_edges = [&](std::size_t begin, std::size_t end) {
      std::vector<int64_t> stack;
      stack.reserve(
          static_cast<std::size_t>(std::min<int64_t>(tree.node_count, req.stack_capacity)));
      for (std::size_t e = begin; e < end; ++e) {
        const double* e_start = req.edge_starts + 3 * e;
        const double* e_axis = req.edge_axes + 3 * e;
        const double e_len = req.edge_lengths[e];
        if (!(e_len > 0.0) || !std::isfinite(e_len)) continue;
        const double s_star = keller_diffraction_parameter(req.tx, req.rx, e_start, e_axis, e_len);
        if (!(s_star >= -1.0e-6 && s_star <= 1.0 + 1.0e-6)) continue;
        const double s_clamped = std::clamp(s_star, 0.0, 1.0);
        const double dist_along = s_clamped * e_len;
        const double p_d[3] = {e_start[0] + dist_along * e_axis[0],
                               e_start[1] + dist_along * e_axis[1],
                               e_start[2] + dist_along * e_axis[2]};
        double n_ext[3];
        wedge_exterior_direction(e_axis, req.edge_normal_zero + 3 * e, req.edge_normal_n + 3 * e,
                                 req.edge_is_free[e] != 0, n_ext);
        const double p_probe[3] = {p_d[0] + 2.0 * vis_tol * n_ext[0],
                                   p_d[1] + 2.0 * vis_tol * n_ext[1],
                                   p_d[2] + 2.0 * vis_tol * n_ext[2]};
        const double chain[9] = {req.tx[0],  req.tx[1], req.tx[2], p_probe[0], p_probe[1],
                                 p_probe[2], req.rx[0], req.rx[1], req.rx[2]};
        int32_t unresolved_status = 0;
        const VisStatus vis = check_chain_visibility(tree, soup, req.entity_ids, any_cfg, chain, 3,
                                                     vis_tol, stack, unresolved_status);
        if (vis == VisStatus::kUnresolved) {
          edge_unres[e] = unresolved_status;
          continue;
        }
        if (vis == VisStatus::kClear) {
          const int32_t f0 = req.edge_face_zero[e];
          DiscoveredPath cand{};
          cand.bounce_count = 1;
          cand.kinds = {PHX_MC_PATH_INTERACTION_DIFFRACTION};
          cand.faces = {f0};
          cand.edges = {static_cast<int32_t>(e)};
          cand.objs = {object_id_for(f0)};
          cand.pts = {p_d[0], p_d[1], p_d[2]};
          cand.norms = {n_ext[0], n_ext[1], n_ext[2]};
          cand.hash = fnv1a_path_hash(1, cand.kinds, cand.faces, cand.edges);
          edge_paths[e] = std::move(cand);
          edge_keep[e] = 1;
        }
      }
    };

    constexpr std::size_t kEdgeChunk = 64;
    if (req.parallelism == 1 || n_edges <= kEdgeChunk) {
      eval_edges(0, n_edges);
    } else {
      const int32_t par_rc =
          parallel_for(n_edges, ParallelRequest{kEdgeChunk, static_cast<uint32_t>(req.parallelism)},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope mode;
                         if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
                         eval_edges(begin, end);
                         return PHX_MC_OK;
                       });
      if (par_rc != PHX_MC_OK) return par_rc;
    }

    for (std::size_t e = 0; e < n_edges; ++e) {
      if (edge_unres[e] != 0) {
        output.unresolved_ray_status = edge_unres[e];
        return PHX_MC_UNRESOLVED;
      }
      if (edge_keep[e] != 0) {
        discovered.push_back(std::move(edge_paths[e]));
      }
    }
  }

  // Canonical FNV-1a 64-bit sort matching _path_discovery.py:_pack_candidates:
  // key = (bounce_count, path_hash, faces, edges, kinds).
  std::sort(discovered.begin(), discovered.end(),
            [](const DiscoveredPath& a, const DiscoveredPath& b) {
              if (a.bounce_count != b.bounce_count) return a.bounce_count < b.bounce_count;
              if (a.hash != b.hash) return a.hash < b.hash;
              if (a.faces != b.faces) return a.faces < b.faces;
              if (a.edges != b.edges) return a.edges < b.edges;
              return a.kinds < b.kinds;
            });

  const auto mb = mb_out;
  const std::size_t total = discovered.size();
  const std::size_t kept = std::min(total, mp);

  for (std::size_t slot = 0; slot < kept; ++slot) {
    const DiscoveredPath& p = discovered[slot];
    const auto b = static_cast<std::size_t>(p.bounce_count);
    output.valid_mask[slot] = 1;
    output.bounce_counts[slot] = p.bounce_count;
    output.path_hashes[slot] = p.hash;
    double* v_row = output.vertices + slot * (mb + 2) * 3;
    std::copy(req.tx, req.tx + 3, v_row);
    if (b > 0) {
      std::copy(p.pts.begin(), p.pts.end(), v_row + 3);
      std::copy(p.norms.begin(), p.norms.end(), output.normals + slot * mb * 3);
      std::copy(p.faces.begin(), p.faces.end(), output.face_indices + slot * mb);
      std::copy(p.edges.begin(), p.edges.end(), output.edge_indices + slot * mb);
      std::copy(p.kinds.begin(), p.kinds.end(), output.interaction_kinds + slot * mb);
      std::copy(p.objs.begin(), p.objs.end(), output.object_indices + slot * mb);
    }
    std::copy(req.rx, req.rx + 3, v_row + (b + 1) * 3);
  }

  output.valid_path_count = static_cast<int32_t>(kept);
  output.total_discovered_count = static_cast<int32_t>(
      std::min<std::size_t>(total, static_cast<std::size_t>(std::numeric_limits<int32_t>::max())));
  output.discovery_overflow = total > mp ? 1 : 0;
  output.unresolved_ray_status = 0;
  return PHX_MC_OK;
}

}  // namespace phx::mc::bvh
