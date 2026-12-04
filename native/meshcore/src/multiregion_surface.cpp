// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Layer 2 (Meshcore) multi-region surface kernels: 3D Freudenthal multi-label
// marching tetrahedra, exact wedge-cycle / vertex-star / shell-nesting validation,
// triangle distances, branch-and-bound diameter certification, neck-loop search,
// exact local intersection guards, 2-ring independent set, and volume restoration.
#include "multiregion_surface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include "capi_guard.hpp"
#include "dyadic.hpp"
#include "intersections.hpp"
#include "predicates.hpp"
#include "rounding.hpp"

namespace phx::mc::multiregion {
namespace {

using phx::mc::geometry::next_down;
using phx::mc::geometry::next_up;

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kTiny = std::numeric_limits<double>::min();
constexpr double kDoubleMax = std::numeric_limits<double>::max();
constexpr std::array<std::array<int, 2>, 3> kProjAxes = {{{1, 2}, {0, 2}, {0, 1}}};

struct Vec3 {
  double x;
  double y;
  double z;
};

inline Vec3 load_v3(const double* ptr, int64_t idx) noexcept {
  const std::size_t off = static_cast<std::size_t>(idx) * 3;
  return {ptr[off], ptr[off + 1], ptr[off + 2]};
}

inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(double s, Vec3 a) noexcept { return {s * a.x, s * a.y, s * a.z}; }
inline double dot3(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(Vec3 a, Vec3 b) noexcept {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double norm3(Vec3 a) noexcept { return std::sqrt(dot3(a, a)); }

// ------------------------------------------------ Freudenthal extraction helpers

constexpr std::array<std::array<int, 3>, 8> kCubeCorners = {{
    {0, 0, 0},
    {0, 0, 1},
    {0, 1, 0},
    {0, 1, 1},
    {1, 0, 0},
    {1, 0, 1},
    {1, 1, 0},
    {1, 1, 1},
}};

constexpr std::array<std::array<int, 3>, 6> kTetPerms = {{
    {0, 1, 2},
    {0, 2, 1},
    {1, 0, 2},
    {1, 2, 0},
    {2, 0, 1},
    {2, 1, 0},
}};

constexpr std::array<std::array<int, 3>, 4> kTetFaces = {{
    {0, 1, 2},
    {0, 1, 3},
    {0, 2, 3},
    {1, 2, 3},
}};

constexpr std::array<std::array<int, 2>, 3> kFaceEdges = {{{0, 1}, {0, 2}, {1, 2}}};

int cube_label_components(const std::array<int64_t, 8>& cube_labels, int64_t target) noexcept {
  uint8_t members = 0;
  for (int i = 0; i < 8; ++i) {
    if (cube_labels[static_cast<std::size_t>(i)] == target)
      members |= static_cast<uint8_t>(1u << i);
  }
  int comps = 0;
  while (members != 0) {
    ++comps;
    int start = 0;
    while ((members & (1u << start)) == 0)
      ++start;
    std::array<int, 8> stack{};
    int top = 0;
    stack[static_cast<std::size_t>(top++)] = start;
    members &= static_cast<uint8_t>(~(1u << start));
    while (top > 0) {
      const int v = stack[static_cast<std::size_t>(--top)];
      for (int bit = 0; bit < 3; ++bit) {
        const int nb = v ^ (1 << bit);
        if ((members & (1u << nb)) != 0) {
          members &= static_cast<uint8_t>(~(1u << nb));
          stack[static_cast<std::size_t>(top++)] = nb;
        }
      }
    }
  }
  return comps;
}

template <std::size_t K>
Vec3 interface_centroid(const std::array<int, K>& verts, const std::array<Vec3, 8>& lattice,
                        const std::array<int64_t, 8>& corner_labels) noexcept {
  Vec3 sum{0.0, 0.0, 0.0};
  int count = 0;
  for (std::size_t a = 0; a < K; ++a) {
    for (std::size_t b = a + 1; b < K; ++b) {
      const std::size_t va = static_cast<std::size_t>(verts[a]);
      const std::size_t vb = static_cast<std::size_t>(verts[b]);
      if (corner_labels[va] != corner_labels[vb]) {
        sum = sum + (0.5 * (lattice[va] + lattice[vb]));
        ++count;
      }
    }
  }
  const double inv = 1.0 / static_cast<double>(count);
  return inv * sum;
}

Vec3 tet_dual_position(const std::array<int, 4>& tet, const std::array<Vec3, 8>& lattice,
                       const std::array<int64_t, 8>& corner_labels) noexcept {
  std::array<int64_t, 4> u = {
      corner_labels[static_cast<std::size_t>(tet[0])],
      corner_labels[static_cast<std::size_t>(tet[1])],
      corner_labels[static_cast<std::size_t>(tet[2])],
      corner_labels[static_cast<std::size_t>(tet[3])],
  };
  std::sort(u.begin(), u.end());
  const auto unique_cnt = static_cast<int>(std::unique(u.begin(), u.end()) - u.begin());
  if (unique_cnt == 2) {
    return interface_centroid(tet, lattice, corner_labels);
  }
  if (unique_cnt == 3) {
    Vec3 sum{0.0, 0.0, 0.0};
    int triple_cnt = 0;
    for (const auto& lf : kTetFaces) {
      const std::array<int, 3> fl = {tet[static_cast<std::size_t>(lf[0])],
                                     tet[static_cast<std::size_t>(lf[1])],
                                     tet[static_cast<std::size_t>(lf[2])]};
      const int64_t l0 = corner_labels[static_cast<std::size_t>(fl[0])];
      const int64_t l1 = corner_labels[static_cast<std::size_t>(fl[1])];
      const int64_t l2 = corner_labels[static_cast<std::size_t>(fl[2])];
      if (l0 != l1 && l0 != l2 && l1 != l2) {
        sum = sum + interface_centroid(fl, lattice, corner_labels);
        ++triple_cnt;
      }
    }
    return (1.0 / static_cast<double>(triple_cnt)) * sum;
  }
  const Vec3 s =
      lattice[static_cast<std::size_t>(tet[0])] + lattice[static_cast<std::size_t>(tet[1])] +
      lattice[static_cast<std::size_t>(tet[2])] + lattice[static_cast<std::size_t>(tet[3])];
  return 0.25 * s;
}

template <std::size_t K>
void append_source_key(int64_t feature, const std::array<int, K>& local_verts,
                       const std::array<std::array<int64_t, 3>, 8>& src_coords,
                       std::vector<int64_t>& key_offsets, std::vector<int64_t>& key_data) {
  std::array<std::array<int64_t, 3>, K> sorted_coords{};
  for (std::size_t i = 0; i < K; ++i) {
    sorted_coords[i] = src_coords[static_cast<std::size_t>(local_verts[i])];
  }
  std::sort(sorted_coords.begin(), sorted_coords.end());
  key_data.push_back(feature);
  for (std::size_t i = 0; i < K; ++i) {
    key_data.push_back(sorted_coords[i][0]);
    key_data.push_back(sorted_coords[i][1]);
    key_data.push_back(sorted_coords[i][2]);
  }
  key_offsets.push_back(static_cast<int64_t>(key_data.size()));
}

struct EdgeKey2 {
  int64_t a;
  int64_t b;
  bool operator==(const EdgeKey2& o) const noexcept { return a == o.a && b == o.b; }
};

struct EdgeKey2Hash {
  std::size_t operator()(const EdgeKey2& k) const noexcept {
    std::size_t h = std::hash<int64_t>{}(k.a);
    h ^= std::hash<int64_t>{}(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct FaceKey3 {
  int64_t a;
  int64_t b;
  int64_t c;
  bool operator==(const FaceKey3& o) const noexcept { return a == o.a && b == o.b && c == o.c; }
};

struct FaceKey3Hash {
  std::size_t operator()(const FaceKey3& k) const noexcept {
    std::size_t h = std::hash<int64_t>{}(k.a);
    h ^= std::hash<int64_t>{}(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

// ------------------------------------------------ Dyadic exact 3D vector helpers

struct Dyadic3 {
  Dyadic x;
  Dyadic y;
  Dyadic z;
};

Dyadic3 dyadic_from_v3(Vec3 v) { return {Dyadic(v.x), Dyadic(v.y), Dyadic(v.z)}; }

Dyadic3 dyadic_sub(const Dyadic3& a, const Dyadic3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

Dyadic3 dyadic_add(const Dyadic3& a, const Dyadic3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

Dyadic3 dyadic_scale(const Dyadic& s, const Dyadic3& a) { return {s * a.x, s * a.y, s * a.z}; }

Dyadic3 dyadic_cross(const Dyadic3& a, const Dyadic3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

Dyadic dyadic_dot(const Dyadic3& a, const Dyadic3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Dyadic dyadic_from_int64(int64_t v) {
  if (v == 0) return Dyadic{};
  const uint64_t mag = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
  const std::array<uint32_t, 2> words = {static_cast<uint32_t>(mag & 0xffffffffULL),
                                         static_cast<uint32_t>(mag >> 32)};
  return Dyadic::integer(words.data(), words[1] != 0 ? 2 : 1, v < 0 ? -1 : 1);
}

// Exact Plucker ray-triangle crossing with origin = origin_s3 / 3.
// Returns +1, -1, 0, or kAmbiguousRay (2) when the ray hits an edge, vertex, or coplanar face.
constexpr int kDegenerateRayHit = 2;

int exact_face_ray_crossing_dyadic(const Dyadic3& origin_s3, const Dyadic3& dir, Vec3 p0, Vec3 p1,
                                   Vec3 p2) {
  const Dyadic three = dyadic_from_int64(3);
  const Dyadic nine = dyadic_from_int64(9);
  const Dyadic3 dp0 = dyadic_from_v3(p0);
  const Dyadic3 dp1 = dyadic_from_v3(p1);
  const Dyadic3 dp2 = dyadic_from_v3(p2);
  const Dyadic3 q0 = dyadic_sub(dyadic_scale(three, dp0), origin_s3);
  const Dyadic3 q1 = dyadic_sub(dyadic_scale(three, dp1), origin_s3);
  const Dyadic3 q2 = dyadic_sub(dyadic_scale(three, dp2), origin_s3);
  const Dyadic3 normal = dyadic_cross(dyadic_sub(dp1, dp0), dyadic_sub(dp2, dp0));
  const Dyadic denom = dyadic_dot(dir, normal);
  const Dyadic numer = dyadic_dot(q0, normal);  // 3 * true numer
  const int d_sgn = denom.sign();
  const int n_sgn = numer.sign();
  if (d_sgn == 0) return (n_sgn == 0) ? kDegenerateRayHit : 0;
  if (d_sgn > 0) {
    if (n_sgn <= 0) return 0;
    const Dyadic w0 = dyadic_dot(dir, dyadic_cross(q1, q2));  // 9 * true w0
    const int s0 = w0.sign();
    if (s0 < 0) return 0;
    const Dyadic w1 = dyadic_dot(dir, dyadic_cross(q2, q0));
    const int s1 = w1.sign();
    if (s1 < 0) return 0;
    const Dyadic w2 = nine * denom - w0 - w1;
    const int s2 = w2.sign();
    if (s2 < 0) return 0;
    return (s0 == 0 || s1 == 0 || s2 == 0) ? kDegenerateRayHit : 1;
  }
  if (n_sgn >= 0) return 0;
  const Dyadic w0 = dyadic_dot(dir, dyadic_cross(q1, q2));
  const int s0 = w0.sign();
  if (s0 > 0) return 0;
  const Dyadic w1 = dyadic_dot(dir, dyadic_cross(q2, q0));
  const int s1 = w1.sign();
  if (s1 > 0) return 0;
  const Dyadic w2 = nine * denom - w0 - w1;
  const int s2 = w2.sign();
  if (s2 > 0) return 0;
  return (s0 == 0 || s1 == 0 || s2 == 0) ? kDegenerateRayHit : -1;
}

// ------------------------------------------------ Shell-nesting AABB tree

struct NestBvhNode {
  std::array<double, 3> lo;
  std::array<double, 3> hi;
  int32_t left;
  int32_t right;
  int32_t start;
  int32_t end;
};

struct NestBvh {
  std::vector<int64_t> order;
  std::vector<NestBvhNode> nodes;
  std::vector<std::array<double, 3>> item_lo;
  std::vector<std::array<double, 3>> item_hi;
};

NestBvh build_nest_bvh(int64_t face_count, const double* points, const int64_t* faces) {
  NestBvh bvh;
  const std::size_t fc = static_cast<std::size_t>(face_count);
  bvh.order.resize(fc);
  std::iota(bvh.order.begin(), bvh.order.end(), int64_t{0});
  bvh.item_lo.resize(fc);
  bvh.item_hi.resize(fc);
  std::vector<std::array<double, 3>> centers(fc);
  for (std::size_t f = 0; f < fc; ++f) {
    const Vec3 a = load_v3(points, faces[3 * f]);
    const Vec3 b = load_v3(points, faces[3 * f + 1]);
    const Vec3 c = load_v3(points, faces[3 * f + 2]);
    bvh.item_lo[f] = {std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}),
                      std::min({a.z, b.z, c.z})};
    bvh.item_hi[f] = {std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}),
                      std::max({a.z, b.z, c.z})};
    centers[f] = {0.5 * (bvh.item_lo[f][0] + bvh.item_hi[f][0]),
                  0.5 * (bvh.item_lo[f][1] + bvh.item_hi[f][1]),
                  0.5 * (bvh.item_lo[f][2] + bvh.item_hi[f][2])};
  }
  if (fc == 0) return bvh;

  struct Frame {
    int32_t start;
    int32_t end;
    int32_t parent;
    int side;
  };
  bvh.nodes.reserve(fc * 2);
  std::vector<Frame> stack;
  stack.push_back({0, static_cast<int32_t>(fc), -1, 0});
  while (!stack.empty()) {
    const Frame fr = stack.back();
    stack.pop_back();
    const int32_t nid = static_cast<int32_t>(bvh.nodes.size());
    NestBvhNode node{};
    node.lo = {kDoubleMax, kDoubleMax, kDoubleMax};
    node.hi = {-kDoubleMax, -kDoubleMax, -kDoubleMax};
    node.left = -1;
    node.right = -1;
    node.start = fr.start;
    node.end = fr.end;
    for (int32_t idx = fr.start; idx < fr.end; ++idx) {
      const std::size_t fi = static_cast<std::size_t>(bvh.order[static_cast<std::size_t>(idx)]);
      for (int axis = 0; axis < 3; ++axis) {
        node.lo[static_cast<std::size_t>(axis)] =
            std::min(node.lo[static_cast<std::size_t>(axis)],
                     bvh.item_lo[fi][static_cast<std::size_t>(axis)]);
        node.hi[static_cast<std::size_t>(axis)] =
            std::max(node.hi[static_cast<std::size_t>(axis)],
                     bvh.item_hi[fi][static_cast<std::size_t>(axis)]);
      }
    }
    bvh.nodes.push_back(node);
    if (fr.parent >= 0) {
      if (fr.side == 0) {
        bvh.nodes[static_cast<std::size_t>(fr.parent)].left = nid;
      } else {
        bvh.nodes[static_cast<std::size_t>(fr.parent)].right = nid;
      }
    }
    if (fr.end - fr.start > 8) {
      int best_axis = 0;
      double best_span = node.hi[0] - node.lo[0];
      for (int axis = 1; axis < 3; ++axis) {
        const double span =
            node.hi[static_cast<std::size_t>(axis)] - node.lo[static_cast<std::size_t>(axis)];
        if (span > best_span) {
          best_span = span;
          best_axis = axis;
        }
      }
      const int32_t mid = fr.start + (fr.end - fr.start) / 2;
      std::nth_element(
          bvh.order.begin() + fr.start, bvh.order.begin() + mid, bvh.order.begin() + fr.end,
          [&](int64_t a, int64_t b) {
            return centers[static_cast<std::size_t>(a)][static_cast<std::size_t>(best_axis)] <
                   centers[static_cast<std::size_t>(b)][static_cast<std::size_t>(best_axis)];
          });
      stack.push_back({mid, fr.end, nid, 1});
      stack.push_back({fr.start, mid, nid, 0});
    }
  }
  return bvh;
}

bool ray_hits_box_conservative(const std::array<double, 3>& o_lo, const std::array<double, 3>& o_hi,
                               const std::array<double, 3>& d_lo, const std::array<double, 3>& d_hi,
                               const std::array<double, 3>& b_lo,
                               const std::array<double, 3>& b_hi) noexcept {
  constexpr double kLowerScale = 1.0 - 8.0 * kEps;
  constexpr double kUpperScale = 1.0 + 8.0 * kEps;
  constexpr double kTinyPad = 16.0 * kTiny;
  double t_low = 0.0;
  double t_high = std::numeric_limits<double>::infinity();
  for (int axis = 0; axis < 3; ++axis) {
    const std::size_t a = static_cast<std::size_t>(axis);
    const double dl_raw = d_lo[a];
    const double dh_raw = d_hi[a];
    if (dl_raw == 0.0 && dh_raw == 0.0) {
      if (!(b_lo[a] <= o_hi[a] && o_lo[a] <= b_hi[a])) return false;
      continue;
    }
    double dl = 0.0;
    double dh = 0.0;
    double ol = 0.0;
    double oh = 0.0;
    double lo = 0.0;
    double hi = 0.0;
    if (dl_raw > 0.0) {
      dl = dl_raw;
      dh = dh_raw;
      ol = o_lo[a];
      oh = o_hi[a];
      lo = b_lo[a];
      hi = b_hi[a];
    } else if (dh_raw < 0.0) {
      dl = -dh_raw;
      dh = -dl_raw;
      ol = -o_hi[a];
      oh = -o_lo[a];
      lo = -b_hi[a];
      hi = -b_lo[a];
    } else {
      continue;
    }
    if (!(hi >= ol)) return false;
    const double raw_t0 = (lo > oh ? lo - oh : 0.0) / dh;
    const double t0 = std::isfinite(raw_t0) ? std::max(0.0, raw_t0 * kLowerScale - kTinyPad) : 0.0;
    const double raw_t1 = (hi >= ol ? hi - ol : 0.0) / dl;
    const double t1 = std::isfinite(raw_t1) ? (raw_t1 * kUpperScale + kTinyPad)
                                            : std::numeric_limits<double>::infinity();
    t_low = std::max(t_low, t0);
    t_high = std::min(t_high, t1);
    if (t_low > t_high) return false;
  }
  return t_low <= t_high;
}

inline double perm3_abs(Vec3 u, Vec3 v, Vec3 w) noexcept {
  return u.x * (v.y * w.z + v.z * w.y) + u.y * (v.z * w.x + v.x * w.z) +
         u.z * (v.x * w.y + v.y * w.x);
}

void det3_with_bound(Vec3 u, Vec3 v, Vec3 w, Vec3 eu, Vec3 ev, Vec3 ew, double& out_det,
                     double& out_bound) noexcept {
  out_det =
      u.x * (v.y * w.z - v.z * w.y) + u.y * (v.z * w.x - v.x * w.z) + u.z * (v.x * w.y - v.y * w.x);
  const Vec3 ua{std::fabs(u.x), std::fabs(u.y), std::fabs(u.z)};
  const Vec3 va{std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)};
  const Vec3 wa{std::fabs(w.x), std::fabs(w.y), std::fabs(w.z)};
  const Vec3 u_hi = ua + eu;
  const Vec3 v_hi = va + ev;
  const Vec3 w_hi = wa + ew;
  const double perm = perm3_abs(ua, va, wa);
  const double pert =
      perm3_abs(eu, v_hi, w_hi) + perm3_abs(u_hi, ev, w_hi) + perm3_abs(u_hi, v_hi, ew);
  const double eta = std::numeric_limits<double>::denorm_min();
  const double underflow =
      16.0 * eta *
      ((u_hi.x + u_hi.y + u_hi.z) + (v_hi.x + v_hi.y + v_hi.z) + (w_hi.x + w_hi.y + w_hi.z));
  out_bound = 16.0 * kEps * perm + 2.0 * pert + underflow + 16.0 * kTiny;
}

// ------------------------------------------------ Point-triangle & edge-edge distance

double point_segment_sq_dist(Vec3 p, Vec3 a, Vec3 b) noexcept {
  const Vec3 ab = b - a;
  const Vec3 ap = p - a;
  const double denom = dot3(ab, ab);
  if (!(denom > 0.0)) return dot3(ap, ap);
  const double t = std::clamp(dot3(ap, ab) / denom, 0.0, 1.0);
  const Vec3 diff = ap - t * ab;
  return std::max(0.0, dot3(diff, diff));
}

double point_triangle_sq_dist(Vec3 p, Vec3 a, Vec3 b, Vec3 c) noexcept {
  // Ericson, Real-Time Collision Detection, Section 5.1.5.
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;
  const double d1 = dot3(ab, ap);
  const double d2 = dot3(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) return std::max(0.0, dot3(ap, ap));

  const Vec3 bp = p - b;
  const double d3 = dot3(ab, bp);
  const double d4 = dot3(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) return std::max(0.0, dot3(bp, bp));

  const double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    const double v = d1 / (d1 - d3);
    const Vec3 diff = p - (a + v * ab);
    return std::max(0.0, dot3(diff, diff));
  }

  const Vec3 cp = p - c;
  const double d5 = dot3(ab, cp);
  const double d6 = dot3(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) return std::max(0.0, dot3(cp, cp));

  const double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    const double w = d2 / (d2 - d6);
    const Vec3 diff = p - (a + w * ac);
    return std::max(0.0, dot3(diff, diff));
  }

  const double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const Vec3 diff = p - (b + w * (c - b));
    return std::max(0.0, dot3(diff, diff));
  }

  const double denom = va + vb + vc;
  if (!(denom > 0.0)) {
    return std::min({point_segment_sq_dist(p, a, b), point_segment_sq_dist(p, b, c),
                     point_segment_sq_dist(p, c, a)});
  }
  const double inv = 1.0 / denom;
  const double v = vb * inv;
  const double w = vc * inv;
  const Vec3 diff = p - (a + v * ab + w * ac);
  return std::max(0.0, dot3(diff, diff));
}

double segment_segment_sq_dist(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2) noexcept {
  // Check interior optimum of quadratic ||(p1 + s*d1) - (p2 + t*d2)||^2 and
  // compare with all 4 boundary endpoint-segment distances for complete
  // robustness on parallel or nearly parallel edges.
  const Vec3 d1 = q1 - p1;
  const Vec3 d2 = q2 - p2;
  const Vec3 r = p1 - p2;
  const double a = dot3(d1, d1);
  const double e = dot3(d2, d2);
  const double f = dot3(d2, r);
  const double c = dot3(d1, r);
  const double b = dot3(d1, d2);
  const double denom = a * e - b * b;

  double best = std::min({point_segment_sq_dist(p1, p2, q2), point_segment_sq_dist(q1, p2, q2),
                          point_segment_sq_dist(p2, p1, q1), point_segment_sq_dist(q2, p1, q1)});
  if (denom > 0.0) {
    const double s = (b * f - c * e) / denom;
    const double t = (a * f - b * c) / denom;
    if (s > 0.0 && s < 1.0 && t > 0.0 && t < 1.0) {
      const Vec3 diff = (p1 + s * d1) - (p2 + t * d2);
      best = std::min(best, std::max(0.0, dot3(diff, diff)));
    }
  }
  return best;
}

// ------------------------------------------------ Minimum-norm SVD least squares (m <= n)

// Deterministic minimum-norm full-row-rank solve of J x = b where J is (m, n), m <= n.
// Uses Householder QR on J^T (n x m) -> J^T = Q R, then one-sided Jacobi SVD on R^T (m x m).
// Returns false if rank < m (using np.linalg.lstsq rcond=None cutoff max(m, n) * eps * s_max)
// or if any nonfinite value is encountered.
bool min_norm_full_row_rank_solve(int64_t m, int64_t n, const std::vector<double>& j_mat,
                                  const std::vector<double>& rhs, std::vector<double>& out_x) {
  if (m <= 0) {
    out_x.assign(static_cast<std::size_t>(n), 0.0);
    return true;
  }
  if (n < m) return false;
  const std::size_t ms = static_cast<std::size_t>(m);
  const std::size_t ns = static_cast<std::size_t>(n);

  // Build A = J^T of shape (n, m) in row-major order.
  std::vector<double> a(ns * ms, 0.0);
  for (std::size_t r = 0; r < ms; ++r) {
    for (std::size_t c = 0; c < ns; ++c) {
      a[c * ms + r] = j_mat[r * ns + c];
    }
  }

  // Householder QR of A (n x m): store Householder vectors in columns of `h_vecs` and betas.
  std::vector<std::vector<double>> h_vecs(ms);
  std::vector<double> h_betas(ms, 0.0);
  for (std::size_t k = 0; k < ms; ++k) {
    double norm_sq = 0.0;
    for (std::size_t i = k; i < ns; ++i) {
      const double v = a[i * ms + k];
      norm_sq += v * v;
    }
    const double norm = std::sqrt(norm_sq);
    if (!std::isfinite(norm)) return false;
    if (norm == 0.0) {
      h_betas[k] = 0.0;
      continue;
    }
    const double x0 = a[k * ms + k];
    const double alpha = (x0 >= 0.0) ? -norm : norm;
    std::vector<double> v(ns - k, 0.0);
    v[0] = x0 - alpha;
    for (std::size_t i = k + 1; i < ns; ++i)
      v[i - k] = a[i * ms + k];
    double v_norm_sq = 0.0;
    for (double vi : v)
      v_norm_sq += vi * vi;
    if (!(v_norm_sq > 0.0) || !std::isfinite(v_norm_sq)) return false;
    const double beta = 2.0 / v_norm_sq;
    a[k * ms + k] = alpha;
    for (std::size_t i = k + 1; i < ns; ++i)
      a[i * ms + k] = 0.0;
    for (std::size_t j = k + 1; j < ms; ++j) {
      double dot = 0.0;
      for (std::size_t i = k; i < ns; ++i)
        dot += v[i - k] * a[i * ms + j];
      const double scale = beta * dot;
      for (std::size_t i = k; i < ns; ++i)
        a[i * ms + j] -= scale * v[i - k];
    }
    h_vecs[k] = std::move(v);
    h_betas[k] = beta;
  }

  // Extract B = R^T (m x m lower triangular).
  // We compute one-sided Jacobi SVD of B: B * V = U_scaled (orthogonal columns of norms s_j).
  std::vector<double> b_mat(ms * ms, 0.0);
  for (std::size_t r = 0; r < ms; ++r) {
    for (std::size_t c = 0; c <= r; ++c) {
      b_mat[r * ms + c] = a[c * ms + r];
    }
  }
  std::vector<double> v_mat(ms * ms, 0.0);
  for (std::size_t i = 0; i < ms; ++i)
    v_mat[i * ms + i] = 1.0;

  constexpr int kMaxSweeps = 64;
  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    bool rotated = false;
    for (std::size_t p = 0; p < ms; ++p) {
      for (std::size_t q = p + 1; q < ms; ++q) {
        double app = 0.0;
        double aqq = 0.0;
        double apq = 0.0;
        for (std::size_t r = 0; r < ms; ++r) {
          const double bp = b_mat[r * ms + p];
          const double bq = b_mat[r * ms + q];
          app += bp * bp;
          aqq += bq * bq;
          apq += bp * bq;
        }
        if (std::fabs(apq) <= 1e-15 * std::sqrt(app * aqq)) continue;
        rotated = true;
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double cs = 1.0 / std::sqrt(1.0 + t * t);
        const double sn = t * cs;
        for (std::size_t r = 0; r < ms; ++r) {
          const double bp = b_mat[r * ms + p];
          const double bq = b_mat[r * ms + q];
          b_mat[r * ms + p] = cs * bp - sn * bq;
          b_mat[r * ms + q] = sn * bp + cs * bq;
        }
        for (std::size_t r = 0; r < ms; ++r) {
          const double vp = v_mat[r * ms + p];
          const double vq = v_mat[r * ms + q];
          v_mat[r * ms + p] = cs * vp - sn * vq;
          v_mat[r * ms + q] = sn * vp + cs * vq;
        }
      }
    }
    if (!rotated) break;
  }

  std::vector<double> sigma(ms, 0.0);
  double s_max = 0.0;
  for (std::size_t j = 0; j < ms; ++j) {
    double sq = 0.0;
    for (std::size_t r = 0; r < ms; ++r) {
      const double u_rj = b_mat[r * ms + j];
      sq += u_rj * u_rj;
    }
    sigma[j] = std::sqrt(sq);
    if (!std::isfinite(sigma[j])) return false;
    s_max = std::max(s_max, sigma[j]);
  }
  const double cutoff = static_cast<double>(std::max(ms, ns)) * kEps * s_max;
  if (!(s_max > 0.0)) return false;
  for (std::size_t j = 0; j < ms; ++j) {
    if (sigma[j] <= cutoff) return false;  // rank < m
  }

  // y = V * diag(1 / sigma^2) * (U_scaled^T * rhs) solves R^T y = rhs.
  std::vector<double> ut_b(ms, 0.0);
  for (std::size_t j = 0; j < ms; ++j) {
    double dot = 0.0;
    for (std::size_t r = 0; r < ms; ++r)
      dot += b_mat[r * ms + j] * rhs[r];
    ut_b[j] = dot / (sigma[j] * sigma[j]);
  }
  std::vector<double> y(ms, 0.0);
  for (std::size_t i = 0; i < ms; ++i) {
    double sum = 0.0;
    for (std::size_t j = 0; j < ms; ++j)
      sum += v_mat[i * ms + j] * ut_b[j];
    y[i] = sum;
  }

  // x = Q * [y; 0] by applying Householder reflectors in reverse order.
  out_x.assign(ns, 0.0);
  for (std::size_t i = 0; i < ms; ++i)
    out_x[i] = y[i];
  for (std::size_t k = ms; k-- > 0;) {
    if (h_betas[k] == 0.0) continue;
    const auto& v = h_vecs[k];
    double dot = 0.0;
    for (std::size_t i = k; i < ns; ++i)
      dot += v[i - k] * out_x[i];
    const double scale = h_betas[k] * dot;
    for (std::size_t i = k; i < ns; ++i)
      out_x[i] -= scale * v[i - k];
  }
  for (double val : out_x) {
    if (!std::isfinite(val)) return false;
  }
  return true;
}

}  // namespace

// ------------------------------------------------ 1. Freudenthal Extraction

int32_t freudenthal_extract(int64_t nx, int64_t ny, int64_t nz, const int64_t* labels,
                            const double* affine_3x4, const int64_t* lattice_offset,
                            int64_t max_vertices, int64_t max_faces, int64_t max_key_data,
                            int64_t* out_ambiguous_cells, int64_t* out_multi_label_tets,
                            int64_t* out_vertex_count, int64_t* out_face_count,
                            int64_t* out_key_data_len, double* out_positions, int64_t* out_faces,
                            int64_t* out_face_labels, int64_t* out_source_key_offsets,
                            int64_t* out_source_key_data) {
  if (nx < 0 || ny < 0 || nz < 0 || max_vertices < 0 || max_faces < 0 || max_key_data < 0 ||
      labels == nullptr || affine_3x4 == nullptr || lattice_offset == nullptr ||
      out_ambiguous_cells == nullptr || out_multi_label_tets == nullptr ||
      out_vertex_count == nullptr || out_face_count == nullptr || out_key_data_len == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!addressable(nx, ny, sizeof(int64_t))) return PHX_MC_RANGE_ERROR;
  if (!addressable(nx * ny, nz, sizeof(int64_t))) return PHX_MC_RANGE_ERROR;
  for (int i = 0; i < 12; ++i) {
    if (!std::isfinite(affine_3x4[i])) return PHX_MC_NONFINITE_INPUT;
  }
  if (max_vertices > 0 && (out_positions == nullptr || out_source_key_offsets == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_faces > 0 && (out_faces == nullptr || out_face_labels == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (max_key_data > 0 && out_source_key_data == nullptr) return PHX_MC_INVALID_ARGUMENT;

  if (nx < 2 || ny < 2 || nz < 2) {
    *out_ambiguous_cells = 0;
    *out_multi_label_tets = 0;
    *out_vertex_count = 0;
    *out_face_count = 0;
    *out_key_data_len = 0;
    if (out_source_key_offsets != nullptr) out_source_key_offsets[0] = 0;
    return PHX_MC_OK;
  }

  std::vector<Vec3> positions;
  std::vector<int64_t> key_offsets;
  key_offsets.push_back(0);
  std::vector<int64_t> key_data;
  std::vector<std::array<int64_t, 3>> faces;
  std::vector<std::array<int64_t, 2>> face_labels;
  std::unordered_map<EdgeKey2, int64_t, EdgeKey2Hash> edge_verts;
  std::unordered_map<FaceKey3, int64_t, FaceKey3Hash> face_verts;

  int64_t ambiguous_cells = 0;
  int64_t multi_label_tets = 0;

  const auto ravel = [&](int64_t x, int64_t y, int64_t z) noexcept -> int64_t {
    return (x * ny + y) * nz + z;
  };

  for (int64_t i = 0; i + 1 < nx; ++i) {
    for (int64_t j = 0; j + 1 < ny; ++j) {
      for (int64_t k = 0; k + 1 < nz; ++k) {
        std::array<int64_t, 8> corner_idx{};
        std::array<int64_t, 8> corner_labels{};
        std::array<Vec3, 8> lattice{};
        std::array<std::array<int64_t, 3>, 8> src_coords{};

        for (std::size_t c = 0; c < 8; ++c) {
          const int64_t cx = i + kCubeCorners[c][0];
          const int64_t cy = j + kCubeCorners[c][1];
          const int64_t cz = k + kCubeCorners[c][2];
          corner_idx[c] = ravel(cx, cy, cz);
          corner_labels[c] = labels[static_cast<std::size_t>(corner_idx[c])];
          src_coords[c] = {cx - 1 + lattice_offset[0], cy - 1 + lattice_offset[1],
                           cz - 1 + lattice_offset[2]};
          const double fx = static_cast<double>(cx) - 1.0;
          const double fy = static_cast<double>(cy) - 1.0;
          const double fz = static_cast<double>(cz) - 1.0;
          lattice[c] = {
              affine_3x4[0] * fx + affine_3x4[1] * fy + affine_3x4[2] * fz + affine_3x4[3],
              affine_3x4[4] * fx + affine_3x4[5] * fy + affine_3x4[6] * fz + affine_3x4[7],
              affine_3x4[8] * fx + affine_3x4[9] * fy + affine_3x4[10] * fz + affine_3x4[11],
          };
        }

        // Cube ambiguity check
        std::array<int64_t, 8> uniq = corner_labels;
        std::sort(uniq.begin(), uniq.end());
        const auto uniq_end = std::unique(uniq.begin(), uniq.end());
        const std::size_t uniq_count = static_cast<std::size_t>(uniq_end - uniq.begin());
        if (uniq_count == 1) continue;

        bool disconnected = false;
        if (uniq_count < 3) {
          for (std::size_t u = 0; u < uniq_count; ++u) {
            if (cube_label_components(corner_labels, uniq[u]) > 1) {
              disconnected = true;
              break;
            }
          }
        }
        if (uniq_count >= 3 || disconnected) ++ambiguous_cells;

        for (const auto& perm : kTetPerms) {
          std::array<int, 3> cur = {0, 0, 0};
          std::array<int, 4> local_tet{};
          local_tet[0] = 0;
          for (int step = 0; step < 3; ++step) {
            cur[static_cast<std::size_t>(perm[static_cast<std::size_t>(step)])] += 1;
            local_tet[static_cast<std::size_t>(step + 1)] = cur[0] * 4 + cur[1] * 2 + cur[2];
          }
          std::array<int64_t, 4> tl = {
              corner_labels[static_cast<std::size_t>(local_tet[0])],
              corner_labels[static_cast<std::size_t>(local_tet[1])],
              corner_labels[static_cast<std::size_t>(local_tet[2])],
              corner_labels[static_cast<std::size_t>(local_tet[3])],
          };
          std::array<int64_t, 4> tl_sorted = tl;
          std::sort(tl_sorted.begin(), tl_sorted.end());
          const auto tl_uniq =
              static_cast<int>(std::unique(tl_sorted.begin(), tl_sorted.end()) - tl_sorted.begin());
          if (tl_uniq >= 3) ++multi_label_tets;
          if (tl_uniq == 1) continue;

          const int64_t center = static_cast<int64_t>(positions.size());
          positions.push_back(tet_dual_position(local_tet, lattice, corner_labels));
          append_source_key(3, local_tet, src_coords, key_offsets, key_data);

          for (const auto& lf : kTetFaces) {
            const std::array<int, 3> face_local = {
                local_tet[static_cast<std::size_t>(lf[0])],
                local_tet[static_cast<std::size_t>(lf[1])],
                local_tet[static_cast<std::size_t>(lf[2])],
            };
            std::array<std::pair<int, int>, 3> diff_edges{};
            int diff_count = 0;
            for (const auto& fe : kFaceEdges) {
              const int fl0 = face_local[static_cast<std::size_t>(fe[0])];
              const int fl1 = face_local[static_cast<std::size_t>(fe[1])];
              if (corner_labels[static_cast<std::size_t>(fl0)] !=
                  corner_labels[static_cast<std::size_t>(fl1)]) {
                diff_edges[static_cast<std::size_t>(diff_count++)] = {fl0, fl1};
              }
            }
            if (diff_count == 0) continue;

            std::array<int64_t, 3> pf = {
                corner_idx[static_cast<std::size_t>(face_local[0])],
                corner_idx[static_cast<std::size_t>(face_local[1])],
                corner_idx[static_cast<std::size_t>(face_local[2])],
            };
            std::sort(pf.begin(), pf.end());
            const FaceKey3 fk{pf[0], pf[1], pf[2]};
            int64_t face_center = -1;
            const auto fit = face_verts.find(fk);
            if (fit != face_verts.end()) {
              face_center = fit->second;
            } else {
              face_center = static_cast<int64_t>(positions.size());
              positions.push_back(interface_centroid(face_local, lattice, corner_labels));
              append_source_key(2, face_local, src_coords, key_offsets, key_data);
              face_verts.emplace(fk, face_center);
            }

            for (int d = 0; d < diff_count; ++d) {
              const int fl0 = diff_edges[static_cast<std::size_t>(d)].first;
              const int fl1 = diff_edges[static_cast<std::size_t>(d)].second;
              const int64_t g0 = corner_idx[static_cast<std::size_t>(fl0)];
              const int64_t g1 = corner_idx[static_cast<std::size_t>(fl1)];
              const EdgeKey2 ek = g0 < g1 ? EdgeKey2{g0, g1} : EdgeKey2{g1, g0};
              int64_t edge_center = -1;
              const auto eit = edge_verts.find(ek);
              if (eit != edge_verts.end()) {
                edge_center = eit->second;
              } else {
                edge_center = static_cast<int64_t>(positions.size());
                positions.push_back(0.5 * (lattice[static_cast<std::size_t>(fl0)] +
                                           lattice[static_cast<std::size_t>(fl1)]));
                const std::array<int, 2> edge_pair = {fl0, fl1};
                append_source_key(1, edge_pair, src_coords, key_offsets, key_data);
                edge_verts.emplace(ek, edge_center);
              }

              const int64_t l0 = corner_labels[static_cast<std::size_t>(fl0)];
              const int64_t l1 = corner_labels[static_cast<std::size_t>(fl1)];
              const int64_t left = std::min(l0, l1);
              const int64_t right = std::max(l0, l1);
              const int left_v = (l0 == left) ? fl0 : fl1;
              const int right_v = (l0 == left) ? fl1 : fl0;

              std::array<int64_t, 3> tri = {edge_center, face_center, center};
              const Vec3 p0 = positions[static_cast<std::size_t>(tri[0])];
              const Vec3 p1 = positions[static_cast<std::size_t>(tri[1])];
              const Vec3 p2 = positions[static_cast<std::size_t>(tri[2])];
              const Vec3 dir = lattice[static_cast<std::size_t>(right_v)] -
                               lattice[static_cast<std::size_t>(left_v)];
              if (dot3(cross3(p1 - p0, p2 - p0), dir) < 0.0) {
                std::swap(tri[1], tri[2]);
              }
              faces.push_back(tri);
              face_labels.push_back({left, right});
            }
          }
        }
      }
    }
  }

  *out_ambiguous_cells = ambiguous_cells;
  *out_multi_label_tets = multi_label_tets;
  *out_vertex_count = static_cast<int64_t>(positions.size());
  *out_face_count = static_cast<int64_t>(faces.size());
  *out_key_data_len = static_cast<int64_t>(key_data.size());

  if (static_cast<int64_t>(positions.size()) > max_vertices ||
      static_cast<int64_t>(faces.size()) > max_faces ||
      static_cast<int64_t>(key_data.size()) > max_key_data) {
    return PHX_MC_CAPACITY_EXCEEDED;
  }

  for (std::size_t i = 0; i < positions.size(); ++i) {
    out_positions[3 * i] = positions[i].x;
    out_positions[3 * i + 1] = positions[i].y;
    out_positions[3 * i + 2] = positions[i].z;
  }
  for (std::size_t i = 0; i < faces.size(); ++i) {
    out_faces[3 * i] = faces[i][0];
    out_faces[3 * i + 1] = faces[i][1];
    out_faces[3 * i + 2] = faces[i][2];
    out_face_labels[2 * i] = face_labels[i][0];
    out_face_labels[2 * i + 1] = face_labels[i][1];
  }
  if (out_source_key_offsets != nullptr) {
    for (std::size_t i = 0; i < key_offsets.size(); ++i) {
      out_source_key_offsets[i] = key_offsets[i];
    }
  }
  for (std::size_t i = 0; i < key_data.size(); ++i) {
    out_source_key_data[i] = key_data[i];
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 2. Region Cycles

int32_t region_cycles(int64_t face_count, int64_t edge_count, int64_t region_count,
                      const int64_t* labels, const int64_t* face_edges,
                      const int64_t* face_edge_signs, const uint8_t* region_finite,
                      int64_t* out_inconsistent_edges, int64_t* out_open_edges) {
  if (face_count < 0 || edge_count < 0 || region_count < 0 || out_inconsistent_edges == nullptr ||
      out_open_edges == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (face_count > 0 &&
      (labels == nullptr || face_edges == nullptr || face_edge_signs == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (region_count > 0 && region_finite == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (face_count == 0 || edge_count == 0 || region_count == 0) {
    *out_inconsistent_edges = 0;
    *out_open_edges = 0;
    return PHX_MC_OK;
  }

  struct Inc {
    int64_t edge;
    int64_t region;
    int64_t sign;
  };
  std::vector<Inc> entries;
  entries.reserve(static_cast<std::size_t>(face_count) * 6);
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t l0 = labels[2 * f];
    const int64_t l1 = labels[2 * f + 1];
    if (l0 < 0 || l0 >= region_count || l1 < 0 || l1 >= region_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const bool f0 = (region_finite[l0] != 0);
    const bool f1 = (region_finite[l1] != 0);
    for (int k = 0; k < 3; ++k) {
      const int64_t e = face_edges[3 * f + k];
      const int64_t s = face_edge_signs[3 * f + k];
      if (e < 0 || e >= edge_count) return PHX_MC_INVALID_ARGUMENT;
      if (f0) entries.push_back({e, l0, s});
      if (f1) entries.push_back({e, l1, -s});
    }
  }
  std::sort(entries.begin(), entries.end(), [](const Inc& a, const Inc& b) {
    return a.edge != b.edge ? a.edge < b.edge : a.region < b.region;
  });

  std::vector<uint8_t> edge_open(static_cast<std::size_t>(edge_count), 0);
  std::vector<uint8_t> edge_inconsistent(static_cast<std::size_t>(edge_count), 0);

  std::size_t i = 0;
  while (i < entries.size()) {
    const int64_t e = entries[i].edge;
    const int64_t r = entries[i].region;
    int64_t sum = 0;
    int64_t cnt = 0;
    while (i < entries.size() && entries[i].edge == e && entries[i].region == r) {
      sum += entries[i].sign;
      ++cnt;
      ++i;
    }
    if ((cnt & 1) != 0) {
      edge_open[static_cast<std::size_t>(e)] = 1;
    } else if (sum != 0) {
      edge_inconsistent[static_cast<std::size_t>(e)] = 1;
    }
  }

  int64_t open_cnt = 0;
  int64_t inc_cnt = 0;
  for (int64_t e = 0; e < edge_count; ++e) {
    if (edge_open[static_cast<std::size_t>(e)] != 0) ++open_cnt;
    if (edge_inconsistent[static_cast<std::size_t>(e)] != 0) ++inc_cnt;
  }
  *out_inconsistent_edges = inc_cnt;
  *out_open_edges = open_cnt;
  return PHX_MC_OK;
}

// ------------------------------------------------ 3. Edge Wedges

int32_t edge_wedges(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                    int64_t edge_width, int64_t region_count, const double* points,
                    const int64_t* faces, const int64_t* labels, const int64_t* edges,
                    const int64_t* edge_faces, const int64_t* edge_signs,
                    const uint8_t* region_finite, int64_t max_links,
                    int64_t* out_inconsistent_edges, int64_t* out_uncertain_edges,
                    uint8_t* out_border, int64_t* out_link_count, int64_t* out_links) {
  if (vertex_count < 0 || face_count < 0 || edge_count < 0 || edge_width < 0 || region_count < 0 ||
      max_links < 0 || out_inconsistent_edges == nullptr || out_uncertain_edges == nullptr ||
      out_link_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (vertex_count > 0 && points == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (face_count > 0 && (faces == nullptr || labels == nullptr)) return PHX_MC_INVALID_ARGUMENT;
  if (edge_count > 0 && (edges == nullptr || edge_faces == nullptr || edge_signs == nullptr ||
                         out_border == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (region_count > 0 && region_finite == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (max_links > 0 && out_links == nullptr) return PHX_MC_INVALID_ARGUMENT;

  for (int64_t v = 0; v < vertex_count * 3; ++v) {
    if (!std::isfinite(points[v])) return PHX_MC_NONFINITE_INPUT;
    if (!coordinate_in_domain(points[v])) return PHX_MC_RANGE_ERROR;
  }

  int64_t inconsistent_edges = 0;
  int64_t uncertain_edges = 0;
  std::vector<std::pair<int64_t, int64_t>> links;
  links.reserve(static_cast<std::size_t>(edge_count) * 3);

  std::vector<int64_t> local_f;
  std::vector<int64_t> local_s;
  std::vector<int64_t> opp;
  std::vector<int> sigma;
  std::vector<int> group;
  std::vector<int> key;
  std::vector<std::size_t> order;

  for (int64_t e = 0; e < edge_count; ++e) {
    out_border[e] = 0;
    const int64_t v0 = edges[2 * e];
    const int64_t v1 = edges[2 * e + 1];
    if (v0 < 0 || v0 >= vertex_count || v1 < 0 || v1 >= vertex_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    local_f.clear();
    local_s.clear();
    for (int64_t k = 0; k < edge_width; ++k) {
      const int64_t f = edge_faces[e * edge_width + k];
      if (f < 0) break;
      if (f >= face_count) return PHX_MC_INVALID_ARGUMENT;
      local_f.push_back(f);
      local_s.push_back(edge_signs[e * edge_width + k]);
    }
    const std::size_t w = local_f.size();
    if (w == 0) continue;

    order.resize(w);
    std::iota(order.begin(), order.end(), std::size_t{0});
    bool certain = true;

    if (w >= 3) {
      opp.resize(w);
      for (std::size_t k = 0; k < w; ++k) {
        const int64_t f = local_f[k];
        int64_t o = faces[3 * f];
        for (int c = 0; c < 3; ++c) {
          const int64_t vc = faces[3 * f + c];
          if (vc != v0 && vc != v1) {
            o = vc;
            break;
          }
        }
        if (o < 0 || o >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
        opp[k] = o;
      }

      const double* p0 = points + 3 * v0;
      const double* p1 = points + 3 * v1;
      sigma.assign(w * w, 0);
      for (std::size_t a = 0; a < w; ++a) {
        const double* pa = points + 3 * opp[a];
        for (std::size_t b = 0; b < w; ++b) {
          if (a == b) continue;
          const double* pb = points + 3 * opp[b];
          sigma[a * w + b] = orient3d_filtered(p0, p1, pa, pb);
        }
      }

      const Vec3 u_vec = load_v3(points, v1) - load_v3(points, v0);
      const Vec3 r0_vec = load_v3(points, opp[0]) - load_v3(points, v0);
      const Vec3 nrm = cross3(u_vec, r0_vec);
      int drop_axis = 0;
      double best = std::fabs(nrm.x);
      if (std::fabs(nrm.y) > best) {
        best = std::fabs(nrm.y);
        drop_axis = 1;
      }
      if (std::fabs(nrm.z) > best) {
        drop_axis = 2;
      }
      // Try the largest-normal-component projection first, then fall back to the
      // remaining coordinate projections in case floating-point cross3 canceled.
      int ax0 = 0;
      int ax1 = 0;
      int side0 = 0;
      for (int attempt = 0; attempt < 3; ++attempt) {
        const int cand = (drop_axis + attempt) % 3;
        const int c0 = kProjAxes[static_cast<std::size_t>(cand)][0];
        const int c1 = kProjAxes[static_cast<std::size_t>(cand)][1];
        const std::array<double, 2> b2 = {p0[c0], p0[c1]};
        const std::array<double, 2> t2 = {p1[c0], p1[c1]};
        const std::array<double, 2> r2 = {points[3 * opp[0] + c0], points[3 * opp[0] + c1]};
        const int s = orient2d_filtered(b2.data(), t2.data(), r2.data());
        if (s != 0) {
          ax0 = c0;
          ax1 = c1;
          side0 = s;
          break;
        }
      }

      if (side0 == 0) {
        // Reference face 0 is collinear with the edge (degenerate): cyclic order is undefined.
        certain = false;
      } else {
        const std::array<double, 2> base2 = {p0[ax0], p0[ax1]};
        const std::array<double, 2> tip2 = {p1[ax0], p1[ax1]};
        group.resize(w);
        for (std::size_t k = 0; k < w; ++k) {
          const int ref = sigma[k];  // sigma[0 * w + k]
          if (ref > 0) {
            group[k] = 1;
          } else if (ref < 0) {
            group[k] = 3;
          } else {
            const std::array<double, 2> rk_2 = {points[3 * opp[k] + ax0], points[3 * opp[k] + ax1]};
            const int side_k = orient2d_filtered(base2.data(), tip2.data(), rk_2.data());
            if (side_k == 0) {
              // Face k is collinear with the edge (degenerate).
              certain = false;
              group[k] = 0;
            } else {
              group[k] = (side_k == side0) ? 0 : 2;
            }
          }
        }

        key.resize(w);
        for (std::size_t k = 0; k < w; ++k) {
          int rank = 0;
          for (std::size_t a = 0; a < w; ++a) {
            if (group[a] == group[k] && sigma[a * w + k] > 0) ++rank;
          }
          key[k] = group[k] * static_cast<int>(w) + rank;
        }
        std::stable_sort(order.begin(), order.end(),
                         [&](std::size_t a, std::size_t b) { return key[a] < key[b]; });
        if (certain) {
          for (std::size_t k = 0; k + 1 < w; ++k) {
            if (key[order[k]] == key[order[k + 1]]) {
              certain = false;
              break;
            }
          }
        }
      }
    }

    int64_t mismatches = 0;
    bool mismatch_boundary = true;
    for (std::size_t k = 0; k < w; ++k) {
      const std::size_t cur = order[k];
      const std::size_t nxt = order[(k + 1) % w];
      const int64_t fc = local_f[cur];
      const int64_t fn = local_f[nxt];
      const int64_t sc = local_s[cur];
      const int64_t sn = local_s[nxt];
      const int64_t after_reg = (sc > 0) ? labels[2 * fc + 1] : labels[2 * fc];
      const int64_t before_reg = (sn > 0) ? labels[2 * fn] : labels[2 * fn + 1];
      if (after_reg < 0 || after_reg >= region_count || before_reg < 0 ||
          before_reg >= region_count) {
        return PHX_MC_INVALID_ARGUMENT;
      }
      if (after_reg != before_reg) {
        ++mismatches;
        if (region_finite[after_reg] != 0 || region_finite[before_reg] != 0) {
          mismatch_boundary = false;
        }
      } else if (certain) {
        const int64_t after_side = 2 * fc + (sc > 0 ? 1 : 0);
        const int64_t before_side = 2 * fn + (sn > 0 ? 0 : 1);
        links.emplace_back(after_side, before_side);
      }
    }

    const bool is_border = (mismatches == 1) && mismatch_boundary && certain;
    const bool bad = (!certain) || (mismatches >= 2) || (mismatches == 1 && !mismatch_boundary);
    if (is_border) out_border[e] = 1;
    if (bad) ++inconsistent_edges;
    if (!certain) ++uncertain_edges;
  }

  *out_inconsistent_edges = inconsistent_edges;
  *out_uncertain_edges = uncertain_edges;
  *out_link_count = static_cast<int64_t>(links.size());
  if (static_cast<int64_t>(links.size()) > max_links) return PHX_MC_CAPACITY_EXCEEDED;
  for (std::size_t i = 0; i < links.size(); ++i) {
    out_links[2 * i] = links[i].first;
    out_links[2 * i + 1] = links[i].second;
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 4. Vertex Stars

int32_t vertex_stars(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                     int64_t edge_width, int64_t region_count, const int64_t* faces,
                     const int64_t* labels, const int64_t* edges, const int64_t* edge_faces,
                     const uint8_t* border, uint8_t* out_singular, uint8_t* out_incomplete) {
  if (vertex_count < 0 || face_count < 0 || edge_count < 0 || edge_width < 0 || region_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (vertex_count > 0 && (out_singular == nullptr || out_incomplete == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (face_count > 0 && (faces == nullptr || labels == nullptr)) return PHX_MC_INVALID_ARGUMENT;
  if (edge_count > 0 && (edges == nullptr || edge_faces == nullptr || border == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const std::size_t vc = static_cast<std::size_t>(vertex_count);
  const std::size_t fc = static_cast<std::size_t>(face_count);
  for (std::size_t v = 0; v < vc; ++v) {
    out_singular[v] = 0;
    out_incomplete[v] = 0;
  }
  if (vc == 0 || fc == 0) return PHX_MC_OK;

  std::vector<int64_t> pair_key(fc);
  for (std::size_t f = 0; f < fc; ++f) {
    const int64_t l0 = labels[2 * f];
    const int64_t l1 = labels[2 * f + 1];
    if (l0 < 0 || l0 >= region_count || l1 < 0 || l1 >= region_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t lo = std::min(l0, l1);
    const int64_t hi = std::max(l0, l1);
    pair_key[f] = lo * region_count + hi;
  }

  // Disjoint-set union over 3 * face_count face corners.
  const std::size_t corners = 3 * fc;
  std::vector<int64_t> parent(corners);
  std::iota(parent.begin(), parent.end(), int64_t{0});
  const auto find_root = [&](int64_t x) {
    while (parent[static_cast<std::size_t>(x)] != x) {
      parent[static_cast<std::size_t>(x)] =
          parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
      x = parent[static_cast<std::size_t>(x)];
    }
    return x;
  };
  const auto unite = [&](int64_t a, int64_t b) {
    a = find_root(a);
    b = find_root(b);
    if (a != b) parent[static_cast<std::size_t>(a)] = b;
  };

  std::vector<uint8_t> border_vert(vc, 0);
  for (int64_t e = 0; e < edge_count; ++e) {
    const int64_t u = edges[2 * e];
    const int64_t v = edges[2 * e + 1];
    if (u < 0 || u >= vertex_count || v < 0 || v >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
    if (border[e] != 0) {
      border_vert[static_cast<std::size_t>(u)] = 1;
      border_vert[static_cast<std::size_t>(v)] = 1;
    }
    int64_t val = 0;
    int64_t f0 = -1;
    int64_t f1 = -1;
    for (int64_t k = 0; k < edge_width; ++k) {
      const int64_t f = edge_faces[e * edge_width + k];
      if (f < 0) break;
      if (f >= face_count) return PHX_MC_INVALID_ARGUMENT;
      if (val == 0) f0 = f;
      if (val == 1) f1 = f;
      ++val;
    }
    if (val == 2 &&
        pair_key[static_cast<std::size_t>(f0)] == pair_key[static_cast<std::size_t>(f1)]) {
      for (int end = 0; end < 2; ++end) {
        const int64_t target_v = edges[2 * e + end];
        int c0 = 0;
        int c1 = 0;
        for (int c = 0; c < 3; ++c) {
          if (faces[3 * f0 + c] == target_v) c0 = c;
          if (faces[3 * f1 + c] == target_v) c1 = c;
        }
        unite(3 * f0 + c0, 3 * f1 + c1);
      }
    }
  }

  struct SlotFan {
    int64_t vertex;
    int64_t pair;
    int64_t root;
  };
  std::vector<SlotFan> slot_fans;
  slot_fans.reserve(corners);
  std::vector<std::pair<int64_t, int64_t>> v_regs;
  v_regs.reserve(corners * 2);

  for (std::size_t f = 0; f < fc; ++f) {
    const int64_t pk = pair_key[f];
    const int64_t l0 = labels[2 * f];
    const int64_t l1 = labels[2 * f + 1];
    for (int c = 0; c < 3; ++c) {
      const int64_t v = faces[3 * f + static_cast<std::size_t>(c)];
      if (v < 0 || v >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
      const int64_t r = find_root(static_cast<int64_t>(3 * f + static_cast<std::size_t>(c)));
      slot_fans.push_back({v, pk, r});
      v_regs.emplace_back(v, l0);
      v_regs.emplace_back(v, l1);
    }
  }

  std::sort(slot_fans.begin(), slot_fans.end(), [](const SlotFan& a, const SlotFan& b) {
    if (a.vertex != b.vertex) return a.vertex < b.vertex;
    if (a.pair != b.pair) return a.pair < b.pair;
    return a.root < b.root;
  });

  std::vector<int64_t> pair_counts(vc, 0);
  std::size_t idx = 0;
  while (idx < slot_fans.size()) {
    const int64_t v = slot_fans[idx].vertex;
    const int64_t pk = slot_fans[idx].pair;
    const int64_t first_root = slot_fans[idx].root;
    bool multi = false;
    while (idx < slot_fans.size() && slot_fans[idx].vertex == v && slot_fans[idx].pair == pk) {
      if (slot_fans[idx].root != first_root) multi = true;
      ++idx;
    }
    ++pair_counts[static_cast<std::size_t>(v)];
    if (multi) out_singular[v] = 1;
  }

  std::sort(v_regs.begin(), v_regs.end());
  v_regs.erase(std::unique(v_regs.begin(), v_regs.end()), v_regs.end());
  std::vector<int64_t> reg_counts(vc, 0);
  for (const auto& pr : v_regs)
    ++reg_counts[static_cast<std::size_t>(pr.first)];

  for (std::size_t v = 0; v < vc; ++v) {
    const int64_t r = reg_counts[v];
    if (border_vert[v] == 0 && pair_counts[v] != r * (r - 1) / 2) {
      out_incomplete[v] = 1;
    }
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 5. Degenerate Faces

int32_t degenerate_faces(int64_t vertex_count, int64_t face_count, const double* points,
                         const int64_t* faces, uint8_t* out_degenerate, uint8_t* out_certain) {
  if (vertex_count < 0 || face_count < 0) return PHX_MC_INVALID_ARGUMENT;
  if (vertex_count > 0 && points == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (face_count > 0 && (faces == nullptr || out_degenerate == nullptr || out_certain == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t i = 0; i < vertex_count * 3; ++i) {
    if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
    if (!coordinate_in_domain(points[i])) return PHX_MC_RANGE_ERROR;
  }
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t i0 = faces[3 * f];
    const int64_t i1 = faces[3 * f + 1];
    const int64_t i2 = faces[3 * f + 2];
    if (i0 < 0 || i0 >= vertex_count || i1 < 0 || i1 >= vertex_count || i2 < 0 ||
        i2 >= vertex_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const double* p0 = points + 3 * i0;
    const double* p1 = points + 3 * i1;
    const double* p2 = points + 3 * i2;
    bool nonzero = false;
    for (const auto& ax : kProjAxes) {
      const std::array<double, 2> a = {p0[ax[0]], p0[ax[1]]};
      const std::array<double, 2> b = {p1[ax[0]], p1[ax[1]]};
      const std::array<double, 2> c = {p2[ax[0]], p2[ax[1]]};
      if (orient2d_filtered(a.data(), b.data(), c.data()) != 0) {
        nonzero = true;
        break;
      }
    }
    out_degenerate[f] = nonzero ? 0 : 1;
    out_certain[f] = 1;
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 6. Shell Nesting

int32_t shell_nesting(int64_t vertex_count, int64_t face_count, int64_t edge_count,
                      int64_t region_count, const double* points, const int64_t* faces,
                      const int64_t* labels, const uint8_t* region_finite,
                      const int64_t* face_side_components, int32_t* out_consistent) {
  if (vertex_count < 0 || face_count < 0 || edge_count < 0 || region_count < 0 ||
      out_consistent == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (face_count == 0 || region_count == 0) {
    *out_consistent = 1;
    return PHX_MC_OK;
  }
  if (points == nullptr || faces == nullptr || labels == nullptr || region_finite == nullptr ||
      face_side_components == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  std::vector<int64_t> finite_indices;
  for (int64_t r = 0; r < region_count; ++r) {
    if (region_finite[r] != 0) finite_indices.push_back(r);
  }
  if (finite_indices.empty()) {
    *out_consistent = 1;
    return PHX_MC_OK;
  }

  for (int64_t i = 0; i < vertex_count * 3; ++i) {
    if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
  }
  for (int64_t f = 0; f < face_count; ++f) {
    for (int c = 0; c < 3; ++c) {
      const int64_t v = faces[3 * f + c];
      if (v < 0 || v >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t l0 = labels[2 * f];
    const int64_t l1 = labels[2 * f + 1];
    if (l0 < 0 || l0 >= region_count || l1 < 0 || l1 >= region_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  const int64_t total_sides = 2 * face_count;
  int64_t max_comp = -1;
  for (int64_t s = 0; s < total_sides; ++s) {
    if (face_side_components[s] < 0 || face_side_components[s] >= total_sides) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    max_comp = std::max(max_comp, face_side_components[s]);
  }
  const int64_t comp_count = max_comp + 1;
  std::vector<int64_t> first_side(static_cast<std::size_t>(comp_count), -1);
  for (int64_t s = 0; s < total_sides; ++s) {
    const std::size_t cid = static_cast<std::size_t>(face_side_components[s]);
    if (first_side[cid] < 0) first_side[cid] = s;
  }

  const NestBvh bvh = build_nest_bvh(face_count, points, faces);
  const int64_t max_directions = 2 * (edge_count + face_count) + 16;

  std::vector<int64_t> candidates;
  std::vector<int32_t> bvh_stack;
  std::vector<int64_t> windings(static_cast<std::size_t>(region_count), 0);

  for (int64_t cid = 0; cid < comp_count; ++cid) {
    const int64_t side_idx = first_side[static_cast<std::size_t>(cid)];
    if (side_idx < 0) continue;
    const int64_t face_idx = side_idx / 2;
    const int64_t side = side_idx % 2;
    const int64_t owner = labels[2 * face_idx + side];

    const Vec3 a = load_v3(points, faces[3 * face_idx]);
    const Vec3 b = load_v3(points, faces[3 * face_idx + 1]);
    const Vec3 c = load_v3(points, faces[3 * face_idx + 2]);
    const Dyadic3 da = dyadic_from_v3(a);
    const Dyadic3 db = dyadic_from_v3(b);
    const Dyadic3 dc = dyadic_from_v3(c);
    const Dyadic3 origin_s3 = dyadic_add(dyadic_add(da, db), dc);

    const auto coord_bounds_div3 = [](double v0, double v1, double v2, double& approx, double& lo,
                                      double& hi, double& err) noexcept {
      const double s_lo = next_down(next_down(v0 + v1) + v2);
      const double s_hi = next_up(next_up(v0 + v1) + v2);
      lo = next_down(s_lo / 3.0);
      hi = next_up(s_hi / 3.0);
      approx = (v0 + v1 + v2) / 3.0;
      if (approx < lo) approx = lo;
      if (approx > hi) approx = hi;
      err = next_up(hi - lo);
    };
    std::array<double, 3> o_lo{};
    std::array<double, 3> o_hi{};
    Vec3 o_flt{};
    Vec3 o_err{};
    coord_bounds_div3(a.x, b.x, c.x, o_flt.x, o_lo[0], o_hi[0], o_err.x);
    coord_bounds_div3(a.y, b.y, c.y, o_flt.y, o_lo[1], o_hi[1], o_err.y);
    coord_bounds_div3(a.z, b.z, c.z, o_flt.z, o_lo[2], o_hi[2], o_err.z);

    const Dyadic3 face_normal = dyadic_cross(dyadic_sub(db, da), dyadic_sub(dc, da));
    const Dyadic3 side_normal =
        (side == 0) ? Dyadic3{-face_normal.x, -face_normal.y, -face_normal.z} : face_normal;

    bool resolved = false;
    for (int64_t step = 0; step < max_directions; ++step) {
      int64_t rx = 0;
      int64_t ry = 0;
      int64_t rz = 0;
      if (step == 0) {
        rx = 1;
      } else if (step == 1) {
        ry = 1;
      } else if (step == 2) {
        rz = 1;
      } else {
        const int64_t k = step - 2;
        rx = 1;
        ry = k;
        rz = k * k;
      }
      const Dyadic3 raw = {dyadic_from_int64(rx), dyadic_from_int64(ry), dyadic_from_int64(rz)};
      const int align = dyadic_dot(raw, side_normal).sign();
      if (align == 0) continue;
      const int64_t sgn = (align < 0) ? -1 : 1;
      const int64_t dx_i = sgn * rx;
      const int64_t dy_i = sgn * ry;
      const int64_t dz_i = sgn * rz;
      const Dyadic3 dir_d = {dyadic_from_int64(dx_i), dyadic_from_int64(dy_i),
                             dyadic_from_int64(dz_i)};

      const auto int_bounds = [](int64_t val, double& approx, double& lo, double& hi,
                                 double& err) noexcept {
        approx = static_cast<double>(val);
        if (std::abs(val) <= (int64_t{1} << 53)) {
          lo = approx;
          hi = approx;
          err = 0.0;
        } else {
          lo = next_down(approx);
          hi = next_up(approx);
          err = next_up(hi - lo);
        }
      };
      std::array<double, 3> d_lo{};
      std::array<double, 3> d_hi{};
      Vec3 d_flt{};
      Vec3 d_err{};
      int_bounds(dx_i, d_flt.x, d_lo[0], d_hi[0], d_err.x);
      int_bounds(dy_i, d_flt.y, d_lo[1], d_hi[1], d_err.y);
      int_bounds(dz_i, d_flt.z, d_lo[2], d_hi[2], d_err.z);

      // BVH traversal for open ray candidates.
      candidates.clear();
      bvh_stack.clear();
      if (!bvh.nodes.empty()) bvh_stack.push_back(0);
      while (!bvh_stack.empty()) {
        const int32_t nid = bvh_stack.back();
        bvh_stack.pop_back();
        const auto& node = bvh.nodes[static_cast<std::size_t>(nid)];
        if (!ray_hits_box_conservative(o_lo, o_hi, d_lo, d_hi, node.lo, node.hi)) continue;
        if (node.left < 0) {
          for (int32_t idx = node.start; idx < node.end; ++idx) {
            const int64_t f = bvh.order[static_cast<std::size_t>(idx)];
            if (f == face_idx) continue;
            if (ray_hits_box_conservative(o_lo, o_hi, d_lo, d_hi,
                                          bvh.item_lo[static_cast<std::size_t>(f)],
                                          bvh.item_hi[static_cast<std::size_t>(f)])) {
              candidates.push_back(f);
            }
          }
        } else {
          bvh_stack.push_back(node.right);
          bvh_stack.push_back(node.left);
        }
      }

      std::fill(windings.begin(), windings.end(), 0);
      bool degenerate_hit = false;
      for (const int64_t other : candidates) {
        const Vec3 p0 = load_v3(points, faces[3 * other]);
        const Vec3 p1 = load_v3(points, faces[3 * other + 1]);
        const Vec3 p2 = load_v3(points, faces[3 * other + 2]);
        const Vec3 q0 = p0 - o_flt;
        const Vec3 q1 = p1 - o_flt;
        const Vec3 q2 = p2 - o_flt;
        const Vec3 eq0 = {2.0 * kEps * std::fabs(q0.x) + o_err.x,
                          2.0 * kEps * std::fabs(q0.y) + o_err.y,
                          2.0 * kEps * std::fabs(q0.z) + o_err.z};
        const Vec3 eq1 = {2.0 * kEps * std::fabs(q1.x) + o_err.x,
                          2.0 * kEps * std::fabs(q1.y) + o_err.y,
                          2.0 * kEps * std::fabs(q1.z) + o_err.z};
        const Vec3 eq2 = {2.0 * kEps * std::fabs(q2.x) + o_err.x,
                          2.0 * kEps * std::fabs(q2.y) + o_err.y,
                          2.0 * kEps * std::fabs(q2.z) + o_err.z};
        const Vec3 e01 = p1 - p0;
        const Vec3 e02 = p2 - p0;
        const Vec3 ee01 = {2.0 * kEps * std::fabs(e01.x), 2.0 * kEps * std::fabs(e01.y),
                           2.0 * kEps * std::fabs(e01.z)};
        const Vec3 ee02 = {2.0 * kEps * std::fabs(e02.x), 2.0 * kEps * std::fabs(e02.y),
                           2.0 * kEps * std::fabs(e02.z)};

        double denom = 0.0;
        double b_denom = 0.0;
        double numer = 0.0;
        double b_numer = 0.0;
        double w0 = 0.0;
        double b_w0 = 0.0;
        double w1 = 0.0;
        double b_w1 = 0.0;
        double w2 = 0.0;
        double b_w2 = 0.0;
        det3_with_bound(d_flt, e01, e02, d_err, ee01, ee02, denom, b_denom);
        det3_with_bound(q0, q1, q2, eq0, eq1, eq2, numer, b_numer);
        det3_with_bound(d_flt, q1, q2, d_err, eq1, eq2, w0, b_w0);
        det3_with_bound(d_flt, q2, q0, d_err, eq2, eq0, w1, b_w1);
        det3_with_bound(d_flt, q0, q1, d_err, eq0, eq1, w2, b_w2);

        const auto cert_pos = [](double v, double bnd) noexcept {
          return std::isfinite(v) && std::isfinite(bnd) && v > bnd;
        };
        const auto cert_neg = [](double v, double bnd) noexcept {
          return std::isfinite(v) && std::isfinite(bnd) && v < -bnd;
        };
        const bool dp = cert_pos(denom, b_denom);
        const bool dn = cert_neg(denom, b_denom);
        const bool np = cert_pos(numer, b_numer);
        const bool nn = cert_neg(numer, b_numer);
        const bool w0p = cert_pos(w0, b_w0);
        const bool w0n = cert_neg(w0, b_w0);
        const bool w1p = cert_pos(w1, b_w1);
        const bool w1n = cert_neg(w1, b_w1);
        const bool w2p = cert_pos(w2, b_w2);
        const bool w2n = cert_neg(w2, b_w2);

        const bool miss = (dp && (nn || w0n || w1n || w2n)) || (dn && (np || w0p || w1p || w2p));
        if (miss) continue;
        const bool hit_pos = dp && np && w0p && w1p && w2p;
        const bool hit_neg = dn && nn && w0n && w1n && w2n;
        int crossing = 0;
        if (hit_pos) {
          crossing = 1;
        } else if (hit_neg) {
          crossing = -1;
        } else {
          crossing = exact_face_ray_crossing_dyadic(origin_s3, dir_d, p0, p1, p2);
          if (crossing == kDegenerateRayHit) {
            degenerate_hit = true;
            break;
          }
        }
        if (crossing != 0) {
          windings[static_cast<std::size_t>(labels[2 * other])] += crossing;
          windings[static_cast<std::size_t>(labels[2 * other + 1])] -= crossing;
        }
      }
      if (degenerate_hit) continue;

      for (const int64_t r : finite_indices) {
        const int64_t expected = (r == owner) ? 1 : 0;
        if (windings[static_cast<std::size_t>(r)] != expected) {
          *out_consistent = 0;
          return PHX_MC_OK;
        }
      }
      resolved = true;
      break;
    }
    if (!resolved) {
      *out_consistent = 0;
      return PHX_MC_OK;
    }
  }

  *out_consistent = 1;
  return PHX_MC_OK;
}

// ------------------------------------------------ 7. Triangle Distances

int32_t triangle_distances(int64_t pair_count, const double* first_tris, const double* second_tris,
                           double* out_distance, double* out_roundoff) {
  if (pair_count < 0) return PHX_MC_INVALID_ARGUMENT;
  if (pair_count == 0) return PHX_MC_OK;
  if (first_tris == nullptr || second_tris == nullptr || out_distance == nullptr ||
      out_roundoff == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  for (int64_t p = 0; p < pair_count; ++p) {
    const double* fptr = first_tris + p * 9;
    const double* sptr = second_tris + p * 9;
    std::array<Vec3, 3> a{};
    std::array<Vec3, 3> b{};
    double scale = 1.0;
    for (int k = 0; k < 3; ++k) {
      a[static_cast<std::size_t>(k)] = {fptr[3 * k], fptr[3 * k + 1], fptr[3 * k + 2]};
      b[static_cast<std::size_t>(k)] = {sptr[3 * k], sptr[3 * k + 1], sptr[3 * k + 2]};
      for (int c = 0; c < 3; ++c) {
        const double fa = std::fabs(fptr[3 * k + c]);
        const double fb = std::fabs(sptr[3 * k + c]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return PHX_MC_NONFINITE_INPUT;
        scale = std::max(scale, std::max(fa, fb));
      }
    }
    double best_sq = kDoubleMax;
    for (std::size_t corner = 0; corner < 3; ++corner) {
      best_sq = std::min(best_sq, point_triangle_sq_dist(a[corner], b[0], b[1], b[2]));
      best_sq = std::min(best_sq, point_triangle_sq_dist(b[corner], a[0], a[1], a[2]));
      for (std::size_t other = 0; other < 3; ++other) {
        best_sq = std::min(best_sq, segment_segment_sq_dist(a[corner], a[(corner + 1) % 3],
                                                            b[other], b[(other + 1) % 3]));
      }
    }
    out_distance[p] = std::sqrt(std::max(best_sq, 0.0));
    out_roundoff[p] = 64.0 * kEps * scale;
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 8. Certify Diameter

int32_t certify_diameter(int64_t point_count, const double* points, double limit,
                         int32_t* out_below, int64_t* out_examined) {
  if (point_count <= 0 || points == nullptr || out_below == nullptr || out_examined == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!std::isfinite(limit) || limit <= 0.0) return PHX_MC_INVALID_ARGUMENT;
  for (int64_t i = 0; i < point_count * 3; ++i) {
    if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
  }

  constexpr int64_t kLeafSize = 4;
  constexpr double kSquaredGuard = 1.0e-12;

  std::vector<int64_t> order(static_cast<std::size_t>(point_count));
  std::iota(order.begin(), order.end(), int64_t{0});

  struct BoxNode {
    int64_t start;
    int64_t end;
    Vec3 lo;
    Vec3 hi;
    int64_t left;
    int64_t right;
  };
  std::vector<BoxNode> nodes;
  struct Pending {
    int64_t start;
    int64_t end;
    int64_t parent;
    int side;
  };
  std::vector<Pending> pending;
  pending.push_back({0, point_count, -1, 0});
  while (!pending.empty()) {
    const Pending cur = pending.back();
    pending.pop_back();
    const int64_t nid = static_cast<int64_t>(nodes.size());
    Vec3 lo = load_v3(points, order[static_cast<std::size_t>(cur.start)]);
    Vec3 hi = lo;
    for (int64_t idx = cur.start + 1; idx < cur.end; ++idx) {
      const Vec3 p = load_v3(points, order[static_cast<std::size_t>(idx)]);
      lo.x = std::min(lo.x, p.x);
      lo.y = std::min(lo.y, p.y);
      lo.z = std::min(lo.z, p.z);
      hi.x = std::max(hi.x, p.x);
      hi.y = std::max(hi.y, p.y);
      hi.z = std::max(hi.z, p.z);
    }
    nodes.push_back({cur.start, cur.end, lo, hi, -1, -1});
    if (cur.parent >= 0) {
      if (cur.side == 0) {
        nodes[static_cast<std::size_t>(cur.parent)].left = nid;
      } else {
        nodes[static_cast<std::size_t>(cur.parent)].right = nid;
      }
    }
    if (cur.end - cur.start > kLeafSize) {
      int axis = 0;
      double span = hi.x - lo.x;
      if (hi.y - lo.y > span) {
        span = hi.y - lo.y;
        axis = 1;
      }
      if (hi.z - lo.z > span) {
        axis = 2;
      }
      std::stable_sort(
          order.begin() + static_cast<std::ptrdiff_t>(cur.start),
          order.begin() + static_cast<std::ptrdiff_t>(cur.end),
          [&](int64_t a, int64_t b) { return points[3 * a + axis] < points[3 * b + axis]; });
      const int64_t middle = (cur.start + cur.end) / 2;
      pending.push_back({middle, cur.end, nid, 1});
      pending.push_back({cur.start, middle, nid, 0});
    }
  }

  const double bound = limit * limit;
  std::vector<std::pair<int64_t, int64_t>> pairs;
  pairs.emplace_back(0, 0);
  int64_t examined = 0;
  while (!pairs.empty()) {
    const auto [first, second] = pairs.back();
    pairs.pop_back();
    ++examined;
    const auto& nf = nodes[static_cast<std::size_t>(first)];
    const auto& ns = nodes[static_cast<std::size_t>(second)];
    const Vec3 far{std::max(std::fabs(nf.hi.x - ns.lo.x), std::fabs(ns.hi.x - nf.lo.x)),
                   std::max(std::fabs(nf.hi.y - ns.lo.y), std::fabs(ns.hi.y - nf.lo.y)),
                   std::max(std::fabs(nf.hi.z - ns.lo.z), std::fabs(ns.hi.z - nf.lo.z))};
    if (dot3(far, far) * (1.0 + kSquaredGuard) < bound) continue;
    const Vec3 probe = load_v3(points, order[static_cast<std::size_t>(nf.start)]) -
                       load_v3(points, order[static_cast<std::size_t>(ns.start)]);
    if (dot3(probe, probe) * (1.0 + kSquaredGuard) >= bound) {
      *out_below = 0;
      *out_examined = examined;
      return PHX_MC_OK;
    }
    const bool leaf_f = (nf.left < 0);
    const bool leaf_s = (ns.left < 0);
    if (leaf_f && leaf_s) {
      double max_sq = 0.0;
      for (int64_t i = nf.start; i < nf.end; ++i) {
        const Vec3 pi = load_v3(points, order[static_cast<std::size_t>(i)]);
        for (int64_t j = ns.start; j < ns.end; ++j) {
          const Vec3 pj = load_v3(points, order[static_cast<std::size_t>(j)]);
          const Vec3 d = pi - pj;
          max_sq = std::max(max_sq, dot3(d, d));
        }
      }
      if (max_sq * (1.0 + kSquaredGuard) >= bound) {
        *out_below = 0;
        *out_examined = examined;
        return PHX_MC_OK;
      }
      continue;
    }
    const double size_f = leaf_f ? -1.0 : norm3(nf.hi - nf.lo);
    const double size_s = leaf_s ? -1.0 : norm3(ns.hi - ns.lo);
    if (first == second) {
      pairs.emplace_back(nf.left, nf.left);
      pairs.emplace_back(nf.left, nf.right);
      pairs.emplace_back(nf.right, nf.right);
    } else if (size_f >= size_s) {
      pairs.emplace_back(nf.left, second);
      pairs.emplace_back(nf.right, second);
    } else {
      pairs.emplace_back(first, ns.left);
      pairs.emplace_back(first, ns.right);
    }
  }
  *out_below = 1;
  *out_examined = examined;
  return PHX_MC_OK;
}

// ------------------------------------------------ 9. Find Neck Loops

int32_t find_neck_loops(int64_t vertex_count, int64_t face_count, const double* points,
                        const int64_t* faces, double max_perimeter, int64_t max_loops,
                        int64_t* out_loop_count, int64_t* out_loops, double* out_perimeters) {
  if (vertex_count < 0 || face_count < 0 || max_loops < 0 || out_loop_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!std::isfinite(max_perimeter) || max_perimeter <= 0.0) return PHX_MC_INVALID_ARGUMENT;
  if (vertex_count > 0 && points == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (face_count > 0 && faces == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (max_loops > 0 && (out_loops == nullptr || out_perimeters == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (vertex_count < 3 || face_count == 0) {
    *out_loop_count = 0;
    return PHX_MC_OK;
  }

  const std::size_t vc = static_cast<std::size_t>(vertex_count);
  const std::size_t fc = static_cast<std::size_t>(face_count);
  std::vector<std::vector<int64_t>> adj_gt(vc);
  std::vector<std::array<int64_t, 3>> tri_set;
  tri_set.reserve(fc);
  for (std::size_t f = 0; f < fc; ++f) {
    std::array<int64_t, 3> tri = {faces[3 * f], faces[3 * f + 1], faces[3 * f + 2]};
    if (tri[0] < 0 || tri[0] >= vertex_count || tri[1] < 0 || tri[1] >= vertex_count ||
        tri[2] < 0 || tri[2] >= vertex_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    std::sort(tri.begin(), tri.end());
    tri_set.push_back(tri);
    adj_gt[static_cast<std::size_t>(tri[0])].push_back(tri[1]);
    adj_gt[static_cast<std::size_t>(tri[0])].push_back(tri[2]);
    adj_gt[static_cast<std::size_t>(tri[1])].push_back(tri[2]);
  }
  std::sort(tri_set.begin(), tri_set.end());
  tri_set.erase(std::unique(tri_set.begin(), tri_set.end()), tri_set.end());
  for (auto& nb : adj_gt) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }

  std::vector<std::array<int64_t, 3>> found_loops;
  std::vector<double> found_perims;

  for (int64_t first = 0; first < vertex_count; ++first) {
    const auto& nb1 = adj_gt[static_cast<std::size_t>(first)];
    const Vec3 p0 = load_v3(points, first);
    for (std::size_t idx2 = 0; idx2 < nb1.size(); ++idx2) {
      const int64_t second = nb1[idx2];
      const auto& nb2 = adj_gt[static_cast<std::size_t>(second)];
      const Vec3 p1 = load_v3(points, second);
      const double d01 = norm3(p0 - p1);
      std::size_t p_a = idx2 + 1;
      std::size_t p_b = 0;
      while (p_a < nb1.size() && p_b < nb2.size()) {
        if (nb1[p_a] < nb2[p_b]) {
          ++p_a;
        } else if (nb2[p_b] < nb1[p_a]) {
          ++p_b;
        } else {
          const int64_t third = nb1[p_a];
          const std::array<int64_t, 3> cand = {first, second, third};
          if (!std::binary_search(tri_set.begin(), tri_set.end(), cand)) {
            const Vec3 p2 = load_v3(points, third);
            const double perim = norm3(p0 - p2) + norm3(p1 - p0) + norm3(p2 - p1);
            (void)d01;
            if (perim < max_perimeter) {
              found_loops.push_back(cand);
              found_perims.push_back(perim);
            }
          }
          ++p_a;
          ++p_b;
        }
      }
    }
  }

  *out_loop_count = static_cast<int64_t>(found_loops.size());
  if (static_cast<int64_t>(found_loops.size()) > max_loops) return PHX_MC_CAPACITY_EXCEEDED;
  for (std::size_t i = 0; i < found_loops.size(); ++i) {
    out_loops[3 * i] = found_loops[i][0];
    out_loops[3 * i + 1] = found_loops[i][1];
    out_loops[3 * i + 2] = found_loops[i][2];
    out_perimeters[i] = found_perims[i];
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 10. Local Intersections

int32_t local_intersections(int64_t vertex_count, int64_t face_count, const double* points,
                            const int64_t* faces, int64_t changed_count, const int64_t* changed,
                            int64_t others_count, const int64_t* others,
                            int32_t* out_hit_or_uncertain) {
  if (vertex_count < 0 || face_count < 0 || changed_count < 0 || others_count < 0 ||
      out_hit_or_uncertain == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (changed_count == 0 || others_count == 0) {
    *out_hit_or_uncertain = 0;
    return PHX_MC_OK;
  }
  if (points == nullptr || faces == nullptr || changed == nullptr || others == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  for (int64_t i = 0; i < vertex_count * 3; ++i) {
    if (!std::isfinite(points[i])) return PHX_MC_NONFINITE_INPUT;
    if (!coordinate_in_domain(points[i])) return PHX_MC_RANGE_ERROR;
  }

  struct Aabb {
    double lo[3];
    double hi[3];
  };
  const auto compute_boxes = [&](int64_t count, const int64_t* indices,
                                 std::vector<Aabb>& boxes) -> bool {
    boxes.resize(static_cast<std::size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
      const int64_t f = indices[i];
      if (f < 0 || f >= face_count) return false;
      const int64_t v0 = faces[3 * f];
      const int64_t v1 = faces[3 * f + 1];
      const int64_t v2 = faces[3 * f + 2];
      if (v0 < 0 || v0 >= vertex_count || v1 < 0 || v1 >= vertex_count || v2 < 0 ||
          v2 >= vertex_count) {
        return false;
      }
      const double* p0 = points + 3 * v0;
      const double* p1 = points + 3 * v1;
      const double* p2 = points + 3 * v2;
      auto& box = boxes[static_cast<std::size_t>(i)];
      for (int axis = 0; axis < 3; ++axis) {
        box.lo[axis] = std::min({p0[axis], p1[axis], p2[axis]});
        box.hi[axis] = std::max({p0[axis], p1[axis], p2[axis]});
      }
    }
    return true;
  };

  std::vector<Aabb> boxes_a;
  std::vector<Aabb> boxes_b;
  if (!compute_boxes(changed_count, changed, boxes_a) ||
      !compute_boxes(others_count, others, boxes_b)) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  std::vector<std::pair<int64_t, int64_t>> pairs;
  for (int64_t i = 0; i < changed_count; ++i) {
    const auto& ba = boxes_a[static_cast<std::size_t>(i)];
    const int64_t fa = changed[i];
    for (int64_t j = 0; j < others_count; ++j) {
      const int64_t fb = others[j];
      if (fa == fb) continue;
      const auto& bb = boxes_b[static_cast<std::size_t>(j)];
      if (ba.lo[0] <= bb.hi[0] && bb.lo[0] <= ba.hi[0] && ba.lo[1] <= bb.hi[1] &&
          bb.lo[1] <= ba.hi[1] && ba.lo[2] <= bb.hi[2] && bb.lo[2] <= ba.hi[2]) {
        pairs.emplace_back(std::min(fa, fb), std::max(fa, fb));
      }
    }
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());

  for (const auto& [fa, fb] : pairs) {
    const int64_t ids_a[3] = {faces[3 * fa], faces[3 * fa + 1], faces[3 * fa + 2]};
    const int64_t ids_b[3] = {faces[3 * fb], faces[3 * fb + 1], faces[3 * fb + 2]};
    int shared = 0;
    for (int ia = 0; ia < 3; ++ia) {
      for (int ib = 0; ib < 3; ++ib) {
        if (ids_a[ia] == ids_b[ib]) ++shared;
      }
    }
    if (shared == 3) continue;
    const double* const tri_a[3] = {points + 3 * ids_a[0], points + 3 * ids_a[1],
                                    points + 3 * ids_a[2]};
    const double* const tri_b[3] = {points + 3 * ids_b[0], points + 3 * ids_b[1],
                                    points + 3 * ids_b[2]};
    Contact contact{};
    const int32_t st = intersect_triangles(tri_a, tri_b, ids_a, ids_b, contact);
    if (st != PHX_MC_OK || contact.kind > PHX_MC_SHARED_EDGE) {
      *out_hit_or_uncertain = 1;
      return PHX_MC_OK;
    }
  }
  *out_hit_or_uncertain = 0;
  return PHX_MC_OK;
}

// ------------------------------------------------ 11. Face AABB Query

int32_t face_aabb_query(int64_t vertex_count, int64_t face_count, const double* positions,
                        const int64_t* faces, const uint8_t* face_alive, const double* box_low,
                        const double* box_high, int64_t excluded_count,
                        const int64_t* excluded_sorted, int64_t max_out, int64_t* out_count,
                        int64_t* out_faces) {
  if (vertex_count < 0 || face_count < 0 || excluded_count < 0 || max_out < 0 ||
      box_low == nullptr || box_high == nullptr || out_count == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (face_count > 0 && (positions == nullptr || faces == nullptr || face_alive == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (excluded_count > 0 && excluded_sorted == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (max_out > 0 && out_faces == nullptr) return PHX_MC_INVALID_ARGUMENT;

  const std::array<double, 3> lower = {next_down(box_low[0]), next_down(box_low[1]),
                                       next_down(box_low[2])};
  const std::array<double, 3> upper = {next_up(box_high[0]), next_up(box_high[1]),
                                       next_up(box_high[2])};
  const bool finite_sweep = std::isfinite(lower[0]) && std::isfinite(lower[1]) &&
                            std::isfinite(lower[2]) && std::isfinite(upper[0]) &&
                            std::isfinite(upper[1]) && std::isfinite(upper[2]);

  std::vector<int64_t> hits;
  for (int64_t f = 0; f < face_count; ++f) {
    if (face_alive[f] == 0) continue;
    const int64_t v0 = faces[3 * f];
    const int64_t v1 = faces[3 * f + 1];
    const int64_t v2 = faces[3 * f + 2];
    if (v0 < 0 || v0 >= vertex_count || v1 < 0 || v1 >= vertex_count || v2 < 0 ||
        v2 >= vertex_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    const double* p0 = positions + 3 * v0;
    const double* p1 = positions + 3 * v1;
    const double* p2 = positions + 3 * v2;
    bool finite_face = true;
    bool overlap = true;
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(p0[axis]) || !std::isfinite(p1[axis]) || !std::isfinite(p2[axis])) {
        finite_face = false;
        break;
      }
      if (finite_sweep) {
        const double fl = next_down(std::min({p0[axis], p1[axis], p2[axis]}));
        const double fh = next_up(std::max({p0[axis], p1[axis], p2[axis]}));
        if (!(fl <= upper[static_cast<std::size_t>(axis)] &&
              fh >= lower[static_cast<std::size_t>(axis)])) {
          overlap = false;
        }
      }
    }
    if (!finite_face || !finite_sweep || overlap) {
      if (excluded_count == 0 ||
          !std::binary_search(excluded_sorted, excluded_sorted + excluded_count, f)) {
        hits.push_back(f);
      }
    }
  }

  *out_count = static_cast<int64_t>(hits.size());
  if (static_cast<int64_t>(hits.size()) > max_out) return PHX_MC_CAPACITY_EXCEEDED;
  for (std::size_t i = 0; i < hits.size(); ++i)
    out_faces[i] = hits[i];
  return PHX_MC_OK;
}

// ------------------------------------------------ 12. 2-Ring Independent Set

int32_t independent_set_2ring(int64_t vertex_count, int64_t face_count, const int64_t* faces,
                              const uint8_t* face_alive, int64_t proposal_count,
                              const int64_t* prop_offsets, const int64_t* prop_vertices,
                              uint8_t* out_selected) {
  if (vertex_count < 0 || face_count < 0 || proposal_count < 0) return PHX_MC_INVALID_ARGUMENT;
  if (face_count > 0 && (faces == nullptr || face_alive == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (proposal_count > 0 && (prop_offsets == nullptr || out_selected == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (proposal_count == 0) return PHX_MC_OK;
  if (prop_offsets[0] != 0) return PHX_MC_INVALID_ARGUMENT;
  for (int64_t p = 0; p < proposal_count; ++p) {
    if (prop_offsets[p + 1] < prop_offsets[p]) return PHX_MC_INVALID_ARGUMENT;
  }
  if (prop_offsets[proposal_count] > 0 && prop_vertices == nullptr) return PHX_MC_INVALID_ARGUMENT;

  const std::size_t vc = static_cast<std::size_t>(vertex_count);
  // Build flat CSR vertex -> incident alive faces.
  std::vector<int64_t> deg(vc + 1, 0);
  for (int64_t f = 0; f < face_count; ++f) {
    if (face_alive[f] == 0) continue;
    for (int c = 0; c < 3; ++c) {
      const int64_t v = faces[3 * f + c];
      if (v < 0 || v >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
      ++deg[static_cast<std::size_t>(v) + 1];
    }
  }
  for (std::size_t v = 0; v < vc; ++v)
    deg[v + 1] += deg[v];
  std::vector<int64_t> csr_faces(static_cast<std::size_t>(deg[vc]), 0);
  std::vector<int64_t> cursor = deg;
  for (int64_t f = 0; f < face_count; ++f) {
    if (face_alive[f] == 0) continue;
    for (int c = 0; c < 3; ++c) {
      const std::size_t v = static_cast<std::size_t>(faces[3 * f + c]);
      csr_faces[static_cast<std::size_t>(cursor[v]++)] = f;
    }
  }

  std::vector<uint8_t> claimed(vc, 0);
  std::vector<int64_t> visit_stamp(vc, 0);
  std::vector<int64_t> ring_verts;
  std::vector<int64_t> frontier;
  std::vector<int64_t> next_frontier;

  for (int64_t p = 0; p < proposal_count; ++p) {
    const int64_t stamp = p + 1;
    ring_verts.clear();
    frontier.clear();
    bool conflict = false;
    for (int64_t idx = prop_offsets[p]; idx < prop_offsets[p + 1]; ++idx) {
      const int64_t v = prop_vertices[idx];
      if (v < 0 || v >= vertex_count) return PHX_MC_INVALID_ARGUMENT;
      if (visit_stamp[static_cast<std::size_t>(v)] != stamp) {
        visit_stamp[static_cast<std::size_t>(v)] = stamp;
        ring_verts.push_back(v);
        frontier.push_back(v);
        if (claimed[static_cast<std::size_t>(v)] != 0) conflict = true;
      }
    }
    for (int hop = 0; hop < 2 && !conflict; ++hop) {
      next_frontier.clear();
      for (const int64_t v : frontier) {
        const int64_t begin = deg[static_cast<std::size_t>(v)];
        const int64_t end = deg[static_cast<std::size_t>(v) + 1];
        for (int64_t fi = begin; fi < end; ++fi) {
          const int64_t f = csr_faces[static_cast<std::size_t>(fi)];
          for (int c = 0; c < 3; ++c) {
            const int64_t nb = faces[3 * f + c];
            if (visit_stamp[static_cast<std::size_t>(nb)] != stamp) {
              visit_stamp[static_cast<std::size_t>(nb)] = stamp;
              ring_verts.push_back(nb);
              next_frontier.push_back(nb);
              if (claimed[static_cast<std::size_t>(nb)] != 0) conflict = true;
            }
          }
        }
      }
      frontier.swap(next_frontier);
    }
    if (conflict) {
      out_selected[p] = 0;
    } else {
      out_selected[p] = 1;
      for (const int64_t v : ring_verts)
        claimed[static_cast<std::size_t>(v)] = 1;
    }
  }
  return PHX_MC_OK;
}

// ------------------------------------------------ 13. Restore Volumes

int32_t restore_volumes(int64_t point_count, int64_t new_face_count, int64_t region_count,
                        int64_t active_region_count, int64_t core_count, int64_t ring_count,
                        const int64_t* new_faces, const int64_t* new_labels,
                        const uint8_t* region_finite, const int64_t* active_regions,
                        const double* reference, const double* base_volumes, double tolerance,
                        double volume_scale, const int64_t* core_free, const int64_t* ring_free,
                        double* points_inout, double* out_relative_residual,
                        int32_t* out_restored) {
  if (point_count < 0 || new_face_count < 0 || region_count <= 0 || active_region_count < 0 ||
      core_count < 0 || ring_count < 0 || reference == nullptr || base_volumes == nullptr ||
      region_finite == nullptr || points_inout == nullptr || out_relative_residual == nullptr ||
      out_restored == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (new_face_count > 0 && (new_faces == nullptr || new_labels == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (active_region_count > 0 && active_regions == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (core_count > 0 && core_free == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (ring_count > 0 && ring_free == nullptr) return PHX_MC_INVALID_ARGUMENT;
  if (!std::isfinite(volume_scale) || volume_scale <= 0.0 || !std::isfinite(tolerance) ||
      tolerance < 0.0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!std::isfinite(reference[0]) || !std::isfinite(reference[1]) ||
      !std::isfinite(reference[2])) {
    return PHX_MC_NONFINITE_INPUT;
  }
  for (int64_t f = 0; f < new_face_count; ++f) {
    for (int c = 0; c < 3; ++c) {
      const int64_t v = new_faces[3 * f + c];
      if (v < 0 || v >= point_count) return PHX_MC_INVALID_ARGUMENT;
    }
    const int64_t l0 = new_labels[2 * f];
    const int64_t l1 = new_labels[2 * f + 1];
    if (l0 < 0 || l0 >= region_count || l1 < 0 || l1 >= region_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  for (int64_t i = 0; i < active_region_count; ++i) {
    if (active_regions[i] < 0 || active_regions[i] >= region_count) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  for (int64_t i = 0; i < core_count; ++i) {
    if (core_free[i] < 0 || core_free[i] >= point_count) return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t i = 0; i < ring_count; ++i) {
    if (ring_free[i] < 0 || ring_free[i] >= point_count) return PHX_MC_INVALID_ARGUMENT;
  }

  const Vec3 ref = {reference[0], reference[1], reference[2]};
  const std::size_t rc = static_cast<std::size_t>(region_count);
  const std::size_t pc = static_cast<std::size_t>(point_count);
  const std::size_t m = static_cast<std::size_t>(active_region_count);

  const auto relative_residual = [volume_scale](double size) noexcept -> double {
    const double val = size / volume_scale;
    return std::isfinite(val) ? val : kDoubleMax;
  };

  const auto compute_defect = [&](const std::vector<double>& pts,
                                  std::vector<double>& defect_out) -> bool {
    defect_out.assign(rc, 0.0);
    for (int64_t f = 0; f < new_face_count; ++f) {
      const Vec3 c0 = load_v3(pts.data(), new_faces[3 * f]) - ref;
      const Vec3 c1 = load_v3(pts.data(), new_faces[3 * f + 1]) - ref;
      const Vec3 c2 = load_v3(pts.data(), new_faces[3 * f + 2]) - ref;
      const double vol = dot3(c0, cross3(c1, c2)) / 6.0;
      defect_out[static_cast<std::size_t>(new_labels[2 * f])] += vol;
      defect_out[static_cast<std::size_t>(new_labels[2 * f + 1])] -= vol;
    }
    for (std::size_t r = 0; r < rc; ++r) {
      if (region_finite[r] != 0) {
        defect_out[r] -= base_volumes[r];
      } else {
        defect_out[r] = 0.0;
      }
      if (!std::isfinite(defect_out[r])) return false;
    }
    return true;
  };

  std::vector<double> best_values(points_inout, points_inout + pc * 3);
  std::vector<double> best_defect;
  if (!compute_defect(best_values, best_defect)) {
    *out_relative_residual = kDoubleMax;
    *out_restored = 0;
    return PHX_MC_OK;
  }
  double best_size = 0.0;
  for (double d : best_defect)
    best_size = std::max(best_size, std::fabs(d));
  if (!std::isfinite(best_size)) {
    *out_relative_residual = kDoubleMax;
    *out_restored = 0;
    return PHX_MC_OK;
  }
  if (best_size <= tolerance) {
    *out_relative_residual = relative_residual(best_size);
    *out_restored = 1;
    return PHX_MC_OK;
  }

  std::vector<int64_t> row_of_region(rc, -1);
  for (std::size_t i = 0; i < m; ++i) {
    row_of_region[static_cast<std::size_t>(active_regions[i])] = static_cast<int64_t>(i);
  }

  constexpr int kMaxIters = 64;
  constexpr int kMaxLineSearch = 64;

  const std::array<std::pair<const int64_t*, int64_t>, 2> stages = {
      {{core_free, core_count}, {ring_free, ring_count}}};

  std::vector<int64_t> col_of_point(pc, -1);
  std::vector<double> jacobian;
  std::vector<double> rhs(m, 0.0);
  std::vector<double> step;
  std::vector<double> trial_defect;

  for (const auto& [free_ptr, free_cnt] : stages) {
    if (free_cnt == 0) continue;
    const std::size_t fs = static_cast<std::size_t>(free_cnt);
    const std::size_t ncols = 3 * fs;
    std::fill(col_of_point.begin(), col_of_point.end(), -1);
    for (std::size_t i = 0; i < fs; ++i) {
      col_of_point[static_cast<std::size_t>(free_ptr[i])] = static_cast<int64_t>(i);
    }

    std::vector<double> values = best_values;
    std::vector<double> current_defect = best_defect;
    double current_size = best_size;

    for (int iter = 0; iter < kMaxIters; ++iter) {
      jacobian.assign(m * ncols, 0.0);
      for (int64_t f = 0; f < new_face_count; ++f) {
        const std::array<int64_t, 3> fv = {new_faces[3 * f], new_faces[3 * f + 1],
                                           new_faces[3 * f + 2]};
        const std::array<Vec3, 3> c = {load_v3(values.data(), fv[0]) - ref,
                                       load_v3(values.data(), fv[1]) - ref,
                                       load_v3(values.data(), fv[2]) - ref};
        const int64_t r0 = row_of_region[static_cast<std::size_t>(new_labels[2 * f])];
        const int64_t r1 = row_of_region[static_cast<std::size_t>(new_labels[2 * f + 1])];
        for (int corner = 0; corner < 3; ++corner) {
          const int64_t col =
              col_of_point[static_cast<std::size_t>(fv[static_cast<std::size_t>(corner)])];
          if (col < 0) continue;
          const Vec3 grad = (1.0 / 6.0) * cross3(c[static_cast<std::size_t>((corner + 1) % 3)],
                                                 c[static_cast<std::size_t>((corner + 2) % 3)]);
          const std::size_t base_col = static_cast<std::size_t>(col) * 3;
          if (r0 >= 0) {
            const std::size_t off = static_cast<std::size_t>(r0) * ncols + base_col;
            jacobian[off] += grad.x;
            jacobian[off + 1] += grad.y;
            jacobian[off + 2] += grad.z;
          }
          if (r1 >= 0) {
            const std::size_t off = static_cast<std::size_t>(r1) * ncols + base_col;
            jacobian[off] -= grad.x;
            jacobian[off + 1] -= grad.y;
            jacobian[off + 2] -= grad.z;
          }
        }
      }
      bool jac_finite = true;
      for (double v : jacobian) {
        if (!std::isfinite(v)) {
          jac_finite = false;
          break;
        }
      }
      if (!jac_finite) break;

      for (std::size_t i = 0; i < m; ++i) {
        rhs[i] = -current_defect[static_cast<std::size_t>(active_regions[i])];
      }
      if (!min_norm_full_row_rank_solve(active_region_count, static_cast<int64_t>(ncols), jacobian,
                                        rhs, step)) {
        break;
      }
      bool any_nonzero = false;
      for (double s : step) {
        if (s != 0.0) {
          any_nonzero = true;
          break;
        }
      }
      if (!any_nonzero) break;

      double fraction = 1.0;
      bool improved = false;
      std::vector<double> trial = values;
      for (int ls = 0; ls < kMaxLineSearch; ++ls) {
        bool same = true;
        bool moved_finite = true;
        for (std::size_t i = 0; i < fs; ++i) {
          const std::size_t base = static_cast<std::size_t>(free_ptr[i]) * 3;
          for (std::size_t c = 0; c < 3; ++c) {
            const double nv = values[base + c] + fraction * step[3 * i + c];
            if (!std::isfinite(nv)) moved_finite = false;
            if (nv != values[base + c]) same = false;
            trial[base + c] = nv;
          }
        }
        if (same) break;
        if (moved_finite && compute_defect(trial, trial_defect)) {
          double trial_size = 0.0;
          for (double d : trial_defect)
            trial_size = std::max(trial_size, std::fabs(d));
          if (std::isfinite(trial_size) && trial_size < current_size) {
            values = trial;
            current_defect = trial_defect;
            current_size = trial_size;
            improved = true;
            if (trial_size <= tolerance) {
              for (std::size_t i = 0; i < pc * 3; ++i)
                points_inout[i] = values[i];
              *out_relative_residual = relative_residual(trial_size);
              *out_restored = 1;
              return PHX_MC_OK;
            }
            if (trial_size < best_size) {
              best_values = values;
              best_defect = current_defect;
              best_size = trial_size;
            }
            break;
          }
        }
        fraction *= 0.5;
        if (fraction == 0.0) break;
      }
      if (!improved) break;
    }
  }

  *out_relative_residual = relative_residual(best_size);
  *out_restored = 0;
  return PHX_MC_OK;
}

}  // namespace phx::mc::multiregion
