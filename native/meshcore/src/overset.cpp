//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Overset assembly (overset.hpp). Construction runs in binary64 with exact
// predicates where a decision is topological (hole parity, wall contact, cut
// separation); donor certification re-checks every chosen pair afterwards:
// exact orientation signs for tetrahedra and a Krawczyk interval enclosure of
// the trilinear inverse for hexahedra, moving to the next ordered candidate
// when a float choice fails the exact check.
#include "overset.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "brep_session.hpp"
#include "directed_interval.hpp"
#include "flat_hash.hpp"
#include "floating_point_mode.hpp"
#include "intersections.hpp"
#include "parallel.hpp"
#include "phx_mesh_wave2.h"
#include "predicates.hpp"

namespace phx::mc::overset {
namespace {

using Clock = std::chrono::steady_clock;
using remesh::Interval;
using FaceKey = std::array<int32_t, 4>;

constexpr std::size_t kHoleChunk = 256;
constexpr std::size_t kCutCellChunk = 64;
constexpr std::size_t kReceptorChunk = 64;

uint32_t resolve_parallelism() noexcept {
  const unsigned int hw = std::thread::hardware_concurrency();
  return hw > 1u ? static_cast<uint32_t>(hw) : 1u;
}

void require_ok(int32_t status, const char* context) {
  if (status != PHX_MC_OK) throw std::runtime_error(context);
}

constexpr int8_t kVertexActive = 0;
constexpr int8_t kVertexReceptor = 1;
constexpr int8_t kVertexHole = 2;
constexpr int8_t kCellActive = 0;
constexpr int8_t kCellFringe = 1;
constexpr int8_t kCellHole = 2;
constexpr int32_t kFound = 0;
constexpr int32_t kOutside = 1;
constexpr int32_t kExcludedDonor = 2;
constexpr int32_t kUnresolved = 5;
constexpr uint8_t kRoleWall = 1;
constexpr uint8_t kRoleBoundary = 2;

// Float location tolerances: construction keeps a candidate within the loose
// band (certification decides it); prove = 0 accepts within the tight band.
constexpr double kCandidateBand = 1e-6;
constexpr double kUnprovedBand = 1e-10;

// Hexahedron corner k sits at reference (kBit[0][k], kBit[1][k], kBit[2][k]).
constexpr std::array<std::array<int, 8>, 3> kBit = {
    {{0, 1, 1, 0, 0, 1, 1, 0}, {0, 0, 1, 1, 0, 0, 1, 1}, {0, 0, 0, 0, 1, 1, 1, 1}}};
// Hexahedron faces as corner cycles.
constexpr std::array<std::array<int, 4>, 6> kHexFaces = {
    {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}}};
// Tetrahedron faces with their opposite corner.
constexpr std::array<std::array<int, 4>, 4> kTetFaces = {
    {{1, 2, 3, 0}, {0, 2, 3, 1}, {0, 1, 3, 2}, {0, 1, 2, 3}}};

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Box {
  std::array<double, 3> lo{}, hi{};
};

Box empty_box() {
  Box box;
  box.lo.fill(std::numeric_limits<double>::infinity());
  box.hi.fill(-std::numeric_limits<double>::infinity());
  return box;
}

void extend(Box& box, const double* p) {
  for (int a = 0; a < 3; ++a) {
    box.lo[a] = std::min(box.lo[a], p[a]);
    box.hi[a] = std::max(box.hi[a], p[a]);
  }
}

void extend(Box& box, const Box& other) {
  for (int a = 0; a < 3; ++a) {
    box.lo[a] = std::min(box.lo[a], other.lo[a]);
    box.hi[a] = std::max(box.hi[a], other.hi[a]);
  }
}

bool box_empty(const Box& box) { return !(box.lo[0] <= box.hi[0]); }

bool contains(const Box& box, const double* p) {
  return box.lo[0] <= p[0] && p[0] <= box.hi[0] && box.lo[1] <= p[1] && p[1] <= box.hi[1] &&
         box.lo[2] <= p[2] && p[2] <= box.hi[2];
}

bool overlaps(const Box& a, const Box& b) {
  return a.lo[0] <= b.hi[0] && b.lo[0] <= a.hi[0] && a.lo[1] <= b.hi[1] && b.lo[1] <= a.hi[1] &&
         a.lo[2] <= b.hi[2] && b.lo[2] <= a.hi[2];
}

// A uniform grid over item boxes. A point's bin and a box's bin range come
// from the same monotone rounded map, so every item whose closed box holds a
// point is listed in that point's bin.
class Bins {
 public:
  void build(const std::vector<Box>& boxes, bool use_x) {
    const int64_t count = static_cast<int64_t>(boxes.size());
    Box all = empty_box();
    for (const Box& box : boxes)
      extend(all, box);
    lo_ = all.lo;
    double product = 1.0;
    int dimensions = 0;
    std::array<double, 3> extent{};
    for (int a = 0; a < 3; ++a) {
      extent[a] = count == 0 ? 0.0 : all.hi[a] - all.lo[a];
      if ((a > 0 || use_x) && extent[a] > 0.0) {
        product *= extent[a];
        ++dimensions;
      }
    }
    const double side = dimensions == 0
                            ? 1.0
                            : std::pow(product / static_cast<double>(std::max<int64_t>(count, 1)),
                                       1.0 / dimensions);
    for (int a = 0; a < 3; ++a) {
      n_[a] = 1;
      if ((a > 0 || use_x) && extent[a] > 0.0 && side > 0.0) {
        n_[a] = static_cast<int64_t>(std::clamp(std::ceil(extent[a] / side), 1.0, 4096.0));
      }
    }
    while (n_[0] * n_[1] * n_[2] > 2 * count + 64) {
      int largest = 0;
      for (int a = 1; a < 3; ++a)
        largest = n_[a] > n_[largest] ? a : largest;
      n_[largest] = std::max<int64_t>(1, n_[largest] / 2);
    }
    for (int a = 0; a < 3; ++a) {
      scale_[a] = n_[a] > 1 ? static_cast<double>(n_[a]) / extent[a] : 0.0;
    }
    const int64_t total = n_[0] * n_[1] * n_[2];
    start_.assign(static_cast<size_t>(total + 1), 0);
    for (const Box& box : boxes) {
      range(box, [&](int64_t bin) { ++start_[static_cast<size_t>(bin + 1)]; });
    }
    for (int64_t bin = 0; bin < total; ++bin)
      start_[bin + 1] += start_[bin];
    items_.resize(static_cast<size_t>(start_[total]));
    std::vector<int64_t> cursor(start_.begin(), start_.end() - 1);
    for (int64_t item = 0; item < count; ++item) {
      range(boxes[item], [&](int64_t bin) { items_[cursor[bin]++] = static_cast<int32_t>(item); });
    }
  }

  template <class Visit>
  void visit_point(const double* p, Visit&& visit) const {
    if (items_.empty()) return;
    const int64_t bin =
        (coordinate(2, p[2]) * n_[1] + coordinate(1, p[1])) * n_[0] + coordinate(0, p[0]);
    for (int64_t k = start_[bin]; k < start_[bin + 1]; ++k)
      visit(items_[k]);
  }

  // Items of every bin the box meets; an item may repeat.
  template <class Visit>
  void visit_box(const Box& box, Visit&& visit) const {
    if (items_.empty()) return;
    range(box, [&](int64_t bin) {
      for (int64_t k = start_[bin]; k < start_[bin + 1]; ++k)
        visit(items_[k]);
    });
  }

 private:
  int64_t coordinate(int axis, double x) const {
    const double t = (x - lo_[axis]) * scale_[axis];
    if (!(t > 0.0)) return 0;
    if (t >= static_cast<double>(n_[axis])) return n_[axis] - 1;
    return static_cast<int64_t>(t);
  }

  template <class Visit>
  void range(const Box& box, Visit&& visit) const {
    const int64_t i0 = coordinate(0, box.lo[0]), i1 = coordinate(0, box.hi[0]);
    const int64_t j0 = coordinate(1, box.lo[1]), j1 = coordinate(1, box.hi[1]);
    const int64_t k0 = coordinate(2, box.lo[2]), k1 = coordinate(2, box.hi[2]);
    for (int64_t k = k0; k <= k1; ++k) {
      for (int64_t j = j0; j <= j1; ++j) {
        for (int64_t i = i0; i <= i1; ++i)
          visit((k * n_[1] + j) * n_[0] + i);
      }
    }
  }

  std::array<double, 3> lo_{}, scale_{};
  std::array<int64_t, 3> n_{1, 1, 1};
  std::vector<int64_t> start_{0, 0};
  std::vector<int32_t> items_;
};

// ------------------------------------------------------------- predicates

int orient(const double* a, const double* b, const double* c, const double* d) {
  return orient3d_filtered(a, b, c, d);
}

int orient_plane(const double* a, const double* b, const double* c, int u, int v) {
  const double a2[2] = {a[u], a[v]}, b2[2] = {b[u], b[v]}, c2[2] = {c[u], c[v]};
  return orient2d_filtered(a2, b2, c2);
}

// The side of p from edge (a, b) in the (y, z) projection, ties broken as the
// Python owner does, so a ray through a shared edge or vertex counts once.
int perturbed_side(const double* a, const double* b, const double* p) {
  const int exact = orient_plane(a, b, p, 1, 2);
  if (exact != 0) return exact;
  if (b[2] != a[2]) return a[2] > b[2] ? 1 : -1;
  return b[1] > a[1] ? 1 : (b[1] < a[1] ? -1 : 0);
}

// Whether p, coplanar with triangle (a, b, c), lies in its closed interior.
bool coplanar_touch(const double* a, const double* b, const double* c, const double* p) {
  static constexpr int kPlanes[3][2] = {{1, 2}, {0, 2}, {0, 1}};
  for (const auto& plane : kPlanes) {
    const int area = orient_plane(a, b, c, plane[0], plane[1]);
    if (area == 0) continue;
    return orient_plane(a, b, p, plane[0], plane[1]) * area >= 0 &&
           orient_plane(b, c, p, plane[0], plane[1]) * area >= 0 &&
           orient_plane(c, a, p, plane[0], plane[1]) * area >= 0;
  }
  // A degenerate triangle: contact on its segment hull.
  for (int axis = 0; axis < 3; ++axis) {
    const double lo = std::min({a[axis], b[axis], c[axis]});
    const double hi = std::max({a[axis], b[axis], c[axis]});
    if (p[axis] < lo || p[axis] > hi) return false;
  }
  return true;
}

// The +x ray from p against triangle (a, b, c): crossing parity and contact.
void ray_triangle(const double* a, const double* b, const double* c, const double* p,
                  bool& crossing, bool& touching) {
  const int volume = orient(a, b, c, p);
  if (volume == 0) {
    touching = touching || coplanar_touch(a, b, c, p);
    return;
  }
  const int s0 = perturbed_side(a, b, p);
  const int s1 = perturbed_side(b, c, p);
  const int s2 = perturbed_side(c, a, p);
  if (s0 == 0 || s0 != s1 || s1 != s2) return;
  const int normal = orient_plane(a, b, c, 1, 2);
  if (volume == -normal) crossing = !crossing;
}

// Closed containment of p in the tetrahedron (a, b, c, d) of orientation sign s != 0.
bool in_tetrahedron(const double* a, const double* b, const double* c, const double* d, int s,
                    const double* p) {
  return orient(p, b, c, d) * s >= 0 && orient(a, p, c, d) * s >= 0 &&
         orient(a, b, p, d) * s >= 0 && orient(a, b, c, p) * s >= 0;
}

// ----------------------------------------------------------- cell geometry

struct Mesh {
  const Input* input;
  const double* x(int64_t vertex) const { return input->vertices + 3 * vertex; }
  const int32_t* row(int64_t cell) const { return input->cells + 8 * cell; }
  bool hex(int64_t cell) const { return input->cells[8 * cell + 4] >= 0; }
  int corners(int64_t cell) const { return hex(cell) ? 8 : 4; }
  Box cell_box(int64_t cell) const {
    Box box = empty_box();
    const int32_t* r = row(cell);
    for (int k = 0, n = corners(cell); k < n; ++k)
      extend(box, x(r[k]));
    return box;
  }
  int face_corners(int64_t face) const { return input->faces[4 * face + 3] >= 0 ? 4 : 3; }
  Box face_box(int64_t face) const {
    Box box = empty_box();
    for (int k = 0, n = face_corners(face); k < n; ++k)
      extend(box, x(input->faces[4 * face + k]));
    return box;
  }
};

void hex_corners(const Mesh& mesh, int64_t cell, double (&v)[8][3]) {
  const int32_t* r = mesh.row(cell);
  for (int k = 0; k < 8; ++k) {
    for (int a = 0; a < 3; ++a)
      v[k][a] = mesh.x(r[k])[a];
  }
}

void trilinear(const double (&v)[8][3], const double* xi, double* point, double (*jacobian)[3]) {
  for (int d = 0; d < 3; ++d) {
    point[d] = 0.0;
    for (int a = 0; a < 3; ++a)
      jacobian[d][a] = 0.0;
  }
  for (int k = 0; k < 8; ++k) {
    double f[3], g[3];
    for (int a = 0; a < 3; ++a) {
      f[a] = kBit[a][k] ? xi[a] : 1.0 - xi[a];
      g[a] = kBit[a][k] ? 1.0 : -1.0;
    }
    const double shape = f[0] * f[1] * f[2];
    const double derivative[3] = {g[0] * f[1] * f[2], f[0] * g[1] * f[2], f[0] * f[1] * g[2]};
    for (int d = 0; d < 3; ++d) {
      point[d] += shape * v[k][d];
      for (int a = 0; a < 3; ++a)
        jacobian[d][a] += derivative[a] * v[k][d];
    }
  }
}

double determinant(const double (*m)[3]) {
  return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
         m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
         m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
}

// The inverse of m by cofactors; false when m is singular.
bool inverse(const double (*m)[3], double (*out)[3]) {
  const double det = determinant(m);
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      const int r0 = (j + 1) % 3, r1 = (j + 2) % 3, c0 = (i + 1) % 3, c1 = (i + 2) % 3;
      out[i][j] = (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) / det;
    }
  }
  return true;
}

// Newton from the cell center for X(xi) = p; false without convergence. A
// step below 1e-8 is in the quadratic regime: one more step reaches rounding
// level, which certification then encloses.
bool hex_newton(const double (&v)[8][3], const double* p, double* xi) {
  xi[0] = xi[1] = xi[2] = 0.5;
  bool polish = false;
  for (int iteration = 0; iteration < 40; ++iteration) {
    double point[3], jacobian[3][3], inv[3][3];
    trilinear(v, xi, point, jacobian);
    if (!inverse(jacobian, inv)) return false;
    const double r[3] = {point[0] - p[0], point[1] - p[1], point[2] - p[2]};
    double step = 0.0;
    for (int a = 0; a < 3; ++a) {
      const double delta = inv[a][0] * r[0] + inv[a][1] * r[1] + inv[a][2] * r[2];
      xi[a] -= delta;
      step = std::max(step, std::fabs(delta));
    }
    if (!std::isfinite(step) || std::fabs(xi[0]) + std::fabs(xi[1]) + std::fabs(xi[2]) > 1e3) {
      return false;
    }
    if (polish) return true;
    polish = step <= 1e-8;
  }
  return false;
}

double hex_volume(const double (&v)[8][3]) {
  // The Jacobian determinant has degree two per axis: two Gauss points are exact.
  const double g[2] = {0.5 - 0.5 / std::sqrt(3.0), 0.5 + 0.5 / std::sqrt(3.0)};
  double volume = 0.0;
  for (double a : g) {
    for (double b : g) {
      for (double c : g) {
        const double xi[3] = {a, b, c};
        double point[3], jacobian[3][3];
        trilinear(v, xi, point, jacobian);
        volume += determinant(jacobian) / 8.0;
      }
    }
  }
  return std::fabs(volume);
}

Interval ival(double value) { return remesh::point(value); }

// Faces as corner cycles by (axis, side): the corners with that reference bit.
constexpr int kBoundFaces[3][2][4] = {
    {{0, 3, 7, 4}, {1, 2, 6, 5}}, {{0, 1, 5, 4}, {3, 2, 6, 7}}, {{0, 1, 2, 3}, {4, 5, 6, 7}}};

constexpr int kUndecided = 2;

using ExactVector = std::array<Expansion, 3>;

Expansion exact_det(const ExactVector& x, const ExactVector& y, const ExactVector& z) {
  return x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) +
         x[2] * (y[0] * z[1] - y[1] * z[0]);
}

remesh::IntervalVector interval_difference(const double* b, const double* a) {
  return remesh::enclosed_difference({b[0], b[1], b[2]}, {a[0], a[1], a[2]});
}

// For a root xi* of X(xi) = p in a box over which jac encloses the Jacobian
// and image encloses X, the exact sign of xi*_axis - side (0: on the face).
// The face (corners a, b, c, d in cycle order) lies on the zero set of
//   Q(x) = t det(e1, e2, x - a) + det(e2, g, x - a) det(e1, g, x - a),
// e1 = b - a, e2 = d - a, g = a - b + c - d, t = det(e1, e2, g) (the plane
// det(e1, e2, x - a) when t = 0), and the slice xi_axis = side maps onto it,
// so Q(X(xi*)) = (xi*_axis - side) dQ(X)/dxi_axis somewhere in the box: the
// exact sign of Q(p) times the box's sign of grad Q . dX/dxi_axis.
// kUndecided when the box does not fix that sign.
int face_side(const double (&v)[8][3], const double* p, int axis, int side,
              const Interval (&jac)[3][3], const Interval (&image)[3]) {
  const int* face = kBoundFaces[axis][side];
  const double *a = v[face[0]], *b = v[face[1]], *c = v[face[2]], *d = v[face[3]];
  const remesh::IntervalVector e1 = interval_difference(b, a), e2 = interval_difference(d, a);
  const remesh::IntervalVector ab = interval_difference(a, b), cd = interval_difference(c, d);
  const remesh::IntervalVector g = {remesh::add(ab[0], cd[0]), remesh::add(ab[1], cd[1]),
                                    remesh::add(ab[2], cd[2])};
  const remesh::IntervalVector q = {remesh::subtract(image[0], ival(a[0])),
                                    remesh::subtract(image[1], ival(a[1])),
                                    remesh::subtract(image[2], ival(a[2]))};
  const remesh::IntervalVector derivative = {jac[0][axis], jac[1][axis], jac[2][axis]};
  const int planar = orient(a, b, d, c);
  Interval h;
  int value;
  if (planar == 0) {
    h = remesh::dot(remesh::cross(e1, e2), derivative);
    value = orient(a, b, d, p);
  } else {
    const remesh::IntervalVector n0 = remesh::cross(e1, e2), n1 = remesh::cross(e2, g),
                                 n2 = remesh::cross(e1, g);
    const Interval t = remesh::dot(e1, remesh::cross(e2, g));
    const Interval s1 = remesh::dot(q, remesh::cross(e1, g));
    const Interval s2 = remesh::dot(q, remesh::cross(e2, g));
    // grad Q = t (e1 x e2) + det(e1, g, q) (e2 x g) + det(e2, g, q) (e1 x g);
    // det(x, y, q) = q . (x x y).
    remesh::IntervalVector gradient;
    for (int k = 0; k < 3; ++k) {
      gradient[k] =
          remesh::add(remesh::add(remesh::multiply(t, n0[k]), remesh::multiply(s1, n1[k])),
                      remesh::multiply(s2, n2[k]));
    }
    h = remesh::dot(gradient, derivative);
    ExactVector x1, x2, xg, xq;
    for (int k = 0; k < 3; ++k) {
      x1[k] = Expansion::difference(b[k], a[k]);
      x2[k] = Expansion::difference(d[k], a[k]);
      xg[k] = Expansion::difference(a[k], b[k]) + Expansion::difference(c[k], d[k]);
      xq[k] = Expansion::difference(p[k], a[k]);
    }
    const Expansion exact = exact_det(x1, x2, xg) * exact_det(x1, x2, xq) +
                            exact_det(x2, xg, xq) * exact_det(x1, xg, xq);
    value = exact.sign();
  }
  const int direction = h.lower > 0.0 ? 1 : (h.upper < 0.0 ? -1 : 0);
  if (direction == 0) return kUndecided;
  return direction * value;
}

// A containment verdict: 1 inside the closed cell, -1 outside, 0 undecided.
// After a successful enclosure, `straddled` marks the faces (bit 2 axis +
// side) whose bound the enclosure straddles and `open` those of them whose
// side stayed undecided.
struct Verdict {
  int value = 0;
  uint8_t open = 0;
  uint8_t straddled = 0;
};

// Krawczyk test of the trilinear inverse at p around xt with box radius r:
// 1 when a unique root is enclosed inside the closed unit cube, -1 when it is
// enclosed outside it, 0 when the test decides nothing.
Verdict krawczyk(const double (&v)[8][3], const double* p, const double* xt, double radius) {
  double point[3], jacobian[3][3], y[3][3];
  trilinear(v, xt, point, jacobian);
  if (!inverse(jacobian, y)) return {};
  Interval box[3], pt[3], one_minus_pt[3], one_minus_box[3];
  for (int a = 0; a < 3; ++a) {
    box[a] = {geometry::next_down(xt[a] - radius), geometry::next_up(xt[a] + radius)};
    pt[a] = ival(xt[a]);
    one_minus_pt[a] = remesh::subtract(ival(1.0), pt[a]);
    one_minus_box[a] = remesh::subtract(ival(1.0), box[a]);
  }
  Interval residual[3] = {ival(0.0), ival(0.0), ival(0.0)};
  Interval image[3] = {ival(0.0), ival(0.0), ival(0.0)};
  Interval jac[3][3];
  for (int d = 0; d < 3; ++d) {
    for (int a = 0; a < 3; ++a)
      jac[d][a] = ival(0.0);
  }
  for (int k = 0; k < 8; ++k) {
    Interval f[3], fb[3];
    for (int a = 0; a < 3; ++a) {
      f[a] = kBit[a][k] ? pt[a] : one_minus_pt[a];
      fb[a] = kBit[a][k] ? box[a] : one_minus_box[a];
    }
    const Interval shape = remesh::multiply(remesh::multiply(f[0], f[1]), f[2]);
    const Interval shape_box = remesh::multiply(remesh::multiply(fb[0], fb[1]), fb[2]);
    const Interval derivative[3] = {remesh::multiply(fb[1], fb[2]), remesh::multiply(fb[0], fb[2]),
                                    remesh::multiply(fb[0], fb[1])};
    for (int d = 0; d < 3; ++d) {
      const Interval corner = ival(v[k][d]);
      residual[d] = remesh::add(residual[d], remesh::multiply(shape, corner));
      image[d] = remesh::add(image[d], remesh::multiply(shape_box, corner));
      for (int a = 0; a < 3; ++a) {
        const Interval term = remesh::multiply(derivative[a], corner);
        jac[d][a] = kBit[a][k] ? remesh::add(jac[d][a], term) : remesh::subtract(jac[d][a], term);
      }
    }
  }
  for (int d = 0; d < 3; ++d)
    residual[d] = remesh::subtract(residual[d], ival(p[d]));
  Interval enclosure[3];
  for (int a = 0; a < 3; ++a) {
    Interval k = pt[a];
    for (int d = 0; d < 3; ++d) {
      k = remesh::subtract(k, remesh::multiply(ival(y[a][d]), residual[d]));
    }
    for (int b = 0; b < 3; ++b) {
      Interval m = ival(a == b ? 1.0 : 0.0);
      for (int d = 0; d < 3; ++d) {
        m = remesh::subtract(m, remesh::multiply(ival(y[a][d]), jac[d][b]));
      }
      k = remesh::add(k, remesh::multiply(m, remesh::subtract(box[b], pt[b])));
    }
    if (!remesh::finite(k) || !(k.lower > box[a].lower) || !(k.upper < box[a].upper)) return {};
    enclosure[a] = k;
  }
  // The unique root xi* of the box lies in the enclosure. A bound the
  // enclosure straddles is decided by the exact side of the face surface.
  Verdict verdict{1, 0, 0};
  for (int a = 0; a < 3; ++a) {
    const Interval& k = enclosure[a];
    if (k.upper < 0.0 || k.lower > 1.0) return {-1, 0, 0};
    for (int side = 0; side < 2; ++side) {
      if (k.lower <= side && side <= k.upper) {
        verdict.straddled |= static_cast<uint8_t>(1u << (2 * a + side));
      }
    }
  }
  bool outside = false;
  for (int bit = 0; bit < 6; ++bit) {
    if (!(verdict.straddled & (1u << bit))) continue;
    const int side = bit % 2;
    const int sign = face_side(v, p, bit / 2, side, jac, image);
    if (sign == kUndecided) {
      verdict.value = 0;
      verdict.open |= static_cast<uint8_t>(1u << bit);
    } else if (sign != 0 && (side == 0) != (sign > 0)) {
      outside = true;
    }
  }
  if (outside) verdict.value = -1;
  return verdict;
}

// Certified containment of p in a hexahedron near the float root xt.
Verdict hex_certify(const double (&v)[8][3], const double* p, const double* xt) {
  Verdict last;
  for (double radius : {1e-9, 1e-12, 1e-14}) {
    const Verdict verdict = krawczyk(v, p, xt, radius);
    if (verdict.value != 0) return verdict;
    if (verdict.open != 0) last = verdict;
  }
  return last;
}

// --------------------------------------------------------------- location

struct Location {
  bool candidate = false;  // within the construction band (or undecided)
  bool converged = true;
  std::array<double, 3> reference{};
  double residual = 0.0;
};

void tet_reference(const Mesh& mesh, int64_t cell, const double* p, Location& location) {
  const int32_t* r = mesh.row(cell);
  const double *a = mesh.x(r[0]), *b = mesh.x(r[1]), *c = mesh.x(r[2]), *d = mesh.x(r[3]);
  double e[3][3], q[3];
  for (int k = 0; k < 3; ++k) {
    e[0][k] = b[k] - a[k];
    e[1][k] = c[k] - a[k];
    e[2][k] = d[k] - a[k];
    q[k] = p[k] - a[k];
  }
  const double m[3][3] = {
      {e[0][0], e[1][0], e[2][0]}, {e[0][1], e[1][1], e[2][1]}, {e[0][2], e[1][2], e[2][2]}};
  double inv[3][3];
  location.converged = inverse(m, inv);
  if (!location.converged) return;
  for (int a2 = 0; a2 < 3; ++a2) {
    location.reference[a2] = inv[a2][0] * q[0] + inv[a2][1] * q[1] + inv[a2][2] * q[2];
  }
  // Clamped and renormalized barycentric weights, as the Python stencil uses.
  double w[4] = {1.0 - location.reference[0] - location.reference[1] - location.reference[2],
                 location.reference[0], location.reference[1], location.reference[2]};
  double total = 0.0;
  for (double& value : w) {
    value = std::max(value, 0.0);
    total += value;
  }
  double residual = 0.0;
  for (int k = 0; k < 3; ++k) {
    const double value = (w[0] * a[k] + w[1] * b[k] + w[2] * c[k] + w[3] * d[k]) / total - p[k];
    residual += value * value;
  }
  location.residual = std::sqrt(residual);
}

// Float location within `band`; with keep_undecided an unconverged hexahedron
// stays a candidate for certification to decide.
void locate(const Mesh& mesh, int64_t cell, const double* p, double band, bool keep_undecided,
            Location& location) {
  if (mesh.hex(cell)) {
    double v[8][3];
    hex_corners(mesh, cell, v);
    location.converged = hex_newton(v, p, location.reference.data());
    if (!location.converged) {
      // Undecided: certification gets its chance only with a converged root.
      location.candidate = keep_undecided;
      return;
    }
    double point[3], jacobian[3][3];
    trilinear(v, location.reference.data(), point, jacobian);
    location.residual = std::hypot(point[0] - p[0], point[1] - p[1], point[2] - p[2]);
    location.candidate = true;
    for (double value : location.reference) {
      location.candidate = location.candidate && value >= -band && value <= 1.0 + band;
    }
    return;
  }
  tet_reference(mesh, cell, p, location);
  if (!location.converged) return;
  const double sum = location.reference[0] + location.reference[1] + location.reference[2];
  location.candidate = sum <= 1.0 + band;
  for (double value : location.reference)
    location.candidate = location.candidate && value >= -band;
}

// Exact or certified containment (Verdict).
Verdict certify(const Mesh& mesh, int64_t cell, const double* p, const Location& location) {
  const int32_t* r = mesh.row(cell);
  if (!mesh.hex(cell)) {
    const double *a = mesh.x(r[0]), *b = mesh.x(r[1]), *c = mesh.x(r[2]), *d = mesh.x(r[3]);
    const int s = orient(a, b, c, d);
    if (s == 0) return {};
    return {in_tetrahedron(a, b, c, d, s, p) ? 1 : -1, 0};
  }
  if (!location.converged) return {};
  double v[8][3];
  hex_corners(mesh, cell, v);
  return hex_certify(v, p, location.reference.data());
}

// The sorted global vertices of a hexahedron's face (axis, side).
FaceKey face_key(const Mesh& mesh, int64_t cell, int axis, int side) {
  const int32_t* r = mesh.row(cell);
  const int* bf = kBoundFaces[axis][side];
  int32_t a = r[bf[0]], b = r[bf[1]], c = r[bf[2]], d = r[bf[3]];
  if (a > b) std::swap(a, b);
  if (c > d) std::swap(c, d);
  if (a > c) std::swap(a, c);
  if (b > d) std::swap(b, d);
  if (b > c) std::swap(b, c);
  return {a, b, c, d};
}

double cell_measure(const Mesh& mesh, int64_t cell) {
  if (mesh.hex(cell)) {
    double v[8][3];
    hex_corners(mesh, cell, v);
    return hex_volume(v);
  }
  const int32_t* r = mesh.row(cell);
  const double *a = mesh.x(r[0]), *b = mesh.x(r[1]), *c = mesh.x(r[2]), *d = mesh.x(r[3]);
  const double m[3][3] = {{b[0] - a[0], c[0] - a[0], d[0] - a[0]},
                          {b[1] - a[1], c[1] - a[1], d[1] - a[1]},
                          {b[2] - a[2], c[2] - a[2], d[2] - a[2]}};
  return std::fabs(determinant(m)) / 6.0;
}

// ------------------------------------------------------------- cut cells

// Whether every point lies strictly on side -s of plane (a, b, c).
bool all_beyond(const double* a, const double* b, const double* c, int s,
                const double* const* points, int count) {
  for (int k = 0; k < count; ++k) {
    if (orient(a, b, c, points[k]) != -s) return false;
  }
  return true;
}

// Whether plane (a, b, c) separates `first` (on one closed side, not all on
// the plane) from `second` (strictly on the other side).
bool supporting_plane_separates(const double* a, const double* b, const double* c,
                                const double* const* first, int first_count,
                                const double* const* second, int second_count) {
  int side = 0;
  for (int k = 0; k < first_count; ++k) {
    const int s = orient(a, b, c, first[k]);
    if (s == 0) continue;
    if (side == 0) {
      side = s;
    } else if (s != side) {
      return false;
    }
  }
  if (side == 0) {
    // A flat first set: either strict side of its plane separates.
    int other = 0;
    for (int k = 0; k < second_count; ++k) {
      const int s = orient(a, b, c, second[k]);
      if (s == 0 || (other != 0 && s != other)) return false;
      other = s;
    }
    return second_count > 0;
  }
  return all_beyond(a, b, c, side, second, second_count);
}

// Whether a cell and a wall element are proved disjoint (by a supporting plane
// of either through three of its corners); false is a conservative cut.
bool separated(const Mesh& mesh, int64_t cell, int64_t face) {
  const int32_t* r = mesh.row(cell);
  const int cell_count = mesh.corners(cell);
  const double* cell_points[8];
  for (int k = 0; k < cell_count; ++k)
    cell_points[k] = mesh.x(r[k]);
  const int face_count = mesh.face_corners(face);
  const double* face_points[4];
  for (int k = 0; k < face_count; ++k)
    face_points[k] = mesh.x(mesh.input->faces[4 * face + k]);
  // Wall planes: the triangle plane, or the corner-hull faces of a quad.
  if (face_count == 3) {
    if (supporting_plane_separates(face_points[0], face_points[1], face_points[2], face_points, 3,
                                   cell_points, cell_count)) {
      return true;
    }
  } else {
    static constexpr int kQuadHull[4][3] = {{0, 1, 2}, {0, 2, 3}, {0, 1, 3}, {1, 2, 3}};
    for (const auto& t : kQuadHull) {
      if (supporting_plane_separates(face_points[t[0]], face_points[t[1]], face_points[t[2]],
                                     face_points, 4, cell_points, cell_count)) {
        return true;
      }
    }
  }
  // Cell planes: tetrahedron faces, or hexahedron face triangles that support the cell.
  if (cell_count == 4) {
    for (const auto& t : kTetFaces) {
      if (supporting_plane_separates(cell_points[t[0]], cell_points[t[1]], cell_points[t[2]],
                                     cell_points, 4, face_points, face_count)) {
        return true;
      }
    }
    return false;
  }
  for (const auto& f : kHexFaces) {
    static constexpr int kSplit[2][3] = {{0, 1, 2}, {0, 2, 3}};
    for (const auto& t : kSplit) {
      if (supporting_plane_separates(cell_points[f[t[0]]], cell_points[f[t[1]]],
                                     cell_points[f[t[2]]], cell_points, 8, face_points,
                                     face_count)) {
        return true;
      }
    }
  }
  return false;
}

// ----------------------------------------------------------------- driver

struct Candidate {
  int32_t tier;  // 0 an active donor, 1 a fringe donor (only with fringe_donors)
  double first, second, measure;
  int32_t name_rank;
  int64_t cell_id;
  int64_t cell;
  int32_t part;
  Location location;
};

bool candidate_before(const Candidate& a, const Candidate& b) {
  if (a.tier != b.tier) return a.tier < b.tier;
  if (a.first != b.first) return a.first < b.first;
  if (a.second != b.second) return a.second < b.second;
  if (a.name_rank != b.name_rank) return a.name_rank < b.name_rank;
  return a.cell_id < b.cell_id;
}

class Assembly {
 public:
  Assembly(const Input& input, const Output& output) : in_(input), out_(output), mesh_{&input} {}

  void run() {
    const auto total = Clock::now();
    std::fill(out_.stats, out_.stats + kStatCount, 0.0);
    const int64_t vertex_count = in_.vertex_offsets[in_.part_count];
    const int64_t cell_count = in_.cell_offsets[in_.part_count];
    hole_.assign(static_cast<size_t>(vertex_count), 0);
    std::fill(out_.wall_contact, out_.wall_contact + vertex_count, uint8_t{0});
    cut_.assign(static_cast<size_t>(cell_count), 0);
    cut_by_.clear();

    auto start = Clock::now();
    for (int32_t part = 0; part < in_.part_count; ++part)
      prepare_walls(part);
    for (int32_t part = 0; part < in_.part_count; ++part)
      hole_map(part);
    out_.stats[0] = seconds_since(start);

    start = Clock::now();
    for (int32_t part = 0; part < in_.part_count; ++part)
      cut_cells(part);
    out_.stats[1] = seconds_since(start);

    start = Clock::now();
    for (int32_t part = 0; part < in_.part_count; ++part)
      fringe(part);
    out_.stats[2] = seconds_since(start);

    start = Clock::now();
    build_donor_indices();
    out_.stats[3] = seconds_since(start);

    start = Clock::now();
    coverage();
    out_.stats[4] = seconds_since(start);

    start = Clock::now();
    construct_donors();
    out_.stats[5] = seconds_since(start);

    start = Clock::now();
    certify_donors();
    out_.stats[6] = seconds_since(start);
    out_.stats[7] = seconds_since(total);
  }

 private:
  struct Wall {
    std::vector<int64_t> faces;  // role-1 faces
    std::vector<Box> boxes;
    Box box = empty_box();
    Bins rays;  // (y, z) bins of the wall faces
    brep::FlatBvh3D bvh3d;
  };

  struct DonorIndex {
    std::vector<int64_t> cells;
    std::vector<Box> boxes;
    Bins bins;
  };

  int32_t part_of_vertex(int64_t vertex) const {
    return static_cast<int32_t>(
        std::upper_bound(in_.vertex_offsets, in_.vertex_offsets + in_.part_count + 1, vertex) -
        in_.vertex_offsets - 1);
  }

  void prepare_walls(int32_t part) {
    if (walls_.empty()) walls_.resize(static_cast<size_t>(in_.part_count));
    Wall& wall = walls_[part];
    for (int64_t face = in_.face_offsets[part]; face < in_.face_offsets[part + 1]; ++face) {
      if (in_.face_roles[face] != kRoleWall) continue;
      wall.faces.push_back(face);
      wall.boxes.push_back(mesh_.face_box(face));
      extend(wall.box, wall.boxes.back());
    }
    if (!wall.faces.empty()) {
      wall.rays.build(wall.boxes, false);
      const size_t n = wall.boxes.size();
      std::vector<double> bmin(3 * n), bmax(3 * n);
      for (size_t i = 0; i < n; ++i) {
        for (int a = 0; a < 3; ++a) {
          bmin[3 * i + a] = wall.boxes[i].lo[a];
          bmax[3 * i + a] = wall.boxes[i].hi[a];
        }
      }
      require_ok(wall.bvh3d.build(static_cast<int64_t>(n), bmin.data(), bmax.data()),
                 "overset wall BVH build failed");
    }
  }

  void hole_map(int32_t part) {
    const int64_t v0 = in_.vertex_offsets[part];
    const int64_t v1 = in_.vertex_offsets[part + 1];
    const std::size_t count = static_cast<std::size_t>(v1 - v0);
    for (int32_t other = 0; other < in_.part_count; ++other) {
      const Wall& wall = walls_[other];
      if (other == part || wall.faces.empty() || count == 0) continue;
      const int32_t status = parallel_for(
          count, ParallelRequest{kHoleChunk, workers_},
          [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
            const GradualNearestScope fp_scope;
            if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
            for (std::size_t offset = begin; offset < end; ++offset) {
              const int64_t v = v0 + static_cast<int64_t>(offset);
              const double* p = mesh_.x(v);
              if (!contains(wall.box, p)) continue;
              bool crossing = false, touching = false;
              wall.rays.visit_point(p, [&](int32_t item) {
                const Box& box = wall.boxes[item];
                if (box.hi[0] < p[0] || p[1] < box.lo[1] || p[1] > box.hi[1] || p[2] < box.lo[2] ||
                    p[2] > box.hi[2]) {
                  return;
                }
                const int64_t face = wall.faces[item];
                const int32_t* q = in_.faces + 4 * face;
                const double *q0 = mesh_.x(q[0]), *q1 = mesh_.x(q[1]), *q2 = mesh_.x(q[2]);
                ray_triangle(q0, q1, q2, p, crossing, touching);
                if (q[3] < 0) return;
                const double* q3 = mesh_.x(q[3]);
                ray_triangle(q0, q2, q3, p, crossing, touching);
                // The bilinear patch lies in its corner tetrahedron.
                const int s = orient(q0, q1, q2, q3);
                if (s != 0 && contains(box, p) && in_tetrahedron(q0, q1, q2, q3, s, p)) {
                  touching = true;
                }
              });
              if (crossing || touching) hole_[v] = 1;
              if (touching) out_.wall_contact[v] = 1;
            }
            return PHX_MC_OK;
          });
      require_ok(status, "overset hole_map parallel_for failed");
    }
  }

  bool enclosing(int64_t cell) const {
    const int32_t* r = mesh_.row(cell);
    for (int k = 0, n = mesh_.corners(cell); k < n; ++k) {
      if (hole_[r[k]]) return true;
    }
    return false;
  }

  void cut_cells(int32_t part) {
    const int64_t first = in_.cell_offsets[part], last = in_.cell_offsets[part + 1];
    for (int32_t other = 0; other < in_.part_count; ++other) {
      const Wall& wall = walls_[other];
      if (other == part || wall.faces.empty()) continue;
      std::vector<int64_t> cells;
      std::vector<Box> boxes;
      for (int64_t cell = first; cell < last; ++cell) {
        const Box box = mesh_.cell_box(cell);
        if (overlaps(box, wall.box) && !enclosing(cell)) {
          cells.push_back(cell);
          boxes.push_back(box);
        }
      }
      if (cells.empty()) continue;
      std::vector<uint8_t> hit(cells.size(), 0);
      const int32_t status =
          parallel_for(cells.size(), ParallelRequest{kCutCellChunk, workers_},
                       [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
                         const GradualNearestScope fp_scope;
                         if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
                         std::vector<int32_t> hits;
                         for (std::size_t k = begin; k < end; ++k) {
                           const int64_t cell = cells[k];
                           wall.bvh3d.query_box(boxes[k].lo.data(), boxes[k].hi.data(), 0.0, hits);
                           for (const int32_t item : hits) {
                             if (!separated(mesh_, cell, wall.faces[static_cast<size_t>(item)])) {
                               hit[k] = 1;
                               break;
                             }
                           }
                         }
                         return PHX_MC_OK;
                       });
      require_ok(status, "overset cut_cells parallel_for failed");
      for (size_t k = 0; k < cells.size(); ++k) {
        if (!hit[k]) continue;
        cut_[cells[k]] = 1;
        cut_by_.emplace_back(cells[k], other);
      }
    }
  }

  void fringe(int32_t part) {
    const int64_t v0 = in_.vertex_offsets[part], v1 = in_.vertex_offsets[part + 1];
    const int64_t c0 = in_.cell_offsets[part], c1 = in_.cell_offsets[part + 1];
    std::vector<uint8_t> boundary(static_cast<size_t>(v1 - v0), 0);
    std::vector<uint8_t> protect(static_cast<size_t>(v1 - v0), 0);
    for (int64_t face = in_.face_offsets[part]; face < in_.face_offsets[part + 1]; ++face) {
      const uint8_t role = in_.face_roles[face];
      if (role != kRoleWall && role != kRoleBoundary) continue;
      auto& mark = role == kRoleWall ? protect : boundary;
      for (int k = 0, n = mesh_.face_corners(face); k < n; ++k)
        mark[in_.faces[4 * face + k] - v0] = 1;
    }
    std::vector<uint8_t> cell_hole(static_cast<size_t>(c1 - c0), 0);
    std::vector<uint8_t> frontier(static_cast<size_t>(v1 - v0), 0);
    for (int64_t cell = c0; cell < c1; ++cell) {
      const bool excluded = in_.cell_excluded[cell] != 0;
      const bool hole = excluded || (cut_[cell] & 1) || enclosing(cell);
      cell_hole[cell - c0] = hole;
      if (!hole) continue;
      const int32_t* r = mesh_.row(cell);
      for (int k = 0, n = mesh_.corners(cell); k < n; ++k)
        frontier[r[k] - v0] = 1;
    }
    int32_t* layers = out_.fringe_layer + v0;
    for (int64_t v = 0; v < v1 - v0; ++v) {
      frontier[v] = (frontier[v] || boundary[v]) && !hole_[v0 + v];
      layers[v] = frontier[v] ? 1 : 0;
    }
    std::vector<uint8_t> grown(static_cast<size_t>(v1 - v0));
    for (int32_t depth = 2; depth <= in_.fringe_layers; ++depth) {
      std::fill(grown.begin(), grown.end(), uint8_t{0});
      for (int64_t cell = c0; cell < c1; ++cell) {
        if (cell_hole[cell - c0]) continue;
        const int32_t* r = mesh_.row(cell);
        const int n = mesh_.corners(cell);
        bool touches = false;
        for (int k = 0; k < n && !touches; ++k)
          touches = frontier[r[k] - v0] != 0;
        if (!touches) continue;
        for (int k = 0; k < n; ++k)
          grown[r[k] - v0] = 1;
      }
      for (int64_t v = 0; v < v1 - v0; ++v) {
        frontier[v] = grown[v] && !hole_[v0 + v] && layers[v] == 0;
        if (frontier[v]) layers[v] = depth;
      }
    }
    for (int64_t v = 0; v < v1 - v0; ++v) {
      if (protect[v] && !hole_[v0 + v]) layers[v] = 0;
      const int8_t status =
          hole_[v0 + v] ? kVertexHole : (layers[v] > 0 ? kVertexReceptor : kVertexActive);
      out_.vertex_status[v0 + v] = status;
      out_.protected_conflict[v0 + v] = protect[v] && status != kVertexActive;
    }
    for (int64_t cell = c0; cell < c1; ++cell) {
      int8_t status = kCellActive;
      if (cell_hole[cell - c0]) {
        status = kCellHole;
      } else {
        const int32_t* r = mesh_.row(cell);
        for (int k = 0, n = mesh_.corners(cell); k < n; ++k) {
          if (layers[r[k] - v0] > 0) status = kCellFringe;
        }
      }
      out_.cell_status[cell] = status;
      // A cut cell with no hole vertex stays ambiguous until coverage() proves it.
      out_.ambiguous[cell] = (cut_[cell] & 1) && !enclosing(cell) ? 1 : 0;
    }
  }

  void build_donor_indices() {
    std::vector<Box> receptor_boxes(static_cast<size_t>(in_.part_count), empty_box());
    for (int32_t part = 0; part < in_.part_count; ++part) {
      for (int64_t v = in_.vertex_offsets[part]; v < in_.vertex_offsets[part + 1]; ++v) {
        if (out_.vertex_status[v] == kVertexReceptor) extend(receptor_boxes[part], mesh_.x(v));
      }
    }
    indices_.resize(static_cast<size_t>(in_.part_count));
    for (int32_t donor = 0; donor < in_.part_count; ++donor) {
      Box query = empty_box();
      for (int32_t part = 0; part < in_.part_count; ++part) {
        if (part != donor && !box_empty(receptor_boxes[part])) extend(query, receptor_boxes[part]);
      }
      DonorIndex& index = indices_[donor];
      if (box_empty(query)) continue;
      for (int64_t cell = in_.cell_offsets[donor]; cell < in_.cell_offsets[donor + 1]; ++cell) {
        const Box box = mesh_.cell_box(cell);
        if (!overlaps(box, query)) continue;
        index.cells.push_back(cell);
        index.boxes.push_back(box);
      }
      index.bins.build(index.boxes, true);
    }
  }

  // Certified containment of p in some cell of `part`.
  bool inside_part(int32_t part, const double* p) const {
    const DonorIndex& index = indices_[part];
    bool found = false;
    index.bins.visit_point(p, [&](int32_t k) {
      if (found || !contains(index.boxes[k], p)) return;
      Location location;
      locate(mesh_, index.cells[k], p, kCandidateBand, true, location);
      found = location.candidate && certify(mesh_, index.cells[k], p, location).value == 1;
    });
    return found;
  }

  // A cut cell C with no hole vertex, cut by part j's wall, is covered when a
  // vertex of C lies (certified) in part j and C's bounds miss every non-wall
  // exterior face of part j: then C stays inside the region bounded by those
  // faces, so its part outside the wall lies in part j.
  void coverage() {
    std::vector<Bins> outer(static_cast<size_t>(in_.part_count));
    std::vector<std::vector<Box>> outer_boxes(static_cast<size_t>(in_.part_count));
    std::vector<uint8_t> outer_built(static_cast<size_t>(in_.part_count), 0);
    for (const auto& [cell, wall_part] : cut_by_) {
      if (!out_.ambiguous[cell] || outer_built[wall_part]) continue;
      for (int64_t face = in_.face_offsets[wall_part]; face < in_.face_offsets[wall_part + 1];
           ++face) {
        if (in_.face_roles[face] != kRoleWall)
          outer_boxes[wall_part].push_back(mesh_.face_box(face));
      }
      outer[wall_part].build(outer_boxes[wall_part], true);
      outer_built[wall_part] = 1;
    }
    std::vector<uint8_t> unproved(static_cast<size_t>(cut_by_.size()), 0);
    const int32_t status = parallel_for(
        cut_by_.size(), ParallelRequest{kCutCellChunk, workers_},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope fp_scope;
          if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
          for (std::size_t k = begin; k < end; ++k) {
            const auto [cell, wall_part] = cut_by_[k];
            if (!out_.ambiguous[cell]) continue;
            const Box box = mesh_.cell_box(cell);
            bool meets = false;
            outer[wall_part].visit_box(box, [&](int32_t item) {
              meets = meets || overlaps(outer_boxes[wall_part][item], box);
            });
            bool anchored = false;
            const int32_t* r = mesh_.row(cell);
            for (int c = 0, n = mesh_.corners(cell); c < n && !anchored && !meets; ++c) {
              anchored = out_.vertex_status[r[c]] == kVertexReceptor &&
                         inside_part(wall_part, mesh_.x(r[c]));
            }
            unproved[k] = meets || !anchored;
          }
          return PHX_MC_OK;
        });
    require_ok(status, "overset coverage parallel_for failed");
    // A cell stays ambiguous when any wall that cuts it lacks the proof.
    std::vector<int64_t> still;
    for (size_t k = 0; k < cut_by_.size(); ++k) {
      if (unproved[k]) still.push_back(cut_by_[k].first);
    }
    for (const auto& [cell, wall_part] : cut_by_) {
      (void)wall_part;
      out_.ambiguous[cell] = 0;
    }
    for (int64_t cell : still)
      out_.ambiguous[cell] = 1;
  }

  void construct_donors() {
    const int64_t vertex_count = in_.vertex_offsets[in_.part_count];
    std::fill(out_.donor_status, out_.donor_status + vertex_count, int32_t{-1});
    std::fill(out_.donor_cell, out_.donor_cell + vertex_count, int64_t{-1});
    std::fill(out_.donor_reference, out_.donor_reference + 3 * vertex_count, 0.0);
    std::fill(out_.donor_residual, out_.donor_residual + vertex_count,
              std::numeric_limits<double>::infinity());
    std::fill(out_.donor_measure, out_.donor_measure + vertex_count,
              std::numeric_limits<double>::infinity());
    std::fill(out_.candidate_parts, out_.candidate_parts + vertex_count, int32_t{0});
    offsets_.assign(1, 0);
    receptors_.clear();
    candidates_.clear();
    blocked_.clear();

    std::vector<int32_t> receptor_parts;
    for (int32_t part = 0; part < in_.part_count; ++part) {
      for (int64_t v = in_.vertex_offsets[part]; v < in_.vertex_offsets[part + 1]; ++v) {
        if (out_.vertex_status[v] != kVertexReceptor) continue;
        receptors_.push_back(v);
        receptor_parts.push_back(part);
      }
    }
    const std::size_t receptor_count = receptors_.size();
    blocked_.assign(receptor_count, 0);
    std::vector<int64_t> receptor_located(receptor_count, 0);
    std::vector<int64_t> receptor_kept(receptor_count, 0);
    const std::size_t num_chunks =
        receptor_count / kReceptorChunk + (receptor_count % kReceptorChunk != 0);
    std::vector<std::vector<Candidate>> chunk_candidates(num_chunks);

    const int32_t status = parallel_for(
        receptor_count, ParallelRequest{kReceptorChunk, workers_},
        [&](std::size_t begin, std::size_t end, ChunkContext& ctx) -> int32_t {
          const GradualNearestScope fp_scope;
          if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
          auto& local_cands = chunk_candidates[ctx.chunk_index];
          std::vector<uint8_t> part_seen(static_cast<size_t>(in_.part_count), 0);
          for (std::size_t slot = begin; slot < end; ++slot) {
            const int64_t v = receptors_[slot];
            const int32_t part = receptor_parts[slot];
            const double* p = mesh_.x(v);
            const size_t local_begin = local_cands.size();
            bool blocked = false;
            int64_t located = 0;
            std::fill(part_seen.begin(), part_seen.end(), uint8_t{0});
            for (int32_t donor = 0; donor < in_.part_count; ++donor) {
              if (donor == part) continue;
              const DonorIndex& index = indices_[donor];
              index.bins.visit_point(p, [&](int32_t k) {
                if (!contains(index.boxes[k], p)) return;
                const int64_t cell = index.cells[k];
                Location location;
                locate(mesh_, cell, p, kCandidateBand, true, location);
                if (!location.candidate) return;
                ++located;
                const bool hole = out_.cell_status[cell] == kCellHole || out_.ambiguous[cell];
                const bool fringe = out_.cell_status[cell] == kCellFringe;
                if (hole || (fringe && !in_.fringe_donors)) {
                  blocked = blocked || location.converged;
                  return;
                }
                part_seen[donor] = 1;
                const double measure = cell_measure(mesh_, cell);
                const double priority = -static_cast<double>(in_.priorities[donor]);
                Candidate candidate{};
                candidate.tier = fringe ? 1 : 0;
                candidate.first = in_.donor_priority == 0 ? measure : priority;
                candidate.second = in_.donor_priority == 0 ? priority : measure;
                candidate.name_rank = in_.name_ranks[donor];
                candidate.cell_id = in_.cell_ids[cell];
                candidate.cell = cell;
                candidate.measure = measure;
                candidate.part = donor;
                candidate.location = location;
                local_cands.push_back(candidate);
              });
            }
            std::sort(local_cands.begin() + static_cast<std::ptrdiff_t>(local_begin),
                      local_cands.end(), candidate_before);
            int32_t seen = 0;
            for (uint8_t flag : part_seen)
              seen += flag;
            out_.candidate_parts[v] = seen;
            blocked_[slot] = blocked ? 1 : 0;
            receptor_located[slot] = located;
            receptor_kept[slot] = static_cast<int64_t>(local_cands.size() - local_begin);
          }
          return PHX_MC_OK;
        });
    require_ok(status, "overset construct_donors parallel_for failed");

    offsets_.reserve(receptor_count + 1);
    int64_t total_located = 0;
    for (std::size_t slot = 0; slot < receptor_count; ++slot) {
      total_located += receptor_located[slot];
      offsets_.push_back(offsets_.back() + receptor_kept[slot]);
    }
    candidates_.reserve(static_cast<size_t>(offsets_.back()));
    for (std::size_t c = 0; c < num_chunks; ++c) {
      const auto& local = chunk_candidates[c];
      candidates_.insert(candidates_.end(), local.begin(), local.end());
    }
    out_.stats[9] = static_cast<double>(receptor_count);
    out_.stats[12] = static_cast<double>(total_located);
  }

  // A candidate whose enclosure straddles faces: either some side stayed
  // open (undecided) or a straddled face proved the receptor outside.
  struct StarCell {
    int64_t candidate;
    uint8_t straddled;
    bool open;
  };

  struct StarScratch {
    std::vector<std::array<FaceKey, 6>> faces;
    std::vector<uint8_t> active;
    FlatHashMap<FaceKey, int32_t> face_counts;
  };

  // Finds the maximal subset of `star` in which every straddled face of every
  // active cell is shared with another active cell (fixed-point core pruning),
  // so bystander outside or unclosed cells from other parts or separate
  // boundary faces cannot poison a valid closed star. Returns the first
  // surviving open candidate in priority order, or -1 if none.
  int64_t closed_star_candidate(const std::vector<StarCell>& star, StarScratch& scratch) const {
    const size_t count = star.size();
    if (count == 0) return -1;
    scratch.faces.resize(count);
    scratch.active.assign(count, 1);
    for (size_t i = 0; i < count; ++i) {
      const int64_t cell = candidates_[star[i].candidate].cell;
      for (int bit = 0; bit < 6; ++bit) {
        scratch.faces[i][static_cast<size_t>(bit)] = face_key(mesh_, cell, bit / 2, bit % 2);
      }
    }
    if (count <= 16) {
      bool changed = true;
      while (changed) {
        changed = false;
        for (size_t i = 0; i < count; ++i) {
          if (!scratch.active[i]) continue;
          const uint8_t straddled = star[i].straddled;
          for (int bit = 0; bit < 6; ++bit) {
            if (!(straddled & (1u << bit))) continue;
            const FaceKey& key = scratch.faces[i][static_cast<size_t>(bit)];
            bool shared = false;
            for (size_t j = 0; j < count; ++j) {
              if (j == i || !scratch.active[j]) continue;
              const auto& other_faces = scratch.faces[j];
              for (int b2 = 0; b2 < 6; ++b2) {
                if (other_faces[static_cast<size_t>(b2)] == key) {
                  shared = true;
                  break;
                }
              }
              if (shared) break;
            }
            if (!shared) {
              scratch.active[i] = 0;
              changed = true;
              break;
            }
          }
        }
      }
    } else {
      scratch.face_counts.clear();
      scratch.face_counts.reserve(count * 6);
      auto adjust_cell = [&](size_t i, int32_t delta) {
        const auto& cell_faces = scratch.faces[i];
        for (int bit = 0; bit < 6; ++bit) {
          const FaceKey& key = cell_faces[static_cast<size_t>(bit)];
          bool dup = false;
          for (int prev = 0; prev < bit; ++prev) {
            if (cell_faces[static_cast<size_t>(prev)] == key) {
              dup = true;
              break;
            }
          }
          if (!dup) scratch.face_counts[key] += delta;
        }
      };
      for (size_t i = 0; i < count; ++i)
        adjust_cell(i, 1);
      bool changed = true;
      while (changed) {
        changed = false;
        for (size_t i = 0; i < count; ++i) {
          if (!scratch.active[i]) continue;
          const uint8_t straddled = star[i].straddled;
          bool unshared = false;
          for (int bit = 0; bit < 6; ++bit) {
            if (!(straddled & (1u << bit))) continue;
            const auto it = scratch.face_counts.find(scratch.faces[i][static_cast<size_t>(bit)]);
            if (it == scratch.face_counts.end() || it->second <= 1) {
              unshared = true;
              break;
            }
          }
          if (unshared) {
            scratch.active[i] = 0;
            adjust_cell(i, -1);
            changed = true;
          }
        }
      }
    }
    for (size_t i = 0; i < count; ++i) {
      if (scratch.active[i] && star[i].open) return star[i].candidate;
    }
    return -1;
  }

  void accept(int64_t v, const Candidate& candidate, bool clamp) const {
    out_.donor_status[v] = kFound;
    out_.donor_cell[v] = candidate.cell;
    for (int a = 0; a < 3; ++a) {
      const double value = candidate.location.reference[a];
      out_.donor_reference[3 * v + a] = clamp ? std::clamp(value, 0.0, 1.0) : value;
    }
    out_.donor_residual[v] = candidate.location.residual;
    out_.donor_measure[v] = candidate.measure;
  }

  void certify_donors() {
    struct CertifyCounts {
      int64_t orphans = 0;
      int64_t repairs = 0;
      int64_t fringe_donors = 0;
      int64_t shared_faces = 0;
    };
    const std::size_t receptor_count = receptors_.size();
    const std::size_t num_chunks =
        receptor_count / kReceptorChunk + (receptor_count % kReceptorChunk != 0);
    std::vector<CertifyCounts> chunk_counts(num_chunks);

    const int32_t status = parallel_for(
        receptor_count, ParallelRequest{kReceptorChunk, workers_},
        [&](std::size_t begin, std::size_t end, ChunkContext& ctx) -> int32_t {
          const GradualNearestScope fp_scope;
          if (!fp_scope.established()) return PHX_MC_INTERNAL_ERROR;
          CertifyCounts local{};
          std::vector<StarCell> star;
          StarScratch star_scratch;
          for (std::size_t slot = begin; slot < end; ++slot) {
            const int64_t v = receptors_[slot];
            const double* p = mesh_.x(v);
            int32_t donor_status = blocked_[slot] ? kExcludedDonor : kOutside;
            bool undecided = false;
            star.clear();
            int64_t chosen = -1;
            for (int64_t k = offsets_[slot]; k < offsets_[slot + 1] && chosen < 0; ++k) {
              const Candidate& candidate = candidates_[k];
              bool accepted = false;
              if (in_.prove) {
                const Verdict verdict = certify(mesh_, candidate.cell, p, candidate.location);
                undecided = undecided || verdict.value == 0;
                accepted = verdict.value == 1;
                if ((verdict.value == 0 && verdict.open != 0) ||
                    (verdict.value == -1 && verdict.straddled != 0)) {
                  star.push_back({k, verdict.straddled, verdict.value == 0});
                }
              } else {
                Location tight;
                locate(mesh_, candidate.cell, p, kUnprovedBand, false, tight);
                accepted = tight.candidate && tight.converged;
              }
              if (accepted) {
                chosen = k;
                accept(v, candidate, false);
              } else {
                ++local.repairs;
              }
            }
            if (chosen < 0) {
              chosen = closed_star_candidate(star, star_scratch);
              if (chosen >= 0) {
                // The first open cell in the surviving closed star, clamped onto the face.
                accept(v, candidates_[chosen], true);
                ++local.shared_faces;
              }
            }
            if (chosen >= 0) {
              local.fringe_donors += candidates_[chosen].tier;
              continue;
            }
            if (undecided) donor_status = kUnresolved;
            ++local.orphans;
            out_.donor_status[v] = donor_status;
          }
          chunk_counts[ctx.chunk_index] = local;
          return PHX_MC_OK;
        });
    require_ok(status, "overset certify_donors parallel_for failed");

    CertifyCounts total{};
    for (std::size_t c = 0; c < num_chunks; ++c) {
      total.orphans += chunk_counts[c].orphans;
      total.repairs += chunk_counts[c].repairs;
      total.fringe_donors += chunk_counts[c].fringe_donors;
      total.shared_faces += chunk_counts[c].shared_faces;
    }
    out_.stats[10] = static_cast<double>(total.orphans);
    out_.stats[11] = static_cast<double>(total.repairs);
    out_.stats[14] = static_cast<double>(total.fringe_donors);
    out_.stats[15] = static_cast<double>(total.shared_faces);
    double holes = 0.0, ambiguous = 0.0;
    for (uint8_t value : hole_)
      holes += value;
    for (int64_t cell = 0; cell < in_.cell_offsets[in_.part_count]; ++cell)
      ambiguous += out_.ambiguous[cell];
    out_.stats[8] = holes;
    out_.stats[13] = ambiguous;
  }

  const Input& in_;
  const Output& out_;
  Mesh mesh_;
  uint32_t workers_ = resolve_parallelism();
  std::vector<uint8_t> hole_, cut_;
  std::vector<std::pair<int64_t, int32_t>> cut_by_;
  std::vector<Wall> walls_;
  std::vector<DonorIndex> indices_;
  std::vector<Candidate> candidates_;
  std::vector<int64_t> offsets_, receptors_;
  std::vector<uint8_t> blocked_;
};

}  // namespace

void assemble(const Input& input, const Output& output) { Assembly(input, output).run(); }

namespace {

inline bool segments_intersect_2d(const double* a, const double* b, const double* c,
                                  const double* d) noexcept {
  const int o1 = orient2d_filtered(a, b, c);
  const int o2 = orient2d_filtered(a, b, d);
  const int o3 = orient2d_filtered(c, d, a);
  const int o4 = orient2d_filtered(c, d, b);
  if ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) {
    if ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)) return true;
  }
  auto on_seg = [](const double* p, const double* q, const double* r) noexcept {
    return r[0] >= std::min(p[0], q[0]) && r[0] <= std::max(p[0], q[0]) &&
           r[1] >= std::min(p[1], q[1]) && r[1] <= std::max(p[1], q[1]);
  };
  if (o1 == 0 && on_seg(a, b, c)) return true;
  if (o2 == 0 && on_seg(a, b, d)) return true;
  if (o3 == 0 && on_seg(c, d, a)) return true;
  if (o4 == 0 && on_seg(c, d, b)) return true;
  return false;
}

inline void ray_segment_2d(const double* a, const double* b, const double* p, bool& crossing,
                           bool& touching) noexcept {
  const int sign = orient2d_filtered(a, b, p);
  if (sign == 0 && p[0] >= std::min(a[0], b[0]) && p[0] <= std::max(a[0], b[0]) &&
      p[1] >= std::min(a[1], b[1]) && p[1] <= std::max(a[1], b[1])) {
    touching = true;
  }
  if ((a[1] > p[1]) != (b[1] > p[1])) {
    const int dir = b[1] > a[1] ? 1 : -1;
    if (sign * dir > 0) crossing = !crossing;
  }
}

struct Location2D {
  bool candidate = false;
  bool converged = false;
  double ref[2]{0.0, 0.0};
  double residual = std::numeric_limits<double>::infinity();
};

void bilinear_eval(const double v[4][2], const double xi[2], double p[2], double jac[2][2]) {
  const double r = xi[0];
  const double s = xi[1];
  const double mr = 1.0 - r;
  const double ms = 1.0 - s;
  const double w[4] = {mr * ms, r * ms, r * s, mr * s};
  const double dr[4] = {-ms, ms, s, -s};
  const double ds[4] = {-mr, -r, r, mr};
  for (int d = 0; d < 2; ++d) {
    p[d] = 0.0;
    jac[d][0] = 0.0;
    jac[d][1] = 0.0;
    for (int k = 0; k < 4; ++k) {
      p[d] += w[k] * v[k][d];
      jac[d][0] += dr[k] * v[k][d];
      jac[d][1] += ds[k] * v[k][d];
    }
  }
}

bool locate_cell_2d(const double* verts, const int32_t* cell, const double* p, double band,
                    bool prove, Location2D& out) {
  out = Location2D{};
  const bool is_quad = cell[3] >= 0;
  if (!is_quad) {
    const double* a = verts + 2 * cell[0];
    const double* b = verts + 2 * cell[1];
    const double* c = verts + 2 * cell[2];
    const double e1x = b[0] - a[0];
    const double e1y = b[1] - a[1];
    const double e2x = c[0] - a[0];
    const double e2y = c[1] - a[1];
    const double det = e1x * e2y - e1y * e2x;
    if (det == 0.0 || !std::isfinite(det)) return false;
    const double px = p[0] - a[0];
    const double py = p[1] - a[1];
    const double r = (px * e2y - py * e2x) / det;
    const double s = (e1x * py - e1y * px) / det;
    if (!std::isfinite(r) || !std::isfinite(s)) return false;
    const double margin = std::min({r, s, 1.0 - r - s});
    const double rx = (a[0] + r * e1x + s * e2x) - p[0];
    const double ry = (a[1] + r * e1y + s * e2y) - p[1];
    out.ref[0] = r;
    out.ref[1] = s;
    out.residual = std::sqrt(rx * rx + ry * ry);
    out.converged = true;
    if (prove) {
      const int tri_sign = orient2d_filtered(a, b, c);
      if (tri_sign == 0) return false;
      const bool inside = orient2d_filtered(a, b, p) * tri_sign >= 0 &&
                          orient2d_filtered(b, c, p) * tri_sign >= 0 &&
                          orient2d_filtered(c, a, p) * tri_sign >= 0;
      out.candidate = inside;
      return inside;
    }
    out.candidate = margin >= -band;
    return out.candidate;
  }

  // Bilinear quad Q1 Newton inversion + optional convex/Krawczyk check.
  double v[4][2];
  for (int k = 0; k < 4; ++k) {
    v[k][0] = verts[2 * cell[k] + 0];
    v[k][1] = verts[2 * cell[k] + 1];
  }
  double xi[2] = {0.5, 0.5};
  double scale = 1.0;
  for (int k = 0; k < 4; ++k) {
    scale = std::max(scale, std::fabs(v[k][0]) + std::fabs(v[k][1]));
  }
  bool conv = false;
  double res = std::numeric_limits<double>::infinity();
  for (int iter = 0; iter < 24; ++iter) {
    double cur[2], jac[2][2];
    bilinear_eval(v, xi, cur, jac);
    const double fx = cur[0] - p[0];
    const double fy = cur[1] - p[1];
    res = std::sqrt(fx * fx + fy * fy);
    if (res <= 1.0e-13 * scale) {
      conv = true;
      break;
    }
    const double det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) break;
    const double dr = (fx * jac[1][1] - fy * jac[0][1]) / det;
    const double ds = (jac[0][0] * fy - jac[1][0] * fx) / det;
    xi[0] -= dr;
    xi[1] -= ds;
    if (!std::isfinite(xi[0]) || !std::isfinite(xi[1]) || std::fabs(xi[0]) > 10.0 ||
        std::fabs(xi[1]) > 10.0) {
      break;
    }
    if (std::max(std::fabs(dr), std::fabs(ds)) <= 1.0e-13) {
      bilinear_eval(v, xi, cur, jac);
      res = std::sqrt((cur[0] - p[0]) * (cur[0] - p[0]) + (cur[1] - p[1]) * (cur[1] - p[1]));
      conv = (res <= 1.0e-10 * scale);
      break;
    }
  }
  out.ref[0] = xi[0];
  out.ref[1] = xi[1];
  out.residual = res;
  out.converged = conv;
  if (!conv) return false;
  const double margin = std::min({xi[0], xi[1], 1.0 - xi[0], 1.0 - xi[1]});
  if (prove) {
    // Verify via exact orient2d against the 4 quad edges when strictly convex or inside tol.
    const int s0 = orient2d_filtered(v[0], v[1], p);
    const int s1 = orient2d_filtered(v[1], v[2], p);
    const int s2 = orient2d_filtered(v[2], v[3], p);
    const int s3 = orient2d_filtered(v[3], v[0], p);
    const int qsign = orient2d_filtered(v[0], v[1], v[2]);
    if (qsign != 0 && s0 * qsign >= 0 && s1 * qsign >= 0 && s2 * qsign >= 0 && s3 * qsign >= 0) {
      out.candidate = true;
      return true;
    }
    out.candidate = (margin >= -kUnprovedBand && res <= 1.0e-10 * scale);
    return out.candidate;
  }
  out.candidate = margin >= -band;
  return out.candidate;
}

double cell_measure_2d(const double* verts, const int32_t* cell) noexcept {
  const double* p0 = verts + 2 * cell[0];
  const double* p1 = verts + 2 * cell[1];
  const double* p2 = verts + 2 * cell[2];
  double area =
      0.5 * std::fabs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]));
  if (cell[3] >= 0) {
    const double* p3 = verts + 2 * cell[3];
    area += 0.5 * std::fabs((p2[0] - p0[0]) * (p3[1] - p0[1]) - (p2[1] - p0[1]) * (p3[0] - p0[0]));
  }
  return area;
}

}  // namespace

void assemble_2d(const phx_mc_overset_2d_parts& in, const phx_mc_overset_2d_result& out) {
  const Clock::time_point t0 = Clock::now();
  for (int i = 0; i < kStatCount; ++i)
    out.stats[i] = 0.0;
  const int64_t total_v = in.vertex_offsets[in.part_count];
  const int64_t total_c = in.cell_offsets[in.part_count];

  std::vector<uint8_t> holes(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> contact(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> cut(static_cast<size_t>(total_c), 0);
  std::vector<uint8_t> boundary_v(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> protected_v(static_cast<size_t>(total_v), 0);

  // Per-part wall edge lists and wall bounding boxes.
  struct Wall2D {
    std::vector<int64_t> edges;
    Box bounds = empty_box();
  };
  std::vector<Wall2D> walls(static_cast<size_t>(in.part_count));
  for (int32_t p = 0; p < in.part_count; ++p) {
    for (int64_t e = in.edge_offsets[p]; e < in.edge_offsets[p + 1]; ++e) {
      const int32_t a = in.edges[2 * e + 0];
      const int32_t b = in.edges[2 * e + 1];
      if (in.edge_roles[e] == kRoleWall) {
        walls[static_cast<size_t>(p)].edges.push_back(e);
        const double pa[3] = {in.vertices[2 * a], in.vertices[2 * a + 1], 0.0};
        const double pb[3] = {in.vertices[2 * b], in.vertices[2 * b + 1], 0.0};
        extend(walls[static_cast<size_t>(p)].bounds, pa);
        extend(walls[static_cast<size_t>(p)].bounds, pb);
        protected_v[static_cast<size_t>(a)] = 1;
        protected_v[static_cast<size_t>(b)] = 1;
      } else if (in.edge_roles[e] == kRoleBoundary) {
        boundary_v[static_cast<size_t>(a)] = 1;
        boundary_v[static_cast<size_t>(b)] = 1;
      }
    }
  }

  // 1. Hole blanking & cut cells.
  std::vector<Box> cell_boxes(static_cast<size_t>(total_c));
  for (int64_t c = 0; c < total_c; ++c) {
    Box b = empty_box();
    const int32_t* r = in.cells + 4 * c;
    const int arity = r[3] >= 0 ? 4 : 3;
    for (int k = 0; k < arity; ++k) {
      const double pt[3] = {in.vertices[2 * r[k]], in.vertices[2 * r[k] + 1], 0.0};
      extend(b, pt);
    }
    cell_boxes[static_cast<size_t>(c)] = b;
  }

  for (int32_t p = 0; p < in.part_count; ++p) {
    for (int32_t other = 0; other < in.part_count; ++other) {
      if (other == p || walls[static_cast<size_t>(other)].edges.empty()) continue;
      const auto& wall = walls[static_cast<size_t>(other)];
      for (int64_t v = in.vertex_offsets[p]; v < in.vertex_offsets[p + 1]; ++v) {
        const double pt[3] = {in.vertices[2 * v], in.vertices[2 * v + 1], 0.0};
        if (!contains(wall.bounds, pt)) continue;
        bool cross = false;
        bool touch = false;
        for (int64_t e : wall.edges) {
          ray_segment_2d(in.vertices + 2 * in.edges[2 * e + 0],
                         in.vertices + 2 * in.edges[2 * e + 1], pt, cross, touch);
        }
        if (cross || touch) holes[static_cast<size_t>(v)] = 1;
        if (touch) contact[static_cast<size_t>(v)] = 1;
      }
      // Cut cell check against wall segments.
      for (int64_t c = in.cell_offsets[p]; c < in.cell_offsets[p + 1]; ++c) {
        if (!overlaps(cell_boxes[static_cast<size_t>(c)], wall.bounds)) continue;
        const int32_t* r = in.cells + 4 * c;
        const int arity = r[3] >= 0 ? 4 : 3;
        bool is_cut = false;
        for (int64_t e : wall.edges) {
          const double* wa = in.vertices + 2 * in.edges[2 * e + 0];
          const double* wb = in.vertices + 2 * in.edges[2 * e + 1];
          for (int k = 0; k < arity; ++k) {
            const double* ca = in.vertices + 2 * r[k];
            const double* cb = in.vertices + 2 * r[(k + 1) % arity];
            if (segments_intersect_2d(ca, cb, wa, wb)) {
              is_cut = true;
              break;
            }
          }
          if (is_cut) break;
          Location2D loc;
          if (locate_cell_2d(in.vertices, r, wa, 0.0, true, loc) ||
              locate_cell_2d(in.vertices, r, wb, 0.0, true, loc)) {
            is_cut = true;
            break;
          }
        }
        if (is_cut) cut[static_cast<size_t>(c)] = 1;
      }
    }
  }

  // 2. Fringe layering per part.
  std::vector<int64_t> receptors;
  std::vector<int32_t> receptor_part;
  for (int32_t p = 0; p < in.part_count; ++p) {
    const int64_t v0 = in.vertex_offsets[p];
    const int64_t v1 = in.vertex_offsets[p + 1];
    const int64_t c0 = in.cell_offsets[p];
    const int64_t c1 = in.cell_offsets[p + 1];
    std::vector<uint8_t> enclosing(static_cast<size_t>(c1 - c0), 0);
    std::vector<uint8_t> cell_hole(static_cast<size_t>(c1 - c0), 0);
    std::vector<uint8_t> touched(static_cast<size_t>(v1 - v0), 0);
    for (int64_t c = c0; c < c1; ++c) {
      const int32_t* r = in.cells + 4 * c;
      const int arity = r[3] >= 0 ? 4 : 3;
      bool enc = false;
      for (int k = 0; k < arity; ++k) {
        if (holes[static_cast<size_t>(r[k])]) enc = true;
      }
      enclosing[static_cast<size_t>(c - c0)] = enc ? 1 : 0;
      const bool ch = enc || cut[static_cast<size_t>(c)] || in.cell_excluded[c];
      cell_hole[static_cast<size_t>(c - c0)] = ch ? 1 : 0;
      if (ch) {
        for (int k = 0; k < arity; ++k)
          touched[static_cast<size_t>(r[k] - v0)] = 1;
      }
    }

    std::vector<int32_t> layer(static_cast<size_t>(v1 - v0), 0);
    std::vector<uint8_t> frontier(static_cast<size_t>(v1 - v0), 0);
    for (int64_t v = v0; v < v1; ++v) {
      const size_t lv = static_cast<size_t>(v - v0);
      if ((touched[lv] || boundary_v[static_cast<size_t>(v)]) && !holes[static_cast<size_t>(v)]) {
        layer[lv] = 1;
        frontier[lv] = 1;
      }
    }
    for (int32_t depth = 2; depth <= in.fringe_layers; ++depth) {
      std::vector<uint8_t> next_f(static_cast<size_t>(v1 - v0), 0);
      for (int64_t c = c0; c < c1; ++c) {
        if (cell_hole[static_cast<size_t>(c - c0)]) continue;
        const int32_t* r = in.cells + 4 * c;
        const int arity = r[3] >= 0 ? 4 : 3;
        bool hits = false;
        for (int k = 0; k < arity; ++k) {
          if (frontier[static_cast<size_t>(r[k] - v0)]) {
            hits = true;
            break;
          }
        }
        if (hits) {
          for (int k = 0; k < arity; ++k) {
            const size_t lv = static_cast<size_t>(r[k] - v0);
            if (!holes[static_cast<size_t>(r[k])] && layer[lv] == 0) {
              layer[lv] = depth;
              next_f[lv] = 1;
            }
          }
        }
      }
      frontier.swap(next_f);
    }

    for (int64_t v = v0; v < v1; ++v) {
      const size_t lv = static_cast<size_t>(v - v0);
      if (protected_v[static_cast<size_t>(v)] && !holes[static_cast<size_t>(v)]) layer[lv] = 0;
      const int8_t vs = holes[static_cast<size_t>(v)]
                            ? kVertexHole
                            : (layer[lv] > 0 ? kVertexReceptor : kVertexActive);
      out.vertex_status[v] = vs;
      out.fringe_layer[v] = layer[lv];
      out.wall_contact[v] = contact[static_cast<size_t>(v)];
      out.protected_conflict[v] =
          (protected_v[static_cast<size_t>(v)] && vs != kVertexActive) ? 1 : 0;
      out.donor_status[v] = kOutside;
      out.donor_cell[v] = -1;
      out.donor_reference[2 * v + 0] = 0.0;
      out.donor_reference[2 * v + 1] = 0.0;
      out.donor_residual[v] = std::numeric_limits<double>::infinity();
      out.donor_measure[v] = std::numeric_limits<double>::infinity();
      out.candidate_parts[v] = 0;
      if (vs == kVertexReceptor) {
        receptors.push_back(v);
        receptor_part.push_back(p);
      }
    }
    for (int64_t c = c0; c < c1; ++c) {
      const size_t lc = static_cast<size_t>(c - c0);
      const int32_t* r = in.cells + 4 * c;
      const int arity = r[3] >= 0 ? 4 : 3;
      bool any_rec = false;
      for (int k = 0; k < arity; ++k) {
        if (layer[static_cast<size_t>(r[k] - v0)] > 0) any_rec = true;
      }
      out.cell_status[c] = cell_hole[lc] ? kCellHole : (any_rec ? kCellFringe : kCellActive);
      out.ambiguous[c] = (cut[static_cast<size_t>(c)] && !enclosing[lc]) ? 1 : 0;
    }
  }

  // 3. Spatial bins per donor part & donor search.
  struct DonorBins2D {
    Bins bins;
    std::vector<Box> boxes;
    std::vector<int64_t> cells;
  };
  std::vector<DonorBins2D> donor_idx(static_cast<size_t>(in.part_count));
  for (int32_t p = 0; p < in.part_count; ++p) {
    auto& d = donor_idx[static_cast<size_t>(p)];
    for (int64_t c = in.cell_offsets[p]; c < in.cell_offsets[p + 1]; ++c) {
      d.boxes.push_back(cell_boxes[static_cast<size_t>(c)]);
      d.cells.push_back(c);
    }
    d.bins.build(d.boxes, true);
  }

  int64_t orphans = 0;
  std::vector<uint8_t> seen_part(static_cast<size_t>(in.part_count), 0);
  for (size_t ridx = 0; ridx < receptors.size(); ++ridx) {
    const int64_t v = receptors[ridx];
    const int32_t own_part = receptor_part[ridx];
    const double pt[3] = {in.vertices[2 * v], in.vertices[2 * v + 1], 0.0};
    struct Cand2D {
      int32_t tier;
      double first;
      double second;
      int32_t name_rank;
      int64_t cell_id;
      int64_t cell;
      double measure;
      Location2D loc;
    };
    bool has_best = false;
    Cand2D best{};
    bool blocked = false;
    std::fill(seen_part.begin(), seen_part.end(), uint8_t{0});

    auto better_than = [](const Cand2D& a, const Cand2D& b) noexcept {
      if (a.tier != b.tier) return a.tier < b.tier;
      if (a.first != b.first) return a.first < b.first;
      if (a.second != b.second) return a.second < b.second;
      if (a.name_rank != b.name_rank) return a.name_rank < b.name_rank;
      return a.cell_id < b.cell_id;
    };

    for (int32_t donor = 0; donor < in.part_count; ++donor) {
      if (donor == own_part) continue;
      const auto& idx = donor_idx[static_cast<size_t>(donor)];
      idx.bins.visit_point(pt, [&](int32_t slot) {
        if (!contains(idx.boxes[static_cast<size_t>(slot)], pt)) return;
        const int64_t cell = idx.cells[static_cast<size_t>(slot)];
        Location2D loc;
        if (!locate_cell_2d(in.vertices, in.cells + 4 * cell, pt, kUnprovedBand, in.prove != 0,
                            loc)) {
          return;
        }
        const bool is_hole = out.cell_status[cell] == kCellHole || out.ambiguous[cell] != 0;
        const bool is_fringe = out.cell_status[cell] == kCellFringe;
        if (is_hole || (is_fringe && !in.fringe_donors)) {
          blocked = true;
          return;
        }
        seen_part[static_cast<size_t>(donor)] = 1;
        const double measure = cell_measure_2d(in.vertices, in.cells + 4 * cell);
        const double prio = -static_cast<double>(in.priorities[donor]);
        Cand2D cand{is_fringe ? 1 : 0,
                    in.donor_priority == 0 ? measure : prio,
                    in.donor_priority == 0 ? prio : measure,
                    in.name_ranks[donor],
                    in.cell_ids[cell],
                    cell,
                    measure,
                    loc};
        if (!has_best || better_than(cand, best)) {
          best = cand;
          has_best = true;
        }
      });
    }
    int32_t part_cnt = 0;
    for (uint8_t s : seen_part)
      part_cnt += s;
    out.candidate_parts[v] = part_cnt;
    if (has_best) {
      out.donor_status[v] = kFound;
      out.donor_cell[v] = best.cell;
      out.donor_reference[2 * v + 0] = best.loc.ref[0];
      out.donor_reference[2 * v + 1] = best.loc.ref[1];
      out.donor_residual[v] = best.loc.residual;
      out.donor_measure[v] = best.measure;
    } else {
      out.donor_status[v] = blocked ? kExcludedDonor : kOutside;
      ++orphans;
    }
  }
  out.stats[6] = seconds_since(t0);
  out.stats[9] = static_cast<double>(receptors.size());
  out.stats[10] = static_cast<double>(orphans);
}

void assemble_polyhedral(const phx_mc_overset_poly_parts& in,
                         const phx_mc_overset_poly_result& out) {
  const Clock::time_point t0 = Clock::now();
  for (int i = 0; i < kStatCount; ++i)
    out.stats[i] = 0.0;
  const int64_t total_v = in.vertex_offsets[in.part_count];
  const int64_t total_c = in.cell_offsets[in.part_count];

  std::vector<uint8_t> holes(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> contact(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> cut(static_cast<size_t>(total_c), 0);
  std::vector<uint8_t> boundary_v(static_cast<size_t>(total_v), 0);
  std::vector<uint8_t> protected_v(static_cast<size_t>(total_v), 0);

  // Build triangulated walls per part.
  struct PolyWall {
    std::vector<std::array<int32_t, 3>> tris;
    std::vector<Box> tri_boxes;
    Bins bins;
    Box bounds = empty_box();
  };
  std::vector<PolyWall> walls(static_cast<size_t>(in.part_count));
  for (int32_t p = 0; p < in.part_count; ++p) {
    auto& w = walls[static_cast<size_t>(p)];
    for (int64_t e = in.ext_face_offsets[p]; e < in.ext_face_offsets[p + 1]; ++e) {
      const int32_t f = in.ext_face_indices[e];
      const uint8_t role = in.ext_face_roles[e];
      const int64_t f0 = in.face_vertex_offsets[f];
      const int64_t f1 = in.face_vertex_offsets[f + 1];
      if (role == kRoleWall) {
        for (int64_t k = f0; k < f1; ++k)
          protected_v[static_cast<size_t>(in.face_vertices[k])] = 1;
        const int32_t a = in.face_vertices[f0];
        for (int64_t k = f0 + 1; k + 1 < f1; ++k) {
          const int32_t b = in.face_vertices[k];
          const int32_t c = in.face_vertices[k + 1];
          w.tris.push_back({a, b, c});
          Box tb = empty_box();
          extend(tb, in.vertices + 3 * a);
          extend(tb, in.vertices + 3 * b);
          extend(tb, in.vertices + 3 * c);
          w.tri_boxes.push_back(tb);
          extend(w.bounds, tb);
        }
      } else if (role == kRoleBoundary) {
        for (int64_t k = f0; k < f1; ++k)
          boundary_v[static_cast<size_t>(in.face_vertices[k])] = 1;
      }
    }
    if (!w.tris.empty()) w.bins.build(w.tri_boxes, false);
  }

  // Cell AABBs, unique cell vertices, and signed volumes.
  std::vector<Box> cell_boxes(static_cast<size_t>(total_c));
  std::vector<double> cell_vol(static_cast<size_t>(total_c), 0.0);
  std::vector<std::vector<int32_t>> cell_verts(static_cast<size_t>(total_c));
  std::vector<std::vector<std::array<int32_t, 3>>> cell_tris(static_cast<size_t>(total_c));

  for (int64_t c = 0; c < total_c; ++c) {
    Box b = empty_box();
    auto& cv = cell_verts[static_cast<size_t>(c)];
    auto& ct = cell_tris[static_cast<size_t>(c)];
    for (int64_t cf = in.cell_face_offsets[c]; cf < in.cell_face_offsets[c + 1]; ++cf) {
      const int32_t f = in.cell_faces[cf];
      const uint8_t orient_out = in.cell_face_orient[cf];
      const int64_t f0 = in.face_vertex_offsets[f];
      const int64_t f1 = in.face_vertex_offsets[f + 1];
      for (int64_t k = f0; k < f1; ++k) {
        const int32_t v = in.face_vertices[k];
        cv.push_back(v);
        extend(b, in.vertices + 3 * v);
      }
      const int32_t a = in.face_vertices[f0];
      for (int64_t k = f0 + 1; k + 1 < f1; ++k) {
        const int32_t v1 = in.face_vertices[k];
        const int32_t v2 = in.face_vertices[k + 1];
        if (orient_out) {
          ct.push_back({a, v1, v2});
        } else {
          ct.push_back({a, v2, v1});
        }
      }
    }
    std::sort(cv.begin(), cv.end());
    cv.erase(std::unique(cv.begin(), cv.end()), cv.end());
    cell_boxes[static_cast<size_t>(c)] = b;
    double ref[3] = {0.0, 0.0, 0.0};
    for (int32_t v : cv) {
      ref[0] += in.vertices[3 * v + 0];
      ref[1] += in.vertices[3 * v + 1];
      ref[2] += in.vertices[3 * v + 2];
    }
    if (!cv.empty()) {
      const double inv = 1.0 / static_cast<double>(cv.size());
      ref[0] *= inv;
      ref[1] *= inv;
      ref[2] *= inv;
    }
    double vol6 = 0.0;
    for (const auto& t : ct) {
      const double* p0 = in.vertices + 3 * t[0];
      const double* p1 = in.vertices + 3 * t[1];
      const double* p2 = in.vertices + 3 * t[2];
      const double ax = p0[0] - ref[0], ay = p0[1] - ref[1], az = p0[2] - ref[2];
      const double bx = p1[0] - ref[0], by = p1[1] - ref[1], bz = p1[2] - ref[2];
      const double cx = p2[0] - ref[0], cy = p2[1] - ref[1], cz = p2[2] - ref[2];
      vol6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }
    cell_vol[static_cast<size_t>(c)] = std::fabs(vol6) / 6.0;
  }

  auto point_in_poly_cell = [&](int64_t cell, const double* p) -> bool {
    bool cross = false;
    bool touch = false;
    for (const auto& t : cell_tris[static_cast<size_t>(cell)]) {
      ray_triangle(in.vertices + 3 * t[0], in.vertices + 3 * t[1], in.vertices + 3 * t[2], p, cross,
                   touch);
      if (touch) return true;
    }
    return cross;
  };

  // 1. Hole blanking & cut cells.
  for (int32_t p = 0; p < in.part_count; ++p) {
    for (int32_t other = 0; other < in.part_count; ++other) {
      if (other == p || walls[static_cast<size_t>(other)].tris.empty()) continue;
      const auto& w = walls[static_cast<size_t>(other)];
      for (int64_t v = in.vertex_offsets[p]; v < in.vertex_offsets[p + 1]; ++v) {
        const double* pt = in.vertices + 3 * v;
        if (!contains(w.bounds, pt)) continue;
        bool cross = false;
        bool touch = false;
        w.bins.visit_point(pt, [&](int32_t tidx) {
          const auto& tb = w.tri_boxes[static_cast<size_t>(tidx)];
          if (pt[1] < tb.lo[1] || pt[1] > tb.hi[1] || pt[2] < tb.lo[2] || pt[2] > tb.hi[2]) return;
          const auto& tr = w.tris[static_cast<size_t>(tidx)];
          ray_triangle(in.vertices + 3 * tr[0], in.vertices + 3 * tr[1], in.vertices + 3 * tr[2],
                       pt, cross, touch);
        });
        if (cross || touch) holes[static_cast<size_t>(v)] = 1;
        if (touch) contact[static_cast<size_t>(v)] = 1;
      }
      std::vector<int64_t> tri_stamp(w.tris.size(), -1);
      for (int64_t c = in.cell_offsets[p]; c < in.cell_offsets[p + 1]; ++c) {
        const Box& cbox = cell_boxes[static_cast<size_t>(c)];
        if (!overlaps(cbox, w.bounds)) continue;
        bool is_cut = false;
        w.bins.visit_box(cbox, [&](int32_t tidx) {
          if (is_cut) return;
          const auto tu = static_cast<size_t>(tidx);
          if (tri_stamp[tu] == c) return;
          tri_stamp[tu] = c;
          const Box& tb = w.tri_boxes[tu];
          if (!overlaps(cbox, tb)) return;
          const auto& wt = w.tris[tu];
          const double* wp[3] = {in.vertices + 3 * wt[0], in.vertices + 3 * wt[1],
                                 in.vertices + 3 * wt[2]};
          const int64_t wid[3] = {wt[0], wt[1], wt[2]};
          for (const auto& ct : cell_tris[static_cast<size_t>(c)]) {
            const double* cp[3] = {in.vertices + 3 * ct[0], in.vertices + 3 * ct[1],
                                   in.vertices + 3 * ct[2]};
            Box ctb = empty_box();
            extend(ctb, cp[0]);
            extend(ctb, cp[1]);
            extend(ctb, cp[2]);
            if (!overlaps(ctb, tb)) continue;
            const int64_t cid[3] = {ct[0], ct[1], ct[2]};
            Contact contact_res{};
            const int32_t res = intersect_triangles(cp, wp, cid, wid, contact_res);
            if (res == PHX_MC_OK && contact_res.kind != PHX_MC_DISJOINT) {
              is_cut = true;
              return;
            }
          }
          if (contains(cbox, wp[0]) && point_in_poly_cell(c, wp[0])) {
            is_cut = true;
          }
        });
        if (is_cut) cut[static_cast<size_t>(c)] = 1;
      }
    }
  }

  // 2. Fringe layering per part.
  std::vector<int64_t> receptors;
  std::vector<int32_t> receptor_part;
  for (int32_t p = 0; p < in.part_count; ++p) {
    const int64_t v0 = in.vertex_offsets[p];
    const int64_t v1 = in.vertex_offsets[p + 1];
    const int64_t c0 = in.cell_offsets[p];
    const int64_t c1 = in.cell_offsets[p + 1];
    std::vector<uint8_t> enclosing(static_cast<size_t>(c1 - c0), 0);
    std::vector<uint8_t> cell_hole(static_cast<size_t>(c1 - c0), 0);
    std::vector<uint8_t> touched(static_cast<size_t>(v1 - v0), 0);
    for (int64_t c = c0; c < c1; ++c) {
      bool enc = false;
      for (int32_t v : cell_verts[static_cast<size_t>(c)]) {
        if (holes[static_cast<size_t>(v)]) enc = true;
      }
      enclosing[static_cast<size_t>(c - c0)] = enc ? 1 : 0;
      const bool ch = enc || cut[static_cast<size_t>(c)] || in.cell_excluded[c];
      cell_hole[static_cast<size_t>(c - c0)] = ch ? 1 : 0;
      if (ch) {
        for (int32_t v : cell_verts[static_cast<size_t>(c)]) {
          touched[static_cast<size_t>(v - v0)] = 1;
        }
      }
    }
    std::vector<int32_t> layer(static_cast<size_t>(v1 - v0), 0);
    std::vector<uint8_t> frontier(static_cast<size_t>(v1 - v0), 0);
    for (int64_t v = v0; v < v1; ++v) {
      const size_t lv = static_cast<size_t>(v - v0);
      if ((touched[lv] || boundary_v[static_cast<size_t>(v)]) && !holes[static_cast<size_t>(v)]) {
        layer[lv] = 1;
        frontier[lv] = 1;
      }
    }
    for (int32_t depth = 2; depth <= in.fringe_layers; ++depth) {
      std::vector<uint8_t> next_f(static_cast<size_t>(v1 - v0), 0);
      for (int64_t c = c0; c < c1; ++c) {
        if (cell_hole[static_cast<size_t>(c - c0)]) continue;
        bool hits = false;
        for (int32_t v : cell_verts[static_cast<size_t>(c)]) {
          if (frontier[static_cast<size_t>(v - v0)]) {
            hits = true;
            break;
          }
        }
        if (hits) {
          for (int32_t v : cell_verts[static_cast<size_t>(c)]) {
            const size_t lv = static_cast<size_t>(v - v0);
            if (!holes[static_cast<size_t>(v)] && layer[lv] == 0) {
              layer[lv] = depth;
              next_f[lv] = 1;
            }
          }
        }
      }
      frontier.swap(next_f);
    }
    for (int64_t v = v0; v < v1; ++v) {
      const size_t lv = static_cast<size_t>(v - v0);
      if (protected_v[static_cast<size_t>(v)] && !holes[static_cast<size_t>(v)]) layer[lv] = 0;
      const int8_t vs = holes[static_cast<size_t>(v)]
                            ? kVertexHole
                            : (layer[lv] > 0 ? kVertexReceptor : kVertexActive);
      out.vertex_status[v] = vs;
      out.fringe_layer[v] = layer[lv];
      out.wall_contact[v] = contact[static_cast<size_t>(v)];
      out.protected_conflict[v] =
          (protected_v[static_cast<size_t>(v)] && vs != kVertexActive) ? 1 : 0;
      out.donor_status[v] = kOutside;
      out.donor_cell[v] = -1;
      out.donor_reference[3 * v + 0] = 0.0;
      out.donor_reference[3 * v + 1] = 0.0;
      out.donor_reference[3 * v + 2] = 0.0;
      out.donor_residual[v] = std::numeric_limits<double>::infinity();
      out.donor_measure[v] = std::numeric_limits<double>::infinity();
      out.candidate_parts[v] = 0;
      if (vs == kVertexReceptor) {
        receptors.push_back(v);
        receptor_part.push_back(p);
      }
    }
    for (int64_t c = c0; c < c1; ++c) {
      const size_t lc = static_cast<size_t>(c - c0);
      bool any_rec = false;
      for (int32_t v : cell_verts[static_cast<size_t>(c)]) {
        if (layer[static_cast<size_t>(v - v0)] > 0) any_rec = true;
      }
      out.cell_status[c] = cell_hole[lc] ? kCellHole : (any_rec ? kCellFringe : kCellActive);
      out.ambiguous[c] = (cut[static_cast<size_t>(c)] && !enclosing[lc]) ? 1 : 0;
    }
  }

  // 3. Spatial bins per donor part & polyhedral donor search.
  struct PolyDonorIdx {
    Bins bins;
    std::vector<Box> boxes;
    std::vector<int64_t> cells;
  };
  std::vector<PolyDonorIdx> donor_idx(static_cast<size_t>(in.part_count));
  for (int32_t p = 0; p < in.part_count; ++p) {
    auto& d = donor_idx[static_cast<size_t>(p)];
    for (int64_t c = in.cell_offsets[p]; c < in.cell_offsets[p + 1]; ++c) {
      d.boxes.push_back(cell_boxes[static_cast<size_t>(c)]);
      d.cells.push_back(c);
    }
    d.bins.build(d.boxes, true);
  }

  int64_t orphans = 0;
  std::vector<uint8_t> seen_part(static_cast<size_t>(in.part_count), 0);
  for (size_t ridx = 0; ridx < receptors.size(); ++ridx) {
    const int64_t v = receptors[ridx];
    const int32_t own_part = receptor_part[ridx];
    const double* pt = in.vertices + 3 * v;
    struct PolyCand {
      int32_t tier;
      double first;
      double second;
      int32_t name_rank;
      int64_t cell_id;
      int64_t cell;
      double measure;
    };
    bool has_best = false;
    PolyCand best{};
    bool blocked = false;
    std::fill(seen_part.begin(), seen_part.end(), uint8_t{0});

    auto better_than = [](const PolyCand& a, const PolyCand& b) noexcept {
      if (a.tier != b.tier) return a.tier < b.tier;
      if (a.first != b.first) return a.first < b.first;
      if (a.second != b.second) return a.second < b.second;
      if (a.name_rank != b.name_rank) return a.name_rank < b.name_rank;
      return a.cell_id < b.cell_id;
    };

    for (int32_t donor = 0; donor < in.part_count; ++donor) {
      if (donor == own_part) continue;
      const auto& idx = donor_idx[static_cast<size_t>(donor)];
      idx.bins.visit_point(pt, [&](int32_t slot) {
        if (!contains(idx.boxes[static_cast<size_t>(slot)], pt)) return;
        const int64_t cell = idx.cells[static_cast<size_t>(slot)];
        if (!point_in_poly_cell(cell, pt)) return;
        const bool is_hole = out.cell_status[cell] == kCellHole || out.ambiguous[cell] != 0;
        const bool is_fringe = out.cell_status[cell] == kCellFringe;
        if (is_hole || (is_fringe && !in.fringe_donors)) {
          blocked = true;
          return;
        }
        seen_part[static_cast<size_t>(donor)] = 1;
        const double measure = cell_vol[static_cast<size_t>(cell)];
        const double prio = -static_cast<double>(in.priorities[donor]);
        PolyCand cand{is_fringe ? 1 : 0,
                      in.donor_priority == 0 ? measure : prio,
                      in.donor_priority == 0 ? prio : measure,
                      in.name_ranks[donor],
                      in.cell_ids[cell],
                      cell,
                      measure};
        if (!has_best || better_than(cand, best)) {
          best = cand;
          has_best = true;
        }
      });
    }
    int32_t part_cnt = 0;
    for (uint8_t s : seen_part)
      part_cnt += s;
    out.candidate_parts[v] = part_cnt;
    if (has_best) {
      out.donor_status[v] = kFound;
      out.donor_cell[v] = best.cell;
      out.donor_reference[3 * v + 0] = pt[0];
      out.donor_reference[3 * v + 1] = pt[1];
      out.donor_reference[3 * v + 2] = pt[2];
      out.donor_residual[v] = 0.0;
      out.donor_measure[v] = best.measure;
    } else {
      out.donor_status[v] = blocked ? kExcludedDonor : kOutside;
      ++orphans;
    }
  }
  out.stats[6] = seconds_since(t0);
  out.stats[9] = static_cast<double>(receptors.size());
  out.stats[10] = static_cast<double>(orphans);
}

}  // namespace phx::mc::overset
