//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Vietoris-Rips & Cech simplicial complexes with tolerance-certified predicate
// margins, plus exact persistence diagram Bottleneck (binary search +
// Hopcroft-Karp + Mendelsohn-Dulmage) and Wasserstein (Jonker-Volgenant LAPJV)
// distances preserving essential-bar forbidden-diagonal semantics.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_graph_tda.h"

struct phx_tda_complex_result {
  std::vector<int64_t> level_counts;
  std::vector<int32_t> simplices_packed;
  std::vector<double> margins;
};

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::FlatHashMap;
using phx::compute::guarded;

inline double euclidean_distance(const double* a, const double* b, int32_t dim) noexcept {
  double sum_sq = 0.0;
  for (int32_t k = 0; k < dim; ++k) {
    const double d = a[k] - b[k];
    sum_sq += d * d;
  }
  return std::sqrt(sum_sq);
}

bool points_identical(const double* a, const double* b, int32_t dim) noexcept {
  for (int32_t k = 0; k < dim; ++k) {
    if (a[k] != b[k]) return false;
  }
  return true;
}

// Fixed relative tolerance for internal linear solver, barycentric KKT, and
// Welzl enclosure verification, decoupled from geometric predicate_tolerance.
constexpr double kSebInternalTol = 1e-11;

// Solve small m x m linear system A * x = b via Gaussian elimination with partial pivoting.
bool solve_linear_small(int32_t m, std::vector<double>& a, std::vector<double>& b,
                        std::vector<double>& x) {
  const auto um = static_cast<std::size_t>(m);
  const std::vector<double> a_orig = a;
  const std::vector<double> b_orig = b;
  double max_a = 0.0;
  for (std::size_t i = 0; i < um * um; ++i) {
    max_a = std::max(max_a, std::abs(a_orig[i]));
  }
  if (max_a == 0.0 || !std::isfinite(max_a)) {
    return false;
  }
  double max_rhs = 0.0;
  for (std::size_t i = 0; i < um; ++i) {
    max_rhs = std::max(max_rhs, std::abs(b_orig[i]));
  }
  for (std::size_t col = 0; col < um; ++col) {
    std::size_t piv = col;
    double best = std::abs(a[col * um + col]);
    for (std::size_t r = col + 1; r < um; ++r) {
      const double val = std::abs(a[r * um + col]);
      if (val > best) {
        best = val;
        piv = r;
      }
    }
    if (best <= 1e-14 * max_a) {
      return false;
    }
    if (piv != col) {
      for (std::size_t j = col; j < um; ++j) {
        std::swap(a[col * um + j], a[piv * um + j]);
      }
      std::swap(b[col], b[piv]);
    }
    const double diag = a[col * um + col];
    for (std::size_t r = col + 1; r < um; ++r) {
      const double factor = a[r * um + col] / diag;
      a[r * um + col] = 0.0;
      for (std::size_t j = col + 1; j < um; ++j) {
        a[r * um + j] -= factor * a[col * um + j];
      }
      b[r] -= factor * b[col];
    }
  }
  x.assign(um, 0.0);
  double max_x = 0.0;
  for (int32_t r = m - 1; r >= 0; --r) {
    const auto ur = static_cast<std::size_t>(r);
    double sum = b[ur];
    for (std::size_t j = ur + 1; j < um; ++j) {
      sum -= a[ur * um + j] * x[j];
    }
    x[ur] = sum / a[ur * um + ur];
    if (!std::isfinite(x[ur])) return false;
    max_x = std::max(max_x, std::abs(x[ur]));
  }
  // Verify scale-invariant backward residual on original system.
  double max_res = 0.0;
  for (std::size_t i = 0; i < um; ++i) {
    double acc = 0.0;
    for (std::size_t j = 0; j < um; ++j) {
      acc += a_orig[i * um + j] * x[j];
    }
    max_res = std::max(max_res, std::abs(acc - b_orig[i]));
  }
  const double scale = max_rhs + static_cast<double>(um) * max_a * max_x;
  return max_res <= kSebInternalTol * scale;
}

struct Ball {
  std::vector<double> center;
  double radius = -1.0;
  bool valid = false;
  bool kkt_certified = false;
};

Ball circumsphere_from_support(const double* cloud, int32_t dim, const std::vector<int32_t>& sup) {
  Ball ball;
  const auto ud = static_cast<std::size_t>(dim);
  ball.center.assign(ud, 0.0);
  const std::size_t s = sup.size();
  if (s == 0) {
    ball.radius = -1.0;
    ball.valid = true;
    ball.kkt_certified = true;
    return ball;
  }
  if (s == 1) {
    const double* p0 = cloud + static_cast<std::size_t>(sup[0]) * ud;
    std::copy(p0, p0 + ud, ball.center.begin());
    ball.radius = 0.0;
    ball.valid = true;
    ball.kkt_certified = true;
    return ball;
  }
  if (s == 2) {
    const double* p0 = cloud + static_cast<std::size_t>(sup[0]) * ud;
    const double* p1 = cloud + static_cast<std::size_t>(sup[1]) * ud;
    for (std::size_t k = 0; k < ud; ++k) {
      ball.center[k] = 0.5 * (p0[k] + p1[k]);
    }
    ball.radius = 0.5 * euclidean_distance(p0, p1, dim);
    ball.valid = true;
    ball.kkt_certified = true;
    return ball;
  }
  const auto m = static_cast<int32_t>(s - 1);
  const auto um = static_cast<std::size_t>(m);
  const double* base = cloud + static_cast<std::size_t>(sup[0]) * ud;
  std::vector<double> dirs(um * ud);
  double max_dir = 0.0;
  for (std::size_t i = 0; i < um; ++i) {
    const double* pi = cloud + static_cast<std::size_t>(sup[i + 1]) * ud;
    for (std::size_t k = 0; k < ud; ++k) {
      const double diff = pi[k] - base[k];
      dirs[i * ud + k] = diff;
      max_dir = std::max(max_dir, std::abs(diff));
    }
  }
  if (max_dir == 0.0 || !std::isfinite(max_dir)) {
    ball.valid = false;
    return ball;
  }
  std::vector<double> scaled_dirs(um * ud);
  std::vector<double> rhs(um);
  for (std::size_t i = 0; i < um; ++i) {
    double norm_sq = 0.0;
    for (std::size_t k = 0; k < ud; ++k) {
      const double sd = dirs[i * ud + k] / max_dir;
      scaled_dirs[i * ud + k] = sd;
      norm_sq += sd * sd;
    }
    rhs[i] = norm_sq;
  }
  std::vector<double> gram(um * um);
  for (std::size_t i = 0; i < um; ++i) {
    for (std::size_t j = i; j < um; ++j) {
      double dot = 0.0;
      for (std::size_t k = 0; k < ud; ++k) {
        dot += scaled_dirs[i * ud + k] * scaled_dirs[j * ud + k];
      }
      const double g = 2.0 * dot;
      gram[i * um + j] = g;
      gram[j * um + i] = g;
    }
  }
  std::vector<double> coeffs;
  if (!solve_linear_small(m, gram, rhs, coeffs)) {
    ball.valid = false;
    return ball;
  }
  std::copy(base, base + ud, ball.center.begin());
  double sum_alpha = 0.0;
  bool convex_hull = true;
  for (std::size_t i = 0; i < um; ++i) {
    sum_alpha += coeffs[i];
    if (coeffs[i] < -kSebInternalTol) convex_hull = false;
    for (std::size_t k = 0; k < ud; ++k) {
      ball.center[k] += coeffs[i] * dirs[i * ud + k];
    }
  }
  if (1.0 - sum_alpha < -kSebInternalTol) convex_hull = false;
  ball.radius = euclidean_distance(base, ball.center.data(), dim);
  ball.valid = std::isfinite(ball.radius);
  ball.kkt_certified = ball.valid && convex_hull;
  return ball;
}

Ball welzl_recurse(const double* cloud, int32_t dim, const std::vector<int32_t>& pts, std::size_t n,
                   std::vector<int32_t>& support) {
  if (n == 0 || static_cast<int32_t>(support.size()) == dim + 1) {
    return circumsphere_from_support(cloud, dim, support);
  }
  Ball b = welzl_recurse(cloud, dim, pts, n - 1, support);
  if (!b.valid) return b;
  const int32_t p_idx = pts[n - 1];
  const double* p = cloud + static_cast<std::size_t>(p_idx) * static_cast<std::size_t>(dim);
  const double eps = kSebInternalTol * b.radius;
  if (b.radius >= 0.0 && euclidean_distance(p, b.center.data(), dim) <= b.radius + eps) {
    return b;
  }
  support.push_back(p_idx);
  Ball b2 = welzl_recurse(cloud, dim, pts, n - 1, support);
  support.pop_back();
  return b2;
}

// Support-subset exact fallback matching _smallest_enclosing_radius in _advanced.py.
bool smallest_enclosing_radius_subsets(const double* cloud, int32_t dim,
                                       const std::vector<int32_t>& pts, double& out_radius) {
  const std::size_t k = pts.size();
  const std::size_t max_s = std::min(k, static_cast<std::size_t>(dim) + 1);
  double best = std::numeric_limits<double>::infinity();
  std::vector<int32_t> sup;
  sup.reserve(max_s);

  auto eval_support = [&]() {
    const Ball b = circumsphere_from_support(cloud, dim, sup);
    if (!b.valid) return;
    double r = 0.0;
    for (const int32_t idx : pts) {
      const double* p = cloud + static_cast<std::size_t>(idx) * static_cast<std::size_t>(dim);
      r = std::max(r, euclidean_distance(p, b.center.data(), dim));
    }
    if (std::isfinite(r) && r < best) {
      best = r;
    }
  };

  // Enumerate all subsets of size 1 .. max_s iteratively via bit/combination recursion.
  auto dfs = [&](auto& self, std::size_t start, std::size_t target) -> void {
    if (sup.size() == target) {
      eval_support();
      return;
    }
    const std::size_t needed = target - sup.size();
    for (std::size_t i = start; i + needed <= k; ++i) {
      sup.push_back(pts[i]);
      self(self, i + 1, target);
      sup.pop_back();
    }
  };

  for (std::size_t s = 1; s <= max_s; ++s) {
    sup.clear();
    dfs(dfs, 0, s);
  }
  if (!std::isfinite(best)) return false;
  out_radius = best;
  return true;
}

bool smallest_enclosing_radius(const double* cloud, int32_t dim, const std::vector<int32_t>& pts,
                               double& out_radius) {
  const std::size_t k = pts.size();
  if (k <= 1) {
    out_radius = 0.0;
    return true;
  }
  if (k == 2) {
    const auto ud = static_cast<std::size_t>(dim);
    out_radius = 0.5 * euclidean_distance(cloud + static_cast<std::size_t>(pts[0]) * ud,
                                          cloud + static_cast<std::size_t>(pts[1]) * ud, dim);
    return std::isfinite(out_radius);
  }
  // Try fast Welzl miniball with KKT optimality check first.
  std::vector<int32_t> support;
  support.reserve(static_cast<std::size_t>(dim) + 1);
  const Ball b = welzl_recurse(cloud, dim, pts, k, support);
  if (b.valid && b.kkt_certified && b.radius >= 0.0) {
    double max_d = 0.0;
    const auto ud = static_cast<std::size_t>(dim);
    for (const int32_t idx : pts) {
      max_d = std::max(max_d, euclidean_distance(cloud + static_cast<std::size_t>(idx) * ud,
                                                 b.center.data(), dim));
    }
    if (std::isfinite(max_d) && max_d <= b.radius * (1.0 + kSebInternalTol)) {
      out_radius = max_d;
      return true;
    }
  }
  // Exact support-subset fallback handles any cocircular/collinear degeneracy.
  return smallest_enclosing_radius_subsets(cloud, dim, pts, out_radius);
}

std::unique_ptr<phx_tda_complex_result> pack_complex_levels(
    const std::vector<std::vector<int32_t>>& level_verts,
    const std::vector<std::vector<double>>& level_margins, phx_tda_complex_summary& out_summary) {
  int32_t max_found = -1;
  for (std::size_t d = 0; d < level_margins.size(); ++d) {
    if (!level_margins[d].empty()) {
      max_found = static_cast<int32_t>(d);
    }
  }
  auto res = std::make_unique<phx_tda_complex_result>();
  int64_t total_simplices = 0;
  int64_t total_packed = 0;
  if (max_found >= 0) {
    const auto nlevels = static_cast<std::size_t>(max_found + 1);
    res->level_counts.resize(nlevels);
    for (std::size_t d = 0; d < nlevels; ++d) {
      const auto count = static_cast<int64_t>(level_margins[d].size());
      res->level_counts[d] = count;
      total_simplices += count;
      total_packed += count * static_cast<int64_t>(d + 1);
    }
    res->simplices_packed.reserve(static_cast<std::size_t>(total_packed));
    res->margins.reserve(static_cast<std::size_t>(total_simplices));
    for (std::size_t d = 0; d < nlevels; ++d) {
      res->simplices_packed.insert(res->simplices_packed.end(), level_verts[d].begin(),
                                   level_verts[d].end());
      res->margins.insert(res->margins.end(), level_margins[d].begin(), level_margins[d].end());
    }
  }
  out_summary.max_found_dim = max_found;
  out_summary.total_simplices = total_simplices;
  out_summary.total_vertices_packed = total_packed;
  return res;
}

// =========================================== Diagram distance helpers

double ground_point_distance(double lb, double ld, double rb, double rd, double ground_order) {
  const double db = std::abs(lb - rb);
  const double dd = std::abs(ld - rd);
  if (std::isinf(ground_order)) {
    return std::max(db, dd);
  }
  if (ground_order == 2.0) {
    return std::hypot(db, dd);
  }
  if (ground_order == 1.0) {
    return db + dd;
  }
  const double hi = std::max(db, dd);
  if (hi == 0.0) return 0.0;
  const double sb = db / hi;
  const double sd = dd / hi;
  return hi * std::pow(std::pow(sb, ground_order) + std::pow(sd, ground_order), 1.0 / ground_order);
}

double ground_diag_distance(double b, double d, double ground_order) {
  const double pers = std::abs(d - b);
  if (std::isinf(ground_order)) {
    return pers * 0.5;
  }
  if (ground_order <= 1.0) {
    return pers;
  }
  return pers * std::pow(2.0, 1.0 / ground_order - 1.0);
}

// Hopcroft-Karp maximum bipartite matching for n_left left nodes and n_right right nodes.
int32_t hopcroft_karp(int32_t n_left, int32_t n_right, const std::vector<std::vector<int32_t>>& adj,
                      std::vector<int32_t>& pair_u, std::vector<int32_t>& pair_v) {
  const auto nl = static_cast<std::size_t>(n_left);
  const auto nr = static_cast<std::size_t>(n_right);
  pair_u.assign(nl, -1);
  pair_v.assign(nr, -1);
  if (n_left == 0 || n_right == 0) return 0;

  constexpr int32_t kInf = std::numeric_limits<int32_t>::max();
  std::vector<int32_t> dist(nl);
  std::vector<int32_t> queue(nl);
  std::vector<std::size_t> iter_pos(nl);

  auto bfs = [&]() -> bool {
    std::size_t qhead = 0;
    std::size_t qtail = 0;
    bool found_free = false;
    for (int32_t u = 0; u < n_left; ++u) {
      const auto uu = static_cast<std::size_t>(u);
      if (pair_u[uu] == -1) {
        dist[uu] = 0;
        queue[qtail++] = u;
      } else {
        dist[uu] = kInf;
      }
    }
    while (qhead < qtail) {
      const int32_t u = queue[qhead++];
      const int32_t du = dist[static_cast<std::size_t>(u)];
      for (const int32_t v : adj[static_cast<std::size_t>(u)]) {
        const int32_t next_u = pair_v[static_cast<std::size_t>(v)];
        if (next_u == -1) {
          found_free = true;
        } else if (dist[static_cast<std::size_t>(next_u)] == kInf) {
          dist[static_cast<std::size_t>(next_u)] = du + 1;
          queue[qtail++] = next_u;
        }
      }
    }
    return found_free;
  };

  auto dfs = [&](auto& self, int32_t u) -> bool {
    const auto uu = static_cast<std::size_t>(u);
    const int32_t du = dist[uu];
    auto& pos = iter_pos[uu];
    const auto& neighbors = adj[uu];
    while (pos < neighbors.size()) {
      const int32_t v = neighbors[pos++];
      const int32_t next_u = pair_v[static_cast<std::size_t>(v)];
      if (next_u == -1 ||
          (dist[static_cast<std::size_t>(next_u)] == du + 1 && self(self, next_u))) {
        pair_u[uu] = v;
        pair_v[static_cast<std::size_t>(v)] = u;
        return true;
      }
    }
    dist[uu] = kInf;
    return false;
  };

  int32_t matching = 0;
  while (bfs()) {
    std::fill(iter_pos.begin(), iter_pos.end(), 0);
    for (int32_t u = 0; u < n_left; ++u) {
      if (pair_u[static_cast<std::size_t>(u)] == -1 && dfs(dfs, u)) {
        ++matching;
      }
    }
  }
  return matching;
}

// Constructive Mendelsohn-Dulmage merge of M1 (covers S_req) and M2 (covers T_req)
// into a single matching M on S x T covering S_req U T_req.
void mendelsohn_dulmage_merge(int32_t ns, int32_t nt, const std::vector<int32_t>& m1_s_to_t,
                              const std::vector<int32_t>& m2_t_to_s,
                              std::vector<int32_t>& out_s_to_t) {
  const auto uns = static_cast<std::size_t>(ns);
  const auto unt = static_cast<std::size_t>(nt);
  std::vector<int32_t> m1_t_to_s(unt, -1);
  for (int32_t s = 0; s < ns; ++s) {
    const int32_t t = m1_s_to_t[static_cast<std::size_t>(s)];
    if (t >= 0) m1_t_to_s[static_cast<std::size_t>(t)] = s;
  }
  std::vector<int32_t> m2_s_to_t(uns, -1);
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t s = m2_t_to_s[static_cast<std::size_t>(t)];
    if (s >= 0) m2_s_to_t[static_cast<std::size_t>(s)] = t;
  }

  out_s_to_t.assign(uns, -1);
  std::vector<uint8_t> vis_s(uns, 0);
  std::vector<uint8_t> vis_t(unt, 0);

  // Step 1: Shared edges (M1 cap M2).
  for (int32_t s = 0; s < ns; ++s) {
    const auto us = static_cast<std::size_t>(s);
    if (m1_s_to_t[us] >= 0 && m1_s_to_t[us] == m2_s_to_t[us]) {
      const int32_t t = m1_s_to_t[us];
      out_s_to_t[us] = t;
      vis_s[us] = 1;
      vis_t[static_cast<std::size_t>(t)] = 1;
    }
  }

  // Helper to trace a maximal alternating path starting from an endpoint (degree 1 in M1 U M2).
  auto trace_from_s_m1 = [&](int32_t start_s) {
    // start_s has M1 edge only (no M2 edge).
    std::vector<std::pair<int32_t, int32_t>> m1_edges;
    int32_t cur_s = start_s;
    while (cur_s >= 0 && vis_s[static_cast<std::size_t>(cur_s)] == 0) {
      vis_s[static_cast<std::size_t>(cur_s)] = 1;
      const int32_t t = m1_s_to_t[static_cast<std::size_t>(cur_s)];
      if (t < 0) break;
      vis_t[static_cast<std::size_t>(t)] = 1;
      m1_edges.emplace_back(cur_s, t);
      cur_s = m2_t_to_s[static_cast<std::size_t>(t)];
    }
    if (cur_s >= 0 && vis_s[static_cast<std::size_t>(cur_s)] == 0) {
      vis_s[static_cast<std::size_t>(cur_s)] = 1;
    }
    // Both odd-length (ends in T with M1) and even-length (ends in S without M1, so not in S_req)
    // are covered by taking all M1 edges!
    for (const auto& [s, t] : m1_edges) {
      out_s_to_t[static_cast<std::size_t>(s)] = t;
    }
  };

  auto trace_from_t_m2 = [&](int32_t start_t) {
    // start_t has M2 edge only (no M1 edge).
    std::vector<std::pair<int32_t, int32_t>> m2_edges;
    int32_t cur_t = start_t;
    while (cur_t >= 0 && vis_t[static_cast<std::size_t>(cur_t)] == 0) {
      vis_t[static_cast<std::size_t>(cur_t)] = 1;
      const int32_t s = m2_t_to_s[static_cast<std::size_t>(cur_t)];
      if (s < 0) break;
      vis_s[static_cast<std::size_t>(s)] = 1;
      m2_edges.emplace_back(s, cur_t);
      cur_t = m1_s_to_t[static_cast<std::size_t>(s)];
    }
    if (cur_t >= 0 && vis_t[static_cast<std::size_t>(cur_t)] == 0) {
      vis_t[static_cast<std::size_t>(cur_t)] = 1;
    }
    // Both odd-length (ends in S with M2) and even-length (ends in T without M2, so not in T_req)
    // are covered by taking all M2 edges!
    for (const auto& [s, t] : m2_edges) {
      out_s_to_t[static_cast<std::size_t>(s)] = t;
    }
  };

  // Step 2: Paths starting at S vertices covered only by M1.
  for (int32_t s = 0; s < ns; ++s) {
    const auto us = static_cast<std::size_t>(s);
    if (vis_s[us] == 0 && m1_s_to_t[us] >= 0 && m2_s_to_t[us] == -1) {
      trace_from_s_m1(s);
    }
  }

  // Step 3: Paths starting at T vertices covered only by M2.
  for (int32_t t = 0; t < nt; ++t) {
    const auto ut = static_cast<std::size_t>(t);
    if (vis_t[ut] == 0 && m2_t_to_s[ut] >= 0 && m1_t_to_s[ut] == -1) {
      trace_from_t_m2(t);
    }
  }

  // Step 4: Remaining unvisited vertices belong to even cycles (or paths with endpoints covered
  // only by the opposite matching, which were already visited from their other endpoint unless
  // both endpoints were S-with-M2-only / T-with-M1-only, impossible for alternating paths of
  // opposite parity). Take M1 edges on all remaining cycles.
  for (int32_t s = 0; s < ns; ++s) {
    const auto us = static_cast<std::size_t>(s);
    if (vis_s[us] == 0 && m1_s_to_t[us] >= 0) {
      int32_t cur_s = s;
      while (cur_s >= 0 && vis_s[static_cast<std::size_t>(cur_s)] == 0) {
        vis_s[static_cast<std::size_t>(cur_s)] = 1;
        const int32_t t = m1_s_to_t[static_cast<std::size_t>(cur_s)];
        if (t < 0) break;
        vis_t[static_cast<std::size_t>(t)] = 1;
        out_s_to_t[static_cast<std::size_t>(cur_s)] = t;
        cur_s = m2_t_to_s[static_cast<std::size_t>(t)];
      }
    }
  }
}

// Jonker-Volgenant / Crouse shortest-augmenting-path linear assignment solver
// for a finite dense n x n cost matrix (row-major).
bool lapjv_solve(int32_t n, const std::vector<double>& cost, std::vector<int32_t>& col4row) {
  const auto un = static_cast<std::size_t>(n);
  col4row.assign(un, -1);
  if (n == 0) return true;

  std::vector<double> u(un, 0.0);
  std::vector<double> v(un, 0.0);
  std::vector<int32_t> row4col(un, -1);
  std::vector<int32_t> path(un, -1);
  std::vector<double> shortest(un);
  std::vector<uint8_t> sr(un);
  std::vector<uint8_t> sc(un);
  std::vector<int32_t> remaining(un);

  for (int32_t cur_row = 0; cur_row < n; ++cur_row) {
    double min_val = 0.0;
    int32_t num_rem = n;
    for (int32_t j = 0; j < n; ++j) {
      const auto uj = static_cast<std::size_t>(j);
      remaining[uj] = n - 1 - j;
      shortest[uj] = std::numeric_limits<double>::infinity();
      sr[uj] = 0;
      sc[uj] = 0;
    }

    int32_t i = cur_row;
    int32_t sink = -1;
    while (sink == -1) {
      int32_t best_it = -1;
      double lowest = std::numeric_limits<double>::infinity();
      sr[static_cast<std::size_t>(i)] = 1;
      const double* row_cost = cost.data() + static_cast<std::size_t>(i) * un;
      const double ui = u[static_cast<std::size_t>(i)];

      for (int32_t it = 0; it < num_rem; ++it) {
        const int32_t j = remaining[static_cast<std::size_t>(it)];
        const auto uj = static_cast<std::size_t>(j);
        const double r = min_val + row_cost[uj] - ui - v[uj];
        if (r < shortest[uj]) {
          path[uj] = i;
          shortest[uj] = r;
        }
        if (shortest[uj] < lowest || (shortest[uj] == lowest && row4col[uj] == -1)) {
          lowest = shortest[uj];
          best_it = it;
        }
      }
      if (best_it < 0 || !std::isfinite(lowest)) {
        return false;
      }
      min_val = lowest;
      const int32_t j = remaining[static_cast<std::size_t>(best_it)];
      const auto uj = static_cast<std::size_t>(j);
      if (row4col[uj] == -1) {
        sink = j;
      } else {
        i = row4col[uj];
      }
      sc[uj] = 1;
      --num_rem;
      remaining[static_cast<std::size_t>(best_it)] = remaining[static_cast<std::size_t>(num_rem)];
    }

    u[static_cast<std::size_t>(cur_row)] += min_val;
    for (int32_t r = 0; r < n; ++r) {
      const auto ur = static_cast<std::size_t>(r);
      if (sr[ur] != 0 && r != cur_row) {
        u[ur] += min_val - shortest[static_cast<std::size_t>(col4row[ur])];
      }
    }
    for (int32_t c = 0; c < n; ++c) {
      const auto uc = static_cast<std::size_t>(c);
      if (sc[uc] != 0) {
        v[uc] -= min_val - shortest[uc];
      }
    }

    int32_t j = sink;
    while (true) {
      const auto uj = static_cast<std::size_t>(j);
      const int32_t r = path[uj];
      const auto ur = static_cast<std::size_t>(r);
      row4col[uj] = r;
      const int32_t prev_j = col4row[ur];
      col4row[ur] = j;
      if (r == cur_row) break;
      j = prev_j;
    }
  }
  return true;
}

void build_augmented_assignment(int64_t source_count, int64_t target_count,
                                const std::vector<std::pair<int32_t, int32_t>>& matched_pairs,
                                int32_t* out_assignment) {
  const auto n = static_cast<std::size_t>(source_count);
  const auto m = static_cast<std::size_t>(target_count);
  std::vector<uint8_t> matched_s(n, 0);
  std::vector<uint8_t> matched_t(m, 0);
  for (const auto& [s_idx, t_idx] : matched_pairs) {
    out_assignment[static_cast<std::size_t>(s_idx)] = t_idx;
    matched_s[static_cast<std::size_t>(s_idx)] = 1;
    matched_t[static_cast<std::size_t>(t_idx)] = 1;
  }
  std::vector<int32_t> free_diag_cols;
  free_diag_cols.reserve(matched_pairs.size());
  for (std::size_t i = 0; i < n; ++i) {
    if (matched_s[i] == 0) {
      out_assignment[i] = static_cast<int32_t>(m + i);
    } else {
      free_diag_cols.push_back(static_cast<int32_t>(m + i));
    }
  }
  std::size_t cursor = 0;
  for (std::size_t j = 0; j < m; ++j) {
    if (matched_t[j] == 0) {
      out_assignment[n + j] = static_cast<int32_t>(j);
    } else {
      out_assignment[n + j] = free_diag_cols[cursor++];
    }
  }
}

int32_t validate_diagram_inputs(int64_t count, const int32_t* degrees, const double* births,
                                const double* deaths, const uint8_t* finite) {
  if (count < 0 || count > std::numeric_limits<int32_t>::max()) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (count == 0) return PHX_COMPUTE_OK;
  if (degrees == nullptr || births == nullptr || deaths == nullptr || finite == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  for (int64_t i = 0; i < count; ++i) {
    if (degrees[i] < 0) return PHX_COMPUTE_RANGE_ERROR;
    if (!std::isfinite(births[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    if (finite[i] != 0 && !std::isfinite(deaths[i])) return PHX_COMPUTE_NONFINITE_INPUT;
  }
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_tda_rips_simplices(
    int64_t num_points, int32_t ambient_dim, const double* points, double radius,
    int32_t maximum_dimension, int64_t maximum_simplices, double predicate_tolerance,
    phx_tda_complex_summary* out_summary, phx_tda_complex_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (out_summary == nullptr || out_result == nullptr || points == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_points <= 0 || ambient_dim <= 0 || maximum_dimension < 0 || maximum_simplices < 1 ||
        num_points > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(radius) || radius <= 0.0 || !std::isfinite(predicate_tolerance) ||
        predicate_tolerance <= 0.0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_points, ambient_dim, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto n = static_cast<std::size_t>(num_points);
    const auto d_amb = static_cast<std::size_t>(ambient_dim);
    for (std::size_t i = 0; i < n * d_amb; ++i) {
      if (!std::isfinite(points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    // Check 0-simplex ambiguity (diameter = 0, margin = radius).
    if (std::abs(radius) <= predicate_tolerance) {
      return PHX_COMPUTE_UNRESOLVED;
    }

    // Build sparse forward adjacency graph with ambiguity checks on every pair.
    struct Neighbor {
      int32_t v;
      double dist;
    };
    std::vector<std::vector<Neighbor>> adj(n);
    if (n >= 2) {
      for (std::size_t u = 0; u < n; ++u) {
        const double* pu = points + u * d_amb;
        for (std::size_t v = u + 1; v < n; ++v) {
          const double* pv = points + v * d_amb;
          if (points_identical(pu, pv, ambient_dim)) {
            return PHX_COMPUTE_INVALID_INPUT;
          }
          if (maximum_dimension >= 1) {
            const double dist = euclidean_distance(pu, pv, ambient_dim);
            const double margin = radius - dist;
            if (std::abs(margin) <= predicate_tolerance) {
              return PHX_COMPUTE_UNRESOLVED;
            }
            if (margin > 0.0) {
              adj[u].push_back(Neighbor{static_cast<int32_t>(v), dist});
            }
          }
        }
      }
    }

    if (num_points > maximum_simplices) {
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }

    const auto max_dim_cap =
        static_cast<std::size_t>(std::min<int64_t>(maximum_dimension, num_points - 1));
    std::vector<std::vector<int32_t>> level_verts(max_dim_cap + 1);
    std::vector<std::vector<double>> level_margins(max_dim_cap + 1);

    level_verts[0].reserve(n);
    level_margins[0].reserve(n);
    for (std::size_t u = 0; u < n; ++u) {
      level_verts[0].push_back(static_cast<int32_t>(u));
      level_margins[0].push_back(radius);
    }

    int64_t total_simplices = num_points;
    std::vector<int32_t> clique;
    clique.reserve(max_dim_cap + 1);

    auto expand = [&](auto& self, double cur_diam,
                      const std::vector<Neighbor>& candidates) -> int32_t {
      const std::size_t dim = clique.size();
      std::vector<Neighbor> next_cands;
      for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
        const int32_t w = candidates[idx].v;
        const double new_diam = std::max(cur_diam, candidates[idx].dist);
        const double margin = radius - new_diam;
        if (total_simplices >= maximum_simplices) {
          return PHX_COMPUTE_CAPACITY_EXCEEDED;
        }
        ++total_simplices;
        for (const int32_t member : clique) {
          level_verts[dim].push_back(member);
        }
        level_verts[dim].push_back(w);
        level_margins[dim].push_back(margin);

        if (dim < max_dim_cap && idx + 1 < candidates.size()) {
          const auto& adj_w = adj[static_cast<std::size_t>(w)];
          if (!adj_w.empty()) {
            next_cands.clear();
            std::size_t a = idx + 1;
            std::size_t b = 0;
            while (a < candidates.size() && b < adj_w.size()) {
              if (candidates[a].v < adj_w[b].v) {
                ++a;
              } else if (adj_w[b].v < candidates[a].v) {
                ++b;
              } else {
                next_cands.push_back(
                    Neighbor{candidates[a].v, std::max(candidates[a].dist, adj_w[b].dist)});
                ++a;
                ++b;
              }
            }
            if (!next_cands.empty()) {
              clique.push_back(w);
              const int32_t st = self(self, new_diam, next_cands);
              clique.pop_back();
              if (st != PHX_COMPUTE_OK) return st;
            }
          }
        }
      }
      return PHX_COMPUTE_OK;
    };

    if (max_dim_cap >= 1) {
      for (std::size_t u = 0; u < n; ++u) {
        if (adj[u].empty()) continue;
        clique.clear();
        clique.push_back(static_cast<int32_t>(u));
        const int32_t st = expand(expand, 0.0, adj[u]);
        if (st != PHX_COMPUTE_OK) return st;
      }
    }

    auto result = pack_complex_levels(level_verts, level_margins, *out_summary);
    *out_result = result.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_cech_simplices(
    int64_t num_points, int32_t ambient_dim, const double* points, double radius,
    int32_t maximum_dimension, int64_t maximum_simplices, double predicate_tolerance,
    phx_tda_complex_summary* out_summary, phx_tda_complex_result** out_result) {
  return guarded([&]() -> int32_t {
    if (out_result != nullptr) *out_result = nullptr;
    if (out_summary == nullptr || out_result == nullptr || points == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_points <= 0 || ambient_dim <= 0 || maximum_dimension < 0 || maximum_simplices < 1 ||
        num_points > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(radius) || radius <= 0.0 || !std::isfinite(predicate_tolerance) ||
        predicate_tolerance <= 0.0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_points, ambient_dim, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto n = static_cast<std::size_t>(num_points);
    const auto d_amb = static_cast<std::size_t>(ambient_dim);
    for (std::size_t i = 0; i < n * d_amb; ++i) {
      if (!std::isfinite(points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    if (std::abs(radius) <= predicate_tolerance) {
      return PHX_COMPUTE_UNRESOLVED;
    }

    // Any simplex with r_SEB <= radius + tol must have pairwise diameter <= 2 * (radius + tol).
    const double edge_limit =
        2.0 * (radius + 2.0 * predicate_tolerance) + 1e-12 * std::max(1.0, radius);
    std::vector<std::vector<int32_t>> adj(n);
    if (n >= 2) {
      for (std::size_t u = 0; u < n; ++u) {
        const double* pu = points + u * d_amb;
        for (std::size_t v = u + 1; v < n; ++v) {
          const double* pv = points + v * d_amb;
          if (points_identical(pu, pv, ambient_dim)) {
            return PHX_COMPUTE_INVALID_INPUT;
          }
          if (maximum_dimension >= 1) {
            const double dist = euclidean_distance(pu, pv, ambient_dim);
            if (dist <= edge_limit) {
              adj[u].push_back(static_cast<int32_t>(v));
            }
          }
        }
      }
    }

    if (num_points > maximum_simplices) {
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }

    const auto max_dim_cap =
        static_cast<std::size_t>(std::min<int64_t>(maximum_dimension, num_points - 1));
    std::vector<std::vector<int32_t>> level_verts(max_dim_cap + 1);
    std::vector<std::vector<double>> level_margins(max_dim_cap + 1);

    level_verts[0].reserve(n);
    level_margins[0].reserve(n);
    for (std::size_t u = 0; u < n; ++u) {
      level_verts[0].push_back(static_cast<int32_t>(u));
      level_margins[0].push_back(radius);
    }

    int64_t total_simplices = num_points;
    std::vector<int32_t> clique;
    clique.reserve(max_dim_cap + 1);

    auto expand = [&](auto& self, const std::vector<int32_t>& candidates) -> int32_t {
      const std::size_t dim = clique.size();
      std::vector<int32_t> next_cands;
      for (std::size_t idx = 0; idx < candidates.size(); ++idx) {
        const int32_t w = candidates[idx];
        clique.push_back(w);
        double seb_r = 0.0;
        if (!smallest_enclosing_radius(points, ambient_dim, clique, seb_r)) {
          clique.pop_back();
          return PHX_COMPUTE_DEGENERATE_INPUT;
        }
        const double margin = radius - seb_r;
        if (std::abs(margin) <= predicate_tolerance) {
          clique.pop_back();
          return PHX_COMPUTE_UNRESOLVED;
        }
        if (margin > 0.0) {
          if (total_simplices >= maximum_simplices) {
            clique.pop_back();
            return PHX_COMPUTE_CAPACITY_EXCEEDED;
          }
          ++total_simplices;
          for (const int32_t member : clique) {
            level_verts[dim].push_back(member);
          }
          level_margins[dim].push_back(margin);

          if (dim < max_dim_cap && idx + 1 < candidates.size()) {
            const auto& adj_w = adj[static_cast<std::size_t>(w)];
            if (!adj_w.empty()) {
              next_cands.clear();
              std::size_t a = idx + 1;
              std::size_t b = 0;
              while (a < candidates.size() && b < adj_w.size()) {
                if (candidates[a] < adj_w[b]) {
                  ++a;
                } else if (adj_w[b] < candidates[a]) {
                  ++b;
                } else {
                  next_cands.push_back(candidates[a]);
                  ++a;
                  ++b;
                }
              }
              if (!next_cands.empty()) {
                const int32_t st = self(self, next_cands);
                if (st != PHX_COMPUTE_OK) {
                  clique.pop_back();
                  return st;
                }
              }
            }
          }
        }
        // If margin < -tol, monotonicity of SEB guarantees every superset also has margin < -tol.
        clique.pop_back();
      }
      return PHX_COMPUTE_OK;
    };

    if (max_dim_cap >= 1) {
      for (std::size_t u = 0; u < n; ++u) {
        if (adj[u].empty()) continue;
        clique.clear();
        clique.push_back(static_cast<int32_t>(u));
        const int32_t st = expand(expand, adj[u]);
        if (st != PHX_COMPUTE_OK) return st;
      }
    }

    auto result = pack_complex_levels(level_verts, level_margins, *out_summary);
    *out_result = result.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_complex_copy(const phx_tda_complex_result* result,
                                                     int64_t* level_counts,
                                                     int32_t* simplices_packed, double* margins) {
  return guarded([&]() -> int32_t {
    if (result == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!result->level_counts.empty()) {
      if (level_counts == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      std::copy(result->level_counts.begin(), result->level_counts.end(), level_counts);
    }
    if (!result->simplices_packed.empty()) {
      if (simplices_packed == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      std::copy(result->simplices_packed.begin(), result->simplices_packed.end(), simplices_packed);
    }
    if (!result->margins.empty()) {
      if (margins == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      std::copy(result->margins.begin(), result->margins.end(), margins);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_tda_complex_free(phx_tda_complex_result* result) { delete result; }

PHX_COMPUTE_API int32_t phx_compute_tda_bottleneck_distance(
    int64_t source_count, const int32_t* source_degrees, const double* source_births,
    const double* source_deaths, const uint8_t* source_finite, int64_t target_count,
    const int32_t* target_degrees, const double* target_births, const double* target_deaths,
    const uint8_t* target_finite, double* out_distance, int32_t* out_assignment,
    uint8_t* out_valid) {
  return guarded([&]() -> int32_t {
    if (out_distance == nullptr || out_valid == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    int32_t st = validate_diagram_inputs(source_count, source_degrees, source_births, source_deaths,
                                         source_finite);
    if (st != PHX_COMPUTE_OK) return st;
    st = validate_diagram_inputs(target_count, target_degrees, target_births, target_deaths,
                                 target_finite);
    if (st != PHX_COMPUTE_OK) return st;
    const int64_t total = source_count + target_count;
    if (total > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (total == 0) {
      *out_distance = 0.0;
      *out_valid = 1U;
      return PHX_COMPUTE_OK;
    }
    if (out_assignment == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    // Group indices by degree and finite/essential status.
    struct DegreeBucket {
      std::vector<int32_t> s_fin;
      std::vector<int32_t> t_fin;
      std::vector<int32_t> s_ess;
      std::vector<int32_t> t_ess;
    };
    FlatHashMap<int32_t, DegreeBucket> buckets;
    std::vector<int32_t> unique_degrees;
    auto get_bucket = [&](int32_t deg) -> DegreeBucket& {
      auto [it, inserted] = buckets.try_emplace(deg);
      if (inserted) unique_degrees.push_back(deg);
      return it->second;
    };
    for (int64_t i = 0; i < source_count; ++i) {
      auto& b = get_bucket(source_degrees[i]);
      if (source_finite[i] != 0) {
        b.s_fin.push_back(static_cast<int32_t>(i));
      } else {
        b.s_ess.push_back(static_cast<int32_t>(i));
      }
    }
    for (int64_t j = 0; j < target_count; ++j) {
      auto& b = get_bucket(target_degrees[j]);
      if (target_finite[j] != 0) {
        b.t_fin.push_back(static_cast<int32_t>(j));
      } else {
        b.t_ess.push_back(static_cast<int32_t>(j));
      }
    }
    std::sort(unique_degrees.begin(), unique_degrees.end());

    // Essential bars cannot match the diagonal: degree counts must match exactly.
    for (const int32_t deg : unique_degrees) {
      const auto& b = buckets.find(deg)->second;
      if (b.s_ess.size() != b.t_ess.size()) {
        *out_distance = std::numeric_limits<double>::quiet_NaN();
        std::fill(out_assignment, out_assignment + static_cast<std::size_t>(total), -1);
        *out_valid = 0U;
        return PHX_COMPUTE_OK;
      }
    }

    double overall_dist = 0.0;
    std::vector<std::pair<int32_t, int32_t>> matched_pairs;

    for (const int32_t deg : unique_degrees) {
      auto& b = buckets.find(deg)->second;

      // Essential bars: 1D L_inf bottleneck is exact by sorted order.
      if (!b.s_ess.empty()) {
        std::sort(b.s_ess.begin(), b.s_ess.end(), [&](int32_t a, int32_t c) {
          return source_births[a] != source_births[c] ? source_births[a] < source_births[c] : a < c;
        });
        std::sort(b.t_ess.begin(), b.t_ess.end(), [&](int32_t a, int32_t c) {
          return target_births[a] != target_births[c] ? target_births[a] < target_births[c] : a < c;
        });
        for (std::size_t r = 0; r < b.s_ess.size(); ++r) {
          const int32_t si = b.s_ess[r];
          const int32_t tj = b.t_ess[r];
          overall_dist = std::max(overall_dist, std::abs(source_births[si] - target_births[tj]));
          matched_pairs.emplace_back(si, tj);
        }
      }

      // Finite bars: binary search over unique candidate distances + Hopcroft-Karp.
      const auto ns = static_cast<int32_t>(b.s_fin.size());
      const auto nt = static_cast<int32_t>(b.t_fin.size());
      if (ns == 0 && nt == 0) continue;

      std::vector<double> ds(static_cast<std::size_t>(ns));
      std::vector<double> dt(static_cast<std::size_t>(nt));
      for (int32_t i = 0; i < ns; ++i) {
        const int32_t orig = b.s_fin[static_cast<std::size_t>(i)];
        ds[static_cast<std::size_t>(i)] = 0.5 * std::abs(source_deaths[orig] - source_births[orig]);
      }
      for (int32_t j = 0; j < nt; ++j) {
        const int32_t orig = b.t_fin[static_cast<std::size_t>(j)];
        dt[static_cast<std::size_t>(j)] = 0.5 * std::abs(target_deaths[orig] - target_births[orig]);
      }
      if (ns == 0) {
        for (const double v : dt)
          overall_dist = std::max(overall_dist, v);
        continue;
      }
      if (nt == 0) {
        for (const double v : ds)
          overall_dist = std::max(overall_dist, v);
        continue;
      }

      std::size_t pair_entries = 0;
      if (!checked_mul_size(static_cast<std::size_t>(ns), static_cast<std::size_t>(nt),
                            pair_entries)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      std::vector<double> pair_dist(pair_entries);
      std::vector<double> candidates;
      candidates.reserve(static_cast<std::size_t>(ns) + static_cast<std::size_t>(nt) +
                         pair_entries + 1);
      candidates.push_back(0.0);
      for (const double v : ds)
        candidates.push_back(v);
      for (const double v : dt)
        candidates.push_back(v);
      for (int32_t i = 0; i < ns; ++i) {
        const int32_t si = b.s_fin[static_cast<std::size_t>(i)];
        const double sb = source_births[si];
        const double sd = source_deaths[si];
        const double dsi = ds[static_cast<std::size_t>(i)];
        for (int32_t j = 0; j < nt; ++j) {
          const int32_t tj = b.t_fin[static_cast<std::size_t>(j)];
          const double d =
              std::max(std::abs(sb - target_births[tj]), std::abs(sd - target_deaths[tj]));
          pair_dist[static_cast<std::size_t>(i) * static_cast<std::size_t>(nt) +
                    static_cast<std::size_t>(j)] = d;
          if (d <= std::max(dsi, dt[static_cast<std::size_t>(j)])) {
            candidates.push_back(d);
          }
        }
      }
      std::sort(candidates.begin(), candidates.end());
      candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

      auto check_tau = [&](double tau, std::vector<int32_t>& out_m1_s_to_t,
                           std::vector<int32_t>& out_m2_t_to_s, bool capture) -> bool {
        std::vector<int32_t> s_req;
        std::vector<int32_t> t_req;
        for (int32_t i = 0; i < ns; ++i) {
          if (ds[static_cast<std::size_t>(i)] > tau) s_req.push_back(i);
        }
        for (int32_t j = 0; j < nt; ++j) {
          if (dt[static_cast<std::size_t>(j)] > tau) t_req.push_back(j);
        }

        // Check M1 covering S_req.
        const auto n_sreq = static_cast<int32_t>(s_req.size());
        std::vector<int32_t> pu1;
        std::vector<int32_t> pv1;
        if (n_sreq > 0) {
          std::vector<std::vector<int32_t>> adj1(static_cast<std::size_t>(n_sreq));
          for (int32_t r = 0; r < n_sreq; ++r) {
            const int32_t i = s_req[static_cast<std::size_t>(r)];
            const double* row =
                pair_dist.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(nt);
            for (int32_t j = 0; j < nt; ++j) {
              if (row[static_cast<std::size_t>(j)] <= tau) {
                adj1[static_cast<std::size_t>(r)].push_back(j);
              }
            }
            if (adj1[static_cast<std::size_t>(r)].empty()) return false;
          }
          if (hopcroft_karp(n_sreq, nt, adj1, pu1, pv1) < n_sreq) return false;
        }

        // Check M2 covering T_req.
        const auto n_treq = static_cast<int32_t>(t_req.size());
        std::vector<int32_t> pu2;
        std::vector<int32_t> pv2;
        if (n_treq > 0) {
          std::vector<std::vector<int32_t>> adj2(static_cast<std::size_t>(n_treq));
          for (int32_t r = 0; r < n_treq; ++r) {
            const int32_t j = t_req[static_cast<std::size_t>(r)];
            for (int32_t i = 0; i < ns; ++i) {
              if (pair_dist[static_cast<std::size_t>(i) * static_cast<std::size_t>(nt) +
                            static_cast<std::size_t>(j)] <= tau) {
                adj2[static_cast<std::size_t>(r)].push_back(i);
              }
            }
            if (adj2[static_cast<std::size_t>(r)].empty()) return false;
          }
          if (hopcroft_karp(n_treq, ns, adj2, pu2, pv2) < n_treq) return false;
        }

        if (capture) {
          out_m1_s_to_t.assign(static_cast<std::size_t>(ns), -1);
          for (int32_t r = 0; r < n_sreq; ++r) {
            out_m1_s_to_t[static_cast<std::size_t>(s_req[static_cast<std::size_t>(r)])] =
                pu1[static_cast<std::size_t>(r)];
          }
          out_m2_t_to_s.assign(static_cast<std::size_t>(nt), -1);
          for (int32_t r = 0; r < n_treq; ++r) {
            out_m2_t_to_s[static_cast<std::size_t>(t_req[static_cast<std::size_t>(r)])] =
                pu2[static_cast<std::size_t>(r)];
          }
        }
        return true;
      };

      std::vector<int32_t> dummy1;
      std::vector<int32_t> dummy2;
      std::size_t lo = 0;
      std::size_t hi = candidates.size() - 1;
      while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2;
        if (check_tau(candidates[mid], dummy1, dummy2, false)) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      const double tau_star = candidates[lo];
      std::vector<int32_t> m1_s_to_t;
      std::vector<int32_t> m2_t_to_s;
      check_tau(tau_star, m1_s_to_t, m2_t_to_s, true);

      std::vector<int32_t> merged_s_to_t;
      mendelsohn_dulmage_merge(ns, nt, m1_s_to_t, m2_t_to_s, merged_s_to_t);
      for (int32_t i = 0; i < ns; ++i) {
        const int32_t j = merged_s_to_t[static_cast<std::size_t>(i)];
        if (j >= 0) {
          matched_pairs.emplace_back(b.s_fin[static_cast<std::size_t>(i)],
                                     b.t_fin[static_cast<std::size_t>(j)]);
        }
      }
      overall_dist = std::max(overall_dist, tau_star);
    }

    build_augmented_assignment(source_count, target_count, matched_pairs, out_assignment);
    *out_distance = overall_dist;
    *out_valid = 1U;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_tda_wasserstein_distance(
    int64_t source_count, const int32_t* source_degrees, const double* source_births,
    const double* source_deaths, const uint8_t* source_finite, int64_t target_count,
    const int32_t* target_degrees, const double* target_births, const double* target_deaths,
    const uint8_t* target_finite, double order, double ground_order, double* out_distance,
    int32_t* out_assignment, uint8_t* out_valid) {
  return guarded([&]() -> int32_t {
    if (out_distance == nullptr || out_valid == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(order) || order <= 0.0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (std::isnan(ground_order) || (ground_order <= 0.0 && !std::isinf(ground_order)) ||
        (std::isinf(ground_order) && ground_order < 0.0)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    int32_t st = validate_diagram_inputs(source_count, source_degrees, source_births, source_deaths,
                                         source_finite);
    if (st != PHX_COMPUTE_OK) return st;
    st = validate_diagram_inputs(target_count, target_degrees, target_births, target_deaths,
                                 target_finite);
    if (st != PHX_COMPUTE_OK) return st;

    const int64_t total = source_count + target_count;
    if (total > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (total == 0) {
      *out_distance = 0.0;
      *out_valid = 1U;
      return PHX_COMPUTE_OK;
    }
    if (out_assignment == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    struct DegreeBucket {
      std::vector<int32_t> s_fin;
      std::vector<int32_t> t_fin;
      std::vector<int32_t> s_ess;
      std::vector<int32_t> t_ess;
    };
    FlatHashMap<int32_t, DegreeBucket> buckets;
    std::vector<int32_t> unique_degrees;
    auto get_bucket = [&](int32_t deg) -> DegreeBucket& {
      auto [it, inserted] = buckets.try_emplace(deg);
      if (inserted) unique_degrees.push_back(deg);
      return it->second;
    };
    for (int64_t i = 0; i < source_count; ++i) {
      auto& b = get_bucket(source_degrees[i]);
      if (source_finite[i] != 0) {
        b.s_fin.push_back(static_cast<int32_t>(i));
      } else {
        b.s_ess.push_back(static_cast<int32_t>(i));
      }
    }
    for (int64_t j = 0; j < target_count; ++j) {
      auto& b = get_bucket(target_degrees[j]);
      if (target_finite[j] != 0) {
        b.t_fin.push_back(static_cast<int32_t>(j));
      } else {
        b.t_ess.push_back(static_cast<int32_t>(j));
      }
    }
    std::sort(unique_degrees.begin(), unique_degrees.end());

    for (const int32_t deg : unique_degrees) {
      const auto& b = buckets.find(deg)->second;
      if (b.s_ess.size() != b.t_ess.size()) {
        *out_distance = std::numeric_limits<double>::quiet_NaN();
        std::fill(out_assignment, out_assignment + static_cast<std::size_t>(total), -1);
        *out_valid = 0U;
        return PHX_COMPUTE_OK;
      }
    }

    double total_cost = 0.0;
    std::vector<std::pair<int32_t, int32_t>> matched_pairs;

    for (const int32_t deg : unique_degrees) {
      const auto& b = buckets.find(deg)->second;

      // Essential block: k x k all-valid dense LAPJV.
      if (!b.s_ess.empty()) {
        const auto k = static_cast<int32_t>(b.s_ess.size());
        const auto uk = static_cast<std::size_t>(k);
        std::size_t mat_size = 0;
        if (!checked_mul_size(uk, uk, mat_size)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
        std::vector<double> cost(mat_size);
        for (std::size_t i = 0; i < uk; ++i) {
          const double sb = source_births[b.s_ess[i]];
          for (std::size_t j = 0; j < uk; ++j) {
            cost[i * uk + j] = std::pow(std::abs(sb - target_births[b.t_ess[j]]), order);
          }
        }
        std::vector<int32_t> col4row;
        if (!lapjv_solve(k, cost, col4row)) {
          *out_distance = std::numeric_limits<double>::quiet_NaN();
          std::fill(out_assignment, out_assignment + static_cast<std::size_t>(total), -1);
          *out_valid = 0U;
          return PHX_COMPUTE_OK;
        }
        for (std::size_t i = 0; i < uk; ++i) {
          const auto j = static_cast<std::size_t>(col4row[i]);
          total_cost += cost[i * uk + j];
          matched_pairs.emplace_back(b.s_ess[i], b.t_ess[j]);
        }
      }

      // Finite block: (ns + nt) x (ns + nt) all-valid non-negative LAPJV.
      const auto ns = static_cast<int32_t>(b.s_fin.size());
      const auto nt = static_cast<int32_t>(b.t_fin.size());
      if (ns == 0 && nt == 0) continue;

      std::vector<double> ds(static_cast<std::size_t>(ns));
      std::vector<double> dt(static_cast<std::size_t>(nt));
      for (int32_t i = 0; i < ns; ++i) {
        const int32_t orig = b.s_fin[static_cast<std::size_t>(i)];
        ds[static_cast<std::size_t>(i)] = std::pow(
            ground_diag_distance(source_births[orig], source_deaths[orig], ground_order), order);
      }
      for (int32_t j = 0; j < nt; ++j) {
        const int32_t orig = b.t_fin[static_cast<std::size_t>(j)];
        dt[static_cast<std::size_t>(j)] = std::pow(
            ground_diag_distance(target_births[orig], target_deaths[orig], ground_order), order);
      }
      if (ns == 0) {
        for (const double v : dt)
          total_cost += v;
        continue;
      }
      if (nt == 0) {
        for (const double v : ds)
          total_cost += v;
        continue;
      }

      const int32_t dim = ns + nt;
      const auto udim = static_cast<std::size_t>(dim);
      const auto uns = static_cast<std::size_t>(ns);
      const auto unt = static_cast<std::size_t>(nt);
      std::size_t mat_size = 0;
      if (!checked_mul_size(udim, udim, mat_size)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      std::vector<double> cost(mat_size, 0.0);

      for (std::size_t i = 0; i < uns; ++i) {
        const int32_t si = b.s_fin[i];
        const double sb = source_births[si];
        const double sd = source_deaths[si];
        for (std::size_t j = 0; j < unt; ++j) {
          const int32_t tj = b.t_fin[j];
          const double d =
              ground_point_distance(sb, sd, target_births[tj], target_deaths[tj], ground_order);
          cost[i * udim + j] = std::pow(d, order);
        }
        const double dsi = ds[i];
        for (std::size_t k = 0; k < uns; ++k) {
          cost[i * udim + unt + k] = dsi;
        }
      }
      for (std::size_t l = 0; l < unt; ++l) {
        for (std::size_t j = 0; j < unt; ++j) {
          cost[(uns + l) * udim + j] = dt[j];
        }
      }

      std::vector<int32_t> col4row;
      if (!lapjv_solve(dim, cost, col4row)) {
        *out_distance = std::numeric_limits<double>::quiet_NaN();
        std::fill(out_assignment, out_assignment + static_cast<std::size_t>(total), -1);
        *out_valid = 0U;
        return PHX_COMPUTE_OK;
      }

      std::vector<uint8_t> t_matched(unt, 0);
      for (std::size_t i = 0; i < uns; ++i) {
        const auto c = static_cast<std::size_t>(col4row[i]);
        if (c < unt) {
          total_cost += cost[i * udim + c];
          t_matched[c] = 1;
          matched_pairs.emplace_back(b.s_fin[i], b.t_fin[c]);
        } else {
          total_cost += ds[i];
        }
      }
      for (std::size_t j = 0; j < unt; ++j) {
        if (t_matched[j] == 0) {
          total_cost += dt[j];
        }
      }
    }

    build_augmented_assignment(source_count, target_count, matched_pairs, out_assignment);
    *out_distance = std::pow(total_cost, 1.0 / order);
    *out_valid = 1U;
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
