//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.3: Crystallography & CSP host kernels (crystalcore):
// Krivy-Gruber Niggli reduction, HNF sublattices, integer basis enumeration,
// LAPJV/shortest-augmenting-path periodic threshold assignment, 1-WL color
// refinement, bitset stereo VF2 isomorphism, Kekule matching, ring BFS,
// and checked int64/int128 Hall & Wyckoff group algebra.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_domain_cpu.h"

namespace {

using phx::compute::addressable;
using phx::compute::FlatHashMap;
using phx::compute::FlatHashSet;
using phx::compute::guarded;

// ============================================================================
// Small 3x3 helpers (checked int64/int128 & binary64)
// ============================================================================

inline bool fits_i64(__int128 v) noexcept {
  return v >= static_cast<__int128>(std::numeric_limits<int64_t>::min()) &&
         v <= static_cast<__int128>(std::numeric_limits<int64_t>::max());
}

inline bool det3_i64(const int64_t m[9], int64_t& out) noexcept {
  const __int128 a = m[0], b = m[1], c = m[2];
  const __int128 d = m[3], e = m[4], f = m[5];
  const __int128 g = m[6], h = m[7], i = m[8];
  const __int128 det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!fits_i64(det)) return false;
  out = static_cast<int64_t>(det);
  return true;
}

inline double det3_f64(const double m[9]) noexcept {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
         m[2] * (m[3] * m[7] - m[4] * m[6]);
}

inline bool is_pd_3x3(const double g[9]) noexcept {
  // Scale-invariant symmetric 3x3 Cholesky criterion matching positive-definite verification.
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(g[i])) return false;
  }
  const double g00 = g[0];
  const double g10 = 0.5 * (g[3] + g[1]);
  const double g11 = g[4];
  const double g20 = 0.5 * (g[6] + g[2]);
  const double g21 = 0.5 * (g[7] + g[5]);
  const double g22 = g[8];
  const double scale = std::max({std::abs(g00), std::abs(g11), std::abs(g22)});
  if (!(scale > 0.0) || !std::isfinite(scale)) return false;
  const double tol = 1.0e-14 * scale;
  if (!(g00 > tol)) return false;
  const double l00 = std::sqrt(g00);
  const double l10 = g10 / l00;
  const double s11 = g11 - l10 * l10;
  if (!(s11 > tol)) return false;
  const double l11 = std::sqrt(s11);
  const double l20 = g20 / l00;
  const double l21 = (g21 - l20 * l10) / l11;
  const double s22 = g22 - l20 * l20 - l21 * l21;
  return s22 > tol;
}

inline void matmul_pt_g_p(const int64_t p[9], const double g[9], double out[9]) noexcept {
  // Compute out = P^T * G * P where P and G are 3x3 row-major.
  double gp[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      gp[r * 3 + c] = g[r * 3 + 0] * static_cast<double>(p[0 * 3 + c]) +
                      g[r * 3 + 1] * static_cast<double>(p[1 * 3 + c]) +
                      g[r * 3 + 2] * static_cast<double>(p[2 * 3 + c]);
    }
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r * 3 + c] = static_cast<double>(p[0 * 3 + r]) * gp[0 * 3 + c] +
                       static_cast<double>(p[1 * 3 + r]) * gp[1 * 3 + c] +
                       static_cast<double>(p[2 * 3 + r]) * gp[2 * 3 + c];
    }
  }
}

inline bool matmul_p_st(const int64_t p[9], const int64_t s_cols[3][3], int64_t out[9]) noexcept {
  // Multiply P * (step_columns^T), where s_cols[col][row] is the column vector of the basis change.
  // Note: in _lattice.py, np.asarray(step).T has entry [row, col] = step[col][row].
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      __int128 acc = 0;
      for (int k = 0; k < 3; ++k) {
        acc += static_cast<__int128>(p[r * 3 + k]) * static_cast<__int128>(s_cols[c][k]);
      }
      if (!fits_i64(acc)) return false;
      out[r * 3 + c] = static_cast<int64_t>(acc);
    }
  }
  return true;
}

bool niggli_step(const double m[9], double eps, int64_t cols[3][3]) noexcept {
  const double a = m[0];
  const double b = m[4];
  const double c = m[8];
  const double xi = 2.0 * m[5];
  const double eta = 2.0 * m[2];
  const double zeta = 2.0 * m[1];

  auto set_cols = [&](int64_t c00, int64_t c01, int64_t c02, int64_t c10, int64_t c11, int64_t c12,
                      int64_t c20, int64_t c21, int64_t c22) {
    cols[0][0] = c00;
    cols[0][1] = c01;
    cols[0][2] = c02;
    cols[1][0] = c10;
    cols[1][1] = c11;
    cols[1][2] = c12;
    cols[2][0] = c20;
    cols[2][1] = c21;
    cols[2][2] = c22;
  };

  if (a > b + eps || (std::abs(a - b) <= eps && std::abs(xi) > std::abs(eta) + eps)) {
    set_cols(0, 1, 0, 1, 0, 0, 0, 0, -1);
    return true;
  }
  if (b > c + eps || (std::abs(b - c) <= eps && std::abs(eta) > std::abs(zeta) + eps)) {
    set_cols(-1, 0, 0, 0, 0, 1, 0, 1, 0);
    return true;
  }
  const bool positive = (xi > eps) && (eta > eps) && (zeta > eps);
  const bool nonpositive = (xi <= eps) && (eta <= eps) && (zeta <= eps);
  if (!positive && !nonpositive) {
    const double vals[3] = {xi, eta, zeta};
    int neg_cnt = 0;
    bool all_nonzero = true;
    for (double v : vals) {
      if (v < -eps) ++neg_cnt;
      if (!(std::abs(v) > eps)) all_nonzero = false;
    }
    const bool all_pos = (neg_cnt % 2 == 0) && all_nonzero;
    int64_t flips[3] = {1, 1, 1};
    if (all_pos) {
      flips[0] = (xi < -eps) ? -1 : 1;
      flips[1] = (eta < -eps) ? -1 : 1;
      flips[2] = (zeta < -eps) ? -1 : 1;
    } else {
      int zero_idx = -1;
      for (int idx = 0; idx < 3; ++idx) {
        if (vals[idx] > eps) {
          flips[idx] = -1;
        } else if (zero_idx < 0 && vals[idx] >= -eps) {
          zero_idx = idx;
        }
      }
      if (flips[0] * flips[1] * flips[2] < 0 && zero_idx >= 0) {
        flips[zero_idx] = -1;
      }
    }
    set_cols(flips[0], 0, 0, 0, flips[1], 0, 0, 0, flips[2]);
    return true;
  }
  {
    const int64_t s = (xi > 0.0) ? 1 : -1;
    if (std::abs(xi) > b + eps || (std::abs(xi - b) <= eps && 2.0 * eta < zeta - eps) ||
        (std::abs(xi + b) <= eps && zeta < -eps)) {
      set_cols(1, 0, 0, 0, 1, 0, 0, -s, 1);
      return true;
    }
  }
  {
    const int64_t s = (eta > 0.0) ? 1 : -1;
    if (std::abs(eta) > a + eps || (std::abs(eta - a) <= eps && 2.0 * xi < zeta - eps) ||
        (std::abs(eta + a) <= eps && zeta < -eps)) {
      set_cols(1, 0, 0, 0, 1, 0, -s, 0, 1);
      return true;
    }
  }
  {
    const int64_t s = (zeta > 0.0) ? 1 : -1;
    if (std::abs(zeta) > a + eps || (std::abs(zeta - a) <= eps && 2.0 * xi < eta - eps) ||
        (std::abs(zeta + a) <= eps && eta < -eps)) {
      set_cols(1, 0, 0, -s, 1, 0, 0, 0, 1);
      return true;
    }
  }
  const double total = xi + eta + zeta + a + b;
  if (total < -eps || (std::abs(total) <= eps && 2.0 * (a + eta) + zeta > eps)) {
    set_cols(1, 0, 0, 0, 1, 0, 1, 1, 1);
    return true;
  }
  return false;
}

bool niggli_conditions(const double m[9], double eps) noexcept {
  const double a = m[0];
  const double b = m[4];
  const double c = m[8];
  const double xi = 2.0 * m[5];
  const double eta = 2.0 * m[2];
  const double zeta = 2.0 * m[1];
  const bool ordered = (a <= b + eps) && (b <= c + eps);
  const bool bounded =
      (std::abs(xi) <= b + eps) && (std::abs(eta) <= a + eps) && (std::abs(zeta) <= a + eps);
  const bool positive = (xi > eps) && (eta > eps) && (zeta > eps);
  const bool nonpositive = (xi <= eps) && (eta <= eps) && (zeta <= eps);
  const bool special =
      (!(std::abs(a - b) <= eps) || std::abs(xi) <= std::abs(eta) + eps) &&
      (!(std::abs(b - c) <= eps) || std::abs(eta) <= std::abs(zeta) + eps) &&
      (!(std::abs(xi - b) <= eps) || zeta <= 2.0 * eta + eps) &&
      (!(std::abs(eta - a) <= eps) || zeta <= 2.0 * xi + eps) &&
      (!(std::abs(zeta - a) <= eps) || eta <= 2.0 * xi + eps) &&
      (!(std::abs(xi + b) <= eps) || std::abs(zeta) <= eps) &&
      (!(std::abs(eta + a) <= eps) || std::abs(zeta) <= eps) &&
      (!(std::abs(zeta + a) <= eps) || std::abs(eta) <= eps) &&
      (!(std::abs(xi + eta + zeta + a + b) <= eps) || 2.0 * (a + eta) + zeta <= eps);
  return ordered && bounded && (positive || nonpositive) && special;
}

// ============================================================================
// Exact shortest-augmenting-path linear assignment on valid edges
// ============================================================================

bool solve_valid_lap(std::size_t n, const double* cost, const uint8_t* valid,
                     std::vector<int64_t>& row_to_col) {
  row_to_col.assign(n, -1);
  if (n == 0) return true;

  // 1-indexed Kuhn-Munkres / Jonker-Volgenant shortest augmenting path over valid edges only.
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0);
  std::vector<double> v(n + 1, 0.0);
  std::vector<std::size_t> p(n + 1, 0);
  std::vector<std::size_t> way(n + 1, 0);
  std::vector<double> minv(n + 1, inf);
  std::vector<uint8_t> used(n + 1, 0);

  for (std::size_t i = 1; i <= n; ++i) {
    p[0] = i;
    std::size_t j0 = 0;
    std::fill(minv.begin(), minv.end(), inf);
    std::fill(used.begin(), used.end(), uint8_t{0});
    do {
      used[j0] = 1;
      const std::size_t i0 = p[j0];
      double delta = inf;
      std::size_t j1 = 0;
      const double* row_c = cost + (i0 - 1) * n;
      const uint8_t* row_v = valid + (i0 - 1) * n;
      for (std::size_t j = 1; j <= n; ++j) {
        if (used[j]) continue;
        if (row_v[j - 1] != 0) {
          const double cur = row_c[j - 1] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      if (!std::isfinite(delta) || j1 == 0) {
        return false;  // No valid augmenting path exists.
      }
      for (std::size_t j = 0; j <= n; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else if (std::isfinite(minv[j])) {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      const std::size_t j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  for (std::size_t j = 1; j <= n; ++j) {
    if (p[j] == 0) return false;
    const std::size_t r = p[j] - 1;
    if (valid[r * n + (j - 1)] == 0) return false;
    row_to_col[r] = static_cast<int64_t>(j - 1);
  }
  return true;
}

// ============================================================================
// 1-WL joint color refinement
// ============================================================================

struct ColorSig {
  int32_t self_color;
  std::vector<std::pair<int32_t, int32_t>> nb;

  bool operator<(const ColorSig& o) const noexcept {
    if (self_color != o.self_color) return self_color < o.self_color;
    return nb < o.nb;
  }
  bool operator==(const ColorSig& o) const noexcept {
    return self_color == o.self_color && nb == o.nb;
  }
};

void refine_colors_core(std::size_t total_nodes, std::size_t label_width,
                        const int64_t* node_labels, const int64_t* adj_offsets,
                        const int32_t* adj_neighbors, const int32_t* adj_edge_labels,
                        std::vector<int32_t>& colors) {
  colors.assign(total_nodes, 0);
  if (total_nodes == 0) return;

  // Initial ranks from sorted unique node label tuples.
  std::vector<std::size_t> order(total_nodes);
  std::iota(order.begin(), order.end(), 0);
  auto label_less = [&](std::size_t a, std::size_t b) noexcept {
    const int64_t* la = node_labels + a * label_width;
    const int64_t* lb = node_labels + b * label_width;
    for (std::size_t k = 0; k < label_width; ++k) {
      if (la[k] != lb[k]) return la[k] < lb[k];
    }
    return false;
  };
  auto label_eq = [&](std::size_t a, std::size_t b) noexcept {
    const int64_t* la = node_labels + a * label_width;
    const int64_t* lb = node_labels + b * label_width;
    for (std::size_t k = 0; k < label_width; ++k) {
      if (la[k] != lb[k]) return false;
    }
    return true;
  };
  std::sort(order.begin(), order.end(), label_less);
  int32_t distinct_count = 0;
  for (std::size_t pos = 0; pos < total_nodes; ++pos) {
    if (pos > 0 && !label_eq(order[pos - 1], order[pos])) {
      ++distinct_count;
    }
    colors[order[pos]] = distinct_count;
  }
  ++distinct_count;

  std::vector<ColorSig> sigs(total_nodes);
  std::vector<int32_t> next_colors(total_nodes);
  while (true) {
    for (std::size_t u = 0; u < total_nodes; ++u) {
      auto& sig = sigs[u];
      sig.self_color = colors[u];
      const int64_t begin = adj_offsets[u];
      const int64_t end = adj_offsets[u + 1];
      sig.nb.clear();
      sig.nb.reserve(static_cast<std::size_t>(end - begin));
      for (int64_t e = begin; e < end; ++e) {
        sig.nb.emplace_back(adj_edge_labels[e], colors[static_cast<std::size_t>(adj_neighbors[e])]);
      }
      std::sort(sig.nb.begin(), sig.nb.end());
    }
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return sigs[a] < sigs[b]; });
    int32_t next_count = 0;
    for (std::size_t pos = 0; pos < total_nodes; ++pos) {
      if (pos > 0 && !(sigs[order[pos - 1]] == sigs[order[pos]])) {
        ++next_count;
      }
      next_colors[order[pos]] = next_count;
    }
    ++next_count;
    colors.swap(next_colors);
    if (next_count == distinct_count) {
      return;
    }
    distinct_count = next_count;
  }
}

// ============================================================================
// Stereo VF2 isomorphism / automorphism search
// ============================================================================

struct AdjGraph {
  int32_t n = 0;
  std::vector<std::vector<std::pair<int32_t, int32_t>>> adj;  // sorted by neighbor id
  std::vector<int32_t> tet_sign;  // 0 if not tetrahedral center, else +/-1
  std::vector<std::vector<int32_t>> tet_neighbors;
  FlatHashMap<uint64_t, std::array<int32_t, 3>> double_bonds;  // (b<<32|c) -> {a, d, sign}

  int32_t edge_label(int32_t u, int32_t v) const noexcept {
    const auto& row = adj[static_cast<std::size_t>(u)];
    auto it = std::lower_bound(row.begin(), row.end(), v,
                               [](const auto& p, int32_t key) { return p.first < key; });
    if (it != row.end() && it->first == v) return it->second;
    return -1;
  }
};

int32_t validate_graph_view(const phx_crystal_graph_view* view) noexcept {
  if (view == nullptr || view->n_nodes < 0 || view->label_width <= 0 || view->n_tetrahedral < 0 ||
      view->n_double_bonds < 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  const int32_t n = view->n_nodes;
  if (n > 0) {
    if (view->node_labels == nullptr || view->adj_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (view->adj_offsets[0] < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (int32_t u = 0; u < n; ++u) {
      if (view->adj_offsets[u + 1] < view->adj_offsets[u]) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    const int32_t total_e = view->adj_offsets[n];
    if (total_e > view->adj_offsets[0] &&
        (view->adj_neighbors == nullptr || view->adj_edge_labels == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t k = view->adj_offsets[0]; k < total_e; ++k) {
      if (view->adj_neighbors[k] < 0 || view->adj_neighbors[k] >= n) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
  }
  if (view->n_tetrahedral > 0) {
    if (view->tet_centers == nullptr || view->tet_signs == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t k = 0; k < view->n_tetrahedral; ++k) {
      if (view->tet_centers[k] < 0 || view->tet_centers[k] >= n) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
  }
  if (view->n_double_bonds > 0) {
    if (view->db_a == nullptr || view->db_b == nullptr || view->db_c == nullptr ||
        view->db_d == nullptr || view->db_signs == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t k = 0; k < view->n_double_bonds; ++k) {
      if (view->db_a[k] < 0 || view->db_a[k] >= n || view->db_b[k] < 0 || view->db_b[k] >= n ||
          view->db_c[k] < 0 || view->db_c[k] >= n || view->db_d[k] < 0 || view->db_d[k] >= n) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
  }
  return PHX_COMPUTE_OK;
}

AdjGraph build_adj_graph(const phx_crystal_graph_view* view) {
  AdjGraph g;
  g.n = view->n_nodes;
  const std::size_t nu = static_cast<std::size_t>(g.n);
  g.adj.resize(nu);
  for (int32_t u = 0; u < g.n; ++u) {
    const int32_t b = view->adj_offsets[u];
    const int32_t e = view->adj_offsets[u + 1];
    auto& row = g.adj[static_cast<std::size_t>(u)];
    row.reserve(static_cast<std::size_t>(e - b));
    for (int32_t k = b; k < e; ++k) {
      row.emplace_back(view->adj_neighbors[k], view->adj_edge_labels[k]);
    }
    std::sort(row.begin(), row.end());
  }
  g.tet_sign.assign(nu, 0);
  g.tet_neighbors.resize(nu);
  for (int32_t k = 0; k < view->n_tetrahedral; ++k) {
    const int32_t center = view->tet_centers[k];
    g.tet_sign[static_cast<std::size_t>(center)] = view->tet_signs[k];
    auto& nbs = g.tet_neighbors[static_cast<std::size_t>(center)];
    nbs.clear();
    for (const auto& [nb, _] : g.adj[static_cast<std::size_t>(center)]) {
      nbs.push_back(nb);
    }
  }
  for (int32_t k = 0; k < view->n_double_bonds; ++k) {
    int32_t a = view->db_a[k];
    int32_t b = view->db_b[k];
    int32_t c = view->db_c[k];
    int32_t d = view->db_d[k];
    if (b > c) {
      std::swap(b, c);
      std::swap(a, d);
    }
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(b)) << 32u) |
                         static_cast<uint64_t>(static_cast<uint32_t>(c));
    g.double_bonds.emplace(key, std::array<int32_t, 3>{a, d, view->db_signs[k]});
  }
  return g;
}

int32_t permutation_sign_small(const std::vector<int32_t>& vals) noexcept {
  int inv = 0;
  for (std::size_t i = 0; i < vals.size(); ++i) {
    for (std::size_t j = i + 1; j < vals.size(); ++j) {
      if (vals[i] > vals[j]) ++inv;
    }
  }
  return (inv % 2) ? -1 : 1;
}

// ============================================================================
// Checked affine space-group arithmetic (mod D)
// ============================================================================

inline int64_t mod_pos_i128(__int128 x, int64_t d) noexcept {
  const __int128 dd = static_cast<__int128>(d);
  __int128 r = x % dd;
  if (r < 0) r += dd;
  return static_cast<int64_t>(r);
}

using AffineKey = std::array<int64_t, 12>;

bool compose_affine_checked(const AffineKey& left, const AffineKey& right, int64_t denom,
                            AffineKey& out) noexcept {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      __int128 acc = 0;
      for (int k = 0; k < 3; ++k) {
        acc += static_cast<__int128>(left[r * 3 + k]) * static_cast<__int128>(right[k * 3 + c]);
      }
      if (!fits_i64(acc)) return false;
      out[r * 3 + c] = static_cast<int64_t>(acc);
    }
  }
  for (int r = 0; r < 3; ++r) {
    __int128 acc = static_cast<__int128>(left[9 + r]);
    for (int k = 0; k < 3; ++k) {
      acc += static_cast<__int128>(left[r * 3 + k]) * static_cast<__int128>(right[9 + k]);
    }
    out[9 + r] = mod_pos_i128(acc, denom);
  }
  return true;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_crystal_niggli_reduce(
    const double* cell_vectors, double relative_tolerance, int32_t maximum_iterations,
    int64_t* out_transform, double* out_vectors, double* out_metric, int32_t* out_iterations,
    double* out_eps, int64_t* out_det, uint8_t* out_conditions_satisfied, uint8_t* out_reduced) {
  return guarded([&]() -> int32_t {
    if (cell_vectors == nullptr || out_transform == nullptr || out_vectors == nullptr ||
        out_metric == nullptr || out_iterations == nullptr || out_eps == nullptr ||
        out_det == nullptr || out_conditions_satisfied == nullptr || out_reduced == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(relative_tolerance) || relative_tolerance <= 0.0 || maximum_iterations < 1) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(cell_vectors[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    double metric[9];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        metric[r * 3 + c] = cell_vectors[r * 3 + 0] * cell_vectors[c * 3 + 0] +
                            cell_vectors[r * 3 + 1] * cell_vectors[c * 3 + 1] +
                            cell_vectors[r * 3 + 2] * cell_vectors[c * 3 + 2];
      }
    }
    if (!is_pd_3x3(metric)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    const double vol_sq = det3_f64(metric);
    if (!(vol_sq > 0.0) || !std::isfinite(vol_sq)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    const double eps = relative_tolerance * std::pow(vol_sq, 1.0 / 3.0);

    int64_t p[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int32_t iterations = 0;
    uint8_t reduced = 0;
    double current[9];
    int64_t step_cols[3][3];
    int64_t next_p[9];
    while (iterations < maximum_iterations) {
      matmul_pt_g_p(p, metric, current);
      if (!niggli_step(current, eps, step_cols)) {
        reduced = 1;
        break;
      }
      if (!matmul_p_st(p, step_cols, next_p)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      std::copy(next_p, next_p + 9, p);
      ++iterations;
    }

    matmul_pt_g_p(p, metric, out_metric);
    std::copy(p, p + 9, out_transform);
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        out_vectors[r * 3 + c] = static_cast<double>(p[0 * 3 + r]) * cell_vectors[0 * 3 + c] +
                                 static_cast<double>(p[1 * 3 + r]) * cell_vectors[1 * 3 + c] +
                                 static_cast<double>(p[2 * 3 + r]) * cell_vectors[2 * 3 + c];
      }
    }
    int64_t det = 0;
    if (!det3_i64(p, det)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    *out_iterations = iterations;
    *out_eps = eps;
    *out_det = det;
    *out_conditions_satisfied = niggli_conditions(out_metric, eps) ? uint8_t{1} : uint8_t{0};
    *out_reduced = reduced;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_enumerate_sublattices(int64_t index,
                                                                  int64_t maximum_count,
                                                                  int64_t* out_transforms,
                                                                  int64_t* out_count) {
  return guarded([&]() -> int32_t {
    if (index < 1 || maximum_count < 0 || out_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    __int128 total = 0;
    for (int64_t a = 1; a <= index; ++a) {
      if (index % a != 0) continue;
      const int64_t rem = index / a;
      for (int64_t c = 1; c <= rem; ++c) {
        if (rem % c != 0) continue;
        const int64_t f = rem / c;
        total += static_cast<__int128>(c) * static_cast<__int128>(f) * static_cast<__int128>(f);
        if (!fits_i64(total)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    const int64_t count = static_cast<int64_t>(total);
    *out_count = count;
    if (count > maximum_count) {
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (count > 0 && out_transforms == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(count, 9, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    int64_t pos = 0;
    for (int64_t a = 1; a <= index; ++a) {
      if (index % a != 0) continue;
      const int64_t rem = index / a;
      for (int64_t c = 1; c <= rem; ++c) {
        if (rem % c != 0) continue;
        const int64_t f = rem / c;
        for (int64_t b = 0; b < c; ++b) {
          for (int64_t d = 0; d < f; ++d) {
            for (int64_t e = 0; e < f; ++e) {
              int64_t* dst = out_transforms + pos * 9;
              dst[0] = a;
              dst[1] = 0;
              dst[2] = 0;
              dst[3] = b;
              dst[4] = c;
              dst[5] = 0;
              dst[6] = d;
              dst[7] = e;
              dst[8] = f;
              ++pos;
            }
          }
        }
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_enumerate_bases(
    const double* left_vectors, const double* right_vectors, double lattice_tolerance,
    int64_t max_lattice_vectors, int64_t max_basis_checks, int64_t max_bases, int64_t* out_matrices,
    double* out_residuals, int64_t* out_found_count, int64_t* out_lattice_vectors,
    int64_t* out_basis_checks, uint32_t* out_exhausted_mask) {
  return guarded([&]() -> int32_t {
    if (left_vectors == nullptr || right_vectors == nullptr || out_found_count == nullptr ||
        out_lattice_vectors == nullptr || out_basis_checks == nullptr ||
        out_exhausted_mask == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (max_bases > 0 && (out_matrices == nullptr || out_residuals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(lattice_tolerance) || lattice_tolerance <= 0.0 || max_lattice_vectors < 1 ||
        max_basis_checks < 1 || max_bases < 1) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(max_bases, 9, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(left_vectors[i]) || !std::isfinite(right_vectors[i])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }
    *out_found_count = 0;
    *out_lattice_vectors = 0;
    *out_basis_checks = 0;
    *out_exhausted_mask = 0;

    // Target metric G_R = R * R^T.
    double target[9];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        target[r * 3 + c] = right_vectors[r * 3 + 0] * right_vectors[c * 3 + 0] +
                            right_vectors[r * 3 + 1] * right_vectors[c * 3 + 1] +
                            right_vectors[r * 3 + 2] * right_vectors[c * 3 + 2];
      }
    }
    if (!is_pd_3x3(target)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    const double lengths[3] = {std::sqrt(target[0]), std::sqrt(target[4]), std::sqrt(target[8])};
    if (!(lengths[0] > 0.0) || !(lengths[1] > 0.0) || !(lengths[2] > 0.0) ||
        !std::isfinite(lengths[0]) || !std::isfinite(lengths[1]) || !std::isfinite(lengths[2])) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    const double max_len = std::max({lengths[0], lengths[1], lengths[2]});

    // Interplanar spacings of left_vectors.
    auto cross = [](const double a[3], const double b[3], double out[3]) {
      out[0] = a[1] * b[2] - a[2] * b[1];
      out[1] = a[2] * b[0] - a[0] * b[2];
      out[2] = a[0] * b[1] - a[1] * b[0];
    };
    double c0[3], c1[3], c2[3];
    cross(left_vectors + 3, left_vectors + 6, c0);
    cross(left_vectors + 6, left_vectors + 0, c1);
    cross(left_vectors + 0, left_vectors + 3, c2);
    const double vol =
        std::abs(left_vectors[0] * c0[0] + left_vectors[1] * c0[1] + left_vectors[2] * c0[2]);
    const double n0 = std::sqrt(c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]);
    const double n1 = std::sqrt(c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]);
    const double n2 = std::sqrt(c2[0] * c2[0] + c2[1] * c2[1] + c2[2] * c2[2]);
    if (!(vol > 0.0) || !(n0 > 0.0) || !(n1 > 0.0) || !(n2 > 0.0)) {
      return PHX_COMPUTE_DEGENERATE_INPUT;
    }
    const double spacing[3] = {vol / n0, vol / n1, vol / n2};
    const double scale_bound = std::sqrt(1.0 + lattice_tolerance) * max_len;
    int64_t bound[3];
    for (int i = 0; i < 3; ++i) {
      const double bval = std::floor(scale_bound / spacing[i]);
      if (!std::isfinite(bval) || bval > 1.0e9) {
        *out_exhausted_mask = 1u;
        return PHX_COMPUTE_OK;
      }
      bound[i] = static_cast<int64_t>(bval);
    }
    const __int128 box128 = static_cast<__int128>(2 * bound[0] + 1) *
                            static_cast<__int128>(2 * bound[1] + 1) *
                            static_cast<__int128>(2 * bound[2] + 1);
    if (box128 > static_cast<__int128>(max_lattice_vectors)) {
      *out_exhausted_mask = 1u;
      return PHX_COMPUTE_OK;
    }
    *out_lattice_vectors = static_cast<int64_t>(box128);

    struct VecCand {
      int64_t idx[3];
      double cart[3];
    };
    std::vector<VecCand> cands[3];
    for (int64_t i0 = -bound[0]; i0 <= bound[0]; ++i0) {
      for (int64_t i1 = -bound[1]; i1 <= bound[1]; ++i1) {
        for (int64_t i2 = -bound[2]; i2 <= bound[2]; ++i2) {
          const double vx = static_cast<double>(i0) * left_vectors[0] +
                            static_cast<double>(i1) * left_vectors[3] +
                            static_cast<double>(i2) * left_vectors[6];
          const double vy = static_cast<double>(i0) * left_vectors[1] +
                            static_cast<double>(i1) * left_vectors[4] +
                            static_cast<double>(i2) * left_vectors[7];
          const double vz = static_cast<double>(i0) * left_vectors[2] +
                            static_cast<double>(i1) * left_vectors[5] +
                            static_cast<double>(i2) * left_vectors[8];
          const double sq = vx * vx + vy * vy + vz * vz;
          for (int j = 0; j < 3; ++j) {
            if (std::abs(sq - target[j * 3 + j]) <= lattice_tolerance * target[j * 3 + j]) {
              cands[j].push_back({{i0, i1, i2}, {vx, vy, vz}});
            }
          }
        }
      }
    }

    int64_t checks = 0;
    int64_t found = 0;
    const double t01_lim = lattice_tolerance * lengths[0] * lengths[1];
    const double t02_lim = lattice_tolerance * lengths[0] * lengths[2];
    const double t12_lim = lattice_tolerance * lengths[1] * lengths[2];
    double scale_mat[9];
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        scale_mat[a * 3 + b] = std::sqrt(target[a * 3 + a] * target[b * 3 + b]);
      }
    }

    for (const auto& first : cands[0]) {
      const double* u = first.cart;
      for (const auto& second : cands[1]) {
        const double* v = second.cart;
        ++checks;
        if (checks > max_basis_checks) {
          *out_found_count = found;
          *out_basis_checks = checks;
          *out_exhausted_mask = 2u;
          return PHX_COMPUTE_OK;
        }
        const double uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        if (std::abs(uv - target[1]) > t01_lim) continue;

        for (const auto& third : cands[2]) {
          ++checks;
          if (checks > max_basis_checks) {
            *out_found_count = found;
            *out_basis_checks = checks;
            *out_exhausted_mask = 2u;
            return PHX_COMPUTE_OK;
          }
          const double* w = third.cart;
          const double uw = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
          if (std::abs(uw - target[2]) > t02_lim) continue;
          const double vw = v[0] * w[0] + v[1] * w[1] + v[2] * w[2];
          if (std::abs(vw - target[5]) > t12_lim) continue;

          const int64_t mat[9] = {
              first.idx[0], second.idx[0], third.idx[0],  first.idx[1], second.idx[1],
              third.idx[1], first.idx[2],  second.idx[2], third.idx[2],
          };
          int64_t det = 0;
          if (!det3_i64(mat, det) || (det != 1 && det != -1)) continue;

          const double uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
          const double vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
          const double ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
          const double gram[9] = {uu, uv, uw, uv, vv, vw, uw, vw, ww};
          double max_res = 0.0;
          for (int k = 0; k < 9; ++k) {
            const double res = std::abs(gram[k] - target[k]) / scale_mat[k];
            if (res > max_res) max_res = res;
          }
          if (found >= max_bases) {
            *out_found_count = found;
            *out_basis_checks = checks;
            *out_exhausted_mask = 4u;
            return PHX_COMPUTE_OK;
          }
          std::copy(mat, mat + 9, out_matrices + found * 9);
          out_residuals[found] = max_res;
          ++found;
        }
      }
    }

    *out_found_count = found;
    *out_basis_checks = checks;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_match_threshold(
    int64_t n_atoms, const double* vectors, const double* left_frac, const int64_t* left_species,
    const double* right_frac, const int64_t* right_species, const double* shift, double threshold,
    uint8_t* out_feasible, uint8_t* out_unique, int64_t* out_mapping, double* out_displacement) {
  return guarded([&]() -> int32_t {
    if (n_atoms <= 0 || vectors == nullptr || left_frac == nullptr || left_species == nullptr ||
        right_frac == nullptr || right_species == nullptr || shift == nullptr ||
        out_feasible == nullptr || out_unique == nullptr || out_mapping == nullptr ||
        out_displacement == nullptr || !std::isfinite(threshold) || threshold < 0.0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(n_atoms, n_atoms, sizeof(double)) ||
        !addressable(n_atoms, 3, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(vectors[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (int i = 0; i < 3; ++i) {
      if (!std::isfinite(shift[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    const std::size_t n = static_cast<std::size_t>(n_atoms);
    for (std::size_t i = 0; i < n * 3; ++i) {
      if (!std::isfinite(left_frac[i]) || !std::isfinite(right_frac[i])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }
    *out_feasible = 0;
    *out_unique = 0;
    const double thresh_sq = threshold * threshold;

    // Partition atoms by species for faster independent bipartite LAPJV blocks.
    FlatHashMap<int64_t, std::vector<std::size_t>> left_by_sp;
    FlatHashMap<int64_t, std::vector<std::size_t>> right_by_sp;
    std::vector<int64_t> species_order;
    for (std::size_t i = 0; i < n; ++i) {
      const int64_t sp = left_species[i];
      auto it = left_by_sp.find(sp);
      if (it == left_by_sp.end()) {
        species_order.push_back(sp);
        left_by_sp.emplace(sp, std::vector<std::size_t>{i});
      } else {
        it->second.push_back(i);
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      right_by_sp[right_species[j]].push_back(j);
    }
    if (left_by_sp.size() != right_by_sp.size()) {
      return PHX_COMPUTE_OK;
    }

    bool all_unique = true;
    std::vector<int64_t> full_map(n, -1);
    std::vector<double> full_disp(n * 3, 0.0);

    for (int64_t sp : species_order) {
      const auto& l_idx = left_by_sp[sp];
      auto rit = right_by_sp.find(sp);
      if (rit == right_by_sp.end() || rit->second.size() != l_idx.size()) {
        return PHX_COMPUTE_OK;
      }
      const auto& r_idx = rit->second;
      const std::size_t m = l_idx.size();
      std::vector<double> sq_mat(m * m);
      std::vector<double> disp_mat(m * m * 3);
      std::vector<uint8_t> val_mat(m * m, 0);
      std::vector<std::size_t> row_cnt(m, 0);
      std::vector<std::size_t> col_cnt(m, 0);
      std::vector<std::size_t> row_only_col(m, 0);

      for (std::size_t a = 0; a < m; ++a) {
        const std::size_t li = l_idx[a];
        const double l0 = left_frac[li * 3 + 0] + shift[0];
        const double l1 = left_frac[li * 3 + 1] + shift[1];
        const double l2 = left_frac[li * 3 + 2] + shift[2];
        for (std::size_t b = 0; b < m; ++b) {
          const std::size_t rj = r_idx[b];
          double d0 = right_frac[rj * 3 + 0] - l0;
          double d1 = right_frac[rj * 3 + 1] - l1;
          double d2 = right_frac[rj * 3 + 2] - l2;
          d0 -= std::nearbyint(d0);
          d1 -= std::nearbyint(d1);
          d2 -= std::nearbyint(d2);
          // Search {-1, 0, 1}^3 lattice shifts after rounding so skewed/hexagonal/triclinic
          // cells always find the exact shortest periodic image.
          double best_sq = std::numeric_limits<double>::infinity();
          double best_cx = 0.0;
          double best_cy = 0.0;
          double best_cz = 0.0;
          constexpr int kShifts[3] = {0, -1, 1};
          for (int s0 : kShifts) {
            const double f0 = d0 + static_cast<double>(s0);
            for (int s1 : kShifts) {
              const double f1 = d1 + static_cast<double>(s1);
              for (int s2 : kShifts) {
                const double f2 = d2 + static_cast<double>(s2);
                const double cx = f0 * vectors[0] + f1 * vectors[3] + f2 * vectors[6];
                const double cy = f0 * vectors[1] + f1 * vectors[4] + f2 * vectors[7];
                const double cz = f0 * vectors[2] + f1 * vectors[5] + f2 * vectors[8];
                const double sq = cx * cx + cy * cy + cz * cz;
                if (sq < best_sq) {
                  best_sq = sq;
                  best_cx = cx;
                  best_cy = cy;
                  best_cz = cz;
                }
              }
            }
          }
          sq_mat[a * m + b] = best_sq;
          disp_mat[(a * m + b) * 3 + 0] = best_cx;
          disp_mat[(a * m + b) * 3 + 1] = best_cy;
          disp_mat[(a * m + b) * 3 + 2] = best_cz;
          if (best_sq <= thresh_sq) {
            val_mat[a * m + b] = 1;
            row_cnt[a] += 1;
            col_cnt[b] += 1;
            row_only_col[a] = b;
          }
        }
        if (row_cnt[a] == 0) return PHX_COMPUTE_OK;
        if (row_cnt[a] != 1) all_unique = false;
      }
      for (std::size_t b = 0; b < m; ++b) {
        if (col_cnt[b] == 0) return PHX_COMPUTE_OK;
      }

      std::vector<int64_t> local_map(m, -1);
      bool block_unique = true;
      for (std::size_t a = 0; a < m; ++a) {
        if (row_cnt[a] != 1) {
          block_unique = false;
          break;
        }
      }
      if (block_unique) {
        std::vector<uint8_t> seen(m, 0);
        for (std::size_t a = 0; a < m; ++a) {
          const std::size_t b = row_only_col[a];
          if (seen[b]) return PHX_COMPUTE_OK;
          seen[b] = 1;
          local_map[a] = static_cast<int64_t>(b);
        }
      } else {
        if (!solve_valid_lap(m, sq_mat.data(), val_mat.data(), local_map)) {
          return PHX_COMPUTE_OK;
        }
      }

      for (std::size_t a = 0; a < m; ++a) {
        const std::size_t li = l_idx[a];
        const std::size_t b = static_cast<std::size_t>(local_map[a]);
        full_map[li] = static_cast<int64_t>(r_idx[b]);
        full_disp[li * 3 + 0] = disp_mat[(a * m + b) * 3 + 0];
        full_disp[li * 3 + 1] = disp_mat[(a * m + b) * 3 + 1];
        full_disp[li * 3 + 2] = disp_mat[(a * m + b) * 3 + 2];
      }
    }

    std::copy(full_map.begin(), full_map.end(), out_mapping);
    std::copy(full_disp.begin(), full_disp.end(), out_displacement);
    *out_feasible = 1;
    *out_unique = all_unique ? uint8_t{1} : uint8_t{0};
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_refine_colors(
    int64_t num_graphs, const int64_t* graph_node_offsets, int64_t total_nodes, int64_t label_width,
    const int64_t* node_labels, const int64_t* adj_offsets, const int32_t* adj_neighbors,
    const int32_t* adj_edge_labels, int32_t* out_colors) {
  return guarded([&]() -> int32_t {
    if (num_graphs < 0 || total_nodes < 0 || label_width <= 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (total_nodes == 0) return PHX_COMPUTE_OK;
    if (graph_node_offsets == nullptr || node_labels == nullptr || adj_offsets == nullptr ||
        out_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (adj_offsets[0] < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (int64_t u = 0; u < total_nodes; ++u) {
      if (adj_offsets[u + 1] < adj_offsets[u]) return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int64_t total_edges = adj_offsets[total_nodes];
    if (total_edges > adj_offsets[0] && (adj_neighbors == nullptr || adj_edge_labels == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t e = adj_offsets[0]; e < total_edges; ++e) {
      if (adj_neighbors[e] < 0 || static_cast<int64_t>(adj_neighbors[e]) >= total_nodes) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    if (!addressable(total_nodes, label_width, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    std::vector<int32_t> colors;
    refine_colors_core(static_cast<std::size_t>(total_nodes), static_cast<std::size_t>(label_width),
                       node_labels, adj_offsets, adj_neighbors, adj_edge_labels, colors);
    std::copy(colors.begin(), colors.end(), out_colors);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_correspond(
    const phx_crystal_graph_view* source, const phx_crystal_graph_view* target, int32_t fixed_src,
    int32_t fixed_dst, int32_t mirror, int32_t max_mappings, int64_t max_nodes,
    int32_t* out_mappings, int32_t* out_num_mappings, int32_t* out_status,
    int64_t* out_nodes_visited) {
  return guarded([&]() -> int32_t {
    if (source == nullptr || target == nullptr || out_num_mappings == nullptr ||
        out_status == nullptr || out_nodes_visited == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int32_t src_v = validate_graph_view(source);
    if (src_v != PHX_COMPUTE_OK) return src_v;
    const int32_t tgt_v = validate_graph_view(target);
    if (tgt_v != PHX_COMPUTE_OK) return tgt_v;
    if (max_mappings < 1 || max_nodes < 1 || source->label_width != target->label_width) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_num_mappings = 0;
    *out_nodes_visited = 0;

    const int32_t n = source->n_nodes;
    if (n != target->n_nodes) {
      *out_status = 1;  // incompatible
      return PHX_COMPUTE_OK;
    }
    if (n == 0) {
      *out_num_mappings = 1;
      *out_status = 0;  // complete
      return PHX_COMPUTE_OK;
    }
    if (out_mappings == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(max_mappings, n, sizeof(int32_t)) ||
        !addressable(static_cast<int64_t>(2) * n, source->label_width, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    // Joint 1-WL color refinement on (source, target).
    const std::size_t nu = static_cast<std::size_t>(n);
    const std::size_t lw = static_cast<std::size_t>(source->label_width);
    std::vector<int64_t> joint_labels(2 * nu * lw);
    std::copy(source->node_labels, source->node_labels + nu * lw, joint_labels.begin());
    std::copy(target->node_labels, target->node_labels + nu * lw,
              joint_labels.begin() + static_cast<std::ptrdiff_t>(nu * lw));

    const int32_t src_e0 = source->adj_offsets[0];
    const int32_t tgt_e0 = target->adj_offsets[0];
    const std::size_t src_e = static_cast<std::size_t>(source->adj_offsets[n] - src_e0);
    const std::size_t tgt_e = static_cast<std::size_t>(target->adj_offsets[n] - tgt_e0);
    std::vector<int64_t> joint_off(2 * nu + 1, 0);
    std::vector<int32_t> joint_nb(src_e + tgt_e);
    std::vector<int32_t> joint_el(src_e + tgt_e);
    for (int32_t u = 0; u <= n; ++u)
      joint_off[static_cast<std::size_t>(u)] =
          static_cast<int64_t>(source->adj_offsets[u] - src_e0);
    for (int32_t u = 1; u <= n; ++u) {
      joint_off[nu + static_cast<std::size_t>(u)] =
          static_cast<int64_t>(src_e) + static_cast<int64_t>(target->adj_offsets[u] - tgt_e0);
    }
    for (std::size_t k = 0; k < src_e; ++k) {
      joint_nb[k] = source->adj_neighbors[static_cast<std::size_t>(src_e0) + k];
      joint_el[k] = source->adj_edge_labels[static_cast<std::size_t>(src_e0) + k];
    }
    for (std::size_t k = 0; k < tgt_e; ++k) {
      joint_nb[src_e + k] = target->adj_neighbors[static_cast<std::size_t>(tgt_e0) + k] + n;
      joint_el[src_e + k] = target->adj_edge_labels[static_cast<std::size_t>(tgt_e0) + k];
    }

    std::vector<int32_t> joint_colors;
    refine_colors_core(2 * nu, lw, joint_labels.data(), joint_off.data(), joint_nb.data(),
                       joint_el.data(), joint_colors);
    std::vector<int32_t> src_colors(joint_colors.begin(),
                                    joint_colors.begin() + static_cast<std::ptrdiff_t>(nu));
    std::vector<int32_t> tgt_colors(joint_colors.begin() + static_cast<std::ptrdiff_t>(nu),
                                    joint_colors.end());

    std::vector<int32_t> sc_sorted = src_colors;
    std::vector<int32_t> tc_sorted = tgt_colors;
    std::sort(sc_sorted.begin(), sc_sorted.end());
    std::sort(tc_sorted.begin(), tc_sorted.end());
    if (sc_sorted != tc_sorted) {
      *out_status = 1;
      return PHX_COMPUTE_OK;
    }
    if (fixed_src >= 0) {
      if (fixed_src >= n || fixed_dst < 0 || fixed_dst >= n) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      if (src_colors[static_cast<std::size_t>(fixed_src)] !=
          tgt_colors[static_cast<std::size_t>(fixed_dst)]) {
        *out_status = 1;
        return PHX_COMPUTE_OK;
      }
    }

    const AdjGraph sg = build_adj_graph(source);
    const AdjGraph tg = build_adj_graph(target);

    // Symmetric stereo count check: bijective stereo preservation requires equal counts of
    // tetrahedral centers and double-bond stereocenters in source and target.
    std::size_t src_tet_cnt = 0;
    std::size_t tgt_tet_cnt = 0;
    for (std::size_t u = 0; u < nu; ++u) {
      if (sg.tet_sign[u] != 0) ++src_tet_cnt;
      if (tg.tet_sign[u] != 0) ++tgt_tet_cnt;
    }
    if (src_tet_cnt != tgt_tet_cnt || sg.double_bonds.size() != tg.double_bonds.size()) {
      *out_status = 1;
      return PHX_COMPUTE_OK;
    }

    // Search order matching _search_order(source, src_colors, fixed_src).
    int32_t max_color = 0;
    for (int32_t c : src_colors)
      max_color = std::max(max_color, c);
    std::vector<int32_t> color_sizes(static_cast<std::size_t>(max_color) + 1, 0);
    for (int32_t c : src_colors)
      color_sizes[static_cast<std::size_t>(c)] += 1;

    std::vector<int32_t> starts(nu);
    std::iota(starts.begin(), starts.end(), 0);
    std::sort(starts.begin(), starts.end(), [&](int32_t a, int32_t b) {
      const int32_t sa =
          color_sizes[static_cast<std::size_t>(src_colors[static_cast<std::size_t>(a)])];
      const int32_t sb =
          color_sizes[static_cast<std::size_t>(src_colors[static_cast<std::size_t>(b)])];
      if (sa != sb) return sa < sb;
      return a < b;
    });
    if (fixed_src >= 0) {
      starts.insert(starts.begin(), fixed_src);
    }

    std::vector<uint8_t> seen(nu, 0);
    std::vector<int32_t> order;
    order.reserve(nu);
    std::deque<int32_t> bfs;
    for (int32_t st : starts) {
      if (seen[static_cast<std::size_t>(st)]) continue;
      seen[static_cast<std::size_t>(st)] = 1;
      bfs.push_back(st);
      while (!bfs.empty()) {
        const int32_t atom = bfs.front();
        bfs.pop_front();
        order.push_back(atom);
        for (const auto& [nb, _] : sg.adj[static_cast<std::size_t>(atom)]) {
          if (!seen[static_cast<std::size_t>(nb)]) {
            seen[static_cast<std::size_t>(nb)] = 1;
            bfs.push_back(nb);
          }
        }
      }
    }

    std::vector<int32_t> position(nu, 0);
    for (int32_t d = 0; d < n; ++d) {
      position[static_cast<std::size_t>(order[static_cast<std::size_t>(d)])] = d;
    }

    // Precompute stereo checks at their activating depths.
    std::vector<std::vector<int32_t>> tet_checks(nu);
    for (int32_t k = 0; k < source->n_tetrahedral; ++k) {
      const int32_t center = source->tet_centers[k];
      int32_t max_pos = position[static_cast<std::size_t>(center)];
      for (int32_t nb : sg.tet_neighbors[static_cast<std::size_t>(center)]) {
        max_pos = std::max(max_pos, position[static_cast<std::size_t>(nb)]);
      }
      tet_checks[static_cast<std::size_t>(max_pos)].push_back(center);
    }
    struct DbCheck {
      int32_t a, b, c, d, sign;
    };
    std::vector<std::vector<DbCheck>> db_checks(nu);
    for (int32_t k = 0; k < source->n_double_bonds; ++k) {
      const int32_t a = source->db_a[k];
      const int32_t b = source->db_b[k];
      const int32_t c = source->db_c[k];
      const int32_t d = source->db_d[k];
      const int32_t max_pos =
          std::max({position[static_cast<std::size_t>(a)], position[static_cast<std::size_t>(b)],
                    position[static_cast<std::size_t>(c)], position[static_cast<std::size_t>(d)]});
      db_checks[static_cast<std::size_t>(max_pos)].push_back({a, b, c, d, source->db_signs[k]});
    }

    // Precompute anchor neighbor (earliest-position predecessor) for each atom in search order.
    std::vector<int32_t> anchor_nb(nu, -1);
    std::vector<int32_t> anchor_edge(nu, -1);
    for (int32_t depth = 0; depth < n; ++depth) {
      const int32_t atom = order[static_cast<std::size_t>(depth)];
      int32_t best_pos = depth;
      int32_t best_nb = -1;
      int32_t best_edge = -1;
      for (const auto& [nb, el] : sg.adj[static_cast<std::size_t>(atom)]) {
        const int32_t p = position[static_cast<std::size_t>(nb)];
        if (p < best_pos) {
          best_pos = p;
          best_nb = nb;
          best_edge = el;
        }
      }
      anchor_nb[static_cast<std::size_t>(depth)] = best_nb;
      anchor_edge[static_cast<std::size_t>(depth)] = best_edge;
    }

    std::vector<std::vector<int32_t>> by_color(static_cast<std::size_t>(max_color) + 1);
    for (int32_t atom = 0; atom < n; ++atom) {
      by_color[static_cast<std::size_t>(tgt_colors[static_cast<std::size_t>(atom)])].push_back(
          atom);
    }

    std::vector<int32_t> mapping(nu, -1);
    std::vector<int32_t> inverse(nu, -1);
    std::vector<std::vector<int32_t>> found;
    found.reserve(static_cast<std::size_t>(std::min<int32_t>(max_mappings + 1, 1024)));
    int64_t nodes = 0;
    bool exhausted = false;
    const bool do_mirror = mirror != 0;

    auto admissible = [&](int32_t atom, int32_t image) noexcept -> bool {
      if (src_colors[static_cast<std::size_t>(atom)] !=
          tgt_colors[static_cast<std::size_t>(image)]) {
        return false;
      }
      if ((sg.tet_sign[static_cast<std::size_t>(atom)] != 0) !=
          (tg.tet_sign[static_cast<std::size_t>(image)] != 0)) {
        return false;
      }
      int32_t mapped_src = 0;
      for (const auto& [nb, el] : sg.adj[static_cast<std::size_t>(atom)]) {
        const int32_t m_nb = mapping[static_cast<std::size_t>(nb)];
        if (m_nb < 0) continue;
        ++mapped_src;
        if (tg.edge_label(image, m_nb) != el) return false;
      }
      int32_t mapped_tgt = 0;
      for (const auto& [nb, _] : tg.adj[static_cast<std::size_t>(image)]) {
        if (inverse[static_cast<std::size_t>(nb)] >= 0) ++mapped_tgt;
      }
      return mapped_src == mapped_tgt;
    };

    std::vector<int32_t> mapped_tet_nbs;
    mapped_tet_nbs.reserve(4);
    auto stereo_ok = [&](int32_t depth) -> bool {
      for (int32_t center : tet_checks[static_cast<std::size_t>(depth)]) {
        const int32_t img_center = mapping[static_cast<std::size_t>(center)];
        const int32_t tgt_sign = tg.tet_sign[static_cast<std::size_t>(img_center)];
        if (tgt_sign == 0) return false;
        const int32_t src_sign = sg.tet_sign[static_cast<std::size_t>(center)];
        mapped_tet_nbs.clear();
        for (int32_t nb : sg.tet_neighbors[static_cast<std::size_t>(center)]) {
          mapped_tet_nbs.push_back(mapping[static_cast<std::size_t>(nb)]);
        }
        const int32_t transported = src_sign * permutation_sign_small(mapped_tet_nbs);
        if ((do_mirror ? -transported : transported) != tgt_sign) return false;
      }
      for (const auto& db : db_checks[static_cast<std::size_t>(depth)]) {
        int32_t first = mapping[static_cast<std::size_t>(db.a)];
        int32_t second = mapping[static_cast<std::size_t>(db.d)];
        int32_t begin = mapping[static_cast<std::size_t>(db.b)];
        int32_t end = mapping[static_cast<std::size_t>(db.c)];
        if (begin > end) {
          std::swap(begin, end);
          std::swap(first, second);
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(begin)) << 32u) |
                             static_cast<uint64_t>(static_cast<uint32_t>(end));
        auto it = tg.double_bonds.find(key);
        if (it == tg.double_bonds.end()) return false;
        const auto& entry = it->second;
        int32_t sign = db.sign;
        if (first != entry[0]) sign = -sign;
        if (second != entry[1]) sign = -sign;
        if (sign != entry[2]) return false;
      }
      return true;
    };

    std::vector<std::vector<int32_t>> cand_stack(nu);
    auto extend = [&](auto&& self, int32_t depth) -> bool {
      if (depth == n) {
        found.push_back(mapping);
        return static_cast<int32_t>(found.size()) <= max_mappings;
      }
      const int32_t atom = order[static_cast<std::size_t>(depth)];
      auto& cands = cand_stack[static_cast<std::size_t>(depth)];
      cands.clear();
      if (fixed_src >= 0 && atom == fixed_src) {
        cands.push_back(fixed_dst);
      } else {
        const int32_t anc = anchor_nb[static_cast<std::size_t>(depth)];
        if (anc < 0) {
          for (int32_t v :
               by_color[static_cast<std::size_t>(src_colors[static_cast<std::size_t>(atom)])]) {
            if (inverse[static_cast<std::size_t>(v)] < 0) cands.push_back(v);
          }
        } else {
          const int32_t edge = anchor_edge[static_cast<std::size_t>(depth)];
          const int32_t img_anc = mapping[static_cast<std::size_t>(anc)];
          for (const auto& [v, el] : tg.adj[static_cast<std::size_t>(img_anc)]) {
            if (el == edge && inverse[static_cast<std::size_t>(v)] < 0) {
              cands.push_back(v);
            }
          }
        }
      }
      for (int32_t image : cands) {
        ++nodes;
        if (nodes > max_nodes) {
          exhausted = true;
          return false;
        }
        if (!admissible(atom, image)) continue;
        mapping[static_cast<std::size_t>(atom)] = image;
        inverse[static_cast<std::size_t>(image)] = atom;
        const bool proceed = !stereo_ok(depth) || self(self, depth + 1);
        mapping[static_cast<std::size_t>(atom)] = -1;
        inverse[static_cast<std::size_t>(image)] = -1;
        if (!proceed) return false;
      }
      return true;
    };

    const bool finished = extend(extend, 0);
    *out_nodes_visited = nodes;
    if (exhausted) {
      *out_status = 3;  // node-limit
      const int32_t emit = static_cast<int32_t>(
          std::min<std::size_t>(found.size(), static_cast<std::size_t>(max_mappings)));
      *out_num_mappings = emit;
      for (int32_t k = 0; k < emit; ++k) {
        std::copy(found[static_cast<std::size_t>(k)].begin(),
                  found[static_cast<std::size_t>(k)].end(),
                  out_mappings + static_cast<std::size_t>(k) * nu);
      }
      return PHX_COMPUTE_OK;
    }
    if (!finished) {
      *out_status = 2;  // mapping-limit
      *out_num_mappings = max_mappings;
      for (int32_t k = 0; k < max_mappings; ++k) {
        std::copy(found[static_cast<std::size_t>(k)].begin(),
                  found[static_cast<std::size_t>(k)].end(),
                  out_mappings + static_cast<std::size_t>(k) * nu);
      }
      return PHX_COMPUTE_OK;
    }
    if (found.empty()) {
      *out_status = 1;  // incompatible
      *out_num_mappings = 0;
      return PHX_COMPUTE_OK;
    }
    std::sort(found.begin(), found.end());
    *out_status = 0;  // complete
    *out_num_mappings = static_cast<int32_t>(found.size());
    for (std::size_t k = 0; k < found.size(); ++k) {
      std::copy(found[k].begin(), found[k].end(),
                out_mappings + static_cast<std::ptrdiff_t>(k) * n);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_kekule_match(
    int32_t n_atoms, int32_t n_bonds, const int32_t* bond_u, const int32_t* bond_v,
    const int32_t* bond_orders, int32_t n_required, const int32_t* required_atoms,
    const uint8_t* flexible_mask, int64_t max_nodes, uint8_t* out_doubled_mask,
    int32_t* out_status) {
  return guarded([&]() -> int32_t {
    if (n_atoms <= 0 || n_bonds < 0 || n_required < 0 || max_nodes < 1 || out_status == nullptr ||
        flexible_mask == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_bonds > 0 && (bond_u == nullptr || bond_v == nullptr || bond_orders == nullptr ||
                        out_doubled_mask == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_required > 0 && required_atoms == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const std::size_t na = static_cast<std::size_t>(n_atoms);
    const std::size_t nb = static_cast<std::size_t>(n_bonds);
    if (nb > 0) std::fill(out_doubled_mask, out_doubled_mask + nb, uint8_t{0});

    std::vector<std::vector<int32_t>> arom_bonds(na);
    for (int32_t i = 0; i < n_bonds; ++i) {
      if (bond_u[i] < 0 || bond_u[i] >= n_atoms || bond_v[i] < 0 || bond_v[i] >= n_atoms) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (bond_orders[i] == 4) {
        arom_bonds[static_cast<std::size_t>(bond_u[i])].push_back(i);
        arom_bonds[static_cast<std::size_t>(bond_v[i])].push_back(i);
      }
    }
    std::vector<uint8_t> eligible(na, 0);
    for (std::size_t a = 0; a < na; ++a) {
      if (flexible_mask[a] != 0) eligible[a] = 1;
    }
    for (int32_t k = 0; k < n_required; ++k) {
      if (required_atoms[k] < 0 || required_atoms[k] >= n_atoms) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      eligible[static_cast<std::size_t>(required_atoms[k])] = 1;
    }

    std::vector<uint8_t> matched(na, 0);
    std::vector<uint8_t> doubled(nb, 0);
    int64_t nodes = 0;

    // Returns: 1 = solved, 0 = backtrack, -1 = node-limit.
    auto search = [&](auto&& self, int32_t pos) -> int32_t {
      if (pos == n_required) return 1;
      const int32_t atom = required_atoms[pos];
      if (matched[static_cast<std::size_t>(atom)]) return self(self, pos + 1);
      for (int32_t b : arom_bonds[static_cast<std::size_t>(atom)]) {
        const int32_t partner = (bond_u[b] == atom) ? bond_v[b] : bond_u[b];
        if (matched[static_cast<std::size_t>(partner)] ||
            !eligible[static_cast<std::size_t>(partner)]) {
          continue;
        }
        ++nodes;
        if (nodes > max_nodes) return -1;
        matched[static_cast<std::size_t>(atom)] = 1;
        matched[static_cast<std::size_t>(partner)] = 1;
        doubled[static_cast<std::size_t>(b)] = 1;
        const int32_t rc = self(self, pos + 1);
        if (rc != 0) return rc;
        matched[static_cast<std::size_t>(atom)] = 0;
        matched[static_cast<std::size_t>(partner)] = 0;
        doubled[static_cast<std::size_t>(b)] = 0;
      }
      return 0;
    };

    const int32_t rc = search(search, 0);
    if (rc == 1) {
      if (nb > 0) std::copy(doubled.begin(), doubled.end(), out_doubled_mask);
      *out_status = 0;  // solved
    } else if (rc == -1) {
      *out_status = 2;  // node-limit
    } else {
      *out_status = 1;  // impossible
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_ring_through(int32_t n_atoms,
                                                         const int32_t* adj_offsets,
                                                         const int32_t* adj_neighbors,
                                                         int32_t path_len, const int32_t* path,
                                                         int32_t limit, int32_t* out_ring_size) {
  return guarded([&]() -> int32_t {
    if (n_atoms <= 0 || adj_offsets == nullptr || path == nullptr || path_len < 2 ||
        out_ring_size == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (adj_offsets[0] < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (int32_t u = 0; u < n_atoms; ++u) {
      if (adj_offsets[u + 1] < adj_offsets[u]) return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (adj_offsets[n_atoms] > adj_offsets[0] && adj_neighbors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t e = adj_offsets[0]; e < adj_offsets[n_atoms]; ++e) {
      if (adj_neighbors[e] < 0 || adj_neighbors[e] >= n_atoms) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    for (int32_t k = 0; k < path_len; ++k) {
      if (path[k] < 0 || path[k] >= n_atoms) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    *out_ring_size = -1;
    const int32_t start = path[path_len - 1];
    const int32_t goal = path[0];
    const int32_t prev_of_start = path[path_len - 2];
    const int32_t budget = limit - (path_len - 1);
    if (budget <= 0) return PHX_COMPUTE_OK;

    const std::size_t nu = static_cast<std::size_t>(n_atoms);
    std::vector<uint8_t> blocked(nu, 0);
    for (int32_t k = 1; k < path_len - 1; ++k) {
      blocked[static_cast<std::size_t>(path[k])] = 1;
    }
    std::vector<int32_t> dist(nu, -1);
    std::deque<int32_t> q;
    dist[static_cast<std::size_t>(start)] = 0;
    q.push_back(start);

    while (!q.empty()) {
      const int32_t atom = q.front();
      q.pop_front();
      const int32_t d = dist[static_cast<std::size_t>(atom)];
      if (d >= budget) continue;
      const int32_t begin = adj_offsets[atom];
      const int32_t end = adj_offsets[atom + 1];
      for (int32_t e = begin; e < end; ++e) {
        const int32_t nb = adj_neighbors[e];
        if (blocked[static_cast<std::size_t>(nb)] || dist[static_cast<std::size_t>(nb)] >= 0) {
          continue;
        }
        if (atom == start && nb == prev_of_start) continue;
        dist[static_cast<std::size_t>(nb)] = d + 1;
        if (nb == goal) {
          *out_ring_size = d + 1 + path_len - 1;
          return PHX_COMPUTE_OK;
        }
        q.push_back(nb);
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_close_affine_group(
    int32_t n_generators, int64_t common_denom, const int64_t* gen_rotations,
    const int64_t* gen_trans_num, int32_t maximum_order, int64_t* out_rotations,
    int64_t* out_trans_num, int32_t* out_order) {
  return guarded([&]() -> int32_t {
    if (n_generators < 0 || common_denom < 1 || maximum_order < 1 || out_rotations == nullptr ||
        out_trans_num == nullptr || out_order == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_generators > 0 && (gen_rotations == nullptr || gen_trans_num == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    std::vector<AffineKey> gens(static_cast<std::size_t>(n_generators));
    for (int32_t g = 0; g < n_generators; ++g) {
      auto& k = gens[static_cast<std::size_t>(g)];
      for (int i = 0; i < 9; ++i)
        k[static_cast<std::size_t>(i)] = gen_rotations[g * 9 + i];
      for (int i = 0; i < 3; ++i) {
        k[9 + static_cast<std::size_t>(i)] = mod_pos_i128(gen_trans_num[g * 3 + i], common_denom);
      }
    }
    const AffineKey identity{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    FlatHashSet<AffineKey> seen;
    seen.insert(identity);
    std::vector<AffineKey> elements;
    elements.reserve(static_cast<std::size_t>(std::min<int32_t>(maximum_order, 256)));
    elements.push_back(identity);

    std::size_t cursor = 0;
    while (cursor < elements.size()) {
      const AffineKey cur = elements[cursor];
      ++cursor;
      for (const AffineKey& gen : gens) {
        AffineKey prod{};
        if (!compose_affine_checked(cur, gen, common_denom, prod)) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        if (seen.find(prod) != seen.end()) continue;
        if (static_cast<int32_t>(elements.size()) >= maximum_order) {
          return PHX_COMPUTE_CAPACITY_EXCEEDED;
        }
        seen.insert(prod);
        elements.push_back(prod);
      }
    }

    *out_order = static_cast<int32_t>(elements.size());
    for (std::size_t i = 0; i < elements.size(); ++i) {
      for (int k = 0; k < 9; ++k)
        out_rotations[i * 9 + static_cast<std::size_t>(k)] =
            elements[i][static_cast<std::size_t>(k)];
      for (int k = 0; k < 3; ++k)
        out_trans_num[i * 3 + static_cast<std::size_t>(k)] =
            elements[i][9 + static_cast<std::size_t>(k)];
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_wyckoff_stabilizer(
    int32_t n_ops, int64_t op_denom, const int64_t* op_rotations, const int64_t* op_trans_num,
    int64_t point_denom, const int64_t* point_num, int32_t n_dirs, const int64_t* dirs,
    int32_t* out_op_indices, int64_t* out_shifts, int32_t* out_count) {
  return guarded([&]() -> int32_t {
    if (n_ops <= 0 || op_denom < 1 || point_denom < 1 || n_dirs < 0 || op_rotations == nullptr ||
        op_trans_num == nullptr || point_num == nullptr || out_op_indices == nullptr ||
        out_shifts == nullptr || out_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_dirs > 0 && dirs == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const __int128 common = static_cast<__int128>(op_denom) * static_cast<__int128>(point_denom);
    int32_t count = 0;
    for (int32_t idx = 0; idx < n_ops; ++idx) {
      const int64_t* rot = op_rotations + static_cast<std::size_t>(idx) * 9;
      bool fixes = true;
      for (int32_t d = 0; d < n_dirs; ++d) {
        const int64_t* v = dirs + static_cast<std::size_t>(d) * 3;
        for (int r = 0; r < 3; ++r) {
          const __int128 rv = static_cast<__int128>(rot[r * 3 + 0]) * v[0] +
                              static_cast<__int128>(rot[r * 3 + 1]) * v[1] +
                              static_cast<__int128>(rot[r * 3 + 2]) * v[2];
          if (rv != static_cast<__int128>(v[r])) {
            fixes = false;
            break;
          }
        }
        if (!fixes) break;
      }
      if (!fixes) continue;

      int64_t shift[3];
      bool integral = true;
      for (int r = 0; r < 3; ++r) {
        // drift = (R * point_num / point_denom) + (op_trans_num / op_denom) - (point_num /
        // point_denom)
        //       = ((R * point_num - point_num) * op_denom + op_trans_num * point_denom) / common
        const __int128 rp = static_cast<__int128>(rot[r * 3 + 0]) * point_num[0] +
                            static_cast<__int128>(rot[r * 3 + 1]) * point_num[1] +
                            static_cast<__int128>(rot[r * 3 + 2]) * point_num[2];
        const __int128 num = (rp - static_cast<__int128>(point_num[r])) * op_denom +
                             static_cast<__int128>(op_trans_num[idx * 3 + r]) * point_denom;
        if (num % common != 0) {
          integral = false;
          break;
        }
        const __int128 neg_drift = -(num / common);
        if (!fits_i64(neg_drift)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
        shift[r] = static_cast<int64_t>(neg_drift);
      }
      if (integral) {
        out_op_indices[count] = idx;
        out_shifts[count * 3 + 0] = shift[0];
        out_shifts[count * 3 + 1] = shift[1];
        out_shifts[count * 3 + 2] = shift[2];
        ++count;
      }
    }
    *out_count = count;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_crystal_wyckoff_cosets(
    int32_t n_ops, int64_t op_denom, const int64_t* op_rotations, const int64_t* op_trans_num,
    int32_t n_stab, const int32_t* stab_indices, int32_t* out_coset_reps, int32_t* out_count) {
  return guarded([&]() -> int32_t {
    if (n_ops <= 0 || op_denom < 1 || n_stab <= 0 || op_rotations == nullptr ||
        op_trans_num == nullptr || stab_indices == nullptr || out_coset_reps == nullptr ||
        out_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const std::size_t nu = static_cast<std::size_t>(n_ops);
    std::vector<AffineKey> ops(nu);
    FlatHashMap<AffineKey, int32_t> op_index;
    for (int32_t i = 0; i < n_ops; ++i) {
      auto& k = ops[static_cast<std::size_t>(i)];
      for (int r = 0; r < 9; ++r)
        k[static_cast<std::size_t>(r)] = op_rotations[i * 9 + r];
      for (int r = 0; r < 3; ++r) {
        k[9 + static_cast<std::size_t>(r)] = mod_pos_i128(op_trans_num[i * 3 + r], op_denom);
      }
      op_index.emplace(k, i);
    }

    std::vector<uint8_t> seen(nu, 0);
    int32_t count = 0;
    for (int32_t i = 0; i < n_ops; ++i) {
      if (seen[static_cast<std::size_t>(i)]) continue;
      out_coset_reps[count++] = i;
      for (int32_t s = 0; s < n_stab; ++s) {
        const int32_t m_idx = stab_indices[s];
        if (m_idx < 0 || m_idx >= n_ops) return PHX_COMPUTE_INVALID_ARGUMENT;
        AffineKey prod{};
        if (!compose_affine_checked(ops[static_cast<std::size_t>(i)],
                                    ops[static_cast<std::size_t>(m_idx)], op_denom, prod)) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        auto it = op_index.find(prod);
        if (it == op_index.end()) return PHX_COMPUTE_INVALID_INPUT;
        seen[static_cast<std::size_t>(it->second)] = 1;
      }
    }
    *out_count = count;
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
