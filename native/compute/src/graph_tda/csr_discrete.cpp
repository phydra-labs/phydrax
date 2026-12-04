//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 1 (Graph & TDA — CSR): Discrete CSR graph kernels:
//   - Iterative Tarjan SCC + DAE structural matching (Hopcroft-Karp & sparse SSP)
//   - Exact 128-bit distributed graph refinement proposals & unweighted cut
//   - Exact JAX-Threefry2x32 Ising Wolff cluster BFS
//   - Multi-source Dijkstra + linear-time tight-subgraph BFS shortest-path field
//   - Exact Euclidean & periodic-torus KD-tree radius / kNN pair query
#include "phx_graph_tda_csr.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/threefry.hpp"

struct phx_spatial_query_result {
  std::vector<int32_t> sources;
  std::vector<int32_t> targets;
};

namespace {

using phx::compute::addressable;
using phx::compute::fold_in;
using phx::compute::guarded;
using phx::compute::randint;
using phx::compute::randint_i32;
using phx::compute::ThreefryKey;
using phx::compute::uniform_f32;
using phx::compute::uniform_f64;

// ------------------------------------------------------------------ 128-bit cmp

#if defined(__SIZEOF_INT128__)
__extension__ using Int128 = __int128;

inline int cmp_ratio_i64(int64_t num_a, int64_t den_a, int64_t num_b, int64_t den_b) noexcept {
  const Int128 lhs = static_cast<Int128>(num_a) * static_cast<Int128>(den_b);
  const Int128 rhs = static_cast<Int128>(num_b) * static_cast<Int128>(den_a);
  if (lhs < rhs) return -1;
  if (lhs > rhs) return 1;
  return 0;
}
#else
struct SignedProd128 {
  bool neg = false;
  uint64_t hi = 0;
  uint64_t lo = 0;
};

inline SignedProd128 mul_i64_exact(int64_t a, int64_t b) noexcept {
  if (a == 0 || b == 0) {
    return SignedProd128{false, 0, 0};
  }
  const bool neg = (a < 0) != (b < 0);
  const uint64_t ua = (a < 0) ? (static_cast<uint64_t>(-(a + 1)) + 1u) : static_cast<uint64_t>(a);
  const uint64_t ub = (b < 0) ? (static_cast<uint64_t>(-(b + 1)) + 1u) : static_cast<uint64_t>(b);
  const uint64_t a0 = ua & 0xFFFFFFFFULL;
  const uint64_t a1 = ua >> 32u;
  const uint64_t b0 = ub & 0xFFFFFFFFULL;
  const uint64_t b1 = ub >> 32u;
  const uint64_t p00 = a0 * b0;
  const uint64_t p01 = a0 * b1;
  const uint64_t p10 = a1 * b0;
  const uint64_t p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
  const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32u);
  const uint64_t hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
  return SignedProd128{neg, hi, lo};
}

inline int cmp_ratio_i64(int64_t num_a, int64_t den_a, int64_t num_b, int64_t den_b) noexcept {
  const SignedProd128 lhs = mul_i64_exact(num_a, den_b);
  const SignedProd128 rhs = mul_i64_exact(num_b, den_a);
  if (lhs.neg != rhs.neg) {
    return lhs.neg ? -1 : 1;
  }
  int mag = 0;
  if (lhs.hi != rhs.hi) {
    mag = (lhs.hi < rhs.hi) ? -1 : 1;
  } else if (lhs.lo != rhs.lo) {
    mag = (lhs.lo < rhs.lo) ? -1 : 1;
  }
  return lhs.neg ? -mag : mag;
}
#endif

// ------------------------------------------------------------------ Tarjan SCC

void tarjan_scc_impl(int64_t num_vertices, const int64_t* offsets, const int32_t* neighbors,
                     int32_t* out_scc_vertices, int64_t* out_scc_offsets, int64_t* out_num_sccs) {
  const auto nv = static_cast<std::size_t>(num_vertices);
  if (nv == 0) {
    out_scc_offsets[0] = 0;
    *out_num_sccs = 0;
    return;
  }

  std::vector<int32_t> disc(nv, -1);
  std::vector<int32_t> low(nv, 0);
  std::vector<uint8_t> on_stack(nv, 0);
  std::vector<int32_t> tarjan_stack;
  tarjan_stack.reserve(nv);

  struct Frame {
    int32_t node;
    int64_t edge_cursor;
  };
  std::vector<Frame> call_stack;
  call_stack.reserve(nv);

  std::vector<std::vector<int32_t>> components;
  int32_t timer = 0;

  for (std::size_t start = 0; start < nv; ++start) {
    if (disc[start] != -1) continue;
    const auto s32 = static_cast<int32_t>(start);
    disc[start] = timer;
    low[start] = timer;
    ++timer;
    tarjan_stack.push_back(s32);
    on_stack[start] = 1;
    call_stack.push_back(Frame{s32, offsets[start]});

    while (!call_stack.empty()) {
      Frame& top = call_stack.back();
      const int32_t u = top.node;
      const auto uu = static_cast<std::size_t>(u);
      if (top.edge_cursor < offsets[uu + 1]) {
        const int32_t v = neighbors[static_cast<std::size_t>(top.edge_cursor++)];
        const auto vu = static_cast<std::size_t>(v);
        if (disc[vu] == -1) {
          disc[vu] = timer;
          low[vu] = timer;
          ++timer;
          tarjan_stack.push_back(v);
          on_stack[vu] = 1;
          call_stack.push_back(Frame{v, offsets[vu]});
        } else if (on_stack[vu] != 0) {
          if (disc[vu] < low[uu]) {
            low[uu] = disc[vu];
          }
        }
      } else {
        if (low[uu] == disc[uu]) {
          std::vector<int32_t> comp;
          while (true) {
            const int32_t w = tarjan_stack.back();
            tarjan_stack.pop_back();
            on_stack[static_cast<std::size_t>(w)] = 0;
            comp.push_back(w);
            if (w == u) break;
          }
          std::sort(comp.begin(), comp.end());
          components.push_back(std::move(comp));
        }
        const int32_t finished_low = low[uu];
        call_stack.pop_back();
        if (!call_stack.empty()) {
          const auto pu = static_cast<std::size_t>(call_stack.back().node);
          if (finished_low < low[pu]) {
            low[pu] = finished_low;
          }
        }
      }
    }
  }

  std::sort(
      components.begin(), components.end(),
      [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) { return a[0] < b[0]; });

  int64_t cursor = 0;
  out_scc_offsets[0] = 0;
  for (std::size_t c = 0; c < components.size(); ++c) {
    for (const int32_t v : components[c]) {
      out_scc_vertices[static_cast<std::size_t>(cursor++)] = v;
    }
    out_scc_offsets[c + 1] = cursor;
  }
  *out_num_sccs = static_cast<int64_t>(components.size());
}

// -------------------------------------------------- Hopcroft-Karp (iterative)

int64_t hopcroft_karp(std::size_t n_left, std::size_t n_right, const std::vector<int64_t>& offsets,
                      const std::vector<int32_t>& adj_right, std::vector<int32_t>& pair_left,
                      std::vector<int32_t>& pair_right) {
  pair_left.assign(n_left, -1);
  pair_right.assign(n_right, -1);
  if (n_left == 0 || n_right == 0) {
    return 0;
  }

  std::vector<int32_t> dist(n_left, -1);
  std::vector<int32_t> queue;
  queue.reserve(n_left);
  std::vector<int64_t> iter_ptr(n_left, 0);
  std::vector<int32_t> dfs_nodes;
  std::vector<int32_t> dfs_vars;
  dfs_nodes.reserve(n_left);
  dfs_vars.reserve(n_left);

  auto bfs = [&]() -> bool {
    queue.clear();
    for (std::size_t u = 0; u < n_left; ++u) {
      if (pair_left[u] == -1) {
        dist[u] = 0;
        queue.push_back(static_cast<int32_t>(u));
      } else {
        dist[u] = -1;
      }
    }
    bool found = false;
    std::size_t head = 0;
    while (head < queue.size()) {
      const auto u = static_cast<std::size_t>(queue[head++]);
      for (int64_t p = offsets[u]; p < offsets[u + 1]; ++p) {
        const auto v = static_cast<std::size_t>(adj_right[static_cast<std::size_t>(p)]);
        const int32_t paired = pair_right[v];
        if (paired == -1) {
          found = true;
        } else if (dist[static_cast<std::size_t>(paired)] < 0) {
          dist[static_cast<std::size_t>(paired)] = dist[u] + 1;
          queue.push_back(paired);
        }
      }
    }
    return found;
  };

  auto dfs_iterative = [&](int32_t start) -> bool {
    dfs_nodes.clear();
    dfs_vars.clear();
    dfs_nodes.push_back(start);

    while (!dfs_nodes.empty()) {
      const int32_t u = dfs_nodes.back();
      const auto uu = static_cast<std::size_t>(u);
      int64_t& p = iter_ptr[uu];
      bool descended = false;
      while (p < offsets[uu + 1]) {
        const int32_t v = adj_right[static_cast<std::size_t>(p++)];
        const int32_t paired = pair_right[static_cast<std::size_t>(v)];
        if (paired == -1) {
          pair_left[uu] = v;
          pair_right[static_cast<std::size_t>(v)] = u;
          while (dfs_nodes.size() > 1) {
            dfs_nodes.pop_back();
            const int32_t prev_u = dfs_nodes.back();
            const int32_t prev_v = dfs_vars.back();
            dfs_vars.pop_back();
            pair_left[static_cast<std::size_t>(prev_u)] = prev_v;
            pair_right[static_cast<std::size_t>(prev_v)] = prev_u;
          }
          return true;
        }
        if (dist[static_cast<std::size_t>(paired)] == dist[uu] + 1) {
          dfs_vars.push_back(v);
          dfs_nodes.push_back(paired);
          descended = true;
          break;
        }
      }
      if (!descended) {
        dist[uu] = -1;
        dfs_nodes.pop_back();
        if (!dfs_vars.empty()) {
          dfs_vars.pop_back();
        }
      }
    }
    return false;
  };

  int64_t matched = 0;
  while (bfs()) {
    for (std::size_t u = 0; u < n_left; ++u) {
      iter_ptr[u] = offsets[u];
    }
    for (std::size_t u = 0; u < n_left; ++u) {
      if (pair_left[u] == -1 && dfs_iterative(static_cast<int32_t>(u))) {
        ++matched;
      }
    }
  }
  return matched;
}

// ------------------------- Sparse Shortest Augmenting Path (min-weight match)

bool sparse_min_weight_perfect_matching(std::size_t n, const std::vector<int64_t>& offsets,
                                        const std::vector<int32_t>& adj_cols,
                                        const std::vector<int64_t>& adj_costs,
                                        std::vector<int32_t>& pair_row,
                                        std::vector<int32_t>& pair_col) {
  pair_row.assign(n, -1);
  pair_col.assign(n, -1);
  if (n == 0) {
    return true;
  }

  constexpr int64_t kInf = std::numeric_limits<int64_t>::max() / 4;
  std::vector<int64_t> u(n, 0);
  std::vector<int64_t> v(n, 0);

  // Dual initialization: u[i] = min_j cost(i, j) so every edge has rc >= 0.
  for (std::size_t i = 0; i < n; ++i) {
    if (offsets[i] == offsets[i + 1]) {
      return false;
    }
    int64_t best = adj_costs[static_cast<std::size_t>(offsets[i])];
    for (int64_t p = offsets[i] + 1; p < offsets[i + 1]; ++p) {
      const int64_t c = adj_costs[static_cast<std::size_t>(p)];
      if (c < best) best = c;
    }
    u[i] = best;
  }

  // Greedy warm start on zero-reduced-cost edges.
  for (std::size_t i = 0; i < n; ++i) {
    for (int64_t p = offsets[i]; p < offsets[i + 1]; ++p) {
      const int32_t j = adj_cols[static_cast<std::size_t>(p)];
      const auto ju = static_cast<std::size_t>(j);
      if (pair_col[ju] == -1 && adj_costs[static_cast<std::size_t>(p)] == u[i] + v[ju]) {
        pair_row[i] = j;
        pair_col[ju] = static_cast<int32_t>(i);
        break;
      }
    }
  }

  std::vector<int64_t> dist_col(n, kInf);
  std::vector<int64_t> dist_row(n, kInf);
  std::vector<int32_t> parent_col(n, -1);
  std::vector<int32_t> parent_row(n, -1);
  std::vector<uint8_t> visited_col(n, 0);

  std::vector<std::size_t> touched_cols;
  std::vector<std::size_t> visited_cols;
  std::vector<std::size_t> reached_rows;
  touched_cols.reserve(n);
  visited_cols.reserve(n);
  reached_rows.reserve(n);

  struct HeapItem {
    int64_t dist;
    int32_t col;
    bool operator>(const HeapItem& other) const noexcept {
      if (dist != other.dist) return dist > other.dist;
      return col > other.col;
    }
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

  for (std::size_t r = 0; r < n; ++r) {
    if (pair_row[r] != -1) continue;

    while (!heap.empty())
      heap.pop();
    touched_cols.clear();
    visited_cols.clear();
    reached_rows.clear();

    dist_row[r] = 0;
    reached_rows.push_back(r);
    for (int64_t p = offsets[r]; p < offsets[r + 1]; ++p) {
      const int32_t j = adj_cols[static_cast<std::size_t>(p)];
      const auto ju = static_cast<std::size_t>(j);
      const int64_t w = adj_costs[static_cast<std::size_t>(p)] - u[r] - v[ju];
      if (w < dist_col[ju]) {
        if (dist_col[ju] == kInf) touched_cols.push_back(ju);
        dist_col[ju] = w;
        parent_col[ju] = -1;
        parent_row[ju] = static_cast<int32_t>(r);
        heap.push(HeapItem{w, j});
      }
    }

    int32_t free_col = -1;
    int64_t delta = 0;
    while (!heap.empty()) {
      const HeapItem top = heap.top();
      heap.pop();
      const auto ju = static_cast<std::size_t>(top.col);
      if (visited_col[ju] != 0 || top.dist != dist_col[ju]) continue;
      visited_col[ju] = 1;
      visited_cols.push_back(ju);
      if (pair_col[ju] == -1) {
        free_col = top.col;
        delta = top.dist;
        break;
      }
      const int32_t i2 = pair_col[ju];
      const auto i2u = static_cast<std::size_t>(i2);
      dist_row[i2u] = top.dist;
      reached_rows.push_back(i2u);
      for (int64_t p = offsets[i2u]; p < offsets[i2u + 1]; ++p) {
        const int32_t j2 = adj_cols[static_cast<std::size_t>(p)];
        const auto j2u = static_cast<std::size_t>(j2);
        if (visited_col[j2u] != 0) continue;
        const int64_t nd = top.dist + (adj_costs[static_cast<std::size_t>(p)] - u[i2u] - v[j2u]);
        if (nd < dist_col[j2u]) {
          if (dist_col[j2u] == kInf) touched_cols.push_back(j2u);
          dist_col[j2u] = nd;
          parent_col[j2u] = top.col;
          parent_row[j2u] = i2;
          heap.push(HeapItem{nd, j2});
        }
      }
    }

    if (free_col == -1) {
      return false;
    }

    for (const std::size_t i : reached_rows) {
      u[i] += (delta - dist_row[i]);
      dist_row[i] = kInf;
    }
    for (const std::size_t j : visited_cols) {
      v[j] -= (delta - dist_col[j]);
    }
    for (const std::size_t j : touched_cols) {
      dist_col[j] = kInf;
      visited_col[j] = 0;
    }

    int32_t c = free_col;
    while (c != -1) {
      const auto cu = static_cast<std::size_t>(c);
      const int32_t pr = parent_row[cu];
      const int32_t pc = parent_col[cu];
      pair_row[static_cast<std::size_t>(pr)] = c;
      pair_col[cu] = pr;
      c = pc;
    }
  }
  return true;
}

// -------------------------------------------------- KD-tree spatial query

inline double exact_distance(const double* target_pt, const double* source_pt,
                             const double* periodic_box, std::size_t dim) noexcept {
  double sum_sq = 0.0;
  if (periodic_box == nullptr) {
    for (std::size_t d = 0; d < dim; ++d) {
      const double diff = target_pt[d] - source_pt[d];
      sum_sq += diff * diff;
    }
  } else {
    for (std::size_t d = 0; d < dim; ++d) {
      const double raw = target_pt[d] - source_pt[d];
      const double box = periodic_box[d];
      const double diff = raw - box * std::nearbyint(raw / box);
      sum_sq += diff * diff;
    }
  }
  return std::sqrt(sum_sq);
}

struct KnnEntry {
  double dist;
  int32_t source_index;
  // Max-heap ordering: worst entry (larger distance, or larger index on tie) on top.
  bool operator<(const KnnEntry& other) const noexcept {
    if (dist != other.dist) return dist < other.dist;
    return source_index < other.source_index;
  }
};

struct KdNode {
  std::size_t begin = 0;
  std::size_t end = 0;
  int32_t left = -1;
  int32_t right = -1;
  std::size_t bbox_offset = 0;  // index into flat bbox array: [lo_0..lo_{D-1}, hi_0..hi_{D-1}]
};

class SpatialKdTree {
 public:
  SpatialKdTree(std::size_t n_source, std::size_t dim, const double* source_points,
                const double* periodic_box)
      : n_source_(n_source),
        dim_(dim),
        source_points_(source_points),
        periodic_box_(periodic_box),
        max_abs_source_(dim, 0.0) {
    order_.resize(n_source_);
    std::iota(order_.begin(), order_.end(), 0);
    wrapped_.resize(n_source_ * dim_);
    if (periodic_box_ == nullptr) {
      std::copy(source_points_, source_points_ + n_source_ * dim_, wrapped_.begin());
    } else {
      for (std::size_t i = 0; i < n_source_; ++i) {
        for (std::size_t d = 0; d < dim_; ++d) {
          const double box = periodic_box_[d];
          const double x = source_points_[i * dim_ + d];
          max_abs_source_[d] = std::max(max_abs_source_[d], std::abs(x));
          double w = x - box * std::floor(x / box);
          if (w < 0.0) w = 0.0;
          if (w >= box) w = 0.0;
          wrapped_[i * dim_ + d] = w;
        }
      }
    }
    nodes_.reserve(std::max<std::size_t>(1, n_source_ / 4));
    bboxes_.reserve(std::max<std::size_t>(1, n_source_ / 4) * 2 * dim_);
    build_iterative();
  }

  double max_abs_source(std::size_t axis) const noexcept { return max_abs_source_[axis]; }

  void query_radius(const double* target_pt, const double* wrapped_target,
                    const double* wrap_margin, double radius, int32_t exclude_index,
                    std::vector<int32_t>& hits) const {
    hits.clear();
    if (nodes_.empty()) return;
    const double radius_sq = radius * radius;
    const double prune_sq = radius_sq * (1.0 + 1.0e-11) + 1.0e-28;

    std::vector<int32_t> stack;
    stack.reserve(64);
    stack.push_back(0);

    while (!stack.empty()) {
      const int32_t nid = stack.back();
      stack.pop_back();
      const KdNode& node = nodes_[static_cast<std::size_t>(nid)];
      if (min_dist_sq(node, wrapped_target, wrap_margin) > prune_sq) {
        continue;
      }
      if (node.left < 0) {
        for (std::size_t p = node.begin; p < node.end; ++p) {
          const int32_t idx = order_[p];
          if (idx == exclude_index) continue;
          const double dist =
              exact_distance(target_pt, source_points_ + static_cast<std::size_t>(idx) * dim_,
                             periodic_box_, dim_);
          if (dist <= radius) {
            hits.push_back(idx);
          }
        }
      } else {
        stack.push_back(node.right);
        stack.push_back(node.left);
      }
    }
    std::sort(hits.begin(), hits.end());
  }

  void query_knn(const double* target_pt, const double* wrapped_target, const double* wrap_margin,
                 std::size_t k, int32_t exclude_index, std::vector<KnnEntry>& heap_vec) const {
    heap_vec.clear();
    if (nodes_.empty() || k == 0) return;

    struct StackItem {
      int32_t nid;
      double lb_sq;
    };
    std::vector<StackItem> stack;
    stack.reserve(64);
    stack.push_back(StackItem{0, min_dist_sq(nodes_[0], wrapped_target, wrap_margin)});

    auto worst_prune_sq = [&]() -> double {
      if (heap_vec.size() < k) return std::numeric_limits<double>::infinity();
      const double w = heap_vec.front().dist;
      return w * w * (1.0 + 1.0e-11) + 1.0e-28;
    };

    while (!stack.empty()) {
      const StackItem cur = stack.back();
      stack.pop_back();
      if (cur.lb_sq > worst_prune_sq()) continue;

      const KdNode& node = nodes_[static_cast<std::size_t>(cur.nid)];
      if (node.left < 0) {
        for (std::size_t p = node.begin; p < node.end; ++p) {
          const int32_t idx = order_[p];
          if (idx == exclude_index) continue;
          const double dist =
              exact_distance(target_pt, source_points_ + static_cast<std::size_t>(idx) * dim_,
                             periodic_box_, dim_);
          const KnnEntry entry{dist, idx};
          if (heap_vec.size() < k) {
            heap_vec.push_back(entry);
            std::push_heap(heap_vec.begin(), heap_vec.end());
          } else if (entry < heap_vec.front()) {
            std::pop_heap(heap_vec.begin(), heap_vec.end());
            heap_vec.back() = entry;
            std::push_heap(heap_vec.begin(), heap_vec.end());
          }
        }
      } else {
        const double lb_left =
            min_dist_sq(nodes_[static_cast<std::size_t>(node.left)], wrapped_target, wrap_margin);
        const double lb_right =
            min_dist_sq(nodes_[static_cast<std::size_t>(node.right)], wrapped_target, wrap_margin);
        const double limit = worst_prune_sq();
        // Push farther child first so closer child is popped first.
        if (lb_left <= lb_right) {
          if (lb_right <= limit) stack.push_back(StackItem{node.right, lb_right});
          if (lb_left <= limit) stack.push_back(StackItem{node.left, lb_left});
        } else {
          if (lb_left <= limit) stack.push_back(StackItem{node.left, lb_left});
          if (lb_right <= limit) stack.push_back(StackItem{node.right, lb_right});
        }
      }
    }
    std::sort(heap_vec.begin(), heap_vec.end());
  }

 private:
  static constexpr std::size_t kLeafSize = 16;

  void build_iterative() {
    if (n_source_ == 0) return;
    nodes_.push_back(KdNode{0, n_source_, -1, -1, 0});
    bboxes_.resize(2 * dim_, 0.0);

    std::vector<int32_t> pending;
    pending.reserve(64);
    pending.push_back(0);

    while (!pending.empty()) {
      const auto nid = static_cast<std::size_t>(pending.back());
      pending.pop_back();
      const std::size_t begin = nodes_[nid].begin;
      const std::size_t end = nodes_[nid].end;
      const std::size_t boff = nodes_[nid].bbox_offset;

      for (std::size_t d = 0; d < dim_; ++d) {
        const double val = wrapped_[static_cast<std::size_t>(order_[begin]) * dim_ + d];
        bboxes_[boff + d] = val;
        bboxes_[boff + dim_ + d] = val;
      }
      for (std::size_t p = begin + 1; p < end; ++p) {
        const double* pt = wrapped_.data() + static_cast<std::size_t>(order_[p]) * dim_;
        for (std::size_t d = 0; d < dim_; ++d) {
          if (pt[d] < bboxes_[boff + d]) bboxes_[boff + d] = pt[d];
          if (pt[d] > bboxes_[boff + dim_ + d]) bboxes_[boff + dim_ + d] = pt[d];
        }
      }

      if (end - begin <= kLeafSize) {
        continue;
      }

      std::size_t split_dim = 0;
      double best_span = -1.0;
      for (std::size_t d = 0; d < dim_; ++d) {
        const double span = bboxes_[boff + dim_ + d] - bboxes_[boff + d];
        if (span > best_span) {
          best_span = span;
          split_dim = d;
        }
      }
      if (best_span <= 0.0) {
        continue;
      }

      const std::size_t mid = begin + (end - begin) / 2;
      std::nth_element(order_.begin() + static_cast<std::ptrdiff_t>(begin),
                       order_.begin() + static_cast<std::ptrdiff_t>(mid),
                       order_.begin() + static_cast<std::ptrdiff_t>(end),
                       [&](int32_t a, int32_t b) {
                         const double xa = wrapped_[static_cast<std::size_t>(a) * dim_ + split_dim];
                         const double xb = wrapped_[static_cast<std::size_t>(b) * dim_ + split_dim];
                         if (xa != xb) return xa < xb;
                         return a < b;
                       });

      const auto left_id = static_cast<int32_t>(nodes_.size());
      const std::size_t left_boff = bboxes_.size();
      bboxes_.resize(left_boff + 2 * dim_, 0.0);
      nodes_.push_back(KdNode{begin, mid, -1, -1, left_boff});

      const auto right_id = static_cast<int32_t>(nodes_.size());
      const std::size_t right_boff = bboxes_.size();
      bboxes_.resize(right_boff + 2 * dim_, 0.0);
      nodes_.push_back(KdNode{mid, end, -1, -1, right_boff});

      nodes_[nid].left = left_id;
      nodes_[nid].right = right_id;
      pending.push_back(right_id);
      pending.push_back(left_id);
    }
  }

  double min_dist_sq(const KdNode& node, const double* wrapped_target,
                     const double* wrap_margin) const noexcept {
    const double* lo = bboxes_.data() + node.bbox_offset;
    const double* hi = lo + dim_;
    double sum_sq = 0.0;
    if (periodic_box_ == nullptr) {
      for (std::size_t d = 0; d < dim_; ++d) {
        const double q = wrapped_target[d];
        double diff = 0.0;
        if (q < lo[d]) {
          diff = lo[d] - q;
        } else if (q > hi[d]) {
          diff = q - hi[d];
        }
        sum_sq += diff * diff;
      }
    } else {
      for (std::size_t d = 0; d < dim_; ++d) {
        const double q = wrapped_target[d];
        double diff = 0.0;
        if (q < lo[d]) {
          const double d_direct = lo[d] - q;
          const double d_wrap = q + (periodic_box_[d] - hi[d]);
          diff = std::min(d_direct, d_wrap);
        } else if (q > hi[d]) {
          const double d_direct = q - hi[d];
          const double d_wrap = (periodic_box_[d] - q) + lo[d];
          diff = std::min(d_direct, d_wrap);
        }
        // Conservative per-axis margin covering floor/wrap rounding at large coordinates.
        diff = std::max(0.0, diff - wrap_margin[d]);
        sum_sq += diff * diff;
      }
    }
    return sum_sq;
  }

  std::size_t n_source_;
  std::size_t dim_;
  const double* source_points_;
  const double* periodic_box_;
  std::vector<double> max_abs_source_;
  std::vector<int32_t> order_;
  std::vector<double> wrapped_;
  std::vector<KdNode> nodes_;
  std::vector<double> bboxes_;
};

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_tarjan_scc(int64_t num_vertices, const int64_t* offsets,
                                               const int32_t* neighbors, int32_t* out_scc_vertices,
                                               int64_t* out_scc_offsets, int64_t* out_num_sccs) {
  return guarded([&]() -> int32_t {
    if (num_vertices < 0 || offsets == nullptr || out_scc_offsets == nullptr ||
        out_num_sccs == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices > 0 && out_scc_vertices == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_vertices + 1, 1, sizeof(int64_t)) ||
        num_vertices > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t u = 0; u < num_vertices; ++u) {
      if (offsets[u + 1] < offsets[u]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t nnz = offsets[num_vertices];
    if (!addressable(nnz, 1, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (nnz > 0 && neighbors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t k = 0; k < nnz; ++k) {
      if (neighbors[k] < 0 || static_cast<int64_t>(neighbors[k]) >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
    }
    tarjan_scc_impl(num_vertices, offsets, neighbors, out_scc_vertices, out_scc_offsets,
                    out_num_sccs);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dae_matching_and_scc(
    int64_t num_equations, int64_t num_variables, const int32_t* max_deriv_orders,
    const int64_t* eq_offsets, const int32_t* eq_vars, const int32_t* eq_orders,
    int32_t* out_eq_to_var, int32_t* out_var_to_eq, int32_t* out_scc_vertices,
    int64_t* out_scc_offsets, int64_t* out_num_sccs) {
  return guarded([&]() -> int32_t {
    if (num_equations < 0 || num_variables < 0 || eq_offsets == nullptr ||
        out_scc_offsets == nullptr || out_num_sccs == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_equations > 0 && out_eq_to_var == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_variables > 0 &&
        (max_deriv_orders == nullptr || out_var_to_eq == nullptr || out_scc_vertices == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_equations + 1, 1, sizeof(int64_t)) ||
        !addressable(num_variables + 1, 1, sizeof(int64_t)) ||
        num_equations > std::numeric_limits<int32_t>::max() ||
        num_variables > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (eq_offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t e = 0; e < num_equations; ++e) {
      if (eq_offsets[e + 1] < eq_offsets[e]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t nnz = eq_offsets[num_equations];
    if (!addressable(nnz, 1, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (nnz > 0 && (eq_vars == nullptr || eq_orders == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const auto neq = static_cast<std::size_t>(num_equations);
    const auto nvar = static_cast<std::size_t>(num_variables);

    bool any_positive_order = false;
    for (std::size_t v = 0; v < nvar; ++v) {
      if (max_deriv_orders[v] < 0) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (max_deriv_orders[v] > 0) {
        any_positive_order = true;
      }
    }

    // Coalesce each equation's incidence to unique variables sorted ascending,
    // keeping the maximum declared derivative order per (eq, var).
    std::vector<int64_t> full_offsets(neq + 1, 0);
    std::vector<int32_t> full_vars;
    std::vector<int32_t> full_max_ord;
    full_vars.reserve(static_cast<std::size_t>(nnz));
    full_max_ord.reserve(static_cast<std::size_t>(nnz));

    std::vector<std::pair<int32_t, int32_t>> row_buf;
    for (std::size_t eq = 0; eq < neq; ++eq) {
      row_buf.clear();
      for (int64_t p = eq_offsets[eq]; p < eq_offsets[eq + 1]; ++p) {
        const int32_t v = eq_vars[static_cast<std::size_t>(p)];
        const int32_t ord = eq_orders[static_cast<std::size_t>(p)];
        if (v < 0 || static_cast<int64_t>(v) >= num_variables || ord < 0) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
        row_buf.emplace_back(v, ord);
      }
      std::sort(row_buf.begin(), row_buf.end());
      for (const auto& [v, ord] : row_buf) {
        if (!full_vars.empty() && static_cast<int64_t>(full_vars.size()) > full_offsets[eq] &&
            full_vars.back() == v) {
          if (ord > full_max_ord.back()) {
            full_max_ord.back() = ord;
          }
        } else {
          full_vars.push_back(v);
          full_max_ord.push_back(ord);
        }
      }
      full_offsets[eq + 1] = static_cast<int64_t>(full_vars.size());
    }

    std::vector<int32_t> pair_left;
    std::vector<int32_t> pair_right;
    bool solved_matching = false;

    if (!any_positive_order) {
      (void)hopcroft_karp(neq, nvar, full_offsets, full_vars, pair_left, pair_right);
      solved_matching = true;
    } else {
      // First seek a zero-differentiation perfect matching on highest derivatives.
      std::vector<int64_t> high_offsets(neq + 1, 0);
      std::vector<int32_t> high_vars;
      high_vars.reserve(full_vars.size());
      for (std::size_t eq = 0; eq < neq; ++eq) {
        for (int64_t p = full_offsets[eq]; p < full_offsets[eq + 1]; ++p) {
          const int32_t v = full_vars[static_cast<std::size_t>(p)];
          if (full_max_ord[static_cast<std::size_t>(p)] ==
              max_deriv_orders[static_cast<std::size_t>(v)]) {
            high_vars.push_back(v);
          }
        }
        high_offsets[eq + 1] = static_cast<int64_t>(high_vars.size());
      }
      const int64_t high_matched =
          hopcroft_karp(neq, nvar, high_offsets, high_vars, pair_left, pair_right);
      if (high_matched == num_equations && high_matched == num_variables) {
        solved_matching = true;
      }
    }

    if (!solved_matching) {
      const int64_t card_matched =
          hopcroft_karp(neq, nvar, full_offsets, full_vars, pair_left, pair_right);
      if (card_matched == num_equations && card_matched == num_variables && neq > 0) {
        // Square, structurally nonsingular system requiring differentiation:
        // solve exact sparse minimum-weight perfect matching.
        std::vector<int64_t> edge_costs(full_vars.size(), 0);
        for (std::size_t p = 0; p < full_vars.size(); ++p) {
          const int32_t v = full_vars[p];
          const int64_t diff = static_cast<int64_t>(max_deriv_orders[static_cast<std::size_t>(v)]) -
                               static_cast<int64_t>(full_max_ord[p]);
          edge_costs[p] = (diff > 0) ? diff : 0;
        }
        std::vector<int32_t> w_row;
        std::vector<int32_t> w_col;
        if (!sparse_min_weight_perfect_matching(neq, full_offsets, full_vars, edge_costs, w_row,
                                                w_col)) {
          return PHX_COMPUTE_INTERNAL_ERROR;
        }
        pair_left = std::move(w_row);
        pair_right = std::move(w_col);
      }
    }

    if (neq > 0) {
      std::copy(pair_left.begin(), pair_left.end(), out_eq_to_var);
    }
    if (nvar > 0) {
      std::copy(pair_right.begin(), pair_right.end(), out_var_to_eq);
    }

    // Build directed variable dependency graph:
    // for each matched (eq, v), add edges v -> u for all u != v in eq's incidence.
    std::vector<int64_t> dep_offsets(nvar + 1, 0);
    std::vector<int32_t> dep_neighbors;
    dep_neighbors.reserve(full_vars.size());
    for (std::size_t v = 0; v < nvar; ++v) {
      const int32_t eq = pair_right[v];
      if (eq >= 0) {
        const auto eu = static_cast<std::size_t>(eq);
        for (int64_t p = full_offsets[eu]; p < full_offsets[eu + 1]; ++p) {
          const int32_t u = full_vars[static_cast<std::size_t>(p)];
          if (u != static_cast<int32_t>(v)) {
            dep_neighbors.push_back(u);
          }
        }
      }
      dep_offsets[v + 1] = static_cast<int64_t>(dep_neighbors.size());
    }

    tarjan_scc_impl(num_variables, dep_offsets.data(), dep_neighbors.data(), out_scc_vertices,
                    out_scc_offsets, out_num_sccs);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dist_partition_proposals(
    int64_t num_rows, int64_t part_count, const int64_t* offsets, const int64_t* entity_ids,
    const int32_t* labels, const int32_t* edge_labels, const int64_t* edge_weights,
    const int64_t* vertex_weights, const int64_t* loads, const int64_t* targets,
    const int64_t* capacities, const int64_t* protected_ids, int64_t* out_proposals,
    int64_t* out_target_offsets) {
  return guarded([&]() -> int32_t {
    if (num_rows < 0 || part_count <= 0 || offsets == nullptr || loads == nullptr ||
        targets == nullptr || capacities == nullptr || protected_ids == nullptr ||
        out_target_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_rows > 0 && (entity_ids == nullptr || labels == nullptr || vertex_weights == nullptr ||
                         out_proposals == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_rows + 1, 5, sizeof(int64_t)) ||
        !addressable(part_count + 1, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t r = 0; r < num_rows; ++r) {
      if (offsets[r + 1] < offsets[r]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t nnz = offsets[num_rows];
    if (nnz > 0 && edge_labels == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const auto nr = static_cast<std::size_t>(num_rows);
    const auto np = static_cast<std::size_t>(part_count);

    bool evacuating = false;
    for (std::size_t p = 0; p < np; ++p) {
      if (loads[p] > capacities[p]) {
        evacuating = true;
        break;
      }
    }

    struct Proposal {
      int64_t entity_id;
      int64_t source;
      int64_t target;
      int64_t weight;
      int64_t gain;
    };
    std::vector<Proposal> raw_proposals;
    raw_proposals.reserve(nr);
    std::vector<int64_t> target_counts(np, 0);

    std::vector<int64_t> support_val(np, 0);
    std::vector<int64_t> support_stamp(np, -1);

    for (std::size_t row = 0; row < nr; ++row) {
      const auto ri = static_cast<int64_t>(row);
      const int32_t src32 = labels[row];
      if (src32 < 0 || static_cast<int64_t>(src32) >= part_count) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const auto source = static_cast<std::size_t>(src32);
      const int64_t eid = entity_ids[row];

      if (evacuating && loads[source] <= capacities[source]) continue;
      if (protected_ids[source] == eid) continue;

      for (int64_t e = offsets[row]; e < offsets[row + 1]; ++e) {
        const int32_t owner32 = edge_labels[static_cast<std::size_t>(e)];
        if (owner32 < 0 || static_cast<int64_t>(owner32) >= part_count) {
          return PHX_COMPUTE_RANGE_ERROR;
        }
        const auto owner = static_cast<std::size_t>(owner32);
        const int64_t weight =
            (edge_weights != nullptr) ? edge_weights[static_cast<std::size_t>(e)] : 1;
        if (support_stamp[owner] != ri) {
          support_stamp[owner] = ri;
          support_val[owner] = weight;
        } else {
          support_val[owner] += weight;
        }
      }

      const int64_t source_support = (support_stamp[source] == ri) ? support_val[source] : 0;
      const int64_t source_den = std::max<int64_t>(targets[source], 1);

      bool has_best = false;
      int64_t best_gain = 0;
      std::size_t best_target = 0;

      for (std::size_t target = 0; target < np; ++target) {
        if (target == source || loads[target] >= capacities[target]) continue;
        const int64_t target_target = targets[target];
        if (target_target <= 0) continue;

        const int64_t target_support = (support_stamp[target] == ri) ? support_val[target] : 0;
        const int64_t gain = target_support - source_support;
        // balance_gain = loads[source]/source_den - loads[target]/target_target
        const int bal_cmp = cmp_ratio_i64(loads[source], source_den, loads[target], target_target);

        if (!evacuating && gain <= 0 && bal_cmp <= 0) continue;
        if (!evacuating && gain <= 0 && loads[target] >= target_target) continue;

        bool better = false;
        if (!has_best) {
          better = true;
        } else if (gain > best_gain) {
          better = true;
        } else if (gain == best_gain) {
          // Larger balance_gain <=> smaller target_ratio = loads[target] / target_target.
          // On exact tie, -target < -best_target since target > best_target, so keep best.
          if (cmp_ratio_i64(loads[target], target_target, loads[best_target],
                            targets[best_target]) < 0) {
            better = true;
          }
        }
        if (better) {
          has_best = true;
          best_gain = gain;
          best_target = target;
        }
      }

      if (has_best) {
        raw_proposals.push_back(Proposal{eid, static_cast<int64_t>(source),
                                         static_cast<int64_t>(best_target), vertex_weights[row],
                                         best_gain});
        ++target_counts[best_target];
      }
    }

    out_target_offsets[0] = 0;
    for (std::size_t p = 0; p < np; ++p) {
      out_target_offsets[p + 1] = out_target_offsets[p] + target_counts[p];
    }
    std::vector<int64_t> cursor(np);
    for (std::size_t p = 0; p < np; ++p)
      cursor[p] = out_target_offsets[p];

    for (const Proposal& prop : raw_proposals) {
      const auto dst = static_cast<std::size_t>(cursor[static_cast<std::size_t>(prop.target)]++);
      int64_t* out_row = out_proposals + dst * 5;
      out_row[0] = prop.entity_id;
      out_row[1] = prop.source;
      out_row[2] = prop.target;
      out_row[3] = prop.weight;
      out_row[4] = prop.gain;
    }

    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dist_unweighted_cut(
    int64_t num_rows, const int64_t* offsets, const int64_t* neighbors, const int64_t* entity_ids,
    const int32_t* labels, const int32_t* edge_labels, int64_t* out_local_cut) {
  return guarded([&]() -> int32_t {
    if (num_rows < 0 || offsets == nullptr || out_local_cut == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_rows > 0 && (entity_ids == nullptr || labels == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t r = 0; r < num_rows; ++r) {
      if (offsets[r + 1] < offsets[r]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t nnz = offsets[num_rows];
    if (nnz > 0 && (neighbors == nullptr || edge_labels == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    int64_t local_cut = 0;
    for (int64_t row = 0; row < num_rows; ++row) {
      const auto ru = static_cast<std::size_t>(row);
      const int64_t eid = entity_ids[ru];
      const int32_t lbl = labels[ru];
      for (int64_t e = offsets[ru]; e < offsets[ru + 1]; ++e) {
        const auto eu = static_cast<std::size_t>(e);
        if (eid < neighbors[eu] && lbl != edge_labels[eu]) {
          ++local_cut;
        }
      }
    }
    *out_local_cut = local_cut;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_wolff_cluster_step(
    int64_t num_variables, const int64_t* adj_offsets, const int32_t* adj_neighbors,
    const double* adj_couplings, const int32_t* state_in, double beta, uint32_t key_k0,
    uint32_t key_k1, uint32_t address_token, int32_t use_x64, int32_t* state_out) {
  return guarded([&]() -> int32_t {
    if (num_variables <= 0 || adj_offsets == nullptr || state_in == nullptr ||
        state_out == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(beta) || beta <= 0.0) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if (!addressable(num_variables + 1, 1, sizeof(int64_t)) ||
        num_variables > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (adj_offsets[0] != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    for (int64_t v = 0; v < num_variables; ++v) {
      if (adj_offsets[v + 1] < adj_offsets[v]) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }
    const int64_t nnz = adj_offsets[num_variables];
    if (nnz > 0 && (adj_neighbors == nullptr || adj_couplings == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int64_t e = 0; e < nnz; ++e) {
      const auto eu = static_cast<std::size_t>(e);
      if (adj_neighbors[eu] < 0 || static_cast<int64_t>(adj_neighbors[eu]) >= num_variables) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (!std::isfinite(adj_couplings[eu]) || adj_couplings[eu] < 0.0) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
    }

    const auto nv = static_cast<std::size_t>(num_variables);
    const ThreefryKey root_key{key_k0, key_k1};
    const int32_t seed = (use_x64 != 0)
                             ? static_cast<int32_t>(randint(root_key, 0u, 0, num_variables))
                             : randint_i32(root_key, 0u, 0, static_cast<int32_t>(num_variables));
    const ThreefryKey addr_key = fold_in(root_key, address_token);

    std::vector<uint8_t> in_cluster(nv, 0);
    std::vector<int32_t> pending;
    pending.reserve(nv);
    in_cluster[static_cast<std::size_t>(seed)] = 1;
    pending.push_back(seed);

    uint64_t counter = 0;
    std::size_t head = 0;
    while (head < pending.size()) {
      const int32_t source = pending[head++];
      const auto su = static_cast<std::size_t>(source);
      const int32_t source_spin = state_in[su];
      for (int64_t p = adj_offsets[su]; p < adj_offsets[su + 1]; ++p) {
        const auto pu = static_cast<std::size_t>(p);
        const int32_t target = adj_neighbors[pu];
        const auto tu = static_cast<std::size_t>(target);
        const double coupling = adj_couplings[pu];
        if (counter > std::numeric_limits<uint32_t>::max()) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
        const auto c32 = static_cast<uint32_t>(counter);
        ++counter;

        if (state_in[tu] == source_spin && in_cluster[tu] == 0) {
          const ThreefryKey subkey =
              fold_in(fold_in(fold_in(addr_key, c32), static_cast<uint32_t>(source)),
                      static_cast<uint32_t>(target));
          const double probability = 1.0 - std::exp(-2.0 * beta * coupling);
          const double draw = (use_x64 != 0) ? uniform_f64(subkey, 0u)
                                             : static_cast<double>(uniform_f32(subkey, 0u));
          if (draw < probability) {
            in_cluster[tu] = 1;
            pending.push_back(target);
          }
        }
      }
    }

    for (std::size_t v = 0; v < nv; ++v) {
      state_out[v] = (in_cluster[v] != 0) ? (1 - state_in[v]) : state_in[v];
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_shortest_path_field(
    int64_t num_vertices, int64_t num_edges, int64_t num_sources, const double* costs,
    const int32_t* sources, const double* offsets, const int32_t* edge_sources,
    const int32_t* edge_targets, const uint8_t* edge_valid, double* out_distance,
    int32_t* out_predecessor, int32_t* out_hops, int32_t* out_order, int32_t* out_root,
    int32_t* out_sweeps, int64_t* out_work) {
  return guarded([&]() -> int32_t {
    if (num_vertices <= 0 || num_edges < 0 || num_sources <= 0 || sources == nullptr ||
        offsets == nullptr || out_distance == nullptr || out_predecessor == nullptr ||
        out_hops == nullptr || out_order == nullptr || out_root == nullptr ||
        out_sweeps == nullptr || out_work == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_edges > 0 && (costs == nullptr || edge_sources == nullptr || edge_targets == nullptr ||
                          edge_valid == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_vertices + 1, 1, sizeof(int64_t)) ||
        !addressable(num_edges + 1, 1, sizeof(int64_t)) ||
        num_vertices > std::numeric_limits<int32_t>::max() ||
        num_edges > std::numeric_limits<int32_t>::max() ||
        num_sources > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto nv = static_cast<std::size_t>(num_vertices);
    const auto ne = static_cast<std::size_t>(num_edges);
    const auto ns = static_cast<std::size_t>(num_sources);

    double base = offsets[0];
    for (std::size_t s = 0; s < ns; ++s) {
      if (sources[s] < 0 || static_cast<int64_t>(sources[s]) >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (!std::isfinite(offsets[s])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
      if (offsets[s] < base) {
        base = offsets[s];
      }
    }

    // Validate valid edges and build forward adjacency CSR per vertex.
    std::vector<int64_t> deg(nv, 0);
    int64_t valid_edge_count = 0;
    for (std::size_t e = 0; e < ne; ++e) {
      if (edge_valid[e] == 0) continue;
      const int32_t u = edge_sources[e];
      const int32_t v = edge_targets[e];
      if (u < 0 || static_cast<int64_t>(u) >= num_vertices || v < 0 ||
          static_cast<int64_t>(v) >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const double c = costs[e];
      if (!std::isfinite(c)) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
      if (c < 0.0) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      ++deg[static_cast<std::size_t>(u)];
      ++valid_edge_count;
    }

    struct RawEdge {
      int32_t target;
      double cost;
    };
    std::vector<int64_t> adj_offsets(nv + 1, 0);
    for (std::size_t u = 0; u < nv; ++u) {
      adj_offsets[u + 1] = adj_offsets[u] + deg[u];
    }
    std::vector<int64_t> adj_cursor = adj_offsets;
    std::vector<RawEdge> raw_adj(static_cast<std::size_t>(valid_edge_count));
    for (std::size_t e = 0; e < ne; ++e) {
      if (edge_valid[e] == 0) continue;
      const auto u = static_cast<std::size_t>(edge_sources[e]);
      raw_adj[static_cast<std::size_t>(adj_cursor[u]++)] = RawEdge{edge_targets[e], costs[e]};
    }

    // Deduplicate parallel edges (u -> v) keeping the minimum cost.
    std::vector<int64_t> dedup_offsets(nv + 1, 0);
    std::vector<RawEdge> dedup_adj;
    dedup_adj.reserve(raw_adj.size());
    for (std::size_t u = 0; u < nv; ++u) {
      auto begin = raw_adj.begin() + static_cast<std::ptrdiff_t>(adj_offsets[u]);
      auto end = raw_adj.begin() + static_cast<std::ptrdiff_t>(adj_offsets[u + 1]);
      std::sort(begin, end, [](const RawEdge& a, const RawEdge& b) {
        if (a.target != b.target) return a.target < b.target;
        return a.cost < b.cost;
      });
      for (auto it = begin; it != end; ++it) {
        if (!dedup_adj.empty() && static_cast<int64_t>(dedup_adj.size()) > dedup_offsets[u] &&
            dedup_adj.back().target == it->target) {
          if (it->cost < dedup_adj.back().cost) {
            dedup_adj.back().cost = it->cost;
          }
        } else {
          dedup_adj.push_back(*it);
        }
      }
      dedup_offsets[u + 1] = static_cast<int64_t>(dedup_adj.size());
    }

    // Phase 1: Weighted multi-source Dijkstra in shifted nonnegative coordinates.
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> dist(nv, inf);
    struct HeapNode {
      double dist;
      int32_t vertex;
      bool operator>(const HeapNode& other) const noexcept {
        if (dist != other.dist) return dist > other.dist;
        return vertex > other.vertex;
      }
    };
    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> heap;
    for (std::size_t s = 0; s < ns; ++s) {
      const auto v = static_cast<std::size_t>(sources[s]);
      const double d0 = offsets[s] - base;
      if (d0 < dist[v]) {
        dist[v] = d0;
      }
    }
    for (std::size_t v = 0; v < nv; ++v) {
      if (std::isfinite(dist[v])) {
        heap.push(HeapNode{dist[v], static_cast<int32_t>(v)});
      }
    }

    while (!heap.empty()) {
      const HeapNode top = heap.top();
      heap.pop();
      const auto u = static_cast<std::size_t>(top.vertex);
      if (top.dist > dist[u]) continue;
      for (int64_t p = dedup_offsets[u]; p < dedup_offsets[u + 1]; ++p) {
        const RawEdge& edge = dedup_adj[static_cast<std::size_t>(p)];
        const auto v = static_cast<std::size_t>(edge.target);
        const double nd = top.dist + edge.cost;
        if (nd < dist[v]) {
          dist[v] = nd;
          heap.push(HeapNode{nd, edge.target});
        }
      }
    }

    for (std::size_t v = 0; v < nv; ++v) {
      out_distance[v] = std::isfinite(dist[v]) ? (dist[v] + base) : inf;
    }

    // Phase 2: Tight-subgraph linear-time BFS for minimum hop counts.
    // Check tightness in shifted nonnegative `dist` coordinates before adding `base`
    // so large positive/negative source offsets never cause catastrophic cancellation.
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    std::vector<uint8_t> is_root(ns, 0);
    std::fill(out_hops, out_hops + nv, -1);
    std::vector<int32_t> bfs_queue;
    bfs_queue.reserve(nv);

    for (std::size_t s = 0; s < ns; ++s) {
      const int32_t v32 = sources[s];
      const auto v = static_cast<std::size_t>(v32);
      const double shifted_offset = offsets[s] - base;
      if (std::isfinite(shifted_offset) && std::isfinite(dist[v])) {
        const double tol = 64.0 * kEps * std::max({1.0, shifted_offset, dist[v]});
        if (std::abs(shifted_offset - dist[v]) <= tol) {
          is_root[s] = 1;
          if (out_hops[v] == -1) {
            out_hops[v] = 0;
            bfs_queue.push_back(v32);
          }
        }
      }
    }

    std::vector<uint8_t> is_tight(ne, 0);
    std::vector<int64_t> tight_deg(nv, 0);
    int64_t tight_count = 0;
    for (std::size_t e = 0; e < ne; ++e) {
      if (edge_valid[e] == 0) continue;
      const auto u = static_cast<std::size_t>(edge_sources[e]);
      const auto v = static_cast<std::size_t>(edge_targets[e]);
      if (!std::isfinite(dist[u]) || !std::isfinite(dist[v])) continue;
      const double tol = 64.0 * kEps * std::max({1.0, dist[u], costs[e], dist[v]});
      if (std::abs(dist[u] + costs[e] - dist[v]) <= tol) {
        is_tight[e] = 1;
        ++tight_deg[u];
        ++tight_count;
      }
    }

    std::vector<int64_t> tight_offsets(nv + 1, 0);
    for (std::size_t u = 0; u < nv; ++u) {
      tight_offsets[u + 1] = tight_offsets[u] + tight_deg[u];
    }
    std::vector<int64_t> tight_cursor = tight_offsets;
    std::vector<int32_t> tight_targets(static_cast<std::size_t>(tight_count));
    for (std::size_t e = 0; e < ne; ++e) {
      if (is_tight[e] == 0) continue;
      const auto u = static_cast<std::size_t>(edge_sources[e]);
      tight_targets[static_cast<std::size_t>(tight_cursor[u]++)] = edge_targets[e];
    }

    std::size_t bfs_head = 0;
    while (bfs_head < bfs_queue.size()) {
      const auto u = static_cast<std::size_t>(bfs_queue[bfs_head++]);
      const int32_t next_hop = out_hops[u] + 1;
      for (int64_t p = tight_offsets[u]; p < tight_offsets[u + 1]; ++p) {
        const int32_t v32 = tight_targets[static_cast<std::size_t>(p)];
        const auto v = static_cast<std::size_t>(v32);
        if (out_hops[v] == -1) {
          out_hops[v] = next_hop;
          bfs_queue.push_back(v32);
        }
      }
    }

    // Phase 3: Deterministic smallest-edge-ID predecessor forest & smallest source root.
    std::fill(out_predecessor, out_predecessor + nv, -1);
    for (std::size_t e = 0; e < ne; ++e) {
      if (is_tight[e] == 0) continue;
      const auto u = static_cast<std::size_t>(edge_sources[e]);
      const auto v = static_cast<std::size_t>(edge_targets[e]);
      if (out_hops[u] >= 0 && out_hops[v] > 0 && out_hops[u] + 1 == out_hops[v]) {
        if (out_predecessor[v] == -1) {
          out_predecessor[v] = static_cast<int32_t>(e);
        }
      }
    }

    std::fill(out_root, out_root + nv, -1);
    for (std::size_t s = 0; s < ns; ++s) {
      if (is_root[s] == 0) continue;
      const auto v = static_cast<std::size_t>(sources[s]);
      if (out_hops[v] == 0 && out_root[v] == -1) {
        out_root[v] = static_cast<int32_t>(s);
      }
    }

    // Phase 4: Stable O(V) counting sort by (hops >= 0 ? hops : V).
    std::vector<int64_t> hop_counts(nv + 1, 0);
    for (std::size_t v = 0; v < nv; ++v) {
      const std::size_t bucket = (out_hops[v] >= 0) ? static_cast<std::size_t>(out_hops[v]) : nv;
      ++hop_counts[bucket];
    }
    std::vector<int64_t> hop_offsets(nv + 1, 0);
    for (std::size_t b = 0; b < nv; ++b) {
      hop_offsets[b + 1] = hop_offsets[b] + hop_counts[b];
    }
    for (std::size_t v = 0; v < nv; ++v) {
      const std::size_t bucket = (out_hops[v] >= 0) ? static_cast<std::size_t>(out_hops[v]) : nv;
      out_order[static_cast<std::size_t>(hop_offsets[bucket]++)] = static_cast<int32_t>(v);
    }

    *out_sweeps = 1;
    *out_work = valid_edge_count;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_spatial_query_pairs_create(
    int64_t num_source, int64_t num_target, int32_t dim, const double* source_points,
    const double* target_points, const double* periodic_box, int32_t has_radius, double radius,
    int64_t k, int32_t same_points, int32_t include_self, int64_t* out_num_pairs,
    phx_spatial_query_result** out_result) {
  return guarded([&]() -> int32_t {
    if (num_source < 0 || num_target < 0 || dim <= 0 || k < 0 || out_num_pairs == nullptr ||
        out_result == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_result = nullptr;
    *out_num_pairs = 0;
    if (num_source > 0 && source_points == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_target > 0 && target_points == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_source, dim, sizeof(double)) ||
        !addressable(num_target, dim, sizeof(double)) ||
        num_source > std::numeric_limits<int32_t>::max() ||
        num_target > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (has_radius != 0) {
      if (!std::isfinite(radius)) return PHX_COMPUTE_NONFINITE_INPUT;
      if (radius < 0.0) return PHX_COMPUTE_RANGE_ERROR;
    }

    const auto ns = static_cast<std::size_t>(num_source);
    const auto nt = static_cast<std::size_t>(num_target);
    const auto d_count = static_cast<std::size_t>(dim);

    if (periodic_box != nullptr) {
      for (std::size_t d = 0; d < d_count; ++d) {
        if (!std::isfinite(periodic_box[d])) return PHX_COMPUTE_NONFINITE_INPUT;
        if (periodic_box[d] <= 0.0) return PHX_COMPUTE_RANGE_ERROR;
      }
    }
    for (std::size_t i = 0; i < ns * d_count; ++i) {
      if (!std::isfinite(source_points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    for (std::size_t i = 0; i < nt * d_count; ++i) {
      if (!std::isfinite(target_points[i])) return PHX_COMPUTE_NONFINITE_INPUT;
    }

    auto result = std::make_unique<phx_spatial_query_result>();
    if (ns == 0 || nt == 0 || (has_radius == 0 && k == 0)) {
      *out_num_pairs = 0;
      *out_result = result.release();
      return PHX_COMPUTE_OK;
    }

    constexpr double kEps = std::numeric_limits<double>::epsilon();
    bool use_kdtree = (ns > 64 && d_count <= 16);
    if (use_kdtree && periodic_box != nullptr) {
      std::vector<double> max_abs_src(d_count, 0.0);
      for (std::size_t i = 0; i < ns; ++i) {
        for (std::size_t d = 0; d < d_count; ++d) {
          max_abs_src[d] = std::max(max_abs_src[d], std::abs(source_points[i * d_count + d]));
        }
      }
      for (std::size_t d = 0; d < d_count; ++d) {
        const double src_margin = 4.0 * kEps * max_abs_src[d] + 1.0e-12 * periodic_box[d];
        if (!std::isfinite(src_margin) || src_margin >= 0.5 * periodic_box[d]) {
          use_kdtree = false;
          break;
        }
      }
    }
    std::unique_ptr<SpatialKdTree> tree;
    if (use_kdtree) {
      tree = std::make_unique<SpatialKdTree>(ns, d_count, source_points, periodic_box);
    }

    const auto k_count = static_cast<std::size_t>(k);
    std::vector<int32_t> radius_hits;
    std::vector<KnnEntry> knn_hits;
    std::vector<double> wrapped_target(d_count, 0.0);
    std::vector<double> wrap_margin(d_count, 0.0);

    for (std::size_t t = 0; t < nt; ++t) {
      const auto t32 = static_cast<int32_t>(t);
      const int32_t exclude_idx = (same_points != 0 && include_self == 0) ? t32 : -1;
      const double* target_pt = target_points + t * d_count;

      bool target_use_kdtree = use_kdtree;
      if (target_use_kdtree) {
        if (periodic_box == nullptr) {
          std::copy(target_pt, target_pt + d_count, wrapped_target.begin());
        } else {
          for (std::size_t d = 0; d < d_count; ++d) {
            const double box = periodic_box[d];
            const double margin_d =
                4.0 * kEps * (tree->max_abs_source(d) + std::abs(target_pt[d])) + 1.0e-12 * box;
            if (!std::isfinite(margin_d) || margin_d >= 0.5 * box) {
              target_use_kdtree = false;
              break;
            }
            wrap_margin[d] = margin_d;
            double w = target_pt[d] - box * std::floor(target_pt[d] / box);
            if (w < 0.0) w = 0.0;
            if (w >= box) w = 0.0;
            wrapped_target[d] = w;
          }
        }
      }

      if (target_use_kdtree) {
        const double* margin_ptr = periodic_box == nullptr ? nullptr : wrap_margin.data();
        if (has_radius != 0) {
          tree->query_radius(target_pt, wrapped_target.data(), margin_ptr, radius, exclude_idx,
                             radius_hits);
          for (const int32_t s_idx : radius_hits) {
            result->sources.push_back(s_idx);
            result->targets.push_back(t32);
          }
        }
        if (k_count > 0) {
          tree->query_knn(target_pt, wrapped_target.data(), margin_ptr, k_count, exclude_idx,
                          knn_hits);
          for (const KnnEntry& entry : knn_hits) {
            result->sources.push_back(entry.source_index);
            result->targets.push_back(t32);
          }
        }
      } else {
        knn_hits.clear();
        for (std::size_t s = 0; s < ns; ++s) {
          const auto s32 = static_cast<int32_t>(s);
          if (s32 == exclude_idx) continue;
          const double dist =
              exact_distance(target_pt, source_points + s * d_count, periodic_box, d_count);
          if (has_radius != 0 && dist <= radius) {
            result->sources.push_back(s32);
            result->targets.push_back(t32);
          }
          if (k_count > 0) {
            const KnnEntry entry{dist, s32};
            if (knn_hits.size() < k_count) {
              knn_hits.push_back(entry);
              std::push_heap(knn_hits.begin(), knn_hits.end());
            } else if (entry < knn_hits.front()) {
              std::pop_heap(knn_hits.begin(), knn_hits.end());
              knn_hits.back() = entry;
              std::push_heap(knn_hits.begin(), knn_hits.end());
            }
          }
        }
        if (k_count > 0) {
          std::sort(knn_hits.begin(), knn_hits.end());
          for (const KnnEntry& entry : knn_hits) {
            result->sources.push_back(entry.source_index);
            result->targets.push_back(t32);
          }
        }
      }
    }

    *out_num_pairs = static_cast<int64_t>(result->sources.size());
    *out_result = result.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_spatial_query_pairs_copy(const phx_spatial_query_result* result,
                                                             int32_t* out_sources,
                                                             int32_t* out_targets) {
  return guarded([&]() -> int32_t {
    if (result == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!result->sources.empty() && (out_sources == nullptr || out_targets == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!result->sources.empty()) {
      std::copy(result->sources.begin(), result->sources.end(), out_sources);
      std::copy(result->targets.begin(), result->targets.end(), out_targets);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_spatial_query_pairs_destroy(phx_spatial_query_result* result) {
  delete result;
}

}  // extern "C"
