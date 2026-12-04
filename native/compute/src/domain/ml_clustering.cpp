//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.2: O(N^2) NN-chain / exact agglomerative clustering,
// KD-tree + Union-Find DBSCAN / connectivity clustering, and exact concrete
// host kNN top-k & radius-sum queries.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "phx_domain_cpu.h"

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::guarded;

bool addressable3(int64_t a, int64_t b, int64_t c, std::size_t item_bytes) noexcept {
  if (a < 0 || b < 0 || c < 0 || item_bytes == 0) return false;
  if (a == 0 || b == 0 || c == 0) return true;
  std::size_t ab = 0;
  if (!checked_mul_size(static_cast<std::size_t>(a), static_cast<std::size_t>(b), ab)) {
    return false;
  }
  if (ab > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) return false;
  return addressable(static_cast<int64_t>(ab), c, item_bytes);
}

// Strict total order on (distance, index) placing NaN deterministically after +Inf.
bool dist_index_less(const std::pair<double, int32_t>& a,
                     const std::pair<double, int32_t>& b) noexcept {
  const bool a_nan = std::isnan(a.first);
  const bool b_nan = std::isnan(b.first);
  if (a_nan != b_nan) return !a_nan;
  if (!a_nan && a.first != b.first) return a.first < b.first;
  return a.second < b.second;
}

// ============================================================================
// Balanced KD-tree for real Euclidean / Squared-Euclidean / Manhattan queries
// ============================================================================

struct KdNode {
  int32_t split_dim = -1;  // -1 => leaf
  double split_val = 0.0;
  int32_t left = -1;
  int32_t right = -1;
  int32_t begin = 0;  // range in `order`
  int32_t end = 0;
  std::size_t bbox_offset = 0;  // offset into bbox_min / bbox_max (size = dim)
};

class KdTree {
 public:
  void build(const double* points, const std::vector<int32_t>& active_indices, std::size_t dim) {
    points_ = points;
    dim_ = dim;
    order_ = active_indices;
    nodes_.clear();
    bbox_min_.clear();
    bbox_max_.clear();
    if (order_.empty()) return;
    nodes_.reserve(order_.size() / 8 + 4);
    build_node(0, static_cast<int32_t>(order_.size()));
  }

  // Find all points in the tree with Euclidean distance <= radius from query.
  template <class Callback>
  void radius_query_euclidean(const double* query, double radius, Callback&& cb) const {
    if (nodes_.empty()) return;
    std::vector<int32_t> stack;
    stack.reserve(64);
    stack.push_back(0);
    while (!stack.empty()) {
      const int32_t nid = stack.back();
      stack.pop_back();
      const KdNode& node = nodes_[static_cast<std::size_t>(nid)];
      if (std::sqrt(bbox_dist_sq(node, query)) > radius) continue;
      if (node.split_dim < 0) {
        for (int32_t pos = node.begin; pos < node.end; ++pos) {
          const int32_t idx = order_[static_cast<std::size_t>(pos)];
          const double* pt = points_ + static_cast<std::size_t>(idx) * dim_;
          double d2 = 0.0;
          for (std::size_t d = 0; d < dim_; ++d) {
            const double diff = query[d] - pt[d];
            d2 += diff * diff;
          }
          const double dist = std::sqrt(d2);
          if (dist <= radius) {
            cb(idx, dist);
          }
        }
      } else {
        stack.push_back(node.right);
        stack.push_back(node.left);
      }
    }
  }

  // Exact radius query for metric in {EUCLIDEAN, SQUARED_EUCLIDEAN, MANHATTAN}.
  template <class Callback>
  void radius_query_metric(const double* query, double radius, int32_t metric,
                           Callback&& cb) const {
    if (nodes_.empty()) return;
    std::vector<int32_t> stack;
    stack.reserve(64);
    stack.push_back(0);
    while (!stack.empty()) {
      const int32_t nid = stack.back();
      stack.pop_back();
      const KdNode& node = nodes_[static_cast<std::size_t>(nid)];
      if (bbox_dist(node, query, metric) > radius) continue;
      if (node.split_dim < 0) {
        for (int32_t pos = node.begin; pos < node.end; ++pos) {
          const int32_t idx = order_[static_cast<std::size_t>(pos)];
          const double d =
              point_dist(query, points_ + static_cast<std::size_t>(idx) * dim_, metric);
          if (d <= radius) {
            cb(idx, d);
          }
        }
      } else {
        stack.push_back(node.right);
        stack.push_back(node.left);
      }
    }
  }

  // Exact top-k query with lexicographic (distance, support_index) tie-breaking.
  void top_k_query(const double* query, int32_t k, int32_t metric,
                   std::vector<std::pair<double, int32_t>>& heap) const {
    heap.clear();
    if (nodes_.empty() || k <= 0) return;
    const std::size_t ku = static_cast<std::size_t>(k);

    struct Frame {
      int32_t nid;
      double lower_bound;
    };
    std::vector<Frame> stack;
    stack.reserve(64);
    stack.push_back({0, bbox_dist(nodes_[0], query, metric)});

    while (!stack.empty()) {
      const Frame frame = stack.back();
      stack.pop_back();
      if (heap.size() == ku && frame.lower_bound > heap.front().first) {
        continue;
      }
      const KdNode& node = nodes_[static_cast<std::size_t>(frame.nid)];
      if (node.split_dim < 0) {
        for (int32_t pos = node.begin; pos < node.end; ++pos) {
          const int32_t idx = order_[static_cast<std::size_t>(pos)];
          const double d =
              point_dist(query, points_ + static_cast<std::size_t>(idx) * dim_, metric);
          const std::pair<double, int32_t> cand{d, idx};
          if (heap.size() < ku) {
            heap.push_back(cand);
            std::push_heap(heap.begin(), heap.end(), dist_index_less);
          } else if (dist_index_less(cand, heap.front())) {
            std::pop_heap(heap.begin(), heap.end(), dist_index_less);
            heap.back() = cand;
            std::push_heap(heap.begin(), heap.end(), dist_index_less);
          }
        }
      } else {
        const double dl = bbox_dist(nodes_[static_cast<std::size_t>(node.left)], query, metric);
        const double dr = bbox_dist(nodes_[static_cast<std::size_t>(node.right)], query, metric);
        // Push farther child first so nearer child is popped first.
        if (dl <= dr) {
          if (heap.size() < ku || dr <= heap.front().first) stack.push_back({node.right, dr});
          if (heap.size() < ku || dl <= heap.front().first) stack.push_back({node.left, dl});
        } else {
          if (heap.size() < ku || dl <= heap.front().first) stack.push_back({node.left, dl});
          if (heap.size() < ku || dr <= heap.front().first) stack.push_back({node.right, dr});
        }
      }
    }
    std::sort(heap.begin(), heap.end(), dist_index_less);
  }

 private:
  static constexpr int32_t kLeafSize = 16;

  int32_t build_node(int32_t begin, int32_t end) {
    const int32_t nid = static_cast<int32_t>(nodes_.size());
    nodes_.emplace_back();
    const std::size_t b_off = bbox_min_.size();
    bbox_min_.resize(b_off + dim_, std::numeric_limits<double>::infinity());
    bbox_max_.resize(b_off + dim_, -std::numeric_limits<double>::infinity());

    for (int32_t pos = begin; pos < end; ++pos) {
      const double* pt =
          points_ + static_cast<std::size_t>(order_[static_cast<std::size_t>(pos)]) * dim_;
      for (std::size_t d = 0; d < dim_; ++d) {
        if (pt[d] < bbox_min_[b_off + d]) bbox_min_[b_off + d] = pt[d];
        if (pt[d] > bbox_max_[b_off + d]) bbox_max_[b_off + d] = pt[d];
      }
    }

    nodes_[static_cast<std::size_t>(nid)].begin = begin;
    nodes_[static_cast<std::size_t>(nid)].end = end;
    nodes_[static_cast<std::size_t>(nid)].bbox_offset = b_off;

    if (end - begin <= kLeafSize) {
      nodes_[static_cast<std::size_t>(nid)].split_dim = -1;
      return nid;
    }

    std::size_t best_dim = 0;
    double best_span = -1.0;
    for (std::size_t d = 0; d < dim_; ++d) {
      const double span = bbox_max_[b_off + d] - bbox_min_[b_off + d];
      if (span > best_span) {
        best_span = span;
        best_dim = d;
      }
    }
    if (!(best_span > 0.0)) {
      nodes_[static_cast<std::size_t>(nid)].split_dim = -1;
      return nid;
    }

    const int32_t mid = begin + (end - begin) / 2;
    std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                     [&](int32_t a, int32_t b) {
                       const double va = points_[static_cast<std::size_t>(a) * dim_ + best_dim];
                       const double vb = points_[static_cast<std::size_t>(b) * dim_ + best_dim];
                       if (va != vb) return va < vb;
                       return a < b;
                     });
    const double split_val =
        points_[static_cast<std::size_t>(order_[static_cast<std::size_t>(mid)]) * dim_ + best_dim];
    const int32_t left = build_node(begin, mid);
    const int32_t right = build_node(mid, end);
    auto& node = nodes_[static_cast<std::size_t>(nid)];
    node.split_dim = static_cast<int32_t>(best_dim);
    node.split_val = split_val;
    node.left = left;
    node.right = right;
    return nid;
  }

  double bbox_dist_sq(const KdNode& node, const double* query) const noexcept {
    double d2 = 0.0;
    const std::size_t off = node.bbox_offset;
    for (std::size_t d = 0; d < dim_; ++d) {
      double diff = 0.0;
      if (query[d] < bbox_min_[off + d]) {
        diff = bbox_min_[off + d] - query[d];
      } else if (query[d] > bbox_max_[off + d]) {
        diff = query[d] - bbox_max_[off + d];
      }
      d2 += diff * diff;
    }
    return d2;
  }

  double bbox_dist(const KdNode& node, const double* query, int32_t metric) const noexcept {
    if (metric == PHX_ML_METRIC_MANHATTAN) {
      double s = 0.0;
      const std::size_t off = node.bbox_offset;
      for (std::size_t d = 0; d < dim_; ++d) {
        if (query[d] < bbox_min_[off + d]) {
          s += bbox_min_[off + d] - query[d];
        } else if (query[d] > bbox_max_[off + d]) {
          s += query[d] - bbox_max_[off + d];
        }
      }
      return s;
    }
    const double d2 = bbox_dist_sq(node, query);
    return (metric == PHX_ML_METRIC_SQUARED_EUCLIDEAN) ? d2 : std::sqrt(d2);
  }

  double point_dist(const double* a, const double* b, int32_t metric) const noexcept {
    if (metric == PHX_ML_METRIC_MANHATTAN) {
      double s = 0.0;
      for (std::size_t d = 0; d < dim_; ++d)
        s += std::abs(a[d] - b[d]);
      return s;
    }
    double d2 = 0.0;
    for (std::size_t d = 0; d < dim_; ++d) {
      const double diff = a[d] - b[d];
      d2 += diff * diff;
    }
    return (metric == PHX_ML_METRIC_SQUARED_EUCLIDEAN) ? d2 : std::sqrt(d2);
  }

  const double* points_ = nullptr;
  std::size_t dim_ = 0;
  std::vector<int32_t> order_;
  std::vector<KdNode> nodes_;
  std::vector<double> bbox_min_;
  std::vector<double> bbox_max_;
};

// ============================================================================
// Pairwise distance helper (real or complex, all 4 metrics)
// ============================================================================

double pair_distance(const double* a_r, const double* a_i, const double* b_r, const double* b_i,
                     std::size_t dim, bool is_complex, int32_t metric, double norm_a,
                     double norm_b) noexcept {
  if (metric == PHX_ML_METRIC_MANHATTAN) {
    double s = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double dr = a_r[d] - b_r[d];
      if (is_complex) {
        s += std::hypot(dr, a_i[d] - b_i[d]);
      } else {
        s += std::abs(dr);
      }
    }
    return s;
  }
  if (metric == PHX_ML_METRIC_COSINE) {
    double dot = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      dot += a_r[d] * b_r[d];
      if (is_complex) {
        dot += a_i[d] * b_i[d];
      }
    }
    const double den = norm_a * norm_b;
    const double sim = (den > 0.0) ? (dot / den) : 0.0;
    const double dist = 1.0 - sim;
    return (dist < 0.0) ? 0.0 : dist;
  }
  double d2 = 0.0;
  for (std::size_t d = 0; d < dim; ++d) {
    const double dr = a_r[d] - b_r[d];
    d2 += dr * dr;
    if (is_complex) {
      const double di = a_i[d] - b_i[d];
      d2 += di * di;
    }
  }
  if (d2 < 0.0) d2 = 0.0;
  return (metric == PHX_ML_METRIC_SQUARED_EUCLIDEAN) ? d2 : std::sqrt(d2);
}

double vec_norm(const double* r, const double* im, std::size_t dim, bool is_complex) noexcept {
  double s = 0.0;
  for (std::size_t d = 0; d < dim; ++d) {
    s += r[d] * r[d];
    if (is_complex) s += im[d] * im[d];
  }
  return std::sqrt(s);
}

// ============================================================================
// Agglomerative clustering (NN-chain for Ward/Avg/Complete/Single + exact Centroid)
// ============================================================================

struct MergeEdge {
  double dist;
  int32_t left;
  int32_t right;
};

int32_t agglomerative_one(std::size_t n, std::size_t p, bool is_complex, double tiny,
                          int32_t cluster_count, int32_t linkage, const double* x_r,
                          const double* x_i, const double* w, double* out_centers_r,
                          double* out_centers_i, double* out_mass, int32_t* out_labels,
                          int32_t* out_final_count) {
  // Validate finiteness of all coordinates and weights before any arithmetic.
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(w[i])) return PHX_COMPUTE_NONFINITE_INPUT;
  }
  const std::size_t np = n * p;
  for (std::size_t idx = 0; idx < np; ++idx) {
    if (!std::isfinite(x_r[idx])) return PHX_COMPUTE_NONFINITE_INPUT;
    if (is_complex && !std::isfinite(x_i[idx])) return PHX_COMPUTE_NONFINITE_INPUT;
  }

  // Collect active indices (w > 0) and determine exact power-of-2 scaling if extreme.
  std::vector<int32_t> active_orig;
  active_orig.reserve(n);
  double max_abs_x = 0.0;
  double max_w = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (w[i] > 0.0) {
      active_orig.push_back(static_cast<int32_t>(i));
      if (w[i] > max_w) max_w = w[i];
      for (std::size_t d = 0; d < p; ++d) {
        const double ar = std::abs(x_r[i * p + d]);
        if (ar > max_abs_x) max_abs_x = ar;
        if (is_complex) {
          const double ai = std::abs(x_i[i * p + d]);
          if (ai > max_abs_x) max_abs_x = ai;
        }
      }
    }
  }
  const std::size_t m = active_orig.size();

  double x_scale = 1.0;
  double inv_x_scale = 1.0;
  if (max_abs_x > 1.0e100 || (max_abs_x > 0.0 && max_abs_x < 1.0e-100)) {
    const int exp = std::clamp(std::ilogb(max_abs_x), -1022, 1022);
    x_scale = std::ldexp(1.0, exp);
    inv_x_scale = std::ldexp(1.0, -exp);
  }
  double inv_w_scale = 1.0;
  if (max_w > 1.0e100 || (max_w > 0.0 && max_w < 1.0e-100)) {
    const int exp = std::clamp(std::ilogb(max_w), -1022, 1022);
    inv_w_scale = std::ldexp(1.0, -exp);
  }
  const double scaled_tiny = std::max(tiny * inv_w_scale, std::numeric_limits<double>::min());

  // Initialize centers & masses for all samples (matching _agglomerate_one).
  std::vector<double> centers_r(x_r, x_r + np);
  std::vector<double> centers_i;
  if (is_complex) centers_i.assign(x_i, x_i + np);
  std::vector<double> mass(w, w + n);
  std::vector<uint8_t> is_active(n, 0);
  for (int32_t idx : active_orig)
    is_active[static_cast<std::size_t>(idx)] = 1;
  std::vector<int32_t> roots(n);
  std::iota(roots.begin(), roots.end(), 0);

  auto sq_dist_scaled = [&](std::size_t i, std::size_t j) noexcept {
    double s = 0.0;
    const double* ar = centers_r.data() + i * p;
    const double* br = centers_r.data() + j * p;
    for (std::size_t d = 0; d < p; ++d) {
      const double dr = (ar[d] - br[d]) * inv_x_scale;
      s += dr * dr;
    }
    if (is_complex) {
      const double* ai = centers_i.data() + i * p;
      const double* bi = centers_i.data() + j * p;
      for (std::size_t d = 0; d < p; ++d) {
        const double di = (ai[d] - bi[d]) * inv_x_scale;
        s += di * di;
      }
    }
    return s;
  };

  auto euclid_dist_scaled = [&](std::size_t i, std::size_t j) noexcept {
    const double s = sq_dist_scaled(i, j);
    return std::sqrt(s > 0.0 ? s : 0.0);
  };

  if (m > static_cast<std::size_t>(cluster_count)) {
    const std::size_t merges_needed = m - static_cast<std::size_t>(cluster_count);

    if (linkage == PHX_ML_LINKAGE_CENTROID) {
      // Exact O(m^2) maintained nearest-neighbor table with exact lexicographic ties.
      std::vector<int32_t> nn_idx(m, -1);
      std::vector<double> nn_dist(m, std::numeric_limits<double>::infinity());
      std::vector<uint8_t> alive(m, 1);

      auto recompute_nn = [&](std::size_t a) {
        double best_d = std::numeric_limits<double>::infinity();
        int32_t best_b = -1;
        const std::size_t oa = static_cast<std::size_t>(active_orig[a]);
        for (std::size_t b = a + 1; b < m; ++b) {
          if (!alive[b]) continue;
          const double d = sq_dist_scaled(oa, static_cast<std::size_t>(active_orig[b]));
          if (best_b < 0 || d < best_d) {
            best_d = d;
            best_b = static_cast<int32_t>(b);
          }
        }
        nn_dist[a] = best_d;
        nn_idx[a] = best_b;
      };

      for (std::size_t a = 0; a < m; ++a)
        recompute_nn(a);

      for (std::size_t step = 0; step < merges_needed; ++step) {
        double best_d = std::numeric_limits<double>::infinity();
        std::size_t best_a = 0;
        std::size_t best_b = 0;
        bool found = false;
        for (std::size_t a = 0; a < m; ++a) {
          if (!alive[a] || nn_idx[a] < 0) continue;
          if (!found || nn_dist[a] < best_d) {
            found = true;
            best_d = nn_dist[a];
            best_a = a;
            best_b = static_cast<std::size_t>(nn_idx[a]);
          }
        }
        if (!found || best_a == best_b) {
          return PHX_COMPUTE_INTERNAL_ERROR;
        }
        const int32_t left = active_orig[best_a];
        const int32_t right = active_orig[best_b];
        const std::size_t lu = static_cast<std::size_t>(left);
        const std::size_t ru = static_cast<std::size_t>(right);
        const double total = mass[lu] + mass[ru];
        const double ml_s = mass[lu] * inv_w_scale;
        const double mr_s = mass[ru] * inv_w_scale;
        const double denom_s = std::max(ml_s + mr_s, scaled_tiny);
        for (std::size_t d = 0; d < p; ++d) {
          centers_r[lu * p + d] = ((ml_s * (centers_r[lu * p + d] * inv_x_scale) +
                                    mr_s * (centers_r[ru * p + d] * inv_x_scale)) /
                                   denom_s) *
                                  x_scale;
          if (is_complex) {
            centers_i[lu * p + d] = ((ml_s * (centers_i[lu * p + d] * inv_x_scale) +
                                      mr_s * (centers_i[ru * p + d] * inv_x_scale)) /
                                     denom_s) *
                                    x_scale;
          }
        }
        mass[lu] = total;
        mass[ru] = 0.0;
        is_active[ru] = 0;
        alive[best_b] = 0;
        for (std::size_t i = 0; i < n; ++i) {
          if (roots[i] == right) roots[i] = left;
        }
        recompute_nn(best_a);
        for (std::size_t a = 0; a < best_a; ++a) {
          if (!alive[a]) continue;
          if (nn_idx[a] == static_cast<int32_t>(best_a) ||
              nn_idx[a] == static_cast<int32_t>(best_b)) {
            recompute_nn(a);
          } else {
            const double d = sq_dist_scaled(static_cast<std::size_t>(active_orig[a]), lu);
            if (nn_idx[a] < 0 || d < nn_dist[a] ||
                (d == nn_dist[a] && static_cast<int32_t>(best_a) < nn_idx[a])) {
              nn_dist[a] = d;
              nn_idx[a] = static_cast<int32_t>(best_a);
            }
          }
        }
        for (std::size_t a = best_a + 1; a < best_b; ++a) {
          if (!alive[a]) continue;
          if (nn_idx[a] == static_cast<int32_t>(best_b)) {
            recompute_nn(a);
          }
        }
      }
    } else {
      // O(m^2) NN-chain algorithm for reducible linkages:
      // WARD (squared Ward cost), AVERAGE / COMPLETE / SINGLE (unsquared Euclidean).
      std::size_t mm = 0;
      if (!checked_mul_size(m, m, mm)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      std::vector<double> dist_mat(mm, 0.0);
      std::vector<double> c_mass(m, 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        c_mass[i] = w[active_orig[i]] * inv_w_scale;
      }
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t oi = static_cast<std::size_t>(active_orig[i]);
        for (std::size_t j = i + 1; j < m; ++j) {
          const std::size_t oj = static_cast<std::size_t>(active_orig[j]);
          double d = 0.0;
          if (linkage == PHX_ML_LINKAGE_WARD) {
            d = sq_dist_scaled(oi, oj) * (c_mass[i] * c_mass[j]) /
                std::max(c_mass[i] + c_mass[j], scaled_tiny);
          } else {
            d = euclid_dist_scaled(oi, oj);
          }
          dist_mat[i * m + j] = d;
          dist_mat[j * m + i] = d;
        }
      }

      std::vector<uint8_t> alive(m, 1);
      std::vector<double> height(m, 0.0);
      std::vector<int32_t> chain;
      chain.reserve(m);
      std::vector<MergeEdge> merges;
      merges.reserve(m - 1);

      while (merges.size() < m - 1) {
        if (chain.empty()) {
          for (std::size_t i = 0; i < m; ++i) {
            if (alive[i]) {
              chain.push_back(static_cast<int32_t>(i));
              break;
            }
          }
        }
        const int32_t cur = chain.back();
        const int32_t prev = (chain.size() >= 2) ? chain[chain.size() - 2] : -1;
        double best_d = std::numeric_limits<double>::infinity();
        int32_t best_nb = -1;
        // Prefer smallest cluster index on exact distance ties; guarantee a valid distinct alive
        // nb.
        for (std::size_t j = 0; j < m; ++j) {
          if (!alive[j] || static_cast<int32_t>(j) == cur) continue;
          const double d = dist_mat[static_cast<std::size_t>(cur) * m + j];
          if (best_nb < 0 || d < best_d) {
            best_d = d;
            best_nb = static_cast<int32_t>(j);
          }
        }
        if (best_nb < 0) {
          return PHX_COMPUTE_INTERNAL_ERROR;
        }
        // Check if prev is tied at best_d (reciprocal nearest neighbor).
        if (prev >= 0 &&
            dist_mat[static_cast<std::size_t>(cur) * m + static_cast<std::size_t>(prev)] ==
                best_d) {
          best_nb = prev;
        }
        if (prev >= 0 && best_nb == prev) {
          chain.pop_back();
          chain.pop_back();
          const int32_t a = std::min(cur, prev);
          const int32_t b = std::max(cur, prev);
          const std::size_t au = static_cast<std::size_t>(a);
          const std::size_t bu = static_cast<std::size_t>(b);
          // Mullner monotonicity clamping prevents 1-ULP rounding from inverting dendrogram order.
          const double merge_dist = std::max(best_d, std::max(height[au], height[bu]));
          merges.push_back({merge_dist, a, b});
          height[au] = merge_dist;
          const double ma = c_mass[au];
          const double mb = c_mass[bu];
          const double mab = ma + mb;
          const double dab = dist_mat[au * m + bu];
          alive[bu] = 0;
          c_mass[au] = mab;
          for (std::size_t k = 0; k < m; ++k) {
            if (!alive[k] || k == au) continue;
            const double dak = dist_mat[au * m + k];
            const double dbk = dist_mat[bu * m + k];
            double nd = 0.0;
            if (linkage == PHX_ML_LINKAGE_WARD) {
              const double mk = c_mass[k];
              nd = ((ma + mk) * dak + (mb + mk) * dbk - mk * dab) / std::max(mab + mk, scaled_tiny);
              if (!std::isfinite(nd)) {
                nd = std::numeric_limits<double>::infinity();
              } else if (nd < 0.0) {
                nd = 0.0;
              }
            } else if (linkage == PHX_ML_LINKAGE_AVERAGE) {
              nd = (ma * dak + mb * dbk) / std::max(mab, scaled_tiny);
            } else if (linkage == PHX_ML_LINKAGE_COMPLETE) {
              nd = std::max(dak, dbk);
            } else {
              nd = std::min(dak, dbk);
            }
            dist_mat[au * m + k] = nd;
            dist_mat[k * m + au] = nd;
          }
        } else {
          chain.push_back(best_nb);
        }
      }

      // Sort dendrogram edges stably by merge height (reducible + Mullner clamped => monotone).
      std::stable_sort(merges.begin(), merges.end(),
                       [](const MergeEdge& x, const MergeEdge& y) { return x.dist < y.dist; });

      // Replay first `merges_needed` merges on original indices.
      std::vector<int32_t> parent(m);
      std::iota(parent.begin(), parent.end(), 0);
      auto find_root = [&](int32_t u) {
        while (parent[static_cast<std::size_t>(u)] != u) {
          parent[static_cast<std::size_t>(u)] =
              parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(u)])];
          u = parent[static_cast<std::size_t>(u)];
        }
        return u;
      };
      for (std::size_t step = 0; step < merges_needed; ++step) {
        const int32_t ra = find_root(merges[step].left);
        const int32_t rb = find_root(merges[step].right);
        const int32_t lo = std::min(ra, rb);
        const int32_t hi = std::max(ra, rb);
        parent[static_cast<std::size_t>(hi)] = lo;
      }

      // Recompute exact roots, active flags, cluster masses, and weighted centroids.
      std::fill(is_active.begin(), is_active.end(), uint8_t{0});
      std::fill(mass.begin(), mass.end(), 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        const int32_t r_local = find_root(static_cast<int32_t>(i));
        const int32_t r_orig = active_orig[static_cast<std::size_t>(r_local)];
        const int32_t i_orig = active_orig[i];
        roots[static_cast<std::size_t>(i_orig)] = r_orig;
        is_active[static_cast<std::size_t>(r_orig)] = 1;
      }
      // Accumulate weighted sums into active root slots (scaled to avoid overflow).
      std::vector<double> sum_r(np, 0.0);
      std::vector<double> sum_i;
      if (is_complex) sum_i.assign(np, 0.0);
      std::vector<double> mass_scaled(n, 0.0);
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t i_orig = static_cast<std::size_t>(active_orig[i]);
        const std::size_t r_orig = static_cast<std::size_t>(roots[i_orig]);
        const double wi = w[i_orig];
        const double wi_s = wi * inv_w_scale;
        mass[r_orig] += wi;
        mass_scaled[r_orig] += wi_s;
        for (std::size_t d = 0; d < p; ++d) {
          sum_r[r_orig * p + d] += wi_s * (x_r[i_orig * p + d] * inv_x_scale);
          if (is_complex) sum_i[r_orig * p + d] += wi_s * (x_i[i_orig * p + d] * inv_x_scale);
        }
      }
      for (std::size_t i = 0; i < n; ++i) {
        if (is_active[i]) {
          const double denom_s = std::max(mass_scaled[i], scaled_tiny);
          for (std::size_t d = 0; d < p; ++d) {
            centers_r[i * p + d] = (sum_r[i * p + d] / denom_s) * x_scale;
            if (is_complex) centers_i[i * p + d] = (sum_i[i * p + d] / denom_s) * x_scale;
          }
        }
      }
    }
  }

  // Build active_indices matching argsort(where(active, arange(n), n),
  // stable=True)[:cluster_count].
  std::vector<int32_t> active_indices;
  active_indices.reserve(static_cast<std::size_t>(cluster_count));
  int32_t active_total = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (is_active[i]) {
      ++active_total;
      if (static_cast<int32_t>(active_indices.size()) < cluster_count) {
        active_indices.push_back(static_cast<int32_t>(i));
      }
    }
  }
  for (std::size_t i = 0; i < n && static_cast<int32_t>(active_indices.size()) < cluster_count;
       ++i) {
    if (!is_active[i]) {
      active_indices.push_back(static_cast<int32_t>(i));
    }
  }

  std::vector<int32_t> root_to_cluster(n, 0);
  for (int32_t c = 0; c < cluster_count; ++c) {
    const std::size_t src = static_cast<std::size_t>(active_indices[static_cast<std::size_t>(c)]);
    root_to_cluster[src] = c;
    out_mass[c] = mass[src];
    for (std::size_t d = 0; d < p; ++d) {
      out_centers_r[static_cast<std::size_t>(c) * p + d] = centers_r[src * p + d];
      if (is_complex) {
        out_centers_i[static_cast<std::size_t>(c) * p + d] = centers_i[src * p + d];
      }
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (w[i] > 0.0) {
      out_labels[i] = root_to_cluster[static_cast<std::size_t>(roots[i])];
    } else {
      out_labels[i] = -1;
    }
  }
  *out_final_count = active_total;
  return PHX_COMPUTE_OK;
}

// ============================================================================
// DBSCAN / Connectivity clustering (KD-tree + Union-Find)
// ============================================================================

void dbscan_one(std::size_t n, std::size_t p, bool is_complex, double tiny, double radius,
                double minimum_mass, int32_t cluster_cap, int32_t core_cap, const double* x_r,
                const double* x_i, const double* w, double* out_centers_r, double* out_centers_i,
                double* out_mass, int32_t* out_labels, double* out_core_pts_r,
                double* out_core_pts_i, int32_t* out_core_labels, uint8_t* out_core_active,
                int32_t* out_cluster_count, int32_t* out_core_count, int32_t* out_active_count) {
  std::vector<int32_t> active_indices;
  active_indices.reserve(n);
  std::vector<uint8_t> active(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    if (w[i] > 0.0) {
      active[i] = 1;
      active_indices.push_back(static_cast<int32_t>(i));
    }
  }
  bool all_active_finite = true;
  if (!is_complex) {
    for (int32_t idx : active_indices) {
      const double* pt = x_r + static_cast<std::size_t>(idx) * p;
      for (std::size_t d = 0; d < p; ++d) {
        if (!std::isfinite(pt[d])) {
          all_active_finite = false;
          break;
        }
      }
      if (!all_active_finite) break;
    }
  }
  const bool use_kdtree =
      !is_complex && all_active_finite && p <= 16 && active_indices.size() >= 64;
  KdTree tree;
  if (use_kdtree) {
    tree.build(x_r, active_indices, p);
  }

  // Step 1: Neighborhood masses & core mask.
  std::vector<double> nb_mass(n, 0.0);
  std::vector<uint8_t> core(n, 0);
  std::vector<int32_t> core_indices;
  core_indices.reserve(active_indices.size());

  auto euclid_dist = [&](std::size_t i, std::size_t j) noexcept {
    double d2 = 0.0;
    const double* ar = x_r + i * p;
    const double* br = x_r + j * p;
    for (std::size_t d = 0; d < p; ++d) {
      const double dr = ar[d] - br[d];
      d2 += dr * dr;
    }
    if (is_complex) {
      const double* ai = x_i + i * p;
      const double* bi = x_i + j * p;
      for (std::size_t d = 0; d < p; ++d) {
        const double di = ai[d] - bi[d];
        d2 += di * di;
      }
    }
    return std::sqrt(std::max(d2, 0.0));
  };

  auto is_point_finite = [&](std::size_t i) noexcept {
    const double* ar = x_r + i * p;
    for (std::size_t d = 0; d < p; ++d) {
      if (!std::isfinite(ar[d])) return false;
    }
    if (is_complex) {
      const double* ai = x_i + i * p;
      for (std::size_t d = 0; d < p; ++d) {
        if (!std::isfinite(ai[d])) return false;
      }
    }
    return true;
  };

  if (use_kdtree) {
    std::vector<int32_t> hits;
    for (int32_t i : active_indices) {
      hits.clear();
      tree.radius_query_euclidean(x_r + static_cast<std::size_t>(i) * p, radius,
                                  [&](int32_t j, double) { hits.push_back(j); });
      std::sort(hits.begin(), hits.end());
      double mass_sum = 0.0;
      for (int32_t j : hits) {
        mass_sum += w[j];
      }
      nb_mass[static_cast<std::size_t>(i)] = mass_sum;
      if (mass_sum >= minimum_mass) {
        core[static_cast<std::size_t>(i)] = 1;
        core_indices.push_back(i);
      }
    }
  } else {
    for (std::size_t ai = 0; ai < active_indices.size(); ++ai) {
      const std::size_t i = static_cast<std::size_t>(active_indices[ai]);
      if (is_point_finite(i)) {
        nb_mass[i] += w[i];
      }
      for (std::size_t aj = ai + 1; aj < active_indices.size(); ++aj) {
        const std::size_t j = static_cast<std::size_t>(active_indices[aj]);
        if (euclid_dist(i, j) <= radius) {
          nb_mass[i] += w[j];
          nb_mass[j] += w[i];
        }
      }
    }
    for (int32_t i : active_indices) {
      if (nb_mass[static_cast<std::size_t>(i)] >= minimum_mass) {
        core[static_cast<std::size_t>(i)] = 1;
        core_indices.push_back(i);
      }
    }
  }

  // Step 2: Union-Find over core points (root = minimum core index).
  const int32_t sentinel = static_cast<int32_t>(n);
  std::vector<int32_t> parent(n, sentinel);
  for (int32_t c : core_indices)
    parent[static_cast<std::size_t>(c)] = c;

  auto find_root = [&](int32_t u) {
    while (parent[static_cast<std::size_t>(u)] != u) {
      parent[static_cast<std::size_t>(u)] =
          parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(u)])];
      u = parent[static_cast<std::size_t>(u)];
    }
    return u;
  };
  auto unite = [&](int32_t a, int32_t b) {
    const int32_t ra = find_root(a);
    const int32_t rb = find_root(b);
    if (ra != rb) {
      if (ra < rb) {
        parent[static_cast<std::size_t>(rb)] = ra;
      } else {
        parent[static_cast<std::size_t>(ra)] = rb;
      }
    }
  };

  KdTree core_tree;
  const bool use_core_kdtree =
      !is_complex && all_active_finite && p <= 16 && core_indices.size() >= 64;
  if (use_core_kdtree) {
    core_tree.build(x_r, core_indices, p);
    for (int32_t c : core_indices) {
      core_tree.radius_query_euclidean(x_r + static_cast<std::size_t>(c) * p, radius,
                                       [&](int32_t other, double) {
                                         if (other > c) unite(c, other);
                                       });
    }
  } else {
    for (std::size_t ci = 0; ci < core_indices.size(); ++ci) {
      const int32_t a = core_indices[ci];
      for (std::size_t cj = ci + 1; cj < core_indices.size(); ++cj) {
        const int32_t b = core_indices[cj];
        if (euclid_dist(static_cast<std::size_t>(a), static_cast<std::size_t>(b)) <= radius) {
          unite(a, b);
        }
      }
    }
  }

  std::vector<int32_t> root(n, sentinel);
  for (int32_t c : core_indices) {
    root[static_cast<std::size_t>(c)] = find_root(c);
  }

  // Step 3: Assign non-core active points to minimum adjacent core root.
  for (int32_t i : active_indices) {
    if (core[static_cast<std::size_t>(i)]) continue;
    int32_t best_root = sentinel;
    if (use_core_kdtree) {
      core_tree.radius_query_euclidean(x_r + static_cast<std::size_t>(i) * p, radius,
                                       [&](int32_t c, double) {
                                         const int32_t r = root[static_cast<std::size_t>(c)];
                                         if (r < best_root) best_root = r;
                                       });
    } else {
      for (int32_t c : core_indices) {
        if (euclid_dist(static_cast<std::size_t>(i), static_cast<std::size_t>(c)) <= radius) {
          const int32_t r = root[static_cast<std::size_t>(c)];
          if (r < best_root) best_root = r;
        }
      }
    }
    root[static_cast<std::size_t>(i)] = best_root;
  }

  // Step 4: Number roots in ascending order, enforce capacities, compute centers & cores.
  std::vector<int32_t> root_prefix(n, 0);
  int32_t cluster_count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    root_prefix[i] = cluster_count;
    if (core[i] && root[i] == static_cast<int32_t>(i)) {
      ++cluster_count;
    }
  }

  const std::size_t ccap = static_cast<std::size_t>(cluster_cap);
  const std::size_t kcap = static_cast<std::size_t>(core_cap);
  std::fill(out_mass, out_mass + ccap, 0.0);
  std::fill(out_centers_r, out_centers_r + ccap * p, 0.0);
  if (is_complex) std::fill(out_centers_i, out_centers_i + ccap * p, 0.0);

  for (std::size_t i = 0; i < n; ++i) {
    int32_t lbl = -1;
    if (root[i] < sentinel) {
      const int32_t cl = root_prefix[static_cast<std::size_t>(root[i])];
      if (cl < cluster_cap) lbl = cl;
    }
    out_labels[i] = lbl;
    if (lbl >= 0) {
      const std::size_t lu = static_cast<std::size_t>(lbl);
      const double wi = w[i];
      out_mass[lu] += wi;
      for (std::size_t d = 0; d < p; ++d) {
        out_centers_r[lu * p + d] += wi * x_r[i * p + d];
        if (is_complex) out_centers_i[lu * p + d] += wi * x_i[i * p + d];
      }
    }
  }
  for (std::size_t c = 0; c < ccap; ++c) {
    const double denom = std::max(out_mass[c], tiny);
    for (std::size_t d = 0; d < p; ++d) {
      out_centers_r[c * p + d] /= denom;
      if (is_complex) out_centers_i[c * p + d] /= denom;
    }
  }

  // Core order: matching argsort(where(core & within_capacity, arange(n), n))[:core_capacity].
  std::vector<int32_t> core_order;
  core_order.reserve(kcap);
  for (std::size_t i = 0; i < n && core_order.size() < kcap; ++i) {
    if (core[i] && out_labels[i] >= 0) {
      core_order.push_back(static_cast<int32_t>(i));
    }
  }
  for (std::size_t i = 0; i < n && core_order.size() < kcap; ++i) {
    if (!(core[i] && out_labels[i] >= 0)) {
      core_order.push_back(static_cast<int32_t>(i));
    }
  }
  for (std::size_t k = 0; k < kcap; ++k) {
    const int32_t idx = (k < core_order.size()) ? core_order[k] : static_cast<int32_t>(n - 1);
    const std::size_t iu = static_cast<std::size_t>(idx);
    const bool act = (k < core_order.size()) && core[iu] && (out_labels[iu] >= 0);
    out_core_active[k] = act ? uint8_t{1} : uint8_t{0};
    out_core_labels[k] = act ? out_labels[iu] : -1;
    for (std::size_t d = 0; d < p; ++d) {
      out_core_pts_r[k * p + d] = x_r[iu * p + d];
      if (is_complex) out_core_pts_i[k * p + d] = x_i[iu * p + d];
    }
  }

  *out_cluster_count = cluster_count;
  *out_core_count = static_cast<int32_t>(core_indices.size());
  *out_active_count = static_cast<int32_t>(active_indices.size());
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_ml_agglomerative(
    int64_t case_count, int64_t n_samples, int64_t n_features, int32_t is_complex,
    int32_t weight_is_f32, int32_t cluster_count, int32_t linkage, const double* x_real,
    const double* x_imag, const double* weights, double* out_centers_real, double* out_centers_imag,
    double* out_mass, int32_t* out_labels, int32_t* out_final_count) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_samples <= 0 || n_features <= 0 || cluster_count <= 0 ||
        cluster_count > n_samples || linkage < PHX_ML_LINKAGE_WARD ||
        linkage > PHX_ML_LINKAGE_SINGLE) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0) return PHX_COMPUTE_OK;
    if (x_real == nullptr || weights == nullptr || out_centers_real == nullptr ||
        out_mass == nullptr || out_labels == nullptr || out_final_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && (x_imag == nullptr || out_centers_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_samples > std::numeric_limits<int32_t>::max() ||
        !addressable3(case_count, n_samples, n_features, sizeof(double)) ||
        !addressable3(case_count, cluster_count, n_features, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const double tiny = weight_is_f32 ? static_cast<double>(std::numeric_limits<float>::min())
                                      : std::numeric_limits<double>::min();
    const std::size_t n = static_cast<std::size_t>(n_samples);
    const std::size_t p = static_cast<std::size_t>(n_features);
    const std::size_t k = static_cast<std::size_t>(cluster_count);
    for (int64_t c = 0; c < case_count; ++c) {
      const std::size_t cu = static_cast<std::size_t>(c);
      const int32_t st = agglomerative_one(
          n, p, cplx, tiny, cluster_count, linkage, x_real + cu * n * p,
          cplx ? (x_imag + cu * n * p) : nullptr, weights + cu * n, out_centers_real + cu * k * p,
          cplx ? (out_centers_imag + cu * k * p) : nullptr, out_mass + cu * k, out_labels + cu * n,
          out_final_count + cu);
      if (st != PHX_COMPUTE_OK) return st;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_ml_dbscan(
    int64_t case_count, int64_t n_samples, int64_t n_features, int32_t is_complex,
    int32_t weight_is_f32, double radius, double minimum_mass, int32_t cluster_capacity,
    int32_t core_capacity, const double* x_real, const double* x_imag, const double* weights,
    double* out_centers_real, double* out_centers_imag, double* out_mass, int32_t* out_labels,
    double* out_core_points_real, double* out_core_points_imag, int32_t* out_core_labels,
    uint8_t* out_core_active, int32_t* out_cluster_count, int32_t* out_core_count,
    int32_t* out_active_count) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_samples <= 0 || n_features <= 0 || cluster_capacity <= 0 ||
        core_capacity <= 0 || cluster_capacity > n_samples || core_capacity > n_samples ||
        !std::isfinite(radius) || radius <= 0.0 || !std::isfinite(minimum_mass) ||
        minimum_mass < 0.0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0) return PHX_COMPUTE_OK;
    if (x_real == nullptr || weights == nullptr || out_centers_real == nullptr ||
        out_mass == nullptr || out_labels == nullptr || out_core_points_real == nullptr ||
        out_core_labels == nullptr || out_core_active == nullptr || out_cluster_count == nullptr ||
        out_core_count == nullptr || out_active_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx &&
        (x_imag == nullptr || out_centers_imag == nullptr || out_core_points_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_samples > std::numeric_limits<int32_t>::max() ||
        !addressable3(case_count, n_samples, n_features, sizeof(double)) ||
        !addressable3(case_count, cluster_capacity, n_features, sizeof(double)) ||
        !addressable3(case_count, core_capacity, n_features, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const double tiny = weight_is_f32 ? static_cast<double>(std::numeric_limits<float>::min())
                                      : std::numeric_limits<double>::min();
    const std::size_t n = static_cast<std::size_t>(n_samples);
    const std::size_t p = static_cast<std::size_t>(n_features);
    const std::size_t cc = static_cast<std::size_t>(cluster_capacity);
    const std::size_t kc = static_cast<std::size_t>(core_capacity);
    for (int64_t c = 0; c < case_count; ++c) {
      const std::size_t cu = static_cast<std::size_t>(c);
      dbscan_one(n, p, cplx, tiny, radius, minimum_mass, cluster_capacity, core_capacity,
                 x_real + cu * n * p, cplx ? (x_imag + cu * n * p) : nullptr, weights + cu * n,
                 out_centers_real + cu * cc * p, cplx ? (out_centers_imag + cu * cc * p) : nullptr,
                 out_mass + cu * cc, out_labels + cu * n, out_core_points_real + cu * kc * p,
                 cplx ? (out_core_points_imag + cu * kc * p) : nullptr, out_core_labels + cu * kc,
                 out_core_active + cu * kc, out_cluster_count + cu, out_core_count + cu,
                 out_active_count + cu);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_ml_knn_top_k(
    int64_t case_count, int64_t n_queries, int64_t n_support, int64_t n_features,
    int32_t is_complex, int32_t metric, int32_t k, const double* query_real,
    const double* query_imag, const double* support_real, const double* support_imag,
    const uint8_t* support_mask, int32_t* out_indices, double* out_distances) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_queries < 0 || n_support <= 0 || n_features <= 0 || k <= 0 ||
        k > n_support || metric < PHX_ML_METRIC_EUCLIDEAN || metric > PHX_ML_METRIC_COSINE) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0 || n_queries == 0) return PHX_COMPUTE_OK;
    if (query_real == nullptr || support_real == nullptr || support_mask == nullptr ||
        out_indices == nullptr || out_distances == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool cplx = is_complex != 0;
    if (cplx && (query_imag == nullptr || support_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_support > std::numeric_limits<int32_t>::max() ||
        !addressable3(case_count, n_queries, n_features, sizeof(double)) ||
        !addressable3(case_count, n_support, n_features, sizeof(double)) ||
        !addressable3(case_count, n_queries, k, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t qn = static_cast<std::size_t>(n_queries);
    const std::size_t sn = static_cast<std::size_t>(n_support);
    const std::size_t p = static_cast<std::size_t>(n_features);
    const std::size_t ku = static_cast<std::size_t>(k);

    std::vector<std::pair<double, int32_t>> heap;
    heap.reserve(ku + 1);
    std::vector<double> sup_norms;
    std::vector<int32_t> active_idx;
    std::vector<int32_t> inactive_idx;

    for (int64_t c = 0; c < case_count; ++c) {
      const std::size_t cu = static_cast<std::size_t>(c);
      const double* qr = query_real + cu * qn * p;
      const double* qi = cplx ? (query_imag + cu * qn * p) : nullptr;
      const double* sr = support_real + cu * sn * p;
      const double* si = cplx ? (support_imag + cu * sn * p) : nullptr;
      const uint8_t* mask = support_mask + cu * sn;
      int32_t* oidx = out_indices + cu * qn * ku;
      double* odst = out_distances + cu * qn * ku;

      active_idx.clear();
      inactive_idx.clear();
      for (std::size_t j = 0; j < sn; ++j) {
        if (mask[j] != 0) {
          active_idx.push_back(static_cast<int32_t>(j));
        } else {
          inactive_idx.push_back(static_cast<int32_t>(j));
        }
      }

      bool all_sup_finite = true;
      if (!cplx && metric != PHX_ML_METRIC_COSINE && p <= 16 && active_idx.size() >= 64) {
        for (int32_t j : active_idx) {
          const double* pt = sr + static_cast<std::size_t>(j) * p;
          for (std::size_t d = 0; d < p; ++d) {
            if (!std::isfinite(pt[d])) {
              all_sup_finite = false;
              break;
            }
          }
          if (!all_sup_finite) break;
        }
      }
      const bool use_kdtree = !cplx && all_sup_finite && metric != PHX_ML_METRIC_COSINE &&
                              p <= 16 && active_idx.size() >= 64;
      KdTree tree;
      if (use_kdtree) {
        tree.build(sr, active_idx, p);
      }
      if (metric == PHX_ML_METRIC_COSINE) {
        sup_norms.resize(sn);
        for (std::size_t j = 0; j < sn; ++j) {
          sup_norms[j] =
              mask[j] ? vec_norm(sr + j * p, cplx ? (si + j * p) : nullptr, p, cplx) : 0.0;
        }
      }

      for (std::size_t i = 0; i < qn; ++i) {
        const double* a_r = qr + i * p;
        const double* a_i = cplx ? (qi + i * p) : nullptr;
        if (use_kdtree) {
          // Verify query is finite before KD-tree traversal; fall back to scan if NaN.
          bool finite_q = true;
          for (std::size_t d = 0; d < p; ++d) {
            if (!std::isfinite(a_r[d])) {
              finite_q = false;
              break;
            }
          }
          if (finite_q) {
            tree.top_k_query(a_r, k, metric, heap);
          } else {
            heap.clear();
            for (int32_t j : active_idx) {
              const std::size_t ju = static_cast<std::size_t>(j);
              const double d =
                  pair_distance(a_r, a_i, sr + ju * p, nullptr, p, false, metric, 0.0, 0.0);
              const std::pair<double, int32_t> cand{d, j};
              if (heap.size() < ku) {
                heap.push_back(cand);
                std::push_heap(heap.begin(), heap.end(), dist_index_less);
              } else if (dist_index_less(cand, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), dist_index_less);
                heap.back() = cand;
                std::push_heap(heap.begin(), heap.end(), dist_index_less);
              }
            }
            std::sort(heap.begin(), heap.end(), dist_index_less);
          }
        } else {
          heap.clear();
          const double q_norm =
              (metric == PHX_ML_METRIC_COSINE) ? vec_norm(a_r, a_i, p, cplx) : 0.0;
          for (int32_t j : active_idx) {
            const std::size_t ju = static_cast<std::size_t>(j);
            const double d =
                pair_distance(a_r, a_i, sr + ju * p, cplx ? (si + ju * p) : nullptr, p, cplx,
                              metric, q_norm, metric == PHX_ML_METRIC_COSINE ? sup_norms[ju] : 0.0);
            const std::pair<double, int32_t> cand{d, j};
            if (heap.size() < ku) {
              heap.push_back(cand);
              std::push_heap(heap.begin(), heap.end(), dist_index_less);
            } else if (dist_index_less(cand, heap.front())) {
              std::pop_heap(heap.begin(), heap.end(), dist_index_less);
              heap.back() = cand;
              std::push_heap(heap.begin(), heap.end(), dist_index_less);
            }
          }
          std::sort(heap.begin(), heap.end(), dist_index_less);
        }

        // Pad with inactive indices (+inf) in ascending order if fewer than k active.
        std::size_t filled = 0;
        for (const auto& entry : heap) {
          odst[i * ku + filled] = entry.first;
          oidx[i * ku + filled] = entry.second;
          ++filled;
        }
        std::size_t inact_pos = 0;
        while (filled < ku && inact_pos < inactive_idx.size()) {
          odst[i * ku + filled] = std::numeric_limits<double>::infinity();
          oidx[i * ku + filled] = inactive_idx[inact_pos];
          ++filled;
          ++inact_pos;
        }
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_ml_radius_sum(
    int64_t case_count, int64_t n_queries, int64_t n_support, int64_t n_features,
    int64_t n_channels, int32_t query_is_complex, int32_t values_is_complex, int32_t metric,
    const double* radii, const double* query_real, const double* query_imag,
    const double* support_real, const double* support_imag, const uint8_t* support_mask,
    const double* support_weight, const double* values_real, const double* values_imag,
    double* out_num_real, double* out_num_imag, double* out_den) {
  return guarded([&]() -> int32_t {
    if (case_count < 0 || n_queries < 0 || n_support < 0 || n_features <= 0 || n_channels <= 0 ||
        metric < PHX_ML_METRIC_EUCLIDEAN || metric > PHX_ML_METRIC_COSINE) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (case_count == 0 || n_queries == 0) return PHX_COMPUTE_OK;
    if (radii == nullptr || query_real == nullptr || out_num_real == nullptr ||
        out_den == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_support > 0 && (support_real == nullptr || support_mask == nullptr ||
                          support_weight == nullptr || values_real == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const bool q_cplx = query_is_complex != 0;
    const bool v_cplx = values_is_complex != 0;
    if (q_cplx && (query_imag == nullptr || (n_support > 0 && support_imag == nullptr))) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (v_cplx && ((n_support > 0 && values_imag == nullptr) || out_num_imag == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_support > std::numeric_limits<int32_t>::max() ||
        !addressable3(case_count, n_queries, n_features, sizeof(double)) ||
        !addressable3(case_count, n_queries, n_channels, sizeof(double)) ||
        !addressable3(case_count, n_support, n_features, sizeof(double)) ||
        !addressable3(case_count, n_support, n_channels, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const std::size_t qn = static_cast<std::size_t>(n_queries);
    const std::size_t sn = static_cast<std::size_t>(n_support);
    const std::size_t p = static_cast<std::size_t>(n_features);
    const std::size_t ch = static_cast<std::size_t>(n_channels);

    std::vector<int32_t> active_idx;
    std::vector<double> sup_norms;

    for (int64_t c = 0; c < case_count; ++c) {
      const std::size_t cu = static_cast<std::size_t>(c);
      const double rad = radii[cu];
      const double* qr = query_real + cu * qn * p;
      const double* qi = q_cplx ? (query_imag + cu * qn * p) : nullptr;
      const double* sr = support_real + cu * sn * p;
      const double* si = q_cplx ? (support_imag + cu * sn * p) : nullptr;
      const uint8_t* mask = support_mask + cu * sn;
      const double* wt = support_weight + cu * sn;
      const double* vr = values_real + cu * sn * ch;
      const double* vi = v_cplx ? (values_imag + cu * sn * ch) : nullptr;
      double* onr = out_num_real + cu * qn * ch;
      double* oni = v_cplx ? (out_num_imag + cu * qn * ch) : nullptr;
      double* oden = out_den + cu * qn;

      std::fill(onr, onr + qn * ch, 0.0);
      if (v_cplx) std::fill(oni, oni + qn * ch, 0.0);
      std::fill(oden, oden + qn, 0.0);

      active_idx.clear();
      for (std::size_t j = 0; j < sn; ++j) {
        if (mask[j] != 0) active_idx.push_back(static_cast<int32_t>(j));
      }
      if (active_idx.empty()) continue;

      bool all_sup_finite = true;
      if (!q_cplx && metric != PHX_ML_METRIC_COSINE && p <= 16 && active_idx.size() >= 64 &&
          std::isfinite(rad) && rad >= 0.0) {
        for (int32_t j : active_idx) {
          const double* pt = sr + static_cast<std::size_t>(j) * p;
          for (std::size_t d = 0; d < p; ++d) {
            if (!std::isfinite(pt[d])) {
              all_sup_finite = false;
              break;
            }
          }
          if (!all_sup_finite) break;
        }
      }
      const bool use_kdtree = !q_cplx && all_sup_finite && metric != PHX_ML_METRIC_COSINE &&
                              p <= 16 && active_idx.size() >= 64 && std::isfinite(rad) &&
                              rad >= 0.0;
      KdTree tree;
      if (use_kdtree) {
        tree.build(sr, active_idx, p);
      }
      if (metric == PHX_ML_METRIC_COSINE) {
        sup_norms.resize(sn);
        for (std::size_t j = 0; j < sn; ++j) {
          sup_norms[j] =
              mask[j] ? vec_norm(sr + j * p, q_cplx ? (si + j * p) : nullptr, p, q_cplx) : 0.0;
        }
      }

      std::vector<int32_t> hits;
      for (std::size_t i = 0; i < qn; ++i) {
        const double* a_r = qr + i * p;
        const double* a_i = q_cplx ? (qi + i * p) : nullptr;
        double* dst_r = onr + i * ch;
        double* dst_i = v_cplx ? (oni + i * ch) : nullptr;
        double den_sum = 0.0;

        auto accumulate = [&](int32_t j) {
          const std::size_t ju = static_cast<std::size_t>(j);
          const double wj = wt[ju];
          den_sum += wj;
          for (std::size_t m = 0; m < ch; ++m) {
            dst_r[m] += wj * vr[ju * ch + m];
            if (v_cplx) dst_i[m] += wj * vi[ju * ch + m];
          }
        };

        if (use_kdtree) {
          bool finite_q = true;
          for (std::size_t d = 0; d < p; ++d) {
            if (!std::isfinite(a_r[d])) {
              finite_q = false;
              break;
            }
          }
          if (finite_q) {
            hits.clear();
            tree.radius_query_metric(a_r, rad, metric,
                                     [&](int32_t j, double) { hits.push_back(j); });
            std::sort(hits.begin(), hits.end());
            for (int32_t j : hits) {
              accumulate(j);
            }
          }
        } else {
          const double q_norm =
              (metric == PHX_ML_METRIC_COSINE) ? vec_norm(a_r, a_i, p, q_cplx) : 0.0;
          for (int32_t j : active_idx) {
            const std::size_t ju = static_cast<std::size_t>(j);
            const double d =
                pair_distance(a_r, a_i, sr + ju * p, q_cplx ? (si + ju * p) : nullptr, p, q_cplx,
                              metric, q_norm, metric == PHX_ML_METRIC_COSINE ? sup_norms[ju] : 0.0);
            if (d <= rad) {
              accumulate(j);
            }
          }
        }
        oden[i] = den_sum;
      }
    }
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
