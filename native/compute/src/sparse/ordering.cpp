//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Fill-reducing sparse matrix orderings: AMD, COLAMD, Reverse Cuthill-McKee,
// and Nested Dissection (graph BFS level-cut and geometric median-cut) with
// exact work metering and deterministic tie-breaking.
#include "sparse/sparse_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"

namespace phx::compute::sparse {
namespace {

constexpr int64_t kDenseMinimum = 16;
constexpr double kDenseFactor = 10.0;

struct WorkMeter {
  int64_t limit = -1;  // < 0 means unlimited
  int64_t total = 0;
  bool exceeded = false;

  bool add(int64_t count) noexcept {
    if (exceeded) return false;
    if (count < 0) return true;
    if (total > std::numeric_limits<int64_t>::max() - count) {
      total = std::numeric_limits<int64_t>::max();
      exceeded = true;
      return false;
    }
    const int64_t projected = total + count;
    if (limit >= 0 && projected > limit) {
      total = projected;
      exceeded = true;
      return false;
    }
    total = projected;
    return true;
  }
};

inline int64_t dense_threshold(int64_t size) noexcept {
  const auto scaled = static_cast<int64_t>(kDenseFactor * std::sqrt(static_cast<double>(size)));
  return std::max(kDenseMinimum, scaled);
}

inline bool validate_csr_basic(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                               const int64_t* indices, int64_t nnz) noexcept {
  if (n_rows < 0 || n_cols < 0 || nnz < 0) return false;
  if (indptr == nullptr) return false;
  if (nnz > 0 && indices == nullptr) return false;
  if (!addressable(n_rows + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t))) {
    return false;
  }
  if (indptr[0] != 0 || indptr[n_rows] != nnz) return false;
  for (int64_t r = 0; r < n_rows; ++r) {
    if (indptr[r + 1] < indptr[r]) return false;
  }
  for (int64_t p = 0; p < nnz; ++p) {
    if (indices[p] < 0 || indices[p] >= n_cols) return false;
  }
  return true;
}

struct SymGraph {
  int64_t size = 0;
  std::vector<int64_t> indptr;
  std::vector<int64_t> indices;
  std::vector<int64_t> degree;
};

// Build sorted, duplicate-free, off-diagonal CSR adjacency of A + A^T.
bool build_symmetric_graph(int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
                           WorkMeter& meter, SymGraph& graph) {
  if (!meter.add(2 * nnz + size)) return false;
  graph.size = size;
  graph.indptr.assign(static_cast<std::size_t>(size + 1), 0);
  graph.degree.assign(static_cast<std::size_t>(size), 0);
  graph.indices.clear();
  if (size == 0 || nnz == 0) return true;

  // Count upper bound on raw symmetric off-diagonal half-edges per row.
  std::vector<int64_t> raw_counts(static_cast<std::size_t>(size), 0);
  for (int64_t r = 0; r < size; ++r) {
    const int64_t start = indptr[r];
    const int64_t stop = indptr[r + 1];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t c = indices[p];
      if (c != r) {
        ++raw_counts[static_cast<std::size_t>(r)];
        ++raw_counts[static_cast<std::size_t>(c)];
      }
    }
  }
  std::vector<int64_t> raw_ptr(static_cast<std::size_t>(size + 1), 0);
  for (int64_t r = 0; r < size; ++r) {
    raw_ptr[static_cast<std::size_t>(r + 1)] =
        raw_ptr[static_cast<std::size_t>(r)] + raw_counts[static_cast<std::size_t>(r)];
  }
  const int64_t raw_total = raw_ptr[static_cast<std::size_t>(size)];
  std::vector<int64_t> raw_cols(static_cast<std::size_t>(raw_total));
  std::vector<int64_t> cursor = raw_ptr;
  for (int64_t r = 0; r < size; ++r) {
    const int64_t start = indptr[r];
    const int64_t stop = indptr[r + 1];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t c = indices[p];
      if (c != r) {
        raw_cols[static_cast<std::size_t>(cursor[static_cast<std::size_t>(r)]++)] = c;
        raw_cols[static_cast<std::size_t>(cursor[static_cast<std::size_t>(c)]++)] = r;
      }
    }
  }

  // Sort and deduplicate each row.
  graph.indices.reserve(static_cast<std::size_t>(raw_total));
  for (int64_t r = 0; r < size; ++r) {
    auto begin =
        raw_cols.begin() + static_cast<std::ptrdiff_t>(raw_ptr[static_cast<std::size_t>(r)]);
    auto end =
        raw_cols.begin() + static_cast<std::ptrdiff_t>(raw_ptr[static_cast<std::size_t>(r + 1)]);
    std::sort(begin, end);
    end = std::unique(begin, end);
    const int64_t deg = static_cast<int64_t>(end - begin);
    graph.degree[static_cast<std::size_t>(r)] = deg;
    graph.indptr[static_cast<std::size_t>(r + 1)] = graph.indptr[static_cast<std::size_t>(r)] + deg;
    graph.indices.insert(graph.indices.end(), begin, end);
  }
  return true;
}

inline void erase_sorted_value(std::vector<int64_t>& vec, int64_t val) noexcept {
  auto it = std::lower_bound(vec.begin(), vec.end(), val);
  if (it != vec.end() && *it == val) {
    vec.erase(it);
  }
}

inline void insert_sorted_unique(std::vector<int64_t>& vec, int64_t val) {
  auto it = std::lower_bound(vec.begin(), vec.end(), val);
  if (it == vec.end() || *it != val) {
    vec.insert(it, val);
  }
}

inline void erase_unsorted_value(std::vector<int64_t>& vec, int64_t val) noexcept {
  for (std::size_t i = 0; i < vec.size(); ++i) {
    if (vec[i] == val) {
      vec[i] = vec.back();
      vec.pop_back();
      return;
    }
  }
}

struct QuotientGraph {
  int64_t size = 0;
  int64_t max_elements = 0;
  std::vector<std::vector<int64_t>> element_vars;
  std::vector<int64_t> element_weight;
  std::vector<uint8_t> element_alive;
  std::vector<std::vector<int64_t>> var_elements;  // sorted ascending
  std::vector<std::vector<int64_t>> var_adjacent;  // sorted ascending
  std::vector<int64_t> weight;
  std::vector<std::vector<int64_t>> members;
  std::vector<uint8_t> alive;

  // Scratch timestamp arrays (O(1) membership without hash maps).
  std::vector<int64_t> var_mark;
  std::vector<int64_t> elem_mark;
  std::vector<int64_t> ext_stamp;
  std::vector<int64_t> ext_value;
  int64_t current_stamp = 0;

  void init(int64_t n, int64_t element_offset, const std::vector<int64_t>& postponed) {
    size = n;
    max_elements = element_offset + n;
    const auto sn = static_cast<std::size_t>(n);
    const auto se = static_cast<std::size_t>(max_elements);
    element_vars.assign(se, {});
    element_weight.assign(se, 0);
    element_alive.assign(se, 0);
    var_elements.assign(sn, {});
    var_adjacent.assign(sn, {});
    weight.assign(sn, 1);
    members.resize(sn);
    for (int64_t v = 0; v < n; ++v) {
      members[static_cast<std::size_t>(v)] = {v};
    }
    alive.assign(sn, 1);
    for (int64_t v : postponed) {
      alive[static_cast<std::size_t>(v)] = 0;
    }
    var_mark.assign(sn, 0);
    elem_mark.assign(se, 0);
    ext_stamp.assign(se, 0);
    ext_value.assign(se, 0);
    current_stamp = 0;
  }

  bool eliminate(int64_t pivot, int64_t new_element, WorkMeter& meter,
                 std::vector<int64_t>& pattern) {
    ++current_stamp;
    const int64_t stamp = current_stamp;
    const auto sp = static_cast<std::size_t>(pivot);
    const std::vector<int64_t> absorbed = std::move(var_elements[sp]);
    var_elements[sp].clear();

    pattern.clear();
    var_mark[sp] = stamp;
    int64_t work = static_cast<int64_t>(var_adjacent[sp].size());
    for (int64_t u : var_adjacent[sp]) {
      if (var_mark[static_cast<std::size_t>(u)] != stamp) {
        var_mark[static_cast<std::size_t>(u)] = stamp;
        pattern.push_back(u);
      }
    }
    var_adjacent[sp].clear();

    for (int64_t e : absorbed) {
      const auto se = static_cast<std::size_t>(e);
      elem_mark[se] = stamp;
      work += static_cast<int64_t>(element_vars[se].size());
      for (int64_t u : element_vars[se]) {
        if (var_mark[static_cast<std::size_t>(u)] != stamp) {
          var_mark[static_cast<std::size_t>(u)] = stamp;
          pattern.push_back(u);
        }
      }
      element_vars[se].clear();
      element_weight[se] = 0;
      element_alive[se] = 0;
    }

    std::sort(pattern.begin(), pattern.end());
    alive[sp] = 0;
    const auto sne = static_cast<std::size_t>(new_element);
    element_vars[sne] = pattern;
    element_alive[sne] = 1;

    for (int64_t v : pattern) {
      const auto sv = static_cast<std::size_t>(v);
      work += static_cast<int64_t>(var_elements[sv].size() + var_adjacent[sv].size());
      // Remove absorbed elements and add new_element while keeping sorted order.
      std::size_t write = 0;
      for (std::size_t i = 0; i < var_elements[sv].size(); ++i) {
        const int64_t e = var_elements[sv][i];
        if (elem_mark[static_cast<std::size_t>(e)] != stamp) {
          var_elements[sv][write++] = e;
        }
      }
      var_elements[sv].resize(write);
      insert_sorted_unique(var_elements[sv], new_element);

      // Remove vertices in pattern (and pivot, which is also marked with stamp).
      write = 0;
      for (std::size_t i = 0; i < var_adjacent[sv].size(); ++i) {
        const int64_t u = var_adjacent[sv][i];
        if (var_mark[static_cast<std::size_t>(u)] != stamp) {
          var_adjacent[sv][write++] = u;
        }
      }
      var_adjacent[sv].resize(write);
    }
    return meter.add(work);
  }

  bool external_weights(const std::vector<int64_t>& pattern, int64_t new_element, WorkMeter& meter,
                        std::vector<int64_t>& touched) {
    ++current_stamp;
    const int64_t stamp = current_stamp;
    touched.clear();
    int64_t work = 0;
    for (int64_t v : pattern) {
      const auto sv = static_cast<std::size_t>(v);
      const int64_t w = weight[sv];
      work += static_cast<int64_t>(var_elements[sv].size());
      for (int64_t e : var_elements[sv]) {
        if (e == new_element) continue;
        const auto se = static_cast<std::size_t>(e);
        if (ext_stamp[se] != stamp) {
          ext_stamp[se] = stamp;
          ext_value[se] = element_weight[se] - w;
          touched.push_back(e);
        } else {
          ext_value[se] -= w;
        }
      }
    }
    for (int64_t e : touched) {
      const auto se = static_cast<std::size_t>(e);
      if (ext_value[se] == 0) {
        work += static_cast<int64_t>(element_vars[se].size());
        for (int64_t u : element_vars[se]) {
          erase_sorted_value(var_elements[static_cast<std::size_t>(u)], e);
        }
        element_vars[se].clear();
        element_weight[se] = 0;
        element_alive[se] = 0;
      }
    }
    return meter.add(work);
  }

  bool merge_indistinguishable(std::vector<int64_t>& pattern, WorkMeter& meter) {
    // pattern is already sorted ascending.
    int64_t work = 0;
    struct HashedVar {
      std::size_t hash;
      int64_t var;
    };
    std::vector<HashedVar> hashed;
    hashed.reserve(pattern.size());
    for (int64_t v : pattern) {
      const auto sv = static_cast<std::size_t>(v);
      work += static_cast<int64_t>(var_elements[sv].size() + var_adjacent[sv].size());
      std::size_t h = flat_hash_mix64(static_cast<uint64_t>(var_elements[sv].size()));
      for (int64_t e : var_elements[sv]) {
        h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(e)));
      }
      h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(var_adjacent[sv].size()) ^
                                               0x517cc1b727220a95ULL));
      for (int64_t u : var_adjacent[sv]) {
        h = flat_hash_combine(h, flat_hash_mix64(static_cast<uint64_t>(u)));
      }
      hashed.push_back({h, v});
    }
    std::sort(hashed.begin(), hashed.end(), [](const HashedVar& a, const HashedVar& b) {
      return a.hash < b.hash || (a.hash == b.hash && a.var < b.var);
    });

    bool any_merged = false;
    std::size_t i = 0;
    while (i < hashed.size()) {
      std::size_t j = i + 1;
      while (j < hashed.size() && hashed[j].hash == hashed[i].hash) {
        ++j;
      }
      if (j - i > 1) {
        for (std::size_t p = i; p < j; ++p) {
          const int64_t principal = hashed[p].var;
          const auto sp = static_cast<std::size_t>(principal);
          if (!alive[sp]) continue;
          for (std::size_t q = p + 1; q < j; ++q) {
            const int64_t cand = hashed[q].var;
            const auto sc = static_cast<std::size_t>(cand);
            if (!alive[sc]) continue;
            if (var_elements[sp] == var_elements[sc] && var_adjacent[sp] == var_adjacent[sc]) {
              weight[sp] += weight[sc];
              members[sp].insert(members[sp].end(), members[sc].begin(), members[sc].end());
              members[sc].clear();
              alive[sc] = 0;
              for (int64_t e : var_elements[sc]) {
                erase_unsorted_value(element_vars[static_cast<std::size_t>(e)], cand);
              }
              for (int64_t u : var_adjacent[sc]) {
                erase_sorted_value(var_adjacent[static_cast<std::size_t>(u)], cand);
              }
              var_elements[sc].clear();
              var_adjacent[sc].clear();
              any_merged = true;
            }
          }
        }
      }
      i = j;
    }

    if (any_merged) {
      std::size_t write = 0;
      for (std::size_t k = 0; k < pattern.size(); ++k) {
        if (alive[static_cast<std::size_t>(pattern[k])]) {
          pattern[write++] = pattern[k];
        }
      }
      pattern.resize(write);
    }
    return meter.add(work);
  }
};

bool minimum_degree_order(QuotientGraph& graph, std::vector<int64_t>& degree,
                          const std::vector<int64_t>& postponed, int64_t element_offset,
                          WorkMeter& meter, std::vector<int64_t>& order) {
  const int64_t size = graph.size;
  using HeapEntry = std::pair<int64_t, int64_t>;
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> heap;
  for (int64_t v = 0; v < size; ++v) {
    if (graph.alive[static_cast<std::size_t>(v)]) {
      heap.emplace(degree[static_cast<std::size_t>(v)], v);
    }
  }
  int64_t remaining = size - static_cast<int64_t>(postponed.size());
  order.clear();
  order.reserve(static_cast<std::size_t>(size));
  std::vector<int64_t> pattern;
  std::vector<int64_t> touched;

  while (!heap.empty()) {
    const auto [current, pivot] = heap.top();
    heap.pop();
    const auto sp = static_cast<std::size_t>(pivot);
    if (!graph.alive[sp] || current != degree[sp]) continue;

    order.insert(order.end(), graph.members[sp].begin(), graph.members[sp].end());
    remaining -= graph.weight[sp];
    const int64_t new_element = element_offset + pivot;
    if (!graph.eliminate(pivot, new_element, meter, pattern)) return false;
    if (!graph.external_weights(pattern, new_element, meter, touched)) return false;
    if (!graph.merge_indistinguishable(pattern, meter)) return false;

    int64_t pattern_weight = 0;
    for (int64_t v : pattern) {
      pattern_weight += graph.weight[static_cast<std::size_t>(v)];
    }
    graph.element_weight[static_cast<std::size_t>(new_element)] = pattern_weight;

    for (int64_t v : pattern) {
      const auto sv = static_cast<std::size_t>(v);
      const int64_t grown = pattern_weight - graph.weight[sv];
      if (!meter.add(static_cast<int64_t>(graph.var_adjacent[sv].size() +
                                          graph.var_elements[sv].size()))) {
        return false;
      }
      int64_t ext_deg = grown;
      for (int64_t u : graph.var_adjacent[sv]) {
        ext_deg += graph.weight[static_cast<std::size_t>(u)];
      }
      for (int64_t e : graph.var_elements[sv]) {
        if (e != new_element) {
          ext_deg += graph.ext_value[static_cast<std::size_t>(e)];
        }
      }
      const int64_t d_new = std::max<int64_t>(
          0, std::min({degree[sv] + grown, ext_deg, remaining - graph.weight[sv]}));
      degree[sv] = d_new;
      heap.emplace(d_new, v);
    }
  }
  order.insert(order.end(), postponed.begin(), postponed.end());
  return true;
}

bool symmetric_minimum_degree(const SymGraph& sym, WorkMeter& meter, std::vector<int64_t>& order) {
  const int64_t size = sym.size;
  const int64_t dense = dense_threshold(size);
  std::vector<int64_t> postponed;
  std::vector<uint8_t> removed(static_cast<std::size_t>(size), 0);
  for (int64_t v = 0; v < size; ++v) {
    if (sym.degree[static_cast<std::size_t>(v)] > dense) {
      postponed.push_back(v);
      removed[static_cast<std::size_t>(v)] = 1;
    }
  }

  QuotientGraph graph;
  graph.init(size, 0, postponed);
  for (int64_t v = 0; v < size; ++v) {
    const int64_t deg = sym.degree[static_cast<std::size_t>(v)];
    if (!meter.add(deg)) return false;
    if (!removed[static_cast<std::size_t>(v)]) {
      auto& adj = graph.var_adjacent[static_cast<std::size_t>(v)];
      adj.reserve(static_cast<std::size_t>(deg));
      const int64_t start = sym.indptr[static_cast<std::size_t>(v)];
      const int64_t stop = sym.indptr[static_cast<std::size_t>(v + 1)];
      for (int64_t p = start; p < stop; ++p) {
        const int64_t u = sym.indices[static_cast<std::size_t>(p)];
        if (!removed[static_cast<std::size_t>(u)]) {
          adj.push_back(u);
        }
      }
    }
  }
  std::vector<int64_t> degree(static_cast<std::size_t>(size), 0);
  for (int64_t v = 0; v < size; ++v) {
    degree[static_cast<std::size_t>(v)] =
        static_cast<int64_t>(graph.var_adjacent[static_cast<std::size_t>(v)].size());
  }
  return minimum_degree_order(graph, degree, postponed, 0, meter, order);
}

// Induce subgraph on ascending `vertices` using `local_map` (all -1 on entry and exit).
void induce_subgraph(const SymGraph& full, const std::vector<int64_t>& vertices,
                     std::vector<int64_t>& local_map, SymGraph& induced) {
  const auto m = static_cast<int64_t>(vertices.size());
  for (int64_t i = 0; i < m; ++i) {
    local_map[static_cast<std::size_t>(vertices[static_cast<std::size_t>(i)])] = i;
  }
  induced.size = m;
  induced.indptr.assign(static_cast<std::size_t>(m + 1), 0);
  induced.degree.assign(static_cast<std::size_t>(m), 0);
  induced.indices.clear();
  for (int64_t i = 0; i < m; ++i) {
    const int64_t v = vertices[static_cast<std::size_t>(i)];
    const int64_t start = full.indptr[static_cast<std::size_t>(v)];
    const int64_t stop = full.indptr[static_cast<std::size_t>(v + 1)];
    int64_t deg = 0;
    for (int64_t p = start; p < stop; ++p) {
      const int64_t loc =
          local_map[static_cast<std::size_t>(full.indices[static_cast<std::size_t>(p)])];
      if (loc >= 0) {
        induced.indices.push_back(loc);
        ++deg;
      }
    }
    induced.degree[static_cast<std::size_t>(i)] = deg;
    induced.indptr[static_cast<std::size_t>(i + 1)] =
        induced.indptr[static_cast<std::size_t>(i)] + deg;
  }
  for (int64_t v : vertices) {
    local_map[static_cast<std::size_t>(v)] = -1;
  }
}

void bfs_distances(const SymGraph& g, int64_t root, std::vector<int64_t>& dist,
                   std::vector<int64_t>& queue_buf) {
  const auto n = static_cast<std::size_t>(g.size);
  dist.assign(n, -1);
  queue_buf.clear();
  dist[static_cast<std::size_t>(root)] = 0;
  queue_buf.push_back(root);
  std::size_t head = 0;
  while (head < queue_buf.size()) {
    const int64_t u = queue_buf[head++];
    const int64_t d_next = dist[static_cast<std::size_t>(u)] + 1;
    const int64_t start = g.indptr[static_cast<std::size_t>(u)];
    const int64_t stop = g.indptr[static_cast<std::size_t>(u + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t w = g.indices[static_cast<std::size_t>(p)];
      if (dist[static_cast<std::size_t>(w)] < 0) {
        dist[static_cast<std::size_t>(w)] = d_next;
        queue_buf.push_back(w);
      }
    }
  }
}

// Konig minimum vertex cover of bipartite cut edges (sources[k], targets[k]).
bool cut_cover(const std::vector<int64_t>& sources, const std::vector<int64_t>& targets,
               WorkMeter& meter, std::vector<int64_t>& separator) {
  separator.clear();
  const auto num_edges = static_cast<int64_t>(sources.size());
  std::vector<int64_t> first = sources;
  std::sort(first.begin(), first.end());
  first.erase(std::unique(first.begin(), first.end()), first.end());
  std::vector<int64_t> second = targets;
  std::sort(second.begin(), second.end());
  second.erase(std::unique(second.begin(), second.end()), second.end());

  const auto n_first = static_cast<int64_t>(first.size());
  const auto n_second = static_cast<int64_t>(second.size());
  const int64_t charge =
      num_edges * (integer_sqrt_floor(n_first + n_second) + 1) + n_first + n_second;
  if (!meter.add(charge)) return false;
  if (num_edges == 0) return true;

  // Build sorted CSR of bipartite graph first -> second.
  std::vector<int64_t> counts(static_cast<std::size_t>(n_first), 0);
  std::vector<int64_t> src_local(static_cast<std::size_t>(num_edges));
  std::vector<int64_t> dst_local(static_cast<std::size_t>(num_edges));
  for (int64_t e = 0; e < num_edges; ++e) {
    const auto sl = static_cast<int64_t>(
        std::lower_bound(first.begin(), first.end(), sources[static_cast<std::size_t>(e)]) -
        first.begin());
    const auto dl = static_cast<int64_t>(
        std::lower_bound(second.begin(), second.end(), targets[static_cast<std::size_t>(e)]) -
        second.begin());
    src_local[static_cast<std::size_t>(e)] = sl;
    dst_local[static_cast<std::size_t>(e)] = dl;
    ++counts[static_cast<std::size_t>(sl)];
  }
  std::vector<int64_t> bp_indptr(static_cast<std::size_t>(n_first + 1), 0);
  for (int64_t i = 0; i < n_first; ++i) {
    bp_indptr[static_cast<std::size_t>(i + 1)] =
        bp_indptr[static_cast<std::size_t>(i)] + counts[static_cast<std::size_t>(i)];
  }
  std::vector<int64_t> bp_indices(static_cast<std::size_t>(num_edges));
  std::vector<int64_t> cursor = bp_indptr;
  for (int64_t e = 0; e < num_edges; ++e) {
    const auto sl = static_cast<std::size_t>(src_local[static_cast<std::size_t>(e)]);
    bp_indices[static_cast<std::size_t>(cursor[sl]++)] = dst_local[static_cast<std::size_t>(e)];
  }
  for (int64_t i = 0; i < n_first; ++i) {
    std::sort(
        bp_indices.begin() + static_cast<std::ptrdiff_t>(bp_indptr[static_cast<std::size_t>(i)]),
        bp_indices.begin() +
            static_cast<std::ptrdiff_t>(bp_indptr[static_cast<std::size_t>(i + 1)]));
  }

  std::vector<int64_t> match_left(static_cast<std::size_t>(n_first), -1);
  std::vector<int64_t> match_right(static_cast<std::size_t>(n_second), -1);
  (void)hopcroft_karp_matching(n_first, n_second, bp_indptr.data(), bp_indices.data(),
                               match_left.data(), match_right.data());

  // Alternating-path reachability from unmatched left vertices.
  std::vector<uint8_t> reached_left(static_cast<std::size_t>(n_first), 0);
  std::vector<uint8_t> reached_right(static_cast<std::size_t>(n_second), 0);
  std::vector<int64_t> stack;
  stack.reserve(static_cast<std::size_t>(n_first));
  for (int64_t r = 0; r < n_first; ++r) {
    if (match_left[static_cast<std::size_t>(r)] < 0) {
      reached_left[static_cast<std::size_t>(r)] = 1;
      stack.push_back(r);
    }
  }
  while (!stack.empty()) {
    const int64_t row = stack.back();
    stack.pop_back();
    const int64_t start = bp_indptr[static_cast<std::size_t>(row)];
    const int64_t stop = bp_indptr[static_cast<std::size_t>(row + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t col = bp_indices[static_cast<std::size_t>(p)];
      if (reached_right[static_cast<std::size_t>(col)] ||
          match_left[static_cast<std::size_t>(row)] == col) {
        continue;
      }
      reached_right[static_cast<std::size_t>(col)] = 1;
      const int64_t partner = match_right[static_cast<std::size_t>(col)];
      if (partner >= 0 && !reached_left[static_cast<std::size_t>(partner)]) {
        reached_left[static_cast<std::size_t>(partner)] = 1;
        stack.push_back(partner);
      }
    }
  }

  for (int64_t r = 0; r < n_first; ++r) {
    if (!reached_left[static_cast<std::size_t>(r)]) {
      separator.push_back(first[static_cast<std::size_t>(r)]);
    }
  }
  for (int64_t c = 0; c < n_second; ++c) {
    if (reached_right[static_cast<std::size_t>(c)]) {
      separator.push_back(second[static_cast<std::size_t>(c)]);
    }
  }
  std::sort(separator.begin(), separator.end());
  return true;
}

// Exact rational comparison num1/den1 < num2/den2 for positive int64 values.
inline bool rational_less(int64_t num1, int64_t den1, int64_t num2, int64_t den2) noexcept {
#if defined(__SIZEOF_INT128__)
  return static_cast<__int128>(num1) * static_cast<__int128>(den2) <
         static_cast<__int128>(num2) * static_cast<__int128>(den1);
#else
  return static_cast<long double>(num1) * static_cast<long double>(den2) <
         static_cast<long double>(num2) * static_cast<long double>(den1);
#endif
}

struct SplitResult {
  bool found = false;
  std::vector<int64_t> first;
  std::vector<int64_t> second;
  std::vector<int64_t> separator;
};

bool covered_split(const std::vector<int64_t>& first, const std::vector<int64_t>& second,
                   const SymGraph& graph, std::vector<int64_t>& local_map, WorkMeter& meter,
                   SplitResult& out) {
  out.found = false;
  int64_t first_deg_sum = 0;
  for (int64_t v : first) {
    first_deg_sum += graph.degree[static_cast<std::size_t>(v)];
  }
  if (!meter.add(first_deg_sum)) return false;

  for (int64_t v : second) {
    local_map[static_cast<std::size_t>(v)] = 1;
  }
  std::vector<int64_t> cross_src;
  std::vector<int64_t> cross_dst;
  for (int64_t u : first) {
    const int64_t start = graph.indptr[static_cast<std::size_t>(u)];
    const int64_t stop = graph.indptr[static_cast<std::size_t>(u + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t w = graph.indices[static_cast<std::size_t>(p)];
      if (local_map[static_cast<std::size_t>(w)] == 1) {
        cross_src.push_back(u);
        cross_dst.push_back(w);
      }
    }
  }
  for (int64_t v : second) {
    local_map[static_cast<std::size_t>(v)] = -1;
  }

  if (!cut_cover(cross_src, cross_dst, meter, out.separator)) return false;

  for (int64_t v : out.separator) {
    local_map[static_cast<std::size_t>(v)] = 2;
  }
  out.first.clear();
  out.second.clear();
  for (int64_t v : first) {
    if (local_map[static_cast<std::size_t>(v)] != 2) out.first.push_back(v);
  }
  for (int64_t v : second) {
    if (local_map[static_cast<std::size_t>(v)] != 2) out.second.push_back(v);
  }
  for (int64_t v : out.separator) {
    local_map[static_cast<std::size_t>(v)] = -1;
  }
  out.found = !out.first.empty() && !out.second.empty();
  return true;
}

bool level_split(const std::vector<int64_t>& vertices, const SymGraph& graph,
                 std::vector<int64_t>& local_map, WorkMeter& meter, SplitResult& out) {
  out.found = false;
  SymGraph induced;
  induce_subgraph(graph, vertices, local_map, induced);
  const int64_t total = induced.size;

  int64_t every = 0;
  for (int64_t v : vertices) {
    every += graph.degree[static_cast<std::size_t>(v)];
  }
  if (!meter.add(every)) return false;

  int64_t start_node = 0;
  for (int64_t i = 1; i < total; ++i) {
    if (induced.degree[static_cast<std::size_t>(i)] <
        induced.degree[static_cast<std::size_t>(start_node)]) {
      start_node = i;
    }
  }
  std::vector<int64_t> distances;
  std::vector<int64_t> queue_buf;
  queue_buf.reserve(static_cast<std::size_t>(total));
  bfs_distances(induced, start_node, distances, queue_buf);
  if (!meter.add(every)) return false;

  std::vector<int64_t> cand_distances;
  while (true) {
    int64_t depth = 0;
    for (int64_t d : distances) {
      if (d > depth) depth = d;
    }
    int64_t deepest_deg_sum = 0;
    int64_t candidate = -1;
    int64_t best_cand_deg = std::numeric_limits<int64_t>::max();
    for (int64_t i = 0; i < total; ++i) {
      if (distances[static_cast<std::size_t>(i)] == depth) {
        deepest_deg_sum +=
            graph.degree[static_cast<std::size_t>(vertices[static_cast<std::size_t>(i)])];
        const int64_t deg = induced.degree[static_cast<std::size_t>(i)];
        if (deg < best_cand_deg) {
          best_cand_deg = deg;
          candidate = i;
        }
      }
    }
    if (!meter.add(deepest_deg_sum)) return false;
    bfs_distances(induced, candidate, cand_distances, queue_buf);
    if (!meter.add(every)) return false;
    int64_t cand_depth = 0;
    for (int64_t d : cand_distances) {
      if (d > cand_depth) cand_depth = d;
    }
    if (cand_depth <= depth) break;
    distances.swap(cand_distances);
  }

  int64_t max_level = 0;
  for (int64_t d : distances) {
    if (d > max_level) max_level = d;
  }
  const int64_t num_levels = max_level + 1;
  std::vector<int64_t> counts(static_cast<std::size_t>(num_levels), 0);
  std::vector<int64_t> level_full_deg(static_cast<std::size_t>(num_levels), 0);
  for (int64_t i = 0; i < total; ++i) {
    const auto lv = static_cast<std::size_t>(distances[static_cast<std::size_t>(i)]);
    ++counts[lv];
    level_full_deg[lv] +=
        graph.degree[static_cast<std::size_t>(vertices[static_cast<std::size_t>(i)])];
  }
  std::vector<int64_t> prefix(static_cast<std::size_t>(num_levels), 0);
  std::vector<int64_t> prefix_degree(static_cast<std::size_t>(num_levels), 0);
  prefix[0] = counts[0];
  prefix_degree[0] = level_full_deg[0];
  for (int64_t lv = 1; lv < num_levels; ++lv) {
    prefix[static_cast<std::size_t>(lv)] =
        prefix[static_cast<std::size_t>(lv - 1)] + counts[static_cast<std::size_t>(lv)];
    prefix_degree[static_cast<std::size_t>(lv)] = prefix_degree[static_cast<std::size_t>(lv - 1)] +
                                                  level_full_deg[static_cast<std::size_t>(lv)];
  }

  std::vector<int64_t> balanced;
  const int64_t quarter = total / 4;
  for (int64_t cut = 0; cut < num_levels - 1; ++cut) {
    const int64_t smaller = std::min(prefix[static_cast<std::size_t>(cut)],
                                     total - prefix[static_cast<std::size_t>(cut)]);
    if (smaller >= quarter) {
      balanced.push_back(cut);
    }
  }
  if (balanced.empty() && num_levels > 1) {
    int64_t best_cut = 0;
    int64_t best_smaller = -1;
    for (int64_t cut = 0; cut < num_levels - 1; ++cut) {
      const int64_t smaller = std::min(prefix[static_cast<std::size_t>(cut)],
                                       total - prefix[static_cast<std::size_t>(cut)]);
      if (smaller > best_smaller) {
        best_smaller = smaller;
        best_cut = cut;
      }
    }
    balanced.push_back(best_cut);
  }
  if (balanced.empty()) return true;

  // Group rising edges (u -> w with dist[w] == dist[u] + 1) by dist[u].
  std::vector<int64_t> edge_counts(static_cast<std::size_t>(num_levels - 1), 0);
  for (int64_t u = 0; u < total; ++u) {
    const int64_t du = distances[static_cast<std::size_t>(u)];
    if (du >= num_levels - 1) continue;
    const int64_t start = induced.indptr[static_cast<std::size_t>(u)];
    const int64_t stop = induced.indptr[static_cast<std::size_t>(u + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t w = induced.indices[static_cast<std::size_t>(p)];
      if (distances[static_cast<std::size_t>(w)] == du + 1) {
        ++edge_counts[static_cast<std::size_t>(du)];
      }
    }
  }
  std::vector<int64_t> edge_ptr(static_cast<std::size_t>(num_levels), 0);
  for (int64_t lv = 0; lv < num_levels - 1; ++lv) {
    edge_ptr[static_cast<std::size_t>(lv + 1)] =
        edge_ptr[static_cast<std::size_t>(lv)] + edge_counts[static_cast<std::size_t>(lv)];
  }
  const int64_t total_rising = edge_ptr[static_cast<std::size_t>(num_levels - 1)];
  std::vector<int64_t> edge_lo(static_cast<std::size_t>(total_rising));
  std::vector<int64_t> edge_hi(static_cast<std::size_t>(total_rising));
  std::vector<int64_t> edge_cur = edge_ptr;
  for (int64_t u = 0; u < total; ++u) {
    const int64_t du = distances[static_cast<std::size_t>(u)];
    if (du >= num_levels - 1) continue;
    const int64_t start = induced.indptr[static_cast<std::size_t>(u)];
    const int64_t stop = induced.indptr[static_cast<std::size_t>(u + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t w = induced.indices[static_cast<std::size_t>(p)];
      if (distances[static_cast<std::size_t>(w)] == du + 1) {
        const auto pos = static_cast<std::size_t>(edge_cur[static_cast<std::size_t>(du)]++);
        edge_lo[pos] = vertices[static_cast<std::size_t>(u)];
        edge_hi[pos] = vertices[static_cast<std::size_t>(w)];
      }
    }
  }

  bool has_best = false;
  int64_t best_num = 0;
  int64_t best_den = 1;
  int64_t best_cut = 0;
  std::vector<int64_t> best_separator;
  std::vector<int64_t> cut_src;
  std::vector<int64_t> cut_dst;
  std::vector<int64_t> cand_sep;

  for (int64_t cut : balanced) {
    if (!meter.add(prefix_degree[static_cast<std::size_t>(cut)])) return false;
    const int64_t e_start = edge_ptr[static_cast<std::size_t>(cut)];
    const int64_t e_stop = edge_ptr[static_cast<std::size_t>(cut + 1)];
    cut_src.assign(edge_lo.begin() + static_cast<std::ptrdiff_t>(e_start),
                   edge_lo.begin() + static_cast<std::ptrdiff_t>(e_stop));
    cut_dst.assign(edge_hi.begin() + static_cast<std::ptrdiff_t>(e_start),
                   edge_hi.begin() + static_cast<std::ptrdiff_t>(e_stop));
    if (!cut_cover(cut_src, cut_dst, meter, cand_sep)) return false;

    int64_t below_sep = 0;
    for (int64_t s : cand_sep) {
      const auto pos = static_cast<std::size_t>(
          std::lower_bound(vertices.begin(), vertices.end(), s) - vertices.begin());
      if (distances[pos] <= cut) ++below_sep;
    }
    const int64_t sep_sz = static_cast<int64_t>(cand_sep.size());
    const int64_t kept_first = prefix[static_cast<std::size_t>(cut)] - below_sep;
    const int64_t kept_second =
        total - prefix[static_cast<std::size_t>(cut)] - (sep_sz - below_sep);
    if (kept_first <= 0 || kept_second <= 0) continue;
    const int64_t denom = std::min(kept_first, kept_second);
    if (!has_best || rational_less(sep_sz, denom, best_num, best_den)) {
      has_best = true;
      best_num = sep_sz;
      best_den = denom;
      best_cut = cut;
      best_separator = cand_sep;
    }
  }

  if (!has_best) return true;
  out.separator = std::move(best_separator);
  for (int64_t v : out.separator) {
    local_map[static_cast<std::size_t>(v)] = 2;
  }
  out.first.clear();
  out.second.clear();
  for (int64_t i = 0; i < total; ++i) {
    const int64_t v = vertices[static_cast<std::size_t>(i)];
    if (local_map[static_cast<std::size_t>(v)] == 2) continue;
    if (distances[static_cast<std::size_t>(i)] <= best_cut) {
      out.first.push_back(v);
    } else {
      out.second.push_back(v);
    }
  }
  for (int64_t v : out.separator) {
    local_map[static_cast<std::size_t>(v)] = -1;
  }
  out.found = true;
  return true;
}

bool geometric_split(const std::vector<int64_t>& vertices, const double* coordinates,
                     int64_t coord_dim, const SymGraph& graph, std::vector<int64_t>& local_map,
                     WorkMeter& meter, SplitResult& out) {
  const auto n = static_cast<int64_t>(vertices.size());
  if (!meter.add(n * (coord_dim + integer_sqrt_floor(n) + 1))) return false;

  int64_t best_axis = 0;
  double best_span = -1.0;
  for (int64_t axis = 0; axis < coord_dim; ++axis) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -std::numeric_limits<double>::infinity();
    for (int64_t v : vertices) {
      const double val = coordinates[static_cast<std::size_t>(v * coord_dim + axis)];
      if (val < lo) lo = val;
      if (val > hi) hi = val;
    }
    const double span = hi - lo;
    if (span > best_span) {
      best_span = span;
      best_axis = axis;
    }
  }

  std::vector<int64_t> ranked = vertices;
  std::sort(ranked.begin(), ranked.end(), [&](int64_t a, int64_t b) {
    const double va = coordinates[static_cast<std::size_t>(a * coord_dim + best_axis)];
    const double vb = coordinates[static_cast<std::size_t>(b * coord_dim + best_axis)];
    return va < vb || (va == vb && a < b);
  });
  const std::size_t half = ranked.size() / 2;
  std::vector<int64_t> first(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(half));
  std::vector<int64_t> second(ranked.begin() + static_cast<std::ptrdiff_t>(half), ranked.end());
  std::sort(first.begin(), first.end());
  std::sort(second.begin(), second.end());
  return covered_split(first, second, graph, local_map, meter, out);
}

bool find_components(const std::vector<int64_t>& vertices, const SymGraph& graph,
                     std::vector<int64_t>& local_map, WorkMeter& meter,
                     std::vector<std::vector<int64_t>>& components) {
  int64_t deg_sum = 0;
  for (int64_t v : vertices) {
    deg_sum += graph.degree[static_cast<std::size_t>(v)];
  }
  if (!meter.add(deg_sum)) return false;

  SymGraph induced;
  induce_subgraph(graph, vertices, local_map, induced);
  const auto total = static_cast<int64_t>(vertices.size());
  std::vector<int64_t> labels(static_cast<std::size_t>(total), -1);
  std::vector<int64_t> queue;
  queue.reserve(static_cast<std::size_t>(total));
  components.clear();

  for (int64_t start = 0; start < total; ++start) {
    if (labels[static_cast<std::size_t>(start)] >= 0) continue;
    const auto comp_id = static_cast<int64_t>(components.size());
    components.emplace_back();
    auto& comp = components.back();
    labels[static_cast<std::size_t>(start)] = comp_id;
    queue.clear();
    queue.push_back(start);
    std::size_t head = 0;
    while (head < queue.size()) {
      const int64_t u = queue[head++];
      comp.push_back(vertices[static_cast<std::size_t>(u)]);
      const int64_t e_start = induced.indptr[static_cast<std::size_t>(u)];
      const int64_t e_stop = induced.indptr[static_cast<std::size_t>(u + 1)];
      for (int64_t p = e_start; p < e_stop; ++p) {
        const int64_t w = induced.indices[static_cast<std::size_t>(p)];
        if (labels[static_cast<std::size_t>(w)] < 0) {
          labels[static_cast<std::size_t>(w)] = comp_id;
          queue.push_back(w);
        }
      }
    }
    std::sort(comp.begin(), comp.end());
  }
  return true;
}

}  // namespace

// Iterative Hopcroft-Karp maximum bipartite matching.
int64_t hopcroft_karp_matching(int64_t n_left, int64_t n_right, const int64_t* indptr,
                               const int64_t* indices, int64_t* match_left, int64_t* match_right) {
  std::fill(match_left, match_left + n_left, -1);
  std::fill(match_right, match_right + n_right, -1);
  if (n_left == 0 || n_right == 0) return 0;

  // Fast greedy initial matching.
  int64_t matched = 0;
  for (int64_t u = 0; u < n_left; ++u) {
    for (int64_t p = indptr[u]; p < indptr[u + 1]; ++p) {
      const int64_t v = indices[p];
      if (match_right[v] < 0) {
        match_left[u] = v;
        match_right[v] = u;
        ++matched;
        break;
      }
    }
  }

  constexpr int64_t kInf = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> dist(static_cast<std::size_t>(n_left));
  std::vector<int64_t> queue;
  queue.reserve(static_cast<std::size_t>(n_left));
  std::vector<int64_t> next_edge(static_cast<std::size_t>(n_left));

  struct Frame {
    int64_t u;
    int64_t matched_v;
  };
  std::vector<Frame> stack;

  while (true) {
    // BFS to build shortest augmenting path layers.
    queue.clear();
    int64_t shortest_free = kInf;
    for (int64_t u = 0; u < n_left; ++u) {
      if (match_left[u] < 0) {
        dist[static_cast<std::size_t>(u)] = 0;
        queue.push_back(u);
      } else {
        dist[static_cast<std::size_t>(u)] = kInf;
      }
    }
    std::size_t head = 0;
    while (head < queue.size()) {
      const int64_t u = queue[head++];
      const int64_t du = dist[static_cast<std::size_t>(u)];
      if (du >= shortest_free) continue;
      for (int64_t p = indptr[u]; p < indptr[u + 1]; ++p) {
        const int64_t v = indices[p];
        const int64_t u2 = match_right[v];
        if (u2 < 0) {
          shortest_free = du + 1;
        } else if (dist[static_cast<std::size_t>(u2)] == kInf) {
          dist[static_cast<std::size_t>(u2)] = du + 1;
          queue.push_back(u2);
        }
      }
    }
    if (shortest_free == kInf) break;

    for (int64_t u = 0; u < n_left; ++u) {
      next_edge[static_cast<std::size_t>(u)] = indptr[u];
    }

    // Iterative DFS with current-arc pointer for vertex-disjoint augmenting paths.
    for (int64_t root = 0; root < n_left; ++root) {
      if (match_left[root] >= 0) continue;
      stack.clear();
      stack.push_back({root, -1});
      bool augmented = false;
      while (!stack.empty()) {
        auto& top = stack.back();
        const int64_t u = top.u;
        int64_t& p = next_edge[static_cast<std::size_t>(u)];
        const int64_t stop = indptr[u + 1];
        bool pushed = false;
        while (p < stop) {
          const int64_t v = indices[p++];
          const int64_t u2 = match_right[v];
          if (u2 < 0) {
            // Found augmenting path! Flip edges back up the stack.
            top.matched_v = v;
            for (const Frame& f : stack) {
              match_left[f.u] = f.matched_v;
              match_right[f.matched_v] = f.u;
            }
            ++matched;
            augmented = true;
            break;
          }
          if (dist[static_cast<std::size_t>(u2)] == dist[static_cast<std::size_t>(u)] + 1) {
            top.matched_v = v;
            stack.push_back({u2, -1});
            pushed = true;
            break;
          }
        }
        if (augmented) break;
        if (!pushed) {
          dist[static_cast<std::size_t>(u)] = kInf;
          stack.pop_back();
        }
      }
    }
  }
  return matched;
}

int32_t sparse_amd_impl(int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
                        int64_t work_limit, int64_t* out_permutation, int64_t* out_work,
                        int32_t* out_refusal_kind) {
  if (!validate_csr_basic(size, size, indptr, indices, nnz) || out_work == nullptr ||
      out_refusal_kind == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && out_permutation == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_NONE;
  *out_work = 0;
  if (size == 0) return PHX_COMPUTE_OK;

  WorkMeter meter{work_limit, 0, false};
  SymGraph sym;
  if (!build_symmetric_graph(size, indptr, indices, nnz, meter, sym)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  std::vector<int64_t> order;
  if (!symmetric_minimum_degree(sym, meter, order)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  std::copy(order.begin(), order.end(), out_permutation);
  *out_work = meter.total;
  return PHX_COMPUTE_OK;
}

int32_t sparse_colamd_impl(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                           const int64_t* indices, int64_t nnz, int64_t work_limit,
                           int64_t* out_permutation, int64_t* out_work, int32_t* out_refusal_kind) {
  if (!validate_csr_basic(n_rows, n_cols, indptr, indices, nnz) || out_work == nullptr ||
      out_refusal_kind == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (n_cols > 0 && out_permutation == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_NONE;
  *out_work = 0;
  if (n_cols == 0) return PHX_COMPUTE_OK;

  WorkMeter meter{work_limit, 0, false};
  const int64_t dense = dense_threshold(n_cols);

  // Deduplicate each row, drop dense rows, and count retained column frequencies.
  std::vector<std::vector<int64_t>> unique_rows;
  unique_rows.reserve(static_cast<std::size_t>(n_rows));
  std::vector<int64_t> col_counts(static_cast<std::size_t>(n_cols), 0);
  std::vector<int64_t> row_buf;
  for (int64_t r = 0; r < n_rows; ++r) {
    const int64_t start = indptr[r];
    const int64_t stop = indptr[r + 1];
    row_buf.assign(indices + start, indices + stop);
    std::sort(row_buf.begin(), row_buf.end());
    row_buf.erase(std::unique(row_buf.begin(), row_buf.end()), row_buf.end());
    const auto len = static_cast<int64_t>(row_buf.size());
    if (len <= dense) {
      for (int64_t c : row_buf) {
        ++col_counts[static_cast<std::size_t>(c)];
      }
      unique_rows.push_back(row_buf);
    }
  }
  std::vector<int64_t> postponed;
  std::vector<uint8_t> is_postponed(static_cast<std::size_t>(n_cols), 0);
  for (int64_t c = 0; c < n_cols; ++c) {
    if (col_counts[static_cast<std::size_t>(c)] > dense) {
      postponed.push_back(c);
      is_postponed[static_cast<std::size_t>(c)] = 1;
    }
  }

  const auto n_retained = static_cast<int64_t>(unique_rows.size());
  std::vector<std::vector<int64_t>> retained(static_cast<std::size_t>(n_retained));
  for (int64_t e = 0; e < n_retained; ++e) {
    const auto se = static_cast<std::size_t>(e);
    auto& row = retained[se];
    row.reserve(unique_rows[se].size());
    for (int64_t c : unique_rows[se]) {
      if (!is_postponed[static_cast<std::size_t>(c)]) {
        row.push_back(c);
      }
    }
  }

  QuotientGraph graph;
  graph.init(n_cols, n_retained, postponed);
  for (int64_t e = 0; e < n_retained; ++e) {
    const auto se = static_cast<std::size_t>(e);
    const auto& row = retained[se];
    if (!meter.add(static_cast<int64_t>(row.size()))) {
      *out_work = meter.total;
      *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    if (row.size() < 2) continue;
    graph.element_vars[se] = row;
    graph.element_weight[se] = static_cast<int64_t>(row.size());
    graph.element_alive[se] = 1;
    for (int64_t c : row) {
      graph.var_elements[static_cast<std::size_t>(c)].push_back(e);
    }
  }

  // Exact initial column degrees in R^T R over retained rows.
  std::vector<std::vector<int64_t>> col_rows(static_cast<std::size_t>(n_cols));
  for (int64_t e = 0; e < n_retained; ++e) {
    for (int64_t c : retained[static_cast<std::size_t>(e)]) {
      col_rows[static_cast<std::size_t>(c)].push_back(e);
    }
  }
  std::vector<int64_t> degree(static_cast<std::size_t>(n_cols), 0);
  std::vector<int64_t> seen(static_cast<std::size_t>(n_cols), -1);
  int64_t gram_nnz = 0;
  for (int64_t c = 0; c < n_cols; ++c) {
    int64_t count = 0;
    for (int64_t e : col_rows[static_cast<std::size_t>(c)]) {
      for (int64_t c2 : retained[static_cast<std::size_t>(e)]) {
        if (seen[static_cast<std::size_t>(c2)] != c) {
          seen[static_cast<std::size_t>(c2)] = c;
          ++count;
        }
      }
    }
    gram_nnz += count;
    const int64_t has_diag = (seen[static_cast<std::size_t>(c)] == c) ? 1 : 0;
    degree[static_cast<std::size_t>(c)] = count - has_diag;
  }
  if (!meter.add(gram_nnz)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }

  std::vector<int64_t> order;
  if (!minimum_degree_order(graph, degree, postponed, n_retained, meter, order)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  std::copy(order.begin(), order.end(), out_permutation);
  *out_work = meter.total;
  return PHX_COMPUTE_OK;
}

int32_t sparse_rcm_impl(int64_t size, const int64_t* indptr, const int64_t* indices, int64_t nnz,
                        int64_t work_limit, int64_t* out_permutation, int64_t* out_work,
                        int32_t* out_refusal_kind) {
  if (!validate_csr_basic(size, size, indptr, indices, nnz) || out_work == nullptr ||
      out_refusal_kind == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && out_permutation == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_NONE;
  *out_work = 0;
  if (size == 0) return PHX_COMPUTE_OK;

  WorkMeter meter{work_limit, 0, false};
  SymGraph sym;
  if (!build_symmetric_graph(size, indptr, indices, nnz, meter, sym)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }

  // Sort vertices by ascending (degree, index) for deterministic component starts.
  std::vector<int64_t> by_degree(static_cast<std::size_t>(size));
  for (int64_t i = 0; i < size; ++i)
    by_degree[static_cast<std::size_t>(i)] = i;
  std::sort(by_degree.begin(), by_degree.end(), [&](int64_t a, int64_t b) {
    const int64_t da = sym.degree[static_cast<std::size_t>(a)];
    const int64_t db = sym.degree[static_cast<std::size_t>(b)];
    return da < db || (da == db && a < b);
  });

  // Pre-sort each node's adjacency list by ascending (degree, neighbor) for Cuthill-McKee.
  std::vector<int64_t> adj_by_deg = sym.indices;
  for (int64_t u = 0; u < size; ++u) {
    auto begin =
        adj_by_deg.begin() + static_cast<std::ptrdiff_t>(sym.indptr[static_cast<std::size_t>(u)]);
    auto end = adj_by_deg.begin() +
               static_cast<std::ptrdiff_t>(sym.indptr[static_cast<std::size_t>(u + 1)]);
    std::sort(begin, end, [&](int64_t a, int64_t b) {
      const int64_t da = sym.degree[static_cast<std::size_t>(a)];
      const int64_t db = sym.degree[static_cast<std::size_t>(b)];
      return da < db || (da == db && a < b);
    });
  }

  std::vector<uint8_t> visited(static_cast<std::size_t>(size), 0);
  std::vector<int64_t> order;
  order.reserve(static_cast<std::size_t>(size));
  std::vector<int64_t> dist(static_cast<std::size_t>(size), -1);
  std::vector<int64_t> bfs_q;
  bfs_q.reserve(static_cast<std::size_t>(size));

  for (int64_t seed : by_degree) {
    if (visited[static_cast<std::size_t>(seed)]) continue;
    // George-Liu pseudo-peripheral root inside this component.
    int64_t root = seed;
    int64_t best_depth = -1;
    while (true) {
      bfs_q.clear();
      dist[static_cast<std::size_t>(root)] = 0;
      bfs_q.push_back(root);
      int64_t max_d = 0;
      std::size_t head = 0;
      while (head < bfs_q.size()) {
        const int64_t u = bfs_q[head++];
        const int64_t du = dist[static_cast<std::size_t>(u)];
        if (du > max_d) max_d = du;
        const int64_t start = sym.indptr[static_cast<std::size_t>(u)];
        const int64_t stop = sym.indptr[static_cast<std::size_t>(u + 1)];
        for (int64_t p = start; p < stop; ++p) {
          const int64_t w = sym.indices[static_cast<std::size_t>(p)];
          if (dist[static_cast<std::size_t>(w)] < 0) {
            dist[static_cast<std::size_t>(w)] = du + 1;
            bfs_q.push_back(w);
          }
        }
      }
      int64_t next_root = root;
      int64_t min_deg = std::numeric_limits<int64_t>::max();
      for (int64_t u : bfs_q) {
        if (dist[static_cast<std::size_t>(u)] == max_d) {
          const int64_t deg = sym.degree[static_cast<std::size_t>(u)];
          if (deg < min_deg || (deg == min_deg && u < next_root)) {
            min_deg = deg;
            next_root = u;
          }
        }
        dist[static_cast<std::size_t>(u)] = -1;
      }
      if (max_d <= best_depth) break;
      best_depth = max_d;
      root = next_root;
    }

    // Cuthill-McKee BFS from root.
    const std::size_t comp_start = order.size();
    visited[static_cast<std::size_t>(root)] = 1;
    order.push_back(root);
    for (std::size_t cur = comp_start; cur < order.size(); ++cur) {
      const int64_t u = order[cur];
      const int64_t start = sym.indptr[static_cast<std::size_t>(u)];
      const int64_t stop = sym.indptr[static_cast<std::size_t>(u + 1)];
      for (int64_t p = start; p < stop; ++p) {
        const int64_t w = adj_by_deg[static_cast<std::size_t>(p)];
        if (!visited[static_cast<std::size_t>(w)]) {
          visited[static_cast<std::size_t>(w)] = 1;
          order.push_back(w);
        }
      }
    }
  }

  std::reverse(order.begin(), order.end());
  std::copy(order.begin(), order.end(), out_permutation);
  *out_work = meter.total;
  return PHX_COMPUTE_OK;
}

int32_t sparse_nested_dissection_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, const double* coordinates, int64_t coord_dim,
                                      int64_t leaf_capacity, int64_t separator_capacity,
                                      int64_t work_limit, int64_t* out_permutation,
                                      int64_t* out_separator_sizes, int64_t* out_num_separators,
                                      int64_t* out_leaf_sizes, int64_t* out_num_leaves,
                                      int64_t* out_work, int32_t* out_refusal_kind,
                                      int64_t* out_refusal_value) {
  if (!validate_csr_basic(size, size, indptr, indices, nnz) || leaf_capacity < 1 ||
      separator_capacity < 1 || out_num_separators == nullptr || out_num_leaves == nullptr ||
      out_work == nullptr || out_refusal_kind == nullptr || out_refusal_value == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 &&
      (out_permutation == nullptr || out_separator_sizes == nullptr || out_leaf_sizes == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (coordinates != nullptr) {
    if (coord_dim < 1 || !addressable(size, coord_dim, sizeof(double))) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int64_t total_coords = size * coord_dim;
    for (int64_t i = 0; i < total_coords; ++i) {
      if (!std::isfinite(coordinates[static_cast<std::size_t>(i)])) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
    }
  }

  *out_num_separators = 0;
  *out_num_leaves = 0;
  *out_work = 0;
  *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_NONE;
  *out_refusal_value = 0;
  if (size == 0) return PHX_COMPUTE_OK;

  WorkMeter meter{work_limit, 0, false};
  SymGraph graph;
  if (!build_symmetric_graph(size, indptr, indices, nnz, meter, graph)) {
    *out_work = meter.total;
    *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
    *out_refusal_value = meter.total;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }

  struct Task {
    bool emit;
    std::vector<int64_t> vertices;
  };
  std::vector<Task> stack;
  {
    std::vector<int64_t> all(static_cast<std::size_t>(size));
    for (int64_t i = 0; i < size; ++i)
      all[static_cast<std::size_t>(i)] = i;
    stack.push_back({false, std::move(all)});
  }

  std::vector<int64_t> local_map(static_cast<std::size_t>(size), -1);
  std::vector<int64_t> order;
  order.reserve(static_cast<std::size_t>(size));
  std::vector<int64_t> sep_sizes;
  std::vector<int64_t> leaf_sizes;
  std::vector<std::vector<int64_t>> components;
  SplitResult split;
  SymGraph leaf_induced;
  std::vector<int64_t> leaf_order;

  while (!stack.empty()) {
    Task task = std::move(stack.back());
    stack.pop_back();
    if (task.emit) {
      order.insert(order.end(), task.vertices.begin(), task.vertices.end());
      continue;
    }

    if (static_cast<int64_t>(task.vertices.size()) > leaf_capacity) {
      if (!find_components(task.vertices, graph, local_map, meter, components)) {
        *out_work = meter.total;
        *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
        *out_refusal_value = meter.total;
        return PHX_COMPUTE_CAPACITY_EXCEEDED;
      }
      if (components.size() > 1) {
        for (std::size_t k = components.size(); k > 0; --k) {
          stack.push_back({false, std::move(components[k - 1])});
        }
        continue;
      }

      const bool split_ok = (coordinates == nullptr)
                                ? level_split(task.vertices, graph, local_map, meter, split)
                                : geometric_split(task.vertices, coordinates, coord_dim, graph,
                                                  local_map, meter, split);
      if (!split_ok) {
        *out_work = meter.total;
        *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
        *out_refusal_value = meter.total;
        return PHX_COMPUTE_CAPACITY_EXCEEDED;
      }
      if (split.found) {
        const auto sep_sz = static_cast<int64_t>(split.separator.size());
        if (sep_sz > separator_capacity) {
          *out_work = meter.total;
          *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_SEPARATOR;
          *out_refusal_value = sep_sz;
          return PHX_COMPUTE_CAPACITY_EXCEEDED;
        }
        sep_sizes.push_back(sep_sz);
        stack.push_back({true, std::move(split.separator)});
        stack.push_back({false, std::move(split.second)});
        stack.push_back({false, std::move(split.first)});
        continue;
      }
    }

    leaf_sizes.push_back(static_cast<int64_t>(task.vertices.size()));
    int64_t deg_sum = 0;
    for (int64_t v : task.vertices) {
      deg_sum += graph.degree[static_cast<std::size_t>(v)];
    }
    if (!meter.add(deg_sum)) {
      *out_work = meter.total;
      *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
      *out_refusal_value = meter.total;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    induce_subgraph(graph, task.vertices, local_map, leaf_induced);
    if (!symmetric_minimum_degree(leaf_induced, meter, leaf_order)) {
      *out_work = meter.total;
      *out_refusal_kind = PHX_SPARSE_ORDERING_REFUSAL_WORK;
      *out_refusal_value = meter.total;
      return PHX_COMPUTE_CAPACITY_EXCEEDED;
    }
    for (int64_t loc : leaf_order) {
      order.push_back(task.vertices[static_cast<std::size_t>(loc)]);
    }
  }

  std::copy(order.begin(), order.end(), out_permutation);
  std::copy(sep_sizes.begin(), sep_sizes.end(), out_separator_sizes);
  *out_num_separators = static_cast<int64_t>(sep_sizes.size());
  std::copy(leaf_sizes.begin(), leaf_sizes.end(), out_leaf_sizes);
  *out_num_leaves = static_cast<int64_t>(leaf_sizes.size());
  *out_work = meter.total;
  return PHX_COMPUTE_OK;
}

}  // namespace phx::compute::sparse
