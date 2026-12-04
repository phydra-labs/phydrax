//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 1 (Graph & TDA — CSR): Unified deterministic coloring kernels.
#include "phx_graph_tda_csr.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::FlatHashMap;
using phx::compute::FlatHashSet;
using phx::compute::guarded;

inline void ensure_stamp_size(std::vector<int64_t>& vec, std::size_t index, int64_t init) {
  if (index >= vec.size()) {
    std::size_t next = vec.empty() ? 64 : vec.size();
    while (next <= index) {
      next *= 2;
    }
    vec.resize(next, init);
  }
}

inline void ensure_i32_size(std::vector<int32_t>& vec, std::size_t index, int32_t init) {
  if (index >= vec.size()) {
    std::size_t next = vec.empty() ? 64 : vec.size();
    while (next <= index) {
      next *= 2;
    }
    vec.resize(next, init);
  }
}

int32_t validate_csr_hypergraph(int64_t num_items, int64_t num_resources,
                                const int64_t* item_offsets, const int32_t* item_resources,
                                int64_t& out_nnz) noexcept {
  if (num_items < 0 || num_resources < 0 || item_offsets == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!addressable(num_items + 1, 1, sizeof(int64_t)) ||
      !addressable(num_resources + 1, 1, sizeof(int64_t))) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (item_offsets[0] != 0) {
    return PHX_COMPUTE_INVALID_INPUT;
  }
  for (int64_t i = 0; i < num_items; ++i) {
    if (item_offsets[i + 1] < item_offsets[i]) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
  }
  const int64_t nnz = item_offsets[num_items];
  if (!addressable(nnz, 1, sizeof(int32_t))) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (nnz > 0 && item_resources == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  for (int64_t k = 0; k < nnz; ++k) {
    const int32_t r = item_resources[k];
    if (r < 0 || static_cast<int64_t>(r) >= num_resources) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
  }
  out_nnz = nnz;
  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_color_distance2_bipartite(
    int64_t num_vertices, int64_t num_groups, int64_t nnz, const int64_t* group_indices,
    const int64_t* vertex_indices, int32_t* out_colors, int32_t* out_num_colors) {
  return guarded([&]() -> int32_t {
    if (num_vertices < 0 || num_groups < 0 || nnz < 0 || out_num_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices > 0 && out_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nnz > 0 && (group_indices == nullptr || vertex_indices == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_vertices + 1, 1, sizeof(int64_t)) ||
        !addressable(num_groups + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_vertices > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto nv = static_cast<std::size_t>(num_vertices);
    const auto ng = static_cast<std::size_t>(num_groups);
    const auto ne = static_cast<std::size_t>(nnz);

    std::fill(out_colors, out_colors + nv, -1);
    if (ne == 0) {
      *out_num_colors = 0;
      return PHX_COMPUTE_OK;
    }

    std::vector<int64_t> vert_deg(nv, 0);
    std::vector<int64_t> group_deg(ng, 0);
    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t g = group_indices[k];
      const int64_t v = vertex_indices[k];
      if (g < 0 || g >= num_groups || v < 0 || v >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      ++vert_deg[static_cast<std::size_t>(v)];
      ++group_deg[static_cast<std::size_t>(g)];
    }

    // Build deduplicated CSR of memberships[v] -> unique groups.
    std::vector<int64_t> vert_offsets(nv + 1, 0);
    for (std::size_t v = 0; v < nv; ++v) {
      vert_offsets[v + 1] = vert_offsets[v] + vert_deg[v];
    }
    std::vector<int64_t> vert_cursor = vert_offsets;
    std::vector<int64_t> raw_vert_groups(ne);
    for (std::size_t k = 0; k < ne; ++k) {
      const auto v = static_cast<std::size_t>(vertex_indices[k]);
      raw_vert_groups[static_cast<std::size_t>(vert_cursor[v]++)] = group_indices[k];
    }
    std::vector<int64_t> dedup_vert_offsets(nv + 1, 0);
    std::vector<int64_t> vert_groups;
    vert_groups.reserve(ne);
    std::fill(group_deg.begin(), group_deg.end(), 0);
    for (std::size_t v = 0; v < nv; ++v) {
      auto begin = raw_vert_groups.begin() + static_cast<std::ptrdiff_t>(vert_offsets[v]);
      auto end = raw_vert_groups.begin() + static_cast<std::ptrdiff_t>(vert_offsets[v + 1]);
      std::sort(begin, end);
      end = std::unique(begin, end);
      vert_deg[v] = static_cast<int64_t>(end - begin);
      for (auto it = begin; it != end; ++it) {
        vert_groups.push_back(*it);
        ++group_deg[static_cast<std::size_t>(*it)];
      }
      dedup_vert_offsets[v + 1] = static_cast<int64_t>(vert_groups.size());
    }
    vert_offsets.swap(dedup_vert_offsets);

    // Preallocate flat color buffer per group (total pushes <= unique memberships).
    std::vector<int64_t> group_offsets(ng + 1, 0);
    for (std::size_t g = 0; g < ng; ++g) {
      group_offsets[g + 1] = group_offsets[g] + group_deg[g];
    }
    std::vector<int64_t> group_fill = group_offsets;
    std::vector<int32_t> group_color_buf(vert_groups.size(), -1);
    std::vector<int64_t> group_last_vertex(ng, -1);

    // Largest-degree-first ordering: (-len(memberships[v]), v) for active v.
    std::vector<int32_t> order;
    order.reserve(nv);
    for (std::size_t v = 0; v < nv; ++v) {
      if (vert_deg[v] > 0) {
        order.push_back(static_cast<int32_t>(v));
      }
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int64_t da = vert_deg[static_cast<std::size_t>(a)];
      const int64_t db = vert_deg[static_cast<std::size_t>(b)];
      if (da != db) return da > db;
      return a < b;
    });

    std::vector<int64_t> forbidden(std::min<std::size_t>(nv + 1, 1024), -1);
    int32_t max_color = -1;
    for (const int32_t v : order) {
      const auto vu = static_cast<std::size_t>(v);
      const int64_t begin = vert_offsets[vu];
      const int64_t end = vert_offsets[vu + 1];
      for (int64_t p = begin; p < end; ++p) {
        const auto g = static_cast<std::size_t>(vert_groups[static_cast<std::size_t>(p)]);
        const int64_t gb = group_offsets[g];
        const int64_t ge = group_fill[g];
        for (int64_t q = gb; q < ge; ++q) {
          const int32_t used = group_color_buf[static_cast<std::size_t>(q)];
          const auto cu = static_cast<std::size_t>(used);
          ensure_stamp_size(forbidden, cu, -1);
          forbidden[cu] = v;
        }
      }
      int32_t chosen = 0;
      while (static_cast<std::size_t>(chosen) < forbidden.size() &&
             forbidden[static_cast<std::size_t>(chosen)] == v) {
        ++chosen;
      }
      out_colors[vu] = chosen;
      if (chosen > max_color) {
        max_color = chosen;
      }
      for (int64_t p = begin; p < end; ++p) {
        const auto g = static_cast<std::size_t>(vert_groups[static_cast<std::size_t>(p)]);
        if (group_last_vertex[g] != v) {
          group_last_vertex[g] = v;
          group_color_buf[static_cast<std::size_t>(group_fill[g]++)] = chosen;
        }
      }
    }

    *out_num_colors = (max_color < 0) ? 0 : (max_color + 1);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_validate_ordinary_coloring(
    int64_t num_vertices, int64_t num_groups, int64_t nnz, const int64_t* group_indices,
    const int64_t* vertex_indices, const int32_t* colors, int32_t num_colors, int32_t* out_valid) {
  return guarded([&]() -> int32_t {
    if (num_vertices < 0 || num_groups < 0 || nnz < 0 || num_colors < 0 || out_valid == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices > 0 && colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nnz > 0 && (group_indices == nullptr || vertex_indices == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_groups + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t)) ||
        !addressable(num_colors, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (nnz == 0) {
      *out_valid = 1;
      return PHX_COMPUTE_OK;
    }

    const auto ng = static_cast<std::size_t>(num_groups);
    const auto ne = static_cast<std::size_t>(nnz);

    std::vector<int64_t> group_deg(ng, 0);
    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t g = group_indices[k];
      const int64_t v = vertex_indices[k];
      if (g < 0 || g >= num_groups || v < 0 || v >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const int32_t c = colors[static_cast<std::size_t>(v)];
      if (c < 0 || c >= num_colors) {
        *out_valid = 0;
        return PHX_COMPUTE_OK;
      }
      ++group_deg[static_cast<std::size_t>(g)];
    }

    std::vector<int64_t> offsets(ng + 1, 0);
    for (std::size_t g = 0; g < ng; ++g) {
      offsets[g + 1] = offsets[g] + group_deg[g];
    }
    std::vector<int64_t> cursor = offsets;
    std::vector<int64_t> group_vertices(ne);
    for (std::size_t k = 0; k < ne; ++k) {
      const auto g = static_cast<std::size_t>(group_indices[k]);
      group_vertices[static_cast<std::size_t>(cursor[g]++)] = vertex_indices[k];
    }

    std::vector<int64_t> seen_group(static_cast<std::size_t>(num_colors), -1);
    std::vector<int64_t> seen_vertex(static_cast<std::size_t>(num_colors), -1);
    for (std::size_t g = 0; g < ng; ++g) {
      const auto gi = static_cast<int64_t>(g);
      for (int64_t p = offsets[g]; p < offsets[g + 1]; ++p) {
        const int64_t v = group_vertices[static_cast<std::size_t>(p)];
        const auto c = static_cast<std::size_t>(colors[static_cast<std::size_t>(v)]);
        if (seen_group[c] == gi) {
          if (seen_vertex[c] != v) {
            *out_valid = 0;
            return PHX_COMPUTE_OK;
          }
        } else {
          seen_group[c] = gi;
          seen_vertex[c] = v;
        }
      }
    }

    *out_valid = 1;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_validate_symmetric_coloring(
    int64_t num_vertices, int64_t nnz, const int64_t* rows, const int64_t* cols,
    const int32_t* colors, const int32_t* gather_colors, const int32_t* gather_elements,
    int32_t num_colors, int32_t is_rev, int32_t* out_error_code) {
  return guarded([&]() -> int32_t {
    if (num_vertices < 0 || nnz < 0 || num_colors < 0 || out_error_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices > 0 && colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nnz > 0 && (rows == nullptr || cols == nullptr || gather_colors == nullptr ||
                    gather_elements == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_vertices + 1, 1, sizeof(int64_t)) ||
        !addressable(nnz, 1, sizeof(int64_t)) || !addressable(num_colors, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (nnz == 0) {
      *out_error_code = 0;
      return PHX_COMPUTE_OK;
    }

    const auto nv = static_cast<std::size_t>(num_vertices);
    const auto ne = static_cast<std::size_t>(nnz);
    const auto nc = static_cast<std::size_t>(num_colors);

    struct Query {
      int64_t entry_k;
      int32_t color;
      int64_t expected_vertex;
    };

    std::vector<int64_t> group_deg(nv, 0);
    std::vector<int64_t> query_deg(nv, 0);
    int64_t first_err1 = nnz;
    int64_t first_err2 = nnz;

    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t r = rows[k];
      const int64_t c = cols[k];
      if (r < 0 || r >= num_vertices || c < 0 || c >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const int64_t g = (is_rev != 0) ? c : r;
      ++group_deg[static_cast<std::size_t>(g)];

      const int32_t gc = gather_colors[k];
      const int32_t ge = gather_elements[k];
      const bool direct =
          (gc == colors[static_cast<std::size_t>(c)]) && (static_cast<int64_t>(ge) == r);
      const bool transposed =
          (gc == colors[static_cast<std::size_t>(r)]) && (static_cast<int64_t>(ge) == c);
      if (!direct && !transposed) {
        if (static_cast<int64_t>(k) < first_err1) {
          first_err1 = static_cast<int64_t>(k);
        }
      } else if (gc < 0 || gc >= num_colors || ge < 0 || static_cast<int64_t>(ge) >= num_vertices) {
        if (static_cast<int64_t>(k) < first_err2) {
          first_err2 = static_cast<int64_t>(k);
        }
      } else {
        ++query_deg[static_cast<std::size_t>(ge)];
      }
    }

    std::vector<int64_t> g_offsets(nv + 1, 0);
    std::vector<int64_t> q_offsets(nv + 1, 0);
    for (std::size_t i = 0; i < nv; ++i) {
      g_offsets[i + 1] = g_offsets[i] + group_deg[i];
      q_offsets[i + 1] = q_offsets[i] + query_deg[i];
    }

    std::vector<int64_t> g_cursor = g_offsets;
    std::vector<int64_t> g_vertices(ne);
    std::vector<int64_t> q_cursor = q_offsets;
    std::vector<Query> queries(static_cast<std::size_t>(q_offsets[nv]));

    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t r = rows[k];
      const int64_t c = cols[k];
      const int64_t g = (is_rev != 0) ? c : r;
      const int64_t v = (is_rev != 0) ? r : c;
      g_vertices[static_cast<std::size_t>(g_cursor[static_cast<std::size_t>(g)]++)] = v;

      const int32_t gc = gather_colors[k];
      const int32_t ge = gather_elements[k];
      const bool direct =
          (gc == colors[static_cast<std::size_t>(c)]) && (static_cast<int64_t>(ge) == r);
      const bool transposed =
          (gc == colors[static_cast<std::size_t>(r)]) && (static_cast<int64_t>(ge) == c);
      if ((direct || transposed) && gc >= 0 && gc < num_colors && ge >= 0 &&
          static_cast<int64_t>(ge) < num_vertices) {
        const int64_t expected_v = direct ? c : r;
        queries[static_cast<std::size_t>(q_cursor[static_cast<std::size_t>(ge)]++)] =
            Query{static_cast<int64_t>(k), gc, expected_v};
      }
    }

    std::vector<int64_t> seen_stamp(nc, -1);
    std::vector<int64_t> seen_count(nc, 0);
    std::vector<int64_t> seen_vertex(nc, -1);

    for (std::size_t g = 0; g < nv; ++g) {
      const auto gi = static_cast<int64_t>(g);
      for (int64_t p = g_offsets[g]; p < g_offsets[g + 1]; ++p) {
        const int64_t v = g_vertices[static_cast<std::size_t>(p)];
        const int32_t c = colors[static_cast<std::size_t>(v)];
        if (c < 0 || c >= num_colors) {
          continue;
        }
        const auto cu = static_cast<std::size_t>(c);
        if (seen_stamp[cu] != gi) {
          seen_stamp[cu] = gi;
          seen_count[cu] = 1;
          seen_vertex[cu] = v;
        } else if (seen_vertex[cu] != v) {
          ++seen_count[cu];
        }
      }
      for (int64_t q = q_offsets[g]; q < q_offsets[g + 1]; ++q) {
        const Query& qry = queries[static_cast<std::size_t>(q)];
        const auto cu = static_cast<std::size_t>(qry.color);
        if (seen_stamp[cu] != gi || seen_count[cu] != 1 || seen_vertex[cu] != qry.expected_vertex) {
          if (qry.entry_k < first_err2) {
            first_err2 = qry.entry_k;
          }
        }
      }
    }

    if (first_err1 < first_err2) {
      *out_error_code = 1;
    } else if (first_err2 < nnz) {
      *out_error_code = 2;
    } else {
      *out_error_code = 0;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_symmetric_star(int64_t num_vertices, int64_t nnz,
                                                         const int64_t* rows, const int64_t* cols,
                                                         int32_t* out_colors,
                                                         int32_t* out_gather_colors,
                                                         int32_t* out_gather_elements,
                                                         int32_t* out_num_colors) {
  return guarded([&]() -> int32_t {
    if (num_vertices < 0 || nnz < 0 || out_num_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_vertices > 0 && out_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nnz > 0 && (rows == nullptr || cols == nullptr || out_gather_colors == nullptr ||
                    out_gather_elements == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_vertices + 1, 1, sizeof(int64_t)) ||
        !addressable(nnz, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_vertices > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto nv = static_cast<std::size_t>(num_vertices);
    const auto ne = static_cast<std::size_t>(nnz);

    std::fill(out_colors, out_colors + nv, -1);
    if (ne == 0) {
      *out_num_colors = 0;
      return PHX_COMPUTE_OK;
    }

    std::vector<uint8_t> active(nv, 0);
    std::vector<int64_t> row_deg(nv, 0);
    std::vector<int64_t> upper_deg(nv, 0);
    std::vector<int64_t> lower_deg(nv, 0);

    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t r = rows[k];
      const int64_t c = cols[k];
      if (r < 0 || r >= num_vertices || c < 0 || c >= num_vertices) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      active[static_cast<std::size_t>(r)] = 1;
      active[static_cast<std::size_t>(c)] = 1;
      ++row_deg[static_cast<std::size_t>(r)];
      if (r < c) {
        ++upper_deg[static_cast<std::size_t>(r)];
      } else if (r > c) {
        ++lower_deg[static_cast<std::size_t>(c)];
      }
    }

    // Build upper-triangle CSR per row, sort & deduplicate, and verify symmetry
    // against lower-triangle entries.
    std::vector<int64_t> upper_offsets(nv + 1, 0);
    for (std::size_t r = 0; r < nv; ++r) {
      upper_offsets[r + 1] = upper_offsets[r] + upper_deg[r];
    }
    std::vector<int64_t> upper_cursor = upper_offsets;
    std::vector<int32_t> upper_cols(static_cast<std::size_t>(upper_offsets[nv]));
    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t r = rows[k];
      const int64_t c = cols[k];
      if (r < c) {
        upper_cols[static_cast<std::size_t>(upper_cursor[static_cast<std::size_t>(r)]++)] =
            static_cast<int32_t>(c);
      }
    }

    struct UndirEdge {
      int32_t u;
      int32_t v;
    };
    std::vector<int64_t> dedup_upper_offsets(nv + 1, 0);
    std::vector<int32_t> dedup_upper_cols;
    dedup_upper_cols.reserve(upper_cols.size());
    std::vector<UndirEdge> undir_edges;
    undir_edges.reserve(upper_cols.size());

    for (std::size_t r = 0; r < nv; ++r) {
      auto begin = upper_cols.begin() + static_cast<std::ptrdiff_t>(upper_offsets[r]);
      auto end = upper_cols.begin() + static_cast<std::ptrdiff_t>(upper_offsets[r + 1]);
      std::sort(begin, end);
      end = std::unique(begin, end);
      for (auto it = begin; it != end; ++it) {
        dedup_upper_cols.push_back(*it);
        undir_edges.push_back(UndirEdge{static_cast<int32_t>(r), *it});
      }
      dedup_upper_offsets[r + 1] = static_cast<int64_t>(dedup_upper_cols.size());
    }

    // Verify symmetry: every lower entry (r > c) exists in upper(c), and every
    // upper edge has at least one matching lower entry.
    std::vector<uint8_t> lower_seen(undir_edges.size(), 0);
    for (std::size_t k = 0; k < ne; ++k) {
      const int64_t r = rows[k];
      const int64_t c = cols[k];
      if (r > c) {
        const auto cu = static_cast<std::size_t>(c);
        const int64_t lb = dedup_upper_offsets[cu];
        const int64_t le = dedup_upper_offsets[cu + 1];
        auto begin = dedup_upper_cols.begin() + static_cast<std::ptrdiff_t>(lb);
        auto end = dedup_upper_cols.begin() + static_cast<std::ptrdiff_t>(le);
        auto it = std::lower_bound(begin, end, static_cast<int32_t>(r));
        if (it == end || *it != static_cast<int32_t>(r)) {
          return PHX_COMPUTE_INVALID_INPUT;
        }
        lower_seen[static_cast<std::size_t>(lb + (it - begin))] = 1;
      }
    }
    for (const uint8_t seen : lower_seen) {
      if (seen == 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
    }

    const std::size_t num_undir = undir_edges.size();
    std::vector<int64_t> off_deg(nv, 0);
    for (const UndirEdge& e : undir_edges) {
      ++off_deg[static_cast<std::size_t>(e.u)];
      ++off_deg[static_cast<std::size_t>(e.v)];
    }

    // Build undirected adjacency CSR storing (neighbor, edge_id), sorted by neighbor.
    struct AdjEntry {
      int32_t neighbor;
      int32_t edge_id;
    };
    std::vector<int64_t> adj_offsets(nv + 1, 0);
    for (std::size_t v = 0; v < nv; ++v) {
      adj_offsets[v + 1] = adj_offsets[v] + off_deg[v];
    }
    std::vector<int64_t> adj_cursor = adj_offsets;
    std::vector<AdjEntry> adj(static_cast<std::size_t>(adj_offsets[nv]));
    for (std::size_t eid = 0; eid < num_undir; ++eid) {
      const UndirEdge& e = undir_edges[eid];
      const auto eid32 = static_cast<int32_t>(eid);
      adj[static_cast<std::size_t>(adj_cursor[static_cast<std::size_t>(e.u)]++)] =
          AdjEntry{e.v, eid32};
      adj[static_cast<std::size_t>(adj_cursor[static_cast<std::size_t>(e.v)]++)] =
          AdjEntry{e.u, eid32};
    }
    for (std::size_t v = 0; v < nv; ++v) {
      std::sort(adj.begin() + static_cast<std::ptrdiff_t>(adj_offsets[v]),
                adj.begin() + static_cast<std::ptrdiff_t>(adj_offsets[v + 1]),
                [](const AdjEntry& a, const AdjEntry& b) { return a.neighbor < b.neighbor; });
    }

    // Order active vertices by LDF on off-diagonal degree: (-off_deg[v], v).
    std::vector<int32_t> order;
    order.reserve(nv);
    for (std::size_t v = 0; v < nv; ++v) {
      if (active[v] != 0) {
        order.push_back(static_cast<int32_t>(v));
      }
    }
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const int64_t da = off_deg[static_cast<std::size_t>(a)];
      const int64_t db = off_deg[static_cast<std::size_t>(b)];
      if (da != db) return da > db;
      return a < b;
    });

    // ColPack / Gebremedhin et al. Algorithm 4.1 StarColoring.
    std::vector<int32_t> edge_star(num_undir, -1);
    std::vector<int32_t> star_hub;
    star_hub.reserve(num_undir);

    const std::size_t init_cap = std::min<std::size_t>(nv + 1, 256);
    std::vector<int64_t> forbidden(init_cap, -1);
    std::vector<int64_t> first_nb_stamp(init_cap, -1);
    std::vector<int32_t> first_nb(init_cap, -1);
    std::vector<int64_t> first_star_stamp(init_cap, -1);
    std::vector<int32_t> first_star_id(init_cap, -1);
    std::vector<int64_t> treated(nv, -1);

    int32_t max_color = -1;
    for (const int32_t v : order) {
      const auto vu = static_cast<std::size_t>(v);
      const int64_t vb = adj_offsets[vu];
      const int64_t ve = adj_offsets[vu + 1];

      // Step 1: mark forbidden colors for vertex v.
      for (int64_t p = vb; p < ve; ++p) {
        const int32_t w = adj[static_cast<std::size_t>(p)].neighbor;
        const int32_t cw = out_colors[static_cast<std::size_t>(w)];
        if (cw < 0) continue;

        const auto cwu = static_cast<std::size_t>(cw);
        ensure_stamp_size(forbidden, cwu, -1);
        ensure_stamp_size(first_nb_stamp, cwu, -1);
        ensure_i32_size(first_nb, cwu, -1);
        forbidden[cwu] = v;

        if (first_nb_stamp[cwu] == v) {
          // Case B: v has >= 2 already-colored neighbors of color cw.
          const int32_t prev = first_nb[cwu];
          if (treated[static_cast<std::size_t>(prev)] != v) {
            const auto pu = static_cast<std::size_t>(prev);
            for (int64_t q = adj_offsets[pu]; q < adj_offsets[pu + 1]; ++q) {
              const int32_t x = adj[static_cast<std::size_t>(q)].neighbor;
              const int32_t cx = out_colors[static_cast<std::size_t>(x)];
              if (cx >= 0) {
                const auto cxu = static_cast<std::size_t>(cx);
                ensure_stamp_size(forbidden, cxu, -1);
                forbidden[cxu] = v;
              }
            }
            treated[pu] = v;
          }
          const auto wu = static_cast<std::size_t>(w);
          for (int64_t q = adj_offsets[wu]; q < adj_offsets[wu + 1]; ++q) {
            const int32_t x = adj[static_cast<std::size_t>(q)].neighbor;
            const int32_t cx = out_colors[static_cast<std::size_t>(x)];
            if (cx >= 0) {
              const auto cxu = static_cast<std::size_t>(cx);
              ensure_stamp_size(forbidden, cxu, -1);
              forbidden[cxu] = v;
            }
          }
          treated[wu] = v;
        } else {
          // First neighbor of color cw: check Case A(ii) star hubs.
          first_nb_stamp[cwu] = v;
          first_nb[cwu] = w;
          const auto wu = static_cast<std::size_t>(w);
          for (int64_t q = adj_offsets[wu]; q < adj_offsets[wu + 1]; ++q) {
            const AdjEntry& wx = adj[static_cast<std::size_t>(q)];
            const int32_t cx = out_colors[static_cast<std::size_t>(wx.neighbor)];
            if (cx >= 0) {
              const int32_t s = edge_star[static_cast<std::size_t>(wx.edge_id)];
              if (s >= 0 && star_hub[static_cast<std::size_t>(s)] == wx.neighbor) {
                const auto cxu = static_cast<std::size_t>(cx);
                ensure_stamp_size(forbidden, cxu, -1);
                forbidden[cxu] = v;
              }
            }
          }
        }
      }

      // Step 2: assign smallest available color.
      int32_t chosen = 0;
      while (static_cast<std::size_t>(chosen) < forbidden.size() &&
             forbidden[static_cast<std::size_t>(chosen)] == v) {
        ++chosen;
      }
      out_colors[vu] = chosen;
      if (chosen > max_color) {
        max_color = chosen;
      }

      // Step 3: update 2-colored star membership & hubs for newly colored edges.
      for (int64_t p = vb; p < ve; ++p) {
        const AdjEntry& vw = adj[static_cast<std::size_t>(p)];
        const int32_t w = vw.neighbor;
        const int32_t cw = out_colors[static_cast<std::size_t>(w)];
        if (cw < 0) continue;

        int32_t existing_star = -1;
        const auto wu = static_cast<std::size_t>(w);
        for (int64_t q = adj_offsets[wu]; q < adj_offsets[wu + 1]; ++q) {
          const AdjEntry& wx = adj[static_cast<std::size_t>(q)];
          if (wx.neighbor != v && out_colors[static_cast<std::size_t>(wx.neighbor)] == chosen) {
            existing_star = edge_star[static_cast<std::size_t>(wx.edge_id)];
            break;
          }
        }

        if (existing_star >= 0) {
          edge_star[static_cast<std::size_t>(vw.edge_id)] = existing_star;
          star_hub[static_cast<std::size_t>(existing_star)] = w;
        } else {
          const auto cwu = static_cast<std::size_t>(cw);
          ensure_stamp_size(first_star_stamp, cwu, -1);
          ensure_i32_size(first_star_id, cwu, -1);
          if (first_star_stamp[cwu] != v) {
            const auto sid = static_cast<int32_t>(star_hub.size());
            star_hub.push_back(-1);
            first_star_stamp[cwu] = v;
            first_star_id[cwu] = sid;
            edge_star[static_cast<std::size_t>(vw.edge_id)] = sid;
          } else {
            const int32_t sid = first_star_id[cwu];
            edge_star[static_cast<std::size_t>(vw.edge_id)] = sid;
            star_hub[static_cast<std::size_t>(sid)] = v;
          }
        }
      }
    }

    const int32_t num_colors = (max_color < 0) ? 0 : (max_color + 1);
    *out_num_colors = num_colors;

    // Extract direct or transposed (gather_color, gather_element) per entry in O(nnz).
    std::vector<int64_t> row_offsets(nv + 1, 0);
    for (std::size_t r = 0; r < nv; ++r) {
      row_offsets[r + 1] = row_offsets[r] + row_deg[r];
    }
    std::vector<int64_t> row_cursor = row_offsets;
    std::vector<int64_t> row_entries(ne);
    for (std::size_t k = 0; k < ne; ++k) {
      const auto r = static_cast<std::size_t>(rows[k]);
      row_entries[static_cast<std::size_t>(row_cursor[r]++)] = static_cast<int64_t>(k);
    }

    std::vector<int64_t> row_color_stamp(static_cast<std::size_t>(num_colors), -1);
    std::vector<int64_t> row_color_count(static_cast<std::size_t>(num_colors), 0);
    std::vector<int64_t> row_color_col(static_cast<std::size_t>(num_colors), -1);
    for (std::size_t r = 0; r < nv; ++r) {
      const auto ri = static_cast<int64_t>(r);
      const int64_t rb = row_offsets[r];
      const int64_t re = row_offsets[r + 1];
      for (int64_t p = rb; p < re; ++p) {
        const auto k = static_cast<std::size_t>(row_entries[static_cast<std::size_t>(p)]);
        const int64_t c = cols[k];
        const auto cc = static_cast<std::size_t>(out_colors[static_cast<std::size_t>(c)]);
        if (row_color_stamp[cc] != ri) {
          row_color_stamp[cc] = ri;
          row_color_count[cc] = 1;
          row_color_col[cc] = c;
        } else if (row_color_col[cc] != c) {
          ++row_color_count[cc];
        }
      }
      for (int64_t p = rb; p < re; ++p) {
        const auto k = static_cast<std::size_t>(row_entries[static_cast<std::size_t>(p)]);
        const int64_t c = cols[k];
        const int32_t c_col = out_colors[static_cast<std::size_t>(c)];
        const int32_t c_row = out_colors[r];
        if (row_color_count[static_cast<std::size_t>(c_col)] == 1) {
          out_gather_colors[k] = c_col;
          out_gather_elements[k] = static_cast<int32_t>(r);
        } else {
          out_gather_colors[k] = c_row;
          out_gather_elements[k] = static_cast<int32_t>(c);
        }
      }
    }

    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_hypergraph_natural(
    int64_t num_items, int64_t num_resources, const int64_t* item_offsets,
    const int32_t* item_resources, int32_t max_colors, int32_t* out_colors,
    int32_t* out_num_colors) {
  return guarded([&]() -> int32_t {
    if (out_num_colors == nullptr || (num_items > 0 && out_colors == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    int64_t nnz = 0;
    const int32_t status =
        validate_csr_hypergraph(num_items, num_resources, item_offsets, item_resources, nnz);
    if (status != PHX_COMPUTE_OK) {
      return status;
    }
    const auto ni = static_cast<std::size_t>(num_items);
    const auto nr = static_cast<std::size_t>(num_resources);
    const auto ne = static_cast<std::size_t>(nnz);

    if (ni == 0 || max_colors == 0) {
      std::fill(out_colors, out_colors + ni, -1);
      *out_num_colors = 0;
      return PHX_COMPUTE_OK;
    }

    std::vector<int64_t> res_deg(nr, 0);
    for (std::size_t k = 0; k < ne; ++k) {
      ++res_deg[static_cast<std::size_t>(item_resources[k])];
    }
    std::vector<int64_t> res_offsets(nr + 1, 0);
    for (std::size_t r = 0; r < nr; ++r) {
      res_offsets[r + 1] = res_offsets[r] + res_deg[r];
    }
    std::vector<int64_t> res_fill = res_offsets;
    std::vector<int32_t> res_color_buf(ne, -1);
    std::vector<int64_t> res_last_item(nr, -1);

    const std::size_t init_cap = (max_colors > 0) ? static_cast<std::size_t>(max_colors)
                                                  : std::min<std::size_t>(ni + 1, 256);
    std::vector<int64_t> forbidden(init_cap, -1);

    int32_t max_used = -1;
    for (std::size_t item = 0; item < ni; ++item) {
      const auto ii = static_cast<int64_t>(item);
      const int64_t begin = item_offsets[item];
      const int64_t end = item_offsets[item + 1];
      for (int64_t p = begin; p < end; ++p) {
        const auto r = static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)]);
        const int64_t rb = res_offsets[r];
        const int64_t re = res_fill[r];
        for (int64_t q = rb; q < re; ++q) {
          const auto cu = static_cast<std::size_t>(res_color_buf[static_cast<std::size_t>(q)]);
          ensure_stamp_size(forbidden, cu, -1);
          forbidden[cu] = ii;
        }
      }
      int32_t chosen = 0;
      while (static_cast<std::size_t>(chosen) < forbidden.size() &&
             forbidden[static_cast<std::size_t>(chosen)] == ii) {
        ++chosen;
      }
      if (max_colors > 0 && chosen >= max_colors) {
        out_colors[item] = -1;
        continue;
      }
      out_colors[item] = chosen;
      if (chosen > max_used) {
        max_used = chosen;
      }
      for (int64_t p = begin; p < end; ++p) {
        const auto r = static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)]);
        if (res_last_item[r] != ii) {
          res_last_item[r] = ii;
          res_color_buf[static_cast<std::size_t>(res_fill[r]++)] = chosen;
        }
      }
    }

    *out_num_colors = (max_used < 0) ? 0 : (max_used + 1);
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_hex_checkerboard_parity(int64_t hex_count,
                                                            const int32_t* hexahedra,
                                                            uint8_t* out_parity) {
  return guarded([&]() -> int32_t {
    if (hex_count < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (hex_count > 0 && (hexahedra == nullptr || out_parity == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(hex_count, 8, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (hex_count == 0) {
      return PHX_COMPUTE_OK;
    }

    const auto nh = static_cast<std::size_t>(hex_count);
    static constexpr std::array<std::array<int, 4>, 6> kLocalFaces = {{
        {0, 1, 2, 3},
        {4, 5, 6, 7},
        {0, 1, 4, 5},
        {2, 3, 6, 7},
        {0, 2, 4, 6},
        {1, 3, 5, 7},
    }};

    struct FaceRec {
      int32_t count = 0;
      int32_t a = -1;
      int32_t b = -1;
      int64_t first_order = 0;
    };

    FlatHashMap<std::array<int32_t, 4>, FaceRec> face_owners(nh * 4);
    int64_t seq = 0;
    for (std::size_t h = 0; h < nh; ++h) {
      const int32_t* corners = hexahedra + h * 8;
      for (const auto& f : kLocalFaces) {
        std::array<int32_t, 4> key = {corners[f[0]], corners[f[1]], corners[f[2]], corners[f[3]]};
        std::sort(key.begin(), key.end());
        auto [it, inserted] =
            face_owners.emplace(key, FaceRec{1, static_cast<int32_t>(h), -1, seq});
        if (inserted) {
          ++seq;
        } else {
          FaceRec& rec = it->second;
          if (rec.count == 1) {
            rec.b = static_cast<int32_t>(h);
          }
          ++rec.count;
        }
      }
    }

    struct FacePair {
      int64_t order;
      int32_t a;
      int32_t b;
    };
    std::vector<FacePair> pairs;
    pairs.reserve(face_owners.size());
    for (const auto& [key, rec] : face_owners) {
      (void)key;
      if (rec.count == 2) {
        pairs.push_back(FacePair{rec.first_order, rec.a, rec.b});
      }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const FacePair& x, const FacePair& y) { return x.order < y.order; });

    std::vector<int64_t> deg(nh, 0);
    for (const FacePair& fp : pairs) {
      ++deg[static_cast<std::size_t>(fp.a)];
      ++deg[static_cast<std::size_t>(fp.b)];
    }
    std::vector<int64_t> offsets(nh + 1, 0);
    for (std::size_t h = 0; h < nh; ++h) {
      offsets[h + 1] = offsets[h] + deg[h];
    }
    std::vector<int64_t> cursor = offsets;
    std::vector<int32_t> neighbors(static_cast<std::size_t>(offsets[nh]));
    for (const FacePair& fp : pairs) {
      neighbors[static_cast<std::size_t>(cursor[static_cast<std::size_t>(fp.a)]++)] = fp.b;
      neighbors[static_cast<std::size_t>(cursor[static_cast<std::size_t>(fp.b)]++)] = fp.a;
    }

    std::vector<int8_t> parity(nh, -1);
    std::vector<int32_t> queue;
    queue.reserve(nh);
    for (std::size_t start = 0; start < nh; ++start) {
      if (parity[start] != -1) continue;
      parity[start] = 0;
      queue.clear();
      queue.push_back(static_cast<int32_t>(start));
      std::size_t head = 0;
      while (head < queue.size()) {
        const auto curr = static_cast<std::size_t>(queue[head++]);
        const int8_t next_p = static_cast<int8_t>(1 - parity[curr]);
        for (int64_t p = offsets[curr]; p < offsets[curr + 1]; ++p) {
          const auto nb = static_cast<std::size_t>(neighbors[static_cast<std::size_t>(p)]);
          if (parity[nb] == -1) {
            parity[nb] = next_p;
            queue.push_back(static_cast<int32_t>(nb));
          }
        }
      }
    }

    for (std::size_t h = 0; h < nh; ++h) {
      out_parity[h] = static_cast<uint8_t>(parity[h] != 0 ? 1 : 0);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_hypergraph_degree(
    int64_t num_items, int64_t num_resources, const int64_t* item_offsets,
    const int32_t* item_resources, int32_t* out_colors, int32_t* out_order, int64_t* out_offsets,
    int32_t* out_num_colors) {
  return guarded([&]() -> int32_t {
    if (out_offsets == nullptr || out_num_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_items > 0 && (out_colors == nullptr || out_order == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    int64_t nnz = 0;
    const int32_t status =
        validate_csr_hypergraph(num_items, num_resources, item_offsets, item_resources, nnz);
    if (status != PHX_COMPUTE_OK) {
      return status;
    }
    if (num_items > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto ni = static_cast<std::size_t>(num_items);
    const auto nr = static_cast<std::size_t>(num_resources);

    if (ni == 0) {
      out_offsets[0] = 0;
      *out_num_colors = 0;
      return PHX_COMPUTE_OK;
    }

    // Deduplicate per-item resource degree so repeated resources in one item
    // are counted once, matching _extract_mobile_block_bodies.
    std::vector<int64_t> res_deg(nr, 0);
    std::vector<int64_t> res_seen_item(nr, -1);
    for (std::size_t item = 0; item < ni; ++item) {
      const auto ii = static_cast<int64_t>(item);
      for (int64_t p = item_offsets[item]; p < item_offsets[item + 1]; ++p) {
        const auto r = static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)]);
        if (res_seen_item[r] != ii) {
          res_seen_item[r] = ii;
          ++res_deg[r];
        }
      }
    }

    std::vector<int64_t> max_deg(ni, 0);
    for (std::size_t item = 0; item < ni; ++item) {
      int64_t best = 0;
      for (int64_t p = item_offsets[item]; p < item_offsets[item + 1]; ++p) {
        const int64_t d =
            res_deg[static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)])];
        if (d > best) best = d;
      }
      max_deg[item] = best;
    }

    std::vector<int32_t> priority(ni);
    std::iota(priority.begin(), priority.end(), 0);
    std::sort(priority.begin(), priority.end(), [&](int32_t a, int32_t b) {
      const int64_t da = max_deg[static_cast<std::size_t>(a)];
      const int64_t db = max_deg[static_cast<std::size_t>(b)];
      if (da != db) return da > db;
      return a < b;
    });

    std::vector<int64_t> res_offsets(nr + 1, 0);
    for (std::size_t r = 0; r < nr; ++r) {
      res_offsets[r + 1] = res_offsets[r] + res_deg[r];
    }
    std::vector<int64_t> res_fill = res_offsets;
    std::vector<int32_t> res_color_buf(static_cast<std::size_t>(res_offsets[nr]), -1);
    std::fill(res_seen_item.begin(), res_seen_item.end(), -1);

    std::vector<int64_t> forbidden(std::min<std::size_t>(ni + 1, 256), -1);
    int32_t max_color = -1;

    for (const int32_t idx : priority) {
      const auto iu = static_cast<std::size_t>(idx);
      const int64_t begin = item_offsets[iu];
      const int64_t end = item_offsets[iu + 1];
      int32_t chosen = 0;
      if (begin < end) {
        for (int64_t p = begin; p < end; ++p) {
          const auto r = static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)]);
          for (int64_t q = res_offsets[r]; q < res_fill[r]; ++q) {
            const auto cu = static_cast<std::size_t>(res_color_buf[static_cast<std::size_t>(q)]);
            ensure_stamp_size(forbidden, cu, -1);
            forbidden[cu] = idx;
          }
        }
        while (static_cast<std::size_t>(chosen) < forbidden.size() &&
               forbidden[static_cast<std::size_t>(chosen)] == idx) {
          ++chosen;
        }
        for (int64_t p = begin; p < end; ++p) {
          const auto r = static_cast<std::size_t>(item_resources[static_cast<std::size_t>(p)]);
          if (res_seen_item[r] != idx) {
            res_seen_item[r] = idx;
            res_color_buf[static_cast<std::size_t>(res_fill[r]++)] = chosen;
          }
        }
      }
      out_colors[iu] = chosen;
      if (chosen > max_color) {
        max_color = chosen;
      }
    }

    const int32_t num_colors = max_color + 1;
    const auto nc = static_cast<std::size_t>(num_colors);
    std::vector<int64_t> counts(nc, 0);
    for (std::size_t item = 0; item < ni; ++item) {
      ++counts[static_cast<std::size_t>(out_colors[item])];
    }
    out_offsets[0] = 0;
    for (std::size_t c = 0; c < nc; ++c) {
      out_offsets[c + 1] = out_offsets[c] + counts[c];
    }
    std::vector<int64_t> bucket_cursor(nc);
    for (std::size_t c = 0; c < nc; ++c) {
      bucket_cursor[c] = out_offsets[c];
    }
    // Scanning item = 0..ni-1 naturally sorts each color group ascending!
    for (std::size_t item = 0; item < ni; ++item) {
      const auto c = static_cast<std::size_t>(out_colors[item]);
      out_order[static_cast<std::size_t>(bucket_cursor[c]++)] = static_cast<int32_t>(item);
    }

    *out_num_colors = num_colors;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_incremental_markers(
    int64_t num_slots, const int64_t* slot_ids, const int32_t* initial_colors, int64_t num_pairs,
    const int32_t* pair_first, const int32_t* pair_second, int32_t marker_capacity,
    int64_t atmosphere_id, int64_t num_merge_pairs, const int64_t* merge_keep,
    const int64_t* merge_absorb, int64_t num_exempt_pairs, const int64_t* exempt_first,
    const int64_t* exempt_second, int32_t* out_colors, int32_t* out_feasible) {
  return guarded([&]() -> int32_t {
    if (num_slots < 0 || num_pairs < 0 || marker_capacity < 0 || num_merge_pairs < 0 ||
        num_exempt_pairs < 0 || out_feasible == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_slots > 0 &&
        (slot_ids == nullptr || initial_colors == nullptr || out_colors == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_pairs > 0 && (pair_first == nullptr || pair_second == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_merge_pairs > 0 && (merge_keep == nullptr || merge_absorb == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_exempt_pairs > 0 && (exempt_first == nullptr || exempt_second == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_slots + 1, 1, sizeof(int64_t)) ||
        !addressable(num_pairs, 1, sizeof(int64_t)) ||
        !addressable(marker_capacity, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto ns = static_cast<std::size_t>(num_slots);
    const auto np = static_cast<std::size_t>(num_pairs);
    const auto nm = static_cast<std::size_t>(num_merge_pairs);
    const auto nx = static_cast<std::size_t>(num_exempt_pairs);

    FlatHashMap<int64_t, int32_t> slot_of(ns);
    for (std::size_t slot = 0; slot < ns; ++slot) {
      if (slot_ids[slot] >= 0) {
        slot_of[slot_ids[slot]] = static_cast<int32_t>(slot);
      }
    }

    // Build undirected neighbor adjacency CSR for slots.
    std::vector<int64_t> deg(ns, 0);
    std::vector<std::pair<int32_t, int32_t>> ordered(np);
    for (std::size_t k = 0; k < np; ++k) {
      const int32_t a = pair_first[k];
      const int32_t b = pair_second[k];
      if (a < 0 || static_cast<int64_t>(a) >= num_slots || b < 0 ||
          static_cast<int64_t>(b) >= num_slots) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      ordered[k] = {a, b};
      ++deg[static_cast<std::size_t>(a)];
      ++deg[static_cast<std::size_t>(b)];
    }
    std::vector<int64_t> nb_offsets(ns + 1, 0);
    for (std::size_t s = 0; s < ns; ++s) {
      nb_offsets[s + 1] = nb_offsets[s] + deg[s];
    }
    std::vector<int64_t> nb_cursor = nb_offsets;
    std::vector<int32_t> neighbors(static_cast<std::size_t>(nb_offsets[ns]));
    for (const auto& [a, b] : ordered) {
      neighbors[static_cast<std::size_t>(nb_cursor[static_cast<std::size_t>(a)]++)] = b;
      neighbors[static_cast<std::size_t>(nb_cursor[static_cast<std::size_t>(b)]++)] = a;
    }

    // Exempt set contains canonical sorted pairs from exempt_pairs and merge_pairs.
    FlatHashSet<std::pair<int64_t, int64_t>> exempt(nm + nx);
    for (std::size_t k = 0; k < nx; ++k) {
      const int64_t a = exempt_first[k];
      const int64_t b = exempt_second[k];
      exempt.insert(a <= b ? std::pair<int64_t, int64_t>{a, b} : std::pair<int64_t, int64_t>{b, a});
    }
    std::vector<std::pair<int64_t, int64_t>> sorted_merges(nm);
    for (std::size_t k = 0; k < nm; ++k) {
      const int64_t keep = merge_keep[k];
      const int64_t absorb = merge_absorb[k];
      sorted_merges[k] = {keep, absorb};
      exempt.insert(keep <= absorb ? std::pair<int64_t, int64_t>{keep, absorb}
                                   : std::pair<int64_t, int64_t>{absorb, keep});
    }
    std::sort(sorted_merges.begin(), sorted_merges.end());

    std::vector<int32_t> target(initial_colors, initial_colors + ns);
    std::vector<uint8_t> pinned(ns, 0);
    for (const auto& [keep, absorb] : sorted_merges) {
      const auto it_keep = slot_of.find(keep);
      const auto it_absorb = slot_of.find(absorb);
      if (it_keep != slot_of.end() && it_absorb != slot_of.end() && absorb != atmosphere_id) {
        const auto s_keep = static_cast<std::size_t>(it_keep->second);
        const auto s_absorb = static_cast<std::size_t>(it_absorb->second);
        target[s_absorb] = target[s_keep];
        pinned[s_keep] = 1;
        pinned[s_absorb] = 1;
      }
    }

    // Sort conflict pairs by (max(ids[p0], ids[p1]), p0, p1).
    std::sort(ordered.begin(), ordered.end(),
              [&](const std::pair<int32_t, int32_t>& lhs, const std::pair<int32_t, int32_t>& rhs) {
                const int64_t lmax = std::max(slot_ids[static_cast<std::size_t>(lhs.first)],
                                              slot_ids[static_cast<std::size_t>(lhs.second)]);
                const int64_t rmax = std::max(slot_ids[static_cast<std::size_t>(rhs.first)],
                                              slot_ids[static_cast<std::size_t>(rhs.second)]);
                if (lmax != rmax) return lmax < rmax;
                if (lhs.first != rhs.first) return lhs.first < rhs.first;
                return lhs.second < rhs.second;
              });

    std::vector<int64_t> used_stamp(static_cast<std::size_t>(marker_capacity), -1);
    int64_t stamp = 0;

    for (const auto& [first, second] : ordered) {
      const auto fu = static_cast<std::size_t>(first);
      const auto su = static_cast<std::size_t>(second);
      if (target[fu] != target[su]) continue;

      const int64_t id_f = slot_ids[fu];
      const int64_t id_s = slot_ids[su];
      const auto canon = (id_f <= id_s) ? std::pair<int64_t, int64_t>{id_f, id_s}
                                        : std::pair<int64_t, int64_t>{id_s, id_f};
      if (exempt.contains(canon)) continue;

      const bool ok_f = (pinned[fu] == 0) && (id_f != atmosphere_id);
      const bool ok_s = (pinned[su] == 0) && (id_s != atmosphere_id);
      if (!ok_f && !ok_s) {
        *out_feasible = 0;
        return PHX_COMPUTE_OK;
      }
      std::size_t slot = 0;
      if (ok_f && ok_s) {
        // Python max([first, second], key=lambda v: ids[v]) keeps first on tie.
        slot = (id_s > id_f) ? su : fu;
      } else {
        slot = ok_f ? fu : su;
      }

      ++stamp;
      const int32_t own_c = target[slot];
      if (own_c >= 0 && own_c < marker_capacity) {
        used_stamp[static_cast<std::size_t>(own_c)] = stamp;
      }
      for (int64_t p = nb_offsets[slot]; p < nb_offsets[slot + 1]; ++p) {
        const int32_t nb_c =
            target[static_cast<std::size_t>(neighbors[static_cast<std::size_t>(p)])];
        if (nb_c >= 0 && nb_c < marker_capacity) {
          used_stamp[static_cast<std::size_t>(nb_c)] = stamp;
        }
      }
      int32_t free_color = -1;
      for (int32_t c = 0; c < marker_capacity; ++c) {
        if (used_stamp[static_cast<std::size_t>(c)] != stamp) {
          free_color = c;
          break;
        }
      }
      if (free_color < 0) {
        *out_feasible = 0;
        return PHX_COMPUTE_OK;
      }
      target[slot] = free_color;
    }

    if (ns > 0) {
      std::copy(target.begin(), target.end(), out_colors);
    }
    *out_feasible = 1;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_periodic_seams(
    int32_t ndim, const int64_t* grid_shape, const uint8_t* periodic_axes, const uint8_t* seam_mask,
    int64_t num_diff_offsets, const int32_t* diff_offsets, const int32_t* base_colors,
    int32_t* out_colors) {
  return guarded([&]() -> int32_t {
    if (ndim < 1 || grid_shape == nullptr || periodic_axes == nullptr || num_diff_offsets < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_diff_offsets > 0 && diff_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const auto d_count = static_cast<std::size_t>(ndim);
    std::size_t total_cells = 1;
    for (std::size_t ax = 0; ax < d_count; ++ax) {
      if (grid_shape[ax] <= 0) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (!checked_mul_size(total_cells, static_cast<std::size_t>(grid_shape[ax]), total_cells)) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    if (!addressable(static_cast<int64_t>(total_cells), 1, sizeof(int32_t)) ||
        !addressable(num_diff_offsets, ndim, sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (seam_mask == nullptr || base_colors == nullptr || out_colors == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    std::vector<int64_t> strides(d_count, 1);
    for (std::size_t ax = d_count - 1; ax > 0; --ax) {
      strides[ax - 1] = strides[ax] * grid_shape[ax];
    }

    for (std::size_t flat = 0; flat < total_cells; ++flat) {
      out_colors[flat] = (seam_mask[flat] != 0) ? -1 : base_colors[flat];
    }

    std::vector<int64_t> cell(d_count, 0);
    std::vector<int64_t> forbidden(256, -1);
    const auto nd = static_cast<std::size_t>(num_diff_offsets);

    for (std::size_t flat = 0; flat < total_cells; ++flat) {
      if (seam_mask[flat] == 0) {
        continue;
      }
      const auto fi = static_cast<int64_t>(flat);
      int64_t rem = fi;
      for (std::size_t ax = 0; ax < d_count; ++ax) {
        cell[ax] = rem / strides[ax];
        rem %= strides[ax];
      }

      for (std::size_t d = 0; d < nd; ++d) {
        const int32_t* delta = diff_offsets + d * d_count;
        int64_t nb_flat = 0;
        bool valid = true;
        for (std::size_t ax = 0; ax < d_count; ++ax) {
          int64_t coord = cell[ax] + static_cast<int64_t>(delta[ax]);
          const int64_t size = grid_shape[ax];
          if (periodic_axes[ax] != 0) {
            coord %= size;
            if (coord < 0) coord += size;
          } else if (coord < 0 || coord >= size) {
            valid = false;
            break;
          }
          nb_flat += coord * strides[ax];
        }
        if (!valid || nb_flat == fi) continue;
        const int32_t col = out_colors[static_cast<std::size_t>(nb_flat)];
        if (col >= 0) {
          const auto cu = static_cast<std::size_t>(col);
          ensure_stamp_size(forbidden, cu, -1);
          forbidden[cu] = fi;
        }
      }

      int32_t chosen = 0;
      while (static_cast<std::size_t>(chosen) < forbidden.size() &&
             forbidden[static_cast<std::size_t>(chosen)] == fi) {
        ++chosen;
      }
      out_colors[flat] = chosen;
    }

    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_color_directed_pairs(int64_t num_pairs, const int64_t* sources,
                                                         const int64_t* targets,
                                                         int64_t* out_sources, int64_t* out_targets,
                                                         int64_t* out_phase_offsets,
                                                         int64_t* out_num_phases,
                                                         int64_t* out_unique_count) {
  return guarded([&]() -> int32_t {
    if (num_pairs < 0 || out_phase_offsets == nullptr || out_num_phases == nullptr ||
        out_unique_count == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_pairs > 0 && (sources == nullptr || targets == nullptr || out_sources == nullptr ||
                          out_targets == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(num_pairs + 1, 1, sizeof(int64_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    if (num_pairs == 0) {
      out_phase_offsets[0] = 0;
      *out_num_phases = 0;
      *out_unique_count = 0;
      return PHX_COMPUTE_OK;
    }

    const auto np = static_cast<std::size_t>(num_pairs);
    std::vector<std::pair<int64_t, int64_t>> pairs(np);
    for (std::size_t k = 0; k < np; ++k) {
      pairs[k] = {sources[k], targets[k]};
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    const std::size_t m = pairs.size();

    // Compact unique source and target IDs.
    FlatHashMap<int64_t, std::size_t> src_id(m);
    FlatHashMap<int64_t, std::size_t> dst_id(m);
    std::vector<std::size_t> src_idx(m);
    std::vector<std::size_t> dst_idx(m);
    for (std::size_t k = 0; k < m; ++k) {
      auto [sit, sinserted] = src_id.emplace(pairs[k].first, src_id.size());
      (void)sinserted;
      src_idx[k] = sit->second;
      auto [dit, dinserted] = dst_id.emplace(pairs[k].second, dst_id.size());
      (void)dinserted;
      dst_idx[k] = dit->second;
    }

    const std::size_t num_src = src_id.size();
    const std::size_t num_dst = dst_id.size();

    // Exact equivalence to phase-by-phase greedy maximal matching in sorted
    // (source, target) order: each pair takes the smallest phase p >= 0 where
    // neither its source nor target has already appeared.
    std::vector<int64_t> src_deg(num_src, 0);
    std::vector<int64_t> dst_deg(num_dst, 0);
    for (std::size_t k = 0; k < m; ++k) {
      ++src_deg[src_idx[k]];
      ++dst_deg[dst_idx[k]];
    }
    std::vector<int64_t> src_offsets(num_src + 1, 0);
    for (std::size_t i = 0; i < num_src; ++i)
      src_offsets[i + 1] = src_offsets[i] + src_deg[i];
    std::vector<int64_t> dst_offsets(num_dst + 1, 0);
    for (std::size_t i = 0; i < num_dst; ++i)
      dst_offsets[i + 1] = dst_offsets[i] + dst_deg[i];

    std::vector<int64_t> src_fill = src_offsets;
    std::vector<int64_t> dst_fill = dst_offsets;
    std::vector<int64_t> src_phases(m, -1);
    std::vector<int64_t> dst_phases(m, -1);

    std::vector<int64_t> pair_phase(m, 0);
    std::vector<int64_t> forbidden(std::min<std::size_t>(m + 1, 256), -1);
    int64_t max_phase = -1;

    for (std::size_t k = 0; k < m; ++k) {
      const auto ki = static_cast<int64_t>(k);
      const std::size_t si = src_idx[k];
      const std::size_t di = dst_idx[k];
      for (int64_t p = src_offsets[si]; p < src_fill[si]; ++p) {
        const auto ph = static_cast<std::size_t>(src_phases[static_cast<std::size_t>(p)]);
        ensure_stamp_size(forbidden, ph, -1);
        forbidden[ph] = ki;
      }
      for (int64_t p = dst_offsets[di]; p < dst_fill[di]; ++p) {
        const auto ph = static_cast<std::size_t>(dst_phases[static_cast<std::size_t>(p)]);
        ensure_stamp_size(forbidden, ph, -1);
        forbidden[ph] = ki;
      }
      int64_t chosen = 0;
      while (static_cast<std::size_t>(chosen) < forbidden.size() &&
             forbidden[static_cast<std::size_t>(chosen)] == ki) {
        ++chosen;
      }
      pair_phase[k] = chosen;
      if (chosen > max_phase) max_phase = chosen;
      src_phases[static_cast<std::size_t>(src_fill[si]++)] = chosen;
      dst_phases[static_cast<std::size_t>(dst_fill[di]++)] = chosen;
    }

    const int64_t num_phases = max_phase + 1;
    const auto nph = static_cast<std::size_t>(num_phases);
    std::vector<int64_t> counts(nph, 0);
    for (std::size_t k = 0; k < m; ++k) {
      ++counts[static_cast<std::size_t>(pair_phase[k])];
    }
    out_phase_offsets[0] = 0;
    for (std::size_t ph = 0; ph < nph; ++ph) {
      out_phase_offsets[ph + 1] = out_phase_offsets[ph] + counts[ph];
    }
    std::vector<int64_t> cursor(nph);
    for (std::size_t ph = 0; ph < nph; ++ph)
      cursor[ph] = out_phase_offsets[ph];

    // Pairs are already sorted lexicographically, so bucketing preserves order.
    for (std::size_t k = 0; k < m; ++k) {
      const auto ph = static_cast<std::size_t>(pair_phase[k]);
      const auto dst = static_cast<std::size_t>(cursor[ph]++);
      out_sources[dst] = pairs[k].first;
      out_targets[dst] = pairs[k].second;
    }

    *out_num_phases = num_phases;
    *out_unique_count = static_cast<int64_t>(m);
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
