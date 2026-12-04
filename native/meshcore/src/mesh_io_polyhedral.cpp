// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Shared polyhedral outward face orientation and canonical flat-hash facet lookup.

#include "mesh_io_polyhedral.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "capi_guard.hpp"
#include "flat_hash.hpp"
#include "floating_point_mode.hpp"

namespace phx::mc::mesh_io {

namespace {

struct EdgeUse {
  int64_t local_face = 0;
  int32_t u = 0;
  int32_t v = 0;
};

inline uint64_t undirected_edge_key(int32_t u, int32_t v) noexcept {
  const uint32_t lo = static_cast<uint32_t>(u < v ? u : v);
  const uint32_t hi = static_cast<uint32_t>(u < v ? v : u);
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

inline double compute_cell_vol6(const double* coordinates, const int64_t* face_vertex_offsets,
                                const int32_t* face_vertices, int64_t f_begin, int64_t f_end,
                                const int8_t* orient_or_null, std::vector<int32_t>& unique_verts) {
  unique_verts.clear();
  for (int64_t f = f_begin; f < f_end; ++f) {
    const int64_t v_begin = face_vertex_offsets[f];
    const int64_t v_end = face_vertex_offsets[f + 1];
    for (int64_t pos = v_begin; pos < v_end; ++pos) {
      unique_verts.push_back(face_vertices[pos]);
    }
  }
  if (unique_verts.empty()) {
    return 0.0;
  }
  std::sort(unique_verts.begin(), unique_verts.end());
  unique_verts.erase(std::unique(unique_verts.begin(), unique_verts.end()), unique_verts.end());

  double ox = 0.0;
  double oy = 0.0;
  double oz = 0.0;
  for (const int32_t vid : unique_verts) {
    const double* p = coordinates + static_cast<std::size_t>(vid) * 3U;
    ox += p[0];
    oy += p[1];
    oz += p[2];
  }
  const double inv_n = 1.0 / static_cast<double>(unique_verts.size());
  ox *= inv_n;
  oy *= inv_n;
  oz *= inv_n;

  double vol6 = 0.0;
  for (int64_t f = f_begin; f < f_end; ++f) {
    const int64_t v_begin = face_vertex_offsets[f];
    const int64_t v_end = face_vertex_offsets[f + 1];
    const int64_t k = v_end - v_begin;
    if (k < 3) continue;
    const bool reversed =
        (orient_or_null != nullptr && orient_or_null[static_cast<std::size_t>(f - f_begin)] < 0);
    auto vert_at = [&](int64_t idx) noexcept -> int32_t {
      return reversed ? face_vertices[v_end - 1 - idx] : face_vertices[v_begin + idx];
    };
    const double* c0 = coordinates + static_cast<std::size_t>(vert_at(0)) * 3U;
    const double p0x = c0[0] - ox;
    const double p0y = c0[1] - oy;
    const double p0z = c0[2] - oz;
    for (int64_t j = 1; j < k - 1; ++j) {
      const double* cj = coordinates + static_cast<std::size_t>(vert_at(j)) * 3U;
      const double* cj1 = coordinates + static_cast<std::size_t>(vert_at(j + 1)) * 3U;
      const double ax = cj[0] - ox;
      const double ay = cj[1] - oy;
      const double az = cj[2] - oz;
      const double bx = cj1[0] - ox;
      const double by = cj1[1] - oy;
      const double bz = cj1[2] - oz;
      const double cx = ay * bz - az * by;
      const double cy = az * bx - ax * bz;
      const double cz = ax * by - ay * bx;
      vol6 += p0x * cx + p0y * cy + p0z * cz;
    }
  }
  return vol6;
}

inline int32_t validate_polyhedra_inputs(int64_t point_count, const double* coordinates,
                                         int64_t cell_count, const int64_t* cell_face_offsets,
                                         int64_t face_count, const int64_t* face_vertex_offsets,
                                         const int32_t* face_vertices) noexcept {
  if (point_count < 0 || cell_count < 0 || face_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (!addressable(point_count, 3, sizeof(double))) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (point_count > 0 && coordinates == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (cell_face_offsets == nullptr || face_vertex_offsets == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (cell_face_offsets[0] != 0 || cell_face_offsets[cell_count] != face_count) {
    return PHX_MC_INVALID_INPUT;
  }
  for (int64_t c = 0; c < cell_count; ++c) {
    if (cell_face_offsets[c + 1] < cell_face_offsets[c]) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  if (face_vertex_offsets[0] != 0) {
    return PHX_MC_INVALID_INPUT;
  }
  const int64_t total_verts = face_vertex_offsets[face_count];
  if (total_verts < 0 || (total_verts > 0 && face_vertices == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t f = 0; f < face_count; ++f) {
    const int64_t a = face_vertex_offsets[f];
    const int64_t b = face_vertex_offsets[f + 1];
    if (b < a || b - a < 3) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  for (int64_t i = 0; i < total_verts; ++i) {
    const int32_t v = face_vertices[i];
    if (v < 0 || static_cast<int64_t>(v) >= point_count) {
      return PHX_MC_INVALID_INPUT;
    }
  }
  return PHX_MC_OK;
}

// Canonical key builder for facet lookup:
// mode == 0: sorted vertex indices
// mode == 1: canonical undirected cycle (min vertex first, lexicographically smaller direction)
inline void build_canonical_facet_key(int32_t mode, const int32_t* verts, int64_t count,
                                      std::vector<int32_t>& out) {
  out.resize(static_cast<std::size_t>(count));
  if (count == 0) return;
  if (mode == 0) {
    std::copy_n(verts, count, out.data());
    std::sort(out.begin(), out.end());
    return;
  }
  int64_t min_i = 0;
  int32_t min_v = verts[0];
  for (int64_t i = 1; i < count; ++i) {
    if (verts[i] < min_v) {
      min_v = verts[i];
      min_i = i;
    }
  }
  // Decide between forward and backward traversal starting at min_i.
  bool use_rev = false;
  for (int64_t k = 1; k < count; ++k) {
    const int32_t fwd_v = verts[(min_i + k) % count];
    const int32_t rev_v = verts[(min_i - k + count) % count];
    if (fwd_v != rev_v) {
      use_rev = (rev_v < fwd_v);
      break;
    }
  }
  if (!use_rev) {
    for (int64_t k = 0; k < count; ++k) {
      out[static_cast<std::size_t>(k)] = verts[(min_i + k) % count];
    }
  } else {
    for (int64_t k = 0; k < count; ++k) {
      out[static_cast<std::size_t>(k)] = verts[(min_i - k + count) % count];
    }
  }
}

inline std::size_t hash_int32_slice(const int32_t* data, std::size_t count) noexcept {
  std::size_t seed = flat_hash_mix64(static_cast<uint64_t>(count) ^ 0x9e3779b97f4a7c15ULL);
  for (std::size_t i = 0; i < count; ++i) {
    seed = flat_hash_combine(seed, flat_hash_mix64(static_cast<uint64_t>(data[i])));
  }
  return seed;
}

}  // namespace

int32_t orient_polyhedra_batch(int64_t point_count, const double* coordinates, int64_t cell_count,
                               const int64_t* cell_face_offsets, int64_t face_count,
                               const int64_t* face_vertex_offsets, const int32_t* face_vertices,
                               int8_t* out_face_flips, int32_t* out_oriented_vertices) {
  const int32_t vrc =
      validate_polyhedra_inputs(point_count, coordinates, cell_count, cell_face_offsets, face_count,
                                face_vertex_offsets, face_vertices);
  if (vrc != PHX_MC_OK) return vrc;
  if (face_count > 0 && out_face_flips == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  // Reusable per-cell scratch buffers.
  FlatHashMap<uint64_t, int64_t> edge_head;
  std::vector<EdgeUse> edge_uses;
  std::vector<int64_t> edge_next;
  std::vector<int8_t> orient;
  std::vector<int64_t> stack;
  std::vector<int32_t> unique_verts;

  for (int64_t c = 0; c < cell_count; ++c) {
    const int64_t f_begin = cell_face_offsets[c];
    const int64_t f_end = cell_face_offsets[c + 1];
    const int64_t n_faces = f_end - f_begin;
    if (n_faces == 0) continue;

    edge_head.clear();
    edge_uses.clear();
    edge_next.clear();

    for (int64_t fi = 0; fi < n_faces; ++fi) {
      const int64_t f = f_begin + fi;
      const int64_t vb = face_vertex_offsets[f];
      const int64_t ve = face_vertex_offsets[f + 1];
      const int64_t k = ve - vb;
      for (int64_t pos = 0; pos < k; ++pos) {
        const int32_t u = face_vertices[vb + pos];
        const int32_t v = face_vertices[vb + ((pos + 1 == k) ? 0 : pos + 1)];
        const uint64_t key = undirected_edge_key(u, v);
        const int64_t node_idx = static_cast<int64_t>(edge_uses.size());
        edge_uses.push_back(EdgeUse{fi, u, v});
        // Preserve insertion order per edge bucket by storing head/tail or appending?
        // Actually, linking at head vs tail only matters on non-manifold (>2 faces per edge).
        // Let's preserve exact insertion order via small tail tracking or index lookup.
        edge_next.push_back(-1);
        auto it = edge_head.find(key);
        if (it == edge_head.end()) {
          edge_head.emplace(key, node_idx);
        } else {
          int64_t tail = it->second;
          while (edge_next[static_cast<std::size_t>(tail)] != -1) {
            tail = edge_next[static_cast<std::size_t>(tail)];
          }
          edge_next[static_cast<std::size_t>(tail)] = node_idx;
        }
      }
    }

    orient.assign(static_cast<std::size_t>(n_faces), int8_t{0});
    stack.clear();
    for (int64_t start_f = 0; start_f < n_faces; ++start_f) {
      if (orient[static_cast<std::size_t>(start_f)] != 0) continue;
      orient[static_cast<std::size_t>(start_f)] = 1;
      stack.push_back(start_f);
      while (!stack.empty()) {
        const int64_t cur = stack.back();
        stack.pop_back();
        const int64_t f = f_begin + cur;
        const int64_t vb = face_vertex_offsets[f];
        const int64_t ve = face_vertex_offsets[f + 1];
        const int64_t k = ve - vb;
        const bool rev = (orient[static_cast<std::size_t>(cur)] < 0);
        auto vert_at = [&](int64_t idx) noexcept -> int32_t {
          return rev ? face_vertices[ve - 1 - idx] : face_vertices[vb + idx];
        };
        for (int64_t pos = 0; pos < k; ++pos) {
          const int32_t u = vert_at(pos);
          const int32_t v = vert_at((pos + 1 == k) ? 0 : pos + 1);
          const uint64_t key = undirected_edge_key(u, v);
          auto it = edge_head.find(key);
          if (it == edge_head.end()) continue;
          for (int64_t idx = it->second; idx != -1;
               idx = edge_next[static_cast<std::size_t>(idx)]) {
            const EdgeUse& use = edge_uses[static_cast<std::size_t>(idx)];
            if (use.local_face == cur) continue;
            const int8_t needed = (use.u == v && use.v == u) ? int8_t{1} : int8_t{-1};
            if (orient[static_cast<std::size_t>(use.local_face)] == 0) {
              orient[static_cast<std::size_t>(use.local_face)] = needed;
              stack.push_back(use.local_face);
            }
          }
        }
      }
    }

    const double vol6 = compute_cell_vol6(coordinates, face_vertex_offsets, face_vertices, f_begin,
                                          f_end, orient.data(), unique_verts);
    if (vol6 < 0.0) {
      for (int8_t& s : orient) {
        s = static_cast<int8_t>(-s);
      }
    }
    for (int64_t fi = 0; fi < n_faces; ++fi) {
      const int64_t f = f_begin + fi;
      const int8_t flip = orient[static_cast<std::size_t>(fi)];
      out_face_flips[f] = flip;
      if (out_oriented_vertices != nullptr) {
        const int64_t vb = face_vertex_offsets[f];
        const int64_t ve = face_vertex_offsets[f + 1];
        const int64_t k = ve - vb;
        if (flip >= 0) {
          std::copy_n(face_vertices + vb, k, out_oriented_vertices + vb);
        } else {
          for (int64_t pos = 0; pos < k; ++pos) {
            out_oriented_vertices[vb + pos] = face_vertices[ve - 1 - pos];
          }
        }
      }
    }
  }
  return PHX_MC_OK;
}

int32_t polyhedra_signed_volumes6(int64_t point_count, const double* coordinates,
                                  int64_t cell_count, const int64_t* cell_face_offsets,
                                  int64_t face_count, const int64_t* face_vertex_offsets,
                                  const int32_t* face_vertices, double* out_volumes6) {
  const int32_t vrc =
      validate_polyhedra_inputs(point_count, coordinates, cell_count, cell_face_offsets, face_count,
                                face_vertex_offsets, face_vertices);
  if (vrc != PHX_MC_OK) return vrc;
  if (cell_count > 0 && out_volumes6 == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }

  const GradualNearestScope fp_mode;
  if (!fp_mode.established()) return PHX_MC_INTERNAL_ERROR;

  std::vector<int32_t> unique_verts;
  for (int64_t c = 0; c < cell_count; ++c) {
    out_volumes6[c] =
        compute_cell_vol6(coordinates, face_vertex_offsets, face_vertices, cell_face_offsets[c],
                          cell_face_offsets[c + 1], nullptr, unique_verts);
  }
  return PHX_MC_OK;
}

int32_t facet_lookup_match(int32_t mode, int64_t haystack_count, const int64_t* haystack_offsets,
                           const int32_t* haystack_vertices, const int64_t* haystack_ids,
                           int64_t query_count, const int64_t* query_offsets,
                           const int32_t* query_vertices, int64_t not_found_id,
                           int64_t* out_matched_ids, int64_t* out_matched_rows) {
  if ((mode != 0 && mode != 1) || haystack_count < 0 || query_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (haystack_offsets == nullptr || query_offsets == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (haystack_count > 0 && haystack_ids == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (query_count > 0 && out_matched_ids == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  if (haystack_offsets[0] != 0 || query_offsets[0] != 0) {
    return PHX_MC_INVALID_INPUT;
  }
  const int64_t h_total = haystack_offsets[haystack_count];
  const int64_t q_total = query_offsets[query_count];
  if (h_total < 0 || q_total < 0 || (h_total > 0 && haystack_vertices == nullptr) ||
      (q_total > 0 && query_vertices == nullptr)) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  for (int64_t i = 0; i < haystack_count; ++i) {
    if (haystack_offsets[i + 1] < haystack_offsets[i]) return PHX_MC_INVALID_INPUT;
  }
  for (int64_t i = 0; i < query_count; ++i) {
    if (query_offsets[i + 1] < query_offsets[i]) return PHX_MC_INVALID_INPUT;
  }
  if (query_count == 0) return PHX_MC_OK;

  // Store canonical keys contiguously in one flat arena.
  std::vector<int32_t> key_arena;
  key_arena.reserve(static_cast<std::size_t>(h_total));
  std::vector<int64_t> key_offsets(static_cast<std::size_t>(haystack_count) + 1U, 0);
  std::vector<int32_t> scratch;

  // Open-addressed hash table storing row index (-1 = empty) with exact key comparison.
  std::size_t cap = 16;
  const std::size_t min_cap = static_cast<std::size_t>(haystack_count) * 2U + 16U;
  while (cap < min_cap)
    cap *= 2U;
  std::vector<int64_t> table(cap, -1);
  const std::size_t mask = cap - 1U;

  for (int64_t row = 0; row < haystack_count; ++row) {
    const int64_t b = haystack_offsets[row];
    const int64_t e = haystack_offsets[row + 1];
    const int64_t k = e - b;
    build_canonical_facet_key(mode, haystack_vertices + b, k, scratch);
    key_offsets[static_cast<std::size_t>(row)] = static_cast<int64_t>(key_arena.size());
    key_arena.insert(key_arena.end(), scratch.begin(), scratch.end());
    key_offsets[static_cast<std::size_t>(row) + 1U] = static_cast<int64_t>(key_arena.size());

    std::size_t slot = hash_int32_slice(scratch.data(), scratch.size()) & mask;
    while (table[slot] != -1) {
      const int64_t existing = table[slot];
      const int64_t eb = key_offsets[static_cast<std::size_t>(existing)];
      const int64_t ee = key_offsets[static_cast<std::size_t>(existing) + 1U];
      if (ee - eb == k && std::equal(scratch.begin(), scratch.end(), key_arena.data() + eb)) {
        // Match Python dict overwrite semantics: later row overwrites earlier row.
        table[slot] = row;
        break;
      }
      slot = (slot + 1U) & mask;
    }
    if (table[slot] == -1) {
      table[slot] = row;
    }
  }

  for (int64_t q = 0; q < query_count; ++q) {
    const int64_t qb = query_offsets[q];
    const int64_t qe = query_offsets[q + 1];
    const int64_t k = qe - qb;
    build_canonical_facet_key(mode, query_vertices + qb, k, scratch);
    std::size_t slot = hash_int32_slice(scratch.data(), scratch.size()) & mask;
    int64_t matched_row = -1;
    while (table[slot] != -1) {
      const int64_t existing = table[slot];
      const int64_t eb = key_offsets[static_cast<std::size_t>(existing)];
      const int64_t ee = key_offsets[static_cast<std::size_t>(existing) + 1U];
      if (ee - eb == k && std::equal(scratch.begin(), scratch.end(), key_arena.data() + eb)) {
        matched_row = existing;
        break;
      }
      slot = (slot + 1U) & mask;
    }
    out_matched_ids[q] = (matched_row >= 0) ? haystack_ids[matched_row] : not_found_id;
    if (out_matched_rows != nullptr) {
      out_matched_rows[q] = matched_row;
    }
  }
  return PHX_MC_OK;
}

}  // namespace phx::mc::mesh_io
