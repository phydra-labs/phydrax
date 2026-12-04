//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.4: Hash-indexed monomial symmetry generator tables, O(|G|*D) BFS
// group closure, sparse orbit CSR/array projectors, multiplication tables,
// twisted irrep cocycle verification, and deterministic positive-real Gram-Schmidt.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "phx_domain_cpu.h"

namespace {

using C128 = std::complex<double>;
using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::flat_hash_combine;
using phx::compute::flat_hash_mix64;
using phx::compute::FlatHashMap;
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

struct Int32VecKey {
  const int32_t* data = nullptr;
  std::size_t len = 0;
  std::size_t cached_hash = 0;

  static std::size_t compute_hash(const int32_t* ptr, std::size_t n) noexcept {
    std::size_t h = flat_hash_mix64(static_cast<uint64_t>(n));
    for (std::size_t i = 0; i < n; ++i) {
      h = flat_hash_combine(h,
                            flat_hash_mix64(static_cast<uint64_t>(static_cast<uint32_t>(ptr[i]))));
    }
    return h;
  }

  bool operator==(const Int32VecKey& other) const noexcept {
    if (len != other.len || cached_hash != other.cached_hash) return false;
    return len == 0 || std::memcmp(data, other.data, len * sizeof(int32_t)) == 0;
  }
};

struct Int32VecKeyHash {
  std::size_t operator()(const Int32VecKey& k) const noexcept { return k.cached_hash; }
};

inline bool complex_allclose(const C128* a, const C128* b, std::size_t n, double tol) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    if (!(std::abs(a[i] - b[i]) <= tol + tol * std::abs(b[i]))) return false;
  }
  return true;
}

inline bool complex_close(C128 a, C128 b, double tol) noexcept {
  return std::abs(a - b) <= tol + tol * std::abs(b);
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_lattice_generator_table(
    int64_t dim, int32_t n_sites, const int32_t* coordinates, const int32_t* site_perm,
    const int32_t* local_map_offsets, const int32_t* local_maps, const double* local_phases_c128,
    int32_t n_fermions, const int32_t* fermionic_sites, int32_t* out_perm, double* out_phases_c128,
    int32_t* out_error_code) {
  return guarded([&]() -> int32_t {
    if (dim <= 0 || n_sites <= 0 || n_fermions < 0 || coordinates == nullptr ||
        site_perm == nullptr || local_map_offsets == nullptr || local_maps == nullptr ||
        local_phases_c128 == nullptr || out_perm == nullptr || out_phases_c128 == nullptr ||
        out_error_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_fermions > 0 && fermionic_sites == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (dim > std::numeric_limits<int32_t>::max() || !addressable(dim, n_sites, sizeof(int32_t)) ||
        !addressable(dim, 2, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    *out_error_code = 0;
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t ns = static_cast<std::size_t>(n_sites);

    std::vector<uint8_t> site_seen(ns, 0);
    for (std::size_t s = 0; s < ns; ++s) {
      const int32_t dst = site_perm[s];
      if (dst < 0 || dst >= n_sites) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      if (site_seen[static_cast<std::size_t>(dst)]) return PHX_COMPUTE_INVALID_ARGUMENT;
      site_seen[static_cast<std::size_t>(dst)] = 1;
    }
    if (local_map_offsets[0] < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    for (std::size_t s = 0; s < ns; ++s) {
      if (local_map_offsets[s + 1] < local_map_offsets[s]) return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    FlatHashMap<Int32VecKey, int32_t, Int32VecKeyHash> coord_to_rank;
    for (std::size_t r = 0; r < d_u; ++r) {
      const int32_t* row = coordinates + r * ns;
      coord_to_rank.emplace(Int32VecKey{row, ns, Int32VecKey::compute_hash(row, ns)},
                            static_cast<int32_t>(r));
    }

    std::vector<int32_t> target_order(ns, -1);
    for (int32_t ord = 0; ord < n_fermions; ++ord) {
      const int32_t fs = fermionic_sites[ord];
      if (fs < 0 || fs >= n_sites) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      target_order[static_cast<std::size_t>(fs)] = ord;
    }

    std::vector<int32_t> target(ns, 0);
    std::vector<int32_t> occ_targets;
    occ_targets.reserve(static_cast<std::size_t>(n_fermions));
    std::vector<uint8_t> seen(d_u, 0);

    for (std::size_t r = 0; r < d_u; ++r) {
      const int32_t* coord = coordinates + r * ns;
      C128 phase(1.0, 0.0);
      for (std::size_t src = 0; src < ns; ++src) {
        const int32_t state = coord[src];
        const int32_t base = local_map_offsets[src];
        const int32_t span = local_map_offsets[src + 1] - base;
        if (state < 0 || state >= span) return PHX_COMPUTE_INDEX_RANGE_ERROR;
        const int32_t dst_site = site_perm[src];
        target[static_cast<std::size_t>(dst_site)] = local_maps[base + state];
        const std::size_t p_idx = static_cast<std::size_t>(base + state) * 2;
        phase *= C128(local_phases_c128[p_idx], local_phases_c128[p_idx + 1]);
      }
      if (n_fermions > 0) {
        occ_targets.clear();
        for (int32_t k = 0; k < n_fermions; ++k) {
          const int32_t src = fermionic_sites[k];
          if (coord[src] == 1) {
            occ_targets.push_back(site_perm[src]);
          }
        }
        int inv = 0;
        for (std::size_t i = 0; i < occ_targets.size(); ++i) {
          const int32_t oi = target_order[static_cast<std::size_t>(occ_targets[i])];
          for (std::size_t j = i + 1; j < occ_targets.size(); ++j) {
            if (oi > target_order[static_cast<std::size_t>(occ_targets[j])]) ++inv;
          }
        }
        if (inv & 1) phase = -phase;
      }
      const Int32VecKey key{target.data(), ns, Int32VecKey::compute_hash(target.data(), ns)};
      auto it = coord_to_rank.find(key);
      if (it == coord_to_rank.end()) {
        *out_error_code = 1;  // does not preserve direct sector
        return PHX_COMPUTE_OK;
      }
      const int32_t dst_rank = it->second;
      if (seen[static_cast<std::size_t>(dst_rank)]) {
        *out_error_code = 2;  // not bijective
        return PHX_COMPUTE_OK;
      }
      seen[static_cast<std::size_t>(dst_rank)] = 1;
      if (!(std::abs(std::abs(phase) - 1.0) <= 2.0e-12)) {
        *out_error_code = 3;  // not unitary (also fails closed on NaN)
        return PHX_COMPUTE_OK;
      }
      out_perm[r] = dst_rank;
      out_phases_c128[r * 2 + 0] = phase.real();
      out_phases_c128[r * 2 + 1] = phase.imag();
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_lattice_group_closure(
    int64_t dim, int32_t n_generators, const int32_t* gen_perms, const double* gen_phases_c128,
    const double* gen_chars_c128, double tolerance, int32_t max_group_order, int32_t* out_perms,
    double* out_phases_c128, double* out_chars_c128, int32_t* out_word_parent,
    int32_t* out_word_gen, int32_t* out_group_order, int32_t* out_error_code) {
  return guarded([&]() -> int32_t {
    if (dim <= 0 || n_generators <= 0 || max_group_order < 1 || !std::isfinite(tolerance) ||
        tolerance <= 0.0 || gen_perms == nullptr || gen_phases_c128 == nullptr ||
        gen_chars_c128 == nullptr || out_perms == nullptr || out_phases_c128 == nullptr ||
        out_chars_c128 == nullptr || out_word_parent == nullptr || out_word_gen == nullptr ||
        out_group_order == nullptr || out_error_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (dim > std::numeric_limits<int32_t>::max() ||
        !addressable3(static_cast<int64_t>(max_group_order), dim, 2, sizeof(double)) ||
        !addressable3(static_cast<int64_t>(n_generators), dim, 2, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    *out_error_code = 0;
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t ng = static_cast<std::size_t>(n_generators);
    for (std::size_t g = 0; g < ng; ++g) {
      const int32_t* g_perm = gen_perms + g * d_u;
      for (std::size_t i = 0; i < d_u; ++i) {
        if (g_perm[i] < 0 || static_cast<int64_t>(g_perm[i]) >= dim) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
      }
    }

    // Store group elements directly in caller output buffers (stable pointers!).
    // Identity element at index 0.
    for (std::size_t i = 0; i < d_u; ++i) {
      out_perms[i] = static_cast<int32_t>(i);
      out_phases_c128[i * 2 + 0] = 1.0;
      out_phases_c128[i * 2 + 1] = 0.0;
    }
    out_chars_c128[0] = 1.0;
    out_chars_c128[1] = 0.0;
    out_word_parent[0] = -1;
    out_word_gen[0] = -1;
    int32_t order = 1;

    // Hash map from permutation vector -> list of element indices with that permutation.
    FlatHashMap<Int32VecKey, std::vector<int32_t>, Int32VecKeyHash> buckets;
    buckets.emplace(Int32VecKey{out_perms, d_u, Int32VecKey::compute_hash(out_perms, d_u)},
                    std::vector<int32_t>{0});

    std::vector<int32_t> cand_perm(d_u);
    std::vector<C128> cand_phase(d_u);

    int32_t cursor = 0;
    while (cursor < order) {
      const int32_t* base_perm = out_perms + static_cast<std::size_t>(cursor) * d_u;
      const C128* base_phase = reinterpret_cast<const C128*>(
          out_phases_c128 + static_cast<std::size_t>(cursor) * d_u * 2);
      const C128 base_char(out_chars_c128[cursor * 2 + 0], out_chars_c128[cursor * 2 + 1]);

      for (std::size_t g = 0; g < ng; ++g) {
        const int32_t* g_perm = gen_perms + g * d_u;
        const C128* g_phase = reinterpret_cast<const C128*>(gen_phases_c128 + g * d_u * 2);
        const C128 g_char(gen_chars_c128[g * 2 + 0], gen_chars_c128[g * 2 + 1]);

        for (std::size_t i = 0; i < d_u; ++i) {
          const std::size_t bp = static_cast<std::size_t>(base_perm[i]);
          cand_perm[i] = g_perm[bp];
          cand_phase[i] = base_phase[i] * g_phase[bp];
        }
        const C128 cand_char = base_char * g_char;

        const Int32VecKey key{cand_perm.data(), d_u,
                              Int32VecKey::compute_hash(cand_perm.data(), d_u)};
        bool matched = false;
        auto it = buckets.find(key);
        if (it != buckets.end()) {
          for (int32_t idx : it->second) {
            const C128* existing_phase = reinterpret_cast<const C128*>(
                out_phases_c128 + static_cast<std::size_t>(idx) * d_u * 2);
            const C128 existing_char(out_chars_c128[idx * 2 + 0], out_chars_c128[idx * 2 + 1]);
            if (complex_close(existing_char, cand_char, tolerance) &&
                complex_allclose(existing_phase, cand_phase.data(), d_u, tolerance)) {
              matched = true;
              break;
            }
          }
        }
        if (matched) continue;

        if (order >= max_group_order) {
          *out_group_order = order;
          *out_error_code = 1;  // exceeds maximum_group_order
          return PHX_COMPUTE_OK;
        }

        const std::size_t slot = static_cast<std::size_t>(order);
        int32_t* dst_perm = out_perms + slot * d_u;
        std::copy(cand_perm.begin(), cand_perm.end(), dst_perm);
        double* dst_phase = out_phases_c128 + slot * d_u * 2;
        for (std::size_t i = 0; i < d_u; ++i) {
          dst_phase[i * 2 + 0] = cand_phase[i].real();
          dst_phase[i * 2 + 1] = cand_phase[i].imag();
        }
        out_chars_c128[slot * 2 + 0] = cand_char.real();
        out_chars_c128[slot * 2 + 1] = cand_char.imag();
        out_word_parent[slot] = cursor;
        out_word_gen[slot] = static_cast<int32_t>(g);
        if (it != buckets.end()) {
          it->second.push_back(order);
        } else {
          buckets.emplace(Int32VecKey{dst_perm, d_u, key.cached_hash}, std::vector<int32_t>{order});
        }
        ++order;
      }
      ++cursor;
    }

    *out_group_order = order;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_lattice_orbit_projector(
    int64_t dim, int32_t group_order, const int32_t* perms, const double* phases_c128,
    const double* chars_c128, double tolerance, int32_t max_orbit_dim, int32_t* out_raw_to_orbit,
    double* out_embedding_c128, int32_t* out_rep_raw_indices, int32_t* out_orbit_sizes,
    int32_t* out_orbit_dim, int32_t* out_error_code) {
  return guarded([&]() -> int32_t {
    if (dim <= 0 || group_order <= 0 || max_orbit_dim < 1 || !std::isfinite(tolerance) ||
        tolerance <= 0.0 || perms == nullptr || phases_c128 == nullptr || chars_c128 == nullptr ||
        out_raw_to_orbit == nullptr || out_embedding_c128 == nullptr ||
        out_rep_raw_indices == nullptr || out_orbit_sizes == nullptr || out_orbit_dim == nullptr ||
        out_error_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (dim > std::numeric_limits<int32_t>::max() ||
        !addressable3(static_cast<int64_t>(group_order), dim, 2, sizeof(double)) ||
        !addressable(dim, 2, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t g_u = static_cast<std::size_t>(group_order);
    for (std::size_t idx = 0; idx < g_u * d_u; ++idx) {
      if (perms[idx] < 0 || static_cast<int64_t>(perms[idx]) >= dim) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    *out_error_code = 0;
    *out_orbit_dim = 0;
    std::fill(out_raw_to_orbit, out_raw_to_orbit + d_u, -1);
    std::fill(out_embedding_c128, out_embedding_c128 + d_u * 2, 0.0);

    std::vector<uint8_t> visited(d_u, 0);
    std::vector<int32_t> stamp(d_u, -1);
    std::vector<C128> acc(d_u, C128(0.0, 0.0));
    std::vector<int32_t> touched;
    touched.reserve(g_u);

    int32_t orbit_dim = 0;
    for (std::size_t seed = 0; seed < d_u; ++seed) {
      if (visited[seed]) continue;
      int32_t rep = static_cast<int32_t>(seed);
      for (std::size_t g = 0; g < g_u; ++g) {
        const int32_t img = perms[g * d_u + seed];
        visited[static_cast<std::size_t>(img)] = 1;
        if (img < rep) rep = img;
      }

      touched.clear();
      const int32_t cur_stamp = static_cast<int32_t>(seed);
      const std::size_t rep_u = static_cast<std::size_t>(rep);
      for (std::size_t g = 0; g < g_u; ++g) {
        const int32_t target = perms[g * d_u + rep_u];
        const std::size_t tu = static_cast<std::size_t>(target);
        const C128 ch(chars_c128[g * 2 + 0], chars_c128[g * 2 + 1]);
        const std::size_t p_idx = (g * d_u + rep_u) * 2;
        const C128 ph(phases_c128[p_idx], phases_c128[p_idx + 1]);
        if (stamp[tu] != cur_stamp) {
          stamp[tu] = cur_stamp;
          acc[tu] = std::conj(ch) * ph;
          touched.push_back(target);
        } else {
          acc[tu] += std::conj(ch) * ph;
        }
      }

      double norm_sq = 0.0;
      for (int32_t t : touched)
        norm_sq += std::norm(acc[static_cast<std::size_t>(t)]);
      const double norm = std::sqrt(norm_sq);
      if (!(norm > tolerance)) continue;

      if (orbit_dim >= max_orbit_dim) {
        *out_orbit_dim = orbit_dim;
        *out_error_code = 1;  // exceeds maximum_orbit_dimension
        return PHX_COMPUTE_OK;
      }

      int32_t support_count = 0;
      for (int32_t t : touched) {
        const std::size_t tu = static_cast<std::size_t>(t);
        const C128 val = acc[tu] / norm;
        if (std::abs(val) > tolerance) {
          out_raw_to_orbit[tu] = orbit_dim;
          out_embedding_c128[tu * 2 + 0] = val.real();
          out_embedding_c128[tu * 2 + 1] = val.imag();
          ++support_count;
        }
      }
      out_rep_raw_indices[orbit_dim] = rep;
      out_orbit_sizes[orbit_dim] = support_count;
      ++orbit_dim;
    }

    if (orbit_dim == 0) {
      *out_error_code = 2;  // empty sector
      return PHX_COMPUTE_OK;
    }
    *out_orbit_dim = orbit_dim;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_lattice_product_table(int64_t dim, int32_t group_order,
                                                          const int32_t* perms,
                                                          const double* phases_c128,
                                                          double tolerance, int32_t* out_mult_table,
                                                          int32_t* out_unique_ok) {
  return guarded([&]() -> int32_t {
    if (dim <= 0 || group_order <= 0 || !std::isfinite(tolerance) || tolerance <= 0.0 ||
        perms == nullptr || phases_c128 == nullptr || out_mult_table == nullptr ||
        out_unique_ok == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (dim > std::numeric_limits<int32_t>::max() ||
        !addressable3(static_cast<int64_t>(group_order), dim, 2, sizeof(double)) ||
        !addressable(static_cast<int64_t>(group_order), static_cast<int64_t>(group_order),
                     sizeof(int32_t))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t g_u = static_cast<std::size_t>(group_order);
    for (std::size_t idx = 0; idx < g_u * d_u; ++idx) {
      if (perms[idx] < 0 || static_cast<int64_t>(perms[idx]) >= dim) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    *out_unique_ok = 1;

    FlatHashMap<Int32VecKey, std::vector<int32_t>, Int32VecKeyHash> buckets;
    for (std::size_t idx = 0; idx < g_u; ++idx) {
      const int32_t* p = perms + idx * d_u;
      const Int32VecKey key{p, d_u, Int32VecKey::compute_hash(p, d_u)};
      buckets[key].push_back(static_cast<int32_t>(idx));
    }

    std::vector<int32_t> prod_perm(d_u);
    std::vector<C128> prod_phase(d_u);
    for (std::size_t left = 0; left < g_u; ++left) {
      const int32_t* lp = perms + left * d_u;
      const C128* lph = reinterpret_cast<const C128*>(phases_c128 + left * d_u * 2);
      for (std::size_t right = 0; right < g_u; ++right) {
        const int32_t* rp = perms + right * d_u;
        const C128* rph = reinterpret_cast<const C128*>(phases_c128 + right * d_u * 2);
        for (std::size_t i = 0; i < d_u; ++i) {
          const std::size_t rpi = static_cast<std::size_t>(rp[i]);
          prod_perm[i] = lp[rpi];
          prod_phase[i] = lph[rpi] * rph[i];
        }
        const Int32VecKey key{prod_perm.data(), d_u,
                              Int32VecKey::compute_hash(prod_perm.data(), d_u)};
        auto it = buckets.find(key);
        int32_t matches = 0;
        int32_t found_idx = -1;
        if (it != buckets.end()) {
          for (int32_t idx : it->second) {
            const C128* ph = reinterpret_cast<const C128*>(phases_c128 +
                                                           static_cast<std::size_t>(idx) * d_u * 2);
            if (complex_allclose(ph, prod_phase.data(), d_u, tolerance)) {
              ++matches;
              found_idx = idx;
            }
          }
        }
        if (matches != 1) {
          *out_unique_ok = 0;
          return PHX_COMPUTE_OK;
        }
        out_mult_table[left * g_u + right] = found_idx;
      }
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_lattice_irrep_cocycle(
    int32_t group_order, int32_t irrep_dim, const int32_t* mult_table, const double* matrices_c128,
    const uint8_t* antiunitary_flags, int32_t is_projective, double tolerance,
    double* out_cocycle_c128, double* out_max_residual, double* out_max_modulus_error,
    double* out_cocycle_residual, int32_t* out_error_code) {
  return guarded([&]() -> int32_t {
    if (group_order <= 0 || irrep_dim <= 0 || !std::isfinite(tolerance) || tolerance <= 0.0 ||
        mult_table == nullptr || matrices_c128 == nullptr || antiunitary_flags == nullptr ||
        out_cocycle_c128 == nullptr || out_max_residual == nullptr ||
        out_max_modulus_error == nullptr || out_cocycle_residual == nullptr ||
        out_error_code == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable3(static_cast<int64_t>(group_order), static_cast<int64_t>(group_order), 2,
                      sizeof(double)) ||
        !addressable3(static_cast<int64_t>(group_order), static_cast<int64_t>(irrep_dim),
                      static_cast<int64_t>(irrep_dim), 2 * sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t g_u = static_cast<std::size_t>(group_order);
    const std::size_t d_u = static_cast<std::size_t>(irrep_dim);
    const std::size_t d2 = d_u * d_u;
    for (std::size_t idx = 0; idx < g_u * g_u; ++idx) {
      if (mult_table[idx] < 0 || mult_table[idx] >= group_order) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
    *out_error_code = 0;
    *out_max_residual = 0.0;
    *out_max_modulus_error = 0.0;
    *out_cocycle_residual = 0.0;

    const C128* mats = reinterpret_cast<const C128*>(matrices_c128);
    C128* cocycle = reinterpret_cast<C128*>(out_cocycle_c128);
    std::vector<C128> prod(d2);

    double max_res = 0.0;
    double max_mod_err = 0.0;

    for (std::size_t l = 0; l < g_u; ++l) {
      const C128* ml = mats + l * d2;
      const bool anti_l = antiunitary_flags[l] != 0;
      for (std::size_t r = 0; r < g_u; ++r) {
        const C128* mr = mats + r * d2;
        const bool anti_r = antiunitary_flags[r] != 0;
        const bool flag = anti_l != anti_r;
        const std::size_t tgt_idx = static_cast<std::size_t>(mult_table[l * g_u + r]);
        if (flag != (antiunitary_flags[tgt_idx] != 0)) {
          *out_error_code = 1;
          return PHX_COMPUTE_OK;
        }
        for (std::size_t i = 0; i < d_u; ++i) {
          for (std::size_t j = 0; j < d_u; ++j) {
            C128 acc(0.0, 0.0);
            for (std::size_t k = 0; k < d_u; ++k) {
              const C128 b = anti_l ? std::conj(mr[k * d_u + j]) : mr[k * d_u + j];
              acc += ml[i * d_u + k] * b;
            }
            prod[i * d_u + j] = acc;
          }
        }
        const C128* mt = mats + tgt_idx * d2;
        C128 tr(0.0, 0.0);
        for (std::size_t i = 0; i < d2; ++i) {
          tr += prod[i] * std::conj(mt[i]);
        }
        C128 phase = tr / static_cast<double>(irrep_dim);
        const double pabs = std::abs(phase);
        if (!(pabs > tolerance)) {
          *out_error_code = 2;
          return PHX_COMPUTE_OK;
        }
        const double mod_err = std::abs(pabs - 1.0);
        if (!(mod_err <= max_mod_err)) max_mod_err = mod_err;
        phase /= pabs;
        double diff_sq = 0.0;
        for (std::size_t i = 0; i < d2; ++i) {
          diff_sq += std::norm(prod[i] - phase * mt[i]);
        }
        const double residual = std::sqrt(diff_sq);
        if (!(residual <= max_res)) max_res = residual;
        cocycle[l * g_u + r] = phase;

        if (is_projective == 0 &&
            (!(residual <= tolerance) || !(std::abs(phase - C128(1.0, 0.0)) <= tolerance))) {
          *out_max_residual = max_res;
          *out_max_modulus_error = max_mod_err;
          *out_error_code = 3;
          return PHX_COMPUTE_OK;
        }
        if (is_projective != 0 && !(residual <= tolerance)) {
          *out_max_residual = max_res;
          *out_max_modulus_error = max_mod_err;
          *out_error_code = 4;
          return PHX_COMPUTE_OK;
        }
      }
    }

    double cocycle_res = 0.0;
    for (std::size_t a = 0; a < g_u; ++a) {
      const bool anti_a = antiunitary_flags[a] != 0;
      for (std::size_t b = 0; b < g_u; ++b) {
        const std::size_t ab = static_cast<std::size_t>(mult_table[a * g_u + b]);
        const C128 cab = cocycle[a * g_u + b];
        for (std::size_t c = 0; c < g_u; ++c) {
          const std::size_t bc = static_cast<std::size_t>(mult_table[b * g_u + c]);
          const C128 lhs = cab * cocycle[ab * g_u + c];
          const C128 cbc = anti_a ? std::conj(cocycle[b * g_u + c]) : cocycle[b * g_u + c];
          const C128 rhs = cbc * cocycle[a * g_u + bc];
          const double d = std::abs(lhs - rhs);
          if (!(d <= cocycle_res)) cocycle_res = d;
        }
      }
    }
    *out_max_residual = max_res;
    *out_max_modulus_error = max_mod_err;
    *out_cocycle_residual = cocycle_res;
    if (!(cocycle_res <= 10.0 * tolerance)) {
      *out_error_code = 5;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_lattice_gram_schmidt(int64_t dim, int32_t multiplicity,
                                                         const double* projector_c128,
                                                         double tolerance, double* out_seeds_c128,
                                                         int32_t* out_pivots, int32_t* out_found) {
  return guarded([&]() -> int32_t {
    if (dim <= 0 || multiplicity <= 0 || !std::isfinite(tolerance) || tolerance <= 0.0 ||
        projector_c128 == nullptr || out_seeds_c128 == nullptr || out_pivots == nullptr ||
        out_found == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (dim > std::numeric_limits<int32_t>::max() || !addressable3(dim, dim, 2, sizeof(double)) ||
        !addressable3(dim, static_cast<int64_t>(multiplicity), 2, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const std::size_t d_u = static_cast<std::size_t>(dim);
    const std::size_t m_u = static_cast<std::size_t>(multiplicity);
    const C128* proj = reinterpret_cast<const C128*>(projector_c128);

    std::vector<std::vector<C128>> vecs;
    vecs.reserve(m_u);
    std::vector<C128> work(d_u);
    int32_t found = 0;

    for (std::size_t pivot = 0; pivot < d_u; ++pivot) {
      for (std::size_t r = 0; r < d_u; ++r) {
        work[r] = proj[r * d_u + pivot];
      }
      // Two-pass classical modified Gram-Schmidt re-orthogonalization.
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& bv : vecs) {
          C128 dot(0.0, 0.0);
          for (std::size_t r = 0; r < d_u; ++r)
            dot += std::conj(bv[r]) * work[r];
          for (std::size_t r = 0; r < d_u; ++r)
            work[r] -= dot * bv[r];
        }
      }
      double norm_sq = 0.0;
      for (std::size_t r = 0; r < d_u; ++r)
        norm_sq += std::norm(work[r]);
      const double norm = std::sqrt(norm_sq);
      if (!(norm > tolerance)) continue;
      for (std::size_t r = 0; r < d_u; ++r)
        work[r] /= norm;

      std::size_t phase_pivot = d_u;
      for (std::size_t r = 0; r < d_u; ++r) {
        if (std::abs(work[r]) > tolerance) {
          phase_pivot = r;
          break;
        }
      }
      if (phase_pivot < d_u) {
        const double ang = std::atan2(work[phase_pivot].imag(), work[phase_pivot].real());
        const C128 rot(std::cos(-ang), std::sin(-ang));
        for (std::size_t r = 0; r < d_u; ++r)
          work[r] *= rot;
      }
      vecs.push_back(work);
      out_pivots[found] = static_cast<int32_t>(pivot);
      ++found;
      if (found == multiplicity) break;
    }

    *out_found = found;
    // Output shape is (dim, multiplicity) row-major complex128 matching np.stack(vectors, axis=1).
    for (int32_t k = 0; k < found; ++k) {
      const auto& v = vecs[static_cast<std::size_t>(k)];
      for (std::size_t r = 0; r < d_u; ++r) {
        const std::size_t idx = (r * m_u + static_cast<std::size_t>(k)) * 2;
        out_seeds_c128[idx + 0] = v[r].real();
        out_seeds_c128[idx + 1] = v[r].imag();
      }
    }
    return PHX_COMPUTE_OK;
  });
}

}  // extern "C"
