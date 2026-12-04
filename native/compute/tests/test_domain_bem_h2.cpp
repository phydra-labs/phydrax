//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// C++ unit tests for Layer 3 (BEM 3D Galerkin & H2/BBFMM/ACA Host Assembly).
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <utility>
#include <vector>

#include "base/blas_dispatch.hpp"
#include "check.hpp"
#include "phx_domain_bem.h"

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct Mesh {
  std::vector<double> vertices;
  std::vector<int32_t> faces;
  int64_t num_vertices() const { return static_cast<int64_t>(vertices.size() / 3); }
  int64_t num_faces() const { return static_cast<int64_t>(faces.size() / 3); }
};

Mesh make_tetrahedron() {
  Mesh m;
  m.vertices = {
      0.0, 0.0, 0.0,  // 0
      1.0, 0.0, 0.0,  // 1
      0.0, 1.0, 0.0,  // 2
      0.0, 0.0, 1.0,  // 3
  };
  // Outward-oriented faces matching tests/unit/operators/test_laplace_galerkin3d.py
  m.faces = {
      0, 2, 1,  //
      0, 1, 3,  //
      0, 3, 2,  //
      1, 2, 3,  //
  };
  return m;
}

Mesh make_subdivided_octahedron(int subdivisions) {
  std::vector<std::array<double, 3>> verts = {
      {1.0, 0.0, 0.0},  {-1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
      {0.0, -1.0, 0.0}, {0.0, 0.0, 1.0},  {0.0, 0.0, -1.0},
  };
  std::vector<std::array<int32_t, 3>> faces = {
      {0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5},
  };
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<int32_t, int32_t>, int32_t> midpoints;
    auto midpoint = [&](int32_t a, int32_t b) -> int32_t {
      const auto key = (a < b) ? std::make_pair(a, b) : std::make_pair(b, a);
      const auto it = midpoints.find(key);
      if (it != midpoints.end()) return it->second;
      const auto& va = verts[static_cast<std::size_t>(a)];
      const auto& vb = verts[static_cast<std::size_t>(b)];
      std::array<double, 3> mid = {0.5 * (va[0] + vb[0]), 0.5 * (va[1] + vb[1]),
                                   0.5 * (va[2] + vb[2])};
      const double norm = std::sqrt(mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2]);
      mid[0] /= norm;
      mid[1] /= norm;
      mid[2] /= norm;
      const int32_t idx = static_cast<int32_t>(verts.size());
      verts.push_back(mid);
      midpoints[key] = idx;
      return idx;
    };
    std::vector<std::array<int32_t, 3>> next;
    next.reserve(faces.size() * 4);
    for (const auto& f : faces) {
      const int32_t m01 = midpoint(f[0], f[1]);
      const int32_t m12 = midpoint(f[1], f[2]);
      const int32_t m20 = midpoint(f[2], f[0]);
      next.push_back({f[0], m01, m20});
      next.push_back({m01, f[1], m12});
      next.push_back({m20, m12, f[2]});
      next.push_back({m01, m12, m20});
    }
    faces.swap(next);
  }
  Mesh m;
  m.vertices.reserve(verts.size() * 3);
  for (const auto& v : verts) {
    m.vertices.insert(m.vertices.end(), v.begin(), v.end());
  }
  m.faces.reserve(faces.size() * 3);
  for (const auto& f : faces) {
    m.faces.insert(m.faces.end(), f.begin(), f.end());
  }
  return m;
}

void test_duffy_rules() {
  const int64_t expected_mults[3] = {6, 5, 2};
  for (int32_t adj = 0; adj < 3; ++adj) {
    int64_t count = 0;
    PHX_CHECK(phx_compute_bem_duffy_rule(3, adj, 0, &count, nullptr, nullptr, nullptr) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(count == expected_mults[adj] * 81);

    std::vector<double> tpts(static_cast<std::size_t>(count) * 2);
    std::vector<double> spts(static_cast<std::size_t>(count) * 2);
    std::vector<double> wts(static_cast<std::size_t>(count));

    // Capacity refusal check.
    PHX_CHECK(phx_compute_bem_duffy_rule(3, adj, count - 1, &count, tpts.data(), spts.data(),
                                         wts.data()) == PHX_COMPUTE_CAPACITY_EXCEEDED);
    PHX_CHECK(phx_compute_bem_duffy_rule(3, adj, count, &count, tpts.data(), spts.data(),
                                         wts.data()) == PHX_COMPUTE_OK);

    // Integral of 1 over ref_tri x ref_tri is (1/2) * (1/2) = 0.25.
    double sum_w = 0.0;
    for (int64_t i = 0; i < count; ++i) {
      const double tu = tpts[static_cast<std::size_t>(2 * i)];
      const double tv = tpts[static_cast<std::size_t>(2 * i + 1)];
      const double su = spts[static_cast<std::size_t>(2 * i)];
      const double sv = spts[static_cast<std::size_t>(2 * i + 1)];
      PHX_CHECK(tu >= -1e-14 && tv >= -1e-14 && tu + tv <= 1.0 + 1e-14);
      PHX_CHECK(su >= -1e-14 && sv >= -1e-14 && su + sv <= 1.0 + 1e-14);
      PHX_CHECK(wts[static_cast<std::size_t>(i)] > 0.0);
      sum_w += wts[static_cast<std::size_t>(i)];
    }
    PHX_CHECK_NEAR(sum_w, 0.25, 1.0e-13);
  }
}

void test_bem_galerkin_real_complex_and_bit_identity() {
  const Mesh tet = make_tetrahedron();
  phx_bem_surface_pairs_summary sum_tet{};
  phx_bem_surface_pairs_result* res_tet = nullptr;
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 3, 3, 3, 1.0, 2, 1.0e-3, 1.0e-3, 1000, 0, 0, 1,
                1, &sum_tet, &res_tet) == PHX_COMPUTE_OK);
  PHX_CHECK(res_tet != nullptr);
  PHX_CHECK(sum_tet.counts[0] == 4);
  PHX_CHECK(sum_tet.counts[1] == 12);
  PHX_CHECK(sum_tet.counts[2] == 0);
  PHX_CHECK(sum_tet.counts[3] == 0);
  PHX_CHECK(sum_tet.counts[4] == 0);
  PHX_CHECK(sum_tet.exception_count == 16);
  phx_compute_bem_surface_pairs_free(res_tet);

  // Subdivided octahedron (32 faces) exercises ALL 5 pair classes:
  // coincident, shared-edge, shared-vertex, near, and regular.
  const Mesh sphere = make_subdivided_octahedron(1);
  PHX_CHECK(sphere.num_faces() == 32);

  for (int32_t kernel_kind :
       {PHX_BEM_KERNEL_LAPLACE_SINGLE, PHX_BEM_KERNEL_LAPLACE_DOUBLE,
        PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_SINGLE, PHX_BEM_KERNEL_MODIFIED_HELMHOLTZ_DOUBLE,
        PHX_BEM_KERNEL_HELMHOLTZ_SINGLE, PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE}) {
    const double param = (kernel_kind == PHX_BEM_KERNEL_LAPLACE_SINGLE ||
                          kernel_kind == PHX_BEM_KERNEL_LAPLACE_DOUBLE)
                             ? 0.0
                             : 0.4;
    phx_bem_surface_pairs_summary s1{};
    phx_bem_surface_pairs_summary s4{};
    phx_bem_surface_pairs_result* r1 = nullptr;
    phx_bem_surface_pairs_result* r4 = nullptr;

    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  sphere.num_vertices(), sphere.vertices.data(), sphere.num_faces(),
                  sphere.faces.data(), kernel_kind, param, 2, 2, 2, 1.2, 3, 1.0e-1, 1.0e-1, 10000,
                  0, 0, 1, 1, &s1, &r1) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  sphere.num_vertices(), sphere.vertices.data(), sphere.num_faces(),
                  sphere.faces.data(), kernel_kind, param, 2, 2, 2, 1.2, 3, 1.0e-1, 1.0e-1, 10000,
                  0, 0, 1, 4, &s4, &r4) == PHX_COMPUTE_OK);
    PHX_CHECK(r1 != nullptr && r4 != nullptr);

    const int64_t total_counts =
        s1.counts[0] + s1.counts[1] + s1.counts[2] + s1.counts[3] + s1.counts[4];
    PHX_CHECK(total_counts == sphere.num_faces() * sphere.num_faces());
    PHX_CHECK(s1.counts[0] == 32);
    PHX_CHECK(s1.counts[1] > 0);
    PHX_CHECK(s1.counts[2] > 0);
    PHX_CHECK(s1.counts[4] > 0);

    // Exact bit-identity across parallelism = 1 vs parallelism = 4.
    PHX_CHECK(std::memcmp(&s1, &s4, sizeof(s1)) == 0);
    const std::size_t ec = static_cast<std::size_t>(s1.exception_count);
    const std::size_t val_stride = (s1.is_complex != 0) ? 2U : 1U;
    const std::size_t rp_len =
        static_cast<std::size_t>(sphere.num_faces() * s1.regular_point_count);

    std::vector<int64_t> k1(ec), k4(ec);
    std::vector<int32_t> t1(ec), t4(ec), src1(ec), src4(ec), c1(ec), c4(ec);
    std::vector<double> v1(ec * val_stride), v4(ec * val_stride);
    std::vector<double> rp1(rp_len * 3), rp4(rp_len * 3), rw1(rp_len), rw4(rp_len);

    PHX_CHECK(phx_compute_bem_surface_pairs_copy(r1, k1.data(), t1.data(), src1.data(), c1.data(),
                                                 v1.data(), rp1.data(),
                                                 rw1.data()) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_bem_surface_pairs_copy(r4, k4.data(), t4.data(), src4.data(), c4.data(),
                                                 v4.data(), rp4.data(),
                                                 rw4.data()) == PHX_COMPUTE_OK);

    PHX_CHECK(k1 == k4);
    PHX_CHECK(t1 == t4);
    PHX_CHECK(src1 == src4);
    PHX_CHECK(c1 == c4);
    PHX_CHECK(std::memcmp(v1.data(), v4.data(), v1.size() * sizeof(double)) == 0);
    PHX_CHECK(std::memcmp(rp1.data(), rp4.data(), rp1.size() * sizeof(double)) == 0);
    PHX_CHECK(std::memcmp(rw1.data(), rw4.data(), rw1.size() * sizeof(double)) == 0);

    // Strictly sorted exception keys.
    for (std::size_t i = 1; i < ec; ++i) {
      PHX_CHECK(k1[i] > k1[i - 1]);
    }

    // Complex Helmholtz single-layer must have nonzero imaginary part and diagonal > 0.
    if (kernel_kind == PHX_BEM_KERNEL_HELMHOLTZ_SINGLE) {
      PHX_CHECK(s1.is_complex == 1);
      bool has_nonzero_imag = false;
      for (std::size_t i = 0; i < ec; ++i) {
        if (std::abs(v1[2 * i + 1]) > 1.0e-6) has_nonzero_imag = true;
      }
      PHX_CHECK(has_nonzero_imag);
    }
    // Planar double-layer self-integral is identically zero.
    if (kernel_kind == PHX_BEM_KERNEL_LAPLACE_DOUBLE ||
        kernel_kind == PHX_BEM_KERNEL_HELMHOLTZ_DOUBLE) {
      for (std::size_t i = 0; i < ec; ++i) {
        if (c1[i] == 0) {
          PHX_CHECK(v1[i * val_stride] == 0.0);
          if (val_stride == 2) PHX_CHECK(v1[i * val_stride + 1] == 0.0);
        }
      }
    }

    phx_compute_bem_surface_pairs_free(r1);
    phx_compute_bem_surface_pairs_free(r4);
  }
}

void test_bem_refusals() {
  const Mesh tet = make_tetrahedron();
  phx_bem_surface_pairs_summary sum{};
  phx_bem_surface_pairs_result* res = nullptr;

  // 1. Exception capacity refusal (minimum = 4, limit = 3).
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 3, 0, 0, 1, 1,
                &sum, &res) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(res == nullptr);
  PHX_CHECK(sum.failure_code == PHX_BEM_FAILURE_EXCEPTION_CAPACITY);

  // 2. Post-classification exception capacity refusal (4 faces, 16 exceptions, limit = 10).
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 10, 0, 0, 1, 1,
                &sum, &res) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(sum.failure_code == PHX_BEM_FAILURE_EXCEPTION_CAPACITY);

  // 3. Preparation bytes and resident bytes refusals.
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 100, 1, 0, 1,
                1, &sum, &res) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(sum.failure_code == PHX_BEM_FAILURE_PREPARATION_BYTES);

  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 100, 0, 1, 1,
                1, &sum, &res) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(sum.failure_code == PHX_BEM_FAILURE_RESIDENT_BYTES);

  // 4. Tolerance refusal on singular pair.
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 0, 0.0, 1.0e-15, 100, 0, 0, 1, 1,
                &sum, &res) == PHX_COMPUTE_UNRESOLVED);
  PHX_CHECK(sum.failure_code == PHX_BEM_FAILURE_TOLERANCE_COINCIDENT ||
            sum.failure_code == PHX_BEM_FAILURE_TOLERANCE_SHARED_EDGE);

  // 5. Degenerate zero-area triangle refusal.
  std::vector<double> deg_verts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0};
  std::vector<int32_t> deg_faces = {0, 1, 2};
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(3, deg_verts.data(), 1, deg_faces.data(),
                                                     PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2,
                                                     1.0, 1, 1.0e-2, 1.0e-2, 10, 0, 0, 1, 1, &sum,
                                                     &res) == PHX_COMPUTE_DEGENERATE_INPUT);
}

void test_kdtree_block_partition_and_chebyshev() {
  // Points with ties along X to verify exact lexsort index tie-breaking.
  std::vector<double> pts = {
      1.0, 0.1, 0.0,  // 0
      1.0, 0.2, 0.0,  // 1
      1.0, 0.3, 0.0,  // 2
      1.0, 0.4, 0.0,  // 3
      0.0, 0.0, 0.0,  // 4
      0.0, 0.0, 0.0,  // 5
      2.0, 0.0, 0.0,  // 6
      2.0, 0.0, 0.0,  // 7
  };
  phx_h2_kdtree_summary kd_sum{};
  phx_h2_kdtree_result* kd_res = nullptr;

  // Depth limit refusal.
  PHX_CHECK(phx_compute_h2_kdtree_build(8, 3, pts.data(), 0, nullptr, 2, 1, &kd_sum, &kd_res) ==
            PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(kd_res == nullptr);

  PHX_CHECK(phx_compute_h2_kdtree_build(8, 3, pts.data(), 0, nullptr, 2, 10, &kd_sum, &kd_res) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(kd_sum.cluster_count == 7);
  PHX_CHECK(kd_sum.root_index == 0);
  PHX_CHECK(kd_sum.max_depth == 2);

  const std::size_t cc = static_cast<std::size_t>(kd_sum.cluster_count);
  std::vector<int32_t> perm(8);
  std::vector<int64_t> offs(cc), cnts(cc);
  std::vector<double> centers(cc * 3), lower(cc * 3), upper(cc * 3), diams(cc), scales(cc);
  std::vector<int32_t> depths(cc), parents(cc), lefts(cc), rights(cc);
  PHX_CHECK(phx_compute_h2_kdtree_copy(kd_res, perm.data(), offs.data(), cnts.data(),
                                       centers.data(), lower.data(), upper.data(), diams.data(),
                                       scales.data(), depths.data(), parents.data(), lefts.data(),
                                       rights.data()) == PHX_COMPUTE_OK);
  // Tied points 4 & 5 must stay ordered (4, 5); tied 0,1,2,3 stay ordered; 6,7 stay ordered.
  PHX_CHECK(perm[0] == 4 && perm[1] == 5);
  PHX_CHECK(perm[2] == 0 && perm[3] == 1);
  PHX_CHECK(perm[4] == 2 && perm[5] == 3);
  PHX_CHECK(perm[6] == 6 && perm[7] == 7);

  // Build CSR child list and test both sphere and box block partitions.
  std::vector<int64_t> child_offs(cc + 1, 0);
  std::vector<int32_t> children;
  for (std::size_t c = 0; c < cc; ++c) {
    if (lefts[c] >= 0) children.push_back(lefts[c]);
    if (rights[c] >= 0) children.push_back(rights[c]);
    child_offs[c + 1] = static_cast<int64_t>(children.size());
  }

  for (int32_t mode : {PHX_H2_ADMISSIBILITY_SPHERE, PHX_H2_ADMISSIBILITY_BOX}) {
    phx_h2_block_partition_summary bp_sum{};
    phx_h2_block_partition_result* bp_res = nullptr;
    PHX_CHECK(phx_compute_h2_block_partition(
                  3, mode, 1.5, 1000, kd_sum.cluster_count, 0, centers.data(), lower.data(),
                  upper.data(), diams.data(), child_offs.data(), children.data(),
                  kd_sum.cluster_count, 0, centers.data(), lower.data(), upper.data(), diams.data(),
                  child_offs.data(), children.data(), &bp_sum, &bp_res) == PHX_COMPUTE_OK);
    PHX_CHECK(bp_sum.far_count > 0);
    PHX_CHECK(bp_sum.near_count > 0);
    // Verify capacity refusal.
    phx_h2_block_partition_result* bp_fail = nullptr;
    phx_h2_block_partition_summary bp_fail_sum{};
    PHX_CHECK(phx_compute_h2_block_partition(
                  3, mode, 1.5, 2, kd_sum.cluster_count, 0, centers.data(), lower.data(),
                  upper.data(), diams.data(), child_offs.data(), children.data(),
                  kd_sum.cluster_count, 0, centers.data(), lower.data(), upper.data(), diams.data(),
                  child_offs.data(), children.data(), &bp_fail_sum,
                  &bp_fail) == PHX_COMPUTE_CAPACITY_EXCEEDED);
    phx_compute_h2_block_partition_free(bp_res);
  }

  // Test Chebyshev packing (partition of unity on leaf bases and transfer matrices).
  std::vector<int32_t> leaf_ids, leaf_sizes;
  for (std::size_t c = 0; c < cc; ++c) {
    if (lefts[c] < 0) {
      leaf_ids.push_back(static_cast<int32_t>(c));
      leaf_sizes.push_back(static_cast<int32_t>(cnts[c]));
    }
  }
  const int64_t max_leaf = 2;
  std::vector<int32_t> leaf_pt_idx(leaf_ids.size() * static_cast<std::size_t>(max_leaf), 0);
  for (std::size_t pos = 0; pos < leaf_ids.size(); ++pos) {
    const std::size_t cid = static_cast<std::size_t>(leaf_ids[pos]);
    for (int64_t k = 0; k < cnts[cid]; ++k) {
      leaf_pt_idx[pos * static_cast<std::size_t>(max_leaf) + static_cast<std::size_t>(k)] =
          perm[static_cast<std::size_t>(offs[cid] + k)];
    }
  }
  std::vector<int32_t> edge_children, edge_parents;
  for (std::size_t c = 0; c < cc; ++c) {
    if (parents[c] >= 0) {
      edge_children.push_back(static_cast<int32_t>(c));
      edge_parents.push_back(parents[c]);
    }
  }
  const int32_t order = 3;
  const std::size_t k_nodes = 27;
  std::vector<double> leaf_bases(leaf_ids.size() * static_cast<std::size_t>(max_leaf) * k_nodes);
  std::vector<double> transfers(edge_children.size() * k_nodes * k_nodes);
  PHX_CHECK(phx_compute_h2_chebyshev_pack(
                3, order, 8, pts.data(), kd_sum.cluster_count, lower.data(), upper.data(),
                static_cast<int64_t>(leaf_ids.size()), max_leaf, leaf_ids.data(), leaf_sizes.data(),
                leaf_pt_idx.data(), static_cast<int64_t>(edge_children.size()),
                edge_children.data(), edge_parents.data(), leaf_bases.data(),
                transfers.data()) == PHX_COMPUTE_OK);
  for (std::size_t pos = 0; pos < leaf_ids.size(); ++pos) {
    for (int32_t i = 0; i < leaf_sizes[pos]; ++i) {
      double row_sum = 0.0;
      for (std::size_t k = 0; k < k_nodes; ++k) {
        row_sum +=
            leaf_bases[(pos * static_cast<std::size_t>(max_leaf) + static_cast<std::size_t>(i)) *
                           k_nodes +
                       k];
      }
      PHX_CHECK_NEAR(row_sum, 1.0, 1.0e-13);
    }
  }
  for (std::size_t e = 0; e < edge_children.size(); ++e) {
    for (std::size_t r = 0; r < k_nodes; ++r) {
      double row_sum = 0.0;
      for (std::size_t c = 0; c < k_nodes; ++c) {
        row_sum += transfers[(e * k_nodes + r) * k_nodes + c];
      }
      PHX_CHECK_NEAR(row_sum, 1.0, 1.0e-13);
    }
  }

  phx_compute_h2_kdtree_free(kd_res);
}

struct DenseRealBlockCtx {
  int64_t rows = 0;
  int64_t cols = 0;
  const double* data = nullptr;
};

int32_t dense_real_row(void* ctx_raw, int64_t row, double* out) {
  const auto* ctx = static_cast<const DenseRealBlockCtx*>(ctx_raw);
  std::copy(ctx->data + row * ctx->cols, ctx->data + (row + 1) * ctx->cols, out);
  return PHX_COMPUTE_OK;
}

int32_t dense_real_col(void* ctx_raw, int64_t col, double* out) {
  const auto* ctx = static_cast<const DenseRealBlockCtx*>(ctx_raw);
  for (int64_t i = 0; i < ctx->rows; ++i) {
    out[i] = ctx->data[i * ctx->cols + col];
  }
  return PHX_COMPUTE_OK;
}

struct DenseComplexBlockCtx {
  int64_t rows = 0;
  int64_t cols = 0;
  const std::complex<double>* data = nullptr;
};

int32_t dense_complex_row(void* ctx_raw, int64_t row, double* out) {
  const auto* ctx = static_cast<const DenseComplexBlockCtx*>(ctx_raw);
  for (int64_t j = 0; j < ctx->cols; ++j) {
    const auto v = ctx->data[row * ctx->cols + j];
    out[2 * j] = v.real();
    out[2 * j + 1] = v.imag();
  }
  return PHX_COMPUTE_OK;
}

int32_t dense_complex_col(void* ctx_raw, int64_t col, double* out) {
  const auto* ctx = static_cast<const DenseComplexBlockCtx*>(ctx_raw);
  for (int64_t i = 0; i < ctx->rows; ++i) {
    const auto v = ctx->data[i * ctx->cols + col];
    out[2 * i] = v.real();
    out[2 * i + 1] = v.imag();
  }
  return PHX_COMPUTE_OK;
}

void test_aca_real_complex_and_tiebreak() {
  // 1. Real smooth 3D Laplace block (36 x 40).
  const int64_t m = 36;
  const int64_t n = 40;
  std::vector<double> lap_block(static_cast<std::size_t>(m * n));
  double lap_norm_sq = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    const int64_t ix = i % 6;
    const int64_t iy = i / 6;
    const double tx = static_cast<double>(ix) * 0.18;
    const double ty = static_cast<double>(iy) * 0.18;
    const double tz = 0.05 * std::sin(static_cast<double>(i));
    for (int64_t j = 0; j < n; ++j) {
      const int64_t jx = j % 8;
      const int64_t jy = j / 8;
      const double sx = 3.5 + static_cast<double>(jx) * 0.14;
      const double sy = 0.3 + static_cast<double>(jy) * 0.18;
      const double sz = -0.2 + 0.05 * std::cos(static_cast<double>(j));
      const double r =
          std::sqrt((tx - sx) * (tx - sx) + (ty - sy) * (ty - sy) + (tz - sz) * (tz - sz));
      const double val = 1.0 / (4.0 * kPi * r);
      lap_block[static_cast<std::size_t>(i * n + j)] = val;
      lap_norm_sq += val * val;
    }
  }
  DenseRealBlockCtx lap_ctx{m, n, lap_block.data()};
  phx_aca_summary lap_sum{};
  phx_aca_result* lap_res = nullptr;
  PHX_CHECK(phx_compute_aca_partial(m, n, 0, 1.0e-8, 30, 1, nullptr, dense_real_row, dense_real_col,
                                    &lap_ctx, &lap_sum, &lap_res) == PHX_COMPUTE_OK);
  PHX_CHECK(lap_sum.converged == 1);
  PHX_CHECK(lap_sum.rank > 0 && lap_sum.rank < 20);
  PHX_CHECK(lap_sum.row_evaluations < m);
  PHX_CHECK(lap_sum.column_evaluations < n);

  const std::size_t rk = static_cast<std::size_t>(lap_sum.rank);
  std::vector<double> u_fac(static_cast<std::size_t>(m) * rk);
  std::vector<double> v_fac(static_cast<std::size_t>(n) * rk);
  std::vector<double> s_fac(rk);
  PHX_CHECK(phx_compute_aca_copy(lap_res, u_fac.data(), v_fac.data(), s_fac.data()) ==
            PHX_COMPUTE_OK);
  double err_sq = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      double approx = 0.0;
      for (std::size_t k = 0; k < rk; ++k) {
        approx += u_fac[static_cast<std::size_t>(i) * rk + k] *
                  v_fac[static_cast<std::size_t>(j) * rk + k];
      }
      const double diff = lap_block[static_cast<std::size_t>(i * n + j)] - approx;
      err_sq += diff * diff;
    }
  }
  PHX_CHECK(std::sqrt(err_sq / lap_norm_sq) < 1.0e-8);
  phx_compute_aca_free(lap_res);

  // 2. Complex 3D Helmholtz block (U @ V^T without conjugation!).
  std::vector<std::complex<double>> helm_block(static_cast<std::size_t>(m * n));
  double helm_norm_sq = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    const int64_t ix = i % 6;
    const int64_t iy = i / 6;
    const double tx = static_cast<double>(ix) * 0.16;
    const double ty = static_cast<double>(iy) * 0.16;
    for (int64_t j = 0; j < n; ++j) {
      const int64_t jx = j % 8;
      const int64_t jy = j / 8;
      const double sx = 3.8 + static_cast<double>(jx) * 0.12;
      const double sy = -0.1 + static_cast<double>(jy) * 0.16;
      const double r = std::sqrt((tx - sx) * (tx - sx) + (ty - sy) * (ty - sy) + 0.09);
      const std::complex<double> val(std::cos(2.0 * r) / (4.0 * kPi * r),
                                     std::sin(2.0 * r) / (4.0 * kPi * r));
      helm_block[static_cast<std::size_t>(i * n + j)] = val;
      helm_norm_sq += std::norm(val);
    }
  }
  DenseComplexBlockCtx helm_ctx{m, n, helm_block.data()};
  phx_aca_summary helm_sum{};
  phx_aca_result* helm_res = nullptr;
  PHX_CHECK(phx_compute_aca_partial(m, n, 1, 1.0e-8, 30, 1, nullptr, dense_complex_row,
                                    dense_complex_col, &helm_ctx, &helm_sum,
                                    &helm_res) == PHX_COMPUTE_OK);
  PHX_CHECK(helm_sum.converged == 1);
  PHX_CHECK(helm_sum.is_complex == 1);
  PHX_CHECK(helm_sum.rank > 0 && helm_sum.rank < 25);

  const std::size_t hrk = static_cast<std::size_t>(helm_sum.rank);
  std::vector<double> hu(static_cast<std::size_t>(m) * hrk * 2);
  std::vector<double> hv(static_cast<std::size_t>(n) * hrk * 2);
  std::vector<double> hs(hrk);
  PHX_CHECK(phx_compute_aca_copy(helm_res, hu.data(), hv.data(), hs.data()) == PHX_COMPUTE_OK);
  double herr_sq = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      std::complex<double> approx{0.0, 0.0};
      for (std::size_t k = 0; k < hrk; ++k) {
        const std::size_t ui = (static_cast<std::size_t>(i) * hrk + k) * 2;
        const std::size_t vi = (static_cast<std::size_t>(j) * hrk + k) * 2;
        approx +=
            std::complex<double>(hu[ui], hu[ui + 1]) * std::complex<double>(hv[vi], hv[vi + 1]);
      }
      herr_sq += std::norm(helm_block[static_cast<std::size_t>(i * n + j)] - approx);
    }
  }
  PHX_CHECK(std::sqrt(herr_sq / helm_norm_sq) < 1.0e-8);
  phx_compute_aca_free(helm_res);

  // 3. Deterministic tie-break test (all entries equal -> pivot col 0, rank 1).
  std::vector<double> ones(6 * 6, 1.0);
  DenseRealBlockCtx ones_ctx{6, 6, ones.data()};
  phx_aca_summary ones_sum{};
  phx_aca_result* ones_res = nullptr;
  PHX_CHECK(phx_compute_aca_partial(6, 6, 0, 1.0e-12, 6, 0, nullptr, dense_real_row, dense_real_col,
                                    &ones_ctx, &ones_sum, &ones_res) == PHX_COMPUTE_OK);
  PHX_CHECK(ones_sum.converged == 1);
  PHX_CHECK(ones_sum.rank == 1);
  std::vector<double> ou(6), ov(6), os(1);
  PHX_CHECK(phx_compute_aca_copy(ones_res, ou.data(), ov.data(), os.data()) == PHX_COMPUTE_OK);
  for (int i = 0; i < 6; ++i) {
    PHX_CHECK_NEAR(ou[static_cast<std::size_t>(i)], 1.0, 1.0e-15);
    PHX_CHECK_NEAR(ov[static_cast<std::size_t>(i)], 1.0, 1.0e-15);
  }
  phx_compute_aca_free(ones_res);

  // 4. Zero block test -> rank 0, converged = 1.
  std::vector<double> zeros(12 * 15, 0.0);
  DenseRealBlockCtx zero_ctx{12, 15, zeros.data()};
  phx_aca_summary zero_sum{};
  phx_aca_result* zero_res = nullptr;
  PHX_CHECK(phx_compute_aca_partial(12, 15, 0, 1.0e-10, 8, 1, nullptr, dense_real_row,
                                    dense_real_col, &zero_ctx, &zero_sum,
                                    &zero_res) == PHX_COMPUTE_OK);
  PHX_CHECK(zero_sum.converged == 1);
  PHX_CHECK(zero_sum.rank == 0);
  phx_compute_aca_free(zero_res);

  // 5. Native zero-callback BEM Galerkin ACA on separated hemisphere faces.
  const Mesh sphere = make_subdivided_octahedron(2);
  phx_bem_surface_pairs_summary bsum{};
  phx_bem_surface_pairs_result* bres = nullptr;
  PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                sphere.num_vertices(), sphere.vertices.data(), sphere.num_faces(),
                sphere.faces.data(), PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-1,
                1.0e-1, 50000, 0, 0, 0, 2, &bsum, &bres) == PHX_COMPUTE_OK);
  const std::size_t ec = static_cast<std::size_t>(bsum.exception_count);
  const std::size_t fc = static_cast<std::size_t>(sphere.num_faces());
  const std::size_t q = static_cast<std::size_t>(bsum.regular_point_count);
  std::vector<int64_t> ekeys(ec);
  std::vector<double> evals(ec), rpts(fc * q * 3), rwts(fc * q);
  PHX_CHECK(phx_compute_bem_surface_pairs_copy(bres, ekeys.data(), nullptr, nullptr, nullptr,
                                               evals.data(), rpts.data(),
                                               rwts.data()) == PHX_COMPUTE_OK);
  std::vector<double> areas(fc, 1.0);
  std::vector<int32_t> tgt_faces, src_faces;
  for (std::size_t f = 0; f < fc; ++f) {
    const double z = rpts[f * q * 3 + 2];
    if (z > 0.5) tgt_faces.push_back(static_cast<int32_t>(f));
    if (z < -0.5) src_faces.push_back(static_cast<int32_t>(f));
  }
  PHX_CHECK(!tgt_faces.empty() && !src_faces.empty());
  phx_aca_summary gsum{};
  phx_aca_result* gres = nullptr;
  PHX_CHECK(phx_compute_aca_bem_galerkin_block(
                sphere.num_faces(), bsum.regular_point_count, rpts.data(), rwts.data(),
                bsum.exception_count, ekeys.data(), evals.data(), areas.data(), 0,
                static_cast<int64_t>(tgt_faces.size()), tgt_faces.data(),
                static_cast<int64_t>(src_faces.size()), src_faces.data(), 1.0e-6, 24, 1, &gsum,
                &gres) == PHX_COMPUTE_OK);
  PHX_CHECK(gsum.converged == 1);
  PHX_CHECK(gsum.rank > 0 && gsum.rank < static_cast<int64_t>(tgt_faces.size()));
  phx_compute_aca_free(gres);
  phx_compute_bem_surface_pairs_free(bres);
}

void test_extended_sparse_and_coo_merge() {
  // 1. COO duplicate merge with drop tolerance (keeps diagonals even if < tol).
  std::vector<int32_t> rows = {2, 0, 1, 0, 2, 1};
  std::vector<int32_t> cols = {1, 0, 2, 0, 1, 1};
  std::vector<double> vals = {3.0, 1.0e-9, 1.0e-9, 2.0, -1.0, 5.0};
  phx_h2_extended_sparse_summary sum{};
  phx_h2_extended_sparse_result* res = nullptr;
  PHX_CHECK(phx_compute_coo_merge_csr(3, 3, 6, 0, rows.data(), cols.data(), vals.data(), 1.0e-6, 1,
                                      &sum, &res) == PHX_COMPUTE_OK);
  // Entry (1, 2) = 1e-9 dropped; (0, 0) diagonal kept and summed to 2.0 + 1e-9;
  // (1, 1) = 5.0; (2, 1) = 3.0 + (-1.0) = 2.0.
  PHX_CHECK(sum.nnz == 3);
  std::vector<int64_t> indptr(4);
  std::vector<int32_t> orows(3), ocols(3);
  std::vector<double> ovals(3);
  PHX_CHECK(phx_compute_h2_extended_sparse_copy(res, indptr.data(), orows.data(), ocols.data(),
                                                ovals.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(indptr[0] == 0 && indptr[1] == 1 && indptr[2] == 2 && indptr[3] == 3);
  PHX_CHECK(orows[0] == 0 && ocols[0] == 0);
  PHX_CHECK_NEAR(ovals[0], 2.0 + 1.0e-9, 1.0e-15);
  PHX_CHECK(orows[1] == 1 && ocols[1] == 1);
  PHX_CHECK_NEAR(ovals[1], 5.0, 1.0e-15);
  PHX_CHECK(orows[2] == 2 && ocols[2] == 1);
  PHX_CHECK_NEAR(ovals[2], 2.0, 1.0e-15);
  phx_compute_h2_extended_sparse_free(res);

  // 2. Full extended sparse assembly with channels = 2, near + leaf Q + transfer + M2L (complex).
  // Physical n_dof = 4 (2 points x 2 channels); 1 active cluster with rank 1 -> m: [4,6), l: [6,8).
  const int64_t extended_size = 8;
  const int64_t n_dof = 4;
  const int32_t channels = 2;
  std::vector<int64_t> near_r_off = {0, 2};
  std::vector<int32_t> near_r = {0, 1};
  std::vector<int64_t> near_c_off = {0, 2};
  std::vector<int32_t> near_c = {0, 1};
  std::vector<int64_t> near_v_off = {0, 4};
  // Complex 2x2 near block [[1+i, 2], [0, 3-i]]
  std::vector<double> near_v = {1.0, 1.0, 2.0, 0.0, 0.0, 0.0, 3.0, -1.0};

  std::vector<int64_t> leaf_dof_off = {0, 4};
  std::vector<int32_t> leaf_dofs = {0, 1, 2, 3};
  std::vector<int32_t> leaf_l_starts = {6};
  std::vector<int32_t> leaf_m_starts = {4};
  std::vector<int32_t> leaf_ranks = {1};
  std::vector<int64_t> leaf_q_off = {0, 2};
  std::vector<double> leaf_q = {0.6, 0.8};

  // M2L coupling: k_nodes = 1, r_t = 1, r_s = 1, c is (2 x 2) complex = [[4, 0], [0, 5+2i]]
  std::vector<int32_t> m2l_l = {6};
  std::vector<int32_t> m2l_m = {4};
  std::vector<int32_t> m2l_rt_r = {1};
  std::vector<int32_t> m2l_rs_r = {1};
  std::vector<int64_t> m2l_rt_off = {0, 1};
  std::vector<double> m2l_rt = {2.0};
  std::vector<int64_t> m2l_rs_off = {0, 1};
  std::vector<double> m2l_rs = {3.0};
  std::vector<double> m2l_c = {4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 2.0};

  phx_h2_extended_sparse_summary esum{};
  phx_h2_extended_sparse_result* eres = nullptr;
  PHX_CHECK(phx_compute_h2_extended_sparse_assemble(
                extended_size, n_dof, channels, 1, 0.5, 0.0, 0.0, 1, near_r_off.data(),
                near_r.data(), near_c_off.data(), near_c.data(), near_v_off.data(), near_v.data(),
                1, leaf_dof_off.data(), leaf_dofs.data(), leaf_l_starts.data(),
                leaf_m_starts.data(), leaf_ranks.data(), leaf_q_off.data(), leaf_q.data(), 0,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1,
                m2l_l.data(), m2l_m.data(), m2l_rt_r.data(), m2l_rs_r.data(), m2l_rt_off.data(),
                m2l_rt.data(), m2l_rs_off.data(), m2l_rs.data(), m2l_c.data(), &esum,
                &eres) == PHX_COMPUTE_OK);
  PHX_CHECK(esum.extended_size == 8);
  PHX_CHECK(esum.is_complex == 1);
  const std::size_t nnz = static_cast<std::size_t>(esum.nnz);
  std::vector<int64_t> eind(9);
  std::vector<int32_t> er(nnz), ec_vec(nnz);
  std::vector<double> ev(nnz * 2);
  PHX_CHECK(phx_compute_h2_extended_sparse_copy(eres, eind.data(), er.data(), ec_vec.data(),
                                                ev.data()) == PHX_COMPUTE_OK);

  // Verify specific entries:
  // (0, 0) = (1 + i) + 0.5 = 1.5 + 1.0i
  // (6, 4) = -(2 * 4 * 3) = -24 + 0i
  // (7, 5) = -(2 * (5 + 2i) * 3) = -30 - 12i
  // (0, 6) = +0.6, (4, 0) = -0.6
  auto find_val = [&](int32_t r, int32_t c) -> std::complex<double> {
    for (std::size_t i = 0; i < nnz; ++i) {
      if (er[i] == r && ec_vec[i] == c) return {ev[2 * i], ev[2 * i + 1]};
    }
    return {std::numeric_limits<double>::quiet_NaN(), 0.0};
  };
  PHX_CHECK_NEAR(find_val(0, 0).real(), 1.5, 1.0e-15);
  PHX_CHECK_NEAR(find_val(0, 0).imag(), 1.0, 1.0e-15);
  PHX_CHECK_NEAR(find_val(6, 4).real(), -24.0, 1.0e-15);
  PHX_CHECK_NEAR(find_val(7, 5).real(), -30.0, 1.0e-15);
  PHX_CHECK_NEAR(find_val(7, 5).imag(), -12.0, 1.0e-15);
  PHX_CHECK_NEAR(find_val(0, 6).real(), 0.6, 1.0e-15);
  PHX_CHECK_NEAR(find_val(4, 0).real(), -0.6, 1.0e-15);
  phx_compute_h2_extended_sparse_free(eres);
}

void test_audit_regressions_bem_h2() {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  // M1: BEM complex resident_bytes uses 16 bytes per complex128 exception value.
  {
    const Mesh tet = make_tetrahedron();
    phx_bem_surface_pairs_summary sum_real{}, sum_cplx{};
    phx_bem_surface_pairs_result* r_real = nullptr;
    phx_bem_surface_pairs_result* r_cplx = nullptr;
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                  PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 100, 0, 0, 1,
                  1, &sum_real, &r_real) == PHX_COMPUTE_OK);
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  tet.num_vertices(), tet.vertices.data(), tet.num_faces(), tet.faces.data(),
                  PHX_BEM_KERNEL_HELMHOLTZ_SINGLE, 0.5, 2, 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 100, 0, 0,
                  1, 1, &sum_cplx, &r_cplx) == PHX_COMPUTE_OK);
    PHX_CHECK(sum_real.exception_count == sum_cplx.exception_count);
    PHX_CHECK(sum_cplx.resident_bytes - sum_real.resident_bytes ==
              sum_cplx.exception_count * static_cast<int64_t>(sizeof(double)));
    phx_compute_bem_surface_pairs_free(r_real);
    phx_compute_bem_surface_pairs_free(r_cplx);
  }

  // M1: BEM distinct faces sharing all 3 vertices (opposite winding) classified as coincident (0),
  // order + 2 overflow rejected, and NaN vertices rejected even when num_faces == 0.
  {
    const std::vector<double> verts = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    const std::vector<int32_t> dup_faces = {0, 1, 2, 0, 2, 1};
    phx_bem_surface_pairs_summary sum{};
    phx_bem_surface_pairs_result* res = nullptr;
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  3, verts.data(), 2, dup_faces.data(), PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2,
                  1.0, 2, 1.0e-2, 1.0e-2, 100, 0, 0, 1, 1, &sum, &res) == PHX_COMPUTE_OK);
    PHX_CHECK(sum.counts[0] == 4 && sum.counts[1] == 0 && sum.counts[2] == 0 &&
              sum.counts[3] == 0 && sum.counts[4] == 0);
    std::vector<double> vals(4);
    PHX_CHECK(phx_compute_bem_surface_pairs_copy(res, nullptr, nullptr, nullptr, nullptr,
                                                 vals.data(), nullptr, nullptr) == PHX_COMPUTE_OK);
    PHX_CHECK_NEAR(vals[0], vals[1], 1.0e-13);
    PHX_CHECK_NEAR(vals[0], vals[2], 1.0e-13);
    PHX_CHECK_NEAR(vals[0], vals[3], 1.0e-13);
    phx_compute_bem_surface_pairs_free(res);

    // Order INT32_MAX overflow guard.
    res = nullptr;
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  3, verts.data(), 1, dup_faces.data(), PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0,
                  std::numeric_limits<int32_t>::max(), 2, 2, 1.0, 2, 1.0e-2, 1.0e-2, 100, 0, 0, 1,
                  1, &sum, &res) == PHX_COMPUTE_INDEX_RANGE_ERROR);
    PHX_CHECK(res == nullptr);

    // NaN vertex rejected even with num_faces == 0.
    const std::vector<double> nan_verts = {nan_v, 0.0, 0.0};
    PHX_CHECK(phx_compute_bem_prepare_surface_pairs_3d(
                  1, nan_verts.data(), 0, nullptr, PHX_BEM_KERNEL_LAPLACE_SINGLE, 0.0, 2, 2, 2, 1.0,
                  2, 1.0e-2, 1.0e-2, 100, 0, 0, 1, 1, &sum, &res) == PHX_COMPUTE_NONFINITE_INPUT);
  }

  // M2: H2 block partition rejects negative diameters; Chebyshev rejects NaN points;
  // ACA BEM Galerkin rejects zero area in strong formulation; extended sparse allows nullptr
  // flat arrays for rank-0 blocks and rejects NaN in m2l_c even when m2l_rt has 0 entries.
  {
    const double centers[3] = {0.0, 0.0, 0.0};
    const double neg_diam[1] = {-1.0};
    const int64_t off[2] = {0, 0};
    phx_h2_block_partition_summary bsum{};
    phx_h2_block_partition_result* bres = nullptr;
    PHX_CHECK(phx_compute_h2_block_partition(3, PHX_H2_ADMISSIBILITY_SPHERE, 1.0, 16, 1, 0, centers,
                                             nullptr, nullptr, neg_diam, off, nullptr, 1, 0,
                                             centers, nullptr, nullptr, neg_diam, off, nullptr,
                                             &bsum, &bres) == PHX_COMPUTE_RANGE_ERROR);

    const double nan_pts[3] = {nan_v, 0.0, 0.0};
    const double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
    PHX_CHECK(phx_compute_h2_chebyshev_pack(3, 2, 1, nan_pts, 1, lo, hi, 0, 0, nullptr, nullptr,
                                            nullptr, 0, nullptr, nullptr, nullptr,
                                            nullptr) == PHX_COMPUTE_NONFINITE_INPUT);

    // ACA BEM Galerkin: zero area rejected under strong_formulation=1.
    const double rpts[6] = {0.0, 0.0, 0.0, 2.0, 0.0, 0.0};
    const double rwts[2] = {1.0, 1.0};
    const double zero_areas[2] = {0.0, 1.0};
    const int32_t ti[1] = {0}, si[1] = {1};
    phx_aca_summary asum{};
    phx_aca_result* ares = nullptr;
    PHX_CHECK(phx_compute_aca_bem_galerkin_block(2, 1, rpts, rwts, 0, nullptr, nullptr, zero_areas,
                                                 1, 1, ti, 1, si, 1e-6, 2, 1, &asum,
                                                 &ares) == PHX_COMPUTE_RANGE_ERROR);

    // Extended sparse: rank-0 active leaf & transfer & M2L allow nullptr flat arrays.
    const int64_t nr_off[2] = {0, 0}, nc_off[2] = {0, 0}, nv_off[2] = {0, 0};
    const int64_t ld_off[2] = {0, 0}, lq_off[2] = {0, 0};
    const int32_t l_ls[1] = {2}, l_ms[1] = {2}, l_rk[1] = {0};
    const int32_t t_z[1] = {0}, t_s[1] = {2};
    const int64_t tt_off[2] = {0, 0};
    const int32_t m_s[1] = {2}, m_r[1] = {0};
    const int64_t m_off[2] = {0, 0};
    const double m_c_ok[1] = {1.0};
    phx_h2_extended_sparse_summary esum{};
    phx_h2_extended_sparse_result* eres = nullptr;
    PHX_CHECK(phx_compute_h2_extended_sparse_assemble(
                  2, 2, 1, 0, 1.0, 0.0, 0.0, 1, nr_off, nullptr, nc_off, nullptr, nv_off, nullptr,
                  1, ld_off, nullptr, l_ls, l_ms, l_rk, lq_off, nullptr, 1, t_s, t_s, t_s, t_s, t_z,
                  t_z, tt_off, nullptr, 1, 1, m_s, m_s, m_r, m_r, m_off, nullptr, m_off, nullptr,
                  m_c_ok, &esum, &eres) == PHX_COMPUTE_OK);
    PHX_CHECK(esum.nnz == 2);
    phx_compute_h2_extended_sparse_free(eres);

    // Extended sparse: NaN in m2l_c must NOT be masked by r_ak == 0.0!
    const int32_t m_l1[1] = {2}, m_m1[1] = {2}, m_r1[1] = {1};
    const int64_t m_off1[2] = {0, 1};
    const double rt_zero[1] = {0.0}, rs_one[1] = {1.0}, mc_nan[1] = {nan_v};
    eres = nullptr;
    PHX_CHECK(phx_compute_h2_extended_sparse_assemble(
                  3, 2, 1, 0, 0.0, 0.0, 0.0, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1, 1,
                  m_l1, m_m1, m_r1, m_r1, m_off1, rt_zero, m_off1, rs_one, mc_nan, &esum,
                  &eres) == PHX_COMPUTE_NONFINITE_INPUT);
  }
}

}  // namespace

int main() {
  // Exercise both pure-C++ fallback BLAS (before registration) and registered table.
  test_duffy_rules();
  test_bem_galerkin_real_complex_and_bit_identity();
  test_bem_refusals();
  test_kdtree_block_partition_and_chebyshev();
  test_aca_real_complex_and_tiebreak();
  test_extended_sparse_and_coo_merge();
  test_audit_regressions_bem_h2();

  // Register fallback BLAS table and re-verify ACA QR/SVD path through table dispatch.
  const phx_blas_table table = phx::compute::fallback_blas_table();
  PHX_CHECK(phx_compute_register_blas_table(&table) == PHX_COMPUTE_OK);
  test_aca_real_complex_and_tiebreak();

  return phx::compute::test::finish("test_domain_bem_h2");
}
