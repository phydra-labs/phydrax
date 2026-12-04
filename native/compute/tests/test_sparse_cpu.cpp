//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 2 (phx_sparse_cpu) unit tests: orderings (AMD/COLAMD/RCM/ND), 0x0 empty
// handling, symbolic analysis & resource caps, supernodal Cholesky (factor,
// admit, solve, tangent, product, mixed dtypes, Hermitian roundoff, indefinite/
// NaN/Inf status precedence, pivot replacement), unpadded CSR SpTRSV/ILU/IC
// (implicit unit diagonal, zero upper width), KKT pattern builders, and CPU AMG
// setup (Vanek, Notay, QR tentative prolongator, Arnoldi radius, Galerkin RAP).
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "check.hpp"
#include "phx_compute_base.h"
#include "phx_sparse_cpu.h"
#include "sparse/sparse_internal.hpp"

namespace {

using C64 = std::complex<float>;
using C128 = std::complex<double>;

struct CsrMatrix {
  int64_t n = 0;
  std::vector<int64_t> indptr;
  std::vector<int64_t> indices;
  std::vector<double> values;
};

// Build a 2D 5-point shifted SPD Laplacian on an nx x ny grid.
CsrMatrix grid_laplacian_2d(int64_t nx, int64_t ny, double shift = 0.5) {
  CsrMatrix mat;
  mat.n = nx * ny;
  mat.indptr.assign(static_cast<std::size_t>(mat.n + 1), 0);
  for (int64_t y = 0; y < ny; ++y) {
    for (int64_t x = 0; x < nx; ++x) {
      const int64_t u = y * nx + x;
      std::vector<std::pair<int64_t, double>> row;
      double diag = shift;
      if (y > 0) {
        row.emplace_back((y - 1) * nx + x, -1.0);
        diag += 1.0;
      }
      if (x > 0) {
        row.emplace_back(y * nx + (x - 1), -1.0);
        diag += 1.0;
      }
      if (x + 1 < nx) {
        row.emplace_back(y * nx + (x + 1), -1.0);
        diag += 1.0;
      }
      if (y + 1 < ny) {
        row.emplace_back((y + 1) * nx + x, -1.0);
        diag += 1.0;
      }
      row.emplace_back(u, diag);
      std::sort(row.begin(), row.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      for (const auto& [c, v] : row) {
        mat.indices.push_back(c);
        mat.values.push_back(v);
      }
      mat.indptr[static_cast<std::size_t>(u + 1)] = static_cast<int64_t>(mat.indices.size());
    }
  }
  return mat;
}

bool is_permutation(const std::vector<int64_t>& perm, int64_t n) {
  if (static_cast<int64_t>(perm.size()) != n) return false;
  std::vector<uint8_t> seen(static_cast<std::size_t>(n), 0);
  for (int64_t v : perm) {
    if (v < 0 || v >= n || seen[static_cast<std::size_t>(v)] != 0) return false;
    seen[static_cast<std::size_t>(v)] = 1;
  }
  return true;
}

void test_empty_0x0_contracts() {
  int64_t indptr0[1] = {0};
  int64_t work = -1;
  int32_t refusal = -1;
  int64_t refusal_val = -1;
  int64_t nsep = -1;
  int64_t nleaf = -1;

  PHX_CHECK(phx_compute_sparse_amd(0, indptr0, nullptr, 0, -1, nullptr, &work, &refusal) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(work == 0 && refusal == PHX_SPARSE_ORDERING_REFUSAL_NONE);

  PHX_CHECK(phx_compute_sparse_colamd(0, 0, indptr0, nullptr, 0, -1, nullptr, &work, &refusal) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(work == 0);

  PHX_CHECK(phx_compute_sparse_rcm(0, indptr0, nullptr, 0, -1, nullptr, &work, &refusal) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(work == 0);

  PHX_CHECK(phx_compute_sparse_nested_dissection(0, indptr0, nullptr, 0, nullptr, 0, 64, 2048, -1,
                                                 nullptr, nullptr, &nsep, nullptr, &nleaf, &work,
                                                 &refusal, &refusal_val) == PHX_COMPUTE_OK);
  PHX_CHECK(nsep == 0 && nleaf == 0 && work == 0);

  int32_t nonsingular = 0;
  PHX_CHECK(phx_compute_sparse_column_etree_counts(0, 0, indptr0, nullptr, 0, nullptr, nullptr,
                                                   nullptr, nullptr,
                                                   &nonsingular) == PHX_COMPUTE_OK);
  PHX_CHECK(nonsingular == 1);

  int64_t t_indptr0[1] = {-1};
  phx_sparse_triangular_levels_out tri_out{};
  tri_out.transpose_indptr = t_indptr0;
  PHX_CHECK(phx_compute_sparse_triangular_levels(0, indptr0, nullptr, 0, 0, 0, &tri_out) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(tri_out.number_levels == 0 && tri_out.schedule_steps == 0 &&
            tri_out.schedule_block == 1);

  // Empty CSR SpTRSV.
  int32_t trsv_st = -1;
  double min_p = 0.0;
  uint8_t fin = 0;
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 0, 0, 2, indptr0, nullptr, nullptr,
                                        nullptr, nullptr, 0, 0, 0, 0.0, nullptr, &trsv_st, &min_p,
                                        &fin) == PHX_COMPUTE_OK);
  PHX_CHECK(trsv_st == PHX_SPARSE_TRIANGULAR_SUCCESS && std::isinf(min_p) && fin == 1);

  // Empty supernodal factor & solve.
  phx_sparse_supernodal_view view{};
  int32_t sn_st = -1, rep = -1, rej = -1, nnz_out = -1, min_pos = 0;
  double sn_minp = 0.0;
  uint8_t sn_fin = 0;
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_F64, 1, &view, nullptr, 0.0, 0.0, 0, 1e-12,
                                          nullptr, &sn_st, &sn_minp, &rep, &rej, &nnz_out, &sn_fin,
                                          &min_pos, nullptr) == PHX_COMPUTE_OK);
  PHX_CHECK(sn_st == PHX_SPARSE_FACTOR_SUCCESS && std::isinf(sn_minp) && sn_fin == 1);

  int32_t fwd = -1, bwd = -1;
  PHX_CHECK(phx_compute_supernodal_solve(PHX_SPARSE_F64, PHX_SPARSE_F64, PHX_SPARSE_F64, 1, 1,
                                         &view, nullptr, nullptr, nullptr, &fwd,
                                         &bwd) == PHX_COMPUTE_OK);
  PHX_CHECK(fwd == PHX_SPARSE_TRIANGULAR_SUCCESS && bwd == PHX_SPARSE_TRIANGULAR_SUCCESS);
}

void test_orderings_and_caps() {
  const CsrMatrix mat = grid_laplacian_2d(10, 10);
  const int64_t n = mat.n;
  const auto nnz = static_cast<int64_t>(mat.indices.size());
  std::vector<int64_t> perm(static_cast<std::size_t>(n));
  int64_t work = 0;
  int32_t refusal = 0;

  // AMD
  PHX_CHECK(phx_compute_sparse_amd(n, mat.indptr.data(), mat.indices.data(), nnz, -1, perm.data(),
                                   &work, &refusal) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm, n) && work > 0 && refusal == PHX_SPARSE_ORDERING_REFUSAL_NONE);

  // AMD work cap refusal at work - 1 reports exact exceeding work.
  int64_t refused_work = 0;
  PHX_CHECK(phx_compute_sparse_amd(n, mat.indptr.data(), mat.indices.data(), nnz, work - 1,
                                   perm.data(), &refused_work,
                                   &refusal) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(refusal == PHX_SPARSE_ORDERING_REFUSAL_WORK && refused_work == work);

  // COLAMD
  int64_t colamd_work = 0;
  PHX_CHECK(phx_compute_sparse_colamd(n, n, mat.indptr.data(), mat.indices.data(), nnz, -1,
                                      perm.data(), &colamd_work, &refusal) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm, n) && colamd_work > 0);

  // RCM
  int64_t rcm_work = 0;
  PHX_CHECK(phx_compute_sparse_rcm(n, mat.indptr.data(), mat.indices.data(), nnz, -1, perm.data(),
                                   &rcm_work, &refusal) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm, n) && rcm_work == 2 * nnz + n);

  // Nested Dissection (graph route) + separator cap refusal.
  std::vector<int64_t> sep_sizes(static_cast<std::size_t>(n));
  std::vector<int64_t> leaf_sizes(static_cast<std::size_t>(n));
  int64_t nsep = 0, nleaf = 0, nd_work = 0, ref_val = 0;
  PHX_CHECK(phx_compute_sparse_nested_dissection(n, mat.indptr.data(), mat.indices.data(), nnz,
                                                 nullptr, 0, 16, 2048, -1, perm.data(),
                                                 sep_sizes.data(), &nsep, leaf_sizes.data(), &nleaf,
                                                 &nd_work, &refusal, &ref_val) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm, n) && nsep > 0 && nleaf > 0);
  int64_t total_partitioned = 0;
  int64_t max_sep = 0;
  for (int64_t i = 0; i < nsep; ++i) {
    total_partitioned += sep_sizes[static_cast<std::size_t>(i)];
    if (sep_sizes[static_cast<std::size_t>(i)] > max_sep) {
      max_sep = sep_sizes[static_cast<std::size_t>(i)];
    }
  }
  for (int64_t i = 0; i < nleaf; ++i) {
    total_partitioned += leaf_sizes[static_cast<std::size_t>(i)];
  }
  PHX_CHECK(total_partitioned == n);

  // Refusal at max_sep - 1.
  PHX_CHECK(phx_compute_sparse_nested_dissection(
                n, mat.indptr.data(), mat.indices.data(), nnz, nullptr, 0, 16, max_sep - 1, -1,
                perm.data(), sep_sizes.data(), &nsep, leaf_sizes.data(), &nleaf, &nd_work, &refusal,
                &ref_val) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(refusal == PHX_SPARSE_ORDERING_REFUSAL_SEPARATOR && ref_val == max_sep);

  // Nested Dissection (geometric route).
  std::vector<double> coords(static_cast<std::size_t>(2 * n));
  for (int64_t y = 0; y < 10; ++y) {
    for (int64_t x = 0; x < 10; ++x) {
      const auto u = static_cast<std::size_t>(y * 10 + x);
      coords[2 * u] = static_cast<double>(x);
      coords[2 * u + 1] = static_cast<double>(y);
    }
  }
  PHX_CHECK(phx_compute_sparse_nested_dissection(n, mat.indptr.data(), mat.indices.data(), nnz,
                                                 coords.data(), 2, 16, 2048, -1, perm.data(),
                                                 sep_sizes.data(), &nsep, leaf_sizes.data(), &nleaf,
                                                 &nd_work, &refusal, &ref_val) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm, n) && nsep > 0);
}

void test_supernodal_factor_solve_tangent_product_and_precedence() {
  const CsrMatrix mat = grid_laplacian_2d(8, 8, 1.5);
  const int64_t n = mat.n;
  const auto nnz = static_cast<int64_t>(mat.indices.size());
  const auto sn = static_cast<std::size_t>(n);

  std::vector<int64_t> perm(sn);
  int64_t work = 0;
  int32_t refusal = 0;
  PHX_CHECK(phx_compute_sparse_amd(n, mat.indptr.data(), mat.indices.data(), nnz, -1, perm.data(),
                                   &work, &refusal) == PHX_COMPUTE_OK);
  std::vector<int64_t> inv_perm(sn);
  for (int64_t i = 0; i < n; ++i)
    inv_perm[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])] = i;

  std::vector<int64_t> post_parent(sn), postorder(sn), col_counts(sn);
  std::vector<int64_t> lower_indptr(sn + 1), lower_indices(static_cast<std::size_t>(nnz));
  std::vector<int64_t> src_rows(static_cast<std::size_t>(nnz)),
      src_cols(static_cast<std::size_t>(nnz)), src_pos(static_cast<std::size_t>(nnz));
  std::vector<uint8_t> src_conj(static_cast<std::size_t>(nnz));
  std::vector<int64_t> sn_cols(sn + 1), row_counts(sn);
  int64_t lower_nnz = 0, num_pairs = 0, num_sn = 0;

  PHX_CHECK(phx_compute_sparse_supernodal_counts(
                n, mat.indptr.data(), mat.indices.data(), nnz, inv_perm.data(), post_parent.data(),
                postorder.data(), col_counts.data(), lower_indptr.data(), lower_indices.data(),
                &lower_nnz, src_rows.data(), src_cols.data(), src_pos.data(), src_conj.data(),
                &num_pairs, sn_cols.data(), row_counts.data(), &num_sn) == PHX_COMPUTE_OK);
  PHX_CHECK(num_sn > 0 && num_pairs > 0);

  int64_t rows_total = 0;
  for (int64_t s = 0; s < num_sn; ++s)
    rows_total += row_counts[static_cast<std::size_t>(s)];
  std::vector<int64_t> elimination(sn), row_offsets(static_cast<std::size_t>(num_sn + 1));
  std::vector<int64_t> rows(static_cast<std::size_t>(rows_total));
  std::vector<int64_t> value_offsets(static_cast<std::size_t>(num_sn + 1));
  std::vector<int64_t> update_offsets(static_cast<std::size_t>(num_sn + 1));
  std::vector<int64_t> relative(static_cast<std::size_t>(rows_total - n));
  std::vector<uint8_t> contiguous(static_cast<std::size_t>(num_sn));
  std::vector<int64_t> child_counts(static_cast<std::size_t>(num_sn));
  std::vector<int64_t> input_targets(static_cast<std::size_t>(num_pairs));
  std::vector<int64_t> diag_targets(sn);
  int64_t factor_size = 0, factor_flops = 0, solve_flops = 0, front_entries = 0, stack_entries = 0;

  PHX_CHECK(phx_compute_sparse_supernodal_analyze(
                n, num_sn, num_pairs, rows_total, perm.data(), post_parent.data(), postorder.data(),
                lower_indptr.data(), lower_indices.data(), src_rows.data(), src_cols.data(),
                sn_cols.data(), row_counts.data(), elimination.data(), row_offsets.data(),
                rows.data(), value_offsets.data(), update_offsets.data(), relative.data(),
                contiguous.data(), child_counts.data(), input_targets.data(), diag_targets.data(),
                &factor_size, &factor_flops, &solve_flops, &front_entries,
                &stack_entries) == PHX_COMPUTE_OK);

  phx_sparse_supernodal_view view{};
  view.size = n;
  view.num_supernodes = num_sn;
  view.factor_size = factor_size;
  view.input_nnz = nnz;
  view.num_entries = num_pairs;
  view.rows_len = rows_total;
  view.relative_len = rows_total - n;
  view.front_entries = front_entries;
  view.stack_entries = stack_entries;
  view.elimination = elimination.data();
  view.supernode_columns = sn_cols.data();
  view.row_offsets = row_offsets.data();
  view.rows = rows.data();
  view.value_offsets = value_offsets.data();
  view.update_offsets = update_offsets.data();
  view.relative = relative.data();
  view.contiguous_update = contiguous.data();
  view.child_counts = child_counts.data();
  view.input_sources = src_pos.data();
  view.input_targets = input_targets.data();
  view.input_conjugate = src_conj.data();
  view.diagonal_targets = diag_targets.data();

  // Factor + multi-RHS solve in f64.
  std::vector<double> panels(static_cast<std::size_t>(factor_size));
  int32_t status = -1, rep = -1, rej = -1, nz = -1, min_pos = -1;
  double min_piv = 0.0;
  uint8_t fin = 0;
  std::vector<int8_t> kinds(sn);
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_F64, 1, &view, mat.values.data(), 0.0, 0.0, 0,
                                          1e-12, panels.data(), &status, &min_piv, &rep, &rej, &nz,
                                          &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_SUCCESS && rep == 0 && rej == 0 && fin == 1 &&
            min_piv > 0.0);

  // Admit matches factor evidence exactly.
  int32_t adm_st = -1, adm_rep = -1, adm_rej = -1;
  double adm_min = 0.0;
  uint8_t adm_fin = 0;
  PHX_CHECK(phx_compute_supernodal_admit(PHX_SPARSE_F64, 1, &view, mat.values.data(), 0.0, 0.0, 0,
                                         1e-12, &adm_st, &adm_min, &adm_rep, &adm_rej,
                                         &adm_fin) == PHX_COMPUTE_OK);
  PHX_CHECK(adm_st == status && adm_min == min_piv && adm_rep == rep && adm_rej == rej &&
            adm_fin == fin);

  // Multi-RHS solve (nrhs = 3) + residual verification.
  constexpr int64_t nrhs = 3;
  std::vector<double> rhs(static_cast<std::size_t>(n * nrhs));
  for (int64_t i = 0; i < n * nrhs; ++i)
    rhs[static_cast<std::size_t>(i)] = std::sin(0.3 * i + 1.0);
  std::vector<double> sol(static_cast<std::size_t>(n * nrhs), 0.0);
  int32_t fwd = -1, bwd = -1;
  PHX_CHECK(phx_compute_supernodal_solve(PHX_SPARSE_F64, PHX_SPARSE_F64, PHX_SPARSE_F64, 1, nrhs,
                                         &view, panels.data(), rhs.data(), sol.data(), &fwd,
                                         &bwd) == PHX_COMPUTE_OK);
  PHX_CHECK(fwd == PHX_SPARSE_TRIANGULAR_SUCCESS && bwd == PHX_SPARSE_TRIANGULAR_SUCCESS);
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t k = 0; k < nrhs; ++k) {
      double ax = 0.0;
      for (int64_t p = mat.indptr[static_cast<std::size_t>(r)];
           p < mat.indptr[static_cast<std::size_t>(r + 1)]; ++p) {
        ax += mat.values[static_cast<std::size_t>(p)] *
              sol[static_cast<std::size_t>(mat.indices[static_cast<std::size_t>(p)] * nrhs + k)];
      }
      PHX_CHECK_NEAR(ax, rhs[static_cast<std::size_t>(r * nrhs + k)], 1e-11);
    }
  }

  // Mixed-dtype solve: f32 panels + f64 rhs -> f64 solution.
  std::vector<float> panels_f32(panels.size());
  for (std::size_t i = 0; i < panels.size(); ++i)
    panels_f32[i] = static_cast<float>(panels[i]);
  std::vector<double> sol_mixed(static_cast<std::size_t>(n * nrhs), 0.0);
  PHX_CHECK(phx_compute_supernodal_solve(PHX_SPARSE_F32, PHX_SPARSE_F64, PHX_SPARSE_F64, 1, nrhs,
                                         &view, panels_f32.data(), rhs.data(), sol_mixed.data(),
                                         &fwd, &bwd) == PHX_COMPUTE_OK);
  PHX_CHECK(fwd == PHX_SPARSE_TRIANGULAR_SUCCESS && bwd == PHX_SPARSE_TRIANGULAR_SUCCESS);
  for (std::size_t i = 0; i < sol.size(); ++i)
    PHX_CHECK_NEAR(sol_mixed[i], sol[i], 1e-5);

  // Tangent + symmetric_product identity: tril(dL L^T + L dL^T) == seed!
  std::vector<double> seed(static_cast<std::size_t>(factor_size), 0.0);
  for (int64_t i = 0; i < n; ++i) {
    seed[static_cast<std::size_t>(diag_targets[static_cast<std::size_t>(i)])] = 0.25 + 0.01 * i;
  }
  std::vector<double> dL(static_cast<std::size_t>(factor_size), 0.0);
  PHX_CHECK(phx_compute_supernodal_tangent(PHX_SPARSE_F64, PHX_SPARSE_F64, PHX_SPARSE_F64, 1, &view,
                                           panels.data(), kinds.data(), seed.data(),
                                           dL.data()) == PHX_COMPUTE_OK);
  std::vector<double> recon(static_cast<std::size_t>(factor_size), 0.0);
  PHX_CHECK(phx_compute_supernodal_product(PHX_SPARSE_F64, PHX_SPARSE_F64, PHX_SPARSE_F64, 1, &view,
                                           dL.data(), panels.data(),
                                           recon.data()) == PHX_COMPUTE_OK);
  for (std::size_t i = 0; i < seed.size(); ++i) {
    PHX_CHECK_NEAR(recon[i], seed[i], 1e-11);
  }

  // Indefinite + pivot replacement + NaN precedence (NONFINITE > NONPOSITIVE_PIVOT > SUCCESS).
  std::vector<double> indef_vals = mat.values;
  // Negate diagonal of last eliminated node.
  const int64_t last_node = elimination.back();
  for (int64_t p = mat.indptr[static_cast<std::size_t>(last_node)];
       p < mat.indptr[static_cast<std::size_t>(last_node + 1)]; ++p) {
    if (mat.indices[static_cast<std::size_t>(p)] == last_node) {
      indef_vals[static_cast<std::size_t>(p)] = -10.0;
    }
  }
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_F64, 1, &view, indef_vals.data(), 0.0, 0.0, 0,
                                          1e-12, panels.data(), &status, &min_piv, &rep, &rej, &nz,
                                          &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT && rej == 1 && rep == 0 && fin == 1);

  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_F64, 1, &view, indef_vals.data(), 0.0, 0.0, 1,
                                          2.0, panels.data(), &status, &min_piv, &rep, &rej, &nz,
                                          &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_SUCCESS && rej == 1 && rep == 1 && fin == 1);

  // NaN dominates even when allow_replacement == 1 and an indefinite pivot also occurs.
  std::vector<double> nan_vals = indef_vals;
  nan_vals[0] = std::numeric_limits<double>::quiet_NaN();
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_F64, 1, &view, nan_vals.data(), 0.0, 0.0, 1,
                                          2.0, panels.data(), &status, &min_piv, &rep, &rej, &nz,
                                          &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_NONFINITE && fin == 0);

  // Complex Hermitian diagonal roundoff tolerance test (c128): tiny imaginary part <= 64*eps*|Re|
  // accepted; large imaginary part rejected.
  std::vector<C128> h_vals(mat.values.size());
  for (std::size_t i = 0; i < mat.values.size(); ++i)
    h_vals[i] = C128{mat.values[i], 0.0};
  // Add small roundoff imag on diagonal 0 (within 64*eps*diag): accepted.
  h_vals[static_cast<std::size_t>(mat.indptr[0])] +=
      C128{0.0, 10.0 * std::numeric_limits<double>::epsilon()};
  std::vector<C128> c_panels(static_cast<std::size_t>(factor_size));
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_C128, 1, &view, h_vals.data(), 0.0, 0.0, 0,
                                          1e-12, c_panels.data(), &status, &min_piv, &rep, &rej,
                                          &nz, &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_SUCCESS && rej == 0);

  // Large imaginary diagonal part exceeds 64*eps*|Re| -> rejected (NONPOSITIVE_PIVOT).
  h_vals[static_cast<std::size_t>(mat.indptr[0])] += C128{0.0, 1e-3};
  PHX_CHECK(phx_compute_supernodal_factor(PHX_SPARSE_C128, 1, &view, h_vals.data(), 0.0, 0.0, 0,
                                          1e-12, c_panels.data(), &status, &min_piv, &rep, &rej,
                                          &nz, &fin, &min_pos, kinds.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(status == PHX_SPARSE_FACTOR_NONPOSITIVE_PIVOT && rej >= 1);
}

void test_csr_trsv_and_ilu_ic() {
  // Lower triangular with IMPLICIT unit diagonal (diagonal_positions == -1!).
  // L = [[1, 0, 0], [2, 1, 0], [-1, 3, 1]], stored strictly lower only.
  const int64_t indptr[4] = {0, 0, 1, 3};
  const int64_t indices[3] = {0, 0, 1};
  const int64_t diag_pos[3] = {-1, -1, -1};
  const double vals[3] = {2.0, -1.0, 3.0};
  const double rhs[3] = {1.0, 4.0, 8.0};
  double sol[3] = {0.0, 0.0, 0.0};
  int32_t st = -1;
  double minp = 0.0;
  uint8_t fin = 0;

  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 3, 3, 1, indptr, indices, diag_pos, vals,
                                        rhs, 0, 1, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_OK);
  // x0 = 1, x1 = 4 - 2*1 = 2, x2 = 8 - (-1)*1 - 3*2 = 3.
  PHX_CHECK(st == PHX_SPARSE_TRIANGULAR_SUCCESS && fin == 1);
  PHX_CHECK_NEAR(minp, 1.0, 1e-15);
  PHX_CHECK_NEAR(sol[0], 1.0, 1e-14);
  PHX_CHECK_NEAR(sol[1], 2.0, 1e-14);
  PHX_CHECK_NEAR(sol[2], 3.0, 1e-14);

  // Zero pivot finite continuation 1.0 & status precedence (ZERO_PIVOT, then NONFINITE).
  const int64_t d_indptr[3] = {0, 1, 3};
  const int64_t d_indices[3] = {0, 0, 1};
  const int64_t d_diag[2] = {0, 2};
  const double zero_vals[3] = {0.0, 2.0, 4.0};
  const double d_rhs[2] = {3.0, 10.0};
  double d_sol[2] = {0.0, 0.0};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, d_indptr, d_indices, d_diag,
                                        zero_vals, d_rhs, 0, 0, 0, 0.0, d_sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_OK);
  // Row 0 continues with 1.0 -> x0 = 3.0; row 1 -> (10 - 2*3) / 4 = 1.0.
  PHX_CHECK(st == PHX_SPARSE_TRIANGULAR_ZERO_PIVOT && fin == 1);
  PHX_CHECK_NEAR(d_sol[0], 3.0, 1e-14);
  PHX_CHECK_NEAR(d_sol[1], 1.0, 1e-14);

  const double nan_rhs[2] = {std::numeric_limits<double>::quiet_NaN(), 10.0};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, d_indptr, d_indices, d_diag,
                                        zero_vals, nan_rhs, 0, 0, 0, 0.0, d_sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_OK);
  PHX_CHECK(st == PHX_SPARSE_TRIANGULAR_NONFINITE && fin == 0);

  // Symbolic LU with zero upper width (lower triangular 2x2: [[4, 0], [-0.2, 3]]).
  const int64_t perm2[2] = {0, 1};
  phx_sparse_ilu_symbolic_caps caps{};
  caps.batch_count = 1;
  caps.value_itemsize = 8;
  caps.index_itemsize = 4;
  caps.base_bytes = 0;
  caps.max_factor_nnz = 100;
  caps.max_factor_bytes = 100000;
  caps.max_symbolic_work = 100000;
  caps.initial_symbolic_work = 0;

  std::vector<int64_t> f_indptr(3), f_indices(10), f_rows(10), in_pos(10), f_diag(2);
  std::vector<uint8_t> in_conj(10);
  std::vector<int64_t> c_off(3), c_pos(10), l_indptr(3), l_idx(10), l_pos(10), u_indptr(3),
      u_idx(10), u_pos(10);
  phx_sparse_ilu_symbolic_out sym{};
  sym.factor_capacity = 10;
  sym.strictly_lower_capacity = 10;
  sym.lower_capacity = 10;
  sym.upper_capacity = 10;
  sym.factor_indptr = f_indptr.data();
  sym.factor_indices = f_indices.data();
  sym.factor_rows = f_rows.data();
  sym.input_positions = in_pos.data();
  sym.input_conjugate = in_conj.data();
  sym.diagonal_positions = f_diag.data();
  sym.column_offsets = c_off.data();
  sym.column_positions = c_pos.data();
  sym.lower_indptr = l_indptr.data();
  sym.lower_indices = l_idx.data();
  sym.lower_positions = l_pos.data();
  sym.upper_indptr = u_indptr.data();
  sym.upper_indices = u_idx.data();
  sym.upper_positions = u_pos.data();

  PHX_CHECK(phx_compute_sparse_ilu_symbolic(2, d_indptr, d_indices, 3, perm2, 0, -1, &caps, &sym) ==
            PHX_COMPUTE_OK);
  PHX_CHECK(sym.upper_width == 0 && sym.factor_nnz == 3);

  const double lt_vals[3] = {4.0, -0.2, 3.0};
  double out_vals[3] = {0.0, 0.0, 0.0};
  int32_t ilu_st = -1, rep = -1, rej = -1, drp = -1;
  double ilu_minp = 0.0;
  PHX_CHECK(phx_compute_sparse_csr_ilu(PHX_SPARSE_F64, 1, 2, 3, 3, sym.strictly_lower_nnz,
                                       f_indptr.data(), f_indices.data(), f_rows.data(),
                                       f_diag.data(), in_pos.data(), in_conj.data(), c_off.data(),
                                       c_pos.data(), lt_vals, 0.0, 0.0, 0.0, -1, 0, 1e-12, out_vals,
                                       &ilu_st, &ilu_minp, &rep, &rej, &drp) == PHX_COMPUTE_OK);
  PHX_CHECK(ilu_st == PHX_SPARSE_FACTOR_SUCCESS);
  PHX_CHECK_NEAR(ilu_minp, 3.0, 1e-15);
  PHX_CHECK_NEAR(out_vals[1], -0.05, 1e-14);
}

void test_amg_setup_and_galerkin_rap() {
  const CsrMatrix mat = grid_laplacian_2d(8, 8, 0.2);
  const int64_t n = mat.n;
  const auto nnz = static_cast<int64_t>(mat.indices.size());
  const auto sn = static_cast<std::size_t>(n);

  // 1. Vanek scalar strength graph + 3-pass aggregation.
  std::vector<int64_t> s_indptr(sn + 1), s_indices(static_cast<std::size_t>(2 * nnz));
  std::vector<double> s_weights(static_cast<std::size_t>(2 * nnz));
  int64_t s_nnz = 0;
  PHX_CHECK(phx_compute_amg_strength_graph(PHX_SPARSE_F64, PHX_AMG_STRENGTH_VANEK_SCALAR, n,
                                           mat.indptr.data(), mat.indices.data(), mat.values.data(),
                                           nnz, n, nullptr, 0.08, 2 * nnz, s_indptr.data(),
                                           s_indices.data(), s_weights.data(), &s_nnz,
                                           nullptr) == PHX_COMPUTE_OK);
  PHX_CHECK(s_nnz > 0);

  std::vector<int64_t> agg(sn);
  int64_t n_agg = 0;
  PHX_CHECK(phx_compute_amg_vanek_aggregates(n, s_indptr.data(), s_indices.data(), s_weights.data(),
                                             s_nnz, agg.data(), &n_agg) == PHX_COMPUTE_OK);
  PHX_CHECK(n_agg > 0 && n_agg < n);

  // 2. Parallel tentative prolongator QR (2 candidates -> orthonormal columns per aggregate).
  constexpr int64_t kCand = 2;
  std::vector<double> candidates(static_cast<std::size_t>(n * kCand));
  for (int64_t i = 0; i < n; ++i) {
    candidates[static_cast<std::size_t>(2 * i)] = 1.0;
    candidates[static_cast<std::size_t>(2 * i + 1)] = static_cast<double>(i % 8) + 0.5;
  }
  std::vector<int64_t> p_indptr(sn + 1), p_indices(static_cast<std::size_t>(n * kCand));
  std::vector<double> p_vals(static_cast<std::size_t>(n * kCand));
  std::vector<double> coarse_cand(static_cast<std::size_t>(n * kCand * kCand));
  std::vector<int64_t> ranks(static_cast<std::size_t>(n_agg));
  int64_t p_nnz = 0, coarse_size = 0;

  PHX_CHECK(phx_compute_amg_tentative_prolongator(
                PHX_SPARSE_F64, n, kCand, n_agg, agg.data(), candidates.data(), 0, 0.0, 2,
                p_indptr.data(), p_indices.data(), p_vals.data(), &p_nnz, coarse_cand.data(),
                &coarse_size, ranks.data()) == PHX_COMPUTE_OK);
  PHX_CHECK(coarse_size > 0 && coarse_size <= n_agg * kCand && p_nnz > 0);
  // Verify P_0 * coarse_cand == candidates on all aggregated nodes!
  for (int64_t r = 0; r < n; ++r) {
    if (agg[static_cast<std::size_t>(r)] < 0) continue;
    for (int64_t c = 0; c < kCand; ++c) {
      double acc = 0.0;
      for (int64_t p = p_indptr[static_cast<std::size_t>(r)];
           p < p_indptr[static_cast<std::size_t>(r + 1)]; ++p) {
        acc += p_vals[static_cast<std::size_t>(p)] *
               coarse_cand[static_cast<std::size_t>(p_indices[static_cast<std::size_t>(p)] * kCand +
                                                    c)];
      }
      PHX_CHECK_NEAR(acc, candidates[static_cast<std::size_t>(r * kCand + c)], 1e-12);
    }
  }

  // 3. Notay double pairwise strength + matching.
  std::vector<int64_t> in_deg(sn);
  PHX_CHECK(phx_compute_amg_strength_graph(PHX_SPARSE_F64, PHX_AMG_STRENGTH_PAIRWISE_NOTAY_DOUBLE,
                                           n, mat.indptr.data(), mat.indices.data(),
                                           mat.values.data(), nnz, n, nullptr, 0.25, 2 * nnz,
                                           s_indptr.data(), s_indices.data(), s_weights.data(),
                                           &s_nnz, in_deg.data()) == PHX_COMPUTE_OK);
  int64_t n_pair = 0;
  PHX_CHECK(phx_compute_amg_pairwise_match(n, s_indptr.data(), s_indices.data(), s_weights.data(),
                                           s_nnz, 1, in_deg.data(), agg.data(),
                                           &n_pair) == PHX_COMPUTE_OK);
  PHX_CHECK(n_pair > 0 && n_pair < n);

  // 4. Deterministic Arnoldi spectral radius (Laplacian D^{-1} A has rho in (1.5, 2.0]).
  double radius = 0.0;
  PHX_CHECK(phx_compute_amg_arnoldi_radius(PHX_SPARSE_F64, n, mat.indptr.data(), mat.indices.data(),
                                           mat.values.data(), nnz, 15, &radius) == PHX_COMPUTE_OK);
  PHX_CHECK(radius > 1.5 && radius <= 2.0 + 1e-10);

  // Arnoldi on 2x2 matrix [[1, 2], [-2, 1]] (eigenvalues 1 +- 2i, |lambda| = sqrt(5)).
  const int64_t sk_ptr[3] = {0, 2, 4};
  const int64_t sk_idx[4] = {0, 1, 0, 1};
  const double sk_val[4] = {1.0, 2.0, -2.0, 1.0};
  double sk_rad = 0.0;
  PHX_CHECK(phx_compute_amg_arnoldi_radius(PHX_SPARSE_F64, 2, sk_ptr, sk_idx, sk_val, 4, 15,
                                           &sk_rad) == PHX_COMPUTE_OK);
  PHX_CHECK_NEAR(sk_rad, std::sqrt(5.0), 1e-12);

  // 5. Multi-threaded Galerkin RAP: build R = P_0^T, verify (R A P) x == R (A (P x)).
  std::vector<int64_t> r_counts(static_cast<std::size_t>(coarse_size), 0);
  for (int64_t p = 0; p < p_nnz; ++p)
    ++r_counts[static_cast<std::size_t>(p_indices[static_cast<std::size_t>(p)])];
  std::vector<int64_t> r_indptr(static_cast<std::size_t>(coarse_size + 1), 0);
  for (int64_t c = 0; c < coarse_size; ++c) {
    r_indptr[static_cast<std::size_t>(c + 1)] =
        r_indptr[static_cast<std::size_t>(c)] + r_counts[static_cast<std::size_t>(c)];
  }
  std::vector<int64_t> r_indices(static_cast<std::size_t>(p_nnz));
  std::vector<double> r_vals(static_cast<std::size_t>(p_nnz));
  std::vector<int64_t> r_cur = r_indptr;
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t p = p_indptr[static_cast<std::size_t>(row)];
         p < p_indptr[static_cast<std::size_t>(row + 1)]; ++p) {
      const auto col = static_cast<std::size_t>(p_indices[static_cast<std::size_t>(p)]);
      const auto dst = static_cast<std::size_t>(r_cur[col]++);
      r_indices[dst] = row;
      r_vals[dst] = p_vals[static_cast<std::size_t>(p)];
    }
  }

  std::vector<int64_t> rap_indptr(static_cast<std::size_t>(coarse_size + 1));
  int64_t rap_nnz = 0;
  // Query size with capacity 0.
  PHX_CHECK(phx_compute_amg_galerkin_rap(
                PHX_SPARSE_F64, coarse_size, n, n, coarse_size, r_indptr.data(), r_indices.data(),
                r_vals.data(), p_nnz, mat.indptr.data(), mat.indices.data(), mat.values.data(), nnz,
                p_indptr.data(), p_indices.data(), p_vals.data(), p_nnz, 1, 2, 0, rap_indptr.data(),
                nullptr, nullptr, &rap_nnz) == PHX_COMPUTE_CAPACITY_EXCEEDED);
  PHX_CHECK(rap_nnz > 0);

  std::vector<int64_t> rap_indices(static_cast<std::size_t>(rap_nnz));
  std::vector<double> rap_vals(static_cast<std::size_t>(rap_nnz));
  PHX_CHECK(phx_compute_amg_galerkin_rap(
                PHX_SPARSE_F64, coarse_size, n, n, coarse_size, r_indptr.data(), r_indices.data(),
                r_vals.data(), p_nnz, mat.indptr.data(), mat.indices.data(), mat.values.data(), nnz,
                p_indptr.data(), p_indices.data(), p_vals.data(), p_nnz, 1, 2, rap_nnz,
                rap_indptr.data(), rap_indices.data(), rap_vals.data(),
                &rap_nnz) == PHX_COMPUTE_OK);

  // Action check against sequential R (A (P x)).
  std::vector<double> x(static_cast<std::size_t>(coarse_size));
  for (int64_t i = 0; i < coarse_size; ++i)
    x[static_cast<std::size_t>(i)] = std::cos(0.7 * i);
  std::vector<double> px(sn, 0.0);
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t p = p_indptr[static_cast<std::size_t>(r)];
         p < p_indptr[static_cast<std::size_t>(r + 1)]; ++p) {
      px[static_cast<std::size_t>(r)] +=
          p_vals[static_cast<std::size_t>(p)] *
          x[static_cast<std::size_t>(p_indices[static_cast<std::size_t>(p)])];
    }
  }
  std::vector<double> apx(sn, 0.0);
  for (int64_t r = 0; r < n; ++r) {
    for (int64_t p = mat.indptr[static_cast<std::size_t>(r)];
         p < mat.indptr[static_cast<std::size_t>(r + 1)]; ++p) {
      apx[static_cast<std::size_t>(r)] +=
          mat.values[static_cast<std::size_t>(p)] *
          px[static_cast<std::size_t>(mat.indices[static_cast<std::size_t>(p)])];
    }
  }
  for (int64_t c = 0; c < coarse_size; ++c) {
    double expected = 0.0;
    for (int64_t p = r_indptr[static_cast<std::size_t>(c)];
         p < r_indptr[static_cast<std::size_t>(c + 1)]; ++p) {
      expected += r_vals[static_cast<std::size_t>(p)] *
                  apx[static_cast<std::size_t>(r_indices[static_cast<std::size_t>(p)])];
    }
    double actual = 0.0;
    for (int64_t p = rap_indptr[static_cast<std::size_t>(c)];
         p < rap_indptr[static_cast<std::size_t>(c + 1)]; ++p) {
      actual += rap_vals[static_cast<std::size_t>(p)] *
                x[static_cast<std::size_t>(rap_indices[static_cast<std::size_t>(p)])];
    }
    PHX_CHECK_NEAR(actual, expected, 1e-11);
  }
}

void test_ilut_nonfinite_preservation() {
  // 3x3 tridiagonal matrix with non-finite off-diagonal at (0, 1):
  //   [[4, NaN/Inf, 0], [1, 4, 1], [0, 1, 4]]
  const int64_t indptr[4] = {0, 2, 5, 7};
  const int64_t indices[7] = {0, 1, 0, 1, 2, 1, 2};
  const int64_t perm[3] = {0, 1, 2};
  phx_sparse_ilu_symbolic_caps caps{};
  caps.batch_count = 1;
  caps.value_itemsize = 8;
  caps.index_itemsize = 4;
  caps.base_bytes = 0;
  caps.max_factor_nnz = 100;
  caps.max_factor_bytes = 100000;
  caps.max_symbolic_work = 100000;
  caps.initial_symbolic_work = 0;

  std::vector<int64_t> f_indptr(4), f_indices(16), f_rows(16), in_pos(16), f_diag(3);
  std::vector<uint8_t> in_conj(16);
  std::vector<int64_t> c_off(4), c_pos(16), l_indptr(4), l_idx(16), l_pos(16), u_indptr(4),
      u_idx(16), u_pos(16);
  phx_sparse_ilu_symbolic_out sym{};
  sym.factor_capacity = 16;
  sym.strictly_lower_capacity = 16;
  sym.lower_capacity = 16;
  sym.upper_capacity = 16;
  sym.factor_indptr = f_indptr.data();
  sym.factor_indices = f_indices.data();
  sym.factor_rows = f_rows.data();
  sym.input_positions = in_pos.data();
  sym.input_conjugate = in_conj.data();
  sym.diagonal_positions = f_diag.data();
  sym.column_offsets = c_off.data();
  sym.column_positions = c_pos.data();
  sym.lower_indptr = l_indptr.data();
  sym.lower_indices = l_idx.data();
  sym.lower_positions = l_pos.data();
  sym.upper_indptr = u_indptr.data();
  sym.upper_indices = u_idx.data();
  sym.upper_positions = u_pos.data();

  PHX_CHECK(phx_compute_sparse_ilu_symbolic(3, indptr, indices, 7, perm, 0, 0, &caps, &sym) ==
            PHX_COMPUTE_OK);
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();
  const double vals_nan[7] = {4.0, nan_v, 1.0, 4.0, 1.0, 1.0, 4.0};
  const double vals_inf[7] = {4.0, inf_v, 1.0, 4.0, 1.0, 1.0, 4.0};
  std::vector<double> out_vals(static_cast<std::size_t>(sym.factor_nnz), 0.0);
  int32_t st = -1, rep = -1, rej = -1, drp = -1;
  double minp = 0.0;

  // Case 1: drop_tolerance > 0 prunes NaN off-diagonal, must still latch NONFINITE.
  PHX_CHECK(phx_compute_sparse_csr_ilu(
                PHX_SPARSE_F64, 1, 3, sym.factor_nnz, 7, sym.strictly_lower_nnz, f_indptr.data(),
                f_indices.data(), f_rows.data(), f_diag.data(), in_pos.data(), in_conj.data(),
                c_off.data(), c_pos.data(), vals_nan, 0.0, 0.0, 0.5, -1, 0, 1e-12, out_vals.data(),
                &st, &minp, &rep, &rej, &drp) == PHX_COMPUTE_OK);
  PHX_CHECK(st == PHX_SPARSE_FACTOR_NONFINITE);

  // Case 2: maximum_fill_per_row == 0 drops every off-diagonal, must still latch NONFINITE.
  PHX_CHECK(phx_compute_sparse_csr_ilu(
                PHX_SPARSE_F64, 1, 3, sym.factor_nnz, 7, sym.strictly_lower_nnz, f_indptr.data(),
                f_indices.data(), f_rows.data(), f_diag.data(), in_pos.data(), in_conj.data(),
                c_off.data(), c_pos.data(), vals_nan, 0.0, 0.0, 0.0, 0, 0, 1e-12, out_vals.data(),
                &st, &minp, &rep, &rej, &drp) == PHX_COMPUTE_OK);
  PHX_CHECK(st == PHX_SPARSE_FACTOR_NONFINITE);

  // Case 3: Inf with maximum_fill_per_row == 0 and pivot replacement enabled must stay NONFINITE.
  PHX_CHECK(phx_compute_sparse_csr_ilu(
                PHX_SPARSE_F64, 1, 3, sym.factor_nnz, 7, sym.strictly_lower_nnz, f_indptr.data(),
                f_indices.data(), f_rows.data(), f_diag.data(), in_pos.data(), in_conj.data(),
                c_off.data(), c_pos.data(), vals_inf, 0.0, 0.0, 0.0, 0, 1, 1e-6, out_vals.data(),
                &st, &minp, &rep, &rej, &drp) == PHX_COMPUTE_OK);
  PHX_CHECK(st == PHX_SPARSE_FACTOR_NONFINITE);

  // Case 4: Cholesky IC(0) with NaN only in strict upper input triangle must latch NONFINITE.
  phx_sparse_ilu_symbolic_out sym_ic = sym;
  sym_ic.upper_capacity = 0;
  sym_ic.upper_indptr = nullptr;
  sym_ic.upper_indices = nullptr;
  sym_ic.upper_positions = nullptr;
  PHX_CHECK(phx_compute_sparse_ilu_symbolic(3, indptr, indices, 7, perm, 1, 0, &caps, &sym_ic) ==
            PHX_COMPUTE_OK);
  out_vals.assign(static_cast<std::size_t>(sym_ic.factor_nnz), 0.0);
  PHX_CHECK(phx_compute_sparse_csr_ic(
                PHX_SPARSE_F64, 1, 3, sym_ic.factor_nnz, 7, sym_ic.strictly_lower_nnz,
                f_indptr.data(), f_indices.data(), f_rows.data(), f_diag.data(), in_pos.data(),
                in_conj.data(), c_off.data(), c_pos.data(), vals_nan, 0.0, 0.0, 0.0, 0, 0, 1e-12,
                out_vals.data(), &st, &minp, &rep, &rej, &drp) == PHX_COMPUTE_OK);
  PHX_CHECK(st == PHX_SPARSE_FACTOR_NONFINITE);
}

void test_trsv_bounds_and_broadcast_validation() {
  const int64_t ok_indptr[3] = {0, 1, 3};
  const int64_t ok_indices[3] = {0, 0, 1};
  const int64_t ok_diag[2] = {0, 2};
  const double ok_vals[3] = {2.0, 1.0, 4.0};
  const double ok_rhs[2] = {4.0, 10.0};
  double sol[2] = {0.0, 0.0};
  int32_t st = 0;
  double minp = 0.0;
  uint8_t fin = 0;

  // Reject malformed indptr / indices / diagonal_positions in C API trsv.
  const int64_t bad_start[3] = {1, 1, 3};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, bad_start, ok_indices, ok_diag,
                                        ok_vals, ok_rhs, 0, 0, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_INVALID_ARGUMENT);
  const int64_t nonmono_indptr[3] = {0, 2, 1};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, nonmono_indptr, ok_indices,
                                        ok_diag, ok_vals, ok_rhs, 0, 0, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_INVALID_ARGUMENT);
  const int64_t oob_indptr[3] = {0, 1, 5};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, oob_indptr, ok_indices, ok_diag,
                                        ok_vals, ok_rhs, 0, 0, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_INVALID_ARGUMENT);
  const int64_t oob_indices[3] = {0, 0, 2};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, ok_indptr, oob_indices, ok_diag,
                                        ok_vals, ok_rhs, 0, 0, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_INVALID_ARGUMENT);
  const int64_t oob_diag[2] = {0, 3};
  PHX_CHECK(phx_compute_sparse_csr_trsv(PHX_SPARSE_F64, 1, 2, 3, 1, ok_indptr, ok_indices, oob_diag,
                                        ok_vals, ok_rhs, 0, 0, 0, 0.0, sol, &st, &minp,
                                        &fin) == PHX_COMPUTE_INVALID_ARGUMENT);

  // Split-batch helper: valid broadcast (off_stride = 0, diag_stride = 0, rhs_stride = 2).
  const double off_vals[3] = {0.0, 1.0, 0.0};
  const double safe_diag[2] = {2.0, 4.0};
  const double batch_rhs[4] = {4.0, 10.0, 6.0, 15.0};
  double batch_sol[4] = {-99.0, -99.0, -99.0, -99.0};
  phx::compute::sparse::sparse_csr_trsv_split_batch<double>(
      2, 2, 3, 1, ok_indptr, ok_indices, off_vals, 0, safe_diag, 0, batch_rhs, 2, false, batch_sol);
  // Batch 0: x0 = 4/2 = 2, x1 = (10 - 2)/4 = 2. Batch 1: x0 = 6/2 = 3, x1 = (15 - 3)/4 = 3.
  PHX_CHECK_NEAR(batch_sol[0], 2.0, 1e-14);
  PHX_CHECK_NEAR(batch_sol[1], 2.0, 1e-14);
  PHX_CHECK_NEAR(batch_sol[2], 3.0, 1e-14);
  PHX_CHECK_NEAR(batch_sol[3], 3.0, 1e-14);

  // Split-batch helper refuses negative stride or invalid CSR bounds without writing.
  double sentinel[4] = {-42.0, -42.0, -42.0, -42.0};
  phx::compute::sparse::sparse_csr_trsv_split_batch<double>(
      2, 2, 3, 1, ok_indptr, ok_indices, off_vals, -1, safe_diag, 0, batch_rhs, 2, false, sentinel);
  PHX_CHECK_NEAR(sentinel[0], -42.0, 1e-15);
  phx::compute::sparse::sparse_csr_trsv_split_batch<double>(2, 2, 3, 1, nonmono_indptr, ok_indices,
                                                            off_vals, 0, safe_diag, 0, batch_rhs, 2,
                                                            false, sentinel);
  PHX_CHECK_NEAR(sentinel[0], -42.0, 1e-15);
  phx::compute::sparse::sparse_csr_trsv_split_batch<double>(
      2, 2, 3, 1, ok_indptr, oob_indices, off_vals, 0, safe_diag, 0, batch_rhs, 2, false, sentinel);
  PHX_CHECK_NEAR(sentinel[0], -42.0, 1e-15);
}

void test_colamd_duplicate_columns() {
  // Duplicate-heavy 4x4 CSR:
  //   row 0: [2, 2] (only 1 unique col; must be skipped as row.size() < 2 after dedup)
  //   row 1: 11 copies of col 0 plus col 1 (raw len=12 > dense_threshold(4), unique len=2)
  //   row 2: [1, 2, 1]
  //   row 3: [2, 3, 3]
  const int64_t dup_indptr[5] = {0, 2, 14, 17, 20};
  const int64_t dup_indices[20] = {2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 3, 3};
  const int64_t clean_indptr[5] = {0, 1, 3, 5, 7};
  const int64_t clean_indices[7] = {2, 0, 1, 1, 2, 2, 3};

  std::vector<int64_t> perm_dup(4, -1), perm_clean(4, -1);
  int64_t work_dup = -1, work_clean = -1;
  int32_t ref_dup = -1, ref_clean = -1;
  PHX_CHECK(phx_compute_sparse_colamd(4, 4, dup_indptr, dup_indices, 20, -1, perm_dup.data(),
                                      &work_dup, &ref_dup) == PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_sparse_colamd(4, 4, clean_indptr, clean_indices, 7, -1, perm_clean.data(),
                                      &work_clean, &ref_clean) == PHX_COMPUTE_OK);
  PHX_CHECK(is_permutation(perm_dup, 4));
  PHX_CHECK(perm_dup == perm_clean);
  PHX_CHECK(work_dup == work_clean);
}

void test_amg_nan_and_validation_regressions() {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();

  // 1. Arnoldi radius with finite diagonal and off-diagonal NaN must propagate NaN -> DEGENERATE.
  const int64_t ptr2[3] = {0, 2, 4};
  const int64_t idx2[4] = {0, 1, 0, 1};
  const double nan_off[4] = {2.0, nan_v, 0.5, 2.0};
  double radius = 123.0;
  PHX_CHECK(phx_compute_amg_arnoldi_radius(PHX_SPARSE_F64, 2, ptr2, idx2, nan_off, 4, 15,
                                           &radius) == PHX_COMPUTE_DEGENERATE_INPUT);

  // 2. Arnoldi radius sums duplicate diagonal entries consistently: (1 + 1) on row 0 -> D^{-1}A =
  // I.
  const int64_t dup_diag_ptr[3] = {0, 2, 3};
  const int64_t dup_diag_idx[3] = {0, 0, 1};
  const double dup_diag_val[3] = {1.0, 1.0, 2.0};
  PHX_CHECK(phx_compute_amg_arnoldi_radius(PHX_SPARSE_F64, 2, dup_diag_ptr, dup_diag_idx,
                                           dup_diag_val, 3, 15, &radius) == PHX_COMPUTE_OK);
  PHX_CHECK_NEAR(radius, 1.0, 1e-12);

  // 3. Tentative prolongator rejects NaN/Inf candidates and invalid rank_tolerance.
  const int64_t agg2[2] = {0, 0};
  const double cand_nan[2] = {1.0, nan_v};
  const double cand_inf[2] = {1.0, inf_v};
  const double cand_ok[2] = {1.0, 1.0};
  int64_t p_indptr[3] = {0, 0, 0};
  int64_t p_indices[4] = {};
  double p_vals[4] = {};
  double coarse_cand[4] = {};
  int64_t ranks[1] = {};
  int64_t p_nnz = 0, coarse_size = 0;

  PHX_CHECK(phx_compute_amg_tentative_prolongator(
                PHX_SPARSE_F64, 2, 1, 1, agg2, cand_nan, 0, 0.0, 1, p_indptr, p_indices, p_vals,
                &p_nnz, coarse_cand, &coarse_size, ranks) == PHX_COMPUTE_NONFINITE_INPUT);
  PHX_CHECK(phx_compute_amg_tentative_prolongator(
                PHX_SPARSE_F64, 2, 1, 1, agg2, cand_inf, 0, 0.0, 1, p_indptr, p_indices, p_vals,
                &p_nnz, coarse_cand, &coarse_size, ranks) == PHX_COMPUTE_NONFINITE_INPUT);
  PHX_CHECK(phx_compute_amg_tentative_prolongator(
                PHX_SPARSE_F64, 2, 1, 1, agg2, cand_ok, 1, -1e-6, 1, p_indptr, p_indices, p_vals,
                &p_nnz, coarse_cand, &coarse_size, ranks) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_amg_tentative_prolongator(
                PHX_SPARSE_F64, 2, 1, 1, agg2, cand_ok, 1, nan_v, 1, p_indptr, p_indices, p_vals,
                &p_nnz, coarse_cand, &coarse_size, ranks) == PHX_COMPUTE_INVALID_ARGUMENT);

  // 4. Galerkin two-matrix A @ P (r_indptr == nullptr) exact cancellation parity with drop_zeros.
  //    A = [[1, 1], [1, -1]], P = [[1, 1], [-1, 1]] => A @ P = [[0, 2], [2, 0]].
  const double a_val[4] = {1.0, 1.0, 1.0, -1.0};
  const double p_val[4] = {1.0, 1.0, -1.0, 1.0};
  int64_t out_ptr[3] = {};
  int64_t out_idx[8] = {};
  double out_val[8] = {};
  int64_t out_nnz = 0;

  PHX_CHECK(phx_compute_amg_galerkin_rap(PHX_SPARSE_F64, 0, 2, 2, 2, nullptr, nullptr, nullptr, 0,
                                         ptr2, idx2, a_val, 4, ptr2, idx2, p_val, 4, 1, 1, 8,
                                         out_ptr, out_idx, out_val, &out_nnz) == PHX_COMPUTE_OK);
  PHX_CHECK(out_nnz == 2 && out_ptr[0] == 0 && out_ptr[1] == 1 && out_ptr[2] == 2);
  PHX_CHECK(out_idx[0] == 1 && out_idx[1] == 0);
  PHX_CHECK_NEAR(out_val[0], 2.0, 1e-14);
  PHX_CHECK_NEAR(out_val[1], 2.0, 1e-14);

  PHX_CHECK(phx_compute_amg_galerkin_rap(PHX_SPARSE_F64, 0, 2, 2, 2, nullptr, nullptr, nullptr, 0,
                                         ptr2, idx2, a_val, 4, ptr2, idx2, p_val, 4, 0, 1, 8,
                                         out_ptr, out_idx, out_val, &out_nnz) == PHX_COMPUTE_OK);
  PHX_CHECK(out_nnz == 4 && out_ptr[0] == 0 && out_ptr[1] == 2 && out_ptr[2] == 4);
  PHX_CHECK_NEAR(out_val[0], 0.0, 1e-14);
  PHX_CHECK_NEAR(out_val[1], 2.0, 1e-14);
  PHX_CHECK_NEAR(out_val[2], 2.0, 1e-14);
  PHX_CHECK_NEAR(out_val[3], 0.0, 1e-14);

  // Reject out-of-range indices in Galerkin RAP and non-monotonic block_offsets in strength graph.
  const int64_t bad_idx2[4] = {0, 2, 0, 1};
  PHX_CHECK(phx_compute_amg_galerkin_rap(PHX_SPARSE_F64, 0, 2, 2, 2, nullptr, nullptr, nullptr, 0,
                                         ptr2, bad_idx2, a_val, 4, ptr2, idx2, p_val, 4, 1, 1, 8,
                                         out_ptr, out_idx, out_val,
                                         &out_nnz) == PHX_COMPUTE_INVALID_ARGUMENT);
  const int64_t bad_blocks[3] = {0, 2, 1};
  double s_w[8] = {};
  PHX_CHECK(phx_compute_amg_strength_graph(PHX_SPARSE_F64, PHX_AMG_STRENGTH_VANEK_BLOCK, 2, ptr2,
                                           idx2, a_val, 4, 2, bad_blocks, 0.1, 8, out_ptr, out_idx,
                                           s_w, &out_nnz, nullptr) == PHX_COMPUTE_INVALID_ARGUMENT);
}

void test_symbolic_bijection_and_kkt_validation() {
  // 1. Non-bijection permutation [0, 0, 1] must be refused across symbolic entry points.
  const int64_t id_ptr[4] = {0, 1, 2, 3};
  const int64_t id_idx[3] = {0, 1, 2};
  const int64_t bad_perm[3] = {0, 0, 1};

  int64_t parent[3], post[3], counts[3], row_cnt[3], l_ptr[4], l_idx[3], s_rows[3], s_cols[3],
      s_pos[3], sn_cols[4];
  uint8_t s_conj[3];
  int64_t l_nnz = 0, n_pairs = 0, n_sn = 0;
  int32_t nonsing = 0;

  PHX_CHECK(phx_compute_sparse_column_etree_counts(3, 3, id_ptr, id_idx, 3, bad_perm, parent, post,
                                                   counts,
                                                   &nonsing) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_sparse_supernodal_counts(3, id_ptr, id_idx, 3, bad_perm, parent, post,
                                                 counts, l_ptr, l_idx, &l_nnz, s_rows, s_cols,
                                                 s_pos, s_conj, &n_pairs, sn_cols, row_cnt,
                                                 &n_sn) == PHX_COMPUTE_INVALID_ARGUMENT);

  phx_sparse_ilu_symbolic_caps caps{};
  caps.batch_count = 1;
  caps.value_itemsize = 8;
  caps.index_itemsize = 4;
  caps.max_factor_nnz = 64;
  caps.max_factor_bytes = 65536;
  caps.max_symbolic_work = 65536;
  phx_sparse_ilu_symbolic_out ilu_out{};
  PHX_CHECK(phx_compute_sparse_ilu_symbolic(3, id_ptr, id_idx, 3, bad_perm, 0, 0, &caps,
                                            &ilu_out) == PHX_COMPUTE_INVALID_ARGUMENT);

  // 2. Augmented KKT pattern range and null-buffer validation.
  const int32_t eq_idx[1] = {0};
  const int32_t gen_idx[1] = {1};
  const int32_t h_bad_row[1] = {3};
  const int32_t h_ok[1] = {0};
  const int32_t j_rows[1] = {0};
  const int32_t j_bad_col[1] = {3};
  const int32_t j_ok_col[1] = {1};
  phx_sparse_augmented_kkt_out aug_out{};
  aug_out.entry_capacity = 64;
  aug_out.equality_capacity = 16;
  aug_out.general_capacity = 16;

  PHX_CHECK(phx_compute_sparse_augmented_kkt_pattern(3, 1, 1, eq_idx, gen_idx, h_bad_row, h_ok, 1,
                                                     j_rows, j_ok_col, 1,
                                                     &aug_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_sparse_augmented_kkt_pattern(3, 1, 1, eq_idx, gen_idx, h_ok, h_bad_row, 1,
                                                     j_rows, j_ok_col, 1,
                                                     &aug_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_sparse_augmented_kkt_pattern(3, 1, 1, eq_idx, gen_idx, h_ok, h_ok, 1,
                                                     j_rows, j_bad_col, 1,
                                                     &aug_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  // Valid indices + sufficient capacities, but null output buffers must fail cleanly.
  PHX_CHECK(phx_compute_sparse_augmented_kkt_pattern(3, 1, 1, eq_idx, gen_idx, h_ok, h_ok, 1,
                                                     j_rows, j_ok_col, 1,
                                                     &aug_out) == PHX_COMPUTE_INVALID_ARGUMENT);

  // 3. Reduced ATA KKT pattern range and null-buffer validation.
  const int64_t a_rows[1] = {0};
  const int64_t a_cols[1] = {0};
  const int64_t a_edges_neg[1] = {-1};
  const int64_t a_edges_ok[1] = {0};
  const int64_t q_rows_ok[1] = {0};
  const int64_t q_cols_bad[1] = {2};
  const int64_t q_cols_ok[1] = {1};
  const int64_t blk_s[1] = {0};
  const int64_t blk_e[1] = {1};
  const int32_t blk_k_bad[1] = {3};
  const int32_t blk_k_ok[1] = {1};
  phx_sparse_ata_kkt_out ata_out{};
  ata_out.entry_capacity = 64;
  ata_out.product_capacity = 16;
  ata_out.constraint_capacity = 16;

  PHX_CHECK(phx_compute_sparse_ata_kkt_pattern(2, 1, 0, nullptr, a_rows, a_cols, a_edges_neg, 1,
                                               q_rows_ok, q_cols_ok, 1, 1, blk_s, blk_e, blk_k_ok,
                                               1000, &ata_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_sparse_ata_kkt_pattern(2, 1, 0, nullptr, a_rows, a_cols, a_edges_ok, 1,
                                               q_rows_ok, q_cols_ok, 1, 1, blk_s, blk_e, blk_k_bad,
                                               1000, &ata_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_sparse_ata_kkt_pattern(2, 1, 0, nullptr, a_rows, a_cols, a_edges_ok, 1,
                                               q_rows_ok, q_cols_bad, 1, 1, blk_s, blk_e, blk_k_ok,
                                               1000, &ata_out) == PHX_COMPUTE_INVALID_ARGUMENT);
  // Valid indices + sufficient capacities, but null output buffers must fail cleanly.
  PHX_CHECK(phx_compute_sparse_ata_kkt_pattern(2, 1, 0, nullptr, a_rows, a_cols, a_edges_ok, 1,
                                               q_rows_ok, q_cols_ok, 1, 1, blk_s, blk_e, blk_k_ok,
                                               1000, &ata_out) == PHX_COMPUTE_INVALID_ARGUMENT);
}

}  // namespace

int main() {
  test_empty_0x0_contracts();
  test_orderings_and_caps();
  test_supernodal_factor_solve_tangent_product_and_precedence();
  test_csr_trsv_and_ilu_ic();
  test_amg_setup_and_galerkin_rap();
  test_ilut_nonfinite_preservation();
  test_trsv_bounds_and_broadcast_validation();
  test_colamd_duplicate_columns();
  test_amg_nan_and_validation_regressions();
  test_symbolic_bijection_and_kkt_validation();
  return phx::compute::test::finish("test_sparse_cpu");
}
