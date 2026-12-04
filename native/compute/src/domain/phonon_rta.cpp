//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.4: Streaming worker-pool parallel 5-index 3-phonon decay /
// coalescence RTA integrator and IFC3 mode-vertex transform.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/parallel.hpp"
#include "phx_domain_cpu.h"

namespace {

using C128 = std::complex<double>;
using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::ChunkContext;
using phx::compute::guarded;
using phx::compute::parallel_for;
using phx::compute::ParallelRequest;

constexpr double kPi = 3.141592653589793238462643383279502884;

bool addressable_factors(std::initializer_list<int64_t> factors, std::size_t item_bytes) noexcept {
  if (item_bytes == 0) return false;
  const std::size_t limit =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / item_bytes;
  std::size_t prod = 1;
  for (int64_t f : factors) {
    if (f < 0) return false;
    if (f == 0) return true;
    if (!checked_mul_size(prod, static_cast<std::size_t>(f), prod)) return false;
    if (prod > limit) return false;
  }
  return true;
}

bool build_mesh_lookup(int64_t qpoints, int32_t mesh_rank, const int32_t* mesh_shape,
                       const int32_t* qpoint_indices, std::vector<int64_t>& mesh_to_q,
                       int64_t strides[3]) {
  if (mesh_rank < 1 || mesh_rank > 3) return false;
  int64_t prod = 1;
  for (int32_t d = mesh_rank - 1; d >= 0; --d) {
    if (mesh_shape[d] <= 0) return false;
    strides[d] = prod;
    if (prod > qpoints / mesh_shape[d]) return false;
    prod *= mesh_shape[d];
  }
  if (prod != qpoints) return false;
  mesh_to_q.assign(static_cast<std::size_t>(prod), -1);
  for (int64_t q = 0; q < qpoints; ++q) {
    int64_t flat = 0;
    for (int32_t d = 0; d < mesh_rank; ++d) {
      const int32_t coord = qpoint_indices[q * mesh_rank + d];
      if (coord < 0 || coord >= mesh_shape[d]) return false;
      flat += static_cast<int64_t>(coord) * strides[d];
    }
    if (mesh_to_q[static_cast<std::size_t>(flat)] >= 0) return false;
    mesh_to_q[static_cast<std::size_t>(flat)] = q;
  }
  return true;
}

inline int64_t lookup_q_sum(int64_t q1, int64_t q2, int32_t sign, int32_t mesh_rank,
                            const int32_t* mesh_shape, const int32_t* qpoint_indices,
                            const int64_t strides[3],
                            const std::vector<int64_t>& mesh_to_q) noexcept {
  int64_t flat = 0;
  for (int32_t d = 0; d < mesh_rank; ++d) {
    const int32_t s = mesh_shape[d];
    int32_t coord = qpoint_indices[q1 * mesh_rank + d] + sign * qpoint_indices[q2 * mesh_rank + d];
    coord %= s;
    if (coord < 0) coord += s;
    flat += static_cast<int64_t>(coord) * strides[d];
  }
  return mesh_to_q[static_cast<std::size_t>(flat)];
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_phonon_rta_scatter(
    int64_t qpoints, int64_t branches, int32_t mesh_rank, const int32_t* mesh_shape,
    const int32_t* qpoint_indices, const double* qpoint_weights, const double* frequencies,
    const double* decay_vertices_c128, const double* coal_vertices_c128, double beta_hbar,
    double broadening, int32_t parallelism, double* out_decay, double* out_coalescence,
    double* out_balance_num, double* out_balance_den) {
  return guarded([&]() -> int32_t {
    if (qpoints <= 0 || branches <= 0 || mesh_shape == nullptr || qpoint_indices == nullptr ||
        qpoint_weights == nullptr || frequencies == nullptr || decay_vertices_c128 == nullptr ||
        coal_vertices_c128 == nullptr || out_decay == nullptr || out_coalescence == nullptr ||
        out_balance_num == nullptr || out_balance_den == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!std::isfinite(beta_hbar) || beta_hbar <= 0.0 || !std::isfinite(broadening) ||
        broadening <= 0.0 || parallelism < 1) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(qpoints, branches, sizeof(double)) ||
        !addressable(qpoints, mesh_rank, sizeof(int32_t)) ||
        !addressable_factors({qpoints, branches, qpoints, branches, branches, 2}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    std::vector<int64_t> mesh_to_q;
    int64_t strides[3] = {0, 0, 0};
    if (!build_mesh_lookup(qpoints, mesh_rank, mesh_shape, qpoint_indices, mesh_to_q, strides)) {
      return PHX_COMPUTE_INVALID_INPUT;
    }

    const std::size_t qn = static_cast<std::size_t>(qpoints);
    const std::size_t bn = static_cast<std::size_t>(branches);
    for (std::size_t q = 0; q < qn; ++q) {
      if (!std::isfinite(qpoint_weights[q])) return PHX_COMPUTE_NONFINITE_INPUT;
    }
    std::vector<double> occ(qn * bn);
    for (std::size_t i = 0; i < qn * bn; ++i) {
      const double omega = frequencies[i];
      if (!std::isfinite(omega)) {
        return PHX_COMPUTE_NONFINITE_INPUT;
      }
      if (!(omega > 0.0)) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const double denom = std::expm1(beta_hbar * omega);
      if (!(denom > 0.0)) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      occ[i] = 1.0 / denom;
    }
    const double inv_sqrt_two_pi = 1.0 / std::sqrt(2.0 * kPi);
    const double gaussian_scale = inv_sqrt_two_pi / broadening;
    const double inv_width = 1.0 / broadening;
    const bool finite_inv_width = std::isfinite(inv_width);
    const auto gaussian = [&](double difference) {
      if (finite_inv_width) {
        const double z = difference * inv_width;
        return gaussian_scale * std::exp(-0.5 * z * z);
      }
      // Divide directly when the reciprocal would overflow, including at resonance.
      const double z = difference / broadening;
      return (inv_sqrt_two_pi * std::exp(-0.5 * z * z)) / broadening;
    };

    const std::size_t chunk_size = 1;
    const std::size_t n_chunks = qn;
    std::vector<double> chunk_num(n_chunks, 0.0);
    std::vector<double> chunk_den(n_chunks, 0.0);

    const std::size_t stride_q1 = bn * qn * bn * bn;
    const std::size_t stride_b1 = qn * bn * bn;
    const std::size_t stride_q2 = bn * bn;

    const ParallelRequest req{chunk_size, static_cast<uint32_t>(parallelism)};
    const int32_t st =
        parallel_for(qn, req, [&](std::size_t begin, std::size_t end, ChunkContext& ctx) {
          double local_num = 0.0;
          double local_den = 0.0;
          for (std::size_t q1 = begin; q1 < end; ++q1) {
            double* dec_row = out_decay + q1 * bn;
            double* coal_row = out_coalescence + q1 * bn;
            std::fill(dec_row, dec_row + bn, 0.0);
            std::fill(coal_row, coal_row + bn, 0.0);

            for (std::size_t q2 = 0; q2 < qn; ++q2) {
              const std::size_t q_dec = static_cast<std::size_t>(
                  lookup_q_sum(static_cast<int64_t>(q1), static_cast<int64_t>(q2), -1, mesh_rank,
                               mesh_shape, qpoint_indices, strides, mesh_to_q));
              const std::size_t q_coal = static_cast<std::size_t>(
                  lookup_q_sum(static_cast<int64_t>(q1), static_cast<int64_t>(q2), +1, mesh_rank,
                               mesh_shape, qpoint_indices, strides, mesh_to_q));
              const double wq2 = qpoint_weights[q2];

              for (std::size_t b1 = 0; b1 < bn; ++b1) {
                const double omega1 = frequencies[q1 * bn + b1];
                const double n1 = occ[q1 * bn + b1];
                double acc_dec = 0.0;
                double acc_coal = 0.0;
                const std::size_t base_q1b1q2 = q1 * stride_q1 + b1 * stride_b1 + q2 * stride_q2;

                for (std::size_t b2 = 0; b2 < bn; ++b2) {
                  const double omega2 = frequencies[q2 * bn + b2];
                  const double n2 = occ[q2 * bn + b2];
                  const std::size_t base_b2 = base_q1b1q2 + b2 * bn;

                  for (std::size_t b3 = 0; b3 < bn; ++b3) {
                    const std::size_t idx2 = (base_b2 + b3) * 2;
                    const double omega_d = frequencies[q_dec * bn + b3];
                    const double delta_d = gaussian(omega1 - omega2 - omega_d);
                    const double dr = decay_vertices_c128[idx2];
                    const double di = decay_vertices_c128[idx2 + 1];
                    const double amp_d = dr * dr + di * di;
                    acc_dec += 0.5 * wq2 * amp_d * (n2 + occ[q_dec * bn + b3] + 1.0) * delta_d;

                    const double omega_c = frequencies[q_coal * bn + b3];
                    const double delta_c = gaussian(omega1 + omega2 - omega_c);
                    const double cr = coal_vertices_c128[idx2];
                    const double ci = coal_vertices_c128[idx2 + 1];
                    const double amp_c = cr * cr + ci * ci;
                    const double n3c = occ[q_coal * bn + b3];
                    acc_coal += wq2 * amp_c * (n2 - n3c) * delta_c;

                    const double fwd = n1 * n2 * (n3c + 1.0);
                    const double rev = (n1 + 1.0) * (n2 + 1.0) * n3c;
                    const double cw = amp_c * delta_c;
                    const double num = cw * std::abs(fwd - rev);
                    const double den = cw * std::max(std::abs(fwd), std::abs(rev));
                    if (num > local_num) local_num = num;
                    if (den > local_den) local_den = den;
                  }
                }
                dec_row[b1] += acc_dec;
                coal_row[b1] += acc_coal;
              }
            }
          }
          chunk_num[ctx.chunk_index] = local_num;
          chunk_den[ctx.chunk_index] = local_den;
        });
    if (st != PHX_COMPUTE_OK) return st;

    double total_num = 0.0;
    double total_den = 0.0;
    for (std::size_t c = 0; c < n_chunks; ++c) {
      if (chunk_num[c] > total_num) total_num = chunk_num[c];
      if (chunk_den[c] > total_den) total_den = chunk_den[c];
    }
    *out_balance_num = total_num;
    *out_balance_den = total_den;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_phonon_ifc3_vertices(
    int64_t qpoints, int64_t branches, int64_t atom_count, int64_t n_triplets, int32_t mesh_rank,
    const int32_t* mesh_shape, const int32_t* qpoint_indices, const double* fractional_q,
    const double* modes_c128, const int32_t* atom_triplets, const double* translations,
    const double* ifc3_values, int32_t parallelism, double* out_decay_c128, double* out_coal_c128) {
  return guarded([&]() -> int32_t {
    if (qpoints <= 0 || branches <= 0 || atom_count <= 0 || n_triplets < 0 ||
        atom_count > std::numeric_limits<int64_t>::max() / 3 || branches != 3 * atom_count ||
        parallelism < 1 || mesh_shape == nullptr || qpoint_indices == nullptr ||
        fractional_q == nullptr || modes_c128 == nullptr || out_decay_c128 == nullptr ||
        out_coal_c128 == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_triplets > 0 &&
        (atom_triplets == nullptr || translations == nullptr || ifc3_values == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(qpoints, mesh_rank, sizeof(double)) ||
        !addressable_factors({qpoints, branches, qpoints, branches, branches, 2}, sizeof(double)) ||
        !addressable_factors({qpoints, atom_count, 3, branches, 2}, sizeof(double)) ||
        !addressable_factors({n_triplets, 27}, sizeof(double)) ||
        !addressable_factors({n_triplets, 3}, sizeof(int32_t)) ||
        !addressable_factors({n_triplets, 2, mesh_rank}, sizeof(double))) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    std::vector<int64_t> mesh_to_q;
    int64_t strides[3] = {0, 0, 0};
    if (!build_mesh_lookup(qpoints, mesh_rank, mesh_shape, qpoint_indices, mesh_to_q, strides)) {
      return PHX_COMPUTE_INVALID_INPUT;
    }

    const std::size_t qn = static_cast<std::size_t>(qpoints);
    const std::size_t bn = static_cast<std::size_t>(branches);
    const std::size_t an = static_cast<std::size_t>(atom_count);
    const std::size_t en = static_cast<std::size_t>(n_triplets);
    const std::size_t rk = static_cast<std::size_t>(mesh_rank);
    for (std::size_t e = 0; e < en; ++e) {
      for (std::size_t k = 0; k < 3; ++k) {
        const int32_t atom = atom_triplets[e * 3 + k];
        if (atom < 0 || static_cast<int64_t>(atom) >= atom_count) {
          return PHX_COMPUTE_INDEX_RANGE_ERROR;
        }
      }
    }
    const double norm = 1.0 / std::sqrt(static_cast<double>(qpoints));

    // modes_c128 layout: (qpoints, atom_count, 3, branches) complex128.
    auto mode_at = [&](std::size_t q, std::size_t atom, std::size_t cart, std::size_t b) noexcept {
      const std::size_t idx = (((q * an + atom) * 3 + cart) * bn + b) * 2;
      return C128(modes_c128[idx], modes_c128[idx + 1]);
    };

    const ParallelRequest req{1, static_cast<uint32_t>(parallelism)};
    return parallel_for(qn, req, [&](std::size_t begin, std::size_t end, ChunkContext&) {
      std::vector<C128> tmp_a_dec(9 * bn);
      std::vector<C128> tmp_b_dec(3 * bn * bn);
      std::vector<C128> tmp_a_coal(9 * bn);
      std::vector<C128> tmp_b_coal(3 * bn * bn);
      std::vector<C128> block_dec(bn * bn * bn);
      std::vector<C128> block_coal(bn * bn * bn);

      for (std::size_t q1 = begin; q1 < end; ++q1) {
        for (std::size_t q2 = 0; q2 < qn; ++q2) {
          const std::size_t q_dec = static_cast<std::size_t>(
              lookup_q_sum(static_cast<int64_t>(q1), static_cast<int64_t>(q2), -1, mesh_rank,
                           mesh_shape, qpoint_indices, strides, mesh_to_q));
          const std::size_t q_coal = static_cast<std::size_t>(
              lookup_q_sum(static_cast<int64_t>(q1), static_cast<int64_t>(q2), +1, mesh_rank,
                           mesh_shape, qpoint_indices, strides, mesh_to_q));

          std::fill(block_dec.begin(), block_dec.end(), C128(0.0, 0.0));
          std::fill(block_coal.begin(), block_coal.end(), C128(0.0, 0.0));

          for (std::size_t e = 0; e < en; ++e) {
            const std::size_t a0 = static_cast<std::size_t>(atom_triplets[e * 3 + 0]);
            const std::size_t a1 = static_cast<std::size_t>(atom_triplets[e * 3 + 1]);
            const std::size_t a2 = static_cast<std::size_t>(atom_triplets[e * 3 + 2]);
            double dot_t0_q2 = 0.0;
            double dot_t1_qd = 0.0;
            double dot_t1_qc = 0.0;
            for (std::size_t d = 0; d < rk; ++d) {
              const double t0 = translations[(e * 2 + 0) * rk + d];
              const double t1 = translations[(e * 2 + 1) * rk + d];
              dot_t0_q2 += t0 * fractional_q[q2 * rk + d];
              dot_t1_qd += t1 * fractional_q[q_dec * rk + d];
              dot_t1_qc += t1 * fractional_q[q_coal * rk + d];
            }
            const double ang_dec = 2.0 * kPi * (dot_t0_q2 + dot_t1_qd);
            const double ang_coal = 2.0 * kPi * (dot_t0_q2 - dot_t1_qc);
            const C128 ph_dec(std::cos(ang_dec) * norm, std::sin(ang_dec) * norm);
            const C128 ph_coal(std::cos(ang_coal) * norm, std::sin(ang_coal) * norm);

            const double* v = ifc3_values + e * 27;

            // Step 1: contract axis a (0..2) with m1(q1, a0, a, m).
            for (std::size_t b = 0; b < 3; ++b) {
              for (std::size_t c = 0; c < 3; ++c) {
                for (std::size_t m = 0; m < bn; ++m) {
                  C128 sd(0.0, 0.0);
                  C128 sc(0.0, 0.0);
                  for (std::size_t a = 0; a < 3; ++a) {
                    const double vabc = v[(a * 3 + b) * 3 + c];
                    const C128 m1 = mode_at(q1, a0, a, m);
                    sd += vabc * std::conj(m1);
                    sc += vabc * m1;
                  }
                  tmp_a_dec[(b * 3 + c) * bn + m] = sd;
                  tmp_a_coal[(b * 3 + c) * bn + m] = sc;
                }
              }
            }
            // Step 2: contract axis b (0..2) with m2(q2, a1, b, n).
            for (std::size_t c = 0; c < 3; ++c) {
              for (std::size_t m = 0; m < bn; ++m) {
                for (std::size_t n = 0; n < bn; ++n) {
                  C128 sd(0.0, 0.0);
                  C128 sc(0.0, 0.0);
                  for (std::size_t b = 0; b < 3; ++b) {
                    const C128 m2 = mode_at(q2, a1, b, n);
                    sd += tmp_a_dec[(b * 3 + c) * bn + m] * m2;
                    sc += tmp_a_coal[(b * 3 + c) * bn + m] * m2;
                  }
                  tmp_b_dec[(c * bn + m) * bn + n] = sd;
                  tmp_b_coal[(c * bn + m) * bn + n] = sc;
                }
              }
            }
            // Step 3: contract axis c (0..2) with m3d(q_dec, a2, c, o) / conj(m3c(q_coal, a2, c,
            // o)).
            for (std::size_t m = 0; m < bn; ++m) {
              for (std::size_t n = 0; n < bn; ++n) {
                const C128 td0 = tmp_b_dec[(0 * bn + m) * bn + n];
                const C128 td1 = tmp_b_dec[(1 * bn + m) * bn + n];
                const C128 td2 = tmp_b_dec[(2 * bn + m) * bn + n];
                const C128 tc0 = tmp_b_coal[(0 * bn + m) * bn + n];
                const C128 tc1 = tmp_b_coal[(1 * bn + m) * bn + n];
                const C128 tc2 = tmp_b_coal[(2 * bn + m) * bn + n];
                for (std::size_t o = 0; o < bn; ++o) {
                  const C128 vd = td0 * mode_at(q_dec, a2, 0, o) + td1 * mode_at(q_dec, a2, 1, o) +
                                  td2 * mode_at(q_dec, a2, 2, o);
                  const C128 vc = tc0 * std::conj(mode_at(q_coal, a2, 0, o)) +
                                  tc1 * std::conj(mode_at(q_coal, a2, 1, o)) +
                                  tc2 * std::conj(mode_at(q_coal, a2, 2, o));
                  block_dec[(m * bn + n) * bn + o] += ph_dec * vd;
                  block_coal[(m * bn + n) * bn + o] += ph_coal * vc;
                }
              }
            }
          }

          // Write (q1, m, q2, n, o) output slice.
          for (std::size_t m = 0; m < bn; ++m) {
            for (std::size_t n = 0; n < bn; ++n) {
              for (std::size_t o = 0; o < bn; ++o) {
                const std::size_t dst_idx = ((((q1 * bn + m) * qn + q2) * bn + n) * bn + o) * 2;
                const C128 vd = block_dec[(m * bn + n) * bn + o];
                const C128 vc = block_coal[(m * bn + n) * bn + o];
                out_decay_c128[dst_idx] = vd.real();
                out_decay_c128[dst_idx + 1] = vd.imag();
                out_coal_c128[dst_idx] = vc.real();
                out_coal_c128[dst_idx + 1] = vc.imag();
              }
            }
          }
        }
      }
    });
  });
}

}  // extern "C"
