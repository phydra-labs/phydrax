// Copyright © 2026 PHYDRA, Inc. All rights reserved.
#include "cad_subdivide.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "elementary.hpp"
#include "floating_point_mode.hpp"
#include "parallel.hpp"

namespace phx::mc::cad {

namespace {

using remesh::cross;
using remesh::finite;
using remesh::IntervalVector;
using remesh::norm_lower;
using remesh::norm_upper;
using remesh::point;

// Strict lower bound on pi / 2 (elementary::constants::kHalfPi.high has positive low word).
constexpr double kHalfPiLower = elementary::constants::kHalfPi.high;

double dot3(const double a[3], const double b[3]) noexcept {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void cross3(const double a[3], const double b[3], double out[3]) noexcept {
  out[0] = a[1] * b[2] - a[2] * b[1];
  out[1] = a[2] * b[0] - a[0] * b[2];
  out[2] = a[0] * b[1] - a[1] * b[0];
}

double dist3(const double a[3], const double b[3]) noexcept {
  const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

bool normalize3(const double v[3], double out[3]) noexcept {
  const double len = std::sqrt(dot3(v, v));
  if (!(len > 0.0) || !std::isfinite(len)) return false;
  out[0] = v[0] / len;
  out[1] = v[1] / len;
  out[2] = v[2] / len;
  return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}

bool aabb_disjoint(const double lo1[3], const double hi1[3], const double lo2[3],
                   const double hi2[3]) noexcept {
  for (int c = 0; c < 3; ++c) {
    if (hi1[c] < lo2[c] || hi2[c] < lo1[c]) return true;
  }
  return false;
}

bool box_less(int32_t dim, const double* lo_a, const double* hi_a, const double* lo_b,
              const double* hi_b) noexcept {
  for (int32_t d = 0; d < dim; ++d) {
    if (lo_a[d] != lo_b[d]) return lo_a[d] < lo_b[d];
  }
  for (int32_t d = 0; d < dim; ++d) {
    if (hi_a[d] != hi_b[d]) return hi_a[d] < hi_b[d];
  }
  return false;
}

bool boxes_overlap(int32_t dim, const double* lo_a, const double* hi_a, const double* lo_b,
                   const double* hi_b) noexcept {
  for (int32_t d = 0; d < dim; ++d) {
    if (hi_a[d] < lo_b[d] || hi_b[d] < lo_a[d]) return false;
  }
  return true;
}

bool validate_options(const SubdivideOptions& opts) noexcept {
  return opts.max_depth >= 0 && opts.max_depth <= 64 && opts.max_boxes > 0 &&
         std::isfinite(opts.min_width) && opts.min_width >= 0.0;
}

template <class StepFn>
KrawczykStatus iterate_krawczyk(int32_t dim, const double* lo, const double* hi, int32_t max_iters,
                                StepFn&& step_fn, IntervalEvaluationWorkspace& ws,
                                KrawczykBox& out) {
  double init_lo[kMaxKrawczykDim]{}, init_hi[kMaxKrawczykDim]{};
  for (int32_t d = 0; d < dim; ++d) init_lo[d] = lo[d], init_hi[d] = hi[d];
  const bool was_unique = (out.status == KrawczykStatus::kUnique && out.dim == dim);
  const double prev_rho = was_unique ? out.contraction : std::numeric_limits<double>::infinity();
  KrawczykBox cur;
  KrawczykStatus status = step_fn(init_lo, init_hi, ws, cur);
  if (status == KrawczykStatus::kEmpty) {
    if (was_unique) return KrawczykStatus::kUnique;
    out = cur;
    return KrawczykStatus::kEmpty;
  }
  if (status == KrawczykStatus::kUnresolved) {
    if (!was_unique) out = cur;
    return out.status;
  }
  out = cur;
  bool ever_unique = was_unique || (status == KrawczykStatus::kUnique);
  double best_rho = std::min(prev_rho, out.contraction);
  for (int32_t iter = 1; iter < max_iters; ++iter) {
    double prev_sum = 0.0;
    for (int32_t d = 0; d < dim; ++d) prev_sum += (out.upper[d] - out.lower[d]);
    KrawczykBox next;
    const KrawczykStatus ns = step_fn(out.lower, out.upper, ws, next);
    if (ns == KrawczykStatus::kEmpty) {
      if (ever_unique) break;
      out = next;
      return KrawczykStatus::kEmpty;
    }
    if (ns == KrawczykStatus::kUnresolved) break;
    double next_sum = 0.0;
    bool shrunk = false;
    for (int32_t d = 0; d < dim; ++d) {
      next_sum += (next.upper[d] - next.lower[d]);
      if (next.lower[d] > out.lower[d] || next.upper[d] < out.upper[d]) shrunk = true;
    }
    out = next;
    if (ns == KrawczykStatus::kUnique) {
      ever_unique = true;
      best_rho = std::min(best_rho, next.contraction);
    }
    if (!shrunk || (!ever_unique && next_sum > 0.85 * prev_sum)) break;
  }
  if (ever_unique) {
    out.status = KrawczykStatus::kUnique;
    out.contraction = std::min(out.contraction, best_rho);
  }
  return out.status;
}

struct ActiveBox {
  double lo[kMaxKrawczykDim]{};
  double hi[kMaxKrawczykDim]{};
};

template <class StepFn>
int32_t isolate_roots_nd(int32_t dim, const double* domain_lo, const double* domain_hi,
                         const double* coeff_lo, const double* coeff_hi, int64_t coeff_count,
                         const SubdivideOptions& opts, StepFn&& step_fn,
                         std::vector<KrawczykBox>& roots, std::vector<KrawczykBox>* unresolved) {
  roots.clear();
  if (unresolved != nullptr) unresolved->clear();
  if (!validate_options(opts) || dim < 1 || dim > kMaxKrawczykDim || domain_lo == nullptr ||
      domain_hi == nullptr || coeff_lo == nullptr || coeff_hi == nullptr || coeff_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  ActiveBox initial;
  for (int32_t d = 0; d < dim; ++d) {
    if (!std::isfinite(domain_lo[d]) || !std::isfinite(domain_hi[d]) ||
        !(domain_lo[d] <= domain_hi[d])) {
      return PHX_MC_INVALID_ARGUMENT;
    }
    initial.lo[d] = domain_lo[d];
    initial.hi[d] = domain_hi[d];
  }

  std::vector<ActiveBox> active{initial};
  std::vector<KrawczykBox> raw_roots, raw_unresolved;
  const uint32_t workers = std::max<uint32_t>(1u, opts.parallelism);

  struct EvalSlot {
    KrawczykBox kbox{};
    ActiveBox children[2]{};
    int32_t emit_count = 0;
    bool certified = false;
    bool unresolved = false;
  };

  for (int32_t depth = 0; depth <= opts.max_depth && !active.empty(); ++depth) {
    std::vector<EvalSlot> slots(active.size());
    const std::size_t chunk_size = std::max<std::size_t>(1, active.size() / (workers * 4u + 1u));
    const int32_t status = parallel_for(
        active.size(), ParallelRequest{chunk_size, workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope mode;
          if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
          IntervalEvaluationWorkspace ws;
          bind_interval_workspace(ws, coeff_lo, coeff_hi, coeff_count);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const ActiveBox& box = active[idx];
            EvalSlot& slot = slots[idx];
            // Up to 4 contraction steps capture rapid basin shrinkage without splitting.
            const KrawczykStatus ks =
                iterate_krawczyk(dim, box.lo, box.hi, 4, step_fn, ws, slot.kbox);
            if (ks == KrawczykStatus::kEmpty) continue;
            if (ks == KrawczykStatus::kUnique) {
              iterate_krawczyk(dim, slot.kbox.lower, slot.kbox.upper, 8, step_fn, ws, slot.kbox);
              slot.certified = true;
              continue;
            }
            // Superset epsilon-inflation (Kearfott): when rho < 0.75, a coordinate already
            // collapsed to rounding precision (e.g. a linear plane constraint) or sitting on
            // an internal bisection face blocks strict interior containment. Inflating a
            // superset probe >= kbox certifies uniqueness over all of kbox without missing roots.
            if (slot.kbox.contraction < 0.75) {
              double plo[kMaxKrawczykDim], phi[kMaxKrawczykDim];
              for (int32_t d = 0; d < dim; ++d) {
                const double m = interval_midpoint({slot.kbox.lower[d], slot.kbox.upper[d]});
                const double half = 0.5 * (slot.kbox.upper[d] - slot.kbox.lower[d]);
                const double pad = std::max(0.25 * half, 1e-10 * std::max(1.0, std::fabs(m)));
                plo[d] = geometry::next_down(slot.kbox.lower[d] - pad);
                phi[d] = geometry::next_up(slot.kbox.upper[d] + pad);
              }
              KrawczykBox pbox;
              if (step_fn(plo, phi, ws, pbox) == KrawczykStatus::kUnique) {
                iterate_krawczyk(dim, pbox.lower, pbox.upper, 8, step_fn, ws, pbox);
                if (!boxes_overlap(dim, pbox.lower, pbox.upper, slot.kbox.lower, slot.kbox.upper)) {
                  continue;  // Unique root of superset lies outside kbox -> kbox is empty.
                }
                bool inside_domain = true;
                for (int32_t d = 0; d < dim; ++d) {
                  if (pbox.lower[d] < domain_lo[d] || pbox.upper[d] > domain_hi[d]) {
                    inside_domain = false;
                  }
                }
                if (inside_domain) {
                  slot.kbox = pbox;
                  slot.certified = true;
                  continue;
                }
              }
            }
            double old_max_w = 0.0, new_max_w = 0.0, widest_span = -1.0;
            int32_t widest_axis = 0;
            for (int32_t d = 0; d < dim; ++d) {
              old_max_w = std::max(old_max_w, box.hi[d] - box.lo[d]);
              const double span = slot.kbox.upper[d] - slot.kbox.lower[d];
              new_max_w = std::max(new_max_w, span);
              if (span > widest_span) {
                widest_span = span;
                widest_axis = d;
              }
            }
            if (new_max_w <= opts.min_width || depth == opts.max_depth) {
              slot.unresolved = true;
              continue;
            }
            if (ks == KrawczykStatus::kContracted && new_max_w <= 0.5 * old_max_w) {
              slot.emit_count = 1;
              for (int32_t d = 0; d < dim; ++d) {
                slot.children[0].lo[d] = slot.kbox.lower[d];
                slot.children[0].hi[d] = slot.kbox.upper[d];
              }
              continue;
            }
            const double lo_a = slot.kbox.lower[widest_axis], hi_a = slot.kbox.upper[widest_axis];
            const double mid = interval_midpoint({lo_a, hi_a});
            if (!(mid > lo_a && mid < hi_a)) {
              slot.unresolved = true;
              continue;
            }
            slot.emit_count = 2;
            for (int32_t d = 0; d < dim; ++d) {
              slot.children[0].lo[d] = slot.children[1].lo[d] = slot.kbox.lower[d];
              slot.children[0].hi[d] = slot.children[1].hi[d] = slot.kbox.upper[d];
            }
            slot.children[0].hi[widest_axis] = mid;
            slot.children[1].lo[widest_axis] = mid;
          }
          return PHX_MC_OK;
        });
    if (status != PHX_MC_OK) return status;

    std::vector<ActiveBox> next_active;
    for (const EvalSlot& slot : slots) {
      if (slot.certified) {
        raw_roots.push_back(slot.kbox);
      } else if (slot.unresolved) {
        raw_unresolved.push_back(slot.kbox);
      } else {
        for (int32_t c = 0; c < slot.emit_count; ++c) next_active.push_back(slot.children[c]);
      }
    }
    std::sort(next_active.begin(), next_active.end(), [&](const ActiveBox& a, const ActiveBox& b) {
      return box_less(dim, a.lo, a.hi, b.lo, b.hi);
    });
    if (static_cast<int64_t>(next_active.size()) > static_cast<int64_t>(opts.max_boxes)) {
      for (const ActiveBox& box : next_active) {
        KrawczykBox kb;
        kb.dim = dim;
        for (int32_t d = 0; d < dim; ++d) {
          kb.lower[d] = box.lo[d];
          kb.upper[d] = box.hi[d];
          kb.midpoint[d] = interval_midpoint({box.lo[d], box.hi[d]});
        }
        raw_unresolved.push_back(kb);
      }
      next_active.clear();
    }
    active.swap(next_active);
  }

  // Deterministic boundary-root recovery (epsilon-inflation) & certified deduplication.
  const GradualNearestScope mode;
  if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
  IntervalEvaluationWorkspace seq_ws;
  bind_interval_workspace(seq_ws, coeff_lo, coeff_hi, coeff_count);
  std::vector<KrawczykBox> final_unresolved;
  for (const KrawczykBox& ubox : raw_unresolved) {
    bool recovered = false;
    for (const double infl : {1e-9, 1e-7, 1e-5}) {
      double ilo[kMaxKrawczykDim], ihi[kMaxKrawczykDim];
      for (int32_t d = 0; d < dim; ++d) {
        const double m = interval_midpoint({ubox.lower[d], ubox.upper[d]});
        const double w = std::max(ubox.upper[d] - ubox.lower[d], infl * std::max(1.0, std::fabs(m)));
        ilo[d] = m - w;
        ihi[d] = m + w;
      }
      KrawczykBox test;
      if (step_fn(ilo, ihi, seq_ws, test) != KrawczykStatus::kUnique) continue;
      iterate_krawczyk(dim, test.lower, test.upper, 8, step_fn, seq_ws, test);
      bool inside_domain = true;
      for (int32_t d = 0; d < dim; ++d) {
        if (test.lower[d] < domain_lo[d] || test.upper[d] > domain_hi[d]) inside_domain = false;
      }
      if (inside_domain) {
        raw_roots.push_back(test);
        recovered = true;
        break;
      }
    }
    if (!recovered) final_unresolved.push_back(ubox);
  }

  auto kb_less = [&](const KrawczykBox& a, const KrawczykBox& b) {
    return box_less(dim, a.lower, a.upper, b.lower, b.upper);
  };
  std::sort(raw_roots.begin(), raw_roots.end(), kb_less);
  for (const KrawczykBox& cand : raw_roots) {
    bool merged = false;
    for (KrawczykBox& kept : roots) {
      if (!boxes_overlap(dim, kept.lower, kept.upper, cand.lower, cand.upper)) continue;
      double hlo[kMaxKrawczykDim], hhi[kMaxKrawczykDim];
      for (int32_t d = 0; d < dim; ++d) {
        const double lo_u = std::min(kept.lower[d], cand.lower[d]);
        const double hi_u = std::max(kept.upper[d], cand.upper[d]);
        const double m = interval_midpoint({lo_u, hi_u});
        const double pad = std::max(0.5 * (hi_u - lo_u), 1e-9 * std::max(1.0, std::fabs(m)));
        hlo[d] = geometry::next_down(lo_u - pad);
        hhi[d] = geometry::next_up(hi_u + pad);
      }
      KrawczykBox hbox;
      const KrawczykStatus hs = step_fn(hlo, hhi, seq_ws, hbox);
      // ||I - Y J(H)||_inf < 1 on convex H >= kept U cand proves F is injective on H,
      // so the unique roots in kept and cand must coincide.
      if (hs != KrawczykStatus::kEmpty && hbox.contraction < 1.0) {
        for (int32_t d = 0; d < dim; ++d) {
          kept.lower[d] = std::max(kept.lower[d], cand.lower[d]);
          kept.upper[d] = std::min(kept.upper[d], cand.upper[d]);
          kept.midpoint[d] = interval_midpoint({kept.lower[d], kept.upper[d]});
        }
        kept.contraction = std::min(kept.contraction, cand.contraction);
        merged = true;
        break;
      }
    }
    if (!merged) roots.push_back(cand);
  }
  std::sort(roots.begin(), roots.end(), kb_less);
  std::sort(final_unresolved.begin(), final_unresolved.end(), kb_less);
  const bool all_resolved = final_unresolved.empty();
  if (unresolved != nullptr) *unresolved = std::move(final_unresolved);
  return all_resolved ? PHX_MC_OK : PHX_MC_UNRESOLVED;
}

bool compute_ssi_tangent(const CadGeometry& geom, int32_t s1, int32_t s2, const double q[4],
                         int32_t tangent_sign, EvaluationWorkspace& ws, double point_out[3],
                         double t3_out[3], double dq_out[4]) {
  double j1[9], j2[9];
  if (!geom.jets(s1, q, 1, j1, ws) || !geom.jets(s2, q + 2, 1, j2, ws)) return false;
  for (int c = 0; c < 3; ++c) point_out[c] = 0.5 * (j1[c] + j2[c]);
  double m1[3], m2[3], n1[3], n2[3], tc[3];
  cross3(j1 + 3, j1 + 6, m1);
  cross3(j2 + 3, j2 + 6, m2);
  if (!normalize3(m1, n1) || !normalize3(m2, n2)) return false;
  cross3(n1, n2, tc);
  const double tc_len = std::sqrt(dot3(tc, tc));
  if (!(tc_len > 1e-14) || !std::isfinite(tc_len)) return false;
  const double sgn = tangent_sign >= 0 ? 1.0 : -1.0;
  for (int c = 0; c < 3; ++c) t3_out[c] = sgn * tc[c] / tc_len;

  const auto project_uv = [&](const double* jet, double uv[2]) -> bool {
    const double *su = jet + 3, *sv = jet + 6;
    const double a[4] = {dot3(su, su), dot3(su, sv), dot3(su, sv), dot3(sv, sv)};
    const double b[2] = {dot3(t3_out, su), dot3(t3_out, sv)};
    return solve_dense_linear(2, a, b, uv);
  };
  double uv1[2], uv2[2];
  if (!project_uv(j1, uv1) || !project_uv(j2, uv2)) return false;
  dq_out[0] = uv1[0], dq_out[1] = uv1[1], dq_out[2] = uv2[0], dq_out[3] = uv2[1];
  return true;
}

bool newton_polish_ssi_slice(const CadGeometry& geom, int32_t s1, int32_t s2, int32_t fixed_axis,
                             double fixed_val, double q[4], EvaluationWorkspace& ws) {
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != fixed_axis) free_axes[f++] = k;
  }
  q[fixed_axis] = fixed_val;
  for (int iter = 0; iter < 12; ++iter) {
    double j1[9], j2[9];
    if (!geom.jets(s1, q, 1, j1, ws) || !geom.jets(s2, q + 2, 1, j2, ws)) return false;
    double res[3], jac[9], dx[3];
    for (int c = 0; c < 3; ++c) {
      res[c] = j1[c] - j2[c];
      for (int f = 0; f < 3; ++f) {
        const int32_t k = free_axes[f];
        jac[3 * c + f] = (k < 2) ? j1[3 * (1 + k) + c] : -j2[3 * (1 + k - 2) + c];
      }
    }
    const double scale = std::max({1.0, std::sqrt(dot3(j1, j1)), std::sqrt(dot3(j2, j2))});
    const double r_norm = std::sqrt(dot3(res, res));
    if (!solve_dense_linear(3, jac, res, dx)) return r_norm <= 1e-11 * scale;
    bool settled = true;
    for (int f = 0; f < 3; ++f) {
      const int32_t k = free_axes[f];
      q[k] -= dx[f];
      if (!std::isfinite(q[k])) return false;
      if (std::fabs(dx[f]) >
          32.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(q[k]))) {
        settled = false;
      }
    }
    if (settled && r_norm <= 1e-10 * scale) break;
  }
  double j1[3], j2[3];
  if (!geom.jets(s1, q, 0, j1, ws) || !geom.jets(s2, q + 2, 0, j2, ws)) return false;
  return dist3(j1, j2) <= 1e-10 * std::max({1.0, std::sqrt(dot3(j1, j1)), std::sqrt(dot3(j2, j2))});
}

bool solve_surface_point_uv(const CadGeometry& geom, int32_t surf, const double target[3],
                            const double uv_init[2], double uv_out[2], EvaluationWorkspace& ws) {
  uv_out[0] = uv_init[0], uv_out[1] = uv_init[1];
  for (int iter = 0; iter < 16; ++iter) {
    double jet[9];
    if (!geom.jets(surf, uv_out, 1, jet, ws)) return false;
    const double diff[3] = {target[0] - jet[0], target[1] - jet[1], target[2] - jet[2]};
    const double *su = jet + 3, *sv = jet + 6;
    const double a[4] = {dot3(su, su), dot3(su, sv), dot3(su, sv), dot3(sv, sv)};
    const double b[2] = {dot3(diff, su), dot3(diff, sv)};
    double duv[2];
    if (!solve_dense_linear(2, a, b, duv)) return false;
    uv_out[0] += duv[0], uv_out[1] += duv[1];
    if (std::fabs(duv[0]) <= 1e-13 * std::max(1.0, std::fabs(uv_out[0])) &&
        std::fabs(duv[1]) <= 1e-13 * std::max(1.0, std::fabs(uv_out[1]))) {
      break;
    }
  }
  double p[3];
  if (!geom.jets(surf, uv_out, 0, p, ws)) return false;
  return dist3(p, target) <= 1e-10 * std::max(1.0, std::sqrt(dot3(target, target)));
}

bool certify_ssi_chart_tube(const CadGeometry& geom, int32_t s1, int32_t s2, int32_t axis,
                            const double q_a[4], const double q_b[4], EvaluationWorkspace& pt_ws,
                            IntervalEvaluationWorkspace& iv_ws, SsiChart& chart) {
  const double ax_lo = std::min(q_a[axis], q_b[axis]), ax_hi = std::max(q_a[axis], q_b[axis]);
  if (!(ax_hi > ax_lo)) return false;
  int32_t free_axes[3];
  for (int32_t k = 0, f = 0; k < 4; ++k) {
    if (k != axis) free_axes[f++] = k;
  }
  double q_mid[4];
  for (int k = 0; k < 4; ++k) q_mid[k] = 0.5 * (q_a[k] + q_b[k]);
  if (!newton_polish_ssi_slice(geom, s1, s2, axis, 0.5 * (ax_lo + ax_hi), q_mid, pt_ws)) {
    for (int k = 0; k < 4; ++k) q_mid[k] = 0.5 * (q_a[k] + q_b[k]);
  }
  double lo_f[3], hi_f[3], base_pad[3];
  for (int f = 0; f < 3; ++f) {
    const int32_t k = free_axes[f];
    lo_f[f] = std::min({q_a[k], q_b[k], q_mid[k]});
    hi_f[f] = std::max({q_a[k], q_b[k], q_mid[k]});
    const double mag = std::max(std::fabs(lo_f[f]), std::fabs(hi_f[f]));
    base_pad[f] = std::max({hi_f[f] - lo_f[f], 0.25 * (ax_hi - ax_lo), 1e-9 * (1.0 + mag)});
  }
  for (const double scale : {0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 0.015625}) {
    double trial_lo[3], trial_hi[3];
    for (int f = 0; f < 3; ++f) {
      const double pad = scale * base_pad[f];
      trial_lo[f] = geometry::next_down(lo_f[f] - pad);
      trial_hi[f] = geometry::next_up(hi_f[f] + pad);
    }
    KrawczykBox kbox;
    if (krawczyk_ssi_slice_3d(geom, s1, s2, axis, ax_lo, ax_hi, trial_lo, trial_hi, iv_ws, kbox) ==
            KrawczykStatus::kUnique &&
        kbox.contraction < 1.0) {
      chart = SsiChart{};
      chart.axis = axis;
      for (int k = 0; k < 4; ++k) chart.start[k] = q_a[k], chart.end[k] = q_b[k];
      chart.lower[axis] = ax_lo, chart.upper[axis] = ax_hi;
      for (int f = 0; f < 3; ++f) {
        chart.lower[free_axes[f]] = trial_lo[f];
        chart.upper[free_axes[f]] = trial_hi[f];
      }
      for (int i = 0; i < 9; ++i) chart.preconditioner[i] = kbox.preconditioner[i];
      chart.contraction = kbox.contraction;
      return true;
    }
  }
  return false;
}

bool inside_box_tol(const double q[4], const double lo[4], const double hi[4],
                    double tol) noexcept {
  for (int k = 0; k < 4; ++k) {
    if (q[k] < lo[k] - tol || q[k] > hi[k] + tol) return false;
  }
  return true;
}

}  // namespace

NormalCone surface_normal_cone(const CadGeometry& geom, int32_t surf_node, const double uv_lo[2],
                               const double uv_hi[2], IntervalEvaluationWorkspace& ws) {
  NormalCone cone;
  const GradualNearestScope mode;
  if (!mode.established() || uv_lo == nullptr || uv_hi == nullptr) return cone;
  double lo[9], hi[9];
  if (!eval_interval_jets_tight(geom, surf_node, uv_lo, uv_hi, 1, lo, hi, ws)) return cone;
  const IntervalVector su = {Interval{lo[3], hi[3]}, Interval{lo[4], hi[4]}, Interval{lo[5], hi[5]}};
  const IntervalVector sv = {Interval{lo[6], hi[6]}, Interval{lo[7], hi[7]}, Interval{lo[8], hi[8]}};
  const IntervalVector n = cross(su, sv);
  for (std::size_t c = 0; c < 3; ++c) {
    if (!finite(n[c])) return cone;
  }
  if (!(norm_lower(n) > 0.0)) return cone;
  const double mid[3] = {interval_midpoint(n[0]), interval_midpoint(n[1]), interval_midpoint(n[2])};
  if (!normalize3(mid, cone.axis)) return cone;
  const IntervalVector axis_iv = {point(cone.axis[0]), point(cone.axis[1]), point(cone.axis[2])};
  cone.half_angle_upper = remesh::angle_upper(axis_iv, n);
  cone.degenerate = !(cone.half_angle_upper < remesh::kPiUpper);
  return cone;
}

bool normal_cones_exclude_closed_loop(const NormalCone& c1, const NormalCone& c2) noexcept {
  const GradualNearestScope mode;
  if (!mode.established() || c1.degenerate || c2.degenerate) return false;
  if (!std::isfinite(c1.half_angle_upper) || !std::isfinite(c2.half_angle_upper) ||
      c1.half_angle_upper < 0.0 || c2.half_angle_upper < 0.0 ||
      !(c1.half_angle_upper < kHalfPiLower) || !(c2.half_angle_upper < kHalfPiLower)) {
    return false;
  }
  const double sum_upper = geometry::next_up(c1.half_angle_upper + c2.half_angle_upper);
  if (!(sum_upper < kHalfPiLower)) return false;

  const IntervalVector a1 = {point(c1.axis[0]), point(c1.axis[1]), point(c1.axis[2])};
  const IntervalVector a2 = {point(c2.axis[0]), point(c2.axis[1]), point(c2.axis[2])};
  for (std::size_t c = 0; c < 3; ++c) {
    if (!finite(a1[c]) || !finite(a2[c])) return false;
  }
  // min(theta, pi - theta) = arcsin(|a1 x a2| / (|a1| |a2|)).
  const double cross_lo = norm_lower(cross(a1, a2));
  const double n1_hi = norm_upper(a1), n2_hi = norm_upper(a2);
  if (!(cross_lo > 0.0) || !(n1_hi > 0.0) || !(n2_hi > 0.0)) return false;
  const double denom_hi = geometry::next_up(n1_hi * n2_hi);
  if (!(denom_hi > 0.0) || !std::isfinite(denom_hi)) return false;
  const double ratio_lo = std::min(geometry::next_down(cross_lo / denom_hi), 1.0);
  if (!(ratio_lo > 0.0)) return false;
  return sum_upper < remesh::asin_lower(ratio_lo);
}

bool surface_box_aabb(const CadGeometry& geom, int32_t surf_node, const double uv_lo[2],
                      const double uv_hi[2], IntervalEvaluationWorkspace& ws, double aabb_lo[3],
                      double aabb_hi[3]) {
  const GradualNearestScope mode;
  if (!mode.established() || uv_lo == nullptr || uv_hi == nullptr || aabb_lo == nullptr ||
      aabb_hi == nullptr) {
    return false;
  }
  double lo[3], hi[3];
  if (!eval_interval_jets_tight(geom, surf_node, uv_lo, uv_hi, 0, lo, hi, ws)) return false;
  for (int c = 0; c < 3; ++c) {
    if (!finite(Interval{lo[c], hi[c]})) return false;
    aabb_lo[c] = lo[c];
    aabb_hi[c] = hi[c];
  }
  return true;
}

int32_t isolate_trim_curve_roots(const CadGeometry& geom, int32_t pcurve1, double t1_lo,
                                 double t1_hi, int32_t pcurve2, double t2_lo, double t2_hi,
                                 const double* periodic_shift, const double* coeff_lo,
                                 const double* coeff_hi, int64_t coeff_count,
                                 const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                 std::vector<KrawczykBox>* unresolved) {
  const double dom_lo[2] = {t1_lo, t2_lo}, dom_hi[2] = {t1_hi, t2_hi};
  const double shift[2] = {periodic_shift != nullptr ? periodic_shift[0] : 0.0,
                           periodic_shift != nullptr ? periodic_shift[1] : 0.0};
  const double* shift_ptr = periodic_shift != nullptr ? shift : nullptr;
  auto step_fn = [&](const double* lo, const double* hi, IntervalEvaluationWorkspace& ws,
                     KrawczykBox& out) {
    return krawczyk_trim_curves_2d(geom, pcurve1, pcurve2, lo, hi, shift_ptr, ws, out);
  };
  return isolate_roots_nd(2, dom_lo, dom_hi, coeff_lo, coeff_hi, coeff_count, opts, step_fn, roots,
                          unresolved);
}

int32_t isolate_curve_surface_roots(const CadGeometry& geom, int32_t curve_node, double t_lo,
                                    double t_hi, int32_t surf_node, const double uv_lo[2],
                                    const double uv_hi[2], const double* coeff_lo,
                                    const double* coeff_hi, int64_t coeff_count,
                                    const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                    std::vector<KrawczykBox>* unresolved) {
  if (uv_lo == nullptr || uv_hi == nullptr) return PHX_MC_INVALID_ARGUMENT;
  const double dom_lo[3] = {t_lo, uv_lo[0], uv_lo[1]}, dom_hi[3] = {t_hi, uv_hi[0], uv_hi[1]};
  auto step_fn = [&](const double* lo, const double* hi, IntervalEvaluationWorkspace& ws,
                     KrawczykBox& out) {
    return krawczyk_curve_surface_3d(geom, curve_node, surf_node, lo, hi, ws, out);
  };
  return isolate_roots_nd(3, dom_lo, dom_hi, coeff_lo, coeff_hi, coeff_count, opts, step_fn, roots,
                          unresolved);
}

int32_t isolate_triple_surface_roots(const CadGeometry& geom, int32_t surf1, const double uv1_lo[2],
                                     const double uv1_hi[2], int32_t surf2, const double uv2_lo[2],
                                     const double uv2_hi[2], int32_t surf3, const double uv3_lo[2],
                                     const double uv3_hi[2], const double* coeff_lo,
                                     const double* coeff_hi, int64_t coeff_count,
                                     const SubdivideOptions& opts, std::vector<KrawczykBox>& roots,
                                     std::vector<KrawczykBox>* unresolved) {
  if (uv1_lo == nullptr || uv1_hi == nullptr || uv2_lo == nullptr || uv2_hi == nullptr ||
      uv3_lo == nullptr || uv3_hi == nullptr) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const double dom_lo[6] = {uv1_lo[0], uv1_lo[1], uv2_lo[0], uv2_lo[1], uv3_lo[0], uv3_lo[1]};
  const double dom_hi[6] = {uv1_hi[0], uv1_hi[1], uv2_hi[0], uv2_hi[1], uv3_hi[0], uv3_hi[1]};
  auto step_fn = [&](const double* lo, const double* hi, IntervalEvaluationWorkspace& ws,
                     KrawczykBox& out) {
    return krawczyk_triple_surface_6d(geom, surf1, surf2, surf3, lo, hi, ws, out);
  };
  return isolate_roots_nd(6, dom_lo, dom_hi, coeff_lo, coeff_hi, coeff_count, opts, step_fn, roots,
                          unresolved);
}

int32_t subdivide_ssi_boxes(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                            const double b1_hi[2], int32_t s2, const double b2_lo[2],
                            const double b2_hi[2], const double* coeff_lo, const double* coeff_hi,
                            int64_t coeff_count, const SubdivideOptions& opts,
                            std::vector<SsiBoxPair>& candidate_boxes,
                            std::vector<SsiBoxPair>* loop_free_boxes) {
  candidate_boxes.clear();
  if (loop_free_boxes != nullptr) loop_free_boxes->clear();
  if (!validate_options(opts) || b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr ||
      b2_hi == nullptr || coeff_lo == nullptr || coeff_hi == nullptr || coeff_count < 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  SsiBoxPair root;
  root.lo[0] = b1_lo[0], root.lo[1] = b1_lo[1], root.lo[2] = b2_lo[0], root.lo[3] = b2_lo[1];
  root.hi[0] = b1_hi[0], root.hi[1] = b1_hi[1], root.hi[2] = b2_hi[0], root.hi[3] = b2_hi[1];
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(root.lo[k]) || !std::isfinite(root.hi[k]) || !(root.lo[k] <= root.hi[k])) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }

  std::vector<SsiBoxPair> active{root};
  const uint32_t workers = std::max<uint32_t>(1u, opts.parallelism);
  auto pair_less = [](const SsiBoxPair& a, const SsiBoxPair& b) {
    return box_less(4, a.lo, a.hi, b.lo, b.hi);
  };

  struct SsiSlot {
    SsiBoxPair children[2]{};
    int32_t child_count = 0;
    bool pruned = false, loop_free = false, leaf_candidate = false;
  };

  for (int32_t depth = 0; depth <= opts.max_depth && !active.empty(); ++depth) {
    std::vector<SsiSlot> slots(active.size());
    const std::size_t chunk_size = std::max<std::size_t>(1, active.size() / (workers * 4u + 1u));
    const int32_t status = parallel_for(
        active.size(), ParallelRequest{chunk_size, workers},
        [&](std::size_t begin, std::size_t end, ChunkContext&) -> int32_t {
          const GradualNearestScope mode;
          if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
          IntervalEvaluationWorkspace ws;
          bind_interval_workspace(ws, coeff_lo, coeff_hi, coeff_count);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const SsiBoxPair& pair = active[idx];
            SsiSlot& slot = slots[idx];
            double a1_lo[3], a1_hi[3], a2_lo[3], a2_hi[3];
            if (surface_box_aabb(geom, s1, pair.lo, pair.hi, ws, a1_lo, a1_hi) &&
                surface_box_aabb(geom, s2, pair.lo + 2, pair.hi + 2, ws, a2_lo, a2_hi) &&
                aabb_disjoint(a1_lo, a1_hi, a2_lo, a2_hi)) {
              slot.pruned = true;
              continue;
            }
            const NormalCone c1 = surface_normal_cone(geom, s1, pair.lo, pair.hi, ws);
            const NormalCone c2 = surface_normal_cone(geom, s2, pair.lo + 2, pair.hi + 2, ws);
            if (normal_cones_exclude_closed_loop(c1, c2)) {
              slot.loop_free = true;
              continue;
            }
            const double w0 = pair.hi[0] - pair.lo[0], w1 = pair.hi[1] - pair.lo[1];
            const double w2 = pair.hi[2] - pair.lo[2], w3 = pair.hi[3] - pair.lo[3];
            const double s1_max = std::max(w0, w1), s2_max = std::max(w2, w3);
            if (std::max(s1_max, s2_max) <= opts.min_width || depth == opts.max_depth) {
              slot.leaf_candidate = true;
              continue;
            }
            bool split_s1 = (c1.degenerate != c2.degenerate)
                                ? c1.degenerate
                                : (c1.half_angle_upper != c2.half_angle_upper
                                       ? c1.half_angle_upper > c2.half_angle_upper
                                       : s1_max >= s2_max);
            if (split_s1 && !(s1_max > opts.min_width)) split_s1 = false;
            if (!split_s1 && !(s2_max > opts.min_width)) split_s1 = true;
            const int32_t axis = split_s1 ? (w0 >= w1 ? 0 : 1) : (w2 >= w3 ? 2 : 3);
            const double mid = interval_midpoint({pair.lo[axis], pair.hi[axis]});
            if (!(mid > pair.lo[axis] && mid < pair.hi[axis])) {
              slot.leaf_candidate = true;
              continue;
            }
            slot.child_count = 2;
            slot.children[0] = slot.children[1] = pair;
            slot.children[0].hi[axis] = slot.children[1].lo[axis] = mid;
            slot.children[0].depth = slot.children[1].depth = depth + 1;
          }
          return PHX_MC_OK;
        });
    if (status != PHX_MC_OK) return status;

    std::vector<SsiBoxPair> next_active;
    for (std::size_t idx = 0; idx < slots.size(); ++idx) {
      const SsiSlot& slot = slots[idx];
      if (slot.pruned) continue;
      if (slot.loop_free) {
        if (loop_free_boxes != nullptr) {
          SsiBoxPair lf = active[idx];
          lf.loop_free = lf.tangent_excluded = true;
          loop_free_boxes->push_back(lf);
        }
      } else if (slot.leaf_candidate) {
        candidate_boxes.push_back(active[idx]);
      } else {
        for (int32_t c = 0; c < slot.child_count; ++c) next_active.push_back(slot.children[c]);
      }
    }
    std::sort(next_active.begin(), next_active.end(), pair_less);
    if (static_cast<int64_t>(next_active.size()) > static_cast<int64_t>(opts.max_boxes)) {
      for (const SsiBoxPair& pair : next_active) candidate_boxes.push_back(pair);
      next_active.clear();
    }
    active.swap(next_active);
  }

  std::sort(candidate_boxes.begin(), candidate_boxes.end(), pair_less);
  if (loop_free_boxes != nullptr) std::sort(loop_free_boxes->begin(), loop_free_boxes->end(), pair_less);
  return PHX_MC_OK;
}

int32_t march_ssi_branch(const CadGeometry& geom, int32_t s1, const double b1_lo[2],
                         const double b1_hi[2], int32_t s2, const double b2_lo[2],
                         const double b2_hi[2], const double* coeff_lo, const double* coeff_hi,
                         int64_t coeff_count, const double q_start[4], int32_t tangent_sign,
                         double step_size, int32_t max_steps, SsiBranch& out) {
  out = SsiBranch{};
  const GradualNearestScope mode;
  if (!mode.established()) return PHX_MC_INTERNAL_ERROR;
  if (b1_lo == nullptr || b1_hi == nullptr || b2_lo == nullptr || b2_hi == nullptr ||
      coeff_lo == nullptr || coeff_hi == nullptr || coeff_count < 0 || q_start == nullptr ||
      tangent_sign == 0 || !(step_size > 0.0) || !std::isfinite(step_size) || max_steps <= 0) {
    return PHX_MC_INVALID_ARGUMENT;
  }
  const double blo[4] = {b1_lo[0], b1_lo[1], b2_lo[0], b2_lo[1]};
  const double bhi[4] = {b1_hi[0], b1_hi[1], b2_hi[0], b2_hi[1]};
  for (int k = 0; k < 4; ++k) {
    if (!std::isfinite(blo[k]) || !std::isfinite(bhi[k]) || !(blo[k] <= bhi[k]) ||
        !std::isfinite(q_start[k])) {
      return PHX_MC_INVALID_ARGUMENT;
    }
  }
  if (!inside_box_tol(q_start, blo, bhi, 1e-8)) return PHX_MC_INVALID_ARGUMENT;

  EvaluationWorkspace pt_ws;
  IntervalEvaluationWorkspace iv_ws;
  bind_interval_workspace(iv_ws, coeff_lo, coeff_hi, coeff_count);

  double q_curr[4];
  for (int k = 0; k < 4; ++k) q_curr[k] = std::clamp(q_start[k], blo[k], bhi[k]);

  double p_start[3], t3_start[3], dq_init[4];
  if (!compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_start, t3_start, dq_init)) {
    return PHX_MC_UNRESOLVED;
  }
  double p1_0[3], p2_0[3];
  if (!geom.jets(s1, q_curr, 0, p1_0, pt_ws) || !geom.jets(s2, q_curr + 2, 0, p2_0, pt_ws)) {
    return PHX_MC_UNRESOLVED;
  }
  if (dist3(p1_0, p2_0) > 1e-13 * std::max(1.0, std::sqrt(dot3(p1_0, p1_0)))) {
    int32_t init_axis = 0;
    for (int32_t k = 1; k < 4; ++k) {
      if (std::fabs(dq_init[k]) > std::fabs(dq_init[init_axis])) init_axis = k;
    }
    if (!newton_polish_ssi_slice(geom, s1, s2, init_axis, q_curr[init_axis], q_curr, pt_ws) ||
        !compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_start, t3_start,
                             dq_init)) {
      return PHX_MC_UNRESOLVED;
    }
  }

  const double start_scale = std::max(1.0, std::sqrt(dot3(p_start, p_start)));
  double arc_traveled = 0.0, h = step_size;

  auto try_close_loop = [&](const double from_q[4], const double hint_q[4],
                            const double t3_curr[3]) -> bool {
    double q_close[4];
    if (!solve_surface_point_uv(geom, s1, p_start, hint_q, q_close, pt_ws) ||
        !solve_surface_point_uv(geom, s2, p_start, hint_q + 2, q_close + 2, pt_ws) ||
        !inside_box_tol(q_close, blo, bhi, 1e-7)) {
      return false;
    }
    for (int k = 0; k < 4; ++k) q_close[k] = std::clamp(q_close[k], blo[k], bhi[k]);
    int32_t close_axis = 0;
    double max_delta = -1.0;
    for (int32_t k = 0; k < 4; ++k) {
      if (std::fabs(q_close[k] - from_q[k]) > max_delta) {
        max_delta = std::fabs(q_close[k] - from_q[k]);
        close_axis = k;
      }
    }
    if (!(max_delta > 0.0) ||
        !newton_polish_ssi_slice(geom, s1, s2, close_axis, q_close[close_axis], q_close, pt_ws)) {
      return false;
    }
    double p_c[3], t3_c[3], dq_c[4];
    if (!compute_ssi_tangent(geom, s1, s2, q_close, tangent_sign, pt_ws, p_c, t3_c, dq_c) ||
        dist3(p_c, p_start) > 1e-8 * start_scale || dot3(t3_c, t3_curr) <= 0.0) {
      return false;
    }
    SsiChart close_chart;
    if (!certify_ssi_chart_tube(geom, s1, s2, close_axis, from_q, q_close, pt_ws, iv_ws,
                                close_chart)) {
      return false;
    }
    out.charts.push_back(close_chart);
    out.closed = out.complete = true;
    return true;
  };

  for (int32_t step = 0; step < max_steps; ++step) {
    double p_curr[3], t3[3], dq[4];
    if (!compute_ssi_tangent(geom, s1, s2, q_curr, tangent_sign, pt_ws, p_curr, t3, dq)) {
      return PHX_MC_UNRESOLVED;
    }
    int32_t axis = 0;
    for (int32_t k = 1; k < 4; ++k) {
      if (std::fabs(dq[k]) > std::fabs(dq[axis])) axis = k;
    }
    const bool eligible_to_close = out.charts.size() >= 3 && arc_traveled > 2.0 * step_size;
    if (eligible_to_close) {
      const double diff[3] = {p_curr[0] - p_start[0], p_curr[1] - p_start[1],
                              p_curr[2] - p_start[2]};
      const double proj = dot3(diff, t3_start);
      if (dist3(p_curr, p_start) <= 1.25 * h && proj < 0.0 && dot3(t3, t3_start) > 0.5) {
        double hint[4];
        for (int k = 0; k < 4; ++k) hint[k] = q_curr[k] + (-proj) * dq[k];
        if (try_close_loop(q_curr, hint, t3)) return PHX_MC_OK;
      }
    }

    bool stepped = false;
    double trial_h = h;
    for (int sub = 0; sub < 16; ++sub) {
      double q_pred[4];
      for (int k = 0; k < 4; ++k) q_pred[k] = q_curr[k] + trial_h * dq[k];

      double hit_alpha = 2.0, hit_bound = 0.0;
      int32_t hit_axis = -1;
      for (int32_t k = 0; k < 4; ++k) {
        const double delta = q_pred[k] - q_curr[k];
        if (delta < 0.0 && q_pred[k] < blo[k]) {
          const double alpha = (blo[k] - q_curr[k]) / delta;
          if (alpha > 1e-12 && alpha < hit_alpha) hit_alpha = alpha, hit_axis = k, hit_bound = blo[k];
        } else if (delta > 0.0 && q_pred[k] > bhi[k]) {
          const double alpha = (bhi[k] - q_curr[k]) / delta;
          if (alpha > 1e-12 && alpha < hit_alpha) hit_alpha = alpha, hit_axis = k, hit_bound = bhi[k];
        }
      }

      if (hit_axis >= 0 && hit_alpha <= 1.0) {
        double q_bdry[4];
        for (int k = 0; k < 4; ++k) q_bdry[k] = q_curr[k] + hit_alpha * (q_pred[k] - q_curr[k]);
        q_bdry[hit_axis] = hit_bound;
        if (newton_polish_ssi_slice(geom, s1, s2, hit_axis, hit_bound, q_bdry, pt_ws) &&
            inside_box_tol(q_bdry, blo, bhi, 1e-8)) {
          for (int k = 0; k < 4; ++k) q_bdry[k] = std::clamp(q_bdry[k], blo[k], bhi[k]);
          double p_b[3], t3_b[3], dq_b[4];
          SsiChart term_chart;
          if (compute_ssi_tangent(geom, s1, s2, q_bdry, tangent_sign, pt_ws, p_b, t3_b, dq_b) &&
              dot3(t3_b, t3) > 0.5 &&
              certify_ssi_chart_tube(geom, s1, s2, hit_axis, q_curr, q_bdry, pt_ws, iv_ws,
                                     term_chart)) {
            out.charts.push_back(term_chart);
            if (eligible_to_close && dist3(p_b, p_start) <= 1e-8 * start_scale &&
                dot3(t3_b, t3_start) > 0.5) {
              out.closed = true;
            }
            out.complete = true;
            return PHX_MC_OK;
          }
        }
        trial_h *= 0.5;
        continue;
      }

      double q_next[4];
      for (int k = 0; k < 4; ++k) q_next[k] = q_pred[k];
      double p_next[3], t3_next[3], dq_next[4];
      if (!newton_polish_ssi_slice(geom, s1, s2, axis, q_pred[axis], q_next, pt_ws) ||
          !inside_box_tol(q_next, blo, bhi, 0.0) ||
          !compute_ssi_tangent(geom, s1, s2, q_next, tangent_sign, pt_ws, p_next, t3_next,
                               dq_next) ||
          dot3(t3_next, t3) <= 0.5) {
        trial_h *= 0.5;
        continue;
      }
      if (eligible_to_close) {
        const double d_curr[3] = {p_curr[0] - p_start[0], p_curr[1] - p_start[1],
                                  p_curr[2] - p_start[2]};
        const double d_next[3] = {p_next[0] - p_start[0], p_next[1] - p_start[1],
                                  p_next[2] - p_start[2]};
        if (dot3(d_curr, t3_start) < 0.0 && dot3(d_next, t3_start) >= 0.0 &&
            std::min(dist3(p_curr, p_start), dist3(p_next, p_start)) <= 2.0 * step_size &&
            dot3(t3_next, t3_start) > 0.5) {
          if (try_close_loop(q_curr, q_next, t3)) return PHX_MC_OK;
          trial_h *= 0.5;
          continue;
        }
      }

      SsiChart chart;
      if (certify_ssi_chart_tube(geom, s1, s2, axis, q_curr, q_next, pt_ws, iv_ws, chart)) {
        out.charts.push_back(chart);
        arc_traveled += dist3(p_curr, p_next);
        for (int k = 0; k < 4; ++k) q_curr[k] = q_next[k];
        h = std::min(step_size, trial_h * 1.5);
        stepped = true;
        break;
      }
      trial_h *= 0.5;
    }
    if (!stepped) return PHX_MC_UNRESOLVED;
  }
  return PHX_MC_UNRESOLVED;
}

}  // namespace phx::mc::cad
