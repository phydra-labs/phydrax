//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sub-Slice 6.2: Exact presorted O(N*F*log N), single-pass O(N+B) histogram,
// and JAX-Threefry-matched random CART & Newton-GBDT tree builder.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/threefry.hpp"
#include "phx_domain_cpu.h"

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::guarded;
using phx::compute::random_bits32;
using phx::compute::split_at;
using phx::compute::ThreefryKey;
using phx::compute::uniform_f32;
using phx::compute::uniform_f64;

struct NodeAccumulator {
  double weight_sum = 0.0;
  double sq_sum = 0.0;
  int64_t count = 0;
  std::vector<double> sum_r;
  std::vector<double> sum_i;
  std::vector<double> hess;

  void init(std::size_t n_outputs, bool is_newton, bool is_complex) {
    weight_sum = 0.0;
    sq_sum = 0.0;
    count = 0;
    sum_r.assign(n_outputs, 0.0);
    if (is_complex) {
      sum_i.assign(n_outputs, 0.0);
    } else {
      sum_i.clear();
    }
    if (is_newton) {
      hess.assign(n_outputs, 0.0);
    } else {
      hess.clear();
    }
  }

  void reset() {
    weight_sum = 0.0;
    sq_sum = 0.0;
    count = 0;
    std::fill(sum_r.begin(), sum_r.end(), 0.0);
    std::fill(sum_i.begin(), sum_i.end(), 0.0);
    std::fill(hess.begin(), hess.end(), 0.0);
  }

  void add_from(const NodeAccumulator& other) {
    weight_sum += other.weight_sum;
    sq_sum += other.sq_sum;
    count += other.count;
    for (std::size_t c = 0; c < sum_r.size(); ++c) {
      sum_r[c] += other.sum_r[c];
    }
    for (std::size_t c = 0; c < sum_i.size(); ++c) {
      sum_i[c] += other.sum_i[c];
    }
    for (std::size_t c = 0; c < hess.size(); ++c) {
      hess[c] += other.hess[c];
    }
  }
};

struct EvaluatedStats {
  std::vector<double> val_r;
  std::vector<double> val_i;
  double metric = 0.0;
  double cover = 0.0;
  int64_t count = 0;
};

struct SplitSpec {
  double gain = -std::numeric_limits<double>::infinity();
  double threshold = 0.0;
  int32_t feature = -1;
  uint8_t default_left = 0;
  int8_t split_kind = 0;
  std::vector<double> left_val_r;
  std::vector<double> right_val_r;
};

struct QueueItem {
  int32_t node = 0;
  int32_t depth = 0;
  double lower_bound = -std::numeric_limits<double>::infinity();
  double upper_bound = std::numeric_limits<double>::infinity();
  std::vector<int32_t> samples;
  std::vector<std::vector<int32_t>> feat_sorted;
  std::vector<int32_t> used_features;
};

double midpoint_value(double lo, double hi, bool f32) noexcept {
  if (f32) {
    const float lo32 = static_cast<float>(lo);
    const float hi32 = static_cast<float>(hi);
    const float diff = hi32 - lo32;
    if (std::isfinite(diff)) {
      return static_cast<double>(lo32 + diff * 0.5f);
    }
    return static_cast<double>(0.5f * lo32 + 0.5f * hi32);
  }
  const double diff = hi - lo;
  if (std::isfinite(diff)) {
    return lo + diff * 0.5;
  }
  return 0.5 * lo + 0.5 * hi;
}

std::vector<int32_t> jax_permutation(ThreefryKey key, int32_t n) {
  std::vector<int32_t> perm(static_cast<std::size_t>(n));
  std::iota(perm.begin(), perm.end(), 0);
  if (n <= 1) return perm;
  constexpr double kLogU32Max = 22.180709777685426;  // std::log(4294967295.0)
  const int rounds =
      static_cast<int>(std::ceil(3.0 * std::log(static_cast<double>(n)) / kLogU32Max));
  std::vector<std::pair<uint32_t, int32_t>> pairs(static_cast<std::size_t>(n));
  for (int r = 0; r < rounds; ++r) {
    const ThreefryKey next_key = split_at(key, 0u);
    const ThreefryKey sub_key = split_at(key, 1u);
    key = next_key;
    for (int32_t i = 0; i < n; ++i) {
      pairs[static_cast<std::size_t>(i)] = {
          random_bits32(sub_key, static_cast<uint64_t>(i)),
          perm[static_cast<std::size_t>(i)],
      };
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const auto& a, const auto& b) { return a.first < b.first; });
    for (int32_t i = 0; i < n; ++i) {
      perm[static_cast<std::size_t>(i)] = pairs[static_cast<std::size_t>(i)].second;
    }
  }
  return perm;
}

bool interaction_allowed(int32_t feature, const std::vector<int32_t>& used, int32_t num_groups,
                         const int32_t* offsets, const int32_t* group_features) {
  if (num_groups <= 0) return true;
  for (int32_t g = 0; g < num_groups; ++g) {
    const int32_t begin = offsets[g];
    const int32_t end = offsets[g + 1];
    auto in_group = [&](int32_t f) {
      for (int32_t k = begin; k < end; ++k) {
        if (group_features[k] == f) return true;
      }
      return false;
    };
    if (!in_group(feature)) continue;
    bool all_ok = true;
    for (int32_t u : used) {
      if (!in_group(u)) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) return true;
  }
  return false;
}

void add_sample_cart(NodeAccumulator& acc, int32_t idx, std::size_t n_outputs, bool is_complex,
                     const double* y_r, const double* y_i, const double* w,
                     const std::vector<double>& ref_r, const std::vector<double>& ref_i) {
  const double wi = w[idx];
  if (wi > 0.0) {
    acc.count += 1;
  }
  acc.weight_sum += wi;
  const std::size_t base = static_cast<std::size_t>(idx) * n_outputs;
  double sq = 0.0;
  for (std::size_t c = 0; c < n_outputs; ++c) {
    const double dr = y_r[base + c] - ref_r[c];
    acc.sum_r[c] += wi * dr;
    sq += dr * dr;
    if (is_complex) {
      const double di = y_i[base + c] - ref_i[c];
      acc.sum_i[c] += wi * di;
      sq += di * di;
    }
  }
  acc.sq_sum += wi * sq;
}

void add_sample_newton(NodeAccumulator& acc, int32_t idx, std::size_t n_outputs, bool is_complex,
                       const double* g_r, const double* g_i, const double* h) {
  const std::size_t base = static_cast<std::size_t>(idx) * n_outputs;
  double h_row_sum = 0.0;
  for (std::size_t c = 0; c < n_outputs; ++c) {
    acc.sum_r[c] += g_r[base + c];
    if (is_complex) {
      acc.sum_i[c] += g_i[base + c];
    }
    const double hc = h[base + c];
    acc.hess[c] += hc;
    h_row_sum += hc;
  }
  if (h_row_sum > 0.0) {
    acc.count += 1;
  }
}

void eval_cart_from_acc(const NodeAccumulator& acc, std::size_t n_outputs, bool is_complex,
                        double tiny, const std::vector<double>& ref_r,
                        const std::vector<double>& ref_i, EvaluatedStats& out) {
  out.val_r.resize(n_outputs);
  if (is_complex) out.val_i.resize(n_outputs);
  const double cover = (acc.count > 0 && acc.weight_sum > 0.0) ? acc.weight_sum : 0.0;
  const double safe_cover = std::max(cover, tiny);
  double dot = 0.0;
  double norm_sq = 0.0;
  for (std::size_t c = 0; c < n_outputs; ++c) {
    const double dr = (cover > 0.0) ? (acc.sum_r[c] / safe_cover) : 0.0;
    out.val_r[c] = (cover > 0.0) ? (ref_r[c] + dr) : 0.0;
    dot += dr * acc.sum_r[c];
    norm_sq += dr * dr;
    if (is_complex) {
      const double di = (cover > 0.0) ? (acc.sum_i[c] / safe_cover) : 0.0;
      out.val_i[c] = (cover > 0.0) ? (ref_i[c] + di) : 0.0;
      dot += di * acc.sum_i[c];
      norm_sq += di * di;
    }
  }
  double loss = 0.0;
  if (cover > 0.0) {
    loss = acc.sq_sum - 2.0 * dot + cover * norm_sq;
    if (loss < 0.0) loss = 0.0;
  }
  out.metric = loss;
  out.cover = cover;
  out.count = acc.count;
}

void eval_newton_from_acc(const NodeAccumulator& acc, std::size_t n_outputs, bool is_complex,
                          double tiny, double l2, double l1, bool has_max_delta,
                          double max_delta_step, EvaluatedStats& out) {
  out.val_r.resize(n_outputs);
  if (is_complex) out.val_i.resize(n_outputs);
  double score = 0.0;
  double cover = 0.0;
  for (std::size_t c = 0; c < n_outputs; ++c) {
    const double gr = acc.sum_r[c];
    const double gi = is_complex ? acc.sum_i[c] : 0.0;
    const double mag = is_complex ? std::hypot(gr, gi) : std::abs(gr);
    const double shrink = (mag > 0.0) ? std::max(mag - l1, 0.0) / std::max(mag, 1.0e-30) : 0.0;
    const double sgr = gr * shrink;
    const double sgi = gi * shrink;
    const double safe = std::max(acc.hess[c] + l2, tiny);
    double vr = -sgr / safe;
    double vi = -sgi / safe;
    if (has_max_delta) {
      const double vmag = is_complex ? std::hypot(vr, vi) : std::abs(vr);
      const double vscale = std::min(1.0, max_delta_step / std::max(vmag, 1.0e-30));
      vr *= vscale;
      vi *= vscale;
    }
    out.val_r[c] = vr;
    if (is_complex) out.val_i[c] = vi;
    score += 0.5 * (sgr * sgr + sgi * sgi) / safe;
    cover += acc.hess[c];
  }
  out.metric = score;
  out.cover = cover;
  out.count = acc.count;
}

NodeAccumulator subtract_acc(const NodeAccumulator& total, const NodeAccumulator& part) {
  NodeAccumulator diff;
  diff.weight_sum = total.weight_sum - part.weight_sum;
  diff.sq_sum = total.sq_sum - part.sq_sum;
  diff.count = total.count - part.count;
  diff.sum_r.resize(total.sum_r.size());
  for (std::size_t c = 0; c < total.sum_r.size(); ++c) {
    diff.sum_r[c] = total.sum_r[c] - part.sum_r[c];
  }
  diff.sum_i.resize(total.sum_i.size());
  for (std::size_t c = 0; c < total.sum_i.size(); ++c) {
    diff.sum_i[c] = total.sum_i[c] - part.sum_i[c];
  }
  diff.hess.resize(total.hess.size());
  for (std::size_t c = 0; c < total.hess.size(); ++c) {
    diff.hess[c] = total.hess[c] - part.hess[c];
  }
  return diff;
}

NodeAccumulator add_acc(const NodeAccumulator& a, const NodeAccumulator& b) {
  NodeAccumulator res = a;
  res.add_from(b);
  return res;
}

int32_t build_tree_impl(const phx_ml_tree_params* p, const double* x, const double* target_real,
                        const double* target_imag, const double* weight_or_hess,
                        const uint8_t* root_mask, const int8_t* feature_kinds,
                        const int8_t* monotonic_constraints, const int32_t* interaction_offsets,
                        const int32_t* interaction_features, const phx_ml_tree_outputs* out) {
  if (p == nullptr || out == nullptr || feature_kinds == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (out->feature_index == nullptr || out->threshold == nullptr || out->left_child == nullptr ||
      out->right_child == nullptr || out->default_left == nullptr || out->split_kind == nullptr ||
      out->category_values == nullptr || out->category_mask == nullptr ||
      out->leaf_value_real == nullptr || out->node_mask == nullptr || out->leaf_mask == nullptr ||
      out->node_gain == nullptr || out->node_cover == nullptr ||
      out->capacity_exhausted == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (p->n_samples < 0 || p->n_features <= 0 || p->n_outputs <= 0 || p->node_capacity <= 0 ||
      p->max_depth < 0 || p->min_samples_split < 2 || p->min_samples_leaf < 1 || p->max_bins < 2 ||
      p->max_categories < 1 || p->selected_feature_count <= 0 ||
      p->selected_feature_count > p->n_features || p->num_interaction_groups < 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (p->n_samples > std::numeric_limits<int32_t>::max() ||
      p->n_features > std::numeric_limits<int32_t>::max()) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (p->split_search < PHX_ML_SPLIT_EXACT || p->split_search > PHX_ML_SPLIT_RANDOM) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!std::isfinite(p->min_weight_leaf) || p->min_weight_leaf < 0.0 ||
      !std::isfinite(p->min_gain) || !std::isfinite(p->l2_regularization) ||
      p->l2_regularization < 0.0 || !std::isfinite(p->l1_regularization) ||
      p->l1_regularization < 0.0 || !std::isfinite(p->gamma) || p->gamma < 0.0 ||
      (p->has_max_delta_step != 0 &&
       (!std::isfinite(p->max_delta_step) || p->max_delta_step <= 0.0))) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (p->has_key == 0 &&
      (p->split_search == PHX_ML_SPLIT_RANDOM || p->selected_feature_count < p->n_features)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  const bool is_newton = p->is_newton != 0;
  const bool is_complex = p->is_complex != 0;
  if (p->n_samples > 0 && (x == nullptr || target_real == nullptr || weight_or_hess == nullptr ||
                           root_mask == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (is_complex &&
      ((p->n_samples > 0 && target_imag == nullptr) || out->leaf_value_imag == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (p->num_interaction_groups > 0) {
    if (interaction_offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (interaction_offsets[0] < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t g = 0; g < p->num_interaction_groups; ++g) {
      if (interaction_offsets[g + 1] < interaction_offsets[g]) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
    }
    const int32_t total_inter = interaction_offsets[p->num_interaction_groups];
    if (total_inter > 0 && interaction_features == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    for (int32_t k = interaction_offsets[0]; k < total_inter; ++k) {
      if (interaction_features[k] < 0 ||
          static_cast<int64_t>(interaction_features[k]) >= p->n_features) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
    }
  }
  if (!addressable(p->n_samples, p->n_features, sizeof(double)) ||
      !addressable(p->n_samples, p->n_outputs, sizeof(double)) ||
      !addressable(p->node_capacity, p->n_outputs, sizeof(double)) ||
      !addressable(p->node_capacity, p->max_categories, sizeof(double))) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  const std::size_t n_samples = static_cast<std::size_t>(p->n_samples);
  const std::size_t n_features = static_cast<std::size_t>(p->n_features);
  const std::size_t n_outputs = static_cast<std::size_t>(p->n_outputs);
  const std::size_t node_cap = static_cast<std::size_t>(p->node_capacity);
  const std::size_t cat_cap = static_cast<std::size_t>(p->max_categories);
  std::size_t dummy = 0;
  if (!checked_mul_size(n_samples, n_features, dummy)) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  // Initialize outputs to empty tree state.
  std::fill(out->feature_index, out->feature_index + node_cap, -1);
  std::fill(out->threshold, out->threshold + node_cap, 0.0);
  std::fill(out->left_child, out->left_child + node_cap, -1);
  std::fill(out->right_child, out->right_child + node_cap, -1);
  std::fill(out->default_left, out->default_left + node_cap, uint8_t{0});
  std::fill(out->split_kind, out->split_kind + node_cap, int8_t{0});
  std::fill(out->category_values, out->category_values + node_cap * cat_cap, 0.0);
  std::fill(out->category_mask, out->category_mask + node_cap * cat_cap, uint8_t{0});
  std::fill(out->leaf_value_real, out->leaf_value_real + node_cap * n_outputs, 0.0);
  if (is_complex) {
    std::fill(out->leaf_value_imag, out->leaf_value_imag + node_cap * n_outputs, 0.0);
  }
  std::fill(out->node_mask, out->node_mask + node_cap, uint8_t{0});
  std::fill(out->leaf_mask, out->leaf_mask + node_cap, uint8_t{0});
  std::fill(out->node_gain, out->node_gain + node_cap, 0.0);
  std::fill(out->node_cover, out->node_cover + node_cap, 0.0);
  *out->capacity_exhausted = 0;

  bool monotonic_enabled = false;
  if (monotonic_constraints != nullptr) {
    for (std::size_t f = 0; f < n_features; ++f) {
      if (monotonic_constraints[f] != 0) {
        monotonic_enabled = true;
        break;
      }
    }
  }
  const double tiny = p->value_is_f32 ? static_cast<double>(std::numeric_limits<float>::min())
                                      : std::numeric_limits<double>::min();
  const bool thresh_f32 = p->threshold_is_f32 != 0;

  // Prepare root active samples and global presorted finite index lists per feature.
  QueueItem root;
  root.node = 0;
  root.depth = 0;
  root.samples.reserve(n_samples);
  for (std::size_t i = 0; i < n_samples; ++i) {
    if (root_mask[i] != 0) {
      root.samples.push_back(static_cast<int32_t>(i));
    }
  }
  root.feat_sorted.resize(n_features);
  for (std::size_t f = 0; f < n_features; ++f) {
    auto& sorted = root.feat_sorted[f];
    sorted.reserve(root.samples.size());
    for (int32_t idx : root.samples) {
      if (std::isfinite(x[static_cast<std::size_t>(idx) * n_features + f])) {
        sorted.push_back(idx);
      }
    }
    std::sort(sorted.begin(), sorted.end(), [&](int32_t a, int32_t b) {
      const double va = x[static_cast<std::size_t>(a) * n_features + f];
      const double vb = x[static_cast<std::size_t>(b) * n_features + f];
      if (va != vb) return va < vb;
      return a < b;
    });
  }

  std::deque<QueueItem> queue;
  queue.push_back(std::move(root));

  int32_t next_node = 1;
  int32_t leaf_count = 1;
  ThreefryKey node_key{p->key_k0, p->key_k1};
  std::vector<uint8_t> go_left_buf(n_samples, 0);
  std::vector<double> zero_ref(n_outputs, 0.0);

  while (!queue.empty()) {
    QueueItem item = std::move(queue.front());
    queue.pop_front();
    const int32_t node = item.node;

    // Compute exact parent stats (direct, unshifted first to get exact parent_value).
    EvaluatedStats parent_stats;
    std::vector<double> ref_r(n_outputs, 0.0);
    std::vector<double> ref_i(n_outputs, 0.0);
    NodeAccumulator parent_acc;
    parent_acc.init(n_outputs, is_newton, is_complex);

    if (!is_newton) {
      // Exact CART parent mean first, then exact residual sum of squares.
      double w_sum = 0.0;
      int64_t cnt = 0;
      std::vector<double> wy_r(n_outputs, 0.0);
      std::vector<double> wy_i(n_outputs, 0.0);
      for (int32_t idx : item.samples) {
        const double wi = weight_or_hess[idx];
        if (wi > 0.0) cnt += 1;
        w_sum += wi;
        const std::size_t base = static_cast<std::size_t>(idx) * n_outputs;
        for (std::size_t c = 0; c < n_outputs; ++c) {
          wy_r[c] += wi * target_real[base + c];
          if (is_complex) wy_i[c] += wi * target_imag[base + c];
        }
      }
      const double safe_w = std::max(w_sum, tiny);
      for (std::size_t c = 0; c < n_outputs; ++c) {
        ref_r[c] = wy_r[c] / safe_w;
        if (is_complex) ref_i[c] = wy_i[c] / safe_w;
      }
      for (int32_t idx : item.samples) {
        add_sample_cart(parent_acc, idx, n_outputs, is_complex, target_real, target_imag,
                        weight_or_hess, ref_r, ref_i);
      }
      parent_stats.val_r = ref_r;
      parent_stats.val_i = ref_i;
      parent_stats.metric = parent_acc.sq_sum;
      parent_stats.cover = w_sum;
      parent_stats.count = cnt;
    } else {
      for (int32_t idx : item.samples) {
        add_sample_newton(parent_acc, idx, n_outputs, is_complex, target_real, target_imag,
                          weight_or_hess);
      }
      eval_newton_from_acc(parent_acc, n_outputs, is_complex, tiny, p->l2_regularization,
                           p->l1_regularization, p->has_max_delta_step != 0, p->max_delta_step,
                           parent_stats);
    }

    // Store parent leaf value (clipped if monotonic).
    std::vector<double> stored_val_r = parent_stats.val_r;
    if (monotonic_enabled) {
      stored_val_r[0] = std::clamp(stored_val_r[0], item.lower_bound, item.upper_bound);
    }
    out->node_mask[node] = 1;
    out->leaf_mask[node] = 1;
    for (std::size_t c = 0; c < n_outputs; ++c) {
      out->leaf_value_real[static_cast<std::size_t>(node) * n_outputs + c] = stored_val_r[c];
      if (is_complex) {
        out->leaf_value_imag[static_cast<std::size_t>(node) * n_outputs + c] =
            parent_stats.val_i[c];
      }
    }
    out->node_cover[node] = parent_stats.cover;

    if (item.depth >= p->max_depth || parent_stats.count < p->min_samples_split ||
        parent_stats.cover <= 0.0 || (p->max_leaf_nodes > 0 && leaf_count >= p->max_leaf_nodes)) {
      continue;
    }

    // Feature bank selection (exact JAX permutation PRNG if subsampled).
    std::vector<int32_t> feature_bank;
    if (p->selected_feature_count < p->n_features) {
      if (p->has_key == 0) return PHX_COMPUTE_INVALID_ARGUMENT;
      const ThreefryKey next_k = split_at(node_key, 0u);
      const ThreefryKey feat_k = split_at(node_key, 1u);
      node_key = next_k;
      feature_bank = jax_permutation(feat_k, static_cast<int32_t>(n_features));
      feature_bank.resize(static_cast<std::size_t>(p->selected_feature_count));
    } else {
      feature_bank.resize(n_features);
      std::iota(feature_bank.begin(), feature_bank.end(), 0);
    }

    SplitSpec best;
    best.left_val_r = stored_val_r;
    best.right_val_r = stored_val_r;

    EvaluatedStats left_s, right_s;
    auto evaluate_partition = [&](int32_t f, double threshold, int8_t kind, int8_t mono,
                                  const NodeAccumulator& ord_left, const NodeAccumulator& ord_right,
                                  const NodeAccumulator& missing_acc, bool has_missing) {
      if (!std::isfinite(threshold)) return;
      double scores[2] = {-std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity()};
      double lval0[2] = {0.0, 0.0};
      double rval0[2] = {0.0, 0.0};

      for (int def_idx = 0; def_idx < 2; ++def_idx) {
        if (def_idx == 1 && !has_missing) {
          scores[1] = scores[0];
          lval0[1] = lval0[0];
          rval0[1] = rval0[0];
          continue;
        }
        const NodeAccumulator left_acc = (def_idx == 1) ? add_acc(ord_left, missing_acc) : ord_left;
        const NodeAccumulator right_acc =
            (def_idx == 0) ? add_acc(ord_right, missing_acc) : ord_right;
        if (!is_newton) {
          eval_cart_from_acc(left_acc, n_outputs, is_complex, tiny, ref_r, ref_i, left_s);
          eval_cart_from_acc(right_acc, n_outputs, is_complex, tiny, ref_r, ref_i, right_s);
        } else {
          eval_newton_from_acc(left_acc, n_outputs, is_complex, tiny, p->l2_regularization,
                               p->l1_regularization, p->has_max_delta_step != 0, p->max_delta_step,
                               left_s);
          eval_newton_from_acc(right_acc, n_outputs, is_complex, tiny, p->l2_regularization,
                               p->l1_regularization, p->has_max_delta_step != 0, p->max_delta_step,
                               right_s);
        }
        const double gain = is_newton
                                ? (left_s.metric + right_s.metric - parent_stats.metric - p->gamma)
                                : (parent_stats.metric - left_s.metric - right_s.metric - p->gamma);
        double lv0 = left_s.val_r[0];
        double rv0 = right_s.val_r[0];
        if (monotonic_enabled) {
          lv0 = std::clamp(lv0, item.lower_bound, item.upper_bound);
          rv0 = std::clamp(rv0, item.lower_bound, item.upper_bound);
        }
        bool valid = left_s.count >= p->min_samples_leaf && right_s.count >= p->min_samples_leaf &&
                     left_s.cover >= p->min_weight_leaf && right_s.cover >= p->min_weight_leaf &&
                     std::isfinite(gain);
        if (valid && mono != 0) {
          valid = (mono > 0) ? (lv0 <= rv0) : (lv0 >= rv0);
        }
        scores[def_idx] = valid ? gain : -std::numeric_limits<double>::infinity();
        lval0[def_idx] = lv0;
        rval0[def_idx] = rv0;
      }

      const int win = (scores[1] > scores[0]) ? 1 : 0;
      const double local_gain = scores[win];
      if (local_gain > best.gain) {
        best.gain = local_gain;
        best.threshold = threshold;
        best.feature = f;
        best.default_left = static_cast<uint8_t>(win);
        best.split_kind = kind;
        best.left_val_r[0] = lval0[win];
        best.right_val_r[0] = rval0[win];
      }
    };

    for (int32_t f : feature_bank) {
      if (!interaction_allowed(f, item.used_features, p->num_interaction_groups,
                               interaction_offsets, interaction_features)) {
        continue;
      }
      const bool categorical = feature_kinds[f] != 0;
      const auto& sorted = item.feat_sorted[static_cast<std::size_t>(f)];
      const std::size_t m = sorted.size();
      const int8_t mono = (monotonic_constraints != nullptr) ? monotonic_constraints[f] : int8_t{0};

      // Random split consumes PRNG key even if present_count == 0.
      double random_thresh = 0.0;
      if (!categorical && p->split_search == PHX_ML_SPLIT_RANDOM) {
        if (p->has_key == 0) return PHX_COMPUTE_INVALID_ARGUMENT;
        const ThreefryKey next_k = split_at(node_key, 0u);
        const ThreefryKey draw_k = split_at(node_key, 1u);
        node_key = next_k;
        if (m == 0) continue;
        const double lo =
            x[static_cast<std::size_t>(sorted.front()) * n_features + static_cast<std::size_t>(f)];
        const double hi_raw =
            x[static_cast<std::size_t>(sorted.back()) * n_features + static_cast<std::size_t>(f)];
        const double hi = (hi_raw > lo) ? hi_raw : (lo + 1.0);
        if (thresh_f32) {
          const float lo32 = static_cast<float>(lo);
          const float hi32 = static_cast<float>(hi);
          const float u = uniform_f32(draw_k, 0u);
          const float span32 = hi32 - lo32;
          const float draw32 =
              std::isfinite(span32) ? (u * span32 + lo32) : ((1.0f - u) * lo32 + u * hi32);
          random_thresh = static_cast<double>(std::max(lo32, draw32));
        } else {
          const double u = uniform_f64(draw_k, 0u);
          const double span = hi - lo;
          const double draw = std::isfinite(span) ? (u * span + lo) : ((1.0 - u) * lo + u * hi);
          random_thresh = std::max(lo, draw);
        }
      } else if (categorical) {
        if (m == 0) continue;
      } else {
        if (m <= 1) continue;
      }

      // Compute exact missing accumulator if any sample in this node has non-finite x[:, f].
      const bool has_missing = m < item.samples.size();
      NodeAccumulator missing_acc;
      missing_acc.init(n_outputs, is_newton, is_complex);
      if (has_missing) {
        for (int32_t idx : item.samples) {
          if (!std::isfinite(
                  x[static_cast<std::size_t>(idx) * n_features + static_cast<std::size_t>(f)])) {
            if (!is_newton) {
              add_sample_cart(missing_acc, idx, n_outputs, is_complex, target_real, target_imag,
                              weight_or_hess, ref_r, ref_i);
            } else {
              add_sample_newton(missing_acc, idx, n_outputs, is_complex, target_real, target_imag,
                                weight_or_hess);
            }
          }
        }
      }
      const NodeAccumulator present_total =
          has_missing ? subtract_acc(parent_acc, missing_acc) : parent_acc;

      if (categorical) {
        // Group equal values in sorted order; evaluate each unique category once.
        NodeAccumulator cat_acc;
        cat_acc.init(n_outputs, is_newton, is_complex);
        std::size_t pos = 0;
        while (pos < m) {
          const double val =
              x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)];
          cat_acc.reset();
          while (
              pos < m &&
              x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)] ==
                  val) {
            const int32_t idx = sorted[pos];
            if (!is_newton) {
              add_sample_cart(cat_acc, idx, n_outputs, is_complex, target_real, target_imag,
                              weight_or_hess, ref_r, ref_i);
            } else {
              add_sample_newton(cat_acc, idx, n_outputs, is_complex, target_real, target_imag,
                                weight_or_hess);
            }
            ++pos;
          }
          const NodeAccumulator ord_right = subtract_acc(present_total, cat_acc);
          evaluate_partition(f, val, int8_t{1}, mono, cat_acc, ord_right, missing_acc, has_missing);
        }
      } else if (p->split_search == PHX_ML_SPLIT_RANDOM) {
        NodeAccumulator ord_left;
        ord_left.init(n_outputs, is_newton, is_complex);
        for (int32_t idx : sorted) {
          if (x[static_cast<std::size_t>(idx) * n_features + static_cast<std::size_t>(f)] <=
              random_thresh) {
            if (!is_newton) {
              add_sample_cart(ord_left, idx, n_outputs, is_complex, target_real, target_imag,
                              weight_or_hess, ref_r, ref_i);
            } else {
              add_sample_newton(ord_left, idx, n_outputs, is_complex, target_real, target_imag,
                                weight_or_hess);
            }
          } else {
            break;
          }
        }
        const NodeAccumulator ord_right = subtract_acc(present_total, ord_left);
        evaluate_partition(f, random_thresh, int8_t{0}, mono, ord_left, ord_right, missing_acc,
                           has_missing);
      } else if (p->split_search == PHX_ML_SPLIT_HISTOGRAM &&
                 static_cast<int64_t>(m) - 1 > p->max_bins) {
        // Exact quantile bin thresholds matching _candidate_indices + single-pass O(m + B).
        std::vector<std::size_t> positions;
        positions.reserve(static_cast<std::size_t>(p->max_bins));
        for (int32_t b = 1; b <= p->max_bins; ++b) {
          const int64_t raw_pos =
              (static_cast<int64_t>(b) * static_cast<int64_t>(m)) / p->max_bins - 1;
          const std::size_t pos = static_cast<std::size_t>(
              std::min<int64_t>(static_cast<int64_t>(m) - 2, std::max<int64_t>(0, raw_pos)));
          if (positions.empty() || positions.back() != pos) {
            positions.push_back(pos);
          }
        }
        const std::size_t n_thresh = positions.size();
        std::vector<double> thresholds(n_thresh);
        for (std::size_t t = 0; t < n_thresh; ++t) {
          const std::size_t pos = positions[t];
          const double lo =
              x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)];
          const double hi = x[static_cast<std::size_t>(sorted[pos + 1]) * n_features +
                              static_cast<std::size_t>(f)];
          thresholds[t] = midpoint_value(lo, hi, thresh_f32);
        }
        std::vector<NodeAccumulator> bins(n_thresh + 1);
        for (auto& bin : bins)
          bin.init(n_outputs, is_newton, is_complex);
        std::size_t cur_bin = 0;
        for (int32_t idx : sorted) {
          const double val =
              x[static_cast<std::size_t>(idx) * n_features + static_cast<std::size_t>(f)];
          while (cur_bin < n_thresh && val > thresholds[cur_bin]) {
            ++cur_bin;
          }
          if (!is_newton) {
            add_sample_cart(bins[cur_bin], idx, n_outputs, is_complex, target_real, target_imag,
                            weight_or_hess, ref_r, ref_i);
          } else {
            add_sample_newton(bins[cur_bin], idx, n_outputs, is_complex, target_real, target_imag,
                              weight_or_hess);
          }
        }
        NodeAccumulator ord_left;
        ord_left.init(n_outputs, is_newton, is_complex);
        for (std::size_t t = 0; t < n_thresh; ++t) {
          ord_left.add_from(bins[t]);
          const NodeAccumulator ord_right = subtract_acc(present_total, ord_left);
          evaluate_partition(f, thresholds[t], int8_t{0}, mono, ord_left, ord_right, missing_acc,
                             has_missing);
        }
      } else {
        // Exact presorted O(m) scan preserving exact tie-breaking threshold order.
        NodeAccumulator ord_left;
        ord_left.init(n_outputs, is_newton, is_complex);
        std::size_t pos = 0;
        bool prev_mid_hit_next = false;
        while (pos < m) {
          const double val =
              x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)];
          const std::size_t run_start = pos;
          while (
              pos < m &&
              x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)] ==
                  val) {
            const int32_t idx = sorted[pos];
            if (!is_newton) {
              add_sample_cart(ord_left, idx, n_outputs, is_complex, target_real, target_imag,
                              weight_or_hess, ref_r, ref_i);
            } else {
              add_sample_newton(ord_left, idx, n_outputs, is_complex, target_real, target_imag,
                                weight_or_hess);
            }
            ++pos;
          }
          const std::size_t run_len = pos - run_start;
          const bool eval_val = (run_len >= 2) || prev_mid_hit_next;
          prev_mid_hit_next = false;
          // If this run has duplicates (or prior midpoint rounded up to `val`),
          // the first threshold yielding this exact partition is `val`.
          if (eval_val) {
            const NodeAccumulator ord_right = subtract_acc(present_total, ord_left);
            evaluate_partition(f, val, int8_t{0}, mono, ord_left, ord_right, missing_acc,
                               has_missing);
          }
          if (pos < m) {
            const double next_val =
                x[static_cast<std::size_t>(sorted[pos]) * n_features + static_cast<std::size_t>(f)];
            const double mid = midpoint_value(val, next_val, thresh_f32);
            if (std::isfinite(mid) && mid < next_val) {
              if (!eval_val) {
                const NodeAccumulator ord_right = subtract_acc(present_total, ord_left);
                evaluate_partition(f, mid, int8_t{0}, mono, ord_left, ord_right, missing_acc,
                                   has_missing);
              }
            } else {
              prev_mid_hit_next = true;
            }
          }
        }
      }
    }

    if (best.feature < 0 || best.gain <= p->min_gain) {
      continue;
    }
    if (next_node >= p->node_capacity - 1) {
      *out->capacity_exhausted = 1;
      continue;
    }

    const int32_t left_node = next_node;
    const int32_t right_node = next_node + 1;
    next_node += 2;
    leaf_count += 1;

    out->leaf_mask[node] = 0;
    out->feature_index[node] = best.feature;
    out->threshold[node] = best.threshold;
    out->left_child[node] = left_node;
    out->right_child[node] = right_node;
    out->default_left[node] = best.default_left;
    out->split_kind[node] = best.split_kind;
    if (best.split_kind == 1) {
      out->category_values[static_cast<std::size_t>(node) * cat_cap] = best.threshold;
      out->category_mask[static_cast<std::size_t>(node) * cat_cap] = 1;
    }
    out->node_gain[node] = best.gain;

    // Partition samples and per-feature sorted lists in O(n_node * F).
    QueueItem left_item;
    QueueItem right_item;
    left_item.node = left_node;
    left_item.depth = item.depth + 1;
    right_item.node = right_node;
    right_item.depth = item.depth + 1;

    for (int32_t idx : item.samples) {
      const double v =
          x[static_cast<std::size_t>(idx) * n_features + static_cast<std::size_t>(best.feature)];
      bool is_left = false;
      if (!std::isfinite(v)) {
        is_left = best.default_left != 0;
      } else if (best.split_kind == 1) {
        is_left = (v == best.threshold);
      } else {
        is_left = (v <= best.threshold);
      }
      go_left_buf[static_cast<std::size_t>(idx)] = is_left ? uint8_t{1} : uint8_t{0};
      if (is_left) {
        left_item.samples.push_back(idx);
      } else {
        right_item.samples.push_back(idx);
      }
    }

    left_item.feat_sorted.resize(n_features);
    right_item.feat_sorted.resize(n_features);
    for (std::size_t f = 0; f < n_features; ++f) {
      const auto& src = item.feat_sorted[f];
      auto& dst_l = left_item.feat_sorted[f];
      auto& dst_r = right_item.feat_sorted[f];
      dst_l.reserve(left_item.samples.size());
      dst_r.reserve(right_item.samples.size());
      for (int32_t idx : src) {
        if (go_left_buf[static_cast<std::size_t>(idx)] != 0) {
          dst_l.push_back(idx);
        } else {
          dst_r.push_back(idx);
        }
      }
    }

    std::vector<int32_t> next_used = item.used_features;
    if (std::find(next_used.begin(), next_used.end(), best.feature) == next_used.end()) {
      next_used.push_back(best.feature);
      std::sort(next_used.begin(), next_used.end());
    }
    left_item.used_features = next_used;
    right_item.used_features = std::move(next_used);

    double l_lo = item.lower_bound;
    double l_hi = item.upper_bound;
    double r_lo = item.lower_bound;
    double r_hi = item.upper_bound;
    const int8_t dir =
        (monotonic_constraints != nullptr) ? monotonic_constraints[best.feature] : int8_t{0};
    if (dir != 0) {
      const double mid = 0.5 * (best.left_val_r[0] + best.right_val_r[0]);
      if (dir > 0) {
        l_hi = std::min(l_hi, mid);
        r_lo = std::max(r_lo, mid);
      } else {
        l_lo = std::max(l_lo, mid);
        r_hi = std::min(r_hi, mid);
      }
    }
    left_item.lower_bound = l_lo;
    left_item.upper_bound = l_hi;
    right_item.lower_bound = r_lo;
    right_item.upper_bound = r_hi;

    queue.push_back(std::move(left_item));
    queue.push_back(std::move(right_item));
  }

  return PHX_COMPUTE_OK;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_ml_build_tree(
    const phx_ml_tree_params* params, const double* x, const double* target_real,
    const double* target_imag, const double* weight_or_hess, const uint8_t* root_mask,
    const int8_t* feature_kinds, const int8_t* monotonic_constraints,
    const int32_t* interaction_offsets, const int32_t* interaction_features,
    const phx_ml_tree_outputs* out) {
  return guarded([&]() {
    return build_tree_impl(params, x, target_real, target_imag, weight_or_hess, root_mask,
                           feature_kinds, monotonic_constraints, interaction_offsets,
                           interaction_features, out);
  });
}

}  // extern "C"
