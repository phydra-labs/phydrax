//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Sparse symbolic analysis kernels:
//   - Column elimination tree, DFS postorder, GNP column counts & structural rank
//   - Supernodal Cholesky counts, CHOLMOD relaxed amalgamation, and row structure
//   - ILU(k) / IC(k) / complete LU / Cholesky symbolic schedule with resource caps
//   - Triangular CSR validation, transpose, DAG levels, and wavefront schedule
//   - Canonical sorted CSR patterns for reduced conic KKT & augmented KKT
#include "sparse/sparse_internal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"

namespace phx::compute::sparse {
namespace {

constexpr std::array<int64_t, 3> kCholmodRelax = {4, 16, 48};
constexpr std::array<double, 3> kCholmodZero = {0.8, 0.1, 0.05};

constexpr int64_t kLevelStepOverheadEntries = 256;
constexpr int64_t kMaxLevelStepEntries = 1LL << 16;
constexpr int64_t kMaxLevelPadding = 2;

inline bool validate_csr_square(int64_t size, const int64_t* indptr, const int64_t* indices,
                                int64_t nnz) noexcept {
  if (size < 0 || nnz < 0 || indptr == nullptr) return false;
  if (nnz > 0 && indices == nullptr) return false;
  if (!addressable(size + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t))) {
    return false;
  }
  if (indptr[0] != 0 || indptr[size] != nnz) return false;
  for (int64_t r = 0; r < size; ++r) {
    if (indptr[r + 1] < indptr[r]) return false;
  }
  for (int64_t p = 0; p < nnz; ++p) {
    if (indices[p] < 0 || indices[p] >= size) return false;
  }
  return true;
}

inline bool validate_bijection(int64_t size, const int64_t* perm) {
  if (size <= 0) return true;
  if (perm == nullptr) return false;
  std::vector<uint8_t> seen(static_cast<std::size_t>(size), 0);
  for (int64_t i = 0; i < size; ++i) {
    const int64_t v = perm[i];
    if (v < 0 || v >= size) return false;
    auto& slot = seen[static_cast<std::size_t>(v)];
    if (slot != 0) return false;
    slot = 1;
  }
  return true;
}

inline int64_t trapezoid_entries(int64_t columns, int64_t rows) noexcept {
  return columns * rows - (columns * (columns - 1)) / 2;
}

void compute_postorder(int64_t size, const int64_t* parent, int64_t* out_post) {
  const auto n = static_cast<std::size_t>(size);
  std::vector<int64_t> head(n, -1);
  std::vector<int64_t> next(n, -1);
  for (int64_t node = size - 1; node >= 0; --node) {
    const int64_t owner = parent[node];
    if (owner != -1) {
      next[static_cast<std::size_t>(node)] = head[static_cast<std::size_t>(owner)];
      head[static_cast<std::size_t>(owner)] = node;
    }
  }
  std::vector<int64_t> stack;
  stack.reserve(n);
  int64_t out_pos = 0;
  for (int64_t root = 0; root < size; ++root) {
    if (parent[root] != -1) continue;
    stack.push_back(root);
    while (!stack.empty()) {
      const int64_t node = stack.back();
      const int64_t child = head[static_cast<std::size_t>(node)];
      if (child == -1) {
        out_post[out_pos++] = node;
        stack.pop_back();
      } else {
        head[static_cast<std::size_t>(node)] = next[static_cast<std::size_t>(child)];
        stack.push_back(child);
      }
    }
  }
}

void build_level_schedule(int64_t size, const int32_t* levels, int64_t row_width,
                          int64_t* out_schedule, int64_t& out_steps, int64_t& out_block) {
  if (size == 0) {
    out_steps = 0;
    out_block = 1;
    return;
  }
  int32_t max_level = 0;
  for (int64_t i = 0; i < size; ++i) {
    if (levels[i] > max_level) max_level = levels[i];
  }
  const int64_t num_levels = static_cast<int64_t>(max_level) + 1;
  std::vector<int64_t> counts(static_cast<std::size_t>(num_levels), 0);
  for (int64_t i = 0; i < size; ++i) {
    ++counts[static_cast<std::size_t>(levels[i])];
  }
  int64_t largest = 0;
  for (int64_t c : counts) {
    if (c > largest) largest = c;
  }
  const int64_t width = std::max<int64_t>(row_width, 1);

  std::vector<int64_t> candidates;
  for (int64_t p = 1; p <= largest; p <<= 1) {
    candidates.push_back(p);
    if (p > (std::numeric_limits<int64_t>::max() >> 1)) break;
  }
  if (candidates.empty() || candidates.back() != largest) {
    candidates.push_back(largest);
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

  int64_t best_cost = size * (kLevelStepOverheadEntries + width);
  int64_t best_block = 1;
  int64_t best_steps = size;
  for (std::size_t ci = 1; ci < candidates.size(); ++ci) {
    const int64_t cand = candidates[ci];
    if (cand > kMaxLevelStepEntries / width) continue;
    int64_t cand_steps = 0;
    for (int64_t c : counts) {
      cand_steps += (c + cand - 1) / cand;
    }
    if (cand_steps * cand > kMaxLevelPadding * size) continue;
    const int64_t cost = cand_steps * (kLevelStepOverheadEntries + cand * width);
    if (cost < best_cost) {
      best_cost = cost;
      best_block = cand;
      best_steps = cand_steps;
    }
  }

  std::vector<int64_t> block_starts(static_cast<std::size_t>(num_levels), 0);
  int64_t acc_blocks = 0;
  for (int64_t lv = 0; lv < num_levels; ++lv) {
    block_starts[static_cast<std::size_t>(lv)] = acc_blocks;
    acc_blocks += (counts[static_cast<std::size_t>(lv)] + best_block - 1) / best_block;
  }

  const int64_t total_slots = best_steps * best_block;
  std::fill(out_schedule, out_schedule + total_slots, size);
  std::vector<int64_t> rank_in_level(static_cast<std::size_t>(num_levels), 0);
  for (int64_t row = 0; row < size; ++row) {
    const auto lv = static_cast<std::size_t>(levels[row]);
    const int64_t r = rank_in_level[lv]++;
    const int64_t step = block_starts[lv] + r / best_block;
    const int64_t slot = r % best_block;
    out_schedule[step * best_block + slot] = row;
  }
  out_steps = best_steps;
  out_block = best_block;
}

struct IluResourceTracker {
  int64_t size = 0;
  bool is_cholesky = false;
  int64_t batch_count = 1;
  int64_t value_itemsize = 8;
  int64_t index_itemsize = 4;
  int64_t base_bytes = 0;
  int64_t max_factor_nnz = 0;
  int64_t max_factor_bytes = 0;
  int64_t max_symbolic_work = 0;

  int64_t factor_nnz = 0;
  int64_t lower_nnz = 0;
  int64_t strictly_lower_nnz = 0;
  int64_t upper_nnz = 0;
  int64_t factor_bytes = 0;
  int64_t symbolic_work = 0;

  int32_t refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_NONE;
  int64_t refusal_required = 0;
  int64_t refusal_limit = 0;

  int64_t retained_bytes(int64_t f_nnz, int64_t l_nnz, int64_t sl_nnz,
                         int64_t u_nnz) const noexcept {
    const int64_t idx = index_itemsize;
    const int64_t tri_fixed = idx * (4 * size + 2) + 8 * size;
    int64_t fixed = base_bytes + idx * (5 * size + 2) + tri_fixed;
    if (!is_cholesky) {
      fixed += tri_fixed;
    }
    return fixed + batch_count * f_nnz * value_itemsize + f_nnz * (3 * idx + 1) + sl_nnz * idx +
           l_nnz * 6 * idx + u_nnz * 6 * idx;
  }

  bool reserve_fixed() noexcept {
    const int64_t req = retained_bytes(0, 0, 0, 0);
    if (req > max_factor_bytes) {
      refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_BYTES;
      refusal_required = req;
      refusal_limit = max_factor_bytes;
      factor_bytes = req;
      return false;
    }
    factor_bytes = req;
    return true;
  }

  bool add_work(int64_t count = 1) noexcept {
    const int64_t projected = symbolic_work + count;
    if (projected > max_symbolic_work) {
      refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_WORK;
      refusal_required = projected;
      refusal_limit = max_symbolic_work;
      symbolic_work = projected;
      return false;
    }
    symbolic_work = projected;
    return true;
  }

  bool add_factor_entry(int64_t row, int64_t col) noexcept {
    const int64_t p_nnz = factor_nnz + 1;
    const int64_t p_lower = lower_nnz + (col <= row ? 1 : 0);
    const int64_t p_slower = strictly_lower_nnz + (col < row ? 1 : 0);
    const int64_t p_upper = upper_nnz + (!is_cholesky && col >= row ? 1 : 0);
    const int64_t p_bytes = retained_bytes(p_nnz, p_lower, p_slower, p_upper);
    if (p_nnz > max_factor_nnz) {
      refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_NNZ;
      refusal_required = p_nnz;
      refusal_limit = max_factor_nnz;
      factor_nnz = p_nnz;
      factor_bytes = p_bytes;
      return false;
    }
    if (p_bytes > max_factor_bytes) {
      refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_BYTES;
      refusal_required = p_bytes;
      refusal_limit = max_factor_bytes;
      factor_nnz = p_nnz;
      factor_bytes = p_bytes;
      return false;
    }
    factor_nnz = p_nnz;
    lower_nnz = p_lower;
    strictly_lower_nnz = p_slower;
    upper_nnz = p_upper;
    factor_bytes = p_bytes;
    return true;
  }
};

}  // namespace

int32_t sparse_column_etree_counts_impl(int64_t n_rows, int64_t n_cols, const int64_t* indptr,
                                        const int64_t* indices, int64_t nnz,
                                        const int64_t* inverse_col_perm, int64_t* out_parent,
                                        int64_t* out_postorder, int64_t* out_counts,
                                        int32_t* out_structurally_nonsingular) {
  if (n_rows < 0 || n_cols < 0 || nnz < 0 || indptr == nullptr ||
      out_structurally_nonsingular == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nnz > 0 && indices == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (n_cols > 0 && (inverse_col_perm == nullptr || out_parent == nullptr ||
                     out_postorder == nullptr || out_counts == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!addressable(n_rows + 1, 1, sizeof(int64_t)) || !addressable(nnz, 1, sizeof(int64_t))) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  if (indptr[0] != 0 || indptr[n_rows] != nnz) return PHX_COMPUTE_INVALID_ARGUMENT;
  for (int64_t r = 0; r < n_rows; ++r) {
    if (indptr[r + 1] < indptr[r]) return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  for (int64_t p = 0; p < nnz; ++p) {
    if (indices[p] < 0 || indices[p] >= n_cols) return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!validate_bijection(n_cols, inverse_col_perm)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  if (n_cols == 0) {
    *out_structurally_nonsingular = 1;
    return PHX_COMPUTE_OK;
  }

  // Structural rank via Hopcroft-Karp on the unpermuted pattern (matching cardinality == n_cols).
  std::vector<int64_t> match_left(static_cast<std::size_t>(n_rows), -1);
  std::vector<int64_t> match_right(static_cast<std::size_t>(n_cols), -1);
  const int64_t rank = hopcroft_karp_matching(n_rows, n_cols, indptr, indices, match_left.data(),
                                              match_right.data());
  *out_structurally_nonsingular = (rank == n_cols) ? 1 : 0;

  // Permuted rows (sorted) and permuted column CSC.
  std::vector<int64_t> perm_indices(static_cast<std::size_t>(nnz));
  std::vector<int64_t> col_counts(static_cast<std::size_t>(n_cols), 0);
  for (int64_t r = 0; r < n_rows; ++r) {
    const int64_t start = indptr[r];
    const int64_t stop = indptr[r + 1];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t c = inverse_col_perm[indices[p]];
      perm_indices[static_cast<std::size_t>(p)] = c;
      ++col_counts[static_cast<std::size_t>(c)];
    }
    std::sort(perm_indices.begin() + static_cast<std::ptrdiff_t>(start),
              perm_indices.begin() + static_cast<std::ptrdiff_t>(stop));
  }

  std::vector<int64_t> col_ptr(static_cast<std::size_t>(n_cols + 1), 0);
  for (int64_t c = 0; c < n_cols; ++c) {
    col_ptr[static_cast<std::size_t>(c + 1)] =
        col_ptr[static_cast<std::size_t>(c)] + col_counts[static_cast<std::size_t>(c)];
  }
  std::vector<int64_t> col_rows(static_cast<std::size_t>(nnz));
  std::vector<int64_t> cursor = col_ptr;
  for (int64_t r = 0; r < n_rows; ++r) {
    for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
      const auto c = static_cast<std::size_t>(perm_indices[static_cast<std::size_t>(p)]);
      col_rows[static_cast<std::size_t>(cursor[c]++)] = r;
    }
  }

  // Column elimination tree of B^T B.
  const auto nc = static_cast<std::size_t>(n_cols);
  std::fill(out_parent, out_parent + n_cols, -1);
  std::vector<int64_t> ancestor(nc, -1);
  std::vector<int64_t> previous(static_cast<std::size_t>(n_rows), -1);
  for (int64_t col = 0; col < n_cols; ++col) {
    const int64_t start = col_ptr[static_cast<std::size_t>(col)];
    const int64_t stop = col_ptr[static_cast<std::size_t>(col + 1)];
    for (int64_t p = start; p < stop; ++p) {
      const int64_t r = col_rows[static_cast<std::size_t>(p)];
      int64_t node = previous[static_cast<std::size_t>(r)];
      while (node != -1 && node < col) {
        const int64_t following = ancestor[static_cast<std::size_t>(node)];
        ancestor[static_cast<std::size_t>(node)] = col;
        if (following == -1) {
          out_parent[node] = col;
        }
        node = following;
      }
      previous[static_cast<std::size_t>(r)] = col;
    }
  }

  compute_postorder(n_cols, out_parent, out_postorder);

  // Gilbert-Ng-Peyton column counts of chol(B^T B).
  std::vector<int64_t> first(nc, -1);
  std::vector<int64_t> delta(nc, 0);
  std::vector<int64_t> pos_of(nc, 0);
  for (int64_t pos = 0; pos < n_cols; ++pos) {
    const int64_t node = out_postorder[pos];
    pos_of[static_cast<std::size_t>(node)] = pos;
    delta[static_cast<std::size_t>(node)] = (first[static_cast<std::size_t>(node)] == -1) ? 1 : 0;
    int64_t cur = node;
    while (cur != -1 && first[static_cast<std::size_t>(cur)] == -1) {
      first[static_cast<std::size_t>(cur)] = pos;
      cur = out_parent[cur];
    }
  }

  // Group rows by their first column in postorder.
  std::vector<int64_t> start_head(nc, -1);
  std::vector<int64_t> start_next(static_cast<std::size_t>(n_rows), -1);
  for (int64_t r = n_rows - 1; r >= 0; --r) {
    const int64_t s = indptr[r];
    const int64_t e = indptr[r + 1];
    if (s == e) continue;
    int64_t min_pos = std::numeric_limits<int64_t>::max();
    for (int64_t p = s; p < e; ++p) {
      const int64_t pos =
          pos_of[static_cast<std::size_t>(perm_indices[static_cast<std::size_t>(p)])];
      if (pos < min_pos) min_pos = pos;
    }
    const auto owner = static_cast<std::size_t>(out_postorder[min_pos]);
    start_next[static_cast<std::size_t>(r)] = start_head[owner];
    start_head[owner] = r;
  }

  std::vector<int64_t> max_first(nc, -1);
  std::vector<int64_t> prev_leaf(nc, -1);
  std::vector<int64_t> uf(nc);
  for (int64_t i = 0; i < n_cols; ++i)
    uf[static_cast<std::size_t>(i)] = i;

  for (int64_t pos = 0; pos < n_cols; ++pos) {
    const int64_t node = out_postorder[pos];
    const auto sn = static_cast<std::size_t>(node);
    if (out_parent[node] != -1) {
      --delta[static_cast<std::size_t>(out_parent[node])];
    }
    for (int64_t r = start_head[sn]; r != -1; r = start_next[static_cast<std::size_t>(r)]) {
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t col = perm_indices[static_cast<std::size_t>(p)];
        const auto sc = static_cast<std::size_t>(col);
        if (col <= node || first[sn] <= max_first[sc]) continue;
        max_first[sc] = first[sn];
        int64_t leaf = prev_leaf[sc];
        prev_leaf[sc] = node;
        ++delta[sn];
        if (leaf == -1) continue;
        int64_t root = leaf;
        while (root != uf[static_cast<std::size_t>(root)]) {
          root = uf[static_cast<std::size_t>(root)];
        }
        while (leaf != root) {
          const int64_t following = uf[static_cast<std::size_t>(leaf)];
          uf[static_cast<std::size_t>(leaf)] = root;
          leaf = following;
        }
        --delta[static_cast<std::size_t>(root)];
      }
    }
    if (out_parent[node] != -1) {
      uf[sn] = out_parent[node];
    }
  }
  for (int64_t pos = 0; pos < n_cols; ++pos) {
    const int64_t node = out_postorder[pos];
    if (out_parent[node] != -1) {
      delta[static_cast<std::size_t>(out_parent[node])] += delta[static_cast<std::size_t>(node)];
    }
  }
  std::copy(delta.begin(), delta.end(), out_counts);
  return PHX_COMPUTE_OK;
}

int32_t sparse_supernodal_counts_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, const int64_t* inverse_perm,
                                      int64_t* out_post_parent, int64_t* out_postorder,
                                      int64_t* out_column_counts, int64_t* out_lower_indptr,
                                      int64_t* out_lower_indices, int64_t* out_lower_nnz,
                                      int64_t* out_source_rows, int64_t* out_source_columns,
                                      int64_t* out_source_positions, uint8_t* out_source_conjugate,
                                      int64_t* out_num_pairs, int64_t* out_supernode_columns,
                                      int64_t* out_row_counts, int64_t* out_num_supernodes) {
  if (!validate_csr_square(size, indptr, indices, nnz) || out_lower_indptr == nullptr ||
      out_lower_nnz == nullptr || out_num_pairs == nullptr || out_supernode_columns == nullptr ||
      out_num_supernodes == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 &&
      (inverse_perm == nullptr || out_post_parent == nullptr || out_postorder == nullptr ||
       out_column_counts == nullptr || out_row_counts == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nnz > 0 && (out_lower_indices == nullptr || out_source_rows == nullptr ||
                  out_source_columns == nullptr || out_source_positions == nullptr ||
                  out_source_conjugate == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  if (size == 0) {
    out_lower_indptr[0] = 0;
    *out_lower_nnz = 0;
    *out_num_pairs = 0;
    out_supernode_columns[0] = 0;
    *out_num_supernodes = 0;
    return PHX_COMPUTE_OK;
  }

  if (!validate_bijection(size, inverse_perm)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  // 1. symmetric_entries: one entry per (high >= low), preferring lower (conjugate == 0).
  struct EntryRec {
    int64_t high;
    int64_t low;
    int64_t pos;
    uint8_t conj;
  };
  std::vector<EntryRec> recs;
  recs.reserve(static_cast<std::size_t>(nnz));
  for (int64_t r = 0; r < size; ++r) {
    const int64_t ord_r = inverse_perm[r];
    for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
      const int64_t ord_c = inverse_perm[indices[p]];
      const bool conj = ord_r < ord_c;
      const int64_t hi = conj ? ord_c : ord_r;
      const int64_t lo = conj ? ord_r : ord_c;
      recs.push_back({hi, lo, p, static_cast<uint8_t>(conj ? 1 : 0)});
    }
  }
  std::sort(recs.begin(), recs.end(), [](const EntryRec& a, const EntryRec& b) {
    if (a.high != b.high) return a.high < b.high;
    if (a.low != b.low) return a.low < b.low;
    if (a.conj != b.conj) return a.conj < b.conj;
    return a.pos < b.pos;
  });

  std::vector<EntryRec> chosen;
  chosen.reserve(recs.size());
  for (const EntryRec& rec : recs) {
    if (chosen.empty() || chosen.back().high != rec.high || chosen.back().low != rec.low) {
      chosen.push_back(rec);
    }
  }
  const auto num_pairs = static_cast<int64_t>(chosen.size());
  *out_num_pairs = num_pairs;

  // 2. Liu's elimination tree directly from strictly lower chosen entries (already sorted by
  // high!).
  const auto sn = static_cast<std::size_t>(size);
  std::vector<int64_t> parent(sn, -1);
  std::vector<int64_t> ancestor(sn, -1);
  for (const EntryRec& rec : chosen) {
    if (rec.high == rec.low) continue;
    int64_t node = rec.low;
    const int64_t row = rec.high;
    while (node != -1 && node < row) {
      const int64_t following = ancestor[static_cast<std::size_t>(node)];
      ancestor[static_cast<std::size_t>(node)] = row;
      if (following == -1) {
        parent[static_cast<std::size_t>(node)] = row;
      }
      node = following;
    }
  }

  // 3. Postorder and relabel.
  compute_postorder(size, parent.data(), out_postorder);
  std::vector<int64_t> relabel(sn);
  for (int64_t pos = 0; pos < size; ++pos) {
    relabel[static_cast<std::size_t>(out_postorder[pos])] = pos;
  }
  for (int64_t pos = 0; pos < size; ++pos) {
    const int64_t p = parent[static_cast<std::size_t>(out_postorder[pos])];
    out_post_parent[pos] = (p == -1) ? -1 : relabel[static_cast<std::size_t>(p)];
  }

  // Relabel chosen pairs (keeping exact chosen order for source_* arrays!).
  std::vector<int64_t> col_counts(sn, 0);
  int64_t lower_nnz = 0;
  for (int64_t k = 0; k < num_pairs; ++k) {
    const int64_t h = relabel[static_cast<std::size_t>(chosen[static_cast<std::size_t>(k)].high)];
    const int64_t l = relabel[static_cast<std::size_t>(chosen[static_cast<std::size_t>(k)].low)];
    out_source_rows[k] = h;
    out_source_columns[k] = l;
    out_source_positions[k] = chosen[static_cast<std::size_t>(k)].pos;
    out_source_conjugate[k] = chosen[static_cast<std::size_t>(k)].conj;
    if (h != l) {
      ++col_counts[static_cast<std::size_t>(l)];
      ++lower_nnz;
    }
  }
  *out_lower_nnz = lower_nnz;

  // Strictly lower CSC in postorder labels (rows sorted ascending per column).
  out_lower_indptr[0] = 0;
  for (int64_t c = 0; c < size; ++c) {
    out_lower_indptr[c + 1] = out_lower_indptr[c] + col_counts[static_cast<std::size_t>(c)];
  }
  std::vector<int64_t> cursor(out_lower_indptr, out_lower_indptr + size);
  for (int64_t k = 0; k < num_pairs; ++k) {
    const int64_t h = out_source_rows[k];
    const int64_t l = out_source_columns[k];
    if (h != l) {
      out_lower_indices[cursor[static_cast<std::size_t>(l)]++] = h;
    }
  }
  for (int64_t c = 0; c < size; ++c) {
    std::sort(out_lower_indices + out_lower_indptr[c], out_lower_indices + out_lower_indptr[c + 1]);
  }

  // 4. Gilbert-Ng-Peyton column counts on postordered tree.
  std::vector<int64_t> first(sn);
  for (int64_t i = 0; i < size; ++i)
    first[static_cast<std::size_t>(i)] = i;
  for (int64_t node = 0; node < size; ++node) {
    const int64_t owner = out_post_parent[node];
    if (owner != -1 &&
        first[static_cast<std::size_t>(node)] < first[static_cast<std::size_t>(owner)]) {
      first[static_cast<std::size_t>(owner)] = first[static_cast<std::size_t>(node)];
    }
  }
  std::vector<int64_t> delta(sn, 0);
  for (int64_t i = 0; i < size; ++i) {
    delta[static_cast<std::size_t>(i)] = (first[static_cast<std::size_t>(i)] == i) ? 1 : 0;
  }
  std::vector<int64_t> uf(sn);
  for (int64_t i = 0; i < size; ++i)
    uf[static_cast<std::size_t>(i)] = i;
  std::vector<int64_t> max_first(sn, -1);
  std::vector<int64_t> prev_leaf(sn, -1);
  for (int64_t col = 0; col < size; ++col) {
    const int64_t owner = out_post_parent[col];
    if (owner != -1) --delta[static_cast<std::size_t>(owner)];
    const int64_t f_col = first[static_cast<std::size_t>(col)];
    for (int64_t p = out_lower_indptr[col]; p < out_lower_indptr[col + 1]; ++p) {
      const int64_t row = out_lower_indices[p];
      const auto sr = static_cast<std::size_t>(row);
      if (f_col <= max_first[sr]) continue;
      max_first[sr] = f_col;
      const int64_t previous = prev_leaf[sr];
      prev_leaf[sr] = col;
      ++delta[static_cast<std::size_t>(col)];
      if (previous == -1) continue;
      int64_t root = previous;
      while (root != uf[static_cast<std::size_t>(root)]) {
        root = uf[static_cast<std::size_t>(root)];
      }
      int64_t cur = previous;
      while (cur != root) {
        const int64_t upper = uf[static_cast<std::size_t>(cur)];
        uf[static_cast<std::size_t>(cur)] = root;
        cur = upper;
      }
      --delta[static_cast<std::size_t>(root)];
    }
    if (owner != -1) uf[static_cast<std::size_t>(col)] = owner;
  }
  for (int64_t node = 0; node < size; ++node) {
    const int64_t owner = out_post_parent[node];
    if (owner != -1) {
      delta[static_cast<std::size_t>(owner)] += delta[static_cast<std::size_t>(node)];
    }
  }
  std::copy(delta.begin(), delta.end(), out_column_counts);

  // 5. CHOLMOD fundamental supernodes + relaxed amalgamation.
  std::vector<int64_t> child_count(sn, 0);
  for (int64_t i = 0; i < size; ++i) {
    if (out_post_parent[i] >= 0) {
      ++child_count[static_cast<std::size_t>(out_post_parent[i])];
    }
  }
  std::vector<int64_t> starts;
  starts.push_back(0);
  for (int64_t node = 0; node + 1 < size; ++node) {
    const bool fused = (out_post_parent[node] == node + 1) &&
                       (out_column_counts[node] == out_column_counts[node + 1] + 1) &&
                       (child_count[static_cast<std::size_t>(node + 1)] == 1);
    if (!fused) {
      starts.push_back(node + 1);
    }
  }
  const auto fundamental = static_cast<int64_t>(starts.size());
  const auto sf = static_cast<std::size_t>(fundamental);
  std::vector<int64_t> bounds = starts;
  bounds.push_back(size);
  std::vector<int64_t> owner(sn);
  for (int64_t f = 0; f < fundamental; ++f) {
    for (int64_t c = bounds[static_cast<std::size_t>(f)];
         c < bounds[static_cast<std::size_t>(f + 1)]; ++c) {
      owner[static_cast<std::size_t>(c)] = f;
    }
  }
  std::vector<int64_t> super_parent(sf, -1);
  std::vector<int64_t> cols(sf);
  std::vector<int64_t> rows(sf);
  std::vector<int64_t> structural(sf, 0);
  for (int64_t f = 0; f < fundamental; ++f) {
    const auto fi = static_cast<std::size_t>(f);
    const int64_t s = bounds[fi];
    const int64_t e = bounds[fi + 1];
    cols[fi] = e - s;
    rows[fi] = out_column_counts[s];
    const int64_t p_last = out_post_parent[e - 1];
    super_parent[fi] = (p_last >= 0) ? owner[static_cast<std::size_t>(p_last)] : -1;
    int64_t sum_c = 0;
    for (int64_t c = s; c < e; ++c)
      sum_c += out_column_counts[c];
    structural[fi] = sum_c;
  }

  std::vector<int64_t> group(sf);
  std::vector<int64_t> group_first(sf);
  std::vector<int64_t> group_cols = cols;
  std::vector<int64_t> group_rows = rows;
  std::vector<int64_t> group_structural = structural;
  for (int64_t f = 0; f < fundamental; ++f) {
    group[static_cast<std::size_t>(f)] = f;
    group_first[static_cast<std::size_t>(f)] = f;
  }
  auto find_group = [&](int64_t node) -> int64_t {
    int64_t root = node;
    while (group[static_cast<std::size_t>(root)] != root) {
      root = group[static_cast<std::size_t>(root)];
    }
    while (group[static_cast<std::size_t>(node)] != root) {
      const int64_t nxt = group[static_cast<std::size_t>(node)];
      group[static_cast<std::size_t>(node)] = root;
      node = nxt;
    }
    return root;
  };

  for (int64_t child = fundamental - 2; child >= 0; --child) {
    const auto ci = static_cast<std::size_t>(child);
    const int64_t own = super_parent[ci];
    if (own == -1) continue;
    const int64_t target = find_group(own);
    const auto ti = static_cast<std::size_t>(target);
    if (group_first[ti] != child + 1) continue;
    const int64_t merged_cols = cols[ci] + group_cols[ti];
    const int64_t merged_rows = cols[ci] + group_rows[ti];
    const int64_t stored = trapezoid_entries(merged_cols, merged_rows);
    const int64_t zeros = stored - (structural[ci] + group_structural[ti]);
    const double fraction = static_cast<double>(zeros) / static_cast<double>(stored);
    const bool admit = (merged_cols <= kCholmodRelax[0]) ||
                       (merged_cols <= kCholmodRelax[1] && fraction < kCholmodZero[0]) ||
                       (merged_cols <= kCholmodRelax[2] && fraction < kCholmodZero[1]) ||
                       (fraction < kCholmodZero[2]);
    if (!admit) continue;
    group[ci] = target;
    group_first[ti] = child;
    group_cols[ti] = merged_cols;
    group_rows[ti] = merged_rows;
    group_structural[ti] += structural[ci];
  }

  std::vector<int64_t> roots;
  for (int64_t f = 0; f < fundamental; ++f) {
    if (group[static_cast<std::size_t>(f)] == f) {
      roots.push_back(f);
    }
  }
  std::sort(roots.begin(), roots.end(), [&](int64_t a, int64_t b) {
    return group_first[static_cast<std::size_t>(a)] < group_first[static_cast<std::size_t>(b)];
  });

  const auto num_sn = static_cast<int64_t>(roots.size());
  *out_num_supernodes = num_sn;
  for (int64_t s = 0; s < num_sn; ++s) {
    const int64_t r = roots[static_cast<std::size_t>(s)];
    out_supernode_columns[s] =
        bounds[static_cast<std::size_t>(group_first[static_cast<std::size_t>(r)])];
    out_row_counts[s] = group_rows[static_cast<std::size_t>(r)];
  }
  out_supernode_columns[num_sn] = size;
  return PHX_COMPUTE_OK;
}

int32_t sparse_supernodal_analyze_impl(
    int64_t size, int64_t num_supernodes, int64_t num_pairs, int64_t rows_total,
    const int64_t* permutation, const int64_t* post_parent, const int64_t* postorder,
    const int64_t* lower_indptr, const int64_t* lower_indices, const int64_t* source_rows,
    const int64_t* source_columns, const int64_t* supernode_columns, const int64_t* row_counts,
    int64_t* out_elimination, int64_t* out_row_offsets, int64_t* out_rows,
    int64_t* out_value_offsets, int64_t* out_update_offsets, int64_t* out_relative,
    uint8_t* out_contiguous_update, int64_t* out_child_counts, int64_t* out_input_targets,
    int64_t* out_diagonal_targets, int64_t* out_factor_size, int64_t* out_factor_flops,
    int64_t* out_solve_flops, int64_t* out_front_entries, int64_t* out_stack_entries) {
  if (size < 0 || num_supernodes < 0 || num_pairs < 0 || rows_total < size ||
      out_row_offsets == nullptr || out_value_offsets == nullptr || out_update_offsets == nullptr ||
      out_factor_size == nullptr || out_factor_flops == nullptr || out_solve_flops == nullptr ||
      out_front_entries == nullptr || out_stack_entries == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size == 0) {
    out_row_offsets[0] = 0;
    out_value_offsets[0] = 0;
    out_update_offsets[0] = 0;
    *out_factor_size = 0;
    *out_factor_flops = 0;
    *out_solve_flops = 0;
    *out_front_entries = 0;
    *out_stack_entries = 0;
    return PHX_COMPUTE_OK;
  }
  if (permutation == nullptr || post_parent == nullptr || postorder == nullptr ||
      lower_indptr == nullptr || supernode_columns == nullptr || row_counts == nullptr ||
      out_elimination == nullptr || out_rows == nullptr || out_contiguous_update == nullptr ||
      out_child_counts == nullptr || out_diagonal_targets == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!validate_bijection(size, permutation) || !validate_bijection(size, postorder)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  const int64_t updates_total = rows_total - size;
  if (updates_total > 0 && out_relative == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (num_pairs > 0 &&
      (source_rows == nullptr || source_columns == nullptr || out_input_targets == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  const auto sn = static_cast<std::size_t>(size);
  const auto ns = static_cast<std::size_t>(num_supernodes);

  // Build owner[col] and super_parent[node].
  std::vector<int64_t> owner(sn);
  for (int64_t s = 0; s < num_supernodes; ++s) {
    for (int64_t c = supernode_columns[s]; c < supernode_columns[s + 1]; ++c) {
      owner[static_cast<std::size_t>(c)] = s;
    }
  }
  std::vector<int64_t> super_parent(ns, -1);
  std::fill(out_child_counts, out_child_counts + num_supernodes, 0);
  for (int64_t s = 0; s < num_supernodes; ++s) {
    const int64_t last = supernode_columns[s + 1] - 1;
    const int64_t p = post_parent[last];
    if (p >= 0) {
      const int64_t own = owner[static_cast<std::size_t>(p)];
      super_parent[static_cast<std::size_t>(s)] = own;
      ++out_child_counts[own];
    }
  }

  // Offsets.
  out_row_offsets[0] = 0;
  out_value_offsets[0] = 0;
  out_update_offsets[0] = 0;
  for (int64_t s = 0; s < num_supernodes; ++s) {
    const int64_t w = supernode_columns[s + 1] - supernode_columns[s];
    const int64_t h = row_counts[s];
    if (h < w) return PHX_COMPUTE_INVALID_INPUT;
    out_row_offsets[s + 1] = out_row_offsets[s] + h;
    out_value_offsets[s + 1] = out_value_offsets[s] + w * h;
    out_update_offsets[s + 1] = out_update_offsets[s] + (h - w);
  }
  if (out_row_offsets[num_supernodes] != rows_total) return PHX_COMPUTE_INVALID_INPUT;

  // Build row structures bottom-up using timestamp deduplication (O(rows_total log h)).
  std::vector<int64_t> first_child(ns, -1);
  std::vector<int64_t> next_sibling(ns, -1);
  for (int64_t s = num_supernodes - 1; s >= 0; --s) {
    const int64_t p = super_parent[static_cast<std::size_t>(s)];
    if (p >= 0) {
      next_sibling[static_cast<std::size_t>(s)] = first_child[static_cast<std::size_t>(p)];
      first_child[static_cast<std::size_t>(p)] = s;
    }
  }

  std::vector<int64_t> mark(sn, -1);
  std::vector<int64_t> merged;
  for (int64_t s = 0; s < num_supernodes; ++s) {
    const int64_t first = supernode_columns[s];
    const int64_t stop = supernode_columns[s + 1];
    const int64_t w = stop - first;
    const int64_t dst_off = out_row_offsets[s];
    for (int64_t k = 0; k < w; ++k) {
      out_rows[dst_off + k] = first + k;
    }
    merged.clear();
    // Direct lower entries below `stop`.
    for (int64_t p = lower_indptr[first]; p < lower_indptr[stop]; ++p) {
      const int64_t r = lower_indices[p];
      if (r >= stop && mark[static_cast<std::size_t>(r)] != s) {
        mark[static_cast<std::size_t>(r)] = s;
        merged.push_back(r);
      }
    }
    // Children's update rows strictly >= stop.
    for (int64_t c = first_child[static_cast<std::size_t>(s)]; c != -1;
         c = next_sibling[static_cast<std::size_t>(c)]) {
      const int64_t cw = supernode_columns[c + 1] - supernode_columns[c];
      const int64_t c_start = out_row_offsets[c] + cw;
      const int64_t c_stop = out_row_offsets[c + 1];
      for (int64_t p = c_start; p < c_stop; ++p) {
        const int64_t r = out_rows[p];
        if (r >= stop && mark[static_cast<std::size_t>(r)] != s) {
          mark[static_cast<std::size_t>(r)] = s;
          merged.push_back(r);
        }
      }
    }
    std::sort(merged.begin(), merged.end());
    if (w + static_cast<int64_t>(merged.size()) != row_counts[s]) {
      return PHX_COMPUTE_INTERNAL_ERROR;
    }
    std::copy(merged.begin(), merged.end(), out_rows + dst_off + w);
  }

  // Relative parent indices & contiguity flags.
  std::fill(out_contiguous_update, out_contiguous_update + num_supernodes, uint8_t{0});
  for (int64_t s = 0; s < num_supernodes; ++s) {
    const int64_t p = super_parent[static_cast<std::size_t>(s)];
    if (p == -1) continue;
    const int64_t w = supernode_columns[s + 1] - supernode_columns[s];
    const int64_t u = row_counts[s] - w;
    const int64_t* upd = out_rows + out_row_offsets[s] + w;
    const int64_t* tgt = out_rows + out_row_offsets[p];
    const int64_t tgt_len = row_counts[p];
    int64_t* rel = out_relative + out_update_offsets[s];
    // Both upd and tgt are sorted ascending; merge scan locates in O(tgt_len).
    int64_t j = 0;
    for (int64_t i = 0; i < u; ++i) {
      while (j < tgt_len && tgt[j] < upd[i])
        ++j;
      rel[i] = j;
    }
    out_contiguous_update[s] =
        static_cast<uint8_t>((u == 0 || (rel[u - 1] - rel[0] == u - 1)) ? 1 : 0);
  }

  // Scatter input targets via per-supernode binary search on out_rows.
  for (int64_t k = 0; k < num_pairs; ++k) {
    const int64_t sr = source_rows[k];
    const int64_t sc = source_columns[k];
    const int64_t node = owner[static_cast<std::size_t>(sc)];
    const int64_t* node_rows = out_rows + out_row_offsets[node];
    const int64_t h = row_counts[node];
    const auto local_row =
        static_cast<int64_t>(std::lower_bound(node_rows, node_rows + h, sr) - node_rows);
    const int64_t local_col = sc - supernode_columns[node];
    out_input_targets[k] = out_value_offsets[node] + local_row + h * local_col;
  }

  // Diagonal targets & elimination permutation.
  for (int64_t c = 0; c < size; ++c) {
    const int64_t node = owner[static_cast<std::size_t>(c)];
    const int64_t local = c - supernode_columns[node];
    out_diagonal_targets[c] = out_value_offsets[node] + local + row_counts[node] * local;
    out_elimination[c] = permutation[postorder[c]];
  }

  // Flop counts & multifrontal front/stack peaks.
  int64_t factor_flops = 0;
  int64_t live = 0;
  int64_t peak = 0;
  int64_t front = 0;
  std::vector<int64_t> stack;
  stack.reserve(ns);
  for (int64_t s = 0; s < num_supernodes; ++s) {
    const int64_t w = supernode_columns[s + 1] - supernode_columns[s];
    const int64_t h = row_counts[s];
    const int64_t u = h - w;
    factor_flops += (w * w * w) / 3 + w * w * u + w * u * (u + 1);
    for (int64_t c = 0; c < out_child_counts[s]; ++c) {
      live -= stack.back();
      stack.pop_back();
    }
    const int64_t hh = h * h;
    if (hh > front) front = hh;
    if (live + hh > peak) peak = live + hh;
    const int64_t uu = u * u;
    stack.push_back(uu);
    live += uu;
  }

  *out_factor_size = out_value_offsets[num_supernodes];
  *out_factor_flops = factor_flops;
  *out_solve_flops = 4 * out_value_offsets[num_supernodes];
  *out_front_entries = front;
  *out_stack_entries = peak;
  return PHX_COMPUTE_OK;
}

int32_t sparse_ilu_symbolic_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                 int64_t nnz, const int64_t* permutation, int32_t is_cholesky,
                                 int64_t fill_level, const phx_sparse_ilu_symbolic_caps* caps,
                                 phx_sparse_ilu_symbolic_out* out) {
  if (!validate_csr_square(size, indptr, indices, nnz) || caps == nullptr || out == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && permutation == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

  IluResourceTracker tracker;
  tracker.size = size;
  tracker.is_cholesky = (is_cholesky != 0);
  tracker.batch_count = caps->batch_count;
  tracker.value_itemsize = caps->value_itemsize;
  tracker.index_itemsize = caps->index_itemsize;
  tracker.base_bytes = caps->base_bytes;
  tracker.max_factor_nnz = caps->max_factor_nnz;
  tracker.max_factor_bytes = caps->max_factor_bytes;
  tracker.max_symbolic_work = caps->max_symbolic_work;
  tracker.symbolic_work = caps->initial_symbolic_work;

  auto publish_refusal = [&]() -> int32_t {
    out->factor_nnz = tracker.factor_nnz;
    out->strictly_lower_nnz = tracker.strictly_lower_nnz;
    out->lower_nnz = tracker.lower_nnz;
    out->upper_nnz = tracker.upper_nnz;
    out->factor_bytes = tracker.factor_bytes;
    out->symbolic_work = tracker.symbolic_work;
    out->refusal_kind = tracker.refusal_kind;
    out->refusal_required = tracker.refusal_required;
    out->refusal_limit = tracker.refusal_limit;
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  };

  out->refusal_kind = PHX_SPARSE_SYMBOLIC_REFUSAL_NONE;
  out->refusal_required = 0;
  out->refusal_limit = 0;

  if (size > 0 && size > std::numeric_limits<int64_t>::max() / size) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  const auto sn = static_cast<std::size_t>(size);
  std::vector<int64_t> inverse(sn, -1);
  for (int64_t i = 0; i < size; ++i) {
    const int64_t p = permutation[i];
    if (p < 0 || p >= size) return PHX_COMPUTE_INVALID_ARGUMENT;
    auto& slot = inverse[static_cast<std::size_t>(p)];
    if (slot != -1) return PHX_COMPUTE_INVALID_ARGUMENT;
    slot = i;
  }

  if (!tracker.reserve_fixed()) return publish_refusal();

  // Phase 1: diagonal entries.
  for (int64_t r = 0; r < size; ++r) {
    if (!tracker.add_work(1) || !tracker.add_factor_entry(r, r)) return publish_refusal();
  }

  // Phase 2: permuted entries (row, col) -> (input_pos, input_conj).
  struct RouteInfo {
    int64_t pos;
    uint8_t conj;
  };
  FlatHashMap<int64_t, RouteInfo> entries;
  if (nnz > 0) entries.reserve(static_cast<std::size_t>(nnz));
  auto pack_key = [size](int64_t r, int64_t c) noexcept -> int64_t { return r * size + c; };

  std::vector<FlatHashMap<int64_t, int64_t>> rows(sn);
  std::vector<std::vector<int64_t>> col_rows(sn);

  for (int64_t old_r = 0; old_r < size; ++old_r) {
    const int64_t new_r = inverse[static_cast<std::size_t>(old_r)];
    for (int64_t p = indptr[old_r]; p < indptr[old_r + 1]; ++p) {
      if (!tracker.add_work(1)) return publish_refusal();
      const int64_t new_c = inverse[static_cast<std::size_t>(indices[p])];
      int64_t r = new_r;
      int64_t c = new_c;
      uint8_t conj = 0;
      if (tracker.is_cholesky) {
        if (new_r < new_c) {
          r = new_c;
          c = new_r;
          conj = 1;
        }
      }
      const int64_t key = pack_key(r, c);
      auto it = entries.find(key);
      if (it == entries.end()) {
        if (r != c) {
          if (!tracker.add_factor_entry(r, c)) return publish_refusal();
        }
        entries.emplace(key, RouteInfo{p, conj});
        rows[static_cast<std::size_t>(r)].emplace(c, int64_t{0});
        col_rows[static_cast<std::size_t>(c)].push_back(r);
      } else if (it->second.conj != 0 && conj == 0) {
        it->second = RouteInfo{p, 0};
      }
    }
  }
  for (int64_t r = 0; r < size; ++r) {
    auto [it, inserted] = rows[static_cast<std::size_t>(r)].emplace(r, int64_t{0});
    if (inserted) {
      col_rows[static_cast<std::size_t>(r)].push_back(r);
    }
  }

  // Phase 3: symbolic elimination fill (when fill_level != 0).
  if (fill_level != 0) {
    std::vector<std::pair<int64_t, int64_t>> upper;
    std::vector<int64_t> below;
    for (int64_t pivot = 0; pivot < size; ++pivot) {
      const auto sp = static_cast<std::size_t>(pivot);
      below.clear();
      for (int64_t r : col_rows[sp]) {
        if (r > pivot) below.push_back(r);
      }
      std::sort(below.begin(), below.end());
      below.erase(std::unique(below.begin(), below.end()), below.end());

      if (!tracker.is_cholesky) {
        upper.clear();
        for (const auto& [col, lvl] : rows[sp]) {
          if (col > pivot) upper.emplace_back(col, lvl);
        }
        std::sort(upper.begin(), upper.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int64_t r : below) {
          const auto sr = static_cast<std::size_t>(r);
          const int64_t lower_lvl = rows[sr].find(pivot)->second;
          for (const auto& [col, upper_lvl] : upper) {
            if (!tracker.add_work(1)) return publish_refusal();
            const int64_t lvl = lower_lvl + upper_lvl + 1;
            if (fill_level < 0 || lvl <= fill_level) {
              auto it = rows[sr].find(col);
              if (it == rows[sr].end()) {
                if (!tracker.add_factor_entry(r, col)) return publish_refusal();
                rows[sr].emplace(col, lvl);
                col_rows[static_cast<std::size_t>(col)].push_back(r);
              } else if (lvl < it->second) {
                it->second = lvl;
              }
            }
          }
        }
      } else {
        for (std::size_t li = 0; li < below.size(); ++li) {
          const int64_t r = below[li];
          const auto sr = static_cast<std::size_t>(r);
          const int64_t left_lvl = rows[sr].find(pivot)->second;
          for (std::size_t ri = 0; ri <= li; ++ri) {
            if (!tracker.add_work(1)) return publish_refusal();
            const int64_t col = below[ri];
            const int64_t right_lvl = rows[static_cast<std::size_t>(col)].find(pivot)->second;
            const int64_t lvl = left_lvl + right_lvl + 1;
            if (fill_level < 0 || lvl <= fill_level) {
              auto it = rows[sr].find(col);
              if (it == rows[sr].end()) {
                if (!tracker.add_factor_entry(r, col)) return publish_refusal();
                rows[sr].emplace(col, lvl);
                col_rows[static_cast<std::size_t>(col)].push_back(r);
              } else if (lvl < it->second) {
                it->second = lvl;
              }
            }
          }
        }
      }
    }
  }

  // Phases 4..7 work charges (exact match with _elimination_schedule).
  const int64_t f_nnz = tracker.factor_nnz;
  const int64_t l_nnz = tracker.lower_nnz;
  const int64_t sl_nnz = tracker.strictly_lower_nnz;
  const int64_t u_nnz = tracker.upper_nnz;
  // _csr_from_rows: f_nnz; route loop: f_nnz; _column_index: f_nnz;
  // lower _triangular_pattern: f_nnz + 2*l_nnz; upper (if LU): f_nnz + 2*u_nnz.
  const int64_t tail_work =
      3 * f_nnz + (f_nnz + 2 * l_nnz) + (tracker.is_cholesky ? 0 : (f_nnz + 2 * u_nnz));
  if (!tracker.add_work(tail_work)) return publish_refusal();

  out->factor_nnz = f_nnz;
  out->strictly_lower_nnz = sl_nnz;
  out->lower_nnz = l_nnz;
  out->upper_nnz = u_nnz;
  out->factor_bytes = tracker.factor_bytes;
  out->symbolic_work = tracker.symbolic_work;

  // Check caller output capacities before writing.
  if (out->factor_capacity < f_nnz || out->strictly_lower_capacity < sl_nnz ||
      out->lower_capacity < l_nnz || (!tracker.is_cholesky && out->upper_capacity < u_nnz)) {
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  if (out->factor_indptr == nullptr || out->column_offsets == nullptr ||
      out->lower_indptr == nullptr || (!tracker.is_cholesky && out->upper_indptr == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (size > 0 && out->diagonal_positions == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (f_nnz > 0 && (out->factor_indices == nullptr || out->factor_rows == nullptr ||
                    out->input_positions == nullptr || out->input_conjugate == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (sl_nnz > 0 && out->column_positions == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (l_nnz > 0 && (out->lower_indices == nullptr || out->lower_positions == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (!tracker.is_cholesky && u_nnz > 0 &&
      (out->upper_indices == nullptr || out->upper_positions == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  // Emit sorted CSR, routes, diagonal, lower/upper patterns, and column index.
  out->factor_indptr[0] = 0;
  out->lower_indptr[0] = 0;
  if (!tracker.is_cholesky) out->upper_indptr[0] = 0;
  std::vector<int64_t> col_sl_counts(sn, 0);
  std::vector<int64_t> sorted_cols;
  int64_t f_pos = 0;
  int64_t l_pos = 0;
  int64_t u_pos = 0;
  int64_t row_width = 0;
  int64_t upper_width = 0;

  for (int64_t r = 0; r < size; ++r) {
    sorted_cols.clear();
    for (const auto& [col, _] : rows[static_cast<std::size_t>(r)]) {
      sorted_cols.push_back(col);
    }
    std::sort(sorted_cols.begin(), sorted_cols.end());
    const auto r_len = static_cast<int64_t>(sorted_cols.size());
    if (r_len > row_width) row_width = r_len;

    for (int64_t col : sorted_cols) {
      out->factor_indices[f_pos] = col;
      out->factor_rows[f_pos] = r;
      const auto it = entries.find(pack_key(r, col));
      if (it != entries.end()) {
        out->input_positions[f_pos] = it->second.pos;
        out->input_conjugate[f_pos] = it->second.conj;
      } else {
        out->input_positions[f_pos] = -1;
        out->input_conjugate[f_pos] = 0;
      }
      if (col == r) {
        out->diagonal_positions[r] = f_pos;
      }
      if (col < r) {
        ++col_sl_counts[static_cast<std::size_t>(col)];
      }
      if (col <= r) {
        out->lower_indices[l_pos] = col;
        out->lower_positions[l_pos] = f_pos;
        ++l_pos;
      }
      if (!tracker.is_cholesky && col >= r) {
        out->upper_indices[u_pos] = col;
        out->upper_positions[u_pos] = f_pos;
        ++u_pos;
      }
      ++f_pos;
    }
    out->factor_indptr[r + 1] = f_pos;
    out->lower_indptr[r + 1] = l_pos;
    if (!tracker.is_cholesky) out->upper_indptr[r + 1] = u_pos;
    const int64_t uw = out->factor_indptr[r + 1] - out->diagonal_positions[r] - 1;
    if (uw > upper_width) upper_width = uw;
  }

  // Strictly lower CSC column_offsets and column_positions (preserving ascending row order).
  out->column_offsets[0] = 0;
  int64_t column_width = 0;
  for (int64_t c = 0; c < size; ++c) {
    const int64_t cnt = col_sl_counts[static_cast<std::size_t>(c)];
    if (cnt > column_width) column_width = cnt;
    out->column_offsets[c + 1] = out->column_offsets[c] + cnt;
  }
  std::vector<int64_t> col_cursor(out->column_offsets, out->column_offsets + size);
  for (int64_t p = 0; p < f_nnz; ++p) {
    const int64_t r = out->factor_rows[p];
    const int64_t c = out->factor_indices[p];
    if (c < r) {
      out->column_positions[col_cursor[static_cast<std::size_t>(c)]++] = p;
    }
  }

  int64_t flops = 0;
  for (int64_t k = 0; k < size; ++k) {
    const int64_t below_k = col_sl_counts[static_cast<std::size_t>(k)];
    const int64_t upd_k =
        tracker.is_cholesky
            ? (below_k * (below_k + 1)) / 2
            : below_k * (out->factor_indptr[k + 1] - out->diagonal_positions[k] - 1);
    flops += below_k + 2 * upd_k;
  }
  out->row_width = row_width;
  out->column_width = column_width;
  out->upper_width = upper_width;
  out->factor_flops = flops;
  return PHX_COMPUTE_OK;
}

int32_t sparse_triangular_levels_impl(int64_t size, const int64_t* indptr, const int64_t* indices,
                                      int64_t nnz, int32_t is_upper, int32_t unit_diagonal,
                                      phx_sparse_triangular_levels_out* out) {
  if (!validate_csr_square(size, indptr, indices, nnz) || out == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  out->validation_error = 0;
  out->validation_row = -1;
  if (out->transpose_indptr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (size > 0 &&
      (out->diagonal_positions == nullptr || out->row_levels == nullptr ||
       out->level_schedule == nullptr || out->transpose_diagonal_positions == nullptr ||
       out->transpose_row_levels == nullptr || out->transpose_level_schedule == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nnz > 0 &&
      (out->row_indices == nullptr || out->transpose_indices == nullptr ||
       out->transpose_row_indices == nullptr || out->transpose_value_positions == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  if (size == 0) {
    out->transpose_indptr[0] = 0;
    out->number_levels = 0;
    out->transpose_number_levels = 0;
    out->row_width = 0;
    out->transpose_row_width = 0;
    out->schedule_steps = 0;
    out->schedule_block = 1;
    out->transpose_schedule_steps = 0;
    out->transpose_schedule_block = 1;
    return PHX_COMPUTE_OK;
  }

  const bool upper = (is_upper != 0);
  const bool unit = (unit_diagonal != 0);
  const auto sn = static_cast<std::size_t>(size);

  // Validate sortedness, triangle bounds, and diagonal presence; compute row_indices & counts.
  std::vector<int64_t> t_counts(sn, 0);
  int64_t row_width = 0;
  for (int64_t r = 0; r < size; ++r) {
    const int64_t start = indptr[r];
    const int64_t stop = indptr[r + 1];
    const int64_t len = stop - start;
    if (len > row_width) row_width = len;
    int64_t diag_pos = -1;
    for (int64_t p = start; p < stop; ++p) {
      const int64_t col = indices[p];
      if (p > start && col <= indices[p - 1]) {
        out->validation_error = 3;
        out->validation_row = r;
        return PHX_COMPUTE_INVALID_INPUT;
      }
      if ((!upper && col > r) || (upper && col < r)) {
        out->validation_error = 1;
        out->validation_row = r;
        return PHX_COMPUTE_INVALID_INPUT;
      }
      if (col == r) diag_pos = p;
      out->row_indices[p] = r;
      ++t_counts[static_cast<std::size_t>(col)];
    }
    if (diag_pos == -1 && !unit) {
      out->validation_error = 2;
      out->validation_row = r;
      return PHX_COMPUTE_INVALID_INPUT;
    }
    out->diagonal_positions[r] = diag_pos;
  }

  // Forward levels.
  int32_t max_level = -1;
  if (!upper) {
    for (int64_t r = 0; r < size; ++r) {
      int32_t dep = -1;
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t c = indices[p];
        if (c < r && out->row_levels[c] > dep) dep = out->row_levels[c];
      }
      out->row_levels[r] = dep + 1;
      if (out->row_levels[r] > max_level) max_level = out->row_levels[r];
    }
  } else {
    for (int64_t r = size - 1; r >= 0; --r) {
      int32_t dep = -1;
      for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
        const int64_t c = indices[p];
        if (c > r && out->row_levels[c] > dep) dep = out->row_levels[c];
      }
      out->row_levels[r] = dep + 1;
      if (out->row_levels[r] > max_level) max_level = out->row_levels[r];
    }
  }
  out->number_levels = static_cast<int64_t>(max_level) + 1;
  out->row_width = row_width;
  build_level_schedule(size, out->row_levels, row_width, out->level_schedule, out->schedule_steps,
                       out->schedule_block);

  // Transpose CSR in O(n + nnz) preserving sorted column order.
  out->transpose_indptr[0] = 0;
  int64_t t_row_width = 0;
  for (int64_t c = 0; c < size; ++c) {
    const int64_t cnt = t_counts[static_cast<std::size_t>(c)];
    if (cnt > t_row_width) t_row_width = cnt;
    out->transpose_indptr[c + 1] = out->transpose_indptr[c] + cnt;
  }
  std::vector<int64_t> cursor(out->transpose_indptr, out->transpose_indptr + size);
  for (int64_t r = 0; r < size; ++r) {
    for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
      const int64_t c = indices[p];
      const int64_t dst = cursor[static_cast<std::size_t>(c)]++;
      out->transpose_indices[dst] = r;
      out->transpose_row_indices[dst] = c;
      out->transpose_value_positions[dst] = p;
    }
  }

  for (int64_t r = 0; r < size; ++r) {
    int64_t diag_pos = -1;
    for (int64_t p = out->transpose_indptr[r]; p < out->transpose_indptr[r + 1]; ++p) {
      if (out->transpose_indices[p] == r) {
        diag_pos = p;
        break;
      }
    }
    out->transpose_diagonal_positions[r] = diag_pos;
  }

  // Transpose levels (transpose of lower is upper, and vice versa).
  int32_t t_max_level = -1;
  if (upper) {
    // Transpose is lower.
    for (int64_t r = 0; r < size; ++r) {
      int32_t dep = -1;
      for (int64_t p = out->transpose_indptr[r]; p < out->transpose_indptr[r + 1]; ++p) {
        const int64_t c = out->transpose_indices[p];
        if (c < r && out->transpose_row_levels[c] > dep) dep = out->transpose_row_levels[c];
      }
      out->transpose_row_levels[r] = dep + 1;
      if (out->transpose_row_levels[r] > t_max_level) t_max_level = out->transpose_row_levels[r];
    }
  } else {
    // Transpose is upper.
    for (int64_t r = size - 1; r >= 0; --r) {
      int32_t dep = -1;
      for (int64_t p = out->transpose_indptr[r]; p < out->transpose_indptr[r + 1]; ++p) {
        const int64_t c = out->transpose_indices[p];
        if (c > r && out->transpose_row_levels[c] > dep) dep = out->transpose_row_levels[c];
      }
      out->transpose_row_levels[r] = dep + 1;
      if (out->transpose_row_levels[r] > t_max_level) t_max_level = out->transpose_row_levels[r];
    }
  }
  out->transpose_number_levels = static_cast<int64_t>(t_max_level) + 1;
  out->transpose_row_width = t_row_width;
  build_level_schedule(size, out->transpose_row_levels, t_row_width, out->transpose_level_schedule,
                       out->transpose_schedule_steps, out->transpose_schedule_block);
  return PHX_COMPUTE_OK;
}

int32_t sparse_ata_kkt_pattern_impl(int64_t n, int64_t m, int64_t num_zero_rows,
                                    const int64_t* zero_rows, const int64_t* a_rows,
                                    const int64_t* a_cols, const int64_t* a_edges, int64_t a_nnz,
                                    const int64_t* q_rows, const int64_t* q_cols, int64_t q_nnz,
                                    int64_t num_blocks, const int64_t* block_starts,
                                    const int64_t* block_stops, const int32_t* block_kinds,
                                    int64_t max_symbolic_work, phx_sparse_ata_kkt_out* out) {
  if (n < 0 || m < 0 || num_zero_rows < 0 || a_nnz < 0 || q_nnz < 0 || num_blocks < 0 ||
      max_symbolic_work < 1 || out == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (out->entry_capacity < 0 || out->product_capacity < 0 || out->constraint_capacity < 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (num_zero_rows > 0 && zero_rows == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (a_nnz > 0 && (a_rows == nullptr || a_cols == nullptr || a_edges == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (q_nnz > 0 && (q_rows == nullptr || q_cols == nullptr)) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (num_blocks > 0 &&
      (block_starts == nullptr || block_stops == nullptr || block_kinds == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (n > kMaxI32 || num_zero_rows > kMaxI32 || n > kMaxI32 - num_zero_rows) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  out->work_exceeded = 0;
  const int64_t size = n + num_zero_rows;
  if (size > 0 && size > std::numeric_limits<int64_t>::max() / size) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  // Map zero rows.
  std::vector<int64_t> zero_index(static_cast<std::size_t>(m), -1);
  for (int64_t i = 0; i < num_zero_rows; ++i) {
    const int64_t r = zero_rows[i];
    if (r < 0 || r >= m) return PHX_COMPUTE_INVALID_ARGUMENT;
    zero_index[static_cast<std::size_t>(r)] = i;
  }

  // Stable row groups of A.
  std::vector<int64_t> row_counts(static_cast<std::size_t>(m), 0);
  for (int64_t p = 0; p < a_nnz; ++p) {
    if (a_rows[p] < 0 || a_rows[p] >= m || a_cols[p] < 0 || a_cols[p] >= n || a_edges[p] < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (a_edges[p] > kMaxI32) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    ++row_counts[static_cast<std::size_t>(a_rows[p])];
  }
  std::vector<int64_t> row_ptr(static_cast<std::size_t>(m + 1), 0);
  for (int64_t r = 0; r < m; ++r) {
    row_ptr[static_cast<std::size_t>(r + 1)] =
        row_ptr[static_cast<std::size_t>(r)] + row_counts[static_cast<std::size_t>(r)];
  }
  std::vector<int64_t> grouped_cols(static_cast<std::size_t>(a_nnz));
  std::vector<int64_t> grouped_edges(static_cast<std::size_t>(a_nnz));
  std::vector<int64_t> cursor = row_ptr;
  for (int64_t p = 0; p < a_nnz; ++p) {
    const auto r = static_cast<std::size_t>(a_rows[p]);
    const auto dst = static_cast<std::size_t>(cursor[r]++);
    grouped_cols[dst] = a_cols[p];
    grouped_edges[dst] = a_edges[p];
  }

  // First check exact work budget in canonical block/row/pair order.
  int64_t work = 0;
  auto add_work = [&](int64_t left_cnt, int64_t right_cnt) noexcept -> bool {
    if (left_cnt == 0 || right_cnt == 0) return true;
    const int64_t remaining = max_symbolic_work - work;
    if (left_cnt > remaining / right_cnt) {
      const int64_t max_rem = std::numeric_limits<int64_t>::max() - work;
      out->total_work = (left_cnt > max_rem / right_cnt) ? std::numeric_limits<int64_t>::max()
                                                         : (work + left_cnt * right_cnt);
      out->work_exceeded = 1;
      return false;
    }
    work += left_cnt * right_cnt;
    return true;
  };
  for (int64_t b = 0; b < num_blocks; ++b) {
    if (block_kinds[b] < 0 || block_kinds[b] > 2) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (block_kinds[b] == 0) continue;  // ZeroCone
    const int64_t b_start = block_starts[b];
    const int64_t b_stop = block_stops[b];
    if (b_start < 0 || b_stop < b_start || b_stop > m) return PHX_COMPUTE_INVALID_ARGUMENT;
    const bool orthant = (block_kinds[b] == 1);
    for (int64_t rl = b_start; rl < b_stop; ++rl) {
      const int64_t l_sz = row_counts[static_cast<std::size_t>(rl)];
      if (orthant) {
        if (!add_work(l_sz, l_sz)) return PHX_COMPUTE_CAPACITY_EXCEEDED;
      } else {
        for (int64_t rr = b_start; rr < b_stop; ++rr) {
          if (!add_work(l_sz, row_counts[static_cast<std::size_t>(rr)])) {
            return PHX_COMPUTE_CAPACITY_EXCEEDED;
          }
        }
      }
    }
  }
  out->total_work = work;

  // Build product routes (bounded by work <= max_symbolic_work).
  std::vector<int64_t> prod_keys;
  std::vector<int32_t> prod_left;
  std::vector<int32_t> prod_right;
  std::vector<int32_t> prod_weights;
  prod_keys.reserve(static_cast<std::size_t>(work));
  prod_left.reserve(static_cast<std::size_t>(work));
  prod_right.reserve(static_cast<std::size_t>(work));
  prod_weights.reserve(static_cast<std::size_t>(work));

  int64_t weight_cursor = 0;
  for (int64_t b = 0; b < num_blocks; ++b) {
    if (block_kinds[b] == 0) continue;
    const int64_t b_start = block_starts[b];
    const int64_t b_stop = block_stops[b];
    const int64_t dim = b_stop - b_start;
    const bool orthant = (block_kinds[b] == 1);
    if (orthant) {
      if (dim > kMaxI32 - weight_cursor) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    } else if (dim > 0 && (dim > kMaxI32 || dim > (kMaxI32 - weight_cursor) / dim)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    for (int64_t local_l = 0; local_l < dim; ++local_l) {
      const int64_t rl = b_start + local_l;
      const int64_t ls = row_ptr[static_cast<std::size_t>(rl)];
      const int64_t le = row_ptr[static_cast<std::size_t>(rl + 1)];
      if (orthant) {
        const auto w_idx = static_cast<int32_t>(weight_cursor + local_l);
        for (int64_t i = ls; i < le; ++i) {
          const int64_t cl = grouped_cols[static_cast<std::size_t>(i)];
          const auto el = static_cast<int32_t>(grouped_edges[static_cast<std::size_t>(i)]);
          for (int64_t j = ls; j < le; ++j) {
            prod_keys.push_back(cl * size + grouped_cols[static_cast<std::size_t>(j)]);
            prod_left.push_back(el);
            prod_right.push_back(static_cast<int32_t>(grouped_edges[static_cast<std::size_t>(j)]));
            prod_weights.push_back(w_idx);
          }
        }
      } else {
        for (int64_t local_r = 0; local_r < dim; ++local_r) {
          const int64_t rr = b_start + local_r;
          const int64_t rs = row_ptr[static_cast<std::size_t>(rr)];
          const int64_t re = row_ptr[static_cast<std::size_t>(rr + 1)];
          if (ls == le || rs == re) continue;
          const auto w_idx = static_cast<int32_t>(weight_cursor + local_l * dim + local_r);
          for (int64_t i = ls; i < le; ++i) {
            const int64_t cl = grouped_cols[static_cast<std::size_t>(i)];
            const auto el = static_cast<int32_t>(grouped_edges[static_cast<std::size_t>(i)]);
            for (int64_t j = rs; j < re; ++j) {
              prod_keys.push_back(cl * size + grouped_cols[static_cast<std::size_t>(j)]);
              prod_left.push_back(el);
              prod_right.push_back(
                  static_cast<int32_t>(grouped_edges[static_cast<std::size_t>(j)]));
              prod_weights.push_back(w_idx);
            }
          }
        }
      }
    }
    weight_cursor += orthant ? dim : (dim * dim);
  }

  // Constraint keys: [zero_targets * size + zero_cols, zero_cols * size + zero_targets].
  std::vector<int64_t> z_targets;
  std::vector<int64_t> z_cols;
  std::vector<int32_t> z_edges;
  for (int64_t p = 0; p < a_nnz; ++p) {
    const int64_t zi = zero_index[static_cast<std::size_t>(a_rows[p])];
    if (zi >= 0) {
      z_targets.push_back(n + zi);
      z_cols.push_back(a_cols[p]);
      z_edges.push_back(static_cast<int32_t>(a_edges[p]));
    }
  }
  const auto n_z = static_cast<int64_t>(z_edges.size());
  std::vector<int64_t> constraint_keys;
  constraint_keys.reserve(static_cast<std::size_t>(2 * n_z));
  for (int64_t i = 0; i < n_z; ++i) {
    constraint_keys.push_back(z_targets[static_cast<std::size_t>(i)] * size +
                              z_cols[static_cast<std::size_t>(i)]);
  }
  for (int64_t i = 0; i < n_z; ++i) {
    constraint_keys.push_back(z_cols[static_cast<std::size_t>(i)] * size +
                              z_targets[static_cast<std::size_t>(i)]);
  }

  // Collect all keys and deduplicate.
  std::vector<int64_t> all_keys;
  all_keys.reserve(static_cast<std::size_t>(q_nnz) + prod_keys.size() + constraint_keys.size() +
                   static_cast<std::size_t>(size));
  for (int64_t p = 0; p < q_nnz; ++p) {
    if (q_rows[p] < 0 || q_rows[p] >= n || q_cols[p] < 0 || q_cols[p] >= n) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    all_keys.push_back(q_rows[p] * size + q_cols[p]);
  }
  all_keys.insert(all_keys.end(), prod_keys.begin(), prod_keys.end());
  all_keys.insert(all_keys.end(), constraint_keys.begin(), constraint_keys.end());
  for (int64_t i = 0; i < size; ++i) {
    all_keys.push_back(i * size + i);
  }
  std::sort(all_keys.begin(), all_keys.end());
  all_keys.erase(std::unique(all_keys.begin(), all_keys.end()), all_keys.end());

  const auto num_entries = static_cast<int64_t>(all_keys.size());
  const auto num_products = static_cast<int64_t>(prod_keys.size());
  const auto num_constraints = static_cast<int64_t>(constraint_keys.size());
  if (num_entries > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  out->num_entries = num_entries;
  out->num_products = num_products;
  out->num_constraints = num_constraints;

  if (out->entry_capacity < num_entries || out->product_capacity < num_products ||
      out->constraint_capacity < num_constraints) {
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  if ((num_entries > 0 && (out->entry_rows == nullptr || out->entry_columns == nullptr)) ||
      (q_nnz > 0 && out->quadratic_positions == nullptr) ||
      (num_products > 0 && (out->product_positions == nullptr || out->product_left == nullptr ||
                            out->product_right == nullptr || out->product_weights == nullptr)) ||
      (num_constraints > 0 &&
       (out->constraint_positions == nullptr || out->constraint_edges == nullptr)) ||
      (n > 0 && out->primal_diagonal == nullptr) ||
      (num_zero_rows > 0 && out->dual_diagonal == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  auto locate = [&](int64_t key) noexcept -> int32_t {
    return static_cast<int32_t>(std::lower_bound(all_keys.begin(), all_keys.end(), key) -
                                all_keys.begin());
  };

  for (int64_t k = 0; k < num_entries; ++k) {
    const int64_t key = all_keys[static_cast<std::size_t>(k)];
    out->entry_rows[k] = static_cast<int32_t>(key / size);
    out->entry_columns[k] = static_cast<int32_t>(key % size);
  }
  for (int64_t p = 0; p < q_nnz; ++p) {
    out->quadratic_positions[p] = locate(q_rows[p] * size + q_cols[p]);
  }
  for (int64_t p = 0; p < num_products; ++p) {
    const auto sp = static_cast<std::size_t>(p);
    out->product_positions[p] = locate(prod_keys[sp]);
    out->product_left[p] = prod_left[sp];
    out->product_right[p] = prod_right[sp];
    out->product_weights[p] = prod_weights[sp];
  }
  for (int64_t p = 0; p < num_constraints; ++p) {
    out->constraint_positions[p] = locate(constraint_keys[static_cast<std::size_t>(p)]);
    out->constraint_edges[p] = z_edges[static_cast<std::size_t>(p % n_z)];
  }
  for (int64_t i = 0; i < n; ++i) {
    out->primal_diagonal[i] = locate(i * size + i);
  }
  for (int64_t i = 0; i < num_zero_rows; ++i) {
    const int64_t idx = n + i;
    out->dual_diagonal[i] = locate(idx * size + idx);
  }
  return PHX_COMPUTE_OK;
}

int32_t sparse_augmented_kkt_pattern_impl(int64_t n, int64_t nc, int64_t nd,
                                          const int32_t* equality_indices,
                                          const int32_t* general_indices, const int32_t* h_rows,
                                          const int32_t* h_cols, int64_t h_nnz,
                                          const int32_t* j_rows, const int32_t* j_cols,
                                          int64_t j_nnz, phx_sparse_augmented_kkt_out* out) {
  if (n < 0 || nc < 0 || nd < 0 || h_nnz < 0 || j_nnz < 0 || out == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (out->entry_capacity < 0 || out->equality_capacity < 0 || out->general_capacity < 0) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (nc > 0 && equality_indices == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (nd > 0 && general_indices == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (h_nnz > 0 && (h_rows == nullptr || h_cols == nullptr)) return PHX_COMPUTE_INVALID_ARGUMENT;
  if (j_nnz > 0 && (j_rows == nullptr || j_cols == nullptr)) return PHX_COMPUTE_INVALID_ARGUMENT;

  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (n > kMaxI32 || nc > kMaxI32 || nd > kMaxI32 || j_nnz > kMaxI32 || nd > kMaxI32 - n ||
      nc > kMaxI32 - (n + nd) || nd > kMaxI32 - (n + nd + nc)) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  const int64_t slack_offset = n;
  const int64_t eq_offset = n + nd;
  const int64_t gen_offset = eq_offset + nc;
  const int64_t dim = gen_offset + nd;
  if (dim > 0 && dim > std::numeric_limits<int64_t>::max() / dim) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }

  FlatHashMap<int32_t, int64_t> eq_lookup(static_cast<std::size_t>(nc));
  for (int64_t i = 0; i < nc; ++i)
    eq_lookup.emplace(equality_indices[i], i);
  FlatHashMap<int32_t, int64_t> gen_lookup(static_cast<std::size_t>(nd));
  for (int64_t i = 0; i < nd; ++i)
    gen_lookup.emplace(general_indices[i], i);

  std::vector<int64_t> keys;
  keys.reserve(static_cast<std::size_t>(h_nnz + dim + 2 * j_nnz + 2 * nd));
  for (int64_t p = 0; p < h_nnz; ++p) {
    if (h_rows[p] < 0 || h_rows[p] >= n || h_cols[p] < 0 || h_cols[p] >= n) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    keys.push_back(static_cast<int64_t>(h_rows[p]) * dim + static_cast<int64_t>(h_cols[p]));
  }
  for (int64_t i = 0; i < dim; ++i) {
    keys.push_back(i * dim + i);
  }

  struct Route {
    int32_t src;
    int64_t r;
    int64_t c;
  };
  std::vector<Route> eq_routes;
  std::vector<Route> gen_routes;
  for (int64_t p = 0; p < j_nnz; ++p) {
    const int32_t c_id = j_rows[p];
    const int64_t var = static_cast<int64_t>(j_cols[p]);
    if (var < 0 || var >= n) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (auto it = eq_lookup.find(c_id); it != eq_lookup.end()) {
      const int64_t r = eq_offset + it->second;
      keys.push_back(r * dim + var);
      keys.push_back(var * dim + r);
      eq_routes.push_back({static_cast<int32_t>(p), r, var});
    }
    if (auto it = gen_lookup.find(c_id); it != gen_lookup.end()) {
      const int64_t r = gen_offset + it->second;
      keys.push_back(r * dim + var);
      keys.push_back(var * dim + r);
      gen_routes.push_back({static_cast<int32_t>(p), r, var});
    }
  }
  for (int64_t i = 0; i < nd; ++i) {
    const int64_t s = slack_offset + i;
    const int64_t g = gen_offset + i;
    keys.push_back(s * dim + g);
    keys.push_back(g * dim + s);
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  const auto num_entries = static_cast<int64_t>(keys.size());
  const auto num_eq = static_cast<int64_t>(eq_routes.size() * 2);
  const auto num_gen = static_cast<int64_t>(gen_routes.size() * 2);
  if (num_entries > kMaxI32) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  out->num_entries = num_entries;
  out->num_equality_entries = num_eq;
  out->num_general_entries = num_gen;

  if (out->entry_capacity < num_entries || out->equality_capacity < num_eq ||
      out->general_capacity < num_gen) {
    return PHX_COMPUTE_CAPACITY_EXCEEDED;
  }
  if ((num_entries > 0 && (out->entry_rows == nullptr || out->entry_columns == nullptr)) ||
      (h_nnz > 0 && out->hessian_positions == nullptr) ||
      (num_eq > 0 && (out->equality_jacobian_positions == nullptr ||
                      out->equality_jacobian_sources == nullptr)) ||
      (num_gen > 0 &&
       (out->general_jacobian_positions == nullptr || out->general_jacobian_sources == nullptr)) ||
      (n > 0 && out->primal_diagonal_positions == nullptr) ||
      (nd > 0 &&
       (out->slack_diagonal_positions == nullptr || out->general_dual_diag_positions == nullptr ||
        out->slack_constraint_positions == nullptr)) ||
      (nc > 0 && out->equality_dual_diag_positions == nullptr)) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }

  auto locate = [&](int64_t r, int64_t c) noexcept -> int32_t {
    const int64_t key = r * dim + c;
    return static_cast<int32_t>(std::lower_bound(keys.begin(), keys.end(), key) - keys.begin());
  };

  for (int64_t k = 0; k < num_entries; ++k) {
    const int64_t key = keys[static_cast<std::size_t>(k)];
    out->entry_rows[k] = static_cast<int32_t>(key / dim);
    out->entry_columns[k] = static_cast<int32_t>(key % dim);
  }
  for (int64_t p = 0; p < h_nnz; ++p) {
    out->hessian_positions[p] = locate(h_rows[p], h_cols[p]);
  }
  int64_t eq_pos = 0;
  for (const Route& rt : eq_routes) {
    out->equality_jacobian_positions[eq_pos] = locate(rt.r, rt.c);
    out->equality_jacobian_sources[eq_pos] = rt.src;
    ++eq_pos;
    out->equality_jacobian_positions[eq_pos] = locate(rt.c, rt.r);
    out->equality_jacobian_sources[eq_pos] = rt.src;
    ++eq_pos;
  }
  int64_t gen_pos = 0;
  for (const Route& rt : gen_routes) {
    out->general_jacobian_positions[gen_pos] = locate(rt.r, rt.c);
    out->general_jacobian_sources[gen_pos] = rt.src;
    ++gen_pos;
    out->general_jacobian_positions[gen_pos] = locate(rt.c, rt.r);
    out->general_jacobian_sources[gen_pos] = rt.src;
    ++gen_pos;
  }
  for (int64_t i = 0; i < n; ++i) {
    out->primal_diagonal_positions[i] = locate(i, i);
  }
  for (int64_t i = 0; i < nd; ++i) {
    out->slack_diagonal_positions[i] = locate(slack_offset + i, slack_offset + i);
    out->general_dual_diag_positions[i] = locate(gen_offset + i, gen_offset + i);
    out->slack_constraint_positions[2 * i] = locate(slack_offset + i, gen_offset + i);
    out->slack_constraint_positions[2 * i + 1] = locate(gen_offset + i, slack_offset + i);
  }
  for (int64_t i = 0; i < nc; ++i) {
    out->equality_dual_diag_positions[i] = locate(eq_offset + i, eq_offset + i);
  }
  return PHX_COMPUTE_OK;
}

}  // namespace phx::compute::sparse
