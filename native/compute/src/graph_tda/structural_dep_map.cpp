//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 1 (Graph & TDA — CSR): Flat CSR sorted-vector DependencyMap store and
// bulk structural sparsity propagation kernels for JAXPR interpretation.
#include "phx_graph_tda_csr.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "base/capi_guard.hpp"

namespace {

struct DepArray {
  std::vector<int64_t> offsets;  // length = size + 1
  std::vector<int32_t> indices;  // sorted unique per element

  int64_t size() const noexcept { return static_cast<int64_t>(offsets.size()) - 1; }
};

}  // namespace

struct phx_dep_store {
  std::vector<DepArray> arrays;
};

namespace {

using phx::compute::addressable;
using phx::compute::checked_mul_size;
using phx::compute::guarded;

inline const DepArray* get_array(const phx_dep_store* store, int32_t id) noexcept {
  if (store == nullptr || id < 0 || static_cast<std::size_t>(id) >= store->arrays.size()) {
    return nullptr;
  }
  return &store->arrays[static_cast<std::size_t>(id)];
}

inline int32_t store_array(phx_dep_store* store, DepArray&& arr, int32_t* out_id) {
  if (store->arrays.size() >= static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
    return PHX_COMPUTE_INDEX_RANGE_ERROR;
  }
  const auto id = static_cast<int32_t>(store->arrays.size());
  store->arrays.push_back(std::move(arr));
  *out_id = id;
  return PHX_COMPUTE_OK;
}

inline bool compute_numel(int32_t ndim, const int64_t* shape, int64_t& out_numel) noexcept {
  if (ndim < 0) return false;
  if (ndim == 0) {
    out_numel = 1;
    return true;
  }
  if (shape == nullptr) return false;
  std::size_t prod = 1;
  for (int32_t d = 0; d < ndim; ++d) {
    if (shape[d] < 0) return false;
    if (!checked_mul_size(prod, static_cast<std::size_t>(shape[d]), prod)) {
      return false;
    }
  }
  if (prod > static_cast<std::size_t>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  out_numel = static_cast<int64_t>(prod);
  return true;
}

inline std::vector<int64_t> row_strides(int32_t ndim, const int64_t* shape) {
  std::vector<int64_t> strides(static_cast<std::size_t>(ndim), 1);
  for (int32_t d = ndim - 1; d > 0; --d) {
    strides[static_cast<std::size_t>(d - 1)] =
        strides[static_cast<std::size_t>(d)] * shape[static_cast<std::size_t>(d)];
  }
  return strides;
}

inline void append_element(const DepArray& src, int64_t elem, std::vector<int32_t>& dst) {
  const auto eu = static_cast<std::size_t>(elem);
  const auto b = static_cast<std::size_t>(src.offsets[eu]);
  const auto e = static_cast<std::size_t>(src.offsets[eu + 1]);
  dst.insert(dst.end(), src.indices.begin() + static_cast<std::ptrdiff_t>(b),
             src.indices.begin() + static_cast<std::ptrdiff_t>(e));
}

inline void merge_sorted_two(const DepArray& a, int64_t elem_a, const DepArray& b, int64_t elem_b,
                             std::vector<int32_t>& dst) {
  const auto au = static_cast<std::size_t>(elem_a);
  const auto bu = static_cast<std::size_t>(elem_b);
  auto ia = static_cast<std::size_t>(a.offsets[au]);
  const auto ea = static_cast<std::size_t>(a.offsets[au + 1]);
  auto ib = static_cast<std::size_t>(b.offsets[bu]);
  const auto eb = static_cast<std::size_t>(b.offsets[bu + 1]);
  while (ia < ea && ib < eb) {
    const int32_t va = a.indices[ia];
    const int32_t vb = b.indices[ib];
    if (va < vb) {
      dst.push_back(va);
      ++ia;
    } else if (vb < va) {
      dst.push_back(vb);
      ++ib;
    } else {
      dst.push_back(va);
      ++ia;
      ++ib;
    }
  }
  while (ia < ea)
    dst.push_back(a.indices[ia++]);
  while (ib < eb)
    dst.push_back(b.indices[ib++]);
}

inline void sort_unique_append(std::vector<int32_t>& tmp, std::vector<int32_t>& dst) {
  if (tmp.empty()) return;
  if (tmp.size() == 1) {
    dst.push_back(tmp[0]);
    return;
  }
  std::sort(tmp.begin(), tmp.end());
  auto end = std::unique(tmp.begin(), tmp.end());
  dst.insert(dst.end(), tmp.begin(), end);
}

inline bool advance_odometer(int32_t ndim, const int64_t* shape,
                             std::vector<int64_t>& coord) noexcept {
  for (int32_t d = ndim - 1; d >= 0; --d) {
    const auto du = static_cast<std::size_t>(d);
    ++coord[du];
    if (coord[du] < shape[du]) {
      return true;
    }
    coord[du] = 0;
  }
  return false;
}

}  // namespace

extern "C" {

PHX_COMPUTE_API int32_t phx_compute_dep_store_create(phx_dep_store** out_store) {
  return guarded([&]() -> int32_t {
    if (out_store == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    auto store = std::make_unique<phx_dep_store>();
    store->arrays.reserve(64);
    *out_store = store.release();
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API void phx_compute_dep_store_destroy(phx_dep_store* store) { delete store; }

PHX_COMPUTE_API int32_t phx_compute_dep_empty(phx_dep_store* store, int64_t size, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || size < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(size + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    DepArray arr;
    arr.offsets.assign(static_cast<std::size_t>(size) + 1, 0);
    return store_array(store, std::move(arr), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_identity(phx_dep_store* store, int64_t size,
                                                 int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || size < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(size + 1, 1, sizeof(int64_t)) || size > std::numeric_limits<int32_t>::max()) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }
    const auto n = static_cast<std::size_t>(size);
    DepArray arr;
    arr.offsets.resize(n + 1);
    arr.indices.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      arr.offsets[i] = static_cast<int64_t>(i);
      arr.indices[i] = static_cast<int32_t>(i);
    }
    arr.offsets[n] = size;
    return store_array(store, std::move(arr), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_from_csr(phx_dep_store* store, int64_t size,
                                                 const int64_t* offsets, const int32_t* indices,
                                                 int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || size < 0 || offsets == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (!addressable(size + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (offsets[0] != 0) return PHX_COMPUTE_INVALID_INPUT;
    for (int64_t i = 0; i < size; ++i) {
      if (offsets[i + 1] < offsets[i]) return PHX_COMPUTE_INVALID_INPUT;
    }
    const int64_t nnz = offsets[size];
    if (!addressable(nnz, 1, sizeof(int32_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (nnz > 0 && indices == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const auto n = static_cast<std::size_t>(size);
    DepArray arr;
    arr.offsets.resize(n + 1);
    arr.offsets[0] = 0;
    arr.indices.reserve(static_cast<std::size_t>(nnz));
    std::vector<int32_t> tmp;
    for (std::size_t i = 0; i < n; ++i) {
      const int64_t b = offsets[i];
      const int64_t e = offsets[i + 1];
      tmp.assign(indices + b, indices + e);
      sort_unique_append(tmp, arr.indices);
      arr.offsets[i + 1] = static_cast<int64_t>(arr.indices.size());
    }
    return store_array(store, std::move(arr), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_to_csr_sizes(const phx_dep_store* store, int32_t array_id,
                                                     int64_t* out_size, int64_t* out_nnz) {
  return guarded([&]() -> int32_t {
    const DepArray* arr = get_array(store, array_id);
    if (arr == nullptr || out_size == nullptr || out_nnz == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    *out_size = arr->size();
    *out_nnz = static_cast<int64_t>(arr->indices.size());
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_to_csr_data(const phx_dep_store* store, int32_t array_id,
                                                    int64_t* out_offsets, int32_t* out_indices) {
  return guarded([&]() -> int32_t {
    const DepArray* arr = get_array(store, array_id);
    if (arr == nullptr || out_offsets == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!arr->indices.empty() && out_indices == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    std::copy(arr->offsets.begin(), arr->offsets.end(), out_offsets);
    if (!arr->indices.empty()) {
      std::copy(arr->indices.begin(), arr->indices.end(), out_indices);
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_to_coo_size(const phx_dep_store* store, int64_t num_arrays,
                                                    const int32_t* array_ids,
                                                    int64_t* out_total_rows, int64_t* out_nnz) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || num_arrays < 0 || out_total_rows == nullptr || out_nnz == nullptr) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_arrays > 0 && array_ids == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t total_rows = 0;
    int64_t total_nnz = 0;
    for (int64_t k = 0; k < num_arrays; ++k) {
      const DepArray* arr = get_array(store, array_ids[k]);
      if (arr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      total_rows += arr->size();
      total_nnz += static_cast<int64_t>(arr->indices.size());
    }
    *out_total_rows = total_rows;
    *out_nnz = total_nnz;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_to_coo_data(const phx_dep_store* store, int64_t num_arrays,
                                                    const int32_t* array_ids, int32_t* out_rows,
                                                    int32_t* out_cols) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || num_arrays < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (num_arrays > 0 && array_ids == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t row_base = 0;
    std::size_t cursor = 0;
    for (int64_t k = 0; k < num_arrays; ++k) {
      const DepArray* arr = get_array(store, array_ids[k]);
      if (arr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      const int64_t n = arr->size();
      if (row_base + n > std::numeric_limits<int32_t>::max()) {
        return PHX_COMPUTE_INDEX_RANGE_ERROR;
      }
      if (!arr->indices.empty() && (out_rows == nullptr || out_cols == nullptr)) {
        return PHX_COMPUTE_INVALID_ARGUMENT;
      }
      for (int64_t i = 0; i < n; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        const auto row32 = static_cast<int32_t>(row_base + i);
        for (int64_t p = arr->offsets[iu]; p < arr->offsets[iu + 1]; ++p) {
          out_rows[cursor] = row32;
          out_cols[cursor] = arr->indices[static_cast<std::size_t>(p)];
          ++cursor;
        }
      }
      row_base += n;
    }
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_any_nonempty(const phx_dep_store* store, int32_t array_id,
                                                     int32_t* out_nonempty) {
  return guarded([&]() -> int32_t {
    const DepArray* arr = get_array(store, array_id);
    if (arr == nullptr || out_nonempty == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_nonempty = arr->indices.empty() ? 0 : 1;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_equal(const phx_dep_store* store, int32_t id1, int32_t id2,
                                              int32_t* out_equal) {
  return guarded([&]() -> int32_t {
    const DepArray* a = get_array(store, id1);
    const DepArray* b = get_array(store, id2);
    if (a == nullptr || b == nullptr || out_equal == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    *out_equal = (a->offsets == b->offsets && a->indices == b->indices) ? 1 : 0;
    return PHX_COMPUTE_OK;
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_clear_mask(phx_dep_store* store, int32_t array_id,
                                                   int64_t mask_len, const uint8_t* clear_mask,
                                                   int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, array_id);
    if (src == nullptr || out_id == nullptr || mask_len != src->size()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (mask_len > 0 && clear_mask == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    const auto n = static_cast<std::size_t>(mask_len);
    DepArray out;
    out.offsets.resize(n + 1);
    out.offsets[0] = 0;
    out.indices.reserve(src->indices.size());
    for (std::size_t i = 0; i < n; ++i) {
      if (clear_mask[i] == 0) {
        append_element(*src, static_cast<int64_t>(i), out.indices);
      }
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_conservative(phx_dep_store* store, int64_t num_inputs,
                                                     const int32_t* input_ids, int64_t out_size,
                                                     int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || num_inputs < 0 || out_size < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_inputs > 0 && input_ids == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(out_size + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    std::vector<int32_t> combined;
    for (int64_t k = 0; k < num_inputs; ++k) {
      const DepArray* arr = get_array(store, input_ids[k]);
      if (arr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      combined.insert(combined.end(), arr->indices.begin(), arr->indices.end());
    }
    std::sort(combined.begin(), combined.end());
    combined.erase(std::unique(combined.begin(), combined.end()), combined.end());

    const auto n = static_cast<std::size_t>(out_size);
    std::size_t total_nnz = 0;
    if (!checked_mul_size(n, combined.size(), total_nnz)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    DepArray out;
    out.offsets.resize(n + 1);
    out.indices.reserve(total_nnz);
    out.offsets[0] = 0;
    for (std::size_t i = 0; i < n; ++i) {
      out.indices.insert(out.indices.end(), combined.begin(), combined.end());
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_elementwise_binary(
    phx_dep_store* store, int32_t id1, int32_t id2, int32_t in1_ndim, const int64_t* in1_shape,
    int32_t in2_ndim, const int64_t* in2_shape, int32_t out_ndim, const int64_t* out_shape,
    int32_t zero_d1, int32_t zero_d2, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* a = get_array(store, id1);
    const DepArray* b = get_array(store, id2);
    if (a == nullptr || b == nullptr || out_id == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    int64_t n1 = 0;
    int64_t n2 = 0;
    int64_t nout = 0;
    if (!compute_numel(in1_ndim, in1_shape, n1) || !compute_numel(in2_ndim, in2_shape, n2) ||
        !compute_numel(out_ndim, out_shape, nout)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n1 != a->size() || n2 != b->size()) return PHX_COMPUTE_INVALID_INPUT;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    const int32_t expected_ndim = std::max(in1_ndim, in2_ndim);
    if (out_ndim != expected_ndim) return PHX_COMPUTE_INVALID_INPUT;
    const int32_t pad1 = out_ndim - in1_ndim;
    const int32_t pad2 = out_ndim - in2_ndim;
    for (int32_t d = 0; d < out_ndim; ++d) {
      const int64_t d1 = (d < pad1) ? 1 : in1_shape[d - pad1];
      const int64_t d2 = (d < pad2) ? 1 : in2_shape[d - pad2];
      if (d1 != d2 && d1 != 1 && d2 != 1) return PHX_COMPUTE_INVALID_INPUT;
      const int64_t expected_dim = (d1 == 1) ? d2 : d1;
      if (out_shape[d] != expected_dim) return PHX_COMPUTE_INVALID_INPUT;
    }

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (nout == 0 || (zero_d1 != 0 && zero_d2 != 0)) {
      return store_array(store, std::move(out), out_id);
    }

    const bool in1_matches_out =
        (in1_ndim == out_ndim) &&
        (out_ndim == 0 || std::equal(in1_shape, in1_shape + in1_ndim, out_shape));
    const bool in2_matches_out =
        (in2_ndim == out_ndim) &&
        (out_ndim == 0 || std::equal(in2_shape, in2_shape + in2_ndim, out_shape));
    if ((n1 == 1 || in1_matches_out) && (n2 == 1 || in2_matches_out)) {
      out.indices.reserve(std::max(a->indices.size(), b->indices.size()));
      for (int64_t i = 0; i < nout; ++i) {
        const int64_t i1 = (n1 == 1) ? 0 : i;
        const int64_t i2 = (n2 == 1) ? 0 : i;
        if (zero_d1 != 0) {
          append_element(*b, i2, out.indices);
        } else if (zero_d2 != 0) {
          append_element(*a, i1, out.indices);
        } else {
          merge_sorted_two(*a, i1, *b, i2, out.indices);
        }
        out.offsets[static_cast<std::size_t>(i) + 1] = static_cast<int64_t>(out.indices.size());
      }
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> s1_raw = row_strides(in1_ndim, in1_shape);
    const std::vector<int64_t> s2_raw = row_strides(in2_ndim, in2_shape);
    std::vector<int64_t> s1(static_cast<std::size_t>(out_ndim), 0);
    std::vector<int64_t> s2(static_cast<std::size_t>(out_ndim), 0);
    for (int32_t d = 0; d < in1_ndim; ++d) {
      if (in1_shape[d] > 1)
        s1[static_cast<std::size_t>(pad1 + d)] = s1_raw[static_cast<std::size_t>(d)];
    }
    for (int32_t d = 0; d < in2_ndim; ++d) {
      if (in2_shape[d] > 1)
        s2[static_cast<std::size_t>(pad2 + d)] = s2_raw[static_cast<std::size_t>(d)];
    }

    std::vector<int64_t> coord(static_cast<std::size_t>(out_ndim), 0);
    for (std::size_t o = 0; o < no; ++o) {
      int64_t i1 = 0;
      int64_t i2 = 0;
      for (int32_t d = 0; d < out_ndim; ++d) {
        const auto du = static_cast<std::size_t>(d);
        i1 += coord[du] * s1[du];
        i2 += coord[du] * s2[du];
      }
      if (zero_d1 != 0) {
        append_element(*b, i2, out.indices);
      } else if (zero_d2 != 0) {
        append_element(*a, i1, out.indices);
      } else {
        merge_sorted_two(*a, i1, *b, i2, out.indices);
      }
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      (void)advance_odometer(out_ndim, out_shape, coord);
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_elementwise_nary(phx_dep_store* store, int64_t num_inputs,
                                                         const int32_t* input_ids, int64_t out_size,
                                                         int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || num_inputs < 0 || out_size < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_inputs > 0 && input_ids == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(out_size + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    std::vector<const DepArray*> inputs(static_cast<std::size_t>(num_inputs));
    for (int64_t k = 0; k < num_inputs; ++k) {
      const DepArray* arr = get_array(store, input_ids[k]);
      if (arr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      if (arr->size() != 1 && arr->size() != out_size) return PHX_COMPUTE_INVALID_INPUT;
      inputs[static_cast<std::size_t>(k)] = arr;
    }

    const auto no = static_cast<std::size_t>(out_size);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    std::vector<int32_t> tmp;
    for (int64_t i = 0; i < out_size; ++i) {
      tmp.clear();
      for (const DepArray* arr : inputs) {
        append_element(*arr, (arr->size() == 1) ? 0 : i, tmp);
      }
      sort_unique_append(tmp, out.indices);
      out.offsets[static_cast<std::size_t>(i) + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_broadcast(phx_dep_store* store, int32_t in_id,
                                                  int32_t in_ndim, const int64_t* in_shape,
                                                  int32_t out_ndim, const int64_t* out_shape,
                                                  const int32_t* broadcast_dims, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, in_id);
    if (src == nullptr || out_id == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t nin = 0;
    int64_t nout = 0;
    if (!compute_numel(in_ndim, in_shape, nin) || !compute_numel(out_ndim, out_shape, nout)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nin != src->size()) return PHX_COMPUTE_INVALID_INPUT;
    if (in_ndim > 0 && broadcast_dims == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (in_ndim > out_ndim) return PHX_COMPUTE_INVALID_INPUT;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    std::vector<uint8_t> used_out_dim(static_cast<std::size_t>(out_ndim), 0);
    for (int32_t i = 0; i < in_ndim; ++i) {
      const int32_t od = broadcast_dims[i];
      if (od < 0 || od >= out_ndim) return PHX_COMPUTE_RANGE_ERROR;
      if (used_out_dim[static_cast<std::size_t>(od)] != 0) return PHX_COMPUTE_INVALID_INPUT;
      used_out_dim[static_cast<std::size_t>(od)] = 1;
      if (in_shape[i] != 1 && in_shape[i] != out_shape[od]) return PHX_COMPUTE_INVALID_INPUT;
    }

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (nout == 0) {
      return store_array(store, std::move(out), out_id);
    }
    if (nin == 1) {
      const std::size_t k = src->indices.size();
      std::size_t total = 0;
      if (!checked_mul_size(no, k, total)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
      out.indices.reserve(total);
      for (std::size_t i = 0; i < no; ++i) {
        out.indices.insert(out.indices.end(), src->indices.begin(), src->indices.end());
        out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
      }
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> in_str = row_strides(in_ndim, in_shape);
    std::vector<int64_t> out_to_in_stride(static_cast<std::size_t>(out_ndim), 0);
    for (int32_t i = 0; i < in_ndim; ++i) {
      const int32_t od = broadcast_dims[i];
      if (in_shape[i] > 1) {
        out_to_in_stride[static_cast<std::size_t>(od)] = in_str[static_cast<std::size_t>(i)];
      }
    }

    std::vector<int64_t> coord(static_cast<std::size_t>(out_ndim), 0);
    for (std::size_t o = 0; o < no; ++o) {
      int64_t in_flat = 0;
      for (int32_t d = 0; d < out_ndim; ++d) {
        in_flat +=
            coord[static_cast<std::size_t>(d)] * out_to_in_stride[static_cast<std::size_t>(d)];
      }
      append_element(*src, in_flat, out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      (void)advance_odometer(out_ndim, out_shape, coord);
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_transpose(phx_dep_store* store, int32_t in_id, int32_t ndim,
                                                  const int64_t* in_shape,
                                                  const int32_t* permutation, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, in_id);
    if (src == nullptr || out_id == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t nin = 0;
    if (!compute_numel(ndim, in_shape, nin)) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (nin != src->size()) return PHX_COMPUTE_INVALID_INPUT;
    if (ndim > 0 && permutation == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const auto d_count = static_cast<std::size_t>(ndim);
    std::vector<int64_t> out_shape(d_count);
    std::vector<uint8_t> seen(d_count, 0);
    for (std::size_t d = 0; d < d_count; ++d) {
      const int32_t p = permutation[d];
      if (p < 0 || p >= ndim || seen[static_cast<std::size_t>(p)] != 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
      seen[static_cast<std::size_t>(p)] = 1;
      out_shape[d] = in_shape[static_cast<std::size_t>(p)];
    }

    const auto no = static_cast<std::size_t>(nin);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    out.indices.reserve(src->indices.size());
    if (no == 0) {
      return store_array(store, std::move(out), out_id);
    }
    if (ndim == 0) {
      out.indices = src->indices;
      out.offsets[1] = static_cast<int64_t>(out.indices.size());
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> in_str = row_strides(ndim, in_shape);
    std::vector<int64_t> perm_str(d_count);
    for (std::size_t d = 0; d < d_count; ++d) {
      perm_str[d] = in_str[static_cast<std::size_t>(permutation[d])];
    }

    std::vector<int64_t> coord(d_count, 0);
    for (std::size_t o = 0; o < no; ++o) {
      int64_t in_flat = 0;
      for (std::size_t d = 0; d < d_count; ++d) {
        in_flat += coord[d] * perm_str[d];
      }
      append_element(*src, in_flat, out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      (void)advance_odometer(ndim, out_shape.data(), coord);
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_slice(phx_dep_store* store, int32_t in_id, int32_t ndim,
                                              const int64_t* in_shape, const int64_t* starts,
                                              const int64_t* limits, const int64_t* strides,
                                              int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, in_id);
    if (src == nullptr || out_id == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t nin = 0;
    if (!compute_numel(ndim, in_shape, nin)) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (nin != src->size()) return PHX_COMPUTE_INVALID_INPUT;
    if (ndim > 0 && (starts == nullptr || limits == nullptr || strides == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    const auto d_count = static_cast<std::size_t>(ndim);
    std::vector<int64_t> out_shape(d_count, 0);
    for (std::size_t d = 0; d < d_count; ++d) {
      if (strides[d] <= 0 || starts[d] < 0 || limits[d] < starts[d] || limits[d] > in_shape[d]) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      const int64_t span = limits[d] - starts[d];
      out_shape[d] = (span == 0) ? 0 : ((span + strides[d] - 1) / strides[d]);
    }
    int64_t nout = 0;
    if (!compute_numel(ndim, out_shape.data(), nout)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (no == 0) {
      return store_array(store, std::move(out), out_id);
    }
    if (ndim == 0) {
      out.indices = src->indices;
      out.offsets[1] = static_cast<int64_t>(out.indices.size());
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> in_str = row_strides(ndim, in_shape);
    int64_t base_offset = 0;
    std::vector<int64_t> step_str(d_count);
    for (std::size_t d = 0; d < d_count; ++d) {
      base_offset += starts[d] * in_str[d];
      step_str[d] = strides[d] * in_str[d];
    }

    std::vector<int64_t> coord(d_count, 0);
    for (std::size_t o = 0; o < no; ++o) {
      int64_t in_flat = base_offset;
      for (std::size_t d = 0; d < d_count; ++d) {
        in_flat += coord[d] * step_str[d];
      }
      append_element(*src, in_flat, out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      (void)advance_odometer(ndim, out_shape.data(), coord);
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_reduce(phx_dep_store* store, int32_t in_id, int32_t in_ndim,
                                               const int64_t* in_shape, int32_t num_axes,
                                               const int32_t* axes, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, in_id);
    if (src == nullptr || out_id == nullptr || num_axes < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (num_axes > 0 && axes == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    int64_t nin = 0;
    if (!compute_numel(in_ndim, in_shape, nin)) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (nin != src->size()) return PHX_COMPUTE_INVALID_INPUT;

    const auto d_count = static_cast<std::size_t>(in_ndim);
    std::vector<uint8_t> reduced(d_count, 0);
    for (int32_t k = 0; k < num_axes; ++k) {
      const int32_t ax = axes[k];
      if (ax < 0 || ax >= in_ndim) return PHX_COMPUTE_RANGE_ERROR;
      reduced[static_cast<std::size_t>(ax)] = 1;
    }

    std::vector<int64_t> out_shape;
    for (std::size_t d = 0; d < d_count; ++d) {
      if (reduced[d] == 0) out_shape.push_back(in_shape[d]);
    }
    const auto out_ndim = static_cast<int32_t>(out_shape.size());
    int64_t nout = 0;
    if (!compute_numel(out_ndim, out_shape.data(), nout)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    // Full reduction to scalar.
    if (out_ndim == 0) {
      DepArray out;
      out.offsets = {0, 0};
      out.indices = src->indices;
      std::sort(out.indices.begin(), out.indices.end());
      out.indices.erase(std::unique(out.indices.begin(), out.indices.end()), out.indices.end());
      out.offsets[1] = static_cast<int64_t>(out.indices.size());
      return store_array(store, std::move(out), out_id);
    }

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (nin == 0 || no == 0) {
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> out_str = row_strides(out_ndim, out_shape.data());
    std::vector<int64_t> in_to_out_str(d_count, 0);
    std::size_t kept_pos = 0;
    for (std::size_t d = 0; d < d_count; ++d) {
      if (reduced[d] == 0) {
        in_to_out_str[d] = out_str[kept_pos++];
      }
    }

    std::vector<std::vector<int32_t>> buckets(no);
    std::vector<int64_t> coord(d_count, 0);
    for (int64_t in_flat = 0; in_flat < nin; ++in_flat) {
      int64_t out_flat = 0;
      for (std::size_t d = 0; d < d_count; ++d) {
        out_flat += coord[d] * in_to_out_str[d];
      }
      append_element(*src, in_flat, buckets[static_cast<std::size_t>(out_flat)]);
      (void)advance_odometer(in_ndim, in_shape, coord);
    }

    for (std::size_t o = 0; o < no; ++o) {
      sort_unique_append(buckets[o], out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_dot_general(
    phx_dep_store* store, int32_t lhs_id, int32_t rhs_id, int32_t lhs_ndim,
    const int64_t* lhs_shape, int32_t rhs_ndim, const int64_t* rhs_shape, int32_t n_contract,
    const int32_t* lhs_contract, const int32_t* rhs_contract, int32_t n_batch,
    const int32_t* lhs_batch, const int32_t* rhs_batch, const uint8_t* lhs_zero_mask,
    const uint8_t* rhs_zero_mask, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* lhs = get_array(store, lhs_id);
    const DepArray* rhs = get_array(store, rhs_id);
    if (lhs == nullptr || rhs == nullptr || out_id == nullptr || n_contract < 0 || n_batch < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_contract > 0 && (lhs_contract == nullptr || rhs_contract == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (n_batch > 0 && (lhs_batch == nullptr || rhs_batch == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }

    int64_t nlhs = 0;
    int64_t nrhs = 0;
    if (!compute_numel(lhs_ndim, lhs_shape, nlhs) || !compute_numel(rhs_ndim, rhs_shape, nrhs)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nlhs != lhs->size() || nrhs != rhs->size()) return PHX_COMPUTE_INVALID_INPUT;

    std::vector<uint8_t> lhs_used(static_cast<std::size_t>(lhs_ndim), 0);
    std::vector<uint8_t> rhs_used(static_cast<std::size_t>(rhs_ndim), 0);
    for (int32_t i = 0; i < n_contract; ++i) {
      const int32_t ld = lhs_contract[i];
      const int32_t rd = rhs_contract[i];
      if (ld < 0 || ld >= lhs_ndim || rd < 0 || rd >= rhs_ndim) return PHX_COMPUTE_RANGE_ERROR;
      if (lhs_used[static_cast<std::size_t>(ld)] != 0 ||
          rhs_used[static_cast<std::size_t>(rd)] != 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
      if (lhs_shape[ld] != rhs_shape[rd]) return PHX_COMPUTE_INVALID_INPUT;
      lhs_used[static_cast<std::size_t>(ld)] = 1;
      rhs_used[static_cast<std::size_t>(rd)] = 1;
    }
    for (int32_t i = 0; i < n_batch; ++i) {
      const int32_t ld = lhs_batch[i];
      const int32_t rd = rhs_batch[i];
      if (ld < 0 || ld >= lhs_ndim || rd < 0 || rd >= rhs_ndim) return PHX_COMPUTE_RANGE_ERROR;
      if (lhs_used[static_cast<std::size_t>(ld)] != 0 ||
          rhs_used[static_cast<std::size_t>(rd)] != 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
      if (lhs_shape[ld] != rhs_shape[rd]) return PHX_COMPUTE_INVALID_INPUT;
      lhs_used[static_cast<std::size_t>(ld)] = 1;
      rhs_used[static_cast<std::size_t>(rd)] = 1;
    }

    std::vector<int32_t> lhs_free;
    std::vector<int32_t> rhs_free;
    for (int32_t d = 0; d < lhs_ndim; ++d) {
      if (lhs_used[static_cast<std::size_t>(d)] == 0) lhs_free.push_back(d);
    }
    for (int32_t d = 0; d < rhs_ndim; ++d) {
      if (rhs_used[static_cast<std::size_t>(d)] == 0) rhs_free.push_back(d);
    }

    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<std::size_t>(n_batch) + lhs_free.size() + rhs_free.size());
    for (int32_t i = 0; i < n_batch; ++i)
      out_shape.push_back(lhs_shape[lhs_batch[i]]);
    for (const int32_t d : lhs_free)
      out_shape.push_back(lhs_shape[d]);
    for (const int32_t d : rhs_free)
      out_shape.push_back(rhs_shape[d]);

    const auto out_ndim = static_cast<int32_t>(out_shape.size());
    int64_t nout = 0;
    if (!compute_numel(out_ndim, out_shape.data(), nout)) return PHX_COMPUTE_INDEX_RANGE_ERROR;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    std::vector<int64_t> contract_shape(static_cast<std::size_t>(n_contract));
    for (int32_t i = 0; i < n_contract; ++i) {
      contract_shape[static_cast<std::size_t>(i)] = lhs_shape[lhs_contract[i]];
    }
    int64_t n_contract_elems = 0;
    if (!compute_numel(n_contract, contract_shape.data(), n_contract_elems)) {
      return PHX_COMPUTE_INDEX_RANGE_ERROR;
    }

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (no == 0 || n_contract_elems == 0) {
      return store_array(store, std::move(out), out_id);
    }

    const std::vector<int64_t> lhs_str = row_strides(lhs_ndim, lhs_shape);
    const std::vector<int64_t> rhs_str = row_strides(rhs_ndim, rhs_shape);

    std::vector<int64_t> out_lhs_str(static_cast<std::size_t>(out_ndim), 0);
    std::vector<int64_t> out_rhs_str(static_cast<std::size_t>(out_ndim), 0);
    std::size_t pos = 0;
    for (int32_t i = 0; i < n_batch; ++i, ++pos) {
      out_lhs_str[pos] = lhs_str[static_cast<std::size_t>(lhs_batch[i])];
      out_rhs_str[pos] = rhs_str[static_cast<std::size_t>(rhs_batch[i])];
    }
    for (const int32_t d : lhs_free) {
      out_lhs_str[pos++] = lhs_str[static_cast<std::size_t>(d)];
    }
    for (const int32_t d : rhs_free) {
      out_rhs_str[pos++] = rhs_str[static_cast<std::size_t>(d)];
    }

    std::vector<int64_t> con_lhs_str(static_cast<std::size_t>(n_contract));
    std::vector<int64_t> con_rhs_str(static_cast<std::size_t>(n_contract));
    for (int32_t i = 0; i < n_contract; ++i) {
      con_lhs_str[static_cast<std::size_t>(i)] = lhs_str[static_cast<std::size_t>(lhs_contract[i])];
      con_rhs_str[static_cast<std::size_t>(i)] = rhs_str[static_cast<std::size_t>(rhs_contract[i])];
    }

    // Precompute contracting flat offsets once so inner loop has zero coordinate math.
    std::vector<int64_t> con_lhs_off(static_cast<std::size_t>(n_contract_elems), 0);
    std::vector<int64_t> con_rhs_off(static_cast<std::size_t>(n_contract_elems), 0);
    if (n_contract > 0) {
      std::vector<int64_t> c_coord(static_cast<std::size_t>(n_contract), 0);
      for (int64_t c = 0; c < n_contract_elems; ++c) {
        int64_t loff = 0;
        int64_t roff = 0;
        for (int32_t i = 0; i < n_contract; ++i) {
          const auto iu = static_cast<std::size_t>(i);
          loff += c_coord[iu] * con_lhs_str[iu];
          roff += c_coord[iu] * con_rhs_str[iu];
        }
        con_lhs_off[static_cast<std::size_t>(c)] = loff;
        con_rhs_off[static_cast<std::size_t>(c)] = roff;
        (void)advance_odometer(n_contract, contract_shape.data(), c_coord);
      }
    }

    std::vector<int64_t> out_coord(static_cast<std::size_t>(out_ndim), 0);
    std::vector<int32_t> tmp;
    for (std::size_t o = 0; o < no; ++o) {
      int64_t lbase = 0;
      int64_t rbase = 0;
      for (int32_t d = 0; d < out_ndim; ++d) {
        const auto du = static_cast<std::size_t>(d);
        lbase += out_coord[du] * out_lhs_str[du];
        rbase += out_coord[du] * out_rhs_str[du];
      }
      tmp.clear();
      for (int64_t c = 0; c < n_contract_elems; ++c) {
        const int64_t lf = lbase + con_lhs_off[static_cast<std::size_t>(c)];
        const int64_t rf = rbase + con_rhs_off[static_cast<std::size_t>(c)];
        if ((lhs_zero_mask != nullptr && lhs_zero_mask[lf] != 0) ||
            (rhs_zero_mask != nullptr && rhs_zero_mask[rf] != 0)) {
          continue;
        }
        append_element(*lhs, lf, tmp);
        append_element(*rhs, rf, tmp);
      }
      sort_unique_append(tmp, out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      if (out_ndim > 0) {
        (void)advance_odometer(out_ndim, out_shape.data(), out_coord);
      }
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_conv(
    phx_dep_store* store, int32_t lhs_id, int32_t ndim, const int64_t* lhs_shape,
    const int64_t* out_shape, int32_t lhs_batch_dim, int32_t lhs_feature_dim,
    const int32_t* lhs_spatial_dims, int32_t out_batch_dim, int32_t out_feature_dim,
    const int32_t* out_spatial_dims, const int64_t* kernel_spatial_sizes,
    const int64_t* window_strides, const int64_t* lhs_dilation, const int64_t* rhs_dilation,
    const int64_t* pad_low, int64_t feature_group_count, int64_t batch_group_count,
    int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* lhs = get_array(store, lhs_id);
    if (lhs == nullptr || out_id == nullptr || ndim < 2 || lhs_shape == nullptr ||
        out_shape == nullptr || feature_group_count < 1 || batch_group_count < 1) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const int32_t n_spatial = ndim - 2;
    if (n_spatial > 0 &&
        (lhs_spatial_dims == nullptr || out_spatial_dims == nullptr ||
         kernel_spatial_sizes == nullptr || window_strides == nullptr || lhs_dilation == nullptr ||
         rhs_dilation == nullptr || pad_low == nullptr)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (lhs_batch_dim < 0 || lhs_batch_dim >= ndim || lhs_feature_dim < 0 ||
        lhs_feature_dim >= ndim || out_batch_dim < 0 || out_batch_dim >= ndim ||
        out_feature_dim < 0 || out_feature_dim >= ndim) {
      return PHX_COMPUTE_RANGE_ERROR;
    }
    if (lhs_batch_dim == lhs_feature_dim || out_batch_dim == out_feature_dim) {
      return PHX_COMPUTE_INVALID_INPUT;
    }

    int64_t nlhs = 0;
    int64_t nout = 0;
    if (!compute_numel(ndim, lhs_shape, nlhs) || !compute_numel(ndim, out_shape, nout)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (nlhs != lhs->size()) return PHX_COMPUTE_INVALID_INPUT;
    if (!addressable(nout + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    int64_t n_kernel = 0;
    if (!compute_numel(n_spatial, kernel_spatial_sizes, n_kernel)) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    std::vector<uint8_t> lhs_seen(static_cast<std::size_t>(ndim), 0);
    std::vector<uint8_t> out_seen(static_cast<std::size_t>(ndim), 0);
    lhs_seen[static_cast<std::size_t>(lhs_batch_dim)] = 1;
    lhs_seen[static_cast<std::size_t>(lhs_feature_dim)] = 1;
    out_seen[static_cast<std::size_t>(out_batch_dim)] = 1;
    out_seen[static_cast<std::size_t>(out_feature_dim)] = 1;
    for (int32_t i = 0; i < n_spatial; ++i) {
      if (lhs_spatial_dims[i] < 0 || lhs_spatial_dims[i] >= ndim || out_spatial_dims[i] < 0 ||
          out_spatial_dims[i] >= ndim || window_strides[i] < 1 || lhs_dilation[i] < 1 ||
          rhs_dilation[i] < 1) {
        return PHX_COMPUTE_RANGE_ERROR;
      }
      if (lhs_seen[static_cast<std::size_t>(lhs_spatial_dims[i])] != 0 ||
          out_seen[static_cast<std::size_t>(out_spatial_dims[i])] != 0) {
        return PHX_COMPUTE_INVALID_INPUT;
      }
      lhs_seen[static_cast<std::size_t>(lhs_spatial_dims[i])] = 1;
      out_seen[static_cast<std::size_t>(out_spatial_dims[i])] = 1;
    }

    const int64_t n_in_features = lhs_shape[lhs_feature_dim];
    const int64_t n_out_features = out_shape[out_feature_dim];
    const int64_t n_in_batches = lhs_shape[lhs_batch_dim];
    if ((n_in_features % feature_group_count) != 0 || (n_out_features % feature_group_count) != 0 ||
        (n_in_batches % batch_group_count) != 0 || (n_out_features % batch_group_count) != 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }
    const int64_t group_size_in = n_in_features / feature_group_count;
    const int64_t group_size_out = n_out_features / feature_group_count;
    const int64_t n_out_batches = n_in_batches / batch_group_count;
    const int64_t channels_per_batch_group = n_out_features / batch_group_count;
    if (out_shape[out_batch_dim] != n_out_batches) {
      return PHX_COMPUTE_INVALID_INPUT;
    }

    const auto no = static_cast<std::size_t>(nout);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    if (no == 0 || n_kernel == 0 || nlhs == 0) {
      return store_array(store, std::move(out), out_id);
    }

    if (group_size_out <= 0 || channels_per_batch_group <= 0) {
      return PHX_COMPUTE_INVALID_INPUT;
    }

    const std::vector<int64_t> lhs_str = row_strides(ndim, lhs_shape);

    const int64_t lhs_batch_stride = lhs_str[static_cast<std::size_t>(lhs_batch_dim)];
    const int64_t lhs_feat_stride = lhs_str[static_cast<std::size_t>(lhs_feature_dim)];

    std::vector<int64_t> out_coord(static_cast<std::size_t>(ndim), 0);
    std::vector<int64_t> k_coord(static_cast<std::size_t>(n_spatial), 0);
    std::vector<int32_t> tmp;

    for (std::size_t o = 0; o < no; ++o) {
      const int64_t out_batch_idx = out_coord[static_cast<std::size_t>(out_batch_dim)];
      const int64_t out_feat_idx = out_coord[static_cast<std::size_t>(out_feature_dim)];
      const int64_t feat_group = out_feat_idx / group_size_out;
      const int64_t in_feat_start = feat_group * group_size_in;
      const int64_t in_feat_end = in_feat_start + group_size_in;
      const int64_t batch_group = out_feat_idx / channels_per_batch_group;
      const int64_t in_batch_idx = out_batch_idx + batch_group * n_out_batches;
      const int64_t base_batch = in_batch_idx * lhs_batch_stride;

      tmp.clear();
      std::fill(k_coord.begin(), k_coord.end(), 0);
      for (int64_t k = 0; k < n_kernel; ++k) {
        int64_t spatial_off = base_batch;
        bool valid = true;
        for (int32_t i = 0; i < n_spatial; ++i) {
          const auto iu = static_cast<std::size_t>(i);
          const int64_t oc = out_coord[static_cast<std::size_t>(out_spatial_dims[i])];
          const int64_t in_c = oc * window_strides[i] + k_coord[iu] * rhs_dilation[i] - pad_low[i];
          const int64_t dil = lhs_dilation[i];
          const int64_t lsize = lhs_shape[lhs_spatial_dims[i]];
          if (in_c < 0 || in_c >= lsize * dil || (dil > 1 && (in_c % dil) != 0)) {
            valid = false;
            break;
          }
          spatial_off += (in_c / dil) * lhs_str[static_cast<std::size_t>(lhs_spatial_dims[i])];
        }
        if (valid) {
          for (int64_t f = in_feat_start; f < in_feat_end; ++f) {
            const int64_t in_flat = spatial_off + f * lhs_feat_stride;
            if (in_flat >= 0 && in_flat < nlhs) {
              append_element(*lhs, in_flat, tmp);
            }
          }
        }
        if (n_spatial > 0) {
          (void)advance_odometer(n_spatial, kernel_spatial_sizes, k_coord);
        }
      }
      sort_unique_append(tmp, out.indices);
      out.offsets[o + 1] = static_cast<int64_t>(out.indices.size());
      (void)advance_odometer(ndim, out_shape, out_coord);
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_gather(phx_dep_store* store, int32_t in_id,
                                               int64_t out_size, const int64_t* flat_map,
                                               int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* src = get_array(store, in_id);
    if (src == nullptr || out_id == nullptr || out_size < 0) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_size > 0 && flat_map == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (!addressable(out_size + 1, 1, sizeof(int64_t))) return PHX_COMPUTE_INDEX_RANGE_ERROR;

    const int64_t nin = src->size();
    const auto no = static_cast<std::size_t>(out_size);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    for (std::size_t i = 0; i < no; ++i) {
      const int64_t idx = flat_map[i];
      if (idx < 0 || idx >= nin) return PHX_COMPUTE_RANGE_ERROR;
      append_element(*src, idx, out.indices);
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_scatter(phx_dep_store* store, int32_t operand_id,
                                                int32_t updates_id, int64_t updates_size,
                                                const int64_t* flat_map, int32_t is_combine,
                                                int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* operand = get_array(store, operand_id);
    const DepArray* updates = get_array(store, updates_id);
    if (operand == nullptr || updates == nullptr || out_id == nullptr || updates_size < 0 ||
        updates_size != updates->size()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (updates_size > 0 && flat_map == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const int64_t n_op = operand->size();
    const auto nop = static_cast<std::size_t>(n_op);
    const auto nup = static_cast<std::size_t>(updates_size);

    // Group update positions targeting each operand element.
    std::vector<int64_t> counts(nop, 0);
    for (std::size_t u = 0; u < nup; ++u) {
      const int64_t dst = flat_map[u];
      if (dst < 0) continue;
      if (dst >= n_op) return PHX_COMPUTE_RANGE_ERROR;
      ++counts[static_cast<std::size_t>(dst)];
    }
    std::vector<int64_t> w_offsets(nop + 1, 0);
    for (std::size_t i = 0; i < nop; ++i) {
      w_offsets[i + 1] = w_offsets[i] + counts[i];
    }
    std::vector<int64_t> w_cursor = w_offsets;
    std::vector<int64_t> writers(static_cast<std::size_t>(w_offsets[nop]));
    for (std::size_t u = 0; u < nup; ++u) {
      const int64_t dst = flat_map[u];
      if (dst < 0) continue;
      writers[static_cast<std::size_t>(w_cursor[static_cast<std::size_t>(dst)]++)] =
          static_cast<int64_t>(u);
    }

    DepArray out;
    out.offsets.resize(nop + 1, 0);
    out.indices.reserve(operand->indices.size() + updates->indices.size());
    std::vector<int32_t> tmp;
    for (std::size_t i = 0; i < nop; ++i) {
      const int64_t wb = w_offsets[i];
      const int64_t we = w_offsets[i + 1];
      if (wb == we) {
        append_element(*operand, static_cast<int64_t>(i), out.indices);
      } else if (is_combine == 0 && we - wb == 1) {
        append_element(*updates, writers[static_cast<std::size_t>(wb)], out.indices);
      } else {
        tmp.clear();
        if (is_combine != 0) {
          append_element(*operand, static_cast<int64_t>(i), tmp);
        }
        for (int64_t p = wb; p < we; ++p) {
          append_element(*updates, writers[static_cast<std::size_t>(p)], tmp);
        }
        sort_unique_append(tmp, out.indices);
      }
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_union_pair(phx_dep_store* store, int32_t id1, int32_t id2,
                                                   int32_t* out_id) {
  return guarded([&]() -> int32_t {
    const DepArray* a = get_array(store, id1);
    const DepArray* b = get_array(store, id2);
    if (a == nullptr || b == nullptr || out_id == nullptr || a->size() != b->size()) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    const auto n = static_cast<std::size_t>(a->size());
    DepArray out;
    out.offsets.resize(n + 1, 0);
    out.indices.reserve(a->indices.size() + b->indices.size());
    for (std::size_t i = 0; i < n; ++i) {
      merge_sorted_two(*a, static_cast<int64_t>(i), *b, static_cast<int64_t>(i), out.indices);
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_select_const(phx_dep_store* store, int64_t num_cases,
                                                     const int32_t* case_ids, int64_t out_size,
                                                     const int64_t* flat_which, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || num_cases <= 0 || case_ids == nullptr ||
        out_size < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (out_size > 0 && flat_which == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    std::vector<const DepArray*> cases(static_cast<std::size_t>(num_cases));
    for (int64_t c = 0; c < num_cases; ++c) {
      const DepArray* arr = get_array(store, case_ids[c]);
      if (arr == nullptr || arr->size() != out_size) return PHX_COMPUTE_INVALID_ARGUMENT;
      cases[static_cast<std::size_t>(c)] = arr;
    }
    const auto no = static_cast<std::size_t>(out_size);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    for (std::size_t i = 0; i < no; ++i) {
      const int64_t c = flat_which[i];
      if (c < 0 || c >= num_cases) return PHX_COMPUTE_RANGE_ERROR;
      append_element(*cases[static_cast<std::size_t>(c)], static_cast<int64_t>(i), out.indices);
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

PHX_COMPUTE_API int32_t phx_compute_dep_concat_pool(phx_dep_store* store, int64_t num_inputs,
                                                    const int32_t* input_ids, int64_t out_size,
                                                    const int64_t* pool_map, int32_t* out_id) {
  return guarded([&]() -> int32_t {
    if (store == nullptr || out_id == nullptr || num_inputs < 0 || out_size < 0) {
      return PHX_COMPUTE_INVALID_ARGUMENT;
    }
    if (num_inputs > 0 && input_ids == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
    if (out_size > 0 && pool_map == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;

    const auto ni = static_cast<std::size_t>(num_inputs);
    std::vector<const DepArray*> inputs(ni);
    std::vector<int64_t> starts(ni + 1, 0);
    for (std::size_t k = 0; k < ni; ++k) {
      const DepArray* arr = get_array(store, input_ids[k]);
      if (arr == nullptr) return PHX_COMPUTE_INVALID_ARGUMENT;
      inputs[k] = arr;
      starts[k + 1] = starts[k] + arr->size();
    }
    const int64_t total_pool = starts[ni];

    const auto no = static_cast<std::size_t>(out_size);
    DepArray out;
    out.offsets.resize(no + 1, 0);
    for (std::size_t i = 0; i < no; ++i) {
      const int64_t p = pool_map[i];
      if (p < 0 || p >= total_pool) return PHX_COMPUTE_RANGE_ERROR;
      auto it = std::upper_bound(starts.begin() + 1, starts.end(), p);
      const auto which = static_cast<std::size_t>((it - starts.begin()) - 1);
      append_element(*inputs[which], p - starts[which], out.indices);
      out.offsets[i + 1] = static_cast<int64_t>(out.indices.size());
    }
    return store_array(store, std::move(out), out_id);
  });
}

}  // extern "C"
