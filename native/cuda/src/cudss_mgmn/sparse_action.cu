// Copyright © 2026 PHYDRA, Inc. All rights reserved.
// Site-GPU-aware MPI transports only coordinates named by the owned CSR pattern.
#include "sparse_action.hpp"
#include "../common/collective_lease.hpp"
#include "xla/ffi/api/ffi.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ffi = xla::ffi;
namespace {

void cuda_check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void mpi_check(int status) {
  if (status != MPI_SUCCESS) throw std::runtime_error("sparse coordinate MPI operation failed");
}

// No rank enters the next communication phase after another rank's local error.
// The lease's supervisor bounds failures inside MPI, including process loss.
template <class Function>
void phase(MPI_Comm comm, const char* name, Function&& function) {
  std::string message;
  try {
    function();
  } catch (const std::exception& error) {
    message = error.what();
  }
  int local = message.empty() ? 0 : 1, failed = 0;
  mpi_check(MPI_Allreduce(&local, &failed, 1, MPI_INT, MPI_MAX, comm));
  if (failed)
    throw std::runtime_error(std::string(name) + ": " +
                             (message.empty() ? "failed on a peer" : message));
}

class StreamCompletion final {
 public:
  explicit StreamCompletion(cudaStream_t stream) : stream_(stream) {}
  ~StreamCompletion() {
    if (!completed_) cudaStreamSynchronize(stream_);
  }
  void finish() {
    cuda_check(cudaStreamSynchronize(stream_));
    completed_ = true;
  }

 private:
  cudaStream_t stream_;
  bool completed_ = false;
};

void require_not_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  cuda_check(cudaStreamIsCapturing(stream, &capture_status));
  if (capture_status != cudaStreamCaptureStatusNone)
    throw std::invalid_argument(
        "distributed CSR coordinate exchange does not support CUDA graph capture");
}

template <class T>
class DeviceBuffer final {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  ~DeviceBuffer() {
    if (data_) cudaFree(data_);
  }
  void allocate(size_t count) {
    // A valid buffer for zero-count MPI calls avoids vendor-specific null handling.
    const size_t elements = std::max(size_t{1}, count);
    if (elements > std::numeric_limits<size_t>::max() / sizeof(T))
      throw std::invalid_argument("device buffer allocation exceeds size_t capacity");
    release();
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), elements * sizeof(T)));
  }
  cudaError_t release_noexcept() {
    if (!data_) return cudaSuccess;
    T* pointer = data_;
    data_ = nullptr;
    return cudaFree(pointer);
  }
  void release() { cuda_check(release_noexcept()); }
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

template <class T>
__global__ void gather(const T* input, const int32_t* positions, T* output, int count,
                       int rhs_count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = input[static_cast<int64_t>(positions[i / rhs_count]) * rhs_count + i % rhs_count];
}

template <class T>
__global__ void scatter_add(const T* input, const int32_t* positions, T* output, int count,
                            int rhs_count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    atomicAdd(output + static_cast<int64_t>(positions[i / rhs_count]) * rhs_count + i % rhs_count,
              input[i]);
}

int blocks(int count) { return static_cast<int>((static_cast<int64_t>(count) + 255) / 256); }

struct Pattern {
  std::vector<int32_t> columns, pointers, requests, incoming, nnz_positions;
  std::vector<int> request_counts, request_offsets, incoming_counts, incoming_offsets;
  int incoming_size = 0;
};

struct CachedExchangeEntry final {
  int device_id = -1;
  std::vector<int64_t> row_starts;
  int partition = -1;
  int64_t rows = 0;
  int64_t nnz = 0;
  int64_t requested = 0;
  int64_t incoming_size = 0;
  // Base (rhs_count = 1) counts and displacements for MPI_Alltoallv.
  std::vector<int> request_counts, request_offsets, incoming_counts, incoming_offsets;
  // Persistent device index maps for gather/scatter_add kernels.
  DeviceBuffer<int32_t> nnz_positions, owned_positions;
  // Monotonically grown reusable scratch byte buffers (cudaMalloc-aligned for f32/f64).
  DeviceBuffer<unsigned char> requested_bytes, incoming_bytes;
  size_t requested_capacity = 0, incoming_capacity = 0;

  cudaError_t release_device_buffers_noexcept() {
    cudaError_t first_error = cudaSuccess;
    const cudaError_t statuses[4] = {
        requested_bytes.release_noexcept(),
        incoming_bytes.release_noexcept(),
        owned_positions.release_noexcept(),
        nnz_positions.release_noexcept(),
    };
    requested_capacity = 0;
    incoming_capacity = 0;
    for (cudaError_t status : statuses) {
      if (first_error == cudaSuccess && status != cudaSuccess) first_error = status;
    }
    return first_error;
  }
};

struct DeviceRestorer final {
  int prev_device = -1;
  int active_device = -1;
  bool have_prev = false;

  DeviceRestorer() = default;
  DeviceRestorer(const DeviceRestorer&) = delete;
  DeviceRestorer& operator=(const DeviceRestorer&) = delete;

  ~DeviceRestorer() {
    if (have_prev && active_device != prev_device) {
      cudaSetDevice(prev_device);
    }
  }

  cudaError_t switch_to_noexcept(int target_device) {
    if (target_device < 0) return cudaSuccess;
    if (!have_prev) {
      const cudaError_t get_status = cudaGetDevice(&prev_device);
      if (get_status != cudaSuccess) return get_status;
      have_prev = true;
      active_device = prev_device;
    }
    if (active_device == target_device) return cudaSuccess;
    const cudaError_t set_status = cudaSetDevice(target_device);
    if (set_status == cudaSuccess) active_device = target_device;
    return set_status;
  }

  cudaError_t restore_noexcept() {
    if (!have_prev || active_device == prev_device) return cudaSuccess;
    const cudaError_t status = cudaSetDevice(prev_device);
    if (status == cudaSuccess) active_device = prev_device;
    return status;
  }
};

struct LeaseExchangeCache final {
  std::map<std::string, std::shared_ptr<CachedExchangeEntry>> entries;
};

std::mutex& exchange_cache_mutex() {
  static auto* mutex = new std::mutex;
  return *mutex;
}
std::map<int64_t, std::shared_ptr<LeaseExchangeCache>>& exchange_cache() {
  static auto* cache = new std::map<int64_t, std::shared_ptr<LeaseExchangeCache>>;
  return *cache;
}

void fnv1a_u64(uint64_t& hash, uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    hash ^= (value >> shift) & 255ULL;
    hash *= 1099511628211ULL;
  }
}

// Layout/structure identities must agree independently of rank-local capacities.
uint64_t pattern_hash(ffi::Span<const int64_t> starts, std::string_view identity, int64_t rhs_count,
                      int64_t array_rank) {
  uint64_t hash = 14695981039346656037ULL;
  fnv1a_u64(hash, static_cast<uint64_t>(starts.size()));
  for (int64_t start : starts)
    fnv1a_u64(hash, static_cast<uint64_t>(start));
  fnv1a_u64(hash, static_cast<uint64_t>(rhs_count));
  fnv1a_u64(hash, static_cast<uint64_t>(array_rank));
  fnv1a_u64(hash, static_cast<uint64_t>(identity.size()));
  for (unsigned char byte : identity) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  }
  return hash;
}

int displacements(const std::vector<int>& counts, std::vector<int>* offsets) {
  int64_t size = 0;
  offsets->resize(counts.size());
  for (size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] < 0 || size + counts[i] > INT_MAX)
      throw std::invalid_argument("coordinate request capacity exceeds MPI int32 counts");
    (*offsets)[i] = static_cast<int>(size);
    size += counts[i];
  }
  return static_cast<int>(size);
}

void validate_local_shapes(ffi::Span<const int64_t> starts, int64_t partition, int ranks, int rank,
                           int64_t nnz, int64_t indptr_count, int64_t input_size,
                           int64_t output_size, bool transpose) {
  if (starts.size() != static_cast<size_t>(ranks + 1) || partition != rank || starts[0] != 0 ||
      starts[ranks] > INT_MAX)
    throw std::invalid_argument("CSR row ownership must match the ordered lease communicator");
  for (int i = 0; i < ranks; ++i)
    if (starts[i + 1] <= starts[i])
      throw std::invalid_argument("CSR owned ranges must form an exact positive partition");
  const int64_t rows = starts[rank + 1] - starts[rank];
  if (nnz > INT_MAX || indptr_count != rows + 1 || input_size != (transpose ? nnz : rows) ||
      output_size != (transpose ? rows : nnz))
    throw std::invalid_argument(
        "coordinate exchange buffers must be unpadded rank-local CSR shapes");
}

void validate_cached_entry(const CachedExchangeEntry& entry, ffi::Span<const int64_t> starts,
                           int64_t partition, int ranks, int rank, int64_t nnz,
                           int64_t indptr_count, int64_t input_size, int64_t output_size,
                           bool transpose, int current_device) {
  if (starts.size() != static_cast<size_t>(ranks + 1) || partition != rank ||
      partition != entry.partition || starts.size() != entry.row_starts.size() ||
      !std::equal(starts.begin(), starts.end(), entry.row_starts.begin()))
    throw std::invalid_argument("CSR row ownership differs from cached lease exchange entry");
  if (current_device != entry.device_id)
    throw std::invalid_argument("CSR coordinate exchange device differs from cached lease entry");
  const int64_t rows = starts[rank + 1] - starts[rank];
  if (rows != entry.rows || nnz != entry.nnz || indptr_count != entry.rows + 1 ||
      input_size != (transpose ? entry.nnz : entry.rows) ||
      output_size != (transpose ? entry.rows : entry.nnz))
    throw std::invalid_argument("CSR local dimensions differ from cached lease exchange entry");
}

void ensure_byte_buffer(cudaStream_t stream, DeviceBuffer<unsigned char>& buffer, size_t& capacity,
                        size_t needed_bytes) {
  const size_t target = std::max(size_t{1}, needed_bytes);
  if (target <= capacity && buffer.data() != nullptr) return;
  require_not_capturing(stream);
  capacity = 0;
  buffer.allocate(target);
  capacity = target;
}

void prepare_local(cudaStream_t stream, ffi::BufferR1<ffi::S32> indices,
                   ffi::BufferR1<ffi::S32> indptr, ffi::Span<const int64_t> starts,
                   int64_t partition, int ranks, int rank, int64_t input_size, int64_t output_size,
                   bool transpose, Pattern* pattern) {
  const int64_t nnz = indices.element_count();
  validate_local_shapes(starts, partition, ranks, rank, nnz, indptr.element_count(), input_size,
                        output_size, transpose);
  const int64_t rows = starts[rank + 1] - starts[rank];
  pattern->columns.resize(static_cast<size_t>(nnz));
  pattern->pointers.resize(static_cast<size_t>(rows + 1));
  {
    StreamCompletion copy_completion(stream);
    if (nnz > 0)
      cuda_check(cudaMemcpyAsync(pattern->columns.data(), indices.typed_data(),
                                 static_cast<size_t>(nnz) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                 stream));
    cuda_check(cudaMemcpyAsync(pattern->pointers.data(), indptr.typed_data(),
                               static_cast<size_t>(rows + 1) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    copy_completion.finish();
  }
  if (pattern->pointers[0] != 0 || pattern->pointers.back() != nnz)
    throw std::invalid_argument("CSR indptr must begin at zero and end at local nnz");
  for (int64_t row = 0; row < rows; ++row) {
    const int32_t begin = pattern->pointers[row], end = pattern->pointers[row + 1];
    if (begin < 0 || end < begin || end > nnz)
      throw std::invalid_argument("CSR indptr is not monotone");
    for (int32_t i = begin; i < end; ++i)
      if (pattern->columns[i] < 0 || pattern->columns[i] >= starts[ranks] ||
          (i != begin && pattern->columns[i] <= pattern->columns[i - 1]))
        throw std::invalid_argument("CSR columns must be sorted unique global int32 coordinates");
  }
  pattern->requests = pattern->columns;
  std::sort(pattern->requests.begin(), pattern->requests.end());
  pattern->requests.erase(std::unique(pattern->requests.begin(), pattern->requests.end()),
                          pattern->requests.end());
  pattern->request_counts.assign(ranks, 0);
  for (int32_t column : pattern->requests) {
    const int owner = static_cast<int>(std::upper_bound(starts.begin(), starts.end(), column) -
                                       starts.begin() - 1);
    ++pattern->request_counts[owner];
  }
  displacements(pattern->request_counts, &pattern->request_offsets);
  pattern->incoming_counts.resize(ranks);
  pattern->nnz_positions.resize(static_cast<size_t>(nnz));
  for (int64_t i = 0; i < nnz; ++i)
    pattern->nnz_positions[i] = static_cast<int32_t>(
        std::lower_bound(pattern->requests.begin(), pattern->requests.end(), pattern->columns[i]) -
        pattern->requests.begin());
}

std::shared_ptr<CachedExchangeEntry> build_cached_entry(
    phx::collective::CallGuard& guard, MPI_Comm comm, cudaStream_t stream, int64_t lease_id,
    const std::string& structure_key, int current_device, ffi::BufferR1<ffi::S32> indices,
    ffi::BufferR1<ffi::S32> indptr, ffi::Span<const int64_t> starts, int64_t partition, int ranks,
    int rank, int64_t input_rows, int64_t output_rows, bool transpose) {
  Pattern pattern;
  phase(comm, "CSR coordinate preparation", [&] {
    require_not_capturing(stream);
    prepare_local(stream, indices, indptr, starts, partition, ranks, rank, input_rows, output_rows,
                  transpose, &pattern);
  });
  mpi_check(MPI_Alltoall(pattern.request_counts.data(), 1, MPI_INT, pattern.incoming_counts.data(),
                         1, MPI_INT, comm));
  phase(comm, "CSR request allocation", [&] {
    pattern.incoming_size = displacements(pattern.incoming_counts, &pattern.incoming_offsets);
    pattern.incoming.resize(static_cast<size_t>(pattern.incoming_size));
  });
  int32_t dummy_coord = 0;
  const int32_t* send_requests = pattern.requests.empty() ? &dummy_coord : pattern.requests.data();
  int32_t* recv_incoming = pattern.incoming.empty() ? &dummy_coord : pattern.incoming.data();
  mpi_check(MPI_Alltoallv(send_requests, pattern.request_counts.data(),
                          pattern.request_offsets.data(), MPI_INT32_T, recv_incoming,
                          pattern.incoming_counts.data(), pattern.incoming_offsets.data(),
                          MPI_INT32_T, comm));

  auto entry = std::make_shared<CachedExchangeEntry>();
  phase(comm, "CSR cache population", [&] {
    require_not_capturing(stream);
    for (auto& column : pattern.incoming) {
      if (column < starts[rank] || column >= starts[rank + 1])
        throw std::invalid_argument(
            "peer requested a coordinate outside this rank's owned interval");
      column -= static_cast<int32_t>(starts[rank]);
    }
    entry->device_id = current_device;
    entry->row_starts.assign(starts.begin(), starts.end());
    entry->partition = rank;
    entry->rows = starts[rank + 1] - starts[rank];
    entry->nnz = indices.element_count();
    entry->requested = static_cast<int64_t>(pattern.requests.size());
    entry->incoming_size = static_cast<int64_t>(pattern.incoming_size);
    entry->request_counts = std::move(pattern.request_counts);
    entry->request_offsets = std::move(pattern.request_offsets);
    entry->incoming_counts = std::move(pattern.incoming_counts);
    entry->incoming_offsets = std::move(pattern.incoming_offsets);

    entry->nnz_positions.allocate(static_cast<size_t>(entry->nnz));
    entry->owned_positions.allocate(static_cast<size_t>(entry->incoming_size));
    StreamCompletion upload_completion(stream);
    if (entry->nnz > 0) {
      cuda_check(cudaMemcpyAsync(entry->nnz_positions.data(), pattern.nnz_positions.data(),
                                 static_cast<size_t>(entry->nnz) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
    }
    if (entry->incoming_size > 0) {
      cuda_check(cudaMemcpyAsync(entry->owned_positions.data(), pattern.incoming.data(),
                                 static_cast<size_t>(entry->incoming_size) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
    }
    upload_completion.finish();
  });

  std::shared_ptr<LeaseExchangeCache> lease_cache;
  bool is_new_lease = false;
  {
    std::lock_guard<std::mutex> lock(exchange_cache_mutex());
    const auto found = exchange_cache().find(lease_id);
    if (found != exchange_cache().end()) {
      lease_cache = found->second;
    }
  }
  if (!lease_cache) {
    lease_cache = std::make_shared<LeaseExchangeCache>();
    is_new_lease = true;
    guard.on_retire("csr_exchange", [lease_id, lease_cache](MPI_Comm retire_comm) {
      std::map<std::string, std::shared_ptr<CachedExchangeEntry>> entries;
      {
        std::lock_guard<std::mutex> lock(exchange_cache_mutex());
        exchange_cache().erase(lease_id);
        entries.swap(lease_cache->entries);
      }
      phase(retire_comm, "CSR exchange cache retirement", [&] {
        DeviceRestorer restorer;
        cudaError_t first_error = cudaSuccess;
        auto record_error = [&](cudaError_t status) {
          if (first_error == cudaSuccess && status != cudaSuccess) {
            first_error = status;
          }
        };
        for (const auto& item : entries) {
          const auto& cached = item.second;
          const cudaError_t switch_status = restorer.switch_to_noexcept(cached->device_id);
          if (switch_status != cudaSuccess) {
            record_error(switch_status);
            continue;
          }
          record_error(cached->release_device_buffers_noexcept());
        }
        record_error(restorer.restore_noexcept());
        cuda_check(first_error);
      });
    });
  }
  {
    std::lock_guard<std::mutex> lock(exchange_cache_mutex());
    if (is_new_lease) {
      exchange_cache().emplace(lease_id, lease_cache);
    }
    lease_cache->entries.emplace(structure_key, entry);
  }
  return entry;
}

template <ffi::DataType Type>
ffi::Error exchange(cudaStream_t stream, ffi::Token, ffi::BufferR0<ffi::S64> lease,
                    ffi::BufferR0<ffi::S64> ticket, ffi::BufferR1<ffi::S32> indices,
                    ffi::BufferR1<ffi::S32> indptr, ffi::Buffer<Type> input,
                    ffi::Result<ffi::Token>, ffi::Result<ffi::Buffer<Type>> output,
                    ffi::Span<const int64_t> starts, int64_t partition,
                    std::string_view structure_id, int64_t transpose,
                    std::string_view configuration_id, std::string_view call_id) {
  using T = ffi::NativeType<Type>;
  try {
    int64_t lease_id = 0, invocation = 0;
    {
      StreamCompletion scalar_completion(stream);
      cuda_check(cudaMemcpyAsync(&lease_id, lease.typed_data(), sizeof(lease_id),
                                 cudaMemcpyDeviceToHost, stream));
      cuda_check(cudaMemcpyAsync(&invocation, ticket.typed_data(), sizeof(invocation),
                                 cudaMemcpyDeviceToHost, stream));
      scalar_completion.finish();
    }
    phx::collective::CallGuard guard(lease_id, configuration_id, call_id, invocation);
    StreamCompletion completion(stream);
    MPI_Comm comm = guard.communicator();
    int rank = -1, ranks = 0;
    mpi_check(MPI_Comm_rank(comm, &rank));
    mpi_check(MPI_Comm_size(comm, &ranks));

    int rhs_count = 1;
    int current_device = -1;
    std::shared_ptr<CachedExchangeEntry> entry;
    std::string structure_key;
    uint64_t call_hash = 0;
    std::string admission_error;
    try {
      if ((transpose != 0 && transpose != 1) || structure_id.empty())
        throw std::invalid_argument(
            "coordinate exchange requires explicit operation and structure identities");
      const auto input_shape = input.dimensions(), output_shape = output->dimensions();
      if (input_shape.size() < 1 || input_shape.size() > 2 ||
          output_shape.size() != input_shape.size() || input.element_count() > INT_MAX ||
          output->element_count() > INT_MAX ||
          (input_shape.size() == 2 &&
           (input_shape[1] <= 0 || input_shape[1] > INT_MAX || input_shape[1] != output_shape[1])))
        throw std::invalid_argument(
            "coordinate exchange requires matching vector or true RHS-block buffers");
      rhs_count = input_shape.size() == 2 ? static_cast<int>(input_shape[1]) : 1;
      cuda_check(cudaGetDevice(&current_device));
      structure_key.assign(structure_id.data(), structure_id.size());
      {
        std::lock_guard<std::mutex> lock(exchange_cache_mutex());
        const auto found_lease = exchange_cache().find(lease_id);
        if (found_lease != exchange_cache().end()) {
          const auto found_entry = found_lease->second->entries.find(structure_key);
          if (found_entry != found_lease->second->entries.end()) {
            entry = found_entry->second;
          }
        }
      }
      if (entry) {
        validate_cached_entry(*entry, starts, partition, ranks, rank, indices.element_count(),
                              indptr.element_count(), input_shape[0], output_shape[0],
                              transpose != 0, current_device);
      } else {
        require_not_capturing(stream);
        validate_local_shapes(starts, partition, ranks, rank, indices.element_count(),
                              indptr.element_count(), input_shape[0], output_shape[0],
                              transpose != 0);
      }
      call_hash =
          pattern_hash(starts, structure_id, rhs_count, static_cast<int64_t>(input_shape.size()));
    } catch (const std::exception& error) {
      admission_error = error.what();
    }
    const uint64_t local_state[5] = {
        admission_error.empty() ? 0ULL : 1ULL,
        entry ? 0ULL : 1ULL,
        entry ? 1ULL : 0ULL,
        call_hash,
        ~call_hash,
    };
    uint64_t global_state[5] = {};
    mpi_check(MPI_Allreduce(local_state, global_state, 5, MPI_UINT64_T, MPI_MAX, comm));
    if (global_state[0] != 0ULL) {
      throw std::runtime_error(std::string("CSR coordinate preparation: ") +
                               (admission_error.empty() ? "failed on a peer" : admission_error));
    }
    if (global_state[3] != ~global_state[4]) {
      throw std::invalid_argument(
          "CSR global structure, row ownership, or true RHS shape differs across ranks");
    }
    if (global_state[1] != 0ULL && global_state[2] != 0ULL) {
      throw std::runtime_error("CSR exchange cache membership differs across ranks");
    }

    if (!entry) {
      entry = build_cached_entry(guard, comm, stream, lease_id, structure_key, current_device,
                                 indices, indptr, starts, partition, ranks, rank,
                                 input.dimensions()[0], output->dimensions()[0], transpose != 0);
    }

    const size_t world_size = entry->request_counts.size();
    std::vector<int> request_counts(world_size);
    std::vector<int> request_offsets(world_size);
    std::vector<int> incoming_counts(world_size);
    std::vector<int> incoming_offsets(world_size);
    T* requested_values = nullptr;
    T* incoming_values = nullptr;
    phase(comm, "CSR GPU packing", [&] {
      if (entry->incoming_size * rhs_count > INT_MAX || entry->requested * rhs_count > INT_MAX)
        throw std::invalid_argument("true RHS coordinate messages exceed MPI int32 capacity");
      for (size_t peer = 0; peer < world_size; ++peer) {
        request_counts[peer] = entry->request_counts[peer] * rhs_count;
        request_offsets[peer] = entry->request_offsets[peer] * rhs_count;
        incoming_counts[peer] = entry->incoming_counts[peer] * rhs_count;
        incoming_offsets[peer] = entry->incoming_offsets[peer] * rhs_count;
      }
      const size_t requested_nbytes =
          static_cast<size_t>(entry->requested) * static_cast<size_t>(rhs_count) * sizeof(T);
      const size_t incoming_nbytes =
          static_cast<size_t>(entry->incoming_size) * static_cast<size_t>(rhs_count) * sizeof(T);
      ensure_byte_buffer(stream, entry->requested_bytes, entry->requested_capacity,
                         requested_nbytes);
      ensure_byte_buffer(stream, entry->incoming_bytes, entry->incoming_capacity, incoming_nbytes);
      requested_values = reinterpret_cast<T*>(entry->requested_bytes.data());
      incoming_values = reinterpret_cast<T*>(entry->incoming_bytes.data());

      if (transpose) {
        if (requested_nbytes > 0)
          cuda_check(cudaMemsetAsync(requested_values, 0, requested_nbytes, stream));
        if (entry->nnz > 0) {
          const int count = static_cast<int>(entry->nnz * rhs_count);
          scatter_add<<<blocks(count), 256, 0, stream>>>(
              input.typed_data(), entry->nnz_positions.data(), requested_values, count, rhs_count);
        }
      } else if (entry->incoming_size > 0) {
        const int count = static_cast<int>(entry->incoming_size * rhs_count);
        gather<<<blocks(count), 256, 0, stream>>>(input.typed_data(), entry->owned_positions.data(),
                                                  incoming_values, count, rhs_count);
      }
      cuda_check(cudaGetLastError());
      cuda_check(cudaStreamSynchronize(stream));
    });
    const MPI_Datatype datatype = Type == ffi::F32 ? MPI_FLOAT : MPI_DOUBLE;
    if (transpose) {
      mpi_check(MPI_Alltoallv(requested_values, request_counts.data(), request_offsets.data(),
                              datatype, incoming_values, incoming_counts.data(),
                              incoming_offsets.data(), datatype, comm));
    } else {
      mpi_check(MPI_Alltoallv(incoming_values, incoming_counts.data(), incoming_offsets.data(),
                              datatype, requested_values, request_counts.data(),
                              request_offsets.data(), datatype, comm));
    }
    phase(comm, "CSR GPU unpacking", [&] {
      if (transpose) {
        const size_t output_nbytes = static_cast<size_t>(output->element_count()) * sizeof(T);
        if (output_nbytes > 0)
          cuda_check(cudaMemsetAsync(output->typed_data(), 0, output_nbytes, stream));
        if (entry->incoming_size > 0) {
          const int count = static_cast<int>(entry->incoming_size * rhs_count);
          scatter_add<<<blocks(count), 256, 0, stream>>>(incoming_values,
                                                         entry->owned_positions.data(),
                                                         output->typed_data(), count, rhs_count);
        }
      } else if (entry->nnz > 0) {
        const int count = static_cast<int>(entry->nnz * rhs_count);
        gather<<<blocks(count), 256, 0, stream>>>(requested_values, entry->nnz_positions.data(),
                                                  output->typed_data(), count, rhs_count);
      }
      cuda_check(cudaGetLastError());
      completion.finish();
    });
    guard.complete();
    return ffi::Error::Success();
  } catch (const std::exception& error) {
    return ffi::Error::Internal(std::string("distributed CSR coordinate exchange: ") +
                                error.what());
  }
}

template <ffi::DataType Type>
ffi::Error reduce(cudaStream_t stream, ffi::Token, ffi::BufferR0<ffi::S64> lease,
                  ffi::BufferR0<ffi::S64> ticket, ffi::Buffer<Type> input, ffi::Result<ffi::Token>,
                  ffi::Result<ffi::Buffer<Type>> output, int64_t operation,
                  std::string_view configuration_id, std::string_view call_id) {
  try {
    int64_t lease_id = 0, invocation = 0;
    StreamCompletion scalar_completion(stream);
    cuda_check(cudaMemcpyAsync(&lease_id, lease.typed_data(), sizeof(lease_id),
                               cudaMemcpyDeviceToHost, stream));
    cuda_check(cudaMemcpyAsync(&invocation, ticket.typed_data(), sizeof(invocation),
                               cudaMemcpyDeviceToHost, stream));
    scalar_completion.finish();
    phx::collective::CallGuard guard(lease_id, configuration_id, call_id, invocation);
    StreamCompletion completion(stream);
    MPI_Comm comm = guard.communicator();
    phase(comm, "distributed reduction admission", [&] {
      if ((operation != 0 && operation != 1) || input.dimensions().size() > 1 ||
          input.element_count() > INT_MAX || input.element_count() != output->element_count() ||
          input.dimensions().size() != output->dimensions().size())
        throw std::invalid_argument(
            "distributed reduction requires matching scalar or RHS-vector buffers");
      cuda_check(cudaStreamSynchronize(stream));
    });
    int64_t metadata[3] = {static_cast<int64_t>(input.element_count()),
                           static_cast<int64_t>(input.dimensions().size()), operation};
    int64_t low[3] = {}, high[3] = {};
    mpi_check(MPI_Allreduce(metadata, low, 3, MPI_INT64_T, MPI_MIN, comm));
    mpi_check(MPI_Allreduce(metadata, high, 3, MPI_INT64_T, MPI_MAX, comm));
    if (!std::equal(low, low + 3, high))
      throw std::invalid_argument("distributed reduction shape or operation differs across ranks");
    const MPI_Datatype datatype =
        Type == ffi::F32 ? MPI_FLOAT : (Type == ffi::F64 ? MPI_DOUBLE : MPI_INT32_T);
    mpi_check(MPI_Allreduce(input.typed_data(), output->typed_data(),
                            static_cast<int>(input.element_count()), datatype,
                            operation == 0 ? MPI_SUM : MPI_MAX, comm));
    phase(comm, "distributed reduction completion", [&] { completion.finish(); });
    guard.complete();
    return ffi::Error::Success();
  } catch (const std::exception& error) {
    return ffi::Error::Internal(std::string("distributed scalar reduction: ") + error.what());
  }
}
}  // namespace

#define PHX_CSR_EXCHANGE(Suffix, Type)                                                     \
  extern "C" PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cudss_mgmn_exchange_##Suffix(          \
      XLA_FFI_CallFrame*);                                                                 \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cudss_mgmn_exchange_##Suffix, exchange<Type>,      \
                                ffi::Ffi::Bind()                                           \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()              \
                                    .Arg<ffi::Token>()                                     \
                                    .Arg<ffi::BufferR0<ffi::S64>>()                        \
                                    .Arg<ffi::BufferR0<ffi::S64>>()                        \
                                    .Arg<ffi::BufferR1<ffi::S32>>()                        \
                                    .Arg<ffi::BufferR1<ffi::S32>>()                        \
                                    .Arg<ffi::Buffer<Type>>()                              \
                                    .Ret<ffi::Token>()                                     \
                                    .Ret<ffi::Buffer<Type>>()                              \
                                    .Attr<ffi::Span<const int64_t>>("row_starts")          \
                                    .Attr<int64_t>("partition_index")                      \
                                    .Attr<std::string_view>("structure_id")                \
                                    .Attr<int64_t>("transpose")                            \
                                    .Attr<std::string_view>("collective_configuration_id") \
                                    .Attr<std::string_view>("collective_call_id"))
PHX_CSR_EXCHANGE(f32, ffi::F32);
PHX_CSR_EXCHANGE(f64, ffi::F64);

#define PHX_CSR_REDUCE(Suffix, Type)                                                       \
  extern "C" PHX_CUDA_EXPORT XLA_FFI_Error* phydrax_cudss_mgmn_reduce_##Suffix(            \
      XLA_FFI_CallFrame*);                                                                 \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cudss_mgmn_reduce_##Suffix, reduce<Type>,          \
                                ffi::Ffi::Bind()                                           \
                                    .Ctx<ffi::PlatformStream<cudaStream_t>>()              \
                                    .Arg<ffi::Token>()                                     \
                                    .Arg<ffi::BufferR0<ffi::S64>>()                        \
                                    .Arg<ffi::BufferR0<ffi::S64>>()                        \
                                    .Arg<ffi::Buffer<Type>>()                              \
                                    .Ret<ffi::Token>()                                     \
                                    .Ret<ffi::Buffer<Type>>()                              \
                                    .Attr<int64_t>("operation")                            \
                                    .Attr<std::string_view>("collective_configuration_id") \
                                    .Attr<std::string_view>("collective_call_id"))
PHX_CSR_REDUCE(f32, ffi::F32);
PHX_CSR_REDUCE(f64, ffi::F64);
PHX_CSR_REDUCE(i32, ffi::S32);
