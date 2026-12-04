//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
#include "base/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace phx::compute {
namespace {

thread_local std::size_t region_depth = 0;
using LeaseState = uint64_t;
static_assert(std::atomic<int>::is_always_lock_free);
static_assert(std::atomic<LeaseState>::is_always_lock_free);
std::atomic<int> pool_process{0};

// Process-wide top-level region lease with an uncontended atomic fast path so
// single-participant calls never acquire a mutex or initialize worker threads
// while still serializing top-level regions against active multi-thread work.
// The upper half records the PID so a child that did not inherit a worker pool
// can claim a fresh lease, even if a parent thread held the copied lease.
constexpr LeaseState kLeaseHeld = 1u;
constexpr LeaseState kLeaseClosing = 2u;
constexpr LeaseState kLeaseWaiters = 4u;
std::atomic<LeaseState> global_lease_state{0};

LeaseState lease_owner(int process) noexcept {
  return static_cast<LeaseState>(static_cast<uint32_t>(process)) << 32;
}

bool acquire_global_lease(int process) noexcept {
  const LeaseState owner = lease_owner(process);
  LeaseState expected = owner;
  if (global_lease_state.compare_exchange_strong(expected, owner | kLeaseHeld,
                                                 std::memory_order_acquire,
                                                 std::memory_order_relaxed)) {
    return true;
  }
  for (;;) {
    if ((expected >> 32) != (owner >> 32)) {
      if (global_lease_state.compare_exchange_weak(expected, owner | kLeaseHeld,
                                                   std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
        return true;
      }
      continue;
    }
    if ((expected & kLeaseClosing) != 0) return false;
    if ((expected & kLeaseHeld) == 0) {
      if (global_lease_state.compare_exchange_weak(expected, expected | kLeaseHeld,
                                                   std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
        return true;
      }
      continue;
    }
    if ((expected & kLeaseWaiters) == 0) {
      if (!global_lease_state.compare_exchange_weak(expected, expected | kLeaseWaiters,
                                                    std::memory_order_relaxed,
                                                    std::memory_order_relaxed)) {
        continue;
      }
      expected |= kLeaseWaiters;
    }
    global_lease_state.wait(expected, std::memory_order_acquire);
    expected = global_lease_state.load(std::memory_order_acquire);
  }
}

void release_global_lease(int process) noexcept {
  const LeaseState owner = lease_owner(process);
  LeaseState expected = owner | kLeaseHeld;
  if (global_lease_state.compare_exchange_strong(expected, owner, std::memory_order_release,
                                                 std::memory_order_relaxed)) {
    return;
  }
  global_lease_state.fetch_and(~(kLeaseHeld | kLeaseWaiters), std::memory_order_release);
  global_lease_state.notify_all();
}

void close_global_lease() noexcept {
  LeaseState state =
      global_lease_state.fetch_or(kLeaseClosing | kLeaseWaiters, std::memory_order_seq_cst) |
      kLeaseClosing | kLeaseWaiters;
  global_lease_state.notify_all();
  while ((state & kLeaseHeld) != 0) {
    if ((state & kLeaseWaiters) == 0) {
      state = global_lease_state.fetch_or(kLeaseWaiters, std::memory_order_acq_rel) | kLeaseWaiters;
    }
    if ((state & kLeaseHeld) != 0) {
      global_lease_state.wait(state, std::memory_order_acquire);
    }
    state = global_lease_state.load(std::memory_order_acquire);
  }
}

int process_id() noexcept {
#if defined(_WIN32)
  return _getpid();
#else
  return static_cast<int>(getpid());
#endif
}

void check_process(int process) {
  const int owner = pool_process.load(std::memory_order_acquire);
  if (owner != 0 && owner != process) {
    throw std::logic_error("parallel_for cannot use an inherited worker pool after fork");
  }
}

void register_process(int current) {
  int owner = pool_process.load(std::memory_order_acquire);
  if (owner == current) return;
  if (owner == 0) {
    if (pool_process.compare_exchange_strong(owner, current, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
      return;
    }
    if (owner == current) return;
  }
  throw std::logic_error("parallel_for cannot use an inherited worker pool after fork");
}

class RegionLifetime final {
 public:
  RegionLifetime() noexcept { ++region_depth; }
  ~RegionLifetime() { --region_depth; }
  RegionLifetime(const RegionLifetime&) = delete;
  RegionLifetime& operator=(const RegionLifetime&) = delete;
};

class GlobalLease final {
 public:
  explicit GlobalLease(int process) : process_(process) {
    if (!acquire_global_lease(process_)) {
      throw std::logic_error("parallel_for worker pool is shutting down");
    }
  }
  ~GlobalLease() {
    // A serial callback may fork and then return in both processes.
    if (process_ == process_id()) release_global_lease(process_);
  }
  GlobalLease(const GlobalLease&) = delete;
  GlobalLease& operator=(const GlobalLease&) = delete;

 private:
  int process_;
};

int32_t run_inline(std::size_t count, ParallelRequest request, std::size_t chunks,
                   const void* context, parallel_detail::BorrowedBody body) {
  const RegionLifetime region;
  int32_t first_status = PHX_COMPUTE_OK;
  std::exception_ptr first_failure;
  for (std::size_t index = 0; index < chunks; ++index) {
    const std::size_t begin = index * request.chunk_size;
    const std::size_t end = begin + std::min(request.chunk_size, count - begin);
    ChunkContext chunk{index, 0};
    try {
      const int32_t status = body(context, begin, end, chunk);
      if (first_status == PHX_COMPUTE_OK && status != PHX_COMPUTE_OK) first_status = status;
    } catch (...) {
      if (!first_failure) first_failure = std::current_exception();
    }
  }
  if (first_failure) std::rethrow_exception(first_failure);
  return first_status;
}

struct alignas(64) WorkerSlot {
  std::size_t first_error_chunk = std::numeric_limits<std::size_t>::max();
  int32_t first_error_status = PHX_COMPUTE_OK;
  std::size_t first_failure_chunk = std::numeric_limits<std::size_t>::max();
  std::exception_ptr first_failure;
};

struct Job final {
  static constexpr std::size_t kInlineSlots = 64;

  Job(std::size_t count_, ParallelRequest request_, const void* context_,
      parallel_detail::BorrowedBody body_, std::size_t chunk_count_, std::size_t participants_)
      : count(count_),
        request(request_),
        context(context_),
        body(body_),
        chunk_count(chunk_count_),
        participants(participants_),
        overflow_slots(participants_ > kInlineSlots ? participants_ : 0) {}

  WorkerSlot& slot(std::size_t worker_index) noexcept {
    return participants <= kInlineSlots ? inline_slots[worker_index] : overflow_slots[worker_index];
  }

  const WorkerSlot& slot(std::size_t worker_index) const noexcept {
    return participants <= kInlineSlots ? inline_slots[worker_index] : overflow_slots[worker_index];
  }

  void run(std::size_t worker_index) noexcept {
    const RegionLifetime region;
    WorkerSlot& local = slot(worker_index);
    for (;;) {
      const std::size_t index = next.fetch_add(1, std::memory_order_relaxed);
      if (index >= chunk_count) return;
      const std::size_t begin = index * request.chunk_size;
      const std::size_t end = begin + std::min(request.chunk_size, count - begin);
      ChunkContext chunk{index, worker_index};
      try {
        const int32_t status = body(context, begin, end, chunk);
        if (status != PHX_COMPUTE_OK && index < local.first_error_chunk) {
          local.first_error_chunk = index;
          local.first_error_status = status;
        }
      } catch (...) {
        if (index < local.first_failure_chunk) {
          local.first_failure_chunk = index;
          local.first_failure = std::current_exception();
        }
      }
    }
  }

  int32_t result() const {
    std::size_t min_failure_chunk = std::numeric_limits<std::size_t>::max();
    std::exception_ptr min_failure;
    std::size_t min_error_chunk = std::numeric_limits<std::size_t>::max();
    int32_t min_error_status = PHX_COMPUTE_OK;
    for (std::size_t w = 0; w < participants; ++w) {
      const WorkerSlot& local = slot(w);
      if (local.first_failure && local.first_failure_chunk < min_failure_chunk) {
        min_failure_chunk = local.first_failure_chunk;
        min_failure = local.first_failure;
      }
      if (local.first_error_status != PHX_COMPUTE_OK && local.first_error_chunk < min_error_chunk) {
        min_error_chunk = local.first_error_chunk;
        min_error_status = local.first_error_status;
      }
    }
    if (min_failure) std::rethrow_exception(min_failure);
    return min_error_status;
  }

  std::size_t count;
  ParallelRequest request;
  const void* context;
  parallel_detail::BorrowedBody body;
  std::size_t chunk_count;
  std::size_t participants;
  alignas(64) std::atomic<std::size_t> next{0};
  alignas(64) std::array<WorkerSlot, kInlineSlots> inline_slots{};
  std::vector<WorkerSlot> overflow_slots;
};

class WorkerPool final {
 public:
  ~WorkerPool() { shutdown(); }
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;
  WorkerPool() = default;

  void run(Job& job, std::size_t worker_count) {
    ensure_workers(worker_count);
    {
      const std::lock_guard lock(work_mutex_);
      job_ = &job;
      active_workers_ = worker_count;
      pending_workers_ = worker_count;
      ++generation_;
    }
    work_changed_.notify_all();
    job.run(0);
    check_process(process_id());  // A caller callback may have forked.
    {
      std::unique_lock lock(work_mutex_);
      workers_joined_.wait(lock, [this] { return pending_workers_ == 0; });
      job_ = nullptr;
      active_workers_ = 0;
    }
  }

  void shutdown() noexcept {
    if (closed_.exchange(true, std::memory_order_acq_rel)) return;
    close_global_lease();
    {
      const std::lock_guard lock(work_mutex_);
      stopping_ = true;
      ++generation_;
    }
    work_changed_.notify_all();
    // Workers must leave their condition-variable wait before jthread joins.
    workers_.clear();
  }

 private:
  void ensure_workers(std::size_t count) {
    const std::lock_guard lock(work_mutex_);
    workers_.reserve(std::max(workers_.size(), count));
    const std::size_t initial_generation = generation_;
    while (workers_.size() < count) {
      const std::size_t index = workers_.size();
      workers_.emplace_back(
          [this, index, initial_generation] { worker(index, initial_generation); });
    }
  }

  void worker(std::size_t index, std::size_t seen_generation) noexcept {
    std::unique_lock lock(work_mutex_);
    for (;;) {
      work_changed_.wait(
          lock, [this, &seen_generation] { return stopping_ || generation_ != seen_generation; });
      if (stopping_) return;
      seen_generation = generation_;
      if (index >= active_workers_) continue;
      Job* const job = job_;
      lock.unlock();
      job->run(index + 1);
      if (pool_process.load(std::memory_order_relaxed) != process_id()) return;
      lock.lock();
      --pending_workers_;
      if (pending_workers_ == 0) workers_joined_.notify_one();
    }
  }

  std::atomic<bool> closed_{false};

  std::mutex work_mutex_;
  std::condition_variable work_changed_;
  std::condition_variable workers_joined_;
  std::vector<std::jthread> workers_;
  Job* job_ = nullptr;
  std::size_t active_workers_ = 0;
  std::size_t pending_workers_ = 0;
  std::size_t generation_ = 0;
  bool stopping_ = false;
};

struct PoolLifetime final {
  std::unique_ptr<WorkerPool> pool = std::make_unique<WorkerPool>();

  ~PoolLifetime() {
    // Destroying inherited jthreads or synchronization objects in a forked
    // child is unsafe; the child refuses every call before reaching this pool.
    if (pool_process.load(std::memory_order_acquire) != process_id()) {
      [[maybe_unused]] const WorkerPool* leaked = pool.release();
      return;
    }
    // Closing waits for the top-level lease to be released before this pool
    // is destroyed. Nested calls stay within that lease.
    pool->shutdown();
    pool.reset();
  }
};

WorkerPool& process_pool(int process) {
  register_process(process);
  static PoolLifetime lifetime;
  return *lifetime.pool;
}

}  // namespace

int32_t parallel_detail::parallel_for_erased(std::size_t count, ParallelRequest request,
                                             const void* context, BorrowedBody body) {
  const int process = process_id();
  check_process(process);
  if (request.chunk_size == 0 || request.parallelism == 0 || body == nullptr) {
    return PHX_COMPUTE_INVALID_ARGUMENT;
  }
  if (count == 0) return PHX_COMPUTE_OK;

  const std::size_t chunks = count / request.chunk_size + (count % request.chunk_size != 0);
  if (region_depth != 0) {
    return run_inline(count, request, chunks, context, body);
  }

  const GlobalLease lease(process);
  const std::size_t participants = std::min(chunks, static_cast<std::size_t>(request.parallelism));
  if (participants <= 1) {
    return run_inline(count, request, chunks, context, body);
  }

  WorkerPool& pool = process_pool(process);
  Job job(count, request, context, body, chunks, participants);
  pool.run(job, participants - 1);
  return job.result();
}

}  // namespace phx::compute
