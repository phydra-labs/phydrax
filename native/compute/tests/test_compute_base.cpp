//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Layer 0 (phx_compute_base) unit tests: identity, FP self-test, C ABI guards,
// FlatHashMap/FlatHashSet, deterministic parallel_for, JAX-compatible
// Threefry2x32 reference vectors, pure-C++ BLAS/LAPACK fallbacks (potrf, trsm,
// syrk, herk, gemm, geqp3 on real & complex matrices), and BLAS table
// registration & dispatch.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "base/blas_dispatch.hpp"
#include "base/capi_guard.hpp"
#include "base/flat_hash.hpp"
#include "base/parallel.hpp"
#include "base/threefry.hpp"
#include "check.hpp"
#include "phx_compute_base.h"

namespace {

using C64 = std::complex<float>;
using C128 = std::complex<double>;

inline std::size_t idx(int32_t row, int32_t col, int32_t ld) noexcept {
  return static_cast<std::size_t>(row) +
         static_cast<std::size_t>(col) * static_cast<std::size_t>(ld);
}

void test_identity_and_self_test() {
  const char* version = phx_compute_version();
  PHX_CHECK(version != nullptr && std::strcmp(version, PHX_COMPUTE_VERSION) == 0);

  const char* hash = phx_compute_build_hash();
  PHX_CHECK(hash != nullptr && std::strlen(hash) == 64);
  if (hash != nullptr) {
    for (std::size_t i = 0; i < 64; ++i) {
      const char ch = hash[i];
      PHX_CHECK((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
    }
  }

  PHX_CHECK(phx_compute_self_test(nullptr) == PHX_COMPUTE_INVALID_ARGUMENT);
  int32_t failed = -1;
  PHX_CHECK(phx_compute_self_test(&failed) == PHX_COMPUTE_OK);
  PHX_CHECK(failed == 0);

  const int32_t has_ffi = phx_compute_has_xla_ffi();
  const int64_t ffi_count = phx_compute_ffi_handler_count();
#if defined(PHX_COMPUTE_HAS_XLA_FFI) && PHX_COMPUTE_HAS_XLA_FFI
  PHX_CHECK(has_ffi == 1);
  PHX_CHECK(ffi_count >= 1);
  bool found_ping = false;
  for (int64_t i = 0; i < ffi_count; ++i) {
    const char* name = phx_compute_ffi_handler_name(i);
    void* ptr = phx_compute_ffi_handler_ptr(i);
    PHX_CHECK(name != nullptr && name[0] != '\0');
    PHX_CHECK(ptr != nullptr);
    if (name != nullptr && std::strcmp(name, "phydrax_cpu_compute_ping_f64") == 0) {
      found_ping = true;
    }
    if (i > 0) {
      const char* prev = phx_compute_ffi_handler_name(i - 1);
      PHX_CHECK(prev != nullptr && name != nullptr && std::strcmp(prev, name) < 0);
    }
  }
  PHX_CHECK(found_ping);
#else
  PHX_CHECK(has_ffi == 0);
  PHX_CHECK(ffi_count == 0);
#endif
  PHX_CHECK(phx_compute_ffi_handler_name(-1) == nullptr);
  PHX_CHECK(phx_compute_ffi_handler_ptr(-1) == nullptr);
  PHX_CHECK(phx_compute_ffi_handler_name(ffi_count) == nullptr);
  PHX_CHECK(phx_compute_ffi_handler_ptr(ffi_count) == nullptr);
}

void test_capi_guard() {
  using phx::compute::addressable;
  using phx::compute::checked_mul_size;
  using phx::compute::guarded;

  static_assert(noexcept(guarded([]() -> int32_t { return PHX_COMPUTE_OK; })));
  PHX_CHECK(guarded([]() -> int32_t { return PHX_COMPUTE_RANGE_ERROR; }) ==
            PHX_COMPUTE_RANGE_ERROR);
  PHX_CHECK(guarded([]() -> int32_t { throw std::bad_alloc(); }) == PHX_COMPUTE_ALLOCATION_FAILURE);
  PHX_CHECK(guarded([]() -> int32_t { throw std::bad_array_new_length(); }) ==
            PHX_COMPUTE_ALLOCATION_FAILURE);
  PHX_CHECK(guarded([]() -> int32_t { throw std::invalid_argument("bad"); }) ==
            PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(guarded([]() -> int32_t { throw std::length_error("overflow"); }) ==
            PHX_COMPUTE_INDEX_RANGE_ERROR);
  PHX_CHECK(guarded([]() -> int32_t { throw std::logic_error("internal"); }) ==
            PHX_COMPUTE_INTERNAL_ERROR);
  PHX_CHECK(guarded([]() -> int32_t { throw 42; }) == PHX_COMPUTE_INTERNAL_ERROR);

  const int64_t limit = std::numeric_limits<int64_t>::max();
  PHX_CHECK(addressable(0, 0, sizeof(double)));
  PHX_CHECK(addressable(limit, 0, sizeof(double)));
  PHX_CHECK(addressable(1000, 16, sizeof(double)));
  PHX_CHECK(!addressable(-1, 4, sizeof(double)));
  PHX_CHECK(!addressable(4, -1, sizeof(double)));
  PHX_CHECK(!addressable(4, 4, 0));
  PHX_CHECK(!addressable(int64_t{1} << 60, 3, sizeof(double)));
  PHX_CHECK(!addressable(limit / 2, 2, sizeof(double)));

  std::size_t prod = 0;
  PHX_CHECK(checked_mul_size(1024, 2048, prod) && prod == 2097152);
  PHX_CHECK(checked_mul_size(0, std::numeric_limits<std::size_t>::max(), prod) && prod == 0);
  PHX_CHECK(!checked_mul_size(std::numeric_limits<std::size_t>::max(), 2, prod));
}

void test_flat_hash() {
  using phx::compute::FlatHashMap;
  using phx::compute::FlatHashSet;

  FlatHashMap<int64_t, int64_t> map;
  for (int64_t i = 0; i < 512; ++i) {
    auto [it, inserted] = map.emplace(i * 17 - 100, i * i);
    PHX_CHECK(inserted);
    PHX_CHECK(it->second == i * i);
  }
  PHX_CHECK(map.size() == 512);
  // Backward-shift erase every even key.
  for (int64_t i = 0; i < 512; i += 2) {
    PHX_CHECK(map.erase(i * 17 - 100) == 1);
    PHX_CHECK(map.erase(i * 17 - 100) == 0);
  }
  PHX_CHECK(map.size() == 256);
  for (int64_t i = 0; i < 512; ++i) {
    const auto it = map.find(i * 17 - 100);
    if (i % 2 == 0) {
      PHX_CHECK(it == map.end());
    } else {
      PHX_CHECK(it != map.end() && it->second == i * i);
    }
  }

  FlatHashMap<int64_t, int64_t> copy = map;
  PHX_CHECK(copy.size() == map.size());
  for (const auto& [k, v] : copy) {
    PHX_CHECK(map.find(k) != map.end() && map.find(k)->second == v);
  }

  FlatHashSet<std::pair<int32_t, int32_t>> set;
  for (int32_t i = 0; i < 100; ++i) {
    PHX_CHECK(set.insert({i, i + 1}).second);
  }
  PHX_CHECK(!set.insert({10, 11}).second);
  PHX_CHECK(set.erase({10, 11}) == 1);
  PHX_CHECK(!set.contains({10, 11}));
  PHX_CHECK(set.size() == 99);
}

struct ParallelCapiState {
  std::vector<int64_t> values;
  std::vector<int64_t> chunk_ids;
  std::atomic<int64_t> calls{0};
};

int32_t parallel_fill_cb(void* context, int64_t begin, int64_t end, int64_t chunk_index) {
  auto& state = *static_cast<ParallelCapiState*>(context);
  state.calls.fetch_add(1, std::memory_order_relaxed);
  for (int64_t i = begin; i < end; ++i) {
    state.values[static_cast<std::size_t>(i)] = i * 3 + 7;
    state.chunk_ids[static_cast<std::size_t>(i)] = chunk_index;
  }
  return PHX_COMPUTE_OK;
}

int32_t parallel_error_cb(void* context, int64_t, int64_t, int64_t chunk_index) {
  auto& calls = *static_cast<std::atomic<int64_t>*>(context);
  calls.fetch_add(1, std::memory_order_relaxed);
  if (chunk_index == 2) return PHX_COMPUTE_RANGE_ERROR;
  if (chunk_index == 5) return PHX_COMPUTE_UNRESOLVED;
  return PHX_COMPUTE_OK;
}

void test_parallel_for_determinism() {
  constexpr int64_t kCount = 503;
  constexpr int64_t kChunk = 13;
  const int64_t expected_chunks = (kCount + kChunk - 1) / kChunk;

  std::vector<int64_t> baseline_vals;
  std::vector<int64_t> baseline_chunks;
  for (const int32_t workers : {1, 2, 4, 8}) {
    ParallelCapiState state{std::vector<int64_t>(kCount, -1), std::vector<int64_t>(kCount, -1)};
    PHX_CHECK(phx_compute_parallel_for(kCount, kChunk, workers, parallel_fill_cb, &state) ==
              PHX_COMPUTE_OK);
    PHX_CHECK(state.calls.load() == expected_chunks);
    for (int64_t i = 0; i < kCount; ++i) {
      PHX_CHECK(state.values[static_cast<std::size_t>(i)] == i * 3 + 7);
      PHX_CHECK(state.chunk_ids[static_cast<std::size_t>(i)] == i / kChunk);
    }
    if (workers == 1) {
      baseline_vals = state.values;
      baseline_chunks = state.chunk_ids;
    } else {
      PHX_CHECK(state.values == baseline_vals);
      PHX_CHECK(state.chunk_ids == baseline_chunks);
    }
  }

  // Zero count succeeds without invoking callbacks.
  ParallelCapiState empty_state;
  PHX_CHECK(phx_compute_parallel_for(0, 8, 4, parallel_fill_cb, &empty_state) == PHX_COMPUTE_OK);
  PHX_CHECK(empty_state.calls.load() == 0);

  // First error by lowest chunk_index wins after all chunks complete.
  std::atomic<int64_t> error_calls{0};
  PHX_CHECK(phx_compute_parallel_for(8, 1, 4, parallel_error_cb, &error_calls) ==
            PHX_COMPUTE_RANGE_ERROR);
  PHX_CHECK(error_calls.load() == 8);

  // Nested parallel_for executes cleanly inline without deadlock.
  std::vector<int32_t> grid(64, 0);
  const int32_t nested_status = phx::compute::parallel_for(
      8, phx::compute::ParallelRequest{2, 4},
      [&](std::size_t r_begin, std::size_t r_end, phx::compute::ChunkContext&) -> int32_t {
        for (std::size_t r = r_begin; r < r_end; ++r) {
          const int32_t inner = phx::compute::parallel_for(
              8, phx::compute::ParallelRequest{3, 4},
              [&](std::size_t c_begin, std::size_t c_end, phx::compute::ChunkContext&) {
                for (std::size_t c = c_begin; c < c_end; ++c) {
                  grid[r * 8 + c] = static_cast<int32_t>(r * 10 + c);
                }
              });
          if (inner != PHX_COMPUTE_OK) return inner;
        }
        return PHX_COMPUTE_OK;
      });
  PHX_CHECK(nested_status == PHX_COMPUTE_OK);
  for (std::size_t r = 0; r < 8; ++r) {
    for (std::size_t c = 0; c < 8; ++c) {
      PHX_CHECK(grid[r * 8 + c] == static_cast<int32_t>(r * 10 + c));
    }
  }

  // Invalid argument validation.
  PHX_CHECK(phx_compute_parallel_for(-1, 1, 1, parallel_fill_cb, &empty_state) ==
            PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_parallel_for(4, 0, 1, parallel_fill_cb, &empty_state) ==
            PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_parallel_for(4, 1, 0, parallel_fill_cb, &empty_state) ==
            PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_parallel_for(4, 1, 1, nullptr, nullptr) == PHX_COMPUTE_INVALID_ARGUMENT);
}

#if !defined(_WIN32)
void test_parallel_for_fork() {
  const auto run = [](uint32_t parallelism) {
    std::array<int, 8> values{};
    const int32_t status = phx::compute::parallel_for(
        values.size(), phx::compute::ParallelRequest{2, parallelism},
        [&](std::size_t begin, std::size_t end, phx::compute::ChunkContext&) {
          for (std::size_t i = begin; i < end; ++i) values[i] = static_cast<int>(i * i);
        });
    return std::pair{status, values};
  };
  const auto check_child = [](pid_t pid) {
    PHX_CHECK(pid >= 0);
    if (pid <= 0) return;
    int status = 0;
    PHX_CHECK(waitpid(pid, &status, 0) == pid);
    PHX_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  };

  constexpr std::array<int, 8> expected{0, 1, 4, 9, 16, 25, 36, 49};
  PHX_CHECK(run(1) == (std::pair{static_cast<int32_t>(PHX_COMPUTE_OK), expected}));

  // The child can run even if another thread held the parent-only serial lease.
  std::atomic<bool> entered{false};
  std::atomic<bool> finish{false};
  {
    const std::jthread serial([&] {
      (void)phx::compute::parallel_for(
          1, phx::compute::ParallelRequest{1, 1},
          [&](std::size_t, std::size_t, phx::compute::ChunkContext&) {
            entered.store(true, std::memory_order_release);
            entered.notify_one();
            finish.wait(false, std::memory_order_acquire);
          });
    });
    entered.wait(false, std::memory_order_acquire);
    const pid_t pid = fork();
    if (pid == 0) {
      alarm(3);
      const auto [status, values] = run(1);
      _exit(status == PHX_COMPUTE_OK && values == expected ? 0 : 1);
    }
    finish.store(true, std::memory_order_release);
    finish.notify_one();
    check_child(pid);
  }

  // Starting actual workers changes the contract, even for inline child requests.
  PHX_CHECK(run(2) == (std::pair{static_cast<int32_t>(PHX_COMPUTE_OK), expected}));
  const pid_t pid = fork();
  if (pid == 0) {
    alarm(3);
    bool invoked = false;
    const int32_t status = phx_compute_parallel_for(
        8, 2, 1,
        [](void* context, int64_t, int64_t, int64_t) -> int32_t {
          *static_cast<bool*>(context) = true;
          return PHX_COMPUTE_OK;
        },
        &invoked);
    _exit(status == PHX_COMPUTE_INTERNAL_ERROR && !invoked ? 0 : 1);
  }
  check_child(pid);
}
#endif

void test_threefry_jax_vectors() {
  using phx::compute::fold_in;
  using phx::compute::randint;
  using phx::compute::randint_i32;
  using phx::compute::random_bits32;
  using phx::compute::random_bits64;
  using phx::compute::split_at;
  using phx::compute::threefry_key;
  using phx::compute::ThreefryKey;
  using phx::compute::uniform_f32;
  using phx::compute::uniform_f64;

  // All expected constants were generated directly from JAX 0.12.0
  // (`jax.random.key`, `fold_in`, `split`, `bits`, `uniform`, `randint`).
  const ThreefryKey k0 = threefry_key(0ULL);
  PHX_CHECK(k0.k0 == 0u && k0.k1 == 0u);

  const ThreefryKey k42 = threefry_key(42ULL);
  PHX_CHECK(k42.k0 == 0u && k42.k1 == 42u);

  const ThreefryKey kbig = threefry_key(0x123456789ABCDEF0ULL);
  PHX_CHECK(kbig.k0 == 305419896u && kbig.k1 == 2596069104u);

  const ThreefryKey f1 = fold_in(k42, 7u);
  PHX_CHECK(f1.k0 == 2547012911u && f1.k1 == 1371500959u);
  const ThreefryKey f2 = fold_in(k42, 0xDEADBEEFu);
  PHX_CHECK(f2.k0 == 1644914347u && f2.k1 == 3512592124u);

  const std::array<ThreefryKey, 3> expected_split = {{
      {1832780943u, 270669613u},
      {64467757u, 2916123636u},
      {2465931498u, 255383827u},
  }};
  for (uint64_t i = 0; i < 3; ++i) {
    PHX_CHECK(split_at(k42, i) == expected_split[static_cast<std::size_t>(i)]);
  }

  const std::array<uint32_t, 4> expected_b32 = {0x7d1c13a2u, 0xae0730d9u, 0x9dc3f9f9u, 0x8f9ec1d7u};
  const std::array<uint64_t, 4> expected_b64 = {0x6d3e048f1022172dULL, 0x03d7b32dadd083f4ULL,
                                                0x92fb20ea0f38d913ULL, 0xbad56946354ba891ULL};
  const std::array<uint32_t, 4> expected_u32_bits = {0x3efa3824u, 0x3f2e0730u, 0x3f1dc3f8u,
                                                     0x3f0f9ec0u};
  const std::array<uint64_t, 4> expected_u64_bits = {0x3fdb4f8123c40884ULL, 0x3f8ebd996d6e8400ULL,
                                                     0x3fe25f641d41e71aULL, 0x3fe75aad28c6a974ULL};
  const std::array<int32_t, 4> expected_ri32_pos = {64, 34, 91, 29};
  const std::array<int32_t, 4> expected_ri32_neg = {-6, -36, 21, 19};
  const std::array<int64_t, 4> expected_ri64_pos = {607405, 881978, 751603, 405041};
  const std::array<int64_t, 4> expected_ri64_neg = {-915, -282, -497, -729};

  for (uint64_t i = 0; i < 4; ++i) {
    const auto s = static_cast<std::size_t>(i);
    PHX_CHECK(random_bits32(k42, i) == expected_b32[s]);
    PHX_CHECK(random_bits64(k42, i) == expected_b64[s]);
    PHX_CHECK(std::bit_cast<uint32_t>(uniform_f32(k42, i)) == expected_u32_bits[s]);
    PHX_CHECK(std::bit_cast<uint64_t>(uniform_f64(k42, i)) == expected_u64_bits[s]);
    PHX_CHECK(randint_i32(k42, i, 10, 100) == expected_ri32_pos[s]);
    PHX_CHECK(randint_i32(k42, i, -50, 50) == expected_ri32_neg[s]);
    PHX_CHECK(randint(k42, i, 10, 1000000) == expected_ri64_pos[s]);
    PHX_CHECK(randint(k42, i, -1000, 1000) == expected_ri64_neg[s]);
  }
  PHX_CHECK(randint_i32(k42, 0, 5, 5) == 5);
  PHX_CHECK(randint_i32(k42, 0, 5, 2) == 5);
  PHX_CHECK(randint(k42, 0, -7, -7) == -7);
}

void test_blas_fallback_potrf_and_trsm() {
  namespace fb = phx::compute::blas_fallback;

  // 4x4 real SPD matrix A = B * B^T + I.
  constexpr int32_t n = 4;
  std::vector<double> b_gen(n * n);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < n; ++i) {
      b_gen[idx(i, j, n)] = 0.3 * static_cast<double>(i + 1) - 0.2 * static_cast<double>(j - 1) +
                            (i == j ? 2.0 : 0.0);
    }
  }
  std::vector<double> a_spd(n * n, 0.0);
  fb::gemm('N', 'T', n, n, n, 1.0, b_gen.data(), n, b_gen.data(), n, 0.0, a_spd.data(), n);
  for (int32_t i = 0; i < n; ++i) {
    a_spd[idx(i, i, n)] += 1.0;
  }

  // Lower Cholesky.
  std::vector<double> l_mat = a_spd;
  int32_t info = -1;
  fb::potrf('L', n, l_mat.data(), n, info);
  PHX_CHECK(info == 0);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < j; ++i) {
      l_mat[idx(i, j, n)] = 0.0;
    }
  }
  std::vector<double> recon(n * n, std::numeric_limits<double>::quiet_NaN());
  fb::gemm('N', 'T', n, n, n, 1.0, l_mat.data(), n, l_mat.data(), n, 0.0, recon.data(), n);
  for (std::size_t k = 0; k < a_spd.size(); ++k) {
    PHX_CHECK_NEAR(recon[k], a_spd[k], 1e-12);
  }

  // Upper Cholesky.
  std::vector<double> u_mat = a_spd;
  fb::potrf('U', n, u_mat.data(), n, info);
  PHX_CHECK(info == 0);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = j + 1; i < n; ++i) {
      u_mat[idx(i, j, n)] = 0.0;
    }
  }
  std::vector<double> recon_u(n * n, 0.0);
  fb::gemm('T', 'N', n, n, n, 1.0, u_mat.data(), n, u_mat.data(), n, 0.0, recon_u.data(), n);
  for (std::size_t k = 0; k < a_spd.size(); ++k) {
    PHX_CHECK_NEAR(recon_u[k], a_spd[k], 1e-12);
  }

  // Indefinite matrix reports positive 1-based leading minor index.
  double indef[4] = {1.0, 2.0, 2.0, 1.0};
  fb::potrf('L', 2, indef, 2, info);
  PHX_CHECK(info == 2);

  // TRSM left & right, N & T, L & U, unit & non-unit.
  constexpr int32_t nrhs = 3;
  std::vector<double> rhs(n * nrhs);
  for (int32_t j = 0; j < nrhs; ++j) {
    for (int32_t i = 0; i < n; ++i) {
      rhs[idx(i, j, n)] = static_cast<double>((i + 1) * (j + 2)) * 0.5;
    }
  }
  std::vector<double> sol = rhs;
  fb::trsm('L', 'L', 'N', 'N', n, nrhs, 2.0, l_mat.data(), n, sol.data(), n);
  std::vector<double> check(n * nrhs, 0.0);
  fb::gemm('N', 'N', n, nrhs, n, 1.0, l_mat.data(), n, sol.data(), n, 0.0, check.data(), n);
  for (std::size_t k = 0; k < rhs.size(); ++k) {
    PHX_CHECK_NEAR(check[k], 2.0 * rhs[k], 1e-12);
  }

  // Right-side solve X * L^T = 1.5 * Y (Y is nrhs x n).
  std::vector<double> rhs_r(nrhs * n);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < nrhs; ++i) {
      rhs_r[idx(i, j, nrhs)] = static_cast<double>(i - 2 * j + 5);
    }
  }
  std::vector<double> sol_r = rhs_r;
  fb::trsm('R', 'L', 'T', 'N', nrhs, n, 1.5, l_mat.data(), n, sol_r.data(), nrhs);
  std::vector<double> check_r(nrhs * n, 0.0);
  fb::gemm('N', 'T', nrhs, n, n, 1.0, sol_r.data(), nrhs, l_mat.data(), n, 0.0, check_r.data(),
           nrhs);
  for (std::size_t k = 0; k < rhs_r.size(); ++k) {
    PHX_CHECK_NEAR(check_r[k], 1.5 * rhs_r[k], 1e-12);
  }

  // Complex 4x4 HPD matrix H = Z * Z^H + 2*I.
  std::vector<C128> z_gen(n * n);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < n; ++i) {
      z_gen[idx(i, j, n)] = C128{0.4 * (i + 1) - 0.1 * j, 0.25 * (j - i) + (i == j ? 0.5 : 0.0)};
    }
  }
  std::vector<C128> h_mat(n * n, C128{0.0, 0.0});
  fb::gemm('N', 'C', n, n, n, C128{1.0, 0.0}, z_gen.data(), n, z_gen.data(), n, C128{0.0, 0.0},
           h_mat.data(), n);
  for (int32_t i = 0; i < n; ++i) {
    h_mat[idx(i, i, n)] += C128{2.0, 0.0};
  }

  std::vector<C128> cl_mat = h_mat;
  fb::potrf('L', n, cl_mat.data(), n, info);
  PHX_CHECK(info == 0);
  for (int32_t j = 0; j < n; ++j) {
    PHX_CHECK_NEAR(cl_mat[idx(j, j, n)].imag(), 0.0, 1e-15);
    for (int32_t i = 0; i < j; ++i) {
      cl_mat[idx(i, j, n)] = C128{0.0, 0.0};
    }
  }
  std::vector<C128> h_recon(n * n, C128{0.0, 0.0});
  fb::gemm('N', 'C', n, n, n, C128{1.0, 0.0}, cl_mat.data(), n, cl_mat.data(), n, C128{0.0, 0.0},
           h_recon.data(), n);
  for (std::size_t k = 0; k < h_mat.size(); ++k) {
    PHX_CHECK_NEAR(h_recon[k].real(), h_mat[k].real(), 1e-12);
    PHX_CHECK_NEAR(h_recon[k].imag(), h_mat[k].imag(), 1e-12);
  }

  // Complex TRSM: solve X * L^H = (2 - i) * B.
  std::vector<C128> c_rhs(nrhs * n);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = 0; i < nrhs; ++i) {
      c_rhs[idx(i, j, nrhs)] = C128{static_cast<double>(i + j), static_cast<double>(i - j)};
    }
  }
  std::vector<C128> c_sol = c_rhs;
  const C128 alpha{2.0, -1.0};
  fb::trsm('R', 'L', 'C', 'N', nrhs, n, alpha, cl_mat.data(), n, c_sol.data(), nrhs);
  std::vector<C128> c_chk(nrhs * n, C128{0.0, 0.0});
  fb::gemm('N', 'C', nrhs, n, n, C128{1.0, 0.0}, c_sol.data(), nrhs, cl_mat.data(), n,
           C128{0.0, 0.0}, c_chk.data(), nrhs);
  for (std::size_t k = 0; k < c_rhs.size(); ++k) {
    const C128 expected = alpha * c_rhs[k];
    PHX_CHECK_NEAR(c_chk[k].real(), expected.real(), 1e-12);
    PHX_CHECK_NEAR(c_chk[k].imag(), expected.imag(), 1e-12);
  }

  // Float single-precision smoke check for potrf + trsm.
  float s_mat[4] = {4.0f, 2.0f, 2.0f, 5.0f};
  fb::potrf('L', 2, s_mat, 2, info);
  PHX_CHECK(info == 0);
  PHX_CHECK_NEAR(s_mat[0], 2.0, 1e-6);
  PHX_CHECK_NEAR(s_mat[1], 1.0, 1e-6);
  PHX_CHECK_NEAR(s_mat[3], 2.0, 1e-6);

  C64 c_mat[4] = {{4.0f, 0.0f}, {2.0f, 2.0f}, {2.0f, -2.0f}, {6.0f, 0.0f}};
  fb::potrf('L', 2, c_mat, 2, info);
  PHX_CHECK(info == 0);
  PHX_CHECK_NEAR(c_mat[0].real(), 2.0, 1e-6);
  PHX_CHECK_NEAR(c_mat[1].real(), 1.0, 1e-6);
  PHX_CHECK_NEAR(c_mat[1].imag(), 1.0, 1e-6);
  PHX_CHECK_NEAR(c_mat[3].real(), 2.0, 1e-6);
}

void test_blas_fallback_syrk_herk() {
  namespace fb = phx::compute::blas_fallback;

  constexpr int32_t n = 3;
  constexpr int32_t k = 4;
  std::vector<double> a(n * k);
  for (int32_t j = 0; j < k; ++j) {
    for (int32_t i = 0; i < n; ++i) {
      a[idx(i, j, n)] = 0.5 * static_cast<double>(i + 1) - 0.3 * static_cast<double>(j);
    }
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> c_syrk(n * n, nan);
  fb::syrk('L', 'N', n, k, 2.0, a.data(), n, 0.0, c_syrk.data(), n);
  std::vector<double> c_ref(n * n, 0.0);
  fb::gemm('N', 'T', n, n, k, 2.0, a.data(), n, a.data(), n, 0.0, c_ref.data(), n);
  for (int32_t j = 0; j < n; ++j) {
    for (int32_t i = j; i < n; ++i) {
      PHX_CHECK_NEAR(c_syrk[idx(i, j, n)], c_ref[idx(i, j, n)], 1e-12);
    }
  }

  // Complex HERK with nonzero beta and imaginary garbage on input diagonal.
  std::vector<C128> za(n * k);
  for (int32_t j = 0; j < k; ++j) {
    for (int32_t i = 0; i < n; ++i) {
      za[idx(i, j, n)] = C128{0.3 * (i - j), 0.2 * (i + j + 1)};
    }
  }
  std::vector<C128> zc(n * n, C128{1.0, 99.0});
  fb::herk('U', 'N', n, k, -1.5, za.data(), n, 2.0, zc.data(), n);
  std::vector<C128> zref(n * n, C128{1.0, 99.0});
  for (int32_t i = 0; i < n; ++i) {
    zref[idx(i, i, n)] = C128{1.0, 0.0};
  }
  fb::gemm('N', 'C', n, n, k, C128{-1.5, 0.0}, za.data(), n, za.data(), n, C128{2.0, 0.0},
           zref.data(), n);
  for (int32_t j = 0; j < n; ++j) {
    PHX_CHECK_NEAR(zc[idx(j, j, n)].imag(), 0.0, 1e-15);
    for (int32_t i = 0; i <= j; ++i) {
      PHX_CHECK_NEAR(zc[idx(i, j, n)].real(), zref[idx(i, j, n)].real(), 1e-12);
      PHX_CHECK_NEAR(zc[idx(i, j, n)].imag(), zref[idx(i, j, n)].imag(), 1e-12);
    }
  }
}

void test_blas_fallback_geqp3() {
  namespace fb = phx::compute::blas_fallback;

  // Real 5x4 rectangular matrix with one fixed column (col 2, 0-based index 1).
  {
    constexpr int32_t m = 5;
    constexpr int32_t n = 4;
    const std::vector<double> a_orig = {
        1.0, 2.0,  0.5, -1.0, 0.25,  // col 0
        0.1, 0.2,  0.1, 0.0,  -0.1,  // col 1 (small norm, but fixed!)
        4.0, -3.0, 2.0, 5.0,  -1.0,  // col 2 (largest norm)
        2.0, 1.0,  3.0, -2.0, 4.0,   // col 3
    };
    std::vector<double> a = a_orig;
    std::vector<int32_t> jpvt = {0, 1, 0, 0};
    std::vector<double> tau(n, 0.0);
    double work_query = 0.0;
    int32_t info = -1;
    fb::geqp3(m, n, a.data(), m, jpvt.data(), tau.data(), &work_query, -1, info);
    PHX_CHECK(info == 0 && work_query >= 1.0);
    const int32_t lwork = static_cast<int32_t>(work_query);
    std::vector<double> work(static_cast<std::size_t>(lwork), 0.0);
    fb::geqp3(m, n, a.data(), m, jpvt.data(), tau.data(), work.data(), lwork, info);
    PHX_CHECK(info == 0);
    // Fixed column (original col 2, 1-based) stays in slot 0.
    PHX_CHECK(jpvt[0] == 2);
    // Remaining free columns are ordered by decreasing |R_kk|.
    PHX_CHECK(std::abs(a[idx(1, 1, m)]) >= std::abs(a[idx(2, 2, m)]) - 1e-12);
    PHX_CHECK(std::abs(a[idx(2, 2, m)]) >= std::abs(a[idx(3, 3, m)]) - 1e-12);

    // Reconstruct Q = H_0 * H_1 * ... * H_{n-1} (m x m).
    std::vector<double> q(m * m, 0.0);
    for (int32_t i = 0; i < m; ++i)
      q[idx(i, i, m)] = 1.0;
    for (int32_t k = n - 1; k >= 0; --k) {
      std::vector<double> v(m, 0.0);
      v[static_cast<std::size_t>(k)] = 1.0;
      for (int32_t i = k + 1; i < m; ++i) {
        v[static_cast<std::size_t>(i)] = a[idx(i, k, m)];
      }
      for (int32_t j = 0; j < m; ++j) {
        double dot = 0.0;
        for (int32_t i = k; i < m; ++i) {
          dot += v[static_cast<std::size_t>(i)] * q[idx(i, j, m)];
        }
        const double factor = tau[static_cast<std::size_t>(k)] * dot;
        for (int32_t i = k; i < m; ++i) {
          q[idx(i, j, m)] -= v[static_cast<std::size_t>(i)] * factor;
        }
      }
    }
    // Check Q^T Q = I.
    std::vector<double> qtq(m * m, 0.0);
    fb::gemm('T', 'N', m, m, m, 1.0, q.data(), m, q.data(), m, 0.0, qtq.data(), m);
    for (int32_t j = 0; j < m; ++j) {
      for (int32_t i = 0; i < m; ++i) {
        PHX_CHECK_NEAR(qtq[idx(i, j, m)], i == j ? 1.0 : 0.0, 1e-12);
      }
    }
    // Check Q * R == A[:, jpvt - 1].
    std::vector<double> r(m * n, 0.0);
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t i = 0; i <= std::min(j, m - 1); ++i) {
        r[idx(i, j, m)] = a[idx(i, j, m)];
      }
    }
    std::vector<double> qr(m * n, 0.0);
    fb::gemm('N', 'N', m, n, m, 1.0, q.data(), m, r.data(), m, 0.0, qr.data(), m);
    for (int32_t j = 0; j < n; ++j) {
      const int32_t orig_col = jpvt[static_cast<std::size_t>(j)] - 1;
      for (int32_t i = 0; i < m; ++i) {
        PHX_CHECK_NEAR(qr[idx(i, j, m)], a_orig[idx(i, orig_col, m)], 1e-12);
      }
    }
  }

  // Complex 4x4 matrix verifying unitary Q and Q * R == A * P.
  {
    constexpr int32_t m = 4;
    constexpr int32_t n = 4;
    const std::vector<C128> a_orig = {
        {1.0, 1.0},  {0.0, -2.0}, {1.5, 0.5},  {-0.5, 1.0},   // col 0
        {3.0, -4.0}, {2.0, 1.0},  {-1.0, 2.0}, {0.5, -1.5},   // col 1
        {0.2, 0.1},  {-0.1, 0.3}, {0.0, -0.2}, {0.1, 0.1},    // col 2
        {-2.0, 1.0}, {1.0, 3.0},  {2.0, -1.0}, {-1.0, -2.0},  // col 3
    };
    std::vector<C128> a = a_orig;
    std::vector<int32_t> jpvt(n, 0);
    std::vector<C128> tau(n, C128{0.0, 0.0});
    std::vector<C128> work(16, C128{0.0, 0.0});
    std::vector<double> rwork(2 * n, 0.0);
    int32_t info = -1;
    fb::geqp3(m, n, a.data(), m, jpvt.data(), tau.data(), work.data(), 16, rwork.data(), info);
    PHX_CHECK(info == 0);
    for (int32_t k = 0; k < n; ++k) {
      // Diagonal entries of R are real per LAPACK ZLARFG/ZGEQP3.
      PHX_CHECK_NEAR(a[idx(k, k, m)].imag(), 0.0, 1e-12);
      if (k > 0) {
        PHX_CHECK(std::abs(a[idx(k - 1, k - 1, m)]) >= std::abs(a[idx(k, k, m)]) - 1e-12);
      }
    }

    // Reconstruct Q = H_0 * ... * H_{n-1} where H_k = I - tau_k * v_k * v_k^H.
    std::vector<C128> q(m * m, C128{0.0, 0.0});
    for (int32_t i = 0; i < m; ++i)
      q[idx(i, i, m)] = C128{1.0, 0.0};
    for (int32_t k = n - 1; k >= 0; --k) {
      std::vector<C128> v(m, C128{0.0, 0.0});
      v[static_cast<std::size_t>(k)] = C128{1.0, 0.0};
      for (int32_t i = k + 1; i < m; ++i) {
        v[static_cast<std::size_t>(i)] = a[idx(i, k, m)];
      }
      for (int32_t j = 0; j < m; ++j) {
        C128 dot{0.0, 0.0};
        for (int32_t i = k; i < m; ++i) {
          dot += std::conj(v[static_cast<std::size_t>(i)]) * q[idx(i, j, m)];
        }
        const C128 factor = tau[static_cast<std::size_t>(k)] * dot;
        for (int32_t i = k; i < m; ++i) {
          q[idx(i, j, m)] -= v[static_cast<std::size_t>(i)] * factor;
        }
      }
    }
    std::vector<C128> qhq(m * m, C128{0.0, 0.0});
    fb::gemm('C', 'N', m, m, m, C128{1.0, 0.0}, q.data(), m, q.data(), m, C128{0.0, 0.0},
             qhq.data(), m);
    for (int32_t j = 0; j < m; ++j) {
      for (int32_t i = 0; i < m; ++i) {
        PHX_CHECK_NEAR(qhq[idx(i, j, m)].real(), i == j ? 1.0 : 0.0, 1e-12);
        PHX_CHECK_NEAR(qhq[idx(i, j, m)].imag(), 0.0, 1e-12);
      }
    }
    std::vector<C128> r(m * n, C128{0.0, 0.0});
    for (int32_t j = 0; j < n; ++j) {
      for (int32_t i = 0; i <= j; ++i) {
        r[idx(i, j, m)] = a[idx(i, j, m)];
      }
    }
    std::vector<C128> qr(m * n, C128{0.0, 0.0});
    fb::gemm('N', 'N', m, n, m, C128{1.0, 0.0}, q.data(), m, r.data(), m, C128{0.0, 0.0}, qr.data(),
             m);
    for (int32_t j = 0; j < n; ++j) {
      const int32_t orig_col = jpvt[static_cast<std::size_t>(j)] - 1;
      for (int32_t i = 0; i < m; ++i) {
        PHX_CHECK_NEAR(qr[idx(i, j, m)].real(), a_orig[idx(i, orig_col, m)].real(), 1e-12);
        PHX_CHECK_NEAR(qr[idx(i, j, m)].imag(), a_orig[idx(i, orig_col, m)].imag(), 1e-12);
      }
    }
  }
}

void broken_dpotrf(const char*, const int32_t*, double*, const int32_t*, int32_t* info) {
  *info = 0;
}

std::atomic<int32_t> counting_dpotrf_calls{0};
void counting_dpotrf(const char* uplo, const int32_t* n, double* a, const int32_t* lda,
                     int32_t* info) {
  counting_dpotrf_calls.fetch_add(1, std::memory_order_relaxed);
  int32_t status = 0;
  phx::compute::blas_fallback::potrf(*uplo, *n, a, *lda, status);
  *info = status;
}

void test_blas_registration_and_dispatch() {
  PHX_CHECK(phx_compute_blas_registered() == 0);
  PHX_CHECK(phx_compute_register_blas_table(nullptr) == PHX_COMPUTE_INVALID_ARGUMENT);

  phx_blas_table missing = phx::compute::fallback_blas_table();
  missing.zgeqp3_ = nullptr;
  PHX_CHECK(phx_compute_register_blas_table(&missing) == PHX_COMPUTE_INVALID_ARGUMENT);
  PHX_CHECK(phx_compute_blas_registered() == 0);

  phx_blas_table broken = phx::compute::fallback_blas_table();
  broken.dpotrf_ = broken_dpotrf;
  PHX_CHECK(phx_compute_register_blas_table(&broken) == PHX_COMPUTE_INTERNAL_ERROR);
  PHX_CHECK(phx_compute_blas_registered() == 0);

  phx_blas_table valid = phx::compute::fallback_blas_table();
  valid.dpotrf_ = counting_dpotrf;
  counting_dpotrf_calls.store(0);
  PHX_CHECK(phx_compute_register_blas_table(&valid) == PHX_COMPUTE_OK);
  PHX_CHECK(phx_compute_blas_registered() == 1);
  // Self-test invoked dpotrf once during registration.
  PHX_CHECK(counting_dpotrf_calls.load() == 1);

  // Small front (<= 8) uses inline pure-C++ fallback without invoking registered pointer.
  double small_spd[4] = {4.0, 2.0, 2.0, 5.0};
  int32_t info = -1;
  phx::compute::blas::potrf('L', 2, small_spd, 2, info);
  PHX_CHECK(info == 0);
  PHX_CHECK(counting_dpotrf_calls.load() == 1);

  // Front larger than kSmallFrontThreshold (10x10) dispatches to registered table.
  constexpr int32_t big_n = 10;
  std::vector<double> big_spd(big_n * big_n, 0.0);
  for (int32_t i = 0; i < big_n; ++i) {
    big_spd[idx(i, i, big_n)] = 4.0;
    if (i + 1 < big_n) {
      big_spd[idx(i + 1, i, big_n)] = 1.0;
      big_spd[idx(i, i + 1, big_n)] = 1.0;
    }
  }
  phx::compute::blas::potrf('L', big_n, big_spd.data(), big_n, info);
  PHX_CHECK(info == 0);
  PHX_CHECK(counting_dpotrf_calls.load() == 2);
}

void test_base_audit_regressions() {
  // MEDIUM-2: phx_compute_self_test reports non-nearest host rounding honestly.
  {
    const int saved_round = std::fegetround();
    struct RoundRestore {
      int mode;
      ~RoundRestore() { std::fesetround(mode); }
    } restore{saved_round};
    if (std::fesetround(FE_TOWARDZERO) == 0) {
      int32_t failed = 0;
      PHX_CHECK(phx_compute_self_test(&failed) == PHX_COMPUTE_INTERNAL_ERROR);
      PHX_CHECK(failed == 1);
    }
  }
  {
    int32_t failed = -1;
    PHX_CHECK(phx_compute_self_test(&failed) == PHX_COMPUTE_OK);
    PHX_CHECK(failed == 0);
  }

  // LOW-3: blas_fallback::geqp3 preserves fixed jpvt columns when m == 0.
  namespace fb = phx::compute::blas_fallback;
  {
    std::vector<int32_t> jpvt = {0, 1, 0, 1};
    std::vector<double> work(16, 0.0);
    int32_t info = -1;
    fb::geqp3(0, 4, static_cast<double*>(nullptr), 1, jpvt.data(), static_cast<double*>(nullptr),
              work.data(), 16, info);
    PHX_CHECK(info == 0);
    PHX_CHECK(jpvt[0] == 2 && jpvt[1] == 4);
    PHX_CHECK((jpvt[2] == 1 && jpvt[3] == 3) || (jpvt[2] == 3 && jpvt[3] == 1));
  }
  {
    std::vector<int32_t> jpvt = {0, 1, 0, 1};
    std::vector<C128> work(16, C128{0.0, 0.0});
    std::vector<double> rwork(8, 0.0);
    int32_t info = -1;
    fb::geqp3(0, 4, static_cast<C128*>(nullptr), 1, jpvt.data(), static_cast<C128*>(nullptr),
              work.data(), 16, rwork.data(), info);
    PHX_CHECK(info == 0);
    PHX_CHECK(jpvt[0] == 2 && jpvt[1] == 4);
    PHX_CHECK((jpvt[2] == 1 && jpvt[3] == 3) || (jpvt[2] == 3 && jpvt[3] == 1));
  }

  // LOW-3: larfg_impl propagates NaN instead of silently returning tau = 0.
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> a = {1.0, qnan, 0.0};
    std::vector<int32_t> jpvt = {1};
    std::vector<double> tau(1, 0.0);
    std::vector<double> work(8, 0.0);
    int32_t info = -1;
    fb::geqp3(3, 1, a.data(), 3, jpvt.data(), tau.data(), work.data(), 8, info);
    PHX_CHECK(info == 0);
    PHX_CHECK(std::isnan(tau[0]));
    PHX_CHECK(std::isnan(a[0]));
  }
}

}  // namespace

int main() {
  test_identity_and_self_test();
  test_capi_guard();
  test_flat_hash();
#if !defined(_WIN32)
  test_parallel_for_fork();
#endif
  test_parallel_for_determinism();
  test_threefry_jax_vectors();
  test_blas_fallback_potrf_and_trsm();
  test_blas_fallback_syrk_herk();
  test_blas_fallback_geqp3();
  test_blas_registration_and_dispatch();
  test_base_audit_regressions();
  return phx::compute::test::finish("test_compute_base");
}
