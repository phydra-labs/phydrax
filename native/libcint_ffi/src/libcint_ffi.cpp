//
// Copyright © 2026 PHYDRA, Inc. All rights reserved.
//
// Plain C ABI + optional CPU XLA FFI wrapper around a dynamically loaded
// BSD-2-Clause libcint shared library. Supports batched multi-threaded 1e,
// 2e (8-fold symmetry + Schwarz screening), direct J/K (+ 1st/2nd nuclear
// JVPs), 3c2e/2c2e density fitting, scalar ECP, and 1st/2nd nuclear
// derivatives.
#include "phx_libcint.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(_MSC_VER)
#include <float.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#elif !defined(__aarch64__)
#include <cfenv>
#endif

#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
#include <xla/ffi/api/ffi.h>
#endif

#ifndef PHX_LIBCINT_VERSION
#error "PHX_LIBCINT_VERSION must be defined by the build."
#endif
#ifndef PHX_LIBCINT_BUILD_HASH
#error "PHX_LIBCINT_BUILD_HASH must be defined by the build."
#endif
#if !defined(PHX_LIBCINT_FP_CONTRACT_OFF) || !PHX_LIBCINT_FP_CONTRACT_OFF
#error "PHX_LIBCINT_FP_CONTRACT_OFF must be enabled by the build."
#endif

namespace {

// ---------------------------------------------------------------------------
// Boundary guards & checked arithmetic
// ---------------------------------------------------------------------------

template <class Body>
int32_t guarded(Body&& body) noexcept {
  try {
    return body();
  } catch (const std::bad_alloc&) {
    return PHX_LIBCINT_ALLOCATION_FAILURE;
  } catch (const std::invalid_argument&) {
    return PHX_LIBCINT_INVALID_ARGUMENT;
  } catch (const std::length_error&) {
    return PHX_LIBCINT_INDEX_RANGE_ERROR;
  } catch (...) {
    return PHX_LIBCINT_INTERNAL_ERROR;
  }
}

bool checked_mul_size(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
  if (a < 0 || b < 0) return false;
  if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

bool all_finite(const double* data, int64_t count) noexcept {
  if (count < 0) return false;
  if (count == 0) return true;
  if (data == nullptr) return false;
  for (int64_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Deterministic binary64 arithmetic self-test (matches phydrax-compute)
// ---------------------------------------------------------------------------

#if defined(_MSC_VER)
using FloatingPointMode = unsigned int;
constexpr FloatingPointMode kFloatingPointModeFields = _MCW_DN | _MCW_RC;
constexpr FloatingPointMode kGradualNearestMode = _DN_SAVE | _RC_NEAR;
FloatingPointMode read_fp_mode() noexcept {
  unsigned int control = 0;
  _controlfp_s(&control, 0, 0);
  return control & kFloatingPointModeFields;
}
void write_fp_mode(FloatingPointMode mode) noexcept {
  unsigned int control = 0;
  _controlfp_s(&control, mode, kFloatingPointModeFields);
}
#elif defined(__x86_64__) || defined(__i386__)
using FloatingPointMode = unsigned int;
constexpr FloatingPointMode kFloatingPointModeFields = (1u << 6) | (3u << 13) | (1u << 15);
constexpr FloatingPointMode kGradualNearestMode = 0;
FloatingPointMode read_fp_mode() noexcept { return _mm_getcsr() & kFloatingPointModeFields; }
void write_fp_mode(FloatingPointMode mode) noexcept {
  _mm_setcsr((_mm_getcsr() & ~kFloatingPointModeFields) | (mode & kFloatingPointModeFields));
}
#elif defined(__aarch64__)
using FloatingPointMode = std::uint64_t;
constexpr FloatingPointMode kFloatingPointModeFields =
    (std::uint64_t{1} << 0) | (std::uint64_t{1} << 1) | (std::uint64_t{3} << 22) |
    (std::uint64_t{1} << 24);
constexpr FloatingPointMode kGradualNearestMode = 0;
FloatingPointMode read_fp_mode() noexcept {
  std::uint64_t control = 0;
  __asm__ __volatile__("mrs %0, fpcr" : "=r"(control) : : "memory");
  return control & kFloatingPointModeFields;
}
void write_fp_mode(FloatingPointMode mode) noexcept {
  std::uint64_t control = 0;
  __asm__ __volatile__("mrs %0, fpcr" : "=r"(control) : : "memory");
  control = (control & ~kFloatingPointModeFields) | (mode & kFloatingPointModeFields);
  __asm__ __volatile__("msr fpcr, %0" : : "r"(control) : "memory");
}
#else
using FloatingPointMode = int;
constexpr FloatingPointMode kGradualNearestMode = FE_TONEAREST;
FloatingPointMode read_fp_mode() noexcept { return std::fegetround(); }
void write_fp_mode(FloatingPointMode mode) noexcept { std::fesetround(mode); }
#endif

void set_fp_mode(FloatingPointMode mode) noexcept {
  std::atomic_signal_fence(std::memory_order_seq_cst);
  write_fp_mode(mode);
  std::atomic_signal_fence(std::memory_order_seq_cst);
}

class GradualNearestScope final {
 public:
  GradualNearestScope() noexcept : saved_(read_fp_mode()) {
    if (saved_ != kGradualNearestMode) set_fp_mode(kGradualNearestMode);
  }
  ~GradualNearestScope() {
    if (saved_ != kGradualNearestMode) set_fp_mode(saved_);
  }
  GradualNearestScope(const GradualNearestScope&) = delete;
  GradualNearestScope& operator=(const GradualNearestScope&) = delete;

 private:
  FloatingPointMode saved_;
};

int32_t run_fp_self_test() noexcept {
  volatile double one = 1.0;
  volatile double half_ulp = 0x1p-53;
  volatile double above_half_ulp = 0x1.8p-53;
  volatile double above_one = 0x1.00000004p+0;
  volatile double below_one = 0x1.fffffff8p-1;
  volatile double smallest_normal = 0x1p-1022;
  volatile double half = 0.5;

  const double tie = one + half_ulp;
  const double up = one + above_half_ulp;
  const double down = -one - above_half_ulp;
  if (std::bit_cast<std::uint64_t>(tie) != std::bit_cast<std::uint64_t>(1.0) ||
      std::bit_cast<std::uint64_t>(up) != std::bit_cast<std::uint64_t>(0x1.0000000000001p+0) ||
      std::bit_cast<std::uint64_t>(down) != std::bit_cast<std::uint64_t>(-0x1.0000000000001p+0)) {
    return 1;
  }

  const double product_difference = above_one * below_one - one;
  if (product_difference != 0.0) return 2;
  volatile double horner_a = 0x1.5555555555555p-3;
  volatile double horner_r = 0x1.25fd6058ff452p-2;
  const double horner = horner_a * horner_r + half;
  if (std::bit_cast<std::uint64_t>(horner) != 0x3fe187fc8076a9b2ULL) return 2;

  volatile double least_subnormal = 0x1p-1074;
  const double subnormal = smallest_normal * half;
  const double doubled_sub = least_subnormal + least_subnormal;
  if (std::bit_cast<std::uint64_t>(subnormal) != std::bit_cast<std::uint64_t>(0x1p-1023) ||
      std::bit_cast<std::uint64_t>(subnormal + subnormal) !=
          std::bit_cast<std::uint64_t>(0x1p-1022) ||
      std::bit_cast<std::uint64_t>(doubled_sub) != std::bit_cast<std::uint64_t>(0x1p-1073)) {
    return 3;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Symbol names & operator metadata
// ---------------------------------------------------------------------------

constexpr std::array<const char*, PHX_LIBCINT_1E_COUNT> kInt1eNames = {
    "int1e_ovlp",        "int1e_kin",          "int1e_nuc",          "int1e_rinv",
    "int1e_ipovlp",      "int1e_ipkin",        "int1e_ipnuc",        "int1e_iprinv",
    "int1e_ipipovlp",    "int1e_ipovlpip",     "int1e_ipipkin",      "int1e_ipkinip",
    "int1e_ipipnuc",     "int1e_ipnucip",      "int1e_ipiprinv",     "int1e_iprinvip",
    "ECPscalar",         "ECPscalar_ipnuc",    "ECPscalar_iprinv",   "ECPscalar_ipipnuc",
    "ECPscalar_ipnucip", "ECPscalar_ipiprinv", "ECPscalar_iprinvip",
};

constexpr std::array<int32_t, PHX_LIBCINT_1E_COUNT> kInt1eComps = {
    1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 9, 9, 9, 9, 1, 3, 3, 9, 9, 9, 9,
};

constexpr std::array<bool, PHX_LIBCINT_1E_COUNT> kInt1eSymmetric = {
    true,  true,  true,  true,  false, false, false, false, false, false, false, false,
    false, false, false, false, true,  false, false, false, false, false, false,
};

constexpr std::array<const char*, PHX_LIBCINT_2E_COUNT> kInt2eNames = {
    "int2e", "int2e_ip1", "int2e_ipip1", "int2e_ip1ip2", "int2e_ipvip1",
};

constexpr std::array<int32_t, PHX_LIBCINT_2E_COUNT> kInt2eComps = {
    1, 3, 9, 9, 9,
};

constexpr std::array<const char*, PHX_LIBCINT_DF_COUNT> kDfNames = {
    "int3c2e",        "int3c2e_ip1",    "int3c2e_ip2",   "int3c2e_ipip1",
    "int3c2e_ipvip1", "int3c2e_ip1ip2", "int3c2e_ipip2", "int2c2e",
    "int2c2e_ip1",    "int2c2e_ip2",    "int2c2e_ipip1", "int2c2e_ip1ip2",
};

constexpr std::array<int32_t, PHX_LIBCINT_DF_COUNT> kDfComps = {
    1, 3, 3, 9, 9, 9, 9, 1, 3, 3, 9, 9,
};

bool is_ecp_op(int32_t op_code) noexcept {
  return op_code >= PHX_LIBCINT_1E_ECP_SCALAR && op_code < PHX_LIBCINT_1E_COUNT;
}

// ---------------------------------------------------------------------------
// Dynamic library state
// ---------------------------------------------------------------------------

#if defined(_WIN32)
using LibHandle = HMODULE;
LibHandle open_shared_library(const char* path) noexcept { return LoadLibraryA(path); }
void close_shared_library(LibHandle handle) noexcept {
  if (handle != nullptr) FreeLibrary(handle);
}
void* lookup_symbol(LibHandle handle, const char* name) noexcept {
  return reinterpret_cast<void*>(GetProcAddress(handle, name));
}
#else
using LibHandle = void*;
LibHandle open_shared_library(const char* path) noexcept {
  return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
void close_shared_library(LibHandle handle) noexcept {
  if (handle != nullptr) dlclose(handle);
}
void* lookup_symbol(LibHandle handle, const char* name) noexcept { return dlsym(handle, name); }
#endif

template <class FnPtr>
FnPtr resolve_fn(LibHandle handle, const std::string& symbol) noexcept {
  void* ptr = lookup_symbol(handle, symbol.c_str());
  // POSIX dlsym returns void*; round-tripping through uintptr_t avoids -Wpedantic.
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  return reinterpret_cast<FnPtr>(addr);  // NOLINT(performance-no-int-to-ptr)
}

struct BoundLibrary {
  LibHandle main_handle = nullptr;
  LibHandle ecp_handle = nullptr;
  phx_libcint_symbol_table table{};
  std::string label;

  ~BoundLibrary() {
    if (ecp_handle != nullptr) {
      close_shared_library(ecp_handle);
      ecp_handle = nullptr;
    }
    if (main_handle != nullptr) {
      close_shared_library(main_handle);
      main_handle = nullptr;
    }
  }
};

struct BackendState {
  std::mutex mutex;
  std::shared_ptr<const BoundLibrary> active;
};

BackendState& backend_state() {
  static BackendState instance;
  return instance;
}

std::shared_ptr<const BoundLibrary> snapshot_library() {
  BackendState& state = backend_state();
  const std::lock_guard lock(state.mutex);
  return state.active;
}

LibHandle open_pyscf_cgto(const std::string& libcint_path) {
  const auto dir = std::filesystem::path(libcint_path).parent_path();
  if (dir.empty()) return nullptr;
#if defined(_WIN32)
  constexpr std::array<const char*, 2> kCandidates = {"libcgto.dll", "cgto.dll"};
#elif defined(__APPLE__)
  constexpr std::array<const char*, 4> kCandidates = {"libcgto.dylib", "libcgto.so", "cgto.dylib",
                                                       "cgto.so"};
#else
  constexpr std::array<const char*, 2> kCandidates = {"libcgto.so", "cgto.so"};
#endif
  const auto open_in = [&](const std::filesystem::path& directory) {
    for (const char* name : kCandidates) {
      const auto candidate = (directory / name).string();
      if (LibHandle handle = open_shared_library(candidate.c_str()); handle != nullptr) {
        return handle;
      }
    }
    return LibHandle{};
  };
  if (LibHandle handle = open_in(dir); handle != nullptr) return handle;
  const auto deps = dir.parent_path();
  if ((dir.filename() == "lib" || dir.filename() == "lib64") && deps.filename() == "deps") {
    // PySCF wheels install libcint in lib/deps/lib and libcgto in lib.
    return open_in(deps.parent_path());
  }
  return nullptr;
}

int32_t load_bound_library(const std::string& target,
                           std::shared_ptr<const BoundLibrary>& out_lib) {
  auto lib = std::make_shared<BoundLibrary>();
  lib->main_handle = open_shared_library(target.c_str());
  if (lib->main_handle == nullptr) {
    return PHX_LIBCINT_LOAD_FAILURE;
  }
  phx_libcint_symbol_table& tbl = lib->table;
  tbl.gto_norm = resolve_fn<phx_cint_gto_norm_fn>(lib->main_handle, "CINTgto_norm");
  for (int32_t i = 0; i < PHX_LIBCINT_1E_COUNT; ++i) {
    tbl.int1e_sph[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kInt1eNames[i]) + "_sph");
    tbl.int1e_cart[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kInt1eNames[i]) + "_cart");
  }
  for (int32_t i = 0; i < PHX_LIBCINT_2E_COUNT; ++i) {
    tbl.int2e_sph[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kInt2eNames[i]) + "_sph");
    tbl.int2e_cart[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kInt2eNames[i]) + "_cart");
  }
  for (int32_t i = 0; i < PHX_LIBCINT_DF_COUNT; ++i) {
    tbl.df_sph[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kDfNames[i]) + "_sph");
    tbl.df_cart[i] =
        resolve_fn<phx_cint_kernel_fn>(lib->main_handle, std::string(kDfNames[i]) + "_cart");
  }
  tbl.int2e_opt_init = resolve_fn<phx_cint_opt_init_fn>(lib->main_handle, "int2e_optimizer");
  tbl.int3c2e_opt_init = resolve_fn<phx_cint_opt_init_fn>(lib->main_handle, "int3c2e_optimizer");
  tbl.int2c2e_opt_init = resolve_fn<phx_cint_opt_init_fn>(lib->main_handle, "int2c2e_optimizer");
  tbl.opt_del = resolve_fn<phx_cint_opt_del_fn>(lib->main_handle, "CINTdel_optimizer");

  if (tbl.int1e_sph[PHX_LIBCINT_1E_OVLP] == nullptr ||
      tbl.int1e_cart[PHX_LIBCINT_1E_OVLP] == nullptr ||
      tbl.int2e_sph[PHX_LIBCINT_2E_ERI] == nullptr ||
      tbl.int2e_cart[PHX_LIBCINT_2E_ERI] == nullptr) {
    return PHX_LIBCINT_SYMBOL_MISSING;
  }

  // PySCF ships ECPscalar_* kernels in a sibling libcgto shared library rather
  // than libcint itself. Bind the separately distributed ECP symbols if present.
  bool missing_ecp = false;
  for (int32_t i = PHX_LIBCINT_1E_ECP_SCALAR; i < PHX_LIBCINT_1E_COUNT; ++i) {
    if (tbl.int1e_sph[i] == nullptr || tbl.int1e_cart[i] == nullptr) {
      missing_ecp = true;
      break;
    }
  }
  if (missing_ecp) {
    LibHandle cgto = open_pyscf_cgto(target);
    if (cgto != nullptr) {
      bool resolved_any = false;
      for (int32_t i = PHX_LIBCINT_1E_ECP_SCALAR; i < PHX_LIBCINT_1E_COUNT; ++i) {
        if (tbl.int1e_sph[i] == nullptr) {
          tbl.int1e_sph[i] =
              resolve_fn<phx_cint_kernel_fn>(cgto, std::string(kInt1eNames[i]) + "_sph");
          resolved_any = resolved_any || (tbl.int1e_sph[i] != nullptr);
        }
        if (tbl.int1e_cart[i] == nullptr) {
          tbl.int1e_cart[i] =
              resolve_fn<phx_cint_kernel_fn>(cgto, std::string(kInt1eNames[i]) + "_cart");
          resolved_any = resolved_any || (tbl.int1e_cart[i] != nullptr);
        }
      }
      if (resolved_any) {
        lib->ecp_handle = cgto;
      } else {
        close_shared_library(cgto);
      }
    }
  }

  lib->label = target;
  out_lib = std::move(lib);
  return PHX_LIBCINT_OK;
}

void ensure_default_bound() {
#if defined(PHX_LIBCINT_DEFAULT_LIB_PATH)
  if (PHX_LIBCINT_DEFAULT_LIB_PATH[0] != '\0') {
    BackendState& state = backend_state();
    {
      const std::lock_guard lock(state.mutex);
      if (state.active != nullptr) return;
    }
    std::shared_ptr<const BoundLibrary> loaded;
    if (load_bound_library(PHX_LIBCINT_DEFAULT_LIB_PATH, loaded) == PHX_LIBCINT_OK) {
      const std::lock_guard lock(state.mutex);
      if (state.active == nullptr) {
        state.active = std::move(loaded);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Deterministic parallel worker execution
// ---------------------------------------------------------------------------

template <class Body>
void run_deterministic_workers(std::size_t total_tasks, int32_t num_threads, Body&& body) {
  if (total_tasks == 0) return;
  const std::size_t workers = std::min<std::size_t>(
      total_tasks, static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
  if (workers <= 1) {
    body(std::size_t{0}, std::size_t{0}, total_tasks);
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  std::vector<std::exception_ptr> errors(workers);
  const std::size_t base = total_tasks / workers;
  const std::size_t rem = total_tasks % workers;
  auto range_for = [base, rem](std::size_t w) -> std::pair<std::size_t, std::size_t> {
    const std::size_t begin = w * base + std::min(w, rem);
    const std::size_t count = base + (w < rem ? 1 : 0);
    return {begin, begin + count};
  };
  for (std::size_t w = 1; w < workers; ++w) {
    const auto [begin, end] = range_for(w);
    threads.emplace_back([&, w, begin, end]() noexcept {
      try {
        body(w, begin, end);
      } catch (...) {
        errors[w] = std::current_exception();
      }
    });
  }
  {
    const auto [begin, end] = range_for(0);
    try {
      body(std::size_t{0}, begin, end);
    } catch (...) {
      errors[0] = std::current_exception();
    }
  }
  for (std::thread& t : threads) {
    if (t.joinable()) t.join();
  }
  for (const std::exception_ptr& err : errors) {
    if (err) std::rethrow_exception(err);
  }
}

template <class Body>
void run_deterministic_strided_workers(std::size_t total_tasks, int32_t num_threads, Body&& body) {
  if (total_tasks == 0) return;
  const std::size_t workers = std::min<std::size_t>(
      total_tasks, static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
  if (workers <= 1) {
    body(std::size_t{0}, std::size_t{1});
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(workers - 1);
  std::vector<std::exception_ptr> errors(workers);
  for (std::size_t w = 1; w < workers; ++w) {
    threads.emplace_back([&, w, workers]() noexcept {
      try {
        body(w, workers);
      } catch (...) {
        errors[w] = std::current_exception();
      }
    });
  }
  try {
    body(std::size_t{0}, workers);
  } catch (...) {
    errors[0] = std::current_exception();
  }
  for (std::thread& t : threads) {
    if (t.joinable()) t.join();
  }
  for (const std::exception_ptr& err : errors) {
    if (err) std::rethrow_exception(err);
  }
}

// ---------------------------------------------------------------------------
// Shell layout validation & AO offset computation
// ---------------------------------------------------------------------------

struct ShellLayout {
  std::vector<int32_t> ao_offsets;
  std::vector<int32_t> ao_dims;
  std::vector<int32_t> shell_atoms;
  int32_t nao = 0;
  int32_t max_dim = 0;
};

int32_t shell_component_count(int32_t ang, int32_t is_sph) noexcept {
  if (ang < 0 || ang > 16) return -1;
  if (is_sph != 0) {
    return 2 * ang + 1;
  }
  return (ang + 1) * (ang + 2) / 2;
}

int32_t validate_atm_bas_env(const int32_t* atm, int32_t natm, const int32_t* bas,
                             int32_t nbas_total, int32_t nbas_ao, const double* env,
                             int64_t env_size, int32_t is_sph, bool allow_ecp_tail,
                             ShellLayout& layout, std::vector<int>& atm_copy,
                             std::vector<int>& bas_copy, std::vector<double>& env_copy) {
  if (is_sph != 0 && is_sph != 1) return PHX_LIBCINT_INVALID_ARGUMENT;
  if (natm <= 0 || nbas_ao <= 0 || nbas_total < nbas_ao || env_size < PHX_LIBCINT_PTR_ENV_START) {
    return PHX_LIBCINT_INVALID_ARGUMENT;
  }
  if (!allow_ecp_tail && nbas_total != nbas_ao) {
    return PHX_LIBCINT_INVALID_ARGUMENT;
  }
  if (atm == nullptr || bas == nullptr || env == nullptr) {
    return PHX_LIBCINT_INVALID_ARGUMENT;
  }
  if (!all_finite(env, env_size)) {
    return PHX_LIBCINT_NONFINITE_INPUT;
  }

  auto parse_env_int = [](double val, int64_t& out) noexcept -> bool {
    if (!std::isfinite(val)) return false;
    const double trunc_val = std::trunc(val);
    if (val != trunc_val) return false;
    if (trunc_val < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        trunc_val > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    out = static_cast<int64_t>(trunc_val);
    return true;
  };

  if (allow_ecp_tail) {
    int64_t ecp_offset = 0;
    int64_t necpbas = 0;
    int64_t rinv_atom = 0;
    if (!parse_env_int(env[PHX_LIBCINT_AS_ECPBAS_OFFSET], ecp_offset) ||
        !parse_env_int(env[PHX_LIBCINT_AS_NECPBAS], necpbas) ||
        !parse_env_int(env[PHX_LIBCINT_AS_RINV_ORIG_ATOM], rinv_atom)) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
    if (ecp_offset < static_cast<int64_t>(nbas_ao) || necpbas < 0 ||
        ecp_offset + necpbas > static_cast<int64_t>(nbas_total)) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
    if (rinv_atom < 0 || rinv_atom >= static_cast<int64_t>(natm)) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
  }

  for (int32_t a = 0; a < natm; ++a) {
    const int32_t ptr_coord = atm[a * PHX_LIBCINT_ATM_SLOTS + PHX_LIBCINT_PTR_COORD];
    if (ptr_coord < 0 || static_cast<int64_t>(ptr_coord) + 3 > env_size) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
    const int32_t nuc_mod = atm[a * PHX_LIBCINT_ATM_SLOTS + PHX_LIBCINT_NUC_MOD_OF];
    if (nuc_mod == 2) {
      const int32_t ptr_zeta = atm[a * PHX_LIBCINT_ATM_SLOTS + PHX_LIBCINT_PTR_ZETA];
      if (ptr_zeta < 0 || static_cast<int64_t>(ptr_zeta) + 1 > env_size || env[ptr_zeta] < 0.0) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
    } else if (nuc_mod == 3) {
      const int32_t ptr_fc = atm[a * PHX_LIBCINT_ATM_SLOTS + PHX_LIBCINT_PTR_FRAC_CHARGE];
      if (ptr_fc < 0 || static_cast<int64_t>(ptr_fc) + 1 > env_size) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
    }
  }

  layout.ao_offsets.resize(static_cast<std::size_t>(nbas_ao));
  layout.ao_dims.resize(static_cast<std::size_t>(nbas_ao));
  layout.shell_atoms.resize(static_cast<std::size_t>(nbas_ao));
  int64_t total_ao = 0;
  int32_t max_dim = 0;

  for (int32_t s = 0; s < nbas_total; ++s) {
    const int32_t* row = bas + static_cast<std::size_t>(s) * PHX_LIBCINT_BAS_SLOTS;
    const int32_t atom = row[PHX_LIBCINT_ATOM_OF];
    const int32_t ang = row[PHX_LIBCINT_ANG_OF];
    const int32_t nprim = row[PHX_LIBCINT_NPRIM_OF];
    const int32_t nctr_or_r = row[PHX_LIBCINT_NCTR_OF];
    const int32_t ptr_exp = row[PHX_LIBCINT_PTR_EXP];
    const int32_t ptr_coeff = row[PHX_LIBCINT_PTR_COEFF];
    if (atom < 0 || atom >= natm || nprim <= 0) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
    if (ptr_exp < 0 || static_cast<int64_t>(ptr_exp) + nprim > env_size) {
      return PHX_LIBCINT_INVALID_INPUT;
    }
    if (s < nbas_ao) {
      if (ang < 0 || ang > 16 || nctr_or_r <= 0) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
      int64_t coeff_span = 0;
      if (!checked_mul_i64(nprim, nctr_or_r, coeff_span) || ptr_coeff < 0 ||
          static_cast<int64_t>(ptr_coeff) + coeff_span > env_size) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
      const int32_t comp = shell_component_count(ang, is_sph);
      if (comp <= 0) return PHX_LIBCINT_INVALID_INPUT;
      int64_t dim64 = 0;
      if (!checked_mul_i64(comp, nctr_or_r, dim64) || dim64 > std::numeric_limits<int32_t>::max()) {
        return PHX_LIBCINT_INDEX_RANGE_ERROR;
      }
      if (total_ao > std::numeric_limits<int32_t>::max() - dim64) {
        return PHX_LIBCINT_INDEX_RANGE_ERROR;
      }
      layout.ao_offsets[static_cast<std::size_t>(s)] = static_cast<int32_t>(total_ao);
      layout.ao_dims[static_cast<std::size_t>(s)] = static_cast<int32_t>(dim64);
      layout.shell_atoms[static_cast<std::size_t>(s)] = atom;
      total_ao += dim64;
      max_dim = std::max(max_dim, static_cast<int32_t>(dim64));
    } else {
      // ECP shell row: ANG_OF >= -1, RADI_POWER >= 0, coeff span == nprim.
      if (ang < -1 || ang > 16 || nctr_or_r < 0) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
      if (ptr_coeff < 0 || static_cast<int64_t>(ptr_coeff) + nprim > env_size) {
        return PHX_LIBCINT_INVALID_INPUT;
      }
    }
  }
  layout.nao = static_cast<int32_t>(total_ao);
  layout.max_dim = max_dim;

  atm_copy.resize(static_cast<std::size_t>(natm) * PHX_LIBCINT_ATM_SLOTS);
  for (std::size_t i = 0; i < atm_copy.size(); ++i)
    atm_copy[i] = static_cast<int>(atm[i]);
  bas_copy.resize(static_cast<std::size_t>(nbas_total) * PHX_LIBCINT_BAS_SLOTS);
  for (std::size_t i = 0; i < bas_copy.size(); ++i)
    bas_copy[i] = static_cast<int>(bas[i]);
  env_copy.assign(env, env + env_size);
  return PHX_LIBCINT_OK;
}

inline double* ensure_cache_for_shells(phx_cint_kernel_fn fn, int* shls, int* atm, int natm,
                                       int* bas, int nbas, double* env, void* opt,
                                       std::vector<double>& cache) {
  const int needed = fn(nullptr, nullptr, shls, atm, natm, bas, nbas, env, opt, nullptr);
  if (needed > 0 && static_cast<std::size_t>(needed) > cache.size()) {
    cache.resize(static_cast<std::size_t>(needed), 0.0);
  }
  return cache.empty() ? nullptr : cache.data();
}

std::size_t query_cache_size_1e(phx_cint_kernel_fn fn, int* atm, int natm, int* bas, int nbas,
                                double* env, void* opt, int32_t nbas_shells) {
  std::size_t max_cache = 0;
  for (int32_t i = 0; i < nbas_shells; ++i) {
    int shls[2] = {static_cast<int>(i), static_cast<int>(i)};
    const int needed = fn(nullptr, nullptr, shls, atm, natm, bas, nbas, env, opt, nullptr);
    if (needed > 0) max_cache = std::max(max_cache, static_cast<std::size_t>(needed));
  }
  return max_cache;
}

std::size_t query_cache_size_2e(phx_cint_kernel_fn fn, int* atm, int natm, int* bas, int nbas,
                                double* env, void* opt, int32_t nbas_shells) {
  std::size_t max_cache = 0;
  for (int32_t i = 0; i < nbas_shells; ++i) {
    int shls[4] = {static_cast<int>(i), static_cast<int>(i), static_cast<int>(i),
                   static_cast<int>(i)};
    const int needed = fn(nullptr, nullptr, shls, atm, natm, bas, nbas, env, opt, nullptr);
    if (needed > 0) max_cache = std::max(max_cache, static_cast<std::size_t>(needed));
  }
  return max_cache;
}

std::size_t query_cache_size_3c2e(phx_cint_kernel_fn fn, int* atm, int natm, int* bas,
                                  int nbas_total, double* env, void* opt, int32_t nbas_orb,
                                  int32_t nbas_aux) {
  std::size_t max_cache = 0;
  for (int32_t i = 0; i < nbas_orb; ++i) {
    for (int32_t k = 0; k < nbas_aux; ++k) {
      int shls[3] = {static_cast<int>(i), static_cast<int>(i), static_cast<int>(nbas_orb + k)};
      const int needed = fn(nullptr, nullptr, shls, atm, natm, bas, nbas_total, env, opt, nullptr);
      if (needed > 0) max_cache = std::max(max_cache, static_cast<std::size_t>(needed));
    }
  }
  return max_cache;
}

class ScopedCintOpt final {
 public:
  ScopedCintOpt(phx_cint_opt_init_fn init, phx_cint_opt_del_fn del, int* atm, int natm, int* bas,
                int nbas, double* env)
      : del_(del) {
    if (init != nullptr && del != nullptr) {
      init(&opt_, atm, natm, bas, nbas, env);
    }
  }
  ~ScopedCintOpt() {
    if (opt_ != nullptr && del_ != nullptr) {
      del_(&opt_);
    }
  }
  ScopedCintOpt(const ScopedCintOpt&) = delete;
  ScopedCintOpt& operator=(const ScopedCintOpt&) = delete;
  void* get() const noexcept { return opt_; }

 private:
  void* opt_ = nullptr;
  phx_cint_opt_del_fn del_ = nullptr;
};

// ---------------------------------------------------------------------------
// Schwarz screening helper
// ---------------------------------------------------------------------------

int32_t compute_schwarz_internal(phx_cint_kernel_fn eri_fn, void* opt, int* atm, int natm, int* bas,
                                 int nbas, double* env, const ShellLayout& layout,
                                 int32_t num_threads, std::vector<double>& bounds) {
  const std::size_t n = static_cast<std::size_t>(nbas);
  std::size_t total_entries = 0;
  if (!checked_mul_size(n, n, total_entries)) return PHX_LIBCINT_INDEX_RANGE_ERROR;
  bounds.assign(total_entries, 0.0);

  struct Pair {
    int32_t i;
    int32_t j;
  };
  std::vector<Pair> pairs;
  pairs.reserve(n * (n + 1) / 2);
  for (int32_t i = 0; i < nbas; ++i) {
    for (int32_t j = i; j < nbas; ++j) {
      pairs.push_back(Pair{i, j});
    }
  }
  const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
  std::size_t d2 = 0, d4 = 0;
  if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4)) {
    return PHX_LIBCINT_INDEX_RANGE_ERROR;
  }
  const std::size_t cache_size = query_cache_size_2e(eri_fn, atm, natm, bas, nbas, env, opt, nbas);

  run_deterministic_workers(
      pairs.size(), num_threads, [&](std::size_t, std::size_t begin, std::size_t end) {
        std::vector<double> buf(d4, 0.0);
        std::vector<double> cache(cache_size, 0.0);
        for (std::size_t idx = begin; idx < end; ++idx) {
          const int32_t i = pairs[idx].i;
          const int32_t j = pairs[idx].j;
          const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
          const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
          int shls[4] = {i, j, i, j};
          int dims[4] = {di, dj, di, dj};
          double* cache_ptr =
              ensure_cache_for_shells(eri_fn, shls, atm, natm, bas, nbas, env, opt, cache);
          const int nz = eri_fn(buf.data(), dims, shls, atm, natm, bas, nbas, env, opt, cache_ptr);
          double max_diag = 0.0;
          if (nz != 0) {
            const std::size_t stride_j = static_cast<std::size_t>(di);
            const std::size_t stride_k = stride_j * static_cast<std::size_t>(dj);
            const std::size_t stride_l = stride_k * static_cast<std::size_t>(di);
            for (int32_t q = 0; q < dj; ++q) {
              for (int32_t p = 0; p < di; ++p) {
                const std::size_t off = static_cast<std::size_t>(q) * stride_l +
                                        static_cast<std::size_t>(p) * stride_k +
                                        static_cast<std::size_t>(q) * stride_j +
                                        static_cast<std::size_t>(p);
                const double val = std::abs(buf[off]);
                if (val > max_diag) max_diag = val;
              }
            }
          }
          const double qij = std::sqrt(max_diag);
          bounds[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)] = qij;
          bounds[static_cast<std::size_t>(j) * n + static_cast<std::size_t>(i)] = qij;
        }
      });
  return PHX_LIBCINT_OK;
}

// ---------------------------------------------------------------------------
// Direct J/K accumulation helper (supports arbitrary non-symmetric density D)
// ---------------------------------------------------------------------------

inline void accumulate_ordered_jk(int32_t a, int32_t b, int32_t c, int32_t d, double val,
                                  const double* density, std::size_t nao, double* local_j,
                                  double* local_k) noexcept {
  const std::size_t sa = static_cast<std::size_t>(a);
  const std::size_t sb = static_cast<std::size_t>(b);
  const std::size_t sc = static_cast<std::size_t>(c);
  const std::size_t sd = static_cast<std::size_t>(d);
  local_j[sa * nao + sb] += val * density[sc * nao + sd];
  local_k[sa * nao + sc] += val * density[sb * nao + sd];
}

// Canonical 8-fold shell quartet orbit helper for primal ERI (i<=j, k<=l, ij<=kl).
inline void accumulate_quartet_8fold_jk(int32_t i, int32_t j, int32_t k, int32_t l, int32_t oi,
                                        int32_t oj, int32_t ok, int32_t ol, int32_t di, int32_t dj,
                                        int32_t dk, int32_t dl, const double* buf,
                                        const double* density, std::size_t nao, double* local_j,
                                        double* local_k) noexcept {
  const bool swap_ij = (i != j);
  const bool swap_kl = (k != l);
  const bool swap_braket = !(i == k && j == l);
  std::size_t idx = 0;
  for (int32_t ll = 0; ll < dl; ++ll) {
    const int32_t d = ol + ll;
    for (int32_t kk = 0; kk < dk; ++kk) {
      const int32_t c = ok + kk;
      for (int32_t jj = 0; jj < dj; ++jj) {
        const int32_t b = oj + jj;
        for (int32_t ii = 0; ii < di; ++ii) {
          const double val = buf[idx++];
          if (val == 0.0) continue;
          const int32_t a = oi + ii;
          // 1. (a, b | c, d)
          accumulate_ordered_jk(a, b, c, d, val, density, nao, local_j, local_k);
          if (swap_ij) {
            accumulate_ordered_jk(b, a, c, d, val, density, nao, local_j, local_k);
          }
          if (swap_kl) {
            accumulate_ordered_jk(a, b, d, c, val, density, nao, local_j, local_k);
            if (swap_ij) {
              accumulate_ordered_jk(b, a, d, c, val, density, nao, local_j, local_k);
            }
          }
          if (swap_braket) {
            accumulate_ordered_jk(c, d, a, b, val, density, nao, local_j, local_k);
            if (swap_ij) {
              accumulate_ordered_jk(c, d, b, a, val, density, nao, local_j, local_k);
            }
            if (swap_kl) {
              accumulate_ordered_jk(d, c, a, b, val, density, nao, local_j, local_k);
              if (swap_ij) {
                accumulate_ordered_jk(d, c, b, a, val, density, nao, local_j, local_k);
              }
            }
          }
        }
      }
    }
  }
}

inline void scatter_quartet_8fold_eri(int32_t i, int32_t j, int32_t k, int32_t l, int32_t oi,
                                      int32_t oj, int32_t ok, int32_t ol, int32_t di, int32_t dj,
                                      int32_t dk, int32_t dl, const double* buf, std::size_t nao,
                                      double* out) noexcept {
  const bool swap_ij = (i != j);
  const bool swap_kl = (k != l);
  const bool swap_braket = !(i == k && j == l);
  const std::size_t n2 = nao * nao;
  const std::size_t n3 = n2 * nao;
  auto put = [out, nao, n2, n3](int32_t a, int32_t b, int32_t c, int32_t d, double val) noexcept {
    out[static_cast<std::size_t>(a) * n3 + static_cast<std::size_t>(b) * n2 +
        static_cast<std::size_t>(c) * nao + static_cast<std::size_t>(d)] = val;
  };
  std::size_t idx = 0;
  for (int32_t ll = 0; ll < dl; ++ll) {
    const int32_t d = ol + ll;
    for (int32_t kk = 0; kk < dk; ++kk) {
      const int32_t c = ok + kk;
      for (int32_t jj = 0; jj < dj; ++jj) {
        const int32_t b = oj + jj;
        for (int32_t ii = 0; ii < di; ++ii) {
          const double val = buf[idx++];
          const int32_t a = oi + ii;
          put(a, b, c, d, val);
          if (swap_ij) put(b, a, c, d, val);
          if (swap_kl) {
            put(a, b, d, c, val);
            if (swap_ij) put(b, a, d, c, val);
          }
          if (swap_braket) {
            put(c, d, a, b, val);
            if (swap_ij) put(c, d, b, a, val);
            if (swap_kl) {
              put(d, c, a, b, val);
              if (swap_ij) put(d, c, b, a, val);
            }
          }
        }
      }
    }
  }
}

inline bool atom_tangent_nonzero(const double* d_pos, int32_t atom) noexcept {
  const double* v = d_pos + static_cast<std::size_t>(atom) * 3;
  return v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0;
}

// ---------------------------------------------------------------------------
// Optional CPU XLA FFI handlers
// ---------------------------------------------------------------------------

struct FfiHandlerEntry {
  const char* name;
  void* ptr;
};

#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI

xla::ffi::Error status_to_ffi_error(int32_t status, const char* op) {
  if (status == PHX_LIBCINT_OK) return xla::ffi::Error::Success();
  return xla::ffi::Error::Internal(std::string(op) + " failed with phx_libcint status " +
                                   std::to_string(status));
}

xla::ffi::Error ffi_int1e_impl(xla::ffi::BufferR2<xla::ffi::S32> atm,
                               xla::ffi::BufferR2<xla::ffi::S32> bas,
                               xla::ffi::BufferR1<xla::ffi::F64> env,
                               xla::ffi::ResultBufferR3<xla::ffi::F64> out, int32_t op_code,
                               int32_t is_sph, int32_t nbas_ao, int32_t num_threads) {
  const auto atm_dims = atm.dimensions();
  const auto bas_dims = bas.dimensions();
  if (atm_dims[1] != PHX_LIBCINT_ATM_SLOTS || bas_dims[1] != PHX_LIBCINT_BAS_SLOTS) {
    return xla::ffi::Error::InvalidArgument("phydrax_cpu_libcint_int1e: invalid atm/bas width.");
  }
  const int32_t status =
      phx_libcint_int1e(op_code, is_sph, atm.typed_data(), static_cast<int32_t>(atm_dims[0]),
                        bas.typed_data(), static_cast<int32_t>(bas_dims[0]), nbas_ao,
                        env.typed_data(), static_cast<int64_t>(env.element_count()), num_threads,
                        out->typed_data(), static_cast<int64_t>(out->element_count()));
  return status_to_ffi_error(status, "phydrax_cpu_libcint_int1e");
}

xla::ffi::Error ffi_int2e_impl(xla::ffi::BufferR2<xla::ffi::S32> atm,
                               xla::ffi::BufferR2<xla::ffi::S32> bas,
                               xla::ffi::BufferR1<xla::ffi::F64> env,
                               xla::ffi::Result<xla::ffi::Buffer<xla::ffi::F64>> out,
                               int32_t op_code, int32_t is_sph, double screening,
                               int32_t num_threads) {
  const auto atm_dims = atm.dimensions();
  const auto bas_dims = bas.dimensions();
  if (atm_dims[1] != PHX_LIBCINT_ATM_SLOTS || bas_dims[1] != PHX_LIBCINT_BAS_SLOTS) {
    return xla::ffi::Error::InvalidArgument("phydrax_cpu_libcint_int2e: invalid atm/bas width.");
  }
  const int32_t status =
      phx_libcint_int2e(op_code, is_sph, atm.typed_data(), static_cast<int32_t>(atm_dims[0]),
                        bas.typed_data(), static_cast<int32_t>(bas_dims[0]), env.typed_data(),
                        static_cast<int64_t>(env.element_count()), screening, num_threads,
                        out->typed_data(), static_cast<int64_t>(out->element_count()));
  return status_to_ffi_error(status, "phydrax_cpu_libcint_int2e");
}

xla::ffi::Error ffi_direct_jk_impl(xla::ffi::BufferR2<xla::ffi::S32> atm,
                                   xla::ffi::BufferR2<xla::ffi::S32> bas,
                                   xla::ffi::BufferR1<xla::ffi::F64> env,
                                   xla::ffi::BufferR2<xla::ffi::F64> density,
                                   xla::ffi::ResultBufferR2<xla::ffi::F64> out_j,
                                   xla::ffi::ResultBufferR2<xla::ffi::F64> out_k, int32_t is_sph,
                                   double screening, int32_t num_threads) {
  const auto atm_dims = atm.dimensions();
  const auto bas_dims = bas.dimensions();
  const auto d_dims = density.dimensions();
  if (atm_dims[1] != PHX_LIBCINT_ATM_SLOTS || bas_dims[1] != PHX_LIBCINT_BAS_SLOTS ||
      d_dims[0] != d_dims[1]) {
    return xla::ffi::Error::InvalidArgument(
        "phydrax_cpu_libcint_direct_jk: invalid atm/bas/density shapes.");
  }
  const auto j_dims = out_j->dimensions();
  const auto k_dims = out_k->dimensions();
  if (j_dims[0] != d_dims[0] || j_dims[1] != d_dims[1] || k_dims[0] != d_dims[0] ||
      k_dims[1] != d_dims[1]) {
    return xla::ffi::Error::InvalidArgument(
        "phydrax_cpu_libcint_direct_jk: output J/K shapes must match density shape.");
  }
  int64_t retained = 0;
  int64_t screened = 0;
  const int32_t status =
      phx_libcint_direct_jk(is_sph, atm.typed_data(), static_cast<int32_t>(atm_dims[0]),
                            bas.typed_data(), static_cast<int32_t>(bas_dims[0]), env.typed_data(),
                            static_cast<int64_t>(env.element_count()), density.typed_data(),
                            static_cast<int32_t>(d_dims[0]), screening, num_threads,
                            out_j->typed_data(), out_k->typed_data(), &retained, &screened);
  return status_to_ffi_error(status, "phydrax_cpu_libcint_direct_jk");
}

xla::ffi::Error ffi_int3c2e_impl(xla::ffi::BufferR2<xla::ffi::S32> atm,
                                 xla::ffi::BufferR2<xla::ffi::S32> bas,
                                 xla::ffi::BufferR1<xla::ffi::F64> env,
                                 xla::ffi::Result<xla::ffi::Buffer<xla::ffi::F64>> out,
                                 int32_t op_code, int32_t is_sph, int32_t nbas_orb,
                                 int32_t nbas_aux, int32_t num_threads) {
  const auto atm_dims = atm.dimensions();
  const auto bas_dims = bas.dimensions();
  if (atm_dims[1] != PHX_LIBCINT_ATM_SLOTS || bas_dims[1] != PHX_LIBCINT_BAS_SLOTS) {
    return xla::ffi::Error::InvalidArgument("phydrax_cpu_libcint_int3c2e: invalid atm/bas width.");
  }
  const int32_t status = phx_libcint_int3c2e(
      op_code, is_sph, atm.typed_data(), static_cast<int32_t>(atm_dims[0]), bas.typed_data(),
      nbas_orb, nbas_aux, env.typed_data(), static_cast<int64_t>(env.element_count()), num_threads,
      out->typed_data(), static_cast<int64_t>(out->element_count()));
  return status_to_ffi_error(status, "phydrax_cpu_libcint_int3c2e");
}

xla::ffi::Error ffi_int2c2e_impl(xla::ffi::BufferR2<xla::ffi::S32> atm,
                                 xla::ffi::BufferR2<xla::ffi::S32> bas,
                                 xla::ffi::BufferR1<xla::ffi::F64> env,
                                 xla::ffi::ResultBufferR3<xla::ffi::F64> out, int32_t op_code,
                                 int32_t is_sph, int32_t num_threads) {
  const auto atm_dims = atm.dimensions();
  const auto bas_dims = bas.dimensions();
  if (atm_dims[1] != PHX_LIBCINT_ATM_SLOTS || bas_dims[1] != PHX_LIBCINT_BAS_SLOTS) {
    return xla::ffi::Error::InvalidArgument("phydrax_cpu_libcint_int2c2e: invalid atm/bas width.");
  }
  const int32_t status =
      phx_libcint_int2c2e(op_code, is_sph, atm.typed_data(), static_cast<int32_t>(atm_dims[0]),
                          bas.typed_data(), static_cast<int32_t>(bas_dims[0]), env.typed_data(),
                          static_cast<int64_t>(env.element_count()), num_threads, out->typed_data(),
                          static_cast<int64_t>(out->element_count()));
  return status_to_ffi_error(status, "phydrax_cpu_libcint_int2c2e");
}

extern "C" {
PHX_LIBCINT_API XLA_FFI_Error* phydrax_cpu_libcint_direct_jk(XLA_FFI_CallFrame* call_frame);
PHX_LIBCINT_API XLA_FFI_Error* phydrax_cpu_libcint_int1e(XLA_FFI_CallFrame* call_frame);
PHX_LIBCINT_API XLA_FFI_Error* phydrax_cpu_libcint_int2c2e(XLA_FFI_CallFrame* call_frame);
PHX_LIBCINT_API XLA_FFI_Error* phydrax_cpu_libcint_int2e(XLA_FFI_CallFrame* call_frame);
PHX_LIBCINT_API XLA_FFI_Error* phydrax_cpu_libcint_int3c2e(XLA_FFI_CallFrame* call_frame);

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_libcint_direct_jk, ffi_direct_jk_impl,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR2<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR2<xla::ffi::F64>>()
                                  .Attr<int32_t>("is_sph")
                                  .Attr<double>("screening")
                                  .Attr<int32_t>("num_threads"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_libcint_int1e, ffi_int1e_impl,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR3<xla::ffi::F64>>()
                                  .Attr<int32_t>("op_code")
                                  .Attr<int32_t>("is_sph")
                                  .Attr<int32_t>("nbas_ao")
                                  .Attr<int32_t>("num_threads"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_libcint_int2c2e, ffi_int2c2e_impl,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::BufferR3<xla::ffi::F64>>()
                                  .Attr<int32_t>("op_code")
                                  .Attr<int32_t>("is_sph")
                                  .Attr<int32_t>("num_threads"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_libcint_int2e, ffi_int2e_impl,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::Buffer<xla::ffi::F64>>()
                                  .Attr<int32_t>("op_code")
                                  .Attr<int32_t>("is_sph")
                                  .Attr<double>("screening")
                                  .Attr<int32_t>("num_threads"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(phydrax_cpu_libcint_int3c2e, ffi_int3c2e_impl,
                              xla::ffi::Ffi::Bind()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR2<xla::ffi::S32>>()
                                  .Arg<xla::ffi::BufferR1<xla::ffi::F64>>()
                                  .Ret<xla::ffi::Buffer<xla::ffi::F64>>()
                                  .Attr<int32_t>("op_code")
                                  .Attr<int32_t>("is_sph")
                                  .Attr<int32_t>("nbas_orb")
                                  .Attr<int32_t>("nbas_aux")
                                  .Attr<int32_t>("num_threads"));
}  // extern "C"

const std::array<FfiHandlerEntry, 5>& ffi_handlers() noexcept {
  static const std::array<FfiHandlerEntry, 5> kHandlers = {{
      {"phydrax_cpu_libcint_direct_jk", reinterpret_cast<void*>(&phydrax_cpu_libcint_direct_jk)},
      {"phydrax_cpu_libcint_int1e", reinterpret_cast<void*>(&phydrax_cpu_libcint_int1e)},
      {"phydrax_cpu_libcint_int2c2e", reinterpret_cast<void*>(&phydrax_cpu_libcint_int2c2e)},
      {"phydrax_cpu_libcint_int2e", reinterpret_cast<void*>(&phydrax_cpu_libcint_int2e)},
      {"phydrax_cpu_libcint_int3c2e", reinterpret_cast<void*>(&phydrax_cpu_libcint_int3c2e)},
  }};
  return kHandlers;
}
#endif

}  // namespace

// ===========================================================================
// Public C ABI
// ===========================================================================

extern "C" {

const char* phx_libcint_version(void) { return PHX_LIBCINT_VERSION; }

const char* phx_libcint_build_hash(void) { return PHX_LIBCINT_BUILD_HASH; }

int32_t phx_libcint_self_test(int32_t* failed_check) {
  if (failed_check == nullptr) return PHX_LIBCINT_INVALID_ARGUMENT;
  *failed_check = 0;
  const GradualNearestScope mode;
  const int32_t failure = run_fp_self_test();
  *failed_check = failure;
  return failure == 0 ? PHX_LIBCINT_OK : PHX_LIBCINT_INTERNAL_ERROR;
}

int32_t phx_libcint_has_xla_ffi(void) {
#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
  return 1;
#else
  return 0;
#endif
}

int64_t phx_libcint_ffi_handler_count(void) {
#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
  return static_cast<int64_t>(ffi_handlers().size());
#else
  return 0;
#endif
}

const char* phx_libcint_ffi_handler_name(int64_t index) {
#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
  if (index < 0 || static_cast<std::size_t>(index) >= ffi_handlers().size()) return nullptr;
  return ffi_handlers()[static_cast<std::size_t>(index)].name;
#else
  (void)index;
  return nullptr;
#endif
}

void* phx_libcint_ffi_handler_ptr(int64_t index) {
#if defined(PHX_LIBCINT_HAS_XLA_FFI) && PHX_LIBCINT_HAS_XLA_FFI
  if (index < 0 || static_cast<std::size_t>(index) >= ffi_handlers().size()) return nullptr;
  return ffi_handlers()[static_cast<std::size_t>(index)].ptr;
#else
  (void)index;
  return nullptr;
#endif
}

int32_t phx_libcint_bind_library(const char* path) {
  return guarded([&]() -> int32_t {
    std::string target;
    if (path != nullptr && path[0] != '\0') {
      target = path;
    } else if (PHX_LIBCINT_DEFAULT_LIB_PATH[0] != '\0') {
      target = PHX_LIBCINT_DEFAULT_LIB_PATH;
    } else {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    std::shared_ptr<const BoundLibrary> loaded;
    const int32_t status = load_bound_library(target, loaded);
    if (status != PHX_LIBCINT_OK) return status;

    std::shared_ptr<const BoundLibrary> previous;
    {
      BackendState& state = backend_state();
      const std::lock_guard lock(state.mutex);
      previous = std::move(state.active);
      state.active = std::move(loaded);
    }
    return PHX_LIBCINT_OK;
  });
}

int32_t phx_libcint_bind_table(const phx_libcint_symbol_table* table, const char* label) {
  return guarded([&]() -> int32_t {
    if (table == nullptr) return PHX_LIBCINT_INVALID_ARGUMENT;
    bool has_any = table->gto_norm != nullptr;
    for (int32_t i = 0; !has_any && i < PHX_LIBCINT_1E_COUNT; ++i) {
      has_any = table->int1e_sph[i] != nullptr || table->int1e_cart[i] != nullptr;
    }
    for (int32_t i = 0; !has_any && i < PHX_LIBCINT_2E_COUNT; ++i) {
      has_any = table->int2e_sph[i] != nullptr || table->int2e_cart[i] != nullptr;
    }
    for (int32_t i = 0; !has_any && i < PHX_LIBCINT_DF_COUNT; ++i) {
      has_any = table->df_sph[i] != nullptr || table->df_cart[i] != nullptr;
    }
    if (!has_any) return PHX_LIBCINT_INVALID_ARGUMENT;

    auto bound = std::make_shared<BoundLibrary>();
    bound->table = *table;
    bound->label = (label != nullptr && label[0] != '\0') ? label : "custom-table";

    std::shared_ptr<const BoundLibrary> previous;
    {
      BackendState& state = backend_state();
      const std::lock_guard lock(state.mutex);
      previous = std::move(state.active);
      state.active = std::move(bound);
    }
    return PHX_LIBCINT_OK;
  });
}

int32_t phx_libcint_unbind_library(void) {
  return guarded([&]() -> int32_t {
    std::shared_ptr<const BoundLibrary> previous;
    {
      BackendState& state = backend_state();
      const std::lock_guard lock(state.mutex);
      previous = std::move(state.active);
    }
    return PHX_LIBCINT_OK;
  });
}

int32_t phx_libcint_is_bound(void) {
  ensure_default_bound();
  return snapshot_library() != nullptr ? 1 : 0;
}

const char* phx_libcint_bound_path(void) {
  ensure_default_bound();
  const auto lib = snapshot_library();
  thread_local std::string cached_path;
  if (lib != nullptr) {
    cached_path = lib->label;
  } else {
    cached_path.clear();
  }
  return cached_path.c_str();
}

int32_t phx_libcint_has_symbol(int32_t category, int32_t op_code, int32_t is_sph) {
  if (is_sph != 0 && is_sph != 1) return 0;
  ensure_default_bound();
  const auto lib = snapshot_library();
  if (lib == nullptr) return 0;
  const phx_libcint_symbol_table& tbl = lib->table;
  switch (category) {
    case PHX_LIBCINT_CAT_INT1E:
      if (op_code < 0 || op_code >= PHX_LIBCINT_1E_COUNT) return 0;
      return (is_sph ? tbl.int1e_sph[op_code] : tbl.int1e_cart[op_code]) != nullptr ? 1 : 0;
    case PHX_LIBCINT_CAT_INT2E:
      if (op_code < 0 || op_code >= PHX_LIBCINT_2E_COUNT) return 0;
      return (is_sph ? tbl.int2e_sph[op_code] : tbl.int2e_cart[op_code]) != nullptr ? 1 : 0;
    case PHX_LIBCINT_CAT_DF:
      if (op_code < 0 || op_code >= PHX_LIBCINT_DF_COUNT) return 0;
      return (is_sph ? tbl.df_sph[op_code] : tbl.df_cart[op_code]) != nullptr ? 1 : 0;
    default:
      return 0;
  }
}

int32_t phx_libcint_component_count(int32_t category, int32_t op_code) {
  switch (category) {
    case PHX_LIBCINT_CAT_INT1E:
      if (op_code < 0 || op_code >= PHX_LIBCINT_1E_COUNT) return -1;
      return kInt1eComps[static_cast<std::size_t>(op_code)];
    case PHX_LIBCINT_CAT_INT2E:
      if (op_code < 0 || op_code >= PHX_LIBCINT_2E_COUNT) return -1;
      return kInt2eComps[static_cast<std::size_t>(op_code)];
    case PHX_LIBCINT_CAT_DF:
      if (op_code < 0 || op_code >= PHX_LIBCINT_DF_COUNT) return -1;
      return kDfComps[static_cast<std::size_t>(op_code)];
    default:
      return -1;
  }
}

int32_t phx_libcint_gto_norm(int32_t angular_momentum, double exponent, double* out_norm) {
  return guarded([&]() -> int32_t {
    if (out_norm == nullptr || angular_momentum < 0 || angular_momentum > 16) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(exponent) || exponent <= 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib != nullptr && lib->table.gto_norm != nullptr) {
      *out_norm = lib->table.gto_norm(static_cast<int>(angular_momentum), exponent);
      return std::isfinite(*out_norm) ? PHX_LIBCINT_OK : PHX_LIBCINT_RANGE_ERROR;
    }
    // Exact analytical fallback matching libcint CINTgto_norm(n, a):
    // sqrt( 2 * (2a)^(n + 3/2) / Gamma(n + 3/2) ).
    const double n = static_cast<double>(angular_momentum);
    const double log_num = std::log(2.0) + (n + 1.5) * std::log(2.0 * exponent);
    const double log_den = std::lgamma(n + 1.5);
    const double val = std::exp(0.5 * (log_num - log_den));
    if (!std::isfinite(val)) return PHX_LIBCINT_RANGE_ERROR;
    *out_norm = val;
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// 1-electron and scalar ECP batched kernel
// ---------------------------------------------------------------------------

int32_t phx_libcint_int1e(int32_t op_code, int32_t is_sph, const int32_t* atm, int32_t natm,
                          const int32_t* bas, int32_t nbas_total, int32_t nbas_ao,
                          const double* env, int64_t env_size, int32_t num_threads, double* out,
                          int64_t out_size) {
  return guarded([&]() -> int32_t {
    if (op_code < 0 || op_code >= PHX_LIBCINT_1E_COUNT || (is_sph != 0 && is_sph != 1) ||
        num_threads <= 0 || out == nullptr) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn fn = is_sph ? tbl.int1e_sph[op_code] : tbl.int1e_cart[op_code];
    if (fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas_total, nbas_ao, env, env_size, is_sph,
                             is_ecp_op(op_code), layout, atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;

    const int32_t ncomp = kInt1eComps[static_cast<std::size_t>(op_code)];
    const bool symmetric = kInt1eSymmetric[static_cast<std::size_t>(op_code)];
    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t nao2 = 0;
    std::size_t expected = 0;
    if (!checked_mul_size(nao, nao, nao2) ||
        !checked_mul_size(static_cast<std::size_t>(ncomp), nao2, expected)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    if (out_size < 0 || static_cast<std::size_t>(out_size) != expected) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    std::fill(out, out + expected, 0.0);

    struct Pair {
      int32_t i;
      int32_t j;
    };
    std::vector<Pair> pairs;
    if (symmetric) {
      pairs.reserve(static_cast<std::size_t>(nbas_ao) * (static_cast<std::size_t>(nbas_ao) + 1) /
                    2);
      for (int32_t i = 0; i < nbas_ao; ++i) {
        for (int32_t j = i; j < nbas_ao; ++j)
          pairs.push_back(Pair{i, j});
      }
    } else {
      pairs.reserve(static_cast<std::size_t>(nbas_ao) * static_cast<std::size_t>(nbas_ao));
      for (int32_t i = 0; i < nbas_ao; ++i) {
        for (int32_t j = 0; j < nbas_ao; ++j)
          pairs.push_back(Pair{i, j});
      }
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, buf_elems) ||
        !checked_mul_size(buf_elems, static_cast<std::size_t>(ncomp), buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size = query_cache_size_1e(fn, atm_buf.data(), natm, bas_buf.data(),
                                                       nbas_ao, env_buf.data(), nullptr, nbas_ao);

    run_deterministic_workers(
        pairs.size(), num_threads, [&](std::size_t, std::size_t begin, std::size_t end) {
          std::vector<double> buf(buf_elems, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const int32_t i = pairs[idx].i;
            const int32_t j = pairs[idx].j;
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
            int shls[2] = {i, j};
            int dims[2] = {di, dj};
            double* cache_ptr =
                ensure_cache_for_shells(fn, shls, atm_buf.data(), natm, bas_buf.data(), nbas_ao,
                                        env_buf.data(), nullptr, cache);
            const int nz = fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(), nbas_ao,
                              env_buf.data(), nullptr, cache_ptr);
            if (nz == 0) continue;
            for (int32_t c = 0; c < ncomp; ++c) {
              const double* comp_src = buf.data() + static_cast<std::size_t>(c) *
                                                        static_cast<std::size_t>(di) *
                                                        static_cast<std::size_t>(dj);
              double* comp_dst = out + static_cast<std::size_t>(c) * nao2;
              for (int32_t jj = 0; jj < dj; ++jj) {
                const std::size_t col = static_cast<std::size_t>(oj + jj);
                for (int32_t ii = 0; ii < di; ++ii) {
                  const std::size_t row = static_cast<std::size_t>(oi + ii);
                  const double val = comp_src[static_cast<std::size_t>(jj) * di + ii];
                  comp_dst[row * nao + col] = val;
                  if (symmetric && i != j) {
                    comp_dst[col * nao + row] = val;
                  }
                }
              }
            }
          }
        });
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// Schwarz shell-pair upper bounds
// ---------------------------------------------------------------------------

int32_t phx_libcint_schwarz_bounds(int32_t is_sph, const int32_t* atm, int32_t natm,
                                   const int32_t* bas, int32_t nbas, const double* env,
                                   int64_t env_size, int32_t num_threads, double* out_bounds,
                                   int64_t out_size) {
  return guarded([&]() -> int32_t {
    if ((is_sph != 0 && is_sph != 1) || num_threads <= 0 || out_bounds == nullptr) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;

    std::size_t expected = 0;
    if (!checked_mul_size(static_cast<std::size_t>(nbas), static_cast<std::size_t>(nbas),
                          expected)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    if (out_size < 0 || static_cast<std::size_t>(out_size) != expected) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }

    const ScopedCintOpt opt(tbl.int2e_opt_init, tbl.opt_del, atm_buf.data(), natm, bas_buf.data(),
                            nbas, env_buf.data());
    std::vector<double> bounds;
    const int32_t status =
        compute_schwarz_internal(eri_fn, opt.get(), atm_buf.data(), natm, bas_buf.data(), nbas,
                                 env_buf.data(), layout, num_threads, bounds);
    if (status != PHX_LIBCINT_OK) return status;
    std::copy(bounds.begin(), bounds.end(), out_bounds);
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// 4-center 2-electron batched kernel (primal + 1st/2nd derivatives)
// ---------------------------------------------------------------------------

int32_t phx_libcint_int2e(int32_t op_code, int32_t is_sph, const int32_t* atm, int32_t natm,
                          const int32_t* bas, int32_t nbas, const double* env, int64_t env_size,
                          double screening_threshold, int32_t num_threads, double* out,
                          int64_t out_size) {
  return guarded([&]() -> int32_t {
    if (op_code < 0 || op_code >= PHX_LIBCINT_2E_COUNT || (is_sph != 0 && is_sph != 1) ||
        num_threads <= 0 || out == nullptr) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(screening_threshold) || screening_threshold < 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn fn = is_sph ? tbl.int2e_sph[op_code] : tbl.int2e_cart[op_code];
    if (fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;
    const bool use_schwarz = screening_threshold > 0.0;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (use_schwarz && eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;

    const int32_t ncomp = kInt2eComps[static_cast<std::size_t>(op_code)];
    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t n2 = 0, n4 = 0, expected = 0;
    if (!checked_mul_size(nao, nao, n2) || !checked_mul_size(n2, n2, n4) ||
        !checked_mul_size(static_cast<std::size_t>(ncomp), n4, expected)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    if (out_size < 0 || static_cast<std::size_t>(out_size) != expected) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    std::fill(out, out + expected, 0.0);

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d4 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4) ||
        !checked_mul_size(d4, static_cast<std::size_t>(ncomp), buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }

    const phx_cint_opt_init_fn opt_init =
        (op_code == PHX_LIBCINT_2E_ERI || use_schwarz) ? tbl.int2e_opt_init : nullptr;
    const ScopedCintOpt eri_opt(opt_init, tbl.opt_del, atm_buf.data(), natm, bas_buf.data(), nbas,
                                env_buf.data());

    std::vector<double> schwarz;
    if (use_schwarz) {
      const int32_t s_status =
          compute_schwarz_internal(eri_fn, eri_opt.get(), atm_buf.data(), natm, bas_buf.data(),
                                   nbas, env_buf.data(), layout, num_threads, schwarz);
      if (s_status != PHX_LIBCINT_OK) return s_status;
    }

    void* const eval_opt = (op_code == PHX_LIBCINT_2E_ERI) ? eri_opt.get() : nullptr;
    const std::size_t cache_size = query_cache_size_2e(fn, atm_buf.data(), natm, bas_buf.data(),
                                                       nbas, env_buf.data(), eval_opt, nbas);

    struct Pair {
      int32_t i;
      int32_t j;
    };
    if (op_code == PHX_LIBCINT_2E_ERI) {
      std::vector<Pair> pairs;
      pairs.reserve(static_cast<std::size_t>(nbas) * (static_cast<std::size_t>(nbas) + 1) / 2);
      for (int32_t i = 0; i < nbas; ++i) {
        for (int32_t j = i; j < nbas; ++j)
          pairs.push_back(Pair{i, j});
      }
      run_deterministic_strided_workers(
          pairs.size(), num_threads, [&](std::size_t w, std::size_t workers) {
            std::vector<double> buf(buf_elems, 0.0);
            std::vector<double> cache(cache_size, 0.0);
            for (std::size_t idx = w; idx < pairs.size(); idx += workers) {
              const int32_t i = pairs[idx].i;
              const int32_t j = pairs[idx].j;
              const int64_t ij = static_cast<int64_t>(j) * (j + 1) / 2 + i;
              const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
              const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
              const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
              const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
              const double qij =
                  use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
              for (int32_t k = 0; k < nbas; ++k) {
                for (int32_t l = k; l < nbas; ++l) {
                  const int64_t kl = static_cast<int64_t>(l) * (l + 1) / 2 + k;
                  if (kl < ij) continue;
                  if (use_schwarz) {
                    const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                    if (qij * qkl < screening_threshold) continue;
                  }
                  const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                  const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                  int shls[4] = {i, j, k, l};
                  int dims[4] = {di, dj, dk, dl};
                  double* cache_ptr =
                      ensure_cache_for_shells(fn, shls, atm_buf.data(), natm, bas_buf.data(), nbas,
                                              env_buf.data(), eval_opt, cache);
                  const int nz = fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                    nbas, env_buf.data(), eval_opt, cache_ptr);
                  if (nz == 0) continue;
                  scatter_quartet_8fold_eri(i, j, k, l, oi, oj,
                                            layout.ao_offsets[static_cast<std::size_t>(k)],
                                            layout.ao_offsets[static_cast<std::size_t>(l)], di, dj,
                                            dk, dl, buf.data(), nao, out);
                }
              }
            }
          });
    } else {
      const bool sym_kl = (op_code != PHX_LIBCINT_2E_IP1IP2);
      std::vector<Pair> pairs;
      pairs.reserve(static_cast<std::size_t>(nbas) * static_cast<std::size_t>(nbas));
      for (int32_t i = 0; i < nbas; ++i) {
        for (int32_t j = 0; j < nbas; ++j)
          pairs.push_back(Pair{i, j});
      }
      const std::size_t n3 = n2 * nao;
      run_deterministic_strided_workers(
          pairs.size(), num_threads, [&](std::size_t w, std::size_t workers) {
            std::vector<double> buf(buf_elems, 0.0);
            std::vector<double> cache(cache_size, 0.0);
            for (std::size_t idx = w; idx < pairs.size(); idx += workers) {
              const int32_t i = pairs[idx].i;
              const int32_t j = pairs[idx].j;
              const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
              const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
              const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
              const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
              const double qij =
                  use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
              for (int32_t k = 0; k < nbas; ++k) {
                const int32_t l_start = sym_kl ? k : 0;
                for (int32_t l = l_start; l < nbas; ++l) {
                  if (use_schwarz) {
                    const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                    if (qij * qkl < screening_threshold) continue;
                  }
                  const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                  const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                  const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                  const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                  int shls[4] = {i, j, k, l};
                  int dims[4] = {di, dj, dk, dl};
                  double* cache_ptr =
                      ensure_cache_for_shells(fn, shls, atm_buf.data(), natm, bas_buf.data(), nbas,
                                              env_buf.data(), nullptr, cache);
                  const int nz = fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                    nbas, env_buf.data(), nullptr, cache_ptr);
                  if (nz == 0) continue;
                  const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                  for (int32_t c = 0; c < ncomp; ++c) {
                    const double* src = buf.data() + static_cast<std::size_t>(c) * block;
                    double* dst = out + static_cast<std::size_t>(c) * n4;
                    std::size_t pos = 0;
                    for (int32_t ll = 0; ll < dl; ++ll) {
                      const std::size_t d = static_cast<std::size_t>(ol + ll);
                      for (int32_t kk = 0; kk < dk; ++kk) {
                        const std::size_t k_idx = static_cast<std::size_t>(ok + kk);
                        for (int32_t jj = 0; jj < dj; ++jj) {
                          const std::size_t b = static_cast<std::size_t>(oj + jj);
                          for (int32_t ii = 0; ii < di; ++ii) {
                            const std::size_t a = static_cast<std::size_t>(oi + ii);
                            const double val = src[pos++];
                            dst[a * n3 + b * n2 + k_idx * nao + d] = val;
                            if (sym_kl && k != l) {
                              dst[a * n3 + b * n2 + d * nao + k_idx] = val;
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          });
    }
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// Integral-direct Coulomb (J) and Exchange (K) with 8-fold symmetry + Schwarz
// ---------------------------------------------------------------------------

int32_t phx_libcint_direct_jk(int32_t is_sph, const int32_t* atm, int32_t natm, const int32_t* bas,
                              int32_t nbas, const double* env, int64_t env_size,
                              const double* density, int32_t nao_arg, double screening_threshold,
                              int32_t num_threads, double* out_j, double* out_k,
                              int64_t* out_retained_quartets, int64_t* out_screened_quartets) {
  return guarded([&]() -> int32_t {
    if ((is_sph != 0 && is_sph != 1) || density == nullptr || out_j == nullptr ||
        out_k == nullptr || num_threads <= 0) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(screening_threshold) || screening_threshold < 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;
    if (nao_arg != layout.nao) return PHX_LIBCINT_INVALID_ARGUMENT;

    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t nao2 = 0;
    if (!checked_mul_size(nao, nao, nao2)) return PHX_LIBCINT_INDEX_RANGE_ERROR;
    if (!all_finite(density, static_cast<int64_t>(nao2))) return PHX_LIBCINT_NONFINITE_INPUT;
    std::fill(out_j, out_j + nao2, 0.0);
    std::fill(out_k, out_k + nao2, 0.0);

    const ScopedCintOpt opt(tbl.int2e_opt_init, tbl.opt_del, atm_buf.data(), natm, bas_buf.data(),
                            nbas, env_buf.data());
    std::vector<double> schwarz;
    const bool use_schwarz = screening_threshold > 0.0;
    if (use_schwarz) {
      const int32_t s_status =
          compute_schwarz_internal(eri_fn, opt.get(), atm_buf.data(), natm, bas_buf.data(), nbas,
                                   env_buf.data(), layout, num_threads, schwarz);
      if (s_status != PHX_LIBCINT_OK) return s_status;
    }

    struct Pair {
      int32_t i;
      int32_t j;
    };
    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(nbas) * (static_cast<std::size_t>(nbas) + 1) / 2);
    for (int32_t i = 0; i < nbas; ++i) {
      for (int32_t j = i; j < nbas; ++j)
        pairs.push_back(Pair{i, j});
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d4 = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size = query_cache_size_2e(eri_fn, atm_buf.data(), natm, bas_buf.data(),
                                                       nbas, env_buf.data(), opt.get(), nbas);
    const std::size_t workers = std::min<std::size_t>(
        pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
    std::vector<std::vector<double>> worker_j(workers, std::vector<double>(nao2, 0.0));
    std::vector<std::vector<double>> worker_k(workers, std::vector<double>(nao2, 0.0));
    std::vector<int64_t> worker_retained(workers, 0);
    std::vector<int64_t> worker_screened(workers, 0);

    run_deterministic_strided_workers(
        pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
          std::vector<double> buf(d4, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          double* loc_j = worker_j[w].data();
          double* loc_k = worker_k[w].data();
          int64_t local_retained = 0;
          int64_t local_screened = 0;
          for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
            const int32_t i = pairs[idx].i;
            const int32_t j = pairs[idx].j;
            const int64_t ij = static_cast<int64_t>(j) * (j + 1) / 2 + i;
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
            const double qij = use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
            for (int32_t k = 0; k < nbas; ++k) {
              for (int32_t l = k; l < nbas; ++l) {
                const int64_t kl = static_cast<int64_t>(l) * (l + 1) / 2 + k;
                if (kl < ij) continue;
                if (use_schwarz) {
                  const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                  if (qij * qkl < screening_threshold) {
                    ++local_screened;
                    continue;
                  }
                }
                ++local_retained;
                const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                int shls[4] = {i, j, k, l};
                int dims[4] = {di, dj, dk, dl};
                double* cache_ptr =
                    ensure_cache_for_shells(eri_fn, shls, atm_buf.data(), natm, bas_buf.data(),
                                            nbas, env_buf.data(), opt.get(), cache);
                const int nz = eri_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                      nbas, env_buf.data(), opt.get(), cache_ptr);
                if (nz == 0) continue;
                accumulate_quartet_8fold_jk(i, j, k, l, oi, oj,
                                            layout.ao_offsets[static_cast<std::size_t>(k)],
                                            layout.ao_offsets[static_cast<std::size_t>(l)], di, dj,
                                            dk, dl, buf.data(), density, nao, loc_j, loc_k);
              }
            }
          }
          worker_retained[w] = local_retained;
          worker_screened[w] = local_screened;
        });

    int64_t total_retained = 0;
    int64_t total_screened = 0;
    for (std::size_t w = 0; w < workers; ++w) {
      total_retained += worker_retained[w];
      total_screened += worker_screened[w];
      for (std::size_t p = 0; p < nao2; ++p) {
        out_j[p] += worker_j[w][p];
        out_k[p] += worker_k[w][p];
      }
    }
    if (out_retained_quartets != nullptr) *out_retained_quartets = total_retained;
    if (out_screened_quartets != nullptr) *out_screened_quartets = total_screened;
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// Integral-direct 1st-order nuclear JVP of (J, K) via int2e_ip1
// ---------------------------------------------------------------------------

int32_t phx_libcint_direct_jk_jvp1(int32_t is_sph, const int32_t* atm, int32_t natm,
                                   const int32_t* bas, int32_t nbas, const double* env,
                                   int64_t env_size, const double* density, int32_t nao_arg,
                                   const double* d_positions, double screening_threshold,
                                   int32_t num_threads, double* out_dj, double* out_dk) {
  return guarded([&]() -> int32_t {
    if ((is_sph != 0 && is_sph != 1) || density == nullptr || d_positions == nullptr ||
        out_dj == nullptr || out_dk == nullptr || num_threads <= 0) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(screening_threshold) || screening_threshold < 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn ip1_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_IP1] : tbl.int2e_cart[PHX_LIBCINT_2E_IP1];
    if (ip1_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;
    const bool use_schwarz = screening_threshold > 0.0;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (use_schwarz && eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;
    if (nao_arg != layout.nao) return PHX_LIBCINT_INVALID_ARGUMENT;
    if (!all_finite(d_positions, static_cast<int64_t>(natm) * 3)) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }

    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t nao2 = 0;
    if (!checked_mul_size(nao, nao, nao2)) return PHX_LIBCINT_INDEX_RANGE_ERROR;
    if (!all_finite(density, static_cast<int64_t>(nao2))) return PHX_LIBCINT_NONFINITE_INPUT;
    std::fill(out_dj, out_dj + nao2, 0.0);
    std::fill(out_dk, out_dk + nao2, 0.0);

    struct Pair {
      int32_t i;
      int32_t j;
    };
    std::vector<Pair> pairs;
    for (int32_t i = 0; i < nbas; ++i) {
      if (!atom_tangent_nonzero(d_positions, layout.shell_atoms[static_cast<std::size_t>(i)])) {
        continue;
      }
      for (int32_t j = 0; j < nbas; ++j)
        pairs.push_back(Pair{i, j});
    }
    if (pairs.empty()) return PHX_LIBCINT_OK;

    std::vector<double> schwarz;
    if (use_schwarz) {
      const ScopedCintOpt eri_opt(tbl.int2e_opt_init, tbl.opt_del, atm_buf.data(), natm,
                                  bas_buf.data(), nbas, env_buf.data());
      const int32_t s_status =
          compute_schwarz_internal(eri_fn, eri_opt.get(), atm_buf.data(), natm, bas_buf.data(),
                                   nbas, env_buf.data(), layout, num_threads, schwarz);
      if (s_status != PHX_LIBCINT_OK) return s_status;
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d4 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4) ||
        !checked_mul_size(d4, std::size_t{3}, buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size = query_cache_size_2e(ip1_fn, atm_buf.data(), natm, bas_buf.data(),
                                                       nbas, env_buf.data(), nullptr, nbas);
    const std::size_t workers = std::min<std::size_t>(
        pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
    std::vector<std::vector<double>> worker_j(workers, std::vector<double>(nao2, 0.0));
    std::vector<std::vector<double>> worker_k(workers, std::vector<double>(nao2, 0.0));

    run_deterministic_strided_workers(
        pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
          std::vector<double> buf(buf_elems, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          double* loc_j = worker_j[w].data();
          double* loc_k = worker_k[w].data();
          for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
            const int32_t i = pairs[idx].i;
            const int32_t j = pairs[idx].j;
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
            const int32_t atom_i = layout.shell_atoms[static_cast<std::size_t>(i)];
            const double dx = -d_positions[static_cast<std::size_t>(atom_i) * 3 + 0];
            const double dy = -d_positions[static_cast<std::size_t>(atom_i) * 3 + 1];
            const double dz = -d_positions[static_cast<std::size_t>(atom_i) * 3 + 2];
            const double qij = use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
            for (int32_t k = 0; k < nbas; ++k) {
              for (int32_t l = k; l < nbas; ++l) {
                if (use_schwarz) {
                  const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                  if (qij * qkl < screening_threshold) continue;
                }
                const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                int shls[4] = {i, j, k, l};
                int dims[4] = {di, dj, dk, dl};
                double* cache_ptr =
                    ensure_cache_for_shells(ip1_fn, shls, atm_buf.data(), natm, bas_buf.data(),
                                            nbas, env_buf.data(), nullptr, cache);
                const int nz = ip1_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                      nbas, env_buf.data(), nullptr, cache_ptr);
                if (nz == 0) continue;
                const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                const double* bx = buf.data();
                const double* by = buf.data() + block;
                const double* bz = buf.data() + 2 * block;
                const bool swap_kl = (k != l);
                std::size_t pos = 0;
                for (int32_t ll = 0; ll < dl; ++ll) {
                  const int32_t s = ol + ll;
                  for (int32_t kk = 0; kk < dk; ++kk) {
                    const int32_t r = ok + kk;
                    for (int32_t jj = 0; jj < dj; ++jj) {
                      const int32_t b = oj + jj;
                      for (int32_t ii = 0; ii < di; ++ii) {
                        const double g = dx * bx[pos] + dy * by[pos] + dz * bz[pos];
                        ++pos;
                        if (g == 0.0) continue;
                        const int32_t a = oi + ii;
                        accumulate_ordered_jk(a, b, r, s, g, density, nao, loc_j, loc_k);
                        accumulate_ordered_jk(b, a, r, s, g, density, nao, loc_j, loc_k);
                        accumulate_ordered_jk(r, s, a, b, g, density, nao, loc_j, loc_k);
                        accumulate_ordered_jk(r, s, b, a, g, density, nao, loc_j, loc_k);
                        if (swap_kl) {
                          accumulate_ordered_jk(a, b, s, r, g, density, nao, loc_j, loc_k);
                          accumulate_ordered_jk(b, a, s, r, g, density, nao, loc_j, loc_k);
                          accumulate_ordered_jk(s, r, a, b, g, density, nao, loc_j, loc_k);
                          accumulate_ordered_jk(s, r, b, a, g, density, nao, loc_j, loc_k);
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        });

    for (std::size_t w = 0; w < workers; ++w) {
      for (std::size_t p = 0; p < nao2; ++p) {
        out_dj[p] += worker_j[w][p];
        out_dk[p] += worker_k[w][p];
      }
    }
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// Integral-direct 2nd-order nuclear JVP of (J, K) via ipip1 + ipvip1 + ip1ip2
// ---------------------------------------------------------------------------

int32_t phx_libcint_direct_jk_jvp2(int32_t is_sph, const int32_t* atm, int32_t natm,
                                   const int32_t* bas, int32_t nbas, const double* env,
                                   int64_t env_size, const double* density, int32_t nao_arg,
                                   const double* d_positions_1, const double* d_positions_2,
                                   double screening_threshold, int32_t num_threads, double* out_ddj,
                                   double* out_ddk) {
  return guarded([&]() -> int32_t {
    if ((is_sph != 0 && is_sph != 1) || density == nullptr || d_positions_1 == nullptr ||
        d_positions_2 == nullptr || out_ddj == nullptr || out_ddk == nullptr || num_threads <= 0) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(screening_threshold) || screening_threshold < 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn ipip1_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_IPIP1] : tbl.int2e_cart[PHX_LIBCINT_2E_IPIP1];
    const phx_cint_kernel_fn ipvip1_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_IPVIP1] : tbl.int2e_cart[PHX_LIBCINT_2E_IPVIP1];
    const phx_cint_kernel_fn ip1ip2_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_IP1IP2] : tbl.int2e_cart[PHX_LIBCINT_2E_IP1IP2];
    if (ipip1_fn == nullptr || ipvip1_fn == nullptr || ip1ip2_fn == nullptr) {
      return PHX_LIBCINT_SYMBOL_MISSING;
    }
    const bool use_schwarz = screening_threshold > 0.0;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (use_schwarz && eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;
    if (nao_arg != layout.nao) return PHX_LIBCINT_INVALID_ARGUMENT;
    if (!all_finite(d_positions_1, static_cast<int64_t>(natm) * 3) ||
        !all_finite(d_positions_2, static_cast<int64_t>(natm) * 3)) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }

    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t nao2 = 0;
    if (!checked_mul_size(nao, nao, nao2)) return PHX_LIBCINT_INDEX_RANGE_ERROR;
    if (!all_finite(density, static_cast<int64_t>(nao2))) return PHX_LIBCINT_NONFINITE_INPUT;
    std::fill(out_ddj, out_ddj + nao2, 0.0);
    std::fill(out_ddk, out_ddk + nao2, 0.0);

    std::vector<double> schwarz;
    if (use_schwarz) {
      const ScopedCintOpt eri_opt(tbl.int2e_opt_init, tbl.opt_del, atm_buf.data(), natm,
                                  bas_buf.data(), nbas, env_buf.data());
      const int32_t s_status =
          compute_schwarz_internal(eri_fn, eri_opt.get(), atm_buf.data(), natm, bas_buf.data(),
                                   nbas, env_buf.data(), layout, num_threads, schwarz);
      if (s_status != PHX_LIBCINT_OK) return s_status;
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d4 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4) ||
        !checked_mul_size(d4, std::size_t{9}, buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }

    auto contract_9 = [](const double* buf, std::size_t block, std::size_t pos, const double* v1,
                         const double* v2) noexcept -> double {
      double acc = 0.0;
      for (int d1 = 0; d1 < 3; ++d1) {
        for (int d2 = 0; d2 < 3; ++d2) {
          acc += v1[d1] * v2[d2] * buf[static_cast<std::size_t>(d1 * 3 + d2) * block + pos];
        }
      }
      return acc;
    };

    struct Pair {
      int32_t i;
      int32_t j;
    };

    // Pass 1: ipip1 (4 same-index terms).
    {
      std::vector<Pair> pairs;
      for (int32_t i = 0; i < nbas; ++i) {
        const int32_t ai = layout.shell_atoms[static_cast<std::size_t>(i)];
        if (!atom_tangent_nonzero(d_positions_1, ai) || !atom_tangent_nonzero(d_positions_2, ai)) {
          continue;
        }
        for (int32_t j = 0; j < nbas; ++j)
          pairs.push_back(Pair{i, j});
      }
      if (!pairs.empty()) {
        const std::size_t cache_size = query_cache_size_2e(
            ipip1_fn, atm_buf.data(), natm, bas_buf.data(), nbas, env_buf.data(), nullptr, nbas);
        const std::size_t workers = std::min<std::size_t>(
            pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
        std::vector<std::vector<double>> wj(workers, std::vector<double>(nao2, 0.0));
        std::vector<std::vector<double>> wk(workers, std::vector<double>(nao2, 0.0));
        run_deterministic_strided_workers(
            pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
              std::vector<double> buf(buf_elems, 0.0);
              std::vector<double> cache(cache_size, 0.0);
              for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
                const int32_t i = pairs[idx].i;
                const int32_t j = pairs[idx].j;
                const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
                const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
                const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
                const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
                const int32_t ai = layout.shell_atoms[static_cast<std::size_t>(i)];
                const double* v1 = d_positions_1 + static_cast<std::size_t>(ai) * 3;
                const double* v2 = d_positions_2 + static_cast<std::size_t>(ai) * 3;
                const double qij =
                    use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
                for (int32_t k = 0; k < nbas; ++k) {
                  for (int32_t l = k; l < nbas; ++l) {
                    if (use_schwarz) {
                      const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                      if (qij * qkl < screening_threshold) continue;
                    }
                    const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                    const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                    const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                    const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                    int shls[4] = {i, j, k, l};
                    int dims[4] = {di, dj, dk, dl};
                    double* cache_ptr = ensure_cache_for_shells(ipip1_fn, shls, atm_buf.data(),
                                                                natm, bas_buf.data(), nbas,
                                                                env_buf.data(), nullptr, cache);
                    if (ipip1_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(), nbas,
                                 env_buf.data(), nullptr, cache_ptr) == 0) {
                      continue;
                    }
                    const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                    const bool swap_kl = (k != l);
                    std::size_t pos = 0;
                    for (int32_t ll = 0; ll < dl; ++ll) {
                      const int32_t s = ol + ll;
                      for (int32_t kk = 0; kk < dk; ++kk) {
                        const int32_t r = ok + kk;
                        for (int32_t jj = 0; jj < dj; ++jj) {
                          const int32_t b = oj + jj;
                          for (int32_t ii = 0; ii < di; ++ii) {
                            const double g = contract_9(buf.data(), block, pos++, v1, v2);
                            if (g == 0.0) continue;
                            const int32_t a = oi + ii;
                            accumulate_ordered_jk(a, b, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(b, a, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, a, b, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, b, a, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            if (swap_kl) {
                              accumulate_ordered_jk(a, b, s, r, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(b, a, s, r, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(s, r, a, b, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(s, r, b, a, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            });
        for (std::size_t w = 0; w < workers; ++w) {
          for (std::size_t p = 0; p < nao2; ++p) {
            out_ddj[p] += wj[w][p];
            out_ddk[p] += wk[w][p];
          }
        }
      }
    }

    // Pass 2: ipvip1 (4 same-electron cross terms).
    {
      std::vector<Pair> pairs;
      for (int32_t i = 0; i < nbas; ++i) {
        if (!atom_tangent_nonzero(d_positions_1, layout.shell_atoms[static_cast<std::size_t>(i)])) {
          continue;
        }
        for (int32_t j = 0; j < nbas; ++j) {
          if (!atom_tangent_nonzero(d_positions_2,
                                    layout.shell_atoms[static_cast<std::size_t>(j)])) {
            continue;
          }
          pairs.push_back(Pair{i, j});
        }
      }
      if (!pairs.empty()) {
        const std::size_t cache_size = query_cache_size_2e(
            ipvip1_fn, atm_buf.data(), natm, bas_buf.data(), nbas, env_buf.data(), nullptr, nbas);
        const std::size_t workers = std::min<std::size_t>(
            pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
        std::vector<std::vector<double>> wj(workers, std::vector<double>(nao2, 0.0));
        std::vector<std::vector<double>> wk(workers, std::vector<double>(nao2, 0.0));
        run_deterministic_strided_workers(
            pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
              std::vector<double> buf(buf_elems, 0.0);
              std::vector<double> cache(cache_size, 0.0);
              for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
                const int32_t i = pairs[idx].i;
                const int32_t j = pairs[idx].j;
                const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
                const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
                const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
                const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
                const double* v1 =
                    d_positions_1 +
                    static_cast<std::size_t>(layout.shell_atoms[static_cast<std::size_t>(i)]) * 3;
                const double* v2 =
                    d_positions_2 +
                    static_cast<std::size_t>(layout.shell_atoms[static_cast<std::size_t>(j)]) * 3;
                const double qij =
                    use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
                for (int32_t k = 0; k < nbas; ++k) {
                  for (int32_t l = k; l < nbas; ++l) {
                    if (use_schwarz) {
                      const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                      if (qij * qkl < screening_threshold) continue;
                    }
                    const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                    const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                    const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                    const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                    int shls[4] = {i, j, k, l};
                    int dims[4] = {di, dj, dk, dl};
                    double* cache_ptr = ensure_cache_for_shells(ipvip1_fn, shls, atm_buf.data(),
                                                                natm, bas_buf.data(), nbas,
                                                                env_buf.data(), nullptr, cache);
                    if (ipvip1_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                  nbas, env_buf.data(), nullptr, cache_ptr) == 0) {
                      continue;
                    }
                    const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                    const bool swap_kl = (k != l);
                    std::size_t pos = 0;
                    for (int32_t ll = 0; ll < dl; ++ll) {
                      const int32_t s = ol + ll;
                      for (int32_t kk = 0; kk < dk; ++kk) {
                        const int32_t r = ok + kk;
                        for (int32_t jj = 0; jj < dj; ++jj) {
                          const int32_t b = oj + jj;
                          for (int32_t ii = 0; ii < di; ++ii) {
                            const double g = contract_9(buf.data(), block, pos++, v1, v2);
                            if (g == 0.0) continue;
                            const int32_t a = oi + ii;
                            accumulate_ordered_jk(a, b, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(b, a, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, a, b, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, b, a, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            if (swap_kl) {
                              accumulate_ordered_jk(a, b, s, r, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(b, a, s, r, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(s, r, a, b, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                              accumulate_ordered_jk(s, r, b, a, g, density, nao, wj[w].data(),
                                                    wk[w].data());
                            }
                          }
                        }
                      }
                    }
                  }
                }
              }
            });
        for (std::size_t w = 0; w < workers; ++w) {
          for (std::size_t p = 0; p < nao2; ++p) {
            out_ddj[p] += wj[w][p];
            out_ddk[p] += wk[w][p];
          }
        }
      }
    }

    // Pass 3: ip1ip2 (8 different-electron cross terms).
    {
      std::vector<Pair> pairs;
      for (int32_t i = 0; i < nbas; ++i) {
        if (!atom_tangent_nonzero(d_positions_1, layout.shell_atoms[static_cast<std::size_t>(i)])) {
          continue;
        }
        for (int32_t k = 0; k < nbas; ++k) {
          if (!atom_tangent_nonzero(d_positions_2,
                                    layout.shell_atoms[static_cast<std::size_t>(k)])) {
            continue;
          }
          pairs.push_back(Pair{i, k});
        }
      }
      if (!pairs.empty()) {
        const std::size_t cache_size = query_cache_size_2e(
            ip1ip2_fn, atm_buf.data(), natm, bas_buf.data(), nbas, env_buf.data(), nullptr, nbas);
        const std::size_t workers = std::min<std::size_t>(
            pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
        std::vector<std::vector<double>> wj(workers, std::vector<double>(nao2, 0.0));
        std::vector<std::vector<double>> wk(workers, std::vector<double>(nao2, 0.0));
        run_deterministic_strided_workers(
            pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
              std::vector<double> buf(buf_elems, 0.0);
              std::vector<double> cache(cache_size, 0.0);
              for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
                const int32_t i = pairs[idx].i;
                const int32_t k = pairs[idx].j;
                const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
                const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
                const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                const double* v1 =
                    d_positions_1 +
                    static_cast<std::size_t>(layout.shell_atoms[static_cast<std::size_t>(i)]) * 3;
                const double* v2 =
                    d_positions_2 +
                    static_cast<std::size_t>(layout.shell_atoms[static_cast<std::size_t>(k)]) * 3;
                for (int32_t j = 0; j < nbas; ++j) {
                  const double qij =
                      use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
                  const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
                  const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
                  for (int32_t l = 0; l < nbas; ++l) {
                    if (use_schwarz) {
                      const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                      if (qij * qkl < screening_threshold) continue;
                    }
                    const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                    const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                    int shls[4] = {i, j, k, l};
                    int dims[4] = {di, dj, dk, dl};
                    double* cache_ptr = ensure_cache_for_shells(ip1ip2_fn, shls, atm_buf.data(),
                                                                natm, bas_buf.data(), nbas,
                                                                env_buf.data(), nullptr, cache);
                    if (ip1ip2_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                  nbas, env_buf.data(), nullptr, cache_ptr) == 0) {
                      continue;
                    }
                    const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                    std::size_t pos = 0;
                    for (int32_t ll = 0; ll < dl; ++ll) {
                      const int32_t s = ol + ll;
                      for (int32_t kk = 0; kk < dk; ++kk) {
                        const int32_t r = ok + kk;
                        for (int32_t jj = 0; jj < dj; ++jj) {
                          const int32_t b = oj + jj;
                          for (int32_t ii = 0; ii < di; ++ii) {
                            const double g = contract_9(buf.data(), block, pos++, v1, v2);
                            if (g == 0.0) continue;
                            const int32_t a = oi + ii;
                            accumulate_ordered_jk(a, b, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(a, b, s, r, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(b, a, r, s, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(b, a, s, r, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, a, b, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(r, s, b, a, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(s, r, a, b, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                            accumulate_ordered_jk(s, r, b, a, g, density, nao, wj[w].data(),
                                                  wk[w].data());
                          }
                        }
                      }
                    }
                  }
                }
              }
            });
        for (std::size_t w = 0; w < workers; ++w) {
          for (std::size_t p = 0; p < nao2; ++p) {
            out_ddj[p] += wj[w][p];
            out_ddk[p] += wk[w][p];
          }
        }
      }
    }
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// Integral-direct 1st-order nuclear VJP (adjoint) of (J, K) via int2e_ip1
// ---------------------------------------------------------------------------

int32_t phx_libcint_direct_jk_vjp(int32_t is_sph, const int32_t* atm, int32_t natm,
                                  const int32_t* bas, int32_t nbas, const double* env,
                                  int64_t env_size, const double* density,
                                  const double* cotangent_j, const double* cotangent_k,
                                  int32_t nao_arg, double screening_threshold, int32_t num_threads,
                                  double* out_grad_positions) {
  return guarded([&]() -> int32_t {
    if ((is_sph != 0 && is_sph != 1) || density == nullptr || cotangent_j == nullptr ||
        cotangent_k == nullptr || out_grad_positions == nullptr || num_threads <= 0) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (!std::isfinite(screening_threshold) || screening_threshold < 0.0) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn ip1_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_IP1] : tbl.int2e_cart[PHX_LIBCINT_2E_IP1];
    if (ip1_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;
    const bool use_schwarz = screening_threshold > 0.0;
    const phx_cint_kernel_fn eri_fn =
        is_sph ? tbl.int2e_sph[PHX_LIBCINT_2E_ERI] : tbl.int2e_cart[PHX_LIBCINT_2E_ERI];
    if (use_schwarz && eri_fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas, nbas, env, env_size, is_sph, false, layout,
                             atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;
    if (nao_arg != layout.nao) return PHX_LIBCINT_INVALID_ARGUMENT;

    const std::size_t nao = static_cast<std::size_t>(layout.nao);
    std::size_t nao2 = 0;
    if (!checked_mul_size(nao, nao, nao2)) return PHX_LIBCINT_INDEX_RANGE_ERROR;
    if (!all_finite(density, static_cast<int64_t>(nao2)) ||
        !all_finite(cotangent_j, static_cast<int64_t>(nao2)) ||
        !all_finite(cotangent_k, static_cast<int64_t>(nao2))) {
      return PHX_LIBCINT_NONFINITE_INPUT;
    }
    const std::size_t grad_elems = static_cast<std::size_t>(natm) * 3;
    std::fill(out_grad_positions, out_grad_positions + grad_elems, 0.0);

    std::vector<double> j_sym(nao2, 0.0);
    std::vector<double> d_sym(nao2, 0.0);
    for (std::size_t a = 0; a < nao; ++a) {
      for (std::size_t b = 0; b < nao; ++b) {
        j_sym[a * nao + b] = cotangent_j[a * nao + b] + cotangent_j[b * nao + a];
        d_sym[a * nao + b] = density[a * nao + b] + density[b * nao + a];
      }
    }

    std::vector<double> schwarz;
    if (use_schwarz) {
      const ScopedCintOpt eri_opt(tbl.int2e_opt_init, tbl.opt_del, atm_buf.data(), natm,
                                  bas_buf.data(), nbas, env_buf.data());
      const int32_t s_status =
          compute_schwarz_internal(eri_fn, eri_opt.get(), atm_buf.data(), natm, bas_buf.data(),
                                   nbas, env_buf.data(), layout, num_threads, schwarz);
      if (s_status != PHX_LIBCINT_OK) return s_status;
    }

    struct Pair {
      int32_t i;
      int32_t j;
    };
    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(nbas) * static_cast<std::size_t>(nbas));
    for (int32_t i = 0; i < nbas; ++i) {
      for (int32_t j = 0; j < nbas; ++j)
        pairs.push_back(Pair{i, j});
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d4 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, d2, d4) ||
        !checked_mul_size(d4, std::size_t{3}, buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size = query_cache_size_2e(ip1_fn, atm_buf.data(), natm, bas_buf.data(),
                                                       nbas, env_buf.data(), nullptr, nbas);
    const std::size_t workers = std::min<std::size_t>(
        pairs.size(), static_cast<std::size_t>(std::max<int32_t>(1, num_threads)));
    std::vector<std::vector<double>> worker_grad(workers, std::vector<double>(grad_elems, 0.0));

    run_deterministic_strided_workers(
        pairs.size(), static_cast<int32_t>(workers), [&](std::size_t w, std::size_t stride) {
          std::vector<double> buf(buf_elems, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          double* loc_grad = worker_grad[w].data();
          for (std::size_t idx = w; idx < pairs.size(); idx += stride) {
            const int32_t i = pairs[idx].i;
            const int32_t j = pairs[idx].j;
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(j)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(j)];
            const std::size_t atom_off =
                static_cast<std::size_t>(layout.shell_atoms[static_cast<std::size_t>(i)]) * 3;
            const double qij = use_schwarz ? schwarz[static_cast<std::size_t>(i) * nbas + j] : 0.0;
            for (int32_t k = 0; k < nbas; ++k) {
              for (int32_t l = k; l < nbas; ++l) {
                if (use_schwarz) {
                  const double qkl = schwarz[static_cast<std::size_t>(k) * nbas + l];
                  if (qij * qkl < screening_threshold) continue;
                }
                const int32_t dk = layout.ao_dims[static_cast<std::size_t>(k)];
                const int32_t dl = layout.ao_dims[static_cast<std::size_t>(l)];
                const int32_t ok = layout.ao_offsets[static_cast<std::size_t>(k)];
                const int32_t ol = layout.ao_offsets[static_cast<std::size_t>(l)];
                int shls[4] = {i, j, k, l};
                int dims[4] = {di, dj, dk, dl};
                double* cache_ptr =
                    ensure_cache_for_shells(ip1_fn, shls, atm_buf.data(), natm, bas_buf.data(),
                                            nbas, env_buf.data(), nullptr, cache);
                const int nz = ip1_fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                                      nbas, env_buf.data(), nullptr, cache_ptr);
                if (nz == 0) continue;
                const std::size_t block = static_cast<std::size_t>(di) * dj * dk * dl;
                const double* bx = buf.data();
                const double* by = buf.data() + block;
                const double* bz = buf.data() + 2 * block;
                const bool swap_kl = (k != l);
                double gx = 0.0;
                double gy = 0.0;
                double gz = 0.0;
                std::size_t pos = 0;
                for (int32_t ll = 0; ll < dl; ++ll) {
                  const std::size_t s = static_cast<std::size_t>(ol + ll);
                  for (int32_t kk = 0; kk < dk; ++kk) {
                    const std::size_t r = static_cast<std::size_t>(ok + kk);
                    const double d_rs = density[r * nao + s];
                    const double j_rs = cotangent_j[r * nao + s];
                    const double d_sr = swap_kl ? density[s * nao + r] : 0.0;
                    const double j_sr = swap_kl ? cotangent_j[s * nao + r] : 0.0;
                    for (int32_t jj = 0; jj < dj; ++jj) {
                      const std::size_t b = static_cast<std::size_t>(oj + jj);
                      const double d_bs = density[b * nao + s];
                      const double d_sb = density[s * nao + b];
                      const double k_br = cotangent_k[b * nao + r];
                      const double k_rb = cotangent_k[r * nao + b];
                      const double d_br = swap_kl ? density[b * nao + r] : 0.0;
                      const double d_rb = swap_kl ? density[r * nao + b] : 0.0;
                      const double k_bs = swap_kl ? cotangent_k[b * nao + s] : 0.0;
                      const double k_sb = swap_kl ? cotangent_k[s * nao + b] : 0.0;
                      for (int32_t ii = 0; ii < di; ++ii) {
                        const std::size_t a = static_cast<std::size_t>(oi + ii);
                        double weight =
                            j_sym[a * nao + b] * d_rs + j_rs * d_sym[a * nao + b] +
                            cotangent_k[a * nao + r] * d_bs + k_br * density[a * nao + s] +
                            cotangent_k[r * nao + a] * d_sb + k_rb * density[s * nao + a];
                        if (swap_kl) {
                          weight += j_sym[a * nao + b] * d_sr + j_sr * d_sym[a * nao + b] +
                                    cotangent_k[a * nao + s] * d_br + k_bs * density[a * nao + r] +
                                    cotangent_k[s * nao + a] * d_rb + k_sb * density[r * nao + a];
                        }
                        gx -= bx[pos] * weight;
                        gy -= by[pos] * weight;
                        gz -= bz[pos] * weight;
                        ++pos;
                      }
                    }
                  }
                }
                loc_grad[atom_off + 0] += gx;
                loc_grad[atom_off + 1] += gy;
                loc_grad[atom_off + 2] += gz;
              }
            }
          }
        });

    for (std::size_t w = 0; w < workers; ++w) {
      for (std::size_t p = 0; p < grad_elems; ++p) {
        out_grad_positions[p] += worker_grad[w][p];
      }
    }
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// 3-center 2-electron density-fitting integrals -> (ncomp, naux, nao, nao)
// ---------------------------------------------------------------------------

int32_t phx_libcint_int3c2e(int32_t op_code, int32_t is_sph, const int32_t* atm, int32_t natm,
                            const int32_t* bas, int32_t nbas_orb, int32_t nbas_aux,
                            const double* env, int64_t env_size, int32_t num_threads, double* out,
                            int64_t out_size) {
  return guarded([&]() -> int32_t {
    if (op_code < PHX_LIBCINT_DF_3C2E || op_code > PHX_LIBCINT_DF_3C2E_IPIP2 ||
        (is_sph != 0 && is_sph != 1) || nbas_orb <= 0 || nbas_aux <= 0 || num_threads <= 0 ||
        out == nullptr) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    if (nbas_orb > std::numeric_limits<int32_t>::max() - nbas_aux) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const int32_t nbas_total = nbas_orb + nbas_aux;
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn fn = is_sph ? tbl.df_sph[op_code] : tbl.df_cart[op_code];
    if (fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas_total, nbas_total, env, env_size, is_sph, false,
                             layout, atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;

    const std::size_t nao =
        static_cast<std::size_t>(layout.ao_offsets[static_cast<std::size_t>(nbas_orb - 1)] +
                                 layout.ao_dims[static_cast<std::size_t>(nbas_orb - 1)]);
    const std::size_t naux = static_cast<std::size_t>(layout.nao) - nao;
    const int32_t ncomp = kDfComps[static_cast<std::size_t>(op_code)];

    std::size_t nao2 = 0, block3 = 0, expected = 0;
    if (!checked_mul_size(nao, nao, nao2) || !checked_mul_size(naux, nao2, block3) ||
        !checked_mul_size(static_cast<std::size_t>(ncomp), block3, expected)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    if (out_size < 0 || static_cast<std::size_t>(out_size) != expected) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    std::fill(out, out + expected, 0.0);

    const phx_cint_opt_init_fn opt_init =
        (op_code == PHX_LIBCINT_DF_3C2E) ? tbl.int3c2e_opt_init : nullptr;
    const ScopedCintOpt opt(opt_init, tbl.opt_del, atm_buf.data(), natm, bas_buf.data(), nbas_total,
                            env_buf.data());

    const bool sym_ij = (op_code == PHX_LIBCINT_DF_3C2E || op_code == PHX_LIBCINT_DF_3C2E_IP2 ||
                         op_code == PHX_LIBCINT_DF_3C2E_IPIP2);
    struct Triple {
      int32_t i;
      int32_t j;
      int32_t k;
    };
    std::vector<Triple> tasks;
    for (int32_t k = 0; k < nbas_aux; ++k) {
      for (int32_t i = 0; i < nbas_orb; ++i) {
        const int32_t j_start = sym_ij ? i : 0;
        for (int32_t j = j_start; j < nbas_orb; ++j) {
          tasks.push_back(Triple{i, j, k});
        }
      }
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, d3 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) || !checked_mul_size(d2, max_d, d3) ||
        !checked_mul_size(d3, static_cast<std::size_t>(ncomp), buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size =
        query_cache_size_3c2e(fn, atm_buf.data(), natm, bas_buf.data(), nbas_total, env_buf.data(),
                              opt.get(), nbas_orb, nbas_aux);

    run_deterministic_workers(
        tasks.size(), num_threads, [&](std::size_t, std::size_t begin, std::size_t end) {
          std::vector<double> buf(buf_elems, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const Triple& t = tasks[idx];
            const int32_t ks = nbas_orb + t.k;
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(t.i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(t.j)];
            const int32_t dk = layout.ao_dims[static_cast<std::size_t>(ks)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(t.i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(t.j)];
            const int32_t ok =
                layout.ao_offsets[static_cast<std::size_t>(ks)] - static_cast<int32_t>(nao);
            int shls[3] = {t.i, t.j, ks};
            int dims[3] = {di, dj, dk};
            double* cache_ptr =
                ensure_cache_for_shells(fn, shls, atm_buf.data(), natm, bas_buf.data(), nbas_total,
                                        env_buf.data(), opt.get(), cache);
            const int nz = fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                              nbas_total, env_buf.data(), opt.get(), cache_ptr);
            if (nz == 0) continue;
            const std::size_t block = static_cast<std::size_t>(di) * dj * dk;
            for (int32_t c = 0; c < ncomp; ++c) {
              const double* src = buf.data() + static_cast<std::size_t>(c) * block;
              double* dst = out + static_cast<std::size_t>(c) * block3;
              std::size_t pos = 0;
              for (int32_t kk = 0; kk < dk; ++kk) {
                const std::size_t aux_idx = static_cast<std::size_t>(ok + kk);
                for (int32_t jj = 0; jj < dj; ++jj) {
                  const std::size_t b = static_cast<std::size_t>(oj + jj);
                  for (int32_t ii = 0; ii < di; ++ii) {
                    const std::size_t a = static_cast<std::size_t>(oi + ii);
                    const double val = src[pos++];
                    dst[aux_idx * nao2 + a * nao + b] = val;
                    if (sym_ij && t.i != t.j) {
                      dst[aux_idx * nao2 + b * nao + a] = val;
                    }
                  }
                }
              }
            }
          }
        });
    return PHX_LIBCINT_OK;
  });
}

// ---------------------------------------------------------------------------
// 2-center 2-electron density-fitting metric -> (ncomp, naux, naux)
// ---------------------------------------------------------------------------

int32_t phx_libcint_int2c2e(int32_t op_code, int32_t is_sph, const int32_t* atm, int32_t natm,
                            const int32_t* bas, int32_t nbas_aux, const double* env,
                            int64_t env_size, int32_t num_threads, double* out, int64_t out_size) {
  return guarded([&]() -> int32_t {
    if (op_code < PHX_LIBCINT_DF_2C2E || op_code >= PHX_LIBCINT_DF_COUNT ||
        (is_sph != 0 && is_sph != 1) || nbas_aux <= 0 || num_threads <= 0 || out == nullptr) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    ensure_default_bound();
    const auto lib = snapshot_library();
    if (lib == nullptr) return PHX_LIBCINT_NOT_BOUND;
    const phx_libcint_symbol_table& tbl = lib->table;
    const phx_cint_kernel_fn fn = is_sph ? tbl.df_sph[op_code] : tbl.df_cart[op_code];
    if (fn == nullptr) return PHX_LIBCINT_SYMBOL_MISSING;

    ShellLayout layout;
    std::vector<int> atm_buf;
    std::vector<int> bas_buf;
    std::vector<double> env_buf;
    const int32_t val_status =
        validate_atm_bas_env(atm, natm, bas, nbas_aux, nbas_aux, env, env_size, is_sph, false,
                             layout, atm_buf, bas_buf, env_buf);
    if (val_status != PHX_LIBCINT_OK) return val_status;

    const int32_t ncomp = kDfComps[static_cast<std::size_t>(op_code)];
    const std::size_t naux = static_cast<std::size_t>(layout.nao);
    std::size_t naux2 = 0, expected = 0;
    if (!checked_mul_size(naux, naux, naux2) ||
        !checked_mul_size(static_cast<std::size_t>(ncomp), naux2, expected)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    if (out_size < 0 || static_cast<std::size_t>(out_size) != expected) {
      return PHX_LIBCINT_INVALID_ARGUMENT;
    }
    std::fill(out, out + expected, 0.0);

    const phx_cint_opt_init_fn opt_init =
        (op_code == PHX_LIBCINT_DF_2C2E) ? tbl.int2c2e_opt_init : nullptr;
    const ScopedCintOpt opt(opt_init, tbl.opt_del, atm_buf.data(), natm, bas_buf.data(), nbas_aux,
                            env_buf.data());
    const bool symmetric = (op_code == PHX_LIBCINT_DF_2C2E);
    struct Pair {
      int32_t i;
      int32_t j;
    };
    std::vector<Pair> pairs;
    for (int32_t i = 0; i < nbas_aux; ++i) {
      const int32_t j_start = symmetric ? i : 0;
      for (int32_t j = j_start; j < nbas_aux; ++j)
        pairs.push_back(Pair{i, j});
    }

    const std::size_t max_d = static_cast<std::size_t>(layout.max_dim);
    std::size_t d2 = 0, buf_elems = 0;
    if (!checked_mul_size(max_d, max_d, d2) ||
        !checked_mul_size(d2, static_cast<std::size_t>(ncomp), buf_elems)) {
      return PHX_LIBCINT_INDEX_RANGE_ERROR;
    }
    const std::size_t cache_size = query_cache_size_1e(
        fn, atm_buf.data(), natm, bas_buf.data(), nbas_aux, env_buf.data(), opt.get(), nbas_aux);

    run_deterministic_workers(
        pairs.size(), num_threads, [&](std::size_t, std::size_t begin, std::size_t end) {
          std::vector<double> buf(buf_elems, 0.0);
          std::vector<double> cache(cache_size, 0.0);
          for (std::size_t idx = begin; idx < end; ++idx) {
            const Pair& p = pairs[idx];
            const int32_t di = layout.ao_dims[static_cast<std::size_t>(p.i)];
            const int32_t dj = layout.ao_dims[static_cast<std::size_t>(p.j)];
            const int32_t oi = layout.ao_offsets[static_cast<std::size_t>(p.i)];
            const int32_t oj = layout.ao_offsets[static_cast<std::size_t>(p.j)];
            int shls[2] = {p.i, p.j};
            int dims[2] = {di, dj};
            double* cache_ptr =
                ensure_cache_for_shells(fn, shls, atm_buf.data(), natm, bas_buf.data(), nbas_aux,
                                        env_buf.data(), opt.get(), cache);
            const int nz = fn(buf.data(), dims, shls, atm_buf.data(), natm, bas_buf.data(),
                              nbas_aux, env_buf.data(), opt.get(), cache_ptr);
            if (nz == 0) continue;
            for (int32_t c = 0; c < ncomp; ++c) {
              const double* src = buf.data() + static_cast<std::size_t>(c) *
                                                   static_cast<std::size_t>(di) *
                                                   static_cast<std::size_t>(dj);
              double* dst = out + static_cast<std::size_t>(c) * naux2;
              for (int32_t jj = 0; jj < dj; ++jj) {
                const std::size_t col = static_cast<std::size_t>(oj + jj);
                for (int32_t ii = 0; ii < di; ++ii) {
                  const std::size_t row = static_cast<std::size_t>(oi + ii);
                  const double val = src[static_cast<std::size_t>(jj) * di + ii];
                  dst[row * naux + col] = val;
                  if (symmetric && p.i != p.j) {
                    dst[col * naux + row] = val;
                  }
                }
              }
            }
          }
        });
    return PHX_LIBCINT_OK;
  });
}

}  // extern "C"
