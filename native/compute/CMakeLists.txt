cmake_minimum_required(VERSION 3.20)

# The distribution version in pyproject.toml is the only version source; the
# Phydrax loader requires it to equal the installed phydrax release.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" PHX_COMPUTE_VERSION_LINE
  REGEX "^version = \"[0-9]+\\.[0-9]+\\.[0-9]+\"$" LIMIT_COUNT 1)
string(REGEX REPLACE "^version = \"([0-9.]+)\"$" "\\1" PHX_COMPUTE_PROJECT_VERSION
  "${PHX_COMPUTE_VERSION_LINE}")
if(NOT PHX_COMPUTE_PROJECT_VERSION)
  message(FATAL_ERROR "native/compute/pyproject.toml must declare version = \"X.Y.Z\".")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS pyproject.toml)

project(phydrax_compute VERSION ${PHX_COMPUTE_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(PHX_COMPUTE_TOP_LEVEL ON)
else()
  set(PHX_COMPUTE_TOP_LEVEL OFF)
endif()

option(PHX_COMPUTE_BUILD_TESTS "Build the compute C++ unit tests" ${PHX_COMPUTE_TOP_LEVEL})
option(PHX_COMPUTE_WARNINGS_AS_ERRORS "Treat compute compiler warnings as errors" OFF)
option(PHX_COMPUTE_SANITIZE
  "Instrument the library and its tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PHX_COMPUTE_THREAD_SANITIZE
  "Instrument the library and its tests with ThreadSanitizer (exclusive with PHX_COMPUTE_SANITIZE)"
  OFF)
option(PHX_COMPUTE_ENABLE_XLA_FFI
  "Compile CPU XLA FFI handlers against the JAX FFI C++ headers" OFF)

find_package(Threads REQUIRED)

if(PHX_COMPUTE_ENABLE_XLA_FFI)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE PHX_COMPUTE_XLA_FFI_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  if(NOT EXISTS "${PHX_COMPUTE_XLA_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
    message(FATAL_ERROR
      "PHX_COMPUTE_ENABLE_XLA_FFI=ON but xla/ffi/api/ffi.h was not found under "
      "'${PHX_COMPUTE_XLA_FFI_INCLUDE_DIR}'.")
  endif()
endif()

# ----------------------------------------------------------------------------
# Layer 0 (Foundation): phx_compute_base
# C ABI guards, deterministic flat hash containers, process-wide worker pool,
# JAX-compatible Threefry2x32 PRNG, LP64 BLAS/LAPACK dispatch & pure-C++
# small-front fallback, library identity/FP self-test, and FFI handler table.
# ----------------------------------------------------------------------------
set(PHX_COMPUTE_BASE_SOURCES
  src/base/base_capi.cpp
  src/base/blas_dispatch.cpp
  src/base/parallel.cpp
  src/ffi/compute_ffi_table.cpp
)
set(PHX_COMPUTE_BASE_HEADERS
  include/phx_compute_base.h
  src/base/blas_dispatch.hpp
  src/base/capi_guard.hpp
  src/base/flat_hash.hpp
  src/base/parallel.hpp
  src/base/threefry.hpp
  src/ffi/compute_ffi_registry.hpp
)

# ----------------------------------------------------------------------------
# Layer 1 (Graph & TDA): phx_graph_tda  [Wave 4 hook]
# Depends only on Layer 0 (phx_compute_base_objects).
# ----------------------------------------------------------------------------
set(PHX_GRAPH_TDA_SOURCES)
set(PHX_GRAPH_TDA_HEADERS)
set(PHX_GRAPH_TDA_FFI_SOURCES)
set(PHX_GRAPH_TDA_TESTS)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_graph_tda.cmake" OPTIONAL)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_graph_tda_csr.cmake" OPTIONAL)

# ----------------------------------------------------------------------------
# Layer 2 (Sparse CPU): phx_sparse_cpu
# Supernodal/multifrontal direct solvers, orderings, AMG setup, and sparse kernels.
# Depends on Layer 0 (and Layer 1 when present).
# ----------------------------------------------------------------------------
set(PHX_SPARSE_CPU_SOURCES)
set(PHX_SPARSE_CPU_HEADERS)
set(PHX_SPARSE_CPU_FFI_SOURCES)
set(PHX_SPARSE_CPU_TESTS)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_sparse_cpu.cmake" OPTIONAL)

# ----------------------------------------------------------------------------
# Layer 3 (Domain CPU): phx_domain_cpu
# Domain-specific CPU compute kernels (BEM/H2, ML trees/clustering, crystal,
# FCI, 3-phonon RTA, quantum lattice symmetry, games/chaos/streaming parsers).
# Depends on Layers 0..2.
# ----------------------------------------------------------------------------
set(PHX_DOMAIN_CPU_SOURCES)
set(PHX_DOMAIN_CPU_HEADERS)
set(PHX_DOMAIN_CPU_FFI_SOURCES)
set(PHX_DOMAIN_CPU_TESTS)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_domain_cpu.cmake" OPTIONAL)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_domain_cpu_bem.cmake" OPTIONAL)

# ----------------------------------------------------------------------------
# Layer 4 (CPU XLA FFI): phx_compute_ffi
# Built only when PHX_COMPUTE_ENABLE_XLA_FFI=ON. Registers typed XLA FFI
# handlers into phx::compute::register_ffi_handler.
# ----------------------------------------------------------------------------
set(PHX_COMPUTE_FFI_SOURCES
  ${PHX_GRAPH_TDA_FFI_SOURCES}
  ${PHX_SPARSE_CPU_FFI_SOURCES}
  ${PHX_DOMAIN_CPU_FFI_SOURCES}
)
set(PHX_COMPUTE_FFI_HEADERS)

set(PHX_COMPUTE_SOURCES
  ${PHX_COMPUTE_BASE_SOURCES}
  ${PHX_GRAPH_TDA_SOURCES}
  ${PHX_SPARSE_CPU_SOURCES}
  ${PHX_DOMAIN_CPU_SOURCES}
  ${PHX_COMPUTE_FFI_SOURCES}
)
set(PHX_COMPUTE_HEADERS
  ${PHX_COMPUTE_BASE_HEADERS}
  ${PHX_GRAPH_TDA_HEADERS}
  ${PHX_SPARSE_CPU_HEADERS}
  ${PHX_DOMAIN_CPU_HEADERS}
  ${PHX_COMPUTE_FFI_HEADERS}
)

# Content identity of the library sources, export map, CMake fragments, and XLA
# FFI configuration; CMake re-configures when any listed file changes, so the
# recorded hash always matches the compiled artifact.
if(PHX_COMPUTE_ENABLE_XLA_FFI)
  set(_phx_compute_xla_ffi_state "ON")
else()
  set(_phx_compute_xla_ffi_state "OFF")
endif()
set(PHX_COMPUTE_HASH_INPUT "PHX_COMPUTE_ENABLE_XLA_FFI:${_phx_compute_xla_ffi_state}\n")
set(PHX_COMPUTE_METADATA_FILES
  exports.map
)
file(GLOB _phx_compute_cmake_files CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/*.cmake")
list(SORT _phx_compute_cmake_files)
list(APPEND PHX_COMPUTE_METADATA_FILES ${_phx_compute_cmake_files})
foreach(path IN LISTS PHX_COMPUTE_METADATA_FILES PHX_COMPUTE_SOURCES PHX_COMPUTE_HEADERS)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${path}" file_hash)
  string(APPEND PHX_COMPUTE_HASH_INPUT "${path}:${file_hash}\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endforeach()
string(SHA256 PHX_COMPUTE_BUILD_HASH "${PHX_COMPUTE_HASH_INPUT}")

# Deterministic IEEE-754 binary64 arithmetic: forbid FMA contraction and
# value-changing floating-point optimizations across all toolchains.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # cl.exe has no flag that forbids contraction; from 19.30 on, /fp:precise
  # contracts only when /fp:contract is also given.
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.30)
    message(FATAL_ERROR
      "phydrax-compute requires MSVC 19.30 or newer: older /fp:precise may contract a * b + c.")
  endif()
  set(PHX_COMPUTE_FP_FLAGS /fp:precise)
elseif(MSVC)
  # clang-cl: /fp:precise permits contraction, so forbid it explicitly.
  set(PHX_COMPUTE_FP_FLAGS /fp:precise /clang:-ffp-contract=off)
else()
  set(PHX_COMPUTE_FP_FLAGS -ffp-contract=off -fno-fast-math -fno-finite-math-only)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$")
    list(APPEND PHX_COMPUTE_FP_FLAGS -msse2 -mfpmath=sse)
  endif()
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND PHX_COMPUTE_FP_FLAGS -fopenmp-simd)
endif()

add_library(phx_compute_build_flags INTERFACE)
target_include_directories(phx_compute_build_flags INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(PHX_COMPUTE_ENABLE_XLA_FFI)
  target_include_directories(phx_compute_build_flags SYSTEM INTERFACE
    "${PHX_COMPUTE_XLA_FFI_INCLUDE_DIR}")
  target_compile_definitions(phx_compute_build_flags INTERFACE PHX_COMPUTE_HAS_XLA_FFI=1)
else()
  target_compile_definitions(phx_compute_build_flags INTERFACE PHX_COMPUTE_HAS_XLA_FFI=0)
endif()
target_link_libraries(phx_compute_build_flags INTERFACE Threads::Threads)
target_compile_definitions(phx_compute_build_flags INTERFACE
  PHX_COMPUTE_BUILDING
  PHX_COMPUTE_VERSION="${PROJECT_VERSION}"
  PHX_COMPUTE_BUILD_HASH="${PHX_COMPUTE_BUILD_HASH}"
  PHX_COMPUTE_FP_CONTRACT_OFF=1)
if(WIN32)
  target_compile_definitions(phx_compute_build_flags INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_compile_options(phx_compute_build_flags INTERFACE ${PHX_COMPUTE_FP_FLAGS})

if(PHX_COMPUTE_SANITIZE AND PHX_COMPUTE_THREAD_SANITIZE)
  message(FATAL_ERROR "PHX_COMPUTE_SANITIZE and PHX_COMPUTE_THREAD_SANITIZE are exclusive.")
endif()
if(PHX_COMPUTE_SANITIZE OR PHX_COMPUTE_THREAD_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "The sanitizer builds require a Clang or GCC toolchain.")
  endif()
  if(PHX_COMPUTE_THREAD_SANITIZE)
    set(PHX_COMPUTE_SANITIZER_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
  else()
    set(PHX_COMPUTE_SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all
      -fno-omit-frame-pointer)
  endif()
  target_compile_definitions(phx_compute_build_flags INTERFACE PHX_COMPUTE_SANITIZE)
  target_compile_options(phx_compute_build_flags INTERFACE ${PHX_COMPUTE_SANITIZER_FLAGS})
  target_link_options(phx_compute_build_flags INTERFACE ${PHX_COMPUTE_SANITIZER_FLAGS})
endif()

if(MSVC)
  set(PHX_COMPUTE_WARNING_FLAGS /W4)
  if(PHX_COMPUTE_WARNINGS_AS_ERRORS)
    list(APPEND PHX_COMPUTE_WARNING_FLAGS /WX)
  endif()
else()
  set(PHX_COMPUTE_WARNING_FLAGS -Wall -Wextra -Wpedantic)
  if(PHX_COMPUTE_WARNINGS_AS_ERRORS)
    list(APPEND PHX_COMPUTE_WARNING_FLAGS -Werror)
  endif()
endif()

add_library(phx_compute_base_objects OBJECT ${PHX_COMPUTE_BASE_SOURCES})
set(PHX_COMPUTE_ACTIVE_OBJECT_TARGETS phx_compute_base_objects)

# Wave 4 hook:
if(PHX_GRAPH_TDA_SOURCES)
  add_library(phx_graph_tda_objects OBJECT ${PHX_GRAPH_TDA_SOURCES})
  list(APPEND PHX_COMPUTE_ACTIVE_OBJECT_TARGETS phx_graph_tda_objects)
endif()

# Wave 5 hook:
if(PHX_SPARSE_CPU_SOURCES)
  add_library(phx_sparse_cpu_objects OBJECT ${PHX_SPARSE_CPU_SOURCES})
  list(APPEND PHX_COMPUTE_ACTIVE_OBJECT_TARGETS phx_sparse_cpu_objects)
endif()

# Wave 6 hook:
if(PHX_DOMAIN_CPU_SOURCES)
  add_library(phx_domain_cpu_objects OBJECT ${PHX_DOMAIN_CPU_SOURCES})
  list(APPEND PHX_COMPUTE_ACTIVE_OBJECT_TARGETS phx_domain_cpu_objects)
endif()

# Layer 4 (CPU XLA FFI) hook: built only when PHX_COMPUTE_ENABLE_XLA_FFI=ON.
if(PHX_COMPUTE_ENABLE_XLA_FFI AND PHX_COMPUTE_FFI_SOURCES)
  add_library(phx_compute_ffi_objects OBJECT ${PHX_COMPUTE_FFI_SOURCES})
  list(APPEND PHX_COMPUTE_ACTIVE_OBJECT_TARGETS phx_compute_ffi_objects)
endif()

set(PHX_COMPUTE_OBJECT_EXPRESSIONS)
foreach(obj_target IN LISTS PHX_COMPUTE_ACTIVE_OBJECT_TARGETS)
  set_target_properties(${obj_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${obj_target} PUBLIC phx_compute_build_flags)
  target_compile_options(${obj_target} PRIVATE ${PHX_COMPUTE_WARNING_FLAGS})
  list(APPEND PHX_COMPUTE_OBJECT_EXPRESSIONS $<TARGET_OBJECTS:${obj_target}>)
endforeach()

add_library(phydrax_compute_objects INTERFACE)
target_sources(phydrax_compute_objects INTERFACE ${PHX_COMPUTE_OBJECT_EXPRESSIONS})
target_link_libraries(phydrax_compute_objects INTERFACE phx_compute_build_flags)

add_library(phydrax_compute SHARED ${PHX_COMPUTE_OBJECT_EXPRESSIONS})
target_link_libraries(phydrax_compute PRIVATE phx_compute_build_flags)

if(UNIX AND NOT APPLE)
  target_link_options(phydrax_compute PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
    "LINKER:--exclude-libs,ALL"
    "LINKER:-z,defs"
    "LINKER:--enable-new-dtags")
  set_target_properties(phydrax_compute PROPERTIES
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
elseif(APPLE)
  target_link_options(phydrax_compute PRIVATE "LINKER:-undefined,error")
endif()

install(TARGETS phydrax_compute
  LIBRARY DESTINATION phydrax_compute
  RUNTIME DESTINATION phydrax_compute
  ARCHIVE DESTINATION phydrax_compute)

if(PHX_COMPUTE_BUILD_TESTS)
  enable_testing()
  function(phx_compute_add_test name)
    cmake_parse_arguments(ARG "" "" "OBJECTS" ${ARGN})
    if(NOT ARG_OBJECTS)
      set(ARG_OBJECTS phydrax_compute_objects)
    endif()
    add_executable(${name} tests/${name}.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(${name} PRIVATE ${ARG_OBJECTS})
    target_compile_options(${name} PRIVATE ${PHX_COMPUTE_WARNING_FLAGS})
    add_test(NAME ${name} COMMAND ${name})
    if(PHX_COMPUTE_THREAD_SANITIZE)
      set_tests_properties(${name} PROPERTIES ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1")
    endif()
  endfunction()

  # Layer 0 (Foundation) tests: linked strictly against phx_compute_base_objects.
  phx_compute_add_test(test_compute_base OBJECTS phx_compute_base_objects)

  foreach(test_name IN LISTS PHX_GRAPH_TDA_TESTS)
    phx_compute_add_test(${test_name} OBJECTS phx_graph_tda_objects phx_compute_base_objects)
  endforeach()
  foreach(test_name IN LISTS PHX_SPARSE_CPU_TESTS)
    phx_compute_add_test(${test_name} OBJECTS phx_sparse_cpu_objects phx_compute_base_objects)
  endforeach()
  foreach(test_name IN LISTS PHX_DOMAIN_CPU_TESTS)
    phx_compute_add_test(${test_name})
  endforeach()
endif()
