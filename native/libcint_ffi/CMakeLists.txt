cmake_minimum_required(VERSION 3.20)

# The distribution version in pyproject.toml is the only version source; the
# Phydrax loader requires it to equal the installed phydrax release.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" PHX_LIBCINT_VERSION_LINE
  REGEX "^version = \"[0-9]+\\.[0-9]+\\.[0-9]+\"$" LIMIT_COUNT 1)
string(REGEX REPLACE "^version = \"([0-9.]+)\"$" "\\1" PHX_LIBCINT_PROJECT_VERSION
  "${PHX_LIBCINT_VERSION_LINE}")
if(NOT PHX_LIBCINT_PROJECT_VERSION)
  message(FATAL_ERROR "native/libcint_ffi/pyproject.toml must declare version = \"X.Y.Z\".")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS pyproject.toml)

project(phydrax_libcint VERSION ${PHX_LIBCINT_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(PHX_LIBCINT_TOP_LEVEL ON)
else()
  set(PHX_LIBCINT_TOP_LEVEL OFF)
endif()

option(PHX_LIBCINT_BUILD_TESTS "Build the libcint_ffi C++ unit tests" ${PHX_LIBCINT_TOP_LEVEL})
option(PHX_LIBCINT_WARNINGS_AS_ERRORS "Treat libcint_ffi compiler warnings as errors" OFF)
option(PHX_LIBCINT_SANITIZE
  "Instrument the library and its tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PHX_LIBCINT_THREAD_SANITIZE
  "Instrument the library and its tests with ThreadSanitizer (exclusive with PHX_LIBCINT_SANITIZE)"
  OFF)
option(PHX_LIBCINT_ENABLE_XLA_FFI
  "Compile CPU XLA FFI handlers against the JAX FFI C++ headers" OFF)
set(PHX_LIBCINT_ROOT "" CACHE PATH
  "Optional prefix directory containing a preinstalled BSD-2 libcint shared library")

find_package(Threads REQUIRED)

if(PHX_LIBCINT_ENABLE_XLA_FFI)
  find_package(Python REQUIRED COMPONENTS Interpreter)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import jax.ffi; print(jax.ffi.include_dir())"
    OUTPUT_VARIABLE PHX_LIBCINT_XLA_FFI_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  if(NOT EXISTS "${PHX_LIBCINT_XLA_FFI_INCLUDE_DIR}/xla/ffi/api/ffi.h")
    message(FATAL_ERROR
      "PHX_LIBCINT_ENABLE_XLA_FFI=ON but xla/ffi/api/ffi.h was not found under "
      "'${PHX_LIBCINT_XLA_FFI_INCLUDE_DIR}'.")
  endif()
endif()

set(PHX_LIBCINT_DEFAULT_LIB_PATH "")
if(PHX_LIBCINT_ROOT)
  find_library(PHX_LIBCINT_FOUND_LIBRARY
    NAMES cint libcint
    PATHS "${PHX_LIBCINT_ROOT}/lib" "${PHX_LIBCINT_ROOT}/lib64" "${PHX_LIBCINT_ROOT}"
    NO_DEFAULT_PATH)
  if(NOT PHX_LIBCINT_FOUND_LIBRARY)
    message(FATAL_ERROR
      "PHX_LIBCINT_ROOT='${PHX_LIBCINT_ROOT}' was provided, but libcint was not found under it.")
  endif()
  set(PHX_LIBCINT_DEFAULT_LIB_PATH "${PHX_LIBCINT_FOUND_LIBRARY}")
endif()

set(PHX_LIBCINT_SOURCES
  src/libcint_ffi.cpp
)
set(PHX_LIBCINT_HEADERS
  include/phx_libcint.h
)

# Content identity of the library sources, export map, CMake fragments, and XLA
# FFI configuration; CMake re-configures when any listed file changes, so the
# recorded hash always matches the compiled artifact.
if(PHX_LIBCINT_ENABLE_XLA_FFI)
  set(_phx_libcint_xla_ffi_state "ON")
else()
  set(_phx_libcint_xla_ffi_state "OFF")
endif()
set(PHX_LIBCINT_HASH_INPUT "PHX_LIBCINT_ENABLE_XLA_FFI:${_phx_libcint_xla_ffi_state}\n")
set(PHX_LIBCINT_METADATA_FILES
  exports.map
)
file(GLOB _phx_libcint_cmake_files CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/*.cmake")
list(SORT _phx_libcint_cmake_files)
list(APPEND PHX_LIBCINT_METADATA_FILES ${_phx_libcint_cmake_files})
foreach(path IN LISTS PHX_LIBCINT_METADATA_FILES PHX_LIBCINT_SOURCES PHX_LIBCINT_HEADERS)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${path}" file_hash)
  string(APPEND PHX_LIBCINT_HASH_INPUT "${path}:${file_hash}\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endforeach()
string(SHA256 PHX_LIBCINT_BUILD_HASH "${PHX_LIBCINT_HASH_INPUT}")

# Deterministic IEEE-754 binary64 arithmetic: forbid FMA contraction and
# value-changing floating-point optimizations across all toolchains.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.30)
    message(FATAL_ERROR
      "phydrax-libcint requires MSVC 19.30 or newer: older /fp:precise may contract a * b + c.")
  endif()
  set(PHX_LIBCINT_FP_FLAGS /fp:precise)
elseif(MSVC)
  set(PHX_LIBCINT_FP_FLAGS /fp:precise /clang:-ffp-contract=off)
else()
  set(PHX_LIBCINT_FP_FLAGS -ffp-contract=off -fno-fast-math -fno-finite-math-only)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$")
    list(APPEND PHX_LIBCINT_FP_FLAGS -msse2 -mfpmath=sse)
  endif()
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND PHX_LIBCINT_FP_FLAGS -fopenmp-simd)
endif()

add_library(phx_libcint_build_flags INTERFACE)
target_include_directories(phx_libcint_build_flags INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(PHX_LIBCINT_ENABLE_XLA_FFI)
  target_include_directories(phx_libcint_build_flags SYSTEM INTERFACE
    "${PHX_LIBCINT_XLA_FFI_INCLUDE_DIR}")
  target_compile_definitions(phx_libcint_build_flags INTERFACE PHX_LIBCINT_HAS_XLA_FFI=1)
else()
  target_compile_definitions(phx_libcint_build_flags INTERFACE PHX_LIBCINT_HAS_XLA_FFI=0)
endif()
target_link_libraries(phx_libcint_build_flags INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(phx_libcint_build_flags INTERFACE
  PHX_LIBCINT_BUILDING
  PHX_LIBCINT_VERSION="${PROJECT_VERSION}"
  PHX_LIBCINT_BUILD_HASH="${PHX_LIBCINT_BUILD_HASH}"
  PHX_LIBCINT_DEFAULT_LIB_PATH="${PHX_LIBCINT_DEFAULT_LIB_PATH}"
  PHX_LIBCINT_FP_CONTRACT_OFF=1)
if(WIN32)
  target_compile_definitions(phx_libcint_build_flags INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_compile_options(phx_libcint_build_flags INTERFACE ${PHX_LIBCINT_FP_FLAGS})

if(PHX_LIBCINT_SANITIZE AND PHX_LIBCINT_THREAD_SANITIZE)
  message(FATAL_ERROR "PHX_LIBCINT_SANITIZE and PHX_LIBCINT_THREAD_SANITIZE are exclusive.")
endif()
if(PHX_LIBCINT_SANITIZE OR PHX_LIBCINT_THREAD_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "The sanitizer builds require a Clang or GCC toolchain.")
  endif()
  if(PHX_LIBCINT_THREAD_SANITIZE)
    set(PHX_LIBCINT_SANITIZER_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
  else()
    set(PHX_LIBCINT_SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all
      -fno-omit-frame-pointer)
  endif()
  target_compile_definitions(phx_libcint_build_flags INTERFACE PHX_LIBCINT_SANITIZE)
  target_compile_options(phx_libcint_build_flags INTERFACE ${PHX_LIBCINT_SANITIZER_FLAGS})
  target_link_options(phx_libcint_build_flags INTERFACE ${PHX_LIBCINT_SANITIZER_FLAGS})
endif()

if(MSVC)
  set(PHX_LIBCINT_WARNING_FLAGS /W4)
  if(PHX_LIBCINT_WARNINGS_AS_ERRORS)
    list(APPEND PHX_LIBCINT_WARNING_FLAGS /WX)
  endif()
else()
  set(PHX_LIBCINT_WARNING_FLAGS -Wall -Wextra -Wpedantic)
  if(PHX_LIBCINT_WARNINGS_AS_ERRORS)
    list(APPEND PHX_LIBCINT_WARNING_FLAGS -Werror)
  endif()
endif()

add_library(phx_libcint_objects OBJECT ${PHX_LIBCINT_SOURCES})
set_target_properties(phx_libcint_objects PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(phx_libcint_objects PUBLIC phx_libcint_build_flags)
target_compile_options(phx_libcint_objects PRIVATE ${PHX_LIBCINT_WARNING_FLAGS})

add_library(phydrax_libcint SHARED $<TARGET_OBJECTS:phx_libcint_objects>)
target_link_libraries(phydrax_libcint PRIVATE phx_libcint_build_flags)

if(UNIX AND NOT APPLE)
  target_link_options(phydrax_libcint PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
    "LINKER:--exclude-libs,ALL"
    "LINKER:-z,defs"
    "LINKER:--enable-new-dtags")
  set_target_properties(phydrax_libcint PROPERTIES
    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
elseif(APPLE)
  target_link_options(phydrax_libcint PRIVATE "LINKER:-undefined,error")
endif()

install(TARGETS phydrax_libcint
  LIBRARY DESTINATION phydrax_libcint
  RUNTIME DESTINATION phydrax_libcint
  ARCHIVE DESTINATION phydrax_libcint)

if(PHX_LIBCINT_BUILD_TESTS)
  enable_testing()
  add_executable(test_libcint_ffi tests/test_libcint_ffi.cpp)
  target_include_directories(test_libcint_ffi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_link_libraries(test_libcint_ffi PRIVATE $<TARGET_OBJECTS:phx_libcint_objects> phx_libcint_build_flags)
  target_compile_options(test_libcint_ffi PRIVATE ${PHX_LIBCINT_WARNING_FLAGS})
  add_test(NAME test_libcint_ffi COMMAND test_libcint_ffi)
  if(PHX_LIBCINT_THREAD_SANITIZE)
    set_tests_properties(test_libcint_ffi PROPERTIES ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1")
  endif()
endif()
