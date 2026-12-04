#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Layer 2 (Sparse CPU) and Layer 4 (Sparse CPU XLA FFI) module manifest.
# Included optionally by native/compute/CMakeLists.txt.

set(PHX_SPARSE_CPU_SOURCES
  src/sparse/ordering.cpp
  src/sparse/symbolic.cpp
  src/sparse/supernodal.cpp
  src/sparse/csr_ilu_trsv.cpp
  src/sparse/amg_setup.cpp
  src/sparse/sparse_capi.cpp
)

set(PHX_SPARSE_CPU_HEADERS
  include/phx_sparse_cpu.h
  src/sparse/sparse_internal.hpp
)

set(PHX_SPARSE_CPU_FFI_SOURCES
  src/ffi/sparse_cpu_ffi.cpp
)

set(PHX_SPARSE_CPU_TESTS
  test_sparse_cpu
)
