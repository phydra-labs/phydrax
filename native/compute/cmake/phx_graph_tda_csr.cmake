#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Wave 5B: Unified CSR/hypergraph coloring, discrete CSR graph primitives,
# structural sparsity DependencyMap store, and CPU XLA FFI shortest-path field.
list(APPEND PHX_GRAPH_TDA_SOURCES
  src/graph_tda/coloring.cpp
  src/graph_tda/csr_discrete.cpp
  src/graph_tda/structural_dep_map.cpp
)
list(APPEND PHX_GRAPH_TDA_HEADERS
  include/phx_graph_tda_csr.h
)
list(APPEND PHX_GRAPH_TDA_FFI_SOURCES
  src/ffi/graph_cpu_ffi.cpp
)
list(APPEND PHX_GRAPH_TDA_TESTS
  test_graph_tda_csr
)
