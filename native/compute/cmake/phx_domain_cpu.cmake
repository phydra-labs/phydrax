# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Layer 3 (Domain CPU): Wave 6A host kernels (ML trees & clustering/kNN,
# crystallography/CSP, FCI/CASCI, 3-phonon RTA, quantum lattice symmetry,
# finite-state games, chaos diagnostics, streaming parsers, and HEP packing).

list(APPEND PHX_DOMAIN_CPU_SOURCES
  src/domain/ml_trees.cpp
  src/domain/ml_clustering.cpp
  src/domain/crystal_core.cpp
  src/domain/fci_ci.cpp
  src/domain/phonon_rta.cpp
  src/domain/lattice_symmetry.cpp
  src/domain/games_chaos_io.cpp
)

list(APPEND PHX_DOMAIN_CPU_HEADERS
  include/phx_domain_cpu.h
)

list(APPEND PHX_DOMAIN_CPU_TESTS
  test_domain_ml
  test_domain_crystal
  test_domain_quantum
  test_domain_secondary
)
