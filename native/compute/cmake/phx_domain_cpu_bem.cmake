#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Layer 3 (Domain CPU — BEM 3D Galerkin & H2/BBFMM/ACA Host Assembly) manifest.
# Included optionally by native/compute/CMakeLists.txt.

list(APPEND PHX_DOMAIN_CPU_SOURCES
  src/domain/bem_galerkin3d.cpp
  src/domain/h2_host_build.cpp
)

list(APPEND PHX_DOMAIN_CPU_HEADERS
  include/phx_domain_bem.h
)

list(APPEND PHX_DOMAIN_CPU_TESTS
  test_domain_bem_h2
)
