# Copyright © 2026 PHYDRA, Inc. All rights reserved.
# Wave 2A Geometry / Algebraic / Spline native expansion manifest.

list(APPEND PHX_GEOM_BASE_SOURCES
  src/algebraic_cert.cpp
  src/algebraic_cert_capi.cpp
  src/exact_integer_snf.cpp
)
list(APPEND PHX_GEOM_BASE_HEADERS
  include/phx_algebraic_cert.h
  src/algebraic_cert.hpp
)
list(APPEND PHX_MC_WAVE2_BASE_TESTS
  test_algebraic_cert
  test_exact_integer_snf
)

list(APPEND PHX_CADCORE_SOURCES
  src/bspline_extract.cpp
  src/tspline_core.cpp
  src/tspline_capi.cpp
)
list(APPEND PHX_CADCORE_HEADERS
  include/phx_tspline.h
  src/bspline_extract.hpp
  src/tspline_core.hpp
)
list(APPEND PHX_MC_WAVE2_CAD_TESTS
  test_bspline_extract
  test_tspline_core
)

list(APPEND PHX_MESHCORE_SOURCES
  src/multiregion_surface.cpp
  src/multiregion_surface_capi.cpp
  src/voxel_compartments.cpp
  src/voxel_compartments_capi.cpp
)
list(APPEND PHX_MESHCORE_HEADERS
  include/phx_multiregion.h
  src/multiregion_surface.hpp
)
list(APPEND PHX_MC_WAVE2_MESH_TESTS
  test_multiregion_surface
  test_voxel_compartments
)
