# Copyright © 2026 PHYDRA, Inc. All rights reserved.
# Wave 2A-4 (Partial-Native Meshing, Curved Location, Cut-Cell & Implicit Contouring)

list(APPEND PHX_MESHCORE_SOURCES
  src/metric_adapt2d.cpp
  src/metric_adapt2d_capi.cpp
  src/cut_clip.cpp
  src/cut_clip_capi.cpp
  src/mapped_locator.cpp
  src/mapped_locator_capi.cpp
  src/implicit_discovery.cpp
  src/implicit_discovery_capi.cpp
)
list(APPEND PHX_MESHCORE_HEADERS
  include/phx_mesh_wave2.h
  src/metric_adapt2d.hpp
  src/cut_clip.hpp
)
list(APPEND PHX_MC_WAVE2_MESH_TESTS
  test_metric_adapt2d
  test_cut_clip
  test_mapped_locator
  test_implicit_discovery
)
