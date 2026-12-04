# Wave 2B (Sub-Slice 2A-5): Pure-Python Mesh, CAD, Voxel & GIS Codecs
list(APPEND PHX_CADCORE_SOURCES
  src/brep_text_codec.cpp
)
list(APPEND PHX_CADCORE_HEADERS
  include/phx_mesh_io.h
  src/brep_text_codec.hpp
)
list(APPEND PHX_MC_WAVE2_CAD_TESTS
  test_brep_text_codec
)

list(APPEND PHX_MESHCORE_SOURCES
  src/mesh_io_polyhedral.cpp
  src/mesh_io_openfoam.cpp
  src/mesh_io_gmsh.cpp
  src/mesh_io_surface.cpp
  src/mesh_io_vtk.cpp
  src/nanovdb_codec.cpp
  src/urban_gis_triangulate.cpp
  src/mesh_io_capi.cpp
)
list(APPEND PHX_MESHCORE_HEADERS
  src/mesh_io_polyhedral.hpp
  src/mesh_io_codecs.hpp
)
list(APPEND PHX_MC_WAVE2_MESH_TESTS
  test_mesh_io_codecs
  test_nanovdb_codec
)
