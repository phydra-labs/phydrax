cmake_minimum_required(VERSION 3.20)

# The distribution version in pyproject.toml is the only version source; the
# Phydrax loader requires it to equal the installed phydrax release.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" PHX_MC_VERSION_LINE
  REGEX "^version = \"[0-9]+\\.[0-9]+\\.[0-9]+\"$" LIMIT_COUNT 1)
string(REGEX REPLACE "^version = \"([0-9.]+)\"$" "\\1" PHX_MC_PROJECT_VERSION
  "${PHX_MC_VERSION_LINE}")
if(NOT PHX_MC_PROJECT_VERSION)
  message(FATAL_ERROR "native/meshcore/pyproject.toml must declare version = \"X.Y.Z\".")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS pyproject.toml)

project(phydrax_meshcore VERSION ${PHX_MC_PROJECT_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(PHX_MC_TOP_LEVEL ON)
else()
  set(PHX_MC_TOP_LEVEL OFF)
endif()
option(PHX_MC_BUILD_TESTS "Build the meshcore C++ unit tests" ${PHX_MC_TOP_LEVEL})
option(PHX_MC_WARNINGS_AS_ERRORS "Treat meshcore compiler warnings as errors" OFF)
option(PHX_MC_SANITIZE
  "Instrument the library and its tests with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PHX_MC_THREAD_SANITIZE
  "Instrument the library and its tests with ThreadSanitizer (exclusive with PHX_MC_SANITIZE)"
  OFF)
find_package(Threads REQUIRED)

# ----------------------------------------------------------------------------
# Layer 0 (Foundation): phx_geom_base
# Exact predicates, deterministic binary64 math, interval programs, exact
# polynomial/Bernstein kernels, BVH build/query/pair-stream, and worker pool.
# Zero CAD or Meshing headers.
# ----------------------------------------------------------------------------
set(PHX_GEOM_BASE_SOURCES
  src/angle.cpp
  src/angle_capi.cpp
  src/box_tree.cpp
  src/bvh_build.cpp
  src/bvh_query.cpp
  src/bvh_query_capi.cpp
  src/core_capi.cpp
  src/crc32c.cpp
  src/deterministic_float.cpp
  src/deterministic_float_capi.cpp
  src/deterministic_solve.cpp
  src/elementary.cpp
  src/exact_basis_integral.cpp
  src/exact_kernels.cpp
  src/exact_polynomial_integral.cpp
  src/exact_polynomial_kernels.cpp
  src/exact_polynomial_verdict.cpp
  src/host_morton.cpp
  src/interval_basis_bounds.cpp
  src/interval_program.cpp
  src/interval_simplex_restrict.cpp
  src/parallel.cpp
  src/predicates.cpp
)
set(PHX_GEOM_BASE_HEADERS
  include/phx_geom_base.h
  src/angle.hpp
  src/box_tree.hpp
  src/bvh_query.hpp
  src/capi_guard.hpp
  src/deterministic_float.hpp
  src/directed_interval.hpp
  src/directed_norm.hpp
  src/dyadic.hpp
  src/elementary.hpp
  src/exact_scalar.hpp
  src/expansion.hpp
  src/filtered.hpp
  src/floating_point_mode.hpp
  src/geometry3.hpp
  src/interval_arithmetic.hpp
  src/interval_program.hpp
  src/key_map.hpp
  src/parallel.hpp
  src/predicates.hpp
  src/rounding.hpp
  src/small_trig_table.hpp
  src/spatial_sort.hpp
  src/topology_keys.hpp
  src/wide_integer.hpp
)

# ----------------------------------------------------------------------------
# Layer 1 (CAD): phx_cadcore
# CAD geometry evaluation, STEP/IGES codecs, B-Rep sessions/Booleans/healing,
# Krawczyk/subdivision root isolation, SSI, rolling-ball blends, p-curve
# recovery, and CAD fast-path batch kernels. Depends only on Layer 0.
# ----------------------------------------------------------------------------
set(PHX_CADCORE_SOURCES
  src/brep_boolean.cpp
  src/brep_session.cpp
  src/brep_session_capi.cpp
  src/brep_trim_arrange.cpp
  src/cad_advanced_capi.cpp
  src/cad_blend.cpp
  src/cad_codec_capi.cpp
  src/cad_fast_kernels.cpp
  src/cad_geometry.cpp
  src/cad_krawczyk.cpp
  src/cad_pcurve_recover.cpp
  src/cad_proximity.cpp
  src/cad_ssi.cpp
  src/cad_subdivide.cpp
  src/iges_codec.cpp
  src/step_codec.cpp
)
set(PHX_CADCORE_HEADERS
  include/phx_cadcore.h
  src/brep_boolean.hpp
  src/brep_session.hpp
  src/brep_trim_arrange.hpp
  src/cad_blend.hpp
  src/cad_bspline_eval.hpp
  src/cad_codec_parse.hpp
  src/cad_geometry.hpp
  src/cad_geometry_programs.inc
  src/cad_jet.hpp
  src/cad_krawczyk.hpp
  src/cad_math.hpp
  src/cad_pcurve_recover.hpp
  src/cad_proximity.hpp
  src/cad_ssi.hpp
  src/cad_ssi_common.hpp
  src/cad_subdivide.hpp
  src/iges_codec.hpp
  src/step_codec.hpp
)

# ----------------------------------------------------------------------------
# Layer 2 (Meshing): phx_meshcore
# Triangulations, clipping, persistent tet meshes, PLC3D recovery, metric
# adaptation, overset, boundary layers, hex-dominant, Voronoi/power diagrams,
# periodic topology, surface remeshing/repair/verification, and CAD meshing.
# Depends on Layer 0 and Layer 1.
# ----------------------------------------------------------------------------
set(PHX_MESHCORE_SOURCES
  src/arrangement.cpp
  src/cad_capi.cpp
  src/cad_cubic_shape.cpp
  src/cad_curves.cpp
  src/cad_curves_capi.cpp
  src/cad_curving.cpp
  src/cad_faces.cpp
  src/cad_mesh.cpp
  src/cad_quadratic_shape.cpp
  src/cad_refine2d.cpp
  src/cdt2d.cpp
  src/cell_map_validity.cpp
  src/clip2d.cpp
  src/clip3d.cpp
  src/conforming_voronoi.cpp
  src/delaunay2d.cpp
  src/delaunay3d.cpp
  src/feature_protection.cpp
  src/graph_partition.cpp
  src/hex_dominant.cpp
  src/hex_dominant_capi.cpp
  src/hex_topology.cpp
  src/implicit_face_proposals.cpp
  src/implicit_polygon.cpp
  src/improve3d.cpp
  src/intersections.cpp
  src/level_set.cpp
  src/local_boundary_edit.cpp
  src/mesh_capi.cpp
  src/mesh_source.cpp
  src/metric_adapt3d.cpp
  src/metric_adapt3d_capi.cpp
  src/metric_carrier.cpp
  src/metric_collapse.cpp
  src/metric_float.cpp
  src/metric_float_capi.cpp
  src/metric_goal.cpp
  src/metric_goal_capi.cpp
  src/metric_gradation.cpp
  src/metric_layer_grid.cpp
  src/metric_layer_transaction.cpp
  src/metric_relocation.cpp
  src/metric_scalar2d.cpp
  src/metric_scalar2d_proposal.cpp
  src/metric_scalar_correct.cpp
  src/metric_scalar_field.cpp
  src/metric_scalar_patch.cpp
  src/metric_scalar_relax.cpp
  src/metric_scalar_seed.cpp
  src/metric_source_capi.cpp
  src/mixed_refinement.cpp
  src/overset.cpp
  src/overset_capi.cpp
  src/periodic.cpp
  src/planar_partition.cpp
  src/plc3d.cpp
  src/polyhedral_certificates.cpp
  src/polyhedral_contacts.cpp
  src/power_diagram.cpp
  src/prism_layers.cpp
  src/prism_layers_capi.cpp
  src/quad_topology.cpp
  src/quadratic_bounds.cpp
  src/quality_capi.cpp
  src/refine3d.cpp
  src/restricted_delaunay.cpp
  src/surface_adapt.cpp
  src/surface_certify.cpp
  src/surface_envelope.cpp
  src/surface_mesh.cpp
  src/surface_repair.cpp
  src/tet_entities.cpp
  src/tet_mesh.cpp
  src/tet_mesh_capi.cpp
  src/tet_mesh_collapse.cpp
  src/tet_mesh_export.cpp
  src/tet_mesh_improvement.cpp
  src/tet_mesh_insertion.cpp
  src/tet_mesh_probe.cpp
  src/tet_mesh_refinement.cpp
  src/tet_mesh_relocation.cpp
  src/tet_mesh_relocation_capi.cpp
  src/tet_mesh_source.cpp
  src/tet_mesh_state.cpp
  src/verify_cad_fidelity.cpp
  src/verify_chart_partition.cpp
  src/verify_surface_embedding.cpp
  src/verify_volume.cpp
  src/volume_lattice.cpp
  src/welded_topology.cpp
  src/zero_set_admission.cpp
  src/zero_set_tube.cpp
)
set(PHX_MESHCORE_HEADERS
  include/phx_meshcore.h
  include/phydrax_meshcore.h
  src/boundary_policy.hpp
  src/bounded_lbfgs.hpp
  src/cad_cubic_shape.hpp
  src/cad_curve_discretization.hpp
  src/cad_curves.hpp
  src/cad_curving.hpp
  src/cad_faces.hpp
  src/cad_mesh.hpp
  src/cad_quadratic_shape.hpp
  src/cad_refine2d.hpp
  src/cad_stored_size.hpp
  src/cavity.hpp
  src/cdt2d.hpp
  src/chart_surface.hpp
  src/clip3d.hpp
  src/clip_common.hpp
  src/exact_line.hpp
  src/exact_tetrahedra_arrangement.inc
  src/facet_coverage.hpp
  src/flat_hash.hpp
  src/hex_dominant.hpp
  src/improve3d.hpp
  src/intersections.hpp
  src/link_condition.hpp
  src/local_incidence.hpp
  src/mesh.hpp
  src/mesh_source.hpp
  src/metric_adapt3d.hpp
  src/metric_box_edges.hpp
  src/metric_box_rate.hpp
  src/metric_carrier.hpp
  src/metric_collapse.hpp
  src/metric_float.hpp
  src/metric_goal.hpp
  src/metric_layer_grid.hpp
  src/metric_layer_overlap.hpp
  src/metric_relocation.hpp
  src/metric_scalar2d.hpp
  src/metric_scalar_box.hpp
  src/overset.hpp
  src/periodic.hpp
  src/plc3d.hpp
  src/prefetch.hpp
  src/prism_layers.hpp
  src/quadratic_validity_screen.hpp
  src/reference_tetrahedron_clip.inc
  src/refine3d.hpp
  src/refine_queue.hpp
  src/restricted_delaunay.hpp
  src/source_construction.hpp
  src/surface_adapt.hpp
  src/surface_certify.hpp
  src/tet_mesh.hpp
  src/tet_mesh_handle.hpp
  src/triangulation2d.hpp
  src/triangulation3d.hpp
  src/verify_cad_fidelity.hpp
  src/verify_cad_pole_chart.hpp
  src/verify_chart_partition.hpp
  src/verify_surface_embedding.hpp
  src/volume_lattice.hpp
  src/zero_set_admission.hpp
  src/zero_set_tube.hpp
)

set(PHX_MC_WAVE2_BASE_TESTS)
set(PHX_MC_WAVE2_CAD_TESTS)
set(PHX_MC_WAVE2_MESH_TESTS)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_mc_wave2_geom.cmake" OPTIONAL)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_mc_wave2_mesh.cmake" OPTIONAL)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/phx_mc_wave2_io.cmake" OPTIONAL)

set(PHX_MC_SOURCES
  ${PHX_GEOM_BASE_SOURCES}
  ${PHX_CADCORE_SOURCES}
  ${PHX_MESHCORE_SOURCES}
)
set(PHX_MC_HEADERS
  ${PHX_GEOM_BASE_HEADERS}
  ${PHX_CADCORE_HEADERS}
  ${PHX_MESHCORE_HEADERS}
)

# Content identity of the library sources; CMake re-configures when any listed
# file changes, so the recorded hash always matches the compiled sources.
set(PHX_MC_HASH_INPUT "")
foreach(path IN LISTS PHX_MC_SOURCES PHX_MC_HEADERS)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/${path}" file_hash)
  string(APPEND PHX_MC_HASH_INPUT "${path}:${file_hash}\n")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endforeach()
string(SHA256 PHX_MC_BUILD_HASH "${PHX_MC_HASH_INPUT}")

# Exact predicates require IEEE-754 binary64 semantics: no contraction of
# a * b + c into fused multiply-adds and no value-changing optimizations.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # cl.exe has no flag that forbids contraction; from 19.30 on, /fp:precise
  # contracts only when /fp:contract is also given.
  if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 19.30)
    message(FATAL_ERROR "phydrax-meshcore requires MSVC 19.30 or newer: older /fp:precise may contract a * b + c.")
  endif()
  set(PHX_MC_FP_FLAGS /fp:precise)
elseif(MSVC)
  # clang-cl: /fp:precise permits contraction, so forbid it explicitly.
  set(PHX_MC_FP_FLAGS /fp:precise /clang:-ffp-contract=off)
else()
  set(PHX_MC_FP_FLAGS -ffp-contract=off -fno-fast-math -fno-finite-math-only)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$")
    list(APPEND PHX_MC_FP_FLAGS -msse2 -mfpmath=sse)
  endif()
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND PHX_MC_FP_FLAGS -fopenmp-simd)
endif()

add_library(phx_mc_build_flags INTERFACE)
target_include_directories(phx_mc_build_flags INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(phx_mc_build_flags INTERFACE Threads::Threads)
target_compile_definitions(phx_mc_build_flags INTERFACE
  PHX_MC_BUILDING
  PHX_MC_VERSION="${PROJECT_VERSION}"
  PHX_MC_BUILD_HASH="${PHX_MC_BUILD_HASH}"
  # Every branch above forbids contraction; sources that depend on it check this.
  PHX_MC_FP_CONTRACT_OFF=1)
target_compile_options(phx_mc_build_flags INTERFACE ${PHX_MC_FP_FLAGS})

if(PHX_MC_SANITIZE AND PHX_MC_THREAD_SANITIZE)
  message(FATAL_ERROR "PHX_MC_SANITIZE and PHX_MC_THREAD_SANITIZE are exclusive.")
endif()
if(PHX_MC_SANITIZE OR PHX_MC_THREAD_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "The sanitizer builds require a Clang or GCC toolchain.")
  endif()
  # Any report aborts the test process, so CTest fails on the first finding;
  # PHX_MC_SANITIZE disables the time bounds of the performance checks.
  if(PHX_MC_THREAD_SANITIZE)
    set(PHX_MC_SANITIZER_FLAGS -fsanitize=thread -fno-omit-frame-pointer)
  else()
    set(PHX_MC_SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all
      -fno-omit-frame-pointer)
  endif()
  target_compile_definitions(phx_mc_build_flags INTERFACE PHX_MC_SANITIZE)
  target_compile_options(phx_mc_build_flags INTERFACE ${PHX_MC_SANITIZER_FLAGS})
  target_link_options(phx_mc_build_flags INTERFACE ${PHX_MC_SANITIZER_FLAGS})
endif()

if(MSVC)
  set(PHX_MC_WARNING_FLAGS /W4)
  if(PHX_MC_WARNINGS_AS_ERRORS)
    list(APPEND PHX_MC_WARNING_FLAGS /WX)
  endif()
else()
  set(PHX_MC_WARNING_FLAGS -Wall -Wextra -Wpedantic)
  if(PHX_MC_WARNINGS_AS_ERRORS)
    list(APPEND PHX_MC_WARNING_FLAGS -Werror)
  endif()
endif()

add_library(phx_geom_base_objects OBJECT ${PHX_GEOM_BASE_SOURCES})
add_library(phx_cadcore_objects OBJECT ${PHX_CADCORE_SOURCES})
add_library(phx_meshcore_objects OBJECT ${PHX_MESHCORE_SOURCES})
foreach(obj_target IN ITEMS phx_geom_base_objects phx_cadcore_objects phx_meshcore_objects)
  set_target_properties(${obj_target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(${obj_target} PUBLIC phx_mc_build_flags)
  target_compile_options(${obj_target} PRIVATE ${PHX_MC_WARNING_FLAGS})
endforeach()

add_library(phydrax_meshcore_objects INTERFACE)
target_sources(phydrax_meshcore_objects INTERFACE
  $<TARGET_OBJECTS:phx_geom_base_objects>
  $<TARGET_OBJECTS:phx_cadcore_objects>
  $<TARGET_OBJECTS:phx_meshcore_objects>)
target_link_libraries(phydrax_meshcore_objects INTERFACE phx_mc_build_flags)

add_library(phydrax_meshcore SHARED
  $<TARGET_OBJECTS:phx_geom_base_objects>
  $<TARGET_OBJECTS:phx_cadcore_objects>
  $<TARGET_OBJECTS:phx_meshcore_objects>)
target_link_libraries(phydrax_meshcore PRIVATE phx_mc_build_flags)

install(TARGETS phydrax_meshcore
  LIBRARY DESTINATION phydrax_meshcore
  RUNTIME DESTINATION phydrax_meshcore
  ARCHIVE DESTINATION phydrax_meshcore)

if(PHX_MC_BUILD_TESTS)
  enable_testing()
  function(phx_mc_add_test name)
    cmake_parse_arguments(ARG "" "" "OBJECTS" ${ARGN})
    if(NOT ARG_OBJECTS)
      set(ARG_OBJECTS phydrax_meshcore_objects)
    endif()
    add_executable(${name} tests/${name}.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_link_libraries(${name} PRIVATE ${ARG_OBJECTS})
    target_compile_options(${name} PRIVATE ${PHX_MC_WARNING_FLAGS})
    add_test(NAME ${name} COMMAND ${name})
    if(PHX_MC_THREAD_SANITIZE)
      set_tests_properties(${name} PROPERTIES ENVIRONMENT "TSAN_OPTIONS=halt_on_error=1")
    endif()
  endfunction()

  # Layer 0 (Foundation) tests: linked strictly against phx_geom_base_objects
  # (zero CAD or Meshing objects linked).
  phx_mc_add_test(test_predicates OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_exact_kernels OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_bvh_query OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_exact_polynomial_kernels OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_exact_polynomial_integral OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_exact_basis_integral OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_deterministic_float OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_deterministic_solve OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_rounding OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_directed_interval OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_geometry_length OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_angle OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_interval_program OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_interval_simplex_restrict OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_parallel OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_box_tree OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_elementary OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_wide_integer OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_host_morton OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_crc32c OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_polyhedral_locator OBJECTS phx_geom_base_objects)
  phx_mc_add_test(test_sbr_keller OBJECTS phx_geom_base_objects)

  # Layer 1 (CAD) tests: linked strictly against phx_cadcore_objects +
  # phx_geom_base_objects (zero Meshing objects linked).
  phx_mc_add_test(test_cad_geometry OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_krawczyk OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_brep_session OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_codecs OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_ssi OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_blend OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_pcurve_recover OBJECTS phx_cadcore_objects phx_geom_base_objects)
  phx_mc_add_test(test_cad_fast_kernels OBJECTS phx_cadcore_objects phx_geom_base_objects)

  # Layer 2 (Meshing & Full Stack) tests: linked against phydrax_meshcore_objects.
  phx_mc_add_test(test_cdt2d)
  phx_mc_add_test(test_delaunay2d)
  phx_mc_add_test(test_delaunay3d)
  phx_mc_add_test(test_verify_volume)
  phx_mc_add_test(test_cell_map_validity)
  phx_mc_add_test(test_welded_topology)
  phx_mc_add_test(test_polyhedral_certificates)
  phx_mc_add_test(test_overset)
  phx_mc_add_test(test_prism_layers)
  phx_mc_add_test(test_hex_dominant)
  phx_mc_add_test(test_conforming_voronoi)
  phx_mc_add_test(test_clip)
  phx_mc_add_test(test_capi_guard)
  phx_mc_add_test(test_cavity)
  phx_mc_add_test(test_facet_coverage)
  phx_mc_add_test(test_graph_partition)
  phx_mc_add_test(test_intersections)
  phx_mc_add_test(test_metric_float)
  phx_mc_add_test(test_metric_goal)
  phx_mc_add_test(test_metric_gradation)
  phx_mc_add_test(test_metric_carrier)
  phx_mc_add_test(test_metric_collapse)
  phx_mc_add_test(test_metric_relocation)
  phx_mc_add_test(test_metric_adapt3d)
  phx_mc_add_test(test_metric_scalar2d)
  phx_mc_add_test(test_metric_layer_overlap)
  phx_mc_add_test(test_implicit_face_proposals)
  phx_mc_add_test(test_plc3d)
  phx_mc_add_test(test_quadratic_bounds)
  phx_mc_add_test(test_quadratic_validity)
  phx_mc_add_test(test_tetrahedra_arrangement)
  phx_mc_add_test(test_level_set)
  phx_mc_add_test(test_mixed_refinement)
  phx_mc_add_test(test_periodic)
  phx_mc_add_test(test_power_diagram)
  phx_mc_add_test(test_restricted_delaunay)
  phx_mc_add_test(test_tet_mesh)
  phx_mc_add_test(test_tet_entities)
  phx_mc_add_test(test_tet_mesh_relocation)
  phx_mc_add_test(test_local_boundary_edits)
  phx_mc_add_test(test_improve3d)
  phx_mc_add_test(test_hex_topology)
  phx_mc_add_test(test_surface_envelope)
  phx_mc_add_test(test_surface_mesh)
  phx_mc_add_test(test_surface_certify)
  phx_mc_add_test(test_surface_repair)
  phx_mc_add_test(test_mesh_source)
  phx_mc_add_test(test_zero_set_admission)
  phx_mc_add_test(test_planar_partition)
  phx_mc_add_test(test_cad_refine2d)
  phx_mc_add_test(test_cad_curves)
  phx_mc_add_test(test_verify_chart_partition)
  phx_mc_add_test(test_verify_surface_embedding)
  phx_mc_add_test(test_verify_cad_fidelity)
  phx_mc_add_test(test_cad_mesh)
  phx_mc_add_test(test_cad_curving)
  phx_mc_add_test(test_cad_volume)

  foreach(test_name IN LISTS PHX_MC_WAVE2_BASE_TESTS)
    phx_mc_add_test(${test_name} OBJECTS phx_geom_base_objects)
  endforeach()
  foreach(test_name IN LISTS PHX_MC_WAVE2_CAD_TESTS)
    phx_mc_add_test(${test_name} OBJECTS phx_cadcore_objects phx_geom_base_objects)
  endforeach()
  foreach(test_name IN LISTS PHX_MC_WAVE2_MESH_TESTS)
    phx_mc_add_test(${test_name})
  endforeach()
endif()
