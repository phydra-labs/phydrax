phx_cuda_add_component(graph_pipeline
  SOURCES
    arena_allocator.hpp
    graph_manager.hpp
    graph_manager.cpp
    graph_pipeline_ffi.cpp
  HANDLERS
    phydrax_graph_pipeline_execute
    phydrax_graph_pipeline_capture_child)
target_include_directories(phydrax_cuda_graph_pipeline PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
if(UNIX AND NOT APPLE)
  target_link_libraries(phydrax_cuda_graph_pipeline PRIVATE ${CMAKE_DL_LIBS})
endif()
