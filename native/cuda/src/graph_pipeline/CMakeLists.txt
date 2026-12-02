phx_cuda_add_component(graph_pipeline
  SOURCES
    arena_allocator.hpp
    graph_manager.hpp
    graph_manager.cpp
    graph_pipeline_ffi.cpp
  HANDLERS
    phydrax_graph_pipeline_execute)
target_include_directories(phydrax_cuda_graph_pipeline PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
