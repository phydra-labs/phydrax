option(PHX_ENABLE_OPTIX "Enable optional OptiX ray-tracing hook in ray_trace component" OFF)
phx_cuda_add_component(ray_trace
  SOURCES
    ray_trace_ffi.cpp
    bvh_ray_kernels.cu
  HANDLERS
    phydrax_ray_trace_triangles)
if(PHX_ENABLE_OPTIX)
  find_path(PHX_OPTIX_INCLUDE_DIR optix.h REQUIRED)
  target_compile_definitions(phydrax_cuda_ray_trace PRIVATE PHX_ENABLE_OPTIX=1)
  target_include_directories(phydrax_cuda_ray_trace PRIVATE "${PHX_OPTIX_INCLUDE_DIR}")
endif()
