phx_cuda_add_component(ray_trace
  SOURCES
    ray_trace_ffi.cpp
    bvh_ray_kernels.cu
  HANDLERS
    phydrax_ray_trace_triangles)
target_compile_options(phydrax_cuda_ray_trace PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
