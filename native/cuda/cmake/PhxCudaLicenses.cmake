function(phx_install_cuda_licenses destination components)
  get_filename_component(repo "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../.." ABSOLUTE)
  install(FILES "${repo}/LICENSE" "${repo}/NOTICE" DESTINATION "${destination}")

  set(licenses "")
  if("amgx" IN_LIST components)
    list(APPEND licenses AMGX-BSD-3-CLAUSE.txt AMGX-NOTICES.txt)
  endif()
  if("cudss" IN_LIST components)
    # The separate MGMN adapter does not compile the Spineax-derived solver.
    list(APPEND licenses SPINEAX-MIT.txt)
  endif()
  if("quda" IN_LIST components)
    list(APPEND licenses EIGEN-MPL-2.0.txt EIGEN-SOURCE.txt QUDA-MIT.txt QUDA-TROVE-BSD-3-CLAUSE.txt)
  endif()
  # graph_pipeline, ray_trace, and cusparse_precond are first-party Phydrax components covered by LICENSE and NOTICE.
  if(licenses)
    list(TRANSFORM licenses PREPEND "${repo}/LICENSES/")
    install(FILES ${licenses} DESTINATION "${destination}/LICENSES")
  endif()
endfunction()

function(phx_install_cuest_licenses destination vendor_license)
  install(FILES "${vendor_license}" DESTINATION "${destination}" RENAME "cuEST-LICENSE.txt")
  # The pinned NVIDIA LICENSE includes third-party terms but not this notice.
  install(FILES "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../LICENSES/CUEST-NOTICE.txt"
    DESTINATION "${destination}")
endfunction()
