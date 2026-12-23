# One provider per build. Only this target knows the selected vendor.
add_library(matx_blas_provider INTERFACE)
add_library(matx_lapack_provider INTERFACE)
target_compile_definitions(matx_blas_provider INTERFACE
    $<BUILD_INTERFACE:MATX_ENABLE_OPENBLAS=$<BOOL:${MATX_ENABLE_OPENBLAS}>>
    $<BUILD_INTERFACE:MATX_ENABLE_BLIS=$<BOOL:${MATX_ENABLE_BLIS}>>
    $<BUILD_INTERFACE:MATX_ENABLE_NETLIB=$<BOOL:${MATX_ENABLE_NETLIB}>>)

add_library(MatX::BLAS ALIAS matx_blas_provider)
add_library(MatX::LAPACK ALIAS matx_lapack_provider)
set_target_properties(matx_blas_provider PROPERTIES EXPORT_NAME BLAS)
set_target_properties(matx_lapack_provider PROPERTIES EXPORT_NAME LAPACK)
target_link_libraries(matx_lapack_provider INTERFACE matx_blas_provider)
if(MATX_ENABLE_OPENBLAS)
  target_link_libraries(matx_blas_provider INTERFACE ${MATX_OPENBLAS_PACKAGE}::OpenBLAS)
elseif(MATX_ENABLE_BLIS)
  target_link_libraries(matx_blas_provider INTERFACE amdblis::amdblis aoclutils::aoclutils)
  target_link_libraries(matx_lapack_provider INTERFACE libflame::libflame)
else()
  include(MatXNetlib)
  target_link_libraries(matx_blas_provider INTERFACE Netlib::CBLAS${MATX_INTEGER_SIZE})
  target_link_libraries(matx_lapack_provider INTERFACE Netlib::LAPACKE${MATX_INTEGER_SIZE})
  install(FILES cmake/MatXNetlib.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/MatX)
endif()
install(TARGETS matx_blas_provider matx_lapack_provider EXPORT MatXConfig)
