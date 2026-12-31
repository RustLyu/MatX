project (matx_dense_solve C)

add_library(${PROJECT_NAME}
  src/matx_control.cpp
  src/matx_optimization.cpp
  src/matx_cblas_solve_backend.c
  src/matx_cblas_stub.c
)

add_library(MatX::dense_solve ALIAS ${PROJECT_NAME})

target_link_libraries(${PROJECT_NAME}
  PUBLIC 
  MatX::types
  MatX::core
  MatX::tools
)

target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${libflame_INCLUDE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_definitions(${PROJECT_NAME}
  PUBLIC MATX_SOLVE_BUILD=1
  PRIVATE
    MATX_ENABLE_OPENBLAS=$<BOOL:${MATX_ENABLE_OPENBLAS}>
    MATX_ENABLE_LIBFLAME=$<BOOL:${MATX_ENABLE_LIBFLAME}>
)

target_compile_definitions(${PROJECT_NAME} PRIVATE MATX_ENABLE_NETLIB=$<BOOL:${MATX_ENABLE_NETLIB}>)
target_link_libraries(${PROJECT_NAME} PRIVATE MatX::LAPACK MatX::dense_blas)

target_sources(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/matx/matx_dense_solve.h>
    $<INSTALL_INTERFACE:include/matx/matx_dense_solve.h>
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(TARGETS ${PROJECT_NAME}
  EXPORT MatXConfig
)

if(MATX_ENABLE_OPENBLAS)
  target_compile_definitions(matx_dense_solve PRIVATE MATX_HAVE_MIXED_LAPACK=1)
endif()
