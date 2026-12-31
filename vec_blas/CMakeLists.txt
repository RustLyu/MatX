project (matx_vec_blas C)

add_library(${PROJECT_NAME}
  src/matx_signal.cpp
  src/matx_phasor.cpp
  src/matx_vec_math.cpp
  src/matx_vec_blas_backend.c
  src/matx_vec_blas_ref.c
)

add_library(MatX::vec_blas ALIAS ${PROJECT_NAME})

target_link_libraries(${PROJECT_NAME}
  PUBLIC
  MatX::types
  MatX::core
  MatX::tools
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_definitions(${PROJECT_NAME}
  PUBLIC MATX_COMPUTE_BUILD=1
  PRIVATE
    MATX_ENABLE_OPENBLAS=$<BOOL:${MATX_ENABLE_OPENBLAS}>
    MATX_ENABLE_BLIS=$<BOOL:${MATX_ENABLE_BLIS}>
)

target_compile_definitions(${PROJECT_NAME} PRIVATE MATX_ENABLE_NETLIB=$<BOOL:${MATX_ENABLE_NETLIB}>)
target_link_libraries(${PROJECT_NAME} PRIVATE MatX::BLAS)

target_sources(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/matx/matx_vec_compute.h>
    $<INSTALL_INTERFACE:include/matx/matx_vec_compute.h>
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(TARGETS ${PROJECT_NAME}
  EXPORT MatXConfig
)
