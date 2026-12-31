project (matx_sparse_blas C)

add_library(${PROJECT_NAME}
  src/matx_block_sparse.cpp
  src/matx_sparse_edit.cpp
  src/matx_compressed.cpp
  src/matx_sparse_blas_backend.c
  src/matx_native.c
  src/matx_sparse_ops.cpp
  src/tools.c
)

add_library(MatX::sparse_blas ALIAS ${PROJECT_NAME})
find_package(Threads REQUIRED)
target_link_libraries(matx_sparse_blas PRIVATE Threads::Threads)

target_link_libraries(${PROJECT_NAME}
  PUBLIC 
    MatX::types
    MatX::core
    MatX::tools
)

option(MATX_SPARSE_OPENMP "Parallelize large native CSR products when OpenMP is available" ON)
set(MATX_CSR_HAS_OPENMP OFF PARENT_SCOPE)
if(MATX_SPARSE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(matx_sparse_blas PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(matx_sparse_blas PRIVATE MATX_CSR_OPENMP=1)
        set(MATX_CSR_HAS_OPENMP ON PARENT_SCOPE)
    endif()
endif()

target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_definitions(${PROJECT_NAME}
  PUBLIC MATX_COMPUTE_BUILD=1
  PRIVATE
    MATX_ENABLE_GRAPHBLAS=$<BOOL:${MATX_ENABLE_GRAPHBLAS}>
)

if(MATX_ENABLE_GRAPHBLAS)
    target_sources(${PROJECT_NAME} PRIVATE src/matx_graphblas_ref.c)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MATX_HAVE_GRAPHBLAS=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE SuiteSparse::GraphBLAS)
endif()

if(MATX_ENABLE_AOCL_SPARSE)
    target_sources(${PROJECT_NAME} PRIVATE src/matx_aocl_sparse_ref.c)
    include(MatXAOCLSparse)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MATX_HAVE_AOCL_SPARSE=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE matx_aocl_sparse)
endif()

target_sources(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/matx/matx_sparse_compute.h>
    $<INSTALL_INTERFACE:include/matx/matx_sparse_compute.h>
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(TARGETS ${PROJECT_NAME}
  EXPORT MatXConfig
)
