cmake_minimum_required(VERSION 3.20)
project(MatXConsumer LANGUAGES C CXX)
find_package(MatX CONFIG REQUIRED)
add_executable(consumer consumer.cpp)
target_link_libraries(consumer PRIVATE MatX::matx_dense_blas MatX::matx_vec_blas
  MatX::matx_sparse_blas MatX::matx_dense_solve MatX::matx_sparse_solve)
target_compile_definitions(consumer PRIVATE EXPECTED_BACKEND="${MatX_BACKEND}")

target_compile_definitions(consumer PRIVATE EXPECTED_BITS=${MatX_INTEGER_SIZE})

target_compile_definitions(consumer PRIVATE EXPECTED_SPARSE="${MatX_SPARSE_BLAS_BACKEND}")

if(MatX_BACKEND STREQUAL "OPENBLAS" AND (TARGET amdblis::amdblis OR TARGET libflame::libflame))
  message(FATAL_ERROR "OpenBLAS SDK unexpectedly imported BLIS or libFLAME")
endif()
