# =========================================================
# MatXOptions.cmake
# Build options: backend selection, feature toggles
# =========================================================

set(MATX_BACKEND "OPENBLAS" CACHE STRING "Backend: OPENBLAS | AMD_AOCL | NETLIB | AUTO")
set_property(CACHE MATX_BACKEND PROPERTY STRINGS OPENBLAS AMD_AOCL NETLIB AUTO)

set(MATX_BACKEND_REQUESTED "${MATX_BACKEND}")
if(MATX_BACKEND STREQUAL "AUTO")
    if(CPU_PLATFORM STREQUAL "AMD" AND LINUX AND NOT CMAKE_CROSSCOMPILING)
        set(MATX_BACKEND "AMD_AOCL")
    else()
        set(MATX_BACKEND "OPENBLAS")
    endif()
endif()

if(NOT MATX_BACKEND MATCHES "^(OPENBLAS|AMD_AOCL|NETLIB)$")
    message(FATAL_ERROR "Unsupported MATX_BACKEND='${MATX_BACKEND}'. Choose OPENBLAS, AMD_AOCL, NETLIB, or AUTO.")
endif()
message(STATUS "requested backend: ${MATX_BACKEND_REQUESTED}; resolved backend: ${MATX_BACKEND}")
set(MATX_ENABLE_NETLIB OFF)
if(MATX_BACKEND STREQUAL "NETLIB")
    set(MATX_ENABLE_NETLIB ON)
    set(MATX_ENABLE_OPENBLAS OFF)
    set(MATX_ENABLE_BLIS OFF)
    set(MATX_ENABLE_LIBFLAME OFF)
    set(MATX_ENABLE_AOCL_SPARSE OFF)
elseif (MATX_BACKEND STREQUAL "OPENBLAS")
    set(MATX_ENABLE_OPENBLAS ON)
    set(MATX_ENABLE_BLIS OFF)
    set(MATX_ENABLE_LIBFLAME OFF)
    set(MATX_ENABLE_AOCL_SPARSE OFF)
elseif (MATX_BACKEND STREQUAL "AMD_AOCL")
    set(MATX_ENABLE_OPENBLAS OFF)
    set(MATX_ENABLE_BLIS ON)
    set(MATX_ENABLE_LIBFLAME ON)
    set(MATX_ENABLE_AOCL_SPARSE ON)
endif()

option(MATX_ENABLE_SUITESPARSE "Enable SuiteSparse backend if found/provided" ON)
option(MATX_ENABLE_UMFPACK "Enable SuiteSparse UMFPACK sparse solver backend if found/provided" ON)
option(MATX_ENABLE_CXSPARSE "Enable SuiteSparse CXSparse sparse solver backend if found/provided" ON)
option(MATX_ENABLE_SUPERLU "Enable SuperLU sparse solver backend (auto-fetch)" ON)
option(MATX_ENABLE_MUMPS "Enable MUMPS sparse solver backend if found/provided" ON)
option(MATX_ENABLE_GRAPHBLAS "Enable GraphBlas for sparse numerical ops if found" ON)
if(MATX_ENABLE_AGMG)
    message(FATAL_ERROR "AGMG is excluded from open-source builds. Use an open-source iterative solver.")
endif()
set(MATX_ENABLE_AGMG OFF)

# Optional iterative sparse solver libraries. They are discovered only when
# explicitly enabled so the existing direct-solver build does not gain a new
# mandatory dependency.
option(MATX_ENABLE_GINKGO_HIP "Enable Ginkgo HIP executor on AMD GPUs" OFF)
option(MATX_ENABLE_GINKGO "Enable the Ginkgo iterative sparse solver backend" OFF)
option(MATX_ENABLE_PETSC "Enable the PETSc KSP iterative sparse solver backend" OFF)
option(MATX_ENABLE_HYPRE "Enable the hypre iterative sparse solver backend" OFF)
option(MATX_ENABLE_PETSC_HYPRE "Enable hypre BoomerAMG as a PETSc preconditioner (requires PETSc built with hypre)" OFF)

# Source builds are the default for the optional iterative dependencies. Set a
# corresponding option to OFF only when using an existing upstream install.
option(MATX_BUILD_GINKGO_FROM_SOURCE "Build Ginkgo from its upstream source" ON)
option(MATX_BUILD_PETSC_FROM_SOURCE "Build PETSc from its upstream source" ON)
option(MATX_BUILD_HYPRE_FROM_SOURCE "Build hypre from its upstream source" ON)

if(MATX_ENABLE_PETSC_HYPRE)
    set(MATX_ENABLE_PETSC ON)
endif()

if(NOT MATX_ENABLE_SUITESPARSE)
    if(MATX_ENABLE_UMFPACK OR MATX_ENABLE_CXSPARSE OR MATX_ENABLE_GRAPHBLAS)
        message(STATUS "Disabling UMFPACK, CXSparse, and GraphBLAS because MATX_ENABLE_SUITESPARSE=OFF")
    endif()
    set(MATX_ENABLE_UMFPACK OFF)
    set(MATX_ENABLE_CXSPARSE OFF)
    set(MATX_ENABLE_GRAPHBLAS OFF)
endif()

option(BUILD_SHARED_LIBS "Build shared library (ON) or static (OFF)" OFF)

foreach(old IN ITEMS MATX_DENSE_BLAS_BACKEND MATX_SPARSE_BLAS_BACKEND)
    if(DEFINED ${old} AND NOT "${${old}}" STREQUAL "AUTO")
        message(FATAL_ERROR "${old} is obsolete. Select exactly one MATX_BACKEND.")
    endif()
endforeach()
# One index and BLAS ABI per build. Honour the original BLAS-only setting
# for callers that have not yet adopted MATX_INTEGER_SIZE.
if(DEFINED MATX_BLAS_INTEGER_SIZE AND NOT DEFINED MATX_INTEGER_SIZE)
    set(MATX_INTEGER_SIZE "${MATX_BLAS_INTEGER_SIZE}" CACHE STRING "Index width")
endif()
set(MATX_INTEGER_SIZE 64 CACHE STRING "Index and BLAS integer width in bits")
set_property(CACHE MATX_INTEGER_SIZE PROPERTY STRINGS 32 64)
if(NOT MATX_INTEGER_SIZE MATCHES "^(32|64)$")
    message(FATAL_ERROR "MATX_INTEGER_SIZE must be 32 or 64")
endif()
if(DEFINED MATX_BLAS_INTEGER_SIZE AND NOT MATX_BLAS_INTEGER_SIZE STREQUAL MATX_INTEGER_SIZE)
    message(FATAL_ERROR "MatX and BLAS integer widths must match")
endif()
set(MATX_BLAS_INTEGER_SIZE "${MATX_INTEGER_SIZE}")
if(MATX_INTEGER_SIZE STREQUAL "64")
    set(MATX_ILP64 ON)
    set(MATX_OPENBLAS_PACKAGE OpenBLAS64)
    set(MATX_INDEX_SUFFIX i8)
    set(MATX_BLAS64_FLAG 1)
else()
    set(MATX_ILP64 OFF)
    set(MATX_OPENBLAS_PACKAGE OpenBLAS)
    set(MATX_INDEX_SUFFIX i4)
    set(MATX_BLAS64_FLAG 0)
endif()
message(STATUS "MatX integer ABI: ${MATX_INTEGER_SIZE} bits (${MATX_INDEX_SUFFIX})")
option(MATX_BUILD_TESTS "Build tests" ON)

if(MATX_ENABLE_GINKGO_HIP AND NOT MATX_ENABLE_GINKGO)
    message(FATAL_ERROR "HIP requires MATX_ENABLE_GINKGO=ON")
endif()

option(MATX_BATCH_OPENMP "Enable adaptive parallel strided GEMM" OFF)
