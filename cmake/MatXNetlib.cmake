# Only search the explicitly supplied ILP64 Netlib installation.
if(NOT MATX_NETLIB_ROOT)
  message(FATAL_ERROR "Set MATX_NETLIB_ROOT to a Netlib ILP64 prefix with CBLAS and LAPACKE")
endif()
if(TARGET Netlib::CBLAS64 AND TARGET Netlib::LAPACKE64 AND MATX_NETLIB_VERIFIED)
  return()
endif()
foreach(lib IN ITEMS blas cblas lapack lapacke)
  unset(MATX_${lib}_LIB CACHE)
  find_library(MATX_${lib}_LIB NAMES ${lib}64 ${lib}64_ ${lib}
    PATHS "${MATX_NETLIB_ROOT}/lib" "${MATX_NETLIB_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
endforeach()
foreach(api IN ITEMS CBLAS LAPACKE)
  if(NOT TARGET Netlib::${api}64)
    add_library(Netlib::${api}64 INTERFACE IMPORTED)
    set_target_properties(Netlib::${api}64 PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${MATX_NETLIB_ROOT}/include"
      INTERFACE_COMPILE_DEFINITIONS "CBLAS_INT=int64_t;LAPACK_ILP64")
    if(api STREQUAL "CBLAS")
      target_link_libraries(Netlib::CBLAS64 INTERFACE "${MATX_cblas_LIB}" "${MATX_blas_LIB}")
    else()
      target_link_libraries(Netlib::LAPACKE64 INTERFACE "${MATX_lapacke_LIB}" "${MATX_lapack_LIB}" Netlib::CBLAS64)
    endif()
  endif()
endforeach()

# Header definitions alone cannot prove the ABI of the linked binaries.
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  if(NOT MATX_NETLIB_ASSUME_ILP64)
    message(FATAL_ERROR "Cross builds need an emulator or an independently verified Netlib SDK with MATX_NETLIB_ASSUME_ILP64=ON")
  endif()
else()
  include(CheckCSourceRuns)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES "${MATX_NETLIB_ROOT}/include")
  set(CMAKE_REQUIRED_LIBRARIES "${MATX_lapacke_LIB}" "${MATX_lapack_LIB}" "${MATX_cblas_LIB}" "${MATX_blas_LIB}")
  unset(MATX_NETLIB_ABI_OK CACHE)
  check_c_source_runs([=[
    #include <stdint.h>
    #define CBLAS_INT int64_t
    #define LAPACK_ILP64
    #include <cblas.h>
    #include <lapacke.h>
    int main(void) {
      double x = 1.0;
      lapack_int pivot = -1;
      if (sizeof(pivot) != 8 || sizeof(CBLAS_INT) != 8) return 1;
      /* Negative in ILP64, one if truncated to a 32-bit dimension. */
      if (cblas_ddot(-INT64_C(4294967295), &x, 1, &x, 1) != 0.0) return 2;
      if (LAPACKE_dgetrf(LAPACK_COL_MAJOR, 1, 1, &x, 1, &pivot)) return 3;
      return pivot != 1;
    }
  ]=] MATX_NETLIB_ABI_OK)
  cmake_pop_check_state()
  if(NOT MATX_NETLIB_ABI_OK)
    message(FATAL_ERROR "Cannot run ILP64 Netlib CBLAS and LAPACKE. Check libraries and runtime search paths.")
  endif()
endif()
set(MATX_NETLIB_VERIFIED TRUE)
