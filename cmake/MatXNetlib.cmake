# Only search the explicitly supplied Netlib installation for this ABI.
if(NOT MATX_NETLIB_ROOT)
  message(FATAL_ERROR "Set MATX_NETLIB_ROOT to a matching Netlib prefix with CBLAS and LAPACKE")
endif()
if(DEFINED MatX_INTEGER_SIZE)
  set(_netlib_bits "${MatX_INTEGER_SIZE}")
else()
  set(_netlib_bits "${MATX_INTEGER_SIZE}")
endif()
set(_netlib_defs "CBLAS_INT=int${_netlib_bits}_t")
if(_netlib_bits EQUAL 64)
  list(APPEND _netlib_defs LAPACK_ILP64)
endif()
if(TARGET Netlib::CBLAS${_netlib_bits} AND TARGET Netlib::LAPACKE${_netlib_bits} AND MATX_NETLIB_VERIFIED)
  return()
endif()
foreach(lib IN ITEMS blas cblas lapack lapacke)
  unset(MATX_${lib}_LIB CACHE)
  set(_netlib_names ${lib})
  if(_netlib_bits EQUAL 64)
    list(PREPEND _netlib_names ${lib}64 ${lib}64_)
  endif()
  find_library(MATX_${lib}_LIB NAMES ${_netlib_names}
    PATHS "${MATX_NETLIB_ROOT}/lib" "${MATX_NETLIB_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
endforeach()
foreach(api IN ITEMS CBLAS LAPACKE)
  if(NOT TARGET Netlib::${api}${_netlib_bits})
    add_library(Netlib::${api}${_netlib_bits} INTERFACE IMPORTED)
    set_target_properties(Netlib::${api}${_netlib_bits} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${MATX_NETLIB_ROOT}/include"
      INTERFACE_COMPILE_DEFINITIONS "${_netlib_defs}")
    if(api STREQUAL "CBLAS")
      target_link_libraries(Netlib::CBLAS${_netlib_bits} INTERFACE "${MATX_cblas_LIB}" "${MATX_blas_LIB}")
    else()
      target_link_libraries(Netlib::LAPACKE${_netlib_bits} INTERFACE "${MATX_lapacke_LIB}" "${MATX_lapack_LIB}" Netlib::CBLAS${_netlib_bits})
    endif()
  endif()
endforeach()

# Header definitions alone cannot prove the ABI of the linked binaries.
if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
  if(NOT MATX_NETLIB_ASSUME_MATCHING_ABI AND NOT (_netlib_bits EQUAL 64 AND MATX_NETLIB_ASSUME_ILP64))
    message(FATAL_ERROR "Cross builds need an emulator or an independently verified Netlib SDK with MATX_NETLIB_ASSUME_MATCHING_ABI=ON")
  endif()
else()
  include(CheckCSourceRuns)
  include(CMakePushCheckState)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES "${MATX_NETLIB_ROOT}/include")
  set(CMAKE_REQUIRED_LIBRARIES "${MATX_lapacke_LIB}" "${MATX_lapack_LIB}" "${MATX_cblas_LIB}" "${MATX_blas_LIB}")
  unset(MATX_NETLIB_ABI_OK CACHE)
  set(CMAKE_REQUIRED_DEFINITIONS "-DMATX_PROBE_BITS=${_netlib_bits}")
  check_c_source_runs([=[
    #include <stdint.h>
    #if MATX_PROBE_BITS == 64
    #define CBLAS_INT int64_t
    #define LAPACK_ILP64
    #else
    #define CBLAS_INT int32_t
    #endif
    #include <cblas.h>
    #include <lapacke.h>
    int main(void) {
      double x = 1.0;
      lapack_int pivot[2] = {-1,-1};
      if (sizeof(*pivot) * 8 != MATX_PROBE_BITS || sizeof(CBLAS_INT) != sizeof(*pivot)) return 1;
      #if MATX_PROBE_BITS == 64
      /* Negative in ILP64, one if truncated to a 32-bit dimension. */
      if (cblas_ddot(-INT64_C(4294967295), &x, 1, &x, 1) != 0.0) return 2;
      #else
      if (cblas_ddot(1, &x, 1, &x, 1) != 1.0) return 2;
      #endif
      if (LAPACKE_dgetrf(LAPACK_COL_MAJOR, 1, 1, &x, 1, pivot)) return 3;
      return pivot[0] != 1 || pivot[1] != -1;
    }
  ]=] MATX_NETLIB_ABI_OK)
  cmake_pop_check_state()
  if(NOT MATX_NETLIB_ABI_OK)
    message(FATAL_ERROR "Cannot run matching Netlib CBLAS and LAPACKE. Check libraries and runtime search paths.")
  endif()
endif()
set(MATX_NETLIB_VERIFIED TRUE)
