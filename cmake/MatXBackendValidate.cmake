# =========================================================
# MatXBackendValidate.cmake
# BLAS/LAPACK backend validation + install prefix setup
# =========================================================

if(MATX_BACKEND STREQUAL "AMD_AOCL" AND NOT LINUX)
    message(FATAL_ERROR "The bundled AMD_AOCL build requires Linux")
endif()
# AOCL-Sparse is independent. BLIS and libFLAME form one dense provider.
if((MATX_ENABLE_BLIS AND NOT MATX_ENABLE_LIBFLAME) OR
   (MATX_ENABLE_LIBFLAME AND NOT MATX_ENABLE_BLIS))
  message(FATAL_ERROR "BLIS and libFLAME must be enabled together")
endif()
set(BLAS_LIST "")

if (MATX_ENABLE_OPENBLAS)
    list(APPEND BLAS_LIST "OpenBLAS")
endif()

if (MATX_ENABLE_BLIS)
    list(APPEND BLAS_LIST "BLIS")
endif()

if(MATX_ENABLE_NETLIB)
    list(APPEND BLAS_LIST Netlib)
endif()
list(LENGTH BLAS_LIST BLAS_COUNT)

if (BLAS_COUNT EQUAL 0)
    message(FATAL_ERROR
        "No BLAS backend enabled. Enable one of: OpenBLAS, BLIS, Netlib.")
elseif (BLAS_COUNT GREATER 1)
    message(FATAL_ERROR
        "Multiple BLAS backends enabled (${BLAS_LIST}). Only one BLAS backend is allowed.")
endif()

if(DEFINED MATX_CONFIGURED_BACKEND AND NOT MATX_CONFIGURED_BACKEND STREQUAL MATX_BACKEND)
  message(FATAL_ERROR "Use a separate build directory for each BLAS provider")
endif()
set(MATX_CONFIGURED_BACKEND "${MATX_BACKEND}" CACHE INTERNAL "Resolved BLAS provider")
if(DEFINED MATX_CONFIGURED_WIDTH AND NOT MATX_CONFIGURED_WIDTH STREQUAL MATX_INTEGER_SIZE)
  message(FATAL_ERROR "Use a separate build directory for each integer width")
endif()
set(MATX_CONFIGURED_WIDTH "${MATX_INTEGER_SIZE}" CACHE INTERNAL "MatX integer width")
string(TOLOWER "${MATX_BACKEND}" _provider)
set(MATX_DEPS_ROOT "" CACHE PATH "Optional matching MatX dependency prefix")
if(MATX_DEPS_ROOT)
  set(DEPEND_LIB_OUTPUT "${MATX_DEPS_ROOT}")
else()
  set(DEPEND_LIB_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/deps_output_${_provider}_${MATX_INDEX_SUFFIX}")
endif()
set(AOCL_ROOT "${DEPEND_LIB_OUTPUT}/aocl_root")
