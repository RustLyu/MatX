# =========================================================
# DepMUMPS.cmake
# Fetch + build MUMPS (when MATX_ENABLE_MUMPS=ON)
# =========================================================

if(NOT MATX_ENABLE_MUMPS)
    return()
endif()

set(MATX_MUMPS_ROOT "" CACHE PATH "Existing matching sequential MUMPS installation")
if(MATX_MUMPS_ROOT)
    set(MUMPS_INSTALL_DIR "${MATX_MUMPS_ROOT}")
else()
    set(MUMPS_INSTALL_DIR "${DEPEND_LIB_OUTPUT}/mumps")
    include(FetchContent)
    FetchContent_Declare(mumps
        GIT_REPOSITORY https://github.com/scivision/mumps-superbuild.git
        GIT_TAG v5.9.0.0)
    FetchContent_GetProperties(mumps)
    if(NOT mumps_POPULATED)
        FetchContent_Populate(mumps)
    endif()
    set(MUMPS_BUILD_DIR "${CMAKE_BINARY_DIR}/mumps-build")
    execute_process(COMMAND "${CMAKE_COMMAND}" -G "${CMAKE_GENERATOR}"
        -S "${mumps_SOURCE_DIR}" -B "${MUMPS_BUILD_DIR}"
        -DCMAKE_BUILD_TYPE=Release
        -DMUMPS_parallel=OFF
        "-DBLAS_LIBRARIES=${BLAS_LIBRARIES}"
        -DMUMPS_intsize64=${MATX_ILP64}
        -DBUILD_COMPLEX16=ON
        -DBUILD_COMPLEX=ON
        "-DLAPACK_LIBRARY=${LAPACK_LIBRARIES};${BLAS_LIBRARIES}"
        -DBUILD_SHARED_LIBS=ON
        "-DCMAKE_INSTALL_PREFIX=${MUMPS_INSTALL_DIR}"
        COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_COMMAND}" --build "${MUMPS_BUILD_DIR}"
        --config Release --parallel ${BUILD_JOBS} COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${CMAKE_COMMAND}" --install "${MUMPS_BUILD_DIR}"
        --config Release COMMAND_ERROR_IS_FATAL ANY)
endif()

set(_mumps_libs
    dmumps
    zmumps
    mumps_common
    mpiseq_fortran
    mpiseq_c
    pord
)

set(mumps_lib "")
foreach(lib IN LISTS _mumps_libs)
    unset(MUMPS_${lib}_LIBRARY CACHE)
    find_library(MUMPS_${lib}_LIBRARY NAMES ${lib}
        PATHS "${MUMPS_INSTALL_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
    list(APPEND mumps_lib "${MUMPS_${lib}_LIBRARY}")
endforeach()

list(POP_FRONT mumps_lib _mumps_real)
add_library(MUMPS::MUMPS UNKNOWN IMPORTED GLOBAL)
set_target_properties(MUMPS::MUMPS PROPERTIES
    IMPORTED_LOCATION "${_mumps_real}"
    INTERFACE_INCLUDE_DIRECTORIES "${MUMPS_INSTALL_DIR}/include"
    INTERFACE_LINK_LIBRARIES "${mumps_lib}")
