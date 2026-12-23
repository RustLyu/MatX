# =========================================================
# DepOpenBLAS.cmake
# Fetch + build OpenBLAS (when MATX_ENABLE_OPENBLAS=ON)
# =========================================================

function(matx_add_openblas)

    include(FetchContent)

    if(EXISTS "${DEPEND_LIB_OUTPUT}/openblas/lib/cmake/${MATX_OPENBLAS_PACKAGE}/${MATX_OPENBLAS_PACKAGE}Config.cmake")
        message(STATUS "OpenBLAS already installed, skipping build")
        return()
    endif()

    FetchContent_Declare(
        OpenBLAS
        GIT_REPOSITORY https://github.com/OpenMathLib/OpenBLAS.git
        GIT_TAG v0.3.33
    )

FetchContent_GetProperties(OpenBLAS)

if(NOT OpenBLAS_POPULATED)
    FetchContent_Populate(OpenBLAS)
endif()
set(OPENBLAS_BUILD_DIR
    ${CMAKE_BINARY_DIR}/openblas-build)

file(MAKE_DIRECTORY ${OPENBLAS_BUILD_DIR})
set(_matx_openblas_arch)
if(MATX_ARCH STREQUAL "GENERIC" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
    set(_matx_openblas_arch -DDYNAMIC_ARCH=ON)
endif()

execute_process(
    COMMAND
    ${CMAKE_COMMAND}
    -G ${CMAKE_GENERATOR}
    -S ${openblas_SOURCE_DIR}
    -B ${OPENBLAS_BUILD_DIR}
    -DBUILD_SHARED_LIBS=ON
    -DINTERFACE64=${MATX_BLAS64_FLAG}
    ${_matx_openblas_arch}
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX=${DEPEND_LIB_OUTPUT}/openblas

    RESULT_VARIABLE OPENBLAS_CONFIG_RESULT
)

if(NOT OPENBLAS_CONFIG_RESULT EQUAL 0)
    message(FATAL_ERROR "OpenBLAS configure failed")
endif()

execute_process(
    COMMAND
    ${CMAKE_COMMAND}
    --build ${OPENBLAS_BUILD_DIR}
    --parallel ${BUILD_JOBS}

    RESULT_VARIABLE OPENBLAS_BUILD_RESULT
)
execute_process(
    COMMAND ${CMAKE_COMMAND}
    --install ${OPENBLAS_BUILD_DIR}
    RESULT_VARIABLE OPENBLAS_INSTALL_RESULT
)

if(NOT OPENBLAS_INSTALL_RESULT EQUAL 0)
    message(FATAL_ERROR "OpenBLAS install failed")
endif()


endfunction()

# ---- Conditionally build OpenBLAS and make it available ----
if(MATX_ENABLE_OPENBLAS)
    matx_add_openblas()
    set(OPENBLAS_CMAKE_DIR "${DEPEND_LIB_OUTPUT}/openblas/lib/cmake/${MATX_OPENBLAS_PACKAGE}")
    set(${MATX_OPENBLAS_PACKAGE}_DIR "${OPENBLAS_CMAKE_DIR}")
    find_package(${MATX_OPENBLAS_PACKAGE} REQUIRED)

    get_target_property(OPENBLAS_LIB ${MATX_OPENBLAS_PACKAGE}::OpenBLAS IMPORTED_LOCATION_RELEASE)
    if(NOT OPENBLAS_LIB)
        get_target_property(OPENBLAS_LIB ${MATX_OPENBLAS_PACKAGE}::OpenBLAS IMPORTED_LOCATION)
    endif()

    if(WIN32)
        get_target_property(OPENBLAS_IMPLIB ${MATX_OPENBLAS_PACKAGE}::OpenBLAS IMPORTED_IMPLIB_RELEASE)
        if(NOT OPENBLAS_IMPLIB)
            get_target_property(OPENBLAS_IMPLIB ${MATX_OPENBLAS_PACKAGE}::OpenBLAS IMPORTED_IMPLIB)
        endif()
    endif()

    message(STATUS "OpenBLAS library: ${OPENBLAS_LIB}")

    set(BLAS_LIBRARIES
        ${OPENBLAS_LIB})

    set(LAPACK_LIBRARIES
        ${OPENBLAS_LIB})
    message(STATUS "BLAS_LIBRARIES library: ${BLAS_LIBRARIES}")
    message(STATUS "LAPACK_LIBRARIES library: ${LAPACK_LIBRARIES}")
endif()
