# =========================================================
# DepSuperLU.cmake
# Fetch + build SuperLU (when MATX_ENABLE_SUPERLU=ON)
# =========================================================

if(MATX_ENABLE_SUPERLU)

    include(FetchContent)
    FetchContent_Declare(
        superlu
        GIT_REPOSITORY https://github.com/xiaoyeli/superlu.git
        GIT_TAG v7.0.1
    )

    FetchContent_GetProperties(superlu)

    if(NOT superlu_POPULATED)
        FetchContent_Populate(superlu)
    endif()

    set(SUPERLU_BUILD_DIR
        ${CMAKE_BINARY_DIR}/superlu-build)

    file(MAKE_DIRECTORY
        ${SUPERLU_BUILD_DIR})

    set(MATX_SUPERLU_PREFIX "${CMAKE_BINARY_DIR}/matx-superlu-install")
    if(MATX_ENABLE_OPENBLAS)
        get_target_property(_slu_include ${MATX_OPENBLAS_PACKAGE}::OpenBLAS INTERFACE_INCLUDE_DIRECTORIES)
        set(_superlu_blas_lib "${OPENBLAS_LIB}")
        if(WIN32 AND OPENBLAS_IMPLIB)
            set(_superlu_blas_lib "${OPENBLAS_IMPLIB}")
        endif()
    elseif(MATX_ENABLE_BLIS)
        set(_slu_include "${AOCL_ROOT}/include")
        set(_superlu_blas_lib "${BLAS_LIBRARIES}")
    else()
        set(_slu_include "${MATX_NETLIB_ROOT}/include")
        if(MATX_ILP64)
            set(_superlu_blas_lib "${MATX_cblas_LIB};${MATX_blas_LIB}")
        else()
            set(_superlu_blas_lib "${MATX_blas_LIB}")
        endif()
    endif()

    execute_process(
        COMMAND
        ${CMAKE_COMMAND}
        -G "${CMAKE_GENERATOR}"
        -S ${superlu_SOURCE_DIR}
        -B ${SUPERLU_BUILD_DIR}
        -DCMAKE_BUILD_TYPE=Release
        "-DTPL_BLAS_LIBRARIES:STRING=${_superlu_blas_lib}"
        "-DCMAKE_PROJECT_SuperLU_INCLUDE=${CMAKE_CURRENT_LIST_DIR}/SuperLUBridge.cmake"
        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DMATX_BLAS_INCLUDE=${_slu_include}"
        "-DMATX_INDEX_SUFFIX=${MATX_INDEX_SUFFIX}"
        "-DMATX_PROVIDER=${MATX_BACKEND}"
        -Denable_internal_blaslib=OFF
        -Denable_single=OFF
        -Denable_complex=OFF
        -Denable_fortran=OFF
        -DCMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=ON
        -Denable_tests=OFF
        -Denable_examples=OFF
        -DBUILD_SHARED_LIBS=ON
        -DCMAKE_INSTALL_PREFIX=${MATX_SUPERLU_PREFIX}

        RESULT_VARIABLE SUPERLU_CONFIG_RESULT
    )

    if(NOT SUPERLU_CONFIG_RESULT EQUAL 0)

        message(FATAL_ERROR
            "SuperLU configure failed")

    endif()

    execute_process(

        COMMAND
        ${CMAKE_COMMAND}
        --build ${SUPERLU_BUILD_DIR}
        --config Release --parallel ${BUILD_JOBS}

        RESULT_VARIABLE SUPERLU_BUILD_RESULT
    )

    if(NOT SUPERLU_BUILD_RESULT EQUAL 0)

        message(FATAL_ERROR
            "SuperLU build failed")

    endif()

    execute_process(
        COMMAND ${CMAKE_COMMAND}
        --install "${SUPERLU_BUILD_DIR}" --config Release
        COMMAND_ERROR_IS_FATAL ANY
    )

    unset(SUPERLU_LIBRARY CACHE)
    find_library(SUPERLU_LIBRARY
        NAMES matx_superlu_${MATX_INDEX_SUFFIX}
        PATHS "${MATX_SUPERLU_PREFIX}/lib"
        NO_DEFAULT_PATH REQUIRED
    )

    add_library(MatX::SuperLU UNKNOWN IMPORTED)

    set_target_properties(MatX::SuperLU PROPERTIES
        IMPORTED_LOCATION "${SUPERLU_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES
        "${MATX_SUPERLU_PREFIX}/include"
    )

endif()
