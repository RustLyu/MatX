# Loaded only by the isolated SuperLU build. Redirect its Fortran-style
# 32-bit calls before linking. Never interpose on the provider's symbols.
function(matx_attach_superlu_bridge)
    # Keep the private ABI distinct from a system SuperLU installation.
    set_target_properties(superlu PROPERTIES OUTPUT_NAME matx_superlu_${MATX_INDEX_SUFFIX})
    if(MATX_INDEX_SUFFIX STREQUAL "i4")
        # Native LP64 Fortran calls already have the correct ABI.
        return()
    endif()
    foreach(name IN ITEMS dasum dnrm2 idamax dzasum dznrm2 izamax
            dcopy dswap daxpy dgemv dgemm dtrsv dtrsm
            zcopy zswap zaxpy zgemv zgemm ztrsv ztrsm)
        target_compile_definitions(superlu PRIVATE "${name}_=matx_slu_${name}")
    endforeach()
    target_sources(superlu PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/superlu_ilp64.c")
    target_include_directories(superlu PRIVATE "${MATX_BLAS_INCLUDE}")
    target_compile_definitions(superlu PRIVATE MATX_SLU_${MATX_PROVIDER}=1)
endfunction()
cmake_language(DEFER CALL matx_attach_superlu_bridge)
