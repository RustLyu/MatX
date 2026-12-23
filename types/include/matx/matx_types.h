#ifndef MATX_TYPES_H
#define MATX_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(MATX_BUILD_SHARED) && defined(MATX_PLATFORM_WINDOWS)
#if defined(matx_types_EXPORTS)
#define MATX_TYPES_API __declspec(dllexport)
#else
#define MATX_TYPES_API __declspec(dllimport)
#endif
#if defined(matx_core_EXPORTS)
#define MATX_CORE_API __declspec(dllexport)
#else
#define MATX_CORE_API __declspec(dllimport)
#endif
#if defined(matx_tools_EXPORTS)
#define MATX_TOOLS_API __declspec(dllexport)
#else
#define MATX_TOOLS_API __declspec(dllimport)
#endif
#if defined(matx_io_EXPORTS)
#define MATX_IO_API __declspec(dllexport)
#else
#define MATX_IO_API __declspec(dllimport)
#endif
#if defined(matx_vec_blas_EXPORTS)
#define MATX_VEC_BLAS_API __declspec(dllexport)
#else
#define MATX_VEC_BLAS_API __declspec(dllimport)
#endif
#if defined(matx_dense_blas_EXPORTS)
#define MATX_DENSE_BLAS_API __declspec(dllexport)
#else
#define MATX_DENSE_BLAS_API __declspec(dllimport)
#endif
#if defined(matx_sparse_blas_EXPORTS)
#define MATX_SPARSE_BLAS_API __declspec(dllexport)
#else
#define MATX_SPARSE_BLAS_API __declspec(dllimport)
#endif
#if defined(matx_dense_solve_EXPORTS)
#define MATX_DENSE_SOLVE_API __declspec(dllexport)
#else
#define MATX_DENSE_SOLVE_API __declspec(dllimport)
#endif
#if defined(matx_sparse_solve_EXPORTS)
#define MATX_SPARSE_SOLVE_API __declspec(dllexport)
#else
#define MATX_SPARSE_SOLVE_API __declspec(dllimport)
#endif
#else
#define MATX_TYPES_API
#define MATX_CORE_API
#define MATX_TOOLS_API
#define MATX_IO_API
#define MATX_VEC_BLAS_API
#define MATX_DENSE_BLAS_API
#define MATX_SPARSE_BLAS_API
#define MATX_DENSE_SOLVE_API
#define MATX_SPARSE_SOLVE_API
#endif

#define MATX_API MATX_TYPES_API

// ---- Version ----
#define MATX_VERSION_MAJOR 0
#define MATX_VERSION_MINOR 1
#define MATX_VERSION_PATCH 0
#include "matx/matx_integer.h"
#define HAVE_LAPACK_CONFIG_H
#if MATX_INTEGER_SIZE == 64
#define aoclsparse_ILP64
#ifndef LAPACK_ILP64
#define LAPACK_ILP64
#endif
#elif defined(LAPACK_ILP64) || defined(OPENBLAS_USE64BITINT) || defined(aoclsparse_ILP64)
#error "The selected BLAS integer ABI does not match the MatX LP64 SDK"
#endif
#define LAPACK_COMPLEX_STRUCTURE

#ifndef INT_MAX
#define INT_MAX (2147483647)
#endif
typedef enum matx_status_t {
    MATX_OK = 0,
    MATX_ERR_INVALID_ARG = 1,
    MATX_ERR_OUT_OF_MEMORY = 2,
    MATX_ERR_NOT_SUPPORTED = 3,
    MATX_ERR_INTERNAL = 4
} matx_status_t;
typedef int32_t matx_int32_t;
typedef int64_t matx_int64_t;
#if MATX_INTEGER_SIZE == 32
typedef matx_int32_t matx_int_t;
#define MATX_INT_MAX INT32_MAX
#else
typedef matx_int64_t matx_int_t;
#define MATX_INT_MAX INT64_MAX
#endif
typedef matx_int_t matx_blas_int_t;
typedef double matx_double;
typedef bool matx_bool;

#if defined(_MSC_VER)
#define MATX_ALIGNED(x) __declspec(align(x))
#elif defined(__GNUC__) || defined(__clang__)
#define MATX_ALIGNED(x) __attribute__((aligned(x)))
#else
#define MATX_ALIGNED(x)
#endif

// ---- Alloc ----
typedef void* (*matx_malloc_fn)(size_t size, void* user);
typedef void (*matx_free_fn)(void* ptr, void* user);

typedef struct matx_alloc_t
{
    matx_malloc_fn malloc_fn;
    matx_free_fn free_fn;
    void* user;
} matx_alloc_t;

// ---- Layout ----
typedef enum matx_layout_t { MATX_ROW_MAJOR = 101, MATX_COL_MAJOR = 102 } matx_layout_t;

typedef enum matx_trans_t {
    MATX_NO_TRANS = 111,
    MATX_TRANS = 112,
    MATX_CONJ_TRANS = 113
} matx_trans_t;

typedef enum matx_uplo_t { MATX_UPPER = 121, MATX_LOWER = 122 } matx_uplo_t;

typedef enum matx_diag_t { MATX_NON_UNIT_DIAG = 131, MATX_UNIT_DIAG = 132 } matx_diag_t;

typedef enum matx_side_t { MATX_LEFT = 141, MATX_RIGHT = 142 } matx_side_t;

typedef enum matx_handle_type_t {
    MATX_HANDLE_TYPE_GRB_MATRIX = 1,
    MATX_HANDLE_TYPE_GRB_VECTOR = 2,
    MATX_HANDLE_TYPE_RESERVED_3 = 3,
    MATX_HANDLE_TYPE_AOCL_MATRIX = 4
} matx_handle_type_t;

typedef void (*free_ptr_func)(void* ptr);

typedef struct matx_handle_t
{
    void* impl;
    matx_handle_type_t type;
    int8_t valid;
    free_ptr_func custom_free_func;

} matx_handle_t;

// ---- Real/complex scalar ----
typedef struct matx_complex_s_t { float real, imag; } matx_complex_s_t;
#define MATX_COMPLEX_ALIGNMENT 16
typedef struct MATX_ALIGNED(MATX_COMPLEX_ALIGNMENT) matx_complex_d_t
{
    matx_double real;
    matx_double imag;
} matx_complex_d_t;

// ---- Dense vector (double) ----
typedef struct matx_vec_d_i8_opaque_t* matx_vec_d_i8_t;

// ---- Dense vector (complex) ----
typedef struct matx_vec_z_i8_opaque_t* matx_vec_z_i8_t;

// ---- Dense matrix (double) ----
typedef struct matx_dense_d_i8_opaque_t* matx_dense_d_i8_t;
// ---- Dense matrix (complex) ----
typedef struct matx_dense_z_i8_opaque_t* matx_dense_z_i8_t;

// ---- Sparse CSC/COO (real/complex) ----
typedef struct matx_csc_d_i8_opaque_t* matx_csc_d_i8_t;
typedef struct matx_coo_d_i8_opaque_t* matx_coo_d_i8_t;
typedef struct matx_csc_z_i8_opaque_t* matx_csc_z_i8_t;
typedef struct matx_coo_z_i8_opaque_t* matx_coo_z_i8_t;

MATX_TYPES_API const char* matx_version_string(void);
#ifdef __cplusplus
}
#endif

#endif // MATX_TYPES_H
