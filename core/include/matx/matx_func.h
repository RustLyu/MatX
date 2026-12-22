#ifndef MATX_FUNC_H
#define MATX_FUNC_H

#include "matx/matx_types.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

MATX_CORE_API const char* matx_status_string(matx_status_t st);

MATX_CORE_API matx_alloc_t matx_alloc_default(void);
MATX_CORE_API matx_alloc_t matx_alloc_aligned64(void);
MATX_CORE_API void* matx_malloc(const matx_alloc_t* a, size_t size);
MATX_CORE_API void matx_free(const matx_alloc_t* a, void* ptr);

MATX_CORE_API matx_status_t matx_vec_d_i8_create(const matx_alloc_t* alloc,
                                            matx_vec_d_i8_t* out,
                                            matx_double* data,
                                            matx_int64_t n);

/**
	 * @brief Duplicate a real vector
	 * @formula out[i] := in[i],  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_d_i8_dup(const matx_alloc_t* alloc,
                                         const matx_vec_d_i8_t in,
                                         matx_vec_d_i8_t* out);

MATX_CORE_API matx_status_t matx_vec_d_i8_wrap(const matx_alloc_t* alloc,
                                          matx_vec_d_i8_t* out,
                                          matx_int64_t n,
                                          matx_int64_t stride,
                                          matx_double* data);

MATX_CORE_API void matx_vec_d_i8_destroy(const matx_alloc_t* alloc, matx_vec_d_i8_t v);

MATX_CORE_API matx_status_t matx_dense_d_i8_create(const matx_alloc_t* alloc,
                                              matx_dense_d_i8_t* out,
                                              matx_layout_t layout,
                                              matx_int64_t rows,
                                              matx_int64_t cols,
                                              matx_double* data);

/**
	 * @brief Duplicate a real dense matrix
	 * @formula out[i][j] := in[i][j],  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_dup(const matx_alloc_t* alloc,
                                           const matx_dense_d_i8_t in,
                                           matx_dense_d_i8_t* out);

MATX_CORE_API matx_status_t matx_dense_d_i8_wrap(const matx_alloc_t* alloc,
                                            matx_dense_d_i8_t* out,
                                            matx_int64_t rows,
                                            matx_int64_t cols,
                                            matx_int64_t stride,
                                            matx_layout_t layout,
                                            matx_double* data);

MATX_CORE_API void matx_dense_d_i8_destroy(const matx_alloc_t* alloc, matx_dense_d_i8_t m);

MATX_CORE_API matx_status_t matx_vec_z_i8_create(const matx_alloc_t* alloc,
                                            matx_vec_z_i8_t* out,
                                            matx_complex_d_t* data,
                                            matx_int64_t n);

/**
	 * @brief Duplicate a complex vector
	 * @formula out[i] := in[i],  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_z_i8_dup(const matx_alloc_t* alloc,
                                         const matx_vec_z_i8_t in,
                                         matx_vec_z_i8_t* out);

MATX_CORE_API matx_status_t matx_vec_z_i8_wrap(const matx_alloc_t* alloc,
                                          matx_vec_z_i8_t* out,
                                          matx_int64_t n,
                                          matx_int64_t stride,
                                          matx_complex_d_t* data);

MATX_CORE_API void matx_vec_z_i8_destroy(const matx_alloc_t* alloc, matx_vec_z_i8_t v);

MATX_CORE_API matx_status_t matx_dense_z_i8_create(const matx_alloc_t* alloc,
                                              matx_dense_z_i8_t* out,
                                              matx_layout_t layout,
                                              matx_int64_t rows,
                                              matx_int64_t cols,
                                              matx_complex_d_t* data);

/**
	 * @brief Duplicate a complex dense matrix
	 * @formula out[i][j] := in[i][j],  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_z_i8_dup(const matx_alloc_t* alloc,
                                           const matx_dense_z_i8_t in,
                                           matx_dense_z_i8_t* out);

MATX_CORE_API matx_status_t matx_dense_z_i8_wrap(const matx_alloc_t* alloc,
                                            matx_dense_z_i8_t* out,
                                            matx_int64_t rows,
                                            matx_int64_t cols,
                                            matx_int64_t stride,
                                            matx_layout_t layout,
                                            matx_complex_d_t* data);

MATX_CORE_API void matx_dense_z_i8_destroy(const matx_alloc_t* alloc, matx_dense_z_i8_t m);

MATX_CORE_API matx_status_t matx_coo_sparse_d_i8_create(const matx_alloc_t* alloc,
                                                   matx_coo_d_i8_t* out,
                                                   matx_int64_t nrows,
                                                   matx_int64_t ncols,
                                                   matx_int64_t nnz,
                                                   matx_int64_t* ap,
                                                   matx_int64_t* ai,
                                                   matx_double* ax);

/**
	 * @brief Duplicate a real COO sparse matrix
	 * @formula out.rows := in.rows; out.cols := in.cols; out.values := in.values  (copy all nnz entries)
	 */
MATX_CORE_API matx_status_t matx_coo_d_i8_dup(const matx_alloc_t* alloc,
                                         const matx_coo_d_i8_t in,
                                         matx_coo_d_i8_t* out);

MATX_CORE_API matx_status_t matx_csc_sparse_d_i8_create(const matx_alloc_t* alloc,
                                                   matx_csc_d_i8_t* out,
                                                   matx_int64_t nrows,
                                                   matx_int64_t ncols,
                                                   matx_int64_t nnz);

MATX_CORE_API matx_status_t matx_csc_sparse_d_i8_wrap(const matx_alloc_t* alloc,
                                                 matx_csc_d_i8_t* out,
                                                 matx_int64_t nrows,
                                                 matx_int64_t ncols,
                                                 matx_int64_t nnz,
                                                 const matx_int64_t* col_ptr,
                                                 const matx_int64_t* row_ind,
                                                 const matx_double* values);

MATX_CORE_API void matx_coo_sparse_d_i8_destroy(const matx_alloc_t* alloc, matx_coo_d_i8_t m);

MATX_CORE_API matx_status_t matx_coo_sparse_z_i8_create(const matx_alloc_t* alloc,
                                                   matx_coo_z_i8_t* out,
                                                   matx_int64_t nrows,
                                                   matx_int64_t ncols,
                                                   matx_int64_t nnz,
                                                   matx_int64_t* ap,
                                                   matx_int64_t* ai,
                                                   matx_complex_d_t* ax);

/**
	 * @brief Duplicate a complex COO sparse matrix
	 * @formula out.rows := in.rows; out.cols := in.cols; out.values := in.values  (copy all nnz entries)
	 */
MATX_CORE_API matx_status_t matx_coo_z_i8_dup(const matx_alloc_t* alloc,
                                         const matx_coo_z_i8_t in,
                                         matx_coo_z_i8_t* out);

MATX_CORE_API matx_status_t matx_coo_sparse_z_i8_wrap(const matx_alloc_t* alloc,
                                                 matx_coo_z_i8_t* out,
                                                 matx_int64_t nrows,
                                                 matx_int64_t ncols,
                                                 matx_int64_t nnz,
                                                 const matx_int64_t* rows,
                                                 const matx_int64_t* cols,
                                                 const matx_complex_d_t* values);

MATX_CORE_API void matx_coo_sparse_z_i8_destroy(const matx_alloc_t* alloc, matx_coo_z_i8_t m);

MATX_CORE_API matx_status_t matx_csc_sparse_z_i8_create(const matx_alloc_t* alloc,
                                                   matx_csc_z_i8_t* out,
                                                   matx_int64_t nrows,
                                                   matx_int64_t ncols,
                                                   matx_int64_t nnz);
MATX_CORE_API void matx_csc_sparse_z_i8_destroy(const matx_alloc_t* alloc, matx_csc_z_i8_t m);
MATX_CORE_API void matx_csc_sparse_d_i8_destroy(const matx_alloc_t* alloc, matx_csc_d_i8_t m);

// ---- Vector fill / init ----

/**
	 * @brief Fill a real vector with a scalar value
	 * @formula v[i] := val,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_d_i8_fill(matx_vec_d_i8_t v, matx_double val);

/**
	 * @brief Fill a complex vector with a scalar value
	 * @formula v[i] := val,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_z_i8_fill(matx_vec_z_i8_t v, matx_complex_d_t val);

/**
	 * @brief Set all elements of a real vector to zero
	 * @formula v[i] := 0,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_d_i8_zeros(matx_vec_d_i8_t v);

/**
	 * @brief Set all elements of a complex vector to zero
	 * @formula v[i] := 0 + 0i,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_z_i8_zeros(matx_vec_z_i8_t v);

/**
	 * @brief Set all elements of a real vector to one
	 * @formula v[i] := 1,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_d_i8_ones(matx_vec_d_i8_t v);

// ---- Dense matrix fill / init ----

/**
	 * @brief Fill a real dense matrix with a scalar value
	 * @formula m[i][j] := val,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_fill(matx_dense_d_i8_t m, matx_double val);

/**
	 * @brief Fill a complex dense matrix with a scalar value
	 * @formula m[i][j] := val,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_z_i8_fill(matx_dense_z_i8_t m, matx_complex_d_t val);

/**
	 * @brief Set all elements of a real dense matrix to zero
	 * @formula m[i][j] := 0,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_zeros(matx_dense_d_i8_t m);

/**
	 * @brief Set all elements of a complex dense matrix to zero
	 * @formula m[i][j] := 0 + 0i,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_z_i8_zeros(matx_dense_z_i8_t m);

/**
	 * @brief Set all elements of a real dense matrix to one
	 * @formula m[i][j] := 1,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_ones(matx_dense_d_i8_t m);

// ---- Dense matrix trace ----

/**
	 * @brief Trace of a real dense matrix (sum of diagonal elements)
	 * @formula out := sum_{i=0}^{n-1} A[i][i]
	 *          where n = min(rows, cols)
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_trace(const matx_dense_d_i8_t A, matx_double* out);

/**
	 * @brief Trace of a complex dense matrix (sum of diagonal elements)
	 * @formula out := sum_{i=0}^{n-1} A[i][i]
	 *          where n = min(rows, cols)
	 */
MATX_CORE_API matx_status_t matx_dense_z_i8_trace(const matx_dense_z_i8_t A, matx_complex_d_t* out);

// ---- Type conversion ----

/**
	 * @brief Convert a real dense matrix to complex (zero imaginary part)
	 * @formula out[i][j] := A[i][j] + 0i,  i = 0,...,rows-1; j = 0,...,cols-1
	 */
MATX_CORE_API matx_status_t matx_dense_d_i8_to_z_i8(const matx_alloc_t* alloc,
                                               const matx_dense_d_i8_t A,
                                               matx_dense_z_i8_t* out);

/**
	 * @brief Convert a real vector to complex (zero imaginary part)
	 * @formula out[i] := v[i] + 0i,  i = 0, 1, ..., n-1
	 */
MATX_CORE_API matx_status_t matx_vec_d_i8_to_z_i8(const matx_alloc_t* alloc,
                                             const matx_vec_d_i8_t v,
                                             matx_vec_z_i8_t* out);

// ---- Element-wise math: vectors ----

#define MATX_DECL_VEC_MATH(name) \
    MATX_CORE_API matx_status_t matx_vec_d_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_d_i8_t v, \
                                                matx_vec_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_vec_z_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_z_i8_t v, \
                                                matx_vec_z_i8_t* out)

MATX_DECL_VEC_MATH(exp);
MATX_DECL_VEC_MATH(log);
MATX_DECL_VEC_MATH(sqrt);
MATX_DECL_VEC_MATH(sin);
MATX_DECL_VEC_MATH(cos);
MATX_DECL_VEC_MATH(tan);
MATX_DECL_VEC_MATH(asin);
MATX_DECL_VEC_MATH(acos);
MATX_DECL_VEC_MATH(atan);
MATX_DECL_VEC_MATH(sinh);
MATX_DECL_VEC_MATH(cosh);
MATX_DECL_VEC_MATH(tanh);

#undef MATX_DECL_VEC_MATH

MATX_CORE_API matx_status_t matx_vec_d_i8_abs(const matx_alloc_t* alloc,
                                         const matx_vec_d_i8_t v,
                                         matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_abs(const matx_alloc_t* alloc,
                                         const matx_vec_z_i8_t v,
                                         matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_d_i8_pow(const matx_alloc_t* alloc,
                                         const matx_vec_d_i8_t v,
                                         matx_double exp,
                                         matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_pow(const matx_alloc_t* alloc,
                                         const matx_vec_z_i8_t v,
                                         matx_complex_d_t exp,
                                         matx_vec_z_i8_t* out);

// ---- Element-wise math: dense matrices ----

#define MATX_DECL_DENSE_MATH(name) \
    MATX_CORE_API matx_status_t matx_dense_d_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_d_i8_t A, \
                                                  matx_dense_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_dense_z_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_z_i8_t A, \
                                                  matx_dense_z_i8_t* out)

MATX_DECL_DENSE_MATH(exp);
MATX_DECL_DENSE_MATH(log);
MATX_DECL_DENSE_MATH(sqrt);
MATX_DECL_DENSE_MATH(sin);
MATX_DECL_DENSE_MATH(cos);
MATX_DECL_DENSE_MATH(tan);
MATX_DECL_DENSE_MATH(asin);
MATX_DECL_DENSE_MATH(acos);
MATX_DECL_DENSE_MATH(atan);
MATX_DECL_DENSE_MATH(sinh);
MATX_DECL_DENSE_MATH(cosh);
MATX_DECL_DENSE_MATH(tanh);

#undef MATX_DECL_DENSE_MATH

MATX_CORE_API matx_status_t matx_dense_d_i8_abs(const matx_alloc_t* alloc,
                                           const matx_dense_d_i8_t A,
                                           matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_abs(const matx_alloc_t* alloc,
                                           const matx_dense_z_i8_t A,
                                           matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_pow(const matx_alloc_t* alloc,
                                           const matx_dense_d_i8_t A,
                                           matx_double exp,
                                           matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_pow(const matx_alloc_t* alloc,
                                           const matx_dense_z_i8_t A,
                                           matx_complex_d_t exp,
                                           matx_dense_z_i8_t* out);

// ---- Vector element-wise arithmetic ----

#define MATX_DECL_VEC_ARITH(name, op_desc) \
    MATX_CORE_API matx_status_t matx_vec_d_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_d_i8_t a, \
                                                const matx_vec_d_i8_t b, \
                                                matx_vec_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_vec_z_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_z_i8_t a, \
                                                const matx_vec_z_i8_t b, \
                                                matx_vec_z_i8_t* out)

MATX_DECL_VEC_ARITH(add, C = A + B);
MATX_DECL_VEC_ARITH(sub, C = A - B);
MATX_DECL_VEC_ARITH(mul, C = A * B);
MATX_DECL_VEC_ARITH(div, C = A / B);

#undef MATX_DECL_VEC_ARITH

// ---- Dense element-wise arithmetic ----

#define MATX_DECL_DENSE_ARITH(name) \
    MATX_CORE_API matx_status_t matx_dense_d_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_d_i8_t A, \
                                                  const matx_dense_d_i8_t B, \
                                                  matx_dense_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_dense_z_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_z_i8_t A, \
                                                  const matx_dense_z_i8_t B, \
                                                  matx_dense_z_i8_t* out)

MATX_DECL_DENSE_ARITH(add);
MATX_DECL_DENSE_ARITH(sub);
MATX_DECL_DENSE_ARITH(mul);
MATX_DECL_DENSE_ARITH(div);

#undef MATX_DECL_DENSE_ARITH

// ---- In-place scalar operations ----

MATX_CORE_API matx_status_t matx_vec_d_i8_add_scalar(matx_vec_d_i8_t v, matx_double val);
MATX_CORE_API matx_status_t matx_vec_z_i8_add_scalar(matx_vec_z_i8_t v, matx_complex_d_t val);
MATX_CORE_API matx_status_t matx_vec_d_i8_mul_scalar(matx_vec_d_i8_t v, matx_double val);
MATX_CORE_API matx_status_t matx_vec_z_i8_mul_scalar(matx_vec_z_i8_t v, matx_complex_d_t val);

MATX_CORE_API matx_status_t matx_dense_d_i8_add_scalar(matx_dense_d_i8_t m, matx_double val);
MATX_CORE_API matx_status_t matx_dense_z_i8_add_scalar(matx_dense_z_i8_t m, matx_complex_d_t val);
MATX_CORE_API matx_status_t matx_dense_d_i8_mul_scalar(matx_dense_d_i8_t m, matx_double val);
MATX_CORE_API matx_status_t matx_dense_z_i8_mul_scalar(matx_dense_z_i8_t m, matx_complex_d_t val);

// ---- Diagonal matrix creation / extraction ----

MATX_CORE_API matx_status_t matx_diag_d_i8_create(const matx_alloc_t* alloc,
                                             const matx_vec_d_i8_t diag,
                                             matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_diag_z_i8_create(const matx_alloc_t* alloc,
                                             const matx_vec_z_i8_t diag,
                                             matx_dense_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_get_diag(const matx_alloc_t* alloc,
                                                const matx_dense_d_i8_t A,
                                                matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_get_diag(const matx_alloc_t* alloc,
                                                const matx_dense_z_i8_t A,
                                                matx_vec_z_i8_t* out);

// ---- Submatrix block copy ----

/**
 * @brief Extract a contiguous block from a real dense matrix (deep copy)
 * @formula out[i][j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_get_block(const matx_alloc_t* alloc,
                                                  const matx_dense_d_i8_t A,
                                                  matx_int64_t rs, matx_int64_t re,
                                                  matx_int64_t cs, matx_int64_t ce,
                                                  matx_dense_d_i8_t* out);

/**
 * @brief Extract a contiguous block from a complex dense matrix (deep copy)
 * @formula out[i][j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_get_block(const matx_alloc_t* alloc,
                                                  const matx_dense_z_i8_t A,
                                                  matx_int64_t rs, matx_int64_t re,
                                                  matx_int64_t cs, matx_int64_t ce,
                                                  matx_dense_z_i8_t* out);

/**
 * @brief Copy a block from a real dense matrix into another at a target position
 * @formula B[dr + i][dc + j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_set_block(
    const matx_dense_d_i8_t A,
    matx_int64_t rs, matx_int64_t re,
    matx_int64_t cs, matx_int64_t ce,
    matx_dense_d_i8_t B,
    matx_int64_t dr, matx_int64_t dc);

/**
 * @brief Copy a block from a complex dense matrix into another at a target position
 * @formula B[dr + i][dc + j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_set_block(
    const matx_dense_z_i8_t A,
    matx_int64_t rs, matx_int64_t re,
    matx_int64_t cs, matx_int64_t ce,
    matx_dense_z_i8_t B,
    matx_int64_t dr, matx_int64_t dc);

// ---- Submatrix zero-copy views ----

/**
 * @brief Create a zero-copy view into a contiguous sub-matrix of a real dense matrix
 * @formula out[i][j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 *          The view shares A's data. A must outlive out. Caller must destroy out.
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_slice(const matx_alloc_t* alloc,
                                               const matx_dense_d_i8_t A,
                                               matx_int64_t rs, matx_int64_t re,
                                               matx_int64_t cs, matx_int64_t ce,
                                               matx_dense_d_i8_t* out);

/**
 * @brief Create a zero-copy view into a contiguous sub-matrix of a complex dense matrix
 * @formula out[i][j] := A[rs + i][cs + j],  i = 0,...,(re-rs)-1; j = 0,...,(ce-cs)-1
 *          The view shares A's data. A must outlive out. Caller must destroy out.
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_slice(const matx_alloc_t* alloc,
                                               const matx_dense_z_i8_t A,
                                               matx_int64_t rs, matx_int64_t re,
                                               matx_int64_t cs, matx_int64_t ce,
                                               matx_dense_z_i8_t* out);

/**
 * @brief Create a zero-copy view into a sub-vector of a real vector
 * @formula out[i] := v[start + i],  i = 0,...,n-1
 *          The view shares v's data. v must outlive out. Caller must destroy out.
 */
MATX_CORE_API matx_status_t matx_vec_d_i8_slice(const matx_alloc_t* alloc,
                                             const matx_vec_d_i8_t v,
                                             matx_int64_t start,
                                             matx_int64_t n,
                                             matx_vec_d_i8_t* out);

/**
 * @brief Create a zero-copy view into a sub-vector of a complex vector
 * @formula out[i] := v[start + i],  i = 0,...,n-1
 *          The view shares v's data. v must outlive out. Caller must destroy out.
 */
MATX_CORE_API matx_status_t matx_vec_z_i8_slice(const matx_alloc_t* alloc,
                                             const matx_vec_z_i8_t v,
                                             matx_int64_t start,
                                             matx_int64_t n,
                                             matx_vec_z_i8_t* out);

// ---- Row / column extraction (deep copy) ----

/**
 * @brief Extract a row from a real dense matrix as a vector (deep copy)
 * @formula out[j] := A[row][j],  j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_get_row(const matx_alloc_t* alloc,
                                                 const matx_dense_d_i8_t A,
                                                 matx_int64_t row,
                                                 matx_vec_d_i8_t* out);

/**
 * @brief Extract a row from a complex dense matrix as a vector (deep copy)
 * @formula out[j] := A[row][j],  j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_get_row(const matx_alloc_t* alloc,
                                                 const matx_dense_z_i8_t A,
                                                 matx_int64_t row,
                                                 matx_vec_z_i8_t* out);

/**
 * @brief Extract a column from a real dense matrix as a vector (deep copy)
 * @formula out[i] := A[i][col],  i = 0,...,nrows-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_get_col(const matx_alloc_t* alloc,
                                                 const matx_dense_d_i8_t A,
                                                 matx_int64_t col,
                                                 matx_vec_d_i8_t* out);

/**
 * @brief Extract a column from a complex dense matrix as a vector (deep copy)
 * @formula out[i] := A[i][col],  i = 0,...,nrows-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_get_col(const matx_alloc_t* alloc,
                                                 const matx_dense_z_i8_t A,
                                                 matx_int64_t col,
                                                 matx_vec_z_i8_t* out);

// ---- Row / column assignment (deep copy from vector) ----

/**
 * @brief Set a row of a real dense matrix from a vector
 * @formula A[row][j] := v[j],  j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_set_row(matx_dense_d_i8_t A,
                                                 matx_int64_t row,
                                                 const matx_vec_d_i8_t v);

/**
 * @brief Set a row of a complex dense matrix from a vector
 * @formula A[row][j] := v[j],  j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_set_row(matx_dense_z_i8_t A,
                                                 matx_int64_t row,
                                                 const matx_vec_z_i8_t v);

/**
 * @brief Set a column of a real dense matrix from a vector
 * @formula A[i][col] := v[i],  i = 0,...,nrows-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_set_col(matx_dense_d_i8_t A,
                                                 matx_int64_t col,
                                                 const matx_vec_d_i8_t v);

/**
 * @brief Set a column of a complex dense matrix from a vector
 * @formula A[i][col] := v[i],  i = 0,...,nrows-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_set_col(matx_dense_z_i8_t A,
                                                 matx_int64_t col,
                                                 const matx_vec_z_i8_t v);

// ---- Multiple row / column extraction (deep copy) ----

/**
 * @brief Extract a range of rows from a real dense matrix (deep copy)
 * @formula out[i][j] := A[rs + i][j],  i = 0,...,(re-rs)-1; j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_get_rows(const matx_alloc_t* alloc,
                                                  const matx_dense_d_i8_t A,
                                                  matx_int64_t rs, matx_int64_t re,
                                                  matx_dense_d_i8_t* out);

/**
 * @brief Extract a range of rows from a complex dense matrix (deep copy)
 * @formula out[i][j] := A[rs + i][j],  i = 0,...,(re-rs)-1; j = 0,...,ncols-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_get_rows(const matx_alloc_t* alloc,
                                                  const matx_dense_z_i8_t A,
                                                  matx_int64_t rs, matx_int64_t re,
                                                  matx_dense_z_i8_t* out);

/**
 * @brief Extract a range of columns from a real dense matrix (deep copy)
 * @formula out[i][j] := A[i][cs + j],  i = 0,...,nrows-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_get_cols(const matx_alloc_t* alloc,
                                                  const matx_dense_d_i8_t A,
                                                  matx_int64_t cs, matx_int64_t ce,
                                                  matx_dense_d_i8_t* out);

/**
 * @brief Extract a range of columns from a complex dense matrix (deep copy)
 * @formula out[i][j] := A[i][cs + j],  i = 0,...,nrows-1; j = 0,...,(ce-cs)-1
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_get_cols(const matx_alloc_t* alloc,
                                                  const matx_dense_z_i8_t A,
                                                  matx_int64_t cs, matx_int64_t ce,
                                                  matx_dense_z_i8_t* out);

// ---- Triangular extraction (deep copy) ----

/**
 * @brief Extract the lower triangle of a real dense matrix (deep copy, k=0)
 * @formula out[i][j] := A[i][j] if i >= j else 0
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_tril(const matx_alloc_t* alloc,
                                              const matx_dense_d_i8_t A,
                                              matx_dense_d_i8_t* out);

/**
 * @brief Extract the lower triangle of a complex dense matrix (deep copy, k=0)
 * @formula out[i][j] := A[i][j] if i >= j else 0
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_tril(const matx_alloc_t* alloc,
                                              const matx_dense_z_i8_t A,
                                              matx_dense_z_i8_t* out);

/**
 * @brief Extract the upper triangle of a real dense matrix (deep copy, k=0)
 * @formula out[i][j] := A[i][j] if i <= j else 0
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_triu(const matx_alloc_t* alloc,
                                              const matx_dense_d_i8_t A,
                                              matx_dense_d_i8_t* out);

/**
 * @brief Extract the upper triangle of a complex dense matrix (deep copy, k=0)
 * @formula out[i][j] := A[i][j] if i <= j else 0
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_triu(const matx_alloc_t* alloc,
                                              const matx_dense_z_i8_t A,
                                              matx_dense_z_i8_t* out);

// ---- Cumulative sum ----

MATX_CORE_API matx_status_t matx_vec_d_i8_cumsum(const matx_alloc_t* alloc,
                                            const matx_vec_d_i8_t v,
                                            matx_vec_d_i8_t* out);

// ---- Random number generation ----

MATX_CORE_API matx_status_t matx_vec_d_i8_rand_uniform(matx_vec_d_i8_t v,
                                                  matx_double low,
                                                  matx_double high,
                                                  unsigned int seed);
MATX_CORE_API matx_status_t matx_dense_d_i8_rand_uniform(matx_dense_d_i8_t m,
                                                    matx_double low,
                                                    matx_double high,
                                                    unsigned int seed);
MATX_CORE_API matx_status_t matx_vec_d_i8_rand_normal(matx_vec_d_i8_t v,
                                                 matx_double mean,
                                                 matx_double stddev,
                                                 unsigned int seed);

/**
 * @brief Fill a real dense matrix with normally distributed random values
 * @formula m[i][j] ~ N(mean, stddev^2)
 */
MATX_CORE_API matx_status_t matx_dense_d_i8_rand_normal(matx_dense_d_i8_t m,
                                                    matx_double mean,
                                                    matx_double stddev,
                                                    unsigned int seed);

/**
 * @brief Fill a complex dense matrix with normally distributed random values
 * @formula m[i][j].real ~ N(mean_re, stddev^2), m[i][j].imag ~ N(mean_im, stddev^2)
 */
MATX_CORE_API matx_status_t matx_dense_z_i8_rand_normal(matx_dense_z_i8_t m,
                                                    matx_double mean_re,
                                                    matx_double mean_im,
                                                    matx_double stddev,
                                                    unsigned int seed);

// ---- Element-wise comparisons ----

#define MATX_DECL_VEC_COMPARE(name) \
    MATX_CORE_API matx_status_t matx_vec_d_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_d_i8_t a, \
                                                const matx_vec_d_i8_t b, \
                                                matx_vec_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_vec_z_i8_##name(const matx_alloc_t* alloc, \
                                                const matx_vec_z_i8_t a, \
                                                const matx_vec_z_i8_t b, \
                                                matx_vec_d_i8_t* out)

MATX_DECL_VEC_COMPARE(eq);
MATX_DECL_VEC_COMPARE(ne);
MATX_DECL_VEC_COMPARE(lt);
MATX_DECL_VEC_COMPARE(le);
MATX_DECL_VEC_COMPARE(gt);
MATX_DECL_VEC_COMPARE(ge);

#undef MATX_DECL_VEC_COMPARE

#define MATX_DECL_DENSE_COMPARE(name) \
    MATX_CORE_API matx_status_t matx_dense_d_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_d_i8_t A, \
                                                  const matx_dense_d_i8_t B, \
                                                  matx_dense_d_i8_t* out); \
    MATX_CORE_API matx_status_t matx_dense_z_i8_##name(const matx_alloc_t* alloc, \
                                                  const matx_dense_z_i8_t A, \
                                                  const matx_dense_z_i8_t B, \
                                                  matx_dense_d_i8_t* out)

MATX_DECL_DENSE_COMPARE(eq);
MATX_DECL_DENSE_COMPARE(ne);
MATX_DECL_DENSE_COMPARE(lt);
MATX_DECL_DENSE_COMPARE(le);
MATX_DECL_DENSE_COMPARE(gt);
MATX_DECL_DENSE_COMPARE(ge);

#undef MATX_DECL_DENSE_COMPARE

// ---- Element-wise min/max/clip ----

MATX_CORE_API matx_status_t matx_vec_d_i8_min(const matx_alloc_t* alloc,
                                         const matx_vec_d_i8_t a,
                                         const matx_vec_d_i8_t b,
                                         matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_min(const matx_alloc_t* alloc,
                                         const matx_vec_z_i8_t a,
                                         const matx_vec_z_i8_t b,
                                         matx_vec_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_min(const matx_alloc_t* alloc,
                                           const matx_dense_d_i8_t A,
                                           const matx_dense_d_i8_t B,
                                           matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_min(const matx_alloc_t* alloc,
                                           const matx_dense_z_i8_t A,
                                           const matx_dense_z_i8_t B,
                                           matx_dense_z_i8_t* out);

MATX_CORE_API matx_status_t matx_vec_d_i8_max(const matx_alloc_t* alloc,
                                         const matx_vec_d_i8_t a,
                                         const matx_vec_d_i8_t b,
                                         matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_max(const matx_alloc_t* alloc,
                                         const matx_vec_z_i8_t a,
                                         const matx_vec_z_i8_t b,
                                         matx_vec_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_max(const matx_alloc_t* alloc,
                                           const matx_dense_d_i8_t A,
                                           const matx_dense_d_i8_t B,
                                           matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_max(const matx_alloc_t* alloc,
                                           const matx_dense_z_i8_t A,
                                           const matx_dense_z_i8_t B,
                                           matx_dense_z_i8_t* out);

MATX_CORE_API matx_status_t matx_vec_d_i8_clip(const matx_alloc_t* alloc,
                                          const matx_vec_d_i8_t v,
                                          matx_double lo,
                                          matx_double hi,
                                          matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_clip(const matx_alloc_t* alloc,
                                          const matx_vec_z_i8_t v,
                                          matx_complex_d_t lo,
                                          matx_complex_d_t hi,
                                          matx_vec_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_clip(const matx_alloc_t* alloc,
                                            const matx_dense_d_i8_t A,
                                            matx_double lo,
                                            matx_double hi,
                                            matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_clip(const matx_alloc_t* alloc,
                                            const matx_dense_z_i8_t A,
                                            matx_complex_d_t lo,
                                            matx_complex_d_t hi,
                                            matx_dense_z_i8_t* out);

// ---- Complex RNG ----

MATX_CORE_API matx_status_t matx_vec_z_i8_rand_uniform(matx_vec_z_i8_t v,
                                                  matx_double low_re,
                                                  matx_double high_re,
                                                  matx_double low_im,
                                                  matx_double high_im,
                                                  unsigned int seed);
MATX_CORE_API matx_status_t matx_dense_z_i8_rand_uniform(matx_dense_z_i8_t m,
                                                    matx_double low_re,
                                                    matx_double high_re,
                                                    matx_double low_im,
                                                    matx_double high_im,
                                                    unsigned int seed);
MATX_CORE_API matx_status_t matx_vec_z_i8_rand_normal(matx_vec_z_i8_t v,
                                                 matx_double mean_re,
                                                 matx_double mean_im,
                                                 matx_double stddev,
                                                 unsigned int seed);

// ---- Complex conjugate ----

MATX_CORE_API matx_status_t matx_vec_z_i8_conj(const matx_alloc_t* alloc,
                                          const matx_vec_z_i8_t v,
                                          matx_vec_z_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_conj_inplace(matx_vec_z_i8_t v);
MATX_CORE_API matx_status_t matx_dense_z_i8_conj(const matx_alloc_t* alloc,
                                            const matx_dense_z_i8_t A,
                                            matx_dense_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_conj_inplace(matx_dense_z_i8_t A);

// ---- Real / imaginary extraction ----

MATX_CORE_API matx_status_t matx_vec_z_i8_real(const matx_alloc_t* alloc,
                                          const matx_vec_z_i8_t v,
                                          matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_z_i8_imag(const matx_alloc_t* alloc,
                                          const matx_vec_z_i8_t v,
                                          matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_real(const matx_alloc_t* alloc,
                                            const matx_dense_z_i8_t A,
                                            matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_imag(const matx_alloc_t* alloc,
                                            const matx_dense_z_i8_t A,
                                            matx_dense_d_i8_t* out);

// ---- Cumulative sum extensions ----

MATX_CORE_API matx_status_t matx_vec_z_i8_cumsum(const matx_alloc_t* alloc,
                                            const matx_vec_z_i8_t v,
                                            matx_vec_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_cumsum(const matx_alloc_t* alloc,
                                              const matx_dense_d_i8_t A,
                                              matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_cumsum(const matx_alloc_t* alloc,
                                              const matx_dense_z_i8_t A,
                                              matx_dense_z_i8_t* out);

// ---- Kronecker product ----

MATX_CORE_API matx_status_t matx_kron_d_i8(const matx_alloc_t* alloc,
                                      const matx_dense_d_i8_t A,
                                      const matx_dense_d_i8_t B,
                                      matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_kron_z_i8(const matx_alloc_t* alloc,
                                      const matx_dense_z_i8_t A,
                                      const matx_dense_z_i8_t B,
                                      matx_dense_z_i8_t* out);

// ---- Matrix concatenation ----

MATX_CORE_API matx_status_t matx_dense_d_i8_hstack(const matx_alloc_t* alloc,
                                              const matx_dense_d_i8_t A,
                                              const matx_dense_d_i8_t B,
                                              matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_hstack(const matx_alloc_t* alloc,
                                              const matx_dense_z_i8_t A,
                                              const matx_dense_z_i8_t B,
                                              matx_dense_z_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_d_i8_vstack(const matx_alloc_t* alloc,
                                              const matx_dense_d_i8_t A,
                                              const matx_dense_d_i8_t B,
                                              matx_dense_d_i8_t* out);
MATX_CORE_API matx_status_t matx_dense_z_i8_vstack(const matx_alloc_t* alloc,
                                              const matx_dense_z_i8_t A,
                                              const matx_dense_z_i8_t B,
                                              matx_dense_z_i8_t* out);

// ---- linspace / logspace ----

MATX_CORE_API matx_status_t matx_vec_d_i8_linspace(const matx_alloc_t* alloc,
                                              matx_double start,
                                              matx_double end,
                                              matx_int64_t n,
                                              matx_vec_d_i8_t* out);
MATX_CORE_API matx_status_t matx_vec_d_i8_logspace(const matx_alloc_t* alloc,
                                              matx_double start,
                                              matx_double end,
                                              matx_int64_t n,
                                              matx_vec_d_i8_t* out);

#ifdef __cplusplus
}
#endif
#endif // MATX_FUNC_H