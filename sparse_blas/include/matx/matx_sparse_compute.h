#pragma once

#include "matx/matx_func.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum matx_sparse_backend_kind_t {
    MATX_SPARSE_BACKEND_REFERENCE = 0,
    MATX_SPARSE_BACKEND_GRAPHBLAS = 1,
    MATX_SPARSE_BACKEND_AOCL_SPARSE = 3,
    MATX_SPARSE_BACKEND_AOCL_CPARSE = MATX_SPARSE_BACKEND_AOCL_SPARSE,
} matx_sparse_backend_kind_t;

typedef struct matx_sparse_vtable_t
{
    matx_status_t (*spmv_z_i8)(matx_complex_d_t alpha,
                               matx_coo_z_i8_t A,
                               matx_vec_z_i8_t x,
                               matx_complex_d_t beta,
                               matx_vec_z_i8_t y);
    matx_status_t (*spmm_z_i8)(matx_complex_d_t alpha,
                               matx_coo_z_i8_t A,
                               matx_dense_z_i8_t B,
                               matx_complex_d_t beta,
                               matx_dense_z_i8_t C);
    matx_status_t (*spmm_d_i8)(matx_double alpha,
                               matx_coo_d_i8_t A,
                               matx_dense_d_i8_t B,
                               matx_double beta,
                               matx_dense_d_i8_t C);
    matx_status_t (*dsp2md_d_i8)(matx_double alpha,
                                 matx_coo_d_i8_t A,
                                 matx_coo_d_i8_t B,
                                 matx_double beta,
                                 matx_dense_d_i8_t C);
    matx_status_t (*zsp2md_z_i8)(matx_complex_d_t alpha,
                                 matx_coo_z_i8_t A,
                                 matx_coo_z_i8_t B,
                                 matx_complex_d_t beta,
                                 matx_dense_z_i8_t C);
    matx_status_t (*spmv_d_i8)(matx_double alpha,
                               matx_coo_d_i8_t A,
                               matx_vec_d_i8_t x,
                               matx_double beta,
                               matx_vec_d_i8_t y);
    matx_status_t (*transpose_d_i8)(matx_coo_d_i8_t A, matx_coo_d_i8_t out);
    matx_status_t (*transpose_z_i8)(matx_coo_z_i8_t A, matx_coo_z_i8_t out);
    matx_status_t (*conj_trans_z_i8)(matx_coo_z_i8_t A, matx_coo_z_i8_t out);

    matx_status_t (*finalize)();

    // ---- Sparse matrix norms ----
    matx_status_t (*norm1_mat_d_i8)(matx_coo_d_i8_t A, matx_double* out);
    matx_status_t (*norminf_mat_d_i8)(matx_coo_d_i8_t A, matx_double* out);
    matx_status_t (*normfro_mat_d_i8)(matx_coo_d_i8_t A, matx_double* out);
    matx_status_t (*norm1_mat_z_i8)(matx_coo_z_i8_t A, matx_double* out);
    matx_status_t (*norminf_mat_z_i8)(matx_coo_z_i8_t A, matx_double* out);
    matx_status_t (*normfro_mat_z_i8)(matx_coo_z_i8_t A, matx_double* out);

    // ---- Sparse-sparse addition: C = alpha*A + beta*B ----
    matx_status_t (*spadd_d_i8)(matx_double alpha,
                                matx_coo_d_i8_t A,
                                matx_double beta,
                                matx_coo_d_i8_t B,
                                matx_coo_d_i8_t out);
    matx_status_t (*spadd_z_i8)(matx_complex_d_t alpha,
                                matx_coo_z_i8_t A,
                                matx_complex_d_t beta,
                                matx_coo_z_i8_t B,
                                matx_coo_z_i8_t out);

    // ---- Per-row / per-column non-zero counts ----
    matx_status_t (*spnnz_rows_d_i8)(matx_coo_d_i8_t A, matx_vec_d_i8_t out);
    matx_status_t (*spnnz_cols_d_i8)(matx_coo_d_i8_t A, matx_vec_d_i8_t out);
    matx_status_t (*spnnz_rows_z_i8)(matx_coo_z_i8_t A, matx_vec_z_i8_t out);
    matx_status_t (*spnnz_cols_z_i8)(matx_coo_z_i8_t A, matx_vec_z_i8_t out);

    // ---- Row / column sums (absolute values) ----
    matx_status_t (*sprowsums_d_i8)(matx_coo_d_i8_t A, matx_vec_d_i8_t out);
    matx_status_t (*spcolsums_d_i8)(matx_coo_d_i8_t A, matx_vec_d_i8_t out);
    matx_status_t (*sprowsums_z_i8)(matx_coo_z_i8_t A, matx_vec_z_i8_t out);
    matx_status_t (*spcolsums_z_i8)(matx_coo_z_i8_t A, matx_vec_z_i8_t out);

    // ---- Extract diagonal at offset ----
    matx_status_t (*spdiag_d_i8)(matx_coo_d_i8_t A, matx_int_t offset, matx_vec_d_i8_t out);
    matx_status_t (*spdiag_z_i8)(matx_coo_z_i8_t A, matx_int_t offset, matx_vec_z_i8_t out);

    // ---- In-place row/column scaling ----
    matx_status_t (*scale_rows_d_i8)(matx_coo_d_i8_t A, const matx_vec_d_i8_t s);
    matx_status_t (*scale_cols_d_i8)(matx_coo_d_i8_t A, const matx_vec_d_i8_t s);
    matx_status_t (*scale_rows_z_i8)(matx_coo_z_i8_t A, const matx_vec_z_i8_t s);
    matx_status_t (*scale_cols_z_i8)(matx_coo_z_i8_t A, const matx_vec_z_i8_t s);

    // ---- Sparse-sparse GEMM producing COO output ----
    matx_status_t (*spgemm_d_i8)(matx_double alpha,
                                  matx_coo_d_i8_t A,
                                  matx_coo_d_i8_t B,
                                  matx_coo_d_i8_t out);
    matx_status_t (*spgemm_z_i8)(matx_complex_d_t alpha,
                                  matx_coo_z_i8_t A,
                                  matx_coo_z_i8_t B,
                                  matx_coo_z_i8_t out);

    // ---- Sparse triangular solve (SpTRSV) ----
    matx_status_t (*sptrsv_d_i8)(matx_uplo_t uplo,
                                  matx_trans_t trans,
                                  matx_diag_t diag,
                                  matx_coo_d_i8_t A,
                                  matx_vec_d_i8_t x);
    matx_status_t (*sptrsv_z_i8)(matx_uplo_t uplo,
                                  matx_trans_t trans,
                                  matx_diag_t diag,
                                  matx_coo_z_i8_t A,
                                  matx_vec_z_i8_t x);

} matx_sparse_vtable_t;

typedef struct matx_sparse_backend_t
{
    matx_sparse_backend_kind_t kind;
    matx_sparse_vtable_t vt;
} matx_sparse_backend_t;

/* The configured provider can use native kernels for unsupported layouts. */
typedef enum matx_sparse_operation_t {
    MATX_SPARSE_OP_SPMV, MATX_SPARSE_OP_SPMM, MATX_SPARSE_OP_SP2MD,
    MATX_SPARSE_OP_SPGEMM, MATX_SPARSE_OP_SPADD, MATX_SPARSE_OP_SPTRSV,
    MATX_SPARSE_OP_SPTRSM, MATX_SPARSE_OP_TRANSPOSE, MATX_SPARSE_OP_HADAMARD,
    MATX_SPARSE_OP_KRON, MATX_SPARSE_OP_SELECT, MATX_SPARSE_OP_NORM,
    MATX_SPARSE_OP_REDUCE, MATX_SPARSE_OP_SCALE, MATX_SPARSE_OP_DIAGONAL
} matx_sparse_operation_t;
MATX_SPARSE_BLAS_API matx_sparse_backend_kind_t matx_sparse_kernel_provider(
    const matx_sparse_backend_t* backend, matx_sparse_operation_t op);

/* CSR dispatch is thread-local, shared between real and complex calls.
 * AUTO uses shape heuristics. PROVIDER requests the configured implementation
 * with native fallback for unsupported layouts. Only SPMV, SPMM and SPGEMM
 * are accepted. Neither COO nor CSC dispatch is changed. */
typedef enum matx_csr_policy_t {
    MATX_CSR_AUTO, MATX_CSR_NATIVE, MATX_CSR_PROVIDER
} matx_csr_policy_t;
MATX_SPARSE_BLAS_API matx_status_t matx_csr_set_policy_i8(
    matx_sparse_operation_t op, matx_csr_policy_t policy);
/* Last successful CSR product on this thread. Initially REFERENCE. */
MATX_SPARSE_BLAS_API matx_sparse_backend_kind_t matx_csr_last_provider_i8(void);

/* Solve op(A) X = B in place. B may be row- or column-major. */
MATX_SPARSE_BLAS_API matx_status_t matx_sptrsm_coo_d_i8(
    const matx_sparse_backend_t* backend, matx_uplo_t uplo, matx_trans_t trans,
    matx_diag_t diag, matx_coo_d_i8_t A, matx_dense_d_i8_t B);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_update_values_d_i8(
    matx_coo_d_i8_t A, const double* values, matx_int_t count);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_optimize_d_i8(
    const matx_sparse_backend_t* backend, matx_coo_d_i8_t A);
MATX_SPARSE_BLAS_API matx_status_t matx_sptrsm_coo_z_i8(
    const matx_sparse_backend_t* backend, matx_uplo_t uplo, matx_trans_t trans,
    matx_diag_t diag, matx_coo_z_i8_t A, matx_dense_z_i8_t B);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_update_values_z_i8(
    matx_coo_z_i8_t A, const matx_complex_d_t* values, matx_int_t count);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_optimize_z_i8(
    const matx_sparse_backend_t* backend, matx_coo_z_i8_t A);

MATX_SPARSE_BLAS_API matx_sparse_backend_t matx_sparse_default(void);
MATX_SPARSE_BLAS_API matx_sparse_backend_t matx_sparse_by_type(matx_sparse_backend_kind_t t);
MATX_SPARSE_BLAS_API const char* matx_sparse_backend_name(matx_sparse_backend_kind_t k);

/**
	 * @brief Sparse matrix-vector multiply for real COO matrix (SpMV)
	 * @formula y := alpha * A * x + beta * y
	 *          A is sparse (COO), x and y are dense vectors.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_coo_d_i8(const matx_sparse_backend_t* backend,
                                          matx_double alpha,
                                          matx_coo_d_i8_t A,
                                          matx_vec_d_i8_t x,
                                          matx_double beta,
                                          matx_vec_d_i8_t y);

/**
	 * @brief Sparse matrix-vector multiply for complex COO matrix (SpMV)
	 * @formula y := alpha * A * x + beta * y
	 *          A is sparse (COO), x and y are dense vectors.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_coo_z_i8(const matx_sparse_backend_t* backend,
                                          matx_complex_d_t alpha,
                                          matx_coo_z_i8_t A,
                                          matx_vec_z_i8_t x,
                                          matx_complex_d_t beta,
                                          matx_vec_z_i8_t y);

/**
	 * @brief Sparse-dense matrix multiply for real COO matrix (SpMM)
	 * @formula C := alpha * A * B + beta * C
	 *          A is sparse (COO), B and C are dense matrices.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_coo_d_i8(const matx_sparse_backend_t* backend,
                                          matx_double alpha,
                                          matx_coo_d_i8_t A,
                                          matx_dense_d_i8_t B,
                                          matx_double beta,
                                          matx_dense_d_i8_t C);

/**
	 * @brief Sparse-dense matrix multiply for complex COO matrix (SpMM)
	 * @formula C := alpha * A * B + beta * C
	 *          A is sparse (COO), B and C are dense matrices.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_coo_z_i8(const matx_sparse_backend_t* backend,
                                          matx_complex_d_t alpha,
                                          matx_coo_z_i8_t A,
                                          matx_dense_z_i8_t B,
                                          matx_complex_d_t beta,
                                          matx_dense_z_i8_t C);

/**
	 * @brief Sparse-sparse multiply producing dense result, real (SpGEMM -> dense)
	 * @formula C := alpha * A * B + beta * C
	 *          A and B are sparse (COO), C is dense matrix.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_dsp2md_coo_d_i8(const matx_sparse_backend_t* backend,
                                            matx_double alpha,
                                            matx_coo_d_i8_t A,
                                            matx_coo_d_i8_t B,
                                            matx_double beta,
                                            matx_dense_d_i8_t C);

/**
	 * @brief Sparse-sparse multiply producing dense result, complex (SpGEMM -> dense)
	 * @formula C := alpha * A * B + beta * C
	 *          A and B are sparse (COO), C is dense matrix.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_zsp2md_coo_z_i8(const matx_sparse_backend_t* backend,
                                            matx_complex_d_t alpha,
                                            matx_coo_z_i8_t A,
                                            matx_coo_z_i8_t B,
                                            matx_complex_d_t beta,
                                            matx_dense_z_i8_t C);

/**
	 * @brief Transpose a real sparse COO matrix
	 * @formula out[i][j] = A[j][i]  (swap row and column indices)
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_transpose_coo_d_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_d_i8_t A,
                                               matx_coo_d_i8_t out);

/**
	 * @brief Transpose a complex sparse COO matrix (no conjugation)
	 * @formula out[i][j] = A[j][i]  (swap row and column indices)
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_transpose_coo_z_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_z_i8_t A,
                                               matx_coo_z_i8_t out);

/**
	 * @brief Conjugate transpose of a complex sparse COO matrix
	 * @formula out[i][j] = conj(A[j][i])
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_conj_coo_z_i8(const matx_sparse_backend_t* backend,
                                          matx_coo_z_i8_t A,
                                          matx_coo_z_i8_t out);

MATX_SPARSE_BLAS_API matx_status_t matx_finalize(const matx_sparse_backend_t* backend);

// ---- Sparse matrix norms (f64) ----

/**
	 * @brief 1-norm of a real sparse COO matrix (max column sum)
	 * @formula ||A||_1 = max_{j=0,...,n-1} sum_{i=0}^{m-1} |A[i][j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_norm1_mat_coo_d_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_d_i8_t A,
                                               matx_double* out);

/**
	 * @brief Infinity-norm of a real sparse COO matrix (max row sum)
	 * @formula ||A||_inf = max_{i=0,...,m-1} sum_{j=0}^{n-1} |A[i][j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_norminf_mat_coo_d_i8(const matx_sparse_backend_t* backend,
                                                 matx_coo_d_i8_t A,
                                                 matx_double* out);

/**
	 * @brief Frobenius norm of a real sparse COO matrix
	 * @formula ||A||_F = sqrt( sum_{(i,j) in nnz} A[i][j]^2 )
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_normfro_mat_coo_d_i8(const matx_sparse_backend_t* backend,
                                                 matx_coo_d_i8_t A,
                                                 matx_double* out);

// ---- Sparse matrix norms (c64) ----

/**
	 * @brief 1-norm of a complex sparse COO matrix (max column sum)
	 * @formula ||A||_1 = max_{j=0,...,n-1} sum_{i=0}^{m-1} |A[i][j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_norm1_mat_coo_z_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_z_i8_t A,
                                               matx_double* out);

/**
	 * @brief Infinity-norm of a complex sparse COO matrix (max row sum)
	 * @formula ||A||_inf = max_{i=0,...,m-1} sum_{j=0}^{n-1} |A[i][j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_norminf_mat_coo_z_i8(const matx_sparse_backend_t* backend,
                                                 matx_coo_z_i8_t A,
                                                 matx_double* out);

/**
	 * @brief Frobenius norm of a complex sparse COO matrix
	 * @formula ||A||_F = sqrt( sum_{(i,j) in nnz} |A[i][j]|^2 )
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_normfro_mat_coo_z_i8(const matx_sparse_backend_t* backend,
                                                 matx_coo_z_i8_t A,
                                                 matx_double* out);

// ---- Sparse-sparse addition: out = alpha*A + beta*B (COO) ----

/**
	 * @brief Sparse matrix addition for real COO matrices
	 * @formula out := alpha * A + beta * B
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spadd_coo_d_i8(const matx_sparse_backend_t* backend,
                                           matx_double alpha,
                                           matx_coo_d_i8_t A,
                                           matx_double beta,
                                           matx_coo_d_i8_t B,
                                           matx_coo_d_i8_t out);

/**
	 * @brief Sparse matrix addition for complex COO matrices
	 * @formula out := alpha * A + beta * B
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spadd_coo_z_i8(const matx_sparse_backend_t* backend,
                                           matx_complex_d_t alpha,
                                           matx_coo_z_i8_t A,
                                           matx_complex_d_t beta,
                                           matx_coo_z_i8_t B,
                                           matx_coo_z_i8_t out);

// ---- Non-zero count per row/column ----

/**
	 * @brief Count non-zeros per row for real COO matrix
	 * @formula out[i] = number of non-zeros in row i
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spnnz_rows_coo_d_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_d_i8_t A,
                                                matx_vec_d_i8_t out);

/**
	 * @brief Count non-zeros per column for real COO matrix
	 * @formula out[j] = number of non-zeros in column j
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spnnz_cols_coo_d_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_d_i8_t A,
                                                matx_vec_d_i8_t out);

/**
	 * @brief Count non-zeros per row for complex COO matrix
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spnnz_rows_coo_z_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_z_i8_t A,
                                                matx_vec_z_i8_t out);

/**
	 * @brief Count non-zeros per column for complex COO matrix
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spnnz_cols_coo_z_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_z_i8_t A,
                                                matx_vec_z_i8_t out);

// ---- Row / column sums (absolute values) ----

/**
	 * @brief Absolute row sums for real COO matrix
	 * @formula out[i] = sum_j |A[i,j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_sprowsums_coo_d_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_d_i8_t A,
                                               matx_vec_d_i8_t out);

/**
	 * @brief Absolute column sums for real COO matrix
	 * @formula out[j] = sum_i |A[i,j]|
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spcolsums_coo_d_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_d_i8_t A,
                                               matx_vec_d_i8_t out);

/**
	 * @brief Absolute row sums for complex COO matrix
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_sprowsums_coo_z_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_z_i8_t A,
                                               matx_vec_z_i8_t out);

/**
	 * @brief Absolute column sums for complex COO matrix
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spcolsums_coo_z_i8(const matx_sparse_backend_t* backend,
                                               matx_coo_z_i8_t A,
                                               matx_vec_z_i8_t out);

// ---- Extract diagonal at offset ----

/**
	 * @brief Extract diagonal from real COO matrix at given offset
	 * @formula For entries where rows[i] - cols[i] == offset, collect values into out vector
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spdiag_coo_d_i8(const matx_sparse_backend_t* backend,
                                            matx_coo_d_i8_t A,
                                            matx_int_t offset,
                                            matx_vec_d_i8_t out);

/**
	 * @brief Extract diagonal from complex COO matrix at given offset
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_spdiag_coo_z_i8(const matx_sparse_backend_t* backend,
                                            matx_coo_z_i8_t A,
                                            matx_int_t offset,
                                            matx_vec_z_i8_t out);

// ---- In-place row/column scaling ----

/**
	 * @brief Scale rows of real COO matrix in-place
	 * @formula A[i,j] *= s[rows[i]]
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_scale_rows_coo_d_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_d_i8_t A,
                                                const matx_vec_d_i8_t s);

/**
	 * @brief Scale columns of real COO matrix in-place
	 * @formula A[i,j] *= s[cols[i]]
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_scale_cols_coo_d_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_d_i8_t A,
                                                const matx_vec_d_i8_t s);

/**
	 * @brief Scale rows of complex COO matrix in-place
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_scale_rows_coo_z_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_z_i8_t A,
                                                const matx_vec_z_i8_t s);

/**
	 * @brief Scale columns of complex COO matrix in-place
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_scale_cols_coo_z_i8(const matx_sparse_backend_t* backend,
                                                matx_coo_z_i8_t A,
                                                const matx_vec_z_i8_t s);

MATX_SPARSE_BLAS_API size_t coo_2_grb_d_i8(matx_coo_d_i8_t A);
MATX_SPARSE_BLAS_API size_t create_empty_grb_d_i8(matx_coo_d_i8_t A);
MATX_SPARSE_BLAS_API size_t create_empty_grb_z_i8(matx_coo_z_i8_t A);
MATX_SPARSE_BLAS_API size_t dense_2_grb_d_i8(matx_dense_d_i8_t A);
MATX_SPARSE_BLAS_API size_t grb_2_dense_d_i8(matx_dense_d_i8_t A);
MATX_SPARSE_BLAS_API size_t grb_2_coo_d_i8(matx_coo_d_i8_t A);
MATX_SPARSE_BLAS_API size_t vec_2_grb_d_i8(matx_vec_d_i8_t v);
MATX_SPARSE_BLAS_API size_t grb_2_vec_d_i8(matx_vec_d_i8_t v);
MATX_SPARSE_BLAS_API size_t coo_2_grb_z_i8(matx_coo_z_i8_t A);
MATX_SPARSE_BLAS_API size_t dense_2_grb_z_i8(matx_dense_z_i8_t A);
MATX_SPARSE_BLAS_API size_t grb_2_dense_z_i8(matx_dense_z_i8_t A);
MATX_SPARSE_BLAS_API size_t grb_2_coo_z_i8(matx_coo_z_i8_t A);
MATX_SPARSE_BLAS_API size_t vec_2_grb_z_i8(matx_vec_z_i8_t v);
MATX_SPARSE_BLAS_API size_t grb_2_vec_z_i8(matx_vec_z_i8_t v);

MATX_SPARSE_BLAS_API size_t coo_2_aocl_d_i8(matx_coo_d_i8_t A);
MATX_SPARSE_BLAS_API size_t coo_2_aocl_z_i8(matx_coo_z_i8_t A);
MATX_SPARSE_BLAS_API size_t aocl_2_coo_z_i8(matx_coo_z_i8_t A);

// ---- COO extraction helpers (no vtable, pure data ops) ----

/**
	 * @brief Extract a single row from a real COO matrix into a dense vector
	 * @formula out[j] = A[row_idx, j] for each non-zero in that row, 0 otherwise
	 *          out must be pre-allocated with length A->ncols.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_get_row_d_i8(matx_coo_d_i8_t A,
                                             matx_int_t row_idx,
                                             matx_vec_d_i8_t out);

/**
	 * @brief Extract a single row from a complex COO matrix into a dense vector
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_get_row_z_i8(matx_coo_z_i8_t A,
                                             matx_int_t row_idx,
                                             matx_vec_z_i8_t out);

/**
	 * @brief Extract a single column from a real COO matrix into a dense vector
	 * @formula out[i] = A[i, col_idx] for each non-zero in that column, 0 otherwise
	 *          out must be pre-allocated with length A->nrows.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_get_col_d_i8(matx_coo_d_i8_t A,
                                             matx_int_t col_idx,
                                             matx_vec_d_i8_t out);

/**
	 * @brief Extract a single column from a complex COO matrix into a dense vector
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_get_col_z_i8(matx_coo_z_i8_t A,
                                             matx_int_t col_idx,
                                             matx_vec_z_i8_t out);

/**
	 * @brief Convert a real COO matrix to dense format
	 * @formula out[i,j] = A[i,j] for non-zeros, 0 elsewhere
	 *          out must be pre-allocated with dimensions A->nrows x A->ncols.
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_to_dense_d_i8(matx_coo_d_i8_t A, matx_dense_d_i8_t out);

/**
	 * @brief Convert a complex COO matrix to dense format
	 */
MATX_SPARSE_BLAS_API matx_status_t matx_coo_to_dense_z_i8(matx_coo_z_i8_t A, matx_dense_z_i8_t out);

// ---- Sparse-sparse GEMM producing COO output (SpGEMM) ----

/**
 * @brief Sparse-sparse multiply producing sparse COO result, real
 * @formula C := alpha * A * B
 *          On entry, out->nnz specifies available COO slots. On success it
 *          holds the number of nonzeros. Insufficient space returns
 *          MATX_ERR_INVALID_ARG without modifying out.
 */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_coo_d_i8(const matx_sparse_backend_t* backend,
                                           matx_double alpha,
                                           matx_coo_d_i8_t A,
                                           matx_coo_d_i8_t B,
                                           matx_coo_d_i8_t out);

/**
 * @brief Sparse-sparse multiply producing sparse COO result, complex
 * @formula C := alpha * A * B
 *          On entry, out->nnz specifies available COO slots. On success it
 *          holds the number of nonzeros. Insufficient space returns
 *          MATX_ERR_INVALID_ARG without modifying out.
 */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_coo_z_i8(const matx_sparse_backend_t* backend,
                                           matx_complex_d_t alpha,
                                           matx_coo_z_i8_t A,
                                           matx_coo_z_i8_t B,
                                           matx_coo_z_i8_t out);

// ---- Sparse triangular solve (SpTRSV) ----

/**
 * @brief Sparse triangular solve, real
 * @formula x := op(A)^{-1} * x  (in-place)
 *          op(A) is triangular (upper or lower), x is a dense vector.
 */
MATX_SPARSE_BLAS_API matx_status_t matx_sptrsv_coo_d_i8(const matx_sparse_backend_t* backend,
                                           matx_uplo_t uplo,
                                           matx_trans_t trans,
                                           matx_diag_t diag,
                                           matx_coo_d_i8_t A,
                                           matx_vec_d_i8_t x);

/**
 * @brief Sparse triangular solve, complex
 * @formula x := op(A)^{-1} * x  (in-place)
 */
MATX_SPARSE_BLAS_API matx_status_t matx_sptrsv_coo_z_i8(const matx_sparse_backend_t* backend,
                                           matx_uplo_t uplo,
                                           matx_trans_t trans,
                                           matx_diag_t diag,
                                           matx_coo_z_i8_t A,
                                           matx_vec_z_i8_t x);

/* Per-calling-thread Native SpGEMM settings. 0,NULL restores automatic
 * selection. Otherwise request 1..8 threads, subject to runtime/scratch
 * limits. Optional cpu_ids[threads] are distinct logical CPU numbers, copied
 * here. Binding is scoped to worker regions and best effort (Windows/Linux).
 * NULL leaves placement to the runtime. No global OpenMP settings change. */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_set_threads_i8(int threads, const int* cpu_ids);
/* Retained vector capacity on the calling thread, not a peak memory limit.
 * A zero limit disables retention. Release does not change the limit. */
MATX_SPARSE_BLAS_API void matx_spgemm_set_workspace_limit_i8(size_t bytes);
MATX_SPARSE_BLAS_API size_t matx_spgemm_workspace_bytes_i8(void);
MATX_SPARSE_BLAS_API void matx_spgemm_release_workspace_i8(void);

/* Fixed-pattern Native CSR product. The input offsets have rows+1 entries,
 * start at zero and end at nnz. Column indices are zero-based. Analyze once
 * with *out=NULL. The plan owns the structure, not the caller's values.
 * Numeric calls must use the original entry order. The output values use
 * the sorted, unique pattern returned by matx_spgemm_pattern, including
 * structural zeros. Its arrays remain valid until the plan is destroyed.
 * A plan may be shared across threads with separate, non-overlapping outputs. */
typedef struct matx_csr_pattern_t {
    matx_int_t rows, cols, nnz;
    const matx_int_t *offsets, *indices;
} matx_csr_pattern_t;
typedef struct matx_spgemm_plan_i8* matx_spgemm_plan_i8_t;
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_analyze_i8(
    const matx_csr_pattern_t* a, const matx_csr_pattern_t* b, matx_spgemm_plan_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_pattern_i8(
    matx_spgemm_plan_i8_t plan, matx_csr_pattern_t* result);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_d_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t na, const double* a, matx_int_t nb, const double* b, matx_int_t nc, double* c);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_z_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t na, const matx_complex_d_t* a, matx_int_t nb, const matx_complex_d_t* b,
    matx_int_t nc, matx_complex_d_t* c);
/* Independent products sharing a plan. Strides are in elements. Zero
 * input stride broadcasts one matrix. Other strides must cover one matrix;
 * output storage (including padding) must not overlap either input.
 * A zero batch validates the plan and counts but does not access buffers. */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_batch_d_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t batch, matx_int_t na, const double* a, matx_int_t stride_a,
    matx_int_t nb, const double* b, matx_int_t stride_b,
    matx_int_t nc, double* c, matx_int_t stride_c);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_batch_z_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t batch, matx_int_t na, const matx_complex_d_t* a, matx_int_t stride_a,
    matx_int_t nb, const matx_complex_d_t* b, matx_int_t stride_b,
    matx_int_t nc, matx_complex_d_t* c, matx_int_t stride_c);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_plan_destroy_i8(matx_spgemm_plan_i8_t* plan);

/* Immutable, owned CSR (ROW_MAJOR) or CSC (COL_MAJOR) matrices.
 * Initialize output handles to NULL. A successful call replaces the old handle.
 * Compression sums duplicate entries and drops magnitudes <= tolerance.
 * Select unique indices in desired order for extraction or permutation.
 * SpGEMM and Hadamard require matching formats. */
typedef struct matx_compressed_d_i8* matx_compressed_d_i8_t;
typedef struct matx_compressed_z_i8* matx_compressed_z_i8_t;

/* Evaluate with borrowed input values in original CSR order. *out must be
 * NULL or an exclusively owned compressed handle. Success replaces its
 * contents (including structural zeros); failure leaves it unchanged.
 * The result remains valid after destroying the plan. */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_csr_d_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t na, const double* a, matx_int_t nb, const double* b, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_numeric_csr_z_i8(matx_spgemm_plan_i8_t plan,
    matx_int_t na, const matx_complex_d_t* a, matx_int_t nb, const matx_complex_d_t* b,
    matx_compressed_z_i8_t* out);

MATX_SPARSE_BLAS_API matx_status_t matx_compress_d_i8(matx_coo_d_i8_t A, matx_layout_t format,
    double tolerance, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_compressed_d_i8_destroy(matx_compressed_d_i8_t* A);
MATX_SPARSE_BLAS_API matx_status_t matx_compressed_shape_d_i8(matx_compressed_d_i8_t A,
    matx_int_t* rows, matx_int_t* cols, matx_int_t* nnz);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_select_d_i8(matx_compressed_d_i8_t A, matx_int_t nr,
    const matx_int_t* rows, matx_int_t nc, const matx_int_t* cols, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_hadamard_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_kron_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_csr_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_csr_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_dense_d_i8_t B, double beta, matx_dense_d_i8_t C);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_csr_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_csc_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_csc_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_dense_d_i8_t B, double beta, matx_dense_d_i8_t C);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_csc_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_compress_z_i8(matx_coo_z_i8_t A, matx_layout_t format,
    double tolerance, matx_compressed_z_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_compressed_z_i8_destroy(matx_compressed_z_i8_t* A);
MATX_SPARSE_BLAS_API matx_status_t matx_compressed_shape_z_i8(matx_compressed_z_i8_t A,
    matx_int_t* rows, matx_int_t* cols, matx_int_t* nnz);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_select_z_i8(matx_compressed_z_i8_t A, matx_int_t nr,
    const matx_int_t* rows, matx_int_t nc, const matx_int_t* cols, matx_compressed_z_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_hadamard_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_kron_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_csr_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_csr_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_dense_z_i8_t B, matx_complex_d_t beta, matx_dense_z_i8_t C);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_csr_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_csc_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_csc_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_dense_z_i8_t B, matx_complex_d_t beta, matx_dense_z_i8_t C);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_csc_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out);

#ifdef __cplusplus
}
#endif
