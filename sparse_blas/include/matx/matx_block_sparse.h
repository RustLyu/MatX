#pragma once
#include "matx/matx_sparse_compute.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Square blocks stored in row-major order. Partial edge blocks are zero padded.
Handles own their data. Initialize *out to NULL. */
typedef struct matx_bsr_d* matx_bsr_d_t;
typedef struct matx_bsr_z* matx_bsr_z_t;

MATX_SPARSE_BLAS_API matx_status_t matx_bsr_create_d_i8(matx_coo_d_i8_t a, matx_int_t block_size,
                                                        matx_bsr_d_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_bsr_create_z_i8(matx_coo_z_i8_t a, matx_int_t block_size,
                                                        matx_bsr_z_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_bsr_destroy_d_i8(matx_bsr_d_t* a);
MATX_SPARSE_BLAS_API matx_status_t matx_bsr_destroy_z_i8(matx_bsr_z_t* a);
MATX_SPARSE_BLAS_API matx_status_t matx_bsr_view_d_i8(matx_bsr_d_t a, matx_int_t* m, matx_int_t* n,
                                                      matx_int_t* size, matx_int_t* count,
                                                      const matx_int_t** offsets, const matx_int_t** columns,
                                                      const double** values);
MATX_SPARSE_BLAS_API matx_status_t matx_bsr_view_z_i8(matx_bsr_z_t a, matx_int_t* m, matx_int_t* n,
                                                      matx_int_t* size, matx_int_t* count,
                                                      const matx_int_t** offsets, const matx_int_t** columns,
                                                      const matx_complex_d_t** values);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_bsr_d_i8(double alpha, matx_bsr_d_t a, const double* x,
                                                      double beta, double* y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_bsr_z_i8(matx_complex_d_t alpha, matx_bsr_z_t a,
                                                      const matx_complex_d_t* x, matx_complex_d_t beta,
                                                      matx_complex_d_t* y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_bsr_d_i8(double alpha, matx_bsr_d_t a, matx_int_t nrhs,
                                                      const double* x, double beta, double* y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_bsr_z_i8(matx_complex_d_t alpha, matx_bsr_z_t a, matx_int_t nrhs,
                                                      const matx_complex_d_t* x, matx_complex_d_t beta,
                                                      matx_complex_d_t* y);
#ifdef __cplusplus
}
#endif
