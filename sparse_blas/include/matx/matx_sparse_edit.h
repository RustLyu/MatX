#pragma once
#include "matx/matx_sparse_compute.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Fixed COO layout with unique coordinates. Initialize pattern to NULL.
Rebuild after structural changes. All indices and block origins are zero based.
Permutation maps output indices to input indices. NULL selects the identity.
Block assembly adds overlapping entries. Outputs require sufficient COO capacity. */
typedef struct matx_sparse_pattern* matx_sparse_pattern_t;
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_pattern_create_d_i8(matx_coo_d_i8_t a,
                                                                   matx_sparse_pattern_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_pattern_create_z_i8(matx_coo_z_i8_t a,
                                                                   matx_sparse_pattern_t* out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_pattern_destroy_i8(matx_sparse_pattern_t* p);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_find_positions_i8(matx_sparse_pattern_t p, matx_int_t n,
                                                                 const matx_int_t* rows,
                                                                 const matx_int_t* cols, matx_int_t* slots);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_update_indexed_d_i8(matx_coo_d_i8_t a, matx_int_t n,
                                                                   const matx_int_t* slots,
                                                                   const double* values);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_update_indexed_z_i8(matx_coo_z_i8_t a, matx_int_t n,
                                                                   const matx_int_t* slots,
                                                                   const matx_complex_d_t* values);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_add_indexed_d_i8(matx_coo_d_i8_t a, matx_int_t n,
                                                                const matx_int_t* slots,
                                                                const double* values);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_add_indexed_z_i8(matx_coo_z_i8_t a, matx_int_t n,
                                                                const matx_int_t* slots,
                                                                const matx_complex_d_t* values);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_zero_values_d_i8(matx_coo_d_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_zero_values_z_i8(matx_coo_z_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_sum_duplicates_d_i8(matx_coo_d_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_sum_duplicates_z_i8(matx_coo_z_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_remove_zeros_d_i8(matx_coo_d_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_remove_zeros_z_i8(matx_coo_z_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_sort_indices_d_i8(matx_coo_d_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_sort_indices_z_i8(matx_coo_z_i8_t a);
MATX_SPARSE_BLAS_API matx_status_t matx_permutation_inverse_i8(matx_int_t n, const matx_int_t* p,
                                                               matx_int_t* inv);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_permute_d_i8(matx_coo_d_i8_t a, const matx_int_t* r,
                                                            const matx_int_t* c, matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_permute_z_i8(matx_coo_z_i8_t a, const matx_int_t* r,
                                                            const matx_int_t* c, matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_symperm_d_i8(matx_coo_d_i8_t a, const matx_int_t* p,
                                                            matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_symperm_z_i8(matx_coo_z_i8_t a, const matx_int_t* p,
                                                            matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_delete_rows_d_i8(matx_coo_d_i8_t a, matx_int_t n,
                                                                const matx_int_t* idx, matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_delete_rows_z_i8(matx_coo_z_i8_t a, matx_int_t n,
                                                                const matx_int_t* idx, matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_delete_cols_d_i8(matx_coo_d_i8_t a, matx_int_t n,
                                                                const matx_int_t* idx, matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_delete_cols_z_i8(matx_coo_z_i8_t a, matx_int_t n,
                                                                const matx_int_t* idx, matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_bmat_d_i8(matx_int_t m, matx_int_t n, matx_int_t nb,
                                                         const matx_int_t* r, const matx_int_t* c,
                                                         matx_coo_d_i8_t const* a, matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_bmat_z_i8(matx_int_t m, matx_int_t n, matx_int_t nb,
                                                         const matx_int_t* r, const matx_int_t* c,
                                                         matx_coo_z_i8_t const* a, matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_get_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_int_t m, matx_int_t n,
                                                              matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_get_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_int_t m, matx_int_t n,
                                                              matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_set_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_coo_d_i8_t b);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_set_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_coo_z_i8_t b);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_add_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_coo_d_i8_t b);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_add_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c,
                                                              matx_coo_z_i8_t b);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_hstack_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a,
                                                           matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_hstack_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a,
                                                           matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_vstack_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a,
                                                           matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_vstack_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a,
                                                           matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_block_diag_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a,
                                                               matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_block_diag_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a,
                                                               matx_coo_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_sparse_complex_to_real_block_z_i8(matx_coo_z_i8_t a,
                                                                          matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_dense_complex_to_real_block_z_i8(matx_dense_z_i8_t a,
                                                                         matx_dense_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_ex_d_i8(const matx_sparse_backend_t* b, matx_trans_t op,
                                                     double alpha, matx_coo_d_i8_t a, matx_vec_d_i8_t x,
                                                     double beta, matx_vec_d_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmv_ex_z_i8(const matx_sparse_backend_t* b, matx_trans_t op,
                                                     matx_complex_d_t alpha, matx_coo_z_i8_t a,
                                                     matx_vec_z_i8_t x, matx_complex_d_t beta,
                                                     matx_vec_z_i8_t y);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_ex_d_i8(const matx_sparse_backend_t* backend, matx_trans_t op,
                                                     matx_trans_t other, double alpha, matx_coo_d_i8_t a,
                                                     matx_dense_d_i8_t b, double beta, matx_dense_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_spmm_ex_z_i8(const matx_sparse_backend_t* backend, matx_trans_t op,
                                                     matx_trans_t other, matx_complex_d_t alpha,
                                                     matx_coo_z_i8_t a, matx_dense_z_i8_t b,
                                                     matx_complex_d_t beta, matx_dense_z_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_ex_d_i8(const matx_sparse_backend_t* backend, matx_trans_t op,
                                                       matx_trans_t other, double alpha, matx_coo_d_i8_t a,
                                                       matx_coo_d_i8_t b, double beta, matx_coo_d_i8_t out);
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_ex_z_i8(const matx_sparse_backend_t* backend, matx_trans_t op,
                                                       matx_trans_t other, matx_complex_d_t alpha,
                                                       matx_coo_z_i8_t a, matx_coo_z_i8_t b,
                                                       matx_complex_d_t beta, matx_coo_z_i8_t out);
#ifdef __cplusplus
}
#endif
