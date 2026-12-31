#pragma once
#include "matx/matx_sparse_solve.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Opaque operators own the expression tree. Callback contexts, COO arrays,
solver and LU factors are borrowed. Keep their shapes and lifetimes stable.
Initialize result handles to NULL. Input/output arrays are column-major. */
typedef struct matx_op_d* matx_linear_operator_d_t;
typedef matx_status_t (*matx_apply_d_t)(void* context, matx_trans_t op, const double* x, double* y);
typedef struct matx_op_z* matx_linear_operator_z_t;
typedef matx_status_t (*matx_apply_z_t)(void* context, matx_trans_t op, const matx_complex_d_t* x,
                                        matx_complex_d_t* y);

MATX_SPARSE_SOLVE_API matx_status_t matx_operator_create_d_i8(matx_int_t rows, matx_int_t cols,
                                                              matx_apply_d_t fn, void* ctx,
                                                              matx_linear_operator_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_create_z_i8(matx_int_t rows, matx_int_t cols,
                                                              matx_apply_z_t fn, void* ctx,
                                                              matx_linear_operator_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_from_coo_d_i8(matx_coo_d_i8_t a,
                                                                matx_linear_operator_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_from_coo_z_i8(matx_coo_z_i8_t a,
                                                                matx_linear_operator_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_apply_d_i8(matx_linear_operator_d_t a, matx_trans_t op,
                                                             const double* x, double* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_apply_z_i8(matx_linear_operator_z_t a, matx_trans_t op,
                                                             const matx_complex_d_t* x, matx_complex_d_t* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_apply_matrix_d_i8(matx_linear_operator_d_t a,
                                                                    matx_trans_t op, matx_int_t nrhs,
                                                                    const double* x, double* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_apply_matrix_z_i8(matx_linear_operator_z_t a,
                                                                    matx_trans_t op, matx_int_t nrhs,
                                                                    const matx_complex_d_t* x,
                                                                    matx_complex_d_t* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_destroy_d_i8(matx_linear_operator_d_t* a);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_destroy_z_i8(matx_linear_operator_z_t* a);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_add_d_i8(matx_linear_operator_d_t a,
                                                           matx_linear_operator_d_t b,
                                                           matx_linear_operator_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_add_z_i8(matx_linear_operator_z_t a,
                                                           matx_linear_operator_z_t b,
                                                           matx_linear_operator_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_compose_d_i8(matx_linear_operator_d_t a,
                                                               matx_linear_operator_d_t b,
                                                               matx_linear_operator_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_compose_z_i8(matx_linear_operator_z_t a,
                                                               matx_linear_operator_z_t b,
                                                               matx_linear_operator_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_scale_d_i8(double alpha, matx_linear_operator_d_t a,
                                                             matx_linear_operator_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_scale_z_i8(matx_complex_d_t alpha,
                                                             matx_linear_operator_z_t a,
                                                             matx_linear_operator_z_t* out);
/* Creates the operator a - b inv(d) c. Supply the LU factor of d. */
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_schur_operator_d_i8(matx_coo_d_i8_t a, matx_coo_d_i8_t b,
                                                                    matx_coo_d_i8_t c,
                                                                    const matx_sparse_linsolve_t* ls,
                                                                    matx_factor_sparse_d_i8_t* factor_d,
                                                                    matx_linear_operator_d_t* out);
/* Creates the operator a - b inv(d) c. Supply the LU factor of d. */
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_schur_operator_z_i8(matx_coo_z_i8_t a, matx_coo_z_i8_t b,
                                                                    matx_coo_z_i8_t c,
                                                                    const matx_sparse_linsolve_t* ls,
                                                                    matx_factor_sparse_z_i8_t* factor_d,
                                                                    matx_linear_operator_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_materialize_d_i8(matx_linear_operator_d_t a, double* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_materialize_z_i8(matx_linear_operator_z_t a,
                                                                   matx_complex_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_block_solve_d_i8(matx_coo_d_i8_t b, matx_coo_d_i8_t c,
                                                                 const matx_sparse_linsolve_t* ls,
                                                                 matx_factor_sparse_d_i8_t* factor_d,
                                                                 matx_factor_sparse_d_i8_t* factor_s,
                                                                 const double* rhs1, const double* rhs2,
                                                                 double* x, double* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_block_solve_z_i8(
    matx_coo_z_i8_t b, matx_coo_z_i8_t c, const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_z_i8_t* factor_d, matx_factor_sparse_z_i8_t* factor_s, const matx_complex_d_t* rhs1,
    const matx_complex_d_t* rhs2, matx_complex_d_t* x, matx_complex_d_t* y);
#ifdef __cplusplus
}
#endif
