#pragma once
#include "matx/matx_operator.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All arrays use zero-based indices and column-major order. Factor handles
must start as NULL. QR accepts full-column-rank matrices with rows >= cols.
LDL reads the lower triangle of a symmetric/Hermitian matrix. */
typedef struct matx_decomp_d* matx_decomp_d_t;
typedef struct matx_decomp_z* matx_decomp_z_t;
typedef enum { MATX_GRAPH_AMD, MATX_GRAPH_COLAMD, MATX_GRAPH_RCM } matx_graph_order_t;
typedef struct {
    matx_int_t rows, cols, nnz;
    const matx_int_t* row;
    const matx_int_t* col;
} matx_pattern_view_t;
typedef struct {
    matx_int_t positive, negative, zero;
} matx_inertia_t;

MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_selected_d_i8(const matx_sparse_linsolve_t* ls,
                                                                      matx_factor_sparse_d_i8_t* f,
                                                                      matx_int_t n, matx_int_t count,
                                                                      const matx_int_t* rows,
                                                                      const matx_int_t* cols, double* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_selected_z_i8(
    const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f, matx_int_t n, matx_int_t count,
    const matx_int_t* rows, const matx_int_t* cols, matx_complex_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_diag_d_i8(const matx_sparse_linsolve_t* ls,
                                                                  matx_factor_sparse_d_i8_t* f, matx_int_t n,
                                                                  double* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_diag_z_i8(const matx_sparse_linsolve_t* ls,
                                                                  matx_factor_sparse_z_i8_t* f, matx_int_t n,
                                                                  matx_complex_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_columns_d_i8(const matx_sparse_linsolve_t* ls,
                                                                     matx_factor_sparse_d_i8_t* f,
                                                                     matx_int_t n, matx_int_t count,
                                                                     const matx_int_t* cols, double* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inverse_columns_z_i8(const matx_sparse_linsolve_t* ls,
                                                                     matx_factor_sparse_z_i8_t* f,
                                                                     matx_int_t n, matx_int_t count,
                                                                     const matx_int_t* cols,
                                                                     matx_complex_d_t* out);
/* Solve (A + alpha U V^H)x = rhs without modifying the LU factor. */
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_low_rank_update_d_i8(
    const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f, matx_int_t n, matx_int_t rank,
    const double* u, const double* v, double alpha, const double* rhs, double* out);
/* Solve (A + alpha U V^H)x = rhs without modifying the LU factor. */
MATX_SPARSE_SOLVE_API matx_status_t
matx_solve_low_rank_update_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f, matx_int_t n,
                                matx_int_t rank, const matx_complex_d_t* u, const matx_complex_d_t* v,
                                matx_complex_d_t alpha, const matx_complex_d_t* rhs, matx_complex_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_rank1_update_d_i8(const matx_sparse_linsolve_t* ls,
                                                                 matx_factor_sparse_d_i8_t* f, matx_int_t n,
                                                                 const double* u, const double* v,
                                                                 double alpha, const double* rhs,
                                                                 double* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_rank1_update_z_i8(
    const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f, matx_int_t n, const matx_complex_d_t* u,
    const matx_complex_d_t* v, matx_complex_d_t alpha, const matx_complex_d_t* rhs, matx_complex_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_residual_d_i8(matx_coo_d_i8_t a, const double* x,
                                                              const double* rhs, double* residual,
                                                              double* backward_error);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_residual_z_i8(matx_coo_z_i8_t a, const matx_complex_d_t* x,
                                                              const matx_complex_d_t* rhs,
                                                              matx_complex_d_t* residual,
                                                              double* backward_error);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_equilibrate_d_i8(matx_coo_d_i8_t a, double* rows,
                                                                 double* cols);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_equilibrate_z_i8(matx_coo_z_i8_t a, double* rows,
                                                                 double* cols);
MATX_SPARSE_SOLVE_API matx_status_t matx_connected_components_i8(matx_pattern_view_t p, matx_int_t* labels,
                                                                 matx_int_t* count);
MATX_SPARSE_SOLVE_API matx_status_t matx_strongly_connected_components_i8(matx_pattern_view_t p,
                                                                          matx_int_t* labels,
                                                                          matx_int_t* count);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_order_i8(matx_pattern_view_t p, matx_graph_order_t order,
                                                         matx_int_t* perm);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_maximum_matching_i8(matx_pattern_view_t p,
                                                                    matx_int_t* row_to_col,
                                                                    matx_int_t* col_to_row, matx_int_t* rank);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_structural_rank_i8(matx_pattern_view_t p, matx_int_t* rank);
/* Block boundaries require min(rows,cols)+3 slots. */
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_dmperm_i8(matx_pattern_view_t p, matx_int_t* rows,
                                                          matx_int_t* cols, matx_int_t* row_blocks,
                                                          matx_int_t* col_blocks, matx_int_t* nb);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_btf_i8(matx_pattern_view_t p, matx_int_t* rows,
                                                       matx_int_t* cols, matx_int_t* blocks, matx_int_t* nb);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_expm_multiply_d_i8(matx_linear_operator_d_t op, double time,
                                                                     const double* x, double* y,
                                                                     double tolerance, matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_expm_multiply_z_i8(matx_linear_operator_z_t op, double time,
                                                                     const matx_complex_d_t* x,
                                                                     matx_complex_d_t* y, double tolerance,
                                                                     matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_expm_multiply_d_i8(matx_coo_d_i8_t a, double time,
                                                                   const double* x, double* y,
                                                                   double tolerance, matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_expm_multiply_z_i8(matx_coo_z_i8_t a, double time,
                                                                   const matx_complex_d_t* x,
                                                                   matx_complex_d_t* y, double tolerance,
                                                                   matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_qr_factor_d_i8(matx_coo_d_i8_t a, matx_decomp_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_qr_factor_z_i8(matx_coo_z_i8_t a, matx_decomp_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_ldl_factor_d_i8(matx_coo_d_i8_t a, matx_decomp_d_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_ldl_factor_z_i8(matx_coo_z_i8_t a, matx_decomp_z_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_factor_solve_d_i8(matx_decomp_d_t f, matx_int_t nrhs,
                                                                  const double* rhs, double* x);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_factor_solve_z_i8(matx_decomp_z_t f, matx_int_t nrhs,
                                                                  const matx_complex_d_t* rhs,
                                                                  matx_complex_d_t* x);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inertia_d_i8(matx_decomp_d_t f, matx_inertia_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_inertia_z_i8(matx_decomp_z_t f, matx_inertia_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_decomp_destroy_d_i8(matx_decomp_d_t* f);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_decomp_destroy_z_i8(matx_decomp_z_t* f);
#ifdef __cplusplus
}
#endif
