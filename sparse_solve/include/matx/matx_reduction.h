#pragma once
#include "matx/matx_operator.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Column-major raw arrays. Basis has n*order elements and projected has
order*order elements. Operators for least squares and SVD must implement
MATX_CONJ_TRANS (MATX_TRANS for real). */
typedef struct {
    matx_int_t iterations;
    double residual_norm, normal_residual_norm;
    bool converged;
} matx_ls_result_t;

MATX_SPARSE_SOLVE_API matx_status_t matx_arnoldi_d_i8(matx_linear_operator_d_t op, const double* seed,
                                                      matx_int_t order, double* basis, double* projected,
                                                      matx_int_t* actual);
MATX_SPARSE_SOLVE_API matx_status_t matx_arnoldi_z_i8(matx_linear_operator_z_t op,
                                                      const matx_complex_d_t* seed, matx_int_t order,
                                                      matx_complex_d_t* basis, matx_complex_d_t* projected,
                                                      matx_int_t* actual);
MATX_SPARSE_SOLVE_API matx_status_t matx_lanczos_d_i8(matx_linear_operator_d_t op, const double* seed,
                                                      matx_int_t order, double* basis, double* projected,
                                                      matx_int_t* actual);
MATX_SPARSE_SOLVE_API matx_status_t matx_lanczos_z_i8(matx_linear_operator_z_t op,
                                                      const matx_complex_d_t* seed, matx_int_t order,
                                                      matx_complex_d_t* basis, matx_complex_d_t* projected,
                                                      matx_int_t* actual);
MATX_SPARSE_SOLVE_API matx_status_t matx_project_model_d_i8(matx_linear_operator_d_t op, matx_int_t inputs,
                                                            matx_int_t outputs, matx_int_t order,
                                                            const double* b, const double* c,
                                                            const double* basis, double* ar, double* br,
                                                            double* cr);
MATX_SPARSE_SOLVE_API matx_status_t
matx_project_model_z_i8(matx_linear_operator_z_t op, matx_int_t inputs, matx_int_t outputs, matx_int_t order,
                        const matx_complex_d_t* b, const matx_complex_d_t* c, const matx_complex_d_t* basis,
                        matx_complex_d_t* ar, matx_complex_d_t* br, matx_complex_d_t* cr);
MATX_SPARSE_SOLVE_API matx_status_t matx_lsqr_d_i8(matx_linear_operator_d_t op, const double* b,
                                                   double tolerance, matx_int_t limit, double* x,
                                                   matx_ls_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_lsqr_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* b,
                                                   double tolerance, matx_int_t limit, matx_complex_d_t* x,
                                                   matx_ls_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_lsmr_d_i8(matx_linear_operator_d_t op, const double* b,
                                                   double tolerance, matx_int_t limit, double* x,
                                                   matx_ls_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_lsmr_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* b,
                                                   double tolerance, matx_int_t limit, matx_complex_d_t* x,
                                                   matx_ls_result_t* result);
/* Largest k positive singular values. U is m by k and V is n by k. */
MATX_SPARSE_SOLVE_API matx_status_t matx_svds_d_i8(matx_linear_operator_d_t op, matx_int_t k,
                                                   matx_int_t subspace, double tolerance, matx_int_t limit,
                                                   double* u, double* sigma, double* v, double* residuals);
/* Largest k positive singular values. U is m by k and V is n by k. */
MATX_SPARSE_SOLVE_API matx_status_t matx_svds_z_i8(matx_linear_operator_z_t op, matx_int_t k,
                                                   matx_int_t subspace, double tolerance, matx_int_t limit,
                                                   matx_complex_d_t* u, double* sigma, matx_complex_d_t* v,
                                                   double* residuals);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_phi_multiply_d_i8(matx_linear_operator_d_t op,
                                                                    matx_int_t order, double time,
                                                                    const double* x, double* y,
                                                                    double tolerance, matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_phi_multiply_z_i8(matx_linear_operator_z_t op,
                                                                    matx_int_t order, double time,
                                                                    const matx_complex_d_t* x,
                                                                    matx_complex_d_t* y, double tolerance,
                                                                    matx_int_t max_steps);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_sensitivity_d_i8(const matx_sparse_linsolve_t* ls,
                                                                matx_factor_sparse_d_i8_t* f, matx_int_t n,
                                                                const double* state,
                                                                matx_linear_operator_d_t da, const double* db,
                                                                double* dx);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_sensitivity_z_i8(const matx_sparse_linsolve_t* ls,
                                                                matx_factor_sparse_z_i8_t* f, matx_int_t n,
                                                                const matx_complex_d_t* state,
                                                                matx_linear_operator_z_t da,
                                                                const matx_complex_d_t* db,
                                                                matx_complex_d_t* dx);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_adjoint_d_i8(const matx_sparse_linsolve_t* ls,
                                                            matx_factor_sparse_d_i8_t* f, matx_int_t n,
                                                            const double* gradient, double* adjoint);
MATX_SPARSE_SOLVE_API matx_status_t matx_solve_adjoint_z_i8(const matx_sparse_linsolve_t* ls,
                                                            matx_factor_sparse_z_i8_t* f, matx_int_t n,
                                                            const matx_complex_d_t* gradient,
                                                            matx_complex_d_t* adjoint);
#ifdef __cplusplus
}
#endif
