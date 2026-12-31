#pragma once
#include "matx/matx_dense_solve.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Column-major Jacobians. Callbacks return objective and gradient or
residual and Jacobian at the supplied point. NULL bounds mean unbounded. */
typedef matx_status_t (*matx_objective_d_t)(void*, matx_int_t, const double*, double*, double*);
typedef matx_status_t (*matx_residual_jac_d_t)(void*, matx_int_t, matx_int_t, const double*, double*,
                                               double*);
typedef struct {
    matx_int_t iterations, evaluations;
    double objective, gradient_norm;
    bool converged;
} matx_opt_result_t;
MATX_DENSE_SOLVE_API matx_status_t matx_weighted_lstsq_d_i8(matx_int_t m, matx_int_t n, const double* a,
                                                            const double* b, const double* weights, double* x,
                                                            matx_int_t* rank);
MATX_DENSE_SOLVE_API matx_status_t matx_constrained_lstsq_d_i8(matx_int_t m, matx_int_t n, matx_int_t p,
                                                               const double* a, const double* b,
                                                               const double* constraints,
                                                               const double* target, double* x);
MATX_DENSE_SOLVE_API matx_status_t matx_minimize_bfgs_d_i8(matx_int_t n, matx_objective_d_t fn, void* ctx,
                                                           const double* lower, const double* upper,
                                                           double tolerance, matx_int_t limit, double* x,
                                                           matx_opt_result_t* result);
MATX_DENSE_SOLVE_API matx_status_t matx_nonlinear_lstsq_d_i8(matx_int_t m, matx_int_t n,
                                                             matx_residual_jac_d_t fn, void* ctx,
                                                             const double* lower, const double* upper,
                                                             double tolerance, matx_int_t limit, double* x,
                                                             matx_opt_result_t* result);
#ifdef __cplusplus
}
#endif
