#pragma once
#include "matx/matx_sparse_analysis.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All callbacks must return MATX_OK after filling the output. Matrices use
column-major storage. One context is shared by the residual and Jacobian. */
typedef matx_status_t (*matx_function_d_t)(void*, matx_int_t n, const double* x, double* out);
typedef matx_status_t (*matx_parametric_d_t)(void*, matx_int_t n, double parameter, const double* x,
                                             double* out);
typedef enum {
    MATX_NEWTON,
    MATX_DAMPED_NEWTON,
    MATX_BROYDEN,
    MATX_NEWTON_KRYLOV,
    MATX_FIXED_POINT,
    MATX_ANDERSON
} matx_nonlinear_method_t;
typedef struct {
    matx_nonlinear_method_t method;
    matx_int_t max_iterations, krylov_dimension;
    double atol, rtol, fd_step, min_damping;
} matx_nonlinear_options_t;
typedef struct {
    matx_int_t iterations, evaluations, jacobians;
    double residual_norm;
    bool converged;
} matx_nonlinear_result_t;
/* F(t,x,xdot)=0. Optional Jacobian computes Fx + cj Fxdot, column-major.
For an ODE the callback returns f(t,x). Time steps must be positive. */
typedef matx_status_t (*matx_dae_d_t)(void*, matx_int_t, double, const double*, const double*, double*);
typedef matx_status_t (*matx_dae_jac_d_t)(void*, matx_int_t, double, const double*, const double*, double,
                                          double*);
typedef matx_status_t (*matx_ode_d_t)(void*, matx_int_t, double, const double*, double*);
typedef matx_status_t (*matx_event_d_t)(void*, matx_int_t, double, const double*, double*);
typedef enum {
    MATX_BACKWARD_EULER,
    MATX_TRAPEZOID,
    MATX_THETA,
    MATX_BDF2,
    MATX_TR_BDF2,
    MATX_RK4,
    MATX_ROSENBROCK_EULER,
    MATX_RADAU_IIA
} matx_time_method_t;
typedef struct {
    matx_time_method_t method;
    double theta;
    matx_nonlinear_options_t nonlinear;
} matx_step_options_t;
typedef struct {
    double time, last_step, suggested_step;
    matx_int_t accepted, rejected;
    bool event;
} matx_time_result_t;

MATX_SPARSE_SOLVE_API matx_status_t matx_nonlinear_options_default_i8(matx_nonlinear_options_t* o);
MATX_SPARSE_SOLVE_API matx_status_t matx_jacobian_fd_d_i8(matx_int_t n, matx_function_d_t fn, void* ctx,
                                                          const double* x, double step, double* jac);
MATX_SPARSE_SOLVE_API matx_status_t matx_jacobian_vector_product_d_i8(matx_int_t n, matx_function_d_t fn,
                                                                      void* ctx, const double* x,
                                                                      const double* v, double step,
                                                                      double* y);
MATX_SPARSE_SOLVE_API matx_status_t matx_jacobian_check_d_i8(matx_int_t n, matx_function_d_t fn,
                                                             matx_function_d_t jac, void* ctx,
                                                             const double* x, double step, double* max_error,
                                                             matx_int_t* row, matx_int_t* col);
MATX_SPARSE_SOLVE_API matx_status_t matx_jacobian_coloring_i8(matx_pattern_view_t p, matx_int_t* colors,
                                                              matx_int_t* count);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_jacobian_fd_d_i8(matx_coo_d_i8_t jac, matx_function_d_t fn,
                                                                 void* ctx, const double* x, double step);
/* Fixed-point and Anderson methods take a map g(x). Other methods take F(x). */
MATX_SPARSE_SOLVE_API matx_status_t matx_nonlinear_solve_d_i8(matx_int_t n, matx_function_d_t fn,
                                                              matx_function_d_t jac, void* ctx, double* x,
                                                              const matx_nonlinear_options_t* options,
                                                              matx_nonlinear_result_t* info);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_newton_d_i8(const matx_sparse_linsolve_t* ls,
                                                            matx_coo_d_i8_t pattern, matx_function_d_t fn,
                                                            void* ctx, double* x,
                                                            const matx_nonlinear_options_t* options,
                                                            matx_nonlinear_result_t* info);
/* Reusable real Newton plan. Creation copies the solver and square COO pattern
 * (no duplicate coordinates). Keep the allocator context alive until destruction.
 * Use a separate plan for concurrent solves and recreate it on topology changes.
 * Initialize *out to NULL. Destroy clears the handle.
 * jac may be NULL for colored central differences. Otherwise write one value
 * per original COO entry, in input order, using the same context as fn.
 * Each correction refreshes the numeric factor. Only convergence commits x. */
typedef struct matx_sparse_newton_plan_d_i8* matx_sparse_newton_plan_d_i8_t;
typedef matx_status_t (*matx_sparse_jacobian_d_i8_t)(void* ctx, matx_int_t n, const double* x,
                                                      matx_int_t nnz, double* values);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_newton_plan_create_d_i8(
    const matx_sparse_linsolve_t* ls, matx_coo_d_i8_t pattern, matx_sparse_newton_plan_d_i8_t* out);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_newton_plan_solve_d_i8(
    matx_sparse_newton_plan_d_i8_t plan, matx_function_d_t fn, matx_sparse_jacobian_d_i8_t jac,
    void* ctx, double* x, const matx_nonlinear_options_t* options, matx_nonlinear_result_t* info);
MATX_SPARSE_SOLVE_API matx_status_t matx_sparse_newton_plan_destroy_d_i8(matx_sparse_newton_plan_d_i8_t* plan);
MATX_SPARSE_SOLVE_API matx_status_t matx_continuation_d_i8(matx_int_t n, matx_parametric_d_t fn, void* ctx,
                                                           double start, double end, matx_int_t steps,
                                                           double* x, const matx_nonlinear_options_t* options,
                                                           matx_nonlinear_result_t* info);
MATX_SPARSE_SOLVE_API matx_status_t matx_step_options_default_i8(matx_step_options_t* o);
/* Solve for differential derivatives and algebraic values, keeping the remaining entries fixed. */
MATX_SPARSE_SOLVE_API matx_status_t matx_dae_consistent_d_i8(matx_int_t n, matx_dae_d_t fn, void* ctx,
                                                             double t, const bool* differential, double* x,
                                                             double* dx, const matx_nonlinear_options_t* opts,
                                                             matx_nonlinear_result_t* info);
/* BDF2 uses x(t-previous_h). NULL history starts with backward Euler. */
MATX_SPARSE_SOLVE_API matx_status_t matx_dae_step_d_i8(matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac,
                                                       void* ctx, double t, double h, const double* previous,
                                                       double previous_h, double* x, double* dx,
                                                       const matx_step_options_t* options);
MATX_SPARSE_SOLVE_API matx_status_t matx_ode_step_d_i8(matx_int_t n, matx_ode_d_t fn, void* ctx, double t,
                                                       double h, const double* previous, double previous_h,
                                                       double* x, const matx_step_options_t* options);
MATX_SPARSE_SOLVE_API matx_status_t
matx_dae_integrate_d_i8(matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx, matx_event_d_t event,
                        double t, double end, double h, double atol, double rtol, matx_int_t max_steps,
                        double* x, double* dx, const matx_step_options_t* options, matx_time_result_t* info);
/* event_xtol limits the absolute time bracket width, not the global solution error.
   Zero requests refinement to floating point resolution, as in matx_dae_integrate_d. */
MATX_SPARSE_SOLVE_API matx_status_t matx_dae_integrate_ex_d_i8(
    matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx, matx_event_d_t event, double t,
    double end, double h, double atol, double rtol, double event_xtol, matx_int_t max_steps, double* x,
    double* dx, const matx_step_options_t* options, matx_time_result_t* info);
#ifdef __cplusplus
}
#endif
