#pragma once
#include "matx/matx_dense_solve.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All raw matrices are column-major. H denotes conjugate transpose.
Sylvester solves AX + XB = C. Lyapunov solves AX + XA^H + Q = 0 or
AXA^H - X + Q = 0. Riccati outputs X and the stabilizing gain K. */

MATX_DENSE_SOLVE_API matx_status_t matx_sylvester_d_i8(matx_int_t m, matx_int_t n, const double* a,
                                                       const double* b, const double* c, double* x);
MATX_DENSE_SOLVE_API matx_status_t matx_sylvester_z_i8(matx_int_t m, matx_int_t n, const matx_complex_d_t* a,
                                                       const matx_complex_d_t* b, const matx_complex_d_t* c,
                                                       matx_complex_d_t* x);
MATX_DENSE_SOLVE_API matx_status_t matx_lyapunov_d_i8(matx_int_t n, const double* a, const double* q,
                                                      double* x);
MATX_DENSE_SOLVE_API matx_status_t matx_lyapunov_z_i8(matx_int_t n, const matx_complex_d_t* a,
                                                      const matx_complex_d_t* q, matx_complex_d_t* x);
MATX_DENSE_SOLVE_API matx_status_t matx_discrete_lyapunov_d_i8(matx_int_t n, const double* a, const double* q,
                                                               double* x);
MATX_DENSE_SOLVE_API matx_status_t matx_discrete_lyapunov_z_i8(matx_int_t n, const matx_complex_d_t* a,
                                                               const matx_complex_d_t* q,
                                                               matx_complex_d_t* x);
MATX_DENSE_SOLVE_API matx_status_t matx_care_d_i8(matx_int_t n, matx_int_t inputs, const double* a,
                                                  const double* b, const double* q, const double* r,
                                                  double* x, double* gain);
MATX_DENSE_SOLVE_API matx_status_t matx_care_z_i8(matx_int_t n, matx_int_t inputs, const matx_complex_d_t* a,
                                                  const matx_complex_d_t* b, const matx_complex_d_t* q,
                                                  const matx_complex_d_t* r, matx_complex_d_t* x,
                                                  matx_complex_d_t* gain);
MATX_DENSE_SOLVE_API matx_status_t matx_dare_d_i8(matx_int_t n, matx_int_t inputs, const double* a,
                                                  const double* b, const double* q, const double* r,
                                                  double* x, double* gain);
MATX_DENSE_SOLVE_API matx_status_t matx_dare_z_i8(matx_int_t n, matx_int_t inputs, const matx_complex_d_t* a,
                                                  const matx_complex_d_t* b, const matx_complex_d_t* q,
                                                  const matx_complex_d_t* r, matx_complex_d_t* x,
                                                  matx_complex_d_t* gain);
/* C (i omega E - A)^-1 B + D. NULL E means identity, NULL D means zero. */
MATX_DENSE_SOLVE_API matx_status_t matx_frequency_response_d_i8(
    matx_int_t n, matx_int_t inputs, matx_int_t outputs, const double* a, const double* b, const double* c,
    const double* d, const double* e, matx_int_t count, const double* omega, matx_complex_d_t* response);
/* C (i omega E - A)^-1 B + D. NULL E means identity, NULL D means zero. */
MATX_DENSE_SOLVE_API matx_status_t matx_frequency_response_z_i8(
    matx_int_t n, matx_int_t inputs, matx_int_t outputs, const matx_complex_d_t* a, const matx_complex_d_t* b,
    const matx_complex_d_t* c, const matx_complex_d_t* d, const matx_complex_d_t* e, matx_int_t count,
    const double* omega, matx_complex_d_t* response);
/* Continuous stable systems. hankel_values holds n singular values. */
MATX_DENSE_SOLVE_API matx_status_t matx_balanced_truncation_d_i8(matx_int_t n, matx_int_t inputs,
                                                                 matx_int_t outputs, matx_int_t order,
                                                                 const double* a, const double* b,
                                                                 const double* c, double* ar, double* br,
                                                                 double* cr, double* hankel_values);
/* Continuous stable systems. hankel_values holds n singular values. */
MATX_DENSE_SOLVE_API matx_status_t matx_balanced_truncation_z_i8(
    matx_int_t n, matx_int_t inputs, matx_int_t outputs, matx_int_t order, const matx_complex_d_t* a,
    const matx_complex_d_t* b, const matx_complex_d_t* c, matx_complex_d_t* ar, matx_complex_d_t* br,
    matx_complex_d_t* cr, double* hankel_values);
MATX_DENSE_SOLVE_API matx_status_t matx_sqrtm_d_i8(matx_int_t n, const double* a, matx_complex_d_t* out);
MATX_DENSE_SOLVE_API matx_status_t matx_sqrtm_z_i8(matx_int_t n, const matx_complex_d_t* a,
                                                   matx_complex_d_t* out);
MATX_DENSE_SOLVE_API matx_status_t matx_logm_d_i8(matx_int_t n, const double* a, matx_complex_d_t* out);
MATX_DENSE_SOLVE_API matx_status_t matx_logm_z_i8(matx_int_t n, const matx_complex_d_t* a,
                                                  matx_complex_d_t* out);
#ifdef __cplusplus
}
#endif
