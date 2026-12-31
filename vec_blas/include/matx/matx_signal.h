#pragma once
#include "matx/matx_func.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Raw vectors are contiguous. Real transforms use n/2+1 complex bins.
All inverse transforms include 1/n. Interpolation rejects extrapolation. */
typedef enum { MATX_INTERP_LINEAR, MATX_INTERP_NATURAL_CUBIC, MATX_INTERP_PCHIP } matx_interp_method_t;
typedef enum { MATX_ROOT_BISECTION, MATX_ROOT_SECANT, MATX_ROOT_BRENT } matx_root_method_t;
typedef enum { MATX_QUAD_TRAPEZOID, MATX_QUAD_SIMPSON, MATX_QUAD_GAUSS_LEGENDRE } matx_quad_method_t;
typedef double (*matx_scalar_fn_t)(void* ctx, double x);

MATX_VEC_BLAS_API matx_status_t matx_fft_z_i8(matx_int_t n, const matx_complex_d_t* x, matx_complex_d_t* y);
MATX_VEC_BLAS_API matx_status_t matx_ifft_z_i8(matx_int_t n, const matx_complex_d_t* x, matx_complex_d_t* y);
MATX_VEC_BLAS_API matx_status_t matx_rfft_d_i8(matx_int_t n, const double* x, matx_complex_d_t* y);
MATX_VEC_BLAS_API matx_status_t matx_irfft_d_i8(matx_int_t n, const matx_complex_d_t* bins, double* y);
MATX_VEC_BLAS_API matx_status_t matx_interp1_d_i8(matx_interp_method_t method, matx_int_t n, const double* x,
                                                  const double* y, matx_int_t count, const double* query,
                                                  double* out);
MATX_VEC_BLAS_API matx_status_t matx_root_d_i8(matx_root_method_t method, matx_scalar_fn_t fn, void* ctx,
                                               double a, double b, double xtol, matx_int_t max_iter,
                                               double* root);
MATX_VEC_BLAS_API matx_status_t matx_quadrature_d_i8(matx_quad_method_t method, matx_scalar_fn_t fn,
                                                     void* ctx, double a, double b, matx_int_t panels,
                                                     double* integral);
MATX_VEC_BLAS_API matx_status_t matx_toeplitz_d_i8(matx_int_t m, matx_int_t n, const double* first_col,
                                                   const double* first_row, double* out);
MATX_VEC_BLAS_API matx_status_t matx_toeplitz_z_i8(matx_int_t m, matx_int_t n,
                                                   const matx_complex_d_t* first_col,
                                                   const matx_complex_d_t* first_row, matx_complex_d_t* out);
MATX_VEC_BLAS_API matx_status_t matx_hankel_d_i8(matx_int_t m, matx_int_t n, const double* first_col,
                                                 const double* last_row, double* out);
MATX_VEC_BLAS_API matx_status_t matx_hankel_z_i8(matx_int_t m, matx_int_t n,
                                                 const matx_complex_d_t* first_col,
                                                 const matx_complex_d_t* last_row, matx_complex_d_t* out);
MATX_VEC_BLAS_API matx_status_t matx_vandermonde_d_i8(matx_int_t m, matx_int_t n, const double* nodes,
                                                      double* out);
MATX_VEC_BLAS_API matx_status_t matx_vandermonde_z_i8(matx_int_t m, matx_int_t n,
                                                      const matx_complex_d_t* nodes, matx_complex_d_t* out);
#ifdef __cplusplus
}
#endif
