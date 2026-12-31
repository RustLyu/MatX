#pragma once
#include "matx/matx_func.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Angles are radians. Gather uses y->n indices, scatter uses x->n.
Repeated scatter destinations are processed in input order. */
MATX_VEC_BLAS_API matx_status_t matx_vec_arg_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_abs2_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_cis_d_i8(matx_vec_d_i8_t x, matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_wrap_angle_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_reciprocal_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_reciprocal_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_polar_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b, matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_cartesian_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b,
                                                        matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_atan2_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_mul_conj_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t b,
                                                       matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_sincos_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t s, matx_vec_d_i8_t c);
MATX_VEC_BLAS_API matx_status_t matx_vec_unwrap_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_gather_d_i8(matx_vec_d_i8_t x, const matx_int_t* index,
                                                     matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_gather_z_i8(matx_vec_z_i8_t x, const matx_int_t* index,
                                                     matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_permute_d_i8(matx_vec_d_i8_t x, const matx_int_t* index,
                                                      matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_permute_z_i8(matx_vec_z_i8_t x, const matx_int_t* index,
                                                      matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_d_i8(matx_vec_d_i8_t x, const matx_int_t* index,
                                                      matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_z_i8(matx_vec_z_i8_t x, const matx_int_t* index,
                                                      matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_add_d_i8(matx_vec_d_i8_t x, const matx_int_t* index,
                                                          matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_add_z_i8(matx_vec_z_i8_t x, const matx_int_t* index,
                                                          matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_sub_d_i8(matx_vec_d_i8_t x, const matx_int_t* index,
                                                          matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_scatter_sub_z_i8(matx_vec_z_i8_t x, const matx_int_t* index,
                                                          matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_indexed_axpy_d_i8(double alpha, matx_vec_d_i8_t x,
                                                           const matx_int_t* index, matx_vec_d_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_indexed_axpy_z_i8(matx_complex_d_t alpha, matx_vec_z_i8_t x,
                                                           const matx_int_t* index, matx_vec_z_i8_t y);
MATX_VEC_BLAS_API matx_status_t matx_vec_masked_fill_d_i8(matx_vec_d_i8_t y, const bool* mask, double value);
MATX_VEC_BLAS_API matx_status_t matx_vec_masked_fill_z_i8(matx_vec_z_i8_t y, const bool* mask,
                                                          matx_complex_d_t value);
MATX_VEC_BLAS_API matx_status_t matx_vec_complex_to_real_block_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y);
#ifdef __cplusplus
}
#endif
