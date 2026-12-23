#include "matx/matx_log.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_types_internal.h"
#include "matx_sparse_internal.h"

#include <limits.h>
#include <math.h>
#include <memory.h>
#include <stdint.h>
#include <stdlib.h>

#include "aoclsparse.h"
#include "aoclsparse_convert.h"
#include "aoclsparse_types.h"
_Static_assert(sizeof(aoclsparse_int) == sizeof(matx_int_t), "AOCL index ABI mismatch");
_Static_assert(sizeof(aoclsparse_double_complex) == sizeof(matx_complex_d_t), "AOCL complex ABI mismatch");
static matx_status_t ref_spmv_z_i8_aocl(matx_complex_d_t alpha,
                                        matx_coo_z_i8_t A,
                                        matx_vec_z_i8_t x,
                                        matx_complex_d_t beta,
                                        matx_vec_z_i8_t y)
{
    if (!A || !x || !y || A->ncols != x->n || A->nrows != y->n)
        return MATX_ERR_INVALID_ARG;
    if (x->stride != 1 || y->stride != 1 || x->data == y->data || !A->nnz)
        return matx_sparse_native().vt.spmv_z_i8(alpha, A, x, beta, y);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_z_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);
    aoclsparse_set_mat_diag_type(descr, aoclsparse_diag_type_non_unit);

    aoclsparse_double_complex a = {alpha.real, alpha.imag};
    aoclsparse_double_complex b = {beta.real, beta.imag};

    aoclsparse_status status = aoclsparse_zmv(aoclsparse_operation_none,
                                              &a,
                                              (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                              descr,
                                              (aoclsparse_double_complex*) x->data,
                                              &b,
                                              (aoclsparse_double_complex*) y->data);

    aoclsparse_destroy_mat_descr(descr);

    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_zmv error: %d", status);
        return MATX_ERR_INTERNAL;
    }

    return MATX_OK;
}

//    C = \alpha \, op(A) \, B + \beta \, C,
static matx_status_t ref_spmm_z_i8_aocl(matx_complex_d_t alpha,
                                        matx_coo_z_i8_t A,
                                        const matx_dense_z_i8_t B,
                                        matx_complex_d_t beta,
                                        matx_dense_z_i8_t C)
{
    if (!A || !B || !C || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols)
        return MATX_ERR_INVALID_ARG;
    if (B->layout != C->layout || B->data == C->data || !A->nnz)
        return matx_sparse_native().vt.spmm_z_i8(alpha, A, B, beta, C);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_z_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);

    aoclsparse_double_complex a = {alpha.real, alpha.imag};
    aoclsparse_double_complex b = {beta.real, beta.imag};

    aoclsparse_status status = aoclsparse_zcsrmm(aoclsparse_operation_none,
                                                 a,
                                                 (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 descr,
                                                 C->layout == MATX_COL_MAJOR ? aoclsparse_order_column : aoclsparse_order_row,
                                                 (aoclsparse_double_complex*) B->data,
                                                 B->ncols,
                                                 B->stride,
                                                 b,
                                                 (aoclsparse_double_complex*) C->data,
                                                 C->stride);
    aoclsparse_destroy_mat_descr(descr);
    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_zcsrmm error: %d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
}

// y = \alpha \, op(A) \, x + \beta \, y
static matx_status_t ref_spmv_d_i8_aocl(
    matx_double alpha, matx_coo_d_i8_t A, matx_vec_d_i8_t x, matx_double beta, matx_vec_d_i8_t y)
{
    if (!A || !x || !y || A->ncols != x->n || A->nrows != y->n)
        return MATX_ERR_INVALID_ARG;
    if (x->stride != 1 || y->stride != 1 || x->data == y->data || !A->nnz)
        return matx_sparse_native().vt.spmv_d_i8(alpha, A, x, beta, y);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_d_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);
    aoclsparse_set_mat_diag_type(descr, aoclsparse_diag_type_non_unit);

    aoclsparse_status status = aoclsparse_dmv(aoclsparse_operation_none,
                            &alpha,
                            (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                            descr,
                            x->data,
                            &beta,
                            y->data);
    aoclsparse_destroy_mat_descr(descr);
    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_dmv error: %d", status);
        return MATX_ERR_INTERNAL;
    }

    return MATX_OK;
}
//C = α * A * B + β * C
static matx_status_t ref_spmm_d_i8_aocl(matx_double alpha,
                                        matx_coo_d_i8_t A,
                                        matx_dense_d_i8_t B,
                                        matx_double beta,
                                        matx_dense_d_i8_t C)
{
    if (!A || !B || !C || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols)
        return MATX_ERR_INVALID_ARG;
    if (B->layout != C->layout || B->data == C->data || !A->nnz)
        return matx_sparse_native().vt.spmm_d_i8(alpha, A, B, beta, C);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_d_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);
    aoclsparse_set_mat_diag_type(descr, aoclsparse_diag_type_non_unit);

    aoclsparse_status status = aoclsparse_dcsrmm(aoclsparse_operation_none,
                                                 alpha,
                                                 (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 descr,
                                                 C->layout == MATX_COL_MAJOR ? aoclsparse_order_column : aoclsparse_order_row,
                                                 B->data,
                                                 B->ncols,
                                                 B->stride,
                                                 beta,
                                                 C->data,
                                                 C->stride);

    aoclsparse_destroy_mat_descr(descr);
    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_dcsrmm error: %d", status);
        return MATX_ERR_INTERNAL;
    }

    return MATX_OK;
}

// C := α · op(A) · op(B) + β · C
static matx_status_t ref_dsp2md_d_i8_aocl(
    matx_double alpha, matx_coo_d_i8_t A, matx_coo_d_i8_t B, matx_double beta, matx_dense_d_i8_t C)
{
    if (!A || !B || !C || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols)
        return MATX_ERR_INVALID_ARG;
    if (!A->nnz || !B->nnz)
        return matx_sparse_native().vt.dsp2md_d_i8(alpha, A, B, beta, C);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_d_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    if (MATX_HANDLE(B, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_d_i8(B) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);
    aoclsparse_set_mat_diag_type(descr, aoclsparse_diag_type_non_unit);

    aoclsparse_status status = aoclsparse_dsp2md(aoclsparse_operation_none,
                                                 descr,
                                                 (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 aoclsparse_operation_none,
                                                 descr,
                                                 (aoclsparse_matrix) MATX_HANDLE(B, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 alpha,
                                                 beta,
                                                 C->data,
                                                 C->layout == MATX_COL_MAJOR ? aoclsparse_order_column : aoclsparse_order_row,
                                                 C->stride);

    aoclsparse_destroy_mat_descr(descr);

    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_dsp2md error: %d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
}

// C := α · op(A) · op(B) + β · C
static matx_status_t ref_zsp2md_z_i8_aocl(matx_complex_d_t alpha,
                                          matx_coo_z_i8_t A,
                                          matx_coo_z_i8_t B,
                                          matx_complex_d_t beta,
                                          matx_dense_z_i8_t C)
{
    if (!A || !B || !C || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols)
        return MATX_ERR_INVALID_ARG;
    if (!A->nnz || !B->nnz)
        return matx_sparse_native().vt.zsp2md_z_i8(alpha, A, B, beta, C);

    if (MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_z_i8(A) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    if (MATX_HANDLE(B, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid <= 0) {
        if (coo_2_aocl_z_i8(B) != 0) {
            MATX_ERROR("%s: internal error", __func__);
            return MATX_ERR_INTERNAL;
        }
    }

    aoclsparse_mat_descr descr;
    if (aoclsparse_create_mat_descr(&descr) != aoclsparse_status_success)
        return MATX_ERR_OUT_OF_MEMORY;

    aoclsparse_set_mat_type(descr, aoclsparse_matrix_type_general);
    aoclsparse_set_mat_diag_type(descr, aoclsparse_diag_type_non_unit);

    aoclsparse_double_complex a = {alpha.real, alpha.imag};
    aoclsparse_double_complex b = {beta.real, beta.imag};

    aoclsparse_status status = aoclsparse_zsp2md(aoclsparse_operation_none,
                                                 descr,
                                                 (aoclsparse_matrix) MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 aoclsparse_operation_none,
                                                 descr,
                                                 (aoclsparse_matrix) MATX_HANDLE(B, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl,
                                                 a,
                                                 b,
                                                 (void*) C->data,
                                                 C->layout == MATX_COL_MAJOR ? aoclsparse_order_column : aoclsparse_order_row,
                                                 C->stride);

    aoclsparse_destroy_mat_descr(descr);

    if (status != aoclsparse_status_success) {
        MATX_ERROR("aoclsparse_zsp2md error: %d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
}

void matx_register_aocl(matx_sparse_backend_t* b)
{
    b->kind = MATX_SPARSE_BACKEND_AOCL_SPARSE;
    b->vt.spmm_z_i8 = ref_spmm_z_i8_aocl;
    b->vt.spmv_z_i8 = ref_spmv_z_i8_aocl;
    b->vt.spmm_d_i8 = ref_spmm_d_i8_aocl;
    b->vt.spmv_d_i8 = ref_spmv_d_i8_aocl;
    b->vt.dsp2md_d_i8 = ref_dsp2md_d_i8_aocl;
    b->vt.zsp2md_z_i8 = ref_zsp2md_z_i8_aocl;
}
