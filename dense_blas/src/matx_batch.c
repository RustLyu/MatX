#include "matx/matx_dense_compute.h"
#include "matx/matx_types_internal.h"
#include <string.h>
#include "matx/matx_backend.h"
#if MATX_BATCH_OPENMP
#include <omp.h>
static int batch_workers(matx_int64_t count, double work)
{
    bool enabled = false;
    if (count < 4 || work < 65536 || omp_in_parallel() ||
        matx_get_dynamic_threads(&enabled) != MATX_OK || !enabled ||
        matx_get_num_threads() != 1) return 1;
    int cap = omp_get_max_threads();
    return count < cap ? (int)count : cap;
}
#endif
#if MATX_ENABLE_BLIS
#include <blis.h>
#else
#include <cblas.h>
#endif

static int valid_op(matx_trans_t op)
{
    return op == MATX_NO_TRANS || op == MATX_TRANS || op == MATX_CONJ_TRANS;
}

static int valid_triangle(matx_uplo_t uplo, matx_diag_t diag)
{
    return (uplo == MATX_UPPER || uplo == MATX_LOWER) &&
           (diag == MATX_UNIT_DIAG || diag == MATX_NON_UNIT_DIAG);
}

static int valid_batch_stride(matx_int64_t count, matx_int64_t step, matx_int64_t ld,
                              matx_int64_t major, size_t bytes, int broadcast)
{
    if (count <= 0 || step < 0 || ld <= 0 || major <= 0 ||
        (uint64_t)major > SIZE_MAX / bytes / ld) return 0;
    size_t extent = (size_t)major * ld;
    if (count == 1 || (!step && broadcast)) return 1;
    return (uint64_t)step >= extent && (uint64_t)(count-1) <= (SIZE_MAX/bytes-extent)/step;
}

matx_status_t matx_gemm_batch_d_i8(const matx_dense_backend_t* blas, matx_int64_t count,
    matx_trans_t ta, matx_trans_t tb, double alpha, const matx_dense_d_i8_t* A,
    const matx_dense_d_i8_t* B, double beta, const matx_dense_d_i8_t* C)
{
    if (!blas || count <= 0 || !A || !B || !C || !valid_op(ta) || !valid_op(tb))
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = matx_gemm_d_i8(blas, ta, tb, alpha, A[i], B[i], beta, C[i]);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}

matx_status_t matx_gemv_batch_d_i8(const matx_dense_backend_t* blas, matx_int64_t count,
    matx_trans_t op, double alpha, const matx_dense_d_i8_t* A, const matx_vec_d_i8_t* x,
    double beta, const matx_vec_d_i8_t* y)
{
    if (!blas || count <= 0 || !A || !x || !y || !valid_op(op)) return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = matx_gemv_d_i8(blas, op, alpha, A[i], x[i], beta, y[i]);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}

matx_status_t matx_gemm_strided_batch_d_i8(const matx_dense_backend_t* blas,
    matx_int64_t count, matx_layout_t layout, matx_trans_t ta, matx_trans_t tb,
    matx_int64_t m, matx_int64_t n, matx_int64_t k, double alpha,
    const double* A, matx_int64_t lda, matx_int64_t sa,
    const double* B, matx_int64_t ldb, matx_int64_t sb,
    double beta, double* C, matx_int64_t ldc, matx_int64_t sc)
{
    int col = layout == MATX_COL_MAJOR;
    int ac = col == (ta == MATX_NO_TRANS), bc = col == (tb == MATX_NO_TRANS);
    if (!blas || !A || !B || !C || (!col && layout != MATX_ROW_MAJOR) ||
        !valid_op(ta) || !valid_op(tb) || m <= 0 || n <= 0 || k <= 0 ||
        lda < (ac ? m : k) || ldb < (bc ? k : n) || ldc < (col ? m : n) ||
        !valid_batch_stride(count, sa, lda, ac ? k : m, sizeof(*A), 1) ||
        !valid_batch_stride(count, sb, ldb, bc ? n : k, sizeof(*B), 1) ||
        !valid_batch_stride(count, sc, ldc, col ? n : m, sizeof(*C), 0))
        return MATX_ERR_INVALID_ARG;
    if (!blas->vt.dgemm) return MATX_ERR_NOT_SUPPORTED;
    int error = MATX_OK;
#if MATX_BATCH_OPENMP
    int workers = batch_workers(count, (double)m * n * k * count);
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static) reduction(max:error)
#endif
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = blas->vt.dgemm(layout, ta, tb, m, n, k, alpha,
            A+i*sa, lda, B+i*sb, ldb, beta, C+i*sc, ldc);
        if ((int)st > error) error = (int)st;
    }
    return (matx_status_t)error;
}

matx_status_t matx_omatcopy_d_i8(matx_trans_t op, double alpha, matx_dense_d_i8_t A, matx_dense_d_i8_t B)
{
    int tr = op != MATX_NO_TRANS;
    if (!valid_op(op) || !A || !B || !A->data || !B->data || A->data == B->data ||
        B->nrows != (tr ? A->ncols : A->nrows) || B->ncols != (tr ? A->nrows : A->ncols))
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t r = 0; r < B->nrows; ++r)
        for (matx_int64_t c = 0; c < B->ncols; ++c) {
            matx_int64_t i = tr ? c : r, j = tr ? r : c;
            double a = A->data[A->layout == MATX_COL_MAJOR ? i+j*A->stride : i*A->stride+j];
            matx_int64_t dst = B->layout == MATX_COL_MAJOR ? r+c*B->stride : r*B->stride+c;
            B->data[dst] = alpha*a;
        }
    return MATX_OK;
}

matx_status_t matx_imatcopy_d_i8(matx_trans_t op, double alpha, matx_dense_d_i8_t A)
{
    if (!A || !valid_op(op) || !A->data) return MATX_ERR_INVALID_ARG;
    int tr = op != MATX_NO_TRANS;
    if (tr && A->ncols != A->nrows &&
        A->stride != (A->layout == MATX_COL_MAJOR ? A->nrows : A->ncols))
        return MATX_ERR_NOT_SUPPORTED;
    matx_dense_d_i8_t tmp = NULL;
    matx_status_t st = matx_dense_d_i8_create(&A->alloc, &tmp, A->layout,
        tr ? A->ncols : A->nrows, tr ? A->nrows : A->ncols, NULL);
    if (st != MATX_OK) return st;
    st = matx_omatcopy_d_i8(op, alpha, A, tmp);
    if (st == MATX_OK) {
        if (A->nrows != tmp->nrows) A->stride = tmp->stride;
        A->nrows = tmp->nrows;
        A->ncols = tmp->ncols;
        matx_int64_t major = A->layout == MATX_COL_MAJOR ? A->ncols : A->nrows;
        for (matx_int64_t i = 0; i < major; ++i)
            memcpy(A->data+i*A->stride, tmp->data+i*tmp->stride, tmp->stride*sizeof(*A->data));
    }
    matx_dense_d_i8_destroy(&A->alloc, tmp);
    return st;
}

matx_status_t matx_gbmv_d_i8(matx_trans_t op, matx_int64_t m, matx_int64_t n,
    matx_int64_t kl, matx_int64_t ku, double alpha, const double* ab, matx_int64_t ld,
    matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y)
{
    if (!valid_op(op) || !ab || !x || !y || !x->data || !y->data || x->data == y->data ||
        kl < 0 || ku < 0 || kl >= m || ku >= n || ld <= ku || ld-ku <= kl ||
        x->n != (op == MATX_NO_TRANS ? n : m) || y->n != (op == MATX_NO_TRANS ? m : n))
        return MATX_ERR_INVALID_ARG;
    cblas_dgbmv(CblasColMajor, op, m, n, kl, ku, alpha, ab, ld,
                 x->data, x->stride, beta, y->data, y->stride);
    return MATX_OK;
}

matx_status_t matx_tbmv_d_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const double* a, matx_int64_t k, matx_int64_t ld, matx_vec_d_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag) || k < 0 || k >= x->n || ld <= k)
        return MATX_ERR_INVALID_ARG;
    cblas_dtbmv(CblasColMajor, uplo, op, diag, x->n, k, a, ld, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tbsv_d_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const double* a, matx_int64_t k, matx_int64_t ld, matx_vec_d_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag) || k < 0 || k >= x->n || ld <= k)
        return MATX_ERR_INVALID_ARG;
    cblas_dtbsv(CblasColMajor, uplo, op, diag, x->n, k, a, ld, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tpmv_d_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const double* a, matx_vec_d_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag))
        return MATX_ERR_INVALID_ARG;
    cblas_dtpmv(CblasColMajor, uplo, op, diag, x->n, a, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tpsv_d_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const double* a, matx_vec_d_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag))
        return MATX_ERR_INVALID_ARG;
    cblas_dtpsv(CblasColMajor, uplo, op, diag, x->n, a, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_spmv_packed_d_i8(matx_uplo_t uplo, double alpha,
    const double* ap, matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y)
{
    if (!ap || !x || !y || !x->data || !y->data || x->n != y->n || x->data == y->data ||
        (uplo != MATX_UPPER && uplo != MATX_LOWER)) return MATX_ERR_INVALID_ARG;
    cblas_dspmv(CblasColMajor, uplo, x->n, alpha, ap, x->data, x->stride,
                beta, y->data, y->stride);
    return MATX_OK;
}

matx_status_t matx_gemm_batch_z_i8(const matx_dense_backend_t* blas, matx_int64_t count,
    matx_trans_t ta, matx_trans_t tb, matx_complex_d_t alpha, const matx_dense_z_i8_t* A,
    const matx_dense_z_i8_t* B, matx_complex_d_t beta, const matx_dense_z_i8_t* C)
{
    if (!blas || count <= 0 || !A || !B || !C || !valid_op(ta) || !valid_op(tb))
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = matx_gemm_z_i8(blas, ta, tb, alpha, A[i], B[i], beta, C[i]);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}

matx_status_t matx_gemv_batch_z_i8(const matx_dense_backend_t* blas, matx_int64_t count,
    matx_trans_t op, matx_complex_d_t alpha, const matx_dense_z_i8_t* A, const matx_vec_z_i8_t* x,
    matx_complex_d_t beta, const matx_vec_z_i8_t* y)
{
    if (!blas || count <= 0 || !A || !x || !y || !valid_op(op)) return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = matx_gemv_z_i8(blas, op, alpha, A[i], x[i], beta, y[i]);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}

matx_status_t matx_gemm_strided_batch_z_i8(const matx_dense_backend_t* blas,
    matx_int64_t count, matx_layout_t layout, matx_trans_t ta, matx_trans_t tb,
    matx_int64_t m, matx_int64_t n, matx_int64_t k, matx_complex_d_t alpha,
    const matx_complex_d_t* A, matx_int64_t lda, matx_int64_t sa,
    const matx_complex_d_t* B, matx_int64_t ldb, matx_int64_t sb,
    matx_complex_d_t beta, matx_complex_d_t* C, matx_int64_t ldc, matx_int64_t sc)
{
    int col = layout == MATX_COL_MAJOR;
    int ac = col == (ta == MATX_NO_TRANS), bc = col == (tb == MATX_NO_TRANS);
    if (!blas || !A || !B || !C || (!col && layout != MATX_ROW_MAJOR) ||
        !valid_op(ta) || !valid_op(tb) || m <= 0 || n <= 0 || k <= 0 ||
        lda < (ac ? m : k) || ldb < (bc ? k : n) || ldc < (col ? m : n) ||
        !valid_batch_stride(count, sa, lda, ac ? k : m, sizeof(*A), 1) ||
        !valid_batch_stride(count, sb, ldb, bc ? n : k, sizeof(*B), 1) ||
        !valid_batch_stride(count, sc, ldc, col ? n : m, sizeof(*C), 0))
        return MATX_ERR_INVALID_ARG;
    if (!blas->vt.zgemm) return MATX_ERR_NOT_SUPPORTED;
    int error = MATX_OK;
#if MATX_BATCH_OPENMP
    int workers = batch_workers(count, (double)m * n * k * count);
    #pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static) reduction(max:error)
#endif
    for (matx_int64_t i = 0; i < count; ++i) {
        matx_status_t st = blas->vt.zgemm(layout, ta, tb, m, n, k, &alpha,
            A+i*sa, lda, B+i*sb, ldb, &beta, C+i*sc, ldc);
        if ((int)st > error) error = (int)st;
    }
    return (matx_status_t)error;
}

matx_status_t matx_omatcopy_z_i8(matx_trans_t op, matx_complex_d_t alpha, matx_dense_z_i8_t A, matx_dense_z_i8_t B)
{
    int tr = op != MATX_NO_TRANS;
    if (!valid_op(op) || !A || !B || !A->data || !B->data || A->data == B->data ||
        B->nrows != (tr ? A->ncols : A->nrows) || B->ncols != (tr ? A->nrows : A->ncols))
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t r = 0; r < B->nrows; ++r)
        for (matx_int64_t c = 0; c < B->ncols; ++c) {
            matx_int64_t i = tr ? c : r, j = tr ? r : c;
            matx_complex_d_t a = A->data[A->layout == MATX_COL_MAJOR ? i+j*A->stride : i*A->stride+j];
            matx_int64_t dst = B->layout == MATX_COL_MAJOR ? r+c*B->stride : r*B->stride+c;
            if (op == MATX_CONJ_TRANS) a.imag = -a.imag;
            B->data[dst] = (matx_complex_d_t){a.real*alpha.real-a.imag*alpha.imag,
                                               a.imag*alpha.real+a.real*alpha.imag};
        }
    return MATX_OK;
}

matx_status_t matx_imatcopy_z_i8(matx_trans_t op, matx_complex_d_t alpha, matx_dense_z_i8_t A)
{
    if (!A || !valid_op(op) || !A->data) return MATX_ERR_INVALID_ARG;
    int tr = op != MATX_NO_TRANS;
    if (tr && A->ncols != A->nrows &&
        A->stride != (A->layout == MATX_COL_MAJOR ? A->nrows : A->ncols))
        return MATX_ERR_NOT_SUPPORTED;
    matx_dense_z_i8_t tmp = NULL;
    matx_status_t st = matx_dense_z_i8_create(&A->alloc, &tmp, A->layout,
        tr ? A->ncols : A->nrows, tr ? A->nrows : A->ncols, NULL);
    if (st != MATX_OK) return st;
    st = matx_omatcopy_z_i8(op, alpha, A, tmp);
    if (st == MATX_OK) {
        if (A->nrows != tmp->nrows) A->stride = tmp->stride;
        A->nrows = tmp->nrows;
        A->ncols = tmp->ncols;
        matx_int64_t major = A->layout == MATX_COL_MAJOR ? A->ncols : A->nrows;
        for (matx_int64_t i = 0; i < major; ++i)
            memcpy(A->data+i*A->stride, tmp->data+i*tmp->stride, tmp->stride*sizeof(*A->data));
    }
    matx_dense_z_i8_destroy(&A->alloc, tmp);
    return st;
}

matx_status_t matx_gbmv_z_i8(matx_trans_t op, matx_int64_t m, matx_int64_t n,
    matx_int64_t kl, matx_int64_t ku, matx_complex_d_t alpha, const matx_complex_d_t* ab, matx_int64_t ld,
    matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y)
{
    if (!valid_op(op) || !ab || !x || !y || !x->data || !y->data || x->data == y->data ||
        kl < 0 || ku < 0 || kl >= m || ku >= n || ld <= ku || ld-ku <= kl ||
        x->n != (op == MATX_NO_TRANS ? n : m) || y->n != (op == MATX_NO_TRANS ? m : n))
        return MATX_ERR_INVALID_ARG;
    cblas_zgbmv(CblasColMajor, op, m, n, kl, ku, &alpha, ab, ld,
                 x->data, x->stride, &beta, y->data, y->stride);
    return MATX_OK;
}

matx_status_t matx_tbmv_z_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const matx_complex_d_t* a, matx_int64_t k, matx_int64_t ld, matx_vec_z_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag) || k < 0 || k >= x->n || ld <= k)
        return MATX_ERR_INVALID_ARG;
    cblas_ztbmv(CblasColMajor, uplo, op, diag, x->n, k, a, ld, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tbsv_z_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const matx_complex_d_t* a, matx_int64_t k, matx_int64_t ld, matx_vec_z_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag) || k < 0 || k >= x->n || ld <= k)
        return MATX_ERR_INVALID_ARG;
    cblas_ztbsv(CblasColMajor, uplo, op, diag, x->n, k, a, ld, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tpmv_z_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const matx_complex_d_t* a, matx_vec_z_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag))
        return MATX_ERR_INVALID_ARG;
    cblas_ztpmv(CblasColMajor, uplo, op, diag, x->n, a, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_tpsv_z_i8(matx_uplo_t uplo, matx_trans_t op, matx_diag_t diag,
    const matx_complex_d_t* a, matx_vec_z_i8_t x)
{
    if (!a || !x || !x->data || !valid_op(op) || !valid_triangle(uplo, diag))
        return MATX_ERR_INVALID_ARG;
    cblas_ztpsv(CblasColMajor, uplo, op, diag, x->n, a, x->data, x->stride);
    return MATX_OK;
}

matx_status_t matx_hpmv_packed_z_i8(matx_uplo_t uplo, matx_complex_d_t alpha,
    const matx_complex_d_t* ap, matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y)
{
    if (!ap || !x || !y || !x->data || !y->data || x->n != y->n || x->data == y->data ||
        (uplo != MATX_UPPER && uplo != MATX_LOWER)) return MATX_ERR_INVALID_ARG;
    cblas_zhpmv(CblasColMajor, uplo, x->n, &alpha, ap, x->data, x->stride,
                &beta, y->data, y->stride);
    return MATX_OK;
}

matx_status_t matx_syrk_z_i8(matx_uplo_t uplo, matx_trans_t op, matx_complex_d_t alpha,
    matx_dense_z_i8_t A, matx_complex_d_t beta, matx_dense_z_i8_t C)
{
    if (!A || !C || !A->data || !C->data || A->layout != C->layout ||
        (op != MATX_NO_TRANS && op != MATX_TRANS) || (uplo != MATX_UPPER && uplo != MATX_LOWER) ||
        C->nrows != C->ncols || C->nrows != (op == MATX_NO_TRANS ? A->nrows : A->ncols))
        return MATX_ERR_INVALID_ARG;
    cblas_zsyrk(A->layout, uplo, op, C->nrows, op == MATX_NO_TRANS ? A->ncols : A->nrows,
                &alpha, A->data, A->stride, &beta, C->data, C->stride);
    return MATX_OK;
}

matx_status_t matx_symm_z_i8(matx_side_t side, matx_uplo_t uplo, matx_complex_d_t alpha,
    matx_dense_z_i8_t A, matx_dense_z_i8_t B, matx_complex_d_t beta, matx_dense_z_i8_t C)
{
    if (!A || !B || !C || !A->data || !B->data || !C->data ||
        (side != MATX_LEFT && side != MATX_RIGHT) || (uplo != MATX_UPPER && uplo != MATX_LOWER) ||
        A->layout != B->layout || A->layout != C->layout || B->nrows != C->nrows ||
        B->ncols != C->ncols || A->nrows != A->ncols ||
        A->nrows != (side == MATX_LEFT ? B->nrows : B->ncols))
        return MATX_ERR_INVALID_ARG;
    cblas_zsymm(A->layout, side, uplo, C->nrows, C->ncols, &alpha, A->data, A->stride,
                B->data, B->stride, &beta, C->data, C->stride);
    return MATX_OK;
}

matx_status_t matx_gemm_s_i8(matx_layout_t layout, matx_trans_t ta, matx_trans_t tb,
    matx_int64_t m, matx_int64_t n, matx_int64_t k, float alpha,
    const float* A, matx_int64_t lda, const float* B, matx_int64_t ldb,
    float beta, float* C, matx_int64_t ldc)
{
    int col = layout == MATX_COL_MAJOR;
    int ac = col == (ta == MATX_NO_TRANS), bc = col == (tb == MATX_NO_TRANS);
    if (!A || !B || !C || (!col && layout != MATX_ROW_MAJOR) ||
        !valid_op(ta) || !valid_op(tb) || m <= 0 || n <= 0 || k <= 0 ||
        lda < (ac ? m : k) || ldb < (bc ? k : n) || ldc < (col ? m : n) ||
        !valid_batch_stride(1, 0, lda, ac ? k : m, sizeof(*A), 1) ||
        !valid_batch_stride(1, 0, ldb, bc ? n : k, sizeof(*B), 1) ||
        !valid_batch_stride(1, 0, ldc, col ? n : m, sizeof(*C), 0))
        return MATX_ERR_INVALID_ARG;
    cblas_sgemm((CBLAS_ORDER)layout, (CBLAS_TRANSPOSE)ta, (CBLAS_TRANSPOSE)tb,
        m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    return MATX_OK;
}

matx_status_t matx_gemm_c_i8(matx_layout_t layout, matx_trans_t ta, matx_trans_t tb,
    matx_int64_t m, matx_int64_t n, matx_int64_t k, matx_complex_s_t alpha,
    const matx_complex_s_t* A, matx_int64_t lda, const matx_complex_s_t* B, matx_int64_t ldb,
    matx_complex_s_t beta, matx_complex_s_t* C, matx_int64_t ldc)
{
    int col = layout == MATX_COL_MAJOR;
    int ac = col == (ta == MATX_NO_TRANS), bc = col == (tb == MATX_NO_TRANS);
    if (!A || !B || !C || (!col && layout != MATX_ROW_MAJOR) ||
        !valid_op(ta) || !valid_op(tb) || m <= 0 || n <= 0 || k <= 0 ||
        lda < (ac ? m : k) || ldb < (bc ? k : n) || ldc < (col ? m : n) ||
        !valid_batch_stride(1, 0, lda, ac ? k : m, sizeof(*A), 1) ||
        !valid_batch_stride(1, 0, ldb, bc ? n : k, sizeof(*B), 1) ||
        !valid_batch_stride(1, 0, ldc, col ? n : m, sizeof(*C), 0))
        return MATX_ERR_INVALID_ARG;
    cblas_cgemm((CBLAS_ORDER)layout, (CBLAS_TRANSPOSE)ta, (CBLAS_TRANSPOSE)tb,
        m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);
    return MATX_OK;
}
