#include "matx_ss_index.h"
#include "matx/matx_sparse_solve.h"
#include "matx_refactor_internal.h"
#include "matx/matx_types_internal.h"

#include <limits.h>
#include <string.h>

#if MATX_HAVE_SUITESPARSE
#include "cholmod.h"
#include "klu.h"
#ifdef SUITESPARSE_BLAS_INT
_Static_assert(sizeof(SUITESPARSE_BLAS_INT) == sizeof(matx_blas_int_t),
               "SuiteSparse BLAS integer width mismatch");
#endif
#endif
#include "matx/matx_log.h"

#if MATX_HAVE_SUITESPARSE

typedef struct matx_factor_sparse_d_i8_klu
{
    matx_refactor_pattern pattern;
    MATX_KLU(symbolic)* S;
    MATX_KLU(numeric)* N;
    MATX_KLU(common) common;
    matx_int_t n;
} matx_factor_sparse_d_i8_klu_t;

typedef struct matx_factor_sparse_z_i8_klu
{
    matx_refactor_pattern pattern;
    MATX_KLU(symbolic)* S;
    MATX_KLU(numeric)* N;
    MATX_KLU(common) common;
    matx_int_t n;
} matx_factor_sparse_z_i8_klu_t;

static void ss_factor_csc_d_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_d_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_d_i8_klu_t* ptr = (matx_factor_sparse_d_i8_klu_t*) F->reserved;
    matx_pattern_free(alloc, &ptr->pattern);
    MATX_KLU(free_numeric)(&ptr->N, &ptr->common);
    MATX_KLU(free_symbolic)(&ptr->S, &ptr->common);
    F->reserved = NULL;
    matx_free(alloc, ptr);
}

static void ss_factor_csc_z_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_z_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_z_i8_klu_t* ptr = (matx_factor_sparse_z_i8_klu_t*) F->reserved;
    matx_pattern_free(alloc, &ptr->pattern);
    MATX_KLU_Z(free_numeric)(&ptr->N, &ptr->common);
    MATX_KLU(free_symbolic)(&ptr->S, &ptr->common);
    F->reserved = NULL;
    matx_free(alloc, ptr);
}

// Sparse real: KLU-based ---------------------------------------------------
static matx_status_t ss_solve_csc_d_i8(const matx_alloc_t* alloc,
                                       matx_factor_sparse_d_i8_t* F,
                                       const matx_double* b,
                                       matx_double* x)
{
    if (!F || !F->reserved || !b || !x) {
        MATX_ERROR("input pointer is null");
        return MATX_ERR_INVALID_ARG;
    }
    matx_factor_sparse_d_i8_klu_t* ptr = (matx_factor_sparse_d_i8_klu_t*) F->reserved;
    if (!ptr->N) return MATX_ERR_INVALID_ARG;
    const matx_int_t n = ptr->n;
    if (x != b)
        memmove(x, b, (size_t) n * sizeof(matx_double));

    const int status = MATX_KLU(solve)(ptr->S, ptr->N, n, 1, x, &ptr->common);
    if (!status) {
        MATX_ERROR("KLU solve failed with status %d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
}

static matx_status_t ss_solve_csc_z_i8(const matx_alloc_t* alloc,
                                       matx_factor_sparse_z_i8_t* F,
                                       const matx_vec_z_i8_t b,
                                       matx_vec_z_i8_t x)
{
    if (!F || !F->reserved || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_factor_sparse_z_i8_klu_t* ptr = (matx_factor_sparse_z_i8_klu_t*) F->reserved;
    if (!ptr->N) return MATX_ERR_INVALID_ARG;
    const matx_int_t n = ptr->n;
    if (!b->data || !x->data || b->n < n || x->n < n || b->stride <= 0 || x->stride <= 0)
        return MATX_ERR_INVALID_ARG;

    matx_complex_d_t* rhs = x->data;
    const size_t bytes = (size_t)n * sizeof(*rhs);
    if (b->stride == 1 && x->stride == 1) {
        memmove(rhs, b->data, bytes);
    } else {
        rhs = matx_malloc(alloc, bytes);
        if (!rhs)
            return MATX_ERR_OUT_OF_MEMORY;
        for (matx_int_t i = 0; i < n; ++i)
            rhs[i] = b->data[i * b->stride];
    }
    matx_int_t status = MATX_KLU_Z(solve)(ptr->S, ptr->N, n, 1, (matx_double*)rhs, &ptr->common);
    if (rhs != x->data) {
        if (status) {
            for (matx_int_t i = 0; i < n; ++i)
                x->data[i * x->stride] = rhs[i];
        }
        matx_free(alloc, rhs);
    }
    if (!status) {
        MATX_ERROR("klu_zl_solve failed");
        return MATX_ERR_INTERNAL;
    }

    return MATX_OK;
}

// ---- Sparse Cholesky via CHOLMOD ----

typedef struct matx_factor_sparse_d_i8_cholmod
{
    cholmod_factor* L;
    cholmod_dense* rhs_work;
    cholmod_dense* solution_work;
    cholmod_dense* y_work;
    cholmod_dense* e_work;
    cholmod_common common;
    matx_int_t n;
} matx_factor_sparse_d_i8_cholmod_t;

static void ss_factor_chol_csc_d_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_d_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_d_i8_cholmod_t* ptr = (matx_factor_sparse_d_i8_cholmod_t*) F->reserved;
    F->reserved = NULL;
    if (ptr->rhs_work)
        MATX_CHOL(free_dense)(&ptr->rhs_work, &ptr->common);
    if (ptr->solution_work)
        MATX_CHOL(free_dense)(&ptr->solution_work, &ptr->common);
    if (ptr->y_work)
        MATX_CHOL(free_dense)(&ptr->y_work, &ptr->common);
    if (ptr->e_work)
        MATX_CHOL(free_dense)(&ptr->e_work, &ptr->common);
    if (ptr->L) {
        MATX_CHOL(free_factor)(&ptr->L, &ptr->common);
    }
    MATX_CHOL(finish)(&ptr->common);
    matx_free(alloc, ptr);
}

static matx_status_t ss_factor_symmetric_d(int ldl, const matx_alloc_t* alloc, matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* out_F)
{
    if (!A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != A->ncols) {
        MATX_ERROR("%s: matrix must be square", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_status_t st = coo_to_csc_d_i8(A);
    if (st != MATX_OK) {
        MATX_ERROR("coo_to_csc_d_i8 error:%d", st);
        return st;
    }
    st = coo_to_csc_d_i8_value_remap(A);
    if (st != MATX_OK) {
        MATX_ERROR("coo_to_csc_d_i8_value_remap error:%d", st);
        return st;
    }

    const matx_int_t n = A->nrows;
    const matx_int_t nnz = A->handle_csc->nnz;

    matx_factor_sparse_d_i8_cholmod_t* F = (matx_factor_sparse_d_i8_cholmod_t*) matx_malloc(alloc, sizeof(*F));
    if (!F) {
        MATX_ERROR("%s: out of memory", __func__);
        return MATX_ERR_OUT_OF_MEMORY;
    }
    memset(F, 0, sizeof(*F));
    F->n = n;

    MATX_CHOL(start)(&F->common);
    F->common.final_asis = 0;
    F->common.final_ll = !ldl;
    if (ldl) F->common.supernodal = CHOLMOD_SIMPLICIAL;

    cholmod_sparse A_chol_struct;
    memset(&A_chol_struct, 0, sizeof(A_chol_struct));
    A_chol_struct.nrow   = n;
    A_chol_struct.ncol   = n;
    A_chol_struct.nzmax  = nnz;
    A_chol_struct.p      = (void*) A->handle_csc->col_ptr;
    A_chol_struct.i      = (void*) A->handle_csc->row_ind;
    A_chol_struct.x      = (void*) A->handle_csc->values;
    A_chol_struct.stype  = -1;             /* lower triangular */
    A_chol_struct.itype  = MATX_CHOL_INT;
    A_chol_struct.xtype  = CHOLMOD_REAL;
    A_chol_struct.dtype  = CHOLMOD_DOUBLE;
    A_chol_struct.sorted = 1;
    A_chol_struct.packed = 1;

    F->L = MATX_CHOL(analyze)(&A_chol_struct, &F->common);
    if (!F->L) {
        MATX_ERROR("%s: MATX_CHOL(analyze) failed", __func__);
        MATX_CHOL(finish)(&F->common);
        matx_free(alloc, F);
        return MATX_ERR_INTERNAL;
    }

    if (!MATX_CHOL(factorize)(&A_chol_struct, F->L, &F->common)
        || F->common.status != CHOLMOD_OK || F->L->minor < (size_t)n) {
        MATX_ERROR("%s: MATX_CHOL(factorize) failed, status=%d", __func__, F->common.status);
        matx_factor_sparse_d_i8_t failed = {.reserved = F};
        ss_factor_chol_csc_d_i8_destroy(alloc, &failed);
        return MATX_ERR_INTERNAL;
    }

    out_F->reserved = F;
    return MATX_OK;
}

static matx_status_t ss_factor_chol_csc_d_i8(const matx_alloc_t* alloc, matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* out_F)
{
    return ss_factor_symmetric_d(0, alloc, A, out_F);
}

static matx_status_t ss_solve_chol_csc_d_i8(const matx_alloc_t* alloc,
                                            matx_factor_sparse_d_i8_t* F,
                                            const matx_double* b,
                                            matx_double* x)
{
    if (!F || !F->reserved || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_factor_sparse_d_i8_cholmod_t* ptr = (matx_factor_sparse_d_i8_cholmod_t*) F->reserved;
    const matx_int_t n = ptr->n;

    if (!ptr->rhs_work) {
        ptr->rhs_work = MATX_CHOL(allocate_dense)(n, 1, n, CHOLMOD_REAL, &ptr->common);
        if (!ptr->rhs_work) {
            MATX_ERROR("%s: out of memory", __func__);
            return MATX_ERR_OUT_OF_MEMORY;
        }
    }
    memcpy(ptr->rhs_work->x, b, (size_t) n * sizeof(matx_double));

    if (!MATX_CHOL(solve2)(CHOLMOD_A,
                          ptr->L,
                          ptr->rhs_work,
                          NULL,
                          &ptr->solution_work,
                          NULL,
                          &ptr->y_work,
                          &ptr->e_work,
                          &ptr->common)
        || !ptr->solution_work || ptr->common.status < CHOLMOD_OK) {
        MATX_ERROR("%s: MATX_CHOL(solve2) failed, status=%d", __func__, ptr->common.status);
        return MATX_ERR_INTERNAL;
    }
    memcpy(x, ptr->solution_work->x, (size_t) n * sizeof(matx_double));
    return MATX_OK;
}

// ---- Sparse Cholesky via CHOLMOD (complex HPD) ----

typedef struct matx_factor_sparse_z_i8_cholmod
{
    cholmod_factor* L;
    cholmod_dense* rhs_work;
    cholmod_dense* solution_work;
    cholmod_dense* y_work;
    cholmod_dense* e_work;
    cholmod_common common;
    matx_int_t n;
} matx_factor_sparse_z_i8_cholmod_t;

static void ss_factor_chol_csc_z_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_z_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_z_i8_cholmod_t* ptr = (matx_factor_sparse_z_i8_cholmod_t*) F->reserved;
    F->reserved = NULL;
    if (ptr->rhs_work)
        MATX_CHOL(free_dense)(&ptr->rhs_work, &ptr->common);
    if (ptr->solution_work)
        MATX_CHOL(free_dense)(&ptr->solution_work, &ptr->common);
    if (ptr->y_work)
        MATX_CHOL(free_dense)(&ptr->y_work, &ptr->common);
    if (ptr->e_work)
        MATX_CHOL(free_dense)(&ptr->e_work, &ptr->common);
    if (ptr->L)
        MATX_CHOL(free_factor)(&ptr->L, &ptr->common);
    MATX_CHOL(finish)(&ptr->common);
    matx_free(alloc, ptr);
}

static matx_status_t ss_factor_symmetric_z(int ldl, const matx_alloc_t* alloc, matx_coo_z_i8_t A,
                                              matx_factor_sparse_z_i8_t* out_F)
{
    if (!A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != A->ncols) {
        MATX_ERROR("%s: matrix must be square", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_status_t st = coo_to_csc_z_i8(A);
    if (st != MATX_OK) {
        MATX_ERROR("coo_to_csc_z_i8 error:%d", st);
        return st;
    }
    st = coo_to_csc_z_i8_value_remap(A);
    if (st != MATX_OK) {
        MATX_ERROR("coo_to_csc_z_i8_value_remap error:%d", st);
        return st;
    }

    const matx_int_t n = A->nrows;
    const matx_int_t nnz = A->handle_csc->nnz;

    matx_factor_sparse_z_i8_cholmod_t* F = (matx_factor_sparse_z_i8_cholmod_t*) matx_malloc(alloc, sizeof(*F));
    if (!F) {
        MATX_ERROR("%s: out of memory", __func__);
        return MATX_ERR_OUT_OF_MEMORY;
    }
    memset(F, 0, sizeof(*F));
    F->n = n;

    MATX_CHOL(start)(&F->common);
    F->common.final_asis = 0;
    F->common.final_ll = !ldl;
    if (ldl) F->common.supernodal = CHOLMOD_SIMPLICIAL;

    cholmod_sparse A_chol_struct;
    memset(&A_chol_struct, 0, sizeof(A_chol_struct));
    A_chol_struct.nrow   = n;
    A_chol_struct.ncol   = n;
    A_chol_struct.nzmax  = nnz;
    A_chol_struct.p      = (void*) A->handle_csc->col_ptr;
    A_chol_struct.i      = (void*) A->handle_csc->row_ind;
    A_chol_struct.x      = (void*) A->handle_csc->values;
    A_chol_struct.stype  = -1;             /* lower triangular */
    A_chol_struct.itype  = MATX_CHOL_INT;
    A_chol_struct.xtype  = CHOLMOD_COMPLEX;
    A_chol_struct.dtype  = CHOLMOD_DOUBLE;
    A_chol_struct.sorted = 1;
    A_chol_struct.packed = 1;

    F->L = MATX_CHOL(analyze)(&A_chol_struct, &F->common);
    if (!F->L) {
        MATX_ERROR("%s: MATX_CHOL(analyze) failed", __func__);
        MATX_CHOL(finish)(&F->common);
        matx_free(alloc, F);
        return MATX_ERR_INTERNAL;
    }

    if (!MATX_CHOL(factorize)(&A_chol_struct, F->L, &F->common)
        || F->common.status != CHOLMOD_OK || F->L->minor < (size_t)n) {
        MATX_ERROR("%s: MATX_CHOL(factorize) failed, status=%d", __func__, F->common.status);
        matx_factor_sparse_z_i8_t failed = {.reserved = F};
        ss_factor_chol_csc_z_i8_destroy(alloc, &failed);
        return MATX_ERR_INTERNAL;
    }

    out_F->reserved = F;
    return MATX_OK;
}

static matx_status_t ss_factor_chol_csc_z_i8(const matx_alloc_t* alloc, matx_coo_z_i8_t A,
                                              matx_factor_sparse_z_i8_t* out_F)
{
    return ss_factor_symmetric_z(0, alloc, A, out_F);
}

static matx_status_t ss_solve_chol_csc_z_i8(const matx_alloc_t* alloc,
                                             matx_factor_sparse_z_i8_t* F,
                                             const matx_vec_z_i8_t b,
                                             matx_vec_z_i8_t x)
{
    if (!F || !F->reserved || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_factor_sparse_z_i8_cholmod_t* ptr = (matx_factor_sparse_z_i8_cholmod_t*) F->reserved;
    const matx_int_t n = ptr->n;

    if (!b->data || !x->data || b->n < n || x->n < n || b->stride <= 0 || x->stride <= 0)
        return MATX_ERR_INVALID_ARG;

    if (!ptr->rhs_work) {
        ptr->rhs_work = MATX_CHOL(allocate_dense)(n, 1, n, CHOLMOD_COMPLEX, &ptr->common);
        if (!ptr->rhs_work) {
            MATX_ERROR("%s: out of memory", __func__);
            return MATX_ERR_OUT_OF_MEMORY;
        }
    }
    /* Copy strided complex input into contiguous CHOLMOD dense buffer */
    {
        matx_complex_d_t* dst = (matx_complex_d_t*) ptr->rhs_work->x;
        for (matx_int_t i = 0; i < n; ++i)
            dst[i] = b->data[i * b->stride];
    }

    if (!MATX_CHOL(solve2)(CHOLMOD_A,
                          ptr->L,
                          ptr->rhs_work,
                          NULL,
                          &ptr->solution_work,
                          NULL,
                          &ptr->y_work,
                          &ptr->e_work,
                          &ptr->common)
        || !ptr->solution_work || ptr->common.status < CHOLMOD_OK) {
        MATX_ERROR("%s: MATX_CHOL(solve2) failed, status=%d", __func__, ptr->common.status);
        return MATX_ERR_INTERNAL;
    }
    {
        matx_complex_d_t* src = (matx_complex_d_t*) ptr->solution_work->x;
        for (matx_int_t i = 0; i < n; ++i)
            x->data[i * x->stride] = src[i];
    }
    return MATX_OK;
}

// ---- KLU numeric-only refactorization ----

static matx_status_t ss_refactor_csc_d_i8(const matx_alloc_t* alloc,
                                           matx_coo_d_i8_t A,
                                           matx_factor_sparse_d_i8_t* F)
{
    if (!A || !F || !F->reserved) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != A->ncols) {
        MATX_ERROR("%s: matrix must be square", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_factor_sparse_d_i8_klu_t* ptr = (matx_factor_sparse_d_i8_klu_t*) F->reserved;
    if (!ptr->S)
        return MATX_ERR_INVALID_ARG;
    matx_status_t st = matx_pattern_values(&F->alloc, &ptr->pattern, A);
    if (st != MATX_OK)
        return st;
    MATX_KLU(numeric)* next = MATX_KLU(factor)(ptr->pattern.columns, ptr->pattern.rows,
                                       ptr->pattern.work, ptr->S, &ptr->common);
    if (!next) {
        MATX_ERROR("klu_l_factor (refactor) error:%d", ptr->common.status);
        return MATX_ERR_INTERNAL;
    }
    MATX_KLU(free_numeric)(&ptr->N, &ptr->common);
    ptr->N = next;
    return MATX_OK;
}

static matx_status_t ss_refactor_csc_z_i8(const matx_alloc_t* alloc,
                                           matx_coo_z_i8_t A,
                                           matx_factor_sparse_z_i8_t* F)
{
    if (!A || !F || !F->reserved) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != A->ncols) {
        MATX_ERROR("%s: matrix must be square", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_factor_sparse_z_i8_klu_t* ptr = (matx_factor_sparse_z_i8_klu_t*) F->reserved;
    if (!ptr->S)
        return MATX_ERR_INVALID_ARG;
    matx_status_t st = matx_pattern_values_z(&F->alloc, &ptr->pattern, A);
    if (st != MATX_OK)
        return st;
    MATX_KLU(numeric)* next = MATX_KLU_Z(factor)(ptr->pattern.columns, ptr->pattern.rows,
                                       (double*)ptr->pattern.zwork, ptr->S, &ptr->common);
    if (!next) {
        MATX_ERROR("klu_zl_factor (refactor) error:%d", ptr->common.status);
        return MATX_ERR_INTERNAL;
    }
    MATX_KLU_Z(free_numeric)(&ptr->N, &ptr->common);
    ptr->N = next;
    return MATX_OK;
}


static matx_status_t ss_analyze_d(const matx_alloc_t* alloc, matx_coo_d_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_d_i8_t* F)
{
    matx_status_t st = coo_to_csc_d_i8(A);
    if (st != MATX_OK) return st;
    matx_factor_sparse_d_i8_klu_t* p = matx_malloc(alloc, sizeof(*p));
    if (!p) return MATX_ERR_OUT_OF_MEMORY;
    memset(p, 0, sizeof(*p));
    p->n = A->nrows;
    MATX_KLU(defaults)(&p->common);
    p->common.ordering = ordering;
    st = matx_pattern_init(alloc, &p->pattern, A);
    if (st == MATX_OK) {
        p->S = MATX_KLU(analyze)(p->n, p->pattern.columns, p->pattern.rows, &p->common);
        if (!p->S) st = MATX_ERR_INTERNAL;
    }
    if (st != MATX_OK) {
        matx_pattern_free(alloc, &p->pattern);
        matx_free(alloc, p);
        return st;
    }
    F->reserved = p;
    return MATX_OK;
}

static matx_status_t ss_solve_ex_d(matx_factor_sparse_d_i8_t* F, matx_trans_t trans, matx_int_t n,
    matx_int_t nrhs, const double* B, double* X)
{
    matx_factor_sparse_d_i8_klu_t* p = F->reserved;
    if (!p->N || n != p->n) return MATX_ERR_INVALID_ARG;
    memmove(X, B, (size_t)n * nrhs * sizeof(*X));
    int ok = trans == MATX_NO_TRANS
        ? MATX_KLU(solve)(p->S, p->N, n, nrhs, (double*)X, &p->common)
        : MATX_KLU(tsolve)(p->S, p->N, n, nrhs, (double*)X, &p->common);
    return ok ? MATX_OK : MATX_ERR_INTERNAL;
}

static matx_status_t ss_stats_d(matx_factor_sparse_d_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    matx_factor_sparse_d_i8_klu_t* p = F->reserved;
    if (!p->N) return MATX_ERR_INVALID_ARG;
    if (!MATX_KLU(rcond)(p->S, p->N, &p->common)) return MATX_ERR_INTERNAL;
    *stats = (matx_sparse_factor_stats_t){p->n, p->N->lnz, p->N->unz,
        p->common.rcond, p->common.memusage};
    return MATX_OK;
}

static matx_status_t ss_chol_batch_d(matx_factor_sparse_d_i8_t* F, matx_int_t n, matx_int_t nrhs,
    const double* B, double* X)
{
    matx_factor_sparse_d_i8_cholmod_t* p = F->reserved;
    if (p->n != n) return MATX_ERR_INVALID_ARG;
    cholmod_dense rhs = {0};
    rhs.nrow = rhs.d = n;
    rhs.ncol = nrhs;
    rhs.nzmax = (size_t)n * nrhs;
    rhs.xtype = CHOLMOD_REAL;
    rhs.dtype = CHOLMOD_DOUBLE;
    rhs.x = (void*)B;
    if (!MATX_CHOL(solve2)(CHOLMOD_A, p->L, &rhs, NULL, &p->solution_work, NULL,
                          &p->y_work, &p->e_work, &p->common) || !p->solution_work)
        return MATX_ERR_INTERNAL;
    for (matx_int_t j = 0; j < nrhs; ++j)
        memcpy(X + n*j, (const double*)p->solution_work->x + j*p->solution_work->d, n*sizeof(*X));
    return MATX_OK;
}

static matx_status_t ss_analyze_z(const matx_alloc_t* alloc, matx_coo_z_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_z_i8_t* F)
{
    matx_status_t st = coo_to_csc_z_i8(A);
    if (st != MATX_OK) return st;
    matx_factor_sparse_z_i8_klu_t* p = matx_malloc(alloc, sizeof(*p));
    if (!p) return MATX_ERR_OUT_OF_MEMORY;
    memset(p, 0, sizeof(*p));
    p->n = A->nrows;
    MATX_KLU(defaults)(&p->common);
    p->common.ordering = ordering;
    st = matx_pattern_init_z(alloc, &p->pattern, A);
    if (st == MATX_OK) {
        p->S = MATX_KLU(analyze)(p->n, p->pattern.columns, p->pattern.rows, &p->common);
        if (!p->S) st = MATX_ERR_INTERNAL;
    }
    if (st != MATX_OK) {
        matx_pattern_free(alloc, &p->pattern);
        matx_free(alloc, p);
        return st;
    }
    F->reserved = p;
    return MATX_OK;
}

static matx_status_t ss_solve_ex_z(matx_factor_sparse_z_i8_t* F, matx_trans_t trans, matx_int_t n,
    matx_int_t nrhs, const matx_complex_d_t* B, matx_complex_d_t* X)
{
    matx_factor_sparse_z_i8_klu_t* p = F->reserved;
    if (!p->N || n != p->n) return MATX_ERR_INVALID_ARG;
    memmove(X, B, (size_t)n * nrhs * sizeof(*X));
    int ok = trans == MATX_NO_TRANS
        ? MATX_KLU_Z(solve)(p->S, p->N, n, nrhs, (double*)X, &p->common)
        : MATX_KLU_Z(tsolve)(p->S, p->N, n, nrhs, (double*)X, trans == MATX_CONJ_TRANS, &p->common);
    return ok ? MATX_OK : MATX_ERR_INTERNAL;
}

static matx_status_t ss_stats_z(matx_factor_sparse_z_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    matx_factor_sparse_z_i8_klu_t* p = F->reserved;
    if (!p->N) return MATX_ERR_INVALID_ARG;
    if (!MATX_KLU_Z(rcond)(p->S, p->N, &p->common)) return MATX_ERR_INTERNAL;
    *stats = (matx_sparse_factor_stats_t){p->n, p->N->lnz, p->N->unz,
        p->common.rcond, p->common.memusage};
    return MATX_OK;
}

static matx_status_t ss_chol_batch_z(matx_factor_sparse_z_i8_t* F, matx_int_t n, matx_int_t nrhs,
    const matx_complex_d_t* B, matx_complex_d_t* X)
{
    matx_factor_sparse_z_i8_cholmod_t* p = F->reserved;
    if (p->n != n) return MATX_ERR_INVALID_ARG;
    cholmod_dense rhs = {0};
    rhs.nrow = rhs.d = n;
    rhs.ncol = nrhs;
    rhs.nzmax = (size_t)n * nrhs;
    rhs.xtype = CHOLMOD_COMPLEX;
    rhs.dtype = CHOLMOD_DOUBLE;
    rhs.x = (void*)B;
    if (!MATX_CHOL(solve2)(CHOLMOD_A, p->L, &rhs, NULL, &p->solution_work, NULL,
                          &p->y_work, &p->e_work, &p->common) || !p->solution_work)
        return MATX_ERR_INTERNAL;
    for (matx_int_t j = 0; j < nrhs; ++j)
        memcpy(X + n*j, (const matx_complex_d_t*)p->solution_work->x + j*p->solution_work->d, n*sizeof(*X));
    return MATX_OK;
}

static matx_status_t ss_factor_csc_d_i8(const matx_alloc_t* alloc,
    matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* F)
{
    if (!A || !F || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
    matx_factor_sparse_d_i8_t next = {.alloc = *alloc};
    matx_status_t st = ss_analyze_d(alloc, A, MATX_ORDER_AMD, &next);
    if (st == MATX_OK) st = ss_refactor_csc_d_i8(alloc, A, &next);
    if (st != MATX_OK) {
        ss_factor_csc_d_i8_destroy(alloc, &next);
        return st;
    }
    ss_factor_csc_d_i8_destroy(alloc, F);
    *F = next;
    return MATX_OK;
}

static matx_status_t ss_factor_csc_z_i8(const matx_alloc_t* alloc,
    matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F)
{
    if (!A || !F || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
    matx_factor_sparse_z_i8_t next = {.alloc = *alloc};
    matx_status_t st = ss_analyze_z(alloc, A, MATX_ORDER_AMD, &next);
    if (st == MATX_OK) st = ss_refactor_csc_z_i8(alloc, A, &next);
    if (st != MATX_OK) {
        ss_factor_csc_z_i8_destroy(alloc, &next);
        return st;
    }
    ss_factor_csc_z_i8_destroy(alloc, F);
    *F = next;
    return MATX_OK;
}

matx_sparse_linsolve_t matx_linsolve_make_suitesparse_klu(matx_alloc_t alloc)
{
    matx_sparse_linsolve_t ls
        = {.kind = MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU,
           .alloc = alloc,
           .vt = {.factor_csc_d_i8 = &ss_factor_csc_d_i8,
                  .solve_csc_d_i8 = &ss_solve_csc_d_i8,
                  .factor_csc_d_i8_destroy = &ss_factor_csc_d_i8_destroy,
                  .factor_csc_z_i8 = &ss_factor_csc_z_i8,
                  .solve_csc_z_i8 = &ss_solve_csc_z_i8,
                  .factor_csc_z_i8_destroy = &ss_factor_csc_z_i8_destroy,
                  .factor_chol_csc_d_i8 = &ss_factor_chol_csc_d_i8,
                  .solve_chol_csc_d_i8 = &ss_solve_chol_csc_d_i8,
                  .factor_chol_csc_d_i8_destroy = &ss_factor_chol_csc_d_i8_destroy,
                  .factor_chol_csc_z_i8 = &ss_factor_chol_csc_z_i8,
                  .solve_chol_csc_z_i8 = &ss_solve_chol_csc_z_i8,
                  .factor_chol_csc_z_i8_destroy = &ss_factor_chol_csc_z_i8_destroy,
                  .analyze_d = ss_analyze_d, .solve_ex_d = ss_solve_ex_d, .stats_d = ss_stats_d,
                  .chol_batch_d = ss_chol_batch_d,
                  .analyze_z = ss_analyze_z, .solve_ex_z = ss_solve_ex_z, .stats_z = ss_stats_z,
                  .chol_batch_z = ss_chol_batch_z,
                  .refactor_csc_z_i8 = ss_refactor_csc_z_i8,
                  .refactor_csc_d_i8 = &ss_refactor_csc_d_i8}};
    return ls;
}

#else

matx_sparse_linsolve_t matx_linsolve_make_suitesparse_klu(matx_alloc_t alloc)
{
    matx_sparse_linsolve_t ls = {.kind = MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, .alloc = alloc, .vt = {0}};
    return ls;
}

#endif /* MATX_HAVE_SUITESPARSE */

matx_status_t matx_solve_ldl_coo_d_i8(matx_coo_d_i8_t A, const double* b, double* x)
{
    if (!A || !b || !x || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_SUITESPARSE
    matx_factor_sparse_d_i8_t F = {.alloc = A->alloc};
    matx_status_t st = ss_factor_symmetric_d(1, &A->alloc, A, &F);
    if (st != MATX_OK) return st;
    st = ss_chol_batch_d(&F, A->nrows, 1, b, x);
    ss_factor_chol_csc_d_i8_destroy(&A->alloc, &F);
    return st;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t matx_solve_ldl_coo_z_i8(matx_coo_z_i8_t A, const matx_complex_d_t* b, matx_complex_d_t* x)
{
    if (!A || !b || !x || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_SUITESPARSE
    matx_factor_sparse_z_i8_t F = {.alloc = A->alloc};
    matx_status_t st = ss_factor_symmetric_z(1, &A->alloc, A, &F);
    if (st != MATX_OK) return st;
    st = ss_chol_batch_z(&F, A->nrows, 1, b, x);
    ss_factor_chol_csc_z_i8_destroy(&A->alloc, &F);
    return st;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}

#include "matx/matx_sparse_analysis.h"
#include <math.h>
#include <stdlib.h>
#if MATX_HAVE_CXSPARSE
#include <complex.h>
#include "cs.h"
#endif
#define MX_HANDLE matx_decomp_d
#define MX_HANDLE_T matx_decomp_d_t
#define MX_FACTOR matx_factor_sparse_d_i8_t
#define MX_CS MATX_CS_D
#define MX_API(name) matx_##name##_d_i8
#define MX_COO matx_coo_d_i8_t
#define MX_SCALAR double
#define MX_WORK double
#define MX_MAGNITUDE fabs
#define MX_DROP_LDL ss_factor_chol_csc_d_i8_destroy
#define MX_MAKE_LDL ss_factor_symmetric_d
#define MX_CHOL_FACTOR matx_factor_sparse_d_i8_cholmod_t
#define MX_BATCH ss_chol_batch_d
#define MX_CONVERT coo_to_csc_d_i8
#define MX_REMAP coo_to_csc_d_i8_value_remap
#include "matx_decomp.inc"
#undef MX_HANDLE
#undef MX_HANDLE_T
#undef MX_FACTOR
#undef MX_CS
#undef MX_API
#undef MX_COO
#undef MX_SCALAR
#undef MX_WORK
#undef MX_MAGNITUDE
#undef MX_DROP_LDL
#undef MX_MAKE_LDL
#undef MX_CHOL_FACTOR
#undef MX_BATCH
#undef MX_CONVERT
#undef MX_REMAP
#define MX_HANDLE matx_decomp_z
#define MX_HANDLE_T matx_decomp_z_t
#define MX_FACTOR matx_factor_sparse_z_i8_t
#define MX_CS MATX_CS_Z
#define MX_API(name) matx_##name##_z_i8
#define MX_COO matx_coo_z_i8_t
#define MX_SCALAR matx_complex_d_t
#define MX_WORK cs_complex_t
#define MX_MAGNITUDE cabs
#define MX_DROP_LDL ss_factor_chol_csc_z_i8_destroy
#define MX_MAKE_LDL ss_factor_symmetric_z
#define MX_CHOL_FACTOR matx_factor_sparse_z_i8_cholmod_t
#define MX_BATCH ss_chol_batch_z
#define MX_CONVERT coo_to_csc_z_i8
#define MX_REMAP coo_to_csc_z_i8_value_remap
#include "matx_decomp.inc"
#undef MX_HANDLE
#undef MX_HANDLE_T
#undef MX_FACTOR
#undef MX_CS
#undef MX_API
#undef MX_COO
#undef MX_SCALAR
#undef MX_WORK
#undef MX_MAGNITUDE
#undef MX_DROP_LDL
#undef MX_MAKE_LDL
#undef MX_CHOL_FACTOR
#undef MX_BATCH
#undef MX_CONVERT
#undef MX_REMAP
