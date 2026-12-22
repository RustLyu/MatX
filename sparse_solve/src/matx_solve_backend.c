#include <limits.h>
#include "matx/matx_log.h"
#include "matx/matx_sparse_solve.h"
#include "matx/matx_func.h"
#include "matx/matx_types_internal.h"
#include <string.h>

/* ── small-n dense fallback: for tiny systems (n ≤ 64), COO→dense+solve ── */
#if MATX_HAVE_OPENBLAS
#define MATX_SMALL_DENSE_SOLVE_LIMIT 64

#include "lapacke.h"

static matx_status_t solve_small_dense_d(const matx_alloc_t* alloc,
                                          matx_coo_d_i8_t A,
                                          const matx_double* b,
                                          matx_double* x)
{
    const lapack_int n = (lapack_int) A->nrows;
    const size_t mat_bytes = (size_t) n * (size_t) n * sizeof(matx_double);
    const size_t vec_bytes = (size_t) n * sizeof(matx_double);
    matx_double* dense_A = (matx_double*) matx_malloc(alloc, mat_bytes);
    matx_double* B       = (matx_double*) matx_malloc(alloc, vec_bytes);
    lapack_int ipiv[MATX_SMALL_DENSE_SOLVE_LIMIT];
    if (!dense_A || !B) {
        matx_free(alloc, dense_A);
        matx_free(alloc, B);
        MATX_ERROR("%s: out of memory", __func__);
        return MATX_ERR_OUT_OF_MEMORY;
    }
    memset(dense_A, 0, mat_bytes);
    for (matx_int64_t k = 0; k < A->nnz; ++k)
        dense_A[A->rows[k] + A->columns[k] * n] += A->values[k];
    memcpy(B, b, vec_bytes);

    lapack_int info = LAPACKE_dgesv(LAPACK_COL_MAJOR, n, 1, dense_A, n, ipiv, B, n);
    if (info != 0) {
        matx_free(alloc, dense_A);
        matx_free(alloc, B);
        MATX_ERROR("%s: dgesv failed, info=%d", __func__, (int)info);
        return MATX_ERR_INTERNAL;
    }
    memcpy(x, B, vec_bytes);
    matx_free(alloc, dense_A);
    matx_free(alloc, B);
    return MATX_OK;
}

static matx_status_t solve_small_dense_z(const matx_alloc_t* alloc,
                                          matx_coo_z_i8_t A,
                                          const matx_vec_z_i8_t b,
                                          matx_vec_z_i8_t x)
{
    const lapack_int n = (lapack_int) A->nrows;
    const size_t mat_bytes = (size_t) n * (size_t) n * sizeof(matx_complex_d_t);
    const size_t vec_bytes = (size_t) n * sizeof(matx_complex_d_t);
    matx_complex_d_t* dense_A = (matx_complex_d_t*) matx_malloc(alloc, mat_bytes);
    matx_complex_d_t* B       = (matx_complex_d_t*) matx_malloc(alloc, vec_bytes);
    lapack_int ipiv[MATX_SMALL_DENSE_SOLVE_LIMIT];
    if (!dense_A || !B) {
        matx_free(alloc, dense_A);
        matx_free(alloc, B);
        MATX_ERROR("%s: out of memory", __func__);
        return MATX_ERR_OUT_OF_MEMORY;
    }
    memset(dense_A, 0, mat_bytes);
    for (matx_int64_t k = 0; k < A->nnz; ++k) {
        dense_A[A->rows[k] + A->columns[k] * n].real += A->values[k].real;
        dense_A[A->rows[k] + A->columns[k] * n].imag += A->values[k].imag;
    }
    for (lapack_int i = 0; i < n; ++i)
        B[i] = b->data[i * b->stride];

    lapack_int info = LAPACKE_zgesv(LAPACK_COL_MAJOR, n, 1,
                                    (lapack_complex_double*)dense_A, n, ipiv,
                                    (lapack_complex_double*)B, n);
    if (info != 0) {
        matx_free(alloc, dense_A);
        matx_free(alloc, B);
        MATX_ERROR("%s: zgesv failed, info=%d", __func__, (int)info);
        return MATX_ERR_INTERNAL;
    }
    for (lapack_int i = 0; i < n; ++i)
        x->data[i * x->stride] = B[i];
    matx_free(alloc, dense_A);
    matx_free(alloc, B);
    return MATX_OK;
}
#endif /* MATX_HAVE_OPENBLAS */

// Forward decls
matx_sparse_linsolve_t matx_linsolve_make_suitesparse_klu(matx_alloc_t alloc);
matx_sparse_linsolve_t matx_linsolve_make_umfpack(matx_alloc_t alloc);
matx_sparse_linsolve_t matx_linsolve_make_cxsparse(matx_alloc_t alloc);
matx_sparse_linsolve_t matx_linsolve_make_superlu(matx_alloc_t alloc);
matx_sparse_linsolve_t matx_linsolve_make_mumps(matx_alloc_t alloc);
#if MATX_HAVE_AGMG
matx_sparse_linsolve_t matx_linsolve_make_agmg(matx_alloc_t alloc);
#endif

const char* matx_sparse_linsolve_backend_name(matx_sparse_linsolve_backend_kind_t k)
{
    switch (k) {
    case MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU:
        return "SUITESPARSE";
    case MATX_LINSOLVE_BACKEND_UMFPACK:
        return "UMFPACK";
    case MATX_LINSOLVE_BACKEND_CXSPARSE:
        return "CXSPARSE";
    case MATX_LINSOLVE_BACKEND_SUPERLU:
        return "SUPERLU";
    case MATX_LINSOLVE_BACKEND_MUMPS:
        return "MUMPS";
    case MATX_LINSOLVE_BACKEND_AGMG:
        return "AGMG";
    default:
        return "UNKNOWN";
    }
}

matx_sparse_linsolve_t matx_sparse_linsolve_default(matx_alloc_t alloc)
{
#if MATX_HAVE_UMFPACK
    return matx_linsolve_make_umfpack(alloc);
#elif MATX_HAVE_CXSPARSE
    return matx_linsolve_make_cxsparse(alloc);
#elif MATX_HAVE_SUPERLU
    return matx_linsolve_make_superlu(alloc);
#elif MATX_HAVE_MUMPS
    return matx_linsolve_make_mumps(alloc);
#elif MATX_HAVE_AGMG
    return matx_linsolve_make_agmg(alloc);
#else
    return matx_linsolve_make_suitesparse_klu(alloc);
#endif
}

matx_sparse_linsolve_t matx_sparse_linsolve_by_type(matx_sparse_linsolve_backend_kind_t k, matx_alloc_t alloc)
{
    switch (k) {
    case MATX_LINSOLVE_BACKEND_UMFPACK:
        return matx_linsolve_make_umfpack(alloc);
    case MATX_LINSOLVE_BACKEND_CXSPARSE:
        return matx_linsolve_make_cxsparse(alloc);
    case MATX_LINSOLVE_BACKEND_SUPERLU:
        return matx_linsolve_make_superlu(alloc);
    case MATX_LINSOLVE_BACKEND_MUMPS:
        return matx_linsolve_make_mumps(alloc);
    case MATX_LINSOLVE_BACKEND_AGMG:
        return matx_linsolve_make_agmg(alloc);
    case MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU:
        return matx_linsolve_make_suitesparse_klu(alloc);
    default:
        return (matx_sparse_linsolve_t){.kind = k, .alloc = alloc};
    }
}

static bool factor_matches(const matx_sparse_linsolve_t* ls, matx_sparse_solver_plan_t owner,
                           const matx_alloc_t* alloc, matx_sparse_factor_family_t family)
{
    return owner.backend == ls->kind && owner.family == family &&
           alloc->malloc_fn == ls->alloc.malloc_fn && alloc->free_fn == ls->alloc.free_fn &&
           alloc->user == ls->alloc.user;
}

// High-level wrappers ------------------------------------------------------

// Sparse real
matx_status_t matx_factor_csc_d_i8(const matx_sparse_linsolve_t* ls,
                                   matx_coo_d_i8_t A,
                                   matx_factor_sparse_d_i8_t* out_F)
{
    if (!ls || !A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.factor_csc_d_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    if (out_F->reserved && !factor_matches(ls, out_F->owner, &out_F->alloc, MATX_SPARSE_FACTOR_LU))
        return MATX_ERR_INVALID_ARG;
    out_F->alloc = ls->alloc;
    matx_status_t status = ls->vt.factor_csc_d_i8(&ls->alloc, A, out_F);
    if (out_F->reserved) {
        out_F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_LU};
    }
    return status;
}

matx_status_t matx_solve_csc_d_i8_factor(const matx_sparse_linsolve_t* ls,
                                         matx_factor_sparse_d_i8_t* F,
                                         const matx_double* b,
                                         matx_double* x)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.solve_csc_d_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    return ls->vt.solve_csc_d_i8(&ls->alloc, F, b, x);
}

void matx_factor_csc_d_i8_destroy(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* F)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU))
        return;
    if (ls->vt.factor_csc_d_i8_destroy) {
        ls->vt.factor_csc_d_i8_destroy(&ls->alloc, F);
        if (!F->reserved) F->owner.family = MATX_SPARSE_FACTOR_NONE;
    }
}

matx_status_t matx_solve_csc_d_i8(const matx_sparse_linsolve_t* ls,
                                  matx_coo_d_i8_t A,
                                  const matx_double* b,
                                  matx_double* x)
{
    if (!ls || !A || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
#if MATX_HAVE_OPENBLAS
    if (A->nrows == A->ncols && A->nrows > 0
        && A->nrows <= MATX_SMALL_DENSE_SOLVE_LIMIT) {
        return solve_small_dense_d(&ls->alloc, A, b, x);
    }
#endif
    matx_factor_sparse_d_i8_t F;
    F.reserved = NULL;
    F.alloc = ls->alloc;
    matx_status_t st = matx_factor_csc_d_i8(ls, A, &F);
    if (st != MATX_OK)
        return st;
    st = matx_solve_csc_d_i8_factor(ls, &F, b, x);
    matx_factor_csc_d_i8_destroy(ls, &F);
    return st;
}

// Complex variants (default to NOT_SUPPORTED until backend provides them)
matx_status_t matx_factor_csc_z_i8(const matx_sparse_linsolve_t* ls,
                                   matx_coo_z_i8_t A,
                                   matx_factor_sparse_z_i8_t* out_F)
{
    if (!ls || !A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.factor_csc_z_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    if (out_F->reserved && !factor_matches(ls, out_F->owner, &out_F->alloc, MATX_SPARSE_FACTOR_LU))
        return MATX_ERR_INVALID_ARG;
    out_F->alloc = ls->alloc;
    matx_status_t status = ls->vt.factor_csc_z_i8(&ls->alloc, A, out_F);
    if (out_F->reserved) {
        out_F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_LU};
    }
    return status;
}

matx_status_t matx_solve_csc_z_i8_factor(const matx_sparse_linsolve_t* ls,
                                         matx_factor_sparse_z_i8_t* F,
                                         const matx_vec_z_i8_t b,
                                         matx_vec_z_i8_t x)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.solve_csc_z_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    return ls->vt.solve_csc_z_i8(&ls->alloc, F, b, x);
}

void matx_factor_csc_z_i8_destroy(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* F)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU))
        return;
    if (ls->vt.factor_csc_z_i8_destroy) {
        ls->vt.factor_csc_z_i8_destroy(&ls->alloc, F);
        if (!F->reserved) F->owner.family = MATX_SPARSE_FACTOR_NONE;
    }
}

matx_status_t matx_solve_csc_z_i8(const matx_sparse_linsolve_t* ls,
                                  matx_coo_z_i8_t A,
                                  const matx_vec_z_i8_t b,
                                  matx_vec_z_i8_t x)
{
    if (!ls || !A || !b || !x || !b->data || !x->data || b->stride <= 0
        || x->stride <= 0 || b->n < A->nrows || x->n < A->ncols) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
#if MATX_HAVE_OPENBLAS
    if (A->nrows == A->ncols && A->nrows > 0
        && A->nrows <= MATX_SMALL_DENSE_SOLVE_LIMIT) {
        return solve_small_dense_z(&ls->alloc, A, b, x);
    }
#endif
    matx_factor_sparse_z_i8_t F;
    F.reserved = NULL;
    F.alloc = ls->alloc;
    matx_status_t st = matx_factor_csc_z_i8(ls, A, &F);
    if (st != MATX_OK)
        return st;
    st = matx_solve_csc_z_i8_factor(ls, &F, b, x);
    matx_factor_csc_z_i8_destroy(ls, &F);
    return st;
}

// ---- Sparse Cholesky wrappers ----

matx_status_t matx_factor_chol_coo_d_i8(const matx_sparse_linsolve_t* ls,
                                        matx_coo_d_i8_t A,
                                        matx_factor_sparse_d_i8_t* out_F)
{
    if (!ls || !A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.factor_chol_csc_d_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    if (out_F->reserved && !factor_matches(ls, out_F->owner, &out_F->alloc, MATX_SPARSE_FACTOR_CHOLESKY))
        return MATX_ERR_INVALID_ARG;
    out_F->alloc = ls->alloc;
    matx_status_t status = ls->vt.factor_chol_csc_d_i8(&ls->alloc, A, out_F);
    if (out_F->reserved) {
        out_F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_CHOLESKY};
    }
    return status;
}

matx_status_t matx_solve_chol_coo_d_i8_factor(const matx_sparse_linsolve_t* ls,
                                              matx_factor_sparse_d_i8_t* F,
                                              const matx_double* b,
                                              matx_double* x)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY) || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.solve_chol_csc_d_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    return ls->vt.solve_chol_csc_d_i8(&ls->alloc, F, b, x);
}

void matx_factor_chol_coo_d_i8_destroy(const matx_sparse_linsolve_t* ls,
                                       matx_factor_sparse_d_i8_t* F)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY))
        return;
    if (ls->vt.factor_chol_csc_d_i8_destroy) {
        ls->vt.factor_chol_csc_d_i8_destroy(&ls->alloc, F);
        if (!F->reserved) F->owner.family = MATX_SPARSE_FACTOR_NONE;
    }
}

matx_status_t matx_solve_chol_coo_d_i8(const matx_sparse_linsolve_t* ls,
                                       matx_coo_d_i8_t A,
                                       const matx_double* b,
                                       matx_double* x)
{
    if (!ls || !A || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_factor_sparse_d_i8_t F;
    F.reserved = NULL;
    F.alloc = ls->alloc;
    matx_status_t st = matx_factor_chol_coo_d_i8(ls, A, &F);
    if (st != MATX_OK)
        return st;
    st = matx_solve_chol_coo_d_i8_factor(ls, &F, b, x);
    matx_factor_chol_coo_d_i8_destroy(ls, &F);
    return st;
}

// ---- Sparse Cholesky (complex HPD) ----

matx_status_t matx_factor_chol_coo_z_i8(const matx_sparse_linsolve_t* ls,
                                         matx_coo_z_i8_t A,
                                         matx_factor_sparse_z_i8_t* out_F)
{
    if (!ls || !A || !out_F) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.factor_chol_csc_z_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    if (out_F->reserved && !factor_matches(ls, out_F->owner, &out_F->alloc, MATX_SPARSE_FACTOR_CHOLESKY))
        return MATX_ERR_INVALID_ARG;
    out_F->alloc = ls->alloc;
    matx_status_t status = ls->vt.factor_chol_csc_z_i8(&ls->alloc, A, out_F);
    if (out_F->reserved) {
        out_F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_CHOLESKY};
    }
    return status;
}

matx_status_t matx_solve_chol_coo_z_i8_factor(const matx_sparse_linsolve_t* ls,
                                               matx_factor_sparse_z_i8_t* F,
                                               const matx_vec_z_i8_t b,
                                               matx_vec_z_i8_t x)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY) || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.solve_chol_csc_z_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    return ls->vt.solve_chol_csc_z_i8(&ls->alloc, F, b, x);
}

void matx_factor_chol_coo_z_i8_destroy(const matx_sparse_linsolve_t* ls,
                                        matx_factor_sparse_z_i8_t* F)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY))
        return;
    if (ls->vt.factor_chol_csc_z_i8_destroy) {
        ls->vt.factor_chol_csc_z_i8_destroy(&ls->alloc, F);
        if (!F->reserved) F->owner.family = MATX_SPARSE_FACTOR_NONE;
    }
}

// ---- Numeric-only refactorization ----

matx_status_t matx_refactor_csc_d_i8(const matx_sparse_linsolve_t* ls,
                                      matx_coo_d_i8_t A,
                                      matx_factor_sparse_d_i8_t* F)
{
    if (!ls || !A || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU)) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (!ls->vt.refactor_csc_d_i8) {
        MATX_ERROR("%s: operation not supported", __func__);
        return MATX_ERR_NOT_SUPPORTED;
    }
    return ls->vt.refactor_csc_d_i8(&ls->alloc, A, F);
}

bool matx_sparse_solver_available(matx_sparse_linsolve_backend_kind_t kind)
{
    switch (kind) {
#if MATX_HAVE_SUITESPARSE
    case MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU: return true;
#endif
#if MATX_HAVE_UMFPACK
    case MATX_LINSOLVE_BACKEND_UMFPACK: return true;
#endif
#if MATX_HAVE_CXSPARSE
    case MATX_LINSOLVE_BACKEND_CXSPARSE: return true;
#endif
#if MATX_HAVE_SUPERLU
    case MATX_LINSOLVE_BACKEND_SUPERLU: return true;
#endif
#if MATX_HAVE_MUMPS
    case MATX_LINSOLVE_BACKEND_MUMPS: return true;
#endif
    default: return false;
    }
}

size_t matx_sparse_solver_list(matx_sparse_linsolve_backend_kind_t* out, size_t capacity)
{
    size_t count = 0;
    for (int i = 0; i <= MATX_LINSOLVE_BACKEND_MUMPS; ++i) {
        matx_sparse_linsolve_backend_kind_t kind = (matx_sparse_linsolve_backend_kind_t)i;
        if (matx_sparse_solver_available(kind)) {
            if (out && count < capacity) out[count] = kind;
            ++count;
        }
    }
    return count;
}

matx_status_t matx_analyze_csc_d_i8(const matx_sparse_linsolve_t* ls, matx_coo_d_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_d_i8_t* F)
{
    if (!ls || !A || !F || F->reserved || A->nrows != A->ncols ||
        (ordering != MATX_ORDER_AMD && ordering != MATX_ORDER_COLAMD))
        return MATX_ERR_INVALID_ARG;
    if (!ls->vt.analyze_d) return MATX_ERR_NOT_SUPPORTED;
    F->alloc = ls->alloc;
    matx_status_t status = ls->vt.analyze_d(&ls->alloc, A, ordering, F);
    if (F->reserved) F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_LU};
    return status;
}

matx_status_t matx_sparse_factor_stats_d_i8(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_d_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !stats) return MATX_ERR_INVALID_ARG;
    return ls->vt.stats_d ? ls->vt.stats_d(F, stats) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_solve_csc_d_i8_factor_mrhs(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_d_i8_t* F, matx_trans_t trans, matx_int64_t n, matx_int64_t nrhs,
    const double* B, double* X)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !B || !X || n <= 0 || nrhs <= 0 ||
        (uint64_t)nrhs > SIZE_MAX / sizeof(*B) / (uint64_t)n ||
        (trans != MATX_NO_TRANS && trans != MATX_TRANS && trans != MATX_CONJ_TRANS))
        return MATX_ERR_INVALID_ARG;
    return ls->vt.solve_ex_d ? ls->vt.solve_ex_d(F, trans, n, nrhs, B, X) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_solve_chol_coo_d_i8_factor_mrhs(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_d_i8_t* F, matx_int64_t n, matx_int64_t nrhs, const double* B, double* X)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY) || !B || !X || n <= 0 || nrhs <= 0 ||
        (uint64_t)nrhs > SIZE_MAX / sizeof(*B) / (uint64_t)n)
        return MATX_ERR_INVALID_ARG;
    return ls->vt.chol_batch_d ? ls->vt.chol_batch_d(F, n, nrhs, B, X) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_analyze_csc_z_i8(const matx_sparse_linsolve_t* ls, matx_coo_z_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_z_i8_t* F)
{
    if (!ls || !A || !F || F->reserved || A->nrows != A->ncols ||
        (ordering != MATX_ORDER_AMD && ordering != MATX_ORDER_COLAMD))
        return MATX_ERR_INVALID_ARG;
    if (!ls->vt.analyze_z) return MATX_ERR_NOT_SUPPORTED;
    F->alloc = ls->alloc;
    matx_status_t status = ls->vt.analyze_z(&ls->alloc, A, ordering, F);
    if (F->reserved) F->owner = (matx_sparse_solver_plan_t){ls->kind, MATX_SPARSE_FACTOR_LU};
    return status;
}

matx_status_t matx_sparse_factor_stats_z_i8(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_z_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !stats) return MATX_ERR_INVALID_ARG;
    return ls->vt.stats_z ? ls->vt.stats_z(F, stats) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_solve_csc_z_i8_factor_mrhs(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_z_i8_t* F, matx_trans_t trans, matx_int64_t n, matx_int64_t nrhs,
    const matx_complex_d_t* B, matx_complex_d_t* X)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU) || !B || !X || n <= 0 || nrhs <= 0 ||
        (uint64_t)nrhs > SIZE_MAX / sizeof(*B) / (uint64_t)n ||
        (trans != MATX_NO_TRANS && trans != MATX_TRANS && trans != MATX_CONJ_TRANS))
        return MATX_ERR_INVALID_ARG;
    return ls->vt.solve_ex_z ? ls->vt.solve_ex_z(F, trans, n, nrhs, B, X) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_solve_chol_coo_z_i8_factor_mrhs(const matx_sparse_linsolve_t* ls,
    matx_factor_sparse_z_i8_t* F, matx_int64_t n, matx_int64_t nrhs, const matx_complex_d_t* B, matx_complex_d_t* X)
{
    if (!ls || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_CHOLESKY) || !B || !X || n <= 0 || nrhs <= 0 ||
        (uint64_t)nrhs > SIZE_MAX / sizeof(*B) / (uint64_t)n)
        return MATX_ERR_INVALID_ARG;
    return ls->vt.chol_batch_z ? ls->vt.chol_batch_z(F, n, nrhs, B, X) : MATX_ERR_NOT_SUPPORTED;
}

matx_status_t matx_refactor_csc_z_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F)
{
    if (!ls || !A || !F || !F->reserved ||
        !factor_matches(ls, F->owner, &F->alloc, MATX_SPARSE_FACTOR_LU)) return MATX_ERR_INVALID_ARG;
    if (!ls->vt.refactor_csc_z_i8) return MATX_ERR_NOT_SUPPORTED;
    return ls->vt.refactor_csc_z_i8(&ls->alloc, A, F);
}

matx_status_t matx_solve_chol_coo_z_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_z_i8_t A, matx_vec_z_i8_t b, matx_vec_z_i8_t x)
{
    if (!ls || !A || !b || !x) return MATX_ERR_INVALID_ARG;
    matx_factor_sparse_z_i8_t F = {0};
    matx_status_t st = matx_factor_chol_coo_z_i8(ls, A, &F);
    if (st != MATX_OK) return st;
    st = matx_solve_chol_coo_z_i8_factor(ls, &F, b, x);
    matx_factor_chol_coo_z_i8_destroy(ls, &F);
    return st;
}

matx_status_t matx_sparse_solver_select(matx_int64_t n, matx_int64_t nnz,
    bool positive_definite, bool reuse_pattern, matx_sparse_solver_plan_t* plan)
{
    if (!plan || n <= 0 || nnz <= 0) return MATX_ERR_INVALID_ARG;
    const matx_sparse_linsolve_backend_kind_t klu = MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU;
    const matx_sparse_linsolve_backend_kind_t umf = MATX_LINSOLVE_BACKEND_UMFPACK;
    const matx_sparse_linsolve_backend_kind_t mumps = MATX_LINSOLVE_BACKEND_MUMPS;
    if (positive_definite && !reuse_pattern && matx_sparse_solver_available(klu)) {
        *plan = (matx_sparse_solver_plan_t){klu, MATX_SPARSE_FACTOR_CHOLESKY};
        return MATX_OK;
    }
    // Heuristic only. Prefer KLU for circuit-like sparsity and a multifrontal
    // solver for larger, more connected systems. Never silently lose reuse.
    const bool sparse = nnz / n < 10;
    const matx_sparse_linsolve_backend_kind_t candidates[] = {
        sparse ? klu : (n >= 100000 && !reuse_pattern ? mumps : umf),
        umf, klu, mumps, MATX_LINSOLVE_BACKEND_SUPERLU, MATX_LINSOLVE_BACKEND_CXSPARSE
    };
    for (size_t i = 0; i < sizeof(candidates)/sizeof(candidates[0]); ++i) {
        matx_sparse_linsolve_backend_kind_t k = candidates[i];
        if (reuse_pattern && k != klu && k != umf) continue;
        if (k == MATX_LINSOLVE_BACKEND_SUPERLU && (n >= INT_MAX || nnz > INT_MAX)) continue;
        if (!matx_sparse_solver_available(k)) continue;
        *plan = (matx_sparse_solver_plan_t){k, MATX_SPARSE_FACTOR_LU};
        return MATX_OK;
    }
    return MATX_ERR_NOT_SUPPORTED;
}
