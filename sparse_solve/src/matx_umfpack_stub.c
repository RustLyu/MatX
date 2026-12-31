#include "matx_ss_index.h"
#include "matx/matx_log.h"
#include "matx_refactor_internal.h"
#include "matx/matx_sparse_solve.h"
#include "matx/matx_types_internal.h"

#include <stdlib.h>
#include <stdatomic.h>
#include <string.h>

#if MATX_HAVE_UMFPACK
#include "umfpack.h"
#endif

/**
 * @brief Double-precision real sparse matrix factorization handle for UMFPACK
 */
typedef struct matx_factor_sparse_d_i8_umfpack
{
    matx_refactor_pattern pattern;
    matx_sparse_factor_stats_t stats;
    void* symbolic;
    void* numeric;
    matx_int_t n;
    matx_int_t nnz;
    matx_int_t* Ap;
    matx_int_t* Ai;
    matx_double* Ax;
    matx_int_t* solve_iwork;
    matx_double* solve_work;
    atomic_bool solve_busy;
} matx_factor_sparse_d_i8_umfpack_t;

/**
 * @brief Double-precision complex sparse matrix factorization handle for UMFPACK
 */
typedef struct matx_factor_sparse_z_i8_umfpack
{
#if MATX_HAVE_UMFPACK
    matx_refactor_pattern pattern;
    double *next_x, *next_z;
    matx_sparse_factor_stats_t stats;
    void* symbolic;
    void* numeric;
    matx_int_t n;
    matx_int_t nnz;
    matx_int_t* Ap;
    matx_int_t* Ai;
    matx_double* Ax;
    matx_double* Az;
    matx_int_t* solve_iwork;
    matx_double* solve_work;
    matx_double* solve_vectors;
    atomic_bool solve_busy;
#endif
    int unused;
} matx_factor_sparse_z_i8_umfpack_t;

/**
 * @brief Destroy real f64 sparse factorization handle
 * @param F Factorization handle
 */
static void umf_factor_csc_d_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_d_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_d_i8_umfpack_t* ptr = (matx_factor_sparse_d_i8_umfpack_t*) F->reserved;
    F->reserved = NULL;
#if MATX_HAVE_UMFPACK
    if (ptr->numeric)
        MATX_UMF_D(free_numeric)(&ptr->numeric);
    if (ptr->symbolic)
        MATX_UMF_D(free_symbolic)(&ptr->symbolic);
#endif
    matx_pattern_free(alloc, &ptr->pattern);
    matx_free(alloc, ptr->Ax);
    matx_free(alloc, ptr->solve_iwork);
    matx_free(alloc, ptr->solve_work);
    matx_free(alloc, ptr);
}

/**
 * @brief Perform LU factorization for real CSC matrix using UMFPACK
 * @param A Input COO matrix
 * @param out_F Output factorization handle
 * @return matx_status_t
 */
#if MATX_HAVE_UMFPACK
static matx_status_t umf_analyze_d(const matx_alloc_t* alloc, matx_coo_d_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_d_i8_t* out_F)
{
    matx_status_t st = coo_to_csc_d_i8(A);
    if (st != MATX_OK) return st;
    matx_factor_sparse_d_i8_umfpack_t* F = matx_malloc(alloc, sizeof(*F));
    if (!F) return MATX_ERR_OUT_OF_MEMORY;
    memset(F, 0, sizeof(*F));
    atomic_init(&F->solve_busy, 0);
    out_F->reserved = F;
    F->n = A->nrows;
    F->nnz = A->handle_csc->nnz;
    st = matx_pattern_init(alloc, &F->pattern, A);
    if (st != MATX_OK) {
        umf_factor_csc_d_i8_destroy(alloc, out_F);
        return st;
    }
    F->Ap = F->pattern.columns;
    F->Ai = F->pattern.rows;
    double control[UMFPACK_CONTROL];
    MATX_UMF_D(defaults)(control);
    control[UMFPACK_ORDERING] = UMFPACK_ORDERING_AMD;
    if (ordering == MATX_ORDER_COLAMD)
        control[UMFPACK_STRATEGY] = UMFPACK_STRATEGY_UNSYMMETRIC;
    if (MATX_UMF_D(symbolic)(F->n, F->n, F->Ap, F->Ai, NULL, &F->symbolic,
                            control, NULL) != UMFPACK_OK) {
        umf_factor_csc_d_i8_destroy(alloc, out_F);
        return MATX_ERR_INTERNAL;
    }
    if ((uint64_t) F->n <= SIZE_MAX / (5 * sizeof(matx_double))
        && (uint64_t) F->n <= SIZE_MAX / sizeof(matx_int_t)) {
        F->solve_iwork = (matx_int_t*) matx_malloc(
            alloc, (size_t) F->n * sizeof(matx_int_t));
        F->solve_work = (matx_double*) matx_malloc(
            alloc, (size_t) F->n * 5 * sizeof(matx_double));
        if (!F->solve_iwork || !F->solve_work) {
            matx_free(alloc, F->solve_iwork);
            matx_free(alloc, F->solve_work);
            F->solve_iwork = NULL;
            F->solve_work = NULL;
        }
    }


    return MATX_OK;
}

static matx_status_t umf_refactor_csc_d_i8(const matx_alloc_t* alloc, matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* F)
{
    (void)alloc;
    matx_factor_sparse_d_i8_umfpack_t* p = F->reserved;
    matx_status_t st = matx_pattern_values(&F->alloc, &p->pattern, A);
    if (st != MATX_OK) return st;

    double info[UMFPACK_INFO];
    void* next = NULL;
    int status = MATX_UMF_D(numeric)(p->Ap, p->Ai, p->pattern.work,
                                    p->symbolic, &next, NULL, info);
    if (status != UMFPACK_OK) {
        if (next) MATX_UMF_D(free_numeric)(&next);
        return MATX_ERR_INTERNAL;
    }
    if (p->numeric) MATX_UMF_D(free_numeric)(&p->numeric);
    p->numeric = next;
    double* old = p->Ax;
    p->Ax = p->pattern.work;
    p->pattern.work = old;
    p->stats = (matx_sparse_factor_stats_t){p->n, (matx_int_t)info[UMFPACK_LNZ],
        (matx_int_t)info[UMFPACK_UNZ], info[UMFPACK_RCOND],
        (size_t)(info[UMFPACK_NUMERIC_SIZE] * info[UMFPACK_SIZE_OF_UNIT])};
    return MATX_OK;
}

static matx_status_t umf_stats_d(matx_factor_sparse_d_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    matx_factor_sparse_d_i8_umfpack_t* p = F->reserved;
    if (!p->numeric) return MATX_ERR_INVALID_ARG;
    *stats = p->stats;
    return MATX_OK;
}
#endif

static matx_status_t umf_factor_csc_d_i8(const matx_alloc_t* alloc, matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* F)
{
#if MATX_HAVE_UMFPACK
    if (!A || !F || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
    matx_factor_sparse_d_i8_t next = {.alloc = *alloc};
    matx_status_t st = umf_analyze_d(alloc, A, MATX_ORDER_AMD, &next);
    if (st == MATX_OK) st = umf_refactor_csc_d_i8(alloc, A, &next);
    if (st != MATX_OK) {
        umf_factor_csc_d_i8_destroy(alloc, &next);
        return st;
    }
    umf_factor_csc_d_i8_destroy(alloc, F);
    *F = next;
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}

/**
 * @brief Solve real linear system Ax = b using pre-factored LU
 * @param F Factor handle
 * @param b RHS vector
 * @param x Solution vector
 * @return matx_status_t
 */
static matx_status_t umf_system_d(int system, const matx_alloc_t* alloc,
                                        matx_factor_sparse_d_i8_t* F,
                                        const matx_double* b,
                                        matx_double* x)
{
    if (!F || !F->reserved || !b || !x) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
#if !MATX_HAVE_UMFPACK
    (void) alloc;
    (void) F;
    (void) b;
    (void) x;
    MATX_ERROR("%s: operation not supported", __func__);
    return MATX_ERR_NOT_SUPPORTED;
#else
    matx_factor_sparse_d_i8_umfpack_t* ptr = (matx_factor_sparse_d_i8_umfpack_t*) F->reserved;
    if (!ptr->numeric) return MATX_ERR_INVALID_ARG;
    int status;
    if (ptr->solve_iwork && ptr->solve_work && x != b
        && !atomic_exchange_explicit(&ptr->solve_busy, 1, memory_order_acquire)) {
        status = MATX_UMF_D(wsolve)(system,
                                   (const matx_int_t*) ptr->Ap,
                                   (const matx_int_t*) ptr->Ai,
                                   (const double*) ptr->Ax,
                                   (double*) x,
                                   (const double*) b,
                                   ptr->numeric,
                                   NULL,
                                   NULL,
                                   (matx_int_t*) ptr->solve_iwork,
                                   (double*) ptr->solve_work);
        atomic_store_explicit(&ptr->solve_busy, 0, memory_order_release);
    } else {
        /* UMFPACK iterative refinement needs the original right-hand side. */
        double* copy = NULL;
        if (x == b) {
            if ((uint64_t) ptr->n > SIZE_MAX / sizeof(double)) return MATX_ERR_INVALID_ARG;
            size_t bytes = (size_t) ptr->n * sizeof(double);
            copy = matx_malloc(alloc, bytes);
            if (!copy) return MATX_ERR_OUT_OF_MEMORY;
            memcpy(copy, b, bytes);
            b = copy;
        }
        status = MATX_UMF_D(solve)(system,
                                  (const matx_int_t*) ptr->Ap,
                                  (const matx_int_t*) ptr->Ai,
                                  (const double*) ptr->Ax,
                                  (double*) x,
                                  (const double*) b,
                                  ptr->numeric,
                                  NULL,
                                  NULL);
        if (copy) matx_free(alloc, copy);
    }
    if (status != UMFPACK_OK) {
        MATX_ERROR("umfpack_dl_solve failed status=%d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
#endif
}

static matx_status_t umf_solve_csc_d_i8(const matx_alloc_t* alloc,
                                        matx_factor_sparse_d_i8_t* F,
                                        const matx_double* b,
                                        matx_double* x)
{
    return umf_system_d(0, alloc, F, b, x);
}

#if MATX_HAVE_UMFPACK
static matx_status_t umf_solve_ex_d(matx_factor_sparse_d_i8_t* F, matx_trans_t trans, matx_int_t n,
    matx_int_t nrhs, const double* B, double* X)
{
    matx_factor_sparse_d_i8_umfpack_t* p = F->reserved;
    if (!p->numeric || n != p->n) return MATX_ERR_INVALID_ARG;
    const int system = trans == MATX_NO_TRANS ? UMFPACK_A
                      : trans == MATX_TRANS ? UMFPACK_Aat : UMFPACK_At;
    for (matx_int_t j = 0; j < nrhs; ++j) {
        matx_status_t st = umf_system_d(system, &F->alloc, F, B + n*j, X + n*j);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}
#endif

// ==================== Complex c64 Implementation ====================

/**
 * @brief Destroy complex c64 sparse factorization handle
 * @param F Complex factorization handle
 */
static void umf_factor_csc_z_i8_destroy(const matx_alloc_t* alloc, matx_factor_sparse_z_i8_t* F)
{
    if (!F || !F->reserved)
        return;
    matx_factor_sparse_z_i8_umfpack_t* ptr = (matx_factor_sparse_z_i8_umfpack_t*) F->reserved;
    F->reserved = NULL;
#if MATX_HAVE_UMFPACK
    if (ptr->numeric)
        MATX_UMF_Z(free_numeric)(&ptr->numeric);
    if (ptr->symbolic)
        MATX_UMF_Z(free_symbolic)(&ptr->symbolic);
#endif
    #if MATX_HAVE_UMFPACK
    matx_pattern_free(alloc, &ptr->pattern);
    matx_free(alloc, ptr->next_x);
    matx_free(alloc, ptr->next_z);
    matx_free(alloc, ptr->Ax);
    matx_free(alloc, ptr->Az);
    matx_free(alloc, ptr->solve_iwork);
    matx_free(alloc, ptr->solve_work);
    matx_free(alloc, ptr->solve_vectors);
#endif
    matx_free(alloc, ptr);
}

/**
 * @brief Perform LU factorization for complex CSC matrix using UMFPACK
 * @param A Input complex COO matrix
 * @param out_F Output complex factorization handle
 * @return matx_status_t
 */
#if MATX_HAVE_UMFPACK
static matx_status_t umf_analyze_z(const matx_alloc_t* alloc, matx_coo_z_i8_t A,
    matx_ordering_t ordering, matx_factor_sparse_z_i8_t* out_F)
{
    matx_status_t st = coo_to_csc_z_i8(A);
    if (st != MATX_OK) return st;
    matx_factor_sparse_z_i8_umfpack_t* F = matx_malloc(alloc, sizeof(*F));
    if (!F) return MATX_ERR_OUT_OF_MEMORY;
    memset(F, 0, sizeof(*F));
    atomic_init(&F->solve_busy, 0);
    out_F->reserved = F;
    F->n = A->nrows;
    F->nnz = A->handle_csc->nnz;
    st = matx_pattern_init_z(alloc, &F->pattern, A);
    if (st != MATX_OK) {
        umf_factor_csc_z_i8_destroy(alloc, out_F);
        return st;
    }
    F->Ap = F->pattern.columns;
    F->Ai = F->pattern.rows;
    double control[UMFPACK_CONTROL];
    MATX_UMF_Z(defaults)(control);
    control[UMFPACK_ORDERING] = UMFPACK_ORDERING_AMD;
    if (ordering == MATX_ORDER_COLAMD)
        control[UMFPACK_STRATEGY] = UMFPACK_STRATEGY_UNSYMMETRIC;
    if (MATX_UMF_Z(symbolic)(F->n, F->n, F->Ap, F->Ai, NULL, NULL, &F->symbolic,
                            control, NULL) != UMFPACK_OK) {
        umf_factor_csc_z_i8_destroy(alloc, out_F);
        return MATX_ERR_INTERNAL;
    }
    if ((uint64_t) F->n <= SIZE_MAX / (10 * sizeof(matx_double))
        && (uint64_t) F->n <= SIZE_MAX / (4 * sizeof(matx_int_t))) {
        F->solve_iwork = (matx_int_t*) matx_malloc(
            alloc, (size_t) F->n * 4 * sizeof(matx_int_t));
        F->solve_work = (matx_double*) matx_malloc(
            alloc, (size_t) F->n * 10 * sizeof(matx_double));
        F->solve_vectors = (matx_double*) matx_malloc(
            alloc, (size_t) F->n * 4 * sizeof(matx_double));
        if (!F->solve_iwork || !F->solve_work || !F->solve_vectors) {
            matx_free(alloc, F->solve_iwork);
            matx_free(alloc, F->solve_work);
            matx_free(alloc, F->solve_vectors);
            F->solve_iwork = NULL;
            F->solve_work = NULL;
            F->solve_vectors = NULL;
        }
    }


    return MATX_OK;
}

static matx_status_t umf_refactor_csc_z_i8(const matx_alloc_t* alloc, matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F)
{
    (void)alloc;
    matx_factor_sparse_z_i8_umfpack_t* p = F->reserved;
    matx_status_t st = matx_pattern_values_z(&F->alloc, &p->pattern, A);
    if (st != MATX_OK) return st;

    if (!p->next_x) p->next_x = matx_malloc(&F->alloc, p->nnz * sizeof(double));
    if (!p->next_z) p->next_z = matx_malloc(&F->alloc, p->nnz * sizeof(double));
    if (!p->next_x || !p->next_z) return MATX_ERR_OUT_OF_MEMORY;
    for (matx_int_t k = 0; k < p->nnz; ++k) {
        p->next_x[k] = p->pattern.zwork[k].real;
        p->next_z[k] = p->pattern.zwork[k].imag;
    }

    double info[UMFPACK_INFO];
    void* next = NULL;
    int status = MATX_UMF_Z(numeric)(p->Ap, p->Ai, p->next_x, p->next_z,
                                    p->symbolic, &next, NULL, info);
    if (status != UMFPACK_OK) {
        if (next) MATX_UMF_Z(free_numeric)(&next);
        return MATX_ERR_INTERNAL;
    }
    if (p->numeric) MATX_UMF_Z(free_numeric)(&p->numeric);
    p->numeric = next;
    double* old = p->Ax;
    p->Ax = p->next_x;
    p->next_x = old;
    old = p->Az;
    p->Az = p->next_z;
    p->next_z = old;
    p->stats = (matx_sparse_factor_stats_t){p->n, (matx_int_t)info[UMFPACK_LNZ],
        (matx_int_t)info[UMFPACK_UNZ], info[UMFPACK_RCOND],
        (size_t)(info[UMFPACK_NUMERIC_SIZE] * info[UMFPACK_SIZE_OF_UNIT])};
    return MATX_OK;
}

static matx_status_t umf_stats_z(matx_factor_sparse_z_i8_t* F, matx_sparse_factor_stats_t* stats)
{
    matx_factor_sparse_z_i8_umfpack_t* p = F->reserved;
    if (!p->numeric) return MATX_ERR_INVALID_ARG;
    *stats = p->stats;
    return MATX_OK;
}
#endif

static matx_status_t umf_factor_csc_z_i8(const matx_alloc_t* alloc, matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F)
{
#if MATX_HAVE_UMFPACK
    if (!A || !F || A->nrows != A->ncols) return MATX_ERR_INVALID_ARG;
    matx_factor_sparse_z_i8_t next = {.alloc = *alloc};
    matx_status_t st = umf_analyze_z(alloc, A, MATX_ORDER_AMD, &next);
    if (st == MATX_OK) st = umf_refactor_csc_z_i8(alloc, A, &next);
    if (st != MATX_OK) {
        umf_factor_csc_z_i8_destroy(alloc, &next);
        return st;
    }
    umf_factor_csc_z_i8_destroy(alloc, F);
    *F = next;
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}

/**
 * @brief Solve complex linear system Ax = b using pre-factored LU
 * @param F Complex factor handle
 * @param b Complex RHS vector
 * @param x Complex solution vector
 * @return matx_status_t
 */
static matx_status_t umf_system_z(int system, const matx_alloc_t* alloc,
                                        matx_factor_sparse_z_i8_t* F,
                                        const matx_vec_z_i8_t b,
                                        matx_vec_z_i8_t x)
{
    if (!F || !F->reserved || !b || !x || !b->data || !x->data
        || b->stride <= 0 || x->stride <= 0) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
#if !MATX_HAVE_UMFPACK
    (void) alloc;
    (void) F;
    (void) b;
    (void) x;
    MATX_ERROR("%s: operation not supported", __func__);
    return MATX_ERR_NOT_SUPPORTED;
#else
    matx_factor_sparse_z_i8_umfpack_t* ptr = (matx_factor_sparse_z_i8_umfpack_t*) F->reserved;
    if (!ptr->numeric) return MATX_ERR_INVALID_ARG;
    if (b->n < ptr->n || x->n < ptr->n
        || (uint64_t) ptr->n > SIZE_MAX / (4 * sizeof(matx_double))) {
        MATX_ERROR("%s: vector length mismatch", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    const int use_workspace = ptr->solve_iwork && ptr->solve_work && ptr->solve_vectors
        && !atomic_exchange_explicit(&ptr->solve_busy, 1, memory_order_acquire);
    const size_t vector_bytes = (size_t) ptr->n * sizeof(matx_double);
    matx_double* vectors = use_workspace
        ? ptr->solve_vectors
        : (matx_double*) matx_malloc(alloc, vector_bytes * 4);
    if (!vectors) {
        MATX_ERROR("%s: out of memory", __func__);
        return MATX_ERR_OUT_OF_MEMORY;
    }
    matx_double* b_umf_x = vectors;
    matx_double* b_umf_z = vectors + ptr->n;
    matx_double* x_umf_x = vectors + 2 * ptr->n;
    matx_double* x_umf_z = vectors + 3 * ptr->n;

    for (matx_int_t i = 0; i < ptr->n; ++i) {
        const matx_complex_d_t value = b->data[i * b->stride];
        b_umf_x[i] = value.real;
        b_umf_z[i] = value.imag;
    }

    int status;
    if (use_workspace) {
        status = MATX_UMF_Z(wsolve)(system,
                                   (const matx_int_t*) ptr->Ap,
                                   (const matx_int_t*) ptr->Ai,
                                   (const double*) ptr->Ax,
                                   (const double*) ptr->Az,
                                   x_umf_x,
                                   x_umf_z,
                                   b_umf_x,
                                   b_umf_z,
                                   ptr->numeric,
                                   NULL,
                                   NULL,
                                   (matx_int_t*) ptr->solve_iwork,
                                   (double*) ptr->solve_work);
    } else {
        status = MATX_UMF_Z(solve)(system,
                                  (const matx_int_t*) ptr->Ap,
                                  (const matx_int_t*) ptr->Ai,
                                  (const double*) ptr->Ax,
                                  (const double*) ptr->Az,
                                  x_umf_x,
                                  x_umf_z,
                                  b_umf_x,
                                  b_umf_z,
                                  ptr->numeric,
                                  NULL,
                                  NULL);
    }
    if (status == UMFPACK_OK) {
        for (matx_int_t i = 0; i < ptr->n; ++i) {
            x->data[i * x->stride].real = x_umf_x[i];
            x->data[i * x->stride].imag = x_umf_z[i];
        }
    }

    if (use_workspace)
        atomic_store_explicit(&ptr->solve_busy, 0, memory_order_release);
    else
        matx_free(alloc, vectors);

    if (status != UMFPACK_OK) {
        MATX_ERROR("umfpack_zl_solve failed status=%d", status);
        return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
#endif
}

static matx_status_t umf_solve_csc_z_i8(const matx_alloc_t* alloc,
                                        matx_factor_sparse_z_i8_t* F,
                                        const matx_vec_z_i8_t b,
                                        matx_vec_z_i8_t x)
{
    return umf_system_z(0, alloc, F, b, x);
}

#if MATX_HAVE_UMFPACK
static matx_status_t umf_solve_ex_z(matx_factor_sparse_z_i8_t* F, matx_trans_t trans, matx_int_t n,
    matx_int_t nrhs, const matx_complex_d_t* B, matx_complex_d_t* X)
{
    matx_factor_sparse_z_i8_umfpack_t* p = F->reserved;
    if (!p->numeric || n != p->n) return MATX_ERR_INVALID_ARG;
    const int system = trans == MATX_NO_TRANS ? UMFPACK_A
                      : trans == MATX_TRANS ? UMFPACK_Aat : UMFPACK_At;
    for (matx_int_t j = 0; j < nrhs; ++j) {
        matx_vec_z_i8_opaque_t b = {.n = n, .stride = 1, .data = (matx_complex_d_t*)(B + n*j)};
        matx_vec_z_i8_opaque_t x = {.n = n, .stride = 1, .data = X + n*j};
        matx_status_t st = umf_system_z(system, &F->alloc, F, &b, &x);
        if (st != MATX_OK) return st;
    }
    return MATX_OK;
}
#endif

/**
 * @brief Create UMFPACK linear solver backend (real + complex)
 * @return Fully initialized sparse linear solver interface
 */
matx_sparse_linsolve_t matx_linsolve_make_umfpack(matx_alloc_t alloc)
{
    matx_sparse_linsolve_t ls = {.kind = MATX_LINSOLVE_BACKEND_UMFPACK,
                                 .alloc = alloc,
                                 .vt = {.factor_csc_d_i8 = &umf_factor_csc_d_i8,
                                        .solve_csc_d_i8 = &umf_solve_csc_d_i8,
                                        .factor_csc_d_i8_destroy = &umf_factor_csc_d_i8_destroy,
                                        .factor_csc_z_i8 = &umf_factor_csc_z_i8,
                                        .solve_csc_z_i8 = &umf_solve_csc_z_i8,
                                        .factor_csc_z_i8_destroy = &umf_factor_csc_z_i8_destroy,
#if MATX_HAVE_UMFPACK
        .analyze_d = umf_analyze_d, .stats_d = umf_stats_d,
        .solve_ex_d = umf_solve_ex_d, .refactor_csc_d_i8 = umf_refactor_csc_d_i8,
        .analyze_z = umf_analyze_z, .stats_z = umf_stats_z,
        .solve_ex_z = umf_solve_ex_z, .refactor_csc_z_i8 = umf_refactor_csc_z_i8,
#endif
    }};
    return ls;
}
