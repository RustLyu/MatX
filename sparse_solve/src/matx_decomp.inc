/* Included once per scalar type by matx_suitesparse_stub.c. */
struct MX_HANDLE {
    matx_int_t m, n;
    MX_FACTOR ldl;
#if MATX_HAVE_CXSPARSE
    MX_CS(s) * symbolic;
    MX_CS(n) * numeric;
#endif
};

matx_status_t MX_API(sparse_decomp_destroy)(MX_HANDLE_T* handle)
{
    if (!handle)
        return MATX_ERR_INVALID_ARG;
    MX_HANDLE_T f = *handle;
    if (!f)
        return MATX_OK;
#if MATX_HAVE_SUITESPARSE
    if (f->ldl.reserved)
        MX_DROP_LDL(&f->ldl.alloc, &f->ldl);
#endif
#if MATX_HAVE_CXSPARSE
    if (f->numeric)
        MX_CS(_nfree)(f->numeric);
    if (f->symbolic)
        MX_CS(_sfree)(f->symbolic);
#endif
    free(f);
    *handle = NULL;
    return MATX_OK;
}
matx_status_t MX_API(sparse_ldl_factor)(MX_COO a, MX_HANDLE_T* out)
{
    if (!a || !out || *out || a->nrows != a->ncols || a->nrows <= 0)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_SUITESPARSE
    MX_HANDLE_T f = calloc(1, sizeof(*f));
    if (!f)
        return MATX_ERR_OUT_OF_MEMORY;
    f->m = f->n = a->nrows;
    f->ldl.alloc = a->alloc;
    matx_status_t st = MX_MAKE_LDL(1, &a->alloc, a, &f->ldl);
    if (st != MATX_OK) {
        MX_API(sparse_decomp_destroy)(&f);
        return st;
    }
    *out = f;
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t MX_API(sparse_inertia)(MX_HANDLE_T f, matx_inertia_t* out)
{
    if (!f || !f->ldl.reserved || !out)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_SUITESPARSE
    cholmod_factor* l = ((MX_CHOL_FACTOR*)f->ldl.reserved)->L;
    if (l->is_ll || l->is_super || !l->p || !l->x)
        return MATX_ERR_NOT_SUPPORTED;
    matx_inertia_t result = {0};
    for (matx_int_t i = 0; i < f->n; i++) {
        size_t p = ((matx_int_t*)l->p)[i];
        double d = ((double*)l->x)[p * (l->xtype == CHOLMOD_COMPLEX ? 2 : 1)];
        if (!isfinite(d))
            return MATX_ERR_INTERNAL;
        if (d > 0)
            result.positive++;
        else if (d < 0)
            result.negative++;
        else
            result.zero++;
    }
    *out = result;
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t MX_API(sparse_qr_factor)(MX_COO a, MX_HANDLE_T* out)
{
    if (!a || !out || *out || a->nrows < a->ncols || a->ncols <= 0)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_CXSPARSE
    if (a->nrows > MATX_INT_MAX - a->ncols)
        return MATX_ERR_INVALID_ARG;
    matx_status_t st = MX_CONVERT(a);
    if (st == MATX_OK)
        st = MX_REMAP(a);
    if (st != MATX_OK)
        return st;
    MX_HANDLE_T f = calloc(1, sizeof(*f));
    if (!f)
        return MATX_ERR_OUT_OF_MEMORY;
    f->m = a->nrows;
    f->n = a->ncols;
    MX_CS()
    matrix = {.m = f->m,
              .n = f->n,
              .nz = -1,
              .nzmax = a->handle_csc->nnz,
              .p = a->handle_csc->col_ptr,
              .i = a->handle_csc->row_ind,
              .x = (MX_WORK*)a->handle_csc->values};
    f->symbolic = MX_CS(_sqr)(3, &matrix, 1);
    if (f->symbolic)
        f->numeric = MX_CS(_qr)(&matrix, f->symbolic);
    if (!f->numeric) {
        MX_API(sparse_decomp_destroy)(&f);
        return MATX_ERR_INTERNAL;
    }
    MX_CS()* r = f->numeric->U;
    for (matx_int_t j = 0; j < f->n; j++) {
        matx_int_t p = r->p[j + 1] - 1;
        if (p < r->p[j] || r->i[p] != j || !isfinite(MX_MAGNITUDE(r->x[p])) || MX_MAGNITUDE(r->x[p]) == 0) {
            MX_API(sparse_decomp_destroy)(&f);
            return MATX_ERR_INTERNAL;
        }
    }
    *out = f;
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t MX_API(sparse_factor_solve)(MX_HANDLE_T f, matx_int_t nrhs, const MX_SCALAR* rhs, MX_SCALAR* x)
{
    if (!f || !rhs || !x || nrhs <= 0 || (uint64_t)nrhs > SIZE_MAX / sizeof(*x) / (uint64_t)f->m)
        return MATX_ERR_INVALID_ARG;
    MX_SCALAR* tmp = malloc((size_t)nrhs * f->n * sizeof(*x));
    if (!tmp)
        return MATX_ERR_OUT_OF_MEMORY;
    matx_status_t rc = MATX_ERR_NOT_SUPPORTED;
#if MATX_HAVE_SUITESPARSE
    if (f->ldl.reserved)
        rc = MX_BATCH(&f->ldl, f->n, nrhs, rhs, tmp);
#endif
#if MATX_HAVE_CXSPARSE
    if (f->numeric) {
        MX_CS(s)* s = f->symbolic;
        MX_CS(n)* q = f->numeric;
        MX_WORK* work = calloc(s->m2, sizeof(*work));
        rc = work ? MATX_OK : MATX_ERR_OUT_OF_MEMORY;
        for (matx_int_t j = 0; j < nrhs && rc == MATX_OK; j++) {
            memset(work, 0, (size_t)s->m2 * sizeof(*work));
            if (!MX_CS(_ipvec)(s->pinv, (const MX_WORK*)(rhs + (size_t)j * f->m), work, f->m))
                rc = MATX_ERR_INTERNAL;
            for (matx_int_t k = 0; k < f->n; k++)
                if (!MX_CS(_happly)(q->L, k, q->B[k], work))
                    rc = MATX_ERR_INTERNAL;
            if (!MX_CS(_usolve)(q->U, work) ||
                !MX_CS(_ipvec)(s->q, work, (MX_WORK*)(tmp + (size_t)j * f->n), f->n))
                rc = MATX_ERR_INTERNAL;
            for (matx_int_t k = 0; k < f->n; k++)
                if (!isfinite(MX_MAGNITUDE(work[k])))
                    rc = MATX_ERR_INTERNAL;
        }
        free(work);
    }
#endif
    if (rc == MATX_OK)
        memcpy(x, tmp, (size_t)nrhs * f->n * sizeof(*x));
    free(tmp);
    return rc;
}