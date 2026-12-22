#ifndef MATX_SPGEMM_REF_H
#define MATX_SPGEMM_REF_H

#include "matx/matx_sparse_compute.h"
#include "matx/matx_types_internal.h"
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    matx_int64_t row, col;
    double real, imag;
} spgemm_entry;

typedef struct {
    spgemm_entry* slots;
    size_t capacity, used;
    matx_int64_t *start, *perm;
} spgemm_work;

static void spgemm_free(spgemm_work* w)
{
    free(w->slots);
    free(w->start);
    free(w->perm);
}

/* Reverse scatter preserves input order and reuses the counts as row offsets. */
static matx_status_t spgemm_index(spgemm_work* w, matx_int64_t rows,
                                  matx_int64_t nnz, const matx_int64_t* indices)
{
    if ((uint64_t)rows >= SIZE_MAX / sizeof(*w->start)
        || (uint64_t)nnz > SIZE_MAX / sizeof(*w->perm))
        return MATX_ERR_OUT_OF_MEMORY;
    w->start = calloc((size_t)rows + 1, sizeof(*w->start));
    w->perm = malloc((size_t)nnz * sizeof(*w->perm));
    if (!w->start || !w->perm)
        return MATX_ERR_OUT_OF_MEMORY;
    for (matx_int64_t p = 0; p < nnz; ++p) {
        if (indices[p] < 0 || indices[p] >= rows)
            return MATX_ERR_INVALID_ARG;
        ++w->start[indices[p]];
    }
    for (matx_int64_t r = 1; r <= rows; ++r)
        w->start[r] += w->start[r - 1];
    for (matx_int64_t p = nnz; p-- > 0;)
        w->perm[--w->start[indices[p]]] = p;
    return MATX_OK;
}

static spgemm_entry* spgemm_find(spgemm_entry* slots, size_t cap,
                                 matx_int64_t row, matx_int64_t col)
{
    size_t i = (row * 2654435761ULL + (uint64_t)col) & (cap - 1);
    while (slots[i].row != -1 && (slots[i].row != row || slots[i].col != col))
        i = (i + 1) & (cap - 1);
    return &slots[i];
}

/* Fill-in can exceed both input sizes. Keep at least 25% of slots empty. */
static spgemm_entry* spgemm_insert(spgemm_work* w, matx_int64_t row, matx_int64_t col)
{
    spgemm_entry* e = NULL;
    if (w->capacity) {
        e = spgemm_find(w->slots, w->capacity, row, col);
        if (e->row != -1)
            return e;
    }
    if (w->used >= w->capacity - w->capacity / 4) {
        if (w->capacity > SIZE_MAX / sizeof(*e) / 2)
            return NULL;
        size_t cap = w->capacity ? w->capacity * 2 : 64;
        spgemm_entry* slots = malloc(cap * sizeof(*slots));
        if (!slots)
            return NULL;
        for (size_t i = 0; i < cap; ++i)
            slots[i].row = -1;
        for (size_t i = 0; i < w->capacity; ++i) {
            const spgemm_entry* old = &w->slots[i];
            if (old->row != -1)
                *spgemm_find(slots, cap, old->row, old->col) = *old;
        }
        free(w->slots);
        w->slots = slots;
        w->capacity = cap;
        e = spgemm_find(slots, cap, row, col);
    }
    ++w->used;
    *e = (spgemm_entry){row, col, 0.0, 0.0};
    return e;
}

static matx_status_t ref_spgemm_d_i8(matx_double alpha,
                                      matx_coo_d_i8_t A,
                                      matx_coo_d_i8_t B,
                                      matx_coo_d_i8_t out)
{
    if (!A || !B || !out || A->ncols != B->nrows
        || out->nrows != A->nrows || out->ncols != B->ncols)
        return MATX_ERR_INVALID_ARG;
    if (!A->nnz || !B->nnz || alpha == 0.0) {
        out->nnz = 0;
        return MATX_OK;
    }

    spgemm_work w = {0};
    matx_status_t status = spgemm_index(&w, B->nrows, B->nnz, B->rows);
    if (status != MATX_OK)
        goto done;
    for (matx_int64_t a = 0; a < A->nnz; ++a) {
        matx_int64_t k = A->columns[a];
        if (k < 0 || k >= B->nrows) {
            status = MATX_ERR_INVALID_ARG;
            goto done;
        }
        double av = alpha * A->values[a];
        for (matx_int64_t p = w.start[k]; p < w.start[k + 1]; ++p) {
            matx_int64_t b = w.perm[p];
            spgemm_entry* e = spgemm_insert(&w, A->rows[a], B->columns[b]);
            if (!e) {
                status = MATX_ERR_OUT_OF_MEMORY;
                goto done;
            }
            e->real += av * B->values[b];
        }
    }

    /* Compact before checking capacity so cancellations do not consume space. */
    size_t count = 0;
    for (size_t i = 0; i < w.capacity; ++i) {
        spgemm_entry* e = &w.slots[i];
        if (e->row != -1 && (e->real != 0.0 || e->imag != 0.0))
            w.slots[count++] = *e;
    }
    if (count > (uint64_t)out->nnz) {
        status = MATX_ERR_INVALID_ARG;
        goto done;
    }
    for (size_t i = 0; i < count; ++i) {
        out->rows[i] = w.slots[i].row;
        out->columns[i] = w.slots[i].col;
        out->values[i] = w.slots[i].real;
    }
    out->nnz = (matx_int64_t)count;
done:
    spgemm_free(&w);
    return status;
}

static matx_status_t ref_spgemm_z_i8(matx_complex_d_t alpha,
                                      matx_coo_z_i8_t A,
                                      matx_coo_z_i8_t B,
                                      matx_coo_z_i8_t out)
{
    if (!A || !B || !out || A->ncols != B->nrows
        || out->nrows != A->nrows || out->ncols != B->ncols)
        return MATX_ERR_INVALID_ARG;
    if (!A->nnz || !B->nnz || (alpha.real == 0.0 && alpha.imag == 0.0)) {
        out->nnz = 0;
        return MATX_OK;
    }

    spgemm_work w = {0};
    matx_status_t status = spgemm_index(&w, B->nrows, B->nnz, B->rows);
    if (status != MATX_OK)
        goto done;
    for (matx_int64_t a = 0; a < A->nnz; ++a) {
        matx_int64_t k = A->columns[a];
        if (k < 0 || k >= B->nrows) {
            status = MATX_ERR_INVALID_ARG;
            goto done;
        }
        matx_complex_d_t av = A->values[a];
        double ar = alpha.real * av.real - alpha.imag * av.imag;
        double ai = alpha.real * av.imag + alpha.imag * av.real;
        for (matx_int64_t p = w.start[k]; p < w.start[k + 1]; ++p) {
            matx_int64_t b = w.perm[p];
            spgemm_entry* e = spgemm_insert(&w, A->rows[a], B->columns[b]);
            if (!e) {
                status = MATX_ERR_OUT_OF_MEMORY;
                goto done;
            }
            matx_complex_d_t bv = B->values[b];
            e->real += ar * bv.real - ai * bv.imag;
            e->imag += ar * bv.imag + ai * bv.real;
        }
    }

    /* Compact before checking capacity so cancellations do not consume space. */
    size_t count = 0;
    for (size_t i = 0; i < w.capacity; ++i) {
        spgemm_entry* e = &w.slots[i];
        if (e->row != -1 && (e->real != 0.0 || e->imag != 0.0))
            w.slots[count++] = *e;
    }
    if (count > (uint64_t)out->nnz) {
        status = MATX_ERR_INVALID_ARG;
        goto done;
    }
    for (size_t i = 0; i < count; ++i) {
        out->rows[i] = w.slots[i].row;
        out->columns[i] = w.slots[i].col;
        out->values[i].real = w.slots[i].real;
        out->values[i].imag = w.slots[i].imag;
    }
    out->nnz = (matx_int64_t)count;
done:
    spgemm_free(&w);
    return status;
}

#endif
