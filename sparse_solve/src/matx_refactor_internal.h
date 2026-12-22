#ifndef MATX_REFACTOR_INTERNAL_H
#define MATX_REFACTOR_INTERNAL_H

#include "matx/matx_sparse_solve.h"
#include "matx/matx_types_internal.h"
#include <string.h>

/* The factor must outlive its input. Keep an exact copy of the pattern and
 * the original COO scatter map, independent of the matrix's mutable cache. */
typedef struct {
    matx_int64_t n, nnz, entries;
    matx_int64_t *columns, *rows, *map;
    double* work;
    matx_complex_d_t* zwork;
} matx_refactor_pattern;

static inline void matx_pattern_free(const matx_alloc_t* alloc, matx_refactor_pattern* p)
{
    matx_free(alloc, p->columns);
    matx_free(alloc, p->rows);
    matx_free(alloc, p->map);
    matx_free(alloc, p->work);
    matx_free(alloc, p->zwork);
}

static inline matx_status_t matx_pattern_copy(const matx_alloc_t* alloc, matx_refactor_pattern* p,
    matx_int64_t n, matx_int64_t nnz, matx_int64_t entries,
    const matx_int64_t* columns, const matx_int64_t* rows, const matx_int64_t* map)
{
    p->n = n;
    p->nnz = nnz;
    p->entries = entries;
    const size_t cb = ((size_t)p->n + 1) * sizeof(*p->columns);
    const size_t rb = (size_t)p->nnz * sizeof(*p->rows);
    const size_t mb = (size_t)p->entries * sizeof(*p->map);
    p->columns = matx_malloc(alloc, cb);
    p->rows = matx_malloc(alloc, rb);
    p->map = matx_malloc(alloc, mb);
    p->work = NULL;
    if (!p->columns || !p->rows || !p->map)
        return MATX_ERR_OUT_OF_MEMORY;
    memcpy(p->columns, columns, cb);
    memcpy(p->rows, rows, rb);
    memcpy(p->map, map, mb);
    return MATX_OK;
}

static inline matx_status_t matx_pattern_init(const matx_alloc_t* alloc,
    matx_refactor_pattern* p, matx_coo_d_i8_t A)
{
    matx_csc_d_i8_t c = A->handle_csc;
    return matx_pattern_copy(alloc, p, A->ncols, c->nnz, A->nnz, c->col_ptr,
                             c->row_ind, c->coo_csc_index_map);
}

static inline matx_status_t matx_pattern_values(const matx_alloc_t* alloc,
                                                matx_refactor_pattern* p, matx_coo_d_i8_t A)
{
    if (A->nrows != p->n || A->ncols != p->n || !A->values || !A->rows || !A->columns)
        return MATX_ERR_INVALID_ARG;
    /* A one-shot solve does not need a second numeric buffer. */
    if (!p->work) {
        p->work = matx_malloc(alloc, (size_t)p->nnz * sizeof(*p->work));
        if (!p->work)
            return MATX_ERR_OUT_OF_MEMORY;
    }
    if (A->nnz == p->entries) {
        memset(p->work, 0, (size_t)p->nnz * sizeof(*p->work));
        matx_int64_t k = 0;
        for (; k < p->entries; ++k) {
            const matx_int64_t col = A->columns[k], slot = p->map[k];
            if (col < 0 || col >= p->n || slot < p->columns[col]
                || slot >= p->columns[col + 1] || A->rows[k] != p->rows[slot])
                break;
            p->work[slot] += A->values[k];
        }
        if (k == p->entries)
            return MATX_OK;
    }

    /* Reordered COO entries or a different number of duplicates can still
     * describe the same symbolic pattern. Compare canonical CSC indices. */
    matx_status_t st = coo_to_csc_d_i8(A);
    if (st != MATX_OK)
        return st;
    matx_csc_d_i8_t c = A->handle_csc;
    if (c->nnz != p->nnz ||
        memcmp(c->col_ptr, p->columns, ((size_t)p->n + 1) * sizeof(*p->columns)) ||
        memcmp(c->row_ind, p->rows, (size_t)p->nnz * sizeof(*p->rows)))
        return MATX_ERR_INVALID_ARG;
    st = coo_to_csc_d_i8_value_remap(A);
    if (st == MATX_OK) {
        memcpy(p->work, c->values, (size_t)p->nnz * sizeof(*p->work));
        if (A->nnz == p->entries)
            memcpy(p->map, c->coo_csc_index_map, (size_t)p->entries * sizeof(*p->map));
    }
    return st;
}
static inline matx_status_t matx_pattern_init_z(const matx_alloc_t* alloc,
    matx_refactor_pattern* p, matx_coo_z_i8_t A)
{
    matx_csc_z_i8_t c = A->handle_csc;
    return matx_pattern_copy(alloc, p, A->ncols, c->nnz, A->nnz, c->col_ptr,
                             c->row_ind, c->coo_csc_index_map);
}

static inline matx_status_t matx_pattern_values_z(const matx_alloc_t* alloc,
                                                matx_refactor_pattern* p, matx_coo_z_i8_t A)
{
    if (A->nrows != p->n || A->ncols != p->n || !A->values || !A->rows || !A->columns)
        return MATX_ERR_INVALID_ARG;
    /* A one-shot solve does not need a second numeric buffer. */
    if (!p->zwork) {
        p->zwork = matx_malloc(alloc, (size_t)p->nnz * sizeof(*p->zwork));
        if (!p->zwork)
            return MATX_ERR_OUT_OF_MEMORY;
    }
    if (A->nnz == p->entries) {
        memset(p->zwork, 0, (size_t)p->nnz * sizeof(*p->zwork));
        matx_int64_t k = 0;
        for (; k < p->entries; ++k) {
            const matx_int64_t col = A->columns[k], slot = p->map[k];
            if (col < 0 || col >= p->n || slot < p->columns[col]
                || slot >= p->columns[col + 1] || A->rows[k] != p->rows[slot])
                break;
            p->zwork[slot].real += A->values[k].real;
            p->zwork[slot].imag += A->values[k].imag;
        }
        if (k == p->entries)
            return MATX_OK;
    }

    /* Reordered COO entries or a different number of duplicates can still
     * describe the same symbolic pattern. Compare canonical CSC indices. */
    matx_status_t st = coo_to_csc_z_i8(A);
    if (st != MATX_OK)
        return st;
    matx_csc_z_i8_t c = A->handle_csc;
    if (c->nnz != p->nnz ||
        memcmp(c->col_ptr, p->columns, ((size_t)p->n + 1) * sizeof(*p->columns)) ||
        memcmp(c->row_ind, p->rows, (size_t)p->nnz * sizeof(*p->rows)))
        return MATX_ERR_INVALID_ARG;
    st = coo_to_csc_z_i8_value_remap(A);
    if (st == MATX_OK) {
        memcpy(p->zwork, c->values, (size_t)p->nnz * sizeof(*p->zwork));
        if (A->nnz == p->entries)
            memcpy(p->map, c->coo_csc_index_map, (size_t)p->entries * sizeof(*p->map));
    }
    return st;
}
#endif
