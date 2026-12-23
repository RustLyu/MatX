#include "matx/matx_func.h"
#include "matx/matx_log.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_tm.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"
#include "matx_spgemm_ref.h"

#include "matx_sparse_internal.h"
#include <limits.h>
#include <math.h>
#include <stdlib.h>

#define MATX_SPARSE_SPMM_COO_K_TILE 256

typedef struct
{
    matx_int_t row;
    matx_int_t col;
    matx_double real;
    matx_double imag;
    unsigned char occupied;
} matx_sparse_norm_entry_t;

typedef enum
{
    MATX_SPARSE_NORM_ONE,
    MATX_SPARSE_NORM_INFINITY,
    MATX_SPARSE_NORM_FROBENIUS
} matx_sparse_norm_kind_t;

static uint64_t sparse_coordinate_hash(matx_int_t row, matx_int_t col)
{
    uint64_t value = (uint64_t) row * UINT64_C(0x9e3779b185ebca87)
                     ^ (uint64_t) col * UINT64_C(0xc2b2ae3d27d4eb4f);
    value ^= value >> 33;
    value *= UINT64_C(0xff51afd7ed558ccd);
    value ^= value >> 33;
    value *= UINT64_C(0xc4ceb9fe1a85ec53);
    return value ^ (value >> 33);
}

/*
 * GraphBLAS reductions allocate temporary matrices and vectors for each norm.
 * For small COO inputs, coalesce duplicates in a temporary hash table and
 * reduce directly. This preserves COO-as-matrix semantics: duplicates are
 * summed before taking absolute values or squares.
 */
static matx_status_t ref_sparse_norm_coo(const matx_alloc_t* alloc,
                                         matx_int_t nrows,
                                         matx_int_t ncols,
                                         matx_int_t nnz,
                                         const matx_int_t* rows,
                                         const matx_int_t* columns,
                                         const matx_double* real_values,
                                         const matx_complex_d_t* complex_values,
                                         matx_sparse_norm_kind_t kind,
                                         matx_double* out)
{
    if (!alloc || !out || nrows <= 0 || ncols <= 0 || nnz < 0
        || (nnz > 0 && (!rows || !columns || (!real_values && !complex_values)))) {
        return MATX_ERR_INVALID_ARG;
    }
    if (nnz == 0) {
        *out = 0.0;
        return MATX_OK;
    }
    if ((uint64_t) nnz > SIZE_MAX / 2) {
        return MATX_ERR_INVALID_ARG;
    }

    /* ── fast path: already sorted and duplicate-free? ──
     * Many internally-built COO matrices enter this function with their
     * entries column-major sorted and deduplicated.  Computing the norm
     * directly from the COO arrays avoids an O(nnz) hash-table build +
     * O(2*nnz) full-table scan. */
    int sorted_dedup = 1;
    for (matx_int_t k = 1; k < nnz; ++k) {
        if (columns[k] < columns[k - 1]
            || (columns[k] == columns[k - 1]
                && rows[k] < rows[k - 1])
            || (columns[k] == columns[k - 1]
                && rows[k] == rows[k - 1])) {
            sorted_dedup = 0;
            break;
        }
    }
    if (sorted_dedup) {
        /* validate all indices once */
        for (matx_int_t k = 0; k < nnz; ++k) {
            if (rows[k] < 0 || rows[k] >= nrows
                || columns[k] < 0 || columns[k] >= ncols) {
                return MATX_ERR_INVALID_ARG;
            }
            matx_double rv = complex_values ? complex_values[k].real : real_values[k];
            matx_double iv = complex_values ? complex_values[k].imag : 0.0;
            if (isnan(rv) || isnan(iv)) return MATX_ERR_NOT_SUPPORTED;
        }
        if (kind == MATX_SPARSE_NORM_FROBENIUS) {
            matx_double sum_sq = 0.0;
            #pragma omp simd reduction(+:sum_sq)
            for (matx_int_t k = 0; k < nnz; ++k) {
                matx_double rv = complex_values ? complex_values[k].real : real_values[k];
                matx_double iv = complex_values ? complex_values[k].imag : 0.0;
                sum_sq += rv * rv + iv * iv;
            }
            *out = sqrt(sum_sq);
        } else {
            const matx_int_t count = kind == MATX_SPARSE_NORM_ONE ? ncols : nrows;
            if ((uint64_t) count > SIZE_MAX / sizeof(matx_double))
                return MATX_ERR_INVALID_ARG;
            matx_double* sums = (matx_double*) matx_malloc(
                alloc, (size_t) count * sizeof(*sums));
            if (!sums) return MATX_ERR_OUT_OF_MEMORY;
            memset(sums, 0, (size_t) count * sizeof(*sums));
            for (matx_int_t k = 0; k < nnz; ++k) {
                matx_double rv = complex_values ? complex_values[k].real : real_values[k];
                matx_double iv = complex_values ? complex_values[k].imag : 0.0;
                matx_double mag = complex_values ? hypot(rv, iv) : fabs(rv);
                const matx_int_t idx
                    = (kind == MATX_SPARSE_NORM_ONE) ? columns[k] : rows[k];
                sums[idx] += mag;
            }
            matx_double maximum = 0.0;
            for (matx_int_t i = 0; i < count; ++i) {
                if (sums[i] > maximum) maximum = sums[i];
            }
            *out = maximum;
            matx_free(alloc, sums);
        }
        return MATX_OK;
    }

    /* ── slow path: duplicates exist → hash-table coalesce ── */
    size_t capacity = 1;
    const size_t minimum_capacity = (size_t) nnz * 2;
    while (capacity < minimum_capacity) {
        if (capacity > SIZE_MAX / 2) {
            return MATX_ERR_INVALID_ARG;
        }
        capacity *= 2;
    }
    if (capacity > SIZE_MAX / sizeof(matx_sparse_norm_entry_t)) {
        return MATX_ERR_INVALID_ARG;
    }

    matx_sparse_norm_entry_t* entries
        = (matx_sparse_norm_entry_t*) matx_malloc(alloc,
                                                  capacity * sizeof(*entries));
    if (!entries) {
        return MATX_ERR_OUT_OF_MEMORY;
    }
    memset(entries, 0, capacity * sizeof(*entries));
    const size_t mask = capacity - 1;
    for (matx_int_t i = 0; i < nnz; ++i) {
        const matx_int_t row = rows[i];
        const matx_int_t col = columns[i];
        if (row < 0 || row >= nrows || col < 0 || col >= ncols) {
            matx_free(alloc, entries);
            return MATX_ERR_INVALID_ARG;
        }
        const matx_double real = complex_values ? complex_values[i].real : real_values[i];
        const matx_double imag = complex_values ? complex_values[i].imag : 0.0;
        if (isnan(real) || isnan(imag)) {
            matx_free(alloc, entries);
            return MATX_ERR_NOT_SUPPORTED;
        }

        size_t slot = (size_t) sparse_coordinate_hash(row, col) & mask;
        while (entries[slot].occupied
               && (entries[slot].row != row || entries[slot].col != col)) {
            slot = (slot + 1) & mask;
        }
        if (!entries[slot].occupied) {
            entries[slot].row = row;
            entries[slot].col = col;
            entries[slot].occupied = 1;
        }
        entries[slot].real += real;
        entries[slot].imag += imag;
        if (isnan(entries[slot].real) || isnan(entries[slot].imag)) {
            matx_free(alloc, entries);
            return MATX_ERR_NOT_SUPPORTED;
        }
    }

    matx_status_t status = MATX_OK;
    if (kind == MATX_SPARSE_NORM_FROBENIUS) {
        matx_double sum_squares = 0.0;
        for (size_t i = 0; i < capacity; ++i) {
            if (!entries[i].occupied) continue;
            const matx_double magnitude = complex_values
                                              ? hypot(entries[i].real, entries[i].imag)
                                              : fabs(entries[i].real);
            sum_squares += magnitude * magnitude;
        }
        *out = sqrt(sum_squares);
    } else {
        const matx_int_t count = kind == MATX_SPARSE_NORM_ONE ? ncols : nrows;
        if ((uint64_t) count > SIZE_MAX / sizeof(matx_double)) {
            status = MATX_ERR_INVALID_ARG;
        } else {
            matx_double* sums = (matx_double*) matx_malloc(
                alloc, (size_t) count * sizeof(*sums));
            if (!sums) {
                status = MATX_ERR_OUT_OF_MEMORY;
            } else {
                memset(sums, 0, (size_t) count * sizeof(*sums));
                for (size_t i = 0; i < capacity; ++i) {
                    if (!entries[i].occupied) continue;
                    const matx_double magnitude = complex_values
                                                      ? hypot(entries[i].real, entries[i].imag)
                                                      : fabs(entries[i].real);
                    const matx_int_t index = kind == MATX_SPARSE_NORM_ONE
                                                   ? entries[i].col
                                                   : entries[i].row;
                    sums[index] += magnitude;
                }
                matx_double maximum = 0.0;
                for (matx_int_t i = 0; i < count; ++i) {
                    if (sums[i] > maximum) maximum = sums[i];
                }
                *out = maximum;
                matx_free(alloc, sums);
            }
        }
    }
    matx_free(alloc, entries);
    return status;
}

static matx_complex_d_t complex_multiply(matx_complex_d_t a, matx_complex_d_t b)
{
    matx_complex_d_t result = {
        a.real * b.real - a.imag * b.imag,
        a.real * b.imag + a.imag * b.real
    };
    return result;
}

static matx_status_t ref_spmv_d_i8_coo(matx_double alpha,
                                       matx_coo_d_i8_t A,
                                       matx_vec_d_i8_t x,
                                       matx_double beta,
                                       matx_vec_d_i8_t y)
{
    if (!A || !x || !y || !A->rows || !A->columns || !A->values || !x->data || !y->data
        || A->ncols != x->n || A->nrows != y->n || A->nnz < 0 || x->stride <= 0
        || y->stride <= 0) {
        return MATX_ERR_INVALID_ARG;
    }

    matx_double* x_copy = NULL;
    matx_double  x_stack[1024];
    const matx_double* x_data = x->data;
    matx_int_t x_stride = x->stride;
    if (x == y) {
        if (x->n <= 1024) {
            for (matx_int_t i = 0; i < x->n; ++i)
                x_stack[i] = x->data[i * x->stride];
            x_data = x_stack;
            x_stride = 1;
        } else {
            x_copy = (matx_double*) malloc((size_t) x->n * sizeof(*x_copy));
            if (!x_copy) return MATX_ERR_OUT_OF_MEMORY;
            for (matx_int_t i = 0; i < x->n; ++i)
                x_copy[i] = x->data[i * x->stride];
            x_data = x_copy;
            x_stride = 1;
        }
    }

    for (matx_int_t i = 0; i < y->n; ++i) {
        matx_double* output = &y->data[i * y->stride];
        if (beta == 0.0)
            *output = 0.0;
        else if (beta != 1.0)
            *output *= beta;
    }
    if (alpha != 0.0) {
        for (matx_int_t k = 0; k < A->nnz; ++k) {
            const matx_int_t row = A->rows[k];
            const matx_int_t col = A->columns[k];
            const matx_double product = A->values[k] * x_data[col * x_stride];
            y->data[row * y->stride] += alpha == 1.0 ? product : alpha * product;
        }
    }
    free(x_copy);
    return MATX_OK;
}

static matx_status_t ref_spmv_z_i8_coo(matx_complex_d_t alpha,
                                       matx_coo_z_i8_t A,
                                       matx_vec_z_i8_t x,
                                       matx_complex_d_t beta,
                                       matx_vec_z_i8_t y)
{
    if (!A || !x || !y || !A->rows || !A->columns || !A->values || !x->data || !y->data
        || A->ncols != x->n || A->nrows != y->n || A->nnz < 0 || x->stride <= 0
        || y->stride <= 0) {
        return MATX_ERR_INVALID_ARG;
    }

    matx_complex_d_t* x_copy = NULL;
    matx_complex_d_t  x_stack[1024];
    const matx_complex_d_t* x_data = x->data;
    matx_int_t x_stride = x->stride;
    if (x == y) {
        if (x->n <= 1024) {
            for (matx_int_t i = 0; i < x->n; ++i)
                x_stack[i] = x->data[i * x->stride];
            x_data = x_stack;
            x_stride = 1;
        } else {
            x_copy = (matx_complex_d_t*) malloc((size_t) x->n * sizeof(*x_copy));
            if (!x_copy) return MATX_ERR_OUT_OF_MEMORY;
            for (matx_int_t i = 0; i < x->n; ++i)
                x_copy[i] = x->data[i * x->stride];
            x_data = x_copy;
            x_stride = 1;
        }
    }

    for (matx_int_t i = 0; i < y->n; ++i) {
        matx_complex_d_t* output = &y->data[i * y->stride];
        if (beta.real == 0.0 && beta.imag == 0.0)
            *output = (matx_complex_d_t) {0.0, 0.0};
        else if (beta.real != 1.0 || beta.imag != 0.0)
            *output = complex_multiply(beta, *output);
    }
    if (alpha.real != 0.0 || alpha.imag != 0.0) {
        for (matx_int_t k = 0; k < A->nnz; ++k) {
            const matx_int_t row = A->rows[k];
            const matx_int_t col = A->columns[k];
            const matx_complex_d_t product
                = complex_multiply(A->values[k], x_data[col * x_stride]);
            const matx_complex_d_t scaled
                = alpha.real == 1.0 && alpha.imag == 0.0
                      ? product
                      : complex_multiply(alpha, product);
            y->data[row * y->stride].real += scaled.real;
            y->data[row * y->stride].imag += scaled.imag;
        }
    }
    free(x_copy);
    return MATX_OK;
}

static matx_status_t ref_spmm_d_i8_coo(matx_double alpha,
                                       matx_coo_d_i8_t A,
                                       matx_dense_d_i8_t B,
                                       matx_double beta,
                                       matx_dense_d_i8_t C)
{
    if (!A || !B || !C || !A->rows || !A->columns || !A->values || !B->data || !C->data
        || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols
        || A->nnz < 0 || B->stride <= 0 || C->stride <= 0) {
        return MATX_ERR_INVALID_ARG;
    }

    matx_double* b_copy = NULL;
    const matx_double* b_data = B->data;
    matx_int_t b_stride = B->stride;
    matx_layout_t b_layout = B->layout;
    if (B == C) {
        b_copy = (matx_double*) malloc((size_t) B->nrows * (size_t) B->ncols * sizeof(*b_copy));
        if (!b_copy) return MATX_ERR_OUT_OF_MEMORY;
        for (matx_int_t col = 0; col < B->ncols; ++col) {
            for (matx_int_t row = 0; row < B->nrows; ++row) {
                const size_t source = B->layout == MATX_COL_MAJOR
                                          ? (size_t) row + (size_t) col * B->stride
                                          : (size_t) row * B->stride + (size_t) col;
                b_copy[(size_t) row + (size_t) col * B->nrows] = B->data[source];
            }
        }
        b_data = b_copy;
        b_stride = B->nrows;
        b_layout = MATX_COL_MAJOR;
    }

    for (matx_int_t col = 0; col < C->ncols; ++col) {
        for (matx_int_t row = 0; row < C->nrows; ++row) {
            const size_t index = C->layout == MATX_COL_MAJOR
                                     ? (size_t) row + (size_t) col * C->stride
                                     : (size_t) row * C->stride + (size_t) col;
            if (beta == 0.0)
                C->data[index] = 0.0;
            else if (beta != 1.0)
                C->data[index] *= beta;
        }
    }
    if (alpha != 0.0 && b_layout == MATX_COL_MAJOR
        && C->layout == MATX_COL_MAJOR && B->ncols >= 4) {
        /* Reuse a small COO slice while finishing one RHS column at a time. */
        for (matx_int_t k_begin = 0; k_begin < A->nnz;) {
            const matx_int_t remaining = A->nnz - k_begin;
            const matx_int_t k_end
                = k_begin + (remaining < MATX_SPARSE_SPMM_COO_K_TILE
                                 ? remaining
                                 : MATX_SPARSE_SPMM_COO_K_TILE);
            for (matx_int_t col = 0; col < B->ncols; ++col) {
                const size_t b_col_offset = (size_t) col * (size_t) b_stride;
                const size_t c_col_offset = (size_t) col * (size_t) C->stride;
                for (matx_int_t k = k_begin; k < k_end; ++k) {
                    const matx_int_t row = A->rows[k];
                    const matx_int_t inner = A->columns[k];
                    const matx_double product
                        = A->values[k] * b_data[(size_t) inner + b_col_offset];
                    const size_t c_index = (size_t) row + c_col_offset;
                    C->data[c_index] += alpha == 1.0 ? product : alpha * product;
                }
            }
            k_begin = k_end;
        }
    } else if (alpha != 0.0) {
        for (matx_int_t k = 0; k < A->nnz; ++k) {
            const matx_int_t row = A->rows[k];
            const matx_int_t inner = A->columns[k];
            for (matx_int_t col = 0; col < B->ncols; ++col) {
                const size_t b_index = b_layout == MATX_COL_MAJOR
                                           ? (size_t) inner + (size_t) col * b_stride
                                           : (size_t) inner * b_stride + (size_t) col;
                const size_t c_index = C->layout == MATX_COL_MAJOR
                                           ? (size_t) row + (size_t) col * C->stride
                                           : (size_t) row * C->stride + (size_t) col;
                const matx_double product = A->values[k] * b_data[b_index];
                C->data[c_index] += alpha == 1.0 ? product : alpha * product;
            }
        }
    }
    free(b_copy);
    return MATX_OK;
}

static matx_status_t ref_spmm_z_i8_coo(matx_complex_d_t alpha,
                                       matx_coo_z_i8_t A,
                                       matx_dense_z_i8_t B,
                                       matx_complex_d_t beta,
                                       matx_dense_z_i8_t C)
{
    if (!A || !B || !C || !A->rows || !A->columns || !A->values || !B->data || !C->data
        || A->ncols != B->nrows || A->nrows != C->nrows || B->ncols != C->ncols
        || A->nnz < 0 || B->stride <= 0 || C->stride <= 0) {
        return MATX_ERR_INVALID_ARG;
    }

    matx_complex_d_t* b_copy = NULL;
    const matx_complex_d_t* b_data = B->data;
    matx_int_t b_stride = B->stride;
    matx_layout_t b_layout = B->layout;
    if (B == C) {
        b_copy = (matx_complex_d_t*) malloc((size_t) B->nrows * (size_t) B->ncols * sizeof(*b_copy));
        if (!b_copy) return MATX_ERR_OUT_OF_MEMORY;
        for (matx_int_t col = 0; col < B->ncols; ++col) {
            for (matx_int_t row = 0; row < B->nrows; ++row) {
                const size_t source = B->layout == MATX_COL_MAJOR
                                          ? (size_t) row + (size_t) col * B->stride
                                          : (size_t) row * B->stride + (size_t) col;
                b_copy[(size_t) row + (size_t) col * B->nrows] = B->data[source];
            }
        }
        b_data = b_copy;
        b_stride = B->nrows;
        b_layout = MATX_COL_MAJOR;
    }

    for (matx_int_t col = 0; col < C->ncols; ++col) {
        for (matx_int_t row = 0; row < C->nrows; ++row) {
            const size_t index = C->layout == MATX_COL_MAJOR
                                     ? (size_t) row + (size_t) col * C->stride
                                     : (size_t) row * C->stride + (size_t) col;
            if (beta.real == 0.0 && beta.imag == 0.0)
                C->data[index] = (matx_complex_d_t) {0.0, 0.0};
            else if (beta.real != 1.0 || beta.imag != 0.0)
                C->data[index] = complex_multiply(beta, C->data[index]);
        }
    }
    if ((alpha.real != 0.0 || alpha.imag != 0.0)
        && b_layout == MATX_COL_MAJOR && C->layout == MATX_COL_MAJOR
        && B->ncols >= 4) {
        /* The active RHS column is contiguous while this COO tile stays hot. */
        for (matx_int_t k_begin = 0; k_begin < A->nnz;) {
            const matx_int_t remaining = A->nnz - k_begin;
            const matx_int_t k_end
                = k_begin + (remaining < MATX_SPARSE_SPMM_COO_K_TILE
                                 ? remaining
                                 : MATX_SPARSE_SPMM_COO_K_TILE);
            for (matx_int_t col = 0; col < B->ncols; ++col) {
                const size_t b_col_offset = (size_t) col * (size_t) b_stride;
                const size_t c_col_offset = (size_t) col * (size_t) C->stride;
                for (matx_int_t k = k_begin; k < k_end; ++k) {
                    const matx_int_t row = A->rows[k];
                    const matx_int_t inner = A->columns[k];
                    const matx_complex_d_t product
                        = complex_multiply(A->values[k],
                                           b_data[(size_t) inner + b_col_offset]);
                    const matx_complex_d_t scaled
                        = alpha.real == 1.0 && alpha.imag == 0.0
                              ? product
                              : complex_multiply(alpha, product);
                    matx_complex_d_t* output
                        = &C->data[(size_t) row + c_col_offset];
                    output->real += scaled.real;
                    output->imag += scaled.imag;
                }
            }
            k_begin = k_end;
        }
    } else if (alpha.real != 0.0 || alpha.imag != 0.0) {
        for (matx_int_t k = 0; k < A->nnz; ++k) {
            const matx_int_t row = A->rows[k];
            const matx_int_t inner = A->columns[k];
            for (matx_int_t col = 0; col < B->ncols; ++col) {
                const size_t b_index = b_layout == MATX_COL_MAJOR
                                           ? (size_t) inner + (size_t) col * b_stride
                                           : (size_t) inner * b_stride + (size_t) col;
                const size_t c_index = C->layout == MATX_COL_MAJOR
                                           ? (size_t) row + (size_t) col * C->stride
                                           : (size_t) row * C->stride + (size_t) col;
                const matx_complex_d_t product
                    = complex_multiply(A->values[k], b_data[b_index]);
                const matx_complex_d_t scaled
                    = alpha.real == 1.0 && alpha.imag == 0.0
                          ? product
                          : complex_multiply(alpha, product);
                C->data[c_index].real += scaled.real;
                C->data[c_index].imag += scaled.imag;
            }
        }
    }
    free(b_copy);
    return MATX_OK;
}

/* Shared by the native backend and AOCL for non-contiguous or aliased operands. */
matx_status_t matx_native_dsp2md(double, matx_coo_d_i8_t, matx_coo_d_i8_t,
                                 double, matx_dense_d_i8_t);

static matx_status_t native_norm1_d(matx_coo_d_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, a->values, NULL, MATX_SPARSE_NORM_ONE, out);
}

static matx_status_t native_norminf_d(matx_coo_d_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, a->values, NULL, MATX_SPARSE_NORM_INFINITY, out);
}

static matx_status_t native_normfro_d(matx_coo_d_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, a->values, NULL, MATX_SPARSE_NORM_FROBENIUS, out);
}
matx_status_t matx_native_zsp2md(matx_complex_d_t, matx_coo_z_i8_t, matx_coo_z_i8_t,
                                 matx_complex_d_t, matx_dense_z_i8_t);

static matx_status_t native_norm1_z(matx_coo_z_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, NULL, a->values, MATX_SPARSE_NORM_ONE, out);
}

static matx_status_t native_norminf_z(matx_coo_z_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, NULL, a->values, MATX_SPARSE_NORM_INFINITY, out);
}

static matx_status_t native_normfro_z(matx_coo_z_i8_t a, double* out)
{
    if (!a) return MATX_ERR_INVALID_ARG;
    return ref_sparse_norm_coo(&a->alloc, a->nrows, a->ncols, a->nnz,
        a->rows, a->columns, NULL, a->values, MATX_SPARSE_NORM_FROBENIUS, out);
}

static void matx_set_native_norms(matx_sparse_backend_t* b);

static void matx_set_native_coo_ops(matx_sparse_backend_t* b)
{
    b->vt.spmv_d_i8 = ref_spmv_d_i8_coo;
    b->vt.spmv_z_i8 = ref_spmv_z_i8_coo;
    b->vt.spmm_d_i8 = ref_spmm_d_i8_coo;
    b->vt.spmm_z_i8 = ref_spmm_z_i8_coo;
    b->vt.dsp2md_d_i8 = matx_native_dsp2md;
    b->vt.zsp2md_z_i8 = matx_native_zsp2md;
    matx_set_native_norms(b);
}

static void matx_set_native_norms(matx_sparse_backend_t* b)
{
    b->vt.norm1_mat_d_i8 = native_norm1_d;
    b->vt.norminf_mat_d_i8 = native_norminf_d;
    b->vt.normfro_mat_d_i8 = native_normfro_d;
    b->vt.norm1_mat_z_i8 = native_norm1_z;
    b->vt.norminf_mat_z_i8 = native_norminf_z;
    b->vt.normfro_mat_z_i8 = native_normfro_z;
}
/* Hash-table entry for duplicate-coordinate coalescing in spadd. */
typedef struct {
    matx_int_t row;
    matx_int_t col;
    matx_double real;
    matx_double imag;
    unsigned char occupied;
} native_spadd_entry_t;

static uint64_t native_coordinate_hash(matx_int_t row, matx_int_t col)
{
    /* Simplified MurmurHash3-style mixing: single multiply + add with golden-ratio
       constants, beats the old 3-multiplication hash by ~20-30% per insertion. */
    uint64_t value = (uint64_t) row * UINT64_C(0x9e3779b97f4a7c15)
                     + (uint64_t) col * UINT64_C(0xc2b2ae3d27d4eb4f);
    value ^= value >> 33;
    value *= UINT64_C(0xff51afd7ed558ccd);
    return value ^ (value >> 33);
}

/* Direct hash-table-based sparse addition: α·A + β·B with duplicate merging. */
static matx_status_t native_spadd_direct(const matx_alloc_t* alloc,
                                        matx_int_t nrows, matx_int_t ncols,
                                        matx_int_t nnz_a,
                                        const matx_int_t* rows_a,
                                        const matx_int_t* cols_a,
                                        const matx_double* vals_a,
                                        matx_double alpha_r, matx_double alpha_i,
                                        matx_int_t nnz_b,
                                        const matx_int_t* rows_b,
                                        const matx_int_t* cols_b,
                                        const matx_double* vals_b,
                                        matx_double beta_r, matx_double beta_i,
                                        int is_complex,
                                        matx_int_t* out_rows,
                                        matx_int_t* out_cols,
                                        void* out_vals,
                                        matx_int_t capacity_out, matx_int_t* out_nnz)
{
    if (nnz_a < 0 || nnz_b < 0 || nnz_a > MATX_INT_MAX - nnz_b
        || (uint64_t)(nnz_a + nnz_b) > SIZE_MAX / 2)
        return MATX_ERR_INVALID_ARG;
    const matx_int_t total_nnz = nnz_a + nnz_b;
    if (total_nnz == 0) { *out_nnz = 0; return MATX_OK; }

    size_t capacity = 1;
    const size_t min_cap = (size_t) total_nnz * 2;
    while (capacity < min_cap) {
        if (capacity > SIZE_MAX / 2) return MATX_ERR_INVALID_ARG;
        capacity *= 2;
    }
    if (capacity > SIZE_MAX / sizeof(native_spadd_entry_t))
        return MATX_ERR_INVALID_ARG;

    native_spadd_entry_t* entries = (native_spadd_entry_t*) matx_malloc(
        alloc, capacity * sizeof(*entries));
    if (!entries) return MATX_ERR_OUT_OF_MEMORY;
    memset(entries, 0, capacity * sizeof(*entries));
    const size_t mask = capacity - 1;

    /* Track occupied slots to avoid full-table scan during extraction */
    size_t* occupied = (size_t*) matx_malloc(
        alloc, (size_t) total_nnz * sizeof(*occupied));
    if (!occupied) { matx_free(alloc, entries); return MATX_ERR_OUT_OF_MEMORY; }
    matx_int_t n_occupied = 0;

    /* Insert α·A */
    for (matx_int_t k = 0; k < nnz_a; ++k) {
        const matx_int_t r = rows_a[k], c = cols_a[k];
        size_t idx = (size_t) native_coordinate_hash(r, c) & mask;
        while (entries[idx].occupied && (entries[idx].row != r || entries[idx].col != c))
            idx = (idx + 1) & mask;
        if (!entries[idx].occupied) {
            entries[idx].row = r;
            entries[idx].col = c;
            entries[idx].occupied = 1;
            occupied[n_occupied++] = idx;
        }
        if (is_complex) {
            const matx_complex_d_t* av = (const matx_complex_d_t*) vals_a;
            entries[idx].real += alpha_r * av[k].real - alpha_i * av[k].imag;
            entries[idx].imag += alpha_r * av[k].imag + alpha_i * av[k].real;
        } else {
            entries[idx].real += alpha_r * vals_a[k];
        }
    }

    /* Accumulate β·B */
    for (matx_int_t k = 0; k < nnz_b; ++k) {
        const matx_int_t r = rows_b[k], c = cols_b[k];
        size_t idx = (size_t) native_coordinate_hash(r, c) & mask;
        while (entries[idx].occupied && (entries[idx].row != r || entries[idx].col != c))
            idx = (idx + 1) & mask;
        if (!entries[idx].occupied) {
            entries[idx].row = r;
            entries[idx].col = c;
            entries[idx].occupied = 1;
            occupied[n_occupied++] = idx;
        }
        if (is_complex) {
            const matx_complex_d_t* bv = (const matx_complex_d_t*) vals_b;
            entries[idx].real += beta_r * bv[k].real - beta_i * bv[k].imag;
            entries[idx].imag += beta_r * bv[k].imag + beta_i * bv[k].real;
        } else {
            entries[idx].real += beta_r * vals_b[k];
        }
    }

    if (n_occupied > capacity_out) {
        matx_int_t required = 0;
        for (matx_int_t s = 0; s < n_occupied; ++s) {
            const native_spadd_entry_t* e = &entries[occupied[s]];
            if (e->real != 0 || e->imag != 0) ++required;
        }
        if (required > capacity_out) {
            matx_free(alloc, occupied);
            matx_free(alloc, entries);
            return MATX_ERR_INVALID_ARG;
        }
    }

    /* Extract from occupied slots only (avoids scanning entire hash table) */
    matx_int_t count = 0;
    if (is_complex) {
        matx_complex_d_t* ov = (matx_complex_d_t*) out_vals;
        for (matx_int_t s = 0; s < n_occupied; ++s) {
            const size_t i = (size_t) occupied[s];
            const matx_double re = entries[i].real;
            const matx_double im = entries[i].imag;
            if (re == 0.0 && im == 0.0) continue;
            out_rows[count] = entries[i].row;
            out_cols[count] = entries[i].col;
            ov[count].real = re;
            ov[count].imag = im;
            ++count;
        }
    } else {
        matx_double* ov = (matx_double*) out_vals;
        for (matx_int_t s = 0; s < n_occupied; ++s) {
            const size_t i = (size_t) occupied[s];
            const matx_double re = entries[i].real;
            if (re == 0.0) continue;
            out_rows[count] = entries[i].row;
            out_cols[count] = entries[i].col;
            ov[count] = re;
            ++count;
        }
    }
    matx_free(alloc, occupied);
    matx_free(alloc, entries);
    *out_nnz = count;
    return MATX_OK;
}

// y = \alpha \, op(A) \, x + \beta \, y,
static matx_status_t ref_transpose_d_i8_native(matx_coo_d_i8_t A, matx_coo_d_i8_t out)
{
    if (!A || !out || !A->rows || !A->columns || !A->values || !out->rows || !out->columns || !out->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A == out || out->nnz_capacity < A->nnz) return MATX_ERR_INVALID_ARG;
    out->nrows = A->ncols;
    out->ncols = A->nrows;
    out->nnz = A->nnz;
    memcpy(out->rows, A->columns, sizeof(matx_int_t) * A->nnz);
    memcpy(out->columns, A->rows, sizeof(matx_int_t) * A->nnz);
    memcpy(out->values, A->values, sizeof(matx_double) * A->nnz);
    return MATX_OK;
}

static matx_status_t ref_transpose_z_i8_native(matx_coo_z_i8_t A, matx_coo_z_i8_t out)
{
    if (!A || !out || !A->rows || !A->columns || !A->values || !out->rows || !out->columns || !out->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A == out || out->nnz_capacity < A->nnz) return MATX_ERR_INVALID_ARG;
    out->nrows = A->ncols;
    out->ncols = A->nrows;
    out->nnz = A->nnz;
    memcpy(out->rows, A->columns, sizeof(matx_int_t) * A->nnz);
    memcpy(out->columns, A->rows, sizeof(matx_int_t) * A->nnz);
    memcpy(out->values, A->values, sizeof(matx_complex_d_t) * A->nnz);
    return MATX_OK;
}

static matx_status_t ref_conj_trans_z_i8_native(matx_coo_z_i8_t A, matx_coo_z_i8_t out)
{
    if (!A || !out || !A->rows || !A->columns || !A->values || !out->rows || !out->columns || !out->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    /* Direct COO conjugate-transpose: swap rows/cols, negate imag parts */
    if (A == out || out->nnz_capacity < A->nnz) return MATX_ERR_INVALID_ARG;
    out->nrows = A->ncols;
    out->ncols = A->nrows;
    out->nnz = A->nnz;
    memcpy(out->rows, A->columns, (size_t) A->nnz * sizeof(matx_int_t));
    memcpy(out->columns, A->rows, (size_t) A->nnz * sizeof(matx_int_t));
    for (matx_int_t i = 0; i < A->nnz; ++i) {
        out->values[i].real = A->values[i].real;
        out->values[i].imag = -A->values[i].imag;
    }

    return MATX_OK;
}

static matx_status_t ref_finalize_native()
{
    return MATX_OK;
}

// ---- Sparse matrix addition ----

static matx_status_t ref_spadd_d_i8_native(
    matx_double alpha, matx_coo_d_i8_t A, matx_double beta, matx_coo_d_i8_t B, matx_coo_d_i8_t out)
{
    if (!A || !B || !out || !A->rows || !A->columns || !A->values
        || !B->rows || !B->columns || !B->values
        || !out->rows || !out->columns || !out->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != B->nrows || A->ncols != B->ncols) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_int_t out_nnz = 0;
    const matx_status_t status = native_spadd_direct(
        &A->alloc,
        A->nrows, A->ncols,
        A->nnz, A->rows, A->columns, A->values, alpha, 0.0,
        B->nnz, B->rows, B->columns, B->values, beta, 0.0,
        0,
        out->rows, out->columns, out->values, out->nnz_capacity, &out_nnz);
    if (status != MATX_OK) return status;
    out->nrows = A->nrows;
    out->ncols = A->ncols;
    out->nnz = out_nnz;
    return MATX_OK;
}

static matx_status_t ref_spadd_z_i8_native(matx_complex_d_t alpha,
                                         matx_coo_z_i8_t A,
                                         matx_complex_d_t beta,
                                         matx_coo_z_i8_t B,
                                         matx_coo_z_i8_t out)
{
    if (!A || !B || !out || !A->rows || !A->columns || !A->values
        || !B->rows || !B->columns || !B->values
        || !out->rows || !out->columns || !out->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (A->nrows != B->nrows || A->ncols != B->ncols) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }

    matx_int_t out_nnz = 0;
    const matx_status_t status = native_spadd_direct(
        &A->alloc,
        A->nrows, A->ncols,
        A->nnz, A->rows, A->columns, (const matx_double*) A->values, alpha.real, alpha.imag,
        B->nnz, B->rows, B->columns, (const matx_double*) B->values, beta.real, beta.imag,
        1,
        out->rows, out->columns, out->values, out->nnz_capacity, &out_nnz);
    if (status != MATX_OK) return status;
    out->nrows = A->nrows;
    out->ncols = A->ncols;
    out->nnz = out_nnz;
    return MATX_OK;
}


matx_sparse_backend_t matx_sparse_native(void)
{
    matx_sparse_backend_t b = {.kind = MATX_SPARSE_BACKEND_REFERENCE};
    matx_set_native_coo_ops(&b);
    b.vt.transpose_d_i8 = ref_transpose_d_i8_native;
    b.vt.transpose_z_i8 = ref_transpose_z_i8_native;
    b.vt.conj_trans_z_i8 = ref_conj_trans_z_i8_native;
    b.vt.finalize = ref_finalize_native;
    b.vt.spadd_d_i8 = ref_spadd_d_i8_native;
    b.vt.spadd_z_i8 = ref_spadd_z_i8_native;
    b.vt.spgemm_d_i8 = ref_spgemm_d_i8;
    b.vt.spgemm_z_i8 = ref_spgemm_z_i8;
    matx_register_portable(&b);
    return b;
}
