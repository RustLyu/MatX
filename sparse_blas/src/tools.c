#include "matx/matx_func.h"
#include "matx/matx_log.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"

#include <stdlib.h>
#include <string.h>

#if MATX_HAVE_GRAPHBLAS
#include <GraphBLAS.h>
#endif

#if MATX_HAVE_AOCL_SPARSE
#include <aoclsparse.h>
#endif

#if MATX_HAVE_GRAPHBLAS

void free_grb_matrix(void* impl)
{
    //GrB_Matrix_free(&impl);
    GrB_Matrix_free((GrB_Matrix*) &impl);
}

void free_grb_vector(void* impl)
{
    GrB_Vector_free((GrB_Vector*) &impl);
}

#endif /* MATX_HAVE_GRAPHBLAS */

void free_aocl_matrix(void* impl)
{
#if MATX_HAVE_AOCL_SPARSE
    aoclsparse_destroy((void*) &impl);
#endif
}

#if MATX_HAVE_GRAPHBLAS

size_t coo_2_grb_d_i8(matx_coo_d_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Matrix_free((GrB_Matrix*) &h->impl);
    // GraphBLAS imports GrB_Index arrays even in LP64 builds.
#if MATX_INTEGER_SIZE == 32
    if ((size_t)A->nnz > SIZE_MAX / (2 * sizeof(GrB_Index))) return (size_t)-1;
    GrB_Index* rows = matx_malloc(&A->alloc, 2 * (size_t)A->nnz * sizeof(*rows));
    if (!rows) return (size_t)-1;
    GrB_Index* cols = rows + A->nnz;
    for (matx_int_t i = 0; i < A->nnz; ++i) {
        rows[i] = A->rows[i];
        cols[i] = A->columns[i];
    }
#else
    const GrB_Index* rows = (const GrB_Index*)A->rows;
    const GrB_Index* cols = (const GrB_Index*)A->columns;
#endif
    GrB_Info info
        = GrB_Matrix_import_FP64((GrB_Matrix*) &h->impl,
                                 GrB_FP64,
                                 A->nrows,
                                 A->ncols,
                                 rows,
                                 cols,
                                 A->values,
                                 A->nnz,
                                 A->nnz,
                                 A->nnz,
                                 GrB_COO_FORMAT);
#if MATX_INTEGER_SIZE == 32
    matx_free(&A->alloc, rows);
#endif
    if (info != GrB_SUCCESS) {
        MATX_ERROR("coo to grb error:%d", info);
        return -1;
    }

    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

size_t create_empty_grb_d_i8(matx_coo_d_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Matrix_free((GrB_Matrix*) &h->impl);
    GrB_Info info = GrB_Matrix_new((GrB_Matrix*) &h->impl,
                                   GrB_FP64,
                                   A->nrows,
                                   A->ncols);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("create f grb handle error:%d", info);
        return -1;
    }
    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

size_t create_empty_grb_z_i8(matx_coo_z_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Matrix_free((GrB_Matrix*) &h->impl);
    GrB_Info info = GrB_Matrix_new((GrB_Matrix*) &h->impl,
                                   GxB_FC64,
                                   A->nrows,
                                   A->ncols);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("create c grb handle error:%d", info);
        return -1;
    }
    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

#endif /* MATX_HAVE_GRAPHBLAS */

typedef struct
{
    matx_int_t nrows;
    matx_int_t ncols;
    matx_int_t nnz;

    matx_int_t* row_ptr; // size nrows+1
    matx_int_t* col_ind; // size nnz
    void*         val;     // size nnz * elem_size
    size_t        elem_size;
} csr_matrix;

static inline void swap_int(matx_int_t* a, matx_int_t* b)
{
    matx_int_t t = *a;
    *a = *b;
    *b = t;
}

static inline void swap_val(unsigned char* val, matx_int_t i,
                            matx_int_t j, size_t elem_size)
{
    unsigned char tmp[32]; /* large enough for matx_complex_d_t */
    memcpy(tmp, val + (size_t)i * elem_size, elem_size);
    memcpy(val + (size_t)i * elem_size, val + (size_t)j * elem_size, elem_size);
    memcpy(val + (size_t)j * elem_size, tmp, elem_size);
}

static void insertion_sort(matx_int_t* col, unsigned char* val,
                           matx_int_t len, size_t elem_size)
{
    unsigned char tmp[32];
    for (matx_int_t i = 1; i < len; ++i) {
        matx_int_t c = col[i];
        memcpy(tmp, val + (size_t)i * elem_size, elem_size);
        matx_int_t j = i - 1;
        while (j >= 0 && col[j] > c) {
            col[j + 1] = col[j];
            memcpy(val + (size_t)(j + 1) * elem_size,
                   val + (size_t)j * elem_size, elem_size);
            j--;
        }
        col[j + 1] = c;
        memcpy(val + (size_t)(j + 1) * elem_size, tmp, elem_size);
    }
}

static void swap_csr_entry(matx_int_t* col, unsigned char* val,
                           matx_int_t left, matx_int_t right,
                           size_t elem_size)
{
    swap_int(&col[left], &col[right]);
    swap_val(val, left, right, elem_size);
}

static void sift_csr_entries_down(matx_int_t* col, unsigned char* val,
                                  matx_int_t root, matx_int_t end,
                                  size_t elem_size)
{
    for (;;) {
        if (end <= 0 || root > (end - 1) / 2) return;
        matx_int_t child = root * 2 + 1;
        if (child < end && col[child] < col[child + 1]) ++child;
        if (col[root] >= col[child]) return;
        swap_csr_entry(col, val, root, child, elem_size);
        root = child;
    }
}

static void heapsort_csr_entries(matx_int_t* col, unsigned char* val,
                                 matx_int_t len, size_t elem_size)
{
    for (matx_int_t start = len / 2; start > 0;) {
        --start;
        sift_csr_entries_down(col, val, start, len - 1, elem_size);
    }
    for (matx_int_t end = len - 1; end > 0; --end) {
        swap_csr_entry(col, val, 0, end, elem_size);
        sift_csr_entries_down(col, val, 0, end - 1, elem_size);
    }
}

static matx_int_t median_col(matx_int_t a, matx_int_t b, matx_int_t c)
{
    if (a < b) return (b < c) ? b : (a < c ? c : a);
    return (a < c) ? a : (b < c ? c : b);
}

static void introsort_csr_entries(matx_int_t* col, unsigned char* val,
                                  matx_int_t len, unsigned depth_limit,
                                  size_t elem_size)
{
    while (len > 32) {
        if (depth_limit == 0) {
            heapsort_csr_entries(col, val, len, elem_size);
            return;
        }
        --depth_limit;

        const matx_int_t pivot = median_col(col[0], col[len / 2], col[len - 1]);
        matx_int_t left = 0;
        matx_int_t right = len - 1;
        while (left <= right) {
            while (col[left] < pivot) ++left;
            while (col[right] > pivot) {
                if (right == 0) break;
                --right;
            }
            if (left <= right) {
                swap_csr_entry(col, val, left, right, elem_size);
                ++left;
                if (right == 0) {
                    right = -1;
                    break;
                }
                --right;
            }
        }

        const matx_int_t left_len = right + 1;
        const matx_int_t right_len = len - left;
        if (left_len < right_len) {
            if (left_len > 1)
                introsort_csr_entries(col, val, left_len, depth_limit, elem_size);
            col += left;
            val += (size_t)left * elem_size;
            len = right_len;
        } else {
            if (right_len > 1)
                introsort_csr_entries(col + left, val + (size_t)left * elem_size,
                                      right_len, depth_limit, elem_size);
            len = left_len;
        }
    }

    insertion_sort(col, val, len, elem_size);
}

static void sort_row(matx_int_t* col, unsigned char* val, matx_int_t len,
                     size_t elem_size)
{
    if (len <= 32)
        insertion_sort(col, val, len, elem_size);
    else {
        unsigned depth_limit = 0;
        for (matx_int_t size = len; size > 1; size >>= 1) {
            depth_limit += 2;
        }
        introsort_csr_entries(col, val, len, depth_limit, elem_size);
    }
}

static void free_csr_matrix(const matx_alloc_t* alloc, csr_matrix* csr)
{
    if (!csr) return;
    matx_free(alloc, csr->row_ptr);
    matx_free(alloc, csr->col_ind);
    matx_free(alloc, csr->val);
    memset(csr, 0, sizeof(*csr));
}

MATX_SPARSE_BLAS_API int coo_to_csr_optimized(const matx_alloc_t* alloc,
                         matx_int_t nrows,
                         matx_int_t ncols,
                         matx_int_t nnz,
                         const matx_int_t* coo_row,
                         const matx_int_t* coo_col,
                         const void* coo_val,
                         size_t elem_size,
                         csr_matrix* csr)
{
    if (!alloc || !alloc->malloc_fn || !alloc->free_fn || !csr
        || !coo_row || !coo_col || !coo_val || nrows <= 0 || ncols <= 0
        || nnz <= 0 || nrows == MATX_INT_MAX
        || (elem_size != sizeof(matx_double)
            && elem_size != sizeof(matx_complex_d_t))
        || (uint64_t) nrows + 1 > SIZE_MAX / sizeof(matx_int_t)
        || (uint64_t) nrows > SIZE_MAX / sizeof(matx_int_t)
        || (uint64_t) nnz > SIZE_MAX / sizeof(matx_int_t)
        || (uint64_t) nnz > SIZE_MAX / elem_size) {
        MATX_ERROR("invalid COO matrix or size overflow");
        return -1;
    }
    memset(csr, 0, sizeof(*csr));
    csr->nrows = nrows;
    csr->ncols = ncols;
    csr->elem_size = elem_size;

    csr->row_ptr = (matx_int_t*) matx_malloc(alloc,
                                    ((size_t) nrows + 1) * sizeof(matx_int_t));
    csr->col_ind = (matx_int_t*) matx_malloc(alloc,
                                    (size_t) nnz * sizeof(matx_int_t));
    csr->val = matx_malloc(alloc, (size_t) nnz * elem_size);

    if (!csr->row_ptr || !csr->col_ind || !csr->val) {
        free_csr_matrix(alloc, csr);
        MATX_ERROR("out of memory converting COO to CSR");
        return -1;
    }
    memset(csr->row_ptr, 0, ((size_t) nrows + 1) * sizeof(matx_int_t));
    for (matx_int_t i = 0; i < nnz; ++i) {
        const matx_int_t row = coo_row[i];
        if (row < 0 || row >= nrows || coo_col[i] < 0 || coo_col[i] >= ncols) {
            free_csr_matrix(alloc, csr);
            MATX_ERROR("COO index out of bounds at position %lld", (long long) i);
            return -1;
        }
        csr->row_ptr[row + 1]++;
    }

    for (matx_int_t i = 0; i < nrows; ++i) {
        csr->row_ptr[i + 1] += csr->row_ptr[i];
    }

    /* Check if COO is already row-sorted (and within-row column-sorted).
       Also detect duplicates so we can skip the per-row dedup entirely
       when the COO is both sorted and duplicate-free. */
    int is_sorted = 1;
    int has_dupes = 0;
    for (matx_int_t i = 1; i < nnz; ++i) {
        if (coo_row[i] < coo_row[i - 1]
            || (coo_row[i] == coo_row[i - 1] && coo_col[i] < coo_col[i - 1])) {
            is_sorted = 0;
            break;
        }
        if (coo_row[i] == coo_row[i - 1] && coo_col[i] == coo_col[i - 1])
            has_dupes = 1;
    }

    {
        const unsigned char* coo_v = (const unsigned char*) coo_val;
        unsigned char* csv = (unsigned char*) csr->val;
        for (matx_int_t i = 0; i < nnz; ++i) {
            const matx_int_t r = coo_row[i];
            const matx_int_t c = coo_col[i];
            if (c < 0 || c >= ncols) {
                free_csr_matrix(alloc, csr);
                MATX_ERROR("COO index out of bounds at position %lld", (long long) i);
                return -1;
            }
            const matx_int_t dst = csr->row_ptr[r]++;

            csr->col_ind[dst] = c;
            memcpy(csv + (size_t)dst * elem_size,
                   coo_v + (size_t)i * elem_size, elem_size);
        }
    }

    /* Restore row starts by shifting the advanced per-row cursors right. */
    for (matx_int_t row = nrows; row > 0; --row) {
        csr->row_ptr[row] = csr->row_ptr[row - 1];
    }
    csr->row_ptr[0] = 0;

    /* Per-row sort and dedup.
       Skip entirely when COO was already sorted and duplicate-free. */
    if (is_sorted && !has_dupes) {
        /* Data already correctly ordered — row_ptr was restored above. */
        csr->nnz = nnz;
    } else {
        matx_int_t new_nnz = 0;

        for (matx_int_t i = 0; i < nrows; ++i) {
            matx_int_t start = csr->row_ptr[i];
            matx_int_t end = csr->row_ptr[i + 1];
            matx_int_t len = end - start;

            if (len == 0) {
                csr->row_ptr[i] = new_nnz;
                continue;
            }

            matx_int_t* col_src = csr->col_ind + start;
            unsigned char* val_src = (unsigned char*)csr->val
                                     + (size_t)start * elem_size;
            matx_int_t* col_dst = csr->col_ind + new_nnz;
            unsigned char* val_dst = (unsigned char*)csr->val
                                     + (size_t)new_nnz * elem_size;

            if (!is_sorted) {
                sort_row(col_src, val_src, len, elem_size);
            }

            matx_int_t write = 0;
            for (matx_int_t j = 0; j < len; ++j) {
                if (j > 0 && col_src[j] == col_src[j - 1]) {
                    if (elem_size == sizeof(matx_double)) {
                        ((matx_double*)val_dst)[write - 1]
                            += ((matx_double*)val_src)[j];
                    } else {
                        matx_complex_d_t* cv_dst
                            = (matx_complex_d_t*) val_dst;
                        matx_complex_d_t* cv_src
                            = (matx_complex_d_t*) val_src;
                        cv_dst[write - 1].real += cv_src[j].real;
                        cv_dst[write - 1].imag += cv_src[j].imag;
                    }
                } else {
                    col_dst[write] = col_src[j];
                    memcpy(val_dst + (size_t)write * elem_size,
                           val_src + (size_t)j * elem_size, elem_size);
                    write++;
                }
            }

            csr->row_ptr[i] = new_nnz;
            new_nnz += write;
        }

        csr->row_ptr[nrows] = new_nnz;
        csr->nnz = new_nnz;
    }

    return 0;
}

size_t coo_2_aocl_d_i8(matx_coo_d_i8_t A)
{
#if MATX_HAVE_AOCL_SPARSE

    aoclsparse_matrix csr;
    csr_matrix csr_m;
    if (!A || !A->alloc.malloc_fn || !A->alloc.free_fn
        || !A->rows || !A->columns || !A->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return (size_t) -1;
    }

    matx_handle_t* handle = MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX);
    if (handle->valid && handle->custom_free_func) {
        handle->custom_free_func(handle->impl);
    }
    handle->impl = NULL;
    handle->valid = 0;
    handle->custom_free_func = NULL;
    matx_free(&A->alloc, A->aocl_csr_row_ptr);
    matx_free(&A->alloc, A->aocl_csr_col_ind);
    matx_free(&A->alloc, A->aocl_csr_values);
    A->aocl_csr_row_ptr = NULL;
    A->aocl_csr_col_ind = NULL;
    A->aocl_csr_values = NULL;

    matx_int_t ret = coo_to_csr_optimized(&A->alloc, A->nrows, A->ncols,
                                            A->nnz, A->rows, A->columns,
                                            A->values, sizeof(matx_double), &csr_m);
    if (ret != 0) {
        MATX_ERROR("coo 2 csr op. error");
        return -1;
    }
    aoclsparse_index_base base = aoclsparse_index_base_zero;
    aoclsparse_status st = aoclsparse_create_dcsr(&csr,
                                                  base,
                                                  csr_m.nrows,
                                                  csr_m.ncols,
                                                  csr_m.nnz,
                                                  csr_m.row_ptr,
                                                  csr_m.col_ind,
                                                  csr_m.val);
    if (st != aoclsparse_status_success) {
        free_csr_matrix(&A->alloc, &csr_m);
        MATX_ERROR("aocl create dcsr. error: %d", st);
        return -1;
    }

    st = aoclsparse_optimize(csr);

    if (st != aoclsparse_status_success) {
        aoclsparse_destroy(&csr);
        free_csr_matrix(&A->alloc, &csr_m);
        MATX_ERROR("aocl op mtx error: %d", st);
        return -1;
    }
    handle->impl = csr;
    handle->type = MATX_HANDLE_TYPE_AOCL_MATRIX;
    handle->valid = 1;
    handle->custom_free_func = &free_aocl_matrix;
    A->aocl_csr_row_ptr = csr_m.row_ptr;
    A->aocl_csr_col_ind = csr_m.col_ind;
    A->aocl_csr_values = csr_m.val;
#endif

    return 0;
}

size_t coo_2_aocl_z_i8(matx_coo_z_i8_t A)
{
#if MATX_HAVE_AOCL_SPARSE

    aoclsparse_matrix csr;
    csr_matrix csr_m;
    if (!A || !A->alloc.malloc_fn || !A->alloc.free_fn
        || !A->rows || !A->columns || !A->values) {
        MATX_ERROR("%s: invalid argument", __func__);
        return (size_t) -1;
    }

    matx_handle_t* handle = MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX);
    if (handle->valid && handle->custom_free_func) {
        handle->custom_free_func(handle->impl);
    }
    handle->impl = NULL;
    handle->valid = 0;
    handle->custom_free_func = NULL;
    matx_free(&A->alloc, A->aocl_csr_row_ptr);
    matx_free(&A->alloc, A->aocl_csr_col_ind);
    matx_free(&A->alloc, A->aocl_csr_values);
    A->aocl_csr_row_ptr = NULL;
    A->aocl_csr_col_ind = NULL;
    A->aocl_csr_values = NULL;

    matx_int_t ret = coo_to_csr_optimized(&A->alloc, A->nrows, A->ncols,
                                            A->nnz, A->rows, A->columns,
                                            A->values, sizeof(matx_complex_d_t),
                                            &csr_m);
    if (ret != 0) {
        MATX_ERROR("coo 2 csr op. error");
        return -1;
    }
    aoclsparse_index_base base = aoclsparse_index_base_zero;
    aoclsparse_status st = aoclsparse_create_zcsr(&csr,
                                                  base,
                                                  csr_m.nrows,
                                                  csr_m.ncols,
                                                  csr_m.nnz,
                                                  csr_m.row_ptr,
                                                  csr_m.col_ind,
                                                  (aoclsparse_double_complex*)csr_m.val);
    if (st != aoclsparse_status_success) {
        free_csr_matrix(&A->alloc, &csr_m);
        MATX_ERROR("aocl create zcsr. error: %d", st);
        return -1;
    }

    st = aoclsparse_optimize(csr);

    if (st != aoclsparse_status_success) {
        aoclsparse_destroy(&csr);
        free_csr_matrix(&A->alloc, &csr_m);
        MATX_ERROR("aocl op mtx error: %d", st);
        return -1;
    }
    handle->impl = csr;
    handle->type = MATX_HANDLE_TYPE_AOCL_MATRIX;
    handle->valid = 1;
    handle->custom_free_func = &free_aocl_matrix;
    A->aocl_csr_row_ptr = csr_m.row_ptr;
    A->aocl_csr_col_ind = csr_m.col_ind;
    A->aocl_csr_values = csr_m.val;
#endif

    return 0;
}

size_t aocl_2_coo_z_i8(matx_coo_z_i8_t A)
{
#if MATX_HAVE_AOCL_SPARSE
    matx_handle_t* ha = MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX);
    aoclsparse_index_base base;
    aoclsparse_status st = aoclsparse_export_zcoo(ha->impl,
                                                  &base,
                                                  &A->nrows,
                                                  &A->ncols,
                                                  &A->nnz,
                                                  &A->rows,
                                                  &A->columns,
                                                  (aoclsparse_double_complex**) (&A->values));
    if (st != aoclsparse_status_success) {
        MATX_ERROR("aocl expoert zcoo error: %d", st);
        return (size_t) -1;
    }
    ha->type = MATX_HANDLE_TYPE_AOCL_MATRIX;
    ha->valid = 1;
    ha->custom_free_func = &free_aocl_matrix;
#endif
    return 0;
}

#if MATX_HAVE_GRAPHBLAS

size_t dense_2_grb_d_i8(matx_dense_d_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    const uint64_t values_size
        = (uint64_t) A->nrows * (uint64_t) A->ncols * sizeof(*A->data);
    GrB_Matrix_free((GrB_Matrix*) &h->impl);
    GrB_Info info
        = GxB_Matrix_import_FullC((GrB_Matrix*) &h->impl,
                                  GrB_FP64,
                                  A->nrows,
                                  A->ncols,
                                  (void*) &A->data,
                                  values_size,
                                  false,
                                  NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb import fullc, %d", info);
        return -1;
    }
    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = NULL;
    return 0;
}

size_t grb_2_dense_d_i8(matx_dense_d_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Type t;
    uint64_t values_size = 0;
    bool iso = false;
    GrB_Index rows = 0, cols = 0;
    GrB_Info info
        = GxB_Matrix_export_FullC((GrB_Matrix*) &h->impl,
                                  &t,
                                  &rows,
                                  &cols,
                                  (void*) &A->data,
                                  &values_size,
                                  &iso,
                                  NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb export fullc, %d", info);
        return -1;
    }
    const uint64_t expected_size
        = (uint64_t) A->nrows * (uint64_t) A->ncols * sizeof(*A->data);
    h->valid = 0;
    if (rows != (GrB_Index) A->nrows || cols != (GrB_Index) A->ncols || values_size != expected_size) {
        MATX_ERROR("grb export fullc returned an unexpected size");
        return -1;
    }
    h->custom_free_func = NULL;
    return 0;
}

size_t grb_2_coo_d_i8(matx_coo_d_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Index count = 0;
    if (GrB_Matrix_nvals(&count, h->impl) != GrB_SUCCESS ||
        count > (GrB_Index) A->nnz || count > MATX_INT_MAX ||
        count > SIZE_MAX / (2 * sizeof(GrB_Index))) return (size_t)-1;
    if (count) {
#if MATX_INTEGER_SIZE == 32
        GrB_Index* rows = matx_malloc(&A->alloc, 2 * (size_t)count * sizeof(*rows));
        if (!rows) return (size_t)-1;
        GrB_Index* cols = rows + count;
#else
        GrB_Index* rows = (GrB_Index*) A->rows;
        GrB_Index* cols = (GrB_Index*) A->columns;
#endif
        GrB_Info info = GrB_Matrix_extractTuples_FP64(rows, cols, A->values, &count, h->impl);
#if MATX_INTEGER_SIZE == 32
        if (info == GrB_SUCCESS) {
            // The GraphBLAS matrix was created with MatX's checked dimensions.
            for (GrB_Index i = 0; i < count; ++i) {
                A->rows[i] = (matx_int_t)rows[i];
                A->columns[i] = (matx_int_t)cols[i];
            }
        }
        matx_free(&A->alloc, rows);
#endif
        if (info != GrB_SUCCESS) return (size_t)-1;
    }
    A->nnz = (matx_int_t)count;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

size_t vec_2_grb_d_i8(matx_vec_d_i8_t v)
{
    matx_handle_t* hv = MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR);
    const uint64_t values_size = (uint64_t) v->n * sizeof(*v->data);
    GrB_Info info
        = GxB_Vector_import_Full((GrB_Vector*) &hv->impl,
                                 GrB_FP64,
                                 v->n,
                                 (void*) &v->data,
                                 values_size,
                                 false,
                                 NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb vector import error: %d", info);
        return -1;
    }
    hv->type = MATX_HANDLE_TYPE_GRB_VECTOR;
    hv->valid = 1;
    hv->custom_free_func = NULL;
    return 0;
}

size_t grb_2_vec_d_i8(matx_vec_d_i8_t v)
{
    matx_handle_t* hv = MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR);
    GrB_Type t = GrB_FP64;
    uint64_t vector_size = 0;
    uint64_t values_size = 0;
    bool iso = false;
    GrB_Info info
        = GxB_Vector_export_Full((GrB_Vector*) &hv->impl,
                                 &t,
                                 &vector_size,
                                 (void*) &v->data,
                                 &values_size,
                                 &iso,
                                 NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb vector export error: %d", info);
        return -1;
    }
    if (vector_size != (uint64_t) v->n || values_size != vector_size * sizeof(*v->data)) {
        hv->valid = 0;
        MATX_ERROR("grb vector export returned an unexpected size");
        return -1;
    }
    hv->valid = 0;
    hv->custom_free_func = NULL;
    return 0;
}

size_t coo_2_grb_z_i8(matx_coo_z_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    // GraphBLAS imports GrB_Index arrays even in LP64 builds.
#if MATX_INTEGER_SIZE == 32
    if ((size_t)A->nnz > SIZE_MAX / (2 * sizeof(GrB_Index))) return (size_t)-1;
    GrB_Index* rows = matx_malloc(&A->alloc, 2 * (size_t)A->nnz * sizeof(*rows));
    if (!rows) return (size_t)-1;
    GrB_Index* cols = rows + A->nnz;
    for (matx_int_t i = 0; i < A->nnz; ++i) {
        rows[i] = A->rows[i];
        cols[i] = A->columns[i];
    }
#else
    const GrB_Index* rows = (const GrB_Index*)A->rows;
    const GrB_Index* cols = (const GrB_Index*)A->columns;
#endif
    GrB_Info info
        = GxB_Matrix_import_FC64((GrB_Matrix*) &h->impl,
                                 GxB_FC64,
                                 A->nrows,
                                 A->ncols,
                                 rows,
                                 cols,
                                 (void*) A->values,
                                 A->nnz,
                                 A->nnz,
                                 A->nnz,
                                 GrB_COO_FORMAT);
#if MATX_INTEGER_SIZE == 32
    matx_free(&A->alloc, rows);
#endif
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb mtx import error: %d", info);
        return -1;
    }
    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

size_t dense_2_grb_z_i8(matx_dense_z_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    const uint64_t values_size
        = (uint64_t) A->nrows * (uint64_t) A->ncols * sizeof(*A->data);
    GrB_Info info
        = GxB_Matrix_import_FullC((GrB_Matrix*) &h->impl,
                                  GxB_FC64,
                                  A->nrows,
                                  A->ncols,
                                  (void*) &A->data,
                                  values_size,
                                  false,
                                  NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb dense mtx import error: %d", info);
        return -1;
    }
    h->type = MATX_HANDLE_TYPE_GRB_MATRIX;
    h->valid = 1;
    h->custom_free_func = NULL;
    return 0;
}

size_t grb_2_dense_z_i8(matx_dense_z_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Type t;
    uint64_t values_size = 0;
    bool iso = false;
    GrB_Index rows = 0, cols = 0;
    GrB_Info info
        = GxB_Matrix_export_FullC((GrB_Matrix*) &h->impl,
                                  &t,
                                  &rows,
                                  &cols,
                                  (void*) &A->data,
                                  &values_size,
                                  &iso,
                                  NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb dense mtx export error: %d", info);
        return -1;
    }
    const uint64_t expected_size
        = (uint64_t) A->nrows * (uint64_t) A->ncols * sizeof(*A->data);
    h->valid = 0;
    if (rows != (GrB_Index) A->nrows || cols != (GrB_Index) A->ncols || values_size != expected_size) {
        MATX_ERROR("grb dense export returned an unexpected size");
        return -1;
    }
    h->custom_free_func = NULL;
    return 0;
}

size_t grb_2_coo_z_i8(matx_coo_z_i8_t A)
{
    matx_handle_t* h = MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX);
    GrB_Index count = 0;
    if (GrB_Matrix_nvals(&count, h->impl) != GrB_SUCCESS ||
        count > (GrB_Index) A->nnz || count > MATX_INT_MAX ||
        count > SIZE_MAX / (2 * sizeof(GrB_Index))) return (size_t)-1;
    if (count) {
#if MATX_INTEGER_SIZE == 32
        GrB_Index* rows = matx_malloc(&A->alloc, 2 * (size_t)count * sizeof(*rows));
        if (!rows) return (size_t)-1;
        GrB_Index* cols = rows + count;
#else
        GrB_Index* rows = (GrB_Index*) A->rows;
        GrB_Index* cols = (GrB_Index*) A->columns;
#endif
        GrB_Info info = GxB_Matrix_extractTuples_FC64(rows, cols, (GxB_FC64_t*)A->values, &count, h->impl);
#if MATX_INTEGER_SIZE == 32
        if (info == GrB_SUCCESS) {
            // The GraphBLAS matrix was created with MatX's checked dimensions.
            for (GrB_Index i = 0; i < count; ++i) {
                A->rows[i] = (matx_int_t)rows[i];
                A->columns[i] = (matx_int_t)cols[i];
            }
        }
        matx_free(&A->alloc, rows);
#endif
        if (info != GrB_SUCCESS) return (size_t)-1;
    }
    A->nnz = (matx_int_t)count;
    h->custom_free_func = &free_grb_matrix;
    return 0;
}

size_t vec_2_grb_z_i8(matx_vec_z_i8_t v)
{
    matx_handle_t* hv = MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR);
    const uint64_t values_size = (uint64_t) v->n * sizeof(*v->data);
    if (hv->impl != NULL) {
        GrB_Vector_free((GrB_Vector*) &hv->impl);
    }
    GrB_Info info
        = GxB_Vector_import_Full((GrB_Vector*) &hv->impl,
                                 GxB_FC64,
                                 v->n,
                                 (void*) &v->data,
                                 values_size,
                                 false,
                                 NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("vec 2 grb mtx export error: %d", info);
        return -1;
    }
    hv->type = MATX_HANDLE_TYPE_GRB_VECTOR;
    hv->valid = 1;
    hv->custom_free_func = NULL;
    return 0;
}

size_t grb_2_vec_z_i8(matx_vec_z_i8_t v)
{
    matx_handle_t* hv = MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR);
    GrB_Type t = GxB_FC64;
    uint64_t vector_size = 0;
    uint64_t values_size = 0;
    bool iso = false;
    GrB_Info info
        = GxB_Vector_export_Full((GrB_Vector*) &hv->impl,
                                 &t,
                                 &vector_size,
                                 (void*) &v->data,
                                 &values_size,
                                 &iso,
                                 NULL);
    if (info != GrB_SUCCESS) {
        MATX_ERROR("grb 2 vec export error: %d", info);
        return -1;
    }
    if (vector_size != (uint64_t) v->n || values_size != vector_size * sizeof(*v->data)) {
        hv->valid = 0;
        MATX_ERROR("grb vector export returned an unexpected size");
        return -1;
    }
    hv->valid = 0;
    hv->custom_free_func = NULL;
    return 0;
}

#endif /* MATX_HAVE_GRAPHBLAS */

// ---- COO extraction helpers ----

matx_status_t matx_coo_get_row_d_i8(matx_coo_d_i8_t A, matx_int_t row_idx, matx_vec_d_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || out->n != A->ncols || out->stride <= 0
        || row_idx < 0 || row_idx >= A->nrows) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    for (matx_int_t j = 0; j < A->ncols; ++j)
        out->data[j * out->stride] = 0.0;
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        if (A->rows[k] == row_idx)
            out->data[A->columns[k] * out->stride] += A->values[k];
    }
    return MATX_OK;
}

matx_status_t matx_coo_get_row_z_i8(matx_coo_z_i8_t A, matx_int_t row_idx, matx_vec_z_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || out->n != A->ncols || out->stride <= 0
        || row_idx < 0 || row_idx >= A->nrows) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    for (matx_int_t j = 0; j < A->ncols; ++j) {
        out->data[j * out->stride].real = 0.0;
        out->data[j * out->stride].imag = 0.0;
    }
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        if (A->rows[k] == row_idx)
        {
            out->data[A->columns[k] * out->stride].real += A->values[k].real;
            out->data[A->columns[k] * out->stride].imag += A->values[k].imag;
        }
    }
    return MATX_OK;
}

matx_status_t matx_coo_get_col_d_i8(matx_coo_d_i8_t A, matx_int_t col_idx, matx_vec_d_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || out->n != A->nrows || out->stride <= 0
        || col_idx < 0 || col_idx >= A->ncols) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    for (matx_int_t i = 0; i < A->nrows; ++i)
        out->data[i * out->stride] = 0.0;
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        if (A->columns[k] == col_idx)
            out->data[A->rows[k] * out->stride] += A->values[k];
    }
    return MATX_OK;
}

matx_status_t matx_coo_get_col_z_i8(matx_coo_z_i8_t A, matx_int_t col_idx, matx_vec_z_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || out->n != A->nrows || out->stride <= 0
        || col_idx < 0 || col_idx >= A->ncols) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    for (matx_int_t i = 0; i < A->nrows; ++i) {
        out->data[i * out->stride].real = 0.0;
        out->data[i * out->stride].imag = 0.0;
    }
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        if (A->columns[k] == col_idx)
        {
            out->data[A->rows[k] * out->stride].real += A->values[k].real;
            out->data[A->rows[k] * out->stride].imag += A->values[k].imag;
        }
    }
    return MATX_OK;
}

static void matx_zero_dense_logical(void* data,
                                    matx_int_t nrows,
                                    matx_int_t ncols,
                                    matx_int_t stride,
                                    matx_layout_t layout,
                                    size_t element_size)
{
    const matx_int_t minor = (layout == MATX_COL_MAJOR) ? nrows : ncols;
    const size_t elements = (size_t) nrows * (size_t) ncols;
    const size_t single_clear_limit = (size_t) 2 * 1024 * 1024;
    if (stride == minor && elements <= single_clear_limit / element_size) {
        memset(data, 0, elements * element_size);
    } else if (layout == MATX_COL_MAJOR) {
        for (matx_int_t c = 0; c < ncols; ++c) {
            memset((char*) data + (size_t) c * (size_t) stride * element_size,
                   0, (size_t) nrows * element_size);
        }
    } else {
        for (matx_int_t r = 0; r < nrows; ++r) {
            memset((char*) data + (size_t) r * (size_t) stride * element_size,
                   0, (size_t) ncols * element_size);
        }
    }
}

matx_status_t matx_coo_to_dense_d_i8(matx_coo_d_i8_t A, matx_dense_d_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || A->nrows <= 0 || A->ncols <= 0 || A->nnz <= 0
        || out->stride <= 0 || (out->layout != MATX_ROW_MAJOR
                                && out->layout != MATX_COL_MAJOR)) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (out->nrows != A->nrows || out->ncols != A->ncols) {
        MATX_ERROR("%s: dimension mismatch", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_zero_dense_logical(out->data, out->nrows, out->ncols, out->stride,
                            out->layout, sizeof(*out->data));
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        matx_int_t r = A->rows[k];
        matx_int_t c = A->columns[k];
        if (r < 0 || r >= A->nrows || c < 0 || c >= A->ncols)
            return MATX_ERR_INVALID_ARG;
        const matx_int_t idx = (out->layout == MATX_COL_MAJOR)
            ? r + c * out->stride : r * out->stride + c;
        out->data[idx] += A->values[k];
    }
    return MATX_OK;
}

matx_status_t matx_coo_to_dense_z_i8(matx_coo_z_i8_t A, matx_dense_z_i8_t out)
{
    if (!A || !A->rows || !A->columns || !A->values || !out || !out->data
        || A->nrows <= 0 || A->ncols <= 0 || A->nnz <= 0
        || out->stride <= 0 || (out->layout != MATX_ROW_MAJOR
                                && out->layout != MATX_COL_MAJOR)) {
        MATX_ERROR("%s: invalid argument", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    if (out->nrows != A->nrows || out->ncols != A->ncols) {
        MATX_ERROR("%s: dimension mismatch", __func__);
        return MATX_ERR_INVALID_ARG;
    }
    matx_zero_dense_logical(out->data, out->nrows, out->ncols, out->stride,
                            out->layout, sizeof(*out->data));
    for (matx_int_t k = 0; k < A->nnz; ++k) {
        matx_int_t r = A->rows[k];
        matx_int_t c = A->columns[k];
        if (r < 0 || r >= A->nrows || c < 0 || c >= A->ncols)
            return MATX_ERR_INVALID_ARG;
        const matx_int_t idx = (out->layout == MATX_COL_MAJOR)
            ? r + c * out->stride : r * out->stride + c;
        out->data[idx].real += A->values[k].real;
        out->data[idx].imag += A->values[k].imag;
    }
    return MATX_OK;
}
