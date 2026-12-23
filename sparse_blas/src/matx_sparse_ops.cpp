#include "matx_sparse_internal.h"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <complex>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>
#if MATX_HAVE_AOCL_SPARSE
#include <aoclsparse.h>
#endif

namespace
{
using I = matx_int_t;
using Z = std::complex<double>;
double value(double x)
{
    return x;
}
Z value(matx_complex_d_t x)
{
    return {x.real, x.imag};
}
double pack(double x)
{
    return x;
}
matx_complex_d_t pack(Z x)
{
    return {x.real(), x.imag()};
}
double conjugate(double x)
{
    return x;
}
Z conjugate(Z x)
{
    return std::conj(x);
}

template <class F> matx_status_t checked(F fn) noexcept
{
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return MATX_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return MATX_ERR_INVALID_ARG;
    }
}

template <class A> bool valid(A a)
{
    if (!a || a->nrows <= 0 || a->ncols <= 0 || a->nnz < 0 ||
        (a->nnz && (!a->rows || !a->columns || !a->values)))
        return false;
    for (I p = 0; p < a->nnz; ++p)
        if (a->rows[p] < 0 || a->rows[p] >= a->nrows || a->columns[p] < 0 || a->columns[p] >= a->ncols)
            return false;
    return true;
}

template <class V> bool fits(V v, I n)
{
    return v && v->data && v->n >= n && v->stride > 0 && (n <= 1 || n - 1 <= MATX_INT_MAX / v->stride);
}

// Counts and absolute sums use stored entries. Diagonals use algebraic values.
template <bool Rows, bool Count, class A, class V> matx_status_t reduce(A a, V out)
{
    if (!a)
        return MATX_ERR_INVALID_ARG;
    I n = Rows ? a->nrows : a->ncols;
    if (!fits(out, n) || !valid(a))
        return MATX_ERR_INVALID_ARG;
    for (I j = 0; j < n; ++j)
        out->data[j * out->stride] = {};
    for (I p = 0; p < a->nnz; ++p) {
        auto& y = out->data[(Rows ? a->rows[p] : a->columns[p]) * out->stride];
        y = pack(value(y) + (Count ? 1.0 : std::abs(value(a->values[p]))));
    }
    return MATX_OK;
}

template <class A, class V> matx_status_t diagonal(A a, I offset, V out)
{
    if (!valid(a))
        return MATX_ERR_INVALID_ARG;
    if (offset >= a->ncols || offset <= -a->nrows)
        return fits(out, 0) ? MATX_OK : MATX_ERR_INVALID_ARG;
    I row = offset < 0 ? -offset : 0, col = offset > 0 ? offset : 0;
    I n = std::min(a->nrows - row, a->ncols - col);
    if (!fits(out, n))
        return MATX_ERR_INVALID_ARG;
    for (I j = 0; j < n; ++j)
        out->data[j * out->stride] = {};
    for (I p = 0; p < a->nnz; ++p) {
        if (a->columns[p] - a->rows[p] != offset)
            continue;
        auto& y = out->data[(a->rows[p] - row) * out->stride];
        y = pack(value(y) + value(a->values[p]));
    }
    return MATX_OK;
}

template <bool Rows, class A, class V> matx_status_t scale(A a, V s)
{
    if (!a || !fits(s, Rows ? a->nrows : a->ncols) || !valid(a))
        return MATX_ERR_INVALID_ARG;
    for (I p = 0; p < a->nnz; ++p) {
        I i = Rows ? a->rows[p] : a->columns[p];
        a->values[p] = pack(value(a->values[p]) * value(s->data[i * s->stride]));
    }
    return MATX_OK;
}

template <class A> matx_status_t optimize(const matx_sparse_backend_t* b, A a)
{
    if (!b || !b->vt.spmv_d_i8 || !a)
        return MATX_ERR_INVALID_ARG;
    if (!a->nnz || b->kind == MATX_SPARSE_BACKEND_REFERENCE)
        return valid(a) ? MATX_OK : MATX_ERR_INVALID_ARG;
    constexpr bool real = std::is_same_v<A, matx_coo_d_t>;
    size_t rc = 0;
#if MATX_HAVE_AOCL_SPARSE
    if (MATX_HANDLE(a, MATX_HANDLE_TYPE_AOCL_MATRIX)->valid)
        return MATX_OK;
    if constexpr (real)
        rc = coo_2_aocl_d_i8(a);
    else
        rc = coo_2_aocl_z_i8(a);
#elif MATX_HAVE_GRAPHBLAS
    if (MATX_HANDLE(a, MATX_HANDLE_TYPE_GRB_MATRIX)->valid)
        return MATX_OK;
    if constexpr (real)
        rc = coo_2_grb_d_i8(a);
    else
        rc = coo_2_grb_z_i8(a);
#else
    (void)real;
#endif
    return rc ? MATX_ERR_INTERNAL : MATX_OK;
}

template <class A, class S> matx_status_t update(A a, const S* data, I count)
{
    if (!a || !data || count != a->nnz || count < 0 || !a->values)
        return MATX_ERR_INVALID_ARG;
    std::memmove(a->values, data, sizeof(S) * size_t(count));
    matx_handles_destroy(a->backend_handles, &a->num_backend_handles);
    if (a->handle_csc)
        a->handle_csc->only_value_update = 1;
    return MATX_OK;
}

// Normalize the diagonal before writing any RHS. Repeated diagonal entries add.
template <bool Vendor, class A, class S>
matx_status_t triangular(matx_uplo_t u, matx_trans_t tr, matx_diag_t diag, A a, S* x, I nrhs, I rowstep,
                         I colstep)
{
    using T = decltype(value(S{}));
    if (!x || !valid(a) || a->nrows != a->ncols || a->nrows == MATX_INT_MAX || nrhs <= 0 || rowstep <= 0 ||
        colstep <= 0 || (u != MATX_LOWER && u != MATX_UPPER) ||
        (diag != MATX_UNIT_DIAG && diag != MATX_NON_UNIT_DIAG) ||
        (tr != MATX_NO_TRANS && tr != MATX_TRANS && tr != MATX_CONJ_TRANS))
        return MATX_ERR_INVALID_ARG;
    const I n = a->nrows;
    if ((n - 1) > MATX_INT_MAX / rowstep || (nrhs - 1) > (MATX_INT_MAX - (n - 1) * rowstep) / colstep)
        return MATX_ERR_INVALID_ARG;
    return checked([&]() -> matx_status_t {
        const bool unit = diag == MATX_UNIT_DIAG, transpose = tr != MATX_NO_TRANS;
        const bool lower = (u == MATX_LOWER) != transpose;
        std::vector<T> d(n, unit ? T(1) : T{});
        if (!unit) {
            for (I k = 0; k < a->nnz; ++k)
                if (a->rows[k] == a->columns[k])
                    d[a->rows[k]] += value(a->values[k]);
            for (auto& z : d) {
                if (z == T{})
                    return MATX_ERR_INVALID_ARG;
                if (tr == MATX_CONJ_TRANS)
                    z = conjugate(z);
            }
        }
#if MATX_HAVE_AOCL_SPARSE
        if (Vendor && a->nnz) {
            auto b = matx_sparse_default();
            auto rc = optimize(&b, a);
            if (rc != MATX_OK)
                return rc;
            auto m = static_cast<aoclsparse_matrix>(MATX_HANDLE(a, MATX_HANDLE_TYPE_AOCL_MATRIX)->impl);
            using U = std::conditional_t<std::is_same_v<T, double>, double, aoclsparse_double_complex>;
            if (n > MATX_INT_MAX / nrhs)
                return MATX_ERR_INVALID_ARG;
            std::vector<U> in(size_t(n) * nrhs), out(in.size());
            for (I j = 0; j < nrhs; ++j)
                for (I i = 0; i < n; ++i) {
                    S v = x[i * rowstep + j * colstep];
                    if constexpr (std::is_same_v<T, double>)
                        in[i + j * n] = v;
                    else
                        in[i + j * n] = {v.real, v.imag};
                }
            aoclsparse_mat_descr desc = nullptr;
            if (aoclsparse_create_mat_descr(&desc) != aoclsparse_status_success)
                return MATX_ERR_OUT_OF_MEMORY;
            aoclsparse_set_mat_type(desc, aoclsparse_matrix_type_triangular);
            aoclsparse_set_mat_fill_mode(desc, u == MATX_LOWER ? aoclsparse_fill_mode_lower
                                                               : aoclsparse_fill_mode_upper);
            aoclsparse_set_mat_diag_type(desc,
                                         unit ? aoclsparse_diag_type_unit : aoclsparse_diag_type_non_unit);
            auto op = !transpose ? aoclsparse_operation_none
                                 : (tr == MATX_CONJ_TRANS && !std::is_same_v<T, double>
                                        ? aoclsparse_operation_conjugate_transpose
                                        : aoclsparse_operation_transpose);
            aoclsparse_status st;
            if constexpr (std::is_same_v<T, double>) {
                st = nrhs == 1 ? aoclsparse_dtrsv(op, 1, m, desc, in.data(), out.data())
                               : aoclsparse_dtrsm(op, 1, m, desc, aoclsparse_order_column, in.data(), nrhs, n,
                                                  out.data(), n);
            } else {
                st = nrhs == 1 ? aoclsparse_ztrsv(op, {1, 0}, m, desc, in.data(), out.data())
                               : aoclsparse_ztrsm(op, {1, 0}, m, desc, aoclsparse_order_column, in.data(),
                                                  nrhs, n, out.data(), n);
            }
            aoclsparse_destroy_mat_descr(desc);
            if (st == aoclsparse_status_success) {
                for (I j = 0; j < nrhs; ++j)
                    for (I i = 0; i < n; ++i) {
                        auto v = out[i + j * n];
                        if constexpr (std::is_same_v<T, double>)
                            x[i * rowstep + j * colstep] = v;
                        else
                            x[i * rowstep + j * colstep] = {v.real, v.imag};
                    }
                return MATX_OK;
            }
            if (st != aoclsparse_status_not_implemented)
                return MATX_ERR_INTERNAL;
        }
#endif
        // Build the index once for all RHS, including transposed solves.
        auto rows = transpose ? a->columns : a->rows;
        auto cols = transpose ? a->rows : a->columns;
        std::vector<I> start(size_t(n) + 1), perm(a -> nnz);
        for (I k = 0; k < a->nnz; ++k)
            ++start[rows[k]];
        for (I i = 1; i < n; ++i)
            start[i] += start[i - 1];
        start[n] = a->nnz;
        for (I k = a->nnz; k-- > 0;)
            perm[--start[rows[k]]] = k;
        for (I step = 0; step < n; ++step) {
            I i = lower ? step : n - 1 - step;
            for (I rhs = 0; rhs < nrhs; ++rhs) {
                T v = value(x[i * rowstep + rhs * colstep]);
                for (I p = start[i]; p < start[i + 1]; ++p) {
                    I k = perm[p], j = cols[k];
                    if (lower ? j >= i : j <= i)
                        continue;
                    T z = value(a->values[k]);
                    v -= (tr == MATX_CONJ_TRANS ? conjugate(z) : z) * value(x[j * rowstep + rhs * colstep]);
                }
                x[i * rowstep + rhs * colstep] = pack(v / d[i]);
            }
        }
        return MATX_OK;
    });
}

template <bool Vendor, class A, class V>
matx_status_t trsv(matx_uplo_t u, matx_trans_t tr, matx_diag_t d, A a, V x)
{
    if (!a || !fits(x, a->nrows) || x->n != a->nrows)
        return MATX_ERR_INVALID_ARG;
    return triangular<Vendor>(u, tr, d, a, x->data, 1, x->stride, 1);
}

template <class A, class B>
matx_status_t trsm(const matx_sparse_backend_t* b, matx_uplo_t u, matx_trans_t tr, matx_diag_t d, A a, B x)
{
    if (!b || !b->vt.sptrsv_d_i8 || !x || !a || x->nrows != a->nrows ||
        (x->layout != MATX_ROW_MAJOR && x->layout != MATX_COL_MAJOR))
        return MATX_ERR_INVALID_ARG;
    bool row = x->layout == MATX_ROW_MAJOR;
    if (x->stride < (row ? x->ncols : x->nrows))
        return MATX_ERR_INVALID_ARG;
    I rs = row ? x->stride : 1, cs = row ? 1 : x->stride;
    if (b->kind == MATX_SPARSE_BACKEND_AOCL_SPARSE)
        return triangular<true>(u, tr, d, a, x->data, x->ncols, rs, cs);
    return triangular<false>(u, tr, d, a, x->data, x->ncols, rs, cs);
}
} // namespace

void matx_register_portable(matx_sparse_backend_t* b)
{
    b->vt.spnnz_rows_d_i8 = reduce<true, true>;
    b->vt.spnnz_cols_d_i8 = reduce<false, true>;
    b->vt.sprowsums_d_i8 = reduce<true, false>;
    b->vt.spcolsums_d_i8 = reduce<false, false>;
    b->vt.scale_rows_d_i8 = scale<true>;
    b->vt.scale_cols_d_i8 = scale<false>;
    b->vt.spdiag_d_i8 = diagonal;
    b->vt.sptrsv_d_i8 = trsv<false>;
    b->vt.spnnz_rows_z_i8 = reduce<true, true>;
    b->vt.spnnz_cols_z_i8 = reduce<false, true>;
    b->vt.sprowsums_z_i8 = reduce<true, false>;
    b->vt.spcolsums_z_i8 = reduce<false, false>;
    b->vt.scale_rows_z_i8 = scale<true>;
    b->vt.scale_cols_z_i8 = scale<false>;
    b->vt.spdiag_z_i8 = diagonal;
    b->vt.sptrsv_z_i8 = trsv<false>;
}
matx_status_t matx_sptrsm_coo_d_i8(const matx_sparse_backend_t* b, matx_uplo_t u, matx_trans_t tr,
                                   matx_diag_t diag, matx_coo_d_t a, matx_dense_d_t x)
{
    return trsm(b, u, tr, diag, a, x);
}
matx_status_t matx_sparse_update_values_d_i8(matx_coo_d_t a, const double* v, I n)
{
    return update(a, v, n);
}
matx_status_t matx_sparse_optimize_d_i8(const matx_sparse_backend_t* b, matx_coo_d_t a)
{
    return optimize(b, a);
}
matx_status_t matx_sptrsm_coo_z_i8(const matx_sparse_backend_t* b, matx_uplo_t u, matx_trans_t tr,
                                   matx_diag_t diag, matx_coo_z_t a, matx_dense_z_t x)
{
    return trsm(b, u, tr, diag, a, x);
}
matx_status_t matx_sparse_update_values_z_i8(matx_coo_z_t a, const matx_complex_d_t* v, I n)
{
    return update(a, v, n);
}
matx_status_t matx_sparse_optimize_z_i8(const matx_sparse_backend_t* b, matx_coo_z_t a)
{
    return optimize(b, a);
}
void matx_register_triangular(matx_sparse_backend_t* b)
{
#if MATX_HAVE_AOCL_SPARSE
    b->vt.sptrsv_d_i8 = trsv<true>;
    b->vt.sptrsv_z_i8 = trsv<true>;
#endif
}
