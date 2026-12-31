#include "matx/matx_sparse_edit.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include <map>
#include <memory>
using Key = std::pair<I, I>;
struct matx_sparse_pattern {
    std::map<Key, I> slots;
};
namespace
{
template <class A> using Scalar = decltype(val(A{}->values[0]));
template <class A> using Table = std::map<Key, Scalar<A>>;
template <class A, class F> void visit(A a, matx_trans_t op, F f)
{
    for (I k = 0; k < a->nnz; k++) {
        I i = a->rows[k], j = a->columns[k];
        auto v = val(a->values[k]);
        if (op != MATX_NO_TRANS)
            std::swap(i, j);
        f(i, j, op == MATX_CONJ_TRANS ? adj(v) : v);
    }
}
template <class A, class T>
matx_status_t commit(A out, I m, I n, const std::map<Key, T>& data, bool drop = false)
{
    if (!out || !out->values || !out->rows || !out->columns || m <= 0 || n <= 0 || out->nnz_capacity < 0)
        return MATX_ERR_INVALID_ARG;
    size_t count = 0;
    for (auto& [pos, v] : data)
        if (!drop || v != T{})
            count++;
    if (count > size_t(out->nnz_capacity))
        return MATX_ERR_INVALID_ARG;
    invalidate(out, true);
    out->nrows = m;
    out->ncols = n;
    out->nnz = 0;
    for (auto& [pos, v] : data) {
        if (drop && v == T{})
            continue;
        I k = out->nnz++;
        out->rows[k] = pos.first;
        out->columns[k] = pos.second;
        out->values[k] = pack(v);
    }
    return MATX_OK;
}
template <class A> matx_status_t pattern(A a, matx_sparse_pattern_t* out)
{
    if (!matrix_ok(a) || !out || *out)
        return MATX_ERR_INVALID_ARG;
    auto p = std::make_unique<matx_sparse_pattern>();
    for (I k = 0; k < a->nnz; k++)
        if (!p->slots.emplace(Key{a->rows[k], a->columns[k]}, k).second)
            return MATX_ERR_INVALID_ARG;
    *out = p.release();
    return MATX_OK;
}
template <class A, class S> matx_status_t change(A a, I n, const I* slots, const S* values, bool add)
{
    if (!a || !a->values || !indices(n, slots, a->nnz) || (n && !values))
        return MATX_ERR_INVALID_ARG;
    if (!n)
        return MATX_OK;
    std::vector<S> copy(values, values + n);
    invalidate(a, false);
    for (I k = 0; k < n; k++) {
        auto& v = a->values[slots[k]];
        v = add ? pack(val(v) + val(copy[k])) : copy[k];
    }
    return MATX_OK;
}
bool inverse(I n, const I* p, std::vector<I>& inv)
{
    if (n <= 0 || !indices(n, p, n))
        return false;
    inv.assign(n, -1);
    for (I i = 0; i < n; i++) {
        if (inv[p[i]] != -1)
            return false;
        inv[p[i]] = i;
    }
    return true;
}
template <class A> matx_status_t permute(A a, const I* r, const I* c, A out)
{
    std::vector<I> ri, ci;
    if (!matrix_ok(a) || (r && !inverse(a->nrows, r, ri)) || (c && !inverse(a->ncols, c, ci)))
        return MATX_ERR_INVALID_ARG;
    Table<A> t;
    visit(a, MATX_NO_TRANS, [&](I i, I j, auto v) { t[{r ? ri[i] : i, c ? ci[j] : j}] += v; });
    return commit(out, a->nrows, a->ncols, t);
}
template <class A> matx_status_t blocks(I m, I n, I nb, const I* r, const I* c, A const* a, A out)
{
    if (m <= 0 || n <= 0 || nb < 0 || (nb && (!a || !r || !c)))
        return MATX_ERR_INVALID_ARG;
    Table<A> t;
    for (I k = 0; k < nb; k++) {
        if (!matrix_ok(a[k]) || r[k] < 0 || c[k] < 0 || r[k] > m - a[k]->nrows || c[k] > n - a[k]->ncols)
            return MATX_ERR_INVALID_ARG;
        visit(a[k], MATX_NO_TRANS, [&](I i, I j, auto v) { t[{i + r[k], j + c[k]}] += v; });
    }
    return commit(out, m, n, t);
}
template <class A> matx_status_t put(A a, I r, I c, A b, bool add)
{
    if (!matrix_ok(a) || !matrix_ok(b) || r < 0 || c < 0 || r > a->nrows - b->nrows ||
        c > a->ncols - b->ncols)
        return MATX_ERR_INVALID_ARG;
    Table<A> t;
    visit(a, MATX_NO_TRANS, [&](I i, I j, auto v) {
        if (add || i < r || i >= r + b->nrows || j < c || j >= c + b->ncols)
            t[{i, j}] += v;
    });
    visit(b, MATX_NO_TRANS, [&](I i, I j, auto v) { t[{i + r, j + c}] += v; });
    return commit(a, a->nrows, a->ncols, t);
}
template <class A> matx_status_t remove_axis(A a, I n, const I* idx, A out, bool rows)
{
    if (!matrix_ok(a))
        return MATX_ERR_INVALID_ARG;
    I dim = rows ? a->nrows : a->ncols;
    if (n >= dim || !indices(n, idx, dim))
        return MATX_ERR_INVALID_ARG;
    std::vector<I> index(dim);
    for (I i = 0; i < n; i++) {
        if (index[idx[i]] < 0)
            return MATX_ERR_INVALID_ARG;
        index[idx[i]] = -1;
    }
    I pos = 0;
    for (auto& i : index)
        if (i >= 0)
            i = pos++;
    Table<A> t;
    visit(a, MATX_NO_TRANS, [&](I i, I j, auto v) {
        I& k = rows ? i : j;
        k = index[k];
        if (k >= 0)
            t[{i, j}] += v;
    });
    return commit(out, rows ? pos : a->nrows, rows ? a->ncols : pos, t);
}
template <class D> auto& at(D a, I r, I c)
{
    return a->data[a->layout == MATX_ROW_MAJOR ? r * a->stride + c : c * a->stride + r];
}
template <class D> bool dense_ok(D a)
{
    if (!a || !a->data || a->nrows <= 0 || a->ncols <= 0 ||
        (a->layout != MATX_ROW_MAJOR && a->layout != MATX_COL_MAJOR))
        return false;
    I m = a->nrows, n = a->ncols;
    if (a->layout == MATX_COL_MAJOR)
        std::swap(m, n);
    return a->stride >= n && m - 1 <= (MATX_INT_MAX - n + 1) / a->stride;
}
} // namespace

matx_status_t matx_sparse_pattern_create_d_i8(matx_coo_d_i8_t a, matx_sparse_pattern_t* out)
{
    return guarded([&]() -> matx_status_t { return pattern(a, out); });
}
matx_status_t matx_sparse_pattern_create_z_i8(matx_coo_z_i8_t a, matx_sparse_pattern_t* out)
{
    return guarded([&]() -> matx_status_t { return pattern(a, out); });
}
matx_status_t matx_sparse_pattern_destroy_i8(matx_sparse_pattern_t* p)
{
    return guarded([&]() -> matx_status_t {
        if (!p)
            return MATX_ERR_INVALID_ARG;
        delete *p;
        *p = nullptr;
        return MATX_OK;
    });
}
matx_status_t matx_sparse_find_positions_i8(matx_sparse_pattern_t p, matx_int_t n, const matx_int_t* rows,
                                            const matx_int_t* cols, matx_int_t* slots)
{
    return guarded([&]() -> matx_status_t {
        if (!p || n < 0 || (n && (!rows || !cols || !slots)))
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> tmp(n);
        for (matx_int_t i = 0; i < n; i++) {
            auto it = p->slots.find({rows[i], cols[i]});
            if (it == p->slots.end())
                return MATX_ERR_INVALID_ARG;
            tmp[i] = it->second;
        }
        std::copy(tmp.begin(), tmp.end(), slots);
        return MATX_OK;
    });
}
matx_status_t matx_sparse_update_indexed_d_i8(matx_coo_d_i8_t a, matx_int_t n, const matx_int_t* slots,
                                              const double* values)
{
    return guarded([&]() -> matx_status_t { return change(a, n, slots, values, false); });
}
matx_status_t matx_sparse_update_indexed_z_i8(matx_coo_z_i8_t a, matx_int_t n, const matx_int_t* slots,
                                              const matx_complex_d_t* values)
{
    return guarded([&]() -> matx_status_t { return change(a, n, slots, values, false); });
}
matx_status_t matx_sparse_add_indexed_d_i8(matx_coo_d_i8_t a, matx_int_t n, const matx_int_t* slots,
                                           const double* values)
{
    return guarded([&]() -> matx_status_t { return change(a, n, slots, values, true); });
}
matx_status_t matx_sparse_add_indexed_z_i8(matx_coo_z_i8_t a, matx_int_t n, const matx_int_t* slots,
                                           const matx_complex_d_t* values)
{
    return guarded([&]() -> matx_status_t { return change(a, n, slots, values, true); });
}
matx_status_t matx_sparse_zero_values_d_i8(matx_coo_d_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        invalidate(a, false);
        std::fill_n(a->values, a->nnz, double{});
        return MATX_OK;
    });
}
matx_status_t matx_sparse_zero_values_z_i8(matx_coo_z_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        invalidate(a, false);
        std::fill_n(a->values, a->nnz, matx_complex_d_t{});
        return MATX_OK;
    });
}
matx_status_t matx_sparse_sum_duplicates_d_i8(matx_coo_d_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        Table<matx_coo_d_i8_t> t;
        visit(a, MATX_NO_TRANS, [&](matx_int_t i, matx_int_t j, auto v) { t[{i, j}] += v; });
        return commit(a, a->nrows, a->ncols, t);
    });
}
matx_status_t matx_sparse_sum_duplicates_z_i8(matx_coo_z_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        Table<matx_coo_z_i8_t> t;
        visit(a, MATX_NO_TRANS, [&](matx_int_t i, matx_int_t j, auto v) { t[{i, j}] += v; });
        return commit(a, a->nrows, a->ncols, t);
    });
}
matx_status_t matx_sparse_remove_zeros_d_i8(matx_coo_d_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        invalidate(a, true);
        matx_int_t k = 0;
        for (matx_int_t i = 0; i < a->nnz; i++)
            if (val(a->values[i]) != Scalar<matx_coo_d_i8_t>{}) {
                a->rows[k] = a->rows[i];
                a->columns[k] = a->columns[i];
                a->values[k++] = a->values[i];
            }
        a->nnz = k;
        return MATX_OK;
    });
}
matx_status_t matx_sparse_remove_zeros_z_i8(matx_coo_z_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        invalidate(a, true);
        matx_int_t k = 0;
        for (matx_int_t i = 0; i < a->nnz; i++)
            if (val(a->values[i]) != Scalar<matx_coo_z_i8_t>{}) {
                a->rows[k] = a->rows[i];
                a->columns[k] = a->columns[i];
                a->values[k++] = a->values[i];
            }
        a->nnz = k;
        return MATX_OK;
    });
}
matx_status_t matx_sparse_sort_indices_d_i8(matx_coo_d_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        std::vector<std::pair<Key, double>> t;
        for (matx_int_t i = 0; i < a->nnz; i++)
            t.push_back({{a->rows[i], a->columns[i]}, a->values[i]});
        std::stable_sort(t.begin(), t.end(), [](auto& x, auto& y) { return x.first < y.first; });
        invalidate(a, true);
        for (matx_int_t i = 0; i < a->nnz; i++) {
            a->rows[i] = t[i].first.first;
            a->columns[i] = t[i].first.second;
            a->values[i] = t[i].second;
        }
        return MATX_OK;
    });
}
matx_status_t matx_sparse_sort_indices_z_i8(matx_coo_z_i8_t a)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        std::vector<std::pair<Key, matx_complex_d_t>> t;
        for (matx_int_t i = 0; i < a->nnz; i++)
            t.push_back({{a->rows[i], a->columns[i]}, a->values[i]});
        std::stable_sort(t.begin(), t.end(), [](auto& x, auto& y) { return x.first < y.first; });
        invalidate(a, true);
        for (matx_int_t i = 0; i < a->nnz; i++) {
            a->rows[i] = t[i].first.first;
            a->columns[i] = t[i].first.second;
            a->values[i] = t[i].second;
        }
        return MATX_OK;
    });
}
matx_status_t matx_permutation_inverse_i8(matx_int_t n, const matx_int_t* p, matx_int_t* inv)
{
    return guarded([&]() -> matx_status_t {
        std::vector<matx_int_t> tmp;
        if (!inv || !inverse(n, p, tmp))
            return MATX_ERR_INVALID_ARG;
        std::copy(tmp.begin(), tmp.end(), inv);
        return MATX_OK;
    });
}
matx_status_t matx_sparse_permute_d_i8(matx_coo_d_i8_t a, const matx_int_t* r, const matx_int_t* c,
                                       matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t { return permute(a, r, c, out); });
}
matx_status_t matx_sparse_permute_z_i8(matx_coo_z_i8_t a, const matx_int_t* r, const matx_int_t* c,
                                       matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t { return permute(a, r, c, out); });
}
matx_status_t matx_sparse_symperm_d_i8(matx_coo_d_i8_t a, const matx_int_t* p, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!a || !p || a->nrows != a->ncols)
            return MATX_ERR_INVALID_ARG;
        return permute(a, p, p, out);
    });
}
matx_status_t matx_sparse_symperm_z_i8(matx_coo_z_i8_t a, const matx_int_t* p, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!a || !p || a->nrows != a->ncols)
            return MATX_ERR_INVALID_ARG;
        return permute(a, p, p, out);
    });
}
matx_status_t matx_sparse_delete_rows_d_i8(matx_coo_d_i8_t a, matx_int_t n, const matx_int_t* idx,
                                           matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t { return remove_axis(a, n, idx, out, true); });
}
matx_status_t matx_sparse_delete_rows_z_i8(matx_coo_z_i8_t a, matx_int_t n, const matx_int_t* idx,
                                           matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t { return remove_axis(a, n, idx, out, true); });
}
matx_status_t matx_sparse_delete_cols_d_i8(matx_coo_d_i8_t a, matx_int_t n, const matx_int_t* idx,
                                           matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t { return remove_axis(a, n, idx, out, false); });
}
matx_status_t matx_sparse_delete_cols_z_i8(matx_coo_z_i8_t a, matx_int_t n, const matx_int_t* idx,
                                           matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t { return remove_axis(a, n, idx, out, false); });
}
matx_status_t matx_sparse_bmat_d_i8(matx_int_t m, matx_int_t n, matx_int_t nb, const matx_int_t* r,
                                    const matx_int_t* c, matx_coo_d_i8_t const* a, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t { return blocks(m, n, nb, r, c, a, out); });
}
matx_status_t matx_sparse_bmat_z_i8(matx_int_t m, matx_int_t n, matx_int_t nb, const matx_int_t* r,
                                    const matx_int_t* c, matx_coo_z_i8_t const* a, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t { return blocks(m, n, nb, r, c, a, out); });
}
matx_status_t matx_sparse_get_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c, matx_int_t m,
                                         matx_int_t n, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a) || r < 0 || c < 0 || m <= 0 || n <= 0 || r > a->nrows - m || c > a->ncols - n)
            return MATX_ERR_INVALID_ARG;
        Table<matx_coo_d_i8_t> t;
        visit(a, MATX_NO_TRANS, [&](matx_int_t i, matx_int_t j, auto v) {
            if (i >= r && i < r + m && j >= c && j < c + n)
                t[{i - r, j - c}] += v;
        });
        return commit(out, m, n, t);
    });
}
matx_status_t matx_sparse_get_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c, matx_int_t m,
                                         matx_int_t n, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a) || r < 0 || c < 0 || m <= 0 || n <= 0 || r > a->nrows - m || c > a->ncols - n)
            return MATX_ERR_INVALID_ARG;
        Table<matx_coo_z_i8_t> t;
        visit(a, MATX_NO_TRANS, [&](matx_int_t i, matx_int_t j, auto v) {
            if (i >= r && i < r + m && j >= c && j < c + n)
                t[{i - r, j - c}] += v;
        });
        return commit(out, m, n, t);
    });
}
matx_status_t matx_sparse_set_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c, matx_coo_d_i8_t b)
{
    return guarded([&]() -> matx_status_t { return put(a, r, c, b, false); });
}
matx_status_t matx_sparse_set_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c, matx_coo_z_i8_t b)
{
    return guarded([&]() -> matx_status_t { return put(a, r, c, b, false); });
}
matx_status_t matx_sparse_add_block_d_i8(matx_coo_d_i8_t a, matx_int_t r, matx_int_t c, matx_coo_d_i8_t b)
{
    return guarded([&]() -> matx_status_t { return put(a, r, c, b, true); });
}
matx_status_t matx_sparse_add_block_z_i8(matx_coo_z_i8_t a, matx_int_t r, matx_int_t c, matx_coo_z_i8_t b)
{
    return guarded([&]() -> matx_status_t { return put(a, r, c, b, true); });
}
matx_status_t matx_sparse_hstack_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            m = a[0]->nrows;
            if (a[k]->nrows != m)
                return MATX_ERR_INVALID_ARG;
            if (a[k]->ncols <= 0 || n > MATX_INT_MAX - a[k]->ncols)
                return MATX_ERR_INVALID_ARG;
            c[k] = n;
            n += a[k]->ncols;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_hstack_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            m = a[0]->nrows;
            if (a[k]->nrows != m)
                return MATX_ERR_INVALID_ARG;
            if (a[k]->ncols <= 0 || n > MATX_INT_MAX - a[k]->ncols)
                return MATX_ERR_INVALID_ARG;
            c[k] = n;
            n += a[k]->ncols;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_vstack_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            if (a[k]->nrows <= 0 || m > MATX_INT_MAX - a[k]->nrows)
                return MATX_ERR_INVALID_ARG;
            r[k] = m;
            m += a[k]->nrows;
            n = a[0]->ncols;
            if (a[k]->ncols != n)
                return MATX_ERR_INVALID_ARG;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_vstack_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            if (a[k]->nrows <= 0 || m > MATX_INT_MAX - a[k]->nrows)
                return MATX_ERR_INVALID_ARG;
            r[k] = m;
            m += a[k]->nrows;
            n = a[0]->ncols;
            if (a[k]->ncols != n)
                return MATX_ERR_INVALID_ARG;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_block_diag_d_i8(matx_int_t nb, matx_coo_d_i8_t const* a, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            if (a[k]->nrows <= 0 || m > MATX_INT_MAX - a[k]->nrows)
                return MATX_ERR_INVALID_ARG;
            r[k] = m;
            m += a[k]->nrows;
            if (a[k]->ncols <= 0 || n > MATX_INT_MAX - a[k]->ncols)
                return MATX_ERR_INVALID_ARG;
            c[k] = n;
            n += a[k]->ncols;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_block_diag_z_i8(matx_int_t nb, matx_coo_z_i8_t const* a, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (nb <= 0 || !a || !a[0])
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> r(nb), c(nb);
        matx_int_t m = 0, n = 0;
        for (matx_int_t k = 0; k < nb; k++) {
            if (!a[k])
                return MATX_ERR_INVALID_ARG;
            if (a[k]->nrows <= 0 || m > MATX_INT_MAX - a[k]->nrows)
                return MATX_ERR_INVALID_ARG;
            r[k] = m;
            m += a[k]->nrows;
            if (a[k]->ncols <= 0 || n > MATX_INT_MAX - a[k]->ncols)
                return MATX_ERR_INVALID_ARG;
            c[k] = n;
            n += a[k]->ncols;
        }
        return blocks(m, n, nb, r.data(), c.data(), a, out);
    });
}
matx_status_t matx_sparse_complex_to_real_block_z_i8(matx_coo_z_i8_t a, matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a) || a->nrows > MATX_INT_MAX / 2 || a->ncols > MATX_INT_MAX / 2)
            return MATX_ERR_INVALID_ARG;
        Table<matx_coo_d_i8_t> t;
        visit(a, MATX_NO_TRANS, [&](matx_int_t i, matx_int_t j, auto v) {
            t[{i, j}] += v.real();
            t[{i + a->nrows, j + a->ncols}] += v.real();
            t[{i, j + a->ncols}] -= v.imag();
            t[{i + a->nrows, j}] += v.imag();
        });
        return commit(out, 2 * a->nrows, 2 * a->ncols, t, true);
    });
}
matx_status_t matx_dense_complex_to_real_block_z_i8(matx_dense_z_i8_t a, matx_dense_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!dense_ok(a) || !dense_ok(out) || a->nrows > MATX_INT_MAX / 2 || a->ncols > MATX_INT_MAX / 2 ||
            out->nrows != 2 * a->nrows || out->ncols != 2 * a->ncols)
            return MATX_ERR_INVALID_ARG;
        for (matx_int_t i = 0; i < a->nrows; i++)
            for (matx_int_t j = 0; j < a->ncols; j++) {
                auto v = at(a, i, j);
                at(out, i, j) = at(out, i + a->nrows, j + a->ncols) = v.real;
                at(out, i, j + a->ncols) = -v.imag;
                at(out, i + a->nrows, j) = v.imag;
            }
        return MATX_OK;
    });
}
matx_status_t matx_spmv_ex_d_i8(const matx_sparse_backend_t* b, matx_trans_t op, double alpha,
                                matx_coo_d_i8_t a, matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!b || !op_ok(op) || !matrix_ok(a) || !vector_ok(x) || !vector_ok(y) ||
            x->n != (op == MATX_NO_TRANS ? a->ncols : a->nrows) ||
            y->n != (op == MATX_NO_TRANS ? a->nrows : a->ncols))
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && x->data != y->data && a->nnz)
            return matx_spmv_coo_d_i8(b, alpha, a, x, beta, y);
        std::vector<Scalar<matx_coo_d_i8_t>> t(y->n);
        visit(a, op, [&](matx_int_t i, matx_int_t j, auto v) { t[i] += v * val(elem(x, j)); });
        for (matx_int_t i = 0; i < y->n; i++) {
            auto& z = elem(y, i);
            z = pack(val(alpha) * t[i] + (val(beta) == Scalar<matx_coo_d_i8_t>{} ? Scalar<matx_coo_d_i8_t>{}
                                                                                 : val(beta) * val(z)));
        }
        return MATX_OK;
    });
}
matx_status_t matx_spmv_ex_z_i8(const matx_sparse_backend_t* b, matx_trans_t op, matx_complex_d_t alpha,
                                matx_coo_z_i8_t a, matx_vec_z_i8_t x, matx_complex_d_t beta,
                                matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!b || !op_ok(op) || !matrix_ok(a) || !vector_ok(x) || !vector_ok(y) ||
            x->n != (op == MATX_NO_TRANS ? a->ncols : a->nrows) ||
            y->n != (op == MATX_NO_TRANS ? a->nrows : a->ncols))
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && x->data != y->data && a->nnz)
            return matx_spmv_coo_z_i8(b, alpha, a, x, beta, y);
        std::vector<Scalar<matx_coo_z_i8_t>> t(y->n);
        visit(a, op, [&](matx_int_t i, matx_int_t j, auto v) { t[i] += v * val(elem(x, j)); });
        for (matx_int_t i = 0; i < y->n; i++) {
            auto& z = elem(y, i);
            z = pack(val(alpha) * t[i] + (val(beta) == Scalar<matx_coo_z_i8_t>{} ? Scalar<matx_coo_z_i8_t>{}
                                                                                 : val(beta) * val(z)));
        }
        return MATX_OK;
    });
}
matx_status_t matx_spmm_ex_d_i8(const matx_sparse_backend_t* backend, matx_trans_t op, matx_trans_t other,
                                double alpha, matx_coo_d_i8_t a, matx_dense_d_i8_t b, double beta,
                                matx_dense_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!backend || !op_ok(op) || !op_ok(other) || !matrix_ok(a) || !dense_ok(b) || !out)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = op == MATX_NO_TRANS ? a->nrows : a->ncols,
                   n = other == MATX_NO_TRANS ? b->ncols : b->nrows;
        if ((op == MATX_NO_TRANS ? a->ncols : a->nrows) != (other == MATX_NO_TRANS ? b->nrows : b->ncols) ||
            out->nrows != m || out->ncols != n)
            return MATX_ERR_INVALID_ARG;
        if (!dense_ok(out))
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && other == MATX_NO_TRANS && b->data != out->data && a->nnz)
            return matx_spmm_coo_d_i8(backend, alpha, a, b, beta, out);
        std::vector<Scalar<matx_coo_d_i8_t>> t(product(m, n));
        visit(a, op, [&](matx_int_t i, matx_int_t k, auto v) {
            for (matx_int_t j = 0; j < n; j++) {
                auto x = val(other == MATX_NO_TRANS ? at(b, k, j) : at(b, j, k));
                t[i * n + j] += v * (other == MATX_CONJ_TRANS ? adj(x) : x);
            }
        });
        for (matx_int_t i = 0; i < m; i++)
            for (matx_int_t j = 0; j < n; j++) {
                auto& z = at(out, i, j);
                z = pack(val(alpha) * t[i * n + j] + (val(beta) == Scalar<matx_coo_d_i8_t>{}
                                                          ? Scalar<matx_coo_d_i8_t>{}
                                                          : val(beta) * val(z)));
            }
        return MATX_OK;
    });
}
matx_status_t matx_spmm_ex_z_i8(const matx_sparse_backend_t* backend, matx_trans_t op, matx_trans_t other,
                                matx_complex_d_t alpha, matx_coo_z_i8_t a, matx_dense_z_i8_t b,
                                matx_complex_d_t beta, matx_dense_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!backend || !op_ok(op) || !op_ok(other) || !matrix_ok(a) || !dense_ok(b) || !out)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = op == MATX_NO_TRANS ? a->nrows : a->ncols,
                   n = other == MATX_NO_TRANS ? b->ncols : b->nrows;
        if ((op == MATX_NO_TRANS ? a->ncols : a->nrows) != (other == MATX_NO_TRANS ? b->nrows : b->ncols) ||
            out->nrows != m || out->ncols != n)
            return MATX_ERR_INVALID_ARG;
        if (!dense_ok(out))
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && other == MATX_NO_TRANS && b->data != out->data && a->nnz)
            return matx_spmm_coo_z_i8(backend, alpha, a, b, beta, out);
        std::vector<Scalar<matx_coo_z_i8_t>> t(product(m, n));
        visit(a, op, [&](matx_int_t i, matx_int_t k, auto v) {
            for (matx_int_t j = 0; j < n; j++) {
                auto x = val(other == MATX_NO_TRANS ? at(b, k, j) : at(b, j, k));
                t[i * n + j] += v * (other == MATX_CONJ_TRANS ? adj(x) : x);
            }
        });
        for (matx_int_t i = 0; i < m; i++)
            for (matx_int_t j = 0; j < n; j++) {
                auto& z = at(out, i, j);
                z = pack(val(alpha) * t[i * n + j] + (val(beta) == Scalar<matx_coo_z_i8_t>{}
                                                          ? Scalar<matx_coo_z_i8_t>{}
                                                          : val(beta) * val(z)));
            }
        return MATX_OK;
    });
}
matx_status_t matx_spgemm_ex_d_i8(const matx_sparse_backend_t* backend, matx_trans_t op, matx_trans_t other,
                                  double alpha, matx_coo_d_i8_t a, matx_coo_d_i8_t b, double beta,
                                  matx_coo_d_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!backend || !op_ok(op) || !op_ok(other) || !matrix_ok(a) || !matrix_ok(b) || !out)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = op == MATX_NO_TRANS ? a->nrows : a->ncols,
                   n = other == MATX_NO_TRANS ? b->ncols : b->nrows;
        if ((op == MATX_NO_TRANS ? a->ncols : a->nrows) != (other == MATX_NO_TRANS ? b->nrows : b->ncols) ||
            out->nrows != m || out->ncols != n)
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && other == MATX_NO_TRANS && val(beta) == Scalar<matx_coo_d_i8_t>{} &&
            out != a && out != b && a->nnz && b->nnz)
            return matx_spgemm_coo_d_i8(backend, alpha, a, b, out);
        Table<matx_coo_d_i8_t> t;
        if (val(beta) != Scalar<matx_coo_d_i8_t>{}) {
            if (!matrix_ok(out))
                return MATX_ERR_INVALID_ARG;
            visit(out, MATX_NO_TRANS,
                  [&](matx_int_t i, matx_int_t j, auto v) { t[{i, j}] += val(beta) * v; });
        }
        std::map<matx_int_t, std::vector<std::pair<matx_int_t, Scalar<matx_coo_d_i8_t>>>> rows;
        visit(b, other, [&](matx_int_t i, matx_int_t j, auto v) { rows[i].emplace_back(j, v); });
        visit(a, op, [&](matx_int_t i, matx_int_t k, auto v) {
            for (auto& [j, w] : rows[k])
                t[{i, j}] += val(alpha) * v * w;
        });
        return commit(out, m, n, t, true);
    });
}
matx_status_t matx_spgemm_ex_z_i8(const matx_sparse_backend_t* backend, matx_trans_t op, matx_trans_t other,
                                  matx_complex_d_t alpha, matx_coo_z_i8_t a, matx_coo_z_i8_t b,
                                  matx_complex_d_t beta, matx_coo_z_i8_t out)
{
    return guarded([&]() -> matx_status_t {
        if (!backend || !op_ok(op) || !op_ok(other) || !matrix_ok(a) || !matrix_ok(b) || !out)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = op == MATX_NO_TRANS ? a->nrows : a->ncols,
                   n = other == MATX_NO_TRANS ? b->ncols : b->nrows;
        if ((op == MATX_NO_TRANS ? a->ncols : a->nrows) != (other == MATX_NO_TRANS ? b->nrows : b->ncols) ||
            out->nrows != m || out->ncols != n)
            return MATX_ERR_INVALID_ARG;
        if (op == MATX_NO_TRANS && other == MATX_NO_TRANS && val(beta) == Scalar<matx_coo_z_i8_t>{} &&
            out != a && out != b && a->nnz && b->nnz)
            return matx_spgemm_coo_z_i8(backend, alpha, a, b, out);
        Table<matx_coo_z_i8_t> t;
        if (val(beta) != Scalar<matx_coo_z_i8_t>{}) {
            if (!matrix_ok(out))
                return MATX_ERR_INVALID_ARG;
            visit(out, MATX_NO_TRANS,
                  [&](matx_int_t i, matx_int_t j, auto v) { t[{i, j}] += val(beta) * v; });
        }
        std::map<matx_int_t, std::vector<std::pair<matx_int_t, Scalar<matx_coo_z_i8_t>>>> rows;
        visit(b, other, [&](matx_int_t i, matx_int_t j, auto v) { rows[i].emplace_back(j, v); });
        visit(a, op, [&](matx_int_t i, matx_int_t k, auto v) {
            for (auto& [j, w] : rows[k])
                t[{i, j}] += val(alpha) * v * w;
        });
        return commit(out, m, n, t, true);
    });
}
