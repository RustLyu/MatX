#include "matx/matx_operator.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include <functional>
#include <memory>
#include "matx_operator_internal.hpp"
namespace
{
template <class O, class F> matx_status_t create(I m, I n, F f, O* out, std::function<double()> bound = {})
{
    if (!out || *out || m <= 0 || n <= 0)
        return MATX_ERR_INVALID_ARG;
    auto p = std::make_unique<std::remove_pointer_t<O>>();
    p->rows = m;
    p->cols = n;
    p->apply = f;
    p->infinity_bound = std::move(bound);
    *out = p.release();
    return MATX_OK;
}
template <class O, class T> matx_status_t apply(O a, matx_trans_t op, I nrhs, const T* x, T* y)
{
    if (!a || !op_ok(op) || !x || !y || nrhs <= 0)
        return MATX_ERR_INVALID_ARG;
    I m = a->rows, n = a->cols;
    if (op != MATX_NO_TRANS)
        std::swap(m, n);
    product(n, nrhs);
    std::vector<T> tmp(product(m, nrhs));
    for (I j = 0; j < nrhs; j++) {
        auto rc = a->apply(op, x + j * n, tmp.data() + j * m);
        if (rc != MATX_OK)
            return rc;
    }
    std::copy(tmp.begin(), tmp.end(), y);
    return MATX_OK;
}
template <class A, class T> void mv(A a, matx_trans_t op, const T* x, T* y)
{
    std::fill_n(y, op == MATX_NO_TRANS ? a->nrows : a->ncols, T{});
    for (I k = 0; k < a->nnz; k++) {
        I i = a->rows[k], j = a->columns[k];
        if (op != MATX_NO_TRANS)
            std::swap(i, j);
        auto v = val(a->values[k]);
        y[i] = pack(val(y[i]) + (op == MATX_CONJ_TRANS ? adj(v) : v) * val(x[j]));
    }
}
template <class O, class T> matx_status_t combine(O a, O b, bool compose, O* out)
{
    if (!a || !b || (compose ? a->cols != b->rows : (a->rows != b->rows || a->cols != b->cols)))
        return MATX_ERR_INVALID_ARG;
    return create(
        a->rows, b->cols,
        [a = *a, b = *b, compose](matx_trans_t op, const T* x, T* y) {
            if (compose) {
                auto& first = op == MATX_NO_TRANS ? b : a;
                auto& second = op == MATX_NO_TRANS ? a : b;
                std::vector<T> t(a.cols);
                auto rc = first.apply(op, x, t.data());
                if (rc != MATX_OK)
                    return rc;
                return second.apply(op, t.data(), y);
            }
            std::vector<T> t(op == MATX_NO_TRANS ? a.rows : a.cols);
            auto rc = a.apply(op, x, y);
            if (rc == MATX_OK)
                rc = b.apply(op, x, t.data());
            if (rc == MATX_OK)
                for (size_t i = 0; i < t.size(); i++)
                    y[i] = pack(val(y[i]) + val(t[i]));
            return rc;
        },
        out);
}
template <class F, class T>
matx_status_t solve(const matx_sparse_linsolve_t* ls, F f, matx_trans_t op, I n, const T* x, T* y)
{
    if constexpr (std::is_same_v<T, double>)
        return matx_solve_csc_d_i8_factor_mrhs(ls, f, op, n, 1, x, y);
    else
        return matx_solve_csc_z_i8_factor_mrhs(ls, f, op, n, 1, x, y);
}
template <class A, class F, class O, class T>
matx_status_t schur(A a, A b, A c, const matx_sparse_linsolve_t* ls, F factor, O* out)
{
    if (!matrix_ok(a) || !matrix_ok(b) || !matrix_ok(c) || !ls || !factor || !factor->reserved ||
        b->nrows != a->nrows || c->ncols != a->ncols || b->ncols != c->nrows)
        return MATX_ERR_INVALID_ARG;
    return create(
        a->nrows, a->ncols,
        [=](matx_trans_t op, const T* x, T* y) {
            bool normal = op == MATX_NO_TRANS;
            I n = b->ncols, m = normal ? a->nrows : a->ncols;
            std::vector<T> rhs(n), z(n), t(m);
            mv(normal ? c : b, op, x, rhs.data());
            auto rc = solve(ls, factor, op, n, rhs.data(), z.data());
            if (rc != MATX_OK)
                return rc;
            mv(normal ? b : c, op, z.data(), t.data());
            mv(a, op, x, y);
            for (I i = 0; i < m; i++)
                y[i] = pack(val(y[i]) - val(t[i]));
            return MATX_OK;
        },
        out);
}
} // namespace

matx_status_t matx_operator_create_d_i8(matx_int_t rows, matx_int_t cols, matx_apply_d_t fn, void* ctx,
                                        matx_linear_operator_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!fn)
            return MATX_ERR_INVALID_ARG;
        return create(
            rows, cols, [=](matx_trans_t op, const double* x, double* y) { return fn(ctx, op, x, y); }, out);
    });
}
matx_status_t matx_operator_create_z_i8(matx_int_t rows, matx_int_t cols, matx_apply_z_t fn, void* ctx,
                                        matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!fn)
            return MATX_ERR_INVALID_ARG;
        return create(
            rows, cols,
            [=](matx_trans_t op, const matx_complex_d_t* x, matx_complex_d_t* y) {
                return fn(ctx, op, x, y);
            },
            out);
    });
}
matx_status_t matx_operator_from_coo_d_i8(matx_coo_d_i8_t a, matx_linear_operator_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        return create(
            a->nrows, a->ncols,
            [=](matx_trans_t op, const double* x, double* y) {
                mv(a, op, x, y);
                return MATX_OK;
            },
            out, [a] { return coo_infinity_bound(a); });
    });
}
matx_status_t matx_operator_from_coo_z_i8(matx_coo_z_i8_t a, matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a))
            return MATX_ERR_INVALID_ARG;
        return create(
            a->nrows, a->ncols,
            [=](matx_trans_t op, const matx_complex_d_t* x, matx_complex_d_t* y) {
                mv(a, op, x, y);
                return MATX_OK;
            },
            out, [a] { return coo_infinity_bound(a); });
    });
}
matx_status_t matx_operator_apply_d_i8(matx_linear_operator_d_t a, matx_trans_t op, const double* x,
                                       double* y)
{
    return guarded([&]() -> matx_status_t { return apply(a, op, 1, x, y); });
}
matx_status_t matx_operator_apply_z_i8(matx_linear_operator_z_t a, matx_trans_t op, const matx_complex_d_t* x,
                                       matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return apply(a, op, 1, x, y); });
}
matx_status_t matx_operator_apply_matrix_d_i8(matx_linear_operator_d_t a, matx_trans_t op, matx_int_t nrhs,
                                              const double* x, double* y)
{
    return guarded([&]() -> matx_status_t { return apply(a, op, nrhs, x, y); });
}
matx_status_t matx_operator_apply_matrix_z_i8(matx_linear_operator_z_t a, matx_trans_t op, matx_int_t nrhs,
                                              const matx_complex_d_t* x, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return apply(a, op, nrhs, x, y); });
}
matx_status_t matx_operator_destroy_d_i8(matx_linear_operator_d_t* a)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        delete *a;
        *a = nullptr;
        return MATX_OK;
    });
}
matx_status_t matx_operator_destroy_z_i8(matx_linear_operator_z_t* a)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        delete *a;
        *a = nullptr;
        return MATX_OK;
    });
}
matx_status_t matx_operator_add_d_i8(matx_linear_operator_d_t a, matx_linear_operator_d_t b,
                                     matx_linear_operator_d_t* out)
{
    return guarded(
        [&]() -> matx_status_t { return combine<matx_linear_operator_d_t, double>(a, b, false, out); });
}
matx_status_t matx_operator_add_z_i8(matx_linear_operator_z_t a, matx_linear_operator_z_t b,
                                     matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        return combine<matx_linear_operator_z_t, matx_complex_d_t>(a, b, false, out);
    });
}
matx_status_t matx_operator_compose_d_i8(matx_linear_operator_d_t a, matx_linear_operator_d_t b,
                                         matx_linear_operator_d_t* out)
{
    return guarded(
        [&]() -> matx_status_t { return combine<matx_linear_operator_d_t, double>(a, b, true, out); });
}
matx_status_t matx_operator_compose_z_i8(matx_linear_operator_z_t a, matx_linear_operator_z_t b,
                                         matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        return combine<matx_linear_operator_z_t, matx_complex_d_t>(a, b, true, out);
    });
}
matx_status_t matx_operator_scale_d_i8(double alpha, matx_linear_operator_d_t a,
                                       matx_linear_operator_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        return create(
            a->rows, a->cols,
            [alpha, a = *a](matx_trans_t op, const double* x, double* y) {
                auto rc = a.apply(op, x, y);
                if (rc != MATX_OK)
                    return rc;
                auto k = op == MATX_CONJ_TRANS ? adj(val(alpha)) : val(alpha);
                for (matx_int_t i = 0; i < (op == MATX_NO_TRANS ? a.rows : a.cols); i++)
                    y[i] = pack(k * val(y[i]));
                return MATX_OK;
            },
            out);
    });
}
matx_status_t matx_operator_scale_z_i8(matx_complex_d_t alpha, matx_linear_operator_z_t a,
                                       matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        return create(
            a->rows, a->cols,
            [alpha, a = *a](matx_trans_t op, const matx_complex_d_t* x, matx_complex_d_t* y) {
                auto rc = a.apply(op, x, y);
                if (rc != MATX_OK)
                    return rc;
                auto k = op == MATX_CONJ_TRANS ? adj(val(alpha)) : val(alpha);
                for (matx_int_t i = 0; i < (op == MATX_NO_TRANS ? a.rows : a.cols); i++)
                    y[i] = pack(k * val(y[i]));
                return MATX_OK;
            },
            out);
    });
}
matx_status_t matx_sparse_schur_operator_d_i8(matx_coo_d_i8_t a, matx_coo_d_i8_t b, matx_coo_d_i8_t c,
                                              const matx_sparse_linsolve_t* ls,
                                              matx_factor_sparse_d_i8_t* factor_d,
                                              matx_linear_operator_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        return schur<matx_coo_d_i8_t, matx_factor_sparse_d_i8_t*, matx_linear_operator_d_t, double>(
            a, b, c, ls, factor_d, out);
    });
}
matx_status_t matx_sparse_schur_operator_z_i8(matx_coo_z_i8_t a, matx_coo_z_i8_t b, matx_coo_z_i8_t c,
                                              const matx_sparse_linsolve_t* ls,
                                              matx_factor_sparse_z_i8_t* factor_d,
                                              matx_linear_operator_z_t* out)
{
    return guarded([&]() -> matx_status_t {
        return schur<matx_coo_z_i8_t, matx_factor_sparse_z_i8_t*, matx_linear_operator_z_t, matx_complex_d_t>(
            a, b, c, ls, factor_d, out);
    });
}
matx_status_t matx_operator_materialize_d_i8(matx_linear_operator_d_t a, double* out)
{
    return guarded([&]() -> matx_status_t {
        if (!a || !out)
            return MATX_ERR_INVALID_ARG;
        std::vector<double> tmp(product(a->rows, a->cols)), e(a->cols);
        for (matx_int_t j = 0; j < a->cols; j++) {
            e[j] = pack(decltype(val(double{}))(1));
            auto rc = a->apply(MATX_NO_TRANS, e.data(), tmp.data() + j * a->rows);
            if (rc != MATX_OK)
                return rc;
            e[j] = {};
        }
        std::copy(tmp.begin(), tmp.end(), out);
        return MATX_OK;
    });
}
matx_status_t matx_operator_materialize_z_i8(matx_linear_operator_z_t a, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!a || !out)
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_complex_d_t> tmp(product(a->rows, a->cols)), e(a->cols);
        for (matx_int_t j = 0; j < a->cols; j++) {
            e[j] = pack(decltype(val(matx_complex_d_t{}))(1));
            auto rc = a->apply(MATX_NO_TRANS, e.data(), tmp.data() + j * a->rows);
            if (rc != MATX_OK)
                return rc;
            e[j] = {};
        }
        std::copy(tmp.begin(), tmp.end(), out);
        return MATX_OK;
    });
}
matx_status_t matx_sparse_block_solve_d_i8(matx_coo_d_i8_t b, matx_coo_d_i8_t c,
                                           const matx_sparse_linsolve_t* ls,
                                           matx_factor_sparse_d_i8_t* factor_d,
                                           matx_factor_sparse_d_i8_t* factor_s, const double* rhs1,
                                           const double* rhs2, double* x, double* y)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(b) || !matrix_ok(c) || b->ncols != c->nrows || b->nrows != c->ncols || !rhs1 ||
            !rhs2 || !x || !y || x == y)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = b->nrows, n = b->ncols;
        std::vector<double> u(m), v(n), p(m), q(n);
        auto rc = solve(ls, factor_d, MATX_NO_TRANS, n, rhs2, q.data());
        if (rc != MATX_OK)
            return rc;
        mv(b, MATX_NO_TRANS, q.data(), u.data());
        for (matx_int_t i = 0; i < m; i++)
            u[i] = pack(val(rhs1[i]) - val(u[i]));
        rc = solve(ls, factor_s, MATX_NO_TRANS, m, u.data(), p.data());
        if (rc != MATX_OK)
            return rc;
        mv(c, MATX_NO_TRANS, p.data(), v.data());
        for (matx_int_t i = 0; i < n; i++)
            v[i] = pack(val(rhs2[i]) - val(v[i]));
        rc = solve(ls, factor_d, MATX_NO_TRANS, n, v.data(), q.data());
        if (rc != MATX_OK)
            return rc;
        std::copy(p.begin(), p.end(), x);
        std::copy(q.begin(), q.end(), y);
        return MATX_OK;
    });
}
matx_status_t matx_sparse_block_solve_z_i8(matx_coo_z_i8_t b, matx_coo_z_i8_t c,
                                           const matx_sparse_linsolve_t* ls,
                                           matx_factor_sparse_z_i8_t* factor_d,
                                           matx_factor_sparse_z_i8_t* factor_s, const matx_complex_d_t* rhs1,
                                           const matx_complex_d_t* rhs2, matx_complex_d_t* x,
                                           matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(b) || !matrix_ok(c) || b->ncols != c->nrows || b->nrows != c->ncols || !rhs1 ||
            !rhs2 || !x || !y || x == y)
            return MATX_ERR_INVALID_ARG;
        matx_int_t m = b->nrows, n = b->ncols;
        std::vector<matx_complex_d_t> u(m), v(n), p(m), q(n);
        auto rc = solve(ls, factor_d, MATX_NO_TRANS, n, rhs2, q.data());
        if (rc != MATX_OK)
            return rc;
        mv(b, MATX_NO_TRANS, q.data(), u.data());
        for (matx_int_t i = 0; i < m; i++)
            u[i] = pack(val(rhs1[i]) - val(u[i]));
        rc = solve(ls, factor_s, MATX_NO_TRANS, m, u.data(), p.data());
        if (rc != MATX_OK)
            return rc;
        mv(c, MATX_NO_TRANS, p.data(), v.data());
        for (matx_int_t i = 0; i < n; i++)
            v[i] = pack(val(rhs2[i]) - val(v[i]));
        rc = solve(ls, factor_d, MATX_NO_TRANS, n, v.data(), q.data());
        if (rc != MATX_OK)
            return rc;
        std::copy(p.begin(), p.end(), x);
        std::copy(q.begin(), q.end(), y);
        return MATX_OK;
    });
}
