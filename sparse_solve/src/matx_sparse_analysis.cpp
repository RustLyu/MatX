#include "matx/matx_sparse_analysis.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_correction.hpp"
#include "matx_operator_internal.hpp"
#include "matx_ss_index.h"
#include <numeric>
#include <queue>
#include <map>
#include <set>
#if MATX_HAVE_SUITESPARSE
#include <amd.h>
#include <colamd.h>
#endif
#if MATX_HAVE_CXSPARSE
#define NCOMPLEX
#include <cs.h>
#endif
namespace
{
using P = matx_pattern_view_t;
using Graph = std::vector<std::vector<I>>;
bool valid(P p)
{
    return p.rows > 0 && p.cols > 0 && p.rows < MATX_INT_MAX && p.cols < MATX_INT_MAX &&
           indices(p.nnz, p.row, p.rows) && indices(p.nnz, p.col, p.cols);
}
Graph graph(P p, bool undirected, bool reverse = false)
{
    Graph g(reverse ? p.cols : p.rows);
    for (I k = 0; k < p.nnz; k++) {
        I i = p.row[k], j = p.col[k];
        if (reverse)
            std::swap(i, j);
        g[i].push_back(j);
        if (undirected && i != j)
            g[j].push_back(i);
    }
    for (auto& row : g) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    return g;
}
matx_status_t components(P p, I* labels, I* count, bool strong)
{
    if (!valid(p) || p.rows != p.cols || !labels || !count)
        return MATX_ERR_INVALID_ARG;
    auto g = graph(p, !strong);
    std::vector<I> order, seen(p.rows), stack;
    std::vector<size_t> next(p.rows);
    // Iterative postorder avoids recursion on long radial networks.
    for (I v = 0; v < p.rows; v++) {
        if (seen[v])
            continue;
        stack.push_back(v);
        seen[v] = 1;
        while (!stack.empty()) {
            I i = stack.back();
            auto& k = next[i];
            if (k == g[i].size()) {
                order.push_back(i);
                stack.pop_back();
                continue;
            }
            I j = g[i][k++];
            if (!seen[j]) {
                seen[j] = 1;
                stack.push_back(j);
            }
        }
    }
    if (strong)
        g = graph(p, false, true);
    std::fill_n(labels, p.rows, -1);
    I nb = 0;
    while (!order.empty()) {
        I v = order.back();
        order.pop_back();
        if (labels[v] >= 0)
            continue;
        labels[v] = nb;
        stack.push_back(v);
        while (!stack.empty()) {
            I i = stack.back();
            stack.pop_back();
            for (I j : g[i])
                if (labels[j] < 0) {
                    labels[j] = nb;
                    stack.push_back(j);
                }
        }
        ++nb;
    }
    *count = nb;
    return MATX_OK;
}
struct Pattern {
    std::vector<I> ptr{0}, idx;
    Pattern(P p)
    {
        for (auto& c : graph(p, false, true)) {
            idx.insert(idx.end(), c.begin(), c.end());
            ptr.push_back(I(idx.size()));
        }
        if (idx.empty())
            idx.push_back(0);
    }
#if MATX_HAVE_CXSPARSE
    MATX_CS_D() view(P p)
    {
        MATX_CS_D() a{};
        a.nz = -1;
        a.nzmax = I(idx.size());
        a.p = ptr.data();
        a.i = idx.data();
        a.m = p.rows;
        a.n = p.cols;
        return a;
    }
#endif
};
matx_status_t ordering(P p, matx_graph_order_t method, I* out)
{
    if (!valid(p) || !out || (method != MATX_GRAPH_COLAMD && p.rows != p.cols))
        return MATX_ERR_INVALID_ARG;
    if (method == MATX_GRAPH_RCM) {
        auto g = graph(p, true);
        std::vector<I> vertices(p.rows);
        std::iota(vertices.begin(), vertices.end(), 0);
        auto cmp = [&](I i, I j) { return g[i].size() != g[j].size() ? g[i].size() < g[j].size() : i < j; };
        std::sort(vertices.begin(), vertices.end(), cmp);
        for (auto& r : g)
            std::sort(r.begin(), r.end(), cmp);
        std::vector<bool> seen(p.rows);
        I k = p.rows;
        for (I start : vertices)
            if (!seen[start]) {
                std::queue<I> todo;
                todo.push(start);
                seen[start] = true;
                while (!todo.empty()) {
                    I v = todo.front();
                    todo.pop();
                    out[--k] = v;
                    for (I j : g[v])
                        if (!seen[j]) {
                            todo.push(j);
                            seen[j] = true;
                        }
                }
            }
        return MATX_OK;
    }
    if (method != MATX_GRAPH_AMD && method != MATX_GRAPH_COLAMD)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_SUITESPARSE
    Pattern pattern(p);
#if MATX_INTEGER_SIZE == 32
    auto amd_fn = amd_order;
    auto colamd_fn = colamd;
    auto recommended = colamd_recommended;
#else
    auto amd_fn = amd_l_order;
    auto colamd_fn = colamd_l;
    auto recommended = colamd_l_recommended;
#endif
    if (method == MATX_GRAPH_AMD)
        return amd_fn(p.cols, pattern.ptr.data(), pattern.idx.data(), out, nullptr, nullptr) >= 0
                   ? MATX_OK
                   : MATX_ERR_INTERNAL;
    auto len = recommended(pattern.ptr.back(), p.rows, p.cols);
    if (!len || len > MATX_INT_MAX)
        return MATX_ERR_INVALID_ARG;
    pattern.idx.resize(len);
    I stats[COLAMD_STATS]{};
    if (!colamd_fn(p.rows, p.cols, I(len), pattern.idx.data(), pattern.ptr.data(), nullptr, stats))
        return MATX_ERR_INTERNAL;
    std::copy_n(pattern.ptr.begin(), p.cols, out);
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t matching(P p, I* rows, I* cols, I* rank)
{
    if (!valid(p) || !rank || p.rows > MATX_INT_MAX - p.cols)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_CXSPARSE
    Pattern pat(p);
    auto a = pat.view(p);
    I* match = MATX_CS_D(_maxtrans)(&a, 0);
    if (!match)
        return MATX_ERR_OUT_OF_MEMORY;
    *rank = I(std::count_if(match, match + p.rows, [](I j) { return j >= 0; }));
    if (rows)
        std::copy_n(match, p.rows, rows);
    if (cols)
        std::copy_n(match + p.rows, p.cols, cols);
    MATX_CS_D(_free)(match);
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t dm(P p, I* rows, I* cols, I* rb, I* cb, I* nb)
{
    if (!valid(p) || !rows || !cols || !rb || !cb || !nb || p.rows > MATX_INT_MAX - p.cols)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_CXSPARSE
    Pattern pat(p);
    auto a = pat.view(p);
    auto d = MATX_CS_D(_dmperm)(&a, 0);
    if (!d)
        return MATX_ERR_OUT_OF_MEMORY;
    *nb = d->nb;
    std::copy_n(d->p, p.rows, rows);
    std::copy_n(d->q, p.cols, cols);
    std::copy_n(d->r, d->nb + 1, rb);
    std::copy_n(d->s, d->nb + 1, cb);
    MATX_CS_D(_dfree)(d);
    return MATX_OK;
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
template <class F, class S>
matx_status_t solve(const matx_sparse_linsolve_t* ls, F f, I n, I nrhs, const S* b, S* x)
{
    if constexpr (std::is_same_v<S, double>)
        return matx_solve_csc_d_factor_mrhs(ls, f, MATX_NO_TRANS, n, nrhs, b, x);
    else
        return matx_solve_csc_z_factor_mrhs(ls, f, MATX_NO_TRANS, n, nrhs, b, x);
}
template <class F, class S>
matx_status_t selected(const matx_sparse_linsolve_t* ls, F f, I n, I count, const I* rows, const I* cols,
                       S* out)
{
    if (!ls || !f || n <= 0 || count <= 0 || !out || !indices(count, rows, n) || !indices(count, cols, n))
        return MATX_ERR_INVALID_ARG;
    std::map<I, std::vector<I>> groups;
    for (I k = 0; k < count; k++)
        groups[cols[k]].push_back(k);
    std::vector<S> e(n), x(n), result(count);
    for (auto& [j, entries] : groups) {
        e[j] = pack(decltype(val(S{}))(1));
        auto rc = solve(ls, f, n, 1, e.data(), x.data());
        if (rc != MATX_OK)
            return rc;
        for (I k : entries)
            result[k] = x[rows[k]];
        e[j] = {};
    }
    std::copy(result.begin(), result.end(), out);
    return MATX_OK;
}
template <class F, class S>
matx_status_t columns(const matx_sparse_linsolve_t* ls, F f, I n, I count, const I* cols, S* out)
{
    if (!ls || !f || n <= 0 || count <= 0 || !out || !indices(count, cols, n))
        return MATX_ERR_INVALID_ARG;
    std::vector<S> rhs(product(n, count));
    for (I j = 0; j < count; j++)
        rhs[j * n + cols[j]] = pack(decltype(val(S{}))(1));
    return solve(ls, f, n, count, rhs.data(), out);
}
template <class F, class S>
matx_status_t woodbury(const matx_sparse_linsolve_t* ls, F f, I n, I k, const S* u, const S* v, S alpha,
                       const S* rhs, S* out)
{
    if (!ls || !f || n <= 0 || k <= 0 || k >= MATX_INT_MAX || !u || !v || !rhs || !out)
        return MATX_ERR_INVALID_ARG;
    using T = decltype(val(alpha));
    std::vector<S> input(product(n, k + 1)), z(input.size());
    std::copy_n(rhs, n, input.begin());
    std::copy_n(u, n * k, input.begin() + n);
    auto rc = solve(ls, f, n, k + 1, input.data(), z.data());
    if (rc != MATX_OK)
        return rc;
    std::vector<T> h(product(k, k)), b(k);
    for (I j = 0; j <= k; j++)
        for (I i = 0; i < k; i++) {
            T sum{};
            for (I r = 0; r < n; r++)
                sum += adj(val(v[i * n + r])) * val(z[j * n + r]);
            sum *= val(alpha);
            if (!j)
                b[i] = sum;
            else
                h[(j - 1) * k + i] = sum + T(i == j - 1);
        }
    CorrectionLU<T> lu;
    if (!lu.factor(k, std::move(h)) || !lu.solve(b))
        return MATX_ERR_INTERNAL;
    for (I i = 0; i < n; i++) {
        T t = val(z[i]);
        for (I j = 0; j < k; j++)
            t -= val(z[(j + 1) * n + i]) * b[j];
        if (!std::isfinite(std::abs(t)))
            return MATX_ERR_INTERNAL;
        z[i] = pack(t);
    }
    // Refine the coupled equations x + Z b = A^-1 rhs, b = alpha V^H x.
    // Updating x directly retains small corrections lost in the first subtraction.
    std::vector<T> defect(k);
    for (int pass = 0; pass < 4; ++pass) {
        bool accurate = true;
        for (I j = 0; j < k; ++j) {
            T dot{};
            double bound = std::abs(b[j]);
            for (I i = 0; i < n; ++i) {
                T term = adj(val(v[j * n + i])) * val(z[i]);
                dot += term;
                bound += std::abs(val(alpha)) * std::abs(term);
            }
            defect[j] = val(alpha) * dot - b[j];
            if (!std::isfinite(bound) || !std::isfinite(std::abs(defect[j])))
                return MATX_ERR_INTERNAL;
            if (std::abs(defect[j]) > 64 * std::numeric_limits<double>::epsilon() * bound)
                accurate = false;
        }
        if (accurate)
            break;
        if (pass == 3 || !lu.solve(defect))
            return MATX_ERR_INTERNAL;
        for (I j = 0; j < k; ++j) {
            b[j] += defect[j];
            for (I i = 0; i < n; ++i)
                z[i] = pack(val(z[i]) - val(z[(j + 1) * n + i]) * defect[j]);
        }
    }
    std::copy_n(z.begin(), n, out);
    return MATX_OK;
}
template <class A, class S> void multiply(A a, const S* x, S* y)
{
    std::fill_n(y, a->nrows, S{});
    for (I k = 0; k < a->nnz; k++) {
        auto& t = y[a->rows[k]];
        t = pack(val(t) + val(a->values[k]) * val(x[a->columns[k]]));
    }
}
template <class A> auto entries(A a)
{
    std::map<std::pair<I, I>, decltype(val(a->values[0]))> t;
    for (I k = 0; k < a->nnz; k++)
        t[{a->rows[k], a->columns[k]}] += val(a->values[k]);
    return t;
}
template <class A, class S> matx_status_t residual_impl(A a, const S* x, const S* b, S* out, double* error)
{
    if (!matrix_ok(a) || !x || !b || !out || !error)
        return MATX_ERR_INVALID_ARG;
    std::vector<S> r(b, b + a->nrows);
    std::vector<double> scale(a->nrows);
    for (auto& [p, v] : entries(a)) {
        auto [i, j] = p;
        auto z = v * val(x[j]);
        r[i] = pack(val(r[i]) - z);
        scale[i] += std::abs(z);
    }
    double err = 0;
    for (I i = 0; i < a->nrows; i++) {
        double d = scale[i] + std::abs(val(b[i])), num = std::abs(val(r[i]));
        if (!std::isfinite(d) || !std::isfinite(num))
            return MATX_ERR_INTERNAL;
        if (d)
            err = std::max(err, num / d);
    }
    *error = err;
    std::copy(r.begin(), r.end(), out);
    return MATX_OK;
}
template <class A> matx_status_t equilibrate(A a, double* rows, double* cols)
{
    if (!matrix_ok(a) || !rows || !cols || rows == cols)
        return MATX_ERR_INVALID_ARG;
    auto t = entries(a);
    std::vector<double> r(a->nrows), c(a->ncols);
    for (auto& [p, v] : t) {
        if (!std::isfinite(std::abs(v)))
            return MATX_ERR_INVALID_ARG;
        r[p.first] = std::max(r[p.first], std::abs(v));
    }
    // Split scaling across rows and columns when the reciprocal would overflow.
    auto reciprocal = [](double x) { return x ? 1. / std::max(x, std::numeric_limits<double>::min()) : 1.; };
    for (auto& x : r)
        x = reciprocal(x);
    for (auto& [p, v] : t)
        c[p.second] = std::max(c[p.second], r[p.first] * std::abs(v));
    for (auto& x : c)
        x = reciprocal(x);
    std::copy(r.begin(), r.end(), rows);
    std::copy(c.begin(), c.end(), cols);
    return MATX_OK;
}
template <class S> double magnitude(const std::vector<S>& v)
{
    double r = 0;
    for (auto x : v) {
        double a = std::abs(val(x));
        if (!std::isfinite(a))
            return INFINITY;
        r = std::max(r, a);
    }
    return r;
}
// Adaptive Taylor action. Reject steps with large internal growth or an unresolved tail.
template <class S, class Op>
matx_status_t action(I n, double time, const S* x, S* y, double tol, I limit, double bound, Op op)
{
    if (!x || !y || n <= 0 || !std::isfinite(time) || !(tol > 0 && tol < 1) || limit <= 0)
        return MATX_ERR_INVALID_ARG;
    std::vector<S> state(x, x + n), term(n), next(n), sum(n);
    if (!std::isfinite(magnitude(state)))
        return MATX_ERR_INVALID_ARG;
    double remaining = time, h = time;
    for (I step = 0; remaining != 0 && step < limit; step++) {
        double before = magnitude(state);
        if (!before) {
            remaining = 0;
            break;
        }
        term = sum = state;
        bool done = false;
        double previous = before;
        for (I j = 1; j <= 48; j++) {
            auto rc = op(term.data(), next.data());
            if (rc != MATX_OK)
                return rc;
            for (I i = 0; i < n; i++) {
                term[i] = pack(val(next[i]) * (h / j));
                sum[i] = pack(val(sum[i]) + val(term[i]));
            }
            double size = magnitude(term), s = magnitude(sum);
            if (!std::isfinite(s) || !std::isfinite(size) || size > before * 16)
                break;
            if (size == 0) {
                done = true;
                break;
            }
            // For a known induced norm the remaining series is bounded by
            // size * q/(1-q). Never infer this bound from two small terms.
            double q = std::abs(h) * bound / (j + 1);
            double budget = s * tol * std::abs(h / time);
            if (bound >= 0 && q < 1 && size * q <= budget * (1 - q)) {
                done = true;
                break;
            }
            // Matrix-free callbacks may not supply a norm. Use the entire
            // polynomial and require a decaying tail at its final degree.
            if (bound < 0 && j == 48 && size <= budget && size <= .5 * previous)
                done = true;
            previous = size;
        }
        if (!done) {
            h *= 0.5;
            if (h == 0)
                return MATX_ERR_INTERNAL;
            continue;
        }
        state.swap(sum);
        remaining -= h;
        if (std::abs(h) > std::abs(remaining))
            h = remaining;
    }
    if (remaining != 0)
        return MATX_ERR_INTERNAL;
    std::copy(state.begin(), state.end(), y);
    return MATX_OK;
}
} // namespace

matx_status_t matx_sparse_inverse_selected_d_i8(const matx_sparse_linsolve_t* ls,
                                                matx_factor_sparse_d_i8_t* f, matx_int_t n, matx_int_t count,
                                                const matx_int_t* rows, const matx_int_t* cols, double* out)
{
    return guarded([&]() -> matx_status_t { return selected(ls, f, n, count, rows, cols, out); });
}
matx_status_t matx_sparse_inverse_selected_z_i8(const matx_sparse_linsolve_t* ls,
                                                matx_factor_sparse_z_i8_t* f, matx_int_t n, matx_int_t count,
                                                const matx_int_t* rows, const matx_int_t* cols,
                                                matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return selected(ls, f, n, count, rows, cols, out); });
}
matx_status_t matx_sparse_inverse_diag_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                            matx_int_t n, double* out)
{
    return guarded([&]() -> matx_status_t {
        if (n <= 0 || !out)
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> p(n);
        std::iota(p.begin(), p.end(), 0);
        return selected(ls, f, n, n, p.data(), p.data(), out);
    });
}
matx_status_t matx_sparse_inverse_diag_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                            matx_int_t n, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (n <= 0 || !out)
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> p(n);
        std::iota(p.begin(), p.end(), 0);
        return selected(ls, f, n, n, p.data(), p.data(), out);
    });
}
matx_status_t matx_sparse_inverse_columns_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                               matx_int_t n, matx_int_t count, const matx_int_t* cols,
                                               double* out)
{
    return guarded([&]() -> matx_status_t { return columns(ls, f, n, count, cols, out); });
}
matx_status_t matx_sparse_inverse_columns_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                               matx_int_t n, matx_int_t count, const matx_int_t* cols,
                                               matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return columns(ls, f, n, count, cols, out); });
}
matx_status_t matx_solve_low_rank_update_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                              matx_int_t n, matx_int_t rank, const double* u, const double* v,
                                              double alpha, const double* rhs, double* out)
{
    return guarded([&]() -> matx_status_t { return woodbury(ls, f, n, rank, u, v, alpha, rhs, out); });
}
matx_status_t matx_solve_low_rank_update_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                              matx_int_t n, matx_int_t rank, const matx_complex_d_t* u,
                                              const matx_complex_d_t* v, matx_complex_d_t alpha,
                                              const matx_complex_d_t* rhs, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return woodbury(ls, f, n, rank, u, v, alpha, rhs, out); });
}
matx_status_t matx_solve_rank1_update_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                           matx_int_t n, const double* u, const double* v, double alpha,
                                           const double* rhs, double* out)
{
    return guarded([&]() -> matx_status_t { return woodbury(ls, f, n, 1, u, v, alpha, rhs, out); });
}
matx_status_t matx_solve_rank1_update_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                           matx_int_t n, const matx_complex_d_t* u, const matx_complex_d_t* v,
                                           matx_complex_d_t alpha, const matx_complex_d_t* rhs,
                                           matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return woodbury(ls, f, n, 1, u, v, alpha, rhs, out); });
}
matx_status_t matx_sparse_residual_d_i8(matx_coo_d_i8_t a, const double* x, const double* rhs,
                                        double* residual, double* backward_error)
{
    return guarded([&]() -> matx_status_t { return residual_impl(a, x, rhs, residual, backward_error); });
}
matx_status_t matx_sparse_residual_z_i8(matx_coo_z_i8_t a, const matx_complex_d_t* x,
                                        const matx_complex_d_t* rhs, matx_complex_d_t* residual,
                                        double* backward_error)
{
    return guarded([&]() -> matx_status_t { return residual_impl(a, x, rhs, residual, backward_error); });
}
matx_status_t matx_sparse_equilibrate_d_i8(matx_coo_d_i8_t a, double* rows, double* cols)
{
    return guarded([&]() -> matx_status_t { return equilibrate(a, rows, cols); });
}
matx_status_t matx_sparse_equilibrate_z_i8(matx_coo_z_i8_t a, double* rows, double* cols)
{
    return guarded([&]() -> matx_status_t { return equilibrate(a, rows, cols); });
}
matx_status_t matx_connected_components_i8(matx_pattern_view_t p, matx_int_t* labels, matx_int_t* count)
{
    return guarded([&]() -> matx_status_t { return components(p, labels, count, false); });
}
matx_status_t matx_strongly_connected_components_i8(matx_pattern_view_t p, matx_int_t* labels,
                                                    matx_int_t* count)
{
    return guarded([&]() -> matx_status_t { return components(p, labels, count, true); });
}
matx_status_t matx_sparse_order_i8(matx_pattern_view_t p, matx_graph_order_t order, matx_int_t* perm)
{
    return guarded([&]() -> matx_status_t { return ordering(p, order, perm); });
}
matx_status_t matx_sparse_maximum_matching_i8(matx_pattern_view_t p, matx_int_t* row_to_col,
                                              matx_int_t* col_to_row, matx_int_t* rank)
{
    return guarded([&]() -> matx_status_t {
        if (!row_to_col || !col_to_row)
            return MATX_ERR_INVALID_ARG;
        return matching(p, row_to_col, col_to_row, rank);
    });
}
matx_status_t matx_sparse_structural_rank_i8(matx_pattern_view_t p, matx_int_t* rank)
{
    return guarded([&]() -> matx_status_t { return matching(p, nullptr, nullptr, rank); });
}
matx_status_t matx_sparse_dmperm_i8(matx_pattern_view_t p, matx_int_t* rows, matx_int_t* cols,
                                    matx_int_t* row_blocks, matx_int_t* col_blocks, matx_int_t* nb)
{
    return guarded([&]() -> matx_status_t { return dm(p, rows, cols, row_blocks, col_blocks, nb); });
}
matx_status_t matx_sparse_btf_i8(matx_pattern_view_t p, matx_int_t* rows, matx_int_t* cols,
                                 matx_int_t* blocks, matx_int_t* nb)
{
    return guarded([&]() -> matx_status_t {
        if (p.rows != p.cols || !valid(p))
            return MATX_ERR_INVALID_ARG;
        matx_int_t rank = 0;
        auto st = matching(p, nullptr, nullptr, &rank);
        if (st != MATX_OK)
            return st;
        if (rank != p.rows)
            return MATX_ERR_INVALID_ARG;
        std::vector<matx_int_t> work(size_t(p.cols) + 3);
        return dm(p, rows, cols, blocks, work.data(), nb);
    });
}
matx_status_t matx_operator_expm_multiply_d_i8(matx_linear_operator_d_t op, double time, const double* x,
                                               double* y, double tolerance, matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t {
        if (!op || op->rows != op->cols)
            return MATX_ERR_INVALID_ARG;
        return action(op->rows, time, x, y, tolerance, max_steps,
                      op->infinity_bound ? op->infinity_bound() : -1.,
                      [&](const double* u, double* v) { return op->apply(MATX_NO_TRANS, u, v); });
    });
}
matx_status_t matx_operator_expm_multiply_z_i8(matx_linear_operator_z_t op, double time,
                                               const matx_complex_d_t* x, matx_complex_d_t* y,
                                               double tolerance, matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t {
        if (!op || op->rows != op->cols)
            return MATX_ERR_INVALID_ARG;
        return action(
            op->rows, time, x, y, tolerance, max_steps, op->infinity_bound ? op->infinity_bound() : -1.,
            [&](const matx_complex_d_t* u, matx_complex_d_t* v) { return op->apply(MATX_NO_TRANS, u, v); });
    });
}
matx_status_t matx_sparse_expm_multiply_d_i8(matx_coo_d_i8_t a, double time, const double* x, double* y,
                                             double tolerance, matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a) || a->nrows != a->ncols)
            return MATX_ERR_INVALID_ARG;
        return action(a->nrows, time, x, y, tolerance, max_steps, coo_infinity_bound(a),
                      [&](const double* u, double* v) {
                          multiply(a, u, v);
                          return MATX_OK;
                      });
    });
}
matx_status_t matx_sparse_expm_multiply_z_i8(matx_coo_z_i8_t a, double time, const matx_complex_d_t* x,
                                             matx_complex_d_t* y, double tolerance, matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(a) || a->nrows != a->ncols)
            return MATX_ERR_INVALID_ARG;
        return action(a->nrows, time, x, y, tolerance, max_steps, coo_infinity_bound(a),
                      [&](const matx_complex_d_t* u, matx_complex_d_t* v) {
                          multiply(a, u, v);
                          return MATX_OK;
                      });
    });
}
