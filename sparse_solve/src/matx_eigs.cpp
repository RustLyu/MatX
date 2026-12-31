#include "matx/matx_eigs.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_operator_internal.hpp"
#include "matx/matx_dense_solve.h"
#include <random>
#include <numeric>
#include <map>
namespace
{
using Vec = std::vector<Z>;
using Basis = std::vector<Vec>;
using Options = matx_eigs_options_t;
using Result = matx_eigs_result_t;
using Action = std::function<matx_status_t(const Vec&, Vec&)>;
bool finite(Z z)
{
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}
double norm(const Vec& x)
{
    double r = 0;
    for (auto z : x)
        r = std::hypot(r, std::abs(z));
    return r;
}
Z dot(const Vec& x, const Vec& y)
{
    Z r{};
    for (size_t i = 0; i < x.size(); i++)
        r += adj(x[i]) * y[i];
    return r;
}
bool extend(Basis& q, Vec v)
{
    double initial = norm(v);
    if (!initial || !std::isfinite(initial))
        return false;
    // Reorthogonalize to keep nearly dependent Krylov vectors out of the basis.
    for (int pass = 0; pass < 2; pass++)
        for (auto& u : q) {
            Z d = dot(u, v);
            for (size_t i = 0; i < v.size(); i++)
                v[i] -= d * u[i];
        }
    double r = norm(v);
    if (!(r > initial * 64 * std::numeric_limits<double>::epsilon()))
        return false;
    for (auto& z : v)
        z /= r;
    q.emplace_back(std::move(v));
    return true;
}
double key(Z z, const Options& o)
{
    switch (o.which) {
    case MATX_EIG_LM:
        return -std::abs(z);
    case MATX_EIG_SM:
        return std::abs(z);
    case MATX_EIG_LR:
        return -z.real();
    case MATX_EIG_SR:
        return z.real();
    case MATX_EIG_LI:
        return -z.imag();
    case MATX_EIG_SI:
        return z.imag();
    default:
        return std::abs(z - val(o.shift));
    }
}
struct Projection {
    matx_alloc_t alloc = matx_alloc_default();
    matx_dense_z_t vectors = nullptr;
    ~Projection()
    {
        if (vectors)
            matx_dense_z_destroy(&alloc, vectors);
    }
    matx_status_t solve(const Basis& q, const Basis& aq, std::vector<C>& w)
    {
        I m = I(q.size());
        std::vector<C> h(product(m, m));
        for (I j = 0; j < m; j++)
            for (I i = 0; i < m; i++)
                h[j * m + i] = pack(dot(q[i], aq[j]));
        matx_dense_z_i8_opaque_t a{};
        a.data = h.data();
        a.nrows = a.ncols = a.stride = m;
        a.layout = MATX_COL_MAJOR;
        a.alloc = alloc;
        matx_vec_z_i8_opaque_t values{};
        values.data = w.data();
        values.n = m;
        values.stride = 1;
        values.alloc = alloc;
        auto dense = matx_dense_linsolve_default(alloc);
        return matx_geev_z(&dense, &a, &values, &vectors, nullptr);
    }
    Vec lift(const Basis& q, I j)
    {
        Vec v(q.front().size());
        for (I k = 0; k < I(q.size()); k++) {
            auto z = val(vectors->data[j * vectors->stride + k]);
            for (size_t i = 0; i < v.size(); i++)
                v[i] += q[k][i] * z;
        }
        return v;
    }
};
bool valid(I n, const Options* o, C* w, double* res, Result* info)
{
    if (info)
        *info = {};
    return n > 0 && o && w && res && info && o->k > 0 && o->k <= n && o->subspace >= o->k &&
           o->subspace <= n && (o->subspace == n || o->subspace > o->k) && o->max_restarts >= 0 &&
           o->max_restarts < MATX_INT_MAX && o->tolerance > 0 && std::isfinite(o->tolerance) &&
           o->which >= MATX_EIG_LM && o->which <= MATX_EIG_TARGET && finite(val(o->shift)) &&
           o->subspace <= MATX_INT_MAX / (o->max_restarts + 1);
}
matx_status_t iterate(I n, const Options& o, const Action& action, const Action& a, const Action& b, C* w,
                      C* x, double* res, Result& info, double a_scale = 0)
{
    I m = o.subspace;
    product(n, o.k);
    product(m, m);
    std::mt19937_64 gen(87);
    std::normal_distribution<double> random;
    Basis q;
    auto seed = [&]() {
        Vec v(n);
        for (auto& z : v)
            z = {random(gen), random(gen)};
        return extend(q, std::move(v));
    };
    if (!seed())
        return MATX_ERR_INTERNAL;
    for (I restart = 0; restart <= o.max_restarts; restart++) {
        info.restarts = restart;
        info.converged = 0;
        Basis aq;
        aq.reserve(m);
        for (I j = 0; j < m; j++) {
            Vec y(n);
            auto rc = action(q[j], y);
            info.applications++;
            if (rc != MATX_OK)
                return rc;
            if (!std::all_of(y.begin(), y.end(), finite))
                return MATX_ERR_INTERNAL;
            if (I(q.size()) < m && !extend(q, y) && !seed())
                return MATX_ERR_INTERNAL;
            aq.emplace_back(std::move(y));
        }
        // A relative residual based only on ||Av|| degenerates for zero modes.
        // With no explicit A, use the largest action on the orthonormal basis.
        if (&action == &a)
            for (const auto& y : aq)
                a_scale = std::max(a_scale, norm(y));
        Projection projected;
        std::vector<C> theta(m);
        auto rc = projected.solve(q, aq, theta);
        if (rc != MATX_OK)
            return rc;
        // Shift-invert maps infinite eigenvalues of a singular pencil to zero.
        double scale = 0;
        for (C z : theta)
            scale = std::max(scale, std::abs(val(z)));
        std::vector<std::pair<double, I>> order;
        Vec lambda(m);
        for (I j = 0; j < m; j++) {
            Z z = val(theta[j]);
            if (o.left)
                z = adj(z);
            if (o.which == MATX_EIG_TARGET) {
                if (std::abs(z) <= 64 * std::numeric_limits<double>::epsilon() * scale)
                    continue;
                z = val(o.shift) + 1.0 / z;
            }
            if (finite(z)) {
                lambda[j] = z;
                order.emplace_back(key(z, o), j);
            }
        }
        std::sort(order.begin(), order.end());
        Basis keep;
        I retained = std::min<I>(I(order.size()), o.k + (m - o.k) / 2);
        for (I k = 0; k < retained; k++) {
            I j = order[k].second;
            Vec v = projected.lift(q, j);
            if (k < o.k) {
                Vec av(n), bv(n);
                rc = a(v, av);
                if (rc != MATX_OK)
                    return rc;
                rc = b(v, bv);
                if (rc != MATX_OK)
                    return rc;
                Z z = o.left ? adj(lambda[j]) : lambda[j];
                // Use the action on this Ritz vector. A bounded absolute floor
                // handles numerical zero modes without masking error by a remote large eigenvalue.
                double denom = std::max(std::min(1., a_scale), norm(av) + std::abs(z) * norm(bv));
                if (!std::isfinite(denom))
                    return MATX_ERR_INTERNAL;
                for (I i = 0; i < n; i++)
                    av[i] -= z * bv[i];
                double err = norm(av);
                if (denom > 0)
                    err /= denom;
                if (std::isfinite(err) && err <= o.tolerance) {
                    I p = info.converged++;
                    res[p] = err;
                    w[p] = pack(lambda[j]);
                    if (x)
                        for (I i = 0; i < n; i++)
                            x[p * n + i] = pack(v[i]);
                }
            }
            if (m < n)
                extend(keep, std::move(v));
        }
        if (info.converged == o.k)
            return MATX_OK;
        if (m == n)
            break;
        // Thick restart with the selected Ritz space and a new Krylov expansion.
        q.swap(keep);
        if (q.empty() && !seed())
            return MATX_ERR_INTERNAL;
    }
    return MATX_ERR_INTERNAL;
}
matx_status_t identity(const Vec& x, Vec& y)
{
    y = x;
    return MATX_OK;
}
template <class O> matx_status_t operator_eigs(O op, const Options* o, C* w, C* x, double* res, Result* info)
{
    if (info)
        *info = {};
    if (!op || op->rows != op->cols || !valid(op->rows, o, w, res, info))
        return MATX_ERR_INVALID_ARG;
    if (o->which == MATX_EIG_TARGET)
        return MATX_ERR_NOT_SUPPORTED;
    I n = op->rows;
    Action a = [=](const Vec& v, Vec& y) {
        auto tr = o->left ? MATX_CONJ_TRANS : MATX_NO_TRANS;
        if constexpr (std::is_same_v<O, matx_linear_operator_d_t>) {
            std::vector<double> u(n), t(n);
            for (I i = 0; i < n; i++)
                u[i] = v[i].real();
            auto rc = op->apply(tr, u.data(), t.data());
            if (rc != MATX_OK)
                return rc;
            for (I i = 0; i < n; i++) {
                y[i] = t[i];
                u[i] = v[i].imag();
            }
            rc = op->apply(tr, u.data(), t.data());
            if (rc != MATX_OK)
                return rc;
            for (I i = 0; i < n; i++)
                y[i].imag(t[i]);
        } else {
            std::vector<C> u(n), t(n);
            for (I i = 0; i < n; i++)
                u[i] = pack(v[i]);
            auto rc = op->apply(tr, u.data(), t.data());
            if (rc != MATX_OK)
                return rc;
            for (I i = 0; i < n; i++)
                y[i] = val(t[i]);
        }
        return MATX_OK;
    };
    return iterate(n, *o, a, a, identity, w, x, res, *info);
}
template <class A> Action multiply(A a, bool left)
{
    if (!a)
        return identity;
    return [=](const Vec& v, Vec& y) {
        std::fill(y.begin(), y.end(), Z{});
        for (I k = 0; k < a->nnz; k++) {
            I i = a->rows[k], j = a->columns[k];
            Z z = val(a->values[k]);
            if (left)
                y[j] += adj(z) * v[i];
            else
                y[i] += z * v[j];
        }
        return MATX_OK;
    };
}
struct Inverse {
    const matx_sparse_linsolve_t* ls;
    matx_coo_z_t matrix = nullptr;
    matx_factor_sparse_z_t factor{};
    ~Inverse()
    {
        if (factor.reserved)
            matx_factor_csc_z_destroy(ls, &factor);
        if (matrix)
            matx_coo_sparse_z_destroy(&ls->alloc, matrix);
    }
    template <class A> matx_status_t factorize(A a, A b, const Options& o)
    {
        I n = a->nrows;
        std::map<std::pair<I, I>, Z> data;
        auto add = [&](A t, Z s) {
            if (!t) {
                for (I i = 0; i < n; i++)
                    data[{i, i}] += s;
                return;
            }
            for (I k = 0; k < t->nnz; k++) {
                I i = t->rows[k], j = t->columns[k];
                Z z = s * val(t->values[k]);
                if (o.left)
                    data[{j, i}] += adj(z);
                else
                    data[{i, j}] += z;
            }
        };
        if (o.which == MATX_EIG_TARGET) {
            add(a, 1);
            add(b, -val(o.shift));
        } else
            add(b, 1);
        if (data.empty() || data.size() > MATX_INT_MAX)
            return MATX_ERR_INVALID_ARG;
        auto rc =
            matx_coo_sparse_z_create(&ls->alloc, &matrix, n, n, I(data.size()), nullptr, nullptr, nullptr);
        if (rc != MATX_OK)
            return rc;
        I k = 0;
        for (auto& [p, v] : data) {
            matrix->rows[k] = p.first;
            matrix->columns[k] = p.second;
            matrix->values[k++] = pack(v);
        }
        return matx_factor_csc_z(ls, matrix, &factor);
    }
    matx_status_t solve(Vec& y)
    {
        I n = matrix->nrows;
        std::vector<C> u(n), t(n);
        for (I i = 0; i < n; i++)
            u[i] = pack(y[i]);
        auto rc = matx_solve_csc_z_factor_mrhs(ls, &factor, MATX_NO_TRANS, n, 1, u.data(), t.data());
        if (rc == MATX_OK)
            for (I i = 0; i < n; i++)
                y[i] = val(t[i]);
        return rc;
    }
};
template <class A>
matx_status_t sparse_eigs(const matx_sparse_linsolve_t* ls, A a, A b, const Options* o, C* w, C* x,
                          double* res, Result* info)
{
    if (info)
        *info = {};
    if (!matrix_ok(a) || a->nrows != a->ncols ||
        (b && (!matrix_ok(b) || b->nrows != a->nrows || b->ncols != a->ncols)) ||
        !valid(a->nrows, o, w, res, info))
        return MATX_ERR_INVALID_ARG;
    auto av = multiply(a, o->left), bv = multiply(b, o->left);
    if (!b && o->which != MATX_EIG_TARGET)
        return iterate(a->nrows, *o, av, av, bv, w, x, res, *info);
    if (!ls)
        return MATX_ERR_INVALID_ARG;
    Inverse inv{ls};
    auto rc = inv.factorize(a, b, *o);
    if (rc != MATX_OK)
        return rc;
    Action action = [&](const Vec& v, Vec& y) {
        auto status = (o->which == MATX_EIG_TARGET ? bv : av)(v, y);
        return status == MATX_OK ? inv.solve(y) : status;
    };
    double scale = 0;
    for (I k = 0; k < a->nnz; ++k)
        scale = std::max(scale, std::abs(val(a->values[k])));
    return iterate(a->nrows, *o, action, av, bv, w, x, res, *info, scale);
}
} // namespace

matx_status_t matx_eigs_d_i8(const matx_sparse_linsolve_t* ls, matx_coo_d_i8_t a, matx_coo_d_i8_t b,
                             const matx_eigs_options_t* options, matx_complex_d_t* eigenvalues,
                             matx_complex_d_t* eigenvectors, double* residuals, matx_eigs_result_t* result)
{
    return guarded([&]() -> matx_status_t {
        return sparse_eigs(ls, a, b, options, eigenvalues, eigenvectors, residuals, result);
    });
}
matx_status_t matx_eigs_z_i8(const matx_sparse_linsolve_t* ls, matx_coo_z_i8_t a, matx_coo_z_i8_t b,
                             const matx_eigs_options_t* options, matx_complex_d_t* eigenvalues,
                             matx_complex_d_t* eigenvectors, double* residuals, matx_eigs_result_t* result)
{
    return guarded([&]() -> matx_status_t {
        return sparse_eigs(ls, a, b, options, eigenvalues, eigenvectors, residuals, result);
    });
}
matx_status_t matx_operator_eigs_d_i8(matx_linear_operator_d_t a, const matx_eigs_options_t* options,
                                      matx_complex_d_t* eigenvalues, matx_complex_d_t* eigenvectors,
                                      double* residuals, matx_eigs_result_t* result)
{
    return guarded([&]() -> matx_status_t {
        return operator_eigs(a, options, eigenvalues, eigenvectors, residuals, result);
    });
}
matx_status_t matx_operator_eigs_z_i8(matx_linear_operator_z_t a, const matx_eigs_options_t* options,
                                      matx_complex_d_t* eigenvalues, matx_complex_d_t* eigenvectors,
                                      double* residuals, matx_eigs_result_t* result)
{
    return guarded([&]() -> matx_status_t {
        return operator_eigs(a, options, eigenvalues, eigenvectors, residuals, result);
    });
}
