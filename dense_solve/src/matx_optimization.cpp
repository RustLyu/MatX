#include "matx/matx_optimization.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_lapack_cpp.hpp"
#include <numeric>
namespace
{
using Vec = std::vector<double>;
constexpr int cm = LAPACK_COL_MAJOR;
bool good(const Vec& v)
{
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}
double dot(const Vec& x, const Vec& y)
{
    return std::inner_product(x.begin(), x.end(), y.begin(), 0.);
}
matx_status_t weighted(I m, I n, const double* a, const double* b, const double* weights, double* x, I* rank)
{
    if (m < 1 || n < 1 || !a || !b || !x || !rank)
        return MATX_ERR_INVALID_ARG;
    Vec j(a, a + product(m, n)), rhs(std::max(m, n)), s(std::min(m, n));
    for (I i = 0; i < m; i++) {
        double w = weights ? weights[i] : 1.;
        if (w < 0 || !std::isfinite(w))
            return MATX_ERR_INVALID_ARG;
        w = std::sqrt(w);
        rhs[i] = w * b[i];
        for (I k = 0; k < n; k++)
            j[k * m + i] *= w;
    }
    if (!good(j) || !good(rhs))
        return MATX_ERR_INVALID_ARG;
    lapack_int r;
    if (LAPACKE_dgelsd(cm, m, n, 1, j.data(), m, rhs.data(), std::max(m, n), s.data(), -1, &r) || !good(rhs))
        return MATX_ERR_INTERNAL;
    *rank = r;
    std::copy_n(rhs.begin(), n, x);
    return MATX_OK;
}
matx_status_t constrained(I m, I n, I p, const double* a, const double* b, const double* c, const double* d,
                          double* x)
{
    if (m <= 0 || n <= 0 || p <= 0 || p > n || n - p > m || !a || !b || !c || !d || !x)
        return MATX_ERR_INVALID_ARG;
    Vec j(a, a + product(m, n)), rhs(b, b + m), constraint(c, c + product(p, n)), target(d, d + p), result(n);
    if (!good(j) || !good(rhs) || !good(constraint) || !good(target))
        return MATX_ERR_INVALID_ARG;
    if (LAPACKE_dgglse(cm, m, n, p, j.data(), m, constraint.data(), p, rhs.data(), target.data(),
                       result.data()) ||
        !good(result))
        return MATX_ERR_INTERNAL;
    std::copy(result.begin(), result.end(), x);
    return MATX_OK;
}
struct Bounds {
    I n;
    const double *lo, *hi;
    bool valid(const double* x, double tol, I limit, matx_opt_result_t* info) const
    {
        if (info)
            *info = {};
        if (!x || !info || n <= 0 || !(tol > 0) || !std::isfinite(tol) || limit <= 0 || limit == MATX_INT_MAX)
            return false;
        for (I i = 0; i < n; i++)
            if (!std::isfinite(x[i]) || (lo && !(lo[i] <= x[i])) || (hi && !(hi[i] >= x[i])))
                return false;
        return true;
    }
    double clip(I i, double x) const
    {
        if (lo)
            x = std::max(x, lo[i]);
        if (hi)
            x = std::min(x, hi[i]);
        return x;
    }
    bool active(I i, double x, double g) const
    {
        return (lo && x == lo[i] && g > 0) || (hi && x == hi[i] && g < 0) || (lo && hi && lo[i] == hi[i]);
    }
    bool check(const Vec& x, const Vec& g, double obj, double tol, I k, matx_opt_result_t* info) const
    {
        info->objective = obj;
        info->iterations = k;
        info->gradient_norm = 0;
        for (I i = 0; i < n; i++)
            if (!active(i, x[i], g[i]))
                info->gradient_norm = std::max(info->gradient_norm, std::abs(g[i]));
        info->converged = info->gradient_norm <= tol;
        return info->converged;
    }
};
matx_status_t minimize(I n, matx_objective_d_t fn, void* ctx, const double* lo, const double* hi, double tol,
                       I limit, double* x, matx_opt_result_t* info)
{
    Bounds bounds{n, lo, hi};
    if (!bounds.valid(x, tol, limit, info) || !fn)
        return MATX_ERR_INVALID_ARG;
    Vec h(product(n, n)), state(x, x + n), grad(n), direction(n), trial(n), next(n), delta(n), change(n),
        hy(n);
    double obj = 0;
    auto rc = fn(ctx, n, state.data(), &obj, grad.data());
    info->evaluations++;
    if (rc != MATX_OK)
        return rc;
    if (!good(grad) || !std::isfinite(obj))
        return MATX_ERR_INTERNAL;
    for (I i = 0; i < n; i++)
        h[i * n + i] = 1;
    for (I k = 0; k <= limit; k++) {
        if (bounds.check(state, grad, obj, tol, k, info)) {
            std::copy(state.begin(), state.end(), x);
            return MATX_OK;
        }
        if (k == limit)
            break;
        for (I i = 0; i < n; i++) {
            direction[i] = 0;
            for (I j = 0; j < n; j++)
                if (!bounds.active(j, state[j], grad[j]))
                    direction[i] -= h[i * n + j] * grad[j];
        }
        bool accepted = false;
        double value = 0;
        // Projected Armijo search, retry with the negative gradient if projection destroys descent.
        for (int pass = 0; pass < 2 && !accepted; pass++) {
            for (double alpha = 1; alpha >= 1e-15; alpha *= .5) {
                for (I i = 0; i < n; i++) {
                    trial[i] = bounds.clip(i, state[i] + alpha * (pass ? -grad[i] : direction[i]));
                    delta[i] = trial[i] - state[i];
                }
                double slope = dot(grad, delta);
                if (!(slope < 0) || !good(trial))
                    continue;
                if (info->evaluations == MATX_INT_MAX)
                    return MATX_ERR_INTERNAL;
                rc = fn(ctx, n, trial.data(), &value, next.data());
                info->evaluations++;
                if (rc != MATX_OK)
                    return rc;
                if (std::isfinite(value) && good(next) && value <= obj + 1e-4 * slope) {
                    accepted = true;
                    break;
                }
            }
        }
        if (!accepted)
            break;
        for (I i = 0; i < n; i++)
            change[i] = next[i] - grad[i];
        double curvature = dot(delta, change);
        if (curvature > 1e-12 * std::sqrt(dot(delta, delta) * dot(change, change))) {
            for (I i = 0; i < n; i++)
                hy[i] = std::inner_product(change.begin(), change.end(), h.begin() + i * n, 0.);
            double scale = 1 + dot(hy, change) / curvature;
            for (I i = 0; i < n; i++)
                for (I j = 0; j < n; j++)
                    h[i * n + j] +=
                        (scale * delta[i] * delta[j] - hy[i] * delta[j] - delta[i] * hy[j]) / curvature;
        }
        state.swap(trial);
        grad.swap(next);
        obj = value;
    }
    return MATX_ERR_INTERNAL;
}
matx_status_t lm(I m, I n, matx_residual_jac_d_t fn, void* ctx, const double* lo, const double* hi,
                 double tol, I limit, double* x, matx_opt_result_t* info)
{
    Bounds bounds{n, lo, hi};
    if (!bounds.valid(x, tol, limit, info) || m < 1 || m > MATX_INT_MAX - n || !fn)
        return MATX_ERR_INVALID_ARG;
    Vec state(x, x + n), trial(n), j(product(m, n)), next_j(j.size()), r(m), next_r(m), g(n),
        aug(product(m + n, n)), rhs(m + n);
    auto rc = fn(ctx, m, n, state.data(), r.data(), j.data());
    info->evaluations++;
    if (rc != MATX_OK)
        return rc;
    double damping = 1e-3;
    for (I k = 0; k <= limit; k++) {
        double obj = .5 * dot(r, r);
        if (!std::isfinite(obj) || !good(j))
            return MATX_ERR_INTERNAL;
        for (I i = 0; i < n; i++)
            g[i] = std::inner_product(r.begin(), r.end(), j.begin() + i * m, 0.);
        if (!good(g))
            return MATX_ERR_INTERNAL;
        if (bounds.check(state, g, obj, tol, k, info)) {
            std::copy(state.begin(), state.end(), x);
            return MATX_OK;
        }
        if (k == limit)
            break;
        // Solve the damped least squares problem by QR without forming J^T J.
        std::fill(aug.begin(), aug.end(), 0.);
        std::fill(rhs.begin(), rhs.end(), 0.);
        for (I i = 0; i < m; i++)
            rhs[i] = -r[i];
        for (I i = 0; i < n; i++) {
            auto col = aug.begin() + i * (m + n);
            if (!bounds.active(i, state[i], g[i]))
                std::copy_n(j.begin() + i * m, m, col);
            col[m + i] = std::sqrt(damping);
        }
        if (LAPACKE_dgels(cm, 'N', m + n, n, 1, aug.data(), m + n, rhs.data(), m + n))
            return MATX_ERR_INTERNAL;
        for (I i = 0; i < n; i++)
            trial[i] = bounds.clip(i, state[i] + rhs[i]);
        if (!good(trial))
            return MATX_ERR_INTERNAL;
        rc = fn(ctx, m, n, trial.data(), next_r.data(), next_j.data());
        info->evaluations++;
        if (rc != MATX_OK)
            return rc;
        if (.5 * dot(next_r, next_r) < obj && good(next_j)) {
            state.swap(trial);
            r.swap(next_r);
            j.swap(next_j);
            damping = std::max(damping / 3, 1e-16);
        } else {
            damping *= 10;
            if (!std::isfinite(damping))
                break;
        }
    }
    return MATX_ERR_INTERNAL;
}
} // namespace
matx_status_t matx_weighted_lstsq_d_i8(matx_int_t m, matx_int_t n, const double* a, const double* b,
                                       const double* weights, double* x, matx_int_t* rank)
{
    return guarded([&]() -> matx_status_t { return weighted(m, n, a, b, weights, x, rank); });
}
matx_status_t matx_constrained_lstsq_d_i8(matx_int_t m, matx_int_t n, matx_int_t p, const double* a,
                                          const double* b, const double* constraints, const double* target,
                                          double* x)
{
    return guarded([&]() -> matx_status_t { return constrained(m, n, p, a, b, constraints, target, x); });
}
matx_status_t matx_minimize_bfgs_d_i8(matx_int_t n, matx_objective_d_t fn, void* ctx, const double* lower,
                                      const double* upper, double tolerance, matx_int_t limit, double* x,
                                      matx_opt_result_t* result)
{
    return guarded(
        [&]() -> matx_status_t { return minimize(n, fn, ctx, lower, upper, tolerance, limit, x, result); });
}
matx_status_t matx_nonlinear_lstsq_d_i8(matx_int_t m, matx_int_t n, matx_residual_jac_d_t fn, void* ctx,
                                        const double* lower, const double* upper, double tolerance,
                                        matx_int_t limit, double* x, matx_opt_result_t* result)
{
    return guarded(
        [&]() -> matx_status_t { return lm(m, n, fn, ctx, lower, upper, tolerance, limit, x, result); });
}
