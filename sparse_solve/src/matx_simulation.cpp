#include "matx/matx_simulation.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_correction.hpp"
#include <numeric>
#include <memory>
#include <functional>
namespace
{
using Vec = std::vector<double>;
using Fn = std::function<matx_status_t(const Vec&, Vec&)>;
using Options = matx_nonlinear_options_t;
using Info = matx_nonlinear_result_t;
Options defaults()
{
    return {MATX_DAMPED_NEWTON, 30, 30, 1e-10, 1e-9, 0, 1. / 4096};
}
bool step_ok(double step)
{
    return std::isfinite(step) && step >= 0;
}
bool options_ok(const Options& o)
{
    return o.method >= MATX_NEWTON && o.method <= MATX_ANDERSON && o.max_iterations > 0 &&
           o.max_iterations < MATX_INT_MAX && o.krylov_dimension > 0 && step_ok(o.atol) && step_ok(o.rtol) &&
           (o.atol > 0 || o.rtol > 0) && step_ok(o.fd_step) && o.min_damping > 0 && o.min_damping <= 1;
}
bool finite_vec(const Vec& a)
{
    return std::all_of(a.begin(), a.end(), [](double v) { return std::isfinite(v); });
}
double inf(const Vec& a)
{
    double y = 0;
    for (double v : a)
        y = std::max(y, std::abs(v));
    return y;
}
double dot(const Vec& a, const Vec& b)
{
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}
double norm(const Vec& a)
{
    double n = 0;
    for (double v : a)
        n = std::hypot(n, v);
    return n;
}
double delta(double step, double x)
{
    return (step ? step : std::cbrt(std::numeric_limits<double>::epsilon())) * std::max(1., std::abs(x));
}
Fn bind_fn(matx_function_d_t fn, void* ctx, I n)
{
    return [=](const Vec& x, Vec& y) { return fn(ctx, n, x.data(), y.data()); };
}
matx_status_t evaluate(const Fn& fn, const Vec& x, Vec& y)
{
    if (!finite_vec(x))
        return MATX_ERR_INVALID_ARG;
    auto rc = fn(x, y);
    if (rc != MATX_OK)
        return rc;
    return finite_vec(y) ? MATX_OK : MATX_ERR_INTERNAL;
}
matx_status_t difference(const Fn& f, const Vec& x, double step, Vec& j)
{
    I n = I(x.size());
    j.resize(product(n, n));
    Vec y(n), z(n), u = x;
    for (I k = 0; k < n; k++) {
        double h = delta(step, x[k]);
        u[k] = x[k] + h;
        double high = u[k];
        auto rc = evaluate(f, u, y);
        if (rc != MATX_OK)
            return rc;
        u[k] = x[k] - h;
        double width = high - u[k];
        if (!(width > 0))
            return MATX_ERR_INVALID_ARG;
        rc = evaluate(f, u, z);
        if (rc != MATX_OK)
            return rc;
        u[k] = x[k];
        for (I i = 0; i < n; i++)
            j[k * n + i] = (y[i] - z[i]) / width;
    }
    return finite_vec(j) ? MATX_OK : MATX_ERR_INTERNAL;
}
matx_status_t jvp(const Fn& f, const Vec& x, const Vec& v, double step, Vec& out)
{
    if (!finite_vec(v) || !finite_vec(x))
        return MATX_ERR_INVALID_ARG;
    double scale = inf(v);
    if (!scale) {
        std::fill(out.begin(), out.end(), 0.);
        return MATX_OK;
    }
    // Limit relative changes only in coordinates touched by the direction.
    double relative = 0;
    for (size_t i = 0; i < x.size(); ++i)
        relative = std::max(relative, std::abs(v[i]) / std::max(1., std::abs(x[i])));
    double h = delta(step, 1.) / relative;
    if (!h || !std::isfinite(h))
        return MATX_ERR_INVALID_ARG;
    Vec a(x.size()), b(x.size()), y(x.size()), z(x.size());
    auto central = [&](double d, Vec& result) -> matx_status_t {
        bool changed = false;
        for (size_t i = 0; i < x.size(); ++i) {
            a[i] = x[i] + d * v[i];
            b[i] = x[i] - d * v[i];
            changed |= a[i] != b[i];
        }
        if (!changed)
            return MATX_ERR_INVALID_ARG;
        auto rc = evaluate(f, a, y);
        if (rc == MATX_OK)
            rc = evaluate(f, b, z);
        if (rc != MATX_OK)
            return rc;
        for (size_t i = 0; i < x.size(); ++i)
            result[i] = .5 * (y[i] - z[i]) / d;
        return finite_vec(result) ? MATX_OK : MATX_ERR_INTERNAL;
    };
    auto rc = central(h, out);
    if (rc != MATX_OK || step)
        return rc;
    Vec fine(x.size());
    rc = central(h / 2, fine);
    if (rc != MATX_OK)
        return rc;
    // Extrapolate only when the two differences agree to avoid magnifying noise.
    for (size_t i = 0; i < x.size(); ++i) {
        double diff = fine[i] - out[i];
        if (std::abs(diff) <= 1e-6 * std::abs(fine[i]))
            out[i] = fine[i] + diff / 3;
    }
    return MATX_OK;
}
matx_pattern_view_t view(matx_coo_d_t a)
{
    return {a->nrows, a->ncols, a->nnz, a->rows, a->columns};
}
struct Coloring {
    std::vector<std::vector<I>> groups, slots;
    std::vector<I> colors;
    Vec vals, y, z, u, v;
    matx_status_t init(matx_pattern_view_t p)
    {
        if (p.rows <= 0 || p.cols <= 0 || !indices(p.nnz, p.row, p.rows) || !indices(p.nnz, p.col, p.cols))
            return MATX_ERR_INVALID_ARG;
        std::vector<std::vector<I>> used(p.rows);
        slots.resize(p.cols);
        std::vector<I> mark(p.cols, -1);
        colors.resize(p.cols);
        std::vector<I> seen(p.rows, -1);
        for (I i = 0; i < p.nnz; i++)
            slots[p.col[i]].push_back(i);
        for (I j = 0; j < p.cols; j++) {
            for (I k : slots[j]) {
                I i = p.row[k];
                if (seen[i] == j)
                    return MATX_ERR_INVALID_ARG;
                seen[i] = j;
                for (I c : used[i])
                    mark[c] = j;
            }
            I c = 0;
            while (c < j && mark[c] == j)
                c++;
            colors[j] = c;
            if (c == I(groups.size()))
                groups.emplace_back();
            groups[c].push_back(j);
            for (I k : slots[j])
                used[p.row[k]].push_back(c);
        }
        return MATX_OK;
    }
    matx_status_t fill(matx_coo_d_t a, const Fn& f, const Vec& x, double step)
    {
        vals.resize(a->nnz);
        y.resize(x.size());
        z.resize(x.size());
        u = v = x;
        for (auto& group : groups) {
            for (I j : group) {
                double h = delta(step, x[j]);
                u[j] += h;
                v[j] -= h;
                if (u[j] == v[j])
                    return MATX_ERR_INVALID_ARG;
            }
            auto rc = evaluate(f, u, y);
            if (rc == MATX_OK)
                rc = evaluate(f, v, z);
            if (rc != MATX_OK)
                return rc;
            for (I j : group) {
                for (I k : slots[j]) {
                    I i = a->rows[k];
                    vals[k] = (y[i] - z[i]) / (u[j] - v[j]);
                }
                u[j] = v[j] = x[j];
            }
        }
        if (!finite_vec(vals))
            return MATX_ERR_INTERNAL;
        invalidate(a, false);
        std::copy(vals.begin(), vals.end(), a->values);
        return MATX_OK;
    }
};
// One inexact GMRES correction, bounded by the configured Krylov dimension.
matx_status_t krylov(const Fn& f, const Vec& x, const Vec& rhs, const Options& o, Vec& dx)
{
    I n = I(x.size()), m = std::min(n, o.krylov_dimension);
    if (m == MATX_INT_MAX)
        return MATX_ERR_INVALID_ARG;
    Vec h(product(m + 1, m)), cs(m), sn(m), b(m + 1), v(n);
    auto H = [&](I i, I j) -> double& { return h[j * (m + 1) + i]; };
    b[0] = norm(rhs);
    double threshold = b[0] * std::min(.25, std::sqrt(b[0]));
    std::vector<Vec> q{rhs};
    for (double& t : q[0])
        t /= b[0];
    I k = 0;
    for (I j = 0; j < m; j++) {
        auto rc = jvp(f, x, q[j], o.fd_step, v);
        if (rc != MATX_OK)
            return rc;
        for (int pass = 0; pass < 2; pass++)
            for (I i = 0; i <= j; i++) {
                double a = dot(q[i], v);
                H(i, j) += a;
                for (I r = 0; r < n; r++)
                    v[r] -= a * q[i][r];
            }
        double len = H(j + 1, j) = norm(v);
        for (I i = 0; i < j; i++) {
            double a = H(i, j), d = H(i + 1, j);
            H(i, j) = cs[i] * a + sn[i] * d;
            H(i + 1, j) = -sn[i] * a + cs[i] * d;
        }
        double r = std::hypot(H(j, j), len);
        if (!(r > 0))
            return MATX_ERR_INTERNAL;
        cs[j] = H(j, j) / r;
        sn[j] = len / r;
        H(j, j) = r;
        b[j + 1] = -sn[j] * b[j];
        b[j] *= cs[j];
        k = j + 1;
        if (!len || std::abs(b[j + 1]) <= threshold)
            break;
        for (double& z : v)
            z /= len;
        q.push_back(v);
    }
    std::fill(dx.begin(), dx.end(), 0.);
    for (I i = k; i-- > 0;) {
        for (I j = i + 1; j < k; j++)
            b[i] -= H(i, j) * b[j];
        b[i] /= H(i, i);
        for (I j = 0; j < n; j++)
            dx[j] += q[i][j] * b[i];
    }
    return finite_vec(dx) ? MATX_OK : MATX_ERR_INTERNAL;
}
using Correction = std::function<matx_status_t(const Fn&, const Vec&, const Vec&, Vec&)>;
struct Iterates {
    Vec x, r, dx, u, v;
};
matx_status_t nonlinear(I n, const Fn& fn, matx_function_d_t jac, void* ctx, double* data, const Options& o,
                        Info& info, const Correction& custom = {}, Iterates* reuse = nullptr)
{
    info = {};
    if (!options_ok(o))
        return MATX_ERR_INVALID_ARG;
    bool map = o.method == MATX_FIXED_POINT || o.method == MATX_ANDERSON;
    Fn f = [&](const Vec& u, Vec& v) {
        if (info.evaluations == MATX_INT_MAX)
            return MATX_ERR_INTERNAL;
        ++info.evaluations;
        auto rc = fn(u, v);
        if (rc == MATX_OK && map)
            for (I i = 0; i < n; i++)
                v[i] -= u[i];
        return rc;
    };
    Iterates local;
    auto& [x, r, dx, u, v] = reuse ? *reuse : local;
    x.assign(data, data + n);
    r.resize(n);
    dx.resize(n);
    u.resize(n);
    v.resize(n);
    Vec prev, old, j;
    auto rc = evaluate(f, x, r);
    if (rc != MATX_OK)
        return rc;
    double tol = o.atol + o.rtol * inf(r);
    if (!std::isfinite(tol))
        return MATX_ERR_INVALID_ARG;
    for (I k = 0; k <= o.max_iterations; k++) {
        info.iterations = k;
        info.residual_norm = inf(r);
        if (info.residual_norm <= tol) {
            info.converged = true;
            std::copy(x.begin(), x.end(), data);
            return MATX_OK;
        }
        if (k == o.max_iterations)
            break;
        for (I i = 0; i < n; i++)
            dx[i] = -r[i];
        if (map) {
            dx = r;
            if (o.method == MATX_ANDERSON && k) {
                for (I i = 0; i < n; i++)
                    v[i] = r[i] - old[i];
                double d = dot(v, v);
                if (d > 0) {
                    double beta = dot(r, v) / d;
                    for (I i = 0; i < n; i++)
                        dx[i] -= beta * (x[i] - prev[i] + v[i]);
                }
            }
            prev = x;
            old = r;
        } else if (custom) {
            info.jacobians++;
            rc = custom(f, x, r, dx);
            if (rc != MATX_OK)
                return rc;
        } else if (o.method == MATX_NEWTON_KRYLOV) {
            Vec rhs = dx;
            rc = krylov(f, x, rhs, o, dx);
            if (rc != MATX_OK)
                return rc;
        } else {
            if (o.method != MATX_BROYDEN || j.empty()) {
                info.jacobians++;
                if (jac) {
                    j.resize(product(n, n));
                    rc = jac(ctx, n, x.data(), j.data());
                } else
                    rc = difference(f, x, o.fd_step, j);
                if (rc != MATX_OK)
                    return rc;
            }
            CorrectionLU<double> lu;
            if (!lu.factor(n, j) || !lu.solve(dx))
                return MATX_ERR_INTERNAL;
        }
        double damping = 1;
        while (true) {
            for (I i = 0; i < n; i++)
                u[i] = x[i] + damping * dx[i];
            rc = evaluate(f, u, v);
            if (rc != MATX_OK)
                return rc;
            if (map || o.method == MATX_NEWTON || inf(v) <= tol ||
                inf(v) <= (1. - 1e-4 * damping) * info.residual_norm)
                break;
            if (damping <= o.min_damping)
                return MATX_ERR_INTERNAL;
            damping = std::max(o.min_damping, damping * .5);
        }
        if (o.method == MATX_BROYDEN && !custom) {
            for (I i = 0; i < n; i++)
                dx[i] = u[i] - x[i];
            double den = dot(dx, dx);
            if (den > 0)
                for (I i = 0; i < n; i++) {
                    double defect = v[i] - r[i];
                    for (I l = 0; l < n; l++)
                        defect -= j[i + n * l] * dx[l];
                    for (I l = 0; l < n; l++)
                        j[i + n * l] += defect * dx[l] / den;
                }
            else
                j.clear();
        }
        x.swap(u);
        r.swap(v);
    }
    return MATX_ERR_INTERNAL;
}
struct NewtonWork {
    matx_sparse_linsolve_t solver;
    matx_factor_sparse_d_t factor{};
    Coloring coloring;
    Iterates iterates;

    explicit NewtonWork(const matx_sparse_linsolve_t& ls) : solver(ls) {}
    NewtonWork(const NewtonWork&) = delete;
    NewtonWork& operator=(const NewtonWork&) = delete;
    void reset()
    {
        if (factor.reserved)
            matx_factor_csc_d_destroy(&solver, &factor);
        factor = {};
    }
    ~NewtonWork() { reset(); }

    matx_status_t correct(matx_coo_d_t a, Vec& dx)
    {
        auto rc = MATX_ERR_NOT_SUPPORTED;
        if (factor.reserved && solver.vt.refactor_csc_d_i8)
            rc = matx_refactor_csc_d(&solver, a, &factor);
        if (rc != MATX_OK) {
            reset();
            rc = matx_factor_csc_d(&solver, a, &factor);
        }
        if (rc == MATX_OK)
            rc = matx_solve_csc_d_factor_mrhs(&solver, &factor, MATX_NO_TRANS, a->nrows, 1,
                                              dx.data(), dx.data());
        if (rc != MATX_OK)
            reset();
        return rc;
    }

    matx_status_t solve(matx_coo_d_t a, matx_function_d_t fn, matx_sparse_jacobian_d_t jac,
                        void* ctx, double* x, const Options& o, Info* info)
    {
        if (!fn || !x || !info || (o.method != MATX_NEWTON && o.method != MATX_DAMPED_NEWTON))
            return MATX_ERR_INVALID_ARG;
        Correction step = [&](const Fn& f, const Vec& state, const Vec&, Vec& dx) -> matx_status_t {
            if (jac) {
                invalidate(a, false);
                auto rc = jac(ctx, a->nrows, state.data(), a->nnz, a->values);
                if (rc != MATX_OK)
                    return rc;
                for (I k = 0; k < a->nnz; ++k)
                    if (!std::isfinite(a->values[k]))
                        return MATX_ERR_INTERNAL;
            } else {
                auto rc = coloring.fill(a, f, state, o.fd_step);
                if (rc != MATX_OK)
                    return rc;
            }
            return correct(a, dx);
        };
        return nonlinear(a->nrows, bind_fn(fn, ctx, a->nrows), nullptr, nullptr, x, o, *info, step, &iterates);
    }
};
using Step = matx_step_options_t;
Step step_defaults()
{
    return {MATX_TRAPEZOID, .5, defaults()};
}
bool implicit_ok(const Step& o)
{
    return options_ok(o.nonlinear) && o.nonlinear.method <= MATX_NEWTON_KRYLOV &&
           o.method >= MATX_BACKWARD_EULER && o.method <= MATX_RADAU_IIA &&
           (o.method != MATX_THETA || (o.theta > 0 && o.theta <= 1));
}
matx_status_t consistent(I n, matx_dae_d_t fn, void* ctx, double t, const bool* differential, double* x,
                         double* dx, const Options& o, Info* info)
{
    if (!fn || n <= 0 || !std::isfinite(t) || !x || !dx || x == dx || !info || !differential ||
        o.method > MATX_NEWTON_KRYLOV)
        return MATX_ERR_INVALID_ARG;
    Vec u(x, x + n), d(dx, dx + n), v(n);
    if (!finite_vec(u) || !finite_vec(d))
        return MATX_ERR_INVALID_ARG;
    for (I i = 0; i < n; i++)
        v[i] = differential[i] ? d[i] : u[i];
    auto rc = nonlinear(
        n,
        [&](const Vec& z, Vec& y) {
            for (I i = 0; i < n; i++)
                (differential[i] ? d[i] : u[i]) = z[i];
            return fn(ctx, n, t, u.data(), d.data(), y.data());
        },
        nullptr, nullptr, v.data(), o, *info);
    if (rc == MATX_OK)
        for (I i = 0; i < n; i++)
            (differential[i] ? dx[i] : x[i]) = v[i];
    return rc;
}
// Implicit stages have derivative cj*(x_new-base) + offset.
struct Stage {
    matx_dae_d_t fn;
    matx_dae_jac_d_t jac;
    void* ctx;
    double t, cj;
    const Vec& base;
    Vec offset, rate;
    void update(const double* x)
    {
        for (size_t i = 0; i < base.size(); i++)
            rate[i] = cj * (x[i] - base[i]) + offset[i];
    }
    static matx_status_t matrix(void* ptr, I n, const double* x, double* j)
    {
        auto& s = *static_cast<Stage*>(ptr);
        s.update(x);
        return s.jac(s.ctx, n, s.t, x, s.rate.data(), s.cj, j);
    }
};
matx_status_t dae_step(I n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx, double t, double h,
                       const double* previous, double previous_h, double* x, double* dx, const Step& o)
{
    if (!fn || n <= 0 || !x || !dx || x == dx || !implicit_ok(o) || !(h > 0) || !std::isfinite(t + h) ||
        !(t + h > t))
        return MATX_ERR_INVALID_ARG;
    if (o.method == MATX_RK4 || o.method == MATX_ROSENBROCK_EULER)
        return MATX_ERR_NOT_SUPPORTED;
    Vec base(x, x + n), d(dx, dx + n);
    if (!finite_vec(base) || !finite_vec(d))
        return MATX_ERR_INVALID_ARG;
    if (o.method == MATX_TR_BDF2) {
        double gamma = 2 - std::sqrt(2.);
        auto part = o;
        part.method = MATX_TRAPEZOID;
        Vec u = base;
        auto rc = dae_step(n, fn, jac, ctx, t, h * gamma, nullptr, 0, u.data(), d.data(), part);
        if (rc != MATX_OK)
            return rc;
        part.method = MATX_BDF2;
        rc = dae_step(n, fn, jac, ctx, t + h * gamma, h * (1 - gamma), base.data(), h * gamma, u.data(),
                      d.data(), part);
        if (rc != MATX_OK)
            return rc;
        std::copy(u.begin(), u.end(), x);
        std::copy(d.begin(), d.end(), dx);
        return MATX_OK;
    }
    Info info{};
    if (o.method == MATX_RADAU_IIA) {
        // Two-stage, order-three Radau IIA. The last stage is the endpoint.
        if (n > MATX_INT_MAX / 2)
            return MATX_ERR_INVALID_ARG;
        Vec rates(product(n, 2)), u(n);
        std::copy(d.begin(), d.end(), rates.begin());
        std::copy(d.begin(), d.end(), rates.begin() + n);
        auto rc = nonlinear(
            2 * n,
            [&](const Vec& k, Vec& y) {
                for (I s = 0; s < 2; s++) {
                    for (I i = 0; i < n; i++)
                        u[i] = base[i] + h * (s ? (.75 * k[i] + .25 * k[i + n]) : (5 * k[i] - k[i + n]) / 12);
                    auto status =
                        fn(ctx, n, t + (s ? h : h / 3), u.data(), k.data() + s * n, y.data() + s * n);
                    if (status != MATX_OK)
                        return status;
                }
                return MATX_OK;
            },
            nullptr, nullptr, rates.data(), o.nonlinear, info);
        if (rc != MATX_OK)
            return rc;
        for (I i = 0; i < n; i++)
            u[i] = base[i] + h * (.75 * rates[i] + .25 * rates[i + n]);
        if (!finite_vec(u))
            return MATX_ERR_INTERNAL;
        std::copy(u.begin(), u.end(), x);
        std::copy_n(rates.data() + n, n, dx);
        return MATX_OK;
    }
    double theta = o.method == MATX_THETA ? o.theta : (o.method == MATX_TRAPEZOID ? .5 : 1.);
    Stage s{fn, jac, ctx, t + h, 1 / (theta * h), base, Vec(n), Vec(n)};
    for (I i = 0; i < n; i++)
        s.offset[i] = -(1 - theta) / theta * d[i];
    if (o.method == MATX_BDF2 && previous) {
        if (!(previous_h > 0) || !std::isfinite(previous_h))
            return MATX_ERR_INVALID_ARG;
        double r = h / previous_h;
        s.cj = (1 + 2 * r) / (h * (1 + r));
        for (I i = 0; i < n; i++)
            s.offset[i] = r / (1 + r) * (previous[i] - base[i]) / previous_h;
    }
    if (!finite_vec(s.offset) || !std::isfinite(s.cj))
        return MATX_ERR_INVALID_ARG;
    Vec state = base;
    auto rc = nonlinear(
        n,
        [&](const Vec& u, Vec& y) {
            s.update(u.data());
            return fn(ctx, n, s.t, u.data(), s.rate.data(), y.data());
        },
        jac ? Stage::matrix : nullptr, &s, state.data(), o.nonlinear, info);
    if (rc != MATX_OK)
        return rc;
    s.update(state.data());
    if (!finite_vec(s.rate))
        return MATX_ERR_INTERNAL;
    std::copy(state.begin(), state.end(), x);
    std::copy(s.rate.begin(), s.rate.end(), dx);
    return MATX_OK;
}
struct Ode {
    matx_ode_d_t fn;
    void* ctx;
    static matx_status_t residual(void* ptr, I n, double t, const double* x, const double* dx, double* y)
    {
        auto& eq = *static_cast<Ode*>(ptr);
        auto rc = eq.fn(eq.ctx, n, t, x, y);
        if (rc == MATX_OK)
            for (I i = 0; i < n; i++)
                y[i] = dx[i] - y[i];
        return rc;
    }
};
matx_status_t ode_step(I n, matx_ode_d_t fn, void* ctx, double t, double h, const double* prev, double ph,
                       double* x, const Step& o)
{
    if (!fn || n <= 0 || !x || !(h > 0) || !(t + h > t) || !std::isfinite(t + h) || !implicit_ok(o))
        return MATX_ERR_INVALID_ARG;
    Vec u(x, x + n), k(n);
    if (!finite_vec(u))
        return MATX_ERR_INVALID_ARG;
    auto rc = fn(ctx, n, t, x, k.data());
    if (rc != MATX_OK)
        return rc;
    if (!finite_vec(k))
        return MATX_ERR_INTERNAL;
    if (o.method == MATX_RK4) {
        Vec state(n), sum = k;
        for (int s = 1; s <= 3; s++) {
            double dt = s == 3 ? h : h / 2;
            for (I i = 0; i < n; i++)
                state[i] = u[i] + dt * k[i];
            rc = fn(ctx, n, t + dt, state.data(), k.data());
            if (rc != MATX_OK)
                return rc;
            for (I i = 0; i < n; i++)
                sum[i] += (s == 3 ? 1 : 2) * k[i];
        }
        for (I i = 0; i < n; i++)
            u[i] += h * sum[i] / 6;
    } else if (o.method == MATX_ROSENBROCK_EULER) {
        Vec j;
        rc = difference([&](const Vec& a, Vec& b) { return fn(ctx, n, t, a.data(), b.data()); }, u,
                        o.nonlinear.fd_step, j);
        if (rc != MATX_OK)
            return rc;
        for (double& z : j)
            z *= -h;
        for (I i = 0; i < n; i++)
            j[i * n + i] += 1;
        CorrectionLU<double> lu;
        if (!lu.factor(n, std::move(j)) || !lu.solve(k))
            return MATX_ERR_INTERNAL;
        for (I i = 0; i < n; i++)
            u[i] += h * k[i];
    } else {
        Ode eq{fn, ctx};
        return dae_step(n, Ode::residual, nullptr, &eq, t, h, prev, ph, x, k.data(), o);
    }
    if (!finite_vec(u))
        return MATX_ERR_INTERNAL;
    std::copy(u.begin(), u.end(), x);
    return MATX_OK;
}
// Keep application errors distinct from recoverable nonlinear failures.
struct TrialCallbacks {
    matx_dae_d_t fn;
    matx_dae_jac_d_t jac;
    void* ctx;
    matx_status_t status = MATX_OK;
    static matx_status_t residual(void* p, I n, double t, const double* x, const double* d, double* y)
    {
        auto& a = *static_cast<TrialCallbacks*>(p);
        return a.status = a.fn(a.ctx, n, t, x, d, y);
    }
    static matx_status_t matrix(void* p, I n, double t, const double* x, const double* d, double cj,
                                double* y)
    {
        auto& a = *static_cast<TrialCallbacks*>(p);
        return a.status = a.jac(a.ctx, n, t, x, d, cj, y);
    }
};
matx_status_t integrate(I n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx, matx_event_d_t event, double t,
                        double end, double h, double atol, double rtol, I limit, double* x, double* dx,
                        const Step& o, matx_time_result_t* info, double event_xtol = 0)
{
    if (!step_ok(event_xtol))
        return MATX_ERR_INVALID_ARG;
    if (!info || !fn || !x || !dx || x == dx || n <= 0 || !std::isfinite(t) || !std::isfinite(end) ||
        end < t || !std::isfinite(h) || h <= 0 || !(atol > 0) || !std::isfinite(atol) || !step_ok(rtol) ||
        limit <= 0 || !implicit_ok(o))
        return MATX_ERR_INVALID_ARG;
    *info = {t, 0, h, 0, 0, false};
    Vec state(x, x + n), rate(dx, dx + n), history;
    if (!finite_vec(state) || !finite_vec(rate))
        return MATX_ERR_INVALID_ARG;
    double ph = 0, g = 0;
    auto value = [&](double time, const Vec& u, double& z) {
        auto rc = event(ctx, n, time, u.data(), &z);
        if (rc != MATX_OK)
            return rc;
        return std::isfinite(z) ? MATX_OK : MATX_ERR_INTERNAL;
    };
    if (event) {
        auto rc = value(t, state, g);
        if (rc != MATX_OK)
            return rc;
        if (g == 0) {
            info->event = true;
            return MATX_OK;
        }
    }
    for (I trial = 0; t < end && trial < limit; trial++) {
        h = std::min(h, end - t);
        if (!(t + h / 2 > t))
            return MATX_ERR_INTERNAL;
        TrialCallbacks trial_cb{fn, jac, ctx};
        auto run = [&](double start, double dt, const double* prev, double prev_dt, Vec& u, Vec& v) {
            return dae_step(n, TrialCallbacks::residual, jac ? TrialCallbacks::matrix : nullptr, &trial_cb,
                            start, dt, prev, prev_dt, u.data(), v.data(), o);
        };
        auto advance = [&](double dt, Vec& u, Vec& v) {
            return run(t, dt, history.empty() ? nullptr : history.data(), ph, u, v);
        };
        Vec full = state, df = rate, mid = state, dm = rate;
        auto st = advance(h, full, df);
        if (st == MATX_OK)
            st = advance(h / 2, mid, dm);
        Vec u = mid, v = dm;
        if (st == MATX_OK)
            st = run(t + h / 2, h / 2, state.data(), h / 2, u, v);
        if (st != MATX_OK) {
            if (trial_cb.status != MATX_OK || st != MATX_ERR_INTERNAL)
                return st;
            info->rejected++;
            info->suggested_step = h *= .5;
            continue;
        }
        double err = 0;
        for (I i = 0; i < n; i++)
            err = std::max(err, std::abs(u[i] - full[i]) /
                                    (atol + rtol * std::max(std::abs(state[i]), std::abs(u[i]))));
        int order = o.method == MATX_RADAU_IIA
                        ? 3
                        : ((o.method == MATX_BACKWARD_EULER || (o.method == MATX_THETA && o.theta != .5) ||
                            (o.method == MATX_BDF2 && history.empty()))
                               ? 1
                               : 2);
        double factor = err == 0 ? 2. : std::clamp(.9 * std::pow(err, -1. / (order + 1)), .2, 2.);
        info->suggested_step = h * factor;
        if (err > 1) {
            info->rejected++;
            h = info->suggested_step;
            continue;
        }
        if (event) {
            double gm = 0, ge = 0;
            st = value(t + h / 2, mid, gm);
            if (st != MATX_OK)
                return st;
            st = value(t + h, u, ge);
            if (st != MATX_OK)
                return st;
            bool first = gm == 0 || std::signbit(gm) != std::signbit(g);
            if (first || ge == 0 || std::signbit(ge) != std::signbit(gm)) {
                double lo = 0, hi = h / 2, start = first ? t : t + h / 2, gl = first ? g : gm;
                if (first) {
                    u = mid;
                    v = dm;
                }
                if ((first ? gm : ge) != 0)
                    for (int k = 0; k < 1075 && hi - lo > event_xtol; k++) {
                        double dt = std::midpoint(lo, hi);
                        if (start + dt <= start + lo || start + dt >= start + hi)
                            break;
                        Vec a = first ? state : mid, b = first ? rate : dm;
                        st = first ? advance(dt, a, b) : run(start, dt, state.data(), h / 2, a, b);
                        if (st != MATX_OK)
                            break;
                        double z;
                        st = value(start + dt, a, z);
                        if (st != MATX_OK)
                            return st;
                        if (z == 0 || std::signbit(z) != std::signbit(gl)) {
                            hi = dt;
                            u.swap(a);
                            v.swap(b);
                            if (z == 0)
                                break;
                        } else
                            lo = dt;
                    }
                if (st != MATX_OK) {
                    if (trial_cb.status != MATX_OK || st != MATX_ERR_INTERNAL)
                        return st;
                    info->rejected++;
                    info->suggested_step = h *= .5;
                    continue;
                }
                info->event = true;
                h = first ? hi : h / 2 + hi;
            } else
                g = ge;
        }
        history.swap(mid);
        ph = h / 2;
        state.swap(u);
        rate.swap(v);
        info->accepted++;
        info->last_step = h;
        t = h == end - t ? end : t + h;
        info->time = t;
        std::copy(state.begin(), state.end(), x);
        std::copy(rate.begin(), rate.end(), dx);
        if (info->event)
            return MATX_OK;
        h = info->suggested_step;
    }
    return t == end ? MATX_OK : MATX_ERR_INTERNAL;
}
} // namespace

struct matx_sparse_newton_plan_d_i8 {
    NewtonWork work;
    matx_coo_d_t matrix{};
    explicit matx_sparse_newton_plan_d_i8(const matx_sparse_linsolve_t& ls) : work(ls) {}
    ~matx_sparse_newton_plan_d_i8()
    {
        work.reset();
        if (matrix)
            matx_coo_sparse_d_destroy(&work.solver.alloc, matrix);
    }
};

matx_status_t matx_sparse_newton_plan_create_d_i8(const matx_sparse_linsolve_t* ls,
                                                  matx_coo_d_t a, matx_sparse_newton_plan_d_t* out)
{
    return guarded([&]() -> matx_status_t {
        if (!ls || !out || *out || !matrix_ok(a) || a->nrows != a->ncols)
            return MATX_ERR_INVALID_ARG;
        if (!ls->vt.factor_csc_d_i8 || !ls->vt.factor_csc_d_i8_destroy || !ls->vt.solve_ex_d)
            return MATX_ERR_NOT_SUPPORTED;
        auto plan = std::make_unique<matx_sparse_newton_plan_d_i8>(*ls);
        auto rc = plan->work.coloring.init(view(a));
        if (rc != MATX_OK)
            return rc;
        rc = matx_coo_sparse_d_create(&ls->alloc, &plan->matrix, a->nrows, a->ncols, a->nnz,
                                      a->rows, a->columns, nullptr);
        if (rc == MATX_OK)
            *out = plan.release();
        return rc;
    });
}

matx_status_t matx_sparse_newton_plan_solve_d_i8(matx_sparse_newton_plan_d_t plan, matx_function_d_t fn,
                                                 matx_sparse_jacobian_d_t jac, void* ctx, double* x,
                                                 const Options* options, Info* info)
{
    return guarded([&]() -> matx_status_t {
        if (!plan)
            return MATX_ERR_INVALID_ARG;
        return plan->work.solve(plan->matrix, fn, jac, ctx, x, options ? *options : defaults(), info);
    });
}

matx_status_t matx_sparse_newton_plan_destroy_d_i8(matx_sparse_newton_plan_d_t* plan)
{
    if (!plan)
        return MATX_ERR_INVALID_ARG;
    delete *plan;
    *plan = nullptr;
    return MATX_OK;
}

matx_status_t matx_nonlinear_options_default_i8(matx_nonlinear_options_t* o)
{
    return guarded([&]() -> matx_status_t {
        if (!o)
            return MATX_ERR_INVALID_ARG;
        *o = defaults();
        return MATX_OK;
    });
}
matx_status_t matx_jacobian_fd_d_i8(matx_int_t n, matx_function_d_t fn, void* ctx, const double* x,
                                    double step, double* jac)
{
    return guarded([&]() -> matx_status_t {
        if (!fn || !x || !jac || n <= 0 || !step_ok(step))
            return MATX_ERR_INVALID_ARG;
        Vec j;
        auto st = difference(bind_fn(fn, ctx, n), Vec(x, x + n), step, j);
        if (st == MATX_OK)
            std::copy(j.begin(), j.end(), jac);
        return st;
    });
}
matx_status_t matx_jacobian_vector_product_d_i8(matx_int_t n, matx_function_d_t fn, void* ctx,
                                                const double* x, const double* v, double step, double* y)
{
    return guarded([&]() -> matx_status_t {
        if (!fn || !x || !v || !y || n <= 0 || !step_ok(step))
            return MATX_ERR_INVALID_ARG;
        Vec out(n);
        auto st = jvp(bind_fn(fn, ctx, n), Vec(x, x + n), Vec(v, v + n), step, out);
        if (st == MATX_OK)
            std::copy(out.begin(), out.end(), y);
        return st;
    });
}
matx_status_t matx_jacobian_check_d_i8(matx_int_t n, matx_function_d_t fn, matx_function_d_t jac, void* ctx,
                                       const double* x, double step, double* max_error, matx_int_t* row,
                                       matx_int_t* col)
{
    return guarded([&]() -> matx_status_t {
        if (!fn || !jac || !x || !max_error || !row || !col || n <= 0 || !step_ok(step))
            return MATX_ERR_INVALID_ARG;
        Vec j(product(n, n)), ref;
        auto st = jac(ctx, n, x, j.data());
        if (st != MATX_OK)
            return st;
        if (!finite_vec(j))
            return MATX_ERR_INTERNAL;
        st = difference(bind_fn(fn, ctx, n), Vec(x, x + n), step, ref);
        if (st != MATX_OK)
            return st;
        double worst = -1;
        matx_int_t pos = 0;
        for (matx_int_t k = 0; k < n * n; k++) {
            double err = std::abs(ref[k] - j[k]) / std::max({1., std::abs(ref[k]), std::abs(j[k])});
            if (err > worst) {
                worst = err;
                pos = k;
            }
        }
        *row = pos % n;
        *col = pos / n;
        *max_error = worst;
        return MATX_OK;
    });
}
matx_status_t matx_jacobian_coloring_i8(matx_pattern_view_t p, matx_int_t* colors, matx_int_t* count)
{
    return guarded([&]() -> matx_status_t {
        if (!colors || !count)
            return MATX_ERR_INVALID_ARG;
        Coloring plan;
        auto rc = plan.init(p);
        if (rc != MATX_OK)
            return rc;
        *count = matx_int_t(plan.groups.size());
        std::copy(plan.colors.begin(), plan.colors.end(), colors);
        return MATX_OK;
    });
}
matx_status_t matx_sparse_jacobian_fd_d_i8(matx_coo_d_i8_t jac, matx_function_d_t fn, void* ctx,
                                           const double* x, double step)
{
    return guarded([&]() -> matx_status_t {
        if (!matrix_ok(jac) || jac->nrows != jac->ncols || !fn || !x || !step_ok(step))
            return MATX_ERR_INVALID_ARG;
        Coloring plan;
        auto st = plan.init(view(jac));
        if (st != MATX_OK)
            return st;
        return plan.fill(jac, bind_fn(fn, ctx, jac->nrows), Vec(x, x + jac->ncols), step);
    });
}
matx_status_t matx_nonlinear_solve_d_i8(matx_int_t n, matx_function_d_t fn, matx_function_d_t jac, void* ctx,
                                        double* x, const matx_nonlinear_options_t* options,
                                        matx_nonlinear_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        if (n <= 0 || !fn || !x || !info)
            return MATX_ERR_INVALID_ARG;
        return nonlinear(n, bind_fn(fn, ctx, n), jac, ctx, x, options ? *options : defaults(), *info);
    });
}
matx_status_t matx_sparse_newton_d_i8(const matx_sparse_linsolve_t* ls, matx_coo_d_i8_t pattern,
                                      matx_function_d_t fn, void* ctx, double* x,
                                      const matx_nonlinear_options_t* options, matx_nonlinear_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        if (!ls || !matrix_ok(pattern) || pattern->nrows != pattern->ncols || !fn || !x || !info)
            return MATX_ERR_INVALID_ARG;
        NewtonWork work(*ls);
        auto rc = work.coloring.init(view(pattern));
        if (rc != MATX_OK)
            return rc;
        return work.solve(pattern, fn, nullptr, ctx, x, options ? *options : defaults(), info);
    });
}
matx_status_t matx_continuation_d_i8(matx_int_t n, matx_parametric_d_t fn, void* ctx, double start,
                                     double end, matx_int_t steps, double* x,
                                     const matx_nonlinear_options_t* options, matx_nonlinear_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        if (!fn || !x || !info || n <= 0 || steps <= 0 || steps == MATX_INT_MAX || !std::isfinite(start) ||
            !std::isfinite(end))
            return MATX_ERR_INVALID_ARG;
        Vec state(x, x + n);
        auto o = options ? *options : defaults();
        for (matx_int_t k = 0; k <= steps; k++) {
            double t = std::lerp(start, end, double(k) / steps);
            auto st = nonlinear(
                n, [&](const Vec& v, Vec& y) { return fn(ctx, n, t, v.data(), y.data()); }, nullptr, nullptr,
                state.data(), o, *info);
            if (st != MATX_OK)
                return st;
        }
        std::copy(state.begin(), state.end(), x);
        return MATX_OK;
    });
}
matx_status_t matx_step_options_default_i8(matx_step_options_t* o)
{
    return guarded([&]() -> matx_status_t {
        if (!o)
            return MATX_ERR_INVALID_ARG;
        *o = step_defaults();
        return MATX_OK;
    });
}
matx_status_t matx_dae_consistent_d_i8(matx_int_t n, matx_dae_d_t fn, void* ctx, double t,
                                       const bool* differential, double* x, double* dx,
                                       const matx_nonlinear_options_t* opts, matx_nonlinear_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        return consistent(n, fn, ctx, t, differential, x, dx, opts ? *opts : defaults(), info);
    });
}
matx_status_t matx_dae_step_d_i8(matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx, double t,
                                 double h, const double* previous, double previous_h, double* x, double* dx,
                                 const matx_step_options_t* options)
{
    return guarded([&]() -> matx_status_t {
        return dae_step(n, fn, jac, ctx, t, h, previous, previous_h, x, dx,
                        options ? *options : step_defaults());
    });
}
matx_status_t matx_ode_step_d_i8(matx_int_t n, matx_ode_d_t fn, void* ctx, double t, double h,
                                 const double* previous, double previous_h, double* x,
                                 const matx_step_options_t* options)
{
    return guarded([&]() -> matx_status_t {
        return ode_step(n, fn, ctx, t, h, previous, previous_h, x, options ? *options : step_defaults());
    });
}
matx_status_t matx_dae_integrate_d_i8(matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx,
                                      matx_event_d_t event, double t, double end, double h, double atol,
                                      double rtol, matx_int_t max_steps, double* x, double* dx,
                                      const matx_step_options_t* options, matx_time_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        return integrate(n, fn, jac, ctx, event, t, end, h, atol, rtol, max_steps, x, dx,
                         options ? *options : step_defaults(), info);
    });
}

matx_status_t matx_dae_integrate_ex_d_i8(matx_int_t n, matx_dae_d_t fn, matx_dae_jac_d_t jac, void* ctx,
                                         matx_event_d_t event, double t, double end, double h, double atol,
                                         double rtol, double event_xtol, matx_int_t max_steps, double* x,
                                         double* dx, const matx_step_options_t* options,
                                         matx_time_result_t* info)
{
    return guarded([&]() -> matx_status_t {
        return integrate(n, fn, jac, ctx, event, t, end, h, atol, rtol, max_steps, x, dx,
                         options ? *options : step_defaults(), info, event_xtol);
    });
}
