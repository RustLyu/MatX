#include <matx/matx_simulation.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using I = matx_int_t;
using Clock = std::chrono::steady_clock;

// Periodic network with a nonlinear shunt. The changing load has an exact
// uniform solution. Carry the previous solution into the next load step.
static matx_status_t residual(void* ctx, I n, const double* x, double* y)
{
    const double load = *static_cast<double*>(ctx);
    for (I i = 0; i < n; ++i)
        y[i] = (3 + x[i] * x[i]) * x[i] - x[(i + n - 1) % n] - x[(i + 1) % n] - load;
    return MATX_OK;
}

static matx_status_t jacobian(void*, I n, const double* x, I, double* vals)
{
    for (I i = 0; i < n; ++i) {
        vals[3 * i] = vals[3 * i + 2] = -1;
        vals[3 * i + 1] = 3 + 3 * x[i] * x[i];
    }
    return MATX_OK;
}

// Unit voltages, lossless lines to two neighbors and a reference bus at
// zero angle. Only active power balance is solved at the non-reference buses.
static double injection(I i, I n, const double* theta)
{
    return std::sin(theta[i]) + std::sin(theta[i] - theta[(i + n - 1) % n]) +
           std::sin(theta[i] - theta[(i + 1) % n]);
}

static matx_status_t mismatch(void* ctx, I n, const double* theta, double* y)
{
    auto p = static_cast<const double*>(ctx);
    for (I i = 0; i < n; ++i)
        y[i] = injection(i, n, theta) - p[i];
    return MATX_OK;
}

static matx_status_t angle_jacobian(void*, I n, const double* theta, I, double* vals)
{
    for (I i = 0; i < n; ++i) {
        double left = std::cos(theta[i] - theta[(i + n - 1) % n]);
        double right = std::cos(theta[i] - theta[(i + 1) % n]);
        vals[3 * i] = -left;
        vals[3 * i + 1] = std::cos(theta[i]) + left + right;
        vals[3 * i + 2] = -right;
    }
    return MATX_OK;
}

int main(int argc, char** argv)
{
    bool power = argc == 2 && std::strcmp(argv[1], "--power-flow") == 0;
    if (argc > 1 && !power)
        return 1;
    auto fn = power ? mismatch : residual;
    auto jac = power ? angle_jacobian : jacobian;
    constexpr I n = 2048;
    std::vector<I> rows, cols;
    for (I i = 0; i < n; ++i)
        for (I d = -1; d <= 1; ++d) {
            rows.push_back(i);
            cols.push_back((i + n + d) % n);
        }
    auto alloc = matx_alloc_default();
    auto solver = matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, alloc);
    if (!solver.vt.solve_ex_d || !solver.vt.refactor_csc_d_i8) {
        std::puts("KLU unavailable");
        return 77;
    }
    matx_coo_d_t a{};
    if (matx_coo_sparse_d_create(&alloc, &a, n, n, 3 * n, rows.data(), cols.data(), nullptr))
        return 1;
    std::puts("mode,setup_us,steps,p50_us,p95_us,evaluations,jacobians,max_error");
    for (int mode = 0; mode < 3; ++mode) {
        matx_sparse_newton_plan_d_t plan{};
        auto start = Clock::now();
        if (mode && matx_sparse_newton_plan_create_d(&solver, a, &plan))
            return 2;
        double setup = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        std::vector<double> x(n, power ? 0. : 1.), samples, target(n), loads(n);
        I evaluations = 0, jacobians = 0;
        double error = 0;
        for (int step = 1; step <= 105; ++step) {
            if (power) {
                for (I i = 0; i < n; ++i)
                    target[i] = .15 * std::sin(.13 * i + .2 * step);
                for (I i = 0; i < n; ++i)
                    loads[i] = injection(i, n, target.data());
            } else {
                std::fill(target.begin(), target.end(), 1 + .05 * std::sin(.2 * step));
                loads[0] = target[0] * (1 + target[0] * target[0]);
            }
            matx_nonlinear_result_t info{};
            start = Clock::now();
            auto rc = plan ? matx_sparse_newton_plan_solve_d(plan, fn, mode == 2 ? jac : nullptr,
                                                             loads.data(), x.data(), nullptr, &info)
                           : matx_sparse_newton_d(&solver, a, fn, loads.data(), x.data(), nullptr, &info);
            double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            if (rc || !info.converged)
                return 3;
            for (I i = 0; i < n; ++i) {
                if (!std::isfinite(x[i]) || std::abs(x[i] - target[i]) > 1e-8)
                    return 4;
                error = std::max(error, std::abs(x[i] - target[i]));
            }
            if (step > 5) {
                samples.push_back(us);
                evaluations += info.evaluations;
                jacobians += info.jacobians;
            }
        }
        std::sort(samples.begin(), samples.end());
        std::printf("%s,%.2f,%zu,%.2f,%.2f,%lld,%lld,%.3g\n", mode == 0 ? "one-shot" : mode == 1 ? "plan-fd" : "plan-analytic",
                    mode ? setup : 0., samples.size(), samples[49], samples[94],
                    (long long)evaluations, (long long)jacobians, error);
        matx_sparse_newton_plan_destroy_d(&plan);
    }
    matx_coo_sparse_d_destroy(&alloc, a);
}
