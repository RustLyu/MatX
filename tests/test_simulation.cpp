#include "matx_test_harness.h"
#include "matx/matx_simulation.h"
#include "matx/matx_types_internal.h"
#include <cmath>
#include <algorithm>
#include <vector>
namespace
{
using I = matx_int_t;
using C = matx_complex_d_t;
struct Data {
    matx_alloc_t alloc = matx_alloc_default();
    matx_coo_d_t a{};
    matx_coo_z_t z{};
    Data(I m, I n, I nnz, I* r, I* c, double* vals)
    {
        matx_coo_sparse_d_create(&alloc, &a, m, n, nnz, r, c, vals);
        matx_coo_sparse_z_create(&alloc, &z, m, n, nnz, r, c, nullptr);
        if (z)
            for (I i = 0; i < nnz; i++)
                z->values[i] = {vals[i], 0};
    }
    ~Data()
    {
        if (a)
            matx_coo_sparse_d_destroy(&alloc, a);
        if (z)
            matx_coo_sparse_z_destroy(&alloc, z);
    }
};
} // namespace
TEST(simulation, inverse_queries_and_low_rank)
{
    I r[] = {0, 1}, c[] = {0, 1};
    double d[] = {2, 4};
    Data m(2, 2, 2, r, c, d);
    auto ls = matx_sparse_linsolve_default(m.alloc);
    double x[] = {2, 3}, rhs[] = {4, 12}, res[2], error = 0;
    ASSERT_EQ(matx_sparse_residual_d(m.a, x, rhs, res, &error), MATX_OK);
    EXPECT_EQ(error, 0.);
    double rs[2], cs[2];
    ASSERT_EQ(matx_sparse_equilibrate_d(m.a, rs, cs), MATX_OK);
    EXPECT_EQ(rs[1], .25);
    if (!ls.vt.solve_ex_d)
        return;
    matx_factor_sparse_d_t f{};
    ASSERT_EQ(matx_factor_csc_d(&ls, m.a, &f), MATX_OK);
    double in_place[] = {4, 12};
    ASSERT_EQ(matx_solve_csc_d_factor_mrhs(&ls, &f, MATX_NO_TRANS, 2, 1, in_place, in_place), MATX_OK);
    EXPECT_NEAR(in_place[0], 2, 1e-12);
    EXPECT_NEAR(in_place[1], 3, 1e-12);
    double out[4] = {};
    ASSERT_EQ(matx_sparse_inverse_diag_d(&ls, &f, 2, out), MATX_OK);
    EXPECT_EQ(out[0], .5);
    EXPECT_EQ(out[1], .25);
    I ii[] = {1, 0, 0}, jj[] = {0, 0, 1};
    ASSERT_EQ(matx_sparse_inverse_selected_d(&ls, &f, 2, 3, ii, jj, out), MATX_OK);
    EXPECT_EQ(out[0], 0.);
    EXPECT_EQ(out[1], .5);
    EXPECT_EQ(out[2], 0.);
    ASSERT_EQ(matx_sparse_inverse_columns_d(&ls, &f, 2, 2, r, out), MATX_OK);
    EXPECT_EQ(out[3], .25);
    double u[] = {1, 0, 0, 1};
    ASSERT_EQ(matx_solve_low_rank_update_d(&ls, &f, 2, 2, u, u, 1, rhs, out), MATX_OK);
    EXPECT_NEAR(out[0], 4. / 3, 1e-12);
    EXPECT_NEAR(out[1], 12. / 5, 1e-12);
    EXPECT_EQ(matx_solve_rank1_update_d(&ls, &f, 2, u, u, -2, rhs, out), MATX_ERR_INTERNAL);
    EXPECT_NEAR(out[0], 4. / 3, 1e-12);
    matx_factor_csc_d_destroy(&ls, &f);
    if (!ls.vt.solve_ex_z)
        return;
    matx_factor_sparse_z_t zf{};
    ASSERT_EQ(matx_factor_csc_z(&ls, m.z, &zf), MATX_OK);
    C v[] = {{0, 1}, {}}, b[] = {{3, 0}, {4, 0}}, one{1, 0}, y[2];
    ASSERT_EQ(matx_solve_rank1_update_z(&ls, &zf, 2, v, v, one, b, y), MATX_OK);
    EXPECT_NEAR(y[0].real, 1, 1e-12);
    matx_factor_csc_z_destroy(&ls, &zf);
}
TEST(simulation, graph_structure)
{
    I r[] = {0, 1, 1, 2, 3}, c[] = {1, 0, 2, 2, 3}, labels[4], n = 0;
    matx_pattern_view_t p{4, 4, 5, r, c};
    ASSERT_EQ(matx_connected_components(p, labels, &n), MATX_OK);
    EXPECT_EQ(n, 2);
    ASSERT_EQ(matx_strongly_connected_components(p, labels, &n), MATX_OK);
    EXPECT_EQ(n, 3);
    EXPECT_EQ(labels[0], labels[1]);
    I q[4], s[4], rb[7], cb[7];
    for (auto kind : {MATX_GRAPH_AMD, MATX_GRAPH_COLAMD, MATX_GRAPH_RCM}) {
        auto st = matx_sparse_order(p, kind, q);
        if (kind != MATX_GRAPH_RCM && st == MATX_ERR_NOT_SUPPORTED)
            continue;
        ASSERT_EQ(st, MATX_OK);
        std::sort(q, q + 4);
        for (I i = 0; i < 4; i++)
            EXPECT_EQ(q[i], i);
    }
    auto st = matx_sparse_structural_rank(p, &n);
    if (st == MATX_ERR_NOT_SUPPORTED)
        return;
    ASSERT_EQ(st, MATX_OK);
    EXPECT_EQ(n, 4);
    ASSERT_EQ(matx_sparse_btf(p, q, s, rb, &n), MATX_OK);
    EXPECT_EQ(rb[n], 4);
    matx_pattern_view_t rect{3, 2, 2, r, c};
    ASSERT_EQ(matx_sparse_maximum_matching(rect, q, s, &n), MATX_OK);
    EXPECT_EQ(n, 2);
    EXPECT_EQ(q[2], -1);
    EXPECT_EQ(s[0], 1);
    ASSERT_EQ(matx_sparse_dmperm(rect, q, s, rb, cb, &n), MATX_OK);
    EXPECT_EQ(rb[n], 3);
    EXPECT_EQ(cb[n], 2);
}
TEST(simulation, reusable_qr)
{
    I r[] = {0, 1, 2, 2}, c[] = {0, 1, 0, 1};
    double v[] = {1, 1, 1, 1};
    Data m(3, 2, 4, r, c, v);
    matx_decomp_d_t f{};
    auto st = matx_sparse_qr_factor_d(m.a, &f);
    if (st == MATX_ERR_NOT_SUPPORTED)
        return;
    ASSERT_EQ(st, MATX_OK);
    double b[] = {1, 2, 3, 2, -1, 1}, y[4];
    ASSERT_EQ(matx_sparse_factor_solve_d(f, 2, b, y), MATX_OK);
    EXPECT_NEAR(y[0], 1, 1e-12);
    EXPECT_NEAR(y[1], 2, 1e-12);
    EXPECT_NEAR(y[3], -1, 1e-12);
    ASSERT_EQ(matx_sparse_factor_solve_d(f, 1, b, b), MATX_OK);
    EXPECT_NEAR(b[1], 2, 1e-12);
    matx_sparse_decomp_destroy_d(&f);
    matx_decomp_z_t zf{};
    m.z->values[0] = {0, 1};
    ASSERT_EQ(matx_sparse_qr_factor_z(m.z, &zf), MATX_OK);
    C z[] = {{0, 1}, {2, 0}, {3, 0}}, w[2];
    ASSERT_EQ(matx_sparse_factor_solve_z(zf, 1, z, w), MATX_OK);
    EXPECT_NEAR(w[0].real, 1, 1e-12);
    EXPECT_NEAR(w[1].real, 2, 1e-12);
    EXPECT_NEAR(w[0].imag, 0, 1e-12);
    matx_sparse_decomp_destroy_z(&zf);
}
TEST(simulation, ldl_inertia)
{
    I r[] = {0, 1}, c[] = {0, 1};
    double d[] = {2, -4};
    Data m(2, 2, 2, r, c, d);
    matx_decomp_d_t f{};
    auto rc = matx_sparse_ldl_factor_d(m.a, &f);
    if (rc == MATX_ERR_NOT_SUPPORTED)
        return;
    ASSERT_EQ(rc, MATX_OK);
    matx_inertia_t inertia{};
    ASSERT_EQ(matx_sparse_inertia_d(f, &inertia), MATX_OK);
    EXPECT_EQ(inertia.positive, 1);
    EXPECT_EQ(inertia.negative, 1);
    double y[2];
    ASSERT_EQ(matx_sparse_factor_solve_d(f, 1, d, y), MATX_OK);
    EXPECT_NEAR(y[1], 1, 1e-12);
    matx_sparse_decomp_destroy_d(&f);
    matx_decomp_z_t zf{};
    ASSERT_EQ(matx_sparse_ldl_factor_z(m.z, &zf), MATX_OK);
    ASSERT_EQ(matx_sparse_inertia_z(zf, &inertia), MATX_OK);
    EXPECT_EQ(inertia.negative, 1);
    C b[] = {{0, 2}, {4, 0}}, z[2];
    ASSERT_EQ(matx_sparse_factor_solve_z(zf, 1, b, z), MATX_OK);
    EXPECT_NEAR(z[0].imag, 1, 1e-12);
    matx_sparse_decomp_destroy_z(&zf);
}
TEST(simulation, exponential_action)
{
    I r[] = {0, 1}, c[] = {1, 0};
    double d[] = {-1, 1}, v[] = {1, 0};
    Data m(2, 2, 2, r, c, d);
    ASSERT_EQ(matx_sparse_expm_multiply_d(m.a, 2., v, v, 1e-13, 100), MATX_OK);
    EXPECT_NEAR(v[0], std::cos(2.), 1e-12);
    EXPECT_NEAR(v[1], std::sin(2.), 1e-12);
    matx_linear_operator_z_t op{};
    ASSERT_EQ(matx_operator_from_coo_z(m.z, &op), MATX_OK);
    C x[] = {{0, 1}, {0, 0}};
    ASSERT_EQ(matx_operator_expm_multiply_z(op, -2., x, x, 1e-13, 100), MATX_OK);
    EXPECT_NEAR(x[1].imag, -std::sin(2.), 1e-12);
    matx_operator_destroy_z(&op);
}
namespace
{
matx_status_t system_f(void*, I, const double* x, double* r)
{
    r[0] = x[0] * x[0] - 2;
    r[1] = x[1] * x[1] - 3;
    return MATX_OK;
}
matx_status_t system_j(void*, I, const double* x, double* j)
{
    j[0] = 2 * x[0];
    j[1] = j[2] = 0;
    j[3] = 2 * x[1];
    return MATX_OK;
}
matx_status_t decay(void*, I, double, const double* x, double* out)
{
    out[0] = -x[0];
    return MATX_OK;
}
matx_status_t dae(void*, I, double, const double* x, const double* d, double* out)
{
    out[0] = d[0] + x[1];
    out[1] = x[1] - x[0];
    return MATX_OK;
}
matx_status_t dae_j(void*, I, double, const double*, const double*, double cj, double* j)
{
    j[0] = cj;
    j[1] = -1;
    j[2] = j[3] = 1;
    return MATX_OK;
}
} // namespace
TEST(simulation, jacobians_and_nonlinear_solvers)
{
    I r[] = {0, 1}, color[2], n;
    double v[] = {1, 1};
    Data m(2, 2, 2, r, r, v);
    ASSERT_EQ(matx_jacobian_coloring({2, 2, 2, r, r}, color, &n), MATX_OK);
    EXPECT_EQ(n, 1);
    double x[] = {1, 2}, j[4], err, action[2];
    I row, col;
    ASSERT_EQ(matx_jacobian_fd_d(2, system_f, nullptr, x, 0, j), MATX_OK);
    EXPECT_NEAR(j[3], 4, 1e-8);
    ASSERT_EQ(matx_jacobian_check_d(2, system_f, system_j, nullptr, x, 0, &err, &row, &col), MATX_OK);
    EXPECT_NEAR(err, 0, 1e-8);
    ASSERT_EQ(matx_jacobian_vector_product_d(2, system_f, nullptr, x, v, 0, action), MATX_OK);
    EXPECT_NEAR(action[1], 4, 1e-8);
    ASSERT_EQ(matx_sparse_jacobian_fd_d(m.a, system_f, nullptr, x, 0), MATX_OK);
    EXPECT_NEAR(m.a->values[0], 2, 1e-8);
    matx_nonlinear_options_t o{};
    matx_nonlinear_result_t info{};
    matx_nonlinear_options_default(&o);
    auto ls = matx_sparse_linsolve_default(m.alloc);
    if (ls.vt.solve_ex_d) {
        ASSERT_EQ(matx_sparse_newton_d(&ls, m.a, system_f, nullptr, x, &o, &info), MATX_OK);
        EXPECT_NEAR(x[1], std::sqrt(3.), 1e-8);
    }
    for (auto method : {MATX_NEWTON, MATX_DAMPED_NEWTON, MATX_BROYDEN, MATX_NEWTON_KRYLOV}) {
        o.method = method;
        x[0] = 1;
        x[1] = 2;
        ASSERT_EQ(matx_nonlinear_solve_d(2, system_f, method == MATX_NEWTON ? system_j : nullptr, nullptr, x,
                                         &o, &info),
                  MATX_OK);
        EXPECT_NEAR(x[0], std::sqrt(2.), 1e-8);
        EXPECT_NEAR(x[1], std::sqrt(3.), 1e-8);
    }
    for (auto method : {MATX_FIXED_POINT, MATX_ANDERSON}) {
        o.method = method;
        o.max_iterations = 80;
        double a = 0;
        ASSERT_EQ(matx_nonlinear_solve_d(
                      1,
                      [](void*, I, const double* u, double* y) {
                          *y = .5 * (*u + 2);
                          return MATX_OK;
                      },
                      nullptr, nullptr, &a, &o, &info),
                  MATX_OK);
        EXPECT_NEAR(a, 2, 1e-8);
    }
    double a = 1;
    ASSERT_EQ(matx_continuation_d(
                  1,
                  [](void*, I, double t, const double* u, double* y) {
                      *y = *u * *u - t;
                      return MATX_OK;
                  },
                  nullptr, 1, 4, 4, &a, nullptr, &info),
              MATX_OK);
    EXPECT_NEAR(a, 2, 1e-8);
}
TEST(simulation, integrators)
{
    matx_step_options_t o{};
    matx_step_options_default(&o);
    for (auto method : {MATX_BACKWARD_EULER, MATX_TRAPEZOID, MATX_THETA, MATX_BDF2, MATX_TR_BDF2, MATX_RK4,
                        MATX_ROSENBROCK_EULER, MATX_RADAU_IIA}) {
        o.method = method;
        double x = 1, previous = std::exp(.01);
        ASSERT_EQ(matx_ode_step_d(1, decay, nullptr, 0, .01, &previous, .01, &x, &o), MATX_OK);
        EXPECT_NEAR(x, std::exp(-.01),
                    method == MATX_BACKWARD_EULER || method == MATX_ROSENBROCK_EULER ? 6e-5 : 1e-6);
    }
    double x[] = {1, 0}, dx[] = {0, 0};
    bool differential[] = {true, false};
    matx_nonlinear_result_t info{};
    ASSERT_EQ(matx_dae_consistent_d(2, dae, nullptr, 0, differential, x, dx, nullptr, &info), MATX_OK);
    EXPECT_NEAR(dx[0], -1, 1e-8);
    EXPECT_NEAR(x[1], 1, 1e-8);
    o.method = MATX_TRAPEZOID;
    matx_time_result_t result{};
    EXPECT_EQ(
        matx_dae_integrate_d(2, dae, dae_j, nullptr, nullptr, 0, 2, 1, 1e-8, 1e-8, 1, x, dx, &o, &result),
        MATX_ERR_INTERNAL);
    EXPECT_EQ(result.rejected, 1);
    EXPECT_EQ(x[0], 1.);
    ASSERT_EQ(matx_dae_integrate_d(
                  2, dae, dae_j, nullptr,
                  [](void*, I, double, const double* state, double* g) {
                      *g = state[0] - .5;
                      return MATX_OK;
                  },
                  0, 2, .5, 1e-7, 1e-7, 500, x, dx, &o, &result),
              MATX_OK);
    EXPECT_EQ(result.event, true);
    EXPECT_NEAR(result.time, std::log(2.), 1e-5);
    EXPECT_NEAR(x[0], .5, 1e-8);
    EXPECT_NEAR(x[1], x[0], 1e-8);
}

TEST(simulation, scaled_actions_and_updates)
{
    I r[] = {1, 2, 3}, c[] = {0, 1, 2};
    double a[] = {1e-12, 1, 1e12}, x[] = {1, 0, 0, 0}, y[4]{};
    Data m(4, 4, 3, r, c, a);
    ASSERT_EQ(matx_sparse_expm_multiply_d(m.a, 1, x, y, 1e-10, 100), MATX_OK);
    EXPECT_NEAR(y[3], 1. / 6, 1e-12);
    C z[] = {{0, 1}, {}, {}, {}};
    ASSERT_EQ(matx_sparse_expm_multiply_z(m.z, 1, z, z, 1e-10, 100), MATX_OK);
    EXPECT_NEAR(z[3].imag, 1. / 6, 1e-12);

    double tiny = 1e-320, row, col;
    Data t(1, 1, 1, c, c, &tiny);
    ASSERT_EQ(matx_sparse_equilibrate_d(t.a, &row, &col), MATX_OK);
    EXPECT_NEAR(tiny * row * col, 1., 1e-12);
    ASSERT_EQ(matx_sparse_equilibrate_z(t.z, &row, &col), MATX_OK);
    EXPECT_NEAR(tiny * row * col, 1., 1e-12);
    Data id(1, 1, 1, c, c, x);
    auto ls = matx_sparse_linsolve_default(id.alloc);
    if (ls.vt.solve_ex_d) {
        matx_factor_sparse_d_t f{};
        ASSERT_EQ(matx_factor_csc_d(&ls, id.a, &f), MATX_OK);
        ASSERT_EQ(matx_solve_rank1_update_d(&ls, &f, 1, x, x, 1e16, x, y), MATX_OK);
        EXPECT_NEAR(y[0] * 1e16, 1., 1e-12);
        matx_factor_csc_d_destroy(&ls, &f);
    }
    if (ls.vt.solve_ex_z) {
        C one{1, 0}, b{0, 1}, out{};
        matx_factor_sparse_z_t f{};
        ASSERT_EQ(matx_factor_csc_z(&ls, id.z, &f), MATX_OK);
        ASSERT_EQ(matx_solve_low_rank_update_z(&ls, &f, 1, 1, &one, &one, {1e16, 0}, &b, &out), MATX_OK);
        EXPECT_NEAR(out.imag * 1e16, 1., 1e-12);
        matx_factor_csc_z_destroy(&ls, &f);
    }
}
TEST(simulation, jvp_ignores_inactive_scale)
{
    double x[] = {1e12, 0}, v[] = {0, 1}, y[2]{};
    auto f = [](void*, I, const double* u, double* out) {
        out[0] = std::sin(u[0]);
        out[1] = std::sin(u[1]);
        return MATX_OK;
    };
    ASSERT_EQ(matx_jacobian_vector_product_d(2, f, nullptr, x, v, 0, y), MATX_OK);
    EXPECT_NEAR(y[1], 1., 1e-9);
}

TEST(simulation, adaptive_retry_and_event_tolerance)
{
    matx_step_options_t o{};
    matx_step_options_default(&o);
    o.method = MATX_BACKWARD_EULER;
    // The first trial has a singular Newton matrix at h=1. Two shorter steps are solvable.
    auto growth = [](void*, I, double, const double* x, const double* dx, double* y) {
        *y = *dx - *x;
        return MATX_OK;
    };
    auto jac = [](void*, I, double, const double*, const double*, double cj, double* y) {
        *y = cj - 1.;
        return MATX_OK;
    };
    auto event = [](void*, I, double t, const double*, double* g) {
        *g = t - .37;
        return MATX_OK;
    };
    matx_time_result_t info{};
    double x = 1, dx = 1;
    ASSERT_EQ(matx_dae_integrate_ex_d(1, growth, jac, nullptr, event, 0, 1, 1, 1., 0., 1e-7, 50, &x, &dx, &o,
                                      &info),
              MATX_OK);
    EXPECT_EQ(info.event, true);
    EXPECT_EQ(info.rejected > 0, true);
    EXPECT_NEAR(info.time, .37, 1e-7);
    auto fail = [](void*, I, double, const double*, const double*, double*) { return MATX_ERR_INTERNAL; };
    EXPECT_EQ(
        matx_dae_integrate_d(1, fail, nullptr, nullptr, nullptr, 0, 1, 1, 1., 0., 50, &x, &dx, &o, &info),
        MATX_ERR_INTERNAL);
    EXPECT_EQ(info.rejected, 0);
}

namespace
{
struct NewtonProbe {
    matx_sparse_linsolve_vtable_t backend;
    int factors = 0, updates = 0;
    bool fail_update = false;
};
thread_local NewtonProbe probe;

matx_status_t scaled_residual(void* ctx, I, const double* x, double* r)
{
    double a = *static_cast<double*>(ctx);
    r[0] = a * x[0] + x[1] - 5;
    r[1] = 2 * x[1] - 4;
    return MATX_OK;
}
matx_status_t scaled_jac(void* ctx, I n, const double*, I nnz, double* values)
{
    if (n != 2 || nnz != 3)
        return MATX_ERR_INVALID_ARG;
    values[0] = 1;
    values[1] = 2;
    values[2] = *static_cast<double*>(ctx);
    return MATX_OK;
}
} // namespace

TEST(simulation, sparse_newton_plan_reuses_symbolic_and_recovers)
{
    auto ls = matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, matx_alloc_default());
    matx_sparse_newton_plan_d_t plan{};
    {
        I rows[]{0, 1, 0}, cols[]{1, 1, 0};
        double values[]{9, 8, 7};
        Data m(2, 2, 3, rows, cols, values);
        auto unsupported = ls;
        unsupported.vt.solve_ex_d = nullptr;
        ASSERT_EQ(matx_sparse_newton_plan_create_d(&unsupported, m.a, &plan), MATX_ERR_NOT_SUPPORTED);
        if (!ls.vt.solve_ex_d || !ls.vt.refactor_csc_d_i8)
            return;
        probe = NewtonProbe{ls.vt};
        ls.vt.factor_csc_d_i8 = [](const matx_alloc_t* alloc, matx_coo_d_t a, matx_factor_sparse_d_t* f) {
            ++probe.factors;
            return probe.backend.factor_csc_d_i8(alloc, a, f);
        };
        ls.vt.refactor_csc_d_i8 = [](const matx_alloc_t* alloc, matx_coo_d_t a, matx_factor_sparse_d_t* f) {
            ++probe.updates;
            if (probe.fail_update)
                return MATX_ERR_INTERNAL;
            return probe.backend.refactor_csc_d_i8(alloc, a, f);
        };
        ASSERT_EQ(matx_sparse_newton_plan_create_d(&ls, m.a, &plan), MATX_OK);
        EXPECT_EQ(matx_sparse_newton_plan_create_d(&ls, m.a, &plan), MATX_ERR_INVALID_ARG);
    }
    ls = {};
    matx_nonlinear_result_t info{};
    double x[]{0, 0}, a = 3;
    ASSERT_EQ(matx_sparse_newton_plan_solve_d(plan, scaled_residual, scaled_jac, &a, x, nullptr, &info), MATX_OK);
    EXPECT_EQ(info.evaluations, 2);
    EXPECT_NEAR(x[0], 1, 1e-12);
    EXPECT_NEAR(x[1], 2, 1e-12);
    EXPECT_EQ(probe.factors, 1);
    EXPECT_EQ(probe.updates, 0);
    a = 6;
    ASSERT_EQ(matx_sparse_newton_plan_solve_d(plan, scaled_residual, nullptr, &a, x, nullptr, &info), MATX_OK);
    EXPECT_NEAR(x[0], .5, 1e-9);
    EXPECT_EQ(probe.factors, 1);
    EXPECT_EQ(probe.updates, 1);
    a = 12;
    auto fail = [](void*, I, const double*, I, double*) { return MATX_ERR_INVALID_ARG; };
    EXPECT_EQ(matx_sparse_newton_plan_solve_d(plan, scaled_residual, fail, &a, x, nullptr, &info),
              MATX_ERR_INVALID_ARG);
    EXPECT_NEAR(x[0], .5, 1e-9);
    probe.fail_update = true;
    ASSERT_EQ(matx_sparse_newton_plan_solve_d(plan, scaled_residual, scaled_jac, &a, x, nullptr, &info), MATX_OK);
    EXPECT_EQ(probe.factors, 2);
    EXPECT_EQ(probe.updates, 2);
    EXPECT_NEAR(x[0], .25, 1e-12);
    ASSERT_EQ(matx_sparse_newton_plan_destroy_d(&plan), MATX_OK);
    EXPECT_TRUE(!plan);
    EXPECT_EQ(matx_sparse_newton_plan_destroy_d(&plan), MATX_OK);
}

TEST(simulation, sparse_newton_plan_without_refactor)
{
    I rows[]{0, 1};
    double values[]{1, 1};
    Data m(2, 2, 2, rows, rows, values);
    auto ls = matx_sparse_linsolve_default(m.alloc);
    if (!ls.vt.solve_ex_d)
        return;
    ls.vt.refactor_csc_d_i8 = nullptr;
    matx_sparse_newton_plan_d_t plan{};
    I repeated[]{0, 0};
    Data invalid(2, 2, 2, repeated, repeated, values);
    EXPECT_EQ(matx_sparse_newton_plan_create_d(&ls, invalid.a, &plan), MATX_ERR_INVALID_ARG);
    EXPECT_TRUE(!plan);
    ASSERT_EQ(matx_sparse_newton_plan_create_d(&ls, m.a, &plan), MATX_OK);
    matx_nonlinear_result_t info{};
    double x[]{1, 2};
    matx_nonlinear_options_t options{};
    ASSERT_EQ(matx_nonlinear_options_default(&options), MATX_OK);
    options.max_iterations = 1;
    EXPECT_EQ(matx_sparse_newton_plan_solve_d(plan, system_f, nullptr, nullptr, x, &options, &info),
              MATX_ERR_INTERNAL);
    EXPECT_TRUE(!info.converged);
    EXPECT_EQ(x[0], 1.);
    EXPECT_EQ(x[1], 2.);
    auto invalid_jac = [](void*, I, const double*, I, double* vals) {
        vals[0] = NAN;
        vals[1] = 1;
        return MATX_OK;
    };
    EXPECT_EQ(matx_sparse_newton_plan_solve_d(plan, system_f, invalid_jac, nullptr, x, nullptr, &info),
              MATX_ERR_INTERNAL);
    ASSERT_EQ(matx_sparse_newton_plan_solve_d(plan, system_f, nullptr, nullptr, x, nullptr, &info), MATX_OK);
    EXPECT_TRUE(info.converged);
    EXPECT_NEAR(x[0], std::sqrt(2.), 1e-8);
    EXPECT_NEAR(x[1], std::sqrt(3.), 1e-8);
    EXPECT_EQ(m.a->values[0], 1.);
    ASSERT_EQ(matx_sparse_newton_plan_destroy_d(&plan), MATX_OK);
}
