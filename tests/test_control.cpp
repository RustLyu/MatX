#include "matx_test_harness.h"
#include "matx/matx_signal.h"
#include "matx/matx_control.h"
#include "matx/matx_optimization.h"
#include "matx/matx_reduction.h"
#include "matx/matx_block_sparse.h"
#include <complex>
#include <numbers>
#include <vector>
using I = matx_int_t;
using C = matx_complex_d_t;
TEST(control, continuous_and_discrete)
{
    double a[] = {-1, 0, 1, -2}, q[] = {1, 0, 0, 1}, x[4];
    ASSERT_EQ(matx_lyapunov_d(2, a, q, x), MATX_OK);
    EXPECT_NEAR(x[3], .25, 1e-12);
    EXPECT_NEAR(x[1], 1. / 12, 1e-12);
    EXPECT_NEAR(x[0], 7. / 12, 1e-12);
    double s[] = {.5, 0, .2, .3};
    ASSERT_EQ(matx_discrete_lyapunov_d(2, s, q, x), MATX_OK);
    for (I i = 0; i < 2; i++)
        for (I j = 0; j < 2; j++) {
            double r = q[i + 2 * j] - x[i + 2 * j];
            for (I k = 0; k < 2; k++)
                for (I l = 0; l < 2; l++)
                    r += s[i + 2 * k] * x[k + 2 * l] * s[j + 2 * l];
            EXPECT_NEAR(r, 0, 1e-12);
        }
    double b = 3, c[] = {1, 2};
    ASSERT_EQ(matx_sylvester_d(2, 1, a, &b, c, x), MATX_OK);
    EXPECT_NEAR(x[0], -.5, 1e-12);
    EXPECT_NEAR(x[1], 2., 1e-12);
    C z{-1, 2}, one{1, 0}, y;
    ASSERT_EQ(matx_lyapunov_z(1, &z, &one, &y), MATX_OK);
    EXPECT_NEAR(y.real, .5, 1e-12);
}
TEST(control, stabilizing_riccati)
{
    double one = 1, zero = 0, x, k;
    ASSERT_EQ(matx_care_d(1, 1, &zero, &one, &one, &one, &x, &k), MATX_OK);
    EXPECT_NEAR(x, 1, 1e-12);
    EXPECT_NEAR(k, 1, 1e-12);
    ASSERT_EQ(matx_dare_d(1, 1, &one, &one, &one, &one, &x, &k), MATX_OK);
    EXPECT_NEAR(x, (1 + std::sqrt(5.)) / 2, 1e-12);
    EXPECT_NEAR(k, x - 1, 1e-12);
    EXPECT_EQ(matx_dare_d(1, 1, &one, &one, &one, &zero, &x, &k), MATX_ERR_INVALID_ARG);
    C a{0, 1}, b{0, 1}, q{1, 0}, p, g;
    ASSERT_EQ(matx_care_z(1, 1, &a, &b, &q, &q, &p, &g), MATX_OK);
    EXPECT_NEAR(g.imag, -1, 1e-12);
}
TEST(control, frequency_and_balancing)
{
    double a[] = {-1, 0, 0, -10}, b[] = {1, 0}, c[] = {2, 0}, freq[] = {0, 1};
    C resp[2];
    ASSERT_EQ(matx_frequency_response_d(2, 1, 1, a, b, c, nullptr, nullptr, 2, freq, resp), MATX_OK);
    EXPECT_NEAR(resp[0].real, 2, 1e-12);
    EXPECT_NEAR(resp[1].imag, -1, 1e-12);
    double ar, br, cr, hsv[2];
    ASSERT_EQ(matx_balanced_truncation_d(2, 1, 1, 1, a, b, c, &ar, &br, &cr, hsv), MATX_OK);
    EXPECT_NEAR(ar, -1, 1e-12);
    EXPECT_NEAR(br * cr, 2, 1e-12);
    EXPECT_NEAR(hsv[0], 1, 1e-12);
    EXPECT_NEAR(hsv[1], 0, 1e-12);
    a[0] = 1;
    EXPECT_EQ(matx_balanced_truncation_d(2, 1, 1, 1, a, b, c, &ar, &br, &cr, hsv), MATX_ERR_INTERNAL);
}
TEST(control, matrix_functions)
{
    double a[] = {4, 0, 1, 4};
    C z[4];
    ASSERT_EQ(matx_sqrtm_d(2, a, z), MATX_OK);
    EXPECT_NEAR(z[2].real, .25, 1e-12);
    ASSERT_EQ(matx_logm_d(2, a, z), MATX_OK);
    EXPECT_NEAR(z[0].real, std::log(4.), 1e-12);
    EXPECT_NEAR(z[2].real, .25, 1e-12);
    a[0] = -4;
    ASSERT_EQ(matx_sqrtm_d(1, a, z), MATX_OK);
    EXPECT_NEAR(z[0].imag, 2, 1e-12);
    EXPECT_EQ(matx_logm_d(1, a, z), MATX_ERR_INVALID_ARG);
}
TEST(signal, transform_lengths)
{
    for (I n : {1, 2, 7, 8, 10, 17}) {
        std::vector<C> x(n), out(n);
        std::vector<double> y(n), r(n);
        for (I i = 0; i < n; i++) {
            y[i] = std::sin(.2 * i);
            x[i] = {y[i], double(i % 3)};
        }
        ASSERT_EQ(matx_fft_z(n, x.data(), out.data()), MATX_OK);
        for (I k = 0; k < n; k++) {
            std::complex<double> ref{};
            for (I j = 0; j < n; j++)
                ref += std::complex<double>(x[j].real, x[j].imag) *
                       std::polar(1., -2 * std::numbers::pi * k * j / n);
            EXPECT_NEAR(out[k].real, ref.real(), 1e-10);
            EXPECT_NEAR(out[k].imag, ref.imag(), 1e-10);
        }
        ASSERT_EQ(matx_ifft_z(n, out.data(), out.data()), MATX_OK);
        ASSERT_EQ(matx_rfft_d(n, y.data(), x.data()), MATX_OK);
        ASSERT_EQ(matx_irfft_d(n, x.data(), r.data()), MATX_OK);
        for (I i = 0; i < n; i++) {
            EXPECT_NEAR(out[i].real, y[i], 1e-11);
            EXPECT_NEAR(r[i], y[i], 1e-11);
        }
    }
}
TEST(signal, interpolation_root_and_quadrature)
{
    double x[] = {0, 1, 3, 4}, y[] = {0, 1, 1, 3}, q[] = {0, 2, 4}, z[3];
    for (auto kind : {MATX_INTERP_LINEAR, MATX_INTERP_NATURAL_CUBIC, MATX_INTERP_PCHIP}) {
        ASSERT_EQ(matx_interp1_d(kind, 4, x, y, 3, q, z), MATX_OK);
        EXPECT_NEAR(z[0], 0, 1e-12);
        EXPECT_NEAR(z[2], 3, 1e-12);
    }
    EXPECT_NEAR(z[1], 1, 1e-12);
    q[1] = -1;
    EXPECT_EQ(matx_interp1_d(MATX_INTERP_PCHIP, 4, x, y, 3, q, z), MATX_ERR_INVALID_ARG);
    auto f = [](void*, double t) { return t * t - 2; };
    for (auto kind : {MATX_ROOT_BISECTION, MATX_ROOT_BRENT, MATX_ROOT_SECANT}) {
        ASSERT_EQ(matx_root_d(kind, f, nullptr, 0, 2, 1e-12, 80, z), MATX_OK);
        EXPECT_NEAR(*z, std::sqrt(2.), 2e-12);
    }
    for (auto kind : {MATX_QUAD_TRAPEZOID, MATX_QUAD_SIMPSON, MATX_QUAD_GAUSS_LEGENDRE}) {
        ASSERT_EQ(matx_quadrature_d(kind, f, nullptr, 0, 1, 1000, z), MATX_OK);
        EXPECT_NEAR(*z, -5. / 3, kind == MATX_QUAD_TRAPEZOID ? 2e-7 : 1e-12);
    }
}
TEST(optimization, linear_and_nonlinear)
{
    double a[] = {1, 1}, b[] = {1, 3}, weights[] = {3, 1}, x = 0;
    I rank = 0;
    ASSERT_EQ(matx_weighted_lstsq_d(2, 1, a, b, weights, &x, &rank), MATX_OK);
    EXPECT_NEAR(x, 1.5, 1e-12);
    EXPECT_EQ(rank, 1);
    double id[] = {1, 0, 0, 1}, target = 2, out[2];
    ASSERT_EQ(matx_constrained_lstsq_d(2, 2, 1, id, b, a, &target, out), MATX_OK);
    EXPECT_NEAR(out[0], 0, 1e-12);
    EXPECT_NEAR(out[1], 2, 1e-12);
    matx_opt_result_t info{};
    double hi = 2;
    auto f = [](void*, I, const double* p, double* obj, double* g) {
        *obj = (*p - 3) * (*p - 3);
        *g = 2 * (*p - 3);
        return MATX_OK;
    };
    ASSERT_EQ(matx_minimize_bfgs_d(1, f, nullptr, nullptr, &hi, 1e-10, 100, &x, &info), MATX_OK);
    EXPECT_NEAR(x, 2, 1e-12);
    auto fun = [](void*, I, I, const double* p, double* res, double* j) {
        *res = *p * *p - 2;
        *j = 2 * *p;
        return MATX_OK;
    };
    ASSERT_EQ(matx_nonlinear_lstsq_d(1, 1, fun, nullptr, nullptr, nullptr, 1e-9, 100, &x, &info), MATX_OK);
    EXPECT_NEAR(x, std::sqrt(2.), 1e-9);
}
TEST(reduction, rectangular_least_squares)
{
    auto alloc = matx_alloc_default();
    I r[] = {0, 1, 2, 2}, c[] = {0, 1, 0, 1};
    double d[] = {1, 2, 1, 1};
    matx_coo_d_t a{};
    matx_linear_operator_d_t op{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &a, 3, 2, 4, r, c, d), MATX_OK);
    ASSERT_EQ(matx_operator_from_coo_d(a, &op), MATX_OK);
    double rhs[] = {1, 4, 4}, x[2];
    matx_ls_result_t info{};
    for (auto solve : {matx_lsqr_d, matx_lsmr_d}) {
        ASSERT_EQ(solve(op, rhs, 1e-11, 10, x, &info), MATX_OK);
        EXPECT_EQ(info.converged, true);
        EXPECT_NEAR(info.normal_residual_norm, 0, 1e-10);
        EXPECT_NEAR(x[0], 13. / 9, 1e-10);
        EXPECT_NEAR(x[1], 19. / 9, 1e-10);
    }
    double u[6], s[2], v[4], err[2];
    ASSERT_EQ(matx_svds_d(op, 2, 2, 1e-10, 5, u, s, v, err), MATX_OK);
    EXPECT_NEAR(s[0] * s[0], (7 + std::sqrt(13.)) / 2, 1e-10);
    EXPECT_NEAR(err[1], 0, 1e-10);
    matx_operator_destroy_d(&op);
    matx_coo_sparse_d_destroy(&alloc, a);
}
TEST(reduction, projection_phi_and_sensitivities)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_sparse_linsolve_default(alloc);
    I idx[] = {0, 1};
    double d[] = {-1, -2};
    matx_coo_d_t a{};
    matx_linear_operator_d_t op{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &a, 2, 2, 2, idx, idx, d), MATX_OK);
    ASSERT_EQ(matx_operator_from_coo_d(a, &op), MATX_OK);
    double b[] = {1, 1}, v[4], h[4], ar[4], br[2], cr[2], y[2];
    I actual = 0;
    for (auto method : {matx_arnoldi_d, matx_lanczos_d}) {
        ASSERT_EQ(method(op, b, 2, v, h, &actual), MATX_OK);
        ASSERT_EQ(actual, 2);
        ASSERT_EQ(matx_project_model_d(op, 1, 1, 2, b, b, v, ar, br, cr), MATX_OK);
        for (int k = 0; k < 4; k++)
            EXPECT_NEAR(ar[k], h[k], 1e-12);
        EXPECT_NEAR(br[0], std::sqrt(2.), 1e-12);
        EXPECT_NEAR(cr[1], 0, 1e-12);
    }
    ASSERT_EQ(matx_operator_phi_multiply_d(op, 1, 1, b, y, 1e-12, 100), MATX_OK);
    EXPECT_NEAR(y[0], 1 - std::exp(-1.), 1e-10);
    ASSERT_EQ(matx_operator_phi_multiply_d(op, 2, 0, b, y, 1e-12, 100), MATX_OK);
    EXPECT_NEAR(y[1], .5, 1e-12);
    if (ls.vt.solve_ex_d) {
        matx_factor_sparse_d_t f{};
        ASSERT_EQ(matx_factor_csc_d(&ls, a, &f), MATX_OK);
        ASSERT_EQ(matx_solve_sensitivity_d(&ls, &f, 2, b, op, nullptr, y), MATX_OK);
        EXPECT_NEAR(y[1], -1, 1e-12);
        ASSERT_EQ(matx_solve_adjoint_d(&ls, &f, 2, b, y), MATX_OK);
        EXPECT_NEAR(y[1], -.5, 1e-12);
        matx_factor_csc_d_destroy(&ls, &f);
    }
    matx_operator_destroy_d(&op);
    matx_coo_sparse_d_destroy(&alloc, a);
}
TEST(reduction, complex_and_bsr)
{
    auto alloc = matx_alloc_default();
    I r[] = {0, 1, 2, 2}, c[] = {0, 1, 2, 2};
    C d[] = {{0, 2}, {1, 0}, {2, 0}, {1, 0}}, one{1, 0}, zero{};
    matx_coo_z_t a{};
    matx_linear_operator_z_t op{};
    matx_bsr_z_t blocks{};
    ASSERT_EQ(matx_coo_sparse_z_create(&alloc, &a, 3, 3, 4, r, c, d), MATX_OK);
    ASSERT_EQ(matx_bsr_create_z(a, 2, &blocks), MATX_OK);
    I m, n, size, count;
    const I *ptr, *cols;
    const C* data;
    ASSERT_EQ(matx_bsr_view_z(blocks, &m, &n, &size, &count, &ptr, &cols, &data), MATX_OK);
    ASSERT_EQ(count, 2);
    EXPECT_EQ(ptr[2], 2);
    EXPECT_EQ(data[4].real, 3.);
    C x[] = {one, one, one, one, zero, zero};
    ASSERT_EQ(matx_spmm_bsr_z(one, blocks, 2, x, zero, x), MATX_OK);
    EXPECT_EQ(x[0].imag, 2.);
    EXPECT_EQ(x[2].real, 3.);
    EXPECT_EQ(x[3].imag, 2.);
    ASSERT_EQ(matx_operator_from_coo_z(a, &op), MATX_OK);
    C result[3], u[3], v[3];
    double s, err;
    matx_ls_result_t info{};
    for (auto solve : {matx_lsqr_z, matx_lsmr_z}) {
        ASSERT_EQ(solve(op, x, 1e-10, 10, result, &info), MATX_OK);
        for (auto z : result) {
            EXPECT_NEAR(z.real, 1, 1e-9);
            EXPECT_NEAR(z.imag, 0, 1e-9);
        }
    }
    ASSERT_EQ(matx_svds_z(op, 1, 2, 1e-9, 50, u, &s, v, &err), MATX_OK);
    EXPECT_NEAR(s, 3., 1e-9);
    EXPECT_NEAR(err, 0., 1e-9);
    matx_operator_destroy_z(&op);
    matx_bsr_destroy_z(&blocks);
    matx_coo_sparse_z_destroy(&alloc, a);
}
TEST(control, multi_state_feedback_and_descriptor)
{
    // Double integrator with Q = I and R = 1.
    double a[] = {0, 0, 1, 0}, b[] = {0, 1}, q[] = {1, 0, 0, 1}, r = 1, x[4], gain[2];
    ASSERT_EQ(matx_care_d(2, 1, a, b, q, &r, x, gain), MATX_OK);
    EXPECT_NEAR(gain[0], 1, 1e-11);
    EXPECT_NEAR(gain[1], std::sqrt(3.), 1e-11);
    a[0] = a[3] = 1;
    ASSERT_EQ(matx_dare_d(2, 1, a, b, q, &r, x, gain), MATX_OK);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            double residual = q[i + j * 2] - x[i + j * 2];
            for (int k = 0; k < 2; k++)
                for (int l = 0; l < 2; l++)
                    residual += a[k + i * 2] * x[k + l * 2] * (a[l + j * 2] - b[l] * gain[j]);
            EXPECT_NEAR(residual, 0, 1e-10);
        }
    double mass = 2, sys = -1, w = .5, feed = .25;
    C z{};
    ASSERT_EQ(matx_frequency_response_d(1, 1, 1, &sys, &r, &r, &feed, &mass, 1, &w, &z), MATX_OK);
    EXPECT_NEAR(z.real, .75, 1e-12);
    EXPECT_NEAR(z.imag, -.5, 1e-12);
    sys = w = 0;
    EXPECT_EQ(matx_frequency_response_d(1, 1, 1, &sys, &r, &r, nullptr, nullptr, 1, &w, &z),
              MATX_ERR_INTERNAL);
    EXPECT_NEAR(z.real, .75, 1e-12);
}
TEST(signal, structured_and_invalid_inputs)
{
    double col[] = {1, 2}, row[] = {1, 3, 4}, last[] = {2, 3, 4}, out[6];
    ASSERT_EQ(matx_toeplitz_d(2, 3, col, row, out), MATX_OK);
    EXPECT_EQ(out[5], 3.);
    ASSERT_EQ(matx_hankel_d(2, 3, col, last, out), MATX_OK);
    EXPECT_EQ(out[5], 4.);
    ASSERT_EQ(matx_vandermonde_d(2, 3, col, out), MATX_OK);
    EXPECT_EQ(out[5], 4.);
    EXPECT_EQ(matx_toeplitz_d(2, 3, col, last, out), MATX_ERR_INVALID_ARG);
    auto f = [](void*, double v) { return 1 + v * v; };
    EXPECT_EQ(matx_root_d(MATX_ROOT_BRENT, f, nullptr, -1, 1, 1e-8, 50, out), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_quadrature_d(MATX_QUAD_SIMPSON, f, nullptr, 0, 1, 5, out), MATX_ERR_INVALID_ARG);
    double weights[] = {1, -1};
    I rank = 0;
    EXPECT_EQ(matx_weighted_lstsq_d(2, 1, col, col, weights, out, &rank), MATX_ERR_INVALID_ARG);
}
TEST(control, dense_product_path)
{
    constexpr int n = 36;
    std::vector<double> a(n * n), q(n * n), x(n * n);
    for (int i = 0; i < n; i++) {
        a[i * n + i] = -1 - i;
        for (int j = 0; j < n; j++)
            q[i * n + j] = 1. / (1 + i + j);
    }
    ASSERT_EQ(matx_lyapunov_d(n, a.data(), q.data(), x.data()), MATX_OK);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            EXPECT_NEAR(x[i * n + j], q[i * n + j] / (2 + i + j), 1e-12);
}

TEST(control, safeguarded_secant_and_scaled_krylov)
{
    double root{};
    auto f = [](void*, double x) { return std::exp(50 * x) - 2; };
    ASSERT_EQ(matx_root_d(MATX_ROOT_SECANT, f, nullptr, 0, 1, 1e-10, 100, &root), MATX_OK);
    EXPECT_NEAR(root, std::log(2.) / 50, 1e-10);
    for (double scale : {1e-200, 1e200}) {
        auto alloc = matx_alloc_default();
        I r[] = {0, 1};
        double a[] = {scale, 2 * scale}, b[] = {scale, scale}, y[2]{};
        C az[] = {{scale, 0}, {2 * scale, 0}}, bz[] = {{0, scale}, {0, scale}}, z[2]{};
        matx_coo_d_t h{};
        matx_coo_z_t g{};
        ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &h, 2, 2, 2, r, r, a), MATX_OK);
        ASSERT_EQ(matx_coo_sparse_z_create(&alloc, &g, 2, 2, 2, r, r, az), MATX_OK);
        matx_linear_operator_d_t op{};
        matx_linear_operator_z_t oz{};
        ASSERT_EQ(matx_operator_from_coo_d(h, &op), MATX_OK);
        ASSERT_EQ(matx_operator_from_coo_z(g, &oz), MATX_OK);
        matx_ls_result_t info{};
        for (auto solve : {matx_lsqr_d, matx_lsmr_d}) {
            ASSERT_EQ(solve(op, b, 1e-10, 100, y, &info), MATX_OK);
            EXPECT_NEAR(y[0], 1., 1e-10);
            EXPECT_NEAR(y[1], .5, 1e-10);
        }
        for (auto solve : {matx_lsqr_z, matx_lsmr_z}) {
            ASSERT_EQ(solve(oz, bz, 1e-10, 100, z, &info), MATX_OK);
            EXPECT_NEAR(z[0].imag, 1., 1e-10);
            EXPECT_NEAR(z[1].imag, .5, 1e-10);
        }
        double x[] = {1e15, 0};
        C u[] = {{0, 1e15}, {}};
        ASSERT_EQ(matx_operator_phi_multiply_d(op, 16, 0, x, y, 1e-10, 100), MATX_OK);
        ASSERT_EQ(matx_operator_phi_multiply_z(oz, 16, 0, u, z, 1e-10, 100), MATX_OK);
        EXPECT_NEAR(y[0], 47.794773323873855, 1e-11);
        EXPECT_NEAR(z[0].imag, 47.794773323873855, 1e-11);
        // k! phi_k(1) = 1 + 1/(k+1) + 1/((k+1)(k+2)) + ...
        double ref = 1, term = 1;
        for (int j = 1; j <= 16; ++j)
            ref += (term /= 50 + j);
        ASSERT_EQ(matx_operator_phi_multiply_d(op, 50, 1 / scale, x, y, 1e-12, 100), MATX_OK);
        EXPECT_NEAR(y[0] * std::tgamma(51.) / x[0], ref, 1e-10);
        ASSERT_EQ(matx_operator_phi_multiply_z(oz, 50, 1 / scale, u, z, 1e-12, 100), MATX_OK);
        EXPECT_NEAR(z[0].imag * std::tgamma(51.) / u[0].imag, ref, 1e-10);
        matx_operator_destroy_d(&op);
        matx_operator_destroy_z(&oz);
        matx_coo_sparse_d_destroy(&alloc, h);
        matx_coo_sparse_z_destroy(&alloc, g);
    }
}

TEST(control, bsr_unsorted_duplicates_and_empty_row)
{
    auto alloc = matx_alloc_default();
    I r[] = {4, 0, 4, 1, 0}, c[] = {2, 0, 2, 1, 2};
    double a[] = {2, 1, 3, 4, -1}, x[] = {1, 2, 3}, y[5]{};
    matx_coo_d_t h{};
    matx_bsr_d_t b{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &h, 5, 3, 5, r, c, a), MATX_OK);
    ASSERT_EQ(matx_bsr_create_d(h, 2, &b), MATX_OK);
    ASSERT_EQ(matx_spmv_bsr_d(1, b, x, 0, y), MATX_OK);
    EXPECT_EQ(y[0], -2.);
    EXPECT_EQ(y[1], 8.);
    EXPECT_EQ(y[2], 0.);
    EXPECT_EQ(y[3], 0.);
    EXPECT_EQ(y[4], 15.);
    matx_bsr_destroy_d(&b);
    matx_coo_sparse_d_destroy(&alloc, h);
}

TEST(control, least_squares_periodic_residual)
{
    auto diag = [](void* ctx, matx_trans_t, const double* x, double* y) {
        ++*static_cast<int*>(ctx);
        for (int i = 0; i < 24; ++i)
            y[i] = (1. + i * .1) * x[i];
        return MATX_OK;
    };
    int calls = 0;
    matx_linear_operator_d_t op{};
    ASSERT_EQ(matx_operator_create_d(24, 24, diag, &calls, &op), MATX_OK);
    double b[24], x[24]{};
    for (auto& value : b)
        value = 1;
    for (auto solve : {matx_lsqr_d, matx_lsmr_d}) {
        calls = 0;
        matx_ls_result_t info{};
        ASSERT_EQ(solve(op, b, 1e-10, 100, x, &info), MATX_OK);
        EXPECT_EQ(calls < 1 + 4 * info.iterations, true);
        double norm = 0;
        for (int i = 0; i < 24; ++i)
            norm = std::hypot(norm, (1 + i * .1) * x[i] - 1);
        EXPECT_NEAR(info.residual_norm, norm, 1e-14);
        EXPECT_NEAR(norm, 0., 1e-8);
    }
    matx_operator_destroy_d(&op);
}