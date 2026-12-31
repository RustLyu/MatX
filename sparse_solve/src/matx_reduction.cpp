#include "matx/matx_reduction.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_operator_internal.hpp"
#include "matx/matx_sparse_analysis.h"
#include "../../dense_solve/src/matx_lapack_cpp.hpp"
#include <random>
namespace
{
template <class T> using Vec = std::vector<T>;
template <class T> using Basis = std::vector<Vec<T>>;
template <class T> using Raw = decltype(pack(T{}));
template <class T> double norm2(const Vec<T>& x)
{
    double t = 0;
    for (auto z : x)
        t = std::hypot(t, std::abs(z));
    return t;
}
template <class T> T dot(const Vec<T>& x, const Vec<T>& y)
{
    T r{};
    for (size_t i = 0; i < x.size(); i++)
        r += adj(x[i]) * y[i];
    return r;
}
template <class T> void axpy(Vec<T>& y, T alpha, const Vec<T>& x)
{
    for (size_t i = 0; i < x.size(); i++)
        y[i] += alpha * x[i];
}
template <class T> void divide(Vec<T>& v, double s)
{
    for (auto& x : v)
        x /= s;
}
template <class T> void write(const Vec<T>& v, Raw<T>* p)
{
    for (size_t i = 0; i < v.size(); i++)
        p[i] = pack(v[i]);
}
template <class O, class T> matx_status_t apply_op(O a, const Vec<T>& x, Vec<T>& y, bool transpose = false)
{
    constexpr auto reverse = std::is_same_v<T, double> ? MATX_TRANS : MATX_CONJ_TRANS;
    Vec<Raw<T>> input(x.size()), output(transpose ? a->cols : a->rows);
    write(x, input.data());
    auto rc = a->apply(transpose ? reverse : MATX_NO_TRANS, input.data(), output.data());
    if (rc != MATX_OK)
        return rc;
    y.resize(output.size());
    for (size_t i = 0; i < y.size(); i++) {
        y[i] = val(output[i]);
        if (!std::isfinite(std::abs(y[i])))
            return MATX_ERR_INTERNAL;
    }
    return MATX_OK;
}
template <class T> bool orthogonalize(Vec<T>& v, const Basis<T>& q, Vec<T>* h = nullptr)
{
    double initial = norm2(v);
    if (!std::isfinite(initial) || initial == 0)
        return false;
    for (int pass = 0; pass < 2; pass++)
        for (size_t i = 0; i < q.size(); i++) {
            T d = dot(q[i], v);
            axpy(v, -d, q[i]);
            if (h)
                (*h)[i] += d;
        }
    double len = norm2(v);
    if (!(len > initial * 64 * std::numeric_limits<double>::epsilon()))
        return false;
    if (h)
        (*h)[q.size()] = len;
    divide(v, len);
    return true;
}
template <class O, class S>
matx_status_t krylov(O op, const S* seed, I r, S* basis, S* projected, I* actual, bool hermitian)
{
    if (!op || !seed || !basis || !projected || !actual || r <= 0 || r > op->rows || op->rows != op->cols)
        return MATX_ERR_INVALID_ARG;
    using T = decltype(val(S{}));
    I n = op->rows;
    product(n, r);
    Vec<T> v(n), h(product(r, r));
    for (I i = 0; i < n; i++)
        v[i] = val(seed[i]);
    Basis<T> q;
    if (!orthogonalize(v, q))
        return MATX_ERR_INVALID_ARG;
    for (I j = 0; j < r; j++) {
        q.push_back(v);
        auto rc = apply_op(op, q[j], v);
        if (rc != MATX_OK)
            return rc;
        Vec<T> col(size_t(j) + 2);
        bool more = orthogonalize(v, q, &col);
        for (I i = 0; i <= j; i++) {
            if (hermitian) {
                // Full reorthogonalization preserves the Lanczos basis around clustered modes.
                T expected = i == j ? adj(col[i]) : adj(h[i * r + j]);
                if (std::abs(col[i] - expected) > 1e-10 * std::max(1., norm2(col)))
                    return MATX_ERR_INVALID_ARG;
                if (i + 1 < j)
                    col[i] = 0.;
            }
            h[j * r + i] = col[i];
        }
        if (!more)
            break;
        if (j + 1 < r)
            h[j * r + j + 1] = col[j + 1];
    }
    *actual = I(q.size());
    for (I j = 0; j < *actual; j++)
        write(q[j], basis + n * j);
    write(h, projected);
    return MATX_OK;
}
template <class O, class S>
matx_status_t project(O op, I m, I p, I r, const S* b, const S* c, const S* q, S* ar, S* br, S* cr)
{
    if (!op || op->rows != op->cols || r <= 0 || r > op->rows || m <= 0 || p <= 0 || !b || !c || !q || !ar ||
        !br || !cr)
        return MATX_ERR_INVALID_ARG;
    I n = op->rows;
    product(n, m);
    product(n, p);
    product(n, r);
    using T = decltype(val(S{}));
    Vec<T> a(product(r, r)), input(product(r, m)), output(product(p, r)), v(n), y;
    for (I j = 0; j < r; j++) {
        for (I k = 0; k < n; k++)
            v[k] = val(q[j * n + k]);
        auto rc = apply_op(op, v, y);
        if (rc != MATX_OK)
            return rc;
        for (I k = 0; k < n; k++) {
            for (I i = 0; i < r; i++)
                a[j * r + i] += adj(val(q[i * n + k])) * y[k];
            for (I i = 0; i < m; i++)
                input[i * r + j] += adj(v[k]) * val(b[i * n + k]);
            for (I i = 0; i < p; i++)
                output[j * p + i] += val(c[k * p + i]) * v[k];
        }
    }
    write(a, ar);
    write(input, br);
    write(output, cr);
    return MATX_OK;
}
template <class O, class S>
matx_status_t least(O op, const S* b, double tol, I limit, S* x, matx_ls_result_t* info, bool lsmr)
{
    if (!op || !b || !x || !info || limit <= 0 || !(tol > 0) || !std::isfinite(tol))
        return MATX_ERR_INVALID_ARG;
    *info = {};
    I m = op->rows, n = op->cols;
    using T = decltype(val(S{}));
    Vec<T> u(m), v(n), state(n), tmp, res, normal;
    for (I i = 0; i < m; i++)
        u[i] = val(b[i]);
    double beta = norm2(u), bn = beta;
    if (!std::isfinite(beta))
        return MATX_ERR_INVALID_ARG;
    if (beta == 0) {
        write(state, x);
        info->converged = true;
        return MATX_OK;
    }
    divide(u, beta);
    auto rc = apply_op(op, u, v, true);
    if (rc != MATX_OK)
        return rc;
    double alpha = norm2(v), atb = alpha * beta;
    if (alpha == 0) {
        info->residual_norm = beta;
        write(state, x);
        info->converged = true;
        return MATX_OK;
    }
    divide(v, alpha);
    Vec<T> h = v, hbar(n);
    double phibar = beta, rhobar = alpha, zetabar = atb, alphabar = alpha, rho = 1, rbar = 1, cbar = 1,
           sbar = 0;
    for (I k = 0; k < limit; k++) {
        rc = apply_op(op, v, tmp);
        if (rc != MATX_OK)
            return rc;
        axpy(tmp, T(-alpha), u);
        u.swap(tmp);
        beta = norm2(u);
        if (beta)
            divide(u, beta);
        rc = apply_op(op, u, tmp, true);
        if (rc != MATX_OK)
            return rc;
        axpy(tmp, T(-beta), v);
        v.swap(tmp);
        alpha = norm2(v);
        if (alpha)
            divide(v, alpha);
        // Both recurrences use Golub-Kahan bidiagonalization. LSMR uses a second rotation.
        if (lsmr) {
            double old = rho;
            rho = std::hypot(alphabar, beta);
            if (!rho)
                return MATX_ERR_INTERNAL;
            double c = alphabar / rho, s = beta / rho, theta = s * alpha;
            alphabar = c * alpha;
            double prev = rbar, bar_theta = sbar * rho, t = cbar * rho;
            rbar = std::hypot(t, theta);
            if (!rbar)
                return MATX_ERR_INTERNAL;
            cbar = t / rbar;
            sbar = theta / rbar;
            double zeta = cbar * zetabar;
            zetabar *= -sbar;
            for (I i = 0; i < n; i++) {
                hbar[i] = h[i] - (bar_theta * rho / (old * prev)) * hbar[i];
                state[i] += (zeta / (rho * rbar)) * hbar[i];
                h[i] = v[i] - (theta / rho) * h[i];
            }
        } else {
            rho = std::hypot(rhobar, beta);
            if (!rho)
                return MATX_ERR_INTERNAL;
            double c = rhobar / rho, s = beta / rho, theta = s * alpha;
            rhobar = -c * alpha;
            double phi = c * phibar;
            phibar *= s;
            axpy(state, T(phi / rho), h);
            for (I i = 0; i < n; i++)
                h[i] = v[i] - (theta / rho) * h[i];
        }
        // Check the original system, including inconsistent least-squares problems.
        rc = apply_op(op, state, res);
        if (rc != MATX_OK)
            return rc;
        for (I i = 0; i < m; i++)
            res[i] -= val(b[i]);
        rc = apply_op(op, res, normal, true);
        if (rc != MATX_OK)
            return rc;
        info->iterations = k + 1;
        info->residual_norm = norm2(res);
        info->normal_residual_norm = norm2(normal);
        if (info->residual_norm <= tol * bn || info->normal_residual_norm <= tol * atb) {
            info->converged = true;
            write(state, x);
            return MATX_OK;
        }
    }
    return MATX_ERR_INTERNAL;
}
// Block subspace iteration. The small SVD is performed on A times the right
// basis. Check both singular equations before exposing an approximate triplet.
template <class O, class S>
matx_status_t svds(O op, I k, I l, double tol, I limit, S* u, double* sigma, S* v, double* residuals)
{
    if (!op || !u || !sigma || !v || !residuals || k < 1 || l < k || l > std::min(op->rows, op->cols) ||
        !(tol > 0) || !std::isfinite(tol) || limit <= 0)
        return MATX_ERR_INVALID_ARG;
    using T = decltype(val(S{}));
    I m = op->rows, n = op->cols;
    product(n, l);
    Vec<T> a(product(m, l)), left(a.size()), vh(product(l, l));
    Vec<double> w(l), sup(l), errors(k);
    std::mt19937_64 gen(1962);
    std::normal_distribution<double> sample;
    Basis<T> q;
    auto complete = [&]() {
        while (I(q.size()) < l) {
            Vec<T> z(n);
            for (auto& t : z) {
                t = sample(gen);
                if constexpr (std::is_same_v<T, Z>)
                    t.imag(sample(gen));
            }
            if (!orthogonalize(z, q))
                return false;
            q.emplace_back(std::move(z));
        }
        return true;
    };
    if (!complete())
        return MATX_ERR_INTERNAL;
    for (I step = 0; step < limit; step++) {
        Vec<T> z;
        for (I j = 0; j < l; j++) {
            auto rc = apply_op(op, q[j], z);
            if (rc != MATX_OK)
                return rc;
            std::copy(z.begin(), z.end(), a.begin() + m * j);
        }
        lapack_int code;
        if constexpr (std::is_same_v<T, double>)
            code = LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'S', 'S', m, l, a.data(), m, w.data(), left.data(), m,
                                  vh.data(), l, sup.data());
        else
            code = LAPACKE_zgesvd(LAPACK_COL_MAJOR, 'S', 'S', m, l, a.data(), m, w.data(), left.data(), m,
                                  vh.data(), l, sup.data());
        if (code || w[k - 1] <= std::numeric_limits<double>::epsilon() * w[0] * std::max(m, n))
            return MATX_ERR_INTERNAL;
        Basis<T> next, rights;
        bool converged = true;
        for (I j = 0; j < l; j++) {
            Vec<T> y(left.begin() + j * m, left.begin() + (j + 1) * m);
            auto rc = apply_op(op, y, z, true);
            if (rc != MATX_OK)
                return rc;
            if (j < k) {
                Vec<T> right(n), r = z, t;
                for (I i = 0; i < l; i++)
                    axpy(right, adj(vh[i * l + j]), q[i]);
                rc = apply_op(op, right, t);
                if (rc != MATX_OK)
                    return rc;
                axpy(t, T(-w[j]), y);
                axpy(r, T(-w[j]), right);
                errors[j] = std::hypot(norm2(t), norm2(r)) / w[j];
                if (!(errors[j] <= tol))
                    converged = false;
                rights.push_back(std::move(right));
            }
            if (orthogonalize(z, next))
                next.push_back(std::move(z));
        }
        if (converged) {
            for (I j = 0; j < k; j++) {
                write(rights[j], v + n * j);
                sigma[j] = w[j];
                residuals[j] = errors[j];
                for (I i = 0; i < m; i++)
                    u[i + j * m] = pack(left[i + j * m]);
            }
            return MATX_OK;
        }
        q.swap(next);
        if (!complete())
            return MATX_ERR_INTERNAL;
    }
    return MATX_ERR_INTERNAL;
}
template <class O, class S>
matx_status_t phi(O op, I order, double time, const S* x, S* y, double tol, I limit)
{
    if (!op || op->rows != op->cols || !x || !y || order < 0 || order > MATX_INT_MAX - op->rows ||
        !std::isfinite(time))
        return MATX_ERR_INVALID_ARG;
    auto expm = [](O a, double t, const S* in, S* out, double eps, I steps) {
        if constexpr (std::is_same_v<S, double>)
            return matx_operator_expm_multiply_d(a, t, in, out, eps, steps);
        else
            return matx_operator_expm_multiply_z(a, t, in, out, eps, steps);
    };
    if (!order)
        return expm(op, time, x, y, tol, limit);
    // The last column of the augmented exponential yields phi_order(t A) x.
    I n = op->rows, m = n + order;
    std::remove_pointer_t<O> aug{};
    aug.rows = aug.cols = m;
    aug.apply = [=](matx_trans_t trans, const S* in, S* out) {
        if (trans != MATX_NO_TRANS)
            return MATX_ERR_NOT_SUPPORTED;
        auto rc = op->apply(trans, in, out);
        if (rc != MATX_OK)
            return rc;
        for (I i = 0; i < n; i++)
            out[i] = pack(time * val(out[i]) + val(x[i]) * val(in[n]));
        for (I i = n; i < m - 1; i++)
            out[i] = in[i + 1];
        out[m - 1] = {};
        return MATX_OK;
    };
    Vec<S> e(m), z(m);
    e.back() = pack(decltype(val(S{}))(1));
    auto rc = expm(&aug, 1, e.data(), z.data(), tol, limit);
    if (rc == MATX_OK)
        std::copy_n(z.data(), n, y);
    return rc;
}
template <class F, class S>
matx_status_t solve(const matx_sparse_linsolve_t* ls, F f, I n, const S* b, S* x, bool transpose)
{
    if constexpr (std::is_same_v<S, double>)
        return matx_solve_csc_d_factor_mrhs(ls, f, transpose ? MATX_TRANS : MATX_NO_TRANS, n, 1, b, x);
    else
        return matx_solve_csc_z_factor_mrhs(ls, f, transpose ? MATX_CONJ_TRANS : MATX_NO_TRANS, n, 1, b, x);
}
template <class F, class O, class S>
matx_status_t sensitivity(const matx_sparse_linsolve_t* ls, F f, I n, const S* x, O da, const S* db, S* dx)
{
    if (!ls || !f || !x || !da || !dx || n <= 0 || da->rows != n || da->cols != n)
        return MATX_ERR_INVALID_ARG;
    Vec<S> rhs(n);
    auto rc = da->apply(MATX_NO_TRANS, x, rhs.data());
    if (rc != MATX_OK)
        return rc;
    for (I i = 0; i < n; i++)
        rhs[i] = pack(val(db ? db[i] : S{}) - val(rhs[i]));
    return solve(ls, f, n, rhs.data(), dx, false);
}
} // namespace

matx_status_t matx_arnoldi_d_i8(matx_linear_operator_d_t op, const double* seed, matx_int_t order,
                                double* basis, double* projected, matx_int_t* actual)
{
    return guarded(
        [&]() -> matx_status_t { return krylov(op, seed, order, basis, projected, actual, false); });
}
matx_status_t matx_arnoldi_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* seed, matx_int_t order,
                                matx_complex_d_t* basis, matx_complex_d_t* projected, matx_int_t* actual)
{
    return guarded(
        [&]() -> matx_status_t { return krylov(op, seed, order, basis, projected, actual, false); });
}
matx_status_t matx_lanczos_d_i8(matx_linear_operator_d_t op, const double* seed, matx_int_t order,
                                double* basis, double* projected, matx_int_t* actual)
{
    return guarded(
        [&]() -> matx_status_t { return krylov(op, seed, order, basis, projected, actual, true); });
}
matx_status_t matx_lanczos_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* seed, matx_int_t order,
                                matx_complex_d_t* basis, matx_complex_d_t* projected, matx_int_t* actual)
{
    return guarded(
        [&]() -> matx_status_t { return krylov(op, seed, order, basis, projected, actual, true); });
}
matx_status_t matx_project_model_d_i8(matx_linear_operator_d_t op, matx_int_t inputs, matx_int_t outputs,
                                      matx_int_t order, const double* b, const double* c, const double* basis,
                                      double* ar, double* br, double* cr)
{
    return guarded(
        [&]() -> matx_status_t { return project(op, inputs, outputs, order, b, c, basis, ar, br, cr); });
}
matx_status_t matx_project_model_z_i8(matx_linear_operator_z_t op, matx_int_t inputs, matx_int_t outputs,
                                      matx_int_t order, const matx_complex_d_t* b, const matx_complex_d_t* c,
                                      const matx_complex_d_t* basis, matx_complex_d_t* ar,
                                      matx_complex_d_t* br, matx_complex_d_t* cr)
{
    return guarded(
        [&]() -> matx_status_t { return project(op, inputs, outputs, order, b, c, basis, ar, br, cr); });
}
matx_status_t matx_lsqr_d_i8(matx_linear_operator_d_t op, const double* b, double tolerance, matx_int_t limit,
                             double* x, matx_ls_result_t* result)
{
    return guarded([&]() -> matx_status_t { return least(op, b, tolerance, limit, x, result, false); });
}
matx_status_t matx_lsqr_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* b, double tolerance,
                             matx_int_t limit, matx_complex_d_t* x, matx_ls_result_t* result)
{
    return guarded([&]() -> matx_status_t { return least(op, b, tolerance, limit, x, result, false); });
}
matx_status_t matx_lsmr_d_i8(matx_linear_operator_d_t op, const double* b, double tolerance, matx_int_t limit,
                             double* x, matx_ls_result_t* result)
{
    return guarded([&]() -> matx_status_t { return least(op, b, tolerance, limit, x, result, true); });
}
matx_status_t matx_lsmr_z_i8(matx_linear_operator_z_t op, const matx_complex_d_t* b, double tolerance,
                             matx_int_t limit, matx_complex_d_t* x, matx_ls_result_t* result)
{
    return guarded([&]() -> matx_status_t { return least(op, b, tolerance, limit, x, result, true); });
}
matx_status_t matx_svds_d_i8(matx_linear_operator_d_t op, matx_int_t k, matx_int_t subspace, double tolerance,
                             matx_int_t limit, double* u, double* sigma, double* v, double* residuals)
{
    return guarded(
        [&]() -> matx_status_t { return svds(op, k, subspace, tolerance, limit, u, sigma, v, residuals); });
}
matx_status_t matx_svds_z_i8(matx_linear_operator_z_t op, matx_int_t k, matx_int_t subspace, double tolerance,
                             matx_int_t limit, matx_complex_d_t* u, double* sigma, matx_complex_d_t* v,
                             double* residuals)
{
    return guarded(
        [&]() -> matx_status_t { return svds(op, k, subspace, tolerance, limit, u, sigma, v, residuals); });
}
matx_status_t matx_operator_phi_multiply_d_i8(matx_linear_operator_d_t op, matx_int_t order, double time,
                                              const double* x, double* y, double tolerance,
                                              matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t { return phi(op, order, time, x, y, tolerance, max_steps); });
}
matx_status_t matx_operator_phi_multiply_z_i8(matx_linear_operator_z_t op, matx_int_t order, double time,
                                              const matx_complex_d_t* x, matx_complex_d_t* y,
                                              double tolerance, matx_int_t max_steps)
{
    return guarded([&]() -> matx_status_t { return phi(op, order, time, x, y, tolerance, max_steps); });
}
matx_status_t matx_solve_sensitivity_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                          matx_int_t n, const double* state, matx_linear_operator_d_t da,
                                          const double* db, double* dx)
{
    return guarded([&]() -> matx_status_t { return sensitivity(ls, f, n, state, da, db, dx); });
}
matx_status_t matx_solve_sensitivity_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                          matx_int_t n, const matx_complex_d_t* state,
                                          matx_linear_operator_z_t da, const matx_complex_d_t* db,
                                          matx_complex_d_t* dx)
{
    return guarded([&]() -> matx_status_t { return sensitivity(ls, f, n, state, da, db, dx); });
}
matx_status_t matx_solve_adjoint_d_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_d_i8_t* f,
                                      matx_int_t n, const double* gradient, double* adjoint)
{
    return guarded([&]() -> matx_status_t { return solve(ls, f, n, gradient, adjoint, true); });
}
matx_status_t matx_solve_adjoint_z_i8(const matx_sparse_linsolve_t* ls, matx_factor_sparse_z_i8_t* f,
                                      matx_int_t n, const matx_complex_d_t* gradient,
                                      matx_complex_d_t* adjoint)
{
    return guarded([&]() -> matx_status_t { return solve(ls, f, n, gradient, adjoint, true); });
}
