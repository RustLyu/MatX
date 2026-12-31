#include "matx/matx_control.h"
#include "matx/matx_dense_compute.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include "matx_lapack_cpp.hpp"
namespace
{
constexpr int cm = LAPACK_COL_MAJOR;
using Vec = std::vector<Z>;
struct Matrix {
    I m, n;
    Vec v;
    Matrix(I m, I n) : m(m), n(n), v(product(m, n)) {}
    template <class T> Matrix(I m, I n, const T* p) : Matrix(m, n)
    {
        for (size_t k = 0; k < v.size(); k++)
            v[k] = val(p[k]);
    }
    Z& operator()(I i, I j) { return v[i + j * m]; }
    Z operator()(I i, I j) const { return v[i + j * m]; }
    Z* data() { return v.data(); }
    Matrix H() const
    {
        Matrix y(n, m);
        for (I j = 0; j < n; j++)
            for (I i = 0; i < m; i++)
                y(j, i) = adj((*this)(i, j));
        return y;
    }
    double norm() const
    {
        double t = 0;
        for (auto z : v) {
            if (!std::isfinite(std::abs(z)))
                return INFINITY;
            t = std::max(t, std::abs(z));
        }
        return t;
    }
    template <class T> bool write(T* p) const
    {
        double scale = norm();
        if (!std::isfinite(scale))
            return false;
        if constexpr (std::is_same_v<T, double>) {
            for (auto z : v)
                if (std::abs(z.imag()) > 1e-8 * std::max(1., scale))
                    return false;
            for (size_t i = 0; i < v.size(); i++)
                p[i] = v[i].real();
        } else
            for (size_t i = 0; i < v.size(); i++)
                p[i] = pack(v[i]);
        return true;
    }
};
Matrix eye(I n)
{
    Matrix a(n, n);
    for (I i = 0; i < n; i++)
        a(i, i) = 1;
    return a;
}
Matrix operator*(const Matrix& a, const Matrix& b)
{
    if (a.n != b.m)
        throw std::logic_error("shape");
    Matrix y(a.m, b.n);
    // Use the configured BLAS for larger products. Pack explicitly so the
    // provider receives MatX-aligned complex arrays even on strict ABIs.
    if (std::min({a.m, a.n, b.n}) >= 32) {
        auto blas = matx_blas_default();
        std::vector<C> lhs(a.v.size()), rhs(b.v.size()), result(y.v.size());
        if (!a.write(lhs.data()) || !b.write(rhs.data()))
            throw std::runtime_error("nonfinite product input");
        const C one{1, 0}, zero{};
        if (!blas.vt.zgemm ||
            blas.vt.zgemm(MATX_COL_MAJOR, MATX_NO_TRANS, MATX_NO_TRANS, a.m, b.n, a.n,
                          &one, lhs.data(), a.m, rhs.data(), b.m, &zero, result.data(), a.m) != MATX_OK)
            throw std::runtime_error("complex GEMM failed");
        for (size_t i = 0; i < y.v.size(); ++i)
            y.v[i] = val(result[i]);
        return y;
    }
    for (I j = 0; j < b.n; j++)
        for (I k = 0; k < a.n; k++) {
            Z t = b(k, j);
            for (I i = 0; i < a.m; i++)
                y(i, j) += a(i, k) * t;
        }
    return y;
}
Matrix plus(Matrix a, const Matrix& b, Z alpha = 1)
{
    if (a.m != b.m || a.n != b.n)
        throw std::logic_error("shape");
    for (size_t k = 0; k < a.v.size(); k++)
        a.v[k] += alpha * b.v[k];
    return a;
}
Matrix scale(Matrix a, Z s)
{
    for (auto& z : a.v)
        z *= s;
    return a;
}
Matrix hermitian(const Matrix& a)
{
    return scale(plus(a, a.H()), .5);
}
bool solve(Matrix a, Matrix& b)
{
    std::vector<lapack_int> piv(a.n);
    return !LAPACKE_zgesv(cm, a.n, b.n, a.data(), a.n, piv.data(), b.data(), a.n) && std::isfinite(b.norm());
}
bool schur(Matrix& a, Matrix& u, Vec& w)
{
    lapack_int count = 0;
    return !LAPACKE_zgees(cm, 'V', 'N', nullptr, a.n, a.data(), a.n, &count, w.data(), u.data(), a.n);
}
bool triangular(const Matrix& a, const Matrix& b, Matrix& x, char op)
{
    double s = 1;
    if (LAPACKE_ztrsyl(cm, 'N', op, 1, a.n, b.n, a.v.data(), a.n, b.v.data(), b.n, x.data(), x.m, &s) ||
        !(s > 0))
        return false;
    for (auto& z : x.v)
        z /= s;
    return std::isfinite(x.norm());
}
template <class T> matx_status_t sylvester(I m, I n, const T* a, const T* b, const T* c, T* x)
{
    if (!a || !b || !c || !x || m <= 0 || n <= 0)
        return MATX_ERR_INVALID_ARG;
    Matrix l(m, m, a), r(n, n, b), u(m, m), v(n, n);
    Vec w(std::max(m, n));
    if (!schur(l, u, w) || !schur(r, v, w))
        return MATX_ERR_INTERNAL;
    auto y = u.H() * Matrix(m, n, c) * v;
    if (!triangular(l, r, y, 'N'))
        return MATX_ERR_INTERNAL;
    return (u * y * v.H()).write(x) ? MATX_OK : MATX_ERR_INTERNAL;
}
// In Schur coordinates, solve one column of the Stein equation at a time.
bool gramian(Matrix a, Matrix& q, bool discrete, bool stable)
{
    I n = a.n;
    Matrix u(n, n);
    Vec w(n);
    if (!schur(a, u, w))
        return false;
    if (stable)
        for (auto z : w)
            if (z.real() >= 0)
                return false;
    auto y = u.H() * q * u;
    if (!discrete) {
        if (!triangular(a, a, y, 'C'))
            return false;
        y = scale(y, -1);
    } else {
        Matrix ay(n, n);
        for (I j = n; j-- > 0;) {
            for (I i = n; i-- > 0;) {
                Z rhs = y(i, j);
                for (I k = j + 1; k < n; k++)
                    rhs += ay(i, k) * adj(a(j, k));
                Z t{};
                for (I k = i + 1; k < n; k++)
                    t += a(i, k) * y(k, j);
                Z den = 1. - a(i, i) * adj(a(j, j));
                if (std::abs(den) <= std::numeric_limits<double>::epsilon())
                    return false;
                y(i, j) = (rhs + t * adj(a(j, j))) / den;
                ay(i, j) = a(i, i) * y(i, j) + t;
            }
        }
    }
    q = u * y * u.H();
    return std::isfinite(q.norm());
}
template <class T> matx_status_t lyap(I n, const T* a, const T* q, T* x, bool discrete)
{
    if (n <= 0 || !a || !q || !x)
        return MATX_ERR_INVALID_ARG;
    Matrix y(n, n, q);
    return gramian(Matrix(n, n, a), y, discrete, false) && y.write(x) ? MATX_OK : MATX_ERR_INTERNAL;
}
lapack_logical stable(const Z* z)
{
    return z->real() < 0;
}
lapack_logical inside(const Z* a, const Z* b)
{
    return std::abs(*a) < std::abs(*b);
}
template <class T>
matx_status_t riccati(I n, I m, const T* ap, const T* bp, const T* qp, const T* rp, T* x, T* gain,
                      bool discrete)
{
    if (n <= 0 || m <= 0 || n > MATX_INT_MAX / 2 || !ap || !bp || !qp || !rp || !x || !gain || x == gain)
        return MATX_ERR_INVALID_ARG;
    I size = 2 * n;
    Matrix a(n, n, ap), b(n, m, bp), q(n, n, qp), r(m, m, rp), h(size, size), j(size, size), v(size, size);
    auto tmp = r;
    if (plus(q, q.H(), -1).norm() > 1e-12 * std::max(1., q.norm()) ||
        plus(r, r.H(), -1).norm() > 1e-12 * std::max(1., r.norm()) ||
        LAPACKE_zpotrf(cm, 'L', m, tmp.data(), m))
        return MATX_ERR_INVALID_ARG;
    auto rb = b.H();
    if (!solve(r, rb))
        return MATX_ERR_INTERNAL;
    auto g = b * rb;
    // Hamiltonian matrix for CARE or symplectic pencil for DARE.
    for (I col = 0; col < n; col++)
        for (I i = 0; i < n; i++) {
            h(i, col) = a(i, col);
            h(i + n, col) = -q(i, col);
            if (discrete) {
                h(i + n, col + n) = j(i, col) = double(i == col);
                j(i, col + n) = g(i, col);
                j(i + n, col + n) = adj(a(col, i));
            } else {
                h(i, col + n) = -g(i, col);
                h(i + n, col + n) = -adj(a(col, i));
            }
        }
    lapack_int count = 0;
    Vec w(size), beta(size);
    Z dummy{};
    auto status = discrete ? LAPACKE_zgges(cm, 'N', 'V', 'S', inside, size, h.data(), size, j.data(), size,
                                           &count, w.data(), beta.data(), &dummy, 1, v.data(), size)
                           : LAPACKE_zgees(cm, 'V', 'S', stable, size, h.data(), size, &count, w.data(),
                                           v.data(), size);
    if (status || count != n)
        return MATX_ERR_INTERNAL;
    Matrix u(n, n), z(n, n);
    for (I k = 0; k < n; k++)
        for (I i = 0; i < n; i++) {
            u(k, i) = adj(v(i, k));
            z(k, i) = adj(v(i + n, k));
        }
    if (!solve(u, z))
        return MATX_ERR_INTERNAL;
    auto p = hermitian(z);
    auto k = b.H() * p;
    if (discrete) {
        r = plus(r, k * b);
        k = k * a;
    }
    if (!solve(r, k))
        return MATX_ERR_INTERNAL;
    auto closed = plus(a, b * k, -1);
    auto check = discrete ? plus(plus(q, a.H() * p * closed), p, -1) : plus(plus(q, a.H() * p), p * closed);
    if (!(check.norm() <=
          1e-7 * std::max({1., q.norm(), p.norm(), a.norm() * p.norm() * std::max(1., closed.norm())})))
        return MATX_ERR_INTERNAL;
    Matrix basis(n, n);
    if (!schur(closed, basis, w))
        return MATX_ERR_INTERNAL;
    for (I i = 0; i < n; i++)
        if (discrete ? std::abs(w[i]) >= 1 : w[i].real() >= 0)
            return MATX_ERR_INTERNAL;
    return p.write(x) && k.write(gain) ? MATX_OK : MATX_ERR_INTERNAL;
}
template <class T>
matx_status_t response_impl(I n, I m, I p, const T* a, const T* b, const T* c, const T* d, const T* e,
                            I count, const double* omega, C* out)
{
    if (n <= 0 || m <= 0 || p <= 0 || count <= 0 || !a || !b || !c || !omega || !out)
        return MATX_ERR_INVALID_ARG;
    Matrix sys(n, n, a), mass = e ? Matrix(n, n, e) : eye(n), read(p, n, c),
                         feed = d ? Matrix(p, m, d) : Matrix(p, m);
    I step = I(product(p, m));
    std::vector<C> tmp(product(step, count));
    for (I i = 0; i < count; i++) {
        if (!std::isfinite(omega[i]))
            return MATX_ERR_INVALID_ARG;
        auto lhs = plus(scale(mass, Z(0, omega[i])), sys, -1);
        Matrix rhs(n, m, b);
        if (!solve(lhs, rhs) || !plus(feed, read * rhs).write(tmp.data() + step * i))
            return MATX_ERR_INTERNAL;
    }
    std::copy(tmp.begin(), tmp.end(), out);
    return MATX_OK;
}
bool gram_factor(Matrix& p)
{
    I n = p.n;
    std::vector<double> w(n);
    if (LAPACKE_zheev(cm, 'V', 'L', n, p.data(), n, w.data()))
        return false;
    for (I j = 0; j < n; j++) {
        if (w[j] < -1e-10 * std::abs(w.back()))
            return false;
        for (I i = 0; i < n; i++)
            p(i, j) *= std::sqrt(std::max(0., w[j]));
    }
    return true;
}
template <class T>
matx_status_t balance(I n, I m, I p, I r, const T* a, const T* b, const T* c, T* ar, T* br, T* cr,
                      double* hsv)
{
    if (n <= 0 || m <= 0 || p <= 0 || r <= 0 || r > n || !a || !b || !c || !ar || !br || !cr || !hsv)
        return MATX_ERR_INVALID_ARG;
    Matrix sys(n, n, a), input(n, m, b), output(p, n, c);
    auto l = input * input.H(), h = output.H() * output;
    if (!gramian(sys, l, false, true) || !gramian(sys.H(), h, false, true) || !gram_factor(l) ||
        !gram_factor(h))
        return MATX_ERR_INTERNAL;
    auto cross = h.H() * l;
    Matrix u(n, n), vh(n, n);
    std::vector<double> w(n), super(n);
    if (LAPACKE_zgesvd(cm, 'S', 'S', n, n, cross.data(), n, w.data(), u.data(), n, vh.data(), n,
                       super.data()) ||
        w[r - 1] <= n * std::numeric_limits<double>::epsilon() * w[0])
        return MATX_ERR_INTERNAL;
    Matrix right(n, r), left(n, r);
    for (I j = 0; j < r; j++)
        for (I i = 0; i < n; i++) {
            right(i, j) = adj(vh(j, i)) / std::sqrt(w[j]);
            left(i, j) = u(i, j) / std::sqrt(w[j]);
        }
    right = l * right;
    left = h * left;
    if constexpr (std::is_same_v<T, double>) {
        // Match the column phases before exporting a real realization.
        for (I j = 0; j < r; j++) {
            Z peak{};
            for (I i = 0; i < n; i++)
                if (std::abs(right(i, j)) > std::abs(peak))
                    peak = right(i, j);
            if (!std::abs(peak))
                return MATX_ERR_INTERNAL;
            auto phase = adj(peak) / std::abs(peak);
            for (I i = 0; i < n; i++) {
                right(i, j) *= phase;
                left(i, j) *= phase;
            }
        }
    }
    if (!(left.H() * sys * right).write(ar) || !(left.H() * input).write(br) || !(output * right).write(cr))
        return MATX_ERR_INTERNAL;
    std::copy(w.begin(), w.end(), hsv);
    return MATX_OK;
}
bool root_tri(Matrix& t)
{
    I n = t.n;
    for (I i = 0; i < n; i++) {
        auto z = t(i, i);
        if (z.imag() == 0)
            z.imag(0);
        t(i, i) = std::sqrt(z);
    }
    for (I width = 1; width < n; width++)
        for (I i = 0; i < n - width; i++) {
            I j = i + width;
            Z z = t(i, j);
            for (I k = i + 1; k < j; k++)
                z -= t(i, k) * t(k, j);
            Z denom = t(i, i) + t(j, j);
            if (!std::abs(denom)) {
                if (std::abs(z))
                    return false;
                t(i, j) = 0;
            } else
                t(i, j) = z / denom;
        }
    return std::isfinite(t.norm());
}
template <class T> matx_status_t matrix_function(I n, const T* a, C* out, bool logarithm)
{
    if (n < 1 || !a || !out)
        return MATX_ERR_INVALID_ARG;
    Matrix t(n, n, a), u(n, n);
    Vec w(n);
    if (!schur(t, u, w))
        return MATX_ERR_INTERNAL;
    if (!logarithm) {
        if (!root_tri(t))
            return MATX_ERR_INTERNAL;
    } else {
        for (auto z : w)
            if (z.imag() == 0 && z.real() <= 0)
                return MATX_ERR_INVALID_ARG;
        // Inverse scaling and squaring with the atanh series around identity.
        Matrix id = eye(n);
        int steps = 0;
        while (plus(t, id, -1).norm() > .4 / n) {
            if (++steps > 64 || !root_tri(t))
                return MATX_ERR_INTERNAL;
        }
        auto z = plus(t, id, -1);
        if (!solve(plus(t, id), z))
            return MATX_ERR_INTERNAL;
        auto square = z * z, term = z;
        t = z;
        for (int k = 3; k < 101; k += 2) {
            term = term * square;
            t = plus(t, term, 1. / k);
            if (term.norm() <= std::numeric_limits<double>::epsilon() * t.norm())
                break;
        }
        t = scale(t, std::ldexp(2., steps));
    }
    return (u * t * u.H()).write(out) ? MATX_OK : MATX_ERR_INTERNAL;
}
} // namespace

matx_status_t matx_sylvester_d_i8(matx_int_t m, matx_int_t n, const double* a, const double* b,
                                  const double* c, double* x)
{
    return guarded([&]() -> matx_status_t { return sylvester(m, n, a, b, c, x); });
}
matx_status_t matx_sylvester_z_i8(matx_int_t m, matx_int_t n, const matx_complex_d_t* a,
                                  const matx_complex_d_t* b, const matx_complex_d_t* c, matx_complex_d_t* x)
{
    return guarded([&]() -> matx_status_t { return sylvester(m, n, a, b, c, x); });
}
matx_status_t matx_lyapunov_d_i8(matx_int_t n, const double* a, const double* q, double* x)
{
    return guarded([&]() -> matx_status_t { return lyap(n, a, q, x, false); });
}
matx_status_t matx_lyapunov_z_i8(matx_int_t n, const matx_complex_d_t* a, const matx_complex_d_t* q,
                                 matx_complex_d_t* x)
{
    return guarded([&]() -> matx_status_t { return lyap(n, a, q, x, false); });
}
matx_status_t matx_discrete_lyapunov_d_i8(matx_int_t n, const double* a, const double* q, double* x)
{
    return guarded([&]() -> matx_status_t { return lyap(n, a, q, x, true); });
}
matx_status_t matx_discrete_lyapunov_z_i8(matx_int_t n, const matx_complex_d_t* a, const matx_complex_d_t* q,
                                          matx_complex_d_t* x)
{
    return guarded([&]() -> matx_status_t { return lyap(n, a, q, x, true); });
}
matx_status_t matx_care_d_i8(matx_int_t n, matx_int_t inputs, const double* a, const double* b,
                             const double* q, const double* r, double* x, double* gain)
{
    return guarded([&]() -> matx_status_t { return riccati(n, inputs, a, b, q, r, x, gain, false); });
}
matx_status_t matx_care_z_i8(matx_int_t n, matx_int_t inputs, const matx_complex_d_t* a,
                             const matx_complex_d_t* b, const matx_complex_d_t* q, const matx_complex_d_t* r,
                             matx_complex_d_t* x, matx_complex_d_t* gain)
{
    return guarded([&]() -> matx_status_t { return riccati(n, inputs, a, b, q, r, x, gain, false); });
}
matx_status_t matx_dare_d_i8(matx_int_t n, matx_int_t inputs, const double* a, const double* b,
                             const double* q, const double* r, double* x, double* gain)
{
    return guarded([&]() -> matx_status_t { return riccati(n, inputs, a, b, q, r, x, gain, true); });
}
matx_status_t matx_dare_z_i8(matx_int_t n, matx_int_t inputs, const matx_complex_d_t* a,
                             const matx_complex_d_t* b, const matx_complex_d_t* q, const matx_complex_d_t* r,
                             matx_complex_d_t* x, matx_complex_d_t* gain)
{
    return guarded([&]() -> matx_status_t { return riccati(n, inputs, a, b, q, r, x, gain, true); });
}
matx_status_t matx_frequency_response_d_i8(matx_int_t n, matx_int_t inputs, matx_int_t outputs,
                                           const double* a, const double* b, const double* c, const double* d,
                                           const double* e, matx_int_t count, const double* omega,
                                           matx_complex_d_t* response)
{
    return guarded([&]() -> matx_status_t {
        return response_impl(n, inputs, outputs, a, b, c, d, e, count, omega, response);
    });
}
matx_status_t matx_frequency_response_z_i8(matx_int_t n, matx_int_t inputs, matx_int_t outputs,
                                           const matx_complex_d_t* a, const matx_complex_d_t* b,
                                           const matx_complex_d_t* c, const matx_complex_d_t* d,
                                           const matx_complex_d_t* e, matx_int_t count, const double* omega,
                                           matx_complex_d_t* response)
{
    return guarded([&]() -> matx_status_t {
        return response_impl(n, inputs, outputs, a, b, c, d, e, count, omega, response);
    });
}
matx_status_t matx_balanced_truncation_d_i8(matx_int_t n, matx_int_t inputs, matx_int_t outputs,
                                            matx_int_t order, const double* a, const double* b,
                                            const double* c, double* ar, double* br, double* cr,
                                            double* hankel_values)
{
    return guarded([&]() -> matx_status_t {
        return balance(n, inputs, outputs, order, a, b, c, ar, br, cr, hankel_values);
    });
}
matx_status_t matx_balanced_truncation_z_i8(matx_int_t n, matx_int_t inputs, matx_int_t outputs,
                                            matx_int_t order, const matx_complex_d_t* a,
                                            const matx_complex_d_t* b, const matx_complex_d_t* c,
                                            matx_complex_d_t* ar, matx_complex_d_t* br, matx_complex_d_t* cr,
                                            double* hankel_values)
{
    return guarded([&]() -> matx_status_t {
        return balance(n, inputs, outputs, order, a, b, c, ar, br, cr, hankel_values);
    });
}
matx_status_t matx_sqrtm_d_i8(matx_int_t n, const double* a, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return matrix_function(n, a, out, false); });
}
matx_status_t matx_sqrtm_z_i8(matx_int_t n, const matx_complex_d_t* a, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return matrix_function(n, a, out, false); });
}
matx_status_t matx_logm_d_i8(matx_int_t n, const double* a, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return matrix_function(n, a, out, true); });
}
matx_status_t matx_logm_z_i8(matx_int_t n, const matx_complex_d_t* a, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return matrix_function(n, a, out, true); });
}
