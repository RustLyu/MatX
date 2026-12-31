#include "matx/matx_signal.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include <numbers>
#include <numeric>
namespace
{
constexpr double pi = std::numbers::pi;
using Spectrum = std::vector<Z>;
using Vec = std::vector<double>;
void radix2(Spectrum& x, bool inverse)
{
    size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n / 2;
        while (j & bit) {
            j ^= bit;
            bit /= 2;
        }
        j ^= bit;
        if (i < j)
            std::swap(x[i], x[j]);
    }
    for (size_t half = 1; half < n; half *= 2) {
        double angle = (inverse ? pi : -pi) / double(half);
        for (size_t k = 0; k < half; k++) {
            Z w = std::polar(1., angle * k);
            for (size_t i = k; i < n; i += 2 * half) {
                Z t = w * x[i + half];
                x[i + half] = x[i] - t;
                x[i] += t;
            }
        }
    }
    if (inverse)
        for (auto& z : x)
            z /= double(n);
}
void fft(Spectrum& x, bool inverse)
{
    size_t n = x.size();
    if (!(n & (n - 1))) {
        radix2(x, inverse);
        return;
    }
    // Bluestein chirp convolution for non-power-of-two lengths.
    size_t m = 1;
    while (m < 2 * n - 1) {
        if (m > x.max_size() / 2)
            throw std::length_error("FFT size");
        m *= 2;
    }
    Spectrum a(m), b(m), chirp(n);
    for (size_t k = 0; k < n; k++) {
        double phase = double(std::fmod((long double)k * k, 2.L * n) / n);
        chirp[k] = std::polar(1., (inverse ? pi : -pi) * phase);
        a[k] = x[k] * chirp[k];
        b[k] = adj(chirp[k]);
        if (k)
            b[m - k] = b[k];
    }
    radix2(a, false);
    radix2(b, false);
    for (size_t i = 0; i < m; i++)
        a[i] *= b[i];
    radix2(a, true);
    for (size_t i = 0; i < n; i++)
        x[i] = a[i] * chirp[i] / (inverse ? double(n) : 1.);
}
matx_status_t transform(I n, const C* x, C* y, bool inverse)
{
    if (n < 1 || !x || !y)
        return MATX_ERR_INVALID_ARG;
    Spectrum a(n);
    for (I i = 0; i < n; i++)
        a[i] = val(x[i]);
    fft(a, inverse);
    for (I i = 0; i < n; i++)
        y[i] = pack(a[i]);
    return MATX_OK;
}
matx_status_t forward_real(I n, const double* x, C* y)
{
    if (n < 1 || !x || !y)
        return MATX_ERR_INVALID_ARG;
    Spectrum a(n);
    for (I i = 0; i < n; i++)
        a[i] = x[i];
    fft(a, false);
    for (I i = 0; i <= n / 2; i++)
        y[i] = pack(a[i]);
    y[0].imag = 0;
    if (n % 2 == 0)
        y[n / 2].imag = 0;
    return MATX_OK;
}
matx_status_t inverse_real(I n, const C* x, double* y)
{
    if (n < 1 || !x || !y || x[0].imag != 0 || (n % 2 == 0 && x[n / 2].imag != 0))
        return MATX_ERR_INVALID_ARG;
    Spectrum a(n);
    for (I i = 0; i < n; i++)
        a[i] = i <= n / 2 ? val(x[i]) : adj(val(x[n - i]));
    fft(a, true);
    for (I i = 0; i < n; i++)
        y[i] = a[i].real();
    return MATX_OK;
}
double end_slope(double h, double k, double a, double b)
{
    double s = ((2 * h + k) * a - h * b) / (h + k);
    if (std::signbit(s) != std::signbit(a) || a == 0)
        return 0;
    if (std::signbit(a) != std::signbit(b) && std::abs(s) > 3 * std::abs(a))
        return 3 * a;
    return s;
}
matx_status_t interpolate(matx_interp_method_t method, I n, const double* x, const double* y, I count,
                          const double* q, double* out)
{
    if (n < 2 || count < 1 || !x || !y || !q || !out || method < MATX_INTERP_LINEAR ||
        method > MATX_INTERP_PCHIP)
        return MATX_ERR_INVALID_ARG;
    Vec h(n - 1), d(n - 1), s(n), result(count);
    for (I i = 0; i < n; i++) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || (i && x[i] <= x[i - 1]))
            return MATX_ERR_INVALID_ARG;
        if (i) {
            h[i - 1] = x[i] - x[i - 1];
            d[i - 1] = (y[i] - y[i - 1]) / h[i - 1];
        }
    }
    if (method == MATX_INTERP_NATURAL_CUBIC) {
        Vec upper(n);
        for (I i = 1; i < n - 1; i++) {
            double den = 2 * (h[i - 1] + h[i]) - h[i - 1] * upper[i - 1];
            upper[i] = h[i] / den;
            s[i] = (6 * (d[i] - d[i - 1]) - h[i - 1] * s[i - 1]) / den;
        }
        for (I i = n - 2; i > 0; i--)
            s[i] -= upper[i] * s[i + 1];
    }
    if (method == MATX_INTERP_PCHIP) {
        s[0] = s[n - 1] = d[0];
        if (n > 2) {
            s[0] = end_slope(h[0], h[1], d[0], d[1]);
            s[n - 1] = end_slope(h[n - 2], h[n - 3], d[n - 2], d[n - 3]);
        }
        for (I i = 1; i < n - 1; i++)
            if (d[i - 1] && d[i] && std::signbit(d[i - 1]) == std::signbit(d[i])) {
                double a = 2 * h[i] + h[i - 1], b = h[i] + 2 * h[i - 1];
                s[i] = (a + b) / (a / d[i - 1] + b / d[i]);
            }
    }
    for (I k = 0; k < count; k++) {
        if (!(q[k] >= x[0] && q[k] <= x[n - 1]))
            return MATX_ERR_INVALID_ARG;
        I i = std::min<I>(n - 2, I(std::upper_bound(x, x + n, q[k]) - x) - 1);
        double t = (q[k] - x[i]) / h[i], u = 1 - t;
        double z = std::lerp(y[i], y[i + 1], t);
        if (method == MATX_INTERP_NATURAL_CUBIC)
            z += h[i] * h[i] * ((u * u * u - u) * s[i] + (t * t * t - t) * s[i + 1]) / 6;
        if (method == MATX_INTERP_PCHIP)
            z = u * u * ((1 + 2 * t) * y[i] + t * h[i] * s[i]) +
                t * t * ((1 + 2 * u) * y[i + 1] - u * h[i] * s[i + 1]);
        if (!std::isfinite(z))
            return MATX_ERR_INTERNAL;
        result[k] = z;
    }
    std::copy(result.begin(), result.end(), out);
    return MATX_OK;
}
matx_status_t find_root(matx_root_method_t method, matx_scalar_fn_t f, void* ctx, double a, double b,
                        double tol, I limit, double* root)
{
    if (!f || !root || !std::isfinite(a) || !std::isfinite(b) || a == b || !(tol > 0) ||
        !std::isfinite(tol) || limit < 1 || method < MATX_ROOT_BISECTION || method > MATX_ROOT_BRENT)
        return MATX_ERR_INVALID_ARG;
    double fa = f(ctx, a), fb = f(ctx, b);
    if (!std::isfinite(fa) || !std::isfinite(fb))
        return MATX_ERR_INTERNAL;
    if (!fa || !fb) {
        *root = fa ? b : a;
        return MATX_OK;
    }
    if (method != MATX_ROOT_SECANT && std::signbit(fa) == std::signbit(fb))
        return MATX_ERR_INVALID_ARG;
    const double initial = std::min(std::abs(fa), std::abs(fb));
    double c = a, fc = fa, d = c;
    bool bisected = true;
    for (I k = 0; k < limit; k++) {
        // A sign change lets us safeguard a stalled secant step with bisection.
        bool bracket = std::signbit(fa) != std::signbit(fb);
        if (bracket && std::abs(fa) < std::abs(fb)) {
            std::swap(a, b);
            std::swap(fa, fb);
        }
        if (std::abs(a - b) <= tol && bracket) {
            *root = b;
            return MATX_OK;
        }
        if (fa == fb)
            return MATX_ERR_INTERNAL;
        double s = b - fb * ((b - a) / (fb - fa));
        if (method == MATX_ROOT_BRENT) {
            if (fa != fc && fb != fc)
                s = a * (fb / (fa - fb)) * (fc / (fa - fc)) + b * (fa / (fb - fa)) * (fc / (fb - fc)) +
                    c * (fa / (fc - fa)) * (fb / (fc - fb));
            double guard = std::lerp(a, b, .25), span = bisected ? std::abs(b - c) : std::abs(c - d);
            bisected = !(s > std::min(guard, b) && s < std::max(guard, b)) || std::abs(s - b) >= span / 2 ||
                       span < tol;
            if (bisected)
                s = std::midpoint(a, b);
        }
        if (method == MATX_ROOT_BISECTION || (method == MATX_ROOT_SECANT && bracket &&
                                              (!std::isfinite(s) || std::abs(s - b) < .1 * std::abs(a - b) ||
                                               !(s > std::min(a, b) && s < std::max(a, b)))))
            s = std::midpoint(a, b);
        if (!std::isfinite(s))
            return MATX_ERR_INTERNAL;
        double fs = f(ctx, s);
        if (!std::isfinite(fs))
            return MATX_ERR_INTERNAL;
        if (!fs || (method == MATX_ROOT_SECANT && !bracket && std::abs(b - s) <= tol &&
                    std::abs(fs) < std::abs(fb) &&
                    std::abs(fs) <= std::sqrt(std::numeric_limits<double>::epsilon()) * initial)) {
            *root = s;
            return MATX_OK;
        }
        d = c;
        c = b;
        fc = fb;
        if (method == MATX_ROOT_SECANT && !bracket) {
            a = b;
            fa = fb;
            b = s;
            fb = fs;
        } else if (std::signbit(fs) == std::signbit(fa)) {
            a = s;
            fa = fs;
        } else {
            b = s;
            fb = fs;
        }
    }
    return MATX_ERR_INTERNAL;
}
matx_status_t integrate(matx_quad_method_t method, matx_scalar_fn_t f, void* ctx, double a, double b, I n,
                        double* out)
{
    if (!f || !out || n < 1 || n == MATX_INT_MAX || !std::isfinite(a) || !std::isfinite(b) ||
        method < MATX_QUAD_TRAPEZOID || method > MATX_QUAD_GAUSS_LEGENDRE ||
        (method == MATX_QUAD_SIMPSON && n % 2))
        return MATX_ERR_INVALID_ARG;
    double h = (b - a) / n;
    long double sum = 0;
    if (method == MATX_QUAD_GAUSS_LEGENDRE) {
        constexpr double x[] = {.1834346424956498, .525532409916329, .7966664774136267, .9602898564975363};
        constexpr double w[] = {.362683783378362, .3137066458778873, .2223810344533745, .1012285362903763};
        for (I i = 0; i < n; i++) {
            double m = a + (i + .5) * h;
            for (int j = 0; j < 4; j++) {
                double r = h * .5 * x[j];
                sum += w[j] * (f(ctx, m - r) + f(ctx, m + r));
            }
        }
        sum *= h * .5;
    } else {
        bool simpson = method == MATX_QUAD_SIMPSON;
        sum = f(ctx, a) + f(ctx, b);
        for (I i = 1; i < n; i++)
            sum += (simpson && i % 2 ? 4. : 2.) * f(ctx, a + i * h);
        sum *= h / (simpson ? 3 : 2);
    }
    if (!std::isfinite(double(sum)))
        return MATX_ERR_INTERNAL;
    *out = double(sum);
    return MATX_OK;
}
template <class T> matx_status_t structured(I m, I n, const T* col, const T* row, T* out, bool hankel)
{
    if (!col || !row || !out || m <= 0 || n <= 0 || val(col[hankel ? m - 1 : 0]) != val(row[0]))
        return MATX_ERR_INVALID_ARG;
    std::vector<T> tmp(product(m, n));
    for (I j = 0; j < n; j++)
        for (I i = 0; i < m; i++)
            tmp[i + j * m] =
                hankel ? (j < m - i ? col[i + j] : row[j - (m - 1 - i)]) : (i >= j ? col[i - j] : row[j - i]);
    std::copy(tmp.begin(), tmp.end(), out);
    return MATX_OK;
}
template <class T> matx_status_t powers(I m, I n, const T* nodes, T* out)
{
    if (!nodes || !out || m <= 0 || n <= 0)
        return MATX_ERR_INVALID_ARG;
    std::vector<T> tmp(product(m, n));
    for (I i = 0; i < m; i++) {
        auto x = val(nodes[i]);
        decltype(x) p = 1;
        for (I j = 0; j < n; j++) {
            tmp[j * m + i] = pack(p);
            p *= x;
        }
    }
    std::copy(tmp.begin(), tmp.end(), out);
    return MATX_OK;
}
} // namespace

matx_status_t matx_fft_z_i8(matx_int_t n, const matx_complex_d_t* x, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return transform(n, x, y, false); });
}
matx_status_t matx_ifft_z_i8(matx_int_t n, const matx_complex_d_t* x, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return transform(n, x, y, true); });
}
matx_status_t matx_rfft_d_i8(matx_int_t n, const double* x, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return forward_real(n, x, y); });
}
matx_status_t matx_irfft_d_i8(matx_int_t n, const matx_complex_d_t* bins, double* y)
{
    return guarded([&]() -> matx_status_t { return inverse_real(n, bins, y); });
}
matx_status_t matx_interp1_d_i8(matx_interp_method_t method, matx_int_t n, const double* x, const double* y,
                                matx_int_t count, const double* query, double* out)
{
    return guarded([&]() -> matx_status_t { return interpolate(method, n, x, y, count, query, out); });
}
matx_status_t matx_root_d_i8(matx_root_method_t method, matx_scalar_fn_t fn, void* ctx, double a, double b,
                             double xtol, matx_int_t max_iter, double* root)
{
    return guarded([&]() -> matx_status_t { return find_root(method, fn, ctx, a, b, xtol, max_iter, root); });
}
matx_status_t matx_quadrature_d_i8(matx_quad_method_t method, matx_scalar_fn_t fn, void* ctx, double a,
                                   double b, matx_int_t panels, double* integral)
{
    return guarded([&]() -> matx_status_t { return integrate(method, fn, ctx, a, b, panels, integral); });
}
matx_status_t matx_toeplitz_d_i8(matx_int_t m, matx_int_t n, const double* first_col, const double* first_row,
                                 double* out)
{
    return guarded([&]() -> matx_status_t { return structured(m, n, first_col, first_row, out, false); });
}
matx_status_t matx_toeplitz_z_i8(matx_int_t m, matx_int_t n, const matx_complex_d_t* first_col,
                                 const matx_complex_d_t* first_row, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return structured(m, n, first_col, first_row, out, false); });
}
matx_status_t matx_hankel_d_i8(matx_int_t m, matx_int_t n, const double* first_col, const double* last_row,
                               double* out)
{
    return guarded([&]() -> matx_status_t { return structured(m, n, first_col, last_row, out, true); });
}
matx_status_t matx_hankel_z_i8(matx_int_t m, matx_int_t n, const matx_complex_d_t* first_col,
                               const matx_complex_d_t* last_row, matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return structured(m, n, first_col, last_row, out, true); });
}
matx_status_t matx_vandermonde_d_i8(matx_int_t m, matx_int_t n, const double* nodes, double* out)
{
    return guarded([&]() -> matx_status_t { return powers(m, n, nodes, out); });
}
matx_status_t matx_vandermonde_z_i8(matx_int_t m, matx_int_t n, const matx_complex_d_t* nodes,
                                    matx_complex_d_t* out)
{
    return guarded([&]() -> matx_status_t { return powers(m, n, nodes, out); });
}
