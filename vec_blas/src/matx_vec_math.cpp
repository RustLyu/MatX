#include "matx/matx_vec_compute.h"
#include "matx/matx_types_internal.h"
#include <cmath>
#include <complex>
#if MATX_ENABLE_BLIS
#include <blis.h>
#else
#include <cblas.h>
#endif

namespace {
using Z = std::complex<double>;
double load(double x) { return x; }
Z load(matx_complex_d_t x) { return {x.real, x.imag}; }
double store(double x) { return x; }
matx_complex_d_t store(Z x) { return {x.real(), x.imag()}; }
double score(double x) { return std::abs(x); }
double score(Z x) { return std::abs(x.real()) + std::abs(x.imag()); }

template<class V>
bool valid(V x) { return x && x->data && x->stride > 0 && x->n > 0; }

template<class V, class Fn>
matx_status_t transform(V x, V y, V out, Fn fn)
{
    if (!valid(x) || !valid(y) || !valid(out) || x->n != y->n || x->n != out->n)
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < x->n; ++i)
        out->data[i*out->stride] = store(fn(load(x->data[i*x->stride]), load(y->data[i*y->stride])));
    return MATX_OK;
}
}

matx_status_t matx_vec_mul_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y, matx_vec_d_i8_t out)
{
    return transform(x, y, out, [](auto a, auto b) { return a*b; });
}

matx_status_t matx_vec_div_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y, matx_vec_d_i8_t out)
{
    return transform(x, y, out, [](auto a, auto b) { return a/b; });
}

matx_status_t matx_vec_exp_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::exp(a); });
}

matx_status_t matx_vec_log_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::log(a); });
}

matx_status_t matx_vec_sqrt_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::sqrt(a); });
}

matx_status_t matx_vec_iamin_d_i8(matx_vec_d_i8_t x, matx_int64_t* index)
{
    if (!valid(x) || !index) return MATX_ERR_INVALID_ARG;
    *index = 0;
    double best = score(load(x->data[0]));
    for (matx_int64_t i = 1; i < x->n; ++i) {
        double current = score(load(x->data[i*x->stride]));
        if (current < best) { best = current; *index = i; }
    }
    return MATX_OK;
}

matx_status_t matx_vec_sum_d_i8(matx_vec_d_i8_t x, double* sum)
{
    if (!valid(x) || !sum) return MATX_ERR_INVALID_ARG;
    double result{};
    for (matx_int64_t i = 0; i < x->n; ++i)
        result += load(x->data[i*x->stride]);
    *sum = store(result);
    return MATX_OK;
}

matx_status_t matx_vec_mul_add_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y, matx_vec_d_i8_t out)
{
    if (!valid(x) || !valid(y) || !valid(out) || x->n != y->n || x->n != out->n)
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < x->n; ++i) {
        auto& dst = out->data[i*out->stride];
        dst = store(load(x->data[i*x->stride]) * load(y->data[i*y->stride]) + load(dst));
    }
    return MATX_OK;
}

matx_status_t matx_vec_mul_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t y, matx_vec_z_i8_t out)
{
    return transform(x, y, out, [](auto a, auto b) { return a*b; });
}

matx_status_t matx_vec_div_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t y, matx_vec_z_i8_t out)
{
    return transform(x, y, out, [](auto a, auto b) { return a/b; });
}

matx_status_t matx_vec_exp_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::exp(a); });
}

matx_status_t matx_vec_log_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::log(a); });
}

matx_status_t matx_vec_sqrt_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::sqrt(a); });
}

matx_status_t matx_vec_conj_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t out)
{
    return transform(x, x, out, [](auto a, auto) { return std::conj(a); });
}

matx_status_t matx_vec_iamin_z_i8(matx_vec_z_i8_t x, matx_int64_t* index)
{
    if (!valid(x) || !index) return MATX_ERR_INVALID_ARG;
    *index = 0;
    double best = score(load(x->data[0]));
    for (matx_int64_t i = 1; i < x->n; ++i) {
        double current = score(load(x->data[i*x->stride]));
        if (current < best) { best = current; *index = i; }
    }
    return MATX_OK;
}

matx_status_t matx_vec_sum_z_i8(matx_vec_z_i8_t x, matx_complex_d_t* sum)
{
    if (!valid(x) || !sum) return MATX_ERR_INVALID_ARG;
    Z result{};
    for (matx_int64_t i = 0; i < x->n; ++i)
        result += load(x->data[i*x->stride]);
    *sum = store(result);
    return MATX_OK;
}

matx_status_t matx_vec_mul_add_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t y, matx_vec_z_i8_t out)
{
    if (!valid(x) || !valid(y) || !valid(out) || x->n != y->n || x->n != out->n)
        return MATX_ERR_INVALID_ARG;
    for (matx_int64_t i = 0; i < x->n; ++i) {
        auto& dst = out->data[i*out->stride];
        dst = store(load(x->data[i*x->stride]) * load(y->data[i*y->stride]) + load(dst));
    }
    return MATX_OK;
}

matx_status_t matx_vec_minmax_d_i8(matx_vec_d_i8_t x, double* minimum, double* maximum)
{
    if (!valid(x) || !minimum || !maximum || minimum == maximum) return MATX_ERR_INVALID_ARG;
    double low = x->data[0], high = low;
    for (matx_int64_t i = 1; i < x->n; ++i) {
        low = std::fmin(low, x->data[i*x->stride]);
        high = std::fmax(high, x->data[i*x->stride]);
    }
    *minimum = low;
    *maximum = high;
    return MATX_OK;
}

matx_status_t matx_vec_rotm_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y, const double* params)
{
    if (!valid(x) || !valid(y) || !params || x->n != y->n || x->data == y->data)
        return MATX_ERR_INVALID_ARG;
    cblas_drotm(x->n, x->data, x->stride, y->data, y->stride, params);
    return MATX_OK;
}

matx_status_t matx_vec_rotmg_d_i8(double* d1, double* d2, double* x, double y, double* params)
{
    if (!d1 || !d2 || !x || !params) return MATX_ERR_INVALID_ARG;
    cblas_drotmg(d1, d2, x, y, params);
    return MATX_OK;
}
