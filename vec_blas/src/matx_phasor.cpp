#include "matx/matx_phasor.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include <numbers>
namespace
{
double wrap(double x)
{
    constexpr double pi = std::numbers::pi;
    double y = std::remainder(x, 2 * pi);
    return y == pi ? -pi : y;
}
template <class V> auto snapshot(V x)
{
    std::vector<std::remove_reference_t<decltype(elem(x, 0))>> a(x->n);
    for (I i = 0; i < x->n; i++)
        a[i] = elem(x, i);
    return a;
}
template <class X, class Y, class F> matx_status_t map_vec(X x, X b, Y y, F f)
{
    if (!vector_ok(x) || !vector_ok(b) || !vector_ok(y) || x->n != b->n || x->n != y->n)
        return MATX_ERR_INVALID_ARG;
    std::vector<std::remove_reference_t<decltype(elem(y, 0))>> tmp(x->n);
    for (I i = 0; i < x->n; i++)
        tmp[i] = pack(f(val(elem(x, i)), val(elem(b, i))));
    for (I i = 0; i < x->n; i++)
        elem(y, i) = tmp[i];
    return MATX_OK;
}
} // namespace
matx_status_t matx_vec_arg_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y)
{
    return guarded(
        [&]() -> matx_status_t { return map_vec(x, x, y, [](auto u, auto) { return std::arg(u); }); });
}
matx_status_t matx_vec_abs2_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y)
{
    return guarded(
        [&]() -> matx_status_t { return map_vec(x, x, y, [](auto u, auto) { return std::norm(u); }); });
}
matx_status_t matx_vec_cis_d_i8(matx_vec_d_i8_t x, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        return map_vec(x, x, y, [](auto u, auto) { return Z(std::cos(u), std::sin(u)); });
    });
}
matx_status_t matx_vec_wrap_angle_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t { return map_vec(x, x, y, [](auto u, auto) { return wrap(u); }); });
}
matx_status_t matx_vec_reciprocal_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t { return map_vec(x, x, y, [](auto u, auto) { return 1.0 / u; }); });
}
matx_status_t matx_vec_reciprocal_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t { return map_vec(x, x, y, [](auto u, auto) { return 1.0 / u; }); });
}
matx_status_t matx_vec_polar_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        return map_vec(x, b, y, [](auto u, auto v) { return Z(u * std::cos(v), u * std::sin(v)); });
    });
}
matx_status_t matx_vec_cartesian_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b, matx_vec_z_i8_t y)
{
    return guarded(
        [&]() -> matx_status_t { return map_vec(x, b, y, [](auto u, auto v) { return Z(u, v); }); });
}
matx_status_t matx_vec_atan2_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t b, matx_vec_d_i8_t y)
{
    return guarded(
        [&]() -> matx_status_t { return map_vec(x, b, y, [](auto u, auto v) { return std::atan2(u, v); }); });
}
matx_status_t matx_vec_mul_conj_z_i8(matx_vec_z_i8_t x, matx_vec_z_i8_t b, matx_vec_z_i8_t y)
{
    return guarded(
        [&]() -> matx_status_t { return map_vec(x, b, y, [](auto u, auto v) { return u * std::conj(v); }); });
}
matx_status_t matx_vec_sincos_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t s, matx_vec_d_i8_t c)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(s) || !vector_ok(c) || s->data == c->data || x->n != s->n ||
            s->n != c->n)
            return MATX_ERR_INVALID_ARG;
        auto tmp = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            elem(s, i) = std::sin(tmp[i]);
            elem(c, i) = std::cos(tmp[i]);
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_unwrap_d_i8(matx_vec_d_i8_t x, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || x->n != y->n)
            return MATX_ERR_INVALID_ARG;
        auto a = snapshot(x);
        elem(y, 0) = a[0];
        for (matx_int_t i = 1; i < x->n; i++)
            elem(y, i) = elem(y, i - 1) + wrap(a[i] - a[i - 1]);
        return MATX_OK;
    });
}
matx_status_t matx_vec_gather_d_i8(matx_vec_d_i8_t x, const matx_int_t* index, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(y->n, index, x->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < y->n; i++) {
            elem(y, i) = a[index[i]];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_gather_z_i8(matx_vec_z_i8_t x, const matx_int_t* index, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(y->n, index, x->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < y->n; i++) {
            elem(y, i) = a[index[i]];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_permute_d_i8(matx_vec_d_i8_t x, const matx_int_t* index, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(y->n, index, x->n))
            return MATX_ERR_INVALID_ARG;
        if (x->n != y->n)
            return MATX_ERR_INVALID_ARG;
        std::vector<bool> seen(x->n);
        for (matx_int_t i = 0; i < x->n; i++) {
            if (seen[index[i]])
                return MATX_ERR_INVALID_ARG;
            seen[index[i]] = true;
        }
        auto a = snapshot(x);
        for (matx_int_t i = 0; i < y->n; i++) {
            elem(y, i) = a[index[i]];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_permute_z_i8(matx_vec_z_i8_t x, const matx_int_t* index, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(y->n, index, x->n))
            return MATX_ERR_INVALID_ARG;
        if (x->n != y->n)
            return MATX_ERR_INVALID_ARG;
        std::vector<bool> seen(x->n);
        for (matx_int_t i = 0; i < x->n; i++) {
            if (seen[index[i]])
                return MATX_ERR_INVALID_ARG;
            seen[index[i]] = true;
        }
        auto a = snapshot(x);
        for (matx_int_t i = 0; i < y->n; i++) {
            elem(y, i) = a[index[i]];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_d_i8(matx_vec_d_i8_t x, const matx_int_t* index, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            elem(y, index[i]) = a[i];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_z_i8(matx_vec_z_i8_t x, const matx_int_t* index, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            elem(y, index[i]) = a[i];
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_add_d_i8(matx_vec_d_i8_t x, const matx_int_t* index, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + 1.0 * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_add_z_i8(matx_vec_z_i8_t x, const matx_int_t* index, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + 1.0 * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_sub_d_i8(matx_vec_d_i8_t x, const matx_int_t* index, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + -1.0 * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_scatter_sub_z_i8(matx_vec_z_i8_t x, const matx_int_t* index, matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + -1.0 * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_indexed_axpy_d_i8(double alpha, matx_vec_d_i8_t x, const matx_int_t* index,
                                         matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + val(alpha) * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_indexed_axpy_z_i8(matx_complex_d_t alpha, matx_vec_z_i8_t x, const matx_int_t* index,
                                         matx_vec_z_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || !indices(x->n, index, y->n))
            return MATX_ERR_INVALID_ARG;

        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            auto& v = elem(y, index[i]);
            v = pack(val(v) + val(alpha) * val(a[i]));
        }
        return MATX_OK;
    });
}
matx_status_t matx_vec_masked_fill_d_i8(matx_vec_d_i8_t y, const bool* mask, double value)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(y) || !mask)
            return MATX_ERR_INVALID_ARG;
        for (matx_int_t i = 0; i < y->n; i++)
            if (mask[i])
                elem(y, i) = value;
        return MATX_OK;
    });
}
matx_status_t matx_vec_masked_fill_z_i8(matx_vec_z_i8_t y, const bool* mask, matx_complex_d_t value)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(y) || !mask)
            return MATX_ERR_INVALID_ARG;
        for (matx_int_t i = 0; i < y->n; i++)
            if (mask[i])
                elem(y, i) = value;
        return MATX_OK;
    });
}
matx_status_t matx_vec_complex_to_real_block_z_i8(matx_vec_z_i8_t x, matx_vec_d_i8_t y)
{
    return guarded([&]() -> matx_status_t {
        if (!vector_ok(x) || !vector_ok(y) || x->n > MATX_INT_MAX / 2 || y->n != 2 * x->n)
            return MATX_ERR_INVALID_ARG;
        auto a = snapshot(x);
        for (matx_int_t i = 0; i < x->n; i++) {
            elem(y, i) = a[i].real;
            elem(y, i + x->n) = a[i].imag;
        }
        return MATX_OK;
    });
}
