#pragma once
#include "matx/matx_func.h"
#include "matx/matx_types_internal.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace matx_numeric
{
using I = matx_int_t;
using Z = std::complex<double>;
using C = matx_complex_d_t;
template <class F> matx_status_t guarded(F f) noexcept
{
    try {
        return f();
    } catch (const std::bad_alloc&) {
        return MATX_ERR_OUT_OF_MEMORY;
    } catch (const std::length_error&) {
        return MATX_ERR_INVALID_ARG;
    } catch (...) {
        return MATX_ERR_INTERNAL;
    }
}
inline Z val(C z)
{
    return {z.real, z.imag};
}
inline double val(double v)
{
    return v;
}
inline C pack(Z z)
{
    return {z.real(), z.imag()};
}
inline double pack(double v)
{
    return v;
}
inline Z adj(Z z)
{
    return std::conj(z);
}
inline double adj(double v)
{
    return v;
}
inline bool op_ok(matx_trans_t t)
{
    return t == MATX_NO_TRANS || t == MATX_TRANS || t == MATX_CONJ_TRANS;
}
template <class V> bool vector_ok(V x)
{
    return x && x->data && x->n > 0 && x->stride > 0 && x->n - 1 <= MATX_INT_MAX / x->stride;
}
template <class V> auto& elem(V x, I i)
{
    return x->data[i * x->stride];
}
template <class M> bool matrix_ok(M a)
{
    if (!a || a->nrows <= 0 || a->ncols <= 0 || a->nnz < 0 || a->nnz > a->nnz_capacity || !a->rows ||
        !a->columns || !a->values)
        return false;
    for (I k = 0; k < a->nnz; k++)
        if (a->rows[k] < 0 || a->rows[k] >= a->nrows || a->columns[k] < 0 || a->columns[k] >= a->ncols)
            return false;
    return true;
}
template <class M> void invalidate(M a, bool structure)
{
    matx_handles_destroy(a->backend_handles, &a->num_backend_handles);
    if (a->handle_csc) {
        if (structure)
            a->handle_csc->struct_update = 1;
        else
            a->handle_csc->only_value_update = 1;
    }
}
inline size_t product(I a, I b)
{
    if (a < 0 || b < 0 || (b && a > MATX_INT_MAX / b))
        throw std::length_error("matrix size");
    return size_t(a) * b;
}
inline bool indices(I n, const I* idx, I limit)
{
    if (n < 0 || (n && !idx))
        return false;
    for (I i = 0; i < n; i++)
        if (idx[i] < 0 || idx[i] >= limit)
            return false;
    return true;
}
} // namespace matx_numeric
