#include "matx/matx_block_sparse.h"
#include "../../core/src/matx_numeric.hpp"
using namespace matx_numeric;
#include <memory>
#include <map>
template <class S> struct Blocks {
    I m, n, size;
    std::vector<I> offsets, columns;
    std::vector<S> values;
};
struct matx_bsr_d : Blocks<double> {
};
struct matx_bsr_z : Blocks<C> {
};
namespace
{
template <class M, class B> matx_status_t compress(M a, I s, B* out)
{
    if (!matrix_ok(a) || s <= 0 || !out || *out)
        return MATX_ERR_INVALID_ARG;
    using S = std::remove_reference_t<decltype(a->values[0])>;
    size_t area = product(s, s);
    I rows = (a->nrows - 1) / s + 1;
    if (rows == MATX_INT_MAX)
        return MATX_ERR_INVALID_ARG;
    auto p = std::make_unique<std::remove_pointer_t<B>>();
    p->m = a->nrows;
    p->n = a->ncols;
    p->size = s;
    std::map<std::pair<I, I>, I> blocks;
    for (I k = 0; k < a->nnz; k++)
        blocks[{a->rows[k] / s, a->columns[k] / s}] = 0;
    p->offsets.resize(size_t(rows) + 1);
    p->values.resize(product(I(blocks.size()), I(area)));
    for (auto& [key, idx] : blocks) {
        idx = I(p->columns.size());
        p->columns.push_back(key.second);
        p->offsets[key.first + 1]++;
    }
    for (I i = 0; i < rows; i++)
        p->offsets[i + 1] += p->offsets[i];
    for (I k = 0; k < a->nnz; k++) {
        I i = a->rows[k], j = a->columns[k];
        S& v = p->values[area * blocks.at({i / s, j / s}) + (i % s) * s + j % s];
        v = pack(val(v) + val(a->values[k]));
    }
    *out = p.release();
    return MATX_OK;
}
template <class B, class S>
matx_status_t view(B a, I* m, I* n, I* size, I* count, const I** offsets, const I** columns, const S** values)
{
    if (!a || !m || !n || !size || !count || !offsets || !columns || !values)
        return MATX_ERR_INVALID_ARG;
    *m = a->m;
    *n = a->n;
    *size = a->size;
    *count = I(a->columns.size());
    *offsets = a->offsets.data();
    *columns = a->columns.data();
    *values = a->values.data();
    return MATX_OK;
}
template <class S, class B> matx_status_t apply_blocks(S alpha, B a, I nrhs, const S* x, S beta, S* y)
{
    if (!a || !x || !y || nrhs <= 0)
        return MATX_ERR_INVALID_ARG;
    product(a->n, nrhs);
    std::vector<S> tmp(product(a->m, nrhs));
    using T = decltype(val(alpha));
    I s = a->size;
    for (I rhs = 0; rhs < nrhs; rhs++)
        for (I i = 0; i < a->m; i++) {
            T z{};
            for (I k = a->offsets[i / s]; k < a->offsets[i / s + 1]; k++) {
                I j = a->columns[k] * s;
                for (I t = 0; t < std::min(s, a->n - j); t++)
                    z += val(a->values[(k * s + i % s) * s + t]) * val(x[rhs * a->n + j + t]);
            }
            I p = rhs * a->m + i;
            tmp[p] = pack(val(alpha) * z + (val(beta) == T{} ? T{} : val(beta) * val(y[p])));
        }
    std::copy(tmp.begin(), tmp.end(), y);
    return MATX_OK;
}
} // namespace

matx_status_t matx_bsr_create_d_i8(matx_coo_d_i8_t a, matx_int_t block_size, matx_bsr_d_t* out)
{
    return guarded([&]() -> matx_status_t { return compress(a, block_size, out); });
}
matx_status_t matx_bsr_create_z_i8(matx_coo_z_i8_t a, matx_int_t block_size, matx_bsr_z_t* out)
{
    return guarded([&]() -> matx_status_t { return compress(a, block_size, out); });
}
matx_status_t matx_bsr_destroy_d_i8(matx_bsr_d_t* a)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        delete *a;
        *a = nullptr;
        return MATX_OK;
    });
}
matx_status_t matx_bsr_destroy_z_i8(matx_bsr_z_t* a)
{
    return guarded([&]() -> matx_status_t {
        if (!a)
            return MATX_ERR_INVALID_ARG;
        delete *a;
        *a = nullptr;
        return MATX_OK;
    });
}
matx_status_t matx_bsr_view_d_i8(matx_bsr_d_t a, matx_int_t* m, matx_int_t* n, matx_int_t* size,
                                 matx_int_t* count, const matx_int_t** offsets, const matx_int_t** columns,
                                 const double** values)
{
    return guarded([&]() -> matx_status_t { return view(a, m, n, size, count, offsets, columns, values); });
}
matx_status_t matx_bsr_view_z_i8(matx_bsr_z_t a, matx_int_t* m, matx_int_t* n, matx_int_t* size,
                                 matx_int_t* count, const matx_int_t** offsets, const matx_int_t** columns,
                                 const matx_complex_d_t** values)
{
    return guarded([&]() -> matx_status_t { return view(a, m, n, size, count, offsets, columns, values); });
}
matx_status_t matx_spmv_bsr_d_i8(double alpha, matx_bsr_d_t a, const double* x, double beta, double* y)
{
    return guarded([&]() -> matx_status_t { return apply_blocks(alpha, a, 1, x, beta, y); });
}
matx_status_t matx_spmv_bsr_z_i8(matx_complex_d_t alpha, matx_bsr_z_t a, const matx_complex_d_t* x,
                                 matx_complex_d_t beta, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return apply_blocks(alpha, a, 1, x, beta, y); });
}
matx_status_t matx_spmm_bsr_d_i8(double alpha, matx_bsr_d_t a, matx_int_t nrhs, const double* x, double beta,
                                 double* y)
{
    return guarded([&]() -> matx_status_t { return apply_blocks(alpha, a, nrhs, x, beta, y); });
}
matx_status_t matx_spmm_bsr_z_i8(matx_complex_d_t alpha, matx_bsr_z_t a, matx_int_t nrhs,
                                 const matx_complex_d_t* x, matx_complex_d_t beta, matx_complex_d_t* y)
{
    return guarded([&]() -> matx_status_t { return apply_blocks(alpha, a, nrhs, x, beta, y); });
}
