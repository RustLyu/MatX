#include "matx/matx_sparse_compute.h"
#include "matx/matx_types_internal.h"

#include "matx_sparse_internal.h"
#include <cstring>
#include <mutex>
#include <type_traits>
#if MATX_HAVE_GRAPHBLAS
extern "C" {
#include <GraphBLAS.h>
}
#elif MATX_HAVE_AOCL_SPARSE
#include <aoclsparse.h>
#endif
#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <utility>
#include <vector>

using Index = matx_int_t;
using Complex = std::complex<double>;

template<class T>
struct Compressed {
    Index rows, cols;
    bool csr;
    std::vector<Index> offsets, indices;
    std::vector<T> values;
#if MATX_HAVE_GRAPHBLAS || MATX_HAVE_AOCL_SPARSE
    // Immutable compressed objects own their vendor representation.
#if MATX_HAVE_AOCL_SPARSE
    struct CsrStorage { std::vector<Index> ptr,ind; std::vector<T> values; };
    mutable CsrStorage csr_cache;
#endif
    mutable std::once_flag prepared;
    mutable matx_handle_t handle{};
    mutable matx_status_t status=MATX_OK;
    ~Compressed() {
        if(handle.impl && handle.custom_free_func) handle.custom_free_func(handle.impl);
    }
#endif
    Index major() const { return csr ? rows : cols; }
    Index minor() const { return csr ? cols : rows; }

    template<class Fn>
    void visit(Fn fn) const {
        for (Index i = 0; i < major(); ++i)
            for (Index p = offsets[i]; p < offsets[i+1]; ++p) {
                Index j = indices[p];
                fn(csr ? i : j, csr ? j : i, values[p]);
            }
    }
};
struct matx_compressed_d_i8 : Compressed<double> {};
struct matx_compressed_z_i8 : Compressed<Complex> {};

namespace {
double load(double x) { return x; }
Complex load(matx_complex_d_t z) { return {z.real, z.imag}; }
double store(double x) { return x; }
matx_complex_d_t store(Complex z) { return {z.real(), z.imag()}; }

template<class M, class Fn>
matx_status_t assemble(M** out, Index rows, Index cols, bool csr, Fn fill)
{
    if (!out || rows <= 0 || cols <= 0 || (csr ? rows : cols) == MATX_INT_MAX)
        return MATX_ERR_INVALID_ARG;
    try {
        auto result = std::make_unique<M>();
        result->rows = rows;
        result->cols = cols;
        result->csr = csr;
        result->offsets.assign(result->major()+1, 0);
        matx_status_t st = fill(*result);
        if (st != MATX_OK) return st;
        delete *out;
        *out = result.release();
        return MATX_OK;
    } catch (const std::bad_alloc&) {
        return MATX_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return MATX_ERR_INVALID_ARG;
    }
}

// Scatter triplets, then sort just the affected rows or columns and sum duplicates.
template<class M, class Fn>
matx_status_t triplets(M& a, Fn emit, double tol)
{
    using T = typename decltype(a.values)::value_type;
    using Entry = std::pair<Index,T>;
    bool valid = true;
    emit([&](Index r, Index c, T) {
        if (r < 0 || r >= a.rows || c < 0 || c >= a.cols) valid = false;
        else {
            auto& count = a.offsets[(a.csr ? r : c)+1];
            if (count == MATX_INT_MAX) valid = false;
            else ++count;
        }
    });
    if (!valid) return MATX_ERR_INVALID_ARG;
    for (Index i = 0; i < a.major(); ++i) {
        if (a.offsets[i+1] > MATX_INT_MAX - a.offsets[i]) return MATX_ERR_INVALID_ARG;
        a.offsets[i+1] += a.offsets[i];
    }
    auto pos = a.offsets;
    std::vector<Entry> entries(pos.back());
    emit([&](Index r, Index c, T value) {
        entries[pos[a.csr ? r : c]++] = {a.csr ? c : r, value};
    });
    for (Index i = 0; i < a.major(); ++i) {
        auto first = entries.begin() + (i ? pos[i-1] : 0);
        auto end = entries.begin() + pos[i];
        std::stable_sort(first, end, [](const Entry& x, const Entry& y) { return x.first < y.first; });
        while (first != end) {
            auto [j, sum] = *first++;
            while (first != end && first->first == j) sum += (first++)->second;
            if (std::abs(sum) <= tol) continue;
            a.indices.push_back(j);
            a.values.push_back(sum);
        }
        a.offsets[i+1] = static_cast<Index>(a.indices.size());
    }
    return MATX_OK;
}

template<class M, class COO>
matx_status_t compress(COO a, matx_layout_t format, double tol, M** out)
{
    if (!a || a->nnz < 0 || (a->nnz && (!a->rows || !a->columns || !a->values)) ||
        !(tol >= 0) || !std::isfinite(tol) || (format != MATX_ROW_MAJOR && format != MATX_COL_MAJOR))
        return MATX_ERR_INVALID_ARG;
    return assemble(out, a->nrows, a->ncols, format == MATX_ROW_MAJOR, [&](M& m) {
        return triplets(m, [&](auto put) {
            for (Index k = 0; k < a->nnz; ++k)
                put(a->rows[k], a->columns[k], load(a->values[k]));
        }, tol);
    });
}

template<class D> auto& at(D m, Index r, Index c);
#include "matx_sparse_products.hpp"

template<class M, class T, class V>
matx_status_t spmv(const M* a, T alpha, V x, T beta, V y)
{
    if (!a || !x || !y || !x->data || !y->data || x->n != a->cols || y->n != a->rows ||
        x->stride <= 0 || y->stride <= 0) return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_AOCL_SPARSE || MATX_HAVE_GRAPHBLAS
    if (!a->values.empty() && x->data!=y->data && x->stride==1 && y->stride==1) {
        auto status = provider_multiply<true>(a,alpha,x,beta,y);
        if (status != MATX_ERR_NOT_SUPPORTED) return status;
    }
#endif
    std::vector<T> backup;
    if (x->data == y->data) {
        try {
            backup.resize(x->n);
            for (Index j = 0; j < x->n; ++j) backup[j] = load(x->data[j*x->stride]);
        } catch (...) { return MATX_ERR_OUT_OF_MEMORY; }
    }
    auto get = [&](Index j) { return backup.empty() ? load(x->data[j*x->stride]) : backup[j]; };
    if (a->csr) {
        for (Index i = 0; i < a->rows; ++i) {
            T sum{};
            for (Index p = a->offsets[i]; p < a->offsets[i+1]; ++p)
                sum += a->values[p] * get(a->indices[p]);
            auto& v = y->data[i*y->stride];
            v = store(alpha*sum + (beta == T{} ? T{} : beta*load(v)));
        }
    } else {
        for (Index i = 0; i < a->rows; ++i) {
            auto& v = y->data[i*y->stride];
            v = store(beta == T{} ? T{} : beta*load(v));
        }
        for (Index j = 0; j < a->cols; ++j) {
            T scale = alpha*get(j);
            for (Index p = a->offsets[j]; p < a->offsets[j+1]; ++p) {
                auto& v = y->data[a->indices[p]*y->stride];
                v = store(load(v) + scale*a->values[p]);
            }
        }
    }
    return MATX_OK;
}

template<class D>
auto& at(D m, Index r, Index c)
{
    return m->data[m->layout == MATX_ROW_MAJOR ? r*m->stride+c : r+c*m->stride];
}

template<class M, class T, class D>
matx_status_t spmm(const M* a, T alpha, D b, T beta, D c)
{
    if (!a || !b || !c || !b->data || !c->data || b->data == c->data ||
        b->nrows != a->cols || c->nrows != a->rows || b->ncols != c->ncols)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_AOCL_SPARSE || MATX_HAVE_GRAPHBLAS
    if (!a->values.empty() && b->layout==c->layout) {
        auto status = provider_multiply<false>(a,alpha,b,beta,c);
        if (status != MATX_ERR_NOT_SUPPORTED) return status;
    }
#endif
    for (Index r = 0; r < c->nrows; ++r)
        for (Index j = 0; j < c->ncols; ++j) {
            auto& v = at(c,r,j);
            v = store(beta == T{} ? T{} : beta*load(v));
        }
    a->visit([&](Index r, Index k, T value) {
        T scale = alpha*value;
        for (Index j = 0; j < c->ncols; ++j) {
            auto& v = at(c,r,j);
            v = store(load(v)+scale*load(at(b,k,j)));
        }
    });
    return MATX_OK;
}

template<class M>
matx_status_t spgemm(const M* a, const M* b, M** out)
{
    if (!a || !b || a->cols != b->rows || a->csr != b->csr) return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_AOCL_SPARSE || MATX_HAVE_GRAPHBLAS
    if (!a->values.empty() && !b->values.empty()) {
        auto status = provider_result(a,b,out,MATX_SPARSE_OP_SPGEMM,a->rows,b->cols);
        if (status != MATX_ERR_NOT_SUPPORTED) return status;
    }
#endif
    // For CSC traverse B^T A^T to keep the same row accumulator.
    return assemble(out, a->rows, b->cols, a->csr, [&](M& m) {
        auto l = a->csr ? a : b;
        auto r = a->csr ? b : a;
        using T = typename decltype(m.values)::value_type;
        std::vector<T> sums(m.minor());
        std::vector<Index> mark(m.minor(), -1), touched;
        for (Index i = 0; i < m.major(); ++i) {
            touched.clear();
            for (Index p = l->offsets[i]; p < l->offsets[i+1]; ++p) {
                Index k = l->indices[p];
                for (Index q = r->offsets[k]; q < r->offsets[k+1]; ++q) {
                    Index j = r->indices[q];
                    if (mark[j] != i) {
                        mark[j] = i;
                        touched.push_back(j);
                        sums[j] = {};
                    }
                    sums[j] += l->values[p] * r->values[q];
                }
            }
            std::sort(touched.begin(), touched.end());
            for (Index j : touched) {
                if (sums[j] == T{}) continue;
                if (m.indices.size() >= MATX_INT_MAX) return MATX_ERR_INVALID_ARG;
                m.indices.push_back(j);
                m.values.push_back(sums[j]);
            }
            m.offsets[i+1] = static_cast<Index>(m.indices.size());
        }
        return MATX_OK;
    });
}

template<class M>
matx_status_t hadamard(const M* a, const M* b, M** out)
{
    if (!a || !b || a->rows != b->rows || a->cols != b->cols || a->csr != b->csr)
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_GRAPHBLAS
    return provider_result(a,b,out,MATX_SPARSE_OP_HADAMARD,a->rows,a->cols);
#endif
    return assemble(out, a->rows, a->cols, a->csr, [&](M& m) {
        for (Index i = 0; i < m.major(); ++i) {
            Index p = a->offsets[i], q = b->offsets[i];
            while (p < a->offsets[i+1] && q < b->offsets[i+1]) {
                if (a->indices[p] < b->indices[q]) ++p;
                else if (a->indices[p] > b->indices[q]) ++q;
                else {
                    m.indices.push_back(a->indices[p]);
                    m.values.push_back(a->values[p++]*b->values[q++]);
                }
            }
            m.offsets[i+1] = static_cast<Index>(m.indices.size());
        }
        return MATX_OK;
    });
}

template<class M>
matx_status_t kron(const M* a, const M* b, M** out)
{
    if (!a || !b || a->rows > MATX_INT_MAX/b->rows || a->cols > MATX_INT_MAX/b->cols ||
        (!b->values.empty() && a->values.size() > MATX_INT_MAX/b->values.size()))
        return MATX_ERR_INVALID_ARG;
#if MATX_HAVE_GRAPHBLAS
    return provider_result(a,b,out,MATX_SPARSE_OP_KRON,a->rows*b->rows,a->cols*b->cols);
#endif
    return assemble(out, a->rows*b->rows, a->cols*b->cols, a->csr, [&](M& result) {
        return triplets(result, [&](auto put) {
            a->visit([&](Index i, Index j, auto x) {
                b->visit([&](Index r, Index c, auto y) {
                    put(i*b->rows+r, j*b->cols+c, x*y);
                });
            });
        }, 0);
    });
}

template<class M>
matx_status_t select_entries(const M* a, Index nr, const Index* rows, Index nc, const Index* cols, M** out)
{
    if (!a || nr > a->rows || nc > a->cols || !rows || !cols) return MATX_ERR_INVALID_ARG;
    return assemble(out, nr, nc, a->csr, [&](M& result) {
        std::vector<Index> ri(a->rows,-1), ci(a->cols,-1);
        for (Index i = 0; i < nr; ++i) {
            if (rows[i]<0 || rows[i]>=a->rows || ri[rows[i]]>=0) return MATX_ERR_INVALID_ARG;
            ri[rows[i]]=i;
        }
        for (Index j = 0; j < nc; ++j) {
            if (cols[j]<0 || cols[j]>=a->cols || ci[cols[j]]>=0) return MATX_ERR_INVALID_ARG;
            ci[cols[j]]=j;
        }
#if MATX_HAVE_GRAPHBLAS
        return provider_select(a,result,nr,rows,nc,cols);
#endif
        return triplets(result, [&](auto put) {
            a->visit([&](Index i, Index j, auto x) {
                if (ri[i]>=0 && ci[j]>=0) put(ri[i],ci[j],x);
            });
        }, 0);
    });
}
}

matx_status_t matx_compress_d_i8(matx_coo_d_i8_t A, matx_layout_t format,
    double tolerance, matx_compressed_d_i8_t* out)
{
    return compress(A, format, tolerance, out);
}

matx_status_t matx_compressed_d_i8_destroy(matx_compressed_d_i8_t* A)
{
    if (!A) return MATX_ERR_INVALID_ARG;
    delete *A;
    *A = nullptr;
    return MATX_OK;
}

matx_status_t matx_compressed_shape_d_i8(matx_compressed_d_i8_t A,
    matx_int_t* rows, matx_int_t* cols, matx_int_t* nnz)
{
    if (!A || !rows || !cols || !nnz) return MATX_ERR_INVALID_ARG;
    *rows = A->rows;
    *cols = A->cols;
    *nnz = static_cast<Index>(A->values.size());
    return MATX_OK;
}

matx_status_t matx_sparse_select_d_i8(matx_compressed_d_i8_t A, matx_int_t nr,
    const matx_int_t* rows, matx_int_t nc, const matx_int_t* cols, matx_compressed_d_i8_t* out)
{
    return select_entries(A, nr, rows, nc, cols, out);
}

matx_status_t matx_sparse_hadamard_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out)
{
    return hadamard(A, B, out);
}

matx_status_t matx_sparse_kron_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out)
{
    return kron(A, B, out);
}

matx_status_t matx_spmv_csr_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spmv(A, load(alpha), x, load(beta), y);
}

matx_status_t matx_spmm_csr_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_dense_d_i8_t B, double beta, matx_dense_d_i8_t C)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spmm(A, load(alpha), B, load(beta), C);
}

matx_status_t matx_spgemm_csr_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spgemm(A, B, out);
}

matx_status_t matx_spmv_csc_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_vec_d_i8_t x, double beta, matx_vec_d_i8_t y)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spmv(A, load(alpha), x, load(beta), y);
}

matx_status_t matx_spmm_csc_d_i8(double alpha, matx_compressed_d_i8_t A,
    matx_dense_d_i8_t B, double beta, matx_dense_d_i8_t C)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spmm(A, load(alpha), B, load(beta), C);
}

matx_status_t matx_spgemm_csc_d_i8(matx_compressed_d_i8_t A, matx_compressed_d_i8_t B, matx_compressed_d_i8_t* out)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spgemm(A, B, out);
}

matx_status_t matx_compress_z_i8(matx_coo_z_i8_t A, matx_layout_t format,
    double tolerance, matx_compressed_z_i8_t* out)
{
    return compress(A, format, tolerance, out);
}

matx_status_t matx_compressed_z_i8_destroy(matx_compressed_z_i8_t* A)
{
    if (!A) return MATX_ERR_INVALID_ARG;
    delete *A;
    *A = nullptr;
    return MATX_OK;
}

matx_status_t matx_compressed_shape_z_i8(matx_compressed_z_i8_t A,
    matx_int_t* rows, matx_int_t* cols, matx_int_t* nnz)
{
    if (!A || !rows || !cols || !nnz) return MATX_ERR_INVALID_ARG;
    *rows = A->rows;
    *cols = A->cols;
    *nnz = static_cast<Index>(A->values.size());
    return MATX_OK;
}

matx_status_t matx_sparse_select_z_i8(matx_compressed_z_i8_t A, matx_int_t nr,
    const matx_int_t* rows, matx_int_t nc, const matx_int_t* cols, matx_compressed_z_i8_t* out)
{
    return select_entries(A, nr, rows, nc, cols, out);
}

matx_status_t matx_sparse_hadamard_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out)
{
    return hadamard(A, B, out);
}

matx_status_t matx_sparse_kron_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out)
{
    return kron(A, B, out);
}

matx_status_t matx_spmv_csr_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spmv(A, load(alpha), x, load(beta), y);
}

matx_status_t matx_spmm_csr_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_dense_z_i8_t B, matx_complex_d_t beta, matx_dense_z_i8_t C)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spmm(A, load(alpha), B, load(beta), C);
}

matx_status_t matx_spgemm_csr_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out)
{
    if (!A || !A->csr) return MATX_ERR_INVALID_ARG;
    return spgemm(A, B, out);
}

matx_status_t matx_spmv_csc_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_vec_z_i8_t x, matx_complex_d_t beta, matx_vec_z_i8_t y)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spmv(A, load(alpha), x, load(beta), y);
}

matx_status_t matx_spmm_csc_z_i8(matx_complex_d_t alpha, matx_compressed_z_i8_t A,
    matx_dense_z_i8_t B, matx_complex_d_t beta, matx_dense_z_i8_t C)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spmm(A, load(alpha), B, load(beta), C);
}

matx_status_t matx_spgemm_csc_z_i8(matx_compressed_z_i8_t A, matx_compressed_z_i8_t B, matx_compressed_z_i8_t* out)
{
    if (!A || A->csr) return MATX_ERR_INVALID_ARG;
    return spgemm(A, B, out);
}

template<class M, class T, class COO, class Dense>
static matx_status_t native_product(T alpha, COO a, COO b, T beta, Dense c)
{
    if (!a || !b || !c || !c->data || a->ncols!=b->nrows ||
        a->nrows!=c->nrows || b->ncols!=c->ncols) return MATX_ERR_INVALID_ARG;
    M* raw = nullptr;
    auto st = compress(b,MATX_ROW_MAJOR,0,&raw);
    if (st != MATX_OK) return st;
    std::unique_ptr<M> rows(raw);
    for (Index p=0; p<a->nnz; ++p)
        if (a->rows[p]<0 || a->rows[p]>=a->nrows || a->columns[p]<0 ||
            a->columns[p]>=a->ncols) return MATX_ERR_INVALID_ARG;
    for (Index i=0; i<c->nrows; ++i)
        for (Index j=0; j<c->ncols; ++j) {
            auto& v = at(c,i,j);
            v = store(beta==T{} ? T{} : beta*load(v));
        }
    for (Index p=0; p<a->nnz; ++p) {
        Index k = a->columns[p];
        auto scale = alpha*load(a->values[p]);
        for (Index q=rows->offsets[k]; q<rows->offsets[k+1]; ++q) {
            auto& v = at(c,a->rows[p],rows->indices[q]);
            v = store(load(v)+scale*rows->values[q]);
        }
    }
    return MATX_OK;
}

extern "C" matx_status_t matx_native_dsp2md(double alpha, matx_coo_d_t a,
    matx_coo_d_t b, double beta, matx_dense_d_t c)
{
    return native_product<matx_compressed_d_i8>(alpha,a,b,beta,c);
}
extern "C" matx_status_t matx_native_zsp2md(matx_complex_d_t alpha, matx_coo_z_t a,
    matx_coo_z_t b, matx_complex_d_t beta, matx_dense_z_t c)
{
    return native_product<matx_compressed_z_i8>(load(alpha),a,b,load(beta),c);
}

void matx_register_products(matx_sparse_backend_t* b)
{
    matx_register_triangular(b);
#if MATX_HAVE_GRAPHBLAS
    b->vt.spmv_d_i8 = graph_coo<true>;
    b->vt.spmv_z_i8 = graph_coo<true>;
    b->vt.spmm_d_i8 = graph_coo<false>;
    b->vt.spmm_z_i8 = graph_coo<false>;
    b->vt.dsp2md_d_i8 = graph_product;
    b->vt.zsp2md_z_i8 = graph_product;
#endif
#if MATX_HAVE_AOCL_SPARSE || MATX_HAVE_GRAPHBLAS
    b->vt.spgemm_d_i8=coo_gemm<double,matx_coo_d_t>;
    b->vt.spgemm_z_i8=coo_gemm<matx_complex_d_t,matx_coo_z_t>;
    b->vt.spadd_d_i8=coo_binary<true,double,matx_coo_d_t>;
    b->vt.spadd_z_i8=coo_binary<true,matx_complex_d_t,matx_coo_z_t>;
#endif
}
