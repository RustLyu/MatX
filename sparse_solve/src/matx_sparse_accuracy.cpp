#include "matx/matx_sparse_solve.h"
#include "matx/matx_types_internal.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace {
using Z = std::complex<long double>;
long double wide(double a) { return a; }
Z wide(matx_complex_d_t a) { return {a.real,a.imag}; }
double narrow(long double a) { return static_cast<double>(a); }
matx_complex_d_t narrow(Z a) { return {double(a.real()),double(a.imag())}; }

template<class M, class T, class Solve>
matx_status_t refine(M A, const T* b, T* x, double* error, Solve solve)
{
    if (!b || !x) return MATX_ERR_INVALID_ARG;
    using Value = decltype(wide(*b));
    const auto n = A->nrows;
    std::vector<T> best(n), trial(n), rhs(n), delta(n);
    std::vector<Value> r(n);
    std::vector<long double> scale(n);
    auto status = solve(MATX_NO_TRANS,b,trial.data());
    long double accepted = std::numeric_limits<long double>::infinity();
    for (int step=0; step<=3; ++step) {
        if (status != MATX_OK) return status;
        for (matx_int64_t i=0; i<n; ++i) {
            r[i] = wide(b[i]);
            scale[i] = std::abs(r[i]);
        }
        for (matx_int64_t p=0; p<A->nnz; ++p) {
            const auto i = A->rows[p], j = A->columns[p];
            if (i<0 || j<0 || i>=n || j>=n) return MATX_ERR_INVALID_ARG;
            auto term = wide(A->values[p])*wide(trial[j]);
            r[i] -= term;
            scale[i] += std::abs(term);
        }
        long double err = 0;
        for (matx_int64_t i=0; i<n; ++i) {
            if (!std::isfinite(scale[i]) || !std::isfinite(std::abs(r[i]))) return MATX_ERR_INTERNAL;
            if (scale[i]) err = std::max(err,std::abs(r[i])/scale[i]);
            rhs[i] = narrow(r[i]);
        }
        if (err >= accepted) break;
        accepted = err;
        best.swap(trial);
        if (step == 3 || err <= std::numeric_limits<double>::epsilon()/4) break;
        status = solve(MATX_NO_TRANS,rhs.data(),delta.data());
        if (status != MATX_OK) return status;
        for (matx_int64_t i=0; i<n; ++i) trial[i] = narrow(wide(best[i])+wide(delta[i]));
    }
    std::copy(best.begin(),best.end(),x);
    if (error) *error = double(accepted);
    return MATX_OK;
}

// Estimate ||A||_1 ||inv(A)||_1 with alternating forward/adjoint solves.
template<class T, class M, class Solve>
matx_status_t condition(M A, double* result, Solve solve)
{
    if (!result) return MATX_ERR_INVALID_ARG;
    const auto n = A->nrows;
    using V = decltype(wide(T{}));
    std::vector<long double> sums(n);
    for (matx_int64_t k=0; k<A->nnz; ++k) {
        if (A->columns[k]<0 || A->columns[k]>=n) return MATX_ERR_INVALID_ARG;
        sums[A->columns[k]] += std::abs(wide(A->values[k]));
    }
    auto norm = *std::max_element(sums.begin(),sums.end());
    std::vector<T> x(n,narrow(V(1.0L/n))), y(n);
    long double inverse = 0;
    matx_int64_t previous = -1;
    for (int iter=0; iter<6; ++iter) {
        auto st = solve(MATX_NO_TRANS,x.data(),y.data());
        if (st != MATX_OK) return st;
        long double estimate = 0;
        for (matx_int64_t j=0; j<n; ++j) {
            const auto v = wide(y[j]);
            auto mag = std::abs(v);
            if (!std::isfinite(mag)) return MATX_ERR_INTERNAL;
            estimate += mag;
            x[j] = narrow(mag ? v/mag : V(1));
        }
        if (estimate <= inverse) break;
        inverse = estimate;
        st = solve(MATX_CONJ_TRANS,x.data(),y.data());
        if (st != MATX_OK) return st;
        matx_int64_t index = 0;
        for (matx_int64_t j=1; j<n; ++j)
            if (std::abs(wide(y[j])) > std::abs(wide(y[index]))) index = j;
        if (index == previous) break;
        previous = index;
        std::fill(x.begin(),x.end(),T{});
        x[index] = narrow(V(1));
    }
    *result = double(norm*inverse);
    return MATX_OK;
}
}

matx_status_t matx_sparse_refined_d_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* F, const double* b, double* x, double* error)
{
    if (!ls || !A || !F || !F->reserved || A->nrows != A->ncols || A->nrows <= 0)
        return MATX_ERR_INVALID_ARG;
    auto solve = [&](matx_trans_t op, const double* rhs, double* out) {
        return matx_solve_csc_d_i8_factor_mrhs(ls,F,op,A->nrows,1,rhs,out);
    };
    try {
        return refine(A, b, x, error, solve);
    } catch (...) {
        return MATX_ERR_OUT_OF_MEMORY;
    }
}

matx_status_t matx_sparse_condest_d_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_d_i8_t A, matx_factor_sparse_d_i8_t* F, double* estimate)
{
    if (!ls || !A || !F || !F->reserved || A->nrows != A->ncols || A->nrows <= 0)
        return MATX_ERR_INVALID_ARG;
    auto solve = [&](matx_trans_t op, const double* rhs, double* out) {
        return matx_solve_csc_d_i8_factor_mrhs(ls,F,op,A->nrows,1,rhs,out);
    };
    try {
        return condition<double>(A, estimate, solve);
    } catch (...) {
        return MATX_ERR_OUT_OF_MEMORY;
    }
}

matx_status_t matx_sparse_refined_z_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F, const matx_complex_d_t* b, matx_complex_d_t* x, double* error)
{
    if (!ls || !A || !F || !F->reserved || A->nrows != A->ncols || A->nrows <= 0)
        return MATX_ERR_INVALID_ARG;
    auto solve = [&](matx_trans_t op, const matx_complex_d_t* rhs, matx_complex_d_t* out) {
        return matx_solve_csc_z_i8_factor_mrhs(ls,F,op,A->nrows,1,rhs,out);
    };
    try {
        return refine(A, b, x, error, solve);
    } catch (...) {
        return MATX_ERR_OUT_OF_MEMORY;
    }
}

matx_status_t matx_sparse_condest_z_i8(const matx_sparse_linsolve_t* ls,
    matx_coo_z_i8_t A, matx_factor_sparse_z_i8_t* F, double* estimate)
{
    if (!ls || !A || !F || !F->reserved || A->nrows != A->ncols || A->nrows <= 0)
        return MATX_ERR_INVALID_ARG;
    auto solve = [&](matx_trans_t op, const matx_complex_d_t* rhs, matx_complex_d_t* out) {
        return matx_solve_csc_z_i8_factor_mrhs(ls,F,op,A->nrows,1,rhs,out);
    };
    try {
        return condition<matx_complex_d_t>(A, estimate, solve);
    } catch (...) {
        return MATX_ERR_OUT_OF_MEMORY;
    }
}
