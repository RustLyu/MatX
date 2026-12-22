#include "matx/matx_dense_solve.h"
#include "matx/matx_sparse_solve.h"
#include "matx/matx_types_internal.h"
#include "matx/matx_log.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok)
{
    if (!ok) {
        std::fprintf(stderr, "Solver or accuracy check failed\n");
        std::exit(1);
    }
}

template<class Fn>
static double median_us(Fn run, int repetitions)
{
    using clock = std::chrono::steady_clock;
    double times[5];
    run();
    for (auto& t : times) {
        auto start = clock::now();
        for (int i = 0; i < repetitions; ++i)
            run();
        t = std::chrono::duration<double, std::micro>(clock::now() - start).count() / repetitions;
    }
    std::sort(times, times + 5);
    return times[2];
}

static void sparse_case(matx_sparse_linsolve_backend_kind_t kind, int n, int band)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_sparse_linsolve_by_type(kind, alloc);
    std::vector<matx_int64_t> rows, cols;
    std::vector<double> values, b(n), x(n);
    for (int i = 0; i < n; ++i) {
        for (int j = std::max(0, i-band); j <= std::min(n-1, i+band); ++j) {
            rows.push_back(i);
            cols.push_back(j);
            values.push_back(i == j ? 2*band+2 : -1);
            b[i] += values.back();
        }
    }
    matx_coo_d_i8_t A = nullptr;
    check(matx_coo_sparse_d_i8_create(&alloc, &A, n, n, values.size(),
                                      rows.data(), cols.data(), values.data()) == MATX_OK);
    matx_factor_sparse_d_i8_t F{};
    auto status = matx_factor_csc_d_i8(&ls, A, &F);
    if (status == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&alloc, A);
        return;
    }
    check(status == MATX_OK);
    auto solve = [&] { check(matx_solve_csc_d_i8_factor(&ls, &F, b.data(), x.data()) == MATX_OK); };
    auto verify = [&] { for (double v : x) check(std::abs(v-1) < 1e-9); };
    auto update = [&] {
        const double change = A->values[0] == values[0] ? 1 : -1;
        A->values[0] += change;
        b[0] += change;
    };
    const int reps = n > 1000 ? 4 : 12;
    double full = median_us([&] {
        update();
        matx_factor_csc_d_i8_destroy(&ls, &F);
        F = {};
        check(matx_factor_csc_d_i8(&ls, A, &F) == MATX_OK);
        solve();
    }, reps);
    verify();
    double numeric = -1;
    if (ls.vt.refactor_csc_d_i8) {
        numeric = median_us([&] {
            update();
            check(matx_refactor_csc_d_i8(&ls, A, &F) == MATX_OK);
            solve();
        }, reps);
        verify();
    }
    double reuse = median_us(solve, reps*4);
    verify();
    std::printf("%s n=%d band=%d full=%.2f numeric=%.2f reuse=%.2f us\n",
                matx_sparse_linsolve_backend_name(kind), n, band, full, numeric, reuse);
    matx_factor_csc_d_i8_destroy(&ls, &F);
    matx_coo_sparse_d_i8_destroy(&alloc, A);
}

static void dense_case(int n, int nrhs)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_dense_linsolve_default(alloc);
    matx_dense_d_i8_t A = nullptr, B = nullptr, X = nullptr;
    std::vector<double> a(n*n), b(n*nrhs), x(n*nrhs);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            a[i+j*n] = i == j ? n+1 : 1.0/(1+i+j);
            for (int k = 0; k < nrhs; ++k)
                b[i+k*n] += a[i+j*n]*(k+1);
        }
    check(matx_dense_d_i8_create(&alloc, &A, MATX_COL_MAJOR, n, n, a.data()) == MATX_OK);
    check(matx_dense_d_i8_create(&alloc, &B, MATX_COL_MAJOR, n, nrhs, b.data()) == MATX_OK);
    matx_factor_dense_d_i8_t* F = nullptr;
    check(matx_factor_dense_d_i8(&ls, A, &F) == MATX_OK);
    double separate = median_us([&] {
        for (int k = 0; k < nrhs; ++k)
            check(matx_solve_dense_d_i8_factor(&ls, F, b.data()+k*n, x.data()+k*n) == MATX_OK);
    }, 10);
    double batch = median_us([&] {
        check(matx_solve_dense_d_i8_factor_mrhs(&ls, F, B, &X) == MATX_OK);
    }, 10);
    for (int i = 0; i < n*nrhs; ++i) {
        check(std::abs(x[i]-(i/n+1)) < 1e-9);
        check(std::abs(X->data[i]-x[i]) < 1e-9);
    }
    std::printf("dense n=%d rhs=%d separate=%.2f batch=%.2f us\n", n, nrhs, separate, batch);
    matx_factor_dense_d_i8_destroy(&ls, F);
    matx_dense_d_i8_destroy(&alloc, A);
    matx_dense_d_i8_destroy(&alloc, B);
    matx_dense_d_i8_destroy(&alloc, X);
}

int main()
{
    matx_log_init("./logs");
    for (auto kind : {MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU,
                      MATX_LINSOLVE_BACKEND_UMFPACK, MATX_LINSOLVE_BACKEND_MUMPS}) {
        sparse_case(kind, 512, 1);
        sparse_case(kind, 4096, 1);
        sparse_case(kind, 4096, 5);
    }
    dense_case(512, 16);
}
