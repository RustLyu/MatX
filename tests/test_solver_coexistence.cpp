#include "matx_test_harness.h"
#include "matx/matx_sparse_solve.h"
#include <array>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

namespace {
struct Factor {
    matx_sparse_linsolve_t solver{};
    matx_factor_sparse_d_i8_t f{};
    bool chol = false;

    Factor() = default;
    Factor(const Factor&) = delete;
    Factor& operator=(const Factor&) = delete;
    ~Factor() {
        if (chol) matx_factor_chol_coo_d_i8_destroy(&solver, &f);
        else matx_factor_csc_d_i8_destroy(&solver, &f);
    }

    matx_status_t init(matx_sparse_linsolve_backend_kind_t kind, bool use_chol) {
        auto alloc = matx_alloc_default();
        solver = matx_sparse_linsolve_by_type(kind, alloc);
        chol = use_chol;
        matx_int64_t r[]{0,0,1,1}, c[]{0,1,0,1};
        double data[]{4,1,1,3};
        matx_coo_d_i8_t A{};
        auto st = matx_coo_sparse_d_i8_create(&alloc,&A,2,2,4,r,c,data);
        if (st != MATX_OK) return st;
        st = (chol ? matx_factor_chol_coo_d_i8 : matx_factor_csc_d_i8)(&solver,A,&f);
        matx_coo_sparse_d_i8_destroy(&alloc,A);
        return st;
    }

    bool check(double j) {
        double b[]{4*j-2,j-6}, x[2]{};
        auto solve = chol ? matx_solve_chol_coo_d_i8_factor : matx_solve_csc_d_i8_factor;
        return solve(&solver,&f,b,x) == MATX_OK &&
               std::abs(x[0]-j)<1e-10 && std::abs(x[1]+2)<1e-10;
    }
};
}

TEST(solver_coexistence, interleaved_and_parallel)
{
    EXPECT_EQ(matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_SUPERLU), MATX_TEST_SUPERLU != 0);
    EXPECT_EQ(matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_MUMPS), MATX_TEST_MUMPS != 0);
    matx_sparse_linsolve_backend_kind_t kinds[6]{};
    size_t count = matx_sparse_solver_list(kinds,6);
    std::array<Factor,7> factors;
    for (size_t i=0; i<count; ++i) ASSERT_EQ(factors[i].init(kinds[i],false),MATX_OK);
    if (matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU)) {
        ASSERT_EQ(factors[count].init(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU,true),MATX_OK);
        ++count;
    }
    double b[]{1,2}, x[2]{};
    for (size_t i=0; i<count; ++i) {
        auto& h = factors[i];
        for (size_t j=0; j<count; ++j) {
            if (i==j) continue;
            auto& other = factors[j];
            auto solve = other.chol ? matx_solve_chol_coo_d_i8_factor : matx_solve_csc_d_i8_factor;
            EXPECT_EQ(solve(&other.solver,&h.f,b,x),MATX_ERR_INVALID_ARG);
            auto destroy = other.chol ? matx_factor_chol_coo_d_i8_destroy : matx_factor_csc_d_i8_destroy;
            destroy(&other.solver,&h.f);
            ASSERT_TRUE(h.f.reserved != nullptr);
        }
    }
    for (int j=1; j<=100; ++j)
        for (size_t i=0; i<count; ++i) ASSERT_TRUE(factors[i].check(j));

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (size_t i=0; i<count; ++i) {
        workers.emplace_back([&,i] {
            Factor local;
            if (local.init(factors[i].solver.kind,factors[i].chol)!=MATX_OK) {
                ++failures;
                return;
            }
            for (int j=1; j<=100; ++j)
                if (!local.check(j) || !factors[i].check(-j)) ++failures;
        });
    }
    for (auto& t : workers) t.join();
    EXPECT_EQ(failures.load(),0);
}

TEST(solver_coexistence, selection)
{
    matx_sparse_solver_plan_t plan{};
    EXPECT_EQ(matx_sparse_solver_select(0,1,false,false,&plan),MATX_ERR_INVALID_ARG);
    if (matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU)) {
        ASSERT_EQ(matx_sparse_solver_select(100,300,true,false,&plan),MATX_OK);
        EXPECT_EQ(plan.family,MATX_SPARSE_FACTOR_CHOLESKY);
        ASSERT_EQ(matx_sparse_solver_select(100,300,true,true,&plan),MATX_OK);
        EXPECT_EQ(plan.family,MATX_SPARSE_FACTOR_LU);
        EXPECT_EQ(plan.backend,MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU);
    }
    if (matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_MUMPS)) {
        ASSERT_EQ(matx_sparse_solver_select(100000,2000000,false,false,&plan),MATX_OK);
        EXPECT_EQ(plan.backend,MATX_LINSOLVE_BACKEND_MUMPS);
    }
}

TEST(solver_coexistence, complex_band)
{
    // Exercise supernodal solves on a wider complex band with known solution.
    constexpr int n = 96;
    std::vector<matx_int64_t> rows, cols;
    std::vector<matx_complex_d_t> values;
    matx_complex_d_t rhs[n]{}, x[n]{};
    for (int i=0; i<n; ++i) {
        for (int j=0; j<n; ++j) {
            if (std::abs(i-j)>24) continue;
            double r = i==j ? 128 : (i+j)%3-1;
            double im = i==j ? 2 : (i+2*j)%3-1;
            if (r==0 && im==0) continue;
            rows.push_back(i);
            cols.push_back(j);
            values.push_back({r,im});
            rhs[i].real += r*(j+1)+im;
            rhs[i].imag += im*(j+1)-r;
        }
    }
    auto alloc = matx_alloc_default();
    matx_coo_z_i8_t A{};
    matx_vec_z_i8_t b{}, y{};
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc,&A,n,n,values.size(),rows.data(),cols.data(),values.data()),MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_wrap(&alloc,&b,n,1,rhs),MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_wrap(&alloc,&y,n,1,x),MATX_OK);
    for (auto kind : {MATX_LINSOLVE_BACKEND_SUPERLU, MATX_LINSOLVE_BACKEND_MUMPS}) {
        if (!matx_sparse_solver_available(kind)) continue;
        auto solver = matx_sparse_linsolve_by_type(kind,alloc);
        matx_factor_sparse_z_i8_t f{};
        ASSERT_EQ(matx_factor_csc_z_i8(&solver,A,&f),MATX_OK);
        auto wrong = matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU,alloc);
        EXPECT_EQ(matx_solve_csc_z_i8_factor(&wrong,&f,b,y),MATX_ERR_INVALID_ARG);
        EXPECT_EQ(matx_refactor_csc_z_i8(&wrong,A,&f),MATX_ERR_INVALID_ARG);
        matx_factor_csc_z_i8_destroy(&wrong,&f);
        for (auto& value : x) value = {};
        ASSERT_EQ(matx_solve_csc_z_i8_factor(&solver,&f,b,y),MATX_OK);
        for (int i=0; i<n; ++i) {
            EXPECT_NEAR(x[i].real,i+1,1e-10);
            EXPECT_NEAR(x[i].imag,-1,1e-10);
        }
        matx_factor_csc_z_i8_destroy(&solver,&f);
    }
    matx_vec_z_i8_destroy(&alloc,b);
    matx_vec_z_i8_destroy(&alloc,y);
    matx_coo_sparse_z_i8_destroy(&alloc,A);
}
