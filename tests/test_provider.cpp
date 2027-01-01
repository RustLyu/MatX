#include "matx_test_harness.h"
#include "matx/matx_backend.h"
#include "matx/matx_vec_compute.h"
#include "matx/matx_dense_compute.h"
#include "matx/matx_dense_solve.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_spgemm_team.h"
#include <chrono>
#include "matx/matx_sparse_solve.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <complex>
#include <cstring>
#include <initializer_list>
#include <vector>
#include <thread>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

TEST(provider, capabilities)
{
    auto info = matx_backend_get_info();
    ASSERT_EQ(info.integer_bits, MATX_INTEGER_SIZE);
    EXPECT_TRUE(std::strlen(info.blas_name) > 0);
    EXPECT_EQ(matx_backend_supports_ilp64(), MATX_INTEGER_SIZE == 64);
    EXPECT_EQ(matx_set_num_threads(0), MATX_ERR_INVALID_ARG);
    if (matx_backend_has_feature(MATX_FEATURE_THREADS) && info.current_threads > 0)
        EXPECT_EQ(matx_set_num_threads(info.current_threads), MATX_OK);
    auto alloc = matx_alloc_aligned64();
    auto memory = matx_malloc(&alloc, 123);
    ASSERT_NE(memory, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(memory) % 64, 0u);
    matx_free(&alloc, memory);
    matx_sparse_linsolve_backend_kind_t kinds[6];
    auto count = matx_sparse_solver_list(kinds, 6);
    EXPECT_EQ(count, matx_sparse_solver_list(nullptr, 0));
    for (size_t i = 0; i < count; ++i) EXPECT_TRUE(matx_sparse_solver_available(kinds[i]));
    EXPECT_TRUE(!matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_AGMG));
    auto agmg = matx_linsolve_make_agmg(alloc);
    EXPECT_TRUE(!agmg.vt.factor_csc_d_i8);
    EXPECT_TRUE(!matx_sparse_by_type(static_cast<matx_sparse_backend_kind_t>(99)).vt.spmv_d_i8);
}

TEST(provider, dense_products)
{
    auto alloc = matx_alloc_default();
    auto blas = matx_blas_default();
    matx_complex_d_t one{1,0}, zero{}, value{1,2};
    matx_dense_z_i8_t A{}, B{}, C{};
    ASSERT_EQ(matx_dense_z_i8_create(&alloc,&A,MATX_COL_MAJOR,1,1,&value), MATX_OK);
    ASSERT_EQ(matx_dense_z_i8_create(&alloc,&B,MATX_COL_MAJOR,1,1,&one), MATX_OK);
    ASSERT_EQ(matx_dense_z_i8_create(&alloc,&C,MATX_COL_MAJOR,1,1,&zero), MATX_OK);
    ASSERT_EQ(matx_gemm_batch_z_i8(&blas,1,MATX_CONJ_TRANS,MATX_NO_TRANS,one,&A,&B,zero,&C), MATX_OK);
    EXPECT_EQ(C->data[0].imag,-2.0);
    matx_vec_z_i8_t x{}, y{};
    ASSERT_EQ(matx_vec_z_i8_create(&alloc,&x,&one,1), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&alloc,&y,&zero,1), MATX_OK);
    ASSERT_EQ(matx_gemv_batch_z_i8(&blas,1,MATX_CONJ_TRANS,one,&A,&x,zero,&y), MATX_OK);
    EXPECT_EQ(y->data[0].imag,-2.0);
    ASSERT_EQ(matx_imatcopy_z_i8(MATX_CONJ_TRANS,one,A), MATX_OK);
    EXPECT_EQ(A->data[0].imag,-2.0);
    ASSERT_EQ(matx_syrk_z_i8(MATX_UPPER,MATX_TRANS,one,A,zero,C), MATX_OK);
    EXPECT_EQ(C->data[0].imag,-4.0);
    ASSERT_EQ(matx_symm_z_i8(MATX_LEFT,MATX_UPPER,one,A,B,zero,C), MATX_OK);
    EXPECT_EQ(C->data[0].imag,-2.0);
    auto ls = matx_dense_linsolve_default(alloc);
    double err = -1;
    ASSERT_EQ(matx_solve_dense_z_i8_refined(&ls,A,x,y,&err),MATX_OK);
    EXPECT_NEAR(y->data[0].real,0.2,1e-13);
    EXPECT_NEAR(y->data[0].imag,0.4,1e-13);
    EXPECT_TRUE(err>=0 && err<1e-13);
    matx_vec_z_i8_destroy(&alloc,x);
    matx_vec_z_i8_destroy(&alloc,y);
    matx_dense_z_i8_destroy(&alloc,A);
    matx_dense_z_i8_destroy(&alloc,B);
    matx_dense_z_i8_destroy(&alloc,C);
    double a[]{1,2,3,4,5,6,7,8}, b[]{2,1}, c[4]{};
    auto saved = matx_get_small_gemm_limit();
    for (int limit : {0,16}) {
        ASSERT_EQ(matx_set_small_gemm_limit(limit),MATX_OK);
        ASSERT_EQ(matx_gemm_strided_batch_d_i8(&blas,2,MATX_ROW_MAJOR,MATX_NO_TRANS,MATX_NO_TRANS,
            2,1,2,1,a,2,4,b,1,0,0,c,1,2),MATX_OK);
        EXPECT_EQ(c[0],4.0);
        EXPECT_EQ(c[3],22.0);
    }
    matx_set_small_gemm_limit(saved);
}

TEST(provider, sparse_complex)
{
    using Z = std::complex<double>;
    auto a = matx_alloc_default();
    matx_int_t rows[]{0,0,1,1}, cols[]{0,1,0,1};
    matx_complex_d_t values[]{{4,1},{1,2},{2,0},{5,-1}};
    matx_coo_z_i8_t A{};
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a,&A,2,2,4,rows,cols,values),MATX_OK);
    for (auto k : {MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, MATX_LINSOLVE_BACKEND_UMFPACK}) {
        if (!matx_sparse_solver_available(k)) continue;
        auto ls = matx_sparse_linsolve_by_type(k,a);
        matx_factor_sparse_z_i8_t F{};
        ASSERT_EQ(matx_analyze_csc_z_i8(&ls,A,MATX_ORDER_COLAMD,&F),MATX_OK);
        matx_sparse_factor_stats_t stats{};
        EXPECT_EQ(matx_sparse_factor_stats_z_i8(&ls,&F,&stats),MATX_ERR_INVALID_ARG);
        for (int step=0; step<2; ++step) {
            A->values[0].real = 4+step;
            ASSERT_EQ(matx_refactor_csc_z_i8(&ls,A,&F),MATX_OK);
            ASSERT_EQ(matx_sparse_factor_stats_z_i8(&ls,&F,&stats),MATX_OK);
            EXPECT_TRUE(stats.nnz_l>=2 && stats.nnz_u>=2 && stats.pivot_ratio>0);
            for (auto op : {MATX_NO_TRANS,MATX_TRANS,MATX_CONJ_TRANS}) {
                matx_complex_d_t rhs[]{{1,0},{0,0},{0,0},{1,0}}, sol[4]{};
                ASSERT_EQ(matx_solve_csc_z_i8_factor_mrhs(&ls,&F,op,2,2,rhs,sol),MATX_OK);
                for (int i=0; i<2; ++i) for (int j=0; j<2; ++j) {
                    Z sum{};
                    for (int l=0; l<2; ++l) {
                        auto v = A->values[op == MATX_NO_TRANS ? 2*i+l : 2*l+i];
                        auto x = sol[2*j+l];
                        sum += Z(v.real, op==MATX_CONJ_TRANS ? -v.imag : v.imag)*Z(x.real,x.imag);
                    }
                    EXPECT_NEAR(std::abs(sum-double(i==j)),0,1e-12);
                }
            }
        }
        A->values[0].real=4;
        matx_factor_csc_z_i8_destroy(&ls,&F);
    }
    matx_coo_sparse_z_i8_destroy(&a,A);
}

TEST(provider, compressed_and_vector)
{
    auto a=matx_alloc_default();
    matx_int_t rows[]{1,0,0,0,1},cols[]{1,1,0,0,0};
    double v[]{4,1,1,1,0}, xv[]{1,42,2}, yv[]{0,17,0};
    matx_coo_d_i8_t A{};
    matx_vec_d_i8_t x{},y{};
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a,&A,2,2,5,rows,cols,v),MATX_OK);
    ASSERT_EQ(matx_vec_d_i8_wrap(&a,&x,2,2,xv),MATX_OK);
    ASSERT_EQ(matx_vec_d_i8_wrap(&a,&y,2,2,yv),MATX_OK);
    ASSERT_EQ(matx_vec_mul_d_i8(x,x,y), MATX_OK);
    ASSERT_EQ(matx_vec_mul_add_d_i8(x,x,y),MATX_OK);
    double sum=0;
    ASSERT_EQ(matx_vec_sum_d_i8(y,&sum),MATX_OK);
    EXPECT_EQ(sum,10.0);
    matx_int_t idx;
    ASSERT_EQ(matx_vec_iamin_d_i8(y,&idx),MATX_OK);
    EXPECT_EQ(idx,0);
    double identity[]{1,1};
    ASSERT_EQ(matx_gbmv_d_i8(MATX_NO_TRANS,2,2,0,0,1,identity,1,x,0,y),MATX_OK);
    EXPECT_EQ(yv[2],2.0);
    for (auto fmt : {MATX_ROW_MAJOR,MATX_COL_MAJOR}) {
        bool csr=fmt==MATX_ROW_MAJOR;
        matx_compressed_d_i8_t M{}, P{};
        ASSERT_EQ(matx_compress_d_i8(A,fmt,0,&M), MATX_OK);
        matx_int_t nr,nc,nnz;
        ASSERT_EQ(matx_compressed_shape_d_i8(M,&nr,&nc,&nnz), MATX_OK);
        EXPECT_EQ(nnz,3);
        auto mv=csr?matx_spmv_csr_d_i8:matx_spmv_csc_d_i8;
        auto mm=csr?matx_spgemm_csr_d_i8:matx_spgemm_csc_d_i8;
        ASSERT_EQ(mv(1,M,x,0,y),MATX_OK);
        EXPECT_EQ(yv[0],4.0);
        EXPECT_EQ(yv[2],8.0);
        ASSERT_EQ(mm(M,M,&P),MATX_OK);
        ASSERT_EQ(mv(1,P,x,0,y),MATX_OK);
        EXPECT_EQ(yv[0],16.0);
        EXPECT_EQ(yv[2],32.0);
        EXPECT_EQ(yv[1],17.0);
        ASSERT_EQ(matx_sparse_hadamard_d_i8(M,M,&P),MATX_OK);
        ASSERT_EQ(mv(1,P,x,0,y),MATX_OK);
        EXPECT_EQ(yv[0],6.0);
        matx_int_t order[]{1,0};
        ASSERT_EQ(matx_sparse_select_d_i8(M,2,order,2,order,&P),MATX_OK);
        ASSERT_EQ(mv(1,P,x,0,y),MATX_OK);
        EXPECT_EQ(yv[2],5.0);
        ASSERT_EQ(matx_sparse_kron_d_i8(M,M,&P),MATX_OK);
        ASSERT_EQ(matx_compressed_shape_d_i8(P,&nr,&nc,&nnz),MATX_OK);
        EXPECT_EQ(nnz,9);
        matx_compressed_d_i8_destroy(&M);
        matx_compressed_d_i8_destroy(&P);
    }
    matx_vec_d_i8_destroy(&a,x);
    matx_vec_d_i8_destroy(&a,y);
    matx_coo_sparse_d_i8_destroy(&a,A);
}

TEST(provider, solver_extensions)
{
    auto a = matx_alloc_default();
    auto ls = matx_dense_linsolve_default(a);
    double diag[]{3,4}, lower[]{1}, upper[]{1}, rhs[]{4,5};
    ASSERT_EQ(matx_solve_tridiagonal_d_i8(2,1,lower,diag,upper,rhs),MATX_OK);
    EXPECT_NEAR(rhs[0],1.0,1e-12);
    EXPECT_NEAR(rhs[1],1.0,1e-12);
    double band[]{0,0,3,1,0,1,4,0}, rhs2[]{4,5};
    matx_int_t piv[2]{};
    ASSERT_EQ(matx_solve_banded_d_i8(2,1,1,1,band,4,piv,rhs2),MATX_OK);
    EXPECT_NEAR(rhs2[0],1.0,1e-12);
    EXPECT_NEAR(rhs2[1],1.0,1e-12);
    double coeff[]{3,1,1,4}, eye[]{1,0,0,1};
    matx_dense_d_i8_t A{}, B{}, X{};
    ASSERT_EQ(matx_dense_d_i8_create(&a,&A,MATX_COL_MAJOR,2,2,coeff),MATX_OK);
    ASSERT_EQ(matx_dense_d_i8_create(&a,&B,MATX_COL_MAJOR,2,2,eye),MATX_OK);
    matx_factor_dense_d_i8_t* F{};
    ASSERT_EQ(matx_factor_ldl_d_i8(&ls,A,MATX_LOWER,&F),MATX_OK);
    ASSERT_EQ(matx_solve_ldl_d_i8_factor_mrhs(&ls,F,B,&X),MATX_OK);
    EXPECT_NEAR(X->data[0],4.0/11,1e-12);
    matx_factor_ldl_d_i8_destroy(&ls,F);
    F = nullptr;
    A->data[1] = 2;
    ASSERT_EQ(matx_factor_dense_d_i8(&ls,A,&F),MATX_OK);
    ASSERT_EQ(matx_solve_dense_d_i8_factor_ex(&ls,F,MATX_TRANS,B,&X),MATX_OK);
    EXPECT_NEAR(X->data[1],-0.1,1e-12);
    matx_factor_dense_d_i8_destroy(&ls,F);
    A->data[1]=1;
    matx_int_t iterations=0;
    auto st=matx_solve_mixed_d_i8(A,B,X,&iterations);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st,MATX_OK);
        EXPECT_NEAR(X->data[0],4.0/11,1e-12);
    }
    std::memcpy(A->data,coeff,sizeof(coeff));
    double rcond=0, r[2],c[2];
    ASSERT_EQ(matx_rcond_dense_d_i8(&ls,A,&rcond),MATX_OK);
    EXPECT_TRUE(rcond>0 && rcond<1);
    ASSERT_EQ(matx_equilibrate_d_i8(A,r,c),MATX_OK);
    EXPECT_NEAR(r[0],1.0/3,1e-12);
    double wr[2], wi[2], beta[2];
    ASSERT_EQ(matx_schur_d_i8(A,X,wr,wi),MATX_OK);
    EXPECT_NEAR(wr[0]+wr[1],7.0,1e-12);
    std::memcpy(A->data,coeff,sizeof(coeff));
    ASSERT_EQ(matx_ggev_d_i8(A,B,wr,wi,beta),MATX_OK);
    EXPECT_NEAR(wr[0]/beta[0]+wr[1]/beta[1],7.0,1e-12);
    std::memcpy(A->data,coeff,sizeof(coeff));
    std::memcpy(B->data,eye,sizeof(eye));
    matx_int_t rank=0;
    ASSERT_EQ(matx_solve_svd_d_i8(A,B,wr,-1,&rank),MATX_OK);
    EXPECT_EQ(rank,2);
    EXPECT_NEAR(B->data[0],4.0/11,1e-12);
    matx_dense_d_i8_destroy(&a,A);
    matx_dense_d_i8_destroy(&a,B);
    matx_dense_d_i8_destroy(&a,X);
}

TEST(provider, sparse_accuracy)
{
    auto a = matx_alloc_default();
    matx_int_t indices[]{0,1};
    double values[]{2,4}, rhs[]{2,4}, x[2]{};
    matx_coo_d_i8_t A{};
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a,&A,2,2,2,indices,indices,values),MATX_OK);
    if (matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_CXSPARSE)) {
        ASSERT_EQ(matx_solve_qr_coo_d_i8(A,rhs,x),MATX_OK);
        EXPECT_NEAR(x[1],1.0,1e-12);
    }
    if (matx_sparse_solver_available(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU)) {
        A->values[1]=-4;
        ASSERT_EQ(matx_solve_ldl_coo_d_i8(A,rhs,x),MATX_OK);
        EXPECT_NEAR(x[1],-1.0,1e-12);
        A->values[1]=4;
        auto ls=matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU,a);
        matx_factor_sparse_d_i8_t F{};
        ASSERT_EQ(matx_factor_chol_coo_d_i8(&ls,A,&F),MATX_OK);
        double multi[]{2,4,6,8};
        ASSERT_EQ(matx_solve_chol_coo_d_i8_factor_mrhs(&ls,&F,2,2,multi,multi),MATX_OK);
        EXPECT_NEAR(multi[2],3.0,1e-12);
        EXPECT_NEAR(multi[3],2.0,1e-12);
        matx_factor_chol_coo_d_i8_destroy(&ls,&F);
    }
    for (auto k : {MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, MATX_LINSOLVE_BACKEND_UMFPACK}) {
        if (!matx_sparse_solver_available(k)) continue;
        auto ls=matx_sparse_linsolve_by_type(k,a);
        matx_factor_sparse_d_i8_t F{};
        ASSERT_EQ(matx_analyze_csc_d_i8(&ls,A,MATX_ORDER_AMD,&F),MATX_OK);
        ASSERT_EQ(matx_refactor_csc_d_i8(&ls,A,&F),MATX_OK);
        double condition=0, error=-1;
        ASSERT_EQ(matx_sparse_condest_d_i8(&ls,A,&F,&condition),MATX_OK);
        EXPECT_NEAR(condition,2,1e-12);
        ASSERT_EQ(matx_sparse_refined_d_i8(&ls,A,&F,rhs,x,&error),MATX_OK);
        EXPECT_NEAR(x[0],1,1e-12);
        EXPECT_NEAR(x[1],1,1e-12);
        EXPECT_NEAR(error,0,1e-12);
        matx_factor_csc_d_i8_destroy(&ls,&F);
    }
    matx_coo_sparse_d_i8_destroy(&a,A);
}

TEST(provider, precision_and_parallel_batch)
{
    float a = 2, b = 3, out = 0;
    ASSERT_EQ(matx_gemm_s_i8(MATX_ROW_MAJOR,MATX_NO_TRANS,MATX_NO_TRANS,1,1,1,
        1,&a,1,&b,1,0,&out,1),MATX_OK);
    EXPECT_EQ(out,6);
    matx_complex_s_t z{1,2}, result{};
    ASSERT_EQ(matx_gemm_c_i8(MATX_COL_MAJOR,MATX_CONJ_TRANS,MATX_NO_TRANS,1,1,1,
        {1,0},&z,1,&z,1,{0,0},&result,1),MATX_OK);
    EXPECT_EQ(result.real,5);
    EXPECT_EQ(result.imag,0);
    auto blas = matx_blas_default();
    double eye[1024]{}, products[4096]{};
    for (int i=0; i<32; ++i) eye[i*33]=1;
    bool enabled = false;
    if (matx_backend_has_feature(MATX_FEATURE_DYNAMIC_THREADS)) {
        ASSERT_EQ(matx_get_dynamic_threads(&enabled),MATX_OK);
        ASSERT_EQ(matx_set_dynamic_threads(true),MATX_OK);
    }
    ASSERT_EQ(matx_gemm_strided_batch_d_i8(&blas,4,MATX_COL_MAJOR,MATX_NO_TRANS,
        MATX_NO_TRANS,32,32,32,2,eye,32,0,eye,32,0,0,products,32,1024),MATX_OK);
    for (int i=0; i<4096; ++i) EXPECT_EQ(products[i],i%1024%33==0 ? 2 : 0);
    if (matx_backend_has_feature(MATX_FEATURE_DYNAMIC_THREADS))
        EXPECT_EQ(matx_set_dynamic_threads(enabled),MATX_OK);
}

TEST(provider, compressed_complex)
{
    auto a = matx_alloc_default();
    matx_int_t rows[]{0,0,1}, cols[]{1,1,0};
    matx_complex_d_t values[]{{1,1},{-1,1},{2,0}}, xv[]{{1,0},{0,1}}, yv[2]{};
    matx_coo_z_i8_t A{};
    matx_vec_z_i8_t x{}, y{};
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a,&A,2,2,3,rows,cols,values),MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_wrap(&a,&x,2,1,xv),MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_wrap(&a,&y,2,1,yv),MATX_OK);
    for (auto fmt : {MATX_ROW_MAJOR,MATX_COL_MAJOR}) {
        matx_compressed_z_i8_t M{}, P{};
        ASSERT_EQ(matx_compress_z_i8(A,fmt,0,&M),MATX_OK);
        auto mv = fmt==MATX_ROW_MAJOR ? matx_spmv_csr_z_i8 : matx_spmv_csc_z_i8;
        auto mm = fmt==MATX_ROW_MAJOR ? matx_spgemm_csr_z_i8 : matx_spgemm_csc_z_i8;
        ASSERT_EQ(mm(M,M,&P),MATX_OK);
        ASSERT_EQ(mv({1,0},P,x,{0,0},y),MATX_OK);
        EXPECT_EQ(yv[0].real,0);
        EXPECT_EQ(yv[0].imag,4);
        EXPECT_EQ(yv[1].real,-4);
        EXPECT_EQ(yv[1].imag,0);
        matx_compressed_z_i8_destroy(&P);
        matx_compressed_z_i8_destroy(&M);
    }
    matx_vec_z_i8_destroy(&a,x);
    matx_vec_z_i8_destroy(&a,y);
    matx_coo_sparse_z_i8_destroy(&a,A);
}

TEST(provider, integer_abi)
{
    static_assert(sizeof(matx_int32_t)==4 && sizeof(matx_int64_t)==8);
    static_assert(sizeof(matx_int_t)*8 == MATX_INTEGER_SIZE);
    static_assert(sizeof(matx_blas_int_t) == sizeof(matx_int_t));
    EXPECT_EQ(matx_backend_get_integer_size(),MATX_INTEGER_SIZE);
    auto a = matx_alloc_default();
    double value = 0;
    matx_dense_d_t A{};
    matx_vec_d_t x{};
    EXPECT_EQ(matx_dense_d_create(&a,&A,MATX_COL_MAJOR,MATX_INT_MAX,2,nullptr),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_vec_d_wrap(&a,&x,3,MATX_INT_MAX,&value),MATX_ERR_INVALID_ARG);
    EXPECT_TRUE(!A && !x);
}


TEST(provider, csr_dispatch_and_empty_rows)
{
    using I = matx_int_t;
    auto a = matx_alloc_default();
    auto provider = matx_sparse_default().kind;
    I r[]{0,2}, c[]{0,1};
    double v[]{2,2}, input[]{1,1,1}, out[3]{};
    matx_coo_d_t h{};
    matx_compressed_d_t m{}, p{};
    matx_vec_d_t x{}, y{};
    ASSERT_EQ(matx_coo_sparse_d_create(&a,&h,3,3,2,r,c,v),MATX_OK);
    ASSERT_EQ(matx_compress_d(h,MATX_ROW_MAJOR,0,&m),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&a,&x,3,1,input),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&a,&y,3,1,out),MATX_OK);
    EXPECT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPADD,MATX_CSR_AUTO),MATX_ERR_INVALID_ARG);
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPMV,MATX_CSR_PROVIDER),MATX_OK);
    std::thread worker([]{matx_csr_set_policy(MATX_SPARSE_OP_SPMV,MATX_CSR_NATIVE);});
    worker.join();
    ASSERT_EQ(matx_spmv_csr_d(1,m,x,0,y),MATX_OK);
    EXPECT_EQ(matx_csr_last_provider(),provider);
    EXPECT_EQ(out[0],2.);
    EXPECT_EQ(out[1],0.);
    EXPECT_EQ(out[2],2.);
    ASSERT_EQ(matx_spgemm_csr_d(m,m,&p),MATX_OK);
    EXPECT_EQ(matx_csr_last_provider(),MATX_SPARSE_BACKEND_REFERENCE);
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_PROVIDER),MATX_OK);
    ASSERT_EQ(matx_spgemm_csr_d(m,m,&p),MATX_OK);
    EXPECT_EQ(matx_csr_last_provider(),provider);
    ASSERT_EQ(matx_spmv_csr_d(1,p,x,0,y),MATX_OK);
    EXPECT_EQ(out[0],4.);
    EXPECT_EQ(out[2],0.);
    for(auto policy:{MATX_CSR_PROVIDER,MATX_CSR_NATIVE}){
        ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPMM,policy),MATX_OK);
        for(auto layout:{MATX_COL_MAJOR,MATX_ROW_MAJOR}){
            double b[12],d[12];
            for(int k=0;k<12;k++){b[k]=k+1;d[k]=5;}
            matx_dense_d_t B{},D{};
            ASSERT_EQ(matx_dense_d_wrap(&a,&B,3,2,4,layout,b),MATX_OK);
            ASSERT_EQ(matx_dense_d_wrap(&a,&D,3,2,4,layout,d),MATX_OK);
            ASSERT_EQ(matx_spmm_csr_d(2,m,B,-1,D),MATX_OK);
            EXPECT_EQ(matx_csr_last_provider(),policy==MATX_CSR_NATIVE?MATX_SPARSE_BACKEND_REFERENCE:provider);
            auto idx=[&](int i,int j){return layout==MATX_COL_MAJOR?i+4*j:i*4+j;};
            for(int j=0;j<2;j++){
                EXPECT_EQ(d[idx(0,j)],4*b[idx(0,j)]-5);
                EXPECT_EQ(d[idx(1,j)],-5.);
                EXPECT_EQ(d[idx(2,j)],4*b[idx(1,j)]-5);
            }
            EXPECT_EQ(d[3],5.);
            matx_dense_d_destroy(&a,B);matx_dense_d_destroy(&a,D);
        }
    }
    for(auto op:{MATX_SPARSE_OP_SPMV,MATX_SPARSE_OP_SPMM,MATX_SPARSE_OP_SPGEMM})
        matx_csr_set_policy(op,MATX_CSR_AUTO);
    matx_compressed_d_destroy(&m);matx_compressed_d_destroy(&p);
    matx_vec_d_destroy(&a,x);matx_vec_d_destroy(&a,y);
    matx_coo_sparse_d_destroy(&a,h);
}

TEST(provider, parallel_complex_csr_with_tail)
{
    using I=matx_int_t;
    using Z=matx_complex_d_t;
    constexpr I n=32768, k=9;
    auto a=matx_alloc_default();
    std::vector<I> idx(n);
    std::vector<Z> values(n,{0,1}), data(n*k), result(n*k,{1,2});
    for(I i=0;i<n;++i) idx[i]=i;
    for(I i=0;i<n*k;++i) data[i]={double(i),-2};
    matx_coo_z_t h{};
    matx_compressed_z_t m{};
    matx_dense_z_t b{},c{};
    matx_vec_z_t x{};
    ASSERT_EQ(matx_coo_sparse_z_create(&a,&h,n,n,n,idx.data(),idx.data(),values.data()),MATX_OK);
    ASSERT_EQ(matx_compress_z(h,MATX_ROW_MAJOR,0,&m),MATX_OK);
    ASSERT_EQ(matx_dense_z_wrap(&a,&b,n,k,k,MATX_ROW_MAJOR,data.data()),MATX_OK);
    ASSERT_EQ(matx_dense_z_wrap(&a,&c,n,k,n,MATX_COL_MAJOR,result.data()),MATX_OK);
    ASSERT_EQ(matx_spmm_csr_z({1,0},m,b,{1,0},c),MATX_OK);
    bool valid=true;
    for(I i=0;i<n;i++) for(I j=0;j<k;j++)
        valid &= result[i+n*j].real==3 && result[i+n*j].imag==i*k+j+2;
    EXPECT_TRUE(valid);
    ASSERT_EQ(matx_vec_z_wrap(&a,&x,n,1,data.data()),MATX_OK);
    ASSERT_EQ(matx_spmv_csr_z({1,0},m,x,{0,0},x),MATX_OK);
    for(I i=0;i<n;i++) valid &= data[i].real==2 && data[i].imag==i;
    EXPECT_TRUE(valid);
    matx_vec_z_destroy(&a,x);matx_dense_z_destroy(&a,b);matx_dense_z_destroy(&a,c);
    matx_compressed_z_destroy(&m);matx_coo_sparse_z_destroy(&a,h);
}

TEST(provider, fixed_spgemm_plan)
{
    using I = matx_int_t;
    using Z = matx_complex_d_t;
    I ap[] = {0, 3, 3, 4}, aj[] = {1, 0, 1, 2}, bp[] = {0, 2, 4, 5}, bj[] = {3, 1, 1, 2, 0};
    matx_csr_pattern_t a{3, 3, 4, ap, aj}, b{3, 4, 5, bp, bj}, c{};
    matx_spgemm_plan_t plan{};
    bj[0] = 4;
    EXPECT_EQ(matx_spgemm_analyze(&a, &b, &plan), MATX_ERR_INVALID_ARG);
    bj[0] = 3;
    ap[2] = 2;
    EXPECT_EQ(matx_spgemm_analyze(&a, &b, &plan), MATX_ERR_INVALID_ARG);
    ap[2] = 3;
    ASSERT_EQ(matx_spgemm_analyze(&a, &b, &plan), MATX_OK);
    EXPECT_EQ(matx_spgemm_analyze(&a, &b, &plan), MATX_ERR_INVALID_ARG);
    // Neither input array is borrowed after analysis.
    ap[1] = 0;
    aj[0] = 0;
    bp[1] = 0;
    bj[0] = 0;
    ASSERT_EQ(matx_spgemm_pattern(plan, &c), MATX_OK);
    EXPECT_EQ(c.rows, 3);
    EXPECT_EQ(c.cols, 4);
    ASSERT_EQ(c.nnz, 4);
    I expectedOffsets[] = {0, 3, 3, 4}, expectedCols[] = {1, 2, 3, 0};
    for (I i = 0; i < 4; ++i) {
        EXPECT_EQ(c.offsets[i], expectedOffsets[i]);
        EXPECT_EQ(c.indices[i], expectedCols[i]);
    }
    double x[] = {1, 1, 2, 1, 0}, y[] = {1, 6, -2, 4, 5}, z[4]{};
    ASSERT_EQ(matx_spgemm_numeric_d(plan, 4, x, 5, y, 4, z), MATX_OK);
    EXPECT_EQ(z[0], 0.);
    EXPECT_EQ(z[1], 12.);
    EXPECT_EQ(z[2], 1.);
    EXPECT_EQ(z[3], 5.);
    x[0] = 2;
    y[4] = 0;
    ASSERT_EQ(matx_spgemm_numeric_d(plan, 4, x, 5, y, 4, z), MATX_OK);
    EXPECT_EQ(z[0], -2.);
    EXPECT_EQ(z[1], 16.);
    EXPECT_EQ(z[3], 0.);
    EXPECT_EQ(matx_spgemm_numeric_d(plan, 4, x, 5, y, 3, z), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_d(plan, 4, x, 5, y, 4, x + 1), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(z[0], -2.);
    Z u[] = {{0, 1}, {0, 1}, {0, 2}, {0, 1}}, v[] = {{0, 1}, {0, 6}, {0, -2}, {0, 4}, {0, 5}}, w[4]{};
    ASSERT_EQ(matx_spgemm_numeric_z(plan, 4, u, 5, v, 4, w), MATX_OK);
    EXPECT_EQ(w[1].real, -12.);
    EXPECT_EQ(w[1].imag, 0.);
    EXPECT_EQ(w[3].real, -5.);
    EXPECT_EQ(matx_spgemm_plan_destroy(&plan), MATX_OK);
    EXPECT_TRUE(!plan);
    I oneRow[] = {0, 1}, zeroCol[] = {0}, lastCol[] = {MATX_INT_MAX - 1};
    matx_csr_pattern_t left{1, 1, 1, oneRow, zeroCol}, wide{1, MATX_INT_MAX, 1, oneRow, lastCol};
    ASSERT_EQ(matx_spgemm_analyze(&left, &wide, &plan), MATX_OK);
    ASSERT_EQ(matx_spgemm_pattern(plan, &c), MATX_OK);
    EXPECT_EQ(c.indices[0], MATX_INT_MAX - 1);
    ASSERT_EQ(matx_spgemm_numeric_d(plan, 1, x, 1, y, 1, z), MATX_OK);
    EXPECT_EQ(z[0], x[0] * y[0]);
    matx_spgemm_plan_destroy(&plan);
    I empty[] = {0, 0, 0, 0};
    a = {3, 3, 0, empty, nullptr};
    ASSERT_EQ(matx_spgemm_analyze(&a, &a, &plan), MATX_OK);
    ASSERT_EQ(matx_spgemm_numeric_d(plan, 0, nullptr, 0, nullptr, 0, nullptr), MATX_OK);
    ASSERT_EQ(matx_spgemm_pattern(plan, &c), MATX_OK);
    EXPECT_EQ(c.nnz, 0);
    EXPECT_EQ(c.offsets[3], 0);
    matx_spgemm_plan_destroy(&plan);
}

TEST(provider, spgemm_local_slots)
{
    using I = matx_int_t;
    // The last destination is 255, 256, 65535 or 65536. The second
    // output row has a nonzero base and the right input is reversed.
    for (I n : {256, 257, 65536, 65537}) {
        I ap[]{0,1,2}, aj[]{0,0}, bp[]{0,n};
        std::vector<I> bj(n);
        std::vector<double> b(n), c(2*n);
        double a[]{2,-1};
        for (I i=0; i<n; ++i) { bj[i]=n-1-i; b[i]=i+1; }
        matx_csr_pattern_t A{2,1,2,ap,aj}, B{1,n,n,bp,bj.data()}, C{};
        matx_spgemm_plan_t plan{};
        ASSERT_EQ(matx_spgemm_analyze(&A,&B,&plan),MATX_OK);
        ASSERT_EQ(matx_spgemm_pattern(plan,&C),MATX_OK);
        ASSERT_EQ(C.nnz,2*n);
        ASSERT_EQ(matx_spgemm_numeric_d(plan,2,a,n,b.data(),2*n,c.data()),MATX_OK);
        bool ok = true;
        for (I i=0; i<n; ++i)
            ok &= C.indices[i]==i && C.indices[n+i]==i && c[i]==2*(n-i) && c[n+i]==i-n;
        EXPECT_TRUE(ok);
        matx_spgemm_plan_destroy(&plan);
    }
}

TEST(provider, spgemm_late_widening)
{
    using I = matx_int_t;
    // The second row forces 16-bit slots after the first row was mapped.
    I ap[]{0,1,2}, aj[]{0,1}, bp[]{0,2,259};
    std::vector<I> bj{2,0};
    for (I j=256; j>=0; --j) bj.push_back(j);
    matx_csr_pattern_t a{2,2,2,ap,aj}, b{2,257,259,bp,bj.data()};
    matx_spgemm_plan_t plan{};
    ASSERT_EQ(matx_spgemm_analyze(&a,&b,&plan),MATX_OK);
    std::vector<double> values(259,1.), output(259);
    double x[]{2,3};
    values[0]=4.;
    values[2]=7.;
    ASSERT_EQ(matx_spgemm_numeric_d(plan,2,x,259,values.data(),259,output.data()),MATX_OK);
    EXPECT_EQ(output[0],2.);
    EXPECT_EQ(output[1],8.);
    EXPECT_EQ(output[2],3.);
    EXPECT_EQ(output.back(),21.);
    matx_spgemm_plan_destroy(&plan);
}

TEST(provider, spgemm_refresh_compressed)
{
    using I = matx_int_t;
    I ptr[]{0,2,4}, col[]{1,0,1,0};
    matx_csr_pattern_t a{2,2,4,ptr,col};
    matx_spgemm_plan_t plan{};
    ASSERT_EQ(matx_spgemm_analyze(&a,&a,&plan),MATX_OK);
    auto alloc = matx_alloc_default();
    double values[]{1,1,-1,1}, x[]{2,3}, y[2]{};
    matx_vec_d_t X{},Y{};
    ASSERT_EQ(matx_vec_d_wrap(&alloc,&X,2,1,x),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&alloc,&Y,2,1,y),MATX_OK);
    matx_compressed_d_t c{}, product{};
    auto refresh = [&] { return matx_spgemm_numeric_csr_d(plan,4,values,4,values,&c); };
    ASSERT_EQ(refresh(),MATX_OK);
    auto saved=c;
    ASSERT_EQ(refresh(),MATX_OK);
    EXPECT_EQ(saved,c);
    EXPECT_EQ(matx_spgemm_numeric_csr_d(plan,3,values,4,values,&c),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_csr_d(plan,4,nullptr,4,values,&c),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_csr_d(plan,4,values,4,values,nullptr),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(saved,c);
    I nr,nc,nz;
    ASSERT_EQ(matx_compressed_shape_d(c,&nr,&nc,&nz),MATX_OK);
    EXPECT_EQ(nz,4); // Include structural zeros in 2I.
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_PROVIDER),MATX_OK);
    ASSERT_EQ(matx_spgemm_csr_d(c,c,&product),MATX_OK);
    ASSERT_EQ(matx_compressed_shape_d(product,&nr,&nc,&nz),MATX_OK);
    EXPECT_EQ(nz,2); // Ordinary product drops exact zeros.
    ASSERT_EQ(matx_spmv_csr_d(1,product,X,0,Y),MATX_OK);
    EXPECT_EQ(y[0],8.);
    EXPECT_EQ(y[1],12.);
    values[2]=1; // All ones. Cached 2I must not survive replacement.
    ASSERT_EQ(refresh(),MATX_OK);
    ASSERT_EQ(matx_spgemm_csr_d(c,c,&product),MATX_OK);
    ASSERT_EQ(matx_spmv_csr_d(1,product,X,0,Y),MATX_OK);
    EXPECT_EQ(y[0],40.);
    EXPECT_EQ(y[1],40.);
    matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_AUTO);
    matx_spgemm_plan_destroy(&plan);
    ASSERT_EQ(matx_spmv_csr_d(1,c,X,0,Y),MATX_OK);
    EXPECT_EQ(y[0],10.);
    EXPECT_EQ(y[1],10.);
    matx_vec_d_destroy(&alloc,X);
    matx_vec_d_destroy(&alloc,Y);
    matx_compressed_d_destroy(&product);
    matx_compressed_d_destroy(&c);
}

TEST(provider, spgemm_complex_and_empty_refresh)
{
    matx_int_t p[]{0,1}, j[]{0}, empty[]{0,0};
    matx_csr_pattern_t a{1,1,1,p,j}, b{1,1,0,empty,nullptr};
    matx_spgemm_plan_t plan{};
    matx_compressed_z_t c{};
    auto alloc=matx_alloc_default();
    matx_complex_d_t v[]{ {1,2} }, x[]{ {1,0} }, y[1]{};
    matx_vec_z_t X{},Y{};
    ASSERT_EQ(matx_vec_z_wrap(&alloc,&X,1,1,x),MATX_OK);
    ASSERT_EQ(matx_vec_z_wrap(&alloc,&Y,1,1,y),MATX_OK);
    ASSERT_EQ(matx_spgemm_analyze(&a,&a,&plan),MATX_OK);
    ASSERT_EQ(matx_spgemm_numeric_csr_z(plan,1,v,1,v,&c),MATX_OK);
    ASSERT_EQ(matx_spmv_csr_z({1,0},c,X,{0,0},Y),MATX_OK);
    EXPECT_EQ(y[0].real,-3.);
    EXPECT_EQ(y[0].imag,4.);
    matx_spgemm_plan_destroy(&plan);
    ASSERT_EQ(matx_spgemm_analyze(&a,&b,&plan),MATX_OK);
    ASSERT_EQ(matx_spgemm_numeric_csr_z(plan,1,v,0,nullptr,&c),MATX_OK);
    matx_int_t nr,nc,nz;
    ASSERT_EQ(matx_compressed_shape_z(c,&nr,&nc,&nz),MATX_OK);
    EXPECT_EQ(nz,0);
    matx_spgemm_plan_destroy(&plan);
    matx_compressed_z_destroy(&c);
    matx_vec_z_destroy(&alloc,X);
    matx_vec_z_destroy(&alloc,Y);
}

TEST(provider, spgemm_batch_strides_and_broadcast)
{
    using I=matx_int_t;
    I ptr[]{0,1,2}, col[]{1,0};
    matx_csr_pattern_t p{2,2,2,ptr,col};
    matx_spgemm_plan_t plan{};
    ASSERT_EQ(matx_spgemm_analyze(&p,&p,&plan),MATX_OK);
    double a[]{2,3,99,4,5}, b[]{6,7}, c[]{0,0,42,0,0};
    ASSERT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,a,3,2,b,0,2,c,3),MATX_OK);
    EXPECT_EQ(c[0],14.);
    EXPECT_EQ(c[1],18.);
    EXPECT_EQ(c[2],42.);
    EXPECT_EQ(c[3],28.);
    EXPECT_EQ(c[4],30.);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,0,2,nullptr,0,2,nullptr,0,2,nullptr,0),MATX_OK);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,-1,2,a,3,2,b,0,2,c,3),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,a,1,2,b,0,2,c,3),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,a,3,2,b,0,2,c,1),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,a,3,2,b,0,2,a+3,2),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,nullptr,3,2,b,0,2,c,3),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_numeric_batch_d(plan,MATX_INT_MAX,2,a,MATX_INT_MAX,2,b,0,2,c,3),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(c[4],30.);
    matx_complex_d_t z[]{{1,1},{2,0},{3,-1},{1,2}}, out[4]{};
    ASSERT_EQ(matx_spgemm_numeric_batch_z(plan,2,2,z,0,2,z,2,2,out,2),MATX_OK);
    EXPECT_EQ(out[0].real,2.);
    EXPECT_EQ(out[0].imag,2.);
    EXPECT_EQ(out[2].real,-1.);
    EXPECT_EQ(out[2].imag,3.);
    EXPECT_EQ(out[3].real,6.);
    EXPECT_EQ(out[3].imag,-2.);
    matx_spgemm_plan_destroy(&plan);
}

TEST(provider, spgemm_affinity_scope)
{
#if defined(_WIN32) || defined(__linux__)
    int cpu=-1;
#if defined(_WIN32)
    GROUP_AFFINITY before{},after{};
    ASSERT_TRUE(GetThreadGroupAffinity(GetCurrentThread(),&before));
    for (int i=0; i<int(8*sizeof(before.Mask)); ++i)
        if (before.Mask & (DWORD_PTR(1)<<i)) { cpu=i; break; }
#else
    cpu_set_t before{},after{};
    ASSERT_EQ(sched_getaffinity(0,sizeof(before),&before),0);
    for(int i=0; i<CPU_SETSIZE; ++i)
        if(CPU_ISSET(i,&before)) { cpu=i; break; }
#endif
    ASSERT_TRUE(cpu>=0);
    auto rc=matx_spgemm_set_threads(1,&cpu);
    if(rc==MATX_ERR_NOT_SUPPORTED)return;
    ASSERT_EQ(rc,MATX_OK);
    EXPECT_EQ(matx_spgemm_run_team(1,&cpu,50,[](void*) {
        return MATX_ERR_INVALID_ARG;
    },nullptr),MATX_ERR_INVALID_ARG);
    int repeated[]{cpu,cpu};
    EXPECT_EQ(matx_spgemm_set_threads(2,repeated),MATX_ERR_INVALID_ARG);
    matx_int_t p[]{0,1}, j[]{0};
    matx_csr_pattern_t pattern{1,1,1,p,j};
    matx_spgemm_plan_t plan{};
    double x=3,y=0;
    ASSERT_EQ(matx_spgemm_analyze(&pattern,&pattern,&plan),MATX_OK);
    ASSERT_EQ(matx_spgemm_numeric_d(plan,1,&x,1,&x,1,&y),MATX_OK);
    EXPECT_EQ(y,9.);
    matx_spgemm_plan_destroy(&plan);
    matx_spgemm_set_threads(0,nullptr);
#if defined(_WIN32)
    ASSERT_TRUE(GetThreadGroupAffinity(GetCurrentThread(),&after));
    EXPECT_EQ(before.Mask,after.Mask);
    EXPECT_EQ(before.Group,after.Group);
#else
    ASSERT_EQ(sched_getaffinity(0,sizeof(after),&after),0);
    EXPECT_TRUE(CPU_EQUAL(&before,&after));
#endif
#endif
}

TEST(provider, spgemm_parallel_cancellation_replaces_output)
{
    auto alloc = matx_alloc_default();
    matx_int_t r[]{0,0,1,1}, c[]{0,1,0,1};
    double v[]{1,-1,1,-1}; // A is nonempty but A squared is zero.
    matx_coo_d_t h{};
    matx_compressed_d_t m{}, result{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&h,2,2,4,r,c,v),MATX_OK);
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_NATIVE),MATX_OK);
    auto rc = matx_spgemm_set_threads(2,nullptr);
    ASSERT_TRUE(rc==MATX_OK || rc==MATX_ERR_NOT_SUPPORTED);
    for (auto fmt : {MATX_ROW_MAJOR,MATX_COL_MAJOR}) {
        ASSERT_EQ(matx_compress_d(h,fmt,0,&m),MATX_OK);
        ASSERT_EQ(matx_compress_d(h,fmt,0,&result),MATX_OK);
        auto multiply = fmt==MATX_ROW_MAJOR ? matx_spgemm_csr_d : matx_spgemm_csc_d;
        auto run=[&]{return multiply(m,m,&result);};
        auto status=matx_spgemm_run_team(2,nullptr,0,[](void* ctx) {
            return (*static_cast<decltype(run)*>(ctx))();
        },&run);
        if(status==MATX_ERR_NOT_SUPPORTED) status=run();
        ASSERT_EQ(status,MATX_OK);
        ASSERT_EQ(multiply(m,m,&result),MATX_OK);
        matx_int_t nr,nc,nz;
        ASSERT_EQ(matx_compressed_shape_d(result,&nr,&nc,&nz),MATX_OK);
        EXPECT_EQ(nz,0);
    }
    matx_spgemm_set_threads(0,nullptr);
    matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_AUTO);
    matx_spgemm_release_workspace();
    matx_compressed_d_destroy(&m);
    matx_compressed_d_destroy(&result);
    matx_coo_sparse_d_destroy(&alloc,h);
}

TEST(provider, native_workspace_lifetime)
{
    using I=matx_int_t;
    auto alloc=matx_alloc_default();
    I r[]{0,0,1,2},c[]{0,2,1,2};
    double a[]{1,2,3,4}, x[]{1,2,3}, y[3]{};
    matx_vec_d_t X{},Y{};
    matx_coo_d_t h{};
    matx_compressed_d_t m{},out{};
    matx_spgemm_release_workspace();
    EXPECT_EQ(matx_spgemm_workspace_bytes(),size_t(0));
    EXPECT_EQ(matx_spgemm_set_threads(-1,nullptr),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_set_threads(9,nullptr),MATX_ERR_INVALID_ARG);
    int invalid[]{-1};
    EXPECT_EQ(matx_spgemm_set_threads(0,invalid),MATX_ERR_INVALID_ARG);
    auto bad=matx_spgemm_set_threads(1,invalid);
    EXPECT_TRUE(bad==MATX_ERR_INVALID_ARG || bad==MATX_ERR_NOT_SUPPORTED);
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_NATIVE),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&alloc,&X,3,1,x),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&alloc,&Y,3,1,y),MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&h,3,3,4,r,c,a),MATX_OK);
    ASSERT_EQ(matx_compress_d(h,MATX_ROW_MAJOR,0,&m),MATX_OK);
    for (int team : {1,4,2,8,1}) {
        auto status=matx_spgemm_set_threads(team,nullptr);
        if(status==MATX_ERR_NOT_SUPPORTED)continue;
        ASSERT_EQ(status,MATX_OK);
        for (int rep=0;rep<3;rep++){
            ASSERT_EQ(matx_spgemm_csr_d(m,m,&out),MATX_OK);
            ASSERT_EQ(matx_spmv_csr_d(1,out,X,0,Y),MATX_OK);
            EXPECT_EQ(y[0],31.);
            EXPECT_EQ(y[1],18.);
            EXPECT_EQ(y[2],48.);
        }
    }
    auto retained=matx_spgemm_workspace_bytes();
    EXPECT_TRUE(retained>0);
    size_t other=retained;
    std::thread worker([&]{other=matx_spgemm_workspace_bytes();matx_spgemm_set_workspace_limit(0);});
    worker.join();
    EXPECT_EQ(other,size_t(0));
    EXPECT_EQ(matx_spgemm_workspace_bytes(),retained);
    matx_spgemm_set_workspace_limit(0);
    EXPECT_EQ(matx_spgemm_workspace_bytes(),size_t(0));
    ASSERT_EQ(matx_spgemm_csr_d(m,m,&out),MATX_OK);
    EXPECT_EQ(matx_spgemm_workspace_bytes(),size_t(0));
    matx_spgemm_set_workspace_limit(96u<<20);
    matx_spgemm_set_threads(0,nullptr);
    matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM,MATX_CSR_AUTO);
    matx_compressed_d_destroy(&out);
    matx_compressed_d_destroy(&m);
    matx_coo_sparse_d_destroy(&alloc,h);
    matx_vec_d_destroy(&alloc,X);
    matx_vec_d_destroy(&alloc,Y);
}

TEST(provider, parallel_spgemm_and_reuse)
{
    using I = matx_int_t;
    // Square of a periodic second difference stencil, including wrap-around.
    constexpr I n = 16000;
    std::vector<I> ptr(n + 1), r, c;
    std::vector<double> v;
    for (I i = 0; i < n; ++i) {
        for (I d = -1; d <= 1; ++d) {
            r.push_back(i);
            c.push_back((i + n + d) % n);
            v.push_back(d ? 1. : -2.);
        }
        ptr[i + 1] = I(c.size());
    }
    matx_csr_pattern_t a{n, n, I(c.size()), ptr.data(), c.data()}, result{};
    matx_spgemm_plan_t plan{};
    ASSERT_EQ(matx_spgemm_analyze(&a, &a, &plan), MATX_OK);
    ASSERT_EQ(matx_spgemm_pattern(plan, &result), MATX_OK);
    ASSERT_EQ(result.nnz, 5 * n);
    std::vector<double> values(result.nnz), other(result.nnz);
    std::vector<double> batch(3*result.nnz);
    for(int t : {1,3,5,7,8,0}) {
        auto status=matx_spgemm_set_threads(t,nullptr);
        if(status==MATX_ERR_NOT_SUPPORTED) continue;
        ASSERT_EQ(status,MATX_OK);
        std::fill(batch.begin(),batch.end(),-99.);
        ASSERT_EQ(matx_spgemm_numeric_batch_d(plan,3,a.nnz,v.data(),0,a.nnz,v.data(),0,
                                             result.nnz,batch.data(),result.nnz),MATX_OK);
        ASSERT_EQ(matx_spgemm_numeric_d(plan,a.nnz,v.data(),a.nnz,v.data(),result.nnz,values.data()),MATX_OK);
        for(int k=0;k<3;++k)
            EXPECT_TRUE(std::equal(values.begin(),values.end(),batch.begin()+k*result.nnz));
    }
    auto repeat = [&]() -> matx_status_t {
        for (int step=0; step<24; ++step) {
            if (step>=11 && step<=13) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            auto status=matx_spgemm_numeric_batch_d(plan,3,a.nnz,v.data(),0,a.nnz,v.data(),0,
                                                   result.nnz,batch.data(),result.nnz);
            if (status!=MATX_OK) return status;
            for(int k=0;k<3;++k)
                if(!std::equal(values.begin(),values.end(),batch.begin()+k*result.nnz))
                    return MATX_ERR_INVALID_ARG;
        }
        return MATX_OK;
    };
    for (int t : {1,2,5,8}) {
        for (int spin : {0,1,200}) {
            std::fill(batch.begin(),batch.end(),-99.);
            auto status=matx_spgemm_run_team(t,nullptr,spin,[](void* ctx) {
                return (*static_cast<decltype(repeat)*>(ctx))();
            },&repeat);
            if(t>1 && status==MATX_ERR_NOT_SUPPORTED) continue;
            ASSERT_EQ(status,MATX_OK);
        }
    }
    auto evaluate = [&](double* out) {
        return matx_spgemm_numeric_d(plan, a.nnz, v.data(), a.nnz, v.data(), result.nnz, out);
    };
    matx_status_t rc{};
    std::thread worker([&] { rc = evaluate(other.data()); });
    auto mainRc = evaluate(values.data());
    worker.join();
    ASSERT_EQ(mainRc, MATX_OK);
    ASSERT_EQ(rc, MATX_OK);
    EXPECT_TRUE(values == other);
    bool valid = true;
    for (I i = 0; i < n; i++)
        for (I p = result.offsets[i]; p < result.offsets[i + 1]; ++p) {
            I dist = (result.indices[p] - i + n) % n;
            valid &= values[p] == (dist == 0 ? 6. : (dist == 1 || dist == n - 1 ? -4. : 1.));
        }
    EXPECT_TRUE(valid);
    matx_spgemm_plan_destroy(&plan);
    auto alloc = matx_alloc_default();
    matx_coo_d_t h{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &h, n, n, a.nnz, r.data(), c.data(), v.data()), MATX_OK);
    std::vector<double> x(n), y(n);
    for (I i = 0; i < n; ++i)
        x[i] = double(i % 17);
    matx_vec_d_t X{}, Y{};
    ASSERT_EQ(matx_vec_d_wrap(&alloc, &X, n, 1, x.data()), MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&alloc, &Y, n, 1, y.data()), MATX_OK);
    ASSERT_EQ(matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM, MATX_CSR_NATIVE), MATX_OK);
    for (auto fmt : {MATX_ROW_MAJOR, MATX_COL_MAJOR}) {
        matx_compressed_d_t m{};
        bool csr = fmt == MATX_ROW_MAJOR;
        ASSERT_EQ(matx_compress_d(h, fmt, 0, &m), MATX_OK);
        ASSERT_EQ((csr ? matx_spgemm_csr_d : matx_spgemm_csc_d)(m, m, &m), MATX_OK);
        ASSERT_EQ((csr ? matx_spmv_csr_d : matx_spmv_csc_d)(1, m, X, 0, Y), MATX_OK);
        for (I i = 0; i < n; i++) {
            double ref =
                6 * x[i] - 4 * (x[(i + n - 1) % n] + x[(i + 1) % n]) + x[(i + n - 2) % n] + x[(i + 2) % n];
            valid &= y[i] == ref;
        }
        EXPECT_TRUE(valid);
        matx_compressed_d_destroy(&m);
    }
    matx_csr_set_policy(MATX_SPARSE_OP_SPGEMM, MATX_CSR_AUTO);
    matx_vec_d_destroy(&alloc, X);
    matx_vec_d_destroy(&alloc, Y);
    matx_coo_sparse_d_destroy(&alloc, h);
}

TEST(provider, spgemm_short_sort_first_write_and_duplicates)
{
    using I = matx_int_t;
    I p[]{0,1,1,2}, j[]{0,0};
    matx_csr_pattern_t a{3,1,2,p,j};
    for (I n : {1,2,15,16,17,32}) {
        for (bool repeat : {false,true}) {
            I q[]{0,n+I(repeat)};
            std::vector<I> cols(q[1]);
            std::vector<double> b(q[1]);
            for (I k=0;k<n;++k) {
                cols[k]=n-1-k;
                b[k]=double(n-k);
            }
            if (repeat) { cols[n]=0; b[n]=-1; }
            matx_csr_pattern_t rhs{1,n,q[1],q,cols.data()}, result{};
            matx_spgemm_plan_t plan{};
            ASSERT_EQ(matx_spgemm_analyze(&a,&rhs,&plan),MATX_OK);
            ASSERT_EQ(matx_spgemm_pattern(plan,&result),MATX_OK);
            ASSERT_EQ(result.nnz,2*n);
            EXPECT_EQ(result.offsets[2],n);
            double x[]{2,-1,-0.,3};
            std::vector<double> y(4*n,std::numeric_limits<double>::quiet_NaN());
            ASSERT_EQ(matx_spgemm_numeric_batch_d(plan,2,2,x,2,q[1],b.data(),0,2*n,y.data(),2*n),MATX_OK);
            for(I k=0;k<4*n;++k) {
                EXPECT_EQ(result.indices[k%(2*n)],k%n);
                EXPECT_EQ(y[k],0.+x[k/n]*(repeat && k%n==0 ? 0. : double(k%n+1)));
                if(y[k]==0.) EXPECT_TRUE(!std::signbit(y[k]));
            }
            matx_spgemm_plan_destroy(&plan);
        }
    }
}

TEST(provider, spgemm_complex_exceptional_products)
{
    matx_int_t p[]{0,1}, j[]{0};
    matx_csr_pattern_t a{1,1,1,p,j};
    matx_spgemm_plan_t plan{};
    ASSERT_EQ(matx_spgemm_analyze(&a,&a,&plan),MATX_OK);
    using Z=std::complex<double>;
    using L=std::numeric_limits<double>;
    for(Z x : {Z(-0.,0.),Z(1.,-3.),Z(L::infinity(),1.),Z(L::max(),L::max()),Z(L::quiet_NaN(),1.)})
        for(Z y : {Z(0.,1.),Z(2.,2.),Z(1.,-1.)}) {
            matx_complex_d_t u{x.real(),x.imag()},v{y.real(),y.imag()},out{17.,18.};
            ASSERT_EQ(matx_spgemm_numeric_z(plan,1,&u,1,&v,1,&out),MATX_OK);
            Z ref=Z{}+x*y;
            auto same=[](double a,double b) {
                return std::isnan(b) ? std::isnan(a) : a==b && std::signbit(a)==std::signbit(b);
            };
            EXPECT_TRUE(same(out.real,ref.real()));
            EXPECT_TRUE(same(out.imag,ref.imag()));
        }
    matx_spgemm_plan_destroy(&plan);
}

TEST(provider, spgemm_team_scope_and_errors)
{
    auto job=[](void* ptr)->matx_status_t {
        ++*static_cast<int*>(ptr);
        if(matx_spgemm_set_threads(0,nullptr)!=MATX_ERR_INVALID_ARG) return MATX_OK;
        if(matx_spgemm_run_team(1,nullptr,0,[](void*){return MATX_OK;},nullptr)!=MATX_ERR_INVALID_ARG)
            return MATX_OK;
        return MATX_ERR_NOT_SUPPORTED;
    };
    int calls=0;
    for(int t : {-1,0,9})
        EXPECT_EQ(matx_spgemm_run_team(t,nullptr,0,job,&calls),MATX_ERR_INVALID_ARG);
    for(int spin : {-1,10001})
        EXPECT_EQ(matx_spgemm_run_team(1,nullptr,spin,job,&calls),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(matx_spgemm_run_team(1,nullptr,0,nullptr,nullptr),MATX_ERR_INVALID_ARG);
    EXPECT_EQ(calls,0);
    EXPECT_EQ(matx_spgemm_run_team(1,nullptr,0,job,&calls),MATX_ERR_NOT_SUPPORTED);
    EXPECT_EQ(calls,1);
    EXPECT_EQ(matx_spgemm_set_threads(0,nullptr),MATX_OK);
    auto check=[](void*)->matx_status_t {
        matx_int_t p[]{0,1,2},j[]{1,0};
        matx_csr_pattern_t a{2,2,2,p,j};
        matx_spgemm_plan_t plan{};
        auto status=matx_spgemm_analyze(&a,&a,&plan);
        if(status!=MATX_OK) return status;
        matx_complex_d_t x[]={{2,1},{1,-1}},out[2]{};
        for(int i=1;i<=64;++i){
            x[0].real=i;
            status=matx_spgemm_numeric_z(plan,2,x,2,x,2,out);
            if(status!=MATX_OK) break;
            for(auto z:out) if(z.real!=i+1||z.imag!=1-i) status=MATX_ERR_INVALID_ARG;
            if(status!=MATX_OK) break;
        }
        matx_spgemm_plan_destroy(&plan);
        return status;
    };
    auto invoke=[&]{
        auto rc=matx_spgemm_run_team(2,nullptr,100,check,nullptr);
        return rc==MATX_ERR_NOT_SUPPORTED?matx_spgemm_run_team(1,nullptr,0,check,nullptr):rc;
    };
    matx_status_t other{};
    std::thread worker([&]{other=invoke();});
    auto rc=invoke();
    worker.join();
    EXPECT_EQ(rc,MATX_OK);
    EXPECT_EQ(other,MATX_OK);
}
