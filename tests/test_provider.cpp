#include "matx_test_harness.h"
#include "matx/matx_backend.h"
#include "matx/matx_vec_compute.h"
#include "matx/matx_dense_compute.h"
#include "matx/matx_dense_solve.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_sparse_solve.h"
#include <cmath>
#include <complex>
#include <cstring>
#include <initializer_list>
#include <vector>
#include <thread>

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