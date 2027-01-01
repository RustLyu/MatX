#include <matx/matx_backend.h>
#include <matx/matx_dense_compute.h>
#include <matx/matx_vec_compute.h>
#include <matx/matx_sparse_compute.h>
#include <matx/matx_dense_solve.h>
#include <matx/matx_sparse_solve.h>
#include <matx/matx_phasor.h>
#include <matx/matx_sparse_edit.h>
#include <matx/matx_eigs.h>
#include <matx/matx_simulation.h>
#include <matx/matx_signal.h>
#include <matx/matx_control.h>
#include <matx/matx_optimization.h>
#include <matx/matx_reduction.h>
#include <matx/matx_block_sparse.h>
#include <cmath>
#include <cstdio>
#include <cstring>

int main()
{
    static_assert(sizeof(matx_int_t)*8 == EXPECTED_BITS);
    if (matx_backend_get_integer_size() != EXPECTED_BITS) return 4;
    auto alloc = matx_alloc_default();
    auto dense = matx_dense_linsolve_default(alloc);
    auto sparse = matx_sparse_linsolve_default(alloc);
    auto blas = matx_blas_default();
    auto vec = matx_vec_default();
    auto sp = matx_sparse_default();
    if (matx_csr_set_policy(MATX_SPARSE_OP_SPMV, MATX_CSR_AUTO) ||
        matx_csr_last_provider() != MATX_SPARSE_BACKEND_REFERENCE) return 41;
    {
        matx_int_t ptr[]{0,1}, col[]{0};
        matx_csr_pattern_t pattern{1,1,1,ptr,col}, result{};
        matx_spgemm_plan_t plan{};
        matx_compressed_d_t csr{};
        double value=3, product=0, batch[2]{};
        matx_spgemm_release_workspace();
        if (matx_spgemm_workspace_bytes() || matx_spgemm_set_threads(0,nullptr)) return 43;
        if (matx_spgemm_analyze(&pattern,&pattern,&plan) ||
            matx_spgemm_pattern(plan,&result) || result.nnz!=1 ||
            matx_spgemm_numeric_d(plan,1,&value,1,&value,1,&product) || product!=9 ||
            matx_spgemm_numeric_batch_d(plan,2,1,&value,0,1,&value,0,1,batch,1) ||
            batch[0]!=9 || batch[1]!=9 ||
            matx_spgemm_numeric_csr_d(plan,1,&value,1,&value,&csr) ||
            matx_spgemm_plan_destroy(&plan) || plan ||
            matx_compressed_d_destroy(&csr)) return 42;
    }
    std::puts(matx_backend_get_name());
    const char* sparse_name = matx_sparse_backend_name(sp.kind);
    std::printf("Sparse BLAS %s\n", sparse_name);
    if (std::strcmp(std::strcmp(EXPECTED_SPARSE, "NATIVE") ? EXPECTED_SPARSE : "REFERENCE",
                    sparse_name)) return 5;
    if (matx_sparse_kernel_provider(&sp, MATX_SPARSE_OP_SPGEMM) != sp.kind) return 6;
    {
        matx_int_t idx[]{0,1};
        double vals[]{2,4}, updated[]{4,2}, data[]{8,12,6,10};
        matx_coo_d_t a{};
        matx_dense_d_t rhs{};
        if (matx_coo_sparse_d_create(&alloc,&a,2,2,2,idx,idx,vals) ||
            matx_dense_d_wrap(&alloc,&rhs,2,2,2,MATX_ROW_MAJOR,data) ||
            matx_sparse_optimize_d(&sp,a) || matx_sparse_update_values_d(a,updated,2) ||
            matx_sptrsm_coo_d(&sp,MATX_LOWER,MATX_NO_TRANS,MATX_NON_UNIT_DIAG,a,rhs)) return 7;
        if (data[0]!=2 || data[1]!=3 || data[2]!=3 || data[3]!=5) return 8;
        if (sparse.vt.solve_ex_d) {
            matx_sparse_newton_plan_d_t plan{};
            matx_nonlinear_result_t result{};
            double x[]{0, 0};
            auto residual = [](void*, matx_int_t, const double* u, double* y) {
                y[0] = u[0] - 1;
                y[1] = u[1] - 2;
                return MATX_OK;
            };
            if (matx_sparse_newton_plan_create_d(&sparse,a,&plan) ||
                matx_sparse_newton_plan_solve_d(plan,residual,nullptr,nullptr,x,nullptr,&result) ||
                !result.converged || std::abs(x[1]-2)>1e-8 ||
                matx_sparse_newton_plan_destroy_d(&plan) || plan) return 44;
        }
        matx_sparse_pattern_t pattern{};
        matx_linear_operator_d_t op{};
        matx_eigs_options_t options{1,2,0,1e-10,MATX_EIG_LR,{},false};
        matx_eigs_result_t info{};
        matx_complex_d_t lambda{};
        double residual{};
        matx_vec_d_t v{};
        if (matx_sparse_pattern_create_d(a,&pattern) ||
            matx_operator_from_coo_d(a,&op) ||
            matx_operator_eigs_d(op,&options,&lambda,nullptr,&residual,&info) ||
            std::abs(lambda.real-4)>1e-10 || info.converged!=1 ||
            matx_vec_d_wrap(&alloc,&v,2,1,updated) ||
            matx_vec_reciprocal_d(v,v) || updated[0]!=0.25) return 9;
        double input[]{1, 0}, result[2]{};
        matx_step_options_t step{};
        if (matx_step_options_default(&step) ||
            matx_operator_expm_multiply_d(op, 0.25, input, result, 1e-12, 32) ||
            std::abs(result[0]-std::exp(1.0)) > 1e-10) return 10;
        auto decay = [](void*, matx_int_t, double, const double* x, double* y) {
            *y = -*x;
            return MATX_OK;
        };
        if (matx_ode_step_d(1, decay, nullptr, 0, 0.5, nullptr, 0, input, &step) ||
            std::abs(input[0]-0.6) > 1e-9) return 11;
        auto dae_residual = [](void*, matx_int_t, double, const double*, const double* dx, double* y) {
            *y = *dx;
            return MATX_OK;
        };
        matx_time_result_t timing{};
        double rate = 0;
        if (matx_dae_integrate_ex_d(1, dae_residual, nullptr, nullptr, nullptr, 0., 1., .5,
                                    1e-6, 1e-6, 1e-9, 10, input, &rate, &step, &timing)) return 40;
        matx_decomp_d_t qr{};
        auto status = matx_sparse_qr_factor_d(a, &qr);
        if (status == MATX_OK) {
            if (matx_sparse_factor_solve_d(qr, 1, vals, result) ||
                std::abs(result[0]-0.5)>1e-12 || std::abs(result[1]-2)>1e-12) return 12;
            matx_sparse_decomp_destroy_d(&qr);
        } else if (status != MATX_ERR_NOT_SUPPORTED) return 13;
        double coeff=-1, unit=1, answer=0;
        matx_complex_d_t bins[2]{};
        matx_int_t rank=0;
        matx_ls_result_t ls_info{};
        matx_bsr_d_t blocks{};
        if (matx_lyapunov_d(1,&coeff,&unit,&answer) || std::abs(answer-0.5)>1e-12 ||
            matx_rfft_d(2,vals,bins) || bins[0].real!=6 ||
            matx_weighted_lstsq_d(1,1,&unit,&coeff,nullptr,&answer,&rank) || rank!=1 ||
            matx_lsmr_d(op,vals,1e-10,10,result,&ls_info) || !ls_info.converged ||
            matx_bsr_create_d(a,2,&blocks) ||
            matx_spmv_bsr_d(1,blocks,result,0,result) ||
            std::abs(result[0]-2)>1e-9 || std::abs(result[1]-4)>1e-9) return 14;
        matx_bsr_destroy_d(&blocks);
        matx_vec_d_destroy(&alloc,v);
        matx_sparse_pattern_destroy(&pattern);
        matx_operator_destroy_d(&op);
        matx_dense_d_destroy(&alloc,rhs);
        matx_coo_sparse_d_destroy(&alloc,a);
    }
    matx_sparse_linsolve_backend_kind_t kinds[6]{};
    const auto count = matx_sparse_solver_list(kinds, 6);
    for (size_t i=0; i<count; ++i) {
        auto solver = matx_sparse_linsolve_by_type(kinds[i],alloc);
        matx_int_t indices[]{0,1};
        double values[]{2,4}, rhs[]{4,12}, x[2]{};
        matx_coo_d_t matrix{};
        matx_factor_sparse_d_t factor{};
        if (matx_coo_sparse_d_create(&alloc,&matrix,2,2,2,indices,indices,values)) return 2;
        auto status = matx_factor_csc_d(&solver,matrix,&factor);
        if (status == MATX_OK) status = matx_solve_csc_d_factor(&solver,&factor,rhs,x);
        matx_factor_csc_d_destroy(&solver,&factor);
        matx_coo_sparse_d_destroy(&alloc,matrix);
        if (status != MATX_OK || x[0]!=2 || x[1]!=3) return 3;
    }
    std::printf("Verified %zu LU backends\n", count);
    return std::strcmp(EXPECTED_BACKEND, matx_backend_get_name()) ||
           !dense.vt.factor_dense_d_i8 || !blas.vt.dgemm || !vec.vt.dscal ||
           !sp.vt.spmv_d_i8 ||
           (matx_sparse_solver_list(nullptr,0) && !sparse.vt.factor_csc_d_i8);
}
