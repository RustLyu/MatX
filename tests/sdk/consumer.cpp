#include <matx/matx_backend.h>
#include <matx/matx_dense_compute.h>
#include <matx/matx_vec_compute.h>
#include <matx/matx_sparse_compute.h>
#include <matx/matx_dense_solve.h>
#include <matx/matx_sparse_solve.h>
#include <cstdio>
#include <cstring>

int main()
{
    auto alloc = matx_alloc_default();
    auto dense = matx_dense_linsolve_default(alloc);
    auto sparse = matx_sparse_linsolve_default(alloc);
    auto blas = matx_blas_default();
    auto vec = matx_vec_default();
    auto sp = matx_sparse_default();
    std::puts(matx_backend_get_name());
    return std::strcmp(EXPECTED_BACKEND, matx_backend_get_name()) ||
           !dense.vt.factor_dense_d_i8 || !blas.vt.dgemm || !vec.vt.dscal ||
           !sp.vt.spmv_d_i8 ||
           (matx_sparse_solver_list(nullptr,0) && !sparse.vt.factor_csc_d_i8);
}
