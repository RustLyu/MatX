#include "matx_test_harness.h"

extern "C" {
#include "matx/matx_dense_solve.h"
#include "matx/matx_func.h"
#include "matx/matx_sparse_solve.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"
}

/* 4x4 identity-like sparse system: A = diag(2,2,2,2) in CSC */
TEST(solve, sparse_real_4x4_factor_solve)
{
    /*matx_int64_t col_ptr[5] = { 0, 1, 2, 3, 4 };
	matx_int64_t row_ind[4] = { 0, 1, 2, 3 };
	matx_double values[4] = { 2.0, 2.0, 2.0, 2.0 };
	matx_csc_d_i8_t A = { 4, 4, 4, col_ptr, row_ind, values };*/

    matx_alloc_t a = matx_alloc_default();
    matx_int64_t nnz = 4;
    matx_int64_t coo_rows[4] = {0, 1, 2, 3};
    matx_int64_t coo_cols[4] = {0, 1, 2, 3};
    matx_double coo_values[4] = {2.0, 2.0, 2.0, 2.0};

    matx_coo_d_i8_t coo_A = NULL;
    matx_coo_sparse_d_i8_create(&a, &coo_A, 4, 4, nnz, coo_rows, coo_cols, coo_values);
    auto alloc = matx_alloc_default();
    matx_csc_sparse_d_i8_create(&alloc, &coo_A->handle_csc, 4, 4, nnz);
    double b[4] = {4.0, 6.0, 8.0, 10.0};
    double x[4] = {0.0, 0.0, 0.0, 0.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_factor_sparse_d_i8_t F; // = NULL;
    F.reserved = NULL;
    matx_status_t st = matx_factor_csc_d_i8(&ls, coo_A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    //ASSERT_NE(F, nullptr);

    st = matx_solve_csc_d_i8_factor(&ls, &F, b, x);
    matx_factor_csc_d_i8_destroy(&ls, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 2.0, 1e-10);
    EXPECT_NEAR(x[1], 3.0, 1e-10);
    EXPECT_NEAR(x[2], 4.0, 1e-10);
    EXPECT_NEAR(x[3], 5.0, 1e-10);
    matx_coo_sparse_d_i8_destroy(&alloc, coo_A);
}

TEST(solve, sparse_real_4x4_solve_one_shot)
{
    matx_alloc_t a = matx_alloc_default();
    //matx_int64_t col_ptr[5] = { 0, 1, 2, 3, 4 };
    //matx_int64_t row_ind[4] = { 0, 1, 2, 3 };
    //matx_double values[4] = { 2.0, 2.0, 2.0, 2.0 };
    //matx_csc_d_i8_t A = { 4, 4, 4, col_ptr, row_ind, values };
    matx_int64_t nnz = 4;
    matx_int64_t coo_rows[4] = {0, 1, 2, 3};
    matx_int64_t coo_cols[4] = {0, 1, 2, 3};
    matx_double coo_values[4] = {2.0, 2.0, 2.0, 2.0};

    matx_coo_d_i8_t coo_A = NULL;
    matx_coo_sparse_d_i8_create(&a, &coo_A, 4, 4, nnz, coo_rows, coo_cols, coo_values);
    auto alloc = matx_alloc_default();
    matx_csc_sparse_d_i8_create(&alloc, &coo_A->handle_csc, 4, 4, nnz);

    double b[4] = {2.0, 4.0, 6.0, 8.0};
    double x[4] = {0.0, 0.0, 0.0, 0.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_solve_csc_d_i8(&ls, coo_A, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[1], 2.0, 1e-10);
    EXPECT_NEAR(x[2], 3.0, 1e-10);
    EXPECT_NEAR(x[3], 4.0, 1e-10);
    matx_coo_sparse_d_i8_destroy(&alloc, coo_A);
}

TEST(solve, dense_real_4x4_factor_solve)
{
    matx_alloc_t a = matx_alloc_default();
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    /* Simple 4x4: identity * 2 */
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            A->data[i + j * 4] = (i == j) ? 2.0 : 0.0;

    double b[4] = {2.0, 4.0, 6.0, 8.0};
    double x[4] = {0.0, 0.0, 0.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_factor_dense_d_i8_t* F = NULL;
    matx_status_t st = matx_factor_dense_d_i8(&ls, A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    ASSERT_NE(F, nullptr);

    st = matx_solve_dense_d_i8_factor(&ls, F, b, x);
    matx_factor_dense_d_i8_destroy(&ls, F);
    matx_dense_d_i8_destroy(&a, A);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[1], 2.0, 1e-10);
    EXPECT_NEAR(x[2], 3.0, 1e-10);
    EXPECT_NEAR(x[3], 4.0, 1e-10);
}

TEST(solve, dense_real_4x4_solve_one_shot)
{
    matx_alloc_t a = matx_alloc_default();
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            A->data[i + j * 4] = (i == j) ? 3.0 : 0.0;

    double b[4] = {3.0, 6.0, 9.0, 12.0};
    double x[4] = {0.0, 0.0, 0.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_solve_dense_d_i8(&ls, A, b, x);
    matx_dense_d_i8_destroy(&a, A);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 1.0, 1e-10);
    EXPECT_NEAR(x[3], 4.0, 1e-10);
}

TEST(solve, dense_complex_4x4_factor_solve)
{
    matx_alloc_t a = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &A, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            A->data[i + j * 4].real = (i == j) ? 2.0 : 0.0;
            A->data[i + j * 4].imag = 0.0;
        }
    }

    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &b, NULL, 4), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 4), MATX_OK);
    b->data[0] = {4.0, 0.0};
    b->data[1] = {6.0, 0.0};
    b->data[2] = {8.0, 0.0};
    b->data[3] = {10.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_factor_dense_z_i8_t* F = NULL;
    matx_status_t st = matx_factor_dense_z_i8(&ls, A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_dense_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);

    st = matx_solve_dense_z_i8_factor(&ls, F, b, x);
    matx_factor_dense_z_i8_destroy(&ls, F);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 2.0, 1e-10);
    EXPECT_NEAR(x->data[3].real, 5.0, 1e-10);

    matx_vec_z_i8_destroy(&a, b);
    matx_vec_z_i8_destroy(&a, x);
    matx_dense_z_i8_destroy(&a, A);
}

TEST(solve, dense_real_small_lu_row_major_pivot)
{
    matx_alloc_t alloc = matx_alloc_default();
    double matrix_values[9] = {0.0, 2.0, 1.0,
                               1.0, 1.0, 0.0,
                               2.0, 0.0, 1.0};
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&alloc, &A, MATX_ROW_MAJOR, 3, 3,
                                     matrix_values), MATX_OK);
    const double rhs[3] = {7.0, 3.0, 5.0};
    double solution[3] = {0.0, 0.0, 0.0};
    matx_dense_linsolve_t solver = matx_dense_linsolve_default(matx_alloc_default());
    matx_factor_dense_d_i8_t* factor = NULL;
    matx_status_t status = matx_factor_dense_d_i8(&solver, A, &factor);
    if (status == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&alloc, A);
        return;
    }
    ASSERT_EQ(status, MATX_OK);
    status = matx_solve_dense_d_i8_factor(&solver, factor, rhs, solution);
    ASSERT_EQ(status, MATX_OK);
    EXPECT_NEAR(solution[0], 1.0, 1e-12);
    EXPECT_NEAR(solution[1], 2.0, 1e-12);
    EXPECT_NEAR(solution[2], 3.0, 1e-12);

    double in_place[3] = {7.0, 3.0, 5.0};
    status = matx_solve_dense_d_i8_factor(&solver, factor, in_place, in_place);
    EXPECT_EQ(status, MATX_OK);
    EXPECT_NEAR(in_place[0], 1.0, 1e-12);
    EXPECT_NEAR(in_place[1], 2.0, 1e-12);
    EXPECT_NEAR(in_place[2], 3.0, 1e-12);
    matx_factor_dense_d_i8_destroy(&solver, factor);
    matx_dense_d_i8_destroy(&alloc, A);
}

TEST(solve, dense_complex_small_lu_row_major_pivot)
{
    matx_alloc_t alloc = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&alloc, &A, MATX_ROW_MAJOR, 3, 3, NULL), MATX_OK);
    const matx_complex_d_t matrix_values[9] = {
        {0.0, 0.0}, {2.0, 1.0}, {0.0, 0.0},
        {1.0, 0.0}, {1.0, 0.0}, {0.0, 0.0},
        {0.0, 0.0}, {0.0, 0.0}, {2.0, -1.0}};
    for (size_t i = 0; i < 9; ++i) A->data[i] = matrix_values[i];

    matx_vec_z_i8_t rhs = NULL, solution = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &rhs, NULL, 3), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &solution, NULL, 3), MATX_OK);
    rhs->data[0] = {5.0, 0.0};
    rhs->data[1] = {3.0, -0.5};
    rhs->data[2] = {6.25, -2.5};
    matx_dense_linsolve_t solver = matx_dense_linsolve_default(matx_alloc_default());
    matx_factor_dense_z_i8_t* factor = NULL;
    matx_status_t status = matx_factor_dense_z_i8(&solver, A, &factor);
    if (status == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&alloc, rhs);
        matx_vec_z_i8_destroy(&alloc, solution);
        matx_dense_z_i8_destroy(&alloc, A);
        return;
    }
    ASSERT_EQ(status, MATX_OK);
    status = matx_solve_dense_z_i8_factor(&solver, factor, rhs, solution);
    ASSERT_EQ(status, MATX_OK);
    EXPECT_NEAR(solution->data[0].real, 1.0, 1e-12);
    EXPECT_NEAR(solution->data[0].imag, 0.5, 1e-12);
    EXPECT_NEAR(solution->data[1].real, 2.0, 1e-12);
    EXPECT_NEAR(solution->data[1].imag, -1.0, 1e-12);
    EXPECT_NEAR(solution->data[2].real, 3.0, 1e-12);
    EXPECT_NEAR(solution->data[2].imag, 0.25, 1e-12);

    status = matx_solve_dense_z_i8_factor(&solver, factor, rhs, rhs);
    EXPECT_EQ(status, MATX_OK);
    EXPECT_NEAR(rhs->data[0].real, 1.0, 1e-12);
    EXPECT_NEAR(rhs->data[0].imag, 0.5, 1e-12);
    EXPECT_NEAR(rhs->data[1].real, 2.0, 1e-12);
    EXPECT_NEAR(rhs->data[1].imag, -1.0, 1e-12);
    EXPECT_NEAR(rhs->data[2].real, 3.0, 1e-12);
    EXPECT_NEAR(rhs->data[2].imag, 0.25, 1e-12);
    matx_factor_dense_z_i8_destroy(&solver, factor);
    matx_vec_z_i8_destroy(&alloc, rhs);
    matx_vec_z_i8_destroy(&alloc, solution);
    matx_dense_z_i8_destroy(&alloc, A);
}

TEST(solve, sparse_complex_4x4_factor_solve)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int64_t nnz = 4;
    matx_int64_t coo_rows[4] = {0, 1, 2, 3};
    matx_int64_t coo_cols[4] = {0, 1, 2, 3};
    matx_complex_d_t coo_values[4] = {{2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}};

    matx_coo_z_i8_t coo_A = NULL;
    matx_coo_sparse_z_i8_create(&a, &coo_A, 4, 4, nnz, coo_rows, coo_cols, coo_values);
    auto alloc = matx_alloc_default();
    matx_csc_sparse_z_i8_create(&alloc, &coo_A->handle_csc, 4, 4, nnz);

    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &b, NULL, 4), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &x, NULL, 4), MATX_OK);
    b->data[0] = {4.0, 0.0};
    b->data[1] = {6.0, 0.0};
    b->data[2] = {8.0, 0.0};
    b->data[3] = {10.0, 0.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_factor_sparse_z_i8_t F;
    F.reserved = NULL;
    matx_status_t st = matx_factor_csc_z_i8(&ls, coo_A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&alloc, b);
        matx_vec_z_i8_destroy(&alloc, x);
        //matx_csc_sparse_z_i8_destroy(coo_A->handle_csc, &alloc);
        matx_coo_sparse_z_i8_destroy(&alloc, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);

    st = matx_solve_csc_z_i8_factor(&ls, &F, b, x);
    matx_factor_csc_z_i8_destroy(&ls, &F);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 2.0, 1e-10);
    EXPECT_NEAR(x->data[3].real, 5.0, 1e-10);

    matx_vec_z_i8_destroy(&alloc, b);
    matx_vec_z_i8_destroy(&alloc, x);
    matx_coo_sparse_z_i8_destroy(&alloc, coo_A);
}

TEST(solve, sparse_complex_factor_solve_strided_vectors)
{
    matx_alloc_t alloc = matx_alloc_default();
    matx_int64_t rows[2] = {0, 1};
    matx_int64_t columns[2] = {0, 1};
    matx_complex_d_t values[2] = {{2.0, 0.0}, {4.0, 0.0}};
    matx_coo_z_i8_t matrix = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &matrix, 2, 2, 2,
                                          rows, columns, values), MATX_OK);

    matx_complex_d_t rhs_storage[3] = {{2.0, 2.0}, {0.0, 0.0}, {8.0, -2.0}};
    matx_complex_d_t solution_storage[3] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    matx_vec_z_i8_t rhs = NULL, solution = NULL;
    ASSERT_EQ(matx_vec_z_i8_wrap(&alloc, &rhs, 2, 2, rhs_storage), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_wrap(&alloc, &solution, 2, 2, solution_storage), MATX_OK);

    auto direct = matx_sparse_linsolve_default(alloc);
    solution_storage[1] = {42, -7};
    auto direct_status = matx_solve_csc_z_i8(&direct, matrix, rhs, solution);
    if (direct_status != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(direct_status, MATX_OK);
        EXPECT_NEAR(solution_storage[2].real, 2.0, 1e-12);
        EXPECT_NEAR(solution_storage[2].imag, -0.5, 1e-12);
        EXPECT_EQ(solution_storage[1].real, 42.0);
        EXPECT_EQ(solution_storage[1].imag, -7.0);
        solution_storage[0] = solution_storage[2] = {0, 0};
    }

    const matx_sparse_linsolve_backend_kind_t backends[] = {
        MATX_LINSOLVE_BACKEND_UMFPACK,
        MATX_LINSOLVE_BACKEND_CXSPARSE,
        MATX_LINSOLVE_BACKEND_SUPERLU,
        MATX_LINSOLVE_BACKEND_MUMPS,
        MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU};
    int supported_backends = 0;
    for (matx_sparse_linsolve_backend_kind_t kind : backends) {
        matx_sparse_linsolve_t solver = matx_sparse_linsolve_by_type(kind, alloc);
        matx_factor_sparse_z_i8_t factor{};
        matx_status_t status = matx_factor_csc_z_i8(&solver, matrix, &factor);
        if (status == MATX_ERR_NOT_SUPPORTED) continue;
        ASSERT_EQ(status, MATX_OK);
        if (kind == MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU) {
            solution->n = 1;
            EXPECT_EQ(matx_solve_csc_z_i8_factor(&solver, &factor, rhs, solution),
                      MATX_ERR_INVALID_ARG);
            solution->n = 2;
        }
        status = matx_solve_csc_z_i8_factor(&solver, &factor, rhs, solution);
        matx_factor_csc_z_i8_destroy(&solver, &factor);
        ASSERT_EQ(status, MATX_OK);
        ++supported_backends;
        EXPECT_NEAR(solution_storage[0].real, 1.0, 1e-12);
        EXPECT_NEAR(solution_storage[0].imag, 1.0, 1e-12);
        EXPECT_NEAR(solution_storage[2].real, 2.0, 1e-12);
        EXPECT_NEAR(solution_storage[2].imag, -0.5, 1e-12);
        solution_storage[0] = {0.0, 0.0};
        solution_storage[2] = {0.0, 0.0};
    }
    EXPECT_TRUE(supported_backends >= 1);

    matx_vec_z_i8_destroy(&alloc, solution);
    matx_vec_z_i8_destroy(&alloc, rhs);
    matx_coo_sparse_z_i8_destroy(&alloc, matrix);
}

// ---- Cholesky tests ----
TEST(solve, chol_d_i8_3x3)
{
    // A = [[4,2,0],[2,5,2],[0,2,5]] — symmetric positive definite
    matx_alloc_t a = matx_alloc_default();
    double Adata[9] = {4, 2, 0, 2, 5, 2, 0, 2, 5};
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_ROW_MAJOR, 3, 3, Adata), MATX_OK);
    double b[3] = {8.0, 16.0, 14.0};
    double x[3] = {0.0, 0.0, 0.0};
    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_solve_chol_d_i8_oneshot(&ls, A, MATX_UPPER, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 1.0, 1e-9);
    EXPECT_NEAR(x[1], 2.0, 1e-9);
    EXPECT_NEAR(x[2], 2.0, 1e-9);
    matx_dense_d_i8_destroy(&a, A);
}

// ---- GELS tests ----

TEST(solve, gels_d_i8_overdetermined)
{
    // 3x2 overdetermined system: A*x = b, least squares
    matx_alloc_t a = matx_alloc_default();
    // A = [[1,1],[1,2],[1,3]], b = [6,5,7] => x ~ [5, 0.5]
    double Adata[6] = {1, 1, 1, 2, 1, 3};
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_ROW_MAJOR, 3, 2, Adata), MATX_OK);
    double b[3] = {6.0, 5.0, 7.0};
    double x[2] = {0.0, 0.0};
    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_gels_d_i8(&ls, A, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    // least squares solution: x[0]=5, x[1]=0.5
    EXPECT_NEAR(x[0], 5.0, 1e-8);
    EXPECT_NEAR(x[1], 0.5, 1e-8);
    matx_dense_d_i8_destroy(&a, A);
}

// ---- SYEV tests ----

TEST(solve, syev_d_i8_2x2)
{
    // A = [[2,1],[1,2]], eigenvalues = {1, 3}
    matx_alloc_t a = matx_alloc_default();
    double Adata[4] = {2, 1, 1, 2};
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_ROW_MAJOR, 2, 2, Adata), MATX_OK);
    matx_vec_d_i8_t evals = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &evals, NULL, 2), MATX_OK);
    matx_dense_d_i8_t evecs = NULL;
    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_syev_d_i8(&ls, A, evals, &evecs);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&a, A);
        matx_vec_d_i8_destroy(&a, evals);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(evals->data[0], 1.0, 1e-9);
    EXPECT_NEAR(evals->data[1], 3.0, 1e-9);
    ASSERT_NE(evecs, nullptr);
    matx_dense_d_i8_destroy(&ls.alloc, evecs);
    matx_dense_d_i8_destroy(&a, A);
    matx_vec_d_i8_destroy(&a, evals);
}

// ---- GESVD tests ----

TEST(solve, gesvd_d_i8_2x2)
{
    // A = [[3,0],[0,2]], singular values = {3, 2}
    matx_alloc_t a = matx_alloc_default();
    double Adata[4] = {3, 0, 0, 2};
    matx_dense_d_i8_t A = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &A, MATX_ROW_MAJOR, 2, 2, Adata), MATX_OK);
    matx_vec_d_i8_t S = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &S, NULL, 2), MATX_OK);
    matx_dense_d_i8_t U = NULL, Vt = NULL;
    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_gesvd_d_i8(&ls, A, S, &U, &Vt);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_d_i8_destroy(&a, A);
        matx_vec_d_i8_destroy(&a, S);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(S->data[0], 3.0, 1e-9);
    EXPECT_NEAR(S->data[1], 2.0, 1e-9);
    ASSERT_NE(U, nullptr);
    ASSERT_NE(Vt, nullptr);
    matx_dense_d_i8_destroy(&ls.alloc, U);
    matx_dense_d_i8_destroy(&ls.alloc, Vt);
    matx_dense_d_i8_destroy(&a, A);
    matx_vec_d_i8_destroy(&a, S);
}

TEST(solve, dense_complex_4x4_solve_one_shot)
{
    matx_alloc_t a = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &A, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j) {
            A->data[i + j * 4].real = (i == j) ? 3.0 : 0.0;
            A->data[i + j * 4].imag = 0.0;
        }

    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &b, NULL, 4), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 4), MATX_OK);
    b->data[0] = {3.0, 0.0};
    b->data[1] = {6.0, 0.0};
    b->data[2] = {9.0, 0.0};
    b->data[3] = {12.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_solve_dense_z_i8(&ls, A, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_dense_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 1.0, 1e-10);
    EXPECT_NEAR(x->data[3].real, 4.0, 1e-10);

    matx_vec_z_i8_destroy(&a, b);
    matx_vec_z_i8_destroy(&a, x);
    matx_dense_z_i8_destroy(&a, A);
}

TEST(solve, sparse_complex_4x4_solve_one_shot)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int64_t nnz = 4;
    matx_int64_t coo_rows[4] = {0, 1, 2, 3};
    matx_int64_t coo_cols[4] = {0, 1, 2, 3};
    matx_complex_d_t coo_values[4] = {{2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}, {2.0, 0.0}};

    matx_coo_z_i8_t coo_A = NULL;
    matx_coo_sparse_z_i8_create(&a, &coo_A, 4, 4, nnz, coo_rows, coo_cols, coo_values);
    auto alloc = matx_alloc_default();
    matx_csc_sparse_z_i8_create(&alloc, &coo_A->handle_csc, 4, 4, nnz);

    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &b, NULL, 4), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&alloc, &x, NULL, 4), MATX_OK);
    b->data[0] = {2.0, 0.0};
    b->data[1] = {4.0, 0.0};
    b->data[2] = {6.0, 0.0};
    b->data[3] = {8.0, 0.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_solve_csc_z_i8(&ls, coo_A, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&alloc, b);
        matx_vec_z_i8_destroy(&alloc, x);
        matx_coo_sparse_z_i8_destroy(&alloc, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 1.0, 1e-10);
    EXPECT_NEAR(x->data[1].real, 2.0, 1e-10);
    EXPECT_NEAR(x->data[2].real, 3.0, 1e-10);
    EXPECT_NEAR(x->data[3].real, 4.0, 1e-10);

    matx_vec_z_i8_destroy(&alloc, b);
    matx_vec_z_i8_destroy(&alloc, x);
    matx_coo_sparse_z_i8_destroy(&alloc, coo_A);
}

TEST(solve, chol_z_i8_3x3)
{
    // A = [[4,2,0],[2,5,2],[0,2,5]] — Hermitian positive definite (all real)
    matx_alloc_t a = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &A, MATX_ROW_MAJOR, 3, 3, NULL), MATX_OK);
    double Adata[9] = {4, 2, 0, 2, 5, 2, 0, 2, 5};
    for (int i = 0; i < 9; ++i) {
        A->data[i].real = Adata[i];
        A->data[i].imag = 0.0;
    }
    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &b, NULL, 3), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 3), MATX_OK);
    b->data[0] = {8.0, 0.0};
    b->data[1] = {16.0, 0.0};
    b->data[2] = {14.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_factor_dense_z_i8_t* F = NULL;
    matx_status_t st = matx_factor_chol_z_i8(&ls, A, MATX_UPPER, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_dense_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    st = matx_solve_chol_z_i8(&ls, F, b, x);
    matx_factor_dense_z_i8_destroy(&ls, F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_dense_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 1.0, 1e-9);
    EXPECT_NEAR(x->data[1].real, 2.0, 1e-9);
    EXPECT_NEAR(x->data[2].real, 2.0, 1e-9);

    matx_vec_z_i8_destroy(&a, b);
    matx_vec_z_i8_destroy(&a, x);
    matx_dense_z_i8_destroy(&a, A);
}

TEST(solve, gels_z_i8_overdetermined)
{
    // 3x2 overdetermined: A*x = b, least squares
    matx_alloc_t a = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &A, MATX_ROW_MAJOR, 3, 2, NULL), MATX_OK);
    double Adata[6] = {1, 1, 1, 2, 1, 3};
    for (int i = 0; i < 6; ++i) {
        A->data[i].real = Adata[i];
        A->data[i].imag = 0.0;
    }
    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &b, NULL, 3), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 2), MATX_OK);
    b->data[0] = {6.0, 0.0};
    b->data[1] = {5.0, 0.0};
    b->data[2] = {7.0, 0.0};

    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_gels_z_i8(&ls, A, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_dense_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 5.0, 1e-8);
    EXPECT_NEAR(x->data[1].real, 0.5, 1e-8);

    matx_vec_z_i8_destroy(&a, b);
    matx_vec_z_i8_destroy(&a, x);
    matx_dense_z_i8_destroy(&a, A);
}

TEST(solve, gesvd_z_i8_2x2)
{
    // A = [[3,0],[0,2]], singular values = {3, 2}
    matx_alloc_t a = matx_alloc_default();
    matx_dense_z_i8_t A = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &A, MATX_ROW_MAJOR, 2, 2, NULL), MATX_OK);
    A->data[0] = {3, 0};
    A->data[1] = {0, 0};
    A->data[2] = {0, 0};
    A->data[3] = {2, 0};

    matx_vec_d_i8_t S = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &S, NULL, 2), MATX_OK);
    matx_dense_z_i8_t U = NULL, Vt = NULL;
    matx_dense_linsolve_t ls = matx_dense_linsolve_default(matx_alloc_default());
    matx_status_t st = matx_gesvd_z_i8(&ls, A, S, &U, &Vt);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_dense_z_i8_destroy(&a, A);
        matx_vec_d_i8_destroy(&a, S);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(S->data[0], 3.0, 1e-9);
    EXPECT_NEAR(S->data[1], 2.0, 1e-9);
    ASSERT_NE(U, nullptr);
    ASSERT_NE(Vt, nullptr);
    matx_dense_z_i8_destroy(&ls.alloc, U);
    matx_dense_z_i8_destroy(&ls.alloc, Vt);
    matx_dense_z_i8_destroy(&a, A);
    matx_vec_d_i8_destroy(&a, S);
}

// ---- Phase 3: Complex sparse Cholesky ----

TEST(solve, sparse_complex_chol_coo_factor_solve)
{
    matx_alloc_t a = matx_alloc_default();
    // 2x2 HPD: [[4, 1+i], [1-i, 3]]
    // Cholesky: L = [[2, 0], [(1-i)/2, sqrt(3-|1-i|^2/4)]]
    matx_int64_t nnz = 4;
    matx_int64_t rows[4] = {0, 1, 0, 1};
    matx_int64_t cols[4] = {0, 0, 1, 1};
    matx_complex_d_t vals[4] = {{4.0, 0.0}, {1.0, -1.0}, {1.0, 1.0}, {3.0, 0.0}};
    matx_coo_z_i8_t coo_A = NULL;
    matx_coo_sparse_z_i8_create(&a, &coo_A, 2, 2, nnz, rows, cols, vals);

    matx_vec_z_i8_t b = NULL, x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &b, NULL, 2), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 2), MATX_OK);
    // b = A * [1, 1]^T = [4+(1+i)=5+i, (1-i)+3=4-i]
    b->data[0] = {5.0, 1.0};
    b->data[1] = {4.0, -1.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_factor_sparse_z_i8_t F;
    F.reserved = NULL;
    matx_status_t st = matx_factor_chol_coo_z_i8(&ls, coo_A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_coo_sparse_z_i8_destroy(&a, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);

    st = matx_solve_chol_coo_z_i8_factor(&ls, &F, b, x);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_factor_chol_coo_z_i8_destroy(&ls, &F);
        matx_vec_z_i8_destroy(&a, b);
        matx_vec_z_i8_destroy(&a, x);
        matx_coo_sparse_z_i8_destroy(&a, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 1.0, 1e-8);
    EXPECT_NEAR(x->data[0].imag, 0.0, 1e-8);
    EXPECT_NEAR(x->data[1].real, 1.0, 1e-8);
    EXPECT_NEAR(x->data[1].imag, 0.0, 1e-8);

    matx_factor_chol_coo_z_i8_destroy(&ls, &F);
    matx_vec_z_i8_destroy(&a, b);
    matx_vec_z_i8_destroy(&a, x);
    matx_coo_sparse_z_i8_destroy(&a, coo_A);
}

// ---- Phase 3: Numeric refactorization ----

TEST(solve, refactor_csc_d_i8)
{
    matx_alloc_t a = matx_alloc_default();
    // 3x3 diagonal: [[2, 0, 0], [0, 3, 0], [0, 0, 4]]
    matx_int64_t rows[3] = {0, 1, 2};
    matx_int64_t cols[3] = {0, 1, 2};
    matx_double vals[3] = {2.0, 3.0, 4.0};
    matx_coo_d_i8_t coo_A = NULL;
    matx_coo_sparse_d_i8_create(&a, &coo_A, 3, 3, 3, rows, cols, vals);

    double b[3] = {4.0, 9.0, 16.0};
    double x[3] = {0.0, 0.0, 0.0};

    matx_sparse_linsolve_t ls = matx_sparse_linsolve_default(matx_alloc_default());
    matx_factor_sparse_d_i8_t F;
    F.reserved = NULL;
    matx_status_t st = matx_factor_csc_d_i8(&ls, coo_A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&a, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);

    // Solve with original values
    st = matx_solve_csc_d_i8_factor(&ls, &F, b, x);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 2.0, 1e-10);  // 4/2 = 2
    EXPECT_NEAR(x[1], 3.0, 1e-10);  // 9/3 = 3
    EXPECT_NEAR(x[2], 4.0, 1e-10);  // 16/4 = 4

    // Update matrix values (same structure)
    coo_A->values[0] = 4.0;  // was 2.0
    coo_A->values[1] = 6.0;  // was 3.0
    coo_A->values[2] = 8.0;  // was 4.0

    // Refactorize
    st = matx_refactor_csc_d_i8(&ls, coo_A, &F);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_factor_csc_d_i8_destroy(&ls, &F);
        matx_coo_sparse_d_i8_destroy(&a, coo_A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);

    // Solve again with updated b: [4, 9, 16] / new diag
    x[0] = x[1] = x[2] = 0.0;
    st = matx_solve_csc_d_i8_factor(&ls, &F, b, x);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x[0], 1.0, 1e-10);  // 4/4 = 1
    EXPECT_NEAR(x[1], 1.5, 1e-10);  // 9/6 = 1.5
    EXPECT_NEAR(x[2], 2.0, 1e-10);  // 16/8 = 2

    matx_factor_csc_d_i8_destroy(&ls, &F);
    matx_coo_sparse_d_i8_destroy(&a, coo_A);
}

TEST(solve, mixed_layout_mrhs_d)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_dense_linsolve_default(alloc);
    const matx_layout_t layouts[] = {MATX_ROW_MAJOR, MATX_COL_MAJOR};
    for (auto layout : layouts) {
        auto rhs_layout = layout == MATX_COL_MAJOR ? MATX_ROW_MAJOR : MATX_COL_MAJOR;
        matx_dense_d_i8_t A = nullptr, B = nullptr, X = nullptr;
        ASSERT_EQ(matx_dense_d_i8_create(&alloc, &A, layout, 2, 2, nullptr), MATX_OK);
        ASSERT_EQ(matx_dense_d_i8_create(&alloc, &B, rhs_layout, 2, 3, nullptr), MATX_OK);
        A->data[0] = 4;
        A->data[1] = 1;
        A->data[2] = 1;
        A->data[3] = 3;
        for (int i = 0; i < 6; ++i)
            B->data[i] = i + 1.0;
        for (int chol = 0; chol <= 1; ++chol) {
            matx_factor_dense_d_i8_t* F = nullptr;
            auto st = chol ? matx_factor_chol_d_i8(&ls, A, MATX_LOWER, &F)
                           : matx_factor_dense_d_i8(&ls, A, &F);
            ASSERT_EQ(st, MATX_OK);
            st = chol ? matx_solve_chol_d_i8_factor_mrhs(&ls, F, B, &X)
                      : matx_solve_dense_d_i8_factor_mrhs(&ls, F, B, &X);
            matx_factor_dense_d_i8_destroy(&ls, F);
            ASSERT_EQ(st, MATX_OK);
            ASSERT_EQ(X->layout, rhs_layout);
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    int idx = rhs_layout == MATX_ROW_MAJOR ? r * 3 + c : c * 2 + r;
                    double sum = 0;
                    for (int k = 0; k < 2; ++k) {
                        auto a = A->data[layout == MATX_ROW_MAJOR ? r * 2 + k : k * 2 + r];
                        auto x = X->data[rhs_layout == MATX_ROW_MAJOR ? k * 3 + c : c * 2 + k];
                        sum += a * x;
                    }
                    EXPECT_NEAR(sum, idx + 1.0, 1e-12);
                }
            }
        }
        matx_dense_d_i8_destroy(&alloc, A);
        matx_dense_d_i8_destroy(&alloc, B);
        matx_dense_d_i8_destroy(&alloc, X);
    }
}

TEST(solve, mixed_layout_mrhs_z)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_dense_linsolve_default(alloc);
    const matx_layout_t layouts[] = {MATX_ROW_MAJOR, MATX_COL_MAJOR};
    for (auto layout : layouts) {
        auto rhs_layout = layout == MATX_COL_MAJOR ? MATX_ROW_MAJOR : MATX_COL_MAJOR;
        matx_dense_z_i8_t A = nullptr, B = nullptr, X = nullptr;
        ASSERT_EQ(matx_dense_z_i8_create(&alloc, &A, layout, 2, 2, nullptr), MATX_OK);
        ASSERT_EQ(matx_dense_z_i8_create(&alloc, &B, rhs_layout, 2, 3, nullptr), MATX_OK);
        A->data[0] = {4, 0};
        A->data[1] = {1, 1};
        A->data[2] = {1, -1};
        A->data[3] = {3, 0};
        for (int i = 0; i < 6; ++i)
            B->data[i] = {i + 1.0, 0.5};
        for (int chol = 0; chol <= 1; ++chol) {
            matx_factor_dense_z_i8_t* F = nullptr;
            auto st = chol ? matx_factor_chol_z_i8(&ls, A, MATX_LOWER, &F)
                           : matx_factor_dense_z_i8(&ls, A, &F);
            ASSERT_EQ(st, MATX_OK);
            st = chol ? matx_solve_chol_z_i8_factor_mrhs(&ls, F, B, &X)
                      : matx_solve_dense_z_i8_factor_mrhs(&ls, F, B, &X);
            matx_factor_dense_z_i8_destroy(&ls, F);
            ASSERT_EQ(st, MATX_OK);
            ASSERT_EQ(X->layout, rhs_layout);
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < 3; ++c) {
                    int idx = rhs_layout == MATX_ROW_MAJOR ? r * 3 + c : c * 2 + r;
                    matx_complex_d_t sum{};
                    for (int k = 0; k < 2; ++k) {
                        auto a = A->data[layout == MATX_ROW_MAJOR ? r * 2 + k : k * 2 + r];
                        auto x = X->data[rhs_layout == MATX_ROW_MAJOR ? k * 3 + c : c * 2 + k];
                        sum.real += a.real * x.real - a.imag * x.imag;
                        sum.imag += a.real * x.imag + a.imag * x.real;
                    }
                    EXPECT_NEAR(sum.real, idx + 1.0, 1e-12);
                    EXPECT_NEAR(sum.imag, 0.5, 1e-12);
                }
            }
        }
        matx_dense_z_i8_destroy(&alloc, A);
        matx_dense_z_i8_destroy(&alloc, B);
        matx_dense_z_i8_destroy(&alloc, X);
    }
}

TEST(solve, klu_failed_refactor_preserves_factor)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, alloc);
    matx_int64_t idx[] = {0, 1};
    double vals[] = {2, 3}, b[] = {4, 9}, x[2] = {};
    matx_coo_d_i8_t A = nullptr;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, 2, 2, 2, idx, idx, vals), MATX_OK);
    matx_factor_sparse_d_i8_t F{};
    auto st = matx_factor_csc_d_i8(&ls, A, &F);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        A->values[1] = 0;
        ASSERT_NE(matx_refactor_csc_d_i8(&ls, A, &F), MATX_OK);
        ASSERT_EQ(matx_solve_csc_d_i8_factor(&ls, &F, b, x), MATX_OK);
        EXPECT_NEAR(x[0], 2.0, 1e-12);
        EXPECT_NEAR(x[1], 3.0, 1e-12);
        matx_factor_csc_d_i8_destroy(&ls, &F);
        EXPECT_EQ(F.reserved, nullptr);
    }
    matx_coo_sparse_d_i8_destroy(&alloc, A);
}

TEST(solve, cholmod_rejects_indefinite)
{
    auto alloc = matx_alloc_default();
    auto ls = matx_sparse_linsolve_by_type(MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU, alloc);
    matx_int64_t idx[] = {0, 1};
    double vals[] = {2, -1};
    matx_complex_d_t zvals[] = {{2, 0}, {-1, 0}};
    matx_coo_d_i8_t A = nullptr;
    matx_coo_z_i8_t Z = nullptr;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, 2, 2, 2, idx, idx, vals), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &Z, 2, 2, 2, idx, idx, zvals), MATX_OK);
    matx_factor_sparse_d_i8_t F{};
    matx_factor_sparse_z_i8_t G{};
    if (ls.vt.factor_chol_csc_d_i8)
        EXPECT_EQ(matx_factor_chol_coo_d_i8(&ls, A, &F), MATX_ERR_INTERNAL);
    if (ls.vt.factor_chol_csc_z_i8)
        EXPECT_EQ(matx_factor_chol_coo_z_i8(&ls, Z, &G), MATX_ERR_INTERNAL);
    EXPECT_EQ(F.reserved, nullptr);
    EXPECT_EQ(G.reserved, nullptr);
    matx_coo_sparse_d_i8_destroy(&alloc, A);
    matx_coo_sparse_z_i8_destroy(&alloc, Z);
}

TEST(solve, refactor_pattern_and_rollback)
{
    auto a = matx_alloc_default();
    const matx_sparse_linsolve_backend_kind_t kinds[] = {
        MATX_LINSOLVE_BACKEND_UMFPACK, MATX_LINSOLVE_BACKEND_SUITESPARSE_KLU};
    for (auto kind : kinds) {
        auto ls = matx_sparse_linsolve_by_type(kind, a);
        matx_int64_t idx[] = {0, 1, 0};
        double v[] = {1, 3, 1}, b[] = {8, 12}, x[2]{};
        matx_coo_d_i8_t A = nullptr;
        ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 3, idx, idx, v), MATX_OK);
        matx_factor_sparse_d_i8_t F{};
        auto st = matx_factor_csc_d_i8(&ls, A, &F);
        if (st == MATX_ERR_NOT_SUPPORTED) {
            matx_coo_sparse_d_i8_destroy(&a, A);
            continue;
        }
        ASSERT_EQ(st, MATX_OK);
        A->values[0] = 3;
        ASSERT_EQ(matx_refactor_csc_d_i8(&ls, A, &F), MATX_OK);
        A->columns[0] = 1;
        EXPECT_EQ(matx_refactor_csc_d_i8(&ls, A, &F), MATX_ERR_INVALID_ARG);
        A->columns[0] = 0;
        A->values[1] = 0;
        ASSERT_NE(matx_refactor_csc_d_i8(&ls, A, &F), MATX_OK);
        ASSERT_EQ(matx_solve_csc_d_i8_factor(&ls, &F, b, x), MATX_OK);
        EXPECT_NEAR(x[0], 2.0, 1e-12);
        EXPECT_NEAR(x[1], 4.0, 1e-12);
        A->rows[0] = A->columns[0] = 1;
        A->rows[1] = A->columns[1] = 0;
        A->values[0] = 6;
        A->values[1] = 7;
        ASSERT_EQ(matx_refactor_csc_d_i8(&ls, A, &F), MATX_OK);
        matx_coo_sparse_d_i8_destroy(&a, A);
        ASSERT_EQ(matx_solve_csc_d_i8_factor(&ls, &F, b, x), MATX_OK);
        EXPECT_NEAR(x[0], 1.0, 1e-12);
        EXPECT_NEAR(x[1], 2.0, 1e-12);
        matx_factor_csc_d_i8_destroy(&ls, &F);
    }
}

TEST(solve, refined_hilbert_and_singular)
{
    auto a = matx_alloc_default();
    auto ls = matx_dense_linsolve_default(a);
    const matx_layout_t layouts[] = {MATX_ROW_MAJOR, MATX_COL_MAJOR};
    for (auto layout : layouts) {
        constexpr int n = 8;
        double h[n*n], b[n]{}, x[n]{}, cond = 0, err = -1;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                h[i*n+j] = 1.0 / (i+j+1);
                b[i] += h[i*n+j];
            }
        matx_dense_d_i8_t A = nullptr;
        ASSERT_EQ(matx_dense_d_i8_create(&a, &A, layout, n, n, h), MATX_OK);
        ASSERT_EQ(matx_cond_dense_d_i8(&ls, A, &cond), MATX_OK);
        EXPECT_TRUE(cond > 1e9);
        ASSERT_EQ(matx_solve_dense_d_i8_refined(&ls, A, b, x, &err), MATX_OK);
        EXPECT_TRUE(err >= 0 && err < 1e-14);
        for (int i = 0; i < n; ++i) {
            double ax = 0;
            for (int j = 0; j < n; ++j)
                ax += h[i*n+j] * x[j];
            EXPECT_NEAR(ax, b[i], 1e-13);
            EXPECT_NEAR(x[i], 1.0, 1e-4);
        }
        ASSERT_EQ(matx_solve_dense_d_i8_refined(&ls, A, b, b, nullptr), MATX_OK);
        for (int i = 0; i < n; ++i)
            EXPECT_NEAR(b[i], x[i], 1e-10);
        for (int i = 0; i < n*n; ++i)
            A->data[i] = 0;
        x[0] = 42;
        ASSERT_NE(matx_solve_dense_d_i8_refined(&ls, A, b, x, nullptr), MATX_OK);
        EXPECT_EQ(x[0], 42.0);
        matx_dense_d_i8_destroy(&a, A);
    }
}
