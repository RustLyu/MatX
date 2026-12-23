#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <vector>
#include "matx_test_harness.h"

extern "C" {
#include "matx/matx_func.h"
#include "matx/matx_sparse_compute.h"
#include "matx/matx_types.h"
#include "matx/matx_types_internal.h"
}

static size_t spmm_test_offset(matx_layout_t layout,
                               matx_int_t stride,
                               matx_int_t row,
                               matx_int_t col)
{
    return layout == MATX_COL_MAJOR
               ? (size_t) row + (size_t) col * (size_t) stride
               : (size_t) row * (size_t) stride + (size_t) col;
}

/* 4x4 sparse CSC: full matrix for simplicity. col_ptr[0..4], row_ind[0..16], values[16] */
TEST(compute_sparse, spmv_csc_d_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t I[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3}; // 行索引
    matx_int_t J[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3}; // 列索引
    matx_double values[16];
    for (matx_int_t i = 0; i < 16; ++i)
        values[i] = (i % 4 == i / 4) ? 2.0 : 0.5;
    matx_int_t nnz = 16;
    // 构造 COO 矩阵
    matx_coo_d_i8_t A = NULL;
    matx_coo_sparse_d_i8_create(&a, &A, 4, 4, nnz, I, J, values);
    matx_vec_d_i8_t x = NULL, y = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &x, NULL, 4), MATX_OK);
    ASSERT_EQ(matx_vec_d_i8_create(&a, &y, NULL, 4), MATX_OK);
    x->data[0] = 1.0;
    x->data[1] = 1.0;
    x->data[2] = 1.0;
    x->data[3] = 1.0;
    y->data[0] = y->data[1] = y->data[2] = y->data[3] = 0.0;

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spmv_coo_d_i8(&backend, 1.0, A, x, 0.0, y);
    ASSERT_EQ(st, MATX_OK);
    /* y = A*x; A has diagonal 2, off-diag 0.5. So y_i = 2*1 + 0.5*3 = 3.5 */
    EXPECT_NEAR(y->data[0], 3.5, 1e-12);
    EXPECT_NEAR(y->data[3], 3.5, 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_vec_d_i8_destroy(&a, x);
    matx_vec_d_i8_destroy(&a, y);
    matx_finalize(&backend);
}

//TEST(compute_sparse, spmv_csc_d_i8_cd) {
//	std::cout << "Current path: " << std::filesystem::current_path() << "\n";
//    std::ifstream infile("../matrix.txt");
//    if (!infile) {
//        std::cerr << "Cannot open file\n";
//    }
//
//    size_t nrows, ncols;
//    infile >> nrows >> ncols;
//
//    std::vector<matx_int_t> rows;
//    std::vector<matx_int_t> cols;
//    std::vector<matx_double> vals;
//
//    matx_int_t r, c;
//    double v;
//    while (infile >> r >> c >> v) {
//        rows.push_back(r);
//        cols.push_back(c);
//        vals.push_back(v);
//    }
//
//    infile.close();
//
//
//    matx_alloc_t a = matx_alloc_default();
//    // 构造 COO 矩阵
//    matx_coo_d_i8_t A = {
//        .nrows = 12,
//        .ncols = 12,
//        .nnz = (matx_int_t)vals.size(),
//        .rows = rows.data(),
//        .columns = cols.data(),
//        .values = vals.data(),
//        .flags = 0,
//        .handle_grb = {.impl = NULL, .type = MATX_HANDLE_TYPE_GRB_MATRIX, .valid = -1},
//        .handle_aocl = {.impl = NULL, .type = MATX_HANDLE_TYPE_AOCL_MATRIX, .valid = -1}
//    };
//
//    matx_vec_d_i8_t x, y;
//    ASSERT_EQ(matx_vec_d_i8_create(&x, 12, &a), MATX_OK);
//    ASSERT_EQ(matx_vec_d_i8_create(&y, 12, &a), MATX_OK);
//    x->data[0] = 1.0;
//    x->data[1] = 0.99;
//    x->data[2] = 1.0;
//    x->data[3] = 0.99;
//    x->data[4] = 1.0;
//    x->data[5] = 0.99;
//    x->data[6] = 1.0;
//    x->data[7] = 0.99;
//    x->data[8] = 1.0;
//    x->data[9] = 0.99;
//    x->data[10] = 1.0;
//    x->data[11] = 0.99;
//    y->data[0] = y->data[1] = y->data[2] = y->data[3] = 0.0;
//
//    auto backend = matx_sparse_default();
//    matx_status_t st = matx_spmv_coo_d_i8(&backend, 1.0, A, &x, 0.0, &y);
//    ASSERT_EQ(st, MATX_OK);
//    /* y = A*x; A has diagonal 2, off-diag 0.5. So y_i = 2*1 + 0.5*3 = 3.5 */
//    //EXPECT_NEAR(y->data[0], 3.5, 1e-12);
//    //EXPECT_NEAR(y->data[3], 3.5, 1e-12);
//    matx_coo_sparse_d_i8_destroy(A, &a);
//    matx_vec_d_i8_destroy(&x, &a);
//    matx_vec_d_i8_destroy(&y, &a);
//}

TEST(compute_sparse, spmv_csc_z_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    const int rows = 4, cols = 4;
    const int nnz = 16;

    matx_int_t coo_rows[16];
    matx_int_t coo_cols[16];
    matx_complex_d_t coo_values[16];

    for (matx_int_t i = 0; i < nnz; ++i) {
        matx_int_t row = i % 4;
        matx_int_t col = i / 4;

        coo_rows[i] = row;
        coo_cols[i] = col;

        coo_values[i].real = (row == col) ? 2.0 : 0.5;
        coo_values[i].imag = 0.0;
    }
    matx_coo_z_i8_t A = NULL;
    matx_coo_sparse_z_i8_create(&a, &A, rows, cols, nnz, coo_rows, coo_cols, coo_values);
    matx_vec_z_i8_t x = NULL, y = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, cols), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &y, NULL, rows), MATX_OK);

    for (int i = 0; i < cols; ++i) {
        x->data[i].real = 1.0;
        x->data[i].imag = 0.0;
    }
    for (int i = 0; i < rows; ++i) {
        y->data[i].real = 0.0;
        y->data[i].imag = 0.0;
    }

    matx_complex_d_t alpha = {1.0, 0.0};
    matx_complex_d_t beta = {0.0, 0.0};
    auto backend = matx_sparse_default();
    matx_status_t st = matx_spmv_coo_z_i8(&backend, alpha, A, x, beta, y);

    ASSERT_EQ(st, MATX_OK);

    const double expected_real = 3.5;
    const double expected_imag = 0.0;
    const double eps = 1e-12;

    for (int i = 0; i < rows; ++i) {
        EXPECT_NEAR(y->data[i].real, expected_real, eps);
        EXPECT_NEAR(y->data[i].imag, expected_imag, eps);
    }
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_vec_z_i8_destroy(&a, x);
    matx_vec_z_i8_destroy(&a, y);
    matx_finalize(&backend);
}

TEST(compute_sparse, spmm_csc_d_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t I[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_double values[16];
    for (int i = 0; i < 16; ++i)
        values[i] = (i % 4 == i / 4) ? 1.0 : 0.0;
    //matx_csc_d_i8_t A = {4, 4, 16, col_ptr, row_ind, values};
    matx_int_t nnz = 16;
    matx_coo_d_i8_t A = NULL;
    matx_coo_sparse_d_i8_create(&a, &A, 4, 4, nnz, I, J, values);
    matx_dense_d_i8_t B = NULL, C = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &B, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    ASSERT_EQ(matx_dense_d_i8_create(&a, &C, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 16; ++i)
        B->data[i] = (i % 4 == i / 4) ? 1.0 : 0.0;
    for (size_t i = 0; i < 16; ++i)
        C->data[i] = 0.0;
    auto backend = matx_sparse_default();
    matx_status_t st = matx_spmm_coo_d_i8(&backend, 1.0, A, B, 0.0, C);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(C->data[0], 1.0, 1e-12);
    EXPECT_NEAR(C->data[5], 1.0, 1e-12);

    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_dense_d_i8_destroy(&a, B);
    matx_dense_d_i8_destroy(&a, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, spmm_csc_z_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t nnz = 4;

    matx_int_t rows[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t cols[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};

    matx_complex_d_t values[16];
    for (int i = 0; i < 16; ++i) {
        values[i].real = (i % 4 == i / 4) ? 1.0 : 0.0;
        values[i].imag = 0.0;
    }

    matx_coo_z_i8_t A = NULL;
    matx_coo_sparse_z_i8_create(&a, &A, 4, 4, nnz, rows, cols, values);
    matx_dense_z_i8_t B = NULL, C = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &B, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    ASSERT_EQ(matx_dense_z_i8_create(&a, &C, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    MATX_HANDLE(B, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = -1;
    MATX_HANDLE(C, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = -1;
    for (size_t i = 0; i < 16; ++i) {
        B->data[i].real = (i % 4 == i / 4) ? 1.0 : 0.0;
        B->data[i].imag = 0.0;
        C->data[i].real = C->data[i].imag = 0.0;
    }

    matx_complex_d_t alpha = {1.0, 0.0};
    matx_complex_d_t beta = {0.0, 0.0};
    auto backend = matx_sparse_default();
    matx_status_t st = matx_spmm_coo_z_i8(&backend, alpha, A, B, beta, C);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(C->data[0].real, 1.0, 1e-12);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_dense_z_i8_destroy(&a, B);
    matx_dense_z_i8_destroy(&a, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, spmm_coo_d_i8_multi_rhs_layouts)
{
    matx_int_t rows[] = {0, 0, 1, 1, 2, 2};
    matx_int_t cols[] = {0, 2, 1, 3, 0, 3};
    matx_double values[] = {1.5, -0.5, 2.0, 0.25, -1.0, 0.75};
    constexpr matx_int_t m = 3;
    constexpr matx_int_t k = 4;
    constexpr matx_int_t rhs = 7;
    constexpr matx_int_t nnz = 6;
    const matx_layout_t layouts[] = {MATX_COL_MAJOR, MATX_ROW_MAJOR};
    const matx_double alpha = 1.25;
    const matx_double beta = -0.5;

    matx_alloc_t alloc = matx_alloc_default();
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, m, k, nnz, rows, cols, values), MATX_OK);
    auto backend = matx_sparse_default();

    for (matx_layout_t layout : layouts) {
        matx_dense_d_i8_t B = NULL, C = NULL;
        ASSERT_EQ(matx_dense_d_i8_create(&alloc, &B, layout, k, rhs, NULL), MATX_OK);
        ASSERT_EQ(matx_dense_d_i8_create(&alloc, &C, layout, m, rhs, NULL), MATX_OK);
        std::vector<matx_double> initial_c((size_t) m * (size_t) rhs);
        std::vector<matx_double> expected((size_t) m * (size_t) rhs);
        for (matx_int_t row = 0; row < k; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                B->data[spmm_test_offset(layout, B->stride, row, col)]
                    = 0.5 * (double) (row + 1) - 0.125 * (double) col;
            }
        }
        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                const matx_double value = 0.15 * (double) (row + 1) + 0.03 * (double) col;
                initial_c[flat] = value;
                C->data[spmm_test_offset(layout, C->stride, row, col)] = value;
            }
        }

        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                matx_double sum = 0.0;
                for (matx_int_t entry = 0; entry < nnz; ++entry) {
                    if (rows[entry] == row) {
                        sum += values[entry]
                               * B->data[spmm_test_offset(layout, B->stride, cols[entry], col)];
                    }
                }
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                expected[flat] = alpha * sum + beta * initial_c[flat];
            }
        }

        ASSERT_EQ(matx_spmm_coo_d_i8(&backend, alpha, A, B, beta, C), MATX_OK);
        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                EXPECT_NEAR(C->data[spmm_test_offset(layout, C->stride, row, col)],
                            expected[flat], 1e-12);
            }
        }
        matx_dense_d_i8_destroy(&alloc, B);
        matx_dense_d_i8_destroy(&alloc, C);
    }

    matx_coo_sparse_d_i8_destroy(&alloc, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spmm_coo_z_i8_multi_rhs_layouts)
{
    matx_int_t rows[] = {0, 0, 1, 1, 2, 2};
    matx_int_t cols[] = {0, 2, 1, 3, 0, 3};
    matx_complex_d_t values[] = {
        {1.0, 0.5}, {-0.5, 1.25}, {2.0, -0.25}, {0.25, 0.75}, {-1.0, 0.2}, {0.75, -0.5}};
    constexpr matx_int_t m = 3;
    constexpr matx_int_t k = 4;
    constexpr matx_int_t rhs = 7;
    constexpr matx_int_t nnz = 6;
    const matx_layout_t layouts[] = {MATX_COL_MAJOR, MATX_ROW_MAJOR};
    const std::complex<double> alpha(0.75, -0.25);
    const std::complex<double> beta(-0.5, 0.3);

    matx_alloc_t alloc = matx_alloc_default();
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &A, m, k, nnz, rows, cols, values), MATX_OK);
    auto backend = matx_sparse_default();

    for (matx_layout_t layout : layouts) {
        matx_dense_z_i8_t B = NULL, C = NULL;
        ASSERT_EQ(matx_dense_z_i8_create(&alloc, &B, layout, k, rhs, NULL), MATX_OK);
        ASSERT_EQ(matx_dense_z_i8_create(&alloc, &C, layout, m, rhs, NULL), MATX_OK);
        std::vector<std::complex<double>> initial_c((size_t) m * (size_t) rhs);
        std::vector<std::complex<double>> expected((size_t) m * (size_t) rhs);
        for (matx_int_t row = 0; row < k; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                const std::complex<double> value(0.2 * (double) (row + 1),
                                                 -0.15 * (double) (col + 1));
                auto& target = B->data[spmm_test_offset(layout, B->stride, row, col)];
                target.real = value.real();
                target.imag = value.imag();
            }
        }
        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                const std::complex<double> value(0.1 * (double) (row + col + 1),
                                                 -0.05 * (double) (2 * row + col));
                initial_c[flat] = value;
                auto& target = C->data[spmm_test_offset(layout, C->stride, row, col)];
                target.real = value.real();
                target.imag = value.imag();
            }
        }

        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                std::complex<double> sum(0.0, 0.0);
                for (matx_int_t entry = 0; entry < nnz; ++entry) {
                    if (rows[entry] == row) {
                        const auto& a_value = values[entry];
                        const auto& b_value
                            = B->data[spmm_test_offset(layout, B->stride, cols[entry], col)];
                        sum += std::complex<double>(a_value.real, a_value.imag)
                               * std::complex<double>(b_value.real, b_value.imag);
                    }
                }
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                expected[flat] = alpha * sum + beta * initial_c[flat];
            }
        }

        const matx_complex_d_t matx_alpha = {alpha.real(), alpha.imag()};
        const matx_complex_d_t matx_beta = {beta.real(), beta.imag()};
        ASSERT_EQ(matx_spmm_coo_z_i8(&backend, matx_alpha, A, B, matx_beta, C), MATX_OK);
        for (matx_int_t row = 0; row < m; ++row) {
            for (matx_int_t col = 0; col < rhs; ++col) {
                const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
                const auto& actual = C->data[spmm_test_offset(layout, C->stride, row, col)];
                EXPECT_NEAR(actual.real, expected[flat].real(), 1e-12);
                EXPECT_NEAR(actual.imag, expected[flat].imag(), 1e-12);
            }
        }
        matx_dense_z_i8_destroy(&alloc, B);
        matx_dense_z_i8_destroy(&alloc, C);
    }

    matx_coo_sparse_z_i8_destroy(&alloc, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spmm_coo_d_i8_column_major_alias_multi_rhs)
{
    matx_int_t rows[] = {0, 1, 2, 0};
    matx_int_t cols[] = {0, 1, 2, 2};
    matx_double values[] = {1.5, 2.0, -0.5, 0.25};
    constexpr matx_int_t n = 3;
    constexpr matx_int_t rhs = 7;
    constexpr matx_int_t nnz = 4;
    const matx_double alpha = 1.5;
    const matx_double beta = -0.25;

    matx_alloc_t alloc = matx_alloc_default();
    matx_coo_d_i8_t A = NULL;
    matx_dense_d_i8_t B = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, n, n, nnz, rows, cols, values), MATX_OK);
    ASSERT_EQ(matx_dense_d_i8_create(&alloc, &B, MATX_COL_MAJOR, n, rhs, NULL), MATX_OK);
    std::vector<matx_double> original((size_t) n * (size_t) rhs);
    std::vector<matx_double> expected((size_t) n * (size_t) rhs);
    for (matx_int_t row = 0; row < n; ++row) {
        for (matx_int_t col = 0; col < rhs; ++col) {
            const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
            const matx_double value = 0.2 * (double) (row + 1) + 0.05 * (double) col;
            original[flat] = value;
            B->data[spmm_test_offset(MATX_COL_MAJOR, B->stride, row, col)] = value;
        }
    }
    for (matx_int_t row = 0; row < n; ++row) {
        for (matx_int_t col = 0; col < rhs; ++col) {
            matx_double sum = 0.0;
            for (matx_int_t entry = 0; entry < nnz; ++entry) {
                if (rows[entry] == row) {
                    sum += values[entry]
                           * original[(size_t) cols[entry] * (size_t) rhs + (size_t) col];
                }
            }
            const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
            expected[flat] = alpha * sum + beta * original[flat];
        }
    }

    auto backend = matx_sparse_default();
    ASSERT_EQ(matx_spmm_coo_d_i8(&backend, alpha, A, B, beta, B), MATX_OK);
    for (matx_int_t row = 0; row < n; ++row) {
        for (matx_int_t col = 0; col < rhs; ++col) {
            const size_t flat = (size_t) row * (size_t) rhs + (size_t) col;
            EXPECT_NEAR(B->data[spmm_test_offset(MATX_COL_MAJOR, B->stride, row, col)],
                        expected[flat], 1e-12);
        }
    }
    matx_dense_d_i8_destroy(&alloc, B);
    matx_coo_sparse_d_i8_destroy(&alloc, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, dsp2md_coo_d_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();

    matx_int_t I_A[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J_A[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_double values_A[16];
    for (int i = 0; i < 16; ++i) {
        values_A[i] = (i % 4 == i / 4) ? 1.0 : 0.0;
    }
    matx_int_t nnz = 16;
    matx_coo_d_i8_t A = NULL;
    matx_coo_sparse_d_i8_create(&a, &A, 4, 4, nnz, I_A, J_A, values_A);

    matx_int_t I_B[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J_B[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_double values_B[16];
    for (int i = 0; i < 16; ++i) {
        values_B[i] = (i % 4 == i / 4) ? 2.0 : 0.5;
    }
    matx_coo_d_i8_t B = NULL;
    matx_coo_sparse_d_i8_create(&a, &B, 4, 4, nnz, I_B, J_B, values_B);
    matx_sparse_backend_t backend = matx_sparse_default();

    matx_dense_d_i8_t C = NULL;
    ASSERT_EQ(matx_dense_d_i8_create(&a, &C, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 16; ++i)
        C->data[i] = 0.0;
    matx_status_t st = matx_dsp2md_coo_d_i8(&backend, 1.0, A, B, 0.0, C);

    ASSERT_EQ(st, MATX_OK);

    EXPECT_NEAR(C->data[0], 2.0, 1e-12);
    EXPECT_NEAR(C->data[1], 0.5, 1e-12);
    EXPECT_NEAR(C->data[14], 0.5, 1e-12);
    EXPECT_NEAR(C->data[15], 2.0, 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_coo_sparse_d_i8_destroy(&a, B);
    matx_dense_d_i8_destroy(&a, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, transpose_coo_d_i8_2x2)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t I_A[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J_A[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_double values_A[16];
    for (int i = 0; i < 16; ++i) {
        values_A[i] = i;
    }
    matx_coo_d_i8_t A = NULL;
    matx_int_t nnz = 16;
    matx_coo_sparse_d_i8_create(&a, &A, 4, 4, nnz, I_A, J_A, values_A);
    matx_coo_d_i8_t B = NULL;
    matx_coo_sparse_d_i8_create(&a, &B, 4, 4, 16, NULL, NULL, NULL);
    matx_sparse_backend_t backend = matx_sparse_default();

    matx_status_t st = matx_transpose_coo_d_i8(&backend, A, B);
    matx_finalize(&backend);
    ASSERT_EQ(st, MATX_OK);
}

TEST(compute_sparse, conj_z_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t nnz = 16;

    matx_int_t rows[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t cols[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};

    matx_complex_d_t values[16];
    for (int i = 0; i < 16; ++i) {
        values[i].real = i;
        values[i].imag = i + 1;
    }

    matx_coo_z_i8_t A = NULL;
    matx_coo_sparse_z_i8_create(&a, &A, 4, 4, nnz, rows, cols, values);
    matx_coo_z_i8_t B = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &B, 4, 4, 16, NULL, NULL, NULL), MATX_OK);
    MATX_HANDLE(B, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = -1;
    for (size_t i = 0; i < 16; ++i) {
        B->values[i].real = 0.0;
        B->values[i].imag = 0.0;
    }

    auto backend = matx_sparse_default();
    matx_status_t st = matx_conj_coo_z_i8(&backend, A, B);
    ASSERT_EQ(st, MATX_OK);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_coo_sparse_z_i8_destroy(&a, B);
    matx_finalize(&backend);
}

// ---- Sparse matrix norm tests ----

TEST(compute_sparse, norm1_mat_coo_d_i8)
{
    // A = [[1, 2], [3, 4]] => max column sum = 6, max row sum = 7.
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[4] = {0, 0, 1, 1}, cols[4] = {0, 1, 0, 1};
    matx_double vals[4] = {1.0, 2.0, 3.0, 4.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 4, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_norm1_mat_coo_d_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 6.0, 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, norminf_mat_coo_d_i8)
{
    // A = [[1, 2], [3, 4]] => max row sum = 7.
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[4] = {0, 0, 1, 1}, cols[4] = {0, 1, 0, 1};
    matx_double vals[4] = {1.0, 2.0, 3.0, 4.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 4, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_norminf_mat_coo_d_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 7.0, 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, normfro_mat_coo_d_i8)
{
    // A = diag(3, 4) => Frobenius = sqrt(9+16) = 5
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_double vals[2] = {3.0, 4.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_normfro_mat_coo_d_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 5.0, 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spadd_coo_d_i8)
{
    // A = diag(1,2), B = diag(3,4), C = 2*A + 1*B = diag(5,8)
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_double valsA[2] = {1.0, 2.0}, valsB[2] = {3.0, 4.0};
    matx_coo_d_i8_t A = NULL, B = NULL, C = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rows, cols, valsA), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &B, 2, 2, 2, rows, cols, valsB), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &C, 2, 2, 2, NULL, NULL, NULL), MATX_OK);
    auto backend = matx_sparse_default();
    matx_status_t st = matx_spadd_coo_d_i8(&backend, 2.0, A, 1.0, B, C);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_d_i8_destroy(&a, A);
        matx_coo_sparse_d_i8_destroy(&a, B);
        matx_coo_sparse_d_i8_destroy(&a, C);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    // C should have 2 entries: (0,0)=5, (1,1)=8
    ASSERT_EQ(C->nnz, 2);
    // find values (order may vary)
    bool found5 = false, found8 = false;
    for (int i = 0; i < C->nnz; ++i) {
        if (C->rows[i] == 0 && C->columns[i] == 0) {
            EXPECT_NEAR(C->values[i], 5.0, 1e-12);
            found5 = true;
        }
        if (C->rows[i] == 1 && C->columns[i] == 1) {
            EXPECT_NEAR(C->values[i], 8.0, 1e-12);
            found8 = true;
        }
    }
    EXPECT_TRUE(found5);
    EXPECT_TRUE(found8);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_coo_sparse_d_i8_destroy(&a, B);
    matx_coo_sparse_d_i8_destroy(&a, C);
    matx_finalize(&backend);
} // ---- Non-zero count per row/column tests ----

TEST(compute_sparse, spnnz_rows_cols_coo_d_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[6] = {0, 0, 1, 1, 2, 2};
    matx_int_t cols[6] = {0, 1, 1, 2, 0, 2};
    matx_double vals[6] = {1, 2, 3, 4, 5, 6};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 3, 3, 6, rows, cols, vals), MATX_OK);

    matx_vec_d_i8_t out_r = NULL, out_c = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &out_r, NULL, 3), MATX_OK);
    ASSERT_EQ(matx_vec_d_i8_create(&a, &out_c, NULL, 3), MATX_OK);
    for (int i = 0; i < 3; ++i) {
        out_r->data[i] = 0.0;
        out_c->data[i] = 0.0;
    }

    auto backend = matx_sparse_default();

    matx_status_t st = matx_spnnz_rows_coo_d_i8(&backend, A, out_r);
    if (st == MATX_ERR_NOT_SUPPORTED) { /* skip */
    } else {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(out_r->data[0], 2.0, 1e-12);
        EXPECT_NEAR(out_r->data[1], 2.0, 1e-12);
        EXPECT_NEAR(out_r->data[2], 2.0, 1e-12);
    }

    st = matx_spnnz_cols_coo_d_i8(&backend, A, out_c);
    if (st == MATX_ERR_NOT_SUPPORTED) { /* skip */
    } else {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(out_c->data[0], 2.0, 1e-12);
        EXPECT_NEAR(out_c->data[1], 2.0, 1e-12);
        EXPECT_NEAR(out_c->data[2], 2.0, 1e-12);
    }

    matx_vec_d_i8_destroy(&a, out_r);
    matx_vec_d_i8_destroy(&a, out_c);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spnnz_rows_cols_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t r[4] = {0, 0, 1, 2};
    matx_int_t c[4] = {0, 1, 1, 2};
    matx_complex_d_t v[4] = {{1, 0}, {2, 0}, {3, 0}, {4, 0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 3, 3, 4, r, c, v), MATX_OK);

    matx_vec_z_i8_t out_r = NULL, out_c = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &out_r, NULL, 3), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &out_c, NULL, 3), MATX_OK);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spnnz_rows_coo_z_i8(&backend, A, out_r);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(out_r->data[0].real, 2.0, 1e-12);
        EXPECT_NEAR(out_r->data[1].real, 1.0, 1e-12);
        EXPECT_NEAR(out_r->data[2].real, 1.0, 1e-12);
    }
    st = matx_spnnz_cols_coo_z_i8(&backend, A, out_c);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(out_c->data[0].real, 1.0, 1e-12);
        EXPECT_NEAR(out_c->data[1].real, 2.0, 1e-12);
        EXPECT_NEAR(out_c->data[2].real, 1.0, 1e-12);
    }

    matx_vec_z_i8_destroy(&a, out_r);
    matx_vec_z_i8_destroy(&a, out_c);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

// ---- Row / column sums tests ----

TEST(compute_sparse, sprowsums_spcolsums_coo_d_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_double vals[2] = {3.0, 4.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rows, cols, vals), MATX_OK);

    matx_vec_d_i8_t rs = NULL, cs = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &rs, NULL, 2), MATX_OK);
    ASSERT_EQ(matx_vec_d_i8_create(&a, &cs, NULL, 2), MATX_OK);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_sprowsums_coo_d_i8(&backend, A, rs);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(rs->data[0], 3.0, 1e-12);
        EXPECT_NEAR(rs->data[1], 4.0, 1e-12);
    }
    st = matx_spcolsums_coo_d_i8(&backend, A, cs);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(cs->data[0], 3.0, 1e-12);
        EXPECT_NEAR(cs->data[1], 4.0, 1e-12);
    }

    matx_vec_d_i8_destroy(&a, rs);
    matx_vec_d_i8_destroy(&a, cs);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, sprowsums_spcolsums_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t r[2] = {0, 1}, c[2] = {0, 1};
    matx_complex_d_t v[2] = {{3, 4}, {5, 6}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 2, r, c, v), MATX_OK);

    matx_vec_z_i8_t rs = NULL, cs = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &rs, NULL, 2), MATX_OK);
    ASSERT_EQ(matx_vec_z_i8_create(&a, &cs, NULL, 2), MATX_OK);

    auto backend = matx_sparse_default();
    double e3 = std::sqrt(9 + 16), e5 = std::sqrt(25 + 36);

    matx_status_t st = matx_sprowsums_coo_z_i8(&backend, A, rs);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(rs->data[0].real, e3, 1e-12);
        EXPECT_NEAR(rs->data[1].real, e5, 1e-12);
    }
    st = matx_spcolsums_coo_z_i8(&backend, A, cs);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(cs->data[0].real, e3, 1e-12);
        EXPECT_NEAR(cs->data[1].real, e5, 1e-12);
    }

    matx_vec_z_i8_destroy(&a, rs);
    matx_vec_z_i8_destroy(&a, cs);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

// ---- Diagonal extraction tests ----

TEST(compute_sparse, spdiag_coo_d_i8_main_diag)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[3] = {0, 1, 2}, cols[3] = {0, 1, 2};
    matx_double vals[3] = {10.0, 20.0, 30.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 3, 3, 3, rows, cols, vals), MATX_OK);

    matx_vec_d_i8_t d = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &d, NULL, 3), MATX_OK);
    d->data[0] = d->data[1] = d->data[2] = -999.0;

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spdiag_coo_d_i8(&backend, A, 0, d);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(d->data[0], 10.0, 1e-12);
        EXPECT_NEAR(d->data[1], 20.0, 1e-12);
        EXPECT_NEAR(d->data[2], 30.0, 1e-12);
    }
    matx_vec_d_i8_destroy(&a, d);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spdiag_coo_d_i8_off_diag)
{
    // offset=-1: need row-col=-1, i.e. (0,1),(1,2) for 3x3
    // matrix with entries at (0,1)=100, (1,2)=200
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {1, 2};
    matx_double vals[2] = {100.0, 200.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 3, 3, 2, rows, cols, vals), MATX_OK);

    // diag_len for offset=-1 in 3x3: min(3, 3+(-1)) = 2
    matx_vec_d_i8_t d = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &d, NULL, 2), MATX_OK);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spdiag_coo_d_i8(&backend, A, 1, d);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(d->data[0], 100.0, 1e-12); // (0,1) on -1 diagonal: row-col=0-1=-1
        EXPECT_NEAR(d->data[1], 200.0, 1e-12); // (1,2) on -1 diagonal: row-col=1-2=-1
    }
    matx_vec_d_i8_destroy(&a, d);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spdiag_coo_z_i8_main_diag)
{
    matx_alloc_t a = matx_alloc_default();

    matx_int_t rows[3] = {0, 1, 2};
    matx_int_t cols[3] = {0, 1, 2};

    matx_complex_d_t vals[3] = {{10.0, 1.0}, {20.0, 2.0}, {30.0, 3.0}};

    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 3, 3, 3, rows, cols, vals), MATX_OK);

    matx_vec_z_i8_t d = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &d, NULL, 3), MATX_OK);

    for (int i = 0; i < 3; ++i) {
        d->data[i].real = -999.0;
        d->data[i].imag = -999.0;
    }

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spdiag_coo_z_i8(&backend, A, 0, d);

    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);

        EXPECT_NEAR(d->data[0].real, 10.0, 1e-12);
        EXPECT_NEAR(d->data[0].imag, 1.0, 1e-12);

        EXPECT_NEAR(d->data[1].real, 20.0, 1e-12);
        EXPECT_NEAR(d->data[1].imag, 2.0, 1e-12);

        EXPECT_NEAR(d->data[2].real, 30.0, 1e-12);
        EXPECT_NEAR(d->data[2].imag, 3.0, 1e-12);
    }

    matx_vec_z_i8_destroy(&a, d);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spdiag_coo_z_i8_off_diag)
{
    // offset = +1
    // (0,1), (1,2)

    matx_alloc_t a = matx_alloc_default();

    matx_int_t rows[2] = {0, 1};
    matx_int_t cols[2] = {1, 2};

    matx_complex_d_t vals[2] = {{100.0, 10.0}, {200.0, 20.0}};

    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 3, 3, 2, rows, cols, vals), MATX_OK);

    matx_vec_z_i8_t d = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &d, NULL, 2), MATX_OK);

    auto backend = matx_sparse_default();

    matx_status_t st = matx_spdiag_coo_z_i8(&backend, A, 1, d);

    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);

        EXPECT_NEAR(d->data[0].real, 100.0, 1e-12);
        EXPECT_NEAR(d->data[0].imag, 10.0, 1e-12);

        EXPECT_NEAR(d->data[1].real, 200.0, 1e-12);
        EXPECT_NEAR(d->data[1].imag, 20.0, 1e-12);
    }

    matx_vec_z_i8_destroy(&a, d);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

// ---- In-place scaling tests ----

TEST(compute_sparse, scale_rows_coo_d_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_double vals[2] = {1.0, 2.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rows, cols, vals), MATX_OK);

    double s_data[2] = {10.0, 20.0};
    matx_vec_d_i8_t s = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &s, s_data, 2), MATX_OK);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_scale_rows_coo_d_i8(&backend, A, s);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(A->values[0], 10.0, 1e-12);
        EXPECT_NEAR(A->values[1], 40.0, 1e-12);
    }
    matx_vec_d_i8_destroy(&a, s);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, scale_cols_coo_d_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_double vals[2] = {1.0, 2.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rows, cols, vals), MATX_OK);

    double s_data[2] = {10.0, 20.0};
    matx_vec_d_i8_t s = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &s, s_data, 2), MATX_OK);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_scale_cols_coo_d_i8(&backend, A, s);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(A->values[0], 10.0, 1e-12);
        EXPECT_NEAR(A->values[1], 40.0, 1e-12);
    }
    matx_vec_d_i8_destroy(&a, s);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, scale_rows_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t r[2] = {0, 1}, c[2] = {0, 1};
    matx_complex_d_t v[2] = {{1, 0}, {2, 0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 2, r, c, v), MATX_OK);

    matx_complex_d_t s_data[2] = {{10, 0}, {20, 0}};
    matx_vec_z_i8_t s = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &s, NULL, 2), MATX_OK);
    s->data[0] = s_data[0];
    s->data[1] = s_data[1];

    auto backend = matx_sparse_default();
    matx_status_t st = matx_scale_rows_coo_z_i8(&backend, A, s);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(A->values[0].real, 10.0, 1e-12);
        EXPECT_NEAR(A->values[0].imag, 0.0, 1e-12);
        EXPECT_NEAR(A->values[1].real, 40.0, 1e-12);
        EXPECT_NEAR(A->values[1].imag, 0.0, 1e-12);
    }
    matx_vec_z_i8_destroy(&a, s);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, scale_cols_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t r[2] = {0, 1}, c[2] = {0, 1};
    matx_complex_d_t v[2] = {{1, 0}, {2, 0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 2, r, c, v), MATX_OK);

    matx_complex_d_t s_data[2] = {{10, 0}, {20, 0}};
    matx_vec_z_i8_t s = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &s, NULL, 2), MATX_OK);
    s->data[0] = s_data[0];
    s->data[1] = s_data[1];

    auto backend = matx_sparse_default();
    matx_status_t st = matx_scale_cols_coo_z_i8(&backend, A, s);
    if (st != MATX_ERR_NOT_SUPPORTED) {
        ASSERT_EQ(st, MATX_OK);
        EXPECT_NEAR(A->values[0].real, 10.0, 1e-12);
        EXPECT_NEAR(A->values[0].imag, 0.0, 1e-12);
        EXPECT_NEAR(A->values[1].real, 40.0, 1e-12);
        EXPECT_NEAR(A->values[1].imag, 0.0, 1e-12);
    }
    matx_vec_z_i8_destroy(&a, s);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, zsp2md_coo_z_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t I_A[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J_A[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_complex_d_t values_A[16];
    for (int i = 0; i < 16; ++i) {
        values_A[i].real = (i % 4 == i / 4) ? 1.0 : 0.0;
        values_A[i].imag = 0.0;
    }
    matx_coo_z_i8_t A = NULL;
    matx_coo_sparse_z_i8_create(&a, &A, 4, 4, 16, I_A, J_A, values_A);

    matx_int_t I_B[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    matx_int_t J_B[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
    matx_complex_d_t values_B[16];
    for (int i = 0; i < 16; ++i) {
        values_B[i].real = (i % 4 == i / 4) ? 2.0 : 0.5;
        values_B[i].imag = 0.0;
    }
    matx_coo_z_i8_t B = NULL;
    matx_coo_sparse_z_i8_create(&a, &B, 4, 4, 16, I_B, J_B, values_B);

    matx_dense_z_i8_t C = NULL;
    ASSERT_EQ(matx_dense_z_i8_create(&a, &C, MATX_COL_MAJOR, 4, 4, NULL), MATX_OK);
    for (size_t i = 0; i < 16; ++i)
        C->data[i].real = C->data[i].imag = 0.0;

    matx_complex_d_t alpha = {1.0, 0.0};
    matx_complex_d_t beta = {0.0, 0.0};
    matx_sparse_backend_t backend = matx_sparse_default();
    matx_status_t st = matx_zsp2md_coo_z_i8(&backend, alpha, A, B, beta, C);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        matx_coo_sparse_z_i8_destroy(&a, B);
        matx_dense_z_i8_destroy(&a, C);
        matx_finalize(&backend);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(C->data[0].real, 2.0, 1e-12);
    EXPECT_NEAR(C->data[1].real, 0.5, 1e-12);
    EXPECT_NEAR(C->data[14].real, 0.5, 1e-12);
    EXPECT_NEAR(C->data[15].real, 2.0, 1e-12);

    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_coo_sparse_z_i8_destroy(&a, B);
    matx_dense_z_i8_destroy(&a, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, transpose_coo_z_i8_4x4)
{
    matx_alloc_t a = matx_alloc_default();
    constexpr matx_int_t n = 5;
    constexpr matx_int_t nnz = n * n;
    matx_int_t I_A[nnz], J_A[nnz];
    matx_complex_d_t values_A[nnz];
    for (matx_int_t col = 0; col < n; ++col) {
        for (matx_int_t row = 0; row < n; ++row) {
            const matx_int_t i = row + col * n;
            I_A[i] = row;
            J_A[i] = col;
            values_A[i].real = (double) i;
            values_A[i].imag = (double) i * 0.25;
        }
    }
    matx_coo_z_i8_t A = NULL, B = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, n, n, nnz, I_A, J_A, values_A), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &B, n, n, nnz, NULL, NULL, NULL), MATX_OK);
    matx_sparse_backend_t backend = matx_sparse_default();

    matx_status_t st = matx_transpose_coo_z_i8(&backend, A, B);
    ASSERT_EQ(st, MATX_OK);
    ASSERT_EQ(B->nnz, nnz);
    for (matx_int_t i = 0; i < B->nnz; ++i) {
        ASSERT_TRUE(B->rows[i] >= 0 && B->rows[i] < n);
        ASSERT_TRUE(B->columns[i] >= 0 && B->columns[i] < n);
        const matx_complex_d_t expected
            = values_A[B->columns[i] + B->rows[i] * n];
        EXPECT_NEAR(B->values[i].real, expected.real, 1e-12);
        EXPECT_NEAR(B->values[i].imag, expected.imag, 1e-12);
    }
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_coo_sparse_z_i8_destroy(&a, B);
    matx_finalize(&backend);
}

TEST(compute_sparse, norm1_mat_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[4] = {0, 0, 1, 1}, cols[4] = {0, 1, 0, 1};
    matx_complex_d_t vals[4] = {{3.0, 4.0}, {2.0, 0.0}, {1.0, 0.0}, {4.0, 0.0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 4, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_norm1_mat_coo_z_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 6.0, 1e-12);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, norms_mat_coo_d_i8_merge_duplicates)
{
    // COO duplicates are summed before absolute values and norm reductions.
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[5] = {0, 0, 0, 1, 1};
    matx_int_t cols[5] = {0, 0, 1, 0, 2};
    matx_double vals[5] = {3.0, -2.0, 4.0, -1.0, 5.0};
    matx_coo_d_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&a, &A, 2, 3, 5, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double norm1 = 0.0, norminf = 0.0, normfro = 0.0;
    ASSERT_EQ(matx_norm1_mat_coo_d_i8(&backend, A, &norm1), MATX_OK);
    ASSERT_EQ(matx_norminf_mat_coo_d_i8(&backend, A, &norminf), MATX_OK);
    ASSERT_EQ(matx_normfro_mat_coo_d_i8(&backend, A, &normfro), MATX_OK);
    EXPECT_NEAR(norm1, 5.0, 1e-12);
    EXPECT_NEAR(norminf, 6.0, 1e-12);
    EXPECT_NEAR(normfro, std::sqrt(43.0), 1e-12);
    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, norminf_mat_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[4] = {0, 0, 1, 1}, cols[4] = {0, 1, 0, 1};
    matx_complex_d_t vals[4] = {{3.0, 4.0}, {2.0, 0.0}, {1.0, 0.0}, {4.0, 0.0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 4, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_norminf_mat_coo_z_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 7.0, 1e-12);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, normfro_mat_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[1] = {0}, cols[1] = {0};
    matx_complex_d_t vals[1] = {{3.0, 4.0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 1, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double out = 0.0;
    matx_status_t st = matx_normfro_mat_coo_z_i8(&backend, A, &out);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(out, 5.0, 1e-12);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, norms_mat_coo_z_i8_merge_duplicates)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[5] = {0, 0, 0, 1, 1};
    matx_int_t cols[5] = {0, 0, 1, 0, 2};
    matx_complex_d_t vals[5] = {
        {3.0, 4.0}, {-2.0, -3.0}, {4.0, 0.0}, {-1.0, 0.0}, {0.0, 5.0}};
    matx_coo_z_i8_t A = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 3, 5, rows, cols, vals), MATX_OK);
    auto backend = matx_sparse_default();
    matx_double norm1 = 0.0, norminf = 0.0, normfro = 0.0;
    ASSERT_EQ(matx_norm1_mat_coo_z_i8(&backend, A, &norm1), MATX_OK);
    ASSERT_EQ(matx_norminf_mat_coo_z_i8(&backend, A, &norminf), MATX_OK);
    ASSERT_EQ(matx_normfro_mat_coo_z_i8(&backend, A, &normfro), MATX_OK);
    EXPECT_NEAR(norm1, 5.0, 1e-12);
    EXPECT_NEAR(norminf, 6.0, 1e-12);
    EXPECT_NEAR(normfro, std::sqrt(44.0), 1e-12);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, spadd_coo_z_i8)
{
    matx_alloc_t a = matx_alloc_default();
    matx_int_t rows[2] = {0, 1}, cols[2] = {0, 1};
    matx_complex_d_t valsA[2] = {{1.0, 2.0}, {2.0, 0.0}};
    matx_complex_d_t valsB[2] = {{3.0, 0.0}, {4.0, 0.0}};
    matx_coo_z_i8_t A = NULL, B = NULL, C = NULL;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 2, rows, cols, valsA), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &B, 2, 2, 2, rows, cols, valsB), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&a, &C, 2, 2, 2, NULL, NULL, NULL), MATX_OK);
    auto backend = matx_sparse_default();
    matx_complex_d_t alpha = {2.0, 0.0};
    matx_complex_d_t beta = {1.0, 0.0};
    matx_status_t st = matx_spadd_coo_z_i8(&backend, alpha, A, beta, B, C);
    if (st == MATX_ERR_NOT_SUPPORTED) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        matx_coo_sparse_z_i8_destroy(&a, B);
        matx_coo_sparse_z_i8_destroy(&a, C);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    ASSERT_EQ(C->nnz, 2);
    bool found5 = false, found8 = false;
    for (int i = 0; i < C->nnz; ++i) {
        if (C->rows[i] == 0 && C->columns[i] == 0) {
            EXPECT_NEAR(C->values[i].real, 5.0, 1e-12);
            EXPECT_NEAR(C->values[i].imag, 4.0, 1e-12);
            found5 = true;
        }
        if (C->rows[i] == 1 && C->columns[i] == 1) {
            EXPECT_NEAR(C->values[i].real, 8.0, 1e-12);
            EXPECT_NEAR(C->values[i].imag, 0.0, 1e-12);
            found8 = true;
        }
    }
    EXPECT_TRUE(found5);
    EXPECT_TRUE(found8);
    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_coo_sparse_z_i8_destroy(&a, B);
    matx_coo_sparse_z_i8_destroy(&a, C);
    matx_finalize(&backend);
}

// ---- Phase 3: SpGEMM ----

TEST(compute_sparse, spgemm_d_outer_product_fill_in)
{
    auto alloc = matx_alloc_default();
    matx_int_t indices[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    matx_int_t zeros[9] = {};
    matx_double values[9];
    for (auto& v : values)
        v = 2.0;
    const matx_double alpha = 1.0;
    matx_coo_d_i8_t A = nullptr, B = nullptr, C = nullptr, small = nullptr;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, 9, 1, 9, indices, zeros, values), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &B, 1, 9, 9, zeros, indices, values), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &C, 9, 9, 81, nullptr, nullptr, nullptr), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &small, 9, 9, 1, indices, indices, values), MATX_OK);
    {
        auto backend = matx_sparse_default();
        ASSERT_EQ(matx_spgemm_coo_d_i8(&backend, alpha, A, B, C), MATX_OK);
        ASSERT_EQ(C->nnz, 81);
        bool seen[81] = {};
        for (int p = 0; p < 81; ++p) {
            ASSERT_EQ(C->rows[p] >= 0 && C->rows[p] < 9, true);
            ASSERT_EQ(C->columns[p] >= 0 && C->columns[p] < 9, true);
            auto index = C->rows[p] * 9 + C->columns[p];
            EXPECT_EQ(seen[index], false);
            seen[index] = true;
            EXPECT_EQ(C->values[p], 4.0);
        }
        EXPECT_EQ(matx_spgemm_coo_d_i8(&backend, alpha, A, B, small), MATX_ERR_INVALID_ARG);
        EXPECT_EQ(small->nnz, 1);
        EXPECT_EQ(small->values[0], 2.0);
        matx_finalize(&backend);
    }
    matx_coo_sparse_d_i8_destroy(&alloc, A);
    matx_coo_sparse_d_i8_destroy(&alloc, B);
    matx_coo_sparse_d_i8_destroy(&alloc, C);
    matx_coo_sparse_d_i8_destroy(&alloc, small);
}

TEST(compute_sparse, spgemm_z_outer_product_fill_in)
{
    auto alloc = matx_alloc_default();
    matx_int_t indices[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    matx_int_t zeros[9] = {};
    matx_complex_d_t values[9];
    for (auto& v : values)
        v = matx_complex_d_t{1.0, 1.0};
    const matx_complex_d_t alpha = {1.0, 0.0};
    matx_coo_z_i8_t A = nullptr, B = nullptr, C = nullptr, small = nullptr;
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &A, 9, 1, 9, indices, zeros, values), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &B, 1, 9, 9, zeros, indices, values), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &C, 9, 9, 81, nullptr, nullptr, nullptr), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_i8_create(&alloc, &small, 9, 9, 1, indices, indices, values), MATX_OK);
    {
        auto backend = matx_sparse_default();
        ASSERT_EQ(matx_spgemm_coo_z_i8(&backend, alpha, A, B, C), MATX_OK);
        ASSERT_EQ(C->nnz, 81);
        bool seen[81] = {};
        for (int p = 0; p < 81; ++p) {
            ASSERT_EQ(C->rows[p] >= 0 && C->rows[p] < 9, true);
            ASSERT_EQ(C->columns[p] >= 0 && C->columns[p] < 9, true);
            auto index = C->rows[p] * 9 + C->columns[p];
            EXPECT_EQ(seen[index], false);
            seen[index] = true;
            EXPECT_EQ(C->values[p].real, 0.0);
            EXPECT_EQ(C->values[p].imag, 2.0);
        }
        EXPECT_EQ(matx_spgemm_coo_z_i8(&backend, alpha, A, B, small), MATX_ERR_INVALID_ARG);
        EXPECT_EQ(small->nnz, 1);
        EXPECT_EQ(small->values[0].real, 1.0);
        matx_finalize(&backend);
    }
    matx_coo_sparse_z_i8_destroy(&alloc, A);
    matx_coo_sparse_z_i8_destroy(&alloc, B);
    matx_coo_sparse_z_i8_destroy(&alloc, C);
    matx_coo_sparse_z_i8_destroy(&alloc, small);
}

TEST(compute_sparse, spgemm_cancellation_fits_one_slot)
{
    auto alloc = matx_alloc_default();
    auto backend = matx_sparse_default();
    matx_int_t zeros[] = {0, 0, 0}, rows[] = {2, 0, 2}, cols[] = {1, 0, 1};
    matx_double av[] = {1, 3}, bv[] = {2, 4, -2};
    matx_coo_d_i8_t A = nullptr, B = nullptr, C = nullptr;
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &A, 1, 3, 2, zeros, rows, av), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &B, 3, 2, 3, rows, cols, bv), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_i8_create(&alloc, &C, 1, 2, 1, nullptr, nullptr, nullptr), MATX_OK);
    ASSERT_EQ(matx_spgemm_coo_d_i8(&backend, 1.0, A, B, C), MATX_OK);
    ASSERT_EQ(C->nnz, 1);
    EXPECT_EQ(C->columns[0], 0);
    EXPECT_EQ(C->values[0], 12.0);
    matx_coo_sparse_d_i8_destroy(&alloc, A);
    matx_coo_sparse_d_i8_destroy(&alloc, B);
    matx_coo_sparse_d_i8_destroy(&alloc, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, spgemm_coo_d_i8_2x2)
{
    matx_alloc_t a = matx_alloc_default();
    // A = [[2, 0], [0, 3]] — diagonal
    matx_int_t rowsA[2] = {0, 1};
    matx_int_t colsA[2] = {0, 1};
    matx_double valsA[2] = {2.0, 3.0};
    matx_coo_d_i8_t A = NULL;
    matx_coo_sparse_d_i8_create(&a, &A, 2, 2, 2, rowsA, colsA, valsA);

    // B = [[1, 0], [0, 4]] — diagonal
    matx_int_t rowsB[2] = {0, 1};
    matx_int_t colsB[2] = {0, 1};
    matx_double valsB[2] = {1.0, 4.0};
    matx_coo_d_i8_t B = NULL;
    matx_coo_sparse_d_i8_create(&a, &B, 2, 2, 2, rowsB, colsB, valsB);

    // C = A * B = [[2, 0], [0, 12]]
    matx_coo_d_i8_t C = NULL;
    matx_coo_sparse_d_i8_create(&a, &C, 2, 2, 4, NULL, NULL, NULL);

    auto backend = matx_sparse_default();
    matx_status_t st = matx_spgemm_coo_d_i8(&backend, 1.0, A, B, C);
    if (st == MATX_ERR_NOT_SUPPORTED || st == MATX_ERR_INVALID_ARG) {
        matx_coo_sparse_d_i8_destroy(&a, A);
        matx_coo_sparse_d_i8_destroy(&a, B);
        matx_coo_sparse_d_i8_destroy(&a, C);
        matx_finalize(&backend);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_EQ(C->nnz, 2);
    bool found2 = false, found12 = false;
    for (matx_int_t i = 0; i < C->nnz; ++i) {
        if (C->rows[i] == 0 && C->columns[i] == 0) {
            EXPECT_NEAR(C->values[i], 2.0, 1e-12);
            found2 = true;
        }
        if (C->rows[i] == 1 && C->columns[i] == 1) {
            EXPECT_NEAR(C->values[i], 12.0, 1e-12);
            found12 = true;
        }
    }
    EXPECT_TRUE(found2);
    EXPECT_TRUE(found12);

    matx_coo_sparse_d_i8_destroy(&a, A);
    matx_coo_sparse_d_i8_destroy(&a, B);
    matx_coo_sparse_d_i8_destroy(&a, C);
    matx_finalize(&backend);
}

TEST(compute_sparse, spgemm_coo_z_i8_2x2)
{
    matx_alloc_t a = matx_alloc_default();
    // A = [[1+i, 0], [0, 2]] — diagonal complex
    matx_int_t rowsA[2] = {0, 1};
    matx_int_t colsA[2] = {0, 1};
    matx_complex_d_t valsA[2] = {{1.0, 1.0}, {2.0, 0.0}};
    matx_coo_z_i8_t A = NULL;
    matx_coo_sparse_z_i8_create(&a, &A, 2, 2, 2, rowsA, colsA, valsA);

    // B = [[3, 0], [0, 1-i]] — diagonal complex
    matx_int_t rowsB[2] = {0, 1};
    matx_int_t colsB[2] = {0, 1};
    matx_complex_d_t valsB[2] = {{3.0, 0.0}, {1.0, -1.0}};
    matx_coo_z_i8_t B = NULL;
    matx_coo_sparse_z_i8_create(&a, &B, 2, 2, 2, rowsB, colsB, valsB);

    // C = A * B: C[0,0] = (1+i)*3 = 3+3i, C[1,1] = 2*(1-i) = 2-2i
    matx_coo_z_i8_t C = NULL;
    matx_coo_sparse_z_i8_create(&a, &C, 2, 2, 4, NULL, NULL, NULL);

    auto backend = matx_sparse_default();
    matx_complex_d_t alpha = {1.0, 0.0};
    matx_status_t st = matx_spgemm_coo_z_i8(&backend, alpha, A, B, C);
    if (st == MATX_ERR_NOT_SUPPORTED || st == MATX_ERR_INVALID_ARG) {
        matx_coo_sparse_z_i8_destroy(&a, A);
        matx_coo_sparse_z_i8_destroy(&a, B);
        matx_coo_sparse_z_i8_destroy(&a, C);
        matx_finalize(&backend);
        return;
    }
    ASSERT_EQ(st, MATX_OK);
    EXPECT_EQ(C->nnz, 2);
    bool foundC00 = false, foundC11 = false;
    for (matx_int_t i = 0; i < C->nnz; ++i) {
        if (C->rows[i] == 0 && C->columns[i] == 0) {
            EXPECT_NEAR(C->values[i].real, 3.0, 1e-12);
            EXPECT_NEAR(C->values[i].imag, 3.0, 1e-12);
            foundC00 = true;
        }
        if (C->rows[i] == 1 && C->columns[i] == 1) {
            EXPECT_NEAR(C->values[i].real, 2.0, 1e-12);
            EXPECT_NEAR(C->values[i].imag, -2.0, 1e-12);
            foundC11 = true;
        }
    }
    EXPECT_TRUE(foundC00);
    EXPECT_TRUE(foundC11);

    matx_coo_sparse_z_i8_destroy(&a, A);
    matx_coo_sparse_z_i8_destroy(&a, B);
    matx_coo_sparse_z_i8_destroy(&a, C);
    matx_finalize(&backend);
}

// ---- Phase 3: SpTRSV ----

TEST(compute_sparse, sptrsv_coo_d_i8_lower)
{
    matx_alloc_t a = matx_alloc_default();
    // Lower triangular: L = [[2, 0], [1, 3]]
    matx_int_t rows[3] = {0, 1, 1};
    matx_int_t cols[3] = {0, 0, 1};
    matx_double vals[3] = {2.0, 1.0, 3.0};
    matx_coo_d_i8_t L = NULL;
    matx_coo_sparse_d_i8_create(&a, &L, 2, 2, 3, rows, cols, vals);

    // Solve L * x = b where b = [4, 5]
    // L * x = [4, 5]:
    //   2*x0 = 4      => x0 = 2
    //   1*x0 + 3*x1=5 => 2 + 3*x1=5 => x1 = 1
    matx_vec_d_i8_t x = NULL;
    ASSERT_EQ(matx_vec_d_i8_create(&a, &x, NULL, 2), MATX_OK);
    x->data[0] = 4.0;
    x->data[1] = 5.0;

    auto backend = matx_sparse_default();
    matx_status_t st = matx_sptrsv_coo_d_i8(&backend, MATX_LOWER, MATX_NO_TRANS, MATX_NON_UNIT_DIAG, L, x);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0], 2.0, 1e-10);
    EXPECT_NEAR(x->data[1], 1.0, 1e-10);

    matx_vec_d_i8_destroy(&a, x);
    matx_coo_sparse_d_i8_destroy(&a, L);
    matx_finalize(&backend);
}

TEST(compute_sparse, sptrsv_coo_z_i8_lower)
{
    matx_alloc_t a = matx_alloc_default();
    // Lower triangular: L = [[1+i, 0], [i, 2]]
    matx_int_t rows[3] = {0, 1, 1};
    matx_int_t cols[3] = {0, 0, 1};
    matx_complex_d_t vals[3] = {{1.0, 1.0}, {0.0, 1.0}, {2.0, 0.0}};
    matx_coo_z_i8_t L = NULL;
    matx_coo_sparse_z_i8_create(&a, &L, 2, 2, 3, rows, cols, vals);

    // Solve L * x = b where b = [1+i, 1+3i]
    // (1+i)*x0 = 1+i    => x0 = 1
    // i*x0 + 2*x1=1+3i  => i + 2*x1 = 1+3i => 2*x1 = 1+2i => x1 = 0.5+i
    matx_vec_z_i8_t x = NULL;
    ASSERT_EQ(matx_vec_z_i8_create(&a, &x, NULL, 2), MATX_OK);
    x->data[0] = {1.0, 1.0};
    x->data[1] = {1.0, 3.0};

    auto backend = matx_sparse_default();
    matx_status_t st = matx_sptrsv_coo_z_i8(&backend, MATX_LOWER, MATX_NO_TRANS, MATX_NON_UNIT_DIAG, L, x);
    ASSERT_EQ(st, MATX_OK);
    EXPECT_NEAR(x->data[0].real, 1.0, 1e-10);
    EXPECT_NEAR(x->data[0].imag, 0.0, 1e-10);
    EXPECT_NEAR(x->data[1].real, 0.5, 1e-10);
    EXPECT_NEAR(x->data[1].imag, 1.0, 1e-10);

    matx_vec_z_i8_destroy(&a, x);
    matx_coo_sparse_z_i8_destroy(&a, L);
    matx_finalize(&backend);
}

TEST(compute_sparse, selected_backend_reuses_and_invalidates_csr)
{
    auto alloc = matx_alloc_default();
    auto backend = matx_sparse_default();
    const bool aocl = backend.kind == MATX_SPARSE_BACKEND_AOCL_SPARSE;
    auto requested = matx_sparse_by_type(MATX_SPARSE_BACKEND_AOCL_SPARSE);
    EXPECT_EQ(requested.vt.spmv_d_i8 != nullptr, aocl);
    matx_int_t rows[] = {1, 0, 0}, cols[] = {1, 0, 0};
    double values[] = {3, 1, 1};
    matx_coo_d_t A = nullptr;
    matx_vec_d_t x = nullptr, y = nullptr;
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc, &A, 2, 2, 3, rows, cols, values), MATX_OK);
    ASSERT_EQ(matx_vec_d_create(&alloc, &x, nullptr, 2), MATX_OK);
    ASSERT_EQ(matx_vec_d_create(&alloc, &y, nullptr, 2), MATX_OK);
    x->data[0] = 2; x->data[1] = 4;
    y->data[0] = 1; y->data[1] = 1;
    ASSERT_EQ(matx_spmv_coo_d(&backend, 2, A, x, 1, y), MATX_OK);
    EXPECT_EQ(y->data[0], 9.0);
    EXPECT_EQ(y->data[1], 25.0);
    auto handle = MATX_HANDLE(A, MATX_HANDLE_TYPE_AOCL_MATRIX);
    EXPECT_EQ(handle->impl != nullptr, aocl);
    auto first = handle->impl;
    ASSERT_EQ(matx_spmv_coo_d(&backend, 1, A, x, 0, y), MATX_OK);
    EXPECT_EQ(handle->impl == first, true);
    ASSERT_EQ(matx_scale_rows_coo_d(&backend, A, x), MATX_OK);
    EXPECT_EQ(handle->impl == nullptr, true);
    ASSERT_EQ(matx_spmv_coo_d(&backend, 1, A, x, 0, y), MATX_OK);
    EXPECT_EQ(y->data[0], 8.0);
    EXPECT_EQ(y->data[1], 48.0);
    matx_vec_d_destroy(&alloc, x);
    matx_vec_d_destroy(&alloc, y);
    matx_coo_sparse_d_destroy(&alloc, A);
    matx_finalize(&backend);
}

TEST(compute_sparse, portable_output_capacity_and_strides)
{
    auto alloc=matx_alloc_default();
    matx_int_t r[]={0,0,1}, c[]={0,0,1};
    double vals[]={2,3,4}, buf[]={-1,42,-1};
    matx_coo_d_t a{},small{},out{};
    matx_vec_d_t y{},short_y{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&a,2,2,3,r,c,vals),MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&small,2,2,1,r,c,vals),MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&out,2,2,3,nullptr,nullptr,nullptr),MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&alloc,&y,2,2,buf),MATX_OK);
    ASSERT_EQ(matx_vec_d_create(&alloc,&short_y,nullptr,1),MATX_OK);
    for(auto b:{matx_sparse_default(),matx_sparse_by_type(MATX_SPARSE_BACKEND_REFERENCE)}) {
        ASSERT_EQ(matx_spnnz_rows_coo_d(&b,a,short_y),MATX_ERR_INVALID_ARG);
        ASSERT_EQ(matx_spnnz_rows_coo_d(&b,a,y),MATX_OK);
        EXPECT_EQ(buf[0],2.0); EXPECT_EQ(buf[2],1.0);
        ASSERT_EQ(matx_spdiag_coo_d(&b,a,0,y),MATX_OK);
        EXPECT_EQ(buf[0],5.0); EXPECT_EQ(buf[2],4.0); EXPECT_EQ(buf[1],42.0);
        EXPECT_EQ(matx_transpose_coo_d(&b,a,small),MATX_ERR_INVALID_ARG);
        EXPECT_EQ(matx_spadd_coo_d(&b,1,a,1,a,small),MATX_ERR_INVALID_ARG);
        EXPECT_EQ(small->values[0],2.0);
        EXPECT_EQ(matx_spgemm_coo_d(&b,1,a,a,a),MATX_ERR_INVALID_ARG);
        ASSERT_EQ(matx_spadd_coo_d(&b,1,a,-1,a,out),MATX_OK);
        EXPECT_EQ(out->nnz,0);
        ASSERT_EQ(matx_spgemm_coo_d(&b,1,a,a,out),MATX_OK);
        EXPECT_EQ(out->nnz,2);
        ASSERT_EQ(matx_spdiag_coo_d(&b,out,0,y),MATX_OK);
        EXPECT_EQ(buf[0],25.0); EXPECT_EQ(buf[2],16.0);
        ASSERT_EQ(matx_sparse_optimize_d(&b,a),MATX_OK);
        double updated[]={1,1,2};
        ASSERT_EQ(matx_sparse_update_values_d(a,updated,3),MATX_OK);
        ASSERT_EQ(matx_spgemm_coo_d(&b,1,a,a,out),MATX_OK);
        EXPECT_EQ(out->values[0],4.0);
        ASSERT_EQ(matx_sparse_update_values_d(a,vals,3),MATX_OK);
    }
    matx_vec_d_destroy(&alloc,y);
    matx_vec_d_destroy(&alloc,short_y);
    for(auto m:{a,out,small}) matx_coo_sparse_d_destroy(&alloc,m);
}

TEST(compute_sparse, triangular_transpose_and_multiple_rhs)
{
    auto alloc=matx_alloc_default();
    matx_int_t r[]={0,1,1}, c[]={0,0,1};
    double vals[]={2,1,3};
    matx_coo_d_t a{},bad{};
    matx_dense_d_t rhs{};
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&a,2,2,3,r,c,vals),MATX_OK);
    ASSERT_EQ(matx_coo_sparse_d_create(&alloc,&bad,2,2,2,r,c,vals),MATX_OK);
    for(auto b:{matx_sparse_default(),matx_sparse_by_type(MATX_SPARSE_BACKEND_REFERENCE)}) {
        auto expected=b.kind==MATX_SPARSE_BACKEND_AOCL_SPARSE?b.kind:MATX_SPARSE_BACKEND_REFERENCE;
        EXPECT_EQ(matx_sparse_kernel_provider(&b,MATX_SPARSE_OP_SPTRSM),expected);
        for(auto layout:{MATX_ROW_MAJOR,MATX_COL_MAJOR}) {
            ASSERT_EQ(matx_dense_d_create(&alloc,&rhs,layout,2,2,nullptr),MATX_OK);
            auto at=[&](int i,int j)->double& {
                return rhs->data[spmm_test_offset(layout,rhs->stride,i,j)];
            };
            at(0,0)=5; at(1,0)=3; at(0,1)=8; at(1,1)=6;
            EXPECT_EQ(matx_sptrsm_coo_d(&b,MATX_LOWER,MATX_TRANS,MATX_NON_UNIT_DIAG,bad,rhs),MATX_ERR_INVALID_ARG);
            EXPECT_EQ(at(0,0),5.0);
            ASSERT_EQ(matx_sptrsm_coo_d(&b,MATX_LOWER,MATX_TRANS,MATX_NON_UNIT_DIAG,a,rhs),MATX_OK);
            EXPECT_NEAR(at(0,0),2,1e-12); EXPECT_NEAR(at(1,0),1,1e-12);
            EXPECT_NEAR(at(0,1),3,1e-12); EXPECT_NEAR(at(1,1),2,1e-12);
            matx_dense_d_destroy(&alloc,rhs);
            rhs=nullptr;
        }
    }
    matx_coo_sparse_d_destroy(&alloc,a);
    matx_coo_sparse_d_destroy(&alloc,bad);
}

TEST(compute_sparse, complex_compressed_and_adjoint)
{
    auto alloc=matx_alloc_default();
    auto backend=matx_sparse_default();
    matx_int_t r[]={0,1,1},c[]={0,0,1};
    matx_complex_d_t v[]={{1,1},{0,1},{2,0}},one{1,0},zero{};
    matx_coo_z_t a{};
    matx_vec_z_t x{},y{};
    ASSERT_EQ(matx_coo_sparse_z_create(&alloc,&a,2,2,3,r,c,v),MATX_OK);
    ASSERT_EQ(matx_vec_z_create(&alloc,&x,nullptr,2),MATX_OK);
    ASSERT_EQ(matx_vec_z_create(&alloc,&y,nullptr,2),MATX_OK);
    if (backend.kind==MATX_SPARSE_BACKEND_AOCL_SPARSE) {
        auto original=a->values;
        ASSERT_EQ(matx_sparse_optimize_z(&backend,a),MATX_OK);
        ASSERT_EQ(aocl_2_coo_z_i8(a),size_t(0));
        EXPECT_EQ(a->values,original);
    }
    x->data[0]={1,-3}; x->data[1]={4,0};
    ASSERT_EQ(matx_sptrsv_coo_z(&backend,MATX_LOWER,MATX_CONJ_TRANS,MATX_NON_UNIT_DIAG,a,x),MATX_OK);
    EXPECT_NEAR(x->data[0].real,1,1e-12);
    EXPECT_NEAR(x->data[0].imag,0,1e-12);
    EXPECT_NEAR(x->data[1].real,2,1e-12);
    for(auto layout:{MATX_ROW_MAJOR,MATX_COL_MAJOR}) {
        matx_compressed_z_t m{},p{};
        ASSERT_EQ(matx_compress_z(a,layout,0,&m),MATX_OK);
        auto mv=layout==MATX_ROW_MAJOR?matx_spmv_csr_z:matx_spmv_csc_z;
        auto gemm=layout==MATX_ROW_MAJOR?matx_spgemm_csr_z:matx_spgemm_csc_z;
        ASSERT_EQ(mv(one,m,x,zero,y),MATX_OK);
        EXPECT_NEAR(y->data[0].imag,1,1e-12);
        EXPECT_NEAR(y->data[1].real,4,1e-12);
        auto mm=layout==MATX_ROW_MAJOR?matx_spmm_csr_z:matx_spmm_csc_z;
        matx_dense_z_t rhs{},result{};
        matx_complex_d_t identity[]={one,zero,zero,one};
        ASSERT_EQ(matx_dense_z_create(&alloc,&rhs,layout,2,2,identity),MATX_OK);
        ASSERT_EQ(matx_dense_z_create(&alloc,&result,layout,2,2,nullptr),MATX_OK);
        ASSERT_EQ(matx_sparse_optimize_z(&backend,a),MATX_OK);
        ASSERT_EQ(matx_spmm_coo_z(&backend,one,a,rhs,zero,result),MATX_OK);
        ASSERT_EQ(mm(one,m,rhs,one,result),MATX_OK);
        ASSERT_EQ(mm(one,m,rhs,one,result),MATX_OK);
        EXPECT_NEAR(result->data[0].imag,3,1e-12);
        EXPECT_NEAR(result->data[spmm_test_offset(layout,result->stride,1,0)].imag,3,1e-12);
        EXPECT_NEAR(result->data[3].real,6,1e-12);
        EXPECT_NEAR(rhs->data[0].real,1,1e-12);
        matx_dense_z_destroy(&alloc,rhs);
        matx_dense_z_destroy(&alloc,result);
        ASSERT_EQ(gemm(m,m,&p),MATX_OK);
        ASSERT_EQ(mv(one,p,x,zero,y),MATX_OK);
        EXPECT_NEAR(y->data[0].imag,2,1e-12);
        EXPECT_NEAR(y->data[1].real,7,1e-12);
        EXPECT_NEAR(y->data[1].imag,3,1e-12);
        matx_compressed_z_destroy(&m);
        matx_compressed_z_destroy(&p);
    }
    matx_coo_sparse_z_destroy(&alloc,a);
    matx_vec_z_destroy(&alloc,x);
    matx_vec_z_destroy(&alloc,y);
}
