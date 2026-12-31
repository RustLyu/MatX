#include "matx_test_harness.h"
#include "matx/matx_phasor.h"
#include "matx/matx_sparse_edit.h"
#include "matx/matx_eigs.h"
#include <vector>
#include <numbers>
namespace
{
using I = matx_int_t;
using C = matx_complex_d_t;
struct Mat {
    matx_alloc_t alloc = matx_alloc_default();
    matx_coo_d_t a{};
    Mat(I n, I count) { matx_coo_sparse_d_create(&alloc, &a, n, n, count, nullptr, nullptr, nullptr); }
    ~Mat() { matx_coo_sparse_d_destroy(&alloc, a); }
    void set(I k, I i, I j, double v)
    {
        a->rows[k] = i;
        a->columns[k] = j;
        a->values[k] = v;
    }
};
} // namespace
TEST(advanced, phasor_and_indexed_vectors)
{
    auto a = matx_alloc_default();
    double mag[] = {2, 99, 3, 99, 4}, angle[] = {0, std::numbers::pi / 2, std::numbers::pi},
           result[] = {0, 0, 0};
    matx_vec_d_t m{}, theta{}, y{};
    matx_vec_z_t z{};
    ASSERT_EQ(matx_vec_d_wrap(&a, &m, 3, 2, mag), MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&a, &theta, 3, 1, angle), MATX_OK);
    ASSERT_EQ(matx_vec_d_wrap(&a, &y, 3, 1, result), MATX_OK);
    ASSERT_EQ(matx_vec_z_create(&a, &z, nullptr, 3), MATX_OK);
    ASSERT_EQ(matx_vec_polar_d(m, theta, z), MATX_OK);
    EXPECT_NEAR(z->data[1].imag, 3, 1e-14);
    ASSERT_EQ(matx_vec_arg_z(z, y), MATX_OK);
    EXPECT_NEAR(result[1], angle[1], 1e-14);
    ASSERT_EQ(matx_vec_mul_conj_z(z, z, z), MATX_OK);
    EXPECT_NEAR(z->data[2].real, 16, 1e-14);
    I idx[] = {2, 0, 2};
    ASSERT_EQ(matx_vec_gather_d(m, idx, y), MATX_OK);
    EXPECT_EQ(result[0], 4.);
    ASSERT_EQ(matx_vec_scatter_add_d(y, idx, y), MATX_OK);
    EXPECT_EQ(result[2], 12.);
    EXPECT_EQ(result[0], 6.);
    idx[2] = 3;
    EXPECT_EQ(matx_vec_scatter_d(m, idx, y), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(result[2], 12.);
    EXPECT_EQ(mag[1], 99.);
    matx_vec_z_destroy(&a, z);
    for (auto v : {m, theta, y})
        matx_vec_d_destroy(&a, v);
}
TEST(advanced, coo_edits_and_blocks)
{
    Mat m(2, 3), out(4, 9), tiny(2, 1);
    m.set(0, 1, 0, 2);
    m.set(1, 0, 1, 3);
    m.set(2, 1, 0, 4);
    matx_sparse_pattern_t p{};
    EXPECT_EQ(matx_sparse_pattern_create_d(m.a, &p), MATX_ERR_INVALID_ARG);
    ASSERT_EQ(matx_sparse_sum_duplicates_d(m.a), MATX_OK);
    ASSERT_EQ(m.a->nnz, 2);
    EXPECT_EQ(m.a->values[1], 6.);
    ASSERT_EQ(matx_sparse_pattern_create_d(m.a, &p), MATX_OK);
    I r[] = {1, 1}, c[] = {0, 0}, slots[2];
    double u[] = {1, 2};
    ASSERT_EQ(matx_sparse_find_positions(p, 2, r, c, slots), MATX_OK);
    auto b = matx_sparse_default();
    ASSERT_EQ(matx_sparse_optimize_d(&b, m.a), MATX_OK);
    ASSERT_EQ(matx_sparse_add_indexed_d(m.a, 2, slots, u), MATX_OK);
    EXPECT_EQ(m.a->values[1], 9.);
    Mat square(2, 4);
    ASSERT_EQ(matx_spgemm_coo_d(&b, 1, m.a, m.a, square.a), MATX_OK);
    EXPECT_EQ(square.a->values[0], 27.);
    slots[1] = 2;
    EXPECT_EQ(matx_sparse_update_indexed_d(m.a, 2, slots, u), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(m.a->values[1], 9.);
    matx_coo_d_t parts[] = {m.a, m.a};
    EXPECT_EQ(matx_sparse_block_diag_d(2, parts, tiny.a), MATX_ERR_INVALID_ARG);
    ASSERT_EQ(matx_sparse_block_diag_d(2, parts, out.a), MATX_OK);
    EXPECT_EQ(out.a->nnz, 4);
    ASSERT_EQ(matx_sparse_add_block_d(out.a, 2, 2, m.a), MATX_OK);
    ASSERT_EQ(matx_sparse_get_block_d(out.a, 2, 2, 2, 2, out.a), MATX_OK);
    EXPECT_EQ(out.a->values[1], 18.);
    I perm[] = {1, 0};
    ASSERT_EQ(matx_sparse_symperm_d(out.a, perm, out.a), MATX_OK);
    EXPECT_EQ(out.a->values[0], 18.);
    ASSERT_EQ(matx_sparse_pattern_destroy(&p), MATX_OK);
}
TEST(advanced, complex_adjoint_products)
{
    auto alloc = matx_alloc_default();
    auto b = matx_sparse_default();
    I r[] = {0, 1}, c[] = {1, 0};
    C v[] = {{1, 2}, {0, 3}}, one{1, 0}, zero{};
    matx_coo_z_t a{}, out{};
    matx_vec_z_t x{};
    ASSERT_EQ(matx_coo_sparse_z_create(&alloc, &a, 2, 2, 2, r, c, v), MATX_OK);
    ASSERT_EQ(matx_coo_sparse_z_create(&alloc, &out, 2, 2, 4, nullptr, nullptr, nullptr), MATX_OK);
    ASSERT_EQ(matx_vec_z_create(&alloc, &x, nullptr, 2), MATX_OK);
    x->data[0] = x->data[1] = one;
    ASSERT_EQ(matx_spmv_ex_z(&b, MATX_CONJ_TRANS, one, a, x, zero, x), MATX_OK);
    EXPECT_EQ(x->data[0].imag, -3.);
    EXPECT_EQ(x->data[1].real, 1.);
    ASSERT_EQ(matx_spgemm_ex_z(&b, MATX_CONJ_TRANS, MATX_NO_TRANS, one, a, a, zero, out), MATX_OK);
    ASSERT_EQ(out->nnz, 2);
    EXPECT_EQ(out->values[0].real, 9.);
    EXPECT_EQ(out->values[1].real, 5.);
    ASSERT_EQ(matx_spgemm_ex_z(&b, MATX_CONJ_TRANS, MATX_NO_TRANS, one, a, a, one, out), MATX_OK);
    EXPECT_EQ(out->values[1].real, 10.);
    Mat real(4, 8);
    ASSERT_EQ(matx_sparse_complex_to_real_block_z(a, real.a), MATX_OK);
    EXPECT_EQ(real.a->nnz, 6);
    matx_vec_z_destroy(&alloc, x);
    matx_coo_sparse_z_destroy(&alloc, a);
    matx_coo_sparse_z_destroy(&alloc, out);
}
TEST(advanced, schur_and_block_elimination)
{
    auto ls = matx_sparse_linsolve_default(matx_alloc_default());
    if (!ls.vt.solve_ex_d)
        return;
    Mat a(1, 1), b(1, 1), c(1, 1), d(1, 1), s(1, 1);
    a.set(0, 0, 0, 5);
    b.set(0, 0, 0, 2);
    c.set(0, 0, 0, 3);
    d.set(0, 0, 0, 2);
    s.set(0, 0, 0, 2);
    matx_factor_sparse_d_t fd{}, fs{};
    ASSERT_EQ(matx_factor_csc_d(&ls, d.a, &fd), MATX_OK);
    ASSERT_EQ(matx_factor_csc_d(&ls, s.a, &fs), MATX_OK);
    matx_linear_operator_d_t op{}, sum{}, prod{};
    ASSERT_EQ(matx_sparse_schur_operator_d(a.a, b.a, c.a, &ls, &fd, &op), MATX_OK);
    double val = 0;
    ASSERT_EQ(matx_operator_materialize_d(op, &val), MATX_OK);
    EXPECT_NEAR(val, 2, 1e-12);
    ASSERT_EQ(matx_operator_add_d(op, op, &sum), MATX_OK);
    ASSERT_EQ(matx_operator_compose_d(sum, op, &prod), MATX_OK);
    matx_operator_destroy_d(&sum);
    matx_operator_destroy_d(&op);
    double v[] = {1, 2};
    ASSERT_EQ(matx_operator_apply_matrix_d(prod, MATX_TRANS, 2, v, v), MATX_OK);
    EXPECT_NEAR(v[1], 16, 1e-12);
    double r1 = 9, r2 = 7, x = 0, y = 0;
    ASSERT_EQ(matx_sparse_block_solve_d(b.a, c.a, &ls, &fd, &fs, &r1, &r2, &x, &y), MATX_OK);
    EXPECT_NEAR(x, 1, 1e-12);
    EXPECT_NEAR(y, 2, 1e-12);
    matx_operator_destroy_d(&prod);
    matx_factor_csc_d_destroy(&ls, &fs);
    matx_factor_csc_d_destroy(&ls, &fd);
}
TEST(advanced, finite_modes_of_singular_pencil)
{
    auto ls = matx_sparse_linsolve_default(matx_alloc_default());
    if (!ls.vt.solve_ex_z)
        return;
    Mat a(3, 3), b(3, 2);
    a.set(0, 0, 0, -1);
    a.set(1, 1, 1, 6);
    a.set(2, 2, 2, 4);
    b.set(0, 0, 0, 1);
    b.set(1, 1, 1, 2);
    matx_eigs_options_t o{2, 3, 0, 1e-10, MATX_EIG_TARGET, {2, 0.25}, false};
    C w[2], x[6];
    double r[2];
    matx_eigs_result_t result{};
    for (bool left : {false, true}) {
        o.left = left;
        ASSERT_EQ(matx_eigs_d(&ls, a.a, b.a, &o, w, x, r, &result), MATX_OK);
        ASSERT_EQ(result.converged, 2);
        EXPECT_NEAR(w[0].real, 3, 1e-10);
        EXPECT_NEAR(w[1].real, -1, 1e-10);
        EXPECT_NEAR(w[1].imag, 0, 1e-10);
        EXPECT_NEAR(r[0], 0, 1e-10);
    }
}
TEST(advanced, restarted_operator_eigenpairs)
{
    Mat a(30, 30);
    for (I i = 0; i < 30; i++)
        a.set(i, i, i, i + 1);
    matx_linear_operator_d_t op{};
    ASSERT_EQ(matx_operator_from_coo_d(a.a, &op), MATX_OK);
    matx_eigs_options_t o{2, 12, 80, 1e-9, MATX_EIG_LR, {}, false};
    C w[2], x[60];
    double r[2];
    matx_eigs_result_t result{};
    ASSERT_EQ(matx_operator_eigs_d(op, &o, w, x, r, &result), MATX_OK);
    EXPECT_NEAR(w[0].real, 30, 1e-7);
    EXPECT_NEAR(w[1].real, 29, 1e-7);
    EXPECT_EQ(result.restarts > 0, true);
    o.max_restarts = 0;
    EXPECT_EQ(matx_operator_eigs_d(op, &o, w, x, r, &result), MATX_ERR_INTERNAL);
    matx_operator_destroy_d(&op);
}
TEST(advanced, complex_left_modes)
{
    auto alloc = matx_alloc_default();
    matx_coo_z_t a{};
    I r[] = {0, 0, 1}, c[] = {0, 1, 1};
    C v[] = {{-1, 2}, {2, 1}, {1, -2}};
    ASSERT_EQ(matx_coo_sparse_z_create(&alloc, &a, 2, 2, 3, r, c, v), MATX_OK);
    matx_eigs_options_t o{1, 2, 0, 1e-10, MATX_EIG_LI, {}, true};
    C w{}, x[2];
    double res;
    matx_eigs_result_t result{};
    ASSERT_EQ(matx_eigs_z(nullptr, a, nullptr, &o, &w, x, &res, &result), MATX_OK);
    EXPECT_NEAR(w.real, -1, 1e-10);
    EXPECT_NEAR(w.imag, 2, 1e-10);
    EXPECT_NEAR(res, 0, 1e-10);
    matx_coo_sparse_z_destroy(&alloc, a);
}

TEST(advanced, zero_mode_and_generalized_scaling)
{
    Mat a(3, 3), b(3, 3);
    for (I i = 0; i < 3; i++) {
        a.set(i, i, i, 2 * i);
        b.set(i, i, i, i + 1);
    }
    matx_eigs_options_t o{1, 3, 0, 1e-10, MATX_EIG_SM, {}, false};
    C w{};
    double res = 0;
    matx_eigs_result_t info{};
    ASSERT_EQ(matx_eigs_d(nullptr, a.a, nullptr, &o, &w, nullptr, &res, &info), MATX_OK);
    EXPECT_NEAR(w.real, 0, 1e-10);
    auto ls = matx_sparse_linsolve_default(matx_alloc_default());
    if (ls.vt.solve_ex_z) {
        o.which = MATX_EIG_LR;
        ASSERT_EQ(matx_eigs_d(&ls, a.a, b.a, &o, &w, nullptr, &res, &info), MATX_OK);
        EXPECT_NEAR(w.real, 4. / 3, 1e-10);
    }
    o.subspace = 0;
    EXPECT_EQ(matx_eigs_d(nullptr, a.a, nullptr, &o, &w, nullptr, &res, &info), MATX_ERR_INVALID_ARG);
    EXPECT_EQ(info.converged, 0);
}
TEST(advanced, indexed_updates_and_transposed_dense_product)
{
    Mat a(2, 3);
    a.set(0, 0, 0, 1);
    a.set(1, 0, 1, 2);
    a.set(2, 1, 1, 3);
    I index[] = {1, 1};
    double v[] = {4, 5};
    ASSERT_EQ(matx_sparse_update_indexed_d(a.a, 2, index, v), MATX_OK);
    EXPECT_EQ(a.a->values[1], 5.);
    auto backend = matx_sparse_default();
    auto alloc = matx_alloc_default();
    double data[] = {1, 2, 99, 3, 4, 99};
    matx_dense_d_t d{};
    ASSERT_EQ(matx_dense_d_wrap(&alloc, &d, 2, 2, 3, MATX_ROW_MAJOR, data), MATX_OK);
    ASSERT_EQ(matx_spmm_ex_d(&backend, MATX_TRANS, MATX_TRANS, 1, a.a, d, 1, d), MATX_OK);
    EXPECT_EQ(data[0], 2.);
    EXPECT_EQ(data[1], 5.);
    EXPECT_EQ(data[2], 99.);
    EXPECT_EQ(data[3], 14.);
    EXPECT_EQ(data[4], 31.);
    ASSERT_EQ(matx_sparse_zero_values_d(a.a), MATX_OK);
    EXPECT_EQ(a.a->nnz, 3);
    ASSERT_EQ(matx_sparse_remove_zeros_d(a.a), MATX_OK);
    EXPECT_EQ(a.a->nnz, 0);
    matx_dense_d_destroy(&alloc, d);
}

TEST(advanced, small_mode_requires_local_accuracy)
{
    Mat a(5, 5);
    for (I i = 0; i < 5; i++)
        a.set(i, i, i, i == 4 ? 1e16 : i + 1.);
    matx_linear_operator_d_t op{};
    ASSERT_EQ(matx_operator_from_coo_d(a.a, &op), MATX_OK);
    matx_eigs_options_t o{1, 3, 0, 1e-10, MATX_EIG_SM, {}, false};
    C w{};
    double res{};
    matx_eigs_result_t info{};
    EXPECT_EQ(matx_operator_eigs_d(op, &o, &w, nullptr, &res, &info), MATX_ERR_INTERNAL);
    EXPECT_EQ(info.converged, 0);
    matx_operator_destroy_d(&op);
}