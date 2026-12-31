#pragma once
#include "matx/matx_operator.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Request finite eigenpairs. TARGET uses (A - shift B)^-1 B.
 For ordinary problems B may be NULL. The operator variant accepts a standard
 problem without shift-invert. Eigenvectors are complex columns of length n.
 With left=true, A^H v = conj(lambda) B^H v. The return code MATX_ERR_INTERNAL
 also indicates failure to converge. Inspect result.converged before using output. */
typedef enum {
    MATX_EIG_LM,
    MATX_EIG_SM,
    MATX_EIG_LR,
    MATX_EIG_SR,
    MATX_EIG_LI,
    MATX_EIG_SI,
    MATX_EIG_TARGET
} matx_eig_selection_t;
typedef struct {
    matx_int_t k, subspace, max_restarts;
    double tolerance;
    matx_eig_selection_t which;
    matx_complex_d_t shift;
    bool left;
} matx_eigs_options_t;
typedef struct {
    matx_int_t converged, restarts, applications;
} matx_eigs_result_t;

MATX_SPARSE_SOLVE_API matx_status_t matx_eigs_d_i8(const matx_sparse_linsolve_t* ls, matx_coo_d_i8_t a,
                                                   matx_coo_d_i8_t b, const matx_eigs_options_t* options,
                                                   matx_complex_d_t* eigenvalues,
                                                   matx_complex_d_t* eigenvectors, double* residuals,
                                                   matx_eigs_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_eigs_z_i8(const matx_sparse_linsolve_t* ls, matx_coo_z_i8_t a,
                                                   matx_coo_z_i8_t b, const matx_eigs_options_t* options,
                                                   matx_complex_d_t* eigenvalues,
                                                   matx_complex_d_t* eigenvectors, double* residuals,
                                                   matx_eigs_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_eigs_d_i8(matx_linear_operator_d_t a,
                                                            const matx_eigs_options_t* options,
                                                            matx_complex_d_t* eigenvalues,
                                                            matx_complex_d_t* eigenvectors, double* residuals,
                                                            matx_eigs_result_t* result);
MATX_SPARSE_SOLVE_API matx_status_t matx_operator_eigs_z_i8(matx_linear_operator_z_t a,
                                                            const matx_eigs_options_t* options,
                                                            matx_complex_d_t* eigenvalues,
                                                            matx_complex_d_t* eigenvectors, double* residuals,
                                                            matx_eigs_result_t* result);
#ifdef __cplusplus
}
#endif
