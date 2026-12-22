/* Private adapter for SuperLU 7.0.1, double real and double complex.
 * Dereferencing int dimensions here lets CBLAS widen them by value. */
#include <stdint.h>
#include <ctype.h>
#if MATX_SLU_AMD_AOCL
#include <blis.h>
_Static_assert(sizeof(f77_int) == 8, "Expected ILP64 BLIS");
#else
#if MATX_SLU_NETLIB
#define CBLAS_INT int64_t
#endif
#include <cblas.h>
#if MATX_SLU_OPENBLAS
_Static_assert(sizeof(blasint) == 8, "Expected ILP64 OpenBLAS");
#endif
#endif
#include "slu_dcomplex.h"

static CBLAS_TRANSPOSE op(const char *s)
{
    switch (toupper((unsigned char)*s)) {
    case 'N': return CblasNoTrans;
    case 'T': return CblasTrans;
    default: return CblasConjTrans;
    }
}
static CBLAS_UPLO triangle(const char *s)
{
    return *s == 'U' || *s == 'u' ? CblasUpper : CblasLower;
}
static CBLAS_DIAG diagonal(const char *s)
{
    return *s == 'U' || *s == 'u' ? CblasUnit : CblasNonUnit;
}

double matx_slu_dasum(int *n, double *x, int *inc)
{
    return cblas_dasum(*n, x, *inc);
}

double matx_slu_dnrm2(int *n, double *x, int *inc)
{
    return cblas_dnrm2(*n, x, *inc);
}

int matx_slu_idamax(int *n, double *x, int *inc)
{
    /* Fortran returns a one-based index, zero for empty inputs. */
    return *n <= 0 || *inc <= 0 ? 0 : 1 + (int)cblas_idamax(*n, x, *inc);
}

void matx_slu_dcopy(int *n, double *x, int *ix, double *y, int *iy)
{
    cblas_dcopy(*n, x, *ix, y, *iy);
}

void matx_slu_dswap(int *n, double *x, int *ix, double *y, int *iy)
{
    cblas_dswap(*n, x, *ix, y, *iy);
}

void matx_slu_daxpy(int *n, double *a, double *x, int *ix, double *y, int *iy)
{
    cblas_daxpy(*n, *a, x, *ix, y, *iy);
}

void matx_slu_dgemv(char *trans, int *m, int *n, double *alpha, double *a,
    int *lda, double *x, int *ix, double *beta, double *y, int *iy)
{
    cblas_dgemv(CblasColMajor, op(trans), *m, *n, *alpha, a, *lda, x, *ix, *beta, y, *iy);
}

void matx_slu_dgemm(const char *ta, const char *tb, const int *m, const int *n,
    const int *k, const double *alpha, const double *a, const int *lda,
    const double *b, const int *ldb, const double *beta, double *c, const int *ldc)
{
    cblas_dgemm(CblasColMajor, op(ta), op(tb), *m, *n, *k,
        *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
}

void matx_slu_dtrsv(char *uplo, char *trans, char *diag, int *n,
    double *a, int *lda, double *x, int *inc)
{
    cblas_dtrsv(CblasColMajor, triangle(uplo), op(trans), diagonal(diag), *n, a, *lda, x, *inc);
}

void matx_slu_dtrsm(char *side, char *uplo, char *trans, char *diag,
    int *m, int *n, double *alpha, double *a, int *lda, double *b, int *ldb)
{
    cblas_dtrsm(CblasColMajor, *side == 'L' || *side == 'l' ? CblasLeft : CblasRight,
        triangle(uplo), op(trans), diagonal(diag), *m, *n, *alpha, a, *lda, b, *ldb);
}

double matx_slu_dzasum(int *n, doublecomplex *x, int *inc)
{
    return cblas_dzasum(*n, x, *inc);
}

double matx_slu_dznrm2(int *n, doublecomplex *x, int *inc)
{
    return cblas_dznrm2(*n, x, *inc);
}

int matx_slu_izamax(int *n, doublecomplex *x, int *inc)
{
    /* Fortran returns a one-based index, zero for empty inputs. */
    return *n <= 0 || *inc <= 0 ? 0 : 1 + (int)cblas_izamax(*n, x, *inc);
}

void matx_slu_zcopy(int *n, doublecomplex *x, int *ix, doublecomplex *y, int *iy)
{
    cblas_zcopy(*n, x, *ix, y, *iy);
}

void matx_slu_zswap(int *n, doublecomplex *x, int *ix, doublecomplex *y, int *iy)
{
    cblas_zswap(*n, x, *ix, y, *iy);
}

void matx_slu_zaxpy(int *n, doublecomplex *a, doublecomplex *x, int *ix, doublecomplex *y, int *iy)
{
    cblas_zaxpy(*n, a, x, *ix, y, *iy);
}

void matx_slu_zgemv(char *trans, int *m, int *n, doublecomplex *alpha, doublecomplex *a,
    int *lda, doublecomplex *x, int *ix, doublecomplex *beta, doublecomplex *y, int *iy)
{
    cblas_zgemv(CblasColMajor, op(trans), *m, *n, alpha, a, *lda, x, *ix, beta, y, *iy);
}

void matx_slu_zgemm(const char *ta, const char *tb, const int *m, const int *n,
    const int *k, const doublecomplex *alpha, const doublecomplex *a, const int *lda,
    const doublecomplex *b, const int *ldb, const doublecomplex *beta, doublecomplex *c, const int *ldc)
{
    cblas_zgemm(CblasColMajor, op(ta), op(tb), *m, *n, *k,
        alpha, a, *lda, b, *ldb, beta, c, *ldc);
}

void matx_slu_ztrsv(char *uplo, char *trans, char *diag, int *n,
    doublecomplex *a, int *lda, doublecomplex *x, int *inc)
{
    cblas_ztrsv(CblasColMajor, triangle(uplo), op(trans), diagonal(diag), *n, a, *lda, x, *inc);
}

void matx_slu_ztrsm(char *side, char *uplo, char *trans, char *diag,
    int *m, int *n, doublecomplex *alpha, doublecomplex *a, int *lda, doublecomplex *b, int *ldb)
{
    cblas_ztrsm(CblasColMajor, *side == 'L' || *side == 'l' ? CblasLeft : CblasRight,
        triangle(uplo), op(trans), diagonal(diag), *m, *n, alpha, a, *lda, b, *ldb);
}
