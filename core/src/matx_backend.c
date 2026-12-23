#include "matx/matx_backend.h"
#include <stdatomic.h>
#include <lapacke.h>

_Static_assert(sizeof(lapack_int) == sizeof(matx_blas_int_t), "LAPACK integer width mismatch");
#if MATX_ENABLE_OPENBLAS
#include <cblas.h>
_Static_assert(sizeof(blasint) == sizeof(matx_blas_int_t), "OpenBLAS integer width mismatch");
#define PROVIDER "OPENBLAS"
#define BLAS_NAME "OpenBLAS"
#define LAPACK_NAME "OpenBLAS"
#elif MATX_ENABLE_BLIS
#include <blis.h>
_Static_assert(sizeof(f77_int) == sizeof(matx_blas_int_t), "BLIS integer width mismatch");
#define PROVIDER "AMD_AOCL"
#define BLAS_NAME "BLIS"
#define LAPACK_NAME "libFLAME"
#elif MATX_ENABLE_NETLIB
#include <cblas.h>
_Static_assert(sizeof(CBLAS_INT) == sizeof(matx_blas_int_t), "CBLAS integer width mismatch");
#define PROVIDER "NETLIB"
#define BLAS_NAME "Netlib BLAS"
#define LAPACK_NAME "Netlib LAPACK"
#else
#error No BLAS provider
#endif

const char* matx_backend_get_name(void) { return PROVIDER; }
const char* matx_backend_get_blas_name(void) { return BLAS_NAME; }
const char* matx_backend_get_lapack_name(void) { return LAPACK_NAME; }
const char* matx_backend_get_version(void)
{
#if MATX_ENABLE_OPENBLAS
    return OPENBLAS_VERSION;
#elif MATX_ENABLE_BLIS
    return bli_info_get_version_str();
#else
    return "unknown";
#endif
}
const char* matx_backend_get_build_info(void)
{
#if MATX_ENABLE_OPENBLAS
    return openblas_get_config();
#else
    return MATX_INTEGER_SIZE == 64 ? PROVIDER " ILP64" : PROVIDER " LP64";
#endif
}
int matx_backend_get_integer_size(void) { return MATX_INTEGER_SIZE; }
int matx_get_num_threads(void)
{
#if MATX_ENABLE_OPENBLAS
    return openblas_get_num_threads();
#elif MATX_ENABLE_BLIS
    return (int)bli_thread_get_num_threads();
#else
    return 0;
#endif
}
int matx_get_max_threads(void)
{
#if MATX_ENABLE_OPENBLAS
    return openblas_get_num_procs();
#else
    return 0;
#endif
}
matx_status_t matx_set_num_threads(int n)
{
    if (n <= 0) return MATX_ERR_INVALID_ARG;
#if MATX_ENABLE_OPENBLAS
    openblas_set_num_threads(n);
#elif MATX_ENABLE_BLIS
    bli_thread_set_num_threads(n);
#else
    return MATX_ERR_NOT_SUPPORTED;
#endif
    return matx_get_num_threads() == n ? MATX_OK : MATX_ERR_NOT_SUPPORTED;
}
#if MATX_BATCH_OPENMP
static atomic_bool dynamic_batch = true;
#endif
matx_status_t matx_get_dynamic_threads(bool* enabled)
{
    if (!enabled) return MATX_ERR_INVALID_ARG;
#if MATX_BATCH_OPENMP
    *enabled = atomic_load(&dynamic_batch);
    return MATX_OK;
#else
    *enabled = false;
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
matx_status_t matx_set_dynamic_threads(bool enabled)
{
#if MATX_BATCH_OPENMP
    atomic_store(&dynamic_batch, enabled);
    return MATX_OK;
#else
    (void)enabled;
    return MATX_ERR_NOT_SUPPORTED;
#endif
}
bool matx_backend_has_feature(matx_feature_t f)
{
    switch (f) {
    case MATX_FEATURE_ILP64: return MATX_INTEGER_SIZE == 64;
    case MATX_FEATURE_COMPLEX:
    case MATX_FEATURE_BATCH_GEMM: return true;
    case MATX_FEATURE_DYNAMIC_THREADS: return MATX_BATCH_OPENMP != 0;
    case MATX_FEATURE_THREADS:
#if MATX_ENABLE_OPENBLAS
        return openblas_get_parallel() != 0;
#elif MATX_ENABLE_BLIS
        return true;
#else
        return false;
#endif
    default: return false;
    }
}
bool matx_backend_supports_complex(void) { return matx_backend_has_feature(MATX_FEATURE_COMPLEX); }
bool matx_backend_supports_ilp64(void) { return matx_backend_has_feature(MATX_FEATURE_ILP64); }
bool matx_backend_supports_batched_gemm(void) { return matx_backend_has_feature(MATX_FEATURE_BATCH_GEMM); }
matx_backend_info_t matx_backend_get_info(void)
{
    return (matx_backend_info_t){BLAS_NAME, LAPACK_NAME, matx_backend_get_version(),
        matx_backend_get_build_info(), MATX_INTEGER_SIZE, matx_get_num_threads(), matx_get_max_threads()};
}
// Conservative crossover for small square products. See matx_tune_gemm.
static atomic_int small_limit = MATX_ENABLE_OPENBLAS ? 4 : 16;
int matx_get_small_gemm_limit(void) { return atomic_load(&small_limit); }
matx_status_t matx_set_small_gemm_limit(int n)
{
    if (n < 0 || n > 256) return MATX_ERR_INVALID_ARG;
    atomic_store(&small_limit, n);
    return MATX_OK;
}
