#pragma once
#include "matx/matx_types.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MATX_FEATURE_ILP64, MATX_FEATURE_COMPLEX, MATX_FEATURE_THREADS,
    MATX_FEATURE_BATCH_GEMM, MATX_FEATURE_DYNAMIC_THREADS
} matx_feature_t;

typedef struct {
    const char *blas_name, *lapack_name, *version, *build;
    int integer_bits, current_threads, max_threads;
} matx_backend_info_t;

MATX_CORE_API const char* matx_backend_get_name(void);
MATX_CORE_API const char* matx_backend_get_version(void);
MATX_CORE_API const char* matx_backend_get_blas_name(void);
MATX_CORE_API const char* matx_backend_get_lapack_name(void);
MATX_CORE_API const char* matx_backend_get_build_info(void);
MATX_CORE_API int matx_backend_get_integer_size(void);
MATX_CORE_API matx_backend_info_t matx_backend_get_info(void);
MATX_CORE_API bool matx_backend_has_feature(matx_feature_t feature);
MATX_CORE_API bool matx_backend_supports_ilp64(void);
MATX_CORE_API bool matx_backend_supports_complex(void);
MATX_CORE_API bool matx_backend_supports_batched_gemm(void);
/* Set process-wide thread policy before starting concurrent calls.
 * A count of zero from a getter means the provider cannot report it. */
MATX_CORE_API matx_status_t matx_set_num_threads(int count);
MATX_CORE_API int matx_get_num_threads(void);
MATX_CORE_API int matx_get_max_threads(void);
/* Controls MatX outer parallelism for independent strided GEMMs only. */
MATX_CORE_API matx_status_t matx_set_dynamic_threads(bool enabled);
MATX_CORE_API matx_status_t matx_get_dynamic_threads(bool* enabled);
MATX_CORE_API int matx_get_small_gemm_limit(void);
MATX_CORE_API matx_status_t matx_set_small_gemm_limit(int limit);

#ifdef __cplusplus
}
#endif
