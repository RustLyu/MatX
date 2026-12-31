#pragma once
#include "matx/matx_sparse_compute.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef matx_status_t (*matx_spgemm_job_t)(void* context);

/* Invoke job once synchronously on the caller with a dedicated native SpGEMM
 * team. threads includes the caller (1..8). cpu_ids is optional and follows
 * matx_spgemm_set_threads. spin_us (0..10000) bounds active waiting before
 * parking. The team is joined and the prior policy restored on return.
 * A nested team or policy change inside job is rejected. */
MATX_SPARSE_BLAS_API matx_status_t matx_spgemm_run_team_i8(int threads, const int* cpu_ids, int spin_us,
                                                           matx_spgemm_job_t job, void* context);

#ifdef __cplusplus
}
#endif
