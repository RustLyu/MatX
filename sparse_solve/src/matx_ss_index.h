#pragma once
#include "matx/matx_types.h"

// SuiteSparse selects index width independently of its BLAS integer ABI.
#if MATX_INTEGER_SIZE == 32
#define MATX_KLU(name) klu_##name
#define MATX_KLU_Z(name) klu_z_##name
#define MATX_CHOL(name) cholmod_##name
#define MATX_CHOL_INT CHOLMOD_INT
#define MATX_UMF_D(name) umfpack_di_##name
#define MATX_UMF_Z(name) umfpack_zi_##name
#define MATX_CS_D(name) cs_di##name
#define MATX_CS_Z(name) cs_ci##name
#else
#define MATX_KLU(name) klu_l_##name
#define MATX_KLU_Z(name) klu_zl_##name
#define MATX_CHOL(name) cholmod_l_##name
#define MATX_CHOL_INT CHOLMOD_LONG
#define MATX_UMF_D(name) umfpack_dl_##name
#define MATX_UMF_Z(name) umfpack_zl_##name
#define MATX_CS_D(name) cs_dl##name
#define MATX_CS_Z(name) cs_cl##name
#endif
