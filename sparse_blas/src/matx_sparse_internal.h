#pragma once
#include "matx/matx_sparse_compute.h"
#ifdef __cplusplus
extern "C" {
#endif
matx_sparse_backend_t matx_sparse_native(void);
void matx_register_portable(matx_sparse_backend_t*);
void matx_register_triangular(matx_sparse_backend_t*);
void matx_register_products(matx_sparse_backend_t*);
void matx_register_aocl(matx_sparse_backend_t*);
void matx_register_graphblas(matx_sparse_backend_t*);
#ifdef __cplusplus
}
#endif
