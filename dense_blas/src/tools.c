#include "matx/matx_dense_compute.h"
#include "matx/matx_log.h"

#include <suitesparse/GraphBLAS.h>

void free_grb_matrix(void* impl)
{
	GrB_Matrix_free(&impl);
}

void free_grb_vector(void* impl)
{
	GrB_Vector_free(&impl);
}

size_t coo_2_grb_d_i8(matx_coo_d_i8_t* A)
{
	GrB_Matrix_free(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	GrB_Matrix_new(&MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GrB_FP64, A->nrows, A->ncols);
	GrB_Info info = GrB_Matrix_import_FP64(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GrB_FP64, A->nrows, A->ncols, A->rows, A->columns, A->values,
		A->nnz, A->nnz, A->nnz, GrB_COO_FORMAT);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->type = MATX_HANDLE_TYPE_GRB_MATRIX;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = 1;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t dense_2_grb_d_i8(matx_dense_d_i8_t* A)
{
	GrB_Matrix_free(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	GrB_Matrix_new(&MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GrB_FP64, A->rows, A->cols);
	GrB_Info info = GxB_Matrix_import_FullC(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GrB_FP64, A->rows, A->cols, &A->data, A->rows * A->cols, false, NULL);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->type = MATX_HANDLE_TYPE_GRB_MATRIX;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = 1;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t grb_2_dense_d_i8(matx_dense_d_i8_t* A)
{
	GrB_Type t;
	matx_uint64_t s = 0;
	bool iso = false;
	GrB_Info info = GxB_Matrix_export_FullC(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, &t, &A->rows, &A->cols, &A->data, &s, &iso, NULL);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t grb_2_coo_d_i8(matx_coo_d_i8_t* A)
{
	GrB_Info info = GxB_Matrix_export_FC64(A->rows, A->columns, A->values, &A->nrows, &A->ncols, &A->nnz, GrB_COO_FORMAT, *(GrB_Matrix*)MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t vec_2_grb_d_i8(matx_vec_d_i8_t* v)
{
	GrB_Vector_free(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl);
	GrB_Info info = GrB_Vector_new(&MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, GrB_FP64, v->n);
	info = GxB_Vector_import_Full(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, GrB_FP64, v->n, &v->data, v->n, false, NULL);
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->type = MATX_HANDLE_TYPE_GRB_VECTOR;
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->valid = 1;
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->custom_free_func = &free_grb_vector;
	return 0;
}

size_t grb_2_vec_d_i8(matx_vec_d_i8_t* v)
{
	GrB_Type t = GrB_FP64;
	bool iso = false;
	GrB_Info info = GxB_Vector_export_Full(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, &t, &v->n, &v->data, &v->n, false, NULL);
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->custom_free_func = &free_grb_vector;
	return 0;
}

size_t coo_2_grb_z_i8(matx_coo_z_i8_t* A)
{
	GrB_Matrix_free(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	GrB_Matrix_new(&MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GxB_FC64, A->nrows, A->ncols);
	GrB_Info info = GxB_Matrix_import_FC64(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GxB_FC64, A->nrows, A->ncols, A->rows, A->columns, A->values,
		A->nnz, A->nnz, A->nnz, GrB_COO_FORMAT);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->type = MATX_HANDLE_TYPE_GRB_MATRIX;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = 1;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t dense_2_grb_z_i8(matx_dense_z_i8_t* A)
{
	GrB_Matrix_free(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	GrB_Matrix_new(&MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GxB_FC64, A->rows, A->cols);
	GrB_Info info = GxB_Matrix_import_FullC(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, GxB_FC64, A->rows, A->cols, &A->data, A->rows * A->cols, false, NULL);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->type = MATX_HANDLE_TYPE_GRB_MATRIX;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->valid = 1;
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t grb_2_dense_z_i8(matx_dense_z_i8_t* A)
{
	GrB_Type t;
	matx_uint64_t s = 0;
	bool iso = false;
	GrB_Info info = GxB_Matrix_export_FullC(MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl, &t, &A->rows, &A->cols, &A->data, &s, &iso, NULL);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t grb_2_coo_z_i8(matx_coo_z_i8_t* A)
{
	GrB_Info info = GxB_Matrix_export_FC64(A->rows, A->columns, A->values, &A->nrows, &A->ncols, &A->nnz, GrB_COO_FORMAT, *(GrB_Matrix*)MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->impl);
	MATX_HANDLE(A, MATX_HANDLE_TYPE_GRB_MATRIX)->custom_free_func = &free_grb_matrix;
	return 0;
}

size_t vec_2_grb_z_i8(matx_vec_z_i8_t* v)
{
	GrB_Vector_free(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl);
	GrB_Info info = GrB_Vector_new(&MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, GxB_FC64, v->n);
	info = GxB_Vector_import_Full(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, GxB_FC64, v->n, &v->data, v->n, false, NULL);
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->type = MATX_HANDLE_TYPE_GRB_VECTOR;
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->valid = 1;
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->custom_free_func = &free_grb_vector;
	return 0;
}

size_t grb_2_vec_z_i8(matx_vec_z_i8_t* v)
{
	GrB_Type t = GxB_FC64;
	bool iso = false;
	GrB_Info info = GxB_Vector_export_Full(MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->impl, &t, &v->n, &v->data, &v->n, false, NULL);
	MATX_HANDLE(v, MATX_HANDLE_TYPE_GRB_VECTOR)->custom_free_func = &free_grb_vector;
	return 0;
}