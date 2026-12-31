#pragma once
#include "../../core/src/matx_numeric.hpp"
// Keep the selected provider's integer ABI and use its C++ complex layout.
#define LAPACK_COMPLEX_CUSTOM
#define lapack_complex_float std::complex<float>
#define lapack_complex_double std::complex<double>
#include <lapacke.h>
static_assert(sizeof(lapack_int) == sizeof(matx_int_t));
