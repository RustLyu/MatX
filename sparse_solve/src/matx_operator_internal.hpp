#pragma once
#include "matx/matx_operator.h"
#include <functional>
template <class T> struct Operator {
    matx_int_t rows, cols;
    std::function<matx_status_t(matx_trans_t, const T*, T*)> apply;
};
struct matx_op_d : Operator<double> {
};
struct matx_op_z : Operator<matx_complex_d_t> {
};
