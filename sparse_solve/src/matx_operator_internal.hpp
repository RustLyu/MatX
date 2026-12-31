#pragma once
#include "matx/matx_operator.h"
#include <functional>
template <class T> struct Operator {
    matx_int_t rows, cols;
    // Recompute on demand because COO values are borrowed and may change.
    std::function<double()> infinity_bound;
    std::function<matx_status_t(matx_trans_t, const T*, T*)> apply;
};
struct matx_op_d : Operator<double> {
};
struct matx_op_z : Operator<matx_complex_d_t> {
};

template <class A> double coo_infinity_bound(A a)
{
    std::vector<double> sums(a->nrows);
    for (matx_int_t i = 0; i < a->nnz; ++i)
        sums[a->rows[i]] += std::abs(matx_numeric::val(a->values[i]));
    return *std::max_element(sums.begin(), sums.end());
}
