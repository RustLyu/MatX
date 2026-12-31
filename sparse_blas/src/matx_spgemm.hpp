#pragma once
#include "matx/matx_sparse_compute.h"
#include <algorithm>
#include <cstdint>
#include <complex>
#include <limits>
#include <memory>
#include <vector>
#include <type_traits>
#if MATX_CSR_OPENMP
#include <omp.h>
#endif

struct matx_spgemm_plan_i8 {
    using I = matx_int_t;
    I rows, cols, nb;
    std::vector<I> left, inner, right, offsets, indices, slot;
    std::vector<size_t> start;
};

namespace matx_product
{
using I = matx_int_t;
using Plan = matx_spgemm_plan_i8;
using Pattern = matx_csr_pattern_t;

inline int workers(I rows, size_t work, size_t scratch = 0)
{
#if MATX_CSR_OPENMP
    if (rows >= 256 && work >= 48000 && !omp_in_parallel()) {
        // Bound additional private accumulators even for very wide matrices.
        int count = std::min(omp_get_max_threads(), int(std::min<size_t>(8, 1 + work / 48000)));
        while (count > 1 && scratch > (128u << 20) / count)
            --count;
        return count;
    }
#endif
    return 1;
}

template <class Prefix> I boundary(I rows, Prefix prefix, int part, int team)
{
    if (!part)
        return 0;
    if (part == team)
        return rows;
    const size_t total = prefix(rows);
    const size_t goal = total / team * part + (total % team) * part / team;
    I lo = 0, hi = rows;
    while (lo < hi) {
        I mid = lo + (hi - lo) / 2;
        if (prefix(mid) < goal)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

template <class T> struct Part {
    std::vector<I> columns;
    std::vector<T> values;
    matx_status_t status = MATX_OK;
};

// One pass over the product per partition. Never share a row accumulator.
// Partition cost uses the degrees of the right-hand rows actually visited.
template <class M> matx_status_t multiply(const M& a, const M& b, M& out)
{
    using T = typename decltype(out.values)::value_type;
    I rows = out.major(), cols = out.minor();
    if (a.values.empty() || b.values.empty())
        return MATX_OK;
    size_t work = 0;
    std::vector<size_t> prefix;
    bool split =
        workers(rows, std::numeric_limits<size_t>::max(), size_t(cols) * (sizeof(T) + sizeof(I))) > 1;
    if (split)
        prefix.resize(size_t(rows) + 1);
    for (I i = 0; i < rows; ++i) {
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            size_t degree = b.offsets[k + 1] - b.offsets[k];
            if (degree > SIZE_MAX - work)
                return MATX_ERR_INVALID_ARG;
            work += degree;
        }
        if (split)
            prefix[i + 1] = work;
    }
    if (!work)
        return MATX_OK;
    int team = split ? workers(rows, work, size_t(cols) * (sizeof(T) + sizeof(I))) : 1;
    std::vector<Part<T>> parts(team);
    auto bound = [&](int rank) { return boundary(rows, [&](I i) { return prefix[i]; }, rank, team); };
    auto compute = [&](int rank) {
        auto& part = parts[rank];
        try {
            I first = bound(rank), end = bound(rank + 1);
            if (first == end)
                return;
            size_t count = team == 1 ? work : prefix[end] - prefix[first];
            if (!count)
                return;
            const size_t hint = std::min(count, size_t(a.offsets[end] - a.offsets[first]) * 4);
            part.columns.reserve(hint);
            part.values.reserve(hint);
            std::vector<T> sums(cols);
            std::vector<I> mark(cols, -1), touched;
            for (I i = first; i < end; ++i) {
                touched.clear();
                for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
                    I k = a.indices[p];
                    for (I q = b.offsets[k]; q < b.offsets[k + 1]; ++q) {
                        I j = b.indices[q];
                        if (mark[j] != i) {
                            mark[j] = i;
                            touched.push_back(j);
                            sums[j] = {};
                        }
                        sums[j] += a.values[p] * b.values[q];
                    }
                }
                std::sort(touched.begin(), touched.end());
                for (I j : touched) {
                    if (sums[j] == T{})
                        continue;
                    if (part.values.size() >= MATX_INT_MAX) {
                        part.status = MATX_ERR_INVALID_ARG;
                        return;
                    }
                    part.columns.push_back(j);
                    part.values.push_back(sums[j]);
                    ++out.offsets[i + 1];
                }
            }
        } catch (const std::bad_alloc&) {
            part.status = MATX_ERR_OUT_OF_MEMORY;
        } catch (...) {
            part.status = MATX_ERR_INVALID_ARG;
        }
    };
#if MATX_CSR_OPENMP
    if (team > 1) {
#pragma omp parallel for schedule(static) num_threads(team)
        for (int rank = 0; rank < team; ++rank)
            compute(rank);
    } else
#endif
        compute(0);
    for (auto& part : parts)
        if (part.status != MATX_OK)
            return part.status;
    for (I i = 0; i < rows; ++i) {
        if (out.offsets[i + 1] > MATX_INT_MAX - out.offsets[i])
            return MATX_ERR_INVALID_ARG;
        out.offsets[i + 1] += out.offsets[i];
    }
    if (team == 1) {
        out.indices.swap(parts[0].columns);
        out.values.swap(parts[0].values);
    } else {
        out.indices.reserve(out.offsets.back());
        out.values.reserve(out.offsets.back());
        for (auto& part : parts) {
            out.indices.insert(out.indices.end(), part.columns.begin(), part.columns.end());
            out.values.insert(out.values.end(), part.values.begin(), part.values.end());
        }
    }
    return MATX_OK;
}

inline bool valid(const Pattern& p)
{
    if (p.rows <= 0 || p.rows == MATX_INT_MAX || p.cols <= 0 || p.nnz < 0 || !p.offsets ||
        (p.nnz && !p.indices) || p.offsets[0] != 0 || p.offsets[p.rows] != p.nnz)
        return false;
    for (I i = 0; i < p.rows; ++i)
        if (p.offsets[i] > p.offsets[i + 1])
            return false;
    for (I k = 0; k < p.nnz; ++k)
        if (p.indices[k] < 0 || p.indices[k] >= p.cols)
            return false;
    return true;
}

inline matx_status_t analyze(const Pattern& a, const Pattern& b, Plan** out)
{
    if (!out || *out || a.cols != b.rows || !valid(a) || !valid(b))
        return MATX_ERR_INVALID_ARG;
    auto plan = std::make_unique<Plan>();
    auto& m = *plan;
    m.rows = a.rows;
    m.cols = b.cols;
    m.nb = b.nnz;
    m.left.assign(a.offsets, a.offsets + a.rows + 1);
    if (a.nnz)
        m.inner.assign(a.indices, a.indices + a.nnz);
    m.right.assign(b.offsets, b.offsets + b.rows + 1);
    m.start.resize(size_t(a.rows) + 1);
    m.offsets.resize(size_t(a.rows) + 1);
    for (I i = 0; i < a.rows; ++i) {
        size_t count = m.start[i];
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            size_t degree = b.offsets[k + 1] - b.offsets[k];
            if (degree > m.slot.max_size() - count)
                return MATX_ERR_INVALID_ARG;
            count += degree;
        }
        m.start[i + 1] = count;
    }
    // One destination index per scalar product. The numeric pass follows
    // the original traversal, even for duplicates and unsorted input.
    m.slot.resize(m.start.back());
    // Temporarily store each path's column in slot. Sort only the unique
    // columns on grid-sized inputs. Avoid a dense table for very wide B.
    const bool dense = b.cols <= 2000000 && m.start.back() != 0;
    std::vector<I> lookup(dense ? b.cols : 0, -1), row;
    m.indices.reserve(std::min(m.start.back(), size_t(a.nnz) * 3));
    for (I i = 0; i < a.rows; ++i) {
        row.clear();
        size_t s = m.start[i];
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            for (I q = b.offsets[k]; q < b.offsets[k + 1]; ++q) {
                I j = b.indices[q];
                m.slot[s++] = j;
                if (!dense || lookup[j] != -2) {
                    row.push_back(j);
                    if (dense)
                        lookup[j] = -2;
                }
            }
        }
        std::sort(row.begin(), row.end());
        if (!dense)
            row.erase(std::unique(row.begin(), row.end()), row.end());
        if (row.size() > size_t(MATX_INT_MAX) - m.indices.size())
            return MATX_ERR_INVALID_ARG;
        I base = I(m.indices.size());
        for (I j : row) {
            if (dense)
                lookup[j] = I(m.indices.size());
            m.indices.push_back(j);
        }
        for (size_t t = m.start[i]; t < s; ++t) {
            I j = m.slot[t];
            m.slot[t] =
                dense ? lookup[j] : base + I(std::lower_bound(row.begin(), row.end(), j) - row.begin());
        }
        m.offsets[i + 1] = I(m.indices.size());
    }
    *out = plan.release();
    return MATX_OK;
}

template <class T> bool overlaps(const T* a, I na, const T* b, I nb)
{
    if (!na || !nb)
        return false;
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? (y - x) / sizeof(T) < size_t(na) : (x - y) / sizeof(T) < size_t(nb);
}

template <class T> matx_status_t numeric(const Plan& m, I na, const T* a, I nb, const T* b, I nc, T* c)
{
    if (na != m.left.back() || nb != m.nb || nc != m.offsets.back() || (na && !a) || (nb && !b) ||
        (nc && !c) || overlaps(a, na, c, nc) || overlaps(b, nb, c, nc))
        return MATX_ERR_INVALID_ARG;
    if (!nc)
        return MATX_OK;
    auto run = [&](I first, I end) {
        std::fill(c + m.offsets[first], c + m.offsets[end], T{});
        size_t s = m.start[first];
        for (I i = first; i < end; ++i)
            for (I p = m.left[i]; p < m.left[i + 1]; ++p) {
                I k = m.inner[p];
                for (I q = m.right[k]; q < m.right[k + 1]; ++q) {
                    T& dest = c[m.slot[s++]];
                    if constexpr (std::is_same_v<T, double>)
                        dest += a[p] * b[q];
                    else {
                        using Z = std::complex<double>;
                        Z z = Z(a[p].real, a[p].imag) * Z(b[q].real, b[q].imag);
                        dest.real += z.real();
                        dest.imag += z.imag();
                    }
                }
            }
    };
#if MATX_CSR_OPENMP
    int team = workers(m.rows, m.slot.size());
    if (team > 1) {
        auto split = [&](int rank) { return boundary(m.rows, [&](I i) { return m.start[i]; }, rank, team); };
#pragma omp parallel for schedule(static) num_threads(team)
        for (int rank = 0; rank < team; ++rank)
            run(split(rank), split(rank + 1));
    } else
#endif
        run(0, m.rows);
    return MATX_OK;
}
} // namespace matx_product
