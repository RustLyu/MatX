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
    std::vector<I> left, inner, right, offsets, indices;
    // Per-row destinations, selected by the widest output row.
    std::vector<uint8_t> small;
    std::vector<uint16_t> medium;
    std::vector<I> wide;
    std::shared_ptr<const char> identity = std::make_shared<char>();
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

// A single worker can append sorted rows directly. Buffer only the current
// row's paths, widening already written destinations once if necessary.
// The caller bounds both the scratch size and the conversion to uint32_t.
inline matx_status_t analyze_serial(const Pattern& a, const Pattern& b, Plan& m, size_t longest)
{
    constexpr uint32_t pending = UINT32_MAX;
    std::vector<uint32_t> lookup(b.cols), path(longest), row;
    m.small.resize(m.start.back());
    m.indices.reserve(std::min(m.start.back(), size_t(a.nnz) * 3));
    for (I i = 0; i < a.rows; ++i) {
        row.clear();
        size_t n = 0;
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            for (I q = b.offsets[k]; q < b.offsets[k + 1]; ++q) {
                auto j = uint32_t(b.indices[q]);
                path[n++] = j;
                if (lookup[j] != pending) {
                    lookup[j] = pending;
                    row.push_back(j);
                }
            }
        }
        if (row.size() > size_t(MATX_INT_MAX) - m.indices.size())
            return MATX_ERR_INVALID_ARG;
        std::sort(row.begin(), row.end());
        for (uint32_t d = 0; d < row.size(); ++d) {
            lookup[row[d]] = d;
            m.indices.push_back(I(row[d]));
        }
        m.offsets[i + 1] = I(m.indices.size());
        const size_t first = m.start[i];
        if (row.size() > 256 && m.medium.empty()) {
            m.medium.resize(m.start.back());
            std::copy_n(m.small.begin(), first, m.medium.begin());
            std::vector<uint8_t>().swap(m.small);
        }
        if (m.medium.empty()) {
            for (size_t k = 0; k < n; ++k)
                m.small[first + k] = uint8_t(lookup[path[k]]);
        } else {
            for (size_t k = 0; k < n; ++k)
                m.medium[first + k] = uint16_t(lookup[path[k]]);
        }
    }
    return MATX_OK;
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
    size_t longest = 0;
    for (I i = 0; i < a.rows; ++i) {
        size_t count = m.start[i];
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            size_t degree = b.offsets[k + 1] - b.offsets[k];
            if (degree > SIZE_MAX - count)
                return MATX_ERR_INVALID_ARG;
            count += degree;
        }
        longest = std::max(longest, count - m.start[i]);
        m.start[i + 1] = count;
    }
    const size_t paths = m.start.back();
    if (!paths) {
        *out = plan.release();
        return MATX_OK;
    }
    const bool dense = b.cols <= 2000000;
    const int team = workers(a.rows, paths, dense ? size_t(b.cols) * sizeof(I) : 0);
    if (team == 1 && dense && longest <= 65536) {
        auto rc = analyze_serial(a, b, m, longest);
        if (rc == MATX_OK)
            *out = plan.release();
        return rc;
    }
    // Count unique columns first. This gives exact allocation sizes and
    // disjoint output slices without merging per-thread copies.
    std::vector<matx_status_t> status(team, MATX_OK);
    auto pass = [&](auto* slots) {
        constexpr bool emit = !std::is_void_v<std::remove_pointer_t<decltype(slots)>>;
        auto process = [&](int rank) {
            try {
                auto prefix = [&](I i) { return m.start[i]; };
                I first = boundary(a.rows, prefix, rank, team);
                I end = boundary(a.rows, prefix, rank + 1, team);
                if (first == end)
                    return;
                std::vector<I> lookup(dense ? b.cols : 0, -1), row;
                for (I i = first; i < end; ++i) {
                    row.clear();
                    I count = 0;
                    auto visit = [&](auto fn) {
                        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
                            I k = a.indices[p];
                            for (I q = b.offsets[k]; q < b.offsets[k + 1]; ++q)
                                fn(b.indices[q]);
                        }
                    };
                    visit([&](I j) {
                        if (!dense)
                            row.push_back(j);
                        else if constexpr (emit) {
                            if (lookup[j] != -2) {
                                lookup[j] = -2;
                                row.push_back(j);
                            }
                        } else if (lookup[j] != i) {
                            lookup[j] = i;
                            ++count;
                        }
                    });
                    if (!dense || emit) {
                        std::sort(row.begin(), row.end());
                        if (!dense)
                            row.erase(std::unique(row.begin(), row.end()), row.end());
                        if (row.size() > size_t(MATX_INT_MAX)) {
                            status[rank] = MATX_ERR_INVALID_ARG;
                            return;
                        }
                        count = I(row.size());
                    }
                    if constexpr (!emit)
                        m.offsets[i + 1] = count;
                    else {
                        for (I d = 0; d < count; ++d) {
                            m.indices[m.offsets[i] + d] = row[d];
                            if (dense)
                                lookup[row[d]] = d;
                        }
                        size_t pos = m.start[i];
                        visit([&](I j) {
                            I d = dense ? lookup[j]
                                        : I(std::lower_bound(row.begin(), row.end(), j) - row.begin());
                            slots[pos++] = static_cast<std::remove_pointer_t<decltype(slots)>>(d);
                        });
                    }
                }
            } catch (const std::bad_alloc&) {
                status[rank] = MATX_ERR_OUT_OF_MEMORY;
            } catch (...) {
                status[rank] = MATX_ERR_INVALID_ARG;
            }
        };
#if MATX_CSR_OPENMP
        if (team > 1) {
#pragma omp parallel for schedule(static) num_threads(team)
            for (int rank = 0; rank < team; ++rank)
                process(rank);
        } else
#endif
            process(0);
        for (auto rc : status)
            if (rc != MATX_OK)
                return rc;
        return MATX_OK;
    };
    auto rc = pass(static_cast<void*>(nullptr));
    if (rc != MATX_OK)
        return rc;
    I widest = 0;
    for (I i = 0; i < a.rows; ++i) {
        widest = std::max(widest, m.offsets[i + 1]);
        if (m.offsets[i + 1] > MATX_INT_MAX - m.offsets[i])
            return MATX_ERR_INVALID_ARG;
        m.offsets[i + 1] += m.offsets[i];
    }
    m.indices.resize(m.offsets.back());
    auto fill = [&](auto& slots) {
        slots.resize(paths);
        return pass(slots.data());
    };
    rc = widest <= 256 ? fill(m.small) : widest <= 65536 ? fill(m.medium) : fill(m.wide);
    if (rc != MATX_OK)
        return rc;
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

template <class T, class U, class Slot>
void evaluate(const Plan& m, const T* a, const T* b, U* c, const Slot* slots)
{
    auto run = [&](I first, I end) {
        std::fill(c + m.offsets[first], c + m.offsets[end], U{});
        size_t s = m.start[first];
        for (I i = first; i < end; ++i)
            for (I p = m.left[i]; p < m.left[i + 1]; ++p) {
                I k = m.inner[p];
                for (I q = m.right[k]; q < m.right[k + 1]; ++q) {
                    U& dest = c[m.offsets[i] + slots[s++]];
                    if constexpr (std::is_same_v<T, double>)
                        dest += a[p] * b[q];
                    else {
                        using Z = std::complex<double>;
                        Z z = Z(a[p].real, a[p].imag) * Z(b[q].real, b[q].imag);
                        if constexpr (std::is_same_v<U, Z>)
                            dest += z;
                        else {
                            dest.real += z.real();
                            dest.imag += z.imag();
                        }
                    }
                }
            }
    };
#if MATX_CSR_OPENMP
    int team = workers(m.rows, m.start.back());
    if (team > 1) {
        auto split = [&](int rank) { return boundary(m.rows, [&](I i) { return m.start[i]; }, rank, team); };
#pragma omp parallel for schedule(static) num_threads(team)
        for (int rank = 0; rank < team; ++rank)
            run(split(rank), split(rank + 1));
    } else
#endif
        run(0, m.rows);
}

template <class T, class U>
matx_status_t numeric(const Plan& m, I na, const T* a, I nb, const T* b, I nc, U* c)
{
    if (na != m.left.back() || nb != m.nb || nc != m.offsets.back() || (na && !a) || (nb && !b) || (nc && !c))
        return MATX_ERR_INVALID_ARG;
    if constexpr (std::is_same_v<T, U>)
        if (overlaps(a, na, c, nc) || overlaps(b, nb, c, nc))
            return MATX_ERR_INVALID_ARG;
    if (!nc)
        return MATX_OK;
    if (!m.small.empty())
        evaluate(m, a, b, c, m.small.data());
    else if (!m.medium.empty())
        evaluate(m, a, b, c, m.medium.data());
    else
        evaluate(m, a, b, c, m.wide.data());
    return MATX_OK;
}
} // namespace matx_product
