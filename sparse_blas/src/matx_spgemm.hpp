#pragma once
#include "matx/matx_spgemm_team.h"
#include <algorithm>
#include <cstdint>
#include <complex>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include <type_traits>
#if MATX_CSR_OPENMP
#include <omp.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif
#endif

struct matx_spgemm_plan_i8 {
    using I = matx_int_t;
    I rows, cols, na, nb;
    template <class J> struct Traversal {
        std::vector<J> left, inner, right;
    };
    Traversal<int32_t> compact;
    Traversal<I> full;
    std::vector<I> offsets, indices;
    // Per-row destinations, selected by the widest output row.
    std::vector<uint8_t> small;
    std::vector<uint16_t> medium;
    std::vector<I> wide;
    std::shared_ptr<const char> identity = std::make_shared<char>();
    // Retain only the path cursors needed by the supported partition counts.
    size_t paths, path_begin[9][9]{};
    I cuts[9][9]{}; // cuts[team][rank], immutable across concurrent evaluations
};

namespace matx_product
{
using I = matx_int_t;
using Plan = matx_spgemm_plan_i8;
using Pattern = matx_csr_pattern_t;

struct Policy {
    int threads = 0;
    bool bind = false;
    int cpus[8]{};
};
inline thread_local Policy policy;

inline matx_status_t configure(int threads, const int* cpus)
{
    if (threads < 0 || threads > 8 || (cpus && !threads))
        return MATX_ERR_INVALID_ARG;
#if !MATX_CSR_OPENMP
    if (threads > 1 || cpus)
        return MATX_ERR_NOT_SUPPORTED;
#endif
    Policy next{threads, cpus != nullptr};
    if (cpus) {
#if MATX_CSR_OPENMP && defined(_WIN32)
        DWORD_PTR allowed, system;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system))
            return MATX_ERR_NOT_SUPPORTED;
#elif MATX_CSR_OPENMP && defined(__linux__)
        cpu_set_t allowed;
        if (sched_getaffinity(0, sizeof(allowed), &allowed))
            return MATX_ERR_NOT_SUPPORTED;
#else
        return MATX_ERR_NOT_SUPPORTED;
#endif
        for (int i = 0; i < threads; ++i) {
            int cpu = cpus[i];
            if (cpu < 0 || std::find(cpus, cpus + i, cpu) != cpus + i)
                return MATX_ERR_INVALID_ARG;
#if MATX_CSR_OPENMP && defined(_WIN32)
            if (size_t(cpu) >= sizeof(DWORD_PTR) * 8 || !(allowed & (DWORD_PTR(1) << cpu)))
                return MATX_ERR_INVALID_ARG;
#elif MATX_CSR_OPENMP && defined(__linux__)
            if (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed))
                return MATX_ERR_INVALID_ARG;
#endif
            next.cpus[i] = cpu;
        }
    }
    policy = next;
    return MATX_OK;
}

// Save and restore the actual worker's mask, including the caller's mask.
// The policy belongs to the initiating thread, not to the OpenMP worker.
struct ScopedCpu {
#if MATX_CSR_OPENMP && defined(_WIN32)
    DWORD_PTR old = 0;
    explicit ScopedCpu(int cpu)
    {
        if (cpu >= 0)
            old = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu);
    }
    ~ScopedCpu()
    {
        if (old)
            SetThreadAffinityMask(GetCurrentThread(), old);
    }
#elif MATX_CSR_OPENMP && defined(__linux__)
    cpu_set_t old;
    bool restore = false;
    explicit ScopedCpu(int cpu)
    {
        if (cpu >= 0 && !sched_getaffinity(0, sizeof(old), &old)) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpu, &one);
            restore = !sched_setaffinity(0, sizeof(one), &one);
        }
    }
    ~ScopedCpu()
    {
        if (restore)
            sched_setaffinity(0, sizeof(old), &old);
    }
#else
    explicit ScopedCpu(int) {}
#endif
};

} // namespace matx_product
#include "matx_spgemm_team.hpp"
namespace matx_product
{
template <class Fn> void partitions(int team, const Fn& fn)
{
#if MATX_CSR_OPENMP
    if (resident) {
        if (team > 1)
            resident->run(team, fn);
        else
            fn(0);
        return;
    }
    const Policy settings = policy;
    if (team > 1) {
#pragma omp parallel num_threads(team)
        {
            int tid = omp_get_thread_num();
            ScopedCpu affinity(settings.bind ? settings.cpus[tid] : -1);
            // A dynamic runtime may supply fewer workers than requested.
            for (int rank = tid; rank < team; rank += omp_get_num_threads())
                fn(rank);
        }
        return;
    }
    ScopedCpu affinity(settings.bind && !omp_in_parallel() ? settings.cpus[0] : -1);
#endif
    fn(0);
}

inline int workers(I rows, size_t work, size_t scratch = 0)
{
#if MATX_CSR_OPENMP
    if (work && !omp_in_parallel() && (policy.threads || (rows >= 256 && work >= 48000))) {
        // Bound additional private accumulators even for very wide matrices.
        int count = policy.threads
                        ? policy.threads
                        : std::min(omp_get_max_threads(), int(std::min<size_t>(8, 1 + work / 48000)));
#if _OPENMP >= 200805
        count = std::min(count, omp_get_thread_limit());
#endif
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

template <class T> size_t bytes(const std::vector<T>& v)
{
    return v.capacity() * sizeof(T);
}

template <class T> struct alignas(64) Part {
    std::vector<I> columns;
    std::vector<T> values;
    std::vector<I> mark, touched;
    std::vector<T> sums;
    size_t capacity() const
    {
        return bytes(columns) + bytes(values) + bytes(mark) + bytes(touched) + bytes(sums);
    }
    matx_status_t status = MATX_OK;
};

template <class T> struct Scratch {
    Part<T> parts[8];
    size_t capacity() const
    {
        size_t total = 0;
        for (auto& part : parts)
            total += part.capacity();
        return total;
    }
};
struct Workspace {
    std::vector<size_t> prefix;
    Scratch<double> real;
    Scratch<std::complex<double>> complex_data;
    size_t limit = 96u << 20;
    size_t capacity() const { return bytes(prefix) + real.capacity() + complex_data.capacity(); }
    void clear()
    {
        std::vector<size_t>().swap(prefix);
        real = {};
        complex_data = {};
    }
    void trim()
    {
        if (capacity() > limit)
            clear();
    }
};
extern thread_local Workspace workspace;
struct TrimOnExit {
    ~TrimOnExit() { workspace.trim(); }
};

template <class J> inline void sort_columns(std::vector<J>& row)
{
    if (row.size() < 2)
        return;
    if (row.size() > 16) {
        if (!std::is_sorted(row.begin(), row.end()))
            std::sort(row.begin(), row.end());
        return;
    }
    for (size_t k = 1; k < row.size(); ++k) {
        J value = row[k];
        if (value >= row[k - 1])
            continue;
        size_t j = k;
        do {
            row[j] = row[j - 1];
            --j;
        } while (j && row[j - 1] > value);
        row[j] = value;
    }
}

using Complex = std::complex<double>;
inline Complex complex_product(double ar, double ai, double br, double bi)
{
    const double re = ar * br - ai * bi, im = ar * bi + ai * br;
    // Preserve the standard library's recovery of infinite components.
    if (std::isunordered(re, im))
        return Complex(ar, ai) * Complex(br, bi);
    return {re, im};
}
inline Complex product(Complex a, Complex b)
{
    return complex_product(a.real(), a.imag(), b.real(), b.imag());
}
inline double product(double a, double b)
{
    return a * b;
}

// One pass over the product per partition. Never share a row accumulator.
// Partition cost uses the degrees of the right-hand rows actually visited.
template <class M> matx_status_t multiply(const M& a, const M& b, M& out, M* previous)
{
    using T = typename decltype(out.values)::value_type;
    I rows = out.major(), cols = out.minor();
    if (a.values.empty() || b.values.empty())
        return MATX_OK;
    size_t work = 0;
    TrimOnExit trim;
    auto& prefix = workspace.prefix;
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
    auto& scratch = []() -> Scratch<T>& {
        if constexpr (std::is_same_v<T, double>)
            return workspace.real;
        else
            return workspace.complex_data;
    }();
    auto* parts = scratch.parts;
    // Capture pointers, not TLS references, before entering the team.
    auto* costs = prefix.data();
    I cuts[9]{};
    cuts[team] = rows;
    for (int r = 1; r < team; ++r)
        cuts[r] = boundary(rows, [&](I i) { return costs[i]; }, r, team);
    auto bound = [&](int rank) { return cuts[rank]; };
    auto compute = [&](int rank) {
        auto& part = parts[rank];
        part.status = MATX_OK;
        part.columns.clear();
        part.values.clear();
        try {
            I first = bound(rank), end = bound(rank + 1);
            if (first == end)
                return;
            size_t count = team == 1 ? work : costs[end] - costs[first];
            if (!count)
                return;
            const size_t hint = std::min(count, size_t(a.offsets[end] - a.offsets[first]) * 4);
            part.columns.reserve(hint);
            part.values.reserve(hint);
            auto& sums = part.sums;
            auto& mark = part.mark;
            auto& touched = part.touched;
            sums.resize(cols);
            mark.assign(cols, -1);
            for (I i = first; i < end; ++i) {
                touched.clear();
                for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
                    I k = a.indices[p];
                    for (I q = b.offsets[k]; q < b.offsets[k + 1]; ++q) {
                        I j = b.indices[q];
                        const auto term = product(a.values[p], b.values[q]);
                        if (mark[j] != i) {
                            mark[j] = i;
                            touched.push_back(j);
                            sums[j] = T{} + term;
                        } else
                            sums[j] += term;
                    }
                }
                sort_columns(touched);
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
    partitions(team, compute);
    for (int k = 0; k < team; ++k)
        if (parts[k].status != MATX_OK)
            return parts[k].status;
    for (I i = 0; i < rows; ++i) {
        if (out.offsets[i + 1] > MATX_INT_MAX - out.offsets[i])
            return MATX_ERR_INVALID_ARG;
        out.offsets[i + 1] += out.offsets[i];
    }
    // Recycle an exclusively replaced, uncached output only after all
    // fallible computation has succeeded. Never borrow an input's storage.
    const size_t total = out.offsets.back();
    // A nonempty traversal can still cancel completely. Keep the new
    // matrix empty instead of importing the previous handle's values.
    if (!total)
        return MATX_OK;
    if (previous && previous != &a && previous != &b && previous->indices.capacity() >= total &&
        previous->values.capacity() >= total) {
        out.indices.swap(previous->indices);
        out.values.swap(previous->values);
    }
    if (team == 1) {
        out.indices.swap(parts[0].columns);
        out.values.swap(parts[0].values);
    } else {
        out.indices.resize(total);
        out.values.resize(total);
        partitions(team, [&](int rank) {
            const auto& part = parts[rank];
            if (part.columns.empty())
                return;
            I base = out.offsets[bound(rank)];
            std::copy(part.columns.begin(), part.columns.end(), out.indices.data() + base);
            std::copy(part.values.begin(), part.values.end(), out.values.data() + base);
        });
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
inline matx_status_t analyze_serial(const Pattern& a, const Pattern& b, Plan& m, size_t longest,
                                    const std::vector<size_t>& start)
{
    constexpr uint32_t pending = UINT32_MAX;
    std::vector<uint32_t> lookup(b.cols), path(longest), row;
    m.small.resize(start.back());
    m.indices.reserve(std::min(start.back(), size_t(a.nnz) * 3));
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
        sort_columns(row);
        for (uint32_t d = 0; d < row.size(); ++d) {
            lookup[row[d]] = d;
            m.indices.push_back(I(row[d]));
        }
        m.offsets[i + 1] = I(m.indices.size());
        const size_t first = start[i];
        if (row.size() > 256 && m.medium.empty()) {
            m.medium.resize(start.back());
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

// Keep a rank on the same contiguous row range across calls and batches.
// Prefer cache-line multiples for aligned double and complex output, but
// move a cut by at most 1% of a rank's nominal work. Keep the original
// cut for short or heavily skewed partitions.
inline void localize_cuts(Plan& m, const std::vector<size_t>& start)
{
    for (int team = 2; team <= 8; ++team) {
        const size_t budget = m.paths / team / 100;
        for (int r = 1; r < team; ++r) {
            auto& cut = m.cuts[team][r];
            const auto low = cut - std::min<I>(cut, 8);
            const auto high = cut + std::min<I>(m.rows - cut, 8);
            auto best = cut;
            size_t cost = SIZE_MAX;
            for (I j = low; j <= high; ++j) {
                if (j <= m.cuts[team][r - 1] || j >= m.cuts[team][r + 1] || m.offsets[j] % 8)
                    continue;
                const size_t delta = start[j] > start[cut] ? start[j] - start[cut] : start[cut] - start[j];
                if (delta <= budget && delta < cost) {
                    cost = delta;
                    best = j;
                }
            }
            cut = best;
            m.path_begin[team][r] = start[cut];
        }
    }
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
    m.na = a.nnz;
    auto store = [&](auto& v) {
        v.left.assign(a.offsets, a.offsets + a.rows + 1);
        if (a.nnz)
            v.inner.assign(a.indices, a.indices + a.nnz);
        v.right.assign(b.offsets, b.offsets + b.rows + 1);
    };
    // Output CSR remains at the public ABI width, even for huge column IDs.
    if (a.nnz <= INT32_MAX && b.nnz <= INT32_MAX && b.rows <= INT32_MAX)
        store(m.compact);
    else
        store(m.full);
    std::vector<size_t> start(size_t(a.rows) + 1);
    m.offsets.resize(size_t(a.rows) + 1);
    size_t longest = 0;
    for (I i = 0; i < a.rows; ++i) {
        size_t count = start[i];
        for (I p = a.offsets[i]; p < a.offsets[i + 1]; ++p) {
            I k = a.indices[p];
            size_t degree = b.offsets[k + 1] - b.offsets[k];
            if (degree > SIZE_MAX - count)
                return MATX_ERR_INVALID_ARG;
            count += degree;
        }
        longest = std::max(longest, count - start[i]);
        start[i + 1] = count;
    }
    for (int team = 1; team <= 8; ++team) {
        m.cuts[team][team] = a.rows;
        for (int rank = 1; rank < team; ++rank) {
            m.cuts[team][rank] = boundary(a.rows, [&](I i) { return start[i]; }, rank, team);
            m.path_begin[team][rank] = start[m.cuts[team][rank]];
        }
    }
    const size_t paths = m.paths = start.back();
    if (!paths) {
        *out = plan.release();
        return MATX_OK;
    }
    const bool dense = b.cols <= 2000000;
    const int team = workers(a.rows, paths, dense ? size_t(b.cols) * sizeof(I) : 0);
    if (team == 1 && dense && longest <= 65536) {
        auto rc = analyze_serial(a, b, m, longest, start);
        if (rc == MATX_OK) {
            localize_cuts(m, start);
            *out = plan.release();
        }
        return rc;
    }
    // Count unique columns first. This gives exact allocation sizes and
    // disjoint output slices without merging per-thread copies.
    std::vector<matx_status_t> status(team, MATX_OK);
    auto pass = [&](auto* slots) {
        constexpr bool emit = !std::is_void_v<std::remove_pointer_t<decltype(slots)>>;
        auto process = [&](int rank) {
            try {
                I first = m.cuts[team][rank];
                I end = m.cuts[team][rank + 1];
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
                        sort_columns(row);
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
                        size_t pos = start[i];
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
        partitions(team, process);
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
    localize_cuts(m, start);
    *out = plan.release();
    return MATX_OK;
}

template <class T> bool overlaps(const T* a, size_t na, const T* b, size_t nb)
{
    if (!na || !nb)
        return false;
    auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x <= y ? (y - x) / sizeof(T) < size_t(na) : (x - y) / sizeof(T) < size_t(nb);
}

template <class T, class U, class Slot>
void evaluate(const Plan& m, const T* left, const T* right, U* output, const Slot* slots, I batch = 1,
              size_t sa = 0, size_t sb = 0, size_t sc = 0)
{
    int team = workers(m.rows, m.paths);
    // One path per output implies that no destination is ever revisited.
    // Dispatch outside the loops, so overlapping products need no per-path flags.
    auto execute = [&](const auto& v, auto unique) {
        partitions(team, [&](int rank) {
            I first = m.cuts[team][rank], end = m.cuts[team][rank + 1];
            for (I t = 0; t < batch; ++t) {
                const T *a = left + t * sa, *b = right + t * sb;
                U* c = output + t * sc;
                size_t s = m.path_begin[team][rank];
                // Keep cleared rows hot while accumulating their contributions.
                for (I base = first; base < end;) {
                    const I last = base + std::min<I>(end - base, 128);
                    if constexpr (!decltype(unique)::value)
                        std::fill(c + m.offsets[base], c + m.offsets[last], U{});
                    for (I i = base; i < last; ++i) {
                        U* row = c + m.offsets[i];
                        for (auto p = v.left[i]; p < v.left[i + 1]; ++p) {
                            const size_t k = v.inner[p];
                            const T x = a[p];
                            for (auto q = v.right[k]; q < v.right[k + 1]; ++q) {
                                U& dest = row[slots[s++]];
                                // Keep +0 for signed-zero parity without reading stale output.
                                U prev{};
                                if constexpr (!decltype(unique)::value)
                                    prev = dest;
                                if constexpr (std::is_same_v<T, double>)
                                    dest = prev + x * b[q];
                                else {
                                    auto z = complex_product(x.real, x.imag, b[q].real, b[q].imag);
                                    if constexpr (std::is_same_v<U, Complex>)
                                        dest = prev + z;
                                    else
                                        dest = {prev.real + z.real(), prev.imag + z.imag()};
                                }
                            }
                        }
                    }
                    base = last;
                }
            }
        });
    };
    auto dispatch = [&](const auto& v) {
        if (m.paths == m.indices.size())
            execute(v, std::true_type{});
        else
            execute(v, std::false_type{});
    };
    if (m.compact.left.empty())
        dispatch(m.full);
    else
        dispatch(m.compact);
}

template <class T>
matx_status_t batch_numeric(const Plan& m, I batch, I na, const T* a, I sa, I nb, const T* b, I sb, I nc,
                            T* c, I sc)
{
    if (batch < 0 || na != m.na || nb != m.nb || nc != m.offsets.back() || sa < 0 || sb < 0 || sc < 0 ||
        (sa && sa < na) || (sb && sb < nb) || (batch > 1 && sc < nc))
        return MATX_ERR_INVALID_ARG;
    if (!batch)
        return MATX_OK;
    if ((na && !a) || (nb && !b) || (nc && !c))
        return MATX_ERR_INVALID_ARG;
    if (!nc)
        return MATX_OK;
    auto span = [&](I n, I stride, size_t& length) {
        constexpr size_t limit = PTRDIFF_MAX / sizeof(T);
        if (size_t(n) > limit || (stride && size_t(batch - 1) > (limit - size_t(n)) / size_t(stride)))
            return false;
        length = size_t(n) + size_t(batch - 1) * size_t(stride);
        return true;
    };
    size_t la, lb, lc;
    if (!span(na, sa, la) || !span(nb, sb, lb) || !span(nc, sc, lc) || overlaps(a, la, c, lc) ||
        overlaps(b, lb, c, lc))
        return MATX_ERR_INVALID_ARG;
    auto apply = [&](const auto& slots) { evaluate(m, a, b, c, slots.data(), batch, sa, sb, sc); };
    if (!m.small.empty())
        apply(m.small);
    else if (!m.medium.empty())
        apply(m.medium);
    else
        apply(m.wide);
    return MATX_OK;
}

template <class T, class U>
matx_status_t numeric(const Plan& m, I na, const T* a, I nb, const T* b, I nc, U* c)
{
    if (na != m.na || nb != m.nb || nc != m.offsets.back() || (na && !a) || (nb && !b) || (nc && !c))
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
