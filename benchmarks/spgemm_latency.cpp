#include <matx/matx_spgemm_team.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cstring>
#include <thread>
#if defined(__linux__)
#include <sys/resource.h>
#endif

using I = matx_int_t;
using Z = matx_complex_d_t;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
    const bool gap = argc == 2 && std::strcmp(argv[1], "--gap") == 0;
    if (argc > 1 && !gap)
        return 1;
    constexpr I n = 4096;
    std::vector<I> offsets(n + 1), cols;
    std::vector<Z> values;
    for (I i = 0; i < n; ++i) {
        for (I d = -1; d <= 1; ++d) {
            cols.push_back((i + n + d) % n);
            values.push_back(d ? Z{1, 1} : Z{-2, -2});
        }
        offsets[i + 1] = I(cols.size());
    }
    matx_csr_pattern_t a{n, n, I(cols.size()), offsets.data(), cols.data()}, c{};
    matx_spgemm_plan_t plan{};
    if (matx_spgemm_analyze(&a, &a, &plan) || matx_spgemm_pattern(plan, &c) || c.nnz != 5 * n)
        return 1;
    std::vector<Z> out(c.nnz);
    std::puts("spin_us,calls,p50_us,p95_us,p99_us,p999_us,max_us,over1ms,cpu_pct,context_switches");
    for (int spin : {0, 20, 200}) {
        auto run = [&]() -> matx_status_t {
            std::vector<double> times(gap ? 500 : 5000);
#if defined(__linux__)
            rusage before{}, after{};
#endif
            Clock::time_point start;
            for (int k = -50; k < int(times.size()); ++k) {
                if (k == 0) {
#if defined(__linux__)
                    getrusage(RUSAGE_SELF, &before);
#endif
                    start = Clock::now();
                }
                if (gap)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                auto t = Clock::now();
                auto rc = matx_spgemm_numeric_z(plan, a.nnz, values.data(), a.nnz, values.data(), c.nnz, out.data());
                if (rc)
                    return rc;
                if (k >= 0)
                    times[k] = std::chrono::duration<double, std::micro>(Clock::now() - t).count();
            }
            double cpu = -1;
            long switches = -1;
#if defined(__linux__)
            auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            getrusage(RUSAGE_SELF, &after);
            auto seconds = [](timeval t) { return t.tv_sec + t.tv_usec * 1e-6; };
            cpu = 100 * (seconds(after.ru_utime) + seconds(after.ru_stime) -
                         seconds(before.ru_utime) - seconds(before.ru_stime)) / elapsed;
            switches = after.ru_nvcsw + after.ru_nivcsw - before.ru_nvcsw - before.ru_nivcsw;
#endif
            for (I i = 0; i < n; ++i)
                for (I k = c.offsets[i]; k < c.offsets[i + 1]; ++k) {
                    I d = (c.indices[k] + n - i) % n;
                    double expected = d == 0 ? 12 : (d == 1 || d == n - 1 ? -8 : 2);
                    if (out[k].real != 0 || out[k].imag != expected)
                        return MATX_ERR_INTERNAL;
                }
            std::sort(times.begin(), times.end());
            auto percentile = [&](size_t permille) {
                return times[(times.size() * permille - 1) / 1000];
            };
            auto slow = times.end() - std::upper_bound(times.begin(), times.end(), 1000.);
            std::printf("%d,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%td,%.1f,%ld\n", spin, times.size(),
                        percentile(500), percentile(950), percentile(990), percentile(999), times.back(), slow, cpu, switches);
            return MATX_OK;
        };
        auto rc = matx_spgemm_run_team(4, nullptr, spin, [](void* ctx) {
            return (*static_cast<decltype(run)*>(ctx))();
        }, &run);
        if (rc)
            return rc == MATX_ERR_NOT_SUPPORTED ? 77 : 2;
    }
    return matx_spgemm_plan_destroy(&plan);
}
