#include <matx/matx_backend.h>
#include <matx/matx_dense_compute.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main()
{
    auto backend = matx_blas_default();
    int recommended = 0;
    bool consecutive = true;
    std::puts("size,small_ns,provider_ns");
    for (int n : {2,4,8,12,16,24,32,48,64}) {
        std::vector<double> a(n*n,1), c(n*n);
        auto measure = [&](int limit) {
            matx_set_small_gemm_limit(limit);
            int repeats = std::max(10, 1000000/(n*n*n));
            std::array<double,5> samples{};
            for (auto& sample : samples) {
                auto start = std::chrono::steady_clock::now();
                for (int i=0; i<repeats; ++i) {
                    if (backend.vt.dgemm(MATX_COL_MAJOR,MATX_NO_TRANS,MATX_NO_TRANS,
                        n,n,n,1,a.data(),n,a.data(),n,0,c.data(),n)!=MATX_OK)
                        std::exit(1);
                }
                auto elapsed = std::chrono::steady_clock::now()-start;
                sample = std::chrono::duration<double,std::nano>(elapsed).count()/repeats;
                if (c[0]!=n) std::exit(1);
            }
            std::sort(samples.begin(),samples.end());
            return samples[2];
        };
        double small = measure(n), vendor = measure(0);
        std::printf("%d,%.1f,%.1f\n",n,small,vendor);
        consecutive = consecutive && small <= vendor;
        if (consecutive) recommended = n;
    }
    std::fprintf(stderr,"%s: matx_set_small_gemm_limit(%d)\n",matx_backend_get_name(),recommended);
}
