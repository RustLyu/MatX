#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <exception>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace matx_product
{
// Each rank has one producer and one consumer. The alternating state
// transfers ownership of both the command and its result. The mutex
// closes the gap between the last spin check and parking on the CV.
class ResidentTeam
{
    enum State { Starting, Idle, Run, Stop };
    struct alignas(64) Lane {
        std::atomic<State> state{Starting};
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
        std::exception_ptr error;

        void publish(State next)
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.store(next, std::memory_order_release);
            cv.notify_one();
        }
        State await_change(State from, int spin_us)
        {
            auto load = [&] { return state.load(std::memory_order_acquire); };
            State next = load();
            if (next != from)
                return next;
            if (spin_us) {
                using Clock = std::chrono::steady_clock;
                const auto until = Clock::now() + std::chrono::microseconds(spin_us);
                do {
                    for (int i = 0; i < 32; ++i) {
                        next = load();
                        if (next != from)
                            return next;
#if defined(__SSE2__) || defined(_M_X64)
                        _mm_pause();
#endif
                    }
                } while (Clock::now() < until);
            }
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait(lock, [&] { return load() != from; });
            return load();
        }
    };
    Lane lanes[8];
    int spin;
    const void* task = nullptr;
    void (*invoke)(const void*, int) = nullptr;

  public:
    explicit ResidentTeam(int spin_us) : spin(spin_us) {}
    void start(const Policy& cfg)
    {
        for (int rank = 1; rank < cfg.threads; ++rank) {
            Lane& lane = lanes[rank];
            lane.thread = std::thread([this, rank, cpu = cfg.bind ? cfg.cpus[rank] : -1] {
                ScopedCpu affinity(cpu);
                auto& slot = lanes[rank];
                slot.publish(Idle);
                while (slot.await_change(Idle, spin) == Run) {
                    try {
                        invoke(task, rank);
                    } catch (...) {
                        slot.error = std::current_exception();
                    }
                    slot.publish(Idle);
                }
            });
            lane.await_change(Starting, 0);
        }
    }
    ~ResidentTeam()
    {
        for (auto& lane : lanes)
            if (lane.thread.joinable())
                lane.publish(Stop);
        for (auto& lane : lanes)
            if (lane.thread.joinable())
                lane.thread.join();
    }
    template <class Fn> void run(int count, const Fn& fn)
    {
        task = &fn;
        invoke = [](const void* ptr, int rank) { (*static_cast<const Fn*>(ptr))(rank); };
        for (int i = 1; i < count; ++i)
            lanes[i].publish(Run);
        std::exception_ptr error;
        try {
            fn(0);
        } catch (...) {
            error = std::current_exception();
        }
        for (int i = 1; i < count; ++i) {
            lanes[i].await_change(Run, spin);
            if (lanes[i].error) {
                error = lanes[i].error;
                lanes[i].error = nullptr;
            }
        }
        if (error)
            std::rethrow_exception(error);
    }
};
inline thread_local ResidentTeam* resident = nullptr;

inline matx_status_t run_team(int threads, const int* ids, int spin_us, matx_spgemm_job_t job, void* context)
{
    if (!job || threads < 1 || threads > 8 || spin_us < 0 || spin_us > 10000 || resident)
        return MATX_ERR_INVALID_ARG;
#if MATX_CSR_OPENMP
    if (omp_in_parallel())
        return MATX_ERR_NOT_SUPPORTED;
#if _OPENMP >= 200805
    if (threads > omp_get_thread_limit())
        return MATX_ERR_NOT_SUPPORTED;
#endif
#endif
    struct Restore {
        Policy previous;
        ~Restore()
        {
            resident = nullptr;
            policy = previous;
        }
    } restore{policy};
    const auto status = configure(threads, ids);
    if (status != MATX_OK)
        return status;
    try {
        ResidentTeam team(spin_us);
        team.start(policy);
        ScopedCpu caller(policy.bind ? policy.cpus[0] : -1);
        resident = &team;
        return job(context);
    } catch (const std::bad_alloc&) {
        return MATX_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return MATX_ERR_INVALID_ARG;
    }
}
} // namespace matx_product
