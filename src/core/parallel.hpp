#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace barygrad::detail
{

/// Lightweight, zero-dependency persistent thread pool for CPU hot paths.
/// Eliminates per-call OS thread creation overhead while remaining safe on shutdown.
class ThreadPool
{
public:
    static ThreadPool &instance()
    {
        static ThreadPool pool;
        return pool;
    }

    [[nodiscard]] std::size_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void run(std::size_t count, std::size_t min_chunk, Fn &&fn, bool dynamic = false)
    {
        if (count == 0)
            return;

        if (num_threads_ <= 1 || count < min_chunk * 2)
        {
            fn(std::size_t{0}, count, std::size_t{0});
            return;
        }

        const std::size_t active = std::min<std::size_t>(num_threads_, count / min_chunk);
        if (active <= 1)
        {
            fn(std::size_t{0}, count, std::size_t{0});
            return;
        }

        // Guard against nested parallel_for calls: run nested work inline on caller thread.
        static thread_local bool in_parallel = false;
        if (in_parallel)
        {
            fn(std::size_t{0}, count, std::size_t{0});
            return;
        }

        struct ScopeGuard
        {
            bool &flag;
            ~ScopeGuard() { flag = false; }
        };

        std::unique_lock<std::mutex> dispatch_lock(dispatch_mtx_);
        in_parallel = true;
        ScopeGuard guard{in_parallel};

        const std::size_t static_chunk = (count + active - 1) / active;
        const std::size_t dyn_tile = std::max<std::size_t>(
            min_chunk, (count + active * 4 - 1) / (active * 4));
        const std::size_t total_units = dynamic ? ((count + dyn_tile - 1) / dyn_tile) : ((count + static_chunk - 1) / static_chunk);
        const std::size_t participants = std::min<std::size_t>(active, total_units);
        const std::size_t worker_count = (participants > 1) ? (participants - 1) : 0;

        if (worker_count == 0)
        {
            fn(std::size_t{0}, count, std::size_t{0});
            return;
        }

        std::atomic<std::size_t> next_offset{0};
        auto exec_worker = [&](std::size_t tid)
        {
            if (dynamic)
            {
                for (;;)
                {
                    const std::size_t begin = next_offset.fetch_add(dyn_tile, std::memory_order_relaxed);
                    if (begin >= count)
                        break;
                    const std::size_t end = std::min(begin + dyn_tile, count);
                    fn(begin, end, tid);
                }
            }
            else
            {
                const std::size_t begin = tid * static_chunk;
                if (begin >= count)
                    return;
                const std::size_t end = std::min(begin + static_chunk, count);
                fn(begin, end, tid);
            }
        };
        current_fn_ = exec_worker;

        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_workers_ = worker_count;
            remaining_.store(worker_count, std::memory_order_release);
            ++epoch_;
        }
        cv_work_.notify_all();

        exec_worker(std::size_t{0});

        // Wait for all worker chunks to complete
        if (remaining_.load(std::memory_order_acquire) > 0)
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        current_fn_ = nullptr;
    }

private:
    ThreadPool()
    {
        const unsigned int hw = std::thread::hardware_concurrency();
        num_threads_ = std::max<std::size_t>(1, hw);
        const std::size_t n_workers = num_threads_ > 1 ? (num_threads_ - 1) : 0;
        workers_.reserve(n_workers);
        for (std::size_t i = 0; i < n_workers; ++i)
        {
            const std::size_t tid = i + 1;
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~ThreadPool()
    {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto &w : workers_)
        {
            if (w.joinable())
                w.join();
        }
    }

    void worker_loop(std::size_t tid)
    {
        std::uint64_t seen_epoch = 0;
        for (;;)
        {
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_)
                    return;
                seen_epoch = epoch_;
                if (tid > active_workers_)
                    continue;
            }

            current_fn_(tid);

            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1)
            {
                std::lock_guard<std::mutex> lk(mtx_);
                cv_done_.notify_one();
            }
        }
    }

    std::size_t num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(std::size_t)> current_fn_;
    std::size_t active_workers_ = 0;
    std::atomic<std::size_t> remaining_{0};
    std::uint64_t epoch_ = 0;
    bool stop_ = false;
};

/// Parallel loop over [0, count) calling fn(begin, end) with dynamic tile scheduling.
template <typename Fn>
inline void parallel_for(std::size_t count, Fn &&fn, std::size_t min_chunk = 4096)
{
    ThreadPool::instance().run(count, min_chunk, [&](std::size_t begin, std::size_t end, std::size_t)
    {
        fn(begin, end);
    }, true);
}

/// Parallel loop over [0, count) calling fn(begin, end, thread_idx) where
/// thread_idx is in [0, parallel_num_threads()).
template <typename Fn>
inline void parallel_for_indexed(std::size_t count, Fn &&fn, std::size_t min_chunk = 4096)
{
    ThreadPool::instance().run(count, min_chunk, std::forward<Fn>(fn));
}

[[nodiscard]] inline std::size_t parallel_num_threads() noexcept
{
    return ThreadPool::instance().num_threads();
}

} // namespace barygrad::detail
