#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace barygrad::detail
{

/// Lightweight zero-dependency C++23 parallel_for over [0, count).
/// Runs serially for small workloads to avoid thread-spawn overhead.
template <typename Fn>
inline void parallel_for(std::size_t count, Fn &&fn, std::size_t min_chunk = 4096)
{
    if (count == 0)
        return;

    const unsigned int hw = std::thread::hardware_concurrency();
    if (hw <= 1 || count < min_chunk * 2)
    {
        fn(std::size_t{0}, count);
        return;
    }

    const std::size_t max_threads = std::min<std::size_t>(hw, count / min_chunk);
    if (max_threads <= 1)
    {
        fn(std::size_t{0}, count);
        return;
    }

    const std::size_t chunk = (count + max_threads - 1) / max_threads;
    std::vector<std::jthread> workers;
    workers.reserve(max_threads - 1);

    for (std::size_t t = 1; t < max_threads; ++t)
    {
        const std::size_t begin = t * chunk;
        if (begin >= count)
            break;
        const std::size_t end = std::min(begin + chunk, count);
        workers.emplace_back([&, begin, end]() { fn(begin, end); });
    }

    // Run first chunk on the calling thread
    fn(std::size_t{0}, std::min(chunk, count));
}

} // namespace barygrad::detail
