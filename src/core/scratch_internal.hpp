#pragma once

#include "core/parallel.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace barygrad::detail
{

/// Reusable per-thread pre-zeroed float scratch pool using [vmin, vmax] dirty bounds.
/// Buffers stay strictly zeroed between leases so calls only accumulate & re-zero
/// vertex indices actually touched rather than memsetting O(threads * num_vertices).
class CpuGradScratchPool
{
public:
  struct ThreadBuffer
  {
    std::vector<float> buf;
    uint32_t vmin = UINT32_MAX;
    uint32_t vmax = 0;

    inline void mark_index(uint32_t idx) noexcept
    {
      if (idx < vmin)
        vmin = idx;
      if (idx > vmax)
        vmax = idx;
    }

    inline void mark_tri(uint32_t i0, uint32_t i1, uint32_t i2) noexcept
    {
      const uint32_t mn = std::min({i0, i1, i2});
      const uint32_t mx = std::max({i0, i1, i2});
      if (mn < vmin)
        vmin = mn;
      if (mx > vmax)
        vmax = mx;
    }
  };

  struct Bank
  {
    std::vector<ThreadBuffer> slots;
  };

  class Lease
  {
  public:
    Lease(CpuGradScratchPool &pool, std::size_t n_threads, std::size_t num_elems, std::size_t elem_stride)
        : pool_(&pool), n_threads_(n_threads), elem_stride_hint_(elem_stride > 0 ? elem_stride : 1)
    {
      bank_ = pool_->acquire_bank(n_threads_, num_elems * elem_stride_hint_);
    }

    ~Lease()
    {
      if (pool_ && bank_)
      {
        clear_all_dirty();
        pool_->release_bank(std::move(bank_));
      }
    }

    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;

    [[nodiscard]] ThreadBuffer &slot(std::size_t tid) noexcept
    {
      return bank_->slots[tid];
    }

    [[nodiscard]] float *data(std::size_t tid) noexcept
    {
      return bank_->slots[tid].buf.data();
    }

    [[nodiscard]] std::size_t num_threads() const noexcept { return n_threads_; }

    /// Accumulate all touched [vmin, vmax] elements (of `elem_stride` floats) into `dst`
    /// and clear them back to 0.0f in the same pass.
    void accumulate_and_clear(std::span<float> dst, std::size_t elem_stride) noexcept
    {
      if (!bank_ || dst.empty() || elem_stride == 0)
        return;
      const std::size_t max_elems = dst.size() / elem_stride;
      uint32_t g_min = UINT32_MAX;
      uint32_t g_max = 0;
      for (std::size_t t = 0; t < n_threads_; ++t)
      {
        const ThreadBuffer &tb = bank_->slots[t];
        if (tb.vmin <= tb.vmax && tb.vmin < max_elems)
        {
          if (tb.vmin < g_min) g_min = tb.vmin;
          const uint32_t clamped_hi = static_cast<uint32_t>(std::min<std::size_t>(tb.vmax, max_elems - 1));
          if (clamped_hi > g_max) g_max = clamped_hi;
        }
      }
      if (g_min <= g_max)
      {
        const std::size_t span_elems = static_cast<std::size_t>(g_max - g_min) + 1ULL;
        float * __restrict out = dst.data();
        auto merge_range = [&](std::size_t rel_begin, std::size_t rel_end)
        {
          const uint32_t c_lo = g_min + static_cast<uint32_t>(rel_begin);
          const uint32_t c_hi = g_min + static_cast<uint32_t>(rel_end - 1);
          for (std::size_t t = 0; t < n_threads_; ++t)
          {
            ThreadBuffer &tb = bank_->slots[t];
            if (tb.vmin > tb.vmax || tb.vmin >= max_elems)
              continue;
            const uint32_t lo = std::max(c_lo, tb.vmin);
            const uint32_t hi = std::min(c_hi, static_cast<uint32_t>(std::min<std::size_t>(tb.vmax, max_elems - 1)));
            if (lo > hi)
              continue;
            float * __restrict src = tb.buf.data();
            const std::size_t f_lo = static_cast<std::size_t>(lo) * elem_stride;
            const std::size_t f_hi = (static_cast<std::size_t>(hi) + 1ULL) * elem_stride;
            for (std::size_t k = f_lo; k < f_hi; ++k)
            {
              out[k] += src[k];
              src[k] = 0.0f;
            }
          }
        };
        if (span_elems >= 4096ULL)
          parallel_for(span_elems, merge_range, 2048);
        else
          merge_range(0, span_elems);
      }
      for (std::size_t t = 0; t < n_threads_; ++t)
      {
        bank_->slots[t].vmin = UINT32_MAX;
        bank_->slots[t].vmax = 0;
      }
    }

    /// Parallel/scalar merge over active [g_min, g_max] range: invokes fn(elem_idx, summed_vals)
    /// where summed_vals points to stack-local `elem_stride` floats (elem_stride <= 8),
    /// and zeroes all contributing scratch entries in the same pass.
    template <typename Fn>
    void consume_dirty(std::size_t max_elems, std::size_t elem_stride, Fn &&fn) noexcept
    {
      if (!bank_ || max_elems == 0 || elem_stride == 0 || elem_stride > 8)
        return;
      uint32_t g_min = UINT32_MAX;
      uint32_t g_max = 0;
      for (std::size_t t = 0; t < n_threads_; ++t)
      {
        const ThreadBuffer &tb = bank_->slots[t];
        if (tb.vmin <= tb.vmax && tb.vmin < max_elems)
        {
          if (tb.vmin < g_min) g_min = tb.vmin;
          const uint32_t clamped_hi = static_cast<uint32_t>(std::min<std::size_t>(tb.vmax, max_elems - 1));
          if (clamped_hi > g_max) g_max = clamped_hi;
        }
      }
      if (g_min <= g_max)
      {
        const std::size_t span_elems = static_cast<std::size_t>(g_max - g_min) + 1ULL;
        auto work = [&](std::size_t rel_begin, std::size_t rel_end)
        {
          for (std::size_t r = rel_begin; r < rel_end; ++r)
          {
            const uint32_t vi = g_min + static_cast<uint32_t>(r);
            float sum[8]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (std::size_t t = 0; t < n_threads_; ++t)
            {
              ThreadBuffer &tb = bank_->slots[t];
              if (vi < tb.vmin || vi > tb.vmax)
                continue;
              float * __restrict src = tb.buf.data() + static_cast<std::size_t>(vi) * elem_stride;
              for (std::size_t k = 0; k < elem_stride; ++k)
              {
                sum[k] += src[k];
                src[k] = 0.0f;
              }
            }
            fn(static_cast<std::size_t>(vi), sum);
          }
        };
        if (span_elems >= 4096ULL)
          parallel_for(span_elems, work, 2048);
        else
          work(0, span_elems);
      }
      for (std::size_t t = 0; t < n_threads_; ++t)
      {
        bank_->slots[t].vmin = UINT32_MAX;
        bank_->slots[t].vmax = 0;
      }
    }

    /// Clear any dirty [vmin, vmax] ranges without accumulating (using current float length).
    void clear_all_dirty() noexcept
    {
      if (!bank_)
        return;
      for (std::size_t t = 0; t < n_threads_; ++t)
      {
        ThreadBuffer &tb = bank_->slots[t];
        if (tb.vmin <= tb.vmax && !tb.buf.empty())
        {
          const std::size_t lo = static_cast<std::size_t>(tb.vmin) * elem_stride_hint_;
          const std::size_t hi = std::min(tb.buf.size(), (static_cast<std::size_t>(tb.vmax) + 1) * elem_stride_hint_);
          if (lo < hi)
            std::fill(tb.buf.begin() + static_cast<std::ptrdiff_t>(lo), tb.buf.begin() + static_cast<std::ptrdiff_t>(hi), 0.0f);
        }
        tb.vmin = UINT32_MAX;
        tb.vmax = 0;
      }
    }

    void set_stride_hint(std::size_t s) noexcept { elem_stride_hint_ = s; }

  private:
    CpuGradScratchPool *pool_ = nullptr;
    std::unique_ptr<Bank> bank_;
    std::size_t n_threads_ = 0;
    std::size_t elem_stride_hint_ = 1;
  };

private:
  std::unique_ptr<Bank> acquire_bank(std::size_t n_threads, std::size_t min_floats)
  {
    std::unique_ptr<Bank> b;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!free_banks_.empty())
      {
        b = std::move(free_banks_.back());
        free_banks_.pop_back();
      }
    }
    if (!b)
      b = std::make_unique<Bank>();
    if (b->slots.size() < n_threads)
      b->slots.resize(n_threads);
    for (std::size_t t = 0; t < n_threads; ++t)
    {
      auto &tb = b->slots[t];
      if (tb.buf.size() < min_floats)
        tb.buf.resize(min_floats, 0.0f);
      tb.vmin = UINT32_MAX;
      tb.vmax = 0;
    }
    return b;
  }

  void release_bank(std::unique_ptr<Bank> b) noexcept
  {
    std::lock_guard<std::mutex> lk(mtx_);
    free_banks_.push_back(std::move(b));
  }

  std::mutex mtx_;
  std::vector<std::unique_ptr<Bank>> free_banks_;
};

} // namespace barygrad::detail
