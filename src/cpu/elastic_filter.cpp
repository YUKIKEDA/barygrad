#include "barygrad/cpu/ops.hpp"
#include "core/parallel.hpp"
#include "core/scratch_internal.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_AMD64)
#define BARYGRAD_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define BARYGRAD_TARGET_AVX2
#else
#include <cpuid.h>
#define BARYGRAD_TARGET_AVX2 __attribute__((target("avx2,fma")))
#endif
#else
#define BARYGRAD_X86_64 0
#define BARYGRAD_TARGET_AVX2
#endif

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

[[nodiscard]] inline bool spans_overlap(
    const float *a,
    std::size_t a_len,
    const float *b,
    std::size_t b_len) noexcept
{
  if (a_len == 0 || b_len == 0)
    return false;
  const std::uintptr_t a_begin = reinterpret_cast<std::uintptr_t>(a);
  const std::uintptr_t a_end = reinterpret_cast<std::uintptr_t>(a + a_len);
  const std::uintptr_t b_begin = reinterpret_cast<std::uintptr_t>(b);
  const std::uintptr_t b_end = reinterpret_cast<std::uintptr_t>(b + b_len);
  return (a_begin < b_end) && (b_begin < a_end);
}

[[nodiscard]] inline bool cpu_has_avx2_fma() noexcept
{
#if BARYGRAD_X86_64
  static const bool cached = []() noexcept -> bool
  {
#if defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7)
      return false;
    __cpuid(info, 1);
    const bool has_avx = (info[2] & (1 << 28)) != 0;
    const bool has_osxsave = (info[2] & (1 << 27)) != 0;
    const bool has_fma = (info[2] & (1 << 12)) != 0;
    if (!has_avx || !has_osxsave || !has_fma)
      return false;
    if ((_xgetbv(0) & 0x6ULL) != 0x6ULL)
      return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    if (__get_cpuid_max(0, nullptr) < 7)
      return false;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool has_avx = (ecx & (1u << 28)) != 0;
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_fma = (ecx & (1u << 12)) != 0;
    if (!has_avx || !has_osxsave || !has_fma)
      return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u)
      return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#endif
  }();
  return cached;
#else
  return false;
#endif
}

[[nodiscard]] inline uint32_t expand_bits_10(uint32_t v) noexcept
{
  uint32_t x = v & 0x3FFu;
  x = (x | (x << 16)) & 0x030000FFu;
  x = (x | (x << 8)) & 0x0300F00Fu;
  x = (x | (x << 4)) & 0x030C30C3u;
  x = (x | (x << 2)) & 0x09249249u;
  return x;
}

// 11-11-10 bit Morton code (2048 x 2048 x 1024):
// top 30 bits [31:2] hold isotropic 10-bit X/Y/Z hierarchy, [1:0] hold fine X/Y LSBs.
[[nodiscard]] inline uint32_t encode_morton_32(
    float x,
    float y,
    float z,
    const float bmin[3],
    float inv_extent) noexcept
{
  const float sx = std::clamp((x - bmin[0]) * inv_extent, 0.0f, 1.0f);
  const float sy = std::clamp((y - bmin[1]) * inv_extent, 0.0f, 1.0f);
  const float sz = std::clamp((z - bmin[2]) * inv_extent, 0.0f, 1.0f);
  constexpr float kMax11 = 2047.0f;
  constexpr float kMax10 = 1023.0f;
  const uint32_t qx = static_cast<uint32_t>(std::min(sx * kMax11, kMax11));
  const uint32_t qy = static_cast<uint32_t>(std::min(sy * kMax11, kMax11));
  const uint32_t qz = static_cast<uint32_t>(std::min(sz * kMax10, kMax10));
  const uint32_t top30 = (expand_bits_10(qx >> 1) << 2) | (expand_bits_10(qy >> 1) << 1) | expand_bits_10(qz);
  return (top30 << 2) | ((qx & 1u) << 1) | (qy & 1u);
}

[[nodiscard]] inline uint64_t expand_bits_21(uint32_t v) noexcept
{
  uint64_t x = static_cast<uint64_t>(v) & 0x1fffffULL;
  x = (x | (x << 32)) & 0x1f00000000ffffULL;
  x = (x | (x << 16)) & 0x1f0000ff0000ffULL;
  x = (x | (x << 8)) & 0x100f00f00f00f00fULL;
  x = (x | (x << 4)) & 0x10c30c30c30c30c3ULL;
  x = (x | (x << 2)) & 0x1249249249249249ULL;
  return x;
}

[[nodiscard]] inline uint64_t encode_morton_63(
    float x,
    float y,
    float z,
    const float bmin[3],
    float inv_extent) noexcept
{
  const float sx = std::clamp((x - bmin[0]) * inv_extent, 0.0f, 1.0f);
  const float sy = std::clamp((y - bmin[1]) * inv_extent, 0.0f, 1.0f);
  const float sz = std::clamp((z - bmin[2]) * inv_extent, 0.0f, 1.0f);
  constexpr float kMaxCoord = static_cast<float>((1u << 21) - 1u);
  const uint32_t qx = static_cast<uint32_t>(std::min(sx * kMaxCoord, kMaxCoord));
  const uint32_t qy = static_cast<uint32_t>(std::min(sy * kMaxCoord, kMaxCoord));
  const uint32_t qz = static_cast<uint32_t>(std::min(sz * kMaxCoord, kMaxCoord));
  return (expand_bits_21(qx) << 2) | (expand_bits_21(qy) << 1) | expand_bits_21(qz);
}

template <typename KeyT>
void radix_sort_parallel(
    std::size_t n,
    std::vector<KeyT> &keys,
    std::vector<uint32_t> &vals,
    std::vector<KeyT> &keys_tmp,
    std::vector<uint32_t> &vals_tmp)
{
  if (n <= 1)
    return;
  keys_tmp.resize(n);
  vals_tmp.resize(n);

  constexpr int kPasses = static_cast<int>(sizeof(KeyT));
  const std::size_t n_threads = parallel_num_threads();

  if (n_threads <= 1 || n < 8192)
  {
    for (int pass = 0; pass < kPasses; ++pass)
    {
      const int shift = pass * 8;
      std::array<std::size_t, 256> counts{};
      const KeyT * __restrict kp = keys.data();
      for (std::size_t i = 0; i < n; ++i)
        ++counts[(kp[i] >> shift) & 0xFFu];

      std::size_t sum = 0;
      for (std::size_t b = 0; b < 256; ++b)
      {
        const std::size_t c = counts[b];
        counts[b] = sum;
        sum += c;
      }

      const uint32_t * __restrict vp = vals.data();
      KeyT * __restrict kout = keys_tmp.data();
      uint32_t * __restrict vout = vals_tmp.data();
      for (std::size_t i = 0; i < n; ++i)
      {
        const uint32_t bucket = static_cast<uint32_t>((kp[i] >> shift) & 0xFFu);
        const std::size_t dst = counts[bucket]++;
        kout[dst] = kp[i];
        vout[dst] = vp[i];
      }

      keys.swap(keys_tmp);
      vals.swap(vals_tmp);
    }
    return;
  }

  std::vector<std::size_t> hist(n_threads * 256ULL, 0ULL);
  for (int pass = 0; pass < kPasses; ++pass)
  {
    const int shift = pass * 8;
    std::fill(hist.begin(), hist.end(), 0ULL);

    parallel_for_indexed(n, [&](std::size_t begin, std::size_t end, std::size_t tid)
    {
      std::size_t * __restrict h = hist.data() + tid * 256ULL;
      const KeyT * __restrict kp = keys.data();
      for (std::size_t i = begin; i < end; ++i)
        ++h[(kp[i] >> shift) & 0xFFu];
    }, 2048);

    std::size_t running = 0;
    for (std::size_t b = 0; b < 256; ++b)
    {
      for (std::size_t t = 0; t < n_threads; ++t)
      {
        const std::size_t c = hist[t * 256ULL + b];
        hist[t * 256ULL + b] = running;
        running += c;
      }
    }

    parallel_for_indexed(n, [&](std::size_t begin, std::size_t end, std::size_t tid)
    {
      std::size_t * __restrict off = hist.data() + tid * 256ULL;
      const KeyT * __restrict kp = keys.data();
      const uint32_t * __restrict vp = vals.data();
      KeyT * __restrict kout = keys_tmp.data();
      uint32_t * __restrict vout = vals_tmp.data();
      for (std::size_t i = begin; i < end; ++i)
      {
        const uint32_t bucket = static_cast<uint32_t>((kp[i] >> shift) & 0xFFu);
        const std::size_t dst = off[bucket]++;
        kout[dst] = kp[i];
        vout[dst] = vp[i];
      }
    }, 2048);

    keys.swap(keys_tmp);
    vals.swap(vals_tmp);
  }
}

template <typename KeyT>
[[nodiscard]] inline int32_t delta_leaf(
    std::span<const KeyT> leaf_keys,
    int32_t num_leaves,
    int32_t i,
    int32_t j) noexcept
{
  if (j < 0 || j >= num_leaves)
    return -1;
  const KeyT ki = leaf_keys[static_cast<std::size_t>(i)];
  const KeyT kj = leaf_keys[static_cast<std::size_t>(j)];
  if (ki != kj)
    return static_cast<int32_t>(std::countl_zero(ki ^ kj));
  return static_cast<int32_t>(sizeof(KeyT) * 8) +
         static_cast<int32_t>(std::countl_zero(static_cast<uint32_t>(i) ^ static_cast<uint32_t>(j)));
}

template <typename NodeT>
void refit_lbvh_moments(
    std::size_t nv,
    std::size_t num_leaves,
    uint32_t leaf_size,
    uint32_t multipole_order,
    std::span<const float> sorted_px,
    std::span<const float> sorted_py,
    std::span<const float> sorted_pz,
    std::span<const float> sorted_eps,
    std::span<const float> sorted_fx,
    std::span<const float> sorted_fy,
    std::span<const float> sorted_fz,
    std::span<const uint32_t> sorted_src_comp,
    std::span<const int32_t> bfs_order,
    std::vector<NodeT> &nodes)
{
  const std::size_t internal_count = num_leaves - 1;
  const bool has_comp = !sorted_src_comp.empty();

  parallel_for(
      num_leaves,
      [&](std::size_t begin, std::size_t end)
      {
        const float * __restrict pxp = sorted_px.data();
        const float * __restrict pyp = sorted_py.data();
        const float * __restrict pzp = sorted_pz.data();
        const float * __restrict epsp = sorted_eps.data();
        const float * __restrict fxp = sorted_fx.data();
        const float * __restrict fyp = sorted_fy.data();
        const float * __restrict fzp = sorted_fz.data();
        const uint32_t * __restrict compp = has_comp ? sorted_src_comp.data() : nullptr;

        for (std::size_t l = begin; l < end; ++l)
        {
          NodeT &leaf = nodes[internal_count + l];
          const uint32_t s = static_cast<uint32_t>(l * leaf_size);
          const uint32_t e = static_cast<uint32_t>(std::min(nv, (l + 1) * leaf_size));
          leaf.start = s;
          leaf.count = e - s;
          uint32_t cmin = (compp != nullptr && s < e) ? compp[s] : 0u;
          uint32_t cmax = cmin;

          float bmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
          float bmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
          double eps2_sum = 0.0;
          double q0 = 0.0, q1 = 0.0, q2 = 0.0;
          double h0 = 0.0, h1 = 0.0, h2 = 0.0;

          for (uint32_t k = s; k < e; ++k)
          {
            if (compp != nullptr)
            {
              const uint32_t ck = compp[k];
              if (ck < cmin) cmin = ck;
              if (ck > cmax) cmax = ck;
            }
            const float px = pxp[k], py = pyp[k], pz = pzp[k];
            bmin[0] = std::min(bmin[0], px);
            bmin[1] = std::min(bmin[1], py);
            bmin[2] = std::min(bmin[2], pz);
            bmax[0] = std::max(bmax[0], px);
            bmax[1] = std::max(bmax[1], py);
            bmax[2] = std::max(bmax[2], pz);

            const float eps = epsp[k];
            const float eps2 = eps * eps;
            const float eps3 = eps2 * eps;
            eps2_sum += static_cast<double>(eps2);

            const float fx = fxp[k], fy = fyp[k], fz = fzp[k];
            q0 += static_cast<double>(eps * fx);
            q1 += static_cast<double>(eps * fy);
            q2 += static_cast<double>(eps * fz);
            h0 += static_cast<double>(eps3 * fx);
            h1 += static_cast<double>(eps3 * fy);
            h2 += static_cast<double>(eps3 * fz);
          }

          const float cx = 0.5f * (bmin[0] + bmax[0]);
          const float cy = 0.5f * (bmin[1] + bmax[1]);
          const float cz = 0.5f * (bmin[2] + bmax[2]);
          const float hx = bmax[0] - cx;
          const float hy = bmax[1] - cy;
          const float hz = bmax[2] - cz;

          for (int d = 0; d < 3; ++d)
          {
            leaf.bmin[d] = bmin[d];
            leaf.bmax[d] = bmax[d];
          }
          leaf.center[0] = cx;
          leaf.center[1] = cy;
          leaf.center[2] = cz;
          leaf.radius = std::sqrt(hx * hx + hy * hy + hz * hz);
          leaf.comp_min = cmin;
          leaf.comp_max = cmax;
          leaf.mean_eps2 = static_cast<float>(eps2_sum / static_cast<double>(std::max<uint32_t>(leaf.count, 1u)));
          leaf.q[0] = static_cast<float>(q0);
          leaf.q[1] = static_cast<float>(q1);
          leaf.q[2] = static_cast<float>(q2);
          leaf.h[0] = static_cast<float>(h0);
          leaf.h[1] = static_cast<float>(h1);
          leaf.h[2] = static_cast<float>(h2);

          if (multipole_order >= 2u)
          {
            std::array<double, 9> m{};
            for (uint32_t k = s; k < e; ++k)
            {
              const float dx = pxp[k] - cx;
              const float dy = pyp[k] - cy;
              const float dz = pzp[k] - cz;
              const float eps = epsp[k];
              const float qx = eps * fxp[k];
              const float qy = eps * fyp[k];
              const float qz = eps * fzp[k];
              m[0] += static_cast<double>(qx * dx);
              m[1] += static_cast<double>(qx * dy);
              m[2] += static_cast<double>(qx * dz);
              m[3] += static_cast<double>(qy * dx);
              m[4] += static_cast<double>(qy * dy);
              m[5] += static_cast<double>(qy * dz);
              m[6] += static_cast<double>(qz * dx);
              m[7] += static_cast<double>(qz * dy);
              m[8] += static_cast<double>(qz * dz);
            }
            for (std::size_t idx = 0; idx < 9; ++idx)
              leaf.m[idx] = static_cast<float>(m[idx]);
          }
          else
          {
            std::fill_n(leaf.m, 9, 0.0f);
          }
        }
      },
      256);

  for (auto it = bfs_order.rbegin(); it != bfs_order.rend(); ++it)
  {
    NodeT &p = nodes[static_cast<std::size_t>(*it)];
    const NodeT &l = nodes[static_cast<std::size_t>(p.left)];
    const NodeT &r = nodes[static_cast<std::size_t>(p.right)];
    p.count = l.count + r.count;
    p.comp_min = std::min(l.comp_min, r.comp_min);
    p.comp_max = std::max(l.comp_max, r.comp_max);
    for (int d = 0; d < 3; ++d)
    {
      p.bmin[d] = std::min(l.bmin[d], r.bmin[d]);
      p.bmax[d] = std::max(l.bmax[d], r.bmax[d]);
      p.center[d] = 0.5f * (p.bmin[d] + p.bmax[d]);
      p.q[d] = l.q[d] + r.q[d];
      p.h[d] = l.h[d] + r.h[d];
    }
    const float hx = p.bmax[0] - p.center[0];
    const float hy = p.bmax[1] - p.center[1];
    const float hz = p.bmax[2] - p.center[2];
    const float r_box = std::sqrt(hx * hx + hy * hy + hz * hz);
    const float dl[3]{l.center[0] - p.center[0], l.center[1] - p.center[1], l.center[2] - p.center[2]};
    const float dr[3]{r.center[0] - p.center[0], r.center[1] - p.center[1], r.center[2] - p.center[2]};
    const float r_l = std::sqrt(dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2]) + l.radius;
    const float r_r = std::sqrt(dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]) + r.radius;
    p.radius = std::min(r_box, std::max(r_l, r_r));

    const double cl = static_cast<double>(l.count);
    const double cr = static_cast<double>(r.count);
    p.mean_eps2 = static_cast<float>(
        (cl * static_cast<double>(l.mean_eps2) + cr * static_cast<double>(r.mean_eps2)) /
        static_cast<double>(std::max<uint32_t>(p.count, 1u)));

    if (multipole_order >= 2u)
    {
      for (int row = 0; row < 3; ++row)
      {
        for (int col = 0; col < 3; ++col)
        {
          const std::size_t idx = static_cast<std::size_t>(row * 3 + col);
          p.m[idx] = l.m[idx] + r.m[idx] + l.q[row] * dl[col] + r.q[row] * dr[col];
        }
      }
    }
    else
    {
      std::fill_n(p.m, 9, 0.0f);
    }
  }
}

template <typename NodeT>
inline void eval_m2p_node(
    float wx,
    float wy,
    float wz,
    const NodeT &node,
    const ElasticKernelCoeffs &c,
    uint32_t multipole_order,
    double &ax,
    double &ay,
    double &az) noexcept
{
  const float rx = wx - node.center[0];
  const float ry = wy - node.center[1];
  const float rz = wz - node.center[2];
  const float d2 = rx * rx + ry * ry + rz * rz + node.mean_eps2;
  const float inv_d = 1.0f / std::sqrt(d2);
  const float inv_d3 = inv_d / d2;
  const float inv_d5 = inv_d3 / d2;

  const float rq = rx * node.q[0] + ry * node.q[1] + rz * node.q[2];
  const float ab_d1 = c.a_minus_b * inv_d;
  const float ha_d3 = c.half_a * inv_d3;
  const float b_d3 = c.b_val * inv_d3;

  float fx = ab_d1 * node.q[0] + ha_d3 * node.h[0] + b_d3 * rq * rx;
  float fy = ab_d1 * node.q[1] + ha_d3 * node.h[1] + b_d3 * rq * ry;
  float fz = ab_d1 * node.q[2] + ha_d3 * node.h[2] + b_d3 * rq * rz;

  if (multipole_order >= 2u)
  {
    const float *m = node.m;
    const float ux = m[0] * rx + m[1] * ry + m[2] * rz;
    const float uy = m[3] * rx + m[4] * ry + m[5] * rz;
    const float uz = m[6] * rx + m[7] * ry + m[8] * rz;
    const float vx = m[0] * rx + m[3] * ry + m[6] * rz;
    const float vy = m[1] * rx + m[4] * ry + m[7] * rz;
    const float vz = m[2] * rx + m[5] * ry + m[8] * rz;
    const float tr = m[0] + m[4] + m[8];
    const float ru = rx * ux + ry * uy + rz * uz;
    const float ab_d3 = c.a_minus_b * inv_d3;
    const float s3 = 3.0f * c.b_val * inv_d5 * ru;
    fx += ab_d3 * ux + s3 * rx - b_d3 * (tr * rx + vx);
    fy += ab_d3 * uy + s3 * ry - b_d3 * (tr * ry + vy);
    fz += ab_d3 * uz + s3 * rz - b_d3 * (tr * rz + vz);
  }

  ax += static_cast<double>(c.inv_denom * fx);
  ay += static_cast<double>(c.inv_denom * fy);
  az += static_cast<double>(c.inv_denom * fz);
}

template <typename NodeT>
inline void eval_m2l_node(
    const float tc[3],
    const NodeT &node,
    const ElasticKernelCoeffs &c,
    uint32_t multipole_order,
    double l0[3],
    double jmat[9]) noexcept
{
  const float rx = tc[0] - node.center[0];
  const float ry = tc[1] - node.center[1];
  const float rz = tc[2] - node.center[2];
  const float d2 = rx * rx + ry * ry + rz * rz + node.mean_eps2;
  const float inv_d = 1.0f / std::sqrt(d2);
  const float inv_d3 = inv_d / d2;
  const float inv_d5 = inv_d3 / d2;

  const float rq = rx * node.q[0] + ry * node.q[1] + rz * node.q[2];
  const float ab_d1 = c.a_minus_b * inv_d;
  const float ha_d3 = c.half_a * inv_d3;
  const float b_d3 = c.b_val * inv_d3;

  float fx = ab_d1 * node.q[0] + ha_d3 * node.h[0] + b_d3 * rq * rx;
  float fy = ab_d1 * node.q[1] + ha_d3 * node.h[1] + b_d3 * rq * ry;
  float fz = ab_d1 * node.q[2] + ha_d3 * node.h[2] + b_d3 * rq * rz;

  if (multipole_order >= 2u)
  {
    const float *m = node.m;
    const float ux = m[0] * rx + m[1] * ry + m[2] * rz;
    const float uy = m[3] * rx + m[4] * ry + m[5] * rz;
    const float uz = m[6] * rx + m[7] * ry + m[8] * rz;
    const float vx = m[0] * rx + m[3] * ry + m[6] * rz;
    const float vy = m[1] * rx + m[4] * ry + m[7] * rz;
    const float vz = m[2] * rx + m[5] * ry + m[8] * rz;
    const float tr = m[0] + m[4] + m[8];
    const float ru = rx * ux + ry * uy + rz * uz;
    const float ab_d3 = c.a_minus_b * inv_d3;
    const float s3 = 3.0f * c.b_val * inv_d5 * ru;
    fx += ab_d3 * ux + s3 * rx - b_d3 * (tr * rx + vx);
    fy += ab_d3 * uy + s3 * ry - b_d3 * (tr * ry + vy);
    fz += ab_d3 * uz + s3 * rz - b_d3 * (tr * rz + vz);
  }

  l0[0] += static_cast<double>(c.inv_denom * fx);
  l0[1] += static_cast<double>(c.inv_denom * fy);
  l0[2] += static_cast<double>(c.inv_denom * fz);

  // First-order local expansion Jacobian d(Phi_monopole)/d(w) at w = tc
  const float ab_neg_d3 = -c.inv_denom * c.a_minus_b * inv_d3;
  const float ha_neg3_d5 = -3.0f * c.inv_denom * c.half_a * inv_d5;
  const float b_d3_n = c.inv_denom * b_d3;
  const float b_neg3_d5 = -3.0f * c.inv_denom * c.b_val * inv_d5 * rq;

  const float rv[3]{rx, ry, rz};
  for (int row = 0; row < 3; ++row)
  {
    for (int col = 0; col < 3; ++col)
    {
      double val = static_cast<double>(
          ab_neg_d3 * node.q[row] * rv[col] +
          ha_neg3_d5 * node.h[row] * rv[col] +
          b_neg3_d5 * rv[row] * rv[col] +
          b_d3_n * rv[row] * node.q[col]);
      if (row == col)
        val += static_cast<double>(b_d3_n * rq);
      jmat[row * 3 + col] += val;
    }
  }
}

[[nodiscard]] inline float point_to_aabb_dist2(
    float px,
    float py,
    float pz,
    const float bmin[3],
    const float bmax[3]) noexcept
{
  const float dx = std::max(bmin[0] - px, std::max(0.0f, px - bmax[0]));
  const float dy = std::max(bmin[1] - py, std::max(0.0f, py - bmax[1]));
  const float dz = std::max(bmin[2] - pz, std::max(0.0f, pz - bmax[2]));
  return dx * dx + dy * dy + dz * dz;
}

#if BARYGRAD_X86_64
BARYGRAD_TARGET_AVX2
[[nodiscard]] inline float hsum256_ps(__m256 v) noexcept
{
  const __m128 hi = _mm256_extractf128_ps(v, 1);
  const __m128 lo = _mm256_castps256_ps128(v);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
}

BARYGRAD_TARGET_AVX2
[[nodiscard]] inline __m256 rsqrt_nr1_ps(__m256 x) noexcept
{
  const __m256 safe_x = _mm256_max_ps(x, _mm256_set1_ps(1e-30f));
  const __m256 y0 = _mm256_rsqrt_ps(safe_x);
  const __m256 half_x = _mm256_mul_ps(_mm256_set1_ps(0.5f), safe_x);
  return _mm256_mul_ps(
      y0,
      _mm256_fnmadd_ps(_mm256_mul_ps(half_x, y0), y0, _mm256_set1_ps(1.5f)));
}

template <typename NodeT>
BARYGRAD_TARGET_AVX2
inline void eval_m2p_cluster_avx2(
    std::size_t q_vecs,
    const float * __restrict qx,
    const float * __restrict qy,
    const float * __restrict qz,
    const uint32_t * __restrict q_comp_p,
    const NodeT &node,
    const ElasticKernelCoeffs &c,
    uint32_t multipole_order,
    float * __restrict ax,
    float * __restrict ay,
    float * __restrict az) noexcept
{
  const __m256 ncx = _mm256_set1_ps(node.center[0]);
  const __m256 ncy = _mm256_set1_ps(node.center[1]);
  const __m256 ncz = _mm256_set1_ps(node.center[2]);
  const __m256 mean_eps2 = _mm256_set1_ps(node.mean_eps2);
  const __m256 nq0 = _mm256_set1_ps(node.q[0]);
  const __m256 nq1 = _mm256_set1_ps(node.q[1]);
  const __m256 nq2 = _mm256_set1_ps(node.q[2]);
  const __m256 nh0 = _mm256_set1_ps(node.h[0]);
  const __m256 nh1 = _mm256_set1_ps(node.h[1]);
  const __m256 nh2 = _mm256_set1_ps(node.h[2]);
  const __m256 ca_mb = _mm256_set1_ps(c.a_minus_b);
  const __m256 chalf_a = _mm256_set1_ps(c.half_a);
  const __m256 cb_val = _mm256_set1_ps(c.b_val);
  const __m256 cinv_denom = _mm256_set1_ps(c.inv_denom);
  const __m256 three_b = _mm256_set1_ps(3.0f * c.b_val);

  for (std::size_t g = 0; g < q_vecs; ++g)
  {
    const std::size_t off = g * 8ULL;
    const __m256 rx = _mm256_sub_ps(_mm256_load_ps(qx + off), ncx);
    const __m256 ry = _mm256_sub_ps(_mm256_load_ps(qy + off), ncy);
    const __m256 rz = _mm256_sub_ps(_mm256_load_ps(qz + off), ncz);
    const __m256 d2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, mean_eps2)));
    const __m256 inv_d = rsqrt_nr1_ps(d2);
    const __m256 inv_d2 = _mm256_mul_ps(inv_d, inv_d);
    const __m256 inv_d3 = _mm256_mul_ps(inv_d, inv_d2);
    const __m256 rq = _mm256_fmadd_ps(rx, nq0, _mm256_fmadd_ps(ry, nq1, _mm256_mul_ps(rz, nq2)));
    const __m256 ab_d1 = _mm256_mul_ps(ca_mb, inv_d);
    const __m256 ha_d3 = _mm256_mul_ps(chalf_a, inv_d3);
    const __m256 b_d3 = _mm256_mul_ps(cb_val, inv_d3);
    const __m256 b_d3_rq = _mm256_mul_ps(b_d3, rq);

    __m256 fx = _mm256_fmadd_ps(ab_d1, nq0, _mm256_fmadd_ps(ha_d3, nh0, _mm256_mul_ps(b_d3_rq, rx)));
    __m256 fy = _mm256_fmadd_ps(ab_d1, nq1, _mm256_fmadd_ps(ha_d3, nh1, _mm256_mul_ps(b_d3_rq, ry)));
    __m256 fz = _mm256_fmadd_ps(ab_d1, nq2, _mm256_fmadd_ps(ha_d3, nh2, _mm256_mul_ps(b_d3_rq, rz)));

    if (multipole_order >= 2u)
    {
      const float *m = node.m;
      const __m256 m0 = _mm256_set1_ps(m[0]), m1 = _mm256_set1_ps(m[1]), m2 = _mm256_set1_ps(m[2]);
      const __m256 m3 = _mm256_set1_ps(m[3]), m4 = _mm256_set1_ps(m[4]), m5 = _mm256_set1_ps(m[5]);
      const __m256 m6 = _mm256_set1_ps(m[6]), m7 = _mm256_set1_ps(m[7]), m8 = _mm256_set1_ps(m[8]);

      const __m256 ux = _mm256_fmadd_ps(m0, rx, _mm256_fmadd_ps(m1, ry, _mm256_mul_ps(m2, rz)));
      const __m256 uy = _mm256_fmadd_ps(m3, rx, _mm256_fmadd_ps(m4, ry, _mm256_mul_ps(m5, rz)));
      const __m256 uz = _mm256_fmadd_ps(m6, rx, _mm256_fmadd_ps(m7, ry, _mm256_mul_ps(m8, rz)));

      const __m256 vx = _mm256_fmadd_ps(m0, rx, _mm256_fmadd_ps(m3, ry, _mm256_mul_ps(m6, rz)));
      const __m256 vy = _mm256_fmadd_ps(m1, rx, _mm256_fmadd_ps(m4, ry, _mm256_mul_ps(m7, rz)));
      const __m256 vz = _mm256_fmadd_ps(m2, rx, _mm256_fmadd_ps(m5, ry, _mm256_mul_ps(m8, rz)));

      const __m256 tr = _mm256_set1_ps(m[0] + m[4] + m[8]);
      const __m256 ru = _mm256_fmadd_ps(rx, ux, _mm256_fmadd_ps(ry, uy, _mm256_mul_ps(rz, uz)));
      const __m256 inv_d5 = _mm256_mul_ps(inv_d3, inv_d2);
      const __m256 ab_d3 = _mm256_mul_ps(ca_mb, inv_d3);
      const __m256 s3 = _mm256_mul_ps(_mm256_mul_ps(three_b, inv_d5), ru);

      fx = _mm256_add_ps(fx, _mm256_fmadd_ps(ab_d3, ux, _mm256_fmsub_ps(s3, rx, _mm256_mul_ps(b_d3, _mm256_fmadd_ps(tr, rx, vx)))));
      fy = _mm256_add_ps(fy, _mm256_fmadd_ps(ab_d3, uy, _mm256_fmsub_ps(s3, ry, _mm256_mul_ps(b_d3, _mm256_fmadd_ps(tr, ry, vy)))));
      fz = _mm256_add_ps(fz, _mm256_fmadd_ps(ab_d3, uz, _mm256_fmsub_ps(s3, rz, _mm256_mul_ps(b_d3, _mm256_fmadd_ps(tr, rz, vz)))));
    }

    if (q_comp_p != nullptr)
    {
      const __m256i qci = _mm256_load_si256(reinterpret_cast<const __m256i *>(q_comp_p + off));
      const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(qci, _mm256_set1_epi32(static_cast<int>(node.comp_min))));
      fx = _mm256_and_ps(fx, mask);
      fy = _mm256_and_ps(fy, mask);
      fz = _mm256_and_ps(fz, mask);
    }

    _mm256_store_ps(ax + off, _mm256_fmadd_ps(cinv_denom, fx, _mm256_load_ps(ax + off)));
    _mm256_store_ps(ay + off, _mm256_fmadd_ps(cinv_denom, fy, _mm256_load_ps(ay + off)));
    _mm256_store_ps(az + off, _mm256_fmadd_ps(cinv_denom, fz, _mm256_load_ps(az + off)));
  }
}

template <typename NodeT>
BARYGRAD_TARGET_AVX2
inline void eval_leaf_p2p_cluster_avx2(
    std::size_t q_vecs,
    const float * __restrict qx,
    const float * __restrict qy,
    const float * __restrict qz,
    const uint32_t * __restrict q_comp_p,
    const NodeT &leaf,
    const float * __restrict sx_p,
    const float * __restrict sy_p,
    const float * __restrict sz_p,
    const float * __restrict eps_p,
    const float * __restrict fx_p,
    const float * __restrict fy_p,
    const float * __restrict fz_p,
    const uint32_t * __restrict src_comp_p,
    const ElasticKernelCoeffs &c,
    float * __restrict ax,
    float * __restrict ay,
    float * __restrict az) noexcept
{
  const uint32_t end = leaf.start + leaf.count;
  const __m256 ca_mb = _mm256_set1_ps(c.a_minus_b);
  const __m256 chalf_a = _mm256_set1_ps(c.half_a);
  const __m256 cb_val = _mm256_set1_ps(c.b_val);

  for (std::size_t g_base = 0; g_base < q_vecs; g_base += 2ULL)
  {
    const std::size_t off0 = g_base * 8ULL;
    const __m256 wx0 = _mm256_load_ps(qx + off0);
    const __m256 wy0 = _mm256_load_ps(qy + off0);
    const __m256 wz0 = _mm256_load_ps(qz + off0);
    const __m256i qci0 = (q_comp_p != nullptr)
                             ? _mm256_load_si256(reinterpret_cast<const __m256i *>(q_comp_p + off0))
                             : _mm256_setzero_si256();
    __m256 ax0 = _mm256_load_ps(ax + off0);
    __m256 ay0 = _mm256_load_ps(ay + off0);
    __m256 az0 = _mm256_load_ps(az + off0);

    if (g_base + 1ULL < q_vecs)
    {
      const std::size_t off1 = (g_base + 1ULL) * 8ULL;
      const __m256 wx1 = _mm256_load_ps(qx + off1);
      const __m256 wy1 = _mm256_load_ps(qy + off1);
      const __m256 wz1 = _mm256_load_ps(qz + off1);
      const __m256i qci1 = (q_comp_p != nullptr)
                               ? _mm256_load_si256(reinterpret_cast<const __m256i *>(q_comp_p + off1))
                               : _mm256_setzero_si256();
      __m256 ax1 = _mm256_load_ps(ax + off1);
      __m256 ay1 = _mm256_load_ps(ay + off1);
      __m256 az1 = _mm256_load_ps(az + off1);

      for (uint32_t j = leaf.start; j < end; ++j)
      {
        const __m256 sx = _mm256_set1_ps(sx_p[j]);
        const __m256 sy = _mm256_set1_ps(sy_p[j]);
        const __m256 sz = _mm256_set1_ps(sz_p[j]);
        const float eps = eps_p[j];
        const float e2_s = eps * eps;
        const __m256 e2 = _mm256_set1_ps(e2_s);
        const __m256 nrm = _mm256_set1_ps(eps * c.inv_denom);
        const __m256 fx = _mm256_set1_ps(fx_p[j]);
        const __m256 fy = _mm256_set1_ps(fy_p[j]);
        const __m256 fz = _mm256_set1_ps(fz_p[j]);
        const __m256i vsc = (src_comp_p != nullptr)
                                ? _mm256_set1_epi32(static_cast<int>(src_comp_p[j]))
                                : _mm256_setzero_si256();

        // batch 0
        {
          const __m256 rx = _mm256_sub_ps(wx0, sx);
          const __m256 ry = _mm256_sub_ps(wy0, sy);
          const __m256 rz = _mm256_sub_ps(wz0, sz);
          const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
          const __m256 inv_r = rsqrt_nr1_ps(r2);
          const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
          __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
          __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
          if (src_comp_p != nullptr && q_comp_p != nullptr)
          {
            const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vsc, qci0));
            ci = _mm256_and_ps(ci, mask);
            crr = _mm256_and_ps(crr, mask);
          }
          const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
          ax0 = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, ax0));
          ay0 = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, ay0));
          az0 = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, az0));
        }
        // batch 1
        {
          const __m256 rx = _mm256_sub_ps(wx1, sx);
          const __m256 ry = _mm256_sub_ps(wy1, sy);
          const __m256 rz = _mm256_sub_ps(wz1, sz);
          const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
          const __m256 inv_r = rsqrt_nr1_ps(r2);
          const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
          __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
          __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
          if (src_comp_p != nullptr && q_comp_p != nullptr)
          {
            const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vsc, qci1));
            ci = _mm256_and_ps(ci, mask);
            crr = _mm256_and_ps(crr, mask);
          }
          const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
          ax1 = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, ax1));
          ay1 = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, ay1));
          az1 = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, az1));
        }
      }

      _mm256_store_ps(ax + off1, ax1);
      _mm256_store_ps(ay + off1, ay1);
      _mm256_store_ps(az + off1, az1);
    }
    else
    {
      for (uint32_t j = leaf.start; j < end; ++j)
      {
        const __m256 rx = _mm256_sub_ps(wx0, _mm256_set1_ps(sx_p[j]));
        const __m256 ry = _mm256_sub_ps(wy0, _mm256_set1_ps(sy_p[j]));
        const __m256 rz = _mm256_sub_ps(wz0, _mm256_set1_ps(sz_p[j]));
        const float eps = eps_p[j];
        const __m256 e2 = _mm256_set1_ps(eps * eps);
        const __m256 nrm = _mm256_set1_ps(eps * c.inv_denom);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
        const __m256 inv_r = rsqrt_nr1_ps(r2);
        const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
        __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
        __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
        if (src_comp_p != nullptr && q_comp_p != nullptr)
        {
          const __m256i vsc = _mm256_set1_epi32(static_cast<int>(src_comp_p[j]));
          const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vsc, qci0));
          ci = _mm256_and_ps(ci, mask);
          crr = _mm256_and_ps(crr, mask);
        }
        const __m256 fx = _mm256_set1_ps(fx_p[j]);
        const __m256 fy = _mm256_set1_ps(fy_p[j]);
        const __m256 fz = _mm256_set1_ps(fz_p[j]);
        const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
        ax0 = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, ax0));
        ay0 = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, ay0));
        az0 = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, az0));
      }
    }

    _mm256_store_ps(ax + off0, ax0);
    _mm256_store_ps(ay + off0, ay0);
    _mm256_store_ps(az + off0, az0);
  }
}

template <typename NodeT>
BARYGRAD_TARGET_AVX2
inline void eval_leaf_p2p_soa_avx2(
    float wx,
    float wy,
    float wz,
    uint32_t q_comp,
    const NodeT &leaf,
    const float * __restrict sx_p,
    const float * __restrict sy_p,
    const float * __restrict sz_p,
    const float * __restrict eps_p,
    const float * __restrict fx_p,
    const float * __restrict fy_p,
    const float * __restrict fz_p,
    const uint32_t * __restrict src_comp_p,
    const ElasticKernelCoeffs &c,
    double &ax_out,
    double &ay_out,
    double &az_out) noexcept
{
  const uint32_t start = leaf.start;
  const uint32_t end = start + leaf.count;
  const __m256 vwx = _mm256_set1_ps(wx);
  const __m256 vwy = _mm256_set1_ps(wy);
  const __m256 vwz = _mm256_set1_ps(wz);
  const __m256 ca_mb = _mm256_set1_ps(c.a_minus_b);
  const __m256 chalf_a = _mm256_set1_ps(c.half_a);
  const __m256 cb_val = _mm256_set1_ps(c.b_val);
  const __m256 cinv_denom = _mm256_set1_ps(c.inv_denom);
  const __m256i vqc = _mm256_set1_epi32(static_cast<int>(q_comp));
  __m256 vax = _mm256_setzero_ps();
  __m256 vay = _mm256_setzero_ps();
  __m256 vaz = _mm256_setzero_ps();

  uint32_t j = start;
  for (; j + 8u <= end; j += 8u)
  {
    const __m256 rx = _mm256_sub_ps(vwx, _mm256_loadu_ps(sx_p + j));
    const __m256 ry = _mm256_sub_ps(vwy, _mm256_loadu_ps(sy_p + j));
    const __m256 rz = _mm256_sub_ps(vwz, _mm256_loadu_ps(sz_p + j));
    const __m256 eps = _mm256_loadu_ps(eps_p + j);
    const __m256 e2 = _mm256_mul_ps(eps, eps);
    const __m256 nrm = _mm256_mul_ps(eps, cinv_denom);
    const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
    const __m256 inv_r = rsqrt_nr1_ps(r2);
    const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
    __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
    __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
    if (src_comp_p != nullptr)
    {
      const __m256 mask = _mm256_castsi256_ps(
          _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src_comp_p + j)), vqc));
      ci = _mm256_and_ps(ci, mask);
      crr = _mm256_and_ps(crr, mask);
    }
    const __m256 fx = _mm256_loadu_ps(fx_p + j);
    const __m256 fy = _mm256_loadu_ps(fy_p + j);
    const __m256 fz = _mm256_loadu_ps(fz_p + j);
    const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
    vax = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, vax));
    vay = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, vay));
    vaz = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, vaz));
  }

  double ax = static_cast<double>(hsum256_ps(vax));
  double ay = static_cast<double>(hsum256_ps(vay));
  double az = static_cast<double>(hsum256_ps(vaz));
  for (; j < end; ++j)
  {
    if (src_comp_p != nullptr && src_comp_p[j] != q_comp)
      continue;
    const float rx = wx - sx_p[j];
    const float ry = wy - sy_p[j];
    const float rz = wz - sz_p[j];
    const float eps = eps_p[j];
    const float e2 = eps * eps;
    const float r2_eps = rx * rx + ry * ry + rz * rz + e2;
    const float inv_r = 1.0f / std::sqrt(r2_eps);
    const float inv_r3 = inv_r / r2_eps;
    const float nrm = eps * c.inv_denom;
    const float coeff_i = nrm * (c.a_minus_b * inv_r + c.half_a * e2 * inv_r3);
    const float coeff_rr = nrm * c.b_val * inv_r3;
    const float fx = fx_p[j], fy = fy_p[j], fz = fz_p[j];
    const float s_rr = coeff_rr * (rx * fx + ry * fy + rz * fz);
    ax += static_cast<double>(coeff_i * fx + s_rr * rx);
    ay += static_cast<double>(coeff_i * fy + s_rr * ry);
    az += static_cast<double>(coeff_i * fz + s_rr * rz);
  }
  ax_out += ax;
  ay_out += ay;
  az_out += az;
}

BARYGRAD_TARGET_AVX2
void elastic_filter_brute_tile_range_avx2(
    std::size_t t_begin,
    std::size_t t_end,
    std::size_t nv,
    std::size_t nw,
    const float * __restrict src_p,
    const float * __restrict qry_p,
    const float * __restrict rhs_p,
    const float * __restrict eps2_p,
    const float * __restrict norm_p,
    const uint32_t * __restrict src_comp_p,
    const uint32_t * __restrict qry_comp_p,
    const ElasticKernelCoeffs &coeffs,
    float * __restrict lhs_p) noexcept
{
  const __m256 ca_mb = _mm256_set1_ps(coeffs.a_minus_b);
  const __m256 chalf_a = _mm256_set1_ps(coeffs.half_a);
  const __m256 cb_val = _mm256_set1_ps(coeffs.b_val);
  const bool use_comp = (src_comp_p != nullptr && qry_comp_p != nullptr);

  for (std::size_t tid = t_begin; tid < t_end; ++tid)
  {
    const std::size_t q0 = tid * 16ULL;
    const std::size_t cnt = std::min<std::size_t>(16ULL, nw - q0);
    if (cnt < 8ULL)
    {
      for (std::size_t q = q0; q < q0 + cnt; ++q)
      {
        const float wx = qry_p[3 * q + 0], wy = qry_p[3 * q + 1], wz = qry_p[3 * q + 2];
        const uint32_t qc = use_comp ? qry_comp_p[q] : 0u;
        double ax = 0.0, ay = 0.0, az = 0.0;
        for (std::size_t j = 0; j < nv; ++j)
        {
          if (use_comp && src_comp_p[j] != qc)
            continue;
          const float rx = wx - src_p[3 * j + 0];
          const float ry = wy - src_p[3 * j + 1];
          const float rz = wz - src_p[3 * j + 2];
          const float e2 = eps2_p[j];
          const float r2 = rx * rx + ry * ry + rz * rz + e2;
          const float inv_r = 1.0f / std::sqrt(r2);
          const float inv_r3 = inv_r / r2;
          const float nrm = norm_p[j];
          const float ci = nrm * (coeffs.a_minus_b * inv_r + coeffs.half_a * e2 * inv_r3);
          const float crr = nrm * coeffs.b_val * inv_r3;
          const float fx = rhs_p[3 * j + 0], fy = rhs_p[3 * j + 1], fz = rhs_p[3 * j + 2];
          const float s_rr = crr * (rx * fx + ry * fy + rz * fz);
          ax += static_cast<double>(ci * fx + s_rr * rx);
          ay += static_cast<double>(ci * fy + s_rr * ry);
          az += static_cast<double>(ci * fz + s_rr * rz);
        }
        lhs_p[3 * q + 0] = static_cast<float>(ax);
        lhs_p[3 * q + 1] = static_cast<float>(ay);
        lhs_p[3 * q + 2] = static_cast<float>(az);
      }
      continue;
    }

    alignas(32) float qx[16], qy[16], qz[16];
    alignas(32) uint32_t qc_buf[16]{};
    for (std::size_t k = 0; k < cnt; ++k)
    {
      qx[k] = qry_p[3 * (q0 + k) + 0];
      qy[k] = qry_p[3 * (q0 + k) + 1];
      qz[k] = qry_p[3 * (q0 + k) + 2];
      if (use_comp)
        qc_buf[k] = qry_comp_p[q0 + k];
    }
    for (std::size_t k = cnt; k < 16ULL; ++k)
    {
      qx[k] = qx[0];
      qy[k] = qy[0];
      qz[k] = qz[0];
      qc_buf[k] = qc_buf[0];
    }

    const __m256 wx0 = _mm256_load_ps(qx);
    const __m256 wy0 = _mm256_load_ps(qy);
    const __m256 wz0 = _mm256_load_ps(qz);
    const __m256 wx1 = _mm256_load_ps(qx + 8);
    const __m256 wy1 = _mm256_load_ps(qy + 8);
    const __m256 wz1 = _mm256_load_ps(qz + 8);
    const __m256i vqc0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc_buf));
    const __m256i vqc1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(qc_buf + 8));
    __m256 ax0 = _mm256_setzero_ps(), ay0 = _mm256_setzero_ps(), az0 = _mm256_setzero_ps();
    __m256 ax1 = _mm256_setzero_ps(), ay1 = _mm256_setzero_ps(), az1 = _mm256_setzero_ps();
    const bool do_hi = (cnt > 8ULL);

    for (std::size_t j = 0; j < nv; ++j)
    {
      const __m256 sx = _mm256_set1_ps(src_p[3 * j + 0]);
      const __m256 sy = _mm256_set1_ps(src_p[3 * j + 1]);
      const __m256 sz = _mm256_set1_ps(src_p[3 * j + 2]);
      const __m256 e2 = _mm256_set1_ps(eps2_p[j]);
      const __m256 nrm = _mm256_set1_ps(norm_p[j]);
      const __m256 fx = _mm256_set1_ps(rhs_p[3 * j + 0]);
      const __m256 fy = _mm256_set1_ps(rhs_p[3 * j + 1]);
      const __m256 fz = _mm256_set1_ps(rhs_p[3 * j + 2]);
      const __m256i vsc = use_comp ? _mm256_set1_epi32(static_cast<int>(src_comp_p[j])) : _mm256_setzero_si256();

      {
        const __m256 rx = _mm256_sub_ps(wx0, sx);
        const __m256 ry = _mm256_sub_ps(wy0, sy);
        const __m256 rz = _mm256_sub_ps(wz0, sz);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
        const __m256 inv_r = rsqrt_nr1_ps(r2);
        const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
        __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
        __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
        if (use_comp)
        {
          const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vsc, vqc0));
          ci = _mm256_and_ps(ci, mask);
          crr = _mm256_and_ps(crr, mask);
        }
        const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
        ax0 = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, ax0));
        ay0 = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, ay0));
        az0 = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, az0));
      }
      if (do_hi)
      {
        const __m256 rx = _mm256_sub_ps(wx1, sx);
        const __m256 ry = _mm256_sub_ps(wy1, sy);
        const __m256 rz = _mm256_sub_ps(wz1, sz);
        const __m256 r2 = _mm256_fmadd_ps(rx, rx, _mm256_fmadd_ps(ry, ry, _mm256_fmadd_ps(rz, rz, e2)));
        const __m256 inv_r = rsqrt_nr1_ps(r2);
        const __m256 inv_r3 = _mm256_mul_ps(_mm256_mul_ps(inv_r, inv_r), inv_r);
        __m256 ci = _mm256_mul_ps(nrm, _mm256_fmadd_ps(ca_mb, inv_r, _mm256_mul_ps(chalf_a, _mm256_mul_ps(e2, inv_r3))));
        __m256 crr = _mm256_mul_ps(_mm256_mul_ps(nrm, cb_val), inv_r3);
        if (use_comp)
        {
          const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(vsc, vqc1));
          ci = _mm256_and_ps(ci, mask);
          crr = _mm256_and_ps(crr, mask);
        }
        const __m256 s_rr = _mm256_mul_ps(crr, _mm256_fmadd_ps(rx, fx, _mm256_fmadd_ps(ry, fy, _mm256_mul_ps(rz, fz))));
        ax1 = _mm256_fmadd_ps(ci, fx, _mm256_fmadd_ps(s_rr, rx, ax1));
        ay1 = _mm256_fmadd_ps(ci, fy, _mm256_fmadd_ps(s_rr, ry, ay1));
        az1 = _mm256_fmadd_ps(ci, fz, _mm256_fmadd_ps(s_rr, rz, az1));
      }
    }

    alignas(32) float ox[16], oy[16], oz[16];
    _mm256_store_ps(ox, ax0); _mm256_store_ps(oy, ay0); _mm256_store_ps(oz, az0);
    if (do_hi)
    {
      _mm256_store_ps(ox + 8, ax1); _mm256_store_ps(oy + 8, ay1); _mm256_store_ps(oz + 8, az1);
    }
    for (std::size_t k = 0; k < cnt; ++k)
    {
      lhs_p[3 * (q0 + k) + 0] = ox[k];
      lhs_p[3 * (q0 + k) + 1] = oy[k];
      lhs_p[3 * (q0 + k) + 2] = oz[k];
    }
  }
}

void elastic_filter_brute_avx2(
    std::size_t nv,
    std::size_t nw,
    const float * __restrict src_p,
    const float * __restrict qry_p,
    const float * __restrict rhs_p,
    const float * __restrict eps2_p,
    const float * __restrict norm_p,
    const uint32_t * __restrict src_comp_p,
    const uint32_t * __restrict qry_comp_p,
    const ElasticKernelCoeffs &coeffs,
    float * __restrict lhs_p)
{
  const std::size_t tile_min_chunk = std::max<std::size_t>(1, 4096 / std::max<std::size_t>(1, nv));
  const std::size_t n_tiles = (nw + 15ULL) / 16ULL;

  parallel_for(
      n_tiles,
      [&](std::size_t t_begin, std::size_t t_end)
      {
        elastic_filter_brute_tile_range_avx2(
            t_begin, t_end, nv, nw, src_p, qry_p, rhs_p, eps2_p, norm_p, src_comp_p, qry_comp_p, coeffs, lhs_p);
      },
      tile_min_chunk);
}
#endif

template <typename NodeT>
inline void eval_leaf_p2p(
    float wx,
    float wy,
    float wz,
    uint32_t q_comp,
    const NodeT &leaf,
    std::span<const float> sorted_px,
    std::span<const float> sorted_py,
    std::span<const float> sorted_pz,
    std::span<const float> sorted_eps,
    std::span<const float> sorted_fx,
    std::span<const float> sorted_fy,
    std::span<const float> sorted_fz,
    const uint32_t *sorted_src_comp,
    const ElasticKernelCoeffs &c,
    double &ax,
    double &ay,
    double &az) noexcept
{
  const uint32_t end = leaf.start + leaf.count;
  for (uint32_t j = leaf.start; j < end; ++j)
  {
    if (sorted_src_comp != nullptr && sorted_src_comp[j] != q_comp)
      continue;
    const float rx = wx - sorted_px[j];
    const float ry = wy - sorted_py[j];
    const float rz = wz - sorted_pz[j];
    const float eps = sorted_eps[j];
    const float e2 = eps * eps;
    const float r2_eps = rx * rx + ry * ry + rz * rz + e2;
    const float inv_r = 1.0f / std::sqrt(r2_eps);
    const float inv_r3 = inv_r / r2_eps;
    const float nrm = eps * c.inv_denom;
    const float coeff_i = nrm * (c.a_minus_b * inv_r + c.half_a * e2 * inv_r3);
    const float coeff_rr = nrm * c.b_val * inv_r3;
    const float fx = sorted_fx[j];
    const float fy = sorted_fy[j];
    const float fz = sorted_fz[j];
    const float s_rr = coeff_rr * (rx * fx + ry * fy + rz * fz);
    ax += static_cast<double>(coeff_i * fx + s_rr * rx);
    ay += static_cast<double>(coeff_i * fy + s_rr * ry);
    az += static_cast<double>(coeff_i * fz + s_rr * rz);
  }
}

[[nodiscard]] Result<void> elastic_filter_brute_cpu(
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> source_component_ids,
    std::span<const uint32_t> query_component_ids)
{
  const std::size_t nv = source_positions.size() / 3;
  const std::size_t nw = query_positions.size() / 3;
  const ElasticKernelCoeffs coeffs = compute_elastic_kernel_coeffs(opts.nu);
  std::vector<float> eps2_buf(nv);
  std::vector<float> norm_buf(nv);
  for (std::size_t j = 0; j < nv; ++j)
  {
    const float raw_eps = (opts.radius_mode == ElasticRadiusMode::PerVertex)
                              ? source_radii[j]
                              : opts.fixed_radius;
    const float eps_j = std::max(raw_eps, opts.min_radius);
    eps2_buf[j] = eps_j * eps_j;
    norm_buf[j] = eps_j * coeffs.inv_denom;
  }

  const float *src_p = source_positions.data();
  const float *qry_p = query_positions.data();
  const float *rhs_p = in_rhs.data();
  float *lhs_p = out_lhs.data();
  const float *eps2_p = eps2_buf.data();
  const float *norm_p = norm_buf.data();
  const bool use_comp = !source_component_ids.empty();
  const uint32_t *src_comp_p = use_comp ? source_component_ids.data() : nullptr;
  const uint32_t *qry_comp_p = use_comp ? query_component_ids.data() : nullptr;

#if BARYGRAD_X86_64
  if (cpu_has_avx2_fma() && nw >= 8ULL)
  {
    elastic_filter_brute_avx2(nv, nw, src_p, qry_p, rhs_p, eps2_p, norm_p, src_comp_p, qry_comp_p, coeffs, lhs_p);
    return {};
  }
#endif

  const std::size_t min_chunk = std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, nv));
  parallel_for(
      nw,
      [&](std::size_t begin, std::size_t end)
      {
        for (std::size_t i = begin; i < end; ++i)
        {
          const float wx = qry_p[3 * i + 0];
          const float wy = qry_p[3 * i + 1];
          const float wz = qry_p[3 * i + 2];
          const uint32_t qc = use_comp ? qry_comp_p[i] : 0u;
          double ax = 0.0, ay = 0.0, az = 0.0;

          for (std::size_t j = 0; j < nv; ++j)
          {
            if (use_comp && src_comp_p[j] != qc)
              continue;
            const float rx = wx - src_p[3 * j + 0];
            const float ry = wy - src_p[3 * j + 1];
            const float rz = wz - src_p[3 * j + 2];
            const float e2 = eps2_p[j];
            const float r2_eps = rx * rx + ry * ry + rz * rz + e2;
            const float inv_r = 1.0f / std::sqrt(r2_eps);
            const float inv_r3 = inv_r / r2_eps;
            const float nrm = norm_p[j];
            const float coeff_i = nrm * (coeffs.a_minus_b * inv_r + coeffs.half_a * e2 * inv_r3);
            const float coeff_rr = nrm * coeffs.b_val * inv_r3;

            const float fx = rhs_p[3 * j + 0];
            const float fy = rhs_p[3 * j + 1];
            const float fz = rhs_p[3 * j + 2];
            const float r_dot_f = rx * fx + ry * fy + rz * fz;
            const float s_rr = coeff_rr * r_dot_f;

            ax += static_cast<double>(coeff_i * fx + s_rr * rx);
            ay += static_cast<double>(coeff_i * fy + s_rr * ry);
            az += static_cast<double>(coeff_i * fz + s_rr * rz);
          }

          lhs_p[3 * i + 0] = static_cast<float>(ax);
          lhs_p[3 * i + 1] = static_cast<float>(ay);
          lhs_p[3 * i + 2] = static_cast<float>(az);
        }
      },
      min_chunk);

  return {};
}

[[nodiscard]] inline uint64_t hash_component_ids(std::span<const uint32_t> comp_ids) noexcept
{
  uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(comp_ids.size());
  for (const uint32_t c : comp_ids)
  {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

[[nodiscard]] Result<void> validate_and_resolve_elastic_inputs(
    std::span<const float> &source_positions,
    std::span<const float> &query_positions,
    std::span<const float> &in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> &source_radii,
    std::span<const uint32_t> source_component_ids,
    std::span<const uint32_t> query_component_ids,
    std::size_t &out_nv,
    std::size_t &out_nw,
    std::vector<float> &tmp_src,
    std::vector<float> &tmp_qry,
    std::vector<float> &tmp_rhs,
    std::vector<float> &tmp_rad)
{
  if (auto ok = validate_elastic_filter_options(opts); !ok)
    return ok;
  if ((source_positions.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_positions length must be divisible by 3"});
  if ((query_positions.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "query_positions length must be divisible by 3"});

  out_nv = source_positions.size() / 3;
  out_nw = query_positions.size() / 3;
  if (in_rhs.size() < out_nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "in_rhs span too small for source count"});
  if (out_lhs.size() < out_nw * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_lhs span too small for query count"});

  if (source_component_ids.empty() != query_component_ids.empty())
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "source_component_ids and query_component_ids must either both be provided or both be empty"});
  }
  if (opts.isolate_connected_components && source_component_ids.empty() && (out_nv > 0 || out_nw > 0))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "isolate_connected_components requires component_ids when calling standalone elastic_filter; extract via extract_connected_components or pass triangle indices"});
  }
  if (!source_component_ids.empty())
  {
    if (source_component_ids.size() != out_nv)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_component_ids length must match source count"});
    if (query_component_ids.size() != out_nw)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "query_component_ids length must match query count"});
  }

  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    if (source_radii.size() < out_nv)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_radii span too small for PerVertex mode"});
    for (std::size_t j = 0; j < out_nv; ++j)
    {
      if (!std::isfinite(source_radii[j]) || source_radii[j] <= 0.0f)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "All source_radii entries must be finite and positive"});
    }
  }

  if (out_nw > 0 && out_nv > 0)
  {
    if (spans_overlap(out_lhs.data(), out_nw * 3, in_rhs.data(), out_nv * 3))
    {
      tmp_rhs.assign(in_rhs.data(), in_rhs.data() + out_nv * 3);
      in_rhs = tmp_rhs;
    }
    if (spans_overlap(out_lhs.data(), out_nw * 3, source_positions.data(), out_nv * 3))
    {
      tmp_src.assign(source_positions.data(), source_positions.data() + out_nv * 3);
      source_positions = tmp_src;
    }
    if (spans_overlap(out_lhs.data(), out_nw * 3, query_positions.data(), out_nw * 3))
    {
      tmp_qry.assign(query_positions.data(), query_positions.data() + out_nw * 3);
      query_positions = tmp_qry;
    }
    if (opts.radius_mode == ElasticRadiusMode::PerVertex &&
        spans_overlap(out_lhs.data(), out_nw * 3, source_radii.data(), out_nv))
    {
      tmp_rad.assign(source_radii.data(), source_radii.data() + out_nv);
      source_radii = tmp_rad;
    }
  }
  return {};
}

} // namespace

Result<void> vertex_areas(const MeshView &mesh, std::span<float> out_areas)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return std::unexpected(ok.error());

  const std::size_t nv = mesh.num_vertices();
  const std::size_t nt = mesh.num_triangles();
  if (out_areas.size() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_areas span too small"});
  if (nv == 0)
    return {};
  if (nt == 0)
  {
    std::fill_n(out_areas.data(), nv, 0.0f);
    return {};
  }

  const std::size_t n_threads = parallel_num_threads();
  if (n_threads <= 1 || nt < 2048)
  {
    std::vector<double> accum(nv, 0.0);
    const float *pos = mesh.positions.data();
    const uint32_t *idx = mesh.indices.data();
    for (std::size_t t = 0; t < nt; ++t)
    {
      const std::size_t i0 = static_cast<std::size_t>(idx[3 * t + 0]);
      const std::size_t i1 = static_cast<std::size_t>(idx[3 * t + 1]);
      const std::size_t i2 = static_cast<std::size_t>(idx[3 * t + 2]);
      const float p0x = pos[3 * i0 + 0], p0y = pos[3 * i0 + 1], p0z = pos[3 * i0 + 2];
      const float e1x = pos[3 * i1 + 0] - p0x;
      const float e1y = pos[3 * i1 + 1] - p0y;
      const float e1z = pos[3 * i1 + 2] - p0z;
      const float e2x = pos[3 * i2 + 0] - p0x;
      const float e2y = pos[3 * i2 + 1] - p0y;
      const float e2z = pos[3 * i2 + 2] - p0z;
      const float cx = e1y * e2z - e1z * e2y;
      const float cy = e1z * e2x - e1x * e2z;
      const float cz = e1x * e2y - e1y * e2x;
      const double area_third = (1.0 / 6.0) * std::sqrt(
          static_cast<double>(cx) * static_cast<double>(cx) +
          static_cast<double>(cy) * static_cast<double>(cy) +
          static_cast<double>(cz) * static_cast<double>(cz));
      accum[i0] += area_third;
      accum[i1] += area_third;
      accum[i2] += area_third;
    }
    for (std::size_t v = 0; v < nv; ++v)
      out_areas[v] = static_cast<float>(accum[v]);
    return {};
  }

  std::fill_n(out_areas.data(), nv, 0.0f);
  static CpuGradScratchPool area_pool;
  CpuGradScratchPool::Lease lease(area_pool, n_threads, nv, 1);
  parallel_for_indexed(nt, [&](std::size_t t_begin, std::size_t t_end, std::size_t tid)
  {
    auto &slot = lease.slot(tid);
    float * __restrict acc = slot.buf.data();
    const float * __restrict pos = mesh.positions.data();
    const uint32_t * __restrict idx = mesh.indices.data();
    for (std::size_t t = t_begin; t < t_end; ++t)
    {
      const uint32_t i0 = idx[3 * t + 0];
      const uint32_t i1 = idx[3 * t + 1];
      const uint32_t i2 = idx[3 * t + 2];
      const float p0x = pos[3 * i0 + 0], p0y = pos[3 * i0 + 1], p0z = pos[3 * i0 + 2];
      const float e1x = pos[3 * i1 + 0] - p0x;
      const float e1y = pos[3 * i1 + 1] - p0y;
      const float e1z = pos[3 * i1 + 2] - p0z;
      const float e2x = pos[3 * i2 + 0] - p0x;
      const float e2y = pos[3 * i2 + 1] - p0y;
      const float e2z = pos[3 * i2 + 2] - p0z;
      const float cx = e1y * e2z - e1z * e2y;
      const float cy = e1z * e2x - e1x * e2z;
      const float cz = e1x * e2y - e1y * e2x;
      const float area_third = (1.0f / 6.0f) * std::sqrt(cx * cx + cy * cy + cz * cz);
      slot.mark_tri(i0, i1, i2);
      acc[i0] += area_third;
      acc[i1] += area_third;
      acc[i2] += area_third;
    }
  }, 1024);
  lease.accumulate_and_clear(out_areas.first(nv), 1);
  return {};
}

Result<void> adaptive_vertex_radii(
    const MeshView &mesh,
    float scale,
    std::span<float> out_radii,
    float min_radius)
{
  if (!std::isfinite(scale) || scale <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "scale must be finite and positive"});
  if (!std::isfinite(min_radius) || min_radius <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "min_radius must be finite and positive"});

  if (auto ok = vertex_areas(mesh, out_radii); !ok)
    return ok;

  const std::size_t nv = mesh.num_vertices();
  for (std::size_t v = 0; v < nv; ++v)
  {
    const float r = std::sqrt(std::max(out_radii[v], 0.0f)) * scale;
    out_radii[v] = std::max(r, min_radius);
  }
  return {};
}

void ElasticFilter::invalidate_topology() noexcept
{
  ws_.nv = 0;
  ws_.cached_has_comp = false;
  ws_.cached_comp_hash = 0;
  ws_.call_count = 0;
}

ElasticFilterStats ElasticFilter::stats() const noexcept
{
  return ws_.last_stats;
}

Result<void> ElasticFilter::apply(
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> source_component_ids,
    std::span<const uint32_t> query_component_ids)
{
  std::size_t nv = 0, nw = 0;
  std::vector<float> tmp_src, tmp_qry, tmp_rhs, tmp_rad;
  if (auto ok = validate_and_resolve_elastic_inputs(
          source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
          source_component_ids, query_component_ids,
          nv, nw, tmp_src, tmp_qry, tmp_rhs, tmp_rad);
      !ok)
  {
    return ok;
  }
  if (nw == 0)
    return {};
  if (nv == 0)
  {
    std::fill_n(out_lhs.data(), nw * 3, 0.0f);
    return {};
  }

  ElasticFilterMethod resolved = opts.method;
  if (resolved == ElasticFilterMethod::Auto)
  {
    resolved = (nv * nw <= 250'000ULL)
                   ? ElasticFilterMethod::BruteForce
                   : ElasticFilterMethod::FastMultipole;
  }
  if (resolved == ElasticFilterMethod::BruteForce || nv <= opts.leaf_size)
  {
    ws_.last_stats = ElasticFilterStats{nv, nv > 0 ? 1u : 0u, nv > 0 ? 1u : 0u, 0u, ws_.topology_builds, ws_.moment_refits};
    return elastic_filter_brute_cpu(
        source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
        source_component_ids, query_component_ids);
  }

  const bool has_comp = !source_component_ids.empty();
  const uint64_t comp_hash = has_comp ? hash_component_ids(source_component_ids.first(nv)) : 0ULL;
  const bool self_queries =
      (query_positions.data() == source_positions.data() && nw == nv) &&
      (!has_comp || query_component_ids.data() == source_component_ids.data());
  const bool need_rebuild =
      (ws_.nv != nv) ||
      (ws_.leaf_size != opts.leaf_size) ||
      (ws_.cached_has_comp != has_comp) ||
      (has_comp && ws_.cached_comp_hash != comp_hash) ||
      ((ws_.call_count % opts.rebuild_interval) == 0);

  const uint32_t B = opts.leaf_size;
  const std::size_t num_leaves = (nv + B - 1) / B;
  const std::size_t num_nodes = 2 * num_leaves - 1;

  const bool src_use32 = (!has_comp) && (nv <= 16'777'216ULL);
  const bool qry_use32 = (!has_comp) && (nw <= 16'777'216ULL);
  const bool use_avx2 = cpu_has_avx2_fma();

  float bmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
  float bmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
  float inv_extent = 1.0f;

  auto reduce_bbox = [](std::span<const float> pts, std::size_t count, float out_min[3], float out_max[3])
  {
    const std::size_t n_threads = parallel_num_threads();
    if (n_threads <= 1 || count < 4096)
    {
      const float * __restrict p = pts.data();
      for (std::size_t j = 0; j < count; ++j)
      {
        const float x = p[3 * j + 0], y = p[3 * j + 1], z = p[3 * j + 2];
        out_min[0] = std::min(out_min[0], x); out_min[1] = std::min(out_min[1], y); out_min[2] = std::min(out_min[2], z);
        out_max[0] = std::max(out_max[0], x); out_max[1] = std::max(out_max[1], y); out_max[2] = std::max(out_max[2], z);
      }
      return;
    }
    struct Box { float bmin[3]; float bmax[3]; };
    std::vector<Box> boxes(n_threads, Box{
        {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()},
        {-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}});
    parallel_for_indexed(count, [&](std::size_t begin, std::size_t end, std::size_t tid)
    {
      float mn0 = boxes[tid].bmin[0], mn1 = boxes[tid].bmin[1], mn2 = boxes[tid].bmin[2];
      float mx0 = boxes[tid].bmax[0], mx1 = boxes[tid].bmax[1], mx2 = boxes[tid].bmax[2];
      const float * __restrict p = pts.data();
      for (std::size_t j = begin; j < end; ++j)
      {
        const float x = p[3 * j + 0], y = p[3 * j + 1], z = p[3 * j + 2];
        if (x < mn0) mn0 = x;
        if (x > mx0) mx0 = x;
        if (y < mn1) mn1 = y;
        if (y > mx1) mx1 = y;
        if (z < mn2) mn2 = z;
        if (z > mx2) mx2 = z;
      }
      boxes[tid].bmin[0] = mn0; boxes[tid].bmin[1] = mn1; boxes[tid].bmin[2] = mn2;
      boxes[tid].bmax[0] = mx0; boxes[tid].bmax[1] = mx1; boxes[tid].bmax[2] = mx2;
    }, 2048);
    for (std::size_t t = 0; t < n_threads; ++t)
    {
      for (int d = 0; d < 3; ++d)
      {
        out_min[d] = std::min(out_min[d], boxes[t].bmin[d]);
        out_max[d] = std::max(out_max[d], boxes[t].bmax[d]);
      }
    }
  };

  if (need_rebuild || !self_queries)
  {
    reduce_bbox(source_positions, nv, bmin, bmax);
    if (!self_queries)
      reduce_bbox(query_positions, nw, bmin, bmax);
    const float extent = std::max({bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2], 1e-12f});
    inv_extent = 1.0f / extent;
  }

  if (need_rebuild)
  {
    ws_.nv = nv;
    ws_.leaf_size = B;
    ws_.cached_has_comp = has_comp;
    ws_.cached_comp_hash = comp_hash;
    ws_.src_perm.resize(nv);

    auto build_karras = [&](const auto &leaf_keys)
    {
      ws_.nodes.assign(num_nodes, Workspace::Node{});
      const std::size_t internal_count = num_leaves - 1;
      const int32_t m_i32 = static_cast<int32_t>(num_leaves);
      const auto *lk = leaf_keys.data();
      parallel_for(internal_count, [&](std::size_t i_begin, std::size_t i_end)
      {
        for (std::size_t iu = i_begin; iu < i_end; ++iu)
        {
          const int32_t i = static_cast<int32_t>(iu);
          const int32_t d = (delta_leaf(std::span(lk, num_leaves), m_i32, i, i + 1) >
                             delta_leaf(std::span(lk, num_leaves), m_i32, i, i - 1))
                                ? 1
                                : -1;
          const int32_t d_min = delta_leaf(std::span(lk, num_leaves), m_i32, i, i - d);
          int32_t l_max = 2;
          while (delta_leaf(std::span(lk, num_leaves), m_i32, i, i + l_max * d) > d_min)
            l_max *= 2;
          int32_t l = 0;
          for (int32_t t = l_max / 2; t >= 1; t /= 2)
          {
            if (delta_leaf(std::span(lk, num_leaves), m_i32, i, i + (l + t) * d) > d_min)
              l += t;
          }
          const int32_t j = i + l * d;
          const int32_t d_node = delta_leaf(std::span(lk, num_leaves), m_i32, i, j);
          int32_t s = 0;
          int32_t t = l;
          do
          {
            t = (t + 1) >> 1;
            if (delta_leaf(std::span(lk, num_leaves), m_i32, i, i + (s + t) * d) > d_node)
              s += t;
          } while (t > 1);
          const int32_t split = i + s * d + std::min(d, 0);
          const int32_t left = (std::min(i, j) == split)
                                   ? (static_cast<int32_t>(internal_count) + split)
                                   : split;
          const int32_t right = (std::max(i, j) == split + 1)
                                    ? (static_cast<int32_t>(internal_count) + split + 1)
                                    : (split + 1);
          auto &nd = ws_.nodes[iu];
          nd.left = left;
          nd.right = right;
          ws_.nodes[static_cast<std::size_t>(left)].parent = i;
          ws_.nodes[static_cast<std::size_t>(right)].parent = i;
        }
      }, 512);
      ws_.nodes[0].parent = -1;
    };

    if (src_use32)
    {
      ws_.src_keys32.resize(nv);
      parallel_for(nv, [&](std::size_t begin, std::size_t end)
      {
        const float * __restrict p = source_positions.data();
        uint32_t * __restrict kp = ws_.src_keys32.data();
        uint32_t * __restrict vp = ws_.src_perm.data();
        for (std::size_t j = begin; j < end; ++j)
        {
          kp[j] = encode_morton_32(p[3 * j + 0], p[3 * j + 1], p[3 * j + 2], bmin, inv_extent);
          vp[j] = static_cast<uint32_t>(j);
        }
      }, 2048);
      radix_sort_parallel(nv, ws_.src_keys32, ws_.src_perm, ws_.src_keys32_tmp, ws_.src_perm_tmp);
      ws_.leaf_keys32.resize(num_leaves);
      parallel_for(num_leaves, [&](std::size_t begin, std::size_t end)
      {
        for (std::size_t l = begin; l < end; ++l)
          ws_.leaf_keys32[l] = ws_.src_keys32[l * B];
      }, 512);
      build_karras(ws_.leaf_keys32);
    }
    else
    {
      ws_.src_keys.resize(nv);
      parallel_for(nv, [&](std::size_t begin, std::size_t end)
      {
        const float * __restrict p = source_positions.data();
        const uint32_t * __restrict cp = has_comp ? source_component_ids.data() : nullptr;
        uint64_t * __restrict kp = ws_.src_keys.data();
        uint32_t * __restrict vp = ws_.src_perm.data();
        for (std::size_t j = begin; j < end; ++j)
        {
          kp[j] = (cp != nullptr)
                      ? ((static_cast<uint64_t>(cp[j]) << 32) |
                         static_cast<uint64_t>(encode_morton_32(p[3 * j + 0], p[3 * j + 1], p[3 * j + 2], bmin, inv_extent)))
                      : encode_morton_63(p[3 * j + 0], p[3 * j + 1], p[3 * j + 2], bmin, inv_extent);
          vp[j] = static_cast<uint32_t>(j);
        }
      }, 2048);
      radix_sort_parallel(nv, ws_.src_keys, ws_.src_perm, ws_.src_keys_tmp, ws_.src_perm_tmp);
      ws_.leaf_keys.resize(num_leaves);
      parallel_for(num_leaves, [&](std::size_t begin, std::size_t end)
      {
        for (std::size_t l = begin; l < end; ++l)
          ws_.leaf_keys[l] = ws_.src_keys[l * B];
      }, 512);
      build_karras(ws_.leaf_keys);
    }

    parallel_for(num_nodes, [&](std::size_t begin, std::size_t end)
    {
      for (std::size_t u = begin; u < end; ++u)
      {
        int32_t cur = static_cast<int32_t>(u);
        int32_t skip = -1;
        while (cur > 0)
        {
          const int32_t p = ws_.nodes[static_cast<std::size_t>(cur)].parent;
          if (p < 0)
            break;
          if (ws_.nodes[static_cast<std::size_t>(p)].left == cur)
          {
            skip = ws_.nodes[static_cast<std::size_t>(p)].right;
            break;
          }
          cur = p;
        }
        ws_.nodes[u].skip_next = skip;
      }
    }, 512);

    const std::size_t internal_count = num_leaves - 1;
    ws_.bfs_order.clear();
    ws_.bfs_order.reserve(internal_count);
    ws_.bfs_order.push_back(0);
    for (std::size_t idx = 0; idx < ws_.bfs_order.size(); ++idx)
    {
      const auto &nd = ws_.nodes[static_cast<std::size_t>(ws_.bfs_order[idx])];
      if (nd.left >= 0 && nd.left < static_cast<int32_t>(internal_count))
        ws_.bfs_order.push_back(nd.left);
      if (nd.right >= 0 && nd.right < static_cast<int32_t>(internal_count))
        ws_.bfs_order.push_back(nd.right);
    }
    ++ws_.topology_builds;
  }

  ws_.sorted_px.resize(nv);
  ws_.sorted_py.resize(nv);
  ws_.sorted_pz.resize(nv);
  ws_.sorted_eps.resize(nv);
  ws_.sorted_fx.resize(nv);
  ws_.sorted_fy.resize(nv);
  ws_.sorted_fz.resize(nv);
  ws_.sorted_src_comp.resize(has_comp ? nv : 0ULL);
  parallel_for(nv, [&](std::size_t begin, std::size_t end)
  {
    const uint32_t * __restrict perm = ws_.src_perm.data();
    const float * __restrict sp = source_positions.data();
    const float * __restrict rh = in_rhs.data();
    const bool per_vtx = (opts.radius_mode == ElasticRadiusMode::PerVertex);
    const float * __restrict rad = source_radii.data();
    const uint32_t * __restrict comp_in = has_comp ? source_component_ids.data() : nullptr;
    float * __restrict opx = ws_.sorted_px.data();
    float * __restrict opy = ws_.sorted_py.data();
    float * __restrict opz = ws_.sorted_pz.data();
    float * __restrict oeps = ws_.sorted_eps.data();
    float * __restrict ofx = ws_.sorted_fx.data();
    float * __restrict ofy = ws_.sorted_fy.data();
    float * __restrict ofz = ws_.sorted_fz.data();
    uint32_t * __restrict ocomp = has_comp ? ws_.sorted_src_comp.data() : nullptr;
    for (std::size_t k = begin; k < end; ++k)
    {
      const uint32_t src_i = perm[k];
      opx[k] = sp[3 * src_i + 0];
      opy[k] = sp[3 * src_i + 1];
      opz[k] = sp[3 * src_i + 2];
      const float raw_eps = per_vtx ? rad[src_i] : opts.fixed_radius;
      oeps[k] = std::max(raw_eps, opts.min_radius);
      ofx[k] = rh[3 * src_i + 0];
      ofy[k] = rh[3 * src_i + 1];
      ofz[k] = rh[3 * src_i + 2];
      if (ocomp != nullptr)
        ocomp[k] = comp_in[src_i];
    }
  }, 2048);

  refit_lbvh_moments(
      nv, num_leaves, B, opts.multipole_order,
      ws_.sorted_px, ws_.sorted_py, ws_.sorted_pz, ws_.sorted_eps,
      ws_.sorted_fx, ws_.sorted_fy, ws_.sorted_fz, ws_.sorted_src_comp,
      ws_.bfs_order, ws_.nodes);
  ++ws_.moment_refits;
  ++ws_.call_count;

  if (!self_queries)
  {
    ws_.qry_perm.resize(nw);
    if (qry_use32)
    {
      ws_.qry_keys32.resize(nw);
      parallel_for(nw, [&](std::size_t begin, std::size_t end)
      {
        const float * __restrict q = query_positions.data();
        uint32_t * __restrict kq = ws_.qry_keys32.data();
        uint32_t * __restrict pq = ws_.qry_perm.data();
        for (std::size_t i = begin; i < end; ++i)
        {
          kq[i] = encode_morton_32(q[3 * i + 0], q[3 * i + 1], q[3 * i + 2], bmin, inv_extent);
          pq[i] = static_cast<uint32_t>(i);
        }
      }, 2048);
      radix_sort_parallel(nw, ws_.qry_keys32, ws_.qry_perm, ws_.qry_keys32_tmp, ws_.qry_perm_tmp);
    }
    else
    {
      ws_.qry_keys.resize(nw);
      parallel_for(nw, [&](std::size_t begin, std::size_t end)
      {
        const float * __restrict q = query_positions.data();
        const uint32_t * __restrict cq = has_comp ? query_component_ids.data() : nullptr;
        uint64_t * __restrict kq = ws_.qry_keys.data();
        uint32_t * __restrict pq = ws_.qry_perm.data();
        for (std::size_t i = begin; i < end; ++i)
        {
          kq[i] = (cq != nullptr)
                      ? ((static_cast<uint64_t>(cq[i]) << 32) |
                         static_cast<uint64_t>(encode_morton_32(q[3 * i + 0], q[3 * i + 1], q[3 * i + 2], bmin, inv_extent)))
                      : encode_morton_63(q[3 * i + 0], q[3 * i + 1], q[3 * i + 2], bmin, inv_extent);
          pq[i] = static_cast<uint32_t>(i);
        }
      }, 2048);
      radix_sort_parallel(nw, ws_.qry_keys, ws_.qry_perm, ws_.qry_keys_tmp, ws_.qry_perm_tmp);
    }
  }

  const std::span<const uint32_t> q_perm = self_queries ? std::span<const uint32_t>(ws_.src_perm)
                                                        : std::span<const uint32_t>(ws_.qry_perm);
  const ElasticKernelCoeffs coeffs = compute_elastic_kernel_coeffs(opts.nu);
  const float inv_theta = 1.0f / opts.theta;
  const float theta2 = opts.theta * opts.theta;
  const uint32_t *src_comp_sorted = has_comp ? ws_.sorted_src_comp.data() : nullptr;
  const uint32_t *qry_comp_raw = has_comp ? query_component_ids.data() : nullptr;

  if (resolved == ElasticFilterMethod::BarnesHut)
  {
    parallel_for(
        nw,
        [&](std::size_t begin, std::size_t end)
        {
          for (std::size_t k = begin; k < end; ++k)
          {
            const uint32_t qi = q_perm[k];
            const float wx = query_positions[3 * qi + 0];
            const float wy = query_positions[3 * qi + 1];
            const float wz = query_positions[3 * qi + 2];
            const uint32_t qc = has_comp ? qry_comp_raw[qi] : 0u;
            double ax = 0.0, ay = 0.0, az = 0.0;

            int32_t u = 0;
            while (u >= 0)
            {
              const auto &nd = ws_.nodes[static_cast<std::size_t>(u)];
              if (has_comp && (qc < nd.comp_min || qc > nd.comp_max))
              {
                u = nd.skip_next;
                continue;
              }
              if (nd.left < 0)
              {
                const uint32_t *leaf_comp_p = (has_comp && nd.comp_min != nd.comp_max) ? src_comp_sorted : nullptr;
#if BARYGRAD_X86_64
                if (use_avx2 && nd.count >= 8u)
                {
                  eval_leaf_p2p_soa_avx2(
                      wx, wy, wz, qc, nd,
                      ws_.sorted_px.data(), ws_.sorted_py.data(), ws_.sorted_pz.data(),
                      ws_.sorted_eps.data(),
                      ws_.sorted_fx.data(), ws_.sorted_fy.data(), ws_.sorted_fz.data(),
                      leaf_comp_p, coeffs, ax, ay, az);
                }
                else
#endif
                {
                  eval_leaf_p2p(
                      wx, wy, wz, qc, nd,
                      ws_.sorted_px, ws_.sorted_py, ws_.sorted_pz, ws_.sorted_eps,
                      ws_.sorted_fx, ws_.sorted_fy, ws_.sorted_fz, leaf_comp_p, coeffs, ax, ay, az);
                }
                u = nd.skip_next;
              }
              else
              {
                const bool node_pure = !has_comp || (nd.comp_min == nd.comp_max);
                const float dx = wx - nd.center[0];
                const float dy = wy - nd.center[1];
                const float dz = wz - nd.center[2];
                const float dist2 = dx * dx + dy * dy + dz * dz;
                const float thresh = nd.radius * inv_theta;
                if (node_pure && dist2 > thresh * thresh)
                {
                  eval_m2p_node(wx, wy, wz, nd, coeffs, opts.multipole_order, ax, ay, az);
                  u = nd.skip_next;
                }
                else
                {
                  u = nd.left;
                }
              }
            }
            out_lhs[3 * qi + 0] = static_cast<float>(ax);
            out_lhs[3 * qi + 1] = static_cast<float>(ay);
            out_lhs[3 * qi + 2] = static_cast<float>(az);
          }
        },
        256);
  }
  else
  {
    constexpr std::size_t kClusterSize = 64;
    const std::size_t num_clusters = (nw + kClusterSize - 1) / kClusterSize;
    parallel_for(
        num_clusters,
        [&](std::size_t c_begin, std::size_t c_end)
        {
          for (std::size_t cid = c_begin; cid < c_end; ++cid)
          {
            const std::size_t q_start = cid * kClusterSize;
            const std::size_t q_end = std::min(nw, q_start + kClusterSize);
            const std::size_t q_cnt = q_end - q_start;

            alignas(32) float qx[kClusterSize];
            alignas(32) float qy[kClusterSize];
            alignas(32) float qz[kClusterSize];
            alignas(32) uint32_t qids[kClusterSize];
            alignas(32) uint32_t qcomp[kClusterSize]{};

            float tmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
            float tmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            uint32_t q_cmin = has_comp ? qry_comp_raw[q_perm[q_start]] : 0u;
            uint32_t q_cmax = q_cmin;
            for (std::size_t k = 0; k < q_cnt; ++k)
            {
              const uint32_t qi = q_perm[q_start + k];
              qids[k] = qi;
              if (has_comp)
              {
                const uint32_t qc = qry_comp_raw[qi];
                qcomp[k] = qc;
                if (qc < q_cmin) q_cmin = qc;
                if (qc > q_cmax) q_cmax = qc;
              }
              const float wx = query_positions[3 * qi + 0];
              const float wy = query_positions[3 * qi + 1];
              const float wz = query_positions[3 * qi + 2];
              qx[k] = wx;
              qy[k] = wy;
              qz[k] = wz;
              tmin[0] = std::min(tmin[0], wx);
              tmin[1] = std::min(tmin[1], wy);
              tmin[2] = std::min(tmin[2], wz);
              tmax[0] = std::max(tmax[0], wx);
              tmax[1] = std::max(tmax[1], wy);
              tmax[2] = std::max(tmax[2], wz);
            }
            const std::size_t q_vecs = (q_cnt + 7ULL) / 8ULL;
            const std::size_t q_pad = q_vecs * 8ULL;
            for (std::size_t k = q_cnt; k < q_pad; ++k)
            {
              qx[k] = qx[0];
              qy[k] = qy[0];
              qz[k] = qz[0];
              qcomp[k] = qcomp[0];
            }
            const bool q_cluster_pure = !has_comp || (q_cmin == q_cmax);

            const float tc[3]{
                0.5f * (tmin[0] + tmax[0]),
                0.5f * (tmin[1] + tmax[1]),
                0.5f * (tmin[2] + tmax[2])};
            const float hx = tmax[0] - tc[0];
            const float hy = tmax[1] - tc[1];
            const float hz = tmax[2] - tc[2];
            const float tr = std::sqrt(hx * hx + hy * hy + hz * hz);

            double l0[3]{0.0, 0.0, 0.0};
            double jmat[9]{};

#if BARYGRAD_X86_64
            if (use_avx2)
            {
              alignas(32) float ax[kClusterSize]{};
              alignas(32) float ay[kClusterSize]{};
              alignas(32) float az[kClusterSize]{};
              int32_t u = 0;
              while (u >= 0)
              {
                const auto &nd = ws_.nodes[static_cast<std::size_t>(u)];
                if (has_comp && (q_cmax < nd.comp_min || q_cmin > nd.comp_max))
                {
                  u = nd.skip_next;
                  continue;
                }
                const bool node_pure = !has_comp || (nd.comp_min == nd.comp_max);
                const float dcx = tc[0] - nd.center[0];
                const float dcy = tc[1] - nd.center[1];
                const float dcz = tc[2] - nd.center[2];
                const float d_center2 = dcx * dcx + dcy * dcy + dcz * dcz;

                if (nd.left >= 0)
                {
                  const float mac_sum = (nd.radius + 1.5f * tr) * inv_theta;
                  if (node_pure && q_cluster_pure && (!has_comp || nd.comp_min == q_cmin) &&
                      d_center2 > mac_sum * mac_sum)
                  {
                    eval_m2l_node(tc, nd, coeffs, opts.multipole_order, l0, jmat);
                    u = nd.skip_next;
                    continue;
                  }
                  const float r2_s = nd.radius * nd.radius;
                  if (node_pure &&
                      r2_s < theta2 * point_to_aabb_dist2(nd.center[0], nd.center[1], nd.center[2], tmin, tmax))
                  {
                    const uint32_t *qcp = (has_comp && !q_cluster_pure) ? qcomp : nullptr;
                    eval_m2p_cluster_avx2(q_vecs, qx, qy, qz, qcp, nd, coeffs, opts.multipole_order, ax, ay, az);
                    u = nd.skip_next;
                    continue;
                  }
                  u = nd.left;
                }
                else
                {
                  const bool exact_all = !has_comp || (node_pure && q_cluster_pure && nd.comp_min == q_cmin);
                  eval_leaf_p2p_cluster_avx2(
                      q_vecs, qx, qy, qz, exact_all ? nullptr : qcomp, nd,
                      ws_.sorted_px.data(), ws_.sorted_py.data(), ws_.sorted_pz.data(),
                      ws_.sorted_eps.data(),
                      ws_.sorted_fx.data(), ws_.sorted_fy.data(), ws_.sorted_fz.data(),
                      exact_all ? nullptr : src_comp_sorted,
                      coeffs, ax, ay, az);
                  u = nd.skip_next;
                }
              }

              for (std::size_t k = 0; k < q_cnt; ++k)
              {
                const uint32_t qi = qids[k];
                const double dx = static_cast<double>(qx[k] - tc[0]);
                const double dy = static_cast<double>(qy[k] - tc[1]);
                const double dz = static_cast<double>(qz[k] - tc[2]);
                const double fx = static_cast<double>(ax[k]) + l0[0] + jmat[0] * dx + jmat[1] * dy + jmat[2] * dz;
                const double fy = static_cast<double>(ay[k]) + l0[1] + jmat[3] * dx + jmat[4] * dy + jmat[5] * dz;
                const double fz = static_cast<double>(az[k]) + l0[2] + jmat[6] * dx + jmat[7] * dy + jmat[8] * dz;
                out_lhs[3 * qi + 0] = static_cast<float>(fx);
                out_lhs[3 * qi + 1] = static_cast<float>(fy);
                out_lhs[3 * qi + 2] = static_cast<float>(fz);
              }
            }
            else
#endif
            {
              std::array<double, kClusterSize * 3> local_acc{};
              int32_t u = 0;
              while (u >= 0)
              {
                const auto &nd = ws_.nodes[static_cast<std::size_t>(u)];
                if (has_comp && (q_cmax < nd.comp_min || q_cmin > nd.comp_max))
                {
                  u = nd.skip_next;
                  continue;
                }
                const bool node_pure = !has_comp || (nd.comp_min == nd.comp_max);
                const float dcx = tc[0] - nd.center[0];
                const float dcy = tc[1] - nd.center[1];
                const float dcz = tc[2] - nd.center[2];
                const float d_center2 = dcx * dcx + dcy * dcy + dcz * dcz;

                if (nd.left >= 0)
                {
                  const float mac_sum = (nd.radius + 1.5f * tr) * inv_theta;
                  if (node_pure && q_cluster_pure && (!has_comp || nd.comp_min == q_cmin) &&
                      d_center2 > mac_sum * mac_sum)
                  {
                    eval_m2l_node(tc, nd, coeffs, opts.multipole_order, l0, jmat);
                    u = nd.skip_next;
                    continue;
                  }
                  const float r2_s = nd.radius * nd.radius;
                  if (node_pure &&
                      r2_s < theta2 * point_to_aabb_dist2(nd.center[0], nd.center[1], nd.center[2], tmin, tmax))
                  {
                    for (std::size_t k = 0; k < q_cnt; ++k)
                    {
                      if (has_comp && qcomp[k] != nd.comp_min)
                        continue;
                      eval_m2p_node(
                          qx[k], qy[k], qz[k], nd, coeffs, opts.multipole_order,
                          local_acc[3 * k + 0], local_acc[3 * k + 1], local_acc[3 * k + 2]);
                    }
                    u = nd.skip_next;
                    continue;
                  }
                  u = nd.left;
                }
                else
                {
                  const uint32_t *leaf_comp_p = (has_comp && !node_pure) ? src_comp_sorted : nullptr;
                  for (std::size_t k = 0; k < q_cnt; ++k)
                  {
                    eval_leaf_p2p(
                        qx[k], qy[k], qz[k], qcomp[k], nd,
                        ws_.sorted_px, ws_.sorted_py, ws_.sorted_pz, ws_.sorted_eps,
                        ws_.sorted_fx, ws_.sorted_fy, ws_.sorted_fz, leaf_comp_p, coeffs,
                        local_acc[3 * k + 0], local_acc[3 * k + 1], local_acc[3 * k + 2]);
                  }
                  u = nd.skip_next;
                }
              }

              for (std::size_t k = 0; k < q_cnt; ++k)
              {
                const uint32_t qi = qids[k];
                const double dx = static_cast<double>(qx[k] - tc[0]);
                const double dy = static_cast<double>(qy[k] - tc[1]);
                const double dz = static_cast<double>(qz[k] - tc[2]);
                const double fx = local_acc[3 * k + 0] + l0[0] + jmat[0] * dx + jmat[1] * dy + jmat[2] * dz;
                const double fy = local_acc[3 * k + 1] + l0[1] + jmat[3] * dx + jmat[4] * dy + jmat[5] * dz;
                const double fz = local_acc[3 * k + 2] + l0[2] + jmat[6] * dx + jmat[7] * dy + jmat[8] * dz;
                out_lhs[3 * qi + 0] = static_cast<float>(fx);
                out_lhs[3 * qi + 1] = static_cast<float>(fy);
                out_lhs[3 * qi + 2] = static_cast<float>(fz);
              }
            }
          }
        },
        16);
  }

  const std::size_t ws_bytes =
      ws_.src_keys.capacity() * sizeof(uint64_t) +
      ws_.src_keys_tmp.capacity() * sizeof(uint64_t) +
      ws_.src_keys32.capacity() * sizeof(uint32_t) +
      ws_.src_keys32_tmp.capacity() * sizeof(uint32_t) +
      ws_.src_perm.capacity() * sizeof(uint32_t) +
      ws_.src_perm_tmp.capacity() * sizeof(uint32_t) +
      ws_.sorted_src_comp.capacity() * sizeof(uint32_t) +
      ws_.sorted_px.capacity() * sizeof(float) * 6ULL +
      ws_.sorted_eps.capacity() * sizeof(float) +
      ws_.nodes.capacity() * sizeof(Workspace::Node) +
      (self_queries ? 0u : (ws_.qry_keys.capacity() * sizeof(uint64_t) +
                            ws_.qry_keys32.capacity() * sizeof(uint32_t) +
                            ws_.qry_perm.capacity() * sizeof(uint32_t)));
  ws_.last_stats = ElasticFilterStats{nv, num_leaves, num_nodes, ws_bytes, ws_.topology_builds, ws_.moment_refits};
  return {};
}

Result<void> ElasticFilter::apply(
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> component_ids)
{
  return apply(
      positions, positions, in_rhs, out_lhs, opts, source_radii,
      component_ids, component_ids);
}

Result<void> elastic_filter(
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> source_component_ids,
    std::span<const uint32_t> query_component_ids)
{
  std::size_t nv = 0, nw = 0;
  std::vector<float> tmp_src, tmp_qry, tmp_rhs, tmp_rad;
  if (auto ok = validate_and_resolve_elastic_inputs(
          source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
          source_component_ids, query_component_ids,
          nv, nw, tmp_src, tmp_qry, tmp_rhs, tmp_rad);
      !ok)
  {
    return ok;
  }
  if (nw == 0)
    return {};
  if (nv == 0)
  {
    std::fill_n(out_lhs.data(), nw * 3, 0.0f);
    return {};
  }

  ElasticFilterMethod resolved = opts.method;
  if (resolved == ElasticFilterMethod::Auto)
  {
    resolved = (nv * nw <= 250'000ULL)
                   ? ElasticFilterMethod::BruteForce
                   : ElasticFilterMethod::FastMultipole;
  }
  if (resolved == ElasticFilterMethod::BruteForce || nv <= opts.leaf_size)
  {
    return elastic_filter_brute_cpu(
        source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
        source_component_ids, query_component_ids);
  }

  ElasticFilter filter;
  return filter.apply(
      source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
      source_component_ids, query_component_ids);
}

Result<void> elastic_filter(
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> component_ids)
{
  return elastic_filter(
      positions, positions, in_rhs, out_lhs, opts, source_radii,
      component_ids, component_ids);
}

} // namespace barygrad::cpu
