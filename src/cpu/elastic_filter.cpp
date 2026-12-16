#include "barygrad/cpu/ops.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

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

void radix_sort_64(
    std::size_t n,
    std::vector<uint64_t> &keys,
    std::vector<uint32_t> &vals,
    std::vector<uint64_t> &keys_tmp,
    std::vector<uint32_t> &vals_tmp)
{
  if (n <= 1)
    return;
  keys_tmp.resize(n);
  vals_tmp.resize(n);

  for (int pass = 0; pass < 8; ++pass)
  {
    const int shift = pass * 8;
    std::array<std::size_t, 256> counts{};
    for (std::size_t i = 0; i < n; ++i)
      ++counts[(keys[i] >> shift) & 0xFFu];

    std::size_t sum = 0;
    for (std::size_t b = 0; b < 256; ++b)
    {
      const std::size_t c = counts[b];
      counts[b] = sum;
      sum += c;
    }

    for (std::size_t i = 0; i < n; ++i)
    {
      const uint32_t bucket = static_cast<uint32_t>((keys[i] >> shift) & 0xFFu);
      const std::size_t dst = counts[bucket]++;
      keys_tmp[dst] = keys[i];
      vals_tmp[dst] = vals[i];
    }

    keys.swap(keys_tmp);
    vals.swap(vals_tmp);
  }
}

[[nodiscard]] inline int32_t delta_leaf(
    std::span<const uint64_t> leaf_keys,
    int32_t num_leaves,
    int32_t i,
    int32_t j) noexcept
{
  if (j < 0 || j >= num_leaves)
    return -1;
  const uint64_t ki = leaf_keys[static_cast<std::size_t>(i)];
  const uint64_t kj = leaf_keys[static_cast<std::size_t>(j)];
  if (ki != kj)
    return static_cast<int32_t>(std::countl_zero(ki ^ kj));
  return 64 + static_cast<int32_t>(std::countl_zero(
                  static_cast<uint32_t>(i) ^ static_cast<uint32_t>(j)));
}

template <typename NodeT>
void refit_lbvh_moments(
    std::size_t nv,
    std::size_t num_leaves,
    uint32_t leaf_size,
    uint32_t multipole_order,
    std::span<const float> sorted_pos,
    std::span<const float> sorted_eps,
    std::span<const float> sorted_rhs,
    std::vector<NodeT> &nodes)
{
  const std::size_t internal_count = num_leaves - 1;

  parallel_for(
      num_leaves,
      [&](std::size_t begin, std::size_t end)
      {
        for (std::size_t l = begin; l < end; ++l)
        {
          NodeT &leaf = nodes[internal_count + l];
          const uint32_t s = static_cast<uint32_t>(l * leaf_size);
          const uint32_t e = static_cast<uint32_t>(std::min(nv, (l + 1) * leaf_size));
          leaf.start = s;
          leaf.count = e - s;

          float bmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
          float bmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
          double eps2_sum = 0.0;
          double q0 = 0.0, q1 = 0.0, q2 = 0.0;
          double h0 = 0.0, h1 = 0.0, h2 = 0.0;

          for (uint32_t k = s; k < e; ++k)
          {
            const float px = sorted_pos[3 * k + 0];
            const float py = sorted_pos[3 * k + 1];
            const float pz = sorted_pos[3 * k + 2];
            bmin[0] = std::min(bmin[0], px);
            bmin[1] = std::min(bmin[1], py);
            bmin[2] = std::min(bmin[2], pz);
            bmax[0] = std::max(bmax[0], px);
            bmax[1] = std::max(bmax[1], py);
            bmax[2] = std::max(bmax[2], pz);

            const float eps = sorted_eps[k];
            const float eps2 = eps * eps;
            const float eps3 = eps2 * eps;
            eps2_sum += static_cast<double>(eps2);

            const float fx = sorted_rhs[3 * k + 0];
            const float fy = sorted_rhs[3 * k + 1];
            const float fz = sorted_rhs[3 * k + 2];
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
              const float dx = sorted_pos[3 * k + 0] - cx;
              const float dy = sorted_pos[3 * k + 1] - cy;
              const float dz = sorted_pos[3 * k + 2] - cz;
              const float eps = sorted_eps[k];
              const float qx = eps * sorted_rhs[3 * k + 0];
              const float qy = eps * sorted_rhs[3 * k + 1];
              const float qz = eps * sorted_rhs[3 * k + 2];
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

  // Bottom-up internal aggregation (Karras indices guarantee every child >= parent or leaf)
  // Compute topological order via iterative BFS/postorder once per call to remain order-independent.
  std::vector<int32_t> order;
  order.reserve(internal_count);
  order.push_back(0);
  for (std::size_t idx = 0; idx < order.size(); ++idx)
  {
    const NodeT &nd = nodes[static_cast<std::size_t>(order[idx])];
    if (nd.left >= 0 && nd.left < static_cast<int32_t>(internal_count))
      order.push_back(nd.left);
    if (nd.right >= 0 && nd.right < static_cast<int32_t>(internal_count))
      order.push_back(nd.right);
  }

  for (auto it = order.rbegin(); it != order.rend(); ++it)
  {
    NodeT &p = nodes[static_cast<std::size_t>(*it)];
    const NodeT &l = nodes[static_cast<std::size_t>(p.left)];
    const NodeT &r = nodes[static_cast<std::size_t>(p.right)];
    p.count = l.count + r.count;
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

template <typename NodeT>
inline void eval_leaf_p2p(
    float wx,
    float wy,
    float wz,
    const NodeT &leaf,
    std::span<const float> sorted_pos,
    std::span<const float> sorted_eps,
    std::span<const float> sorted_rhs,
    const ElasticKernelCoeffs &c,
    double &ax,
    double &ay,
    double &az) noexcept
{
  const uint32_t end = leaf.start + leaf.count;
  for (uint32_t j = leaf.start; j < end; ++j)
  {
    const float rx = wx - sorted_pos[3 * j + 0];
    const float ry = wy - sorted_pos[3 * j + 1];
    const float rz = wz - sorted_pos[3 * j + 2];
    const float eps = sorted_eps[j];
    const float e2 = eps * eps;
    const float r2_eps = rx * rx + ry * ry + rz * rz + e2;
    const float inv_r = 1.0f / std::sqrt(r2_eps);
    const float inv_r3 = inv_r / r2_eps;
    const float nrm = eps * c.inv_denom;
    const float coeff_i = nrm * (c.a_minus_b * inv_r + c.half_a * e2 * inv_r3);
    const float coeff_rr = nrm * c.b_val * inv_r3;
    const float fx = sorted_rhs[3 * j + 0];
    const float fy = sorted_rhs[3 * j + 1];
    const float fz = sorted_rhs[3 * j + 2];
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
    std::span<const float> source_radii)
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
          double ax = 0.0, ay = 0.0, az = 0.0;

          for (std::size_t j = 0; j < nv; ++j)
          {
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

[[nodiscard]] Result<void> validate_and_resolve_elastic_inputs(
    std::span<const float> &source_positions,
    std::span<const float> &query_positions,
    std::span<const float> &in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> &source_radii,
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
    std::span<const float> source_radii)
{
  std::size_t nv = 0, nw = 0;
  std::vector<float> tmp_src, tmp_qry, tmp_rhs, tmp_rad;
  if (auto ok = validate_and_resolve_elastic_inputs(
          source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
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
    return elastic_filter_brute_cpu(source_positions, query_positions, in_rhs, out_lhs, opts, source_radii);
  }

  const bool self_queries = (query_positions.data() == source_positions.data() && nw == nv);
  const bool need_rebuild =
      (ws_.nv != nv) ||
      (ws_.leaf_size != opts.leaf_size) ||
      ((ws_.call_count % opts.rebuild_interval) == 0);

  const uint32_t B = opts.leaf_size;
  const std::size_t num_leaves = (nv + B - 1) / B;
  const std::size_t num_nodes = 2 * num_leaves - 1;

  float bmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
  float bmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
  float inv_extent = 1.0f;

  if (need_rebuild || !self_queries)
  {
    for (std::size_t j = 0; j < nv; ++j)
    {
      bmin[0] = std::min(bmin[0], source_positions[3 * j + 0]);
      bmin[1] = std::min(bmin[1], source_positions[3 * j + 1]);
      bmin[2] = std::min(bmin[2], source_positions[3 * j + 2]);
      bmax[0] = std::max(bmax[0], source_positions[3 * j + 0]);
      bmax[1] = std::max(bmax[1], source_positions[3 * j + 1]);
      bmax[2] = std::max(bmax[2], source_positions[3 * j + 2]);
    }
    if (!self_queries)
    {
      for (std::size_t i = 0; i < nw; ++i)
      {
        bmin[0] = std::min(bmin[0], query_positions[3 * i + 0]);
        bmin[1] = std::min(bmin[1], query_positions[3 * i + 1]);
        bmin[2] = std::min(bmin[2], query_positions[3 * i + 2]);
        bmax[0] = std::max(bmax[0], query_positions[3 * i + 0]);
        bmax[1] = std::max(bmax[1], query_positions[3 * i + 1]);
        bmax[2] = std::max(bmax[2], query_positions[3 * i + 2]);
      }
    }
    const float extent = std::max({bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2], 1e-12f});
    inv_extent = 1.0f / extent;
  }

  if (need_rebuild)
  {
    ws_.nv = nv;
    ws_.leaf_size = B;
    ws_.src_keys.resize(nv);
    ws_.src_perm.resize(nv);
    for (std::size_t j = 0; j < nv; ++j)
    {
      ws_.src_keys[j] = encode_morton_63(
          source_positions[3 * j + 0], source_positions[3 * j + 1], source_positions[3 * j + 2],
          bmin, inv_extent);
      ws_.src_perm[j] = static_cast<uint32_t>(j);
    }
    radix_sort_64(nv, ws_.src_keys, ws_.src_perm, ws_.src_keys_tmp, ws_.src_perm_tmp);

    ws_.leaf_keys.resize(num_leaves);
    for (std::size_t l = 0; l < num_leaves; ++l)
      ws_.leaf_keys[l] = ws_.src_keys[l * B];

    ws_.nodes.assign(num_nodes, Workspace::Node{});
    const std::size_t internal_count = num_leaves - 1;
    const int32_t m_i32 = static_cast<int32_t>(num_leaves);
    for (int32_t i = 0; i < m_i32 - 1; ++i)
    {
      const int32_t d = (delta_leaf(ws_.leaf_keys, m_i32, i, i + 1) >
                         delta_leaf(ws_.leaf_keys, m_i32, i, i - 1))
                            ? 1
                            : -1;
      const int32_t d_min = delta_leaf(ws_.leaf_keys, m_i32, i, i - d);
      int32_t l_max = 2;
      while (delta_leaf(ws_.leaf_keys, m_i32, i, i + l_max * d) > d_min)
        l_max *= 2;
      int32_t l = 0;
      for (int32_t t = l_max / 2; t >= 1; t /= 2)
      {
        if (delta_leaf(ws_.leaf_keys, m_i32, i, i + (l + t) * d) > d_min)
          l += t;
      }
      const int32_t j = i + l * d;
      const int32_t d_node = delta_leaf(ws_.leaf_keys, m_i32, i, j);
      int32_t s = 0;
      int32_t t = l;
      do
      {
        t = (t + 1) >> 1;
        if (delta_leaf(ws_.leaf_keys, m_i32, i, i + (s + t) * d) > d_node)
          s += t;
      } while (t > 1);
      const int32_t split = i + s * d + std::min(d, 0);
      const int32_t left = (std::min(i, j) == split)
                               ? (static_cast<int32_t>(internal_count) + split)
                               : split;
      const int32_t right = (std::max(i, j) == split + 1)
                                ? (static_cast<int32_t>(internal_count) + split + 1)
                                : (split + 1);
      auto &nd = ws_.nodes[static_cast<std::size_t>(i)];
      nd.left = left;
      nd.right = right;
      ws_.nodes[static_cast<std::size_t>(left)].parent = i;
      ws_.nodes[static_cast<std::size_t>(right)].parent = i;
    }
    ws_.nodes[0].parent = -1;

    for (std::size_t u = 0; u < num_nodes; ++u)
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
    ++ws_.topology_builds;
  }

  ws_.sorted_pos.resize(nv * 3);
  ws_.sorted_eps.resize(nv);
  ws_.sorted_rhs.resize(nv * 3);
  for (std::size_t k = 0; k < nv; ++k)
  {
    const uint32_t src_i = ws_.src_perm[k];
    ws_.sorted_pos[3 * k + 0] = source_positions[3 * src_i + 0];
    ws_.sorted_pos[3 * k + 1] = source_positions[3 * src_i + 1];
    ws_.sorted_pos[3 * k + 2] = source_positions[3 * src_i + 2];
    const float raw_eps = (opts.radius_mode == ElasticRadiusMode::PerVertex)
                              ? source_radii[src_i]
                              : opts.fixed_radius;
    ws_.sorted_eps[k] = std::max(raw_eps, opts.min_radius);
    ws_.sorted_rhs[3 * k + 0] = in_rhs[3 * src_i + 0];
    ws_.sorted_rhs[3 * k + 1] = in_rhs[3 * src_i + 1];
    ws_.sorted_rhs[3 * k + 2] = in_rhs[3 * src_i + 2];
  }

  refit_lbvh_moments(
      nv, num_leaves, B, opts.multipole_order,
      ws_.sorted_pos, ws_.sorted_eps, ws_.sorted_rhs, ws_.nodes);
  ++ws_.moment_refits;
  ++ws_.call_count;

  if (!self_queries)
  {
    ws_.qry_keys.resize(nw);
    ws_.qry_perm.resize(nw);
    for (std::size_t i = 0; i < nw; ++i)
    {
      ws_.qry_keys[i] = encode_morton_63(
          query_positions[3 * i + 0], query_positions[3 * i + 1], query_positions[3 * i + 2],
          bmin, inv_extent);
      ws_.qry_perm[i] = static_cast<uint32_t>(i);
    }
    radix_sort_64(nw, ws_.qry_keys, ws_.qry_perm, ws_.qry_keys_tmp, ws_.qry_perm_tmp);
  }

  const std::span<const uint32_t> q_perm = self_queries ? std::span<const uint32_t>(ws_.src_perm)
                                                        : std::span<const uint32_t>(ws_.qry_perm);
  const ElasticKernelCoeffs coeffs = compute_elastic_kernel_coeffs(opts.nu);
  const float inv_theta = 1.0f / opts.theta;
  const float theta2 = opts.theta * opts.theta;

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
            double ax = 0.0, ay = 0.0, az = 0.0;

            int32_t u = 0;
            while (u >= 0)
            {
              const auto &nd = ws_.nodes[static_cast<std::size_t>(u)];
              if (nd.left < 0)
              {
                eval_leaf_p2p(
                    wx, wy, wz, nd, ws_.sorted_pos, ws_.sorted_eps, ws_.sorted_rhs,
                    coeffs, ax, ay, az);
                u = nd.skip_next;
              }
              else
              {
                const float dx = wx - nd.center[0];
                const float dy = wy - nd.center[1];
                const float dz = wz - nd.center[2];
                const float dist2 = dx * dx + dy * dy + dz * dz;
                const float thresh = nd.radius * inv_theta;
                if (dist2 > thresh * thresh)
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

            float tmin[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
            float tmax[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
            for (std::size_t k = 0; k < q_cnt; ++k)
            {
              const uint32_t qi = q_perm[q_start + k];
              const float wx = query_positions[3 * qi + 0];
              const float wy = query_positions[3 * qi + 1];
              const float wz = query_positions[3 * qi + 2];
              tmin[0] = std::min(tmin[0], wx);
              tmin[1] = std::min(tmin[1], wy);
              tmin[2] = std::min(tmin[2], wz);
              tmax[0] = std::max(tmax[0], wx);
              tmax[1] = std::max(tmax[1], wy);
              tmax[2] = std::max(tmax[2], wz);
            }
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
            std::array<double, kClusterSize * 3> local_acc{};

            int32_t u = 0;
            while (u >= 0)
            {
              const auto &nd = ws_.nodes[static_cast<std::size_t>(u)];
              const float dcx = tc[0] - nd.center[0];
              const float dcy = tc[1] - nd.center[1];
              const float dcz = tc[2] - nd.center[2];
              const float d_center2 = dcx * dcx + dcy * dcy + dcz * dcz;

              if (nd.left >= 0)
              {
                const float mac_sum = (nd.radius + 1.5f * tr) * inv_theta;
                if (d_center2 > mac_sum * mac_sum)
                {
                  eval_m2l_node(tc, nd, coeffs, opts.multipole_order, l0, jmat);
                  u = nd.skip_next;
                  continue;
                }
                const float r2_s = nd.radius * nd.radius;
                if (r2_s < theta2 * point_to_aabb_dist2(nd.center[0], nd.center[1], nd.center[2], tmin, tmax))
                {
                  for (std::size_t k = 0; k < q_cnt; ++k)
                  {
                    const uint32_t qi = q_perm[q_start + k];
                    eval_m2p_node(
                        query_positions[3 * qi + 0], query_positions[3 * qi + 1], query_positions[3 * qi + 2],
                        nd, coeffs, opts.multipole_order,
                        local_acc[3 * k + 0], local_acc[3 * k + 1], local_acc[3 * k + 2]);
                  }
                  u = nd.skip_next;
                  continue;
                }
                u = nd.left;
              }
              else
              {
                for (std::size_t k = 0; k < q_cnt; ++k)
                {
                  const uint32_t qi = q_perm[q_start + k];
                  eval_leaf_p2p(
                      query_positions[3 * qi + 0], query_positions[3 * qi + 1], query_positions[3 * qi + 2],
                      nd, ws_.sorted_pos, ws_.sorted_eps, ws_.sorted_rhs, coeffs,
                      local_acc[3 * k + 0], local_acc[3 * k + 1], local_acc[3 * k + 2]);
                }
                u = nd.skip_next;
              }
            }

            // L2P + combine
            for (std::size_t k = 0; k < q_cnt; ++k)
            {
              const uint32_t qi = q_perm[q_start + k];
              const double dx = static_cast<double>(query_positions[3 * qi + 0] - tc[0]);
              const double dy = static_cast<double>(query_positions[3 * qi + 1] - tc[1]);
              const double dz = static_cast<double>(query_positions[3 * qi + 2] - tc[2]);
              const double fx = local_acc[3 * k + 0] + l0[0] + jmat[0] * dx + jmat[1] * dy + jmat[2] * dz;
              const double fy = local_acc[3 * k + 1] + l0[1] + jmat[3] * dx + jmat[4] * dy + jmat[5] * dz;
              const double fz = local_acc[3 * k + 2] + l0[2] + jmat[6] * dx + jmat[7] * dy + jmat[8] * dz;
              out_lhs[3 * qi + 0] = static_cast<float>(fx);
              out_lhs[3 * qi + 1] = static_cast<float>(fy);
              out_lhs[3 * qi + 2] = static_cast<float>(fz);
            }
          }
        },
        16);
  }

  const std::size_t ws_bytes =
      ws_.src_keys.capacity() * sizeof(uint64_t) +
      ws_.src_keys_tmp.capacity() * sizeof(uint64_t) +
      ws_.src_perm.capacity() * sizeof(uint32_t) +
      ws_.src_perm_tmp.capacity() * sizeof(uint32_t) +
      ws_.sorted_pos.capacity() * sizeof(float) +
      ws_.sorted_eps.capacity() * sizeof(float) +
      ws_.sorted_rhs.capacity() * sizeof(float) +
      ws_.nodes.capacity() * sizeof(Workspace::Node) +
      (self_queries ? 0u : (ws_.qry_keys.capacity() * sizeof(uint64_t) + ws_.qry_perm.capacity() * sizeof(uint32_t)));
  ws_.last_stats = ElasticFilterStats{nv, num_leaves, num_nodes, ws_bytes, ws_.topology_builds, ws_.moment_refits};
  return {};
}

Result<void> ElasticFilter::apply(
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  return apply(positions, positions, in_rhs, out_lhs, opts, source_radii);
}

Result<void> elastic_filter(
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  std::size_t nv = 0, nw = 0;
  std::vector<float> tmp_src, tmp_qry, tmp_rhs, tmp_rad;
  if (auto ok = validate_and_resolve_elastic_inputs(
          source_positions, query_positions, in_rhs, out_lhs, opts, source_radii,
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
    return elastic_filter_brute_cpu(source_positions, query_positions, in_rhs, out_lhs, opts, source_radii);

  ElasticFilter filter;
  return filter.apply(source_positions, query_positions, in_rhs, out_lhs, opts, source_radii);
}

Result<void> elastic_filter(
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  return elastic_filter(positions, positions, in_rhs, out_lhs, opts, source_radii);
}

} // namespace barygrad::cpu
