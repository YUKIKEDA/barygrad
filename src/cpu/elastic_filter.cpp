#include "barygrad/cpu/ops.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

Result<void> elastic_filter(
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  if (auto ok = validate_elastic_filter_options(opts); !ok)
    return ok;
  if ((source_positions.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_positions length must be divisible by 3"});
  if ((query_positions.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "query_positions length must be divisible by 3"});

  const std::size_t nv = source_positions.size() / 3;
  const std::size_t nw = query_positions.size() / 3;
  if (in_rhs.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "in_rhs span too small for source count"});
  if (out_lhs.size() < nw * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_lhs span too small for query count"});

  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    if (source_radii.size() < nv)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_radii span too small for PerVertex mode"});
    for (std::size_t j = 0; j < nv; ++j)
    {
      if (!std::isfinite(source_radii[j]) || source_radii[j] <= 0.0f)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "All source_radii entries must be finite and positive"});
    }
  }

  if (nw == 0)
    return {};
  if (nv == 0)
  {
    std::fill_n(out_lhs.data(), nw * 3, 0.0f);
    return {};
  }

  // Snapshot overlapping inputs so in-place out_lhs == in_rhs works cleanly.
  std::vector<float> tmp_src, tmp_qry, tmp_rhs, tmp_rad;
  if (spans_overlap(out_lhs.data(), nw * 3, in_rhs.data(), nv * 3))
  {
    tmp_rhs.assign(in_rhs.data(), in_rhs.data() + nv * 3);
    in_rhs = tmp_rhs;
  }
  if (spans_overlap(out_lhs.data(), nw * 3, source_positions.data(), nv * 3))
  {
    tmp_src.assign(source_positions.data(), source_positions.data() + nv * 3);
    source_positions = tmp_src;
  }
  if (spans_overlap(out_lhs.data(), nw * 3, query_positions.data(), nw * 3))
  {
    tmp_qry.assign(query_positions.data(), query_positions.data() + nw * 3);
    query_positions = tmp_qry;
  }
  if (opts.radius_mode == ElasticRadiusMode::PerVertex &&
      spans_overlap(out_lhs.data(), nw * 3, source_radii.data(), nv))
  {
    tmp_rad.assign(source_radii.data(), source_radii.data() + nv);
    source_radii = tmp_rad;
  }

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
