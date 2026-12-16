#include "barygrad/d3d12/ops.hpp"

#ifdef _WIN32

#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

[[nodiscard]] Result<void> dispatch_vertex_areas_and_optional_radii_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    DeviceBuffer &out_buf,
    bool convert_to_radii,
    float scale,
    float min_radius)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  auto out_bytes = ::barygrad::detail::checked_mul_size(mesh.num_vertices, sizeof(float), "out_vertex_buffer");
  if (!out_bytes)
    return std::unexpected(out_bytes.error());

  auto b_out = validate_dev_buf(ctx, &out_buf, *out_bytes, "out_vertex_buffer");
  if (!b_out)
    return std::unexpected(b_out.error());

  if (&out_buf == mesh.positions || &out_buf == mesh.indices)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "Output buffer cannot alias mesh positions or indices"});
  }

  if (mesh.num_vertices == 0)
    return {};

  const uint64_t work_units = std::max<uint64_t>(1ULL, mesh.num_triangles) + mesh.num_vertices;
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  if (auto ok = impl->fill_u32(**b_out, mesh.num_vertices, 0u); !ok)
    return ok;

  if (mesh.num_triangles > 0)
  {
    VertexAreasCb cb_areas{
        static_cast<uint32_t>(mesh.num_vertices),
        static_cast<uint32_t>(mesh.num_triangles),
        {0u, 0u}};
    auto *cb = impl->scratch.acquire_cbv(dev, &cb_areas, sizeof(cb_areas));
    if (!cb)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate VertexAreas CBV"});

    transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, **b_out);

    cmd->SetPipelineState(impl->pso(ShaderId::VertexAreas));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_out)->gpu_va());
    cmd->Dispatch(dispatch_groups_1d(mesh.num_triangles), 1, 1);
    uav_barrier(cmd, (*b_out)->resource.Get());
  }

  if (convert_to_radii)
  {
    VertexRadiiCb cb_rad{
        static_cast<uint32_t>(mesh.num_vertices),
        scale,
        min_radius,
        0u};
    auto *cb = impl->scratch.acquire_cbv(dev, &cb_rad, sizeof(cb_rad));
    if (!cb)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate VertexRadiiFromAreas CBV"});

    transition_uav(cmd, **b_out);
    cmd->SetPipelineState(impl->pso(ShaderId::VertexRadiiFromAreas));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_out)->gpu_va());
    cmd->Dispatch(dispatch_groups_1d(mesh.num_vertices), 1, 1);
    uav_barrier(cmd, (*b_out)->resource.Get());
  }

  return end_gpu_op(ctx);
}

} // namespace

Result<void> vertex_areas_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    DeviceBuffer &out_areas)
{
  return dispatch_vertex_areas_and_optional_radii_gpu(ctx, mesh, out_areas, false, 1.0f, 1e-7f);
}

Result<void> vertex_areas(
    Context &ctx,
    const MeshView &mesh,
    std::span<float> out_areas)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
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

  auto d_pos = DeviceBuffer::from_span(ctx, mesh.positions);
  auto d_idx = DeviceBuffer::from_span(ctx, mesh.indices);
  auto d_areas = DeviceBuffer::create(ctx, nv * sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_idx) return std::unexpected(d_idx.error());
  if (!d_areas) return std::unexpected(d_areas.error());

  if (auto ok = vertex_areas_gpu(ctx, GpuMeshView{&(*d_pos), &(*d_idx), nv, nt}, *d_areas); !ok)
    return ok;
  return d_areas->download(ctx, out_areas.subspan(0, nv));
}

Result<void> adaptive_vertex_radii_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    float scale,
    DeviceBuffer &out_radii,
    float min_radius)
{
  if (!std::isfinite(scale) || scale <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "scale must be finite and positive"});
  if (!std::isfinite(min_radius) || min_radius <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "min_radius must be finite and positive"});
  return dispatch_vertex_areas_and_optional_radii_gpu(ctx, mesh, out_radii, true, scale, min_radius);
}

Result<void> adaptive_vertex_radii(
    Context &ctx,
    const MeshView &mesh,
    float scale,
    std::span<float> out_radii,
    float min_radius)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (!std::isfinite(scale) || scale <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "scale must be finite and positive"});
  if (!std::isfinite(min_radius) || min_radius <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "min_radius must be finite and positive"});

  const std::size_t nv = mesh.num_vertices();
  const std::size_t nt = mesh.num_triangles();
  if (out_radii.size() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_radii span too small"});
  if (nv == 0)
    return {};
  if (nt == 0)
  {
    std::fill_n(out_radii.data(), nv, min_radius);
    return {};
  }

  auto d_pos = DeviceBuffer::from_span(ctx, mesh.positions);
  auto d_idx = DeviceBuffer::from_span(ctx, mesh.indices);
  auto d_rad = DeviceBuffer::create(ctx, nv * sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_idx) return std::unexpected(d_idx.error());
  if (!d_rad) return std::unexpected(d_rad.error());

  if (auto ok = adaptive_vertex_radii_gpu(ctx, GpuMeshView{&(*d_pos), &(*d_idx), nv, nt}, scale, *d_rad, min_radius); !ok)
    return ok;
  return d_rad->download(ctx, out_radii.subspan(0, nv));
}

Result<void> elastic_filter_gpu(
    Context &ctx,
    std::size_t num_sources,
    const DeviceBuffer &source_positions,
    std::size_t num_queries,
    const DeviceBuffer &query_positions,
    const DeviceBuffer &in_rhs,
    DeviceBuffer &out_lhs,
    const ElasticFilterOptions &opts,
    const DeviceBuffer *source_radii)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_elastic_filter_options(opts); !ok)
    return ok;
  if (num_sources > ::barygrad::detail::kMaxUint32SafeCount / 3ULL ||
      num_queries > ::barygrad::detail::kMaxUint32SafeCount / 3ULL)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "elastic_filter_gpu source/query count exceeds safe 32-bit limit"});
  }
  if (&out_lhs == &source_positions ||
      &out_lhs == &query_positions ||
      &out_lhs == &in_rhs ||
      (source_radii != nullptr && &out_lhs == source_radii))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "out_lhs cannot alias input buffers in elastic_filter_gpu"});
  }

  auto src_f = ::barygrad::detail::checked_mul_size(num_sources, 3ULL, "source_positions");
  auto qry_f = ::barygrad::detail::checked_mul_size(num_queries, 3ULL, "query_positions");
  if (!src_f) return std::unexpected(src_f.error());
  if (!qry_f) return std::unexpected(qry_f.error());

  auto src_bytes = ::barygrad::detail::checked_mul_size(*src_f, sizeof(float), "source_positions");
  auto qry_bytes = ::barygrad::detail::checked_mul_size(*qry_f, sizeof(float), "query_positions");
  auto rad_bytes = ::barygrad::detail::checked_mul_size(num_sources, sizeof(float), "source_radii");
  if (!src_bytes) return std::unexpected(src_bytes.error());
  if (!qry_bytes) return std::unexpected(qry_bytes.error());
  if (!rad_bytes) return std::unexpected(rad_bytes.error());

  auto b_src = validate_dev_buf(ctx, &source_positions, *src_bytes, "source_positions");
  auto b_qry = validate_dev_buf(ctx, &query_positions, *qry_bytes, "query_positions");
  auto b_rhs = validate_dev_buf(ctx, &in_rhs, *src_bytes, "in_rhs");
  auto b_lhs = validate_dev_buf(ctx, &out_lhs, *qry_bytes, "out_lhs");
  if (!b_src) return std::unexpected(b_src.error());
  if (!b_qry) return std::unexpected(b_qry.error());
  if (!b_rhs) return std::unexpected(b_rhs.error());
  if (!b_lhs) return std::unexpected(b_lhs.error());

  GpuBuffer *b_rad = nullptr;
  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    if (source_radii == nullptr)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "source_radii is required for ElasticRadiusMode::PerVertex"});
    auto r = validate_dev_buf(ctx, source_radii, *rad_bytes, "source_radii");
    if (!r)
      return std::unexpected(r.error());
    b_rad = *r;
  }

  if (num_queries == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();

  if (num_sources == 0)
  {
    if (auto ok = begin_gpu_op(ctx, num_queries); !ok)
      return ok;
    if (auto ok = impl->fill_u32(**b_lhs, static_cast<UINT64>(*qry_f), 0u); !ok)
      return ok;
    return end_gpu_op(ctx);
  }

  const ::barygrad::detail::ElasticKernelCoeffs coeffs =
      ::barygrad::detail::compute_elastic_kernel_coeffs(opts.nu);
  const uint64_t tdr_limit = impl->auto_tdr_work_limit();
  const uint64_t work_per_q = std::max<uint64_t>(1ULL, static_cast<uint64_t>(num_sources) / 16ULL);
  const std::size_t raw_max_q = static_cast<std::size_t>(std::max<uint64_t>(256ULL, tdr_limit / work_per_q));
  const std::size_t max_q_per_op = std::max<std::size_t>(256ULL, (raw_max_q / 256ULL) * 256ULL);

  for (std::size_t q_off = 0; q_off < num_queries;)
  {
    const std::size_t q_len = std::min(max_q_per_op, num_queries - q_off);
    const uint64_t chunk_work = std::max<uint64_t>(1ULL, static_cast<uint64_t>(q_len) * work_per_q);

    if (auto ok = begin_gpu_op(ctx, chunk_work); !ok)
      return ok;

    auto *cmd = impl->cmd_list.Get();
    GpuBuffer *rad_srv = b_rad;
    if (rad_srv == nullptr)
    {
      rad_srv = impl->scratch.acquire_default_uav(dev, 16ULL);
      if (!rad_srv)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch radius dummy buffer"});
    }

    ElasticFilterBruteCb cb_data{};
    cb_data.num_sources = static_cast<uint32_t>(num_sources);
    cb_data.query_offset = static_cast<uint32_t>(q_off);
    cb_data.query_count = static_cast<uint32_t>(q_len);
    cb_data.use_per_vertex_rad = (opts.radius_mode == ElasticRadiusMode::PerVertex) ? 1u : 0u;
    cb_data.fixed_radius = opts.fixed_radius;
    cb_data.min_radius = opts.min_radius;
    cb_data.a_minus_b = coeffs.a_minus_b;
    cb_data.half_a = coeffs.half_a;
    cb_data.b_val = coeffs.b_val;
    cb_data.inv_denom = coeffs.inv_denom;

    auto *cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cb)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticFilterBrute CBV"});

    transition(cmd, **b_src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **b_qry, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **b_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *rad_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, **b_lhs);

    cmd->SetPipelineState(impl->pso(ShaderId::ElasticFilterBrute));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_src)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, (*b_qry)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*b_rhs)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, rad_srv->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_lhs)->gpu_va());

    const std::size_t q_groups = (q_len + 255ULL) / 256ULL;
    const UINT dispatch_x = static_cast<UINT>(std::min<std::size_t>(q_groups, kMaxGroups1D));
    cmd->Dispatch(dispatch_x, 1, 1);
    uav_barrier(cmd, (*b_lhs)->resource.Get());

    if (auto ok = end_gpu_op(ctx); !ok)
      return ok;

    q_off += q_len;
  }

  return {};
}

Result<void> elastic_filter_gpu(
    Context &ctx,
    std::size_t num_vertices,
    const DeviceBuffer &positions,
    const DeviceBuffer &in_rhs,
    DeviceBuffer &out_lhs,
    const ElasticFilterOptions &opts,
    const DeviceBuffer *source_radii)
{
  return elastic_filter_gpu(
      ctx, num_vertices, positions, num_vertices, positions, in_rhs, out_lhs, opts, source_radii);
}

Result<void> elastic_filter(
    Context &ctx,
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_elastic_filter_options(opts); !ok)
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

  auto src_span = source_positions.subspan(0, nv * 3);
  auto qry_span = query_positions.subspan(0, nw * 3);
  auto rhs_span = in_rhs.subspan(0, nv * 3);

  auto d_src = DeviceBuffer::from_span(ctx, src_span);
  auto d_qry = DeviceBuffer::from_span(ctx, qry_span);
  auto d_rhs = DeviceBuffer::from_span(ctx, rhs_span);
  auto d_lhs = DeviceBuffer::create(ctx, nw * 3ULL * sizeof(float));
  if (!d_src) return std::unexpected(d_src.error());
  if (!d_qry) return std::unexpected(d_qry.error());
  if (!d_rhs) return std::unexpected(d_rhs.error());
  if (!d_lhs) return std::unexpected(d_lhs.error());

  DeviceBuffer d_rad;
  const DeviceBuffer *rad_ptr = nullptr;
  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    auto r = DeviceBuffer::from_span(ctx, source_radii.subspan(0, nv));
    if (!r)
      return std::unexpected(r.error());
    d_rad = std::move(*r);
    rad_ptr = &d_rad;
  }

  if (auto ok = elastic_filter_gpu(ctx, nv, *d_src, nw, *d_qry, *d_rhs, *d_lhs, opts, rad_ptr); !ok)
    return ok;

  return d_lhs->download(ctx, out_lhs.subspan(0, nw * 3));
}

Result<void> elastic_filter(
    Context &ctx,
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii)
{
  return elastic_filter(ctx, positions, positions, in_rhs, out_lhs, opts, source_radii);
}

} // namespace barygrad::d3d12

#endif // _WIN32
