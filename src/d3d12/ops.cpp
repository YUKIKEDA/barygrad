#include "barygrad/d3d12/ops.hpp"
#include "barygrad/cpu/ops.hpp"

#ifdef _WIN32

#include "core/math_internal.hpp"
#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

struct alignas(16) RasterDepthCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t cull_mode;
  uint32_t raster_flags;
  float edge_epsilon;
  float min_depth;
  float max_depth;
  float near_w_epsilon;
  float sample_offset_x;
  float sample_offset_y;
  float m11;
  uint32_t max_large_tiles;
  float pad[2];
};
static_assert(sizeof(RasterDepthCb) == 208);

struct alignas(16) RasterGeomCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t raster_flags;
  float clear_depth;
  float near_w_epsilon;
  float m11;
  float sample_offset_x;
  float sample_offset_y;
  float edge_epsilon;
  float pad;
};
static_assert(sizeof(RasterGeomCb) == 192);

struct alignas(16) RasterBwdCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t flags;
  uint32_t raster_flags;
  float sample_offset_x;
  float sample_offset_y;
};
static_assert(sizeof(RasterBwdCb) == 176);

struct alignas(16) InterpFwdCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  float background_value;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t raster_flags;
  uint32_t pad;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
};
static_assert(sizeof(InterpFwdCb) == 112);

struct alignas(16) InterpAaCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t raster_flags;
  uint32_t w_offset;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  float sample_offset_x;
  float sample_offset_y;
  uint32_t pad3[2];
};
static_assert(sizeof(InterpAaCb) == 128);

struct alignas(16) EdgeGradBwdCb
{
  HlslMat4 world_to_pix;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t num_vertices;
  uint32_t num_triangles;
  float sample_offset_x;
  float sample_offset_y;
  uint32_t pad0;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
};
static_assert(sizeof(EdgeGradBwdCb) == 112);

struct alignas(16) TextureFwdCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t tex_w;
  uint32_t tex_h;
  uint32_t num_channels;
  uint32_t filter_mode;
  uint32_t boundary_mode;
  float background_value;
};

struct alignas(16) TextureBwdCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t tex_w;
  uint32_t tex_h;
  uint32_t num_channels;
  uint32_t filter_mode;
  uint32_t boundary_mode;
  uint32_t write_tex;
};

struct alignas(16) LossMseCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  float depth_weight;
  uint32_t accumulate_loss;
  uint32_t pad[3];
};

struct alignas(16) VertexUpdateCb
{
  uint32_t num_floats;
  float learning_rate;
  uint32_t zero_grad;
  float eps;
  float beta1;
  float beta2;
  float inv_bc1;
  float inv_bc2;
};

struct alignas(16) ClipWBwdCb
{
  uint32_t num_vertices;
  uint32_t w_offset;
  uint32_t pad_w[2];
  float w_grad_x;
  float w_grad_y;
  float w_grad_z;
  float pad2;
};
static_assert(sizeof(ClipWBwdCb) == 32);

struct alignas(16) ExtractSilCb
{
  uint32_t num_pixels;
  float foreground_value;
  float background_value;
  uint32_t pad;
};
static_assert(sizeof(ExtractSilCb) == 16);

[[nodiscard]] float effective_z_init(const RasterizeOptions &opts) noexcept
{
  const float default_z = (opts.depth_compare == DepthCompare::Greater)
                              ? -std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::infinity();
  return opts.z_buffer_init.value_or(default_z);
}

[[nodiscard]] Result<Viewport> resolve_single_geom_viewport(const GeometryBuffer &geom)
{
  if (!geom.viewports.empty())
  {
    if (geom.viewports.size() != 1)
    {
      return std::unexpected(Error{
          ErrorCode::DimensionMismatch,
          "GeometryBuffer has multiple viewports; use the multi-camera overload"});
    }
    return geom.viewports[0];
  }
  return Viewport{0, 0, geom.resolution.width, geom.resolution.height};
}

[[nodiscard]] Result<std::vector<HlslMat4>> build_ndc_to_world_list(
    std::span<const Mat4> mvps,
    const RasterizeOptions &opts)
{
  std::vector<HlslMat4> out(mvps.size());
  if (opts.geometry_mode != GeometryMode::RayPlane)
    return out;
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const auto inv = ::barygrad::detail::invert_mat4(mvps[cam]);
    if (!inv.has_value())
    {
      return std::unexpected(Error{
          ErrorCode::InvalidArgument,
          "Singular MVP matrix in GeometryMode::RayPlane"});
    }
    out[cam] = to_hlsl_mat4(*inv);
  }
  return out;
}

[[nodiscard]] Result<void> record_raster_pass1(
    Context::Impl *impl,
    ID3D12GraphicsCommandList *cmd,
    GpuBuffer &pos_buf,
    GpuBuffer &idx_buf,
    GpuBuffer &depth_id_buf,
    std::size_t num_vertices,
    std::size_t num_triangles,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    std::span<const HlslMat4> ndc_to_worlds,
    const RasterizeOptions &opts,
    uint32_t rflags,
    GpuBuffer *prev_depth_id_buf = nullptr,
    std::span<GpuBuffer * const> pre_proj_per_cam = {})
{
  auto *dev = impl->device.Get();
  const UINT64 n_pixels = canvas_res.num_pixels();
  const uint32_t z_init_enc = encode_depth_u32_host(effective_z_init(opts), opts.depth_compare);
  const bool use_proj = (num_triangles >= 64 && num_vertices > 0);
  const bool has_pre_proj = use_proj && (pre_proj_per_cam.size() == mvps.size());
  const uint32_t peel_flag = (prev_depth_id_buf != nullptr) ? kRasterFlagPeelPrevKey : 0u;
  const uint32_t depth_rflags = rflags | (use_proj ? kRasterFlagUseProjVerts : 0u) | peel_flag;
  constexpr uint32_t kMaxLargeTiles = 65535u;
  if (!impl->ensure_large_tile_scratch(kMaxLargeTiles))
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch large_tile buffers"});

  GpuBuffer *d_proj = nullptr;
  std::vector<GpuBuffer *> proj_cbs;
  if (use_proj && !has_pre_proj)
  {
    const UINT64 proj_bytes = static_cast<UINT64>(num_vertices) * 16ULL;
    d_proj = impl->ensure_proj_scratch(proj_bytes);
    if (d_proj == nullptr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch proj_verts buffer"});
    proj_cbs.resize(mvps.size(), nullptr);
  }

  std::vector<GpuBuffer *> depth_cbs(mvps.size(), nullptr);

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    if (use_proj && !has_pre_proj)
    {
      const Viewport &vp = viewports[cam];
      ProjectVertsGeneralCb pcb{};
      pcb.mvp = to_hlsl_mat4(mvps[cam]);
      pcb.res_x = static_cast<uint32_t>(canvas_res.width);
      pcb.res_y = static_cast<uint32_t>(canvas_res.height);
      pcb.num_vertices = static_cast<uint32_t>(num_vertices);
      pcb.raster_flags = rflags;
      pcb.vp_x = static_cast<uint32_t>(vp.x);
      pcb.vp_y = static_cast<uint32_t>(vp.y);
      pcb.vp_w = static_cast<uint32_t>(vp.width);
      pcb.vp_h = static_cast<uint32_t>(vp.height);
      pcb.sample_offset_x = opts.sample_offset_x;
      pcb.sample_offset_y = opts.sample_offset_y;
      pcb.near_w_epsilon = opts.near_w_epsilon;
      pcb.m11 = mvps[cam][11];
      proj_cbs[cam] = impl->scratch.acquire_cbv(dev, &pcb, sizeof(pcb));
      if (!proj_cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ProjectVerticesGeneral CBV"});
    }

    const Viewport &vp = viewports[cam];
    RasterDepthCb depth_cb{};
    depth_cb.mvp = to_hlsl_mat4(mvps[cam]);
    depth_cb.ndc_to_world = ndc_to_worlds[cam];
    depth_cb.res_x = static_cast<uint32_t>(canvas_res.width);
    depth_cb.res_y = static_cast<uint32_t>(canvas_res.height);
    depth_cb.num_vertices = static_cast<uint32_t>(num_vertices);
    depth_cb.num_triangles = static_cast<uint32_t>(num_triangles);
    depth_cb.vp_x = static_cast<uint32_t>(vp.x);
    depth_cb.vp_y = static_cast<uint32_t>(vp.y);
    depth_cb.vp_w = static_cast<uint32_t>(vp.width);
    depth_cb.vp_h = static_cast<uint32_t>(vp.height);
    depth_cb.cull_mode = static_cast<uint32_t>(opts.cull_mode);
    depth_cb.raster_flags = depth_rflags;
    depth_cb.edge_epsilon = opts.edge_epsilon;
    depth_cb.min_depth = opts.min_depth;
    depth_cb.max_depth = opts.max_depth;
    depth_cb.near_w_epsilon = opts.near_w_epsilon;
    depth_cb.sample_offset_x = opts.sample_offset_x;
    depth_cb.sample_offset_y = opts.sample_offset_y;
    depth_cb.m11 = mvps[cam][11];
    depth_cb.max_large_tiles = use_proj ? kMaxLargeTiles : 0u;
    depth_cbs[cam] = impl->scratch.acquire_cbv(dev, &depth_cb, sizeof(depth_cb));
    if (!depth_cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 Pass 1 CBV"});
  }

  if (auto ok = impl->fill_u32(depth_id_buf, n_pixels * 2ULL, 0x00000000u, z_init_enc, true); !ok)
    return ok;

  if (num_triangles == 0 || num_vertices == 0)
    return {};

  transition(cmd, pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (prev_depth_id_buf != nullptr)
    transition(cmd, *prev_depth_id_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, depth_id_buf);

  const ShaderId depth_shader = select_raster_depth_shader(opts);
  if (!use_proj || has_pre_proj)
    cmd->SetPipelineState(impl->pso(depth_shader));

  const D3D12_GPU_VIRTUAL_ADDRESS prev_va =
      (prev_depth_id_buf != nullptr) ? prev_depth_id_buf->gpu_va() : pos_buf.gpu_va();

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    GpuBuffer *cam_proj = has_pre_proj ? pre_proj_per_cam[cam] : d_proj;
    if (use_proj && !has_pre_proj)
    {
      transition_uav(cmd, *d_proj);
      transition_uav(cmd, impl->large_tile_args);
      cmd->SetPipelineState(impl->pso(ShaderId::ProjectVerticesGeneral));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, proj_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl->large_tile_args.gpu_va());
      {
        detail::ScopedGpuTs ts(impl, "ProjectVerticesGeneral");
        cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
      }
      transition(cmd, *d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      uav_barrier(cmd, impl->large_tile_args.resource.Get());
      cmd->SetPipelineState(impl->pso(depth_shader));
    }

    if (use_proj && has_pre_proj)
    {
      static constexpr uint32_t kResetIndirectArgs[4] = {0u, 1u, 1u, 0u};
      auto *up_reset = impl->scratch.acquire_upload(dev, kResetIndirectArgs, sizeof(kResetIndirectArgs));
      if (!up_reset)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate large_tile_args reset buffer"});
      copy_to_default(cmd, impl->large_tile_args, *up_reset, sizeof(kResetIndirectArgs));
    }

    transition_uav(cmd, impl->large_tile_queue);
    transition_uav(cmd, impl->large_tile_args);
    cmd->SetComputeRootConstantBufferView(kRootCbv0, depth_cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, use_proj ? cam_proj->gpu_va() : pos_buf.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, prev_va);
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, depth_id_buf.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl->large_tile_queue.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl->large_tile_args.gpu_va());
    {
      detail::ScopedGpuTs ts(impl, "RasterDepthId");
      cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
    }
    if (use_proj && impl->indirect_dispatch_sig)
    {
      transition(cmd, impl->large_tile_queue, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl->large_tile_args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
      cmd->SetPipelineState(impl->pso(ShaderId::RasterizeLargeTri));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, depth_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, cam_proj->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl->large_tile_queue.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, prev_va);
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, depth_id_buf.gpu_va());
      {
        detail::ScopedGpuTs ts(impl, "RasterizeLargeTri");
        cmd->ExecuteIndirect(
            impl->indirect_dispatch_sig.Get(),
            1,
            impl->large_tile_args.resource.Get(),
            0,
            nullptr,
            0);
      }
      uav_barrier(cmd, depth_id_buf.resource.Get());
      if (cam + 1 < mvps.size() && has_pre_proj)
        cmd->SetPipelineState(impl->pso(depth_shader));
    }
  }
  return {};
}

} // namespace

Result<void> rasterize(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(canvas_res, 1); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  const float bg_depth = opts.effective_background_depth();
  out_geom.resize(canvas_res, bg_depth);
  out_geom.options = opts;
  out_geom.viewports.assign(viewports.begin(), viewports.end());

  const std::size_t nt = mesh.num_triangles();
  if (nt == 0 || mesh.num_vertices() == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 n_pixels = canvas_res.num_pixels();
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const uint32_t rflags = encode_raster_flags(opts);
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_depth_id = impl->scratch.acquire_default_uav(dev, depth_id_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto rb_geom = impl->scratch.acquire_readback(dev, geom_bytes);

  if (!up_pos || !up_idx || !d_pos || !d_idx || !d_depth_id || !d_geom || !rb_geom)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize buffers"});

  std::vector<GpuBuffer *> geom_cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    RasterGeomCb geom_cb{};
    geom_cb.mvp = to_hlsl_mat4(mvps[cam]);
    geom_cb.ndc_to_world = (*ndc_to_worlds)[cam];
    geom_cb.res_x = static_cast<uint32_t>(canvas_res.width);
    geom_cb.res_y = static_cast<uint32_t>(canvas_res.height);
    geom_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
    geom_cb.num_triangles = static_cast<uint32_t>(nt);
    geom_cb.vp_x = static_cast<uint32_t>(vp.x);
    geom_cb.vp_y = static_cast<uint32_t>(vp.y);
    geom_cb.vp_w = static_cast<uint32_t>(vp.width);
    geom_cb.vp_h = static_cast<uint32_t>(vp.height);
    geom_cb.raster_flags = rflags;
    geom_cb.clear_depth = bg_depth;
    geom_cb.near_w_epsilon = opts.near_w_epsilon;
    geom_cb.m11 = mvps[cam][11];
    geom_cb.sample_offset_x = opts.sample_offset_x;
    geom_cb.sample_offset_y = opts.sample_offset_y;
    geom_cb.edge_epsilon = opts.edge_epsilon;
    geom_cbs[cam] = impl->scratch.acquire_cbv(dev, &geom_cb, sizeof(geom_cb));

    if (!geom_cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize CBVs"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  if (!covers_full)
  {
    if (auto ok = impl->fill_geom_bg(*d_geom, n_pixels, bg_depth); !ok)
      return ok;
  }

  // Pass 1 across all disjoint viewports into shared canvas depth_id_buf
  if (auto ok = record_raster_pass1(
          impl, cmd, *d_pos, *d_idx, *d_depth_id,
          mesh.num_vertices(), nt, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags);
      !ok)
  {
    return ok;
  }

  // Pass 2 per viewport into GeometryBuffer
  transition(cmd, *d_depth_id, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_geom);
  cmd->SetPipelineState(impl->pso(select_raster_geom_shader(opts)));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, geom_cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, d_depth_id->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
  }

  copy_to_readback(cmd, *rb_geom, *d_geom, geom_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_geom, out_geom.pixels.data(), geom_bytes);
}

Result<void> rasterize(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, out_geom, opts);
}

Result<void> rasterize_layers(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    std::size_t num_layers,
    std::span<GeometryBuffer> out_layers,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (num_layers == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_layers must be >= 1"});
  if (out_layers.size() != num_layers)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_layers size must equal num_layers"});
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(canvas_res, 1); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  if (num_layers == 1)
    return rasterize(ctx, mesh, mvps, viewports, canvas_res, out_layers[0], opts);

  const float bg_depth = opts.effective_background_depth();
  for (std::size_t k = 0; k < num_layers; ++k)
  {
    out_layers[k].resize(canvas_res, bg_depth);
    out_layers[k].options = opts;
    out_layers[k].viewports.assign(viewports.begin(), viewports.end());
  }

  const std::size_t nt = mesh.num_triangles();
  const std::size_t nv = mesh.num_vertices();
  if (nt == 0 || nv == 0)
    return {};

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t geom_bytes = n_pixels * sizeof(GeometryPixel);

  auto d_pos = DeviceBuffer::from_span(ctx, mesh.positions);
  if (!d_pos)
    return std::unexpected(d_pos.error());
  auto d_idx = DeviceBuffer::from_span(ctx, mesh.indices);
  if (!d_idx)
    return std::unexpected(d_idx.error());

  std::vector<DeviceBuffer> d_layer_bufs;
  d_layer_bufs.reserve(num_layers);
  for (std::size_t k = 0; k < num_layers; ++k)
  {
    auto b = DeviceBuffer::create(ctx, geom_bytes);
    if (!b)
      return std::unexpected(b.error());
    d_layer_bufs.push_back(std::move(*b));
  }

  const GpuMeshView gmesh{&(*d_pos), &(*d_idx), nv, nt};
  if (auto ok = rasterize_layers_gpu(ctx, gmesh, mvps, viewports, canvas_res, num_layers, d_layer_bufs, opts); !ok)
    return ok;

  for (std::size_t k = 0; k < num_layers; ++k)
  {
    if (auto ok = d_layer_bufs[k].download_bytes(ctx, std::as_writable_bytes(std::span<GeometryPixel>(out_layers[k].pixels))); !ok)
      return ok;
  }
  return {};
}

Result<void> rasterize_layers(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    std::size_t num_layers,
    std::span<GeometryBuffer> out_layers,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_layers(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, num_layers, out_layers, opts);
}

Result<void> interpolate(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (!std::isfinite(background_value))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "background_value must be finite"});

  const int C = vtx_attr.num_channels;
  auto elems_res = ::barygrad::detail::validate_resolution_channels(geom.resolution, C);
  if (!elems_res)
    return std::unexpected(elems_res.error());
  if (vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});

  out_image.resize(geom.resolution, C, background_value);
  if (mesh.num_vertices() == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = geom.pixels.size() * sizeof(GeometryPixel);
  const UINT64 attr_bytes = vtx_attr.data.size_bytes();
  const UINT64 out_bytes = out_image.data.size() * sizeof(float);
  const uint32_t rflags = encode_raster_flags(geom.options);
  const bool covers_full = viewports_cover_canvas(viewports, geom.resolution);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_attr = impl->scratch.acquire_upload(dev, vtx_attr.data.data(), attr_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_attr = impl->scratch.acquire_default_uav(dev, attr_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, out_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, out_bytes);

  if (!up_pos || !up_idx || !up_geom || !up_attr || !d_pos || !d_idx || !d_attr || !d_out || !rb_out)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate buffers"});

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpFwdCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_channels = static_cast<uint32_t>(C);
    cb_data.background_value = background_value;
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_attr, *up_attr, attr_bytes);
  if (!covers_full)
  {
    uint32_t bg_u32 = 0;
    std::memcpy(&bg_u32, &background_value, sizeof(float));
    if (auto ok = impl->fill_u32(*d_out, *elems_res, bg_u32); !ok)
      return ok;
  }

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_out);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateFwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_out->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
  }

  copy_to_readback(cmd, *rb_out, *d_out, out_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_out, out_image.data.data(), out_bytes);
}

Result<void> interpolate(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return interpolate(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1), geom, vtx_attr, out_image, background_value);
}

Result<void> texture(
    Context &ctx,
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    ImageBuffer &out_image,
    const TextureOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (!tex.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
  if (auto ok = ::barygrad::detail::validate_resolution_channels(tex.resolution, tex.num_channels); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, (std::numeric_limits<std::size_t>::max)(), false); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(geom.resolution, tex.num_channels); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_texture_options(opts); !ok)
    return ok;
  if (uv_image.resolution.width != geom.resolution.width || uv_image.resolution.height != geom.resolution.height ||
      uv_image.num_channels != 2 || uv_image.data.size() < geom.resolution.num_pixels() * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "UV ImageBuffer must be HxWx2"});

  out_image.resize(geom.resolution, tex.num_channels, opts.background_value);

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 tex_bytes = tex.data.size_bytes();
  const UINT64 uv_bytes = uv_image.data.size() * sizeof(float);
  const UINT64 geom_bytes = geom.pixels.size() * sizeof(GeometryPixel);
  const UINT64 out_bytes = out_image.data.size() * sizeof(float);

  auto up_tex = impl->scratch.acquire_upload(dev, tex.data.data(), tex_bytes);
  auto up_uv = impl->scratch.acquire_upload(dev, uv_image.data.data(), uv_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto d_tex = impl->scratch.acquire_default_uav(dev, tex_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, out_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, out_bytes);

  TextureFwdCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.tex_w = static_cast<uint32_t>(tex.resolution.width);
  cb_data.tex_h = static_cast<uint32_t>(tex.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(tex.num_channels);
  cb_data.filter_mode = static_cast<uint32_t>(opts.filter_mode);
  cb_data.boundary_mode = static_cast<uint32_t>(opts.boundary_mode);
  cb_data.background_value = opts.background_value;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_tex || !up_uv || !up_geom || !d_tex || !d_out || !rb_out || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 texture buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_tex, *up_tex, tex_bytes);

  transition(cmd, *d_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_tex->gpu_va());
  // Bind single-pass uv and geom directly from UPLOAD heap (GENERIC_READ)
  cmd->SetComputeRootShaderResourceView(kRootSrv1, up_uv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_out->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  copy_to_readback(cmd, *rb_out, *d_out, out_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_out, out_image.data.data(), out_bytes);
}

Result<void> antialias(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa,
    AntialiasMode mode)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(geom.resolution, image.num_channels); !ok)
    return std::unexpected(ok.error());
  if (image.resolution.width != geom.resolution.width || image.resolution.height != geom.resolution.height ||
      image.num_channels <= 0 || image.data.size() < geom.resolution.num_pixels() * static_cast<std::size_t>(image.num_channels))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});

  out_aa = image;
  if (mode == AntialiasMode::EdgeGradPassthrough || mesh.num_vertices() == 0 || mesh.num_triangles() == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = geom.pixels.size() * sizeof(GeometryPixel);
  const UINT64 img_bytes = image.data.size() * sizeof(float);
  const uint32_t rflags = encode_raster_flags(geom.options);
  const bool covers_full = viewports_cover_canvas(viewports, geom.resolution);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_img = impl->scratch.acquire_upload(dev, image.data.data(), img_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, img_bytes);

  if (!up_pos || !up_idx || !up_geom || !up_img || !d_pos || !d_idx || !d_out || !rb_out)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias buffers"});

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_channels = static_cast<uint32_t>(image.num_channels);
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = geom.options.sample_offset_x;
    cb_data.sample_offset_y = geom.options.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  if (!covers_full)
    copy_to_default(cmd, *d_out, *up_img, img_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_out);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasFwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, up_img->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_out->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
  }

  copy_to_readback(cmd, *rb_out, *d_out, img_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_out, out_aa.data.data(), img_bytes);
}

Result<void> antialias(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa,
    AntialiasMode mode)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return antialias(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1), geom, image, out_aa, mode);
}

Result<void> rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (dL_d_positions.size() < mesh.positions.size())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  const bool has_uv = !grad_in.dL_d_uv.empty();
  const bool has_depth = !grad_in.dL_d_depth.empty();
  const bool has_w = !grad_in.dL_d_clip_w.empty();
  const std::size_t n_pixels = geom.pixels.size();
  const std::size_t nv = mesh.num_vertices();

  if (has_uv && grad_in.dL_d_uv.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
  if (has_depth && grad_in.dL_d_depth.size() < n_pixels)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});
  if (has_w && grad_in.dL_d_clip_w.size() < mvps.size() * nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, geom.options);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  if (nv == 0 || (!has_uv && !has_depth && !has_w))
    return {};

  // Accumulate dL_d_clip_w directly on host unless RayPlane (which has no clip_w gradient)
  if (has_w && geom.options.geometry_mode != GeometryMode::RayPlane)
  {
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Mat4 &mvp = mvps[cam];
      const std::size_t w_off = cam * nv;
      for (std::size_t vi = 0; vi < nv; ++vi)
      {
        const float gw = grad_in.dL_d_clip_w[w_off + vi];
        if (gw == 0.0f)
          continue;
        dL_d_positions[3 * vi + 0] += gw * mvp[3];
        dL_d_positions[3 * vi + 1] += gw * mvp[7];
        dL_d_positions[3 * vi + 2] += gw * mvp[11];
      }
    }
  }

  if (!has_uv && !has_depth)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 uv_bytes = has_uv ? (n_pixels * 2 * sizeof(float)) : 8;
  const UINT64 depth_bytes = has_depth ? (n_pixels * sizeof(float)) : 4;
  const float dummy_zero[2] = {0.0f, 0.0f};
  const uint32_t rflags = encode_raster_flags(geom.options);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_uv = impl->scratch.acquire_upload(dev, has_uv ? grad_in.dL_d_uv.data() : dummy_zero, uv_bytes);
  auto up_dep = impl->scratch.acquire_upload(dev, has_depth ? grad_in.dL_d_depth.data() : dummy_zero, depth_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_uv = impl->scratch.acquire_default_uav(dev, uv_bytes);
  auto d_dep = impl->scratch.acquire_default_uav(dev, depth_bytes);
  auto d_gpos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto rb_gpos = impl->scratch.acquire_readback(dev, pos_bytes);

  if (!up_pos || !up_idx || !up_geom || !up_uv || !up_dep ||
      !d_pos || !d_idx || !d_geom || !d_uv || !d_dep || !d_gpos || !rb_gpos)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize_backward buffers"});

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    RasterBwdCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.ndc_to_world = (*ndc_to_worlds)[cam];
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_vertices = static_cast<uint32_t>(nv);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.flags = (has_uv ? 1u : 0u) | (has_depth ? 2u : 0u);
    cb_data.raster_flags = rflags;
    cb_data.sample_offset_x = geom.options.sample_offset_x;
    cb_data.sample_offset_y = geom.options.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize_backward CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_uv, *up_uv, uv_bytes);
  copy_to_default(cmd, *d_dep, *up_dep, depth_bytes);
  if (auto ok = impl->fill_u32(*d_gpos, mesh.positions.size(), 0u); !ok)
    return ok;

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_dep, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  auto *dummy_i64 = impl->scratch.acquire_default_uav(dev, 16ULL);
  if (!dummy_i64)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch i64 dummy buffer"});
  transition_uav(cmd, *dummy_i64);
  transition_uav(cmd, *d_gpos);

  cmd->SetPipelineState(impl->pso(ShaderId::RasterizeBwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, d_uv->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dep->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gpos->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, dummy_i64->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    uav_barrier(cmd, d_gpos->resource.Get());
  }

  copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  std::vector<uint32_t> host_u32(mesh.positions.size());
  if (auto ok = readback_copy(*rb_gpos, host_u32.data(), pos_bytes); !ok)
    return ok;
  accumulate_bitcast_u32(host_u32, dL_d_positions);
  return {};
}

Result<void> rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return rasterize_backward(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1), geom, grad_in, dL_d_positions);
}

Result<void> interpolate_backward(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;

  const int C = vtx_attr.num_channels;
  auto elems_res = ::barygrad::detail::validate_resolution_channels(geom.resolution, C);
  if (!elems_res)
    return std::unexpected(elems_res.error());
  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();

  if (vtx_attr.num_vertices() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (dL_d_image.size() < n_pixels * static_cast<std::size_t>(C))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

  const bool write_attr = !dL_d_vtx_attr.data.empty();
  const bool write_uv = !dL_d_uv.empty();
  const bool write_w = !dL_d_clip_w.empty();

  if (write_attr && (dL_d_vtx_attr.num_channels != C || dL_d_vtx_attr.data.size() < nv * static_cast<std::size_t>(C)))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_vtx_attr span mismatch"});
  if (write_uv && dL_d_uv.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
  if (write_w && dL_d_clip_w.size() < mvps.size() * nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});
  if (nv == 0 || (!write_attr && !write_uv && !write_w))
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 attr_bytes = vtx_attr.data.size_bytes();
  const UINT64 gimg_bytes = n_pixels * static_cast<std::size_t>(C) * sizeof(float);
  const UINT64 guv_bytes = n_pixels * 2 * sizeof(float);
  const UINT64 gw_elems = mvps.size() * nv;
  const UINT64 gw_bytes = gw_elems * sizeof(float);
  const uint32_t rflags = encode_raster_flags(geom.options);
  const bool covers_full = viewports_cover_canvas(viewports, geom.resolution);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_attr = impl->scratch.acquire_upload(dev, vtx_attr.data.data(), attr_bytes);
  auto up_gimg = impl->scratch.acquire_upload(dev, dL_d_image.data(), gimg_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_attr = impl->scratch.acquire_default_uav(dev, attr_bytes);
  auto d_gimg = impl->scratch.acquire_default_uav(dev, gimg_bytes);
  auto d_gattr = impl->scratch.acquire_default_uav(dev, write_attr ? attr_bytes : 4);
  auto d_guv = impl->scratch.acquire_default_uav(dev, guv_bytes);
  auto d_gw = impl->scratch.acquire_default_uav(dev, write_w ? gw_bytes : 4);

  auto rb_gattr = write_attr ? impl->scratch.acquire_readback(dev, attr_bytes) : nullptr;
  auto rb_guv = write_uv ? impl->scratch.acquire_readback(dev, guv_bytes) : nullptr;
  auto rb_gw = write_w ? impl->scratch.acquire_readback(dev, gw_bytes) : nullptr;

  if (!up_pos || !up_idx || !up_geom || !up_attr || !up_gimg ||
      (write_attr && !rb_gattr) ||
      (write_uv && !rb_guv) ||
      (write_w && !rb_gw) ||
      !d_pos || !d_idx || !d_geom || !d_attr || !d_gimg || !d_gattr || !d_guv || !d_gw)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate_backward buffers"});

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_channels = static_cast<uint32_t>(C);
    cb_data.flags = (write_attr ? 1u : 0u) | (write_w ? 2u : 0u);
    cb_data.num_vertices = static_cast<uint32_t>(nv);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.raster_flags = rflags;
    cb_data.w_offset = static_cast<uint32_t>(cam * nv);
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = geom.options.sample_offset_x;
    cb_data.sample_offset_y = geom.options.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate_backward CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_attr, *up_attr, attr_bytes);
  copy_to_default(cmd, *d_gimg, *up_gimg, gimg_bytes);
  if (write_attr)
  {
    if (auto ok = impl->fill_u32(*d_gattr, nv * static_cast<std::size_t>(C), 0u); !ok)
      return ok;
  }
  if (write_uv && !covers_full)
  {
    if (auto ok = impl->fill_u32(*d_guv, n_pixels * 2ULL, 0u); !ok)
      return ok;
  }
  if (write_w)
  {
    if (auto ok = impl->fill_u32(*d_gw, gw_elems, 0u); !ok)
      return ok;
  }

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gimg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_gattr);
  transition_uav(cmd, *d_guv);
  transition_uav(cmd, *d_gw);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateBwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, d_gimg->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gattr->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_guv->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_gw->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    if (write_attr)
      uav_barrier(cmd, d_gattr->resource.Get());
    if (write_w)
      uav_barrier(cmd, d_gw->resource.Get());
  }

  if (write_attr)
    copy_to_readback(cmd, *rb_gattr, *d_gattr, attr_bytes);
  if (write_uv)
    copy_to_readback(cmd, *rb_guv, *d_guv, guv_bytes);
  if (write_w)
    copy_to_readback(cmd, *rb_gw, *d_gw, gw_bytes);

  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  if (write_attr)
  {
    std::vector<uint32_t> tmp(nv * static_cast<std::size_t>(C));
    if (auto ok = readback_copy(*rb_gattr, tmp.data(), attr_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_vtx_attr.data);
  }
  if (write_uv)
  {
    std::vector<float> tmp(n_pixels * 2);
    if (auto ok = readback_copy(*rb_guv, tmp.data(), guv_bytes); !ok)
      return ok;
    for (std::size_t i = 0; i < tmp.size(); ++i)
      dL_d_uv[i] += tmp[i];
  }
  if (write_w)
  {
    std::vector<uint32_t> tmp(gw_elems);
    if (auto ok = readback_copy(*rb_gw, tmp.data(), gw_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_clip_w);
  }
  return {};
}

Result<void> interpolate_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return interpolate_backward(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1), geom, vtx_attr, dL_d_image, dL_d_vtx_attr, dL_d_uv, dL_d_clip_w);
}

Result<void> interpolate_rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    std::span<float> dL_d_positions,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<const float> dL_d_depth)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, geom.options);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  const int C = vtx_attr.num_channels;
  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();
  const std::size_t img_elems = n_pixels * static_cast<std::size_t>(C);
  if (C <= 0 || vtx_attr.num_vertices() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (dL_d_image.size() < img_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

  const bool write_pos = !dL_d_positions.empty();
  const bool write_attr = !dL_d_vtx_attr.data.empty();
  const bool has_depth = !dL_d_depth.empty();
  if (write_pos && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (write_attr && (dL_d_vtx_attr.num_channels != C ||
                     dL_d_vtx_attr.data.size() < nv * static_cast<std::size_t>(C)))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_vtx_attr span mismatch"});
  if (has_depth && dL_d_depth.size() < n_pixels)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});

  if (nv == 0 || (!write_pos && !write_attr))
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = geom.pixels.size() * sizeof(GeometryPixel);
  const UINT64 attr_bytes = nv * static_cast<std::size_t>(C) * sizeof(float);
  const UINT64 gimg_bytes = img_elems * sizeof(float);
  const UINT64 dep_bytes = has_depth ? (n_pixels * sizeof(float)) : 4ULL;
  const uint32_t rflags = encode_raster_flags(geom.options);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_attr = impl->scratch.acquire_upload(dev, vtx_attr.data.data(), attr_bytes);
  auto up_gimg = impl->scratch.acquire_upload(dev, dL_d_image.data(), gimg_bytes);
  const float zero_f = 0.0f;
  auto up_dep = impl->scratch.acquire_upload(dev, has_depth ? dL_d_depth.data() : &zero_f, dep_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_attr = impl->scratch.acquire_default_uav(dev, attr_bytes);
  auto d_gpos = impl->scratch.acquire_default_uav(dev, write_pos ? pos_bytes : 4ULL);
  auto d_gattr = impl->scratch.acquire_default_uav(dev, write_attr ? attr_bytes : 4ULL);
  auto rb_gpos = write_pos ? impl->scratch.acquire_readback(dev, pos_bytes) : nullptr;
  auto rb_gattr = write_attr ? impl->scratch.acquire_readback(dev, attr_bytes) : nullptr;
  if (!up_pos || !up_idx || !up_geom || !up_attr || !up_gimg || !up_dep ||
      !d_pos || !d_idx || !d_attr || !d_gpos || !d_gattr ||
      (write_pos && !rb_gpos) || (write_attr && !rb_gattr))
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate_rasterize_backward buffers"});

  uint64_t total_vp_pixels = 0;
  for (const auto &vp : viewports)
    total_vp_pixels += static_cast<uint64_t>(std::max(0, vp.width)) * static_cast<uint64_t>(std::max(0, vp.height));
  const bool use_proj_clip =
      (rflags & kRasterFlagRayPlane) == 0u &&
      mesh.num_triangles() >= 64 &&
      nv > 0 &&
      nv <= total_vp_pixels * 2ULL;

  GpuBuffer *d_clip_proj = nullptr;
  std::vector<GpuBuffer *> clip_cbs;
  if (use_proj_clip)
  {
    d_clip_proj = impl->ensure_proj_scratch(static_cast<UINT64>(nv) * 16ULL);
    if (!d_clip_proj)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 ProjectClipVertices scratch"});
    clip_cbs.resize(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      ProjectClipVertsCb pcb{to_hlsl_mat4(mvps[cam]), static_cast<uint32_t>(nv), {0u, 0u, 0u}};
      clip_cbs[cam] = impl->scratch.acquire_cbv(dev, &pcb, sizeof(pcb));
      if (!clip_cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 ProjectClipVertices CBV"});
    }
  }

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpRastBwdCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.ndc_to_world = (*ndc_to_worlds)[cam];
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_channels = static_cast<uint32_t>(C);
    cb_data.flags = (write_pos ? 1u : 0u) | (write_attr ? 2u : 0u) | (has_depth ? 4u : 0u) | (use_proj_clip ? 16u : 0u);
    cb_data.num_vertices = static_cast<uint32_t>(nv);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.raster_flags = rflags;
    cb_data.sample_offset_x = geom.options.sample_offset_x;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_y = geom.options.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate_rasterize_backward CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_attr, *up_attr, attr_bytes);
  if (write_pos)
  {
    if (auto ok = impl->fill_u32(*d_gpos, nv * 3ULL, 0u); !ok)
      return ok;
  }
  if (write_attr)
  {
    if (auto ok = impl->fill_u32(*d_gattr, nv * static_cast<std::size_t>(C), 0u); !ok)
      return ok;
  }

  if (auto ok = impl->prepare_grad_accum(
          write_pos ? (nv * 3ULL) : 0ULL,
          write_attr ? (nv * static_cast<std::size_t>(C)) : 0ULL);
      !ok)
    return ok;

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_gpos);
  transition_uav(cmd, *d_gattr);

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    if (use_proj_clip)
    {
      transition_uav(cmd, *d_clip_proj);
      cmd->SetPipelineState(impl->pso(ShaderId::ProjectClipVertices));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, clip_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_clip_proj->gpu_va());
      cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);
      transition(cmd, *d_clip_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    const Viewport &vp = viewports[cam];
    cmd->SetPipelineState(impl->pso(ShaderId::InterpolateRasterizeBwd));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, use_proj_clip ? d_clip_proj->gpu_va() : d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, up_gimg->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv5, up_dep->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gpos->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_gattr->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl->grad_accum_0.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav3, impl->grad_accum_1.gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    if (cam + 1 < mvps.size())
      uav_barrier(cmd, nullptr);
  }

  if (auto ok = impl->record_resolve_grad_i64(
          *d_gpos,
          *d_gattr,
          write_pos ? static_cast<uint32_t>(nv * 3ULL) : 0u,
          write_attr ? static_cast<uint32_t>(nv * static_cast<std::size_t>(C)) : 0u);
      !ok)
    return ok;

  if (write_pos)
    copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);
  if (write_attr)
    copy_to_readback(cmd, *rb_gattr, *d_gattr, attr_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  if (write_pos)
  {
    std::vector<uint32_t> tmp(nv * 3ULL);
    if (auto ok = readback_copy(*rb_gpos, tmp.data(), pos_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_positions);
  }
  if (write_attr)
  {
    std::vector<uint32_t> tmp(nv * static_cast<std::size_t>(C));
    if (auto ok = readback_copy(*rb_gattr, tmp.data(), attr_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_vtx_attr.data);
  }
  return {};
}

Result<void> interpolate_rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    std::span<float> dL_d_positions,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<const float> dL_d_depth)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return interpolate_rasterize_backward(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1),
      geom, vtx_attr, dL_d_image, dL_d_positions, dL_d_vtx_attr, dL_d_depth);
}

Result<void> texture_backward(
    Context &ctx,
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    std::span<const float> dL_d_image,
    TextureGradView dL_d_tex,
    std::span<float> dL_d_uv_image,
    const TextureOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (!tex.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
  if (auto ok = ::barygrad::detail::validate_resolution_channels(tex.resolution, tex.num_channels); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, (std::numeric_limits<std::size_t>::max)(), false); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(geom.resolution, tex.num_channels); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_texture_options(opts); !ok)
    return ok;
  if (uv_image.resolution.width != geom.resolution.width || uv_image.resolution.height != geom.resolution.height ||
      uv_image.num_channels != 2 || uv_image.data.size() < geom.resolution.num_pixels() * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "UV ImageBuffer must be HxWx2"});

  const std::size_t n_pixels = geom.pixels.size();
  const std::size_t C = static_cast<std::size_t>(tex.num_channels);
  if (dL_d_image.size() < n_pixels * C)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

  const bool write_tex = !dL_d_tex.data.empty();
  const bool write_uv = !dL_d_uv_image.empty();
  if (write_tex && (dL_d_tex.resolution.width != tex.resolution.width || dL_d_tex.resolution.height != tex.resolution.height ||
                    dL_d_tex.num_channels != tex.num_channels || dL_d_tex.data.size() < tex.data.size()))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_tex shape mismatch"});
  if (write_uv && dL_d_uv_image.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv_image span too small"});

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 tex_bytes = tex.data.size_bytes();
  const UINT64 uv_bytes = n_pixels * 2 * sizeof(float);
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 gimg_bytes = n_pixels * C * sizeof(float);

  auto up_tex = impl->scratch.acquire_upload(dev, tex.data.data(), tex_bytes);
  auto up_uv = impl->scratch.acquire_upload(dev, uv_image.data.data(), uv_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_gimg = impl->scratch.acquire_upload(dev, dL_d_image.data(), gimg_bytes);

  auto d_tex = impl->scratch.acquire_default_uav(dev, tex_bytes);
  auto d_uv = impl->scratch.acquire_default_uav(dev, uv_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_gimg = impl->scratch.acquire_default_uav(dev, gimg_bytes);
  auto d_gtex = impl->scratch.acquire_default_uav(dev, tex_bytes);
  auto d_guv = impl->scratch.acquire_default_uav(dev, uv_bytes);
  auto rb_gtex = impl->scratch.acquire_readback(dev, tex_bytes);
  auto rb_guv = impl->scratch.acquire_readback(dev, uv_bytes);

  TextureBwdCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.tex_w = static_cast<uint32_t>(tex.resolution.width);
  cb_data.tex_h = static_cast<uint32_t>(tex.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(tex.num_channels);
  cb_data.filter_mode = static_cast<uint32_t>(opts.filter_mode);
  cb_data.boundary_mode = static_cast<uint32_t>(opts.boundary_mode);
  cb_data.write_tex = write_tex ? 1u : 0u;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_tex || !up_uv || !up_geom || !up_gimg ||
      !d_tex || !d_uv || !d_geom || !d_gimg || !d_gtex || !d_guv || !rb_gtex || !rb_guv || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 texture_backward buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_tex, *up_tex, tex_bytes);
  copy_to_default(cmd, *d_uv, *up_uv, uv_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_gimg, *up_gimg, gimg_bytes);
  if (auto ok = impl->fill_u32(*d_gtex, tex.data.size(), 0u); !ok)
    return ok;
  if (auto ok = impl->fill_u32(*d_guv, n_pixels * 2ULL, 0u); !ok)
    return ok;
  if (auto ok = impl->prepare_grad_accum(write_tex ? tex.data.size() : 1ULL, 0ULL); !ok)
    return ok;

  transition(cmd, *d_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gimg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_gtex);
  transition_uav(cmd, *d_guv);
  transition_uav(cmd, impl->grad_accum_0);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_tex->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_uv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_gimg->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gtex->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_guv->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl->grad_accum_0.gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  if (write_tex)
  {
    impl->grad_accum_dirty = true;
    if (auto ok = impl->record_resolve_grad_i64(
            *d_gtex,
            *d_gtex,
            static_cast<uint32_t>(tex.data.size()),
            0u);
        !ok)
      return ok;
    copy_to_readback(cmd, *rb_gtex, *d_gtex, tex_bytes);
  }
  else
  {
    impl->grad_accum_dirty = false;
  }
  if (write_uv)
    copy_to_readback(cmd, *rb_guv, *d_guv, uv_bytes);

  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  if (write_tex)
  {
    std::vector<uint32_t> tmp(tex.data.size());
    if (auto ok = readback_copy(*rb_gtex, tmp.data(), tex_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_tex.data);
  }
  if (write_uv)
  {
    std::vector<float> tmp(n_pixels * 2);
    if (auto ok = readback_copy(*rb_guv, tmp.data(), uv_bytes); !ok)
      return ok;
    for (std::size_t i = 0; i < tmp.size(); ++i)
      dL_d_uv_image[i] += tmp[i];
  }
  return {};
}

Result<void> antialias_backward(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions,
    AntialiasMode mode)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(geom.resolution, image.num_channels); !ok)
    return std::unexpected(ok.error());

  const std::size_t n_pixels = geom.pixels.size();
  const int C = image.num_channels;
  const std::size_t img_elems = n_pixels * static_cast<std::size_t>(C);

  if (C <= 0 || image.data.size() < img_elems || dL_d_aa.size() < img_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "Image/dL_d_aa size mismatch"});
  const bool write_img = !dL_d_image.empty();
  const bool write_pos = !dL_d_positions.empty();
  if (write_img && dL_d_image.size() < img_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});
  if (write_pos && dL_d_positions.size() < mesh.positions.size())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  if (mesh.num_vertices() == 0 || mesh.num_triangles() == 0 || (!write_img && !write_pos))
  {
    if (write_img)
      std::copy(dL_d_aa.begin(), dL_d_aa.begin() + static_cast<std::ptrdiff_t>(img_elems), dL_d_image.begin());
    return {};
  }

  if (mode == AntialiasMode::EdgeGradPassthrough)
  {
    if (write_img)
      std::copy(dL_d_aa.begin(), dL_d_aa.begin() + static_cast<std::ptrdiff_t>(img_elems), dL_d_image.begin());
    if (!write_pos)
      return {};

    auto *impl = ctx.impl();
    auto *dev = impl->device.Get();
    impl->scratch.reset_cursors();
    const UINT64 pos_bytes = mesh.positions.size_bytes();
    const UINT64 idx_bytes = mesh.indices.size_bytes();
    const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
    const UINT64 img_bytes = img_elems * sizeof(float);

    auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
    auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
    auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
    auto up_img = impl->scratch.acquire_upload(dev, image.data.data(), img_bytes);
    auto up_gaa = impl->scratch.acquire_upload(dev, dL_d_aa.data(), img_bytes);

    auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
    auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
    auto d_gpos = impl->scratch.acquire_default_uav(dev, pos_bytes);
    auto rb_gpos = impl->scratch.acquire_readback(dev, pos_bytes);

    if (!up_pos || !up_idx || !up_geom || !up_img || !up_gaa || !d_pos || !d_idx || !d_gpos || !rb_gpos)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 edgegrad_backward buffers"});

    std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      EdgeGradBwdCb cb_data{};
      cb_data.world_to_pix = to_hlsl_mat4(::barygrad::detail::build_world_to_local_pix(mvps[cam], vp, geom.options));
      cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
      cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
      cb_data.num_channels = static_cast<uint32_t>(C);
      cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
      cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
      cb_data.sample_offset_x = geom.options.sample_offset_x;
      cb_data.sample_offset_y = geom.options.sample_offset_y;
      cb_data.vp_x = static_cast<uint32_t>(vp.x);
      cb_data.vp_y = static_cast<uint32_t>(vp.y);
      cb_data.vp_w = static_cast<uint32_t>(vp.width);
      cb_data.vp_h = static_cast<uint32_t>(vp.height);
      cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
      if (!cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 EdgeGradBwd CBV"});
    }

    if (auto ok = impl->begin_commands(); !ok)
      return ok;
    auto *cmd = impl->cmd_list.Get();

    copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
    copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
    if (auto ok = impl->fill_u32(*d_gpos, mesh.positions.size(), 0u); !ok)
      return ok;

    transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *d_gpos);

    cmd->SetPipelineState(impl->pso(ShaderId::EdgeGradBwd));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, up_img->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, up_gaa->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gpos->gpu_va());
      cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
      uav_barrier(cmd, d_gpos->resource.Get());
    }

    copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);
    if (auto ok = impl->submit_and_wait(); !ok)
      return ok;

    std::vector<uint32_t> tmp(mesh.positions.size());
    if (auto ok = readback_copy(*rb_gpos, tmp.data(), pos_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_positions);
    return {};
  }

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 img_bytes = img_elems * sizeof(float);
  const uint32_t rflags = encode_raster_flags(geom.options);
  const bool covers_full = viewports_cover_canvas(viewports, geom.resolution);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_img = impl->scratch.acquire_upload(dev, image.data.data(), img_bytes);
  auto up_gaa = impl->scratch.acquire_upload(dev, dL_d_aa.data(), img_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_gimg = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto d_gpos = impl->scratch.acquire_default_uav(dev, pos_bytes);

  auto rb_gimg = write_img ? impl->scratch.acquire_readback(dev, img_bytes) : nullptr;
  auto rb_gpos = write_pos ? impl->scratch.acquire_readback(dev, pos_bytes) : nullptr;

  if (!up_pos || !up_idx || !up_geom || !up_img || !up_gaa ||
      !d_pos || !d_idx || !d_gimg || !d_gpos ||
      (write_img && !rb_gimg) || (write_pos && !rb_gpos))
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias_backward buffers"});

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
    cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
    cb_data.num_channels = static_cast<uint32_t>(C);
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = geom.options.sample_offset_x;
    cb_data.sample_offset_y = geom.options.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias_backward CBV"});
  }

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  if (!covers_full)
    copy_to_default(cmd, *d_gimg, *up_gaa, img_bytes);
  if (auto ok = impl->fill_u32(*d_gpos, mesh.positions.size(), 0u); !ok)
    return ok;

  auto *dummy_i64 = impl->scratch.acquire_default_uav(dev, 16ULL);
  if (!dummy_i64)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch i64 dummy buffer"});
  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_gimg);
  transition_uav(cmd, *d_gpos);
  transition_uav(cmd, *dummy_i64);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasBwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, up_geom->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, up_img->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, up_gaa->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gimg->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_gpos->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, dummy_i64->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    uav_barrier(cmd, d_gpos->resource.Get());
  }

  if (write_img)
    copy_to_readback(cmd, *rb_gimg, *d_gimg, img_bytes);
  if (write_pos)
    copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);

  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  if (write_img)
  {
    std::vector<float> tmp(img_elems);
    if (auto ok = readback_copy(*rb_gimg, tmp.data(), img_bytes); !ok)
      return ok;
    std::copy(tmp.begin(), tmp.end(), dL_d_image.begin());
  }
  if (write_pos)
  {
    std::vector<uint32_t> tmp(mesh.positions.size());
    if (auto ok = readback_copy(*rb_gpos, tmp.data(), pos_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_positions);
  }
  return {};
}

Result<void> antialias_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions,
    AntialiasMode mode)
{
  auto vp = resolve_single_geom_viewport(geom);
  if (!vp)
    return std::unexpected(vp.error());
  return antialias_backward(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&(*vp), 1), geom, image, dL_d_aa, dL_d_image, dL_d_positions, mode);
}

namespace
{

[[nodiscard]] Result<void> pix2scalar_host_impl(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const RasterizeOptions &opts,
    uint32_t extract_mode,
    void *dst_host_bytes)
{
  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();

  const std::size_t nt = mesh.num_triangles();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 n_pixels = canvas_res.num_pixels();
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 out_bytes = n_pixels * sizeof(uint32_t);
  const uint32_t rflags = encode_raster_flags(opts);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_depth_id = impl->scratch.acquire_default_uav(dev, depth_id_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, out_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, out_bytes);
  if (!up_pos || !up_idx || !d_pos || !d_idx || !d_depth_id || !d_out || !rb_out)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 pix2scalar buffers"});

  ExtractGeomChannelCb cb_ext{
      static_cast<uint32_t>(n_pixels),
      extract_mode,
      static_cast<uint32_t>(nt),
      rflags,
      opts.effective_background_depth(),
      {0u, 0u, 0u}};
  auto ext_cbv = impl->scratch.acquire_cbv(dev, &cb_ext, sizeof(cb_ext));
  if (!ext_cbv)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ExtractGeomChannel CBV"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  if (auto ok = record_raster_pass1(
          impl, cmd, *d_pos, *d_idx, *d_depth_id,
          mesh.num_vertices(), nt, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags);
      !ok)
  {
    return ok;
  }

  transition(cmd, *d_depth_id, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_out);
  cmd->SetPipelineState(impl->pso(ShaderId::ExtractGeomChannel));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, ext_cbv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_depth_id->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_depth_id->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_out->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_out->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
  uav_barrier(cmd, d_out->resource.Get());

  copy_to_readback(cmd, *rb_out, *d_out, out_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;
  return readback_copy(*rb_out, dst_host_bytes, out_bytes);
}

[[nodiscard]] Result<void> pix2scalar_gpu_impl(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_buf,
    DeviceBuffer *out_buf2,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts,
    uint32_t extract_mode,
    std::string_view out_name,
    std::string_view out2_name = "")
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  const std::size_t depth_id_bytes = n_pixels * sizeof(uint64_t);
  auto out_res = validate_dev_buf(ctx, &out_buf, n_pixels * sizeof(uint32_t), out_name);
  if (!out_res)
    return std::unexpected(out_res.error());
  GpuBuffer *dst_buf = *out_res;

  GpuBuffer *dst_buf2 = dst_buf;
  if (out_buf2 != nullptr)
  {
    auto out2_res = validate_dev_buf(ctx, out_buf2, n_pixels * sizeof(uint32_t), out2_name);
    if (!out2_res)
      return std::unexpected(out2_res.error());
    dst_buf2 = *out2_res;
  }

  GpuBuffer *depth_id_buf = nullptr;
  if (scratch_depth_id != nullptr)
  {
    auto di_res = validate_dev_buf(ctx, scratch_depth_id, depth_id_bytes, "scratch_depth_id");
    if (!di_res)
      return std::unexpected(di_res.error());
    depth_id_buf = *di_res;
  }

  const uint64_t work_units =
      static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_triangles) +
      static_cast<uint64_t>(n_pixels) * 2ULL;
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  if (depth_id_buf == nullptr)
  {
    depth_id_buf = impl->scratch.acquire_default_uav(dev, depth_id_bytes);
    if (depth_id_buf == nullptr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch depth_id buffer"});
  }

  const uint32_t rflags = encode_raster_flags(opts);
  ExtractGeomChannelCb cb_ext{
      static_cast<uint32_t>(n_pixels),
      extract_mode,
      static_cast<uint32_t>(mesh.num_triangles),
      rflags,
      opts.effective_background_depth(),
      {0u, 0u, 0u}};
  auto ext_cbv = impl->scratch.acquire_cbv(dev, &cb_ext, sizeof(cb_ext));
  if (!ext_cbv)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ExtractGeomChannel CBV"});

  if (auto ok = record_raster_pass1(
          impl, cmd, *pos_buf, *idx_buf, *depth_id_buf,
          mesh.num_vertices, mesh.num_triangles, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags);
      !ok)
  {
    return ok;
  }

  transition(cmd, *depth_id_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *dst_buf);
  if (out_buf2 != nullptr && dst_buf2 != dst_buf)
    transition_uav(cmd, *dst_buf2);
  cmd->SetPipelineState(impl->pso(ShaderId::ExtractGeomChannel));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, ext_cbv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, depth_id_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, depth_id_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, dst_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, dst_buf2->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
  uav_barrier(cmd, dst_buf->resource.Get());
  if (out_buf2 != nullptr && dst_buf2 != dst_buf)
    uav_barrier(cmd, dst_buf2->resource.Get());

  return end_gpu_op(ctx);
}

} // namespace

Result<void> pix2tri(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return pix2tri(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, out_tri_id, opts);
}

Result<void> pix2tri(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(canvas_res, 1); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  out_tri_id.resize(canvas_res, 0u);
  if (mesh.num_triangles() == 0 || mesh.num_vertices() == 0)
    return {};
  return pix2scalar_host_impl(ctx, mesh, mvps, viewports, canvas_res, opts, 4u, out_tri_id.data.data());
}

Result<void> pix2depth(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return pix2depth(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, out_depth, opts);
}

Result<void> pix2depth(
    Context &ctx,
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_resolution_channels(canvas_res, 1); !ok)
    return std::unexpected(ok.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  out_depth.resize(canvas_res, opts.effective_background_depth());
  if (mesh.num_triangles() == 0 || mesh.num_vertices() == 0)
    return {};
  return pix2scalar_host_impl(ctx, mesh, mvps, viewports, canvas_res, opts, 3u, out_depth.data.data());
}

Result<void> extract_tri_id(const GeometryBuffer &geom, ScalarBuffer<uint32_t> &out_tri_id)
{
  return cpu::extract_tri_id(geom, out_tri_id);
}

Result<void> extract_depth(const GeometryBuffer &geom, ScalarBuffer<float> &out_depth)
{
  return cpu::extract_depth(geom, out_depth);
}

Result<void> extract_silhouette(
    const GeometryBuffer &geom,
    ImageBuffer &out_silhouette,
    float foreground_value,
    float background_value)
{
  return cpu::extract_silhouette(geom, out_silhouette, foreground_value, background_value);
}

Result<void> extract_silhouette(const GeometryBuffer &geom, ScalarBuffer<float> &out_silhouette)
{
  ImageBuffer img;
  if (auto ok = cpu::extract_silhouette(geom, img, 1.0f, 0.0f); !ok)
    return ok;
  out_silhouette.resolution = geom.resolution;
  out_silhouette.data = std::move(img.data);
  return {};
}

// ── 4. GPU 常駐・バッチ対応 API ──────────────────────────────────────────────

Result<void> rasterize_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_geom,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  const std::size_t geom_bytes = n_pixels * sizeof(GeometryPixel);
  const std::size_t depth_id_bytes = n_pixels * sizeof(uint64_t);
  const uint32_t rflags = encode_raster_flags(opts);
  const float bg_depth = opts.effective_background_depth();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  auto geom_buf_res = validate_dev_buf(ctx, &out_geom, geom_bytes, "out_geom");
  if (!geom_buf_res)
    return std::unexpected(geom_buf_res.error());
  GpuBuffer *geom_buf = *geom_buf_res;

  GpuBuffer *depth_id_buf = nullptr;
  if (scratch_depth_id != nullptr)
  {
    auto di_res = validate_dev_buf(ctx, scratch_depth_id, depth_id_bytes, "scratch_depth_id");
    if (!di_res)
      return std::unexpected(di_res.error());
    depth_id_buf = *di_res;
  }

  const uint64_t work_units =
      static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_triangles) +
      static_cast<uint64_t>(n_pixels) * 2ULL;
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  if (depth_id_buf == nullptr)
  {
    depth_id_buf = impl->scratch.acquire_default_uav(dev, depth_id_bytes);
    if (depth_id_buf == nullptr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch depth_id buffer"});
  }

  std::vector<GpuBuffer *> geom_cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    RasterGeomCb geom_cb{};
    geom_cb.mvp = to_hlsl_mat4(mvps[cam]);
    geom_cb.ndc_to_world = (*ndc_to_worlds)[cam];
    geom_cb.res_x = static_cast<uint32_t>(canvas_res.width);
    geom_cb.res_y = static_cast<uint32_t>(canvas_res.height);
    geom_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
    geom_cb.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    geom_cb.vp_x = static_cast<uint32_t>(vp.x);
    geom_cb.vp_y = static_cast<uint32_t>(vp.y);
    geom_cb.vp_w = static_cast<uint32_t>(vp.width);
    geom_cb.vp_h = static_cast<uint32_t>(vp.height);
    geom_cb.raster_flags = rflags;
    geom_cb.clear_depth = bg_depth;
    geom_cb.near_w_epsilon = opts.near_w_epsilon;
    geom_cb.m11 = mvps[cam][11];
    geom_cb.sample_offset_x = opts.sample_offset_x;
    geom_cb.sample_offset_y = opts.sample_offset_y;
    geom_cb.edge_epsilon = opts.edge_epsilon;
    geom_cbs[cam] = impl->scratch.acquire_cbv(dev, &geom_cb, sizeof(geom_cb));

    if (!geom_cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate rasterize_gpu CBVs"});
  }

  if (!covers_full || mesh.num_triangles == 0 || mesh.num_vertices == 0)
  {
    if (auto ok = impl->fill_geom_bg(*geom_buf, static_cast<UINT64>(n_pixels), bg_depth); !ok)
      return ok;
  }

  if (auto ok = record_raster_pass1(
          impl, cmd, *pos_buf, *idx_buf, *depth_id_buf,
          mesh.num_vertices, mesh.num_triangles, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags);
      !ok)
  {
    return ok;
  }

  if (mesh.num_triangles > 0 && mesh.num_vertices > 0)
  {
    transition(cmd, *depth_id_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *geom_buf);
    cmd->SetPipelineState(impl->pso(select_raster_geom_shader(opts)));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      cmd->SetComputeRootConstantBufferView(kRootCbv0, geom_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, depth_id_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, geom_buf->gpu_va());
      cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    }
  }

  return end_gpu_op(ctx);
}

Result<void> rasterize_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_geom,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, out_geom, scratch_depth_id, opts);
}

Result<void> rasterize_depth_id_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_depth_id,
    const RasterizeOptions &opts,
    const DeviceBuffer *prev_depth_id)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  auto di_res = validate_dev_buf(ctx, &out_depth_id, n_pixels * sizeof(uint64_t), "out_depth_id");
  if (!di_res)
    return std::unexpected(di_res.error());
  GpuBuffer *depth_id_buf = *di_res;

  GpuBuffer *prev_di_buf = nullptr;
  if (prev_depth_id != nullptr)
  {
    if (prev_depth_id == &out_depth_id)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "prev_depth_id cannot alias out_depth_id"});
    auto pdi_res = validate_dev_buf(ctx, prev_depth_id, n_pixels * sizeof(uint64_t), "prev_depth_id");
    if (!pdi_res)
      return std::unexpected(pdi_res.error());
    prev_di_buf = *pdi_res;
  }

  const uint64_t work_units =
      static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_triangles) +
      static_cast<uint64_t>(n_pixels);
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *cmd = impl->cmd_list.Get();
  const uint32_t rflags = encode_raster_flags(opts);

  if (auto ok = record_raster_pass1(
          impl, cmd, *pos_buf, *idx_buf, *depth_id_buf,
          mesh.num_vertices, mesh.num_triangles, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags, prev_di_buf);
      !ok)
  {
    return ok;
  }
  uav_barrier(cmd, depth_id_buf->resource.Get());
  return end_gpu_op(ctx);
}

Result<void> rasterize_depth_id_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_depth_id,
    const RasterizeOptions &opts,
    const DeviceBuffer *prev_depth_id)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_depth_id_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, out_depth_id, opts, prev_depth_id);
}

Result<void> rasterize_peel_layer_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_geom,
    DeviceBuffer &out_depth_id,
    const DeviceBuffer *prev_depth_id,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  const std::size_t geom_bytes = n_pixels * sizeof(GeometryPixel);
  const std::size_t depth_id_bytes = n_pixels * sizeof(uint64_t);

  auto geom_buf_res = validate_dev_buf(ctx, &out_geom, geom_bytes, "out_geom");
  if (!geom_buf_res)
    return std::unexpected(geom_buf_res.error());
  GpuBuffer *geom_buf = *geom_buf_res;

  auto di_res = validate_dev_buf(ctx, &out_depth_id, depth_id_bytes, "out_depth_id");
  if (!di_res)
    return std::unexpected(di_res.error());
  GpuBuffer *depth_id_buf = *di_res;

  GpuBuffer *prev_di_buf = nullptr;
  if (prev_depth_id != nullptr)
  {
    if (prev_depth_id == &out_depth_id)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "prev_depth_id cannot alias out_depth_id"});
    auto pdi_res = validate_dev_buf(ctx, prev_depth_id, depth_id_bytes, "prev_depth_id");
    if (!pdi_res)
      return std::unexpected(pdi_res.error());
    prev_di_buf = *pdi_res;
  }

  const uint64_t work_units =
      static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_triangles) +
      static_cast<uint64_t>(n_pixels) * 2ULL;
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const uint32_t rflags = encode_raster_flags(opts);
  const float bg_depth = opts.effective_background_depth();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  std::vector<GpuBuffer *> geom_cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    RasterGeomCb geom_cb{};
    geom_cb.mvp = to_hlsl_mat4(mvps[cam]);
    geom_cb.ndc_to_world = (*ndc_to_worlds)[cam];
    geom_cb.res_x = static_cast<uint32_t>(canvas_res.width);
    geom_cb.res_y = static_cast<uint32_t>(canvas_res.height);
    geom_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
    geom_cb.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    geom_cb.vp_x = static_cast<uint32_t>(vp.x);
    geom_cb.vp_y = static_cast<uint32_t>(vp.y);
    geom_cb.vp_w = static_cast<uint32_t>(vp.width);
    geom_cb.vp_h = static_cast<uint32_t>(vp.height);
    geom_cb.raster_flags = rflags;
    geom_cb.clear_depth = bg_depth;
    geom_cb.near_w_epsilon = opts.near_w_epsilon;
    geom_cb.m11 = mvps[cam][11];
    geom_cb.sample_offset_x = opts.sample_offset_x;
    geom_cb.sample_offset_y = opts.sample_offset_y;
    geom_cb.edge_epsilon = opts.edge_epsilon;
    geom_cbs[cam] = impl->scratch.acquire_cbv(dev, &geom_cb, sizeof(geom_cb));
    if (!geom_cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate rasterize_peel_layer_gpu CBVs"});
  }

  if (!covers_full || mesh.num_triangles == 0 || mesh.num_vertices == 0)
  {
    if (auto ok = impl->fill_geom_bg(*geom_buf, static_cast<UINT64>(n_pixels), bg_depth); !ok)
      return ok;
  }

  if (auto ok = record_raster_pass1(
          impl, cmd, *pos_buf, *idx_buf, *depth_id_buf,
          mesh.num_vertices, mesh.num_triangles, mvps, viewports, canvas_res, *ndc_to_worlds, opts, rflags, prev_di_buf);
      !ok)
  {
    return ok;
  }

  if (mesh.num_triangles > 0 && mesh.num_vertices > 0)
  {
    transition(cmd, *depth_id_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *geom_buf);
    cmd->SetPipelineState(impl->pso(select_raster_geom_shader(opts)));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      cmd->SetComputeRootConstantBufferView(kRootCbv0, geom_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, depth_id_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, geom_buf->gpu_va());
      cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    }
  }

  return end_gpu_op(ctx);
}

Result<void> rasterize_peel_layer_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_geom,
    DeviceBuffer &out_depth_id,
    const DeviceBuffer *prev_depth_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_peel_layer_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res,
      out_geom, out_depth_id, prev_depth_id, opts);
}

Result<void> rasterize_layers_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    std::size_t num_layers,
    std::span<DeviceBuffer> out_layers,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (num_layers == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_layers must be >= 1"});
  if (out_layers.size() != num_layers)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_layers size must equal num_layers"});
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  const std::size_t geom_bytes = n_pixels * sizeof(GeometryPixel);
  const std::size_t depth_id_bytes = n_pixels * sizeof(uint64_t);

  std::vector<GpuBuffer *> layer_bufs(num_layers, nullptr);
  for (std::size_t k = 0; k < num_layers; ++k)
  {
    auto r = validate_dev_buf(ctx, &out_layers[k], geom_bytes, "out_layers");
    if (!r)
      return std::unexpected(r.error());
    for (std::size_t prev = 0; prev < k; ++prev)
    {
      if (&out_layers[prev] == &out_layers[k])
        return std::unexpected(Error{ErrorCode::InvalidArgument, "out_layers buffers must be distinct"});
    }
    layer_bufs[k] = *r;
  }

  if (num_layers == 1)
    return rasterize_gpu(ctx, mesh, mvps, viewports, canvas_res, out_layers[0], nullptr, opts);

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  const uint32_t rflags = encode_raster_flags(opts);
  const float bg_depth = opts.effective_background_depth();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);
  const bool use_proj = (mesh.num_triangles >= 64 && mesh.num_vertices > 0);
  const bool non_empty = (mesh.num_triangles > 0 && mesh.num_vertices > 0);

  // Allocate persistent DEFAULT buffers so TDR batch flushes never invalidate ping-pong or pre-projection state.
  std::array<GpuBuffer, 2> depth_id_ping;
  std::vector<GpuBuffer> cam_proj_bufs;
  std::vector<GpuBuffer *> cam_proj_ptrs;
  if (non_empty)
  {
    for (int p = 0; p < 2; ++p)
    {
      auto r = create_default_uav_buffer(dev, static_cast<UINT64>(depth_id_bytes));
      if (!r)
        return std::unexpected(r.error());
      depth_id_ping[p] = std::move(*r);
    }
    if (use_proj)
    {
      const UINT64 proj_bytes = static_cast<UINT64>(mesh.num_vertices) * 16ULL;
      cam_proj_bufs.reserve(mvps.size());
      cam_proj_ptrs.reserve(mvps.size());
      for (std::size_t cam = 0; cam < mvps.size(); ++cam)
      {
        auto r = create_default_uav_buffer(dev, proj_bytes);
        if (!r)
          return std::unexpected(r.error());
        cam_proj_bufs.push_back(std::move(*r));
        cam_proj_ptrs.push_back(&cam_proj_bufs.back());
      }
    }
  }

  const bool outer_batch = impl->in_batch;
  if (!outer_batch)
  {
    if (auto ok = ctx.begin_batch(); !ok)
      return ok;
  }

  auto fail_cleanup = [&](const Error &err) -> Result<void>
  {
    if (!outer_batch)
      ctx.abort_batch();
    return std::unexpected(err);
  };

  if (non_empty && use_proj)
  {
    if (!impl->ensure_large_tile_scratch(65535u))
      return fail_cleanup(Error{ErrorCode::DeviceError, "Failed to allocate scratch large_tile buffers"});
    const uint64_t proj_work = static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_vertices);
    if (auto ok = begin_gpu_op(ctx, std::max<uint64_t>(1ULL, proj_work)); !ok)
      return fail_cleanup(ok.error());
    auto *cmd = impl->cmd_list.Get();
    transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      ProjectVertsGeneralCb pcb{};
      pcb.mvp = to_hlsl_mat4(mvps[cam]);
      pcb.res_x = static_cast<uint32_t>(canvas_res.width);
      pcb.res_y = static_cast<uint32_t>(canvas_res.height);
      pcb.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
      pcb.raster_flags = rflags;
      pcb.vp_x = static_cast<uint32_t>(vp.x);
      pcb.vp_y = static_cast<uint32_t>(vp.y);
      pcb.vp_w = static_cast<uint32_t>(vp.width);
      pcb.vp_h = static_cast<uint32_t>(vp.height);
      pcb.sample_offset_x = opts.sample_offset_x;
      pcb.sample_offset_y = opts.sample_offset_y;
      pcb.near_w_epsilon = opts.near_w_epsilon;
      pcb.m11 = mvps[cam][11];
      auto *cb_p = impl->scratch.acquire_cbv(dev, &pcb, sizeof(pcb));
      if (!cb_p)
        return fail_cleanup(Error{ErrorCode::DeviceError, "Failed to allocate ProjectVerticesGeneral CBV"});
      transition_uav(cmd, *cam_proj_ptrs[cam]);
      transition_uav(cmd, impl->large_tile_args);
      cmd->SetPipelineState(impl->pso(ShaderId::ProjectVerticesGeneral));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_p->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, cam_proj_ptrs[cam]->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl->large_tile_args.gpu_va());
      cmd->Dispatch(dispatch_groups_1d(mesh.num_vertices), 1, 1);
      transition(cmd, *cam_proj_ptrs[cam], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    if (auto ok = end_gpu_op(ctx); !ok)
      return fail_cleanup(ok.error());
  }

  const uint64_t layer_work =
      std::max<uint64_t>(1ULL, static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(mesh.num_triangles) +
                                   static_cast<uint64_t>(n_pixels) * 2ULL);
  for (std::size_t k = 0; k < num_layers; ++k)
  {
    if (auto ok = begin_gpu_op(ctx, layer_work); !ok)
      return fail_cleanup(ok.error());
    auto *cmd = impl->cmd_list.Get();

    if (!covers_full || !non_empty)
    {
      if (auto ok = impl->fill_geom_bg(*layer_bufs[k], static_cast<UINT64>(n_pixels), bg_depth); !ok)
        return fail_cleanup(ok.error());
    }
    if (non_empty)
    {
      GpuBuffer &cur_di = depth_id_ping[k & 1u];
      GpuBuffer *prev_di = (k > 0) ? &depth_id_ping[(k - 1u) & 1u] : nullptr;
      if (auto ok = record_raster_pass1(
              impl, cmd, *pos_buf, *idx_buf, cur_di,
              mesh.num_vertices, mesh.num_triangles, mvps, viewports, canvas_res, *ndc_to_worlds,
              opts, rflags, prev_di, cam_proj_ptrs);
          !ok)
      {
        return fail_cleanup(ok.error());
      }

      transition(cmd, cur_di, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition_uav(cmd, *layer_bufs[k]);
      cmd->SetPipelineState(impl->pso(select_raster_geom_shader(opts)));
      for (std::size_t cam = 0; cam < mvps.size(); ++cam)
      {
        const Viewport &vp = viewports[cam];
        RasterGeomCb geom_cb{};
        geom_cb.mvp = to_hlsl_mat4(mvps[cam]);
        geom_cb.ndc_to_world = (*ndc_to_worlds)[cam];
        geom_cb.res_x = static_cast<uint32_t>(canvas_res.width);
        geom_cb.res_y = static_cast<uint32_t>(canvas_res.height);
        geom_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
        geom_cb.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
        geom_cb.vp_x = static_cast<uint32_t>(vp.x);
        geom_cb.vp_y = static_cast<uint32_t>(vp.y);
        geom_cb.vp_w = static_cast<uint32_t>(vp.width);
        geom_cb.vp_h = static_cast<uint32_t>(vp.height);
        geom_cb.raster_flags = rflags;
        geom_cb.clear_depth = bg_depth;
        geom_cb.near_w_epsilon = opts.near_w_epsilon;
        geom_cb.m11 = mvps[cam][11];
        geom_cb.sample_offset_x = opts.sample_offset_x;
        geom_cb.sample_offset_y = opts.sample_offset_y;
        geom_cb.edge_epsilon = opts.edge_epsilon;
        auto *cb_g = impl->scratch.acquire_cbv(dev, &geom_cb, sizeof(geom_cb));
        if (!cb_g)
          return fail_cleanup(Error{ErrorCode::DeviceError, "Failed to allocate rasterize_layers_gpu CBV"});
        cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_g->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv2, cur_di.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav0, layer_bufs[k]->gpu_va());
        cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
      }
    }
    if (auto ok = end_gpu_op(ctx); !ok)
      return fail_cleanup(ok.error());
  }

  if (outer_batch)
  {
    for (auto &b : depth_id_ping)
    {
      if (b.resource)
        impl->scratch.retired_buffers.push_back(std::move(b));
    }
    for (auto &b : cam_proj_bufs)
    {
      if (b.resource)
        impl->scratch.retired_buffers.push_back(std::move(b));
    }
  }
  else
  {
    if (auto ok = ctx.submit_batch(); !ok)
      return ok;
  }
  return {};
}

Result<void> rasterize_layers_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    std::size_t num_layers,
    std::span<DeviceBuffer> out_layers,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_layers_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, num_layers, out_layers, opts);
}

Result<void> interpolate_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    DeviceBuffer &out_image,
    float background_value,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(canvas_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;
  if (!std::isfinite(background_value))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "background_value must be finite"});

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t img_elems = *img_elems_res;
  const std::size_t attr_elems = mesh.num_vertices * static_cast<std::size_t>(num_channels);

  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto attr_buf = validate_dev_buf(ctx, &vtx_attr, attr_elems * sizeof(float), "vtx_attr");
  auto out_buf = validate_dev_buf(ctx, &out_image, img_elems * sizeof(float), "out_image");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!attr_buf)
    return std::unexpected(attr_buf.error());
  if (!out_buf)
    return std::unexpected(out_buf.error());

  if (auto ok = begin_gpu_op(ctx, img_elems); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  if (mesh.num_vertices == 0 || !covers_full)
  {
    uint32_t bg_u32 = 0;
    std::memcpy(&bg_u32, &background_value, sizeof(float));
    if (auto ok = impl->fill_u32(**out_buf, static_cast<UINT64>(img_elems), bg_u32); !ok)
      return ok;
    if (mesh.num_vertices == 0)
      return end_gpu_op(ctx);
  }

  const uint32_t rflags = encode_raster_flags(opts);
  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpFwdCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
    cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
    cb_data.num_channels = static_cast<uint32_t>(num_channels);
    cb_data.background_value = background_value;
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate interpolate_gpu CBV"});
  }

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **attr_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **out_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateFwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, (*attr_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*out_buf)->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
  }

  return end_gpu_op(ctx);
}

Result<void> interpolate_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    DeviceBuffer &out_image,
    float background_value,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return interpolate_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, geom, vtx_attr, num_channels, out_image, background_value, opts);
}

Result<void> texture_gpu(
    Context &ctx,
    const DeviceBuffer &tex,
    Resolution tex_res,
    int num_channels,
    const DeviceBuffer &uv_image,
    Resolution img_res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_image,
    const TextureOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto tex_elems_res = ::barygrad::detail::validate_resolution_channels(tex_res, num_channels);
  if (!tex_elems_res)
    return std::unexpected(tex_elems_res.error());
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(img_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_texture_options(opts); !ok)
    return ok;

  const std::size_t img_pixels = img_res.num_pixels();
  auto tex_buf = validate_dev_buf(ctx, &tex, (*tex_elems_res) * sizeof(float), "tex");
  auto uv_buf = validate_dev_buf(ctx, &uv_image, img_pixels * 2ULL * sizeof(float), "uv_image");
  auto geom_buf = validate_dev_buf(ctx, &geom, img_pixels * sizeof(GeometryPixel), "geom");
  auto out_buf = validate_dev_buf(ctx, &out_image, (*img_elems_res) * sizeof(float), "out_image");
  if (!tex_buf)
    return std::unexpected(tex_buf.error());
  if (!uv_buf)
    return std::unexpected(uv_buf.error());
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!out_buf)
    return std::unexpected(out_buf.error());

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  TextureFwdCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(img_res.width);
  cb_data.res_y = static_cast<uint32_t>(img_res.height);
  cb_data.tex_w = static_cast<uint32_t>(tex_res.width);
  cb_data.tex_h = static_cast<uint32_t>(tex_res.height);
  cb_data.num_channels = static_cast<uint32_t>(num_channels);
  cb_data.filter_mode = static_cast<uint32_t>(opts.filter_mode);
  cb_data.boundary_mode = static_cast<uint32_t>(opts.boundary_mode);
  cb_data.background_value = opts.background_value;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate texture_gpu CBV"});

  transition(cmd, **tex_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **uv_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **out_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*tex_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*uv_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*out_buf)->gpu_va());
  cmd->Dispatch(div_ceil(static_cast<UINT>(img_res.width), 8), div_ceil(static_cast<UINT>(img_res.height), 8), 1);

  return end_gpu_op(ctx);
}

Result<void> antialias_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &image,
    int num_channels,
    DeviceBuffer &out_aa,
    AntialiasMode mode,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(canvas_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t img_bytes = (*img_elems_res) * sizeof(float);
  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto img_buf = validate_dev_buf(ctx, &image, img_bytes, "image");
  auto out_buf = validate_dev_buf(ctx, &out_aa, img_bytes, "out_aa");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!img_buf)
    return std::unexpected(img_buf.error());
  if (!out_buf)
    return std::unexpected(out_buf.error());

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  if (mode == AntialiasMode::EdgeGradPassthrough || mesh.num_vertices == 0 || mesh.num_triangles == 0)
  {
    copy_default_to_default(cmd, **out_buf, **img_buf, img_bytes);
    return end_gpu_op(ctx);
  }

  const uint32_t rflags = encode_raster_flags(opts);
  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
    cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
    cb_data.num_channels = static_cast<uint32_t>(num_channels);
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = opts.sample_offset_x;
    cb_data.sample_offset_y = opts.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate antialias_gpu CBV"});
  }

  if (!covers_full)
    copy_default_to_default(cmd, **out_buf, **img_buf, img_bytes);

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **img_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **out_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasFwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, (*img_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*out_buf)->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
  }

  return end_gpu_op(ctx);
}

Result<void> antialias_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const DeviceBuffer &image,
    int num_channels,
    DeviceBuffer &out_aa,
    AntialiasMode mode,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return antialias_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, geom, image, num_channels, out_aa, mode, opts);
}

Result<void> loss_mse_gpu(
    Context &ctx,
    Resolution res,
    int num_channels,
    const DeviceBuffer &pred_image,
    const DeviceBuffer &target_image,
    DeviceBuffer &out_dL_d_image,
    const DeviceBuffer *geom,
    const DeviceBuffer *target_depth,
    float depth_weight,
    DeviceBuffer *out_dL_d_depth,
    DeviceBuffer *out_loss_scalar)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (!std::isfinite(depth_weight) || depth_weight < 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "depth_weight must be finite and non-negative"});

  const std::size_t n_pixels = res.num_pixels();
  const std::size_t img_bytes = (*img_elems_res) * sizeof(float);
  const std::size_t depth_bytes = n_pixels * sizeof(float);

  auto pred_buf = validate_dev_buf(ctx, &pred_image, img_bytes, "pred_image");
  auto tgt_buf = validate_dev_buf(ctx, &target_image, img_bytes, "target_image");
  auto gimg_buf = validate_dev_buf(ctx, &out_dL_d_image, img_bytes, "out_dL_d_image");
  if (!pred_buf)
    return std::unexpected(pred_buf.error());
  if (!tgt_buf)
    return std::unexpected(tgt_buf.error());
  if (!gimg_buf)
    return std::unexpected(gimg_buf.error());

  if (depth_weight > 0.0f && (geom == nullptr || target_depth == nullptr))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "loss_mse_gpu requires geom and target_depth when depth_weight > 0"});
  }

  GpuBuffer *geom_buf = nullptr;
  if (geom != nullptr)
  {
    auto r = validate_dev_buf(ctx, geom, n_pixels * sizeof(GeometryPixel), "geom");
    if (!r)
      return std::unexpected(r.error());
    geom_buf = *r;
  }

  GpuBuffer *tdep_buf = nullptr;
  if (target_depth != nullptr)
  {
    auto r = validate_dev_buf(ctx, target_depth, depth_bytes, "target_depth");
    if (!r)
      return std::unexpected(r.error());
    tdep_buf = *r;
  }

  GpuBuffer *gdep_buf = nullptr;
  if (out_dL_d_depth != nullptr)
  {
    auto r = validate_dev_buf(ctx, out_dL_d_depth, depth_bytes, "out_dL_d_depth");
    if (!r)
      return std::unexpected(r.error());
    gdep_buf = *r;
  }

  GpuBuffer *loss_buf = nullptr;
  if (out_loss_scalar != nullptr)
  {
    auto r = validate_dev_buf(ctx, out_loss_scalar, sizeof(float), "out_loss_scalar");
    if (!r)
      return std::unexpected(r.error());
    loss_buf = *r;
  }

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  if (geom_buf == nullptr)
  {
    geom_buf = impl->scratch.acquire_default_uav(dev, sizeof(GeometryPixel));
    if (!geom_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch geom buffer"});
  }
  if (tdep_buf == nullptr)
  {
    tdep_buf = impl->scratch.acquire_default_uav(dev, sizeof(float));
    if (!tdep_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch target_depth buffer"});
  }
  if (gdep_buf == nullptr)
  {
    gdep_buf = impl->scratch.acquire_default_uav(dev, depth_bytes);
    if (!gdep_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_depth buffer"});
  }
  const bool accumulate_loss = (loss_buf != nullptr);
  if (loss_buf == nullptr)
  {
    loss_buf = impl->scratch.acquire_default_uav(dev, sizeof(uint32_t));
    if (!loss_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch loss buffer"});
  }

  LossMseCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(res.width);
  cb_data.res_y = static_cast<uint32_t>(res.height);
  cb_data.num_channels = static_cast<uint32_t>(num_channels);
  cb_data.depth_weight = depth_weight;
  cb_data.accumulate_loss = accumulate_loss ? 1u : 0u;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate loss_mse_gpu CBV"});

  if (accumulate_loss)
  {
    if (auto ok = impl->fill_u32(*loss_buf, 1ULL, 0u); !ok)
      return ok;
  }

  transition(cmd, **pred_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **tgt_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *tdep_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **gimg_buf);
  transition_uav(cmd, *gdep_buf);
  transition_uav(cmd, *loss_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::LossMse));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*pred_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*tgt_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, geom_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, tdep_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gimg_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, gdep_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, loss_buf->gpu_va());
  cmd->Dispatch(div_ceil(static_cast<UINT>(res.width), 8), div_ceil(static_cast<UINT>(res.height), 8), 1);

  return end_gpu_op(ctx);
}

Result<void> rasterize_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const GpuRasterizeBackwardInput &grad_in,
    DeviceBuffer &dL_d_positions,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(canvas_res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = *pix_res;
  const std::size_t nv = mesh.num_vertices;
  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto gpos_buf = validate_dev_buf(ctx, &dL_d_positions, nv * 3ULL * sizeof(float), "dL_d_positions");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!gpos_buf)
    return std::unexpected(gpos_buf.error());

  const bool has_uv = (grad_in.dL_d_uv != nullptr);
  const bool has_depth = (grad_in.dL_d_depth != nullptr);
  const bool has_w = (grad_in.dL_d_clip_w != nullptr);

  GpuBuffer *uv_buf = nullptr;
  if (has_uv)
  {
    auto r = validate_dev_buf(ctx, grad_in.dL_d_uv, n_pixels * 2ULL * sizeof(float), "dL_d_uv");
    if (!r)
      return std::unexpected(r.error());
    uv_buf = *r;
  }
  GpuBuffer *dep_buf = nullptr;
  if (has_depth)
  {
    auto r = validate_dev_buf(ctx, grad_in.dL_d_depth, n_pixels * sizeof(float), "dL_d_depth");
    if (!r)
      return std::unexpected(r.error());
    dep_buf = *r;
  }
  GpuBuffer *w_buf = nullptr;
  if (has_w)
  {
    auto r = validate_dev_buf(ctx, grad_in.dL_d_clip_w, mvps.size() * nv * sizeof(float), "dL_d_clip_w");
    if (!r)
      return std::unexpected(r.error());
    w_buf = *r;
  }

  const bool run_w = has_w && (opts.geometry_mode != GeometryMode::RayPlane);
  if (nv == 0 || (!has_uv && !has_depth && !run_w))
    return {};

  const uint64_t work_units = ((has_uv || has_depth) ? static_cast<uint64_t>(n_pixels) : 0ULL) +
                              (run_w ? static_cast<uint64_t>(mvps.size() * nv) : 0ULL);
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const uint32_t rflags = encode_raster_flags(opts);

  if (has_uv || has_depth)
  {
    if (uv_buf == nullptr)
    {
      uv_buf = impl->scratch.acquire_default_uav(dev, sizeof(float) * 2);
      if (!uv_buf)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch uv buffer"});
    }
    if (dep_buf == nullptr)
    {
      dep_buf = impl->scratch.acquire_default_uav(dev, sizeof(float));
      if (!dep_buf)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch depth buffer"});
    }

    std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      RasterBwdCb cb_data{};
      cb_data.mvp = to_hlsl_mat4(mvps[cam]);
      cb_data.ndc_to_world = (*ndc_to_worlds)[cam];
      cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
      cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
      cb_data.num_vertices = static_cast<uint32_t>(nv);
      cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
      cb_data.vp_x = static_cast<uint32_t>(vp.x);
      cb_data.vp_y = static_cast<uint32_t>(vp.y);
      cb_data.vp_w = static_cast<uint32_t>(vp.width);
      cb_data.vp_h = static_cast<uint32_t>(vp.height);
      cb_data.flags = (has_uv ? 1u : 0u) | (has_depth ? 2u : 0u);
      cb_data.raster_flags = rflags;
      cb_data.sample_offset_x = opts.sample_offset_x;
      cb_data.sample_offset_y = opts.sample_offset_y;
      cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
      if (!cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate rasterize_backward_gpu CBV"});
    }

    auto *dummy_i64 = impl->scratch.acquire_default_uav(dev, 16ULL);
    if (!dummy_i64)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch i64 dummy buffer"});
    transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *uv_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *dep_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, **gpos_buf);
    transition_uav(cmd, *dummy_i64);

    cmd->SetPipelineState(impl->pso(ShaderId::RasterizeBwd));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, uv_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, dep_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gpos_buf)->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, dummy_i64->gpu_va());
      cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
      uav_barrier(cmd, (*gpos_buf)->resource.Get());
    }
  }

  if (run_w)
  {
    std::vector<GpuBuffer *> wcbs(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      ClipWBwdCb w_cb{};
      w_cb.num_vertices = static_cast<uint32_t>(nv);
      w_cb.w_offset = static_cast<uint32_t>(cam * nv);
      w_cb.w_grad_x = mvps[cam][3];
      w_cb.w_grad_y = mvps[cam][7];
      w_cb.w_grad_z = mvps[cam][11];
      wcbs[cam] = impl->scratch.acquire_cbv(dev, &w_cb, sizeof(w_cb));
      if (!wcbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ClipWBwd CBV"});
    }

    transition(cmd, *w_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, **gpos_buf);

    cmd->SetPipelineState(impl->pso(ShaderId::ClipWBwd));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      cmd->SetComputeRootConstantBufferView(kRootCbv0, wcbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, w_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gpos_buf)->gpu_va());
      cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);
      uav_barrier(cmd, (*gpos_buf)->resource.Get());
    }
  }

  return end_gpu_op(ctx);
}

Result<void> rasterize_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const GpuRasterizeBackwardInput &grad_in,
    DeviceBuffer &dL_d_positions,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return rasterize_backward_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, geom, grad_in, dL_d_positions, opts);
}

Result<void> interpolate_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    const DeviceBuffer &dL_d_image,
    DeviceBuffer *dL_d_vtx_attr,
    DeviceBuffer &dL_d_uv,
    DeviceBuffer *dL_d_clip_w,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(canvas_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t nv = mesh.num_vertices;
  const std::size_t attr_bytes = nv * static_cast<std::size_t>(num_channels) * sizeof(float);

  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto attr_buf = validate_dev_buf(ctx, &vtx_attr, attr_bytes, "vtx_attr");
  auto gimg_buf = validate_dev_buf(ctx, &dL_d_image, (*img_elems_res) * sizeof(float), "dL_d_image");
  auto guv_buf = validate_dev_buf(ctx, &dL_d_uv, n_pixels * 2ULL * sizeof(float), "dL_d_uv");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!attr_buf)
    return std::unexpected(attr_buf.error());
  if (!gimg_buf)
    return std::unexpected(gimg_buf.error());
  if (!guv_buf)
    return std::unexpected(guv_buf.error());

  const bool write_attr = (dL_d_vtx_attr != nullptr);
  const bool write_w = (dL_d_clip_w != nullptr);

  GpuBuffer *gattr_buf = nullptr;
  if (write_attr)
  {
    auto r = validate_dev_buf(ctx, dL_d_vtx_attr, attr_bytes, "dL_d_vtx_attr");
    if (!r)
      return std::unexpected(r.error());
    gattr_buf = *r;
  }

  GpuBuffer *gw_buf = nullptr;
  if (write_w)
  {
    auto r = validate_dev_buf(ctx, dL_d_clip_w, mvps.size() * nv * sizeof(float), "dL_d_clip_w");
    if (!r)
      return std::unexpected(r.error());
    gw_buf = *r;
  }

  if (nv == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const uint32_t rflags = encode_raster_flags(opts);
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  if (gattr_buf == nullptr)
  {
    gattr_buf = impl->scratch.acquire_default_uav(dev, sizeof(uint32_t));
    if (!gattr_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_vtx_attr buffer"});
  }
  if (gw_buf == nullptr)
  {
    gw_buf = impl->scratch.acquire_default_uav(dev, sizeof(uint32_t));
    if (!gw_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_clip_w buffer"});
  }

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
    cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
    cb_data.num_channels = static_cast<uint32_t>(num_channels);
    cb_data.flags = (write_attr ? 1u : 0u) | (write_w ? 2u : 0u);
    cb_data.num_vertices = static_cast<uint32_t>(nv);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    cb_data.raster_flags = rflags;
    cb_data.w_offset = static_cast<uint32_t>(cam * nv);
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = opts.sample_offset_x;
    cb_data.sample_offset_y = opts.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate interpolate_backward_gpu CBV"});
  }

  if (!covers_full)
  {
    if (auto ok = impl->fill_u32(**guv_buf, static_cast<UINT64>(n_pixels) * 2ULL, 0u); !ok)
      return ok;
  }

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **attr_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **gimg_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *gattr_buf);
  transition_uav(cmd, **guv_buf);
  transition_uav(cmd, *gw_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateBwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, (*attr_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, (*gimg_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, gattr_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*guv_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, gw_buf->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);

    if (write_attr)
      uav_barrier(cmd, gattr_buf->resource.Get());
    if (write_w)
      uav_barrier(cmd, gw_buf->resource.Get());
  }

  return end_gpu_op(ctx);
}

Result<void> interpolate_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    const DeviceBuffer &dL_d_image,
    DeviceBuffer *dL_d_vtx_attr,
    DeviceBuffer &dL_d_uv,
    DeviceBuffer *dL_d_clip_w,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return interpolate_backward_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, geom, vtx_attr, num_channels, dL_d_image, dL_d_vtx_attr, dL_d_uv, dL_d_clip_w, opts);
}

Result<void> interpolate_rasterize_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    const DeviceBuffer &dL_d_image,
    DeviceBuffer *dL_d_positions,
    DeviceBuffer *dL_d_vtx_attr,
    const DeviceBuffer *dL_d_depth,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(canvas_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  auto ndc_to_worlds = build_ndc_to_world_list(mvps, opts);
  if (!ndc_to_worlds)
    return std::unexpected(ndc_to_worlds.error());

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t nv = mesh.num_vertices;
  const std::size_t pos_bytes = nv * 3ULL * sizeof(float);
  const std::size_t attr_bytes = nv * static_cast<std::size_t>(num_channels) * sizeof(float);

  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto attr_buf = validate_dev_buf(ctx, &vtx_attr, attr_bytes, "vtx_attr");
  auto gimg_buf = validate_dev_buf(ctx, &dL_d_image, (*img_elems_res) * sizeof(float), "dL_d_image");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!attr_buf)
    return std::unexpected(attr_buf.error());
  if (!gimg_buf)
    return std::unexpected(gimg_buf.error());

  const bool write_pos = (dL_d_positions != nullptr);
  const bool write_attr = (dL_d_vtx_attr != nullptr);
  const bool has_depth = (dL_d_depth != nullptr);

  GpuBuffer *gpos_buf = nullptr;
  if (write_pos)
  {
    auto r = validate_dev_buf(ctx, dL_d_positions, pos_bytes, "dL_d_positions");
    if (!r)
      return std::unexpected(r.error());
    gpos_buf = *r;
  }
  GpuBuffer *gattr_buf = nullptr;
  if (write_attr)
  {
    auto r = validate_dev_buf(ctx, dL_d_vtx_attr, attr_bytes, "dL_d_vtx_attr");
    if (!r)
      return std::unexpected(r.error());
    gattr_buf = *r;
  }
  GpuBuffer *dep_buf = nullptr;
  if (has_depth)
  {
    auto r = validate_dev_buf(ctx, dL_d_depth, n_pixels * sizeof(float), "dL_d_depth");
    if (!r)
      return std::unexpected(r.error());
    dep_buf = *r;
  }

  if (nv == 0 || (!write_pos && !write_attr))
    return {};

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const uint32_t rflags = encode_raster_flags(opts);

  if (gpos_buf == nullptr)
  {
    gpos_buf = impl->scratch.acquire_default_uav(dev, sizeof(uint32_t));
    if (!gpos_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_positions buffer"});
  }
  if (gattr_buf == nullptr)
  {
    gattr_buf = impl->scratch.acquire_default_uav(dev, sizeof(uint32_t));
    if (!gattr_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_vtx_attr buffer"});
  }
  if (dep_buf == nullptr)
  {
    dep_buf = impl->scratch.acquire_default_uav(dev, sizeof(float));
    if (!dep_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_depth buffer"});
  }

  uint64_t total_vp_pixels = 0;
  for (const auto &vp : viewports)
    total_vp_pixels += static_cast<uint64_t>(std::max(0, vp.width)) * static_cast<uint64_t>(std::max(0, vp.height));
  const bool use_proj_clip =
      (rflags & kRasterFlagRayPlane) == 0u &&
      mesh.num_triangles >= 64 &&
      nv > 0 &&
      nv <= total_vp_pixels * 2ULL;

  GpuBuffer *d_clip_proj = nullptr;
  std::vector<GpuBuffer *> clip_cbs;
  if (use_proj_clip)
  {
    d_clip_proj = impl->ensure_proj_scratch(static_cast<UINT64>(nv) * 16ULL);
    if (!d_clip_proj)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate interpolate_rasterize_backward_gpu clip scratch"});
    clip_cbs.resize(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      ProjectClipVertsCb pcb{to_hlsl_mat4(mvps[cam]), static_cast<uint32_t>(nv), {0u, 0u, 0u}};
      clip_cbs[cam] = impl->scratch.acquire_cbv(dev, &pcb, sizeof(pcb));
      if (!clip_cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ProjectClipVertices CBV"});
    }
  }

  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpRastBwdCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.ndc_to_world = (*ndc_to_worlds)[cam];
    cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
    cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
    cb_data.num_channels = static_cast<uint32_t>(num_channels);
    cb_data.flags = (write_pos ? 1u : 0u) | (write_attr ? 2u : 0u) | (has_depth ? 4u : 0u) | (use_proj_clip ? 16u : 0u);
    cb_data.num_vertices = static_cast<uint32_t>(nv);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    cb_data.raster_flags = rflags;
    cb_data.sample_offset_x = opts.sample_offset_x;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_y = opts.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate interpolate_rasterize_backward_gpu CBV"});
  }

  if (auto ok = impl->prepare_grad_accum(
          write_pos ? (nv * 3ULL) : 0ULL,
          write_attr ? (nv * static_cast<std::size_t>(num_channels)) : 0ULL);
      !ok)
    return ok;

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **attr_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **gimg_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *dep_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *gpos_buf);
  transition_uav(cmd, *gattr_buf);

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    if (use_proj_clip)
    {
      transition_uav(cmd, *d_clip_proj);
      cmd->SetPipelineState(impl->pso(ShaderId::ProjectClipVertices));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, clip_cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_clip_proj->gpu_va());
      cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);
      transition(cmd, *d_clip_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    const Viewport &vp = viewports[cam];
    cmd->SetPipelineState(impl->pso(ShaderId::InterpolateRasterizeBwd));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, use_proj_clip ? d_clip_proj->gpu_va() : pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, (*attr_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, (*gimg_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv5, dep_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, gpos_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, gattr_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl->grad_accum_0.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav3, impl->grad_accum_1.gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);

    if (cam + 1 < mvps.size())
      uav_barrier(cmd, nullptr);
  }

  if (auto ok = impl->record_resolve_grad_i64(
          *gpos_buf,
          *gattr_buf,
          write_pos ? static_cast<uint32_t>(nv * 3ULL) : 0u,
          write_attr ? static_cast<uint32_t>(nv * static_cast<std::size_t>(num_channels)) : 0u);
      !ok)
    return ok;

  return end_gpu_op(ctx);
}

Result<void> interpolate_rasterize_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const DeviceBuffer &vtx_attr,
    int num_channels,
    const DeviceBuffer &dL_d_image,
    DeviceBuffer *dL_d_positions,
    DeviceBuffer *dL_d_vtx_attr,
    const DeviceBuffer *dL_d_depth,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return interpolate_rasterize_backward_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1),
      res, geom, vtx_attr, num_channels, dL_d_image, dL_d_positions, dL_d_vtx_attr, dL_d_depth, opts);
}

Result<void> texture_backward_gpu(
    Context &ctx,
    const DeviceBuffer &tex,
    Resolution tex_res,
    int num_channels,
    const DeviceBuffer &uv_image,
    Resolution img_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &dL_d_image,
    DeviceBuffer *dL_d_tex,
    DeviceBuffer *dL_d_uv_image,
    const TextureOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto tex_elems_res = ::barygrad::detail::validate_resolution_channels(tex_res, num_channels);
  if (!tex_elems_res)
    return std::unexpected(tex_elems_res.error());
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(img_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_texture_options(opts); !ok)
    return ok;

  const std::size_t img_pixels = img_res.num_pixels();
  const std::size_t tex_bytes = (*tex_elems_res) * sizeof(float);
  const std::size_t uv_bytes = img_pixels * 2ULL * sizeof(float);

  auto tex_buf = validate_dev_buf(ctx, &tex, tex_bytes, "tex");
  auto uv_buf = validate_dev_buf(ctx, &uv_image, uv_bytes, "uv_image");
  auto geom_buf = validate_dev_buf(ctx, &geom, img_pixels * sizeof(GeometryPixel), "geom");
  auto gimg_buf = validate_dev_buf(ctx, &dL_d_image, (*img_elems_res) * sizeof(float), "dL_d_image");
  if (!tex_buf)
    return std::unexpected(tex_buf.error());
  if (!uv_buf)
    return std::unexpected(uv_buf.error());
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!gimg_buf)
    return std::unexpected(gimg_buf.error());

  if (dL_d_tex == nullptr && dL_d_uv_image == nullptr)
    return {};

  GpuBuffer *gtex_buf = nullptr;
  if (dL_d_tex != nullptr)
  {
    auto r = validate_dev_buf(ctx, dL_d_tex, tex_bytes, "dL_d_tex");
    if (!r)
      return std::unexpected(r.error());
    gtex_buf = *r;
  }

  GpuBuffer *guv_buf = nullptr;
  if (dL_d_uv_image != nullptr)
  {
    auto r = validate_dev_buf(ctx, dL_d_uv_image, uv_bytes, "dL_d_uv_image");
    if (!r)
      return std::unexpected(r.error());
    guv_buf = *r;
  }

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  // texture_bwd.hlsl unconditionally writes to both u0 and u1
  if (gtex_buf == nullptr)
  {
    gtex_buf = impl->scratch.acquire_default_uav(dev, tex_bytes);
    if (!gtex_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_tex buffer"});
  }
  if (guv_buf == nullptr)
  {
    guv_buf = impl->scratch.acquire_default_uav(dev, uv_bytes);
    if (!guv_buf)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch dL_d_uv_image buffer"});
  }

  const bool write_tex = (dL_d_tex != nullptr);
  const std::size_t tex_elems = tex_res.num_pixels() * static_cast<std::size_t>(num_channels);
  if (auto ok = impl->prepare_grad_accum(write_tex ? tex_elems : 1ULL, 0ULL); !ok)
    return ok;

  TextureBwdCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(img_res.width);
  cb_data.res_y = static_cast<uint32_t>(img_res.height);
  cb_data.tex_w = static_cast<uint32_t>(tex_res.width);
  cb_data.tex_h = static_cast<uint32_t>(tex_res.height);
  cb_data.num_channels = static_cast<uint32_t>(num_channels);
  cb_data.filter_mode = static_cast<uint32_t>(opts.filter_mode);
  cb_data.boundary_mode = static_cast<uint32_t>(opts.boundary_mode);
  cb_data.write_tex = write_tex ? 1u : 0u;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate texture_backward_gpu CBV"});

  transition(cmd, **tex_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **uv_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **gimg_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *gtex_buf);
  transition_uav(cmd, *guv_buf);
  transition_uav(cmd, impl->grad_accum_0);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*tex_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*uv_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, (*gimg_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, gtex_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, guv_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl->grad_accum_0.gpu_va());
  cmd->Dispatch(div_ceil(static_cast<UINT>(img_res.width), 8), div_ceil(static_cast<UINT>(img_res.height), 8), 1);

  if (write_tex)
  {
    impl->grad_accum_dirty = true;
    if (auto ok = impl->record_resolve_grad_i64(
            *gtex_buf,
            *gtex_buf,
            static_cast<uint32_t>(tex_elems),
            0u);
        !ok)
      return ok;
  }
  else
  {
    impl->grad_accum_dirty = false;
  }
  if (dL_d_uv_image != nullptr)
    uav_barrier(cmd, guv_buf->resource.Get());

  return end_gpu_op(ctx);
}

Result<void> antialias_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    const DeviceBuffer &geom,
    const DeviceBuffer &image,
    int num_channels,
    const DeviceBuffer &dL_d_aa,
    DeviceBuffer &dL_d_image,
    DeviceBuffer &dL_d_positions,
    AntialiasMode mode,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto img_elems_res = ::barygrad::detail::validate_resolution_channels(canvas_res, num_channels);
  if (!img_elems_res)
    return std::unexpected(img_elems_res.error());
  if (auto ok = ::barygrad::detail::validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, canvas_res); !ok)
    return ok;

  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  const std::size_t n_pixels = canvas_res.num_pixels();
  const std::size_t img_bytes = (*img_elems_res) * sizeof(float);

  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto img_buf = validate_dev_buf(ctx, &image, img_bytes, "image");
  auto gaa_buf = validate_dev_buf(ctx, &dL_d_aa, img_bytes, "dL_d_aa");
  auto gimg_buf = validate_dev_buf(ctx, &dL_d_image, img_bytes, "dL_d_image");
  auto gpos_buf = validate_dev_buf(ctx, &dL_d_positions, mesh.num_vertices * 3ULL * sizeof(float), "dL_d_positions");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!img_buf)
    return std::unexpected(img_buf.error());
  if (!gaa_buf)
    return std::unexpected(gaa_buf.error());
  if (!gimg_buf)
    return std::unexpected(gimg_buf.error());
  if (!gpos_buf)
    return std::unexpected(gpos_buf.error());

  if (auto ok = begin_gpu_op(ctx, *img_elems_res); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();
  const bool covers_full = viewports_cover_canvas(viewports, canvas_res);

  if (mesh.num_vertices == 0 || mesh.num_triangles == 0)
  {
    copy_default_to_default(cmd, **gimg_buf, **gaa_buf, img_bytes);
    return end_gpu_op(ctx);
  }

  if (mode == AntialiasMode::EdgeGradPassthrough)
  {
    copy_default_to_default(cmd, **gimg_buf, **gaa_buf, img_bytes);

    std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      EdgeGradBwdCb cb_data{};
      cb_data.world_to_pix = to_hlsl_mat4(::barygrad::detail::build_world_to_local_pix(mvps[cam], vp, opts));
      cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
      cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
      cb_data.num_channels = static_cast<uint32_t>(num_channels);
      cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
      cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
      cb_data.sample_offset_x = opts.sample_offset_x;
      cb_data.sample_offset_y = opts.sample_offset_y;
      cb_data.vp_x = static_cast<uint32_t>(vp.x);
      cb_data.vp_y = static_cast<uint32_t>(vp.y);
      cb_data.vp_w = static_cast<uint32_t>(vp.width);
      cb_data.vp_h = static_cast<uint32_t>(vp.height);
      cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
      if (!cbs[cam])
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate EdgeGradBwd CBV"});
    }

    transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **img_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, **gaa_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, **gpos_buf);

    cmd->SetPipelineState(impl->pso(ShaderId::EdgeGradBwd));
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, (*img_buf)->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, (*gaa_buf)->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gpos_buf)->gpu_va());
      cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
      uav_barrier(cmd, (*gpos_buf)->resource.Get());
    }
    return end_gpu_op(ctx);
  }

  const uint32_t rflags = encode_raster_flags(opts);
  std::vector<GpuBuffer *> cbs(mvps.size(), nullptr);
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    InterpAaCb cb_data{};
    cb_data.mvp = to_hlsl_mat4(mvps[cam]);
    cb_data.res_x = static_cast<uint32_t>(canvas_res.width);
    cb_data.res_y = static_cast<uint32_t>(canvas_res.height);
    cb_data.num_channels = static_cast<uint32_t>(num_channels);
    cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices);
    cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles);
    cb_data.raster_flags = rflags;
    cb_data.vp_x = static_cast<uint32_t>(vp.x);
    cb_data.vp_y = static_cast<uint32_t>(vp.y);
    cb_data.vp_w = static_cast<uint32_t>(vp.width);
    cb_data.vp_h = static_cast<uint32_t>(vp.height);
    cb_data.sample_offset_x = opts.sample_offset_x;
    cb_data.sample_offset_y = opts.sample_offset_y;
    cbs[cam] = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
    if (!cbs[cam])
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate antialias_backward_gpu CBV"});
  }

  if (!covers_full)
    copy_default_to_default(cmd, **gimg_buf, **gaa_buf, img_bytes);

  auto *dummy_i64 = impl->scratch.acquire_default_uav(dev, 16ULL);
  if (!dummy_i64)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch i64 dummy buffer"});
  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **img_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **gaa_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **gimg_buf);
  transition_uav(cmd, **gpos_buf);
  transition_uav(cmd, *dummy_i64);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasBwd));
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbs[cam]->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, (*geom_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, (*img_buf)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, (*gaa_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gimg_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*gpos_buf)->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, dummy_i64->gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
    uav_barrier(cmd, (*gpos_buf)->resource.Get());
  }

  uav_barrier(cmd, (*gimg_buf)->resource.Get());

  return end_gpu_op(ctx);
}

Result<void> antialias_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    const DeviceBuffer &geom,
    const DeviceBuffer &image,
    int num_channels,
    const DeviceBuffer &dL_d_aa,
    DeviceBuffer &dL_d_image,
    DeviceBuffer &dL_d_positions,
    AntialiasMode mode,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return antialias_backward_gpu(ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), res, geom, image, num_channels, dL_d_aa, dL_d_image, dL_d_positions, mode, opts);
}

Result<void> extract_silhouette_gpu(
    Context &ctx,
    Resolution res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_silhouette,
    float foreground_value,
    float background_value)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());
  if (!std::isfinite(foreground_value) || !std::isfinite(background_value))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Silhouette fill values must be finite"});

  const std::size_t n_pixels = *pix_res;
  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto sil_buf = validate_dev_buf(ctx, &out_silhouette, n_pixels * sizeof(float), "out_silhouette");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!sil_buf)
    return std::unexpected(sil_buf.error());

  if (auto ok = begin_gpu_op(ctx, n_pixels); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  ExtractSilCb cb_data{};
  cb_data.num_pixels = static_cast<uint32_t>(n_pixels);
  cb_data.foreground_value = foreground_value;
  cb_data.background_value = background_value;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate extract_silhouette_gpu CBV"});

  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **sil_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::ExtractSilhouette));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*geom_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*sil_buf)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
  uav_barrier(cmd, (*sil_buf)->resource.Get());

  return end_gpu_op(ctx);
}

namespace
{

[[nodiscard]] Result<void> extract_geom_channel_gpu_impl(
    Context &ctx,
    Resolution res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_buf,
    uint32_t mode,
    std::string_view out_name)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());

  const std::size_t n_pixels = *pix_res;
  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto dst_buf = validate_dev_buf(ctx, &out_buf, n_pixels * sizeof(uint32_t), out_name);
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!dst_buf)
    return std::unexpected(dst_buf.error());

  if (auto ok = begin_gpu_op(ctx, n_pixels); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  ExtractGeomChannelCb cb_data{static_cast<uint32_t>(n_pixels), mode, 0u, 0u, 0.0f, {0u, 0u, 0u}};
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate extract_geom_channel CBV"});

  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **dst_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::ExtractGeomChannel));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*geom_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*geom_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*dst_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*dst_buf)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
  uav_barrier(cmd, (*dst_buf)->resource.Get());

  return end_gpu_op(ctx);
}

} // namespace

Result<void> extract_depth_gpu(
    Context &ctx,
    Resolution res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_depth)
{
  return extract_geom_channel_gpu_impl(ctx, res, geom, out_depth, 0u, "out_depth");
}

Result<void> extract_tri_id_gpu(
    Context &ctx,
    Resolution res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_tri_id)
{
  return extract_geom_channel_gpu_impl(ctx, res, geom, out_tri_id, 1u, "out_tri_id");
}

Result<void> extract_depth_and_tri_id_gpu(
    Context &ctx,
    Resolution res,
    const DeviceBuffer &geom,
    DeviceBuffer &out_depth,
    DeviceBuffer &out_tri_id)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  auto pix_res = ::barygrad::detail::validate_resolution_channels(res, 1);
  if (!pix_res)
    return std::unexpected(pix_res.error());

  const std::size_t n_pixels = *pix_res;
  auto geom_buf = validate_dev_buf(ctx, &geom, n_pixels * sizeof(GeometryPixel), "geom");
  auto depth_buf = validate_dev_buf(ctx, &out_depth, n_pixels * sizeof(float), "out_depth");
  auto tid_buf = validate_dev_buf(ctx, &out_tri_id, n_pixels * sizeof(uint32_t), "out_tri_id");
  if (!geom_buf)
    return std::unexpected(geom_buf.error());
  if (!depth_buf)
    return std::unexpected(depth_buf.error());
  if (!tid_buf)
    return std::unexpected(tid_buf.error());

  if (auto ok = begin_gpu_op(ctx, n_pixels); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  ExtractGeomChannelCb cb_data{static_cast<uint32_t>(n_pixels), 2u, 0u, 0u, 0.0f, {0u, 0u, 0u}};
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate extract_geom_channel CBV"});

  transition(cmd, **geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **depth_buf);
  transition_uav(cmd, **tid_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::ExtractGeomChannel));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*geom_buf)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*geom_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*depth_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*tid_buf)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
  uav_barrier(cmd, (*depth_buf)->resource.Get());
  uav_barrier(cmd, (*tid_buf)->resource.Get());

  return end_gpu_op(ctx);
}

Result<void> pix2tri_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_tri_id,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  return pix2scalar_gpu_impl(
      ctx, mesh, mvps, viewports, canvas_res, out_tri_id, nullptr, scratch_depth_id, opts, 4u, "out_tri_id");
}

Result<void> pix2tri_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_tri_id,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return pix2tri_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1),
      res, out_tri_id, scratch_depth_id, opts);
}

Result<void> pix2depth_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_depth,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  return pix2scalar_gpu_impl(
      ctx, mesh, mvps, viewports, canvas_res, out_depth, nullptr, scratch_depth_id, opts, 3u, "out_depth");
}

Result<void> pix2depth_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_depth,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return pix2depth_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1),
      res, out_depth, scratch_depth_id, opts);
}

Result<void> pix2depth_and_tri_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    DeviceBuffer &out_depth,
    DeviceBuffer &out_tri_id,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  return pix2scalar_gpu_impl(
      ctx, mesh, mvps, viewports, canvas_res, out_depth, &out_tri_id, scratch_depth_id,
      opts, 5u, "out_depth", "out_tri_id");
}

Result<void> pix2depth_and_tri_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    DeviceBuffer &out_depth,
    DeviceBuffer &out_tri_id,
    DeviceBuffer *scratch_depth_id,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, res.width, res.height};
  return pix2depth_and_tri_gpu(
      ctx, mesh, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1),
      res, out_depth, out_tri_id, scratch_depth_id, opts);
}

Result<void> adam_step_gpu(
    Context &ctx,
    DeviceBuffer &params,
    DeviceBuffer &grads,
    DeviceBuffer &exp_avg,
    DeviceBuffer &exp_avg_sq,
    std::size_t num_floats,
    uint64_t step_1based,
    const AdamOptions &opts,
    float lr_override,
    bool zero_grad)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_adam_options(opts); !ok)
    return ok;
  if (step_1based == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "step_1based must be >= 1"});
  if (!std::isfinite(lr_override))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "lr_override must be finite"});
  if (num_floats > ::barygrad::detail::kMaxUint32SafeCount)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_floats exceeds safe 32-bit limit"});

  auto req_bytes = ::barygrad::detail::checked_mul_size(num_floats, sizeof(float), "adam_step_gpu");
  if (!req_bytes)
    return std::unexpected(req_bytes.error());

  auto p_buf = validate_dev_buf(ctx, &params, *req_bytes, "params");
  auto g_buf = validate_dev_buf(ctx, &grads, *req_bytes, "grads");
  auto m_buf = validate_dev_buf(ctx, &exp_avg, *req_bytes, "exp_avg");
  auto v_buf = validate_dev_buf(ctx, &exp_avg_sq, *req_bytes, "exp_avg_sq");
  if (!p_buf)
    return std::unexpected(p_buf.error());
  if (!g_buf)
    return std::unexpected(g_buf.error());
  if (!m_buf)
    return std::unexpected(m_buf.error());
  if (!v_buf)
    return std::unexpected(v_buf.error());

  if (num_floats == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, num_floats); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  const float effective_lr = (lr_override >= 0.0f) ? lr_override : opts.lr;
  const double t = static_cast<double>(step_1based);

  VertexUpdateCb cb_data{};
  cb_data.num_floats = static_cast<uint32_t>(num_floats);
  cb_data.learning_rate = effective_lr;
  cb_data.zero_grad = zero_grad ? 1u : 0u;
  cb_data.eps = opts.eps;
  cb_data.beta1 = opts.beta1;
  cb_data.beta2 = opts.beta2;
  cb_data.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(opts.beta1), t)));
  cb_data.inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(opts.beta2), t)));
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate adam_step_gpu CBV"});

  transition_uav(cmd, **p_buf);
  transition_uav(cmd, **g_buf);
  transition_uav(cmd, **m_buf);
  transition_uav(cmd, **v_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::VertexUpdate));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*p_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*g_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, (*m_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav3, (*v_buf)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(num_floats), 1, 1);

  uav_barrier(cmd, (*p_buf)->resource.Get());
  uav_barrier(cmd, (*g_buf)->resource.Get());

  return end_gpu_op(ctx);
}

} // namespace barygrad::d3d12

#endif // _WIN32
