#include "barygrad/d3d12/ops.hpp"
#include "barygrad/cpu/ops.hpp"

#ifdef _WIN32

#include "d3d12/d3d12_internal.hpp"

#include <cstring>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

struct alignas(16) RasterDepthCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t cull_mode;
  float edge_epsilon;
  float min_depth;
  float max_depth;
};

struct alignas(16) RasterGeomCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  float clear_depth;
  float pad[3];
};

struct alignas(16) RasterBwdCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t flags;
  uint32_t pad[3];
};

struct alignas(16) InterpFwdCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  float background_value;
};

struct alignas(16) InterpAaCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
};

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
  uint32_t pad;
};

[[nodiscard]] Result<void> require_valid(const Context &ctx)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  return {};
}

// Reinterprets a float span as uint32_t bit-cast representation and adds into a host float span.
inline void accumulate_bitcast_u32(std::span<const uint32_t> src_u32, std::span<float> dst) noexcept
{
  const std::size_t n = src_u32.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    float v = 0.0f;
    std::memcpy(&v, &src_u32[i], sizeof(float));
    dst[i] += v;
  }
}

} // namespace

Result<void> rasterize(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!res.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid Resolution"});

  out_geom.resize(res, opts.clear_depth);
  const std::size_t nt = mesh.num_triangles();
  if (nt == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 n_pixels = res.num_pixels();
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);

  const bool need_init_clear = (impl->d_clear_depth_id_pixels < n_pixels);
  GpuBuffer *up_clr = nullptr;
  if (need_init_clear)
  {
    std::vector<uint64_t> clear_depth_id(static_cast<std::size_t>(n_pixels), 0xFFFFFFFF00000000ULL);
    auto d_clr = create_buffer(
        dev, depth_id_bytes, D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
    if (!d_clr)
      return std::unexpected(d_clr.error());
    impl->d_clear_depth_id = std::move(*d_clr);
    impl->d_clear_depth_id_pixels = n_pixels;
    up_clr = impl->scratch.acquire_upload(dev, clear_depth_id.data(), depth_id_bytes);
    if (!up_clr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 clear upload buffer"});
  }

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_depth_id = impl->scratch.acquire_default_uav(dev, depth_id_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto rb_geom = impl->scratch.acquire_readback(dev, geom_bytes);

  RasterDepthCb depth_cb{};
  depth_cb.mvp = to_hlsl_mat4(mvp);
  depth_cb.res_x = static_cast<uint32_t>(res.width);
  depth_cb.res_y = static_cast<uint32_t>(res.height);
  depth_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
  depth_cb.num_triangles = static_cast<uint32_t>(nt);
  depth_cb.cull_mode = static_cast<uint32_t>(opts.cull_mode);
  depth_cb.edge_epsilon = opts.edge_epsilon;
  depth_cb.min_depth = opts.min_depth;
  depth_cb.max_depth = opts.max_depth;
  auto cb_depth = impl->scratch.acquire_cbv(dev, &depth_cb, sizeof(depth_cb));

  RasterGeomCb geom_cb{};
  geom_cb.mvp = to_hlsl_mat4(mvp);
  geom_cb.res_x = static_cast<uint32_t>(res.width);
  geom_cb.res_y = static_cast<uint32_t>(res.height);
  geom_cb.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
  geom_cb.num_triangles = static_cast<uint32_t>(nt);
  geom_cb.clear_depth = opts.clear_depth;
  auto cb_geom = impl->scratch.acquire_cbv(dev, &geom_cb, sizeof(geom_cb));

  if (!up_pos || !up_idx || !d_pos || !d_idx || !d_depth_id || !d_geom || !rb_geom || !cb_depth || !cb_geom)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  if (need_init_clear)
    copy_to_default(cmd, impl->d_clear_depth_id, *up_clr, depth_id_bytes);
  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_default_to_default(cmd, *d_depth_id, impl->d_clear_depth_id, depth_id_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_depth_id, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  // Pass 1: Lock-free 64-bit InterlockedMin depth + tri_id
  cmd->SetPipelineState(impl->pso(ShaderId::RasterizeDepthId));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depth->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id->gpu_va());
  cmd->Dispatch(div_ceil(static_cast<UINT>(nt), 64), 1, 1);

  // Pass 2: Per-pixel GeometryBuffer (barycentrics + depth)
  transition(cmd, *d_depth_id, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  cmd->SetPipelineState(impl->pso(ShaderId::RasterizeGeom));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_depth_id->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom->gpu_va());
  cmd->Dispatch(div_ceil(static_cast<UINT>(res.width), 8), div_ceil(static_cast<UINT>(res.height), 8), 1);

  copy_to_readback(cmd, *rb_geom, *d_geom, geom_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_geom, out_geom.pixels.data(), geom_bytes);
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
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
  if (vtx_attr.num_channels <= 0 || vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});

  const int C = vtx_attr.num_channels;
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

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_attr = impl->scratch.acquire_upload(dev, vtx_attr.data.data(), attr_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_attr = impl->scratch.acquire_default_uav(dev, attr_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, out_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, out_bytes);

  InterpFwdCb cb_data{};
  cb_data.mvp = to_hlsl_mat4(mvp);
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(C);
  cb_data.background_value = background_value;
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_pos || !up_idx || !up_geom || !up_attr || !d_pos || !d_idx || !d_geom || !d_attr || !d_out || !rb_out || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_attr, *up_attr, attr_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr->gpu_va());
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

Result<void> texture(
    Context &ctx,
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    ImageBuffer &out_image,
    const TextureOptions &opts)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!tex.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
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
  auto d_uv = impl->scratch.acquire_default_uav(dev, uv_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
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

  if (!up_tex || !up_uv || !up_geom || !d_tex || !d_uv || !d_geom || !d_out || !rb_out || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 texture buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_tex, *up_tex, tex_bytes);
  copy_to_default(cmd, *d_uv, *up_uv, uv_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);

  transition(cmd, *d_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_tex->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_uv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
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
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
  if (image.resolution.width != geom.resolution.width || image.resolution.height != geom.resolution.height ||
      image.num_channels <= 0 || image.data.size() < geom.resolution.num_pixels() * static_cast<std::size_t>(image.num_channels))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});

  out_aa = image;
  if (mesh.num_vertices() == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = geom.pixels.size() * sizeof(GeometryPixel);
  const UINT64 img_bytes = image.data.size() * sizeof(float);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_img = impl->scratch.acquire_upload(dev, image.data.data(), img_bytes);
  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_img = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto d_out = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto rb_out = impl->scratch.acquire_readback(dev, img_bytes);

  InterpAaCb cb_data{};
  cb_data.mvp = to_hlsl_mat4(mvp);
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(image.num_channels);
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_pos || !up_idx || !up_geom || !up_img || !d_pos || !d_idx || !d_geom || !d_img || !d_out || !rb_out || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_img, *up_img, img_bytes);
  // Initialize out_aa with in_image via VRAM-to-VRAM copy before edge delta accumulation
  copy_default_to_default(cmd, *d_out, *d_img, img_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_out->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  copy_to_readback(cmd, *rb_out, *d_out, img_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb_out, out_aa.data.data(), img_bytes);
}

Result<void> rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
  if (dL_d_positions.size() < mesh.positions.size())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  const bool has_uv = !grad_in.dL_d_uv.empty();
  const bool has_depth = !grad_in.dL_d_depth.empty();
  const bool has_w = !grad_in.dL_d_clip_w.empty();
  const std::size_t n_pixels = geom.pixels.size();

  if (has_uv && grad_in.dL_d_uv.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
  if (has_depth && grad_in.dL_d_depth.size() < n_pixels)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});
  if (has_w && grad_in.dL_d_clip_w.size() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

  if (mesh.num_vertices() == 0)
    return {};

  // Accumulate dL_d_clip_w directly on host (O(V), negligible)
  if (has_w)
  {
    const std::size_t nv = mesh.num_vertices();
    for (std::size_t vi = 0; vi < nv; ++vi)
    {
      const float gw = grad_in.dL_d_clip_w[vi];
      if (gw == 0.0f)
        continue;
      dL_d_positions[3 * vi + 0] += gw * mvp[3];
      dL_d_positions[3 * vi + 1] += gw * mvp[7];
      dL_d_positions[3 * vi + 2] += gw * mvp[11];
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

  std::vector<uint32_t> zeros(mesh.positions.size(), 0u);
  const float dummy_zero[2] = {0.0f, 0.0f};

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_uv = impl->scratch.acquire_upload(dev, has_uv ? grad_in.dL_d_uv.data() : dummy_zero, uv_bytes);
  auto up_dep = impl->scratch.acquire_upload(dev, has_depth ? grad_in.dL_d_depth.data() : dummy_zero, depth_bytes);
  auto up_z = impl->scratch.acquire_upload(dev, zeros.data(), pos_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_uv = impl->scratch.acquire_default_uav(dev, uv_bytes);
  auto d_dep = impl->scratch.acquire_default_uav(dev, depth_bytes);
  auto d_gpos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto rb_gpos = impl->scratch.acquire_readback(dev, pos_bytes);

  RasterBwdCb cb_data{};
  cb_data.mvp = to_hlsl_mat4(mvp);
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.num_vertices = static_cast<uint32_t>(mesh.num_vertices());
  cb_data.num_triangles = static_cast<uint32_t>(mesh.num_triangles());
  cb_data.flags = (has_uv ? 1u : 0u) | (has_depth ? 2u : 0u);
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_pos || !up_idx || !up_geom || !up_uv || !up_dep || !up_z ||
      !d_pos || !d_idx || !d_geom || !d_uv || !d_dep || !d_gpos || !rb_gpos || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 rasterize_backward buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_uv, *up_uv, uv_bytes);
  copy_to_default(cmd, *d_dep, *up_dep, depth_bytes);
  copy_to_default(cmd, *d_gpos, *up_z, pos_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_dep, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gpos, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::RasterizeBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_uv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dep->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gpos->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);
  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  std::vector<uint32_t> host_u32(mesh.positions.size());
  if (auto ok = readback_copy(*rb_gpos, host_u32.data(), pos_bytes); !ok)
    return ok;
  accumulate_bitcast_u32(host_u32, dL_d_positions);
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
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

  const int C = vtx_attr.num_channels;
  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();

  if (C <= 0 || vtx_attr.num_vertices() < nv)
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
  if (write_w && dL_d_clip_w.size() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});
  if (nv == 0)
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
  const UINT64 gw_bytes = nv * sizeof(float);

  std::vector<uint32_t> zeros_attr(write_attr ? nv * static_cast<std::size_t>(C) : 1u, 0u);
  std::vector<uint32_t> zeros_w(write_w ? nv : 1u, 0u);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_attr = impl->scratch.acquire_upload(dev, vtx_attr.data.data(), attr_bytes);
  auto up_gimg = impl->scratch.acquire_upload(dev, dL_d_image.data(), gimg_bytes);
  GpuBuffer *up_z_attr = write_attr ? impl->scratch.acquire_upload(dev, zeros_attr.data(), attr_bytes) : nullptr;
  GpuBuffer *up_z_w = write_w ? impl->scratch.acquire_upload(dev, zeros_w.data(), gw_bytes) : nullptr;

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

  InterpAaCb cb_data{};
  cb_data.mvp = to_hlsl_mat4(mvp);
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(C);
  cb_data.flags = (write_attr ? 1u : 0u) | (write_w ? 2u : 0u);
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_pos || !up_idx || !up_geom || !up_attr || !up_gimg ||
      (write_attr && (!up_z_attr || !rb_gattr)) ||
      (write_uv && !rb_guv) ||
      (write_w && (!up_z_w || !rb_gw)) ||
      !d_pos || !d_idx || !d_geom || !d_attr || !d_gimg || !d_gattr || !d_guv || !d_gw || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 interpolate_backward buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_attr, *up_attr, attr_bytes);
  copy_to_default(cmd, *d_gimg, *up_gimg, gimg_bytes);
  if (write_attr)
    copy_to_default(cmd, *d_gattr, *up_z_attr, attr_bytes);
  if (write_w)
    copy_to_default(cmd, *d_gw, *up_z_w, gw_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gimg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gattr, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(cmd, *d_guv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(cmd, *d_gw, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::InterpolateBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_gimg->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gattr->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_guv->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_gw->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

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
    std::vector<uint32_t> tmp(nv);
    if (auto ok = readback_copy(*rb_gw, tmp.data(), gw_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_clip_w);
  }
  return {};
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
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!tex.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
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

  std::vector<uint32_t> zeros_tex(tex.data.size(), 0u);
  std::vector<float> zeros_uv(n_pixels * 2, 0.0f);

  auto up_tex = impl->scratch.acquire_upload(dev, tex.data.data(), tex_bytes);
  auto up_uv = impl->scratch.acquire_upload(dev, uv_image.data.data(), uv_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_gimg = impl->scratch.acquire_upload(dev, dL_d_image.data(), gimg_bytes);
  auto up_z_tex = impl->scratch.acquire_upload(dev, zeros_tex.data(), tex_bytes);
  auto up_z_uv = impl->scratch.acquire_upload(dev, zeros_uv.data(), uv_bytes);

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
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_tex || !up_uv || !up_geom || !up_gimg || !up_z_tex || !up_z_uv ||
      !d_tex || !d_uv || !d_geom || !d_gimg || !d_gtex || !d_guv || !rb_gtex || !rb_guv || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 texture_backward buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_tex, *up_tex, tex_bytes);
  copy_to_default(cmd, *d_uv, *up_uv, uv_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_gimg, *up_gimg, gimg_bytes);
  copy_to_default(cmd, *d_gtex, *up_z_tex, tex_bytes);
  copy_to_default(cmd, *d_guv, *up_z_uv, uv_bytes);

  transition(cmd, *d_tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gimg, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gtex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(cmd, *d_guv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::TextureBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_tex->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_uv->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_gimg->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gtex->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_guv->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  if (write_tex)
    copy_to_readback(cmd, *rb_gtex, *d_gtex, tex_bytes);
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
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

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
  if (mesh.num_vertices() == 0)
    return {};

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  impl->scratch.reset_cursors();
  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 img_bytes = img_elems * sizeof(float);

  std::vector<uint32_t> zeros_pos(mesh.positions.size(), 0u);

  auto up_pos = impl->scratch.acquire_upload(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = impl->scratch.acquire_upload(dev, mesh.indices.data(), idx_bytes);
  auto up_geom = impl->scratch.acquire_upload(dev, geom.pixels.data(), geom_bytes);
  auto up_img = impl->scratch.acquire_upload(dev, image.data.data(), img_bytes);
  auto up_gaa = impl->scratch.acquire_upload(dev, dL_d_aa.data(), img_bytes);
  auto up_zpos = impl->scratch.acquire_upload(dev, zeros_pos.data(), pos_bytes);

  auto d_pos = impl->scratch.acquire_default_uav(dev, pos_bytes);
  auto d_idx = impl->scratch.acquire_default_uav(dev, idx_bytes);
  auto d_geom = impl->scratch.acquire_default_uav(dev, geom_bytes);
  auto d_img = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto d_gaa = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto d_gimg = impl->scratch.acquire_default_uav(dev, img_bytes);
  auto d_gpos = impl->scratch.acquire_default_uav(dev, pos_bytes);

  auto rb_gimg = impl->scratch.acquire_readback(dev, img_bytes);
  auto rb_gpos = impl->scratch.acquire_readback(dev, pos_bytes);

  InterpAaCb cb_data{};
  cb_data.mvp = to_hlsl_mat4(mvp);
  cb_data.res_x = static_cast<uint32_t>(geom.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(geom.resolution.height);
  cb_data.num_channels = static_cast<uint32_t>(C);
  auto cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));

  if (!up_pos || !up_idx || !up_geom || !up_img || !up_gaa || !up_zpos ||
      !d_pos || !d_idx || !d_geom || !d_img || !d_gaa || !d_gimg || !d_gpos || !rb_gimg || !rb_gpos || !cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 antialias_backward buffers"});

  if (auto ok = impl->begin_commands(); !ok)
    return ok;
  auto *cmd = impl->cmd_list.Get();

  copy_to_default(cmd, *d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, *d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, *d_geom, *up_geom, geom_bytes);
  copy_to_default(cmd, *d_img, *up_img, img_bytes);
  copy_to_default(cmd, *d_gaa, *up_gaa, img_bytes);
  // Pre-seed dL_d_image with dL_d_aa before atomic edge delta accumulation
  copy_to_default(cmd, *d_gimg, *up_gaa, img_bytes);
  copy_to_default(cmd, *d_gpos, *up_zpos, pos_bytes);

  transition(cmd, *d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gaa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *d_gimg, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(cmd, *d_gpos, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

  cmd->SetPipelineState(impl->pso(ShaderId::AntialiasBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_gaa->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_gimg->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_gpos->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(geom.resolution.width), 8),
      div_ceil(static_cast<UINT>(geom.resolution.height), 8),
      1);

  if (write_img)
    copy_to_readback(cmd, *rb_gimg, *d_gimg, img_bytes);
  if (write_pos)
    copy_to_readback(cmd, *rb_gpos, *d_gpos, pos_bytes);

  if (auto ok = impl->submit_and_wait(); !ok)
    return ok;

  if (write_img)
  {
    std::vector<uint32_t> tmp(img_elems);
    if (auto ok = readback_copy(*rb_gimg, tmp.data(), img_bytes); !ok)
      return ok;
    accumulate_bitcast_u32(tmp, dL_d_image);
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

Result<void> pix2tri(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts)
{
  GeometryBuffer geom;
  if (auto ok = rasterize(ctx, mesh, mvp, res, geom, opts); !ok)
    return ok;
  return extract_tri_id(geom, out_tri_id);
}

Result<void> pix2depth(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts)
{
  GeometryBuffer geom;
  if (auto ok = rasterize(ctx, mesh, mvp, res, geom, opts); !ok)
    return ok;
  return extract_depth(geom, out_depth);
}

Result<void> extract_tri_id(const GeometryBuffer &geom, ScalarBuffer<uint32_t> &out_tri_id)
{
  return cpu::extract_tri_id(geom, out_tri_id);
}

Result<void> extract_depth(const GeometryBuffer &geom, ScalarBuffer<float> &out_depth)
{
  return cpu::extract_depth(geom, out_depth);
}

} // namespace barygrad::d3d12

#endif // _WIN32
