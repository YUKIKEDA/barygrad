#include "barygrad/d3d12/optimizer.hpp"

#ifdef _WIN32

#include "d3d12/d3d12_internal.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

struct alignas(16) ProjectVertsCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t pad;
};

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

struct alignas(16) RasterGeomInterpCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t num_channels;
  float clear_depth;
  float background_value;
  float pad;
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

struct alignas(16) InterpAaCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
};

struct alignas(16) AntialiasLossFwdCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t accumulate_loss;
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

} // namespace

struct Optimizer::Impl
{
  Context *ctx = nullptr;
  Resolution res{};
  int attr_channels = 3;

  std::size_t num_vertices = 0;
  std::size_t num_triangles = 0;
  Mat4 mvp{};
  RasterizeOptions opts{};
  float depth_weight = 0.0f;
  AdamOptions adam_opts{};
  uint64_t adam_step = 0;
  bool scene_ready = false;
  bool target_ready = false;

  // Persistent GPU buffers (DEFAULT heap)
  GpuBuffer d_pos;
  GpuBuffer d_proj; // ProjectedVertex cache (32 bytes/vertex, L2-resident)
  GpuBuffer d_idx;
  GpuBuffer d_attr;
  GpuBuffer d_depth_id;
  GpuBuffer d_clear_depth_id;
  GpuBuffer d_geom;
  GpuBuffer d_img;
  GpuBuffer d_aa;
  GpuBuffer d_target_img;
  GpuBuffer d_target_depth;
  GpuBuffer d_dL_d_aa;
  GpuBuffer d_dL_d_img;
  GpuBuffer d_dL_d_depth;
  GpuBuffer d_dL_d_uv;
  GpuBuffer d_dL_d_attr;
  GpuBuffer d_dL_d_clip_w;
  GpuBuffer d_dL_d_pos;
  GpuBuffer d_adam_m;
  GpuBuffer d_adam_v;
  GpuBuffer d_loss_accum;

  // Reusable clear upload buffers
  GpuBuffer up_zero_pos;
  GpuBuffer up_zero_loss;
};

Optimizer::Optimizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Optimizer::~Optimizer() = default;
Optimizer::Optimizer(Optimizer &&) noexcept = default;
Optimizer &Optimizer::operator=(Optimizer &&) noexcept = default;

void Optimizer::set_adam_options(const AdamOptions &opts) noexcept
{
  impl_->adam_opts = opts;
}

Result<void> Optimizer::reset_state()
{
  impl_->adam_step = 0;
  if (!impl_->scene_ready)
    return {};

  auto *cimpl = impl_->ctx->impl();
  const UINT64 pos_bytes = impl_->num_vertices * 3 * sizeof(float);
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  auto *cmd = cimpl->cmd_list.Get();
  copy_to_default(cmd, impl_->d_adam_m, impl_->up_zero_pos, pos_bytes);
  copy_to_default(cmd, impl_->d_adam_v, impl_->up_zero_pos, pos_bytes);
  return cimpl->submit_and_wait();
}

Result<Optimizer> Optimizer::create(Context &ctx, Resolution res, int attr_channels)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  if (!res.valid() || attr_channels <= 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid resolution or attr_channels"});

  auto impl = std::make_unique<Impl>();
  impl->ctx = &ctx;
  impl->res = res;
  impl->attr_channels = attr_channels;

  auto *cimpl = ctx.impl();
  auto *dev = cimpl->device.Get();
  const UINT64 n_pixels = res.num_pixels();
  const UINT64 img_bytes = n_pixels * static_cast<UINT64>(attr_channels) * sizeof(float);
  const UINT64 depth_bytes = n_pixels * sizeof(float);
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 uv_bytes = n_pixels * 2 * sizeof(float);

  std::vector<uint64_t> clear_di(static_cast<std::size_t>(n_pixels), 0xFFFFFFFF00000000ULL);
  const uint32_t zero_u32 = 0u;

  auto alloc_ok = [&](auto &dst, auto res_buf) -> bool
  {
    if (!res_buf)
      return false;
    dst = std::move(*res_buf);
    return true;
  };

  auto up_clear_di = create_upload_buffer(dev, clear_di.data(), depth_id_bytes);

  const bool ok =
      up_clear_di.has_value() &&
      alloc_ok(impl->d_depth_id, create_default_uav_buffer(dev, depth_id_bytes)) &&
      alloc_ok(impl->d_clear_depth_id, create_buffer(dev, depth_id_bytes, D3D12_HEAP_TYPE_DEFAULT,
                                                     D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)) &&
      alloc_ok(impl->d_geom, create_default_uav_buffer(dev, geom_bytes)) &&
      alloc_ok(impl->d_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_aa, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_target_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_target_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_ok(impl->d_dL_d_aa, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_dL_d_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_dL_d_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_ok(impl->d_dL_d_uv, create_default_uav_buffer(dev, uv_bytes)) &&
      alloc_ok(impl->d_dL_d_attr, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_ok(impl->d_dL_d_clip_w, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_ok(impl->d_loss_accum, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_ok(impl->up_zero_loss, create_upload_buffer(dev, &zero_u32, sizeof(uint32_t)));

  if (!ok)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer image buffers"});

  // Upload the depth_id clear pattern once into VRAM (DEFAULT heap) so iter 0
  // clears via fast VRAM-to-VRAM copy and iter 1..N-1 self-clear in RasterizeGeomInterp.
  if (auto cmd_ok = cimpl->begin_commands(); !cmd_ok)
    return std::unexpected(cmd_ok.error());
  copy_to_default(cimpl->cmd_list.Get(), impl->d_clear_depth_id, *up_clear_di, depth_id_bytes);
  transition(cimpl->cmd_list.Get(), impl->d_clear_depth_id, D3D12_RESOURCE_STATE_COPY_SOURCE);
  if (auto sub_ok = cimpl->submit_and_wait(); !sub_ok)
    return std::unexpected(sub_ok.error());

  return Optimizer(std::move(impl));
}

Result<void> Optimizer::set_scene(
    const MeshView &mesh,
    VertexAttrView vtx_attr,
    const Mat4 &mvp,
    const RasterizeOptions &opts)
{
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (vtx_attr.num_channels != impl_->attr_channels || vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});

  auto *cimpl = impl_->ctx->impl();
  auto *dev = cimpl->device.Get();

  impl_->num_vertices = mesh.num_vertices();
  impl_->num_triangles = mesh.num_triangles();
  impl_->mvp = mvp;
  impl_->opts = opts;
  impl_->adam_step = 0;

  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 proj_bytes = static_cast<UINT64>(impl_->num_vertices) * 32ULL;
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 attr_bytes = vtx_attr.data.size_bytes();

  std::vector<uint32_t> z_pos(mesh.positions.size(), 0u);

  auto up_pos = create_upload_buffer(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = create_upload_buffer(dev, mesh.indices.data(), idx_bytes);
  auto up_attr = create_upload_buffer(dev, vtx_attr.data.data(), attr_bytes);
  auto d_pos = create_default_uav_buffer(dev, pos_bytes);
  auto d_proj = create_default_uav_buffer(dev, proj_bytes);
  auto d_idx = create_default_uav_buffer(dev, idx_bytes);
  auto d_attr = create_default_uav_buffer(dev, attr_bytes);
  auto d_gpos = create_default_uav_buffer(dev, pos_bytes);
  auto d_adam_m = create_default_uav_buffer(dev, pos_bytes);
  auto d_adam_v = create_default_uav_buffer(dev, pos_bytes);
  auto up_z_pos = create_upload_buffer(dev, z_pos.data(), pos_bytes);

  if (!up_pos || !up_idx || !up_attr || !d_pos || !d_proj || !d_idx || !d_attr ||
      !d_gpos || !d_adam_m || !d_adam_v || !up_z_pos)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer scene buffers"});

  impl_->d_pos = std::move(*d_pos);
  impl_->d_proj = std::move(*d_proj);
  impl_->d_idx = std::move(*d_idx);
  impl_->d_attr = std::move(*d_attr);
  impl_->d_dL_d_pos = std::move(*d_gpos);
  impl_->d_adam_m = std::move(*d_adam_m);
  impl_->d_adam_v = std::move(*d_adam_v);
  impl_->up_zero_pos = std::move(*up_z_pos);

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  auto *cmd = cimpl->cmd_list.Get();
  copy_to_default(cmd, impl_->d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, impl_->d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, impl_->d_attr, *up_attr, attr_bytes);
  copy_to_default(cmd, impl_->d_dL_d_pos, impl_->up_zero_pos, pos_bytes);
  copy_to_default(cmd, impl_->d_adam_m, impl_->up_zero_pos, pos_bytes);
  copy_to_default(cmd, impl_->d_adam_v, impl_->up_zero_pos, pos_bytes);

  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->scene_ready = true;
  return {};
}

Result<void> Optimizer::set_target_image(std::span<const float> target_image)
{
  const std::size_t expected = impl_->res.num_pixels() * static_cast<std::size_t>(impl_->attr_channels);
  if (target_image.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "target_image span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), target_image.data(), bytes);
  if (!up)
    return std::unexpected(up.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_target_img, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->target_ready = true;
  return {};
}

Result<void> Optimizer::set_target_depth(std::span<const float> target_depth, float depth_weight)
{
  const std::size_t expected = impl_->res.num_pixels();
  if (target_depth.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "target_depth span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), target_depth.data(), bytes);
  if (!up)
    return std::unexpected(up.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_target_depth, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->depth_weight = depth_weight;
  return {};
}

Result<float> Optimizer::run(int num_iterations, float learning_rate)
{
  if (!impl_->scene_ready || !impl_->target_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene and set_target_image before run"});
  if (num_iterations <= 0)
    return 0.0f;

  auto *cimpl = impl_->ctx->impl();
  auto *dev = cimpl->device.Get();

  const UINT w = static_cast<UINT>(impl_->res.width);
  const UINT h = static_cast<UINT>(impl_->res.height);
  const UINT gx = div_ceil(w, 8);
  const UINT gy = div_ceil(h, 8);
  const UINT64 n_pixels = impl_->res.num_pixels();
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 pos_bytes = impl_->num_vertices * 3 * sizeof(float);
  const bool use_depth_loss = (impl_->depth_weight > 0.0f);

  ProjectVertsCb proj_cb{};
  proj_cb.mvp = to_hlsl_mat4(impl_->mvp);
  proj_cb.res_x = w;
  proj_cb.res_y = h;
  proj_cb.num_vertices = static_cast<uint32_t>(impl_->num_vertices);

  RasterDepthCb depth_cb{};
  depth_cb.mvp = to_hlsl_mat4(impl_->mvp);
  depth_cb.res_x = w;
  depth_cb.res_y = h;
  depth_cb.num_vertices = static_cast<uint32_t>(impl_->num_vertices);
  depth_cb.num_triangles = static_cast<uint32_t>(impl_->num_triangles);
  depth_cb.cull_mode = static_cast<uint32_t>(impl_->opts.cull_mode);
  depth_cb.edge_epsilon = impl_->opts.edge_epsilon;
  depth_cb.min_depth = impl_->opts.min_depth;
  depth_cb.max_depth = impl_->opts.max_depth;

  RasterGeomInterpCb geom_interp_cb{};
  geom_interp_cb.mvp = to_hlsl_mat4(impl_->mvp);
  geom_interp_cb.res_x = w;
  geom_interp_cb.res_y = h;
  geom_interp_cb.num_vertices = static_cast<uint32_t>(impl_->num_vertices);
  geom_interp_cb.num_triangles = static_cast<uint32_t>(impl_->num_triangles);
  geom_interp_cb.num_channels = static_cast<uint32_t>(impl_->attr_channels);
  geom_interp_cb.clear_depth = impl_->opts.clear_depth;
  geom_interp_cb.background_value = 0.0f;

  // flags = 0: Optimizer only needs dL_d_uv from interpolate_bwd, skipping dead
  // global CAS atomics on dL_d_vtx_attr and dL_d_clip_w.
  InterpAaCb aa_cb{};
  aa_cb.mvp = to_hlsl_mat4(impl_->mvp);
  aa_cb.res_x = w;
  aa_cb.res_y = h;
  aa_cb.num_channels = static_cast<uint32_t>(impl_->attr_channels);
  aa_cb.flags = 0u;

  AntialiasLossFwdCb aa_loss_cb_skip{};
  aa_loss_cb_skip.res_x = w;
  aa_loss_cb_skip.res_y = h;
  aa_loss_cb_skip.num_channels = static_cast<uint32_t>(impl_->attr_channels);
  aa_loss_cb_skip.accumulate_loss = 0u;

  AntialiasLossFwdCb aa_loss_cb_final = aa_loss_cb_skip;
  aa_loss_cb_final.accumulate_loss = 1u;

  LossMseCb loss_cb_skip{};
  loss_cb_skip.res_x = w;
  loss_cb_skip.res_y = h;
  loss_cb_skip.num_channels = static_cast<uint32_t>(impl_->attr_channels);
  loss_cb_skip.depth_weight = impl_->depth_weight;
  loss_cb_skip.accumulate_loss = 0u;

  LossMseCb loss_cb_final = loss_cb_skip;
  loss_cb_final.accumulate_loss = 1u;

  RasterBwdCb rast_bwd_cb{};
  rast_bwd_cb.mvp = to_hlsl_mat4(impl_->mvp);
  rast_bwd_cb.res_x = w;
  rast_bwd_cb.res_y = h;
  rast_bwd_cb.num_vertices = static_cast<uint32_t>(impl_->num_vertices);
  rast_bwd_cb.num_triangles = static_cast<uint32_t>(impl_->num_triangles);
  rast_bwd_cb.flags = 1u | (use_depth_loss ? 2u : 0u);

  const float effective_lr = (learning_rate > 0.0f) ? learning_rate : impl_->adam_opts.lr;

  // Single 256-byte-aligned CBV ring buffer holding per-iteration Adam bias correction constants
  constexpr UINT64 kCbStride = 256;
  std::vector<uint8_t> upd_cb_blob(static_cast<std::size_t>(num_iterations) * kCbStride, 0u);
  for (int iter = 0; iter < num_iterations; ++iter)
  {
    VertexUpdateCb upd{};
    upd.num_floats = static_cast<uint32_t>(impl_->num_vertices * 3);
    upd.learning_rate = effective_lr;
    upd.zero_grad = 1u;
    upd.eps = impl_->adam_opts.eps;
    upd.beta1 = impl_->adam_opts.beta1;
    upd.beta2 = impl_->adam_opts.beta2;
    const double t = static_cast<double>(impl_->adam_step + static_cast<uint64_t>(iter) + 1u);
    upd.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta1), t)));
    upd.inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta2), t)));
    std::memcpy(upd_cb_blob.data() + static_cast<std::size_t>(iter) * kCbStride, &upd, sizeof(upd));
  }

  auto cb_proj = create_cbv_buffer(dev, &proj_cb, sizeof(proj_cb));
  auto cb_depth = create_cbv_buffer(dev, &depth_cb, sizeof(depth_cb));
  auto cb_geom_interp = create_cbv_buffer(dev, &geom_interp_cb, sizeof(geom_interp_cb));
  auto cb_aa = create_cbv_buffer(dev, &aa_cb, sizeof(aa_cb));
  auto cb_aa_loss_skip = create_cbv_buffer(dev, &aa_loss_cb_skip, sizeof(aa_loss_cb_skip));
  auto cb_aa_loss_final = create_cbv_buffer(dev, &aa_loss_cb_final, sizeof(aa_loss_cb_final));
  auto cb_loss_skip = create_cbv_buffer(dev, &loss_cb_skip, sizeof(loss_cb_skip));
  auto cb_loss_final = create_cbv_buffer(dev, &loss_cb_final, sizeof(loss_cb_final));
  auto cb_rbwd = create_cbv_buffer(dev, &rast_bwd_cb, sizeof(rast_bwd_cb));
  auto cb_upd = create_upload_buffer(dev, upd_cb_blob.data(), upd_cb_blob.size());
  auto rb_loss = create_readback_buffer(dev, sizeof(uint32_t));

  if (!cb_proj || !cb_depth || !cb_geom_interp || !cb_aa ||
      !cb_aa_loss_skip || !cb_aa_loss_final || !cb_loss_skip || !cb_loss_final ||
      !cb_rbwd || !cb_upd || !rb_loss)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer CBVs"});

  if (auto ok = cimpl->begin_commands(); !ok)
    return std::unexpected(ok.error());
  auto *cmd = cimpl->cmd_list.Get();

  // Record all N iterations into a single command list (zero per-iteration CPU-GPU sync!)
  for (int iter = 0; iter < num_iterations; ++iter)
  {
    const bool is_last_iter = (iter + 1 == num_iterations);
    // 0. Clear depth_id and dL_d_pos ONLY on iter == 0:
    //    - d_depth_id is self-cleared in-place by RasterizeGeomInterp for iter 1..N-1
    //    - d_dL_d_pos is zeroed at the end of each iteration by VertexUpdate
    if (iter == 0)
    {
      copy_default_to_default(cmd, impl_->d_depth_id, impl_->d_clear_depth_id, depth_id_bytes);
      copy_to_default(cmd, impl_->d_dL_d_pos, impl_->up_zero_pos, pos_bytes);
    }
    if (is_last_iter)
      copy_to_default(cmd, impl_->d_loss_accum, impl_->up_zero_loss, sizeof(uint32_t));

    // 1. Pre-project all mesh vertices once per iteration into L2-resident ProjectedVertex cache
    transition(cmd, impl_->d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_proj, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectVertices));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_proj->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_pos.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_proj.gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(impl_->num_vertices), 64), 1, 1);

    // 2. Rasterize Pass 1 (depth_id) reading pre-projected vertex cache
    transition(cmd, impl_->d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_depth_id, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (iter > 0)
      uav_barrier(cmd, impl_->d_depth_id.resource.Get());
    cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeDepthIdProj));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depth->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_proj.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_depth_id.gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(impl_->num_triangles), 64), 1, 1);

    // 3. Fused RasterizeGeom + InterpolateFwd + in-place self-clearing depth_id_buf
    uav_barrier(cmd, impl_->d_depth_id.resource.Get());
    transition(cmd, impl_->d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_geom, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, impl_->d_img, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeGeomInterp));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geom_interp->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_proj.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_attr.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_geom.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_img.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl_->d_depth_id.gpu_va());
    cmd->Dispatch(gx, gy, 1);

    // 4 & 5. Antialias Forward + Loss MSE
    transition(cmd, impl_->d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_target_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, impl_->d_dL_d_aa, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, impl_->d_loss_accum, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    if (!use_depth_loss)
    {
      // Fused single-pass AntialiasFwd + RGB MSE Loss (eliminates d_aa VRAM read/write completely!)
      cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasLossFwd));
      cmd->SetComputeRootConstantBufferView(
          kRootCbv0, is_last_iter ? cb_aa_loss_final->gpu_va() : cb_aa_loss_skip->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_proj.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_img.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, impl_->d_target_img.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_aa.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_loss_accum.gpu_va());
      cmd->Dispatch(gx, gy, 1);

      // 5. Fused single-pass AntialiasBwd + InterpolateBwd + RasterizeBwd
      //    Eliminates d_dL_d_img VRAM traffic (-50 MB/iter at 1080p) + redundant d_geom read (-33 MB/iter)
      transition(cmd, impl_->d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_dL_d_pos, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasInterpRasterBwd));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_proj.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_img.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, impl_->d_dL_d_aa.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv5, impl_->d_attr.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_pos.gpu_va());
      cmd->Dispatch(gx, gy, 1);
    }
    else
    {
      transition(cmd, impl_->d_aa, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_pos.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_img.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_aa.gpu_va());
      cmd->Dispatch(gx, gy, 1);

      transition(cmd, impl_->d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_target_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_dL_d_depth, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->SetPipelineState(cimpl->pso(ShaderId::LossMse));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, is_last_iter ? cb_loss_final->gpu_va() : cb_loss_skip->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_aa.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_target_img.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_target_depth.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_aa.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_dL_d_depth.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl_->d_loss_accum.gpu_va());
      cmd->Dispatch(gx, gy, 1);

      transition(cmd, impl_->d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_dL_d_img, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      transition(cmd, impl_->d_dL_d_pos, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasBwd));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_pos.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_img.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, impl_->d_dL_d_aa.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_img.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_dL_d_pos.gpu_va());
      cmd->Dispatch(gx, gy, 1);

      transition(cmd, impl_->d_dL_d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_dL_d_attr, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      transition(cmd, impl_->d_dL_d_uv, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      transition(cmd, impl_->d_dL_d_clip_w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      cmd->SetPipelineState(cimpl->pso(ShaderId::InterpolateBwd));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_pos.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_attr.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, impl_->d_dL_d_img.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_attr.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_dL_d_uv.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl_->d_dL_d_clip_w.gpu_va());
      cmd->Dispatch(gx, gy, 1);

      uav_barrier(cmd, impl_->d_dL_d_pos.resource.Get());
      transition(cmd, impl_->d_dL_d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, impl_->d_dL_d_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeBwd));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_rbwd->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, impl_->d_pos.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, impl_->d_idx.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, impl_->d_geom.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, impl_->d_dL_d_uv.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, impl_->d_dL_d_depth.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_dL_d_pos.gpu_va());
      cmd->Dispatch(gx, gy, 1);
    }

    // 6. Adam Vertex Update
    uav_barrier(cmd, impl_->d_dL_d_pos.resource.Get());
    transition(cmd, impl_->d_pos, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, impl_->d_adam_m, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, impl_->d_adam_v, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(cimpl->pso(ShaderId::VertexUpdate));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_upd->gpu_va() + static_cast<UINT64>(iter) * kCbStride);
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, impl_->d_pos.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl_->d_dL_d_pos.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, impl_->d_adam_m.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav3, impl_->d_adam_v.gpu_va());
    cmd->Dispatch(div_ceil(static_cast<UINT>(impl_->num_vertices * 3), 64), 1, 1);
    uav_barrier(cmd, impl_->d_pos.resource.Get());
  }

  copy_to_readback(cmd, *rb_loss, impl_->d_loss_accum, sizeof(uint32_t));
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return std::unexpected(ok.error());

  impl_->adam_step += static_cast<uint64_t>(num_iterations);

  uint32_t loss_u32 = 0;
  if (auto ok = readback_copy(*rb_loss, &loss_u32, sizeof(uint32_t)); !ok)
    return std::unexpected(ok.error());
  float final_loss = 0.0f;
  std::memcpy(&final_loss, &loss_u32, sizeof(float));
  return final_loss;
}

Result<void> Optimizer::read_positions(std::span<float> out_positions) const
{
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->num_vertices * 3;
  if (out_positions.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_positions span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto rb = create_readback_buffer(cimpl->device.Get(), bytes);
  if (!rb)
    return std::unexpected(rb.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_readback(cimpl->cmd_list.Get(), *rb, impl_->d_pos, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb, out_positions.data(), bytes);
}

} // namespace barygrad::d3d12

#endif // _WIN32
