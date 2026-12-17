#include "barygrad/d3d12/ops.hpp"

#ifdef _WIN32

#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

[[nodiscard]] Result<GpuBuffer *> resolve_dummy_uav(Context::Impl *impl, UINT64 min_bytes = 16ULL)
{
  auto *buf = impl->scratch.acquire_default_uav(impl->device.Get(), min_bytes);
  if (!buf)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate D3D12 scratch dummy buffer"});
  return buf;
}

[[nodiscard]] Result<void> composite_loss_gpu_impl(
    Context &ctx,
    const GpuCompositeLossInput &in,
    const CompositeLossOptions &opts,
    GpuCompositeLossGradOutput out_grad,
    DeviceBuffer *out_loss_scalar,
    GpuBuffer *preuploaded_geom = nullptr)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (!in.resolution.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid CompositeLoss resolution"});
  if (auto ok = ::barygrad::detail::validate_composite_loss_options(opts); !ok)
    return ok;

  const std::size_t n_pixels = in.resolution.num_pixels();
  const std::size_t scalar_bytes = n_pixels * sizeof(float);

  std::size_t img_bytes = 0;
  if (opts.image.enabled || out_grad.dL_d_image != nullptr)
  {
    auto img_elems = ::barygrad::detail::validate_resolution_channels(in.resolution, in.image_channels);
    if (!img_elems)
      return std::unexpected(img_elems.error());
    auto b = ::barygrad::detail::checked_mul_size(*img_elems, sizeof(float), "image");
    if (!b)
      return std::unexpected(b.error());
    img_bytes = *b;
  }

  GpuBuffer *pred_img_buf = nullptr;
  GpuBuffer *tgt_img_buf = nullptr;
  if (opts.image.enabled)
  {
    auto p = validate_dev_buf(ctx, in.pred_image, img_bytes, "pred_image");
    if (!p)
      return std::unexpected(p.error());
    auto t = validate_dev_buf(ctx, in.target_image, img_bytes, "target_image");
    if (!t)
      return std::unexpected(t.error());
    pred_img_buf = *p;
    tgt_img_buf = *t;
  }
  GpuBuffer *g_img_buf = nullptr;
  if (out_grad.dL_d_image != nullptr)
  {
    auto g = validate_dev_buf(ctx, out_grad.dL_d_image, img_bytes, "dL_d_image");
    if (!g)
      return std::unexpected(g.error());
    g_img_buf = *g;
  }

  GpuBuffer *t_dep_buf = nullptr;
  if (opts.depth.enabled)
  {
    auto t = validate_dev_buf(ctx, in.target_depth, scalar_bytes, "target_depth");
    if (!t)
      return std::unexpected(t.error());
    t_dep_buf = *t;
  }
  GpuBuffer *g_dep_buf = nullptr;
  if (out_grad.dL_d_depth != nullptr)
  {
    auto g = validate_dev_buf(ctx, out_grad.dL_d_depth, scalar_bytes, "dL_d_depth");
    if (!g)
      return std::unexpected(g.error());
    g_dep_buf = *g;
  }

  GpuBuffer *p_sil_buf = nullptr;
  GpuBuffer *t_sil_buf = nullptr;
  bool sil_from_geom = false;
  if (opts.silhouette.enabled)
  {
    sil_from_geom = (in.pred_silhouette == nullptr);
    if (!sil_from_geom)
    {
      auto p = validate_dev_buf(ctx, in.pred_silhouette, scalar_bytes, "pred_silhouette");
      if (!p)
        return std::unexpected(p.error());
      p_sil_buf = *p;
    }
    auto t = validate_dev_buf(ctx, in.target_silhouette, scalar_bytes, "target_silhouette");
    if (!t)
      return std::unexpected(t.error());
    t_sil_buf = *t;
  }
  GpuBuffer *g_sil_buf = nullptr;
  if (out_grad.dL_d_silhouette != nullptr)
  {
    auto g = validate_dev_buf(ctx, out_grad.dL_d_silhouette, scalar_bytes, "dL_d_silhouette");
    if (!g)
      return std::unexpected(g.error());
    g_sil_buf = *g;
  }

  const bool need_geom =
      (opts.image.enabled && (opts.image.foreground_only || opts.image.denominator == LossDenominator::ForegroundPixels)) ||
      opts.depth.enabled ||
      (opts.silhouette.enabled && (sil_from_geom || opts.silhouette.foreground_only || opts.silhouette.denominator == LossDenominator::ForegroundPixels));

  GpuBuffer *geom_buf = preuploaded_geom;
  if (geom_buf == nullptr && in.geom != nullptr)
  {
    auto r = validate_dev_buf(ctx, in.geom, n_pixels * sizeof(GeometryPixel), "geom");
    if (!r)
      return std::unexpected(r.error());
    geom_buf = *r;
  }
  if (need_geom && geom_buf == nullptr)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "GeometryBuffer is required for depth / foreground / silhouette loss"});

  GpuBuffer *loss_buf = nullptr;
  if (out_loss_scalar != nullptr)
  {
    auto l = validate_dev_buf(ctx, out_loss_scalar, sizeof(float), "out_loss_scalar");
    if (!l)
      return std::unexpected(l.error());
    loss_buf = *l;
  }

  if (auto ok = begin_gpu_op(ctx, n_pixels); !ok)
    return ok;

  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  auto ensure_dummy = [&](GpuBuffer *&b) -> Result<void>
  {
    if (b != nullptr)
      return {};
    auto d = resolve_dummy_uav(impl, 16ULL);
    if (!d)
      return std::unexpected(d.error());
    b = *d;
    return {};
  };
  if (auto ok = ensure_dummy(pred_img_buf); !ok) return ok;
  if (auto ok = ensure_dummy(tgt_img_buf); !ok) return ok;
  if (auto ok = ensure_dummy(geom_buf); !ok) return ok;
  if (auto ok = ensure_dummy(t_dep_buf); !ok) return ok;
  if (auto ok = ensure_dummy(p_sil_buf); !ok) return ok;
  if (auto ok = ensure_dummy(t_sil_buf); !ok) return ok;
  if (auto ok = ensure_dummy(g_img_buf); !ok) return ok;
  if (auto ok = ensure_dummy(g_dep_buf); !ok) return ok;
  if (auto ok = ensure_dummy(g_sil_buf); !ok) return ok;

  auto d_loss_fg = impl->scratch.acquire_default_uav(dev, 2 * sizeof(uint32_t));
  if (!d_loss_fg)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch loss/fg buffer"});
  if (auto ok = impl->fill_u32(*d_loss_fg, 2ULL, 0u); !ok)
    return ok;

  const bool any_fg_denom =
      (opts.image.enabled && opts.image.weight > 0.0f && opts.image.denominator == LossDenominator::ForegroundPixels) ||
      (opts.depth.enabled && opts.depth.weight > 0.0f && opts.depth.denominator == LossDenominator::ForegroundPixels) ||
      (opts.silhouette.enabled && opts.silhouette.weight > 0.0f && opts.silhouette.denominator == LossDenominator::ForegroundPixels);

  if (any_fg_denom)
  {
    CountForegroundCb fg_cb{};
    fg_cb.num_pixels = static_cast<uint32_t>(n_pixels);
    auto *cb_fg = impl->scratch.acquire_cbv(dev, &fg_cb, sizeof(fg_cb));
    if (!cb_fg)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate CountForeground CBV"});

    transition(cmd, *geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *d_loss_fg);
    cmd->SetPipelineState(impl->pso(ShaderId::CountForeground));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_fg->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, geom_buf->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_loss_fg->gpu_va());
    cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
    uav_barrier(cmd, d_loss_fg->resource.Get());
  }

  LossGeneralCb cb_data{};
  cb_data.res_x = static_cast<uint32_t>(in.resolution.width);
  cb_data.res_y = static_cast<uint32_t>(in.resolution.height);
  cb_data.img_channels = (opts.image.enabled || out_grad.dL_d_image != nullptr)
                             ? static_cast<uint32_t>(in.image_channels)
                             : 0u;
  cb_data.accumulate_loss = (loss_buf != nullptr) ? 1u : 0u;
  cb_data.img_flags = encode_loss_term_flags(opts.image, false);
  cb_data.depth_flags = encode_loss_term_flags(opts.depth, false);
  cb_data.sil_flags = encode_loss_term_flags(opts.silhouette, sil_from_geom);
  cb_data.write_mask =
      ((out_grad.dL_d_image != nullptr) ? 1u : 0u) |
      ((out_grad.dL_d_depth != nullptr) ? 2u : 0u) |
      ((out_grad.dL_d_silhouette != nullptr) ? 4u : 0u);
  cb_data.img_weight = opts.image.weight;
  cb_data.depth_weight = opts.depth.weight;
  cb_data.sil_weight = opts.silhouette.weight;
  auto *cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate LossGeneral CBV"});

  if (preuploaded_geom != nullptr)
  {
    // Upload buffers are already in GENERIC_READ; skip barrier on upload heap.
  }
  else
  {
    transition(cmd, *geom_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  }
  if (pred_img_buf->state != D3D12_RESOURCE_STATE_GENERIC_READ)
    transition(cmd, *pred_img_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (tgt_img_buf->state != D3D12_RESOURCE_STATE_GENERIC_READ)
    transition(cmd, *tgt_img_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (t_dep_buf->state != D3D12_RESOURCE_STATE_GENERIC_READ)
    transition(cmd, *t_dep_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (p_sil_buf->state != D3D12_RESOURCE_STATE_GENERIC_READ)
    transition(cmd, *p_sil_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  if (t_sil_buf->state != D3D12_RESOURCE_STATE_GENERIC_READ)
    transition(cmd, *t_sil_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

  transition_uav(cmd, *g_img_buf);
  transition_uav(cmd, *g_dep_buf);
  transition_uav(cmd, *g_sil_buf);
  transition_uav(cmd, *d_loss_fg);

  cmd->SetPipelineState(impl->pso(ShaderId::LossGeneral));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, pred_img_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, tgt_img_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, geom_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, t_dep_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv4, p_sil_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv5, t_sil_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, g_img_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, g_dep_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, g_sil_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav3, d_loss_fg->gpu_va());
  cmd->Dispatch(
      div_ceil(static_cast<UINT>(in.resolution.width), 8),
      div_ceil(static_cast<UINT>(in.resolution.height), 8),
      1);

  if (loss_buf != nullptr)
  {
    uav_barrier(cmd, d_loss_fg->resource.Get());
    copy_default_to_default(cmd, *loss_buf, *d_loss_fg, sizeof(float));
  }

  return end_gpu_op(ctx);
}

} // namespace

Result<void> loss_gpu(
    Context &ctx,
    Resolution res,
    int num_channels,
    const DeviceBuffer &pred,
    const DeviceBuffer &target,
    DeviceBuffer *out_grad,
    DeviceBuffer *out_loss_scalar,
    LossKind kind,
    LossDenominator denominator,
    float weight,
    const DeviceBuffer *geom,
    bool foreground_only)
{
  CompositeLossOptions opts{};
  opts.image = LossTermConfig{true, kind, denominator, weight, foreground_only};
  opts.depth = LossTermConfig{false, LossKind::L2, LossDenominator::AllPixels, 0.0f, true};
  opts.silhouette = LossTermConfig{false, LossKind::L1, LossDenominator::AllPixels, 0.0f, false};

  GpuCompositeLossInput in{};
  in.resolution = res;
  in.image_channels = num_channels;
  in.pred_image = &pred;
  in.target_image = &target;
  in.geom = geom;

  GpuCompositeLossGradOutput grad_out{};
  grad_out.dL_d_image = out_grad;

  return composite_loss_gpu(ctx, in, opts, grad_out, out_loss_scalar);
}

Result<float> loss(
    Context &ctx,
    Resolution res,
    int num_channels,
    std::span<const float> pred,
    std::span<const float> target,
    std::span<float> out_grad,
    LossKind kind,
    LossDenominator denominator,
    float weight,
    const GeometryBuffer *geom,
    bool foreground_only)
{
  CompositeLossOptions opts{};
  opts.image = LossTermConfig{true, kind, denominator, weight, foreground_only};
  opts.depth = LossTermConfig{false, LossKind::L2, LossDenominator::AllPixels, 0.0f, true};
  opts.silhouette = LossTermConfig{false, LossKind::L1, LossDenominator::AllPixels, 0.0f, false};

  cpu::CompositeLossInput in{};
  in.resolution = res;
  in.image_channels = num_channels;
  in.pred_image = pred;
  in.target_image = target;
  in.geom = geom;

  cpu::CompositeLossGradOutput grad_out{};
  grad_out.dL_d_image = out_grad;

  return composite_loss(ctx, in, opts, grad_out);
}

Result<void> composite_loss_gpu(
    Context &ctx,
    const GpuCompositeLossInput &in,
    const CompositeLossOptions &opts,
    GpuCompositeLossGradOutput out_grad,
    DeviceBuffer *out_loss_scalar)
{
  return composite_loss_gpu_impl(ctx, in, opts, out_grad, out_loss_scalar, nullptr);
}

Result<float> composite_loss(
    Context &ctx,
    const cpu::CompositeLossInput &in,
    const CompositeLossOptions &opts,
    cpu::CompositeLossGradOutput out_grad)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  if (!in.resolution.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid CompositeLossInput resolution"});
  if (auto ok = ::barygrad::detail::validate_composite_loss_options(opts); !ok)
    return std::unexpected(ok.error());

  const std::size_t n_pixels = in.resolution.num_pixels();

  DeviceBuffer d_pred_img, d_tgt_img, d_geom, d_tgt_dep, d_pred_sil, d_tgt_sil;
  DeviceBuffer d_g_img, d_g_dep, d_g_sil, d_loss;
  GpuCompositeLossInput gpu_in{};
  gpu_in.resolution = in.resolution;
  gpu_in.image_channels = in.image_channels;
  GpuCompositeLossGradOutput gpu_grad{};

  auto d_loss_res = DeviceBuffer::create(ctx, sizeof(float));
  if (!d_loss_res)
    return std::unexpected(d_loss_res.error());
  d_loss = std::move(*d_loss_res);

  std::size_t img_elems = 0;
  if (opts.image.enabled || !out_grad.dL_d_image.empty())
  {
    auto r = ::barygrad::detail::validate_resolution_channels(in.resolution, in.image_channels);
    if (!r)
      return std::unexpected(r.error());
    img_elems = *r;
  }
  if (opts.image.enabled)
  {
    if (in.pred_image.size() < img_elems || in.target_image.size() < img_elems)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput image span too small"});
    auto r1 = DeviceBuffer::from_span(ctx, in.pred_image.subspan(0, img_elems));
    auto r2 = DeviceBuffer::from_span(ctx, in.target_image.subspan(0, img_elems));
    if (!r1) return std::unexpected(r1.error());
    if (!r2) return std::unexpected(r2.error());
    d_pred_img = std::move(*r1);
    d_tgt_img = std::move(*r2);
    gpu_in.pred_image = &d_pred_img;
    gpu_in.target_image = &d_tgt_img;
  }
  if (!out_grad.dL_d_image.empty())
  {
    if (out_grad.dL_d_image.size() < img_elems)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});
    auto r = DeviceBuffer::create(ctx, img_elems * sizeof(float));
    if (!r) return std::unexpected(r.error());
    d_g_img = std::move(*r);
    gpu_grad.dL_d_image = &d_g_img;
  }

  if (opts.depth.enabled)
  {
    if (in.target_depth.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput target_depth span too small"});
    auto r = DeviceBuffer::from_span(ctx, in.target_depth.subspan(0, n_pixels));
    if (!r) return std::unexpected(r.error());
    d_tgt_dep = std::move(*r);
    gpu_in.target_depth = &d_tgt_dep;
  }
  if (!out_grad.dL_d_depth.empty())
  {
    if (out_grad.dL_d_depth.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});
    auto r = DeviceBuffer::create(ctx, n_pixels * sizeof(float));
    if (!r) return std::unexpected(r.error());
    d_g_dep = std::move(*r);
    gpu_grad.dL_d_depth = &d_g_dep;
  }

  if (opts.silhouette.enabled)
  {
    if (!in.pred_silhouette.empty())
    {
      if (in.pred_silhouette.size() < n_pixels)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput pred_silhouette span too small"});
      auto r = DeviceBuffer::from_span(ctx, in.pred_silhouette.subspan(0, n_pixels));
      if (!r) return std::unexpected(r.error());
      d_pred_sil = std::move(*r);
      gpu_in.pred_silhouette = &d_pred_sil;
    }
    if (in.target_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput target_silhouette span too small"});
    auto r = DeviceBuffer::from_span(ctx, in.target_silhouette.subspan(0, n_pixels));
    if (!r) return std::unexpected(r.error());
    d_tgt_sil = std::move(*r);
    gpu_in.target_silhouette = &d_tgt_sil;
  }
  if (!out_grad.dL_d_silhouette.empty())
  {
    if (out_grad.dL_d_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_silhouette span too small"});
    auto r = DeviceBuffer::create(ctx, n_pixels * sizeof(float));
    if (!r) return std::unexpected(r.error());
    d_g_sil = std::move(*r);
    gpu_grad.dL_d_silhouette = &d_g_sil;
  }

  if (in.geom != nullptr)
  {
    if (in.geom->resolution.width != in.resolution.width ||
        in.geom->resolution.height != in.resolution.height ||
        in.geom->pixels.size() != n_pixels)
    {
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput geom resolution mismatch"});
    }
    auto r = DeviceBuffer::from_span(ctx, std::span<const GeometryPixel>(in.geom->pixels));
    if (!r) return std::unexpected(r.error());
    d_geom = std::move(*r);
    gpu_in.geom = &d_geom;
  }

  if (auto ok = composite_loss_gpu_impl(ctx, gpu_in, opts, gpu_grad, &d_loss, nullptr); !ok)
    return std::unexpected(ok.error());

  float scalar_loss = 0.0f;
  if (auto ok = d_loss.download(ctx, std::span<float>(&scalar_loss, 1)); !ok)
    return std::unexpected(ok.error());
  if (!out_grad.dL_d_image.empty())
  {
    if (auto ok = d_g_img.download(ctx, out_grad.dL_d_image.subspan(0, img_elems)); !ok)
      return std::unexpected(ok.error());
  }
  if (!out_grad.dL_d_depth.empty())
  {
    if (auto ok = d_g_dep.download(ctx, out_grad.dL_d_depth.subspan(0, n_pixels)); !ok)
      return std::unexpected(ok.error());
  }
  if (!out_grad.dL_d_silhouette.empty())
  {
    if (auto ok = d_g_sil.download(ctx, out_grad.dL_d_silhouette.subspan(0, n_pixels)); !ok)
      return std::unexpected(ok.error());
  }
  return scalar_loss;
}

Result<void> multiply_graph_laplacian_gpu(
    Context &ctx,
    std::size_t num_vertices,
    const DeviceBuffer &vtx2idx_offset,
    const DeviceBuffer &idx2vtx,
    const DeviceBuffer &in_vec3,
    DeviceBuffer &out_vec3)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (num_vertices > ::barygrad::detail::kMaxUint32SafeCount / 3ULL)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_vertices exceeds safe 32-bit limit"});
  auto off_bytes = ::barygrad::detail::checked_mul_size(num_vertices + 1, sizeof(uint32_t), "vtx2idx_offset");
  auto vec_bytes = ::barygrad::detail::checked_mul_size(num_vertices * 3ULL, sizeof(float), "vec3");
  if (!off_bytes) return std::unexpected(off_bytes.error());
  if (!vec_bytes) return std::unexpected(vec_bytes.error());

  auto b_off = validate_dev_buf(ctx, &vtx2idx_offset, *off_bytes, "vtx2idx_offset");
  auto b_nbr = validate_dev_buf(ctx, &idx2vtx, 0ULL, "idx2vtx");
  auto b_in = validate_dev_buf(ctx, &in_vec3, *vec_bytes, "in_vec3");
  auto b_out = validate_dev_buf(ctx, &out_vec3, *vec_bytes, "out_vec3");
  if (!b_off) return std::unexpected(b_off.error());
  if (!b_nbr) return std::unexpected(b_nbr.error());
  if (!b_in) return std::unexpected(b_in.error());
  if (!b_out) return std::unexpected(b_out.error());

  if (num_vertices == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, num_vertices); !ok)
    return ok;
  auto *impl = ctx.impl();
  auto *dev = impl->device.Get();
  auto *cmd = impl->cmd_list.Get();

  auto d_dummy = resolve_dummy_uav(impl, 16ULL);
  if (!d_dummy) return std::unexpected(d_dummy.error());

  LaplacianMulCb cb_data{};
  cb_data.num_vertices = static_cast<uint32_t>(num_vertices);
  cb_data.mode = 0u;
  auto *cb = impl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate LaplacianMul CBV"});

  transition(cmd, **b_off, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **b_nbr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **b_in, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **b_out);

  cmd->SetPipelineState(impl->pso(ShaderId::LaplacianMul));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_off)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*b_nbr)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, (*b_in)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, (*d_dummy)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_out)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*d_dummy)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);

  return end_gpu_op(ctx);
}

struct GpuLaplacianRegularizer::Impl
{
  ID3D12Device *owner_device = nullptr;
  std::size_t num_vertices = 0;
  float initial_area = 0.0f;
  DeviceBuffer d_offsets;
  DeviceBuffer d_neighbors;
  DeviceBuffer d_initial_lap;
};

GpuLaplacianRegularizer::GpuLaplacianRegularizer() noexcept = default;
GpuLaplacianRegularizer::GpuLaplacianRegularizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GpuLaplacianRegularizer::~GpuLaplacianRegularizer() = default;
GpuLaplacianRegularizer::GpuLaplacianRegularizer(GpuLaplacianRegularizer &&) noexcept = default;
GpuLaplacianRegularizer &GpuLaplacianRegularizer::operator=(GpuLaplacianRegularizer &&) noexcept = default;

std::size_t GpuLaplacianRegularizer::num_vertices() const noexcept { return impl_ ? impl_->num_vertices : 0; }
float GpuLaplacianRegularizer::initial_surface_area() const noexcept { return impl_ ? impl_->initial_area : 0.0f; }
bool GpuLaplacianRegularizer::valid() const noexcept { return impl_ != nullptr; }

Result<GpuLaplacianRegularizer> GpuLaplacianRegularizer::create(
    Context &ctx,
    const MeshView &initial_mesh)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  auto cpu_reg = cpu::LaplacianRegularizer::create(initial_mesh);
  if (!cpu_reg)
    return std::unexpected(cpu_reg.error());

  auto impl = std::make_unique<Impl>();
  impl->owner_device = ctx.impl()->device.Get();
  impl->num_vertices = cpu_reg->num_vertices();
  impl->initial_area = cpu_reg->initial_surface_area();

  auto r_off = DeviceBuffer::from_span(ctx, std::span<const uint32_t>(cpu_reg->csr().vtx2idx_offset));
  if (!r_off) return std::unexpected(r_off.error());
  impl->d_offsets = std::move(*r_off);

  const uint32_t dummy_nbr = 0u;
  auto nbr_span = cpu_reg->csr().idx2vtx.empty()
                      ? std::span<const uint32_t>(&dummy_nbr, 1)
                      : std::span<const uint32_t>(cpu_reg->csr().idx2vtx);
  auto r_nbr = DeviceBuffer::from_span(ctx, nbr_span);
  if (!r_nbr) return std::unexpected(r_nbr.error());
  impl->d_neighbors = std::move(*r_nbr);

  const float dummy_lap[3] = {0.0f, 0.0f, 0.0f};
  auto lap_span = cpu_reg->initial_laplacian().empty()
                      ? std::span<const float>(dummy_lap, 3)
                      : cpu_reg->initial_laplacian();
  auto r_lap = DeviceBuffer::from_span(ctx, lap_span);
  if (!r_lap) return std::unexpected(r_lap.error());
  impl->d_initial_lap = std::move(*r_lap);

  return GpuLaplacianRegularizer(std::move(impl));
}

Result<void> GpuLaplacianRegularizer::forward_backward_gpu(
    Context &ctx,
    const DeviceBuffer &d_positions,
    DeviceBuffer *d_dL_d_positions,
    const LaplacianRegularizerOptions &opts,
    DeviceBuffer *out_loss_scalar,
    bool accumulate_scalar_loss) const
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuLaplacianRegularizer"});
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (impl_->owner_device != ctx.impl()->device.Get())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "GpuLaplacianRegularizer belongs to a different D3D12 Context"});
  if (auto ok = ::barygrad::detail::validate_laplacian_options(opts); !ok)
    return ok;
  if (opts.normalize_by_initial_area && impl_->initial_area <= 1e-20f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Initial mesh surface area is zero for normalize_by_initial_area"});

  const std::size_t nv = impl_->num_vertices;
  const std::size_t pos_bytes = nv * 3ULL * sizeof(float);
  auto b_pos = validate_dev_buf(ctx, &d_positions, pos_bytes, "d_positions");
  if (!b_pos) return std::unexpected(b_pos.error());

  GpuBuffer *b_gpos = nullptr;
  if (d_dL_d_positions != nullptr)
  {
    auto g = validate_dev_buf(ctx, d_dL_d_positions, pos_bytes, "d_dL_d_positions");
    if (!g) return std::unexpected(g.error());
    b_gpos = *g;
  }
  GpuBuffer *b_loss = nullptr;
  if (out_loss_scalar != nullptr)
  {
    auto l = validate_dev_buf(ctx, out_loss_scalar, sizeof(float), "out_loss_scalar");
    if (!l) return std::unexpected(l.error());
    b_loss = *l;
  }

  if (nv == 0 || opts.weight == 0.0f)
  {
    if (b_loss != nullptr && !accumulate_scalar_loss)
    {
      if (auto ok = begin_gpu_op(ctx, 1ULL); !ok) return ok;
      if (auto ok = ctx.impl()->fill_u32(*b_loss, 1ULL, 0u); !ok) return ok;
      return end_gpu_op(ctx);
    }
    return {};
  }

  if (auto ok = begin_gpu_op(ctx, nv * 2ULL); !ok)
    return ok;
  auto *cimpl = ctx.impl();
  auto *dev = cimpl->device.Get();
  auto *cmd = cimpl->cmd_list.Get();

  if (b_loss != nullptr && !accumulate_scalar_loss)
  {
    if (auto ok = cimpl->fill_u32(*b_loss, 1ULL, 0u); !ok)
      return ok;
  }

  auto *d_diff = cimpl->scratch.acquire_default_uav(dev, pos_bytes);
  auto *d_dummy = cimpl->scratch.acquire_default_uav(dev, 16ULL);
  if (!d_diff || !d_dummy)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate GpuLaplacianRegularizer scratch"});
  GpuBuffer *loss_target = (b_loss != nullptr) ? b_loss : d_dummy;

  const double denom = 3.0 * static_cast<double>(nv) *
                       (opts.normalize_by_initial_area ? static_cast<double>(impl_->initial_area) : 1.0);
  const float loss_scale = static_cast<float>(static_cast<double>(opts.weight) / denom);
  const float grad_scale = static_cast<float>((2.0 * static_cast<double>(opts.weight)) / denom);

  LaplacianMulCb cb1{};
  cb1.num_vertices = static_cast<uint32_t>(nv);
  cb1.mode = 1u;
  cb1.scale = loss_scale;
  cb1.accumulate_loss = (b_loss != nullptr) ? 1u : 0u;
  auto *c1 = cimpl->scratch.acquire_cbv(dev, &cb1, sizeof(cb1));
  if (!c1)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate LaplacianMul pass1 CBV"});

  auto *b_off = &impl_->d_offsets.impl()->gpu;
  auto *b_nbr = &impl_->d_neighbors.impl()->gpu;
  auto *b_lap = &impl_->d_initial_lap.impl()->gpu;

  transition(cmd, *b_off, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *b_nbr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **b_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *b_lap, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_diff);
  transition_uav(cmd, *loss_target);

  cmd->SetPipelineState(cimpl->pso(ShaderId::LaplacianMul));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, c1->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, b_off->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, b_nbr->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, (*b_pos)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, b_lap->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_diff->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, loss_target->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);

  if (b_gpos != nullptr)
  {
    LaplacianMulCb cb2{};
    cb2.num_vertices = static_cast<uint32_t>(nv);
    cb2.mode = 2u;
    cb2.scale = grad_scale;
    cb2.accumulate_loss = 0u;
    auto *c2 = cimpl->scratch.acquire_cbv(dev, &cb2, sizeof(cb2));
    if (!c2)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate LaplacianMul pass2 CBV"});

    transition(cmd, *d_diff, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *b_gpos);

    cmd->SetComputeRootConstantBufferView(kRootCbv0, c2->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, b_off->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, b_nbr->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, d_diff->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, b_lap->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, b_gpos->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dummy->gpu_va());
    cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);
    uav_barrier(cmd, b_gpos->resource.Get());
  }

  return end_gpu_op(ctx);
}

Result<float> GpuLaplacianRegularizer::forward_backward(
    Context &ctx,
    std::span<const float> positions,
    std::span<float> dL_d_positions,
    const LaplacianRegularizerOptions &opts) const
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuLaplacianRegularizer"});
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  const std::size_t nv = impl_->num_vertices;
  if (positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions span too small"});
  if (!dL_d_positions.empty() && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (nv == 0)
    return 0.0f;

  auto d_pos = DeviceBuffer::from_span(ctx, positions.subspan(0, nv * 3));
  auto d_loss = DeviceBuffer::create(ctx, sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_loss) return std::unexpected(d_loss.error());

  DeviceBuffer d_gpos;
  DeviceBuffer *gpos_ptr = nullptr;
  if (!dL_d_positions.empty())
  {
    auto r = DeviceBuffer::create(ctx, nv * 3ULL * sizeof(float));
    if (!r) return std::unexpected(r.error());
    d_gpos = std::move(*r);
    gpos_ptr = &d_gpos;
  }

  if (auto ok = forward_backward_gpu(ctx, *d_pos, gpos_ptr, opts, &(*d_loss), false); !ok)
    return std::unexpected(ok.error());

  float scalar_loss = 0.0f;
  if (auto ok = d_loss->download(ctx, std::span<float>(&scalar_loss, 1)); !ok)
    return std::unexpected(ok.error());
  if (gpos_ptr != nullptr)
  {
    std::vector<float> tmp(nv * 3);
    if (auto ok = gpos_ptr->download(ctx, std::span<float>(tmp)); !ok)
      return std::unexpected(ok.error());
    for (std::size_t k = 0; k < nv * 3; ++k)
      dL_d_positions[k] += tmp[k];
  }
  return scalar_loss;
}

Result<void> tri_normals_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    DeviceBuffer &out_normals)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  auto nrm_bytes = ::barygrad::detail::checked_mul_size(mesh.num_triangles * 3ULL, sizeof(float), "out_normals");
  if (!nrm_bytes) return std::unexpected(nrm_bytes.error());
  auto nrm_buf = validate_dev_buf(ctx, &out_normals, *nrm_bytes, "out_normals");
  if (!nrm_buf) return std::unexpected(nrm_buf.error());

  if (mesh.num_triangles == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, mesh.num_triangles); !ok)
    return ok;
  auto *impl = ctx.impl();
  auto *cmd = impl->cmd_list.Get();

  TriNormalsCb cb_data{static_cast<uint32_t>(mesh.num_vertices), static_cast<uint32_t>(mesh.num_triangles), {0u, 0u}};
  auto *cb = impl->scratch.acquire_cbv(impl->device.Get(), &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate TriNormalsFwd CBV"});

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **nrm_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::TriNormalsFwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*nrm_buf)->gpu_va());
  {
    detail::ScopedGpuTs ts(impl, "TriNormalsFwd");
    cmd->Dispatch(dispatch_groups_1d(mesh.num_triangles), 1, 1);
  }

  return end_gpu_op(ctx);
}

Result<void> tri_normals_backward_gpu(
    Context &ctx,
    const GpuMeshView &mesh,
    const DeviceBuffer &dL_d_normals,
    DeviceBuffer &dL_d_positions)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  GpuBuffer *pos_buf = nullptr;
  GpuBuffer *idx_buf = nullptr;
  if (auto ok = validate_gpu_mesh_view(ctx, mesh, &pos_buf, &idx_buf); !ok)
    return ok;

  auto nrm_bytes = ::barygrad::detail::checked_mul_size(mesh.num_triangles * 3ULL, sizeof(float), "dL_d_normals");
  auto pos_bytes = ::barygrad::detail::checked_mul_size(mesh.num_vertices * 3ULL, sizeof(float), "dL_d_positions");
  if (!nrm_bytes) return std::unexpected(nrm_bytes.error());
  if (!pos_bytes) return std::unexpected(pos_bytes.error());

  auto gn_buf = validate_dev_buf(ctx, &dL_d_normals, *nrm_bytes, "dL_d_normals");
  auto gp_buf = validate_dev_buf(ctx, &dL_d_positions, *pos_bytes, "dL_d_positions");
  if (!gn_buf) return std::unexpected(gn_buf.error());
  if (!gp_buf) return std::unexpected(gp_buf.error());

  if (mesh.num_triangles == 0 || mesh.num_vertices == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, mesh.num_triangles); !ok)
    return ok;
  auto *impl = ctx.impl();
  auto *cmd = impl->cmd_list.Get();

  TriNormalsCb cb_data{static_cast<uint32_t>(mesh.num_vertices), static_cast<uint32_t>(mesh.num_triangles), {0u, 0u}};
  auto *cb = impl->scratch.acquire_cbv(impl->device.Get(), &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate TriNormalsBwd CBV"});

  if (auto ok = impl->prepare_grad_accum(mesh.num_vertices * 3ULL, 0ULL); !ok)
    return ok;

  transition(cmd, *pos_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *idx_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **gn_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **gp_buf);

  cmd->SetPipelineState(impl->pso(ShaderId::TriNormalsBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, pos_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, idx_buf->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, (*gn_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*gp_buf)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, impl->grad_accum_0.gpu_va());
  {
    detail::ScopedGpuTs ts(impl, "TriNormalsBwd");
    const std::size_t total_groups = (mesh.num_triangles + 511ULL) / 512ULL;
    const UINT gx = (total_groups <= 65535ULL)
                        ? static_cast<UINT>(std::max<std::size_t>(1, total_groups))
                        : 65535u;
    const UINT gy = (total_groups <= 65535ULL)
                        ? 1u
                        : static_cast<UINT>((total_groups + 65534ULL) / 65535ULL);
    cmd->Dispatch(gx, gy, 1);
  }

  if (auto ok = impl->record_resolve_grad_i64(
          **gp_buf, **gp_buf, static_cast<uint32_t>(mesh.num_vertices * 3ULL), 0u);
      !ok)
    return ok;

  return end_gpu_op(ctx);
}

Result<void> tri_normals(
    Context &ctx,
    const MeshView &mesh,
    std::span<float> out_normals)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  const std::size_t T = mesh.num_triangles();
  if (out_normals.size() < T * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_normals span too small"});
  if (T == 0)
    return {};

  auto d_pos = DeviceBuffer::from_span(ctx, mesh.positions);
  auto d_idx = DeviceBuffer::from_span(ctx, mesh.indices);
  auto d_nrm = DeviceBuffer::create(ctx, T * 3ULL * sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_idx) return std::unexpected(d_idx.error());
  if (!d_nrm) return std::unexpected(d_nrm.error());

  GpuMeshView gm{&(*d_pos), &(*d_idx), mesh.num_vertices(), T};
  if (auto ok = tri_normals_gpu(ctx, gm, *d_nrm); !ok)
    return ok;
  return d_nrm->download(ctx, out_normals.subspan(0, T * 3));
}

Result<void> tri_normals_backward(
    Context &ctx,
    const MeshView &mesh,
    std::span<const float> dL_d_normals,
    std::span<float> dL_d_positions)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  const std::size_t T = mesh.num_triangles();
  const std::size_t V = mesh.num_vertices();
  if (dL_d_normals.size() < T * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_normals span too small"});
  if (dL_d_positions.size() < V * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (T == 0 || V == 0)
    return {};

  auto d_pos = DeviceBuffer::from_span(ctx, mesh.positions);
  auto d_idx = DeviceBuffer::from_span(ctx, mesh.indices);
  auto d_gn = DeviceBuffer::from_span(ctx, dL_d_normals.subspan(0, T * 3));
  auto d_gp = DeviceBuffer::create(ctx, V * 3ULL * sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_idx) return std::unexpected(d_idx.error());
  if (!d_gn) return std::unexpected(d_gn.error());
  if (!d_gp) return std::unexpected(d_gp.error());

  GpuMeshView gm{&(*d_pos), &(*d_idx), V, T};
  if (auto ok = tri_normals_backward_gpu(ctx, gm, *d_gn, *d_gp); !ok)
    return ok;

  std::vector<float> tmp(V * 3);
  if (auto ok = d_gp->download(ctx, std::span<float>(tmp)); !ok)
    return ok;
  for (std::size_t k = 0; k < V * 3; ++k)
    dL_d_positions[k] += tmp[k];
  return {};
}

struct GpuNormalRegularizer::Impl
{
  ID3D12Device *owner_device = nullptr;
  std::size_t num_vertices = 0;
  std::size_t num_triangles = 0;
  DeviceBuffer d_indices;
  DeviceBuffer d_u0;
  DeviceBuffer d_valid_mask;
  DeviceBuffer d_vtx2inc_offset;
  DeviceBuffer d_inc2tri_corner;
  mutable DeviceBuffer d_grad_normals;
};

GpuNormalRegularizer::GpuNormalRegularizer() noexcept = default;
GpuNormalRegularizer::GpuNormalRegularizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GpuNormalRegularizer::~GpuNormalRegularizer() = default;
GpuNormalRegularizer::GpuNormalRegularizer(GpuNormalRegularizer &&) noexcept = default;
GpuNormalRegularizer &GpuNormalRegularizer::operator=(GpuNormalRegularizer &&) noexcept = default;

std::size_t GpuNormalRegularizer::num_vertices() const noexcept { return impl_ ? impl_->num_vertices : 0; }
std::size_t GpuNormalRegularizer::num_triangles() const noexcept { return impl_ ? impl_->num_triangles : 0; }
bool GpuNormalRegularizer::valid() const noexcept { return impl_ != nullptr; }

Result<GpuNormalRegularizer> GpuNormalRegularizer::create(
    Context &ctx,
    const MeshView &initial_mesh,
    float init_eps)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  auto cpu_reg = cpu::NormalRegularizer::create(initial_mesh, init_eps);
  if (!cpu_reg)
    return std::unexpected(cpu_reg.error());

  auto impl = std::make_unique<Impl>();
  impl->owner_device = ctx.impl()->device.Get();
  impl->num_vertices = cpu_reg->num_vertices();
  impl->num_triangles = cpu_reg->num_triangles();

  const uint32_t dummy_idx[3] = {0u, 0u, 0u};
  const float dummy_f3[3] = {0.0f, 0.0f, 0.0f};
  auto idx_span = (impl->num_triangles == 0) ? std::span<const uint32_t>(dummy_idx, 3) : initial_mesh.indices;
  auto u0_span = (impl->num_triangles == 0) ? std::span<const float>(dummy_f3, 3) : cpu_reg->initial_unit_normals();
  auto mask_span = (impl->num_triangles == 0) ? std::span<const float>(dummy_f3, 1) : cpu_reg->valid_mask();
  auto inc_off_span = cpu_reg->vtx2inc_offset().empty()
                          ? std::span<const uint32_t>(dummy_idx, 1)
                          : cpu_reg->vtx2inc_offset();
  auto inc_ent_span = (impl->num_triangles == 0)
                          ? std::span<const uint32_t>(dummy_idx, 1)
                          : cpu_reg->inc2tri_corner();

  auto r_i = DeviceBuffer::from_span(ctx, idx_span);
  auto r_u = DeviceBuffer::from_span(ctx, u0_span);
  auto r_m = DeviceBuffer::from_span(ctx, mask_span);
  auto r_vo = DeviceBuffer::from_span(ctx, inc_off_span);
  auto r_ve = DeviceBuffer::from_span(ctx, inc_ent_span);
  auto r_gn = DeviceBuffer::create(ctx, std::max<std::size_t>(1ULL, impl->num_triangles) * 3ULL * sizeof(float));
  if (!r_i) return std::unexpected(r_i.error());
  if (!r_u) return std::unexpected(r_u.error());
  if (!r_m) return std::unexpected(r_m.error());
  if (!r_vo) return std::unexpected(r_vo.error());
  if (!r_ve) return std::unexpected(r_ve.error());
  if (!r_gn) return std::unexpected(r_gn.error());
  impl->d_indices = std::move(*r_i);
  impl->d_u0 = std::move(*r_u);
  impl->d_valid_mask = std::move(*r_m);
  impl->d_vtx2inc_offset = std::move(*r_vo);
  impl->d_inc2tri_corner = std::move(*r_ve);
  impl->d_grad_normals = std::move(*r_gn);

  return GpuNormalRegularizer(std::move(impl));
}

Result<void> GpuNormalRegularizer::forward_backward_gpu(
    Context &ctx,
    const DeviceBuffer &d_positions,
    DeviceBuffer *d_dL_d_positions,
    const NormalRegularizerOptions &opts,
    DeviceBuffer *out_loss_scalar,
    bool accumulate_scalar_loss) const
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuNormalRegularizer"});
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (impl_->owner_device != ctx.impl()->device.Get())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "GpuNormalRegularizer belongs to a different D3D12 Context"});
  if (auto ok = ::barygrad::detail::validate_normal_options(opts); !ok)
    return ok;

  const std::size_t nv = impl_->num_vertices;
  const std::size_t nt = impl_->num_triangles;
  auto b_pos = validate_dev_buf(ctx, &d_positions, nv * 3ULL * sizeof(float), "d_positions");
  if (!b_pos) return std::unexpected(b_pos.error());

  GpuBuffer *b_gpos = nullptr;
  if (d_dL_d_positions != nullptr)
  {
    auto g = validate_dev_buf(ctx, d_dL_d_positions, nv * 3ULL * sizeof(float), "d_dL_d_positions");
    if (!g) return std::unexpected(g.error());
    b_gpos = *g;
  }
  GpuBuffer *b_loss = nullptr;
  if (out_loss_scalar != nullptr)
  {
    auto l = validate_dev_buf(ctx, out_loss_scalar, sizeof(float), "out_loss_scalar");
    if (!l) return std::unexpected(l.error());
    b_loss = *l;
  }

  if (nt == 0 || nv == 0 || opts.weight == 0.0f)
  {
    if (b_loss != nullptr && !accumulate_scalar_loss)
    {
      if (auto ok = begin_gpu_op(ctx, 1ULL); !ok) return ok;
      if (auto ok = ctx.impl()->fill_u32(*b_loss, 1ULL, 0u); !ok) return ok;
      return end_gpu_op(ctx);
    }
    return {};
  }

  const uint64_t work_units = static_cast<uint64_t>(nt) + ((b_gpos != nullptr) ? static_cast<uint64_t>(nv) : 0ULL);
  if (auto ok = begin_gpu_op(ctx, work_units); !ok)
    return ok;
  auto *cimpl = ctx.impl();
  auto *dev = cimpl->device.Get();
  auto *cmd = cimpl->cmd_list.Get();

  if (b_loss != nullptr && !accumulate_scalar_loss)
  {
    if (auto ok = cimpl->fill_u32(*b_loss, 1ULL, 0u); !ok)
      return ok;
  }

  auto *d_dummy = cimpl->scratch.acquire_default_uav(dev, 16ULL);
  if (!d_dummy)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate GpuNormalRegularizer scratch"});

  GpuBuffer *loss_target = (b_loss != nullptr) ? b_loss : d_dummy;
  auto *b_gn = &impl_->d_grad_normals.impl()->gpu;
  GpuBuffer *gn_target = (b_gpos != nullptr) ? b_gn : d_dummy;

  NormalRegCb cb_data{};
  cb_data.num_vertices = static_cast<uint32_t>(nv);
  cb_data.num_triangles = static_cast<uint32_t>(nt);
  cb_data.weight_inv_3T = static_cast<float>(static_cast<double>(opts.weight) / (3.0 * static_cast<double>(nt)));
  cb_data.eps = opts.eps;
  cb_data.accumulate_loss = (b_loss != nullptr) ? 1u : 0u;
  cb_data.write_grad = (b_gpos != nullptr) ? 2u : 0u;
  auto *cb = cimpl->scratch.acquire_cbv(dev, &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate NormalRegFwdBwd CBV"});

  auto *b_idx = &impl_->d_indices.impl()->gpu;
  auto *b_u0 = &impl_->d_u0.impl()->gpu;
  auto *b_mask = &impl_->d_valid_mask.impl()->gpu;

  transition(cmd, **b_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *b_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *b_u0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, *b_mask, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, *d_dummy);
  transition_uav(cmd, *loss_target);
  transition_uav(cmd, *gn_target);

  cmd->SetPipelineState(cimpl->pso(ShaderId::NormalRegFwdBwd));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_pos)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, b_idx->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv2, b_u0->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv3, b_mask->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dummy->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, loss_target->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, gn_target->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(nt), 1, 1);

  if (b_gpos != nullptr)
  {
    TriNormalsCb cb_gather{static_cast<uint32_t>(nv), static_cast<uint32_t>(nt), {0u, 0u}};
    auto *cbg = cimpl->scratch.acquire_cbv(dev, &cb_gather, sizeof(cb_gather));
    if (!cbg)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate NormalRegGatherBwd CBV"});

    auto *b_vo = &impl_->d_vtx2inc_offset.impl()->gpu;
    auto *b_ve = &impl_->d_inc2tri_corner.impl()->gpu;
    transition(cmd, *b_gn, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *b_vo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *b_ve, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, *b_gpos);

    cmd->SetPipelineState(cimpl->pso(ShaderId::NormalRegGatherBwd));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cbg->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_pos)->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, b_idx->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, b_vo->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, b_ve->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, b_gn->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, b_gpos->gpu_va());
    cmd->Dispatch(dispatch_groups_1d(nv), 1, 1);
    uav_barrier(cmd, b_gpos->resource.Get());
  }

  return end_gpu_op(ctx);
}

Result<float> GpuNormalRegularizer::forward_backward(
    Context &ctx,
    std::span<const float> positions,
    std::span<float> dL_d_positions,
    const NormalRegularizerOptions &opts) const
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuNormalRegularizer"});
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  const std::size_t nv = impl_->num_vertices;
  if (positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions span too small"});
  if (!dL_d_positions.empty() && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (nv == 0 || impl_->num_triangles == 0)
    return 0.0f;

  auto d_pos = DeviceBuffer::from_span(ctx, positions.subspan(0, nv * 3));
  auto d_loss = DeviceBuffer::create(ctx, sizeof(float));
  if (!d_pos) return std::unexpected(d_pos.error());
  if (!d_loss) return std::unexpected(d_loss.error());

  DeviceBuffer d_gpos;
  DeviceBuffer *gpos_ptr = nullptr;
  if (!dL_d_positions.empty())
  {
    auto r = DeviceBuffer::create(ctx, nv * 3ULL * sizeof(float));
    if (!r) return std::unexpected(r.error());
    d_gpos = std::move(*r);
    gpos_ptr = &d_gpos;
  }

  if (auto ok = forward_backward_gpu(ctx, *d_pos, gpos_ptr, opts, &(*d_loss), false); !ok)
    return std::unexpected(ok.error());

  float scalar_loss = 0.0f;
  if (auto ok = d_loss->download(ctx, std::span<float>(&scalar_loss, 1)); !ok)
    return std::unexpected(ok.error());
  if (gpos_ptr != nullptr)
  {
    std::vector<float> tmp(nv * 3);
    if (auto ok = gpos_ptr->download(ctx, std::span<float>(tmp)); !ok)
      return std::unexpected(ok.error());
    for (std::size_t k = 0; k < nv * 3; ++k)
      dL_d_positions[k] += tmp[k];
  }
  return scalar_loss;
}

Result<DeviceBuffer> create_uniform_adam_state_gpu(Context &ctx)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  return DeviceBuffer::create(ctx, kUniformAdamStateBytes);
}

Result<UniformAdamStateInfo> read_uniform_adam_state(
    Context &ctx,
    const DeviceBuffer &state_buf)
{
  if (auto ok = require_valid_host_op(ctx); !ok)
    return std::unexpected(ok.error());
  if (auto b = validate_dev_buf(ctx, &state_buf, kUniformAdamStateBytes, "state_buf"); !b)
    return std::unexpected(b.error());
  std::array<uint32_t, 8> words{};
  if (auto ok = state_buf.download(ctx, std::span<uint32_t>(words)); !ok)
    return std::unexpected(ok.error());
  return UniformAdamStateInfo{words[0], words[1]};
}

Result<void> uniform_adam_step_gpu(
    Context &ctx,
    DeviceBuffer &params,
    DeviceBuffer &grads,
    DeviceBuffer &g1,
    DeviceBuffer &g2,
    DeviceBuffer &state_buf,
    std::size_t num_floats,
    const UniformAdamOptions &opts,
    float lr_override,
    bool zero_grad)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_uniform_adam_options(opts); !ok)
    return ok;
  if (!std::isfinite(lr_override))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "lr_override must be finite"});
  if (num_floats > ::barygrad::detail::kMaxUint32SafeCount)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_floats exceeds safe 32-bit limit"});
  if ((num_floats % opts.vector_dim) != 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_floats must be divisible by vector_dim"});

  const std::size_t num_elems = num_floats / opts.vector_dim;
  auto p_bytes = ::barygrad::detail::checked_mul_size(num_floats, sizeof(float), "params");
  auto g2_bytes = ::barygrad::detail::checked_mul_size(num_elems, sizeof(float), "g2");
  if (!p_bytes) return std::unexpected(p_bytes.error());
  if (!g2_bytes) return std::unexpected(g2_bytes.error());

  auto b_p = validate_dev_buf(ctx, &params, *p_bytes, "params");
  auto b_g = validate_dev_buf(ctx, &grads, *p_bytes, "grads");
  auto b_g1 = validate_dev_buf(ctx, &g1, *p_bytes, "g1");
  auto b_g2 = validate_dev_buf(ctx, &g2, *g2_bytes, "g2");
  auto b_st = validate_dev_buf(ctx, &state_buf, kUniformAdamStateBytes, "state_buf");
  if (!b_p) return std::unexpected(b_p.error());
  if (!b_g) return std::unexpected(b_g.error());
  if (!b_g1) return std::unexpected(b_g1.error());
  if (!b_g2) return std::unexpected(b_g2.error());
  if (!b_st) return std::unexpected(b_st.error());

  if (num_floats == 0)
    return {};

  if (auto ok = begin_gpu_op(ctx, num_floats); !ok)
    return ok;
  auto *impl = ctx.impl();
  auto *cmd = impl->cmd_list.Get();

  UniformAdamCb cb_data{};
  cb_data.num_elements = static_cast<uint32_t>(num_elems);
  cb_data.vector_dim = opts.vector_dim;
  cb_data.policy = static_cast<uint32_t>(opts.non_finite_policy);
  cb_data.zero_grad = zero_grad ? 1u : 0u;
  cb_data.lr = (lr_override >= 0.0f) ? lr_override : opts.lr;
  cb_data.beta1 = opts.beta1;
  cb_data.beta2 = opts.beta2;
  cb_data.eps = opts.eps;
  cb_data.om_b1 = static_cast<float>(1.0 - static_cast<double>(opts.beta1));
  cb_data.om_b2 = static_cast<float>(1.0 - static_cast<double>(opts.beta2));
  auto *cb = impl->scratch.acquire_cbv(impl->device.Get(), &cb_data, sizeof(cb_data));
  if (!cb)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate uniform_adam_step_gpu CBV"});

  // 1. Reduce global max candidate g2 and check non-finite gradients
  transition(cmd, **b_g, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(cmd, **b_g2, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **b_st);
  cmd->SetPipelineState(impl->pso(ShaderId::UniformAdamReduce));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_g)->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv1, (*b_g2)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_st)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(num_elems), 1, 1);
  uav_barrier(cmd, (*b_st)->resource.Get());

  // 2. Step state on GPU (1x1x1)
  cmd->SetPipelineState(impl->pso(ShaderId::UniformAdamStepState));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_st)->gpu_va());
  cmd->Dispatch(1, 1, 1);
  uav_barrier(cmd, (*b_st)->resource.Get());

  // 3. Apply moments & update params
  transition(cmd, **b_st, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition_uav(cmd, **b_p);
  transition_uav(cmd, **b_g);
  transition_uav(cmd, **b_g1);
  transition_uav(cmd, **b_g2);
  cmd->SetPipelineState(impl->pso(ShaderId::UniformAdamApply));
  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb->gpu_va());
  cmd->SetComputeRootShaderResourceView(kRootSrv0, (*b_st)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav0, (*b_p)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav1, (*b_g)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav2, (*b_g1)->gpu_va());
  cmd->SetComputeRootUnorderedAccessView(kRootUav3, (*b_g2)->gpu_va());
  cmd->Dispatch(dispatch_groups_1d(num_elems), 1, 1);
  uav_barrier(cmd, (*b_p)->resource.Get());
  uav_barrier(cmd, (*b_g)->resource.Get());

  return end_gpu_op(ctx);
}

} // namespace barygrad::d3d12

#endif // _WIN32
