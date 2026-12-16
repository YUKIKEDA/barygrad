#include "barygrad/cpu/ops.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

[[nodiscard]] Result<double> eval_loss_term(
    Resolution res,
    int num_channels,
    std::span<const float> pred,
    std::span<const float> target,
    std::span<float> out_grad,
    const LossTermConfig &cfg,
    const GeometryBuffer *geom,
    bool pred_from_geom_sil = false)
{
  const std::size_t n_pixels = res.num_pixels();
  const std::size_t C = static_cast<std::size_t>(num_channels);
  const std::size_t total = n_pixels * C;

  const bool needs_geom = cfg.foreground_only ||
                          cfg.denominator == LossDenominator::ForegroundPixels ||
                          pred_from_geom_sil;
  if (needs_geom)
  {
    if (geom == nullptr)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "GeometryBuffer is required for foreground mask / denominator / silhouette"});
    if (geom->resolution.width != res.width || geom->resolution.height != res.height ||
        geom->pixels.size() != n_pixels)
    {
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer resolution mismatch in loss"});
    }
  }

  std::size_t fg_count = 0;
  if (cfg.denominator == LossDenominator::ForegroundPixels)
  {
    for (std::size_t p = 0; p < n_pixels; ++p)
    {
      if (geom->pixels[p].tri_id != 0)
        ++fg_count;
    }
  }

  double denom = 1.0;
  switch (cfg.denominator)
  {
  case LossDenominator::AllPixels:
    denom = static_cast<double>(n_pixels);
    break;
  case LossDenominator::AllElements:
    denom = static_cast<double>(total);
    break;
  case LossDenominator::ForegroundPixels:
    denom = static_cast<double>(fg_count);
    break;
  case LossDenominator::Sum:
    denom = 1.0;
    break;
  }

  if (cfg.weight == 0.0f || denom <= 0.0)
  {
    if (!out_grad.empty())
      std::fill_n(out_grad.data(), total, 0.0f);
    return 0.0;
  }

  const float scale = static_cast<float>(static_cast<double>(cfg.weight) / denom);
  const bool is_l1 = (cfg.kind == LossKind::L1);
  double loss_sum = 0.0;

  for (std::size_t p = 0; p < n_pixels; ++p)
  {
    const bool is_fg = (geom != nullptr) ? (geom->pixels[p].tri_id != 0) : true;
    const bool active = !cfg.foreground_only || is_fg;
    const std::size_t base = p * C;

    if (!active)
    {
      if (!out_grad.empty())
      {
        for (std::size_t c = 0; c < C; ++c)
          out_grad[base + c] = 0.0f;
      }
      continue;
    }

    for (std::size_t c = 0; c < C; ++c)
    {
      const std::size_t idx = base + c;
      const float pv = pred_from_geom_sil ? (is_fg ? 1.0f : 0.0f) : pred[idx];
      const float diff = pv - target[idx];
      if (is_l1)
      {
        loss_sum += static_cast<double>(std::fabs(diff)) * (static_cast<double>(cfg.weight) / denom);
        if (!out_grad.empty())
        {
          out_grad[idx] = (diff > 0.0f) ? scale : ((diff < 0.0f) ? -scale : 0.0f);
        }
      }
      else
      {
        loss_sum += static_cast<double>(diff) * static_cast<double>(diff) *
                    (static_cast<double>(cfg.weight) / denom);
        if (!out_grad.empty())
        {
          out_grad[idx] = 2.0f * scale * diff;
        }
      }
    }
  }
  return loss_sum;
}

} // namespace

Result<float> loss(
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
  if (auto ok = validate_resolution_channels(res, num_channels); !ok)
    return std::unexpected(ok.error());
  const LossTermConfig cfg{true, kind, denominator, weight, foreground_only};
  if (auto ok = validate_loss_term_config(cfg); !ok)
    return std::unexpected(ok.error());

  const std::size_t total = res.num_pixels() * static_cast<std::size_t>(num_channels);
  if (pred.size() < total || target.size() < total)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "pred/target span too small"});
  if (!out_grad.empty() && out_grad.size() < total)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_grad span too small"});

  auto val = eval_loss_term(res, num_channels, pred, target, out_grad, cfg, geom, false);
  if (!val)
    return std::unexpected(val.error());
  return static_cast<float>(*val);
}

Result<float> composite_loss(
    const CompositeLossInput &in,
    const CompositeLossOptions &opts,
    CompositeLossGradOutput out_grad)
{
  if (!in.resolution.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid CompositeLossInput resolution"});
  if (auto ok = validate_composite_loss_options(opts); !ok)
    return std::unexpected(ok.error());

  const std::size_t n_pixels = in.resolution.num_pixels();
  double total_loss = 0.0;

  if (opts.image.enabled)
  {
    if (auto ok = validate_resolution_channels(in.resolution, in.image_channels); !ok)
      return std::unexpected(ok.error());
    const std::size_t total_img = n_pixels * static_cast<std::size_t>(in.image_channels);
    if (in.pred_image.size() < total_img || in.target_image.size() < total_img)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput image span too small"});
    if (!out_grad.dL_d_image.empty() && out_grad.dL_d_image.size() < total_img)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_image span too small"});
    auto val = eval_loss_term(
        in.resolution, in.image_channels, in.pred_image, in.target_image,
        out_grad.dL_d_image, opts.image, in.geom, false);
    if (!val)
      return std::unexpected(val.error());
    total_loss += *val;
  }
  else if (!out_grad.dL_d_image.empty())
  {
    if (in.image_channels > 0)
    {
      const std::size_t total_img = n_pixels * static_cast<std::size_t>(in.image_channels);
      if (out_grad.dL_d_image.size() < total_img)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_image span too small"});
      std::fill_n(out_grad.dL_d_image.data(), total_img, 0.0f);
    }
    else
    {
      std::fill(out_grad.dL_d_image.begin(), out_grad.dL_d_image.end(), 0.0f);
    }
  }

  if (opts.depth.enabled)
  {
    if (in.geom == nullptr)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "CompositeLossInput::geom is required when depth loss is enabled"});
    if (in.geom->resolution.width != in.resolution.width ||
        in.geom->resolution.height != in.resolution.height ||
        in.geom->pixels.size() != n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput::geom resolution mismatch"});
    if (in.target_depth.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput::target_depth span too small"});
    if (!out_grad.dL_d_depth.empty() && out_grad.dL_d_depth.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_depth span too small"});

    std::vector<float> pred_depth(n_pixels);
    for (std::size_t p = 0; p < n_pixels; ++p)
      pred_depth[p] = in.geom->pixels[p].depth;

    auto val = eval_loss_term(
        in.resolution, 1, pred_depth, in.target_depth,
        out_grad.dL_d_depth, opts.depth, in.geom, false);
    if (!val)
      return std::unexpected(val.error());
    total_loss += *val;
  }
  else if (!out_grad.dL_d_depth.empty())
  {
    if (out_grad.dL_d_depth.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_depth span too small"});
    std::fill_n(out_grad.dL_d_depth.data(), n_pixels, 0.0f);
  }

  if (opts.silhouette.enabled)
  {
    const bool use_geom_sil = in.pred_silhouette.empty();
    if (!use_geom_sil && in.pred_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput::pred_silhouette span too small"});
    if (in.target_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossInput::target_silhouette span too small"});
    if (!out_grad.dL_d_silhouette.empty() && out_grad.dL_d_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_silhouette span too small"});

    auto val = eval_loss_term(
        in.resolution, 1, in.pred_silhouette, in.target_silhouette,
        out_grad.dL_d_silhouette, opts.silhouette, in.geom, use_geom_sil);
    if (!val)
      return std::unexpected(val.error());
    total_loss += *val;
  }
  else if (!out_grad.dL_d_silhouette.empty())
  {
    if (out_grad.dL_d_silhouette.size() < n_pixels)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "CompositeLossGradOutput::dL_d_silhouette span too small"});
    std::fill_n(out_grad.dL_d_silhouette.data(), n_pixels, 0.0f);
  }

  return static_cast<float>(total_loss);
}

} // namespace barygrad::cpu
