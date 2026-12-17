#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#ifdef BARYGRAD_HAS_D3D12

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace
{

using namespace barygrad;

[[nodiscard]] Mat4 make_perspective(float fov_y_rad, float aspect, float zn, float zf) noexcept
{
  const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
  const float nf = 1.0f / (zn - zf);
  return Mat4{
      f / aspect, 0.0f, 0.0f, 0.0f,
      0.0f, f, 0.0f, 0.0f,
      0.0f, 0.0f, (zf + zn) * nf, -1.0f,
      0.0f, 0.0f, (2.0f * zf * zn) * nf, 0.0f};
}

[[nodiscard]] Mat4 mul_mat4(const Mat4 &a, const Mat4 &b) noexcept
{
  Mat4 r{};
  for (int c = 0; c < 4; ++c)
  {
    for (int r_idx = 0; r_idx < 4; ++r_idx)
    {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k)
        s += a[k * 4 + r_idx] * b[c * 4 + k];
      r[c * 4 + r_idx] = s;
    }
  }
  return r;
}

[[nodiscard]] Mat4 make_look_at_z_cam(float eye_z) noexcept
{
  return Mat4{
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, -eye_z, 1.0f};
}

void append_closed_pillow_shell(
    std::vector<float> &positions,
    std::vector<uint32_t> &indices,
    float half_xy,
    float z_back,
    float z_front,
    int grid_n,
    float bulge_amp)
{
  const int stride = grid_n + 1;
  const uint32_t front_base = static_cast<uint32_t>(positions.size() / 3);
  const auto push_grid = [&](float z_plane, float sign_z)
  {
    for (int r = 0; r <= grid_n; ++r)
    {
      const float v = -1.0f + 2.0f * static_cast<float>(r) / static_cast<float>(grid_n);
      const float y = half_xy * v;
      for (int c = 0; c <= grid_n; ++c)
      {
        const float u = -1.0f + 2.0f * static_cast<float>(c) / static_cast<float>(grid_n);
        const float x = half_xy * u;
        const float t = std::max(0.0f, 1.0f - (x * x + y * y) / 1.10f);
        positions.push_back(x);
        positions.push_back(y);
        positions.push_back(z_plane + sign_z * bulge_amp * t * t);
      }
    }
  };
  push_grid(z_front, 1.0f);
  const uint32_t back_base = static_cast<uint32_t>(positions.size() / 3);
  push_grid(z_back, -1.0f);

  const auto f_v = [front_base, stride](int r, int c) -> uint32_t
  {
    return front_base + static_cast<uint32_t>(r * stride + c);
  };
  const auto b_v = [back_base, stride](int r, int c) -> uint32_t
  {
    return back_base + static_cast<uint32_t>(r * stride + c);
  };

  for (int r = 0; r < grid_n; ++r)
  {
    for (int c = 0; c < grid_n; ++c)
    {
      indices.insert(indices.end(), {f_v(r, c), f_v(r, c + 1), f_v(r + 1, c + 1)});
      indices.insert(indices.end(), {f_v(r, c), f_v(r + 1, c + 1), f_v(r + 1, c)});
      indices.insert(indices.end(), {b_v(r, c), b_v(r + 1, c + 1), b_v(r, c + 1)});
      indices.insert(indices.end(), {b_v(r, c), b_v(r + 1, c), b_v(r + 1, c + 1)});
    }
  }
  for (int i = 0; i < grid_n; ++i)
  {
    indices.insert(indices.end(), {f_v(0, i), b_v(0, i), b_v(0, i + 1)});
    indices.insert(indices.end(), {f_v(0, i), b_v(0, i + 1), f_v(0, i + 1)});
    indices.insert(indices.end(), {f_v(i, grid_n), b_v(i, grid_n), b_v(i + 1, grid_n)});
    indices.insert(indices.end(), {f_v(i, grid_n), b_v(i + 1, grid_n), f_v(i + 1, grid_n)});
    indices.insert(indices.end(), {f_v(grid_n, i), f_v(grid_n, i + 1), b_v(grid_n, i + 1)});
    indices.insert(indices.end(), {f_v(grid_n, i), b_v(grid_n, i + 1), b_v(grid_n, i)});
    indices.insert(indices.end(), {f_v(i, 0), f_v(i + 1, 0), b_v(i + 1, 0)});
    indices.insert(indices.end(), {f_v(i, 0), b_v(i + 1, 0), b_v(i, 0)});
  }
}

void append_screen_quad(
    std::vector<float> &positions,
    std::vector<uint32_t> &indices,
    float sx0,
    float sx1,
    float sy_top,
    float sy_bot,
    float z,
    float eye_z,
    float fov_y_rad,
    uint32_t res_size)
{
  const float half_res = 0.5f * static_cast<float>(res_size);
  const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
  const float scale = (eye_z - z) / (half_res * f);
  const float x0 = (sx0 - half_res) * scale;
  const float x1 = (sx1 - half_res) * scale;
  const float y0 = (half_res - sy_bot) * scale;
  const float y1 = (half_res - sy_top) * scale;
  const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
  positions.insert(positions.end(), {
      x0, y0, z,
      x1, y0, z,
      x1, y1, z,
      x0, y1, z});
  indices.insert(indices.end(), {
      base + 0u, base + 1u, base + 2u,
      base + 0u, base + 2u, base + 3u});
}

void append_quad(
    std::vector<float> &positions,
    std::vector<uint32_t> &indices,
    float x0, float y0, float x1, float y1, float z)
{
  const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
  positions.insert(positions.end(), {
      x0, y0, z,
      x1, y0, z,
      x1, y1, z,
      x0, y1, z});
  indices.insert(indices.end(), {
      base + 0u, base + 1u, base + 2u,
      base + 0u, base + 2u, base + 3u});
}

[[nodiscard]] float compute_image_mse_loss(
    d3d12::Optimizer &opt,
    std::span<const float> pos,
    std::span<const float> target_img)
{
  EXPECT_TRUE(opt.write_positions(pos).has_value());
  std::vector<float> pred(target_img.size(), 0.0f);
  EXPECT_TRUE(opt.read_image(pred).has_value());
  double s = 0.0;
  for (std::size_t i = 0; i < target_img.size(); ++i)
  {
    const double d = static_cast<double>(pred[i]) - static_cast<double>(target_img[i]);
    s += d * d;
  }
  return static_cast<float>(s / static_cast<double>(target_img.size()));
}

TEST(OptimizerMultilayerTest, SingleIterationParityAgainstManualHostPipeline)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{32, 32};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(3.0f));

  // Three overlapping quads at distinct depths plus background in layer 3 (K = 4 layers total).
  std::vector<float> init_pos;
  std::vector<uint32_t> indices;
  append_quad(init_pos, indices, -0.82f, -0.77f, 0.79f, 0.84f, 0.35f);
  append_quad(init_pos, indices, -0.68f, -0.73f, 0.71f, 0.66f, 0.00f);
  append_quad(init_pos, indices, -0.57f, -0.62f, 0.61f, 0.56f, -0.40f);
  const std::size_t nv = init_pos.size() / 3;
  const std::vector<float> attrs(nv * 3, 0.5f);

  std::vector<float> target_pos = init_pos;
  for (std::size_t v = 0; v < nv; ++v)
  {
    target_pos[v * 3 + 0] *= 0.96f;
    target_pos[v * 3 + 2] += 0.05f * static_cast<float>((v % 3) + 1);
  }

  constexpr uint32_t kLayers = 4u;
  const std::vector<float> layer_weights{1.0f, 0.5f, 0.25f, 0.125f};

  // Render target multi-layer depths on CPU reference pipeline (DepthPeeler/rasterize_layers + AA).
  std::vector<GeometryBuffer> target_geoms(kLayers);
  ASSERT_TRUE(cpu::rasterize_layers(MeshView{target_pos, indices}, mvp, res, kLayers, target_geoms, opts).has_value());
  std::vector<float> target_depths(static_cast<std::size_t>(kLayers) * n_pixels, 0.0f);
  for (uint32_t k = 0; k < kLayers; ++k)
  {
    ScalarBuffer<float> d_raw;
    ASSERT_TRUE(cpu::extract_depth(target_geoms[k], d_raw).has_value());
    ImageBuffer d_raw_img;
    d_raw_img.resolution = res;
    d_raw_img.num_channels = 1;
    d_raw_img.data = std::move(d_raw.data);
    ImageBuffer d_aa_img;
    ASSERT_TRUE(cpu::antialias(MeshView{target_pos, indices}, mvp, target_geoms[k], d_raw_img, d_aa_img, AntialiasMode::AnalyticalBlend).has_value());
    std::copy(d_aa_img.data.begin(), d_aa_img.data.end(), target_depths.begin() + static_cast<std::size_t>(k) * n_pixels);
  }

  // GPU Optimizer single Adam step.
  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value()) << opt_res.error().message;
  auto &opt = *opt_res;
  ASSERT_TRUE(opt.set_scene(MeshView{init_pos, indices}, VertexAttrView{attrs, 3}, mvp, opts).has_value());
  ASSERT_TRUE(opt.set_target_depth_layers(target_depths, layer_weights).has_value());

  d3d12::OptimizerPipelineConfig cfg = opt.pipeline_config();
  cfg.loss.image.enabled = false;
  cfg.loss.depth.kind = LossKind::L2;
  cfg.loss.depth.weight = 1.0f;
  cfg.loss.depth.denominator = LossDenominator::AllPixels;
  cfg.loss.depth.foreground_only = false;
  cfg.adam = AdamOptions{};
  cfg.enable_parameter_update = true;
  ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

  d3d12::RunOptions rops{};
  rops.learning_rate = 0.02f;
  rops.record_loss_history = true;
  auto run_res = opt.run(1, rops);
  ASSERT_TRUE(run_res.has_value()) << run_res.error().message;

  std::vector<float> gpu_pos(init_pos.size(), 0.0f);
  ASSERT_TRUE(opt.read_positions(gpu_pos).has_value());

  // Manual host forward + backward reference pipeline across all K = 4 layers + CPU Adam step.
  std::vector<GeometryBuffer> host_geoms(kLayers);
  ASSERT_TRUE(cpu::rasterize_layers(MeshView{init_pos, indices}, mvp, res, kLayers, host_geoms, opts).has_value());

  double manual_loss = 0.0;
  std::vector<float> manual_grad(init_pos.size(), 0.0f);
  for (uint32_t k = 0; k < kLayers; ++k)
  {
    ScalarBuffer<float> d_raw;
    ASSERT_TRUE(cpu::extract_depth(host_geoms[k], d_raw).has_value());
    ImageBuffer d_raw_img;
    d_raw_img.resolution = res;
    d_raw_img.num_channels = 1;
    d_raw_img.data = d_raw.data;
    ImageBuffer d_aa_img;
    ASSERT_TRUE(cpu::antialias(MeshView{init_pos, indices}, mvp, host_geoms[k], d_raw_img, d_aa_img, AntialiasMode::AnalyticalBlend).has_value());

    const float *tgt_ptr = target_depths.data() + static_cast<std::size_t>(k) * n_pixels;
    std::vector<float> dL_d_aa(n_pixels, 0.0f);
    const double inv_n = 1.0 / static_cast<double>(n_pixels);
    const double w = static_cast<double>(layer_weights[k]);
    double layer_mse = 0.0;
    for (std::size_t p = 0; p < n_pixels; ++p)
    {
      const double diff = static_cast<double>(d_aa_img.data[p]) - static_cast<double>(tgt_ptr[p]);
      layer_mse += diff * diff * inv_n;
      dL_d_aa[p] = static_cast<float>(w * 2.0 * inv_n * diff);
    }
    manual_loss += w * layer_mse;

    std::vector<float> dL_d_depth_raw(n_pixels, 0.0f);
    ASSERT_TRUE(cpu::antialias_backward(
        MeshView{init_pos, indices}, mvp, host_geoms[k], d_raw_img,
        dL_d_aa, dL_d_depth_raw, manual_grad, AntialiasMode::AnalyticalBlend).has_value());

    RasterizeBackwardInput rb_in{};
    rb_in.dL_d_depth = dL_d_depth_raw;
    ASSERT_TRUE(cpu::rasterize_backward(MeshView{init_pos, indices}, mvp, host_geoms[k], rb_in, manual_grad).has_value());
  }

  std::vector<float> host_pos = init_pos;
  AdamOptions host_adam_opts{};
  host_adam_opts.lr = 0.02f;
  Adam host_adam(init_pos.size(), host_adam_opts);
  ASSERT_TRUE(host_adam.step(host_pos, manual_grad).has_value());

  EXPECT_NEAR(run_res->final_loss, static_cast<float>(manual_loss), 1e-4f);
  float max_pos_diff = 0.0f;
  for (std::size_t i = 0; i < init_pos.size(); ++i)
    max_pos_diff = std::max(max_pos_diff, std::fabs(gpu_pos[i] - host_pos[i]));
  EXPECT_LT(max_pos_diff, 5e-4f);
}

TEST(OptimizerMultilayerTest, NumLayersOneAndValidationChecks)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{16, 16};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(2.5f));

  std::vector<float> pos;
  std::vector<uint32_t> idx;
  append_quad(pos, idx, -0.5f, -0.5f, 0.5f, 0.5f, 0.0f);
  const std::vector<float> attrs(4 * 3, 1.0f);
  const std::vector<float> target_d(n_pixels, 0.4f);

  auto opt_a = d3d12::Optimizer::create(ctx, res, 3);
  auto opt_b = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_a.has_value() && opt_b.has_value());

  // K = 1 multi-layer call vs single-layer set_target_depth equivalence under EdgeGradPassthrough (no depth AA).
  ASSERT_TRUE(opt_a->set_scene(MeshView{pos, idx}, VertexAttrView{attrs, 3}, mvp, opts).has_value());
  ASSERT_TRUE(opt_b->set_scene(MeshView{pos, idx}, VertexAttrView{attrs, 3}, mvp, opts).has_value());
  auto cfg_a = opt_a->pipeline_config();
  cfg_a.loss.image.enabled = false;
  cfg_a.antialias_mode = AntialiasMode::EdgeGradPassthrough;
  ASSERT_TRUE(opt_a->set_pipeline_config(cfg_a).has_value());
  ASSERT_TRUE(opt_a->set_target_depth(target_d, 1.5f).has_value());
  EXPECT_EQ(opt_a->target_depth_layer_count(), 1u);

  const std::vector<float> w_one{1.5f};
  ASSERT_TRUE(opt_b->set_target_depth_layers(target_d, w_one).has_value());
  EXPECT_EQ(opt_b->target_depth_layer_count(), 1u);
  auto cfg_b = opt_b->pipeline_config();
  cfg_b.loss.image.enabled = false;
  cfg_b.antialias_mode = AntialiasMode::EdgeGradPassthrough;
  cfg_b.loss.depth.foreground_only = true; // match single-layer default of set_target_depth
  ASSERT_TRUE(opt_b->set_pipeline_config(cfg_b).has_value());

  const auto r_a = opt_a->run(2, 0.01f);
  const auto r_b = opt_b->run(2, 0.01f);
  ASSERT_TRUE(r_a.has_value() && r_b.has_value());
  EXPECT_NEAR(*r_a, *r_b, 1e-5f);

  cfg_b.antialias_mode = AntialiasMode::AnalyticalBlend;
  ASSERT_TRUE(opt_b->set_pipeline_config(cfg_b).has_value());
  const auto r_aa = opt_b->run(2, 0.01f);
  ASSERT_TRUE(r_aa.has_value());
  EXPECT_LE(*r_aa, *r_b + 0.01f);

  // Validation error checks
  const std::vector<float> bad_size(n_pixels + 3u, 0.0f);
  EXPECT_EQ(opt_b->set_target_depth_layers(bad_size).error().code, ErrorCode::DimensionMismatch);
  EXPECT_EQ(opt_b->set_target_depth_layers(std::span<const float>{}).error().code, ErrorCode::DimensionMismatch);

  const std::vector<float> too_many_layers(33u * n_pixels, 0.0f);
  EXPECT_EQ(opt_b->set_target_depth_layers(too_many_layers).error().code, ErrorCode::InvalidArgument);

  const std::vector<float> bad_weights_len{1.0f, 1.0f};
  EXPECT_EQ(opt_b->set_target_depth_layers(target_d, bad_weights_len).error().code, ErrorCode::DimensionMismatch);

  const std::vector<float> neg_weight{-0.1f};
  EXPECT_EQ(opt_b->set_target_depth_layers(target_d, neg_weight).error().code, ErrorCode::InvalidArgument);

  const std::vector<float> nan_weight{std::numeric_limits<float>::quiet_NaN()};
  EXPECT_EQ(opt_b->set_target_depth_layers(target_d, nan_weight).error().code, ErrorCode::InvalidArgument);

  OverCompositingOptions bad_over{};
  bad_over.enabled = true;
  bad_over.num_layers = 0u;
  EXPECT_EQ(opt_b->set_over_compositing_options(bad_over).error().code, ErrorCode::InvalidArgument);

  bad_over.num_layers = 2u;
  bad_over.alpha_from_vertex_attr = true; // opt_b has 3 attr channels (< 4)
  EXPECT_EQ(opt_b->set_over_compositing_options(bad_over).error().code, ErrorCode::InvalidArgument);

  bad_over.alpha_from_vertex_attr = false;
  bad_over.default_alpha = 1.2f;
  EXPECT_EQ(opt_b->set_over_compositing_options(bad_over).error().code, ErrorCode::InvalidArgument);

  bad_over.default_alpha = 0.5f;
  bad_over.layer_alphas = {0.5f}; // size != num_layers (2)
  EXPECT_EQ(opt_b->set_over_compositing_options(bad_over).error().code, ErrorCode::DimensionMismatch);

  std::vector<float> out_d(n_pixels, 0.0f);
  EXPECT_EQ(opt_b->read_depth_layers(0u, out_d).error().code, ErrorCode::InvalidArgument);
  EXPECT_EQ(opt_b->read_depth_layers(2u, out_d).error().code, ErrorCode::DimensionMismatch);
}

TEST(OptimizerMultilayerTest, OverCompositingForwardBackwardFiniteDiff)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{24, 24};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(3.0f));

  // Part A: alpha_from_vertex_attr = false, K = 3 with opaque middle layer (alpha[1] = 1.0 -> layer 2 receives zero gradient).
  {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    append_screen_quad(pos, idx, 4.13f, 18.63f, 4.62f, 19.12f, 0.35f, 3.0f, 1.0f, res.width);   // layer 0 (vertices 0..3)
    append_screen_quad(pos, idx, 6.13f, 16.63f, 6.62f, 17.12f, 0.00f, 3.0f, 1.0f, res.width);   // layer 1 (vertices 4..7, opaque)
    append_screen_quad(pos, idx, 9.13f, 13.63f, 9.62f, 14.12f, -0.40f, 3.0f, 1.0f, res.width);  // layer 2 (vertices 8..11, fully occluded!)
    const std::vector<float> c0{0.9f, 0.2f, 0.1f};
    const std::vector<float> c1{0.1f, 0.8f, 0.2f};
    const std::vector<float> c2{0.2f, 0.3f, 0.95f};
    std::vector<float> attr;
    for (int v = 0; v < 4; ++v) attr.insert(attr.end(), c0.begin(), c0.end());
    for (int v = 0; v < 4; ++v) attr.insert(attr.end(), c1.begin(), c1.end());
    for (int v = 0; v < 4; ++v) attr.insert(attr.end(), c2.begin(), c2.end());
    // Vary color spatially across vertices of layers 0 and 1 so in-plane vertex shifts produce image gradients.
    attr[0 * 3 + 0] = 0.4f;
    attr[1 * 3 + 1] = 0.7f;
    attr[4 * 3 + 2] = 0.85f;
    attr[6 * 3 + 0] = 0.65f;

    auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
    ASSERT_TRUE(opt_res.has_value());
    auto &opt = *opt_res;
    ASSERT_TRUE(opt.set_scene(MeshView{pos, idx}, VertexAttrView{attr, 3}, mvp, opts).has_value());

    OverCompositingOptions over_opts{};
    over_opts.enabled = true;
    over_opts.num_layers = 3u;
    over_opts.alpha_from_vertex_attr = false;
    over_opts.layer_alphas = {0.4f, 1.0f, 0.75f};
    over_opts.background_color = {0.1f, 0.2f, 0.3f, 0.0f};
    ASSERT_TRUE(opt.set_over_compositing_options(over_opts).has_value());
    EXPECT_EQ(opt.over_compositing_options().num_layers, 3u);

    std::vector<float> img_fwd(n_pixels * 3u, 0.0f);
    ASSERT_TRUE(opt.read_image(img_fwd).has_value());

    // Check corner pixel (background only).
    const std::size_t bg_p = 0u;
    EXPECT_NEAR(img_fwd[bg_p * 3 + 0], 0.1f, 1e-4f);
    EXPECT_NEAR(img_fwd[bg_p * 3 + 1], 0.2f, 1e-4f);
    EXPECT_NEAR(img_fwd[bg_p * 3 + 2], 0.3f, 1e-4f);

    // Target image skewed relative to forward so analytical & FD gradients are non-trivial.
    std::vector<float> target_img(n_pixels * 3u, 0.0f);
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      target_img[i * 3 + 0] = 0.25f;
      target_img[i * 3 + 1] = 0.55f;
      target_img[i * 3 + 2] = 0.80f;
    }
    ASSERT_TRUE(opt.set_target_image(target_img).has_value());

    auto cfg = opt.pipeline_config();
    cfg.loss.image.kind = LossKind::L2;
    cfg.loss.image.weight = 1.0f;
    cfg.loss.image.denominator = LossDenominator::AllElements;
    cfg.enable_parameter_update = false;
    ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

    auto r_over = opt.run(1, 0.01f);
    ASSERT_TRUE(r_over.has_value());
    EXPECT_NEAR(*r_over, compute_image_mse_loss(opt, pos, target_img), 1e-5f);
    std::vector<float> gpu_grad(pos.size(), 0.0f);
    ASSERT_TRUE(opt.gradients_buffer().download(ctx, std::span<float>(gpu_grad)).has_value());

    // Layer 2 (vertices 8..11) is completely occluded behind opaque layer 1 (alpha = 1.0) -> exact 0 gradient.
    for (std::size_t v = 8; v < 12; ++v)
    {
      EXPECT_NEAR(gpu_grad[v * 3 + 0], 0.0f, 1e-6f);
      EXPECT_NEAR(gpu_grad[v * 3 + 1], 0.0f, 1e-6f);
      EXPECT_NEAR(gpu_grad[v * 3 + 2], 0.0f, 1e-6f);
    }

    // Check layer 0 & layer 1 x/y gradients against central finite differences.
    constexpr float kEps = 5e-4f;
    for (std::size_t vi : {0u, 1u, 2u, 4u, 5u, 6u})
    {
      for (std::size_t axis : {0u, 1u})
      {
        const std::size_t idx_f = vi * 3u + axis;
        std::vector<float> p_plus = pos;
        std::vector<float> p_minus = pos;
        p_plus[idx_f] += kEps;
        p_minus[idx_f] -= kEps;
        const float lp = compute_image_mse_loss(opt, p_plus, target_img);
        const float lm = compute_image_mse_loss(opt, p_minus, target_img);
        const float fd = (lp - lm) / (2.0f * kEps);
        EXPECT_NEAR(gpu_grad[idx_f], fd, std::max(5e-4f, 0.12f * std::fabs(fd)));
      }
    }
  }

  // Part B: alpha_from_vertex_attr = true with 4-channel RGBA vertex attributes, K = 2.
  {
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    append_screen_quad(pos, idx, 4.13f, 18.63f, 4.62f, 19.12f, 0.30f, 3.0f, 1.0f, res.width);
    append_screen_quad(pos, idx, 6.13f, 16.63f, 6.62f, 17.12f, -0.20f, 3.0f, 1.0f, res.width);
    const std::vector<float> attr = {
        0.9f, 0.2f, 0.1f, 0.35f,
        0.3f, 0.8f, 0.2f, 0.55f,
        0.8f, 0.7f, 0.3f, 0.70f,
        0.2f, 0.4f, 0.9f, 0.45f,
        0.2f, 0.9f, 0.6f, 0.65f,
        0.7f, 0.2f, 0.8f, 0.50f,
        0.9f, 0.8f, 0.4f, 0.80f,
        0.1f, 0.3f, 0.7f, 0.40f};

    auto opt_res = d3d12::Optimizer::create(ctx, res, 4);
    ASSERT_TRUE(opt_res.has_value());
    auto &opt = *opt_res;
    ASSERT_TRUE(opt.set_scene(MeshView{pos, idx}, VertexAttrView{attr, 4}, mvp, opts).has_value());

    OverCompositingOptions over_opts{};
    over_opts.enabled = true;
    over_opts.num_layers = 2u;
    over_opts.alpha_from_vertex_attr = true;
    over_opts.background_color = {0.05f, 0.10f, 0.15f, 1.0f};
    ASSERT_TRUE(opt.set_over_compositing_options(over_opts).has_value());

    std::vector<float> target_img(n_pixels * 4u, 0.0f);
    for (std::size_t i = 0; i < n_pixels; ++i)
    {
      target_img[i * 4 + 0] = 0.4f;
      target_img[i * 4 + 1] = 0.5f;
      target_img[i * 4 + 2] = 0.6f;
      target_img[i * 4 + 3] = 0.9f;
    }
    ASSERT_TRUE(opt.set_target_image(target_img).has_value());

    auto cfg = opt.pipeline_config();
    cfg.loss.image.kind = LossKind::L2;
    cfg.loss.image.weight = 1.0f;
    cfg.loss.image.denominator = LossDenominator::AllElements;
    cfg.enable_parameter_update = false;
    ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

    auto r_over = opt.run(1, 0.01f);
    ASSERT_TRUE(r_over.has_value());
    EXPECT_NEAR(*r_over, compute_image_mse_loss(opt, pos, target_img), 1e-5f);
    std::vector<float> gpu_grad(pos.size(), 0.0f);
    ASSERT_TRUE(opt.gradients_buffer().download(ctx, std::span<float>(gpu_grad)).has_value());

    constexpr float kEps = 5e-4f;
    for (std::size_t vi : {0u, 1u, 2u, 4u, 5u, 6u})
    {
      for (std::size_t axis : {0u, 1u})
      {
        const std::size_t idx_f = vi * 3u + axis;
        std::vector<float> p_plus = pos;
        std::vector<float> p_minus = pos;
        p_plus[idx_f] += kEps;
        p_minus[idx_f] -= kEps;
        const float lp = compute_image_mse_loss(opt, p_plus, target_img);
        const float lm = compute_image_mse_loss(opt, p_minus, target_img);
        const float fd = (lp - lm) / (2.0f * kEps);
        EXPECT_NEAR(gpu_grad[idx_f], fd, std::max(5e-4f, 0.15f * std::fabs(fd)));
      }
    }
  }
}

TEST(OptimizerMultilayerTest, HollowShellInternalCavityConvergenceSnapshotsAndTimings)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{48, 48};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(0.95f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(2.5f));

  // Component 0: Closed outer pillow shell (half_xy = 2.20, z in [-0.85, +0.85], matches target).
  // Component 1: Closed inner cavity (half_xy = 1.95, z in [-0.35, +0.35], target bulges +-0.22, init is flat).
  std::vector<float> target_pos;
  std::vector<uint32_t> indices;
  append_closed_pillow_shell(target_pos, indices, 2.20f, -0.85f, 0.85f, 8, 0.0f);
  const std::size_t outer_end = target_pos.size() / 3;
  append_closed_pillow_shell(target_pos, indices, 1.95f, -0.35f, 0.35f, 12, 0.22f);
  const std::size_t nv = target_pos.size() / 3;
  const std::vector<float> attrs(nv * 3, 0.5f);

  std::vector<float> init_pos;
  std::vector<uint32_t> init_indices;
  append_closed_pillow_shell(init_pos, init_indices, 2.20f, -0.85f, 0.85f, 8, 0.0f);
  append_closed_pillow_shell(init_pos, init_indices, 1.95f, -0.35f, 0.35f, 12, 0.0f);
  ASSERT_EQ(init_indices, indices);
  ASSERT_EQ(init_pos.size(), target_pos.size());

  constexpr uint32_t kLayers = 4u;
  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value());
  auto &opt = *opt_res;

  // Render ground-truth 4-layer depth maps from target_pos via read_depth_layers().
  ASSERT_TRUE(opt.set_scene(MeshView{target_pos, indices}, VertexAttrView{attrs, 3}, mvp, opts).has_value());
  std::vector<float> target_layers(static_cast<std::size_t>(kLayers) * n_pixels, 0.0f);
  ASSERT_TRUE(opt.read_depth_layers(kLayers, target_layers).has_value());

  // Re-initialize positions to the perturbed initial geometry and configure isolated elastic filter + substeps = 2.
  ASSERT_TRUE(opt.write_positions(init_pos).has_value());
  ASSERT_TRUE(opt.set_target_depth_layers(target_layers).has_value());
  EXPECT_EQ(opt.target_depth_layer_count(), kLayers);

  d3d12::OptimizerPipelineConfig cfg = opt.pipeline_config();
  cfg.loss.image.enabled = false;
  cfg.loss.depth.kind = LossKind::L2;
  cfg.loss.depth.weight = 1.0f;
  cfg.loss.depth.denominator = LossDenominator::AllPixels;
  cfg.loss.depth.foreground_only = false;
  cfg.antialias_mode = AntialiasMode::EdgeGradPassthrough;
  cfg.optimizer_kind = OptimizerKind::UniformAdam;
  cfg.enable_gradient_filter = true;
  cfg.elastic_filter.enabled = true;
  cfg.elastic_filter.method = ElasticFilterMethod::BruteForce;
  cfg.elastic_filter.radius_mode = ElasticRadiusMode::PerVertex;
  cfg.elastic_filter.adaptive_scale = 1.2f;
  cfg.elastic_filter.isolate_connected_components = true;
  cfg.update_substeps = 2u;
  ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

  d3d12::RunOptions rops{};
  rops.learning_rate = 0.03f;
  rops.record_loss_history = true;
  rops.measure_stage_timings = true;
  rops.snapshot_interval = 4;
  rops.snapshot_iterations = {10};
  rops.snapshot_include_last = true;
  rops.capture_depth = true;
  rops.capture_positions = true;

  auto run_res = opt.run(12, rops);
  ASSERT_TRUE(run_res.has_value()) << run_res.error().message;
  ASSERT_EQ(run_res->iterations_completed, 12);
  ASSERT_EQ(run_res->loss_history.size(), 12u);
  EXPECT_LT(run_res->final_loss, run_res->loss_history.front() * 0.35f);

  std::vector<float> final_pos(init_pos.size(), 0.0f);
  ASSERT_TRUE(opt.read_positions(final_pos).has_value());

  // Outer shell stays stationary when connected components are isolated.
  float max_outer_drift = 0.0f;
  for (std::size_t v = 0; v < outer_end * 3; ++v)
    max_outer_drift = std::max(max_outer_drift, std::fabs(final_pos[v] - target_pos[v]));
  EXPECT_LT(max_outer_drift, 1e-5f);

  // Inner cavity converges closer to target cavity.
  auto inner_z_rms = [&](const std::vector<float> &p) -> double
  {
    double s = 0.0;
    for (std::size_t v = outer_end; v < nv; ++v)
    {
      const double d = static_cast<double>(p[v * 3 + 2]) - static_cast<double>(target_pos[v * 3 + 2]);
      s += d * d;
    }
    return std::sqrt(s / static_cast<double>(nv - outer_end));
  };
  auto inner_rms = [&](const std::vector<float> &p) -> double
  {
    double s = 0.0;
    for (std::size_t v = outer_end * 3; v < nv * 3; ++v)
    {
      const double d = static_cast<double>(p[v]) - static_cast<double>(target_pos[v]);
      s += d * d;
    }
    return std::sqrt(s / static_cast<double>((nv - outer_end) * 3));
  };
  EXPECT_LT(inner_z_rms(final_pos), inner_z_rms(init_pos) * 0.70);
  EXPECT_LT(inner_rms(final_pos), inner_rms(init_pos) * 0.75);

  // Verify snapshot depth_layers and read_depth_layers consistency (iter 11 forward uses iter 10 post-update positions).
  ASSERT_GE(run_res->snapshots.size(), 2u);
  const auto &prev_snap = run_res->snapshots[run_res->snapshots.size() - 2];
  const auto &last_snap = run_res->snapshots.back();
  EXPECT_EQ(prev_snap.iteration, 10);
  EXPECT_EQ(last_snap.iteration, 11);
  EXPECT_EQ(last_snap.num_depth_layers, kLayers);
  ASSERT_EQ(last_snap.depth_layers.size(), static_cast<std::size_t>(kLayers) * n_pixels);
  ASSERT_EQ(last_snap.depth.size(), n_pixels);
  for (std::size_t p = 0; p < n_pixels; ++p)
    EXPECT_FLOAT_EQ(last_snap.depth[p], last_snap.depth_layers[p]);

  ASSERT_TRUE(opt.write_positions(prev_snap.positions).has_value());
  std::vector<float> snap_check_layers(static_cast<std::size_t>(kLayers) * n_pixels, 0.0f);
  ASSERT_TRUE(opt.read_depth_layers(kLayers, snap_check_layers).has_value());
  for (std::size_t i = 0; i < snap_check_layers.size(); ++i)
    EXPECT_NEAR(last_snap.depth_layers[i], snap_check_layers[i], 1e-5f);

  // Verify stage timings recorded summed timings across substeps and peel layers.
  EXPECT_GT(run_res->total_gpu_ms, 0.0);
  bool saw_filter = false;
  bool saw_update = false;
  for (const auto &pt : run_res->stage_timings)
  {
    EXPECT_GE(pt.gpu_ms, 0.0);
    if (pt.name == "ElasticFilter")
      saw_filter = true;
    if (pt.name == "VertexUpdate" || pt.name == "UniformAdam")
      saw_update = true;
  }
  EXPECT_TRUE(saw_filter);
  EXPECT_TRUE(saw_update);
}

TEST(OptimizerMultilayerTest, MultilayerDepthPlusSingleLayerRgbImageLossParity)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{32, 32};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(3.0f));

  std::vector<float> init_pos;
  std::vector<uint32_t> indices;
  append_quad(init_pos, indices, -0.78f, -0.74f, 0.76f, 0.80f, 0.30f);
  append_quad(init_pos, indices, -0.58f, -0.62f, 0.61f, 0.55f, -0.35f);
  const std::size_t nv = init_pos.size() / 3;
  const std::vector<float> attrs = {
      0.9f, 0.2f, 0.1f,  0.2f, 0.8f, 0.3f,  0.1f, 0.4f, 0.9f,  0.8f, 0.7f, 0.2f,
      0.3f, 0.9f, 0.6f,  0.7f, 0.3f, 0.8f,  0.9f, 0.7f, 0.4f,  0.2f, 0.4f, 0.7f};

  std::vector<float> target_pos = init_pos;
  for (std::size_t v = 0; v < nv; ++v)
  {
    target_pos[v * 3 + 0] *= 0.94f;
    target_pos[v * 3 + 2] += 0.06f * static_cast<float>((v % 3) + 1);
  }

  constexpr uint32_t kLayers = 2u;
  const std::vector<float> layer_weights{1.0f, 0.5f};

  std::vector<GeometryBuffer> target_geoms(kLayers);
  ASSERT_TRUE(cpu::rasterize_layers(MeshView{target_pos, indices}, mvp, res, kLayers, target_geoms, opts).has_value());
  std::vector<float> target_depths(static_cast<std::size_t>(kLayers) * n_pixels, 0.0f);
  for (uint32_t k = 0; k < kLayers; ++k)
  {
    ScalarBuffer<float> d_raw;
    ASSERT_TRUE(cpu::extract_depth(target_geoms[k], d_raw).has_value());
    ImageBuffer d_img;
    d_img.resolution = res;
    d_img.num_channels = 1;
    d_img.data = std::move(d_raw.data);
    ImageBuffer d_aa;
    ASSERT_TRUE(cpu::antialias(MeshView{target_pos, indices}, mvp, target_geoms[k], d_img, d_aa, AntialiasMode::AnalyticalBlend).has_value());
    std::copy(d_aa.data.begin(), d_aa.data.end(), target_depths.begin() + static_cast<std::size_t>(k) * n_pixels);
  }

  ImageBuffer tgt_raw_rgb, tgt_aa_rgb;
  ASSERT_TRUE(cpu::interpolate(MeshView{target_pos, indices}, mvp, target_geoms[0], VertexAttrView{attrs, 3}, tgt_raw_rgb, 0.0f).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{target_pos, indices}, mvp, target_geoms[0], tgt_raw_rgb, tgt_aa_rgb, AntialiasMode::AnalyticalBlend).has_value());

  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value());
  auto &opt = *opt_res;
  ASSERT_TRUE(opt.set_scene(MeshView{init_pos, indices}, VertexAttrView{attrs, 3}, mvp, opts).has_value());
  ASSERT_TRUE(opt.set_target_depth_layers(target_depths, layer_weights).has_value());
  ASSERT_TRUE(opt.set_target_image(tgt_aa_rgb.data).has_value());

  d3d12::OptimizerPipelineConfig cfg = opt.pipeline_config();
  cfg.loss.image.enabled = true;
  cfg.loss.image.kind = LossKind::L2;
  cfg.loss.image.weight = 0.75f;
  cfg.loss.image.denominator = LossDenominator::AllPixels;
  cfg.loss.depth.enabled = true;
  cfg.loss.depth.kind = LossKind::L2;
  cfg.loss.depth.weight = 1.0f;
  cfg.loss.depth.denominator = LossDenominator::AllPixels;
  cfg.loss.depth.foreground_only = false;
  cfg.over_compositing.enabled = false;
  cfg.adam = AdamOptions{};
  cfg.enable_parameter_update = true;
  ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

  d3d12::RunOptions rops{};
  rops.learning_rate = 0.05f;
  rops.record_loss_history = true;
  rops.record_loss_breakdown = true;
  auto run_res = opt.run(1, rops);
  ASSERT_TRUE(run_res.has_value()) << run_res.error().message;
  std::vector<float> gpu_pos(init_pos.size(), 0.0f);
  ASSERT_TRUE(opt.read_positions(gpu_pos).has_value());

  // Manual host reference: K=2 depth loss + Layer-0 RGB image loss + combined gradients -> 1 Adam step.
  std::vector<GeometryBuffer> host_geoms(kLayers);
  ASSERT_TRUE(cpu::rasterize_layers(MeshView{init_pos, indices}, mvp, res, kLayers, host_geoms, opts).has_value());
  double manual_depth_loss = 0.0;
  std::vector<float> manual_grad(init_pos.size(), 0.0f);
  for (uint32_t k = 0; k < kLayers; ++k)
  {
    ScalarBuffer<float> d_raw;
    ASSERT_TRUE(cpu::extract_depth(host_geoms[k], d_raw).has_value());
    ImageBuffer d_img{res, 1, d_raw.data};
    ImageBuffer d_aa;
    ASSERT_TRUE(cpu::antialias(MeshView{init_pos, indices}, mvp, host_geoms[k], d_img, d_aa, AntialiasMode::AnalyticalBlend).has_value());
    const float *tgt_ptr = target_depths.data() + static_cast<std::size_t>(k) * n_pixels;
    std::vector<float> dL_d_aa(n_pixels, 0.0f);
    const double inv_n = 1.0 / static_cast<double>(n_pixels);
    const double w = static_cast<double>(layer_weights[k]);
    double layer_mse = 0.0;
    for (std::size_t p = 0; p < n_pixels; ++p)
    {
      const double diff = static_cast<double>(d_aa.data[p]) - static_cast<double>(tgt_ptr[p]);
      layer_mse += diff * diff * inv_n;
      dL_d_aa[p] = static_cast<float>(w * 2.0 * inv_n * diff);
    }
    manual_depth_loss += w * layer_mse;

    std::vector<float> dL_d_d_raw(n_pixels, 0.0f);
    ASSERT_TRUE(cpu::antialias_backward(
        MeshView{init_pos, indices}, mvp, host_geoms[k], d_img, dL_d_aa, dL_d_d_raw, manual_grad, AntialiasMode::AnalyticalBlend).has_value());
    RasterizeBackwardInput rbi{};
    rbi.dL_d_depth = dL_d_d_raw;
    ASSERT_TRUE(cpu::rasterize_backward(MeshView{init_pos, indices}, mvp, host_geoms[k], rbi, manual_grad).has_value());
  }

  ImageBuffer pred_raw_rgb, pred_aa_rgb;
  ASSERT_TRUE(cpu::interpolate(MeshView{init_pos, indices}, mvp, host_geoms[0], VertexAttrView{attrs, 3}, pred_raw_rgb, 0.0f).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{init_pos, indices}, mvp, host_geoms[0], pred_raw_rgb, pred_aa_rgb, AntialiasMode::AnalyticalBlend).has_value());

  double manual_img_loss = 0.0;
  const std::size_t n_elem = n_pixels * 3u;
  const double inv_pix = 1.0 / static_cast<double>(n_pixels);
  std::vector<float> dL_d_aa_rgb(n_elem, 0.0f);
  for (std::size_t e = 0; e < n_elem; ++e)
  {
    const double diff = static_cast<double>(pred_aa_rgb.data[e]) - static_cast<double>(tgt_aa_rgb.data[e]);
    manual_img_loss += 0.75 * diff * diff * inv_pix;
    dL_d_aa_rgb[e] = static_cast<float>(0.75 * 2.0 * inv_pix * diff);
  }
  std::vector<float> dL_d_raw_rgb(n_elem, 0.0f);
  ASSERT_TRUE(cpu::antialias_backward(
      MeshView{init_pos, indices}, mvp, host_geoms[0], pred_raw_rgb, dL_d_aa_rgb, dL_d_raw_rgb, manual_grad, AntialiasMode::AnalyticalBlend).has_value());
  std::vector<float> grad_attr_dummy(attrs.size(), 0.0f);
  ASSERT_TRUE(cpu::interpolate_rasterize_backward(
      MeshView{init_pos, indices}, mvp, host_geoms[0], VertexAttrView{attrs, 3},
      dL_d_raw_rgb, manual_grad, VertexAttrGradView{grad_attr_dummy, 3}).has_value());

  std::vector<float> host_pos = init_pos;
  AdamOptions host_adam_opts{};
  host_adam_opts.lr = 0.05f;
  Adam host_adam(init_pos.size(), host_adam_opts);
  ASSERT_TRUE(host_adam.step(host_pos, manual_grad).has_value());

  EXPECT_NEAR(run_res->final_loss, static_cast<float>(manual_depth_loss + manual_img_loss), 1e-4f);
  ASSERT_EQ(run_res->loss_breakdown_history.size(), 1u);
  EXPECT_NEAR(run_res->loss_breakdown_history[0].depth, static_cast<float>(manual_depth_loss), 1e-4f);
  EXPECT_NEAR(run_res->loss_breakdown_history[0].image, static_cast<float>(manual_img_loss), 1e-4f);

  float max_pos_diff = 0.0f;
  for (std::size_t i = 0; i < init_pos.size(); ++i)
    max_pos_diff = std::max(max_pos_diff, std::fabs(gpu_pos[i] - host_pos[i]));
  EXPECT_LT(max_pos_diff, 5e-4f);
}

TEST(OptimizerMultilayerTest, OverOnlyWithZeroWeightMultilayerDepthSnapshotCapture)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{32, 32};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(3.0f));

  // Subdivided 3-sheet mesh (>= 64 triangles so snap_use_proj == true and large_tile_args transitions run for sk >= 2).
  auto build_sheet = [](std::vector<float> &p, std::vector<uint32_t> &ind, float z_plane, int n)
  {
    const uint32_t base = static_cast<uint32_t>(p.size() / 3);
    const int stride = n + 1;
    for (int r = 0; r <= n; ++r)
    {
      const float y = -0.8f + 1.6f * static_cast<float>(r) / static_cast<float>(n);
      for (int c = 0; c <= n; ++c)
      {
        const float x = -0.8f + 1.6f * static_cast<float>(c) / static_cast<float>(n);
        p.insert(p.end(), {x, y, z_plane});
      }
    }
    for (int r = 0; r < n; ++r)
    {
      for (int c = 0; c < n; ++c)
      {
        const uint32_t a = base + static_cast<uint32_t>(r * stride + c);
        const uint32_t b = a + 1u;
        const uint32_t d = a + static_cast<uint32_t>(stride);
        const uint32_t e = d + 1u;
        ind.insert(ind.end(), {a, b, e, a, e, d});
      }
    }
  };
  std::vector<float> pos;
  std::vector<uint32_t> indices;
  build_sheet(pos, indices, 0.35f, 4);
  build_sheet(pos, indices, 0.00f, 4);
  build_sheet(pos, indices, -0.35f, 4);
  ASSERT_GE(indices.size() / 3u, 64u);
  const std::size_t nv = pos.size() / 3;
  std::vector<float> attrs(nv * 3, 0.6f);

  constexpr uint32_t kLayers = 3u;
  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value());
  auto &opt = *opt_res;
  ASSERT_TRUE(opt.set_scene(MeshView{pos, indices}, VertexAttrView{attrs, 3}, mvp, opts).has_value());

  std::vector<float> dummy_depth_layers(static_cast<std::size_t>(kLayers) * n_pixels, 0.5f);
  ASSERT_TRUE(opt.set_target_depth_layers(dummy_depth_layers).has_value());
  std::vector<float> tgt_img(n_pixels * 3, 0.3f);
  ASSERT_TRUE(opt.set_target_image(tgt_img).has_value());

  d3d12::OptimizerPipelineConfig cfg = opt.pipeline_config();
  cfg.loss.depth.enabled = false;
  cfg.loss.depth.weight = 0.0f;
  cfg.loss.image.enabled = true;
  cfg.loss.image.kind = LossKind::L2;
  cfg.loss.image.weight = 1.0f;
  cfg.over_compositing.enabled = true;
  cfg.over_compositing.num_layers = kLayers;
  cfg.over_compositing.default_alpha = 0.5f;
  ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

  d3d12::RunOptions rops{};
  rops.learning_rate = 0.05f;
  rops.snapshot_iterations = {0, 1};
  rops.capture_depth = true;
  rops.capture_positions = true;
  rops.measure_stage_timings = true;
  auto run_res = opt.run(2, rops);
  ASSERT_TRUE(run_res.has_value()) << run_res.error().message;
  ASSERT_EQ(run_res->snapshots.size(), 2u);
  const auto &snap0 = run_res->snapshots[0];
  const auto &snap1 = run_res->snapshots[1];
  EXPECT_EQ(snap1.num_depth_layers, kLayers);
  ASSERT_EQ(snap1.depth_layers.size(), static_cast<std::size_t>(kLayers) * n_pixels);

  ASSERT_TRUE(opt.write_positions(snap0.positions).has_value());
  std::vector<float> expected_layers(static_cast<std::size_t>(kLayers) * n_pixels, 0.0f);
  ASSERT_TRUE(opt.read_depth_layers(kLayers, expected_layers).has_value());
  for (std::size_t i = 0; i < expected_layers.size(); ++i)
    EXPECT_NEAR(snap1.depth_layers[i], expected_layers[i], 1e-5f) << "layer elem " << i;
}

TEST(OptimizerMultilayerTest, MultilayerDepthOnlyWithOverEnabledSnapshotImageMatchesReadImage)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const Resolution res{32, 32};
  const std::size_t n_pixels = res.num_pixels();
  const RasterizeOptions opts = make_peel_rasterize_options();
  const Mat4 mvp = mul_mat4(make_perspective(1.0f, 1.0f, 0.5f, 10.0f), make_look_at_z_cam(3.0f));

  std::vector<float> init_pos;
  std::vector<uint32_t> indices;
  append_quad(init_pos, indices, -0.78f, -0.75f, 0.78f, 0.75f, 0.35f);
  append_quad(init_pos, indices, -0.55f, -0.55f, 0.55f, 0.55f, -0.35f);
  const std::vector<float> attrs = {
      0.9f, 0.1f, 0.1f,  0.9f, 0.1f, 0.1f,  0.9f, 0.1f, 0.1f,  0.9f, 0.1f, 0.1f,
      0.1f, 0.9f, 0.2f,  0.1f, 0.9f, 0.2f,  0.1f, 0.9f, 0.2f,  0.1f, 0.9f, 0.2f};

  constexpr uint32_t kLayers = 2u;
  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value());
  auto &opt = *opt_res;
  ASSERT_TRUE(opt.set_scene(MeshView{init_pos, indices}, VertexAttrView{attrs, 3}, mvp, opts).has_value());

  std::vector<float> tgt_depths(static_cast<std::size_t>(kLayers) * n_pixels, 0.5f);
  ASSERT_TRUE(opt.set_target_depth_layers(tgt_depths).has_value());

  d3d12::OptimizerPipelineConfig cfg = opt.pipeline_config();
  cfg.loss.image.enabled = false;
  cfg.loss.image.weight = 0.0f;
  cfg.loss.depth.enabled = true;
  cfg.loss.depth.kind = LossKind::L2;
  cfg.loss.depth.weight = 1.0f;
  cfg.over_compositing.enabled = true;
  cfg.over_compositing.num_layers = kLayers;
  cfg.over_compositing.default_alpha = 0.45f;
  ASSERT_TRUE(opt.set_pipeline_config(cfg).has_value());

  d3d12::RunOptions rops{};
  rops.learning_rate = 0.05f;
  rops.snapshot_iterations = {0, 1};
  rops.capture_image = true;
  rops.capture_positions = true;
  auto run_res = opt.run(2, rops);
  ASSERT_TRUE(run_res.has_value()) << run_res.error().message;
  ASSERT_EQ(run_res->snapshots.size(), 2u);
  const auto &snap0 = run_res->snapshots[0];
  const auto &snap1 = run_res->snapshots[1];
  ASSERT_EQ(snap1.image.size(), n_pixels * 3u);

  ASSERT_TRUE(opt.write_positions(snap0.positions).has_value());
  std::vector<float> expected_img(n_pixels * 3u, 0.0f);
  ASSERT_TRUE(opt.read_image(expected_img).has_value());
  for (std::size_t i = 0; i < expected_img.size(); ++i)
    EXPECT_NEAR(snap1.image[i], expected_img[i], 1e-5f) << "image elem " << i;
  // Center pixel should show green layer 1 blended through semi-transparent red layer 0 (G > 0.1).
  const std::size_t mid = (res.height / 2) * res.width + (res.width / 2);
  EXPECT_GT(snap1.image[mid * 3u + 1u], 0.15f);
}

} // namespace

#endif // BARYGRAD_HAS_D3D12
