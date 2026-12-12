#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

namespace
{

using namespace barygrad;

TEST(TextureCpuTest, BilinearAndNearestForward)
{
  // 2x2 1-channel texture:
  // (0,0)=0.0, (1,0)=1.0
  // (0,1)=2.0, (1,1)=3.0
  const std::vector<float> tex_data = {0.0f, 1.0f, 2.0f, 3.0f};
  TextureView tex{tex_data, 2, 2, 1};

  GeometryBuffer geom;
  geom.resize({2, 1});
  geom.pixels[0] = GeometryPixel{0.25f, 0.25f, 0.5f, 1}; // foreground
  geom.pixels[1] = GeometryPixel{0.0f, 0.0f, 1.0f, 0};   // background

  // Texel centers for W=2 are at u=0.25 (x=0) and u=0.75 (x=1).
  // So u=0.5, v=0.5 sits right in the middle of all 4 texels -> average = 1.5.
  ImageBuffer uv_img;
  uv_img.resize({2, 1}, 2);
  uv_img.data = {0.5f, 0.5f, 0.5f, 0.5f};

  ImageBuffer out_bilinear;
  TextureOptions opts{};
  opts.filter_mode = TextureFilterMode::Bilinear;
  opts.boundary_mode = TextureBoundaryMode::Clamp;
  opts.background_value = -1.0f;

  ASSERT_TRUE(cpu::texture(tex, uv_img, geom, out_bilinear, opts).has_value());
  EXPECT_NEAR(out_bilinear.data[0], 1.5f, 1e-5f);
  EXPECT_FLOAT_EQ(out_bilinear.data[1], -1.0f);

  // Nearest sampling at (0.25, 0.75) -> texel (0, 1) = 2.0
  uv_img.data = {0.25f, 0.75f, 0.0f, 0.0f};
  opts.filter_mode = TextureFilterMode::Nearest;
  ImageBuffer out_nearest;
  ASSERT_TRUE(cpu::texture(tex, uv_img, geom, out_nearest, opts).has_value());
  EXPECT_NEAR(out_nearest.data[0], 2.0f, 1e-5f);
  EXPECT_FLOAT_EQ(out_nearest.data[1], -1.0f);
}

TEST(TextureCpuTest, BoundaryModesWrapAndZero)
{
  const std::vector<float> tex_data = {1.0f, 2.0f, 3.0f, 4.0f};
  TextureView tex{tex_data, 2, 2, 1};

  GeometryBuffer geom;
  geom.resize({1, 1});
  geom.pixels[0] = GeometryPixel{0.3f, 0.3f, 0.5f, 1};

  ImageBuffer uv_img;
  uv_img.resize({1, 1}, 2);
  // u = 1.25 wraps to 0.25 (texel 0), v = 1.75 wraps to 0.75 (texel 1) -> tex(0,1) = 3.0
  uv_img.data = {1.25f, 1.75f};

  ImageBuffer out_wrap;
  TextureOptions wrap_opts{TextureFilterMode::Bilinear, TextureBoundaryMode::Wrap, 0.0f};
  ASSERT_TRUE(cpu::texture(tex, uv_img, geom, out_wrap, wrap_opts).has_value());
  EXPECT_NEAR(out_wrap.data[0], 3.0f, 1e-5f);

  // Out-of-bounds under Zero boundary -> 0.0
  uv_img.data = {2.5f, 2.5f};
  ImageBuffer out_zero;
  TextureOptions zero_opts{TextureFilterMode::Bilinear, TextureBoundaryMode::Zero, -1.0f};
  ASSERT_TRUE(cpu::texture(tex, uv_img, geom, out_zero, zero_opts).has_value());
  EXPECT_NEAR(out_zero.data[0], 0.0f, 1e-5f);
}

TEST(TextureCpuTest, BilinearBackwardMatchesFiniteDifference)
{
  constexpr int TW = 4;
  constexpr int TH = 4;
  constexpr int C = 2;
  std::vector<float> tex_data(TW * TH * C);
  for (std::size_t i = 0; i < tex_data.size(); ++i)
    tex_data[i] = 0.1f * static_cast<float>((i * 7 + 3) % 13);

  constexpr Resolution res{4, 4};
  GeometryBuffer geom;
  geom.resize(res);
  ImageBuffer uv_img;
  uv_img.resize(res, 2);

  for (int y = 0; y < res.height; ++y)
  {
    for (int x = 0; x < res.width; ++x)
    {
      const std::size_t idx = static_cast<std::size_t>(y * res.width + x);
      geom.pixels[idx] = GeometryPixel{0.3f, 0.3f, 0.5f, 1};
      // Interior UVs away from texel centers so piecewise-linear derivative is smooth
      uv_img.data[2 * idx + 0] = 0.21f + 0.17f * static_cast<float>(x);
      uv_img.data[2 * idx + 1] = 0.19f + 0.18f * static_cast<float>(y);
    }
  }

  std::vector<float> weights(res.num_pixels() * C);
  for (std::size_t i = 0; i < weights.size(); ++i)
    weights[i] = 0.3f + 0.1f * static_cast<float>(i % 5);

  const TextureOptions opts{TextureFilterMode::Bilinear, TextureBoundaryMode::Clamp, 0.0f};

  auto eval_loss = [&](const std::vector<float> &td, const ImageBuffer &uvs) -> float {
    ImageBuffer out;
    TextureView tv{td, TW, TH, C};
    EXPECT_TRUE(cpu::texture(tv, uvs, geom, out, opts).has_value());
    float loss = 0.0f;
    for (std::size_t i = 0; i < out.data.size(); ++i)
      loss += out.data[i] * weights[i];
    return loss;
  };

  std::vector<float> dL_d_tex(tex_data.size(), 0.0f);
  std::vector<float> dL_d_uv(uv_img.data.size(), 0.0f);
  ASSERT_TRUE(cpu::texture_backward(
                  TextureView{tex_data, TW, TH, C},
                  uv_img,
                  geom,
                  weights,
                  TextureGradView{dL_d_tex, TW, TH, C},
                  dL_d_uv,
                  opts)
                  .has_value());

  constexpr float eps = 1e-3f;
  for (std::size_t i = 0; i < tex_data.size(); ++i)
  {
    auto tp = tex_data;
    auto tm = tex_data;
    tp[i] += eps;
    tm[i] -= eps;
    const float fd = (eval_loss(tp, uv_img) - eval_loss(tm, uv_img)) / (2.0f * eps);
    EXPECT_NEAR(dL_d_tex[i], fd, 1e-3f) << "tex index " << i;
  }

  for (std::size_t i = 0; i < uv_img.data.size(); ++i)
  {
    auto up = uv_img;
    auto um = uv_img;
    up.data[i] += eps;
    um.data[i] -= eps;
    const float fd = (eval_loss(tex_data, up) - eval_loss(tex_data, um)) / (2.0f * eps);
    EXPECT_NEAR(dL_d_uv[i], fd, 2e-3f) << "uv index " << i;
  }
}

TEST(RasterizeClipTest, NearPlaneClippingProducesValidPixels)
{
  // Simple perspective projection: clip = (x, y, z, -z) (camera at origin looking down -Z)
  Mat4 proj = {
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, -1.0f, -0.2f,
      0.0f, 0.0f, -1.0f, 0.0f};

  // Triangle straddling w = 0: v0 is behind camera (z = +0.5 -> w = -0.5),
  // v1 and v2 are in front of camera (z = -2.0 -> w = +2.0).
  const std::vector<float> positions = {
      0.0f,  1.5f,  0.5f,
     -1.5f, -1.5f, -2.0f,
      1.5f, -1.5f, -2.0f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  MeshView mesh{positions, indices};

  constexpr Resolution res{32, 32};
  GeometryBuffer geom_noclip;
  RasterizeOptions opts_noclip{};
  opts_noclip.cull_mode = CullMode::None;
  opts_noclip.clip_near_plane = false;
  ASSERT_TRUE(cpu::rasterize(mesh, proj, res, geom_noclip, opts_noclip).has_value());

  int hits_noclip = 0;
  for (const auto &gp : geom_noclip.pixels)
    if (gp.tri_id != 0)
      ++hits_noclip;
  EXPECT_EQ(hits_noclip, 0);

  GeometryBuffer geom_clip;
  RasterizeOptions opts_clip{};
  opts_clip.cull_mode = CullMode::None;
  opts_clip.clip_near_plane = true;
  opts_clip.min_depth = -10.0f;
  opts_clip.max_depth = 10.0f;
  ASSERT_TRUE(cpu::rasterize(mesh, proj, res, geom_clip, opts_clip).has_value());

  int hits_clip = 0;
  for (const auto &gp : geom_clip.pixels)
  {
    if (gp.tri_id != 0)
    {
      ++hits_clip;
      EXPECT_EQ(gp.tri_id, 1u);
      EXPECT_TRUE(std::isfinite(gp.u));
      EXPECT_TRUE(std::isfinite(gp.v));
      EXPECT_TRUE(std::isfinite(gp.depth));
      EXPECT_GE(gp.u, -1e-3f);
      EXPECT_GE(gp.v, -1e-3f);
      EXPECT_LE(gp.u + gp.v, 1.0f + 1e-3f);
    }
  }
  EXPECT_GT(hits_clip, 20);
}


TEST(AdamCpuTest, ConvergesAndMatchesBiasCorrectedStep)
{
  std::vector<float> params = {2.0f, -3.0f};
  Adam adam(params.size(), AdamOptions{0.1f, 0.9f, 0.999f, 1e-8f});

  // Step 1 on f(x, y) = 0.5 * (x^2 + y^2): grad = (2, -3)
  // Bias-corrected step 1 has m_hat = g, v_hat = g^2 -> delta = -lr * sign(g)
  ASSERT_TRUE(adam.step(params, std::vector<float>{2.0f, -3.0f}).has_value());
  EXPECT_EQ(adam.step_count(), 1u);
  EXPECT_NEAR(params[0], 1.9f, 1e-5f);
  EXPECT_NEAR(params[1], -2.9f, 1e-5f);

  for (int i = 0; i < 150; ++i)
  {
    std::vector<float> grads = {params[0], params[1]};
    ASSERT_TRUE(adam.step(params, grads).has_value());
  }
  EXPECT_NEAR(params[0], 0.0f, 1e-2f);
  EXPECT_NEAR(params[1], 0.0f, 1e-2f);

  adam.reset();
  EXPECT_EQ(adam.step_count(), 0u);
}

} // namespace

