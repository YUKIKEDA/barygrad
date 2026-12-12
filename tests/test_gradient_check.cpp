#include <barygrad/barygrad.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace barygrad;

namespace
{

Mat4 make_perspective_mvp()
{
  Mat4 m{};
  m[0] = 1.2f;
  m[5] = 1.2f;
  m[10] = 0.8f;
  m[11] = 1.0f;
  m[14] = 0.1f;
  m[15] = 1.5f;
  return m;
}

} // namespace

TEST(BarygradGradCheck, PerspectiveAttributeAndPositionGradients)
{
  const Resolution res{32, 32};
  const Mat4 mvp = make_perspective_mvp();

  std::vector<float> pos = {
      -1.4f, -1.4f, 0.4f,
       1.4f, -1.3f, 0.9f,
       0.1f,  1.5f, 0.6f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  std::vector<float> attr = {
      1.0f, 0.2f, 0.1f,
      0.1f, 0.9f, 0.3f,
      0.2f, 0.1f, 0.8f,
  };

  const std::size_t n_pix = res.num_pixels();
  std::vector<float> weights(n_pix * 3, 0.0f);
  for (int y = 10; y < 22; ++y)
  {
    for (int x = 10; x < 22; ++x)
    {
      const std::size_t idx = static_cast<std::size_t>(y * res.width + x);
      weights[3 * idx + 0] = 0.7f;
      weights[3 * idx + 1] = -0.4f;
      weights[3 * idx + 2] = 0.9f;
    }
  }

  auto eval_loss = [&](const std::vector<float> &p, const std::vector<float> &a) -> double
  {
    GeometryBuffer geom;
    ImageBuffer img;
    (void)cpu::rasterize({p, indices}, mvp, res, geom);
    (void)cpu::interpolate({p, indices}, mvp, geom, {a, 3}, img);
    double loss = 0.0;
    for (std::size_t i = 0; i < img.data.size(); ++i)
      loss += static_cast<double>(weights[i]) * static_cast<double>(img.data[i]);
    return loss;
  };

  GeometryBuffer geom;
  ImageBuffer img;
  ASSERT_TRUE(cpu::rasterize({pos, indices}, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate({pos, indices}, mvp, geom, {attr, 3}, img).has_value());

  std::vector<float> dL_d_attr(attr.size(), 0.0f);
  std::vector<float> dL_d_uv(n_pix * 2, 0.0f);
  std::vector<float> dL_d_clip_w(3, 0.0f);
  std::vector<float> dL_d_pos(pos.size(), 0.0f);

  ASSERT_TRUE(cpu::interpolate_backward(
      {pos, indices}, mvp, geom, {attr, 3}, weights, {dL_d_attr, 3}, dL_d_uv, dL_d_clip_w).has_value());
  ASSERT_TRUE(cpu::rasterize_backward(
      {pos, indices}, mvp, geom, {dL_d_uv, {}, dL_d_clip_w}, dL_d_pos).has_value());

  const float h = 1e-3f;
  for (std::size_t i = 0; i < attr.size(); ++i)
  {
    auto a_p = attr; a_p[i] += h;
    auto a_m = attr; a_m[i] -= h;
    const float fd = static_cast<float>((eval_loss(pos, a_p) - eval_loss(pos, a_m)) / (2.0 * h));
    EXPECT_NEAR(dL_d_attr[i], fd, 1e-3f) << "attr index " << i;
  }

  for (std::size_t i = 0; i < pos.size(); ++i)
  {
    auto p_p = pos; p_p[i] += h;
    auto p_m = pos; p_m[i] -= h;
    const float fd = static_cast<float>((eval_loss(p_p, attr) - eval_loss(p_m, attr)) / (2.0 * h));
    EXPECT_NEAR(dL_d_pos[i], fd, std::max(1e-2f, 5e-3f * std::fabs(fd))) << "pos index " << i;
  }
}

TEST(BarygradGradCheck, DepthGradientUnderPerspective)
{
  const Resolution res{32, 32};
  const Mat4 mvp = make_perspective_mvp();

  // Strictly covers [10, 22) x [10, 22) with ample margin so finite differences stay smooth
  std::vector<float> pos = {
      -1.6f, -1.6f, 0.3f,
       1.6f, -1.5f, 0.8f,
       0.0f,  1.7f, 0.5f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::size_t n_pix = res.num_pixels();

  std::vector<float> dL_d_depth(n_pix, 0.0f);
  for (int y = 10; y < 22; ++y)
    for (int x = 10; x < 22; ++x)
      dL_d_depth[static_cast<std::size_t>(y * res.width + x)] = 1.0f;

  auto eval_depth_loss = [&](const std::vector<float> &p) -> double
  {
    ScalarBuffer<float> depth;
    (void)cpu::pix2depth({p, indices}, mvp, res, depth);
    double loss = 0.0;
    for (std::size_t i = 0; i < n_pix; ++i)
      loss += static_cast<double>(dL_d_depth[i]) * static_cast<double>(depth.data[i]);
    return loss;
  };

  GeometryBuffer geom;
  ASSERT_TRUE(cpu::rasterize({pos, indices}, mvp, res, geom).has_value());

  std::vector<float> dL_d_pos(pos.size(), 0.0f);
  ASSERT_TRUE(cpu::rasterize_backward(
      {pos, indices}, mvp, geom, {{}, dL_d_depth, {}}, dL_d_pos).has_value());

  const float h = 1e-3f;
  for (std::size_t i = 0; i < pos.size(); ++i)
  {
    auto p_p = pos; p_p[i] += h;
    auto p_m = pos; p_m[i] -= h;
    const float fd = static_cast<float>((eval_depth_loss(p_p) - eval_depth_loss(p_m)) / (2.0 * h));
    EXPECT_NEAR(dL_d_pos[i], fd, std::max(1e-2f, 5e-3f * std::fabs(fd))) << "depth grad pos index " << i;
  }
}

TEST(BarygradGradCheck, AntialiasSilhouetteGradient)
{
  const Resolution res{32, 32};
  const Mat4 mvp = identity_mat4();

  std::vector<float> pos = {
      -0.31f, -0.27f, 0.5f,
       0.33f, -0.29f, 0.5f,
       0.02f,  0.34f, 0.5f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> color = {
      1.0f, 0.5f, 0.2f,
      1.0f, 0.5f, 0.2f,
      1.0f, 0.5f, 0.2f,
  };

  const std::size_t n_pix = res.num_pixels();
  std::vector<float> dL_d_aa(n_pix * 3, 1.0f);

  auto eval_aa_loss = [&](const std::vector<float> &p) -> double
  {
    GeometryBuffer geom;
    ImageBuffer img, aa;
    (void)cpu::rasterize({p, indices}, mvp, res, geom);
    (void)cpu::interpolate({p, indices}, mvp, geom, {color, 3}, img);
    (void)cpu::antialias({p, indices}, mvp, geom, img, aa);
    double loss = 0.0;
    for (float v : aa.data)
      loss += static_cast<double>(v);
    return loss;
  };

  GeometryBuffer geom;
  ImageBuffer img, aa;
  ASSERT_TRUE(cpu::rasterize({pos, indices}, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate({pos, indices}, mvp, geom, {color, 3}, img).has_value());
  ASSERT_TRUE(cpu::antialias({pos, indices}, mvp, geom, img, aa).has_value());

  std::vector<float> dL_d_img(n_pix * 3, 0.0f);
  std::vector<float> dL_d_pos(pos.size(), 0.0f);
  ASSERT_TRUE(cpu::antialias_backward(
      {pos, indices}, mvp, geom, img, dL_d_aa, dL_d_img, dL_d_pos).has_value());

  const float h = 1e-4f;
  for (std::size_t vi = 0; vi < 3; ++vi)
  {
    for (std::size_t d = 0; d < 2; ++d)
    {
      const std::size_t idx = 3 * vi + d;
      auto p_p = pos; p_p[idx] += h;
      auto p_m = pos; p_m[idx] -= h;
      const float fd = static_cast<float>((eval_aa_loss(p_p) - eval_aa_loss(p_m)) / (2.0 * h));
      EXPECT_NEAR(dL_d_pos[idx], fd, std::max(1e-2f, 5e-3f * std::fabs(fd)))
          << "aa grad vertex " << vi << " dim " << d;
    }
  }
}
