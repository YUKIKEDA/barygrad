#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace
{

using namespace barygrad;

[[nodiscard]] Mat4 make_perspective(float fov_y_rad, float aspect, float zn, float zf) noexcept
{
  const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
  const float nf = 1.0f / (zn - zf);
  // Column-major, positive w in front (+z_cam -> -z_view mapped to +w = -z_view)
  return Mat4{
      f / aspect, 0.0f, 0.0f, 0.0f,
      0.0f, f, 0.0f, 0.0f,
      0.0f, 0.0f, (zf + zn) * nf, -1.0f,
      0.0f, 0.0f, (2.0f * zf * zn) * nf, 0.0f};
}

[[nodiscard]] Mat4 translate_mat4(float tx, float ty, float tz) noexcept
{
  Mat4 m = identity_mat4();
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  return m;
}

[[nodiscard]] Mat4 mul_mat4_test(const Mat4 &a, const Mat4 &b) noexcept
{
  Mat4 out{};
  for (int c = 0; c < 4; ++c)
  {
    for (int r = 0; r < 4; ++r)
    {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k)
        s += a[static_cast<std::size_t>(k * 4 + r)] * b[static_cast<std::size_t>(c * 4 + k)];
      out[static_cast<std::size_t>(c * 4 + r)] = s;
    }
  }
  return out;
}

// Reverse-Z perspective where clip.w < 0 for objects in front (m[11] = +1)
[[nodiscard]] Mat4 make_reverse_z_neg_w_perspective(float fov_y_rad, float aspect, float zn, float zf) noexcept
{
  // Camera at origin looking toward -Z; vertex z < 0 -> clip.w = -z? No, in clip.w * m11 < 0 with m11 = -1 => clip.w > 0,
  // OR m11 = +1 => clip.w = +z < 0 in front! Let's construct m11 = +1 so clip.w < 0 for z_cam < 0 (front),
  // and reverse-Z: ndc_z larger when closer to camera (near plane mapped to +1, far mapped to -1).
  const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
  const float inv = 1.0f / (zf - zn);
  // Let c = M * (x, y, z, 1)^T with z < 0 in camera space:
  // c_x = (f/aspect)*x * (-1), c_y = f*y * (-1), c_w = z (so c_w < 0 when z < 0, and m[11] = +1 so c_w * m[11] < 0!),
  // c_z / c_w = ndc_z: at z = -zn we want +1 (c_z = -zn), at z = -zf we want -1 (c_z = +zf):
  // Let c_z = A * z + B => (-A*zn + B)/(-zn) = +1 => A*zn - B = zn; (-A*zf + B)/(-zf) = -1 => A*zf - B = -zf.
  // Subtracting: A*(zn - zf) = zn + zf => A = -(zn + zf)/(zf - zn), B = A*zn - zn = -2*zn*zf/(zf - zn).
  // Check near plane dist c_z - m11 * c_w = (A - 1)*z + B: at z = -zn, (1-A)*zn + B = 0! And for z < -zn (beyond near), A - 1 < 0 so (A - 1)*z + B > 0!
  const float A = -(zn + zf) * inv;
  const float B = (-2.0f * zn * zf) * inv;
  return Mat4{
      -f / aspect, 0.0f, 0.0f, 0.0f,
      0.0f, -f, 0.0f, 0.0f,
      0.0f, 0.0f, A, 1.0f,
      0.0f, 0.0f, B, 0.0f};
}

[[nodiscard]] float cosine_similarity(std::span<const float> a, std::span<const float> b) noexcept
{
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  const double denom = std::sqrt(na) * std::sqrt(nb);
  return (denom > 0.0) ? static_cast<float>(dot / denom) : 0.0f;
}

TEST(RasterConventionsTest, YDirectionDownFlipsRowsAndMatchesFiniteDiff)
{
  const std::vector<float> pos = {
      -0.6f, -0.4f, 0.1f,
       0.7f, -0.2f, 0.3f,
      -0.1f,  0.8f, 0.2f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> attr = {
      1.0f, 0.2f, 0.1f,
      0.2f, 0.9f, 0.4f,
      0.3f, 0.1f, 1.0f};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{16, 16};

  RasterizeOptions opts_up;
  RasterizeOptions opts_dn;
  opts_dn.y_direction = YDirection::Down;

  GeometryBuffer geom_up, geom_dn;
  ImageBuffer img_up, img_dn, aa_up, aa_dn;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom_up, opts_up).has_value());
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom_dn, opts_dn).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvp, geom_up, {attr, 3}, img_up).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvp, geom_dn, {attr, 3}, img_dn).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvp, geom_up, img_up, aa_up).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvp, geom_dn, img_dn, aa_dn).has_value());

  for (int py = 0; py < res.height; ++py)
  {
    const int flip_y = res.height - 1 - py;
    for (int px = 0; px < res.width; ++px)
    {
      const std::size_t i_dn = static_cast<std::size_t>(py * res.width + px);
      const std::size_t i_up = static_cast<std::size_t>(flip_y * res.width + px);
      EXPECT_EQ(geom_dn.pixels[i_dn].tri_id, geom_up.pixels[i_up].tri_id);
      for (int c = 0; c < 3; ++c)
      {
        EXPECT_NEAR(img_dn.data[i_dn * 3 + c], img_up.data[i_up * 3 + c], 1e-5f);
        EXPECT_NEAR(aa_dn.data[i_dn * 3 + c], aa_up.data[i_up * 3 + c], 1e-5f);
      }
    }
  }

  // Verify Y-down backward gradient matches Y-up backward when upstream gradient is also row-flipped
  std::vector<float> d_aa_up(res.num_pixels() * 3, 0.0f);
  std::vector<float> d_aa_dn(res.num_pixels() * 3, 0.0f);
  for (int py = 0; py < res.height; ++py)
  {
    for (int px = 0; px < res.width; ++px)
    {
      const std::size_t i_dn = static_cast<std::size_t>(py * res.width + px);
      const std::size_t i_up = static_cast<std::size_t>((res.height - 1 - py) * res.width + px);
      for (int c = 0; c < 3; ++c)
      {
        const float w = 0.01f * static_cast<float>((px + 1) * (c + 1));
        d_aa_dn[i_dn * 3 + c] = w;
        d_aa_up[i_up * 3 + c] = w;
      }
    }
  }

  auto compute_bwd = [&](const GeometryBuffer &g, const ImageBuffer &im, std::span<const float> g_aa)
  {
    std::vector<float> g_img(im.data.size(), 0.0f), g_pos(pos.size(), 0.0f);
    std::vector<float> g_attr(attr.size(), 0.0f), g_uv(res.num_pixels() * 2, 0.0f);
    EXPECT_TRUE(cpu::antialias_backward(MeshView{pos, idx}, mvp, g, im, g_aa, g_img, g_pos).has_value());
    EXPECT_TRUE(cpu::interpolate_backward(MeshView{pos, idx}, mvp, g, {attr, 3}, g_img, {g_attr, 3}, g_uv).has_value());
    EXPECT_TRUE(cpu::rasterize_backward(MeshView{pos, idx}, mvp, g, RasterizeBackwardInput{g_uv, {}, {}}, g_pos).has_value());
    return g_pos;
  };
  const auto gp_up = compute_bwd(geom_up, img_up, d_aa_up);
  const auto gp_dn = compute_bwd(geom_dn, img_dn, d_aa_dn);
  for (std::size_t i = 0; i < gp_up.size(); ++i)
    EXPECT_NEAR(gp_dn[i], gp_up[i], 1e-4f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  GeometryBuffer gpu_geom_dn;
  ImageBuffer gpu_img_dn, gpu_aa_dn;
  ASSERT_TRUE(d3d12::rasterize(ctx, MeshView{pos, idx}, mvp, res, gpu_geom_dn, opts_dn).has_value());
  ASSERT_TRUE(d3d12::interpolate(ctx, MeshView{pos, idx}, mvp, gpu_geom_dn, {attr, 3}, gpu_img_dn).has_value());
  ASSERT_TRUE(d3d12::antialias(ctx, MeshView{pos, idx}, mvp, gpu_geom_dn, gpu_img_dn, gpu_aa_dn).has_value());
  for (std::size_t i = 0; i < aa_dn.data.size(); ++i)
    EXPECT_NEAR(gpu_aa_dn.data[i], aa_dn.data[i], 1e-4f);

  std::vector<float> gpu_g_img(aa_dn.data.size(), 0.0f), gpu_g_pos(pos.size(), 0.0f);
  std::vector<float> gpu_g_attr(attr.size(), 0.0f), gpu_g_uv(res.num_pixels() * 2, 0.0f);
  ASSERT_TRUE(d3d12::antialias_backward(ctx, MeshView{pos, idx}, mvp, gpu_geom_dn, gpu_img_dn, d_aa_dn, gpu_g_img, gpu_g_pos).has_value());
  ASSERT_TRUE(d3d12::interpolate_backward(ctx, MeshView{pos, idx}, mvp, gpu_geom_dn, {attr, 3}, gpu_g_img, {gpu_g_attr, 3}, gpu_g_uv).has_value());
  ASSERT_TRUE(d3d12::rasterize_backward(ctx, MeshView{pos, idx}, mvp, gpu_geom_dn, RasterizeBackwardInput{gpu_g_uv, {}, {}}, gpu_g_pos).has_value());
  for (std::size_t i = 0; i < gp_dn.size(); ++i)
    EXPECT_NEAR(gpu_g_pos[i], gp_dn[i], 1e-4f);
#endif
}

TEST(RasterConventionsTest, ReverseZZeroToOneAndUnclippedRange)
{
  // Two triangles: tri 1 at z = -0.2, tri 2 overlapping at z = 0.6, and tri 3 off to the side at z = -1.5 (< -1.0)
  const std::vector<float> pos = {
      -0.4f, -0.4f, -0.2f,  0.4f, -0.4f, -0.2f,  0.0f,  0.4f, -0.2f,
      -0.3f, -0.3f,  0.6f,  0.3f, -0.3f,  0.6f,  0.0f,  0.3f,  0.6f,
       0.5f,  0.5f, -1.5f,  0.9f,  0.5f, -1.5f,  0.7f,  0.9f, -1.5f};
  const std::vector<uint32_t> idx = {0, 1, 2, 3, 4, 5, 6, 7, 8};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{16, 16};

  RasterizeOptions opts;
  opts.depth_compare = DepthCompare::Greater;
  opts.depth_mapping = DepthMapping::ZeroToOne;
  opts.clip_depth_range = false;
  opts.z_buffer_init = -2.0f;
  opts.background_depth = 0.0f;

  GeometryBuffer geom;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom, opts).has_value());
  EXPECT_EQ(geom.pixels[0].tri_id, 0u);
  EXPECT_FLOAT_EQ(geom.pixels[0].depth, 0.0f);

  // Center pixel (8, 8) should be won by tri 2 (larger z = 0.6 > -0.2) -> depth = (0.6 + 1)/2 = 0.8
  const std::size_t mid = static_cast<std::size_t>(8 * res.width + 8);
  EXPECT_EQ(geom.pixels[mid].tri_id, 2u);
  EXPECT_NEAR(geom.pixels[mid].depth, 0.8f, 1e-5f);

  // Side pixel near (13, 13) should hit tri 3 even though ndc_z = -1.5 (clip_depth_range = false)
  const std::size_t side = static_cast<std::size_t>(13 * res.width + 13);
  EXPECT_EQ(geom.pixels[side].tri_id, 3u);
  EXPECT_NEAR(geom.pixels[side].depth, -0.25f, 1e-5f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  GeometryBuffer gpu_geom;
  ASSERT_TRUE(d3d12::rasterize(*ctx_res, MeshView{pos, idx}, mvp, res, gpu_geom, opts).has_value());
  for (std::size_t i = 0; i < geom.pixels.size(); ++i)
  {
    EXPECT_EQ(gpu_geom.pixels[i].tri_id, geom.pixels[i].tri_id);
    EXPECT_NEAR(gpu_geom.pixels[i].depth, geom.pixels[i].depth, 1e-5f);
  }
#endif
}

TEST(RasterConventionsTest, TopLeftFillRuleAndSampleOffset)
{
  // Quad covering [-0.5, 0.5] x [-0.5, 0.5] split along y = x diagonal in 16x16 with sample_offset = 0
  const std::vector<float> pos = {
      -0.5f, -0.5f, 0.1f,
       0.5f, -0.5f, 0.1f,
       0.5f,  0.5f, 0.1f,
      -0.5f,  0.5f, 0.1f};
  const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{16, 16};

  RasterizeOptions opts;
  opts.fill_rule = FillRule::TopLeft;
  opts.edge_epsilon = 0.0f;
  opts.sample_offset_x = 0.0f;
  opts.sample_offset_y = 0.0f;

  GeometryBuffer geom;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom, opts).has_value());

  // With sample_offset = 0.0 and YDirection::Up, bottom edge (py = 4) and right edge (px = 12) are excluded by Top-Left Fill Rule,
  // while left edge (px = 4, py in [5, 11]) and all interior + shared diagonal pixels (k, k) in [5, 11] are covered with zero gaps.
  for (int px = 4; px <= 11; ++px)
    EXPECT_EQ(geom.pixels[static_cast<std::size_t>(4 * res.width + px)].tri_id, 0u);
  for (int py = 5; py <= 11; ++py)
  {
    for (int px = 4; px <= 11; ++px)
    {
      const uint32_t tid = geom.pixels[static_cast<std::size_t>(py * res.width + px)].tri_id;
      EXPECT_TRUE(tid == 1u || tid == 2u) << "Gap or wrong tri at (" << px << "," << py << ")";
    }
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  GeometryBuffer gpu_geom;
  ASSERT_TRUE(d3d12::rasterize(*ctx_res, MeshView{pos, idx}, mvp, res, gpu_geom, opts).has_value());
  for (std::size_t i = 0; i < geom.pixels.size(); ++i)
    EXPECT_EQ(gpu_geom.pixels[i].tri_id, geom.pixels[i].tri_id);
#endif
}

TEST(RasterConventionsTest, MatrixSignClipWModeAndNearPlaneClipping)
{
  // Triangle in front of camera at z in [-2.5, -1.5], plus one spanning across near plane z = -1.0 -> z = -0.5
  const std::vector<float> pos = {
      -0.8f, -0.6f, -2.0f,
       0.9f, -0.5f, -2.2f,
       0.0f,  0.8f, -1.8f,
      -0.2f, -0.2f, -0.5f, // behind near plane (zn = 1.0)
       0.6f, -0.2f, -1.5f,
       0.2f,  0.5f, -1.5f};
  const std::vector<uint32_t> idx = {0, 1, 2, 3, 4, 5};
  const std::vector<float> attr = {
      1.0f, 0.1f, 0.2f,
      0.2f, 1.0f, 0.3f,
      0.3f, 0.2f, 1.0f,
      0.9f, 0.9f, 0.1f,
      0.1f, 0.9f, 0.9f,
      0.9f, 0.1f, 0.9f};
  const Mat4 mvp = make_reverse_z_neg_w_perspective(1.0f, 1.0f, 1.0f, 10.0f);
  constexpr Resolution res{24, 24};

  RasterizeOptions opts;
  opts.y_direction = YDirection::Down;
  opts.depth_compare = DepthCompare::Greater;
  opts.clip_w_mode = ClipWMode::MatrixSign;
  opts.clip_near_plane = true;
  opts.fill_rule = FillRule::TopLeft;
  opts.edge_epsilon = 0.0f;
  opts.z_buffer_init = -1.0f;
  opts.background_depth = 0.0f;

  GeometryBuffer geom;
  ImageBuffer img;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom, opts).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvp, geom, {attr, 3}, img).has_value());

  bool saw_tri1 = false;
  bool saw_tri2 = false;
  for (const auto &px : geom.pixels)
  {
    saw_tri1 |= (px.tri_id == 1u);
    saw_tri2 |= (px.tri_id == 2u);
    EXPECT_TRUE(std::isfinite(px.depth));
  }
  EXPECT_TRUE(saw_tri1);
  EXPECT_TRUE(saw_tri2);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  GeometryBuffer gpu_geom;
  ImageBuffer gpu_img;
  ASSERT_TRUE(d3d12::rasterize(ctx, MeshView{pos, idx}, mvp, res, gpu_geom, opts).has_value());
  ASSERT_TRUE(d3d12::interpolate(ctx, MeshView{pos, idx}, mvp, gpu_geom, {attr, 3}, gpu_img).has_value());

  for (std::size_t i = 0; i < geom.pixels.size(); ++i)
  {
    EXPECT_EQ(gpu_geom.pixels[i].tri_id, geom.pixels[i].tri_id);
    EXPECT_NEAR(gpu_geom.pixels[i].depth, geom.pixels[i].depth, 1e-4f);
  }
  for (std::size_t i = 0; i < img.data.size(); ++i)
    EXPECT_NEAR(gpu_img.data[i], img.data[i], 1e-4f);
#endif
}

TEST(RasterConventionsTest, RayPlaneForwardBackwardFiniteDiffAndParity)
{
  const std::vector<float> pos = {
      -0.8f, -0.7f, -2.0f,
       0.9f, -0.5f, -2.4f,
       0.1f,  0.8f, -1.9f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> attr = {
      1.0f, 0.2f, 0.1f,
      0.1f, 1.0f, 0.3f,
      0.2f, 0.3f, 1.0f};
  const Mat4 persp = make_perspective(1.0f, 1.0f, 0.5f, 10.0f);
  constexpr Resolution res{20, 20};

  RasterizeOptions opts;
  opts.geometry_mode = GeometryMode::RayPlane;
  opts.y_direction = YDirection::Down;
  opts.fill_rule = FillRule::TopLeft;
  opts.edge_epsilon = 0.0f;

  // Singular MVP must fail cleanly with InvalidArgument
  Mat4 singular{};
  GeometryBuffer err_geom;
  auto err = cpu::rasterize(MeshView{pos, idx}, singular, res, err_geom, opts);
  ASSERT_FALSE(err.has_value());
  EXPECT_EQ(err.error().code, ErrorCode::InvalidArgument);

  GeometryBuffer geom;
  ImageBuffer img;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, persp, res, geom, opts).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, persp, geom, {attr, 3}, img).has_value());

  // Restrict loss mask to strictly interior pixels (4-connected neighbors are also covered)
  // so small +-eps perturbations don't flip a pixel across the discrete rasterized silhouette edge.
  std::vector<float> d_img(img.data.size(), 0.0f);
  std::vector<float> d_depth(res.num_pixels(), 0.0f);
  for (int py = 1; py + 1 < res.height; ++py)
  {
    for (int px = 1; px + 1 < res.width; ++px)
    {
      const std::size_t i = static_cast<std::size_t>(py * res.width + px);
      if (geom.pixels[i].tri_id == 0 ||
          geom.pixels[i - 1].tri_id == 0 ||
          geom.pixels[i + 1].tri_id == 0 ||
          geom.pixels[i - static_cast<std::size_t>(res.width)].tri_id == 0 ||
          geom.pixels[i + static_cast<std::size_t>(res.width)].tri_id == 0)
        continue;
      d_depth[i] = 0.35f;
      for (int c = 0; c < 3; ++c)
        d_img[i * 3 + c] = 0.25f * static_cast<float>(c + 1);
    }
  }

  std::vector<float> g_attr(attr.size(), 0.0f), g_uv(res.num_pixels() * 2, 0.0f), g_pos(pos.size(), 0.0f);
  ASSERT_TRUE(cpu::interpolate_backward(MeshView{pos, idx}, persp, geom, {attr, 3}, d_img, {g_attr, 3}, g_uv).has_value());
  ASSERT_TRUE(cpu::rasterize_backward(MeshView{pos, idx}, persp, geom, RasterizeBackwardInput{g_uv, d_depth, {}}, g_pos).has_value());

  // Central finite difference over the strictly interior mask
  auto eval_fixed_loss = [&](const std::vector<float> &p_cand)
  {
    GeometryBuffer gc;
    ImageBuffer ic;
    EXPECT_TRUE(cpu::rasterize(MeshView{p_cand, idx}, persp, res, gc, opts).has_value());
    EXPECT_TRUE(cpu::interpolate(MeshView{p_cand, idx}, persp, gc, {attr, 3}, ic).has_value());
    double s = 0.0;
    for (std::size_t i = 0; i < res.num_pixels(); ++i)
    {
      if (d_depth[i] == 0.0f)
        continue;
      s += static_cast<double>(d_depth[i]) * static_cast<double>(gc.pixels[i].depth);
      for (int c = 0; c < 3; ++c)
        s += static_cast<double>(d_img[i * 3 + c]) * static_cast<double>(ic.data[i * 3 + c]);
    }
    return static_cast<float>(s);
  };

  constexpr float eps = 1e-3f;
  for (std::size_t k = 0; k < pos.size(); ++k)
  {
    auto p_hi = pos;
    auto p_lo = pos;
    p_hi[k] += eps;
    p_lo[k] -= eps;
    const float fd = (eval_fixed_loss(p_hi) - eval_fixed_loss(p_lo)) / (2.0f * eps);
    EXPECT_NEAR(g_pos[k], fd, 5e-3f) << "idx=" << k;
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto gpu_err = d3d12::rasterize(ctx, MeshView{pos, idx}, singular, res, err_geom, opts);
  ASSERT_FALSE(gpu_err.has_value());
  EXPECT_EQ(gpu_err.error().code, ErrorCode::InvalidArgument);

  GeometryBuffer gpu_geom;
  ImageBuffer gpu_img;
  ASSERT_TRUE(d3d12::rasterize(ctx, MeshView{pos, idx}, persp, res, gpu_geom, opts).has_value());
  ASSERT_TRUE(d3d12::interpolate(ctx, MeshView{pos, idx}, persp, gpu_geom, {attr, 3}, gpu_img).has_value());
  for (std::size_t i = 0; i < geom.pixels.size(); ++i)
  {
    EXPECT_EQ(gpu_geom.pixels[i].tri_id, geom.pixels[i].tri_id);
    EXPECT_NEAR(gpu_geom.pixels[i].u, geom.pixels[i].u, 1e-4f);
    EXPECT_NEAR(gpu_geom.pixels[i].v, geom.pixels[i].v, 1e-4f);
    EXPECT_NEAR(gpu_geom.pixels[i].depth, geom.pixels[i].depth, 1e-4f);
  }
  for (std::size_t i = 0; i < img.data.size(); ++i)
    EXPECT_NEAR(gpu_img.data[i], img.data[i], 1e-4f);

  std::vector<float> gpu_g_attr(attr.size(), 0.0f), gpu_g_uv(res.num_pixels() * 2, 0.0f), gpu_g_pos(pos.size(), 0.0f);
  ASSERT_TRUE(d3d12::interpolate_backward(ctx, MeshView{pos, idx}, persp, gpu_geom, {attr, 3}, d_img, {gpu_g_attr, 3}, gpu_g_uv).has_value());
  ASSERT_TRUE(d3d12::rasterize_backward(ctx, MeshView{pos, idx}, persp, gpu_geom, RasterizeBackwardInput{gpu_g_uv, d_depth, {}}, gpu_g_pos).has_value());
  for (std::size_t i = 0; i < g_attr.size(); ++i)
    EXPECT_NEAR(gpu_g_attr[i], g_attr[i], 1e-4f);
  for (std::size_t i = 0; i < g_pos.size(); ++i)
    EXPECT_NEAR(gpu_g_pos[i], g_pos[i], 1e-4f);
#endif
}

TEST(MultiCameraTiledTest, Tiled2x2ValidationForwardAndGradientSumParity)
{
  const std::vector<float> pos = {
      -0.4f, -0.4f, -1.8f,
       0.5f, -0.3f, -2.0f,
       0.0f,  0.6f, -1.7f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> attr = {
      1.0f, 0.2f, 0.1f,
      0.1f, 0.9f, 0.3f,
      0.2f, 0.3f, 0.8f};

  const Mat4 p = make_perspective(1.1f, 1.0f, 0.3f, 10.0f);
  const std::vector<Mat4> mvps = {
      mul_mat4_test(p, translate_mat4(-0.15f,  0.05f, 0.0f)),
      mul_mat4_test(p, translate_mat4( 0.15f, -0.05f, 0.0f)),
      mul_mat4_test(p, translate_mat4( 0.05f,  0.15f, -0.2f)),
      mul_mat4_test(p, translate_mat4(-0.05f, -0.15f, 0.1f))};
  // Use 36x36 canvas with 2x2 tiles of 16x16 leaving uncovered margins to test partial canvas clear too
  constexpr Resolution canvas{36, 36};
  const std::vector<Viewport> vps = {
      {2, 2, 16, 16},
      {18, 2, 16, 16},
      {2, 18, 16, 16},
      {18, 18, 16, 16}};

  // Validation error checks
  {
    GeometryBuffer g;
    const std::vector<Viewport> overlap_vps = {{0, 0, 20, 20}, {10, 10, 20, 20}, {20, 0, 10, 10}, {0, 20, 10, 10}};
    auto r1 = cpu::rasterize(MeshView{pos, idx}, mvps, overlap_vps, canvas, g);
    ASSERT_FALSE(r1.has_value());
    EXPECT_EQ(r1.error().code, ErrorCode::InvalidArgument);

    const std::vector<Viewport> oob_vps = {{0, 0, 16, 16}, {22, 0, 16, 16}, {0, 16, 16, 16}, {16, 16, 16, 16}};
    auto r2 = cpu::rasterize(MeshView{pos, idx}, mvps, oob_vps, canvas, g);
    ASSERT_FALSE(r2.has_value());
    EXPECT_EQ(r2.error().code, ErrorCode::InvalidArgument);

    auto r3 = cpu::rasterize(MeshView{pos, idx}, mvps, std::span<const Viewport>(vps.data(), 3), canvas, g);
    ASSERT_FALSE(r3.has_value());
    EXPECT_EQ(r3.error().code, ErrorCode::DimensionMismatch);
  }

  RasterizeOptions opts;
  opts.background_depth = 0.75f;

  GeometryBuffer geom;
  ImageBuffer img, aa;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvps, vps, canvas, geom, opts).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvps, vps, geom, {attr, 3}, img, 0.25f).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvps, vps, geom, img, aa).has_value());

  // Uncovered margin pixel must retain background depth & background value
  EXPECT_EQ(geom.pixels[0].tri_id, 0u);
  EXPECT_FLOAT_EQ(geom.pixels[0].depth, 0.75f);
  EXPECT_FLOAT_EQ(img.data[0], 0.25f);
  EXPECT_FLOAT_EQ(aa.data[0], 0.25f);

  // Reference: sum 4 separate per-tile renders
  std::vector<float> ref_gpos(pos.size(), 0.0f);
  std::vector<float> ref_gattr(attr.size(), 0.0f);
  std::vector<float> d_aa(aa.data.size(), 0.0f);
  std::vector<float> d_depth(canvas.num_pixels(), 0.0f);
  for (std::size_t i = 0; i < aa.data.size(); ++i)
    d_aa[i] = 0.01f * static_cast<float>((i % 7) + 1);
  for (std::size_t i = 0; i < d_depth.size(); ++i)
    d_depth[i] = (geom.pixels[i].tri_id != 0) ? 0.02f : 0.0f;

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = vps[cam];
    constexpr Resolution tile_res{16, 16};
    GeometryBuffer sg;
    ImageBuffer si, sa;
    ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvps[cam], tile_res, sg, opts).has_value());
    ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvps[cam], sg, {attr, 3}, si, 0.25f).has_value());
    ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvps[cam], sg, si, sa).has_value());

    std::vector<float> s_daa(tile_res.num_pixels() * 3, 0.0f);
    std::vector<float> s_ddepth(tile_res.num_pixels(), 0.0f);
    for (int ly = 0; ly < vp.height; ++ly)
    {
      for (int lx = 0; lx < vp.width; ++lx)
      {
        const std::size_t ti = static_cast<std::size_t>(ly * vp.width + lx);
        const std::size_t ci = static_cast<std::size_t>((vp.y + ly) * canvas.width + (vp.x + lx));
        EXPECT_EQ(geom.pixels[ci].tri_id, sg.pixels[ti].tri_id);
        s_ddepth[ti] = d_depth[ci];
        for (int c = 0; c < 3; ++c)
        {
          EXPECT_NEAR(aa.data[ci * 3 + c], sa.data[ti * 3 + c], 1e-5f);
          s_daa[ti * 3 + c] = d_aa[ci * 3 + c];
        }
      }
    }

    std::vector<float> sg_img(tile_res.num_pixels() * 3, 0.0f), sg_uv(tile_res.num_pixels() * 2, 0.0f), sg_w(3, 0.0f);
    ASSERT_TRUE(cpu::antialias_backward(MeshView{pos, idx}, mvps[cam], sg, si, s_daa, sg_img, ref_gpos).has_value());
    ASSERT_TRUE(cpu::interpolate_backward(MeshView{pos, idx}, mvps[cam], sg, {attr, 3}, sg_img, {ref_gattr, 3}, sg_uv, sg_w).has_value());
    ASSERT_TRUE(cpu::rasterize_backward(MeshView{pos, idx}, mvps[cam], sg, RasterizeBackwardInput{sg_uv, s_ddepth, sg_w}, ref_gpos).has_value());
  }

  std::vector<float> mc_gimg(aa.data.size(), 0.0f), mc_guv(canvas.num_pixels() * 2, 0.0f);
  std::vector<float> mc_gw(mvps.size() * 3, 0.0f), mc_gpos(pos.size(), 0.0f), mc_gattr(attr.size(), 0.0f);
  ASSERT_TRUE(cpu::antialias_backward(MeshView{pos, idx}, mvps, vps, geom, img, d_aa, mc_gimg, mc_gpos).has_value());
  ASSERT_TRUE(cpu::interpolate_backward(MeshView{pos, idx}, mvps, vps, geom, {attr, 3}, mc_gimg, {mc_gattr, 3}, mc_guv, mc_gw).has_value());
  ASSERT_TRUE(cpu::rasterize_backward(MeshView{pos, idx}, mvps, vps, geom, RasterizeBackwardInput{mc_guv, d_depth, mc_gw}, mc_gpos).has_value());

  for (std::size_t i = 0; i < ref_gpos.size(); ++i)
    EXPECT_NEAR(mc_gpos[i], ref_gpos[i], 1e-5f);
  for (std::size_t i = 0; i < ref_gattr.size(); ++i)
    EXPECT_NEAR(mc_gattr[i], ref_gattr[i], 1e-5f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // Host multi-cam D3D12 ops
  GeometryBuffer h_geom;
  ImageBuffer h_img, h_aa;
  ASSERT_TRUE(d3d12::rasterize(ctx, MeshView{pos, idx}, mvps, vps, canvas, h_geom, opts).has_value());
  ASSERT_TRUE(d3d12::interpolate(ctx, MeshView{pos, idx}, mvps, vps, h_geom, {attr, 3}, h_img, 0.25f).has_value());
  ASSERT_TRUE(d3d12::antialias(ctx, MeshView{pos, idx}, mvps, vps, h_geom, h_img, h_aa).has_value());
  for (std::size_t i = 0; i < aa.data.size(); ++i)
    EXPECT_NEAR(h_aa.data[i], aa.data[i], 1e-4f);

  std::vector<float> h_gimg(aa.data.size(), 0.0f), h_guv(canvas.num_pixels() * 2, 0.0f);
  std::vector<float> h_gw(mvps.size() * 3, 0.0f), h_gpos(pos.size(), 0.0f), h_gattr(attr.size(), 0.0f);
  ASSERT_TRUE(d3d12::antialias_backward(ctx, MeshView{pos, idx}, mvps, vps, h_geom, h_img, d_aa, h_gimg, h_gpos).has_value());
  ASSERT_TRUE(d3d12::interpolate_backward(ctx, MeshView{pos, idx}, mvps, vps, h_geom, {attr, 3}, h_gimg, {h_gattr, 3}, h_guv, h_gw).has_value());
  ASSERT_TRUE(d3d12::rasterize_backward(ctx, MeshView{pos, idx}, mvps, vps, h_geom, RasterizeBackwardInput{h_guv, d_depth, h_gw}, h_gpos).has_value());
  for (std::size_t i = 0; i < mc_gpos.size(); ++i)
    EXPECT_NEAR(h_gpos[i], mc_gpos[i], 1e-4f);
  for (std::size_t i = 0; i < mc_gattr.size(); ++i)
    EXPECT_NEAR(h_gattr[i], mc_gattr[i], 1e-4f);

  // Batch *_gpu ops parity
  const std::size_t n_pix = canvas.num_pixels();
  auto d_pos = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(pos));
  auto d_idx = *d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(idx));
  auto d_attr = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(attr));
  auto d_daa = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(d_aa));
  auto d_ddep = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(d_depth));
  auto d_geom = *d3d12::DeviceBuffer::create(ctx, n_pix * sizeof(GeometryPixel));
  auto d_img = *d3d12::DeviceBuffer::create(ctx, aa.data.size() * sizeof(float));
  auto d_aa_b = *d3d12::DeviceBuffer::create(ctx, aa.data.size() * sizeof(float));
  auto d_gimg = *d3d12::DeviceBuffer::create(ctx, aa.data.size() * sizeof(float));
  auto d_gattr = *d3d12::DeviceBuffer::create(ctx, attr.size() * sizeof(float));
  auto d_guv = *d3d12::DeviceBuffer::create(ctx, n_pix * 2 * sizeof(float));
  auto d_gw = *d3d12::DeviceBuffer::create(ctx, mvps.size() * 3 * sizeof(float));
  auto d_gpos = *d3d12::DeviceBuffer::create(ctx, pos.size() * sizeof(float));

  ASSERT_TRUE(d_gattr.clear_zero(ctx).has_value());
  ASSERT_TRUE(d_gw.clear_zero(ctx).has_value());
  ASSERT_TRUE(d_gpos.clear_zero(ctx).has_value());
  d3d12::GpuMeshView gm{&d_pos, &d_idx, 3, 1};

  ASSERT_TRUE(ctx.begin_batch().has_value());
  ASSERT_TRUE(d3d12::rasterize_gpu(ctx, gm, mvps, vps, canvas, d_geom, nullptr, opts).has_value());
  ASSERT_TRUE(d3d12::interpolate_gpu(ctx, gm, mvps, vps, canvas, d_geom, d_attr, 3, d_img, 0.25f, opts).has_value());
  ASSERT_TRUE(d3d12::antialias_gpu(ctx, gm, mvps, vps, canvas, d_geom, d_img, 3, d_aa_b, AntialiasMode::AnalyticalBlend, opts).has_value());
  ASSERT_TRUE(d3d12::antialias_backward_gpu(ctx, gm, mvps, vps, canvas, d_geom, d_img, 3, d_daa, d_gimg, d_gpos, AntialiasMode::AnalyticalBlend, opts).has_value());
  ASSERT_TRUE(d3d12::interpolate_backward_gpu(ctx, gm, mvps, vps, canvas, d_geom, d_attr, 3, d_gimg, &d_gattr, d_guv, &d_gw, opts).has_value());
  ASSERT_TRUE(d3d12::rasterize_backward_gpu(ctx, gm, mvps, vps, canvas, d_geom, d3d12::GpuRasterizeBackwardInput{&d_guv, &d_ddep, &d_gw}, d_gpos, opts).has_value());
  ASSERT_TRUE(ctx.submit_batch().has_value());

  std::vector<float> b_aa(aa.data.size()), b_gpos(pos.size()), b_gattr(attr.size());
  ASSERT_TRUE(d_aa_b.download(ctx, std::span<float>(b_aa)).has_value());
  ASSERT_TRUE(d_gpos.download(ctx, std::span<float>(b_gpos)).has_value());
  ASSERT_TRUE(d_gattr.download(ctx, std::span<float>(b_gattr)).has_value());
  for (std::size_t i = 0; i < b_aa.size(); ++i)
    EXPECT_NEAR(b_aa[i], aa.data[i], 1e-4f);
  for (std::size_t i = 0; i < b_gpos.size(); ++i)
    EXPECT_NEAR(b_gpos[i], mc_gpos[i], 1e-4f);
  for (std::size_t i = 0; i < b_gattr.size(); ++i)
    EXPECT_NEAR(b_gattr[i], mc_gattr[i], 1e-4f);

  // d3d12::Optimizer multi-camera convergence + profile (target uses 0.0f background matching Optimizer::Impl)
  ImageBuffer opt_img, opt_tgt_aa;
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvps, vps, geom, {attr, 3}, opt_img, 0.0f).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvps, vps, geom, opt_img, opt_tgt_aa).has_value());
  std::vector<float> init_pos = pos;
  init_pos[0] += 0.12f;
  init_pos[4] -= 0.10f;
  auto opt = d3d12::Optimizer::create(ctx, canvas, 3);
  ASSERT_TRUE(opt.has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{init_pos, idx}, {attr, 3}, mvps, vps, opts).has_value());
  ASSERT_TRUE(opt->set_target_image(opt_tgt_aa.span()).has_value());
  auto l1 = opt->run(1, 0.02f);
  ASSERT_TRUE(l1.has_value());
  auto l20 = opt->run(20, 0.02f);
  ASSERT_TRUE(l20.has_value());
  EXPECT_LT(*l20, *l1 * 0.5f);
  auto timings = opt->profile(3, 0.02f);
  ASSERT_TRUE(timings.has_value());
  EXPECT_EQ(timings->size(), 8u);
#endif
}

TEST(SilhouetteEdgeGradTest, ExtractSilhouetteAndPassthroughValues)
{
  const std::vector<float> pos = {
      -0.6f, -0.6f, 0.2f,
       0.6f, -0.6f, 0.2f,
       0.0f,  0.6f, 0.2f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution canvas{24, 24};

  GeometryBuffer geom;
  ImageBuffer sil, passthrough;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, canvas, geom).has_value());
  ASSERT_TRUE(cpu::extract_silhouette(geom, sil).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvp, geom, sil, passthrough, AntialiasMode::EdgeGradPassthrough).has_value());

  bool any_fg = false;
  bool any_bg = false;
  for (std::size_t i = 0; i < sil.data.size(); ++i)
  {
    const float expected = (geom.pixels[i].tri_id != 0u) ? 1.0f : 0.0f;
    EXPECT_FLOAT_EQ(sil.data[i], expected);
    EXPECT_FLOAT_EQ(passthrough.data[i], expected);
    any_fg |= (expected == 1.0f);
    any_bg |= (expected == 0.0f);
  }
  EXPECT_TRUE(any_fg);
  EXPECT_TRUE(any_bg);
}

TEST(SilhouetteEdgeGradTest, InternalSeamZeroAndOverhangIntersectionParity)
{
  const Mat4 mvp = identity_mat4();
  // 1) Internal seam only inside cropped viewport -> exact 0 position gradient
  // Use quad [-2, 2]^2 so outer quad boundary falls outside crop_vp, leaving only the internal diagonal seam inside
  {
    const std::vector<float> pos = {
        -2.0f, -2.0f, 0.2f,
         2.0f, -2.0f, 0.2f,
         2.0f,  2.0f, 0.2f,
        -2.0f,  2.0f, 0.2f};
    const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
    constexpr Resolution canvas{32, 32};
    const std::vector<Viewport> crop_vp = {{8, 8, 16, 16}};
    RasterizeOptions opts;
    opts.fill_rule = FillRule::TopLeft;
    opts.edge_epsilon = 0.0f;

    GeometryBuffer geom;
    ImageBuffer sil;
    ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, std::span<const Mat4>(&mvp, 1), crop_vp, canvas, geom, opts).has_value());
    ASSERT_TRUE(cpu::extract_silhouette(geom, sil).has_value());

    const std::vector<float> d_aa(sil.data.size(), 1.0f);
    std::vector<float> g_img(sil.data.size(), 0.0f), g_pos(pos.size(), 0.0f);
    ASSERT_TRUE(cpu::antialias_backward(MeshView{pos, idx}, std::span<const Mat4>(&mvp, 1), crop_vp, geom, sil, d_aa, g_img, g_pos, AntialiasMode::EdgeGradPassthrough).has_value());
    for (float v : g_pos)
      EXPECT_FLOAT_EQ(v, 0.0f);

#ifdef BARYGRAD_HAS_D3D12
    auto ctx_res = d3d12::Context::create();
    ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
    std::vector<float> gpu_gimg(sil.data.size(), 0.0f), gpu_gpos(pos.size(), 0.0f);
    ASSERT_TRUE(d3d12::antialias_backward(*ctx_res, MeshView{pos, idx}, std::span<const Mat4>(&mvp, 1), crop_vp, geom, sil, d_aa, gpu_gimg, gpu_gpos, AntialiasMode::EdgeGradPassthrough).has_value());
    for (float v : gpu_gpos)
      EXPECT_NEAR(v, 0.0f, 1e-6f);
#endif
  }

  // 2) Single-triangle overhang + 2-triangle intersecting seam EdgeGrad CPU vs D3D12 + FD directional match
  const std::vector<float> pos = {
      -0.6f, -0.5f,  0.1f,
       0.6f, -0.4f,  0.4f,
       0.0f,  0.7f,  0.25f,
      -0.5f, -0.3f,  0.4f,
       0.7f, -0.6f,  0.05f,
       0.1f,  0.5f,  0.3f};
  const std::vector<uint32_t> idx = {0, 1, 2, 3, 4, 5};
  // Different triangle colors (distinct from 0 background and distinct between tri 1 & tri 2) to trigger 2-triangle intersection grad too
  const std::vector<float> attr = {
      0.8f, 0.2f, 0.1f,
      0.8f, 0.2f, 0.1f,
      0.8f, 0.2f, 0.1f,
      0.1f, 0.3f, 0.9f,
      0.1f, 0.3f, 0.9f,
      0.1f, 0.3f, 0.9f};
  constexpr Resolution res{32, 32};

  GeometryBuffer geom;
  ImageBuffer img, passthrough;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{pos, idx}, mvp, geom, {attr, 3}, img).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{pos, idx}, mvp, geom, img, passthrough, AntialiasMode::EdgeGradPassthrough).has_value());
  for (std::size_t i = 0; i < img.data.size(); ++i)
    EXPECT_FLOAT_EQ(passthrough.data[i], img.data[i]);

  std::vector<float> d_aa(img.data.size(), 0.0f);
  for (std::size_t i = 0; i < img.data.size(); ++i)
    d_aa[i] = 0.02f * static_cast<float>((i % 5) + 1) - 0.04f;

  std::vector<float> g_img(img.data.size(), 0.0f), g_pos(pos.size(), 0.0f);
  ASSERT_TRUE(cpu::antialias_backward(MeshView{pos, idx}, mvp, geom, img, d_aa, g_img, g_pos, AntialiasMode::EdgeGradPassthrough).has_value());
  for (std::size_t i = 0; i < g_img.size(); ++i)
    EXPECT_FLOAT_EQ(g_img[i], d_aa[i]);

  float norm2 = 0.0f;
  for (float v : g_pos)
    norm2 += v * v;
  EXPECT_GT(norm2, 0.0f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  std::vector<float> gpu_gimg(img.data.size(), 0.0f), gpu_gpos(pos.size(), 0.0f);
  ASSERT_TRUE(d3d12::antialias_backward(ctx, MeshView{pos, idx}, mvp, geom, img, d_aa, gpu_gimg, gpu_gpos, AntialiasMode::EdgeGradPassthrough).has_value());
  for (std::size_t i = 0; i < g_pos.size(); ++i)
    EXPECT_NEAR(gpu_gpos[i], g_pos[i], 1e-4f) << "idx=" << i;

  // Test extract_silhouette_gpu matches CPU extract_silhouette
  auto d_pos_b = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(pos));
  auto d_idx_b = *d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(idx));
  auto d_geom_b = *d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(GeometryPixel));
  auto d_sil_b = *d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(float));
  d3d12::GpuMeshView gm{&d_pos_b, &d_idx_b, 6, 2};
  ASSERT_TRUE(d3d12::rasterize_gpu(ctx, gm, mvp, res, d_geom_b).has_value());
  ASSERT_TRUE(d3d12::extract_silhouette_gpu(ctx, res, d_geom_b, d_sil_b).has_value());
  std::vector<float> sil_gpu(res.num_pixels());
  ASSERT_TRUE(d_sil_b.download(ctx, std::span<float>(sil_gpu)).has_value());
  ImageBuffer sil_cpu;
  ASSERT_TRUE(cpu::extract_silhouette(geom, sil_cpu).has_value());
  for (std::size_t i = 0; i < sil_gpu.size(); ++i)
    EXPECT_FLOAT_EQ(sil_gpu[i], sil_cpu.data[i]);
#endif
}

TEST(SilhouetteEdgeGradTest, SilhouetteOptimizationReducesLossOnCpuAndD3D12)
{
  const std::vector<float> tgt_pos = {
      -0.55f, -0.50f, 0.2f,
       0.60f, -0.45f, 0.2f,
       0.05f,  0.65f, 0.2f};
  const std::vector<float> init_pos = {
      -0.35f, -0.35f, 0.2f,
       0.40f, -0.30f, 0.2f,
       0.15f,  0.40f, 0.2f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> ones_attr = {1.0f, 1.0f, 1.0f};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{32, 32};

  GeometryBuffer tgt_geom;
  ImageBuffer tgt_sil;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, idx}, mvp, res, tgt_geom).has_value());
  ASSERT_TRUE(cpu::extract_silhouette(tgt_geom, tgt_sil).has_value());

  // CPU EdgeGrad optimization loop
  {
    std::vector<float> p = init_pos;
    Adam adam(p.size(), AdamOptions{0.03f});
    float first_loss = 0.0f, last_loss = 0.0f;
    for (int it = 0; it < 30; ++it)
    {
      GeometryBuffer g;
      ImageBuffer s;
      ASSERT_TRUE(cpu::rasterize(MeshView{p, idx}, mvp, res, g).has_value());
      ASSERT_TRUE(cpu::extract_silhouette(g, s).has_value());
      std::vector<float> d_aa(s.data.size()), g_img(s.data.size()), g_pos(p.size(), 0.0f);
      double mse = 0.0;
      const float scale = 2.0f / static_cast<float>(s.data.size());
      for (std::size_t i = 0; i < s.data.size(); ++i)
      {
        const float diff = s.data[i] - tgt_sil.data[i];
        mse += static_cast<double>(diff) * static_cast<double>(diff);
        d_aa[i] = scale * diff;
      }
      const float loss = static_cast<float>(mse / static_cast<double>(s.data.size()));
      if (it == 0)
        first_loss = loss;
      last_loss = loss;
      ASSERT_TRUE(cpu::antialias_backward(MeshView{p, idx}, mvp, g, s, d_aa, g_img, g_pos, AntialiasMode::EdgeGradPassthrough).has_value());
      ASSERT_TRUE(adam.step(p, g_pos).has_value());
    }
    EXPECT_LT(last_loss, first_loss * 0.3f);
  }

  // Overhang finite-difference directional agreement against super-sampled coverage area
  {
    const std::vector<float> p = init_pos;
    GeometryBuffer g;
    ImageBuffer s;
    ASSERT_TRUE(cpu::rasterize(MeshView{p, idx}, mvp, res, g).has_value());
    ASSERT_TRUE(cpu::extract_silhouette(g, s).has_value());
    std::vector<float> d_aa(s.data.size()), g_img(s.data.size()), g_pos(p.size(), 0.0f);
    for (std::size_t i = 0; i < s.data.size(); ++i)
      d_aa[i] = (s.data[i] - tgt_sil.data[i]) * (2.0f / static_cast<float>(s.data.size()));
    ASSERT_TRUE(cpu::antialias_backward(MeshView{p, idx}, mvp, g, s, d_aa, g_img, g_pos, AntialiasMode::EdgeGradPassthrough).has_value());

    // Super-sampled smooth silhouette loss at 256x256 to measure smooth finite difference of area loss
    constexpr Resolution hi_res{256, 256};
    GeometryBuffer hi_tgt_g;
    ImageBuffer hi_tgt_s;
    ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, idx}, mvp, hi_res, hi_tgt_g).has_value());
    ASSERT_TRUE(cpu::extract_silhouette(hi_tgt_g, hi_tgt_s).has_value());
    auto smooth_loss = [&](const std::vector<float> &cand)
    {
      GeometryBuffer hg;
      ImageBuffer hs;
      EXPECT_TRUE(cpu::rasterize(MeshView{cand, idx}, mvp, hi_res, hg).has_value());
      EXPECT_TRUE(cpu::extract_silhouette(hg, hs).has_value());
      double mse = 0.0;
      for (std::size_t i = 0; i < hs.data.size(); ++i)
      {
        const double d = static_cast<double>(hs.data[i]) - static_cast<double>(hi_tgt_s.data[i]);
        mse += d * d;
      }
      return static_cast<float>(mse / static_cast<double>(hs.data.size()));
    };
    std::vector<float> fd(p.size(), 0.0f);
    constexpr float eps = 1e-2f;
    for (std::size_t k = 0; k < p.size(); ++k)
    {
      if (k % 3 == 2)
        continue;
      auto hi = p;
      auto lo = p;
      hi[k] += eps;
      lo[k] -= eps;
      fd[k] = (smooth_loss(hi) - smooth_loss(lo)) / (2.0f * eps);
    }
    EXPECT_GT(cosine_similarity(g_pos, fd), 0.90f);
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto opt = d3d12::Optimizer::create(*ctx_res, res, 1);
  ASSERT_TRUE(opt.has_value());
  opt->set_antialias_mode(AntialiasMode::EdgeGradPassthrough);
  ASSERT_TRUE(opt->set_scene(MeshView{init_pos, idx}, {ones_attr, 1}, mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(tgt_sil.span()).has_value());
  auto l1 = opt->run(1, 0.03f);
  ASSERT_TRUE(l1.has_value());
  auto l30 = opt->run(30, 0.03f);
  ASSERT_TRUE(l30.has_value());
  EXPECT_LT(*l30, *l1 * 0.3f);
  auto timings = opt->profile(2, 0.03f);
  ASSERT_TRUE(timings.has_value());
  EXPECT_EQ((*timings)[5].name, "EdgeGradBwd");
#endif
}

} // namespace
