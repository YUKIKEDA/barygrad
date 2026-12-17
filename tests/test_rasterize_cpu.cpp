#include <barygrad/barygrad.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace barygrad;

TEST(BarygradCpu, Pix2TriAndPix2DepthMatchExtractors)
{
  const Resolution res{32, 32};
  const Mat4 mvp = identity_mat4();
  const std::vector<float> pos = {
      -0.4f, -0.4f, 0.8f,
       0.4f, -0.4f, 0.8f,
       0.0f,  0.4f, 0.8f,
      -0.2f, -0.2f, 0.3f,
       0.2f, -0.2f, 0.3f,
       0.0f,  0.2f, 0.3f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2, 3, 4, 5};
  const MeshView mesh{pos, indices};

  GeometryBuffer geom;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom).has_value());

  ScalarBuffer<uint32_t> tri_direct, tri_extracted;
  ScalarBuffer<float> depth_direct, depth_extracted;

  ASSERT_TRUE(cpu::pix2tri(mesh, mvp, res, tri_direct).has_value());
  ASSERT_TRUE(cpu::extract_tri_id(geom, tri_extracted).has_value());
  ASSERT_TRUE(cpu::pix2depth(mesh, mvp, res, depth_direct).has_value());
  ASSERT_TRUE(cpu::extract_depth(geom, depth_extracted).has_value());

  EXPECT_EQ(tri_direct.data, tri_extracted.data);
  EXPECT_EQ(depth_direct.data, depth_extracted.data);

  // Center pixel should be covered by the nearer triangle (tri_id == 2, depth == 0.3)
  const std::size_t center = 16 * 32 + 16;
  EXPECT_EQ(tri_direct.data[center], 2u);
  EXPECT_NEAR(depth_direct.data[center], 0.3f, 1e-5f);
}

TEST(BarygradCpu, BackfaceCullingAndEdgeEpsilon)
{
  const Resolution res{16, 16};
  const Mat4 mvp = identity_mat4();
  // Two triangles forming a quad sharing the diagonal (0 -> 2)
  const std::vector<float> pos = {
      -0.5f, -0.5f, 0.5f,
       0.5f, -0.5f, 0.5f,
       0.5f,  0.5f, 0.5f,
      -0.5f,  0.5f, 0.5f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2, 0, 2, 3};
  const MeshView mesh{pos, indices};

  GeometryBuffer geom_none, geom_front;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom_none, {.cull_mode = CullMode::None}).has_value());
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom_front, {.cull_mode = CullMode::Front}).has_value());

  int covered_none = 0;
  int covered_front = 0;
  for (const auto &px : geom_none.pixels)
    if (px.tri_id != 0) ++covered_none;
  for (const auto &px : geom_front.pixels)
    if (px.tri_id != 0) ++covered_front;

  EXPECT_GT(covered_none, 0);
  EXPECT_EQ(covered_front, 0);
}

TEST(BarygradCpu, ArbitraryChannelInterpolate)
{
  const Resolution res{16, 16};
  const Mat4 mvp = identity_mat4();
  const std::vector<float> pos = {
      -0.5f, -0.5f, 0.5f,
       0.5f, -0.5f, 0.5f,
       0.0f,  0.5f, 0.5f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  // 2-channel UV attribute
  const std::vector<float> uv = {0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};

  GeometryBuffer geom;
  ImageBuffer uv_img;
  ASSERT_TRUE(cpu::rasterize({pos, indices}, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate({pos, indices}, mvp, geom, {uv, 2}, uv_img, -1.0f).has_value());

  EXPECT_EQ(uv_img.num_channels, 2);
  // Background corner should hold background_value
  EXPECT_FLOAT_EQ(uv_img.data[0], -1.0f);
  EXPECT_FLOAT_EQ(uv_img.data[1], -1.0f);
}

TEST(BarygradCpu, FusedInterpolateRasterizeBackwardMatchesSeparate)
{
  const Resolution res{24, 24};
  Mat4 mvp{};
  mvp[0] = 1.5f;
  mvp[5] = 1.5f;
  mvp[10] = 0.5f;
  mvp[11] = 1.0f;
  mvp[14] = 0.2f;
  mvp[15] = 2.0f;

  const std::vector<float> pos = {
      -0.6f, -0.5f, 0.2f,
       0.6f, -0.4f, 0.35f,
       0.5f,  0.6f, 0.45f,
      -0.5f,  0.5f, 0.25f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2, 0, 2, 3};
  const MeshView mesh{pos, indices};
  const std::size_t n_pix = res.num_pixels();

  for (GeometryMode gmode : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    for (int ch : {3, 5})
    {
      RasterizeOptions ropts{};
      ropts.geometry_mode = gmode;
      GeometryBuffer geom;
      ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom, ropts).has_value());

      std::vector<float> attr(4u * static_cast<std::size_t>(ch), 0.0f);
      for (std::size_t i = 0; i < attr.size(); ++i)
        attr[i] = 0.2f + 0.13f * static_cast<float>((i * 5u + 1u) % 11u);

      std::vector<float> dL_img(n_pix * static_cast<std::size_t>(ch), 0.0f);
      std::vector<float> dL_depth(n_pix, 0.0f);
      for (std::size_t p = 0; p < n_pix; ++p)
      {
        dL_depth[p] = 0.05f * static_cast<float>((p % 5u) + 1u);
        for (int c = 0; c < ch; ++c)
          dL_img[p * static_cast<std::size_t>(ch) + static_cast<std::size_t>(c)] =
              0.1f * static_cast<float>(((p + static_cast<std::size_t>(c)) % 7u) + 1u);
      }

      std::vector<float> dL_pos_fused(pos.size(), 0.0f);
      std::vector<float> dL_attr_fused(attr.size(), 0.0f);
      ASSERT_TRUE(cpu::interpolate_rasterize_backward(
          mesh, mvp, geom, {attr, ch}, dL_img, dL_pos_fused, {dL_attr_fused, ch}, dL_depth).has_value());

      std::vector<float> dL_attr_sep(attr.size(), 0.0f);
      std::vector<float> dL_uv_sep(n_pix * 2u, 0.0f);
      std::vector<float> dL_w_sep(4u, 0.0f);
      std::vector<float> dL_pos_sep(pos.size(), 0.0f);
      ASSERT_TRUE(cpu::interpolate_backward(
          mesh, mvp, geom, {attr, ch}, dL_img, {dL_attr_sep, ch}, dL_uv_sep, dL_w_sep).has_value());
      RasterizeBackwardInput rbin{};
      rbin.dL_d_uv = dL_uv_sep;
      rbin.dL_d_depth = dL_depth;
      rbin.dL_d_clip_w = dL_w_sep;
      ASSERT_TRUE(cpu::rasterize_backward(mesh, mvp, geom, rbin, dL_pos_sep).has_value());

      for (std::size_t i = 0; i < dL_pos_fused.size(); ++i)
        EXPECT_NEAR(dL_pos_fused[i], dL_pos_sep[i], 1e-5f);
      for (std::size_t i = 0; i < dL_attr_fused.size(); ++i)
        EXPECT_NEAR(dL_attr_fused[i], dL_attr_sep[i], 1e-5f);
    }
  }
}

TEST(BarygradCpu, GiantTriangleAndFineMeshXSpanAndNearClip)
{
  // Mixed scene with a giant triangle (> 4096 px) + fine grid + near-plane 1-vtx/2-vtx clipped tris
  const Resolution res{160, 128};
  Mat4 mvp{};
  mvp[0] = 1.0f;
  mvp[5] = 1.0f;
  mvp[10] = 0.8f;
  mvp[11] = 1.0f; // clip.w = z
  mvp[14] = -0.2f;
  mvp[15] = 0.0f;

  // Tri 0: giant background quad half; Tri 1..8: fine triangles;
  // Tri 9: 1 vertex inside (w > 0.2), Tri 10: 2 vertices inside (w > 0.2)
  std::vector<float> pos = {
      // Tri 0 (giant)
      -1.8f, -1.8f, 1.5f,
       1.8f, -1.8f, 1.5f,
       0.0f,  1.8f, 1.5f,
      // Near-clip 1 vertex in front (vtx 3: w=1.2; vtx 4,5: w=-0.3)
      -0.4f, -0.4f, 1.2f,
      -0.6f,  0.5f, -0.3f,
       0.5f,  0.4f, -0.3f,
      // Near-clip 2 vertices in front (vtx 6,7: w=1.0; vtx 8: w=-0.4)
       0.2f, -0.5f, 1.0f,
       0.6f,  0.2f, 1.0f,
      -0.4f,  0.6f, -0.4f,
  };
  std::vector<uint32_t> indices = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  // Add a 4x4 fine mesh patch in front at z = 0.9
  for (int y = 0; y <= 4; ++y)
  {
    for (int x = 0; x <= 4; ++x)
    {
      pos.push_back(-0.4f + 0.2f * static_cast<float>(x));
      pos.push_back(-0.4f + 0.2f * static_cast<float>(y));
      pos.push_back(0.9f);
    }
  }
  const uint32_t base_v = 9u;
  for (int y = 0; y < 4; ++y)
  {
    for (int x = 0; x < 4; ++x)
    {
      uint32_t v00 = base_v + static_cast<uint32_t>(y * 5 + x);
      uint32_t v10 = v00 + 1u;
      uint32_t v01 = v00 + 5u;
      uint32_t v11 = v01 + 1u;
      indices.insert(indices.end(), {v00, v10, v11, v00, v11, v01});
    }
  }

  for (GeometryMode gmode : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions opts{};
    opts.geometry_mode = gmode;
    opts.clip_near_plane = true;
    opts.near_w_epsilon = 0.2f;
    opts.fill_rule = FillRule::TopLeft;

    GeometryBuffer geom;
    ASSERT_TRUE(cpu::rasterize({pos, indices}, mvp, res, geom, opts).has_value());

    std::size_t giant_cov = 0, clip1_cov = 0, clip2_cov = 0, fine_cov = 0;
    for (const auto &gp : geom.pixels)
    {
      if (gp.tri_id == 1u) ++giant_cov;
      else if (gp.tri_id == 2u) ++clip1_cov;
      else if (gp.tri_id == 3u) ++clip2_cov;
      else if (gp.tri_id > 3u) ++fine_cov;
    }
    EXPECT_GT(giant_cov, 4096u);
    EXPECT_GT(clip1_cov, 10u);
    EXPECT_GT(clip2_cov, 10u);
    EXPECT_GT(fine_cov, 100u);
  }
}
