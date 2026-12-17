#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#ifdef BARYGRAD_HAS_D3D12

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{

using namespace barygrad;

// Simple perspective projection matrix (column-major) for non-trivial clip_w != 1 tests.
Mat4 make_perspective_mvp() noexcept
{
  // Maps z in [1.0, 5.0] into clip_w > 0 with perspective foreshortening.
  // Column-major: m[col * 4 + row]
  Mat4 m{};
  m[0] = 1.5f;   // (0,0)
  m[5] = 1.5f;   // (1,1)
  m[10] = 0.5f;  // (2,2)
  m[11] = 1.0f;  // (3,2): clip.w = z + 2.0
  m[14] = 0.2f;  // (2,3)
  m[15] = 2.0f;  // (3,3)
  return m;
}

TEST(D3D12ParityTest, RasterizeInterpolateAntialiasMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> positions = {
      -0.6f, -0.5f, 0.2f,
       0.7f, -0.4f, 0.3f,
       0.1f,  0.7f, 0.25f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 1.0f};
  MeshView mesh{positions, indices};
  VertexAttrView attr{colors, 3};
  Mat4 mvp = identity_mat4();
  constexpr Resolution res{64, 64};

  GeometryBuffer geom_cpu, geom_gpu;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom_cpu).has_value());
  auto r_gpu = d3d12::rasterize(ctx, mesh, mvp, res, geom_gpu);
  ASSERT_TRUE(r_gpu.has_value()) << r_gpu.error().message;

  int tri_mismatch = 0;
  for (std::size_t i = 0; i < res.num_pixels(); ++i)
  {
    if (geom_cpu.pixels[i].tri_id != geom_gpu.pixels[i].tri_id)
    {
      ++tri_mismatch;
      continue;
    }
    if (geom_cpu.pixels[i].tri_id != 0)
    {
      EXPECT_NEAR(geom_cpu.pixels[i].u, geom_gpu.pixels[i].u, 1e-4f);
      EXPECT_NEAR(geom_cpu.pixels[i].v, geom_gpu.pixels[i].v, 1e-4f);
      EXPECT_NEAR(geom_cpu.pixels[i].depth, geom_gpu.pixels[i].depth, 1e-4f);
    }
  }
  EXPECT_LE(tri_mismatch, 4);

  ImageBuffer img_cpu, img_gpu;
  ASSERT_TRUE(cpu::interpolate(mesh, mvp, geom_cpu, attr, img_cpu).has_value());
  auto i_gpu = d3d12::interpolate(ctx, mesh, mvp, geom_cpu, attr, img_gpu);
  ASSERT_TRUE(i_gpu.has_value()) << i_gpu.error().message;
  for (std::size_t i = 0; i < img_cpu.data.size(); ++i)
    EXPECT_NEAR(img_cpu.data[i], img_gpu.data[i], 1e-4f);

  ImageBuffer aa_cpu, aa_gpu;
  ASSERT_TRUE(cpu::antialias(mesh, mvp, geom_cpu, img_cpu, aa_cpu).has_value());
  auto a_gpu = d3d12::antialias(ctx, mesh, mvp, geom_cpu, img_cpu, aa_gpu);
  ASSERT_TRUE(a_gpu.has_value()) << a_gpu.error().message;
  for (std::size_t i = 0; i < aa_cpu.data.size(); ++i)
    EXPECT_NEAR(aa_cpu.data[i], aa_gpu.data[i], 1e-3f);
}

TEST(D3D12ParityTest, Pix2TriAndPix2DepthMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> positions = {
      -0.5f, -0.4f, 0.3f,
       0.6f, -0.3f, 0.4f,
       0.0f,  0.6f, 0.35f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  MeshView mesh{positions, indices};
  Mat4 mvp = identity_mat4();
  constexpr Resolution res{32, 32};

  ScalarBuffer<uint32_t> tri_cpu, tri_gpu;
  ScalarBuffer<float> depth_cpu, depth_gpu;
  ASSERT_TRUE(cpu::pix2tri(mesh, mvp, res, tri_cpu).has_value());
  auto pt_gpu = d3d12::pix2tri(ctx, mesh, mvp, res, tri_gpu);
  ASSERT_TRUE(pt_gpu.has_value()) << pt_gpu.error().message;

  ASSERT_TRUE(cpu::pix2depth(mesh, mvp, res, depth_cpu).has_value());
  auto pd_gpu = d3d12::pix2depth(ctx, mesh, mvp, res, depth_gpu);
  ASSERT_TRUE(pd_gpu.has_value()) << pd_gpu.error().message;

  int mismatch = 0;
  for (std::size_t i = 0; i < res.num_pixels(); ++i)
  {
    if (tri_cpu.data[i] != tri_gpu.data[i])
    {
      ++mismatch;
      continue;
    }
    EXPECT_NEAR(depth_cpu.data[i], depth_gpu.data[i], 1e-4f);
  }
  EXPECT_LE(mismatch, 2);
}

TEST(D3D12ParityTest, TextureForwardAndBackwardMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> positions = {
      -0.7f, -0.7f, 0.2f,
       0.7f, -0.7f, 0.2f,
       0.0f,  0.7f, 0.2f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  // Deliberately span slightly beyond [0, 1] to exercise boundary modes.
  const std::vector<float> uvs = {
      -0.1f, -0.1f,
       1.1f,  0.1f,
       0.5f,  1.1f};
  MeshView mesh{positions, indices};
  VertexAttrView uv_attr{uvs, 2};
  Mat4 mvp = identity_mat4();
  constexpr Resolution res{32, 32};

  GeometryBuffer geom;
  ImageBuffer uv_img;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate(mesh, mvp, geom, uv_attr, uv_img).has_value());

  constexpr Resolution tex_res{8, 8};
  constexpr int C = 3;
  std::vector<float> tex_data(tex_res.num_pixels() * C);
  for (int y = 0; y < tex_res.height; ++y)
  {
    for (int x = 0; x < tex_res.width; ++x)
    {
      const std::size_t idx = (static_cast<std::size_t>(y) * tex_res.width + x) * C;
      tex_data[idx + 0] = static_cast<float>(x) / 7.0f;
      tex_data[idx + 1] = static_cast<float>(y) / 7.0f;
      tex_data[idx + 2] = 0.25f + 0.5f * static_cast<float>((x + y) % 3) / 2.0f;
    }
  }
  TextureView tex{tex_data, tex_res, C};

  const std::vector<TextureBoundaryMode> modes = {
      TextureBoundaryMode::Clamp,
      TextureBoundaryMode::Wrap,
      TextureBoundaryMode::Zero};

  std::vector<float> dL_d_img(res.num_pixels() * C);
  for (std::size_t i = 0; i < dL_d_img.size(); ++i)
    dL_d_img[i] = 0.1f * static_cast<float>(static_cast<int>(i % 7) - 3);

  for (auto mode : modes)
  {
    TextureOptions opts{};
    opts.filter_mode = TextureFilterMode::Bilinear;
    opts.boundary_mode = mode;

    ImageBuffer out_cpu, out_gpu;
    ASSERT_TRUE(cpu::texture(tex, uv_img, geom, out_cpu, opts).has_value());
    auto tf_gpu = d3d12::texture(ctx, tex, uv_img, geom, out_gpu, opts);
    ASSERT_TRUE(tf_gpu.has_value()) << tf_gpu.error().message;

    ASSERT_EQ(out_cpu.data.size(), out_gpu.data.size());
    for (std::size_t i = 0; i < out_cpu.data.size(); ++i)
      EXPECT_NEAR(out_cpu.data[i], out_gpu.data[i], 1e-4f);

    std::vector<float> gtex_cpu(tex_data.size(), 0.0f);
    std::vector<float> gtex_gpu(tex_data.size(), 0.0f);
    std::vector<float> guv_cpu(res.num_pixels() * 2, 0.0f);
    std::vector<float> guv_gpu(res.num_pixels() * 2, 0.0f);

    ASSERT_TRUE(cpu::texture_backward(
        tex, uv_img, geom, dL_d_img, TextureGradView{gtex_cpu, tex_res, C}, guv_cpu, opts).has_value());
    auto tb_gpu = d3d12::texture_backward(
        ctx, tex, uv_img, geom, dL_d_img, TextureGradView{gtex_gpu, tex_res, C}, guv_gpu, opts);
    ASSERT_TRUE(tb_gpu.has_value()) << tb_gpu.error().message;

    for (std::size_t i = 0; i < gtex_cpu.size(); ++i)
      EXPECT_NEAR(gtex_cpu[i], gtex_gpu[i], 1e-3f) << "tex grad idx=" << i;
    for (std::size_t i = 0; i < guv_cpu.size(); ++i)
      EXPECT_NEAR(guv_cpu[i], guv_gpu[i], 1e-3f) << "uv grad idx=" << i;
  }
}

TEST(D3D12ParityTest, InterpolateAndRasterizeBackwardMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> positions = {
      -0.8f, -0.6f, 0.4f,
       0.9f, -0.5f, 1.1f,
       0.1f,  0.8f, 0.7f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.1f,
      0.1f, 0.9f, 0.3f,
      0.2f, 0.3f, 1.0f};
  MeshView mesh{positions, indices};
  VertexAttrView attr{colors, 3};
  Mat4 mvp = make_perspective_mvp();
  constexpr Resolution res{32, 32};

  GeometryBuffer geom;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom).has_value());

  const std::size_t n_pix = res.num_pixels();
  std::vector<float> dL_d_img(n_pix * 3);
  std::vector<float> dL_d_depth(n_pix);
  for (std::size_t i = 0; i < n_pix * 3; ++i)
    dL_d_img[i] = 0.05f * static_cast<float>(static_cast<int>(i % 5) - 2);
  for (std::size_t i = 0; i < n_pix; ++i)
    dL_d_depth[i] = 0.02f * static_cast<float>(static_cast<int>(i % 3) - 1);

  std::vector<float> gattr_cpu(colors.size(), 0.0f), gattr_gpu(colors.size(), 0.0f);
  std::vector<float> guv_cpu(n_pix * 2, 0.0f), guv_gpu(n_pix * 2, 0.0f);
  std::vector<float> gw_cpu(3, 0.0f), gw_gpu(3, 0.0f);

  ASSERT_TRUE(cpu::interpolate_backward(
      mesh, mvp, geom, attr, dL_d_img, VertexAttrGradView{gattr_cpu, 3}, guv_cpu, gw_cpu).has_value());
  auto ib_gpu = d3d12::interpolate_backward(
      ctx, mesh, mvp, geom, attr, dL_d_img, VertexAttrGradView{gattr_gpu, 3}, guv_gpu, gw_gpu);
  ASSERT_TRUE(ib_gpu.has_value()) << ib_gpu.error().message;

  for (std::size_t i = 0; i < gattr_cpu.size(); ++i)
    EXPECT_NEAR(gattr_cpu[i], gattr_gpu[i], 1e-3f) << "attr grad idx=" << i;
  for (std::size_t i = 0; i < guv_cpu.size(); ++i)
    EXPECT_NEAR(guv_cpu[i], guv_gpu[i], 1e-4f) << "uv grad idx=" << i;
  for (std::size_t i = 0; i < gw_cpu.size(); ++i)
    EXPECT_NEAR(gw_cpu[i], gw_gpu[i], 1e-3f) << "clip_w grad idx=" << i;

  std::vector<float> gpos_cpu(positions.size(), 0.0f);
  std::vector<float> gpos_gpu(positions.size(), 0.0f);

  RasterizeBackwardInput bwd_in{guv_cpu, dL_d_depth, gw_cpu};
  ASSERT_TRUE(cpu::rasterize_backward(mesh, mvp, geom, bwd_in, gpos_cpu).has_value());
  auto rb_gpu = d3d12::rasterize_backward(ctx, mesh, mvp, geom, bwd_in, gpos_gpu);
  ASSERT_TRUE(rb_gpu.has_value()) << rb_gpu.error().message;

  for (std::size_t i = 0; i < gpos_cpu.size(); ++i)
  {
    const float tol = std::max(1e-3f, 2e-3f * std::fabs(gpos_cpu[i]));
    EXPECT_NEAR(gpos_cpu[i], gpos_gpu[i], tol) << "pos grad idx=" << i;
  }
}

TEST(D3D12ParityTest, AntialiasBackwardMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> positions = {
      -0.55f, -0.45f, 0.25f,
       0.65f, -0.35f, 0.35f,
       0.05f,  0.65f, 0.30f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.2f,
      0.2f, 1.0f, 0.2f,
      0.2f, 0.2f, 1.0f};
  MeshView mesh{positions, indices};
  VertexAttrView attr{colors, 3};
  Mat4 mvp = identity_mat4();
  constexpr Resolution res{32, 32};

  GeometryBuffer geom;
  ImageBuffer img;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate(mesh, mvp, geom, attr, img).has_value());

  const std::size_t n_pix = res.num_pixels();
  std::vector<float> dL_d_aa(n_pix * 3);
  for (std::size_t i = 0; i < dL_d_aa.size(); ++i)
    dL_d_aa[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);

  std::vector<float> gimg_cpu(n_pix * 3, 0.0f), gimg_gpu(n_pix * 3, 0.0f);
  std::vector<float> gpos_cpu(positions.size(), 0.0f), gpos_gpu(positions.size(), 0.0f);

  ASSERT_TRUE(cpu::antialias_backward(mesh, mvp, geom, img, dL_d_aa, gimg_cpu, gpos_cpu).has_value());
  auto ab_gpu = d3d12::antialias_backward(ctx, mesh, mvp, geom, img, dL_d_aa, gimg_gpu, gpos_gpu);
  ASSERT_TRUE(ab_gpu.has_value()) << ab_gpu.error().message;

  for (std::size_t i = 0; i < gimg_cpu.size(); ++i)
    EXPECT_NEAR(gimg_cpu[i], gimg_gpu[i], 1e-3f) << "aa img grad idx=" << i;
  for (std::size_t i = 0; i < gpos_cpu.size(); ++i)
  {
    const float tol = std::max(1e-3f, 5e-3f * std::fabs(gpos_cpu[i]));
    EXPECT_NEAR(gpos_cpu[i], gpos_gpu[i], tol) << "aa pos grad idx=" << i;
  }
}

TEST(D3D12ParityTest, OptimizerReducesLoss)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr Resolution res{32, 32};
  const std::vector<float> target_pos = {
      -0.5f, -0.5f, 0.2f,
       0.5f, -0.5f, 0.2f,
       0.0f,  0.5f, 0.2f};
  const std::vector<float> init_pos = {
      -0.35f, -0.4f, 0.2f,
       0.45f, -0.35f, 0.2f,
       0.1f,   0.4f, 0.2f};
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.2f,
      0.2f, 1.0f, 0.2f,
      0.2f, 0.2f, 1.0f};
  Mat4 mvp = identity_mat4();

  GeometryBuffer target_geom;
  ImageBuffer target_img, target_aa;
  ASSERT_TRUE(cpu::rasterize(MeshView{target_pos, indices}, mvp, res, target_geom).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{target_pos, indices}, mvp, target_geom, VertexAttrView{colors, 3}, target_img).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{target_pos, indices}, mvp, target_geom, target_img, target_aa).has_value());

  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  ASSERT_TRUE(opt_res.has_value()) << opt_res.error().message;
  auto &opt = *opt_res;

  ASSERT_TRUE(opt.set_scene(MeshView{init_pos, indices}, VertexAttrView{colors, 3}, mvp).has_value());
  ASSERT_TRUE(opt.set_target_image(target_aa.data).has_value());

  auto loss1 = opt.run(1, 0.02f);
  ASSERT_TRUE(loss1.has_value()) << loss1.error().message;
  auto loss30 = opt.run(30, 0.02f);
  ASSERT_TRUE(loss30.has_value()) << loss30.error().message;
  EXPECT_LT(*loss30, *loss1);
}

TEST(D3D12ParityTest, DenseSubpixelGridRasterizeBackwardMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr int kGridN = 64;
  constexpr int kSide = kGridN + 1;
  constexpr std::size_t kNv = static_cast<std::size_t>(kSide * kSide);
  constexpr Resolution res{128, 128};
  constexpr int C = 3;

  std::vector<float> pos(kNv * 3);
  std::vector<float> attr(kNv * C);
  for (int y = 0; y < kSide; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(kGridN);
    for (int x = 0; x < kSide; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(kGridN);
      const std::size_t vi = static_cast<std::size_t>(y * kSide + x);
      pos[3 * vi + 0] = -0.8f + 1.6f * fx;
      pos[3 * vi + 1] = -0.8f + 1.6f * fy;
      pos[3 * vi + 2] = -2.5f + 0.15f * std::sin(fx * 6.283185f) * std::cos(fy * 6.283185f);
      attr[C * vi + 0] = 0.2f + 0.8f * fx;
      attr[C * vi + 1] = 0.2f + 0.8f * fy;
      attr[C * vi + 2] = 0.5f + 0.5f * std::sin((fx + fy) * 6.283185f);
    }
  }
  std::vector<uint32_t> idx;
  idx.reserve(static_cast<std::size_t>(kGridN * kGridN * 6));
  for (int y = 0; y < kGridN; ++y)
  {
    for (int x = 0; x < kGridN; ++x)
    {
      const uint32_t v00 = static_cast<uint32_t>(y * kSide + x);
      const uint32_t v10 = v00 + 1u;
      const uint32_t v01 = v00 + static_cast<uint32_t>(kSide);
      const uint32_t v11 = v01 + 1u;
      idx.insert(idx.end(), {v00, v10, v11, v00, v11, v01});
    }
  }

  const float f = 1.0f / std::tan(0.8f * 0.5f);
  const float zn = 0.1f, zf = 10.0f, nf = 1.0f / (zn - zf);
  const Mat4 mvp{
      f, 0.0f, 0.0f, 0.0f,
      0.0f, f, 0.0f, 0.0f,
      0.0f, 0.0f, (zf + zn) * nf, -1.0f,
      0.0f, 0.0f, (2.0f * zf * zn) * nf, 0.0f};

  std::vector<float> dL_img(res.num_pixels() * C);
  for (std::size_t i = 0; i < dL_img.size(); ++i)
    dL_img[i] = 0.01f * std::sin(static_cast<float>(i) * 0.037f);

  for (GeometryMode gm : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions ropts{};
    ropts.geometry_mode = gm;

    GeometryBuffer g_cpu, g_gpu;
    ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, g_cpu, ropts).has_value());
    ASSERT_TRUE(d3d12::rasterize(ctx, MeshView{pos, idx}, mvp, res, g_gpu, ropts).has_value());

    std::vector<float> ga_c(kNv * C, 0.0f), duv_c(res.num_pixels() * 2, 0.0f), dcw_c(kNv, 0.0f), gp_c(kNv * 3, 0.0f);
    std::vector<float> ga_s(kNv * C, 0.0f), duv_s(res.num_pixels() * 2, 0.0f), dcw_s(kNv, 0.0f), gp_s(kNv * 3, 0.0f);
    std::vector<float> ga_g(kNv * C, 0.0f), duv_g(res.num_pixels() * 2, 0.0f), dcw_g(kNv, 0.0f), gp_g(kNv * 3, 0.0f);

    ASSERT_TRUE(cpu::interpolate_backward(
                    MeshView{pos, idx}, mvp, g_cpu, {attr, C}, dL_img, {ga_c, C}, duv_c, dcw_c)
                    .has_value());
    ASSERT_TRUE(cpu::rasterize_backward(
                    MeshView{pos, idx}, mvp, g_cpu, {duv_c, {}, dcw_c}, gp_c)
                    .has_value());

    ASSERT_TRUE(d3d12::interpolate_backward(
                    ctx, MeshView{pos, idx}, mvp, g_cpu, {attr, C}, dL_img, {ga_s, C}, duv_s, dcw_s)
                    .has_value());
    ASSERT_TRUE(d3d12::rasterize_backward(
                    ctx, MeshView{pos, idx}, mvp, g_cpu, {duv_s, {}, dcw_s}, gp_s)
                    .has_value());

    ASSERT_TRUE(d3d12::interpolate_backward(
                    ctx, MeshView{pos, idx}, mvp, g_gpu, {attr, C}, dL_img, {ga_g, C}, duv_g, dcw_g)
                    .has_value());
    ASSERT_TRUE(d3d12::rasterize_backward(
                    ctx, MeshView{pos, idx}, mvp, g_gpu, {duv_g, {}, dcw_g}, gp_g)
                    .has_value());

    double diff2_same = 0.0, diff2_e2e = 0.0, ref2 = 0.0;
    for (std::size_t i = 0; i < gp_c.size(); ++i)
    {
      const double ds = static_cast<double>(gp_s[i]) - static_cast<double>(gp_c[i]);
      const double de = static_cast<double>(gp_g[i]) - static_cast<double>(gp_c[i]);
      const double r = static_cast<double>(gp_c[i]);
      diff2_same += ds * ds;
      diff2_e2e += de * de;
      ref2 += r * r;
    }
    EXPECT_GT(ref2, 1e-3);
    EXPECT_LT(std::sqrt(diff2_same / ref2), 1e-4);
    EXPECT_LT(std::sqrt(diff2_e2e / ref2), 1e-2);
  }
}

TEST(D3D12ParityTest, FusedInterpolateRasterizeBackwardMatchesCpuAndGpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr int kGridN = 24;
  constexpr int kSide = kGridN + 1;
  constexpr std::size_t kNv = static_cast<std::size_t>(kSide * kSide);
  constexpr Resolution res{64, 64};
  constexpr int C = 3;

  std::vector<float> pos(kNv * 3);
  std::vector<float> attr(kNv * C);
  for (int y = 0; y < kSide; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(kGridN);
    for (int x = 0; x < kSide; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(kGridN);
      const std::size_t vi = static_cast<std::size_t>(y * kSide + x);
      pos[3 * vi + 0] = -0.75f + 1.5f * fx;
      pos[3 * vi + 1] = -0.75f + 1.5f * fy;
      pos[3 * vi + 2] = -2.4f + 0.12f * std::sin(fx * 6.283185f) * std::cos(fy * 6.283185f);
      attr[C * vi + 0] = 0.2f + 0.8f * fx;
      attr[C * vi + 1] = 0.2f + 0.8f * fy;
      attr[C * vi + 2] = 0.5f + 0.4f * std::cos(fx * 3.14159f);
    }
  }
  std::vector<uint32_t> idx;
  for (int y = 0; y < kGridN; ++y)
  {
    for (int x = 0; x < kGridN; ++x)
    {
      const uint32_t v00 = static_cast<uint32_t>(y * kSide + x);
      const uint32_t v10 = v00 + 1u;
      const uint32_t v01 = v00 + static_cast<uint32_t>(kSide);
      const uint32_t v11 = v01 + 1u;
      idx.insert(idx.end(), {v00, v10, v11, v00, v11, v01});
    }
  }

  const float f = 1.0f / std::tan(0.8f * 0.5f);
  const float zn = 0.1f, zf = 10.0f, nf = 1.0f / (zn - zf);
  const Mat4 mvp{
      f, 0.0f, 0.0f, 0.0f,
      0.0f, f, 0.0f, 0.0f,
      0.0f, 0.0f, (zf + zn) * nf, -1.0f,
      0.0f, 0.0f, (2.0f * zf * zn) * nf, 0.0f};

  std::vector<float> dL_img(res.num_pixels() * C);
  std::vector<float> dL_dep(res.num_pixels());
  for (std::size_t i = 0; i < dL_img.size(); ++i)
    dL_img[i] = 0.01f * std::sin(static_cast<float>(i) * 0.037f);
  for (std::size_t i = 0; i < dL_dep.size(); ++i)
    dL_dep[i] = 0.005f * std::cos(static_cast<float>(i) * 0.029f);

  for (GeometryMode gm : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions ropts{};
    ropts.geometry_mode = gm;

    GeometryBuffer g_cpu;
    ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, g_cpu, ropts).has_value());

    std::vector<float> gp_c(kNv * 3, 0.0f), ga_c(kNv * C, 0.0f);
    std::vector<float> gp_h(kNv * 3, 0.0f), ga_h(kNv * C, 0.0f);
    ASSERT_TRUE(cpu::interpolate_rasterize_backward(
                    MeshView{pos, idx}, mvp, g_cpu, {attr, C}, dL_img, gp_c, {ga_c, C}, dL_dep)
                    .has_value());
    ASSERT_TRUE(d3d12::interpolate_rasterize_backward(
                    ctx, MeshView{pos, idx}, mvp, g_cpu, {attr, C}, dL_img, gp_h, {ga_h, C}, dL_dep)
                    .has_value());

    auto d_pos = d3d12::DeviceBuffer::from_span<float>(ctx, pos);
    auto d_idx = d3d12::DeviceBuffer::from_span<uint32_t>(ctx, idx);
    auto d_attr = d3d12::DeviceBuffer::from_span<float>(ctx, attr);
    auto d_geom = d3d12::DeviceBuffer::from_bytes(
        ctx, std::as_bytes(std::span<const GeometryPixel>(g_cpu.pixels)));
    auto d_img = d3d12::DeviceBuffer::from_span<float>(ctx, dL_img);
    auto d_dep = d3d12::DeviceBuffer::from_span<float>(ctx, dL_dep);
    auto d_gp = d3d12::DeviceBuffer::create(ctx, pos.size() * sizeof(float));
    auto d_ga = d3d12::DeviceBuffer::create(ctx, attr.size() * sizeof(float));
    ASSERT_TRUE(d_pos && d_idx && d_attr && d_geom && d_img && d_dep && d_gp && d_ga);
    ASSERT_TRUE(d_gp->clear_zero(ctx).has_value());
    ASSERT_TRUE(d_ga->clear_zero(ctx).has_value());

    const d3d12::GpuMeshView gm_view{d_pos.operator->(), d_idx.operator->(), kNv, idx.size() / 3};
    ASSERT_TRUE(d3d12::interpolate_rasterize_backward_gpu(
                    ctx, gm_view, mvp, res, *d_geom, *d_attr, C, *d_img, d_gp.operator->(), d_ga.operator->(), d_dep.operator->(), ropts)
                    .has_value());
    std::vector<float> gp_g(kNv * 3, 0.0f), ga_g(kNv * C, 0.0f);
    ASSERT_TRUE(d_gp->download<float>(ctx, gp_g).has_value());
    ASSERT_TRUE(d_ga->download<float>(ctx, ga_g).has_value());

    double diff_p2 = 0.0, diff_gp2 = 0.0, ref_p2 = 0.0;
    double diff_a2 = 0.0, diff_ga2 = 0.0, ref_a2 = 0.0;
    for (std::size_t i = 0; i < gp_c.size(); ++i)
    {
      const double dh = static_cast<double>(gp_h[i]) - static_cast<double>(gp_c[i]);
      const double dg = static_cast<double>(gp_g[i]) - static_cast<double>(gp_c[i]);
      diff_p2 += dh * dh;
      diff_gp2 += dg * dg;
      ref_p2 += static_cast<double>(gp_c[i]) * static_cast<double>(gp_c[i]);
    }
    for (std::size_t i = 0; i < ga_c.size(); ++i)
    {
      const double dh = static_cast<double>(ga_h[i]) - static_cast<double>(ga_c[i]);
      const double dg = static_cast<double>(ga_g[i]) - static_cast<double>(ga_c[i]);
      diff_a2 += dh * dh;
      diff_ga2 += dg * dg;
      ref_a2 += static_cast<double>(ga_c[i]) * static_cast<double>(ga_c[i]);
    }
    EXPECT_GT(ref_p2, 1e-4);
    EXPECT_GT(ref_a2, 1e-4);
    EXPECT_LT(std::sqrt(diff_p2 / ref_p2), 1e-4);
    EXPECT_LT(std::sqrt(diff_gp2 / ref_p2), 1e-4);
    EXPECT_LT(std::sqrt(diff_a2 / ref_a2), 1e-4);
    EXPECT_LT(std::sqrt(diff_ga2 / ref_a2), 1e-4);
  }
}

TEST(D3D12ParityTest, DirectPass1AndDualExtractMatchCpuAcrossConventions)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr int kGridN = 10; // 200 triangles -> triggers ProjectVerticesGeneral & scanline spans
  constexpr int kSide = kGridN + 1;
  constexpr std::size_t kNv = static_cast<std::size_t>(kSide * kSide);
  constexpr Resolution res{80, 64};

  std::vector<float> pos(kNv * 3);
  for (int y = 0; y < kSide; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(kGridN);
    for (int x = 0; x < kSide; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(kGridN);
      const std::size_t vi = static_cast<std::size_t>(y * kSide + x);
      pos[3 * vi + 0] = -0.8f + 1.6f * fx;
      pos[3 * vi + 1] = -0.8f + 1.6f * fy;
      pos[3 * vi + 2] = -2.2f + 0.2f * std::sin(fx * 5.0f) * std::cos(fy * 4.0f);
    }
  }
  std::vector<uint32_t> idx;
  for (int y = 0; y < kGridN; ++y)
  {
    for (int x = 0; x < kGridN; ++x)
    {
      const uint32_t v00 = static_cast<uint32_t>(y * kSide + x);
      const uint32_t v10 = v00 + 1u;
      const uint32_t v01 = v00 + static_cast<uint32_t>(kSide);
      const uint32_t v11 = v01 + 1u;
      idx.insert(idx.end(), {v00, v10, v11, v00, v11, v01});
    }
  }

  const float f = 1.0f / std::tan(0.8f * 0.5f);
  const float zn = 0.1f, zf = 10.0f, nf = 1.0f / (zn - zf);
  const Mat4 mvp{
      f, 0.0f, 0.0f, 0.0f,
      0.0f, f, 0.0f, 0.0f,
      0.0f, 0.0f, (zf + zn) * nf, -1.0f,
      0.0f, 0.0f, (2.0f * zf * zn) * nf, 0.0f};
  const std::vector<Mat4> mvps{mvp, mvp};
  const std::vector<Viewport> vps{{0, 0, 40, 64}, {40, 0, 40, 64}};

  auto d_pos = d3d12::DeviceBuffer::from_span<float>(ctx, pos);
  auto d_idx = d3d12::DeviceBuffer::from_span<uint32_t>(ctx, idx);
  auto d_geom = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(GeometryPixel));
  auto d_depth_id = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(uint64_t));
  auto d_depth = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(float));
  auto d_tid = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(uint32_t));
  auto d_depth_dual = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(float));
  auto d_tid_dual = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * sizeof(uint32_t));
  ASSERT_TRUE(d_pos && d_idx && d_geom && d_depth_id && d_depth && d_tid && d_depth_dual && d_tid_dual);
  const d3d12::GpuMeshView gm_view{d_pos.operator->(), d_idx.operator->(), kNv, idx.size() / 3};

  for (GeometryMode gm : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions opts{};
    opts.geometry_mode = gm;
    opts.fill_rule = FillRule::TopLeft;
    opts.depth_mapping = DepthMapping::ZeroToOne;
    opts.background_depth = 1.0f;

    GeometryBuffer geom_cpu;
    ScalarBuffer<uint32_t> tri_cpu, tri_host, tri_gpu, tri_dual;
    ScalarBuffer<float> dep_cpu, dep_host, dep_gpu, dep_dual;
    tri_gpu.resize(res, 0u);
    tri_dual.resize(res, 0u);
    dep_gpu.resize(res, 0.0f);
    dep_dual.resize(res, 0.0f);

    ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvps, vps, res, geom_cpu, opts).has_value());
    ASSERT_TRUE(cpu::extract_tri_id(geom_cpu, tri_cpu).has_value());
    ASSERT_TRUE(cpu::extract_depth(geom_cpu, dep_cpu).has_value());

    ASSERT_TRUE(d3d12::pix2tri(ctx, MeshView{pos, idx}, mvps, vps, res, tri_host, opts).has_value());
    ASSERT_TRUE(d3d12::pix2depth(ctx, MeshView{pos, idx}, mvps, vps, res, dep_host, opts).has_value());
    ASSERT_TRUE(d3d12::rasterize_depth_id_gpu(ctx, gm_view, mvps, vps, res, *d_depth_id, opts).has_value());
    ASSERT_TRUE(d3d12::pix2tri_gpu(ctx, gm_view, mvps, vps, res, *d_tid, nullptr, opts).has_value());
    ASSERT_TRUE(d3d12::pix2depth_gpu(ctx, gm_view, mvps, vps, res, *d_depth, nullptr, opts).has_value());
    ASSERT_TRUE(d3d12::rasterize_gpu(ctx, gm_view, mvps, vps, res, *d_geom, nullptr, opts).has_value());
    ASSERT_TRUE(d3d12::extract_depth_and_tri_id_gpu(ctx, res, *d_geom, *d_depth_dual, *d_tid_dual).has_value());
    ASSERT_TRUE(d3d12::pix2depth_and_tri_gpu(ctx, gm_view, mvps, vps, res, *d_depth_dual, *d_tid_dual, nullptr, opts).has_value());

    ASSERT_TRUE(d_tid->download<uint32_t>(ctx, tri_gpu.data).has_value());
    ASSERT_TRUE(d_depth->download<float>(ctx, dep_gpu.data).has_value());
    ASSERT_TRUE(d_tid_dual->download<uint32_t>(ctx, tri_dual.data).has_value());
    ASSERT_TRUE(d_depth_dual->download<float>(ctx, dep_dual.data).has_value());

    std::vector<uint64_t> packed(res.num_pixels());
    ASSERT_TRUE(d_depth_id->download<uint64_t>(ctx, packed).has_value());

    int mismatches = 0;
    for (std::size_t i = 0; i < res.num_pixels(); ++i)
    {
      EXPECT_EQ(tri_host.data[i], tri_gpu.data[i]);
      EXPECT_EQ(tri_host.data[i], tri_dual.data[i]);
      EXPECT_EQ(static_cast<uint32_t>(packed[i] & 0xFFFFFFFFull), tri_gpu.data[i]);
      EXPECT_NEAR(dep_host.data[i], dep_gpu.data[i], 1e-6f);
      EXPECT_NEAR(dep_host.data[i], dep_dual.data[i], 1e-6f);
      if (tri_cpu.data[i] != tri_gpu.data[i])
      {
        ++mismatches;
        continue;
      }
      EXPECT_NEAR(dep_cpu.data[i], dep_gpu.data[i], 1e-4f);
    }
    EXPECT_LE(mismatches, 8);
  }
}

TEST(D3D12ParityTest, GradAccumFixed64ExtremeRangesAndBatchAccumParity)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // Two adjacent triangles so vertex gradients collide on shared vertices (0, 1).
  const std::vector<float> pos = {
      -0.6f, -0.5f, 1.5f,
       0.6f, -0.4f, 1.8f,
       0.0f,  0.7f, 1.4f,
       0.7f,  0.6f, 2.0f};
  const std::vector<uint32_t> idx = {0, 1, 2, 1, 3, 2};
  const std::vector<float> attr = {
      0.9f, 0.2f, 0.1f,
      0.1f, 0.8f, 0.3f,
      0.2f, 0.3f, 0.9f,
      0.7f, 0.6f, 0.2f};
  constexpr Resolution res{64, 64};
  const Mat4 mvp = make_perspective_mvp();

  RasterizeOptions opts{};
  opts.geometry_mode = GeometryMode::RayPlane;
  opts.depth_mapping = DepthMapping::ZeroToOne;

  GeometryBuffer geom_cpu;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, idx}, mvp, res, geom_cpu, opts).has_value());

  auto d_pos = d3d12::DeviceBuffer::from_span<const float>(ctx, pos);
  auto d_idx = d3d12::DeviceBuffer::from_span<const uint32_t>(ctx, idx);
  auto d_attr = d3d12::DeviceBuffer::from_span<const float>(ctx, attr);
  auto d_geom = d3d12::DeviceBuffer::from_span<GeometryPixel>(ctx, geom_cpu.pixels);
  auto d_gnrm = d3d12::DeviceBuffer::create(ctx, 2ULL * 3ULL * sizeof(float));
  auto d_gimg = d3d12::DeviceBuffer::create(ctx, res.num_pixels() * 3ULL * sizeof(float));
  auto d_gpos = d3d12::DeviceBuffer::create(ctx, 4ULL * 3ULL * sizeof(float));
  auto d_gattr = d3d12::DeviceBuffer::create(ctx, 4ULL * 3ULL * sizeof(float));
  ASSERT_TRUE(d_pos && d_idx && d_attr && d_geom && d_gnrm && d_gimg && d_gpos && d_gattr);

  const d3d12::GpuMeshView gm_view{d_pos.operator->(), d_idx.operator->(), 4, 2};

  // Exercises fixed-point tier 0 (2^44), tier 1 (2^22), and 32-bit float CAS fallback (1e6).
  for (float scale : {1e-9f, 1e-5f, 0.2f, 100.0f, 1e6f})
  {
    const std::vector<float> base_gnrm = {0.3f, -0.7f, 0.5f, -0.4f, 0.9f, -0.2f};
    std::vector<float> gnrm(base_gnrm.size());
    for (std::size_t i = 0; i < gnrm.size(); ++i)
      gnrm[i] = base_gnrm[i] * scale;

    std::vector<float> cpu_gp_nrm(12, 0.0f);
    ASSERT_TRUE(cpu::tri_normals_backward(MeshView{pos, idx}, gnrm, cpu_gp_nrm).has_value());

    ASSERT_TRUE(d_gnrm->upload<float>(ctx, gnrm).has_value());
    const std::vector<float> zeros12(12, 0.0f);
    ASSERT_TRUE(d_gpos->upload<const float>(ctx, zeros12).has_value());
    ASSERT_TRUE(d3d12::tri_normals_backward_gpu(ctx, gm_view, *d_gnrm, *d_gpos).has_value());

    std::vector<float> gpu_gp_nrm(12, 0.0f);
    ASSERT_TRUE(d_gpos->download<float>(ctx, gpu_gp_nrm).has_value());
    for (std::size_t i = 0; i < 12; ++i)
    {
      const float tol = std::max(1e-13f, std::abs(cpu_gp_nrm[i]) * 1e-3f);
      EXPECT_NEAR(gpu_gp_nrm[i], cpu_gp_nrm[i], tol) << "tri_normals scale=" << scale << " idx=" << i;
    }

    std::vector<float> gimg(res.num_pixels() * 3ULL, 0.0f);
    for (std::size_t i = 0; i < res.num_pixels(); ++i)
    {
      gimg[i * 3 + 0] = 0.0015f * scale * (static_cast<float>((i % 13) + 1) / 13.0f);
      gimg[i * 3 + 1] = -0.0011f * scale;
      gimg[i * 3 + 2] = 0.0007f * scale;
    }

    std::vector<float> cpu_gpos(12, 0.0f);
    std::vector<float> cpu_gattr(12, 0.0f);
    ASSERT_TRUE(cpu::interpolate_rasterize_backward(
                    MeshView{pos, idx}, mvp, geom_cpu, VertexAttrView{attr, 3},
                    gimg, cpu_gpos, VertexAttrGradView{cpu_gattr, 3})
                    .has_value());

    ASSERT_TRUE(d_gimg->upload<float>(ctx, gimg).has_value());
    ASSERT_TRUE(d_gpos->upload<const float>(ctx, zeros12).has_value());
    ASSERT_TRUE(d_gattr->upload<const float>(ctx, zeros12).has_value());
    ASSERT_TRUE(d3d12::interpolate_rasterize_backward_gpu(
                    ctx, gm_view, mvp, res, *d_geom, *d_attr, 3,
                    *d_gimg, d_gpos.operator->(), d_gattr.operator->(), nullptr, opts)
                    .has_value());

    std::vector<float> gpu_gpos(12, 0.0f);
    std::vector<float> gpu_gattr(12, 0.0f);
    ASSERT_TRUE(d_gpos->download<float>(ctx, gpu_gpos).has_value());
    ASSERT_TRUE(d_gattr->download<float>(ctx, gpu_gattr).has_value());
    for (std::size_t i = 0; i < 12; ++i)
    {
      const float tol_p = std::max(1e-13f, std::abs(cpu_gpos[i]) * 2e-3f);
      const float tol_a = std::max(1e-13f, std::abs(cpu_gattr[i]) * 2e-3f);
      EXPECT_NEAR(gpu_gpos[i], cpu_gpos[i], tol_p) << "interp_pos scale=" << scale << " idx=" << i;
      EXPECT_NEAR(gpu_gattr[i], cpu_gattr[i], tol_a) << "interp_attr scale=" << scale << " idx=" << i;
    }
  }

  // Batch += accumulation check with non-zero seed buffers.
  const std::vector<float> seed_pos = {
      0.25f, -0.5f, 1.0f, -0.125f, 0.75f, -1.5f,
      0.5f, 0.125f, -0.25f, 1.25f, -0.75f, 0.375f};
  const std::vector<float> seed_attr = {
      -0.5f, 0.25f, 0.125f, 1.0f, -1.25f, 0.5f,
      0.375f, -0.75f, 0.625f, -0.125f, 0.875f, -0.25f};
  const std::vector<float> gnrm = {0.1f, -0.2f, 0.15f, -0.05f, 0.3f, -0.1f};
  std::vector<float> gimg(res.num_pixels() * 3ULL, 0.002f);

  std::vector<float> cpu_pos_acc = seed_pos;
  std::vector<float> cpu_attr_acc = seed_attr;
  for (int rep = 0; rep < 2; ++rep)
  {
    ASSERT_TRUE(cpu::tri_normals_backward(MeshView{pos, idx}, gnrm, cpu_pos_acc).has_value());
    ASSERT_TRUE(cpu::interpolate_rasterize_backward(
                    MeshView{pos, idx}, mvp, geom_cpu, VertexAttrView{attr, 3},
                    gimg, cpu_pos_acc, VertexAttrGradView{cpu_attr_acc, 3})
                    .has_value());
  }

  ASSERT_TRUE(d_gnrm->upload<const float>(ctx, gnrm).has_value());
  ASSERT_TRUE(d_gimg->upload<float>(ctx, gimg).has_value());
  ASSERT_TRUE(d_gpos->upload<const float>(ctx, seed_pos).has_value());
  ASSERT_TRUE(d_gattr->upload<const float>(ctx, seed_attr).has_value());

  ASSERT_TRUE(ctx.begin_batch().has_value());
  for (int rep = 0; rep < 2; ++rep)
  {
    ASSERT_TRUE(d3d12::tri_normals_backward_gpu(ctx, gm_view, *d_gnrm, *d_gpos).has_value());
    ASSERT_TRUE(d3d12::interpolate_rasterize_backward_gpu(
                    ctx, gm_view, mvp, res, *d_geom, *d_attr, 3,
                    *d_gimg, d_gpos.operator->(), d_gattr.operator->(), nullptr, opts)
                    .has_value());
  }
  ASSERT_TRUE(ctx.submit_batch().has_value());

  std::vector<float> gpu_pos_acc(12, 0.0f);
  std::vector<float> gpu_attr_acc(12, 0.0f);
  ASSERT_TRUE(d_gpos->download<float>(ctx, gpu_pos_acc).has_value());
  ASSERT_TRUE(d_gattr->download<float>(ctx, gpu_attr_acc).has_value());
  for (std::size_t i = 0; i < 12; ++i)
  {
    EXPECT_NEAR(gpu_pos_acc[i], cpu_pos_acc[i], 1e-4f) << "batch pos idx=" << i;
    EXPECT_NEAR(gpu_attr_acc[i], cpu_attr_acc[i], 1e-4f) << "batch attr idx=" << i;
  }
}

TEST(D3D12ParityTest, LargeTriangleAndNearClipPass1AndBackwardMatchCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr Resolution res{160, 128};
  Mat4 mvp{};
  mvp[0] = 1.0f;
  mvp[5] = 1.0f;
  mvp[10] = 0.8f;
  mvp[11] = 1.0f; // clip.w = z
  mvp[14] = -0.2f;
  mvp[15] = 0.0f;

  // Giant background triangle (>10k px -> ExecuteIndirect RasterizeLargeTri) +
  // fine grid patch in front + 1-vtx-in & 2-vtx-in near-clipped triangles.
  std::vector<float> pos = {
      -2.5f, -2.5f, 1.8f,
       2.5f, -2.5f, 1.8f,
       0.0f,  2.5f, 1.8f,
      // Near-clip 1 vertex in front (w=1.1) and 2 behind (w=-0.2)
      -0.45f, -0.35f, 1.1f,
      -0.65f,  0.55f, -0.2f,
       0.55f,  0.45f, -0.2f,
      // Near-clip 2 vertices in front (w=1.03) and 1 behind (w=-0.3)
       0.27f, -0.53f, 1.03f,
       0.67f,  0.23f, 1.03f,
      -0.37f,  0.63f, -0.3f,
  };
  std::vector<uint32_t> idx = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  for (int y = 0; y <= 6; ++y)
  {
    for (int x = 0; x <= 6; ++x)
    {
      pos.push_back(-0.34f + 0.117f * static_cast<float>(x));
      pos.push_back(-0.34f + 0.117f * static_cast<float>(y));
      pos.push_back(0.95f + 0.02f * std::sin(static_cast<float>(x) * 1.3f + static_cast<float>(y) * 0.9f));
    }
  }
  const uint32_t base_v = 9u;
  for (int y = 0; y < 6; ++y)
  {
    for (int x = 0; x < 6; ++x)
    {
      uint32_t v00 = base_v + static_cast<uint32_t>(y * 7 + x);
      uint32_t v10 = v00 + 1u;
      uint32_t v01 = v00 + 7u;
      uint32_t v11 = v01 + 1u;
      idx.insert(idx.end(), {v00, v10, v11, v00, v11, v01});
    }
  }

  const std::size_t nv = pos.size() / 3;
  std::vector<float> attr(nv * 3, 0.0f);
  for (std::size_t v = 0; v < nv; ++v)
  {
    attr[3 * v + 0] = 0.2f + 0.05f * static_cast<float>(v % 13);
    attr[3 * v + 1] = 0.15f + 0.06f * static_cast<float>((v * 3) % 11);
    attr[3 * v + 2] = 0.85f - 0.04f * static_cast<float>((v * 5) % 9);
  }

  const MeshView mesh{pos, idx};
  const VertexAttrView attr_v{attr, 3};

  // Part 1: Near-plane clip (1-vtx-in & 2-vtx-in) + giant tri (>10k px) + fine patch Pass-1/2 parity
  for (GeometryMode gmode : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions opts{};
    opts.geometry_mode = gmode;
    opts.fill_rule = FillRule::TopLeft;
    opts.clip_near_plane = true;
    opts.near_w_epsilon = 0.2f;

    GeometryBuffer geom_cpu, geom_gpu;
    ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom_cpu, opts).has_value());
    ASSERT_TRUE(d3d12::rasterize(ctx, mesh, mvp, res, geom_gpu, opts).has_value());

    std::size_t diff_tid = 0;
    for (std::size_t p = 0; p < res.num_pixels(); ++p)
    {
      if (geom_cpu.pixels[p].tri_id != geom_gpu.pixels[p].tri_id)
        ++diff_tid;
      else if (geom_cpu.pixels[p].tri_id != 0u)
      {
        EXPECT_NEAR(geom_cpu.pixels[p].u, geom_gpu.pixels[p].u, 2e-3f);
        EXPECT_NEAR(geom_cpu.pixels[p].v, geom_gpu.pixels[p].v, 2e-3f);
        EXPECT_NEAR(geom_cpu.pixels[p].depth, geom_gpu.pixels[p].depth, 2e-3f);
      }
    }
    EXPECT_LE(diff_tid, 4u) << "geometry_mode=" << static_cast<int>(gmode);
  }

  // Part 2: Valid-w giant background tri + fine patch forward/AA/backward parity (ExecuteIndirect + AA)
  std::vector<float> pos_ok = pos;
  pos_ok[4 * 3 + 2] = 0.65f;
  pos_ok[5 * 3 + 2] = 0.65f;
  pos_ok[8 * 3 + 2] = 0.65f;
  const MeshView mesh_ok{pos_ok, idx};
  for (GeometryMode gmode : {GeometryMode::ScreenBarycentric, GeometryMode::RayPlane})
  {
    RasterizeOptions opts{};
    opts.geometry_mode = gmode;
    opts.fill_rule = FillRule::TopLeft;

    GeometryBuffer geom_cpu, geom_gpu;
    ASSERT_TRUE(cpu::rasterize(mesh_ok, mvp, res, geom_cpu, opts).has_value());
    ASSERT_TRUE(d3d12::rasterize(ctx, mesh_ok, mvp, res, geom_gpu, opts).has_value());

    ImageBuffer img_cpu, aa_cpu, img_gpu, aa_gpu;
    ASSERT_TRUE(cpu::interpolate(mesh_ok, mvp, geom_cpu, attr_v, img_cpu).has_value());
    ASSERT_TRUE(cpu::antialias(mesh_ok, mvp, geom_cpu, img_cpu, aa_cpu).has_value());
    ASSERT_TRUE(d3d12::interpolate(ctx, mesh_ok, mvp, geom_cpu, attr_v, img_gpu).has_value());
    ASSERT_TRUE(d3d12::antialias(ctx, mesh_ok, mvp, geom_cpu, img_gpu, aa_gpu).has_value());

    std::vector<float> dL_aa(aa_cpu.data.size(), 0.01f);
    std::vector<float> dL_img_cpu(img_cpu.data.size(), 0.0f);
    std::vector<float> dL_img_gpu(img_cpu.data.size(), 0.0f);
    std::vector<float> dL_pos_cpu(pos_ok.size(), 0.0f);
    std::vector<float> dL_pos_gpu(pos_ok.size(), 0.0f);
    ASSERT_TRUE(cpu::antialias_backward(mesh_ok, mvp, geom_cpu, img_cpu, dL_aa, dL_img_cpu, dL_pos_cpu).has_value());
    ASSERT_TRUE(d3d12::antialias_backward(ctx, mesh_ok, mvp, geom_cpu, img_cpu, dL_aa, dL_img_gpu, dL_pos_gpu).has_value());

    for (std::size_t i = 0; i < aa_cpu.data.size(); ++i)
      EXPECT_NEAR(aa_cpu.data[i], aa_gpu.data[i], 2e-3f);
    for (std::size_t i = 0; i < dL_img_cpu.size(); ++i)
      EXPECT_NEAR(dL_img_cpu[i], dL_img_gpu[i], 2e-3f);
    for (std::size_t i = 0; i < dL_pos_cpu.size(); ++i)
      EXPECT_NEAR(dL_pos_cpu[i], dL_pos_gpu[i], std::max(1.5e-2f, 2e-2f * std::abs(dL_pos_cpu[i])))
          << "gmode=" << static_cast<int>(gmode) << " i=" << i << " vtx=" << (i / 3);
  }
}

TEST(D3D12ParityTest, HighContentionTextureBackward64BitMatchesCpu)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr Resolution img_res{128, 128}; // 16,384 threads -> tiny 2x2 texture
  constexpr Resolution tex_res{2, 2};
  constexpr int C = 3;

  const std::vector<float> pos = {
      -1.0f, -1.0f, 0.2f,
       1.0f, -1.0f, 0.2f,
       1.0f,  1.0f, 0.2f,
      -1.0f,  1.0f, 0.2f};
  const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
  const std::vector<float> uvs = {0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f};
  const Mat4 mvp = identity_mat4();

  GeometryBuffer geom;
  ImageBuffer uv_img;
  ASSERT_TRUE(cpu::rasterize({pos, idx}, mvp, img_res, geom).has_value());
  ASSERT_TRUE(cpu::interpolate({pos, idx}, mvp, geom, {uvs, 2}, uv_img).has_value());

  const std::vector<float> tex_data = {
      0.1f, 0.2f, 0.3f,
      0.9f, 0.4f, 0.2f,
      0.3f, 0.8f, 0.5f,
      0.6f, 0.7f, 0.9f};
  std::vector<float> dL_d_img(img_res.num_pixels() * C);
  for (std::size_t i = 0; i < dL_d_img.size(); ++i)
    dL_d_img[i] = 0.005f * static_cast<float>(static_cast<int>(i % 9) - 4);

  auto d_tex = d3d12::DeviceBuffer::from_span<const float>(ctx, tex_data);
  auto d_uv = d3d12::DeviceBuffer::from_span<float>(ctx, uv_img.data);
  auto d_geom = d3d12::DeviceBuffer::from_span<GeometryPixel>(ctx, geom.pixels);
  auto d_gimg = d3d12::DeviceBuffer::from_span<float>(ctx, dL_d_img);
  auto d_gtex = d3d12::DeviceBuffer::create(ctx, tex_data.size() * sizeof(float));
  auto d_guv = d3d12::DeviceBuffer::create(ctx, img_res.num_pixels() * 2 * sizeof(float));
  ASSERT_TRUE(d_tex && d_uv && d_geom && d_gimg && d_gtex && d_guv);

  for (TextureFilterMode fm : {TextureFilterMode::Bilinear, TextureFilterMode::Nearest})
  {
    TextureOptions opts{};
    opts.filter_mode = fm;
    opts.boundary_mode = TextureBoundaryMode::Clamp;

    std::vector<float> gtex_cpu(tex_data.size(), 0.0f), gtex_host(tex_data.size(), 0.0f);
    std::vector<float> guv_cpu(img_res.num_pixels() * 2, 0.0f), guv_host(img_res.num_pixels() * 2, 0.0f);

    ASSERT_TRUE(cpu::texture_backward(
        {tex_data, tex_res, C}, uv_img, geom, dL_d_img,
        TextureGradView{gtex_cpu, tex_res, C}, guv_cpu, opts).has_value());
    ASSERT_TRUE(d3d12::texture_backward(
        ctx, {tex_data, tex_res, C}, uv_img, geom, dL_d_img,
        TextureGradView{gtex_host, tex_res, C}, guv_host, opts).has_value());

    for (std::size_t i = 0; i < gtex_cpu.size(); ++i)
      EXPECT_NEAR(gtex_host[i], gtex_cpu[i], 1e-3f) << "host fm=" << static_cast<int>(fm);
    for (std::size_t i = 0; i < guv_cpu.size(); ++i)
      EXPECT_NEAR(guv_host[i], guv_cpu[i], 1e-4f);

    std::vector<float> zeros_tex(tex_data.size(), 0.0f);
    std::vector<float> zeros_uv(img_res.num_pixels() * 2, 0.0f);
    ASSERT_TRUE(d_gtex->upload<const float>(ctx, zeros_tex).has_value());
    ASSERT_TRUE(d_guv->upload<const float>(ctx, zeros_uv).has_value());
    ASSERT_TRUE(d3d12::texture_backward_gpu(
        ctx, *d_tex, tex_res, C, *d_uv, img_res, *d_geom, *d_gimg,
        d_gtex.operator->(), d_guv.operator->(), opts).has_value());

    std::vector<float> gtex_gpu(tex_data.size(), 0.0f), guv_gpu(img_res.num_pixels() * 2, 0.0f);
    ASSERT_TRUE(d_gtex->download<float>(ctx, gtex_gpu).has_value());
    ASSERT_TRUE(d_guv->download<float>(ctx, guv_gpu).has_value());
    for (std::size_t i = 0; i < gtex_cpu.size(); ++i)
      EXPECT_NEAR(gtex_gpu[i], gtex_cpu[i], 1e-3f) << "gpu fm=" << static_cast<int>(fm);
    for (std::size_t i = 0; i < guv_cpu.size(); ++i)
      EXPECT_NEAR(guv_gpu[i], guv_cpu[i], 1e-4f);
  }
}

TEST(D3D12ParityTest, ClusteredElasticFilterFmmAndBhMatchesBruteForce)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // Dense multi-scale clusters (pairs separated by < 1/4096 inside a wide bounding box)
  constexpr std::size_t kNv = 2048;
  std::vector<float> pos(kNv * 3);
  std::vector<float> rhs(kNv * 3);
  std::vector<float> rad(kNv);
  for (std::size_t i = 0; i < kNv; ++i)
  {
    const std::size_t cluster = i / 512;
    const float cx = (cluster & 1u) ? 4.0f : -4.0f;
    const float cy = (cluster & 2u) ? 4.0f : -4.0f;
    const std::size_t local = i % 512;
    // Ultra-tight sub-millimeter sub-cluster so multiple points share coarse Morton cells
    const float dx = 1e-4f * static_cast<float>(local % 16);
    const float dy = 1e-4f * static_cast<float>((local / 16) % 16);
    const float dz = 1e-4f * static_cast<float>(local / 256);
    pos[3 * i + 0] = cx + dx;
    pos[3 * i + 1] = cy + dy;
    pos[3 * i + 2] = dz;
    rhs[3 * i + 0] = 0.01f * std::sin(static_cast<float>(i) * 0.3f);
    rhs[3 * i + 1] = 0.01f * std::cos(static_cast<float>(i) * 0.7f);
    rhs[3 * i + 2] = 0.005f * static_cast<float>(static_cast<int>(i % 7) - 3);
    rad[i] = 0.02f + 0.01f * static_cast<float>(i % 4);
  }

  ElasticFilterOptions bf_opts{};
  bf_opts.method = ElasticFilterMethod::BruteForce;
  bf_opts.radius_mode = ElasticRadiusMode::PerVertex;
  std::vector<float> ref_lhs(kNv * 3, 0.0f);
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, ref_lhs, bf_opts, rad).has_value());

  double ref_l2 = 0.0;
  for (float v : ref_lhs)
    ref_l2 += static_cast<double>(v) * static_cast<double>(v);
  ref_l2 = std::sqrt(ref_l2);

  for (ElasticFilterMethod m : {ElasticFilterMethod::BarnesHut, ElasticFilterMethod::FastMultipole})
  {
    ElasticFilterOptions opts = bf_opts;
    opts.method = m;
    opts.theta = (m == ElasticFilterMethod::BarnesHut) ? 0.25f : 0.5f;
    opts.multipole_order = 1u;

    std::vector<float> cpu_out(kNv * 3, 0.0f), gpu_out(kNv * 3, 0.0f);
    ASSERT_TRUE(cpu::elastic_filter(pos, rhs, cpu_out, opts, rad).has_value());
    ASSERT_TRUE(d3d12::elastic_filter(ctx, pos, rhs, gpu_out, opts, rad).has_value());

    double cpu_err2 = 0.0, gpu_err2 = 0.0;
    for (std::size_t i = 0; i < ref_lhs.size(); ++i)
    {
      const double dc = static_cast<double>(cpu_out[i]) - static_cast<double>(ref_lhs[i]);
      const double dg = static_cast<double>(gpu_out[i]) - static_cast<double>(ref_lhs[i]);
      cpu_err2 += dc * dc;
      gpu_err2 += dg * dg;
    }
    EXPECT_LT(std::sqrt(cpu_err2) / ref_l2, 2e-2) << "CPU method=" << static_cast<int>(m);
    EXPECT_LT(std::sqrt(gpu_err2) / ref_l2, 2e-2) << "GPU method=" << static_cast<int>(m);
  }
}

} // namespace

#endif // BARYGRAD_HAS_D3D12
