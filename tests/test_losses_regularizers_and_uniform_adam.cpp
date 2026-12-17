#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace
{

using namespace barygrad;

#ifdef BARYGRAD_HAS_D3D12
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
#endif // BARYGRAD_HAS_D3D12

[[nodiscard]] float cosine_similarity(std::span<const float> a, std::span<const float> b) noexcept
{
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0)
    return 0.0f;
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

TEST(CompositeLossTest, L1ZeroSubgradientAndDenominators)
{
  // 2x2 image, 2 channels -> n_pixels = 4, total = 8
  constexpr Resolution res{2, 2};
  constexpr int C = 2;
  GeometryBuffer geom;
  geom.resolution = res;
  geom.pixels.resize(4);
  // 2 foreground pixels (0, 2), 2 background pixels (1, 3)
  geom.pixels[0].tri_id = 1u;
  geom.pixels[1].tri_id = 0u;
  geom.pixels[2].tri_id = 2u;
  geom.pixels[3].tri_id = 0u;

  const std::vector<float> pred{
      1.0f, 2.0f,  // pix 0 (fg): diff = (+0.5, 0.0)
      5.0f, -1.0f, // pix 1 (bg): diff = (-1.0, +2.0)
      0.2f, 0.2f,  // pix 2 (fg): diff = (0.0, -0.4)
      3.0f, 3.0f,  // pix 3 (bg): diff = (0.0, 0.0)
  };
  const std::vector<float> target{
      0.5f, 2.0f,
      6.0f, -3.0f,
      0.2f, 0.6f,
      3.0f, 3.0f,
  };
  const float expected_sum_abs = 0.5f + 0.0f + 1.0f + 2.0f + 0.0f + 0.4f + 0.0f + 0.0f; // 3.9
  const float expected_fg_abs = 0.5f + 0.0f + 0.0f + 0.4f;                             // 0.9

  // 1. AllPixels + exact 0.0f gradient where pred == target
  {
    std::vector<float> grad(8, 99.0f);
    auto r = cpu::loss(res, C, pred, target, grad, LossKind::L1, LossDenominator::AllPixels, 2.0f);
    ASSERT_TRUE(r.has_value());
    EXPECT_NEAR(*r, 2.0f * expected_sum_abs / 4.0f, 1e-6f);
    const float w_d = 2.0f / 4.0f;
    EXPECT_FLOAT_EQ(grad[0], +w_d);
    EXPECT_FLOAT_EQ(grad[1], 0.0f); // exact equality -> strictly 0.0f
    EXPECT_FALSE(std::signbit(grad[1]));
    EXPECT_FLOAT_EQ(grad[2], -w_d);
    EXPECT_FLOAT_EQ(grad[3], +w_d);
    EXPECT_FLOAT_EQ(grad[4], 0.0f);
    EXPECT_FLOAT_EQ(grad[5], -w_d);
    EXPECT_FLOAT_EQ(grad[6], 0.0f);
    EXPECT_FLOAT_EQ(grad[7], 0.0f);
  }

  // 2. AllElements denominator
  {
    std::vector<float> grad(8, 0.0f);
    auto r = cpu::loss(res, C, pred, target, grad, LossKind::L1, LossDenominator::AllElements, 1.0f);
    ASSERT_TRUE(r.has_value());
    EXPECT_NEAR(*r, expected_sum_abs / 8.0f, 1e-6f);
    EXPECT_NEAR(grad[0], 1.0f / 8.0f, 1e-6f);
    EXPECT_FLOAT_EQ(grad[1], 0.0f);
  }

  // 3. ForegroundPixels denominator + foreground_only mask
  {
    std::vector<float> grad(8, 0.0f);
    auto r = cpu::loss(
        res, C, pred, target, grad, LossKind::L1,
        LossDenominator::ForegroundPixels, 3.0f, &geom, true);
    ASSERT_TRUE(r.has_value());
    EXPECT_NEAR(*r, 3.0f * expected_fg_abs / 2.0f, 1e-6f);
    EXPECT_NEAR(grad[0], +1.5f, 1e-6f);
    EXPECT_FLOAT_EQ(grad[1], 0.0f);
    EXPECT_FLOAT_EQ(grad[2], 0.0f); // masked background
    EXPECT_FLOAT_EQ(grad[3], 0.0f); // masked background
    EXPECT_FLOAT_EQ(grad[4], 0.0f);
    EXPECT_NEAR(grad[5], -1.5f, 1e-6f);
  }

  // 4. Sum denominator
  {
    std::vector<float> grad(8, 0.0f);
    auto r = cpu::loss(res, C, pred, target, grad, LossKind::L1, LossDenominator::Sum, 0.5f);
    ASSERT_TRUE(r.has_value());
    EXPECT_NEAR(*r, 0.5f * expected_sum_abs, 1e-6f);
    EXPECT_NEAR(grad[2], -0.5f, 1e-6f);
  }

  // 5. Validation errors
  EXPECT_FALSE(cpu::loss(res, C, pred, target, {}, LossKind::L1, LossDenominator::AllPixels, -1.0f).has_value());
  EXPECT_FALSE(cpu::loss(res, C, pred, target, {}, LossKind::L1, LossDenominator::ForegroundPixels, 1.0f, nullptr, false).has_value());
  EXPECT_FALSE(cpu::loss(res, C, pred, target, {}, LossKind::L1, LossDenominator::AllPixels, 1.0f, nullptr, true).has_value());
}

TEST(CompositeLossTest, CompositeLossCpuAndD3D12Parity)
{
  constexpr Resolution res{3, 2};
  constexpr int C = 3;
  GeometryBuffer geom;
  geom.resolution = res;
  geom.pixels.resize(6);
  for (std::size_t i = 0; i < 6; ++i)
  {
    geom.pixels[i].tri_id = (i < 4) ? static_cast<uint32_t>(i + 1) : 0u;
    geom.pixels[i].depth = 0.2f * static_cast<float>(i + 1);
  }

  std::vector<float> pred_img(6 * 3), tgt_img(6 * 3);
  std::vector<float> tgt_dep(6), tgt_sil(6);
  for (std::size_t i = 0; i < pred_img.size(); ++i)
  {
    pred_img[i] = 0.1f * static_cast<float>(i);
    tgt_img[i] = (i % 4 == 0) ? pred_img[i] : 0.05f * static_cast<float>(i);
  }
  for (std::size_t i = 0; i < 6; ++i)
  {
    tgt_dep[i] = 0.3f + 0.05f * static_cast<float>(i);
    tgt_sil[i] = (i < 3) ? 1.0f : 0.0f;
  }

  CompositeLossOptions opts{};
  opts.image = LossTermConfig{true, LossKind::L1, LossDenominator::AllElements, 1.5f, false};
  opts.depth = LossTermConfig{true, LossKind::L2, LossDenominator::ForegroundPixels, 0.75f, true};
  opts.silhouette = LossTermConfig{true, LossKind::L1, LossDenominator::AllPixels, 0.5f, false};

  cpu::CompositeLossInput cpu_in{};
  cpu_in.resolution = res;
  cpu_in.image_channels = C;
  cpu_in.pred_image = pred_img;
  cpu_in.target_image = tgt_img;
  cpu_in.geom = &geom;
  cpu_in.target_depth = tgt_dep;
  cpu_in.target_silhouette = tgt_sil; // pred_silhouette empty -> reads from geom (tri_id != 0)

  std::vector<float> cpu_g_img(6 * 3, 0.0f), cpu_g_dep(6, 0.0f), cpu_g_sil(6, 0.0f);
  cpu::CompositeLossGradOutput cpu_gout{cpu_g_img, cpu_g_dep, cpu_g_sil};
  auto cpu_res = cpu::composite_loss(cpu_in, opts, cpu_gout);
  ASSERT_TRUE(cpu_res.has_value()) << cpu_res.error().message;

  // Match sum of separate terms
  std::vector<float> ref_g_img(6 * 3, 0.0f);
  auto l_img = cpu::loss(res, C, pred_img, tgt_img, ref_g_img, LossKind::L1, LossDenominator::AllElements, 1.5f);
  ASSERT_TRUE(l_img.has_value());
  std::vector<float> pred_dep(6), ref_g_dep(6, 0.0f);
  std::vector<float> pred_sil(6), ref_g_sil(6, 0.0f);
  for (std::size_t i = 0; i < 6; ++i)
  {
    pred_dep[i] = geom.pixels[i].depth;
    pred_sil[i] = (geom.pixels[i].tri_id != 0) ? 1.0f : 0.0f;
  }
  auto l_dep = cpu::loss(res, 1, pred_dep, tgt_dep, ref_g_dep, LossKind::L2, LossDenominator::ForegroundPixels, 0.75f, &geom, true);
  auto l_sil = cpu::loss(res, 1, pred_sil, tgt_sil, ref_g_sil, LossKind::L1, LossDenominator::AllPixels, 0.5f);
  ASSERT_TRUE(l_dep.has_value() && l_sil.has_value());
  EXPECT_NEAR(*cpu_res, *l_img + *l_dep + *l_sil, 1e-5f);
  for (std::size_t i = 0; i < cpu_g_img.size(); ++i)
    EXPECT_NEAR(cpu_g_img[i], ref_g_img[i], 1e-6f);
  for (std::size_t i = 0; i < 6; ++i)
  {
    EXPECT_NEAR(cpu_g_dep[i], ref_g_dep[i], 1e-6f);
    EXPECT_NEAR(cpu_g_sil[i], ref_g_sil[i], 1e-6f);
  }
  // Exact zero grad where pred == target in L1 image
  EXPECT_FLOAT_EQ(cpu_g_img[0], 0.0f);
  EXPECT_FLOAT_EQ(cpu_g_img[4], 0.0f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  std::vector<float> gpu_g_img(6 * 3, 0.0f), gpu_g_dep(6, 0.0f), gpu_g_sil(6, 0.0f);
  cpu::CompositeLossGradOutput gpu_gout{gpu_g_img, gpu_g_dep, gpu_g_sil};
  auto gpu_res = d3d12::composite_loss(ctx, cpu_in, opts, gpu_gout);
  ASSERT_TRUE(gpu_res.has_value()) << gpu_res.error().message;
  EXPECT_NEAR(*gpu_res, *cpu_res, 1e-5f);
  for (std::size_t i = 0; i < cpu_g_img.size(); ++i)
    EXPECT_NEAR(gpu_g_img[i], cpu_g_img[i], 1e-5f);
  for (std::size_t i = 0; i < 6; ++i)
  {
    EXPECT_NEAR(gpu_g_dep[i], cpu_g_dep[i], 1e-5f);
    EXPECT_NEAR(gpu_g_sil[i], cpu_g_sil[i], 1e-5f);
  }

  // Batch GPU-resident test
  auto d_pimg = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(pred_img));
  auto d_timg = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(tgt_img));
  auto d_geom = d3d12::DeviceBuffer::from_span(ctx, std::span<const GeometryPixel>(geom.pixels));
  auto d_tdep = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(tgt_dep));
  auto d_tsil = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(tgt_sil));
  auto d_gimg = d3d12::DeviceBuffer::create(ctx, pred_img.size() * sizeof(float));
  auto d_gdep = d3d12::DeviceBuffer::create(ctx, 6 * sizeof(float));
  auto d_gsil = d3d12::DeviceBuffer::create(ctx, 6 * sizeof(float));
  auto d_loss = d3d12::DeviceBuffer::create(ctx, sizeof(float));
  ASSERT_TRUE(d_pimg && d_timg && d_geom && d_tdep && d_tsil && d_gimg && d_gdep && d_gsil && d_loss);

  d3d12::GpuCompositeLossInput gin{};
  gin.resolution = res;
  gin.image_channels = C;
  gin.pred_image = &(*d_pimg);
  gin.target_image = &(*d_timg);
  gin.geom = &(*d_geom);
  gin.target_depth = &(*d_tdep);
  gin.target_silhouette = &(*d_tsil);
  d3d12::GpuCompositeLossGradOutput ggout{&(*d_gimg), &(*d_gdep), &(*d_gsil)};

  {
    auto b = ctx.begin_batch();
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(d3d12::composite_loss_gpu(ctx, gin, opts, ggout, &(*d_loss)).has_value());
    ASSERT_TRUE(ctx.submit_batch().has_value());
  }
  float batch_loss = 0.0f;
  std::vector<float> batch_g_img(pred_img.size());
  ASSERT_TRUE(d_loss->download(ctx, std::span<float>(&batch_loss, 1)).has_value());
  ASSERT_TRUE(d_gimg->download(ctx, std::span<float>(batch_g_img)).has_value());
  EXPECT_NEAR(batch_loss, *cpu_res, 1e-5f);
  for (std::size_t i = 0; i < batch_g_img.size(); ++i)
    EXPECT_NEAR(batch_g_img[i], cpu_g_img[i], 1e-5f);
#endif
}

TEST(LaplacianRegularizerTest, GraphBuildZeroAtInitFiniteDiffAndD3D12Parity)
{
  // 5 vertices: quad [0,1,2,3] split into two triangles + isolated vertex 4
  const std::vector<float> init_pos{
      0.0f, 0.0f, 0.0f,
      2.0f, 0.0f, 0.0f,
      2.0f, 1.0f, 0.0f,
      0.0f, 1.0f, 0.2f,
      5.0f, 5.0f, 0.0f, // isolated
  };
  const std::vector<uint32_t> indices{
      0u, 1u, 2u,
      0u, 2u, 3u,
  };
  const MeshView init_mesh{init_pos, indices};

  // Surface area check for flat 2x1 quad (plus tiny z=0.2 on vertex 3)
  auto area_res = cpu::mesh_surface_area(init_mesh);
  ASSERT_TRUE(area_res.has_value());
  // Tri (0,1,2) area = 0.5 * 2 * 1 = 1.0; Tri (0,2,3): e1=(2,1,0), e2=(0,1,0.2), cross=(0.2,-0.4,2), 0.5*sqrt(0.04+0.16+4)
  const float expected_area = 1.0f + 0.5f * std::sqrt(4.20f);
  EXPECT_NEAR(*area_res, expected_area, 1e-5f);

  // CSR construction: deduplicated undirected edges, no self-loops, vertex 4 has degree 0
  auto csr_res = cpu::build_graph_laplacian(5, indices);
  ASSERT_TRUE(csr_res.has_value());
  const auto &csr = *csr_res;
  ASSERT_EQ(csr.vtx2idx_offset.size(), 6u);
  EXPECT_EQ(csr.vtx2idx_offset[1] - csr.vtx2idx_offset[0], 3u); // v0 -> {1, 2, 3}
  EXPECT_EQ(csr.vtx2idx_offset[2] - csr.vtx2idx_offset[1], 2u); // v1 -> {0, 2}
  EXPECT_EQ(csr.vtx2idx_offset[3] - csr.vtx2idx_offset[2], 3u); // v2 -> {0, 1, 3}
  EXPECT_EQ(csr.vtx2idx_offset[4] - csr.vtx2idx_offset[3], 2u); // v3 -> {0, 2}
  EXPECT_EQ(csr.vtx2idx_offset[5] - csr.vtx2idx_offset[4], 0u); // v4 isolated

  // Null-space property: L * const_vec == 0
  std::vector<float> const_vec(15);
  for (std::size_t v = 0; v < 5; ++v)
  {
    const_vec[3 * v + 0] = 3.5f;
    const_vec[3 * v + 1] = -1.25f;
    const_vec[3 * v + 2] = 7.0f;
  }
  std::vector<float> l_const(15, 99.0f);
  ASSERT_TRUE(cpu::multiply_graph_laplacian(csr, const_vec, l_const).has_value());
  for (float x : l_const)
    EXPECT_NEAR(x, 0.0f, 1e-6f);

  auto reg_res = cpu::LaplacianRegularizer::create(init_mesh);
  ASSERT_TRUE(reg_res.has_value());
  const auto &reg = *reg_res;

  // Exact zero loss & grad at V == V_0 and under rigid translation V_0 + t
  {
    std::vector<float> g(15, 0.0f);
    auto l0 = reg.forward_backward(init_pos, g, LaplacianRegularizerOptions{2.5f, true});
    ASSERT_TRUE(l0.has_value());
    EXPECT_FLOAT_EQ(*l0, 0.0f);
    for (float x : g)
      EXPECT_FLOAT_EQ(x, 0.0f);

    std::vector<float> shifted = init_pos;
    for (std::size_t v = 0; v < 5; ++v)
    {
      shifted[3 * v + 0] += 4.0f;
      shifted[3 * v + 1] -= 3.0f;
      shifted[3 * v + 2] += 1.5f;
    }
    std::fill(g.begin(), g.end(), 0.0f);
    auto ls = reg.forward_backward(shifted, g, LaplacianRegularizerOptions{2.5f, false});
    ASSERT_TRUE(ls.has_value());
    EXPECT_NEAR(*ls, 0.0f, 1e-6f);
    for (float x : g)
      EXPECT_NEAR(x, 0.0f, 1e-5f);
  }

  // Central finite-difference check on deformed mesh (with & without area normalization)
  const std::vector<float> def_pos{
      0.1f, -0.2f, 0.3f,
      2.2f, 0.15f, -0.1f,
      1.8f, 1.3f, 0.4f,
      -0.2f, 1.1f, -0.15f,
      5.0f, 5.2f, 0.1f,
  };
  for (bool norm_area : {false, true})
  {
    const LaplacianRegularizerOptions opts{1.75f, norm_area};
    std::vector<float> grad(15, 0.0f);
    auto l_val = reg.forward_backward(def_pos, grad, opts);
    ASSERT_TRUE(l_val.has_value());
    EXPECT_GT(*l_val, 0.0f);

    std::vector<float> fd(15, 0.0f);
    constexpr float h = 1e-3f;
    for (std::size_t k = 0; k < def_pos.size(); ++k)
    {
      auto p_hi = def_pos;
      auto p_lo = def_pos;
      p_hi[k] += h;
      p_lo[k] -= h;
      auto v_hi = reg.forward_backward(p_hi, {}, opts);
      auto v_lo = reg.forward_backward(p_lo, {}, opts);
      ASSERT_TRUE(v_hi && v_lo);
      fd[k] = (*v_hi - *v_lo) / (2.0f * h);
      EXPECT_NEAR(grad[k], fd[k], 5e-4f);
    }
    EXPECT_GT(cosine_similarity(grad, fd), 0.9999f);
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto greg_res = d3d12::GpuLaplacianRegularizer::create(ctx, init_mesh);
  ASSERT_TRUE(greg_res.has_value()) << greg_res.error().message;
  EXPECT_EQ(greg_res->num_vertices(), 5u);
  EXPECT_NEAR(greg_res->initial_surface_area(), expected_area, 1e-5f);

  for (bool norm_area : {false, true})
  {
    const LaplacianRegularizerOptions opts{1.75f, norm_area};
    std::vector<float> cpu_g(15, 0.0f), gpu_g(15, 0.0f);
    auto cpu_l = reg.forward_backward(def_pos, cpu_g, opts);
    auto gpu_l = greg_res->forward_backward(ctx, def_pos, gpu_g, opts);
    ASSERT_TRUE(cpu_l && gpu_l);
    EXPECT_NEAR(*gpu_l, *cpu_l, 1e-5f);
    for (std::size_t k = 0; k < 15; ++k)
      EXPECT_NEAR(gpu_g[k], cpu_g[k], 1e-5f);
  }

  // D3D12 Optimizer integration
  auto opt_res = d3d12::Optimizer::create(ctx, Resolution{32, 32}, 1);
  ASSERT_TRUE(opt_res.has_value());
  const std::vector<float> tri_pos{
      -0.4f, -0.4f, -2.0f,
      0.4f, -0.4f, -2.0f,
      0.0f, 0.4f, -2.0f,
  };
  const std::vector<uint32_t> tri_idx{0u, 1u, 2u};
  const std::vector<float> ones_attr(3, 1.0f);
  const Mat4 mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);
  ASSERT_TRUE(opt_res->set_scene(MeshView{tri_pos, tri_idx}, {ones_attr, 1}, mvp).has_value());
  std::vector<float> zero_tgt(32 * 32, 0.0f);
  ASSERT_TRUE(opt_res->set_target_image(zero_tgt).has_value());
  // Disable data loss, enable Laplacian only -> loss stays 0 when starting at V_0
  CompositeLossOptions no_data{};
  no_data.image.enabled = false;
  opt_res->set_loss_options(no_data);
  ASSERT_TRUE(opt_res->set_laplacian_options(LaplacianRegularizerOptions{1.0f, false}).has_value());
  auto opt_loss = opt_res->run(2, 0.01f);
  ASSERT_TRUE(opt_loss.has_value());
  EXPECT_NEAR(*opt_loss, 0.0f, 1e-6f);
#endif
}

TEST(NormalRegularizerTest, TriNormalsDegenerateMaskFiniteDiffAndD3D12Parity)
{
  // 5 vertices, 3 triangles:
  // tri 0: non-degenerate right triangle
  // tri 1: initial degenerate collinear triangle (must be masked out: valid_mask[1] == 0)
  // tri 2: second non-degenerate tilted triangle
  const std::vector<float> init_pos{
      0.0f, 0.0f, 0.0f,
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      2.0f, 0.0f, 0.0f, // collinear with 0 and 1!
      0.0f, 0.5f, 1.0f,
  };
  const std::vector<uint32_t> indices{
      0u, 1u, 2u,
      0u, 1u, 3u, // degenerate initial tri
      0u, 2u, 4u,
  };
  const MeshView init_mesh{init_pos, indices};

  // tri_normals check on single non-degenerate mesh
  {
    const std::vector<float> single_p{0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 3.0f, 0.0f};
    const std::vector<uint32_t> single_i{0u, 1u, 2u};
    std::vector<float> nrms(3, 0.0f);
    ASSERT_TRUE(cpu::tri_normals(MeshView{single_p, single_i}, nrms).has_value());
    EXPECT_NEAR(nrms[0], 0.0f, 1e-6f);
    EXPECT_NEAR(nrms[1], 0.0f, 1e-6f);
    EXPECT_NEAR(nrms[2], 6.0f, 1e-6f);

    // Finite-difference check for tri_normals_backward
    const std::vector<float> w_nrm{0.4f, -0.7f, 1.2f};
    std::vector<float> grad(9, 0.0f);
    ASSERT_TRUE(cpu::tri_normals_backward(MeshView{single_p, single_i}, w_nrm, grad).has_value());
    constexpr float h = 1e-3f;
    for (std::size_t k = 0; k < 9; ++k)
    {
      auto p_hi = single_p;
      auto p_lo = single_p;
      p_hi[k] += h;
      p_lo[k] -= h;
      std::vector<float> n_hi(3), n_lo(3);
      ASSERT_TRUE(cpu::tri_normals(MeshView{p_hi, single_i}, n_hi).has_value());
      ASSERT_TRUE(cpu::tri_normals(MeshView{p_lo, single_i}, n_lo).has_value());
      double f_hi = 0.0, f_lo = 0.0;
      for (int d = 0; d < 3; ++d)
      {
        f_hi += static_cast<double>(w_nrm[d]) * static_cast<double>(n_hi[d]);
        f_lo += static_cast<double>(w_nrm[d]) * static_cast<double>(n_lo[d]);
      }
      const float fd = static_cast<float>((f_hi - f_lo) / (2.0 * h));
      EXPECT_NEAR(grad[k], fd, 2e-3f);
    }
  }

  auto reg_res = cpu::NormalRegularizer::create(init_mesh, 1e-12f);
  ASSERT_TRUE(reg_res.has_value());
  const auto &reg = *reg_res;
  ASSERT_EQ(reg.valid_mask().size(), 3u);
  EXPECT_FLOAT_EQ(reg.valid_mask()[0], 1.0f);
  EXPECT_FLOAT_EQ(reg.valid_mask()[1], 0.0f);
  EXPECT_FLOAT_EQ(reg.valid_mask()[2], 1.0f);

  // Zero loss & gradient at V == V_0 (initial degenerate triangle produces no NaN/Inf)
  {
    std::vector<float> g(15, 0.0f);
    auto l0 = reg.forward_backward(init_pos, g, NormalRegularizerOptions{2.0f, 1e-6f});
    ASSERT_TRUE(l0.has_value());
    EXPECT_FLOAT_EQ(*l0, 0.0f);
    for (float x : g)
    {
      EXPECT_TRUE(std::isfinite(x));
      EXPECT_FLOAT_EQ(x, 0.0f);
    }
  }

  // Collapsed triangle during optimization (tri 0 becomes degenerate!) -> finite loss & gradient
  {
    const std::vector<float> collapsed{
        0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f,
        0.5f, 0.0f, 0.0f, // collapsed v2 onto edge 0-1 -> ||n_0|| == 0!
        2.0f, 0.0f, 0.0f,
        0.0f, 0.5f, 1.0f,
    };
    std::vector<float> g(15, 0.0f);
    auto lc = reg.forward_backward(collapsed, g, NormalRegularizerOptions{1.0f, 1e-4f});
    ASSERT_TRUE(lc.has_value());
    EXPECT_TRUE(std::isfinite(*lc));
    EXPECT_GT(*lc, 0.0f);
    for (float x : g)
      EXPECT_TRUE(std::isfinite(x));
  }

  // Central finite-difference check on perturbed mesh
  const std::vector<float> def_pos{
      0.05f, -0.1f, 0.2f,
      1.1f, 0.2f, 0.15f,
      -0.15f, 1.05f, 0.35f,
      2.3f, 0.4f, -0.5f, // moving v3 still masked out by valid_mask[1]==0
      0.2f, 0.6f, 0.9f,
  };
  const NormalRegularizerOptions opts{1.5f, 1e-6f};
  std::vector<float> cpu_grad(15, 0.0f);
  auto cpu_loss = reg.forward_backward(def_pos, cpu_grad, opts);
  ASSERT_TRUE(cpu_loss.has_value());
  EXPECT_GT(*cpu_loss, 0.0f);
  // Vertex 3 only belongs to initial-degenerate tri 1, so its gradient must be strictly 0
  EXPECT_FLOAT_EQ(cpu_grad[3 * 3 + 0], 0.0f);
  EXPECT_FLOAT_EQ(cpu_grad[3 * 3 + 1], 0.0f);
  EXPECT_FLOAT_EQ(cpu_grad[3 * 3 + 2], 0.0f);

  std::vector<float> fd(15, 0.0f);
  constexpr float h = 1e-4f;
  for (std::size_t k = 0; k < def_pos.size(); ++k)
  {
    auto p_hi = def_pos;
    auto p_lo = def_pos;
    p_hi[k] += h;
    p_lo[k] -= h;
    auto v_hi = reg.forward_backward(p_hi, {}, opts);
    auto v_lo = reg.forward_backward(p_lo, {}, opts);
    ASSERT_TRUE(v_hi && v_lo);
    fd[k] = (*v_hi - *v_lo) / (2.0f * h);
    EXPECT_NEAR(cpu_grad[k], fd[k], 5e-4f);
  }
  EXPECT_GT(cosine_similarity(cpu_grad, fd), 0.9999f);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // tri_normals & tri_normals_backward parity
  {
    std::vector<float> gpu_n(indices.size(), 0.0f);
    ASSERT_TRUE(d3d12::tri_normals(ctx, MeshView{def_pos, indices}, gpu_n).has_value());
    std::vector<float> cpu_n(indices.size(), 0.0f);
    ASSERT_TRUE(cpu::tri_normals(MeshView{def_pos, indices}, cpu_n).has_value());
    for (std::size_t i = 0; i < cpu_n.size(); ++i)
      EXPECT_NEAR(gpu_n[i], cpu_n[i], 1e-5f);

    const std::vector<float> w_n{0.1f, 0.2f, -0.3f, 1.0f, -2.0f, 0.5f, -0.4f, 0.8f, 0.6f};
    std::vector<float> gpu_gn(15, 0.0f), cpu_gn(15, 0.0f);
    ASSERT_TRUE(d3d12::tri_normals_backward(ctx, MeshView{def_pos, indices}, w_n, gpu_gn).has_value());
    ASSERT_TRUE(cpu::tri_normals_backward(MeshView{def_pos, indices}, w_n, cpu_gn).has_value());
    for (std::size_t i = 0; i < 15; ++i)
      EXPECT_NEAR(gpu_gn[i], cpu_gn[i], 1e-5f);

    // Also verify global-atomic fallback PSO (AtomicInt64OnGroupSharedSupported == FALSE path)
    // across both the small mesh and a multi-threadgroup (>512 triangles) shared-vertex grid.
    d3d12::ContextOptions fb_opts{};
    fb_opts.disable_group_shared_int64_atomics = true;
    auto fb_ctx_res = d3d12::Context::create(fb_opts);
    ASSERT_TRUE(fb_ctx_res.has_value()) << fb_ctx_res.error().message;
    EXPECT_FALSE(fb_ctx_res->uses_group_shared_int64_atomics());

    std::vector<float> fb_gn(15, 0.0f);
    ASSERT_TRUE(d3d12::tri_normals_backward(*fb_ctx_res, MeshView{def_pos, indices}, w_n, fb_gn).has_value());
    for (std::size_t i = 0; i < 15; ++i)
      EXPECT_NEAR(fb_gn[i], cpu_gn[i], 1e-5f);

    constexpr int kGrid = 25; // 24 * 24 * 2 = 1,152 triangles (> 2 threadgroups of 512 tris)
    std::vector<float> g_pos(kGrid * kGrid * 3);
    std::vector<uint32_t> g_idx;
    g_idx.reserve((kGrid - 1) * (kGrid - 1) * 6);
    for (int y = 0; y < kGrid; ++y)
    {
      for (int x = 0; x < kGrid; ++x)
      {
        const std::size_t v = static_cast<std::size_t>(y * kGrid + x);
        g_pos[3 * v + 0] = 0.05f * static_cast<float>(x);
        g_pos[3 * v + 1] = 0.05f * static_cast<float>(y);
        g_pos[3 * v + 2] = 0.02f * std::sin(0.3f * static_cast<float>(x) + 0.2f * static_cast<float>(y));
      }
    }
    for (int y = 0; y < kGrid - 1; ++y)
    {
      for (int x = 0; x < kGrid - 1; ++x)
      {
        const uint32_t i0 = static_cast<uint32_t>(y * kGrid + x);
        const uint32_t i1 = i0 + 1u;
        const uint32_t i2 = i0 + static_cast<uint32_t>(kGrid);
        const uint32_t i3 = i2 + 1u;
        g_idx.insert(g_idx.end(), {i0, i1, i3, i0, i3, i2});
      }
    }
    std::vector<float> g_wn(g_idx.size());
    for (std::size_t i = 0; i < g_wn.size(); ++i)
      g_wn[i] = 0.1f * std::cos(0.17f * static_cast<float>(i));

    std::vector<float> cpu_big(g_pos.size(), 0.0f), lds_big(g_pos.size(), 0.0f), fb_big(g_pos.size(), 0.0f);
    ASSERT_TRUE(cpu::tri_normals_backward(MeshView{g_pos, g_idx}, g_wn, cpu_big).has_value());
    ASSERT_TRUE(d3d12::tri_normals_backward(ctx, MeshView{g_pos, g_idx}, g_wn, lds_big).has_value());
    ASSERT_TRUE(d3d12::tri_normals_backward(*fb_ctx_res, MeshView{g_pos, g_idx}, g_wn, fb_big).has_value());
    for (std::size_t i = 0; i < g_pos.size(); ++i)
    {
      EXPECT_NEAR(fb_big[i], cpu_big[i], 1e-4f);
      EXPECT_NEAR(fb_big[i], lds_big[i], 1e-5f);
    }
  }

  auto greg_res = d3d12::GpuNormalRegularizer::create(ctx, init_mesh, 1e-12f);
  ASSERT_TRUE(greg_res.has_value()) << greg_res.error().message;
  std::vector<float> gpu_grad(15, 0.0f);
  auto gpu_loss = greg_res->forward_backward(ctx, def_pos, gpu_grad, opts);
  ASSERT_TRUE(gpu_loss.has_value()) << gpu_loss.error().message;
  EXPECT_NEAR(*gpu_loss, *cpu_loss, 1e-5f);
  for (std::size_t k = 0; k < 15; ++k)
    EXPECT_NEAR(gpu_grad[k], cpu_grad[k], 1e-5f);

  // Higher-valence mesh CSR gather + zero-area masked triangle stress check
  {
    constexpr int kG = 4;
    constexpr int kS = kG + 1;
    std::vector<float> g_init(kS * kS * 3, 0.0f);
    std::vector<float> g_def(kS * kS * 3, 0.0f);
    for (int y = 0; y < kS; ++y)
    {
      for (int x = 0; x < kS; ++x)
      {
        const std::size_t vi = static_cast<std::size_t>(y * kS + x);
        const float fx = static_cast<float>(x);
        const float fy = static_cast<float>(y);
        g_init[3 * vi + 0] = fx;
        g_init[3 * vi + 1] = fy;
        g_init[3 * vi + 2] = 0.1f * std::sin(fx) * std::cos(fy);
        g_def[3 * vi + 0] = fx + 0.07f * std::cos(fy);
        g_def[3 * vi + 1] = fy - 0.05f * std::sin(fx);
        g_def[3 * vi + 2] = g_init[3 * vi + 2] + 0.15f * std::sin(fx + fy);
      }
    }
    std::vector<uint32_t> g_idx;
    for (int y = 0; y < kG; ++y)
    {
      for (int x = 0; x < kG; ++x)
      {
        const uint32_t v00 = static_cast<uint32_t>(y * kS + x);
        const uint32_t v10 = v00 + 1u;
        const uint32_t v01 = v00 + static_cast<uint32_t>(kS);
        const uint32_t v11 = v01 + 1u;
        g_idx.insert(g_idx.end(), {v00, v10, v11, v00, v11, v01});
      }
    }
    // Append a degenerate triangle touching vertex 0 to exercise invalid-face masking in CSR gather
    g_idx.insert(g_idx.end(), {0u, 0u, 1u});

    const MeshView g_init_m{g_init, g_idx};
    auto c_grid_reg = cpu::NormalRegularizer::create(g_init_m, 1e-12f);
    auto g_grid_reg = d3d12::GpuNormalRegularizer::create(ctx, g_init_m, 1e-12f);
    ASSERT_TRUE(c_grid_reg && g_grid_reg);
    std::vector<float> c_gg(g_init.size(), 0.0f), g_gg(g_init.size(), 0.0f);
    auto cl = c_grid_reg->forward_backward(g_def, c_gg, opts);
    auto gl = g_grid_reg->forward_backward(ctx, g_def, g_gg, opts);
    ASSERT_TRUE(cl && gl);
    EXPECT_NEAR(*gl, *cl, 1e-5f);
    for (std::size_t k = 0; k < c_gg.size(); ++k)
      EXPECT_NEAR(g_gg[k], c_gg[k], 1e-5f);
  }
#endif
}

TEST(UniformAdamTest, ClosedFormDynamicLrNonFinitePolicyAndD3D12Parity)
{
  UniformAdamOptions opts{};
  opts.lr = 0.05f;
  opts.beta1 = 0.9f;
  opts.beta2 = 0.999f;
  opts.eps = 1e-8f;
  opts.vector_dim = 3u;
  opts.non_finite_policy = NonFiniteGradPolicy::SkipIteration;

  // 2 vertices -> 6 floats
  UniformAdam uadam(6, opts);
  std::vector<float> params{1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 2.5f};
  const std::vector<float> g_step1{0.3f, 0.6f, 0.9f, -0.1f, 0.0f, 0.2f};

  ASSERT_TRUE(uadam.step(params, g_step1).has_value());
  EXPECT_EQ(uadam.step_count(), 1u);
  EXPECT_EQ(uadam.skipped_steps(), 0u);

  // Verify uniform scaling inside vertex 0 preserves gradient component ratios!
  // delta_0 = params0 - init0 should have ratio d0 : d1 : d2 == 1 : 2 : 3!
  const float d0 = 1.0f - params[0];
  const float d1 = 2.0f - params[1];
  const float d2 = 3.0f - params[2];
  EXPECT_NEAR(d1 / d0, 2.0f, 1e-5f);
  EXPECT_NEAR(d2 / d0, 3.0f, 1e-5f);

  // Closed-form check for step 1:
  // ||g_v0||^2 = 0.09 + 0.36 + 0.81 = 1.26, ||g_v1||^2 = 0.01 + 0 + 0.04 = 0.05
  // g2_max = (1 - beta2) * 1.26, g2_hat = g2_max / (1 - beta2) = 1.26!
  const float expected_denom = std::sqrt(1.26f) + opts.eps;
  const float expected_alpha = opts.lr * 1.0f / expected_denom; // bc1 cancels (1 - beta1) in g1_hat
  EXPECT_NEAR(params[0], 1.0f - expected_alpha * 0.3f, 1e-6f);
  EXPECT_NEAR(params[4], 0.5f, 1e-6f);
  EXPECT_NEAR(params[5], 2.5f - expected_alpha * 0.2f, 1e-6f);

  // Non-finite gradient under SkipIteration must preserve params, moments, step_count and increment skipped_steps
  {
    const auto saved_params = params;
    const std::vector<float> saved_g1(uadam.g1().begin(), uadam.g1().end());
    const std::vector<float> saved_g2(uadam.g2().begin(), uadam.g2().end());
    std::vector<float> bad_grad = g_step1;
    bad_grad[4] = std::numeric_limits<float>::quiet_NaN();
    ASSERT_TRUE(uadam.step(params, bad_grad).has_value());
    EXPECT_EQ(uadam.step_count(), 1u);
    EXPECT_EQ(uadam.skipped_steps(), 1u);
    EXPECT_EQ(params, saved_params);
    EXPECT_EQ(std::vector<float>(uadam.g1().begin(), uadam.g1().end()), saved_g1);
    EXPECT_EQ(std::vector<float>(uadam.g2().begin(), uadam.g2().end()), saved_g2);
  }

  // Dynamic LR change while keeping step_count
  uadam.set_lr(0.01f);
  ASSERT_TRUE(uadam.step(params, g_step1).has_value());
  EXPECT_EQ(uadam.step_count(), 2u);
  EXPECT_EQ(uadam.skipped_steps(), 1u);

  // SkipElement test: poison element 1 with +Inf, element 0 must still update
  {
    uadam.set_non_finite_policy(NonFiniteGradPolicy::SkipElement);
    const std::vector<float> before = params;
    std::vector<float> partial_bad = g_step1;
    partial_bad[5] = std::numeric_limits<float>::infinity();
    ASSERT_TRUE(uadam.step(params, partial_bad).has_value());
    EXPECT_EQ(uadam.step_count(), 3u);
    EXPECT_NE(params[0], before[0]); // element 0 updated
    EXPECT_FLOAT_EQ(params[3], before[3]); // element 1 untouched
    EXPECT_FLOAT_EQ(params[4], before[4]);
    EXPECT_FLOAT_EQ(params[5], before[5]);
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // Replay exact sequence on GPU and check strict parity with CPU UniformAdam
  UniformAdam cpu_ref(6, opts);
  std::vector<float> cpu_params{1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 2.5f};

  auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(cpu_params));
  auto d_g = d3d12::DeviceBuffer::create(ctx, 6 * sizeof(float));
  auto d_g1 = d3d12::DeviceBuffer::create(ctx, 6 * sizeof(float));
  auto d_g2 = d3d12::DeviceBuffer::create(ctx, 2 * sizeof(float));
  auto d_st = d3d12::create_uniform_adam_state_gpu(ctx);
  ASSERT_TRUE(d_p && d_g && d_g1 && d_g2 && d_st);

  // Step 1: normal
  ASSERT_TRUE(cpu_ref.step(cpu_params, g_step1).has_value());
  ASSERT_TRUE(d_g->upload(ctx, std::span<const float>(g_step1)).has_value());
  {
    auto b = ctx.begin_batch();
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(d3d12::uniform_adam_step_gpu(ctx, *d_p, *d_g, *d_g1, *d_g2, *d_st, 6, opts, -1.0f, true).has_value());
    ASSERT_TRUE(ctx.submit_batch().has_value());
  }

  // Step 2: NaN gradient with SkipIteration
  std::vector<float> bad_grad = g_step1;
  bad_grad[4] = std::numeric_limits<float>::quiet_NaN();
  ASSERT_TRUE(cpu_ref.step(cpu_params, bad_grad).has_value());
  ASSERT_TRUE(d_g->upload(ctx, std::span<const float>(bad_grad)).has_value());
  {
    auto b = ctx.begin_batch();
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(d3d12::uniform_adam_step_gpu(ctx, *d_p, *d_g, *d_g1, *d_g2, *d_st, 6, opts, -1.0f, true).has_value());
    ASSERT_TRUE(ctx.submit_batch().has_value());
  }

  // Step 3: dynamic LR = 0.01
  cpu_ref.set_lr(0.01f);
  ASSERT_TRUE(cpu_ref.step(cpu_params, g_step1).has_value());
  ASSERT_TRUE(d_g->upload(ctx, std::span<const float>(g_step1)).has_value());
  {
    auto b = ctx.begin_batch();
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(d3d12::uniform_adam_step_gpu(ctx, *d_p, *d_g, *d_g1, *d_g2, *d_st, 6, opts, 0.01f, true).has_value());
    ASSERT_TRUE(ctx.submit_batch().has_value());
  }

  // Step 4: SkipElement with +Inf on element 1
  UniformAdamOptions se_opts = opts;
  se_opts.non_finite_policy = NonFiniteGradPolicy::SkipElement;
  cpu_ref.set_non_finite_policy(NonFiniteGradPolicy::SkipElement);
  std::vector<float> partial_bad = g_step1;
  partial_bad[5] = std::numeric_limits<float>::infinity();
  ASSERT_TRUE(cpu_ref.step(cpu_params, partial_bad).has_value());
  ASSERT_TRUE(d_g->upload(ctx, std::span<const float>(partial_bad)).has_value());
  {
    auto b = ctx.begin_batch();
    ASSERT_TRUE(b.has_value());
    ASSERT_TRUE(d3d12::uniform_adam_step_gpu(ctx, *d_p, *d_g, *d_g1, *d_g2, *d_st, 6, se_opts, 0.01f, true).has_value());
    ASSERT_TRUE(ctx.submit_batch().has_value());
  }

  std::vector<float> gpu_params(6);
  ASSERT_TRUE(d_p->download(ctx, std::span<float>(gpu_params)).has_value());
  auto st_info = d3d12::read_uniform_adam_state(ctx, *d_st);
  ASSERT_TRUE(st_info.has_value());
  EXPECT_EQ(st_info->step_count, cpu_ref.step_count());
  EXPECT_EQ(st_info->skipped_steps, cpu_ref.skipped_steps());
  for (std::size_t k = 0; k < 6; ++k)
    EXPECT_NEAR(gpu_params[k], cpu_params[k], 1e-5f);

  // Optimizer end-to-end with UniformAdam + Laplacian + Normal regularizers
  const std::vector<float> tgt_pos{
      -0.4f, -0.4f, -2.0f,
      0.4f, -0.4f, -2.0f,
      0.0f, 0.4f, -2.0f,
  };
  const std::vector<float> init_pos{
      -0.25f, -0.45f, -2.0f,
      0.55f, -0.30f, -2.0f,
      0.10f, 0.55f, -2.0f,
  };
  const std::vector<uint32_t> tri_idx{0u, 1u, 2u};
  const std::vector<float> ones_attr(3, 1.0f);
  const Mat4 mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);
  constexpr Resolution opt_res{32, 32};

  GeometryBuffer tgt_g;
  ImageBuffer tgt_sil;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, tri_idx}, mvp, opt_res, tgt_g).has_value());
  ASSERT_TRUE(cpu::extract_silhouette(tgt_g, tgt_sil).has_value());

  auto opt = d3d12::Optimizer::create(ctx, opt_res, 1);
  ASSERT_TRUE(opt.has_value());
  opt->set_optimizer_kind(OptimizerKind::UniformAdam);
  opt->set_uniform_adam_options(UniformAdamOptions{0.03f});
  opt->set_antialias_mode(AntialiasMode::EdgeGradPassthrough);
  CompositeLossOptions sil_only{};
  sil_only.image.enabled = false;
  opt->set_loss_options(sil_only);
  ASSERT_TRUE(opt->set_scene(MeshView{init_pos, tri_idx}, {ones_attr, 1}, mvp).has_value());
  ASSERT_TRUE(opt->set_target_silhouette(tgt_sil.span(), 1.0f, LossKind::L1).has_value());
  ASSERT_TRUE(opt->set_laplacian_options(LaplacianRegularizerOptions{0.05f, false}).has_value());
  ASSERT_TRUE(opt->set_normal_options(NormalRegularizerOptions{0.05f, 1e-6f}).has_value());

  auto l_start = opt->run(1);
  ASSERT_TRUE(l_start.has_value()) << l_start.error().message;
  opt->set_learning_rate(0.02f);
  auto l_end = opt->run(20);
  ASSERT_TRUE(l_end.has_value()) << l_end.error().message;
  EXPECT_LT(*l_end, *l_start);

  auto steps = opt->read_step_count();
  auto skips = opt->read_skipped_steps();
  ASSERT_TRUE(steps && skips);
  EXPECT_EQ(*steps, 21u);
  EXPECT_EQ(*skips, 0u);

  auto prof = opt->profile(2);
  ASSERT_TRUE(prof.has_value());
  auto has_pass = [&](const char *name)
  {
    return std::any_of(prof->begin(), prof->end(), [&](const auto &p) { return p.name == name; });
  };
  EXPECT_TRUE(has_pass("ExtractSilhouette"));
  EXPECT_TRUE(has_pass("LossGeneral"));
  EXPECT_TRUE(has_pass("EdgeGradBwdSil"));
  EXPECT_TRUE(has_pass("LaplacianRegularizer"));
  EXPECT_TRUE(has_pass("NormalRegularizer"));
  EXPECT_TRUE(has_pass("UniformAdam"));
#endif
}

} // namespace
