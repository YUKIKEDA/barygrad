#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#ifdef BARYGRAD_HAS_D3D12

#include <cmath>
#include <vector>

namespace
{

using namespace barygrad;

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


} // namespace

#endif // BARYGRAD_HAS_D3D12
