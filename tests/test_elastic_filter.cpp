#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <algorithm>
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

[[nodiscard]] std::vector<float> ref_elastic_kernel_eval(
    std::span<const float> src_pos,
    std::span<const float> qry_pos,
    std::span<const float> rhs,
    float nu,
    std::span<const float> eps_per_source)
{
  constexpr double kPi = 3.14159265358979323846;
  const double a = 1.0 / (4.0 * kPi);
  const double b = a / (4.0 * (1.0 - static_cast<double>(nu)));
  const double denom = 1.5 * a - b;

  const std::size_t nv = src_pos.size() / 3;
  const std::size_t nw = qry_pos.size() / 3;
  std::vector<float> out(nw * 3, 0.0f);

  for (std::size_t i = 0; i < nw; ++i)
  {
    const double wx = qry_pos[3 * i + 0];
    const double wy = qry_pos[3 * i + 1];
    const double wz = qry_pos[3 * i + 2];
    double ax = 0.0, ay = 0.0, az = 0.0;
    for (std::size_t j = 0; j < nv; ++j)
    {
      const double rx = wx - static_cast<double>(src_pos[3 * j + 0]);
      const double ry = wy - static_cast<double>(src_pos[3 * j + 1]);
      const double rz = wz - static_cast<double>(src_pos[3 * j + 2]);
      const double eps = static_cast<double>(eps_per_source[j]);
      const double eps2 = eps * eps;
      const double r2_eps = rx * rx + ry * ry + rz * rz + eps2;
      const double r_eps = std::sqrt(r2_eps);
      const double r_eps3 = r_eps * r2_eps;
      const double norm = eps / denom;
      const double coeff_i = norm * ((a - b) / r_eps + 0.5 * a * eps2 / r_eps3);
      const double coeff_rr = norm * b / r_eps3;

      const double fx = rhs[3 * j + 0];
      const double fy = rhs[3 * j + 1];
      const double fz = rhs[3 * j + 2];
      const double dot_rf = rx * fx + ry * fy + rz * fz;

      ax += coeff_i * fx + coeff_rr * dot_rf * rx;
      ay += coeff_i * fy + coeff_rr * dot_rf * ry;
      az += coeff_i * fz + coeff_rr * dot_rf * rz;
    }
    out[3 * i + 0] = static_cast<float>(ax);
    out[3 * i + 1] = static_cast<float>(ay);
    out[3 * i + 2] = static_cast<float>(az);
  }
  return out;
}

TEST(ElasticFilterTest, SinglePointIdentityNormalizationAndValidation)
{
  const std::vector<float> p0{0.35f, -1.2f, 2.75f};
  const std::vector<float> rhs{-0.8f, 1.4f, 0.25f};
  std::vector<float> lhs(3, 0.0f);

  for (float nu : {-0.5f, 0.0f, 0.2f, 0.49f})
  {
    for (float rad : {1e-3f, 0.05f, 1.5f})
    {
      ElasticFilterOptions opts{};
      opts.enabled = true;
      opts.nu = nu;
      opts.radius_mode = ElasticRadiusMode::Fixed;
      opts.fixed_radius = rad;
      opts.min_radius = 1e-7f;

      ASSERT_TRUE(cpu::elastic_filter(p0, rhs, lhs, opts).has_value());
      EXPECT_NEAR(lhs[0], rhs[0], 1e-6f);
      EXPECT_NEAR(lhs[1], rhs[1], 1e-6f);
      EXPECT_NEAR(lhs[2], rhs[2], 1e-6f);

#ifdef BARYGRAD_HAS_D3D12
      auto ctx_res = d3d12::Context::create();
      ASSERT_TRUE(ctx_res.has_value());
      std::vector<float> gpu_lhs(3, 0.0f);
      ASSERT_TRUE(d3d12::elastic_filter(*ctx_res, p0, rhs, gpu_lhs, opts).has_value());
      EXPECT_NEAR(gpu_lhs[0], rhs[0], 1e-5f);
      EXPECT_NEAR(gpu_lhs[1], rhs[1], 1e-5f);
      EXPECT_NEAR(gpu_lhs[2], rhs[2], 1e-5f);
#endif
    }
  }

  // Validation error cases
  ElasticFilterOptions bad_nu{};
  bad_nu.nu = 0.9f; // >= 5/6
  EXPECT_FALSE(cpu::elastic_filter(p0, rhs, lhs, bad_nu).has_value());
  bad_nu.nu = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(cpu::elastic_filter(p0, rhs, lhs, bad_nu).has_value());

  ElasticFilterOptions bad_rad{};
  bad_rad.fixed_radius = 0.0f;
  EXPECT_FALSE(cpu::elastic_filter(p0, rhs, lhs, bad_rad).has_value());

  ElasticFilterOptions per_vtx{};
  per_vtx.radius_mode = ElasticRadiusMode::PerVertex;
  const std::vector<float> neg_rad{-0.1f};
  EXPECT_FALSE(cpu::elastic_filter(p0, rhs, lhs, per_vtx, {}).has_value());
  EXPECT_FALSE(cpu::elastic_filter(p0, rhs, lhs, per_vtx, neg_rad).has_value());

  // Safe in-place filtering on CPU (lhs aliases rhs)
  {
    ElasticFilterOptions opts{};
    opts.nu = 0.25f;
    opts.fixed_radius = 0.1f;
    std::vector<float> inout = rhs;
    ASSERT_TRUE(cpu::elastic_filter(p0, inout, inout, opts).has_value());
    EXPECT_NEAR(inout[0], rhs[0], 1e-6f);
    EXPECT_NEAR(inout[1], rhs[1], 1e-6f);
    EXPECT_NEAR(inout[2], rhs[2], 1e-6f);
  }
}

TEST(ElasticFilterTest, VertexAreasAdaptiveRadiiAndMultiTileParity)
{
  // Quad [0,1,2,3] + isolated vertex 4
  const std::vector<float> pos{
      0.0f, 0.0f, 0.0f,
      2.0f, 0.0f, 0.0f,
      2.0f, 1.5f, 0.0f,
      0.0f, 1.5f, 0.3f,
      4.0f, 4.0f, 4.0f, // isolated
  };
  const std::vector<uint32_t> idx{
      0u, 1u, 2u,
      0u, 2u, 3u,
  };
  const MeshView mesh{pos, idx};

  auto total_area = cpu::mesh_surface_area(mesh);
  ASSERT_TRUE(total_area.has_value());

  std::vector<float> areas(5, -1.0f);
  ASSERT_TRUE(cpu::vertex_areas(mesh, areas).has_value());
  EXPECT_FLOAT_EQ(areas[4], 0.0f);
  const float area_sum = std::accumulate(areas.begin(), areas.end(), 0.0f);
  EXPECT_NEAR(area_sum, *total_area, 1e-5f);

  std::vector<float> radii(5, 0.0f);
  constexpr float kMinRad = 1e-4f;
  ASSERT_TRUE(cpu::adaptive_vertex_radii(mesh, 2.0f, radii, kMinRad).has_value());
  EXPECT_FLOAT_EQ(radii[4], kMinRad);
  for (std::size_t v = 0; v < 4; ++v)
    EXPECT_NEAR(radii[v], std::max(std::sqrt(areas[v]) * 2.0f, kMinRad), 1e-6f);

  // Multi-tile point cloud (Nv=310 > 256, Nw=530 > 2*256) testing source/query separation & PerVertex mode
  const std::size_t nv = 310;
  const std::size_t nw = 530;
  std::vector<float> src_pos(nv * 3), qry_pos(nw * 3), rhs(nv * 3), src_rad(nv);
  for (std::size_t j = 0; j < nv; ++j)
  {
    const float t = static_cast<float>(j) * 0.037f;
    src_pos[3 * j + 0] = std::sin(t);
    src_pos[3 * j + 1] = std::cos(t * 1.3f);
    src_pos[3 * j + 2] = 0.25f * std::sin(t * 2.1f);
    rhs[3 * j + 0] = std::cos(t * 0.7f) * 0.1f;
    rhs[3 * j + 1] = std::sin(t * 1.1f) * 0.1f;
    rhs[3 * j + 2] = (j % 5 == 0 ? 0.2f : -0.05f);
    src_rad[j] = 0.04f + 0.02f * std::abs(std::sin(t));
  }
  for (std::size_t i = 0; i < nw; ++i)
  {
    const float u = static_cast<float>(i) * 0.029f;
    qry_pos[3 * i + 0] = 0.15f + 0.85f * std::cos(u);
    qry_pos[3 * i + 1] = -0.1f + 0.85f * std::sin(u * 0.9f);
    qry_pos[3 * i + 2] = 0.3f * std::cos(u * 1.7f);
  }

  ElasticFilterOptions opts{};
  opts.nu = 0.2f;
  opts.radius_mode = ElasticRadiusMode::PerVertex;
  opts.min_radius = 1e-6f;

  const auto ref = ref_elastic_kernel_eval(src_pos, qry_pos, rhs, opts.nu, src_rad);
  std::vector<float> cpu_lhs(nw * 3, 0.0f);
  ASSERT_TRUE(cpu::elastic_filter(src_pos, qry_pos, rhs, cpu_lhs, opts, src_rad).has_value());
  for (std::size_t k = 0; k < ref.size(); ++k)
    EXPECT_NEAR(cpu_lhs[k], ref[k], 5e-5f);

  // Symmetry & positive definiteness for self-mesh Fixed radius
  {
    const std::size_t m = 24;
    std::vector<float> p(src_pos.begin(), src_pos.begin() + m * 3);
    std::vector<float> x(m * 3), y(m * 3), kx(m * 3), ky(m * 3);
    for (std::size_t k = 0; k < m * 3; ++k)
    {
      x[k] = std::sin(static_cast<float>(k) * 0.41f);
      y[k] = std::cos(static_cast<float>(k) * 0.73f);
    }
    ElasticFilterOptions fixed_opts{};
    fixed_opts.nu = 0.2f;
    fixed_opts.radius_mode = ElasticRadiusMode::Fixed;
    fixed_opts.fixed_radius = 0.12f;
    ASSERT_TRUE(cpu::elastic_filter(p, x, kx, fixed_opts).has_value());
    ASSERT_TRUE(cpu::elastic_filter(p, y, ky, fixed_opts).has_value());
    double y_kx = 0.0, x_ky = 0.0, x_kx = 0.0;
    for (std::size_t k = 0; k < m * 3; ++k)
    {
      y_kx += static_cast<double>(y[k]) * static_cast<double>(kx[k]);
      x_ky += static_cast<double>(x[k]) * static_cast<double>(ky[k]);
      x_kx += static_cast<double>(x[k]) * static_cast<double>(kx[k]);
    }
    EXPECT_NEAR(y_kx, x_ky, 1e-4);
    EXPECT_GT(x_kx, 0.0);
  }

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // D3D12 vertex_areas & adaptive_vertex_radii parity
  {
    std::vector<float> gpu_areas(5, 0.0f), gpu_radii(5, 0.0f);
    ASSERT_TRUE(d3d12::vertex_areas(ctx, mesh, gpu_areas).has_value());
    ASSERT_TRUE(d3d12::adaptive_vertex_radii(ctx, mesh, 2.0f, gpu_radii, kMinRad).has_value());
    for (std::size_t v = 0; v < 5; ++v)
    {
      EXPECT_NEAR(gpu_areas[v], areas[v], 1e-5f);
      EXPECT_NEAR(gpu_radii[v], radii[v], 1e-5f);
    }
  }

  // D3D12 elastic_filter host parity
  {
    std::vector<float> gpu_lhs(nw * 3, 0.0f);
    ASSERT_TRUE(d3d12::elastic_filter(ctx, src_pos, qry_pos, rhs, gpu_lhs, opts, src_rad).has_value());
    for (std::size_t k = 0; k < cpu_lhs.size(); ++k)
      EXPECT_NEAR(gpu_lhs[k], cpu_lhs[k], 5e-5f);
  }

  // GPU-resident batch parity + aliasing rejection
  {
    auto d_src = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(src_pos));
    auto d_qry = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(qry_pos));
    auto d_rhs = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(rhs));
    auto d_rad = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(src_rad));
    auto d_lhs = d3d12::DeviceBuffer::create(ctx, nw * 3ULL * sizeof(float));
    ASSERT_TRUE(d_src && d_qry && d_rhs && d_rad && d_lhs);

    // Reject out_lhs == in_rhs alias
    EXPECT_FALSE(d3d12::elastic_filter_gpu(ctx, nv, *d_src, nv, *d_src, *d_rhs, *d_rhs, opts, &(*d_rad)).has_value());

    {
      auto b = ctx.begin_batch();
      ASSERT_TRUE(b.has_value());
      ASSERT_TRUE(d3d12::elastic_filter_gpu(ctx, nv, *d_src, nw, *d_qry, *d_rhs, *d_lhs, opts, &(*d_rad)).has_value());
      ASSERT_TRUE(ctx.submit_batch().has_value());
    }
    std::vector<float> batch_lhs(nw * 3);
    ASSERT_TRUE(d_lhs->download(ctx, std::span<float>(batch_lhs)).has_value());
    for (std::size_t k = 0; k < cpu_lhs.size(); ++k)
      EXPECT_NEAR(batch_lhs[k], cpu_lhs[k], 5e-5f);
  }
#endif
}

#ifdef BARYGRAD_HAS_D3D12
TEST(ElasticFilterTest, OptimizerIntegrationWithAdaptiveRadiiAndProfile)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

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

  ElasticFilterOptions ef_opts{};
  ef_opts.enabled = true;
  ef_opts.nu = 0.2f;
  ef_opts.radius_mode = ElasticRadiusMode::PerVertex;
  ef_opts.adaptive_scale = 2.0f;
  ef_opts.min_radius = 1e-4f;
  opt->set_elastic_filter_options(ef_opts);
  ASSERT_TRUE(opt->set_elastic_filter_radii({}).has_value());

  auto l0 = opt->run(1);
  ASSERT_TRUE(l0.has_value()) << l0.error().message;
  auto l20 = opt->run(20);
  ASSERT_TRUE(l20.has_value()) << l20.error().message;
  EXPECT_LT(*l20, *l0);

  auto prof = opt->profile(2);
  ASSERT_TRUE(prof.has_value());
  const bool has_elastic = std::any_of(
      prof->begin(), prof->end(), [](const auto &p) { return p.name == "ElasticFilter"; });
  EXPECT_TRUE(has_elastic);
}

TEST(ElasticFilterTest, OptimizerGeneralPathElasticFilterWithAdamBruteAndFmm)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> tgt_pos{
      -0.45f, -0.45f, -2.0f,
      0.45f, -0.40f, -2.0f,
      0.0f, 0.45f, -2.0f,
  };
  const std::vector<float> init_pos{
      -0.30f, -0.50f, -2.0f,
      0.60f, -0.25f, -2.0f,
      0.15f, 0.55f, -2.0f,
  };
  const std::vector<uint32_t> tri_idx{0u, 1u, 2u};
  const std::vector<float> vtx_colors{1.0f, 0.2f, 0.1f, 0.2f, 1.0f, 0.2f, 0.1f, 0.2f, 1.0f};
  const Mat4 mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);
  constexpr Resolution opt_res{32, 32};

  GeometryBuffer tgt_g;
  ImageBuffer tgt_img, tgt_aa;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, tri_idx}, mvp, opt_res, tgt_g).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{tgt_pos, tri_idx}, mvp, tgt_g, {vtx_colors, 3}, tgt_img).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{tgt_pos, tri_idx}, mvp, tgt_g, tgt_img, tgt_aa).has_value());

  for (const ElasticFilterMethod method : {ElasticFilterMethod::BruteForce, ElasticFilterMethod::FastMultipole})
  {
    auto opt = d3d12::Optimizer::create(ctx, opt_res, 3);
    ASSERT_TRUE(opt.has_value());
    opt->set_optimizer_kind(OptimizerKind::Adam);
    opt->set_adam_options(AdamOptions{0.03f, 0.9f, 0.999f, 1e-8f});
    ASSERT_TRUE(opt->set_scene(MeshView{init_pos, tri_idx}, {vtx_colors, 3}, mvp).has_value());
    ASSERT_TRUE(opt->set_target_image(tgt_aa.span()).has_value());

    ElasticFilterOptions ef_opts{};
    ef_opts.enabled = true;
    ef_opts.method = method;
    ef_opts.nu = 0.2f;
    ef_opts.radius_mode = ElasticRadiusMode::Fixed;
    ef_opts.fixed_radius = 0.2f;
    opt->set_elastic_filter_options(ef_opts);

    auto l0 = opt->run(1);
    ASSERT_TRUE(l0.has_value()) << l0.error().message;
    auto l10 = opt->run(10);
    ASSERT_TRUE(l10.has_value()) << l10.error().message;
    EXPECT_LT(*l10, *l0);

    std::vector<float> out_pos(init_pos.size(), 0.0f);
    ASSERT_TRUE(opt->read_positions(out_pos).has_value());
    for (float x : out_pos)
      EXPECT_TRUE(std::isfinite(x));
  }
}
#endif

} // namespace
