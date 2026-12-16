#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{

using namespace barygrad;

[[nodiscard]] double relative_l2_error(std::span<const float> approx, std::span<const float> ref) noexcept
{
  double d2 = 0.0, r2 = 0.0;
  for (std::size_t i = 0; i < approx.size(); ++i)
  {
    const double d = static_cast<double>(approx[i]) - static_cast<double>(ref[i]);
    const double r = static_cast<double>(ref[i]);
    d2 += d * d;
    r2 += r * r;
  }
  return (r2 > 0.0) ? std::sqrt(d2 / r2) : 0.0;
}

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

TEST(ElasticFilterAcceleratedTest, ThetaConvergenceOrder2AndModeAccuracyParity)
{
  // Non-trivial 1,296-vertex 3D rippled grid
  const int side = 36;
  const std::size_t nv = static_cast<std::size_t>(side * side);
  std::vector<float> pos(nv * 3), rhs(nv * 3), rad(nv);
  for (int y = 0; y < side; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(side - 1);
    for (int x = 0; x < side; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(side - 1);
      const std::size_t i = static_cast<std::size_t>(y * side + x);
      pos[3 * i + 0] = -1.0f + 2.0f * fx;
      pos[3 * i + 1] = -1.0f + 2.0f * fy;
      pos[3 * i + 2] = 0.35f * std::sin(fx * 5.0f) * std::cos(fy * 4.0f);
      rhs[3 * i + 0] = std::sin(fx * 3.1f + fy * 1.7f);
      rhs[3 * i + 1] = std::cos(fy * 2.9f - fx * 1.3f);
      rhs[3 * i + 2] = 0.4f * std::sin(fx * 7.0f);
      rad[i] = 0.04f + 0.03f * fx * fy;
    }
  }

  std::vector<float> ref_fixed(nv * 3), ref_pv(nv * 3);
  ElasticFilterOptions bf_fixed{};
  bf_fixed.method = ElasticFilterMethod::BruteForce;
  bf_fixed.fixed_radius = 0.06f;
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, ref_fixed, bf_fixed).has_value());

  ElasticFilterOptions bf_pv = bf_fixed;
  bf_pv.radius_mode = ElasticRadiusMode::PerVertex;
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, ref_pv, bf_pv, rad).has_value());

  // 1. Decreasing theta improves accuracy monotonically; Order 2 beats Order 1 at equal theta
  double prev_err_bh = 1e9;
  for (float theta : {0.8f, 0.5f, 0.25f})
  {
    ElasticFilterOptions bh2 = bf_fixed;
    bh2.method = ElasticFilterMethod::BarnesHut;
    bh2.theta = theta;
    bh2.multipole_order = 2;
    std::vector<float> out_bh2(nv * 3);
    ASSERT_TRUE(cpu::elastic_filter(pos, rhs, out_bh2, bh2).has_value());
    const double err = relative_l2_error(out_bh2, ref_fixed);
    EXPECT_LT(err, prev_err_bh);
    prev_err_bh = err;
  }
  EXPECT_LT(prev_err_bh, 1e-3);

  ElasticFilterOptions bh1 = bf_fixed;
  bh1.method = ElasticFilterMethod::BarnesHut;
  bh1.theta = 0.5f;
  bh1.multipole_order = 1;
  ElasticFilterOptions bh2 = bh1;
  bh2.multipole_order = 2;
  std::vector<float> out_bh1(nv * 3), out_bh2(nv * 3);
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, out_bh1, bh1).has_value());
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, out_bh2, bh2).has_value());
  EXPECT_LT(relative_l2_error(out_bh2, ref_fixed), relative_l2_error(out_bh1, ref_fixed));
  EXPECT_LT(relative_l2_error(out_bh2, ref_fixed), 1e-2);

  // 2. FastMultipole accuracy on PerVertex & separated query cloud
  const std::size_t nw = 320;
  std::vector<float> qry(nw * 3);
  for (std::size_t i = 0; i < nw; ++i)
  {
    const float u = static_cast<float>(i) / static_cast<float>(nw);
    qry[3 * i + 0] = -0.9f + 1.8f * std::cos(u * 13.0f);
    qry[3 * i + 1] = -0.9f + 1.8f * std::sin(u * 11.0f);
    qry[3 * i + 2] = 0.4f * std::sin(u * 5.0f);
  }
  std::vector<float> ref_sep(nw * 3), out_fmm_sep(nw * 3);
  ASSERT_TRUE(cpu::elastic_filter(pos, qry, rhs, ref_sep, bf_pv, rad).has_value());

  ElasticFilterOptions fmm_pv = bf_pv;
  fmm_pv.method = ElasticFilterMethod::FastMultipole;
  fmm_pv.theta = 0.5f;
  fmm_pv.multipole_order = 2;
  ASSERT_TRUE(cpu::elastic_filter(pos, qry, rhs, out_fmm_sep, fmm_pv, rad).has_value());
  EXPECT_LT(relative_l2_error(out_fmm_sep, ref_sep), 5e-3);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto gf_res = d3d12::GpuElasticFilter::create(ctx);
  ASSERT_TRUE(gf_res.has_value()) << gf_res.error().message;
  auto &gf = *gf_res;

  std::vector<float> gpu_bh2(nv * 3), gpu_fmm(nv * 3), gpu_fmm_sep(nw * 3);
  ASSERT_TRUE(gf.apply(ctx, pos, rhs, gpu_bh2, bh2).has_value());
  ElasticFilterOptions fmm_fixed = bf_fixed;
  fmm_fixed.method = ElasticFilterMethod::FastMultipole;
  fmm_fixed.theta = 0.5f;
  fmm_fixed.multipole_order = 2;
  ASSERT_TRUE(gf.apply(ctx, pos, rhs, gpu_fmm, fmm_fixed).has_value());
  ASSERT_TRUE(gf.apply(ctx, pos, qry, rhs, gpu_fmm_sep, fmm_pv, rad).has_value());

  EXPECT_LT(relative_l2_error(gpu_bh2, ref_fixed), 1e-2);
  EXPECT_LT(relative_l2_error(gpu_fmm, ref_fixed), 3e-3);
  EXPECT_LT(relative_l2_error(gpu_fmm_sep, ref_sep), 5e-3);
  {
    auto over_lim = gf.reserve(67'107'841ULL);
    ASSERT_FALSE(over_lim.has_value());
    EXPECT_EQ(over_lim.error().code, ErrorCode::InvalidArgument);
  }
#endif
}

TEST(ElasticFilterAcceleratedTest, TopologyReuseDegeneratePointsAndMultiViewOptimizer)
{
  // Stress test 1: Duplicate points & planar z=0 layout (never hangs, stays finite)
  {
    const std::size_t nv = 128;
    std::vector<float> dup_pos(nv * 3, 0.0f);
    std::vector<float> dup_rhs(nv * 3, 1.0f);
    for (std::size_t i = nv / 2; i < nv; ++i)
    {
      dup_pos[3 * i + 0] = static_cast<float>(i % 8) * 0.1f;
      dup_pos[3 * i + 1] = static_cast<float>(i / 8) * 0.1f;
    }
    ElasticFilterOptions fmm{};
    fmm.method = ElasticFilterMethod::FastMultipole;
    fmm.fixed_radius = 0.05f;
    std::vector<float> cpu_out(nv * 3), bf_out(nv * 3);
    ASSERT_TRUE(cpu::elastic_filter(dup_pos, dup_rhs, cpu_out, fmm).has_value());
    fmm.method = ElasticFilterMethod::BruteForce;
    ASSERT_TRUE(cpu::elastic_filter(dup_pos, dup_rhs, bf_out, fmm).has_value());
    EXPECT_LT(relative_l2_error(cpu_out, bf_out), 5e-3);

#ifdef BARYGRAD_HAS_D3D12
    auto ctx_res = d3d12::Context::create();
    ASSERT_TRUE(ctx_res.has_value());
    std::vector<float> gpu_out(nv * 3);
    fmm.method = ElasticFilterMethod::FastMultipole;
    ASSERT_TRUE(d3d12::elastic_filter(*ctx_res, dup_pos, dup_rhs, gpu_out, fmm).has_value());
    EXPECT_LT(relative_l2_error(gpu_out, bf_out), 5e-3);
#endif
  }

  // Stress test 2: Topology reuse across small vertex perturbations
  const std::size_t nv = 400;
  std::vector<float> pos(nv * 3), rhs(nv * 3);
  for (std::size_t i = 0; i < nv; ++i)
  {
    const float fx = static_cast<float>(i % 20) / 19.0f;
    const float fy = static_cast<float>(i / 20) / 19.0f;
    pos[3 * i + 0] = fx - 0.5f;
    pos[3 * i + 1] = fy - 0.5f;
    pos[3 * i + 2] = 0.1f * std::sin(fx * 4.0f);
    rhs[3 * i + 0] = fx * 0.2f;
    rhs[3 * i + 1] = -fy * 0.2f;
    rhs[3 * i + 2] = 0.05f;
  }

  ElasticFilterOptions reuse_opts{};
  reuse_opts.method = ElasticFilterMethod::FastMultipole;
  reuse_opts.fixed_radius = 0.06f;
  reuse_opts.rebuild_interval = 4;

  cpu::ElasticFilter cpu_f;
  std::vector<float> o0(nv * 3), o1(nv * 3), o_ref(nv * 3);
  ASSERT_TRUE(cpu_f.apply(pos, rhs, o0, reuse_opts).has_value());
  EXPECT_EQ(cpu_f.stats().topology_builds, 1u);
  EXPECT_EQ(cpu_f.stats().moment_refits, 1u);

  for (float &v : pos)
    v += 0.003f;
  ASSERT_TRUE(cpu_f.apply(pos, rhs, o1, reuse_opts).has_value());
  EXPECT_EQ(cpu_f.stats().topology_builds, 1u);
  EXPECT_EQ(cpu_f.stats().moment_refits, 2u);

  ElasticFilterOptions bf_opts = reuse_opts;
  bf_opts.method = ElasticFilterMethod::BruteForce;
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, o_ref, bf_opts).has_value());
  EXPECT_LT(relative_l2_error(o1, o_ref), 5e-3);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value());
  auto &ctx = *ctx_res;

  auto gf_res = d3d12::GpuElasticFilter::create(ctx);
  ASSERT_TRUE(gf_res.has_value());
  auto &gf = *gf_res;
  std::vector<float> go0(nv * 3), go1(nv * 3);
  ASSERT_TRUE(gf.apply(ctx, pos, rhs, go0, reuse_opts).has_value());
  for (float &v : pos)
    v += 0.002f;
  ASSERT_TRUE(gf.apply(ctx, pos, rhs, go1, reuse_opts).has_value());
  EXPECT_EQ(gf.stats().topology_builds, 1u);
  EXPECT_EQ(gf.stats().moment_refits, 2u);
  ASSERT_TRUE(cpu::elastic_filter(pos, rhs, o_ref, bf_opts).has_value());
  EXPECT_LT(relative_l2_error(go1, o_ref), 5e-3);

  // D3D12 Optimizer convergence with accelerated FastMultipole + topology reuse on subdivided grid
  const int grid_n = 34; // 1225 verts, 2312 tris -> uses FastMultipole in Auto or explicit mode
  const int v_side = grid_n + 1;
  const std::size_t g_nv = static_cast<std::size_t>(v_side * v_side);
  std::vector<float> init_pos(g_nv * 3), tgt_pos(g_nv * 3), ones_attr(g_nv, 1.0f);
  std::vector<uint32_t> grid_idx;
  for (int y = 0; y < v_side; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(grid_n);
    for (int x = 0; x < v_side; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(grid_n);
      const std::size_t vi = static_cast<std::size_t>(y * v_side + x);
      tgt_pos[3 * vi + 0] = -0.35f + 0.70f * fx;
      tgt_pos[3 * vi + 1] = -0.35f + 0.70f * fy;
      tgt_pos[3 * vi + 2] = -2.0f;
      init_pos[3 * vi + 0] = tgt_pos[3 * vi + 0] + 0.12f;
      init_pos[3 * vi + 1] = tgt_pos[3 * vi + 1] - 0.08f;
      init_pos[3 * vi + 2] = -2.0f;
    }
  }
  for (int y = 0; y < grid_n; ++y)
  {
    for (int x = 0; x < grid_n; ++x)
    {
      const uint32_t v00 = static_cast<uint32_t>(y * v_side + x);
      const uint32_t v10 = v00 + 1;
      const uint32_t v01 = v00 + static_cast<uint32_t>(v_side);
      const uint32_t v11 = v01 + 1;
      grid_idx.push_back(v00); grid_idx.push_back(v10); grid_idx.push_back(v11);
      grid_idx.push_back(v00); grid_idx.push_back(v11); grid_idx.push_back(v01);
    }
  }

  constexpr Resolution opt_res{32, 32};
  const Mat4 mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);
  GeometryBuffer tgt_g;
  ImageBuffer tgt_sil;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, grid_idx}, mvp, opt_res, tgt_g).has_value());
  ASSERT_TRUE(cpu::extract_silhouette(tgt_g, tgt_sil).has_value());

  auto opt = d3d12::Optimizer::create(ctx, opt_res, 1);
  ASSERT_TRUE(opt.has_value());
  opt->set_optimizer_kind(OptimizerKind::UniformAdam);
  opt->set_uniform_adam_options(UniformAdamOptions{0.02f});
  opt->set_antialias_mode(AntialiasMode::EdgeGradPassthrough);
  CompositeLossOptions sil_only{};
  sil_only.image.enabled = false;
  opt->set_loss_options(sil_only);
  ASSERT_TRUE(opt->set_scene(MeshView{init_pos, grid_idx}, {ones_attr, 1}, mvp).has_value());
  ASSERT_TRUE(opt->set_target_silhouette(tgt_sil.span(), 1.0f, LossKind::L1).has_value());

  ElasticFilterOptions opt_ef{};
  opt_ef.enabled = true;
  opt_ef.method = ElasticFilterMethod::FastMultipole;
  opt_ef.radius_mode = ElasticRadiusMode::PerVertex;
  opt_ef.adaptive_scale = 2.0f;
  opt_ef.rebuild_interval = 4;
  opt->set_elastic_filter_options(opt_ef);
  ASSERT_TRUE(opt->set_elastic_filter_radii({}).has_value());

  auto l0 = opt->run(1);
  ASSERT_TRUE(l0.has_value()) << l0.error().message;
  auto l15 = opt->run(15);
  ASSERT_TRUE(l15.has_value()) << l15.error().message;
  EXPECT_LT(*l15, *l0);

  // Hardware GPU 1M-vertex smoke test (kept out of WARP to avoid timeout)
  if (!ctx.is_warp())
  {
    const std::size_t n_1m = 1'000'000ULL;
    std::vector<float> p1m(n_1m * 3), r1m(n_1m * 3);
    for (std::size_t i = 0; i < n_1m; ++i)
    {
      const float fx = static_cast<float>(i % 1000u) * 0.002f - 1.0f;
      const float fy = static_cast<float>(i / 1000u) * 0.002f - 1.0f;
      p1m[3 * i + 0] = fx;
      p1m[3 * i + 1] = fy;
      p1m[3 * i + 2] = 0.1f * std::sin(fx * 4.0f);
      r1m[3 * i + 0] = fx;
      r1m[3 * i + 1] = fy;
      r1m[3 * i + 2] = 0.5f;
    }
    auto d_p1m = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(p1m));
    auto d_r1m = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(r1m));
    auto d_l1m = d3d12::DeviceBuffer::create(ctx, n_1m * 3ULL * sizeof(float));
    ASSERT_TRUE(d_p1m && d_r1m && d_l1m);

    ElasticFilterOptions fmm_1m{};
    fmm_1m.enabled = true;
    fmm_1m.method = ElasticFilterMethod::FastMultipole;
    fmm_1m.fixed_radius = 0.05f;
    ASSERT_TRUE(gf.apply_gpu(ctx, n_1m, *d_p1m, *d_r1m, *d_l1m, fmm_1m).has_value());
    EXPECT_EQ(gf.stats().num_sources, n_1m);
    std::vector<float> full_lhs(n_1m * 3);
    ASSERT_TRUE(d_l1m->download(ctx, std::span<float>(full_lhs)).has_value());
    for (std::size_t i = 0; i < 30; ++i)
      EXPECT_TRUE(std::isfinite(full_lhs[i]));
  }
  {
    auto over_lim = gf.reserve(67'107'841ULL);
    ASSERT_FALSE(over_lim.has_value());
    EXPECT_EQ(over_lim.error().code, ErrorCode::InvalidArgument);
  }
#endif
}

} // namespace
