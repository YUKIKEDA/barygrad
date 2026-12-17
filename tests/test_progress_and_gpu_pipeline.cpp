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

struct QuadScene
{
  std::vector<float> tgt_pos;
  std::vector<float> init_pos;
  std::vector<uint32_t> indices;
  std::vector<float> vtx_attr;
  Mat4 mvp{};
  Resolution res{32, 32};
  int channels = 3;
  std::vector<float> tgt_img;
  std::vector<float> tgt_depth;
  std::vector<float> tgt_sil;
};

[[nodiscard]] QuadScene make_quad_scene()
{
  QuadScene s{};
  s.tgt_pos = {
      -0.45f, -0.45f, -2.0f,
      0.45f, -0.45f, -2.0f,
      0.45f, 0.45f, -2.0f,
      -0.45f, 0.45f, -2.0f,
  };
  s.init_pos = {
      -0.30f, -0.50f, -2.0f,
      0.55f, -0.35f, -2.05f,
      0.35f, 0.55f, -2.0f,
      -0.55f, 0.30f, -1.95f,
  };
  s.indices = {0u, 1u, 2u, 0u, 2u, 3u};
  s.vtx_attr = {
      1.0f, 0.2f, 0.1f,
      0.2f, 0.9f, 0.3f,
      0.1f, 0.4f, 0.95f,
      0.9f, 0.8f, 0.2f,
  };
  s.mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);

  GeometryBuffer geom;
  ImageBuffer interp_img, aa_img, sil_img;
  ScalarBuffer<float> depth_buf;
  EXPECT_TRUE(cpu::rasterize(MeshView{s.tgt_pos, s.indices}, s.mvp, s.res, geom).has_value());
  EXPECT_TRUE(cpu::interpolate(MeshView{s.tgt_pos, s.indices}, s.mvp, geom, {s.vtx_attr, s.channels}, interp_img).has_value());
  EXPECT_TRUE(cpu::antialias(MeshView{s.tgt_pos, s.indices}, s.mvp, geom, interp_img, aa_img).has_value());
  EXPECT_TRUE(cpu::extract_depth(geom, depth_buf).has_value());
  EXPECT_TRUE(cpu::extract_silhouette(geom, sil_img).has_value());
  s.tgt_img = std::move(aa_img.data);
  s.tgt_depth = std::move(depth_buf.data);
  s.tgt_sil = std::move(sil_img.data);
  return s;
}

TEST(ProgressAndGpuPipelineTest, LossHistoryMatchesStepByStepFastAndGeneral)
{
  const QuadScene s = make_quad_scene();

  // 1. Fast-path batch vs step-by-step
  {
    auto ctx_res = d3d12::Context::create();
    ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
    auto &ctx = *ctx_res;

    auto opt_step = d3d12::Optimizer::create(ctx, s.res, s.channels);
    auto opt_hist = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt_step && opt_hist);

    ASSERT_TRUE(opt_step->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_hist->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_step->set_target_image(s.tgt_img).has_value());
    ASSERT_TRUE(opt_hist->set_target_image(s.tgt_img).has_value());

    std::vector<float> expected_losses(8, 0.0f);
    for (int i = 0; i < 8; ++i)
    {
      auto r = opt_step->run(1, 0.004f);
      ASSERT_TRUE(r.has_value()) << r.error().message;
      expected_losses[static_cast<std::size_t>(i)] = *r;
    }

    d3d12::RunOptions ropts{};
    ropts.learning_rate = 0.004f;
    ropts.record_loss_history = true;
    auto rr = opt_hist->run(8, ropts);
    ASSERT_TRUE(rr.has_value()) << rr.error().message;
    EXPECT_EQ(rr->iterations_completed, 8);
    ASSERT_EQ(rr->loss_history.size(), 8u);
    for (int i = 0; i < 8; ++i)
      EXPECT_NEAR(rr->loss_history[static_cast<std::size_t>(i)], expected_losses[static_cast<std::size_t>(i)], 1e-5f);
    EXPECT_FLOAT_EQ(rr->final_loss, rr->loss_history.back());

    std::vector<float> p_step(s.init_pos.size()), p_hist(s.init_pos.size());
    ASSERT_TRUE(opt_step->read_positions(p_step).has_value());
    ASSERT_TRUE(opt_hist->read_positions(p_hist).has_value());
    for (std::size_t k = 0; k < p_step.size(); ++k)
      EXPECT_NEAR(p_hist[k], p_step[k], 1e-5f);
  }

  // 2. Multi-chunk General-path (composite image + depth + silhouette + Laplacian + Normal)
  {
    d3d12::ContextOptions copts{};
    copts.max_iterations_per_submit = 3; // forces multiple TDR-safe chunks across 10 iterations
    auto ctx_res = d3d12::Context::create(copts);
    ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
    auto &ctx = *ctx_res;

    auto opt_step = d3d12::Optimizer::create(ctx, s.res, s.channels);
    auto opt_hist = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt_step && opt_hist);

    auto configure = [&](d3d12::Optimizer &opt)
    {
      ASSERT_TRUE(opt.set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
      ASSERT_TRUE(opt.set_target_image(s.tgt_img).has_value());
      ASSERT_TRUE(opt.set_target_depth(s.tgt_depth, 0.5f).has_value());
      ASSERT_TRUE(opt.set_target_silhouette(s.tgt_sil, 0.25f, LossKind::L1).has_value());
      ASSERT_TRUE(opt.set_laplacian_options(LaplacianRegularizerOptions{0.05f, false}).has_value());
      ASSERT_TRUE(opt.set_normal_options(NormalRegularizerOptions{0.05f, 1e-6f}).has_value());
    };
    configure(*opt_step);
    configure(*opt_hist);

    std::vector<float> expected_losses(10, 0.0f);
    for (int i = 0; i < 10; ++i)
    {
      auto r = opt_step->run(1, 0.015f);
      ASSERT_TRUE(r.has_value()) << r.error().message;
      expected_losses[static_cast<std::size_t>(i)] = *r;
    }

    d3d12::RunOptions ropts{};
    ropts.learning_rate = 0.015f;
    ropts.record_loss_history = true;
    auto rr = opt_hist->run(10, ropts);
    ASSERT_TRUE(rr.has_value()) << rr.error().message;
    EXPECT_EQ(rr->iterations_completed, 10);
    ASSERT_EQ(rr->loss_history.size(), 10u);
    for (int i = 0; i < 10; ++i)
      EXPECT_NEAR(rr->loss_history[static_cast<std::size_t>(i)], expected_losses[static_cast<std::size_t>(i)], 1e-5f);
  }
}

TEST(ProgressAndGpuPipelineTest, LossBreakdownMatchesIndividualTerms)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
  ASSERT_TRUE(opt.has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(s.tgt_img).has_value());
  ASSERT_TRUE(opt->set_target_depth(s.tgt_depth, 0.5f).has_value());
  ASSERT_TRUE(opt->set_target_silhouette(s.tgt_sil, 0.4f, LossKind::L1).has_value());
  ASSERT_TRUE(opt->set_laplacian_options(LaplacianRegularizerOptions{0.1f, false}).has_value());
  ASSERT_TRUE(opt->set_normal_options(NormalRegularizerOptions{0.1f, 1e-6f}).has_value());

  d3d12::RunOptions ropts{};
  ropts.learning_rate = 0.02f;
  ropts.record_loss_history = true;
  ropts.record_loss_breakdown = true;
  auto rr = opt->run(5, ropts);
  ASSERT_TRUE(rr.has_value()) << rr.error().message;
  ASSERT_EQ(rr->loss_history.size(), 5u);
  ASSERT_EQ(rr->loss_breakdown_history.size(), 5u);

  for (std::size_t i = 0; i < 5u; ++i)
  {
    const auto &b = rr->loss_breakdown_history[i];
    EXPECT_GT(b.image, 0.0f);
    EXPECT_GT(b.depth, 0.0f);
    EXPECT_GT(b.silhouette, 0.0f);
    if (i == 0u)
    {
      // At iteration 0, positions == initial mesh so displacement-from-init regularizers are 0.
      EXPECT_FLOAT_EQ(b.laplacian, 0.0f);
      EXPECT_FLOAT_EQ(b.normal, 0.0f);
    }
    else
    {
      EXPECT_GT(b.laplacian, 0.0f);
      EXPECT_GT(b.normal, 0.0f);
    }
    const float sum = b.image + b.depth + b.silhouette + b.laplacian + b.normal;
    EXPECT_NEAR(sum, b.total, 1e-5f);
    EXPECT_NEAR(b.total, rr->loss_history[i], 1e-5f);
  }
}

TEST(ProgressAndGpuPipelineTest, SnapshotsEarlyStopAndDirectReadbacks)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
  ASSERT_TRUE(opt.has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(s.tgt_img).has_value());

  d3d12::RunOptions ropts{};
  ropts.learning_rate = 0.02f;
  ropts.record_loss_history = true;
  ropts.snapshot_interval = 3; // 0-based indices 2, 5
  ropts.snapshot_include_last = true; // index 7
  ropts.snapshot_iterations = {1, 4}; // merged unique -> {1, 2, 4, 5, 7}
  ropts.capture_positions = true;
  ropts.capture_depth = true;
  ropts.capture_image = true;
  ropts.capture_silhouette = true;

  auto rr = opt->run(8, ropts);
  ASSERT_TRUE(rr.has_value()) << rr.error().message;
  ASSERT_EQ(rr->snapshots.size(), 5u);
  const std::array<int, 5> expected_iters{1, 2, 4, 5, 7};
  for (std::size_t i = 0; i < expected_iters.size(); ++i)
  {
    const auto &snap = rr->snapshots[i];
    EXPECT_EQ(snap.iteration, expected_iters[i]);
    EXPECT_NEAR(snap.loss, rr->loss_history[static_cast<std::size_t>(expected_iters[i])], 1e-6f);
    EXPECT_EQ(snap.positions.size(), s.init_pos.size());
    EXPECT_EQ(snap.depth.size(), s.res.num_pixels());
    EXPECT_EQ(snap.image.size(), s.res.num_pixels() * static_cast<std::size_t>(s.channels));
    EXPECT_EQ(snap.silhouette.size(), s.res.num_pixels());
  }

  std::vector<float> cur_pos(s.init_pos.size());
  ASSERT_TRUE(opt->read_positions(cur_pos).has_value());
  for (std::size_t k = 0; k < cur_pos.size(); ++k)
    EXPECT_NEAR(rr->snapshots.back().positions[k], cur_pos[k], 1e-6f);

  // Direct readbacks & low-level GPU extractors must match CPU rendering of final positions
  std::vector<float> gpu_depth(s.res.num_pixels());
  std::vector<float> gpu_img(s.res.num_pixels() * static_cast<std::size_t>(s.channels));
  std::vector<float> gpu_sil(s.res.num_pixels());
  ASSERT_TRUE(opt->read_depth(gpu_depth).has_value());
  ASSERT_TRUE(opt->read_image(gpu_img).has_value());
  ASSERT_TRUE(opt->read_silhouette(gpu_sil).has_value());

  GeometryBuffer cpu_geom;
  ImageBuffer cpu_interp, cpu_aa, cpu_sil;
  ScalarBuffer<float> cpu_depth;
  ScalarBuffer<uint32_t> cpu_tri;
  ASSERT_TRUE(cpu::rasterize(MeshView{cur_pos, s.indices}, s.mvp, s.res, cpu_geom).has_value());
  ASSERT_TRUE(cpu::extract_depth(cpu_geom, cpu_depth).has_value());
  ASSERT_TRUE(cpu::extract_tri_id(cpu_geom, cpu_tri).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{cur_pos, s.indices}, s.mvp, cpu_geom, {s.vtx_attr, s.channels}, cpu_interp).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{cur_pos, s.indices}, s.mvp, cpu_geom, cpu_interp, cpu_aa).has_value());
  ASSERT_TRUE(cpu::extract_silhouette(cpu_geom, cpu_sil).has_value());
  ImageBuffer cpu_sil_aa;
  ASSERT_TRUE(cpu::antialias(MeshView{cur_pos, s.indices}, s.mvp, cpu_geom, cpu_sil, cpu_sil_aa).has_value());

  for (std::size_t i = 0; i < s.res.num_pixels(); ++i)
  {
    EXPECT_NEAR(gpu_depth[i], cpu_depth.data[i], 5e-5f);
    EXPECT_NEAR(gpu_sil[i], cpu_sil_aa.data[i], 5e-5f);
  }
  for (std::size_t i = 0; i < gpu_img.size(); ++i)
    EXPECT_NEAR(gpu_img[i], cpu_aa.data[i], 5e-5f);

  // Also test extract_depth_gpu and extract_tri_id_gpu directly
  auto d_dep = d3d12::DeviceBuffer::create(ctx, s.res.num_pixels() * sizeof(float));
  auto d_tri = d3d12::DeviceBuffer::create(ctx, s.res.num_pixels() * sizeof(uint32_t));
  ASSERT_TRUE(d_dep && d_tri);
  ASSERT_TRUE(d3d12::extract_depth_gpu(ctx, s.res, opt->geometry_buffer(), *d_dep).has_value());
  ASSERT_TRUE(d3d12::extract_tri_id_gpu(ctx, s.res, opt->geometry_buffer(), *d_tri).has_value());
  std::vector<float> ext_dep(s.res.num_pixels());
  std::vector<uint32_t> ext_tri(s.res.num_pixels());
  ASSERT_TRUE(d_dep->download(ctx, std::span<float>(ext_dep)).has_value());
  ASSERT_TRUE(d_tri->download(ctx, std::span<uint32_t>(ext_tri)).has_value());
  for (std::size_t i = 0; i < s.res.num_pixels(); ++i)
  {
    EXPECT_NEAR(ext_dep[i], cpu_depth.data[i], 1e-5f);
    EXPECT_EQ(ext_tri[i], cpu_tri.data[i]);
  }

  // Test early stopping via on_progress callback
  ASSERT_TRUE(opt->reset_state().has_value());
  ASSERT_TRUE(opt->write_positions(s.init_pos).has_value());
  d3d12::RunOptions early_opts{};
  early_opts.learning_rate = 0.02f;
  early_opts.record_loss_history = true;
  early_opts.snapshot_interval = 1;
  early_opts.capture_positions = true;
  int seen_cbs = 0;
  auto early_res = opt->run(10, early_opts, [&](const d3d12::IterationSnapshot &snap) -> bool
  {
    ++seen_cbs;
    return snap.iteration < 3; // stop after iter 3 -> 4 iterations completed
  });
  ASSERT_TRUE(early_res.has_value()) << early_res.error().message;
  EXPECT_EQ(seen_cbs, 4);
  EXPECT_EQ(early_res->iterations_completed, 4);
  EXPECT_EQ(early_res->loss_history.size(), 4u);
  auto steps = opt->read_step_count();
  ASSERT_TRUE(steps.has_value());
  EXPECT_EQ(*steps, 4u);
}

TEST(ProgressAndGpuPipelineTest, IntegratedStageTimingsAndExtendedPassTiming)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
  ASSERT_TRUE(opt.has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(s.tgt_img).has_value());
  ASSERT_TRUE(opt->set_laplacian_options(LaplacianRegularizerOptions{0.05f, false}).has_value());

  d3d12::RunOptions ropts{};
  ropts.learning_rate = 0.02f;
  ropts.measure_stage_timings = true;
  ropts.record_loss_history = true;
  auto rr = opt->run(6, ropts);
  ASSERT_TRUE(rr.has_value()) << rr.error().message;
  EXPECT_EQ(rr->iterations_completed, 6);
  ASSERT_FALSE(rr->stage_timings.empty());
  EXPECT_GE(rr->total_gpu_ms, 0.0);
  double sum_totals = 0.0;
  for (const auto &pt : rr->stage_timings)
  {
    EXPECT_FALSE(pt.name.empty());
    EXPECT_GE(pt.min_gpu_ms, 0.0);
    EXPECT_LE(pt.min_gpu_ms, pt.gpu_ms + 1e-12);
    EXPECT_LE(pt.gpu_ms, pt.max_gpu_ms + 1e-12);
    EXPECT_NEAR(pt.total_gpu_ms, pt.gpu_ms * 6.0, 1e-9);
    sum_totals += pt.total_gpu_ms;
  }
  EXPECT_NEAR(sum_totals, rr->total_gpu_ms, 1e-6);
}

TEST(ProgressAndGpuPipelineTest, GpuBufferAccessAndCustomGpuStages)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // 1. Custom GradientFilter & ParameterUpdate callbacks match built-in ElasticFilter + Adam
  {
    auto opt_ref = d3d12::Optimizer::create(ctx, s.res, s.channels);
    auto opt_custom = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt_ref && opt_custom);

    ElasticFilterOptions eopts{};
    eopts.enabled = true;
    eopts.method = ElasticFilterMethod::BruteForce;
    eopts.nu = 0.25f;
    eopts.fixed_radius = 0.1f;

    d3d12::OptimizerPipelineConfig cfg{};
    cfg.elastic_filter = eopts;
    cfg.adam = AdamOptions{0.02f, 0.9f, 0.999f, 1e-8f};

    ASSERT_TRUE(opt_ref->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(opt_custom->set_pipeline_config(cfg).has_value());
    EXPECT_EQ(opt_custom->pipeline_config().adam.lr, 0.02f);

    ASSERT_TRUE(opt_ref->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_custom->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_ref->set_target_image(s.tgt_img).has_value());
    ASSERT_TRUE(opt_custom->set_target_image(s.tgt_img).has_value());

    const std::size_t nv = 4;
    auto d_filt_tmp = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
    auto d_m = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
    auto d_v = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
    ASSERT_TRUE(d_filt_tmp && d_m && d_v);

    // Reject illegal host download inside a GPU stage callback
    opt_custom->set_gpu_stage_callback(d3d12::GpuStageSlot::PostBackward, [](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int) -> Result<void>
    {
      std::vector<float> tmp(b.num_vertices * 3);
      return b.positions->download(c, std::span<float>(tmp)); // must fail with InvalidArgument
    });
    auto bad_res = opt_custom->run(1, 0.02f);
    EXPECT_FALSE(bad_res.has_value());
    EXPECT_EQ(bad_res.error().code, ErrorCode::InvalidArgument);

    // Replace both GradientFilter (elastic_filter_gpu -> d_filt_tmp) and ParameterUpdate (adam_step_gpu reading d_filt_tmp)
    opt_custom->clear_all_gpu_stage_callbacks();
    opt_custom->set_gpu_stage_callback(d3d12::GpuStageSlot::GradientFilter, [&](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int) -> Result<void>
    {
      return d3d12::elastic_filter_gpu(
          c, b.num_vertices, *b.positions, b.num_vertices, *b.positions,
          *b.position_gradients, *d_filt_tmp, eopts);
    });
    opt_custom->set_gpu_stage_callback(d3d12::GpuStageSlot::ParameterUpdate, [&](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int iter) -> Result<void>
    {
      return d3d12::adam_step_gpu(
          c, *b.positions, *d_filt_tmp, *d_m, *d_v,
          b.num_vertices * 3ULL, static_cast<uint64_t>(iter + 1), cfg.adam, -1.0f, true);
    });

    d3d12::RunOptions ropts{};
    ropts.record_loss_history = true;
    ropts.measure_stage_timings = true;
    auto r_ref = opt_ref->run(5, ropts);
    auto r_cus = opt_custom->run(5, ropts);
    ASSERT_TRUE(r_ref && r_cus) << (r_cus ? "" : r_cus.error().message);
    for (int i = 0; i < 5; ++i)
      EXPECT_NEAR(r_cus->loss_history[static_cast<std::size_t>(i)], r_ref->loss_history[static_cast<std::size_t>(i)], 1e-5f);

    std::vector<float> p_ref(nv * 3), p_cus(nv * 3);
    ASSERT_TRUE(opt_ref->read_positions(p_ref).has_value());
    ASSERT_TRUE(opt_custom->read_positions(p_cus).has_value());
    for (std::size_t k = 0; k < p_ref.size(); ++k)
      EXPECT_NEAR(p_cus[k], p_ref[k], 1e-5f);

    bool has_custom_filter = std::any_of(r_cus->stage_timings.begin(), r_cus->stage_timings.end(), [](const auto &t)
    { return t.name == "CustomGradientFilter"; });
    bool has_custom_upd = std::any_of(r_cus->stage_timings.begin(), r_cus->stage_timings.end(), [](const auto &t)
    { return t.name == "CustomParameterUpdate"; });
    EXPECT_TRUE(has_custom_filter);
    EXPECT_TRUE(has_custom_upd);
  }

  // 2. Pure PostBackward gradient zeroing (frozen geometry) + copy_positions_from_gpu + set_cameras
  {
    auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt.has_value());
    ASSERT_TRUE(opt->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt->set_target_image(s.tgt_img).has_value());

    opt->set_gpu_stage_callback(d3d12::GpuStageSlot::PostBackward, [](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int) -> Result<void>
    {
      return b.position_gradients->clear_zero(c);
    });
    ASSERT_TRUE(opt->run(3, 0.05f).has_value());
    std::vector<float> pos_after(s.init_pos.size());
    ASSERT_TRUE(opt->read_positions(pos_after).has_value());
    for (std::size_t k = 0; k < s.init_pos.size(); ++k)
      EXPECT_FLOAT_EQ(pos_after[k], s.init_pos[k]);

    // Test copy_positions_from_gpu & set_cameras & direct buffer accessors
    auto d_new_pos = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(s.tgt_pos));
    ASSERT_TRUE(d_new_pos.has_value());
    ASSERT_TRUE(opt->copy_positions_from_gpu(*d_new_pos).has_value());
    EXPECT_TRUE(opt->positions_buffer().valid());
    EXPECT_TRUE(opt->indices_buffer().valid());
    EXPECT_TRUE(opt->attributes_buffer().valid());
    EXPECT_TRUE(opt->gradients_buffer().valid());
    EXPECT_TRUE(opt->geometry_buffer().valid());
    EXPECT_TRUE(opt->image_buffer().valid());
    EXPECT_TRUE(opt->silhouette_buffer().valid());

    opt->clear_all_gpu_stage_callbacks();
    ASSERT_TRUE(opt->set_camera(s.mvp).has_value());
    auto loss_at_target = opt->run(1, 0.0f);
    ASSERT_TRUE(loss_at_target.has_value());
    EXPECT_NEAR(*loss_at_target, 0.0f, 1e-4f);
  }
}

TEST(ProgressAndGpuPipelineTest, UpdateSubstepsValidationAndParityAtOne)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  auto opt_chk = d3d12::Optimizer::create(ctx, s.res, s.channels);
  ASSERT_TRUE(opt_chk.has_value());
  EXPECT_EQ(opt_chk->update_substeps(), 1u);
  EXPECT_EQ(opt_chk->pipeline_config().update_substeps, 1u);

  auto bad_set = opt_chk->set_update_substeps(0u);
  ASSERT_FALSE(bad_set.has_value());
  EXPECT_EQ(bad_set.error().code, ErrorCode::InvalidArgument);

  d3d12::OptimizerPipelineConfig bad_cfg{};
  bad_cfg.update_substeps = 0u;
  auto bad_cfg_res = opt_chk->set_pipeline_config(bad_cfg);
  ASSERT_FALSE(bad_cfg_res.has_value());
  EXPECT_EQ(bad_cfg_res.error().code, ErrorCode::InvalidArgument);

  // update_substeps = 1 must produce identical results on both Fast Path and General Path
  for (bool use_general : {false, true})
  {
    auto opt_a = d3d12::Optimizer::create(ctx, s.res, s.channels);
    auto opt_b = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt_a && opt_b);

    d3d12::OptimizerPipelineConfig cfg{};
    cfg.adam = AdamOptions{0.02f, 0.9f, 0.999f, 1e-8f};
    if (use_general)
    {
      cfg.optimizer_kind = OptimizerKind::UniformAdam;
      cfg.uniform_adam.lr = 0.02f;
      cfg.elastic_filter.enabled = true;
      cfg.elastic_filter.method = ElasticFilterMethod::BruteForce;
      cfg.elastic_filter.fixed_radius = 0.1f;
      cfg.laplacian.weight = 0.02f;
    }

    ASSERT_TRUE(opt_a->set_pipeline_config(cfg).has_value());
    cfg.update_substeps = 1u;
    ASSERT_TRUE(opt_b->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(opt_b->set_update_substeps(1u).has_value());

    ASSERT_TRUE(opt_a->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_b->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
    ASSERT_TRUE(opt_a->set_target_image(s.tgt_img).has_value());
    ASSERT_TRUE(opt_b->set_target_image(s.tgt_img).has_value());

    d3d12::RunOptions ropts{};
    ropts.record_loss_history = true;
    auto ra = opt_a->run(5, ropts);
    auto rb = opt_b->run(5, ropts);
    ASSERT_TRUE(ra && rb);
    ASSERT_EQ(ra->loss_history.size(), 5u);
    ASSERT_EQ(rb->loss_history.size(), 5u);
    for (std::size_t i = 0; i < 5; ++i)
      EXPECT_NEAR(ra->loss_history[i], rb->loss_history[i], 1e-5f);

    std::vector<float> pa(s.init_pos.size()), pb(s.init_pos.size());
    ASSERT_TRUE(opt_a->read_positions(pa).has_value());
    ASSERT_TRUE(opt_b->read_positions(pb).has_value());
    for (std::size_t k = 0; k < pa.size(); ++k)
      EXPECT_NEAR(pa[k], pb[k], 1e-5f);
  }
}

TEST(ProgressAndGpuPipelineTest, UpdateSubstepsCpuReferenceParityAndTimings)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // Build a 7x7 grid mesh (49 vertices, 72 triangles -> >=2 LBVH leaves for BarnesHut & PerVertex radii)
  constexpr int kGrid = 7;
  std::vector<float> tgt_pos, init_pos, vtx_attr;
  std::vector<uint32_t> indices;
  for (int y = 0; y < kGrid; ++y)
  {
    for (int x = 0; x < kGrid; ++x)
    {
      float fx = -0.45f + 0.90f * (static_cast<float>(x) / (kGrid - 1));
      float fy = -0.45f + 0.90f * (static_cast<float>(y) / (kGrid - 1));
      tgt_pos.push_back(fx);
      tgt_pos.push_back(fy);
      tgt_pos.push_back(-2.0f);
      float dx = 0.06f * std::sin(fx * 3.1f + fy * 1.7f);
      float dy = 0.06f * std::cos(fy * 2.5f - fx * 1.3f);
      init_pos.push_back(fx + dx);
      init_pos.push_back(fy + dy);
      init_pos.push_back(-2.0f);
      vtx_attr.push_back(0.2f + 0.7f * (static_cast<float>(x) / (kGrid - 1)));
      vtx_attr.push_back(0.2f + 0.7f * (static_cast<float>(y) / (kGrid - 1)));
      vtx_attr.push_back(0.6f);
    }
  }
  for (int y = 0; y < kGrid - 1; ++y)
  {
    for (int x = 0; x < kGrid - 1; ++x)
    {
      uint32_t i0 = static_cast<uint32_t>(y * kGrid + x);
      uint32_t i1 = i0 + 1u;
      uint32_t i2 = i0 + static_cast<uint32_t>(kGrid);
      uint32_t i3 = i2 + 1u;
      indices.insert(indices.end(), {i0, i1, i3, i0, i3, i2});
    }
  }

  constexpr Resolution res{32, 32};
  constexpr int C = 3;
  const Mat4 mvp = make_perspective(0.8f, 1.0f, 0.1f, 10.0f);
  GeometryBuffer tgt_g;
  ImageBuffer tgt_i, tgt_a;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, indices}, mvp, res, tgt_g).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{tgt_pos, indices}, mvp, tgt_g, {vtx_attr, C}, tgt_i).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{tgt_pos, indices}, mvp, tgt_g, tgt_i, tgt_a).has_value());

  struct CaseCfg
  {
    ElasticFilterMethod method;
    ElasticRadiusMode radius_mode;
    uint32_t substeps;
    uint32_t rebuild_interval;
  };
  const std::array<CaseCfg, 3> cases = {{
      {ElasticFilterMethod::BruteForce, ElasticRadiusMode::Fixed, 2u, 1u},
      {ElasticFilterMethod::BarnesHut, ElasticRadiusMode::Fixed, 3u, 1u},
      {ElasticFilterMethod::BarnesHut, ElasticRadiusMode::PerVertex, 2u, 2u},
  }};

  constexpr int kIters = 3;
  for (const CaseCfg &cc : cases)
  {
    d3d12::OptimizerPipelineConfig cfg{};
    cfg.optimizer_kind = OptimizerKind::UniformAdam;
    cfg.uniform_adam.lr = 0.025f;
    cfg.uniform_adam.vector_dim = 3u;
    cfg.laplacian.weight = 0.02f;
    cfg.normal.weight = 0.01f;
    cfg.elastic_filter.enabled = true;
    cfg.elastic_filter.method = cc.method;
    cfg.elastic_filter.nu = 0.25f;
    cfg.elastic_filter.radius_mode = cc.radius_mode;
    cfg.elastic_filter.fixed_radius = 0.15f;
    cfg.elastic_filter.adaptive_scale = 1.0f;
    cfg.elastic_filter.min_radius = 1e-4f;
    cfg.elastic_filter.theta = 0.4f;
    cfg.elastic_filter.rebuild_interval = cc.rebuild_interval;
    cfg.update_substeps = cc.substeps;

    // 1. CPU reference loop following exact Issue #30 substep semantics
    std::vector<float> cpu_pos = init_pos;
    std::vector<float> cpu_losses;
    const std::size_t nv = cpu_pos.size() / 3;
    auto cpu_lap = cpu::LaplacianRegularizer::create(MeshView{init_pos, indices});
    auto cpu_norm = cpu::NormalRegularizer::create(MeshView{init_pos, indices}, cfg.normal.eps);
    ASSERT_TRUE(cpu_lap && cpu_norm);
    cpu::ElasticFilter cpu_ef_accel;
    UniformAdam cpu_opt(cpu_pos.size(), cfg.uniform_adam);

    GeometryBuffer cg;
    ImageBuffer ci, ca;
    std::vector<float> dL_aa(res.num_pixels() * C), dL_img(res.num_pixels() * C);
    std::vector<float> dL_uv(res.num_pixels() * 2), dL_cw(nv, 0.0f);
    std::vector<float> grad(cpu_pos.size()), rhs(cpu_pos.size()), lhs(cpu_pos.size()), radii(nv);

    for (int it = 0; it < kIters; ++it)
    {
      ASSERT_TRUE(cpu::rasterize(MeshView{cpu_pos, indices}, mvp, res, cg).has_value());
      ASSERT_TRUE(cpu::interpolate(MeshView{cpu_pos, indices}, mvp, cg, {vtx_attr, C}, ci).has_value());
      ASSERT_TRUE(cpu::antialias(MeshView{cpu_pos, indices}, mvp, cg, ci, ca).has_value());

      cpu::CompositeLossInput lin{};
      lin.resolution = res;
      lin.image_channels = C;
      lin.pred_image = ca.span();
      lin.target_image = tgt_a.span();
      lin.geom = &cg;
      cpu::CompositeLossGradOutput lgout{};
      lgout.dL_d_image = dL_aa;
      auto r_limg = cpu::composite_loss(lin, cfg.loss, lgout);
      ASSERT_TRUE(r_limg.has_value());

      std::fill(grad.begin(), grad.end(), 0.0f);
      std::fill(dL_img.begin(), dL_img.end(), 0.0f);
      std::fill(dL_uv.begin(), dL_uv.end(), 0.0f);
      ASSERT_TRUE(cpu::antialias_backward(MeshView{cpu_pos, indices}, mvp, cg, ci, dL_aa, dL_img, grad).has_value());
      ASSERT_TRUE(cpu::interpolate_backward(MeshView{cpu_pos, indices}, mvp, cg, {vtx_attr, C}, dL_img, {}, dL_uv, dL_cw).has_value());
      RasterizeBackwardInput rbin{};
      rbin.dL_d_uv = dL_uv;
      ASSERT_TRUE(cpu::rasterize_backward(MeshView{cpu_pos, indices}, mvp, cg, rbin, grad).has_value());

      auto l_lap = cpu_lap->forward_backward(cpu_pos, grad, cfg.laplacian);
      auto l_nrm = cpu_norm->forward_backward(cpu_pos, grad, cfg.normal);
      ASSERT_TRUE(l_lap && l_nrm);
      cpu_losses.push_back(*r_limg + *l_lap + *l_nrm);

      const float inv_s = 1.0f / static_cast<float>(cc.substeps);
      for (std::size_t k = 0; k < grad.size(); ++k)
        rhs[k] = grad[k] * inv_s;

      for (uint32_t s_idx = 0; s_idx < cc.substeps; ++s_idx)
      {
        std::span<const float> rad_span{};
        if (cc.radius_mode == ElasticRadiusMode::PerVertex)
        {
          ASSERT_TRUE(cpu::adaptive_vertex_radii(
                          MeshView{cpu_pos, indices}, cfg.elastic_filter.adaptive_scale,
                          radii, cfg.elastic_filter.min_radius)
                          .has_value());
          rad_span = radii;
        }
        if (cc.method == ElasticFilterMethod::BruteForce)
        {
          ASSERT_TRUE(cpu::elastic_filter(cpu_pos, rhs, lhs, cfg.elastic_filter, rad_span).has_value());
        }
        else
        {
          ASSERT_TRUE(cpu_ef_accel.apply(cpu_pos, rhs, lhs, cfg.elastic_filter, rad_span).has_value());
        }
        ASSERT_TRUE(cpu_opt.step(cpu_pos, lhs).has_value());
      }
    }

    // 2. D3D12 Optimizer with update_substeps = cc.substeps
    auto dopt = d3d12::Optimizer::create(ctx, res, C);
    ASSERT_TRUE(dopt.has_value());
    ASSERT_TRUE(dopt->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(dopt->set_scene(MeshView{init_pos, indices}, {vtx_attr, C}, mvp).has_value());
    ASSERT_TRUE(dopt->set_target_image(tgt_a.span()).has_value());

    d3d12::RunOptions ropts{};
    ropts.record_loss_history = true;
    ropts.measure_stage_timings = true;
    auto rr = dopt->run(kIters, ropts);
    ASSERT_TRUE(rr.has_value()) << rr.error().message;

    auto step_cnt = dopt->read_step_count();
    ASSERT_TRUE(step_cnt.has_value());
    EXPECT_EQ(*step_cnt, static_cast<uint64_t>(kIters) * cc.substeps);
    EXPECT_EQ(*step_cnt, cpu_opt.step_count());

    ASSERT_EQ(rr->loss_history.size(), cpu_losses.size());
    for (int it = 0; it < kIters; ++it)
      EXPECT_NEAR(rr->loss_history[static_cast<std::size_t>(it)], cpu_losses[static_cast<std::size_t>(it)], 2e-3f);

    std::vector<float> gpu_pos(init_pos.size());
    ASSERT_TRUE(dopt->read_positions(gpu_pos).has_value());
    for (std::size_t k = 0; k < gpu_pos.size(); ++k)
      EXPECT_NEAR(gpu_pos[k], cpu_pos[k], 5e-3f);

    // Check stage_timings: filter & update are summed over all S substeps
    bool saw_ef = false, saw_ua = false;
    double sum_totals = 0.0;
    for (const auto &pt : rr->stage_timings)
    {
      sum_totals += pt.total_gpu_ms;
      if (pt.name == "ElasticFilter")
        saw_ef = true;
      if (pt.name == "UniformAdam")
        saw_ua = true;
    }
    EXPECT_TRUE(saw_ef);
    EXPECT_TRUE(saw_ua);
    EXPECT_NEAR(sum_totals, rr->total_gpu_ms, 1e-6);
  }
}

TEST(ProgressAndGpuPipelineTest, UpdateSubstepsCallbacksAndCoordinateDrift)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  constexpr uint32_t kS = 3u;
  constexpr int kIters = 2;

  auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
  ASSERT_TRUE(opt.has_value());

  d3d12::OptimizerPipelineConfig cfg{};
  cfg.optimizer_kind = OptimizerKind::Adam;
  cfg.adam = AdamOptions{0.15f, 0.9f, 0.999f, 1e-8f};
  cfg.update_substeps = kS;
  ASSERT_TRUE(opt->set_pipeline_config(cfg).has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{s.init_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(s.tgt_img).has_value());

  std::vector<std::pair<int, uint32_t>> post_calls;
  std::vector<std::pair<int, uint32_t>> filter_calls;
  std::vector<std::pair<int, uint32_t>> update_calls;
  const std::size_t nv = 4;
  auto d_filt_out = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
  auto d_m = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
  auto d_v = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
  auto d_sub0_filt = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
  auto d_sub1_filt = d3d12::DeviceBuffer::create(ctx, nv * 3 * sizeof(float));
  ASSERT_TRUE(d_filt_out && d_m && d_v && d_sub0_filt && d_sub1_filt);

  ElasticFilterOptions ef_opts{};
  ef_opts.enabled = true;
  ef_opts.method = ElasticFilterMethod::BruteForce;
  ef_opts.fixed_radius = 0.08f;

  opt->set_gpu_stage_callback(d3d12::GpuStageSlot::PostBackward, [&](d3d12::Context &, d3d12::OptimizerGpuBuffers &b, int it) -> Result<void>
  {
    EXPECT_EQ(b.substep, 0u);
    EXPECT_EQ(b.num_substeps, kS);
    post_calls.emplace_back(it, b.substep);
    return {};
  });
  opt->set_gpu_stage_callback(d3d12::GpuStageSlot::GradientFilter, [&](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int it) -> Result<void>
  {
    EXPECT_EQ(b.num_substeps, kS);
    filter_calls.emplace_back(it, b.substep);
    if (auto ok = d3d12::elastic_filter_gpu(c, b.num_vertices, *b.positions, b.num_vertices, *b.positions, *b.position_gradients, *d_filt_out, ef_opts); !ok)
      return ok;
    if (it == 0 && b.substep == 0u)
      return d3d12::elastic_filter_gpu(c, b.num_vertices, *b.positions, b.num_vertices, *b.positions, *b.position_gradients, *d_sub0_filt, ef_opts);
    if (it == 0 && b.substep == 1u)
      return d3d12::elastic_filter_gpu(c, b.num_vertices, *b.positions, b.num_vertices, *b.positions, *b.position_gradients, *d_sub1_filt, ef_opts);
    return {};
  });
  uint64_t custom_step = 0;
  opt->set_gpu_stage_callback(d3d12::GpuStageSlot::ParameterUpdate, [&](d3d12::Context &c, d3d12::OptimizerGpuBuffers &b, int it) -> Result<void>
  {
    EXPECT_EQ(b.num_substeps, kS);
    update_calls.emplace_back(it, b.substep);
    ++custom_step;
    return d3d12::adam_step_gpu(c, *b.positions, *d_filt_out, *d_m, *d_v, b.num_vertices * 3ULL, custom_step, cfg.adam, -1.0f, true);
  });

  d3d12::RunOptions ropts{};
  ropts.record_loss_history = true;
  auto rr = opt->run(kIters, ropts);
  ASSERT_TRUE(rr.has_value()) << rr.error().message;

  const std::vector<std::pair<int, uint32_t>> expected_post{{0, 0u}, {1, 0u}};
  const std::vector<std::pair<int, uint32_t>> expected_sub{{0, 0u}, {0, 1u}, {0, 2u}, {1, 0u}, {1, 1u}, {1, 2u}};
  EXPECT_EQ(post_calls, expected_post);
  EXPECT_EQ(filter_calls, expected_sub);
  EXPECT_EQ(update_calls, expected_sub);

  // Confirm positions changed and 2nd filter evaluated at updated coords differs from initial coords
  std::vector<float> p_end(12), f0(12), f1(12);
  ASSERT_TRUE(opt->read_positions(p_end).has_value());
  ASSERT_TRUE(d_sub0_filt->download(ctx, std::span<float>(f0)).has_value());
  ASSERT_TRUE(d_sub1_filt->download(ctx, std::span<float>(f1)).has_value());

  float max_pos_diff = 0.0f;
  float max_filt_diff = 0.0f;
  for (std::size_t i = 0; i < 12; ++i)
  {
    max_pos_diff = std::max(max_pos_diff, std::fabs(p_end[i] - s.init_pos[i]));
    max_filt_diff = std::max(max_filt_diff, std::fabs(f1[i] - f0[i]));
  }
  EXPECT_GT(max_pos_diff, 1e-2f);
  EXPECT_GT(max_filt_diff, 1e-4f);
}

TEST(ProgressAndGpuPipelineTest, ZeroToOneTargetDepthAndBackgroundConvention)
{
  const QuadScene s = make_quad_scene();
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  for (float bg : {1.0f, 2.5f})
  {
    RasterizeOptions ropts{};
    ropts.depth_mapping = DepthMapping::ZeroToOne;
    ropts.background_depth = bg;

    GeometryBuffer tgt_g;
    ScalarBuffer<float> tgt_dep;
    ASSERT_TRUE(cpu::rasterize(MeshView{s.tgt_pos, s.indices}, s.mvp, s.res, tgt_g, ropts).has_value());
    ASSERT_TRUE(cpu::extract_depth(tgt_g, tgt_dep).has_value());

    // Verify extracted background pixels match effective_background_depth() and foreground is in [0, 1]
    bool saw_fg = false, saw_bg = false;
    for (std::size_t i = 0; i < s.res.num_pixels(); ++i)
    {
      if (tgt_g.pixels[i].tri_id == 0u)
      {
        saw_bg = true;
        EXPECT_FLOAT_EQ(tgt_dep.data[i], bg);
      }
      else
      {
        saw_fg = true;
        EXPECT_GE(tgt_dep.data[i], 0.0f);
        EXPECT_LE(tgt_dep.data[i], 1.0f);
      }
    }
    EXPECT_TRUE(saw_fg && saw_bg);

    auto opt = d3d12::Optimizer::create(ctx, s.res, s.channels);
    ASSERT_TRUE(opt.has_value());
    d3d12::OptimizerPipelineConfig cfg{};
    cfg.loss.image.enabled = false;
    cfg.loss.image.weight = 0.0f;
    cfg.loss.depth.enabled = true;
    cfg.loss.depth.kind = LossKind::L2;
    cfg.loss.depth.weight = 1.0f;
    cfg.loss.depth.foreground_only = false;
    cfg.adam.lr = 0.02f;
    ASSERT_TRUE(opt->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(opt->set_scene(MeshView{s.tgt_pos, s.indices}, {s.vtx_attr, s.channels}, s.mvp, ropts).has_value());
    ASSERT_TRUE(opt->set_target_depth(tgt_dep.data, 1.0f).has_value());

    auto loss_at_tgt = opt->run(1, 0.0f);
    ASSERT_TRUE(loss_at_tgt.has_value()) << loss_at_tgt.error().message;
    EXPECT_NEAR(*loss_at_tgt, 0.0f, 1e-6f);
  }
}

#endif // BARYGRAD_HAS_D3D12

} // namespace
