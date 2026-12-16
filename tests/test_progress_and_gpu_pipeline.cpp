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

#endif // BARYGRAD_HAS_D3D12

} // namespace
