#include "barygrad/barygrad.hpp"
#include "../src/d3d12/d3d12_caps_internal.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace
{

using namespace barygrad;

#ifdef BARYGRAD_HAS_D3D12
Mat4 make_perspective_mvp() noexcept
{
  Mat4 m{};
  m[0] = 1.5f;
  m[5] = 1.5f;
  m[10] = 0.5f;
  m[11] = 1.0f;
  m[14] = 0.2f;
  m[15] = 2.0f;
  return m;
}
#endif // BARYGRAD_HAS_D3D12

TEST(InputValidationTest, D3D12OptionalCapabilityEvaluationAndFallbackPolicy)
{
  using barygrad::d3d12::AdapterInfo;
  using barygrad::d3d12::ContextOptions;
  using barygrad::d3d12::detail::RawD3D12FeatureCaps;
  using barygrad::d3d12::detail::apply_adapter_capabilities;
  using barygrad::d3d12::detail::should_use_group_shared_int64_atomics;

  // 1. SM 6.5 even with WaveOps & Int64ShaderOps -> rejected with ShaderModel6_6 diagnostic
  {
    AdapterInfo info{};
    std::string reason;
    RawD3D12FeatureCaps caps{};
    caps.highest_shader_model = 0x65u;
    caps.has_shader_model_6_6 = false;
    caps.has_root_signature_1_1 = true;
    caps.wave_ops = true;
    caps.int64_shader_ops = true;
    caps.atomic_int64_group_shared = true;
    apply_adapter_capabilities(info, caps, &reason);
    EXPECT_FALSE(info.supports_shader_model_6_6);
    EXPECT_FALSE(info.supports_barygrad);
    EXPECT_NE(reason.find("ShaderModel6_6 (highest=0x65)"), std::string::npos);
  }

  // 2. SM 6.6 missing WaveOps -> rejected even though supports_shader_model_6_6 is true
  {
    AdapterInfo info{};
    std::string reason;
    RawD3D12FeatureCaps caps{0x66u, true, true, false, true, true};
    apply_adapter_capabilities(info, caps, &reason);
    EXPECT_TRUE(info.supports_shader_model_6_6);
    EXPECT_FALSE(info.supports_wave_ops);
    EXPECT_TRUE(info.supports_int64_shader_ops);
    EXPECT_FALSE(info.supports_barygrad);
    EXPECT_NE(reason.find("WaveOps"), std::string::npos);
    EXPECT_EQ(reason.find("Int64ShaderOps"), std::string::npos);
  }

  // 3. SM 6.6 missing Int64ShaderOps & RootSignature 1.1 -> rejected with both listed
  {
    AdapterInfo info{};
    std::string reason;
    RawD3D12FeatureCaps caps{0x66u, true, false, true, false, false};
    apply_adapter_capabilities(info, caps, &reason);
    EXPECT_TRUE(info.supports_shader_model_6_6);
    EXPECT_TRUE(info.supports_wave_ops);
    EXPECT_FALSE(info.supports_int64_shader_ops);
    EXPECT_FALSE(info.supports_barygrad);
    EXPECT_NE(reason.find("RootSignature1_1"), std::string::npos);
    EXPECT_NE(reason.find("Int64ShaderOps"), std::string::npos);
  }

  // 4. SM 6.6 + RS 1.1 + WaveOps + Int64ShaderOps, WITHOUT AtomicInt64OnGroupSharedSupported -> accepted via global fallback
  {
    AdapterInfo info{};
    std::string reason = "non-empty";
    RawD3D12FeatureCaps caps{0x66u, true, true, true, true, false};
    apply_adapter_capabilities(info, caps, &reason);
    EXPECT_TRUE(info.supports_shader_model_6_6);
    EXPECT_TRUE(info.supports_wave_ops);
    EXPECT_TRUE(info.supports_int64_shader_ops);
    EXPECT_FALSE(info.supports_atomic_int64_group_shared);
    EXPECT_TRUE(info.supports_barygrad);
    EXPECT_TRUE(reason.empty());
    EXPECT_FALSE(should_use_group_shared_int64_atomics(info, ContextOptions{}));
  }

  // 5. Full capabilities + ContextOptions::disable_group_shared_int64_atomics override
  {
    AdapterInfo info{};
    RawD3D12FeatureCaps caps{0x67u, true, true, true, true, true};
    apply_adapter_capabilities(info, caps, nullptr);
    EXPECT_TRUE(info.supports_barygrad);
    EXPECT_TRUE(info.supports_atomic_int64_group_shared);
    EXPECT_TRUE(should_use_group_shared_int64_atomics(info, ContextOptions{}));

    ContextOptions forced_no_lds{};
    forced_no_lds.disable_group_shared_int64_atomics = true;
    EXPECT_FALSE(should_use_group_shared_int64_atomics(info, forced_no_lds));
  }
}

TEST(InputValidationTest, CpuInvalidInputsRejected)
{
  const std::vector<float> pos = {
      -0.5f, -0.5f, 0.2f,
       0.5f, -0.5f, 0.2f,
       0.0f,  0.5f, 0.2f};
  const std::vector<uint32_t> bad_idx = {0, 1, 5};
  GeometryBuffer geom;

  auto r_idx = cpu::rasterize(MeshView{pos, bad_idx}, identity_mat4(), {32, 32}, geom);
  ASSERT_FALSE(r_idx.has_value());
  EXPECT_EQ(r_idx.error().code, ErrorCode::InvalidArgument);

  const std::vector<float> bad_pos = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<uint32_t> ok_idx = {0, 1, 2};
  auto r_pos = cpu::rasterize(MeshView{bad_pos, ok_idx}, identity_mat4(), {32, 32}, geom);
  ASSERT_FALSE(r_pos.has_value());
  EXPECT_EQ(r_pos.error().code, ErrorCode::InvalidArgument);

  auto r_res0 = cpu::rasterize(MeshView{pos, ok_idx}, identity_mat4(), {0, 32}, geom);
  ASSERT_FALSE(r_res0.has_value());
  EXPECT_EQ(r_res0.error().code, ErrorCode::InvalidArgument);

  auto r_res_ovf = cpu::rasterize(MeshView{pos, ok_idx}, identity_mat4(), {100000, 100000}, geom);
  ASSERT_FALSE(r_res_ovf.has_value());
  EXPECT_EQ(r_res_ovf.error().code, ErrorCode::InvalidArgument);

  RasterizeOptions bad_opts;
  bad_opts.clear_depth = std::numeric_limits<float>::quiet_NaN();
  auto r_nan = cpu::rasterize(MeshView{pos, ok_idx}, identity_mat4(), {32, 32}, geom, bad_opts);
  ASSERT_FALSE(r_nan.has_value());
  EXPECT_EQ(r_nan.error().code, ErrorCode::InvalidArgument);

  RasterizeOptions inverted_depth;
  inverted_depth.min_depth = 0.5f;
  inverted_depth.max_depth = -0.5f;
  auto r_inv = cpu::rasterize(MeshView{pos, ok_idx}, identity_mat4(), {32, 32}, geom, inverted_depth);
  ASSERT_FALSE(r_inv.has_value());
  EXPECT_EQ(r_inv.error().code, ErrorCode::InvalidArgument);

  std::vector<float> params = {1.0f, 2.0f, 3.0f};
  std::vector<float> grads = {0.1f, 0.1f, 0.1f};
  AdamOptions bad_adam;
  bad_adam.beta1 = 1.0f;
  Adam adam(params.size(), bad_adam);
  auto r_adam = adam.step(params, grads);
  ASSERT_FALSE(r_adam.has_value());
  EXPECT_EQ(r_adam.error().code, ErrorCode::InvalidArgument);

  // Regularizer and interpolation validation checks (<512 and >=512 triangles)
  std::vector<float> lap_in(pos.size(), 1.0f);
  std::vector<float> lap_out(pos.size(), 0.0f);
  GraphLaplacianCsr bad_csr_start{3, {1, 2, 2, 2}, {1, 0}};
  auto r_lap_start = cpu::multiply_graph_laplacian(bad_csr_start, lap_in, lap_out);
  ASSERT_FALSE(r_lap_start.has_value());
  EXPECT_EQ(r_lap_start.error().code, ErrorCode::InvalidArgument);

  GraphLaplacianCsr bad_csr_mono{3, {0, 2, 1, 2}, {1, 0}};
  auto r_lap_mono = cpu::multiply_graph_laplacian(bad_csr_mono, lap_in, lap_out);
  ASSERT_FALSE(r_lap_mono.has_value());
  EXPECT_EQ(r_lap_mono.error().code, ErrorCode::InvalidArgument);

  GraphLaplacianCsr bad_csr_oob{3, {0, 1, 1, 1}, {9}};
  auto r_lap_oob = cpu::multiply_graph_laplacian(bad_csr_oob, lap_in, lap_out);
  ASSERT_FALSE(r_lap_oob.has_value());
  EXPECT_EQ(r_lap_oob.error().code, ErrorCode::InvalidArgument);

  std::vector<float> small_normals(3, 0.0f);
  auto r_tn_small = cpu::tri_normals(MeshView{pos, bad_idx}, small_normals);
  ASSERT_FALSE(r_tn_small.has_value());
  EXPECT_EQ(r_tn_small.error().code, ErrorCode::InvalidArgument);

  std::vector<float> small_gn(3, 1.0f), small_gp(pos.size(), 0.0f);
  auto r_tnb_small = cpu::tri_normals_backward(MeshView{pos, bad_idx}, small_gn, small_gp);
  ASSERT_FALSE(r_tnb_small.has_value());
  EXPECT_EQ(r_tnb_small.error().code, ErrorCode::InvalidArgument);

  std::vector<uint32_t> large_bad_idx(600u * 3u, 0u);
  for (std::size_t t = 0; t < 600u; ++t)
  {
    large_bad_idx[3u * t + 0u] = 0u;
    large_bad_idx[3u * t + 1u] = 1u;
    large_bad_idx[3u * t + 2u] = (t == 599u) ? 999u : 2u;
  }
  std::vector<float> large_normals(600u * 3u, 0.0f);
  auto r_tn_large = cpu::tri_normals(MeshView{pos, large_bad_idx}, large_normals);
  ASSERT_FALSE(r_tn_large.has_value());
  EXPECT_EQ(r_tn_large.error().code, ErrorCode::InvalidArgument);

  std::vector<float> large_gn(600u * 3u, 1.0f), large_gp(pos.size(), 0.0f);
  auto r_tnb_large = cpu::tri_normals_backward(MeshView{pos, large_bad_idx}, large_gn, large_gp);
  ASSERT_FALSE(r_tnb_large.has_value());
  EXPECT_EQ(r_tnb_large.error().code, ErrorCode::InvalidArgument);

  GeometryBuffer ok_geom;
  ASSERT_TRUE(cpu::rasterize(MeshView{pos, ok_idx}, identity_mat4(), {16, 16}, ok_geom).has_value());
  std::vector<float> attr9(9, 1.0f);
  ImageBuffer bad_img;
  auto r_interp_bad = cpu::interpolate(MeshView{pos, bad_idx}, identity_mat4(), ok_geom, {attr9, 3}, bad_img);
  ASSERT_FALSE(r_interp_bad.has_value());
  EXPECT_EQ(r_interp_bad.error().code, ErrorCode::InvalidArgument);
}

#ifdef BARYGRAD_HAS_D3D12

TEST(D3D12DeviceAndSafetyTest, InvalidInputsRejectedSafely)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> pos = {
      -0.5f, -0.5f, 0.2f,
       0.5f, -0.5f, 0.2f,
       0.0f,  0.5f, 0.2f};
  const std::vector<uint32_t> bad_idx = {0, 1, 42};
  const std::vector<uint32_t> ok_idx = {0, 1, 2};
  GeometryBuffer geom;

  auto r_idx = d3d12::rasterize(ctx, MeshView{pos, bad_idx}, identity_mat4(), {16, 16}, geom);
  ASSERT_FALSE(r_idx.has_value());
  EXPECT_EQ(r_idx.error().code, ErrorCode::InvalidArgument);

  RasterizeOptions bad_opts;
  bad_opts.edge_epsilon = -0.01f;
  auto r_eps = d3d12::rasterize(ctx, MeshView{pos, ok_idx}, identity_mat4(), {16, 16}, geom, bad_opts);
  ASSERT_FALSE(r_eps.has_value());
  EXPECT_EQ(r_eps.error().code, ErrorCode::InvalidArgument);

  ASSERT_TRUE(ctx.begin_batch().has_value());
  EXPECT_TRUE(ctx.is_recording_batch());
  auto r_host_in_batch = d3d12::rasterize(ctx, MeshView{pos, ok_idx}, identity_mat4(), {16, 16}, geom);
  ASSERT_FALSE(r_host_in_batch.has_value());
  EXPECT_EQ(r_host_in_batch.error().code, ErrorCode::InvalidArgument);
  ctx.abort_batch();
  EXPECT_FALSE(ctx.is_recording_batch());
}

TEST(D3D12DeviceAndSafetyTest, AdapterEnumAndSelection)
{
  auto adapters_res = d3d12::enumerate_adapters();
  ASSERT_TRUE(adapters_res.has_value()) << adapters_res.error().message;
  const auto &adapters = *adapters_res;
  ASSERT_FALSE(adapters.empty());

  const d3d12::AdapterInfo *sm66_adapter = nullptr;
  for (const auto &a : adapters)
  {
    if (a.is_software)
      EXPECT_FALSE(a.driver_version.has_value());
    else
      EXPECT_TRUE(a.driver_version.has_value());
    if (a.supports_barygrad)
    {
      EXPECT_TRUE(a.supports_shader_model_6_6);
      EXPECT_TRUE(a.supports_wave_ops);
      EXPECT_TRUE(a.supports_int64_shader_ops);
      if (sm66_adapter == nullptr)
        sm66_adapter = &a;
    }
  }
  ASSERT_NE(sm66_adapter, nullptr);

  // ForceWarp must select WARP, satisfy all required caps, and report driver_version as std::nullopt
  d3d12::ContextOptions warp_opts{};
  warp_opts.preference = d3d12::AdapterPreference::ForceWarp;
  auto warp_ctx = d3d12::Context::create(warp_opts);
  ASSERT_TRUE(warp_ctx.has_value()) << warp_ctx.error().message;
  EXPECT_TRUE(warp_ctx->is_warp());
  EXPECT_TRUE(warp_ctx->adapter_info().is_software);
  EXPECT_TRUE(warp_ctx->adapter_info().supports_barygrad);
  EXPECT_TRUE(warp_ctx->adapter_info().supports_wave_ops);
  EXPECT_TRUE(warp_ctx->adapter_info().supports_int64_shader_ops);
  EXPECT_FALSE(warp_ctx->adapter_info().driver_version.has_value());

  // disable_group_shared_int64_atomics must force global-atomic fallback PSO cleanly
  d3d12::ContextOptions no_lds_opts{};
  no_lds_opts.disable_group_shared_int64_atomics = true;
  auto no_lds_ctx = d3d12::Context::create(no_lds_opts);
  ASSERT_TRUE(no_lds_ctx.has_value()) << no_lds_ctx.error().message;
  EXPECT_FALSE(no_lds_ctx->uses_group_shared_int64_atomics());

  // Conflict: ForceWarp + Forbid must fail
  d3d12::ContextOptions bad_warp_opts{};
  bad_warp_opts.preference = d3d12::AdapterPreference::ForceWarp;
  bad_warp_opts.warp_fallback = d3d12::WarpFallbackPolicy::Forbid;
  auto bad_warp_ctx = d3d12::Context::create(bad_warp_opts);
  ASSERT_FALSE(bad_warp_ctx.has_value());
  EXPECT_EQ(bad_warp_ctx.error().code, ErrorCode::InvalidArgument);

  // ByIndex must match adapter_info
  d3d12::ContextOptions by_idx{};
  by_idx.preference = d3d12::AdapterPreference::ByIndex;
  by_idx.adapter_index = sm66_adapter->index;
  auto idx_ctx = d3d12::Context::create(by_idx);
  ASSERT_TRUE(idx_ctx.has_value()) << idx_ctx.error().message;
  EXPECT_EQ(idx_ctx->adapter_info().luid, sm66_adapter->luid);
  EXPECT_EQ(idx_ctx->adapter_info().name, sm66_adapter->name);
  EXPECT_EQ(idx_ctx->adapter_info().driver_version, sm66_adapter->driver_version);
  if (!idx_ctx->is_warp())
  {
    ASSERT_TRUE(idx_ctx->adapter_info().driver_version.has_value());
    const auto &dv = *idx_ctx->adapter_info().driver_version;
    EXPECT_TRUE(dv[0] != 0 || dv[1] != 0 || dv[2] != 0 || dv[3] != 0);
  }

  // ByLuid must match adapter_info
  d3d12::ContextOptions by_luid{};
  by_luid.preference = d3d12::AdapterPreference::ByLuid;
  by_luid.adapter_luid = sm66_adapter->luid;
  auto luid_ctx = d3d12::Context::create(by_luid);
  ASSERT_TRUE(luid_ctx.has_value()) << luid_ctx.error().message;
  EXPECT_EQ(luid_ctx->adapter_info().luid, sm66_adapter->luid);

  // Out-of-range index must fail without falling back to WARP
  d3d12::ContextOptions oob{};
  oob.preference = d3d12::AdapterPreference::ByIndex;
  oob.adapter_index = 9999;
  auto oob_ctx = d3d12::Context::create(oob);
  ASSERT_FALSE(oob_ctx.has_value());
  EXPECT_EQ(oob_ctx.error().code, ErrorCode::InvalidArgument);
}

TEST(D3D12DeviceAndSafetyTest, LargeDispatchExceeding65535Groups)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  // 18M elements > 65535 * 256 (16,776,960) forces grid-stride wrap across >65535 threadgroups
  auto test_count = [&](std::size_t n_floats)
  {
    const std::size_t bytes = n_floats * sizeof(float);
    auto d_params = d3d12::DeviceBuffer::create(ctx, bytes);
    auto d_grads = d3d12::DeviceBuffer::create(ctx, bytes);
    auto d_m = d3d12::DeviceBuffer::create(ctx, bytes);
    auto d_v = d3d12::DeviceBuffer::create(ctx, bytes);
    ASSERT_TRUE(d_params.has_value()) << d_params.error().message;
    ASSERT_TRUE(d_grads.has_value()) << d_grads.error().message;
    ASSERT_TRUE(d_m.has_value()) << d_m.error().message;
    ASSERT_TRUE(d_v.has_value()) << d_v.error().message;

    uint32_t one_u32 = 0;
    uint32_t grad_u32 = 0;
    const float one_f = 1.0f;
    const float grad_f = 0.5f;
    std::memcpy(&one_u32, &one_f, sizeof(float));
    std::memcpy(&grad_u32, &grad_f, sizeof(float));

    ASSERT_TRUE(d_params->fill_u32(ctx, one_u32).has_value());
    ASSERT_TRUE(d_grads->fill_u32(ctx, grad_u32).has_value());

    AdamOptions opts{};
    opts.lr = 0.1f;
    auto step_res = d3d12::adam_step_gpu(ctx, *d_params, *d_grads, *d_m, *d_v, n_floats, 1, opts, -1.0f, true);
    ASSERT_TRUE(step_res.has_value()) << step_res.error().message;

    std::vector<float> h_params(n_floats);
    std::vector<float> h_grads(n_floats);
    ASSERT_TRUE(d_params->download(ctx, std::span<float>(h_params)).has_value());
    ASSERT_TRUE(d_grads->download(ctx, std::span<float>(h_grads)).has_value());

    // Step 1 Adam with uniform constant gradient g != 0 moves param by -lr * sign(g) = 1.0 - 0.1 = 0.9
    EXPECT_NEAR(h_params[0], 0.9f, 1e-4f);
    EXPECT_NEAR(h_params[16776959], 0.9f, 1e-4f);
    EXPECT_NEAR(h_params[16776960], 0.9f, 1e-4f);
    EXPECT_NEAR(h_params[n_floats - 1], 0.9f, 1e-4f);
    EXPECT_EQ(h_grads[0], 0.0f);
    EXPECT_EQ(h_grads[16776960], 0.0f);
    EXPECT_EQ(h_grads[n_floats - 1], 0.0f);
  };

  test_count(18'000'000ULL);

  // Also test 10M vertices (30M floats = 120MB per buffer) on hardware GPU with sufficient VRAM
  if (!ctx.is_warp() && ctx.adapter_info().dedicated_video_memory_bytes >= 2ULL * 1024ULL * 1024ULL * 1024ULL)
  {
    test_count(30'000'000ULL);
  }
}

TEST(D3D12DeviceAndSafetyTest, TdrChunkingProducesIdenticalResults)
{
  auto ctx_default_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_default_res.has_value()) << ctx_default_res.error().message;

  d3d12::ContextOptions chunk_opts{};
  chunk_opts.max_iterations_per_submit = 2;
  if (ctx_default_res->is_warp())
    chunk_opts.preference = d3d12::AdapterPreference::ForceWarp;
  auto ctx_chunk_res = d3d12::Context::create(chunk_opts);
  ASSERT_TRUE(ctx_chunk_res.has_value()) << ctx_chunk_res.error().message;

  const std::vector<float> tgt_pos = {
      -0.55f, -0.45f, 0.2f,
       0.60f, -0.35f, 0.3f,
       0.05f,  0.65f, 0.25f};
  const std::vector<float> init_pos = {
      -0.42f, -0.40f, 0.2f,
       0.55f, -0.30f, 0.3f,
       0.10f,  0.55f, 0.25f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> col = {
      1.0f, 0.2f, 0.1f,
      0.1f, 0.9f, 0.2f,
      0.2f, 0.3f, 0.95f};
  const Mat4 mvp = make_perspective_mvp();
  constexpr Resolution res{32, 32};

  GeometryBuffer t_geom;
  ImageBuffer t_img, t_aa;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, idx}, mvp, res, t_geom).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{tgt_pos, idx}, mvp, t_geom, {col, 3}, t_img).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{tgt_pos, idx}, mvp, t_geom, t_img, t_aa).has_value());

  auto opt_a = d3d12::Optimizer::create(*ctx_default_res, res, 3);
  auto opt_b = d3d12::Optimizer::create(*ctx_chunk_res, res, 3);
  ASSERT_TRUE(opt_a.has_value());
  ASSERT_TRUE(opt_b.has_value());

  ASSERT_TRUE(opt_a->set_scene(MeshView{init_pos, idx}, {col, 3}, mvp).has_value());
  ASSERT_TRUE(opt_b->set_scene(MeshView{init_pos, idx}, {col, 3}, mvp).has_value());
  ASSERT_TRUE(opt_a->set_target_image(t_aa.span()).has_value());
  ASSERT_TRUE(opt_b->set_target_image(t_aa.span()).has_value());

  auto loss_a = opt_a->run(7, 0.02f);
  auto loss_b = opt_b->run(7, 0.02f);
  ASSERT_TRUE(loss_a.has_value());
  ASSERT_TRUE(loss_b.has_value());
  EXPECT_NEAR(*loss_a, *loss_b, 1e-6f);

  std::vector<float> out_a(init_pos.size()), out_b(init_pos.size());
  ASSERT_TRUE(opt_a->read_positions(out_a).has_value());
  ASSERT_TRUE(opt_b->read_positions(out_b).has_value());
  for (std::size_t i = 0; i < out_a.size(); ++i)
    EXPECT_NEAR(out_a[i], out_b[i], 1e-6f);

  auto timings = opt_b->profile(5, 0.02f);
  ASSERT_TRUE(timings.has_value());
  EXPECT_EQ(timings->size(), 6u);
}

TEST(D3D12DeviceAndSafetyTest, BatchGpuResidentLoopParityVsOptimizerAndTextureParity)
{
  auto ctx_res = d3d12::Context::create();
  ASSERT_TRUE(ctx_res.has_value()) << ctx_res.error().message;
  auto &ctx = *ctx_res;

  const std::vector<float> tgt_pos = {
      -0.55f, -0.45f, 0.3f,
       0.60f, -0.35f, 0.5f,
       0.05f,  0.65f, 0.4f};
  const std::vector<float> init_pos = {
      -0.42f, -0.38f, 0.35f,
       0.52f, -0.25f, 0.55f,
       0.12f,  0.52f, 0.45f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  const std::vector<float> col = {
      1.0f, 0.2f, 0.1f,
      0.1f, 0.9f, 0.2f,
      0.2f, 0.3f, 0.95f};
  const Mat4 mvp = make_perspective_mvp();
  constexpr Resolution res{32, 32};
  constexpr int C = 3;
  constexpr int kIters = 5;
  constexpr float kLr = 0.02f;
  constexpr float kDepthWeight = 0.25f;

  GeometryBuffer t_geom;
  ImageBuffer t_img, t_aa;
  ScalarBuffer<float> t_depth;
  ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, idx}, mvp, res, t_geom).has_value());
  ASSERT_TRUE(cpu::extract_depth(t_geom, t_depth).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{tgt_pos, idx}, mvp, t_geom, {col, C}, t_img).has_value());
  ASSERT_TRUE(cpu::antialias(MeshView{tgt_pos, idx}, mvp, t_geom, t_img, t_aa).has_value());

  // Reference: d3d12::Optimizer with depth_weight
  auto opt = d3d12::Optimizer::create(ctx, res, C);
  ASSERT_TRUE(opt.has_value());
  ASSERT_TRUE(opt->set_scene(MeshView{init_pos, idx}, {col, C}, mvp).has_value());
  ASSERT_TRUE(opt->set_target_image(t_aa.span()).has_value());
  ASSERT_TRUE(opt->set_target_depth(t_depth.span(), kDepthWeight).has_value());
  auto ref_loss = opt->run(kIters, kLr);
  ASSERT_TRUE(ref_loss.has_value());
  std::vector<float> ref_pos(init_pos.size());
  ASSERT_TRUE(opt->read_positions(ref_pos).has_value());

  // GPU-resident batch loop
  const std::size_t n_pix = res.num_pixels();
  const std::size_t img_bytes = n_pix * C * sizeof(float);
  auto d_pos = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(init_pos));
  auto d_idx = *d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(idx));
  auto d_attr = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(col));
  auto d_tgt_img = *d3d12::DeviceBuffer::from_span(ctx, t_aa.span());
  auto d_tgt_depth = *d3d12::DeviceBuffer::from_span(ctx, t_depth.span());

  auto d_geom = *d3d12::DeviceBuffer::create(ctx, n_pix * sizeof(GeometryPixel));
  auto d_depth_id = *d3d12::DeviceBuffer::create(ctx, n_pix * sizeof(uint64_t));
  auto d_img = *d3d12::DeviceBuffer::create(ctx, img_bytes);
  auto d_aa = *d3d12::DeviceBuffer::create(ctx, img_bytes);
  auto d_dL_d_aa = *d3d12::DeviceBuffer::create(ctx, img_bytes);
  auto d_dL_d_img = *d3d12::DeviceBuffer::create(ctx, img_bytes);
  auto d_dL_d_depth = *d3d12::DeviceBuffer::create(ctx, n_pix * sizeof(float));
  auto d_dL_d_uv = *d3d12::DeviceBuffer::create(ctx, n_pix * 2ULL * sizeof(float));
  auto d_dL_d_w = *d3d12::DeviceBuffer::create(ctx, 3ULL * sizeof(float));
  auto d_dL_d_pos = *d3d12::DeviceBuffer::create(ctx, init_pos.size() * sizeof(float));
  auto d_m = *d3d12::DeviceBuffer::create(ctx, init_pos.size() * sizeof(float));
  auto d_v = *d3d12::DeviceBuffer::create(ctx, init_pos.size() * sizeof(float));
  auto d_loss = *d3d12::DeviceBuffer::create(ctx, sizeof(float));

  d3d12::GpuMeshView gmesh{&d_pos, &d_idx, 3, 1};
  d3d12::GpuRasterizeBackwardInput rbwd_in{&d_dL_d_uv, &d_dL_d_depth, nullptr};
  AdamOptions adam_opts{};
  adam_opts.lr = kLr;

  ASSERT_TRUE(ctx.begin_batch().has_value());
  for (int it = 0; it < kIters; ++it)
  {
    ASSERT_TRUE(d3d12::rasterize_gpu(ctx, gmesh, mvp, res, d_geom, &d_depth_id).has_value());
    ASSERT_TRUE(d3d12::interpolate_gpu(ctx, gmesh, mvp, res, d_geom, d_attr, C, d_img, 0.0f).has_value());
    ASSERT_TRUE(d3d12::antialias_gpu(ctx, gmesh, mvp, res, d_geom, d_img, C, d_aa).has_value());
    ASSERT_TRUE(d3d12::loss_mse_gpu(
        ctx, res, C, d_aa, d_tgt_img, d_dL_d_aa,
        &d_geom, &d_tgt_depth, kDepthWeight, &d_dL_d_depth,
        (it + 1 == kIters) ? &d_loss : nullptr).has_value());
    ASSERT_TRUE(d3d12::antialias_backward_gpu(ctx, gmesh, mvp, res, d_geom, d_img, C, d_dL_d_aa, d_dL_d_img, d_dL_d_pos).has_value());
    ASSERT_TRUE(d3d12::interpolate_backward_gpu(ctx, gmesh, mvp, res, d_geom, d_attr, C, d_dL_d_img, nullptr, d_dL_d_uv, &d_dL_d_w).has_value());
    ASSERT_TRUE(d3d12::rasterize_backward_gpu(ctx, gmesh, mvp, res, d_geom, rbwd_in, d_dL_d_pos).has_value());
    ASSERT_TRUE(d3d12::adam_step_gpu(ctx, d_pos, d_dL_d_pos, d_m, d_v, init_pos.size(), static_cast<uint64_t>(it + 1), adam_opts, kLr, true).has_value());
  }
  ASSERT_TRUE(ctx.submit_batch().has_value());

  std::vector<float> gpu_pos(init_pos.size());
  float gpu_loss = 0.0f;
  ASSERT_TRUE(d_pos.download(ctx, std::span<float>(gpu_pos)).has_value());
  ASSERT_TRUE(d_loss.download(ctx, std::span<float>(&gpu_loss, 1)).has_value());

  EXPECT_NEAR(gpu_loss, *ref_loss, 1e-4f);
  for (std::size_t i = 0; i < gpu_pos.size(); ++i)
    EXPECT_NEAR(gpu_pos[i], ref_pos[i], 1e-4f);

  // Also test perspective clip_w backward via interpolate_backward_gpu -> rasterize_backward_gpu against CPU
  std::vector<float> clip_w_grad_gpu(3, 0.0f);
  ASSERT_TRUE(d_dL_d_pos.clear_zero(ctx).has_value());
  ASSERT_TRUE(d_dL_d_w.clear_zero(ctx).has_value());
  ASSERT_TRUE(d3d12::rasterize_gpu(ctx, gmesh, mvp, res, d_geom).has_value());
  ASSERT_TRUE(d3d12::interpolate_gpu(ctx, gmesh, mvp, res, d_geom, d_attr, C, d_img, 0.0f).has_value());
  ASSERT_TRUE(d3d12::loss_mse_gpu(ctx, res, C, d_img, d_tgt_img, d_dL_d_img).has_value());
  ASSERT_TRUE(d3d12::interpolate_backward_gpu(ctx, gmesh, mvp, res, d_geom, d_attr, C, d_dL_d_img, nullptr, d_dL_d_uv, &d_dL_d_w).has_value());
  d3d12::GpuRasterizeBackwardInput rbwd_with_w{&d_dL_d_uv, nullptr, &d_dL_d_w};
  ASSERT_TRUE(d3d12::rasterize_backward_gpu(ctx, gmesh, mvp, res, d_geom, rbwd_with_w, d_dL_d_pos).has_value());
  std::vector<float> grad_pos_gpu(9, 0.0f);
  ASSERT_TRUE(d_dL_d_pos.download(ctx, std::span<float>(grad_pos_gpu)).has_value());

  std::vector<float> cur_pos = gpu_pos;
  GeometryBuffer cpu_geom;
  ImageBuffer cpu_img;
  ASSERT_TRUE(cpu::rasterize(MeshView{cur_pos, idx}, mvp, res, cpu_geom).has_value());
  ASSERT_TRUE(cpu::interpolate(MeshView{cur_pos, idx}, mvp, cpu_geom, {col, C}, cpu_img).has_value());
  std::vector<float> cpu_gimg(n_pix * C, 0.0f);
  const float inv_n = 1.0f / static_cast<float>(n_pix);
  for (std::size_t i = 0; i < cpu_gimg.size(); ++i)
    cpu_gimg[i] = 2.0f * (cpu_img.data[i] - t_aa.data[i]) * inv_n;
  std::vector<float> cpu_guv(n_pix * 2, 0.0f), cpu_gw(3, 0.0f), cpu_gpos(9, 0.0f);
  ASSERT_TRUE(cpu::interpolate_backward(
      MeshView{cur_pos, idx}, mvp, cpu_geom, {col, C}, cpu_gimg, {}, cpu_guv, cpu_gw).has_value());
  ASSERT_TRUE(cpu::rasterize_backward(
      MeshView{cur_pos, idx}, mvp, cpu_geom, {cpu_guv, {}, cpu_gw}, cpu_gpos).has_value());
  for (std::size_t i = 0; i < 9; ++i)
    EXPECT_NEAR(grad_pos_gpu[i], cpu_gpos[i], 1e-4f);

  // Texture GPU parity
  constexpr Resolution tex_res{4, 4};
  std::vector<float> tex_data(4 * 4 * 3);
  for (std::size_t i = 0; i < tex_data.size(); ++i)
    tex_data[i] = static_cast<float>((i % 7) + 1) * 0.1f;
  std::vector<float> uv_data(n_pix * 2);
  for (std::size_t i = 0; i < n_pix; ++i)
  {
    uv_data[2 * i + 0] = static_cast<float>(i % 32) / 31.0f;
    uv_data[2 * i + 1] = static_cast<float>(i / 32) / 31.0f;
  }
  ImageBuffer cpu_uv{res, 2, uv_data};
  ImageBuffer cpu_tex_out;
  TextureOptions topts{};
  ASSERT_TRUE(cpu::texture({tex_data, tex_res, 3}, cpu_uv, cpu_geom, cpu_tex_out, topts).has_value());

  std::vector<float> cpu_gtex(tex_data.size(), 0.0f), cpu_gtuv(uv_data.size(), 0.0f);
  ASSERT_TRUE(cpu::texture_backward(
      {tex_data, tex_res, 3}, cpu_uv, cpu_geom, cpu_gimg,
      {cpu_gtex, tex_res, 3}, cpu_gtuv, topts).has_value());

  auto d_tex = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(tex_data));
  auto d_uv = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(uv_data));
  auto d_tex_out = *d3d12::DeviceBuffer::create(ctx, img_bytes);
  auto d_gtex = *d3d12::DeviceBuffer::create(ctx, tex_data.size() * sizeof(float));
  auto d_gtuv = *d3d12::DeviceBuffer::create(ctx, uv_data.size() * sizeof(float));
  auto d_gimg_tex = *d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(cpu_gimg));

  ASSERT_TRUE(d3d12::texture_gpu(ctx, d_tex, tex_res, 3, d_uv, res, d_geom, d_tex_out, topts).has_value());
  ASSERT_TRUE(d3d12::texture_backward_gpu(
      ctx, d_tex, tex_res, 3, d_uv, res, d_geom, d_gimg_tex, &d_gtex, &d_gtuv, topts).has_value());

  std::vector<float> gpu_tex_out(img_bytes / sizeof(float));
  std::vector<float> gpu_gtex(tex_data.size());
  std::vector<float> gpu_gtuv(uv_data.size());
  ASSERT_TRUE(d_tex_out.download(ctx, std::span<float>(gpu_tex_out)).has_value());
  ASSERT_TRUE(d_gtex.download(ctx, std::span<float>(gpu_gtex)).has_value());
  ASSERT_TRUE(d_gtuv.download(ctx, std::span<float>(gpu_gtuv)).has_value());

  for (std::size_t i = 0; i < gpu_tex_out.size(); ++i)
    EXPECT_NEAR(gpu_tex_out[i], cpu_tex_out.data[i], 1e-4f);
  for (std::size_t i = 0; i < gpu_gtex.size(); ++i)
    EXPECT_NEAR(gpu_gtex[i], cpu_gtex[i], 1e-4f);
  for (std::size_t i = 0; i < gpu_gtuv.size(); ++i)
    EXPECT_NEAR(gpu_gtuv[i], cpu_gtuv[i], 1e-4f);
}

#endif // BARYGRAD_HAS_D3D12

} // namespace
