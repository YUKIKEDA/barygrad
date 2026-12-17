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

void append_uv_sphere(
    std::vector<float> &positions,
    std::vector<uint32_t> &indices,
    std::array<float, 3> center,
    std::array<float, 3> radii,
    int rings,
    int sectors)
{
  const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
  constexpr float kPi = 3.14159265358979323846f;

  // North pole (ring 0)
  positions.push_back(center[0]);
  positions.push_back(center[1] + radii[1]);
  positions.push_back(center[2]);

  for (int r = 1; r < rings; ++r)
  {
    const float theta = kPi * static_cast<float>(r) / static_cast<float>(rings);
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (int s = 0; s < sectors; ++s)
    {
      const float phi = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sectors);
      positions.push_back(center[0] + radii[0] * st * std::cos(phi));
      positions.push_back(center[1] + radii[1] * ct);
      positions.push_back(center[2] + radii[2] * st * std::sin(phi));
    }
  }

  // South pole
  const uint32_t south = static_cast<uint32_t>(positions.size() / 3);
  positions.push_back(center[0]);
  positions.push_back(center[1] - radii[1]);
  positions.push_back(center[2]);

  // Top cap
  for (int s = 0; s < sectors; ++s)
  {
    const uint32_t a = base + 1u + static_cast<uint32_t>(s);
    const uint32_t b = base + 1u + static_cast<uint32_t>((s + 1) % sectors);
    indices.insert(indices.end(), {base, b, a});
  }
  // Middle bands
  for (int r = 0; r < rings - 2; ++r)
  {
    const uint32_t row0 = base + 1u + static_cast<uint32_t>(r * sectors);
    const uint32_t row1 = base + 1u + static_cast<uint32_t>((r + 1) * sectors);
    for (int s = 0; s < sectors; ++s)
    {
      const int sn = (s + 1) % sectors;
      const uint32_t v00 = row0 + static_cast<uint32_t>(s);
      const uint32_t v01 = row0 + static_cast<uint32_t>(sn);
      const uint32_t v10 = row1 + static_cast<uint32_t>(s);
      const uint32_t v11 = row1 + static_cast<uint32_t>(sn);
      indices.insert(indices.end(), {v00, v01, v11, v00, v11, v10});
    }
  }
  // Bottom cap
  const uint32_t last_row = base + 1u + static_cast<uint32_t>((rings - 2) * sectors);
  for (int s = 0; s < sectors; ++s)
  {
    const uint32_t a = last_row + static_cast<uint32_t>(s);
    const uint32_t b = last_row + static_cast<uint32_t>((s + 1) % sectors);
    indices.insert(indices.end(), {south, a, b});
  }
}

void append_grid_patch(
    std::vector<float> &positions,
    std::vector<uint32_t> &indices,
    std::array<float, 3> origin,
    float scale,
    float z_phase,
    int side)
{
  const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
  for (int j = 0; j < side; ++j)
  {
    for (int i = 0; i < side; ++i)
    {
      const float u = static_cast<float>(i) / static_cast<float>(side - 1) - 0.5f;
      const float v = static_cast<float>(j) / static_cast<float>(side - 1) - 0.5f;
      positions.push_back(origin[0] + scale * u);
      positions.push_back(origin[1] + scale * v);
      positions.push_back(origin[2] + 0.08f * std::sin(3.0f * u + z_phase) * std::cos(2.0f * v));
    }
  }
  for (int j = 0; j + 1 < side; ++j)
  {
    for (int i = 0; i + 1 < side; ++i)
    {
      const uint32_t v00 = base + static_cast<uint32_t>(j * side + i);
      const uint32_t v10 = v00 + 1u;
      const uint32_t v01 = v00 + static_cast<uint32_t>(side);
      const uint32_t v11 = v01 + 1u;
      indices.insert(indices.end(), {v00, v10, v11, v00, v11, v01});
    }
  }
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

[[nodiscard]] Mat4 mul_mat4(const Mat4 &a, const Mat4 &b) noexcept
{
  Mat4 r{};
  for (int c = 0; c < 4; ++c)
    for (int r_idx = 0; r_idx < 4; ++r_idx)
    {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k)
        s += a[k * 4 + r_idx] * b[c * 4 + k];
      r[c * 4 + r_idx] = s;
    }
  return r;
}

[[nodiscard]] Mat4 make_look_at_z_cam(float eye_z) noexcept
{
  return Mat4{
      1.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, -eye_z, 1.0f};
}
#endif // BARYGRAD_HAS_D3D12

TEST(ElasticComponentIsolationTest, ExtractConnectedComponentsDeterministicOrderAndValidation)
{
  std::vector<float> pos;
  std::vector<uint32_t> idx;

  // Comp 0: vertices 0..13 (ringed sphere 1)
  append_uv_sphere(pos, idx, {0.0f, 0.0f, 0.0f}, {0.9f, 0.9f, 0.9f}, 4, 4);
  const uint32_t end0 = static_cast<uint32_t>(pos.size() / 3);
  // Comp 1: isolated degree-0 vertex
  const uint32_t iso_a = static_cast<uint32_t>(pos.size() / 3);
  pos.insert(pos.end(), {2.0f, 0.0f, 0.0f});
  // Comp 2: triangle
  const uint32_t tri_base = static_cast<uint32_t>(pos.size() / 3);
  pos.insert(pos.end(), {
      0.0f, 0.0f, 0.0f,
      0.2f, 0.0f, 0.0f,
      0.0f, 0.2f, 0.0f});
  idx.insert(idx.end(), {tri_base, tri_base + 1u, tri_base + 2u});
  // Comp 3: another isolated vertex
  const uint32_t iso_b = static_cast<uint32_t>(pos.size() / 3);
  pos.insert(pos.end(), {-2.0f, 0.0f, 0.0f});
  // Comp 4: inner sphere
  const uint32_t start4 = static_cast<uint32_t>(pos.size() / 3);
  append_uv_sphere(pos, idx, {0.1f, -0.05f, 0.05f}, {0.25f, 0.25f, 0.25f}, 4, 4);

  const std::size_t nv = pos.size() / 3;
  std::vector<uint32_t> comp_mesh(nv, 99u);
  auto nc_mesh = cpu::extract_connected_components(MeshView{pos, idx}, comp_mesh);
  ASSERT_TRUE(nc_mesh.has_value()) << nc_mesh.error().message;
  EXPECT_EQ(*nc_mesh, 5u);

  for (uint32_t v = 0; v < end0; ++v)
    EXPECT_EQ(comp_mesh[v], 0u);
  EXPECT_EQ(comp_mesh[iso_a], 1u);
  EXPECT_EQ(comp_mesh[tri_base + 0u], 2u);
  EXPECT_EQ(comp_mesh[tri_base + 1u], 2u);
  EXPECT_EQ(comp_mesh[tri_base + 2u], 2u);
  EXPECT_EQ(comp_mesh[iso_b], 3u);
  for (uint32_t v = start4; v < nv; ++v)
    EXPECT_EQ(comp_mesh[v], 4u);

  auto csr = cpu::build_graph_laplacian(nv, idx);
  ASSERT_TRUE(csr.has_value());
  std::vector<uint32_t> comp_csr(nv, 99u);
  auto nc_csr = cpu::extract_connected_components(*csr, comp_csr);
  ASSERT_TRUE(nc_csr.has_value());
  EXPECT_EQ(*nc_csr, *nc_mesh);
  EXPECT_EQ(comp_csr, comp_mesh);

  // DimensionMismatch on wrong length (too short and too long)
  std::vector<uint32_t> bad_short(nv - 1, 0u);
  std::vector<uint32_t> bad_long(nv + 1, 0u);
  auto err_s = cpu::extract_connected_components(MeshView{pos, idx}, bad_short);
  auto err_l = cpu::extract_connected_components(MeshView{pos, idx}, bad_long);
  ASSERT_FALSE(err_s.has_value());
  ASSERT_FALSE(err_l.has_value());
  EXPECT_EQ(err_s.error().code, ErrorCode::DimensionMismatch);
  EXPECT_EQ(err_l.error().code, ErrorCode::DimensionMismatch);
}

TEST(ElasticComponentIsolationTest, ZeroCrossComponentLeakageAllMethodsCpuAndD3D12)
{
  // Build 3 overlapping / concentric 8x8 patches (64 vertices each = 192 total)
  // so LBVH leaves (32 pts) & FMM clusters (64 pts) mix components spatially.
  std::vector<float> pos;
  std::vector<uint32_t> idx;
  append_grid_patch(pos, idx, {0.0f, 0.0f, 0.00f}, 1.0f, 0.0f, 8);
  const std::size_t nv0 = pos.size() / 3;
  append_grid_patch(pos, idx, {0.02f, -0.01f, 0.05f}, 1.0f, 0.7f, 8);
  const std::size_t nv1 = pos.size() / 3 - nv0;
  append_grid_patch(pos, idx, {-0.02f, 0.02f, 0.10f}, 1.0f, 1.5f, 8);
  const std::size_t nv2 = pos.size() / 3 - nv0 - nv1;
  const std::size_t nv = pos.size() / 3;

  std::vector<uint32_t> comp_ids(nv, 0u);
  auto nc = cpu::extract_connected_components(MeshView{pos, idx}, comp_ids);
  ASSERT_TRUE(nc.has_value());
  EXPECT_EQ(*nc, 3u);

  std::vector<float> rhs(nv * 3, 0.0f);
  std::vector<float> radii(nv, 0.25f);
  for (std::size_t i = 0; i < nv; ++i)
  {
    const float f = static_cast<float>(i % 13) * 0.15f - 0.8f;
    rhs[3 * i + 0] = std::sin(0.31f * static_cast<float>(i) + f);
    rhs[3 * i + 1] = std::cos(0.19f * static_cast<float>(i));
    rhs[3 * i + 2] = 0.5f * std::sin(0.47f * static_cast<float>(i));
    radii[i] = 0.18f + 0.04f * static_cast<float>(comp_ids[i]);
  }
  // Give component 0 strictly zero RHS to verify zero leakage into component 0.
  std::fill_n(rhs.data(), nv0 * 3, 0.0f);

  const std::array<ElasticFilterMethod, 3> methods = {
      ElasticFilterMethod::BruteForce,
      ElasticFilterMethod::BarnesHut,
      ElasticFilterMethod::FastMultipole,
  };

  for (ElasticFilterMethod m : methods)
  {
    ElasticFilterOptions opts{};
    opts.nu = 0.25f;
    opts.radius_mode = ElasticRadiusMode::PerVertex;
    opts.method = m;
    opts.theta = 0.45f;
    opts.multipole_order = 2;
    opts.leaf_size = 32;
    opts.isolate_connected_components = true;

    // Ground truth by running each component independently without component_ids.
    ElasticFilterOptions ref_opts = opts;
    ref_opts.isolate_connected_components = false;
    std::vector<float> expected(nv * 3, 0.0f);
    const std::array<std::pair<std::size_t, std::size_t>, 3> ranges = {{
        {0, nv0},
        {nv0, nv1},
        {nv0 + nv1, nv2},
    }};
    for (const auto &[off, cnt] : ranges)
    {
      auto src_s = std::span<const float>(pos.data() + off * 3, cnt * 3);
      auto rhs_s = std::span<const float>(rhs.data() + off * 3, cnt * 3);
      auto rad_s = std::span<const float>(radii.data() + off, cnt);
      auto out_s = std::span<float>(expected.data() + off * 3, cnt * 3);
      ASSERT_TRUE(cpu::elastic_filter(src_s, rhs_s, out_s, ref_opts, rad_s).has_value());
    }
    for (std::size_t i = 0; i < nv0 * 3; ++i)
      EXPECT_FLOAT_EQ(expected[i], 0.0f);

    std::vector<float> got_cpu(nv * 3, 0.0f);
    ASSERT_TRUE(cpu::elastic_filter(pos, rhs, got_cpu, opts, radii, comp_ids).has_value());
    for (std::size_t i = 0; i < nv0 * 3; ++i)
      EXPECT_FLOAT_EQ(got_cpu[i], 0.0f);
    for (std::size_t i = nv0 * 3; i < nv * 3; ++i)
      EXPECT_NEAR(got_cpu[i], expected[i], 2e-3f) << "method=" << static_cast<int>(m) << " i=" << i;

    // Same coordinates passed as explicit query == source, EXCEPT different query component IDs!
    // Swapping query component IDs (0 <-> 1) proves self_queries is NOT falsely taken.
    std::vector<uint32_t> swapped_qry_comp = comp_ids;
    for (std::size_t i = 0; i < nv; ++i)
    {
      if (swapped_qry_comp[i] == 0u)
        swapped_qry_comp[i] = 1u;
      else if (swapped_qry_comp[i] == 1u)
        swapped_qry_comp[i] = 0u;
    }
    std::vector<float> got_swapped(nv * 3, 0.0f);
    ASSERT_TRUE(cpu::elastic_filter(pos, pos, rhs, got_swapped, opts, radii, comp_ids, swapped_qry_comp).has_value());
    // Queries now tagged comp 0 (former comp 1 vertices) receive from zero-RHS comp 0 -> strictly 0!
    for (std::size_t i = nv0 * 3; i < (nv0 + nv1) * 3; ++i)
      EXPECT_FLOAT_EQ(got_swapped[i], 0.0f);
    // Queries now tagged comp 1 (former comp 0 vertices) receive from comp 1 -> non-zero!
    double comp1_norm = 0.0;
    for (std::size_t i = 0; i < nv0 * 3; ++i)
      comp1_norm += static_cast<double>(got_swapped[i]) * static_cast<double>(got_swapped[i]);
    EXPECT_GT(comp1_norm, 1e-3);
  }

  // Validation checks (missing component IDs when isolate=true, mismatched lengths)
  ElasticFilterOptions iso_opts{};
  iso_opts.isolate_connected_components = true;
  std::vector<float> out_err(nv * 3, 0.0f);
  auto e_missing = cpu::elastic_filter(pos, rhs, out_err, iso_opts, radii);
  ASSERT_FALSE(e_missing.has_value());
  EXPECT_EQ(e_missing.error().code, ErrorCode::InvalidArgument);

  std::vector<uint32_t> short_comp(nv - 1, 0u);
  auto e_short = cpu::elastic_filter(pos, rhs, out_err, iso_opts, radii, short_comp);
  ASSERT_FALSE(e_short.has_value());
  EXPECT_EQ(e_short.error().code, ErrorCode::DimensionMismatch);

  std::vector<uint32_t> long_comp(nv + 1, 0u);
  auto e_long = cpu::elastic_filter(pos, rhs, out_err, iso_opts, radii, long_comp);
  ASSERT_FALSE(e_long.has_value());
  EXPECT_EQ(e_long.error().code, ErrorCode::DimensionMismatch);

#ifdef BARYGRAD_HAS_D3D12
  auto ctx = d3d12::Context::create();
  ASSERT_TRUE(ctx.has_value()) << ctx.error().message;
  auto gf = d3d12::GpuElasticFilter::create(*ctx);
  ASSERT_TRUE(gf.has_value()) << gf.error().message;

  for (ElasticFilterMethod m : methods)
  {
    ElasticFilterOptions opts{};
    opts.nu = 0.25f;
    opts.radius_mode = ElasticRadiusMode::PerVertex;
    opts.method = m;
    opts.theta = 0.45f;
    opts.multipole_order = 2;
    opts.leaf_size = 32;
    opts.rebuild_interval = 4;
    opts.isolate_connected_components = true;

    std::vector<float> cpu_ref(nv * 3, 0.0f);
    std::vector<float> gpu_got(nv * 3, 0.0f);
    ASSERT_TRUE(cpu::elastic_filter(pos, rhs, cpu_ref, opts, radii, comp_ids).has_value());
    ASSERT_TRUE(gf->apply(*ctx, pos, rhs, gpu_got, opts, radii, comp_ids).has_value());

    for (std::size_t i = 0; i < nv0 * 3; ++i)
      EXPECT_FLOAT_EQ(gpu_got[i], 0.0f);
    for (std::size_t i = 0; i < nv * 3; ++i)
      EXPECT_NEAR(gpu_got[i], cpu_ref[i], 2e-3f) << "D3D12 method=" << static_cast<int>(m) << " i=" << i;

    // Topology cache invalidation check on rebuild_interval=4 when component grouping changes
    std::vector<uint32_t> merged_comp(nv, 0u);
    std::vector<float> gpu_merged(nv * 3, 0.0f);
    ASSERT_TRUE(gf->apply(*ctx, pos, rhs, gpu_merged, opts, radii, merged_comp).has_value());
    double leak_norm = 0.0;
    for (std::size_t i = 0; i < nv0 * 3; ++i)
      leak_norm += static_cast<double>(gpu_merged[i]) * static_cast<double>(gpu_merged[i]);
    EXPECT_GT(leak_norm, 1e-4);

    // Cross-query with same positions buffer & different query component IDs
    std::vector<uint32_t> swapped_qry_comp = comp_ids;
    for (std::size_t i = 0; i < nv; ++i)
    {
      if (swapped_qry_comp[i] == 0u)
        swapped_qry_comp[i] = 1u;
      else if (swapped_qry_comp[i] == 1u)
        swapped_qry_comp[i] = 0u;
    }
    std::vector<float> gpu_swapped(nv * 3, 0.0f);
    ASSERT_TRUE(d3d12::elastic_filter(*ctx, pos, pos, rhs, gpu_swapped, opts, radii, comp_ids, swapped_qry_comp).has_value());
    for (std::size_t i = nv0 * 3; i < (nv0 + nv1) * 3; ++i)
      EXPECT_FLOAT_EQ(gpu_swapped[i], 0.0f);
    double comp1_norm = 0.0;
    for (std::size_t i = 0; i < nv0 * 3; ++i)
      comp1_norm += static_cast<double>(gpu_swapped[i]) * static_cast<double>(gpu_swapped[i]);
    EXPECT_GT(comp1_norm, 1e-3);
  }
#endif
}

#ifdef BARYGRAD_HAS_D3D12
TEST(ElasticComponentIsolationTest, ConcentricShellCavityConvergenceWithZeroOuterDrift)
{
  auto ctx = d3d12::Context::create();
  ASSERT_TRUE(ctx.has_value()) << ctx.error().message;

  // Component 0: Large outer shell placed just outside the image frustum (x_min = 1.35 > 0.87)
  // so its direct rendering gradient is strictly 0 while adaptive PerVertex radii bridge to the cavity.
  std::vector<float> init_pos;
  std::vector<uint32_t> idx;
  append_uv_sphere(init_pos, idx, {2.2f, 0.0f, 0.0f}, {0.85f, 0.85f, 0.85f}, 5, 8);
  const std::size_t outer_nv = init_pos.size() / 3;
  // Component 1: Visible inner surface patch inside view frustum
  append_grid_patch(init_pos, idx, {0.0f, 0.0f, 0.0f}, 0.55f, 0.4f, 6);
  const std::size_t total_nv = init_pos.size() / 3;
  const std::size_t inner_nv = total_nv - outer_nv;

  // Target shape shifts inner patch in XY/Z while keeping outer shell identical.
  std::vector<float> tgt_pos = init_pos;
  for (std::size_t i = outer_nv; i < total_nv; ++i)
  {
    tgt_pos[3 * i + 0] = 1.18f * init_pos[3 * i + 0] + 0.05f;
    tgt_pos[3 * i + 1] = 1.15f * init_pos[3 * i + 1] - 0.04f;
    tgt_pos[3 * i + 2] = init_pos[3 * i + 2] + 0.08f;
  }

  std::vector<float> vtx_attr(total_nv * 3, 0.0f);
  for (std::size_t i = 0; i < outer_nv; ++i)
    vtx_attr[3 * i + 2] = 0.9f;
  for (std::size_t i = outer_nv; i < total_nv; ++i)
  {
    const std::size_t li = i - outer_nv;
    const float u = static_cast<float>(li % 6) / 5.0f;
    const float v = static_cast<float>(li / 6) / 5.0f;
    vtx_attr[3 * i + 0] = 0.2f + 0.7f * u;
    vtx_attr[3 * i + 1] = 0.2f + 0.7f * v;
    vtx_attr[3 * i + 2] = 0.8f - 0.6f * u;
  }

  const Resolution res{48, 48};
  const Mat4 mvp = mul_mat4(
      make_perspective(0.75f, 1.0f, 0.2f, 10.0f),
      make_look_at_z_cam(2.2f));
  const RasterizeOptions ropts{};

  std::vector<float> tgt_img(res.num_pixels() * 3, 0.0f);
  std::vector<float> tgt_depth(res.num_pixels(), ropts.effective_background_depth());
  {
    GeometryBuffer gb{};
    gb.resize(res, ropts.clear_depth);
    ASSERT_TRUE(cpu::rasterize(MeshView{tgt_pos, idx}, mvp, res, gb, ropts).has_value());
    ImageBuffer raw{};
    raw.resize(res, 3);
    ImageBuffer aa{};
    aa.resize(res, 3);
    ASSERT_TRUE(cpu::interpolate(MeshView{tgt_pos, idx}, mvp, gb, {vtx_attr, 3}, raw).has_value());
    ASSERT_TRUE(cpu::antialias(MeshView{tgt_pos, idx}, mvp, gb, raw, aa).has_value());
    tgt_img = std::move(aa.data);
    ScalarBuffer<float> dbuf{};
    ASSERT_TRUE(cpu::extract_depth(gb, dbuf).has_value());
    tgt_depth = std::move(dbuf.data);
  }

  auto measure_outer_max_drift = [&](std::span<const float> pos_after) -> float
  {
    float mx = 0.0f;
    for (std::size_t i = 0; i < outer_nv * 3; ++i)
      mx = std::max(mx, std::abs(pos_after[i] - init_pos[i]));
    return mx;
  };

  auto measure_inner_rmse = [&](std::span<const float> pos_after) -> float
  {
    double s2 = 0.0;
    for (std::size_t i = outer_nv; i < total_nv; ++i)
    {
      for (int d = 0; d < 3; ++d)
      {
        const double diff = static_cast<double>(pos_after[3 * i + d]) - static_cast<double>(tgt_pos[3 * i + d]);
        s2 += diff * diff;
      }
    }
    return static_cast<float>(std::sqrt(s2 / static_cast<double>(inner_nv)));
  };

  // Large PerVertex adaptive_scale = 8.0f creates radii exceeding inter-shell spacing!
  ElasticFilterOptions base_el{};
  base_el.enabled = true;
  base_el.nu = 0.25f;
  base_el.radius_mode = ElasticRadiusMode::PerVertex;
  base_el.adaptive_scale = 8.0f;
  base_el.min_radius = 1e-4f;
  base_el.method = ElasticFilterMethod::BruteForce;
  base_el.isolate_connected_components = false;

  // 1. Without component isolation, inner gradients leak into the outer shell.
  {
    d3d12::OptimizerPipelineConfig cfg{};
    cfg.loss.image.enabled = true;
    cfg.loss.image.kind = LossKind::L2;
    cfg.loss.depth.enabled = true;
    cfg.loss.depth.kind = LossKind::L2;
    cfg.loss.depth.weight = 1.0f;
    cfg.loss.depth.foreground_only = false;
    cfg.elastic_filter = base_el;
    cfg.update_substeps = 2;
    auto opt = d3d12::Optimizer::create(*ctx, res, 3);
    ASSERT_TRUE(opt.has_value()) << opt.error().message;
    ASSERT_TRUE(opt->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(opt->set_scene(MeshView{init_pos, idx}, {vtx_attr, 3}, mvp, ropts).has_value());
    ASSERT_TRUE(opt->set_target_image(tgt_img).has_value());
    ASSERT_TRUE(opt->set_target_depth(tgt_depth, 1.0f).has_value());
    ASSERT_TRUE(opt->run(8, 0.004f).has_value());
    std::vector<float> pos_unisolated(total_nv * 3, 0.0f);
    ASSERT_TRUE(opt->read_positions(pos_unisolated).has_value());
    EXPECT_GT(measure_outer_max_drift(pos_unisolated), 1e-3f);
  }

  // 2. With isolate_connected_components = true, outer drift is strictly 0 and inner cavity converges!
  {
    d3d12::OptimizerPipelineConfig cfg{};
    cfg.loss.image.enabled = true;
    cfg.loss.image.kind = LossKind::L2;
    cfg.loss.depth.enabled = true;
    cfg.loss.depth.kind = LossKind::L2;
    cfg.loss.depth.weight = 1.0f;
    cfg.loss.depth.foreground_only = false;
    cfg.elastic_filter = base_el;
    cfg.elastic_filter.isolate_connected_components = true;
    cfg.update_substeps = 2;
    auto opt = d3d12::Optimizer::create(*ctx, res, 3);
    ASSERT_TRUE(opt.has_value()) << opt.error().message;
    ASSERT_TRUE(opt->set_pipeline_config(cfg).has_value());
    ASSERT_TRUE(opt->set_scene(MeshView{init_pos, idx}, {vtx_attr, 3}, mvp, ropts).has_value());
    ASSERT_TRUE(opt->set_target_image(tgt_img).has_value());
    ASSERT_TRUE(opt->set_target_depth(tgt_depth, 1.0f).has_value());

    const float rmse0 = measure_inner_rmse(init_pos);
    d3d12::RunOptions r_opts{};
    r_opts.learning_rate = 0.004f;
    r_opts.record_loss_history = true;
    auto res_run = opt->run_with_options(20, r_opts);
    ASSERT_TRUE(res_run.has_value()) << res_run.error().message;
    ASSERT_EQ(res_run->loss_history.size(), 20u);
    EXPECT_LT(res_run->final_loss, res_run->loss_history.front() * 0.5f);

    std::vector<float> pos_isolated(total_nv * 3, 0.0f);
    ASSERT_TRUE(opt->read_positions(pos_isolated).has_value());
    EXPECT_FLOAT_EQ(measure_outer_max_drift(pos_isolated), 0.0f);
    EXPECT_LT(measure_inner_rmse(pos_isolated), rmse0);

    // Custom component override validation + behavior:
    // Wrong length -> DimensionMismatch
    std::vector<uint32_t> bad_comp(total_nv - 1, 0u);
    auto err_comp = opt->set_elastic_filter_components(bad_comp);
    ASSERT_FALSE(err_comp.has_value());
    EXPECT_EQ(err_comp.error().code, ErrorCode::DimensionMismatch);

    // Merging all vertices into group 0 causes outer drift on subsequent step
    std::vector<uint32_t> merged(total_nv, 0u);
    ASSERT_TRUE(opt->set_elastic_filter_components(merged).has_value());
    ASSERT_TRUE(opt->run(4, 0.005f).has_value());
    std::vector<float> pos_after_merge(total_nv * 3, 0.0f);
    ASSERT_TRUE(opt->read_positions(pos_after_merge).has_value());
    EXPECT_GT(measure_outer_max_drift(pos_after_merge), 1e-4f);

    // Resetting custom components ({}) + clearing Adam momentum returns to zero outer leakage
    ASSERT_TRUE(opt->set_elastic_filter_components({}).has_value());
    ASSERT_TRUE(opt->reset_state().has_value());
    ASSERT_TRUE(opt->run(4, 0.005f).has_value());
    std::vector<float> pos_after_reset(total_nv * 3, 0.0f);
    ASSERT_TRUE(opt->read_positions(pos_after_reset).has_value());
    for (std::size_t i = 0; i < outer_nv * 3; ++i)
      EXPECT_FLOAT_EQ(pos_after_reset[i], pos_after_merge[i]);
  }
}

TEST(ElasticComponentIsolationTest, SubnormalAndSnanComponentIdsAndInPlaceMutationRebuild)
{
  // Build 3 concentric patches (64 vertices each = 192 total) with bit-exact component IDs
  // spanning FP32 subnormal (1u, 0x007FFFFFu) and quiet/signaling NaN bit patterns (0x7F800001u, 0xFFFFFFFFu).
  std::vector<float> pos;
  std::vector<uint32_t> idx;
  append_grid_patch(pos, idx, {0.0f, 0.0f, 0.00f}, 1.0f, 0.0f, 8);
  const std::size_t nv0 = pos.size() / 3;
  append_grid_patch(pos, idx, {0.02f, -0.01f, 0.04f}, 1.0f, 0.5f, 8);
  const std::size_t nv1 = pos.size() / 3 - nv0;
  append_grid_patch(pos, idx, {-0.02f, 0.02f, 0.08f}, 1.0f, 1.0f, 8);
  const std::size_t nv = pos.size() / 3;

  std::vector<float> rhs(nv * 3, 0.0f);
  std::vector<float> radii(nv, 0.25f);
  for (std::size_t i = 0; i < nv; ++i)
  {
    rhs[3 * i + 0] = 0.7f * std::sin(0.23f * static_cast<float>(i));
    rhs[3 * i + 1] = 0.6f * std::cos(0.37f * static_cast<float>(i));
    rhs[3 * i + 2] = 0.4f * std::sin(0.51f * static_cast<float>(i));
  }
  // Zero RHS on component A (ID = 0u) so any FTZ flush of subnormal IDs (1u / 0x007FFFFFu)
  // or collision of sNaN-pattern IDs would visibly leak into component A.
  std::fill_n(rhs.data(), nv0 * 3, 0.0f);

  std::vector<uint32_t> special_comp(nv, 0u);
  for (std::size_t i = nv0; i < nv0 + nv1; ++i)
    special_comp[i] = (i & 1u) ? 1u : 0x007FFFFFu; // FP32 subnormal patterns
  for (std::size_t i = nv0 + nv1; i < nv; ++i)
    special_comp[i] = (i & 1u) ? 0x7F800001u : 0xFFFFFFFFu; // FP32 sNaN/NaN bit patterns

  auto ctx = d3d12::Context::create();
  ASSERT_TRUE(ctx.has_value()) << ctx.error().message;

  // 1. Subnormal & sNaN bit-pattern component isolation across BruteForce, BarnesHut, FastMultipole
  for (ElasticFilterMethod m : {ElasticFilterMethod::BruteForce, ElasticFilterMethod::BarnesHut, ElasticFilterMethod::FastMultipole})
  {
    ElasticFilterOptions opts{};
    opts.nu = 0.25f;
    opts.radius_mode = ElasticRadiusMode::PerVertex;
    opts.method = m;
    opts.theta = 0.45f;
    opts.multipole_order = 2;
    opts.leaf_size = 32;
    opts.rebuild_interval = 1;
    opts.isolate_connected_components = true;

    std::vector<float> cpu_ref(nv * 3, 0.0f);
    std::vector<float> gpu_got(nv * 3, 0.0f);
    ASSERT_TRUE(cpu::elastic_filter(pos, rhs, cpu_ref, opts, radii, special_comp).has_value());
    ASSERT_TRUE(d3d12::elastic_filter(*ctx, pos, rhs, gpu_got, opts, radii, special_comp).has_value());

    for (std::size_t i = 0; i < nv0 * 3; ++i)
    {
      EXPECT_FLOAT_EQ(cpu_ref[i], 0.0f);
      EXPECT_FLOAT_EQ(gpu_got[i], 0.0f) << "Component leakage for method=" << static_cast<int>(m);
    }
    for (std::size_t i = nv0 * 3; i < nv * 3; ++i)
      EXPECT_NEAR(gpu_got[i], cpu_ref[i], 2e-3f) << "method=" << static_cast<int>(m) << " i=" << i;
  }

  // 2. apply_gpu with rebuild_interval = 8: in-place DeviceBuffer::upload mutation must trigger rebuild immediately
  auto gf = d3d12::GpuElasticFilter::create(*ctx);
  ASSERT_TRUE(gf.has_value()) << gf.error().message;
  auto d_pos = d3d12::DeviceBuffer::from_span(*ctx, std::span<const float>(pos));
  auto d_rhs = d3d12::DeviceBuffer::from_span(*ctx, std::span<const float>(rhs));
  auto d_rad = d3d12::DeviceBuffer::from_span(*ctx, std::span<const float>(radii));
  auto d_lhs = d3d12::DeviceBuffer::create(*ctx, nv * 3 * sizeof(float));
  std::vector<uint32_t> merged_comp(nv, 0u);
  auto d_comp = d3d12::DeviceBuffer::from_span(*ctx, std::span<const uint32_t>(merged_comp));
  ASSERT_TRUE(d_pos && d_rhs && d_rad && d_lhs && d_comp);

  ElasticFilterOptions fmm_opts{};
  fmm_opts.nu = 0.25f;
  fmm_opts.radius_mode = ElasticRadiusMode::PerVertex;
  fmm_opts.method = ElasticFilterMethod::FastMultipole;
  fmm_opts.theta = 0.45f;
  fmm_opts.multipole_order = 2;
  fmm_opts.leaf_size = 32;
  fmm_opts.rebuild_interval = 8;
  fmm_opts.isolate_connected_components = true;

  ASSERT_TRUE(gf->apply_gpu(*ctx, nv, *d_pos, *d_rhs, *d_lhs, fmm_opts, &(*d_rad), &(*d_comp)).has_value());
  const uint64_t builds_after_first = gf->stats().topology_builds;
  EXPECT_EQ(builds_after_first, 1u);
  std::vector<float> out_merged(nv * 3, 0.0f);
  ASSERT_TRUE(d_lhs->download(*ctx, std::span<float>(out_merged)).has_value());
  double merged_comp0_norm = 0.0;
  for (std::size_t i = 0; i < nv0 * 3; ++i)
    merged_comp0_norm += static_cast<double>(out_merged[i]) * static_cast<double>(out_merged[i]);
  EXPECT_GT(merged_comp0_norm, 1e-4);

  // Overwrite the SAME DeviceBuffer in-place before rebuild_interval expires.
  ASSERT_TRUE(d_comp->upload(*ctx, std::span<const uint32_t>(special_comp)).has_value());
  ASSERT_TRUE(gf->apply_gpu(*ctx, nv, *d_pos, *d_rhs, *d_lhs, fmm_opts, &(*d_rad), &(*d_comp)).has_value());
  EXPECT_EQ(gf->stats().topology_builds, builds_after_first + 1u);
  std::vector<float> out_isolated(nv * 3, 0.0f);
  ASSERT_TRUE(d_lhs->download(*ctx, std::span<float>(out_isolated)).has_value());
  for (std::size_t i = 0; i < nv0 * 3; ++i)
    EXPECT_FLOAT_EQ(out_isolated[i], 0.0f);

  // 3. Consecutive host apply() calls under rebuild_interval = 8 must not reuse transient ID3D12Resource* ABA pointer
  auto gf_host = d3d12::GpuElasticFilter::create(*ctx);
  ASSERT_TRUE(gf_host.has_value()) << gf_host.error().message;
  std::vector<float> host_out0(nv * 3, 0.0f);
  std::vector<float> host_out1(nv * 3, 0.0f);
  ASSERT_TRUE(gf_host->apply(*ctx, pos, rhs, host_out0, fmm_opts, radii, merged_comp).has_value());
  const uint64_t host_builds_0 = gf_host->stats().topology_builds;
  ASSERT_TRUE(gf_host->apply(*ctx, pos, rhs, host_out1, fmm_opts, radii, special_comp).has_value());
  EXPECT_EQ(gf_host->stats().topology_builds, host_builds_0 + 1u);
  for (std::size_t i = 0; i < nv0 * 3; ++i)
    EXPECT_FLOAT_EQ(host_out1[i], 0.0f);
}
#endif // BARYGRAD_HAS_D3D12

} // namespace
