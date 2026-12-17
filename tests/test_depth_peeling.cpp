#include "barygrad/barygrad.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{

using namespace barygrad;

struct GridMesh
{
  std::vector<float> positions;
  std::vector<uint32_t> indices;
};

GridMesh make_layered_grid_mesh(int nx, int ny, float z_front, float z_back)
{
  GridMesh m;
  const int vx = nx + 1;
  const int vy = ny + 1;
  for (int layer = 0; layer < 2; ++layer)
  {
    const float z = (layer == 0) ? z_front : z_back;
    const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3);
    for (int j = 0; j <= ny; ++j)
    {
      const float y = -0.75f + 1.5f * static_cast<float>(j) / static_cast<float>(ny);
      for (int i = 0; i <= nx; ++i)
      {
        const float x = -0.75f + 1.5f * static_cast<float>(i) / static_cast<float>(nx);
        m.positions.push_back(x);
        m.positions.push_back(y);
        m.positions.push_back(z);
      }
    }
    for (int j = 0; j < ny; ++j)
    {
      for (int i = 0; i < nx; ++i)
      {
        const uint32_t a = base_v + static_cast<uint32_t>(j * vx + i);
        const uint32_t b = a + 1u;
        const uint32_t c = a + static_cast<uint32_t>(vx);
        const uint32_t d = c + 1u;
        m.indices.push_back(a);
        m.indices.push_back(b);
        m.indices.push_back(d);
        m.indices.push_back(a);
        m.indices.push_back(d);
        m.indices.push_back(c);
      }
    }
    (void)vy;
  }
  return m;
}

void append_ellipsoid(
    GridMesh &m,
    int rings,
    int sectors,
    float cx, float cy, float cz,
    float rx, float ry, float rz)
{
  const uint32_t base_v = static_cast<uint32_t>(m.positions.size() / 3);
  constexpr float kPi = 3.14159265358979323846f;
  // Welded closed manifold: 1 north pole + (rings - 1) * sectors ring vertices + 1 south pole
  m.positions.push_back(cx);
  m.positions.push_back(cy + ry);
  m.positions.push_back(cz);
  for (int r = 1; r < rings; ++r)
  {
    const float theta = kPi * static_cast<float>(r) / static_cast<float>(rings);
    const float st = std::sin(theta);
    const float ct = std::cos(theta);
    for (int s = 0; s < sectors; ++s)
    {
      const float phi = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(sectors);
      m.positions.push_back(cx + rx * st * std::cos(phi));
      m.positions.push_back(cy + ry * ct);
      m.positions.push_back(cz + rz * st * std::sin(phi));
    }
  }
  const uint32_t south_v = base_v + 1u + static_cast<uint32_t>((rings - 1) * sectors);
  m.positions.push_back(cx);
  m.positions.push_back(cy - ry);
  m.positions.push_back(cz);

  auto ring_v = [&](int r, int s) -> uint32_t
  {
    return base_v + 1u + static_cast<uint32_t>((r - 1) * sectors + (s % sectors));
  };
  for (int s = 0; s < sectors; ++s)
  {
    m.indices.push_back(base_v);
    m.indices.push_back(ring_v(1, s));
    m.indices.push_back(ring_v(1, s + 1));
  }
  for (int r = 1; r < rings - 1; ++r)
  {
    for (int s = 0; s < sectors; ++s)
    {
      const uint32_t i0 = ring_v(r, s);
      const uint32_t i1 = ring_v(r, s + 1);
      const uint32_t i2 = ring_v(r + 1, s);
      const uint32_t i3 = ring_v(r + 1, s + 1);
      m.indices.push_back(i0);
      m.indices.push_back(i2);
      m.indices.push_back(i1);
      m.indices.push_back(i1);
      m.indices.push_back(i2);
      m.indices.push_back(i3);
    }
  }
  for (int s = 0; s < sectors; ++s)
  {
    m.indices.push_back(south_v);
    m.indices.push_back(ring_v(rings - 1, s + 1));
    m.indices.push_back(ring_v(rings - 1, s));
  }
}

Mat4 make_look_mvp(float sx, float sy, float sz, int axis) noexcept
{
  // Right-handed orthonormal axis-aligned camera matrices (det > 0) mapping world into NDC [-1, 1]^3.
  Mat4 m{};
  if (axis == 0) // front -Z
  {
    m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1.0f;
  }
  else if (axis == 1) // front +Z
  {
    m[0] = -sx; m[5] = sy; m[10] = -sz; m[15] = 1.0f;
  }
  else if (axis == 2) // front -X: x' = -z, y' = y, z' = x
  {
    m[8] = -sx; m[5] = sy; m[2] = sz; m[15] = 1.0f;
  }
  else if (axis == 3) // front +X: x' = z, y' = y, z' = -x
  {
    m[8] = sx; m[5] = sy; m[2] = -sz; m[15] = 1.0f;
  }
  else if (axis == 4) // front +Y: x' = x, y' = z, z' = -y
  {
    m[0] = sx; m[9] = sy; m[6] = -sz; m[15] = 1.0f;
  }
  else // front -Y: x' = x, y' = -z, z' = y
  {
    m[0] = sx; m[9] = -sy; m[6] = sz; m[15] = 1.0f;
  }
  return m;
}

TEST(DepthPeelingTest, ValidationAndSingleLayerExactMatch)
{
  const std::vector<float> pos = {-0.6f, -0.5f, 0.2f, 0.7f, -0.4f, 0.3f, 0.1f, 0.7f, 0.25f};
  const std::vector<uint32_t> idx = {0, 1, 2};
  MeshView mesh{pos, idx};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{32, 32};

  std::vector<GeometryBuffer> empty_layers;
  auto err0 = cpu::rasterize_layers(mesh, mvp, res, 0, empty_layers);
  ASSERT_FALSE(err0.has_value());
  EXPECT_EQ(err0.error().code, ErrorCode::InvalidArgument);

  std::vector<GeometryBuffer> wrong_size(1);
  auto err_dim = cpu::rasterize_layers(mesh, mvp, res, 2, wrong_size);
  ASSERT_FALSE(err_dim.has_value());
  EXPECT_EQ(err_dim.error().code, ErrorCode::DimensionMismatch);

  GeometryBuffer single_ref;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, single_ref, make_peel_rasterize_options()).has_value());
  std::vector<GeometryBuffer> layer1(1);
  ASSERT_TRUE(cpu::rasterize_layers(mesh, mvp, res, 1, layer1).has_value());
  ASSERT_EQ(layer1[0].pixels.size(), single_ref.pixels.size());
  for (std::size_t i = 0; i < single_ref.pixels.size(); ++i)
  {
    EXPECT_EQ(layer1[0].pixels[i].tri_id, single_ref.pixels[i].tri_id);
    EXPECT_EQ(std::bit_cast<uint32_t>(layer1[0].pixels[i].depth), std::bit_cast<uint32_t>(single_ref.pixels[i].depth));
    EXPECT_EQ(std::bit_cast<uint32_t>(layer1[0].pixels[i].u), std::bit_cast<uint32_t>(single_ref.pixels[i].u));
    EXPECT_EQ(std::bit_cast<uint32_t>(layer1[0].pixels[i].v), std::bit_cast<uint32_t>(single_ref.pixels[i].v));
  }
}

TEST(DepthPeelingTest, BandTopKMatchesIncrementalAndChunked)
{
  GridMesh m;
  append_ellipsoid(m, 14, 28, 0.0f, 0.0f, 0.0f, 0.85f, 0.85f, 0.85f);
  append_ellipsoid(m, 14, 28, 0.05f, -0.04f, 0.02f, 0.62f, 0.58f, 0.60f);
  append_ellipsoid(m, 12, 24, -0.05f, 0.03f, -0.02f, 0.35f, 0.38f, 0.32f);
  MeshView mesh{m.positions, m.indices};
  ASSERT_GE(mesh.num_triangles(), 1024u);

  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{96, 96};
  const RasterizeOptions opts = make_peel_rasterize_options();

  std::vector<GeometryBuffer> layers4(4);
  std::vector<GeometryBuffer> layers10(10);
  ASSERT_TRUE(cpu::rasterize_layers(mesh, mvp, res, 4, layers4, opts).has_value());
  ASSERT_TRUE(cpu::rasterize_layers(mesh, mvp, res, 10, layers10, opts).has_value());

  auto peeler_res = cpu::DepthPeeler::create(mesh, mvp, res, opts);
  ASSERT_TRUE(peeler_res.has_value()) << peeler_res.error().message;
  auto peeler = std::move(*peeler_res);

  for (std::size_t k = 0; k < 10; ++k)
  {
    GeometryBuffer inc;
    ASSERT_TRUE(peeler.next_layer(inc).has_value());
    EXPECT_EQ(peeler.layer_index(), k + 1);
    for (std::size_t p = 0; p < res.num_pixels(); ++p)
    {
      EXPECT_EQ(inc.pixels[p].tri_id, layers10[k].pixels[p].tri_id);
      EXPECT_EQ(std::bit_cast<uint32_t>(inc.pixels[p].depth), std::bit_cast<uint32_t>(layers10[k].pixels[p].depth));
      EXPECT_EQ(std::bit_cast<uint32_t>(inc.pixels[p].u), std::bit_cast<uint32_t>(layers10[k].pixels[p].u));
      EXPECT_EQ(std::bit_cast<uint32_t>(inc.pixels[p].v), std::bit_cast<uint32_t>(layers10[k].pixels[p].v));
      if (k < 4)
      {
        EXPECT_EQ(layers4[k].pixels[p].tri_id, layers10[k].pixels[p].tri_id);
        EXPECT_EQ(std::bit_cast<uint32_t>(layers4[k].pixels[p].depth), std::bit_cast<uint32_t>(layers10[k].pixels[p].depth));
      }
    }
  }
}

TEST(DepthPeelingTest, TopLeftRuleEliminatesSharedEdgeLeakIntoLayer1)
{
  const GridMesh m = make_layered_grid_mesh(16, 16, -0.3f, 0.4f);
  const std::size_t tris_per_layer = 16u * 16u * 2u;
  MeshView mesh{m.positions, m.indices};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{128, 128};

  std::vector<GeometryBuffer> tl_layers(2);
  ASSERT_TRUE(cpu::rasterize_layers(mesh, mvp, res, 2, tl_layers, make_peel_rasterize_options()).has_value());

  std::size_t fg_l0 = 0;
  std::size_t leaked_l1 = 0;
  for (std::size_t i = 0; i < res.num_pixels(); ++i)
  {
    const uint32_t t0 = tl_layers[0].pixels[i].tri_id;
    const uint32_t t1 = tl_layers[1].pixels[i].tri_id;
    if (t0 != 0)
    {
      ++fg_l0;
      EXPECT_LE(t0, tris_per_layer);
      EXPECT_GT(t1, tris_per_layer) << "Layer 0 triangle leaked into layer 1 at pixel " << i;
      if (t1 <= tris_per_layer)
        ++leaked_l1;
    }
  }
  EXPECT_GT(fg_l0, 8000u);
  EXPECT_EQ(leaked_l1, 0u);
}

TEST(DepthPeelingTest, NearClipPreventsDiagonalSelfRehit)
{
  // Quad straddling near plane (w crosses near_w_epsilon)
  const std::vector<float> pos = {
      -0.8f, -0.7f, -0.6f,
       0.8f, -0.7f, -0.6f,
       0.8f,  0.7f,  1.2f,
      -0.8f,  0.7f,  1.2f};
  const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
  MeshView mesh{pos, idx};

  Mat4 mvp{};
  mvp[0] = 1.2f;
  mvp[5] = 1.2f;
  mvp[10] = 0.5f;
  mvp[11] = 1.0f;
  mvp[14] = -0.2f;
  mvp[15] = 0.5f;

  RasterizeOptions opts = make_peel_rasterize_options();
  opts.clip_near_plane = true;
  opts.near_w_epsilon = 0.05f;
  constexpr Resolution res{96, 96};

  std::vector<GeometryBuffer> layers(2);
  ASSERT_TRUE(cpu::rasterize_layers(mesh, mvp, res, 2, layers, opts).has_value());

  std::size_t hits = 0;
  for (std::size_t i = 0; i < res.num_pixels(); ++i)
  {
    const uint32_t t0 = layers[0].pixels[i].tri_id;
    const uint32_t t1 = layers[1].pixels[i].tri_id;
    if (t0 != 0)
    {
      ++hits;
      EXPECT_NE(t0, t1) << "Self-rehit along near-plane clip diagonal at pixel " << i;
    }
  }
  EXPECT_GT(hits, 500u);

  // Near-clip quad split with index ordering i2 < i0 < i1 must canonicalize the
  // internal diagonal consistently (no interior diagonal pinholes) on CPU & single-layer/peel.
  const std::vector<float> tri_pos = {
      -0.8f,  0.7f,  1.2f, // vertex 0 (inside)
      -0.8f, -0.7f, -0.6f, // vertex 1 (outside near plane)
       0.8f,  0.7f,  1.2f  // vertex 2 (inside)
  };
  // Rotate so i2 < i0 < i1 (v1 -> 1, v2 -> 2, v0 -> 0) and flip orientation to test both signs.
  const std::vector<uint32_t> tri_idx = {1, 2, 0};
  MeshView tri_mesh{tri_pos, tri_idx};
  GeometryBuffer single_geom;
  std::vector<GeometryBuffer> peel_one(2);
  ASSERT_TRUE(cpu::rasterize(tri_mesh, mvp, res, single_geom, opts).has_value());
  ASSERT_TRUE(cpu::rasterize_layers(tri_mesh, mvp, res, 2, peel_one, opts).has_value());

  std::size_t covered = 0;
  for (std::size_t p = 0; p < res.num_pixels(); ++p)
  {
    EXPECT_EQ(single_geom.pixels[p].tri_id, peel_one[0].pixels[p].tri_id);
    EXPECT_EQ(peel_one[1].pixels[p].tri_id, 0u);
    if (single_geom.pixels[p].tri_id == 1u)
      ++covered;
  }
  EXPECT_GT(covered, 400u);
  // Assert no horizontal interior pinhole between foreground endpoints on any scanline.
  for (int y = 0; y < res.height; ++y)
  {
    int min_x = res.width;
    int max_x = -1;
    for (int x = 0; x < res.width; ++x)
    {
      if (single_geom.pixels[static_cast<std::size_t>(y) * res.width + x].tri_id != 0u)
      {
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
      }
    }
    for (int x = min_x; x <= max_x; ++x)
    {
      EXPECT_EQ(single_geom.pixels[static_cast<std::size_t>(y) * res.width + x].tri_id, 1u)
          << "Interior near-clip diagonal pinhole at (" << x << ", " << y << ")";
    }
  }
}

TEST(DepthPeelingTest, OccludedInnerTriangleDepthGradientMatchesFiniteDiff)
{
  // Outer occluder quad (v0..3 at z = -0.4), inner triangle (v4..6 at z = +0.2) completely behind it.
  std::vector<float> pos = {
      -0.9f, -0.9f, -0.4f,
       0.9f, -0.9f, -0.4f,
       0.9f,  0.9f, -0.4f,
      -0.9f,  0.9f, -0.4f,
      -0.42f, -0.38f, 0.20f,
       0.46f, -0.32f, 0.12f,
       0.02f,  0.48f, 0.34f};
  const std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3, 4, 5, 6};
  const Mat4 mvp = identity_mat4();
  constexpr Resolution res{48, 48};
  RasterizeOptions opts = make_peel_rasterize_options();

  // Target built from slightly shifted & scaled inner triangle
  std::vector<float> tgt_pos = pos;
  tgt_pos[3 * 4 + 0] -= 0.08f;
  tgt_pos[3 * 4 + 2] += 0.06f;
  tgt_pos[3 * 5 + 1] += 0.07f;
  tgt_pos[3 * 6 + 0] += 0.06f;
  tgt_pos[3 * 6 + 2] -= 0.08f;

  auto eval_multilayer_depth_loss = [&](std::span<const float> cur_pos,
                                        std::span<const float> target_depths,
                                        std::vector<float> *out_grad) -> float
  {
    MeshView mv{cur_pos, idx};
    std::vector<GeometryBuffer> layers(2);
    EXPECT_TRUE(cpu::rasterize_layers(mv, mvp, res, 2, layers, opts).has_value());
    if (out_grad != nullptr)
      out_grad->assign(cur_pos.size(), 0.0f);

    double total = 0.0;
    const std::size_t np = res.num_pixels();
    for (std::size_t k = 0; k < 2; ++k)
    {
      ScalarBuffer<float> dmap;
      EXPECT_TRUE(cpu::extract_depth(layers[k], dmap).has_value());
      ImageBuffer img_in, aa_out;
      img_in.resize(res, 1, opts.effective_background_depth());
      img_in.data = dmap.data;
      EXPECT_TRUE(cpu::antialias(mv, mvp, layers[k], img_in, aa_out, AntialiasMode::AnalyticalBlend).has_value());

      std::vector<float> g_aa(np, 0.0f);
      const auto tgt_slice = target_depths.subspan(k * np, np);
      auto l_res = cpu::loss(res, 1, aa_out.data, tgt_slice, g_aa, LossKind::L2, LossDenominator::AllPixels, 1.0f);
      EXPECT_TRUE(l_res.has_value());
      total += static_cast<double>(*l_res);

      if (out_grad != nullptr)
      {
        std::vector<float> g_d(np, 0.0f);
        EXPECT_TRUE(cpu::antialias_backward(mv, mvp, layers[k], img_in, g_aa, g_d, *out_grad, AntialiasMode::AnalyticalBlend).has_value());
        EXPECT_TRUE(cpu::rasterize_backward(mv, mvp, layers[k], RasterizeBackwardInput{{}, g_d, {}}, *out_grad).has_value());
      }
    }
    return static_cast<float>(total);
  };

  // Build targets
  std::vector<float> targets(2 * res.num_pixels(), 0.0f);
  {
    MeshView tmv{tgt_pos, idx};
    std::vector<GeometryBuffer> tlayers(2);
    ASSERT_TRUE(cpu::rasterize_layers(tmv, mvp, res, 2, tlayers, opts).has_value());
    for (std::size_t k = 0; k < 2; ++k)
    {
      ScalarBuffer<float> dmap;
      ASSERT_TRUE(cpu::extract_depth(tlayers[k], dmap).has_value());
      ImageBuffer img_in, aa_out;
      img_in.resize(res, 1);
      img_in.data = dmap.data;
      ASSERT_TRUE(cpu::antialias(tmv, mvp, tlayers[k], img_in, aa_out, AntialiasMode::AnalyticalBlend).has_value());
      std::copy_n(aa_out.data.data(), res.num_pixels(), targets.data() + k * res.num_pixels());
      if (k == 0)
      {
        // Confirm layer 0 contains zero inner-triangle hits
        for (const auto &gp : tlayers[0].pixels)
          EXPECT_LE(gp.tri_id, 2u);
      }
    }
  }

  std::vector<float> grad;
  eval_multilayer_depth_loss(pos, targets, &grad);

  constexpr float kEps = 2e-3f;
  double dot_ag = 0.0, na = 0.0, nf = 0.0;
  // Check all 9 coordinates of inner vertices 4, 5, 6
  for (std::size_t d = 12; d < 21; ++d)
  {
    std::vector<float> p_plus = pos, p_minus = pos;
    p_plus[d] += kEps;
    p_minus[d] -= kEps;
    const float lp = eval_multilayer_depth_loss(p_plus, targets, nullptr);
    const float lm = eval_multilayer_depth_loss(p_minus, targets, nullptr);
    const double fd = static_cast<double>(lp - lm) / (2.0 * kEps);
    const double ag = static_cast<double>(grad[d]);
    dot_ag += ag * fd;
    na += ag * ag;
    nf += fd * fd;
  }
  const double cos_sim = dot_ag / (std::sqrt(na) * std::sqrt(nf));
  EXPECT_GT(nf, 1e-6);
  EXPECT_GT(cos_sim, 0.999);
}

TEST(DepthPeelingTest, InternalCavityOptimizationReducesInnerRmse)
{
  // Outer opaque shell R=0.90 + initial inner sphere R=0.26 -> eccentric ellipsoid R=(0.40, 0.30, 0.35)
  GridMesh init_mesh, tgt_mesh;
  append_ellipsoid(init_mesh, 10, 20, 0.0f, 0.0f, 0.0f, 0.90f, 0.90f, 0.90f);
  const std::size_t outer_floats = init_mesh.positions.size();
  append_ellipsoid(init_mesh, 10, 20, 0.0f, 0.0f, 0.0f, 0.26f, 0.26f, 0.26f);

  append_ellipsoid(tgt_mesh, 10, 20, 0.0f, 0.0f, 0.0f, 0.90f, 0.90f, 0.90f);
  append_ellipsoid(tgt_mesh, 10, 20, 0.06f, -0.05f, 0.03f, 0.40f, 0.30f, 0.35f);

  std::array<Mat4, 6> mvps{};
  std::array<Viewport, 6> vps{};
  constexpr int tile = 48;
  constexpr Resolution canvas_res{tile * 3, tile * 2};
  for (int i = 0; i < 6; ++i)
  {
    mvps[i] = make_look_mvp(0.95f, 0.95f, 0.95f, i);
    vps[i] = Viewport{(i % 3) * tile, (i / 3) * tile, tile, tile};
  }
  RasterizeOptions opts = make_peel_rasterize_options();
  opts.cull_mode = CullMode::Back;
  const std::size_t np = canvas_res.num_pixels();

  // Render K=2 multi-view target depth layers (layer 0=front outer, layer 1=front inner cavity)
  std::vector<float> tgt_depths(2 * np, 0.0f);
  {
    MeshView tmv{tgt_mesh.positions, tgt_mesh.indices};
    std::vector<GeometryBuffer> tl(2);
    ASSERT_TRUE(cpu::rasterize_layers(tmv, mvps, vps, canvas_res, 2, tl, opts).has_value());
    for (std::size_t k = 0; k < 2; ++k)
    {
      ScalarBuffer<float> dmap;
      ASSERT_TRUE(cpu::extract_depth(tl[k], dmap).has_value());
      ImageBuffer img_in, aa_out;
      img_in.resize(canvas_res, 1);
      img_in.data = dmap.data;
      ASSERT_TRUE(cpu::antialias(tmv, mvps, vps, tl[k], img_in, aa_out, AntialiasMode::AnalyticalBlend).has_value());
      std::copy_n(aa_out.data.data(), np, tgt_depths.data() + k * np);
    }
  }

  auto compute_inner_rmse = [&](std::span<const float> pos_now) -> double
  {
    double s2 = 0.0;
    const std::size_t inner_cnt = (pos_now.size() - outer_floats) / 3;
    for (std::size_t i = outer_floats; i < pos_now.size(); ++i)
    {
      const double d = static_cast<double>(pos_now[i]) - static_cast<double>(tgt_mesh.positions[i]);
      s2 += d * d;
    }
    return std::sqrt(s2 / static_cast<double>(inner_cnt * 3));
  };

  std::vector<float> pos = init_mesh.positions;
  const double initial_rmse = compute_inner_rmse(pos);
  const std::size_t inner_verts = (pos.size() - outer_floats) / 3;
  std::vector<uint32_t> inner_indices(init_mesh.indices.begin() + (init_mesh.indices.size() / 2), init_mesh.indices.end());
  for (uint32_t &vi : inner_indices)
    vi -= static_cast<uint32_t>(outer_floats / 3);
  ElasticFilterOptions ef_opts{};
  ef_opts.enabled = true;
  ef_opts.radius_mode = ElasticRadiusMode::PerVertex;
  ef_opts.adaptive_scale = 2.0f;
  ef_opts.method = ElasticFilterMethod::BruteForce;
  cpu::ElasticFilter inner_ef;

  UniformAdam opt(pos.size(), UniformAdamOptions{0.02f, 0.9f, 0.999f, 1e-8f});
  std::vector<float> grad(pos.size(), 0.0f);
  std::vector<float> inner_grad_filt(pos.size() - outer_floats, 0.0f);
  std::vector<float> inner_areas(inner_verts, 0.0f);
  std::vector<float> inner_radii(inner_verts, 0.0f);
  std::vector<GeometryBuffer> layers(2);

  double initial_layer1_loss = 0.0;
  double final_layer1_loss = 0.0;
  for (int it = 0; it < 160; ++it)
  {
    if (it == 100)
      opt.set_lr(0.004f);
    MeshView mv{pos, init_mesh.indices};
    ASSERT_TRUE(cpu::rasterize_layers(mv, mvps, vps, canvas_res, 2, layers, opts).has_value());
    std::fill(grad.begin(), grad.end(), 0.0f);
    for (std::size_t k = 0; k < 2; ++k)
    {
      ScalarBuffer<float> dmap;
      ASSERT_TRUE(cpu::extract_depth(layers[k], dmap).has_value());
      ImageBuffer img_in, aa_out;
      img_in.resize(canvas_res, 1);
      img_in.data = dmap.data;
      ASSERT_TRUE(cpu::antialias(mv, mvps, vps, layers[k], img_in, aa_out, AntialiasMode::AnalyticalBlend).has_value());

      std::vector<float> g_aa(np, 0.0f);
      auto l_res = cpu::loss(
          canvas_res, 1, aa_out.data,
          std::span<const float>(tgt_depths.data() + k * np, np),
          g_aa, LossKind::L2, LossDenominator::AllPixels, 1.0f);
      ASSERT_TRUE(l_res.has_value());
      if (k == 1)
      {
        if (it == 0)
          initial_layer1_loss = static_cast<double>(*l_res);
        final_layer1_loss = static_cast<double>(*l_res);
      }

      std::vector<float> g_d(np, 0.0f);
      ASSERT_TRUE(cpu::antialias_backward(mv, mvps, vps, layers[k], img_in, g_aa, g_d, grad, AntialiasMode::AnalyticalBlend).has_value());
      ASSERT_TRUE(cpu::rasterize_backward(mv, mvps, vps, layers[k], RasterizeBackwardInput{{}, g_d, {}}, grad).has_value());
    }
    std::fill(grad.begin(), grad.begin() + static_cast<std::ptrdiff_t>(outer_floats), 0.0f);
    MeshView inner_mv{
        std::span<const float>(pos.data() + outer_floats, pos.size() - outer_floats),
        inner_indices};
    ASSERT_TRUE(cpu::vertex_areas(inner_mv, inner_areas).has_value());
    for (std::size_t vi = 0; vi < inner_verts; ++vi)
      inner_radii[vi] = std::max(ef_opts.min_radius, std::sqrt(std::max(inner_areas[vi], 0.0f)) * ef_opts.adaptive_scale);
    ASSERT_TRUE(inner_ef.apply(
        inner_mv.positions,
        std::span<const float>(grad.data() + outer_floats, pos.size() - outer_floats),
        inner_grad_filt,
        ef_opts,
        inner_radii).has_value());
    std::copy(inner_grad_filt.begin(), inner_grad_filt.end(), grad.data() + static_cast<std::ptrdiff_t>(outer_floats));
    ASSERT_TRUE(opt.step(pos, grad).has_value());
  }

  const double final_rmse = compute_inner_rmse(pos);
  EXPECT_GT(initial_layer1_loss, 0.0);
  EXPECT_LT(final_layer1_loss, initial_layer1_loss * 0.05);
  EXPECT_LT(final_rmse, initial_rmse * 0.45);
}

#ifdef BARYGRAD_HAS_D3D12

void verify_d3d12_peeling_parity(d3d12::Context &ctx)
{
  auto check_case = [&](const char *label,
                        const MeshView &mesh,
                        std::span<const Mat4> mvps,
                        std::span<const Viewport> vps,
                        Resolution res,
                        std::size_t num_layers,
                        const RasterizeOptions &opts,
                        int max_tri_mismatch)
  {
    SCOPED_TRACE(label);
    std::vector<GeometryBuffer> cpu_l(num_layers), gpu_l(num_layers);
    ASSERT_TRUE(cpu::rasterize_layers(mesh, mvps, vps, res, num_layers, cpu_l, opts).has_value());
    auto rg = d3d12::rasterize_layers(ctx, mesh, mvps, vps, res, num_layers, gpu_l, opts);
    ASSERT_TRUE(rg.has_value()) << rg.error().message;

    for (std::size_t k = 0; k < num_layers; ++k)
    {
      int tri_mismatch = 0;
      for (std::size_t i = 0; i < res.num_pixels(); ++i)
      {
        const auto &cp = cpu_l[k].pixels[i];
        const auto &gp = gpu_l[k].pixels[i];
        if (cp.tri_id != gp.tri_id)
        {
          // Allow coplanar shared-edge FMA tie when both hit foreground at identical depth (no crack/leak).
          if (cp.tri_id != 0u && gp.tri_id != 0u && std::fabs(cp.depth - gp.depth) <= 1e-5f)
            continue;
          ++tri_mismatch;
          continue;
        }
        if (cp.tri_id != 0)
        {
          EXPECT_NEAR(cp.depth, gp.depth, 1e-4f);
          EXPECT_NEAR(cp.u, gp.u, 1e-4f);
          EXPECT_NEAR(cp.v, gp.v, 1e-4f);
        }
        else
        {
          EXPECT_EQ(cp.depth, gp.depth);
        }
      }
      EXPECT_LE(tri_mismatch, max_tri_mismatch) << "layer=" << k;
    }
  };

  // 1. Nested 2-layer grid mesh (single camera + 2x2 multi-camera)
  const GridMesh gm = make_layered_grid_mesh(8, 8, -0.3f, 0.35f);
  MeshView mesh_gm{gm.positions, gm.indices};
  const Mat4 mvp_id = identity_mat4();
  const Viewport vp64{0, 0, 64, 64};
  const RasterizeOptions peel_opts = make_peel_rasterize_options();
  check_case("single_grid", mesh_gm, std::span<const Mat4>(&mvp_id, 1), std::span<const Viewport>(&vp64, 1), {64, 64}, 3, peel_opts, 0);

  std::array<Mat4, 4> mc_mvps = {
      make_look_mvp(0.9f, 0.9f, 0.9f, 0),
      make_look_mvp(0.9f, 0.9f, 0.9f, 1),
      make_look_mvp(0.9f, 0.9f, 0.9f, 2),
      make_look_mvp(0.9f, 0.9f, 0.9f, 4)};
  std::array<Viewport, 4> mc_vps = {
      Viewport{0, 0, 32, 32}, Viewport{32, 0, 32, 32},
      Viewport{0, 32, 32, 32}, Viewport{32, 32, 32, 32}};
  check_case("multicam_grid", mesh_gm, mc_mvps, mc_vps, {64, 64}, 2, peel_opts, 2);

  // 2. Reverse-Z + ZeroToOne depth mapping
  RasterizeOptions revz = peel_opts;
  revz.depth_compare = DepthCompare::Greater;
  revz.depth_mapping = DepthMapping::ZeroToOne;
  revz.clear_depth = 0.0f;
  check_case("reverse_z_zero_to_one", mesh_gm, std::span<const Mat4>(&mvp_id, 1), std::span<const Viewport>(&vp64, 1), {64, 64}, 3, revz, 0);

  // 3. RayPlane mode
  RasterizeOptions ray_opts = peel_opts;
  ray_opts.geometry_mode = GeometryMode::RayPlane;
  check_case("ray_plane", mesh_gm, std::span<const Mat4>(&mvp_id, 1), std::span<const Viewport>(&vp64, 1), {64, 64}, 2, ray_opts, 0);

  // 4. Near-plane clipping parity + GPU-resident ping-pong helper parity
  const std::vector<float> clip_pos = {
      -0.8f, -0.7f, -0.5f,
       0.8f, -0.7f, -0.5f,
       0.8f,  0.7f,  1.2f,
      -0.8f,  0.7f,  1.2f,
      -0.6f, -0.5f,  0.8f,
       0.6f, -0.5f,  0.8f,
       0.0f,  0.6f,  0.8f};
  const std::vector<uint32_t> clip_idx = {0, 1, 2, 0, 2, 3, 4, 5, 6};
  MeshView mesh_clip{clip_pos, clip_idx};
  Mat4 p_mvp{};
  p_mvp[0] = 1.2f; p_mvp[5] = 1.2f; p_mvp[10] = 0.5f; p_mvp[11] = 1.0f; p_mvp[14] = -0.2f; p_mvp[15] = 0.6f;
  RasterizeOptions clip_opts = peel_opts;
  clip_opts.clip_near_plane = true;
  clip_opts.near_w_epsilon = 0.05f;
  check_case("near_clip", mesh_clip, std::span<const Mat4>(&p_mvp, 1), std::span<const Viewport>(&vp64, 1), {64, 64}, 2, clip_opts, 2);

  // Near-clip quad split with index ordering i2 < i0 < i1 (no interior diagonal pinhole & CPU/D3D12 parity)
  const std::vector<float> clip_single_pos = {
      -0.8f,  0.7f,  1.2f,
      -0.8f, -0.7f, -0.6f,
       0.8f,  0.7f,  1.2f};
  const std::vector<uint32_t> clip_single_idx = {1, 2, 0};
  MeshView mesh_clip_single{clip_single_pos, clip_single_idx};
  check_case("near_clip_i2_lt_i0_lt_i1", mesh_clip_single, std::span<const Mat4>(&p_mvp, 1), std::span<const Viewport>(&vp64, 1), {64, 64}, 2, clip_opts, 1);

  // 5. GPU-resident rasterize_layers_gpu & rasterize_peel_layer_gpu exact parity
  constexpr Resolution res64{64, 64};
  auto d_pos = d3d12::DeviceBuffer::from_span(ctx, mesh_gm.positions);
  auto d_idx = d3d12::DeviceBuffer::from_span(ctx, mesh_gm.indices);
  ASSERT_TRUE(d_pos && d_idx);
  d3d12::GpuMeshView gmesh{&(*d_pos), &(*d_idx), mesh_gm.num_vertices(), mesh_gm.num_triangles()};
  std::vector<d3d12::DeviceBuffer> gpu_layer_bufs;
  for (int k = 0; k < 3; ++k)
  {
    auto b = d3d12::DeviceBuffer::create(ctx, res64.num_pixels() * sizeof(GeometryPixel));
    ASSERT_TRUE(b.has_value());
    gpu_layer_bufs.push_back(std::move(*b));
  }
  ASSERT_TRUE(d3d12::rasterize_layers_gpu(ctx, gmesh, mvp_id, res64, 3, gpu_layer_bufs, peel_opts).has_value());

  auto d_geom_step = d3d12::DeviceBuffer::create(ctx, res64.num_pixels() * sizeof(GeometryPixel));
  auto d_di_a = d3d12::DeviceBuffer::create(ctx, res64.num_pixels() * sizeof(uint64_t));
  auto d_di_b = d3d12::DeviceBuffer::create(ctx, res64.num_pixels() * sizeof(uint64_t));
  ASSERT_TRUE(d_geom_step && d_di_a && d_di_b);
  for (int k = 0; k < 3; ++k)
  {
    d3d12::DeviceBuffer &cur = (k & 1) ? *d_di_b : *d_di_a;
    const d3d12::DeviceBuffer *prev = (k > 0) ? ((k & 1) ? &(*d_di_a) : &(*d_di_b)) : nullptr;
    ASSERT_TRUE(d3d12::rasterize_peel_layer_gpu(ctx, gmesh, mvp_id, res64, *d_geom_step, cur, prev, peel_opts).has_value());

    std::vector<GeometryPixel> a(res64.num_pixels()), b(res64.num_pixels());
    ASSERT_TRUE(gpu_layer_bufs[k].download_bytes(ctx, std::as_writable_bytes(std::span<GeometryPixel>(a))).has_value());
    ASSERT_TRUE(d_geom_step->download_bytes(ctx, std::as_writable_bytes(std::span<GeometryPixel>(b))).has_value());
    for (std::size_t i = 0; i < res64.num_pixels(); ++i)
    {
      EXPECT_EQ(a[i].tri_id, b[i].tri_id);
      EXPECT_EQ(std::bit_cast<uint32_t>(a[i].depth), std::bit_cast<uint32_t>(b[i].depth));
    }
  }
}

TEST(DepthPeelingTest, D3D12HardwareAndWarpParity)
{
  auto hw_res = d3d12::Context::create();
  ASSERT_TRUE(hw_res.has_value()) << hw_res.error().message;
  verify_d3d12_peeling_parity(*hw_res);

  d3d12::ContextOptions warp_opts{};
  warp_opts.preference = d3d12::AdapterPreference::ForceWarp;
  auto warp_res = d3d12::Context::create(warp_opts);
  ASSERT_TRUE(warp_res.has_value()) << warp_res.error().message;
  verify_d3d12_peeling_parity(*warp_res);
}

#endif // BARYGRAD_HAS_D3D12

} // namespace
