#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"
#include "core/scratch_internal.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

[[nodiscard]] Result<std::vector<Viewport>> resolve_geom_viewports(
    const GeometryBuffer &geom,
    std::size_t expected_cams)
{
  if (expected_cams != 1)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "Expected 1 camera"});
  if (!geom.viewports.empty())
  {
    if (geom.viewports.size() != 1)
    {
      return std::unexpected(Error{
          ErrorCode::DimensionMismatch,
          "GeometryBuffer has multiple viewports; use the multi-camera overload"});
    }
    return geom.viewports;
  }
  return std::vector<Viewport>{Viewport{0, 0, geom.resolution.width, geom.resolution.height}};
}

struct SilhouetteEdgeInfo
{
  uint32_t va = 0;
  uint32_t vb = 0;
  float f_p = 0.0f;
  float f_q = 0.0f;
  float edge_len = 0.0f;
  bool valid = false;
};

[[nodiscard]] SilhouetteEdgeInfo find_silhouette_edge(
    float px, float py, float qx, float qy,
    uint32_t tri_id_p, uint32_t tri_id_q,
    std::span<const uint32_t> indices,
    const std::vector<Vec2> &scr) noexcept
{
  SilhouetteEdgeInfo best{};
  float best_score = 1e30f;

  auto try_edge = [&](uint32_t va, uint32_t vb)
  {
    const float ax = scr[va][0], ay = scr[va][1];
    const float bx = scr[vb][0], by = scr[vb][1];
    const float ex = bx - ax, ey = by - ay;
    const float fp_raw = (px - ax) * ey - (py - ay) * ex;
    const float fq_raw = (qx - ax) * ey - (qy - ay) * ex;
    if (fp_raw * fq_raw >= 0.0f)
      return;

    const float elen2 = ex * ex + ey * ey;
    if (elen2 < kEpsSilhouette * kEpsSilhouette)
      return;
    const float elen = std::sqrt(elen2);
    const float inv_elen = 1.0f / elen;
    const float fp = fp_raw * inv_elen;
    const float fq = fq_raw * inv_elen;
    const float fm = 0.5f * std::fabs(fp + fq);

    if (fm < best_score)
    {
      best.va = va;
      best.vb = vb;
      best.f_p = fp;
      best.f_q = fq;
      best.edge_len = elen;
      best.valid = true;
      best_score = fm;
    }
  };

  auto check_tri = [&](uint32_t tri_id)
  {
    if (tri_id == 0)
      return;
    const std::size_t ti = static_cast<std::size_t>(tri_id - 1);
    const uint32_t v0 = indices[3 * ti + 0];
    const uint32_t v1 = indices[3 * ti + 1];
    const uint32_t v2 = indices[3 * ti + 2];
    try_edge(v0, v1);
    try_edge(v1, v2);
    try_edge(v2, v0);
  };

  check_tri(tri_id_p);
  check_tri(tri_id_q);
  return best;
}

// ── Silhouette boundary overhang & 2-triangle intersection gradients ──────

struct EdgeGradTri
{
  std::array<uint32_t, 3> vidx{};
  std::array<Vec3, 3> xyz{};
  std::array<Vec2, 3> pixxy{};
  std::array<float, 3> pixz{};
  std::array<float, 3> hw{};
};

[[nodiscard]] bool build_edgegrad_tri(
    uint32_t tri_id_1based,
    const MeshView &mesh,
    const Mat4 &w2p,
    EdgeGradTri &out) noexcept
{
  if (tri_id_1based == 0)
    return false;
  const std::size_t ti = static_cast<std::size_t>(tri_id_1based - 1);
  for (int k = 0; k < 3; ++k)
  {
    const uint32_t vi = mesh.indices[3 * ti + static_cast<std::size_t>(k)];
    out.vidx[static_cast<std::size_t>(k)] = vi;
    out.xyz[static_cast<std::size_t>(k)] = Vec3{
        mesh.positions[3 * vi + 0],
        mesh.positions[3 * vi + 1],
        mesh.positions[3 * vi + 2]};
    const Vec4 c = apply_mvp(
        Vec4{out.xyz[static_cast<std::size_t>(k)][0],
             out.xyz[static_cast<std::size_t>(k)][1],
             out.xyz[static_cast<std::size_t>(k)][2],
             1.0f},
        w2p);
    if (std::fabs(c[3]) <= 1e-12f || !std::isfinite(c[3]))
      return false;
    const float inv_w = 1.0f / c[3];
    out.pixxy[static_cast<std::size_t>(k)] = Vec2{c[0] * inv_w, c[1] * inv_w};
    out.pixz[static_cast<std::size_t>(k)] = c[2] * inv_w;
    out.hw[static_cast<std::size_t>(k)] = c[3];
  }
  return true;
}

[[nodiscard]] bool tri_barycentric_pix(const EdgeGradTri &t, const Vec2 &pix, Vec3 &out_b) noexcept
{
  const Vec2 &p0 = t.pixxy[0];
  const Vec2 &p1 = t.pixxy[1];
  const Vec2 &p2 = t.pixxy[2];
  const float two_a = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
  if (std::fabs(two_a) <= 1e-20f)
    return false;
  const float inv = 1.0f / two_a;
  out_b[0] = ((p1[0] - pix[0]) * (p2[1] - pix[1]) - (p1[1] - pix[1]) * (p2[0] - pix[0])) * inv;
  out_b[1] = ((p2[0] - pix[0]) * (p0[1] - pix[1]) - (p2[1] - pix[1]) * (p0[0] - pix[0])) * inv;
  out_b[2] = ((p0[0] - pix[0]) * (p1[1] - pix[1]) - (p0[1] - pix[1]) * (p1[0] - pix[0])) * inv;
  return std::isfinite(out_b[0]) && std::isfinite(out_b[1]) && std::isfinite(out_b[2]);
}

[[nodiscard]] bool tri_is_inside(const EdgeGradTri &t, const Vec2 &pix) noexcept
{
  Vec3 b{};
  if (!tri_barycentric_pix(t, pix, b))
    return false;
  return b[0] >= 0.0f && b[1] >= 0.0f && b[2] >= 0.0f;
}

[[nodiscard]] bool tri_barycentric_world(const EdgeGradTri &t, const Vec2 &pix, Vec3 &out_bw) noexcept
{
  Vec3 b{};
  if (!tri_barycentric_pix(t, pix, b))
    return false;
  const float q0 = b[0] / t.hw[0];
  const float q1 = b[1] / t.hw[1];
  const float q2 = b[2] / t.hw[2];
  const float sum = q0 + q1 + q2;
  if (!std::isfinite(sum) || std::fabs(sum) <= 1e-20f)
    return false;
  const float inv_sum = 1.0f / sum;
  out_bw = Vec3{q0 * inv_sum, q1 * inv_sum, q2 * inv_sum};
  return std::isfinite(out_bw[0]) && std::isfinite(out_bw[1]) && std::isfinite(out_bw[2]);
}

[[nodiscard]] Vec3 tri_world_pos(const EdgeGradTri &t, const Vec3 &b) noexcept
{
  return Vec3{
      b[0] * t.xyz[0][0] + b[1] * t.xyz[1][0] + b[2] * t.xyz[2][0],
      b[0] * t.xyz[0][1] + b[1] * t.xyz[1][1] + b[2] * t.xyz[2][1],
      b[0] * t.xyz[0][2] + b[1] * t.xyz[1][2] + b[2] * t.xyz[2][2]};
}

[[nodiscard]] bool tri_unormal_pix(const EdgeGradTri &t, Vec3 &out_n) noexcept
{
  const Vec3 p0{t.pixxy[0][0], t.pixxy[0][1], t.pixz[0]};
  const Vec3 p1{t.pixxy[1][0], t.pixxy[1][1], t.pixz[1]};
  const Vec3 p2{t.pixxy[2][0], t.pixxy[2][1], t.pixz[2]};
  const Vec3 e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  const Vec3 e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
  const Vec3 c = vec3_cross(e1, e2);
  const float len = std::sqrt(vec3_dot(c, c));
  if (len <= 1e-12f || !std::isfinite(len))
    return false;
  const float inv = 1.0f / len;
  out_n = Vec3{c[0] * inv, c[1] * inv, c[2] * inv};
  return true;
}

[[nodiscard]] bool w2p_jacobian_transpose_mul(
    const Mat4 &w2p,
    const Vec3 &xyz,
    const Vec3 &g_pix,
    Vec3 &out_g_world) noexcept
{
  const Vec4 c = apply_mvp(Vec4{xyz[0], xyz[1], xyz[2], 1.0f}, w2p);
  if (std::fabs(c[3]) <= 1e-12f || !std::isfinite(c[3]))
    return false;
  const float inv_w = 1.0f / c[3];
  const float q0 = c[0] * inv_w;
  const float q1 = c[1] * inv_w;
  const float q2 = c[2] * inv_w;
  for (int col = 0; col < 3; ++col)
  {
    const float j0 = (w2p[static_cast<std::size_t>(col * 4 + 0)] - q0 * w2p[static_cast<std::size_t>(col * 4 + 3)]) * inv_w;
    const float j1 = (w2p[static_cast<std::size_t>(col * 4 + 1)] - q1 * w2p[static_cast<std::size_t>(col * 4 + 3)]) * inv_w;
    const float j2 = (w2p[static_cast<std::size_t>(col * 4 + 2)] - q2 * w2p[static_cast<std::size_t>(col * 4 + 3)]) * inv_w;
    out_g_world[static_cast<std::size_t>(col)] = j0 * g_pix[0] + j1 * g_pix[1] + j2 * g_pix[2];
  }
  return true;
}

void scatter_tri_world_grad(
    const EdgeGradTri &tri,
    const Vec3 &b,
    const Vec3 &g_world,
    std::vector<float> &acc_pos) noexcept
{
  for (int k = 0; k < 3; ++k)
  {
    const uint32_t vi = tri.vidx[static_cast<std::size_t>(k)];
    acc_pos[3 * vi + 0] += b[static_cast<std::size_t>(k)] * g_world[0];
    acc_pos[3 * vi + 1] += b[static_cast<std::size_t>(k)] * g_world[1];
    acc_pos[3 * vi + 2] += b[static_cast<std::size_t>(k)] * g_world[2];
  }
}

void scatter_overhang_grad(
    const EdgeGradTri &tri,
    const Vec2 &pix_center,
    const Mat4 &w2p,
    const Vec3 &g_pix,
    std::vector<float> &acc_pos) noexcept
{
  Vec3 b{};
  if (!tri_barycentric_world(tri, pix_center, b))
    return;
  const Vec3 xyz = tri_world_pos(tri, b);
  Vec3 g_world{};
  if (!w2p_jacobian_transpose_mul(w2p, xyz, g_pix, g_world))
    return;
  scatter_tri_world_grad(tri, b, g_world, acc_pos);
}

void scatter_intersection_grad(
    const EdgeGradTri &tri0,
    const EdgeGradTri &tri1,
    const Vec2 &pix0,
    const Vec2 &pix1,
    const Mat4 &w2p,
    int axis,
    float dldpa,
    std::vector<float> &acc_pos) noexcept
{
  Vec3 n0{}, n1{};
  if (!tri_unormal_pix(tri0, n0) || !tri_unormal_pix(tri1, n1))
    return;

  const float denom = n0[static_cast<std::size_t>(axis)] * n1[2] - n0[2] * n1[static_cast<std::size_t>(axis)];
  const float norm0 = std::hypot(n0[static_cast<std::size_t>(axis)], n0[2]);
  const float norm1 = std::hypot(n1[static_cast<std::size_t>(axis)], n1[2]);
  const float scale = norm0 * norm1;
  if (!std::isfinite(denom) || scale == 0.0f || std::fabs(denom) <= 1e-6f * scale)
    return;

  Vec3 b0{}, b1{};
  if (!tri_barycentric_world(tri0, pix0, b0) || !tri_barycentric_world(tri1, pix1, b1))
    return;

  const Vec3 xyz0 = tri_world_pos(tri0, b0);
  const Vec3 xyz1 = tri_world_pos(tri1, b1);

  const float c0 = n1[2] / denom;
  const float c1 = -n0[2] / denom;

  Vec3 gw0{}, gw1{};
  if (w2p_jacobian_transpose_mul(w2p, xyz0, Vec3{dldpa * c0 * n0[0], dldpa * c0 * n0[1], dldpa * c0 * n0[2]}, gw0))
    scatter_tri_world_grad(tri0, b0, gw0, acc_pos);
  if (w2p_jacobian_transpose_mul(w2p, xyz1, Vec3{dldpa * c1 * n1[0], dldpa * c1 * n1[1], dldpa * c1 * n1[2]}, gw1))
    scatter_tri_world_grad(tri1, b1, gw1, acc_pos);
}

} // namespace

Result<void> antialias(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa,
    AntialiasMode mode)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, image.num_channels); !ok)
    return std::unexpected(ok.error());
  if (image.resolution.width != geom.resolution.width ||
      image.resolution.height != geom.resolution.height ||
      image.data.size() != image.resolution.num_pixels() * static_cast<std::size_t>(image.num_channels))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});

  const Resolution res = geom.resolution;
  const int C = image.num_channels;
  const std::size_t n_elems = res.num_pixels() * static_cast<std::size_t>(C);
  out_aa.resolution = res;
  out_aa.num_channels = C;
  out_aa.data.resize(n_elems);

  if (mode == AntialiasMode::EdgeGradPassthrough ||
      mesh.num_vertices() == 0 ||
      mesh.num_triangles() == 0)
  {
    std::memcpy(out_aa.data.data(), image.data.data(), n_elems * sizeof(float));
    return {};
  }

  const std::size_t W = static_cast<std::size_t>(res.width);
  const std::size_t Cu = static_cast<std::size_t>(C);
  const bool single_full_vp =
      (mvps.size() == 1 && viewports[0].x == 0 && viewports[0].y == 0 &&
       viewports[0].width == res.width && viewports[0].height == res.height);
  if (!single_full_vp)
    std::memcpy(out_aa.data.data(), image.data.data(), n_elems * sizeof(float));

  ProjectedVertices proj;
  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    project_vertices_viewport_into(mesh, mvps[cam], vp, geom.options, proj);

    // 1-pass row-strip scan: each chunk [ly_begin, ly_end) owns writes to out_aa in its rows.
    // Vertical pairs originating at row (ly_begin - 1) seed row ly_begin without cross-thread writes.
    parallel_for(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end)
    {
      if (ly_begin >= ly_end || vp.width <= 0)
        return;

      const GeometryPixel * __restrict gp = geom.pixels.data();
      const float * __restrict src_img = image.data.data();
      float * __restrict dst_img = out_aa.data.data();

      std::vector<float> v_down_buf(static_cast<std::size_t>(vp.width) * Cu, 0.0f);
      std::vector<uint8_t> v_down_active(static_cast<std::size_t>(vp.width), 0u);

      if (ly_begin > 0)
      {
        const int py = vp.y + static_cast<int>(ly_begin - 1);
        const std::size_t row = static_cast<std::size_t>(py) * W;
        for (int lx = 0; lx < vp.width; ++lx)
        {
          const int px = vp.x + lx;
          const std::size_t idx_p = row + static_cast<std::size_t>(px);
          const std::size_t idx_q = idx_p + W;
          const uint32_t tp = gp[idx_p].tri_id;
          const uint32_t tq = gp[idx_q].tri_id;
          if (tp == tq)
            continue;
          const auto edge = find_silhouette_edge(
              static_cast<float>(px), static_cast<float>(py),
              static_cast<float>(px), static_cast<float>(py + 1),
              tp, tq, mesh.indices, proj.scr);
          if (!edge.valid)
            continue;
          const float s = edge.f_p - edge.f_q;
          const float t = edge.f_p / s;
          const float alpha_q = std::max(0.0f, t - 0.5f);
          if (alpha_q <= 0.0f)
            continue;
          v_down_active[static_cast<std::size_t>(lx)] = 1u;
          const std::size_t base_p = idx_p * Cu;
          const std::size_t base_q = idx_q * Cu;
          float * __restrict vd = v_down_buf.data() + static_cast<std::size_t>(lx) * Cu;
          for (std::size_t c = 0; c < Cu; ++c)
            vd[c] = alpha_q * (src_img[base_p + c] - src_img[base_q + c]);
        }
      }
      for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
      {
        const int py = vp.y + static_cast<int>(ly);
        const std::size_t row = static_cast<std::size_t>(py) * W;
        const std::size_t row_elem_start = (row + static_cast<std::size_t>(vp.x)) * Cu;
        if (single_full_vp)
          std::memcpy(dst_img + row_elem_start, src_img + row_elem_start, static_cast<std::size_t>(vp.width) * Cu * sizeof(float));

        for (int lx = 0; lx < vp.width; ++lx)
        {
          const int px = vp.x + lx;
          const std::size_t idx_p = row + static_cast<std::size_t>(px);
          const std::size_t base_p = idx_p * Cu;
          const uint32_t tp = gp[idx_p].tri_id;

          if (v_down_active[static_cast<std::size_t>(lx)] != 0u)
          {
            const float * __restrict vd = v_down_buf.data() + static_cast<std::size_t>(lx) * Cu;
            for (std::size_t c = 0; c < Cu; ++c)
              dst_img[base_p + c] += vd[c];
            v_down_active[static_cast<std::size_t>(lx)] = 0u;
          }

          if (lx + 1 < vp.width)
          {
            const std::size_t idx_r = idx_p + 1;
            const uint32_t tr = gp[idx_r].tri_id;
            if (tp != tr)
            {
              const auto edge = find_silhouette_edge(
                  static_cast<float>(px), static_cast<float>(py),
                  static_cast<float>(px + 1), static_cast<float>(py),
                  tp, tr, mesh.indices, proj.scr);
              if (edge.valid)
              {
                const float s = edge.f_p - edge.f_q;
                const float t = edge.f_p / s;
                const float alpha_p = std::max(0.0f, 0.5f - t);
                const float alpha_q = std::max(0.0f, t - 0.5f);
                const std::size_t base_r = idx_r * Cu;
                for (std::size_t c = 0; c < Cu; ++c)
                {
                  const float diff = src_img[base_r + c] - src_img[base_p + c];
                  dst_img[base_p + c] += alpha_p * diff;
                  dst_img[base_r + c] -= alpha_q * diff;
                }
              }
            }
          }

          if (static_cast<int>(ly) + 1 < vp.height)
          {
            const std::size_t idx_d = idx_p + W;
            const uint32_t td = gp[idx_d].tri_id;
            if (tp != td)
            {
              const auto edge = find_silhouette_edge(
                  static_cast<float>(px), static_cast<float>(py),
                  static_cast<float>(px), static_cast<float>(py + 1),
                  tp, td, mesh.indices, proj.scr);
              if (edge.valid)
              {
                const float s = edge.f_p - edge.f_q;
                const float t = edge.f_p / s;
                const float alpha_p = std::max(0.0f, 0.5f - t);
                const float alpha_q = std::max(0.0f, t - 0.5f);
                const std::size_t base_d = idx_d * Cu;
                const bool propagate_down = (ly + 1 < ly_end) && (alpha_q > 0.0f);
                float * __restrict vd = v_down_buf.data() + static_cast<std::size_t>(lx) * Cu;
                if (propagate_down)
                  v_down_active[static_cast<std::size_t>(lx)] = 1u;
                for (std::size_t c = 0; c < Cu; ++c)
                {
                  const float diff = src_img[base_d + c] - src_img[base_p + c];
                  dst_img[base_p + c] += alpha_p * diff;
                  if (propagate_down)
                    vd[c] = -alpha_q * diff;
                }
              }
            }
          }
        }
      }
    }, 16);
  }

  return {};
}

Result<void> antialias(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa,
    AntialiasMode mode)
{
  auto vps = resolve_geom_viewports(geom, 1);
  if (!vps)
    return std::unexpected(vps.error());
  return antialias(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      image,
      out_aa,
      mode);
}

Result<void> antialias_backward(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions,
    AntialiasMode mode)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = validate_antialias_mode(mode); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, image.num_channels); !ok)
    return std::unexpected(ok.error());

  const Resolution res = geom.resolution;
  const int C = image.num_channels;
  const std::size_t n_elems = res.num_pixels() * static_cast<std::size_t>(C);
  const std::size_t nv = mesh.num_vertices();

  if (C <= 0 || image.data.size() != n_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});
  const bool write_img = !dL_d_image.empty();
  const bool write_pos = !dL_d_positions.empty();
  if (dL_d_aa.size() < n_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_aa span too small"});
  if (write_img && dL_d_image.size() < n_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});
  if (write_pos && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  const bool single_full_vp =
      (mvps.size() == 1 && viewports[0].x == 0 && viewports[0].y == 0 &&
       viewports[0].width == res.width && viewports[0].height == res.height);

  // Pass-through initialization (defer per-row memcpy when single full viewport in AnalyticalBlend)
  if (write_img && (mode == AntialiasMode::EdgeGradPassthrough || !single_full_vp || nv == 0 || mesh.num_triangles() == 0))
    std::memcpy(dL_d_image.data(), dL_d_aa.data(), n_elems * sizeof(float));

  if (nv == 0 || mesh.num_triangles() == 0 || (!write_img && !write_pos))
    return {};
  const std::size_t W = static_cast<std::size_t>(res.width);
  const std::size_t Cu = static_cast<std::size_t>(C);
  const std::size_t n_threads = parallel_num_threads();

  if (mode == AntialiasMode::EdgeGradPassthrough)
  {
    if (!write_pos)
      return {};

    static CpuGradScratchPool edge_pos_pool;
    CpuGradScratchPool::Lease pos_lease(edge_pos_pool, n_threads, nv, 3);

    const float off_x = geom.options.sample_offset_x;
    const float off_y = geom.options.sample_offset_y;

    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const Viewport &vp = viewports[cam];
      const Mat4 w2p = build_world_to_local_pix(mvps[cam], vp, geom.options);

      auto eval_edge = [&](std::size_t idx0, std::size_t idx1, const Vec2 &pix0, const Vec2 &pix1, int axis, CpuGradScratchPool::ThreadBuffer &slot)
      {
        const uint32_t itri0 = geom.pixels[idx0].tri_id;
        const uint32_t itri1 = geom.pixels[idx1].tri_id;
        if (itri0 == itri1)
          return;

        EdgeGradTri tri0{}, tri1{};
        const bool has0 = build_edgegrad_tri(itri0, mesh, w2p, tri0);
        const bool has1 = build_edgegrad_tri(itri1, mesh, w2p, tri1);
        if (itri0 != 0 && !has0)
          return;
        if (itri1 != 0 && !has1)
          return;

        const bool pix0_in_tri1 = has1 ? tri_is_inside(tri1, pix0) : true;
        const bool pix1_in_tri0 = has0 ? tri_is_inside(tri0, pix1) : true;
        if (!pix0_in_tri1 && !pix1_in_tri0)
          return;

        float dldpa = 0.0f;
        const std::size_t base0 = idx0 * Cu;
        const std::size_t base1 = idx1 * Cu;
        for (std::size_t c = 0; c < Cu; ++c)
          dldpa += 0.5f * (dL_d_aa[base0 + c] + dL_d_aa[base1 + c]) * (image.data[base0 + c] - image.data[base1 + c]);
        if (dldpa == 0.0f || !std::isfinite(dldpa))
          return;

        auto &acc = slot.buf;
        if (pix0_in_tri1 && pix1_in_tri0)
        {
          if (itri0 == 0 || itri1 == 0)
            return;
          slot.mark_tri(tri0.vidx[0], tri0.vidx[1], tri0.vidx[2]);
          slot.mark_tri(tri1.vidx[0], tri1.vidx[1], tri1.vidx[2]);
          scatter_intersection_grad(tri0, tri1, pix0, pix1, w2p, axis, dldpa, acc);
        }
        else if (pix1_in_tri0)
        {
          slot.mark_tri(tri1.vidx[0], tri1.vidx[1], tri1.vidx[2]);
          const Vec3 g_pix = (axis == 0) ? Vec3{dldpa, 0.0f, 0.0f} : Vec3{0.0f, dldpa, 0.0f};
          scatter_overhang_grad(tri1, pix1, w2p, g_pix, acc);
        }
        else
        {
          slot.mark_tri(tri0.vidx[0], tri0.vidx[1], tri0.vidx[2]);
          const Vec3 g_pix = (axis == 0) ? Vec3{dldpa, 0.0f, 0.0f} : Vec3{0.0f, dldpa, 0.0f};
          scatter_overhang_grad(tri0, pix0, w2p, g_pix, acc);
        }
      };

      parallel_for_indexed(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end, std::size_t tid)
      {
        auto &slot = pos_lease.slot(tid);
        for (std::size_t ly_u = ly_begin; ly_u < ly_end; ++ly_u)
        {
          const int ly = static_cast<int>(ly_u);
          const std::size_t py = static_cast<std::size_t>(vp.y + ly);
          const std::size_t row = py * W;
          for (int lx = 0; lx < vp.width; ++lx)
          {
            const std::size_t idx0 = row + static_cast<std::size_t>(vp.x + lx);
            const Vec2 p0{static_cast<float>(lx) + off_x, static_cast<float>(ly) + off_y};
            if (lx + 1 < vp.width)
            {
              const Vec2 p1{static_cast<float>(lx + 1) + off_x, static_cast<float>(ly) + off_y};
              eval_edge(idx0, idx0 + 1, p0, p1, 0, slot);
            }
            if (ly + 1 < vp.height)
            {
              const Vec2 p1{static_cast<float>(lx) + off_x, static_cast<float>(ly + 1) + off_y};
              eval_edge(idx0, idx0 + W, p0, p1, 1, slot);
            }
          }
        }
      }, 16);
    }

    pos_lease.accumulate_and_clear(dL_d_positions.first(nv * 3), 3);
    return {};
  }

  // AnalyticalBlend backward: 1-pass row-strip scan + CpuGradScratchPool(clip4)
  static CpuGradScratchPool aa_clip_pool;
  ProjectedVertices proj;

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Mat4 &mvp = mvps[cam];
    const Viewport &vp = viewports[cam];
    project_vertices_viewport_into(mesh, mvp, vp, geom.options, proj);
    const float half_w = 0.5f * static_cast<float>(vp.width);
    const float half_h = (geom.options.y_direction == YDirection::Down ? -0.5f : 0.5f) * static_cast<float>(vp.height);

    std::optional<CpuGradScratchPool::Lease> clip_lease;
    if (write_pos)
      clip_lease.emplace(aa_clip_pool, n_threads, nv, 4);

    parallel_for_indexed(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end, std::size_t tid)
    {
      if (ly_begin >= ly_end || vp.width <= 0)
        return;

      const GeometryPixel * __restrict gp = geom.pixels.data();
      const float * __restrict img_ptr = image.data.data();
      const float * __restrict d_aa_ptr = dL_d_aa.data();
      float * __restrict d_img_ptr = write_img ? dL_d_image.data() : nullptr;
      auto *clip_slot = clip_lease ? &clip_lease->slot(tid) : nullptr;
      float * __restrict acc_clip = clip_slot ? clip_slot->buf.data() : nullptr;

      std::vector<float> v_down_buf;
      std::vector<uint8_t> v_down_active;
      if (write_img)
      {
        v_down_buf.assign(static_cast<std::size_t>(vp.width) * Cu, 0.0f);
        v_down_active.assign(static_cast<std::size_t>(vp.width), 0u);
        if (ly_begin > 0)
        {
          const int py = vp.y + static_cast<int>(ly_begin - 1);
          const std::size_t row = static_cast<std::size_t>(py) * W;
          for (int lx = 0; lx < vp.width; ++lx)
          {
            const int px = vp.x + lx;
            const std::size_t idx_p = row + static_cast<std::size_t>(px);
            const std::size_t idx_q = idx_p + W;
            const uint32_t tp = gp[idx_p].tri_id;
            const uint32_t tq = gp[idx_q].tri_id;
            if (tp == tq)
              continue;
            const auto edge = find_silhouette_edge(
                static_cast<float>(px), static_cast<float>(py),
                static_cast<float>(px), static_cast<float>(py + 1),
                tp, tq, mesh.indices, proj.scr);
            if (!edge.valid)
              continue;
            const float s = edge.f_p - edge.f_q;
            const float t = edge.f_p / s;
            const float alpha_p = std::max(0.0f, 0.5f - t);
            const float alpha_q = std::max(0.0f, t - 0.5f);
            if (alpha_p == 0.0f && alpha_q == 0.0f)
              continue;
            v_down_active[static_cast<std::size_t>(lx)] = 1u;
            const std::size_t base_p = idx_p * Cu;
            const std::size_t base_q = idx_q * Cu;
            float * __restrict vd = v_down_buf.data() + static_cast<std::size_t>(lx) * Cu;
            for (std::size_t c = 0; c < Cu; ++c)
              vd[c] = alpha_p * d_aa_ptr[base_p + c] - alpha_q * d_aa_ptr[base_q + c];
          }
        }
      }

      auto eval_pair = [&](int px, int py, int nx, int ny, std::size_t idx_p, std::size_t idx_q,
                           bool write_p_img, bool write_q_img, float *q_buf_out, uint8_t *q_active_out)
      {
        const uint32_t tp = gp[idx_p].tri_id;
        const uint32_t tq = gp[idx_q].tri_id;
        if (tp == tq)
          return;

        const float fpx = static_cast<float>(px);
        const float fpy = static_cast<float>(py);
        const float fqx = static_cast<float>(nx);
        const float fqy = static_cast<float>(ny);
        const auto edge = find_silhouette_edge(fpx, fpy, fqx, fqy, tp, tq, mesh.indices, proj.scr);
        if (!edge.valid)
          return;

        const float s = edge.f_p - edge.f_q;
        const float t = edge.f_p / s;
        const float alpha_p = std::max(0.0f, 0.5f - t);
        const float alpha_q = std::max(0.0f, t - 0.5f);

        const std::size_t base_p = idx_p * Cu;
        const std::size_t base_q = idx_q * Cu;
        float dL_d_alpha_p = 0.0f;
        float dL_d_alpha_q = 0.0f;

        for (std::size_t c = 0; c < Cu; ++c)
        {
          const float dLp = d_aa_ptr[base_p + c];
          const float dLq = d_aa_ptr[base_q + c];
          if (write_p_img)
            d_img_ptr[base_p + c] += -alpha_p * dLp + alpha_q * dLq;
          if (write_q_img)
            d_img_ptr[base_q + c] += alpha_p * dLp - alpha_q * dLq;
          if (q_buf_out != nullptr)
            q_buf_out[c] = alpha_p * dLp - alpha_q * dLq;

          if (write_pos)
          {
            const float diff_qp = img_ptr[base_q + c] - img_ptr[base_p + c];
            dL_d_alpha_p += diff_qp * dLp;
            dL_d_alpha_q -= diff_qp * dLq;
          }
        }
        if (q_active_out != nullptr)
          *q_active_out = 1u;

        if (!write_pos)
          return;

        const float inv_s2 = 1.0f / (s * s);
        float dL_d_fp = 0.0f;
        float dL_d_fq = 0.0f;
        if (alpha_p > 0.0f)
        {
          dL_d_fp += dL_d_alpha_p * edge.f_q * inv_s2;
          dL_d_fq += -dL_d_alpha_p * edge.f_p * inv_s2;
        }
        if (alpha_q > 0.0f)
        {
          dL_d_fp += -dL_d_alpha_q * edge.f_q * inv_s2;
          dL_d_fq += dL_d_alpha_q * edge.f_p * inv_s2;
        }
        if (std::fabs(dL_d_fp) < 1e-20f && std::fabs(dL_d_fq) < 1e-20f)
          return;

        const uint32_t va = edge.va;
        const uint32_t vb = edge.vb;
        const float ax = proj.scr[va][0], ay = proj.scr[va][1];
        const float bx = proj.scr[vb][0], by = proj.scr[vb][1];
        const float ex = bx - ax, ey = by - ay;
        const float inv_L = 1.0f / edge.edge_len;
        const float inv_L2 = inv_L * inv_L;

        const float dfp_dax = (fpy - by) * inv_L + edge.f_p * ex * inv_L2;
        const float dfp_day = (bx - fpx) * inv_L + edge.f_p * ey * inv_L2;
        const float dfp_dbx = (ay - fpy) * inv_L - edge.f_p * ex * inv_L2;
        const float dfp_dby = (fpx - ax) * inv_L - edge.f_p * ey * inv_L2;
        const float dfq_dax = (fqy - by) * inv_L + edge.f_q * ex * inv_L2;
        const float dfq_day = (bx - fqx) * inv_L + edge.f_q * ey * inv_L2;
        const float dfq_dbx = (ay - fqy) * inv_L - edge.f_q * ex * inv_L2;
        const float dfq_dby = (fqx - ax) * inv_L - edge.f_q * ey * inv_L2;

        const uint32_t vids[2] = {va, vb};
        const float dL_dsx[2] = {
            dL_d_fp * dfp_dax + dL_d_fq * dfq_dax,
            dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx};
        const float dL_dsy[2] = {
            dL_d_fp * dfp_day + dL_d_fq * dfq_day,
            dL_d_fp * dfp_dby + dL_d_fq * dfq_dby};

        clip_slot->mark_index(va);
        clip_slot->mark_index(vb);
        for (int k = 0; k < 2; ++k)
        {
          const uint32_t vi = vids[k];
          const float cw = proj.clip[vi][3];
          if (!detail::is_valid_clip_w(cw, geom.options.clip_w_mode, mvp[11]))
            continue;
          const float inv_cw = 1.0f / cw;
          const float inv_cw2 = inv_cw * inv_cw;
          const std::size_t off = static_cast<std::size_t>(vi) * 4ULL;
          acc_clip[off + 0] += dL_dsx[k] * half_w * inv_cw;
          acc_clip[off + 1] += dL_dsy[k] * half_h * inv_cw;
          acc_clip[off + 3] += dL_dsx[k] * half_w * (-proj.clip[vi][0] * inv_cw2) +
                               dL_dsy[k] * half_h * (-proj.clip[vi][1] * inv_cw2);
        }
      };

      for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
      {
        const int py = vp.y + static_cast<int>(ly);
        const std::size_t row = static_cast<std::size_t>(py) * W;
        if (write_img && single_full_vp)
        {
          const std::size_t row_off = (row + static_cast<std::size_t>(vp.x)) * Cu;
          std::memcpy(d_img_ptr + row_off, d_aa_ptr + row_off, static_cast<std::size_t>(vp.width) * Cu * sizeof(float));
        }

        for (int lx = 0; lx < vp.width; ++lx)
        {
          const int px = vp.x + lx;
          const std::size_t idx_p = row + static_cast<std::size_t>(px);

          if (write_img && v_down_active[static_cast<std::size_t>(lx)] != 0u)
          {
            const std::size_t base_p = idx_p * Cu;
            const float * __restrict vd = v_down_buf.data() + static_cast<std::size_t>(lx) * Cu;
            for (std::size_t c = 0; c < Cu; ++c)
              d_img_ptr[base_p + c] += vd[c];
            v_down_active[static_cast<std::size_t>(lx)] = 0u;
          }

          if (lx + 1 < vp.width)
            eval_pair(px, py, px + 1, py, idx_p, idx_p + 1, write_img, write_img, nullptr, nullptr);

          if (static_cast<int>(ly) + 1 < vp.height)
          {
            const bool store_down = write_img && (ly + 1 < ly_end);
            float *q_buf = store_down ? (v_down_buf.data() + static_cast<std::size_t>(lx) * Cu) : nullptr;
            uint8_t *q_act = store_down ? &v_down_active[static_cast<std::size_t>(lx)] : nullptr;
            eval_pair(px, py, px, py + 1, idx_p, idx_p + W, write_img, false, q_buf, q_act);
          }
        }
      }
    }, 16);

    if (clip_lease)
    {
      float * __restrict out_p = dL_d_positions.data();
      clip_lease->consume_dirty(nv, 4, [&](std::size_t vi, const float *gc)
      {
        if (gc[0] == 0.0f && gc[1] == 0.0f && gc[2] == 0.0f && gc[3] == 0.0f)
          return;
        const Vec3 gm = apply_mvp_transpose_3(Vec4{gc[0], gc[1], gc[2], gc[3]}, mvp);
        out_p[3 * vi + 0] += gm[0];
        out_p[3 * vi + 1] += gm[1];
        out_p[3 * vi + 2] += gm[2];
      });
    }
  }

  return {};
}

Result<void> antialias_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions,
    AntialiasMode mode)
{
  auto vps = resolve_geom_viewports(geom, 1);
  if (!vps)
    return std::unexpected(vps.error());
  return antialias_backward(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      image,
      dL_d_aa,
      dL_d_image,
      dL_d_positions,
      mode);
}

} // namespace barygrad::cpu
