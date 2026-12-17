#pragma once

#include "barygrad/types.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace barygrad::detail
{

inline constexpr float kEpsDegen = 1e-7f;
inline constexpr float kEpsSilhouette = 1e-7f;

[[nodiscard]] inline Vec4 apply_mvp(const Vec4 &v, const Mat4 &m) noexcept
{
  // Column-major 4x4: m[col * 4 + row]
  Vec4 r{};
  for (std::size_t row = 0; row < 4; ++row)
  {
    r[row] = m[0 * 4 + row] * v[0] +
             m[1 * 4 + row] * v[1] +
             m[2 * 4 + row] * v[2] +
             m[3 * 4 + row] * v[3];
  }
  return r;
}

[[nodiscard]] inline Vec3 apply_mvp_transpose_3(const Vec4 &dL_dclip, const Mat4 &m) noexcept
{
  // (M^T * v)[d] = sum_j M(j, d) * v[j] = sum_j m[d * 4 + j] * v[j]
  Vec3 g{};
  for (std::size_t d = 0; d < 3; ++d)
  {
    g[d] = m[d * 4 + 0] * dL_dclip[0] +
           m[d * 4 + 1] * dL_dclip[1] +
           m[d * 4 + 2] * dL_dclip[2] +
           m[d * 4 + 3] * dL_dclip[3];
  }
  return g;
}

[[nodiscard]] inline Mat4 mul_mat4(const Mat4 &a, const Mat4 &b) noexcept
{
  Mat4 out{};
  for (std::size_t col = 0; col < 4; ++col)
  {
    for (std::size_t row = 0; row < 4; ++row)
    {
      double sum = 0.0;
      for (std::size_t k = 0; k < 4; ++k)
      {
        sum += static_cast<double>(a[k * 4 + row]) * static_cast<double>(b[col * 4 + k]);
      }
      out[col * 4 + row] = static_cast<float>(sum);
    }
  }
  return out;
}

[[nodiscard]] inline std::optional<Mat4> invert_mat4(const Mat4 &m) noexcept
{
  double a[4][8]{};
  for (int col = 0; col < 4; ++col)
  {
    for (int row = 0; row < 4; ++row)
    {
      a[row][col] = static_cast<double>(m[static_cast<std::size_t>(col * 4 + row)]);
      a[row][col + 4] = (row == col) ? 1.0 : 0.0;
    }
  }

  for (int i = 0; i < 4; ++i)
  {
    int pivot = i;
    double best = std::abs(a[i][i]);
    for (int r = i + 1; r < 4; ++r)
    {
      const double v = std::abs(a[r][i]);
      if (v > best)
      {
        best = v;
        pivot = r;
      }
    }
    if (!std::isfinite(best) || best < 1e-14)
      return std::nullopt;

    if (pivot != i)
    {
      for (int c = 0; c < 8; ++c)
        std::swap(a[i][c], a[pivot][c]);
    }

    const double inv_piv = 1.0 / a[i][i];
    for (int c = 0; c < 8; ++c)
      a[i][c] *= inv_piv;

    for (int r = 0; r < 4; ++r)
    {
      if (r == i)
        continue;
      const double factor = a[r][i];
      if (factor == 0.0)
        continue;
      for (int c = 0; c < 8; ++c)
        a[r][c] -= factor * a[i][c];
    }
  }

  Mat4 inv{};
  for (int col = 0; col < 4; ++col)
  {
    for (int row = 0; row < 4; ++row)
    {
      inv[static_cast<std::size_t>(col * 4 + row)] = static_cast<float>(a[row][col + 4]);
    }
  }
  return inv;
}

[[nodiscard]] inline Vec2 ndc_to_screen(const Vec2 &ndc, Resolution res) noexcept
{
  return Vec2{
      (ndc[0] + 1.0f) * 0.5f * static_cast<float>(res.width) - 0.5f,
      (ndc[1] + 1.0f) * 0.5f * static_cast<float>(res.height) - 0.5f};
}

[[nodiscard]] inline Vec2 ndc_to_viewport_screen(
    const Vec2 &ndc,
    const Viewport &vp,
    const RasterizeOptions &opts) noexcept
{
  const float sx = static_cast<float>(vp.x) +
                   (ndc[0] + 1.0f) * 0.5f * static_cast<float>(vp.width) -
                   opts.sample_offset_x;
  const float norm_y = (opts.y_direction == YDirection::Down)
                           ? (1.0f - ndc[1]) * 0.5f
                           : (ndc[1] + 1.0f) * 0.5f;
  const float sy = static_cast<float>(vp.y) +
                   norm_y * static_cast<float>(vp.height) -
                   opts.sample_offset_y;
  return Vec2{sx, sy};
}

[[nodiscard]] inline Vec2 pixel_to_ndc(
    int pi,
    int pj,
    const Viewport &vp,
    const RasterizeOptions &opts) noexcept
{
  const float lx = static_cast<float>(pi - vp.x) + opts.sample_offset_x;
  const float ly = static_cast<float>(pj - vp.y) + opts.sample_offset_y;
  const float ndc_x = 2.0f * lx / static_cast<float>(vp.width) - 1.0f;
  const float ndc_y = (opts.y_direction == YDirection::Down)
                          ? (1.0f - 2.0f * ly / static_cast<float>(vp.height))
                          : (2.0f * ly / static_cast<float>(vp.height) - 1.0f);
  return Vec2{ndc_x, ndc_y};
}

[[nodiscard]] inline Mat4 build_world_to_local_pix(
    const Mat4 &mvp,
    const Viewport &vp,
    const RasterizeOptions &opts) noexcept
{
  const float w = static_cast<float>(vp.width);
  const float h = static_cast<float>(vp.height);
  const float sx = 0.5f * w;
  const float sy = (opts.y_direction == YDirection::Down) ? (-0.5f * h) : (0.5f * h);
  const float ty = 0.5f * h;
  const Mat4 ndc2pix = {
      sx, 0.0f, 0.0f, 0.0f,
      0.0f, sy, 0.0f, 0.0f,
      0.0f, 0.0f, 0.5f, 0.0f,
      sx, ty, 0.5f, 1.0f};
  return mul_mat4(ndc2pix, mvp);
}

[[nodiscard]] inline bool is_valid_clip_w(
    float cw,
    ClipWMode mode,
    float m11) noexcept
{
  switch (mode)
  {
  case ClipWMode::Positive:
    return cw > 0.0f;
  case ClipWMode::Negative:
    return cw < 0.0f;
  case ClipWMode::MatrixSign:
    return (m11 == 0.0f) ? (std::fabs(cw) > 1e-12f) : (cw * m11 < 0.0f);
  }
  return false;
}

[[nodiscard]] inline float near_plane_dist(
    const Vec4 &c,
    ClipWMode mode,
    float m11,
    float near_w_eps) noexcept
{
  switch (mode)
  {
  case ClipWMode::Positive:
    return c[3] - near_w_eps;
  case ClipWMode::Negative:
    return -c[3] - near_w_eps;
  case ClipWMode::MatrixSign:
    return (m11 == 0.0f) ? 1.0f : (c[2] - m11 * c[3]);
  }
  return -1.0f;
}

[[nodiscard]] inline bool top_left_inside_edge(
    uint32_t va,
    uint32_t vb,
    const Vec2 &sa,
    const Vec2 &sb,
    float qx,
    float qy,
    float sgn,
    YDirection y_dir) noexcept
{
  const float raw = (va < vb)
                        ? ((qx - sa[0]) * (sb[1] - sa[1]) - (qy - sa[1]) * (sb[0] - sa[0]))
                        : -((qx - sb[0]) * (sa[1] - sb[1]) - (qy - sb[1]) * (sa[0] - sb[0]));
  const float f = sgn * raw;
  if (f > 0.0f)
    return true;
  if (f < 0.0f)
    return false;
  const float nx = sgn * (sb[1] - sa[1]);
  const float ny_down = (y_dir == YDirection::Up ? 1.0f : -1.0f) * sgn * (sb[0] - sa[0]);
  return (nx > 0.0f) || (nx == 0.0f && ny_down > 0.0f);
}

[[nodiscard]] inline bool ray_for_pixel_ndc(
    const Vec2 &ndc,
    const Mat4 &ndc2world,
    Vec3 &out_org,
    Vec3 &out_dir) noexcept
{
  const Vec4 c0 = apply_mvp(Vec4{ndc[0], ndc[1], 1.0f, 1.0f}, ndc2world);
  const Vec4 c1 = apply_mvp(Vec4{ndc[0], ndc[1], -1.0f, 1.0f}, ndc2world);
  if (std::fabs(c0[3]) <= 1e-12f || std::fabs(c1[3]) <= 1e-12f)
    return false;
  const float inv0 = 1.0f / c0[3];
  const float inv1 = 1.0f / c1[3];
  out_org = Vec3{c0[0] * inv0, c0[1] * inv0, c0[2] * inv0};
  out_dir = Vec3{c1[0] * inv1 - out_org[0], c1[1] * inv1 - out_org[1], c1[2] * inv1 - out_org[2]};
  return true;
}

[[nodiscard]] inline Vec3 vec3_cross(const Vec3 &a, const Vec3 &b) noexcept
{
  return Vec3{
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]};
}

[[nodiscard]] inline float vec3_dot(const Vec3 &a, const Vec3 &b) noexcept
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] inline bool ray_tri_plane_intersect(
    const Vec3 &p0,
    const Vec3 &p1,
    const Vec3 &p2,
    const Vec3 &ray_org,
    const Vec3 &ray_dir,
    float &out_t,
    float &out_u,
    float &out_v) noexcept
{
  const Vec3 e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  const Vec3 e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
  const Vec3 pvec = vec3_cross(ray_dir, e2);
  const float det = vec3_dot(e1, pvec);
  if (std::fabs(det) <= 1e-12f)
    return false;
  const float inv_det = 1.0f / det;
  const Vec3 s{ray_org[0] - p0[0], ray_org[1] - p0[1], ray_org[2] - p0[2]};
  out_u = vec3_dot(s, pvec) * inv_det;
  const Vec3 qvec = vec3_cross(s, e1);
  out_v = vec3_dot(ray_dir, qvec) * inv_det;
  out_t = vec3_dot(e2, qvec) * inv_det;
  return std::isfinite(out_t) && std::isfinite(out_u) && std::isfinite(out_v);
}

[[nodiscard]] inline bool ray_tri_plane_intersect_bwd(
    const Vec3 &p0,
    const Vec3 &p1,
    const Vec3 &p2,
    const Vec3 &ray_org,
    const Vec3 &ray_dir,
    float dL_dt,
    float dL_du,
    float dL_dv,
    Vec3 &out_d_p0,
    Vec3 &out_d_p1,
    Vec3 &out_d_p2) noexcept
{
  const Vec3 e1{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
  const Vec3 e2{p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
  const Vec3 c_u = vec3_cross(ray_dir, e2);
  const float det = vec3_dot(e1, c_u);
  if (std::fabs(det) <= 1e-12f)
    return false;
  const float inv_det = 1.0f / det;
  const Vec3 s{ray_org[0] - p0[0], ray_org[1] - p0[1], ray_org[2] - p0[2]};
  const float u = vec3_dot(s, c_u) * inv_det;
  const Vec3 qvec = vec3_cross(s, e1);
  const float v = vec3_dot(ray_dir, qvec) * inv_det;
  const float b0 = 1.0f - u - v;

  const Vec3 n = vec3_cross(e1, e2);
  const Vec3 c_v = vec3_cross(e1, ray_dir);

  const Vec3 lambda{
      (dL_dt * n[0] + dL_du * c_u[0] + dL_dv * c_v[0]) * inv_det,
      (dL_dt * n[1] + dL_du * c_u[1] + dL_dv * c_v[1]) * inv_det,
      (dL_dt * n[2] + dL_du * c_u[2] + dL_dv * c_v[2]) * inv_det};

  out_d_p0 = Vec3{-b0 * lambda[0], -b0 * lambda[1], -b0 * lambda[2]};
  out_d_p1 = Vec3{-u * lambda[0], -u * lambda[1], -u * lambda[2]};
  out_d_p2 = Vec3{-v * lambda[0], -v * lambda[1], -v * lambda[2]};
  return true;
}

struct ProjectedVertices
{
  std::vector<Vec4> clip;
  std::vector<Vec2> scr;
};

inline void project_vertices_viewport_into(
    const MeshView &mesh,
    const Mat4 &mvp,
    const Viewport &vp,
    const RasterizeOptions &opts,
    ProjectedVertices &out)
{
  const std::size_t nv = mesh.num_vertices();
  out.clip.resize(nv);
  out.scr.resize(nv);
  const float m11 = mvp[11];

  const float vp_x = static_cast<float>(vp.x) - opts.sample_offset_x;
  const float vp_y = static_cast<float>(vp.y) - opts.sample_offset_y;
  const float half_w = 0.5f * static_cast<float>(vp.width);
  const float half_h = 0.5f * static_cast<float>(vp.height);
  const bool y_down = (opts.y_direction == YDirection::Down);

  auto kernel = [&](std::size_t begin, std::size_t end)
  {
    const float * __restrict pos_p = mesh.positions.data();
    Vec4 * __restrict clip_p = out.clip.data();
    Vec2 * __restrict scr_p = out.scr.data();
    for (std::size_t vi = begin; vi < end; ++vi)
    {
      const Vec4 pos{pos_p[3 * vi + 0], pos_p[3 * vi + 1], pos_p[3 * vi + 2], 1.0f};
      const Vec4 c = apply_mvp(pos, mvp);
      clip_p[vi] = c;
      if (is_valid_clip_w(c[3], opts.clip_w_mode, m11))
      {
        const float inv_w = 1.0f / c[3];
        const float ndc_x = c[0] * inv_w;
        const float ndc_y = c[1] * inv_w;
        const float sx = vp_x + (ndc_x + 1.0f) * half_w;
        const float sy = vp_y + (y_down ? (1.0f - ndc_y) : (ndc_y + 1.0f)) * half_h;
        scr_p[vi] = Vec2{sx, sy};
      }
      else
      {
        scr_p[vi] = Vec2{-1e10f, -1e10f};
      }
    }
  };
  parallel_for(nv, kernel, 4096);
}

[[nodiscard]] inline ProjectedVertices project_vertices_viewport(
    const MeshView &mesh,
    const Mat4 &mvp,
    const Viewport &vp,
    const RasterizeOptions &opts)
{
  ProjectedVertices out;
  project_vertices_viewport_into(mesh, mvp, vp, opts, out);
  return out;
}

[[nodiscard]] inline ProjectedVertices project_vertices(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res)
{
  return project_vertices_viewport(mesh, mvp, Viewport{0, 0, res.width, res.height}, RasterizeOptions{});
}

} // namespace barygrad::detail
