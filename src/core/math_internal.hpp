#pragma once

#include "barygrad/types.hpp"

#include <cmath>
#include <cstddef>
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

[[nodiscard]] inline Vec2 ndc_to_screen(const Vec2 &ndc, Resolution res) noexcept
{
  return Vec2{
      (ndc[0] + 1.0f) * 0.5f * static_cast<float>(res.width) - 0.5f,
      (ndc[1] + 1.0f) * 0.5f * static_cast<float>(res.height) - 0.5f};
}

struct ProjectedVertices
{
  std::vector<Vec4> clip;
  std::vector<Vec2> scr;
};

[[nodiscard]] inline ProjectedVertices project_vertices(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res)
{
  const std::size_t nv = mesh.num_vertices();
  ProjectedVertices out;
  out.clip.resize(nv);
  out.scr.resize(nv);

  for (std::size_t vi = 0; vi < nv; ++vi)
  {
    const Vec4 pos{
        mesh.positions[3 * vi + 0],
        mesh.positions[3 * vi + 1],
        mesh.positions[3 * vi + 2],
        1.0f};
    const Vec4 c = apply_mvp(pos, mvp);
    out.clip[vi] = c;
    if (c[3] > 0.0f)
    {
      out.scr[vi] = ndc_to_screen(Vec2{c[0] / c[3], c[1] / c[3]}, res);
    }
    else
    {
      out.scr[vi] = Vec2{-1e10f, -1e10f};
    }
  }
  return out;
}

} // namespace barygrad::detail
