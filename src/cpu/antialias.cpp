#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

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

} // namespace

Result<void> antialias(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa)
{
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
  if (image.resolution.width != geom.resolution.width ||
      image.resolution.height != geom.resolution.height ||
      image.num_channels <= 0 ||
      image.data.size() != image.resolution.num_pixels() * static_cast<std::size_t>(image.num_channels))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});

  const Resolution res = geom.resolution;
  const int C = image.num_channels;
  out_aa.resolution = res;
  out_aa.num_channels = C;
  out_aa.data = image.data;

  if (mesh.num_vertices() == 0 || mesh.num_triangles() == 0)
    return {};

  const auto proj = project_vertices(mesh, mvp, res);

  for (int py = 0; py < res.height; ++py)
  {
    for (int px = 0; px < res.width; ++px)
    {
      const std::size_t idx_p =
          static_cast<std::size_t>(py) * static_cast<std::size_t>(res.width) +
          static_cast<std::size_t>(px);

      for (int dir = 0; dir < 2; ++dir)
      {
        const int nx = px + (dir == 0 ? 1 : 0);
        const int ny = py + (dir == 0 ? 0 : 1);
        if (nx >= res.width || ny >= res.height)
          continue;

        const std::size_t idx_q =
            static_cast<std::size_t>(ny) * static_cast<std::size_t>(res.width) +
            static_cast<std::size_t>(nx);

        if (geom.pixels[idx_p].tri_id == geom.pixels[idx_q].tri_id)
          continue;

        const auto edge = find_silhouette_edge(
            static_cast<float>(px), static_cast<float>(py),
            static_cast<float>(nx), static_cast<float>(ny),
            geom.pixels[idx_p].tri_id, geom.pixels[idx_q].tri_id,
            mesh.indices, proj.scr);
        if (!edge.valid)
          continue;

        const float s = edge.f_p - edge.f_q;
        const float t = edge.f_p / s;
        const float alpha_p = std::max(0.0f, 0.5f - t);
        const float alpha_q = std::max(0.0f, t - 0.5f);

        const std::size_t base_p = idx_p * static_cast<std::size_t>(C);
        const std::size_t base_q = idx_q * static_cast<std::size_t>(C);
        for (int c = 0; c < C; ++c)
        {
          const auto cu = static_cast<std::size_t>(c);
          const float vp = image.data[base_p + cu];
          const float vq = image.data[base_q + cu];
          out_aa.data[base_p + cu] += alpha_p * (vq - vp);
          out_aa.data[base_q + cu] += alpha_q * (vp - vq);
        }
      }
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
    std::span<float> dL_d_positions)
{
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

  const Resolution res = geom.resolution;
  const int C = image.num_channels;
  const std::size_t n_elems = res.num_pixels() * static_cast<std::size_t>(C);
  const std::size_t nv = mesh.num_vertices();

  if (C <= 0 || image.data.size() != n_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "ImageBuffer size mismatch"});
  if (dL_d_aa.size() < n_elems || dL_d_image.size() < n_elems)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_aa / dL_d_image span too small"});
  if (dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  // Pass-through initialization
  std::copy(dL_d_aa.begin(), dL_d_aa.begin() + static_cast<std::ptrdiff_t>(n_elems), dL_d_image.begin());

  if (nv == 0 || mesh.num_triangles() == 0)
    return {};

  const auto proj = project_vertices(mesh, mvp, res);
  const float half_w = 0.5f * static_cast<float>(res.width);
  const float half_h = 0.5f * static_cast<float>(res.height);

  for (int py = 0; py < res.height; ++py)
  {
    for (int px = 0; px < res.width; ++px)
    {
      const std::size_t idx_p =
          static_cast<std::size_t>(py) * static_cast<std::size_t>(res.width) +
          static_cast<std::size_t>(px);

      for (int dir = 0; dir < 2; ++dir)
      {
        const int nx = px + (dir == 0 ? 1 : 0);
        const int ny = py + (dir == 0 ? 0 : 1);
        if (nx >= res.width || ny >= res.height)
          continue;

        const std::size_t idx_q =
            static_cast<std::size_t>(ny) * static_cast<std::size_t>(res.width) +
            static_cast<std::size_t>(nx);

        if (geom.pixels[idx_p].tri_id == geom.pixels[idx_q].tri_id)
          continue;

        const float fpx = static_cast<float>(px);
        const float fpy = static_cast<float>(py);
        const float fqx = static_cast<float>(nx);
        const float fqy = static_cast<float>(ny);

        const auto edge = find_silhouette_edge(
            fpx, fpy, fqx, fqy,
            geom.pixels[idx_p].tri_id, geom.pixels[idx_q].tri_id,
            mesh.indices, proj.scr);
        if (!edge.valid)
          continue;

        const float s = edge.f_p - edge.f_q;
        const float t = edge.f_p / s;
        const float alpha_p = std::max(0.0f, 0.5f - t);
        const float alpha_q = std::max(0.0f, t - 0.5f);

        const std::size_t base_p = idx_p * static_cast<std::size_t>(C);
        const std::size_t base_q = idx_q * static_cast<std::size_t>(C);

        float dL_d_alpha_p = 0.0f;
        float dL_d_alpha_q = 0.0f;

        for (int c = 0; c < C; ++c)
        {
          const auto cu = static_cast<std::size_t>(c);
          const float dLp = dL_d_aa[base_p + cu];
          const float dLq = dL_d_aa[base_q + cu];
          dL_d_image[base_p + cu] += -alpha_p * dLp + alpha_q * dLq;
          dL_d_image[base_q + cu] += alpha_p * dLp - alpha_q * dLq;

          const float vp = image.data[base_p + cu];
          const float vq = image.data[base_q + cu];
          dL_d_alpha_p += (vq - vp) * dLp;
          dL_d_alpha_q += (vp - vq) * dLq;
        }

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
          continue;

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

        for (int k = 0; k < 2; ++k)
        {
          const uint32_t vi = vids[k];
          const float cx = proj.clip[vi][0];
          const float cy = proj.clip[vi][1];
          const float cw = proj.clip[vi][3];
          if (cw <= 0.0f)
            continue;
          const float cw2 = cw * cw;

          const Vec4 dL_dclip{
              dL_dsx[k] * half_w / cw,
              dL_dsy[k] * half_h / cw,
              0.0f,
              dL_dsx[k] * half_w * (-cx / cw2) + dL_dsy[k] * half_h * (-cy / cw2)};
          const Vec3 gm = apply_mvp_transpose_3(dL_dclip, mvp);
          dL_d_positions[3 * vi + 0] += gm[0];
          dL_d_positions[3 * vi + 1] += gm[1];
          dL_d_positions[3 * vi + 2] += gm[2];
        }
      }
    }
  }

  return {};
}

} // namespace barygrad::cpu
