#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"

#include <cstddef>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

Result<void> interpolate(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value)
{
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});
  if (vtx_attr.num_channels <= 0 || vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});

  const int C = vtx_attr.num_channels;
  out_image.resize(geom.resolution, C, background_value);

  const std::size_t nv = mesh.num_vertices();
  if (nv == 0)
    return {};

  const auto proj = project_vertices(mesh, mvp, geom.resolution);
  const std::size_t n_pixels = geom.pixels.size();

  parallel_for(n_pixels, [&](std::size_t begin, std::size_t end) {
    for (std::size_t idx = begin; idx < end; ++idx)
    {
      const GeometryPixel &gp = geom.pixels[idx];
      if (gp.tri_id == 0)
        continue;

      const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
      const uint32_t i0 = mesh.indices[3 * tri_idx + 0];
      const uint32_t i1 = mesh.indices[3 * tri_idx + 1];
      const uint32_t i2 = mesh.indices[3 * tri_idx + 2];

      const float u = gp.u;
      const float v = gp.v;
      const float b0 = 1.0f - u - v;

      const float w0 = proj.clip[i0][3];
      const float w1 = proj.clip[i1][3];
      const float w2 = proj.clip[i2][3];

      const float inv_w = b0 / w0 + u / w1 + v / w2;
      const float w_interp = 1.0f / inv_w;

      const std::size_t base0 = static_cast<std::size_t>(i0) * static_cast<std::size_t>(C);
      const std::size_t base1 = static_cast<std::size_t>(i1) * static_cast<std::size_t>(C);
      const std::size_t base2 = static_cast<std::size_t>(i2) * static_cast<std::size_t>(C);
      const std::size_t out_base = idx * static_cast<std::size_t>(C);

      for (int c = 0; c < C; ++c)
      {
        const float A0 = vtx_attr.data[base0 + static_cast<std::size_t>(c)];
        const float A1 = vtx_attr.data[base1 + static_cast<std::size_t>(c)];
        const float A2 = vtx_attr.data[base2 + static_cast<std::size_t>(c)];
        out_image.data[out_base + static_cast<std::size_t>(c)] =
            (b0 * A0 / w0 + u * A1 / w1 + v * A2 / w2) * w_interp;
      }
    }
  });

  return {};
}

Result<void> interpolate_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w)
{
  if (!mesh.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
  if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

  const int C = vtx_attr.num_channels;
  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();

  if (C <= 0 || vtx_attr.num_vertices() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (dL_d_image.size() < n_pixels * static_cast<std::size_t>(C))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

  const bool write_attr = !dL_d_vtx_attr.data.empty();
  const bool write_uv = !dL_d_uv.empty();
  const bool write_w = !dL_d_clip_w.empty();

  if (write_attr && (dL_d_vtx_attr.num_channels != C ||
                     dL_d_vtx_attr.data.size() < nv * static_cast<std::size_t>(C)))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_vtx_attr span mismatch"});
  if (write_uv && dL_d_uv.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
  if (write_w && dL_d_clip_w.size() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

  if (nv == 0)
    return {};

  const auto proj = project_vertices(mesh, mvp, geom.resolution);
  std::vector<float> dL_dN(static_cast<std::size_t>(C));

  for (std::size_t idx = 0; idx < n_pixels; ++idx)
  {
    const GeometryPixel &gp = geom.pixels[idx];
    if (gp.tri_id == 0)
      continue;

    const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
    const uint32_t i0 = mesh.indices[3 * tri_idx + 0];
    const uint32_t i1 = mesh.indices[3 * tri_idx + 1];
    const uint32_t i2 = mesh.indices[3 * tri_idx + 2];

    const float u = gp.u;
    const float v = gp.v;
    const float b0 = 1.0f - u - v;

    const float w0 = proj.clip[i0][3];
    const float w1 = proj.clip[i1][3];
    const float w2 = proj.clip[i2][3];

    const float inv_w = b0 / w0 + u / w1 + v / w2;
    const float w_interp = 1.0f / inv_w;

    const std::size_t base0 = static_cast<std::size_t>(i0) * static_cast<std::size_t>(C);
    const std::size_t base1 = static_cast<std::size_t>(i1) * static_cast<std::size_t>(C);
    const std::size_t base2 = static_cast<std::size_t>(i2) * static_cast<std::size_t>(C);
    const std::size_t img_base = idx * static_cast<std::size_t>(C);

    float dL_d_inv_w = 0.0f;
    float dL_du = 0.0f;
    float dL_dv = 0.0f;
    float sum_dLdN_A0 = 0.0f;
    float sum_dLdN_A1 = 0.0f;
    float sum_dLdN_A2 = 0.0f;

    for (int c = 0; c < C; ++c)
    {
      const auto cu = static_cast<std::size_t>(c);
      const float g_c = dL_d_image[img_base + cu];
      const float A0 = vtx_attr.data[base0 + cu];
      const float A1 = vtx_attr.data[base1 + cu];
      const float A2 = vtx_attr.data[base2 + cu];

      const float N_c = b0 * A0 / w0 + u * A1 / w1 + v * A2 / w2;
      const float A_c = N_c * w_interp;

      const float dN = g_c * w_interp;
      dL_dN[cu] = dN;
      dL_d_inv_w += -g_c * A_c * w_interp;

      if (write_uv)
      {
        dL_du += dN * (A1 / w1 - A0 / w0);
        dL_dv += dN * (A2 / w2 - A0 / w0);
      }
      if (write_w)
      {
        sum_dLdN_A0 += dN * A0;
        sum_dLdN_A1 += dN * A1;
        sum_dLdN_A2 += dN * A2;
      }
    }

    if (write_attr)
    {
      for (int c = 0; c < C; ++c)
      {
        const auto cu = static_cast<std::size_t>(c);
        dL_d_vtx_attr.data[base0 + cu] += dL_dN[cu] * b0 / w0;
        dL_d_vtx_attr.data[base1 + cu] += dL_dN[cu] * u / w1;
        dL_d_vtx_attr.data[base2 + cu] += dL_dN[cu] * v / w2;
      }
    }

    if (write_uv)
    {
      dL_du += dL_d_inv_w * (1.0f / w1 - 1.0f / w0);
      dL_dv += dL_d_inv_w * (1.0f / w2 - 1.0f / w0);
      dL_d_uv[2 * idx + 0] += dL_du;
      dL_d_uv[2 * idx + 1] += dL_dv;
    }

    if (write_w)
    {
      dL_d_clip_w[i0] += -b0 / (w0 * w0) * (sum_dLdN_A0 + dL_d_inv_w);
      dL_d_clip_w[i1] += -u / (w1 * w1) * (sum_dLdN_A1 + dL_d_inv_w);
      dL_d_clip_w[i2] += -v / (w2 * w2) * (sum_dLdN_A2 + dL_d_inv_w);
    }
  }

  return {};
}

} // namespace barygrad::cpu
