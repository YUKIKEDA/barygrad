#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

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
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());
  if (vtx_attr.num_vertices() < mesh.num_vertices())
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

      const float rw0 = b0 / proj.clip[i0][3];
      const float rw1 = u / proj.clip[i1][3];
      const float rw2 = v / proj.clip[i2][3];
      const float w_interp = 1.0f / (rw0 + rw1 + rw2);
      const float tw0 = rw0 * w_interp;
      const float tw1 = rw1 * w_interp;
      const float tw2 = rw2 * w_interp;

      const float *a0 = vtx_attr.data.data() + static_cast<std::size_t>(i0) * static_cast<std::size_t>(C);
      const float *a1 = vtx_attr.data.data() + static_cast<std::size_t>(i1) * static_cast<std::size_t>(C);
      const float *a2 = vtx_attr.data.data() + static_cast<std::size_t>(i2) * static_cast<std::size_t>(C);
      float *dst = out_image.data.data() + idx * static_cast<std::size_t>(C);

      for (int c = 0; c < C; ++c)
      {
        dst[c] = tw0 * a0[c] + tw1 * a1[c] + tw2 * a2[c];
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
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());

  const int C = vtx_attr.num_channels;
  const std::size_t Cu = static_cast<std::size_t>(C);
  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();

  if (C <= 0 || vtx_attr.num_vertices() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (dL_d_image.size() < n_pixels * Cu)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

  const bool write_attr = !dL_d_vtx_attr.data.empty();
  const bool write_uv = !dL_d_uv.empty();
  const bool write_w = !dL_d_clip_w.empty();

  if (write_attr && (dL_d_vtx_attr.num_channels != C ||
                     dL_d_vtx_attr.data.size() < nv * Cu))
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_vtx_attr span mismatch"});
  if (write_uv && dL_d_uv.size() < n_pixels * 2)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
  if (write_w && dL_d_clip_w.size() < nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

  if (nv == 0)
    return {};

  const auto proj = project_vertices(mesh, mvp, geom.resolution);
  const std::size_t n_threads = parallel_num_threads();

  std::vector<std::vector<float>> tl_attr;
  std::vector<std::vector<float>> tl_w;
  if (write_attr)
  {
    tl_attr.resize(n_threads);
    for (auto &b : tl_attr)
      b.assign(nv * Cu, 0.0f);
  }
  if (write_w)
  {
    tl_w.resize(n_threads);
    for (auto &b : tl_w)
      b.assign(nv, 0.0f);
  }

  parallel_for_indexed(n_pixels, [&](std::size_t begin, std::size_t end, std::size_t tid)
  {
    float *acc_attr = write_attr ? tl_attr[tid].data() : nullptr;
    float *acc_w = write_w ? tl_w[tid].data() : nullptr;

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

      const float inv_w0 = 1.0f / proj.clip[i0][3];
      const float inv_w1 = 1.0f / proj.clip[i1][3];
      const float inv_w2 = 1.0f / proj.clip[i2][3];

      const float rw0 = b0 * inv_w0;
      const float rw1 = u * inv_w1;
      const float rw2 = v * inv_w2;
      const float w_interp = 1.0f / (rw0 + rw1 + rw2);
      const float tw0 = rw0 * w_interp;
      const float tw1 = rw1 * w_interp;
      const float tw2 = rw2 * w_interp;

      const std::size_t base0 = static_cast<std::size_t>(i0) * Cu;
      const std::size_t base1 = static_cast<std::size_t>(i1) * Cu;
      const std::size_t base2 = static_cast<std::size_t>(i2) * Cu;
      const float *a0 = vtx_attr.data.data() + base0;
      const float *a1 = vtx_attr.data.data() + base1;
      const float *a2 = vtx_attr.data.data() + base2;
      const float *g_img = dL_d_image.data() + idx * Cu;

      float dL_d_inv_w = 0.0f;
      float dL_du = 0.0f;
      float dL_dv = 0.0f;
      float sum_dLdN_A0 = 0.0f;
      float sum_dLdN_A1 = 0.0f;
      float sum_dLdN_A2 = 0.0f;

      for (std::size_t c = 0; c < Cu; ++c)
      {
        const float g_c = g_img[c];
        const float A0 = a0[c];
        const float A1 = a1[c];
        const float A2 = a2[c];

        const float A_c = tw0 * A0 + tw1 * A1 + tw2 * A2;
        const float dN = g_c * w_interp;
        dL_d_inv_w += -dN * A_c;

        if (write_uv)
        {
          dL_du += dN * (A1 * inv_w1 - A0 * inv_w0);
          dL_dv += dN * (A2 * inv_w2 - A0 * inv_w0);
        }
        if (write_w)
        {
          sum_dLdN_A0 += dN * A0;
          sum_dLdN_A1 += dN * A1;
          sum_dLdN_A2 += dN * A2;
        }
        if (write_attr)
        {
          acc_attr[base0 + c] += g_c * tw0;
          acc_attr[base1 + c] += g_c * tw1;
          acc_attr[base2 + c] += g_c * tw2;
        }
      }

      if (write_uv)
      {
        dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
        dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);
        dL_d_uv[2 * idx + 0] += dL_du;
        dL_d_uv[2 * idx + 1] += dL_dv;
      }

      if (write_w)
      {
        acc_w[i0] += -b0 * (inv_w0 * inv_w0) * (sum_dLdN_A0 + dL_d_inv_w);
        acc_w[i1] += -u * (inv_w1 * inv_w1) * (sum_dLdN_A1 + dL_d_inv_w);
        acc_w[i2] += -v * (inv_w2 * inv_w2) * (sum_dLdN_A2 + dL_d_inv_w);
      }
    }
  });

  if (write_attr)
  {
    for (std::size_t t = 0; t < n_threads; ++t)
    {
      const auto &acc = tl_attr[t];
      for (std::size_t i = 0; i < nv * Cu; ++i)
        dL_d_vtx_attr.data[i] += acc[i];
    }
  }
  if (write_w)
  {
    for (std::size_t t = 0; t < n_threads; ++t)
    {
      const auto &acc = tl_w[t];
      for (std::size_t i = 0; i < nv; ++i)
        dL_d_clip_w[i] += acc[i];
    }
  }

  return {};
}

} // namespace barygrad::cpu
