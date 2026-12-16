#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <cmath>
#include <cstddef>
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

} // namespace

Result<void> interpolate(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());
  if (vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (!std::isfinite(background_value))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "background_value must be finite"});

  const int C = vtx_attr.num_channels;
  out_image.resize(geom.resolution, C, background_value);

  const std::size_t nv = mesh.num_vertices();
  if (nv == 0)
    return {};

  const bool ray_plane = (geom.options.geometry_mode == GeometryMode::RayPlane);
  const std::size_t W = static_cast<std::size_t>(geom.resolution.width);
  const std::size_t Cu = static_cast<std::size_t>(C);

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    ProjectedVertices proj;
    if (!ray_plane)
      proj = project_vertices_viewport(mesh, mvps[cam], vp, geom.options);

    parallel_for(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end) {
      for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
      {
        const std::size_t py = static_cast<std::size_t>(vp.y) + ly;
        const std::size_t row = py * W;
        for (int lx = 0; lx < vp.width; ++lx)
        {
          const std::size_t idx = row + static_cast<std::size_t>(vp.x + lx);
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

          float tw0 = b0, tw1 = u, tw2 = v;
          if (!ray_plane)
          {
            const float cw0 = proj.clip[i0][3];
            const float cw1 = proj.clip[i1][3];
            const float cw2 = proj.clip[i2][3];
            if (std::fabs(cw0) <= 1e-12f || std::fabs(cw1) <= 1e-12f || std::fabs(cw2) <= 1e-12f)
              continue;
            const float rw0 = b0 / cw0;
            const float rw1 = u / cw1;
            const float rw2 = v / cw2;
            const float denom = rw0 + rw1 + rw2;
            if (std::fabs(denom) <= 1e-20f)
              continue;
            const float w_interp = 1.0f / denom;
            tw0 = rw0 * w_interp;
            tw1 = rw1 * w_interp;
            tw2 = rw2 * w_interp;
          }

          const float *a0 = vtx_attr.data.data() + static_cast<std::size_t>(i0) * Cu;
          const float *a1 = vtx_attr.data.data() + static_cast<std::size_t>(i1) * Cu;
          const float *a2 = vtx_attr.data.data() + static_cast<std::size_t>(i2) * Cu;
          float *dst = out_image.data.data() + idx * Cu;

          for (std::size_t c = 0; c < Cu; ++c)
          {
            dst[c] = tw0 * a0[c] + tw1 * a1[c] + tw2 * a2[c];
          }
        }
      }
    });
  }

  return {};
}

Result<void> interpolate(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value)
{
  auto vps = resolve_geom_viewports(geom, 1);
  if (!vps)
    return std::unexpected(vps.error());
  return interpolate(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      vtx_attr,
      out_image,
      background_value);
}

Result<void> interpolate_backward(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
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
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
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
  if (write_w && dL_d_clip_w.size() < mvps.size() * nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

  if (nv == 0)
    return {};

  const bool ray_plane = (geom.options.geometry_mode == GeometryMode::RayPlane);
  const std::size_t W = static_cast<std::size_t>(geom.resolution.width);
  const std::size_t n_threads = parallel_num_threads();

  std::vector<std::vector<float>> tl_attr;
  if (write_attr)
  {
    tl_attr.resize(n_threads);
    for (auto &b : tl_attr)
      b.assign(nv * Cu, 0.0f);
  }

  for (std::size_t cam = 0; cam < mvps.size(); ++cam)
  {
    const Viewport &vp = viewports[cam];
    ProjectedVertices proj;
    if (!ray_plane)
      proj = project_vertices_viewport(mesh, mvps[cam], vp, geom.options);

    std::vector<std::vector<float>> tl_w;
    if (write_w && !ray_plane)
    {
      tl_w.resize(n_threads);
      for (auto &b : tl_w)
        b.assign(nv, 0.0f);
    }

    parallel_for_indexed(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end, std::size_t tid)
    {
      float *acc_attr = write_attr ? tl_attr[tid].data() : nullptr;
      float *acc_w = (write_w && !ray_plane) ? tl_w[tid].data() : nullptr;

      for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
      {
        const std::size_t py = static_cast<std::size_t>(vp.y) + ly;
        const std::size_t row = py * W;
        for (int lx = 0; lx < vp.width; ++lx)
        {
          const std::size_t idx = row + static_cast<std::size_t>(vp.x + lx);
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

          const std::size_t base0 = static_cast<std::size_t>(i0) * Cu;
          const std::size_t base1 = static_cast<std::size_t>(i1) * Cu;
          const std::size_t base2 = static_cast<std::size_t>(i2) * Cu;
          const float *a0 = vtx_attr.data.data() + base0;
          const float *a1 = vtx_attr.data.data() + base1;
          const float *a2 = vtx_attr.data.data() + base2;
          const float *g_img = dL_d_image.data() + idx * Cu;

          if (ray_plane)
          {
            float dL_du = 0.0f;
            float dL_dv = 0.0f;
            for (std::size_t c = 0; c < Cu; ++c)
            {
              const float g_c = g_img[c];
              if (write_uv)
              {
                dL_du += g_c * (a1[c] - a0[c]);
                dL_dv += g_c * (a2[c] - a0[c]);
              }
              if (write_attr)
              {
                acc_attr[base0 + c] += g_c * b0;
                acc_attr[base1 + c] += g_c * u;
                acc_attr[base2 + c] += g_c * v;
              }
            }
            if (write_uv)
            {
              dL_d_uv[2 * idx + 0] += dL_du;
              dL_d_uv[2 * idx + 1] += dL_dv;
            }
            continue;
          }

          const float cw0 = proj.clip[i0][3];
          const float cw1 = proj.clip[i1][3];
          const float cw2 = proj.clip[i2][3];
          if (std::fabs(cw0) <= 1e-12f || std::fabs(cw1) <= 1e-12f || std::fabs(cw2) <= 1e-12f)
            continue;

          const float inv_w0 = 1.0f / cw0;
          const float inv_w1 = 1.0f / cw1;
          const float inv_w2 = 1.0f / cw2;

          const float rw0 = b0 * inv_w0;
          const float rw1 = u * inv_w1;
          const float rw2 = v * inv_w2;
          const float denom = rw0 + rw1 + rw2;
          if (std::fabs(denom) <= 1e-20f)
            continue;
          const float w_interp = 1.0f / denom;
          const float tw0 = rw0 * w_interp;
          const float tw1 = rw1 * w_interp;
          const float tw2 = rw2 * w_interp;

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
      }
    });

    if (write_w && !ray_plane)
    {
      const std::size_t w_base = cam * nv;
      for (std::size_t t = 0; t < n_threads; ++t)
      {
        const auto &acc = tl_w[t];
        for (std::size_t i = 0; i < nv; ++i)
          dL_d_clip_w[w_base + i] += acc[i];
      }
    }
  }

  if (write_attr)
  {
    for (std::size_t t = 0; t < n_threads; ++t)
    {
      const auto &acc = tl_attr[t];
      for (std::size_t i = 0; i < nv * Cu; ++i)
        dL_d_vtx_attr.data[i] += acc[i];
    }
  }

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
  auto vps = resolve_geom_viewports(geom, 1);
  if (!vps)
    return std::unexpected(vps.error());
  return interpolate_backward(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      vtx_attr,
      dL_d_image,
      dL_d_vtx_attr,
      dL_d_uv,
      dL_d_clip_w);
}

Result<void> interpolate_rasterize_backward(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    std::span<float> dL_d_positions,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<const float> dL_d_depth)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;

  const std::size_t nv = mesh.num_vertices();
  const std::size_t n_pixels = geom.pixels.size();
  const bool write_pos = !dL_d_positions.empty();
  const bool write_attr = !dL_d_vtx_attr.data.empty();
  const bool has_depth = !dL_d_depth.empty();

  if (write_pos && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (has_depth && dL_d_depth.size() < n_pixels)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});

  std::vector<float> tmp_uv;
  std::vector<float> tmp_cw;
  if (write_pos)
  {
    tmp_uv.assign(n_pixels * 2, 0.0f);
    if (geom.options.geometry_mode != GeometryMode::RayPlane)
      tmp_cw.assign(mvps.size() * nv, 0.0f);
  }

  if (auto ok = interpolate_backward(
          mesh, mvps, viewports, geom, vtx_attr, dL_d_image, dL_d_vtx_attr, tmp_uv, tmp_cw);
      !ok)
    return ok;

  if (!write_pos || nv == 0)
    return {};
  (void)write_attr;

  return rasterize_backward(
      mesh,
      mvps,
      viewports,
      geom,
      RasterizeBackwardInput{tmp_uv, dL_d_depth, tmp_cw},
      dL_d_positions);
}

Result<void> interpolate_rasterize_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    std::span<float> dL_d_positions,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<const float> dL_d_depth)
{
  auto vps = resolve_geom_viewports(geom, 1);
  if (!vps)
    return std::unexpected(vps.error());
  return interpolate_rasterize_backward(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      vtx_attr,
      dL_d_image,
      dL_d_positions,
      dL_d_vtx_attr,
      dL_d_depth);
}

} // namespace barygrad::cpu
