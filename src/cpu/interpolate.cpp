#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <atomic>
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

[[nodiscard]] Result<void> validate_mesh_indices_parallel(const MeshView &mesh)
{
  if (auto ok = validate_mesh_counts(mesh); !ok)
    return ok;
  const std::size_t nv = mesh.num_vertices();
  const std::size_t idx_count = mesh.indices.size();
  if (idx_count == 0)
    return {};
  if (nv == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView has triangles but zero vertices"});

  const uint32_t *idx_ptr = mesh.indices.data();
  if (idx_count < 32768)
  {
    for (std::size_t i = 0; i < idx_count; ++i)
    {
      if (static_cast<std::size_t>(idx_ptr[i]) >= nv)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView contains out-of-range vertex index"});
    }
    return {};
  }

  std::atomic<bool> bad{false};
  parallel_for(idx_count, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i)
    {
      if (static_cast<std::size_t>(idx_ptr[i]) >= nv)
      {
        bad.store(true, std::memory_order_relaxed);
        return;
      }
    }
  }, 8192);
  if (bad.load(std::memory_order_relaxed))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView contains out-of-range vertex index"});
  return {};
}

[[nodiscard]] Result<void> interpolate_backward_impl(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w,
    bool already_validated)
{
  if (!already_validated)
  {
    if (auto ok = validate_mesh_indices_parallel(mesh); !ok)
      return ok;
    if (auto ok = validate_rasterize_options(geom.options); !ok)
      return ok;
    if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
      return ok;
    const bool single_full_vp =
        (viewports.size() == 1 && viewports[0].x == 0 && viewports[0].y == 0 &&
         viewports[0].width == geom.resolution.width && viewports[0].height == geom.resolution.height);
    if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles(), !single_full_vp); !ok)
      return ok;
    if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
      return std::unexpected(ok.error());
  }

  const int C = vtx_attr.num_channels;
  const std::size_t Cu = static_cast<std::size_t>(C);
  const std::size_t nv = mesh.num_vertices();
  const std::size_t nt = mesh.num_triangles();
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

  std::atomic<bool> bad_tri{false};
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
      const GeometryPixel *gp_ptr = geom.pixels.data();
      const uint32_t *idx_ptr = mesh.indices.data();
      const float *attr_ptr = vtx_attr.data.data();
      const float *gimg_ptr = dL_d_image.data();

      for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
      {
        const std::size_t py = static_cast<std::size_t>(vp.y) + ly;
        const std::size_t row = py * W;
        for (int lx = 0; lx < vp.width; ++lx)
        {
          const std::size_t idx = row + static_cast<std::size_t>(vp.x + lx);
          const GeometryPixel gp = gp_ptr[idx];
          if (gp.tri_id == 0)
            continue;
          if (static_cast<std::size_t>(gp.tri_id) > nt)
          {
            bad_tri.store(true, std::memory_order_relaxed);
            return;
          }

          const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
          const uint32_t i0 = idx_ptr[3 * tri_idx + 0];
          const uint32_t i1 = idx_ptr[3 * tri_idx + 1];
          const uint32_t i2 = idx_ptr[3 * tri_idx + 2];

          const float u = gp.u;
          const float v = gp.v;
          const float b0 = 1.0f - u - v;

          const std::size_t base0 = static_cast<std::size_t>(i0) * Cu;
          const std::size_t base1 = static_cast<std::size_t>(i1) * Cu;
          const std::size_t base2 = static_cast<std::size_t>(i2) * Cu;
          const float *a0 = attr_ptr + base0;
          const float *a1 = attr_ptr + base1;
          const float *a2 = attr_ptr + base2;
          const float *g_img = gimg_ptr + idx * Cu;

          if (ray_plane)
          {
            float dL_du = 0.0f;
            float dL_dv = 0.0f;
            if (Cu == 3u)
            {
              const float g0 = g_img[0], g1 = g_img[1], g2 = g_img[2];
              if (write_uv)
              {
                dL_du = g0 * (a1[0] - a0[0]) + g1 * (a1[1] - a0[1]) + g2 * (a1[2] - a0[2]);
                dL_dv = g0 * (a2[0] - a0[0]) + g1 * (a2[1] - a0[1]) + g2 * (a2[2] - a0[2]);
              }
              if (write_attr)
              {
                acc_attr[base0 + 0] += g0 * b0; acc_attr[base0 + 1] += g1 * b0; acc_attr[base0 + 2] += g2 * b0;
                acc_attr[base1 + 0] += g0 * u;  acc_attr[base1 + 1] += g1 * u;  acc_attr[base1 + 2] += g2 * u;
                acc_attr[base2 + 0] += g0 * v;  acc_attr[base2 + 1] += g1 * v;  acc_attr[base2 + 2] += g2 * v;
              }
            }
            else
            {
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

          if (Cu == 3u)
          {
            const float g0 = g_img[0], g1 = g_img[1], g2 = g_img[2];
            const float A00 = a0[0], A01 = a0[1], A02 = a0[2];
            const float A10 = a1[0], A11 = a1[1], A12 = a1[2];
            const float A20 = a2[0], A21 = a2[1], A22 = a2[2];
            const float dN0 = g0 * w_interp, dN1 = g1 * w_interp, dN2 = g2 * w_interp;
            const float Ac0 = tw0 * A00 + tw1 * A10 + tw2 * A20;
            const float Ac1 = tw0 * A01 + tw1 * A11 + tw2 * A21;
            const float Ac2 = tw0 * A02 + tw1 * A12 + tw2 * A22;
            dL_d_inv_w = -(dN0 * Ac0 + dN1 * Ac1 + dN2 * Ac2);
            if (write_uv)
            {
              dL_du = dN0 * (A10 * inv_w1 - A00 * inv_w0) + dN1 * (A11 * inv_w1 - A01 * inv_w0) + dN2 * (A12 * inv_w1 - A02 * inv_w0);
              dL_dv = dN0 * (A20 * inv_w2 - A00 * inv_w0) + dN1 * (A21 * inv_w2 - A01 * inv_w0) + dN2 * (A22 * inv_w2 - A02 * inv_w0);
            }
            if (write_w)
            {
              sum_dLdN_A0 = dN0 * A00 + dN1 * A01 + dN2 * A02;
              sum_dLdN_A1 = dN0 * A10 + dN1 * A11 + dN2 * A12;
              sum_dLdN_A2 = dN0 * A20 + dN1 * A21 + dN2 * A22;
            }
            if (write_attr)
            {
              acc_attr[base0 + 0] += g0 * tw0; acc_attr[base0 + 1] += g1 * tw0; acc_attr[base0 + 2] += g2 * tw0;
              acc_attr[base1 + 0] += g0 * tw1; acc_attr[base1 + 1] += g1 * tw1; acc_attr[base1 + 2] += g2 * tw1;
              acc_attr[base2 + 0] += g0 * tw2; acc_attr[base2 + 1] += g1 * tw2; acc_attr[base2 + 2] += g2 * tw2;
            }
          }
          else
          {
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
    }, 16);

    if (bad_tri.load(std::memory_order_relaxed))
      return std::unexpected(Error{ErrorCode::InvalidArgument, "GeometryBuffer contains out-of-range tri_id"});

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
    parallel_for(nv * Cu, [&](std::size_t begin, std::size_t end) {
      float *dst = dL_d_vtx_attr.data.data();
      for (std::size_t t = 0; t < n_threads; ++t)
      {
        const float *src = tl_attr[t].data();
        for (std::size_t i = begin; i < end; ++i)
          dst[i] += src[i];
      }
    });
  }

  return {};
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
  if (auto ok = validate_mesh_indices_parallel(mesh); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  const bool single_full_vp =
      (viewports.size() == 1 && viewports[0].x == 0 && viewports[0].y == 0 &&
       viewports[0].width == geom.resolution.width && viewports[0].height == geom.resolution.height);
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles(), !single_full_vp); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());
  if (vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (!std::isfinite(background_value))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "background_value must be finite"});

  const int C = vtx_attr.num_channels;
  const std::size_t nv = mesh.num_vertices();
  const std::size_t nt = mesh.num_triangles();
  const std::size_t W = static_cast<std::size_t>(geom.resolution.width);
  const std::size_t n_pixels = geom.resolution.num_pixels();
  const std::size_t Cu = static_cast<std::size_t>(C);

  if (single_full_vp && nv > 0)
  {
    out_image.resolution = geom.resolution;
    out_image.num_channels = C;
    out_image.data.resize(n_pixels * Cu);
  }
  else
  {
    out_image.resize(geom.resolution, C, background_value);
  }

  if (nv == 0)
    return {};

  const bool ray_plane = (geom.options.geometry_mode == GeometryMode::RayPlane);
  const GeometryPixel *gp_ptr = geom.pixels.data();
  const uint32_t *idx_ptr = mesh.indices.data();
  const float *attr_ptr = vtx_attr.data.data();
  float *out_ptr = out_image.data.data();
  std::atomic<bool> bad_tri{false};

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
          const GeometryPixel gp = gp_ptr[idx];
          float *dst = out_ptr + idx * Cu;
          if (gp.tri_id == 0)
          {
            if (single_full_vp)
            {
              if (Cu == 3u)
              {
                dst[0] = background_value;
                dst[1] = background_value;
                dst[2] = background_value;
              }
              else
              {
                for (std::size_t c = 0; c < Cu; ++c)
                  dst[c] = background_value;
              }
            }
            continue;
          }
          if (static_cast<std::size_t>(gp.tri_id) > nt)
          {
            bad_tri.store(true, std::memory_order_relaxed);
            return;
          }

          const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
          const uint32_t i0 = idx_ptr[3 * tri_idx + 0];
          const uint32_t i1 = idx_ptr[3 * tri_idx + 1];
          const uint32_t i2 = idx_ptr[3 * tri_idx + 2];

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
            {
              if (single_full_vp)
              {
                for (std::size_t c = 0; c < Cu; ++c)
                  dst[c] = background_value;
              }
              continue;
            }
            const float rw0 = b0 / cw0;
            const float rw1 = u / cw1;
            const float rw2 = v / cw2;
            const float denom = rw0 + rw1 + rw2;
            if (std::fabs(denom) <= 1e-20f)
            {
              if (single_full_vp)
              {
                for (std::size_t c = 0; c < Cu; ++c)
                  dst[c] = background_value;
              }
              continue;
            }
            const float w_interp = 1.0f / denom;
            tw0 = rw0 * w_interp;
            tw1 = rw1 * w_interp;
            tw2 = rw2 * w_interp;
          }

          const float *a0 = attr_ptr + static_cast<std::size_t>(i0) * Cu;
          const float *a1 = attr_ptr + static_cast<std::size_t>(i1) * Cu;
          const float *a2 = attr_ptr + static_cast<std::size_t>(i2) * Cu;

          if (Cu == 3u)
          {
            dst[0] = tw0 * a0[0] + tw1 * a1[0] + tw2 * a2[0];
            dst[1] = tw0 * a0[1] + tw1 * a1[1] + tw2 * a2[1];
            dst[2] = tw0 * a0[2] + tw1 * a1[2] + tw2 * a2[2];
          }
          else
          {
            for (std::size_t c = 0; c < Cu; ++c)
              dst[c] = tw0 * a0[c] + tw1 * a1[c] + tw2 * a2[c];
          }
        }
      }
    }, 16);

    if (bad_tri.load(std::memory_order_relaxed))
      return std::unexpected(Error{ErrorCode::InvalidArgument, "GeometryBuffer contains out-of-range tri_id"});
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
  return interpolate_backward_impl(
      mesh, mvps, viewports, geom, vtx_attr, dL_d_image, dL_d_vtx_attr, dL_d_uv, dL_d_clip_w, false);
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
  return interpolate_backward_impl(
      mesh,
      std::span<const Mat4>(&mvp, 1),
      *vps,
      geom,
      vtx_attr,
      dL_d_image,
      dL_d_vtx_attr,
      dL_d_uv,
      dL_d_clip_w,
      false);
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
  if (auto ok = validate_mesh_indices_parallel(mesh); !ok)
    return ok;
  if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
    return ok;
  if (auto ok = validate_rasterize_options(geom.options); !ok)
    return ok;
  if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
    return ok;
  if (auto ok = validate_resolution_channels(geom.resolution, vtx_attr.num_channels); !ok)
    return std::unexpected(ok.error());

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

  if (auto ok = interpolate_backward_impl(
          mesh, mvps, viewports, geom, vtx_attr, dL_d_image, dL_d_vtx_attr, tmp_uv, tmp_cw, true);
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
