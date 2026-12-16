#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

[[nodiscard]] bool should_cull(float two_a, CullMode mode, YDirection y_dir) noexcept
{
    const float signed_two_a = (y_dir == YDirection::Down) ? -two_a : two_a;
    if (mode == CullMode::Back)
        return signed_two_a > 0.0f;
    if (mode == CullMode::Front)
        return signed_two_a < 0.0f;
    return false;
}

[[nodiscard]] inline bool is_depth_better(float cand, float cur, DepthCompare cmp) noexcept
{
    return (cmp == DepthCompare::Greater) ? (cand > cur) : (cand < cur);
}

[[nodiscard]] inline float map_output_depth(float ndc_z, DepthMapping mapping) noexcept
{
    return (mapping == DepthMapping::ZeroToOne) ? (0.5f * (ndc_z + 1.0f)) : ndc_z;
}

struct ClipVert
{
    Vec4 clip;
    Vec3 bary; // original triangle barycentric weights (b0, u, v)
};

[[nodiscard]] std::size_t clip_triangle_near_plane(
    const ClipVert &v0,
    const ClipVert &v1,
    const ClipVert &v2,
    ClipWMode mode,
    float m11,
    float near_w_eps,
    std::array<ClipVert, 4> &out_poly) noexcept
{
    const ClipVert in[3] = {v0, v1, v2};
    std::size_t out_n = 0;

    for (int i = 0; i < 3; ++i)
    {
        const ClipVert &a = in[i];
        const ClipVert &b = in[(i + 1) % 3];
        const float da = near_plane_dist(a.clip, mode, m11, near_w_eps);
        const float db = near_plane_dist(b.clip, mode, m11, near_w_eps);
        const bool ina = da >= 0.0f;
        const bool inb = db >= 0.0f;

        if (ina && inb)
        {
            out_poly[out_n++] = b;
        }
        else if (ina && !inb)
        {
            const float denom = da - db;
            const float t = (denom != 0.0f) ? (da / denom) : 0.0f;
            ClipVert mid{};
            for (int k = 0; k < 4; ++k)
                mid.clip[k] = a.clip[k] + t * (b.clip[k] - a.clip[k]);
            for (int k = 0; k < 3; ++k)
                mid.bary[k] = a.bary[k] + t * (b.bary[k] - a.bary[k]);
            out_poly[out_n++] = mid;
        }
        else if (!ina && inb)
        {
            const float denom = da - db;
            const float t = (denom != 0.0f) ? (da / denom) : 0.0f;
            ClipVert mid{};
            for (int k = 0; k < 4; ++k)
                mid.clip[k] = a.clip[k] + t * (b.clip[k] - a.clip[k]);
            for (int k = 0; k < 3; ++k)
                mid.bary[k] = a.bary[k] + t * (b.bary[k] - a.bary[k]);
            out_poly[out_n++] = mid;
            out_poly[out_n++] = b;
        }
    }
    return out_n;
}

[[nodiscard]] bool eval_ray_plane_pixel(
    int pi,
    int pj,
    const Viewport &vp,
    const RasterizeOptions &opts,
    const Mat4 &mvp,
    const Mat4 &ndc2world,
    const Vec3 &p0,
    const Vec3 &p1,
    const Vec3 &p2,
    float &out_u,
    float &out_v,
    float &out_ndc_z) noexcept
{
    const Vec2 ndc = pixel_to_ndc(pi, pj, vp, opts);
    Vec3 ray_org{}, ray_dir{};
    if (!ray_for_pixel_ndc(ndc, ndc2world, ray_org, ray_dir))
        return false;

    float t = 0.0f;
    if (!ray_tri_plane_intersect(p0, p1, p2, ray_org, ray_dir, t, out_u, out_v))
        return false;

    const Vec4 q{
        ray_org[0] + t * ray_dir[0],
        ray_org[1] + t * ray_dir[1],
        ray_org[2] + t * ray_dir[2],
        1.0f};
    const Vec4 cq = apply_mvp(q, mvp);
    if (!is_valid_clip_w(cq[3], opts.clip_w_mode, mvp[11]))
        return false;

    out_ndc_z = cq[2] / cq[3];
    return std::isfinite(out_ndc_z);
}

void rasterize_clipped_subtriangle(
    const ClipVert &a,
    const ClipVert &b,
    const ClipVert &c,
    uint32_t tri_id_1based,
    uint32_t va,
    uint32_t vb,
    uint32_t vc,
    const Mat4 &mvp,
    const Mat4 *ndc2world,
    const Vec3 &p0,
    const Vec3 &p1,
    const Vec3 &p2,
    const Viewport &vp,
    Resolution canvas_res,
    const RasterizeOptions &opts,
    std::vector<float> &zbuf,
    GeometryBuffer &out_geom) noexcept
{
    const Vec2 s0 = ndc_to_viewport_screen(Vec2{a.clip[0] / a.clip[3], a.clip[1] / a.clip[3]}, vp, opts);
    const Vec2 s1 = ndc_to_viewport_screen(Vec2{b.clip[0] / b.clip[3], b.clip[1] / b.clip[3]}, vp, opts);
    const Vec2 s2 = ndc_to_viewport_screen(Vec2{c.clip[0] / c.clip[3], c.clip[1] / c.clip[3]}, vp, opts);

    const float x0 = s0[0], y0 = s0[1];
    const float x1 = s1[0], y1 = s1[1];
    const float x2 = s2[0], y2 = s2[1];

    const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
    if (std::fabs(two_a) < kEpsDegen || should_cull(two_a, opts.cull_mode, opts.y_direction))
        return;

    const float inv_two_a = 1.0f / two_a;
    const float sgn = (two_a > 0.0f) ? 1.0f : -1.0f;
    const float eps = opts.edge_epsilon;
    const bool use_top_left = (opts.fill_rule == FillRule::TopLeft);

    const int ixmin = std::max(vp.x, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    const int ixmax = std::min(vp.x + vp.width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    const int iymin = std::max(vp.y, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    const int iymax = std::min(vp.y + vp.height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (ixmin > ixmax || iymin > iymax)
        return;

    const float d0 = a.clip[2] / a.clip[3];
    const float d1 = b.clip[2] / b.clip[3];
    const float d2 = c.clip[2] / c.clip[3];

    const float iw0 = 1.0f / a.clip[3];
    const float iw1 = 1.0f / b.clip[3];
    const float iw2 = 1.0f / c.clip[3];

    for (int pj = iymin; pj <= iymax; ++pj)
    {
        const float qy = static_cast<float>(pj);
        const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(canvas_res.width);
        for (int pi = ixmin; pi <= ixmax; ++pi)
        {
            const float qx = static_cast<float>(pi);
            const float e01 = (qx - x0) * (y1 - y0) - (qy - y0) * (x1 - x0);
            const float e20 = (qx - x2) * (y0 - y2) - (qy - y2) * (x0 - x2);

            const float su = e20 * inv_two_a;
            const float sv = e01 * inv_two_a;
            const float sb0 = 1.0f - su - sv;

            if (use_top_left)
            {
                if (!top_left_inside_edge(vc, va, s2, s0, qx, qy, sgn, opts.y_direction) ||
                    !top_left_inside_edge(va, vb, s0, s1, qx, qy, sgn, opts.y_direction) ||
                    !top_left_inside_edge(vb, vc, s1, s2, qx, qy, sgn, opts.y_direction))
                {
                    continue;
                }
            }
            else
            {
                if (su < -eps || sv < -eps || sb0 < -eps)
                    continue;
            }

            float ndc_z = 0.0f;
            float orig_u = 0.0f;
            float orig_v = 0.0f;

            if (opts.geometry_mode == GeometryMode::RayPlane)
            {
                if (!eval_ray_plane_pixel(pi, pj, vp, opts, mvp, *ndc2world, p0, p1, p2, orig_u, orig_v, ndc_z))
                    continue;
            }
            else
            {
                ndc_z = sb0 * d0 + su * d1 + sv * d2;
                const float inv_w = sb0 * iw0 + su * iw1 + sv * iw2;
                if (std::fabs(inv_w) <= 1e-20f)
                    continue;
                const float w_interp = 1.0f / inv_w;
                orig_u = (sb0 * a.bary[1] * iw0 + su * b.bary[1] * iw1 + sv * c.bary[1] * iw2) * w_interp;
                orig_v = (sb0 * a.bary[2] * iw0 + su * b.bary[2] * iw1 + sv * c.bary[2] * iw2) * w_interp;
            }

            if (opts.clip_depth_range && (ndc_z < opts.min_depth || ndc_z > opts.max_depth))
                continue;

            const std::size_t idx = row_off + static_cast<std::size_t>(pi);
            if (is_depth_better(ndc_z, zbuf[idx], opts.depth_compare))
            {
                zbuf[idx] = ndc_z;
                out_geom.pixels[idx] = GeometryPixel{
                    orig_u,
                    orig_v,
                    map_output_depth(ndc_z, opts.depth_mapping),
                    tri_id_1based};
            }
        }
    }
}

struct PreparedTri
{
    Vec2 s0;
    Vec2 s1;
    Vec2 s2;
    uint32_t i0;
    uint32_t i1;
    uint32_t i2;
    float sgn;
    float u_base; // u at (ixmin, iymin)
    float v_base; // v at (ixmin, iymin)
    float du_dx;
    float du_dy;
    float dv_dx;
    float dv_dy;
    float d0;
    float d1;
    float d2;
    int ixmin;
    int ixmax;
    int iymin;
    int iymax;
    uint32_t tri_id;
};

inline void rasterize_prepared_in_rows(
    const PreparedTri &tri,
    int y_lo,
    int y_hi,
    int canvas_width,
    const MeshView &mesh,
    const Mat4 &mvp,
    const Mat4 *ndc2world,
    const Viewport &vp,
    const RasterizeOptions &opts,
    float *zbuf,
    GeometryPixel *pixels) noexcept
{
    const int py_start = std::max(tri.iymin, y_lo);
    const int py_end = std::min(tri.iymax, y_hi);
    if (py_start > py_end)
        return;

    const float du_dx = tri.du_dx;
    const float dv_dx = tri.dv_dx;
    const float d0 = tri.d0;
    const float d1 = tri.d1;
    const float d2 = tri.d2;
    const int ixmin = tri.ixmin;
    const int ixmax = tri.ixmax;
    const int iymin = tri.iymin;
    const uint32_t tri_id = tri.tri_id;
    const float eps = opts.edge_epsilon;
    const bool use_top_left = (opts.fill_rule == FillRule::TopLeft);
    const bool ray_plane = (opts.geometry_mode == GeometryMode::RayPlane);

    Vec3 p0{}, p1{}, p2{};
    if (ray_plane)
    {
        p0 = {mesh.positions[3 * tri.i0 + 0], mesh.positions[3 * tri.i0 + 1], mesh.positions[3 * tri.i0 + 2]};
        p1 = {mesh.positions[3 * tri.i1 + 0], mesh.positions[3 * tri.i1 + 1], mesh.positions[3 * tri.i1 + 2]};
        p2 = {mesh.positions[3 * tri.i2 + 0], mesh.positions[3 * tri.i2 + 1], mesh.positions[3 * tri.i2 + 2]};
    }

    for (int pj = py_start; pj <= py_end; ++pj)
    {
        const float dy = static_cast<float>(pj - iymin);
        const float qy = static_cast<float>(pj);
        const float u_row = tri.u_base + dy * tri.du_dy;
        const float v_row = tri.v_base + dy * tri.dv_dy;
        const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(canvas_width);

        for (int pi = ixmin; pi <= ixmax; ++pi)
        {
            const float dx = static_cast<float>(pi - ixmin);
            const float u_bary = u_row + dx * du_dx;
            const float v_bary = v_row + dx * dv_dx;
            const float b0 = 1.0f - u_bary - v_bary;

            if (use_top_left)
            {
                const float qx = static_cast<float>(pi);
                if (!top_left_inside_edge(tri.i2, tri.i0, tri.s2, tri.s0, qx, qy, tri.sgn, opts.y_direction) ||
                    !top_left_inside_edge(tri.i0, tri.i1, tri.s0, tri.s1, qx, qy, tri.sgn, opts.y_direction) ||
                    !top_left_inside_edge(tri.i1, tri.i2, tri.s1, tri.s2, qx, qy, tri.sgn, opts.y_direction))
                {
                    continue;
                }
            }
            else
            {
                if (u_bary < -eps || v_bary < -eps || b0 < -eps)
                    continue;
            }

            float out_u = u_bary;
            float out_v = v_bary;
            float ndc_z = 0.0f;

            if (ray_plane)
            {
                if (!eval_ray_plane_pixel(pi, pj, vp, opts, mvp, *ndc2world, p0, p1, p2, out_u, out_v, ndc_z))
                    continue;
            }
            else
            {
                ndc_z = b0 * d0 + u_bary * d1 + v_bary * d2;
            }

            if (opts.clip_depth_range && (ndc_z < opts.min_depth || ndc_z > opts.max_depth))
                continue;

            const std::size_t idx = row_off + static_cast<std::size_t>(pi);
            if (is_depth_better(ndc_z, zbuf[idx], opts.depth_compare))
            {
                zbuf[idx] = ndc_z;
                pixels[idx] = GeometryPixel{
                    out_u,
                    out_v,
                    map_output_depth(ndc_z, opts.depth_mapping),
                    tri_id};
            }
        }
    }
}

[[nodiscard]] Result<std::vector<Viewport>> resolve_geom_viewports(
    const GeometryBuffer &geom,
    std::span<const Mat4> mvps)
{
    if (mvps.size() != 1)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "Expected 1 MVP for single-camera op"});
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

Result<void> rasterize(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
    if (auto ok = validate_mesh_indices(mesh); !ok)
        return ok;
    if (auto ok = validate_resolution_channels(canvas_res, 1); !ok)
        return std::unexpected(ok.error());
    if (auto ok = validate_viewports(mvps, viewports, canvas_res); !ok)
        return ok;
    if (auto ok = validate_rasterize_options(opts); !ok)
        return ok;

    out_geom.resize(canvas_res, opts.effective_background_depth());
    out_geom.options = opts;
    out_geom.viewports.assign(viewports.begin(), viewports.end());

    const std::size_t num_verts = mesh.num_vertices();
    const std::size_t num_tris = mesh.num_triangles();
    if (num_verts == 0 || num_tris == 0)
        return {};

    const float default_z_init = (opts.depth_compare == DepthCompare::Greater)
                                     ? -std::numeric_limits<float>::infinity()
                                     : std::numeric_limits<float>::infinity();
    const float z_init = opts.z_buffer_init.value_or(default_z_init);
    std::vector<float> zbuf(canvas_res.num_pixels(), z_init);

    const std::size_t n_threads = parallel_num_threads();

    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
        const Mat4 &mvp = mvps[cam];
        const Viewport &vp = viewports[cam];
        const float m11 = mvp[11];

        std::optional<Mat4> ndc2world;
        if (opts.geometry_mode == GeometryMode::RayPlane)
        {
            ndc2world = invert_mat4(mvp);
            if (!ndc2world.has_value())
            {
                return std::unexpected(Error{
                    ErrorCode::InvalidArgument,
                    "MVP matrix is singular (cannot invert for GeometryMode::RayPlane)"});
            }
        }
        const Mat4 *ndc2world_ptr = ndc2world.has_value() ? &(*ndc2world) : nullptr;

        const auto proj = project_vertices_viewport(mesh, mvp, vp, opts);

        std::vector<PreparedTri> prepared;
        prepared.reserve(num_tris);

        for (std::size_t t = 0; t < num_tris; ++t)
        {
            const uint32_t i0 = mesh.indices[3 * t + 0];
            const uint32_t i1 = mesh.indices[3 * t + 1];
            const uint32_t i2 = mesh.indices[3 * t + 2];

            const Vec4 &c0 = proj.clip[i0];
            const Vec4 &c1 = proj.clip[i1];
            const Vec4 &c2 = proj.clip[i2];

            const bool v0_ok = is_valid_clip_w(c0[3], opts.clip_w_mode, m11);
            const bool v1_ok = is_valid_clip_w(c1[3], opts.clip_w_mode, m11);
            const bool v2_ok = is_valid_clip_w(c2[3], opts.clip_w_mode, m11);

            if (opts.clip_w_mode == ClipWMode::MatrixSign && (!v0_ok || !v1_ok || !v2_ok))
                continue;

            bool needs_clip = !v0_ok || !v1_ok || !v2_ok;
            if (!needs_clip && opts.clip_near_plane)
            {
                const float d_near0 = near_plane_dist(c0, opts.clip_w_mode, m11, opts.near_w_epsilon);
                const float d_near1 = near_plane_dist(c1, opts.clip_w_mode, m11, opts.near_w_epsilon);
                const float d_near2 = near_plane_dist(c2, opts.clip_w_mode, m11, opts.near_w_epsilon);
                if (d_near0 < 0.0f || d_near1 < 0.0f || d_near2 < 0.0f)
                    needs_clip = true;
            }
            else if (!needs_clip && opts.clip_w_mode == ClipWMode::Positive)
            {
                if (c0[3] <= opts.near_w_epsilon || c1[3] <= opts.near_w_epsilon || c2[3] <= opts.near_w_epsilon)
                    needs_clip = true;
            }
            else if (!needs_clip && opts.clip_w_mode == ClipWMode::Negative)
            {
                if (-c0[3] <= opts.near_w_epsilon || -c1[3] <= opts.near_w_epsilon || -c2[3] <= opts.near_w_epsilon)
                    needs_clip = true;
            }

            if (needs_clip)
            {
                if (!opts.clip_near_plane)
                    continue;

                std::array<ClipVert, 4> poly{};
                const std::size_t n = clip_triangle_near_plane(
                    ClipVert{c0, Vec3{1.0f, 0.0f, 0.0f}},
                    ClipVert{c1, Vec3{0.0f, 1.0f, 0.0f}},
                    ClipVert{c2, Vec3{0.0f, 0.0f, 1.0f}},
                    opts.clip_w_mode,
                    m11,
                    opts.near_w_epsilon,
                    poly);
                if (n >= 3)
                {
                    const auto tri_id = static_cast<uint32_t>(t + 1);
                    const Vec3 p0{mesh.positions[3 * i0 + 0], mesh.positions[3 * i0 + 1], mesh.positions[3 * i0 + 2]};
                    const Vec3 p1{mesh.positions[3 * i1 + 0], mesh.positions[3 * i1 + 1], mesh.positions[3 * i1 + 2]};
                    const Vec3 p2{mesh.positions[3 * i2 + 0], mesh.positions[3 * i2 + 1], mesh.positions[3 * i2 + 2]};
                    rasterize_clipped_subtriangle(
                        poly[0], poly[1], poly[2], tri_id, i0, i1, i2,
                        mvp, ndc2world_ptr, p0, p1, p2, vp, canvas_res, opts, zbuf, out_geom);
                    if (n == 4)
                    {
                        rasterize_clipped_subtriangle(
                            poly[0], poly[2], poly[3], tri_id, i0, i1, i2,
                            mvp, ndc2world_ptr, p0, p1, p2, vp, canvas_res, opts, zbuf, out_geom);
                    }
                }
                continue;
            }

            const Vec2 &s0 = proj.scr[i0];
            const Vec2 &s1 = proj.scr[i1];
            const Vec2 &s2 = proj.scr[i2];
            const float x0 = s0[0], y0 = s0[1];
            const float x1 = s1[0], y1 = s1[1];
            const float x2 = s2[0], y2 = s2[1];

            const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
            if (std::fabs(two_a) < kEpsDegen || should_cull(two_a, opts.cull_mode, opts.y_direction))
                continue;

            const int ixmin = std::max(vp.x, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
            const int ixmax = std::min(vp.x + vp.width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
            const int iymin = std::max(vp.y, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
            const int iymax = std::min(vp.y + vp.height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
            if (ixmin > ixmax || iymin > iymax)
                continue;

            const float inv_two_a = 1.0f / two_a;
            const float sgn = (two_a > 0.0f) ? 1.0f : -1.0f;
            const float d0 = c0[2] / c0[3];
            const float d1 = c1[2] / c1[3];
            const float d2 = c2[2] / c2[3];
            const float du_dx = (y0 - y2) * inv_two_a;
            const float du_dy = -(x0 - x2) * inv_two_a;
            const float dv_dx = (y1 - y0) * inv_two_a;
            const float dv_dy = -(x1 - x0) * inv_two_a;

            const float qx0 = static_cast<float>(ixmin);
            const float qy0 = static_cast<float>(iymin);
            const float u_base = ((qx0 - x2) * (y0 - y2) - (qy0 - y2) * (x0 - x2)) * inv_two_a;
            const float v_base = ((qx0 - x0) * (y1 - y0) - (qy0 - y0) * (x1 - x0)) * inv_two_a;

            prepared.push_back(PreparedTri{
                s0, s1, s2, i0, i1, i2, sgn,
                u_base, v_base,
                du_dx, du_dy, dv_dx, dv_dy,
                d0, d1, d2,
                ixmin, ixmax, iymin, iymax,
                static_cast<uint32_t>(t + 1)});
        }

        if (prepared.empty())
            continue;

        GeometryPixel *pixels = out_geom.pixels.data();
        if (n_threads <= 1 || prepared.size() < 64 || vp.height < 32)
        {
            for (const auto &tri : prepared)
            {
                rasterize_prepared_in_rows(
                    tri, vp.y, vp.y + vp.height - 1, canvas_res.width,
                    mesh, mvp, ndc2world_ptr, vp, opts, zbuf.data(), pixels);
            }
            continue;
        }

        constexpr int kBandHeight = 16;
        const std::size_t n_bands = static_cast<std::size_t>((vp.height + kBandHeight - 1) / kBandHeight);
        std::vector<std::vector<uint32_t>> band_tris(n_bands);
        const std::size_t approx_per_band = std::max<std::size_t>(8, (prepared.size() * 2) / n_bands);
        for (auto &b : band_tris)
            b.reserve(approx_per_band);

        for (std::size_t idx = 0; idx < prepared.size(); ++idx)
        {
            const int b0 = (prepared[idx].iymin - vp.y) / kBandHeight;
            const int b1 = (prepared[idx].iymax - vp.y) / kBandHeight;
            for (int b = b0; b <= b1; ++b)
                band_tris[static_cast<std::size_t>(b)].push_back(static_cast<uint32_t>(idx));
        }

        parallel_for(n_bands, [&](std::size_t b_begin, std::size_t b_end)
        {
            for (std::size_t b = b_begin; b < b_end; ++b)
            {
                const int y_lo = vp.y + static_cast<int>(b) * kBandHeight;
                const int y_hi = std::min(vp.y + vp.height - 1, y_lo + kBandHeight - 1);
                for (const uint32_t tri_idx : band_tris[b])
                {
                    rasterize_prepared_in_rows(
                        prepared[tri_idx], y_lo, y_hi, canvas_res.width,
                        mesh, mvp, ndc2world_ptr, vp, opts, zbuf.data(), pixels);
                }
            }
        }, 1);
    }

    return {};
}

Result<void> rasterize(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
    const Viewport vp{0, 0, res.width, res.height};
    return rasterize(
        mesh,
        std::span<const Mat4>(&mvp, 1),
        std::span<const Viewport>(&vp, 1),
        res,
        out_geom,
        opts);
}

Result<void> rasterize_backward(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
    if (auto ok = validate_mesh_indices(mesh); !ok)
        return ok;
    if (auto ok = validate_geometry_buffer(geom, mesh.num_triangles()); !ok)
        return ok;
    if (auto ok = validate_rasterize_options(geom.options); !ok)
        return ok;
    if (auto ok = validate_viewports(mvps, viewports, geom.resolution); !ok)
        return ok;

    const std::size_t num_verts = mesh.num_vertices();
    if (dL_d_positions.size() < num_verts * 3)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

    const std::size_t n_pixels = geom.resolution.num_pixels();
    const bool has_uv = !grad_in.dL_d_uv.empty();
    const bool has_depth = !grad_in.dL_d_depth.empty();
    const bool has_clip_w = !grad_in.dL_d_clip_w.empty();

    if (has_uv && grad_in.dL_d_uv.size() < n_pixels * 2)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv span too small"});
    if (has_depth && grad_in.dL_d_depth.size() < n_pixels)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_depth span too small"});
    if (has_clip_w && grad_in.dL_d_clip_w.size() < mvps.size() * num_verts)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

    if (num_verts == 0 || (!has_uv && !has_depth && !has_clip_w))
        return {};

    const Resolution res = geom.resolution;
    const RasterizeOptions &opts = geom.options;
    const float depth_scale = (opts.depth_mapping == DepthMapping::ZeroToOne) ? 0.5f : 1.0f;
    const std::size_t n_threads = parallel_num_threads();

    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
        const Mat4 &mvp = mvps[cam];
        const Viewport &vp = viewports[cam];

        if (opts.geometry_mode == GeometryMode::RayPlane)
        {
            const auto ndc2world_opt = invert_mat4(mvp);
            if (!ndc2world_opt.has_value())
            {
                return std::unexpected(Error{
                    ErrorCode::InvalidArgument,
                    "MVP matrix is singular (cannot invert for GeometryMode::RayPlane)"});
            }
            const Mat4 &ndc2world = *ndc2world_opt;

            if (has_uv || has_depth)
            {
                std::vector<std::vector<float>> tl_world(n_threads);
                for (auto &b : tl_world)
                    b.assign(num_verts * 3, 0.0f);

                parallel_for_indexed(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end, std::size_t tid)
                {
                    auto &acc = tl_world[tid];
                    for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
                    {
                        const int pj = vp.y + static_cast<int>(ly);
                        const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(res.width);
                        for (int lx = 0; lx < vp.width; ++lx)
                        {
                            const int pi = vp.x + lx;
                            const std::size_t idx = row_off + static_cast<std::size_t>(pi);
                            const GeometryPixel &gp = geom.pixels[idx];
                            if (gp.tri_id == 0)
                                continue;

                            const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
                            const uint32_t i0 = mesh.indices[3 * tri_idx + 0];
                            const uint32_t i1 = mesh.indices[3 * tri_idx + 1];
                            const uint32_t i2 = mesh.indices[3 * tri_idx + 2];

                            const float g_uv0 = has_uv ? grad_in.dL_d_uv[2 * idx + 0] : 0.0f;
                            const float g_uv1 = has_uv ? grad_in.dL_d_uv[2 * idx + 1] : 0.0f;
                            const float g_d = has_depth ? (grad_in.dL_d_depth[idx] * depth_scale) : 0.0f;
                            if (g_uv0 == 0.0f && g_uv1 == 0.0f && g_d == 0.0f)
                                continue;

                            const Vec3 p0{mesh.positions[3 * i0 + 0], mesh.positions[3 * i0 + 1], mesh.positions[3 * i0 + 2]};
                            const Vec3 p1{mesh.positions[3 * i1 + 0], mesh.positions[3 * i1 + 1], mesh.positions[3 * i1 + 2]};
                            const Vec3 p2{mesh.positions[3 * i2 + 0], mesh.positions[3 * i2 + 1], mesh.positions[3 * i2 + 2]};

                            const Vec2 ndc = pixel_to_ndc(pi, pj, vp, opts);
                            Vec3 ray_org{}, ray_dir{};
                            if (!ray_for_pixel_ndc(ndc, ndc2world, ray_org, ray_dir))
                                continue;

                            float dL_dt = 0.0f;
                            if (g_d != 0.0f)
                            {
                                float t = 0.0f, u_hit = 0.0f, v_hit = 0.0f;
                                if (!ray_tri_plane_intersect(p0, p1, p2, ray_org, ray_dir, t, u_hit, v_hit))
                                    continue;
                                const Vec4 q{
                                    ray_org[0] + t * ray_dir[0],
                                    ray_org[1] + t * ray_dir[1],
                                    ray_org[2] + t * ray_dir[2],
                                    1.0f};
                                const Vec4 cq = apply_mvp(q, mvp);
                                if (std::fabs(cq[3]) <= 1e-12f)
                                    continue;
                                const Vec4 dL_dclip_q{
                                    0.0f,
                                    0.0f,
                                    g_d / cq[3],
                                    -g_d * cq[2] / (cq[3] * cq[3])};
                                const Vec3 dL_dq = apply_mvp_transpose_3(dL_dclip_q, mvp);
                                dL_dt = vec3_dot(dL_dq, ray_dir);
                            }

                            Vec3 dp0{}, dp1{}, dp2{};
                            if (!ray_tri_plane_intersect_bwd(p0, p1, p2, ray_org, ray_dir, dL_dt, g_uv0, g_uv1, dp0, dp1, dp2))
                                continue;

                            for (int d = 0; d < 3; ++d)
                            {
                                acc[3 * i0 + d] += dp0[d];
                                acc[3 * i1 + d] += dp1[d];
                                acc[3 * i2 + d] += dp2[d];
                            }
                        }
                    }
                }, 16);

                for (std::size_t t = 0; t < n_threads; ++t)
                {
                    const auto &acc = tl_world[t];
                    for (std::size_t i = 0; i < num_verts * 3; ++i)
                        dL_d_positions[i] += acc[i];
                }
            }
            continue;
        }

        const auto proj = project_vertices_viewport(mesh, mvp, vp, opts);
        const float half_w = 0.5f * static_cast<float>(vp.width);
        const float half_h = (opts.y_direction == YDirection::Down ? -0.5f : 0.5f) * static_cast<float>(vp.height);

        std::vector<Vec4> dL_dclip_acc(num_verts, Vec4{0.0f, 0.0f, 0.0f, 0.0f});
        if (has_clip_w)
        {
            const std::size_t w_base = cam * num_verts;
            for (std::size_t vi = 0; vi < num_verts; ++vi)
                dL_dclip_acc[vi][3] += grad_in.dL_d_clip_w[w_base + vi];
        }

        if (has_uv || has_depth)
        {
            std::vector<std::vector<Vec4>> tl_clip(n_threads);
            for (auto &b : tl_clip)
                b.assign(num_verts, Vec4{0.0f, 0.0f, 0.0f, 0.0f});

            parallel_for_indexed(static_cast<std::size_t>(vp.height), [&](std::size_t ly_begin, std::size_t ly_end, std::size_t tid)
            {
                auto &acc = tl_clip[tid];
                for (std::size_t ly = ly_begin; ly < ly_end; ++ly)
                {
                    const int pj = vp.y + static_cast<int>(ly);
                    const float qy = static_cast<float>(pj);
                    const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(res.width);
                    for (int lx = 0; lx < vp.width; ++lx)
                    {
                        const int pi = vp.x + lx;
                        const std::size_t idx = row_off + static_cast<std::size_t>(pi);
                        const GeometryPixel &gp = geom.pixels[idx];
                        if (gp.tri_id == 0)
                            continue;

                        const std::size_t tri_idx = static_cast<std::size_t>(gp.tri_id - 1);
                        const uint32_t i0 = mesh.indices[3 * tri_idx + 0];
                        const uint32_t i1 = mesh.indices[3 * tri_idx + 1];
                        const uint32_t i2 = mesh.indices[3 * tri_idx + 2];

                        const Vec4 &c0 = proj.clip[i0];
                        const Vec4 &c1 = proj.clip[i1];
                        const Vec4 &c2 = proj.clip[i2];
                        if (std::fabs(c0[3]) <= 1e-12f || std::fabs(c1[3]) <= 1e-12f || std::fabs(c2[3]) <= 1e-12f)
                            continue;

                        const float u = gp.u;
                        const float v = gp.v;
                        const float b0 = 1.0f - u - v;

                        float dL_du = has_uv ? grad_in.dL_d_uv[2 * idx + 0] : 0.0f;
                        float dL_dv = has_uv ? grad_in.dL_d_uv[2 * idx + 1] : 0.0f;

                        if (has_depth)
                        {
                            const float g_d = grad_in.dL_d_depth[idx] * depth_scale;
                            if (g_d != 0.0f)
                            {
                                const float d0 = c0[2] / c0[3];
                                const float d1 = c1[2] / c1[3];
                                const float d2 = c2[2] / c2[3];

                                dL_du += g_d * (d1 - d0);
                                dL_dv += g_d * (d2 - d0);

                                const uint32_t vids[3] = {i0, i1, i2};
                                const float bary[3] = {b0, u, v};
                                for (int k = 0; k < 3; ++k)
                                {
                                    const uint32_t vi = vids[k];
                                    const float cw = proj.clip[vi][3];
                                    const float cz = proj.clip[vi][2];
                                    acc[vi][2] += g_d * bary[k] / cw;
                                    acc[vi][3] += -g_d * bary[k] * cz / (cw * cw);
                                }
                            }
                        }

                        if (dL_du == 0.0f && dL_dv == 0.0f)
                            continue;

                        const float x0 = proj.scr[i0][0], y0 = proj.scr[i0][1];
                        const float x1 = proj.scr[i1][0], y1 = proj.scr[i1][1];
                        const float x2 = proj.scr[i2][0], y2 = proj.scr[i2][1];

                        const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
                        if (std::fabs(two_a) < kEpsDegen)
                            continue;
                        const float inv_two_a = 1.0f / two_a;

                        const float qx = static_cast<float>(pi);

                        const float dE20_dx[3] = {-(qy - y2), 0.0f, (qy - y0)};
                        const float dE20_dy[3] = {(qx - x2), 0.0f, (x0 - qx)};
                        const float dE01_dx[3] = {(qy - y1), -(qy - y0), 0.0f};
                        const float dE01_dy[3] = {(x1 - qx), (qx - x0), 0.0f};

                        const float d2A_dx[3] = {(y2 - y1), (y0 - y2), -(y0 - y1)};
                        const float d2A_dy[3] = {-(x2 - x1), (x2 - x0), (x0 - x1)};

                        const uint32_t vids[3] = {i0, i1, i2};
                        for (int k = 0; k < 3; ++k)
                        {
                            const float du_dxk = (dE20_dx[k] - u * d2A_dx[k]) * inv_two_a;
                            const float du_dyk = (dE20_dy[k] - u * d2A_dy[k]) * inv_two_a;
                            const float dv_dxk = (dE01_dx[k] - v * d2A_dx[k]) * inv_two_a;
                            const float dv_dyk = (dE01_dy[k] - v * d2A_dy[k]) * inv_two_a;

                            const float dL_dsx = dL_du * du_dxk + dL_dv * dv_dxk;
                            const float dL_dsy = dL_du * du_dyk + dL_dv * dv_dyk;

                            const uint32_t vi = vids[k];
                            const float cx = proj.clip[vi][0];
                            const float cy = proj.clip[vi][1];
                            const float cw = proj.clip[vi][3];
                            const float cw2 = cw * cw;

                            acc[vi][0] += dL_dsx * half_w / cw;
                            acc[vi][1] += dL_dsy * half_h / cw;
                            acc[vi][3] += dL_dsx * half_w * (-cx / cw2) +
                                          dL_dsy * half_h * (-cy / cw2);
                        }
                    }
                }
            }, 16);

            for (std::size_t t = 0; t < n_threads; ++t)
            {
                const auto &acc = tl_clip[t];
                for (std::size_t vi = 0; vi < num_verts; ++vi)
                {
                    dL_dclip_acc[vi][0] += acc[vi][0];
                    dL_dclip_acc[vi][1] += acc[vi][1];
                    dL_dclip_acc[vi][2] += acc[vi][2];
                    dL_dclip_acc[vi][3] += acc[vi][3];
                }
            }
        }

        for (std::size_t vi = 0; vi < num_verts; ++vi)
        {
            const Vec4 &gc = dL_dclip_acc[vi];
            if (gc[0] == 0.0f && gc[1] == 0.0f && gc[2] == 0.0f && gc[3] == 0.0f)
                continue;
            const Vec3 gm = apply_mvp_transpose_3(gc, mvp);
            dL_d_positions[3 * vi + 0] += gm[0];
            dL_d_positions[3 * vi + 1] += gm[1];
            dL_d_positions[3 * vi + 2] += gm[2];
        }
    }

    return {};
}

Result<void> rasterize_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
    auto vps = resolve_geom_viewports(geom, std::span<const Mat4>(&mvp, 1));
    if (!vps)
        return std::unexpected(vps.error());
    return rasterize_backward(
        mesh,
        std::span<const Mat4>(&mvp, 1),
        *vps,
        geom,
        grad_in,
        dL_d_positions);
}

Result<void> extract_tri_id(
    const GeometryBuffer &geom,
    ScalarBuffer<uint32_t> &out_tri_id)
{
    if (auto ok = validate_geometry_buffer(geom, 0, false); !ok)
        return ok;

    out_tri_id.resize(geom.resolution, 0);
    const std::size_t n = geom.pixels.size();
    for (std::size_t i = 0; i < n; ++i)
        out_tri_id.data[i] = geom.pixels[i].tri_id;
    return {};
}

Result<void> extract_depth(
    const GeometryBuffer &geom,
    ScalarBuffer<float> &out_depth)
{
    if (auto ok = validate_geometry_buffer(geom, 0, false); !ok)
        return ok;

    out_depth.resize(geom.resolution, geom.options.effective_background_depth());
    const std::size_t n = geom.pixels.size();
    for (std::size_t i = 0; i < n; ++i)
        out_depth.data[i] = geom.pixels[i].depth;
    return {};
}

Result<void> extract_silhouette(
    const GeometryBuffer &geom,
    ImageBuffer &out_silhouette,
    float foreground_value,
    float background_value)
{
    if (auto ok = validate_geometry_buffer(geom, 0, false); !ok)
        return ok;
    if (!std::isfinite(foreground_value) || !std::isfinite(background_value))
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Silhouette fill values must be finite"});

    out_silhouette.resize(geom.resolution, 1, background_value);
    const std::size_t n = geom.pixels.size();
    for (std::size_t i = 0; i < n; ++i)
        out_silhouette.data[i] = (geom.pixels[i].tri_id != 0) ? foreground_value : background_value;
    return {};
}

Result<void> pix2tri(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts)
{
    GeometryBuffer geom;
    if (auto r = rasterize(mesh, mvp, res, geom, opts); !r)
        return r;
    return extract_tri_id(geom, out_tri_id);
}

Result<void> pix2tri(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts)
{
    GeometryBuffer geom;
    if (auto r = rasterize(mesh, mvps, viewports, canvas_res, geom, opts); !r)
        return r;
    return extract_tri_id(geom, out_tri_id);
}

Result<void> pix2depth(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts)
{
    GeometryBuffer geom;
    if (auto r = rasterize(mesh, mvp, res, geom, opts); !r)
        return r;
    return extract_depth(geom, out_depth);
}

Result<void> pix2depth(
    const MeshView &mesh,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts)
{
    GeometryBuffer geom;
    if (auto r = rasterize(mesh, mvps, viewports, canvas_res, geom, opts); !r)
        return r;
    return extract_depth(geom, out_depth);
}

} // namespace barygrad::cpu
