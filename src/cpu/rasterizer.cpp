#include "barygrad/cpu/ops.hpp"
#include "core/math_internal.hpp"
#include "core/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

// Note: two_a = (x0 - x1)*(y2 - y1) - (y0 - y1)*(x2 - x1) = -cross(p1-p0, p2-p0).
// In Y-up screen space, CCW (front-facing) triangles have two_a < 0, CW (back-facing) have two_a > 0.
[[nodiscard]] bool should_cull(float two_a, CullMode mode) noexcept
{
    if (mode == CullMode::Back)
        return two_a > 0.0f;
    if (mode == CullMode::Front)
        return two_a < 0.0f;
    return false;
}

struct ClipVert
{
    Vec4 clip;
    Vec3 bary; // original triangle barycentric weights (b0, u, v)
};

// Sutherland-Hodgman clip against homogeneous plane w >= near_w_eps.
// Returns up to 4 vertices (triangle -> triangle or quad).
[[nodiscard]] std::size_t clip_triangle_near_w(
    const ClipVert &v0,
    const ClipVert &v1,
    const ClipVert &v2,
    float near_w_eps,
    std::array<ClipVert, 4> &out_poly) noexcept
{
    const ClipVert in[3] = {v0, v1, v2};
    std::size_t out_n = 0;

    for (int i = 0; i < 3; ++i)
    {
        const ClipVert &a = in[i];
        const ClipVert &b = in[(i + 1) % 3];
        const float da = a.clip[3] - near_w_eps;
        const float db = b.clip[3] - near_w_eps;
        const bool ina = da >= 0.0f;
        const bool inb = db >= 0.0f;

        if (ina && inb)
        {
            out_poly[out_n++] = b;
        }
        else if (ina && !inb)
        {
            const float t = da / (da - db);
            ClipVert mid{};
            for (int k = 0; k < 4; ++k)
                mid.clip[k] = a.clip[k] + t * (b.clip[k] - a.clip[k]);
            for (int k = 0; k < 3; ++k)
                mid.bary[k] = a.bary[k] + t * (b.bary[k] - a.bary[k]);
            out_poly[out_n++] = mid;
        }
        else if (!ina && inb)
        {
            const float t = da / (da - db);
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

void rasterize_clipped_subtriangle(
    const ClipVert &a,
    const ClipVert &b,
    const ClipVert &c,
    uint32_t tri_id_1based,
    Resolution res,
    const RasterizeOptions &opts,
    GeometryBuffer &out_geom) noexcept
{
    const Vec2 s0 = ndc_to_screen(Vec2{a.clip[0] / a.clip[3], a.clip[1] / a.clip[3]}, res);
    const Vec2 s1 = ndc_to_screen(Vec2{b.clip[0] / b.clip[3], b.clip[1] / b.clip[3]}, res);
    const Vec2 s2 = ndc_to_screen(Vec2{c.clip[0] / c.clip[3], c.clip[1] / c.clip[3]}, res);

    const float x0 = s0[0], y0 = s0[1];
    const float x1 = s1[0], y1 = s1[1];
    const float x2 = s2[0], y2 = s2[1];

    const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
    if (std::fabs(two_a) < kEpsDegen || should_cull(two_a, opts.cull_mode))
        return;

    const float inv_two_a = 1.0f / two_a;
    const float eps = opts.edge_epsilon;

    const int ixmin = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    const int ixmax = std::min(res.width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    const int iymin = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    const int iymax = std::min(res.height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

    const float d0 = a.clip[2] / a.clip[3];
    const float d1 = b.clip[2] / b.clip[3];
    const float d2 = c.clip[2] / c.clip[3];

    const float iw0 = 1.0f / a.clip[3];
    const float iw1 = 1.0f / b.clip[3];
    const float iw2 = 1.0f / c.clip[3];

    for (int pj = iymin; pj <= iymax; ++pj)
    {
        const float qy = static_cast<float>(pj);
        const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(res.width);
        for (int pi = ixmin; pi <= ixmax; ++pi)
        {
            const float qx = static_cast<float>(pi);
            const float e01 = (qx - x0) * (y1 - y0) - (qy - y0) * (x1 - x0);
            const float e20 = (qx - x2) * (y0 - y2) - (qy - y2) * (x0 - x2);

            const float su = e20 * inv_two_a;
            const float sv = e01 * inv_two_a;
            const float sb0 = 1.0f - su - sv;

            if (su < -eps || sv < -eps || sb0 < -eps)
                continue;

            const float depth = sb0 * d0 + su * d1 + sv * d2;
            if (depth < opts.min_depth || depth > opts.max_depth)
                continue;

            const std::size_t idx = row_off + static_cast<std::size_t>(pi);
            if (depth < out_geom.pixels[idx].depth)
            {
                // Perspective-correct mapping back to original triangle barycentric (u, v)
                const float inv_w = sb0 * iw0 + su * iw1 + sv * iw2;
                const float w_interp = 1.0f / inv_w;
                const float orig_u = (sb0 * a.bary[1] * iw0 + su * b.bary[1] * iw1 + sv * c.bary[1] * iw2) * w_interp;
                const float orig_v = (sb0 * a.bary[2] * iw0 + su * b.bary[2] * iw1 + sv * c.bary[2] * iw2) * w_interp;
                out_geom.pixels[idx] = GeometryPixel{orig_u, orig_v, depth, tri_id_1based};
            }
        }
    }
}

struct PreparedTri
{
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
    int width,
    float eps,
    float min_depth,
    float max_depth,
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

    for (int pj = py_start; pj <= py_end; ++pj)
    {
        const float dy = static_cast<float>(pj - iymin);
        const float u_row = tri.u_base + dy * tri.du_dy;
        const float v_row = tri.v_base + dy * tri.dv_dy;
        const std::size_t row_off = static_cast<std::size_t>(pj) * static_cast<std::size_t>(width);

        for (int pi = ixmin; pi <= ixmax; ++pi)
        {
            const float dx = static_cast<float>(pi - ixmin);
            const float u_bary = u_row + dx * du_dx;
            const float v_bary = v_row + dx * dv_dx;
            const float b0 = 1.0f - u_bary - v_bary;
            if (u_bary < -eps || v_bary < -eps || b0 < -eps)
                continue;

            const float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
            if (depth < min_depth || depth > max_depth)
                continue;

            const std::size_t idx = row_off + static_cast<std::size_t>(pi);
            if (depth < pixels[idx].depth)
            {
                pixels[idx] = GeometryPixel{u_bary, v_bary, depth, tri_id};
            }
        }
    }
}

} // namespace

Result<void> rasterize(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts)
{
    if (!mesh.valid())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView spans must be multiples of 3"});
    if (!res.valid())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Resolution must have positive width and height"});

    out_geom.resize(res, opts.clear_depth);

    const std::size_t num_verts = mesh.num_vertices();
    const std::size_t num_tris = mesh.num_triangles();
    if (num_verts == 0 || num_tris == 0)
        return {};

    const auto proj = project_vertices(mesh, mvp, res);
    const float eps = opts.edge_epsilon;
    const float min_d = opts.min_depth;
    const float max_d = opts.max_depth;
    const int width = res.width;
    const int height = res.height;

    std::vector<PreparedTri> prepared;
    prepared.reserve(num_tris);

    for (std::size_t t = 0; t < num_tris; ++t)
    {
        const uint32_t i0 = mesh.indices[3 * t + 0];
        const uint32_t i1 = mesh.indices[3 * t + 1];
        const uint32_t i2 = mesh.indices[3 * t + 2];

        if (i0 >= num_verts || i1 >= num_verts || i2 >= num_verts)
            continue;

        const Vec4 &c0 = proj.clip[i0];
        const Vec4 &c1 = proj.clip[i1];
        const Vec4 &c2 = proj.clip[i2];

        const bool any_behind = (c0[3] <= opts.near_w_epsilon ||
                                 c1[3] <= opts.near_w_epsilon ||
                                 c2[3] <= opts.near_w_epsilon);

        if (any_behind)
        {
            if (!opts.clip_near_plane)
                continue;

            std::array<ClipVert, 4> poly{};
            const std::size_t n = clip_triangle_near_w(
                ClipVert{c0, Vec3{1.0f, 0.0f, 0.0f}},
                ClipVert{c1, Vec3{0.0f, 1.0f, 0.0f}},
                ClipVert{c2, Vec3{0.0f, 0.0f, 1.0f}},
                opts.near_w_epsilon,
                poly);
            if (n >= 3)
            {
                const auto tri_id = static_cast<uint32_t>(t + 1);
                rasterize_clipped_subtriangle(poly[0], poly[1], poly[2], tri_id, res, opts, out_geom);
                if (n == 4)
                    rasterize_clipped_subtriangle(poly[0], poly[2], poly[3], tri_id, res, opts, out_geom);
            }
            continue;
        }

        const float x0 = proj.scr[i0][0], y0 = proj.scr[i0][1];
        const float x1 = proj.scr[i1][0], y1 = proj.scr[i1][1];
        const float x2 = proj.scr[i2][0], y2 = proj.scr[i2][1];

        const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
        if (std::fabs(two_a) < kEpsDegen || should_cull(two_a, opts.cull_mode))
            continue;

        const int ixmin = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        const int ixmax = std::min(width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        const int iymin = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        const int iymax = std::min(height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
        if (ixmin > ixmax || iymin > iymax)
            continue;

        const float inv_two_a = 1.0f / two_a;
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
            u_base, v_base,
            du_dx, du_dy, dv_dx, dv_dy,
            d0, d1, d2,
            ixmin, ixmax, iymin, iymax,
            static_cast<uint32_t>(t + 1)});
    }

    if (prepared.empty())
        return {};

    GeometryPixel *pixels = out_geom.pixels.data();
    const std::size_t n_threads = parallel_num_threads();

    if (n_threads <= 1 || prepared.size() < 64 || height < 32)
    {
        for (const auto &tri : prepared)
            rasterize_prepared_in_rows(tri, 0, height - 1, width, eps, min_d, max_d, pixels);
        return {};
    }

    // Horizontal row-band binning: each thread owns disjoint scanline bands,
    // giving lock-free, deterministic Z-buffer rasterization across all cores.
    constexpr int kBandHeight = 16;
    const std::size_t n_bands = static_cast<std::size_t>((height + kBandHeight - 1) / kBandHeight);
    std::vector<std::vector<uint32_t>> band_tris(n_bands);
    const std::size_t approx_per_band = std::max<std::size_t>(8, (prepared.size() * 2) / n_bands);
    for (auto &b : band_tris)
        b.reserve(approx_per_band);

    for (std::size_t idx = 0; idx < prepared.size(); ++idx)
    {
        const int b0 = prepared[idx].iymin / kBandHeight;
        const int b1 = prepared[idx].iymax / kBandHeight;
        for (int b = b0; b <= b1; ++b)
            band_tris[static_cast<std::size_t>(b)].push_back(static_cast<uint32_t>(idx));
    }

    parallel_for(n_bands, [&](std::size_t b_begin, std::size_t b_end)
    {
        for (std::size_t b = b_begin; b < b_end; ++b)
        {
            const int y_lo = static_cast<int>(b) * kBandHeight;
            const int y_hi = std::min(height - 1, y_lo + kBandHeight - 1);
            for (const uint32_t tri_idx : band_tris[b])
            {
                rasterize_prepared_in_rows(prepared[tri_idx], y_lo, y_hi, width, eps, min_d, max_d, pixels);
            }
        }
    }, 1);

    return {};
}

Result<void> rasterize_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions)
{
    if (!mesh.valid())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid MeshView"});
    if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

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
    if (has_clip_w && grad_in.dL_d_clip_w.size() < num_verts)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_clip_w span too small"});

    if (num_verts == 0 || (!has_uv && !has_depth && !has_clip_w))
        return {};

    const Resolution res = geom.resolution;
    const auto proj = project_vertices(mesh, mvp, res);
    const float half_w = 0.5f * static_cast<float>(res.width);
    const float half_h = 0.5f * static_cast<float>(res.height);

    std::vector<Vec4> dL_dclip_acc(num_verts, Vec4{0.0f, 0.0f, 0.0f, 0.0f});
    if (has_clip_w)
    {
        for (std::size_t vi = 0; vi < num_verts; ++vi)
            dL_dclip_acc[vi][3] += grad_in.dL_d_clip_w[vi];
    }

    if (has_uv || has_depth)
    {
        const std::size_t n_threads = parallel_num_threads();
        std::vector<std::vector<Vec4>> tl_clip(n_threads);
        for (auto &b : tl_clip)
            b.assign(num_verts, Vec4{0.0f, 0.0f, 0.0f, 0.0f});

        parallel_for_indexed(static_cast<std::size_t>(res.height), [&](std::size_t y_begin, std::size_t y_end, std::size_t tid)
        {
            auto &acc = tl_clip[tid];
            for (std::size_t pj_u = y_begin; pj_u < y_end; ++pj_u)
            {
                const int pj = static_cast<int>(pj_u);
                const float qy = static_cast<float>(pj);
                const std::size_t row_off = pj_u * static_cast<std::size_t>(res.width);
                for (int pi = 0; pi < res.width; ++pi)
                {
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
                    if (c0[3] <= 0.0f || c1[3] <= 0.0f || c2[3] <= 0.0f)
                        continue;

                    const float u = gp.u;
                    const float v = gp.v;
                    const float b0 = 1.0f - u - v;

                    float dL_du = has_uv ? grad_in.dL_d_uv[2 * idx + 0] : 0.0f;
                    float dL_dv = has_uv ? grad_in.dL_d_uv[2 * idx + 1] : 0.0f;

                    if (has_depth)
                    {
                        const float g_d = grad_in.dL_d_depth[idx];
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

    return {};
}

Result<void> extract_tri_id(
    const GeometryBuffer &geom,
    ScalarBuffer<uint32_t> &out_tri_id)
{
    if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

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
    if (!geom.resolution.valid() || geom.pixels.size() != geom.resolution.num_pixels())
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "GeometryBuffer size mismatch"});

    out_depth.resize(geom.resolution, 1.0f);
    const std::size_t n = geom.pixels.size();
    for (std::size_t i = 0; i < n; ++i)
        out_depth.data[i] = geom.pixels[i].depth;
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

} // namespace barygrad::cpu
