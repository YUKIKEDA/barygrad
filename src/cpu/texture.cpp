#include "barygrad/cpu/ops.hpp"
#include "core/parallel.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace barygrad::cpu
{

namespace
{

[[nodiscard]] inline bool resolve_texel_coord(
    int coord,
    int dim,
    TextureBoundaryMode mode,
    int &out_coord) noexcept
{
    if (mode == TextureBoundaryMode::Clamp)
    {
        out_coord = std::clamp(coord, 0, dim - 1);
        return true;
    }
    if (mode == TextureBoundaryMode::Wrap)
    {
        int m = coord % dim;
        if (m < 0)
            m += dim;
        out_coord = m;
        return true;
    }
    // Zero boundary
    if (coord < 0 || coord >= dim)
        return false;
    out_coord = coord;
    return true;
}

} // namespace

Result<void> texture(
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    ImageBuffer &out_image,
    const TextureOptions &opts)
{
    if (!tex.valid())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
    if (auto ok = detail::validate_resolution_channels(tex.resolution, tex.num_channels); !ok)
        return std::unexpected(ok.error());
    if (auto ok = detail::validate_texture_options(opts); !ok)
        return ok;
    if (auto ok = detail::validate_geometry_buffer(geom, 0, false); !ok)
        return ok;
    if (auto ok = detail::validate_resolution_channels(geom.resolution, tex.num_channels); !ok)
        return std::unexpected(ok.error());
    if (uv_image.resolution.width != geom.resolution.width ||
        uv_image.resolution.height != geom.resolution.height ||
        uv_image.num_channels != 2 ||
        uv_image.data.size() < geom.resolution.num_pixels() * 2)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "uv_image must be 2-channel matching GeometryBuffer"});

    const int C = tex.num_channels;
    const int tw = tex.resolution.width;
    const int th = tex.resolution.height;
    const std::size_t n_pixels = geom.resolution.num_pixels();

    out_image.resize(geom.resolution, C, opts.background_value);

    detail::parallel_for(n_pixels, [&](std::size_t begin, std::size_t end) {
        for (std::size_t idx = begin; idx < end; ++idx)
        {
            if (geom.pixels[idx].tri_id == 0)
                continue;

            const float u = uv_image.data[2 * idx + 0];
            const float v = uv_image.data[2 * idx + 1];
            const std::size_t out_base = idx * static_cast<std::size_t>(C);

            if (opts.filter_mode == TextureFilterMode::Nearest)
            {
                const int ix_raw = static_cast<int>(std::floor(u * static_cast<float>(tw)));
                const int iy_raw = static_cast<int>(std::floor(v * static_cast<float>(th)));
                int ix = 0, iy = 0;
                if (!resolve_texel_coord(ix_raw, tw, opts.boundary_mode, ix) ||
                    !resolve_texel_coord(iy_raw, th, opts.boundary_mode, iy))
                {
                    for (int c = 0; c < C; ++c)
                        out_image.data[out_base + static_cast<std::size_t>(c)] = 0.0f;
                    continue;
                }
                const std::size_t t_base =
                    (static_cast<std::size_t>(iy) * static_cast<std::size_t>(tw) + static_cast<std::size_t>(ix)) *
                    static_cast<std::size_t>(C);
                for (int c = 0; c < C; ++c)
                    out_image.data[out_base + static_cast<std::size_t>(c)] =
                        tex.data[t_base + static_cast<std::size_t>(c)];
                continue;
            }

            // Bilinear: pixel-center convention x = u * tw - 0.5
            const float fx = u * static_cast<float>(tw) - 0.5f;
            const float fy = v * static_cast<float>(th) - 0.5f;
            const int x0_raw = static_cast<int>(std::floor(fx));
            const int y0_raw = static_cast<int>(std::floor(fy));
            const float tx = fx - static_cast<float>(x0_raw);
            const float ty = fy - static_cast<float>(y0_raw);

            const float w00 = (1.0f - tx) * (1.0f - ty);
            const float w10 = tx * (1.0f - ty);
            const float w01 = (1.0f - tx) * ty;
            const float w11 = tx * ty;

            int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
            const bool vx0 = resolve_texel_coord(x0_raw, tw, opts.boundary_mode, x0);
            const bool vx1 = resolve_texel_coord(x0_raw + 1, tw, opts.boundary_mode, x1);
            const bool vy0 = resolve_texel_coord(y0_raw, th, opts.boundary_mode, y0);
            const bool vy1 = resolve_texel_coord(y0_raw + 1, th, opts.boundary_mode, y1);

            for (int c = 0; c < C; ++c)
            {
                const auto cu = static_cast<std::size_t>(c);
                const float c00 = (vx0 && vy0) ? tex.data[(static_cast<std::size_t>(y0) * tw + x0) * C + cu] : 0.0f;
                const float c10 = (vx1 && vy0) ? tex.data[(static_cast<std::size_t>(y0) * tw + x1) * C + cu] : 0.0f;
                const float c01 = (vx0 && vy1) ? tex.data[(static_cast<std::size_t>(y1) * tw + x0) * C + cu] : 0.0f;
                const float c11 = (vx1 && vy1) ? tex.data[(static_cast<std::size_t>(y1) * tw + x1) * C + cu] : 0.0f;
                out_image.data[out_base + cu] = w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11;
            }
        }
    });

    return {};
}

Result<void> texture_backward(
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    std::span<const float> dL_d_image,
    TextureGradView dL_d_tex,
    std::span<float> dL_d_uv_image,
    const TextureOptions &opts)
{
    if (!tex.valid())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid TextureView"});
    if (auto ok = detail::validate_resolution_channels(tex.resolution, tex.num_channels); !ok)
        return std::unexpected(ok.error());
    if (auto ok = detail::validate_texture_options(opts); !ok)
        return ok;
    if (auto ok = detail::validate_geometry_buffer(geom, 0, false); !ok)
        return ok;
    if (auto ok = detail::validate_resolution_channels(geom.resolution, tex.num_channels); !ok)
        return std::unexpected(ok.error());
    if (uv_image.resolution.width != geom.resolution.width ||
        uv_image.resolution.height != geom.resolution.height ||
        uv_image.num_channels != 2 ||
        uv_image.data.size() < geom.resolution.num_pixels() * 2)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "uv_image must be 2-channel matching GeometryBuffer"});

    const int C = tex.num_channels;
    const int tw = tex.resolution.width;
    const int th = tex.resolution.height;
    const std::size_t n_pixels = geom.resolution.num_pixels();

    if (dL_d_image.size() < n_pixels * static_cast<std::size_t>(C))
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_image span too small"});

    const bool write_tex = !dL_d_tex.data.empty();
    const bool write_uv = !dL_d_uv_image.empty();

    if (write_tex && (!dL_d_tex.valid() ||
                      dL_d_tex.resolution.width != tw ||
                      dL_d_tex.resolution.height != th ||
                      dL_d_tex.num_channels != C))
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_tex dimensions mismatch"});
    if (write_uv && dL_d_uv_image.size() < n_pixels * 2)
        return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_uv_image span too small"});

    if (!write_tex && !write_uv)
        return {};

    for (std::size_t idx = 0; idx < n_pixels; ++idx)
    {
        if (geom.pixels[idx].tri_id == 0)
            continue;

        const float u = uv_image.data[2 * idx + 0];
        const float v = uv_image.data[2 * idx + 1];
        const std::size_t img_base = idx * static_cast<std::size_t>(C);

        if (opts.filter_mode == TextureFilterMode::Nearest)
        {
            if (write_tex)
            {
                const int ix_raw = static_cast<int>(std::floor(u * static_cast<float>(tw)));
                const int iy_raw = static_cast<int>(std::floor(v * static_cast<float>(th)));
                int ix = 0, iy = 0;
                if (resolve_texel_coord(ix_raw, tw, opts.boundary_mode, ix) &&
                    resolve_texel_coord(iy_raw, th, opts.boundary_mode, iy))
                {
                    const std::size_t t_base =
                        (static_cast<std::size_t>(iy) * static_cast<std::size_t>(tw) + static_cast<std::size_t>(ix)) *
                        static_cast<std::size_t>(C);
                    for (int c = 0; c < C; ++c)
                        dL_d_tex.data[t_base + static_cast<std::size_t>(c)] +=
                            dL_d_image[img_base + static_cast<std::size_t>(c)];
                }
            }
            continue;
        }

        const float fx = u * static_cast<float>(tw) - 0.5f;
        const float fy = v * static_cast<float>(th) - 0.5f;
        const int x0_raw = static_cast<int>(std::floor(fx));
        const int y0_raw = static_cast<int>(std::floor(fy));
        const float tx = fx - static_cast<float>(x0_raw);
        const float ty = fy - static_cast<float>(y0_raw);

        const float w00 = (1.0f - tx) * (1.0f - ty);
        const float w10 = tx * (1.0f - ty);
        const float w01 = (1.0f - tx) * ty;
        const float w11 = tx * ty;

        int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
        const bool vx0 = resolve_texel_coord(x0_raw, tw, opts.boundary_mode, x0);
        const bool vx1 = resolve_texel_coord(x0_raw + 1, tw, opts.boundary_mode, x1);
        const bool vy0 = resolve_texel_coord(y0_raw, th, opts.boundary_mode, y0);
        const bool vy1 = resolve_texel_coord(y0_raw + 1, th, opts.boundary_mode, y1);

        float dL_du = 0.0f;
        float dL_dv = 0.0f;

        for (int c = 0; c < C; ++c)
        {
            const auto cu = static_cast<std::size_t>(c);
            const float g = dL_d_image[img_base + cu];
            if (g == 0.0f)
                continue;

            const std::size_t idx00 = (static_cast<std::size_t>(y0) * tw + x0) * C + cu;
            const std::size_t idx10 = (static_cast<std::size_t>(y0) * tw + x1) * C + cu;
            const std::size_t idx01 = (static_cast<std::size_t>(y1) * tw + x0) * C + cu;
            const std::size_t idx11 = (static_cast<std::size_t>(y1) * tw + x1) * C + cu;

            if (write_tex)
            {
                if (vx0 && vy0) dL_d_tex.data[idx00] += g * w00;
                if (vx1 && vy0) dL_d_tex.data[idx10] += g * w10;
                if (vx0 && vy1) dL_d_tex.data[idx01] += g * w01;
                if (vx1 && vy1) dL_d_tex.data[idx11] += g * w11;
            }

            if (write_uv)
            {
                const float c00 = (vx0 && vy0) ? tex.data[idx00] : 0.0f;
                const float c10 = (vx1 && vy0) ? tex.data[idx10] : 0.0f;
                const float c01 = (vx0 && vy1) ? tex.data[idx01] : 0.0f;
                const float c11 = (vx1 && vy1) ? tex.data[idx11] : 0.0f;

                const float d_dtx = (1.0f - ty) * (c10 - c00) + ty * (c11 - c01);
                const float d_dty = (1.0f - tx) * (c01 - c00) + tx * (c11 - c10);
                dL_du += g * d_dtx * static_cast<float>(tw);
                dL_dv += g * d_dty * static_cast<float>(th);
            }
        }

        if (write_uv)
        {
            dL_d_uv_image[2 * idx + 0] += dL_du;
            dL_d_uv_image[2 * idx + 1] += dL_dv;
        }
    }

    return {};
}

} // namespace barygrad::cpu
