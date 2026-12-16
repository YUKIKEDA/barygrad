// SPDX-License-Identifier: MIT
#pragma once

#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace barygrad::detail
{

inline constexpr std::size_t kMaxGrid1DStride = 65535ULL * 256ULL;
inline constexpr std::size_t kMaxUint32SafeCount =
    static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()) - kMaxGrid1DStride;

[[nodiscard]] inline Result<std::size_t> checked_mul_size(
    std::size_t a,
    std::size_t b,
    std::string_view label)
{
    if (a != 0 && b > (std::numeric_limits<std::size_t>::max)() / a)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            std::string(label) + " byte size overflow"});
    }
    return a * b;
}

[[nodiscard]] inline Result<void> validate_mesh_counts(const MeshView &mesh)
{
    if (!mesh.valid())
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "MeshView spans must be multiples of 3"});
    }
    if (mesh.positions.size() > kMaxUint32SafeCount ||
        mesh.num_triangles() > kMaxUint32SafeCount)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "MeshView vertex/triangle count exceeds safe 32-bit indexing limit"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_mesh_indices(const MeshView &mesh)
{
    if (auto ok = validate_mesh_counts(mesh); !ok)
        return ok;

    const std::size_t nv = mesh.num_vertices();
    if (mesh.num_triangles() > 0)
    {
        if (nv == 0)
        {
            return std::unexpected(Error{
                ErrorCode::InvalidArgument,
                "MeshView has triangles but zero vertices"});
        }
        const uint32_t *idx_ptr = mesh.indices.data();
        const std::size_t idx_count = mesh.indices.size();
        for (std::size_t i = 0; i < idx_count; ++i)
        {
            if (static_cast<std::size_t>(idx_ptr[i]) >= nv)
            {
                return std::unexpected(Error{
                    ErrorCode::InvalidArgument,
                    "MeshView contains out-of-range vertex index"});
            }
        }
    }
    return {};
}

[[nodiscard]] inline Result<std::size_t> validate_resolution_channels(
    Resolution res,
    int num_channels)
{
    if (!res.valid())
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Resolution must have positive width and height"});
    }
    if (num_channels <= 0)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "num_channels must be positive"});
    }

    const uint64_t w = static_cast<uint64_t>(res.width);
    const uint64_t h = static_cast<uint64_t>(res.height);
    const uint64_t gx = (w + 7ULL) / 8ULL;
    const uint64_t gy = (h + 7ULL) / 8ULL;
    if (gx > 65535ULL || gy > 65535ULL)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Resolution exceeds 2D dispatch group limit (65535 tiles)"});
    }

    const uint64_t max_u32 = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (w > max_u32 / h)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Resolution pixel count overflows 32-bit limit"});
    }
    const uint64_t pixels = w * h;
    const uint64_t ch = static_cast<uint64_t>(num_channels);
    if (pixels > max_u32 / ch)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Image element count overflows 32-bit limit"});
    }
    const uint64_t elems = pixels * ch;
    if (elems > static_cast<uint64_t>((std::numeric_limits<std::size_t>::max)()))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Image element count overflows size_t"});
    }

    auto bytes_res = checked_mul_size(static_cast<std::size_t>(elems), sizeof(float), "image");
    if (!bytes_res)
        return std::unexpected(bytes_res.error());

    return static_cast<std::size_t>(elems);
}

[[nodiscard]] inline Result<void> validate_geometry_buffer(
    const GeometryBuffer &geom,
    std::size_t max_tri_id,
    bool check_tri_ids = true)
{
    auto n_pix_res = validate_resolution_channels(geom.resolution, 2);
    if (!n_pix_res)
        return std::unexpected(n_pix_res.error());

    const std::size_t expected = geom.resolution.num_pixels();
    if (geom.pixels.size() != expected)
    {
        return std::unexpected(Error{
            ErrorCode::DimensionMismatch,
            "GeometryBuffer size mismatch"});
    }

    if (check_tri_ids)
    {
        for (const GeometryPixel &gp : geom.pixels)
        {
            if (static_cast<std::size_t>(gp.tri_id) > max_tri_id)
            {
                return std::unexpected(Error{
                    ErrorCode::InvalidArgument,
                    "GeometryBuffer contains out-of-range tri_id"});
            }
        }
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_rasterize_options(const RasterizeOptions &opts)
{
    const uint8_t cm = static_cast<uint8_t>(opts.cull_mode);
    if (cm > static_cast<uint8_t>(CullMode::Front))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Invalid CullMode"});
    }
    if (!std::isfinite(opts.clear_depth) ||
        !std::isfinite(opts.edge_epsilon) ||
        !std::isfinite(opts.min_depth) ||
        !std::isfinite(opts.max_depth))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions depth/epsilon fields must be finite"});
    }
    if (opts.edge_epsilon < 0.0f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::edge_epsilon must be non-negative"});
    }
    if (opts.min_depth > opts.max_depth)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::min_depth must be <= max_depth"});
    }
    if (opts.clip_near_plane &&
        (!std::isfinite(opts.near_w_epsilon) || opts.near_w_epsilon <= 0.0f))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::near_w_epsilon must be finite and positive"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_texture_options(const TextureOptions &opts)
{
    if (static_cast<uint8_t>(opts.filter_mode) > static_cast<uint8_t>(TextureFilterMode::Nearest))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Invalid TextureFilterMode"});
    }
    if (static_cast<uint8_t>(opts.boundary_mode) > static_cast<uint8_t>(TextureBoundaryMode::Zero))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Invalid TextureBoundaryMode"});
    }
    if (!std::isfinite(opts.background_value))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "TextureOptions::background_value must be finite"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_adam_options(const AdamOptions &opts)
{
    if (!std::isfinite(opts.lr) ||
        !std::isfinite(opts.beta1) ||
        !std::isfinite(opts.beta2) ||
        !std::isfinite(opts.eps))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "AdamOptions fields must be finite"});
    }
    if (opts.lr < 0.0f ||
        opts.beta1 < 0.0f || opts.beta1 >= 1.0f ||
        opts.beta2 < 0.0f || opts.beta2 >= 1.0f ||
        opts.eps <= 0.0f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "Invalid AdamOptions hyperparameter range"});
    }
    return {};
}

} // namespace barygrad::detail
