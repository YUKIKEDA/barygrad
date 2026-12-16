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
    if (static_cast<uint8_t>(opts.cull_mode) > static_cast<uint8_t>(CullMode::Front))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid CullMode"});
    }
    if (static_cast<uint8_t>(opts.y_direction) > static_cast<uint8_t>(YDirection::Down))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid YDirection"});
    }
    if (static_cast<uint8_t>(opts.depth_compare) > static_cast<uint8_t>(DepthCompare::Greater))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid DepthCompare"});
    }
    if (static_cast<uint8_t>(opts.depth_mapping) > static_cast<uint8_t>(DepthMapping::ZeroToOne))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid DepthMapping"});
    }
    if (static_cast<uint8_t>(opts.fill_rule) > static_cast<uint8_t>(FillRule::TopLeft))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid FillRule"});
    }
    if (static_cast<uint8_t>(opts.clip_w_mode) > static_cast<uint8_t>(ClipWMode::MatrixSign))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid ClipWMode"});
    }
    if (static_cast<uint8_t>(opts.geometry_mode) > static_cast<uint8_t>(GeometryMode::RayPlane))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GeometryMode"});
    }
    if (!std::isfinite(opts.clear_depth) ||
        !std::isfinite(opts.edge_epsilon) ||
        !std::isfinite(opts.sample_offset_x) ||
        !std::isfinite(opts.sample_offset_y))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions depth/epsilon/sample_offset fields must be finite"});
    }
    if (opts.edge_epsilon < 0.0f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::edge_epsilon must be non-negative"});
    }
    if (opts.background_depth.has_value() && !std::isfinite(*opts.background_depth))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::background_depth must be finite"});
    }
    if (opts.z_buffer_init.has_value() && std::isnan(*opts.z_buffer_init))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "RasterizeOptions::z_buffer_init must not be NaN"});
    }
    if (opts.clip_depth_range)
    {
        if (!std::isfinite(opts.min_depth) || !std::isfinite(opts.max_depth))
        {
            return std::unexpected(Error{
                ErrorCode::InvalidArgument,
                "RasterizeOptions::min_depth and max_depth must be finite"});
        }
        if (opts.min_depth > opts.max_depth)
        {
            return std::unexpected(Error{
                ErrorCode::InvalidArgument,
                "RasterizeOptions::min_depth must be <= max_depth"});
        }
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

[[nodiscard]] inline Result<void> validate_antialias_mode(AntialiasMode mode)
{
    if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(AntialiasMode::EdgeGradPassthrough))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid AntialiasMode"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_viewports(
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    Resolution canvas_res)
{
    if (!canvas_res.valid())
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid canvas Resolution"});
    }
    if (mvps.empty())
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Camera MVP list must not be empty"});
    }
    if (mvps.size() != viewports.size())
    {
        return std::unexpected(Error{
            ErrorCode::DimensionMismatch,
            "Number of camera matrices and viewports must match"});
    }
    for (std::size_t i = 0; i < viewports.size(); ++i)
    {
        const Viewport &vp = viewports[i];
        if (!vp.valid())
        {
            return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid Viewport dimensions or origin"});
        }
        const int64_t x_end = static_cast<int64_t>(vp.x) + static_cast<int64_t>(vp.width);
        const int64_t y_end = static_cast<int64_t>(vp.y) + static_cast<int64_t>(vp.height);
        if (x_end > static_cast<int64_t>(canvas_res.width) ||
            y_end > static_cast<int64_t>(canvas_res.height))
        {
            return std::unexpected(Error{
                ErrorCode::InvalidArgument,
                "Viewport exceeds canvas Resolution bounds"});
        }
        for (std::size_t j = i + 1; j < viewports.size(); ++j)
        {
            const Viewport &other = viewports[j];
            const bool overlap_x =
                (vp.x < other.x + other.width) && (other.x < vp.x + vp.width);
            const bool overlap_y =
                (vp.y < other.y + other.height) && (other.y < vp.y + vp.height);
            if (overlap_x && overlap_y)
            {
                return std::unexpected(Error{
                    ErrorCode::InvalidArgument,
                    "Viewports must not overlap"});
            }
        }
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

[[nodiscard]] inline Result<void> validate_loss_term_config(const LossTermConfig &cfg)
{
    if (static_cast<uint8_t>(cfg.kind) > static_cast<uint8_t>(LossKind::L1))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid LossKind"});
    }
    if (static_cast<uint8_t>(cfg.denominator) > static_cast<uint8_t>(LossDenominator::Sum))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid LossDenominator"});
    }
    if (!std::isfinite(cfg.weight) || cfg.weight < 0.0f)
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "LossTermConfig::weight must be finite and non-negative"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_composite_loss_options(const CompositeLossOptions &opts)
{
    if (auto ok = validate_loss_term_config(opts.image); !ok)
        return ok;
    if (auto ok = validate_loss_term_config(opts.depth); !ok)
        return ok;
    if (auto ok = validate_loss_term_config(opts.silhouette); !ok)
        return ok;
    return {};
}

[[nodiscard]] inline Result<void> validate_laplacian_options(const LaplacianRegularizerOptions &opts)
{
    if (!std::isfinite(opts.weight) || opts.weight < 0.0f)
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "LaplacianRegularizerOptions::weight must be finite and non-negative"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_normal_options(const NormalRegularizerOptions &opts)
{
    if (!std::isfinite(opts.weight) || opts.weight < 0.0f)
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "NormalRegularizerOptions::weight must be finite and non-negative"});
    }
    if (!std::isfinite(opts.eps) || opts.eps <= 0.0f)
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "NormalRegularizerOptions::eps must be finite and positive"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_uniform_adam_options(const UniformAdamOptions &opts)
{
    if (!std::isfinite(opts.lr) ||
        !std::isfinite(opts.beta1) ||
        !std::isfinite(opts.beta2) ||
        !std::isfinite(opts.eps))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "UniformAdamOptions fields must be finite"});
    }
    if (opts.lr < 0.0f ||
        opts.beta1 < 0.0f || opts.beta1 >= 1.0f ||
        opts.beta2 < 0.0f || opts.beta2 >= 1.0f ||
        opts.eps <= 0.0f ||
        opts.vector_dim == 0 ||
        static_cast<uint8_t>(opts.non_finite_policy) > static_cast<uint8_t>(NonFiniteGradPolicy::SkipElement))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid UniformAdamOptions hyperparameter range"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_optimizer_kind(OptimizerKind kind)
{
    if (static_cast<uint8_t>(kind) > static_cast<uint8_t>(OptimizerKind::UniformAdam))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid OptimizerKind"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_elastic_radius_mode(ElasticRadiusMode mode)
{
    if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(ElasticRadiusMode::PerVertex))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid ElasticRadiusMode"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_elastic_filter_method(ElasticFilterMethod method)
{
    if (static_cast<uint8_t>(method) > static_cast<uint8_t>(ElasticFilterMethod::Auto))
    {
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid ElasticFilterMethod"});
    }
    return {};
}

[[nodiscard]] inline Result<void> validate_elastic_filter_options(const ElasticFilterOptions &opts)
{
    if (!std::isfinite(opts.nu) ||
        opts.nu < -1.0f ||
        static_cast<double>(opts.nu) >= (5.0 / 6.0 - 1e-4))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::nu must be finite and in [-1.0, 5/6 - 1e-4)"});
    }
    if (auto ok = validate_elastic_radius_mode(opts.radius_mode); !ok)
        return ok;
    if (auto ok = validate_elastic_filter_method(opts.method); !ok)
        return ok;
    if (opts.radius_mode == ElasticRadiusMode::Fixed &&
        (!std::isfinite(opts.fixed_radius) || opts.fixed_radius <= 0.0f))
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::fixed_radius must be finite and positive"});
    }
    if (!std::isfinite(opts.adaptive_scale) || opts.adaptive_scale <= 0.0f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::adaptive_scale must be finite and positive"});
    }
    if (!std::isfinite(opts.min_radius) || opts.min_radius <= 0.0f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::min_radius must be finite and positive"});
    }
    if (!std::isfinite(opts.theta) || opts.theta <= 0.0f || opts.theta > 2.5f)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::theta must be finite and in (0.0, 2.5]"});
    }
    if (opts.multipole_order != 1u && opts.multipole_order != 2u)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::multipole_order must be 1 or 2"});
    }
    if (opts.leaf_size < 8u || opts.leaf_size > 128u)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::leaf_size must be in [8, 128]"});
    }
    if (opts.rebuild_interval == 0u)
    {
        return std::unexpected(Error{
            ErrorCode::InvalidArgument,
            "ElasticFilterOptions::rebuild_interval must be >= 1"});
    }
    return {};
}

struct ElasticKernelCoeffs
{
    float a_minus_b = 0.0f;
    float half_a = 0.0f;
    float b_val = 0.0f;
    float inv_denom = 0.0f;
};

[[nodiscard]] inline ElasticKernelCoeffs compute_elastic_kernel_coeffs(float nu) noexcept
{
    constexpr double kPi = 3.14159265358979323846;
    const double a = 1.0 / (4.0 * kPi);
    const double b = a / (4.0 * (1.0 - static_cast<double>(nu)));
    const double denom = 1.5 * a - b;
    return ElasticKernelCoeffs{
        static_cast<float>(a - b),
        static_cast<float>(0.5 * a),
        static_cast<float>(b),
        static_cast<float>(1.0 / denom),
    };
}

} // namespace barygrad::detail
