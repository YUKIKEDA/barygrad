#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace barygrad
{

/// Column-major 4x4 matrix (compatible with Eigen, OpenGL, and HLSL cbuffer layout).
using Mat4 = std::array<float, 16>;

/// 2D / 3D / 4D float vectors.
using Vec2 = std::array<float, 2>;
using Vec3 = std::array<float, 3>;
using Vec4 = std::array<float, 4>;

/// 2D image resolution in pixels.
struct Resolution
{
    int width = 0;
    int height = 0;

    [[nodiscard]] constexpr std::size_t num_pixels() const noexcept
    {
        return (width > 0 && height > 0)
                   ? static_cast<std::size_t>(width) * static_cast<std::size_t>(height)
                   : 0;
    }

    [[nodiscard]] constexpr bool valid() const noexcept { return width > 0 && height > 0; }
};

/// Face culling mode for rasterization.
enum class CullMode : uint8_t
{
    None = 0,
    Back,  ///< Cull clockwise triangles in Y-up screen space (two_a > 0)
    Front, ///< Cull counter-clockwise triangles in Y-up screen space (two_a < 0)
};

/// Texture filtering mode.
enum class TextureFilterMode : uint8_t
{
    Bilinear = 0,
    Nearest,
};

/// Texture boundary addressing mode.
enum class TextureBoundaryMode : uint8_t
{
    Clamp = 0,
    Wrap,
    Zero,
};

/// Options controlling rasterization behavior.
struct RasterizeOptions
{
    CullMode cull_mode = CullMode::None;
    float clear_depth = 1.0f;
    /// Small barycentric tolerance to prevent hairline gaps along shared edges.
    /// Set to 0.0f for strict inside tests.
    float edge_epsilon = 1e-6f;
    /// Minimum valid NDC depth (pixels with depth < min_depth are clipped).
    float min_depth = -1.0f;
    /// Maximum valid NDC depth (pixels with depth > max_depth are clipped).
    float max_depth = 1.0f;
    /// Enable homogeneous near-plane clipping (w >= near_w_epsilon) for triangles
    /// that straddle the camera plane.
    bool clip_near_plane = false;
    float near_w_epsilon = 1e-4f;
};

/// Options controlling texture sampling behavior.
struct TextureOptions
{
    TextureFilterMode filter_mode = TextureFilterMode::Bilinear;
    TextureBoundaryMode boundary_mode = TextureBoundaryMode::Clamp;
    float background_value = 0.0f;
};

/// Error codes returned via std::expected.
enum class ErrorCode : uint8_t
{
    InvalidArgument = 0,
    DimensionMismatch,
    BackendUnavailable,
    DeviceError,
};

struct Error
{
    ErrorCode code = ErrorCode::InvalidArgument;
    std::string message;
};

template <typename T>
using Result = std::expected<T, Error>;

/// Non-owning view of a triangle mesh's positions and index buffer.
/// Positions are packed tightly as [x0, y0, z0, x1, y1, z1, ...].
struct MeshView
{
    std::span<const float> positions;  ///< 3 * num_vertices floats
    std::span<const uint32_t> indices; ///< 3 * num_triangles indices

    [[nodiscard]] constexpr std::size_t num_vertices() const noexcept { return positions.size() / 3; }

    [[nodiscard]] constexpr std::size_t num_triangles() const noexcept { return indices.size() / 3; }

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return (positions.size() % 3 == 0) && (indices.size() % 3 == 0);
    }
};

/// Non-owning view of per-vertex attributes of arbitrary channel count C.
/// Layout: [v0_c0, ..., v0_c{C-1}, v1_c0, ...].
struct VertexAttrView
{
    std::span<const float> data;
    int num_channels = 0;

    [[nodiscard]] constexpr std::size_t num_vertices() const noexcept
    {
        return (num_channels > 0) ? (data.size() / static_cast<std::size_t>(num_channels)) : 0;
    }
};

/// Non-owning mutable view of per-vertex attribute gradients.
struct VertexAttrGradView
{
    std::span<float> data;
    int num_channels = 0;
};

/// Non-owning view of a 2D multi-channel float texture (H * W * C, row-major).
struct TextureView
{
    std::span<const float> data;
    Resolution resolution{};
    int num_channels = 0;

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return resolution.valid() && num_channels > 0 &&
               data.size() >= resolution.num_pixels() * static_cast<std::size_t>(num_channels);
    }
};

/// Non-owning mutable view of texture gradients (H * W * C, row-major).
struct TextureGradView
{
    std::span<float> data;
    Resolution resolution{};
    int num_channels = 0;

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return resolution.valid() && num_channels > 0 &&
               data.size() >= resolution.num_pixels() * static_cast<std::size_t>(num_channels);
    }
};

/// Per-pixel geometry buffer output (16 bytes, matches HLSL GeometryPixel).
/// Barycentric convention: A = (1 - u - v) * A0 + u * A1 + v * A2.
struct alignas(16) GeometryPixel
{
    float u = 0.0f;      ///< Barycentric weight for vertex 1
    float v = 0.0f;      ///< Barycentric weight for vertex 2
    float depth = 1.0f;  ///< Screen-space interpolated NDC depth (z / w)
    uint32_t tri_id = 0; ///< 1-based triangle index (0 = background)
};
static_assert(sizeof(GeometryPixel) == 16, "GeometryPixel must be 16 bytes");

/// Owning 2D geometry buffer (CPU memory).
struct GeometryBuffer
{
    Resolution resolution{};
    std::vector<GeometryPixel> pixels;

    void resize(Resolution res, float clear_depth = 1.0f)
    {
        resolution = res;
        pixels.assign(res.num_pixels(), GeometryPixel{0.0f, 0.0f, clear_depth, 0});
    }

    [[nodiscard]] std::span<GeometryPixel> span() noexcept { return pixels; }
    [[nodiscard]] std::span<const GeometryPixel> span() const noexcept { return pixels; }
};

/// Owning multi-channel float image buffer (H * W * C, interleaved).
struct ImageBuffer
{
    Resolution resolution{};
    int num_channels = 0;
    std::vector<float> data;

    void resize(Resolution res, int channels, float fill_value = 0.0f)
    {
        resolution = res;
        num_channels = channels;
        data.assign(res.num_pixels() * static_cast<std::size_t>(channels), fill_value);
    }

    [[nodiscard]] std::span<float> span() noexcept { return data; }
    [[nodiscard]] std::span<const float> span() const noexcept { return data; }
};

/// Convenience 2D scalar buffer (e.g., for pix2tri or pix2depth).
template <typename T>
struct ScalarBuffer
{
    Resolution resolution{};
    std::vector<T> data;

    void resize(Resolution res, T fill_value = T{})
    {
        resolution = res;
        data.assign(res.num_pixels(), fill_value);
    }

    [[nodiscard]] std::span<T> span() noexcept { return data; }
    [[nodiscard]] std::span<const T> span() const noexcept { return data; }
};

/// Gradient inputs passed to rasterize_backward.
/// All buffers are optional (empty spans are ignored), allowing RGB-only,
/// Depth-only, or joint RGB + Depth optimization.
struct RasterizeBackwardInput
{
    /// Upstream gradient w.r.t. barycentric (u, v): size == H * W * 2 (interleaved).
    std::span<const float> dL_d_uv;
    /// Upstream gradient w.r.t. NDC depth: size == H * W.
    std::span<const float> dL_d_depth;
    /// Optional upstream gradient w.r.t. per-vertex clip-space w (from perspective-correct
    /// interpolate_backward): size == num_vertices.
    std::span<const float> dL_d_clip_w;
};

/// Identity 4x4 column-major matrix.
[[nodiscard]] constexpr Mat4 identity_mat4() noexcept
{
    return Mat4{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f};
}

} // namespace barygrad
