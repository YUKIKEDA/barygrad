#pragma once

#include "barygrad/types.hpp"

#include <cstdint>
#include <span>

namespace barygrad::cpu
{

// ── 1. Core primitives (Forward) ─────────────────────────────────────────────

/// Rasterizes a triangle mesh into a GeometryBuffer (u, v, depth, tri_id).
[[nodiscard]] Result<void> rasterize(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts = {});

/// Perspective-correct (1/w) interpolation of arbitrary C-channel vertex attributes.
/// Background pixels (tri_id == 0) are filled with background_value.
[[nodiscard]] Result<void> interpolate(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value = 0.0f);

/// Differentiable 2D texture sampling using per-pixel UV coordinates (2-channel ImageBuffer).
/// Background pixels (geom.pixels[i].tri_id == 0) are filled with opts.background_value.
[[nodiscard]] Result<void> texture(
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    ImageBuffer &out_image,
    const TextureOptions &opts = {});

/// Analytical silhouette antialiasing on an arbitrary C-channel image.
[[nodiscard]] Result<void> antialias(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa);

// ── 2. Core primitives (Backward) ────────────────────────────────────────────

/// Backpropagates upstream gradients from (u, v), depth, and optional clip_w
/// into model-space vertex positions (dL_d_positions is accumulated, size == 3 * num_vertices).
[[nodiscard]] Result<void> rasterize_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions);

/// Backpropagates image attribute gradients into per-vertex attributes,
/// per-pixel barycentric (u, v) gradients, and optional per-vertex clip_w gradients.
/// All output spans are accumulated into.
[[nodiscard]] Result<void> interpolate_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w = {});

/// Backpropagates sampled image gradients into per-texel gradients (dL_d_tex, accumulated)
/// and per-pixel UV gradients (dL_d_uv_image, accumulated, size == H * W * 2).
[[nodiscard]] Result<void> texture_backward(
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    std::span<const float> dL_d_image,
    TextureGradView dL_d_tex,
    std::span<float> dL_d_uv_image,
    const TextureOptions &opts = {});

/// Backpropagates antialiased image gradients into pre-AA image gradients (dL_d_image)
/// and silhouette vertex position gradients (dL_d_positions, accumulated).
[[nodiscard]] Result<void> antialias_backward(
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions);

// ── 3. pix2tri / pix2depth & zero-rerasterize extractors ─────────────────────

/// Directly computes per-pixel 1-based triangle IDs (0 = background).
[[nodiscard]] Result<void> pix2tri(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts = {});

/// Directly computes per-pixel NDC depth values (clear_depth for background).
[[nodiscard]] Result<void> pix2depth(
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts = {});

/// Extracts 1-based triangle IDs from an existing GeometryBuffer without re-rasterizing.
[[nodiscard]] Result<void> extract_tri_id(
    const GeometryBuffer &geom,
    ScalarBuffer<uint32_t> &out_tri_id);

/// Extracts NDC depths from an existing GeometryBuffer without re-rasterizing.
[[nodiscard]] Result<void> extract_depth(
    const GeometryBuffer &geom,
    ScalarBuffer<float> &out_depth);

} // namespace barygrad::cpu
