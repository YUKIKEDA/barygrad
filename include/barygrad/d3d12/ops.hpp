#pragma once

#include "barygrad/d3d12/context.hpp"
#include "barygrad/types.hpp"

#include <cstdint>
#include <span>

namespace barygrad::d3d12
{

// ── 1. Core primitives (Forward) ─────────────────────────────────────────────

[[nodiscard]] Result<void> rasterize(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    GeometryBuffer &out_geom,
    const RasterizeOptions &opts = {});

[[nodiscard]] Result<void> interpolate(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    ImageBuffer &out_image,
    float background_value = 0.0f);

[[nodiscard]] Result<void> texture(
    Context &ctx,
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    ImageBuffer &out_image,
    const TextureOptions &opts = {});

[[nodiscard]] Result<void> antialias(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    ImageBuffer &out_aa);

// ── 2. Core primitives (Backward) ────────────────────────────────────────────

[[nodiscard]] Result<void> rasterize_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const RasterizeBackwardInput &grad_in,
    std::span<float> dL_d_positions);

[[nodiscard]] Result<void> interpolate_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    VertexAttrView vtx_attr,
    std::span<const float> dL_d_image,
    VertexAttrGradView dL_d_vtx_attr,
    std::span<float> dL_d_uv,
    std::span<float> dL_d_clip_w = {});

[[nodiscard]] Result<void> texture_backward(
    Context &ctx,
    const TextureView &tex,
    const ImageBuffer &uv_image,
    const GeometryBuffer &geom,
    std::span<const float> dL_d_image,
    TextureGradView dL_d_tex,
    std::span<float> dL_d_uv_image,
    const TextureOptions &opts = {});

[[nodiscard]] Result<void> antialias_backward(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    const GeometryBuffer &geom,
    const ImageBuffer &image,
    std::span<const float> dL_d_aa,
    std::span<float> dL_d_image,
    std::span<float> dL_d_positions);

// ── 3. pix2tri / pix2depth & extractors ──────────────────────────────────────

[[nodiscard]] Result<void> pix2tri(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<uint32_t> &out_tri_id,
    const RasterizeOptions &opts = {});

[[nodiscard]] Result<void> pix2depth(
    Context &ctx,
    const MeshView &mesh,
    const Mat4 &mvp,
    Resolution res,
    ScalarBuffer<float> &out_depth,
    const RasterizeOptions &opts = {});

[[nodiscard]] Result<void> extract_tri_id(
    const GeometryBuffer &geom,
    ScalarBuffer<uint32_t> &out_tri_id);

[[nodiscard]] Result<void> extract_depth(
    const GeometryBuffer &geom,
    ScalarBuffer<float> &out_depth);

} // namespace barygrad::d3d12
