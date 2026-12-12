# SPDX-License-Identifier: MIT
"""Optional PyTorch autograd bridge for barygrad (pure Python, zero PyTorch C++ ABI coupling).

All operations accept PyTorch tensors (on CPU or any device; inputs are transferred to
contiguous float32/uint32 NumPy views on the host and outputs are returned on the input
tensor's device) and propagate full analytical gradients via ``loss.backward()``.

Pass ``ctx=barygrad.d3d12.Context()`` on Windows to execute kernels on Direct3D 12;
otherwise the CPU backend is used automatically.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import (
    HAS_D3D12,
    GeometryBuffer,
    RasterizeOptions,
    Resolution,
    TextureOptions,
)
from . import cpu as _cpu

if HAS_D3D12:
    from . import d3d12 as _d3d12
else:
    _d3d12 = None

try:
    import torch
except ImportError as exc:  # pragma: no cover - triggered only when PyTorch is absent
    raise ImportError(
        "barygrad.torch requires PyTorch. Install it with `pip install torch`."
    ) from exc


def _to_f32_np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.float32).numpy())


def _to_u32_np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(device="cpu", dtype=torch.int64).numpy(), dtype=np.uint32)


def _from_np(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=ref.device, dtype=ref.dtype)


class _RasterizeDepthFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        geom: GeometryBuffer,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        ctx_autograd.pos_np = _to_f32_np(positions)
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        return _from_np(geom.depth(), positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_depth: torch.Tensor):
        if grad_depth is None:
            return None, None, None, None, None
        g_depth_np = _to_f32_np(grad_depth)
        if ctx_autograd.d3d12_ctx is not None:
            g_pos_np = _d3d12.rasterize_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                dL_d_depth=g_depth_np,
            )
        else:
            g_pos_np = _cpu.rasterize_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                dL_d_depth=g_depth_np,
            )
        return _from_np(g_pos_np, ctx_autograd.pos_ref), None, None, None, None


class _InterpolateFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        vtx_attr: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        geom: GeometryBuffer,
        background_value: float,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        attr_np = _to_f32_np(vtx_attr)
        if d3d12_ctx is not None:
            img_np = _d3d12.interpolate(d3d12_ctx, pos_np, indices_np, mvp_np, geom, attr_np, background_value)
        else:
            img_np = _cpu.interpolate(pos_np, indices_np, mvp_np, geom, attr_np, background_value)

        ctx_autograd.pos_np = pos_np
        ctx_autograd.attr_np = attr_np
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        ctx_autograd.attr_ref = vtx_attr
        return _from_np(img_np, vtx_attr)

    @staticmethod
    def backward(ctx_autograd: Any, grad_image: torch.Tensor):
        if grad_image is None:
            return None, None, None, None, None, None, None
        g_img_np = _to_f32_np(grad_image)
        if ctx_autograd.d3d12_ctx is not None:
            g_attr_np, g_uv_np, g_clip_w_np = _d3d12.interpolate_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.attr_np,
                g_img_np,
            )
        else:
            g_attr_np, g_uv_np, g_clip_w_np = _cpu.interpolate_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.attr_np,
                g_img_np,
            )

        grad_pos = None
        if ctx_autograd.needs_input_grad[0]:
            if ctx_autograd.d3d12_ctx is not None:
                g_pos_np = _d3d12.rasterize_backward(
                    ctx_autograd.d3d12_ctx,
                    ctx_autograd.pos_np,
                    ctx_autograd.indices_np,
                    ctx_autograd.mvp_np,
                    ctx_autograd.geom,
                    dL_d_uv=g_uv_np,
                    dL_d_clip_w=g_clip_w_np,
                )
            else:
                g_pos_np = _cpu.rasterize_backward(
                    ctx_autograd.pos_np,
                    ctx_autograd.indices_np,
                    ctx_autograd.mvp_np,
                    ctx_autograd.geom,
                    dL_d_uv=g_uv_np,
                    dL_d_clip_w=g_clip_w_np,
                )
            grad_pos = _from_np(g_pos_np, ctx_autograd.pos_ref)

        grad_attr = _from_np(g_attr_np, ctx_autograd.attr_ref) if ctx_autograd.needs_input_grad[1] else None
        return grad_pos, grad_attr, None, None, None, None, None


class _TextureFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        tex: torch.Tensor,
        uv_image: torch.Tensor,
        geom: GeometryBuffer,
        opts: TextureOptions,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        tex_np = _to_f32_np(tex)
        uv_np = _to_f32_np(uv_image)
        if d3d12_ctx is not None:
            out_np = _d3d12.texture(d3d12_ctx, tex_np, uv_np, geom, opts)
        else:
            out_np = _cpu.texture(tex_np, uv_np, geom, opts)

        ctx_autograd.tex_np = tex_np
        ctx_autograd.uv_np = uv_np
        ctx_autograd.geom = geom
        ctx_autograd.opts = opts
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.tex_ref = tex
        ctx_autograd.uv_ref = uv_image
        return _from_np(out_np, tex)

    @staticmethod
    def backward(ctx_autograd: Any, grad_image: torch.Tensor):
        if grad_image is None:
            return None, None, None, None, None
        g_img_np = _to_f32_np(grad_image)
        if ctx_autograd.d3d12_ctx is not None:
            g_tex_np, g_uv_np = _d3d12.texture_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.tex_np,
                ctx_autograd.uv_np,
                ctx_autograd.geom,
                g_img_np,
                ctx_autograd.opts,
            )
        else:
            g_tex_np, g_uv_np = _cpu.texture_backward(
                ctx_autograd.tex_np,
                ctx_autograd.uv_np,
                ctx_autograd.geom,
                g_img_np,
                ctx_autograd.opts,
            )
        grad_tex = _from_np(g_tex_np, ctx_autograd.tex_ref) if ctx_autograd.needs_input_grad[0] else None
        grad_uv = _from_np(g_uv_np, ctx_autograd.uv_ref) if ctx_autograd.needs_input_grad[1] else None
        return grad_tex, grad_uv, None, None, None


class _AntialiasFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        image: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        geom: GeometryBuffer,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        img_np = _to_f32_np(image)
        if d3d12_ctx is not None:
            aa_np = _d3d12.antialias(d3d12_ctx, pos_np, indices_np, mvp_np, geom, img_np)
        else:
            aa_np = _cpu.antialias(pos_np, indices_np, mvp_np, geom, img_np)

        ctx_autograd.pos_np = pos_np
        ctx_autograd.img_np = img_np
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        ctx_autograd.img_ref = image
        return _from_np(aa_np, image)

    @staticmethod
    def backward(ctx_autograd: Any, grad_aa: torch.Tensor):
        if grad_aa is None:
            return None, None, None, None, None, None
        g_aa_np = _to_f32_np(grad_aa)
        if ctx_autograd.d3d12_ctx is not None:
            g_img_np, g_pos_np = _d3d12.antialias_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.img_np,
                g_aa_np,
            )
        else:
            g_img_np, g_pos_np = _cpu.antialias_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.img_np,
                g_aa_np,
            )
        grad_pos = _from_np(g_pos_np, ctx_autograd.pos_ref) if ctx_autograd.needs_input_grad[0] else None
        grad_img = _from_np(g_img_np, ctx_autograd.img_ref) if ctx_autograd.needs_input_grad[1] else None
        return grad_pos, grad_img, None, None, None, None


def rasterize(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    resolution: tuple[int, int] | Resolution,
    opts: RasterizeOptions | None = None,
    *,
    ctx: Any = None,
) -> tuple[GeometryBuffer, torch.Tensor]:
    """Rasterize a triangle mesh and return ``(geom, depth)``.

    ``depth`` is a differentiable ``torch.Tensor`` of shape ``(H, W)`` connected to ``positions``.
    Pass ``geom`` into :func:`interpolate`, :func:`texture`, and :func:`antialias`.
    """
    pos_np = _to_f32_np(positions)
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    r_opts = opts if opts is not None else RasterizeOptions()
    if ctx is not None:
        geom = _d3d12.rasterize(ctx, pos_np, idx_np, mvp_np, resolution, r_opts)
    else:
        geom = _cpu.rasterize(pos_np, idx_np, mvp_np, resolution, r_opts)
    depth = _RasterizeDepthFn.apply(positions, idx_np, mvp_np, geom, ctx)
    return geom, depth


def interpolate(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    geom: GeometryBuffer,
    vtx_attr: torch.Tensor,
    background_value: float = 0.0,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Perspective-correct attribute interpolation connected to both ``positions`` and ``vtx_attr``."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    return _InterpolateFn.apply(positions, vtx_attr, idx_np, mvp_np, geom, float(background_value), ctx)


def texture(
    tex: torch.Tensor,
    uv_image: torch.Tensor,
    geom: GeometryBuffer,
    opts: TextureOptions | None = None,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Differentiable 2D texture sampling connected to ``tex`` and ``uv_image``."""
    t_opts = opts if opts is not None else TextureOptions()
    return _TextureFn.apply(tex, uv_image, geom, t_opts, ctx)


def antialias(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    geom: GeometryBuffer,
    image: torch.Tensor,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Analytic silhouette antialiasing connected to both ``positions`` and ``image``."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    return _AntialiasFn.apply(positions, image, idx_np, mvp_np, geom, ctx)


__all__ = ["rasterize", "interpolate", "texture", "antialias"]
