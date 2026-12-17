# SPDX-License-Identifier: MIT
"""Optional PyTorch autograd bridge for barygrad (pure Python, zero PyTorch C++ ABI coupling).

All operations accept PyTorch tensors (on CPU or any device; inputs are transferred to
contiguous float32/uint32 NumPy views on the host and outputs are returned on the input
tensor's device) and propagate full analytical gradients via ``loss.backward()``.

Pass ``ctx=barygrad.d3d12.Context()`` on Windows to execute kernels on Direct3D 12;
otherwise the CPU backend is used automatically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import (
    HAS_D3D12,
    AntialiasMode,
    ElasticFilterOptions,
    ElasticRadiusMode,
    GeometryBuffer,
    GraphLaplacianCsr,
    LaplacianRegularizerOptions,
    NormalRegularizerOptions,
    RasterizeOptions,
    Resolution,
    TextureOptions,
    Viewport,
    make_peel_rasterize_options,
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


def _from_grad_np(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).reshape(ref.shape).to(device=ref.device, dtype=ref.dtype)


class _RasterizeDepthFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        geom: GeometryBuffer,
        viewports: list[Viewport] | None,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        ctx_autograd.pos_np = _to_f32_np(positions)
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.viewports = viewports
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        return _from_np(geom.depth(), positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_depth: torch.Tensor):
        if grad_depth is None:
            return None, None, None, None, None, None
        g_depth_np = _to_f32_np(grad_depth)
        if ctx_autograd.d3d12_ctx is not None:
            g_pos_np = _d3d12.rasterize_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                dL_d_depth=g_depth_np,
                viewports=ctx_autograd.viewports,
            )
        else:
            g_pos_np = _cpu.rasterize_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                dL_d_depth=g_depth_np,
                viewports=ctx_autograd.viewports,
            )
        return _from_grad_np(g_pos_np, ctx_autograd.pos_ref), None, None, None, None, None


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
        viewports: list[Viewport] | None,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        attr_np = _to_f32_np(vtx_attr)
        if d3d12_ctx is not None:
            img_np = _d3d12.interpolate(
                d3d12_ctx, pos_np, indices_np, mvp_np, geom, attr_np, background_value, viewports=viewports
            )
        else:
            img_np = _cpu.interpolate(
                pos_np, indices_np, mvp_np, geom, attr_np, background_value, viewports=viewports
            )

        ctx_autograd.pos_np = pos_np
        ctx_autograd.attr_np = attr_np
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.viewports = viewports
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        ctx_autograd.attr_ref = vtx_attr
        return _from_np(img_np, vtx_attr)

    @staticmethod
    def backward(ctx_autograd: Any, grad_image: torch.Tensor):
        if grad_image is None:
            return None, None, None, None, None, None, None, None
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
                viewports=ctx_autograd.viewports,
            )
        else:
            g_attr_np, g_uv_np, g_clip_w_np = _cpu.interpolate_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.attr_np,
                g_img_np,
                viewports=ctx_autograd.viewports,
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
                    viewports=ctx_autograd.viewports,
                )
            else:
                g_pos_np = _cpu.rasterize_backward(
                    ctx_autograd.pos_np,
                    ctx_autograd.indices_np,
                    ctx_autograd.mvp_np,
                    ctx_autograd.geom,
                    dL_d_uv=g_uv_np,
                    dL_d_clip_w=g_clip_w_np,
                    viewports=ctx_autograd.viewports,
                )
            grad_pos = _from_grad_np(g_pos_np, ctx_autograd.pos_ref)

        grad_attr = _from_np(g_attr_np, ctx_autograd.attr_ref) if ctx_autograd.needs_input_grad[1] else None
        return grad_pos, grad_attr, None, None, None, None, None, None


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
        mode: AntialiasMode,
        viewports: list[Viewport] | None,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        img_np = _to_f32_np(image)
        if d3d12_ctx is not None:
            aa_np = _d3d12.antialias(
                d3d12_ctx, pos_np, indices_np, mvp_np, geom, img_np, mode=mode, viewports=viewports
            )
        else:
            aa_np = _cpu.antialias(
                pos_np, indices_np, mvp_np, geom, img_np, mode=mode, viewports=viewports
            )

        ctx_autograd.pos_np = pos_np
        ctx_autograd.img_np = img_np
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.mode = mode
        ctx_autograd.viewports = viewports
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        ctx_autograd.img_ref = image
        return _from_np(aa_np, image)

    @staticmethod
    def backward(ctx_autograd: Any, grad_aa: torch.Tensor):
        if grad_aa is None:
            return None, None, None, None, None, None, None, None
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
                mode=ctx_autograd.mode,
                viewports=ctx_autograd.viewports,
            )
        else:
            g_img_np, g_pos_np = _cpu.antialias_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.img_np,
                g_aa_np,
                mode=ctx_autograd.mode,
                viewports=ctx_autograd.viewports,
            )
        grad_pos = _from_grad_np(g_pos_np, ctx_autograd.pos_ref) if ctx_autograd.needs_input_grad[0] else None
        grad_img = _from_np(g_img_np, ctx_autograd.img_ref) if ctx_autograd.needs_input_grad[1] else None
        return grad_pos, grad_img, None, None, None, None, None, None


class _SilhouetteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        geom: GeometryBuffer,
        mode: AntialiasMode,
        viewports: list[Viewport] | None,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        sil_hw = geom.silhouette()
        sil_hwc = np.ascontiguousarray(sil_hw[:, :, None])
        if mode == AntialiasMode.ANALYTICAL_BLEND:
            if d3d12_ctx is not None:
                out_hwc = _d3d12.antialias(
                    d3d12_ctx, pos_np, indices_np, mvp_np, geom, sil_hwc, mode=mode, viewports=viewports
                )
            else:
                out_hwc = _cpu.antialias(
                    pos_np, indices_np, mvp_np, geom, sil_hwc, mode=mode, viewports=viewports
                )
            out_hw = np.ascontiguousarray(out_hwc[:, :, 0])
        else:
            out_hw = sil_hw

        ctx_autograd.pos_np = pos_np
        ctx_autograd.sil_hwc = sil_hwc
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.geom = geom
        ctx_autograd.mode = mode
        ctx_autograd.viewports = viewports
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        return _from_np(out_hw, positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_sil: torch.Tensor):
        if grad_sil is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        g_sil_hwc = np.ascontiguousarray(_to_f32_np(grad_sil)[:, :, None])
        if ctx_autograd.d3d12_ctx is not None:
            _, g_pos_np = _d3d12.antialias_backward(
                ctx_autograd.d3d12_ctx,
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.sil_hwc,
                g_sil_hwc,
                mode=ctx_autograd.mode,
                viewports=ctx_autograd.viewports,
            )
        else:
            _, g_pos_np = _cpu.antialias_backward(
                ctx_autograd.pos_np,
                ctx_autograd.indices_np,
                ctx_autograd.mvp_np,
                ctx_autograd.geom,
                ctx_autograd.sil_hwc,
                g_sil_hwc,
                mode=ctx_autograd.mode,
                viewports=ctx_autograd.viewports,
            )
        return _from_grad_np(g_pos_np, ctx_autograd.pos_ref), None, None, None, None, None, None


def rasterize(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    resolution: tuple[int, int] | Resolution,
    opts: RasterizeOptions | None = None,
    *,
    viewports: Sequence[Viewport] | None = None,
    ctx: Any = None,
) -> tuple[GeometryBuffer, torch.Tensor]:
    """Rasterize a triangle mesh (single or multi-camera tiled) and return ``(geom, depth)``."""
    pos_np = _to_f32_np(positions)
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    r_opts = opts if opts is not None else RasterizeOptions()
    vp_list = list(viewports) if viewports is not None else None
    if ctx is not None:
        geom = _d3d12.rasterize(ctx, pos_np, idx_np, mvp_np, resolution, r_opts, viewports=vp_list)
    else:
        geom = _cpu.rasterize(pos_np, idx_np, mvp_np, resolution, r_opts, viewports=vp_list)
    depth = _RasterizeDepthFn.apply(positions, idx_np, mvp_np, geom, vp_list, ctx)
    return geom, depth


class _RasterizeLayersDepthFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray,
        mvp_np: np.ndarray,
        layers: list[GeometryBuffer],
        viewports: list[Viewport] | None,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        ctx_autograd.pos_np = _to_f32_np(positions)
        ctx_autograd.indices_np = indices_np
        ctx_autograd.mvp_np = mvp_np
        ctx_autograd.layers = layers
        ctx_autograd.viewports = viewports
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        if len(layers) == 0:
            raise ValueError("layers must be non-empty")
        stacked = np.stack([g.depth() for g in layers], axis=0)
        return _from_np(stacked, positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_depths: torch.Tensor):
        if grad_depths is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None, None, None, None
        g_depths_np = _to_f32_np(grad_depths)
        g_pos_sum = np.zeros((ctx_autograd.pos_np.size // 3, 3), dtype=np.float32)
        for k, geom in enumerate(ctx_autograd.layers):
            tri = geom.tri_id()
            if not np.any(tri):
                continue
            g_k = np.ascontiguousarray(g_depths_np[k])
            if ctx_autograd.d3d12_ctx is not None:
                g_pos_sum += _d3d12.rasterize_backward(
                    ctx_autograd.d3d12_ctx,
                    ctx_autograd.pos_np,
                    ctx_autograd.indices_np,
                    ctx_autograd.mvp_np,
                    geom,
                    dL_d_depth=g_k,
                    viewports=ctx_autograd.viewports,
                )
            else:
                g_pos_sum += _cpu.rasterize_backward(
                    ctx_autograd.pos_np,
                    ctx_autograd.indices_np,
                    ctx_autograd.mvp_np,
                    geom,
                    dL_d_depth=g_k,
                    viewports=ctx_autograd.viewports,
                )
        return _from_grad_np(g_pos_sum, ctx_autograd.pos_ref), None, None, None, None, None


def rasterize_layers(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    resolution: tuple[int, int] | Resolution,
    num_layers: int,
    opts: RasterizeOptions | None = None,
    *,
    viewports: Sequence[Viewport] | None = None,
    ctx: Any = None,
) -> tuple[list[GeometryBuffer], torch.Tensor]:
    """Deterministically peel ``num_layers`` front-to-back geometry layers and return ``(layers, depths)`` with shape ``(K, H, W)``."""
    pos_np = _to_f32_np(positions)
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    r_opts = opts if opts is not None else make_peel_rasterize_options()
    vp_list = list(viewports) if viewports is not None else None
    k_int = int(num_layers)
    if ctx is not None:
        layers = _d3d12.rasterize_layers(ctx, pos_np, idx_np, mvp_np, resolution, k_int, r_opts, viewports=vp_list)
    else:
        layers = _cpu.rasterize_layers(pos_np, idx_np, mvp_np, resolution, k_int, r_opts, viewports=vp_list)
    depths = _RasterizeLayersDepthFn.apply(positions, idx_np, mvp_np, layers, vp_list, ctx)
    return layers, depths


class DepthPeeler:
    """Context manager for incremental front-to-back depth peeling in PyTorch."""

    def __init__(
        self,
        positions: torch.Tensor,
        indices: torch.Tensor | np.ndarray,
        mvp: torch.Tensor | np.ndarray,
        resolution: tuple[int, int] | Resolution,
        opts: RasterizeOptions | None = None,
        *,
        viewports: Sequence[Viewport] | None = None,
        ctx: Any = None,
    ) -> None:
        self._positions = positions
        self._pos_np = _to_f32_np(positions)
        self._idx_np = (
            _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
        )
        self._mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
        self._resolution = resolution
        self._res_obj = (
            resolution if isinstance(resolution, Resolution) else Resolution(int(resolution[0]), int(resolution[1]))
        )
        self._opts = opts if opts is not None else make_peel_rasterize_options()
        self._viewports = list(viewports) if viewports is not None else None
        self._ctx = ctx
        self._entered = False
        self._layer_idx = 0
        self._cpu_peeler = None
        self._d3d_pos = None
        self._d3d_idx = None
        self._d3d_gmesh = None
        self._d3d_geom = None
        self._d3d_ping = None

    def __enter__(self) -> DepthPeeler:
        if self._entered:
            raise RuntimeError("DepthPeeler cannot be re-entered")
        if self._ctx is not None:
            if _d3d12 is None:
                raise RuntimeError("Direct3D 12 backend is not available")
            n_pix = max(1, int(self._res_obj.num_pixels))
            nv = int(self._pos_np.shape[0]) if self._pos_np.ndim == 2 else int(self._pos_np.size // 3)
            nt = int(self._idx_np.shape[0]) if self._idx_np.ndim == 2 else int(self._idx_np.size // 3)
            self._d3d_pos = _d3d12.DeviceBuffer.from_numpy(
                self._ctx, np.ascontiguousarray(self._pos_np, dtype=np.float32)
            )
            self._d3d_idx = _d3d12.DeviceBuffer.from_numpy(
                self._ctx, np.ascontiguousarray(self._idx_np, dtype=np.uint32)
            )
            self._d3d_gmesh = _d3d12.GpuMeshView(self._d3d_pos, self._d3d_idx, nv, nt)
            self._d3d_geom = _d3d12.DeviceBuffer.create(self._ctx, n_pix * 16)
            self._d3d_ping = [
                _d3d12.DeviceBuffer.create(self._ctx, n_pix * 8),
                _d3d12.DeviceBuffer.create(self._ctx, n_pix * 8),
            ]
        else:
            self._cpu_peeler = _cpu.DepthPeeler.create(
                self._pos_np,
                self._idx_np,
                self._mvp_np,
                self._resolution,
                self._opts,
                viewports=self._viewports,
            )
        self._layer_idx = 0
        self._entered = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._entered = False
        self._cpu_peeler = None
        self._d3d_gmesh = None
        self._d3d_pos = None
        self._d3d_idx = None
        self._d3d_geom = None
        self._d3d_ping = None

    def rasterize_next_layer(self) -> tuple[GeometryBuffer, torch.Tensor]:
        if not self._entered:
            raise RuntimeError("DepthPeeler.rasterize_next_layer() must be called inside a `with` block")
        if self._ctx is not None:
            cur_di = self._d3d_ping[self._layer_idx & 1]
            prev_di = self._d3d_ping[(self._layer_idx - 1) & 1] if self._layer_idx > 0 else None
            _d3d12.rasterize_peel_layer_gpu(
                self._ctx,
                self._d3d_gmesh,
                self._mvp_np,
                self._resolution,
                self._d3d_geom,
                cur_di,
                prev_depth_id=prev_di,
                opts=self._opts,
                viewports=self._viewports,
            )
            geom = self._d3d_geom.download_geometry(
                self._ctx,
                self._resolution,
                opts=self._opts,
                viewports=self._viewports,
            )
        else:
            geom = self._cpu_peeler.next_layer()
        self._layer_idx += 1
        depth = _RasterizeDepthFn.apply(
            self._positions, self._idx_np, self._mvp_np, geom, self._viewports, self._ctx
        )
        return geom, depth


def interpolate(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    geom: GeometryBuffer,
    vtx_attr: torch.Tensor,
    background_value: float = 0.0,
    *,
    viewports: Sequence[Viewport] | None = None,
    ctx: Any = None,
) -> torch.Tensor:
    """Perspective-correct (or RayPlane) attribute interpolation connected to ``positions`` and ``vtx_attr``."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    vp_list = list(viewports) if viewports is not None else None
    return _InterpolateFn.apply(positions, vtx_attr, idx_np, mvp_np, geom, float(background_value), vp_list, ctx)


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
    mode: AntialiasMode = AntialiasMode.ANALYTICAL_BLEND,
    *,
    viewports: Sequence[Viewport] | None = None,
    ctx: Any = None,
) -> torch.Tensor:
    """Silhouette boundary differentiation (analytical blend or EdgeGrad passthrough)."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    vp_list = list(viewports) if viewports is not None else None
    return _AntialiasFn.apply(positions, image, idx_np, mvp_np, geom, mode, vp_list, ctx)


def silhouette(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    mvp: torch.Tensor | np.ndarray,
    geom: GeometryBuffer,
    mode: AntialiasMode = AntialiasMode.EDGE_GRAD_PASSTHROUGH,
    *,
    viewports: Sequence[Viewport] | None = None,
    ctx: Any = None,
) -> torch.Tensor:
    """Differentiable ``(H, W)`` binary silhouette tensor (exact 0/1 forward under ``EDGE_GRAD_PASSTHROUGH``)."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    mvp_np = _to_f32_np(mvp) if isinstance(mvp, torch.Tensor) else np.ascontiguousarray(mvp, dtype=np.float32)
    vp_list = list(viewports) if viewports is not None else None
    return _SilhouetteFn.apply(positions, idx_np, mvp_np, geom, mode, vp_list, ctx)


class _GraphLaplacianFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx_autograd: Any, positions: torch.Tensor, csr: GraphLaplacianCsr) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        out_np = _cpu.multiply_graph_laplacian(csr, pos_np)
        ctx_autograd.csr = csr
        ctx_autograd.pos_ref = positions
        return _from_np(out_np, positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None
        g_in = _to_f32_np(grad_out)
        # Symmetric L^T = L
        g_pos = _cpu.multiply_graph_laplacian(ctx_autograd.csr, g_in)
        return _from_grad_np(g_pos, ctx_autograd.pos_ref), None


class _LaplacianLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        regularizer: Any,
        opts: LaplacianRegularizerOptions,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        val, g_pos_np = regularizer.forward_backward(pos_np, opts)
        ctx_autograd.g_pos_np = g_pos_np
        ctx_autograd.pos_ref = positions
        return torch.tensor(val, dtype=positions.dtype, device=positions.device)

    @staticmethod
    def backward(ctx_autograd: Any, grad_loss: torch.Tensor):
        if grad_loss is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None
        scale = float(grad_loss.detach().to(device="cpu").item())
        return _from_grad_np(ctx_autograd.g_pos_np * scale, ctx_autograd.pos_ref), None, None


class _TriNormalsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        if d3d12_ctx is not None:
            nrm_np = _d3d12.tri_normals(d3d12_ctx, pos_np, indices_np)
        else:
            nrm_np = _cpu.tri_normals(pos_np, indices_np)
        ctx_autograd.pos_np = pos_np
        ctx_autograd.indices_np = indices_np
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        return _from_np(nrm_np, positions)

    @staticmethod
    def backward(ctx_autograd: Any, grad_normals: torch.Tensor):
        if grad_normals is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None
        g_nrm_np = _to_f32_np(grad_normals)
        if ctx_autograd.d3d12_ctx is not None:
            g_pos_np = _d3d12.tri_normals_backward(ctx_autograd.d3d12_ctx, ctx_autograd.pos_np, ctx_autograd.indices_np, g_nrm_np)
        else:
            g_pos_np = _cpu.tri_normals_backward(ctx_autograd.pos_np, ctx_autograd.indices_np, g_nrm_np)
        return _from_grad_np(g_pos_np, ctx_autograd.pos_ref), None, None


class _NormalLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        regularizer: Any,
        opts: NormalRegularizerOptions,
    ) -> torch.Tensor:
        pos_np = _to_f32_np(positions)
        val, g_pos_np = regularizer.forward_backward(pos_np, opts)
        ctx_autograd.g_pos_np = g_pos_np
        ctx_autograd.pos_ref = positions
        return torch.tensor(val, dtype=positions.dtype, device=positions.device)

    @staticmethod
    def backward(ctx_autograd: Any, grad_loss: torch.Tensor):
        if grad_loss is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None
        scale = float(grad_loss.detach().to(device="cpu").item())
        return _from_grad_np(ctx_autograd.g_pos_np * scale, ctx_autograd.pos_ref), None, None


def graph_laplacian(
    positions: torch.Tensor,
    csr_or_indices: GraphLaplacianCsr | torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Apply symmetric unnormalized graph Laplacian ``L = D - A`` to ``(V, 3)`` vertex positions."""
    if isinstance(csr_or_indices, GraphLaplacianCsr):
        csr = csr_or_indices
    else:
        idx_np = (
            _to_u32_np(csr_or_indices)
            if isinstance(csr_or_indices, torch.Tensor)
            else np.ascontiguousarray(csr_or_indices, dtype=np.uint32)
        )
        csr = _cpu.build_graph_laplacian(int(positions.shape[0]), idx_np)
    return _GraphLaplacianFn.apply(positions, csr)


def laplacian_loss(
    positions: torch.Tensor,
    regularizer: Any,
    opts: LaplacianRegularizerOptions | None = None,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Compute scalar graph Laplacian shape preservation loss using a prebuilt regularizer."""
    l_opts = opts if opts is not None else LaplacianRegularizerOptions()
    if ctx is not None:
        pos_np = _to_f32_np(positions)

        class _GpuLapBridge(torch.autograd.Function):
            @staticmethod
            def forward(ca: Any, p: torch.Tensor) -> torch.Tensor:
                val, g_np = regularizer.forward_backward(ctx, pos_np, l_opts)
                ca.g_np = g_np
                ca.p_ref = p
                return torch.tensor(val, dtype=p.dtype, device=p.device)

            @staticmethod
            def backward(ca: Any, grad_loss: torch.Tensor):
                if grad_loss is None or not ca.needs_input_grad[0]:
                    return None
                scale = float(grad_loss.detach().to(device="cpu").item())
                return _from_grad_np(ca.g_np * scale, ca.p_ref)

        return _GpuLapBridge.apply(positions)
    return _LaplacianLossFn.apply(positions, regularizer, l_opts)


def tri_normals(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Compute unnormalized triangle cross-product normals ``(T, 3)``."""
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    return _TriNormalsFn.apply(positions, idx_np, ctx)


def normal_loss(
    positions: torch.Tensor,
    regularizer: Any,
    opts: NormalRegularizerOptions | None = None,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Compute scalar unit face normal regularization loss using a prebuilt regularizer."""
    n_opts = opts if opts is not None else NormalRegularizerOptions()
    if ctx is not None:
        pos_np = _to_f32_np(positions)

        class _GpuNormBridge(torch.autograd.Function):
            @staticmethod
            def forward(ca: Any, p: torch.Tensor) -> torch.Tensor:
                val, g_np = regularizer.forward_backward(ctx, pos_np, n_opts)
                ca.g_np = g_np
                ca.p_ref = p
                return torch.tensor(val, dtype=p.dtype, device=p.device)

            @staticmethod
            def backward(ca: Any, grad_loss: torch.Tensor):
                if grad_loss is None or not ca.needs_input_grad[0]:
                    return None
                scale = float(grad_loss.detach().to(device="cpu").item())
                return _from_grad_np(ca.g_np * scale, ca.p_ref)

        return _GpuNormBridge.apply(positions)
    return _NormalLossFn.apply(positions, regularizer, n_opts)


def vertex_areas(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Compute per-vertex Voronoi/barycentric 1/3 triangle areas ``(V,)``."""
    pos_np = _to_f32_np(positions)
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    areas_np = _d3d12.vertex_areas(ctx, pos_np, idx_np) if ctx is not None else _cpu.vertex_areas(pos_np, idx_np)
    return _from_np(areas_np, positions)


def adaptive_vertex_radii(
    positions: torch.Tensor,
    indices: torch.Tensor | np.ndarray,
    scale: float = 2.0,
    min_radius: float = 1e-7,
    *,
    ctx: Any = None,
) -> torch.Tensor:
    """Compute adaptive regularization radii ``max(sqrt(area_v) * scale, min_radius)`` of shape ``(V,)``."""
    pos_np = _to_f32_np(positions)
    idx_np = _to_u32_np(indices) if isinstance(indices, torch.Tensor) else np.ascontiguousarray(indices, dtype=np.uint32)
    rad_np = (
        _d3d12.adaptive_vertex_radii(ctx, pos_np, idx_np, float(scale), float(min_radius))
        if ctx is not None
        else _cpu.adaptive_vertex_radii(pos_np, idx_np, float(scale), float(min_radius))
    )
    return _from_np(rad_np, positions)


def _clone_elastic_opts(opts: ElasticFilterOptions | None, isolate: bool | None = None) -> ElasticFilterOptions:
    f_opts = ElasticFilterOptions()
    if opts is not None:
        f_opts.enabled = opts.enabled
        f_opts.nu = opts.nu
        f_opts.radius_mode = opts.radius_mode
        f_opts.fixed_radius = opts.fixed_radius
        f_opts.adaptive_scale = opts.adaptive_scale
        f_opts.min_radius = opts.min_radius
        f_opts.method = opts.method
        f_opts.theta = opts.theta
        f_opts.multipole_order = opts.multipole_order
        f_opts.leaf_size = opts.leaf_size
        f_opts.rebuild_interval = opts.rebuild_interval
        f_opts.isolate_connected_components = opts.isolate_connected_components
    if isolate is not None:
        f_opts.isolate_connected_components = bool(isolate)
    return f_opts


def _opt_u32_np(arr: torch.Tensor | np.ndarray | None) -> np.ndarray | None:
    if arr is None:
        return None
    if isinstance(arr, torch.Tensor):
        return _to_u32_np(arr)
    return np.ascontiguousarray(arr, dtype=np.uint32)


def elastic_filter(
    source_positions: torch.Tensor,
    in_rhs: torch.Tensor,
    query_positions: torch.Tensor | None = None,
    opts: ElasticFilterOptions | None = None,
    source_radii: torch.Tensor | np.ndarray | None = None,
    *,
    component_ids: torch.Tensor | np.ndarray | None = None,
    source_component_ids: torch.Tensor | np.ndarray | None = None,
    query_component_ids: torch.Tensor | np.ndarray | None = None,
    indices: torch.Tensor | np.ndarray | None = None,
    ctx: Any = None,
) -> torch.Tensor:
    """Apply 3D regularized elastic Green's function filter (detached gradient-preconditioning op)."""
    f_opts = _clone_elastic_opts(opts)
    src_np = _to_f32_np(source_positions)
    rhs_np = _to_f32_np(in_rhs)
    qry_np = _to_f32_np(query_positions) if query_positions is not None else None
    rad_np = (
        _to_f32_np(source_radii)
        if isinstance(source_radii, torch.Tensor)
        else (np.ascontiguousarray(source_radii, dtype=np.float32) if source_radii is not None else None)
    )
    comp_np = _opt_u32_np(component_ids)
    scomp_np = _opt_u32_np(source_component_ids)
    qcomp_np = _opt_u32_np(query_component_ids)
    if (
        f_opts.isolate_connected_components
        and comp_np is None
        and scomp_np is None
        and qcomp_np is None
        and indices is not None
        and qry_np is None
    ):
        idx_np = _opt_u32_np(indices)
        comp_np, _ = _cpu.extract_connected_components(int(src_np.shape[0]), idx_np)
    out_np = (
        _d3d12.elastic_filter(
            ctx,
            src_np,
            rhs_np,
            qry_np,
            f_opts,
            rad_np,
            component_ids=comp_np,
            source_component_ids=scomp_np,
            query_component_ids=qcomp_np,
        )
        if ctx is not None
        else _cpu.elastic_filter(
            src_np,
            rhs_np,
            qry_np,
            f_opts,
            rad_np,
            component_ids=comp_np,
            source_component_ids=scomp_np,
            query_component_ids=qcomp_np,
        )
    )
    return _from_np(out_np, source_positions)


class _ElasticGradFilterFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx_autograd: Any,
        positions: torch.Tensor,
        indices_np: np.ndarray | None,
        rad_np: np.ndarray | None,
        comp_np: np.ndarray | None,
        f_opts: ElasticFilterOptions,
        d3d12_ctx: Any,
    ) -> torch.Tensor:
        ctx_autograd.pos_np = _to_f32_np(positions)
        ctx_autograd.indices_np = indices_np
        ctx_autograd.rad_np = rad_np
        ctx_autograd.comp_np = comp_np
        ctx_autograd.f_opts = f_opts
        ctx_autograd.d3d12_ctx = d3d12_ctx
        ctx_autograd.pos_ref = positions
        return positions.clone()

    @staticmethod
    def backward(ctx_autograd: Any, grad_positions: torch.Tensor):
        if grad_positions is None or not ctx_autograd.needs_input_grad[0]:
            return None, None, None, None, None, None
        g_np = _to_f32_np(grad_positions)
        f_opts = ctx_autograd.f_opts
        rad_np = ctx_autograd.rad_np
        comp_np = ctx_autograd.comp_np
        d3d = ctx_autograd.d3d12_ctx
        if f_opts.radius_mode == ElasticRadiusMode.PER_VERTEX and rad_np is None:
            if ctx_autograd.indices_np is None:
                raise ValueError("indices or source_radii must be provided when radius_mode == PER_VERTEX")
            rad_np = (
                _d3d12.adaptive_vertex_radii(
                    d3d, ctx_autograd.pos_np, ctx_autograd.indices_np, f_opts.adaptive_scale, f_opts.min_radius
                )
                if d3d is not None
                else _cpu.adaptive_vertex_radii(
                    ctx_autograd.pos_np, ctx_autograd.indices_np, f_opts.adaptive_scale, f_opts.min_radius
                )
            )
        if f_opts.isolate_connected_components and comp_np is None:
            if ctx_autograd.indices_np is None:
                raise ValueError("indices or component_ids must be provided when isolate_connected_components is True")
            comp_np, _ = _cpu.extract_connected_components(int(ctx_autograd.pos_np.shape[0]), ctx_autograd.indices_np)
        out_np = (
            _d3d12.elastic_filter(d3d, ctx_autograd.pos_np, g_np, None, f_opts, rad_np, component_ids=comp_np)
            if d3d is not None
            else _cpu.elastic_filter(ctx_autograd.pos_np, g_np, None, f_opts, rad_np, component_ids=comp_np)
        )
        return _from_grad_np(out_np, ctx_autograd.pos_ref), None, None, None, None, None


def elastic_grad_filter(
    positions: torch.Tensor,
    opts: ElasticFilterOptions | None = None,
    indices: torch.Tensor | np.ndarray | None = None,
    source_radii: torch.Tensor | np.ndarray | None = None,
    *,
    component_ids: torch.Tensor | np.ndarray | None = None,
    isolate_connected_components: bool | None = None,
    ctx: Any = None,
) -> torch.Tensor:
    """Identity-forward PyTorch wrapper that preconditions backward vertex gradients via ``elastic_filter``."""
    f_opts = _clone_elastic_opts(opts, isolate=isolate_connected_components)
    idx_np = _opt_u32_np(indices)
    comp_np = _opt_u32_np(component_ids)
    rad_np = (
        _to_f32_np(source_radii)
        if isinstance(source_radii, torch.Tensor)
        else (np.ascontiguousarray(source_radii, dtype=np.float32) if source_radii is not None else None)
    )
    return _ElasticGradFilterFn.apply(positions, idx_np, rad_np, comp_np, f_opts, ctx)


__all__ = [
    "DepthPeeler",
    "adaptive_vertex_radii",
    "antialias",
    "elastic_filter",
    "elastic_grad_filter",
    "graph_laplacian",
    "interpolate",
    "laplacian_loss",
    "make_peel_rasterize_options",
    "normal_loss",
    "rasterize",
    "rasterize_layers",
    "silhouette",
    "texture",
    "tri_normals",
    "vertex_areas",
]
