# SPDX-License-Identifier: MIT
"""Barygrad: CUDA-free C++23 differentiable rasterizer (CPU & Direct3D 12)."""

from __future__ import annotations

from ._barygrad import (
    HAS_D3D12,
    VERSION_MAJOR,
    VERSION_MINOR,
    VERSION_PATCH,
    Adam,
    AdamOptions,
    CullMode,
    GeometryBuffer,
    RasterizeOptions,
    Resolution,
    TextureBoundaryMode,
    TextureFilterMode,
    TextureOptions,
    cpu,
    identity_mat4,
)

__version__ = f"{VERSION_MAJOR}.{VERSION_MINOR}.{VERSION_PATCH}"

__all__ = [
    "HAS_D3D12",
    "VERSION_MAJOR",
    "VERSION_MINOR",
    "VERSION_PATCH",
    "Adam",
    "AdamOptions",
    "CullMode",
    "GeometryBuffer",
    "RasterizeOptions",
    "Resolution",
    "TextureBoundaryMode",
    "TextureFilterMode",
    "TextureOptions",
    "__version__",
    "cpu",
    "identity_mat4",
]

if HAS_D3D12:
    from ._barygrad import d3d12, d3d12_enumerate_adapters

    __all__.extend(["d3d12", "d3d12_enumerate_adapters"])
