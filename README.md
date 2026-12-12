# Barygrad

CUDA-free **C++23** differentiable rasterizer library evolved from `DiffRasterCpp`.

## Highlights

- **Zero-dependency CPU core (`barygrad::cpu`)**: Pure C++23 (`std::expected`, `std::span`), cross-platform (Linux / Windows / macOS).
- **Separated modular primitives**:
  - `rasterize` / `rasterize_backward` (supports both `dL/d_uv` and **`dL/d_depth`** backpropagation)
  - `interpolate` / `interpolate_backward` (arbitrary $C$-channel perspective-correct $1/w$ interpolation)
  - `antialias` / `antialias_backward` (arbitrary $C$-channel analytical silhouette antialiasing)
  - `pix2tri`, `pix2depth`, `extract_tri_id`, `extract_depth`
- **Evolved D3D12 HLSL shaders (Shader Model 6.6)**:
  - 2-pass 64-bit `InterlockedMin` lock-free depth + `tri_id` rasterization (race-free)
  - Lock-free CAS `atomicAddFloat` (eliminates fixed-point `GRAD_SCALE` overflow/underflow)
  - Offline DXIL embedding via `dxc -Fh` (`cmake/CompileShaders.cmake`)
- **Packaging**: Ready for `find_package(barygrad CONFIG REQUIRED)`, `FetchContent`, and `vcpkg` overlay ports (`ports/barygrad/`).

## Build & Test (Linux / macOS / Windows)

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure
```
