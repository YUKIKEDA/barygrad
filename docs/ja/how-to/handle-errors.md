# エラーハンドリング（`std::expected`）

Barygrad のすべての公開 API は C++ 例外を送出せず、`barygrad::Result<T>`（`std::expected<T, Error>` のエイリアス）を返します。

## 基本的な検査パターン

```cpp
#include <barygrad/barygrad.hpp>
#include <iostream>

barygrad::Result<barygrad::ImageBuffer> render_rgb(
    const barygrad::MeshView& mesh,
    const barygrad::Mat4& mvp,
    barygrad::Resolution res,
    barygrad::VertexAttrView colors)
{
    barygrad::GeometryBuffer geom;
    if (auto r = barygrad::cpu::rasterize(mesh, mvp, res, geom); !r)
        return std::unexpected(r.error());

    barygrad::ImageBuffer img;
    if (auto r = barygrad::cpu::interpolate(mesh, mvp, geom, colors, img); !r)
        return std::unexpected(r.error());

    return img;
}
```

呼び出し側では `has_value()` / `operator bool` で成否を確認し、失敗時は `error().code` と `error().message` を参照します。

```cpp
auto res = render_rgb(mesh, mvp, {64, 64}, colors);
if (!res)
{
    const auto& err = res.error();
    switch (err.code)
    {
        case barygrad::ErrorCode::InvalidArgument:
            std::cerr << "[InvalidArgument] " << err.message << '\n';
            break;
        case barygrad::ErrorCode::DimensionMismatch:
            std::cerr << "[DimensionMismatch] " << err.message << '\n';
            break;
        case barygrad::ErrorCode::BackendUnavailable:
        case barygrad::ErrorCode::DeviceError:
            std::cerr << "[Backend] " << err.message << '\n';
            break;
    }
    return 1;
}
```

## よくあるエラーと対処

- **`DimensionMismatch`**:
  - `dL_d_uv` は `H * W * 2`、`dL_d_depth` は `H * W`、`dL_d_positions` は `3 * num_vertices`、`dL_d_clip_w` は `num_vertices` 要素が必要です。
  - 勾配計算が不要な出力スパンには、中途半端なサイズではなく**空スパン `{}`** を渡してください。
- **`DeviceError`（D3D12）**:
  - `err.message` に失敗した API 名と 16 進数の `HRESULT`（例: `0x887A0005`）が含まれます。
  - ハードウェア GPU で問題が出る場合は `BARYGRAD_D3D12_WARP=1` を設定して再現性を切り分けてください。
