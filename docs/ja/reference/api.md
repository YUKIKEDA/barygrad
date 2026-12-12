# API リファレンス

すべての公開ヘッダは `#include <barygrad/barygrad.hpp>` から一括インクルードできます。  
名前空間は `barygrad`（共通型）、`barygrad::cpu`（CPU 実装）、`barygrad::d3d12`（Windows D3D12 実装）に分かれています。

## 共通型 (`barygrad`)

- `Result<T>` = `std::expected<T, Error>`
- `Resolution { int width, height; }`
- `Mat4` — 行優先 4×4 浮動小数点行列（`identity_mat4()` 等を提供）
- `MeshView` — 非所有ビュー（`std::span<const float> positions`, `std::span<const uint32_t> indices`）
- `VertexAttrView` / `VertexAttrGradView` — 任意チャンネル数 `C` の頂点属性ビュー
- `TextureView` / `TextureGradView` — `H × W × C` レイアウトの 2D テクスチャビュー
- `GeometryPixel { float u, v, depth; uint32_t tri_id; }` — `tri_id == 0` は背景、`1..T` は 1-based 三角形 ID
- `GeometryBuffer` / `ImageBuffer` / `ScalarBuffer<T>`
- `RasterizeOptions` — `cull_mode`, `edge_epsilon`, `min_depth`, `max_depth`, `clear_depth`, `clip_near_plane`, `near_w_epsilon`
- `TextureOptions` — `filter_mode` (`Bilinear` / `Nearest`), `boundary_mode` (`Clamp` / `Wrap` / `Zero`), `background_value`
- `RasterizeBackwardInput` — `dL_d_uv`, `dL_d_depth`, `dL_d_clip_w`（いずれも必要なものだけ非空スパンを渡す）

## 公開オペレータ (`barygrad::cpu` / `barygrad::d3d12`)

`barygrad::d3d12` の各関数は先頭引数に `d3d12::Context &ctx` を受け取ります（`extract_tri_id` / `extract_depth` を除く）。

| カテゴリ | 関数 | 説明 |
| --- | --- | --- |
| 順伝播 | `rasterize` | メッシュをラスタライズし `GeometryBuffer` を出力 |
| 順伝播 | `interpolate` | 頂点属性を透視補正補間し `ImageBuffer` を出力 |
| 順伝播 | `texture` | 2D UV 画像からテクスチャをサンプリング |
| 順伝播 | `antialias` | シルエット境界の解析的アンチエイリアス |
| 逆伝播 | `rasterize_backward` | `dL_d_uv`・`dL_d_depth`・`dL_d_clip_w` を `dL_d_positions` へ加算 |
| 逆伝播 | `interpolate_backward` | `dL_d_image` から `dL_d_vtx_attr`, `dL_d_uv`, `dL_d_clip_w` を計算 |
| 逆伝播 | `texture_backward` | `dL_d_image` から `dL_d_tex` と `dL_d_uv_image` を計算 |
| 逆伝播 | `antialias_backward` | `dL_d_aa` から `dL_d_image` とシルエット経由の `dL_d_positions` を計算 |
| 補助 | `pix2tri` / `pix2depth` | 三角形 ID マップ / 深度マップの直接取得 |
| 補助 | `extract_tri_id` / `extract_depth` | 既存 `GeometryBuffer` からのゼロ再ラスタライズ抽出 |

## GPU オプティマイザ (`barygrad::d3d12::Optimizer`)

`Optimizer::create(ctx, res, attr_channels)` で生成し、`set_scene`・`set_target_image`・（任意）`set_target_depth` の後に `run(num_iterations, learning_rate)` を呼ぶことで、N 回の順伝播・損失計算・逆伝播・SGD 更新を単一の D3D12 コマンドリスト上で完結させます。
