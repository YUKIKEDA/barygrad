# ラスタライズ設定と抽出パスの使い分け

## 1. カリングとワインディング

`RasterizeOptions::cull_mode` で表面・裏面カリングを制御します。

- `CullMode::None`（既定）: 表裏両面を描画します。開いたサーフェスやワインディングが混在するメッシュに安全です。
- `CullMode::Back`: Y-up スクリーン空間で時計回り（CW）の三角形を除外し、反時計回り（CCW）のみを描画します。閉じたメッシュの描画負荷削減に有効です。
- `CullMode::Front`: 反時計回り（CCW）を除外し、時計回り（CW）のみを描画します。

## 2. 共有エッジの隙間防止（`edge_epsilon`）

隣接する 2 つの三角形が共有する辺のちょうど上にピクセル中心が乗ったとき、浮動小数点丸め誤差で両方の三角形から外れたと判定されることがあります。

- 既定値 `edge_epsilon = 1e-6f` は、重心座標の内外判定にわずかな許容誤差を与えてヘアライン状の隙間を防ぎます。
- 厳密な数学的内外テストが必要な場合は `edge_epsilon = 0.0f` を指定してください。

## 3. ニアプレーンクリッピング（`clip_near_plane`）

カメラがメッシュに接近し、1 枚の三角形がカメラ近平面（クリップ空間 $w = 0$）をまたぐ場合、透視除算 $x/w, y/w$ が破綻します。

- `clip_near_plane = true`（CPU バックエンド）を設定すると、各三角形を $w \ge \text{near\_w\_epsilon}$ の半空間に対してホモジニアス・クリッピング（Sutherland-Hodgman）し、分割後の小三角形の重心座標を元三角形の重心座標へ透視補正付きで逆写像して記録します。
- 既定は `false` です（全頂点がカメラ前方にある一般的なシーンではオーバーヘッドを避けられます）。

## 4. `pix2tri` / `pix2depth` と `extract_tri_id` / `extract_depth` の使い分け

| 状況 | 推奨 API | 理由 |
| --- | --- | --- |
| すでに `rasterize()` で `GeometryBuffer` を得ている | `extract_tri_id` / `extract_depth` | 再ラスタライズを行わず O(H×W) のメモリコピーのみで抽出できる |
| 三角形 ID マップまたは深度マップだけが欲しい | `pix2tri` / `pix2depth` | 呼び出し側のコードが簡潔になり、`GeometryBuffer` を意識せずに済む |

深度に対して勾配を流したい場合は、`rasterize` で得た `GeometryBuffer` と `extract_depth` を組み合わせ、計算した `dL_d_depth` を `RasterizeBackwardInput` 経由で `rasterize_backward` へ渡してください。

## 5. 多層ラスタライズ（Depth Peeling / `rasterize_layers`）

外殻メッシュの内部にある空洞・多層構造を可視化して微分するには、`cpu::rasterize_layers` / `d3d12::rasterize_layers`（または PyTorch ブリッジの `barygrad.torch.rasterize_layers`・`barygrad.torch.DepthPeeler`）を使用します。

- **推奨オプション（`make_peel_rasterize_options()`）**: `CullMode::None`・`edge_epsilon = 0.0f`・`FillRule::TopLeft` を設定します。`FillRule::EdgeEpsilon`（`1e-6f`）では隣接三角形の共有辺上で同一画素へ 2 回ヒットし、手前の層の隣接三角形が次層へ漏れることがあるため、`TopLeft` の使用を推奨します。
- **決定論的剥離条件**: 64-bit 順序保存キーと 1 始まり三角形 ID 比較（`key <= prev_key || tri_id == prev_tri_id`）により、深度イプシロン調整なしに薄肉内壁や `clip_near_plane = true` の分割対角線上の重複ヒットを防止します。
- **内部構造の深度勾配（`AnalyticalBlend` 推奨）**: 多層深度マップの各層を 1 チャンネル `ImageBuffer` として `antialias(..., AntialiasMode::AnalyticalBlend)` へ通し、`antialias_backward` と `rasterize_backward` を合算することで、外殻に遮蔽された内部頂点に対しても高精度な XY 輪郭勾配と Z/傾き勾配が到達します。
- **`barygrad.torch.DepthPeeler`**:
  ```python
  with barygrad.torch.DepthPeeler(positions, indices, mvp, (128, 128), ctx=ctx) as peeler:
      for k in range(4):
          geom_k, depth_k = peeler.rasterize_next_layer()
  ```
