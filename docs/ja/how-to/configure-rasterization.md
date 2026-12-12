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
