# 座標系とメモリレイアウト

CPU バックエンドと Direct3D 12 バックエンドは、座標系・巻き方向・バッファレイアウト・勾配蓄積の規約を完全に一致させています。外部のカメラ行列やメッシュローダと接続する際は、本ページの仕様に従ってください。

## 行列レイアウト（`Mat4`）

`barygrad::Mat4` は `std::array<float, 16>` のエイリアスで、**列優先（column-major）** 格納を採用しています。要素 `(row, col)`（0 始まり）は次のインデックスに対応します。

$$
M_{\text{row}, \text{col}} = \text{m}[\text{col} \times 4 + \text{row}]
$$

頂点座標 $\mathbf{p} = (x, y, z, 1)^\top$ にモデル・ビュー・プロジェクション行列 $M$ を適用したクリップ空間座標 $\mathbf{c} = (c_x, c_y, c_z, c_w)^\top = M\mathbf{p}$ は次式で計算されます。

$$
c_r = M_{r,0} x + M_{r,1} y + M_{r,2} z + M_{r,3}, \quad r \in \{0, 1, 2, 3\}
$$

```{note}
Direct3D 12 バックエンドでは、定数バッファへ書き込む直前に内部で $M^\top$ へ転置して HLSL シェーダに渡します。呼び出し側はバックエンドの違いを意識せず、常に列優先の `Mat4` をそのまま渡してください。
```

## クリップ空間・NDC・スクリーン空間

クリップ空間座標 $(c_x, c_y, c_z, c_w)$ は、透視除算によって正規化デバイス座標（NDC）へ変換されます。

$$
\text{ndc}_x = \frac{c_x}{c_w}, \qquad
\text{ndc}_y = \frac{c_y}{c_w}, \qquad
\text{ndc}_z = \frac{c_z}{c_w}
$$

解像度 $W \times H$（またはビューポート `Viewport{x, y, width, height}`）のスクリーン空間座標 $(s_x, s_y)$ への写像は次のとおりです。

$$
s_x = v_x + (\text{ndc}_x \cdot 0.5 + 0.5) \cdot v_w - \text{sample\_offset\_x}, \qquad
s_y = \begin{cases}
v_y + (\text{ndc}_y \cdot 0.5 + 0.5) \cdot v_h - \text{sample\_offset\_y} & (\text{YDirection::Up}) \\
v_y + (0.5 - \text{ndc}_y \cdot 0.5) \cdot v_h - \text{sample\_offset\_y} & (\text{YDirection::Down})
\end{cases}
$$

ピクセル中心サンプル座標 $(p_x + \text{sample\_offset\_x}, p_y + \text{sample\_offset\_y})$ は上式における連続座標 $(p_x, p_y)$ に対応します（`sample_offset_x/y = 0.5f` のときピクセル中心 `(px + 0.5, py + 0.5)`、`0.0f` のときピクセル原点格子点）。

| 項目 | 既定値 | `RasterizeOptions` で設定可能なオプション |
|---|---|---|
| Y 軸の向き | `YDirection::Up`（`py = 0` が下端） | `YDirection::Down`（行 `0` が画像上端となる画像ファイル座標系） |
| サンプル位置 | `(0.5, 0.5)`（ピクセル中心） | `sample_offset_x/y = 0.0f`（格子点基準）など任意の値 |
| 深度比較方向 | `DepthCompare::Less` | `DepthCompare::Greater`（Reverse-Z・大きい `ndc_z` が手前） |
| 出力深度マップ | `DepthMapping::Ndc`（$\text{ndc}_z$） | `DepthMapping::ZeroToOne`（$(\text{ndc}_z + 1)/2$） |
| 深度クリップ | `clip_depth_range = true`（`[min_depth, max_depth]`） | `clip_depth_range = false`（深度範囲切り捨て OFF） |
| Z 初期値と背景出力 | `clear_depth`（`effective_background_depth()`） | `z_buffer_init`（Z 比較用初期値）と `background_depth`（背景出力値）を独立指定 |
| 辺内外判定 | `FillRule::EdgeEpsilon` | `FillRule::TopLeft`（Top-Left Fill Rule：共有辺での二重描画・隙間ゼロ） |
| クリップ `w` 判定 | `ClipWMode::Positive`（$c_w > 0$） | `ClipWMode::Negative`（$c_w < 0$）、`ClipWMode::MatrixSign`（射影行列成分 `m[11]` の符号に応じた $c_w \cdot m_{11} < 0$ 判定と近平面 $c_z - m_{11} c_w \ge 0$） |
| 幾何・逆伝播評価 | `GeometryMode::ScreenBarycentric` | `GeometryMode::RayPlane`（$\text{inv}(\text{MVP})$ 光線と 3D 三角形平面の交点に基づく評価・逆伝播） |

### Reverse-Z・Y-down・Top-Left・光線平面交点方式の組み合わせ例

一般的な画像座標系（`y = 0` が画像上端）、Reverse-Z（$z$ が大きい方が手前）、`w < 0` 前方射影（例：`m[11] > 0` でカメラ前方の $c_w$ が負となる射影行列）、Top-Left Fill Rule、光線平面交点ベース微分を組み合わせる場合は以下のように `RasterizeOptions` を設定します。

- `y_direction = YDirection::Down`
- `depth_compare = DepthCompare::Greater`
- `clip_w_mode = ClipWMode::MatrixSign`
- `fill_rule = FillRule::TopLeft`（`edge_epsilon = 0.0f`）
- `geometry_mode = GeometryMode::RayPlane`
- `sample_offset_x = 0.5f, sample_offset_y = 0.5f`（必要に応じて `0.0f`）
- `z_buffer_init = -1.0f`（任意）および `background_depth = 0.0f`（任意）

## 複数カメラ・タイル配置（`Viewport`）

`rasterize` / `interpolate` / `antialias` / `*_backward` および GPU 常駐 `*_gpu` / `d3d12::Optimizer::set_scene` には、`std::span<const Mat4> mvps` と互いに重ならない矩形列 `std::span<const Viewport> viewports` を受け取るオーバーロードが用意されています。

- 各カメラ `cam` はキャンバス内の `Viewport{x, y, width, height}` にのみ描画・評価されます（境界をはみ出す投影や他タイルへの滲みは発生しません）。
- 逆伝播（`rasterize_backward`, `interpolate_backward`, `antialias_backward`）では、全カメラからの勾配が同一の頂点バッファ `dL_d_positions`・属性バッファ `dL_d_vtx_attr` へ加算（`+=`）合算されます。
- `dL_d_clip_w` のみカメラごとに長さが `num_cameras * num_vertices`（カメラ `cam` が `[cam * V .. (cam + 1) * V)`）となります。
- Python / `barygrad.torch` では `mvp` に `(N, 4, 4)` 配列と `viewports=[Viewport(...), ...]` をそのまま渡せます。

## シルエット勾配（`AntialiasMode::EdgeGradPassthrough`）

`antialias` / `antialias_backward` に `AntialiasMode` を指定できます。

- `AntialiasMode::AnalyticalBlend`（既定）: 順伝播で境界画素を解析ブレンドし、逆伝播で境界と画像の両方に勾配を流します。
- `AntialiasMode::EdgeGradPassthrough`: 順伝播は入力画像（例：`extract_silhouette` / `barygrad.torch.silhouette` による正確な `0.0f / 1.0f` マスク）を変更せずそのまま通し、逆伝播では隣接画素 `tri_id` が異なるシルエット境界のみについてオーバーハング勾配および 2 三角形交差辺勾配を頂点座標へ流します（同じ `0/1` 値を持つ内部共有辺では勾配 `0`）。

## 三角形の巻き方向とカリング

三角形の 3 頂点のスクリーン空間座標を $(x_0, y_0), (x_1, y_1), (x_2, y_2)$ とするとき、符号付き倍面積 $2A$ を次式で定義します。

$$
2A = (x_0 - x_1)(y_2 - y_1) - (y_0 - y_1)(x_2 - x_1)
$$

この定義では、Y-up スクリーン空間上で次のように対応します。

| 巻き方向 | $2A$ の符号 | 判定 |
|---|---|---|
| 反時計回り（CCW） | $2A < 0$ | 表面（Front-facing） |
| 時計回り（CW） | $2A > 0$ | 裏面（Back-facing） |
| 退化三角形 | $\|2A\| \le \varepsilon$ | 棄却 |

`RasterizeOptions::cull_mode` による棄却条件は次のとおりです。

- `CullMode::None`：表裏ともに描画（退化三角形のみ棄却）
- `CullMode::Back`：$2A > 0$ の裏面を棄却し、CCW のみ描画
- `CullMode::Front`：$2A < 0$ の表面を棄却し、CW のみ描画

## 重心座標と `GeometryPixel` レイアウト

各ピクセル中心 $\mathbf{q} = (p_x + 0.5, p_y + 0.5)$ における重心座標 $(w_0, u, v)$ は $w_0 = 1 - u - v$ を満たし、頂点属性 $A_0, A_1, A_2$ の線形補間（または透視補正補間）は次式で表されます。

$$
A = (1 - u - v) A_0 + u A_1 + v A_2
$$

`GeometryBuffer` の 1 ピクセルを表す `GeometryPixel` は **16 バイト固定長（4-byte 境界整列）** です。

| オフセット | 型 | フィールド | 意味 |
|---:|---|---|---|
| `0` | `float` | `u` | 頂点 1 の重心重み（背景ピクセルでは `0.0f`） |
| `4` | `float` | `v` | 頂点 2 の重心重み（背景ピクセルでは `0.0f`） |
| `8` | `float` | `depth` | 補間された深度値（`RasterizeOptions::depth_mapping` 適用後：`Ndc` 時は $\text{ndc}_z$、`ZeroToOne` 時は $(\text{ndc}_z + 1)/2$、背景ピクセルでは `RasterizeOptions::effective_background_depth()`） |
| `12` | `uint32_t` | `tri_id` | **1 始まりの三角形 ID**（`0` は背景、`1..T` はメッシュの `tri_id - 1` 番目の三角形） |

`GeometryBuffer` のピクセル配列は行優先で `index = py * width + px` に格納されます。

## 画像・属性・テクスチャのメモリレイアウト

### 頂点バッファ（`MeshView`）

- `positions`：長さ `3 * num_vertices` の `std::span<const float>`。頂点 `i` の座標は `[3*i + 0, 3*i + 1, 3*i + 2]`（Interleaved XYZ）。
- `indices`：長さ `3 * num_triangles` の `std::span<const uint32_t>`。三角形 `t` の 3 頂点インデックスは `[3*t + 0, 3*t + 1, 3*t + 2]`。

### 頂点属性（`VertexAttrView`）

- `data`：長さ `num_vertices * channels` の `std::span<const float>`。
- 頂点 `i` のチャネル `c` は `data[i * channels + c]`。

### 出力画像バッファ（`ImageBuffer`）

- `data`：長さ `height * width * channels` の `std::vector<float>`。
- ピクセル `(px, py)` のチャネル `c` は `data[(py * width + px) * channels + c]`（HWC 順）。

### テクスチャ（`TextureView`）とテクセル中心

- `data`：長さ `height * width * channels` の `std::span<const float>`（HWC 順）。
- テクセル `(tx, ty)` の中心 UV 座標は次の位置に対応します。

$$
u = \frac{t_x + 0.5}{W_{\text{tex}}}, \qquad v = \frac{t_y + 0.5}{H_{\text{tex}}}
$$

したがって、サンプリング時の連続テクセル座標は $x_f = u \cdot W_{\text{tex}} - 0.5$、$y_f = v \cdot H_{\text{tex}} - 0.5$ として評価されます。範囲外 UV の扱いは `TextureOptions::boundary_mode`（`Clamp` / `Wrap` / `Zero`）で制御します。

## 勾配バッファの蓄積規約

すべての逆伝播 API（`rasterize_backward`、`interpolate_backward`、`antialias_backward`、`texture_backward`）は、出力先の勾配スパンに対して **加算（accumulate: `+=`）** を行います。

- 最適化ループの各イテレーション開始時に、呼び出し側で勾配バッファをゼロ初期化（`std::fill(grad.begin(), grad.end(), 0.0f)`）してください。
- 複数の損失項（例：RGB 損失 + 深度損失 + テクスチャ正則化）を合算したい場合、同じ勾配バッファへ連続して逆伝播を呼び出すだけで自然に総和が得られます。
