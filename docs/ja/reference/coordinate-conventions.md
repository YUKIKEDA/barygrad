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

解像度 $W \times H$ のスクリーン空間座標 $(s_x, s_y)$ への写像は次のとおりです。

$$
s_x = (\text{ndc}_x \cdot 0.5 + 0.5) \cdot W, \qquad
s_y = (\text{ndc}_y \cdot 0.5 + 0.5) \cdot H
$$

| 項目 | 規約 |
|---|---|
| ピクセル `(px, py)` の中心座標 | `(px + 0.5, py + 0.5)` |
| Y 軸の向き | **Y-up**（`py = 0` が画像下端、`py = H - 1` が画像上端） |
| 深度比較 | 小さい `ndc_z` が手前（Z-buffer の最小値テスト） |
| 近平面クリッピング | `RasterizeOptions::clip_near_plane = true` の場合、$c_w \le 0$ の頂点を含む三角形を棄却 |

```{tip}
一般的な画像ファイル（PNG/PPM など）は Y-down（行 0 が上端）で格納されます。可視化のために画像を書き出す際は、行インデックスを `H - 1 - py` として上下反転するか、カメラの射影行列側で Y 符号を調整してください。
```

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
| `8` | `float` | `depth` | 補間された深度値 $\text{ndc}_z$（背景ピクセルでは `RasterizeOptions::clear_depth`） |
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
