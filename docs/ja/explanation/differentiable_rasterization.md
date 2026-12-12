# 微分可能ラスタライズの数学と勾配伝播

## 1. スクリーン空間重心座標の微分 (`rasterize_backward`)

三角形の 3 頂点のスクリーン座標を $\mathbf{p}_0, \mathbf{p}_1, \mathbf{p}_2$、ピクセル中心を $\mathbf{p} = (x + 0.5, y + 0.5)$ とします。  
重心座標 $(b_0, u, v)$（ただし $b_0 = 1 - u - v$）は、面積の 2 倍 $D = (\mathbf{p}_1 - \mathbf{p}_0) \times (\mathbf{p}_2 - \mathbf{p}_0)$ を用いて次式で定義されます。

$$u = \frac{(\mathbf{p} - \mathbf{p}_0) \times (\mathbf{p}_2 - \mathbf{p}_0)}{D}, \qquad v = \frac{(\mathbf{p}_1 - \mathbf{p}_0) \times (\mathbf{p} - \mathbf{p}_0)}{D}$$

$(u, v)$ を各頂点のスクリーン座標 $\mathbf{p}_k$ で偏微分すると、$\frac{\partial L}{\partial \mathbf{p}_k}$ が解析的に求まり、さらに透視除算 $x_{\text{ndc}} = c_x / c_w$ と MVP 行列の転置を通じて 3D 頂点位置 $\mathbf{v}_k$ への勾配が得られます。

## 2. 深度微分 (`dL_d_depth`)

ピクセル深度はスクリーン空間の重心座標 $(b_0, u, v)$ による NDC 深度 $z_k = c_{z,k} / c_{w,k}$ の線形補間

$$z = b_0 z_0 + u z_1 + v z_2$$

で計算されます。したがって `dL_d_depth` が与えられたとき、

1. 重心座標経由の項: $\Delta\frac{\partial L}{\partial u} = g_z (z_1 - z_0)$、$\Delta\frac{\partial L}{\partial v} = g_z (z_2 - z_0)$
2. 頂点深度直接の項: $\frac{\partial L}{\partial c_{z,k}} = g_z \frac{w_k^{\text{bary}}}{c_{w,k}}$、$\frac{\partial L}{\partial c_{w,k}} = -g_z \frac{w_k^{\text{bary}} c_{z,k}}{c_{w,k}^2}$

の両方を `rasterize_backward` 内で統合して `dL_d_positions` に加算します。

## 3. 透視補正補間 (`interpolate` / `interpolate_backward`)

頂点属性 $A_k$ はクリップ空間の $w_k$ を用いて透視補正補間されます。

$$A = \frac{b_0 A_0 / w_0 + u A_1 / w_1 + v A_2 / w_2}{b_0 / w_0 + u / w_1 + v / w_2}$$

`interpolate_backward` は $A_k$ への勾配に加えて、分子・分母双方を通じた $(u, v)$ への勾配 `dL_d_uv` と、$w_k$ 経由の勾配 `dL_d_clip_w` を厳密に伝播します。

## 4. シルエットアンチエイリアス (`antialias` / `antialias_backward`)

ラスタライズは三角形境界で不連続であるため、内部ピクセルのみからはシルエット位置の勾配が得られません。  
`antialias` は隣接ピクセル間で `tri_id` が異なるペアからシルエットエッジを特定し、エッジ交点位置 $t \in [0, 1]$ に応じてカバレッジ $\alpha$ で色をブレンドします。`antialias_backward` は $\frac{\partial \alpha}{\partial t} \frac{\partial t}{\partial \mathbf{p}_k}$ を通じてシルエット頂点へ直接勾配を流します。
