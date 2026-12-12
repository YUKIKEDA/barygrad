# 微分可能ラスタライズの数理

Barygrad のレンダリングパイプラインは、各ステージを解析的に微分可能な演算として分解し、逆伝播（Reverse-mode Automatic Differentiation）によって損失 $L$ の頂点座標・頂点属性・テクスチャに対する勾配を計算します。

## 全体パイプラインと勾配の流れ

順伝播（上段）と逆伝播（下段）のデータフローは次のとおりです。

```mermaid
flowchart LR
    subgraph FWD["順伝播 (Forward)"]
        direction LR
        V["頂点座標 V"] --> R["rasterize"]
        R --> G["GeometryBuffer<br/>(u, v, depth, tri_id)"]
        G --> I["interpolate"]
        A["頂点属性 A"] --> I
        I --> U["補間画像 / UV"]
        U --> T["texture"]
        TX["Texture"] --> T
        T --> C["シェーディング画像"]
        C --> AA["antialias"]
        G --> AA
        AA --> OUT["最終画像 + 深度"]
    end

    subgraph BWD["逆伝播 (Backward)"]
        direction RL
        DL["損失勾配 dL/dI, dL/dDepth"] --> AAB["antialias_backward"]
        AAB -->|"dL/dC"| TB["texture_backward"]
        TB -->|"dL/dTex"| DTX["dL/dTexture"]
        TB -->|"dL/dUV"| IB["interpolate_backward"]
        IB -->|"dL/dA"| DA["dL/d頂点属性"]
        IB -->|"dL/du, dL/dv"| RB["rasterize_backward"]
        AAB -->|"dL/dV (シルエット)"| DV["dL/d頂点座標"]
        DL -->|"dL/dDepth"| RB
        RB -->|"dL/dV (内部)"| DV
    end
```

可視三角形の**内部**では重心座標 $(u, v)$ と深度 $z$ が頂点位置に対して滑らかに変化するため、`rasterize_backward` が内部勾配を計算します。一方、三角形の**境界（シルエット）** では可視性の不連続なジャンプが生じるため、`antialias_backward` が境界横断ピクセルを通じた位置勾配を補完します。

---

## 1. ラスタライズと重心座標の微分

### 順伝播：クリップ空間からスクリーン空間・重心座標へ

三角形の 3 頂点 $\mathbf{p}_i \in \mathbb{R}^3$（$i \in \{0, 1, 2\}$）にモデル・ビュー・プロジェクション行列 $M \in \mathbb{R}^{4 \times 4}$ を掛け、クリップ座標 $\mathbf{c}_i = (c_{ix}, c_{iy}, c_{iz}, c_{iw})^\top = M [\mathbf{p}_i^\top, 1]^\top$ を得ます。

透視除算後の NDC とスクリーン座標（解像度 $W \times H$）は次式です。

$$
x_i = \left(\frac{c_{ix}}{c_{iw}} \cdot 0.5 + 0.5\right) W, \qquad
y_i = \left(\frac{c_{iy}}{c_{iw}} \cdot 0.5 + 0.5\right) H, \qquad
z_i = \frac{c_{iz}}{c_{iw}}
$$

ピクセル中心 $\mathbf{q} = (q_x, q_y) = (p_x + 0.5, p_y + 0.5)$ に対し、符号付き倍面積 $D = 2A$ と各重心座標 $(w_0, u, v)$ は次式で計算されます。

$$
\begin{aligned}
D &= (x_0 - x_1)(y_2 - y_1) - (y_0 - y_1)(x_2 - x_1) \\
u &= \frac{(q_x - x_0)(y_2 - y_0) - (q_y - y_0)(x_2 - x_0)}{D} \\
v &= \frac{(x_1 - x_0)(q_y - y_0) - (y_1 - y_0)(q_x - x_0)}{D} \\
w_0 &= 1 - u - v
\end{aligned}
$$

ここで $u$ が頂点 1 の重み、$v$ が頂点 2 の重み、$w_0$ が頂点 0 の重みです。補間深度は $z = w_0 z_0 + u z_1 + v z_2$ となります。

### 逆伝播：`dL/du`, `dL/dv`, `dL/dz` からスクリーン座標勾配へ

ピクセル中心 $\mathbf{q}$ は固定であり、重心座標は恒等式

$$
w_0 x_0 + u x_1 + v x_2 = q_x, \qquad
w_0 y_0 + u y_1 + v y_2 = q_y
$$

を常に満たします。これを頂点座標 $(x_k, y_k)$ について全微分すると、

$$
\begin{pmatrix} x_1 - x_0 & x_2 - x_0 \\ y_1 - y_0 & y_2 - y_0 \end{pmatrix}
\begin{pmatrix} du \\ dv \end{pmatrix}
= - w_k \begin{pmatrix} dx_k \\ dy_k \end{pmatrix}
\quad (w_1 = u,\ w_2 = v)
$$

が得られます。左辺の $2 \times 2$ 行列 $J$ の行列式は $-D$ であるため、逆行列 $J^{-1}$ を用いると、上流の重心勾配 $\mathbf{g}_{uv} = \left(\frac{\partial L}{\partial u}, \frac{\partial L}{\partial v}\right)^\top$ に対して

$$
\begin{pmatrix} g_x \\ g_y \end{pmatrix}
= -(J^\top)^{-1} \begin{pmatrix} \partial L / \partial u \\ \partial L / \partial v \end{pmatrix}
$$

と定義すれば、各頂点 $k \in \{0, 1, 2\}$ へのスクリーン座標勾配は驚くほど簡潔な式になります。

$$
\frac{\partial L}{\partial x_k} = w_k \, g_x, \qquad
\frac{\partial L}{\partial y_k} = w_k \, g_y
$$

### 深度勾配 `dL/d_depth` の寄与

損失が深度 $z = w_0 z_0 + u z_1 + v z_2$ にも依存する場合、$\frac{\partial L}{\partial z}$ は 2 つの経路で伝播します。

1. **各頂点の NDC 深度 $z_k$ への直接経路**：

$$
\frac{\partial L}{\partial z_k} = w_k \frac{\partial L}{\partial z}
$$

2. **重心座標 $(u, v)$ を経由する間接経路**：$z = z_0 + u(z_1 - z_0) + v(z_2 - z_0)$ より、

$$
\frac{\partial L}{\partial u} \mathrel{+}= \frac{\partial L}{\partial z} (z_1 - z_0), \qquad
\frac{\partial L}{\partial v} \mathrel{+}= \frac{\partial L}{\partial z} (z_2 - z_0)
$$

この間接項を `dL/du`, `dL/dv` に加算してから上のスクリーン座標勾配 $(g_x, g_y)$ を評価することで、斜めに傾いた面の横方向シフトに伴う深度変化も厳密に微分されます。

### 透視除算・MVP 行列の逆伝播

スクリーン座標勾配 $\left(\frac{\partial L}{\partial x_k}, \frac{\partial L}{\partial y_k}, \frac{\partial L}{\partial z_k}\right)$ からクリップ座標勾配へは、透視除算の商の微分法則を適用します。

$$
\begin{aligned}
\frac{\partial L}{\partial c_{kx}} &= \frac{0.5 W}{c_{kw}} \frac{\partial L}{\partial x_k}, \qquad
\frac{\partial L}{\partial c_{ky}} = \frac{0.5 H}{c_{kw}} \frac{\partial L}{\partial y_k}, \qquad
\frac{\partial L}{\partial c_{kz}} = \frac{1}{c_{kw}} \frac{\partial L}{\partial z_k} \\
\frac{\partial L}{\partial c_{kw}} &= -\frac{1}{c_{kw}} \left(
  c_{kx} \frac{\partial L}{\partial c_{kx}}
  + c_{ky} \frac{\partial L}{\partial c_{ky}}
  + c_{kz} \frac{\partial L}{\partial c_{kz}}
\right)
\end{aligned}
$$

最後に $\mathbf{c}_k = M [\mathbf{p}_k^\top, 1]^\top$ の転置積によって、3D 頂点座標 $\mathbf{p}_k$ の勾配を得ます。

$$
\frac{\partial L}{\partial \mathbf{p}_k} = M_{0:3, 0:2}^\top \frac{\partial L}{\partial \mathbf{c}_k}
$$

---

## 2. 透視補正補間（Perspective-Correct Interpolation）

スクリーン空間でそのまま $(w_0, u, v)$ を使って属性を線形補間すると、透視投影下ではテクスチャや法線に歪みが生じます。Barygrad の `interpolate` は既定で透視補正補間（`perspective_correct = true`）を行います。

### 順伝播

各頂点のクリップ座標 $w$ 成分の逆数 $r_k = 1 / c_{kw}$ を用いて、補正後の重み $\tilde{w}_k$ を定義します。

$$
S = w_0 r_0 + u r_1 + v r_2, \qquad
\tilde{w}_0 = \frac{w_0 r_0}{S}, \quad
\tilde{w}_1 = \frac{u r_1}{S}, \quad
\tilde{w}_2 = \frac{v r_2}{S}
$$

チャネル $c$ の補間値は次式です。

$$
I_c = \tilde{w}_0 A_{0c} + \tilde{w}_1 A_{1c} + \tilde{w}_2 A_{2c}
$$

### 逆伝播

上流勾配 $g_c = \frac{\partial L}{\partial I_c}$ に対する頂点属性勾配は $\tilde{w}_k$ を掛けて加算します。

$$
\frac{\partial L}{\partial A_{kc}} \mathrel{+}= \tilde{w}_k \, g_c
$$

重心座標 $(u, v)$ に対する勾配は、商の微分より次式となります。

$$
\begin{aligned}
\frac{\partial L}{\partial u} &= \frac{1}{S} \sum_c g_c \left[ r_1 (A_{1c} - I_c) - r_0 (A_{0c} - I_c) \right] \\
\frac{\partial L}{\partial v} &= \frac{1}{S} \sum_c g_c \left[ r_2 (A_{2c} - I_c) - r_0 (A_{0c} - I_c) \right]
\end{aligned}
$$

ここで $A_{kc} - I_c$ の形になるため、定数属性（$A_0 = A_1 = A_2$）の場合は $\frac{\partial L}{\partial u} = \frac{\partial L}{\partial v} = 0$ が自動的に成り立ちます。

---

## 3. バイリニアテクスチャサンプリングの微分

UV 座標 $(u, v)$ から連続テクセル座標 $x_f = u W_{\text{tex}} - 0.5$、$y_f = v H_{\text{tex}} - 0.5$ を求め、整数部 $(x_0, y_0) = (\lfloor x_f \rfloor, \lfloor y_f \rfloor)$ と小数部 $\alpha = x_f - x_0, \beta = y_f - y_0 \in [0, 1)$ を用いて 4 近傍テクセルを線形補間します。

$$
T(u, v) = (1-\alpha)(1-\beta) T_{00} + \alpha(1-\beta) T_{10} + (1-\alpha)\beta T_{01} + \alpha\beta T_{11}
$$

逆伝播では、上流勾配 $\mathbf{g} = \frac{\partial L}{\partial T}$ を 4 テクセルに重み分配すると同時に、UV 座標に対する勾配を計算します。

$$
\begin{aligned}
\frac{\partial L}{\partial u} &= W_{\text{tex}} \, \mathbf{g} \cdot \left[ (1-\beta)(T_{10} - T_{00}) + \beta(T_{11} - T_{01}) \right] \\
\frac{\partial L}{\partial v} &= H_{\text{tex}} \, \mathbf{g} \cdot \left[ (1-\alpha)(T_{01} - T_{00}) + \alpha(T_{11} - T_{10}) \right]
\end{aligned}
$$

`FilterMode::Nearest` の場合はテクセル勾配のみ最近傍へ蓄積し、UV 勾配は 0 となります。

---

## 4. シルエットアンチエイリアスの微分

ラスタライズだけでは、三角形の輪郭（シルエットエッジ）を頂点がわずかに横切ったときにピクセルの可視性が 0 から 1 へ不連続に跳ぶため、境界ピクセルから頂点位置への勾配が得られません。

`antialias` は隣接ピクセル間で `tri_id` が異なるペアを検出し、前景側の三角形エッジが 2 ピクセル中心を結ぶ線分と交差する位置 $t \in [0, 1]$ を解析的に求めます。交差位置 $t$ に応じて被覆率ブレンド係数 $\alpha(t) = \text{clamp}(0.5 - t, 0, 0.5)$ を計算し、背景側ピクセルの色 $I_{\text{bg}}$ を前景側ピクセルの色 $I_{\text{fg}}$ 方向へ混合します。

$$
I_{\text{out}} = (1 - \alpha) I_{\text{bg}} + \alpha I_{\text{fg}}
$$

逆伝播（`antialias_backward`）では、

1. **色勾配の分配**：$\frac{\partial L}{\partial I_{\text{bg}}} \mathrel{+}= (1-\alpha)\mathbf{g}$、$\frac{\partial L}{\partial I_{\text{fg}}} \mathrel{+}= \alpha \mathbf{g}$
2. **エッジ端点への位置勾配**：$\frac{\partial L}{\partial \alpha} = \mathbf{g} \cdot (I_{\text{fg}} - I_{\text{bg}})$ から交点パラメータ $t$ の微分 $\frac{\partial t}{\partial \mathbf{x}_a}, \frac{\partial t}{\partial \mathbf{x}_b}$ を連鎖させ、シルエットエッジを構成する 2 頂点のクリップ座標・3D 頂点座標へ直接勾配を伝播させます。

これにより、テクスチャや色が均一なシルエットのみの最適化問題（形状フィッティング）であっても、頂点が目標輪郭へ向かって滑らかに収束します。

---

## 5. 数値微分による検証

Barygrad のテストスイートでは、すべての逆伝播オペレータについて中心差分（Finite Difference）

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + h) - L(\theta - h)}{2h}
$$

との一致を自動検証しています。CPU バックエンドと Direct3D 12 バックエンドの双方で同一の解析式を実装しているため、環境を問わず一貫した勾配が得られます。
