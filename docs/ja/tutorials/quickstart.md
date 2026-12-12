# 最初の微分可能レンダリングと頂点最適化

このチュートリアルでは、`barygrad::cpu` と `barygrad::Adam` を使って 1 枚の三角形をレンダリングし、ターゲット画像（RGB）およびターゲット深度との MSE 損失から頂点位置を最適化する最小のプログラムを組み立てます。

## このチュートリアルで学ぶこと

- `MeshView`・`VertexAttrView`・`GeometryBuffer`・`ImageBuffer` の役割とメモリレイアウト
- 順伝播パイプライン（`rasterize` → `interpolate` → `antialias`）のつなぎ方
- 逆伝播パイプライン（`antialias_backward` → `interpolate_backward` → `rasterize_backward`）における勾配バッファの受け渡し方
- `barygrad::Adam` による頂点座標の反復更新

## 1. パイプラインの全体像

微分可能レンダリングの 1 ステップは次の順序で進みます。

```{mermaid}
flowchart LR
    M["MeshView (positions, indices)"] --> R["rasterize"]
    R --> G["GeometryBuffer (u, v, depth, tri_id)"]
    G --> I["interpolate"]
    A["VertexAttrView (RGB)"] --> I
    I --> IMG["ImageBuffer (pre-AA)"]
    IMG --> AA["antialias"]
    G --> AA
    AA --> OUT["ImageBuffer (AA)"]
    OUT --> L["MSE Loss"]
    G --> L
```

逆伝播はこの矢印を逆にたどります。`antialias_backward` と `rasterize_backward` はどちらも頂点座標勾配 `dL_d_positions` に加算（accumulate）するため、1 ステップの開始時に `dL_d_positions` を 0 クリアしてから両方へ渡します。

## 2. 完全なコード

以下は、初期位置が少しずれた三角形をターゲット画像・深度へ一致させる完全な C++23 プログラムです（リポジトリの `examples/mesh_opt_cpu.cpp` と対応しています）。

```cpp
#include <barygrad/barygrad.hpp>

#include <algorithm>
#include <iostream>
#include <vector>

namespace
{
using namespace barygrad;

struct RenderResult
{
    GeometryBuffer geom;
    ImageBuffer img;
    ImageBuffer aa;
};

Result<RenderResult> render_forward(
    const MeshView& mesh,
    const Mat4& mvp,
    Resolution res,
    VertexAttrView colors)
{
    RenderResult out;
    if (auto r = cpu::rasterize(mesh, mvp, res, out.geom); !r)
        return std::unexpected(r.error());
    if (auto r = cpu::interpolate(mesh, mvp, out.geom, colors, out.img, 0.0f); !r)
        return std::unexpected(r.error());
    if (auto r = cpu::antialias(mesh, mvp, out.geom, out.img, out.aa); !r)
        return std::unexpected(r.error());
    return out;
}
} // namespace

int main()
{
    using namespace barygrad;

    constexpr Resolution res{64, 64};
    const Mat4 mvp = identity_mat4();
    const std::vector<uint32_t> indices = {0, 1, 2};
    const std::vector<float> colors = {
        1.0f, 0.2f, 0.2f,
        0.2f, 1.0f, 0.2f,
        0.2f, 0.2f, 1.0f,
    };
    const VertexAttrView attr{colors, 3};

    // 1. ターゲットとなる正解の三角形をレンダリング
    const std::vector<float> target_pos = {
        -0.55f, -0.50f, 0.20f,
         0.55f, -0.45f, 0.30f,
         0.05f,  0.60f, 0.25f,
    };
    auto target_res = render_forward(MeshView{target_pos, indices}, mvp, res, attr);
    if (!target_res)
    {
        std::cerr << target_res.error().message << '\n';
        return 1;
    }
    ScalarBuffer<float> target_depth;
    if (auto r = cpu::extract_depth(target_res->geom, target_depth); !r)
        return 1;

    // 2. 最適化対象の初期頂点（ターゲットからずらした状態）
    std::vector<float> pos = {
        -0.35f, -0.35f, 0.35f,
         0.40f, -0.30f, 0.45f,
         0.15f,  0.40f, 0.40f,
    };
    Adam adam(pos.size(), AdamOptions{.lr = 0.02f});

    const std::size_t n_pix = res.num_pixels();
    std::vector<float> dL_d_aa(n_pix * 3);
    std::vector<float> dL_d_img(n_pix * 3);
    std::vector<float> dL_d_uv(n_pix * 2);
    std::vector<float> dL_d_depth(n_pix);
    std::vector<float> dL_d_clip_w(3);
    std::vector<float> dL_d_pos(pos.size());

    constexpr float depth_weight = 0.5f;

    for (int iter = 0; iter < 60; ++iter)
    {
        const MeshView mesh{pos, indices};
        auto fwd = render_forward(mesh, mvp, res, attr);
        if (!fwd)
            return 1;

        // 3. RGB + 深度の MSE 損失とピクセル勾配を計算
        float rgb_loss = 0.0f;
        const float inv_rgb = 1.0f / static_cast<float>(dL_d_aa.size());
        for (std::size_t i = 0; i < dL_d_aa.size(); ++i)
        {
            const float diff = fwd->aa.data[i] - target_res->aa.data[i];
            rgb_loss += diff * diff * inv_rgb;
            dL_d_aa[i] = 2.0f * diff * inv_rgb;
        }

        float depth_loss = 0.0f;
        const float inv_pix = 1.0f / static_cast<float>(n_pix);
        for (std::size_t i = 0; i < n_pix; ++i)
        {
            if (fwd->geom.pixels[i].tri_id != 0 && target_res->geom.pixels[i].tri_id != 0)
            {
                const float diff = fwd->geom.pixels[i].depth - target_depth.data[i];
                depth_loss += diff * diff * inv_pix;
                dL_d_depth[i] = 2.0f * depth_weight * diff * inv_pix;
            }
            else
            {
                dL_d_depth[i] = 0.0f;
            }
        }

        // 4. 勾配バッファをゼロ初期化して逆伝播を実行
        std::fill(dL_d_img.begin(), dL_d_img.end(), 0.0f);
        std::fill(dL_d_uv.begin(), dL_d_uv.end(), 0.0f);
        std::fill(dL_d_clip_w.begin(), dL_d_clip_w.end(), 0.0f);
        std::fill(dL_d_pos.begin(), dL_d_pos.end(), 0.0f);

        if (auto r = cpu::antialias_backward(mesh, mvp, fwd->geom, fwd->img, dL_d_aa, dL_d_img, dL_d_pos); !r)
            return 1;
        if (auto r = cpu::interpolate_backward(mesh, mvp, fwd->geom, attr, dL_d_img, {}, dL_d_uv, dL_d_clip_w); !r)
            return 1;
        RasterizeBackwardInput r_in{dL_d_uv, dL_d_depth, dL_d_clip_w};
        if (auto r = cpu::rasterize_backward(mesh, mvp, fwd->geom, r_in, dL_d_pos); !r)
            return 1;

        // 5. Adam で頂点座標を 1 ステップ更新
        if (auto r = adam.step(pos, dL_d_pos); !r)
            return 1;

        if (iter == 0 || iter == 29 || iter == 59)
            std::cout << "iter=" << iter << " rgb_loss=" << rgb_loss << " depth_loss=" << depth_loss << '\n';
    }
    return 0;
}
```

## 3. ポイントの整理

1. **シルエット勾配の役割**: 三角形の輪郭（シルエット）が動くときの損失変化は `antialias_backward` が計算して `dL_d_pos` へ加算します。もし `antialias` を省くと、シルエット外のピクセルから位置勾配が得られず収束が大幅に遅くなります。
2. **深度勾配の合流**: `RasterizeBackwardInput` に `dL_d_depth` を渡すことで、深度誤差が重心座標経由の XY 方向とクリップ空間 Z/W 方向の双方に伝播し、奥行き（Z 座標）も同時に復元されます。
3. **不要な勾配出力の省略**: この例では頂点色 `colors` を固定しているため、`interpolate_backward` の `dL_d_vtx_attr` 引数に空の `{}` を渡して計算をスキップしています。

## 次のステップ

- 2D テクスチャのピクセル値と UV 座標を最適化する手順は {doc}`texture-and-depth` を参照してください。
- Windows 環境で GPU 上に反復ループ全体を載せる方法は {doc}`../how-to/d3d12-and-optimizer` を参照してください。
