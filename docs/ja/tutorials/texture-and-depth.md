# テクスチャ最適化とマルチチャンネル属性の活用

このチュートリアルでは、メッシュのジオメトリを固定したまま、頂点 UV を補間して 2D テクスチャをサンプリングし、テクセル値（アルベドマップ等）を逆伝播で最適化する手順を説明します。

## 1. テクスチャパイプラインの構造

Barygrad では `interpolate` が任意チャンネル数 `C` に対応しているため、`C = 2` として UV 座標画像を生成し、それをそのまま `texture` へ渡します。

```{mermaid}
flowchart LR
    G["GeometryBuffer"] --> I["interpolate (C=2)"]
    UV["Vertex UV (N x 2)"] --> I
    I --> UVI["uv_image (H x W x 2)"]
    UVI --> T["texture (Bilinear)"]
    TEX["TextureView (TH x TW x C)"] --> T
    G --> T
    T --> IMG["ImageBuffer (H x W x C)"]
```

逆伝播時は `texture_backward` が以下 2 つの勾配を同時に計算します。

- `dL_d_tex`: テクスチャの各テクセルに対する勾配（テクスチャ画像を最適化する場合に使用）
- `dL_d_uv_image`: ピクセルごとの UV 座標に対する勾配（頂点 UV や頂点座標まで最適化したい場合に `interpolate_backward` へ接続）

## 2. テクセル最適化の実装例

```cpp
#include <barygrad/barygrad.hpp>

#include <algorithm>
#include <vector>

int optimize_texture_example(
    const barygrad::MeshView& mesh,
    const barygrad::Mat4& mvp,
    barygrad::VertexAttrView vtx_uv, // num_channels == 2
    const barygrad::ImageBuffer& target_rgb)
{
    using namespace barygrad;

    const Resolution res = target_rgb.resolution;
    constexpr Resolution tex_res{32, 32};
    constexpr int C = 3;

    // ジオメトリが固定なら rasterize と UV 補間はループの外で 1 回だけ実行できる
    GeometryBuffer geom;
    ImageBuffer uv_img;
    if (auto r = cpu::rasterize(mesh, mvp, res, geom); !r) return 1;
    if (auto r = cpu::interpolate(mesh, mvp, geom, vtx_uv, uv_img); !r) return 1;

    // 最適化する 32x32 RGB テクスチャ（初期値 0.5 グレー）
    std::vector<float> tex_data(tex_res.num_pixels() * C, 0.5f);
    std::vector<float> dL_d_tex(tex_data.size(), 0.0f);
    std::vector<float> dL_d_img(res.num_pixels() * C, 0.0f);

    const TextureOptions tex_opts{
        .filter_mode = TextureFilterMode::Bilinear,
        .boundary_mode = TextureBoundaryMode::Clamp,
        .background_value = 0.0f,
    };

    Adam adam(tex_data.size(), AdamOptions{.lr = 0.05f});
    ImageBuffer rendered;

    for (int iter = 0; iter < 50; ++iter)
    {
        TextureView tv{tex_data, tex_res, C};
        if (auto r = cpu::texture(tv, uv_img, geom, rendered, tex_opts); !r)
            return 1;

        const float inv_n = 1.0f / static_cast<float>(rendered.data.size());
        for (std::size_t i = 0; i < rendered.data.size(); ++i)
            dL_d_img[i] = 2.0f * (rendered.data[i] - target_rgb.data[i]) * inv_n;

        std::fill(dL_d_tex.begin(), dL_d_tex.end(), 0.0f);
        TextureGradView g_tex{dL_d_tex, tex_res, C};

        // UV 自体は固定なので dL_d_uv_image には空スパンを渡す
        if (auto r = cpu::texture_backward(tv, uv_img, geom, dL_d_img, g_tex, {}, tex_opts); !r)
            return 1;

        if (auto r = adam.step(tex_data, dL_d_tex); !r)
            return 1;
    }
    return 0;
}
```

## 3. フィルタモードと境界モードの選択

| 設定 | 動作 | UV 勾配 (`dL_d_uv_image`) |
| --- | --- | --- |
| `TextureFilterMode::Bilinear` | 周囲 4 テクセルを線形補間 | あり（滑らかな解析勾配） |
| `TextureFilterMode::Nearest` | 最近傍 1 テクセルを取得 | 常に 0（テクセル勾配のみ伝播） |
| `TextureBoundaryMode::Clamp` | 範囲外を `[0, W-1]` / `[0, H-1]` へクランプ | 境界外では 0 |
| `TextureBoundaryMode::Wrap` | `[0, 1)` へ周期的に折り返し（タイルテクスチャ向け） | 連続に伝播 |
| `TextureBoundaryMode::Zero` | 範囲外テクセルを 0 として扱う | 境界付近で 0 との差分から伝播 |

頂点位置や UV 座標まで同時に最適化したい場合は、`texture_backward` の `dL_d_uv_image` に `res.num_pixels() * 2` 要素のバッファを渡し、その結果を `interpolate_backward` の `dL_d_image` 引数へそのまま接続してください。
