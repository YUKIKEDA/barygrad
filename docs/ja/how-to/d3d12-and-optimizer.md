# Direct3D 12 バックエンドと GPU オプティマイザ

Windows 環境で `BARYGRAD_ENABLE_D3D12=ON` としてビルドすると、`barygrad::d3d12` 名前空間が利用可能になります。

## コンテキストの初期化

```cpp
#include <barygrad/barygrad.hpp>

auto ctx_res = barygrad::d3d12::Context::create();
if (!ctx_res)
{
    // ctx_res.error().message に HRESULT 付きの診断情報が入る
    return 1;
}
auto& ctx = *ctx_res;
```

Shader Model 6.6 対応のハードウェア GPU が見つからない場合、または環境変数 `BARYGRAD_D3D12_WARP=1` が設定されている場合は、自動的に Microsoft WARP ソフトウェアアダプタへフォールバックします。

## 単一コマンドリストによる反復最適化（Adam）

`barygrad::d3d12::Optimizer` は、指定イテレーション数分の順伝播・MSE 損失計算・逆伝播・頂点更新を 1 つのコマンドリストにまとめて GPU へ投入します。バイアス補正付き Adam により、シルエット勾配と内部勾配のスケール差を吸収しながら安定して収束します。

```cpp
auto opt_res = barygrad::d3d12::Optimizer::create(ctx, {128, 128}, 3);
auto& opt = *opt_res;

opt.set_adam_options(barygrad::AdamOptions{0.02f});
opt.set_scene(mesh, vtx_colors, mvp);
opt.set_target_image(target_rgb);
opt.set_target_depth(target_depth, /*depth_weight=*/0.5f);

auto final_loss = opt.run(/*num_iterations=*/100, /*learning_rate=*/0.02f);
opt.read_positions(updated_positions);
```
