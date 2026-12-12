# Direct3D 12 バックエンドと GPU オプティマイザ

Windows 環境で `BARYGRAD_ENABLE_D3D12=ON` としてビルドすると、`BARYGRAD_HAS_D3D12` マクロが定義され、`barygrad::d3d12` 名前空間が利用可能になります。

## 1. コンテキストの初期化と WARP フォールバック

```cpp
#include <barygrad/barygrad.hpp>
#include <iostream>

int main()
{
    auto ctx_res = barygrad::d3d12::Context::create();
    if (!ctx_res)
    {
        std::cerr << "D3D12 init failed: " << ctx_res.error().message << '\n';
        return 1;
    }
    auto& ctx = *ctx_res;
    // ctx は再利用可能（全 17 本のコンピュート PSO と ScratchPool を内部にキャッシュ済み）
}
```

`Context::create()` は次の優先順位でアダプタを選択します。

1. `BARYGRAD_D3D12_WARP` が未設定（または `0`）の場合: Shader Model 6.6 をサポートする高性能ハードウェア GPU。
2. 対応ハードウェア GPU が見つからない場合、または `BARYGRAD_D3D12_WARP=1` / `true` が設定されている場合: **Microsoft WARP** ソフトウェアアダプタ。

CI ランナーやリモートデスクトップ等のヘッドレス環境では、`BARYGRAD_D3D12_WARP=1` を指定することでハードウェア GPU なしでも D3D12 パス全体をテストできます。

## 2. 単体オペレータの呼び出し

`barygrad::d3d12` の各関数は、先頭引数に `Context&` を取る点を除いて `barygrad::cpu` と同一のシグネチャです。

```cpp
GeometryBuffer geom;
ImageBuffer img, aa;

if (auto r = d3d12::rasterize(ctx, mesh, mvp, res, geom); !r) return 1;
if (auto r = d3d12::interpolate(ctx, mesh, mvp, geom, vtx_colors, img); !r) return 1;
if (auto r = d3d12::antialias(ctx, mesh, mvp, geom, img, aa); !r) return 1;
```

ただし単体オペレータは呼び出しごとにホストメモリ ↔ GPU 間の転送と同期を行うため、反復最適化ループには次の `d3d12::Optimizer` を使用してください。

## 3. GPU 完結型オプティマイザ（`d3d12::Optimizer`）

`d3d12::Optimizer` は、指定イテレーション数分の全パスを **単一の D3D12 コマンドリスト** に記録し、イテレーション間の PCIe リードバックやフェンス待ちを一切挟まずに実行します。

`depth_weight == 0`（RGB/属性 MSE 最適化）時は、以下 **6 ディスパッチ（理論最小 3 フルスクリーンパス）** の融合高速経路で実行されます（`depth_weight > 0` 時は深度損失対応の 9 ディスパッチ経路へ自動切替されます）。

1. `project_vertices`（全頂点を L2 常駐 `ProjectedVertex` キャッシュへ 1 回投影）
2. `rasterize_depth_id_proj`（Pass 1: 投影キャッシュ参照 64-bit `InterlockedMin`）
3. `rasterize_geom_interp`（Pass 2: 重心・深度算出＋透視補正補間＋占有深度スロット自己クリア）
4. `antialias_loss_fwd`（10×10 `groupshared` ギャザー AA＋MSE 損失・勾配の融合実行）
5. `antialias_interp_raster_bwd`（AA・補間・ラスタライズ逆伝播の単一融合＋MVP 乗算前 Wave 集約）
6. `vertex_update`（バイアス補正付き Adam による頂点更新＋勾配ゼロクリア）

```cpp
auto opt_res = barygrad::d3d12::Optimizer::create(ctx, {128, 128}, /*attr_channels=*/3);
if (!opt_res) return 1;
auto& opt = *opt_res;

opt.set_adam_options(barygrad::AdamOptions{
    .lr = 0.02f,
    .beta1 = 0.9f,
    .beta2 = 0.999f,
    .eps = 1e-8f,
});

if (auto r = opt.set_scene(mesh, vtx_colors, mvp); !r) return 1;
if (auto r = opt.set_target_image(target_rgb); !r) return 1;
if (auto r = opt.set_target_depth(target_depth, /*depth_weight=*/0.5f); !r) return 1;

// 100 イテレーションを単一コマンドリストで実行（ステップカウンタは run() をまたいで維持される）
auto loss = opt.run(/*num_iterations=*/100);
if (!loss) return 1;

std::vector<float> optimized_pos(mesh.positions.size());
if (auto r = opt.read_positions(optimized_pos); !r) return 1;
```

学習率を途中で減衰させたい場合は、`opt.run(50, 0.02f)` のあとに `opt.run(50, 0.005f)` のように呼び出せます。Adam の 1 次・2 次モーメントとステップカウンタは維持されます。最初からやり直す場合は `opt.reset_state()` を呼び出してください。

## 4. GPU タイムスタンプによるパス別プロファイリング

`opt.profile(num_iterations, learning_rate)` を呼び出すと、D3D12 の `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` を用いて各コンピュートパスの実 GPU 実行時間（ms）を取得できます（通常の `opt.run()` には計測オーバーヘッドが一切入りません）。

```cpp
auto timings = opt.profile(/*num_iterations=*/10, /*learning_rate=*/1e-4f);
if (timings)
{
    for (const auto& t : *timings)
        std::cout << t.name << ": " << t.gpu_ms << " ms\n";
}
```

CLI から手軽に CPU / D3D12 のパス別内訳を確認する場合は `just profile`（または `barygrad_bench --profile`）を実行してください。
