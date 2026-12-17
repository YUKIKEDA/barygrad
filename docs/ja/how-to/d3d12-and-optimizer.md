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

1. `BARYGRAD_D3D12_WARP` が未設定（または `0`）の場合: Shader Model 6.6 に加え、必須の任意機能（`WaveOps`・`Int64ShaderOps`・Root Signature 1.1）をすべて満たす高性能ハードウェア GPU（`AdapterInfo::supports_barygrad == true`）。
2. 対応ハードウェア GPU が見つからない場合、または `BARYGRAD_D3D12_WARP=1` / `true` が設定されている場合: **Microsoft WARP** ソフトウェアアダプタ。

CI ランナーやリモートデスクトップ等のヘッドレス環境では、`BARYGRAD_D3D12_WARP=1` を指定することでハードウェア GPU なしでも D3D12 パス全体をテストできます。

利用可能なアダプタや選択されたデバイスの機能フラグ・ドライバー情報は `barygrad::d3d12::enumerate_adapters()` および `ctx.adapter_info()` で取得できます。

- `supports_shader_model_6_6` / `supports_wave_ops` / `supports_int64_shader_ops` / `supports_barygrad`: それぞれ SM 6.6、`D3D12_OPTIONS1::WaveOps`、`D3D12_OPTIONS1::Int64ShaderOps`、および Barygrad の実行可否総合判定を表します。
- `supports_atomic_int64_group_shared`: `D3D12_OPTIONS9::AtomicInt64OnGroupSharedSupported` の対応有無です。未対応（`false`）の環境や `ContextOptions::disable_group_shared_int64_atomics = true` を指定した場合は、`tri_normals_backward` が `groupshared int64_t` を使わないグローバルアトミック版 PSO へ自動的にフォールバックします（実際の選択状態は `ctx.uses_group_shared_int64_atomics()` で確認可能）。
- `driver_version`: UMD ドライバーバージョン（`a.b.c.d` の 4 要素配列、Python では 4 要素タプル）が格納され、WARP 等のソフトウェアアダプタや取得できない環境では `std::nullopt`（Python では `None`）になります。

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

### `set_target_depth` に渡す深度データの規約

`Optimizer::set_target_depth`（および `CompositeLossInput::target_depth` / `GpuCompositeLossInput::target_depth` / `loss_mse_gpu` の `target_depth`）には、**`RasterizeOptions::depth_mapping` 適用後の深度値** を渡してください。

- `DepthMapping::ZeroToOne` の場合は `[0, 1]`（例: `extract_depth` で抽出した目標シーンの深度マップをそのまま使用可能）
- `DepthMapping::Ndc` の場合は `[-1, 1]`
- 背景画素は `RasterizeOptions::effective_background_depth()`（`background_depth` 未指定時は `clear_depth`）と同じ値に揃えてください。

### サブステップ更新（`update_substeps`）

弾性グリーン関数フィルタ等で大きな変形を行う場合、`OptimizerPipelineConfig::update_substeps` または `opt.set_update_substeps(S)` に `S >= 1`（`0` は `ErrorCode::InvalidArgument`）を指定すると、1 イテレーション分の勾配 $g$ を $S$ 等分した $\text{rhs} = g / S$ を保持し、以下を $S$ 回繰り返します。

1. その時点の更新後頂点座標で勾配フィルタ（組み込み弾性フィルタ、または `GpuStageSlot::GradientFilter` コールバック）を $\text{rhs}$ に対して評価（`ElasticRadiusMode::PerVertex` の半径再計算および `ElasticFilterOptions::rebuild_interval` はフィルタ呼び出し回数基準で適用）
2. フィルタ結果でパラメータ更新（`Adam` / `UniformAdam` または `GpuStageSlot::ParameterUpdate` コールバック）を実行し、`step_count` を 1 増加（`UniformAdamOptions::non_finite_policy` もサブステップ単位で適用）

`GpuStageSlot::GradientFilter` / `ParameterUpdate` コールバック内では `OptimizerGpuBuffers::substep`（`0 .. S-1`）と `num_substeps`（`S`）で現在のサブステップ番号を参照できます（`PostBackward` はイテレーションにつき 1 回のみ呼ばれ、`substep == 0` になります）。

### 連結成分・グループ別分離評価（`isolate_connected_components` / `component_ids`）

外殻メッシュの内部にある空洞・流路など独立した複数シェルを同時に最適化する場合、`ElasticFilterOptions::isolate_connected_components = true` を設定すると、異なる連結成分（グループ ID）間の弾性グリーン関数寄与を厳密に `0` に保ち、`ElasticRadiusMode::PerVertex` の適応半径が大きいままでも異種シェル間の干渉や外殻ドリフトを防げます。

- **単体 API（CPU / D3D12）**: `barygrad::cpu::extract_connected_components` でメッシュや `GraphLaplacianCsr` から頂点ごとの成分 ID 列（各成分の最小頂点インデックス昇順に `0 .. C-1` を付与）を抽出し、`elastic_filter` / `ElasticFilter::apply` / `GpuElasticFilter::apply`（または GPU 常駐 `*_gpu` 版）の `component_ids`（非自己クエリ時は `source_component_ids`, `query_component_ids`）へ渡します。`BruteForce` / `BarnesHut` / `FastMultipole` すべてで異成分間の漏れを完全に遮断します（`component_ids` 未指定のまま `isolate_connected_components = true` とした場合は `ErrorCode::InvalidArgument`、配列長不一致は `ErrorCode::DimensionMismatch` を返します）。
- **`d3d12::Optimizer`**: `set_scene` 時に自動抽出された連結成分 ID を保持してそのまま適用します。任意のグループ分けを上書きしたい場合は `opt.set_elastic_filter_components(component_ids)`（空スパン `{}` で自動抽出へ復帰）を使用できます。
- **Python / PyTorch**: `barygrad.cpu.extract_connected_components(...)` に加え、`barygrad.torch.elastic_grad_filter(..., indices=idx, isolate_connected_components=True)` でインデックスからの自動成分分離が利用できます。

### 多層 Depth Peeling 深度損失と半透明 Over 合成

内部空洞を含む多層構造の深度監督や半透明メッシュの合成画像最適化を GPU 上だけで反復実行できます。

- **多層ターゲット深度**: `opt.set_target_depth_layers(target_depths, layer_weights)` に `[K, H, W]` の深度配列と任意の層別重み `layer_weights`（空時は全層 `1.0f`）を設定すると、各反復で手前から `K` 層（`1 <= K <= 32`）を剥離し、層ごとに AA 付き深度損失・逆伝播を合算します（現在の設定層数は `opt.target_depth_layer_count()`、読み戻しは `opt.read_depth_layers(num_layers, out)`、`RunOptions::capture_depth = true` のスナップショットでは `IterationSnapshot::{num_depth_layers, depth_layers}` に格納）。既定の `loss.depth.foreground_only` は多層設定時に自動では背景も含む全画素評価（`false`）になります。
- **半透明 Front-to-Back Over 合成**: `OverCompositingOptions`（または `opt.set_over_compositing_options(opts)`）で `enabled = true`・`num_layers = K` を設定すると、各層 $k = 0 \dots K-1$ を乗算済み $\alpha$ 空間へ変換して境界アンチエイリアス後に Front-to-Back で合成し（$\alpha$ は `layer_alphas` / `default_alpha` または `alpha_from_vertex_attr = true` の第 4 属性チャンネルから取得）、除算なしの逆順漸化式で全層の勾配を逆伝播します。多層深度監督と同時に使用することも可能です。なお `over_compositing.enabled == true` の場合、画像損失の有効／無効にかかわらず、`Optimizer::read_image()` およびスナップショットの `IterationSnapshot::image`（`capture_image = true`）はともに `K` 層の Over 合成画像を出力します。

## 4. GPU タイムスタンプによるパス別プロファイリング

`opt.profile(num_iterations, learning_rate)`（または `RunOptions::measure_stage_timings = true`）を呼び出すと、D3D12 の `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` を用いて各コンピュートパスの実 GPU 実行時間（ms）を取得できます（通常の `opt.run()` には計測オーバーヘッドが一切入りません）。なお `update_substeps >= 2` や多層 Depth Peeling / Over 合成が有効なとき、同一パス名（`RasterizeDepthId`・`InterpolateFwd`・`OverComposite`・`ElasticFilter`・`VertexUpdate` 等）の `PassTiming` には 1 イテレーション内の全層・全サブステップ分の合計時間が報告されます。

```cpp
auto timings = opt.profile(/*num_iterations=*/10, /*learning_rate=*/1e-4f);
if (timings)
{
    for (const auto& t : *timings)
        std::cout << t.name << ": " << t.gpu_ms << " ms\n";
}
```

CLI から手軽に CPU / D3D12 のパス別内訳を確認する場合は `just profile`（または `barygrad_bench --profile`）を実行してください。
