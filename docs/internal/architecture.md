# Barygrad 内部アーキテクチャ設計

## モジュール構成

```text
include/barygrad/
  barygrad.hpp          # アンブレラヘッダ
  version.hpp           # バージョンマクロ
  types.hpp             # Result<T>, MeshView, VertexAttrView, GeometryBuffer, ImageBuffer, TextureView 等
  optim.hpp             # CPU 向けバイアス補正付き Adam オプティマイザ
  cpu/ops.hpp           # barygrad::cpu 公開 API
  d3d12/
    context.hpp         # D3D12 デバイス・PSO・ScratchPool 管理 (PIMPL)
    ops.hpp             # barygrad::d3d12 公開 API
    optimizer.hpp       # 単一コマンドリスト GPU 最適化ループ + タイムスタンププロファイラ
src/
  core/
    math_internal.hpp   # 内部専用 3D/4D 行列・投影・重心計算
    parallel.hpp        # C++23 std::jthread ベースの永続 ThreadPool 並列 for
  cpu/
    rasterizer.cpp      # 行バンド並列ラスタライズ（ニアプレーンクリッピング含む）+ 逆伝播
    interpolate.cpp     # 透視補正補間 + 逆伝播
    texture.cpp         # 2D テクスチャサンプリング + 逆伝播
    antialias.cpp       # シルエットアンチエイリアス + 逆伝播
  d3d12/
    d3d12_internal.hpp  # ComPtr バッファ・ScratchPool・バリア・HLSL 行列パッキング補助
    context.cpp         # ハードウェア GPU / WARP 初期化・17 本の埋め込み DXIL PSO 生成
    ops.cpp             # 各演算のコンピュートディスパッチ実装（永続マップ UPLOAD/CBV 利用）
    optimizer.cpp       # 単一コマンドリスト N イテレーション実行ループ + GPU タイムスタンプ計測
  shaders/              # HLSL SM 6.6 コンピュートシェーダ (17 本 + common.hlsli)
benchmarks/
  bench_barygrad.cpp    # CPU / D3D12 ベンチマークおよび --profile 計測ハーネス
  baselines/            # Linux CPU / Windows 実機リグレッション監視用 JSON ベースライン
tools/bench/
  ratchet.py            # ベンチマーク結果の自動チェックおよびラチェット更新スクリプト
```

## Direct3D 12 設計上の重要ポイント

1. **2-pass 64-bit `InterlockedMin` ラスタライズ + 自己クリア深度バッファ**:
   - Pass 1 (`rasterize_depth_id.hlsl` / `rasterize_depth_id_proj.hlsl`): `(float_to_ordered_uint(depth) << 32) | tri_id` を早期 Z チェック付き 64-bit `InterlockedMin` で書き込み、Z バッファ競合を完全に排除します。
   - Pass 2 (`rasterize_geom.hlsl` / `rasterize_geom_interp.hlsl`): 確定した `tri_id` に対して各ピクセルスレッドが独立に重心 `(u, v)` と `depth` を計算します。`Optimizer` 向け融合パスでは読み出し直後に占有スロットを `0xFFFFFFFF00000000ull` へ戻すため、`iter >= 1` のクリアコピーが不要です。
2. **L2 常駐の事前投影頂点キャッシュ (`project_vertices.hlsl`)**:
   - 各イテレーション先頭で全頂点を 1 回だけ `ProjectedVertex`（32 B/頂点: `clip`, `scr`, `inv_w`, `depth`）へ投影し、Pass 1・Pass 2・AA 順伝播・融合逆伝播のすべてで再利用します。
3. **理論最小 3 フルスクリーンパス融合 (`Optimizer::run`, `depth_weight == 0`)**:
   - 1 イテレーションを全 6 ディスパッチ（`ProjectVertices` → `RasterizeDepthIdProj` → `RasterizeGeomInterp` → `AntialiasLossFwd` → `AntialiasInterpRasterBwd` → `VertexUpdate`）に圧縮し、中間 `d_aa` および `d_dL_d_img` の VRAM 読み書きを完全に排除しています（`depth_weight > 0` 時は深度勾配対応の 9 ディスパッチ経路へ自動フォールバック）。
4. **SM 6.6 Wave 集約 + Lock-free CAS `atomicAddFloat`**:
   - 逆伝播では同一三角形に属するレーン同士がクリップ空間勾配 `(dx, dy, dw)` を `WaveActiveAllEqual` 高速パスと `WaveActiveBallot` ベースの均一ペール縮約でレジスタ集約し、代表レーンのみが転置 MVP 乗算と `InterlockedCompareExchange` ベースの FP32 原子加算を実行します。
5. **ルートディスクリプタ共通レイアウト & `ScratchPool`**:
   - 全 17 シェーダが共通の Root Signature（`b0`, `t0..t5`, `u0..u3`）を使用し、ディスクリプタヒープ管理を不要にしています。
   - 単体 `d3d12::*` 演算は `Context::Impl` 内の永続マップ済み `ScratchPool` を使い回し、呼び出しごとの WDDM リソース確保を排除しています。
6. **HLSL 行列パッキング**:
   - C++ 側の列優先 `Mat4`（`m[col * 4 + row]`）を転置して HLSL のデフォルト列優先 `cbuffer` へ格納することで、シェーダ側の `model_view_proj` は $A = M^\top$ となります。これにより `mul(float4(p, 1.0f), model_view_proj)` が $M \mathbf{p}$、`mul(model_view_proj, dL_dclip)` が $M^\top \mathbf{g}$ となります。
