# Barygrad 内部アーキテクチャ設計

## モジュール構成

```text
include/barygrad/
  barygrad.hpp          # アンブレラヘッダ
  version.hpp           # バージョンマクロ
  types.hpp             # Result<T>, MeshView, GeometryBuffer, ImageBuffer, TextureView 等
  cpu/ops.hpp           # barygrad::cpu 公開 API
  d3d12/
    context.hpp         # D3D12 デバイス・PSO 管理 (PIMPL)
    ops.hpp             # barygrad::d3d12 公開 API
    optimizer.hpp       # 単一コマンドリスト GPU 最適化ループ
src/
  core/
    math_internal.hpp   # 内部専用 3D/4D 行列・投影・重心計算（Eigen3 非依存）
    parallel.hpp        # C++23 std::jthread ベースの並列 for
  cpu/
    rasterizer.cpp      # ラスタライズ（ニアプレーンクリッピング含む）+ 逆伝播
    interpolate.cpp     # 透視補正補間 + 逆伝播
    texture.cpp         # 2D テクスチャサンプリング + 逆伝播
    antialias.cpp       # シルエットアンチエイリアス + 逆伝播
  d3d12/
    d3d12_internal.hpp  # ComPtr バッファ・バリア・HLSL 行列パッキング補助
    context.cpp         # ハードウェア GPU / WARP 初期化・11 本の埋め込み DXIL PSO 生成
    ops.cpp             # 各演算のコンピュートディスパッチ実装
    optimizer.cpp       # 単一コマンドリスト N イテレーション実行ループ
  shaders/              # HLSL SM 6.6 コンピュートシェーダ (11 本 + common.hlsli)
```

## Direct3D 12 設計上の重要ポイント

1. **2-pass 64-bit `InterlockedMin` ラスタライズ**:
   - Pass 1 (`rasterize_depth_id.hlsl`): `(float_to_sortable_u32(depth) << 32) | tri_id` を 64-bit `InterlockedMin` で書き込み、Z バッファ競合を完全に排除します。
   - Pass 2 (`rasterize_geom.hlsl`): 確定した `tri_id` に対して各ピクセルスレッドが独立に重心 `(u, v)` と `depth` を計算します。
2. **Lock-free CAS `atomicAddFloat`**:
   - HLSL の `RWStructuredBuffer<uint>` に浮動小数点のビット表現を格納し、`InterlockedCompareExchange` ループで FP32 原子加算を行います。これにより固定小数点スケーリングによる桁落ち・オーバーフローを解消しています。
3. **ルートディスクリプタ共通レイアウト**:
   - 全 11 シェーダが共通の Root Signature (`b0`, `t0..t4`, `u0..u2`) を使用し、ディスクリプタヒープ管理を不要にしています。
4. **HLSL 行列パッキング**:
   - C++ 側の行優先 `Mat4` (`std::array<float, 16>`) をそのまま `cbuffer` にコピーすることで、HLSL のデフォルト列優先 `float4x4` の各列が C++ の各行と一致します。これにより `mul(float4(p, 1.0f), model_view_proj)` が $M \mathbf{p}$、`mul(model_view_proj, dL_dclip)` が $M^\top \mathbf{g}$ となります。
