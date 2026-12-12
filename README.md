# Barygrad

**CUDA に依存しない C++23 微分可能ラスタライザ（Differentiable Rasterizer）ライブラリ。**

外部依存ゼロのクロスプラットフォーム CPU バックエンド（`barygrad::cpu`）と、Shader Model 6.6 コンピュートシェーダ（ビルド時 DXIL 埋め込み）を用いた Windows Direct3D 12 GPU バックエンド（`barygrad::d3d12`）を提供します。すべての公開 API は例外を送出せず、`std::expected<T, Error>` で結果を返します。

## 主な機能

- **微分可能レンダリングプリミティブ（順伝播・逆伝播）**:
  - `rasterize` / `rasterize_backward`: Z バッファ付きラスタライズと、重心座標 `dL_d_uv`・深度 `dL_d_depth`・クリップ空間 `dL_d_clip_w` の統合逆伝播（CPU ではホモジニアス近平面クリッピング対応）。
  - `interpolate` / `interpolate_backward`: 任意チャンネル数 `C` の頂点属性に対する透視補正（`1/w`）補間。
  - `texture` / `texture_backward`: Bilinear / Nearest フィルタと Clamp / Wrap / Zero 境界モードを備えた 2D テクスチャサンプリング。
  - `antialias` / `antialias_backward`: シルエット境界の解析的アンチエイリアスと頂点位置へのシルエット勾配伝播。
- **軽量抽出・直接パス**:
  - `pix2tri` / `pix2depth` および既存 `GeometryBuffer` からのゼロ再ラスタライズ抽出 `extract_tri_id` / `extract_depth`。
- **GPU 完結型オプティマイザ (`barygrad::d3d12::Optimizer`)**:
  - 2-pass 64-bit `InterlockedMin` ラスタライズ、L2 常駐の事前投影頂点キャッシュ、自己クリア深度 ID バッファ、理論最小 3 フルスクリーンパス融合、SM 6.6 Wave 集約（MVP 乗算前リダクション）、lock-free CAS 浮動小数点原子加算を用い、複数イテレーションのバイアス補正付き Adam 最適化を単一コマンドリスト上で実行。
  - D3D12 GPU タイムスタンプクエリによるパス別プロファイリング（`Optimizer::profile`）を内蔵。
  - ハードウェア GPU 優先 + Microsoft WARP 自動フォールバック（`BARYGRAD_D3D12_WARP=1`）。

## 必要環境

- **C++23 対応コンパイラ**（`std::expected` および `std::jthread` をサポートするもの）
  - **Linux**: GCC 12.2+ または Clang 16+
  - **Windows**: Visual Studio 2022 17.10+（MSVC 19.40+）
- **CMake**: 3.25 以上（推奨: Ninja / Ninja Multi-Config）
- **Windows D3D12 バックエンド利用時**:
  - Windows 10/11 + DirectX Shader Compiler（`vcpkg.json` の `d3d12` フィーチャで自動導入）
  - Shader Model 6.6 対応 GPU または Microsoft WARP
- **テストビルド時のみ**: GoogleTest（`libgtest-dev` または vcpkg `tests` フィーチャ）

## ビルドとテスト

### Windows (MSVC + vcpkg + Direct3D 12)

`VCPKG_ROOT` を設定したうえで `just` または PowerShell ラッパーから実行します（未設定時は Visual Studio 付属の `VC\vcpkg` または `C:\vcpkg` を自動検出します）。

```powershell
# just を使う場合
just gate

# PowerShell ラッパーから直接実行する場合
powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --preset windows-msvc
powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 cmake --build --preset windows-release
powershell -NoProfile -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 ctest --preset windows-release --output-on-failure
```

GPU のないヘッドレス環境では環境変数 `BARYGRAD_D3D12_WARP=1` を設定すると Microsoft WARP で D3D12 テストを実行できます。

### Linux (CPU バックエンド)

```bash
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
```

Sanitizer（ASan + UBSan）検証：

```bash
cmake --preset linux-sanitize
cmake --build --preset linux-sanitize
ctest --preset linux-sanitize --output-on-failure
```

## ベンチマークとプロファイリング

ゼロ依存の計測ハーネス `barygrad_bench` とリグレッション検知ラチェット（`tools/bench/ratchet.py`）を備えています。

```powershell
# ベンチマーク実行・JSON 出力
just bench

# ベースライン（benchmarks/baselines/windows.json）に対するリグレッション検査
just bench-check

# CPU ステージ別・D3D12 GPU タイムスタンプパス別プロファイリング
just profile
```

Windows 実機（FP32 完全精度）における代表的な `d3d12::Optimizer` 計測値：

| シーン | 1 イテレーション（壁時計 Median） | 純粋 GPU 時間 | スループット |
| --- | ---: | ---: | ---: |
| `256×256` / 1,152 三角形 | **0.216 ms** | — | 303.7 Mpix/s (4,630 iter/s) |
| `512×512` / 10,368 三角形 | **0.453 ms** | **0.335 ms** | 579.2 Mpix/s (2,208 iter/s) |
| `1920×1080` / 51,200 三角形 | **3.136 ms** | **3.020 ms** | 661.3 Mpix/s (319 iter/s) |
| `1920×1080` / 1,002,528 三角形 | **4.181 ms** | **4.215 ms** | 496.0 Mpix/s (239 iter/s) |
| `1920×1080` / 8,000,000 三角形 | **11.244 ms** | **9.447 ms** | 184.4 Mpix/s (89 iter/s) |

## クイックスタート (C++23)

```cpp
#include <barygrad/barygrad.hpp>
#include <iostream>
#include <vector>

int main()
{
    using namespace barygrad;

    const std::vector<float> positions = {
        -0.5f, -0.5f, 0.2f,
         0.5f, -0.5f, 0.2f,
         0.0f,  0.5f, 0.2f
    };
    const std::vector<uint32_t> indices = {0, 1, 2};
    const std::vector<float> colors = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };

    MeshView mesh{positions, indices};
    VertexAttrView attr{colors, 3};
    Mat4 mvp = identity_mat4();
    Resolution res{64, 64};

    GeometryBuffer geom;
    ImageBuffer img, aa;
    if (auto r = cpu::rasterize(mesh, mvp, res, geom); !r) return 1;
    if (auto r = cpu::interpolate(mesh, mvp, geom, attr, img); !r) return 1;
    if (auto r = cpu::antialias(mesh, mvp, geom, img, aa); !r) return 1;

    ScalarBuffer<float> depth;
    if (auto r = cpu::extract_depth(geom, depth); !r) return 1;

    std::cout << "Rendered " << aa.data.size() << " floats.\n";
    return 0;
}
```

## CMake / vcpkg での利用

`find_package(barygrad CONFIG REQUIRED)` で以下のターゲットが利用できます。

- `barygrad::cpu` — 外部依存ゼロの CPU バックエンド
- `barygrad::d3d12` — Windows Direct3D 12 バックエンド（`BARYGRAD_ENABLE_D3D12=ON` 時）
- `barygrad::barygrad` — 利用可能なバックエンドをまとめたアンブレラターゲット

ローカルのオーバーレイポートを利用する場合：

```bash
vcpkg install barygrad --overlay-ports=./ports
```

## ドキュメントビルド (Doxygen + Sphinx)

```bash
pip install -r docs/requirements.txt
just docs
# または:
doxygen docs/Doxyfile
sphinx-build -b html -c docs docs/ja out/docs/html/ja
```

生成された HTML ドキュメントは `out/docs/html/ja/index.html` から閲覧できます。

## ライセンス

MIT License（詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください）。
