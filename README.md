# Barygrad

CUDA に依存しない **C++23 微分可能ラスタライザ（Differentiable Rasterizer）** ライブラリです。  
外部依存ゼロのクロスプラットフォーム CPU バックエンド（`barygrad::cpu`）と、Shader Model 6.6 コンピュートシェーダ（ビルド時 DXIL 埋め込み）を用いた Windows Direct3D 12 GPU バックエンド（`barygrad::d3d12`）を提供します。

## 特徴と位置づけ

| 項目 | Barygrad | DiffRasterCpp (PoC) | nvdiffrast | del-msh |
| --- | --- | --- | --- | --- |
| GPU バックエンド | Direct3D 12 (SM 6.6) | Direct3D 12 | CUDA / OpenGL | CPU / CUDA |
| CPU バックエンド | 標準 C++23（外部依存ゼロ・並列対応） | Eigen3 依存 | なし | Rust / C++ |
| ラスタライズ競合対策 | 2-pass 64-bit `InterlockedMin` | 単一パス（競合リスクあり） | HW / CUDA | CPU |
| 勾配加算精度 | Lock-free CAS `atomicAddFloat` | 固定小数点（`1e6` スケール） | FP32 atomic | CPU |
| テクスチャ微分 | `texture` / `texture_backward` | 未実装 | 対応 | 一部対応 |
| 深度微分 (`dL_d_depth`) | 対応 | 未実装 | 制限あり | 対応 |
| ニアプレーンクリップ | 対応（CPU Sutherland-Hodgman） | 未実装 | 対応 | 対応 |
| エラー処理 | `std::expected<T, Error>` | 例外 / bool | 例外 | Result |

## 必要環境

- **C++23 対応コンパイラ**（`std::expected` モナディック演算および `std::jthread` をサポートするもの）
  - **Linux**: GCC 12.2+ または Clang 16+
  - **Windows**: Visual Studio 2022 17.10+（MSVC 19.40+）
- **CMake**: 3.21 以上（推奨: Ninja / Ninja Multi-Config）
- **Windows D3D12 バックエンド利用時**:
  - Windows 10/11 + DirectX Shader Compiler (`dxc`, vcpkg の `directx-dxc` で自動導入可能)
  - Shader Model 6.6 対応 GPU または Microsoft WARP（ヘッドレス CI 向け自動フォールバック）
- **テストビルド時のみ**: GoogleTest (`libgtest-dev` または vcpkg `gtest`)

## ビルドとテスト

### Linux (CPU バックエンド)

```bash
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
```

AddressSanitizer + UndefinedBehaviorSanitizer で検証する場合：

```bash
cmake --preset linux-sanitize
cmake --build --preset linux-sanitize
ctest --preset linux-sanitize --output-on-failure
```

### Windows (MSVC + vcpkg + Direct3D 12)

`VCPKG_ROOT` を設定したうえで `just` または PowerShell ラッパーから実行します。

```powershell
# just を使う場合
just gate

# CMake プリセットを直接使う場合
powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "cmake --preset windows-msvc"
powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "cmake --build --preset windows-msvc-release"
powershell -ExecutionPolicy Bypass -File tools/dev/msvc.ps1 -Command "ctest --preset windows-msvc-release --output-on-failure"
```

GPU のないヘッドレス環境（CI など）では環境変数 `BARYGRAD_D3D12_WARP=1` を設定すると Microsoft WARP ソフトウェアアダプタで D3D12 テストを実行できます。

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

    // 既存 GeometryBuffer からのゼロ再ラスタライズ抽出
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

## ドキュメント

- [ドキュメント目次](docs/ja/index.md)
- [クイックスタートチュートリアル](docs/ja/tutorials/quickstart.md)
- [API リファレンス](docs/ja/reference/api.md)
- [微分可能ラスタライズの数学と勾配伝播](docs/ja/explanation/differentiable_rasterization.md)
- [内部アーキテクチャ設計](docs/internal/architecture.md)
- [コントリビューションガイド](CONTRIBUTING.md)
- [変更履歴](CHANGELOG.md)

## ライセンス

MIT License（詳細は [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください）。
