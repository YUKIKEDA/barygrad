# ビルドオプションと CMake ターゲット

## CMake オプション

| オプション | 既定値 | 説明 |
| --- | --- | --- |
| `BARYGRAD_ENABLE_D3D12` | Windows では `ON`、それ以外は `OFF` | Direct3D 12 バックエンドおよび埋め込み DXIL シェーダをビルドする |
| `BARYGRAD_BUILD_TESTS` | トップレベルビルド時は `ON` | GoogleTest 検証スイートをビルドする |
| `BARYGRAD_BUILD_EXAMPLES` | トップレベルビルド時は `ON` | サンプル実行ファイルをビルドする |
| `BARYGRAD_BUILD_BENCHMARKS` | トップレベルビルド時は `ON` | CPU / D3D12 ベンチマークおよびプロファイラ（`barygrad_bench`）をビルドする |

## 公開 CMake ターゲット

| ターゲット | 種別 | 説明 |
| --- | --- | --- |
| `barygrad::cpu` | STATIC | 外部依存ゼロの CPU バックエンド |
| `barygrad::d3d12` | STATIC | Windows Direct3D 12 バックエンド（`BARYGRAD_ENABLE_D3D12=ON` 時のみ） |
| `barygrad::barygrad` | INTERFACE | 有効なバックエンドをまとめたアンブレラターゲット |

## 環境変数

| 環境変数 | 説明 |
| --- | --- |
| `BARYGRAD_D3D12_WARP` | `1` または `true` を指定すると、ハードウェア GPU ではなく Microsoft WARP ソフトウェアアダプタを強制使用する |
