# エラーコード一覧

Barygrad のすべての失敗しうる公開 API は例外を送出せず、`barygrad::Result<T>`（`std::expected<T, barygrad::Error>`）または `barygrad::Status`（`std::expected<void, barygrad::Error>`）を返します。

`barygrad::Error` はエラー種別を表す `code`（`barygrad::ErrorCode`）と、診断用の詳細メッセージ `message`（`std::string`）を保持します。

## `ErrorCode` 一覧

| 列挙子 | 発生タイミング | 主な原因 | 推奨される対処 |
|---|---|---|---|
| `ErrorCode::InvalidArgument` | CPU / D3D12 全 API | 解像度の幅・高さが `0`、チャネル数が `0`、`MeshView` の頂点数・三角形数が `0`、不正な範囲のインデックス（`idx >= num_vertices`）、`AdamOptions` のハイパーパラメータ不正（`lr <= 0`、`beta1/beta2 ∉ [0, 1)`、`eps <= 0`）、未初期化または空のバッファ渡し | 呼び出し前の入力値・設定値を検証してください。メッセージに違反した引数名と値が含まれます。 |
| `ErrorCode::DimensionMismatch` | CPU / D3D12 順伝播・逆伝播・抽出 API | `GeometryBuffer` と `ImageBuffer` の解像度不一致、`AttributeView` の頂点数が `MeshView` と不一致、勾配バッファの長さが入力バッファと不一致、`extract_tri_id` / `extract_depth` の出力スパン長が `width * height` と不一致 | すべての入力・出力・勾配バッファの要素数（`H * W * C`、`V * 3`、`V * C` など）を揃えて再実行してください。 |
| `ErrorCode::BackendUnavailable` | `d3d12::Context::create` | 非 Windows 環境での呼び出し、Direct3D 12 ランタイム未対応環境、利用可能なハードウェアアダプタおよび WARP アダプタのいずれも取得不可 | `BARYGRAD_ENABLE_D3D12` が有効な Windows 環境で実行するか、`barygrad::cpu` バックエンドへフォールバックしてください。 |
| `ErrorCode::DeviceError` | D3D12 初期化・パイプライン構築・ディスパッチ・同期 | DXGI アダプタ列挙や `D3D12CreateDevice` の失敗、ルート署名 / コンピュート PSO 作成失敗、GPU バッファ確保失敗、コマンドリスト記録・実行・フェンス待機中のデバイスロスト（`DXGI_ERROR_DEVICE_REMOVED` 等） | `error.message` に含まれる `HRESULT` を確認してください。GPU ドライバ更新、メモリ使用量（解像度・頂点数）の削減、または `ContextOptions::prefer_warp = true` での再現確認を行ってください。 |

## 診断時のチェックポイント

- **`InvalidArgument` と `DimensionMismatch` の使い分け**
  - 単体として不正な値（ゼロサイズ、負の学習率、範囲外インデックス等）は `InvalidArgument` を返します。
  - 単体としては妥当でも、複数引数間のサイズ・解像度・チャネル数が噛み合わない場合は `DimensionMismatch` を返します。
- **`DeviceError` の切り分け**
  - `ContextOptions::enable_debug_layer = true` を設定すると、D3D12 デバッグレイヤー（Windows SDK の Graphics Tools が必要）が有効になり、より詳細な警告・エラーがデバッグ出力に記録されます。
  - ハードウェア固有の問題かを確認するには、`ContextOptions::prefer_warp = true` でソフトウェアラスタライザ（WARP）へ切り替えて同一処理を走らせるのが有効です。

実践的なエラーハンドリングのコードパターンは {doc}`../how-to/handle-errors` を参照してください。
