# Changelog

このプロジェクトの主要な変更履歴は [Keep a Changelog](https://keepachangelog.com/ja/1.1.0/) に準拠して記録します。

## [0.1.0] - 2026-12-12

### Added
- **コア C++23 ライブラリ (`barygrad::cpu`)**:
  - 外部依存ゼロ（Eigen3 非依存）、`std::expected<T, Error>` ベースのエラー処理。
  - `rasterize` / `interpolate` / `texture` / `antialias` の順伝播・逆伝播（任意チャンネル数 `C` 対応）。
  - `rasterize_backward` における `dL_d_uv`・`dL_d_depth`・`dL_d_clip_w` の統合勾配伝播。
  - `pix2tri` / `pix2depth` およびゼロ再ラスタライズ抽出 `extract_tri_id` / `extract_depth`。
  - CPU でのホモジニアス・ニアプレーンクリッピング（`RasterizeOptions::clip_near_plane`）。
  - `std::jthread` ベースのゼロ依存並列化（`rasterize`, `interpolate`, `texture`）。
- **Windows Direct3D 12 バックエンド (`barygrad::d3d12`)**:
  - 全 11 本の HLSL Shader Model 6.6 コンピュートシェーダとビルド時 DXIL ヘッダ埋め込み（`dxc -Fh`）。
  - 2-pass 64-bit `InterlockedMin` によるレースフリーな深度・三角形 ID ラスタライズ。
  - Lock-free CAS `atomicAddFloat` による高精度な勾配加算。
  - 単一コマンドリストで N イテレーションを実行する `d3d12::Optimizer`。
  - ハードウェア GPU 優先 + Microsoft WARP 自動フォールバック（`BARYGRAD_D3D12_WARP=1`）。
- **開発環境・CI・パッケージング**:
  - `cmake/CompilerPolicy.cmake`、`CMakePresets.json`、`justfile`、`tools/dev/msvc.ps1`。
  - `.clang-format`、`.editorconfig`、`.github/workflows/ci.yml`、vcpkg オーバーレイポート (`ports/barygrad/`)。
  - GoogleTest 検証スイート（有限差分勾配チェック、`nvdiffrast` 参照データ比較、テクスチャ/クリッピング、D3D12 パリティ）。
