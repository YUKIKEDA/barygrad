# Changelog

このプロジェクトの主要な変更履歴は [Keep a Changelog](https://keepachangelog.com/ja/1.1.0/) に準拠して記録します。

## [0.1.0] - 2026-12-12

### Added
- **コア C++23 ライブラリ (`barygrad::cpu`)**:
  - 外部依存ゼロ、`std::expected<T, Error>` ベースの非例外エラー処理。
  - `rasterize` / `interpolate` / `texture` / `antialias` の順伝播・逆伝播（任意チャンネル数 `C` 対応）。
  - `rasterize_backward` における `dL_d_uv`・`dL_d_depth`・`dL_d_clip_w` の統合勾配伝播。
  - `pix2tri` / `pix2depth` およびゼロ再ラスタライズ抽出 `extract_tri_id` / `extract_depth`。
  - CPU でのホモジニアス近平面クリッピング（`RasterizeOptions::clip_near_plane`）。
  - `std::jthread` ベースの並列実行。
- **Windows Direct3D 12 バックエンド (`barygrad::d3d12`)**:
  - 全 11 本の HLSL Shader Model 6.6 コンピュートシェーダとビルド時 DXIL ヘッダ埋め込み（`dxc -Fh`）。
  - 2-pass 64-bit `InterlockedMin` によるレースフリーな深度・三角形 ID ラスタライズ。
  - Lock-free CAS `atomicAddFloat` による高精度な勾配加算。
  - 単一コマンドリストで複数イテレーションを実行する `d3d12::Optimizer`。
  - ハードウェア GPU 優先 + Microsoft WARP 自動フォールバック（`BARYGRAD_D3D12_WARP=1`）。
- **開発環境・CI・ドキュメント・パッケージング**:
  - `cmake/CompilerPolicy.cmake`、`CMakePresets.json`、`vcpkg.json`（`builtin-baseline` 付き）、`vcpkg-configuration.json`、`justfile`、`tools/dev/msvc.ps1`。
  - Doxygen + Sphinx + Breathe + Furo による日本語ユーザーガイド・API リファレンス基盤。
  - GitHub Actions CI（Linux Release / Sanitize、Windows MSVC + D3D12 WARP）および vcpkg オーバーレイポート。
