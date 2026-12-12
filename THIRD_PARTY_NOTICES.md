# Third-Party Notices

`barygrad::cpu` コアライブラリ自体はサードパーティの実行時依存を持ちません。  
ビルド・テスト・ドキュメント生成において以下の外部ソフトウェアを利用しています。

- **GoogleTest** (BSD 3-Clause License) — ユニットテストスイート (`BARYGRAD_BUILD_TESTS=ON` 時のみ)
- **DirectX Shader Compiler (DXC)** (University of Illinois / NCSA Open Source License) — Windows D3D12 バックエンドのビルド時シェーダコンパイル (`BARYGRAD_ENABLE_D3D12=ON` 時のみ)
- **Doxygen / Sphinx / Breathe / Furo** — ドキュメント生成ツールチェーン（開発時のみ）
