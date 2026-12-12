# Third-Party Notices

`barygrad::cpu` コアライブラリ自体はサードパーティの実行時依存を持ちません。  
ビルド・テスト・参照検証において以下の外部ソフトウェアを利用しています。

- **GoogleTest** (BSD 3-Clause License) — ユニットテストスイート (`BARYGRAD_BUILD_TESTS=ON` 時のみ)
- **DirectX Shader Compiler (DXC)** (University of Illinois / NCSA Open Source License) — Windows D3D12 バックエンドのビルド時シェーダコンパイル (`BARYGRAD_ENABLE_D3D12=ON` 時のみ)
- **nvdiffrast 参照出力バイナリ** (`tests/data/nvdiffrast/`) — `DiffRasterCpp` から引き継いだ CPU 出力一致検証用リファレンスデータ
