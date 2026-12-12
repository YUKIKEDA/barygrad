# Barygrad ドキュメント

Barygrad のドキュメントは Diátaxis 構成に沿って整理されています。

- **チュートリアル (Tutorials)**
  - [クイックスタート](tutorials/quickstart.md) — CPU での順伝播・逆伝播とメッシュ頂点最適化の最小例
- **リファレンス (Reference)**
  - [API リファレンス](reference/api.md) — 型定義、`barygrad::cpu`・`barygrad::d3d12` の全公開関数一覧
- **解説 (Explanation)**
  - [微分可能ラスタライズの数学と勾配伝播](explanation/differentiable_rasterization.md) — 重心座標・透視補正補間・深度微分・アンチエイリアス勾配の導出
- **内部設計 (Internal)**
  - [アーキテクチャ設計](../internal/architecture.md) — 2-pass D3D12 ラスタライズ・CAS 原子加算・並列実行設計
