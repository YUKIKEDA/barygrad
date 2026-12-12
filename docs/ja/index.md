# Barygrad

**CUDA に依存しない C++23 微分可能ラスタライザライブラリ。**
例外を投げない `std::expected` API、外部依存ゼロの CPU バックエンド、ビルド時 DXIL 埋め込みの Windows Direct3D 12 バックエンドを備えています。

```cpp
#include <barygrad/barygrad.hpp>

// ラスタライズ・透視補正補間・テクスチャ・アンチエイリアスの順伝播と逆伝播、
// および Adam による頂点・属性最適化を統一 API で実行します。
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} チュートリアル
:link: tutorials/index
:link-type: doc

手を動かして学びます。三角形の RGB＋深度最適化（クイックスタート）と、2D テクスチャ最適化を一通り試します。
:::

:::{grid-item-card} ハウツーガイド
:link: how-to/index
:link-type: doc

目的別の実践手順です。CMake / vcpkg 導入、D3D12 と GPU `Optimizer`、ラスタライズ設定、エラーハンドリング。
:::

:::{grid-item-card} リファレンス
:link: reference/index
:link-type: doc

調べるための正確な仕様です。全公開 API、座標系・メモリレイアウト規約、エラーコード、ビルドオプション。
:::

:::{grid-item-card} 解説
:link: explanation/index
:link-type: doc

背景と理由を理解します。微分可能ラスタライズの数理導出と、C++23 / D3D12 の設計原則を説明します。
:::
::::

## どこから読むか

- **はじめて導入する場合**：{doc}`how-to/install-and-link` でビルド環境を整えたあと、{doc}`tutorials/quickstart` で最初の最適化ループを実行してください。
- **GPU 高速化・プロファイリングを使いたい場合**：{doc}`how-to/d3d12-and-optimizer` で Direct3D 12 コンテキスト初期化と単一コマンドリスト融合 `Optimizer`・GPU タイムスタンプ計測の使い方を確認できます。
- **座標系や数理仕様を確認したい場合**：{doc}`reference/coordinate-conventions` と {doc}`explanation/differentiable_rasterization` を参照してください。

```{toctree}
:hidden:
:maxdepth: 2

tutorials/index
how-to/index
reference/index
explanation/index
```
