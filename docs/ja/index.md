# Barygrad

**CUDA に依存しない C++23 微分可能ラスタライザライブラリ。**
例外を投げない `std::expected` API、外部依存ゼロの CPU バックエンド、ビルド時 DXIL 埋め込みの Windows Direct3D 12 バックエンドを備えています。

```{code-block} cpp
#include <barygrad/barygrad.hpp>
// ラスタライズ・透視補正補間・テクスチャ・アンチエイリアスの順伝播と逆伝播を統一 API で実行。
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} チュートリアル
:link: tutorials/index
:link-type: doc

手を動かして学びます。最初のラスタライズから勾配降下法による頂点最適化までを一通り試します。
:::

:::{grid-item-card} ハウツーガイド
:link: how-to/index
:link-type: doc

目的別の手順です。CMake / vcpkg での導入、Direct3D 12 バックエンドと GPU オプティマイザの活用。
:::

:::{grid-item-card} リファレンス
:link: reference/index
:link-type: doc

調べるための資料です。Doxygen から生成された全公開型・関数リファレンスとビルドオプション一覧。
:::

:::{grid-item-card} 解説
:link: explanation/index
:link-type: doc

理由を理解します。重心座標・深度微分・透視補正補間・シルエットアンチエイリアスの数理を説明します。
:::
::::

## どこから読むか

- はじめて使う場合は、{doc}`how-to/install-and-link` でビルド環境を整えたあと {doc}`tutorials/quickstart` へ進んでください。
- 勾配計算の数理やバックエンド仕様を確認したい場合は、{doc}`explanation/differentiable_rasterization` と {doc}`reference/index` を参照してください。

```{toctree}
:hidden:
:maxdepth: 2

tutorials/index
how-to/index
reference/index
explanation/index
```
