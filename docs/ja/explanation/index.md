# 解説

Barygrad の背景にある数学的定式化と、C++23 / Direct3D 12 における設計判断の理由を解説します。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} 微分可能ラスタライズの数理
:link: differentiable_rasterization
:link-type: doc

重心座標のヤコビアン、透視除算・深度微分の連鎖律、透視補正補間、テクスチャ、シルエットアンチエイリアスの逆伝播導出。
:::

:::{grid-item-card} 設計原則とアーキテクチャ
:link: design-principles
:link-type: doc

例外レス `std::expected`、非所有ビュー、外部依存ゼロ CPU コア、D3D12 の 2 パス 64-bit `InterlockedMin` と Adam 専用設計の理由。
:::
::::

```{toctree}
:maxdepth: 2

differentiable_rasterization
design-principles
```
