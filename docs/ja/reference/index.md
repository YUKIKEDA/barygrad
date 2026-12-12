# リファレンス

API 仕様、座標系・メモリレイアウトの規約、エラーコード、ビルドオプションをまとめています。

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} コア型・最適化 API
:link: api/core
:link-type: doc

`Mat4`、`MeshView`、`GeometryBuffer`、`Adam`、`Error` などの基本型とユーティリティ。
:::

:::{grid-item-card} CPU バックエンド API
:link: api/cpu
:link-type: doc

外部依存ゼロ・マルチスレッド対応の CPU 順伝播 / 逆伝播オペレータ一覧。
:::

:::{grid-item-card} Direct3D 12 バックエンド API
:link: api/d3d12
:link-type: doc

`Context`、GPU バッファ管理、単体オペレータ、および一括実行 `Optimizer`。
:::

:::{grid-item-card} 座標系とメモリレイアウト
:link: coordinate-conventions
:link-type: doc

列優先 `Mat4`、NDC / スクリーン空間、カリングの巻き方向、`GeometryPixel`、テクセル中心の規約。
:::

:::{grid-item-card} エラーコード一覧
:link: error-codes
:link-type: doc

`ErrorCode` 全 4 種の発生条件と推奨される対処手順。
:::

:::{grid-item-card} ビルドオプション
:link: build-options
:link-type: doc

CMake オプション、プリセット、コンパイラ要件、vcpkg フィーチャの一覧。
:::
::::

```{toctree}
:maxdepth: 2

api/core
api/cpu
api/d3d12
coordinate-conventions
error-codes
build-options
```
