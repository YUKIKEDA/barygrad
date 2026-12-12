# クイックスタート

このチュートリアルでは、`barygrad::cpu` を使って 1 枚の三角形をレンダリングし、ターゲット画像との MSE 損失から頂点位置を勾配降下法で最適化する流れを説明します。

## 1. 順伝播パイプライン

Barygrad の微分可能レンダリングは、以下の 3〜4 ステップを組み合わせます。

1. `rasterize`: メッシュと MVP 行列から各ピクセルの `(u, v, depth, tri_id)` を格納する `GeometryBuffer` を生成します。
2. `interpolate`: `GeometryBuffer` を使って頂点属性（色・法線・UV 座標など、任意チャンネル数 `C`）を透視補正補間します。
3. （任意）`texture`: 補間された UV 画像（2 チャンネル）から 2D テクスチャをバイリニアまたはニアレストでサンプリングします。
4. `antialias`: シルエット境界の隣接ピクセル対を線形ブレンドし、境界移動に対する解析勾配を流せるようにします。

## 2. 逆伝播パイプライン

損失関数 $L$ から得られた画像勾配 `dL_d_aa`（および必要に応じて深度勾配 `dL_d_depth`）を逆順に伝播します。

```cpp
std::vector<float> dL_d_img(img.data.size(), 0.0f);
std::vector<float> dL_d_pos(positions.size(), 0.0f);
std::vector<float> dL_d_uv(res.num_pixels() * 2, 0.0f);
std::vector<float> dL_d_clip_w(mesh.num_vertices(), 0.0f);

// 1. Antialias backward (シルエットエッジの頂点位置勾配 + 画像勾配)
cpu::antialias_backward(mesh, mvp, geom, img, dL_d_aa, dL_d_img, dL_d_pos);

// 2. Interpolate backward (頂点属性勾配 + 重心勾配 dL_d_uv + clip.w 勾配)
cpu::interpolate_backward(mesh, mvp, geom, attr, dL_d_img, {}, dL_d_uv, dL_d_clip_w);

// 3. Rasterize backward (重心・深度・clip.w 勾配を頂点位置へ集約)
RasterizeBackwardInput r_in{dL_d_uv, dL_d_depth, dL_d_clip_w};
cpu::rasterize_backward(mesh, mvp, geom, r_in, dL_d_pos);
```

完全な実行可能サンプルは `examples/mesh_opt_cpu.cpp` を参照してください。
