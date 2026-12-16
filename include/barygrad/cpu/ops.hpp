// SPDX-License-Identifier: MIT
/// @file ops.hpp
/// @brief CPU バックエンド（`barygrad::cpu`）の微分可能ラスタライズ演算 API。
/// @details 外部ライブラリ非依存の標準 C++23 実装であり、ラスタライズ・透視補正補間・
/// 2D テクスチャサンプリング・シルエットアンチエイリアスの順伝播および逆伝播を提供する。

#pragma once

#include "barygrad/types.hpp"

#include <cstdint>
#include <span>

/// @brief CPU バックエンド演算を提供する名前空間。
namespace barygrad::cpu
{

    // ── 1. コアプリミティブ（順伝播） ──────────────────────────────────────────

    /// @brief 三角形メッシュをラスタライズし、各ピクセルの重心座標・深度・三角形 ID を出力する。
    /// @details Z バッファによる隠面消去を行い、各ピクセルの最近接三角形を `out_geom` に記録する。
    /// `opts.clip_near_plane` が true の場合はホモジニアス近平面クリッピングを適用する。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 列優先 4x4 モデルビュー射影行列。
    /// @param[in] res 出力画像解像度。
    /// @param[out] out_geom 出力ジオメトリバッファ（内部で `res` にリサイズされる）。
    /// @param[in] opts カリング・深度範囲・ニアプレーンクリッピング等の設定。
    /// @return 成功時は空の値、引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> rasterize(
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        GeometryBuffer &out_geom,
        const RasterizeOptions &opts = {});

    /// @brief 複数カメラ行列とタイル状ビューポート矩形へ 1 枚のジオメトリバッファとして一括ラスタライズする。
    [[nodiscard]] Result<void> rasterize(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        GeometryBuffer &out_geom,
        const RasterizeOptions &opts = {});

    /// @brief 頂点属性（任意チャンネル数 `C`）を透視補正（`1/w`）補間する。
    /// @details 背景ピクセル（`tri_id == 0`）には `background_value` が書き込まれる。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp ラスタライズ時と同一の 4x4 モデルビュー射影行列。
    /// @param[in] geom @ref rasterize が生成したジオメトリバッファ。
    /// @param[in] vtx_attr 補間対象の頂点属性ビュー。
    /// @param[out] out_image 出力マルチチャンネル画像バッファ（内部でリサイズされる）。
    /// @param[in] background_value 背景ピクセルの塗りつぶし値。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> interpolate(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        ImageBuffer &out_image,
        float background_value = 0.0f);

    /// @brief 複数カメラのジオメトリバッファに対して頂点属性を透視補正補間する。
    [[nodiscard]] Result<void> interpolate(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        ImageBuffer &out_image,
        float background_value = 0.0f);

    /// @brief ピクセルごとの UV 座標画像を用いて 2D テクスチャを微分可能にサンプリングする。
    /// @details 背景ピクセル（`geom.pixels[i].tri_id == 0`）には `opts.background_value` が書き込まれる。
    /// @param[in] tex 入力 2D テクスチャビュー（`H * W * C`）。
    /// @param[in] uv_image 2 チャンネルの UV 座標画像（`geom.resolution` と同一解像度）。
    /// @param[in] geom 前景・背景マスクとして参照するジオメトリバッファ。
    /// @param[out] out_image サンプリング結果の出力画像バッファ（内部でリサイズされる）。
    /// @param[in] opts フィルタモード・境界アドレッシング・背景値の設定。
    /// @return 成功時は空の値、解像度やチャンネル数の不一致時は `barygrad::Error`。
    [[nodiscard]] Result<void> texture(
        const TextureView &tex,
        const ImageBuffer &uv_image,
        const GeometryBuffer &geom,
        ImageBuffer &out_image,
        const TextureOptions &opts = {});

    /// @brief シルエット境界に対する解析的アンチエイリアスを適用する。
    /// @details 隣接ピクセル間で三角形 ID が異なるペアからシルエットエッジを検出し、
    /// エッジ交点位置に応じたカバレッジ重みで色を線形ブレンドする。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp ラスタライズ時と同一の 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] image アンチエイリアス適用前の任意チャンネル数画像。
    /// @param[out] out_aa アンチエイリアス適用後の出力画像バッファ。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> antialias(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        ImageBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    /// @brief 複数カメラのタイル領域ごとにシルエット処理（AnalyticalBlend または EdgeGradPassthrough）を適用する。
    [[nodiscard]] Result<void> antialias(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        ImageBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    // ── 2. コアプリミティブ（逆伝播） ──────────────────────────────────────────

    /// @brief 重心座標・深度・クリップ空間 `w` の上流勾配をモデル空間頂点座標へ逆伝播する。
    /// @details `dL_d_positions` に対して勾配を加算（accumulate）する。呼び出し前に必要に応じて 0 初期化すること。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 順伝播時と同一の 4x4 モデルビュー射影行列。
    /// @param[in] geom 順伝播時に生成されたジオメトリバッファ。
    /// @param[in] grad_in 上流勾配（`dL_d_uv`, `dL_d_depth`, `dL_d_clip_w` の任意の組み合わせ）。
    /// @param[in,out] dL_d_positions 頂点座標勾配の加算先スパン（要素数は `3 * mesh.num_vertices()`）。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> rasterize_backward(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const RasterizeBackwardInput &grad_in,
        std::span<float> dL_d_positions);

    /// @brief 複数カメラの勾配を同一メッシュの頂点座標勾配へ加算逆伝播する。
    [[nodiscard]] Result<void> rasterize_backward(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        const RasterizeBackwardInput &grad_in,
        std::span<float> dL_d_positions);

    /// @brief 補間画像に対する勾配を頂点属性・重心座標 `(u, v)`・クリップ空間 `w` へ逆伝播する。
    /// @details すべての出力スパンは加算（accumulate）更新される。不要な出力には空スパンを渡せる。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 順伝播時と同一の 4x4 モデルビュー射影行列。
    /// @param[in] geom 順伝播時のジオメトリバッファ。
    /// @param[in] vtx_attr 順伝播時の頂点属性ビュー。
    /// @param[in] dL_d_image 補間画像に対する上流損失勾配（要素数は `H * W * C`）。
    /// @param[in,out] dL_d_vtx_attr 頂点属性勾配の加算先ビュー（不要なら空スパン）。
    /// @param[in,out] dL_d_uv ピクセル重心座標勾配の加算先スパン（要素数は `H * W * 2`、不要なら空スパン）。
    /// @param[in,out] dL_d_clip_w 頂点ごとのクリップ空間 `w` 勾配の加算先スパン（要素数は `num_vertices`、任意）。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> interpolate_backward(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        VertexAttrGradView dL_d_vtx_attr,
        std::span<float> dL_d_uv,
        std::span<float> dL_d_clip_w = {});

    /// @brief 複数カメラの補間勾配を頂点属性・重心・クリップ空間 `w` へ逆伝播する。
    [[nodiscard]] Result<void> interpolate_backward(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        VertexAttrGradView dL_d_vtx_attr,
        std::span<float> dL_d_uv,
        std::span<float> dL_d_clip_w = {});

    /// @brief テクスチャサンプリング結果の勾配をテクセル配列および UV 座標画像へ逆伝播する。
    /// @details `dL_d_tex` と `dL_d_uv_image` はいずれも加算（accumulate）更新される。
    /// @param[in] tex 順伝播時の 2D テクスチャビュー。
    /// @param[in] uv_image 順伝播時の 2 チャンネル UV 座標画像。
    /// @param[in] geom 前景・背景マスクとして参照するジオメトリバッファ。
    /// @param[in] dL_d_image サンプリング画像に対する上流損失勾配（要素数は `H * W * C`）。
    /// @param[in,out] dL_d_tex テクセル勾配の加算先ビュー（不要なら空スパン）。
    /// @param[in,out] dL_d_uv_image UV 座標勾配の加算先スパン（要素数は `H * W * 2`、不要なら空スパン）。
    /// @param[in] opts 順伝播時と同一のテクスチャサンプリング設定。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> texture_backward(
        const TextureView &tex,
        const ImageBuffer &uv_image,
        const GeometryBuffer &geom,
        std::span<const float> dL_d_image,
        TextureGradView dL_d_tex,
        std::span<float> dL_d_uv_image,
        const TextureOptions &opts = {});

    /// @brief アンチエイリアス画像の勾配を入力画像およびシルエット頂点座標へ逆伝播する。
    /// @details `dL_d_positions` は加算（accumulate）更新される。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 順伝播時と同一の 4x4 モデルビュー射影行列。
    /// @param[in] geom 順伝播時のジオメトリバッファ。
    /// @param[in] image アンチエイリアス適用前の入力画像。
    /// @param[in] dL_d_aa アンチエイリアス出力画像に対する上流損失勾配。
    /// @param[in,out] dL_d_image アンチエイリアス前画像に対する勾配出力スパン。
    /// @param[in,out] dL_d_positions シルエットエッジ経由の頂点座標勾配加算先スパン。
    /// @return 成功時は空の値、サイズ不一致や引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> antialias_backward(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        std::span<const float> dL_d_aa,
        std::span<float> dL_d_image,
        std::span<float> dL_d_positions,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    /// @brief 複数カメラのタイル領域ごとにシルエット勾配を逆伝播し `dL_d_positions` へ加算する。
    [[nodiscard]] Result<void> antialias_backward(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        std::span<const float> dL_d_aa,
        std::span<float> dL_d_image,
        std::span<float> dL_d_positions,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    // ── 3. pix2tri / pix2depth およびゼロ再ラスタライズ抽出 ────────────────────

    /// @brief 各ピクセルの 1 始まり三角形 ID（背景は 0）を直接計算する。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 列優先 4x4 モデルビュー射影行列。
    /// @param[in] res 出力解像度。
    /// @param[out] out_tri_id 出力三角形 ID バッファ。
    /// @param[in] opts ラスタライズ設定。
    /// @return 成功時は空の値、引数不正時は `barygrad::Error`。
    [[nodiscard]] Result<void> pix2tri(
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        ScalarBuffer<uint32_t> &out_tri_id,
        const RasterizeOptions &opts = {});

    [[nodiscard]] Result<void> pix2tri(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        ScalarBuffer<uint32_t> &out_tri_id,
        const RasterizeOptions &opts = {});

    /// @brief 各ピクセルの NDC 深度マップ（背景は `opts.effective_background_depth()`）を直接計算する。
    [[nodiscard]] Result<void> pix2depth(
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        ScalarBuffer<float> &out_depth,
        const RasterizeOptions &opts = {});

    [[nodiscard]] Result<void> pix2depth(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        ScalarBuffer<float> &out_depth,
        const RasterizeOptions &opts = {});

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで三角形 ID マップを抽出する。
    [[nodiscard]] Result<void> extract_tri_id(
        const GeometryBuffer &geom,
        ScalarBuffer<uint32_t> &out_tri_id);

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで深度マップを抽出する。
    [[nodiscard]] Result<void> extract_depth(
        const GeometryBuffer &geom,
        ScalarBuffer<float> &out_depth);

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで 1 チャンネル二値シルエット画像を抽出する。
    [[nodiscard]] Result<void> extract_silhouette(
        const GeometryBuffer &geom,
        ImageBuffer &out_silhouette,
        float foreground_value = 1.0f,
        float background_value = 0.0f);

} // namespace barygrad::cpu
