// SPDX-License-Identifier: MIT
/// @file ops.hpp
/// @brief Direct3D 12 バックエンド（`barygrad::d3d12`）の微分可能ラスタライズ演算 API。
/// @details `barygrad::cpu` と同一の数学的仕様・入出力レイアウトを持ち、
/// 2-pass 64-bit `InterlockedMin` ラスタライズと lock-free CAS 浮動小数点原子加算を用いて GPU 実行する。

#pragma once

#include "barygrad/cpu/ops.hpp"
#include "barygrad/d3d12/buffer.hpp"
#include "barygrad/d3d12/context.hpp"
#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace barygrad::d3d12
{

    // ── 1. コアプリミティブ（順伝播） ──────────────────────────────────────────

    /// @brief GPU 上で三角形メッシュを 2-pass ラスタライズし、ジオメトリバッファを出力する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 列優先 4x4 モデルビュー射影行列。
    /// @param[in] res 出力画像解像度。
    /// @param[out] out_geom 出力ジオメトリバッファ。
    /// @param[in] opts ラスタライズ設定。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> rasterize(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        GeometryBuffer &out_geom,
        const RasterizeOptions &opts = {});

    /// @brief GPU 上で複数カメラ（タイル分割ビューポート群）を一枚のジオメトリバッファへラスタライズする。
    [[nodiscard]] Result<void> rasterize(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        GeometryBuffer &out_geom,
        const RasterizeOptions &opts = {});

    /// @brief GPU 上で三角形メッシュを手前から奥へ多層剥離（Depth Peeling）し、`num_layers` 層分のジオメトリバッファを出力する。
    [[nodiscard]] Result<void> rasterize_layers(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        std::size_t num_layers,
        std::span<GeometryBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 上で複数カメラ（タイル分割ビューポート群）の多層ラスタライズ（Depth Peeling）を実行する。
    [[nodiscard]] Result<void> rasterize_layers(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        std::size_t num_layers,
        std::span<GeometryBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 上で頂点属性（任意チャンネル数 `C`）を透視補正補間する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] vtx_attr 補間対象の頂点属性ビュー。
    /// @param[out] out_image 出力画像バッファ。
    /// @param[in] background_value 背景ピクセルの塗りつぶし値。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> interpolate(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        ImageBuffer &out_image,
        float background_value = 0.0f);

    /// @brief GPU 上で複数カメラのタイル領域ごとに頂点属性を補間する。
    [[nodiscard]] Result<void> interpolate(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        ImageBuffer &out_image,
        float background_value = 0.0f);

    /// @brief GPU 上で 2D テクスチャを微分可能にサンプリングする。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] tex 入力 2D テクスチャビュー。
    /// @param[in] uv_image 2 チャンネル UV 座標画像。
    /// @param[in] geom 前景・背景マスク用ジオメトリバッファ。
    /// @param[out] out_image 出力画像バッファ。
    /// @param[in] opts テクスチャサンプリング設定。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> texture(
        Context &ctx,
        const TextureView &tex,
        const ImageBuffer &uv_image,
        const GeometryBuffer &geom,
        ImageBuffer &out_image,
        const TextureOptions &opts = {});

    /// @brief GPU 上でシルエット境界の解析的アンチエイリアスを適用する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] image 適用前の入力画像。
    /// @param[out] out_aa 適用後の出力画像バッファ。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> antialias(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        ImageBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    /// @brief GPU 上で複数カメラのタイル領域ごとにシルエットアンチエイリアス（またはパススルー）を実行する。
    [[nodiscard]] Result<void> antialias(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        ImageBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    // ── 2. コアプリミティブ（逆伝播） ──────────────────────────────────────────

    /// @brief GPU 上で重心座標・深度・クリップ空間 `w` の勾配を頂点座標へ逆伝播する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] grad_in 上流勾配集合。
    /// @param[in,out] dL_d_positions 頂点座標勾配の加算先スパン。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> rasterize_backward(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const RasterizeBackwardInput &grad_in,
        std::span<float> dL_d_positions);

    /// @brief GPU 上で複数カメラの勾配を同一メッシュの頂点座標勾配へ加算逆伝播する。
    [[nodiscard]] Result<void> rasterize_backward(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        const RasterizeBackwardInput &grad_in,
        std::span<float> dL_d_positions);

    /// @brief GPU 上で補間画像の勾配を頂点属性・重心座標・クリップ空間 `w` へ逆伝播する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] vtx_attr 頂点属性ビュー。
    /// @param[in] dL_d_image 補間画像に対する上流勾配。
    /// @param[in,out] dL_d_vtx_attr 頂点属性勾配の加算先ビュー。
    /// @param[in,out] dL_d_uv 重心座標勾配の加算先スパン。
    /// @param[in,out] dL_d_clip_w クリップ空間 `w` 勾配の加算先スパン（任意）。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> interpolate_backward(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        VertexAttrGradView dL_d_vtx_attr,
        std::span<float> dL_d_uv,
        std::span<float> dL_d_clip_w = {});

    /// @brief GPU 上で複数カメラの補間勾配を頂点属性・重心・クリップ空間 `w` へ逆伝播する。
    [[nodiscard]] Result<void> interpolate_backward(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        VertexAttrGradView dL_d_vtx_attr,
        std::span<float> dL_d_uv,
        std::span<float> dL_d_clip_w = {});

    /// @brief GPU 上で補間逆伝播とラスタライズ逆伝播を単一パスで融合実行し、`dL_d_positions`（および任意の `dL_d_vtx_attr`）へ加算する。
    [[nodiscard]] Result<void> interpolate_rasterize_backward(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        std::span<float> dL_d_positions,
        VertexAttrGradView dL_d_vtx_attr = {},
        std::span<const float> dL_d_depth = {});

    /// @brief GPU 上で複数カメラの補間・ラスタライズ融合逆伝播を実行する。
    [[nodiscard]] Result<void> interpolate_rasterize_backward(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        std::span<float> dL_d_positions,
        VertexAttrGradView dL_d_vtx_attr = {},
        std::span<const float> dL_d_depth = {});

    /// @brief GPU 上でテクスチャサンプリング結果の勾配をテクセルおよび UV 座標へ逆伝播する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] tex 入力 2D テクスチャビュー。
    /// @param[in] uv_image 2 チャンネル UV 座標画像。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] dL_d_image 出力画像に対する上流勾配。
    /// @param[in,out] dL_d_tex テクセル勾配の加算先ビュー。
    /// @param[in,out] dL_d_uv_image UV 座標勾配の加算先スパン。
    /// @param[in] opts テクスチャサンプリング設定。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> texture_backward(
        Context &ctx,
        const TextureView &tex,
        const ImageBuffer &uv_image,
        const GeometryBuffer &geom,
        std::span<const float> dL_d_image,
        TextureGradView dL_d_tex,
        std::span<float> dL_d_uv_image,
        const TextureOptions &opts = {});

    /// @brief GPU 上でアンチエイリアス画像の勾配を入力画像およびシルエット頂点座標へ逆伝播する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] geom ジオメトリバッファ。
    /// @param[in] image アンチエイリアス適用前の入力画像。
    /// @param[in] dL_d_aa アンチエイリアス出力画像に対する上流勾配。
    /// @param[in,out] dL_d_image 入力画像に対する勾配出力スパン。
    /// @param[in,out] dL_d_positions シルエット頂点座標勾配の加算先スパン。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> antialias_backward(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        const ImageBuffer &image,
        std::span<const float> dL_d_aa,
        std::span<float> dL_d_image,
        std::span<float> dL_d_positions,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend);

    /// @brief GPU 上で複数カメラのタイル領域ごとにシルエット勾配を逆伝播し `dL_d_positions` へ加算する。
    [[nodiscard]] Result<void> antialias_backward(
        Context &ctx,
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

    /// @brief GPU ラスタライズ結果からピクセルごとの 1 始まり三角形 ID マップを取得する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] res 出力解像度。
    /// @param[out] out_tri_id 出力三角形 ID バッファ。
    /// @param[in] opts ラスタライズ設定。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> pix2tri(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        ScalarBuffer<uint32_t> &out_tri_id,
        const RasterizeOptions &opts = {});

    [[nodiscard]] Result<void> pix2tri(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        ScalarBuffer<uint32_t> &out_tri_id,
        const RasterizeOptions &opts = {});

    /// @brief GPU ラスタライズ結果からピクセルごとの NDC 深度マップを取得する。
    /// @param[in,out] ctx 有効な D3D12 コンテキスト。
    /// @param[in] mesh 入力三角形メッシュビュー。
    /// @param[in] mvp 4x4 モデルビュー射影行列。
    /// @param[in] res 出力解像度。
    /// @param[out] out_depth 出力深度バッファ。
    /// @param[in] opts ラスタライズ設定。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> pix2depth(
        Context &ctx,
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        ScalarBuffer<float> &out_depth,
        const RasterizeOptions &opts = {});

    [[nodiscard]] Result<void> pix2depth(
        Context &ctx,
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        ScalarBuffer<float> &out_depth,
        const RasterizeOptions &opts = {});

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで三角形 ID マップを抽出する。
    /// @param[in] geom 入力ジオメトリバッファ。
    /// @param[out] out_tri_id 出力三角形 ID バッファ。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> extract_tri_id(
        const GeometryBuffer &geom,
        ScalarBuffer<uint32_t> &out_tri_id);

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで NDC 深度マップを抽出する。
    /// @param[in] geom 入力ジオメトリバッファ。
    /// @param[out] out_depth 出力深度バッファ。
    /// @return 成功時は空の値、失敗時は `barygrad::Error`。
    [[nodiscard]] Result<void> extract_depth(
        const GeometryBuffer &geom,
        ScalarBuffer<float> &out_depth);

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで 1 チャンネル二値シルエット画像を抽出する。
    [[nodiscard]] Result<void> extract_silhouette(
        const GeometryBuffer &geom,
        ImageBuffer &out_silhouette,
        float foreground_value = 1.0f,
        float background_value = 0.0f);

    /// @brief 既存のジオメトリバッファから再ラスタライズなしで二値シルエットスカラーマップを抽出する。
    [[nodiscard]] Result<void> extract_silhouette(
        const GeometryBuffer &geom,
        ScalarBuffer<float> &out_silhouette);

    // ── 4. GPU 常駐・バッチ対応 API ─────────────────────────────────────────

    /// @brief GPU 上に常駐する三角形メッシュのバッファビュー。
    struct GpuMeshView
    {
        const DeviceBuffer *positions = nullptr;
        const DeviceBuffer *indices = nullptr;
        std::size_t num_vertices = 0;
        std::size_t num_triangles = 0;
    };

    /// @brief GPU 常駐ラスタライズ逆伝播の上流勾配バッファ群。
    struct GpuRasterizeBackwardInput
    {
        const DeviceBuffer *dL_d_uv = nullptr;
        const DeviceBuffer *dL_d_depth = nullptr;
        const DeviceBuffer *dL_d_clip_w = nullptr;
    };

    /// @brief GPU 常駐バッファで 2-pass ラスタライズを実行し `out_geom` を更新する。
    [[nodiscard]] Result<void> rasterize_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_geom,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの 2-pass ラスタライズを実行する。
    [[nodiscard]] Result<void> rasterize_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_geom,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで Pass 1（深度＋1始まり三角形IDのパッキング結果 `uint64_t`）のみを実行する。
    /// @param[in] prev_depth_id 非 null 指定時は前層キーとして参照し、`key <= prev_key` および同一 `tri_id` を棄却する。
    [[nodiscard]] Result<void> rasterize_depth_id_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_depth_id,
        const RasterizeOptions &opts = {},
        const DeviceBuffer *prev_depth_id = nullptr);

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの Pass 1 のみを実行する。
    [[nodiscard]] Result<void> rasterize_depth_id_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_depth_id,
        const RasterizeOptions &opts = {},
        const DeviceBuffer *prev_depth_id = nullptr);

    /// @brief GPU 常駐バッファで 1 層分の Depth Peeling（Pass 1 剥離＋Pass 2 ジオメトリ構築）を実行する。
    [[nodiscard]] Result<void> rasterize_peel_layer_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_geom,
        DeviceBuffer &out_depth_id,
        const DeviceBuffer *prev_depth_id = nullptr,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの 1 層分 Depth Peeling を実行する。
    [[nodiscard]] Result<void> rasterize_peel_layer_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_geom,
        DeviceBuffer &out_depth_id,
        const DeviceBuffer *prev_depth_id = nullptr,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 常駐バッファで単一コマンドリスト／バッチ内の多層 Depth Peeling を実行し `out_layers` へ書き出す。
    [[nodiscard]] Result<void> rasterize_layers_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        std::size_t num_layers,
        std::span<DeviceBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの多層 Depth Peeling を実行する。
    [[nodiscard]] Result<void> rasterize_layers_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        std::size_t num_layers,
        std::span<DeviceBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief GPU 常駐バッファで頂点属性の透視補正補間を実行する。
    [[nodiscard]] Result<void> interpolate_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        DeviceBuffer &out_image,
        float background_value = 0.0f,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの頂点属性補間を実行する。
    [[nodiscard]] Result<void> interpolate_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        DeviceBuffer &out_image,
        float background_value = 0.0f,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで 2D テクスチャサンプリングを実行する。
    [[nodiscard]] Result<void> texture_gpu(
        Context &ctx,
        const DeviceBuffer &tex,
        Resolution tex_res,
        int num_channels,
        const DeviceBuffer &uv_image,
        Resolution img_res,
        const DeviceBuffer &geom,
        DeviceBuffer &out_image,
        const TextureOptions &opts = {});

    /// @brief GPU 常駐バッファでシルエット・エッジ解析アンチエイリアスを実行する。
    [[nodiscard]] Result<void> antialias_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const DeviceBuffer &image,
        int num_channels,
        DeviceBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートのシルエット・エッジ解析アンチエイリアスを実行する。
    [[nodiscard]] Result<void> antialias_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &image,
        int num_channels,
        DeviceBuffer &out_aa,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで RGB + 深度 MSE 損失および勾配を計算する。
    /// @param[in] target_depth `RasterizeOptions::depth_mapping` 適用後の教師深度マップ（`ZeroToOne` なら `[0, 1]`、
    /// 背景画素は `RasterizeOptions::effective_background_depth()` と同値にする）。
    [[nodiscard]] Result<void> loss_mse_gpu(
        Context &ctx,
        Resolution res,
        int num_channels,
        const DeviceBuffer &pred_image,
        const DeviceBuffer &target_image,
        DeviceBuffer &out_dL_d_image,
        const DeviceBuffer *geom = nullptr,
        const DeviceBuffer *target_depth = nullptr,
        float depth_weight = 0.0f,
        DeviceBuffer *out_dL_d_depth = nullptr,
        DeviceBuffer *out_loss_scalar = nullptr);

    /// @brief GPU 常駐バッファでラスタライズ逆伝播を実行し `dL_d_positions` へ加算する。
    [[nodiscard]] Result<void> rasterize_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const GpuRasterizeBackwardInput &grad_in,
        DeviceBuffer &dL_d_positions,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートのラスタライズ逆伝播を実行する。
    [[nodiscard]] Result<void> rasterize_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const GpuRasterizeBackwardInput &grad_in,
        DeviceBuffer &dL_d_positions,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで補間逆伝播を実行する。
    [[nodiscard]] Result<void> interpolate_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        const DeviceBuffer &dL_d_image,
        DeviceBuffer *dL_d_vtx_attr,
        DeviceBuffer &dL_d_uv,
        DeviceBuffer *dL_d_clip_w = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの補間逆伝播を実行する。
    [[nodiscard]] Result<void> interpolate_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        const DeviceBuffer &dL_d_image,
        DeviceBuffer *dL_d_vtx_attr,
        DeviceBuffer &dL_d_uv,
        DeviceBuffer *dL_d_clip_w = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで補間逆伝播とラスタライズ逆伝播を単一パスで融合実行する（中間 `dL_d_uv` / `dL_d_clip_w` 不要）。
    [[nodiscard]] Result<void> interpolate_rasterize_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        const DeviceBuffer &dL_d_image,
        DeviceBuffer *dL_d_positions,
        DeviceBuffer *dL_d_vtx_attr = nullptr,
        const DeviceBuffer *dL_d_depth = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートの補間・ラスタライズ融合逆伝播を実行する。
    [[nodiscard]] Result<void> interpolate_rasterize_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &vtx_attr,
        int num_channels,
        const DeviceBuffer &dL_d_image,
        DeviceBuffer *dL_d_positions,
        DeviceBuffer *dL_d_vtx_attr = nullptr,
        const DeviceBuffer *dL_d_depth = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファでテクスチャサンプリング逆伝播を実行する。
    [[nodiscard]] Result<void> texture_backward_gpu(
        Context &ctx,
        const DeviceBuffer &tex,
        Resolution tex_res,
        int num_channels,
        const DeviceBuffer &uv_image,
        Resolution img_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &dL_d_image,
        DeviceBuffer *dL_d_tex,
        DeviceBuffer *dL_d_uv_image,
        const TextureOptions &opts = {});

    /// @brief GPU 常駐バッファでアンチエイリアス逆伝播を実行し `dL_d_positions` へ加算する。
    [[nodiscard]] Result<void> antialias_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        const DeviceBuffer &geom,
        const DeviceBuffer &image,
        int num_channels,
        const DeviceBuffer &dL_d_aa,
        DeviceBuffer &dL_d_image,
        DeviceBuffer &dL_d_positions,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファで複数カメラ・複数ビューポートのアンチエイリアス逆伝播を実行する。
    [[nodiscard]] Result<void> antialias_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        const DeviceBuffer &geom,
        const DeviceBuffer &image,
        int num_channels,
        const DeviceBuffer &dL_d_aa,
        DeviceBuffer &dL_d_image,
        DeviceBuffer &dL_d_positions,
        AntialiasMode mode = AntialiasMode::AnalyticalBlend,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐ジオメトリバッファから二値シルエット画像バッファを抽出する。
    [[nodiscard]] Result<void> extract_silhouette_gpu(
        Context &ctx,
        Resolution res,
        const DeviceBuffer &geom,
        DeviceBuffer &out_silhouette,
        float foreground_value = 1.0f,
        float background_value = 0.0f);

    /// @brief GPU 常駐ジオメトリバッファから再ラスタライズなしでスカラー深度バッファを抽出する。
    [[nodiscard]] Result<void> extract_depth_gpu(
        Context &ctx,
        Resolution res,
        const DeviceBuffer &geom,
        DeviceBuffer &out_depth);

    /// @brief GPU 常駐ジオメトリバッファから再ラスタライズなしで 1 始まり三角形 ID バッファを抽出する。
    [[nodiscard]] Result<void> extract_tri_id_gpu(
        Context &ctx,
        Resolution res,
        const DeviceBuffer &geom,
        DeviceBuffer &out_tri_id);

    /// @brief GPU 常駐ジオメトリバッファから深度 (`float`) と三角形 ID (`uint32_t`) を 1 パスで同時抽出する。
    [[nodiscard]] Result<void> extract_depth_and_tri_id_gpu(
        Context &ctx,
        Resolution res,
        const DeviceBuffer &geom,
        DeviceBuffer &out_depth,
        DeviceBuffer &out_tri_id);

    /// @brief GPU 常駐バッファから直接 1 始まり三角形 ID マップ (`uint32_t`) を生成する（Pass 2 省略）。
    [[nodiscard]] Result<void> pix2tri_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_tri_id,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファから複数カメラの 1 始まり三角形 ID マップ (`uint32_t`) を直接生成する。
    [[nodiscard]] Result<void> pix2tri_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_tri_id,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファから直接深度マップ (`float`) を生成する（Pass 2 省略）。
    [[nodiscard]] Result<void> pix2depth_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_depth,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファから複数カメラの深度マップ (`float`) を直接生成する。
    [[nodiscard]] Result<void> pix2depth_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_depth,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファから 1 回のパス1ラスタライズ＋展開で深度マップと1始まり三角形IDマップを同時生成する。
    [[nodiscard]] Result<void> pix2depth_and_tri_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        DeviceBuffer &out_depth,
        DeviceBuffer &out_tri_id,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファから複数カメラの深度マップと1始まり三角形IDマップを同時生成する。
    [[nodiscard]] Result<void> pix2depth_and_tri_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        DeviceBuffer &out_depth,
        DeviceBuffer &out_tri_id,
        DeviceBuffer *scratch_depth_id = nullptr,
        const RasterizeOptions &opts = {});

    /// @brief GPU 常駐バッファ上のパラメータを Adam で 1 ステップ更新する。
    [[nodiscard]] Result<void> adam_step_gpu(
        Context &ctx,
        DeviceBuffer &params,
        DeviceBuffer &grads,
        DeviceBuffer &exp_avg,
        DeviceBuffer &exp_avg_sq,
        std::size_t num_floats,
        uint64_t step_1based,
        const AdamOptions &opts = {},
        float lr_override = -1.0f,
        bool zero_grad = true);

    // ── 5. 損失・正則化・UniformAdam ───────────────────────────────────────

    /// @brief GPU 常駐の重み付き複合損失（画像・深度・シルエット）の入力バッファ群。
    struct GpuCompositeLossInput
    {
        Resolution resolution{};
        int image_channels = 0;
        const DeviceBuffer *pred_image = nullptr;
        const DeviceBuffer *target_image = nullptr;
        const DeviceBuffer *geom = nullptr;
        /// @brief 教師深度マップ（`RasterizeOptions::depth_mapping` 適用後の値、`ZeroToOne` なら `[0, 1]`、
        /// 背景画素は `RasterizeOptions::effective_background_depth()` と同値）。
        const DeviceBuffer *target_depth = nullptr;
        const DeviceBuffer *pred_silhouette = nullptr;
        const DeviceBuffer *target_silhouette = nullptr;
    };

    /// @brief GPU 常駐の重み付き複合損失における勾配出力先バッファ群。
    struct GpuCompositeLossGradOutput
    {
        DeviceBuffer *dL_d_image = nullptr;
        DeviceBuffer *dL_d_depth = nullptr;
        DeviceBuffer *dL_d_silhouette = nullptr;
    };

    /// @brief GPU 常駐バッファで単一テンソル対の L1 / L2 損失と勾配を計算する。
    [[nodiscard]] Result<void> loss_gpu(
        Context &ctx,
        Resolution res,
        int num_channels,
        const DeviceBuffer &pred,
        const DeviceBuffer &target,
        DeviceBuffer *out_grad,
        DeviceBuffer *out_loss_scalar = nullptr,
        LossKind kind = LossKind::L2,
        LossDenominator denominator = LossDenominator::AllPixels,
        float weight = 1.0f,
        const DeviceBuffer *geom = nullptr,
        bool foreground_only = false);

    /// @brief ホスト入出力で D3D12 による単一テンソル対の L1 / L2 損失と勾配を計算する。
    [[nodiscard]] Result<float> loss(
        Context &ctx,
        Resolution res,
        int num_channels,
        std::span<const float> pred,
        std::span<const float> target,
        std::span<float> out_grad = {},
        LossKind kind = LossKind::L2,
        LossDenominator denominator = LossDenominator::AllPixels,
        float weight = 1.0f,
        const GeometryBuffer *geom = nullptr,
        bool foreground_only = false);

    /// @brief GPU 常駐バッファで画像・深度・シルエットの重み付き複合損失と各勾配を計算する。
    [[nodiscard]] Result<void> composite_loss_gpu(
        Context &ctx,
        const GpuCompositeLossInput &in,
        const CompositeLossOptions &opts,
        GpuCompositeLossGradOutput out_grad = {},
        DeviceBuffer *out_loss_scalar = nullptr);

    /// @brief ホスト入出力で D3D12 による重み付き複合損失（画像・深度・シルエット）を計算する。
    [[nodiscard]] Result<float> composite_loss(
        Context &ctx,
        const cpu::CompositeLossInput &in,
        const CompositeLossOptions &opts,
        cpu::CompositeLossGradOutput out_grad = {});

    /// @brief GPU 常駐バッファ上の頂点座標列に対して対称グラフラプラシアン `L = D - A` を乗算する。
    [[nodiscard]] Result<void> multiply_graph_laplacian_gpu(
        Context &ctx,
        std::size_t num_vertices,
        const DeviceBuffer &vtx2idx_offset,
        const DeviceBuffer &idx2vtx,
        const DeviceBuffer &in_vec3,
        DeviceBuffer &out_vec3);

    /// @brief GPU 上に CSR 隣接構造と初期ラプラシアン `L(V_0)` を常駐保持するラプラシアン正則化器。
    class GpuLaplacianRegularizer
    {
    public:
        [[nodiscard]] static Result<GpuLaplacianRegularizer> create(
            Context &ctx,
            const MeshView &initial_mesh);

        GpuLaplacianRegularizer() noexcept;
        ~GpuLaplacianRegularizer();
        GpuLaplacianRegularizer(GpuLaplacianRegularizer &&) noexcept;
        GpuLaplacianRegularizer &operator=(GpuLaplacianRegularizer &&) noexcept;
        GpuLaplacianRegularizer(const GpuLaplacianRegularizer &) = delete;
        GpuLaplacianRegularizer &operator=(const GpuLaplacianRegularizer &) = delete;

        [[nodiscard]] std::size_t num_vertices() const noexcept;
        [[nodiscard]] float initial_surface_area() const noexcept;
        [[nodiscard]] bool valid() const noexcept;

        /// @brief GPU 常駐バッファで損失と勾配を計算し、`dL_d_positions`（`float` ビットキャスト `uint32_t` 配列）へ加算（`+=`）する。
        [[nodiscard]] Result<void> forward_backward_gpu(
            Context &ctx,
            const DeviceBuffer &d_positions,
            DeviceBuffer *d_dL_d_positions = nullptr,
            const LaplacianRegularizerOptions &opts = {},
            DeviceBuffer *out_loss_scalar = nullptr,
            bool accumulate_scalar_loss = false) const;

        /// @brief ホスト入出力で D3D12 によるラプラシアン正則化損失および勾配加算を実行する。
        [[nodiscard]] Result<float> forward_backward(
            Context &ctx,
            std::span<const float> positions,
            std::span<float> dL_d_positions = {},
            const LaplacianRegularizerOptions &opts = {}) const;

    private:
        struct Impl;
        explicit GpuLaplacianRegularizer(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

    /// @brief GPU 常駐バッファで各三角形の非正規化外積法線 `n_t = (p1 - p0) x (p2 - p0)` を計算する。
    [[nodiscard]] Result<void> tri_normals_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        DeviceBuffer &out_normals);

    /// @brief GPU 常駐バッファで非正規化面法線勾配を `dL_d_positions` へ加算逆伝播する。
    [[nodiscard]] Result<void> tri_normals_backward_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        const DeviceBuffer &dL_d_normals,
        DeviceBuffer &dL_d_positions);

    /// @brief ホスト入出力で D3D12 による非正規化面法線計算を実行する。
    [[nodiscard]] Result<void> tri_normals(
        Context &ctx,
        const MeshView &mesh,
        std::span<float> out_normals);

    /// @brief ホスト入出力で D3D12 による非正規化面法線逆伝播を実行する。
    [[nodiscard]] Result<void> tri_normals_backward(
        Context &ctx,
        const MeshView &mesh,
        std::span<const float> dL_d_normals,
        std::span<float> dL_d_positions);

    /// @brief GPU 上に初期単位面法線 `u_t^(0)` と有効マスクを常駐保持する面法線正則化器。
    class GpuNormalRegularizer
    {
    public:
        [[nodiscard]] static Result<GpuNormalRegularizer> create(
            Context &ctx,
            const MeshView &initial_mesh,
            float init_eps = 1e-12f);

        GpuNormalRegularizer() noexcept;
        ~GpuNormalRegularizer();
        GpuNormalRegularizer(GpuNormalRegularizer &&) noexcept;
        GpuNormalRegularizer &operator=(GpuNormalRegularizer &&) noexcept;
        GpuNormalRegularizer(const GpuNormalRegularizer &) = delete;
        GpuNormalRegularizer &operator=(const GpuNormalRegularizer &) = delete;

        [[nodiscard]] std::size_t num_vertices() const noexcept;
        [[nodiscard]] std::size_t num_triangles() const noexcept;
        [[nodiscard]] bool valid() const noexcept;

        /// @brief GPU 常駐バッファで単位面法線正則化の損失と勾配を計算し、`dL_d_positions` へ原子加算する。
        [[nodiscard]] Result<void> forward_backward_gpu(
            Context &ctx,
            const DeviceBuffer &d_positions,
            DeviceBuffer *d_dL_d_positions = nullptr,
            const NormalRegularizerOptions &opts = {},
            DeviceBuffer *out_loss_scalar = nullptr,
            bool accumulate_scalar_loss = false) const;

        /// @brief ホスト入出力で D3D12 による単位面法線正則化を実行する。
        [[nodiscard]] Result<float> forward_backward(
            Context &ctx,
            std::span<const float> positions,
            std::span<float> dL_d_positions = {},
            const NormalRegularizerOptions &opts = {}) const;

    private:
        struct Impl;
        explicit GpuNormalRegularizer(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

    /// @brief GPU 上の UniformAdam 内部状態バッファ（32 バイト = `8 * uint32_t`）の必要サイズ。
    inline constexpr std::size_t kUniformAdamStateBytes = 8 * sizeof(uint32_t);

    /// @brief UniformAdam GPU 状態バッファから読み出した診断・進行状態。
    struct UniformAdamStateInfo
    {
        uint32_t step_count = 0;
        uint32_t skipped_steps = 0;
    };

    /// @brief ゼロ初期化済み UniformAdam GPU 状態バッファ（32 バイト）を生成する。
    [[nodiscard]] Result<DeviceBuffer> create_uniform_adam_state_gpu(Context &ctx);

    /// @brief UniformAdam GPU 状態バッファから現在の `step_count` と `skipped_steps` を読み出す。
    [[nodiscard]] Result<UniformAdamStateInfo> read_uniform_adam_state(
        Context &ctx,
        const DeviceBuffer &state_buf);

    /// @brief GPU 常駐バッファ上のパラメータを UniformAdam で 1 ステップ更新する。
    [[nodiscard]] Result<void> uniform_adam_step_gpu(
        Context &ctx,
        DeviceBuffer &params,
        DeviceBuffer &grads,
        DeviceBuffer &g1,
        DeviceBuffer &g2,
        DeviceBuffer &state_buf,
        std::size_t num_floats,
        const UniformAdamOptions &opts = {},
        float lr_override = -1.0f,
        bool zero_grad = true);

    /// @brief GPU 上で各三角形面積の 1/3 を 3 頂点へ加算し頂点面積を求める。
    [[nodiscard]] Result<void> vertex_areas_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        DeviceBuffer &out_areas);

    /// @brief ホスト入出力で D3D12 による頂点面積計算を実行する。
    [[nodiscard]] Result<void> vertex_areas(
        Context &ctx,
        const MeshView &mesh,
        std::span<float> out_areas);

    /// @brief GPU 上で頂点面積から適応正則化半径 `max(sqrt(area_v) * scale, min_radius)` を計算する。
    [[nodiscard]] Result<void> adaptive_vertex_radii_gpu(
        Context &ctx,
        const GpuMeshView &mesh,
        float scale,
        DeviceBuffer &out_radii,
        float min_radius = 1e-7f);

    /// @brief ホスト入出力で D3D12 による適応正則化半径計算を実行する。
    [[nodiscard]] Result<void> adaptive_vertex_radii(
        Context &ctx,
        const MeshView &mesh,
        float scale,
        std::span<float> out_radii,
        float min_radius = 1e-7f);

    /// @brief GPU 常駐バッファ上で正則化 3 次元弾性グリーン関数フィルター（総当たり版）を適用する。
    [[nodiscard]] Result<void> elastic_filter_gpu(
        Context &ctx,
        std::size_t num_sources,
        const DeviceBuffer &source_positions,
        std::size_t num_queries,
        const DeviceBuffer &query_positions,
        const DeviceBuffer &in_rhs,
        DeviceBuffer &out_lhs,
        const ElasticFilterOptions &opts = {},
        const DeviceBuffer *source_radii = nullptr,
        const DeviceBuffer *source_component_ids = nullptr,
        const DeviceBuffer *query_component_ids = nullptr);

    /// @brief GPU 常駐バッファ上で自己メッシュ（`query == source`）に対する弾性フィルターを適用する。
    [[nodiscard]] Result<void> elastic_filter_gpu(
        Context &ctx,
        std::size_t num_vertices,
        const DeviceBuffer &positions,
        const DeviceBuffer &in_rhs,
        DeviceBuffer &out_lhs,
        const ElasticFilterOptions &opts = {},
        const DeviceBuffer *source_radii = nullptr,
        const DeviceBuffer *component_ids = nullptr);

    /// @brief ホスト入出力で D3D12 による弾性グリーン関数フィルター（総当たり版）を実行する。
    [[nodiscard]] Result<void> elastic_filter(
        Context &ctx,
        std::span<const float> source_positions,
        std::span<const float> query_positions,
        std::span<const float> in_rhs,
        std::span<float> out_lhs,
        const ElasticFilterOptions &opts = {},
        std::span<const float> source_radii = {},
        std::span<const uint32_t> source_component_ids = {},
        std::span<const uint32_t> query_component_ids = {});

    /// @brief ホスト入出力で自己メッシュに対する D3D12 弾性フィルターを実行する。
    [[nodiscard]] Result<void> elastic_filter(
        Context &ctx,
        std::span<const float> positions,
        std::span<const float> in_rhs,
        std::span<float> out_lhs,
        const ElasticFilterOptions &opts = {},
        std::span<const float> source_radii = {},
        std::span<const uint32_t> component_ids = {});

    /// @brief LBVH・モートン木・多重極作業バッファを GPU 上に保持し最大 10M 頂点規模まで高速実行する D3D12 弾性フィルター。
    class GpuElasticFilter
    {
    public:
        /// @brief 空の GPU 弾性フィルター作業オブジェクトを生成する。
        [[nodiscard]] static Result<GpuElasticFilter> create(Context &ctx);

        GpuElasticFilter() noexcept;
        ~GpuElasticFilter();
        GpuElasticFilter(GpuElasticFilter &&) noexcept;
        GpuElasticFilter &operator=(GpuElasticFilter &&) noexcept;
        GpuElasticFilter(const GpuElasticFilter &) = delete;
        GpuElasticFilter &operator=(const GpuElasticFilter &) = delete;

        [[nodiscard]] bool valid() const noexcept;

        /// @brief 指定した最大ソース数・クエリ数に必要な GPU 作業バッファを事前確保する。
        [[nodiscard]] Result<void> reserve(std::size_t max_sources, std::size_t max_queries = 0);

        /// @brief 保持している GPU LBVH トポロジを無効化し、次回適用時に再構築させる。
        void invalidate_topology() noexcept;

        /// @brief 直近実行時の LBVH ノード数・VRAM 作業領域サイズ・再構築統計を取得する。
        [[nodiscard]] ElasticFilterStats stats() const noexcept;

        /// @brief GPU 常駐バッファ間で弾性フィルターを適用する（総当たり / Barnes-Hut / FMM）。
        [[nodiscard]] Result<void> apply_gpu(
            Context &ctx,
            std::size_t num_sources,
            const DeviceBuffer &source_positions,
            std::size_t num_queries,
            const DeviceBuffer &query_positions,
            const DeviceBuffer &in_rhs,
            DeviceBuffer &out_lhs,
            const ElasticFilterOptions &opts = {},
            const DeviceBuffer *source_radii = nullptr,
            const DeviceBuffer *source_component_ids = nullptr,
            const DeviceBuffer *query_component_ids = nullptr);

        /// @brief 自己メッシュ（`query == source`）に対する GPU 常駐弾性フィルター適用。
        [[nodiscard]] Result<void> apply_gpu(
            Context &ctx,
            std::size_t num_vertices,
            const DeviceBuffer &positions,
            const DeviceBuffer &in_rhs,
            DeviceBuffer &out_lhs,
            const ElasticFilterOptions &opts = {},
            const DeviceBuffer *source_radii = nullptr,
            const DeviceBuffer *component_ids = nullptr);

        /// @brief ホスト入出力で再利用可能 GPU 弾性フィルターを実行する。
        [[nodiscard]] Result<void> apply(
            Context &ctx,
            std::span<const float> source_positions,
            std::span<const float> query_positions,
            std::span<const float> in_rhs,
            std::span<float> out_lhs,
            const ElasticFilterOptions &opts = {},
            std::span<const float> source_radii = {},
            std::span<const uint32_t> source_component_ids = {},
            std::span<const uint32_t> query_component_ids = {});

        /// @brief 自己メッシュに対するホスト入出力版。
        [[nodiscard]] Result<void> apply(
            Context &ctx,
            std::span<const float> positions,
            std::span<const float> in_rhs,
            std::span<float> out_lhs,
            const ElasticFilterOptions &opts = {},
            std::span<const float> source_radii = {},
            std::span<const uint32_t> component_ids = {});

        /// @cond INTERNAL
        struct Impl;
        [[nodiscard]] Impl *impl() noexcept { return impl_.get(); }
        [[nodiscard]] const Impl *impl() const noexcept { return impl_.get(); }
        /// @endcond

    private:
        explicit GpuElasticFilter(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

} // namespace barygrad::d3d12
