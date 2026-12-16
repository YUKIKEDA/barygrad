// SPDX-License-Identifier: MIT
/// @file ops.hpp
/// @brief Direct3D 12 バックエンド（`barygrad::d3d12`）の微分可能ラスタライズ演算 API。
/// @details `barygrad::cpu` と同一の数学的仕様・入出力レイアウトを持ち、
/// 2-pass 64-bit `InterlockedMin` ラスタライズと lock-free CAS 浮動小数点原子加算を用いて GPU 実行する。

#pragma once

#include "barygrad/d3d12/buffer.hpp"
#include "barygrad/d3d12/context.hpp"
#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"

#include <cstdint>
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

} // namespace barygrad::d3d12
