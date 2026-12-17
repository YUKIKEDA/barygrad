// SPDX-License-Identifier: MIT
/// @file ops.hpp
/// @brief CPU バックエンド（`barygrad::cpu`）の微分可能ラスタライズ演算 API。
/// @details 外部ライブラリ非依存の標準 C++23 実装であり、ラスタライズ・透視補正補間・
/// 2D テクスチャサンプリング・シルエットアンチエイリアスの順伝播および逆伝播を提供する。

#pragma once

#include "barygrad/types.hpp"

#include <cstdint>
#include <memory>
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

    /// @brief 三角形メッシュを手前から奥へ決定論的に多層剥離（Depth Peeling）し、`num_layers` 層分のジオメトリバッファを出力する。
    /// @details 64-bit 順序保存キー比較と同一 `tri_id` 除外により薄肉内壁やクリッピング分割辺の重複ヒットを防ぐ。
    [[nodiscard]] Result<void> rasterize_layers(
        const MeshView &mesh,
        const Mat4 &mvp,
        Resolution res,
        std::size_t num_layers,
        std::span<GeometryBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief 複数カメラ行列とタイル状ビューポート矩形に対して多層ラスタライズ（Depth Peeling）を実行する。
    [[nodiscard]] Result<void> rasterize_layers(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        Resolution canvas_res,
        std::size_t num_layers,
        std::span<GeometryBuffer> out_layers,
        const RasterizeOptions &opts = make_peel_rasterize_options());

    /// @brief Y バンド CSR と前層キーを保持し、1 層ずつ順次剥離（Depth Peeling）できる CPU セッション。
    class DepthPeeler
    {
    public:
        [[nodiscard]] static Result<DepthPeeler> create(
            const MeshView &mesh,
            const Mat4 &mvp,
            Resolution res,
            const RasterizeOptions &opts = make_peel_rasterize_options());

        [[nodiscard]] static Result<DepthPeeler> create(
            const MeshView &mesh,
            std::span<const Mat4> mvps,
            std::span<const Viewport> viewports,
            Resolution canvas_res,
            const RasterizeOptions &opts = make_peel_rasterize_options());

        DepthPeeler() noexcept;
        ~DepthPeeler();
        DepthPeeler(DepthPeeler &&) noexcept;
        DepthPeeler &operator=(DepthPeeler &&) noexcept;
        DepthPeeler(const DepthPeeler &) = delete;
        DepthPeeler &operator=(const DepthPeeler &) = delete;

        [[nodiscard]] bool valid() const noexcept;
        [[nodiscard]] Resolution resolution() const noexcept;
        [[nodiscard]] std::size_t layer_index() const noexcept;

        /// @brief 次の層（手前から奥へ）を 1 層ラスタライズして `out_geom` に書き込む。
        [[nodiscard]] Result<void> next_layer(GeometryBuffer &out_geom);

    private:
        struct Impl;
        explicit DepthPeeler(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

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

    /// @brief 補間逆伝播とラスタライズ逆伝播を単一パスで融合実行し、頂点座標（および任意の属性）勾配を加算更新する。
    [[nodiscard]] Result<void> interpolate_rasterize_backward(
        const MeshView &mesh,
        const Mat4 &mvp,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        std::span<float> dL_d_positions,
        VertexAttrGradView dL_d_vtx_attr = {},
        std::span<const float> dL_d_depth = {});

    /// @brief 複数カメラの補間・ラスタライズ融合逆伝播を実行し、`dL_d_positions`（および任意の `dL_d_vtx_attr`）へ加算更新する。
    [[nodiscard]] Result<void> interpolate_rasterize_backward(
        const MeshView &mesh,
        std::span<const Mat4> mvps,
        std::span<const Viewport> viewports,
        const GeometryBuffer &geom,
        VertexAttrView vtx_attr,
        std::span<const float> dL_d_image,
        std::span<float> dL_d_positions,
        VertexAttrGradView dL_d_vtx_attr = {},
        std::span<const float> dL_d_depth = {});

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

    // ── 4. 損失関数・正則化演算 ──────────────────────────────────────────────

    /// @brief 複数損失項（画像・深度・シルエット）の重み付き合算評価への入力データ。
    struct CompositeLossInput
    {
        /// @brief 評価対象のキャンバス解像度。
        Resolution resolution{};
        /// @brief `pred_image` / `target_image` のチャンネル数。
        int image_channels = 0;
        /// @brief 予測画像スパン（`H * W * image_channels`）。画像項が無効な場合は空可。
        std::span<const float> pred_image{};
        /// @brief 教師画像スパン（`H * W * image_channels`）。画像項が無効な場合は空可。
        std::span<const float> target_image{};
        /// @brief ジオメトリバッファ（深度項、`foreground_only`、またはシルエット自動抽出時に使用）。
        const GeometryBuffer *geom = nullptr;
        /// @brief 教師深度マップ（`H * W`、`RasterizeOptions::depth_mapping` 適用後の値、`ZeroToOne` なら `[0, 1]`）。
        /// 背景画素は `RasterizeOptions::effective_background_depth()` と同じ値にする。深度項が無効な場合は空可。
        std::span<const float> target_depth{};
        /// @brief 予測シルエットマップ（`H * W`）。空かつシルエット項が有効な場合は `geom` から `0/1` 抽出する。
        std::span<const float> pred_silhouette{};
        /// @brief 教師シルエットマップ（`H * W`）。シルエット項が無効な場合は空可。
        std::span<const float> target_silhouette{};
    };

    /// @brief 複数損失項の逆伝播上流勾配の出力先スパン群。
    struct CompositeLossGradOutput
    {
        /// @brief 画像に対する勾配出力先（`H * W * image_channels`、任意）。
        std::span<float> dL_d_image{};
        /// @brief 深度に対する勾配出力先（`H * W`、任意）。
        std::span<float> dL_d_depth{};
        /// @brief シルエットに対する勾配出力先（`H * W`、任意）。
        std::span<float> dL_d_silhouette{};
    };

    /// @brief 単一テンソル対に対して L1 または L2 損失および上流勾配を計算する。
    /// @details `LossKind::L1` において `pred[k] == target[k]` の要素の勾配は厳密に `0.0f` とする。
    [[nodiscard]] Result<float> loss(
        Resolution res,
        int num_channels,
        std::span<const float> pred,
        std::span<const float> target,
        std::span<float> out_grad,
        LossKind kind = LossKind::L2,
        LossDenominator denominator = LossDenominator::AllPixels,
        float weight = 1.0f,
        const GeometryBuffer *geom = nullptr,
        bool foreground_only = false);

    /// @brief 画像・深度・シルエットの各損失項を重み付き合算し、各上流勾配を書き出す。
    [[nodiscard]] Result<float> composite_loss(
        const CompositeLossInput &in,
        const CompositeLossOptions &opts,
        CompositeLossGradOutput out_grad = {});

    /// @brief 三角形メッシュの総表面積 `sum_t 0.5 * ||(p1 - p0) x (p2 - p0)||` を計算する。
    [[nodiscard]] Result<float> mesh_surface_area(const MeshView &mesh);

    /// @brief 三角形インデックス列から無向グラフの重複・自己ループなし CSR 頂点隣接リストを構築する。
    [[nodiscard]] Result<GraphLaplacianCsr> build_graph_laplacian(
        std::size_t num_vertices,
        std::span<const uint32_t> indices);

    /// @brief 次数未正規化・対称グラフラプラシアン `L = D - A` を 3 次元頂点属性配列へ乗算する。
    /// @details `(L * in)_i = deg(i) * in_i - sum_{j in N(i)} in_j` を計算する（孤立頂点は `0`）。
    [[nodiscard]] Result<void> multiply_graph_laplacian(
        const GraphLaplacianCsr &csr,
        std::span<const float> in_vec3,
        std::span<float> out_vec3);

    /// @brief 三角形メッシュの辺接続に基づき各頂点へ 0 始まりの連結成分 ID を割り当て、連結成分数を返す。
    /// @details 連結成分 ID は各成分の最小頂点インデックス昇順で `0 .. C - 1` が振られ、孤立頂点は単独成分となる。
    [[nodiscard]] Result<std::size_t> extract_connected_components(
        const MeshView &mesh,
        std::span<uint32_t> out_component_ids);

    /// @brief 無向 CSR グラフに基づき各頂点へ 0 始まりの連結成分 ID を割り当て、連結成分数を返す。
    [[nodiscard]] Result<std::size_t> extract_connected_components(
        const GraphLaplacianCsr &csr,
        std::span<uint32_t> out_component_ids);

    /// @brief 初期形状の微分座標を保持し、局所凹凸形状を保存する CPU グラフラプラシアン正則化器。
    class LaplacianRegularizer
    {
    public:
        /// @brief 初期メッシュから CSR 隣接構造・初期ラプラシアン `L(V_0)`・初期総表面積を事前計算する。
        [[nodiscard]] static Result<LaplacianRegularizer> create(const MeshView &initial_mesh);

        [[nodiscard]] std::size_t num_vertices() const noexcept { return csr_.num_vertices; }
        [[nodiscard]] float initial_surface_area() const noexcept { return initial_area_; }
        [[nodiscard]] const GraphLaplacianCsr &csr() const noexcept { return csr_; }
        [[nodiscard]] std::span<const float> initial_laplacian() const noexcept { return initial_lap_; }

        /// @brief 損失 `(weight / denom) * ||L V - L V_0||^2` を計算し、指定時は `dL_d_positions` に勾配を加算（`+=`）する。
        [[nodiscard]] Result<float> forward_backward(
            std::span<const float> positions,
            std::span<float> dL_d_positions = {},
            const LaplacianRegularizerOptions &opts = {}) const;

    private:
        GraphLaplacianCsr csr_{};
        std::vector<float> initial_lap_{};
        float initial_area_ = 0.0f;
    };

    /// @brief 各三角形の非正規化外積法線ベクトル `n_t = (p1 - p0) x (p2 - p0)` を計算する。
    [[nodiscard]] Result<void> tri_normals(
        const MeshView &mesh,
        std::span<float> out_normals);

    /// @brief 非正規化面法線に対する上流勾配 `dL_d_normals` を頂点座標勾配 `dL_d_positions` へ加算（`+=`）逆伝播する。
    [[nodiscard]] Result<void> tri_normals_backward(
        const MeshView &mesh,
        std::span<const float> dL_d_normals,
        std::span<float> dL_d_positions);

    /// @brief 初期形状の各三角形単位面法線を保持し、退化三角形に安全な面法線正則化器。
    class NormalRegularizer
    {
    public:
        /// @brief 初期メッシュから初期単位法線 `u_t^(0)` と非退化有効マスク `w_t` を構築する。
        [[nodiscard]] static Result<NormalRegularizer> create(
            const MeshView &initial_mesh,
            float init_eps = 1e-12f);

        [[nodiscard]] std::size_t num_vertices() const noexcept { return num_vertices_; }
        [[nodiscard]] std::size_t num_triangles() const noexcept { return indices_.size() / 3; }
        [[nodiscard]] std::span<const float> initial_unit_normals() const noexcept { return u0_; }
        [[nodiscard]] std::span<const float> valid_mask() const noexcept { return valid_mask_; }
        [[nodiscard]] std::span<const uint32_t> vtx2inc_offset() const noexcept { return vtx2inc_offset_; }
        [[nodiscard]] std::span<const uint32_t> inc2tri_corner() const noexcept { return inc2tri_corner_; }

        /// @brief 損失 `(weight / (3 * T)) * sum_t w_t ||u_t - u_t^(0)||^2` を評価し、`dL_d_positions` へ勾配を加算（`+=`）する。
        [[nodiscard]] Result<float> forward_backward(
            std::span<const float> positions,
            std::span<float> dL_d_positions = {},
            const NormalRegularizerOptions &opts = {}) const;

    private:
        std::size_t num_vertices_ = 0;
        std::vector<uint32_t> indices_{};
        std::vector<float> u0_{};
        std::vector<float> valid_mask_{};
        std::vector<uint32_t> vtx2inc_offset_{};
        std::vector<uint32_t> inc2tri_corner_{};
    };

    // ── 5. 頂点面積・弾性グリーン関数空間フィルター ──────────────────────────────

    /// @brief 各三角形面積 `0.5 * ||(p1 - p0) x (p2 - p0)||` の `1/3` を 3 頂点へ加算した頂点面積を求める。
    [[nodiscard]] Result<void> vertex_areas(
        const MeshView &mesh,
        std::span<float> out_areas);

    /// @brief 頂点面積から適応正則化半径 `max(sqrt(area_v) * scale, min_radius)` を計算する。
    [[nodiscard]] Result<void> adaptive_vertex_radii(
        const MeshView &mesh,
        float scale,
        std::span<float> out_radii,
        float min_radius = 1e-7f);

    /// @brief 正則化 3 次元弾性グリーン関数（ケルビンレット）フィルターを適用する（成分分離オプション対応）。
    /// @details クエリ点 `w_i` に対し `lhs_i = sum_j K(w_i - v_j; nu, eps_j) * rhs_j` を計算する（成分 ID 指定時は一致成分のみ加算）。
    [[nodiscard]] Result<void> elastic_filter(
        std::span<const float> source_positions,
        std::span<const float> query_positions,
        std::span<const float> in_rhs,
        std::span<float> out_lhs,
        const ElasticFilterOptions &opts = {},
        std::span<const float> source_radii = {},
        std::span<const uint32_t> source_component_ids = {},
        std::span<const uint32_t> query_component_ids = {});

    /// @brief 自己メッシュ上（`wtx == vtx`）で弾性グリーン関数フィルターを適用する便利オーバーロード。
    [[nodiscard]] Result<void> elastic_filter(
        std::span<const float> positions,
        std::span<const float> in_rhs,
        std::span<float> out_lhs,
        const ElasticFilterOptions &opts = {},
        std::span<const float> source_radii = {},
        std::span<const uint32_t> component_ids = {});

    /// @brief LBVH 空間構造・モーメント作業領域を保持し反復間のトポロジ再利用に対応する CPU 弾性フィルター。
    class ElasticFilter
    {
    public:
        ElasticFilter() = default;
        ~ElasticFilter() = default;
        ElasticFilter(ElasticFilter &&) noexcept = default;
        ElasticFilter &operator=(ElasticFilter &&) noexcept = default;
        ElasticFilter(const ElasticFilter &) = delete;
        ElasticFilter &operator=(const ElasticFilter &) = delete;

        /// @brief 保持しているモートン木トポロジを破棄し、次回 `apply()` 時に強制再構築させる。
        void invalidate_topology() noexcept;

        /// @brief 直近実行時の木構造サイズ・作業メモリ・再構築統計を取得する。
        [[nodiscard]] ElasticFilterStats stats() const noexcept;

        /// @brief ソース点群・クエリ点群に対して弾性グリーン関数フィルターを適用する（成分 ID 指定時は成分外結合を遮断）。
        [[nodiscard]] Result<void> apply(
            std::span<const float> source_positions,
            std::span<const float> query_positions,
            std::span<const float> in_rhs,
            std::span<float> out_lhs,
            const ElasticFilterOptions &opts = {},
            std::span<const float> source_radii = {},
            std::span<const uint32_t> source_component_ids = {},
            std::span<const uint32_t> query_component_ids = {});

        /// @brief 自己メッシュ（`query == source`）に対する弾性フィルター適用オーバーロード。
        [[nodiscard]] Result<void> apply(
            std::span<const float> positions,
            std::span<const float> in_rhs,
            std::span<float> out_lhs,
            const ElasticFilterOptions &opts = {},
            std::span<const float> source_radii = {},
            std::span<const uint32_t> component_ids = {});

    private:
        struct Workspace
        {
            std::size_t nv = 0;
            uint32_t leaf_size = 32;
            bool cached_has_comp = false;
            uint64_t cached_comp_hash = 0;
            uint64_t call_count = 0;
            uint64_t topology_builds = 0;
            uint64_t moment_refits = 0;
            std::vector<uint64_t> src_keys;
            std::vector<uint64_t> src_keys_tmp;
            std::vector<uint32_t> src_keys32;
            std::vector<uint32_t> src_keys32_tmp;
            std::vector<uint32_t> src_perm;
            std::vector<uint32_t> src_perm_tmp;
            std::vector<uint64_t> qry_keys;
            std::vector<uint64_t> qry_keys_tmp;
            std::vector<uint32_t> qry_keys32;
            std::vector<uint32_t> qry_keys32_tmp;
            std::vector<uint32_t> qry_perm;
            std::vector<uint32_t> qry_perm_tmp;
            std::vector<uint32_t> sorted_src_comp;
            std::vector<float> sorted_px;
            std::vector<float> sorted_py;
            std::vector<float> sorted_pz;
            std::vector<float> sorted_eps;
            std::vector<float> sorted_fx;
            std::vector<float> sorted_fy;
            std::vector<float> sorted_fz;
            std::vector<uint64_t> leaf_keys;
            std::vector<uint32_t> leaf_keys32;
            std::vector<int32_t> bfs_order;
            struct Node
            {
                int32_t left = -1;
                int32_t right = -1;
                int32_t parent = -1;
                int32_t skip_next = -1;
                uint32_t start = 0;
                uint32_t count = 0;
                uint32_t comp_min = 0;
                uint32_t comp_max = 0;
                float bmin[3]{};
                float bmax[3]{};
                float center[3]{};
                float radius = 0.0f;
                float mean_eps2 = 0.0f;
                float q[3]{};
                float h[3]{};
                float m[9]{}; // 3x3 dipole tensor, row-major
            };
            std::vector<Node> nodes;
            ElasticFilterStats last_stats{};
        };
        Workspace ws_{};
    };

} // namespace barygrad::cpu
