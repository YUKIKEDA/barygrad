// SPDX-License-Identifier: MIT
/// @file optimizer.hpp
/// @brief 単一 D3D12 コマンドリスト上で N イテレーションのメッシュ最適化を実行する `barygrad::d3d12::Optimizer`。
/// @details イテレーション間の CPU-GPU 同期や PCIe リードバックを排除し、
/// 事前投影 -> ラスタライズ -> 融合 AA/Loss -> 融合逆伝播 -> Adam 更新を GPU 内で完結させる。

#pragma once

#include "barygrad/d3d12/context.hpp"
#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace barygrad::d3d12
{

    /// @brief D3D12 GPU タイムスタンプクエリで計測した 1 パスあたりの実行時間。
    struct PassTiming
    {
        std::string name;    ///< コンピュートパス名（例: `"RasterizeGeomInterp"`）。
        double gpu_ms = 0.0; ///< 1 イテレーションあたりの平均 GPU 実行時間 [ms]。
    };

    /// @brief GPU 完結型の微分可能レンダリング頂点オプティマイザ（バイアス補正付き Adam）。
    /// @details 1 回の @ref run 呼び出しで指定回数分の順伝播・損失計算・逆伝播・Adam 頂点更新を
    /// 単一の D3D12 コマンドリストに記録して実行する。
    class Optimizer
    {
    public:
        /// @brief 指定解像度および属性チャンネル数向けのオプティマイザを生成する。
        /// @param[in,out] ctx 有効な D3D12 コンテキスト（本オブジェクトより長寿命である必要がある）。
        /// @param[in] res レンダリング解像度。
        /// @param[in] attr_channels 頂点属性のチャンネル数（既定は 3）。
        /// @return 初期化済み `Optimizer`、または失敗時は `barygrad::Error`。
        [[nodiscard]] static Result<Optimizer> create(Context &ctx, Resolution res, int attr_channels = 3);

        /// @brief 所有する GPU バッファを解放する。
        ~Optimizer();

        /// @brief ムーブコンストラクタ。
        Optimizer(Optimizer &&) noexcept;

        /// @brief ムーブ代入演算子。
        Optimizer &operator=(Optimizer &&) noexcept;

        Optimizer(const Optimizer &) = delete;
        Optimizer &operator=(const Optimizer &) = delete;

        /// @brief Adam のハイパーパラメータ（`lr`, `beta1`, `beta2`, `eps`）を設定する。
        /// @param[in] opts Adam ハイパーパラメータ。
        void set_adam_options(const AdamOptions &opts) noexcept;

        /// @brief シルエット境界勾配の計算モード（`AnalyticalBlend` / `EdgeGradPassthrough`）を設定する。
        void set_antialias_mode(AntialiasMode mode) noexcept;

        /// @brief Adam の 1 次・2 次モーメントバッファおよびステップカウンタを 0 にリセットする。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> reset_state();

        /// @brief 最適化対象の初期メッシュ・頂点属性・カメラ行列を GPU バッファへ転送する。
        /// @param[in] mesh 初期メッシュビュー。
        /// @param[in] vtx_attr 頂点属性ビュー（チャンネル数は `create` 時と一致すること）。
        /// @param[in] mvp 列優先 4x4 モデルビュー射影行列。
        /// @param[in] opts ラスタライズ設定。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> set_scene(
            const MeshView &mesh,
            VertexAttrView vtx_attr,
            const Mat4 &mvp,
            const RasterizeOptions &opts = {});

        /// @brief 複数カメラ・複数ビューポートで最適化する初期シーンを GPU バッファへ転送する。
        [[nodiscard]] Result<void> set_scene(
            const MeshView &mesh,
            VertexAttrView vtx_attr,
            std::span<const Mat4> mvps,
            std::span<const Viewport> viewports,
            const RasterizeOptions &opts = {});

        /// @brief 教師データとなるターゲット画像を GPU へ転送する。
        /// @param[in] target_image ターゲット画像データ（要素数は `H * W * attr_channels`）。
        /// @return 成功時は空の値、サイズ不一致や転送失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> set_target_image(std::span<const float> target_image);

        /// @brief 教師データとなるターゲット深度マップおよび損失重みを設定する。
        /// @param[in] target_depth ターゲット NDC 深度配列（要素数は `H * W`）。
        /// @param[in] depth_weight 深度 MSE 損失の重み係数（`0.0f` で深度損失を無効化）。
        /// @return 成功時は空の値、サイズ不一致や転送失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> set_target_depth(std::span<const float> target_depth, float depth_weight = 1.0f);

        /// @brief 指定イテレーション数だけ GPU 上で Adam 頂点更新を実行する。
        /// @param[in] num_iterations 実行する反復回数。
        /// @param[in] learning_rate 学習率（0 以下の場合は @ref AdamOptions::lr を使用）。
        /// @return 最終イテレーションの損失値、または失敗時は `barygrad::Error`。
        [[nodiscard]] Result<float> run(int num_iterations, float learning_rate = -1.0f);

        /// @brief D3D12 GPU タイムスタンプクエリを用いて各コンピュートパスの実行時間内訳を計測する。
        /// @param[in] num_iterations 計測・平均化する反復回数（1 以上）。
        /// @param[in] learning_rate 学習率（0 以下の場合は @ref AdamOptions::lr を使用）。
        /// @return 各パスの平均 GPU 実行時間リスト、または失敗時は `barygrad::Error`。
        [[nodiscard]] Result<std::vector<PassTiming>> profile(int num_iterations = 10, float learning_rate = -1.0f);

        /// @brief 最適化後の頂点座標を GPU からホストメモリへ読み戻す。
        /// @param[out] out_positions 読み戻し先スパン（要素数は `3 * num_vertices`）。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> read_positions(std::span<float> out_positions) const;

    private:
        struct Impl;
        explicit Optimizer(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

} // namespace barygrad::d3d12
