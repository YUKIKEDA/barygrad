// SPDX-License-Identifier: MIT
/// @file optimizer.hpp
/// @brief 単一 D3D12 コマンドリスト上で N イテレーションのメッシュ最適化を実行する `barygrad::d3d12::Optimizer`。
/// @details イテレーション間の CPU-GPU 同期や PCIe リードバックを排除し、
/// 事前投影 -> ラスタライズ -> 融合 AA/Loss -> 正則化 -> 勾配フィルタ -> パラメータ更新を GPU 内で完結させる。

#pragma once

#include "barygrad/d3d12/buffer.hpp"
#include "barygrad/d3d12/context.hpp"
#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace barygrad::d3d12
{

    /// @brief D3D12 GPU タイムスタンプクエリで計測した 1 パスあたりの実行時間。
    /// @note `update_substeps >= 2` のとき、`GradientFilter`（`ElasticFilter` / `CustomGradientFilter`）および
    /// `ParameterUpdate`（`VertexUpdate` / `UniformAdam` / `CustomParameterUpdate`）の各項目は
    /// 1 イテレーション内の全サブステップ分を合計した GPU 実行時間 [ms] を報告する。
    struct PassTiming
    {
        std::string name;         ///< コンピュートパス名（例: `"RasterizeGeomInterp"`）。
        double gpu_ms = 0.0;      ///< 1 イテレーションあたりの平均 GPU 実行時間 [ms]。
        double total_gpu_ms = 0.0;///< 計測対象全イテレーションの合計 GPU 実行時間 [ms]。
        double min_gpu_ms = 0.0;  ///< 最小イテレーション GPU 実行時間 [ms]。
        double max_gpu_ms = 0.0;  ///< 最大イテレーション GPU 実行時間 [ms]。
    };

    /// @brief 1 イテレーション分の損失項内訳（スカラー値）。
    struct LossBreakdown
    {
        float total = 0.0f;
        float image = 0.0f;
        float depth = 0.0f;
        float silhouette = 0.0f;
        float laplacian = 0.0f;
        float normal = 0.0f;
    };

    /// @brief 指定イテレーションで読み戻された最適化スナップショット。
    struct IterationSnapshot
    {
        int iteration = 0;            ///< 0 始まりのイテレーション番号。
        float loss = 0.0f;            ///< 当該イテレーションの総損失。
        Resolution resolution{};      ///< レンダリング解像度。
        int attr_channels = 0;        ///< 頂点属性チャンネル数。
        std::size_t num_vertices = 0; ///< メッシュ頂点数。
        std::vector<float> positions; ///< パラメータ更新後の頂点座標（`3 * num_vertices`）。
        std::vector<float> depth;     ///< 順伝播深度マップ（`H * W`、多層時は第 0 層）。
        uint32_t num_depth_layers = 0;///< スナップショットに格納された多層深度の層数（単層・非取得時は `0`）。
        std::vector<float> depth_layers; ///< 順伝播多層深度マップ（`num_depth_layers * H * W`）。
        std::vector<float> image;     ///< 順伝播レンダリング画像（`H * W * C`）。
        std::vector<float> silhouette;///< 順伝播シルエットマップ（`H * W`）。
    };

    /// @brief 進捗スナップショット受信コールバック（`false` を返すと次イテレーション以降を中断）。
    using ProgressCallback = std::function<bool(const IterationSnapshot &)>;

    /// @brief `Optimizer::run` の途中経過記録・スナップショット・段階別 GPU 計測オプション。
    struct RunOptions
    {
        float learning_rate = -1.0f;          ///< 学習率（0 以下の場合は設定済み `lr` を使用）。
        bool record_loss_history = false;     ///< 毎イテレーションの総損失を GPU へ記録して取得する。
        bool record_loss_breakdown = false;   ///< 毎イテレーションの損失項内訳を記録して取得する。
        bool measure_stage_timings = false;   ///< 各処理段階の GPU タイムスタンプ計測を有効化する。
        int snapshot_interval = 0;            ///< スナップショット読み戻し間隔（`> 0` で毎 N 回、`1` で毎回）。
        bool snapshot_include_last = false;   ///< 最終イテレーションを強制的にスナップショットに含める。
        std::vector<int> snapshot_iterations{};///< スナップショットを取得する明示的な 0 始まり反復番号群。
        bool capture_positions = false;       ///< スナップショットに更新後頂点座標を含める。
        bool capture_depth = false;           ///< スナップショットに深度画像を含める。
        bool capture_image = false;           ///< スナップショットにカラー属性画像を含める。
        bool capture_silhouette = false;      ///< スナップショットにシルエット画像を含める。
    };

    /// @brief `Optimizer::run(num_iterations, options, ...)` の実行結果。
    struct RunResult
    {
        float final_loss = 0.0f;
        int iterations_completed = 0;
        double total_gpu_ms = 0.0;
        std::vector<float> loss_history{};
        std::vector<LossBreakdown> loss_breakdown_history{};
        std::vector<IterationSnapshot> snapshots{};
        std::vector<PassTiming> stage_timings{};
    };

    /// @brief `Optimizer` の処理パイプライン構成・各段階設定をまとめて表す構造体。
    struct OptimizerPipelineConfig
    {
        bool enable_render_loss = true;
        bool enable_regularizers = true;
        bool enable_gradient_filter = true;
        bool enable_parameter_update = true;
        AntialiasMode antialias_mode = AntialiasMode::AnalyticalBlend;
        CompositeLossOptions loss{};
        LaplacianRegularizerOptions laplacian{0.0f, false};
        NormalRegularizerOptions normal{0.0f, 1e-12f};
        ElasticFilterOptions elastic_filter{};
        OverCompositingOptions over_compositing{};
        OptimizerKind optimizer_kind = OptimizerKind::Adam;
        AdamOptions adam{};
        UniformAdamOptions uniform_adam{};
        /// @brief 1 イテレーションあたりの勾配フィルタ＋パラメータ更新のサブステップ数（`>= 1`, `0` はエラー）。
        uint32_t update_substeps = 1;
    };

    /// @brief `Optimizer` が GPU メモリ上に保持するバッファ群への公開参照。
    struct OptimizerGpuBuffers
    {
        DeviceBuffer *positions = nullptr;           ///< 頂点座標（`3 * num_vertices * float`）。
        const DeviceBuffer *indices = nullptr;       ///< 三角形インデックス（`3 * num_triangles * uint32_t`）。
        DeviceBuffer *vertex_attributes = nullptr;   ///< 頂点属性（`num_vertices * attr_channels * float`）。
        DeviceBuffer *position_gradients = nullptr;  ///< 頂点勾配（`3 * num_vertices * uint32_t`, atomic float bits）。
        const DeviceBuffer *geometry = nullptr;      ///< 順伝播ジオメトリバッファ（`H * W * GeometryPixel`）。
        const DeviceBuffer *image = nullptr;         ///< 順伝播最終画像バッファ（`H * W * attr_channels * float`）。
        const DeviceBuffer *silhouette = nullptr;    ///< 順伝播シルエットバッファ（`H * W * float`）。
        DeviceBuffer *loss_accumulator = nullptr;    ///< 損失アキュムレータ（`[0]=loss_bits, [1]=fg_count`）。
        Resolution resolution{};
        int attr_channels = 0;
        std::size_t num_vertices = 0;
        std::size_t num_triangles = 0;
        uint32_t substep = 0;       ///< 現在実行中の 0 始まりサブステップ番号（`PostBackward` 時は `0`）。
        uint32_t num_substeps = 1;  ///< 1 イテレーションあたりの総サブステップ数（`update_substeps`）。
    };

    /// @brief 差し替え可能な `Optimizer` 内の GPU ステージスロット。
    enum class GpuStageSlot : uint8_t
    {
        PostBackward = 0,    ///< 描画逆伝播・正則化の直後、勾配フィルタの直前。
        GradientFilter = 1,  ///< 勾配前処理フィルタ段階（設定時は組み込み弾性フィルタを置換）。
        ParameterUpdate = 2, ///< パラメータ更新段階（設定時は組み込み Adam / UniformAdam を置換）。
    };

    /// @brief GPU コマンドリスト記録中に実行されるステージ差し替えコールバック。
    using GpuStageCallback = std::function<Result<void>(Context &ctx, OptimizerGpuBuffers &buffers, int iteration)>;

    /// @brief GPU 完結型の微分可能レンダリング頂点オプティマイザ（バイアス補正付き Adam / UniformAdam）。
    /// @details 1 回の @ref run 呼び出しで指定回数分の順伝播・損失計算・正則化・逆伝播・勾配フィルタ・
    /// パラメータ更新を単一の D3D12 コマンドリストへ記録して実行する。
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

        /// @brief パイプライン全体の段階有効フラグ・各段階構成を一括設定する。
        [[nodiscard]] Result<void> set_pipeline_config(const OptimizerPipelineConfig &config);

        /// @brief 現在のパイプライン構成スナップショットを取得する。
        [[nodiscard]] OptimizerPipelineConfig pipeline_config() const noexcept;

        /// @brief 1 イテレーションあたりの勾配フィルタ＋パラメータ更新のサブステップ数（`>= 1`）を設定する。
        [[nodiscard]] Result<void> set_update_substeps(uint32_t substeps);

        /// @brief 現在設定されているサブステップ数を取得する。
        [[nodiscard]] uint32_t update_substeps() const noexcept;

        /// @brief 指定スロットに GPU ステージ差し替えコールバックを登録する（`ctx` は自動バッチ状態）。
        void set_gpu_stage_callback(GpuStageSlot slot, GpuStageCallback callback);

        /// @brief 指定スロットの GPU ステージ差し替えコールバックを解除する。
        void clear_gpu_stage_callback(GpuStageSlot slot) noexcept;

        /// @brief すべての GPU ステージ差し替えコールバックを解除する。
        void clear_all_gpu_stage_callbacks() noexcept;

        /// @brief Adam のハイパーパラメータ（`lr`, `beta1`, `beta2`, `eps`）を設定する。
        /// @param[in] opts Adam ハイパーパラメータ。
        void set_adam_options(const AdamOptions &opts) noexcept;

        /// @brief シルエット境界勾配の計算モード（`AnalyticalBlend` / `EdgeGradPassthrough`）を設定する。
        void set_antialias_mode(AntialiasMode mode) noexcept;

        /// @brief 画像・深度・シルエットの複数損失項の種別（L1 / L2）・分母規約・重み設定を行う。
        void set_loss_options(const CompositeLossOptions &opts) noexcept;

        /// @brief 教師データとなるターゲットシルエットマップおよび損失重み・種別を設定する。
        [[nodiscard]] Result<void> set_target_silhouette(
            std::span<const float> target_silhouette,
            float silhouette_weight = 1.0f,
            LossKind kind = LossKind::L1);

        /// @brief 対称グラフラプラシアン正則化の設定（`weight > 0` で有効化）を行う。
        [[nodiscard]] Result<void> set_laplacian_options(const LaplacianRegularizerOptions &opts);

        /// @brief 単位面法線正則化の設定（`weight > 0` で有効化）を行う。
        [[nodiscard]] Result<void> set_normal_options(const NormalRegularizerOptions &opts);

        /// @brief パラメータ更新アルゴリズム（`Adam` または `UniformAdam`）を選択する。
        void set_optimizer_kind(OptimizerKind kind) noexcept;

        /// @brief `UniformAdam` のハイパーパラメータを設定する。
        void set_uniform_adam_options(const UniformAdamOptions &opts) noexcept;

        /// @brief 最適化途中で `Adam` / `UniformAdam` の学習率を動的に変更する（モーメント・ステップ数は保持）。
        void set_learning_rate(float lr) noexcept;

        /// @brief これまでに適用された更新ステップ数を取得する。
        [[nodiscard]] Result<uint64_t> read_step_count() const;

        /// @brief 非有限勾配によりスキップされたステップ数を取得する（`UniformAdam` 時）。
        [[nodiscard]] Result<uint64_t> read_skipped_steps() const;

        /// @brief 正則化 3 次元弾性グリーン関数による勾配フィルター設定を行う（`enabled = true` で有効化）。
        void set_elastic_filter_options(const ElasticFilterOptions &opts) noexcept;

        /// @brief 弾性グリーン関数フィルター用の頂点ごとの正則化半径配列を設定する。
        /// @details 空スパン `{}` を渡すとカスタム固定半径を解除し、以降 `ElasticRadiusMode::PerVertex` 時は
        /// 毎イテレーション GPU 上で頂点面積 `sqrt(area_v) * adaptive_scale` から自動更新する。
        [[nodiscard]] Result<void> set_elastic_filter_radii(std::span<const float> vertex_radii);

        /// @brief 弾性グリーン関数フィルター用の頂点連結成分 / グループ ID 配列を上書き設定する。
        /// @details 空スパン `{}` を渡すとカスタムグループ上書きを解除し、`isolate_connected_components` が
        /// `true` の場合は `set_scene` 時にメッシュから自動抽出した連結成分 ID へ戻す。
        [[nodiscard]] Result<void> set_elastic_filter_components(std::span<const uint32_t> component_ids);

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

        /// @brief 既存の正則化前計算やモーメントを保持したまま単一カメラ行列を更新する。
        [[nodiscard]] Result<void> set_camera(const Mat4 &mvp);

        /// @brief 既存の正則化前計算やモーメントを保持したまま複数カメラ・ビューポートを更新する。
        [[nodiscard]] Result<void> set_cameras(
            std::span<const Mat4> mvps,
            std::span<const Viewport> viewports);

        /// @brief 頂点座標 GPU バッファをホスト配列で上書き更新する。
        [[nodiscard]] Result<void> write_positions(std::span<const float> positions);

        /// @brief 別の GPU バッファから頂点座標をデバイス間コピーする。
        [[nodiscard]] Result<void> copy_positions_from_gpu(const DeviceBuffer &src_positions);

        /// @brief 教師データとなるターゲット画像を GPU へ転送する。
        /// @param[in] target_image ターゲット画像データ（要素数は `H * W * attr_channels`）。
        /// @return 成功時は空の値、サイズ不一致や転送失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> set_target_image(std::span<const float> target_image);

        /// @brief 教師データとなるターゲット深度マップおよび損失重みを設定する。
        /// @param[in] target_depth `RasterizeOptions::depth_mapping` 適用後の深度マップ（要素数は `H * W`）。
        /// `DepthMapping::ZeroToOne` 時は `[0, 1]`、`DepthMapping::Ndc` 時は `[-1, 1]` の値域で渡し、
        /// 背景画素は `RasterizeOptions::effective_background_depth()` と同じ値に揃えること（例: `extract_depth` の出力）。
        /// @param[in] depth_weight 深度損失の重み係数（`0.0f` で深度損失を無効化）。
        /// @return 成功時は空の値、サイズ不一致や転送失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> set_target_depth(std::span<const float> target_depth, float depth_weight = 1.0f);

        /// @brief 多層 Depth Peeling 用のターゲット深度マップ群および層別重みを設定する。
        /// @details `target_depths` は `[K, H, W]` の行優先連結配列（`K >= 1`）、`layer_weights` が空の場合は全層 `1.0f` とする。
        [[nodiscard]] Result<void> set_target_depth_layers(
            std::span<const float> target_depths,
            std::span<const float> layer_weights = {});

        /// @brief 現在構成されているターゲット深度の層数を返す（既定・単層時は `1`）。
        [[nodiscard]] uint32_t target_depth_layer_count() const noexcept;

        /// @brief 多層半透明 Front-to-Back Over 合成オプションを設定する。
        [[nodiscard]] Result<void> set_over_compositing_options(const OverCompositingOptions &opts);

        /// @brief 現在の多層半透明 Over 合成オプションを取得する。
        [[nodiscard]] OverCompositingOptions over_compositing_options() const;

        /// @brief 内部 GPU 常駐バッファ群への公開参照セットを返す。
        [[nodiscard]] OptimizerGpuBuffers gpu_buffers() noexcept;
        [[nodiscard]] DeviceBuffer &positions_buffer() noexcept;
        [[nodiscard]] const DeviceBuffer &positions_buffer() const noexcept;
        [[nodiscard]] const DeviceBuffer &indices_buffer() const noexcept;
        [[nodiscard]] DeviceBuffer &attributes_buffer() noexcept;
        [[nodiscard]] const DeviceBuffer &attributes_buffer() const noexcept;
        [[nodiscard]] DeviceBuffer &gradients_buffer() noexcept;
        [[nodiscard]] const DeviceBuffer &gradients_buffer() const noexcept;
        [[nodiscard]] const DeviceBuffer &geometry_buffer() const noexcept;
        [[nodiscard]] const DeviceBuffer &image_buffer() const noexcept;
        [[nodiscard]] const DeviceBuffer &silhouette_buffer() const noexcept;

        /// @brief 指定イテレーション数だけ GPU 上で頂点更新を実行する。
        /// @param[in] num_iterations 実行する反復回数。
        /// @param[in] learning_rate 学習率（0 以下の場合は設定済み `lr` を使用）。
        /// @return 最終イテレーションの損失値、または失敗時は `barygrad::Error`。
        [[nodiscard]] Result<float> run(int num_iterations, float learning_rate = -1.0f);

        /// @brief 損失履歴・スナップショット・段階別 GPU 計測・進捗コールバック付きで最適化する。
        [[nodiscard]] Result<RunResult> run(
            int num_iterations,
            const RunOptions &options,
            ProgressCallback on_progress = {});

        /// @brief バインディング・汎用呼び出し向けの明示名オーバーロード。
        [[nodiscard]] Result<RunResult> run_with_options(
            int num_iterations,
            const RunOptions &options = {},
            ProgressCallback on_progress = {});

        /// @brief D3D12 GPU タイムスタンプクエリを用いて各コンピュートパスの実行時間内訳を計測する。
        /// @param[in] num_iterations 計測・平均化する反復回数（1 以上）。
        /// @param[in] learning_rate 学習率（0 以下の場合は設定済み `lr` を使用）。
        /// @return 各パスの平均・合計・最小・最大 GPU 実行時間リスト、または失敗時は `barygrad::Error`。
        [[nodiscard]] Result<std::vector<PassTiming>> profile(int num_iterations = 10, float learning_rate = -1.0f);

        /// @brief 最適化後の頂点座標を GPU からホストメモリへ読み戻す。
        /// @param[out] out_positions 読み戻し先スパン（要素数は `3 * num_vertices`）。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> read_positions(std::span<float> out_positions) const;

        /// @brief 現在の頂点座標・カメラ設定で描画したスカラー深度マップをホストメモリへ読み戻す。
        [[nodiscard]] Result<void> read_depth(std::span<float> out_depth) const;

        /// @brief 現在の頂点座標・カメラ設定で多層 Depth Peeling した深度マップ群をホストメモリへ読み戻す（`num_layers * H * W`）。
        [[nodiscard]] Result<void> read_depth_layers(uint32_t num_layers, std::span<float> out_depths) const;

        /// @brief 現在の頂点座標・カメラ設定で描画した属性画像（AA 適用済み）をホストメモリへ読み戻す。
        [[nodiscard]] Result<void> read_image(std::span<float> out_image) const;

        /// @brief 現在の頂点座標・カメラ設定で描画したシルエットマップをホストメモリへ読み戻す。
        [[nodiscard]] Result<void> read_silhouette(std::span<float> out_silhouette) const;

    private:
        struct Impl;
        explicit Optimizer(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

} // namespace barygrad::d3d12
