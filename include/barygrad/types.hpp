// SPDX-License-Identifier: MIT
/// @file types.hpp
/// @brief Barygrad 全体で共有される数値型、ビュー型、バッファ型、オプション、およびエラー型。
/// @details すべての公開 API は例外を送出せず、@ref barygrad::Result を通じて成功または @ref barygrad::Error
/// を返す。行列は列優先（column-major）4x4 配列として表現される。

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace barygrad
{

    /// @brief 列優先（column-major）4x4 単精度浮動小数点行列。
    /// @details 要素 `(row, col)` は `m[col * 4 + row]` に格納される。
    using Mat4 = std::array<float, 16>;

    /// @brief 2 次元単精度浮動小数点ベクトル。
    using Vec2 = std::array<float, 2>;

    /// @brief 3 次元単精度浮動小数点ベクトル。
    using Vec3 = std::array<float, 3>;

    /// @brief 4 次元単精度浮動小数点ベクトル。
    using Vec4 = std::array<float, 4>;

    /// @brief 2 次元画像のピクセル解像度。
    struct Resolution
    {
        /// @brief 画像の横幅（ピクセル数）。1 以上が有効。
        int width = 0;
        /// @brief 画像の高さ（ピクセル数）。1 以上が有効。
        int height = 0;

        /// @brief 総ピクセル数（`width * height`）を返す。
        /// @details 無効な解像度（幅または高さが 0 以下）の場合は 0 を返す。
        /// @return 総ピクセル数。
        [[nodiscard]] constexpr std::size_t num_pixels() const noexcept
        {
            return (width > 0 && height > 0)
                       ? static_cast<std::size_t>(width) * static_cast<std::size_t>(height)
                       : 0;
        }

        /// @brief 幅・高さがともに正であるかを判定する。
        /// @return 有効な解像度であれば true。
        [[nodiscard]] constexpr bool valid() const noexcept { return width > 0 && height > 0; }
    };

    /// @brief 出力画像キャンバス内の描画先矩形領域（ピクセル単位）。
    struct Viewport
    {
        int x = 0;
        int y = 0;
        int width = 0;
        int height = 0;

        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return x >= 0 && y >= 0 && width > 0 && height > 0;
        }

        [[nodiscard]] friend constexpr bool operator==(const Viewport &, const Viewport &) noexcept = default;
    };

    /// @brief 画像行方向（Y 軸）の規約。
    enum class YDirection : uint8_t
    {
        /// @brief 行 `0` を画像下端（`ndc_y = -1`）とする（既定）。
        Up = 0,
        /// @brief 行 `0` を画像上端（`ndc_y = +1`）とする（一般的な画像ファイル / OpenCV / Direct3D テクスチャ座標系）。
        Down = 1,
    };

    /// @brief Z バッファ比較における前後判定方向。
    enum class DepthCompare : uint8_t
    {
        /// @brief 小さい深度を手前とする（既定）。
        Less = 0,
        /// @brief 大きい深度を手前とする（Reverse-Z 方式）。
        Greater = 1,
    };

    /// @brief 出力される深度値のマッピング規約。
    enum class DepthMapping : uint8_t
    {
        /// @brief NDC 深度 `ndc_z = c_z / c_w` をそのまま出力する（既定）。
        Ndc = 0,
        /// @brief `0.5 * (ndc_z + 1.0)`（`[0, 1]` 範囲）へ変換して出力する。
        ZeroToOne = 1,
    };

    /// @brief 三角形エッジ上のピクセル内外判定ルール。
    enum class FillRule : uint8_t
    {
        /// @brief 共有エッジ許容誤差 `edge_epsilon` を用いた判定（既定）。
        EdgeEpsilon = 0,
        /// @brief 二重描画・隙間を防ぐ厳密な Top-Left Fill Rule。
        TopLeft = 1,
    };

    /// @brief 透視投影における `clip.w` の前方判定・近平面クリッピング規約。
    enum class ClipWMode : uint8_t
    {
        /// @brief `clip.w > 0` をカメラ前方とする（既定・OpenGL/D3D 風）。
        Positive = 0,
        /// @brief `clip.w < 0` をカメラ前方とする。
        Negative = 1,
        /// @brief 射影行列の `(3, 2)` 成分 `m[11]` の符号から前方条件 `clip.w * m[11] < 0` を自動判定する（平行投影 `m[11] == 0` 時は `|clip.w| > 0`、近平面は `c_z - m[11] * c_w >= 0`）。
        MatrixSign = 2,
    };

    /// @brief ラスタライズおよび補間・逆伝播の幾何評価モード。
    enum class GeometryMode : uint8_t
    {
        /// @brief スクリーン空間重心座標＋`1/w` 透視補正補間（既定）。
        ScreenBarycentric = 0,
        /// @brief `inv(mvp)` から生成したピクセル光線と三角形 3D 平面との交点に基づく評価・逆伝播。
        RayPlane = 1,
    };

    /// @brief `antialias` / `antialias_backward` のシルエット処理方式。
    enum class AntialiasMode : uint8_t
    {
        /// @brief 順伝播で境界ブレンドを行い、逆伝播で代表シルエット辺へ微分を流す従来方式（既定）。
        AnalyticalBlend = 0,
        /// @brief 順伝播は入力値を変更せずそのまま出力し、逆伝播でシルエット境界エッジからのみ頂点座標へ勾配を流す方式。
        EdgeGradPassthrough = 1,
    };

    /// @brief ラスタライズ時の面カリングモード。
    enum class CullMode : uint8_t
    {
        /// @brief カリングを行わず表裏両面を描画する。
        None = 0,
        /// @brief Y-up スクリーン空間で時計回り（裏面）の三角形を除外する。
        Back,
        /// @brief Y-up スクリーン空間で反時計回り（表面）の三角形を除外する。
        Front,
    };

    /// @brief 2D テクスチャサンプリング時の補間フィルタモード。
    enum class TextureFilterMode : uint8_t
    {
        /// @brief 周囲 4 テクセルのバイリニア補間（UV 座標に対しても微分可能）。
        Bilinear = 0,
        /// @brief 最近傍 1 テクセルのサンプリング（UV 勾配は 0）。
        Nearest,
    };

    /// @brief 範囲外 UV 座標に対するテクスチャ境界アドレッシングモード。
    enum class TextureBoundaryMode : uint8_t
    {
        /// @brief 端のテクセル座標へクランプする。
        Clamp = 0,
        /// @brief `[0, 1)` 範囲へ周期的にラップする。
        Wrap,
        /// @brief 範囲外テクセルを 0 として扱う。
        Zero,
    };

    /// @brief 損失関数の誤差評価種別。
    enum class LossKind : uint8_t
    {
        /// @brief 二乗誤差 `(pred - target)^2`。
        L2 = 0,
        /// @brief 絶対誤差 `|pred - target|`（誤差 0 での劣勾配は厳密に `0.0f`）。
        L1 = 1,
    };

    /// @brief 損失のリダクション（平均・総和）に用いる分母の規約。
    enum class LossDenominator : uint8_t
    {
        /// @brief 画像全体の総ピクセル数 `width * height` で割る（多チャンネル時はチャンネル和に対する画素平均）。
        AllPixels = 0,
        /// @brief 画像全体の総要素数 `width * height * num_channels` で割る。
        AllElements = 1,
        /// @brief 有効前景ピクセル数 `count(tri_id != 0)` で割る。
        ForegroundPixels = 2,
        /// @brief 正規化を行わず総和のまま返す（分母 `1.0`）。
        Sum = 3,
    };

    /// @brief 個別損失項（画像・深度・シルエット等）の評価設定。
    struct LossTermConfig
    {
        /// @brief この損失項を有効化するかどうか。
        bool enabled = false;
        /// @brief 誤差種別（`L2` または `L1`）。
        LossKind kind = LossKind::L2;
        /// @brief リダクションの分母規約。
        LossDenominator denominator = LossDenominator::AllPixels;
        /// @brief 損失および上流勾配に掛ける非負の重み係数。
        float weight = 1.0f;
        /// @brief `true` の場合、背景画素（`tri_id == 0`）の損失・勾配寄与を `0` とする。
        bool foreground_only = false;
    };

    /// @brief 画像・深度・シルエットの複数損失項を重み付き合算するための設定。
    struct CompositeLossOptions
    {
        /// @brief カラー／属性画像に対する損失項。
        LossTermConfig image{true, LossKind::L2, LossDenominator::AllPixels, 1.0f, false};
        /// @brief 深度マップに対する損失項。
        LossTermConfig depth{false, LossKind::L2, LossDenominator::AllPixels, 0.0f, true};
        /// @brief シルエット画像に対する損失項。
        LossTermConfig silhouette{false, LossKind::L1, LossDenominator::AllPixels, 0.0f, false};
    };

    /// @brief メッシュの無向頂点隣接関係を表す CSR（Compressed Sparse Row）表現。
    struct GraphLaplacianCsr
    {
        /// @brief メッシュの頂点数 `V`。
        std::size_t num_vertices = 0;
        /// @brief 長さ `V + 1` の行オフセット配列（頂点 `i` の隣接範囲は `[vtx2idx_offset[i], vtx2idx_offset[i + 1])`）。
        std::vector<uint32_t> vtx2idx_offset;
        /// @brief 隣接頂点インデックス列（自己ループ・重複辺なし、昇順格納）。
        std::vector<uint32_t> idx2vtx;
    };

    /// @brief 対称グラフラプラシアン正則化の設定。
    struct LaplacianRegularizerOptions
    {
        /// @brief 正則化損失の重み係数（非負）。
        float weight = 1.0f;
        /// @brief `true` の場合、初期メッシュ総表面積で割ってスケール不変な正則化項にする。
        bool normalize_by_initial_area = false;
    };

    /// @brief 三角形単位面法線正則化の設定。
    struct NormalRegularizerOptions
    {
        /// @brief 正則化損失の重み係数（非負）。
        float weight = 1.0f;
        /// @brief 非正規化法線ノルムの下限クランプ閾値（ゼロ除算防止用、`> 0`）。
        float eps = 1e-12f;
    };

    /// @brief 3次元弾性グリーン関数フィルターにおける正則化半径の指定方式。
    enum class ElasticRadiusMode : uint8_t
    {
        /// @brief 全ソース点に共通の固定正則化半径 `fixed_radius` を使用する。
        Fixed = 0,
        /// @brief ソース頂点ごとの配列 `source_radii`（または頂点面積由来の適応半径）を使用する。
        PerVertex = 1,
    };

    /// @brief 3次元弾性グリーン関数フィルターの計算手法。
    enum class ElasticFilterMethod : uint8_t
    {
        /// @brief O(N_w * N_v) の総当たり直接評価。
        BruteForce = 0,
        /// @brief 63 bit モートン木（クラスタ LBVH）とスタックレス走査による Barnes-Hut 近似評価。
        BarnesHut = 1,
        /// @brief クラスタ間 M2L 局所 1 次テイラー展開・L2P・近傍 P2P を組み合わせた高速多重極法（FMM）。
        FastMultipole = 2,
        /// @brief 頂点数・ペア数に応じて `BruteForce` と `FastMultipole` を自動選択する（既定）。
        Auto = 3,
    };

    /// @brief 正則化 3 次元弾性グリーン関数（ケルビンレット）勾配フィルターの設定。
    struct ElasticFilterOptions
    {
        /// @brief オプティマイザ内で弾性グリーン関数勾配フィルターを有効化する（既定は `false`）。
        bool enabled = false;
        /// @brief 弾性体のポアソン比 `nu`（`-1.0 <= nu < 5/6`）。既定は `0.2`。
        float nu = 0.2f;
        /// @brief 正則化半径の決定モード。既定は `ElasticRadiusMode::Fixed`。
        ElasticRadiusMode radius_mode = ElasticRadiusMode::Fixed;
        /// @brief `ElasticRadiusMode::Fixed` 時に使用する固定正則化半径（`> 0`）。
        float fixed_radius = 1e-2f;
        /// @brief 適応半径 `sqrt(vertex_area) * adaptive_scale` 計算時のスケール係数（`> 0`）。
        float adaptive_scale = 2.0f;
        /// @brief 正則化半径の最小クランプ値（ゼロ除算および数値発散の防止、`> 0`）。
        float min_radius = 1e-7f;
        /// @brief 使用する評価アルゴリズム（既定は `ElasticFilterMethod::Auto`）。
        ElasticFilterMethod method = ElasticFilterMethod::Auto;
        /// @brief 木構造の開き角パラメータ `theta`（`0 < theta <= 2.5`、小さいほど高精度）。既定は `0.5`。
        float theta = 0.5f;
        /// @brief 多重極展開の次数（`1`: モノポールのみ、`2`: モノポール + 3x3 ダイポールテンソル）。既定は `2`。
        uint32_t multipole_order = 2;
        /// @brief LBVH リーフクラスタの最大ソース点数（`8..128`、GPU 経路では 32 を使用）。既定は `32`。
        uint32_t leaf_size = 32;
        /// @brief 空間ソートと木構造トポロジを再利用する間隔（`>= 1`、1 より大きいと区間内は座標・モーメント再集約のみ実行）。
        uint32_t rebuild_interval = 1;
        /// @brief `true` の場合、連結成分（または明示指定のグループ ID）を跨ぐ長距離・近傍のフィルタ結合を完全に遮断する。
        bool isolate_connected_components = false;
    };

    /// @brief 空間階層構造を用いた弾性グリーン関数フィルターのビルド・再利用診断情報。
    struct ElasticFilterStats
    {
        std::size_t num_sources = 0;
        std::size_t num_leaves = 0;
        std::size_t num_nodes = 0;
        std::size_t workspace_bytes = 0;
        uint64_t topology_builds = 0;
        uint64_t moment_refits = 0;
    };

    /// @brief ラスタライズ処理の動作を制御するオプション構造体。
    struct RasterizeOptions
    {
        /// @brief 面カリングモード。既定は `CullMode::None`。
        CullMode cull_mode = CullMode::None;
        /// @brief 背景ピクセルに書き込まれる初期深度値。既定は 1.0。
        float clear_depth = 1.0f;
        /// @brief 共有エッジ上の微細な隙間を防ぐための重心座標許容誤差。
        /// @details 厳密な内外判定を行う場合は `0.0f` を指定する。
        float edge_epsilon = 1e-6f;
        /// @brief 有効な NDC 深度の下限（この値未満のピクセルはクリップされる）。
        float min_depth = -1.0f;
        /// @brief 有効な NDC 深度の上限（この値を超えるピクセルはクリップされる）。
        float max_depth = 1.0f;
        /// @brief カメラ近平面（`w >= near_w_epsilon` 等）をまたぐ三角形のホモジニアスクリッピングを有効化する。
        bool clip_near_plane = false;
        /// @brief ニアプレーンクリッピング時のクリップ空間 `w` の下限しきい値。
        float near_w_epsilon = 1e-4f;
        /// @brief 画像の行方向（Y 軸）。既定は `YDirection::Up`。
        YDirection y_direction = YDirection::Up;
        /// @brief 深度比較方向。既定は `DepthCompare::Less`。
        DepthCompare depth_compare = DepthCompare::Less;
        /// @brief 出力深度マッピング。既定は `DepthMapping::Ndc`。
        DepthMapping depth_mapping = DepthMapping::Ndc;
        /// @brief `[min_depth, max_depth]` による NDC 深度範囲切り捨てを有効化する。既定は `true`。
        bool clip_depth_range = true;
        /// @brief Z バッファ比較用の初期値（未指定時は `Less` なら `+inf` / ただし互換既定は `background_depth` 未指定時は `clear_depth` 相当、`Greater` なら `-inf`）。
        std::optional<float> z_buffer_init = std::nullopt;
        /// @brief 背景ピクセル（`tri_id == 0`）へ出力する深度値（未指定時は `clear_depth` を使用）。
        std::optional<float> background_depth = std::nullopt;
        /// @brief ピクセル内 X サンプル位置オフセット（0.5 = ピクセル中心、0.0 = 左端格子点）。
        float sample_offset_x = 0.5f;
        /// @brief ピクセル内 Y サンプル位置オフセット（0.5 = ピクセル中心、0.0 = 格子点）。
        float sample_offset_y = 0.5f;
        /// @brief 三角形エッジ内外判定ルール。既定は `FillRule::EdgeEpsilon`。
        FillRule fill_rule = FillRule::EdgeEpsilon;
        /// @brief クリップ空間 `w` 前方判定・ニアクリップ規約。既定は `ClipWMode::Positive`。
        ClipWMode clip_w_mode = ClipWMode::Positive;
        /// @brief 深度・重心・逆伝播の幾何計算方式。既定は `GeometryMode::ScreenBarycentric`。
        GeometryMode geometry_mode = GeometryMode::ScreenBarycentric;

        /// @brief 背景ピクセルに書き込まれる実際の深度値を返す。
        [[nodiscard]] constexpr float effective_background_depth() const noexcept
        {
            return background_depth.value_or(clear_depth);
        }

        /// @brief デフォルト規約と同一の単一カメラ高速パス条件を満たすかを判定する。
        [[nodiscard]] constexpr bool is_default_fast_path() const noexcept
        {
            return !clip_near_plane &&
                   y_direction == YDirection::Up &&
                   depth_compare == DepthCompare::Less &&
                   depth_mapping == DepthMapping::Ndc &&
                   clip_depth_range &&
                   !z_buffer_init.has_value() &&
                   !background_depth.has_value() &&
                   sample_offset_x == 0.5f &&
                   sample_offset_y == 0.5f &&
                   fill_rule == FillRule::EdgeEpsilon &&
                   clip_w_mode == ClipWMode::Positive &&
                   geometry_mode == GeometryMode::ScreenBarycentric;
        }
    };

    /// @brief 多層ラスタライズ（Depth Peeling）向けに共有エッジ重複やカリングを防ぐ推奨設定を返す。
    /// @details `CullMode::None`・`edge_epsilon = 0.0f`・`FillRule::TopLeft` を設定する。
    [[nodiscard]] constexpr RasterizeOptions make_peel_rasterize_options() noexcept
    {
        RasterizeOptions opts{};
        opts.cull_mode = CullMode::None;
        opts.edge_epsilon = 0.0f;
        opts.fill_rule = FillRule::TopLeft;
        return opts;
    }

    /// @brief テクスチャサンプリング処理の動作を制御するオプション構造体。
    struct TextureOptions
    {
        /// @brief 補間フィルタモード。既定は `TextureFilterMode::Bilinear`。
        TextureFilterMode filter_mode = TextureFilterMode::Bilinear;
        /// @brief 境界アドレッシングモード。既定は `TextureBoundaryMode::Clamp`。
        TextureBoundaryMode boundary_mode = TextureBoundaryMode::Clamp;
        /// @brief 背景ピクセル（`tri_id == 0`）に書き込まれる出力値。
        float background_value = 0.0f;
    };

    /// @brief 多層 Depth Peeling による半透明 Front-to-Back Over 合成の設定。
    struct OverCompositingOptions
    {
        /// @brief Over 合成モードを有効化するかどうか。
        bool enabled = false;
        /// @brief 手前から奥へ剥離して合成する層数 `K`（`1 <= num_layers <= 32`）。
        uint32_t num_layers = 1;
        /// @brief `true` の場合、頂点属性の最終チャンネル（`attr_channels >= 4`）を各点の不透明度 $\alpha$ として使用する。
        bool alpha_from_vertex_attr = false;
        /// @brief `layer_alphas` 未指定時かつ `alpha_from_vertex_attr == false` 時に各層へ適用する不透明度 `[0, 1]`。
        float default_alpha = 0.5f;
        /// @brief 層ごとの不透明度配列（空でない場合は要素数 `num_layers`、各値 `[0, 1]`）。
        std::vector<float> layer_alphas{};
        /// @brief 背後背景色 $C_{\text{bg}}$（最大 4 チャンネル、余剰チャンネルは `0.0f` 扱い）。
        std::array<float, 4> background_color{0.0f, 0.0f, 0.0f, 0.0f};
    };

    /// @brief 公開 API から @ref Result を通じて返されるエラー種別コード。
    /// @note すべての公開 API は例外を送出せず、代わりにこの列挙値を含む @ref Error を返す。
    enum class ErrorCode : uint8_t
    {
        /// @brief 無効な引数、未初期化コンテキスト、または不正な解像度が指定された。
        InvalidArgument = 0,
        /// @brief 入力・出力スパンやバッファの解像度・要素数・チャンネル数が一致しない。
        DimensionMismatch,
        /// @brief 要求された実行バックエンドが現在の環境で利用できない。
        BackendUnavailable,
        /// @brief GPU デバイス初期化、バッファ確保、またはコマンド実行に失敗した。
        DeviceError,
    };

    /// @brief エラー種別と人間可読な診断メッセージを保持するエラー値型。
    struct Error
    {
        /// @brief エラーカテゴリコード。
        ErrorCode code = ErrorCode::InvalidArgument;
        /// @brief 診断用のエラーメッセージ。
        std::string message;
    };

    /// @brief 値または @ref Error を返す非例外戻り値型エイリアス。
    /// @tparam T 成功時に返される値の型（`void` 可）。
    template <typename T>
    using Result = std::expected<T, Error>;

    /// @brief 三角形メッシュの頂点座標およびインデックス配列への非所有ビュー。
    /// @details 頂点座標は `[x0, y0, z0, x1, y1, z1, ...]` の密な配列として格納される。
    struct MeshView
    {
        /// @brief モデル空間頂点座標（要素数は `3 * num_vertices()`）。
        std::span<const float> positions;
        /// @brief 三角形頂点インデックス（要素数は `3 * num_triangles()`）。
        std::span<const uint32_t> indices;

        /// @brief 頂点数を返す。
        /// @return `positions.size() / 3`。
        [[nodiscard]] constexpr std::size_t num_vertices() const noexcept { return positions.size() / 3; }

        /// @brief 三角形数を返す。
        /// @return `indices.size() / 3`。
        [[nodiscard]] constexpr std::size_t num_triangles() const noexcept { return indices.size() / 3; }

        /// @brief 配列長が 3 の倍数であるかを検証する。
        /// @return 整合していれば true。
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return (positions.size() % 3 == 0) && (indices.size() % 3 == 0);
        }
    };

    /// @brief 任意チャンネル数 `C` の頂点属性配列への非所有ビュー。
    /// @details メモリレイアウトは `[v0_c0, ..., v0_c{C-1}, v1_c0, ...]` のインターリーブ形式。
    struct VertexAttrView
    {
        /// @brief 頂点属性データ（要素数は `num_vertices() * num_channels`）。
        std::span<const float> data;
        /// @brief 1 頂点あたりのチャンネル数 `C`（1 以上）。
        int num_channels = 0;

        /// @brief 格納されている頂点数を返す。
        /// @return `num_channels > 0` であれば `data.size() / num_channels`、それ以外は 0。
        [[nodiscard]] constexpr std::size_t num_vertices() const noexcept
        {
            return (num_channels > 0) ? (data.size() / static_cast<std::size_t>(num_channels)) : 0;
        }
    };

    /// @brief 任意チャンネル数 `C` の頂点属性勾配配列への書き込み可能ビュー。
    struct VertexAttrGradView
    {
        /// @brief 勾配加算先バッファ（要素数は `num_vertices * num_channels`）。
        std::span<float> data;
        /// @brief 1 頂点あたりのチャンネル数 `C`。
        int num_channels = 0;
    };

    /// @brief 2 次元マルチチャンネルテクスチャ（`H * W * C`、行優先）への非所有ビュー。
    struct TextureView
    {
        /// @brief テクセルデータ配列。
        std::span<const float> data;
        /// @brief テクスチャの解像度（幅・高さ）。
        Resolution resolution{};
        /// @brief 1 テクセルあたりのチャンネル数 `C`（1 以上）。
        int num_channels = 0;

        /// @brief 解像度・チャンネル数・スパン長が有効であるかを検証する。
        /// @return 有効であれば true。
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return resolution.valid() && num_channels > 0 &&
                   data.size() >= resolution.num_pixels() * static_cast<std::size_t>(num_channels);
        }
    };

    /// @brief 2 次元マルチチャンネルテクスチャ勾配（`H * W * C`、行優先）への書き込み可能ビュー。
    struct TextureGradView
    {
        /// @brief テクセル勾配の加算先配列。
        std::span<float> data;
        /// @brief テクスチャの解像度（幅・高さ）。
        Resolution resolution{};
        /// @brief 1 テクセルあたりのチャンネル数 `C`（1 以上）。
        int num_channels = 0;

        /// @brief 解像度・チャンネル数・スパン長が有効であるかを検証する。
        /// @return 有効であれば true。
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return resolution.valid() && num_channels > 0 &&
                   data.size() >= resolution.num_pixels() * static_cast<std::size_t>(num_channels);
        }
    };

    /// @brief ピクセル単位のジオメトリバッファ要素（16 バイト固定、HLSL 構造体とバイナリ互換）。
    /// @details 重心座標の規約は `A = (1 - u - v) * A0 + u * A1 + v * A2`。
    struct alignas(16) GeometryPixel
    {
        /// @brief 第 1 頂点（インデックス 1）に対する重心座標 `u`。
        float u = 0.0f;
        /// @brief 第 2 頂点（インデックス 2）に対する重心座標 `v`。
        float v = 0.0f;
        /// @brief スクリーン空間補間された NDC 深度（`z / w`）。
        float depth = 1.0f;
        /// @brief 1 始まりの三角形 ID（`0` は背景ピクセル）。
        uint32_t tri_id = 0;
    };
    static_assert(sizeof(GeometryPixel) == 16, "GeometryPixel must be 16 bytes");

    /// @brief ホストメモリ上に 2 次元ジオメトリバッファを所有するコンテナ。
    struct GeometryBuffer
    {
        /// @brief バッファの解像度。
        Resolution resolution{};
        /// @brief 行優先で格納されたピクセル配列（要素数は `resolution.num_pixels()`）。
        std::vector<GeometryPixel> pixels;
        /// @brief このジオメトリバッファ生成時に使用されたラスタライズ設定。
        RasterizeOptions options{};
        /// @brief 描画時に使用されたビューポート群（空の場合はキャンバス全体 1 ビュー扱い）。
        std::vector<Viewport> viewports;

        /// @brief 指定解像度へリサイズし、全ピクセルを背景状態で初期化する。
        /// @param[in] res 新しい解像度。
        /// @param[in] clear_depth 背景ピクセルへ設定する初期深度値。
        void resize(Resolution res, float clear_depth = 1.0f)
        {
            resolution = res;
            pixels.assign(res.num_pixels(), GeometryPixel{0.0f, 0.0f, clear_depth, 0});
        }

        /// @brief 書き込み可能なピクセルスパンを返す。
        /// @return `pixels` への `std::span`。
        [[nodiscard]] std::span<GeometryPixel> span() noexcept { return pixels; }

        /// @brief 読み取り専用のピクセルスパンを返す。
        /// @return `pixels` への読み取り専用 `std::span`。
        [[nodiscard]] std::span<const GeometryPixel> span() const noexcept { return pixels; }
    };

    /// @brief ホストメモリ上にマルチチャンネル浮動小数点画像（`H * W * C` インターリーブ）を所有するコンテナ。
    struct ImageBuffer
    {
        /// @brief 画像の解像度。
        Resolution resolution{};
        /// @brief 1 ピクセルあたりのチャンネル数 `C`。
        int num_channels = 0;
        /// @brief ピクセルデータ配列（要素数は `resolution.num_pixels() * num_channels`）。
        std::vector<float> data;

        /// @brief 指定解像度・チャンネル数へリサイズし、指定値で埋める。
        /// @param[in] res 新しい解像度。
        /// @param[in] channels チャンネル数 `C`。
        /// @param[in] fill_value 全要素の初期値。
        void resize(Resolution res, int channels, float fill_value = 0.0f)
        {
            resolution = res;
            num_channels = channels;
            data.assign(res.num_pixels() * static_cast<std::size_t>(channels), fill_value);
        }

        /// @brief 書き込み可能なデータスパンを返す。
        /// @return `data` への `std::span`。
        [[nodiscard]] std::span<float> span() noexcept { return data; }

        /// @brief 読み取り専用のデータスパンを返す。
        /// @return `data` への読み取り専用 `std::span`。
        [[nodiscard]] std::span<const float> span() const noexcept { return data; }
    };

    /// @brief 2 次元スカラーマップ（三角形 ID や深度マップ等）を所有する汎用コンテナ。
    /// @tparam T ピクセルあたりのスカラー型（例: `uint32_t`, `float`）。
    template <typename T>
    struct ScalarBuffer
    {
        /// @brief バッファの解像度。
        Resolution resolution{};
        /// @brief 行優先で格納されたスカラー配列（要素数は `resolution.num_pixels()`）。
        std::vector<T> data;

        /// @brief 指定解像度へリサイズし、指定値で埋める。
        /// @param[in] res 新しい解像度。
        /// @param[in] fill_value 全要素の初期値。
        void resize(Resolution res, T fill_value = T{})
        {
            resolution = res;
            data.assign(res.num_pixels(), fill_value);
        }

        /// @brief 書き込み可能なスパンを返す。
        /// @return `data` への `std::span`。
        [[nodiscard]] std::span<T> span() noexcept { return data; }

        /// @brief 読み取り専用のスパンを返す。
        /// @return `data` への読み取り専用 `std::span`。
        [[nodiscard]] std::span<const T> span() const noexcept { return data; }
    };

    /// @brief ラスタライズ逆伝播（`rasterize_backward`）へ渡す上流勾配の集合。
    /// @details すべてのスパンは任意であり、空スパンを指定した経路は無視される。
    /// これにより RGB のみ・深度のみ・RGB と深度の同時最適化を統一的に扱える。
    struct RasterizeBackwardInput
    {
        /// @brief 重心座標 `(u, v)` に対する損失勾配（要素数は `H * W * 2`、インターリーブ）。
        std::span<const float> dL_d_uv;
        /// @brief NDC 深度に対する損失勾配（要素数は `H * W`）。
        std::span<const float> dL_d_depth;
        /// @brief 透視補正補間の逆伝播から得られる頂点ごとのクリップ空間 `w` 勾配（要素数は `num_vertices`）。
        std::span<const float> dL_d_clip_w;
    };

    /// @brief 4x4 単位行列を生成する。
    /// @return 列優先 4x4 単位行列。
    [[nodiscard]] constexpr Mat4 identity_mat4() noexcept
    {
        return Mat4{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 1.0f};
    }

} // namespace barygrad
