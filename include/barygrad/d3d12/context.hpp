// SPDX-License-Identifier: MIT
/// @file context.hpp
/// @brief Direct3D 12 デバイスおよびコンピュートパイプライン状態を所有する `barygrad::d3d12::Context`。
/// @details Windows 環境でビルド時に埋め込まれた DXIL バイトコードから全コンピュート PSO を構築する。

#pragma once

#include "barygrad/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/// @brief Direct3D 12 バックエンドを提供する名前空間。
namespace barygrad::d3d12
{

    /// @brief DXGI アダプタを一意に識別するローカル一意識別子（LUID）。
    struct AdapterLuid
    {
        uint32_t low = 0;
        int32_t high = 0;

        [[nodiscard]] friend bool operator==(const AdapterLuid &, const AdapterLuid &) noexcept = default;
    };

    /// @brief 利用可能な D3D12 / DXGI アダプタの詳細情報。
    struct AdapterInfo
    {
        uint32_t index = 0;
        std::string name;
        uint32_t vendor_id = 0;
        uint32_t device_id = 0;
        AdapterLuid luid{};
        uint64_t dedicated_video_memory_bytes = 0;
        uint64_t shared_system_memory_bytes = 0;
        bool is_software = false;
        bool supports_shader_model_6_6 = false;
        /// @brief HLSL 6.0 ウェーブ組込み関数（`D3D12_OPTIONS1::WaveOps`）への対応有無。
        bool supports_wave_ops = false;
        /// @brief シェーダ内 64 ビット整数演算（`D3D12_OPTIONS1::Int64ShaderOps`）への対応有無。
        bool supports_int64_shader_ops = false;
        /// @brief `groupshared` 64 ビット整数アトミック（`D3D12_OPTIONS9::AtomicInt64OnGroupSharedSupported`）への対応有無。
        bool supports_atomic_int64_group_shared = false;
        /// @brief Barygrad の全 D3D12 パス（SM 6.6 + RootSignature 1.1 + WaveOps + Int64ShaderOps）を実行可能かどうか。
        bool supports_barygrad = false;
        /// @brief UMD ドライバーバージョン（`a.b.c.d`）。WARP 等のソフトウェアアダプタや取得不可時は `std::nullopt`。
        std::optional<std::array<uint16_t, 4>> driver_version{};
    };

    /// @brief GPU アダプタの選択ポリシー。
    enum class AdapterPreference : uint8_t
    {
        /// @brief Shader Model 6.6 対応の高性能ハードウェア GPU を優先選択する。
        HighPerformance = 0,
        /// @brief @ref ContextOptions::adapter_index で指定したインデックスのアダプタを選択する。
        ByIndex,
        /// @brief @ref ContextOptions::adapter_luid で指定した LUID のアダプタを選択する。
        ByLuid,
        /// @brief Microsoft WARP ソフトウェアアダプタを明示的に選択する。
        ForceWarp,
    };

    /// @brief ハードウェア GPU が利用できない場合の WARP フォールバック制御ポリシー。
    enum class WarpFallbackPolicy : uint8_t
    {
        /// @brief 環境変数 `BARYGRAD_D3D12_WARP` を尊重し、ハードウェア失敗時は WARP へフォールバックする。
        RespectEnv = 0,
        /// @brief 環境変数に関わらず、ハードウェア失敗時に WARP へのフォールバックを許可する。
        Allow,
        /// @brief WARP への自動フォールバックを禁止し、ハードウェア不可時はエラーを返す。
        Forbid,
    };

    /// @brief `Context::create` のアダプタ選択およびコマンド実行挙動を制御するオプション。
    struct ContextOptions
    {
        AdapterPreference preference = AdapterPreference::HighPerformance;
        uint32_t adapter_index = 0;
        AdapterLuid adapter_luid{};
        WarpFallbackPolicy warp_fallback = WarpFallbackPolicy::RespectEnv;
        /// @brief 1 回のコマンドリスト実行あたりの最大反復数（0 の場合は自動チャンク分割）。
        int max_iterations_per_submit = 0;
        /// @brief `true` の場合、`AtomicInt64OnGroupSharedSupported` 対応環境でも `groupshared` 64-bit アトミックを使わないフォールバック PSO を使用する。
        bool disable_group_shared_int64_atomics = false;
    };

    /// @brief 環境で利用可能な DXGI アダプタと Shader Model 6.6 対応状況の一覧を取得する。
    /// @return アダプタ情報配列、または列挙失敗時は `barygrad::Error`。
    [[nodiscard]] Result<std::vector<AdapterInfo>> enumerate_adapters();

    /// @brief Direct3D 12 デバイス、コマンドキュー、およびコンパイル済みコンピュート PSO を所有する実行コンテキスト。
    class Context
    {
    public:
        /// @brief 既定設定で Direct3D 12 実行コンテキストを生成し、全コンピュート PSO を初期化する。
        /// @return 初期化済み `Context`、または失敗時は `barygrad::Error`。
        [[nodiscard]] static Result<Context> create();

        /// @brief 指定したアダプタ選択・実行オプションで Direct3D 12 実行コンテキストを生成する。
        /// @param[in] opts アダプタ選択および実行制御オプション。
        /// @return 初期化済み `Context`、または失敗時は `barygrad::Error`。
        [[nodiscard]] static Result<Context> create(const ContextOptions &opts);

        /// @brief 所有する D3D12 リソースおよび同期イベントを解放する。
        ~Context();

        /// @brief ムーブコンストラクタ。
        Context(Context &&) noexcept;

        /// @brief ムーブ代入演算子。
        Context &operator=(Context &&) noexcept;

        Context(const Context &) = delete;
        Context &operator=(const Context &) = delete;

        /// @brief コンテキストが有効な D3D12 デバイスを保持しているかを判定する。
        /// @return 有効であれば true。
        [[nodiscard]] bool valid() const noexcept;

        /// @brief 現在このコンテキストが使用しているアダプタの情報を返す。
        /// @return @ref AdapterInfo への参照。
        [[nodiscard]] const AdapterInfo &adapter_info() const noexcept;

        /// @brief 現在の実行デバイスが Microsoft WARP ソフトウェアアダプタであるかを返す。
        /// @return WARP 上で動作していれば true。
        [[nodiscard]] bool is_warp() const noexcept;

        /// @brief `tri_normals_backward` 等で `groupshared` 64-bit アトミック集約 PSO が有効であるかを返す。
        /// @return `AtomicInt64OnGroupSharedSupported` 対応かつ無効化されていない場合は true、グローバルアトミックへのフォールバック時は false。
        [[nodiscard]] bool uses_group_shared_int64_atomics() const noexcept;

        /// @brief GPU 常駐演算を単一コマンドリスト（必要に応じて TDR 回避自動分割）へ記録開始する。
        /// @return 成功時は空の値、既に記録中またはコンテキスト無効時は `barygrad::Error`。
        [[nodiscard]] Result<void> begin_batch();

        /// @brief 記録中のバッチコマンドリストを GPU へ投入し完了まで待機する。
        /// @return 成功時は空の値、未記録中または実行失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> submit_batch();

        /// @brief 記録中のバッチを破棄し通常モードへ戻す（エラー復帰用）。
        void abort_batch() noexcept;

        /// @brief 現在バッチ記録中であるかを返す。
        /// @return バッチ記録中であれば true。
        [[nodiscard]] bool is_recording_batch() const noexcept;

        /// @brief D3D12 単一サブミット内の各 GPU ディスパッチ計測結果。
        struct GpuDispatchTiming
        {
            std::string name;
            double gpu_ms = 0.0;
        };

        /// @brief D3D12 直近サブミットの GPU/Wall 実行時間プロファイル。
        struct GpuSubmitProfile
        {
            double submit_wall_ms = 0.0;
            double gpu_total_ms = 0.0;
            std::vector<GpuDispatchTiming> dispatches;
        };

        /// @brief コマンドサブミットごとのディスパッチ別 GPU タイムスタンプ計測を有効化/無効化する。
        void set_profiling_enabled(bool enabled) noexcept;

        /// @brief GPU タイムスタンプ計測が有効であるかを返す。
        [[nodiscard]] bool profiling_enabled() const noexcept;

        /// @brief 直近の D3D12 サブミットのディスパッチ別 GPU 時間内訳を返す。
        [[nodiscard]] const GpuSubmitProfile &last_submit_profile() const noexcept;

        /// @cond INTERNAL
        struct Impl;
        [[nodiscard]] Impl *impl() noexcept { return impl_.get(); }
        [[nodiscard]] const Impl *impl() const noexcept { return impl_.get(); }
        /// @endcond

    private:
        explicit Context(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

} // namespace barygrad::d3d12
