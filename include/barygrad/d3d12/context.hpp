// SPDX-License-Identifier: MIT
/// @file context.hpp
/// @brief Direct3D 12 デバイスおよびコンピュートパイプライン状態を所有する @ref barygrad::d3d12::Context。
/// @details Windows 環境でビルド時に埋め込まれた DXIL バイトコードから全コンピュート PSO を構築する。

#pragma once

#include "barygrad/types.hpp"

#include <memory>

/// @defgroup barygrad_d3d12 Direct3D 12 バックエンド
/// @brief Windows 向け Shader Model 6.6 コンピュートシェーダによる GPU 微分可能レンダリング基盤。
/// @{

/// @brief Direct3D 12 バックエンドを提供する名前空間。
namespace barygrad::d3d12
{

    /// @ingroup barygrad_d3d12
    /// @brief Direct3D 12 デバイス、コマンドキュー、およびコンパイル済みコンピュート PSO を所有する実行コンテキスト。
    /// @details 高性能ハードウェア GPU（Shader Model 6.6 対応）を優先的に選択し、利用できない場合や環境変数
    /// `BARYGRAD_D3D12_WARP=1` が指定された場合は Microsoft WARP ソフトウェアアダプタへ自動フォールバックする。
    class Context
    {
    public:
        /// @brief Direct3D 12 実行コンテキストを生成し、全コンピュート PSO を初期化する。
        /// @return 初期化済み @ref Context、または失敗時は @ref barygrad::Error。
        [[nodiscard]] static Result<Context> create();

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

/// @}
