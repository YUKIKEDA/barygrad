// SPDX-License-Identifier: MIT
/// @file version.hpp
/// @brief Barygrad のバージョン定数および有効バックエンド判定マクロ。
/// @details コンパイル時に参照可能なセマンティックバージョニング定数と、
/// Direct3D 12 バックエンドの有効状態を表す定数式を提供する。

#pragma once

/// @brief Barygrad のメジャーバージョン番号。
#define BARYGRAD_VERSION_MAJOR 0
/// @brief Barygrad のマイナーバージョン番号。
#define BARYGRAD_VERSION_MINOR 1
/// @brief Barygrad のパッチバージョン番号。
#define BARYGRAD_VERSION_PATCH 0

/// @defgroup barygrad_core コア型およびバージョン情報
/// @brief 共通データ型、エラー型、非所有ビュー、およびバージョン定数。
/// @{

/// @brief Barygrad 微分可能ラスタライザライブラリのトップレベル名前空間。
namespace barygrad
{

    /// @ingroup barygrad_core
    /// @brief メジャーバージョン番号（コンパイル時定数）。
    inline constexpr int kVersionMajor = BARYGRAD_VERSION_MAJOR;

    /// @ingroup barygrad_core
    /// @brief マイナーバージョン番号（コンパイル時定数）。
    inline constexpr int kVersionMinor = BARYGRAD_VERSION_MINOR;

    /// @ingroup barygrad_core
    /// @brief パッチバージョン番号（コンパイル時定数）。
    inline constexpr int kVersionPatch = BARYGRAD_VERSION_PATCH;

#if defined(BARYGRAD_HAS_D3D12)
    /// @ingroup barygrad_core
    /// @brief このビルドで Direct3D 12 バックエンドが有効であれば true。
    inline constexpr bool kHasD3D12Backend = true;
#else
    /// @ingroup barygrad_core
    /// @brief このビルドで Direct3D 12 バックエンドが有効であれば true。
    inline constexpr bool kHasD3D12Backend = false;
#endif

} // namespace barygrad

/// @}
