// SPDX-License-Identifier: MIT
/// @file buffer.hpp
/// @brief D3D12 デフォルトヒープ上に常駐する GPU バッファ `barygrad::d3d12::DeviceBuffer`。

#pragma once

#include "barygrad/d3d12/context.hpp"
#include "barygrad/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace barygrad::d3d12
{

    /// @brief GPU のデフォルトヒープ上に確保され、複数パス間で読み書き可能な常駐バッファ。
    class DeviceBuffer
    {
    public:
        /// @brief 指定バイト数のゼロ初期化済み GPU バッファを確保する。
        /// @param[in,out] ctx 有効な D3D12 コンテキスト。
        /// @param[in] size_bytes 確保する論理バイト数。
        /// @return 確保された `DeviceBuffer`、または失敗時は `barygrad::Error`。
        [[nodiscard]] static Result<DeviceBuffer> create(Context &ctx, std::size_t size_bytes);

        /// @brief ホストのバイト列を転送して初期化された GPU バッファを作成する。
        /// @param[in,out] ctx 有効な D3D12 コンテキスト。
        /// @param[in] bytes 初期データバイト列。
        /// @return 作成された `DeviceBuffer`、または失敗時は `barygrad::Error`。
        [[nodiscard]] static Result<DeviceBuffer> from_bytes(
            Context &ctx,
            std::span<const std::byte> bytes);

        /// @brief ホストの任意型スパンを転送して初期化された GPU バッファを作成する。
        /// @tparam T Trivially copyable な要素型。
        /// @param[in,out] ctx 有効な D3D12 コンテキスト。
        /// @param[in] data 初期データスパン。
        /// @return 作成された `DeviceBuffer`、または失敗時は `barygrad::Error`。
        template <typename T>
        [[nodiscard]] static Result<DeviceBuffer> from_span(
            Context &ctx,
            std::span<T> data)
        {
            static_assert(std::is_trivially_copyable_v<std::remove_const_t<T>>, "DeviceBuffer element type must be trivially copyable");
            return from_bytes(ctx, std::as_bytes(data));
        }

        DeviceBuffer() noexcept;
        ~DeviceBuffer();

        DeviceBuffer(DeviceBuffer &&) noexcept;
        DeviceBuffer &operator=(DeviceBuffer &&) noexcept;

        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;

        /// @brief ホストのバイト列をこの GPU バッファへアップロードする。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @param[in] bytes 転送元バイト列（サイズは `size_bytes()` 以下）。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> upload_bytes(
            Context &ctx,
            std::span<const std::byte> bytes);

        /// @brief ホストの型付きスパンをこの GPU バッファへアップロードする。
        /// @tparam T Trivially copyable な要素型。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @param[in] data 転送元スパン。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        template <typename T>
        [[nodiscard]] Result<void> upload(
            Context &ctx,
            std::span<T> data)
        {
            static_assert(std::is_trivially_copyable_v<std::remove_const_t<T>>, "DeviceBuffer element type must be trivially copyable");
            return upload_bytes(ctx, std::as_bytes(data));
        }

        /// @brief GPU バッファの内容をホストのバイト列へ読み戻す。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @param[out] out_bytes 読み戻し先スパン（サイズは `size_bytes()` 以上）。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> download_bytes(
            Context &ctx,
            std::span<std::byte> out_bytes) const;

        /// @brief GPU バッファの内容をホストの型付きスパンへ読み戻す。
        /// @tparam T Trivially copyable な要素型。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @param[out] out_data 読み戻し先スパン。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        template <typename T>
        [[nodiscard]] Result<void> download(
            Context &ctx,
            std::span<T> out_data) const
        {
            static_assert(std::is_trivially_copyable_v<T>, "DeviceBuffer element type must be trivially copyable");
            return download_bytes(ctx, std::as_writable_bytes(out_data));
        }

        /// @brief GPU 上でバッファ全領域を 0 で埋める（バッチ記録対応）。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> clear_zero(Context &ctx);

        /// @brief GPU 上でバッファ全領域を 32-bit 整数パターンで埋める（バッチ記録対応）。
        /// @param[in,out] ctx バッファ所有元と同じ有効な D3D12 コンテキスト。
        /// @param[in] value 書き込む 32-bit 値。
        /// @return 成功時は空の値、失敗時は `barygrad::Error`。
        [[nodiscard]] Result<void> fill_u32(Context &ctx, uint32_t value);

        /// @brief バッファの論理サイズ（バイト数）を返す。
        [[nodiscard]] std::size_t size_bytes() const noexcept;

        /// @brief バッファが有効な D3D12 リソースを保持しているかを返す。
        [[nodiscard]] bool valid() const noexcept;

        /// @cond INTERNAL
        struct Impl;
        [[nodiscard]] Impl *impl() noexcept { return impl_.get(); }
        [[nodiscard]] const Impl *impl() const noexcept { return impl_.get(); }
        /// @endcond

    private:
        explicit DeviceBuffer(std::unique_ptr<Impl> impl) noexcept;
        std::unique_ptr<Impl> impl_;
    };

} // namespace barygrad::d3d12
