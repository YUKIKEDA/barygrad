// SPDX-License-Identifier: MIT
/// @file optim.hpp
/// @brief バイアス補正付き Adam オプティマイザの設定型および CPU 実装。
/// @details `barygrad::cpu` での反復最適化に利用できる軽量な @ref barygrad::Adam クラスと、
/// CPU・Direct3D 12 バックエンド間で共通の @ref barygrad::AdamOptions を提供する。

#pragma once

#include "barygrad/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace barygrad
{

    /// @brief Adam オプティマイザのハイパーパラメータ。
    struct AdamOptions
    {
        /// @brief 学習率（ステップサイズ）。
        float lr = 1e-2f;
        /// @brief 1 次モーメント指数移動平均の減衰率（`0 <= beta1 < 1`）。
        float beta1 = 0.9f;
        /// @brief 2 次モーメント指数移動平均の減衰率（`0 <= beta2 < 1`）。
        float beta2 = 0.999f;
        /// @brief ゼロ除算防止用の微小定数。
        float eps = 1e-8f;
    };

    /// @brief CPU 向けバイアス補正付き Adam パラメータ更新器。
    /// @details 頂点座標・頂点属性・テクセル配列など任意の `std::span<float>` に対して
    /// 1 次・2 次モーメントを保持しながら勾配更新を行う。非有限勾配（NaN / Inf）は安全に無視する。
    class Adam
    {
    public:
        /// @brief 指定パラメータ数の Adam インスタンスを構築する。
        /// @param[in] num_params 最適化するスカラーパラメータ総数。
        /// @param[in] opts Adam ハイパーパラメータ。
        explicit Adam(std::size_t num_params, AdamOptions opts = {})
            : opts_(opts), m_(num_params, 0.0f), v_(num_params, 0.0f)
        {
        }

        /// @brief モーメントバッファとステップカウンタを 0 にリセットする。
        void reset() noexcept
        {
            std::fill(m_.begin(), m_.end(), 0.0f);
            std::fill(v_.begin(), v_.end(), 0.0f);
            step_ = 0;
        }

        /// @brief 現在のハイパーパラメータ設定を返す。
        /// @return @ref AdamOptions への参照。
        [[nodiscard]] const AdamOptions &options() const noexcept { return opts_; }

        /// @brief 学習率を動的に変更する。
        /// @param[in] lr 新しい学習率。
        void set_lr(float lr) noexcept { opts_.lr = lr; }

        /// @brief これまでに実行されたステップ数を返す。
        /// @return 累積ステップ数。
        [[nodiscard]] uint64_t step_count() const noexcept { return step_; }

        /// @brief 勾配を用いてパラメータを 1 ステップ更新する。
        /// @param[in,out] params 更新対象パラメータ配列（要素数は構築時の `num_params` と一致すること）。
        /// @param[in] grads 対応する勾配配列（要素数は `num_params` 以上）。
        /// @return 成功時は空の値、サイズ不一致時は `Error`。
        [[nodiscard]] Result<void> step(std::span<float> params, std::span<const float> grads)
        {
            if (!std::isfinite(opts_.lr) || !std::isfinite(opts_.beta1) ||
                !std::isfinite(opts_.beta2) || !std::isfinite(opts_.eps) ||
                opts_.lr < 0.0f || opts_.beta1 < 0.0f || opts_.beta1 >= 1.0f ||
                opts_.beta2 < 0.0f || opts_.beta2 >= 1.0f || opts_.eps <= 0.0f)
            {
                return std::unexpected(
                    Error{ErrorCode::InvalidArgument, "Invalid AdamOptions"});
            }
            if (params.size() != m_.size() || grads.size() < m_.size())
            {
                return std::unexpected(
                    Error{ErrorCode::DimensionMismatch, "Adam::step parameter/gradient span size mismatch"});
            }

            ++step_;
            const double t = static_cast<double>(step_);
            const float b1 = opts_.beta1;
            const float b2 = opts_.beta2;
            const float inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(b1), t)));
            const float inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(b2), t)));
            const float lr = opts_.lr;
            const float eps = opts_.eps;

            const std::size_t n = m_.size();
            for (std::size_t i = 0; i < n; ++i)
            {
                const float g = grads[i];
                if (!std::isfinite(g))
                    continue;
                const float m_new = b1 * m_[i] + (1.0f - b1) * g;
                const float v_new = b2 * v_[i] + (1.0f - b2) * g * g;
                m_[i] = m_new;
                v_[i] = v_new;

                const float m_hat = m_new * inv_bc1;
                const float v_hat = v_new * inv_bc2;
                params[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            }
            return {};
        }

    private:
        AdamOptions opts_{};
        std::vector<float> m_;
        std::vector<float> v_;
        uint64_t step_ = 0;
    };

} // namespace barygrad
