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

    /// @brief UniformAdam 実行時に非有限勾配（NaN / Inf）を検出した場合の振る舞い。
    enum class NonFiniteGradPolicy : uint8_t
    {
        /// @brief いずれかの要素に非有限値を検出した場合、そのイテレーション全体の更新をスキップする（既定）。
        SkipIteration = 0,
        /// @brief 非有限勾配を含む要素（頂点）のみモーメント更新・最大値集計・パラメータ更新から除外する。
        SkipElement = 1,
    };

    /// @brief オプティマイザの更新アルゴリズム種別。
    enum class OptimizerKind : uint8_t
    {
        /// @brief 座標成分ごとの 2 次モーメントを用いる標準 Adam。
        Adam = 0,
        /// @brief 要素（頂点）単位の 2 乗ノルム EMA と全体の最大値から単一のステップ分母を用いる UniformAdam。
        UniformAdam = 1,
    };

    /// @brief UniformAdam オプティマイザのハイパーパラメータ。
    struct UniformAdamOptions
    {
        /// @brief 学習率（ステップサイズ）。
        float lr = 1e-2f;
        /// @brief 1 次モーメント指数移動平均の減衰率（`0 <= beta1 < 1`）。
        float beta1 = 0.9f;
        /// @brief 要素別 2 次モーメント指数移動平均の減衰率（`0 <= beta2 < 1`）。
        float beta2 = 0.999f;
        /// @brief ゼロ除算防止用の微小定数。
        float eps = 1e-8f;
        /// @brief 1 要素あたりの次元数（3D 頂点座標なら `3`）。
        uint32_t vector_dim = 3;
        /// @brief 非有限勾配（NaN / Inf）発生時のポリシー。
        NonFiniteGradPolicy non_finite_policy = NonFiniteGradPolicy::SkipIteration;
    };

    /// @brief 空間ベクトル場の方向と相対比率を保つ CPU 向け UniformAdam パラメータ更新器。
    /// @details 要素 `i`（`D = vector_dim` 成分）ごとに 1 次モーメント `g1_i`（長さ `D`）と
    /// 2 乗ノルムの指数移動平均 `g2_i`（スカラー）を更新し、バイアス補正後のグローバル最大値
    /// `denom = max_i sqrt(g2_i / (1 - beta2^t)) + eps` を全要素共通の分母として更新する。
    class UniformAdam
    {
    public:
        /// @brief 指定パラメータ数の UniformAdam インスタンスを構築する。
        /// @param[in] num_params 最適化するスカラーパラメータ総数（`vector_dim` の倍数であること）。
        /// @param[in] opts UniformAdam ハイパーパラメータ。
        explicit UniformAdam(std::size_t num_params, UniformAdamOptions opts = {})
            : num_params_(num_params),
              opts_(opts),
              g1_(num_params, 0.0f),
              g2_((opts.vector_dim > 0 && num_params % opts.vector_dim == 0)
                      ? (num_params / opts.vector_dim)
                      : 0,
                  0.0f)
        {
        }

        /// @brief 1 次・2 次モーメントバッファ、ステップ数、およびスキップ回数を 0 にリセットする。
        void reset() noexcept
        {
            std::fill(g1_.begin(), g1_.end(), 0.0f);
            std::fill(g2_.begin(), g2_.end(), 0.0f);
            step_ = 0;
            skipped_steps_ = 0;
        }

        /// @brief 現在のハイパーパラメータ設定を返す。
        [[nodiscard]] const UniformAdamOptions &options() const noexcept { return opts_; }

        /// @brief 学習率を動的に変更する（モーメント状態と `step_count` は保持される）。
        void set_lr(float lr) noexcept { opts_.lr = lr; }

        /// @brief 非有限勾配（NaN / Inf）検出時のポリシーを設定する。
        void set_non_finite_policy(NonFiniteGradPolicy policy) noexcept { opts_.non_finite_policy = policy; }

        /// @brief 有効に適用された累積ステップ数を返す。
        [[nodiscard]] uint64_t step_count() const noexcept { return step_; }

        /// @brief 非有限勾配の検出によりイテレーション全体がスキップされた累積回数を返す。
        [[nodiscard]] uint64_t skipped_steps() const noexcept { return skipped_steps_; }

        /// @brief 現在の 1 次モーメント配列（長さ `num_params`）への読み取り専用ビューを返す。
        [[nodiscard]] std::span<const float> g1() const noexcept { return g1_; }

        /// @brief 現在の要素別 2 次モーメント配列（長さ `num_params / vector_dim`）への読み取り専用ビューを返す。
        [[nodiscard]] std::span<const float> g2() const noexcept { return g2_; }

        /// @brief 勾配を用いてパラメータを 1 ステップ更新する。
        /// @param[in,out] params 更新対象パラメータ配列（要素数は構築時の `num_params` と一致すること）。
        /// @param[in] grads 対応する勾配配列（要素数は `num_params` 以上）。
        /// @return 成功時は空の値、引数・次元不正時は `Error`。
        [[nodiscard]] Result<void> step(std::span<float> params, std::span<const float> grads)
        {
            if (!std::isfinite(opts_.lr) || !std::isfinite(opts_.beta1) ||
                !std::isfinite(opts_.beta2) || !std::isfinite(opts_.eps) ||
                opts_.lr < 0.0f || opts_.beta1 < 0.0f || opts_.beta1 >= 1.0f ||
                opts_.beta2 < 0.0f || opts_.beta2 >= 1.0f || opts_.eps <= 0.0f ||
                opts_.vector_dim == 0 ||
                static_cast<uint8_t>(opts_.non_finite_policy) > static_cast<uint8_t>(NonFiniteGradPolicy::SkipElement))
            {
                return std::unexpected(
                    Error{ErrorCode::InvalidArgument, "Invalid UniformAdamOptions"});
            }
            if ((num_params_ % opts_.vector_dim) != 0)
            {
                return std::unexpected(
                    Error{ErrorCode::InvalidArgument, "num_params must be divisible by vector_dim"});
            }
            if (params.size() != num_params_ || grads.size() < num_params_)
            {
                return std::unexpected(
                    Error{ErrorCode::DimensionMismatch, "UniformAdam::step parameter/gradient span size mismatch"});
            }
            if (num_params_ == 0)
                return {};

            const std::size_t D = opts_.vector_dim;
            const std::size_t N = num_params_ / D;
            if (g2_.size() != N)
                g2_.assign(N, 0.0f);

            std::vector<uint8_t> elem_finite(N, 1u);
            bool any_non_finite = false;
            for (std::size_t i = 0; i < N; ++i)
            {
                const std::size_t base = i * D;
                bool ok = true;
                for (std::size_t d = 0; d < D; ++d)
                {
                    if (!std::isfinite(grads[base + d]))
                    {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                {
                    elem_finite[i] = 0u;
                    any_non_finite = true;
                }
            }

            if (any_non_finite && opts_.non_finite_policy == NonFiniteGradPolicy::SkipIteration)
            {
                ++skipped_steps_;
                return {};
            }

            ++step_;
            const double t = static_cast<double>(step_);
            const float b1 = opts_.beta1;
            const float b2 = opts_.beta2;
            const float om_b1 = static_cast<float>(1.0 - static_cast<double>(b1));
            const float om_b2 = static_cast<float>(1.0 - static_cast<double>(b2));
            const float inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(b1), t)));
            const float inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(b2), t)));

            float max_g2 = 0.0f;
            for (std::size_t i = 0; i < N; ++i)
            {
                if (!elem_finite[i])
                    continue;
                const std::size_t base = i * D;
                float sq_sum = 0.0f;
                for (std::size_t d = 0; d < D; ++d)
                {
                    const float g = grads[base + d];
                    sq_sum += g * g;
                }
                const float g2_new = b2 * g2_[i] + om_b2 * sq_sum;
                g2_[i] = g2_new;
                if (g2_new > max_g2)
                    max_g2 = g2_new;
            }

            const float denom = std::sqrt(max_g2 * inv_bc2) + opts_.eps;
            const float step_scale = (opts_.lr * inv_bc1) / denom;

            for (std::size_t i = 0; i < N; ++i)
            {
                if (!elem_finite[i])
                    continue;
                const std::size_t base = i * D;
                for (std::size_t d = 0; d < D; ++d)
                {
                    const float g1_new = b1 * g1_[base + d] + om_b1 * grads[base + d];
                    g1_[base + d] = g1_new;
                    params[base + d] -= step_scale * g1_new;
                }
            }
            return {};
        }

    private:
        std::size_t num_params_ = 0;
        UniformAdamOptions opts_{};
        std::vector<float> g1_;
        std::vector<float> g2_;
        uint64_t step_ = 0;
        uint64_t skipped_steps_ = 0;
    };

} // namespace barygrad
