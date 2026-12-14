// SPDX-License-Identifier: MIT
/// @file barygrad.hpp
/// @brief Barygrad の全公開 API を一括で読み込むアンブレラヘッダ。
/// @details バージョン情報、共通型、最適化アルゴリズム、CPU バックエンド演算に加え、
/// `BARYGRAD_HAS_D3D12` が定義されている環境では Direct3D 12 バックエンドのヘッダも読み込む。

#pragma once

#include "barygrad/cpu/ops.hpp"
#include "barygrad/optim.hpp"
#include "barygrad/types.hpp"
#include "barygrad/version.hpp"

#if defined(BARYGRAD_HAS_D3D12)
#include "barygrad/d3d12/buffer.hpp"
#include "barygrad/d3d12/context.hpp"
#include "barygrad/d3d12/ops.hpp"
#include "barygrad/d3d12/optimizer.hpp"
#endif
