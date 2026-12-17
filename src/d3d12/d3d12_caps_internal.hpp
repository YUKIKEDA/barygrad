// SPDX-License-Identifier: MIT
// Pure C++23 D3D12 feature-capability evaluation and fallback policy helpers (platform-independent for unit testing).
#pragma once

#include "barygrad/d3d12/context.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace barygrad::d3d12::detail
{

struct RawD3D12FeatureCaps
{
  uint32_t highest_shader_model = 0;
  bool has_shader_model_6_6 = false;
  bool has_root_signature_1_1 = false;
  bool wave_ops = false;
  bool int64_shader_ops = false;
  bool atomic_int64_group_shared = false;
};

inline void apply_adapter_capabilities(
    AdapterInfo &info,
    const RawD3D12FeatureCaps &caps,
    std::string *out_missing_reason = nullptr)
{
  info.supports_shader_model_6_6 = caps.has_shader_model_6_6;
  info.supports_wave_ops = caps.wave_ops;
  info.supports_int64_shader_ops = caps.int64_shader_ops;
  info.supports_atomic_int64_group_shared = caps.atomic_int64_group_shared;
  info.supports_barygrad =
      caps.has_shader_model_6_6 &&
      caps.has_root_signature_1_1 &&
      caps.wave_ops &&
      caps.int64_shader_ops;

  if (out_missing_reason != nullptr)
  {
    out_missing_reason->clear();
    if (!info.supports_barygrad)
    {
      std::string missing;
      auto append_item = [&](std::string_view item)
      {
        if (!missing.empty())
          missing += ", ";
        missing += item;
      };
      if (!caps.has_shader_model_6_6)
      {
        char sm_buf[64]{};
        std::snprintf(
            sm_buf,
            sizeof(sm_buf),
            "ShaderModel6_6 (highest=0x%X)",
            static_cast<unsigned>(caps.highest_shader_model));
        append_item(sm_buf);
      }
      if (!caps.has_root_signature_1_1)
        append_item("RootSignature1_1");
      if (!caps.wave_ops)
        append_item("WaveOps");
      if (!caps.int64_shader_ops)
        append_item("Int64ShaderOps");
      *out_missing_reason = "missing required D3D12 features: " + missing;
    }
  }
}

[[nodiscard]] inline bool should_use_group_shared_int64_atomics(
    const AdapterInfo &info,
    const ContextOptions &opts) noexcept
{
  return info.supports_atomic_int64_group_shared && !opts.disable_group_shared_int64_atomics;
}

} // namespace barygrad::d3d12::detail
