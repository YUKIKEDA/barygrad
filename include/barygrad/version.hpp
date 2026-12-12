#pragma once

#define BARYGRAD_VERSION_MAJOR 0
#define BARYGRAD_VERSION_MINOR 1
#define BARYGRAD_VERSION_PATCH 0

namespace barygrad
{

inline constexpr int kVersionMajor = BARYGRAD_VERSION_MAJOR;
inline constexpr int kVersionMinor = BARYGRAD_VERSION_MINOR;
inline constexpr int kVersionPatch = BARYGRAD_VERSION_PATCH;

#if defined(BARYGRAD_HAS_D3D12)
inline constexpr bool kHasD3D12Backend = true;
#else
inline constexpr bool kHasD3D12Backend = false;
#endif

} // namespace barygrad
