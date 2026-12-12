#pragma once

#include "barygrad/version.hpp"
#include "barygrad/types.hpp"
#include "barygrad/cpu/ops.hpp"

#if defined(BARYGRAD_HAS_D3D12)
#include "barygrad/d3d12/context.hpp"
#include "barygrad/d3d12/ops.hpp"
#include "barygrad/d3d12/optimizer.hpp"
#endif
