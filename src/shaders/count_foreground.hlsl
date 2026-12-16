// count_foreground.hlsl — Counts foreground pixels (tri_id != 0) into fg_and_loss_u32[1].
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_pixels;
  uint3 _pad;
};

StructuredBuffer<GeometryPixel> geom_buf : register(t0);
RWStructuredBuffer<uint> fg_and_loss_u32 : register(u0); // [0]=loss, [1]=fg_count

groupshared uint gs_cnt[256];

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  uint local_cnt = 0u;
  for (uint idx = dtid.x; idx < num_pixels; idx = (kGridStride1D <= num_pixels - idx) ? (idx + kGridStride1D) : num_pixels)
  {
    local_cnt += (geom_buf[idx].tri_id != 0u) ? 1u : 0u;
  }

  gs_cnt[gi] = local_cnt;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 128u; stride > 0u; stride >>= 1)
  {
    if (gi < stride)
      gs_cnt[gi] += gs_cnt[gi + stride];
    GroupMemoryBarrierWithGroupSync();
  }

  if ((gi == 0u) & (gs_cnt[0] != 0u))
    InterlockedAdd(fg_and_loss_u32[1], gs_cnt[0]);
}
