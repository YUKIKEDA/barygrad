// radix_histogram_32.hlsl — Computes 256-bin 8-bit radix histogram per 1024-element tile (32-bit keys).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count;
  uint num_tiles;
  uint pass_idx; // 0..3
  uint _pad;
};

StructuredBuffer<uint> in_keys : register(t0);
RWStructuredBuffer<uint> tile_hist : register(u0); // column-major [bucket * num_tiles + tile_id]

groupshared uint gs_hist[256];

uint extract_digit(uint key, uint p)
{
  return (key >> (p * 8u)) & 0xFFu;
}

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint tile_id = gid.x;
  gs_hist[gtid.x] = 0u;
  GroupMemoryBarrierWithGroupSync();

  uint tile_base = tile_id * 1024u;
  [unroll]
  for (uint b = 0u; b < 4u; ++b)
  {
    uint idx = tile_base + b * 256u + gtid.x;
    if (idx < count)
    {
      uint bkt = extract_digit(in_keys[idx], pass_idx);
      uint dummy;
      InterlockedAdd(gs_hist[bkt], 1u, dummy);
    }
  }
  GroupMemoryBarrierWithGroupSync();

  tile_hist[gtid.x * num_tiles + tile_id] = gs_hist[gtid.x];
}
