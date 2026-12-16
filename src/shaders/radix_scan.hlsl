// radix_scan.hlsl — Multi-pass exclusive prefix sum (1024-entry blocks + single-group carry scan).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint total_entries;
  uint num_blocks;
  uint mode; // 0 = per-block scan -> block_sums, 1 = scan block_sums, 2 = add block_sums back
  uint _pad;
};

RWStructuredBuffer<uint> data : register(u0);
RWStructuredBuffer<uint> block_sums : register(u1);

groupshared uint gs_scan[256];
groupshared uint gs_carry;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  if (mode == 0u)
  {
    uint base = gid.x * 1024u + gtid.x * 4u;
    uint v0 = (base + 0u < total_entries) ? data[base + 0u] : 0u;
    uint v1 = (base + 1u < total_entries) ? data[base + 1u] : 0u;
    uint v2 = (base + 2u < total_entries) ? data[base + 2u] : 0u;
    uint v3 = (base + 3u < total_entries) ? data[base + 3u] : 0u;
    uint total = v0 + v1 + v2 + v3;

    gs_scan[gtid.x] = total;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint off = 1u; off < 256u; off <<= 1u)
    {
      uint add_v = (gtid.x >= off) ? gs_scan[gtid.x - off] : 0u;
      GroupMemoryBarrierWithGroupSync();
      gs_scan[gtid.x] += add_v;
      GroupMemoryBarrierWithGroupSync();
    }

    uint inc = gs_scan[gtid.x];
    uint exc = inc - total;
    if (base + 0u < total_entries) data[base + 0u] = exc;
    if (base + 1u < total_entries) data[base + 1u] = exc + v0;
    if (base + 2u < total_entries) data[base + 2u] = exc + v0 + v1;
    if (base + 3u < total_entries) data[base + 3u] = exc + v0 + v1 + v2;

    if (gtid.x == 255u)
      block_sums[gid.x] = inc;
  }
  else if (mode == 1u)
  {
    if (gtid.x == 0u)
      gs_carry = 0u;
    GroupMemoryBarrierWithGroupSync();

    for (uint cbase = 0u; cbase < num_blocks; cbase += 256u)
    {
      uint bi = cbase + gtid.x;
      uint v = (bi < num_blocks) ? block_sums[bi] : 0u;
      gs_scan[gtid.x] = v;
      GroupMemoryBarrierWithGroupSync();

      [unroll]
      for (uint off = 1u; off < 256u; off <<= 1u)
      {
        uint add_v = (gtid.x >= off) ? gs_scan[gtid.x - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gs_scan[gtid.x] += add_v;
        GroupMemoryBarrierWithGroupSync();
      }

      uint inc = gs_scan[gtid.x];
      uint carry = gs_carry;
      if (bi < num_blocks)
        block_sums[bi] = carry + (inc - v);
      GroupMemoryBarrierWithGroupSync();

      if (gtid.x == 255u)
        gs_carry = carry + inc;
      GroupMemoryBarrierWithGroupSync();
    }
  }
  else
  {
    uint add_off = block_sums[gid.x];
    uint base = gid.x * 1024u + gtid.x * 4u;
    if (base + 0u < total_entries) data[base + 0u] += add_off;
    if (base + 1u < total_entries) data[base + 1u] += add_off;
    if (base + 2u < total_entries) data[base + 2u] += add_off;
    if (base + 3u < total_entries) data[base + 3u] += add_off;
  }
}
