// radix_scatter.hlsl — Deterministic stable 8-bit radix scatter over 1024-element tiles (zero wave intrinsics).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count;
  uint num_tiles;
  uint pass_idx;
  uint _pad;
};

StructuredBuffer<uint2> in_keys : register(t0);
StructuredBuffer<uint> in_vals : register(t1);
StructuredBuffer<uint> tile_offsets : register(t2); // [bucket * num_tiles + tile_id]
RWStructuredBuffer<uint2> out_keys : register(u0);
RWStructuredBuffer<uint> out_vals : register(u1);

groupshared uint gs_bucket_base[256];
groupshared uint gs_seg[1024]; // 256 buckets * 4 uints (16 byte-packed segments of 16 threads)
groupshared uint gs_thread_bkt[256];

uint extract_digit(uint2 key, uint p)
{
  uint word = (p < 4u) ? key.x : key.y;
  uint shift = (p & 3u) * 8u;
  return (word >> shift) & 0xFFu;
}

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint tile_id = gid.x;
  uint tile_base = tile_id * 1024u;
  gs_bucket_base[gtid.x] = tile_offsets[gtid.x * num_tiles + tile_id];
  GroupMemoryBarrierWithGroupSync();

  uint seg = gtid.x >> 4u;
  uint seg_base = gtid.x & ~15u;

  for (uint batch = 0u; batch < 4u; ++batch)
  {
    gs_seg[gtid.x + 0u] = 0u;
    gs_seg[gtid.x + 256u] = 0u;
    gs_seg[gtid.x + 512u] = 0u;
    gs_seg[gtid.x + 768u] = 0u;

    uint idx = tile_base + batch * 256u + gtid.x;
    bool valid = (idx < count);
    uint2 k = uint2(0u, 0u);
    uint val = 0u;
    uint bkt = 0u;
    if (valid)
    {
      k = in_keys[idx];
      val = in_vals[idx];
      bkt = extract_digit(k, pass_idx);
    }
    gs_thread_bkt[gtid.x] = valid ? bkt : 0xFFFFFFFFu;
    GroupMemoryBarrierWithGroupSync();

    if (valid)
    {
      uint dummy;
      InterlockedAdd(gs_seg[bkt * 4u + (seg >> 2u)], 1u << ((seg & 3u) * 8u), dummy);
    }
    GroupMemoryBarrierWithGroupSync();

    // Thread gtid.x owns bucket gtid.x: scan 16 byte counters in registers and store prefixes.
    uint b_off = gtid.x * 4u;
    uint carry = 0u;
    [unroll]
    for (uint w = 0u; w < 4u; ++w)
    {
      uint packed = gs_seg[b_off + w];
      uint c0 = packed & 0xFFu;
      uint c1 = (packed >> 8u) & 0xFFu;
      uint c2 = (packed >> 16u) & 0xFFu;
      uint c3 = (packed >> 24u) & 0xFFu;
      uint p0 = carry;
      uint p1 = p0 + c0;
      uint p2 = p1 + c1;
      uint p3 = p2 + c2;
      carry = p3 + c3;
      gs_seg[b_off + w] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (valid)
    {
      uint seg_pref = (gs_seg[bkt * 4u + (seg >> 2u)] >> ((seg & 3u) * 8u)) & 0xFFu;
      uint intra = 0u;
      for (uint m = seg_base; m < gtid.x; ++m)
      {
        if (gs_thread_bkt[m] == bkt)
          ++intra;
      }
      uint dst = gs_bucket_base[bkt] + seg_pref + intra;
      out_keys[dst] = k;
      out_vals[dst] = val;
    }
    GroupMemoryBarrierWithGroupSync();

    gs_bucket_base[gtid.x] += carry;
    GroupMemoryBarrierWithGroupSync();
  }
}
