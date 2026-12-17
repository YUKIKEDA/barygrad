// elastic_morton_keys.hlsl — Encodes 63-bit Morton keys as uint2(lo32, hi31) + identity indices.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count;
  uint use_components;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<float4> bounds : register(t1);
StructuredBuffer<uint> comp_ids : register(t2);
RWStructuredBuffer<uint2> out_keys : register(u0);
RWStructuredBuffer<uint> out_vals : register(u1);

uint expand_bits_10(uint v)
{
  uint x = v & 0x3FFu;
  x = (x | (x << 16u)) & 0x030000FFu;
  x = (x | (x << 8u)) & 0x0300F00Fu;
  x = (x | (x << 4u)) & 0x030C30C3u;
  x = (x | (x << 2u)) & 0x09249249u;
  return x;
}

uint2 encode_morton_63_u2(float3 p, float3 bmin, float inv_extent)
{
  float3 s = clamp((p - bmin) * inv_extent, 0.0f, 1.0f);
  float max_coord = (float)((1u << 21u) - 1u);
  uint3 q = (uint3)min(s * max_coord, max_coord);

  uint lo = expand_bits_10(q.z & 0x3FFu) |
            (expand_bits_10(q.y & 0x3FFu) << 1u) |
            (expand_bits_10(q.x & 0x3FFu) << 2u) |
            (((q.z >> 10u) & 1u) << 30u) |
            (((q.y >> 10u) & 1u) << 31u);

  uint hi_part = expand_bits_10(q.z >> 11u) |
                 (expand_bits_10(q.y >> 11u) << 1u) |
                 (expand_bits_10(q.x >> 11u) << 2u);
  uint hi = ((q.x >> 10u) & 1u) | (hi_part << 1u);
  return uint2(lo, hi);
}

uint encode_morton_32_u2(float3 p, float3 bmin, float inv_extent)
{
  float3 s = clamp((p - bmin) * inv_extent, 0.0f, 1.0f);
  uint qx = (uint)min(s.x * 2047.0f, 2047.0f);
  uint qy = (uint)min(s.y * 2047.0f, 2047.0f);
  uint qz = (uint)min(s.z * 1023.0f, 1023.0f);
  uint top30 = (expand_bits_10(qx >> 1u) << 2u) |
               (expand_bits_10(qy >> 1u) << 1u) |
               expand_bits_10(qz);
  return (top30 << 2u) | ((qx & 1u) << 1u) | (qy & 1u);
}

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  float4 bd = bounds[0];
  float3 bmin = bd.xyz;
  float inv_extent = bd.w;

  for (uint i = dtid.x; i < count; i = (kGridStride1D <= count - i) ? (i + kGridStride1D) : count)
  {
    float3 p = float3(positions[3u * i + 0u], positions[3u * i + 1u], positions[3u * i + 2u]);
    out_keys[i] = (use_components != 0u)
                      ? uint2(encode_morton_32_u2(p, bmin, inv_extent), comp_ids[i])
                      : encode_morton_63_u2(p, bmin, inv_extent);
    out_vals[i] = i;
  }
}
