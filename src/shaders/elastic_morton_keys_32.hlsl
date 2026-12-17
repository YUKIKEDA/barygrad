// elastic_morton_keys_32.hlsl — Encodes 11-11-10-bit (32-bit) Morton keys + identity indices (N <= 1,048,576).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count;
  uint3 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<float4> bounds : register(t1);
RWStructuredBuffer<uint> out_keys : register(u0);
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

uint encode_morton_32(float3 p, float3 bmin, float inv_extent)
{
  float3 s = clamp((p - bmin) * inv_extent, 0.0f, 1.0f);
  uint qx = min((uint)(s.x * 2047.0f), 2047u);
  uint qy = min((uint)(s.y * 2047.0f), 2047u);
  uint qz = min((uint)(s.z * 1023.0f), 1023u);
  uint m30 = (expand_bits_10(qx >> 1u) << 2u) |
             (expand_bits_10(qy >> 1u) << 1u) |
             expand_bits_10(qz);
  return (m30 << 2u) | ((qx & 1u) << 1u) | (qy & 1u);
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
    out_keys[i] = encode_morton_32(p, bmin, inv_extent);
    out_vals[i] = i;
  }
}
