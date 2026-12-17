// elastic_gather_sources.hlsl — Gathers Morton-sorted source positions/radii/RHS and optional leaf representative keys.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_sources;
  uint use_per_vertex_rad;
  float fixed_radius;
  float min_radius;
  uint write_leaf_keys;
  uint key_is_32bit;
  uint use_components;
  uint _pad;
};

StructuredBuffer<float> src_pos : register(t0);
StructuredBuffer<float> in_rhs : register(t1);
StructuredBuffer<uint> src_perm : register(t2);
StructuredBuffer<float> src_rad : register(t3);
StructuredBuffer<uint> sorted_keys_raw : register(t4);
StructuredBuffer<uint> src_comp : register(t5);

RWStructuredBuffer<float4> out_pos_eps : register(u0);
RWStructuredBuffer<uint4> out_rhs : register(u1);
RWStructuredBuffer<uint2> out_leaf_keys : register(u2);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint k = dtid.x; k < num_sources; k = (kGridStride1D <= num_sources - k) ? (k + kGridStride1D) : num_sources)
  {
    uint si = src_perm[k];
    float3 p = float3(src_pos[3u * si + 0u], src_pos[3u * si + 1u], src_pos[3u * si + 2u]);
    float3 f = float3(in_rhs[3u * si + 0u], in_rhs[3u * si + 1u], in_rhs[3u * si + 2u]);
    float raw_rad = (use_per_vertex_rad != 0u) ? src_rad[si] : fixed_radius;
    float eps = max(raw_rad, min_radius);

    out_pos_eps[k] = float4(p, eps);
    uint comp_u = (use_components != 0u) ? src_comp[si] : 0u;
    out_rhs[k] = uint4(asuint(f.x), asuint(f.y), asuint(f.z), comp_u);
    if (write_leaf_keys != 0u && (k & 31u) == 0u)
    {
      out_leaf_keys[k >> 5u] = (key_is_32bit != 0u)
          ? uint2(0u, sorted_keys_raw[k])
          : uint2(sorted_keys_raw[2u * k + 0u], sorted_keys_raw[2u * k + 1u]);
    }
  }
}
