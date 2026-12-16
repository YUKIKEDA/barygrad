// elastic_bbox_reduce.hlsl — Parallel two-pass bounding box reduction + isotropic scale factor.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_sources;
  uint num_queries;
  uint mode;         // 0 = reduce inputs to partial_bbox, 1 = finalize bounds[0]
  uint num_partials; // number of partial groups produced by mode 0
};

StructuredBuffer<float> src_pos : register(t0);
StructuredBuffer<float> qry_pos : register(t1);
RWStructuredBuffer<float4> partial_bbox : register(u0); // [2*g+0]=min, [2*g+1]=max
RWStructuredBuffer<float4> out_bounds : register(u1);   // [0]=float4(bmin.xyz, inv_extent)

groupshared float3 gs_min[256];
groupshared float3 gs_max[256];

static const float kBigF = 3.402823466e+38f;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{
  float3 lmin = float3(kBigF, kBigF, kBigF);
  float3 lmax = float3(-kBigF, -kBigF, -kBigF);

  if (mode == 0u)
  {
    uint total = num_sources + num_queries;
    uint stride = num_partials * 256u;
    for (uint idx = dtid.x; idx < total; idx = (stride <= total - idx) ? (idx + stride) : total)
    {
      float3 p;
      if (idx < num_sources)
      {
        p = float3(src_pos[3u * idx + 0u], src_pos[3u * idx + 1u], src_pos[3u * idx + 2u]);
      }
      else
      {
        uint q = idx - num_sources;
        p = float3(qry_pos[3u * q + 0u], qry_pos[3u * q + 1u], qry_pos[3u * q + 2u]);
      }
      lmin = min(lmin, p);
      lmax = max(lmax, p);
    }
  }
  else
  {
    for (uint p = gtid.x; p < num_partials; p += 256u)
    {
      lmin = min(lmin, partial_bbox[2u * p + 0u].xyz);
      lmax = max(lmax, partial_bbox[2u * p + 1u].xyz);
    }
  }

  gs_min[gtid.x] = lmin;
  gs_max[gtid.x] = lmax;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint s = 128u; s > 0u; s >>= 1u)
  {
    if (gtid.x < s)
    {
      gs_min[gtid.x] = min(gs_min[gtid.x], gs_min[gtid.x + s]);
      gs_max[gtid.x] = max(gs_max[gtid.x], gs_max[gtid.x + s]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  if (gtid.x == 0u)
  {
    if (mode == 0u)
    {
      partial_bbox[2u * gid.x + 0u] = float4(gs_min[0], 0.0f);
      partial_bbox[2u * gid.x + 1u] = float4(gs_max[0], 0.0f);
    }
    else
    {
      float3 bmin = gs_min[0];
      float3 bmax = gs_max[0];
      float3 ext = bmax - bmin;
      float max_dim = max(max(ext.x, ext.y), max(ext.z, 1e-12f));
      out_bounds[0] = float4(bmin, 1.0f / max_dim);
    }
  }
}
