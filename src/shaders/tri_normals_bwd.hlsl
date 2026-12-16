// tri_normals_bwd.hlsl — Accumulates unnormalized face normal gradients into vertex positions
// using a 512-entry on-chip groupshared hash accumulator to coalesce shared-vertex CAS atomics.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint num_triangles;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<float> dL_d_normals : register(t2);
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);

static const uint kHashCap = 512u;
static const uint kHashMask = kHashCap - 1u;
static const uint kEmptyKey = 0xFFFFFFFFu;
static const uint kBlockThreads = 128u;
static const uint kGridStride1D = 65535u * kBlockThreads;

groupshared uint gs_vtx[kHashCap];
groupshared uint gs_gx[kHashCap];
groupshared uint gs_gy[kHashCap];
groupshared uint gs_gz[kHashCap];

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

void atomicAddFloatGs(uint slot, float gx, float gy, float gz)
{
  if (gx != 0.0f && isfinite(gx))
  {
    uint exp_x = gs_gx[slot];
    [allow_uav_condition] while (true)
    {
      uint des = asuint(asfloat(exp_x) + gx);
      uint orig;
      InterlockedCompareExchange(gs_gx[slot], exp_x, des, orig);
      if (orig == exp_x) break;
      exp_x = orig;
    }
  }
  if (gy != 0.0f && isfinite(gy))
  {
    uint exp_y = gs_gy[slot];
    [allow_uav_condition] while (true)
    {
      uint des = asuint(asfloat(exp_y) + gy);
      uint orig;
      InterlockedCompareExchange(gs_gy[slot], exp_y, des, orig);
      if (orig == exp_y) break;
      exp_y = orig;
    }
  }
  if (gz != 0.0f && isfinite(gz))
  {
    uint exp_z = gs_gz[slot];
    [allow_uav_condition] while (true)
    {
      uint des = asuint(asfloat(exp_z) + gz);
      uint orig;
      InterlockedCompareExchange(gs_gz[slot], exp_z, des, orig);
      if (orig == exp_z) break;
      exp_z = orig;
    }
  }
}

void scatter_or_coalesce(uint vi, float3 g)
{
  if ((g.x == 0.0f) & (g.y == 0.0f) & (g.z == 0.0f))
    return;

  uint h = (vi * 2654435761u) & kHashMask;
  [unroll] for (uint p = 0u; p < 4u; ++p)
  {
    uint slot = (h + p) & kHashMask;
    uint cur = gs_vtx[slot];
    if (cur == vi)
    {
      atomicAddFloatGs(slot, g.x, g.y, g.z);
      return;
    }
    if (cur == kEmptyKey)
    {
      uint prev;
      InterlockedCompareExchange(gs_vtx[slot], kEmptyKey, vi, prev);
      if (prev == kEmptyKey || prev == vi)
      {
        atomicAddFloatGs(slot, g.x, g.y, g.z);
        return;
      }
    }
  }
  atomicAddFloat3(dL_d_positions_u32, vi, g);
}

[numthreads(128, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
  uint group_base = gid.x * kBlockThreads;
  while (group_base < num_triangles)
  {
    [unroll] for (uint s = 0u; s < kHashCap; s += kBlockThreads)
    {
      uint idx = s + gi;
      gs_vtx[idx] = kEmptyKey;
      gs_gx[idx] = 0u;
      gs_gy[idx] = 0u;
      gs_gz[idx] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint t = group_base + gi;
    if (t < num_triangles)
    {
      uint i0 = indices[3u * t + 0u];
      uint i1 = indices[3u * t + 1u];
      uint i2 = indices[3u * t + 2u];
      if ((i0 < num_vertices) & (i1 < num_vertices) & (i2 < num_vertices))
      {
        float3 p0 = load_pos(i0);
        float3 p1 = load_pos(i1);
        float3 p2 = load_pos(i2);
        float3 gn = float3(dL_d_normals[3u * t + 0u], dL_d_normals[3u * t + 1u], dL_d_normals[3u * t + 2u]);

        scatter_or_coalesce(i0, cross(p1 - p2, gn));
        scatter_or_coalesce(i1, cross(p2 - p0, gn));
        scatter_or_coalesce(i2, cross(p0 - p1, gn));
      }
    }
    GroupMemoryBarrierWithGroupSync();

    [unroll] for (uint s = 0u; s < kHashCap; s += kBlockThreads)
    {
      uint idx = s + gi;
      uint vi = gs_vtx[idx];
      if (vi != kEmptyKey)
      {
        float3 g = float3(asfloat(gs_gx[idx]), asfloat(gs_gy[idx]), asfloat(gs_gz[idx]));
        atomicAddFloat3(dL_d_positions_u32, vi, g);
      }
    }
    GroupMemoryBarrierWithGroupSync();

    if (kGridStride1D > num_triangles - group_base)
      break;
    group_base += kGridStride1D;
  }
}
