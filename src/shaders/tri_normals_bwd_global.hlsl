// tri_normals_bwd_global.hlsl — Fallback face-normal gradient scatter without groupshared 64-bit atomics.
// Uses 2-triangles/thread vertex reuse + intra-thread shared-vertex register coalescing + root-descriptor i64 atomics.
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
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u1);

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

static const uint kGridStrideGroups = 65535u;
static const uint kTrisPerGroup = 512u;

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint group_idx = gid.y * kGridStrideGroups + gid.x;
  uint t_base = group_idx * kTrisPerGroup;
  if (t_base >= num_triangles)
    return;

  uint ov0 = 0xFFFFFFFFu, ov1 = 0xFFFFFFFFu, ov2 = 0xFFFFFFFFu;
  uint ov3 = 0xFFFFFFFFu, ov4 = 0xFFFFFFFFu, ov5 = 0xFFFFFFFFu;
  float3 og0 = float3(0.0f, 0.0f, 0.0f);
  float3 og1 = float3(0.0f, 0.0f, 0.0f);
  float3 og2 = float3(0.0f, 0.0f, 0.0f);
  float3 og3 = float3(0.0f, 0.0f, 0.0f);
  float3 og4 = float3(0.0f, 0.0f, 0.0f);
  float3 og5 = float3(0.0f, 0.0f, 0.0f);

  uint t = t_base + gtid.x * 2u;
  if (t < num_triangles)
  {
    uint i0 = indices[3u * t + 0u];
    uint i1 = indices[3u * t + 1u];
    uint i2 = indices[3u * t + 2u];
    bool valid0 = (i0 < num_vertices) & (i1 < num_vertices) & (i2 < num_vertices);

    float3 p0 = valid0 ? load_pos(i0) : float3(0.0f, 0.0f, 0.0f);
    float3 p1 = valid0 ? load_pos(i1) : float3(0.0f, 0.0f, 0.0f);
    float3 p2 = valid0 ? load_pos(i2) : float3(0.0f, 0.0f, 0.0f);
    float3 gn0 = valid0 ? float3(dL_d_normals[3u * t + 0u], dL_d_normals[3u * t + 1u], dL_d_normals[3u * t + 2u]) : float3(0.0f, 0.0f, 0.0f);
    if (valid0)
    {
      ov0 = i0; og0 = cross(p1 - p2, gn0);
      ov1 = i1; og1 = cross(p2 - p0, gn0);
      ov2 = i2; og2 = cross(p0 - p1, gn0);
    }

    uint t1 = t + 1u;
    if (t1 < num_triangles)
    {
      uint j0 = indices[3u * t1 + 0u];
      uint j1 = indices[3u * t1 + 1u];
      uint j2 = indices[3u * t1 + 2u];
      if ((j0 < num_vertices) & (j1 < num_vertices) & (j2 < num_vertices))
      {
        float3 q0 = (valid0 && j0 == i0) ? p0 : ((valid0 && j0 == i1) ? p1 : ((valid0 && j0 == i2) ? p2 : load_pos(j0)));
        float3 q1 = (valid0 && j1 == i0) ? p0 : ((valid0 && j1 == i1) ? p1 : ((valid0 && j1 == i2) ? p2 : load_pos(j1)));
        float3 q2 = (valid0 && j2 == i0) ? p0 : ((valid0 && j2 == i1) ? p1 : ((valid0 && j2 == i2) ? p2 : load_pos(j2)));
        float3 gn1 = float3(dL_d_normals[3u * t1 + 0u], dL_d_normals[3u * t1 + 1u], dL_d_normals[3u * t1 + 2u]);
        float3 h0 = cross(q1 - q2, gn1);
        float3 h1 = cross(q2 - q0, gn1);
        float3 h2 = cross(q0 - q1, gn1);

        if (valid0 && j0 == i0) og0 += h0;
        else if (valid0 && j0 == i1) og1 += h0;
        else if (valid0 && j0 == i2) og2 += h0;
        else { ov3 = j0; og3 = h0; }

        if (valid0 && j1 == i0) og0 += h1;
        else if (valid0 && j1 == i1) og1 += h1;
        else if (valid0 && j1 == i2) og2 += h1;
        else { ov4 = j1; og4 = h1; }

        if (valid0 && j2 == i0) og0 += h2;
        else if (valid0 && j2 == i1) og1 += h2;
        else if (valid0 && j2 == i2) og2 += h2;
        else { ov5 = j2; og5 = h2; }
      }
    }
  }

  [loop] for (uint e = 0u; e < 6u; ++e)
  {
    uint vi = (e == 0u) ? ov0 : ((e == 1u) ? ov1 : ((e == 2u) ? ov2 : ((e == 3u) ? ov3 : ((e == 4u) ? ov4 : ov5))));
    if (vi == 0xFFFFFFFFu)
      continue;
    float3 g = (e == 0u) ? og0 : ((e == 1u) ? og1 : ((e == 2u) ? og2 : ((e == 3u) ? og3 : ((e == 4u) ? og4 : og5))));
    atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, vi, g);
  }
}
