// tri_normals_bwd.hlsl — Accumulates unnormalized face normal gradients into vertex positions.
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

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint t = dtid.x; t < num_triangles; t = (kGridStride1D <= num_triangles - t) ? (t + kGridStride1D) : num_triangles)
  {
    uint i0 = indices[3u * t + 0u];
    uint i1 = indices[3u * t + 1u];
    uint i2 = indices[3u * t + 2u];
    if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
      continue;

    float3 p0 = load_pos(i0);
    float3 p1 = load_pos(i1);
    float3 p2 = load_pos(i2);
    float3 gn = float3(dL_d_normals[3u * t + 0u], dL_d_normals[3u * t + 1u], dL_d_normals[3u * t + 2u]);

    float3 g0 = cross(p1 - p2, gn);
    float3 g1 = cross(p2 - p0, gn);
    float3 g2 = cross(p0 - p1, gn);

    atomicAddFloat(dL_d_positions_u32, 3u * i0 + 0u, g0.x);
    atomicAddFloat(dL_d_positions_u32, 3u * i0 + 1u, g0.y);
    atomicAddFloat(dL_d_positions_u32, 3u * i0 + 2u, g0.z);
    atomicAddFloat(dL_d_positions_u32, 3u * i1 + 0u, g1.x);
    atomicAddFloat(dL_d_positions_u32, 3u * i1 + 1u, g1.y);
    atomicAddFloat(dL_d_positions_u32, 3u * i1 + 2u, g1.z);
    atomicAddFloat(dL_d_positions_u32, 3u * i2 + 0u, g2.x);
    atomicAddFloat(dL_d_positions_u32, 3u * i2 + 1u, g2.y);
    atomicAddFloat(dL_d_positions_u32, 3u * i2 + 2u, g2.z);
  }
}
