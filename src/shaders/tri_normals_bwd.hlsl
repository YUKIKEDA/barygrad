// tri_normals_bwd.hlsl — Accumulates unnormalized face normal gradients into vertex positions
// Uses SM 6.6 64-bit hardware InterlockedAdd accumulators (zero L2 CAS stalls / zero shared barriers).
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

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint num_pos_floats = num_vertices * 3u;
  uint t = dtid.x;
  while (t < num_triangles)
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

      atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, num_pos_floats, i0, cross(p1 - p2, gn));
      atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, num_pos_floats, i1, cross(p2 - p0, gn));
      atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, num_pos_floats, i2, cross(p0 - p1, gn));
    }

    if (kGridStride1D > num_triangles - t)
      break;
    t += kGridStride1D;
  }
}
