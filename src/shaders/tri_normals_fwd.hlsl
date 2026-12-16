// tri_normals_fwd.hlsl — Computes unnormalized triangle cross-product normals (p1 - p0) x (p2 - p0).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint num_triangles;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
RWStructuredBuffer<float> out_normals : register(u0);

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
    float3 n = cross(p1 - p0, p2 - p0);
    out_normals[3u * t + 0u] = n.x;
    out_normals[3u * t + 1u] = n.y;
    out_normals[3u * t + 2u] = n.z;
  }
}
