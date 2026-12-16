// normal_reg_gather_bwd.hlsl — Atomic-free per-vertex gather of face-normal gradients via CSR incidence table.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint num_triangles;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint> vtx2inc_offset : register(t2);
StructuredBuffer<uint> inc2tri_corner : register(t3);
StructuredBuffer<float> grad_normals : register(t4);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint v = dtid.x; v < num_vertices; v = (kGridStride1D <= num_vertices - v) ? (v + kGridStride1D) : num_vertices)
  {
    uint row_beg = vtx2inc_offset[v];
    uint row_end = vtx2inc_offset[v + 1u];
    float3 acc = float3(0.0f, 0.0f, 0.0f);
    for (uint k = row_beg; k < row_end; ++k)
    {
      uint packed = inc2tri_corner[k];
      uint t = packed >> 2u;
      uint c = packed & 3u;
      if (t >= num_triangles)
        continue;
      uint i0 = indices[3u * t + 0u];
      uint i1 = indices[3u * t + 1u];
      uint i2 = indices[3u * t + 2u];
      uint va = (c == 0u) ? i1 : ((c == 1u) ? i2 : i0);
      uint vb = (c == 0u) ? i2 : ((c == 1u) ? i0 : i1);
      if ((va >= num_vertices) | (vb >= num_vertices))
        continue;
      float3 edge = load_pos(va) - load_pos(vb);
      float3 gn = float3(grad_normals[3u * t + 0u], grad_normals[3u * t + 1u], grad_normals[3u * t + 2u]);
      acc += cross(edge, gn);
    }
    if ((acc.x != 0.0f) | (acc.y != 0.0f) | (acc.z != 0.0f))
    {
      uint base = 3u * v;
      dL_d_positions_u32[base + 0u] = asuint(asfloat(dL_d_positions_u32[base + 0u]) + acc.x);
      dL_d_positions_u32[base + 1u] = asuint(asfloat(dL_d_positions_u32[base + 1u]) + acc.y);
      dL_d_positions_u32[base + 2u] = asuint(asfloat(dL_d_positions_u32[base + 2u]) + acc.z);
    }
  }
}
