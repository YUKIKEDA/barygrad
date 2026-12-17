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
  uint t = dtid.x * 2u;
  uint stride = kGridStride1D * 2u;
  while (t < num_triangles)
  {
    uint i0 = indices[3u * t + 0u];
    uint i1 = indices[3u * t + 1u];
    uint i2 = indices[3u * t + 2u];
    bool valid0 = (i0 < num_vertices) & (i1 < num_vertices) & (i2 < num_vertices);

    float3 p0 = valid0 ? load_pos(i0) : float3(0.0f, 0.0f, 0.0f);
    float3 p1 = valid0 ? load_pos(i1) : float3(0.0f, 0.0f, 0.0f);
    float3 p2 = valid0 ? load_pos(i2) : float3(0.0f, 0.0f, 0.0f);
    float3 gn0 = valid0 ? float3(dL_d_normals[3u * t + 0u], dL_d_normals[3u * t + 1u], dL_d_normals[3u * t + 2u]) : float3(0.0f, 0.0f, 0.0f);
    float3 g0 = valid0 ? cross(p1 - p2, gn0) : float3(0.0f, 0.0f, 0.0f);
    float3 g1 = valid0 ? cross(p2 - p0, gn0) : float3(0.0f, 0.0f, 0.0f);
    float3 g2 = valid0 ? cross(p0 - p1, gn0) : float3(0.0f, 0.0f, 0.0f);

    uint t1 = t + 1u;
    uint j0 = 0u, j1 = 0u, j2 = 0u;
    float3 h0 = float3(0.0f, 0.0f, 0.0f);
    float3 h1 = float3(0.0f, 0.0f, 0.0f);
    float3 h2 = float3(0.0f, 0.0f, 0.0f);
    bool emit1 = false;
    if (t1 < num_triangles)
    {
      j0 = indices[3u * t1 + 0u];
      j1 = indices[3u * t1 + 1u];
      j2 = indices[3u * t1 + 2u];
      if ((j0 < num_vertices) & (j1 < num_vertices) & (j2 < num_vertices))
      {
        float3 q0 = (valid0 && j0 == i0) ? p0 : ((valid0 && j0 == i1) ? p1 : ((valid0 && j0 == i2) ? p2 : load_pos(j0)));
        float3 q1 = (valid0 && j1 == i0) ? p0 : ((valid0 && j1 == i1) ? p1 : ((valid0 && j1 == i2) ? p2 : load_pos(j1)));
        float3 q2 = (valid0 && j2 == i0) ? p0 : ((valid0 && j2 == i1) ? p1 : ((valid0 && j2 == i2) ? p2 : load_pos(j2)));
        float3 gn1 = float3(dL_d_normals[3u * t1 + 0u], dL_d_normals[3u * t1 + 1u], dL_d_normals[3u * t1 + 2u]);
        h0 = cross(q1 - q2, gn1);
        h1 = cross(q2 - q0, gn1);
        h2 = cross(q0 - q1, gn1);

        bool e0 = true, e1 = true, e2 = true;
        if (valid0 && j0 == i0) { g0 += h0; h0 = float3(0.0f, 0.0f, 0.0f); e0 = false; }
        else if (valid0 && j0 == i1) { g1 += h0; h0 = float3(0.0f, 0.0f, 0.0f); e0 = false; }
        else if (valid0 && j0 == i2) { g2 += h0; h0 = float3(0.0f, 0.0f, 0.0f); e0 = false; }

        if (valid0 && j1 == i0) { g0 += h1; h1 = float3(0.0f, 0.0f, 0.0f); e1 = false; }
        else if (valid0 && j1 == i1) { g1 += h1; h1 = float3(0.0f, 0.0f, 0.0f); e1 = false; }
        else if (valid0 && j1 == i2) { g2 += h1; h1 = float3(0.0f, 0.0f, 0.0f); e1 = false; }

        if (valid0 && j2 == i0) { g0 += h2; h2 = float3(0.0f, 0.0f, 0.0f); e2 = false; }
        else if (valid0 && j2 == i1) { g1 += h2; h2 = float3(0.0f, 0.0f, 0.0f); e2 = false; }
        else if (valid0 && j2 == i2) { g2 += h2; h2 = float3(0.0f, 0.0f, 0.0f); e2 = false; }

        emit1 = e0 || e1 || e2;
      }
    }

    if (valid0)
      atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, i0, i1, i2, g0, g1, g2);
    if (emit1)
      atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, j0, j1, j2, h0, h1, h2);

    if (stride > num_triangles - t)
      break;
    t += stride;
  }
}
