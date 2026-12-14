// project_vertices.hlsl — Pre-projects all mesh vertices once per iteration into L2-resident cache
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint _pad;
};

StructuredBuffer<float> positions : register(t0);
RWStructuredBuffer<ProjectedVertex> out_proj : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint vi = dtid.x;
  while (vi < num_vertices)
  {
    float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
    float4 c = mul(float4(p, 1.0f), model_view_proj);

    ProjectedVertex pv;
    pv.clip = c;
    if (c.w > 0.0f)
    {
      float inv_w = 1.0f / c.w;
      pv.inv_w = inv_w;
      pv.scr = ndc_to_screen(c.xy * inv_w, resolution);
      pv.depth = c.z * inv_w;
    }
    else
    {
      pv.inv_w = 0.0f;
      pv.scr = float2(-1e10f, -1e10f);
      pv.depth = 0.0f;
    }
    out_proj[vi] = pv;

    if (kGridStride1D > num_vertices - vi)
      break;
    vi += kGridStride1D;
  }
}
