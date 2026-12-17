// project_clip_vertices.hlsl — Pre-projects positions to float4 clip-space coordinates (16 B/vtx)
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint num_vertices;
  uint3 _pad;
};

StructuredBuffer<float> positions : register(t0);
RWStructuredBuffer<float4> out_clips : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint vi = dtid.x;
  while (vi < num_vertices)
  {
    float3 p = float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
    out_clips[vi] = mul(float4(p, 1.0f), model_view_proj);

    if (kGridStride1D > num_vertices - vi)
      break;
    vi += kGridStride1D;
  }
}
