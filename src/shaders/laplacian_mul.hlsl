// laplacian_mul.hlsl — Symmetric graph Laplacian L = D - A sparse matrix multiply & L2 loss/grad.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint mode;            // 0: out = L * in; 1: out = L * in - ref (+loss); 2: out += scale * (L * in)
  float scale;
  uint accumulate_loss; // 1 = reduce scale * ||diff||^2 into loss_accum_u32[0] (mode 1)
};

StructuredBuffer<uint> vtx2idx_offset : register(t0);
StructuredBuffer<uint> idx2vtx : register(t1);
StructuredBuffer<float> in_vec : register(t2);
StructuredBuffer<float> ref_lap : register(t3);

RWStructuredBuffer<uint> out_u32 : register(u0);
RWStructuredBuffer<uint> loss_accum_u32 : register(u1);

groupshared float gs_loss[256];

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  float local_loss = 0.0f;

  for (uint i = dtid.x; i < num_vertices; i = (kGridStride1D <= num_vertices - i) ? (i + kGridStride1D) : num_vertices)
  {
    uint beg = vtx2idx_offset[i];
    uint end = vtx2idx_offset[i + 1u];
    float deg = (float)(end - beg);

    float3 acc = deg * float3(in_vec[3u * i + 0u], in_vec[3u * i + 1u], in_vec[3u * i + 2u]);
    for (uint k = beg; k < end; ++k)
    {
      uint j = idx2vtx[k];
      acc -= float3(in_vec[3u * j + 0u], in_vec[3u * j + 1u], in_vec[3u * j + 2u]);
    }

    if (mode == 0u)
    {
      out_u32[3u * i + 0u] = asuint(acc.x);
      out_u32[3u * i + 1u] = asuint(acc.y);
      out_u32[3u * i + 2u] = asuint(acc.z);
    }
    else if (mode == 1u)
    {
      float3 diff = acc - float3(ref_lap[3u * i + 0u], ref_lap[3u * i + 1u], ref_lap[3u * i + 2u]);
      out_u32[3u * i + 0u] = asuint(diff.x);
      out_u32[3u * i + 1u] = asuint(diff.y);
      out_u32[3u * i + 2u] = asuint(diff.z);
      if (accumulate_loss != 0u)
        local_loss += scale * dot(diff, diff);
    }
    else
    {
      float3 g = scale * acc;
      out_u32[3u * i + 0u] = asuint(asfloat(out_u32[3u * i + 0u]) + g.x);
      out_u32[3u * i + 1u] = asuint(asfloat(out_u32[3u * i + 1u]) + g.y);
      out_u32[3u * i + 2u] = asuint(asfloat(out_u32[3u * i + 2u]) + g.z);
    }
  }

  if ((mode == 1u) & (accumulate_loss != 0u))
  {
    gs_loss[gi] = local_loss;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1)
    {
      if (gi < stride)
        gs_loss[gi] += gs_loss[gi + stride];
      GroupMemoryBarrierWithGroupSync();
    }

    if ((gi == 0u) & (gs_loss[0] != 0.0f))
      atomicAddFloat(loss_accum_u32, 0u, gs_loss[0]);
  }
}
