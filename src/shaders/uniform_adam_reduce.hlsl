// uniform_adam_reduce.hlsl — Checks gradient finiteness and reduces global max of candidate 2nd moments.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_elements;
  uint vector_dim;
  uint policy; // 0 = SkipIteration, 1 = SkipElement
  uint zero_grad;
  float lr;
  float beta1;
  float beta2;
  float eps;
  float om_b1;
  float om_b2;
  float2 _pad;
};

StructuredBuffer<uint> grads_u32 : register(t0);
StructuredBuffer<float> g2 : register(t1);
RWStructuredBuffer<uint> state_buf : register(u0); // [0]=step,[1]=skipped,[2]=has_non_finite,[3]=max_g2_bits,[4]=c1,[5]=c2,[6]=do_update,[7]=step_scale

groupshared uint gs_bad[256];
groupshared uint gs_max[256];

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  uint local_bad = 0u;
  uint local_max = 0u;

  for (uint i = dtid.x; i < num_elements; i = (kGridStride1D <= num_elements - i) ? (i + kGridStride1D) : num_elements)
  {
    uint base = i * vector_dim;
    bool ok = true;
    float sq = 0.0f;
    for (uint d = 0u; d < vector_dim; ++d)
    {
      float g = asfloat(grads_u32[base + d]);
      ok = ok & isfinite(g);
      sq += g * g;
    }

    local_bad |= ok ? 0u : 1u;
    float cand = beta2 * g2[i] + om_b2 * sq;
    uint cand_bits = (ok & (cand > 0.0f)) ? asuint(cand) : 0u;
    local_max = max(local_max, cand_bits);
  }

  gs_bad[gi] = local_bad;
  gs_max[gi] = local_max;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 128u; stride > 0u; stride >>= 1)
  {
    if (gi < stride)
    {
      gs_bad[gi] |= gs_bad[gi + stride];
      gs_max[gi] = max(gs_max[gi], gs_max[gi + stride]);
    }
    GroupMemoryBarrierWithGroupSync();
  }

  if (gi == 0u)
  {
    if (gs_bad[0] != 0u)
      InterlockedOr(state_buf[2], 1u);
    if (gs_max[0] != 0u)
      InterlockedMax(state_buf[3], gs_max[0]);
  }
}
