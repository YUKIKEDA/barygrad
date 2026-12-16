// uniform_adam_apply.hlsl — Applies UniformAdam moments and parameter updates using global step_scale.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_elements;
  uint vector_dim;
  uint policy;
  uint zero_grad;
  float lr;
  float beta1;
  float beta2;
  float eps;
  float om_b1;
  float om_b2;
  float2 _pad;
};

StructuredBuffer<uint> state_buf : register(t0);

RWStructuredBuffer<float> params : register(u0);
RWStructuredBuffer<uint> grads_u32 : register(u1);
RWStructuredBuffer<float> g1 : register(u2);
RWStructuredBuffer<float> g2 : register(u3);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  bool do_update = (state_buf[6] != 0u);
  float step_scale = asfloat(state_buf[7]);

  for (uint i = dtid.x; i < num_elements; i = (kGridStride1D <= num_elements - i) ? (i + kGridStride1D) : num_elements)
  {
    uint base = i * vector_dim;
    if (do_update)
    {
      bool ok = true;
      float sq = 0.0f;
      for (uint d = 0u; d < vector_dim; ++d)
      {
        float g = asfloat(grads_u32[base + d]);
        ok = ok & isfinite(g);
        sq += g * g;
      }

      if (ok)
      {
        g2[i] = beta2 * g2[i] + om_b2 * sq;
        for (uint d = 0u; d < vector_dim; ++d)
        {
          float g = asfloat(grads_u32[base + d]);
          float g1_new = beta1 * g1[base + d] + om_b1 * g;
          g1[base + d] = g1_new;
          params[base + d] -= step_scale * g1_new;
        }
      }
    }

    if (zero_grad != 0u)
    {
      for (uint d = 0u; d < vector_dim; ++d)
        grads_u32[base + d] = 0u;
    }
  }
}
