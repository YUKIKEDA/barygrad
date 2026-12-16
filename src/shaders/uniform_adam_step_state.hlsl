// uniform_adam_step_state.hlsl — Updates bias-correction recurrence and scalar step_scale on GPU.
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

RWStructuredBuffer<uint> state_buf : register(u0); // 8 uint slots

[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint has_bad = state_buf[2];
  uint max_bits = state_buf[3];

  if ((policy == 0u) & (has_bad != 0u))
  {
    state_buf[1] = state_buf[1] + 1u;
    state_buf[6] = 0u;
    state_buf[7] = 0u;
  }
  else
  {
    state_buf[0] = state_buf[0] + 1u;
    float c1 = asfloat(state_buf[4]);
    float c2 = asfloat(state_buf[5]);
    c1 = c1 + (1.0f - c1) * om_b1;
    c2 = c2 + (1.0f - c2) * om_b2;
    state_buf[4] = asuint(c1);
    state_buf[5] = asuint(c2);

    float max_g2 = asfloat(max_bits);
    float denom = sqrt(max_g2 / max(c2, 1e-30f)) + eps;
    float step_scale = lr / (max(c1, 1e-30f) * denom);
    state_buf[6] = 1u;
    state_buf[7] = asuint(step_scale);
  }

  state_buf[2] = 0u;
  state_buf[3] = 0u;
}
