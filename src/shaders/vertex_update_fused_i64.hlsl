// Barygrad HLSL Compute Shader (SM 6.6)
// Fused 64-bit fixed-point (2^43) gradient resolution + bias-corrected Adam update
// with interleaved float2 (m, v) state to fit within 4 root UAV slots.

cbuffer Constants : register(b0)
{
  uint num_floats; // 3 * num_vertices
  float learning_rate;
  uint mode_flags; // bit 0: zero grad buffers after update, bit 1: resolve pos_accum_i64
  float eps;
  float beta1;
  float beta2;
  float inv_bc1;   // 1 / (1 - beta1^t)
  float inv_bc2;   // 1 / (1 - beta2^t)
};

RWStructuredBuffer<float> positions : register(u0);
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u1);
RWStructuredBuffer<float2> adam_mv : register(u2);
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u3);

static const uint kGridStride1D = 65535u * 256u;

float i64_to_f32_scaled(int64_t x, float inv_scale)
{
  if (x == 0)
    return 0.0f;
  bool neg = (x < 0);
  uint64_t ax = neg ? (uint64_t)(~x + (int64_t)1) : (uint64_t)x;
  uint c0 = (uint)(ax & 0x1FFFFFull);
  uint c1 = (uint)((ax >> 21) & 0x1FFFFFull);
  uint c2 = (uint)(ax >> 42);
  float f0 = (float)c0 * inv_scale;
  float f1 = (float)c1 * (inv_scale * 2097152.0f);
  float f2 = (float)c2 * (inv_scale * 4398046511104.0f);
  float val = (f2 + f1) + f0;
  return neg ? -val : val;
}

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
  const bool zero_grad = (mode_flags & 1u) != 0u;
  const bool read_i64 = (mode_flags & 2u) != 0u;
  const float one_minus_b1 = 1.0f - beta1;
  const float one_minus_b2 = 1.0f - beta2;

  uint idx = tid.x;
  while (idx < num_floats)
  {
    float grad = asfloat(dL_d_positions_u32[idx]);
    if (read_i64)
    {
      int64_t acc = pos_accum_i64[idx];
      if (acc != 0)
      {
        grad += i64_to_f32_scaled(acc, asfloat(0x2A000000u));
        if (zero_grad)
          pos_accum_i64[idx] = 0;
      }
    }

    if (isfinite(grad))
    {
      const float2 mv = adam_mv[idx];
      const float m_new = beta1 * mv.x + one_minus_b1 * grad;
      const float v_new = beta2 * mv.y + one_minus_b2 * grad * grad;
      adam_mv[idx] = float2(m_new, v_new);

      const float m_hat = m_new * inv_bc1;
      const float v_hat = v_new * inv_bc2;
      positions[idx] -= learning_rate * m_hat / (sqrt(v_hat) + eps);
    }

    if (zero_grad)
    {
      dL_d_positions_u32[idx] = 0u;
    }

    if (kGridStride1D > num_floats - idx)
      break;
    idx += kGridStride1D;
  }
}
