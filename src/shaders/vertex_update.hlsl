// Barygrad HLSL Compute Shader (SM 6.6)
// Bias-corrected Adam vertex position update from CAS-accumulated bit-cast float gradients.

cbuffer Constants : register(b0)
{
  uint num_floats; // 3 * num_vertices
  float learning_rate;
  uint zero_grad;  // 1 = zero gradient buffer after update
  float eps;
  float beta1;
  float beta2;
  float inv_bc1;   // 1 / (1 - beta1^t)
  float inv_bc2;   // 1 / (1 - beta2^t)
};

RWStructuredBuffer<float> positions : register(u0);
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u1);
RWStructuredBuffer<float> adam_m : register(u2);
RWStructuredBuffer<float> adam_v : register(u3);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
  uint idx = tid.x;
  while (idx < num_floats)
  {
    const float grad = asfloat(dL_d_positions_u32[idx]);
    if (isfinite(grad))
    {
      const float m_new = beta1 * adam_m[idx] + (1.0f - beta1) * grad;
      const float v_new = beta2 * adam_v[idx] + (1.0f - beta2) * grad * grad;
      adam_m[idx] = m_new;
      adam_v[idx] = v_new;

      const float m_hat = m_new * inv_bc1;
      const float v_hat = v_new * inv_bc2;
      positions[idx] -= learning_rate * m_hat / (sqrt(v_hat) + eps);
    }

    if (zero_grad != 0u)
    {
      dL_d_positions_u32[idx] = 0u;
    }

    if (kGridStride1D > num_floats - idx)
      break;
    idx += kGridStride1D;
  }
}
