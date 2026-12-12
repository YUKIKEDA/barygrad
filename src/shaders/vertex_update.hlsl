// Barygrad HLSL Compute Shader (SM 6.6)
// SGD vertex position update from CAS-accumulated bit-cast float gradients.

cbuffer Constants : register(b0)
{
  uint num_floats; // 3 * num_vertices
  float learning_rate;
  uint zero_grad; // 1 = zero gradient buffer after update
  uint _pad;
};

RWStructuredBuffer<float> positions : register(u0);
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
  const uint idx = tid.x;
  if (idx >= num_floats)
    return;

  const float grad = asfloat(dL_d_positions_u32[idx]);
  if (isfinite(grad))
  {
    positions[idx] -= learning_rate * grad;
  }

  if (zero_grad != 0)
  {
    dL_d_positions_u32[idx] = 0u;
  }
}
