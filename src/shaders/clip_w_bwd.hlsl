// clip_w_bwd.hlsl — Accumulates dL/d_clip_w * mvp.row3[0..2] into dL_d_positions on GPU
cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint w_offset;
  uint2 _pad_w;
  float w_grad_x;
  float w_grad_y;
  float w_grad_z;
  float _pad2;
};

StructuredBuffer<float> dL_d_clip_w : register(t0);
RWStructuredBuffer<float> dL_d_positions : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint vi = dtid.x;
  while (vi < num_vertices)
  {
    float gw = dL_d_clip_w[w_offset + vi];
    if (gw != 0.0f)
    {
      uint base = vi * 3u;
      dL_d_positions[base + 0u] += gw * w_grad_x;
      dL_d_positions[base + 1u] += gw * w_grad_y;
      dL_d_positions[base + 2u] += gw * w_grad_z;
    }

    if (kGridStride1D > num_vertices - vi)
      break;
    vi += kGridStride1D;
  }
}
