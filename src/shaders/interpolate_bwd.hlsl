// interpolate_bwd.hlsl — Backward pass for arbitrary-channel perspective-correct interpolation
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
StructuredBuffer<float> dL_d_image : register(t4);

RWStructuredBuffer<uint> dL_d_vtx_attr_u32 : register(u0);
RWStructuredBuffer<float2> dL_d_uv : register(u1);
RWStructuredBuffer<uint> dL_d_clip_w_u32 : register(u2);

float clip_w_of(uint vi)
{
  float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
  return mul(float4(p, 1.0f), model_view_proj).w;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint pi = dtid.x;
  uint pj = dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  GeometryPixel gp = geometry_buffer[idx];
  if (gp.tri_id == 0)
    return;

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  float w0 = clip_w_of(i0);
  float w1 = clip_w_of(i1);
  float w2 = clip_w_of(i2);
  float w_interp = 1.0f / (b0 / w0 + u / w1 + v / w2);

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;
  uint img_base = idx * num_channels;

  float dL_d_inv_w = 0.0f;
  float dL_du = 0.0f;
  float dL_dv = 0.0f;
  float sum_dLdN_A0 = 0.0f;
  float sum_dLdN_A1 = 0.0f;
  float sum_dLdN_A2 = 0.0f;

  for (uint c = 0; c < num_channels; ++c)
  {
    float g_c = dL_d_image[img_base + c];
    float A0 = vtx_attr[base0 + c];
    float A1 = vtx_attr[base1 + c];
    float A2 = vtx_attr[base2 + c];

    float N_c = b0 * A0 / w0 + u * A1 / w1 + v * A2 / w2;
    float A_c = N_c * w_interp;

    float dN = g_c * w_interp;
    dL_d_inv_w += -g_c * A_c * w_interp;

    dL_du += dN * (A1 / w1 - A0 / w0);
    dL_dv += dN * (A2 / w2 - A0 / w0);

    sum_dLdN_A0 += dN * A0;
    sum_dLdN_A1 += dN * A1;
    sum_dLdN_A2 += dN * A2;

    atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, dN * b0 / w0);
    atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, dN * u / w1);
    atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, dN * v / w2);
  }

  dL_du += dL_d_inv_w * (1.0f / w1 - 1.0f / w0);
  dL_dv += dL_d_inv_w * (1.0f / w2 - 1.0f / w0);
  dL_d_uv[idx] += float2(dL_du, dL_dv);

  atomicAddFloat(dL_d_clip_w_u32, i0, -b0 / (w0 * w0) * (sum_dLdN_A0 + dL_d_inv_w));
  atomicAddFloat(dL_d_clip_w_u32, i1, -u / (w1 * w1) * (sum_dLdN_A1 + dL_d_inv_w));
  atomicAddFloat(dL_d_clip_w_u32, i2, -v / (w2 * w2) * (sum_dLdN_A2 + dL_d_inv_w));
}
