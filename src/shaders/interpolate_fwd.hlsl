// interpolate_fwd.hlsl — Perspective-correct arbitrary-channel vertex attribute interpolation
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  float background_value;
  uint num_vertices;
  uint num_triangles;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
RWStructuredBuffer<float> out_image : register(u0);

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
  uint out_base = idx * num_channels;
  GeometryPixel gp = geometry_buffer[idx];

  if (gp.tri_id == 0 || gp.tri_id > num_triangles)
  {
    for (uint c = 0; c < num_channels; ++c)
      out_image[out_base + c] = background_value;
    return;
  }

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
  {
    for (uint c = 0; c < num_channels; ++c)
      out_image[out_base + c] = background_value;
    return;
  }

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

  for (uint c = 0; c < num_channels; ++c)
  {
    float A0 = vtx_attr[base0 + c];
    float A1 = vtx_attr[base1 + c];
    float A2 = vtx_attr[base2 + c];
    out_image[out_base + c] = (b0 * A0 / w0 + u * A1 / w1 + v * A2 / w2) * w_interp;
  }
}
