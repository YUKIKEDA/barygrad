// rasterize_geom_interp.hlsl — Fused RasterizeGeom + InterpolateFwd for Optimizer::run
// Computes GeometryPixel and perspective-correct interpolated attributes in a single pass,
// sharing projected clip coordinates (c0, c1, c2) and eliminating a 4 MB geom read + barrier.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint num_channels;
  float clear_depth;
  float background_value;
  float _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint64_t> depth_id_buf : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);

RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);
RWStructuredBuffer<float> out_image : register(u1);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint pi = dtid.x;
  uint pj = dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  uint img_base = idx * num_channels;
  uint64_t packed = depth_id_buf[idx];
  uint tri_id = (uint)(packed & 0xFFFFFFFFull);

  if (tri_id == 0 || tri_id > num_triangles)
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0;
    geometry_buffer[idx] = bg;
    for (uint c = 0; c < num_channels; ++c)
      out_image[img_base + c] = background_value;
    return;
  }

  uint tri = tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

  float inv_w0 = 1.0f / c0.w;
  float inv_w1 = 1.0f / c1.w;
  float inv_w2 = 1.0f / c2.w;

  float2 s0 = ndc_to_screen(c0.xy * inv_w0, resolution);
  float2 s1 = ndc_to_screen(c1.xy * inv_w1, resolution);
  float2 s2 = ndc_to_screen(c2.xy * inv_w2, resolution);

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  float inv_two_a = 1.0f / two_a;
  float qx = (float)pi;
  float qy = (float)pj;

  float e01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
  float e20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);

  float u = e20 * inv_two_a;
  float v = e01 * inv_two_a;

  GeometryPixel gp;
  gp.u = u;
  gp.v = v;
  gp.depth = ordered_uint_to_float((uint)(packed >> 32));
  gp.tri_id = tri_id;
  geometry_buffer[idx] = gp;

  float b0 = 1.0f - u - v;
  float bw0 = b0 * inv_w0;
  float uw1 = u * inv_w1;
  float vw2 = v * inv_w2;
  float w_interp = 1.0f / (bw0 + uw1 + vw2);

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;

  for (uint c = 0; c < num_channels; ++c)
  {
    float N_c = bw0 * vtx_attr[base0 + c] + uw1 * vtx_attr[base1 + c] + vw2 * vtx_attr[base2 + c];
    out_image[img_base + c] = N_c * w_interp;
  }
}
