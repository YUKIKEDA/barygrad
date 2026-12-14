// rasterize_geom.hlsl — Pass 2 of 2-pass race-free rasterizer (pixel-parallel)
// Reads winning (depth, tri_id) from uint64_t buffer and writes GeometryPixel with zero races.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  float clear_depth;
  float3 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint64_t> depth_id_buf : register(t2);
RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);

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
    return;
  }

  uint tri = tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0;
    geometry_buffer[idx] = bg;
    return;
  }

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

  float2 s0 = ndc_to_screen(c0.xy / c0.w, resolution);
  float2 s1 = ndc_to_screen(c1.xy / c1.w, resolution);
  float2 s2 = ndc_to_screen(c2.xy / c2.w, resolution);

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  float inv_two_a = 1.0f / two_a;
  float qx = (float)pi;
  float qy = (float)pj;

  float e01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
  float e20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);

  GeometryPixel gp;
  gp.u = e20 * inv_two_a;
  gp.v = e01 * inv_two_a;
  gp.depth = ordered_uint_to_float((uint)(packed >> 32));
  gp.tri_id = tri_id;
  geometry_buffer[idx] = gp;
}
