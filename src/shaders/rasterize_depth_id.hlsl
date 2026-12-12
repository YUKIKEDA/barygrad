// rasterize_depth_id.hlsl — Pass 1 of 2-pass race-free rasterizer (Shader Model 6.6)
// Packs order-preserving 32-bit depth (high) + 32-bit 1-based tri_id (low) into uint64_t
// and resolves per-pixel visibility with a single lock-free InterlockedMin.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint cull_mode; // 0 = None, 1 = Back, 2 = Front
  float edge_epsilon;
  float min_depth;
  float max_depth;
};

StructuredBuffer<float> positions : register(t0); // 3 * num_vertices
StructuredBuffer<uint> indices : register(t1);    // 3 * num_triangles
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint tri = dtid.x;
  if (tri >= num_triangles)
    return;

  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
    return;

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);
  if (c0.w <= 0.0f || c1.w <= 0.0f || c2.w <= 0.0f)
    return;

  float2 s0 = ndc_to_screen(c0.xy / c0.w, resolution);
  float2 s1 = ndc_to_screen(c1.xy / c1.w, resolution);
  float2 s2 = ndc_to_screen(c2.xy / c2.w, resolution);

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  if (abs(two_a) < kEpsDegen)
    return;
  if (cull_mode == 1 && two_a > 0.0f)
    return;
  if (cull_mode == 2 && two_a < 0.0f)
    return;

  float inv_two_a = 1.0f / two_a;
  int ixmin = max(0, (int)floor(min(s0.x, min(s1.x, s2.x))));
  int ixmax = min((int)resolution.x - 1, (int)ceil(max(s0.x, max(s1.x, s2.x))));
  int iymin = max(0, (int)floor(min(s0.y, min(s1.y, s2.y))));
  int iymax = min((int)resolution.y - 1, (int)ceil(max(s0.y, max(s1.y, s2.y))));

  float d0 = c0.z / c0.w;
  float d1 = c1.z / c1.w;
  float d2 = c2.z / c2.w;

  for (int pj = iymin; pj <= iymax; ++pj)
  {
    float qy = (float)pj;
    uint row = (uint)pj * resolution.x;
    for (int pi = ixmin; pi <= ixmax; ++pi)
    {
      float qx = (float)pi;
      float e01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
      float e20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);

      float u_bary = e20 * inv_two_a;
      float v_bary = e01 * inv_two_a;
      float b0 = 1.0f - u_bary - v_bary;
      if (u_bary < -edge_epsilon || v_bary < -edge_epsilon || b0 < -edge_epsilon)
        continue;

      float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
      if (depth < min_depth || depth > max_depth)
        continue;

      uint64_t key = ((uint64_t)float_to_ordered_uint(depth) << 32) | (uint64_t)(tri + 1);
      InterlockedMin(depth_id_buf[row + (uint)pi], key);
    }
  }
}
