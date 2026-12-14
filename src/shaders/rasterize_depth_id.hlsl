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

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint tri = dtid.x; tri < num_triangles; tri = (kGridStride1D <= num_triangles - tri) ? (tri + kGridStride1D) : num_triangles)
  {
    uint i0 = indices[3 * tri + 0];
    uint i1 = indices[3 * tri + 1];
    uint i2 = indices[3 * tri + 2];
    if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
      continue;

    float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
    float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
    float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);
    if (c0.w <= 0.0f || c1.w <= 0.0f || c2.w <= 0.0f)
      continue;

    float inv_w0 = 1.0f / c0.w;
    float inv_w1 = 1.0f / c1.w;
    float inv_w2 = 1.0f / c2.w;

    float2 s0 = ndc_to_screen(c0.xy * inv_w0, resolution);
    float2 s1 = ndc_to_screen(c1.xy * inv_w1, resolution);
    float2 s2 = ndc_to_screen(c2.xy * inv_w2, resolution);

    float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
    if (abs(two_a) < kEpsDegen)
      continue;
    if (cull_mode == 1 && two_a > 0.0f)
      continue;
    if (cull_mode == 2 && two_a < 0.0f)
      continue;

    int ixmin = max(0, (int)floor(min(s0.x, min(s1.x, s2.x))));
    int ixmax = min((int)resolution.x - 1, (int)ceil(max(s0.x, max(s1.x, s2.x))));
    int iymin = max(0, (int)floor(min(s0.y, min(s1.y, s2.y))));
    int iymax = min((int)resolution.y - 1, (int)ceil(max(s0.y, max(s1.y, s2.y))));
    if (ixmin > ixmax || iymin > iymax)
      continue;

    float inv_two_a = 1.0f / two_a;
    float d0 = c0.z * inv_w0;
    float d1 = c1.z * inv_w1;
    float d2 = c2.z * inv_w2;

    float du_dx = (s0.y - s2.y) * inv_two_a;
    float du_dy = -(s0.x - s2.x) * inv_two_a;
    float dv_dx = (s1.y - s0.y) * inv_two_a;
    float dv_dy = -(s1.x - s0.x) * inv_two_a;

    float qx0 = (float)ixmin;
    float qy0 = (float)iymin;
    float u_base = ((qx0 - s2.x) * (s0.y - s2.y) - (qy0 - s2.y) * (s0.x - s2.x)) * inv_two_a;
    float v_base = ((qx0 - s0.x) * (s1.y - s0.y) - (qy0 - s0.y) * (s1.x - s0.x)) * inv_two_a;
    uint64_t tri_low = (uint64_t)(tri + 1);

    for (int pj = iymin; pj <= iymax; ++pj)
    {
      float dy = (float)(pj - iymin);
      float u_row = u_base + dy * du_dy;
      float v_row = v_base + dy * dv_dy;
      uint row = (uint)pj * resolution.x;

      for (int pi = ixmin; pi <= ixmax; ++pi)
      {
        float dx = (float)(pi - ixmin);
        float u_bary = u_row + dx * du_dx;
        float v_bary = v_row + dx * dv_dx;
        float b0 = 1.0f - u_bary - v_bary;
        if (u_bary < -edge_epsilon || v_bary < -edge_epsilon || b0 < -edge_epsilon)
          continue;

        float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
        if (depth < min_depth || depth > max_depth)
          continue;

        uint pix = row + (uint)pi;
        uint64_t key = ((uint64_t)float_to_ordered_uint(depth) << 32) | tri_low;
        // Early-Z pre-check avoids unnecessary 64-bit global atomic contention on occluded pixels
        if (key < depth_id_buf[pix])
        {
          InterlockedMin(depth_id_buf[pix], key);
        }
      }
    }
  }
}
