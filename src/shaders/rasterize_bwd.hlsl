// rasterize_bwd.hlsl — Backpropagates dL/d_uv and dL/d_depth into model-space vertex positions
// using SM 6.6 wave-coalesced reduction + lock-free CAS float atomic addition.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint flags; // bit 0: has_uv, bit 1: has_depth
  uint3 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float2> dL_d_uv_buf : register(t3);
StructuredBuffer<float> dL_d_depth_buf : register(t4);

// Output: 3 * num_vertices bit-cast float slots
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);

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
  GeometryPixel gp = geometry_buffer[idx];
  if (gp.tri_id == 0 || gp.tri_id > num_triangles)
    return;

  float dL_du = ((flags & 1u) != 0) ? dL_d_uv_buf[idx].x : 0.0f;
  float dL_dv = ((flags & 1u) != 0) ? dL_d_uv_buf[idx].y : 0.0f;
  float g_d = ((flags & 2u) != 0) ? dL_d_depth_buf[idx] : 0.0f;
  if (dL_du == 0.0f && dL_dv == 0.0f && g_d == 0.0f)
    return;

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
    return;

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

  float inv_w0 = 1.0f / c0.w;
  float inv_w1 = 1.0f / c1.w;
  float inv_w2 = 1.0f / c2.w;

  float2 s0 = ndc_to_screen(c0.xy * inv_w0, resolution);
  float2 s1 = ndc_to_screen(c1.xy * inv_w1, resolution);
  float2 s2 = ndc_to_screen(c2.xy * inv_w2, resolution);

  float dL_dcz_arr[3] = {0.0f, 0.0f, 0.0f};
  float dL_dcw_depth[3] = {0.0f, 0.0f, 0.0f};

  if (g_d != 0.0f)
  {
    float d0 = c0.z * inv_w0;
    float d1 = c1.z * inv_w1;
    float d2 = c2.z * inv_w2;
    dL_du += g_d * (d1 - d0);
    dL_dv += g_d * (d2 - d0);

    float4 clip_arr[3] = {c0, c1, c2};
    float inv_ws_d[3] = {inv_w0, inv_w1, inv_w2};
    float bary[3] = {b0, u, v};
    [unroll] for (int k = 0; k < 3; ++k)
    {
      float inv_cw = inv_ws_d[k];
      dL_dcz_arr[k] = g_d * bary[k] * inv_cw;
      dL_dcw_depth[k] = -g_d * bary[k] * clip_arr[k].z * inv_cw * inv_cw;
    }
  }

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  if (abs(two_a) < kEpsDegen)
    return;
  float inv_two_a = 1.0f / two_a;

  float qx = (float)pi;
  float qy = (float)pj;

  float dE20_dx[3] = {-(qy - s2.y), 0.0f, (qy - s0.y)};
  float dE20_dy[3] = {(qx - s2.x), 0.0f, (s0.x - qx)};
  float dE01_dx[3] = {(qy - s1.y), -(qy - s0.y), 0.0f};
  float dE01_dy[3] = {(s1.x - qx), (qx - s0.x), 0.0f};
  float d2A_dx[3] = {(s2.y - s1.y), (s0.y - s2.y), -(s0.y - s1.y)};
  float d2A_dy[3] = {-(s2.x - s1.x), (s2.x - s0.x), (s0.x - s1.x)};

  float half_w = 0.5f * (float)resolution.x;
  float half_h = 0.5f * (float)resolution.y;

  float4 clips[3] = {c0, c1, c2};
  float inv_ws[3] = {inv_w0, inv_w1, inv_w2};
  float3 gm[3];

  [unroll] for (int k = 0; k < 3; ++k)
  {
    float du_dxk = (dE20_dx[k] - u * d2A_dx[k]) * inv_two_a;
    float du_dyk = (dE20_dy[k] - u * d2A_dy[k]) * inv_two_a;
    float dv_dxk = (dE01_dx[k] - v * d2A_dx[k]) * inv_two_a;
    float dv_dyk = (dE01_dy[k] - v * d2A_dy[k]) * inv_two_a;

    float dL_dsx = dL_du * du_dxk + dL_dv * dv_dxk;
    float dL_dsy = dL_du * du_dyk + dL_dv * dv_dyk;

    float cx = clips[k].x;
    float cy = clips[k].y;
    float inv_cw = inv_ws[k];
    float inv_cw2 = inv_cw * inv_cw;

    float4 dL_dclip = float4(
        dL_dsx * half_w * inv_cw,
        dL_dsy * half_h * inv_cw,
        dL_dcz_arr[k],
        dL_dsx * half_w * (-cx * inv_cw2) + dL_dsy * half_h * (-cy * inv_cw2) + dL_dcw_depth[k]);

    gm[k] = mul(model_view_proj, dL_dclip).xyz;
  }

  bool done = false;
  while (!done)
  {
    uint leader_tri = WaveReadLaneFirst(tri);
    if (tri == leader_tri)
    {
      float3 g0 = WaveActiveSum(gm[0]);
      float3 g1 = WaveActiveSum(gm[1]);
      float3 g2 = WaveActiveSum(gm[2]);
      if (WaveIsFirstLane())
      {
        atomicAddFloat(dL_d_positions_u32, 3 * i0 + 0, g0.x);
        atomicAddFloat(dL_d_positions_u32, 3 * i0 + 1, g0.y);
        atomicAddFloat(dL_d_positions_u32, 3 * i0 + 2, g0.z);
        atomicAddFloat(dL_d_positions_u32, 3 * i1 + 0, g1.x);
        atomicAddFloat(dL_d_positions_u32, 3 * i1 + 1, g1.y);
        atomicAddFloat(dL_d_positions_u32, 3 * i1 + 2, g1.z);
        atomicAddFloat(dL_d_positions_u32, 3 * i2 + 0, g2.x);
        atomicAddFloat(dL_d_positions_u32, 3 * i2 + 1, g2.y);
        atomicAddFloat(dL_d_positions_u32, 3 * i2 + 2, g2.z);
      }
      done = true;
    }
  }
}
