// interp_raster_bwd.hlsl — Fused InterpolateBwd + RasterizeBwd for Optimizer::run (depth_weight == 0)
// Uses SM 6.6 wave-coalesced scalarization (WaveReadLaneFirst + WaveActiveSum) to merge
// per-pixel vertex gradients across lanes hitting the same triangle before issuing global CAS atomics.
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
  if (gp.tri_id == 0)
    return;

  uint img_base = idx * num_channels;
  bool any_nonzero = false;
  for (uint c0_i = 0; c0_i < num_channels; ++c0_i)
  {
    if (dL_d_image[img_base + c0_i] != 0.0f)
    {
      any_nonzero = true;
      break;
    }
  }
  if (!any_nonzero)
    return;

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

  float inv_w0 = 1.0f / c0.w;
  float inv_w1 = 1.0f / c1.w;
  float inv_w2 = 1.0f / c2.w;

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  float bw0 = b0 * inv_w0;
  float uw1 = u * inv_w1;
  float vw2 = v * inv_w2;
  float w_interp = 1.0f / (bw0 + uw1 + vw2);

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;

  float dL_d_inv_w = 0.0f;
  float dL_du = 0.0f;
  float dL_dv = 0.0f;

  for (uint c = 0; c < num_channels; ++c)
  {
    float g_c = dL_d_image[img_base + c];
    if (g_c == 0.0f)
      continue;

    float A0_iw0 = vtx_attr[base0 + c] * inv_w0;
    float A1_iw1 = vtx_attr[base1 + c] * inv_w1;
    float A2_iw2 = vtx_attr[base2 + c] * inv_w2;

    float N_c = b0 * A0_iw0 + u * A1_iw1 + v * A2_iw2;
    float A_c = N_c * w_interp;

    float dN = g_c * w_interp;
    dL_d_inv_w += -g_c * A_c * w_interp;
    dL_du += dN * (A1_iw1 - A0_iw0);
    dL_dv += dN * (A2_iw2 - A0_iw0);
  }

  dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
  dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);
  if (dL_du == 0.0f && dL_dv == 0.0f)
    return;

  float2 s0 = ndc_to_screen(c0.xy * inv_w0, resolution);
  float2 s1 = ndc_to_screen(c1.xy * inv_w1, resolution);
  float2 s2 = ndc_to_screen(c2.xy * inv_w2, resolution);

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
        0.0f,
        dL_dsx * half_w * (-cx * inv_cw2) + dL_dsy * half_h * (-cy * inv_cw2));

    gm[k] = mul(model_view_proj, dL_dclip).xyz;
  }

  // Wave-coalesced reduction: all active lanes sharing the same triangle sum
  // in registers and emit a single atomicAddFloat per vertex component.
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
