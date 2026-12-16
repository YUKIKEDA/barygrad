// interp_raster_bwd.hlsl — Fused InterpolateBwd + RasterizeBwd for Optimizer::run (depth_weight == 0)
// Reads pre-projected ProjectedVertex cache (zero forward MVP multiplies/divides) and performs
// SM 6.6 wave-coalesced reduction in clip-gradient space BEFORE the transpose MVP multiply
// so only WaveIsFirstLane() executes mul(model_view_proj, ...) and global CAS atomics.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint flags_unused;
  uint num_vertices;
  uint num_triangles;
  uint2 _pad2;
};

StructuredBuffer<ProjectedVertex> proj_verts : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
StructuredBuffer<float> dL_d_image : register(t4);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);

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
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
    return;

  ProjectedVertex p0 = proj_verts[i0];
  ProjectedVertex p1 = proj_verts[i1];
  ProjectedVertex p2 = proj_verts[i2];

  float inv_w0 = p0.inv_w;
  float inv_w1 = p1.inv_w;
  float inv_w2 = p2.inv_w;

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

  float2 s0 = p0.scr;
  float2 s1 = p1.scr;
  float2 s2 = p2.scr;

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

  float4 clips[3] = {p0.clip, p1.clip, p2.clip};
  float inv_ws[3] = {inv_w0, inv_w1, inv_w2};
  float3 dclip[3];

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

    dclip[k] = float3(
        dL_dsx * half_w * inv_cw,
        dL_dsy * half_h * inv_cw,
        dL_dsx * half_w * (-cx * inv_cw2) + dL_dsy * half_h * (-cy * inv_cw2));
  }

  // Fast wave-coalesced path + uniform 6-stage ballot-peel partition reduction
  // in clip-gradient space so transpose MVP multiply runs once per distinct triangle.
  if (WaveActiveAllEqual(tri))
  {
    float3 c0_sum = WaveActiveSum(dclip[0]);
    float3 c1_sum = WaveActiveSum(dclip[1]);
    float3 c2_sum = WaveActiveSum(dclip[2]);
    if (WaveIsFirstLane())
    {
      float3 g0 = mul(model_view_proj, float4(c0_sum.x, c0_sum.y, 0.0f, c0_sum.z)).xyz;
      float3 g1 = mul(model_view_proj, float4(c1_sum.x, c1_sum.y, 0.0f, c1_sum.z)).xyz;
      float3 g2 = mul(model_view_proj, float4(c2_sum.x, c2_sum.y, 0.0f, c2_sum.z)).xyz;
      atomicAddFloat3(dL_d_positions_u32, i0, g0);
      atomicAddFloat3(dL_d_positions_u32, i1, g1);
      atomicAddFloat3(dL_d_positions_u32, i2, g2);
    }
  }
  else
  {
    uint lane = WaveGetLaneIndex();
    uint nbr = lane ^ 1u;
    uint4 act_m = WaveActiveBallot(true);
    bool nbr_act = (act_m[nbr >> 5] & (1u << (nbr & 31u))) != 0u;
    uint nbr_tri = WaveReadLaneAt(tri, nbr);
    uint4 same_m = WaveActiveBallot(nbr_act && (tri == nbr_tri));
    bool do_peel = (countbits4(same_m) * 2u >= countbits4(act_m));

    bool do_emit = !do_peel;
    if (do_peel)
    {
      bool pending = true;
      [unroll] for (int stage = 0; stage < 3; ++stage)
      {
        uint4 pmask = WaveActiveBallot(pending);
        bool any_p = (pmask.x | pmask.y | pmask.z | pmask.w) != 0u;
        if (!any_p)
          break;
        uint leader = ballot_first_bit(pmask);
        uint target_tri = WaveReadLaneAt(tri, leader);
        bool match = pending && (tri == target_tri);
        float3 c0_sum = WaveActiveSum(match ? dclip[0] : float3(0.0f, 0.0f, 0.0f));
        float3 c1_sum = WaveActiveSum(match ? dclip[1] : float3(0.0f, 0.0f, 0.0f));
        float3 c2_sum = WaveActiveSum(match ? dclip[2] : float3(0.0f, 0.0f, 0.0f));
        if (lane == leader)
        {
          dclip[0] = c0_sum;
          dclip[1] = c1_sum;
          dclip[2] = c2_sum;
          do_emit = true;
        }
        pending = pending && !match;
      }
      if (pending)
        do_emit = true;
    }

    if (do_emit)
    {
      float3 g0 = mul(model_view_proj, float4(dclip[0].x, dclip[0].y, 0.0f, dclip[0].z)).xyz;
      float3 g1 = mul(model_view_proj, float4(dclip[1].x, dclip[1].y, 0.0f, dclip[1].z)).xyz;
      float3 g2 = mul(model_view_proj, float4(dclip[2].x, dclip[2].y, 0.0f, dclip[2].z)).xyz;
      atomicAddFloat3(dL_d_positions_u32, i0, g0);
      atomicAddFloat3(dL_d_positions_u32, i1, g1);
      atomicAddFloat3(dL_d_positions_u32, i2, g2);
    }
  }
}
