// rasterize_bwd.hlsl — Backpropagates dL/d_uv and dL/d_depth into model-space vertex positions
// Supports multi-camera viewports, Y-down, ZeroToOne depth scaling, and RayPlane 3D intersection gradients.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint4 viewport; // x, y, width, height
  uint flags;     // bit 0: has_uv, bit 1: has_depth
  uint raster_flags;
  float2 sample_offset;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float2> dL_d_uv_buf : register(t3);
StructuredBuffer<float> dL_d_depth_buf : register(t4);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u1);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if (dtid.x >= viewport.z || dtid.y >= viewport.w)
    return;

  uint pi = viewport.x + dtid.x;
  uint pj = viewport.y + dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  GeometryPixel gp = geometry_buffer[idx];
  if (gp.tri_id == 0 || gp.tri_id > num_triangles)
    return;

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;
  bool ray_plane = (raster_flags & kRasterFlagRayPlane) != 0u;
  float depth_scale = depth_zero_to_one ? 0.5f : 1.0f;

  float dL_du = ((flags & 1u) != 0) ? dL_d_uv_buf[idx].x : 0.0f;
  float dL_dv = ((flags & 1u) != 0) ? dL_d_uv_buf[idx].y : 0.0f;
  float g_d = ((flags & 2u) != 0) ? (dL_d_depth_buf[idx] * depth_scale) : 0.0f;
  if (dL_du == 0.0f && dL_dv == 0.0f && g_d == 0.0f)
    return;

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
    return;

  float3 p0 = load_pos(i0);
  float3 p1 = load_pos(i1);
  float3 p2 = load_pos(i2);
  float3 gm[3] = {float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f)};

  if (ray_plane)
  {
    float2 ndc = pixel_to_ndc(pi, pj, viewport, sample_offset, y_down);
    float3 ray_org, ray_dir;
    if (!ray_for_pixel_ndc(ndc, ndc_to_world, ray_org, ray_dir))
      return;

    float dL_dt = 0.0f;
    if (g_d != 0.0f)
    {
      float t, u_hit, v_hit;
      if (!ray_tri_plane_intersect(p0, p1, p2, ray_org, ray_dir, t, u_hit, v_hit))
        return;
      float3 q = ray_org + t * ray_dir;
      float4 cq = mul(float4(q, 1.0f), model_view_proj);
      if (abs(cq.w) <= 1e-12f)
        return;
      float inv_w = 1.0f / cq.w;
      float4 dL_dclip_q = float4(0.0f, 0.0f, g_d * inv_w, -g_d * cq.z * inv_w * inv_w);
      float3 dL_dq = mul(model_view_proj, dL_dclip_q).xyz;
      dL_dt = dot(dL_dq, ray_dir);
    }

    if (!ray_tri_plane_intersect_bwd(p0, p1, p2, ray_org, ray_dir, dL_dt, dL_du, dL_dv, gm[0], gm[1], gm[2]))
      return;
  }
  else
  {
    float u = gp.u;
    float v = gp.v;
    float b0 = 1.0f - u - v;

    float4 c0 = mul(float4(p0, 1.0f), model_view_proj);
    float4 c1 = mul(float4(p1, 1.0f), model_view_proj);
    float4 c2 = mul(float4(p2, 1.0f), model_view_proj);
    if (abs(c0.w) <= 1e-12f || abs(c1.w) <= 1e-12f || abs(c2.w) <= 1e-12f)
      return;

    float inv_w0 = 1.0f / c0.w;
    float inv_w1 = 1.0f / c1.w;
    float inv_w2 = 1.0f / c2.w;

    float2 s0 = ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down);
    float2 s1 = ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down);
    float2 s2 = ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down);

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

    float half_w = 0.5f * (float)viewport.z;
    float half_h = (y_down ? -0.5f : 0.5f) * (float)viewport.w;

    float4 clips[3] = {c0, c1, c2};
    float inv_ws[3] = {inv_w0, inv_w1, inv_w2};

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
  }

  if (WaveActiveAllEqual(tri))
  {
    float3 g0 = WaveActiveSum(gm[0]);
    float3 g1 = WaveActiveSum(gm[1]);
    float3 g2 = WaveActiveSum(gm[2]);
    if (WaveIsFirstLane())
    {
      if ((flags & 4u) != 0u)
      {
        atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, i0, i1, i2, g0, g1, g2);
      }
      else
      {
        atomicAddFloat3(dL_d_positions_u32, i0, g0);
        atomicAddFloat3(dL_d_positions_u32, i1, g1);
        atomicAddFloat3(dL_d_positions_u32, i2, g2);
      }
    }
  }
  else
  {
    uint lane = WaveGetLaneIndex();
    bool do_peel = should_wave_peel(tri);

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
        float3 s0 = WaveActiveSum(match ? gm[0] : float3(0.0f, 0.0f, 0.0f));
        float3 s1 = WaveActiveSum(match ? gm[1] : float3(0.0f, 0.0f, 0.0f));
        float3 s2 = WaveActiveSum(match ? gm[2] : float3(0.0f, 0.0f, 0.0f));
        if (lane == leader)
        {
          gm[0] = s0;
          gm[1] = s1;
          gm[2] = s2;
          do_emit = true;
        }
        pending = pending && !match;
      }
      if (pending)
        do_emit = true;
    }

    if (do_emit)
    {
      if ((flags & 4u) != 0u)
      {
        atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, i0, i1, i2, gm[0], gm[1], gm[2]);
      }
      else
      {
        atomicAddFloat3(dL_d_positions_u32, i0, gm[0]);
        atomicAddFloat3(dL_d_positions_u32, i1, gm[1]);
        atomicAddFloat3(dL_d_positions_u32, i2, gm[2]);
      }
    }
  }
}
