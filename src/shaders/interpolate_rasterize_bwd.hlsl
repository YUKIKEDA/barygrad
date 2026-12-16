// interpolate_rasterize_bwd.hlsl — Fused InterpolateBwd + RasterizeBwd (zero intermediate dL_d_uv / dL_d_clip_w)
// Supports both ScreenBarycentric and RayPlane modes, optional depth gradients, multi-camera viewports,
// Y-down / ZeroToOne conventions, and uniform 6-stage ballot-peel wave reduction.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_channels;
  uint flags; // bit 0: write_pos, bit 1: write_attr, bit 2: has_depth
  uint num_vertices;
  uint num_triangles;
  uint raster_flags;
  float sample_offset_x;
  uint4 viewport; // x, y, width, height
  float sample_offset_y;
  uint3 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
StructuredBuffer<float> dL_d_image : register(t4);
StructuredBuffer<float> dL_d_depth_buf : register(t5);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);
RWStructuredBuffer<uint> dL_d_vtx_attr_u32 : register(u1);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

void emit_attr_grad(
    uint num_ch,
    uint base0, uint base1, uint base2,
    float4 ga0, float4 ga1, float4 ga2)
{
  for (uint c = 0; c < num_ch; ++c)
  {
    atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, ga0[c]);
    atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, ga1[c]);
    atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, ga2[c]);
  }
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

  bool write_pos = (flags & 1u) != 0;
  bool write_attr = (flags & 2u) != 0;
  bool has_depth = (flags & 4u) != 0;
  if (!write_pos && !write_attr)
    return;

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;
  bool ray_plane = (raster_flags & kRasterFlagRayPlane) != 0u;
  float depth_scale = depth_zero_to_one ? 0.5f : 1.0f;

  float g_d = has_depth ? (dL_d_depth_buf[idx] * depth_scale) : 0.0f;
  uint img_base = idx * num_channels;

  bool any_nonzero = (g_d != 0.0f);
  if (!any_nonzero)
  {
    for (uint c0_i = 0; c0_i < num_channels; ++c0_i)
    {
      if (dL_d_image[img_base + c0_i] != 0.0f)
      {
        any_nonzero = true;
        break;
      }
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

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;
  float2 sample_offset = float2(sample_offset_x, sample_offset_y);
  bool coalesce_attr = write_attr && (num_channels <= 4u);

  float4 ga0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga2 = float4(0.0f, 0.0f, 0.0f, 0.0f);

  float3 p0 = load_pos(i0);
  float3 p1 = load_pos(i1);
  float3 p2 = load_pos(i2);

  if (ray_plane)
  {
    float dL_du = 0.0f;
    float dL_dv = 0.0f;
    if (num_channels <= 4u)
    {
      for (uint c = 0; c < num_channels; ++c)
      {
        float g_c = dL_d_image[img_base + c];
        if (write_pos)
        {
          float A0 = vtx_attr[base0 + c];
          float A1 = vtx_attr[base1 + c];
          float A2 = vtx_attr[base2 + c];
          dL_du += g_c * (A1 - A0);
          dL_dv += g_c * (A2 - A0);
        }
        if (write_attr)
        {
          ga0[c] = g_c * b0;
          ga1[c] = g_c * u;
          ga2[c] = g_c * v;
        }
      }
    }
    else
    {
      for (uint c = 0; c < num_channels; ++c)
      {
        float g_c = dL_d_image[img_base + c];
        if (write_pos)
        {
          float A0 = vtx_attr[base0 + c];
          float A1 = vtx_attr[base1 + c];
          float A2 = vtx_attr[base2 + c];
          dL_du += g_c * (A1 - A0);
          dL_dv += g_c * (A2 - A0);
        }
        if (write_attr)
        {
          atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, g_c * b0);
          atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, g_c * u);
          atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, g_c * v);
        }
      }
    }

    float3 gm[3] = {float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f), float3(0.0f, 0.0f, 0.0f)};
    if (write_pos && (dL_du != 0.0f || dL_dv != 0.0f || g_d != 0.0f))
    {
      float2 ndc = pixel_to_ndc(pi, pj, viewport, sample_offset, y_down);
      float3 ray_org, ray_dir;
      if (ray_for_pixel_ndc(ndc, ndc_to_world, ray_org, ray_dir))
      {
        bool depth_ok = true;
        float dL_dt = 0.0f;
        if (g_d != 0.0f)
        {
          float t, u_hit, v_hit;
          if (!ray_tri_plane_intersect(p0, p1, p2, ray_org, ray_dir, t, u_hit, v_hit))
          {
            depth_ok = false;
          }
          else
          {
            float3 q = ray_org + t * ray_dir;
            float4 cq = mul(float4(q, 1.0f), model_view_proj);
            if (abs(cq.w) <= 1e-12f)
            {
              depth_ok = false;
            }
            else
            {
              float inv_w = 1.0f / cq.w;
              float4 dL_dclip_q = float4(0.0f, 0.0f, g_d * inv_w, -g_d * cq.z * inv_w * inv_w);
              float3 dL_dq = mul(model_view_proj, dL_dclip_q).xyz;
              dL_dt = dot(dL_dq, ray_dir);
            }
          }
        }
        if (depth_ok)
        {
          float3 gp0, gp1, gp2;
          if (ray_tri_plane_intersect_bwd(p0, p1, p2, ray_org, ray_dir, dL_dt, dL_du, dL_dv, gp0, gp1, gp2))
          {
            gm[0] = gp0;
            gm[1] = gp1;
            gm[2] = gp2;
          }
        }
      }
    }

    if (!write_pos && !coalesce_attr)
      return;

    if (WaveActiveAllEqual(tri))
    {
      float3 g0 = write_pos ? WaveActiveSum(gm[0]) : float3(0.0f, 0.0f, 0.0f);
      float3 g1 = write_pos ? WaveActiveSum(gm[1]) : float3(0.0f, 0.0f, 0.0f);
      float3 g2 = write_pos ? WaveActiveSum(gm[2]) : float3(0.0f, 0.0f, 0.0f);
      float4 sa0 = coalesce_attr ? WaveActiveSum(ga0) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sa1 = coalesce_attr ? WaveActiveSum(ga1) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sa2 = coalesce_attr ? WaveActiveSum(ga2) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (WaveIsFirstLane())
      {
        if (write_pos)
        {
          atomicAddFloat3(dL_d_positions_u32, i0, g0);
          atomicAddFloat3(dL_d_positions_u32, i1, g1);
          atomicAddFloat3(dL_d_positions_u32, i2, g2);
        }
        if (coalesce_attr)
          emit_attr_grad(num_channels, base0, base1, base2, sa0, sa1, sa2);
      }
    }
    else
    {
      bool pending = true;
      [unroll] for (int stage = 0; stage < 6; ++stage)
      {
        uint4 pmask = WaveActiveBallot(pending);
        bool any_p = (pmask.x | pmask.y | pmask.z | pmask.w) != 0u;
        uint leader = any_p ? ballot_first_bit(pmask) : WaveGetLaneIndex();
        uint target_tri = WaveReadLaneAt(tri, leader);
        bool match = any_p && pending && (tri == target_tri);

        float3 g0 = write_pos ? WaveActiveSum(match ? gm[0] : float3(0.0f, 0.0f, 0.0f)) : float3(0.0f, 0.0f, 0.0f);
        float3 g1 = write_pos ? WaveActiveSum(match ? gm[1] : float3(0.0f, 0.0f, 0.0f)) : float3(0.0f, 0.0f, 0.0f);
        float3 g2 = write_pos ? WaveActiveSum(match ? gm[2] : float3(0.0f, 0.0f, 0.0f)) : float3(0.0f, 0.0f, 0.0f);
        float4 sa0 = coalesce_attr ? WaveActiveSum(match ? ga0 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sa1 = coalesce_attr ? WaveActiveSum(match ? ga1 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sa2 = coalesce_attr ? WaveActiveSum(match ? ga2 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (match && (WaveGetLaneIndex() == leader))
        {
          if (write_pos)
          {
            atomicAddFloat3(dL_d_positions_u32, i0, g0);
            atomicAddFloat3(dL_d_positions_u32, i1, g1);
            atomicAddFloat3(dL_d_positions_u32, i2, g2);
          }
          if (coalesce_attr)
            emit_attr_grad(num_channels, base0, base1, base2, sa0, sa1, sa2);
        }
        pending = pending && !match;
      }
      if (pending)
      {
        if (write_pos)
        {
          atomicAddFloat3(dL_d_positions_u32, i0, gm[0]);
          atomicAddFloat3(dL_d_positions_u32, i1, gm[1]);
          atomicAddFloat3(dL_d_positions_u32, i2, gm[2]);
        }
        if (coalesce_attr)
          emit_attr_grad(num_channels, base0, base1, base2, ga0, ga1, ga2);
      }
    }
    return;
  }

  // ScreenBarycentric path
  float4 c0 = mul(float4(p0, 1.0f), model_view_proj);
  float4 c1 = mul(float4(p1, 1.0f), model_view_proj);
  float4 c2 = mul(float4(p2, 1.0f), model_view_proj);
  if (abs(c0.w) <= 1e-12f || abs(c1.w) <= 1e-12f || abs(c2.w) <= 1e-12f)
    return;

  float inv_w0 = 1.0f / c0.w;
  float inv_w1 = 1.0f / c1.w;
  float inv_w2 = 1.0f / c2.w;
  float bw0 = b0 * inv_w0;
  float uw1 = u * inv_w1;
  float vw2 = v * inv_w2;
  float denom = bw0 + uw1 + vw2;
  if (abs(denom) <= 1e-20f)
    return;
  float w_interp = 1.0f / denom;

  float dL_d_inv_w = 0.0f;
  float dL_du = 0.0f;
  float dL_dv = 0.0f;
  float sum_dLdN_A0 = 0.0f;
  float sum_dLdN_A1 = 0.0f;
  float sum_dLdN_A2 = 0.0f;

  if (num_channels <= 4u)
  {
    for (uint c = 0; c < num_channels; ++c)
    {
      float g_c = dL_d_image[img_base + c];
      float A0 = vtx_attr[base0 + c];
      float A1 = vtx_attr[base1 + c];
      float A2 = vtx_attr[base2 + c];

      float A0_iw0 = A0 * inv_w0;
      float A1_iw1 = A1 * inv_w1;
      float A2_iw2 = A2 * inv_w2;

      float N_c = b0 * A0_iw0 + u * A1_iw1 + v * A2_iw2;
      float A_c = N_c * w_interp;

      float dN = g_c * w_interp;
      dL_d_inv_w += -g_c * A_c * w_interp;
      dL_du += dN * (A1_iw1 - A0_iw0);
      dL_dv += dN * (A2_iw2 - A0_iw0);

      if (write_pos)
      {
        sum_dLdN_A0 += dN * A0;
        sum_dLdN_A1 += dN * A1;
        sum_dLdN_A2 += dN * A2;
      }
      if (write_attr)
      {
        ga0[c] = dN * bw0;
        ga1[c] = dN * uw1;
        ga2[c] = dN * vw2;
      }
    }
  }
  else
  {
    for (uint c = 0; c < num_channels; ++c)
    {
      float g_c = dL_d_image[img_base + c];
      float A0 = vtx_attr[base0 + c];
      float A1 = vtx_attr[base1 + c];
      float A2 = vtx_attr[base2 + c];

      float A0_iw0 = A0 * inv_w0;
      float A1_iw1 = A1 * inv_w1;
      float A2_iw2 = A2 * inv_w2;

      float N_c = b0 * A0_iw0 + u * A1_iw1 + v * A2_iw2;
      float A_c = N_c * w_interp;

      float dN = g_c * w_interp;
      dL_d_inv_w += -g_c * A_c * w_interp;
      dL_du += dN * (A1_iw1 - A0_iw0);
      dL_dv += dN * (A2_iw2 - A0_iw0);

      if (write_pos)
      {
        sum_dLdN_A0 += dN * A0;
        sum_dLdN_A1 += dN * A1;
        sum_dLdN_A2 += dN * A2;
      }
      if (write_attr)
      {
        atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, dN * bw0);
        atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, dN * uw1);
        atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, dN * vw2);
      }
    }
  }

  float4 dclip[3] = {
      float4(0.0f, 0.0f, 0.0f, 0.0f),
      float4(0.0f, 0.0f, 0.0f, 0.0f),
      float4(0.0f, 0.0f, 0.0f, 0.0f)};

  if (write_pos)
  {
    dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
    dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);

    float cw_attr_factor = ((flags & 8u) != 0) ? 0.0f : 1.0f;
    float gw[3] = {
        -cw_attr_factor * bw0 * inv_w0 * (sum_dLdN_A0 + dL_d_inv_w),
        -cw_attr_factor * uw1 * inv_w1 * (sum_dLdN_A1 + dL_d_inv_w),
        -cw_attr_factor * vw2 * inv_w2 * (sum_dLdN_A2 + dL_d_inv_w)};

    float4 clips[3] = {c0, c1, c2};
    float inv_ws[3] = {inv_w0, inv_w1, inv_w2};
    float dL_dcz_arr[3] = {0.0f, 0.0f, 0.0f};
    float dL_dcw_total[3] = {gw[0], gw[1], gw[2]};

    if (g_d != 0.0f)
    {
      float d0 = c0.z * inv_w0;
      float d1 = c1.z * inv_w1;
      float d2 = c2.z * inv_w2;
      dL_du += g_d * (d1 - d0);
      dL_dv += g_d * (d2 - d0);

      float bary[3] = {b0, u, v};
      [unroll] for (int k = 0; k < 3; ++k)
      {
        float inv_cw = inv_ws[k];
        dL_dcz_arr[k] = g_d * bary[k] * inv_cw;
        dL_dcw_total[k] += -g_d * bary[k] * clips[k].z * inv_cw * inv_cw;
      }
    }

    float2 s0 = ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down);
    float2 s1 = ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down);
    float2 s2 = ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down);

    float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
    if (abs(two_a) >= kEpsDegen && (dL_du != 0.0f || dL_dv != 0.0f || g_d != 0.0f))
    {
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

        dclip[k] = float4(
            dL_dsx * half_w * inv_cw,
            dL_dsy * half_h * inv_cw,
            dL_dcz_arr[k],
            dL_dsx * half_w * (-cx * inv_cw2) + dL_dsy * half_h * (-cy * inv_cw2) + dL_dcw_total[k]);
      }
    }
    else
    {
      [unroll] for (int k = 0; k < 3; ++k)
        dclip[k] = float4(0.0f, 0.0f, 0.0f, gw[k]);
    }
  }

  if (!write_pos && !coalesce_attr)
    return;

  if (WaveActiveAllEqual(tri))
  {
    float4 c0_sum = write_pos ? WaveActiveSum(dclip[0]) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c1_sum = write_pos ? WaveActiveSum(dclip[1]) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 c2_sum = write_pos ? WaveActiveSum(dclip[2]) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sa0 = coalesce_attr ? WaveActiveSum(ga0) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sa1 = coalesce_attr ? WaveActiveSum(ga1) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sa2 = coalesce_attr ? WaveActiveSum(ga2) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (WaveIsFirstLane())
    {
      if (write_pos)
      {
        float3 g0 = mul(model_view_proj, c0_sum).xyz;
        float3 g1 = mul(model_view_proj, c1_sum).xyz;
        float3 g2 = mul(model_view_proj, c2_sum).xyz;
        atomicAddFloat3(dL_d_positions_u32, i0, g0);
        atomicAddFloat3(dL_d_positions_u32, i1, g1);
        atomicAddFloat3(dL_d_positions_u32, i2, g2);
      }
      if (coalesce_attr)
        emit_attr_grad(num_channels, base0, base1, base2, sa0, sa1, sa2);
    }
  }
  else
  {
    bool pending = true;
    [unroll] for (int stage = 0; stage < 6; ++stage)
    {
      uint4 pmask = WaveActiveBallot(pending);
      bool any_p = (pmask.x | pmask.y | pmask.z | pmask.w) != 0u;
      uint leader = any_p ? ballot_first_bit(pmask) : WaveGetLaneIndex();
      uint target_tri = WaveReadLaneAt(tri, leader);
      bool match = any_p && pending && (tri == target_tri);

      float4 c0_sum = write_pos ? WaveActiveSum(match ? dclip[0] : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 c1_sum = write_pos ? WaveActiveSum(match ? dclip[1] : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 c2_sum = write_pos ? WaveActiveSum(match ? dclip[2] : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sa0 = coalesce_attr ? WaveActiveSum(match ? ga0 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sa1 = coalesce_attr ? WaveActiveSum(match ? ga1 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sa2 = coalesce_attr ? WaveActiveSum(match ? ga2 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);

      if (match && (WaveGetLaneIndex() == leader))
      {
        if (write_pos)
        {
          float3 g0 = mul(model_view_proj, c0_sum).xyz;
          float3 g1 = mul(model_view_proj, c1_sum).xyz;
          float3 g2 = mul(model_view_proj, c2_sum).xyz;
          atomicAddFloat3(dL_d_positions_u32, i0, g0);
          atomicAddFloat3(dL_d_positions_u32, i1, g1);
          atomicAddFloat3(dL_d_positions_u32, i2, g2);
        }
        if (coalesce_attr)
          emit_attr_grad(num_channels, base0, base1, base2, sa0, sa1, sa2);
      }
      pending = pending && !match;
    }
    if (pending)
    {
      if (write_pos)
      {
        float3 g0 = mul(model_view_proj, dclip[0]).xyz;
        float3 g1 = mul(model_view_proj, dclip[1]).xyz;
        float3 g2 = mul(model_view_proj, dclip[2]).xyz;
        atomicAddFloat3(dL_d_positions_u32, i0, g0);
        atomicAddFloat3(dL_d_positions_u32, i1, g1);
        atomicAddFloat3(dL_d_positions_u32, i2, g2);
      }
      if (coalesce_attr)
        emit_attr_grad(num_channels, base0, base1, base2, ga0, ga1, ga2);
    }
  }
}
