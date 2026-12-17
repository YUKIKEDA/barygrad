// interpolate_rasterize_bwd.hlsl — Fused InterpolateBwd + RasterizeBwd (zero intermediate dL_d_uv / dL_d_clip_w)
// Supports ScreenBarycentric (optional pre-projected float4 clips via flags bit 4) and RayPlane modes,
// convergent 2x2 quad butterfly reduction, adaptive ballot peel on coarse meshes, and 64-bit accumulators.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_channels;
  uint flags; // bit 0: write_pos, bit 1: write_attr, bit 2: has_depth, bit 3: skip_clip_w, bit 4: preproj_clips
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
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u2);
RWStructuredBuffer<int64_t> attr_accum_i64 : register(u3);

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

float4 load_clip(uint vi)
{
  return float4(positions[4u * vi + 0u], positions[4u * vi + 1u], positions[4u * vi + 2u], positions[4u * vi + 3u]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID)
{
  bool write_pos = (flags & 1u) != 0u;
  bool write_attr = (flags & 2u) != 0u;
  bool has_depth = (flags & 4u) != 0u;
  if (!write_pos && !write_attr)
    return;

  uint pi = viewport.x + dtid.x;
  uint pj = viewport.y + dtid.y;
  bool active = (dtid.x < viewport.z) && (dtid.y < viewport.w) && (pi < resolution.x) && (pj < resolution.y);

  uint idx = pj * resolution.x + pi;
  uint img_base = idx * num_channels;
  bool is_rgb = (num_channels == 3u);
  bool ray_plane = (raster_flags & kRasterFlagRayPlane) != 0u;
  bool use_preproj = ((flags & 16u) != 0u) && !ray_plane;
  bool coalesce_attr = write_attr && (num_channels <= 4u);

  uint tri = 0xFFFFFFFFu;
  uint i0 = 0u, i1 = 0u, i2 = 0u;
  float4 vp0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 vp1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 vp2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga2 = float4(0.0f, 0.0f, 0.0f, 0.0f);

  if (active)
  {
    GeometryPixel gp = geometry_buffer[idx];
    if (gp.tri_id > 0u && gp.tri_id <= num_triangles)
    {
      tri = gp.tri_id - 1u;
      i0 = indices[3u * tri + 0u];
      i1 = indices[3u * tri + 1u];
      i2 = indices[3u * tri + 2u];
      if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
        tri = 0xFFFFFFFFu;
    }

    float g_d = 0.0f;
    float3 g_rgb = float3(0.0f, 0.0f, 0.0f);
    if (tri != 0xFFFFFFFFu)
    {
      bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
      bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;
      float depth_scale = depth_zero_to_one ? 0.5f : 1.0f;
      g_d = has_depth ? (dL_d_depth_buf[idx] * depth_scale) : 0.0f;

      if (is_rgb)
      {
        g_rgb = float3(dL_d_image[img_base + 0u], dL_d_image[img_base + 1u], dL_d_image[img_base + 2u]);
        if (g_d == 0.0f && g_rgb.x == 0.0f && g_rgb.y == 0.0f && g_rgb.z == 0.0f)
          tri = 0xFFFFFFFFu;
      }
      else
      {
        bool any_nonzero = (g_d != 0.0f);
        for (uint c0_i = 0u; !any_nonzero && c0_i < num_channels; ++c0_i)
          any_nonzero = (dL_d_image[img_base + c0_i] != 0.0f);
        if (!any_nonzero)
          tri = 0xFFFFFFFFu;
      }
    }

    if (tri != 0xFFFFFFFFu)
    {
      float u = gp.u;
      float v = gp.v;
      float b0 = 1.0f - u - v;
      uint base0 = i0 * num_channels;
      uint base1 = i1 * num_channels;
      uint base2 = i2 * num_channels;
      float2 sample_offset = float2(sample_offset_x, sample_offset_y);
      float attr_w0 = b0, attr_w1 = u, attr_w2 = v;
      bool valid_interp = true;

      if (ray_plane)
      {
        float3 p0 = load_pos(i0);
        float3 p1 = load_pos(i1);
        float3 p2 = load_pos(i2);
        float dL_du = 0.0f;
        float dL_dv = 0.0f;
        if (is_rgb)
        {
          if (write_pos)
          {
            float3 a0 = float3(vtx_attr[base0 + 0u], vtx_attr[base0 + 1u], vtx_attr[base0 + 2u]);
            float3 a1 = float3(vtx_attr[base1 + 0u], vtx_attr[base1 + 1u], vtx_attr[base1 + 2u]);
            float3 a2 = float3(vtx_attr[base2 + 0u], vtx_attr[base2 + 1u], vtx_attr[base2 + 2u]);
            dL_du = dot(g_rgb, a1 - a0);
            dL_dv = dot(g_rgb, a2 - a0);
          }
        }
        else
        {
          for (uint c = 0u; c < num_channels; ++c)
          {
            float g_c = dL_d_image[img_base + c];
            if (write_pos)
            {
              float A0 = vtx_attr[base0 + c];
              dL_du += g_c * (vtx_attr[base1 + c] - A0);
              dL_dv += g_c * (vtx_attr[base2 + c] - A0);
            }
          }
        }

        if (write_pos && (dL_du != 0.0f || dL_dv != 0.0f || g_d != 0.0f))
        {
          bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
          float2 ndc = pixel_to_ndc(pi, pj, viewport, sample_offset, y_down);
          float3 ray_org, ray_dir;
          if (ray_for_pixel_ndc_fast(ndc, ndc_to_world, ray_org, ray_dir))
          {
            float3 gm0 = float3(0.0f, 0.0f, 0.0f);
            float3 gm1 = float3(0.0f, 0.0f, 0.0f);
            float3 gm2 = float3(0.0f, 0.0f, 0.0f);
            if (g_d != 0.0f)
            {
              float t, u_hit, v_hit;
              if (ray_tri_plane_intersect(p0, p1, p2, ray_org, ray_dir, t, u_hit, v_hit))
              {
                float3 q = ray_org + t * ray_dir;
                float4 cq = mul(float4(q, 1.0f), model_view_proj);
                if (abs(cq.w) > 1e-12f)
                {
                  float inv_w = 1.0f / cq.w;
                  float4 dL_dclip_q = float4(0.0f, 0.0f, g_d * inv_w, -g_d * cq.z * inv_w * inv_w);
                  float dL_dt = dot(mul(model_view_proj, dL_dclip_q).xyz, ray_dir);
                  ray_tri_plane_intersect_bwd_uv(p0, p1, p2, ray_dir, u_hit, v_hit, dL_dt, dL_du, dL_dv, gm0, gm1, gm2);
                }
              }
            }
            else
            {
              ray_tri_plane_intersect_bwd_uv(p0, p1, p2, ray_dir, u, v, 0.0f, dL_du, dL_dv, gm0, gm1, gm2);
            }
            vp0 = float4(gm0, 0.0f);
            vp1 = float4(gm1, 0.0f);
            vp2 = float4(gm2, 0.0f);
          }
        }
      }
      else
      {
        float4 c0 = use_preproj ? load_clip(i0) : mul(float4(load_pos(i0), 1.0f), model_view_proj);
        float4 c1 = use_preproj ? load_clip(i1) : mul(float4(load_pos(i1), 1.0f), model_view_proj);
        float4 c2 = use_preproj ? load_clip(i2) : mul(float4(load_pos(i2), 1.0f), model_view_proj);
        if (abs(c0.w) <= 1e-12f || abs(c1.w) <= 1e-12f || abs(c2.w) <= 1e-12f)
          valid_interp = false;

        float inv_w0 = valid_interp ? (1.0f / c0.w) : 0.0f;
        float inv_w1 = valid_interp ? (1.0f / c1.w) : 0.0f;
        float inv_w2 = valid_interp ? (1.0f / c2.w) : 0.0f;
        float bw0 = b0 * inv_w0;
        float uw1 = u * inv_w1;
        float vw2 = v * inv_w2;
        float denom = bw0 + uw1 + vw2;
        if (abs(denom) <= 1e-20f)
          valid_interp = false;

        if (valid_interp)
        {
          float w_interp = 1.0f / denom;
          attr_w0 = w_interp * bw0;
          attr_w1 = w_interp * uw1;
          attr_w2 = w_interp * vw2;

          if (write_pos)
          {
            float dL_d_inv_w = 0.0f;
            float dL_du = 0.0f;
            float dL_dv = 0.0f;
            float sum_dLdN_A0 = 0.0f;
            float sum_dLdN_A1 = 0.0f;
            float sum_dLdN_A2 = 0.0f;

            if (is_rgb)
            {
              float3 a0 = float3(vtx_attr[base0 + 0u], vtx_attr[base0 + 1u], vtx_attr[base0 + 2u]);
              float3 a1 = float3(vtx_attr[base1 + 0u], vtx_attr[base1 + 1u], vtx_attr[base1 + 2u]);
              float3 a2 = float3(vtx_attr[base2 + 0u], vtx_attr[base2 + 1u], vtx_attr[base2 + 2u]);
              float3 a0_iw0 = a0 * inv_w0;
              float3 a1_iw1 = a1 * inv_w1;
              float3 a2_iw2 = a2 * inv_w2;
              float3 a_c = (b0 * a0_iw0 + u * a1_iw1 + v * a2_iw2) * w_interp;
              float3 dN = g_rgb * w_interp;
              dL_d_inv_w = -dot(g_rgb, a_c) * w_interp;
              dL_du = dot(dN, a1_iw1 - a0_iw0);
              dL_dv = dot(dN, a2_iw2 - a0_iw0);
              sum_dLdN_A0 = dot(dN, a0);
              sum_dLdN_A1 = dot(dN, a1);
              sum_dLdN_A2 = dot(dN, a2);
            }
            else
            {
              for (uint c = 0u; c < num_channels; ++c)
              {
                float g_c = dL_d_image[img_base + c];
                float A0 = vtx_attr[base0 + c];
                float A1 = vtx_attr[base1 + c];
                float A2 = vtx_attr[base2 + c];
                float A0_iw0 = A0 * inv_w0;
                float A1_iw1 = A1 * inv_w1;
                float A2_iw2 = A2 * inv_w2;
                float A_c = (b0 * A0_iw0 + u * A1_iw1 + v * A2_iw2) * w_interp;
                float dN = g_c * w_interp;
                dL_d_inv_w += -g_c * A_c * w_interp;
                dL_du += dN * (A1_iw1 - A0_iw0);
                dL_dv += dN * (A2_iw2 - A0_iw0);
                sum_dLdN_A0 += dN * A0;
                sum_dLdN_A1 += dN * A1;
                sum_dLdN_A2 += dN * A2;
              }
            }

            dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
            dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);

            float cw_attr_factor = ((flags & 8u) != 0u) ? 0.0f : 1.0f;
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

            bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
            float2 s0 = ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down);
            float2 s1 = ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down);
            float2 s2 = ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down);

            float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
            float4 dclip[3] = {
                float4(0.0f, 0.0f, 0.0f, gw[0]),
                float4(0.0f, 0.0f, 0.0f, gw[1]),
                float4(0.0f, 0.0f, 0.0f, gw[2])};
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
            vp0 = dclip[0];
            vp1 = dclip[1];
            vp2 = dclip[2];
          }
        }
        else
        {
          tri = 0xFFFFFFFFu;
        }
      }

      if (tri != 0xFFFFFFFFu)
      {
        if (write_attr && num_channels > 4u)
        {
          for (uint c = 0u; c < num_channels; ++c)
          {
            float g_c = dL_d_image[img_base + c];
            [loop] for (uint m = 0u; m < 3u; ++m)
            {
              uint aidx = (m == 0u) ? (base0 + c) : ((m == 1u) ? (base1 + c) : (base2 + c));
              float aval = g_c * ((m == 0u) ? attr_w0 : ((m == 1u) ? attr_w1 : attr_w2));
              float rem = addGradFixed64Rem(attr_accum_i64, aidx, aval);
              if (rem != 0.0f)
                atomicAddFloat(dL_d_vtx_attr_u32, aidx, rem);
            }
          }
        }
        if (coalesce_attr)
        {
          float4 g_rgba = is_rgb
              ? float4(g_rgb, 0.0f)
              : float4(
                    dL_d_image[img_base + 0u],
                    (num_channels > 1u) ? dL_d_image[img_base + 1u] : 0.0f,
                    (num_channels > 2u) ? dL_d_image[img_base + 2u] : 0.0f,
                    (num_channels > 3u) ? dL_d_image[img_base + 3u] : 0.0f);
          ga0 = g_rgba * attr_w0;
          ga1 = g_rgba * attr_w1;
          ga2 = g_rgba * attr_w2;
        }
      }
    }
  }

  if (!write_pos && !coalesce_attr)
    return;

  // All lanes in every 2x2 quad are convergent here: perform branchless 2x2 butterfly reduction.
  uint lane_idx = WaveGetLaneIndex();
  bool x_odd = (lane_idx & 1u) != 0u;
  uint tri_x = QuadReadAcrossX(tri);
  float4 x_vp0 = QuadReadAcrossX(vp0);
  float4 x_vp1 = QuadReadAcrossX(vp1);
  float4 x_vp2 = QuadReadAcrossX(vp2);
  float4 x_ga0 = QuadReadAcrossX(ga0);
  float4 x_ga1 = QuadReadAcrossX(ga1);
  float4 x_ga2 = QuadReadAcrossX(ga2);
  if (tri != 0xFFFFFFFFu && tri_x == tri)
  {
    if (!x_odd)
    {
      vp0 += x_vp0;
      vp1 += x_vp1;
      vp2 += x_vp2;
      ga0 += x_ga0;
      ga1 += x_ga1;
      ga2 += x_ga2;
    }
    else
    {
      tri = 0xFFFFFFFFu;
    }
  }

  bool y_odd = (lane_idx & 2u) != 0u;
  uint tri_y = QuadReadAcrossY(tri);
  float4 y_vp0 = QuadReadAcrossY(vp0);
  float4 y_vp1 = QuadReadAcrossY(vp1);
  float4 y_vp2 = QuadReadAcrossY(vp2);
  float4 y_ga0 = QuadReadAcrossY(ga0);
  float4 y_ga1 = QuadReadAcrossY(ga1);
  float4 y_ga2 = QuadReadAcrossY(ga2);
  if (tri != 0xFFFFFFFFu && tri_y == tri)
  {
    if (!y_odd)
    {
      vp0 += y_vp0;
      vp1 += y_vp1;
      vp2 += y_vp2;
      ga0 += y_ga0;
      ga1 += y_ga1;
      ga2 += y_ga2;
    }
    else
    {
      tri = 0xFFFFFFFFu;
    }
  }

  bool pending = (tri != 0xFFFFFFFFu);
  bool do_emit = false;
  if (num_triangles * 4u >= viewport.z * viewport.w)
  {
    // Fine-triangle regime: emit directly after 2x2 quad reduction (avoids wave peel overhead).
    do_emit = pending;
  }
  else
  {
    // Coarse/medium triangle regime: 2-stage uniform ballot-peel across surviving quad leaders.
    [loop] for (int stage = 0; stage < 2; ++stage)
    {
      uint4 pmask = WaveActiveBallot(pending);
      if ((pmask.x | pmask.y | pmask.z | pmask.w) == 0u)
        break;
      uint leader = ballot_first_bit(pmask);
      uint target_tri = WaveReadLaneAt(tri, leader);
      bool match = pending && (tri == target_tri);

      float4 s_vp0 = write_pos ? WaveActiveSum(match ? vp0 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_vp1 = write_pos ? WaveActiveSum(match ? vp1 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_vp2 = write_pos ? WaveActiveSum(match ? vp2 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_ga0 = coalesce_attr ? WaveActiveSum(match ? ga0 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_ga1 = coalesce_attr ? WaveActiveSum(match ? ga1 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 s_ga2 = coalesce_attr ? WaveActiveSum(match ? ga2 : float4(0.0f, 0.0f, 0.0f, 0.0f)) : float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (lane_idx == leader)
      {
        vp0 = s_vp0;
        vp1 = s_vp1;
        vp2 = s_vp2;
        ga0 = s_ga0;
        ga1 = s_ga1;
        ga2 = s_ga2;
        do_emit = true;
      }
      pending = pending && !match;
    }
    if (pending)
      do_emit = true;
  }

  if (do_emit)
  {
    if (write_pos)
    {
      float3 g0 = ray_plane ? vp0.xyz : mul(model_view_proj, vp0).xyz;
      float3 g1 = ray_plane ? vp1.xyz : mul(model_view_proj, vp1).xyz;
      float3 g2 = ray_plane ? vp2.xyz : mul(model_view_proj, vp2).xyz;
      atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, i0, i1, i2, g0, g1, g2);
    }
    if (coalesce_attr)
    {
      if (is_rgb)
      {
        atomicAddGradFixed64_Tri3(attr_accum_i64, dL_d_vtx_attr_u32, i0, i1, i2, ga0.xyz, ga1.xyz, ga2.xyz);
      }
      else
      {
        uint base0 = i0 * num_channels;
        uint base1 = i1 * num_channels;
        uint base2 = i2 * num_channels;
        [loop] for (uint c = 0u; c < num_channels; ++c)
        {
          [loop] for (uint v_i = 0u; v_i < 3u; ++v_i)
          {
            uint abase = (v_i == 0u) ? base0 : ((v_i == 1u) ? base1 : base2);
            float aval = vec4_at((v_i == 0u) ? ga0 : ((v_i == 1u) ? ga1 : ga2), c);
            float rem = addGradFixed64Rem(attr_accum_i64, abase + c, aval);
            if (rem != 0.0f)
              atomicAddFloat(dL_d_vtx_attr_u32, abase + c, rem);
          }
        }
      }
    }
  }
}
