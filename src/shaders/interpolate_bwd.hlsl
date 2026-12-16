// interpolate_bwd.hlsl — Backward pass for perspective-correct or 3D RayPlane interpolation
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint flags; // bit 0: write_attr, bit 1: write_clip_w
  uint num_vertices;
  uint num_triangles;
  uint raster_flags;
  uint w_offset;
  uint4 viewport; // x, y, width, height
  float2 sample_offset;
  float2 _pad3;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
StructuredBuffer<float> dL_d_image : register(t4);

RWStructuredBuffer<uint> dL_d_vtx_attr_u32 : register(u0);
RWStructuredBuffer<float2> dL_d_uv : register(u1);
RWStructuredBuffer<uint> dL_d_clip_w_u32 : register(u2);

float clip_w_of(uint vi)
{
  float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
  return mul(float4(p, 1.0f), model_view_proj).w;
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
  {
    dL_d_uv[idx] = float2(0.0f, 0.0f);
    return;
  }

  uint tri = gp.tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
  {
    dL_d_uv[idx] = float2(0.0f, 0.0f);
    return;
  }

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;
  uint img_base = idx * num_channels;

  bool write_attr = (flags & 1u) != 0;
  bool write_w = (flags & 2u) != 0;
  bool ray_plane = (raster_flags & kRasterFlagRayPlane) != 0u;
  bool coalesce_vec4 = (write_attr || write_w) && (num_channels <= 4u);

  float4 ga0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 ga2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
  float gw0 = 0.0f;
  float gw1 = 0.0f;
  float gw2 = 0.0f;

  if (ray_plane)
  {
    float dL_du = 0.0f;
    float dL_dv = 0.0f;
    if (num_channels <= 4u)
    {
      for (uint c = 0; c < num_channels; ++c)
      {
        float g_c = dL_d_image[img_base + c];
        float A0 = vtx_attr[base0 + c];
        float A1 = vtx_attr[base1 + c];
        float A2 = vtx_attr[base2 + c];
        dL_du += g_c * (A1 - A0);
        dL_dv += g_c * (A2 - A0);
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
        float A0 = vtx_attr[base0 + c];
        float A1 = vtx_attr[base1 + c];
        float A2 = vtx_attr[base2 + c];
        dL_du += g_c * (A1 - A0);
        dL_dv += g_c * (A2 - A0);
        if (write_attr)
        {
          atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, g_c * b0);
          atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, g_c * u);
          atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, g_c * v);
        }
      }
    }
    dL_d_uv[idx] = float2(dL_du, dL_dv);
  }
  else
  {
    float cw0 = clip_w_of(i0);
    float cw1 = clip_w_of(i1);
    float cw2 = clip_w_of(i2);
    if (abs(cw0) <= 1e-12f || abs(cw1) <= 1e-12f || abs(cw2) <= 1e-12f)
    {
      dL_d_uv[idx] = float2(0.0f, 0.0f);
      return;
    }

    float inv_w0 = 1.0f / cw0;
    float inv_w1 = 1.0f / cw1;
    float inv_w2 = 1.0f / cw2;
    float bw0 = b0 * inv_w0;
    float uw1 = u * inv_w1;
    float vw2 = v * inv_w2;
    float denom = bw0 + uw1 + vw2;
    if (abs(denom) <= 1e-20f)
    {
      dL_d_uv[idx] = float2(0.0f, 0.0f);
      return;
    }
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

        if (write_w)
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

        if (write_w)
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

    dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
    dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);
    dL_d_uv[idx] = float2(dL_du, dL_dv);

    if (write_w)
    {
      gw0 = -bw0 * inv_w0 * (sum_dLdN_A0 + dL_d_inv_w);
      gw1 = -uw1 * inv_w1 * (sum_dLdN_A1 + dL_d_inv_w);
      gw2 = -vw2 * inv_w2 * (sum_dLdN_A2 + dL_d_inv_w);
    }
  }

  if (!coalesce_vec4)
    return;

  if (WaveActiveAllEqual(tri))
  {
    float4 sa0 = WaveActiveSum(ga0);
    float4 sa1 = WaveActiveSum(ga1);
    float4 sa2 = WaveActiveSum(ga2);
    float sw0 = write_w && !ray_plane ? WaveActiveSum(gw0) : 0.0f;
    float sw1 = write_w && !ray_plane ? WaveActiveSum(gw1) : 0.0f;
    float sw2 = write_w && !ray_plane ? WaveActiveSum(gw2) : 0.0f;
    if (WaveIsFirstLane())
    {
      if (write_attr)
      {
        for (uint c = 0; c < num_channels; ++c)
        {
          atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, sa0[c]);
          atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, sa1[c]);
          atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, sa2[c]);
        }
      }
      if (write_w && !ray_plane)
      {
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i0, sw0);
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i1, sw1);
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i2, sw2);
      }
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

        float4 sa0 = WaveActiveSum(match ? ga0 : float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 sa1 = WaveActiveSum(match ? ga1 : float4(0.0f, 0.0f, 0.0f, 0.0f));
        float4 sa2 = WaveActiveSum(match ? ga2 : float4(0.0f, 0.0f, 0.0f, 0.0f));
        float sw0 = (write_w && !ray_plane) ? WaveActiveSum(match ? gw0 : 0.0f) : 0.0f;
        float sw1 = (write_w && !ray_plane) ? WaveActiveSum(match ? gw1 : 0.0f) : 0.0f;
        float sw2 = (write_w && !ray_plane) ? WaveActiveSum(match ? gw2 : 0.0f) : 0.0f;

        if (lane == leader)
        {
          ga0 = sa0;
          ga1 = sa1;
          ga2 = sa2;
          gw0 = sw0;
          gw1 = sw1;
          gw2 = sw2;
          do_emit = true;
        }
        pending = pending && !match;
      }
      if (pending)
        do_emit = true;
    }

    if (do_emit)
    {
      if (write_attr)
      {
        for (uint c = 0; c < num_channels; ++c)
        {
          atomicAddFloat(dL_d_vtx_attr_u32, base0 + c, ga0[c]);
          atomicAddFloat(dL_d_vtx_attr_u32, base1 + c, ga1[c]);
          atomicAddFloat(dL_d_vtx_attr_u32, base2 + c, ga2[c]);
        }
      }
      if (write_w && !ray_plane)
      {
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i0, gw0);
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i1, gw1);
        atomicAddFloat(dL_d_clip_w_u32, w_offset + i2, gw2);
      }
    }
  }
}
