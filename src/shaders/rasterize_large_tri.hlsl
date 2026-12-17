// rasterize_large_tri.hlsl — 8x8 tile-parallel Pass 1 rasterizer for large triangles (> 4096 px)
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint4 viewport;
  uint cull_mode;
  uint raster_flags;
  float edge_epsilon;
  float min_depth;
  float max_depth;
  float near_w_epsilon;
  float2 sample_offset;
  float m11;
  uint max_large_tiles;
  float2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<float4> proj_verts_v4 : register(t2);
StructuredBuffer<uint2> large_tile_queue : register(t3);
StructuredBuffer<uint64_t> prev_depth_id_buf : register(t4);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);

void prep_edge_tl_lt(
    uint va,
    uint vb,
    float2 sa,
    float2 sb,
    float sgn,
    float y_sign,
    out float2 out_ea,
    out float2 out_ed,
    out float out_dir,
    out bool out_tie)
{
  bool canon = (va < vb);
  out_ea = bsel2(canon, sa, sb);
  out_ed = bsel2(canon, sb - sa, sa - sb);
  out_dir = bsel(canon, 1.0f, -1.0f) * sgn;
  float nx = sgn * (sb.y - sa.y);
  float ny_down = y_sign * sgn * (sb.x - sa.x);
  out_tie = (nx > 0.0f) | ((nx == 0.0f) & (ny_down > 0.0f));
}

groupshared uint gs_tri;
groupshared uint gs_tile_xy;
groupshared float2 gs_s0, gs_s1, gs_s2;
groupshared float gs_d0, gs_d1, gs_d2;
groupshared float gs_iw0, gs_iw1, gs_iw2;
groupshared float gs_inv_two_a, gs_sgn;
groupshared float2 gs_ea20, gs_ed20, gs_ea01, gs_ed01, gs_ea12, gs_ed12;
groupshared float gs_dir20, gs_dir01, gs_dir12;
groupshared uint gs_tl_ties;

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
  if (gidx == 0u)
  {
    uint2 item = large_tile_queue[gid.x];
    uint tri = item.x;
    gs_tri = tri;
    gs_tile_xy = item.y;

    uint i0 = indices[3u * tri + 0u];
    uint i1 = indices[3u * tri + 1u];
    uint i2 = indices[3u * tri + 2u];
    float4 pv0 = proj_verts_v4[i0];
    float4 pv1 = proj_verts_v4[i1];
    float4 pv2 = proj_verts_v4[i2];

    gs_s0 = pv0.xy; gs_s1 = pv1.xy; gs_s2 = pv2.xy;
    gs_d0 = pv0.z;  gs_d1 = pv1.z;  gs_d2 = pv2.z;
    gs_iw0 = pv0.w; gs_iw1 = pv1.w; gs_iw2 = pv2.w;

    float two_a = (pv0.x - pv1.x) * (pv2.y - pv1.y) - (pv0.y - pv1.y) * (pv2.x - pv1.x);
    float inv_two_a = 1.0f / two_a;
    float sgn = bsel(two_a > 0.0f, 1.0f, -1.0f);
    gs_inv_two_a = inv_two_a;
    gs_sgn = sgn;

    gs_tl_ties = 0u;
    if ((raster_flags & kRasterFlagTopLeft) != 0u)
    {
      bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
      float y_sign = bsel(y_down, -1.0f, 1.0f);
      float2 ea20, ed20, ea01, ed01, ea12, ed12;
      float dir20, dir01, dir12;
      bool tie20, tie01, tie12;
      prep_edge_tl_lt(i2, i0, pv2.xy, pv0.xy, sgn, y_sign, ea20, ed20, dir20, tie20);
      prep_edge_tl_lt(i0, i1, pv0.xy, pv1.xy, sgn, y_sign, ea01, ed01, dir01, tie01);
      prep_edge_tl_lt(i1, i2, pv1.xy, pv2.xy, sgn, y_sign, ea12, ed12, dir12, tie12);
      gs_ea20 = ea20; gs_ed20 = ed20; gs_dir20 = dir20;
      gs_ea01 = ea01; gs_ed01 = ed01; gs_dir01 = dir01;
      gs_ea12 = ea12; gs_ed12 = ed12; gs_dir12 = dir12;
      gs_tl_ties = (tie20 ? 1u : 0u) | (tie01 ? 2u : 0u) | (tie12 ? 4u : 0u);
    }
  }
  GroupMemoryBarrierWithGroupSync();

  int tx = (int)(gs_tile_xy & 0xFFFFu);
  int ty = (int)(gs_tile_xy >> 16u);
  int pi = (int)viewport.x + tx * 8 + (int)gtid.x;
  int pj = (int)viewport.y + ty * 8 + (int)gtid.y;
  int vp_xmax = (int)viewport.x + (int)viewport.z - 1;
  int vp_ymax = (int)viewport.y + (int)viewport.w - 1;
  if (pi > vp_xmax || pj > vp_ymax)
    return;

  float qx = (float)pi;
  float qy = (float)pj;
  float2 s0 = gs_s0;
  float2 s1 = gs_s1;
  float2 s2 = gs_s2;
  float inv_two_a = gs_inv_two_a;
  float u_bary = ((qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x)) * inv_two_a;
  float v_bary = ((qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x)) * inv_two_a;
  float b0 = 1.0f - u_bary - v_bary;

  bool inside;
  if ((raster_flags & kRasterFlagTopLeft) != 0u)
  {
    bool tie20 = (gs_tl_ties & 1u) != 0u;
    bool tie01 = (gs_tl_ties & 2u) != 0u;
    bool tie12 = (gs_tl_ties & 4u) != 0u;
    float f20 = gs_dir20 * ((qx - gs_ea20.x) * gs_ed20.y - (qy - gs_ea20.y) * gs_ed20.x);
    float f01 = gs_dir01 * ((qx - gs_ea01.x) * gs_ed01.y - (qy - gs_ea01.y) * gs_ed01.x);
    float f12 = gs_dir12 * ((qx - gs_ea12.x) * gs_ed12.y - (qy - gs_ea12.y) * gs_ed12.x);
    inside = ((f20 > 0.0f) | ((f20 == 0.0f) & tie20)) &
             ((f01 > 0.0f) | ((f01 == 0.0f) & tie01)) &
             ((f12 > 0.0f) | ((f12 == 0.0f) & tie12));
  }
  else
  {
    float neg_eps = -edge_epsilon;
    inside = (u_bary >= neg_eps) & (v_bary >= neg_eps) & (b0 >= neg_eps);
  }
  if (!inside)
    return;

  float depth = b0 * gs_d0 + u_bary * gs_d1 + v_bary * gs_d2;
  if ((raster_flags & kRasterFlagRayPlane) != 0u)
  {
    bool is_mat_sign_w = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
    bool is_neg_w = (raster_flags & kRasterFlagClipWNegative) != 0u;
    bool w_abs_mode = is_mat_sign_w & (m11 == 0.0f);
    float w_valid_sign = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));
    float inv_w_p = b0 * gs_iw0 + u_bary * gs_iw1 + v_bary * gs_iw2;
    float cq_test = bsel(w_abs_mode, abs(inv_w_p) - 1e-20f, inv_w_p * w_valid_sign);
    if (cq_test <= 0.0f || !isfinite(depth))
      return;
  }

  bool no_clip_depth = (raster_flags & kRasterFlagClipDepthRange) == 0u;
  if (!(no_clip_depth | ((depth >= min_depth) & (depth <= max_depth))))
    return;

  uint depth_xor_mask = ((raster_flags & kRasterFlagDepthGreater) != 0u) ? 0xFFFFFFFFu : 0u;
  uint pix = (uint)pj * resolution.x + (uint)pi;
  uint64_t tri_low = (uint64_t)(gs_tri + 1u);
  uint64_t key = ((uint64_t)(float_to_ordered_uint(depth) ^ depth_xor_mask) << 32) | tri_low;
  if ((raster_flags & kRasterFlagPeelPrevKey) != 0u)
  {
    uint64_t prev_key = prev_depth_id_buf[pix];
    if ((key <= prev_key) || (tri_low == (prev_key & 0xFFFFFFFFull)))
      return;
  }
  if (key < depth_id_buf[pix])
  {
    InterlockedMin(depth_id_buf[pix], key);
  }
}
