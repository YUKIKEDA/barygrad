// rasterize_geom_clip.hlsl — Pass 2 of 2-pass race-free rasterizer for clip_near_plane ScreenBarycentric
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint4 viewport; // x, y, width, height
  uint raster_flags;
  float clear_depth;
  float near_w_epsilon;
  float m11;
  float2 sample_offset;
  float edge_epsilon;
  float _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint64_t> depth_id_buf : register(t2);
RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

bool eval_clipped_subtri_bary(
    float4 c0, float4 c1, float4 c2,
    float d0_near, float d1_near, float d2_near,
    uint sub_idx,
    uint va, uint vb, uint vc,
    float qx, float qy,
    bool y_down, bool top_left,
    out float orig_u, out float orig_v)
{
  float4 ca, cb, cc;
  float3 ba, bb, bc;
  uint3 tl_ids;
  bool sub_ok = clip_triangle_sub_branchless(
      c0, c1, c2, uint3(va, vb, vc), d0_near, d1_near, d2_near, sub_idx,
      ca, cb, cc, ba, bb, bc, tl_ids);

  float iw0 = safe_rcp(ca.w);
  float iw1 = safe_rcp(cb.w);
  float iw2 = safe_rcp(cc.w);

  float2 s0 = ndc_to_viewport_screen(ca.xy * iw0, viewport, sample_offset, y_down);
  float2 s1 = ndc_to_viewport_screen(cb.xy * iw1, viewport, sample_offset, y_down);
  float2 s2 = ndc_to_viewport_screen(cc.xy * iw2, viewport, sample_offset, y_down);

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  bool area_ok = abs(two_a) >= kEpsDegen;
  float inv_two_a = safe_rcp(two_a);
  float sgn = bsel(two_a > 0.0f, 1.0f, -1.0f);
  float y_sign = bsel(y_down, -1.0f, 1.0f);

  float e01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
  float e20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);
  float su = e20 * inv_two_a;
  float sv = e01 * inv_two_a;
  float sb0 = 1.0f - su - sv;

  bool tl_ok = top_left_edge_ok(tl_ids.z, tl_ids.x, s2, s0, qx, qy, sgn, y_sign) &
               top_left_edge_ok(tl_ids.x, tl_ids.y, s0, s1, qx, qy, sgn, y_sign) &
               top_left_edge_ok(tl_ids.y, tl_ids.z, s1, s2, qx, qy, sgn, y_sign);
  bool eps_ok = (su >= -edge_epsilon) & (sv >= -edge_epsilon) & (sb0 >= -edge_epsilon);
  bool inside = top_left ? tl_ok : eps_ok;

  float inv_w = sb0 * iw0 + su * iw1 + sv * iw2;
  bool w_ok = abs(inv_w) > 1e-20f;
  float w_interp = safe_rcp(inv_w);
  orig_u = (sb0 * ba.y * iw0 + su * bb.y * iw1 + sv * bc.y * iw2) * w_interp;
  orig_v = (sb0 * ba.z * iw0 + su * bb.z * iw1 + sv * bc.z * iw2) * w_interp;
  return sub_ok & area_ok & inside & w_ok;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if ((dtid.x >= viewport.z) | (dtid.y >= viewport.w))
    return;

  uint pi = viewport.x + dtid.x;
  uint pj = viewport.y + dtid.y;
  if ((pi >= resolution.x) | (pj >= resolution.y))
    return;

  uint idx = pj * resolution.x + pi;
  uint64_t packed = depth_id_buf[idx];
  uint tri_id = (uint)(packed & 0xFFFFFFFFull);

  if ((tri_id == 0u) | (tri_id > num_triangles))
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0u;
    geometry_buffer[idx] = bg;
    return;
  }

  uint tri = tri_id - 1u;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0u;
    geometry_buffer[idx] = bg;
    return;
  }

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool depth_greater = (raster_flags & kRasterFlagDepthGreater) != 0u;
  bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;
  bool top_left = (raster_flags & kRasterFlagTopLeft) != 0u;

  float ndc_z = decode_depth_f32((uint)(packed >> 32), depth_greater);
  float out_depth = bsel(depth_zero_to_one, 0.5f * (ndc_z + 1.0f), ndc_z);

  float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
  float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
  float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

  float d0_near = near_plane_dist(c0, raster_flags, m11, near_w_epsilon);
  float d1_near = near_plane_dist(c1, raster_flags, m11, near_w_epsilon);
  float d2_near = near_plane_dist(c2, raster_flags, m11, near_w_epsilon);

  bool needs_clip = (d0_near < 0.0f) | (d1_near < 0.0f) | (d2_near < 0.0f);

  float qx = (float)pi;
  float qy = (float)pj;

  float ou0, ov0, ou1, ov1;
  bool ok0 = needs_clip & eval_clipped_subtri_bary(
      c0, c1, c2, d0_near, d1_near, d2_near, 0u, i0, i1, i2, qx, qy, y_down, top_left, ou0, ov0);
  bool ok1 = needs_clip & eval_clipped_subtri_bary(
      c0, c1, c2, d0_near, d1_near, d2_near, 1u, i0, i1, i2, qx, qy, y_down, top_left, ou1, ov1);

  float2 s0 = ndc_to_viewport_screen(c0.xy * safe_rcp(c0.w), viewport, sample_offset, y_down);
  float2 s1 = ndc_to_viewport_screen(c1.xy * safe_rcp(c1.w), viewport, sample_offset, y_down);
  float2 s2 = ndc_to_viewport_screen(c2.xy * safe_rcp(c2.w), viewport, sample_offset, y_down);
  float ftwo_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  float finv_two_a = safe_rcp(ftwo_a);
  float fe01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
  float fe20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);
  float fu = fe20 * finv_two_a;
  float fv = fe01 * finv_two_a;

  GeometryPixel gp;
  gp.u = bsel(ok0, ou0, bsel(ok1, ou1, fu));
  gp.v = bsel(ok0, ov0, bsel(ok1, ov1, fv));
  gp.depth = out_depth;
  gp.tri_id = tri_id;
  geometry_buffer[idx] = gp;
}
