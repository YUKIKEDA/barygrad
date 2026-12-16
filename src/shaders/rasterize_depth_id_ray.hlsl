// rasterize_depth_id_ray.hlsl — Pass 1 rasterizer for GeometryMode::RayPlane
// Evaluates pixel ray vs 3D triangle plane intersection with zero-diamond CFG.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;     // canvas resolution
  uint num_vertices;
  uint num_triangles;
  uint4 viewport;       // x, y, width, height
  uint cull_mode;       // 0 = None, 1 = Back, 2 = Front
  uint raster_flags;    // kRasterFlag*
  float edge_epsilon;
  float min_depth;
  float max_depth;
  float near_w_epsilon;
  float2 sample_offset;
  float m11;
  uint sub_pass;
  float2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

void prep_edge_tl(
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

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if (dtid.x >= num_triangles)
    return;

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool depth_greater = (raster_flags & kRasterFlagDepthGreater) != 0u;
  bool no_clip_depth = (raster_flags & kRasterFlagClipDepthRange) == 0u;
  bool top_left = (raster_flags & kRasterFlagTopLeft) != 0u;
  bool clip_near = (raster_flags & kRasterFlagClipNearPlane) != 0u;
  bool is_mat_sign_w = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
  bool is_neg_w = (raster_flags & kRasterFlagClipWNegative) != 0u;

  uint depth_xor_mask = depth_greater ? 0xFFFFFFFFu : 0u;
  float y_sign = bsel(y_down, -1.0f, 1.0f);
  float neg_edge_eps = -edge_epsilon;
  float w_mul = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));
  float w_thr = bsel(is_mat_sign_w, 0.0f, max(0.0f, near_w_epsilon));
  bool w_abs_mode = is_mat_sign_w & (m11 == 0.0f);
  float w_valid_sign = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));

  int vp_xmin = (int)viewport.x;
  int vp_ymin = (int)viewport.y;
  int vp_xmax = vp_xmin + (int)viewport.z - 1;
  int vp_ymax = vp_ymin + (int)viewport.w - 1;
  float inv_vp_w = 2.0f / (float)viewport.z;
  float inv_vp_h = 2.0f / (float)viewport.w;

  for (uint tri = dtid.x; tri < num_triangles; tri = (kGridStride1D <= num_triangles - tri) ? (tri + kGridStride1D) : num_triangles)
  {
    uint i0 = indices[3 * tri + 0];
    uint i1 = indices[3 * tri + 1];
    uint i2 = indices[3 * tri + 2];
    if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
      continue;

    float3 p0 = load_pos(i0);
    float3 p1 = load_pos(i1);
    float3 p2 = load_pos(i2);

    float4 c0 = mul(float4(p0, 1.0f), model_view_proj);
    float4 c1 = mul(float4(p1, 1.0f), model_view_proj);
    float4 c2 = mul(float4(p2, 1.0f), model_view_proj);

    float tw0 = bsel(w_abs_mode, abs(c0.w) - 1e-12f, c0.w * w_mul - w_thr);
    float tw1 = bsel(w_abs_mode, abs(c1.w) - 1e-12f, c1.w * w_mul - w_thr);
    float tw2 = bsel(w_abs_mode, abs(c2.w) - 1e-12f, c2.w * w_mul - w_thr);
    bool all_w_ok = (tw0 > 0.0f) & (tw1 > 0.0f) & (tw2 > 0.0f);
    bool unclipped_ok = (sub_pass == 0u) & all_w_ok;

    float d0_near = near_plane_dist(c0, raster_flags, m11, near_w_epsilon);
    float d1_near = near_plane_dist(c1, raster_flags, m11, near_w_epsilon);
    float d2_near = near_plane_dist(c2, raster_flags, m11, near_w_epsilon);
    float4 clip_ca, clip_cb, clip_cc;
    float3 ba, bb, bc;
    bool sub_ok = clip_triangle_sub_branchless(
        c0, c1, c2, d0_near, d1_near, d2_near, sub_pass,
        clip_ca, clip_cb, clip_cc, ba, bb, bc);
    bool clipped_ok = ((!is_mat_sign_w) | all_w_ok) & sub_ok;

    bool tri_ok = clip_near ? clipped_ok : unclipped_ok;
    if (!tri_ok)
      continue;

    float4 ca = bsel4(clip_near, clip_ca, c0);
    float4 cb = bsel4(clip_near, clip_cb, c1);
    float4 cc = bsel4(clip_near, clip_cc, c2);

    float inv_w0 = 1.0f / ca.w;
    float inv_w1 = 1.0f / cb.w;
    float inv_w2 = 1.0f / cc.w;

    float2 s0 = ndc_to_viewport_screen(ca.xy * inv_w0, viewport, sample_offset, y_down);
    float2 s1 = ndc_to_viewport_screen(cb.xy * inv_w1, viewport, sample_offset, y_down);
    float2 s2 = ndc_to_viewport_screen(cc.xy * inv_w2, viewport, sample_offset, y_down);

    float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
    float signed_two_a = bsel(y_down, -two_a, two_a);
    bool culled = ((cull_mode == 1u) & (signed_two_a > 0.0f)) |
                  ((cull_mode == 2u) & (signed_two_a < 0.0f));
    if ((abs(two_a) < kEpsDegen) | culled)
      continue;

    float min_sx = clamp(min(s0.x, min(s1.x, s2.x)), -1.0e7f, 1.0e7f);
    float max_sx = clamp(max(s0.x, max(s1.x, s2.x)), -1.0e7f, 1.0e7f);
    float min_sy = clamp(min(s0.y, min(s1.y, s2.y)), -1.0e7f, 1.0e7f);
    float max_sy = clamp(max(s0.y, max(s1.y, s2.y)), -1.0e7f, 1.0e7f);
    int ixmin = max(vp_xmin, (int)floor(min_sx));
    int ixmax = min(vp_xmax, (int)ceil(max_sx));
    int iymin = max(vp_ymin, (int)floor(min_sy));
    int iymax = min(vp_ymax, (int)ceil(max_sy));
    if ((ixmin > ixmax) | (iymin > iymax))
      continue;

    float inv_two_a = 1.0f / two_a;
    float sgn = bsel(two_a > 0.0f, 1.0f, -1.0f);

    float du_dx = (s0.y - s2.y) * inv_two_a;
    float du_dy = -(s0.x - s2.x) * inv_two_a;
    float dv_dx = (s1.y - s0.y) * inv_two_a;
    float dv_dy = -(s1.x - s0.x) * inv_two_a;

    float qx0 = (float)ixmin;
    float qy0 = (float)iymin;
    float u_base = ((qx0 - s2.x) * (s0.y - s2.y) - (qy0 - s2.y) * (s0.x - s2.x)) * inv_two_a;
    float v_base = ((qx0 - s0.x) * (s1.y - s0.y) - (qy0 - s0.y) * (s1.x - s0.x)) * inv_two_a;
    uint64_t tri_low = (uint64_t)(tri + 1u);

    float2 ea20, ed20, ea01, ed01, ea12, ed12;
    float dir20, dir01, dir12;
    bool tie20, tie01, tie12;
    prep_edge_tl(i2, i0, s2, s0, sgn, y_sign, ea20, ed20, dir20, tie20);
    prep_edge_tl(i0, i1, s0, s1, sgn, y_sign, ea01, ed01, dir01, tie01);
    prep_edge_tl(i1, i2, s1, s2, sgn, y_sign, ea12, ed12, dir12, tie12);

    for (int pj = iymin; pj <= iymax; ++pj)
    {
      float dy = (float)(pj - iymin);
      float qy = (float)pj;
      float u_row = u_base + dy * du_dy;
      float v_row = v_base + dy * dv_dy;
      uint row = (uint)pj * resolution.x;
      float ly = (float)(pj - vp_ymin) + sample_offset.y;
      float ndc_y = y_sign * (ly * inv_vp_h - 1.0f);

      for (int pi = ixmin; pi <= ixmax; ++pi)
      {
        float dx = (float)(pi - ixmin);
        float qx = (float)pi;
        float u_bary = u_row + dx * du_dx;
        float v_bary = v_row + dx * dv_dx;
        float b0 = 1.0f - u_bary - v_bary;

        float f20 = dir20 * ((qx - ea20.x) * ed20.y - (qy - ea20.y) * ed20.x);
        float f01 = dir01 * ((qx - ea01.x) * ed01.y - (qy - ea01.y) * ed01.x);
        float f12 = dir12 * ((qx - ea12.x) * ed12.y - (qy - ea12.y) * ed12.x);
        bool tl_ok = ((f20 > 0.0f) | ((f20 == 0.0f) & tie20)) &
                     ((f01 > 0.0f) | ((f01 == 0.0f) & tie01)) &
                     ((f12 > 0.0f) | ((f12 == 0.0f) & tie12));
        bool eps_ok = (u_bary >= neg_edge_eps) & (v_bary >= neg_edge_eps) & (b0 >= neg_edge_eps);
        bool inside = top_left ? tl_ok : eps_ok;
        if (!inside)
          continue;

        float lx = (float)(pi - vp_xmin) + sample_offset.x;
        float2 ndc = float2(lx * inv_vp_w - 1.0f, ndc_y);
        float3 ray_org, ray_dir;
        float rt, ru, rv;
        bool r_ok = ray_for_pixel_ndc_branchless(ndc, ndc_to_world, ray_org, ray_dir);
        bool h_ok = ray_tri_plane_intersect_branchless(p0, p1, p2, ray_org, ray_dir, rt, ru, rv);
        float3 q = ray_org + rt * ray_dir;
        float4 cq = mul(float4(q, 1.0f), model_view_proj);
        float cq_test = bsel(w_abs_mode, abs(cq.w) - 1e-12f, cq.w * w_valid_sign);
        bool cq_ok = cq_test > 0.0f;
        float depth = cq.z / bsel(cq_ok, cq.w, 1.0f);
        bool depth_ok = isfinite(depth) & (no_clip_depth | ((depth >= min_depth) & (depth <= max_depth)));
        if (!(r_ok & h_ok & cq_ok & depth_ok))
          continue;

        uint pix = row + (uint)pi;
        uint64_t key = ((uint64_t)(float_to_ordered_uint(depth) ^ depth_xor_mask) << 32) | tri_low;
        if (key < depth_id_buf[pix])
        {
          InterlockedMin(depth_id_buf[pix], key);
        }
      }
    }
  }
}
