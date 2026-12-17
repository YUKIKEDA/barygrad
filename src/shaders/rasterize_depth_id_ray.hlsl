// rasterize_depth_id_ray.hlsl — Pass 1 rasterizer for RayPlane (single-pass near-clip, 16B proj cache, large-tri indirect offload)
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
StructuredBuffer<uint64_t> prev_depth_id_buf : register(t4);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);
RWStructuredBuffer<uint2> large_tile_queue : register(u1);
RWStructuredBuffer<uint> large_tile_args : register(u2);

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

void emit_subtri_ray(
    uint tri,
    uint i0, uint i1, uint i2,
    float2 s0, float2 s1, float2 s2,
    float d0, float d1, float d2,
    float inv_w0, float inv_w1, float inv_w2,
    int vp_xmin, int vp_ymin, int vp_xmax, int vp_ymax,
    bool y_down, bool top_left, bool no_clip_depth, bool peel_prev,
    bool w_abs_mode, float w_valid_sign,
    uint depth_xor_mask, float y_sign, float neg_edge_eps, float span_eps,
    bool allow_large_enqueue)
{
  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  float signed_two_a = bsel(y_down, -two_a, two_a);
  bool culled = ((cull_mode == 1u) & (signed_two_a > 0.0f)) |
                ((cull_mode == 2u) & (signed_two_a < 0.0f));
  if ((abs(two_a) < kEpsDegen) | culled)
    return;

  float min_sx = clamp(min(s0.x, min(s1.x, s2.x)), -1.0e7f, 1.0e7f);
  float max_sx = clamp(max(s0.x, max(s1.x, s2.x)), -1.0e7f, 1.0e7f);
  float min_sy = clamp(min(s0.y, min(s1.y, s2.y)), -1.0e7f, 1.0e7f);
  float max_sy = clamp(max(s0.y, max(s1.y, s2.y)), -1.0e7f, 1.0e7f);
  int ixmin = max(vp_xmin, (int)floor(min_sx));
  int ixmax = min(vp_xmax, (int)ceil(max_sx));
  int iymin = max(vp_ymin, (int)floor(min_sy));
  int iymax = min(vp_ymax, (int)ceil(max_sy));
  if ((ixmin > ixmax) | (iymin > iymax))
    return;

  if (allow_large_enqueue && max_large_tiles > 0u)
  {
    uint bw = (uint)(ixmax - ixmin + 1);
    uint bh = (uint)(iymax - iymin + 1);
    if ((uint64_t)bw * (uint64_t)bh > 4096ULL)
    {
      uint tx0 = (uint)(ixmin - vp_xmin) >> 3u;
      uint tx1 = (uint)(ixmax - vp_xmin) >> 3u;
      uint ty0 = (uint)(iymin - vp_ymin) >> 3u;
      uint ty1 = (uint)(iymax - vp_ymin) >> 3u;
      uint n_tiles = (tx1 - tx0 + 1u) * (ty1 - ty0 + 1u);
      if (n_tiles <= max_large_tiles && large_tile_args[3] + n_tiles <= max_large_tiles)
      {
        uint base_slot;
        InterlockedAdd(large_tile_args[3], n_tiles, base_slot);
        if (base_slot + n_tiles <= max_large_tiles)
        {
          uint tmp_prev;
          InterlockedMax(large_tile_args[0], base_slot + n_tiles, tmp_prev);
          uint slot = base_slot;
          for (uint ty = ty0; ty <= ty1; ++ty)
          {
            for (uint tx = tx0; tx <= tx1; ++tx)
            {
              large_tile_queue[slot++] = uint2(tri, (ty << 16u) | tx);
            }
          }
          return;
        }
      }
    }
  }

  float inv_two_a = 1.0f / two_a;
  float du_dx = (s0.y - s2.y) * inv_two_a;
  float du_dy = -(s0.x - s2.x) * inv_two_a;
  float dv_dx = (s1.y - s0.y) * inv_two_a;
  float dv_dy = -(s1.x - s0.x) * inv_two_a;

  float qx0 = (float)ixmin;
  float qy0 = (float)iymin;
  float u_base = ((qx0 - s2.x) * (s0.y - s2.y) - (qy0 - s2.y) * (s0.x - s2.x)) * inv_two_a;
  float v_base = ((qx0 - s0.x) * (s1.y - s0.y) - (qy0 - s0.y) * (s1.x - s0.x)) * inv_two_a;
  uint64_t tri_low = (uint64_t)(tri + 1u);

  if (top_left)
  {
    float sgn = bsel(two_a > 0.0f, 1.0f, -1.0f);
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
      int span_xmin, span_xmax;
      compute_scanline_span(ixmin, ixmax, u_row, v_row, du_dx, dv_dx, span_eps, span_xmin, span_xmax);

      for (int pi = span_xmin; pi <= span_xmax; ++pi)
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
        if (!tl_ok)
          continue;

        float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
        float inv_w_p = b0 * inv_w0 + u_bary * inv_w1 + v_bary * inv_w2;
        float cq_test = bsel(w_abs_mode, abs(inv_w_p) - 1e-20f, inv_w_p * w_valid_sign);
        bool cq_ok = cq_test > 0.0f;
        if (!(cq_ok & isfinite(depth) & (no_clip_depth | ((depth >= min_depth) & (depth <= max_depth)))))
          continue;

        uint pix = row + (uint)pi;
        uint64_t key = ((uint64_t)(float_to_ordered_uint(depth) ^ depth_xor_mask) << 32) | tri_low;
        if (peel_prev)
        {
          uint64_t prev_key = prev_depth_id_buf[pix];
          if ((key <= prev_key) | (tri_low == (prev_key & 0xFFFFFFFFull)))
            continue;
        }
        if (key < depth_id_buf[pix])
          InterlockedMin(depth_id_buf[pix], key);
      }
    }
  }
  else
  {
    for (int pj = iymin; pj <= iymax; ++pj)
    {
      float dy = (float)(pj - iymin);
      float u_row = u_base + dy * du_dy;
      float v_row = v_base + dy * dv_dy;
      uint row = (uint)pj * resolution.x;
      int span_xmin, span_xmax;
      compute_scanline_span(ixmin, ixmax, u_row, v_row, du_dx, dv_dx, span_eps, span_xmin, span_xmax);

      for (int pi = span_xmin; pi <= span_xmax; ++pi)
      {
        float dx = (float)(pi - ixmin);
        float u_bary = u_row + dx * du_dx;
        float v_bary = v_row + dx * dv_dx;
        float b0 = 1.0f - u_bary - v_bary;
        if ((u_bary < neg_edge_eps) | (v_bary < neg_edge_eps) | (b0 < neg_edge_eps))
          continue;

        float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
        float inv_w_p = b0 * inv_w0 + u_bary * inv_w1 + v_bary * inv_w2;
        float cq_test = bsel(w_abs_mode, abs(inv_w_p) - 1e-20f, inv_w_p * w_valid_sign);
        bool cq_ok = cq_test > 0.0f;
        if (!(cq_ok & isfinite(depth) & (no_clip_depth | ((depth >= min_depth) & (depth <= max_depth)))))
          continue;

        uint pix = row + (uint)pi;
        uint64_t key = ((uint64_t)(float_to_ordered_uint(depth) ^ depth_xor_mask) << 32) | tri_low;
        if (peel_prev)
        {
          uint64_t prev_key = prev_depth_id_buf[pix];
          if ((key <= prev_key) | (tri_low == (prev_key & 0xFFFFFFFFull)))
            continue;
        }
        if (key < depth_id_buf[pix])
          InterlockedMin(depth_id_buf[pix], key);
      }
    }
  }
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
  bool use_proj_verts = (raster_flags & kRasterFlagUseProjVerts) != 0u;
  bool peel_prev = (raster_flags & kRasterFlagPeelPrevKey) != 0u;

  uint depth_xor_mask = depth_greater ? 0xFFFFFFFFu : 0u;
  float y_sign = bsel(y_down, -1.0f, 1.0f);
  float neg_edge_eps = -edge_epsilon;
  float span_eps = bsel(top_left, 0.0f, neg_edge_eps);
  float w_mul = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));
  float w_thr = bsel(is_mat_sign_w, 0.0f, max(0.0f, near_w_epsilon));
  bool w_abs_mode = is_mat_sign_w & (m11 == 0.0f);
  float w_valid_sign = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));

  int vp_xmin = (int)viewport.x;
  int vp_ymin = (int)viewport.y;
  int vp_xmax = vp_xmin + (int)viewport.z - 1;
  int vp_ymax = vp_ymin + (int)viewport.w - 1;

  for (uint tri = dtid.x; tri < num_triangles; tri = (kGridStride1D <= num_triangles - tri) ? (tri + kGridStride1D) : num_triangles)
  {
    uint i0 = indices[3 * tri + 0];
    uint i1 = indices[3 * tri + 1];
    uint i2 = indices[3 * tri + 2];
    if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
      continue;

    if (use_proj_verts)
    {
      float4 pv0 = proj_verts_v4[i0];
      float4 pv1 = proj_verts_v4[i1];
      float4 pv2 = proj_verts_v4[i2];
      if ((pv0.w != 0.0f) & (pv1.w != 0.0f) & (pv2.w != 0.0f))
      {
        emit_subtri_ray(
            tri, i0, i1, i2, pv0.xy, pv1.xy, pv2.xy, pv0.z, pv1.z, pv2.z,
            pv0.w, pv1.w, pv2.w,
            vp_xmin, vp_ymin, vp_xmax, vp_ymax,
            y_down, top_left, no_clip_depth, peel_prev, w_abs_mode, w_valid_sign,
            depth_xor_mask, y_sign, neg_edge_eps, span_eps,
            true);
        continue;
      }
      if (!clip_near)
        continue;
    }

    float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
    float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
    float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);
    float tw0 = bsel(w_abs_mode, abs(c0.w) - 1e-12f, c0.w * w_mul - w_thr);
    float tw1 = bsel(w_abs_mode, abs(c1.w) - 1e-12f, c1.w * w_mul - w_thr);
    float tw2 = bsel(w_abs_mode, abs(c2.w) - 1e-12f, c2.w * w_mul - w_thr);
    bool all_w_ok = (tw0 > 0.0f) & (tw1 > 0.0f) & (tw2 > 0.0f);

    if (!clip_near)
    {
      if (!all_w_ok)
        continue;
      float inv_w0 = 1.0f / c0.w;
      float inv_w1 = 1.0f / c1.w;
      float inv_w2 = 1.0f / c2.w;
      emit_subtri_ray(
          tri, i0, i1, i2,
          ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down),
          ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down),
          ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down),
          c0.z * inv_w0, c1.z * inv_w1, c2.z * inv_w2,
          inv_w0, inv_w1, inv_w2,
          vp_xmin, vp_ymin, vp_xmax, vp_ymax,
          y_down, top_left, no_clip_depth, peel_prev, w_abs_mode, w_valid_sign,
          depth_xor_mask, y_sign, neg_edge_eps, span_eps,
          false);
    }
    else
    {
      float d0_near = near_plane_dist(c0, raster_flags, m11, near_w_epsilon);
      float d1_near = near_plane_dist(c1, raster_flags, m11, near_w_epsilon);
      float d2_near = near_plane_dist(c2, raster_flags, m11, near_w_epsilon);
      if ((d0_near < 0.0f) & (d1_near < 0.0f) & (d2_near < 0.0f))
        continue;
      bool all_in = (d0_near >= 0.0f) & (d1_near >= 0.0f) & (d2_near >= 0.0f);
      if (all_in)
      {
        if (is_mat_sign_w & !all_w_ok)
          continue;
        float inv_w0 = 1.0f / c0.w;
        float inv_w1 = 1.0f / c1.w;
        float inv_w2 = 1.0f / c2.w;
        emit_subtri_ray(
            tri, i0, i1, i2,
            ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down),
            ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down),
            ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down),
            c0.z * inv_w0, c1.z * inv_w1, c2.z * inv_w2,
            inv_w0, inv_w1, inv_w2,
            vp_xmin, vp_ymin, vp_xmax, vp_ymax,
            y_down, top_left, no_clip_depth, peel_prev, w_abs_mode, w_valid_sign,
            depth_xor_mask, y_sign, neg_edge_eps, span_eps,
            false);
      }
      else
      {
        if (is_mat_sign_w & !all_w_ok)
          continue;
        [loop] for (uint sp = 0u; sp < 2u; ++sp)
        {
          float4 ca, cb, cc;
          float3 ba, bb, bc;
          uint3 tl_ids;
          bool sub_ok = clip_triangle_sub_branchless(
              c0, c1, c2, uint3(i0, i1, i2), d0_near, d1_near, d2_near, sp,
              ca, cb, cc, ba, bb, bc, tl_ids);
          if (!sub_ok)
            break;
          float inv_w0 = 1.0f / ca.w;
          float inv_w1 = 1.0f / cb.w;
          float inv_w2 = 1.0f / cc.w;
          emit_subtri_ray(
              tri, tl_ids.x, tl_ids.y, tl_ids.z,
              ndc_to_viewport_screen(ca.xy * inv_w0, viewport, sample_offset, y_down),
              ndc_to_viewport_screen(cb.xy * inv_w1, viewport, sample_offset, y_down),
              ndc_to_viewport_screen(cc.xy * inv_w2, viewport, sample_offset, y_down),
              ca.z * inv_w0, cb.z * inv_w1, cc.z * inv_w2,
              inv_w0, inv_w1, inv_w2,
              vp_xmin, vp_ymin, vp_xmax, vp_ymax,
              y_down, top_left, no_clip_depth, peel_prev, w_abs_mode, w_valid_sign,
              depth_xor_mask, y_sign, neg_edge_eps, span_eps,
              false);
        }
      }
    }
  }
}
