// rasterize_depth_id.hlsl — Pass 1 of 2-pass race-free rasterizer (Shader Model 6.6)
// Pure EdgeEpsilon ScreenBarycentric path with pre-projected vertex cache and scanline spans.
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

StructuredBuffer<float> positions : register(t0); // 3 * num_vertices
StructuredBuffer<uint> indices : register(t1);    // 3 * num_triangles
StructuredBuffer<float4> proj_verts_v4 : register(t2);
StructuredBuffer<uint64_t> prev_depth_id_buf : register(t4);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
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
  bool is_mat_sign_w = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
  bool is_neg_w = (raster_flags & kRasterFlagClipWNegative) != 0u;
  bool use_proj_verts = (raster_flags & kRasterFlagUseProjVerts) != 0u;
  bool peel_prev = (raster_flags & kRasterFlagPeelPrevKey) != 0u;

  uint depth_xor_mask = depth_greater ? 0xFFFFFFFFu : 0u;
  float neg_edge_eps = -edge_epsilon;
  float w_mul = is_mat_sign_w ? (-m11) : (is_neg_w ? -1.0f : 1.0f);
  float w_thr = is_mat_sign_w ? 0.0f : max(0.0f, near_w_epsilon);
  bool w_abs_mode = is_mat_sign_w & (m11 == 0.0f);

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

    float2 s0, s1, s2;
    float d0, d1, d2;
    if (use_proj_verts)
    {
      float4 pv0 = proj_verts_v4[i0];
      float4 pv1 = proj_verts_v4[i1];
      float4 pv2 = proj_verts_v4[i2];
      if ((pv0.w == 0.0f) | (pv1.w == 0.0f) | (pv2.w == 0.0f))
        continue;
      s0 = pv0.xy;
      s1 = pv1.xy;
      s2 = pv2.xy;
      d0 = pv0.z;
      d1 = pv1.z;
      d2 = pv2.z;
    }
    else
    {
      float4 c0 = mul(float4(load_pos(i0), 1.0f), model_view_proj);
      float4 c1 = mul(float4(load_pos(i1), 1.0f), model_view_proj);
      float4 c2 = mul(float4(load_pos(i2), 1.0f), model_view_proj);

      float tw0 = w_abs_mode ? (abs(c0.w) - 1e-12f) : (c0.w * w_mul - w_thr);
      float tw1 = w_abs_mode ? (abs(c1.w) - 1e-12f) : (c1.w * w_mul - w_thr);
      float tw2 = w_abs_mode ? (abs(c2.w) - 1e-12f) : (c2.w * w_mul - w_thr);
      if ((tw0 <= 0.0f) | (tw1 <= 0.0f) | (tw2 <= 0.0f))
        continue;

      float inv_w0 = 1.0f / c0.w;
      float inv_w1 = 1.0f / c1.w;
      float inv_w2 = 1.0f / c2.w;

      s0 = ndc_to_viewport_screen(c0.xy * inv_w0, viewport, sample_offset, y_down);
      s1 = ndc_to_viewport_screen(c1.xy * inv_w1, viewport, sample_offset, y_down);
      s2 = ndc_to_viewport_screen(c2.xy * inv_w2, viewport, sample_offset, y_down);
      d0 = c0.z * inv_w0;
      d1 = c1.z * inv_w1;
      d2 = c2.z * inv_w2;
    }

    float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
    float signed_two_a = y_down ? -two_a : two_a;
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
    float du_dx = (s0.y - s2.y) * inv_two_a;
    float du_dy = -(s0.x - s2.x) * inv_two_a;
    float dv_dx = (s1.y - s0.y) * inv_two_a;
    float dv_dy = -(s1.x - s0.x) * inv_two_a;

    float qx0 = (float)ixmin;
    float qy0 = (float)iymin;
    float u_base = ((qx0 - s2.x) * (s0.y - s2.y) - (qy0 - s2.y) * (s0.x - s2.x)) * inv_two_a;
    float v_base = ((qx0 - s0.x) * (s1.y - s0.y) - (qy0 - s0.y) * (s1.x - s0.x)) * inv_two_a;
    uint64_t tri_low = (uint64_t)(tri + 1u);

    for (int pj = iymin; pj <= iymax; ++pj)
    {
      float dy = (float)(pj - iymin);
      float u_row = u_base + dy * du_dy;
      float v_row = v_base + dy * dv_dy;
      uint row = (uint)pj * resolution.x;
      int span_xmin, span_xmax;
      compute_scanline_span(ixmin, ixmax, u_row, v_row, du_dx, dv_dx, neg_edge_eps, span_xmin, span_xmax);

      for (int pi = span_xmin; pi <= span_xmax; ++pi)
      {
        float dx = (float)(pi - ixmin);
        float u_bary = u_row + dx * du_dx;
        float v_bary = v_row + dx * dv_dx;
        float b0 = 1.0f - u_bary - v_bary;
        if ((u_bary < neg_edge_eps) | (v_bary < neg_edge_eps) | (b0 < neg_edge_eps))
          continue;

        float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
        bool depth_ok = no_clip_depth | ((depth >= min_depth) & (depth <= max_depth));
        if (!depth_ok)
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
        {
          InterlockedMin(depth_id_buf[pix], key);
        }
      }
    }
  }
}
