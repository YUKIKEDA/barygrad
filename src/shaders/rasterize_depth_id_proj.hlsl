// rasterize_depth_id_proj.hlsl — Pass 1 rasterizer reading pre-projected ProjectedVertex cache
// Eliminates redundant per-triangle MVP multiplies, perspective divides, and ndc_to_screen conversions.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint cull_mode; // 0 = None, 1 = Back, 2 = Front
  float edge_epsilon;
  float min_depth;
  float max_depth;
  uint raster_flags;
  uint3 _pad;
};

StructuredBuffer<ProjectedVertex> proj_verts : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint64_t> prev_depth_id_buf : register(t4);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  bool peel_prev = (raster_flags & kRasterFlagPeelPrevKey) != 0u;
  for (uint tri = dtid.x; tri < num_triangles; tri = (kGridStride1D <= num_triangles - tri) ? (tri + kGridStride1D) : num_triangles)
  {
    uint i0 = indices[3 * tri + 0];
    uint i1 = indices[3 * tri + 1];
    uint i2 = indices[3 * tri + 2];
    if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
      continue;

    ProjectedVertex p0 = proj_verts[i0];
    ProjectedVertex p1 = proj_verts[i1];
    ProjectedVertex p2 = proj_verts[i2];
    if (p0.clip.w <= 0.0f || p1.clip.w <= 0.0f || p2.clip.w <= 0.0f)
      continue;

    float2 s0 = p0.scr;
    float2 s1 = p1.scr;
    float2 s2 = p2.scr;

    float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
    if (abs(two_a) < kEpsDegen)
      continue;
    if (cull_mode == 1 && two_a > 0.0f)
      continue;
    if (cull_mode == 2 && two_a < 0.0f)
      continue;

    int ixmin = max(0, (int)floor(min(s0.x, min(s1.x, s2.x))));
    int ixmax = min((int)resolution.x - 1, (int)ceil(max(s0.x, max(s1.x, s2.x))));
    int iymin = max(0, (int)floor(min(s0.y, min(s1.y, s2.y))));
    int iymax = min((int)resolution.y - 1, (int)ceil(max(s0.y, max(s1.y, s2.y))));
    if (ixmin > ixmax || iymin > iymax)
      continue;

    float inv_two_a = 1.0f / two_a;
    float d0 = p0.depth;
    float d1 = p1.depth;
    float d2 = p2.depth;

    float du_dx = (s0.y - s2.y) * inv_two_a;
    float du_dy = -(s0.x - s2.x) * inv_two_a;
    float dv_dx = (s1.y - s0.y) * inv_two_a;
    float dv_dy = -(s1.x - s0.x) * inv_two_a;

    float qx0 = (float)ixmin;
    float qy0 = (float)iymin;
    float u_base = ((qx0 - s2.x) * (s0.y - s2.y) - (qy0 - s2.y) * (s0.x - s2.x)) * inv_two_a;
    float v_base = ((qx0 - s0.x) * (s1.y - s0.y) - (qy0 - s0.y) * (s1.x - s0.x)) * inv_two_a;
    uint64_t tri_low = (uint64_t)(tri + 1);

    for (int pj = iymin; pj <= iymax; ++pj)
    {
      float dy = (float)(pj - iymin);
      float u_row = u_base + dy * du_dy;
      float v_row = v_base + dy * dv_dy;
      uint row = (uint)pj * resolution.x;
      int span_xmin, span_xmax;
      compute_scanline_span(ixmin, ixmax, u_row, v_row, du_dx, dv_dx, -edge_epsilon, span_xmin, span_xmax);

      for (int pi = span_xmin; pi <= span_xmax; ++pi)
      {
        float dx = (float)(pi - ixmin);
        float u_bary = u_row + dx * du_dx;
        float v_bary = v_row + dx * dv_dx;
        float b0 = 1.0f - u_bary - v_bary;
        if (u_bary < -edge_epsilon || v_bary < -edge_epsilon || b0 < -edge_epsilon)
          continue;

        float depth = b0 * d0 + u_bary * d1 + v_bary * d2;
        if (depth < min_depth || depth > max_depth)
          continue;

        uint pix = row + (uint)pi;
        uint64_t key = ((uint64_t)float_to_ordered_uint(depth) << 32) | tri_low;
        if (peel_prev)
        {
          uint64_t prev_key = prev_depth_id_buf[pix];
          if ((key <= prev_key) || (tri_low == (prev_key & 0xFFFFFFFFull)))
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
