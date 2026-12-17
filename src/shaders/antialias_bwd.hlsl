// antialias_bwd.hlsl — Lock-free image-gradient gather + canonical position-gradient scatter
// Uses a 10x10 groupshared tri_id tile so interior pixels exit immediately with 1 LDS read.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint flags;
  uint num_vertices;
  uint num_triangles;
  uint raster_flags;
  uint w_offset_unused;
  uint4 viewport;
  float2 sample_offset;
  float2 _pad3;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> in_image : register(t3);
StructuredBuffer<float> dL_d_aa : register(t4);

RWStructuredBuffer<float> dL_d_image : register(u0);
RWStructuredBuffer<uint> dL_d_positions_u32 : register(u1);
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u2);

groupshared uint gs_tri[10][10];
groupshared uint gs_tile_has_edge;

float2 compute_screen_pos(uint vi)
{
  float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
  float4 clip = mul(float4(p, 1.0f), model_view_proj);
  if (!is_valid_clip_w(clip.w, raster_flags, model_view_proj[2][3]))
    return float2(-1e10f, -1e10f);
  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  return ndc_to_viewport_screen(clip.xy / clip.w, viewport, sample_offset, y_down);
}

struct EdgeInfo
{
  uint va, vb;
  float2 sa, sb;
  float f_p, f_q;
  float edge_len;
  int valid;
};

void try_edge_candidate(
    uint va, uint vb, float2 sa, float2 sb,
    float px, float py, float qx, float qy,
    inout EdgeInfo best, inout float best_score)
{
  float ex = sb.x - sa.x, ey = sb.y - sa.y;
  float len2 = ex * ex + ey * ey;
  if (len2 < kEpsSilhouette * kEpsSilhouette)
    return;

  float fp_raw = (px - sa.x) * ey - (py - sa.y) * ex;
  float fq_raw = (qx - sa.x) * ey - (qy - sa.y) * ex;
  if (fp_raw * fq_raw >= 0.0f)
    return;

  float inv_len = rsqrt(len2);
  float fm = 0.5f * abs(fp_raw + fq_raw) * inv_len;
  if (fm < best_score)
  {
    best.va = va;
    best.vb = vb;
    best.sa = sa;
    best.sb = sb;
    best.f_p = fp_raw * inv_len;
    best.f_q = fq_raw * inv_len;
    best.edge_len = len2 * inv_len;
    best.valid = 1;
    best_score = fm;
  }
}

EdgeInfo find_silhouette_edge(float px, float py, float qx, float qy, uint tri_p, uint tri_q)
{
  EdgeInfo best;
  best.va = 0u;
  best.vb = 0u;
  best.sa = float2(0.0f, 0.0f);
  best.sb = float2(0.0f, 0.0f);
  best.f_p = 0.0f;
  best.f_q = 0.0f;
  best.edge_len = 0.0f;
  best.valid = 0;
  float best_score = 1e30f;

  bool p_valid = (tri_p != 0u) && (tri_p <= num_triangles);
  bool q_valid = (tri_q != 0u) && (tri_q <= num_triangles);

  uint p0 = 0u, p1 = 0u, p2 = 0u;
  float2 sp0 = float2(0.0f, 0.0f), sp1 = float2(0.0f, 0.0f), sp2 = float2(0.0f, 0.0f);
  bool p_loaded = false;

  if (p_valid)
  {
    uint ti = tri_p - 1u;
    p0 = indices[3u * ti + 0u];
    p1 = indices[3u * ti + 1u];
    p2 = indices[3u * ti + 2u];
    if (p0 < num_vertices && p1 < num_vertices && p2 < num_vertices)
    {
      sp0 = compute_screen_pos(p0);
      sp1 = compute_screen_pos(p1);
      sp2 = compute_screen_pos(p2);
      try_edge_candidate(p0, p1, sp0, sp1, px, py, qx, qy, best, best_score);
      try_edge_candidate(p1, p2, sp1, sp2, px, py, qx, qy, best, best_score);
      try_edge_candidate(p2, p0, sp2, sp0, px, py, qx, qy, best, best_score);
      p_loaded = true;
    }
  }

  if (q_valid)
  {
    uint tj = tri_q - 1u;
    uint q0 = indices[3u * tj + 0u];
    uint q1 = indices[3u * tj + 1u];
    uint q2 = indices[3u * tj + 2u];
    if (q0 < num_vertices && q1 < num_vertices && q2 < num_vertices)
    {
      if (!p_loaded)
      {
        float2 sq0 = compute_screen_pos(q0);
        float2 sq1 = compute_screen_pos(q1);
        float2 sq2 = compute_screen_pos(q2);
        try_edge_candidate(q0, q1, sq0, sq1, px, py, qx, qy, best, best_score);
        try_edge_candidate(q1, q2, sq1, sq2, px, py, qx, qy, best, best_score);
        try_edge_candidate(q2, q0, sq2, sq0, px, py, qx, qy, best, best_score);
      }
      else
      {
        float2 sq0 = (q0 == p0) ? sp0 : ((q0 == p1) ? sp1 : ((q0 == p2) ? sp2 : compute_screen_pos(q0)));
        float2 sq1 = (q1 == p0) ? sp0 : ((q1 == p1) ? sp1 : ((q1 == p2) ? sp2 : compute_screen_pos(q1)));
        float2 sq2 = (q2 == p0) ? sp0 : ((q2 == p1) ? sp1 : ((q2 == p2) ? sp2 : compute_screen_pos(q2)));

        try_edge_candidate(q0, q1, sq0, sq1, px, py, qx, qy, best, best_score);
        try_edge_candidate(q1, q2, sq1, sq2, px, py, qx, qy, best, best_score);
        try_edge_candidate(q2, q0, sq2, sq0, px, py, qx, qy, best, best_score);
      }
    }
  }
  return best;
}

void process_pair_bwd(
    uint self_base, uint base_lo, uint base_hi,
    uint tri_lo, uint tri_hi,
    float lx, float ly, float hx, float hy,
    bool self_is_lo)
{
  if (tri_lo == tri_hi)
    return;

  EdgeInfo edge = find_silhouette_edge(lx, ly, hx, hy, tri_lo, tri_hi);
  if (!edge.valid)
    return;

  float s = edge.f_p - edge.f_q;
  float t = edge.f_p / s;
  float alpha_p = max(0.0f, 0.5f - t);
  float alpha_q = max(0.0f, t - 0.5f);

  float dL_d_alpha_p = 0.0f;
  float dL_d_alpha_q = 0.0f;

  for (uint c = 0; c < num_channels; ++c)
  {
    float dLp = dL_d_aa[base_lo + c];
    float dLq = dL_d_aa[base_hi + c];
    float delta = -alpha_p * dLp + alpha_q * dLq;
    dL_d_image[self_base + c] += self_is_lo ? delta : -delta;

    if (self_is_lo)
    {
      float vp = in_image[base_lo + c];
      float vq = in_image[base_hi + c];
      float diff = vq - vp;
      dL_d_alpha_p += diff * dLp;
      dL_d_alpha_q += -diff * dLq;
    }
  }

  if (!self_is_lo)
    return;

  float inv_s2 = 1.0f / (s * s);
  float dL_d_fp = 0.0f, dL_d_fq = 0.0f;
  if (alpha_p > 0.0f)
  {
    dL_d_fp += dL_d_alpha_p * edge.f_q * inv_s2;
    dL_d_fq += -dL_d_alpha_p * edge.f_p * inv_s2;
  }
  if (alpha_q > 0.0f)
  {
    dL_d_fp += -dL_d_alpha_q * edge.f_q * inv_s2;
    dL_d_fq += dL_d_alpha_q * edge.f_p * inv_s2;
  }
  if (abs(dL_d_fp) < 1e-20f && abs(dL_d_fq) < 1e-20f)
    return;

  float2 sa = edge.sa;
  float2 sb = edge.sb;
  float ex = sb.x - sa.x, ey = sb.y - sa.y;
  float inv_L = 1.0f / edge.edge_len;
  float inv_L2 = inv_L * inv_L;

  float dfp_dax = (ly - sb.y) * inv_L + edge.f_p * ex * inv_L2;
  float dfp_day = (sb.x - lx) * inv_L + edge.f_p * ey * inv_L2;
  float dfp_dbx = (sa.y - ly) * inv_L - edge.f_p * ex * inv_L2;
  float dfp_dby = (lx - sa.x) * inv_L - edge.f_p * ey * inv_L2;

  float dfq_dax = (hy - sb.y) * inv_L + edge.f_q * ex * inv_L2;
  float dfq_day = (sb.x - hx) * inv_L + edge.f_q * ey * inv_L2;
  float dfq_dbx = (sa.y - hy) * inv_L - edge.f_q * ex * inv_L2;
  float dfq_dby = (hx - sa.x) * inv_L - edge.f_q * ey * inv_L2;

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  float half_w = 0.5f * (float)viewport.z;
  float half_h = (y_down ? -0.5f : 0.5f) * (float)viewport.w;
  float dL_dsxa = dL_d_fp * dfp_dax + dL_d_fq * dfq_dax;
  float dL_dsya = dL_d_fp * dfp_day + dL_d_fq * dfq_day;
  float dL_dsxb = dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx;
  float dL_dsyb = dL_d_fp * dfp_dby + dL_d_fq * dfq_dby;

  [loop] for (int k = 0; k < 2; ++k)
  {
    uint vi = (k == 0) ? edge.va : edge.vb;
    if (vi >= num_vertices)
      continue;
    float3 p = float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
    float4 clip = mul(float4(p, 1.0f), model_view_proj);
    if (!is_valid_clip_w(clip.w, raster_flags, model_view_proj[2][3]))
      continue;
    float inv_cw = 1.0f / clip.w;
    float inv_cw2 = inv_cw * inv_cw;
    float sxk = (k == 0) ? dL_dsxa : dL_dsxb;
    float syk = (k == 0) ? dL_dsya : dL_dsyb;
    float4 dL_dclip = float4(
        sxk * half_w * inv_cw,
        syk * half_h * inv_cw,
        0.0f,
        sxk * half_w * (-clip.x * inv_cw2) + syk * half_h * (-clip.y * inv_cw2));
    float4 gm = mul(model_view_proj, dL_dclip);
    if ((flags & 1u) != 0u)
    {
      atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, vi, gm.xyz);
    }
    else
    {
      atomicAddFloat3(dL_d_positions_u32, vi, gm.xyz);
    }
  }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  int vx0 = (int)viewport.x;
  int vy0 = (int)viewport.y;
  int vx1 = vx0 + (int)viewport.z;
  int vy1 = vy0 + (int)viewport.w;
  int base_x = vx0 + (int)(gid.x * 8) - 1;
  int base_y = vy0 + (int)(gid.y * 8) - 1;
  uint flat_tid = gtid.y * 8u + gtid.x;
  if (flat_tid == 0u)
    gs_tile_has_edge = 0u;
  for (uint i = flat_tid; i < 100u; i += 64u)
  {
    uint lxi = i % 10u;
    uint lyi = i / 10u;
    int gx = base_x + (int)lxi;
    int gy = base_y + (int)lyi;
    uint tid_val = 0u;
    if (gx >= vx0 && gx < vx1 && gy >= vy0 && gy < vy1)
      tid_val = geometry_buffer[(uint)gy * resolution.x + (uint)gx].tri_id;
    gs_tri[lyi][lxi] = tid_val;
  }
  GroupMemoryBarrierWithGroupSync();

  uint lx = dtid.x, ly = dtid.y;
  bool in_bounds = (lx < viewport.z && ly < viewport.w);
  uint sx = gtid.x + 1u;
  uint sy = gtid.y + 1u;
  uint tri_p = gs_tri[sy][sx];
  uint tri_r = (in_bounds && (lx + 1u < viewport.z)) ? gs_tri[sy][sx + 1u] : tri_p;
  uint tri_l = (in_bounds && (lx > 0u)) ? gs_tri[sy][sx - 1u] : tri_p;
  uint tri_d = (in_bounds && (ly + 1u < viewport.w)) ? gs_tri[sy + 1u][sx] : tri_p;
  uint tri_u = (in_bounds && (ly > 0u)) ? gs_tri[sy - 1u][sx] : tri_p;
  bool has_diff = in_bounds && ((tri_p != tri_r) || (tri_p != tri_l) || (tri_p != tri_d) || (tri_p != tri_u));
  if (WaveActiveAnyTrue(has_diff) && WaveIsFirstLane())
    gs_tile_has_edge = 1u;
  GroupMemoryBarrierWithGroupSync();

  if (!in_bounds)
    return;

  uint px = viewport.x + lx;
  uint py = viewport.y + ly;
  uint idx = py * resolution.x + px;
  uint base_p = idx * num_channels;
  for (uint c = 0; c < num_channels; ++c)
    dL_d_image[base_p + c] = dL_d_aa[base_p + c];

  if (gs_tile_has_edge == 0u || !has_diff)
    return;

  float fpx = (float)px;
  float fpy = (float)py;

  [loop] for (uint dir = 0u; dir < 4u; ++dir)
  {
    uint tri_other = (dir == 0u) ? tri_r : ((dir == 1u) ? tri_l : ((dir == 2u) ? tri_d : tri_u));
    if (tri_p == tri_other)
      continue;
    bool self_is_lo = (dir == 0u || dir == 2u);
    uint idx_other = (dir == 0u) ? (idx + 1u) : ((dir == 1u) ? (idx - 1u) : ((dir == 2u) ? (idx + resolution.x) : (idx - resolution.x)));
    uint base_lo = self_is_lo ? base_p : (idx_other * num_channels);
    uint base_hi = self_is_lo ? (idx_other * num_channels) : base_p;
    uint tri_lo = self_is_lo ? tri_p : tri_other;
    uint tri_hi = self_is_lo ? tri_other : tri_p;
    float p_lx = (dir == 1u) ? (fpx - 1.0f) : fpx;
    float p_ly = (dir == 3u) ? (fpy - 1.0f) : fpy;
    float p_hx = (dir == 0u) ? (fpx + 1.0f) : fpx;
    float p_hy = (dir == 2u) ? (fpy + 1.0f) : fpy;
    process_pair_bwd(base_p, base_lo, base_hi, tri_lo, tri_hi, p_lx, p_ly, p_hx, p_hy, self_is_lo);
  }
}
