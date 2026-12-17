// antialias_loss_fwd.hlsl — Fused lock-free gather AntialiasFwd + RGB MSE LossMse (depth_weight == 0)
// Single-pass 10x10 tile load (background skips in_image reads), WaveActive uniform-tile skip, and wave loss reduction.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint2 resolution;
  uint num_channels;
  uint accumulate_loss; // 1 = accumulate scalar loss into loss_accum_u32[0], 0 = skip
  uint num_vertices;
  uint num_triangles;
  uint2 _pad;
};

StructuredBuffer<ProjectedVertex> proj_verts : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> in_image : register(t3);
StructuredBuffer<float> target_image : register(t4);

RWStructuredBuffer<float> dL_d_aa : register(u0);
RWStructuredBuffer<uint> loss_accum_u32 : register(u1);

groupshared uint gs_tri[10][10];
groupshared float3 gs_rgb[10][10];
groupshared float gs_th[8][9];
groupshared float gs_tv[9][8];
groupshared float gs_loss[16];
groupshared uint gs_tile_has_edge;
groupshared uint gs_wave_cnt;

struct EdgeInfo
{
  float f_p, f_q;
  int valid;
};

void try_edge_candidate(
    float2 sa, float2 sb,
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
    best.f_p = fp_raw * inv_len;
    best.f_q = fq_raw * inv_len;
    best.valid = 1;
    best_score = fm;
  }
}

EdgeInfo find_silhouette_edge(float px, float py, float qx, float qy, uint tri_p, uint tri_q)
{
  EdgeInfo best;
  best.f_p = 0.0f;
  best.f_q = 0.0f;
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
    p0 = indices[3 * ti + 0];
    p1 = indices[3 * ti + 1];
    p2 = indices[3 * ti + 2];
    if (p0 < num_vertices && p1 < num_vertices && p2 < num_vertices)
    {
      sp0 = proj_verts[p0].scr;
      sp1 = proj_verts[p1].scr;
      sp2 = proj_verts[p2].scr;
      try_edge_candidate(sp0, sp1, px, py, qx, qy, best, best_score);
      try_edge_candidate(sp1, sp2, px, py, qx, qy, best, best_score);
      try_edge_candidate(sp2, sp0, px, py, qx, qy, best, best_score);
      p_loaded = true;
    }
  }

  if (q_valid)
  {
    uint tj = tri_q - 1u;
    uint q0 = indices[3 * tj + 0];
    uint q1 = indices[3 * tj + 1];
    uint q2 = indices[3 * tj + 2];
    if (q0 < num_vertices && q1 < num_vertices && q2 < num_vertices)
    {
      if (!p_loaded)
      {
        float2 sq0 = proj_verts[q0].scr;
        float2 sq1 = proj_verts[q1].scr;
        float2 sq2 = proj_verts[q2].scr;
        try_edge_candidate(sq0, sq1, px, py, qx, qy, best, best_score);
        try_edge_candidate(sq1, sq2, px, py, qx, qy, best, best_score);
        try_edge_candidate(sq2, sq0, px, py, qx, qy, best, best_score);
      }
      else
      {
        float2 sq0 = (q0 == p0) ? sp0 : ((q0 == p1) ? sp1 : ((q0 == p2) ? sp2 : proj_verts[q0].scr));
        float2 sq1 = (q1 == p0) ? sp0 : ((q1 == p1) ? sp1 : ((q1 == p2) ? sp2 : proj_verts[q1].scr));
        float2 sq2 = (q2 == p0) ? sp0 : ((q2 == p1) ? sp1 : ((q2 == p2) ? sp2 : proj_verts[q2].scr));

        uint2 pe0 = uint2(min(p0, p1), max(p0, p1));
        uint2 pe1 = uint2(min(p1, p2), max(p1, p2));
        uint2 pe2 = uint2(min(p2, p0), max(p2, p0));

        uint2 qe0 = uint2(min(q0, q1), max(q0, q1));
        uint2 qe1 = uint2(min(q1, q2), max(q1, q2));
        uint2 qe2 = uint2(min(q2, q0), max(q2, q0));

        bool dup0 = all(qe0 == pe0) || all(qe0 == pe1) || all(qe0 == pe2);
        bool dup1 = all(qe1 == pe0) || all(qe1 == pe1) || all(qe1 == pe2);
        bool dup2 = all(qe2 == pe0) || all(qe2 == pe1) || all(qe2 == pe2);

        if (!dup0) try_edge_candidate(sq0, sq1, px, py, qx, qy, best, best_score);
        if (!dup1) try_edge_candidate(sq1, sq2, px, py, qx, qy, best, best_score);
        if (!dup2) try_edge_candidate(sq2, sq0, px, py, qx, qy, best, best_score);
      }
    }
  }

  return best;
}

float compute_pair_t(
    uint tri_lo, uint tri_hi,
    float lx, float ly, float hx, float hy)
{
  EdgeInfo edge = find_silhouette_edge(lx, ly, hx, hy, tri_lo, tri_hi);
  if (!edge.valid)
    return -1.0f;
  return edge.f_p / (edge.f_p - edge.f_q);
}

[numthreads(8, 8, 1)]
void main(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    uint gi : SV_GroupIndex)
{
  bool is_rgb = (num_channels == 3u);

  // 1. Single-pass 10x10 tile load (background tid_val == 0 skips in_image global read; Fast Path bg == 0.0f)
  if (gi == 0u)
  {
    gs_tile_has_edge = 0u;
    gs_wave_cnt = 0u;
  }
  int base_x = (int)(gid.x * 8) - 1;
  int base_y = (int)(gid.y * 8) - 1;
  for (uint i = gi; i < 100u; i += 64u)
  {
    uint lx = i % 10u;
    uint ly = i / 10u;
    int gx = base_x + (int)lx;
    int gy = base_y + (int)ly;
    uint tid_val = 0u;
    float3 rgb_val = float3(0.0f, 0.0f, 0.0f);
    if (gx >= 0 && gx < (int)resolution.x && gy >= 0 && gy < (int)resolution.y)
    {
      uint p_idx = (uint)gy * resolution.x + (uint)gx;
      tid_val = geometry_buffer[p_idx].tri_id;
      if (is_rgb && tid_val != 0u)
      {
        uint b3 = 3u * p_idx;
        rgb_val = float3(in_image[b3 + 0u], in_image[b3 + 1u], in_image[b3 + 2u]);
      }
    }
    gs_tri[ly][lx] = tid_val;
    if (is_rgb)
      gs_rgb[ly][lx] = rgb_val;
  }
  GroupMemoryBarrierWithGroupSync();

  uint px = dtid.x, py = dtid.y;
  bool in_bounds = (px < resolution.x && py < resolution.y);
  uint sx = gtid.x + 1u;
  uint sy = gtid.y + 1u;
  uint tri_p = gs_tri[sy][sx];
  bool has_diff = false;
  if (in_bounds)
  {
    uint tri_r = (px + 1u < resolution.x) ? gs_tri[sy][sx + 1u] : tri_p;
    uint tri_l = (px > 0u) ? gs_tri[sy][sx - 1u] : tri_p;
    uint tri_d = (py + 1u < resolution.y) ? gs_tri[sy + 1u][sx] : tri_p;
    uint tri_u = (py > 0u) ? gs_tri[sy - 1u][sx] : tri_p;
    has_diff = (tri_p != tri_r) || (tri_p != tri_l) || (tri_p != tri_d) || (tri_p != tri_u);
  }
  if (WaveActiveAnyTrue(has_diff) && WaveIsFirstLane())
    gs_tile_has_edge = 1u;
  GroupMemoryBarrierWithGroupSync();

  bool tile_has_edge = (gs_tile_has_edge != 0u);
  if (tile_has_edge)
  {
    // 2. Cooperatively evaluate all 72 horizontal & 72 vertical edge pairs once per pair
    for (uint h = gi; h < 72u; h += 64u)
    {
      uint ly = h / 9u; // 0..7
      uint lx = h % 9u; // 0..8
      int gx_lo = base_x + (int)lx;
      int gy = base_y + 1 + (int)ly;
      float t_val = -1.0f;
      if (gx_lo >= 0 && (gx_lo + 1) < (int)resolution.x && gy >= 0 && gy < (int)resolution.y)
      {
        uint t_lo = gs_tri[ly + 1u][lx];
        uint t_hi = gs_tri[ly + 1u][lx + 1u];
        bool color_same = is_rgb && all(gs_rgb[ly + 1u][lx] == gs_rgb[ly + 1u][lx + 1u]);
        if (t_lo != t_hi && !color_same)
        {
          float fy = (float)gy;
          float fx = (float)gx_lo;
          t_val = compute_pair_t(t_lo, t_hi, fx, fy, fx + 1.0f, fy);
        }
      }
      gs_th[ly][lx] = t_val;
    }

    for (uint v = gi; v < 72u; v += 64u)
    {
      uint ly = v / 8u; // 0..8
      uint lx = v % 8u; // 0..7
      int gx = base_x + 1 + (int)lx;
      int gy_lo = base_y + (int)ly;
      float t_val = -1.0f;
      if (gx >= 0 && gx < (int)resolution.x && gy_lo >= 0 && (gy_lo + 1) < (int)resolution.y)
      {
        uint t_lo = gs_tri[ly][lx + 1u];
        uint t_hi = gs_tri[ly + 1u][lx + 1u];
        bool color_same = is_rgb && all(gs_rgb[ly][lx + 1u] == gs_rgb[ly + 1u][lx + 1u]);
        if (t_lo != t_hi && !color_same)
        {
          float fx = (float)gx;
          float fy = (float)gy_lo;
          t_val = compute_pair_t(t_lo, t_hi, fx, fy, fx, fy + 1.0f);
        }
      }
      gs_tv[ly][lx] = t_val;
    }
    GroupMemoryBarrierWithGroupSync();
  }

  float local_loss = 0.0f;
  if (in_bounds)
  {
    uint idx = py * resolution.x + px;
    uint base_p = idx * num_channels;
    float inv_n = 1.0f / (float)(resolution.x * resolution.y);

    float alpha_r = 0.0f;
    float alpha_l = 0.0f;
    float alpha_d = 0.0f;
    float alpha_u = 0.0f;
    if (tile_has_edge)
    {
      float tr = gs_th[gtid.y][gtid.x + 1u];
      float tl = gs_th[gtid.y][gtid.x];
      float td = gs_tv[gtid.y + 1u][gtid.x];
      float tu = gs_tv[gtid.y][gtid.x];

      alpha_r = (tr >= 0.0f) ? max(0.0f, 0.5f - tr) : 0.0f;
      alpha_l = (tl >= 0.0f) ? max(0.0f, tl - 0.5f) : 0.0f;
      alpha_d = (td >= 0.0f) ? max(0.0f, 0.5f - td) : 0.0f;
      alpha_u = (tu >= 0.0f) ? max(0.0f, tu - 0.5f) : 0.0f;
    }

    if (is_rgb)
    {
      float3 v_self = gs_rgb[sy][sx];
      float3 aa_c = v_self;
      if (tile_has_edge)
      {
        if (alpha_r > 0.0f) aa_c += alpha_r * (gs_rgb[sy][sx + 1u] - v_self);
        if (alpha_l > 0.0f) aa_c += alpha_l * (gs_rgb[sy][sx - 1u] - v_self);
        if (alpha_d > 0.0f) aa_c += alpha_d * (gs_rgb[sy + 1u][sx] - v_self);
        if (alpha_u > 0.0f) aa_c += alpha_u * (gs_rgb[sy - 1u][sx] - v_self);
      }

      float3 tgt = float3(target_image[base_p + 0u], target_image[base_p + 1u], target_image[base_p + 2u]);
      float3 diff = aa_c - tgt;
      local_loss = dot(diff, diff) * inv_n;
      float3 g = (2.0f * inv_n) * diff;
      dL_d_aa[base_p + 0u] = g.x;
      dL_d_aa[base_p + 1u] = g.y;
      dL_d_aa[base_p + 2u] = g.z;
    }
    else
    {
      uint base_r = (idx + 1) * num_channels;
      uint base_l = (idx - 1) * num_channels;
      uint base_d = (idx + resolution.x) * num_channels;
      uint base_u = (idx - resolution.x) * num_channels;

      for (uint c = 0; c < num_channels; ++c)
      {
        float v_self = in_image[base_p + c];
        float aa_c = v_self;
        if (alpha_r > 0.0f) aa_c += alpha_r * (in_image[base_r + c] - v_self);
        if (alpha_l > 0.0f) aa_c += alpha_l * (in_image[base_l + c] - v_self);
        if (alpha_d > 0.0f) aa_c += alpha_d * (in_image[base_d + c] - v_self);
        if (alpha_u > 0.0f) aa_c += alpha_u * (in_image[base_u + c] - v_self);

        float diff = aa_c - target_image[base_p + c];
        local_loss += diff * diff * inv_n;
        dL_d_aa[base_p + c] = 2.0f * diff * inv_n;
      }
    }
  }

  if (accumulate_loss == 0u)
    return;

  float wsum = WaveActiveSum(local_loss);
  if (WaveGetLaneCount() >= 64u)
  {
    if (WaveIsFirstLane() && wsum != 0.0f)
      atomicAddFloat(loss_accum_u32, 0u, wsum);
    return;
  }

  if (WaveIsFirstLane() && wsum != 0.0f)
  {
    uint wslot;
    InterlockedAdd(gs_wave_cnt, 1u, wslot);
    gs_loss[wslot] = wsum;
  }
  GroupMemoryBarrierWithGroupSync();

  if (gi == 0u)
  {
    uint nw = gs_wave_cnt;
    float total = 0.0f;
    for (uint wi = 0u; wi < nw; ++wi)
      total += gs_loss[wi];
    if (total != 0.0f)
      atomicAddFloat(loss_accum_u32, 0u, total);
  }
}
