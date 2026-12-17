// antialias_interp_raster_bwd.hlsl — Fused AntialiasBwd + InterpolateBwd + RasterizeBwd (depth_weight == 0)
// Eliminates intermediate dL_d_image VRAM traffic (-50 MB/iter at 1080p), redundant geometry_buffer
// reads (-33 MB/iter), and 1 full-screen dispatch + barrier, reducing the entire optimization
// pipeline to the theoretical minimum of 3 full-screen passes.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint flags; // bit 0: direct float32 CAS output (bypass pos_accum_i64)
  uint num_vertices;
  uint num_triangles;
  uint2 _pad2;
};

StructuredBuffer<ProjectedVertex> proj_verts : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> in_image : register(t3);
StructuredBuffer<float> dL_d_aa : register(t4);
StructuredBuffer<float> vtx_attr : register(t5);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);
RWStructuredBuffer<int64_t> pos_accum_i64 : register(u1);

groupshared uint gs_tri[10][10];
groupshared float gs_th[8][9];
groupshared float gs_tv[9][8];
groupshared uint gs_active_pairs[144];
groupshared uint gs_num_active;
groupshared uint gs_tile_has_edge;

struct EdgeInfo
{
  uint va, vb;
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
  best.va = 0;
  best.vb = 0;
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
      sp0 = proj_verts[p0].scr;
      sp1 = proj_verts[p1].scr;
      sp2 = proj_verts[p2].scr;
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
        float2 sq0 = proj_verts[q0].scr;
        float2 sq1 = proj_verts[q1].scr;
        float2 sq2 = proj_verts[q2].scr;
        try_edge_candidate(q0, q1, sq0, sq1, px, py, qx, qy, best, best_score);
        try_edge_candidate(q1, q2, sq1, sq2, px, py, qx, qy, best, best_score);
        try_edge_candidate(q2, q0, sq2, sq0, px, py, qx, qy, best, best_score);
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

        if (!dup0) try_edge_candidate(q0, q1, sq0, sq1, px, py, qx, qy, best, best_score);
        if (!dup1) try_edge_candidate(q1, q2, sq1, sq2, px, py, qx, qy, best, best_score);
        if (!dup2) try_edge_candidate(q2, q0, sq2, sq0, px, py, qx, qy, best, best_score);
      }
    }
  }
  return best;
}

// Evaluates canonical silhouette pair (lo, hi) once per pair for cooperative tile cache
// and scatters analytical vertex gradients only for interior tile pairs (do_scatter == true).
float eval_and_scatter_pair_bwd(
    uint base_lo, uint base_hi,
    uint tri_lo, uint tri_hi,
    float lx, float ly, float hx, float hy,
    bool do_scatter)
{
  if (tri_lo == tri_hi)
    return -1.0f;

  EdgeInfo edge = find_silhouette_edge(lx, ly, hx, hy, tri_lo, tri_hi);
  if (!edge.valid)
    return -1.0f;

  float s = edge.f_p - edge.f_q;
  float t = edge.f_p / s;
  if (!do_scatter)
    return t;

  float alpha_p = max(0.0f, 0.5f - t);
  float alpha_q = max(0.0f, t - 0.5f);

  float dL_d_alpha_p = 0.0f;
  float dL_d_alpha_q = 0.0f;
  if (num_channels == 3u)
  {
    float3 img_lo = float3(in_image[base_lo + 0u], in_image[base_lo + 1u], in_image[base_lo + 2u]);
    float3 img_hi = float3(in_image[base_hi + 0u], in_image[base_hi + 1u], in_image[base_hi + 2u]);
    float3 aa_lo = float3(dL_d_aa[base_lo + 0u], dL_d_aa[base_lo + 1u], dL_d_aa[base_lo + 2u]);
    float3 aa_hi = float3(dL_d_aa[base_hi + 0u], dL_d_aa[base_hi + 1u], dL_d_aa[base_hi + 2u]);
    float3 diff3 = img_hi - img_lo;
    dL_d_alpha_p = dot(diff3, aa_lo);
    dL_d_alpha_q = -dot(diff3, aa_hi);
  }
  else
  {
    for (uint c = 0; c < num_channels; ++c)
    {
      float diff = in_image[base_hi + c] - in_image[base_lo + c];
      dL_d_alpha_p += diff * dL_d_aa[base_lo + c];
      dL_d_alpha_q += -diff * dL_d_aa[base_hi + c];
    }
  }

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
    return t;

  ProjectedVertex pa = proj_verts[edge.va];
  ProjectedVertex pb = proj_verts[edge.vb];
  float2 sa = pa.scr;
  float2 sb = pb.scr;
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

  float half_w = 0.5f * (float)resolution.x;
  float half_h = 0.5f * (float)resolution.y;
  float dL_dsxa = dL_d_fp * dfp_dax + dL_d_fq * dfq_dax;
  float dL_dsya = dL_d_fp * dfp_day + dL_d_fq * dfq_day;
  float dL_dsxb = dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx;
  float dL_dsyb = dL_d_fp * dfp_dby + dL_d_fq * dfq_dby;

  [loop] for (int k = 0; k < 2; ++k)
  {
    float4 clip_k = (k == 0) ? pa.clip : pb.clip;
    if (clip_k.w <= 0.0f)
      continue;
    uint vi = (k == 0) ? edge.va : edge.vb;
    float inv_cw = (k == 0) ? pa.inv_w : pb.inv_w;
    float inv_cw2 = inv_cw * inv_cw;
    float sxk = (k == 0) ? dL_dsxa : dL_dsxb;
    float syk = (k == 0) ? dL_dsya : dL_dsyb;
    float4 dL_dclip = float4(
        sxk * half_w * inv_cw,
        syk * half_h * inv_cw,
        0.0f,
        sxk * half_w * (-clip_k.x * inv_cw2) + syk * half_h * (-clip_k.y * inv_cw2));
    float3 gm = mul(model_view_proj, dL_dclip).xyz;
    if ((flags & 1u) != 0u)
      atomicAddFloat3(dL_d_positions_u32, vi, gm);
    else
      atomicAddGradFixed64_3(pos_accum_i64, dL_d_positions_u32, vi, gm);
  }
  return t;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  // 1. Populate 10x10 tri_id tile
  uint flat_tid = gtid.y * 8 + gtid.x;
  if (flat_tid == 0u)
  {
    gs_num_active = 0u;
    gs_tile_has_edge = 0u;
  }
  int base_x = (int)(gid.x * 8) - 1;
  int base_y = (int)(gid.y * 8) - 1;
  for (uint i = flat_tid; i < 100u; i += 64u)
  {
    uint lx = i % 10u;
    uint ly = i / 10u;
    int gx = base_x + (int)lx;
    int gy = base_y + (int)ly;
    uint tid_val = 0u;
    if (gx >= 0 && gx < (int)resolution.x && gy >= 0 && gy < (int)resolution.y)
      tid_val = geometry_buffer[(uint)gy * resolution.x + (uint)gx].tri_id;
    gs_tri[ly][lx] = tid_val;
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
    bool dense_pairs = (num_triangles >= resolution.x * resolution.y);
    uint eval_count = 144u;
    if (!dense_pairs)
    {
      // Sparse/medium edge regime: compact differing pairs to cut per-edge search overhead.
      for (uint p = flat_tid; p < 144u; p += 64u)
      {
        bool is_v = (p >= 72u);
        uint q = is_v ? (p - 72u) : p;
        uint ly = is_v ? (q / 8u) : (q / 9u);
        uint lx = is_v ? (q % 8u) : (q % 9u);
        int gx_lo = base_x + (is_v ? (1 + (int)lx) : (int)lx);
        int gy_lo = base_y + (is_v ? (int)ly : (1 + (int)ly));
        bool valid_pair = is_v
            ? (gx_lo >= 0 && gx_lo < (int)resolution.x && gy_lo >= 0 && (gy_lo + 1) < (int)resolution.y)
            : (gx_lo >= 0 && (gx_lo + 1) < (int)resolution.x && gy_lo >= 0 && gy_lo < (int)resolution.y);
        if (valid_pair)
        {
          uint t_lo = is_v ? gs_tri[ly][lx + 1u] : gs_tri[ly + 1u][lx];
          uint t_hi = gs_tri[ly + 1u][lx + 1u];
          if (t_lo != t_hi)
          {
            uint slot;
            InterlockedAdd(gs_num_active, 1u, slot);
            gs_active_pairs[slot] = p;
          }
        }
      }
      GroupMemoryBarrierWithGroupSync();

      eval_count = gs_num_active;
      if (eval_count > 0u)
      {
        for (uint p_init = flat_tid; p_init < 144u; p_init += 64u)
        {
          if (p_init < 72u)
            gs_th[p_init / 9u][p_init % 9u] = -1.0f;
          else
            gs_tv[(p_init - 72u) / 8u][(p_init - 72u) % 8u] = -1.0f;
        }
        GroupMemoryBarrierWithGroupSync();
      }
      else
      {
        tile_has_edge = false;
      }
    }

    if (eval_count > 0u)
    {
      for (uint k = flat_tid; k < eval_count; k += 64u)
      {
        uint p = dense_pairs ? k : gs_active_pairs[k];
        bool is_v = (p >= 72u);
        uint q = is_v ? (p - 72u) : p;
        uint ly = is_v ? (q / 8u) : (q / 9u);
        uint lx = is_v ? (q % 8u) : (q % 9u);
        uint t_lo = is_v ? gs_tri[ly][lx + 1u] : gs_tri[ly + 1u][lx];
        uint t_hi = gs_tri[ly + 1u][lx + 1u];
        int gx_lo = base_x + (is_v ? (1 + (int)lx) : (int)lx);
        int gy_lo = base_y + (is_v ? (int)ly : (1 + (int)ly));
        bool eval_it = (t_lo != t_hi);
        if (dense_pairs && eval_it)
        {
          eval_it = is_v
              ? (gx_lo >= 0 && gx_lo < (int)resolution.x && gy_lo >= 0 && (gy_lo + 1) < (int)resolution.y)
              : (gx_lo >= 0 && (gx_lo + 1) < (int)resolution.x && gy_lo >= 0 && gy_lo < (int)resolution.y);
        }
        float t_val = -1.0f;
        if (eval_it)
        {
          uint idx_lo = (uint)gy_lo * resolution.x + (uint)gx_lo;
          uint b_lo = idx_lo * num_channels;
          uint b_hi = (idx_lo + (is_v ? resolution.x : 1u)) * num_channels;
          float fx = (float)gx_lo;
          float fy = (float)gy_lo;
          bool do_scatter = is_v ? (ly >= 1u) : (lx >= 1u);
          t_val = eval_and_scatter_pair_bwd(
              b_lo, b_hi, t_lo, t_hi, fx, fy,
              is_v ? fx : (fx + 1.0f),
              is_v ? (fy + 1.0f) : fy,
              do_scatter);
        }
        if (dense_pairs || eval_it)
        {
          if (is_v)
            gs_tv[ly][lx] = t_val;
          else
            gs_th[ly][lx] = t_val;
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }
  }

  uint tri = 0xFFFFFFFFu;
  uint i0 = 0u, i1 = 0u, i2 = 0u;
  float3 dclip[3] = {
      float3(0.0f, 0.0f, 0.0f),
      float3(0.0f, 0.0f, 0.0f),
      float3(0.0f, 0.0f, 0.0f)};

  if (in_bounds && tri_p > 0u && tri_p <= num_triangles)
  {
    uint idx = py * resolution.x + px;
    uint base_p = idx * num_channels;

    float w_self = 1.0f;
    float w_r = 0.0f, w_l = 0.0f, w_d = 0.0f, w_u = 0.0f;
    if (tile_has_edge)
    {
      float tr = gs_th[gtid.y][gtid.x + 1u];
      float tl = gs_th[gtid.y][gtid.x];
      float td = gs_tv[gtid.y + 1u][gtid.x];
      float tu = gs_tv[gtid.y][gtid.x];

      if (tr >= 0.0f) { w_self -= max(0.0f, 0.5f - tr); w_r = max(0.0f, tr - 0.5f); }
      if (td >= 0.0f) { w_self -= max(0.0f, 0.5f - td); w_d = max(0.0f, td - 0.5f); }
      if (tl >= 0.0f) { w_self -= max(0.0f, tl - 0.5f); w_l = max(0.0f, 0.5f - tl); }
      if (tu >= 0.0f) { w_self -= max(0.0f, tu - 0.5f); w_u = max(0.0f, 0.5f - tu); }
    }

    uint base_r = (idx + 1u) * num_channels;
    uint base_l = (idx - 1u) * num_channels;
    uint base_d = (idx + resolution.x) * num_channels;
    uint base_u = (idx - resolution.x) * num_channels;

    uint tri_cand = tri_p - 1u;
    i0 = indices[3 * tri_cand + 0];
    i1 = indices[3 * tri_cand + 1];
    i2 = indices[3 * tri_cand + 2];
    if (i0 < num_vertices && i1 < num_vertices && i2 < num_vertices)
    {
      GeometryPixel gp = geometry_buffer[idx];
      ProjectedVertex p0 = proj_verts[i0];
      ProjectedVertex p1 = proj_verts[i1];
      ProjectedVertex p2 = proj_verts[i2];

      float inv_w0 = p0.inv_w;
      float inv_w1 = p1.inv_w;
      float inv_w2 = p2.inv_w;

      float u = gp.u;
      float v = gp.v;
      float b0 = 1.0f - u - v;

      float bw0 = b0 * inv_w0;
      float uw1 = u * inv_w1;
      float vw2 = v * inv_w2;
      float w_interp = 1.0f / (bw0 + uw1 + vw2);

      uint base0 = i0 * num_channels;
      uint base1 = i1 * num_channels;
      uint base2 = i2 * num_channels;

      float dL_d_inv_w = 0.0f;
      float dL_du = 0.0f;
      float dL_dv = 0.0f;

      if (num_channels == 3u)
      {
        float3 g3 = w_self * float3(dL_d_aa[base_p + 0u], dL_d_aa[base_p + 1u], dL_d_aa[base_p + 2u]);
        if (w_r != 0.0f) g3 += w_r * float3(dL_d_aa[base_r + 0u], dL_d_aa[base_r + 1u], dL_d_aa[base_r + 2u]);
        if (w_l != 0.0f) g3 += w_l * float3(dL_d_aa[base_l + 0u], dL_d_aa[base_l + 1u], dL_d_aa[base_l + 2u]);
        if (w_d != 0.0f) g3 += w_d * float3(dL_d_aa[base_d + 0u], dL_d_aa[base_d + 1u], dL_d_aa[base_d + 2u]);
        if (w_u != 0.0f) g3 += w_u * float3(dL_d_aa[base_u + 0u], dL_d_aa[base_u + 1u], dL_d_aa[base_u + 2u]);

        if (any(g3 != 0.0f))
        {
          float3 a0 = float3(vtx_attr[base0 + 0u], vtx_attr[base0 + 1u], vtx_attr[base0 + 2u]) * inv_w0;
          float3 a1 = float3(vtx_attr[base1 + 0u], vtx_attr[base1 + 1u], vtx_attr[base1 + 2u]) * inv_w1;
          float3 a2 = float3(vtx_attr[base2 + 0u], vtx_attr[base2 + 1u], vtx_attr[base2 + 2u]) * inv_w2;
          float3 n3 = b0 * a0 + u * a1 + v * a2;
          float3 val3 = n3 * w_interp;
          float3 dn3 = g3 * w_interp;
          dL_d_inv_w = -dot(g3, val3) * w_interp;
          dL_du = dot(dn3, a1 - a0);
          dL_dv = dot(dn3, a2 - a0);
        }
      }
      else
      {
        for (uint c = 0; c < num_channels; ++c)
        {
          float g_c = w_self * dL_d_aa[base_p + c];
          if (w_r != 0.0f)
            g_c += w_r * dL_d_aa[base_r + c];
          if (w_l != 0.0f)
            g_c += w_l * dL_d_aa[base_l + c];
          if (w_d != 0.0f)
            g_c += w_d * dL_d_aa[base_d + c];
          if (w_u != 0.0f)
            g_c += w_u * dL_d_aa[base_u + c];

          if (g_c == 0.0f)
            continue;

          float A0_iw0 = vtx_attr[base0 + c] * inv_w0;
          float A1_iw1 = vtx_attr[base1 + c] * inv_w1;
          float A2_iw2 = vtx_attr[base2 + c] * inv_w2;

          float N_c = b0 * A0_iw0 + u * A1_iw1 + v * A2_iw2;
          float A_c = N_c * w_interp;

          float dN = g_c * w_interp;
          dL_d_inv_w += -g_c * A_c * w_interp;
          dL_du += dN * (A1_iw1 - A0_iw0);
          dL_dv += dN * (A2_iw2 - A0_iw0);
        }
      }

      dL_du += dL_d_inv_w * (inv_w1 - inv_w0);
      dL_dv += dL_d_inv_w * (inv_w2 - inv_w0);
      if (dL_du != 0.0f || dL_dv != 0.0f)
      {
        float2 s0 = p0.scr;
        float2 s1 = p1.scr;
        float2 s2 = p2.scr;

        float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
        if (abs(two_a) >= kEpsDegen)
        {
          float inv_two_a = 1.0f / two_a;
          float qx = (float)px;
          float qy = (float)py;

          float dE20_dx[3] = {-(qy - s2.y), 0.0f, (qy - s0.y)};
          float dE20_dy[3] = {(qx - s2.x), 0.0f, (s0.x - qx)};
          float dE01_dx[3] = {(qy - s1.y), -(qy - s0.y), 0.0f};
          float dE01_dy[3] = {(s1.x - qx), (qx - s0.x), 0.0f};
          float d2A_dx[3] = {(s2.y - s1.y), (s0.y - s2.y), -(s0.y - s1.y)};
          float d2A_dy[3] = {-(s2.x - s1.x), (s2.x - s0.x), (s0.x - s1.x)};

          float half_w = 0.5f * (float)resolution.x;
          float half_h = 0.5f * (float)resolution.y;

          float4 clips[3] = {p0.clip, p1.clip, p2.clip};
          float inv_ws[3] = {inv_w0, inv_w1, inv_w2};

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

            dclip[k] = float3(
                dL_dsx * half_w * inv_cw,
                dL_dsy * half_h * inv_cw,
                dL_dsx * half_w * (-cx * inv_cw2) + dL_dsy * half_h * (-cy * inv_cw2));
          }
          tri = tri_cand;
        }
      }
    }
  }

  // Convergent 2x2 quad butterfly reduction before ballot peel / scatter
  uint lane_idx = WaveGetLaneIndex();
  bool x_odd = (lane_idx & 1u) != 0u;
  uint tri_x = QuadReadAcrossX(tri);
  float3 x_c0 = QuadReadAcrossX(dclip[0]);
  float3 x_c1 = QuadReadAcrossX(dclip[1]);
  float3 x_c2 = QuadReadAcrossX(dclip[2]);
  if (tri != 0xFFFFFFFFu && tri_x == tri)
  {
    if (!x_odd)
    {
      dclip[0] += x_c0;
      dclip[1] += x_c1;
      dclip[2] += x_c2;
    }
    else
    {
      tri = 0xFFFFFFFFu;
    }
  }

  bool y_odd = (lane_idx & 2u) != 0u;
  uint tri_y = QuadReadAcrossY(tri);
  float3 y_c0 = QuadReadAcrossY(dclip[0]);
  float3 y_c1 = QuadReadAcrossY(dclip[1]);
  float3 y_c2 = QuadReadAcrossY(dclip[2]);
  if (tri != 0xFFFFFFFFu && tri_y == tri)
  {
    if (!y_odd)
    {
      dclip[0] += y_c0;
      dclip[1] += y_c1;
      dclip[2] += y_c2;
    }
    else
    {
      tri = 0xFFFFFFFFu;
    }
  }

  bool pending = (tri != 0xFFFFFFFFu);
  bool do_emit = false;
  if (num_triangles * 4u >= resolution.x * resolution.y)
  {
    do_emit = pending;
  }
  else
  {
    uint lane = WaveGetLaneIndex();
    [loop] for (int stage = 0; stage < 2; ++stage)
    {
      uint4 pmask = WaveActiveBallot(pending);
      if ((pmask.x | pmask.y | pmask.z | pmask.w) == 0u)
        break;
      uint leader = ballot_first_bit(pmask);
      uint target_tri = WaveReadLaneAt(tri, leader);
      bool match = pending && (tri == target_tri);
      float3 c0_sum = WaveActiveSum(match ? dclip[0] : float3(0.0f, 0.0f, 0.0f));
      float3 c1_sum = WaveActiveSum(match ? dclip[1] : float3(0.0f, 0.0f, 0.0f));
      float3 c2_sum = WaveActiveSum(match ? dclip[2] : float3(0.0f, 0.0f, 0.0f));
      if (lane == leader)
      {
        dclip[0] = c0_sum;
        dclip[1] = c1_sum;
        dclip[2] = c2_sum;
        do_emit = true;
      }
      pending = pending && !match;
    }
    if (pending)
      do_emit = true;
  }

  if (do_emit)
  {
    float3 g0 = mul(model_view_proj, float4(dclip[0].x, dclip[0].y, 0.0f, dclip[0].z)).xyz;
    float3 g1 = mul(model_view_proj, float4(dclip[1].x, dclip[1].y, 0.0f, dclip[1].z)).xyz;
    float3 g2 = mul(model_view_proj, float4(dclip[2].x, dclip[2].y, 0.0f, dclip[2].z)).xyz;
    if ((flags & 1u) != 0u)
    {
      atomicAddFloat3(dL_d_positions_u32, i0, g0);
      atomicAddFloat3(dL_d_positions_u32, i1, g1);
      atomicAddFloat3(dL_d_positions_u32, i2, g2);
    }
    else
    {
      atomicAddGradFixed64_Tri3(pos_accum_i64, dL_d_positions_u32, i0, i1, i2, g0, g1, g2);
    }
  }
}
