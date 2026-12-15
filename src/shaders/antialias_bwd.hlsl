// antialias_bwd.hlsl — Lock-free image-gradient gather + canonical position-gradient scatter
// Uses a 10x10 groupshared tri_id tile so interior pixels exit immediately with 1 LDS read.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint flags_unused;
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

groupshared uint gs_tri[10][10];

float2 compute_screen_pos(uint vi)
{
  float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
  float4 clip = mul(float4(p, 1.0f), model_view_proj);
  if (abs(clip.w) <= 1e-12f)
    return float2(-1e10f, -1e10f);
  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  return ndc_to_viewport_screen(clip.xy / clip.w, viewport, sample_offset, y_down);
}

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

  uint tris[2] = {tri_p, tri_q};
  [unroll] for (int t = 0; t < 2; ++t)
  {
    if (tris[t] == 0 || tris[t] > num_triangles)
      continue;
    uint ti = tris[t] - 1;
    uint v0 = indices[3 * ti + 0], v1 = indices[3 * ti + 1], v2 = indices[3 * ti + 2];
    if (v0 >= num_vertices || v1 >= num_vertices || v2 >= num_vertices)
      continue;
    float2 s0 = compute_screen_pos(v0);
    float2 s1 = compute_screen_pos(v1);
    float2 s2 = compute_screen_pos(v2);
    try_edge_candidate(v0, v1, s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(v1, v2, s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(v2, v0, s2, s0, px, py, qx, qy, best, best_score);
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

  float2 sa = compute_screen_pos(edge.va);
  float2 sb = compute_screen_pos(edge.vb);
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
  uint vids[2] = {edge.va, edge.vb};
  float dL_dsx[2] = {dL_d_fp * dfp_dax + dL_d_fq * dfq_dax, dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx};
  float dL_dsy[2] = {dL_d_fp * dfp_day + dL_d_fq * dfq_day, dL_d_fp * dfp_dby + dL_d_fq * dfq_dby};

  [unroll] for (int k = 0; k < 2; ++k)
  {
    uint vi = vids[k];
    if (vi >= num_vertices)
      continue;
    float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
    float4 clip = mul(float4(p, 1.0f), model_view_proj);
    if (abs(clip.w) <= 1e-12f)
      continue;
    float inv_cw = 1.0f / clip.w;
    float inv_cw2 = inv_cw * inv_cw;
    float4 dL_dclip = float4(
        dL_dsx[k] * half_w * inv_cw,
        dL_dsy[k] * half_h * inv_cw,
        0.0f,
        dL_dsx[k] * half_w * (-clip.x * inv_cw2) + dL_dsy[k] * half_h * (-clip.y * inv_cw2));
    float4 gm = mul(model_view_proj, dL_dclip);
    atomicAddFloat(dL_d_positions_u32, 3 * vi + 0, gm.x);
    atomicAddFloat(dL_d_positions_u32, 3 * vi + 1, gm.y);
    atomicAddFloat(dL_d_positions_u32, 3 * vi + 2, gm.z);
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
  uint flat_tid = gtid.y * 8 + gtid.x;
  for (uint i = flat_tid; i < 100u; i += 64u)
  {
    uint lx = i % 10u;
    uint ly = i / 10u;
    int gx = base_x + (int)lx;
    int gy = base_y + (int)ly;
    uint tid_val = 0u;
    if (gx >= vx0 && gx < vx1 && gy >= vy0 && gy < vy1)
      tid_val = geometry_buffer[(uint)gy * resolution.x + (uint)gx].tri_id;
    gs_tri[ly][lx] = tid_val;
  }
  GroupMemoryBarrierWithGroupSync();

  uint lx = dtid.x, ly = dtid.y;
  if (lx >= viewport.z || ly >= viewport.w)
    return;
  uint px = viewport.x + lx;
  uint py = viewport.y + ly;

  uint idx = py * resolution.x + px;
  uint base_p = idx * num_channels;
  for (uint c = 0; c < num_channels; ++c)
    dL_d_image[base_p + c] = dL_d_aa[base_p + c];

  uint sx = gtid.x + 1u;
  uint sy = gtid.y + 1u;
  uint tri_p = gs_tri[sy][sx];
  uint tri_r = (lx + 1u < viewport.z) ? gs_tri[sy][sx + 1u] : tri_p;
  uint tri_l = (lx > 0u) ? gs_tri[sy][sx - 1u] : tri_p;
  uint tri_d = (ly + 1u < viewport.w) ? gs_tri[sy + 1u][sx] : tri_p;
  uint tri_u = (ly > 0u) ? gs_tri[sy - 1u][sx] : tri_p;

  if (tri_p == tri_r && tri_p == tri_l && tri_p == tri_d && tri_p == tri_u)
    return;

  float fpx = (float)px;
  float fpy = (float)py;

  if (tri_p != tri_r)
    process_pair_bwd(base_p, base_p, (idx + 1) * num_channels, tri_p, tri_r, fpx, fpy, fpx + 1.0f, fpy, true);
  if (tri_p != tri_l)
    process_pair_bwd(base_p, (idx - 1) * num_channels, base_p, tri_l, tri_p, fpx - 1.0f, fpy, fpx, fpy, false);
  if (tri_p != tri_d)
    process_pair_bwd(base_p, base_p, (idx + resolution.x) * num_channels, tri_p, tri_d, fpx, fpy, fpx, fpy + 1.0f, true);
  if (tri_p != tri_u)
    process_pair_bwd(base_p, (idx - resolution.x) * num_channels, base_p, tri_u, tri_p, fpx, fpy - 1.0f, fpx, fpy, false);
}
