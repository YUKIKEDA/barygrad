// antialias_loss_fwd.hlsl — Fused lock-free gather AntialiasFwd + RGB MSE LossMse (depth_weight == 0)
// Eliminates intermediate d_aa buffer read/write traffic (~50 MB/iter at 1080p) and 1 full-screen dispatch.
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
groupshared float gs_loss[64];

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

  uint tris[2] = {tri_p, tri_q};
  [unroll] for (int t = 0; t < 2; ++t)
  {
    if (tris[t] == 0 || tris[t] > num_triangles)
      continue;
    uint ti = tris[t] - 1;
    uint v0 = indices[3 * ti + 0], v1 = indices[3 * ti + 1], v2 = indices[3 * ti + 2];
    if (v0 >= num_vertices || v1 >= num_vertices || v2 >= num_vertices)
      continue;
    float2 s0 = proj_verts[v0].scr;
    float2 s1 = proj_verts[v1].scr;
    float2 s2 = proj_verts[v2].scr;
    try_edge_candidate(s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(s2, s0, px, py, qx, qy, best, best_score);
  }
  return best;
}

float compute_pair_alpha(
    uint tri_lo, uint tri_hi,
    float lx, float ly, float hx, float hy,
    bool self_is_lo)
{
  EdgeInfo edge = find_silhouette_edge(lx, ly, hx, hy, tri_lo, tri_hi);
  if (!edge.valid)
    return 0.0f;
  float t = edge.f_p / (edge.f_p - edge.f_q);
  return self_is_lo ? max(0.0f, 0.5f - t) : max(0.0f, t - 0.5f);
}

[numthreads(8, 8, 1)]
void main(
    uint3 dtid : SV_DispatchThreadID,
    uint3 gtid : SV_GroupThreadID,
    uint3 gid : SV_GroupID,
    uint gi : SV_GroupIndex)
{
  // Cooperatively populate 10x10 tri_id tile (8x8 interior + 1-pixel halo)
  int base_x = (int)(gid.x * 8) - 1;
  int base_y = (int)(gid.y * 8) - 1;
  for (uint i = gi; i < 100u; i += 64u)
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

  float local_loss = 0.0f;
  uint px = dtid.x, py = dtid.y;
  if (px < resolution.x && py < resolution.y)
  {
    uint idx = py * resolution.x + px;
    uint base_p = idx * num_channels;
    float inv_n = 1.0f / (float)(resolution.x * resolution.y);

    uint sx = gtid.x + 1u;
    uint sy = gtid.y + 1u;
    uint tri_p = gs_tri[sy][sx];
    uint tri_r = (px + 1 < resolution.x) ? gs_tri[sy][sx + 1u] : tri_p;
    uint tri_l = (px > 0) ? gs_tri[sy][sx - 1u] : tri_p;
    uint tri_d = (py + 1 < resolution.y) ? gs_tri[sy + 1u][sx] : tri_p;
    uint tri_u = (py > 0) ? gs_tri[sy - 1u][sx] : tri_p;

    float alpha_r = 0.0f;
    float alpha_l = 0.0f;
    float alpha_d = 0.0f;
    float alpha_u = 0.0f;

    if (tri_p != tri_r || tri_p != tri_l || tri_p != tri_d || tri_p != tri_u)
    {
      float fpx = (float)px;
      float fpy = (float)py;
      if (tri_p != tri_r)
        alpha_r = compute_pair_alpha(tri_p, tri_r, fpx, fpy, fpx + 1.0f, fpy, true);
      if (tri_p != tri_l)
        alpha_l = compute_pair_alpha(tri_l, tri_p, fpx - 1.0f, fpy, fpx, fpy, false);
      if (tri_p != tri_d)
        alpha_d = compute_pair_alpha(tri_p, tri_d, fpx, fpy, fpx, fpy + 1.0f, true);
      if (tri_p != tri_u)
        alpha_u = compute_pair_alpha(tri_u, tri_p, fpx, fpy - 1.0f, fpx, fpy, false);
    }

    uint base_r = (idx + 1) * num_channels;
    uint base_l = (idx - 1) * num_channels;
    uint base_d = (idx + resolution.x) * num_channels;
    uint base_u = (idx - resolution.x) * num_channels;

    for (uint c = 0; c < num_channels; ++c)
    {
      float v_self = in_image[base_p + c];
      float aa_c = v_self;
      if (alpha_r > 0.0f)
        aa_c += alpha_r * (in_image[base_r + c] - v_self);
      if (alpha_l > 0.0f)
        aa_c += alpha_l * (in_image[base_l + c] - v_self);
      if (alpha_d > 0.0f)
        aa_c += alpha_d * (in_image[base_d + c] - v_self);
      if (alpha_u > 0.0f)
        aa_c += alpha_u * (in_image[base_u + c] - v_self);

      float diff = aa_c - target_image[base_p + c];
      local_loss += diff * diff * inv_n;
      dL_d_aa[base_p + c] = 2.0f * diff * inv_n;
    }
  }

  if (accumulate_loss == 0u)
    return;

  gs_loss[gi] = local_loss;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 32; stride > 0; stride >>= 1)
  {
    if (gi < stride)
      gs_loss[gi] += gs_loss[gi + stride];
    GroupMemoryBarrierWithGroupSync();
  }

  if (gi == 0 && gs_loss[0] != 0.0f)
    atomicAddFloat(loss_accum_u32, 0, gs_loss[0]);
}
