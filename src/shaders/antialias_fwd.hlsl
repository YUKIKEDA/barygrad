// antialias_fwd.hlsl — Lock-free gather analytical silhouette antialiasing forward pass
// Uses a 10x10 groupshared tri_id tile (with 1-pixel halo) so neighbor checks hit LDS
// instead of re-reading geometry_buffer 5x from global/PCIe memory.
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

RWStructuredBuffer<float> out_aa : register(u0);

groupshared uint gs_tri[10][10];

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
    float2 s0 = compute_screen_pos(v0);
    float2 s1 = compute_screen_pos(v1);
    float2 s2 = compute_screen_pos(v2);
    try_edge_candidate(s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(s2, s0, px, py, qx, qy, best, best_score);
  }
  return best;
}

void gather_pair(
    uint self_base, uint other_base,
    uint tri_lo, uint tri_hi,
    float lx, float ly, float hx, float hy,
    bool self_is_lo)
{
  if (tri_lo == tri_hi)
    return;

  EdgeInfo edge = find_silhouette_edge(lx, ly, hx, hy, tri_lo, tri_hi);
  if (!edge.valid)
    return;

  float t = edge.f_p / (edge.f_p - edge.f_q);
  float alpha = self_is_lo ? max(0.0f, 0.5f - t) : max(0.0f, t - 0.5f);
  if (alpha <= 0.0f)
    return;

  for (uint c = 0; c < num_channels; ++c)
  {
    float v_self = in_image[self_base + c];
    float v_other = in_image[other_base + c];
    out_aa[self_base + c] += alpha * (v_other - v_self);
  }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  // Cooperatively populate 10x10 tri_id tile (8x8 interior + 1-pixel halo, clamped to viewport)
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
    out_aa[base_p + c] = in_image[base_p + c];

  uint sx = gtid.x + 1u;
  uint sy = gtid.y + 1u;
  uint tri_p = gs_tri[sy][sx];
  uint tri_r = (lx + 1u < viewport.z) ? gs_tri[sy][sx + 1u] : tri_p;
  uint tri_l = (lx > 0u) ? gs_tri[sy][sx - 1u] : tri_p;
  uint tri_d = (ly + 1u < viewport.w) ? gs_tri[sy + 1u][sx] : tri_p;
  uint tri_u = (ly > 0u) ? gs_tri[sy - 1u][sx] : tri_p;

  // Fast interior exit (~97% of pixels have identical tri_id across all 4 neighbors)
  if (tri_p == tri_r && tri_p == tri_l && tri_p == tri_d && tri_p == tri_u)
    return;

  float fpx = (float)px;
  float fpy = (float)py;

  if (tri_p != tri_r)
    gather_pair(base_p, (idx + 1) * num_channels, tri_p, tri_r, fpx, fpy, fpx + 1.0f, fpy, true);
  if (tri_p != tri_l)
    gather_pair(base_p, (idx - 1) * num_channels, tri_l, tri_p, fpx - 1.0f, fpy, fpx, fpy, false);
  if (tri_p != tri_d)
    gather_pair(base_p, (idx + resolution.x) * num_channels, tri_p, tri_d, fpx, fpy, fpx, fpy + 1.0f, true);
  if (tri_p != tri_u)
    gather_pair(base_p, (idx - resolution.x) * num_channels, tri_u, tri_p, fpx, fpy - 1.0f, fpx, fpy, false);
}
