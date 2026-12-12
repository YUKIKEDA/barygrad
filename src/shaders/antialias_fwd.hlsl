// antialias_fwd.hlsl — Lock-free gather analytical silhouette antialiasing forward pass
// Each pixel gathers silhouette deltas from its 4 neighbors in canonical pair order,
// eliminating both the pre-copy of in_image -> out_aa and all global CAS float atomics.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  uint _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> in_image : register(t3);

RWStructuredBuffer<float> out_aa : register(u0);

float2 compute_screen_pos(uint vi)
{
  float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
  float4 clip = mul(float4(p, 1.0f), model_view_proj);
  if (clip.w <= 0.0f)
    return float2(-1e10f, -1e10f);
  return ndc_to_screen(clip.xy / clip.w, resolution);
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
    if (tris[t] == 0)
      continue;
    uint ti = tris[t] - 1;
    uint v0 = indices[3 * ti + 0], v1 = indices[3 * ti + 1], v2 = indices[3 * ti + 2];
    float2 s0 = compute_screen_pos(v0);
    float2 s1 = compute_screen_pos(v1);
    float2 s2 = compute_screen_pos(v2);
    try_edge_candidate(s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(s2, s0, px, py, qx, qy, best, best_score);
  }
  return best;
}

// Evaluates canonical pair (lo, hi) and accumulates only the contribution belonging to `self_base`.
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
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint px = dtid.x, py = dtid.y;
  if (px >= resolution.x || py >= resolution.y)
    return;

  uint idx = py * resolution.x + px;
  uint base_p = idx * num_channels;
  for (uint c = 0; c < num_channels; ++c)
    out_aa[base_p + c] = in_image[base_p + c];

  uint tri_p = geometry_buffer[idx].tri_id;
  float fpx = (float)px;
  float fpy = (float)py;

  if (px + 1 < resolution.x)
  {
    uint idx_r = idx + 1;
    gather_pair(base_p, idx_r * num_channels, tri_p, geometry_buffer[idx_r].tri_id, fpx, fpy, fpx + 1.0f, fpy, true);
  }
  if (px > 0)
  {
    uint idx_l = idx - 1;
    gather_pair(base_p, idx_l * num_channels, geometry_buffer[idx_l].tri_id, tri_p, fpx - 1.0f, fpy, fpx, fpy, false);
  }
  if (py + 1 < resolution.y)
  {
    uint idx_d = idx + resolution.x;
    gather_pair(base_p, idx_d * num_channels, tri_p, geometry_buffer[idx_d].tri_id, fpx, fpy, fpx, fpy + 1.0f, true);
  }
  if (py > 0)
  {
    uint idx_u = idx - resolution.x;
    gather_pair(base_p, idx_u * num_channels, geometry_buffer[idx_u].tri_id, tri_p, fpx, fpy - 1.0f, fpx, fpy, false);
  }
}
