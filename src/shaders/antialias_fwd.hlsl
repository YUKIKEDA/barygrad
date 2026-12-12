// antialias_fwd.hlsl — Analytical silhouette antialiasing forward pass (CAS float atomics, arbitrary channels)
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

// Output initialized to bit-cast copy of in_image before dispatch; silhouette deltas accumulated via CAS.
RWStructuredBuffer<uint> out_aa_u32 : register(u0);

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

  // Unnormalized sign test before sqrt/div rejects ~80% of non-straddling edges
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
    try_edge_candidate(v0, v1, s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(v1, v2, s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(v2, v0, s2, s0, px, py, qx, qy, best, best_score);
  }
  return best;
}

void process_pair(uint idx_p, uint idx_q, float fpx, float fpy, float fqx, float fqy)
{
  uint tri_p = geometry_buffer[idx_p].tri_id;
  uint tri_q = geometry_buffer[idx_q].tri_id;
  if (tri_p == tri_q)
    return;

  EdgeInfo edge = find_silhouette_edge(fpx, fpy, fqx, fqy, tri_p, tri_q);
  if (!edge.valid)
    return;

  float s = edge.f_p - edge.f_q;
  float t = edge.f_p / s;
  float alpha_p = max(0.0f, 0.5f - t);
  float alpha_q = max(0.0f, t - 0.5f);

  uint base_p = idx_p * num_channels;
  uint base_q = idx_q * num_channels;
  for (uint c = 0; c < num_channels; ++c)
  {
    float vp = in_image[base_p + c];
    float vq = in_image[base_q + c];
    float diff = vq - vp;
    if (diff == 0.0f)
      continue;
    if (alpha_p > 0.0f)
      atomicAddFloat(out_aa_u32, base_p + c, alpha_p * diff);
    if (alpha_q > 0.0f)
      atomicAddFloat(out_aa_u32, base_q + c, -alpha_q * diff);
  }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint px = dtid.x, py = dtid.y;
  if (px >= resolution.x || py >= resolution.y)
    return;

  uint idx_p = py * resolution.x + px;
  if (px + 1 < resolution.x)
    process_pair(idx_p, idx_p + 1, (float)px, (float)py, (float)(px + 1), (float)py);
  if (py + 1 < resolution.y)
    process_pair(idx_p, idx_p + resolution.x, (float)px, (float)py, (float)px, (float)(py + 1));
}
