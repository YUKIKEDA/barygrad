// elastic_filter_brute.hlsl — Tiled group-shared 3D regularized elastic Green's function filter (brute force).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_sources;
  uint query_offset;
  uint query_count;
  uint use_per_vertex_rad;
  float fixed_radius;
  float min_radius;
  float a_minus_b;
  float half_a;
  float b_val;
  float inv_denom;
  uint use_components;
  uint _pad;
};

StructuredBuffer<float> src_pos : register(t0);
StructuredBuffer<float> qry_pos : register(t1);
StructuredBuffer<float> in_rhs : register(t2);
StructuredBuffer<float> src_rad : register(t3);
StructuredBuffer<uint> src_comp : register(t4);
StructuredBuffer<uint> qry_comp : register(t5);
RWStructuredBuffer<float> out_lhs : register(u0);

groupshared float4 gs_pos_eps2[256];
groupshared float4 gs_rhs_norm[256];
groupshared uint gs_comp[256];

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint num_q_groups = (query_count + 255u) / 256u;
  uint num_s_tiles = (num_sources + 255u) / 256u;

  for (uint qg = gid.x; qg < num_q_groups; qg = (65535u <= num_q_groups - qg) ? (qg + 65535u) : num_q_groups)
  {
    uint local_q = qg * 256u + gtid.x;
    bool valid_q = (local_q < query_count);
    uint qi = query_offset + local_q;

    float3 w = float3(0.0f, 0.0f, 0.0f);
    uint q_comp = 0u;
    if (valid_q)
    {
      w = float3(qry_pos[3u * qi + 0u], qry_pos[3u * qi + 1u], qry_pos[3u * qi + 2u]);
      if (use_components != 0u)
        q_comp = qry_comp[qi];
    }

    float3 acc = float3(0.0f, 0.0f, 0.0f);

    for (uint st = 0u; st < num_s_tiles; ++st)
    {
      uint sj = st * 256u + gtid.x;
      bool valid_s = (sj < num_sources);
      float3 sp = float3(0.0f, 0.0f, 0.0f);
      float3 sr = float3(0.0f, 0.0f, 0.0f);
      float seps = 1.0f;
      if (valid_s)
      {
        sp = float3(src_pos[3u * sj + 0u], src_pos[3u * sj + 1u], src_pos[3u * sj + 2u]);
        sr = float3(in_rhs[3u * sj + 0u], in_rhs[3u * sj + 1u], in_rhs[3u * sj + 2u]);
        float raw_rad = (use_per_vertex_rad != 0u) ? src_rad[sj] : fixed_radius;
        seps = max(raw_rad, min_radius);
      }
      gs_pos_eps2[gtid.x] = float4(sp, seps * seps);
      gs_rhs_norm[gtid.x] = float4(sr, bsel(valid_s, seps * inv_denom, 0.0f));
      gs_comp[gtid.x] = (use_components != 0u && valid_s) ? src_comp[sj] : 0u;
      GroupMemoryBarrierWithGroupSync();

      uint tile_len = min(256u, num_sources - st * 256u);
      if (valid_q)
      {
        for (uint t = 0u; t < tile_len; ++t)
        {
          if (use_components != 0u && gs_comp[t] != q_comp)
            continue;
          float4 pe = gs_pos_eps2[t];
          float4 rn = gs_rhs_norm[t];
          float3 r = w - pe.xyz;
          float e2 = pe.w;
          float r2_eps = dot(r, r) + e2;
          float inv_r = 1.0f / sqrt(r2_eps);
          float inv_r3 = inv_r / r2_eps;
          float nrm = rn.w;
          float coeff_i = nrm * (a_minus_b * inv_r + half_a * e2 * inv_r3);
          float coeff_rr = nrm * b_val * inv_r3;
          acc += coeff_i * rn.xyz + (coeff_rr * dot(r, rn.xyz)) * r;
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }

    if (valid_q)
    {
      out_lhs[3u * qi + 0u] = acc.x;
      out_lhs[3u * qi + 1u] = acc.y;
      out_lhs[3u * qi + 2u] = acc.z;
    }
  }
}
