// elastic_eval_fmm.hlsl — Uniform 64-query-cluster Fast Multipole evaluation (M2L parallel batch + LDS P2P + L2P).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint query_offset;
  uint query_count;
  uint num_leaves;
  uint multipole_order;
  float inv_theta;
  float a_minus_b;
  float half_a;
  float b_val;
  float inv_denom;
  uint3 _pad;
};

StructuredBuffer<float> qry_pos : register(t0);
StructuredBuffer<uint> qry_perm : register(t1);
StructuredBuffer<float4> sorted_pos_eps : register(t2);
StructuredBuffer<float4> sorted_rhs : register(t3);
StructuredBuffer<uint> node_topo : register(t4);
StructuredBuffer<float4> node_data : register(t5);
RWStructuredBuffer<float> out_lhs : register(u0);

groupshared float3 gs_min[64];
groupshared float3 gs_max[64];
groupshared float3 gs_l0[64];
groupshared float3 gs_j0[64];
groupshared float3 gs_j1[64];
groupshared float3 gs_j2[64];
groupshared uint gs_m2l_q[64];
groupshared uint gs_m2p_q[16];
groupshared float4 gs_leaf_pos[32];
groupshared float4 gs_leaf_rhs[32];

static const float kBigF = 3.402823466e+38f;

float dist2_point_aabb(float3 p, float3 bmin, float3 bmax)
{
  float3 d = max(bmin - p, max(float3(0.0f, 0.0f, 0.0f), p - bmax));
  return dot(d, d);
}

float3 eval_m2p_node(float3 w, uint nb)
{
  float4 d0 = node_data[nb + 0u];
  float4 d1 = node_data[nb + 1u];
  float4 d2 = node_data[nb + 2u];
  float4 d3 = node_data[nb + 3u];
  float3 c = 0.5f * (d0.xyz + d1.xyz);
  float3 r = w - c;
  float dist2 = dot(r, r) + d0.w;
  float inv_d = 1.0f / sqrt(dist2);
  float inv_d3 = inv_d / dist2;
  float inv_d5 = inv_d3 / dist2;

  float3 q = d2.xyz;
  float3 h = d3.xyz;
  float rq = dot(r, q);
  float3 f = (a_minus_b * inv_d) * q + (half_a * inv_d3) * h + (b_val * inv_d3 * rq) * r;

  if (multipole_order >= 2u)
  {
    float4 d4 = node_data[nb + 4u];
    float4 d5 = node_data[nb + 5u];
    float3 mr0 = float3(d2.w, d4.x, d4.y);
    float3 mr1 = float3(d4.z, d3.w, d4.w);
    float3 mr2 = d5.xyz;
    float3 u = float3(dot(mr0, r), dot(mr1, r), dot(mr2, r));
    float3 v = mr0 * r.x + mr1 * r.y + mr2 * r.z;
    float tr = mr0.x + mr1.y + mr2.z;
    float ru = dot(r, u);
    f += (a_minus_b * inv_d3) * u + (3.0f * b_val * inv_d5 * ru) * r - (b_val * inv_d3) * (tr * r + v);
  }
  return inv_denom * f;
}

void eval_m2l_node(
    float3 tc,
    uint nb,
    inout float3 acc_l0,
    inout float3 acc_j0,
    inout float3 acc_j1,
    inout float3 acc_j2)
{
  float4 d0 = node_data[nb + 0u];
  float4 d1 = node_data[nb + 1u];
  float4 d2 = node_data[nb + 2u];
  float4 d3 = node_data[nb + 3u];
  float3 c = 0.5f * (d0.xyz + d1.xyz);
  float3 r = tc - c;
  float dist2 = dot(r, r) + d0.w;
  float inv_d = 1.0f / sqrt(dist2);
  float inv_d3 = inv_d / dist2;
  float inv_d5 = inv_d3 / dist2;

  float3 q = d2.xyz;
  float3 h = d3.xyz;
  float rq = dot(r, q);
  float3 f = (a_minus_b * inv_d) * q + (half_a * inv_d3) * h + (b_val * inv_d3 * rq) * r;

  if (multipole_order >= 2u)
  {
    float4 d4 = node_data[nb + 4u];
    float4 d5 = node_data[nb + 5u];
    float3 mr0 = float3(d2.w, d4.x, d4.y);
    float3 mr1 = float3(d4.z, d3.w, d4.w);
    float3 mr2 = d5.xyz;
    float3 u = float3(dot(mr0, r), dot(mr1, r), dot(mr2, r));
    float3 v = mr0 * r.x + mr1 * r.y + mr2 * r.z;
    float tr = mr0.x + mr1.y + mr2.z;
    float ru = dot(r, u);
    f += (a_minus_b * inv_d3) * u + (3.0f * b_val * inv_d5 * ru) * r - (b_val * inv_d3) * (tr * r + v);
  }

  acc_l0 += inv_denom * f;

  float ab_neg_d3 = -inv_denom * a_minus_b * inv_d3;
  float ha_neg3_d5 = -3.0f * inv_denom * half_a * inv_d5;
  float b_d3_n = inv_denom * b_val * inv_d3;
  float b_neg3_d5 = -3.0f * inv_denom * b_val * inv_d5 * rq;

  acc_j0 += (ab_neg_d3 * q.x + ha_neg3_d5 * h.x + b_neg3_d5 * r.x) * r + b_d3_n * r.x * q + float3(b_d3_n * rq, 0.0f, 0.0f);
  acc_j1 += (ab_neg_d3 * q.y + ha_neg3_d5 * h.y + b_neg3_d5 * r.y) * r + b_d3_n * r.y * q + float3(0.0f, b_d3_n * rq, 0.0f);
  acc_j2 += (ab_neg_d3 * q.z + ha_neg3_d5 * h.z + b_neg3_d5 * r.z) * r + b_d3_n * r.z * q + float3(0.0f, 0.0f, b_d3_n * rq);
}

[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint num_clusters = (query_count + 63u) / 64u;
  uint internal_count = num_leaves - 1u;
  float inv_theta2 = inv_theta * inv_theta;

  for (uint cid = gid.x; cid < num_clusters; cid = (65535u <= num_clusters - cid) ? (cid + 65535u) : num_clusters)
  {
    uint local_k = cid * 64u + gtid.x;
    bool valid_q = (local_k < query_count);
    uint qi = valid_q ? qry_perm[query_offset + local_k] : 0u;
    float3 w = valid_q
                   ? float3(qry_pos[3u * qi + 0u], qry_pos[3u * qi + 1u], qry_pos[3u * qi + 2u])
                   : float3(0.0f, 0.0f, 0.0f);

    gs_min[gtid.x] = valid_q ? w : float3(kBigF, kBigF, kBigF);
    gs_max[gtid.x] = valid_q ? w : float3(-kBigF, -kBigF, -kBigF);
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u)
    {
      if (gtid.x < s)
      {
        gs_min[gtid.x] = min(gs_min[gtid.x], gs_min[gtid.x + s]);
        gs_max[gtid.x] = max(gs_max[gtid.x], gs_max[gtid.x + s]);
      }
      GroupMemoryBarrierWithGroupSync();
    }

    float3 tmin = gs_min[0];
    float3 tmax = gs_max[0];
    float3 tc = 0.5f * (tmin + tmax);
    float tr = length(tmax - tc);

    float3 my_l0 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j0 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j1 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j2 = float3(0.0f, 0.0f, 0.0f);
    float3 my_p2p = float3(0.0f, 0.0f, 0.0f);

    uint m2l_cnt = 0u;
    uint m2p_cnt = 0u;

    int u = 0;
    while (u >= 0)
    {
      uint uu = (uint)u;
      uint left_or_start = node_topo[4u * uu + 0u];
      uint right_or_cnt = node_topo[4u * uu + 1u];
      int skip = (int)node_topo[4u * uu + 3u];

      if (uu >= internal_count)
      {
        if (gtid.x < right_or_cnt)
        {
          gs_leaf_pos[gtid.x] = sorted_pos_eps[left_or_start + gtid.x];
          gs_leaf_rhs[gtid.x] = sorted_rhs[left_or_start + gtid.x];
        }
        GroupMemoryBarrierWithGroupSync();

        if (valid_q)
        {
          for (uint i = 0u; i < right_or_cnt; ++i)
          {
            float4 pe = gs_leaf_pos[i];
            float3 rhs = gs_leaf_rhs[i].xyz;
            float3 r = w - pe.xyz;
            float e2 = pe.w * pe.w;
            float r2e = dot(r, r) + e2;
            float ir = 1.0f / sqrt(r2e);
            float ir3 = ir / r2e;
            float nrm = pe.w * inv_denom;
            float ci = nrm * (a_minus_b * ir + half_a * e2 * ir3);
            float crr = nrm * b_val * ir3;
            my_p2p += ci * rhs + (crr * dot(r, rhs)) * r;
          }
        }
        GroupMemoryBarrierWithGroupSync();
        u = skip;
      }
      else
      {
        uint nb = 6u * uu;
        float4 d0 = node_data[nb + 0u];
        float4 d1 = node_data[nb + 1u];
        float3 sc = 0.5f * (d0.xyz + d1.xyz);
        float sr = d1.w;
        float3 dvec = tc - sc;
        float d_center2 = dot(dvec, dvec);
        float mac_sum = (sr + 1.5f * tr) * inv_theta;

        if (d_center2 > mac_sum * mac_sum)
        {
          if (gtid.x == 0u)
            gs_m2l_q[m2l_cnt] = uu;
          ++m2l_cnt;
          if (m2l_cnt == 64u)
          {
            GroupMemoryBarrierWithGroupSync();
            eval_m2l_node(tc, 6u * gs_m2l_q[gtid.x], my_l0, my_j0, my_j1, my_j2);
            m2l_cnt = 0u;
            GroupMemoryBarrierWithGroupSync();
          }
          u = skip;
        }
        else
        {
          float min_d2 = dist2_point_aabb(sc, tmin, tmax);
          if (min_d2 > sr * sr * inv_theta2)
          {
            if (gtid.x == 0u)
              gs_m2p_q[m2p_cnt] = uu;
            ++m2p_cnt;
            if (m2p_cnt == 16u)
            {
              GroupMemoryBarrierWithGroupSync();
              if (valid_q)
              {
                for (uint m = 0u; m < 16u; ++m)
                  my_p2p += eval_m2p_node(w, 6u * gs_m2p_q[m]);
              }
              m2p_cnt = 0u;
              GroupMemoryBarrierWithGroupSync();
            }
            u = skip;
          }
          else
          {
            u = (int)left_or_start;
          }
        }
      }
    }

    if (m2l_cnt > 0u)
    {
      GroupMemoryBarrierWithGroupSync();
      if (gtid.x < m2l_cnt)
        eval_m2l_node(tc, 6u * gs_m2l_q[gtid.x], my_l0, my_j0, my_j1, my_j2);
      GroupMemoryBarrierWithGroupSync();
    }

    if (m2p_cnt > 0u)
    {
      GroupMemoryBarrierWithGroupSync();
      if (valid_q)
      {
        for (uint m = 0u; m < m2p_cnt; ++m)
          my_p2p += eval_m2p_node(w, 6u * gs_m2p_q[m]);
      }
      GroupMemoryBarrierWithGroupSync();
    }

    gs_l0[gtid.x] = my_l0;
    gs_j0[gtid.x] = my_j0;
    gs_j1[gtid.x] = my_j1;
    gs_j2[gtid.x] = my_j2;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s2 = 32u; s2 > 0u; s2 >>= 1u)
    {
      if (gtid.x < s2)
      {
        gs_l0[gtid.x] += gs_l0[gtid.x + s2];
        gs_j0[gtid.x] += gs_j0[gtid.x + s2];
        gs_j1[gtid.x] += gs_j1[gtid.x + s2];
        gs_j2[gtid.x] += gs_j2[gtid.x + s2];
      }
      GroupMemoryBarrierWithGroupSync();
    }

    if (valid_q)
    {
      float3 dw = w - tc;
      float3 loc = gs_l0[0] + float3(dot(gs_j0[0], dw), dot(gs_j1[0], dw), dot(gs_j2[0], dw));
      float3 res_v = my_p2p + loc;
      out_lhs[3u * qi + 0u] = res_v.x;
      out_lhs[3u * qi + 1u] = res_v.y;
      out_lhs[3u * qi + 2u] = res_v.z;
    }
    GroupMemoryBarrierWithGroupSync();
  }
}
