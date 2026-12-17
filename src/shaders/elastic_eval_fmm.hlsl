// elastic_eval_fmm.hlsl — Uniform 64-query-cluster Fast Multipole evaluation (rsqrt, pre-scaled LDS P2P, WaveActive AABB/L2P).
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
  uint use_components;
  uint self_queries;
  uint _pad;
};

StructuredBuffer<float> qry_pos : register(t0);
StructuredBuffer<uint> qry_perm : register(t1);
StructuredBuffer<float4> sorted_pos_eps : register(t2);
StructuredBuffer<float4> sorted_rhs : register(t3);
StructuredBuffer<uint> node_topo : register(t4);
StructuredBuffer<float4> node_data : register(t5);
RWStructuredBuffer<float> out_lhs : register(u0);
RWStructuredBuffer<uint2> node_comp : register(u1);
RWStructuredBuffer<uint2> sorted_qkeys : register(u2);

groupshared float3 gs_l0[64];
groupshared float3 gs_j0[64];
groupshared float3 gs_j1[64];
groupshared float3 gs_j2[64];
groupshared float3 gs_wmin[2];
groupshared float3 gs_wmax[2];
groupshared uint gs_wcomp_min[2];
groupshared uint gs_wcomp_max[2];
groupshared uint gs_m2l_q[64];
groupshared uint gs_m2p_q[16];
groupshared uint gs_m2p_comp[16];
groupshared float4 gs_leaf_pos[32]; // xyz = pos, w = eps^2
groupshared float4 gs_leaf_rhs[32]; // xyz = rhs, w = eps * inv_denom
groupshared uint gs_leaf_comp[32];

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
  float inv_d = rsqrt(dist2);
  float inv_d2 = inv_d * inv_d;
  float inv_d3 = inv_d * inv_d2;
  float inv_d5 = inv_d3 * inv_d2;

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
  float inv_d = rsqrt(dist2);
  float inv_d2 = inv_d * inv_d;
  float inv_d3 = inv_d * inv_d2;
  float inv_d5 = inv_d3 * inv_d2;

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
  uint lane_cnt = WaveGetLaneCount();

  for (uint cid = gid.x; cid < num_clusters; cid = (65535u <= num_clusters - cid) ? (cid + 65535u) : num_clusters)
  {
    uint k = cid * 64u + gtid.x;
    bool valid_q = (k < query_count);
    uint qi = valid_q ? qry_perm[query_offset + k] : 0u;
    float3 w = valid_q
                   ? float3(qry_pos[3u * qi + 0u], qry_pos[3u * qi + 1u], qry_pos[3u * qi + 2u])
                   : float3(0.0f, 0.0f, 0.0f);
    uint my_comp = (use_components != 0u && valid_q)
                       ? ((self_queries != 0u) ? asuint(sorted_rhs[query_offset + k].w) : sorted_qkeys[query_offset + k].y)
                       : 0u;

    float3 qmin = valid_q ? w : float3(kBigF, kBigF, kBigF);
    float3 qmax = valid_q ? w : float3(-kBigF, -kBigF, -kBigF);
    uint qc_lo = (use_components != 0u && valid_q) ? my_comp : 0xFFFFFFFFu;
    uint qc_hi = (use_components != 0u && valid_q) ? my_comp : 0u;

    float3 tmin, tmax;
    uint q_cmin = 0u, q_cmax = 0u;
    if (lane_cnt >= 64u)
    {
      tmin = WaveActiveMin(qmin);
      tmax = WaveActiveMax(qmax);
      if (use_components != 0u)
      {
        q_cmin = WaveActiveMin(qc_lo);
        q_cmax = WaveActiveMax(qc_hi);
      }
    }
    else if (lane_cnt == 32u)
    {
      float3 wmin = WaveActiveMin(qmin);
      float3 wmax = WaveActiveMax(qmax);
      uint wc_lo = (use_components != 0u) ? WaveActiveMin(qc_lo) : 0u;
      uint wc_hi = (use_components != 0u) ? WaveActiveMax(qc_hi) : 0u;
      if (WaveIsFirstLane())
      {
        uint wid = WaveReadLaneFirst(gtid.x) >> 5u;
        gs_wmin[wid] = wmin;
        gs_wmax[wid] = wmax;
        gs_wcomp_min[wid] = wc_lo;
        gs_wcomp_max[wid] = wc_hi;
      }
      GroupMemoryBarrierWithGroupSync();
      tmin = min(gs_wmin[0], gs_wmin[1]);
      tmax = max(gs_wmax[0], gs_wmax[1]);
      if (use_components != 0u)
      {
        q_cmin = min(gs_wcomp_min[0], gs_wcomp_min[1]);
        q_cmax = max(gs_wcomp_max[0], gs_wcomp_max[1]);
      }
    }
    else
    {
      gs_l0[gtid.x] = qmin;
      gs_j0[gtid.x] = qmax;
      gs_j1[gtid.x] = asfloat(uint3(qc_lo, qc_hi, 0u));
      GroupMemoryBarrierWithGroupSync();

      [unroll]
      for (uint s = 32u; s > 0u; s >>= 1u)
      {
        if (gtid.x < s)
        {
          gs_l0[gtid.x] = min(gs_l0[gtid.x], gs_l0[gtid.x + s]);
          gs_j0[gtid.x] = max(gs_j0[gtid.x], gs_j0[gtid.x + s]);
          uint3 a_c = asuint(gs_j1[gtid.x]);
          uint3 b_c = asuint(gs_j1[gtid.x + s]);
          gs_j1[gtid.x] = asfloat(uint3(min(a_c.x, b_c.x), max(a_c.y, b_c.y), 0u));
        }
        GroupMemoryBarrierWithGroupSync();
      }
      tmin = gs_l0[0];
      tmax = gs_j0[0];
      uint3 res_c = asuint(gs_j1[0]);
      if (use_components != 0u)
      {
        q_cmin = res_c.x;
        q_cmax = res_c.y;
      }
      GroupMemoryBarrierWithGroupSync();
    }

    float3 tc = 0.5f * (tmin + tmax);
    float tr = length(tmax - tc);

    float3 my_l0 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j0 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j1 = float3(0.0f, 0.0f, 0.0f);
    float3 my_j2 = float3(0.0f, 0.0f, 0.0f);
    float3 my_p2p = float3(0.0f, 0.0f, 0.0f);

    uint m2l_cnt = 0u;
    uint m2p_cnt = 0u;

    bool q_cluster_pure = (use_components == 0u) || (q_cmin == q_cmax);

    int u = 0;
    while (u >= 0)
    {
      uint uu = (uint)u;
      uint left_or_start = node_topo[4u * uu + 0u];
      uint right_or_cnt = node_topo[4u * uu + 1u];
      int skip = (int)node_topo[4u * uu + 3u];
      uint2 nc = (use_components != 0u) ? node_comp[uu] : uint2(0u, 0u);
      if (use_components != 0u && (q_cmax < nc.x || q_cmin > nc.y))
      {
        u = skip;
        continue;
      }
      bool node_pure = (use_components == 0u) || (nc.x == nc.y);

      if (uu >= internal_count)
      {
        if (gtid.x < right_or_cnt)
        {
          float4 pe = sorted_pos_eps[left_or_start + gtid.x];
          float4 rh = sorted_rhs[left_or_start + gtid.x];
          float eps = pe.w;
          gs_leaf_pos[gtid.x] = float4(pe.xyz, eps * eps);
          gs_leaf_rhs[gtid.x] = float4(rh.xyz, eps * inv_denom);
          gs_leaf_comp[gtid.x] = (use_components != 0u) ? asuint(rh.w) : 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (valid_q)
        {
          bool exact_all = (use_components == 0u) || (node_pure && q_cluster_pure && nc.x == q_cmin);
          for (uint i = 0u; i < right_or_cnt; ++i)
          {
            if (!exact_all && gs_leaf_comp[i] != my_comp)
              continue;
            float4 pe = gs_leaf_pos[i];
            float4 rh = gs_leaf_rhs[i];
            float3 r = w - pe.xyz;
            float e2 = pe.w;
            float nrm = rh.w;
            float3 rhs = rh.xyz;
            float r2e = dot(r, r) + e2;
            float ir = rsqrt(r2e);
            float ir3 = ir * (ir * ir);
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
        bool allow_m2l = node_pure && q_cluster_pure && (use_components == 0u || nc.x == q_cmin);

        if (allow_m2l && d_center2 > mac_sum * mac_sum)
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
          if (node_pure && min_d2 > sr * sr * inv_theta2)
          {
            if (gtid.x == 0u)
            {
              gs_m2p_q[m2p_cnt] = uu;
              gs_m2p_comp[m2p_cnt] = nc.x;
            }
            ++m2p_cnt;
            if (m2p_cnt == 16u)
            {
              GroupMemoryBarrierWithGroupSync();
              if (valid_q)
              {
                for (uint m = 0u; m < 16u; ++m)
                {
                  if (use_components == 0u || my_comp == gs_m2p_comp[m])
                    my_p2p += eval_m2p_node(w, 6u * gs_m2p_q[m]);
                }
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
        {
          if (use_components == 0u || my_comp == gs_m2p_comp[m])
            my_p2p += eval_m2p_node(w, 6u * gs_m2p_q[m]);
        }
      }
      GroupMemoryBarrierWithGroupSync();
    }

    float3 sum_l0, sum_j0, sum_j1, sum_j2;
    if (lane_cnt >= 64u)
    {
      sum_l0 = WaveActiveSum(my_l0);
      sum_j0 = WaveActiveSum(my_j0);
      sum_j1 = WaveActiveSum(my_j1);
      sum_j2 = WaveActiveSum(my_j2);
    }
    else if (lane_cnt == 32u)
    {
      float3 wl0 = WaveActiveSum(my_l0);
      float3 wj0 = WaveActiveSum(my_j0);
      float3 wj1 = WaveActiveSum(my_j1);
      float3 wj2 = WaveActiveSum(my_j2);
      if (WaveIsFirstLane())
      {
        uint wid = WaveReadLaneFirst(gtid.x) >> 5u;
        gs_l0[wid] = wl0;
        gs_j0[wid] = wj0;
        gs_j1[wid] = wj1;
        gs_j2[wid] = wj2;
      }
      GroupMemoryBarrierWithGroupSync();
      sum_l0 = gs_l0[0] + gs_l0[1];
      sum_j0 = gs_j0[0] + gs_j0[1];
      sum_j1 = gs_j1[0] + gs_j1[1];
      sum_j2 = gs_j2[0] + gs_j2[1];
    }
    else
    {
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
      sum_l0 = gs_l0[0];
      sum_j0 = gs_j0[0];
      sum_j1 = gs_j1[0];
      sum_j2 = gs_j2[0];
    }

    if (valid_q)
    {
      float3 dw = w - tc;
      float3 loc = sum_l0 + float3(dot(sum_j0, dw), dot(sum_j1, dw), dot(sum_j2, dw));
      float3 res_v = my_p2p + loc;
      out_lhs[3u * qi + 0u] = res_v.x;
      out_lhs[3u * qi + 1u] = res_v.y;
      out_lhs[3u * qi + 2u] = res_v.z;
    }
    GroupMemoryBarrierWithGroupSync();
  }
}
