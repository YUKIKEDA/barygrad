// elastic_eval_bh.hlsl — Stackless cluster-LBVH Barnes-Hut evaluation over Morton-ordered queries.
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

static const uint kGridStride1D = 65535u * 256u;

float3 eval_m2p(float3 w, uint nb)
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

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint internal_count = num_leaves - 1u;
  float inv_theta2 = inv_theta * inv_theta;

  for (uint k = dtid.x; k < query_count; k = (kGridStride1D <= query_count - k) ? (k + kGridStride1D) : query_count)
  {
    uint qi = qry_perm[query_offset + k];
    float3 w = float3(qry_pos[3u * qi + 0u], qry_pos[3u * qi + 1u], qry_pos[3u * qi + 2u]);
    uint qc = (use_components != 0u)
                  ? ((self_queries != 0u) ? asuint(sorted_rhs[query_offset + k].w) : sorted_qkeys[query_offset + k].y)
                  : 0u;
    float3 acc = float3(0.0f, 0.0f, 0.0f);

    int u = 0;
    while (u >= 0)
    {
      uint uu = (uint)u;
      uint left_or_start = node_topo[4u * uu + 0u];
      uint right_or_cnt = node_topo[4u * uu + 1u];
      int skip = (int)node_topo[4u * uu + 3u];
      uint2 nc = (use_components != 0u) ? node_comp[uu] : uint2(0u, 0u);
      if (use_components != 0u && (qc < nc.x || qc > nc.y))
      {
        u = skip;
        continue;
      }

      if (uu >= internal_count)
      {
        bool check_leaf_comp = (use_components != 0u) && (nc.x != nc.y);
        for (uint i = 0u; i < right_or_cnt; ++i)
        {
          float4 rhs4 = sorted_rhs[left_or_start + i];
          if (check_leaf_comp && asuint(rhs4.w) != qc)
            continue;
          float4 pe = sorted_pos_eps[left_or_start + i];
          float3 rhs = rhs4.xyz;
          float3 r = w - pe.xyz;
          float e2 = pe.w * pe.w;
          float r2e = dot(r, r) + e2;
          float ir = rsqrt(r2e);
          float ir3 = ir * (ir * ir);
          float nrm = pe.w * inv_denom;
          float ci = nrm * (a_minus_b * ir + half_a * e2 * ir3);
          float crr = nrm * b_val * ir3;
          acc += ci * rhs + (crr * dot(r, rhs)) * r;
        }
        u = skip;
      }
      else
      {
        bool node_pure = (use_components == 0u) || (nc.x == nc.y);
        uint nb = 6u * uu;
        float4 d0 = node_data[nb + 0u];
        float4 d1 = node_data[nb + 1u];
        float3 c = 0.5f * (d0.xyz + d1.xyz);
        float3 diff = w - c;
        float dist2 = dot(diff, diff);
        float rad = d1.w;
        if (node_pure && dist2 > rad * rad * inv_theta2)
        {
          acc += eval_m2p(w, nb);
          u = skip;
        }
        else
        {
          u = (int)left_or_start;
        }
      }
    }

    out_lhs[3u * qi + 0u] = acc.x;
    out_lhs[3u * qi + 1u] = acc.y;
    out_lhs[3u * qi + 2u] = acc.z;
  }
}
