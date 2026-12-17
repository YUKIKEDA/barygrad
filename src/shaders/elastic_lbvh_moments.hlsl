// elastic_lbvh_moments.hlsl — Bottom-up leaf + internal AABB & Order-1/Order-2 multipole aggregation.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_sources;
  uint num_leaves;
  uint multipole_order; // 1 or 2
  uint use_components;
};

StructuredBuffer<float4> sorted_pos_eps : register(t0);
StructuredBuffer<uint4> sorted_rhs : register(t1);
StructuredBuffer<uint> node_topo : register(t2);

globallycoherent RWStructuredBuffer<float4> node_data : register(u0); // 6 float4s per node
globallycoherent RWStructuredBuffer<uint> visit_flags : register(u1); // cleared to 0 before dispatch
globallycoherent RWStructuredBuffer<uint2> node_comp : register(u2);  // (comp_min, comp_max) per node

static const float kBigF = 3.402823466e+38f;
static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint internal_count = num_leaves - 1u;

  for (uint l = dtid.x; l < num_leaves; l = (kGridStride1D <= num_leaves - l) ? (l + kGridStride1D) : num_leaves)
  {
    uint leaf_u = internal_count + l;
    uint start = node_topo[4u * leaf_u + 0u];
    uint count = node_topo[4u * leaf_u + 1u];

    float3 bmin = float3(kBigF, kBigF, kBigF);
    float3 bmax = float3(-kBigF, -kBigF, -kBigF);
    float eps2_sum = 0.0f;
    float3 q = float3(0.0f, 0.0f, 0.0f);
    float3 h = float3(0.0f, 0.0f, 0.0f);
    uint cmin = 0xFFFFFFFFu;
    uint cmax = 0u;

    for (uint i = 0u; i < count; ++i)
    {
      float4 pe = sorted_pos_eps[start + i];
      uint4 rhs_u = sorted_rhs[start + i];
      float3 rhs = asfloat(rhs_u.xyz);
      if (use_components != 0u)
      {
        uint ci = rhs_u.w;
        cmin = min(cmin, ci);
        cmax = max(cmax, ci);
      }
      bmin = min(bmin, pe.xyz);
      bmax = max(bmax, pe.xyz);
      float e = pe.w;
      float e2 = e * e;
      float e3 = e2 * e;
      eps2_sum += e2;
      q += e * rhs;
      h += e3 * rhs;
    }

    float3 center = 0.5f * (bmin + bmax);
    float3 half_ext = bmax - center;
    float radius = length(half_ext);
    float mean_eps2 = eps2_sum / (float)max(count, 1u);

    float3 r0 = float3(0.0f, 0.0f, 0.0f);
    float3 r1 = float3(0.0f, 0.0f, 0.0f);
    float3 r2 = float3(0.0f, 0.0f, 0.0f);
    if (multipole_order >= 2u)
    {
      for (uint i = 0u; i < count; ++i)
      {
        float4 pe = sorted_pos_eps[start + i];
        float3 d = pe.xyz - center;
        float3 qi = pe.w * asfloat(sorted_rhs[start + i].xyz);
        r0 += qi.x * d;
        r1 += qi.y * d;
        r2 += qi.z * d;
      }
    }

    uint b_off = 6u * leaf_u;
    node_data[b_off + 0u] = float4(bmin, mean_eps2);
    node_data[b_off + 1u] = float4(bmax, radius);
    node_data[b_off + 2u] = float4(q, r0.x);
    node_data[b_off + 3u] = float4(h, r1.y);
    node_data[b_off + 4u] = float4(r0.y, r0.z, r1.x, r1.z);
    node_data[b_off + 5u] = float4(r2.x, r2.y, r2.z, asfloat(count));
    if (use_components != 0u)
      node_comp[leaf_u] = uint2(cmin, cmax);
    DeviceMemoryBarrier();

    int cur = (int)leaf_u;
    for (uint step = 0u; step < 128u; ++step)
    {
      int p = (int)node_topo[4u * (uint)cur + 2u];
      if (p < 0)
        break;

      uint prev;
      InterlockedAdd(visit_flags[(uint)p], 1u, prev);
      if (prev == 0u)
        break;
      DeviceMemoryBarrier();

      uint left = node_topo[4u * (uint)p + 0u];
      uint right = node_topo[4u * (uint)p + 1u];
      uint lb = 6u * left;
      uint rb = 6u * right;

      float4 l0 = node_data[lb + 0u];
      float4 l1 = node_data[lb + 1u];
      float4 l2 = node_data[lb + 2u];
      float4 l3 = node_data[lb + 3u];
      float4 l4 = node_data[lb + 4u];
      float4 l5 = node_data[lb + 5u];

      float4 rb0 = node_data[rb + 0u];
      float4 rb1 = node_data[rb + 1u];
      float4 rb2 = node_data[rb + 2u];
      float4 rb3 = node_data[rb + 3u];
      float4 rb4 = node_data[rb + 4u];
      float4 rb5 = node_data[rb + 5u];

      float3 pbmin = min(l0.xyz, rb0.xyz);
      float3 pbmax = max(l1.xyz, rb1.xyz);
      float3 pc = 0.5f * (pbmin + pbmax);
      float3 lc = 0.5f * (l0.xyz + l1.xyz);
      float3 rc = 0.5f * (rb0.xyz + rb1.xyz);
      float3 dl = lc - pc;
      float3 dr = rc - pc;
      float pr = min(length(pbmax - pc), max(length(dl) + l1.w, length(dr) + rb1.w));

      uint lcnt = asuint(l5.w);
      uint rcnt = asuint(rb5.w);
      uint pcnt = lcnt + rcnt;
      float p_eps2 = ((float)lcnt * l0.w + (float)rcnt * rb0.w) / (float)max(pcnt, 1u);

      float3 pq = l2.xyz + rb2.xyz;
      float3 ph = l3.xyz + rb3.xyz;
      float3 pr0 = float3(0.0f, 0.0f, 0.0f);
      float3 pr1 = float3(0.0f, 0.0f, 0.0f);
      float3 pr2 = float3(0.0f, 0.0f, 0.0f);
      if (multipole_order >= 2u)
      {
        pr0 = float3(l2.w, l4.x, l4.y) + float3(rb2.w, rb4.x, rb4.y) + l2.x * dl + rb2.x * dr;
        pr1 = float3(l4.z, l3.w, l4.w) + float3(rb4.z, rb3.w, rb4.w) + l2.y * dl + rb2.y * dr;
        pr2 = l5.xyz + rb5.xyz + l2.z * dl + rb2.z * dr;
      }

      uint pb = 6u * (uint)p;
      node_data[pb + 0u] = float4(pbmin, p_eps2);
      node_data[pb + 1u] = float4(pbmax, pr);
      node_data[pb + 2u] = float4(pq, pr0.x);
      node_data[pb + 3u] = float4(ph, pr1.y);
      node_data[pb + 4u] = float4(pr0.y, pr0.z, pr1.x, pr1.z);
      node_data[pb + 5u] = float4(pr2.x, pr2.y, pr2.z, asfloat(pcnt));
      if (use_components != 0u)
      {
        uint2 l_c = node_comp[left];
        uint2 r_c = node_comp[right];
        node_comp[p] = uint2(min(l_c.x, r_c.x), max(l_c.y, r_c.y));
      }
      DeviceMemoryBarrier();

      cur = p;
    }
  }
}
