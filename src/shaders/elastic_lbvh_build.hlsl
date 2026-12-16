// elastic_lbvh_build.hlsl — Karras cluster-LBVH binary radix tree + stackless skip links.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_sources;
  uint num_leaves; // >= 2
  uint mode;       // 0 = build internal/leaf topology, 1 = compute stackless skip_next links
  uint _pad;
};

StructuredBuffer<uint2> leaf_keys : register(t0);
RWStructuredBuffer<uint> node_topo : register(u0); // 4 uints per node: [0]=left/start, [1]=right/count, [2]=parent, [3]=skip_next

int clz64_u2(uint2 x)
{
  if (x.y != 0u)
    return 31 - (int)firstbithigh(x.y);
  if (x.x != 0u)
    return 63 - (int)firstbithigh(x.x);
  return 64;
}

int delta_leaf(int n_leaves, int i, int j)
{
  if (j < 0 || j >= n_leaves)
    return -1;
  uint2 ki = leaf_keys[(uint)i];
  uint2 kj = leaf_keys[(uint)j];
  uint2 xr = uint2(ki.x ^ kj.x, ki.y ^ kj.y);
  if (xr.x != 0u || xr.y != 0u)
    return clz64_u2(xr);
  uint ix = (uint)i ^ (uint)j;
  int clz32 = (ix != 0u) ? (31 - (int)firstbithigh(ix)) : 32;
  return 64 + clz32;
}

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint internal_count = num_leaves - 1u;

  if (mode == 0u)
  {
    int n_leaves = (int)num_leaves;
    for (uint idx = dtid.x; idx < num_leaves; idx = (kGridStride1D <= num_leaves - idx) ? (idx + kGridStride1D) : num_leaves)
    {
      uint leaf_u = internal_count + idx;
      uint start = idx * 32u;
      uint count = min(32u, num_sources - start);
      node_topo[4u * leaf_u + 0u] = start;
      node_topo[4u * leaf_u + 1u] = count;
      node_topo[4u * leaf_u + 3u] = 0xFFFFFFFFu;

      if (idx < internal_count)
      {
        int i = (int)idx;
        int d = (delta_leaf(n_leaves, i, i + 1) > delta_leaf(n_leaves, i, i - 1)) ? 1 : -1;
        int d_min = delta_leaf(n_leaves, i, i - d);
        int l_max = 2;
        while (delta_leaf(n_leaves, i, i + l_max * d) > d_min)
          l_max <<= 1;

        int l = 0;
        for (int step = l_max >> 1; step >= 1; step >>= 1)
        {
          if (delta_leaf(n_leaves, i, i + (l + step) * d) > d_min)
            l += step;
        }
        int j = i + l * d;
        int d_node = delta_leaf(n_leaves, i, j);

        int s = 0;
        int t = l;
        do
        {
          t = (t + 1) >> 1;
          if (delta_leaf(n_leaves, i, i + (s + t) * d) > d_node)
            s += t;
        } while (t > 1);

        int split = i + s * d + min(d, 0);
        uint left = (min(i, j) == split) ? (internal_count + (uint)split) : (uint)split;
        uint right = (max(i, j) == split + 1) ? (internal_count + (uint)(split + 1)) : (uint)(split + 1);

        node_topo[4u * idx + 0u] = left;
        node_topo[4u * idx + 1u] = right;
        node_topo[4u * idx + 3u] = 0xFFFFFFFFu;
        if (idx == 0u)
          node_topo[2u] = 0xFFFFFFFFu;
        node_topo[4u * left + 2u] = idx;
        node_topo[4u * right + 2u] = idx;
      }
    }
  }
  else
  {
    uint num_nodes = 2u * num_leaves - 1u;
    for (uint u = dtid.x; u < num_nodes; u = (kGridStride1D <= num_nodes - u) ? (u + kGridStride1D) : num_nodes)
    {
      int cur = (int)u;
      uint skip = 0xFFFFFFFFu;
      for (uint step = 0u; step < 128u; ++step)
      {
        if (cur <= 0)
          break;
        int p = (int)node_topo[4u * (uint)cur + 2u];
        if (p < 0)
          break;
        uint p_left = node_topo[4u * (uint)p + 0u];
        if (p_left == (uint)cur)
        {
          skip = node_topo[4u * (uint)p + 1u];
          break;
        }
        cur = p;
      }
      node_topo[4u * u + 3u] = skip;
    }
  }
}
