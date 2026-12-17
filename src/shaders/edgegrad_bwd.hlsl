// edgegrad_bwd.hlsl — D3D12 compute kernel for AntialiasMode::EdgeGradPassthrough backward
// Silhouette boundary overhang & 2-triangle intersection analytical gradients.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 world_to_pix;
  uint2 resolution;
  uint num_channels;
  uint num_vertices;
  uint num_triangles;
  float sample_offset_x;
  float sample_offset_y;
  uint _pad0;
  uint4 viewport;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> in_image : register(t3);
StructuredBuffer<float> dL_d_aa : register(t4);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);

groupshared uint gs_tri[9][9];
groupshared uint gs_tile_has_edge;

struct EdgeGradTri
{
  uint3 vidx;
  float3 xyz0, xyz1, xyz2;
  float2 pix0, pix1, pix2;
  float3 pixz;
  float3 hw;
};

bool build_edgegrad_tri(uint tri_id_1based, out EdgeGradTri t)
{
  t.vidx = uint3(0u, 0u, 0u);
  t.xyz0 = float3(0.0f, 0.0f, 0.0f);
  t.xyz1 = float3(0.0f, 0.0f, 0.0f);
  t.xyz2 = float3(0.0f, 0.0f, 0.0f);
  t.pix0 = float2(0.0f, 0.0f);
  t.pix1 = float2(0.0f, 0.0f);
  t.pix2 = float2(0.0f, 0.0f);
  t.pixz = float3(0.0f, 0.0f, 0.0f);
  t.hw = float3(1.0f, 1.0f, 1.0f);

  if (tri_id_1based == 0u || tri_id_1based > num_triangles)
    return false;
  uint ti = tri_id_1based - 1u;
  uint v0 = indices[3u * ti + 0u];
  uint v1 = indices[3u * ti + 1u];
  uint v2 = indices[3u * ti + 2u];
  if (v0 >= num_vertices || v1 >= num_vertices || v2 >= num_vertices)
    return false;

  t.vidx = uint3(v0, v1, v2);
  t.xyz0 = float3(positions[3u * v0 + 0u], positions[3u * v0 + 1u], positions[3u * v0 + 2u]);
  t.xyz1 = float3(positions[3u * v1 + 0u], positions[3u * v1 + 1u], positions[3u * v1 + 2u]);
  t.xyz2 = float3(positions[3u * v2 + 0u], positions[3u * v2 + 1u], positions[3u * v2 + 2u]);

  float4 c0 = mul(float4(t.xyz0, 1.0f), world_to_pix);
  float4 c1 = mul(float4(t.xyz1, 1.0f), world_to_pix);
  float4 c2 = mul(float4(t.xyz2, 1.0f), world_to_pix);
  if (abs(c0.w) <= 1e-12f || !isfinite(c0.w) ||
      abs(c1.w) <= 1e-12f || !isfinite(c1.w) ||
      abs(c2.w) <= 1e-12f || !isfinite(c2.w))
    return false;

  float iw0 = 1.0f / c0.w;
  float iw1 = 1.0f / c1.w;
  float iw2 = 1.0f / c2.w;
  t.pix0 = c0.xy * iw0;
  t.pix1 = c1.xy * iw1;
  t.pix2 = c2.xy * iw2;
  t.pixz = float3(c0.z * iw0, c1.z * iw1, c2.z * iw2);
  t.hw = float3(c0.w, c1.w, c2.w);
  return true;
}

bool tri_barycentric_pix(EdgeGradTri t, float2 pix, out float3 out_b)
{
  out_b = float3(0.0f, 0.0f, 0.0f);
  float two_a = (t.pix1.x - t.pix0.x) * (t.pix2.y - t.pix0.y) -
                (t.pix1.y - t.pix0.y) * (t.pix2.x - t.pix0.x);
  if (abs(two_a) <= 1e-20f)
    return false;
  float inv = 1.0f / two_a;
  out_b.x = ((t.pix1.x - pix.x) * (t.pix2.y - pix.y) - (t.pix1.y - pix.y) * (t.pix2.x - pix.x)) * inv;
  out_b.y = ((t.pix2.x - pix.x) * (t.pix0.y - pix.y) - (t.pix2.y - pix.y) * (t.pix0.x - pix.x)) * inv;
  out_b.z = ((t.pix0.x - pix.x) * (t.pix1.y - pix.y) - (t.pix0.y - pix.y) * (t.pix1.x - pix.x)) * inv;
  return isfinite(out_b.x) && isfinite(out_b.y) && isfinite(out_b.z);
}

bool tri_is_inside(EdgeGradTri t, float2 pix)
{
  float3 b;
  if (!tri_barycentric_pix(t, pix, b))
    return false;
  return b.x >= 0.0f && b.y >= 0.0f && b.z >= 0.0f;
}

bool tri_barycentric_world(EdgeGradTri t, float2 pix, out float3 out_bw)
{
  out_bw = float3(0.0f, 0.0f, 0.0f);
  float3 b;
  if (!tri_barycentric_pix(t, pix, b))
    return false;
  float q0 = b.x / t.hw.x;
  float q1 = b.y / t.hw.y;
  float q2 = b.z / t.hw.z;
  float sum = q0 + q1 + q2;
  if (!isfinite(sum) || abs(sum) <= 1e-20f)
    return false;
  float inv_sum = 1.0f / sum;
  out_bw = float3(q0 * inv_sum, q1 * inv_sum, q2 * inv_sum);
  return isfinite(out_bw.x) && isfinite(out_bw.y) && isfinite(out_bw.z);
}

float3 tri_world_pos(EdgeGradTri t, float3 b)
{
  return b.x * t.xyz0 + b.y * t.xyz1 + b.z * t.xyz2;
}

bool tri_unormal_pix(EdgeGradTri t, out float3 out_n)
{
  out_n = float3(0.0f, 0.0f, 0.0f);
  float3 p0 = float3(t.pix0, t.pixz.x);
  float3 p1 = float3(t.pix1, t.pixz.y);
  float3 p2 = float3(t.pix2, t.pixz.z);
  float3 c = cross(p1 - p0, p2 - p0);
  float len = sqrt(dot(c, c));
  if (len <= 1e-12f || !isfinite(len))
    return false;
  out_n = c / len;
  return true;
}

bool w2p_jacobian_transpose_mul(float3 xyz, float3 g_pix, out float3 out_g_world)
{
  out_g_world = float3(0.0f, 0.0f, 0.0f);
  float4 c = mul(float4(xyz, 1.0f), world_to_pix);
  if (abs(c.w) <= 1e-12f || !isfinite(c.w))
    return false;
  float inv_w = 1.0f / c.w;
  float3 q = c.xyz * inv_w;
  float4 g_clip = float4(
      g_pix.x * inv_w,
      g_pix.y * inv_w,
      g_pix.z * inv_w,
      -(q.x * g_pix.x + q.y * g_pix.y + q.z * g_pix.z) * inv_w);
  float4 gw = mul(world_to_pix, g_clip);
  out_g_world = gw.xyz;
  return true;
}

void scatter_tri_world_grad(EdgeGradTri tri, float3 b, float3 g_world)
{
  [loop] for (uint k = 0u; k < 9u; ++k)
  {
    uint vi = (k < 3u) ? tri.vidx.x : ((k < 6u) ? tri.vidx.y : tri.vidx.z);
    float bw = (k < 3u) ? b.x : ((k < 6u) ? b.y : b.z);
    uint comp = k % 3u;
    float gw = (comp == 0u) ? g_world.x : ((comp == 1u) ? g_world.y : g_world.z);
    atomicAddFloat(dL_d_positions_u32, 3u * vi + comp, bw * gw);
  }
}

void scatter_overhang_grad(EdgeGradTri tri, float2 pix_center, float3 g_pix)
{
  float3 b;
  if (!tri_barycentric_world(tri, pix_center, b))
    return;
  float3 xyz = tri_world_pos(tri, b);
  float3 g_world;
  if (!w2p_jacobian_transpose_mul(xyz, g_pix, g_world))
    return;
  scatter_tri_world_grad(tri, b, g_world);
}

void scatter_intersection_grad(
    EdgeGradTri tri0,
    EdgeGradTri tri1,
    float2 pix0,
    float2 pix1,
    int axis,
    float dldpa)
{
  float3 n0, n1;
  if (!tri_unormal_pix(tri0, n0) || !tri_unormal_pix(tri1, n1))
    return;

  float n0a = (axis == 0) ? n0.x : n0.y;
  float n1a = (axis == 0) ? n1.x : n1.y;
  float denom = n0a * n1.z - n0.z * n1a;
  float norm0 = sqrt(n0a * n0a + n0.z * n0.z);
  float norm1 = sqrt(n1a * n1a + n1.z * n1.z);
  float scale = norm0 * norm1;
  if (!isfinite(denom) || scale == 0.0f || abs(denom) <= 1e-6f * scale)
    return;

  float3 b0, b1;
  if (!tri_barycentric_world(tri0, pix0, b0) || !tri_barycentric_world(tri1, pix1, b1))
    return;

  float3 xyz0 = tri_world_pos(tri0, b0);
  float3 xyz1 = tri_world_pos(tri1, b1);

  float c0 = n1.z / denom;
  float c1 = -n0.z / denom;

  float3 gw0, gw1;
  if (w2p_jacobian_transpose_mul(xyz0, dldpa * c0 * n0, gw0))
    scatter_tri_world_grad(tri0, b0, gw0);
  if (w2p_jacobian_transpose_mul(xyz1, dldpa * c1 * n1, gw1))
    scatter_tri_world_grad(tri1, b1, gw1);
}

void eval_edge(uint itri0, uint itri1, uint idx0, uint idx1, float2 pix0, float2 pix1, int axis)
{
  if (itri0 == itri1)
    return;

  EdgeGradTri tri0, tri1;
  bool has0 = build_edgegrad_tri(itri0, tri0);
  bool has1 = build_edgegrad_tri(itri1, tri1);
  if (itri0 != 0u && !has0)
    return;
  if (itri1 != 0u && !has1)
    return;

  bool pix0_in_tri1 = has1 ? tri_is_inside(tri1, pix0) : true;
  bool pix1_in_tri0 = has0 ? tri_is_inside(tri0, pix1) : true;
  if (!pix0_in_tri1 && !pix1_in_tri0)
    return;

  float dldpa = 0.0f;
  uint base0 = idx0 * num_channels;
  uint base1 = idx1 * num_channels;
  for (uint c = 0u; c < num_channels; ++c)
    dldpa += 0.5f * (dL_d_aa[base0 + c] + dL_d_aa[base1 + c]) * (in_image[base0 + c] - in_image[base1 + c]);
  if (dldpa == 0.0f || !isfinite(dldpa))
    return;

  if (pix0_in_tri1 && pix1_in_tri0)
  {
    if (itri0 == 0u || itri1 == 0u)
      return;
    scatter_intersection_grad(tri0, tri1, pix0, pix1, axis, dldpa);
  }
  else if (pix1_in_tri0)
  {
    float3 g_pix = (axis == 0) ? float3(dldpa, 0.0f, 0.0f) : float3(0.0f, dldpa, 0.0f);
    scatter_overhang_grad(tri1, pix1, g_pix);
  }
  else
  {
    float3 g_pix = (axis == 0) ? float3(dldpa, 0.0f, 0.0f) : float3(0.0f, dldpa, 0.0f);
    scatter_overhang_grad(tri0, pix0, g_pix);
  }
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
  uint flat_tid = gtid.y * 8u + gtid.x;
  if (flat_tid == 0u)
    gs_tile_has_edge = 0u;
  uint base_vx = gid.x * 8u;
  uint base_vy = gid.y * 8u;
  for (uint i = flat_tid; i < 81u; i += 64u)
  {
    uint sx = i % 9u;
    uint sy = i / 9u;
    uint vx = base_vx + sx;
    uint vy = base_vy + sy;
    uint tid_val = 0u;
    if (vx < viewport.z && vy < viewport.w)
      tid_val = geometry_buffer[(viewport.y + vy) * resolution.x + (viewport.x + vx)].tri_id;
    gs_tri[sy][sx] = tid_val;
  }
  GroupMemoryBarrierWithGroupSync();

  uint lx = dtid.x, ly = dtid.y;
  bool in_bounds = (lx < viewport.z && ly < viewport.w);
  uint tri0 = gs_tri[gtid.y][gtid.x];
  uint tri_r = (in_bounds && (lx + 1u < viewport.z)) ? gs_tri[gtid.y][gtid.x + 1u] : tri0;
  uint tri_d = (in_bounds && (ly + 1u < viewport.w)) ? gs_tri[gtid.y + 1u][gtid.x] : tri0;
  bool diff_h = in_bounds && (tri0 != tri_r);
  bool diff_v = in_bounds && (tri0 != tri_d);
  bool has_diff = diff_h || diff_v;
  if (WaveActiveAnyTrue(has_diff) && WaveIsFirstLane())
    gs_tile_has_edge = 1u;
  GroupMemoryBarrierWithGroupSync();

  if (gs_tile_has_edge == 0u || !has_diff)
    return;

  uint px = viewport.x + lx;
  uint py = viewport.y + ly;
  uint idx0 = py * resolution.x + px;
  float2 p0 = float2((float)lx + sample_offset_x, (float)ly + sample_offset_y);
  [loop] for (int axis = 0; axis < 2; ++axis)
  {
    bool do_axis = (axis == 0) ? diff_h : diff_v;
    if (!do_axis)
      continue;
    uint itri1 = (axis == 0) ? tri_r : tri_d;
    uint idx1 = (axis == 0) ? (idx0 + 1u) : (idx0 + resolution.x);
    float2 p1 = (axis == 0)
        ? float2((float)(lx + 1u) + sample_offset_x, (float)ly + sample_offset_y)
        : float2((float)lx + sample_offset_x, (float)(ly + 1u) + sample_offset_y);
    eval_edge(tri0, itri1, idx0, idx1, p0, p1, axis);
  }
}
