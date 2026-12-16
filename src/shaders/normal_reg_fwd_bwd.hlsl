// normal_reg_fwd_bwd.hlsl — Unit face normal regularization loss & gradient with clamped norm guard.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  uint num_triangles;
  float weight_inv_3T;
  float eps;
  uint accumulate_loss;
  uint write_grad;
  uint2 _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<float> u0_normals : register(t2);
StructuredBuffer<float> valid_mask : register(t3);

RWStructuredBuffer<uint> dL_d_positions_u32 : register(u0);
RWStructuredBuffer<uint> loss_accum_u32 : register(u1);
RWStructuredBuffer<float> out_grad_normals : register(u2);

groupshared float gs_loss[256];

float3 load_pos(uint vi)
{
  return float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
}

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  float local_loss = 0.0f;

  for (uint t = dtid.x; t < num_triangles; t = (kGridStride1D <= num_triangles - t) ? (t + kGridStride1D) : num_triangles)
  {
    if (valid_mask[t] <= 0.0f)
    {
      if (write_grad == 2u)
      {
        out_grad_normals[3u * t + 0u] = 0.0f;
        out_grad_normals[3u * t + 1u] = 0.0f;
        out_grad_normals[3u * t + 2u] = 0.0f;
      }
      continue;
    }

    uint i0 = indices[3u * t + 0u];
    uint i1 = indices[3u * t + 1u];
    uint i2 = indices[3u * t + 2u];
    if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
    {
      if (write_grad == 2u)
      {
        out_grad_normals[3u * t + 0u] = 0.0f;
        out_grad_normals[3u * t + 1u] = 0.0f;
        out_grad_normals[3u * t + 2u] = 0.0f;
      }
      continue;
    }

    float3 p0 = load_pos(i0);
    float3 p1 = load_pos(i1);
    float3 p2 = load_pos(i2);
    float3 n = cross(p1 - p0, p2 - p0);
    float len = length(n);
    float inv_len = 1.0f / max(len, eps);
    float3 u = n * inv_len;
    float3 u0 = float3(u0_normals[3u * t + 0u], u0_normals[3u * t + 1u], u0_normals[3u * t + 2u]);
    float3 diff = u - u0;

    local_loss += weight_inv_3T * dot(diff, diff);

    if (write_grad != 0u)
    {
      float3 g_u = (2.0f * weight_inv_3T) * diff;
      float3 g_n_proj = (g_u - u * dot(u, g_u)) * inv_len;
      float3 g_n_clamped = g_u * inv_len;
      float3 g_n = bsel3(len > eps, g_n_proj, g_n_clamped);

      if (write_grad == 2u)
      {
        out_grad_normals[3u * t + 0u] = g_n.x;
        out_grad_normals[3u * t + 1u] = g_n.y;
        out_grad_normals[3u * t + 2u] = g_n.z;
      }
      else
      {
        float3 g0 = cross(p1 - p2, g_n);
        float3 g1 = cross(p2 - p0, g_n);
        float3 g2 = cross(p0 - p1, g_n);

        atomicAddFloat3(dL_d_positions_u32, i0, g0);
        atomicAddFloat3(dL_d_positions_u32, i1, g1);
        atomicAddFloat3(dL_d_positions_u32, i2, g2);
      }
    }
  }

  if (accumulate_loss != 0u)
  {
    gs_loss[gi] = local_loss;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1)
    {
      if (gi < stride)
        gs_loss[gi] += gs_loss[gi + stride];
      GroupMemoryBarrierWithGroupSync();
    }

    if ((gi == 0u) & (gs_loss[0] != 0.0f))
      atomicAddFloat(loss_accum_u32, 0u, gs_loss[0]);
  }
}
