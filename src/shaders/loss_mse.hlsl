// loss_mse.hlsl — Joint RGB + Depth MSE loss and upstream gradient computation
// Uses 8x8 threadgroup shared-memory reduction before a single global atomic per tile
// (64x less contention) and skips scalar loss accumulation on intermediate iterations.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint2 resolution;
  uint num_channels;
  float depth_weight;
  uint accumulate_loss; // 1 = accumulate scalar loss into loss_accum_u32[0], 0 = skip
  uint3 _pad;
};

StructuredBuffer<float> rendered_img : register(t0);
StructuredBuffer<float> target_img : register(t1);
StructuredBuffer<GeometryPixel> geom_buf : register(t2);
StructuredBuffer<float> target_depth : register(t3);

RWStructuredBuffer<float> dL_d_img : register(u0);
RWStructuredBuffer<float> dL_d_depth : register(u1);
RWStructuredBuffer<uint> loss_accum_u32 : register(u2); // 1 float slot

groupshared float gs_loss[64];

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  float local_loss = 0.0f;

  uint pi = dtid.x, pj = dtid.y;
  if (pi < resolution.x && pj < resolution.y)
  {
    uint idx = pj * resolution.x + pi;
    float inv_n = 1.0f / (float)(resolution.x * resolution.y);

    uint base = idx * num_channels;
    for (uint c = 0; c < num_channels; ++c)
    {
      float diff = rendered_img[base + c] - target_img[base + c];
      local_loss += diff * diff * inv_n;
      dL_d_img[base + c] = 2.0f * diff * inv_n;
    }

    if (depth_weight > 0.0f && geom_buf[idx].tri_id != 0)
    {
      float d_diff = geom_buf[idx].depth - target_depth[idx];
      local_loss += depth_weight * d_diff * d_diff * inv_n;
      dL_d_depth[idx] = depth_weight * 2.0f * d_diff * inv_n;
    }
    else
    {
      dL_d_depth[idx] = 0.0f;
    }
  }

  if (accumulate_loss == 0u)
    return;

  gs_loss[gi] = local_loss;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 32; stride > 0; stride >>= 1)
  {
    if (gi < stride)
      gs_loss[gi] += gs_loss[gi + stride];
    GroupMemoryBarrierWithGroupSync();
  }

  if (gi == 0 && gs_loss[0] != 0.0f)
    atomicAddFloat(loss_accum_u32, 0, gs_loss[0]);
}
