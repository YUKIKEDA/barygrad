// resolve_grad_i64.hlsl — Resolves single-tier (2^43) 64-bit fixed-point gradient accumulators into float UAVs (preserving +=)
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count0;
  uint count1;
  uint2 _pad;
};

RWStructuredBuffer<uint> dst0_u32 : register(u0);
RWStructuredBuffer<uint> dst1_u32 : register(u1);
RWStructuredBuffer<int64_t> accum0_i64 : register(u2);
RWStructuredBuffer<int64_t> accum1_i64 : register(u3);

static const uint kGridStride1D = 65535u * 256u;

float i64_to_f32_scaled(int64_t x, float inv_scale)
{
  if (x == 0)
    return 0.0f;
  bool neg = (x < 0);
  uint64_t ax = neg ? (uint64_t)(~x + (int64_t)1) : (uint64_t)x;
  uint c0 = (uint)(ax & 0x1FFFFFull);
  uint c1 = (uint)((ax >> 21) & 0x1FFFFFull);
  uint c2 = (uint)(ax >> 42);
  float f0 = (float)c0 * inv_scale;
  float f1 = (float)c1 * (inv_scale * 2097152.0f);
  float f2 = (float)c2 * (inv_scale * 4398046511104.0f);
  float val = (f2 + f1) + f0;
  return neg ? -val : val;
}

void resolve_slot(
    uint idx,
    RWStructuredBuffer<uint> dst_u32,
    RWStructuredBuffer<int64_t> accum_i64)
{
  int64_t acc = accum_i64[idx];
  if (acc == (int64_t)0)
    return;

  accum_i64[idx] = (int64_t)0;

  // 2^-43 = 1.1368683772161603e-13f
  float delta = i64_to_f32_scaled(acc, 1.1368683772161603e-13f);
  if (delta != 0.0f)
  {
    uint cur = dst_u32[idx];
    dst_u32[idx] = asuint(asfloat(cur) + delta);
  }
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint max_n = max(count0, count1);
  uint i = dtid.x;
  while (i < max_n)
  {
    if (i < count0)
      resolve_slot(i, dst0_u32, accum0_i64);
    if (i < count1)
      resolve_slot(i, dst1_u32, accum1_i64);

    if (kGridStride1D > max_n - i)
      break;
    i += kGridStride1D;
  }
}
