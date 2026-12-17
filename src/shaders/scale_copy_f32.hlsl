// scale_copy_f32.hlsl — Copies and scales a float32 buffer: dst_buf[i] = src_buf[i] * scale.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint count;
  float scale;
  uint2 _pad;
};

StructuredBuffer<float> src_buf : register(t0);
RWStructuredBuffer<float> dst_buf : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint i = dtid.x; i < count; i = (kGridStride1D <= count - i) ? (i + kGridStride1D) : count)
    dst_buf[i] = src_buf[i] * scale;
}
