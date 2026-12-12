// common.hlsli — Shared structs and lock-free CAS float atomic helper for Barygrad (SM 6.6)
#ifndef BARYGRAD_COMMON_HLSLI
#define BARYGRAD_COMMON_HLSLI

struct GeometryPixel
{
  float u;
  float v;
  float depth;
  uint tri_id;
};

// Pre-projected vertex cache (32 bytes/vertex, fits in L2 cache across all passes)
struct ProjectedVertex
{
  float4 clip;
  float2 scr;
  float inv_w;
  float depth;
};

static const float kEpsDegen = 1e-7f;
static const float kEpsSilhouette = 1e-7f;

float2 ndc_to_screen(float2 ndc, uint2 resolution)
{
  return float2(
      (ndc.x + 1.0f) * 0.5f * (float)resolution.x - 0.5f,
      (ndc.y + 1.0f) * 0.5f * (float)resolution.y - 0.5f);
}

// Order-preserving float -> uint encoding (handles negative NDC depths safely).
uint float_to_ordered_uint(float f)
{
  uint u = asuint(f);
  uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

float ordered_uint_to_float(uint u)
{
  uint mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return asfloat(u ^ mask);
}

// Lock-free CAS-based float atomic addition on RWStructuredBuffer<uint> (bit-cast float).
// Eliminates fixed-point GRAD_SCALE overflow and underflow completely.
void atomicAddFloat(RWStructuredBuffer<uint> buf, uint idx, float value)
{
  if (value == 0.0f || !isfinite(value))
    return;

  uint expected = buf[idx];
  [allow_uav_condition]
  while (true)
  {
    uint desired = asuint(asfloat(expected) + value);
    uint original;
    InterlockedCompareExchange(buf[idx], expected, desired, original);
    if (original == expected)
      break;
    expected = original;
  }
}

#endif // BARYGRAD_COMMON_HLSLI
