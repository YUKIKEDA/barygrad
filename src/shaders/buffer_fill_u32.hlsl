// buffer_fill_u32.hlsl — GPU-side 32-bit, 64-bit pair, or 128-bit GeometryPixel fill
cbuffer Constants : register(b0)
{
  uint num_u32;
  uint fill_lo;
  uint fill_hi;
  uint fill_mode; // 0 = uniform fill_lo, 1 = 64-bit (fill_lo, fill_hi), 2 = GeometryPixel (0, 0, fill_hi, 0)
};

RWStructuredBuffer<uint> dst_u32 : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint4 v4 = uint4(fill_lo, fill_lo, fill_lo, fill_lo);
  if (fill_mode == 1u)
    v4 = uint4(fill_lo, fill_hi, fill_lo, fill_hi);
  else if (fill_mode == 2u)
    v4 = uint4(0u, 0u, fill_hi, 0u);

  const uint num_vec4 = (num_u32 + 3u) >> 2u;
  uint idx = dtid.x;
  while (idx < num_vec4)
  {
    const uint base = idx << 2u;
    if (base + 3u < num_u32)
    {
      dst_u32[base + 0u] = v4.x;
      dst_u32[base + 1u] = v4.y;
      dst_u32[base + 2u] = v4.z;
      dst_u32[base + 3u] = v4.w;
    }
    else
    {
      if (base + 0u < num_u32) dst_u32[base + 0u] = v4.x;
      if (base + 1u < num_u32) dst_u32[base + 1u] = v4.y;
      if (base + 2u < num_u32) dst_u32[base + 2u] = v4.z;
      if (base + 3u < num_u32) dst_u32[base + 3u] = v4.w;
    }

    if (kGridStride1D > num_vec4 - idx)
      break;
    idx += kGridStride1D;
  }
}
