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
  uint idx = dtid.x;
  while (idx < num_u32)
  {
    uint val = fill_lo;
    if (fill_mode == 1u)
    {
      if ((idx & 1u) != 0u)
        val = fill_hi;
    }
    else if (fill_mode == 2u)
    {
      if ((idx & 3u) == 2u)
        val = fill_hi;
    }
    dst_u32[idx] = val;

    if (kGridStride1D > num_u32 - idx)
      break;
    idx += kGridStride1D;
  }
}
