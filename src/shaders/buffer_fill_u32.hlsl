// buffer_fill_u32.hlsl — GPU-side 32-bit or 64-bit pair buffer fill (grid-stride safe for >16.77M elements)
cbuffer Constants : register(b0)
{
  uint num_u32;
  uint fill_lo;
  uint fill_hi;
  uint use_64bit_pair;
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
    if (use_64bit_pair != 0u && (idx & 1u) != 0u)
      val = fill_hi;
    dst_u32[idx] = val;

    if (kGridStride1D > num_u32 - idx)
      break;
    idx += kGridStride1D;
  }
}
