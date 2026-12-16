// extract_geom_channel.hlsl — Extract scalar depth (as uint bits) or tri_id from GeometryPixel
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_pixels;
  uint mode; // 0 = depth (float bits), 1 = tri_id (uint)
  uint2 _pad;
};

StructuredBuffer<GeometryPixel> geometry_buffer : register(t0);
RWStructuredBuffer<uint> out_u32 : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint i = dtid.x;
  while (i < num_pixels)
  {
    GeometryPixel gp = geometry_buffer[i];
    out_u32[i] = (mode == 0u) ? asuint(gp.depth) : gp.tri_id;
    if (kGridStride1D > num_pixels - i)
      break;
    i += kGridStride1D;
  }
}
