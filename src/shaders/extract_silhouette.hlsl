// extract_silhouette.hlsl — Extract 1.0f/0.0f hard silhouette mask from GeometryPixel.tri_id
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_pixels;
  float foreground_value;
  float background_value;
  uint _pad;
};

StructuredBuffer<GeometryPixel> geometry_buffer : register(t0);
RWStructuredBuffer<float> out_silhouette : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint i = dtid.x;
  while (i < num_pixels)
  {
    out_silhouette[i] = (geometry_buffer[i].tri_id != 0u) ? foreground_value : background_value;
    if (kGridStride1D > num_pixels - i)
      break;
    i += kGridStride1D;
  }
}
