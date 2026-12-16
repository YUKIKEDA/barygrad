// vertex_radii_from_areas.hlsl — Computes adaptive regularization radii from vertex areas in-place.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_vertices;
  float scale;
  float min_radius;
  uint _pad;
};

RWStructuredBuffer<float> areas_to_radii : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  for (uint v = dtid.x; v < num_vertices; v = (kGridStride1D <= num_vertices - v) ? (v + kGridStride1D) : num_vertices)
  {
    float area = max(areas_to_radii[v], 0.0f);
    areas_to_radii[v] = max(sqrt(area) * scale, min_radius);
  }
}
