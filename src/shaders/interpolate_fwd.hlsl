// interpolate_fwd.hlsl — Perspective-correct or 3D RayPlane vertex attribute interpolation
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_channels;
  float background_value;
  uint num_vertices;
  uint num_triangles;
  uint raster_flags;
  uint _pad;
  uint4 viewport; // x, y, width, height
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> vtx_attr : register(t3);
RWStructuredBuffer<float> out_image : register(u0);

float clip_w_of(uint vi)
{
  float3 p = float3(positions[3u * vi + 0u], positions[3u * vi + 1u], positions[3u * vi + 2u]);
  return mul(float4(p, 1.0f), model_view_proj).w;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if (dtid.x >= viewport.z || dtid.y >= viewport.w)
    return;

  uint pi = viewport.x + dtid.x;
  uint pj = viewport.y + dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  uint out_base = idx * num_channels;
  GeometryPixel gp = geometry_buffer[idx];

  if (gp.tri_id == 0u || gp.tri_id > num_triangles)
  {
    if (num_channels == 3u)
    {
      out_image[out_base + 0u] = background_value;
      out_image[out_base + 1u] = background_value;
      out_image[out_base + 2u] = background_value;
    }
    else
    {
      for (uint c = 0u; c < num_channels; ++c)
        out_image[out_base + c] = background_value;
    }
    return;
  }

  uint tri = gp.tri_id - 1u;
  uint i0 = indices[3u * tri + 0u];
  uint i1 = indices[3u * tri + 1u];
  uint i2 = indices[3u * tri + 2u];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
  {
    if (num_channels == 3u)
    {
      out_image[out_base + 0u] = background_value;
      out_image[out_base + 1u] = background_value;
      out_image[out_base + 2u] = background_value;
    }
    else
    {
      for (uint c = 0u; c < num_channels; ++c)
        out_image[out_base + c] = background_value;
    }
    return;
  }

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  float tw0 = b0, tw1 = u, tw2 = v;
  if ((raster_flags & kRasterFlagRayPlane) == 0u)
  {
    float cw0 = clip_w_of(i0);
    float cw1 = clip_w_of(i1);
    float cw2 = clip_w_of(i2);
    if (abs(cw0) <= 1e-12f || abs(cw1) <= 1e-12f || abs(cw2) <= 1e-12f)
      return;
    float rw0 = b0 / cw0;
    float rw1 = u / cw1;
    float rw2 = v / cw2;
    float denom = rw0 + rw1 + rw2;
    if (abs(denom) <= 1e-20f)
      return;
    float w_interp = 1.0f / denom;
    tw0 = rw0 * w_interp;
    tw1 = rw1 * w_interp;
    tw2 = rw2 * w_interp;
  }

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;

  if (num_channels == 3u)
  {
    float3 a0 = float3(vtx_attr[base0 + 0u], vtx_attr[base0 + 1u], vtx_attr[base0 + 2u]);
    float3 a1 = float3(vtx_attr[base1 + 0u], vtx_attr[base1 + 1u], vtx_attr[base1 + 2u]);
    float3 a2 = float3(vtx_attr[base2 + 0u], vtx_attr[base2 + 1u], vtx_attr[base2 + 2u]);
    float3 out_c = tw0 * a0 + tw1 * a1 + tw2 * a2;
    out_image[out_base + 0u] = out_c.x;
    out_image[out_base + 1u] = out_c.y;
    out_image[out_base + 2u] = out_c.z;
  }
  else
  {
    for (uint c = 0u; c < num_channels; ++c)
    {
      float A0 = vtx_attr[base0 + c];
      float A1 = vtx_attr[base1 + c];
      float A2 = vtx_attr[base2 + c];
      out_image[out_base + c] = tw0 * A0 + tw1 * A1 + tw2 * A2;
    }
  }
}
