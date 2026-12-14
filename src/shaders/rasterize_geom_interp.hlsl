// rasterize_geom_interp.hlsl — Fused RasterizeGeom + InterpolateFwd + self-clearing depth_id_buf
// Reads pre-projected ProjectedVertex cache (zero MVP multiplies/divides) and resets occupied
// depth_id_buf slots back to 0xFFFFFFFF00000000ull in place so subsequent iterations need zero clear copies.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint num_channels;
  float clear_depth;
  float background_value;
  float _pad;
};

StructuredBuffer<ProjectedVertex> proj_verts : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<float> vtx_attr : register(t2);

RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);
RWStructuredBuffer<float> out_image : register(u1);
RWStructuredBuffer<uint64_t> depth_id_buf : register(u2);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint pi = dtid.x;
  uint pj = dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  uint img_base = idx * num_channels;
  uint64_t packed = depth_id_buf[idx];
  if (packed != 0xFFFFFFFF00000000ull)
    depth_id_buf[idx] = 0xFFFFFFFF00000000ull;

  uint tri_id = (uint)(packed & 0xFFFFFFFFull);
  if (tri_id == 0 || tri_id > num_triangles)
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0;
    geometry_buffer[idx] = bg;
    for (uint c = 0; c < num_channels; ++c)
      out_image[img_base + c] = background_value;
    return;
  }

  uint tri = tri_id - 1;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0;
    geometry_buffer[idx] = bg;
    for (uint c = 0; c < num_channels; ++c)
      out_image[img_base + c] = background_value;
    return;
  }

  ProjectedVertex p0 = proj_verts[i0];
  ProjectedVertex p1 = proj_verts[i1];
  ProjectedVertex p2 = proj_verts[i2];

  float2 s0 = p0.scr;
  float2 s1 = p1.scr;
  float2 s2 = p2.scr;

  float two_a = (s0.x - s1.x) * (s2.y - s1.y) - (s0.y - s1.y) * (s2.x - s1.x);
  float inv_two_a = 1.0f / two_a;
  float qx = (float)pi;
  float qy = (float)pj;

  float e01 = (qx - s0.x) * (s1.y - s0.y) - (qy - s0.y) * (s1.x - s0.x);
  float e20 = (qx - s2.x) * (s0.y - s2.y) - (qy - s2.y) * (s0.x - s2.x);

  float u = e20 * inv_two_a;
  float v = e01 * inv_two_a;

  GeometryPixel gp;
  gp.u = u;
  gp.v = v;
  gp.depth = ordered_uint_to_float((uint)(packed >> 32));
  gp.tri_id = tri_id;
  geometry_buffer[idx] = gp;

  float b0 = 1.0f - u - v;
  float bw0 = b0 * p0.inv_w;
  float uw1 = u * p1.inv_w;
  float vw2 = v * p2.inv_w;
  float w_interp = 1.0f / (bw0 + uw1 + vw2);

  uint base0 = i0 * num_channels;
  uint base1 = i1 * num_channels;
  uint base2 = i2 * num_channels;

  for (uint c = 0; c < num_channels; ++c)
  {
    float N_c = bw0 * vtx_attr[base0 + c] + uw1 * vtx_attr[base1 + c] + vw2 * vtx_attr[base2 + c];
    out_image[img_base + c] = N_c * w_interp;
  }
}
