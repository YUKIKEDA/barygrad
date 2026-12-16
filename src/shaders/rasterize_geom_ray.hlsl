// rasterize_geom_ray.hlsl — Pass 2 of 2-pass race-free rasterizer for GeometryMode::RayPlane
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  float4x4 ndc_to_world;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  uint4 viewport; // x, y, width, height
  uint raster_flags;
  float clear_depth;
  float near_w_epsilon;
  float m11;
  float2 sample_offset;
  float edge_epsilon;
  float _pad;
};

StructuredBuffer<float> positions : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<uint64_t> depth_id_buf : register(t2);
RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);

float3 load_pos(uint vi)
{
  return float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if ((dtid.x >= viewport.z) | (dtid.y >= viewport.w))
    return;

  uint pi = viewport.x + dtid.x;
  uint pj = viewport.y + dtid.y;
  if ((pi >= resolution.x) | (pj >= resolution.y))
    return;

  uint idx = pj * resolution.x + pi;
  uint64_t packed = depth_id_buf[idx];
  uint tri_id = (uint)(packed & 0xFFFFFFFFull);

  if ((tri_id == 0u) | (tri_id > num_triangles))
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0u;
    geometry_buffer[idx] = bg;
    return;
  }

  uint tri = tri_id - 1u;
  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];
  if ((i0 >= num_vertices) | (i1 >= num_vertices) | (i2 >= num_vertices))
  {
    GeometryPixel bg;
    bg.u = 0.0f;
    bg.v = 0.0f;
    bg.depth = clear_depth;
    bg.tri_id = 0u;
    geometry_buffer[idx] = bg;
    return;
  }

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool depth_greater = (raster_flags & kRasterFlagDepthGreater) != 0u;
  bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;

  float ndc_z = decode_depth_f32((uint)(packed >> 32), depth_greater);
  float out_depth = bsel(depth_zero_to_one, 0.5f * (ndc_z + 1.0f), ndc_z);

  float3 p0 = load_pos(i0);
  float3 p1 = load_pos(i1);
  float3 p2 = load_pos(i2);

  float2 ndc = pixel_to_ndc(pi, pj, viewport, sample_offset, y_down);
  float3 ray_org, ray_dir;
  float rt, ru, rv;
  bool r_ok = ray_for_pixel_ndc_branchless(ndc, ndc_to_world, ray_org, ray_dir);
  bool h_ok = ray_tri_plane_intersect_branchless(p0, p1, p2, ray_org, ray_dir, rt, ru, rv);
  bool ok = r_ok & h_ok;

  GeometryPixel gp;
  gp.u = bsel(ok, ru, 0.0f);
  gp.v = bsel(ok, rv, 0.0f);
  gp.depth = bsel(ok, out_depth, clear_depth);
  gp.tri_id = ok ? tri_id : 0u;
  geometry_buffer[idx] = gp;
}
