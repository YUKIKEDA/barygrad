// texture_fwd.hlsl — Differentiable 2D bilinear/nearest texture sampling
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint2 resolution;
  uint2 tex_resolution;
  uint num_channels;
  uint filter_mode;   // 0 = Bilinear, 1 = Nearest
  uint boundary_mode; // 0 = Clamp, 1 = Wrap, 2 = Zero
  float background_value;
};

StructuredBuffer<float> tex_data : register(t0);
StructuredBuffer<float2> uv_image : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
RWStructuredBuffer<float> out_image : register(u0);

bool resolve_coord(int coord, int dim, out int out_c)
{
  if (boundary_mode == 0)
  {
    out_c = clamp(coord, 0, dim - 1);
    return true;
  }
  if (boundary_mode == 1)
  {
    int m = coord % dim;
    out_c = (m < 0) ? (m + dim) : m;
    return true;
  }
  if (coord < 0 || coord >= dim)
  {
    out_c = 0;
    return false;
  }
  out_c = coord;
  return true;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  uint pi = dtid.x, pj = dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  uint out_base = idx * num_channels;
  if (geometry_buffer[idx].tri_id == 0)
  {
    for (uint c = 0; c < num_channels; ++c)
      out_image[out_base + c] = background_value;
    return;
  }

  float2 uv = uv_image[idx];
  int tw = (int)tex_resolution.x;
  int th = (int)tex_resolution.y;

  if (filter_mode == 1)
  {
    int ix, iy;
    bool ok = resolve_coord((int)floor(uv.x * (float)tw), tw, ix) &&
              resolve_coord((int)floor(uv.y * (float)th), th, iy);
    for (uint c = 0; c < num_channels; ++c)
      out_image[out_base + c] = ok ? tex_data[((uint)iy * tex_resolution.x + (uint)ix) * num_channels + c] : 0.0f;
    return;
  }

  float fx = uv.x * (float)tw - 0.5f;
  float fy = uv.y * (float)th - 0.5f;
  int x0_raw = (int)floor(fx);
  int y0_raw = (int)floor(fy);
  float tx = fx - (float)x0_raw;
  float ty = fy - (float)y0_raw;

  int x0, x1, y0, y1;
  bool vx0 = resolve_coord(x0_raw, tw, x0);
  bool vx1 = resolve_coord(x0_raw + 1, tw, x1);
  bool vy0 = resolve_coord(y0_raw, th, y0);
  bool vy1 = resolve_coord(y0_raw + 1, th, y1);

  float w00 = (1.0f - tx) * (1.0f - ty);
  float w10 = tx * (1.0f - ty);
  float w01 = (1.0f - tx) * ty;
  float w11 = tx * ty;

  for (uint c = 0; c < num_channels; ++c)
  {
    float c00 = (vx0 && vy0) ? tex_data[((uint)y0 * tex_resolution.x + (uint)x0) * num_channels + c] : 0.0f;
    float c10 = (vx1 && vy0) ? tex_data[((uint)y0 * tex_resolution.x + (uint)x1) * num_channels + c] : 0.0f;
    float c01 = (vx0 && vy1) ? tex_data[((uint)y1 * tex_resolution.x + (uint)x0) * num_channels + c] : 0.0f;
    float c11 = (vx1 && vy1) ? tex_data[((uint)y1 * tex_resolution.x + (uint)x1) * num_channels + c] : 0.0f;
    out_image[out_base + c] = w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11;
  }
}
