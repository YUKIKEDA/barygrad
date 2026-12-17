// texture_bwd.hlsl — Differentiable 2D texture sampling backward pass (CAS float atomics)
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint2 resolution;
  uint2 tex_resolution;
  uint num_channels;
  uint filter_mode;
  uint boundary_mode;
  uint write_tex;
};

StructuredBuffer<float> tex_data : register(t0);
StructuredBuffer<float2> uv_image : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<float> dL_d_image : register(t3);

RWStructuredBuffer<uint> dL_d_tex_u32 : register(u0);
RWStructuredBuffer<float2> dL_d_uv : register(u1);
RWStructuredBuffer<int64_t> tex_accum_i64 : register(u2);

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
  if (geometry_buffer[idx].tri_id == 0)
    return;

  float2 uv = uv_image[idx];
  int tw = (int)tex_resolution.x;
  int th = (int)tex_resolution.y;
  uint img_base = idx * num_channels;

  if (filter_mode == 1)
  {
    if (write_tex == 0u)
      return;
    int ix, iy;
    if (resolve_coord((int)floor(uv.x * (float)tw), tw, ix) &&
        resolve_coord((int)floor(uv.y * (float)th), th, iy))
    {
      uint t_base = ((uint)iy * tex_resolution.x + (uint)ix) * num_channels;
      for (uint c = 0; c < num_channels; ++c)
        atomicAddGradFixed64(tex_accum_i64, dL_d_tex_u32, t_base + c, dL_d_image[img_base + c]);
    }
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

  float dL_du = 0.0f;
  float dL_dv = 0.0f;

  for (uint c = 0; c < num_channels; ++c)
  {
    float g = dL_d_image[img_base + c];
    if (g == 0.0f)
      continue;

    uint idx00 = ((uint)y0 * tex_resolution.x + (uint)x0) * num_channels + c;
    uint idx10 = ((uint)y0 * tex_resolution.x + (uint)x1) * num_channels + c;
    uint idx01 = ((uint)y1 * tex_resolution.x + (uint)x0) * num_channels + c;
    uint idx11 = ((uint)y1 * tex_resolution.x + (uint)x1) * num_channels + c;

    if (write_tex != 0u)
    {
      if (vx0 && vy0) atomicAddGradFixed64(tex_accum_i64, dL_d_tex_u32, idx00, g * w00);
      if (vx1 && vy0) atomicAddGradFixed64(tex_accum_i64, dL_d_tex_u32, idx10, g * w10);
      if (vx0 && vy1) atomicAddGradFixed64(tex_accum_i64, dL_d_tex_u32, idx01, g * w01);
      if (vx1 && vy1) atomicAddGradFixed64(tex_accum_i64, dL_d_tex_u32, idx11, g * w11);
    }

    float c00 = (vx0 && vy0) ? tex_data[idx00] : 0.0f;
    float c10 = (vx1 && vy0) ? tex_data[idx10] : 0.0f;
    float c01 = (vx0 && vy1) ? tex_data[idx01] : 0.0f;
    float c11 = (vx1 && vy1) ? tex_data[idx11] : 0.0f;

    dL_du += g * ((1.0f - ty) * (c10 - c00) + ty * (c11 - c01)) * (float)tw;
    dL_dv += g * ((1.0f - tx) * (c01 - c00) + tx * (c11 - c10)) * (float)th;
  }

  dL_d_uv[idx] += float2(dL_du, dL_dv);
}
