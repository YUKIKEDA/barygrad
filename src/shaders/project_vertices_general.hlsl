// project_vertices_general.hlsl — General-convention vertex pre-projection into L2-resident cache
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint raster_flags;
  uint4 viewport;
  float2 sample_offset;
  float near_w_epsilon;
  float m11;
};

StructuredBuffer<float> positions : register(t0);
RWStructuredBuffer<ProjectedVertex> out_proj : register(u0);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  if (dtid.x >= num_vertices)
    return;

  bool y_down = (raster_flags & kRasterFlagYDown) != 0u;
  bool is_mat_sign_w = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
  bool is_neg_w = (raster_flags & kRasterFlagClipWNegative) != 0u;
  float w_mul = bsel(is_mat_sign_w, -m11, bsel(is_neg_w, -1.0f, 1.0f));
  float w_thr = bsel(is_mat_sign_w, 0.0f, max(0.0f, near_w_epsilon));
  bool w_abs_mode = is_mat_sign_w & (m11 == 0.0f);

  uint vi = dtid.x;
  while (vi < num_vertices)
  {
    float3 p = float3(positions[3 * vi + 0], positions[3 * vi + 1], positions[3 * vi + 2]);
    float4 c = mul(float4(p, 1.0f), model_view_proj);
    float tw = bsel(w_abs_mode, abs(c.w) - 1e-12f, c.w * w_mul - w_thr);

    ProjectedVertex pv;
    pv.clip = c;
    if (tw > 0.0f)
    {
      float inv_w = 1.0f / c.w;
      pv.inv_w = inv_w;
      pv.scr = ndc_to_viewport_screen(c.xy * inv_w, viewport, sample_offset, y_down);
      pv.depth = c.z * inv_w;
    }
    else
    {
      pv.inv_w = 0.0f;
      pv.scr = float2(-1e10f, -1e10f);
      pv.depth = 0.0f;
    }
    out_proj[vi] = pv;

    if (kGridStride1D > num_vertices - vi)
      break;
    vi += kGridStride1D;
  }
}
