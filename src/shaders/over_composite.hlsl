// over_composite.hlsl — Multi-layer front-to-back Porter-Duff Over compositing (forward & reverse-recurrence backward).
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_pixels;
  uint img_channels;
  uint mode;  // 0=PremultiplyLayer, 1=AccumulateFrontToBack, 2=BackwardStep, 3=UnpremultiplyGrad
  uint flags; // bit0=alpha_from_attr, bit1=is_first_layer, bit2=is_last_layer
  float layer_alpha;
  float3 _pad0;
  float4 bg_color;
};

StructuredBuffer<GeometryPixel> geom_buf : register(t0);
StructuredBuffer<float> in_a : register(t1);
StructuredBuffer<float> in_b : register(t2);
StructuredBuffer<float> in_c : register(t3);

RWStructuredBuffer<float> out_a : register(u0);
RWStructuredBuffer<float> out_b : register(u1);
RWStructuredBuffer<float> out_c : register(u2);

static const uint kGridStride1D = 65535u * 256u;

float get_bg_channel(uint c)
{
  if (c == 0u) return bg_color.x;
  if (c == 1u) return bg_color.y;
  if (c == 2u) return bg_color.z;
  if (c == 3u) return bg_color.w;
  return 0.0f;
}

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  bool alpha_from_attr = (flags & 1u) != 0u;
  bool is_first = (flags & 2u) != 0u;
  bool is_last = (flags & 4u) != 0u;
  uint n_m = alpha_from_attr ? img_channels : (img_channels + 1u);
  uint alpha_ch = alpha_from_attr ? (img_channels - 1u) : img_channels;

  for (uint p = dtid.x; p < num_pixels; p = (kGridStride1D <= num_pixels - p) ? (p + kGridStride1D) : num_pixels)
  {
    if (mode == 0u)
    {
      // PremultiplyLayer: geom_buf(t0), raw_img(t1) -> raw_m(u0)
      bool fg = (geom_buf[p].tri_id != 0u);
      uint base_c = p * img_channels;
      uint base_m = p * n_m;
      if (!fg)
      {
        for (uint c = 0u; c < n_m; ++c)
          out_a[base_m + c] = 0.0f;
      }
      else if (alpha_from_attr)
      {
        float a = clamp(in_a[base_c + alpha_ch], 0.0f, 1.0f);
        for (uint c = 0u; c + 1u < img_channels; ++c)
          out_a[base_m + c] = a * in_a[base_c + c];
        out_a[base_m + alpha_ch] = a;
      }
      else
      {
        float a = clamp(layer_alpha, 0.0f, 1.0f);
        for (uint c = 0u; c < img_channels; ++c)
          out_a[base_m + c] = a * in_a[base_c + c];
        out_a[base_m + img_channels] = a;
      }
    }
    else if (mode == 1u)
    {
      // AccumulateFrontToBack: aa_m(t1) -> trans_cur(u0), layer_trans_k(u1), comp_img(u2)
      float T = is_first ? 1.0f : out_a[p];
      out_b[p] = T;
      uint base_m = p * n_m;
      uint base_c = p * img_channels;
      float a_tilde = clamp(in_a[base_m + alpha_ch], 0.0f, 1.0f);
      float T_next = T * (1.0f - a_tilde);
      for (uint c = 0u; c < img_channels; ++c)
      {
        float acc = is_first ? 0.0f : out_c[base_c + c];
        acc += T * in_a[base_m + c];
        if (is_last)
          acc += T_next * get_bg_channel(c);
        out_c[base_c + c] = acc;
      }
      out_a[p] = T_next;
    }
    else if (mode == 2u)
    {
      // BackwardStep (reverse k = K-1..0): dL_d_comp(t1), layer_trans_k(t2), aa_m(t3) -> dL_d_aa_m(u0), suffix_buf(u1)
      uint base_c = p * img_channels;
      uint base_m = p * n_m;
      float T = in_b[p];
      float a_tilde = clamp(in_c[base_m + alpha_ch], 0.0f, 1.0f);
      float one_m_a = 1.0f - a_tilde;
      float d_alpha = 0.0f;
      for (uint c = 0u; c < img_channels; ++c)
      {
        float g_c = in_a[base_c + c];
        float S_c = is_last ? get_bg_channel(c) : out_b[base_c + c];
        d_alpha -= g_c * S_c;
        out_a[base_m + c] = T * g_c;
        out_b[base_c + c] = in_c[base_m + c] + one_m_a * S_c;
      }
      if (alpha_from_attr)
        out_a[base_m + alpha_ch] += T * d_alpha;
      else
        out_a[base_m + img_channels] = T * d_alpha;
    }
    else
    {
      // UnpremultiplyGrad: geom_buf(t0), raw_img(t1), dL_d_raw_m(t2) -> dL_d_img(u0)
      bool fg = (geom_buf[p].tri_id != 0u);
      uint base_c = p * img_channels;
      uint base_m = p * n_m;
      if (!fg)
      {
        for (uint c = 0u; c < img_channels; ++c)
          out_a[base_c + c] = 0.0f;
      }
      else if (alpha_from_attr)
      {
        float raw_a = in_a[base_c + alpha_ch];
        float a = clamp(raw_a, 0.0f, 1.0f);
        float ga = in_b[base_m + alpha_ch];
        for (uint c = 0u; c + 1u < img_channels; ++c)
        {
          float gm = in_b[base_m + c];
          out_a[base_c + c] = a * gm;
          ga += in_a[base_c + c] * gm;
        }
        bool in_range = (raw_a > 0.0f) && (raw_a < 1.0f);
        out_a[base_c + alpha_ch] = in_range ? ga : 0.0f;
      }
      else
      {
        float a = clamp(layer_alpha, 0.0f, 1.0f);
        for (uint c = 0u; c < img_channels; ++c)
          out_a[base_c + c] = a * in_b[base_m + c];
      }
    }
  }
}
