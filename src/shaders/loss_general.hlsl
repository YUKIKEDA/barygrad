// loss_general.hlsl — Weighted composite L1 / L2 loss across image, depth, and silhouette terms.
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint2 resolution;
  uint img_channels;
  uint accumulate_loss;
  // flags bits: bit0=enabled, bit1=L1, bit2=fg_only, bit3=sil_from_geom, bits4..5=denom(0=AllPixels,1=AllElements,2=FgPixels,3=Sum)
  uint img_flags;
  uint depth_flags;
  uint sil_flags;
  uint write_mask; // bit0=dL_d_img, bit1=dL_d_depth, bit2=dL_d_sil
  float img_weight;
  float depth_weight;
  float sil_weight;
  float _pad0;
};

StructuredBuffer<float> pred_img : register(t0);
StructuredBuffer<float> target_img : register(t1);
StructuredBuffer<GeometryPixel> geom_buf : register(t2);
StructuredBuffer<float> target_depth : register(t3);
StructuredBuffer<float> pred_sil : register(t4);
StructuredBuffer<float> target_sil : register(t5);

  RWStructuredBuffer<float> dL_d_img : register(u0);
RWStructuredBuffer<float> dL_d_depth : register(u1);
RWStructuredBuffer<float> dL_d_sil : register(u2);
RWStructuredBuffer<uint> loss_and_fg_u32 : register(u3); // [0]=loss_f32_bits, [1]=fg_count, [2..4]=img/depth/sil loss

groupshared float gs_loss[64];

float compute_term_scale(uint flags, float weight, uint n_pixels, uint n_elems, uint fg_count)
{
  uint denom_mode = (flags >> 4u) & 3u;
  float denom = bsel(denom_mode == 0u, (float)n_pixels,
                bsel(denom_mode == 1u, (float)n_elems,
                bsel(denom_mode == 2u, (float)fg_count, 1.0f)));
  bool active = ((flags & 1u) != 0u) & (weight > 0.0f) & (denom > 0.0f);
  return bsel(active, weight / bsel(active, denom, 1.0f), 0.0f);
}

void reduce_and_accumulate_slot(uint gi, float val, uint slot)
{
  gs_loss[gi] = val;
  GroupMemoryBarrierWithGroupSync();

  [unroll]
  for (uint stride = 32u; stride > 0u; stride >>= 1)
  {
    if (gi < stride)
      gs_loss[gi] += gs_loss[gi + stride];
    GroupMemoryBarrierWithGroupSync();
  }

  if ((gi == 0u) & (gs_loss[0] != 0.0f))
    atomicAddFloat(loss_and_fg_u32, slot, gs_loss[0]);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
  float local_img_loss = 0.0f;
  float local_depth_loss = 0.0f;
  float local_sil_loss = 0.0f;
  uint pi = dtid.x;
  uint pj = dtid.y;

  if ((pi < resolution.x) & (pj < resolution.y))
  {
    uint idx = pj * resolution.x + pi;
    uint n_pixels = resolution.x * resolution.y;
    uint fg_count = loss_and_fg_u32[1];
    bool depth_from_pred = (depth_flags & 8u) != 0u;
    bool need_geom = ((img_flags & 4u) != 0u) |
                     ((depth_flags & 4u) != 0u) |
                     (((depth_flags & 1u) != 0u) & (!depth_from_pred)) |
                     ((sil_flags & 12u) != 0u);
    bool is_fg = need_geom ? (geom_buf[idx].tri_id != 0u) : true;

    // 1. Image term
    bool img_enabled = (img_flags & 1u) != 0u;
    float img_scale = compute_term_scale(img_flags, img_weight, n_pixels, n_pixels * max(img_channels, 1u), fg_count);
    bool img_active = img_enabled & (img_scale > 0.0f) & (((img_flags & 4u) == 0u) | is_fg);
    bool img_l1 = (img_flags & 2u) != 0u;
    bool write_img = (write_mask & 1u) != 0u;
    if (img_enabled | write_img)
    {
      uint base = idx * img_channels;
      for (uint c = 0u; c < img_channels; ++c)
      {
        float diff = img_active ? (pred_img[base + c] - target_img[base + c]) : 0.0f;
        local_img_loss += img_active ? (img_scale * bsel(img_l1, abs(diff), diff * diff)) : 0.0f;
        if (write_img)
        {
          float l1_g = bsel(diff > 0.0f, img_scale, bsel(diff < 0.0f, -img_scale, 0.0f));
          float l2_g = 2.0f * img_scale * diff;
          dL_d_img[base + c] = img_active ? bsel(img_l1, l1_g, l2_g) : 0.0f;
        }
      }
    }

    // 2. Depth term (writes 0 if disabled/masked when write_mask bit 1 is set)
    bool depth_enabled = (depth_flags & 1u) != 0u;
    float depth_scale = compute_term_scale(depth_flags, depth_weight, n_pixels, n_pixels, fg_count);
    bool depth_active = depth_enabled & (depth_scale > 0.0f) & (((depth_flags & 4u) == 0u) | is_fg);
    bool depth_l1 = (depth_flags & 2u) != 0u;
    if (depth_active)
    {
      float pred_d = depth_from_pred ? pred_sil[idx] : geom_buf[idx].depth;
      float d_diff = pred_d - target_depth[idx];
      local_depth_loss += depth_scale * bsel(depth_l1, abs(d_diff), d_diff * d_diff);
      if ((write_mask & 2u) != 0u)
      {
        float l1_g = bsel(d_diff > 0.0f, depth_scale, bsel(d_diff < 0.0f, -depth_scale, 0.0f));
        float l2_g = 2.0f * depth_scale * d_diff;
        dL_d_depth[idx] = bsel(depth_l1, l1_g, l2_g);
      }
    }
    else if ((write_mask & 2u) != 0u)
    {
      dL_d_depth[idx] = 0.0f;
    }

    // 3. Silhouette term
    bool sil_enabled = (sil_flags & 1u) != 0u;
    float sil_scale = compute_term_scale(sil_flags, sil_weight, n_pixels, n_pixels, fg_count);
    bool sil_active = sil_enabled & (sil_scale > 0.0f) & (((sil_flags & 4u) == 0u) | is_fg);
    bool sil_l1 = (sil_flags & 2u) != 0u;
    bool sil_from_geom = (sil_flags & 8u) != 0u;
    if (sil_active)
    {
      float pv = sil_from_geom ? (is_fg ? 1.0f : 0.0f) : pred_sil[idx];
      float s_diff = pv - target_sil[idx];
      local_sil_loss += sil_scale * bsel(sil_l1, abs(s_diff), s_diff * s_diff);
      if ((write_mask & 4u) != 0u)
      {
        float l1_g = bsel(s_diff > 0.0f, sil_scale, bsel(s_diff < 0.0f, -sil_scale, 0.0f));
        float l2_g = 2.0f * sil_scale * s_diff;
        dL_d_sil[idx] = bsel(sil_l1, l1_g, l2_g);
      }
    }
    else if ((write_mask & 4u) != 0u)
    {
      dL_d_sil[idx] = 0.0f;
    }
  }

  if (accumulate_loss == 0u)
    return;

  float local_loss = local_img_loss + local_depth_loss + local_sil_loss;
  reduce_and_accumulate_slot(gi, local_loss, 0u);

  if ((accumulate_loss & 2u) != 0u)
  {
    reduce_and_accumulate_slot(gi, local_img_loss, 2u);
    reduce_and_accumulate_slot(gi, local_depth_loss, 3u);
    reduce_and_accumulate_slot(gi, local_sil_loss, 4u);
  }
}
