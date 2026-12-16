// extract_geom_channel.hlsl — Extract depth and/or tri_id from GeometryPixel or packed depth_id_buf
#include "common.hlsli"

cbuffer Constants : register(b0)
{
  uint num_pixels;
  // 0 = geom->depth, 1 = geom->tri_id, 2 = geom->(depth,tri_id),
  // 3 = depth_id->depth, 4 = depth_id->tri_id, 5 = depth_id->(depth,tri_id)
  uint mode;
  uint num_triangles;
  uint raster_flags;
  float clear_depth;
  uint3 _pad;
};

StructuredBuffer<GeometryPixel> geometry_buffer : register(t0);
StructuredBuffer<uint64_t> depth_id_buf : register(t1);
RWStructuredBuffer<uint> out_u32 : register(u0);
RWStructuredBuffer<uint> out_u32_2 : register(u1);

static const uint kGridStride1D = 65535u * 256u;

[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
  bool depth_greater = (raster_flags & kRasterFlagDepthGreater) != 0u;
  bool depth_zero_to_one = (raster_flags & kRasterFlagDepthZeroToOne) != 0u;

  uint i = dtid.x;
  while (i < num_pixels)
  {
    if (mode <= 2u)
    {
      GeometryPixel gp = geometry_buffer[i];
      if (mode == 0u)
      {
        out_u32[i] = asuint(gp.depth);
      }
      else if (mode == 1u)
      {
        out_u32[i] = gp.tri_id;
      }
      else
      {
        out_u32[i] = asuint(gp.depth);
        out_u32_2[i] = gp.tri_id;
      }
    }
    else
    {
      uint64_t packed = depth_id_buf[i];
      uint raw_tid = (uint)(packed & 0xFFFFFFFFull);
      bool valid = (raw_tid != 0u) && (raw_tid <= num_triangles);
      uint out_tid = valid ? raw_tid : 0u;
      if (mode == 4u)
      {
        out_u32[i] = out_tid;
      }
      else
      {
        float ndc_z = decode_depth_f32((uint)(packed >> 32), depth_greater);
        float d = depth_zero_to_one ? (0.5f * (ndc_z + 1.0f)) : ndc_z;
        uint out_d = asuint(valid ? d : clear_depth);
        out_u32[i] = out_d;
        if (mode == 5u)
          out_u32_2[i] = out_tid;
      }
    }

    if (kGridStride1D > num_pixels - i)
      break;
    i += kGridStride1D;
  }
}
