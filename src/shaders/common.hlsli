// common.hlsli — Shared structs, raster convention helpers, ray-plane math, and CAS float atomics (SM 6.6)
#ifndef BARYGRAD_COMMON_HLSLI
#define BARYGRAD_COMMON_HLSLI

struct GeometryPixel
{
  float u;
  float v;
  float depth;
  uint tri_id;
};

// Pre-projected vertex cache (32 bytes/vertex, fits in L2 cache across all passes)
struct ProjectedVertex
{
  float4 clip;
  float2 scr;
  float inv_w;
  float depth;
};

static const float kEpsDegen = 1e-7f;
static const float kEpsSilhouette = 1e-7f;

// RasterFlags bitmask shared with C++ (d3d12_internal.hpp)
static const uint kRasterFlagYDown = 1u << 0;
static const uint kRasterFlagDepthGreater = 1u << 1;
static const uint kRasterFlagDepthZeroToOne = 1u << 2;
static const uint kRasterFlagClipDepthRange = 1u << 3;
static const uint kRasterFlagTopLeft = 1u << 4;
static const uint kRasterFlagClipWNegative = 1u << 5;
static const uint kRasterFlagClipWMatrixSign = 1u << 6;
static const uint kRasterFlagRayPlane = 1u << 7;
static const uint kRasterFlagClipNearPlane = 1u << 8;
static const uint kRasterFlagUseProjVerts = 1u << 9;
static const uint kRasterFlagPeelPrevKey = 1u << 10;

float bsel(bool cond, float t_val, float f_val)
{
  return asfloat(cond ? asuint(t_val) : asuint(f_val));
}

float2 bsel2(bool cond, float2 t_val, float2 f_val)
{
  return float2(bsel(cond, t_val.x, f_val.x), bsel(cond, t_val.y, f_val.y));
}

float3 bsel3(bool cond, float3 t_val, float3 f_val)
{
  return float3(
      bsel(cond, t_val.x, f_val.x),
      bsel(cond, t_val.y, f_val.y),
      bsel(cond, t_val.z, f_val.z));
}

float4 bsel4(bool cond, float4 t_val, float4 f_val)
{
  return float4(
      bsel(cond, t_val.x, f_val.x),
      bsel(cond, t_val.y, f_val.y),
      bsel(cond, t_val.z, f_val.z),
      bsel(cond, t_val.w, f_val.w));
}

float safe_rcp(float x)
{
  return 1.0f / bsel(abs(x) > 1e-20f, x, 1.0f);
}

float2 ndc_to_screen(float2 ndc, uint2 resolution)
{
  return float2(
      (ndc.x + 1.0f) * 0.5f * (float)resolution.x - 0.5f,
      (ndc.y + 1.0f) * 0.5f * (float)resolution.y - 0.5f);
}

float2 ndc_to_viewport_screen(float2 ndc, uint4 vp, float2 sample_off, bool y_down)
{
  float sx = (float)vp.x + (ndc.x + 1.0f) * 0.5f * (float)vp.z - sample_off.x;
  float ny = bsel(y_down, (1.0f - ndc.y) * 0.5f, (ndc.y + 1.0f) * 0.5f);
  float sy = (float)vp.y + ny * (float)vp.w - sample_off.y;
  return float2(sx, sy);
}

float2 pixel_to_ndc(uint pi, uint pj, uint4 vp, float2 sample_off, bool y_down)
{
  float lx = (float)((int)pi - (int)vp.x) + sample_off.x;
  float ly = (float)((int)pj - (int)vp.y) + sample_off.y;
  float ndc_x = 2.0f * lx / (float)vp.z - 1.0f;
  float ndc_y = bsel(y_down, 1.0f - 2.0f * ly / (float)vp.w, 2.0f * ly / (float)vp.w - 1.0f);
  return float2(ndc_x, ndc_y);
}

bool is_valid_clip_w(float cw, uint raster_flags, float m11)
{
  bool is_mat_sign = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
  bool is_neg = (raster_flags & kRasterFlagClipWNegative) != 0u;
  bool abs_mode = is_mat_sign & (m11 == 0.0f);
  float mul_s = bsel(is_mat_sign, -m11, bsel(is_neg, -1.0f, 1.0f));
  float test_v = bsel(abs_mode, abs(cw) - 1e-12f, cw * mul_s);
  return test_v > 0.0f;
}

float near_plane_dist(float4 c, uint raster_flags, float m11, float near_w_eps)
{
  bool is_mat_sign = (raster_flags & kRasterFlagClipWMatrixSign) != 0u;
  bool is_neg = (raster_flags & kRasterFlagClipWNegative) != 0u;
  float mat_d = bsel(m11 == 0.0f, 1.0f, c.z - m11 * c.w);
  float std_d = bsel(is_neg, -c.w, c.w) - near_w_eps;
  return bsel(is_mat_sign, mat_d, std_d);
}

bool top_left_edge_ok(
    uint va,
    uint vb,
    float2 sa,
    float2 sb,
    float qx,
    float qy,
    float sgn,
    float y_sign)
{
  bool canon = (va < vb);
  float2 ea = bsel2(canon, sa, sb);
  float2 ed = bsel2(canon, sb - sa, sa - sb);
  float dir = bsel(canon, 1.0f, -1.0f) * sgn;
  float f = dir * ((qx - ea.x) * ed.y - (qy - ea.y) * ed.x);
  float nx = sgn * (sb.y - sa.y);
  float ny_down = y_sign * sgn * (sb.x - sa.x);
  bool tie = (nx > 0.0f) | ((nx == 0.0f) & (ny_down > 0.0f));
  return (f > 0.0f) | ((f == 0.0f) & tie);
}

bool top_left_inside_edge(
    uint va,
    uint vb,
    float2 sa,
    float2 sb,
    float qx,
    float qy,
    float sgn,
    bool y_down)
{
  return top_left_edge_ok(va, vb, sa, sb, qx, qy, sgn, bsel(y_down, -1.0f, 1.0f));
}

// Order-preserving float -> uint encoding (handles negative NDC depths safely).
uint float_to_ordered_uint(float f)
{
  uint u = asuint(f);
  uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

float ordered_uint_to_float(uint u)
{
  uint mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return asfloat(u ^ mask);
}

uint encode_depth_u32(float ndc_z, bool depth_greater)
{
  uint u = float_to_ordered_uint(ndc_z);
  return depth_greater ? ~u : u;
}

float decode_depth_f32(uint enc, bool depth_greater)
{
  return ordered_uint_to_float(depth_greater ? ~enc : enc);
}

bool ray_for_pixel_ndc(
    float2 ndc,
    float4x4 ndc_to_world,
    out float3 ray_org,
    out float3 ray_dir)
{
  float4 base = ndc.x * ndc_to_world[0] + ndc.y * ndc_to_world[1] + ndc_to_world[3];
  float4 dz = ndc_to_world[2];
  float4 c0 = base + dz;
  float4 c1 = base - dz;
  if ((abs(c0.w) <= 1e-12f) | (abs(c1.w) <= 1e-12f))
  {
    ray_org = float3(0.0f, 0.0f, 0.0f);
    ray_dir = float3(0.0f, 0.0f, 0.0f);
    return false;
  }
  ray_org = c0.xyz / c0.w;
  ray_dir = (c1.xyz / c1.w) - ray_org;
  return true;
}

bool ray_for_pixel_ndc_fast(
    float2 ndc,
    float4x4 ndc_to_world,
    out float3 ray_org,
    out float3 ray_dir)
{
  return ray_for_pixel_ndc(ndc, ndc_to_world, ray_org, ray_dir);
}

bool ray_tri_plane_intersect(
    float3 p0,
    float3 p1,
    float3 p2,
    float3 ray_org,
    float3 ray_dir,
    out float out_t,
    out float out_u,
    out float out_v)
{
  float3 e1 = p1 - p0;
  float3 e2 = p2 - p0;
  float3 pvec = cross(ray_dir, e2);
  float det = dot(e1, pvec);
  if (abs(det) <= 1e-12f)
  {
    out_t = 0.0f;
    out_u = 0.0f;
    out_v = 0.0f;
    return false;
  }
  float inv_det = 1.0f / det;
  float3 s = ray_org - p0;
  out_u = dot(s, pvec) * inv_det;
  float3 qvec = cross(s, e1);
  out_v = dot(ray_dir, qvec) * inv_det;
  out_t = dot(e2, qvec) * inv_det;
  return isfinite(out_t) & isfinite(out_u) & isfinite(out_v);
}

bool ray_for_pixel_ndc_branchless(
    float2 ndc,
    float4x4 ndc_to_world,
    out float3 ray_org,
    out float3 ray_dir)
{
  float4 c0 = mul(float4(ndc.x, ndc.y, 1.0f, 1.0f), ndc_to_world);
  float4 c1 = mul(float4(ndc.x, ndc.y, -1.0f, 1.0f), ndc_to_world);
  bool ok = (abs(c0.w) > 1e-12f) & (abs(c1.w) > 1e-12f);
  float iw0 = 1.0f / bsel(ok, c0.w, 1.0f);
  float iw1 = 1.0f / bsel(ok, c1.w, 1.0f);
  float3 org = c0.xyz * iw0;
  float3 dir = (c1.xyz * iw1) - org;
  ray_org = bsel3(ok, org, float3(0.0f, 0.0f, 0.0f));
  ray_dir = bsel3(ok, dir, float3(0.0f, 0.0f, 0.0f));
  return ok;
}

bool ray_tri_plane_intersect_branchless(
    float3 p0,
    float3 p1,
    float3 p2,
    float3 ray_org,
    float3 ray_dir,
    out float out_t,
    out float out_u,
    out float out_v)
{
  float3 e1 = p1 - p0;
  float3 e2 = p2 - p0;
  float3 pvec = cross(ray_dir, e2);
  float det = dot(e1, pvec);
  bool det_ok = abs(det) > 1e-12f;
  float inv_det = 1.0f / bsel(det_ok, det, 1.0f);
  float3 s = ray_org - p0;
  float u = dot(s, pvec) * inv_det;
  float3 qvec = cross(s, e1);
  float v = dot(ray_dir, qvec) * inv_det;
  float t = dot(e2, qvec) * inv_det;
  bool ok = det_ok & isfinite(t) & isfinite(u) & isfinite(v);
  out_t = bsel(ok, t, 0.0f);
  out_u = bsel(ok, u, 0.0f);
  out_v = bsel(ok, v, 0.0f);
  return ok;
}

bool ray_tri_plane_intersect_bwd(
    float3 p0,
    float3 p1,
    float3 p2,
    float3 ray_org,
    float3 ray_dir,
    float dL_dt,
    float dL_du,
    float dL_dv,
    out float3 out_d_p0,
    out float3 out_d_p1,
    out float3 out_d_p2)
{
  float3 e1 = p1 - p0;
  float3 e2 = p2 - p0;
  float3 c_u = cross(ray_dir, e2);
  float det = dot(e1, c_u);
  if (abs(det) <= 1e-12f)
  {
    out_d_p0 = float3(0.0f, 0.0f, 0.0f);
    out_d_p1 = float3(0.0f, 0.0f, 0.0f);
    out_d_p2 = float3(0.0f, 0.0f, 0.0f);
    return false;
  }
  float inv_det = 1.0f / det;
  float3 s = ray_org - p0;
  float u = dot(s, c_u) * inv_det;
  float3 qvec = cross(s, e1);
  float v = dot(ray_dir, qvec) * inv_det;
  float b0 = 1.0f - u - v;

  float3 n = cross(e1, e2);
  float3 c_v = cross(e1, ray_dir);
  float3 lambda = (dL_dt * n + dL_du * c_u + dL_dv * c_v) * inv_det;

  out_d_p0 = -b0 * lambda;
  out_d_p1 = -u * lambda;
  out_d_p2 = -v * lambda;
  return true;
}

bool ray_tri_plane_intersect_bwd_uv(
    float3 p0,
    float3 p1,
    float3 p2,
    float3 ray_dir,
    float u,
    float v,
    float dL_dt,
    float dL_du,
    float dL_dv,
    out float3 out_d_p0,
    out float3 out_d_p1,
    out float3 out_d_p2)
{
  float3 e1 = p1 - p0;
  float3 e2 = p2 - p0;
  float3 c_u = cross(ray_dir, e2);
  float det = dot(e1, c_u);
  if (abs(det) <= 1e-12f)
  {
    out_d_p0 = float3(0.0f, 0.0f, 0.0f);
    out_d_p1 = float3(0.0f, 0.0f, 0.0f);
    out_d_p2 = float3(0.0f, 0.0f, 0.0f);
    return false;
  }
  float inv_det = 1.0f / det;
  float b0 = 1.0f - u - v;
  float3 c_v = cross(e1, ray_dir);
  float3 n = (dL_dt != 0.0f) ? cross(e1, e2) : float3(0.0f, 0.0f, 0.0f);
  float3 lambda = (dL_dt * n + dL_du * c_u + dL_dv * c_v) * inv_det;
  out_d_p0 = -b0 * lambda;
  out_d_p1 = -u * lambda;
  out_d_p2 = -v * lambda;
  return true;
}

// Lock-free CAS-based float atomic addition on RWStructuredBuffer<uint> (bit-cast float).
void atomicAddFloat(RWStructuredBuffer<uint> buf, uint idx, float value)
{
  if (value == 0.0f || !isfinite(value))
    return;

  uint expected = buf[idx];
  [allow_uav_condition]
  while (true)
  {
    uint desired = asuint(asfloat(expected) + value);
    uint original;
    InterlockedCompareExchange(buf[idx], expected, desired, original);
    if (original == expected)
      break;
    expected = original;
  }
}

void atomicAddFloat3(RWStructuredBuffer<uint> buf, uint vtx_idx, float3 value)
{
  uint base = 3u * vtx_idx;
  atomicAddFloat(buf, base + 0u, value.x);
  atomicAddFloat(buf, base + 1u, value.y);
  atomicAddFloat(buf, base + 2u, value.z);
}

float vec4_at(float4 v, uint c)
{
  return (c == 0u) ? v.x : ((c == 1u) ? v.y : ((c == 2u) ? v.z : v.w));
}

void vec4_set(inout float4 v, uint c, float val)
{
  v.x = (c == 0u) ? val : v.x;
  v.y = (c == 1u) ? val : v.y;
  v.z = (c == 2u) ? val : v.z;
  v.w = (c == 3u) ? val : v.w;
}

// Posted SM 6.6 64-bit hardware InterlockedAdd accumulator with single fixed-point tier (2^43)
// and CAS fallback only outside [1e-9, 256]. Zero L2 return waits / CAS retries.
// Returns 0 when absorbed into i64_buf, or value when a cold float CAS fallback is required.
float addGradFixed64Rem(
    RWStructuredBuffer<int64_t> i64_buf,
    uint idx,
    float value)
{
  if (value == 0.0f || !isfinite(value))
    return 0.0f;
  float abs_v = abs(value);
  if (abs_v >= 1.0e-9f && abs_v <= 256.0f)
  {
    // Avoid float->int64 fptosi instructions; unpack the 24-bit IEEE-754 mantissa via integer shifts.
    // scale = 2^43 -> |value| * 2^43 = mant32 * 2^(exp_bits - 127 - 23 + 43) = mant32 * 2^(exp_bits - 107).
    uint u = asuint(value);
    int s = (int)((u >> 23) & 0xFFu) - 107;
    uint mant32 = (u & 0x7FFFFFu) | 0x800000u;
    uint64_t mag = (s >= 0)
        ? ((uint64_t)mant32 << (uint)s)
        : (uint64_t)((mant32 + (1u << ((uint)(-s) - 1u))) >> (uint)(-s));
    int64_t q = ((u & 0x80000000u) != 0u) ? -(int64_t)mag : (int64_t)mag;
    if (q != 0)
      InterlockedAdd(i64_buf[idx], q);
    return 0.0f;
  }
  return value;
}

void atomicAddGradFixed64(
    RWStructuredBuffer<int64_t> i64_buf,
    RWStructuredBuffer<uint> f32_buf,
    uint idx,
    float value)
{
  float rem = addGradFixed64Rem(i64_buf, idx, value);
  if (rem != 0.0f)
    atomicAddFloat(f32_buf, idx, rem);
}

void atomicAddGradFixed64_3(
    RWStructuredBuffer<int64_t> i64_buf,
    RWStructuredBuffer<uint> f32_buf,
    uint vtx_idx,
    float3 value)
{
  uint base = 3u * vtx_idx;
  atomicAddGradFixed64(i64_buf, f32_buf, base + 0u, value.x);
  atomicAddGradFixed64(i64_buf, f32_buf, base + 1u, value.y);
  atomicAddGradFixed64(i64_buf, f32_buf, base + 2u, value.z);
}

// Emits a triangle's 3 position gradients with scalar posted i64 atomics and cold float CAS fallback,
// avoiding local stack array allocations in DXIL.
void atomicAddGradFixed64_Tri3(
    RWStructuredBuffer<int64_t> i64_buf,
    RWStructuredBuffer<uint> f32_buf,
    uint i0,
    uint i1,
    uint i2,
    float3 g0,
    float3 g1,
    float3 g2)
{
  uint idx0 = 3u * i0 + 0u;
  uint idx1 = 3u * i0 + 1u;
  uint idx2 = 3u * i0 + 2u;
  uint idx3 = 3u * i1 + 0u;
  uint idx4 = 3u * i1 + 1u;
  uint idx5 = 3u * i1 + 2u;
  uint idx6 = 3u * i2 + 0u;
  uint idx7 = 3u * i2 + 1u;
  uint idx8 = 3u * i2 + 2u;

  float rem0 = addGradFixed64Rem(i64_buf, idx0, g0.x);
  float rem1 = addGradFixed64Rem(i64_buf, idx1, g0.y);
  float rem2 = addGradFixed64Rem(i64_buf, idx2, g0.z);
  float rem3 = addGradFixed64Rem(i64_buf, idx3, g1.x);
  float rem4 = addGradFixed64Rem(i64_buf, idx4, g1.y);
  float rem5 = addGradFixed64Rem(i64_buf, idx5, g1.z);
  float rem6 = addGradFixed64Rem(i64_buf, idx6, g2.x);
  float rem7 = addGradFixed64Rem(i64_buf, idx7, g2.y);
  float rem8 = addGradFixed64Rem(i64_buf, idx8, g2.z);

  bool any_rem = (rem0 != 0.0f) || (rem1 != 0.0f) || (rem2 != 0.0f) ||
                 (rem3 != 0.0f) || (rem4 != 0.0f) || (rem5 != 0.0f) ||
                 (rem6 != 0.0f) || (rem7 != 0.0f) || (rem8 != 0.0f);
  if (any_rem)
  {
    [loop] for (uint k = 0u; k < 9u; ++k)
    {
      float r = (k == 0u) ? rem0 : (k == 1u) ? rem1 : (k == 2u) ? rem2 :
                (k == 3u) ? rem3 : (k == 4u) ? rem4 : (k == 5u) ? rem5 :
                (k == 6u) ? rem6 : (k == 7u) ? rem7 : rem8;
      if (r != 0.0f)
      {
        uint idx = (k < 3u) ? (3u * i0 + k) : ((k < 6u) ? (3u * i1 + (k - 3u)) : (3u * i2 + (k - 6u)));
        atomicAddFloat(f32_buf, idx, r);
      }
    }
  }
}

uint countbits4(uint4 mask)
{
  return countbits(mask.x) + countbits(mask.y) + countbits(mask.z) + countbits(mask.w);
}

uint ballot_first_bit(uint4 mask)
{
  if (mask.x != 0u) return firstbitlow(mask.x);
  if (mask.y != 0u) return 32u + firstbitlow(mask.y);
  if (mask.z != 0u) return 64u + firstbitlow(mask.z);
  return 96u + firstbitlow(mask.w);
}

uint ballot_last_bit(uint4 mask)
{
  if (mask.w != 0u) return 96u + firstbithigh(mask.w);
  if (mask.z != 0u) return 64u + firstbithigh(mask.z);
  if (mask.y != 0u) return 32u + firstbithigh(mask.y);
  return firstbithigh(mask.x);
}

// Detects wave locality without non-uniform WaveReadLaneAt or uint4 dynamic indexing.
bool should_wave_peel(uint tri)
{
  uint4 act_m = WaveActiveBallot(true);
  uint n_act = countbits4(act_m);
  uint first_tri = WaveReadLaneFirst(tri);
  uint4 first_m = WaveActiveBallot(tri == first_tri);
  uint last_lane = ballot_last_bit(act_m);
  uint last_tri = WaveReadLaneAt(tri, last_lane);
  uint4 last_m = WaveActiveBallot(tri == last_tri);
  return (countbits4(first_m) * 4u >= n_act) || (countbits4(last_m) * 4u >= n_act);
}

void compute_scanline_span(
    int ixmin,
    int ixmax,
    float u_row,
    float v_row,
    float du_dx,
    float dv_dx,
    float neg_edge_eps,
    out int out_xmin,
    out int out_xmax)
{
  if (ixmax - ixmin < 4)
  {
    out_xmin = ixmin;
    out_xmax = ixmax;
    return;
  }
  float b0_row = 1.0f - u_row - v_row;
  float db0_dx = -(du_dx + dv_dx);
  float max_dx = (float)(ixmax - ixmin);
  float dx_lo = 0.0f;
  float dx_hi = max_dx;
  if (du_dx > 1e-4f)
    dx_lo = max(dx_lo, (neg_edge_eps - u_row) / du_dx);
  else if (du_dx < -1e-4f)
    dx_hi = min(dx_hi, (neg_edge_eps - u_row) / du_dx);
  if (dv_dx > 1e-4f)
    dx_lo = max(dx_lo, (neg_edge_eps - v_row) / dv_dx);
  else if (dv_dx < -1e-4f)
    dx_hi = min(dx_hi, (neg_edge_eps - v_row) / dv_dx);
  if (db0_dx > 1e-4f)
    dx_lo = max(dx_lo, (neg_edge_eps - b0_row) / db0_dx);
  else if (db0_dx < -1e-4f)
    dx_hi = min(dx_hi, (neg_edge_eps - b0_row) / db0_dx);
  dx_lo = clamp(dx_lo, 0.0f, max_dx + 2.0f);
  dx_hi = clamp(dx_hi, -2.0f, max_dx);
  out_xmin = max(ixmin, ixmin + (int)floor(dx_lo) - 1);
  out_xmax = min(ixmax, ixmin + (int)ceil(dx_hi) + 1);
}

bool clip_triangle_sub_branchless(
    float4 c0, float4 c1, float4 c2,
    uint3 orig_ids,
    float d0, float d1, float d2,
    uint sub_idx,
    out float4 oa, out float4 ob, out float4 oc,
    out float3 ba, out float3 bb, out float3 bc,
    out uint3 out_tl_ids)
{
  float3 b0 = float3(1.0f, 0.0f, 0.0f);
  float3 b1 = float3(0.0f, 1.0f, 0.0f);
  float3 b2 = float3(0.0f, 0.0f, 1.0f);

  uint mask = ((d0 >= 0.0f) ? 1u : 0u) |
              ((d1 >= 0.0f) ? 2u : 0u) |
              ((d2 >= 0.0f) ? 4u : 0u);

  bool all_in = (mask == 7u);
  bool one_in = (mask == 1u) | (mask == 2u) | (mask == 4u);
  bool two_in = (mask == 3u) | (mask == 5u) | (mask == 6u);

  bool r1 = (mask == 2u) | (mask == 6u);
  bool r2 = (mask == 4u) | (mask == 5u);

  float4 ca = bsel4(r1, c1, bsel4(r2, c2, c0));
  float4 cb = bsel4(r1, c2, bsel4(r2, c0, c1));
  float4 cc = bsel4(r1, c0, bsel4(r2, c1, c2));
  float3 qa = bsel3(r1, b1, bsel3(r2, b2, b0));
  float3 qb = bsel3(r1, b2, bsel3(r2, b0, b1));
  float3 qc = bsel3(r1, b0, bsel3(r2, b1, b2));
  uint ia = r1 ? orig_ids.y : (r2 ? orig_ids.z : orig_ids.x);
  uint ib = r1 ? orig_ids.z : (r2 ? orig_ids.x : orig_ids.y);
  float  da = bsel(r1, d1, bsel(r2, d2, d0));
  float  db = bsel(r1, d2, bsel(r2, d0, d1));
  float  dc = bsel(r1, d0, bsel(r2, d1, d2));

  float denom_ab = da - db;
  bool nz_ab = denom_ab != 0.0f;
  float t_ab = bsel(nz_ab, da / bsel(nz_ab, denom_ab, 1.0f), 0.0f);
  float denom_bc = db - dc;
  bool nz_bc = denom_bc != 0.0f;
  float t_bc = bsel(nz_bc, db / bsel(nz_bc, denom_bc, 1.0f), 0.0f);
  float denom_ac = da - dc;
  bool nz_ac = denom_ac != 0.0f;
  float t_ac = bsel(nz_ac, da / bsel(nz_ac, denom_ac, 1.0f), 0.0f);

  float4 m_ab = ca + t_ab * (cb - ca);
  float3 b_ab = qa + t_ab * (qb - qa);
  float4 m_bc = cb + t_bc * (cc - cb);
  float3 b_bc = qb + t_bc * (qc - qb);
  float4 m_ac = ca + t_ac * (cc - ca);
  float3 b_ac = qa + t_ac * (qc - qa);

  bool use_second = two_in & (sub_idx == 1u);
  oa = bsel4(all_in, c0, ca);
  ba = bsel3(all_in, b0, qa);
  ob = bsel4(all_in, c1, bsel4(one_in, m_ab, bsel4(use_second, m_bc, cb)));
  bb = bsel3(all_in, b1, bsel3(one_in, b_ab, bsel3(use_second, b_bc, qb)));
  oc = bsel4(all_in, c2, bsel4(use_second, m_ac, bsel4(one_in, m_ac, m_bc)));
  bc = bsel3(all_in, b2, bsel3(use_second, b_ac, bsel3(one_in, b_ac, b_bc)));

  // Preserve original vertex IDs on unclipped edges while ensuring the internal quad-split
  // diagonal (oc->oa in sub 0 vs oa->ob in sub 1) canonicalizes identically on both halves.
  out_tl_ids.x = all_in ? orig_ids.x : ia;
  out_tl_ids.y = all_in ? orig_ids.y : (one_in ? 0xFFFFFFFEu : (use_second ? 0xFFFFFFFEu : ib));
  out_tl_ids.z = all_in ? orig_ids.z : (use_second ? 0xFFFFFFFFu : (one_in ? 0xFFFFFFFFu : 0xFFFFFFFEu));

  return ((all_in | one_in) & (sub_idx == 0u)) | (two_in & (sub_idx < 2u));
}

bool clip_triangle_sub_branchless(
    float4 c0, float4 c1, float4 c2,
    float d0, float d1, float d2,
    uint sub_idx,
    out float4 oa, out float4 ob, out float4 oc,
    out float3 ba, out float3 bb, out float3 bc)
{
  uint3 dummy_ids;
  return clip_triangle_sub_branchless(
      c0, c1, c2, uint3(0u, 1u, 2u), d0, d1, d2, sub_idx,
      oa, ob, oc, ba, bb, bc, dummy_ids);
}

#endif // BARYGRAD_COMMON_HLSLI
