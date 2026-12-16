#pragma once

#include "barygrad/d3d12/buffer.hpp"
#include "barygrad/d3d12/context.hpp"
#include "barygrad/d3d12/ops.hpp"
#include "barygrad/types.hpp"
#include "core/validation_internal.hpp"

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <span>
#include <string>
#include <string_view>

namespace barygrad::d3d12::detail
{

using Microsoft::WRL::ComPtr;

// Shared root parameter indices for all compute shaders:
// 0: CBV (b0)
// 1..6: SRV (t0..t5)
// 7..10: UAV (u0..u3)
inline constexpr UINT kRootCbv0 = 0;
inline constexpr UINT kRootSrv0 = 1;
inline constexpr UINT kRootSrv1 = 2;
inline constexpr UINT kRootSrv2 = 3;
inline constexpr UINT kRootSrv3 = 4;
inline constexpr UINT kRootSrv4 = 5;
inline constexpr UINT kRootSrv5 = 6;
inline constexpr UINT kRootUav0 = 7;
inline constexpr UINT kRootUav1 = 8;
inline constexpr UINT kRootUav2 = 9;
inline constexpr UINT kRootUav3 = 10;
inline constexpr UINT kRootParamCount = 11;

enum class ShaderId : std::size_t
{
  ProjectVertices = 0,
  ProjectVerticesGeneral,
  RasterizeDepthId,
  RasterizeDepthIdClip,
  RasterizeDepthIdRay,
  RasterizeDepthIdProj,
  RasterizeGeom,
  RasterizeGeomClip,
  RasterizeGeomRay,
  RasterizeGeomInterp,
  RasterizeBwd,
  InterpRasterBwd,
  AntialiasInterpRasterBwd,
  InterpolateRasterizeBwd,
  InterpolateFwd,
  InterpolateBwd,
  AntialiasFwd,
  AntialiasLossFwd,
  AntialiasBwd,
  EdgeGradBwd,
  ExtractGeomChannel,
  ExtractSilhouette,
  TextureFwd,
  TextureBwd,
  LossMse,
  VertexUpdate,
  BufferFillU32,
  ClipWBwd,
  CountForeground,
  LossGeneral,
  LaplacianMul,
  TriNormalsFwd,
  TriNormalsBwd,
  NormalRegFwdBwd,
  NormalRegGatherBwd,
  ResolveGradI64,
  UniformAdamReduce,
  UniformAdamStepState,
  UniformAdamApply,
  VertexAreas,
  VertexRadiiFromAreas,
  ElasticFilterBrute,
  ElasticBboxReduce,
  ElasticMortonKeys,
  RadixHistogram,
  RadixScan,
  RadixScatter,
  ElasticGatherSources,
  ElasticLbvhBuild,
  ElasticLbvhMoments,
  ElasticEvalBh,
  ElasticEvalFmm,
  Count
};

inline constexpr uint32_t kRasterFlagYDown = 1u << 0;
inline constexpr uint32_t kRasterFlagDepthGreater = 1u << 1;
inline constexpr uint32_t kRasterFlagDepthZeroToOne = 1u << 2;
inline constexpr uint32_t kRasterFlagClipDepthRange = 1u << 3;
inline constexpr uint32_t kRasterFlagTopLeft = 1u << 4;
inline constexpr uint32_t kRasterFlagClipWNegative = 1u << 5;
inline constexpr uint32_t kRasterFlagClipWMatrixSign = 1u << 6;
inline constexpr uint32_t kRasterFlagRayPlane = 1u << 7;
inline constexpr uint32_t kRasterFlagClipNearPlane = 1u << 8;
inline constexpr uint32_t kRasterFlagUseProjVerts = 1u << 9;

[[nodiscard]] inline uint32_t encode_raster_flags(const RasterizeOptions &opts) noexcept
{
  uint32_t flags = 0u;
  if (opts.y_direction == YDirection::Down)
    flags |= kRasterFlagYDown;
  if (opts.depth_compare == DepthCompare::Greater)
    flags |= kRasterFlagDepthGreater;
  if (opts.depth_mapping == DepthMapping::ZeroToOne)
    flags |= kRasterFlagDepthZeroToOne;
  if (opts.clip_depth_range)
    flags |= kRasterFlagClipDepthRange;
  if (opts.fill_rule == FillRule::TopLeft)
    flags |= kRasterFlagTopLeft;
  if (opts.clip_w_mode == ClipWMode::Negative)
    flags |= kRasterFlagClipWNegative;
  else if (opts.clip_w_mode == ClipWMode::MatrixSign)
    flags |= kRasterFlagClipWMatrixSign;
  if (opts.geometry_mode == GeometryMode::RayPlane)
    flags |= kRasterFlagRayPlane;
  if (opts.clip_near_plane)
    flags |= kRasterFlagClipNearPlane;
  return flags;
}

[[nodiscard]] inline ShaderId select_raster_depth_shader(const RasterizeOptions &opts) noexcept
{
  if (opts.geometry_mode == GeometryMode::RayPlane)
    return ShaderId::RasterizeDepthIdRay;
  if (opts.clip_near_plane || opts.fill_rule == FillRule::TopLeft)
    return ShaderId::RasterizeDepthIdClip;
  return ShaderId::RasterizeDepthId;
}

[[nodiscard]] inline ShaderId select_raster_geom_shader(const RasterizeOptions &opts) noexcept
{
  if (opts.geometry_mode == GeometryMode::RayPlane)
    return ShaderId::RasterizeGeomRay;
  if (opts.clip_near_plane)
    return ShaderId::RasterizeGeomClip;
  return ShaderId::RasterizeGeom;
}

[[nodiscard]] inline uint32_t float_to_ordered_uint_host(float f) noexcept
{
  const uint32_t u = std::bit_cast<uint32_t>(f);
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

[[nodiscard]] inline uint32_t encode_depth_u32_host(float depth, DepthCompare cmp) noexcept
{
  const uint32_t u = float_to_ordered_uint_host(depth);
  return (cmp == DepthCompare::Greater) ? ~u : u;
}

[[nodiscard]] inline bool viewports_cover_canvas(std::span<const Viewport> vps, Resolution res) noexcept
{
  if (!res.valid())
    return false;
  uint64_t area = 0;
  for (const auto &vp : vps)
  {
    if (vp.width <= 0 || vp.height <= 0)
      return false;
    area += static_cast<uint64_t>(vp.width) * static_cast<uint64_t>(vp.height);
  }
  return area == static_cast<uint64_t>(res.num_pixels());
}

struct GpuBuffer
{
  ComPtr<ID3D12Resource> resource;
  D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
  UINT64 size_bytes = 0;
  void *mapped = nullptr;

  [[nodiscard]] D3D12_GPU_VIRTUAL_ADDRESS gpu_va() const noexcept
  {
    return resource ? resource->GetGPUVirtualAddress() : 0;
  }
};

[[nodiscard]] inline Error make_hr_error(std::string_view context, HRESULT hr)
{
  return Error{
      ErrorCode::DeviceError,
      std::format("{}: HRESULT 0x{:08X}", context, static_cast<uint32_t>(hr))};
}

[[nodiscard]] inline UINT64 align_up(UINT64 value, UINT64 alignment) noexcept
{
  return (value + alignment - 1) & ~(alignment - 1);
}

[[nodiscard]] inline Result<GpuBuffer> create_buffer(
    ID3D12Device *device,
    UINT64 size_bytes,
    D3D12_HEAP_TYPE heap_type,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_RESOURCE_STATES initial_state)
{
  const UINT64 alloc_size = size_bytes < 4 ? 4 : size_bytes;

  D3D12_HEAP_PROPERTIES heap_props{};
  heap_props.Type = heap_type;

  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = alloc_size;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = flags;

  GpuBuffer buf{};
  buf.state = initial_state;
  buf.size_bytes = alloc_size;

  const HRESULT hr = device->CreateCommittedResource(
      &heap_props,
      D3D12_HEAP_FLAG_NONE,
      &desc,
      initial_state,
      nullptr,
      IID_PPV_ARGS(&buf.resource));
  if (FAILED(hr))
  {
    const HRESULT removed = device->GetDeviceRemovedReason();
    std::string msg = std::format(
        "CreateCommittedResource({} bytes, heap={}) failed: HRESULT 0x{:08X}",
        alloc_size,
        static_cast<int>(heap_type),
        static_cast<uint32_t>(hr));
    if (hr == E_OUTOFMEMORY)
      msg += " (out of GPU memory)";
    if (removed != S_OK)
      msg += std::format(" (device removed reason: 0x{:08X})", static_cast<uint32_t>(removed));
    return std::unexpected(Error{ErrorCode::DeviceError, std::move(msg)});
  }

  return buf;
}

[[nodiscard]] inline Result<GpuBuffer> create_default_uav_buffer(ID3D12Device *device, UINT64 size_bytes)
{
  return create_buffer(
      device,
      size_bytes,
      D3D12_HEAP_TYPE_DEFAULT,
      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
      D3D12_RESOURCE_STATE_COMMON);
}

[[nodiscard]] inline Result<void> write_upload_buffer(
    GpuBuffer &buf,
    const void *data,
    UINT64 size_bytes,
    UINT64 zero_pad_to = 0)
{
  if (size_bytes == 0 && zero_pad_to == 0)
    return {};
  void *mapped = nullptr;
  D3D12_RANGE read_range{0, 0};
  const HRESULT hr = buf.resource->Map(0, &read_range, &mapped);
  if (FAILED(hr))
    return std::unexpected(make_hr_error("Upload buffer Map failed", hr));
  if (zero_pad_to > size_bytes)
    std::memset(mapped, 0, static_cast<std::size_t>(zero_pad_to));
  if (data != nullptr && size_bytes > 0)
    std::memcpy(mapped, data, static_cast<std::size_t>(size_bytes));
  buf.resource->Unmap(0, nullptr);
  return {};
}

[[nodiscard]] inline Result<GpuBuffer> create_upload_buffer(
    ID3D12Device *device,
    const void *data,
    UINT64 size_bytes)
{
  auto buf = create_buffer(
      device,
      size_bytes,
      D3D12_HEAP_TYPE_UPLOAD,
      D3D12_RESOURCE_FLAG_NONE,
      D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!buf)
    return buf;

  if (auto ok = write_upload_buffer(*buf, data, size_bytes); !ok)
    return std::unexpected(ok.error());
  return buf;
}

[[nodiscard]] inline Result<GpuBuffer> create_cbv_buffer(
    ID3D12Device *device,
    const void *data,
    UINT64 size_bytes)
{
  const UINT64 aligned = align_up(size_bytes, 256);
  auto buf = create_buffer(
      device,
      aligned,
      D3D12_HEAP_TYPE_UPLOAD,
      D3D12_RESOURCE_FLAG_NONE,
      D3D12_RESOURCE_STATE_GENERIC_READ);
  if (!buf)
    return buf;

  if (auto ok = write_upload_buffer(*buf, data, size_bytes, aligned); !ok)
    return std::unexpected(ok.error());
  return buf;
}

[[nodiscard]] inline Result<GpuBuffer> create_readback_buffer(ID3D12Device *device, UINT64 size_bytes)
{
  return create_buffer(
      device,
      size_bytes,
      D3D12_HEAP_TYPE_READBACK,
      D3D12_RESOURCE_FLAG_NONE,
      D3D12_RESOURCE_STATE_COPY_DEST);
}

inline void transition(ID3D12GraphicsCommandList *cmd, GpuBuffer &buf, D3D12_RESOURCE_STATES target_state)
{
  if (!buf.resource || buf.state == target_state)
    return;
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition.pResource = buf.resource.Get();
  barrier.Transition.StateBefore = buf.state;
  barrier.Transition.StateAfter = target_state;
  barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  cmd->ResourceBarrier(1, &barrier);
  buf.state = target_state;
}

inline void uav_barrier(ID3D12GraphicsCommandList *cmd, ID3D12Resource *resource = nullptr)
{
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
  barrier.UAV.pResource = resource;
  cmd->ResourceBarrier(1, &barrier);
}

inline void transition_uav(ID3D12GraphicsCommandList *cmd, GpuBuffer &buf)
{
  if (buf.state == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
  {
    uav_barrier(cmd, buf.resource.Get());
  }
  else
  {
    transition(cmd, buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  }
}

inline void copy_to_default(
    ID3D12GraphicsCommandList *cmd,
    GpuBuffer &dst_default,
    const GpuBuffer &src_upload,
    UINT64 size_bytes)
{
  if (size_bytes == 0)
    return;
  transition(cmd, dst_default, D3D12_RESOURCE_STATE_COPY_DEST);
  cmd->CopyBufferRegion(dst_default.resource.Get(), 0, src_upload.resource.Get(), 0, size_bytes);
}

inline void copy_default_to_default(
    ID3D12GraphicsCommandList *cmd,
    GpuBuffer &dst_default,
    GpuBuffer &src_default,
    UINT64 size_bytes)
{
  if (size_bytes == 0)
    return;
  transition(cmd, src_default, D3D12_RESOURCE_STATE_COPY_SOURCE);
  transition(cmd, dst_default, D3D12_RESOURCE_STATE_COPY_DEST);
  cmd->CopyBufferRegion(dst_default.resource.Get(), 0, src_default.resource.Get(), 0, size_bytes);
}

inline void copy_to_readback(
    ID3D12GraphicsCommandList *cmd,
    GpuBuffer &dst_readback,
    GpuBuffer &src_default,
    UINT64 size_bytes)
{
  if (size_bytes == 0)
    return;
  transition(cmd, src_default, D3D12_RESOURCE_STATE_COPY_SOURCE);
  cmd->CopyBufferRegion(dst_readback.resource.Get(), 0, src_default.resource.Get(), 0, size_bytes);
}

[[nodiscard]] inline Result<void> readback_copy(const GpuBuffer &readback, void *dst, UINT64 size_bytes)
{
  if (size_bytes == 0)
    return {};
  void *mapped = nullptr;
  D3D12_RANGE range{0, static_cast<SIZE_T>(size_bytes)};
  const HRESULT hr = readback.resource->Map(0, &range, &mapped);
  if (FAILED(hr))
    return std::unexpected(make_hr_error("Readback buffer Map failed", hr));
  std::memcpy(dst, mapped, static_cast<std::size_t>(size_bytes));
  D3D12_RANGE empty_write{0, 0};
  readback.resource->Unmap(0, &empty_write);
  return {};
}

inline constexpr UINT kBlockSize1D = 256u;
inline constexpr UINT kMaxGroups1D = 65535u;
[[nodiscard]] inline UINT dispatch_groups_1d_block(std::size_t count, UINT block_size) noexcept
{
  if (count == 0)
    return 0u;
  const std::size_t groups = (count + block_size - 1u) / block_size;
  return static_cast<UINT>(groups > kMaxGroups1D ? kMaxGroups1D : groups);
}

[[nodiscard]] inline UINT dispatch_groups_1d(std::size_t count) noexcept
{
  return dispatch_groups_1d_block(count, kBlockSize1D);
}

[[nodiscard]] inline UINT div_ceil(UINT num, UINT denom) noexcept
{
  return (num + denom - 1) / denom;
}

// Reusable scratch buffer pool owned by Context::Impl to eliminate per-call
// CreateCommittedResource / WDDM allocation overhead in standalone d3d12::* ops.
struct ScratchPool
{
  std::deque<GpuBuffer> upload;
  std::deque<GpuBuffer> default_uav;
  std::deque<GpuBuffer> readback;
  std::deque<GpuBuffer> cbv;
  std::vector<GpuBuffer> retired_buffers;
  std::size_t upload_cursor = 0;
  std::size_t default_cursor = 0;
  std::size_t readback_cursor = 0;
  std::size_t cbv_cursor = 0;

  void reset_cursors() noexcept
  {
    upload_cursor = 0;
    default_cursor = 0;
    readback_cursor = 0;
    cbv_cursor = 0;
    retired_buffers.clear();
  }

  [[nodiscard]] static UINT64 grow_size(UINT64 needed) noexcept
  {
    const UINT64 min_sz = needed < 256 ? 256 : needed;
    return align_up(min_sz, 4096);
  }

  [[nodiscard]] GpuBuffer *acquire_default_uav(ID3D12Device *dev, UINT64 size_bytes)
  {
    const std::size_t idx = default_cursor++;
    if (idx < default_uav.size() && default_uav[idx].size_bytes >= size_bytes)
      return &default_uav[idx];
    auto buf = create_default_uav_buffer(dev, grow_size(size_bytes));
    if (!buf)
      return nullptr;
    if (idx >= default_uav.size())
      default_uav.resize(idx + 1);
    default_uav[idx] = std::move(*buf);
    return &default_uav[idx];
  }

  [[nodiscard]] GpuBuffer *acquire_upload(ID3D12Device *dev, const void *data, UINT64 size_bytes)
  {
    const std::size_t idx = upload_cursor++;
    if (idx >= upload.size() || upload[idx].size_bytes < size_bytes)
    {
      auto buf = create_buffer(
          dev, grow_size(size_bytes), D3D12_HEAP_TYPE_UPLOAD,
          D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
      if (!buf)
        return nullptr;
      D3D12_RANGE read_range{0, 0};
      if (FAILED(buf->resource->Map(0, &read_range, &buf->mapped)))
        return nullptr;
      if (idx >= upload.size())
        upload.resize(idx + 1);
      upload[idx] = std::move(*buf);
    }
    if (data != nullptr && size_bytes > 0)
      std::memcpy(upload[idx].mapped, data, static_cast<std::size_t>(size_bytes));
    return &upload[idx];
  }

  [[nodiscard]] GpuBuffer *acquire_cbv(ID3D12Device *dev, const void *data, UINT64 size_bytes)
  {
    const UINT64 aligned = align_up(size_bytes, 256);
    const std::size_t idx = cbv_cursor++;
    if (idx >= cbv.size() || cbv[idx].size_bytes < aligned)
    {
      auto buf = create_buffer(
          dev, aligned, D3D12_HEAP_TYPE_UPLOAD,
          D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
      if (!buf)
        return nullptr;
      D3D12_RANGE read_range{0, 0};
      if (FAILED(buf->resource->Map(0, &read_range, &buf->mapped)))
        return nullptr;
      if (idx >= cbv.size())
        cbv.resize(idx + 1);
      cbv[idx] = std::move(*buf);
    }
    if (aligned > size_bytes)
      std::memset(cbv[idx].mapped, 0, static_cast<std::size_t>(aligned));
    if (data != nullptr && size_bytes > 0)
      std::memcpy(cbv[idx].mapped, data, static_cast<std::size_t>(size_bytes));
    return &cbv[idx];
  }

  [[nodiscard]] GpuBuffer *acquire_readback(ID3D12Device *dev, UINT64 size_bytes)
  {
    const std::size_t idx = readback_cursor++;
    if (idx < readback.size() && readback[idx].size_bytes >= size_bytes)
      return &readback[idx];
    auto buf = create_readback_buffer(dev, grow_size(size_bytes));
    if (!buf)
      return nullptr;
    if (idx >= readback.size())
      readback.resize(idx + 1);
    readback[idx] = std::move(*buf);
    return &readback[idx];
  }
};

struct alignas(16) HlslMat4
{
  float m[16];
};

[[nodiscard]] inline HlslMat4 to_hlsl_mat4(const Mat4 &in) noexcept
{
  HlslMat4 out{};
  for (int r = 0; r < 4; ++r)
  {
    for (int c = 0; c < 4; ++c)
    {
      out.m[r * 4 + c] = in[static_cast<std::size_t>(c * 4 + r)];
    }
  }
  return out;
}

} // namespace barygrad::d3d12::detail

namespace barygrad::d3d12
{

struct DeviceBuffer::Impl
{
  detail::GpuBuffer gpu;
  std::size_t logical_size_bytes = 0;
  ID3D12Device *owner_device = nullptr;
};

struct Context::Impl
{
  detail::ComPtr<ID3D12Device> device;
  detail::ComPtr<ID3D12CommandQueue> queue;
  detail::ComPtr<ID3D12CommandAllocator> allocator;
  detail::ComPtr<ID3D12GraphicsCommandList> cmd_list;
  detail::ComPtr<ID3D12Fence> fence;
  HANDLE fence_event = nullptr;
  UINT64 fence_value = 0;
  bool is_warp = false;
  AdapterInfo adapter_info{};
  ContextOptions options{};
  bool in_batch = false;
  bool suppress_batch_tdr_flush = false;
  uint64_t batch_work_units = 0;

  detail::ComPtr<ID3D12RootSignature> root_sig;
  std::array<detail::ComPtr<ID3D12PipelineState>, static_cast<std::size_t>(detail::ShaderId::Count)> psos;
  detail::ScratchPool scratch;
  detail::GpuBuffer proj_scratch;
  detail::GpuBuffer grad_accum_0;
  detail::GpuBuffer grad_accum_1;
  bool grad_accum_dirty = false;
  std::shared_ptr<void> elastic_workspace;

  ~Impl()
  {
    if (fence_event != nullptr)
    {
      CloseHandle(fence_event);
      fence_event = nullptr;
    }
  }

  [[nodiscard]] Result<void> begin_commands()
  {
    HRESULT hr = allocator->Reset();
    if (FAILED(hr))
      return std::unexpected(detail::make_hr_error("CommandAllocator::Reset failed", hr));
    hr = cmd_list->Reset(allocator.Get(), nullptr);
    if (FAILED(hr))
      return std::unexpected(detail::make_hr_error("CommandList::Reset failed", hr));
    cmd_list->SetComputeRootSignature(root_sig.Get());
    return {};
  }

  [[nodiscard]] Result<void> submit_and_wait()
  {
    HRESULT hr = cmd_list->Close();
    if (FAILED(hr))
      return std::unexpected(detail::make_hr_error("CommandList::Close failed", hr));

    ID3D12CommandList *lists[] = {cmd_list.Get()};
    queue->ExecuteCommandLists(1, lists);

    ++fence_value;
    hr = queue->Signal(fence.Get(), fence_value);
    if (FAILED(hr))
    {
      grad_accum_dirty = true;
      const HRESULT removed = device->GetDeviceRemovedReason();
      if (removed != S_OK)
        return std::unexpected(detail::make_hr_error("CommandQueue::Signal failed (device removed / TDR)", removed));
      return std::unexpected(detail::make_hr_error("CommandQueue::Signal failed", hr));
    }

    const UINT64 initial_completed = fence->GetCompletedValue();
    if (initial_completed == UINT64_MAX)
    {
      grad_accum_dirty = true;
      const HRESULT removed = device->GetDeviceRemovedReason();
      return std::unexpected(detail::make_hr_error("D3D12 device removed before fence completion (possible TDR)", removed));
    }

    if (initial_completed < fence_value)
    {
      if (!is_warp)
      {
        const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(2000);
        while (fence->GetCompletedValue() < fence_value)
        {
          if (std::chrono::steady_clock::now() >= spin_deadline)
            break;
          YieldProcessor();
        }
      }
      const UINT64 after_spin = fence->GetCompletedValue();
      if (after_spin == UINT64_MAX)
      {
        grad_accum_dirty = true;
        const HRESULT removed = device->GetDeviceRemovedReason();
        return std::unexpected(detail::make_hr_error("D3D12 device removed before fence completion (possible TDR)", removed));
      }
      if (after_spin < fence_value)
      {
        hr = fence->SetEventOnCompletion(fence_value, fence_event);
        if (FAILED(hr))
        {
          grad_accum_dirty = true;
          return std::unexpected(detail::make_hr_error("Fence::SetEventOnCompletion failed", hr));
        }
        WaitForSingleObject(fence_event, INFINITE);
        if (fence->GetCompletedValue() == UINT64_MAX)
        {
          grad_accum_dirty = true;
          const HRESULT removed = device->GetDeviceRemovedReason();
          return std::unexpected(detail::make_hr_error("D3D12 device removed during GPU execution (possible TDR)", removed));
        }
      }
    }

    const HRESULT removed = device->GetDeviceRemovedReason();
    if (FAILED(removed))
    {
      grad_accum_dirty = true;
      return std::unexpected(detail::make_hr_error("D3D12 device removed after execution", removed));
    }

    return {};
  }

  [[nodiscard]] uint64_t auto_tdr_work_limit() const noexcept
  {
    return is_warp ? 8'000'000ULL : 80'000'000ULL;
  }

  [[nodiscard]] Result<void> begin_batch()
  {
    if (in_batch)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "D3D12 batch is already recording"});
    scratch.reset_cursors();
    if (auto ok = begin_commands(); !ok)
      return std::unexpected(ok.error());
    in_batch = true;
    batch_work_units = 0;
    return {};
  }

  [[nodiscard]] Result<void> submit_batch()
  {
    if (!in_batch)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "No active D3D12 batch to submit"});
    in_batch = false;
    batch_work_units = 0;
    return submit_and_wait();
  }

  void abort_batch() noexcept
  {
    if (in_batch)
    {
      cmd_list->Close();
      in_batch = false;
      batch_work_units = 0;
      grad_accum_dirty = true;
    }
  }

  [[nodiscard]] Result<void> maybe_flush_batch_for_tdr(uint64_t work_units)
  {
    if (!in_batch)
      return {};
    if (suppress_batch_tdr_flush)
    {
      batch_work_units += work_units;
      return {};
    }
    const uint64_t limit = auto_tdr_work_limit();
    if (batch_work_units > 0 && work_units <= limit && (batch_work_units + work_units) > limit)
    {
      if (auto ok = submit_and_wait(); !ok)
      {
        in_batch = false;
        batch_work_units = 0;
        return std::unexpected(ok.error());
      }
      scratch.reset_cursors();
      if (auto ok = begin_commands(); !ok)
      {
        in_batch = false;
        batch_work_units = 0;
        return std::unexpected(ok.error());
      }
      batch_work_units = work_units;
    }
    else
    {
      batch_work_units += work_units;
    }
    return {};
  }

  [[nodiscard]] Result<void> fill_u32_mode(
      detail::GpuBuffer &dst,
      UINT64 num_u32,
      uint32_t fill_lo,
      uint32_t fill_hi,
      uint32_t fill_mode)
  {
    if (num_u32 == 0)
      return {};
    if (num_u32 > static_cast<UINT64>(UINT32_MAX))
      return std::unexpected(Error{ErrorCode::InvalidArgument, "fill_u32 element count exceeds uint32 range"});

    struct BufferFillCb
    {
      uint32_t num_u32;
      uint32_t fill_lo;
      uint32_t fill_hi;
      uint32_t fill_mode;
    };
    const BufferFillCb cb{
        static_cast<uint32_t>(num_u32),
        fill_lo,
        fill_hi,
        fill_mode};
    auto *cbuf = scratch.acquire_cbv(device.Get(), &cb, sizeof(cb));
    if (cbuf == nullptr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to acquire BufferFillU32 constant buffer"});

    detail::transition_uav(cmd_list.Get(), dst);
    cmd_list->SetPipelineState(pso(detail::ShaderId::BufferFillU32));
    cmd_list->SetComputeRootConstantBufferView(detail::kRootCbv0, cbuf->gpu_va());
    cmd_list->SetComputeRootUnorderedAccessView(detail::kRootUav0, dst.gpu_va());
    cmd_list->Dispatch(detail::dispatch_groups_1d(static_cast<std::size_t>(num_u32)), 1, 1);
    detail::uav_barrier(cmd_list.Get(), dst.resource.Get());
    return {};
  }

  [[nodiscard]] Result<void> fill_u32(
      detail::GpuBuffer &dst,
      UINT64 num_u32,
      uint32_t fill_lo,
      uint32_t fill_hi = 0,
      bool use_64bit_pair = false)
  {
    return fill_u32_mode(dst, num_u32, fill_lo, fill_hi, use_64bit_pair ? 1u : 0u);
  }

  [[nodiscard]] Result<void> fill_geom_bg(
      detail::GpuBuffer &dst,
      UINT64 num_pixels,
      float bg_depth)
  {
    return fill_u32_mode(dst, num_pixels * 4ULL, 0u, std::bit_cast<uint32_t>(bg_depth), 2u);
  }

  [[nodiscard]] detail::GpuBuffer *ensure_proj_scratch(UINT64 needed_bytes)
  {
    const UINT64 req = (needed_bytes == 0ULL) ? 16ULL : needed_bytes;
    if (!proj_scratch.resource || proj_scratch.size_bytes < req)
    {
      const UINT64 alloc_sz = detail::ScratchPool::grow_size(req);
      auto nb = detail::create_default_uav_buffer(device.Get(), alloc_sz);
      if (!nb)
        return nullptr;
      if (proj_scratch.resource)
        scratch.retired_buffers.push_back(std::move(proj_scratch));
      proj_scratch = std::move(*nb);
    }
    return &proj_scratch;
  }

  [[nodiscard]] Result<void> prepare_grad_accum(UINT64 count0, UINT64 count1)
  {
    auto ensure_slot = [&](detail::GpuBuffer &buf, UINT64 count) -> Result<void>
    {
      const UINT64 needed = (count == 0ULL) ? 16ULL : (count * sizeof(int64_t));
      bool need_zero = grad_accum_dirty;
      if (!buf.resource || buf.size_bytes < needed)
      {
        const UINT64 alloc_sz = detail::ScratchPool::grow_size(needed);
        auto nb = detail::create_default_uav_buffer(device.Get(), alloc_sz);
        if (!nb)
          return std::unexpected(nb.error());
        if (buf.resource)
          scratch.retired_buffers.push_back(std::move(buf));
        buf = std::move(*nb);
        need_zero = true;
      }
      if (need_zero)
      {
        if (auto ok = fill_u32(buf, buf.size_bytes / 4ULL, 0u); !ok)
          return ok;
      }
      else
      {
        detail::transition_uav(cmd_list.Get(), buf);
      }
      return {};
    };

    if (auto ok = ensure_slot(grad_accum_0, count0); !ok)
      return ok;
    if (auto ok = ensure_slot(grad_accum_1, count1); !ok)
      return ok;
    grad_accum_dirty = true;
    return {};
  }

  [[nodiscard]] Result<void> record_resolve_grad_i64(
      D3D12_GPU_VIRTUAL_ADDRESS cb_va,
      detail::GpuBuffer &dst0,
      detail::GpuBuffer &dst1,
      uint32_t count0,
      uint32_t count1)
  {
    if (count0 == 0u && count1 == 0u)
    {
      grad_accum_dirty = false;
      return {};
    }
    auto *cmd = cmd_list.Get();
    detail::uav_barrier(cmd, nullptr);
    detail::transition_uav(cmd, dst0);
    if (&dst1 != &dst0)
      detail::transition_uav(cmd, dst1);
    cmd->SetPipelineState(pso(detail::ShaderId::ResolveGradI64));
    cmd->SetComputeRootConstantBufferView(detail::kRootCbv0, cb_va);
    cmd->SetComputeRootUnorderedAccessView(detail::kRootUav0, dst0.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(detail::kRootUav1, dst1.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(detail::kRootUav2, grad_accum_0.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(detail::kRootUav3, grad_accum_1.gpu_va());
    cmd->Dispatch(detail::dispatch_groups_1d(std::max<std::size_t>(count0, count1)), 1, 1);
    detail::uav_barrier(cmd, nullptr);
    grad_accum_dirty = false;
    return {};
  }

  [[nodiscard]] Result<void> record_resolve_grad_i64(
      detail::GpuBuffer &dst0,
      detail::GpuBuffer &dst1,
      uint32_t count0,
      uint32_t count1)
  {
    if (count0 == 0u && count1 == 0u)
    {
      grad_accum_dirty = false;
      return {};
    }
    struct ResolveCb
    {
      uint32_t count0;
      uint32_t count1;
      uint32_t pad[2];
    };
    const ResolveCb cb_data{count0, count1, {0u, 0u}};
    auto *cb = scratch.acquire_cbv(device.Get(), &cb_data, sizeof(cb_data));
    if (cb == nullptr)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to acquire ResolveGradI64 constant buffer"});
    return record_resolve_grad_i64(cb->gpu_va(), dst0, dst1, count0, count1);
  }

  [[nodiscard]] ID3D12PipelineState *pso(detail::ShaderId id) const noexcept
  {
    return psos[static_cast<std::size_t>(id)].Get();
  }
};

namespace detail
{

struct alignas(16) CountForegroundCb
{
  uint32_t num_pixels;
  uint32_t pad[3];
};
static_assert(sizeof(CountForegroundCb) == 16);

struct alignas(16) LossGeneralCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t img_channels;
  uint32_t accumulate_loss;
  uint32_t img_flags;
  uint32_t depth_flags;
  uint32_t sil_flags;
  uint32_t write_mask;
  float img_weight;
  float depth_weight;
  float sil_weight;
  float pad0;
};
static_assert(sizeof(LossGeneralCb) == 48);

struct alignas(16) LaplacianMulCb
{
  uint32_t num_vertices;
  uint32_t mode;
  float scale;
  uint32_t accumulate_loss;
};
static_assert(sizeof(LaplacianMulCb) == 16);

struct alignas(16) TriNormalsCb
{
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t pad[2];
};
static_assert(sizeof(TriNormalsCb) == 16);

struct alignas(16) NormalRegCb
{
  uint32_t num_vertices;
  uint32_t num_triangles;
  float weight_inv_3T;
  float eps;
  uint32_t accumulate_loss;
  uint32_t write_grad;
  uint32_t pad[2];
};
static_assert(sizeof(NormalRegCb) == 32);

struct alignas(16) UniformAdamCb
{
  uint32_t num_elements;
  uint32_t vector_dim;
  uint32_t policy;
  uint32_t zero_grad;
  float lr;
  float beta1;
  float beta2;
  float eps;
  float om_b1;
  float om_b2;
  float pad[2];
};
static_assert(sizeof(UniformAdamCb) == 48);

struct alignas(16) VertexAreasCb
{
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t pad[2];
};
static_assert(sizeof(VertexAreasCb) == 16);

struct alignas(16) VertexRadiiCb
{
  uint32_t num_vertices;
  float scale;
  float min_radius;
  uint32_t pad;
};
static_assert(sizeof(VertexRadiiCb) == 16);

struct alignas(16) ElasticFilterBruteCb
{
  uint32_t num_sources;
  uint32_t query_offset;
  uint32_t query_count;
  uint32_t use_per_vertex_rad;
  float fixed_radius;
  float min_radius;
  float a_minus_b;
  float half_a;
  float b_val;
  float inv_denom;
  float pad[2];
};
static_assert(sizeof(ElasticFilterBruteCb) == 48);

struct alignas(16) ElasticBboxReduceCb
{
  uint32_t num_sources;
  uint32_t num_queries;
  uint32_t mode;
  uint32_t num_partials;
};
static_assert(sizeof(ElasticBboxReduceCb) == 16);

struct alignas(16) ElasticMortonCb
{
  uint32_t count;
  uint32_t pad[3];
};
static_assert(sizeof(ElasticMortonCb) == 16);

struct alignas(16) RadixPassCb
{
  uint32_t count;
  uint32_t num_tiles;
  uint32_t pass_idx;
  uint32_t pad;
};
static_assert(sizeof(RadixPassCb) == 16);

struct alignas(16) RadixScanCb
{
  uint32_t total_entries;
  uint32_t num_blocks;
  uint32_t mode;
  uint32_t pad;
};
static_assert(sizeof(RadixScanCb) == 16);

struct alignas(16) ElasticGatherCb
{
  uint32_t num_sources;
  uint32_t use_per_vertex_rad;
  float fixed_radius;
  float min_radius;
  uint32_t write_leaf_keys;
  uint32_t pad[3];
};
static_assert(sizeof(ElasticGatherCb) == 32);

struct alignas(16) ElasticLbvhBuildCb
{
  uint32_t num_sources;
  uint32_t num_leaves;
  uint32_t mode;
  uint32_t pad;
};
static_assert(sizeof(ElasticLbvhBuildCb) == 16);

struct alignas(16) ElasticLbvhMomentsCb
{
  uint32_t num_sources;
  uint32_t num_leaves;
  uint32_t multipole_order;
  uint32_t pad;
};
static_assert(sizeof(ElasticLbvhMomentsCb) == 16);

struct alignas(16) ElasticEvalTreeCb
{
  uint32_t query_offset;
  uint32_t query_count;
  uint32_t num_leaves;
  uint32_t multipole_order;
  float inv_theta;
  float a_minus_b;
  float half_a;
  float b_val;
  float inv_denom;
  uint32_t pad[3];
};
static_assert(sizeof(ElasticEvalTreeCb) == 48);

struct alignas(16) ExtractGeomChannelCb
{
  uint32_t num_pixels;
  uint32_t mode;
  uint32_t num_triangles;
  uint32_t raster_flags;
  float clear_depth;
  uint32_t pad[3];
};
static_assert(sizeof(ExtractGeomChannelCb) == 32);

struct alignas(16) ResolveGradI64Cb
{
  uint32_t count0;
  uint32_t count1;
  uint32_t pad[2];
};
static_assert(sizeof(ResolveGradI64Cb) == 16);

struct alignas(16) ProjectVertsGeneralCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t raster_flags;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  float sample_offset_x;
  float sample_offset_y;
  float near_w_epsilon;
  float m11;
};
static_assert(sizeof(ProjectVertsGeneralCb) == 112);

struct alignas(16) InterpRastBwdCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t raster_flags;
  float sample_offset_x;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  float sample_offset_y;
  uint32_t pad[3];
};
static_assert(sizeof(InterpRastBwdCb) == 192);

[[nodiscard]] inline uint32_t encode_loss_term_flags(
    const LossTermConfig &cfg,
    bool sil_from_geom = false) noexcept
{
  uint32_t f = 0u;
  if (cfg.enabled)
    f |= 1u;
  if (cfg.kind == LossKind::L1)
    f |= 2u;
  if (cfg.foreground_only)
    f |= 4u;
  if (sil_from_geom)
    f |= 8u;
  f |= (static_cast<uint32_t>(cfg.denominator) & 3u) << 4u;
  return f;
}

[[nodiscard]] inline Result<void> require_valid(const Context &ctx)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  return {};
}

[[nodiscard]] inline Result<void> require_valid_host_op(const Context &ctx)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  if (ctx.is_recording_batch() || ctx.impl()->suppress_batch_tdr_flush)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "Cannot call host readback op while recording a GPU batch or inside an Optimizer GPU stage callback; use *_gpu ops or submit_batch first"});
  }
  return {};
}

[[nodiscard]] DeviceBuffer wrap_uninitialized_device_buffer(
    ID3D12Device *device,
    detail::GpuBuffer gpu,
    std::size_t logical_size_bytes);

[[nodiscard]] Result<DeviceBuffer> make_uninitialized_device_buffer(
    ID3D12Device *device,
    std::size_t logical_size_bytes);

[[nodiscard]] inline Result<GpuBuffer *> validate_dev_buf(
    const Context &ctx,
    DeviceBuffer *buf,
    std::size_t min_bytes,
    std::string_view name)
{
  if (buf == nullptr || !buf->valid() || buf->impl() == nullptr)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        std::string(name) + " must be a valid DeviceBuffer"});
  }
  if (buf->impl()->owner_device != ctx.impl()->device.Get())
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        std::string(name) + " belongs to a different D3D12 Context"});
  }
  if (buf->size_bytes() < min_bytes)
  {
    return std::unexpected(Error{
        ErrorCode::DimensionMismatch,
        std::string(name) + " byte size is smaller than required"});
  }
  return &buf->impl()->gpu;
}

[[nodiscard]] inline Result<GpuBuffer *> validate_dev_buf(
    const Context &ctx,
    const DeviceBuffer *buf,
    std::size_t min_bytes,
    std::string_view name)
{
  return validate_dev_buf(ctx, const_cast<DeviceBuffer *>(buf), min_bytes, name);
}

[[nodiscard]] inline Result<void> validate_gpu_mesh_view(
    const Context &ctx,
    const GpuMeshView &mesh,
    GpuBuffer **out_pos,
    GpuBuffer **out_idx)
{
  if (mesh.num_vertices > ::barygrad::detail::kMaxUint32SafeCount / 3ULL ||
      mesh.num_triangles > ::barygrad::detail::kMaxUint32SafeCount)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "GpuMeshView vertex/triangle count exceeds safe 32-bit limit"});
  }
  if (mesh.num_triangles > 0 && mesh.num_vertices == 0)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "GpuMeshView has triangles but zero vertices"});
  }
  auto pos_floats = ::barygrad::detail::checked_mul_size(mesh.num_vertices, 3ULL, "positions");
  if (!pos_floats)
    return std::unexpected(pos_floats.error());
  auto pos_bytes = ::barygrad::detail::checked_mul_size(*pos_floats, sizeof(float), "positions");
  if (!pos_bytes)
    return std::unexpected(pos_bytes.error());

  auto idx_ints = ::barygrad::detail::checked_mul_size(mesh.num_triangles, 3ULL, "indices");
  if (!idx_ints)
    return std::unexpected(idx_ints.error());
  auto idx_bytes = ::barygrad::detail::checked_mul_size(*idx_ints, sizeof(uint32_t), "indices");
  if (!idx_bytes)
    return std::unexpected(idx_bytes.error());

  auto pos_buf = validate_dev_buf(ctx, mesh.positions, *pos_bytes, "mesh.positions");
  if (!pos_buf)
    return std::unexpected(pos_buf.error());
  auto idx_buf = validate_dev_buf(ctx, mesh.indices, *idx_bytes, "mesh.indices");
  if (!idx_buf)
    return std::unexpected(idx_buf.error());

  *out_pos = *pos_buf;
  *out_idx = *idx_buf;
  return {};
}

[[nodiscard]] inline Result<void> begin_gpu_op(Context &ctx, uint64_t work_units)
{
  auto *impl = ctx.impl();
  if (impl->in_batch)
    return impl->maybe_flush_batch_for_tdr(work_units);
  impl->scratch.reset_cursors();
  return impl->begin_commands();
}

[[nodiscard]] inline Result<void> end_gpu_op(Context &ctx)
{
  auto *impl = ctx.impl();
  if (impl->in_batch)
    return {};
  return impl->submit_and_wait();
}

inline void accumulate_bitcast_u32(std::span<const uint32_t> src_u32, std::span<float> dst) noexcept
{
  const std::size_t n = src_u32.size();
  for (std::size_t i = 0; i < n; ++i)
  {
    float v = 0.0f;
    std::memcpy(&v, &src_u32[i], sizeof(float));
    dst[i] += v;
  }
}

[[nodiscard]] inline ElasticFilterMethod resolve_elastic_gpu_method(
    const ElasticFilterOptions &opts,
    std::size_t num_sources,
    std::size_t num_queries) noexcept
{
  if (num_sources <= 32ULL)
    return ElasticFilterMethod::BruteForce;
  if (opts.method == ElasticFilterMethod::Auto)
  {
    const uint64_t pairs = static_cast<uint64_t>(num_sources) * static_cast<uint64_t>(num_queries);
    return (pairs <= 4'000'000ULL) ? ElasticFilterMethod::BruteForce : ElasticFilterMethod::FastMultipole;
  }
  return opts.method;
}

[[nodiscard]] Result<void> elastic_filter_brute_gpu_impl(
    Context &ctx,
    std::size_t num_sources,
    GpuBuffer &b_src,
    std::size_t num_queries,
    GpuBuffer &b_qry,
    GpuBuffer &b_rhs,
    GpuBuffer &b_lhs,
    const ElasticFilterOptions &opts,
    GpuBuffer *b_rad);

[[nodiscard]] Result<void> elastic_filter_accel_record(
    Context::Impl *cimpl,
    GpuElasticFilter::Impl &ws,
    std::size_t num_sources,
    GpuBuffer &b_src,
    std::size_t num_queries,
    GpuBuffer &b_qry,
    GpuBuffer &b_rhs,
    GpuBuffer &b_lhs,
    const ElasticFilterOptions &opts,
    GpuBuffer *b_rad,
    std::size_t query_offset,
    std::size_t query_count,
    bool do_build_and_moments,
    bool do_sort_queries);

} // namespace detail

} // namespace barygrad::d3d12

#endif // _WIN32
