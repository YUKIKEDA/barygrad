#include "barygrad/d3d12/context.hpp"

#ifdef _WIN32

#include "d3d12/d3d12_caps_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

// Embedded DXIL bytecodes generated at build time via DXC -Fh
#include "antialias_bwd_dxil.h"
#include "antialias_fwd_dxil.h"
#include "antialias_interp_raster_bwd_dxil.h"
#include "antialias_loss_fwd_dxil.h"
#include "buffer_fill_u32_dxil.h"
#include "clip_w_bwd_dxil.h"
#include "count_foreground_dxil.h"
#include "elastic_bbox_reduce_dxil.h"
#include "elastic_eval_bh_dxil.h"
#include "elastic_eval_fmm_dxil.h"
#include "elastic_filter_brute_dxil.h"
#include "elastic_gather_sources_dxil.h"
#include "elastic_lbvh_build_dxil.h"
#include "elastic_lbvh_moments_dxil.h"
#include "elastic_morton_keys_dxil.h"
#include "elastic_morton_keys_32_dxil.h"
#include "edgegrad_bwd_dxil.h"
#include "extract_geom_channel_dxil.h"
#include "extract_silhouette_dxil.h"
#include "interp_raster_bwd_dxil.h"
#include "interpolate_bwd_dxil.h"
#include "interpolate_fwd_dxil.h"
#include "interpolate_rasterize_bwd_dxil.h"
#include "laplacian_mul_dxil.h"
#include "loss_general_dxil.h"
#include "loss_mse_dxil.h"
#include "normal_reg_fwd_bwd_dxil.h"
#include "normal_reg_gather_bwd_dxil.h"
#include "over_composite_dxil.h"
#include "project_clip_vertices_dxil.h"
#include "project_vertices_dxil.h"
#include "project_vertices_general_dxil.h"
#include "radix_histogram_dxil.h"
#include "radix_histogram_32_dxil.h"
#include "radix_scan_dxil.h"
#include "radix_scatter_dxil.h"
#include "radix_scatter_32_dxil.h"
#include "rasterize_bwd_dxil.h"
#include "rasterize_depth_id_clip_dxil.h"
#include "rasterize_depth_id_dxil.h"
#include "rasterize_depth_id_proj_dxil.h"
#include "rasterize_depth_id_ray_dxil.h"
#include "rasterize_large_tri_dxil.h"
#include "rasterize_geom_clip_dxil.h"
#include "rasterize_geom_dxil.h"
#include "rasterize_geom_interp_dxil.h"
#include "rasterize_geom_ray_dxil.h"
#include "resolve_grad_i64_dxil.h"
#include "scale_copy_f32_dxil.h"
#include "texture_bwd_dxil.h"
#include "texture_fwd_dxil.h"
#include "tri_normals_bwd_dxil.h"
#include "tri_normals_bwd_global_dxil.h"
#include "tri_normals_fwd_dxil.h"
#include "uniform_adam_apply_dxil.h"
#include "uniform_adam_reduce_dxil.h"
#include "uniform_adam_step_state_dxil.h"
#include "vertex_areas_dxil.h"
#include "vertex_radii_from_areas_dxil.h"
#include "vertex_update_dxil.h"
#include "vertex_update_fused_i64_dxil.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

[[nodiscard]] std::string wide_to_utf8(const wchar_t *wstr)
{
  if (wstr == nullptr || *wstr == L'\0')
    return {};
  const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
  if (needed <= 1)
    return {};
  std::string out(static_cast<std::size_t>(needed - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
  return out;
}

[[nodiscard]] AdapterInfo inspect_adapter(
    IDXGIAdapter1 *adapter,
    uint32_t index,
    ComPtr<ID3D12Device> *out_device = nullptr,
    std::string *out_missing_reason = nullptr)
{
  AdapterInfo info{};
  info.index = index;
  DXGI_ADAPTER_DESC1 desc{};
  if (SUCCEEDED(adapter->GetDesc1(&desc)))
  {
    info.name = wide_to_utf8(desc.Description);
    info.vendor_id = desc.VendorId;
    info.device_id = desc.DeviceId;
    info.luid = AdapterLuid{desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart};
    info.dedicated_video_memory_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
    info.shared_system_memory_bytes = static_cast<uint64_t>(desc.SharedSystemMemory);
    info.is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
  }

  if (!info.is_software)
  {
    LARGE_INTEGER umd_version{};
    if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd_version)) &&
        umd_version.QuadPart != 0)
    {
      const uint64_t q = static_cast<uint64_t>(umd_version.QuadPart);
      info.driver_version = std::array<uint16_t, 4>{
          static_cast<uint16_t>((q >> 48) & 0xFFFFULL),
          static_cast<uint16_t>((q >> 32) & 0xFFFFULL),
          static_cast<uint16_t>((q >> 16) & 0xFFFFULL),
          static_cast<uint16_t>(q & 0xFFFFULL)};
    }
  }

  ComPtr<ID3D12Device> dev;
  const HRESULT hr_dev = D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
  if (FAILED(hr_dev))
  {
    if (out_missing_reason != nullptr)
    {
      *out_missing_reason = std::format(
          "D3D12CreateDevice(D3D_FEATURE_LEVEL_12_0) failed (HRESULT 0x{:08X})",
          static_cast<uint32_t>(hr_dev));
    }
    return info;
  }

  RawD3D12FeatureCaps caps{};
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))))
  {
    caps.highest_shader_model = static_cast<uint32_t>(sm.HighestShaderModel);
    caps.has_shader_model_6_6 = (sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6);
  }

  D3D12_FEATURE_DATA_ROOT_SIGNATURE rs{D3D_ROOT_SIGNATURE_VERSION_1_1};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ROOT_SIGNATURE, &rs, sizeof(rs))))
  {
    caps.has_root_signature_1_1 = (rs.HighestVersion >= D3D_ROOT_SIGNATURE_VERSION_1_1);
  }

  D3D12_FEATURE_DATA_D3D12_OPTIONS1 opts1{};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opts1, sizeof(opts1))))
  {
    caps.wave_ops = (opts1.WaveOps != FALSE);
    caps.int64_shader_ops = (opts1.Int64ShaderOps != FALSE);
  }

  D3D12_FEATURE_DATA_D3D12_OPTIONS9 opts9{};
  if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS9, &opts9, sizeof(opts9))))
  {
    caps.atomic_int64_group_shared = (opts9.AtomicInt64OnGroupSharedSupported != FALSE);
  }

  apply_adapter_capabilities(info, caps, out_missing_reason);
  if (info.supports_barygrad && out_device != nullptr)
    *out_device = std::move(dev);
  return info;
}

[[nodiscard]] Result<void> create_warp_device(
    IDXGIFactory6 *factory,
    uint32_t adapter_index,
    ComPtr<ID3D12Device> &out_device,
    AdapterInfo &out_info)
{
  ComPtr<IDXGIAdapter1> warp_adapter;
  HRESULT hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp_adapter));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("EnumWarpAdapter failed", hr));

  std::string missing_reason;
  out_info = inspect_adapter(warp_adapter.Get(), adapter_index, &out_device, &missing_reason);
  out_info.is_software = true;
  out_info.driver_version.reset();
  if (!out_device)
  {
    return std::unexpected(Error{
        ErrorCode::DeviceError,
        std::format("WARP adapter cannot run barygrad: {}",
                    missing_reason.empty() ? "device creation failed" : missing_reason)});
  }
  return {};
}

[[nodiscard]] bool env_force_warp() noexcept
{
  char *val = nullptr;
  std::size_t len = 0;
  if (_dupenv_s(&val, &len, "BARYGRAD_D3D12_WARP") != 0 || val == nullptr)
    return false;
  const bool force = (std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0);
  std::free(val);
  return force;
}

[[nodiscard]] Result<ComPtr<ID3D12RootSignature>> create_shared_root_signature(ID3D12Device *device)
{
  std::array<D3D12_ROOT_PARAMETER1, kRootParamCount> params{};

  // b0: CBV
  params[kRootCbv0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  params[kRootCbv0].Descriptor = {0, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE};
  params[kRootCbv0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

  // t0..t5: SRVs
  for (UINT i = 0; i < 6; ++i)
  {
    params[kRootSrv0 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[kRootSrv0 + i].Descriptor = {i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
    params[kRootSrv0 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  // u0..u3: UAVs
  for (UINT i = 0; i < 4; ++i)
  {
    params[kRootUav0 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[kRootUav0 + i].Descriptor = {i, 0, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
    params[kRootUav0 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  }

  D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
  desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  desc.Desc_1_1.NumParameters = kRootParamCount;
  desc.Desc_1_1.pParameters = params.data();
  desc.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

  ComPtr<ID3DBlob> serialized;
  ComPtr<ID3DBlob> error_blob;
  HRESULT hr = D3D12SerializeVersionedRootSignature(&desc, &serialized, &error_blob);
  if (FAILED(hr))
    return std::unexpected(make_hr_error("D3D12SerializeVersionedRootSignature failed", hr));

  ComPtr<ID3D12RootSignature> root_sig;
  hr = device->CreateRootSignature(
      0,
      serialized->GetBufferPointer(),
      serialized->GetBufferSize(),
      IID_PPV_ARGS(&root_sig));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateRootSignature failed", hr));

  return root_sig;
}

[[nodiscard]] Result<ComPtr<ID3D12PipelineState>> create_compute_pso(
    ID3D12Device *device,
    ID3D12RootSignature *root_sig,
    const void *dxil_data,
    std::size_t dxil_size,
    std::string_view label)
{
  D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
  desc.pRootSignature = root_sig;
  desc.CS = {dxil_data, dxil_size};

  ComPtr<ID3D12PipelineState> pso;
  const HRESULT hr = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
  if (FAILED(hr))
    return std::unexpected(make_hr_error(std::format("CreateComputePipelineState({}) failed", label), hr));

  return pso;
}

} // namespace

Context::Context(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Context::~Context() = default;
Context::Context(Context &&) noexcept = default;
Context &Context::operator=(Context &&) noexcept = default;

bool Context::valid() const noexcept { return impl_ != nullptr && impl_->device != nullptr; }

const AdapterInfo &Context::adapter_info() const noexcept
{
  static const AdapterInfo kEmpty{};
  return impl_ ? impl_->adapter_info : kEmpty;
}

bool Context::is_warp() const noexcept
{
  return impl_ != nullptr && impl_->is_warp;
}

bool Context::uses_group_shared_int64_atomics() const noexcept
{
  return impl_ != nullptr && impl_->uses_group_shared_int64_atomics;
}

Result<void> Context::begin_batch()
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "D3D12 Context is invalid"});
  return impl_->begin_batch();
}

Result<void> Context::submit_batch()
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "D3D12 Context is invalid"});
  return impl_->submit_batch();
}

void Context::abort_batch() noexcept
{
  if (impl_ != nullptr)
    impl_->abort_batch();
}

bool Context::is_recording_batch() const noexcept
{
  return impl_ != nullptr && impl_->in_batch;
}

Result<std::vector<AdapterInfo>> enumerate_adapters()
{
  ComPtr<IDXGIFactory6> factory;
  const HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateDXGIFactory2 failed", hr));

  std::vector<AdapterInfo> out;
  for (UINT idx = 0;; ++idx)
  {
    ComPtr<IDXGIAdapter1> adapter;
    if (factory->EnumAdapterByGpuPreference(
            idx,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
            IID_PPV_ARGS(&adapter)) == DXGI_ERROR_NOT_FOUND)
    {
      break;
    }
    out.push_back(inspect_adapter(adapter.Get(), idx, nullptr));
  }
  return out;
}

Result<Context> Context::create()
{
  return create(ContextOptions{});
}

Result<Context> Context::create(const ContextOptions &opts)
{
  if (opts.max_iterations_per_submit < 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "ContextOptions::max_iterations_per_submit must be >= 0"});
  if (opts.preference == AdapterPreference::ForceWarp && opts.warp_fallback == WarpFallbackPolicy::Forbid)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "AdapterPreference::ForceWarp conflicts with WarpFallbackPolicy::Forbid"});

  auto impl = std::make_unique<Impl>();
  impl->options = opts;

  ComPtr<IDXGIFactory6> factory;
  HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateDXGIFactory2 failed", hr));

  switch (opts.preference)
  {
  case AdapterPreference::ForceWarp:
  {
    if (auto ok = create_warp_device(factory.Get(), 0u, impl->device, impl->adapter_info); !ok)
      return std::unexpected(ok.error());
    impl->is_warp = true;
    break;
  }
  case AdapterPreference::ByIndex:
  {
    ComPtr<IDXGIAdapter1> adapter;
    hr = factory->EnumAdapterByGpuPreference(
        opts.adapter_index,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        IID_PPV_ARGS(&adapter));
    if (hr == DXGI_ERROR_NOT_FOUND)
    {
      return std::unexpected(Error{
          ErrorCode::InvalidArgument,
          std::format("Adapter index {} is out of range", opts.adapter_index)});
    }
    if (FAILED(hr))
      return std::unexpected(make_hr_error("EnumAdapterByGpuPreference failed", hr));

    std::string missing_reason;
    impl->adapter_info = inspect_adapter(adapter.Get(), opts.adapter_index, &impl->device, &missing_reason);
    if (!impl->device)
    {
      return std::unexpected(Error{
          ErrorCode::DeviceError,
          std::format("Adapter index {} ('{}') cannot run barygrad: {}",
                      opts.adapter_index,
                      impl->adapter_info.name,
                      missing_reason.empty() ? "D3D12 initialization failed" : missing_reason)});
    }
    impl->is_warp = impl->adapter_info.is_software;
    break;
  }
  case AdapterPreference::ByLuid:
  {
    bool found = false;
    std::string missing_reason;
    for (UINT idx = 0;; ++idx)
    {
      ComPtr<IDXGIAdapter1> adapter;
      if (factory->EnumAdapterByGpuPreference(
              idx,
              DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
              IID_PPV_ARGS(&adapter)) == DXGI_ERROR_NOT_FOUND)
      {
        break;
      }
      DXGI_ADAPTER_DESC1 desc{};
      if (SUCCEEDED(adapter->GetDesc1(&desc)))
      {
        const AdapterLuid cand_luid{desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart};
        if (!(cand_luid == opts.adapter_luid))
          continue;
      }
      ComPtr<ID3D12Device> dev;
      AdapterInfo info = inspect_adapter(adapter.Get(), idx, &dev, &missing_reason);
      if (info.luid == opts.adapter_luid)
      {
        found = true;
        impl->adapter_info = std::move(info);
        impl->device = std::move(dev);
        break;
      }
    }
    if (!found)
    {
      ComPtr<IDXGIAdapter1> warp_adapter;
      if (SUCCEEDED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp_adapter))))
      {
        ComPtr<ID3D12Device> dev;
        std::string warp_reason;
        AdapterInfo info = inspect_adapter(warp_adapter.Get(), 0u, &dev, &warp_reason);
        info.is_software = true;
        info.driver_version.reset();
        if (info.luid == opts.adapter_luid)
        {
          found = true;
          missing_reason = std::move(warp_reason);
          impl->adapter_info = std::move(info);
          impl->device = std::move(dev);
        }
      }
    }
    if (!found)
    {
      return std::unexpected(Error{
          ErrorCode::InvalidArgument,
          std::format("Adapter LUID ({:#x}, {}) not found",
                      opts.adapter_luid.low, opts.adapter_luid.high)});
    }
    if (!impl->device)
    {
      return std::unexpected(Error{
          ErrorCode::DeviceError,
          std::format("Adapter '{}' cannot run barygrad: {}",
                      impl->adapter_info.name,
                      missing_reason.empty() ? "D3D12 initialization failed" : missing_reason)});
    }
    impl->is_warp = impl->adapter_info.is_software;
    break;
  }
  case AdapterPreference::HighPerformance:
  {
    const bool respect_env_warp =
        (opts.warp_fallback == WarpFallbackPolicy::RespectEnv) && env_force_warp();

    if (!respect_env_warp)
    {
      for (UINT idx = 0;; ++idx)
      {
        ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapterByGpuPreference(
                idx,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                IID_PPV_ARGS(&adapter)) == DXGI_ERROR_NOT_FOUND)
        {
          break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        adapter->GetDesc1(&desc);
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
          continue;

        ComPtr<ID3D12Device> dev;
        AdapterInfo info = inspect_adapter(adapter.Get(), idx, &dev);
        if (dev)
        {
          impl->device = std::move(dev);
          impl->adapter_info = std::move(info);
          impl->is_warp = false;
          break;
        }
      }
    }

    if (!impl->device)
    {
      if (opts.warp_fallback == WarpFallbackPolicy::Forbid)
      {
        return std::unexpected(Error{
            ErrorCode::BackendUnavailable,
            "No hardware D3D12 adapter supporting Shader Model 6.6 with WaveOps and Int64ShaderOps found, and WARP fallback is forbidden"});
      }
      if (auto ok = create_warp_device(factory.Get(), 0u, impl->device, impl->adapter_info); !ok)
        return std::unexpected(ok.error());
      impl->is_warp = true;
    }
    break;
  }
  }

  D3D12_COMMAND_QUEUE_DESC qdesc{};
  qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  hr = impl->device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&impl->queue));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateCommandQueue failed", hr));

  hr = impl->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&impl->allocator));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateCommandAllocator failed", hr));

  hr = impl->device->CreateCommandList(
      0,
      D3D12_COMMAND_LIST_TYPE_DIRECT,
      impl->allocator.Get(),
      nullptr,
      IID_PPV_ARGS(&impl->cmd_list));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateCommandList failed", hr));
  impl->cmd_list->Close();

  hr = impl->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&impl->fence));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateFence failed", hr));

  impl->fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  if (impl->fence_event == nullptr)
    return std::unexpected(Error{ErrorCode::DeviceError, "CreateEventW failed"});

  auto root_sig = create_shared_root_signature(impl->device.Get());
  if (!root_sig)
    return std::unexpected(root_sig.error());
  impl->root_sig = std::move(*root_sig);

  {
    D3D12_INDIRECT_ARGUMENT_DESC arg_desc{};
    arg_desc.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    D3D12_COMMAND_SIGNATURE_DESC sig_desc{};
    sig_desc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
    sig_desc.NumArgumentDescs = 1;
    sig_desc.pArgumentDescs = &arg_desc;
    hr = impl->device->CreateCommandSignature(
        &sig_desc, nullptr, IID_PPV_ARGS(&impl->indirect_dispatch_sig));
    if (FAILED(hr))
      return std::unexpected(make_hr_error("CreateCommandSignature(Dispatch) failed", hr));
  }

  impl->uses_group_shared_int64_atomics =
      should_use_group_shared_int64_atomics(impl->adapter_info, opts);

  struct ShaderEntry
  {
    ShaderId id;
    const void *data;
    std::size_t size;
    const char *name;
  };
  const ShaderEntry tri_normals_bwd_entry =
      impl->uses_group_shared_int64_atomics
          ? ShaderEntry{ShaderId::TriNormalsBwd, g_tri_normals_bwd_dxil, sizeof(g_tri_normals_bwd_dxil), "tri_normals_bwd"}
          : ShaderEntry{ShaderId::TriNormalsBwd, g_tri_normals_bwd_global_dxil, sizeof(g_tri_normals_bwd_global_dxil), "tri_normals_bwd_global"};

  const std::array<ShaderEntry, static_cast<std::size_t>(ShaderId::Count)> shaders = {{
      {ShaderId::ProjectVertices, g_project_vertices_dxil, sizeof(g_project_vertices_dxil), "project_vertices"},
      {ShaderId::ProjectVerticesGeneral, g_project_vertices_general_dxil, sizeof(g_project_vertices_general_dxil), "project_vertices_general"},
      {ShaderId::ProjectClipVertices, g_project_clip_vertices_dxil, sizeof(g_project_clip_vertices_dxil), "project_clip_vertices"},
      {ShaderId::RasterizeDepthId, g_rasterize_depth_id_dxil, sizeof(g_rasterize_depth_id_dxil), "rasterize_depth_id"},
      {ShaderId::RasterizeDepthIdClip, g_rasterize_depth_id_clip_dxil, sizeof(g_rasterize_depth_id_clip_dxil), "rasterize_depth_id_clip"},
      {ShaderId::RasterizeDepthIdRay, g_rasterize_depth_id_ray_dxil, sizeof(g_rasterize_depth_id_ray_dxil), "rasterize_depth_id_ray"},
      {ShaderId::RasterizeDepthIdProj, g_rasterize_depth_id_proj_dxil, sizeof(g_rasterize_depth_id_proj_dxil), "rasterize_depth_id_proj"},
      {ShaderId::RasterizeLargeTri, g_rasterize_large_tri_dxil, sizeof(g_rasterize_large_tri_dxil), "rasterize_large_tri"},
      {ShaderId::RasterizeGeom, g_rasterize_geom_dxil, sizeof(g_rasterize_geom_dxil), "rasterize_geom"},
      {ShaderId::RasterizeGeomClip, g_rasterize_geom_clip_dxil, sizeof(g_rasterize_geom_clip_dxil), "rasterize_geom_clip"},
      {ShaderId::RasterizeGeomRay, g_rasterize_geom_ray_dxil, sizeof(g_rasterize_geom_ray_dxil), "rasterize_geom_ray"},
      {ShaderId::RasterizeGeomInterp, g_rasterize_geom_interp_dxil, sizeof(g_rasterize_geom_interp_dxil), "rasterize_geom_interp"},
      {ShaderId::RasterizeBwd, g_rasterize_bwd_dxil, sizeof(g_rasterize_bwd_dxil), "rasterize_bwd"},
      {ShaderId::InterpRasterBwd, g_interp_raster_bwd_dxil, sizeof(g_interp_raster_bwd_dxil), "interp_raster_bwd"},
      {ShaderId::AntialiasInterpRasterBwd, g_antialias_interp_raster_bwd_dxil, sizeof(g_antialias_interp_raster_bwd_dxil), "antialias_interp_raster_bwd"},
      {ShaderId::InterpolateRasterizeBwd, g_interpolate_rasterize_bwd_dxil, sizeof(g_interpolate_rasterize_bwd_dxil), "interpolate_rasterize_bwd"},
      {ShaderId::InterpolateFwd, g_interpolate_fwd_dxil, sizeof(g_interpolate_fwd_dxil), "interpolate_fwd"},
      {ShaderId::InterpolateBwd, g_interpolate_bwd_dxil, sizeof(g_interpolate_bwd_dxil), "interpolate_bwd"},
      {ShaderId::AntialiasFwd, g_antialias_fwd_dxil, sizeof(g_antialias_fwd_dxil), "antialias_fwd"},
      {ShaderId::AntialiasLossFwd, g_antialias_loss_fwd_dxil, sizeof(g_antialias_loss_fwd_dxil), "antialias_loss_fwd"},
      {ShaderId::AntialiasBwd, g_antialias_bwd_dxil, sizeof(g_antialias_bwd_dxil), "antialias_bwd"},
      {ShaderId::EdgeGradBwd, g_edgegrad_bwd_dxil, sizeof(g_edgegrad_bwd_dxil), "edgegrad_bwd"},
      {ShaderId::ExtractGeomChannel, g_extract_geom_channel_dxil, sizeof(g_extract_geom_channel_dxil), "extract_geom_channel"},
      {ShaderId::ExtractSilhouette, g_extract_silhouette_dxil, sizeof(g_extract_silhouette_dxil), "extract_silhouette"},
      {ShaderId::TextureFwd, g_texture_fwd_dxil, sizeof(g_texture_fwd_dxil), "texture_fwd"},
      {ShaderId::TextureBwd, g_texture_bwd_dxil, sizeof(g_texture_bwd_dxil), "texture_bwd"},
      {ShaderId::LossMse, g_loss_mse_dxil, sizeof(g_loss_mse_dxil), "loss_mse"},
      {ShaderId::VertexUpdate, g_vertex_update_dxil, sizeof(g_vertex_update_dxil), "vertex_update"},
      {ShaderId::VertexUpdateFusedI64, g_vertex_update_fused_i64_dxil, sizeof(g_vertex_update_fused_i64_dxil), "vertex_update_fused_i64"},
      {ShaderId::BufferFillU32, g_buffer_fill_u32_dxil, sizeof(g_buffer_fill_u32_dxil), "buffer_fill_u32"},
      {ShaderId::ClipWBwd, g_clip_w_bwd_dxil, sizeof(g_clip_w_bwd_dxil), "clip_w_bwd"},
      {ShaderId::CountForeground, g_count_foreground_dxil, sizeof(g_count_foreground_dxil), "count_foreground"},
      {ShaderId::LossGeneral, g_loss_general_dxil, sizeof(g_loss_general_dxil), "loss_general"},
      {ShaderId::LaplacianMul, g_laplacian_mul_dxil, sizeof(g_laplacian_mul_dxil), "laplacian_mul"},
      {ShaderId::TriNormalsFwd, g_tri_normals_fwd_dxil, sizeof(g_tri_normals_fwd_dxil), "tri_normals_fwd"},
      tri_normals_bwd_entry,
      {ShaderId::NormalRegFwdBwd, g_normal_reg_fwd_bwd_dxil, sizeof(g_normal_reg_fwd_bwd_dxil), "normal_reg_fwd_bwd"},
      {ShaderId::NormalRegGatherBwd, g_normal_reg_gather_bwd_dxil, sizeof(g_normal_reg_gather_bwd_dxil), "normal_reg_gather_bwd"},
      {ShaderId::ResolveGradI64, g_resolve_grad_i64_dxil, sizeof(g_resolve_grad_i64_dxil), "resolve_grad_i64"},
      {ShaderId::UniformAdamReduce, g_uniform_adam_reduce_dxil, sizeof(g_uniform_adam_reduce_dxil), "uniform_adam_reduce"},
      {ShaderId::UniformAdamStepState, g_uniform_adam_step_state_dxil, sizeof(g_uniform_adam_step_state_dxil), "uniform_adam_step_state"},
      {ShaderId::UniformAdamApply, g_uniform_adam_apply_dxil, sizeof(g_uniform_adam_apply_dxil), "uniform_adam_apply"},
      {ShaderId::VertexAreas, g_vertex_areas_dxil, sizeof(g_vertex_areas_dxil), "vertex_areas"},
      {ShaderId::VertexRadiiFromAreas, g_vertex_radii_from_areas_dxil, sizeof(g_vertex_radii_from_areas_dxil), "vertex_radii_from_areas"},
      {ShaderId::ElasticFilterBrute, g_elastic_filter_brute_dxil, sizeof(g_elastic_filter_brute_dxil), "elastic_filter_brute"},
      {ShaderId::ElasticBboxReduce, g_elastic_bbox_reduce_dxil, sizeof(g_elastic_bbox_reduce_dxil), "elastic_bbox_reduce"},
      {ShaderId::ElasticMortonKeys, g_elastic_morton_keys_dxil, sizeof(g_elastic_morton_keys_dxil), "elastic_morton_keys"},
      {ShaderId::ElasticMortonKeys32, g_elastic_morton_keys_32_dxil, sizeof(g_elastic_morton_keys_32_dxil), "elastic_morton_keys_32"},
      {ShaderId::RadixHistogram, g_radix_histogram_dxil, sizeof(g_radix_histogram_dxil), "radix_histogram"},
      {ShaderId::RadixHistogram32, g_radix_histogram_32_dxil, sizeof(g_radix_histogram_32_dxil), "radix_histogram_32"},
      {ShaderId::RadixScan, g_radix_scan_dxil, sizeof(g_radix_scan_dxil), "radix_scan"},
      {ShaderId::RadixScatter, g_radix_scatter_dxil, sizeof(g_radix_scatter_dxil), "radix_scatter"},
      {ShaderId::RadixScatter32, g_radix_scatter_32_dxil, sizeof(g_radix_scatter_32_dxil), "radix_scatter_32"},
      {ShaderId::ElasticGatherSources, g_elastic_gather_sources_dxil, sizeof(g_elastic_gather_sources_dxil), "elastic_gather_sources"},
      {ShaderId::ElasticLbvhBuild, g_elastic_lbvh_build_dxil, sizeof(g_elastic_lbvh_build_dxil), "elastic_lbvh_build"},
      {ShaderId::ElasticLbvhMoments, g_elastic_lbvh_moments_dxil, sizeof(g_elastic_lbvh_moments_dxil), "elastic_lbvh_moments"},
      {ShaderId::ElasticEvalBh, g_elastic_eval_bh_dxil, sizeof(g_elastic_eval_bh_dxil), "elastic_eval_bh"},
      {ShaderId::ElasticEvalFmm, g_elastic_eval_fmm_dxil, sizeof(g_elastic_eval_fmm_dxil), "elastic_eval_fmm"},
      {ShaderId::OverComposite, g_over_composite_dxil, sizeof(g_over_composite_dxil), "over_composite"},
      {ShaderId::ScaleCopyF32, g_scale_copy_f32_dxil, sizeof(g_scale_copy_f32_dxil), "scale_copy_f32"},
  }};

  for (const auto &s : shaders)
  {
    auto pso = create_compute_pso(impl->device.Get(), impl->root_sig.Get(), s.data, s.size, s.name);
    if (!pso)
      return std::unexpected(pso.error());
    impl->psos[static_cast<std::size_t>(s.id)] = std::move(*pso);
  }

  return Context(std::move(impl));
}

void Context::set_profiling_enabled(bool enabled) noexcept
{
  if (impl_)
    impl_->profiling_enabled = enabled;
}

bool Context::profiling_enabled() const noexcept
{
  return impl_ ? impl_->profiling_enabled : false;
}

const Context::GpuSubmitProfile &Context::last_submit_profile() const noexcept
{
  static const GpuSubmitProfile kEmpty{};
  return impl_ ? impl_->last_profile : kEmpty;
}

} // namespace barygrad::d3d12

#endif // _WIN32
