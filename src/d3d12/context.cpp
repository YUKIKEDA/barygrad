#include "barygrad/d3d12/context.hpp"

#ifdef _WIN32

#include "d3d12/d3d12_internal.hpp"

// Embedded DXIL bytecodes generated at build time via DXC -Fh
#include "antialias_bwd_dxil.h"
#include "antialias_fwd_dxil.h"
#include "antialias_interp_raster_bwd_dxil.h"
#include "antialias_loss_fwd_dxil.h"
#include "interp_raster_bwd_dxil.h"
#include "interpolate_bwd_dxil.h"
#include "interpolate_fwd_dxil.h"
#include "loss_mse_dxil.h"
#include "project_vertices_dxil.h"
#include "rasterize_bwd_dxil.h"
#include "rasterize_depth_id_dxil.h"
#include "rasterize_depth_id_proj_dxil.h"
#include "rasterize_geom_dxil.h"
#include "rasterize_geom_interp_dxil.h"
#include "texture_bwd_dxil.h"
#include "texture_fwd_dxil.h"
#include "vertex_update_dxil.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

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

Result<Context> Context::create()
{
  auto impl = std::make_unique<Impl>();

  ComPtr<IDXGIFactory6> factory;
  HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateDXGIFactory2 failed", hr));

  // Prefer hardware high-performance adapter unless BARYGRAD_D3D12_WARP=1
  if (!env_force_warp())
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

      if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&impl->device))))
      {
        // Verify Shader Model 6.6 support (64-bit atomics)
        D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
        if (SUCCEEDED(impl->device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
            sm.HighestShaderModel >= D3D_SHADER_MODEL_6_6)
        {
          break;
        }
        impl->device.Reset();
      }
    }
  }

  // Fallback to Microsoft WARP software adapter (critical for headless CI)
  if (!impl->device)
  {
    ComPtr<IDXGIAdapter> warp_adapter;
    hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp_adapter));
    if (FAILED(hr))
      return std::unexpected(make_hr_error("EnumWarpAdapter failed", hr));
    hr = D3D12CreateDevice(warp_adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&impl->device));
    if (FAILED(hr))
      return std::unexpected(make_hr_error("D3D12CreateDevice(WARP) failed", hr));
    D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6};
    if (FAILED(impl->device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) ||
        sm.HighestShaderModel < D3D_SHADER_MODEL_6_6)
    {
      char msg[128];
      std::snprintf(msg, sizeof(msg),
                    "WARP adapter does not support Shader Model 6.6 (highest: 0x%X)",
                    static_cast<unsigned>(sm.HighestShaderModel));
      return std::unexpected(Error{ErrorCode::DeviceError, msg});
    }
    impl->is_warp = true;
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

  struct ShaderEntry
  {
    ShaderId id;
    const void *data;
    std::size_t size;
    const char *name;
  };
  const std::array<ShaderEntry, static_cast<std::size_t>(ShaderId::Count)> shaders = {{
      {ShaderId::ProjectVertices, g_project_vertices_dxil, sizeof(g_project_vertices_dxil), "project_vertices"},
      {ShaderId::RasterizeDepthId, g_rasterize_depth_id_dxil, sizeof(g_rasterize_depth_id_dxil), "rasterize_depth_id"},
      {ShaderId::RasterizeDepthIdProj, g_rasterize_depth_id_proj_dxil, sizeof(g_rasterize_depth_id_proj_dxil), "rasterize_depth_id_proj"},
      {ShaderId::RasterizeGeom, g_rasterize_geom_dxil, sizeof(g_rasterize_geom_dxil), "rasterize_geom"},
      {ShaderId::RasterizeGeomInterp, g_rasterize_geom_interp_dxil, sizeof(g_rasterize_geom_interp_dxil), "rasterize_geom_interp"},
      {ShaderId::RasterizeBwd, g_rasterize_bwd_dxil, sizeof(g_rasterize_bwd_dxil), "rasterize_bwd"},
      {ShaderId::InterpRasterBwd, g_interp_raster_bwd_dxil, sizeof(g_interp_raster_bwd_dxil), "interp_raster_bwd"},
      {ShaderId::AntialiasInterpRasterBwd, g_antialias_interp_raster_bwd_dxil, sizeof(g_antialias_interp_raster_bwd_dxil), "antialias_interp_raster_bwd"},
      {ShaderId::InterpolateFwd, g_interpolate_fwd_dxil, sizeof(g_interpolate_fwd_dxil), "interpolate_fwd"},
      {ShaderId::InterpolateBwd, g_interpolate_bwd_dxil, sizeof(g_interpolate_bwd_dxil), "interpolate_bwd"},
      {ShaderId::AntialiasFwd, g_antialias_fwd_dxil, sizeof(g_antialias_fwd_dxil), "antialias_fwd"},
      {ShaderId::AntialiasLossFwd, g_antialias_loss_fwd_dxil, sizeof(g_antialias_loss_fwd_dxil), "antialias_loss_fwd"},
      {ShaderId::AntialiasBwd, g_antialias_bwd_dxil, sizeof(g_antialias_bwd_dxil), "antialias_bwd"},
      {ShaderId::TextureFwd, g_texture_fwd_dxil, sizeof(g_texture_fwd_dxil), "texture_fwd"},
      {ShaderId::TextureBwd, g_texture_bwd_dxil, sizeof(g_texture_bwd_dxil), "texture_bwd"},
      {ShaderId::LossMse, g_loss_mse_dxil, sizeof(g_loss_mse_dxil), "loss_mse"},
      {ShaderId::VertexUpdate, g_vertex_update_dxil, sizeof(g_vertex_update_dxil), "vertex_update"},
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

} // namespace barygrad::d3d12

#endif // _WIN32
