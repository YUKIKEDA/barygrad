#include "barygrad/d3d12/ops.hpp"

#ifdef _WIN32

#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

inline constexpr std::size_t kMaxGpuRadixSortElements = 65535ULL * 1024ULL; // 67,107,840 (D3D12 65,535 tile dispatch limit)

struct GpuElasticFilter::Impl
{
  ID3D12Device *owner_device = nullptr;
  std::size_t cap_sources = 0;
  std::size_t cap_queries = 0;
  std::size_t workspace_bytes = 0;

  std::size_t active_nv = 0;
  bool cached_has_comp = false;
  const ID3D12Resource *cached_src_comp_res = nullptr;
  uint64_t cached_src_comp_gen = 0;
  uint64_t call_count = 0;
  uint64_t topology_builds = 0;
  uint64_t moment_refits = 0;
  ElasticFilterStats last_stats{};

  GpuBuffer d_bounds;       // 16 B: float4(bmin.xyz, inv_extent)
  GpuBuffer d_partial_bbox; // 2048 * 16 B = 32 KB
  GpuBuffer d_keys_a;       // max(nv, nw) * 8 B
  GpuBuffer d_keys_b;       // max(nv, nw) * 8 B
  GpuBuffer d_vals_a;       // max(nv, nw) * 4 B (holds src_perm across refits)
  GpuBuffer d_vals_b;       // max(nv, nw) * 4 B
  GpuBuffer d_qry_perm;     // cap_queries * 4 B (for non-self queries)
  GpuBuffer d_tile_hist;    // 256 * num_tiles * 4 B
  GpuBuffer d_scan_blocks;  // num_scan_blocks * 4 B
  GpuBuffer d_sorted_pos_eps; // cap_sources * 16 B
  GpuBuffer d_sorted_rhs;     // cap_sources * 16 B
  GpuBuffer d_leaf_keys;      // cap_leaves * 8 B
  GpuBuffer d_node_topo;      // cap_nodes * 16 B
  GpuBuffer d_node_data;      // cap_nodes * 96 B
  GpuBuffer d_node_comp;      // cap_nodes * 8 B
  GpuBuffer d_visit_flags;    // cap_leaves * 4 B

  [[nodiscard]] Result<void> ensure_uav(
      GpuBuffer &dst,
      std::size_t req_bytes,
      ScratchPool *retire_pool)
  {
    const std::size_t alloc_bytes = std::max<std::size_t>(req_bytes, 256ULL);
    if (dst.resource && dst.size_bytes >= alloc_bytes)
      return {};
    auto nb = create_default_uav_buffer(owner_device, static_cast<UINT64>(alloc_bytes));
    if (!nb)
      return std::unexpected(nb.error());
    if (dst.resource && retire_pool != nullptr)
      retire_pool->retired_buffers.push_back(std::move(dst));
    dst = std::move(*nb);
    return {};
  }

  [[nodiscard]] Result<void> ensure_capacity(
      std::size_t req_sources,
      std::size_t req_queries,
      bool need_qry_perm,
      bool need_64bit_keys,
      ScratchPool *retire_pool)
  {
    if (req_sources > kMaxGpuRadixSortElements || req_queries > kMaxGpuRadixSortElements)
    {
      return std::unexpected(Error{
          ErrorCode::InvalidArgument,
          "GpuElasticFilter accelerated path supports at most 67,107,840 elements (65,535 radix-tile dispatch limit)"});
    }
    const std::size_t new_src = std::max(cap_sources, req_sources);
    const std::size_t new_qry = std::max(cap_queries, req_queries);
    const std::size_t new_max = std::max<std::size_t>(1ULL, std::max(new_src, new_qry));
    const std::size_t new_leaves = std::max<std::size_t>(2ULL, (std::max<std::size_t>(1ULL, new_src) + 31ULL) / 32ULL);
    const std::size_t new_nodes = 2ULL * new_leaves - 1ULL;
    const std::size_t num_tiles = (new_max + 1023ULL) / 1024ULL;
    const std::size_t hist_entries = 256ULL * num_tiles;
    const std::size_t num_scan_blocks = std::max<std::size_t>(1ULL, (hist_entries + 1023ULL) / 1024ULL);

    const std::size_t key_stride = (need_64bit_keys || new_max > 16'777'216ULL) ? 8ULL : 4ULL;
    if (auto ok = ensure_uav(d_bounds, 16ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_partial_bbox, 2048ULL * 16ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_keys_a, new_max * key_stride, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_keys_b, new_max * key_stride, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_vals_a, new_max * 4ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_vals_b, new_max * 4ULL, retire_pool); !ok) return ok;
    if (need_qry_perm && new_qry > 0)
    {
      if (auto ok = ensure_uav(d_qry_perm, new_qry * 4ULL, retire_pool); !ok) return ok;
    }
    if (auto ok = ensure_uav(d_tile_hist, hist_entries * 4ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_scan_blocks, num_scan_blocks * 4ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_sorted_pos_eps, std::max<std::size_t>(1ULL, new_src) * 16ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_sorted_rhs, std::max<std::size_t>(1ULL, new_src) * 16ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_leaf_keys, new_leaves * 8ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_node_topo, new_nodes * 16ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_node_data, new_nodes * 96ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_node_comp, new_nodes * 8ULL, retire_pool); !ok) return ok;
    if (auto ok = ensure_uav(d_visit_flags, new_leaves * 4ULL, retire_pool); !ok) return ok;

    cap_sources = new_src;
    cap_queries = new_qry;
    workspace_bytes = static_cast<std::size_t>(
        d_bounds.size_bytes + d_partial_bbox.size_bytes +
        d_keys_a.size_bytes + d_keys_b.size_bytes +
        d_vals_a.size_bytes + d_vals_b.size_bytes +
        (d_qry_perm.resource ? d_qry_perm.size_bytes : 0ULL) +
        d_tile_hist.size_bytes + d_scan_blocks.size_bytes +
        d_sorted_pos_eps.size_bytes + d_sorted_rhs.size_bytes +
        d_leaf_keys.size_bytes + d_node_topo.size_bytes +
        d_node_data.size_bytes + d_node_comp.size_bytes + d_visit_flags.size_bytes);
    return {};
  }
};

namespace
{

[[nodiscard]] Result<void> record_radix_sort(
    Context::Impl *cimpl,
    std::size_t count,
    GpuBuffer &keys_a,
    GpuBuffer &keys_b,
    GpuBuffer &vals_a,
    GpuBuffer &vals_b,
    GpuBuffer &tile_hist,
    GpuBuffer &scan_blocks,
    bool key_is_32bit)
{
  if (count <= 1ULL)
    return {};

  auto *dev = cimpl->device.Get();
  auto *cmd = cimpl->cmd_list.Get();
  const std::size_t num_tiles = (count + 1023ULL) / 1024ULL;
  const std::size_t hist_entries = 256ULL * num_tiles;
  const std::size_t num_scan_blocks = (hist_entries + 1023ULL) / 1024ULL;
  const uint32_t num_passes = key_is_32bit ? 4u : 8u;
  const ShaderId hist_shader = key_is_32bit ? ShaderId::RadixHistogram32 : ShaderId::RadixHistogram;
  const ShaderId scatter_shader = key_is_32bit ? ShaderId::RadixScatter32 : ShaderId::RadixScatter;

  for (uint32_t pass = 0; pass < num_passes; ++pass)
  {
    const bool even = (pass & 1u) == 0u;
    GpuBuffer &in_k = even ? keys_a : keys_b;
    GpuBuffer &in_v = even ? vals_a : vals_b;
    GpuBuffer &out_k = even ? keys_b : keys_a;
    GpuBuffer &out_v = even ? vals_b : vals_a;

    RadixPassCb r_cb{static_cast<uint32_t>(count), static_cast<uint32_t>(num_tiles), pass, 0u};
    auto *cb_p = cimpl->scratch.acquire_cbv(dev, &r_cb, sizeof(r_cb));
    if (!cb_p)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate RadixPassCb"});

    // 1. Histogram
    transition(cmd, in_k, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, tile_hist);
    cmd->SetPipelineState(cimpl->pso(hist_shader));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_p->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, in_k.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, tile_hist.gpu_va());
    {
      detail::ScopedGpuTs ts(cimpl, "RadixHistogram");
      cmd->Dispatch(static_cast<UINT>(num_tiles), 1, 1);
    }
    uav_barrier(cmd, tile_hist.resource.Get());

    // 2. Exclusive prefix sum of tile_hist
    RadixScanCb s0_cb{static_cast<uint32_t>(hist_entries), static_cast<uint32_t>(num_scan_blocks), 0u, 0u};
    auto *cb_s0 = cimpl->scratch.acquire_cbv(dev, &s0_cb, sizeof(s0_cb));
    if (!cb_s0)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate RadixScan(0) CBV"});
    transition_uav(cmd, tile_hist);
    transition_uav(cmd, scan_blocks);
    cmd->SetPipelineState(cimpl->pso(ShaderId::RadixScan));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_s0->gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, tile_hist.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, scan_blocks.gpu_va());
    {
      detail::ScopedGpuTs ts(cimpl, "RadixScan");
      cmd->Dispatch(static_cast<UINT>(num_scan_blocks), 1, 1);
    }
    uav_barrier(cmd, tile_hist.resource.Get());
    uav_barrier(cmd, scan_blocks.resource.Get());

    if (num_scan_blocks > 1ULL)
    {
      RadixScanCb s1_cb{static_cast<uint32_t>(hist_entries), static_cast<uint32_t>(num_scan_blocks), 1u, 0u};
      RadixScanCb s2_cb{static_cast<uint32_t>(hist_entries), static_cast<uint32_t>(num_scan_blocks), 2u, 0u};
      auto *cb_s1 = cimpl->scratch.acquire_cbv(dev, &s1_cb, sizeof(s1_cb));
      auto *cb_s2 = cimpl->scratch.acquire_cbv(dev, &s2_cb, sizeof(s2_cb));
      if (!cb_s1 || !cb_s2)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate RadixScan(1/2) CBV"});

      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_s1->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, tile_hist.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, scan_blocks.gpu_va());
      {
        detail::ScopedGpuTs ts(cimpl, "RadixScan");
        cmd->Dispatch(1, 1, 1);
      }
      uav_barrier(cmd, scan_blocks.resource.Get());

      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_s2->gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, tile_hist.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, scan_blocks.gpu_va());
      {
        detail::ScopedGpuTs ts(cimpl, "RadixScan");
        cmd->Dispatch(static_cast<UINT>(num_scan_blocks), 1, 1);
      }
      uav_barrier(cmd, tile_hist.resource.Get());
    }

    // 3. Deterministic stable scatter
    transition(cmd, in_k, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, in_v, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, tile_hist, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, out_k);
    transition_uav(cmd, out_v);
    cmd->SetPipelineState(cimpl->pso(scatter_shader));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_p->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, in_k.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, in_v.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, tile_hist.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, out_k.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, out_v.gpu_va());
    {
      detail::ScopedGpuTs ts(cimpl, "RadixScatter");
      cmd->Dispatch(static_cast<UINT>(num_tiles), 1, 1);
    }
    uav_barrier(cmd, out_k.resource.Get());
    uav_barrier(cmd, out_v.resource.Get());
  }

  return {};
}

} // namespace

namespace detail
{

Result<void> elastic_filter_ensure_capacity(
    GpuElasticFilter::Impl &ws,
    std::size_t req_sources,
    std::size_t req_queries,
    bool need_qry_perm,
    bool need_64bit_keys,
    ScratchPool *retire_pool)
{
  return ws.ensure_capacity(req_sources, req_queries, need_qry_perm, need_64bit_keys, retire_pool);
}

Result<void> elastic_filter_accel_record(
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
    bool do_sort_queries,
    GpuBuffer *b_src_comp,
    GpuBuffer *b_qry_comp)
{
  auto *dev = cimpl->device.Get();
  auto *cmd = cimpl->cmd_list.Get();
  constexpr std::size_t kMorton32MaxPoints = 16'777'216ULL;
  const bool has_comp = (b_src_comp != nullptr && b_qry_comp != nullptr);
  const bool self_queries =
      (&b_qry == &b_src && num_queries == num_sources) &&
      (!has_comp || b_qry_comp == b_src_comp);
  const bool use_32bit_morton =
      (!has_comp) && (std::max(num_sources, self_queries ? 0ULL : num_queries) <= kMorton32MaxPoints);
  const std::size_t num_leaves = (num_sources + 31ULL) / 32ULL;
  const std::size_t num_nodes = 2ULL * num_leaves - 1ULL;

  const ID3D12Resource *cur_comp_res = has_comp ? b_src_comp->resource.Get() : nullptr;
  const uint64_t cur_comp_gen = has_comp ? b_src_comp->generation : 0ULL;
  const bool need_rebuild =
      (ws.active_nv != num_sources) ||
      (ws.cached_has_comp != has_comp) ||
      (ws.cached_src_comp_res != cur_comp_res) ||
      (has_comp && (ws.cached_src_comp_gen != cur_comp_gen || cur_comp_gen == 0ULL)) ||
      ((ws.call_count % opts.rebuild_interval) == 0ULL);

  GpuBuffer *rad_srv = b_rad;
  if (rad_srv == nullptr)
  {
    rad_srv = cimpl->scratch.acquire_default_uav(dev, 16ULL);
    if (!rad_srv)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate dummy radius SRV"});
  }

  if (do_build_and_moments)
  {
    if (need_rebuild)
    {
      ws.active_nv = num_sources;
      ws.cached_has_comp = has_comp;
      ws.cached_src_comp_res = cur_comp_res;
      ws.cached_src_comp_gen = cur_comp_gen;

      const std::size_t total_pts = num_sources + (self_queries ? 0ULL : num_queries);
      const UINT partial_groups = static_cast<UINT>(std::min<std::size_t>((total_pts + 255ULL) / 256ULL, 1024ULL));
      ElasticBboxReduceCb bb0_cb{
          static_cast<uint32_t>(num_sources),
          self_queries ? 0u : static_cast<uint32_t>(num_queries),
          0u,
          partial_groups};
      ElasticBboxReduceCb bb1_cb{0u, 0u, 1u, partial_groups};
      auto *cb_bb0 = cimpl->scratch.acquire_cbv(dev, &bb0_cb, sizeof(bb0_cb));
      auto *cb_bb1 = cimpl->scratch.acquire_cbv(dev, &bb1_cb, sizeof(bb1_cb));
      if (!cb_bb0 || !cb_bb1)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticBboxReduce CBV"});

      transition(cmd, b_src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition(cmd, b_qry, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition_uav(cmd, ws.d_partial_bbox);
      transition_uav(cmd, ws.d_bounds);

      cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticBboxReduce));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_bb0->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, b_src.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, b_qry.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_partial_bbox.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_bounds.gpu_va());
      cmd->Dispatch(partial_groups, 1, 1);
      uav_barrier(cmd, ws.d_partial_bbox.resource.Get());

      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_bb1->gpu_va());
      cmd->Dispatch(1, 1, 1);
      uav_barrier(cmd, ws.d_bounds.resource.Get());

      // Encode Morton keys & sort sources
      GpuBuffer &src_comp_srv = has_comp ? *b_src_comp : b_src;
      if (has_comp)
        transition(cmd, src_comp_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

      ElasticMortonCb mc_cb{static_cast<uint32_t>(num_sources), has_comp ? 1u : 0u, {0u, 0u}};
      auto *cb_mc = cimpl->scratch.acquire_cbv(dev, &mc_cb, sizeof(mc_cb));
      if (!cb_mc)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticMortonKeys CBV"});

      transition(cmd, ws.d_bounds, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition_uav(cmd, ws.d_keys_a);
      transition_uav(cmd, ws.d_vals_a);
      cmd->SetPipelineState(cimpl->pso(use_32bit_morton ? ShaderId::ElasticMortonKeys32 : ShaderId::ElasticMortonKeys));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_mc->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, b_src.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, ws.d_bounds.gpu_va());
      if (!use_32bit_morton)
        cmd->SetComputeRootShaderResourceView(kRootSrv2, src_comp_srv.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_keys_a.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_vals_a.gpu_va());
      cmd->Dispatch(dispatch_groups_1d(num_sources), 1, 1);
      uav_barrier(cmd, ws.d_keys_a.resource.Get());
      uav_barrier(cmd, ws.d_vals_a.resource.Get());

      if (auto ok = record_radix_sort(
              cimpl, num_sources, ws.d_keys_a, ws.d_keys_b, ws.d_vals_a, ws.d_vals_b,
              ws.d_tile_hist, ws.d_scan_blocks, use_32bit_morton);
          !ok)
      {
        return ok;
      }
    }

    // Gather sorted sources (+ leaf representative keys on topology rebuild)
    GpuBuffer &gather_comp_srv = has_comp ? *b_src_comp : b_src;
    if (has_comp)
      transition(cmd, gather_comp_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    ElasticGatherCb g_cb{};
    g_cb.num_sources = static_cast<uint32_t>(num_sources);
    g_cb.use_per_vertex_rad = (opts.radius_mode == ElasticRadiusMode::PerVertex) ? 1u : 0u;
    g_cb.fixed_radius = opts.fixed_radius;
    g_cb.min_radius = opts.min_radius;
    g_cb.write_leaf_keys = need_rebuild ? 1u : 0u;
    g_cb.key_is_32bit = use_32bit_morton ? 1u : 0u;
    g_cb.use_components = has_comp ? 1u : 0u;
    auto *cb_g = cimpl->scratch.acquire_cbv(dev, &g_cb, sizeof(g_cb));
    if (!cb_g)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticGatherSources CBV"});

    transition(cmd, b_src, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, b_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_vals_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, *rad_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_keys_a, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, ws.d_sorted_pos_eps);
    transition_uav(cmd, ws.d_sorted_rhs);
    transition_uav(cmd, ws.d_leaf_keys);

    cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticGatherSources));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_g->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, b_src.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, b_rhs.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, ws.d_vals_a.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv3, rad_srv->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv4, ws.d_keys_a.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv5, gather_comp_srv.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_sorted_pos_eps.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_sorted_rhs.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, ws.d_leaf_keys.gpu_va());
    cmd->Dispatch(dispatch_groups_1d(num_sources), 1, 1);
    uav_barrier(cmd, ws.d_sorted_pos_eps.resource.Get());
    uav_barrier(cmd, ws.d_sorted_rhs.resource.Get());
    uav_barrier(cmd, ws.d_leaf_keys.resource.Get());

    if (need_rebuild)
    {
      ElasticLbvhBuildCb l0_cb{static_cast<uint32_t>(num_sources), static_cast<uint32_t>(num_leaves), 0u, 0u};
      ElasticLbvhBuildCb l1_cb{static_cast<uint32_t>(num_sources), static_cast<uint32_t>(num_leaves), 1u, 0u};
      auto *cb_l0 = cimpl->scratch.acquire_cbv(dev, &l0_cb, sizeof(l0_cb));
      auto *cb_l1 = cimpl->scratch.acquire_cbv(dev, &l1_cb, sizeof(l1_cb));
      if (!cb_l0 || !cb_l1)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticLbvhBuild CBV"});

      transition(cmd, ws.d_leaf_keys, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      transition_uav(cmd, ws.d_node_topo);
      cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticLbvhBuild));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_l0->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, ws.d_leaf_keys.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_node_topo.gpu_va());
      cmd->Dispatch(dispatch_groups_1d(num_leaves), 1, 1);
      uav_barrier(cmd, ws.d_node_topo.resource.Get());

      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_l1->gpu_va());
      cmd->Dispatch(dispatch_groups_1d(num_nodes), 1, 1);
      uav_barrier(cmd, ws.d_node_topo.resource.Get());

      ++ws.topology_builds;
    }

    // Reset visit flags & compute bottom-up AABBs + moments
    if (auto ok = cimpl->fill_u32(ws.d_visit_flags, static_cast<UINT64>(num_leaves), 0u); !ok)
      return ok;

    ElasticLbvhMomentsCb m_cb{
        static_cast<uint32_t>(num_sources),
        static_cast<uint32_t>(num_leaves),
        opts.multipole_order,
        has_comp ? 1u : 0u};
    auto *cb_m = cimpl->scratch.acquire_cbv(dev, &m_cb, sizeof(m_cb));
    if (!cb_m)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticLbvhMoments CBV"});

    transition(cmd, ws.d_sorted_pos_eps, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_sorted_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_node_topo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, ws.d_node_data);
    transition_uav(cmd, ws.d_visit_flags);
    transition_uav(cmd, ws.d_node_comp);
    cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticLbvhMoments));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_m->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, ws.d_sorted_pos_eps.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, ws.d_sorted_rhs.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv2, ws.d_node_topo.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_node_data.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_visit_flags.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav2, ws.d_node_comp.gpu_va());
    cmd->Dispatch(dispatch_groups_1d(num_leaves), 1, 1);
    uav_barrier(cmd, ws.d_node_data.resource.Get());
    uav_barrier(cmd, ws.d_node_comp.resource.Get());

    ++ws.moment_refits;
    ++ws.call_count;
  }

  if (do_sort_queries && !self_queries && num_queries > 0)
  {
    GpuBuffer &qry_comp_srv = has_comp ? *b_qry_comp : b_qry;
    if (has_comp)
      transition(cmd, qry_comp_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    ElasticMortonCb qmc_cb{static_cast<uint32_t>(num_queries), has_comp ? 1u : 0u, {0u, 0u}};
    auto *cb_qmc = cimpl->scratch.acquire_cbv(dev, &qmc_cb, sizeof(qmc_cb));
    if (!cb_qmc)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate query Morton CBV"});

    transition(cmd, b_qry, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_bounds, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, ws.d_keys_a);
    transition_uav(cmd, ws.d_qry_perm);
    cmd->SetPipelineState(cimpl->pso(use_32bit_morton ? ShaderId::ElasticMortonKeys32 : ShaderId::ElasticMortonKeys));
    cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_qmc->gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv0, b_qry.gpu_va());
    cmd->SetComputeRootShaderResourceView(kRootSrv1, ws.d_bounds.gpu_va());
    if (!use_32bit_morton)
      cmd->SetComputeRootShaderResourceView(kRootSrv2, qry_comp_srv.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav0, ws.d_keys_a.gpu_va());
    cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_qry_perm.gpu_va());
    cmd->Dispatch(dispatch_groups_1d(num_queries), 1, 1);
    uav_barrier(cmd, ws.d_keys_a.resource.Get());
    uav_barrier(cmd, ws.d_qry_perm.resource.Get());

    if (auto ok = record_radix_sort(
            cimpl, num_queries, ws.d_keys_a, ws.d_keys_b, ws.d_qry_perm, ws.d_vals_b,
            ws.d_tile_hist, ws.d_scan_blocks, use_32bit_morton);
        !ok)
    {
      return ok;
    }
  }

  // Evaluate slice [query_offset, query_offset + query_count)
  if (query_count > 0)
  {
    const ElasticFilterMethod resolved = resolve_elastic_gpu_method(opts, num_sources, num_queries);
    const ::barygrad::detail::ElasticKernelCoeffs coeffs =
        ::barygrad::detail::compute_elastic_kernel_coeffs(opts.nu);
    ElasticEvalTreeCb ev_cb{};
    ev_cb.query_offset = static_cast<uint32_t>(query_offset);
    ev_cb.query_count = static_cast<uint32_t>(query_count);
    ev_cb.num_leaves = static_cast<uint32_t>(num_leaves);
    ev_cb.multipole_order = opts.multipole_order;
    ev_cb.inv_theta = 1.0f / opts.theta;
    ev_cb.a_minus_b = coeffs.a_minus_b;
    ev_cb.half_a = coeffs.half_a;
    ev_cb.b_val = coeffs.b_val;
    ev_cb.inv_denom = coeffs.inv_denom;
    ev_cb.use_components = has_comp ? 1u : 0u;
    ev_cb.self_queries = self_queries ? 1u : 0u;
    auto *cb_ev = cimpl->scratch.acquire_cbv(dev, &ev_cb, sizeof(ev_cb));
    if (!cb_ev)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate ElasticEvalTree CBV"});

    GpuBuffer &q_perm = self_queries ? ws.d_vals_a : ws.d_qry_perm;
    transition(cmd, b_qry, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, q_perm, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_sorted_pos_eps, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_sorted_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_node_topo, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, ws.d_node_data, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition_uav(cmd, b_lhs);
    transition_uav(cmd, ws.d_node_comp);
    transition_uav(cmd, ws.d_keys_a);

    if (resolved == ElasticFilterMethod::BarnesHut)
    {
      cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticEvalBh));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_ev->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, b_qry.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, q_perm.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, ws.d_sorted_pos_eps.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, ws.d_sorted_rhs.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, ws.d_node_topo.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv5, ws.d_node_data.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, b_lhs.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_node_comp.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav2, ws.d_keys_a.gpu_va());
      cmd->Dispatch(dispatch_groups_1d(query_count), 1, 1);
    }
    else
    {
      cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticEvalFmm));
      cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_ev->gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv0, b_qry.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv1, q_perm.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv2, ws.d_sorted_pos_eps.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv3, ws.d_sorted_rhs.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv4, ws.d_node_topo.gpu_va());
      cmd->SetComputeRootShaderResourceView(kRootSrv5, ws.d_node_data.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav0, b_lhs.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav1, ws.d_node_comp.gpu_va());
      cmd->SetComputeRootUnorderedAccessView(kRootUav2, ws.d_keys_a.gpu_va());
      const std::size_t n_clusters = (query_count + 63ULL) / 64ULL;
      const UINT dispatch_x = static_cast<UINT>(std::min<std::size_t>(n_clusters, kMaxGroups1D));
      cmd->Dispatch(dispatch_x, 1, 1);
    }
    uav_barrier(cmd, b_lhs.resource.Get());
  }

  ws.last_stats = ElasticFilterStats{
      num_sources, num_leaves, num_nodes, ws.workspace_bytes, ws.topology_builds, ws.moment_refits};
  return {};
}

} // namespace detail

GpuElasticFilter::GpuElasticFilter() noexcept = default;
GpuElasticFilter::GpuElasticFilter(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
GpuElasticFilter::~GpuElasticFilter() = default;
GpuElasticFilter::GpuElasticFilter(GpuElasticFilter &&) noexcept = default;
GpuElasticFilter &GpuElasticFilter::operator=(GpuElasticFilter &&) noexcept = default;

bool GpuElasticFilter::valid() const noexcept { return impl_ != nullptr && impl_->owner_device != nullptr; }

void GpuElasticFilter::invalidate_topology() noexcept
{
  if (impl_ != nullptr)
  {
    impl_->active_nv = 0;
    impl_->cached_has_comp = false;
    impl_->cached_src_comp_res = nullptr;
    impl_->cached_src_comp_gen = 0;
    impl_->call_count = 0;
  }
}

ElasticFilterStats GpuElasticFilter::stats() const noexcept
{
  return impl_ ? impl_->last_stats : ElasticFilterStats{};
}

Result<GpuElasticFilter> GpuElasticFilter::create(Context &ctx)
{
  if (auto ok = require_valid(ctx); !ok)
    return std::unexpected(ok.error());
  auto impl = std::make_unique<Impl>();
  impl->owner_device = ctx.impl()->device.Get();
  return GpuElasticFilter(std::move(impl));
}

Result<void> GpuElasticFilter::reserve(std::size_t max_sources, std::size_t max_queries)
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuElasticFilter"});
  if (max_sources > ::barygrad::detail::kMaxUint32SafeCount / 3ULL ||
      max_queries > ::barygrad::detail::kMaxUint32SafeCount / 3ULL)
  {
    return std::unexpected(Error{ErrorCode::InvalidArgument, "reserve count exceeds safe 32-bit limit"});
  }
  if (max_sources > kMaxGpuRadixSortElements || max_queries > kMaxGpuRadixSortElements)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "GpuElasticFilter accelerated path supports at most 67,107,840 elements (65,535 radix-tile dispatch limit)"});
  }
  if (max_sources == 0 && max_queries == 0)
    return {};
  const bool need_q = (max_queries > 0);
  if (auto ok = impl_->ensure_capacity(max_sources, max_queries, need_q, false, nullptr); !ok)
    return ok;
  impl_->last_stats.workspace_bytes = impl_->workspace_bytes;
  return {};
}

Result<void> GpuElasticFilter::apply_gpu(
    Context &ctx,
    std::size_t num_sources,
    const DeviceBuffer &source_positions,
    std::size_t num_queries,
    const DeviceBuffer &query_positions,
    const DeviceBuffer &in_rhs,
    DeviceBuffer &out_lhs,
    const ElasticFilterOptions &opts,
    const DeviceBuffer *source_radii,
    const DeviceBuffer *source_component_ids,
    const DeviceBuffer *query_component_ids)
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuElasticFilter"});
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (impl_->owner_device != ctx.impl()->device.Get())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "GpuElasticFilter belongs to a different D3D12 Context"});
  if (auto ok = ::barygrad::detail::validate_elastic_filter_options(opts); !ok)
    return ok;
  if (num_sources > ::barygrad::detail::kMaxUint32SafeCount / 3ULL ||
      num_queries > ::barygrad::detail::kMaxUint32SafeCount / 3ULL)
  {
    return std::unexpected(Error{ErrorCode::InvalidArgument, "elastic_filter source/query count exceeds safe 32-bit limit"});
  }
  if ((source_component_ids == nullptr) != (query_component_ids == nullptr))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "source_component_ids and query_component_ids must either both be provided or both be nullptr"});
  }
  if (opts.isolate_connected_components && source_component_ids == nullptr && (num_sources > 0 || num_queries > 0))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "isolate_connected_components requires component_ids when calling standalone elastic_filter; extract via extract_connected_components or pass triangle indices"});
  }
  if (&out_lhs == &source_positions ||
      &out_lhs == &query_positions ||
      &out_lhs == &in_rhs ||
      (source_radii != nullptr && &out_lhs == source_radii) ||
      (source_component_ids != nullptr && &out_lhs == source_component_ids) ||
      (query_component_ids != nullptr && &out_lhs == query_component_ids))
  {
    return std::unexpected(Error{ErrorCode::InvalidArgument, "out_lhs cannot alias input buffers"});
  }

  auto src_f = ::barygrad::detail::checked_mul_size(num_sources, 3ULL, "source_positions");
  auto qry_f = ::barygrad::detail::checked_mul_size(num_queries, 3ULL, "query_positions");
  if (!src_f) return std::unexpected(src_f.error());
  if (!qry_f) return std::unexpected(qry_f.error());
  auto src_bytes = ::barygrad::detail::checked_mul_size(*src_f, sizeof(float), "source_positions");
  auto qry_bytes = ::barygrad::detail::checked_mul_size(*qry_f, sizeof(float), "query_positions");
  auto rad_bytes = ::barygrad::detail::checked_mul_size(num_sources, sizeof(float), "source_radii");
  auto scomp_bytes = ::barygrad::detail::checked_mul_size(num_sources, sizeof(uint32_t), "source_component_ids");
  auto qcomp_bytes = ::barygrad::detail::checked_mul_size(num_queries, sizeof(uint32_t), "query_component_ids");
  if (!src_bytes) return std::unexpected(src_bytes.error());
  if (!qry_bytes) return std::unexpected(qry_bytes.error());
  if (!rad_bytes) return std::unexpected(rad_bytes.error());
  if (!scomp_bytes) return std::unexpected(scomp_bytes.error());
  if (!qcomp_bytes) return std::unexpected(qcomp_bytes.error());

  auto b_src = validate_dev_buf(ctx, &source_positions, *src_bytes, "source_positions");
  auto b_qry = validate_dev_buf(ctx, &query_positions, *qry_bytes, "query_positions");
  auto b_rhs = validate_dev_buf(ctx, &in_rhs, *src_bytes, "in_rhs");
  auto b_lhs = validate_dev_buf(ctx, &out_lhs, *qry_bytes, "out_lhs");
  if (!b_src) return std::unexpected(b_src.error());
  if (!b_qry) return std::unexpected(b_qry.error());
  if (!b_rhs) return std::unexpected(b_rhs.error());
  if (!b_lhs) return std::unexpected(b_lhs.error());

  GpuBuffer *b_rad = nullptr;
  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    if (source_radii == nullptr)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "source_radii is required for ElasticRadiusMode::PerVertex"});
    auto r = validate_dev_buf(ctx, source_radii, *rad_bytes, "source_radii");
    if (!r) return std::unexpected(r.error());
    b_rad = *r;
  }

  GpuBuffer *b_src_comp = nullptr;
  GpuBuffer *b_qry_comp = nullptr;
  if (source_component_ids != nullptr)
  {
    auto rsc = validate_dev_buf(ctx, source_component_ids, *scomp_bytes, "source_component_ids");
    auto rqc = validate_dev_buf(ctx, query_component_ids, *qcomp_bytes, "query_component_ids");
    if (!rsc) return std::unexpected(rsc.error());
    if (!rqc) return std::unexpected(rqc.error());
    b_src_comp = *rsc;
    b_qry_comp = *rqc;
  }

  if (num_queries == 0)
    return {};
  if (num_sources == 0)
  {
    if (auto ok = begin_gpu_op(ctx, num_queries); !ok) return ok;
    if (auto ok = ctx.impl()->fill_u32(**b_lhs, static_cast<UINT64>(*qry_f), 0u); !ok) return ok;
    return end_gpu_op(ctx);
  }

  const ElasticFilterMethod resolved = resolve_elastic_gpu_method(opts, num_sources, num_queries);
  if (resolved == ElasticFilterMethod::BruteForce)
  {
    impl_->last_stats = ElasticFilterStats{
        num_sources, 1u, 1u, impl_->workspace_bytes, impl_->topology_builds, impl_->moment_refits};
    return elastic_filter_brute_gpu_impl(
        ctx, num_sources, **b_src, num_queries, **b_qry, **b_rhs, **b_lhs, opts, b_rad, b_src_comp, b_qry_comp);
  }

  if (num_sources > kMaxGpuRadixSortElements || num_queries > kMaxGpuRadixSortElements)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "GpuElasticFilter accelerated path supports at most 67,107,840 elements (65,535 radix-tile dispatch limit)"});
  }

  auto *cimpl = ctx.impl();
  const bool has_comp = (b_src_comp != nullptr && b_qry_comp != nullptr);
  const bool self_queries =
      (&query_positions == &source_positions && num_queries == num_sources) &&
      (!has_comp || b_qry_comp == b_src_comp);
  ScratchPool *retire = cimpl->in_batch ? &cimpl->scratch : nullptr;
  if (auto ok = impl_->ensure_capacity(num_sources, self_queries ? 0ULL : num_queries, !self_queries, has_comp, retire); !ok)
    return ok;

  const std::size_t max_q_chunk = cimpl->is_warp ? 65536ULL : 1'048'576ULL;
  for (std::size_t q_off = 0; q_off < num_queries;)
  {
    const std::size_t q_len = std::min(max_q_chunk, num_queries - q_off);
    const bool first_chunk = (q_off == 0);
    const uint64_t chunk_work = (first_chunk ? static_cast<uint64_t>(num_sources) * 32ULL : 0ULL) +
                                static_cast<uint64_t>(q_len) * 32ULL;

    if (auto ok = begin_gpu_op(ctx, std::max<uint64_t>(1ULL, chunk_work)); !ok)
      return ok;
    if (auto ok = elastic_filter_accel_record(
            cimpl, *impl_, num_sources, **b_src, num_queries, **b_qry, **b_rhs, **b_lhs,
            opts, b_rad, q_off, q_len, first_chunk, first_chunk && !self_queries, b_src_comp, b_qry_comp);
        !ok)
    {
      return ok;
    }
    if (auto ok = end_gpu_op(ctx); !ok)
      return ok;
    q_off += q_len;
  }

  return {};
}

Result<void> GpuElasticFilter::apply_gpu(
    Context &ctx,
    std::size_t num_vertices,
    const DeviceBuffer &positions,
    const DeviceBuffer &in_rhs,
    DeviceBuffer &out_lhs,
    const ElasticFilterOptions &opts,
    const DeviceBuffer *source_radii,
    const DeviceBuffer *component_ids)
{
  return apply_gpu(
      ctx, num_vertices, positions, num_vertices, positions, in_rhs, out_lhs, opts,
      source_radii, component_ids, component_ids);
}

Result<void> GpuElasticFilter::apply(
    Context &ctx,
    std::span<const float> source_positions,
    std::span<const float> query_positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> source_component_ids,
    std::span<const uint32_t> query_component_ids)
{
  if (!valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GpuElasticFilter"});
  if (auto ok = require_valid_host_op(ctx); !ok)
    return ok;
  if (impl_->owner_device != ctx.impl()->device.Get())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "GpuElasticFilter belongs to a different D3D12 Context"});
  if (auto ok = ::barygrad::detail::validate_elastic_filter_options(opts); !ok)
    return ok;
  if ((source_positions.size() % 3) != 0 || (query_positions.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions length must be divisible by 3"});

  const std::size_t nv = source_positions.size() / 3;
  const std::size_t nw = query_positions.size() / 3;
  if (in_rhs.size() < nv * 3 || out_lhs.size() < nw * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "in_rhs/out_lhs span too small"});
  if (source_component_ids.empty() != query_component_ids.empty())
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "source_component_ids and query_component_ids must either both be provided or both be empty"});
  }
  if (opts.isolate_connected_components && source_component_ids.empty() && (nv > 0 || nw > 0))
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "isolate_connected_components requires component_ids when calling standalone elastic_filter; extract via extract_connected_components or pass triangle indices"});
  }
  if (!source_component_ids.empty())
  {
    if (source_component_ids.size() != nv)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_component_ids length must match source count"});
    if (query_component_ids.size() != nw)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "query_component_ids length must match query count"});
  }
  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    if (source_radii.size() < nv)
      return std::unexpected(Error{ErrorCode::DimensionMismatch, "source_radii span too small"});
    for (std::size_t j = 0; j < nv; ++j)
    {
      if (!std::isfinite(source_radii[j]) || source_radii[j] <= 0.0f)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "All source_radii entries must be finite and positive"});
    }
  }
  if (nw == 0)
    return {};
  if (nv == 0)
  {
    std::fill_n(out_lhs.data(), nw * 3, 0.0f);
    return {};
  }

  const bool self_queries = (query_positions.data() == source_positions.data() && nw == nv);
  auto d_src = DeviceBuffer::from_span(ctx, source_positions.subspan(0, nv * 3));
  DeviceBuffer d_qry;
  if (!self_queries)
  {
    auto r = DeviceBuffer::from_span(ctx, query_positions.subspan(0, nw * 3));
    if (!r) return std::unexpected(r.error());
    d_qry = std::move(*r);
  }
  auto d_rhs = DeviceBuffer::from_span(ctx, in_rhs.subspan(0, nv * 3));
  auto d_lhs = DeviceBuffer::create(ctx, nw * 3ULL * sizeof(float));
  if (!d_src || !d_rhs || !d_lhs)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate GPU elastic_filter buffers"});

  DeviceBuffer d_rad;
  const DeviceBuffer *rad_ptr = nullptr;
  if (opts.radius_mode == ElasticRadiusMode::PerVertex)
  {
    auto r = DeviceBuffer::from_span(ctx, source_radii.subspan(0, nv));
    if (!r) return std::unexpected(r.error());
    d_rad = std::move(*r);
    rad_ptr = &d_rad;
  }

  DeviceBuffer d_src_comp;
  DeviceBuffer d_qry_comp;
  const DeviceBuffer *src_comp_ptr = nullptr;
  const DeviceBuffer *qry_comp_ptr = nullptr;
  if (!source_component_ids.empty())
  {
    auto rsc = DeviceBuffer::from_span(ctx, source_component_ids.subspan(0, nv));
    if (!rsc) return std::unexpected(rsc.error());
    d_src_comp = std::move(*rsc);
    src_comp_ptr = &d_src_comp;
    if (query_component_ids.data() == source_component_ids.data() && nw == nv)
    {
      qry_comp_ptr = &d_src_comp;
    }
    else
    {
      auto rqc = DeviceBuffer::from_span(ctx, query_component_ids.subspan(0, nw));
      if (!rqc) return std::unexpected(rqc.error());
      d_qry_comp = std::move(*rqc);
      qry_comp_ptr = &d_qry_comp;
    }
  }

  const DeviceBuffer &qry_buf = self_queries ? *d_src : d_qry;
  auto apply_res = apply_gpu(
      ctx, nv, *d_src, nw, qry_buf, *d_rhs, *d_lhs, opts, rad_ptr, src_comp_ptr, qry_comp_ptr);
  if (!source_component_ids.empty())
  {
    // Transient DeviceBuffers d_src_comp/d_qry_comp are destroyed at return; clear cached raw pointer
    // so subsequent calls cannot suffer ABA address reuse.
    impl_->cached_src_comp_res = nullptr;
    impl_->cached_src_comp_gen = 0;
  }
  if (!apply_res)
    return apply_res;
  return d_lhs->download(ctx, out_lhs.subspan(0, nw * 3));
}

Result<void> GpuElasticFilter::apply(
    Context &ctx,
    std::span<const float> positions,
    std::span<const float> in_rhs,
    std::span<float> out_lhs,
    const ElasticFilterOptions &opts,
    std::span<const float> source_radii,
    std::span<const uint32_t> component_ids)
{
  return apply(ctx, positions, positions, in_rhs, out_lhs, opts, source_radii, component_ids, component_ids);
}

Result<void> elastic_filter_gpu(
    Context &ctx,
    std::size_t num_sources,
    const DeviceBuffer &source_positions,
    std::size_t num_queries,
    const DeviceBuffer &query_positions,
    const DeviceBuffer &in_rhs,
    DeviceBuffer &out_lhs,
    const ElasticFilterOptions &opts,
    const DeviceBuffer *source_radii,
    const DeviceBuffer *source_component_ids,
    const DeviceBuffer *query_component_ids)
{
  if (auto ok = require_valid(ctx); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_elastic_filter_options(opts); !ok)
    return ok;

  if (num_sources > kMaxGpuRadixSortElements || num_queries > kMaxGpuRadixSortElements)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "GpuElasticFilter accelerated path supports at most 67,107,840 elements (65,535 radix-tile dispatch limit)"});
  }

  auto *cimpl = ctx.impl();
  if (!cimpl->elastic_workspace)
  {
    auto gf = GpuElasticFilter::create(ctx);
    if (!gf)
      return std::unexpected(gf.error());
    cimpl->elastic_workspace = std::make_shared<GpuElasticFilter>(std::move(*gf));
  }
  auto *gf = static_cast<GpuElasticFilter *>(cimpl->elastic_workspace.get());
  return gf->apply_gpu(
      ctx, num_sources, source_positions, num_queries, query_positions, in_rhs, out_lhs, opts,
      source_radii, source_component_ids, query_component_ids);
}

} // namespace barygrad::d3d12

#endif // _WIN32
