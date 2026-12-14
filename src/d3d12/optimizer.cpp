#include "barygrad/d3d12/optimizer.hpp"

#ifdef _WIN32

#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

struct alignas(16) ProjectVertsCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t pad;
};

struct alignas(16) RasterDepthCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t cull_mode;
  float edge_epsilon;
  float min_depth;
  float max_depth;
};

struct alignas(16) RasterGeomInterpCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t num_channels;
  float clear_depth;
  float background_value;
  float pad;
};

struct alignas(16) RasterBwdCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t flags;
  uint32_t pad[3];
};

struct alignas(16) InterpAaCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t pad[2];
};

struct alignas(16) AntialiasLossFwdCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t accumulate_loss;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t pad[2];
};

struct alignas(16) LossMseCb
{
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  float depth_weight;
  uint32_t accumulate_loss;
  uint32_t pad[3];
};

struct alignas(16) VertexUpdateCb
{
  uint32_t num_floats;
  float learning_rate;
  uint32_t zero_grad;
  float eps;
  float beta1;
  float beta2;
  float inv_bc1;
  float inv_bc2;
};

} // namespace

struct Optimizer::Impl
{
  Context *ctx = nullptr;
  Resolution res{};
  int attr_channels = 3;

  std::size_t num_vertices = 0;
  std::size_t num_triangles = 0;
  Mat4 mvp{};
  RasterizeOptions opts{};
  float depth_weight = 0.0f;
  AdamOptions adam_opts{};
  uint64_t adam_step = 0;
  bool scene_ready = false;
  bool target_ready = false;

  // Persistent GPU buffers (DEFAULT heap)
  GpuBuffer d_pos;
  GpuBuffer d_proj; // ProjectedVertex cache (32 bytes/vertex, L2-resident)
  GpuBuffer d_idx;
  GpuBuffer d_attr;
  GpuBuffer d_depth_id;
  GpuBuffer d_geom;
  GpuBuffer d_img;
  GpuBuffer d_aa;
  GpuBuffer d_target_img;
  GpuBuffer d_target_depth;
  GpuBuffer d_dL_d_aa;
  GpuBuffer d_dL_d_img;
  GpuBuffer d_dL_d_depth;
  GpuBuffer d_dL_d_uv;
  GpuBuffer d_dL_d_attr;
  GpuBuffer d_dL_d_clip_w;
  GpuBuffer d_dL_d_pos;
  GpuBuffer d_adam_m;
  GpuBuffer d_adam_v;
  GpuBuffer d_loss_accum;

  Result<float> execute_iterations(
      int num_iterations,
      float learning_rate,
      ID3D12QueryHeap *ts_heap,
      GpuBuffer *rb_ts,
      UINT queries_per_iter = 0)
  {
    auto *cimpl = ctx->impl();
    auto *dev = cimpl->device.Get();

    const UINT w = static_cast<UINT>(res.width);
    const UINT h = static_cast<UINT>(res.height);
    const UINT gx = div_ceil(w, 8);
    const UINT gy = div_ceil(h, 8);
    const UINT64 n_pixels = res.num_pixels();
    const bool use_depth_loss = (depth_weight > 0.0f);

    const uint64_t work_per_iter = std::max<uint64_t>(
        1ULL,
        static_cast<uint64_t>(num_vertices) * 4ULL +
            static_cast<uint64_t>(num_triangles) +
            static_cast<uint64_t>(n_pixels) * 4ULL);
    int max_chunk = num_iterations;
    if (cimpl->options.max_iterations_per_submit > 0)
    {
      max_chunk = cimpl->options.max_iterations_per_submit;
    }
    else
    {
      const uint64_t auto_iters = cimpl->auto_tdr_work_limit() / work_per_iter;
      max_chunk = static_cast<int>(auto_iters < 1ULL ? 1ULL : auto_iters);
    }
    if (max_chunk < 1)
      max_chunk = 1;
    const int chunk_cap = std::min(num_iterations, max_chunk);

    ProjectVertsCb proj_cb{};
    proj_cb.mvp = to_hlsl_mat4(mvp);
    proj_cb.res_x = w;
    proj_cb.res_y = h;
    proj_cb.num_vertices = static_cast<uint32_t>(num_vertices);

    RasterDepthCb depth_cb{};
    depth_cb.mvp = to_hlsl_mat4(mvp);
    depth_cb.res_x = w;
    depth_cb.res_y = h;
    depth_cb.num_vertices = static_cast<uint32_t>(num_vertices);
    depth_cb.num_triangles = static_cast<uint32_t>(num_triangles);
    depth_cb.cull_mode = static_cast<uint32_t>(opts.cull_mode);
    depth_cb.edge_epsilon = opts.edge_epsilon;
    depth_cb.min_depth = opts.min_depth;
    depth_cb.max_depth = opts.max_depth;

    RasterGeomInterpCb geom_interp_cb{};
    geom_interp_cb.mvp = to_hlsl_mat4(mvp);
    geom_interp_cb.res_x = w;
    geom_interp_cb.res_y = h;
    geom_interp_cb.num_vertices = static_cast<uint32_t>(num_vertices);
    geom_interp_cb.num_triangles = static_cast<uint32_t>(num_triangles);
    geom_interp_cb.num_channels = static_cast<uint32_t>(attr_channels);
    geom_interp_cb.clear_depth = opts.clear_depth;
    geom_interp_cb.background_value = 0.0f;

    InterpAaCb aa_cb{};
    aa_cb.mvp = to_hlsl_mat4(mvp);
    aa_cb.res_x = w;
    aa_cb.res_y = h;
    aa_cb.num_channels = static_cast<uint32_t>(attr_channels);
    aa_cb.flags = 0u;
    aa_cb.num_vertices = static_cast<uint32_t>(num_vertices);
    aa_cb.num_triangles = static_cast<uint32_t>(num_triangles);

    AntialiasLossFwdCb aa_loss_cb_skip{};
    aa_loss_cb_skip.res_x = w;
    aa_loss_cb_skip.res_y = h;
    aa_loss_cb_skip.num_channels = static_cast<uint32_t>(attr_channels);
    aa_loss_cb_skip.accumulate_loss = 0u;
    aa_loss_cb_skip.num_vertices = static_cast<uint32_t>(num_vertices);
    aa_loss_cb_skip.num_triangles = static_cast<uint32_t>(num_triangles);

    AntialiasLossFwdCb aa_loss_cb_final = aa_loss_cb_skip;
    aa_loss_cb_final.accumulate_loss = 1u;

    LossMseCb loss_cb_skip{};
    loss_cb_skip.res_x = w;
    loss_cb_skip.res_y = h;
    loss_cb_skip.num_channels = static_cast<uint32_t>(attr_channels);
    loss_cb_skip.depth_weight = depth_weight;
    loss_cb_skip.accumulate_loss = 0u;

    LossMseCb loss_cb_final = loss_cb_skip;
    loss_cb_final.accumulate_loss = 1u;

    RasterBwdCb rast_bwd_cb{};
    rast_bwd_cb.mvp = to_hlsl_mat4(mvp);
    rast_bwd_cb.res_x = w;
    rast_bwd_cb.res_y = h;
    rast_bwd_cb.num_vertices = static_cast<uint32_t>(num_vertices);
    rast_bwd_cb.num_triangles = static_cast<uint32_t>(num_triangles);
    rast_bwd_cb.flags = 1u | (use_depth_loss ? 2u : 0u);

    const float effective_lr = (learning_rate > 0.0f) ? learning_rate : adam_opts.lr;

    constexpr UINT64 kCbStride = 256;
    auto cb_proj = create_cbv_buffer(dev, &proj_cb, sizeof(proj_cb));
    auto cb_depth = create_cbv_buffer(dev, &depth_cb, sizeof(depth_cb));
    auto cb_geom_interp = create_cbv_buffer(dev, &geom_interp_cb, sizeof(geom_interp_cb));
    auto cb_aa = create_cbv_buffer(dev, &aa_cb, sizeof(aa_cb));
    auto cb_aa_loss_skip = create_cbv_buffer(dev, &aa_loss_cb_skip, sizeof(aa_loss_cb_skip));
    auto cb_aa_loss_final = create_cbv_buffer(dev, &aa_loss_cb_final, sizeof(aa_loss_cb_final));
    auto cb_loss_skip = create_cbv_buffer(dev, &loss_cb_skip, sizeof(loss_cb_skip));
    auto cb_loss_final = create_cbv_buffer(dev, &loss_cb_final, sizeof(loss_cb_final));
    auto cb_rbwd = create_cbv_buffer(dev, &rast_bwd_cb, sizeof(rast_bwd_cb));
    auto cb_upd = create_upload_buffer(dev, nullptr, static_cast<UINT64>(chunk_cap) * kCbStride);
    auto rb_loss = create_readback_buffer(dev, sizeof(uint32_t));

    if (!cb_proj || !cb_depth || !cb_geom_interp || !cb_aa ||
        !cb_aa_loss_skip || !cb_aa_loss_final || !cb_loss_skip || !cb_loss_final ||
        !cb_rbwd || !cb_upd || !rb_loss)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer CBVs"});

    std::vector<uint8_t> upd_cb_blob(static_cast<std::size_t>(chunk_cap) * kCbStride, 0u);

    for (int base_iter = 0; base_iter < num_iterations; base_iter += max_chunk)
    {
      const int chunk_len = std::min(max_chunk, num_iterations - base_iter);
      const UINT64 upd_bytes = static_cast<UINT64>(chunk_len) * kCbStride;

      for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
      {
        VertexUpdateCb upd{};
        upd.num_floats = static_cast<uint32_t>(num_vertices * 3);
        upd.learning_rate = effective_lr;
        upd.zero_grad = 1u;
        upd.eps = adam_opts.eps;
        upd.beta1 = adam_opts.beta1;
        upd.beta2 = adam_opts.beta2;
        const double t = static_cast<double>(adam_step + static_cast<uint64_t>(base_iter + local_iter) + 1u);
        upd.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta1), t)));
        upd.inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta2), t)));
        std::memcpy(upd_cb_blob.data() + static_cast<std::size_t>(local_iter) * kCbStride, &upd, sizeof(upd));
      }
      if (auto ok = write_upload_buffer(*cb_upd, upd_cb_blob.data(), upd_bytes); !ok)
        return std::unexpected(ok.error());

      cimpl->scratch.reset_cursors();
      if (auto ok = cimpl->begin_commands(); !ok)
        return std::unexpected(ok.error());
      auto *cmd = cimpl->cmd_list.Get();

      const UINT chunk_start_q = static_cast<UINT>(base_iter) * queries_per_iter;
      UINT q_cursor = chunk_start_q;
      auto mark_ts = [&]()
      {
        if (ts_heap != nullptr)
          cmd->EndQuery(ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, q_cursor++);
      };

      for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
      {
        const int global_iter = base_iter + local_iter;
        const bool is_overall_first = (global_iter == 0);
        const bool is_last_iter = (global_iter + 1 == num_iterations);
        if (is_overall_first)
        {
          if (auto ok = cimpl->fill_u32(d_depth_id, n_pixels * 2ULL, 0x00000000u, 0xFFFFFFFFu, true); !ok)
            return std::unexpected(ok.error());
          if (auto ok = cimpl->fill_u32(d_dL_d_pos, num_vertices * 3ULL, 0u); !ok)
            return std::unexpected(ok.error());
        }
        if (is_last_iter)
        {
          if (auto ok = cimpl->fill_u32(d_loss_accum, 1ULL, 0u); !ok)
            return std::unexpected(ok.error());
        }

        mark_ts();

        // 1. ProjectVertices
        transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition_uav(cmd, d_proj);
        cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectVertices));
        cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_proj->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj.gpu_va());
        cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
        mark_ts();

        // 2. RasterizeDepthIdProj
        transition(cmd, d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition_uav(cmd, d_depth_id);
        cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeDepthIdProj));
        cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depth->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
        cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
        mark_ts();

        // 3. RasterizeGeomInterp (with in-place self-clearing depth_id_buf)
        uav_barrier(cmd, d_depth_id.resource.Get());
        transition(cmd, d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition_uav(cmd, d_geom);
        transition_uav(cmd, d_img);
        cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeGeomInterp));
        cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geom_interp->gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
        cmd->SetComputeRootShaderResourceView(kRootSrv2, d_attr.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_img.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_depth_id.gpu_va());
        cmd->Dispatch(gx, gy, 1);
        mark_ts();

        // 4 & 5. Antialias + Loss + Backward
        transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(cmd, d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition(cmd, d_target_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transition_uav(cmd, d_dL_d_aa);
        transition_uav(cmd, d_loss_accum);

        if (!use_depth_loss)
        {
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasLossFwd));
          cmd->SetComputeRootConstantBufferView(
              kRootCbv0, is_last_iter ? cb_aa_loss_final->gpu_va() : cb_aa_loss_skip->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_target_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_loss_accum.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          transition(cmd, d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_pos);
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasInterpRasterBwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv5, d_attr.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();
        }
        else
        {
          transition_uav(cmd, d_aa);
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_aa.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          transition(cmd, d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition(cmd, d_target_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_depth);
          cmd->SetPipelineState(cimpl->pso(ShaderId::LossMse));
          cmd->SetComputeRootConstantBufferView(
              kRootCbv0, is_last_iter ? cb_loss_final->gpu_va() : cb_loss_skip->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_aa.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_target_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_target_depth.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_depth.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_loss_accum.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          transition(cmd, d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_img);
          transition_uav(cmd, d_dL_d_pos);
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasBwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          transition(cmd, d_dL_d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_attr);
          transition_uav(cmd, d_dL_d_uv);
          transition_uav(cmd, d_dL_d_clip_w);
          cmd->SetPipelineState(cimpl->pso(ShaderId::InterpolateBwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_attr.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_uv.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_dL_d_clip_w.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          uav_barrier(cmd, d_dL_d_pos.resource.Get());
          transition(cmd, d_dL_d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition(cmd, d_dL_d_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeBwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_rbwd->gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_dL_d_uv.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_depth.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();
        }

        // 6. Adam Vertex Update
        uav_barrier(cmd, d_dL_d_pos.resource.Get());
        transition_uav(cmd, d_pos);
        transition_uav(cmd, d_adam_m);
        transition_uav(cmd, d_adam_v);
        cmd->SetPipelineState(cimpl->pso(ShaderId::VertexUpdate));
        cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_upd->gpu_va() + static_cast<UINT64>(local_iter) * kCbStride);
        cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_pos.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_adam_m.gpu_va());
        cmd->SetComputeRootUnorderedAccessView(kRootUav3, d_adam_v.gpu_va());
        cmd->Dispatch(dispatch_groups_1d(num_vertices * 3), 1, 1);
        uav_barrier(cmd, d_pos.resource.Get());
        mark_ts();
      }

      if (ts_heap != nullptr && rb_ts != nullptr && q_cursor > chunk_start_q)
      {
        cmd->ResolveQueryData(
            ts_heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            chunk_start_q,
            q_cursor - chunk_start_q,
            rb_ts->resource.Get(),
            static_cast<UINT64>(chunk_start_q) * sizeof(uint64_t));
      }

      const bool is_last_chunk = (base_iter + chunk_len >= num_iterations);
      if (is_last_chunk)
        copy_to_readback(cmd, *rb_loss, d_loss_accum, sizeof(uint32_t));
      if (auto ok = cimpl->submit_and_wait(); !ok)
        return std::unexpected(ok.error());
    }

    adam_step += static_cast<uint64_t>(num_iterations);

    uint32_t loss_u32 = 0;
    if (auto ok = readback_copy(*rb_loss, &loss_u32, sizeof(uint32_t)); !ok)
      return std::unexpected(ok.error());
    float final_loss = 0.0f;
    std::memcpy(&final_loss, &loss_u32, sizeof(float));
    return final_loss;
  }
};

Optimizer::Optimizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Optimizer::~Optimizer() = default;
Optimizer::Optimizer(Optimizer &&) noexcept = default;
Optimizer &Optimizer::operator=(Optimizer &&) noexcept = default;

void Optimizer::set_adam_options(const AdamOptions &opts) noexcept
{
  impl_->adam_opts = opts;
}

Result<void> Optimizer::reset_state()
{
  impl_->adam_step = 0;
  if (!impl_->scene_ready)
    return {};
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::reset_state during an active batch"});

  auto *cimpl = impl_->ctx->impl();
  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  const UINT64 num_pos_u32 = static_cast<UINT64>(impl_->num_vertices) * 3ULL;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_m, num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_v, num_pos_u32, 0u); !ok)
    return ok;
  return cimpl->submit_and_wait();
}

Result<Optimizer> Optimizer::create(Context &ctx, Resolution res, int attr_channels)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  if (auto ok = ::barygrad::detail::validate_resolution_channels(res, attr_channels); !ok)
    return std::unexpected(ok.error());

  auto impl = std::make_unique<Impl>();
  impl->ctx = &ctx;
  impl->res = res;
  impl->attr_channels = attr_channels;

  auto *cimpl = ctx.impl();
  auto *dev = cimpl->device.Get();
  const UINT64 n_pixels = res.num_pixels();
  const UINT64 img_bytes = n_pixels * static_cast<UINT64>(attr_channels) * sizeof(float);
  const UINT64 depth_bytes = n_pixels * sizeof(float);
  const UINT64 depth_id_bytes = n_pixels * sizeof(uint64_t);
  const UINT64 geom_bytes = n_pixels * sizeof(GeometryPixel);
  const UINT64 uv_bytes = n_pixels * 2 * sizeof(float);

  auto alloc_ok = [&](auto &dst, auto res_buf) -> bool
  {
    if (!res_buf)
      return false;
    dst = std::move(*res_buf);
    return true;
  };

  const bool ok =
      alloc_ok(impl->d_depth_id, create_default_uav_buffer(dev, depth_id_bytes)) &&
      alloc_ok(impl->d_geom, create_default_uav_buffer(dev, geom_bytes)) &&
      alloc_ok(impl->d_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_aa, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_target_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_target_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_ok(impl->d_dL_d_aa, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_dL_d_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_ok(impl->d_dL_d_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_ok(impl->d_dL_d_uv, create_default_uav_buffer(dev, uv_bytes)) &&
      alloc_ok(impl->d_dL_d_attr, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_ok(impl->d_dL_d_clip_w, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_ok(impl->d_loss_accum, create_default_uav_buffer(dev, sizeof(uint32_t)));

  if (!ok)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer image buffers"});

  return Optimizer(std::move(impl));
}

Result<void> Optimizer::set_scene(
    const MeshView &mesh,
    VertexAttrView vtx_attr,
    const Mat4 &mvp,
    const RasterizeOptions &opts)
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_scene during an active batch"});
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (vtx_attr.num_channels != impl_->attr_channels || vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (mesh.num_vertices() == 0 || mesh.num_triangles() == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Optimizer::set_scene requires non-empty mesh"});

  auto *cimpl = impl_->ctx->impl();
  auto *dev = cimpl->device.Get();

  impl_->num_vertices = mesh.num_vertices();
  impl_->num_triangles = mesh.num_triangles();
  impl_->mvp = mvp;
  impl_->opts = opts;
  impl_->adam_step = 0;

  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 proj_bytes = static_cast<UINT64>(impl_->num_vertices) * 32ULL;
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 attr_bytes = static_cast<UINT64>(impl_->num_vertices) * static_cast<UINT64>(impl_->attr_channels) * sizeof(float);

  auto up_pos = create_upload_buffer(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = create_upload_buffer(dev, mesh.indices.data(), idx_bytes);
  auto up_attr = create_upload_buffer(dev, vtx_attr.data.data(), attr_bytes);
  auto d_pos = create_default_uav_buffer(dev, pos_bytes);
  auto d_proj = create_default_uav_buffer(dev, proj_bytes);
  auto d_idx = create_default_uav_buffer(dev, idx_bytes);
  auto d_attr = create_default_uav_buffer(dev, attr_bytes);
  auto d_gpos = create_default_uav_buffer(dev, pos_bytes);
  auto d_adam_m = create_default_uav_buffer(dev, pos_bytes);
  auto d_adam_v = create_default_uav_buffer(dev, pos_bytes);

  if (!up_pos || !up_idx || !up_attr || !d_pos || !d_proj || !d_idx || !d_attr ||
      !d_gpos || !d_adam_m || !d_adam_v)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer scene buffers"});

  impl_->d_pos = std::move(*d_pos);
  impl_->d_proj = std::move(*d_proj);
  impl_->d_idx = std::move(*d_idx);
  impl_->d_attr = std::move(*d_attr);
  impl_->d_dL_d_pos = std::move(*d_gpos);
  impl_->d_adam_m = std::move(*d_adam_m);
  impl_->d_adam_v = std::move(*d_adam_v);

  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  auto *cmd = cimpl->cmd_list.Get();
  copy_to_default(cmd, impl_->d_pos, *up_pos, pos_bytes);
  copy_to_default(cmd, impl_->d_idx, *up_idx, idx_bytes);
  copy_to_default(cmd, impl_->d_attr, *up_attr, attr_bytes);
  const UINT64 num_pos_u32 = static_cast<UINT64>(impl_->num_vertices) * 3ULL;
  if (auto ok = cimpl->fill_u32(impl_->d_dL_d_pos, num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_m, num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_v, num_pos_u32, 0u); !ok)
    return ok;

  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->scene_ready = true;
  return {};
}

Result<void> Optimizer::set_target_image(std::span<const float> target_image)
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_target_image during an active batch"});
  const std::size_t expected = impl_->res.num_pixels() * static_cast<std::size_t>(impl_->attr_channels);
  if (target_image.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "target_image span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), target_image.data(), bytes);
  if (!up)
    return std::unexpected(up.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_target_img, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->target_ready = true;
  return {};
}

Result<void> Optimizer::set_target_depth(std::span<const float> target_depth, float depth_weight)
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_target_depth during an active batch"});
  if (!std::isfinite(depth_weight) || depth_weight < 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "depth_weight must be finite and non-negative"});
  const std::size_t expected = impl_->res.num_pixels();
  if (target_depth.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "target_depth span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), target_depth.data(), bytes);
  if (!up)
    return std::unexpected(up.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_target_depth, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->depth_weight = depth_weight;
  return {};
}

Result<float> Optimizer::run(int num_iterations, float learning_rate)
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::run during an active batch"});
  if (!impl_->scene_ready || !impl_->target_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene and set_target_image before run"});
  if (auto ok = ::barygrad::detail::validate_adam_options(impl_->adam_opts); !ok)
    return std::unexpected(ok.error());
  if (!std::isfinite(learning_rate) || learning_rate < 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "learning_rate must be finite and non-negative"});
  if (num_iterations <= 0)
    return 0.0f;
  return impl_->execute_iterations(num_iterations, learning_rate, nullptr, nullptr, 0);
}

Result<std::vector<PassTiming>> Optimizer::profile(int num_iterations, float learning_rate)
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::profile during an active batch"});
  if (!impl_->scene_ready || !impl_->target_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene and set_target_image before profile"});
  if (auto ok = ::barygrad::detail::validate_adam_options(impl_->adam_opts); !ok)
    return std::unexpected(ok.error());
  if (!std::isfinite(learning_rate) || learning_rate < 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "learning_rate must be finite and non-negative"});
  if (num_iterations <= 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_iterations must be >= 1"});

  auto *cimpl = impl_->ctx->impl();
  auto *dev = cimpl->device.Get();

  UINT64 freq = 0;
  HRESULT hr = cimpl->queue->GetTimestampFrequency(&freq);
  if (FAILED(hr) || freq == 0)
    return std::unexpected(make_hr_error("GetTimestampFrequency failed", hr));

  const bool use_depth_loss = (impl_->depth_weight > 0.0f);
  std::vector<std::string> pass_names;
  if (!use_depth_loss)
  {
    pass_names = {
        "ProjectVertices",
        "RasterizeDepthIdProj",
        "RasterizeGeomInterp",
        "AntialiasLossFwd",
        "AntialiasInterpRasterBwd",
        "VertexUpdate",
    };
  }
  else
  {
    pass_names = {
        "ProjectVertices",
        "RasterizeDepthIdProj",
        "RasterizeGeomInterp",
        "AntialiasFwd",
        "LossMse",
        "AntialiasBwd",
        "InterpolateBwd",
        "RasterizeBwd",
        "VertexUpdate",
    };
  }

  const UINT queries_per_iter = static_cast<UINT>(pass_names.size() + 1);
  const UINT total_queries = queries_per_iter * static_cast<UINT>(num_iterations);

  D3D12_QUERY_HEAP_DESC qh_desc{};
  qh_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
  qh_desc.Count = total_queries;
  ComPtr<ID3D12QueryHeap> ts_heap;
  hr = dev->CreateQueryHeap(&qh_desc, IID_PPV_ARGS(&ts_heap));
  if (FAILED(hr))
    return std::unexpected(make_hr_error("CreateQueryHeap(TIMESTAMP) failed", hr));

  auto rb_ts = create_readback_buffer(dev, static_cast<UINT64>(total_queries) * sizeof(uint64_t));
  if (!rb_ts)
    return std::unexpected(rb_ts.error());

  auto run_res = impl_->execute_iterations(num_iterations, learning_rate, ts_heap.Get(), &(*rb_ts), queries_per_iter);
  if (!run_res)
    return std::unexpected(run_res.error());

  std::vector<uint64_t> ticks(total_queries, 0ULL);
  if (auto ok = readback_copy(*rb_ts, ticks.data(), static_cast<UINT64>(total_queries) * sizeof(uint64_t)); !ok)
    return std::unexpected(ok.error());

  const double tick_to_ms = 1000.0 / static_cast<double>(freq);
  std::vector<PassTiming> timings;
  timings.reserve(pass_names.size());
  for (std::size_t p = 0; p < pass_names.size(); ++p)
  {
    double sum_ms = 0.0;
    for (int iter = 0; iter < num_iterations; ++iter)
    {
      const std::size_t base = static_cast<std::size_t>(iter) * queries_per_iter;
      const uint64_t t0 = ticks[base + p];
      const uint64_t t1 = ticks[base + p + 1];
      if (t1 >= t0)
        sum_ms += static_cast<double>(t1 - t0) * tick_to_ms;
    }
    timings.push_back(PassTiming{pass_names[p], sum_ms / static_cast<double>(num_iterations)});
  }

  return timings;
}

Result<void> Optimizer::read_positions(std::span<float> out_positions) const
{
  if (impl_->ctx->is_recording_batch())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::read_positions during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->num_vertices * 3;
  if (out_positions.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_positions span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto rb = create_readback_buffer(cimpl->device.Get(), bytes);
  if (!rb)
    return std::unexpected(rb.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_readback(cimpl->cmd_list.Get(), *rb, impl_->d_pos, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  return readback_copy(*rb, out_positions.data(), bytes);
}

} // namespace barygrad::d3d12

#endif // _WIN32
