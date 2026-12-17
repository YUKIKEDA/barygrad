#include "barygrad/d3d12/optimizer.hpp"

#ifdef _WIN32

#include "barygrad/cpu/ops.hpp"
#include "barygrad/d3d12/ops.hpp"
#include "core/math_internal.hpp"
#include "core/validation_internal.hpp"
#include "d3d12/d3d12_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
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

struct alignas(16) RasterDepthFastCb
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
  uint32_t raster_flags;
  uint32_t pad[3];
};
static_assert(sizeof(RasterDepthFastCb) == 112);

struct alignas(16) RasterGeomInterpFastCb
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
static_assert(sizeof(RasterGeomInterpFastCb) == 96);

struct alignas(16) InterpAaFastCb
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
static_assert(sizeof(InterpAaFastCb) == 96);

struct alignas(16) RasterDepthCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t cull_mode;
  uint32_t raster_flags;
  float edge_epsilon;
  float min_depth;
  float max_depth;
  float near_w_epsilon;
  float sample_offset_x;
  float sample_offset_y;
  float m11;
  uint32_t max_large_tiles;
  float pad[2];
};
static_assert(sizeof(RasterDepthCb) == 208);

struct alignas(16) RasterGeomCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t raster_flags;
  float clear_depth;
  float near_w_epsilon;
  float m11;
  float sample_offset_x;
  float sample_offset_y;
  float edge_epsilon;
  float pad;
};
static_assert(sizeof(RasterGeomCb) == 192);

struct alignas(16) InterpFwdCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  float background_value;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t raster_flags;
  uint32_t pad;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
};
static_assert(sizeof(InterpFwdCb) == 112);

struct alignas(16) InterpAaCb
{
  HlslMat4 mvp;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t flags;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t raster_flags;
  uint32_t w_offset;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  float sample_offset_x;
  float sample_offset_y;
  uint32_t pad3[2];
};
static_assert(sizeof(InterpAaCb) == 128);

struct alignas(16) EdgeGradBwdCb
{
  HlslMat4 world_to_pix;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_channels;
  uint32_t num_vertices;
  uint32_t num_triangles;
  float sample_offset_x;
  float sample_offset_y;
  uint32_t pad0;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
};
static_assert(sizeof(EdgeGradBwdCb) == 112);

struct alignas(16) RasterBwdCb
{
  HlslMat4 mvp;
  HlslMat4 ndc_to_world;
  uint32_t res_x;
  uint32_t res_y;
  uint32_t num_vertices;
  uint32_t num_triangles;
  uint32_t vp_x;
  uint32_t vp_y;
  uint32_t vp_w;
  uint32_t vp_h;
  uint32_t flags;
  uint32_t raster_flags;
  float sample_offset_x;
  float sample_offset_y;
};
static_assert(sizeof(RasterBwdCb) == 176);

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

struct alignas(16) VertexUpdateCb
{
  uint32_t num_floats;
  float learning_rate;
  uint32_t mode_flags; // bit 0: zero_grad, bit 1: read & zero pos_accum_i64
  float eps;
  float beta1;
  float beta2;
  float inv_bc1;
  float inv_bc2;
};

struct alignas(16) ExtractSilCb
{
  uint32_t num_pixels;
  float foreground_value;
  float background_value;
  uint32_t pad;
};
static_assert(sizeof(ExtractSilCb) == 16);

[[nodiscard]] inline GpuBuffer &raw_gpu(DeviceBuffer &buf) noexcept
{
  return buf.impl()->gpu;
}

[[nodiscard]] inline const GpuBuffer &raw_gpu(const DeviceBuffer &buf) noexcept
{
  return buf.impl()->gpu;
}

[[nodiscard]] inline float effective_z_init(const RasterizeOptions &opts) noexcept
{
  const float default_z = (opts.depth_compare == DepthCompare::Greater)
                              ? -std::numeric_limits<float>::infinity()
                              : std::numeric_limits<float>::infinity();
  return opts.z_buffer_init.value_or(default_z);
}

inline void copy_to_readback_slice(
    ID3D12GraphicsCommandList *cmd,
    GpuBuffer &dst_readback,
    UINT64 dst_offset,
    GpuBuffer &src_default,
    UINT64 src_offset,
    UINT64 size_bytes)
{
  if (size_bytes == 0)
    return;
  transition(cmd, src_default, D3D12_RESOURCE_STATE_COPY_SOURCE);
  cmd->CopyBufferRegion(dst_readback.resource.Get(), dst_offset, src_default.resource.Get(), src_offset, size_bytes);
}

[[nodiscard]] inline Result<void> readback_copy_slice(
    const GpuBuffer &readback,
    UINT64 src_offset,
    void *dst,
    UINT64 size_bytes)
{
  if (size_bytes == 0)
    return {};
  void *mapped = nullptr;
  D3D12_RANGE range{static_cast<SIZE_T>(src_offset), static_cast<SIZE_T>(src_offset + size_bytes)};
  const HRESULT hr = readback.resource->Map(0, &range, &mapped);
  if (FAILED(hr))
    return std::unexpected(make_hr_error("Readback buffer Map failed", hr));
  std::memcpy(dst, static_cast<const uint8_t *>(mapped) + src_offset, static_cast<std::size_t>(size_bytes));
  D3D12_RANGE empty_write{0, 0};
  readback.resource->Unmap(0, &empty_write);
  return {};
}

[[nodiscard]] inline float u32_bits_to_f32(uint32_t bits) noexcept
{
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(float));
  return v;
}

struct ActivePassPlan
{
  bool fast_path = false;
  bool render_loss = true;
  bool img_fwd_bwd = false;
  bool sil_fwd_bwd = false;
  bool raster_bwd = false;
  bool laplacian = false;
  bool normal = false;
  bool custom_post_bwd = false;
  bool custom_filter = false;
  bool elastic_builtin = false;
  bool custom_update = false;
  bool builtin_update = false;
  bool aa_passthrough = false;
  bool uniform_adam = false;
  std::vector<std::string> names;
};

[[nodiscard]] ActivePassPlan build_pass_plan(
    bool fast_path,
    bool enable_render_loss,
    bool use_img_loss,
    bool use_depth_loss,
    bool use_sil_loss,
    bool use_lap,
    bool use_norm,
    bool use_elastic,
    AntialiasMode aa_mode,
    OptimizerKind opt_kind,
    const std::array<GpuStageCallback, 3> &stage_cbs,
    bool enable_regularizers,
    bool enable_gradient_filter,
    bool enable_parameter_update,
    std::size_t num_vertices)
{
  ActivePassPlan plan{};
  plan.fast_path = fast_path;
  plan.aa_passthrough = (aa_mode == AntialiasMode::EdgeGradPassthrough);
  plan.uniform_adam = (opt_kind == OptimizerKind::UniformAdam);

  if (fast_path)
  {
    plan.render_loss = true;
    plan.img_fwd_bwd = true;
    plan.raster_bwd = true;
    plan.builtin_update = true;
    plan.names = {
        "ProjectVertices",
        "RasterizeDepthIdProj",
        "RasterizeGeomInterp",
        "AntialiasLossFwd",
        "AntialiasInterpRasterBwd",
        "VertexUpdate",
    };
    return plan;
  }

  plan.render_loss = enable_render_loss;
  plan.img_fwd_bwd = enable_render_loss && use_img_loss;
  plan.sil_fwd_bwd = enable_render_loss && use_sil_loss;
  plan.raster_bwd = enable_render_loss && (use_img_loss || use_depth_loss);
  plan.laplacian = enable_regularizers && use_lap;
  plan.normal = enable_regularizers && use_norm;
  plan.custom_post_bwd = static_cast<bool>(stage_cbs[static_cast<std::size_t>(GpuStageSlot::PostBackward)]);
  plan.custom_filter = static_cast<bool>(stage_cbs[static_cast<std::size_t>(GpuStageSlot::GradientFilter)]);
  plan.elastic_builtin = !plan.custom_filter && enable_gradient_filter && use_elastic && (num_vertices > 0);
  plan.custom_update = static_cast<bool>(stage_cbs[static_cast<std::size_t>(GpuStageSlot::ParameterUpdate)]);
  plan.builtin_update = !plan.custom_update && enable_parameter_update;

  if (plan.render_loss)
  {
    plan.names.push_back("RasterizeDepthId");
    plan.names.push_back("RasterizeGeom");
    if (plan.img_fwd_bwd)
    {
      plan.names.push_back("InterpolateFwd");
      plan.names.push_back(plan.aa_passthrough ? "AntialiasPassthroughCopy" : "AntialiasFwd");
    }
    if (plan.sil_fwd_bwd)
      plan.names.push_back("ExtractSilhouette");
    plan.names.push_back("LossGeneral");
    if (plan.img_fwd_bwd)
    {
      plan.names.push_back(plan.aa_passthrough ? "EdgeGradBwd" : "AntialiasBwd");
      plan.names.push_back("InterpolateRasterizeBwd");
    }
    if (plan.sil_fwd_bwd)
      plan.names.push_back(plan.aa_passthrough ? "EdgeGradBwdSil" : "AntialiasBwdSil");
    if (!plan.img_fwd_bwd && plan.raster_bwd)
      plan.names.push_back("RasterizeBwd");
  }
  if (plan.laplacian)
    plan.names.push_back("LaplacianRegularizer");
  if (plan.normal)
    plan.names.push_back("NormalRegularizer");
  if (plan.custom_post_bwd)
    plan.names.push_back("CustomPostBackward");
  if (plan.custom_filter)
    plan.names.push_back("CustomGradientFilter");
  else if (plan.elastic_builtin)
    plan.names.push_back("ElasticFilter");
  if (plan.custom_update)
    plan.names.push_back("CustomParameterUpdate");
  else if (plan.builtin_update)
    plan.names.push_back(plan.uniform_adam ? "UniformAdam" : "VertexUpdate");

  return plan;
}

class StageCallbackBatchGuard
{
public:
  explicit StageCallbackBatchGuard(Context::Impl *cimpl) noexcept : cimpl_(cimpl)
  {
    prev_in_batch_ = cimpl_->in_batch;
    prev_suppress_ = cimpl_->suppress_batch_tdr_flush;
    cimpl_->in_batch = true;
    cimpl_->suppress_batch_tdr_flush = true;
  }

  ~StageCallbackBatchGuard() noexcept
  {
    cimpl_->in_batch = prev_in_batch_;
    cimpl_->suppress_batch_tdr_flush = prev_suppress_;
  }

  StageCallbackBatchGuard(const StageCallbackBatchGuard &) = delete;
  StageCallbackBatchGuard &operator=(const StageCallbackBatchGuard &) = delete;

private:
  Context::Impl *cimpl_;
  bool prev_in_batch_ = false;
  bool prev_suppress_ = false;
};

} // namespace

struct Optimizer::Impl
{
  Context *ctx = nullptr;
  Resolution res{};
  int attr_channels = 3;

  std::size_t num_vertices = 0;
  std::size_t num_triangles = 0;
  std::vector<Mat4> mvps;
  std::vector<Viewport> viewports;
  std::vector<HlslMat4> ndc_to_worlds;
  RasterizeOptions opts{};

  bool enable_render_loss = true;
  bool enable_regularizers = true;
  bool enable_gradient_filter = true;
  bool enable_parameter_update = true;
  AntialiasMode aa_mode = AntialiasMode::AnalyticalBlend;
  CompositeLossOptions loss_opts{};
  LaplacianRegularizerOptions laplacian_opts{0.0f, false};
  NormalRegularizerOptions normal_opts{0.0f, 1e-12f};
  OptimizerKind opt_kind = OptimizerKind::Adam;
  UniformAdamOptions uadam_opts{};
  ElasticFilterOptions elastic_opts{};
  AdamOptions adam_opts{};
  std::array<GpuStageCallback, 3> stage_callbacks{};
  uint32_t update_substeps = 1u;

  uint64_t adam_step = 0;
  float lap_initial_area = 0.0f;
  bool scene_ready = false;
  bool target_img_ready = false;
  bool target_depth_ready = false;
  bool target_sil_ready = false;
  bool custom_elastic_radii_ready = false;
  bool custom_elastic_comp_ready = false;

  // Persistent GPU buffers (DEFAULT heap, DeviceBuffer where publicly exposable)
  DeviceBuffer dev_pos;
  GpuBuffer d_proj; // ProjectedVertex cache (32 bytes/vertex)
  DeviceBuffer dev_idx;
  DeviceBuffer dev_attr;
  GpuBuffer d_depth_id;
  DeviceBuffer dev_geom;
  DeviceBuffer dev_img;
  DeviceBuffer dev_aa;
  GpuBuffer d_target_img;
  GpuBuffer d_target_depth;
  DeviceBuffer dev_sil_1ch;
  DeviceBuffer dev_sil_aa_1ch;
  GpuBuffer d_target_sil;
  GpuBuffer d_dL_d_aa;
  GpuBuffer d_dL_d_img;
  GpuBuffer d_dL_d_depth;
  GpuBuffer d_dL_d_sil;
  GpuBuffer d_dL_d_sil_img;
  GpuBuffer d_dL_d_uv;
  GpuBuffer d_dL_d_attr;
  GpuBuffer d_dL_d_clip_w;
  DeviceBuffer dev_dL_d_pos;
  GpuBuffer d_adam_m;   // 1st moment for UniformAdam (g1)
  GpuBuffer d_adam_mv;  // interleaved float2(m, v) for Adam (2 * pos_bytes)
  GpuBuffer d_uadam_g2;
  GpuBuffer d_uadam_state;
  GpuBuffer d_lap_offsets;
  GpuBuffer d_lap_nbrs;
  GpuBuffer d_lap_init;
  GpuBuffer d_lap_diff;
  GpuBuffer d_norm_u0;
  GpuBuffer d_norm_mask;
  GpuBuffer d_norm_inc_offsets;
  GpuBuffer d_norm_inc_entries;
  GpuBuffer d_norm_grad_normals;
  GpuBuffer d_elastic_radii;
  GpuBuffer d_elastic_auto_comp;
  GpuBuffer d_elastic_custom_comp;
  GpuBuffer d_dL_d_pos_filtered;
  GpuBuffer d_substep_rhs;
  DeviceBuffer dev_loss_accum; // 8 uint32 words (32 bytes)
  GpuBuffer d_lap_loss_accum;  // 4 bytes (used when record_loss_breakdown is enabled)
  GpuBuffer d_norm_loss_accum; // 4 bytes (used when record_loss_breakdown is enabled)
  DeviceBuffer dev_snap_depth; // H * W * float (used for snapshot / read_depth)
  std::unique_ptr<GpuElasticFilter> elastic_filter;

  [[nodiscard]] bool has_any_stage_callback() const noexcept
  {
    return static_cast<bool>(stage_callbacks[0]) ||
           static_cast<bool>(stage_callbacks[1]) ||
           static_cast<bool>(stage_callbacks[2]);
  }

  [[nodiscard]] bool is_fast_path(const RunOptions *run_opts = nullptr) const noexcept
  {
    if (update_substeps != 1u)
      return false;
    if (!enable_render_loss || !enable_regularizers || !enable_gradient_filter || !enable_parameter_update)
      return false;
    if (has_any_stage_callback())
      return false;
    if (run_opts != nullptr && (run_opts->record_loss_breakdown || run_opts->capture_image))
      return false;
    const bool img_default =
        loss_opts.image.enabled &&
        loss_opts.image.kind == LossKind::L2 &&
        loss_opts.image.denominator == LossDenominator::AllPixels &&
        loss_opts.image.weight == 1.0f &&
        !loss_opts.image.foreground_only;
    const bool use_depth_loss = loss_opts.depth.enabled && (loss_opts.depth.weight > 0.0f);
    const bool use_sil_loss = loss_opts.silhouette.enabled && (loss_opts.silhouette.weight > 0.0f);
    const bool use_reg = (laplacian_opts.weight > 0.0f) || (normal_opts.weight > 0.0f);
    const bool full_single =
        (mvps.size() == 1) && (viewports.size() == 1) &&
        (viewports[0].x == 0 && viewports[0].y == 0 &&
         viewports[0].width == res.width && viewports[0].height == res.height);
    return full_single && opts.is_default_fast_path() &&
           (aa_mode == AntialiasMode::AnalyticalBlend) &&
           img_default && !use_depth_loss && !use_sil_loss && !use_reg && !elastic_opts.enabled &&
           (opt_kind == OptimizerKind::Adam);
  }

  [[nodiscard]] OptimizerGpuBuffers build_gpu_buffers_view(
      uint32_t substep_idx = 0u,
      uint32_t total_substeps = 1u) noexcept
  {
    OptimizerGpuBuffers view{};
    view.positions = &dev_pos;
    view.indices = &dev_idx;
    view.vertex_attributes = &dev_attr;
    view.position_gradients = &dev_dL_d_pos;
    view.geometry = &dev_geom;
    view.image = &dev_aa;
    view.silhouette =
        (enable_render_loss && loss_opts.silhouette.enabled && loss_opts.silhouette.weight > 0.0f &&
         aa_mode == AntialiasMode::AnalyticalBlend)
            ? &dev_sil_aa_1ch
            : &dev_sil_1ch;
    view.loss_accumulator = &dev_loss_accum;
    view.resolution = res;
    view.attr_channels = attr_channels;
    view.num_vertices = num_vertices;
    view.num_triangles = num_triangles;
    view.substep = substep_idx;
    view.num_substeps = total_substeps;
    return view;
  }

  [[nodiscard]] Result<void> validate_run_config(int num_iterations, const RunOptions &run_opts) const
  {
    if (update_substeps == 0u)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "update_substeps must be >= 1"});
    if (ctx->is_recording_batch() || ctx->impl()->suppress_batch_tdr_flush)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer method during an active batch"});
    if (!scene_ready)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::run/profile"});
    if (auto ok = ::barygrad::detail::validate_antialias_mode(aa_mode); !ok)
      return ok;
    if (auto ok = ::barygrad::detail::validate_composite_loss_options(loss_opts); !ok)
      return ok;
    if (auto ok = ::barygrad::detail::validate_laplacian_options(laplacian_opts); !ok)
      return ok;
    if (laplacian_opts.weight > 0.0f && laplacian_opts.normalize_by_initial_area && lap_initial_area <= 1e-20f)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "Initial mesh surface area is zero for normalize_by_initial_area"});
    if (auto ok = ::barygrad::detail::validate_normal_options(normal_opts); !ok)
      return ok;
    if (elastic_opts.enabled)
    {
      if (auto ok = ::barygrad::detail::validate_elastic_filter_options(elastic_opts); !ok)
        return ok;
    }
    if (auto ok = ::barygrad::detail::validate_optimizer_kind(opt_kind); !ok)
      return ok;
    if (opt_kind == OptimizerKind::Adam)
    {
      if (auto ok = ::barygrad::detail::validate_adam_options(adam_opts); !ok)
        return ok;
    }
    else
    {
      if (auto ok = ::barygrad::detail::validate_uniform_adam_options(uadam_opts); !ok)
        return ok;
      if ((num_vertices * 3ULL) % uadam_opts.vector_dim != 0)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "3 * num_vertices must be divisible by vector_dim"});
    }
    if (enable_render_loss)
    {
      if (loss_opts.image.enabled && loss_opts.image.weight > 0.0f && !target_img_ready)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_target_image when image loss is enabled"});
      if (loss_opts.depth.enabled && loss_opts.depth.weight > 0.0f && !target_depth_ready)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_target_depth when depth loss is enabled"});
      if (loss_opts.silhouette.enabled && loss_opts.silhouette.weight > 0.0f && !target_sil_ready)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_target_silhouette when silhouette loss is enabled"});
    }
    if (!std::isfinite(run_opts.learning_rate))
      return std::unexpected(Error{ErrorCode::InvalidArgument, "learning_rate must be finite"});
    if (run_opts.snapshot_interval < 0)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "snapshot_interval must be >= 0"});
    for (int it : run_opts.snapshot_iterations)
    {
      if (it < 0 || (num_iterations > 0 && it >= num_iterations))
        return std::unexpected(Error{ErrorCode::InvalidArgument, "snapshot_iterations entry out of range"});
    }
    return {};
  }

  Result<RunResult> execute_iterations(
      int num_iterations,
      const RunOptions &run_opts,
      ProgressCallback on_progress)
  {
    RunResult out{};
    if (num_iterations <= 0)
      return out;

    auto *cimpl = ctx->impl();
    auto *dev = cimpl->device.Get();

    const UINT w = static_cast<UINT>(res.width);
    const UINT h = static_cast<UINT>(res.height);
    const UINT gx = div_ceil(w, 8);
    const UINT gy = div_ceil(h, 8);
    const UINT64 n_pixels = res.num_pixels();
    const UINT64 pos_bytes = static_cast<UINT64>(num_vertices) * 3ULL * sizeof(float);
    const UINT64 depth_bytes = n_pixels * sizeof(float);
    const UINT64 img_bytes = n_pixels * static_cast<UINT64>(attr_channels) * sizeof(float);
    const UINT64 sil_bytes = n_pixels * sizeof(float);

    const bool fast_path = is_fast_path(&run_opts);
    const bool covers_full = viewports_cover_canvas(viewports, res);
    const float effective_lr =
        (run_opts.learning_rate > 0.0f)
            ? run_opts.learning_rate
            : ((opt_kind == OptimizerKind::Adam) ? adam_opts.lr : uadam_opts.lr);

    const bool use_img_loss = enable_render_loss && loss_opts.image.enabled && (loss_opts.image.weight > 0.0f);
    const bool use_depth_loss = enable_render_loss && loss_opts.depth.enabled && (loss_opts.depth.weight > 0.0f);
    const bool use_sil_loss = enable_render_loss && loss_opts.silhouette.enabled && (loss_opts.silhouette.weight > 0.0f);
    const bool use_lap = enable_regularizers && (laplacian_opts.weight > 0.0f);
    const bool use_norm = enable_regularizers && (normal_opts.weight > 0.0f);
    const bool has_custom_filter = static_cast<bool>(stage_callbacks[static_cast<std::size_t>(GpuStageSlot::GradientFilter)]);
    const bool use_elastic = !has_custom_filter && enable_gradient_filter && elastic_opts.enabled;
    const bool has_custom_update = static_cast<bool>(stage_callbacks[static_cast<std::size_t>(GpuStageSlot::ParameterUpdate)]);
    const bool clear_grad_each_iter = has_custom_update || !enable_parameter_update;
    const ElasticFilterMethod elastic_method =
        use_elastic
            ? resolve_elastic_gpu_method(elastic_opts, num_vertices, num_vertices)
            : ElasticFilterMethod::BruteForce;
    GpuBuffer *active_elastic_comp =
        custom_elastic_comp_ready
            ? &d_elastic_custom_comp
            : (elastic_opts.isolate_connected_components ? &d_elastic_auto_comp : nullptr);
    const bool any_fg_denom =
        enable_render_loss &&
        ((use_img_loss && loss_opts.image.denominator == LossDenominator::ForegroundPixels) ||
         (use_depth_loss && loss_opts.depth.denominator == LossDenominator::ForegroundPixels) ||
         (use_sil_loss && loss_opts.silhouette.denominator == LossDenominator::ForegroundPixels));

    const ActivePassPlan pass_plan = build_pass_plan(
        fast_path, enable_render_loss,
        use_img_loss, use_depth_loss, use_sil_loss,
        use_lap, use_norm, use_elastic,
        aa_mode, opt_kind, stage_callbacks,
        enable_regularizers, enable_gradient_filter, enable_parameter_update,
        num_vertices);

    // Build snapshot mask across iterations [0..num_iterations-1]
    std::vector<uint8_t> snap_mask(static_cast<std::size_t>(num_iterations), 0u);
    if (run_opts.snapshot_interval > 0)
    {
      for (int i = run_opts.snapshot_interval - 1; i < num_iterations; i += run_opts.snapshot_interval)
        snap_mask[static_cast<std::size_t>(i)] = 1u;
    }
    if (run_opts.snapshot_include_last)
      snap_mask[static_cast<std::size_t>(num_iterations - 1)] = 1u;
    for (int it : run_opts.snapshot_iterations)
      snap_mask[static_cast<std::size_t>(it)] = 1u;

    bool any_snapshots = false;
    for (uint8_t m : snap_mask)
    {
      if (m != 0u)
      {
        any_snapshots = true;
        break;
      }
    }
    const bool want_capture_payload =
        run_opts.capture_positions || run_opts.capture_depth ||
        run_opts.capture_image || run_opts.capture_silhouette;
    const bool snap_img_explicit_extract = any_snapshots && run_opts.capture_image && !use_img_loss;
    const bool snap_sil_explicit_extract = any_snapshots && run_opts.capture_silhouette && !(enable_render_loss && use_sil_loss);
    const bool snap_depth_explicit = any_snapshots && run_opts.capture_depth;
    const bool snap_need_extra_raster =
        any_snapshots && !enable_render_loss &&
        (run_opts.capture_depth || run_opts.capture_image || run_opts.capture_silhouette);

    const uint64_t substep_count = static_cast<uint64_t>(std::max(1u, update_substeps));
    const uint64_t elastic_work =
        use_elastic
            ? ((elastic_method == ElasticFilterMethod::BruteForce)
                   ? std::max<uint64_t>(1ULL, (static_cast<uint64_t>(num_vertices) * static_cast<uint64_t>(num_vertices)) / 16ULL)
                   : std::max<uint64_t>(1ULL, static_cast<uint64_t>(num_vertices) * 64ULL))
            : 0ULL;
    const uint64_t update_work =
        (pass_plan.custom_update || pass_plan.builtin_update)
            ? (static_cast<uint64_t>(num_vertices) * 4ULL)
            : 0ULL;
    const uint64_t substep_work = substep_count * (elastic_work + update_work);
    const uint64_t work_per_iter = std::max<uint64_t>(
        1ULL,
        static_cast<uint64_t>(num_vertices) * 4ULL +
            static_cast<uint64_t>(mvps.size()) * static_cast<uint64_t>(num_triangles) +
            static_cast<uint64_t>(n_pixels) * 4ULL +
            substep_work);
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

    // Pre-allocate CBVs & readback buffers
    constexpr UINT64 kCbStride = 256;
    const std::size_t upd_slots_per_chunk =
        static_cast<std::size_t>(chunk_cap) * static_cast<std::size_t>(update_substeps);
    auto cb_upd = create_upload_buffer(dev, nullptr, static_cast<UINT64>(upd_slots_per_chunk) * kCbStride);
    auto rb_loss_hist = create_readback_buffer(dev, static_cast<UINT64>(chunk_cap) * sizeof(uint32_t));
    if (!cb_upd || !rb_loss_hist)
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer CBVs"});

    GpuBuffer rb_breakdown;
    constexpr UINT64 kBreakdownStride = 32; // [0]=render_total, [1]=fg, [2]=img, [3]=depth, [4]=sil, [5]=lap, [6]=norm
    if (run_opts.record_loss_breakdown)
    {
      auto r_bd = create_readback_buffer(dev, static_cast<UINT64>(chunk_cap) * kBreakdownStride);
      if (!r_bd)
        return std::unexpected(r_bd.error());
      rb_breakdown = std::move(*r_bd);
    }

    // Timestamp query heap & readback (chunk-sized to bound memory even for huge iteration counts)
    ComPtr<ID3D12QueryHeap> ts_heap;
    GpuBuffer rb_ts;
    double tick_to_ms = 0.0;
    const bool has_filter_pass = pass_plan.custom_filter || pass_plan.elastic_builtin;
    const bool has_update_pass = pass_plan.custom_update || pass_plan.builtin_update;
    const UINT k_sub = (has_filter_pass ? 1u : 0u) + (has_update_pass ? 1u : 0u);
    const UINT k_pre = (!pass_plan.names.empty() && k_sub <= static_cast<UINT>(pass_plan.names.size()))
                           ? (static_cast<UINT>(pass_plan.names.size()) - k_sub)
                           : 0u;
    const UINT queries_per_iter = pass_plan.names.empty()
                                      ? 0u
                                      : (fast_path
                                             ? static_cast<UINT>(pass_plan.names.size() + 1)
                                             : (1u + k_pre + static_cast<UINT>(update_substeps) * k_sub));
    if (run_opts.measure_stage_timings && queries_per_iter > 0u)
    {
      UINT64 freq = 0;
      HRESULT hr = cimpl->queue->GetTimestampFrequency(&freq);
      if (FAILED(hr) || freq == 0)
        return std::unexpected(make_hr_error("GetTimestampFrequency failed", hr));
      tick_to_ms = 1000.0 / static_cast<double>(freq);

      const UINT heap_queries = queries_per_iter * static_cast<UINT>(chunk_cap);
      D3D12_QUERY_HEAP_DESC qh_desc{};
      qh_desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
      qh_desc.Count = heap_queries;
      hr = dev->CreateQueryHeap(&qh_desc, IID_PPV_ARGS(&ts_heap));
      if (FAILED(hr))
        return std::unexpected(make_hr_error("CreateQueryHeap(TIMESTAMP) failed", hr));

      auto r_ts = create_readback_buffer(dev, static_cast<UINT64>(heap_queries) * sizeof(uint64_t));
      if (!r_ts)
        return std::unexpected(r_ts.error());
      rb_ts = std::move(*r_ts);
    }

    // Fast path CBVs
    GpuBuffer cb_proj, cb_depth_fast, cb_geom_interp, cb_aa_fast, cb_aa_loss_skip, cb_aa_loss_final;
    GpuBuffer cb_resolve_pos;
    // General path & snapshot helper CBVs
    std::vector<GpuBuffer> cb_projs, cb_clip_projs, cb_depths, cb_geoms, cb_interps, cb_aas, cb_edgegrads, cb_irbwds, cb_rbwds;
    std::vector<GpuBuffer> cb_sil_aas, cb_sil_edgegrads;
    GpuBuffer cb_ext_sil, cb_fg_cnt, cb_loss_skip, cb_loss_final;
    GpuBuffer cb_lap1_skip, cb_lap1_final, cb_lap2;
    GpuBuffer cb_norm_skip, cb_norm_final, cb_norm_gather;
    GpuBuffer cb_el_areas, cb_el_radii, cb_el_filter;
    GpuBuffer cb_uadam;
    GpuBuffer cb_ext_depth;

    if (snap_depth_explicit)
    {
      ExtractGeomChannelCb dcb{static_cast<uint32_t>(n_pixels), 0u, 0u, 0u, 0.0f, {0u, 0u, 0u}};
      auto r_ed = create_cbv_buffer(dev, &dcb, sizeof(dcb));
      if (!r_ed)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate snapshot depth CBV"});
      cb_ext_depth = std::move(*r_ed);
    }

    const bool gen_use_proj_clip =
        !fast_path &&
        use_img_loss &&
        ((encode_raster_flags(opts) & kRasterFlagRayPlane) == 0u) &&
        num_triangles >= 64 &&
        num_vertices > 0 &&
        num_vertices <= n_pixels * 2ULL;

    if (fast_path)
    {
      const Mat4 &mvp = mvps[0];
      ProjectVertsCb proj_cb{};
      proj_cb.mvp = to_hlsl_mat4(mvp);
      proj_cb.res_x = w;
      proj_cb.res_y = h;
      proj_cb.num_vertices = static_cast<uint32_t>(num_vertices);

      RasterDepthFastCb depth_cb{};
      depth_cb.mvp = to_hlsl_mat4(mvp);
      depth_cb.res_x = w;
      depth_cb.res_y = h;
      depth_cb.num_vertices = static_cast<uint32_t>(num_vertices);
      depth_cb.num_triangles = static_cast<uint32_t>(num_triangles);
      depth_cb.cull_mode = static_cast<uint32_t>(opts.cull_mode);
      depth_cb.edge_epsilon = opts.edge_epsilon;
      depth_cb.min_depth = opts.min_depth;
      depth_cb.max_depth = opts.max_depth;
      depth_cb.raster_flags = 0u;

      RasterGeomInterpFastCb geom_interp_cb{};
      geom_interp_cb.mvp = to_hlsl_mat4(mvp);
      geom_interp_cb.res_x = w;
      geom_interp_cb.res_y = h;
      geom_interp_cb.num_vertices = static_cast<uint32_t>(num_vertices);
      geom_interp_cb.num_triangles = static_cast<uint32_t>(num_triangles);
      geom_interp_cb.num_channels = static_cast<uint32_t>(attr_channels);
      geom_interp_cb.clear_depth = opts.clear_depth;
      geom_interp_cb.background_value = 0.0f;

      InterpAaFastCb aa_cb{};
      aa_cb.mvp = to_hlsl_mat4(mvp);
      aa_cb.res_x = w;
      aa_cb.res_y = h;
      aa_cb.num_channels = static_cast<uint32_t>(attr_channels);
      aa_cb.flags = 0u;
      aa_cb.num_vertices = static_cast<uint32_t>(num_vertices);
      aa_cb.num_triangles = static_cast<uint32_t>(num_triangles);

      AntialiasLossFwdCb aa_loss_skip{};
      aa_loss_skip.res_x = w;
      aa_loss_skip.res_y = h;
      aa_loss_skip.num_channels = static_cast<uint32_t>(attr_channels);
      aa_loss_skip.accumulate_loss = 0u;
      aa_loss_skip.num_vertices = static_cast<uint32_t>(num_vertices);
      aa_loss_skip.num_triangles = static_cast<uint32_t>(num_triangles);
      AntialiasLossFwdCb aa_loss_final = aa_loss_skip;
      aa_loss_final.accumulate_loss = 1u;

      auto r1 = create_cbv_buffer(dev, &proj_cb, sizeof(proj_cb));
      auto r2 = create_cbv_buffer(dev, &depth_cb, sizeof(depth_cb));
      auto r3 = create_cbv_buffer(dev, &geom_interp_cb, sizeof(geom_interp_cb));
      auto r4 = create_cbv_buffer(dev, &aa_cb, sizeof(aa_cb));
      auto r5 = create_cbv_buffer(dev, &aa_loss_skip, sizeof(aa_loss_skip));
      auto r6 = create_cbv_buffer(dev, &aa_loss_final, sizeof(aa_loss_final));
      if (!r1 || !r2 || !r3 || !r4 || !r5 || !r6)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer fast-path CBVs"});
      cb_proj = std::move(*r1);
      cb_depth_fast = std::move(*r2);
      cb_geom_interp = std::move(*r3);
      cb_aa_fast = std::move(*r4);
      cb_aa_loss_skip = std::move(*r5);
      cb_aa_loss_final = std::move(*r6);

      if (any_snapshots && run_opts.capture_silhouette)
      {
        ExtractSilCb ext_cb{static_cast<uint32_t>(n_pixels), 1.0f, 0.0f, 0u};
        auto r_es = create_cbv_buffer(dev, &ext_cb, sizeof(ext_cb));
        if (!r_es)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate snapshot silhouette CBV"});
        cb_ext_sil = std::move(*r_es);

        const std::size_t n_cams = mvps.size();
        cb_sil_aas.resize(n_cams);
        const uint32_t rflags = encode_raster_flags(opts);
        for (std::size_t cam = 0; cam < n_cams; ++cam)
        {
          InterpAaCb sil_acb{};
          sil_acb.mvp = to_hlsl_mat4(mvps[cam]);
          sil_acb.res_x = w;
          sil_acb.res_y = h;
          sil_acb.num_channels = 1u;
          sil_acb.flags = 0u;
          sil_acb.num_vertices = static_cast<uint32_t>(num_vertices);
          sil_acb.num_triangles = static_cast<uint32_t>(num_triangles);
          sil_acb.raster_flags = rflags;
          sil_acb.w_offset = 0u;
          sil_acb.vp_x = static_cast<uint32_t>(viewports[cam].x);
          sil_acb.vp_y = static_cast<uint32_t>(viewports[cam].y);
          sil_acb.vp_w = static_cast<uint32_t>(viewports[cam].width);
          sil_acb.vp_h = static_cast<uint32_t>(viewports[cam].height);
          sil_acb.sample_offset_x = opts.sample_offset_x;
          sil_acb.sample_offset_y = opts.sample_offset_y;
          auto r_sa = create_cbv_buffer(dev, &sil_acb, sizeof(sil_acb));
          if (!r_sa)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate snapshot sil AA CBV"});
          cb_sil_aas[cam] = std::move(*r_sa);
        }
      }
    }
    else
    {
      const uint32_t rflags = encode_raster_flags(opts);
      const bool use_proj = (num_triangles >= 64 && num_vertices > 0);
      const uint32_t depth_rflags = rflags | (use_proj ? kRasterFlagUseProjVerts : 0u);
      const float bg_depth = opts.effective_background_depth();
      const std::size_t n_cams = mvps.size();
      const bool need_raster_cbs = enable_render_loss || snap_need_extra_raster;
      const bool need_img_cbs = use_img_loss || snap_img_explicit_extract;
      const bool need_sil_cbs = use_sil_loss || snap_sil_explicit_extract;

      if (need_raster_cbs)
      {
        if (use_proj)
          cb_projs.resize(n_cams);
        cb_depths.resize(n_cams);
        cb_geoms.resize(n_cams);
      }
      if (need_img_cbs || need_sil_cbs || use_depth_loss)
      {
        if (need_img_cbs)
        {
          cb_interps.resize(n_cams);
          cb_aas.resize(n_cams);
          cb_edgegrads.resize(n_cams);
        }
        if (use_img_loss)
          cb_irbwds.resize(n_cams);
        else if (use_depth_loss)
          cb_rbwds.resize(n_cams);
        if (need_sil_cbs)
        {
          cb_sil_aas.resize(n_cams);
          if (use_sil_loss)
            cb_sil_edgegrads.resize(n_cams);
        }
      }

      for (std::size_t cam = 0; cam < n_cams; ++cam)
      {
        const Mat4 &mvp = mvps[cam];
        const Viewport &vp = viewports[cam];

        if (need_raster_cbs)
        {
          if (use_proj)
          {
            ProjectVertsGeneralCb pcb{};
            pcb.mvp = to_hlsl_mat4(mvp);
            pcb.res_x = w;
            pcb.res_y = h;
            pcb.num_vertices = static_cast<uint32_t>(num_vertices);
            pcb.raster_flags = rflags;
            pcb.vp_x = static_cast<uint32_t>(vp.x);
            pcb.vp_y = static_cast<uint32_t>(vp.y);
            pcb.vp_w = static_cast<uint32_t>(vp.width);
            pcb.vp_h = static_cast<uint32_t>(vp.height);
            pcb.sample_offset_x = opts.sample_offset_x;
            pcb.sample_offset_y = opts.sample_offset_y;
            pcb.near_w_epsilon = opts.near_w_epsilon;
            pcb.m11 = mvp[11];
            auto r_p = create_cbv_buffer(dev, &pcb, sizeof(pcb));
            if (!r_p)
              return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ProjectVerticesGeneral CBV"});
            cb_projs[cam] = std::move(*r_p);
          }

          RasterDepthCb dcb{};
          dcb.mvp = to_hlsl_mat4(mvp);
          dcb.ndc_to_world = ndc_to_worlds[cam];
          dcb.res_x = w;
          dcb.res_y = h;
          dcb.num_vertices = static_cast<uint32_t>(num_vertices);
          dcb.num_triangles = static_cast<uint32_t>(num_triangles);
          dcb.vp_x = static_cast<uint32_t>(vp.x);
          dcb.vp_y = static_cast<uint32_t>(vp.y);
          dcb.vp_w = static_cast<uint32_t>(vp.width);
          dcb.vp_h = static_cast<uint32_t>(vp.height);
          dcb.cull_mode = static_cast<uint32_t>(opts.cull_mode);
          dcb.raster_flags = depth_rflags;
          dcb.edge_epsilon = opts.edge_epsilon;
          dcb.min_depth = opts.min_depth;
          dcb.max_depth = opts.max_depth;
          dcb.near_w_epsilon = opts.near_w_epsilon;
          dcb.sample_offset_x = opts.sample_offset_x;
          dcb.sample_offset_y = opts.sample_offset_y;
          dcb.m11 = mvp[11];
          dcb.max_large_tiles = use_proj ? 65535u : 0u;

          RasterGeomCb gcb{};
          gcb.mvp = to_hlsl_mat4(mvp);
          gcb.ndc_to_world = ndc_to_worlds[cam];
          gcb.res_x = w;
          gcb.res_y = h;
          gcb.num_vertices = static_cast<uint32_t>(num_vertices);
          gcb.num_triangles = static_cast<uint32_t>(num_triangles);
          gcb.vp_x = static_cast<uint32_t>(vp.x);
          gcb.vp_y = static_cast<uint32_t>(vp.y);
          gcb.vp_w = static_cast<uint32_t>(vp.width);
          gcb.vp_h = static_cast<uint32_t>(vp.height);
          gcb.raster_flags = rflags;
          gcb.clear_depth = bg_depth;
          gcb.near_w_epsilon = opts.near_w_epsilon;
          gcb.m11 = mvp[11];
          gcb.sample_offset_x = opts.sample_offset_x;
          gcb.sample_offset_y = opts.sample_offset_y;
          gcb.edge_epsilon = opts.edge_epsilon;

          auto r_d = create_cbv_buffer(dev, &dcb, sizeof(dcb));
          auto r_g = create_cbv_buffer(dev, &gcb, sizeof(gcb));
          if (!r_d || !r_g)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer per-camera CBVs"});
          cb_depths[cam] = std::move(*r_d);
          cb_geoms[cam] = std::move(*r_g);
        }

        InterpAaCb acb{};
        acb.mvp = to_hlsl_mat4(mvp);
        acb.res_x = w;
        acb.res_y = h;
        acb.num_channels = static_cast<uint32_t>(attr_channels);
        acb.flags = 0u;
        acb.num_vertices = static_cast<uint32_t>(num_vertices);
        acb.num_triangles = static_cast<uint32_t>(num_triangles);
        acb.raster_flags = rflags;
        acb.w_offset = 0u;
        acb.vp_x = static_cast<uint32_t>(vp.x);
        acb.vp_y = static_cast<uint32_t>(vp.y);
        acb.vp_w = static_cast<uint32_t>(vp.width);
        acb.vp_h = static_cast<uint32_t>(vp.height);
        acb.sample_offset_x = opts.sample_offset_x;
        acb.sample_offset_y = opts.sample_offset_y;

        EdgeGradBwdCb egcb{};
        egcb.world_to_pix = to_hlsl_mat4(::barygrad::detail::build_world_to_local_pix(mvp, vp, opts));
        egcb.res_x = w;
        egcb.res_y = h;
        egcb.num_channels = static_cast<uint32_t>(attr_channels);
        egcb.num_vertices = static_cast<uint32_t>(num_vertices);
        egcb.num_triangles = static_cast<uint32_t>(num_triangles);
        egcb.sample_offset_x = opts.sample_offset_x;
        egcb.sample_offset_y = opts.sample_offset_y;
        egcb.vp_x = static_cast<uint32_t>(vp.x);
        egcb.vp_y = static_cast<uint32_t>(vp.y);
        egcb.vp_w = static_cast<uint32_t>(vp.width);
        egcb.vp_h = static_cast<uint32_t>(vp.height);

        if (need_img_cbs)
        {
          InterpFwdCb icb{};
          icb.mvp = to_hlsl_mat4(mvp);
          icb.res_x = w;
          icb.res_y = h;
          icb.num_channels = static_cast<uint32_t>(attr_channels);
          icb.background_value = 0.0f;
          icb.num_vertices = static_cast<uint32_t>(num_vertices);
          icb.num_triangles = static_cast<uint32_t>(num_triangles);
          icb.raster_flags = rflags;
          icb.vp_x = static_cast<uint32_t>(vp.x);
          icb.vp_y = static_cast<uint32_t>(vp.y);
          icb.vp_w = static_cast<uint32_t>(vp.width);
          icb.vp_h = static_cast<uint32_t>(vp.height);

          auto r_i = create_cbv_buffer(dev, &icb, sizeof(icb));
          auto r_a = create_cbv_buffer(dev, &acb, sizeof(acb));
          auto r_e = create_cbv_buffer(dev, &egcb, sizeof(egcb));
          if (!r_i || !r_a || !r_e)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer image CBVs"});
          cb_interps[cam] = std::move(*r_i);
          cb_aas[cam] = std::move(*r_a);
          cb_edgegrads[cam] = std::move(*r_e);
        }

        if (use_img_loss)
        {
          if (gen_use_proj_clip && cb_clip_projs.empty())
            cb_clip_projs.resize(n_cams);
          if (gen_use_proj_clip)
          {
            ProjectClipVertsCb pccb{to_hlsl_mat4(mvp), static_cast<uint32_t>(num_vertices), {0u, 0u, 0u}};
            auto r_pc = create_cbv_buffer(dev, &pccb, sizeof(pccb));
            if (!r_pc)
              return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ProjectClipVertices CBV"});
            cb_clip_projs[cam] = std::move(*r_pc);
          }

          InterpRastBwdCb ircb{};
          ircb.mvp = to_hlsl_mat4(mvp);
          ircb.ndc_to_world = ndc_to_worlds[cam];
          ircb.res_x = w;
          ircb.res_y = h;
          ircb.num_channels = static_cast<uint32_t>(attr_channels);
          ircb.flags = 1u | (use_depth_loss ? 4u : 0u) | 8u | (gen_use_proj_clip ? 16u : 0u);
          ircb.num_vertices = static_cast<uint32_t>(num_vertices);
          ircb.num_triangles = static_cast<uint32_t>(num_triangles);
          ircb.raster_flags = rflags;
          ircb.sample_offset_x = opts.sample_offset_x;
          ircb.vp_x = static_cast<uint32_t>(vp.x);
          ircb.vp_y = static_cast<uint32_t>(vp.y);
          ircb.vp_w = static_cast<uint32_t>(vp.width);
          ircb.vp_h = static_cast<uint32_t>(vp.height);
          ircb.sample_offset_y = opts.sample_offset_y;
          auto r_ir = create_cbv_buffer(dev, &ircb, sizeof(ircb));
          if (!r_ir)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer InterpolateRasterizeBwd CBV"});
          cb_irbwds[cam] = std::move(*r_ir);
        }
        else if (use_depth_loss)
        {
          RasterBwdCb rcb{};
          rcb.mvp = to_hlsl_mat4(mvp);
          rcb.ndc_to_world = ndc_to_worlds[cam];
          rcb.res_x = w;
          rcb.res_y = h;
          rcb.num_vertices = static_cast<uint32_t>(num_vertices);
          rcb.num_triangles = static_cast<uint32_t>(num_triangles);
          rcb.vp_x = static_cast<uint32_t>(vp.x);
          rcb.vp_y = static_cast<uint32_t>(vp.y);
          rcb.vp_w = static_cast<uint32_t>(vp.width);
          rcb.vp_h = static_cast<uint32_t>(vp.height);
          rcb.flags = 2u;
          rcb.raster_flags = rflags;
          rcb.sample_offset_x = opts.sample_offset_x;
          rcb.sample_offset_y = opts.sample_offset_y;
          auto r_r = create_cbv_buffer(dev, &rcb, sizeof(rcb));
          if (!r_r)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer RasterBwd CBV"});
          cb_rbwds[cam] = std::move(*r_r);
        }

        if (need_sil_cbs)
        {
          InterpAaCb sil_acb = acb;
          sil_acb.num_channels = 1u;
          auto r_sa = create_cbv_buffer(dev, &sil_acb, sizeof(sil_acb));
          if (!r_sa)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer silhouette CBV"});
          cb_sil_aas[cam] = std::move(*r_sa);
          if (use_sil_loss)
          {
            EdgeGradBwdCb sil_egcb = egcb;
            sil_egcb.num_channels = 1u;
            auto r_se = create_cbv_buffer(dev, &sil_egcb, sizeof(sil_egcb));
            if (!r_se)
              return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer silhouette edge CBV"});
            cb_sil_edgegrads[cam] = std::move(*r_se);
          }
        }
      }

      if (need_sil_cbs)
      {
        ExtractSilCb ext_cb{static_cast<uint32_t>(n_pixels), 1.0f, 0.0f, 0u};
        auto r_es = create_cbv_buffer(dev, &ext_cb, sizeof(ext_cb));
        if (!r_es)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ExtractSil CBV"});
        cb_ext_sil = std::move(*r_es);
      }

      if (enable_render_loss)
      {
        CountForegroundCb fg_cb{static_cast<uint32_t>(n_pixels), {0u, 0u, 0u}};
        auto r_fg = create_cbv_buffer(dev, &fg_cb, sizeof(fg_cb));

        LossGeneralCb lg_skip{};
        lg_skip.res_x = w;
        lg_skip.res_y = h;
        lg_skip.img_channels = use_img_loss ? static_cast<uint32_t>(attr_channels) : 0u;
        lg_skip.accumulate_loss = 0u;
        lg_skip.img_flags = encode_loss_term_flags(loss_opts.image, false);
        lg_skip.depth_flags = encode_loss_term_flags(loss_opts.depth, false);
        lg_skip.sil_flags = encode_loss_term_flags(loss_opts.silhouette, false);
        lg_skip.write_mask =
            (use_img_loss ? 1u : 0u) |
            (use_depth_loss ? 2u : 0u) |
            (use_sil_loss ? 4u : 0u);
        lg_skip.img_weight = loss_opts.image.weight;
        lg_skip.depth_weight = loss_opts.depth.weight;
        lg_skip.sil_weight = loss_opts.silhouette.weight;
        LossGeneralCb lg_final = lg_skip;
        lg_final.accumulate_loss = run_opts.record_loss_breakdown ? 3u : 1u;

        auto r_ls = create_cbv_buffer(dev, &lg_skip, sizeof(lg_skip));
        auto r_lf = create_cbv_buffer(dev, &lg_final, sizeof(lg_final));
        if (!r_fg || !r_ls || !r_lf)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer loss CBVs"});
        cb_fg_cnt = std::move(*r_fg);
        cb_loss_skip = std::move(*r_ls);
        cb_loss_final = std::move(*r_lf);
      }

      if (use_lap)
      {
        const double denom = 3.0 * static_cast<double>(num_vertices) *
                             (laplacian_opts.normalize_by_initial_area ? static_cast<double>(lap_initial_area) : 1.0);
        LaplacianMulCb l1_skip{static_cast<uint32_t>(num_vertices), 1u, static_cast<float>(static_cast<double>(laplacian_opts.weight) / denom), 0u};
        LaplacianMulCb l1_final = l1_skip;
        l1_final.accumulate_loss = 1u;
        LaplacianMulCb l2_cb{static_cast<uint32_t>(num_vertices), 2u, static_cast<float>((2.0 * static_cast<double>(laplacian_opts.weight)) / denom), 0u};
        auto rl1s = create_cbv_buffer(dev, &l1_skip, sizeof(l1_skip));
        auto rl1f = create_cbv_buffer(dev, &l1_final, sizeof(l1_final));
        auto rl2 = create_cbv_buffer(dev, &l2_cb, sizeof(l2_cb));
        if (!rl1s || !rl1f || !rl2)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer Laplacian CBVs"});
        cb_lap1_skip = std::move(*rl1s);
        cb_lap1_final = std::move(*rl1f);
        cb_lap2 = std::move(*rl2);
      }

      if (use_norm)
      {
        NormalRegCb n_skip{};
        n_skip.num_vertices = static_cast<uint32_t>(num_vertices);
        n_skip.num_triangles = static_cast<uint32_t>(num_triangles);
        n_skip.weight_inv_3T = static_cast<float>(static_cast<double>(normal_opts.weight) / (3.0 * static_cast<double>(num_triangles)));
        n_skip.eps = normal_opts.eps;
        n_skip.accumulate_loss = 0u;
        n_skip.write_grad = 2u;
        NormalRegCb n_final = n_skip;
        n_final.accumulate_loss = 1u;
        TriNormalsCb ng_cb{static_cast<uint32_t>(num_vertices), static_cast<uint32_t>(num_triangles), {0u, 0u}};
        auto rns = create_cbv_buffer(dev, &n_skip, sizeof(n_skip));
        auto rnf = create_cbv_buffer(dev, &n_final, sizeof(n_final));
        auto rng = create_cbv_buffer(dev, &ng_cb, sizeof(ng_cb));
        if (!rns || !rnf || !rng)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer NormalReg CBVs"});
        cb_norm_skip = std::move(*rns);
        cb_norm_final = std::move(*rnf);
        cb_norm_gather = std::move(*rng);
      }

      if (use_elastic && num_vertices > 0)
      {
        VertexAreasCb va_cb{static_cast<uint32_t>(num_vertices), static_cast<uint32_t>(num_triangles), {0u, 0u}};
        VertexRadiiCb vr_cb{static_cast<uint32_t>(num_vertices), elastic_opts.adaptive_scale, elastic_opts.min_radius, 0u};
        auto r_va = create_cbv_buffer(dev, &va_cb, sizeof(va_cb));
        auto r_vr = create_cbv_buffer(dev, &vr_cb, sizeof(vr_cb));
        if (!r_va || !r_vr)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ElasticFilter CBVs"});
        cb_el_areas = std::move(*r_va);
        cb_el_radii = std::move(*r_vr);

        if (elastic_method == ElasticFilterMethod::BruteForce)
        {
          const ::barygrad::detail::ElasticKernelCoeffs coeffs =
              ::barygrad::detail::compute_elastic_kernel_coeffs(elastic_opts.nu);
          ElasticFilterBruteCb ef_cb{};
          ef_cb.num_sources = static_cast<uint32_t>(num_vertices);
          ef_cb.query_offset = 0u;
          ef_cb.query_count = static_cast<uint32_t>(num_vertices);
          ef_cb.use_per_vertex_rad = (elastic_opts.radius_mode == ElasticRadiusMode::PerVertex) ? 1u : 0u;
          ef_cb.fixed_radius = elastic_opts.fixed_radius;
          ef_cb.min_radius = elastic_opts.min_radius;
          ef_cb.a_minus_b = coeffs.a_minus_b;
          ef_cb.half_a = coeffs.half_a;
          ef_cb.b_val = coeffs.b_val;
          ef_cb.inv_denom = coeffs.inv_denom;
          ef_cb.use_components = (active_elastic_comp != nullptr) ? 1u : 0u;
          auto r_ef = create_cbv_buffer(dev, &ef_cb, sizeof(ef_cb));
          if (!r_ef)
            return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ElasticFilterBrute CBV"});
          cb_el_filter = std::move(*r_ef);
        }
        else
        {
          if (!elastic_filter)
          {
            auto gf = GpuElasticFilter::create(*ctx);
            if (!gf)
              return std::unexpected(gf.error());
            elastic_filter = std::make_unique<GpuElasticFilter>(std::move(*gf));
          }
          if (auto ok = elastic_filter_ensure_capacity(
                  *elastic_filter->impl(),
                  num_vertices,
                  0,
                  false,
                  active_elastic_comp != nullptr,
                  cimpl->in_batch ? &cimpl->scratch : nullptr);
              !ok)
            return std::unexpected(ok.error());
        }
      }
    }

    if (pass_plan.builtin_update && opt_kind == OptimizerKind::UniformAdam)
    {
      UniformAdamCb ucb{};
      ucb.num_elements = static_cast<uint32_t>((num_vertices * 3ULL) / uadam_opts.vector_dim);
      ucb.vector_dim = uadam_opts.vector_dim;
      ucb.policy = static_cast<uint32_t>(uadam_opts.non_finite_policy);
      ucb.zero_grad = 1u;
      ucb.lr = effective_lr;
      ucb.beta1 = uadam_opts.beta1;
      ucb.beta2 = uadam_opts.beta2;
      ucb.eps = uadam_opts.eps;
      ucb.om_b1 = static_cast<float>(1.0 - static_cast<double>(uadam_opts.beta1));
      ucb.om_b2 = static_cast<float>(1.0 - static_cast<double>(uadam_opts.beta2));
      auto r_ua = create_cbv_buffer(dev, &ucb, sizeof(ucb));
      if (!r_ua)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer UniformAdam CBV"});
      cb_uadam = std::move(*r_ua);
    }

    if (fast_path || (enable_render_loss && use_img_loss))
    {
      ResolveGradI64Cb rcb{static_cast<uint32_t>(num_vertices * 3ULL), 0u, {0u, 0u}};
      auto r_res = create_cbv_buffer(dev, &rcb, sizeof(rcb));
      if (!r_res)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ResolveGradI64 CBV"});
      cb_resolve_pos = std::move(*r_res);
    }

    GpuBuffer cb_scale_rhs;
    if (update_substeps > 1u && num_vertices > 0)
    {
      if (!d_substep_rhs.resource || d_substep_rhs.size_bytes < pos_bytes)
      {
        auto r_rhs = create_default_uav_buffer(dev, pos_bytes);
        if (!r_rhs)
          return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer substep rhs buffer"});
        d_substep_rhs = std::move(*r_rhs);
      }
      ScaleCopyF32Cb scb{
          static_cast<uint32_t>(num_vertices * 3ULL),
          static_cast<float>(1.0 / static_cast<double>(update_substeps)),
          {0u, 0u}};
      auto r_sc = create_cbv_buffer(dev, &scb, sizeof(scb));
      if (!r_sc)
        return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer ScaleCopyF32 CBV"});
      cb_scale_rhs = std::move(*r_sc);
    }

    const uint32_t z_init_enc = encode_depth_u32_host(effective_z_init(opts), opts.depth_compare);
    const float bg_depth = opts.effective_background_depth();
    std::vector<uint8_t> upd_cb_blob(upd_slots_per_chunk * kCbStride, 0u);

    if (run_opts.record_loss_history)
      out.loss_history.reserve(static_cast<std::size_t>(num_iterations));
    if (run_opts.record_loss_breakdown)
      out.loss_breakdown_history.reserve(static_cast<std::size_t>(num_iterations));

    const std::size_t num_passes = pass_plan.names.size();
    std::vector<double> timing_sum_ms(num_passes, 0.0);
    std::vector<double> timing_min_ms(num_passes, std::numeric_limits<double>::infinity());
    std::vector<double> timing_max_ms(num_passes, 0.0);

    // Chunk-reusable snapshot staging buffers
    GpuBuffer rb_snap_pos, rb_snap_depth, rb_snap_img, rb_snap_sil;
    std::size_t rb_snap_pos_cap = 0;
    std::size_t rb_snap_depth_cap = 0;
    std::size_t rb_snap_img_cap = 0;
    std::size_t rb_snap_sil_cap = 0;

    auto ensure_rb_cap = [&](GpuBuffer &rb, std::size_t &cap, std::size_t need_slots, UINT64 elem_bytes) -> Result<void>
    {
      if (need_slots == 0 || elem_bytes == 0 || need_slots <= cap)
        return {};
      auto r = create_readback_buffer(dev, static_cast<UINT64>(need_slots) * elem_bytes);
      if (!r)
        return std::unexpected(r.error());
      rb = std::move(*r);
      cap = need_slots;
      return {};
    };

    const UINT64 snap_bytes_per_capture =
        (run_opts.capture_positions ? pos_bytes : 0ULL) +
        (run_opts.capture_depth ? depth_bytes : 0ULL) +
        (run_opts.capture_image ? img_bytes : 0ULL) +
        (run_opts.capture_silhouette ? sil_bytes : 0ULL);

    GpuBuffer &d_pos = raw_gpu(dev_pos);
    GpuBuffer &d_idx = raw_gpu(dev_idx);
    GpuBuffer &d_attr = raw_gpu(dev_attr);
    GpuBuffer &d_geom = raw_gpu(dev_geom);
    GpuBuffer &d_img = raw_gpu(dev_img);
    GpuBuffer &d_aa = raw_gpu(dev_aa);
    GpuBuffer &d_sil_1ch = raw_gpu(dev_sil_1ch);
    GpuBuffer &d_sil_aa_1ch = raw_gpu(dev_sil_aa_1ch);
    GpuBuffer &d_dL_d_pos = raw_gpu(dev_dL_d_pos);
    GpuBuffer &d_loss_accum = raw_gpu(dev_loss_accum);
    GpuBuffer &d_snap_depth = raw_gpu(dev_snap_depth);

    int base_iter = 0;
    while (base_iter < num_iterations)
    {
      int chunk_len = std::min(max_chunk, num_iterations - base_iter);
      // When an on_progress callback is supplied, stop at the next snapshot so the callback
      // runs promptly after that iteration completes on GPU and can request early stopping.
      if (on_progress && any_snapshots)
      {
        for (int k = 0; k < chunk_len; ++k)
        {
          if (snap_mask[static_cast<std::size_t>(base_iter + k)] != 0u)
          {
            chunk_len = k + 1;
            break;
          }
        }
      }
      // Also cap staging memory per chunk (~64 MB) if heavy payload captures are active.
      if (want_capture_payload && snap_bytes_per_capture > 0ULL)
      {
        constexpr UINT64 kMaxSnapStagingBytes = 64ULL * 1024ULL * 1024ULL;
        std::size_t snaps_in_range = 0;
        UINT64 bytes_accum = 0;
        for (int k = 0; k < chunk_len; ++k)
        {
          if (snap_mask[static_cast<std::size_t>(base_iter + k)] != 0u)
          {
            if (snaps_in_range > 0 && (bytes_accum + snap_bytes_per_capture) > kMaxSnapStagingBytes)
            {
              chunk_len = k;
              break;
            }
            ++snaps_in_range;
            bytes_accum += snap_bytes_per_capture;
          }
        }
      }

      std::vector<int> chunk_snap_iters;
      for (int k = 0; k < chunk_len; ++k)
      {
        if (snap_mask[static_cast<std::size_t>(base_iter + k)] != 0u)
          chunk_snap_iters.push_back(base_iter + k);
      }
      const std::size_t chunk_snaps = chunk_snap_iters.size();
      if (chunk_snaps > 0)
      {
        if (run_opts.capture_positions)
        {
          if (auto ok = ensure_rb_cap(rb_snap_pos, rb_snap_pos_cap, chunk_snaps, pos_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_depth)
        {
          if (auto ok = ensure_rb_cap(rb_snap_depth, rb_snap_depth_cap, chunk_snaps, depth_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_image)
        {
          if (auto ok = ensure_rb_cap(rb_snap_img, rb_snap_img_cap, chunk_snaps, img_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_silhouette)
        {
          if (auto ok = ensure_rb_cap(rb_snap_sil, rb_snap_sil_cap, chunk_snaps, sil_bytes); !ok)
            return std::unexpected(ok.error());
        }
      }

      if (pass_plan.builtin_update && opt_kind == OptimizerKind::Adam)
      {
        const UINT64 upd_bytes =
            static_cast<UINT64>(chunk_len) * static_cast<UINT64>(update_substeps) * kCbStride;
        for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
        {
          for (uint32_t s = 0u; s < update_substeps; ++s)
          {
            const std::size_t slot_idx =
                static_cast<std::size_t>(local_iter) * static_cast<std::size_t>(update_substeps) +
                static_cast<std::size_t>(s);
            VertexUpdateCb upd{};
            upd.num_floats = static_cast<uint32_t>(num_vertices * 3);
            upd.learning_rate = effective_lr;
            upd.mode_flags = 1u | (fast_path ? 2u : 0u);
            upd.eps = adam_opts.eps;
            upd.beta1 = adam_opts.beta1;
            upd.beta2 = adam_opts.beta2;
            const double t = static_cast<double>(adam_step + static_cast<uint64_t>(slot_idx) + 1u);
            upd.inv_bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta1), t)));
            upd.inv_bc2 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(upd.beta2), t)));
            std::memcpy(upd_cb_blob.data() + slot_idx * kCbStride, &upd, sizeof(upd));
          }
        }
        if (auto ok = write_upload_buffer(*cb_upd, upd_cb_blob.data(), upd_bytes); !ok)
          return std::unexpected(ok.error());
      }

      cimpl->scratch.reset_cursors();
      if (auto ok = cimpl->begin_commands(); !ok)
        return std::unexpected(ok.error());
      auto *cmd = cimpl->cmd_list.Get();
      const bool need_full_i64 = fast_path || (enable_render_loss && use_img_loss);
      if (need_full_i64 || (!pass_plan.uniform_adam && pass_plan.builtin_update))
      {
        const UINT64 accum_words = need_full_i64 ? (num_vertices * 3ULL) : 1ULL;
        if (auto ok = cimpl->prepare_grad_accum(accum_words, 0ULL); !ok)
          return std::unexpected(ok.error());
        cimpl->grad_accum_dirty = false;
      }

      UINT q_cursor = 0u;
      auto mark_ts = [&]()
      {
        if (ts_heap != nullptr)
          cmd->EndQuery(ts_heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q_cursor++);
      };

      std::size_t snap_cursor = 0;
      for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
      {
        const int global_iter = base_iter + local_iter;
        const bool is_overall_first = (global_iter == 0);
        const bool is_last_iter = (global_iter + 1 == num_iterations);
        const bool is_snap_iter = (snap_mask[static_cast<std::size_t>(global_iter)] != 0u);
        const bool need_loss =
            is_last_iter || is_snap_iter || run_opts.record_loss_history || run_opts.record_loss_breakdown;

        if (is_overall_first)
        {
          if (fast_path)
          {
            if (auto ok = cimpl->fill_u32(d_depth_id, n_pixels * 2ULL, 0x00000000u, 0xFFFFFFFFu, true); !ok)
              return std::unexpected(ok.error());
          }
          if (!clear_grad_each_iter)
          {
            if (auto ok = cimpl->fill_u32(d_dL_d_pos, num_vertices * 3ULL, 0u); !ok)
              return std::unexpected(ok.error());
          }
        }
        if (clear_grad_each_iter)
        {
          if (auto ok = cimpl->fill_u32(d_dL_d_pos, num_vertices * 3ULL, 0u); !ok)
            return std::unexpected(ok.error());
        }
        if (need_loss || (!fast_path && any_fg_denom))
        {
          const UINT64 accum_words = run_opts.record_loss_breakdown ? 8ULL : 2ULL;
          if (auto ok = cimpl->fill_u32(d_loss_accum, accum_words, 0u); !ok)
            return std::unexpected(ok.error());
          if (need_loss && run_opts.record_loss_breakdown)
          {
            if (use_lap)
            {
              if (auto ok = cimpl->fill_u32(d_lap_loss_accum, 1ULL, 0u); !ok)
                return std::unexpected(ok.error());
            }
            if (use_norm)
            {
              if (auto ok = cimpl->fill_u32(d_norm_loss_accum, 1ULL, 0u); !ok)
                return std::unexpected(ok.error());
            }
          }
        }

        if (fast_path)
        {
          mark_ts();

          // 1. ProjectVertices
          transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_proj);
          cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectVertices));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj.gpu_va());
          cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
          mark_ts();

          // 2. RasterizeDepthIdProj
          transition(cmd, d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_depth_id);
          cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeDepthIdProj));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depth_fast.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_proj.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
          cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
          mark_ts();

          // 3. RasterizeGeomInterp
          uav_barrier(cmd, d_depth_id.resource.Get());
          transition(cmd, d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_geom);
          transition_uav(cmd, d_img);
          cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeGeomInterp));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geom_interp.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_attr.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_depth_id.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          // 4. AntialiasLossFwd
          transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition(cmd, d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition(cmd, d_target_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_aa);
          transition_uav(cmd, d_loss_accum);
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasLossFwd));
          cmd->SetComputeRootConstantBufferView(
              kRootCbv0, need_loss ? cb_aa_loss_final.gpu_va() : cb_aa_loss_skip.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_target_img.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_loss_accum.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          // 5. AntialiasInterpRasterBwd
          transition(cmd, d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          transition_uav(cmd, d_dL_d_pos);
          transition_uav(cmd, cimpl->grad_accum_0);
          cimpl->grad_accum_dirty = true;
          cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasInterpRasterBwd));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aa_fast.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv0, d_proj.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_aa.gpu_va());
          cmd->SetComputeRootShaderResourceView(kRootSrv5, d_attr.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, cimpl->grad_accum_0.gpu_va());
          cmd->Dispatch(gx, gy, 1);
          mark_ts();

          // 6. VertexUpdateFusedI64 (resolves pos_accum_i64 + interleaved float2 Adam update)
          uav_barrier(cmd, nullptr);
          transition_uav(cmd, d_pos);
          transition_uav(cmd, d_adam_mv);
          cmd->SetPipelineState(cimpl->pso(ShaderId::VertexUpdateFusedI64));
          cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_upd->gpu_va() + static_cast<UINT64>(local_iter) * kCbStride);
          cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_pos.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_adam_mv.gpu_va());
          cmd->SetComputeRootUnorderedAccessView(kRootUav3, cimpl->grad_accum_0.gpu_va());
          cmd->Dispatch(dispatch_groups_1d(num_vertices * 3), 1, 1);
          uav_barrier(cmd, d_pos.resource.Get());
          cimpl->grad_accum_dirty = false;
          mark_ts();
        }
        else
        {
          if (!pass_plan.names.empty())
            mark_ts();

          if (enable_render_loss)
          {
            if (auto ok = cimpl->fill_u32(d_depth_id, n_pixels * 2ULL, 0x00000000u, z_init_enc, true); !ok)
              return std::unexpected(ok.error());
            if (!covers_full)
            {
              if (auto ok = cimpl->fill_geom_bg(d_geom, n_pixels, bg_depth); !ok)
                return std::unexpected(ok.error());
              if (auto ok = cimpl->fill_u32(d_img, n_pixels * static_cast<UINT64>(attr_channels), 0u); !ok)
                return std::unexpected(ok.error());
              if (auto ok = cimpl->fill_u32(d_dL_d_uv, n_pixels * 2ULL, 0u); !ok)
                return std::unexpected(ok.error());
            }

            // 1. RasterizeDepthId
            transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_depth_id);
            const bool gen_use_proj = !cb_projs.empty();
            const ShaderId depth_shader = select_raster_depth_shader(opts);
            if (!gen_use_proj)
              cmd->SetPipelineState(cimpl->pso(depth_shader));
            if (!cimpl->ensure_large_tile_scratch(65535u))
              return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate large_tile scratch buffers"});
            for (std::size_t cam = 0; cam < mvps.size(); ++cam)
            {
              if (gen_use_proj)
              {
                transition_uav(cmd, d_proj);
                transition_uav(cmd, cimpl->large_tile_args);
                cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectVerticesGeneral));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_projs[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav1, cimpl->large_tile_args.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
                transition(cmd, d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                uav_barrier(cmd, cimpl->large_tile_args.resource.Get());
                cmd->SetPipelineState(cimpl->pso(depth_shader));
              }
              transition_uav(cmd, cimpl->large_tile_queue);
              if (!gen_use_proj)
                transition_uav(cmd, cimpl->large_tile_args);
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depths[cam].gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv2, gen_use_proj ? d_proj.gpu_va() : d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv4, d_pos.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav1, cimpl->large_tile_queue.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav2, cimpl->large_tile_args.gpu_va());
              cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
              if (gen_use_proj && cimpl->indirect_dispatch_sig)
              {
                transition(cmd, cimpl->large_tile_queue, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(cmd, cimpl->large_tile_args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeLargeTri));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depths[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_proj.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, cimpl->large_tile_queue.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv4, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
                cmd->ExecuteIndirect(
                    cimpl->indirect_dispatch_sig.Get(),
                    1,
                    cimpl->large_tile_args.resource.Get(),
                    0,
                    nullptr,
                    0);
                uav_barrier(cmd, d_depth_id.resource.Get());
              }
            }
            mark_ts();

            // 2. RasterizeGeom
            transition(cmd, d_depth_id, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_geom);
            cmd->SetPipelineState(cimpl->pso(select_raster_geom_shader(opts)));
            for (std::size_t cam = 0; cam < mvps.size(); ++cam)
            {
              const Viewport &vp = viewports[cam];
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geoms[cam].gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv2, d_depth_id.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom.gpu_va());
              cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
            }
            mark_ts();

            // 3 & 4. InterpolateFwd + AntialiasFwd
            if (use_img_loss)
            {
              transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition(cmd, d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_img);
              cmd->SetPipelineState(cimpl->pso(ShaderId::InterpolateFwd));
              for (std::size_t cam = 0; cam < mvps.size(); ++cam)
              {
                const Viewport &vp = viewports[cam];
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_interps[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_img.gpu_va());
                cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
              }
              mark_ts();

              if (aa_mode == AntialiasMode::EdgeGradPassthrough)
              {
                copy_default_to_default(cmd, d_aa, d_img, img_bytes);
              }
              else
              {
                if (!covers_full)
                  copy_default_to_default(cmd, d_aa, d_img, img_bytes);
                transition(cmd, d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_aa);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_aa.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                }
              }
              mark_ts();
            }

            // 5. ExtractSilhouette (+ optional 1ch AntialiasFwd)
            if (use_sil_loss)
            {
              transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_sil_1ch);
              cmd->SetPipelineState(cimpl->pso(ShaderId::ExtractSilhouette));
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_ext_sil.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_geom.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_sil_1ch.gpu_va());
              cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);

              if (aa_mode == AntialiasMode::AnalyticalBlend)
              {
                if (!covers_full)
                  copy_default_to_default(cmd, d_sil_aa_1ch, d_sil_1ch, sil_bytes);
                transition(cmd, d_sil_1ch, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_sil_aa_1ch);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_sil_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_sil_1ch.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_sil_aa_1ch.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                }
              }
              mark_ts();
            }

            // 6. LossGeneral (+ optional CountForeground)
            if (any_fg_denom)
            {
              transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_loss_accum);
              cmd->SetPipelineState(cimpl->pso(ShaderId::CountForeground));
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_fg_cnt.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_geom.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_loss_accum.gpu_va());
              cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
              uav_barrier(cmd, d_loss_accum.resource.Get());
            }
            GpuBuffer &sil_pred_buf = (aa_mode == AntialiasMode::AnalyticalBlend) ? d_sil_aa_1ch : d_sil_1ch;
            transition(cmd, d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_target_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_target_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, sil_pred_buf, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_target_sil, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_dL_d_aa);
            transition_uav(cmd, d_dL_d_depth);
            transition_uav(cmd, d_dL_d_sil);
            transition_uav(cmd, d_loss_accum);
            cmd->SetPipelineState(cimpl->pso(ShaderId::LossGeneral));
            cmd->SetComputeRootConstantBufferView(
                kRootCbv0, need_loss ? cb_loss_final.gpu_va() : cb_loss_skip.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_aa.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_target_img.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv3, d_target_depth.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv4, sil_pred_buf.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv5, d_target_sil.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_aa.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_depth.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_dL_d_sil.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav3, d_loss_accum.gpu_va());
            cmd->Dispatch(gx, gy, 1);
            mark_ts();

            // 7. Image backward
            transition_uav(cmd, d_dL_d_pos);
            if (use_img_loss)
            {
              if (aa_mode == AntialiasMode::EdgeGradPassthrough)
              {
                copy_default_to_default(cmd, d_dL_d_img, d_dL_d_aa, img_bytes);
                transition(cmd, d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmd->SetPipelineState(cimpl->pso(ShaderId::EdgeGradBwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_edgegrads[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_aa.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                  uav_barrier(cmd, d_dL_d_pos.resource.Get());
                }
              }
              else
              {
                if (!covers_full)
                  copy_default_to_default(cmd, d_dL_d_img, d_dL_d_aa, img_bytes);
                transition(cmd, d_dL_d_aa, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_dL_d_img);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasBwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_aa.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_img.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                  uav_barrier(cmd, d_dL_d_pos.resource.Get());
                }
              }
              mark_ts();

              uav_barrier(cmd, d_dL_d_pos.resource.Get());
              transition(cmd, d_dL_d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition(cmd, d_dL_d_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_dL_d_attr);
              transition_uav(cmd, cimpl->grad_accum_0);
              cimpl->grad_accum_dirty = true;
              for (std::size_t cam = 0; cam < mvps.size(); ++cam)
              {
                if (gen_use_proj_clip)
                {
                  transition_uav(cmd, d_proj);
                  cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectClipVertices));
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_clip_projs[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj.gpu_va());
                  cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
                  transition(cmd, d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                }
                const Viewport &vp = viewports[cam];
                cmd->SetPipelineState(cimpl->pso(ShaderId::InterpolateRasterizeBwd));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_irbwds[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, gen_use_proj_clip ? d_proj.gpu_va() : d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_img.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv5, d_dL_d_depth.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_attr.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav2, cimpl->grad_accum_0.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav3, cimpl->grad_accum_1.gpu_va());
                cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                if (cam + 1 < mvps.size())
                  uav_barrier(cmd, nullptr);
              }
              if (auto ok = cimpl->record_resolve_grad_i64(
                      cb_resolve_pos.gpu_va(),
                      d_dL_d_pos,
                      d_dL_d_pos,
                      static_cast<uint32_t>(num_vertices * 3ULL),
                      0u);
                  !ok)
                return std::unexpected(ok.error());
              mark_ts();
            }

            // 8. Silhouette backward
            if (use_sil_loss)
            {
              transition(cmd, d_sil_1ch, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition(cmd, d_dL_d_sil, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              if (aa_mode == AntialiasMode::EdgeGradPassthrough)
              {
                cmd->SetPipelineState(cimpl->pso(ShaderId::EdgeGradBwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_sil_edgegrads[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_sil_1ch.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_sil.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                  uav_barrier(cmd, d_dL_d_pos.resource.Get());
                }
              }
              else
              {
                transition_uav(cmd, d_dL_d_sil_img);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasBwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_sil_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_sil_1ch.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_sil.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_sil_img.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                  uav_barrier(cmd, d_dL_d_pos.resource.Get());
                }
              }
              mark_ts();
            }

            // 9. Depth-only RasterizeBwd (when image loss is disabled)
            if (!use_img_loss && use_depth_loss)
            {
              uav_barrier(cmd, d_dL_d_pos.resource.Get());
              transition(cmd, d_dL_d_uv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition(cmd, d_dL_d_depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeBwd));
              for (std::size_t cam = 0; cam < mvps.size(); ++cam)
              {
                const Viewport &vp = viewports[cam];
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_rbwds[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, d_dL_d_uv.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv4, d_dL_d_depth.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
                cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                uav_barrier(cmd, d_dL_d_pos.resource.Get());
              }
              mark_ts();
            }
          } // enable_render_loss

          // 10. LaplacianRegularizer
          if (pass_plan.laplacian)
          {
            GpuBuffer &lap_accum = run_opts.record_loss_breakdown ? d_lap_loss_accum : d_loss_accum;
            transition(cmd, d_lap_offsets, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_lap_nbrs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_lap_init, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_lap_diff);
            transition_uav(cmd, lap_accum);
            cmd->SetPipelineState(cimpl->pso(ShaderId::LaplacianMul));
            cmd->SetComputeRootConstantBufferView(
                kRootCbv0, need_loss ? cb_lap1_final.gpu_va() : cb_lap1_skip.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_lap_offsets.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_lap_nbrs.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv2, d_pos.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv3, d_lap_init.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_lap_diff.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav1, lap_accum.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);

            transition(cmd, d_lap_diff, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_dL_d_pos);
            cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_lap2.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_lap_offsets.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_lap_nbrs.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv2, d_lap_diff.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv3, d_lap_init.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav1, lap_accum.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
            uav_barrier(cmd, d_dL_d_pos.resource.Get());
            mark_ts();
          }

          // 11. NormalRegularizer
          if (pass_plan.normal)
          {
            GpuBuffer &norm_accum = run_opts.record_loss_breakdown ? d_norm_loss_accum : d_loss_accum;
            transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_norm_u0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_norm_mask, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, norm_accum);
            transition_uav(cmd, d_norm_grad_normals);
            cmd->SetPipelineState(cimpl->pso(ShaderId::NormalRegFwdBwd));
            cmd->SetComputeRootConstantBufferView(
                kRootCbv0, need_loss ? cb_norm_final.gpu_va() : cb_norm_skip.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv2, d_norm_u0.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv3, d_norm_mask.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_clip_w.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav1, norm_accum.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_norm_grad_normals.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);

            transition(cmd, d_norm_inc_offsets, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_norm_inc_entries, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_norm_grad_normals, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_dL_d_pos);
            cmd->SetPipelineState(cimpl->pso(ShaderId::NormalRegGatherBwd));
            cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_norm_gather.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv2, d_norm_inc_offsets.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv3, d_norm_inc_entries.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv4, d_norm_grad_normals.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
            uav_barrier(cmd, d_dL_d_pos.resource.Get());
            mark_ts();
          }

          // Helper for custom GPU stage callbacks
          auto invoke_stage = [&](GpuStageSlot slot, uint32_t substep_idx) -> Result<void>
          {
            const auto &cb = stage_callbacks[static_cast<std::size_t>(slot)];
            if (!cb)
              return {};
            transition_uav(cmd, d_dL_d_pos);
            transition_uav(cmd, d_pos);
            OptimizerGpuBuffers bufs = build_gpu_buffers_view(substep_idx, update_substeps);
            StageCallbackBatchGuard guard(cimpl);
            auto res_cb = cb(*ctx, bufs, global_iter);
            if (!res_cb)
              return res_cb;
            cmd->SetComputeRootSignature(cimpl->root_sig.Get());
            transition_uav(cmd, d_dL_d_pos);
            transition_uav(cmd, d_pos);
            return {};
          };

          // 12. CustomPostBackward (once per iteration)
          if (pass_plan.custom_post_bwd)
          {
            if (auto ok = invoke_stage(GpuStageSlot::PostBackward, 0u); !ok)
            {
              cmd->Close();
              return std::unexpected(ok.error());
            }
            mark_ts();
          }

          if (update_substeps > 1u && num_vertices > 0)
          {
            transition(cmd, d_dL_d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_substep_rhs);
            cmd->SetPipelineState(cimpl->pso(ShaderId::ScaleCopyF32));
            cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_scale_rhs.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_dL_d_pos.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_substep_rhs.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(num_vertices * 3ULL), 1, 1);
            transition(cmd, d_substep_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
          }

          GpuBuffer &filter_rhs = (update_substeps > 1u) ? d_substep_rhs : d_dL_d_pos;
          for (uint32_t s = 0u; s < update_substeps; ++s)
          {
            // 13. GradientFilter (Custom or Built-in ElasticFilter)
            if (pass_plan.custom_filter)
            {
              if (update_substeps > 1u && num_vertices > 0)
                copy_default_to_default(cmd, d_dL_d_pos, d_substep_rhs, pos_bytes);
              if (auto ok = invoke_stage(GpuStageSlot::GradientFilter, s); !ok)
              {
                cmd->Close();
                return std::unexpected(ok.error());
              }
              mark_ts();
            }
            else if (pass_plan.elastic_builtin)
            {
              if (elastic_opts.radius_mode == ElasticRadiusMode::PerVertex && !custom_elastic_radii_ready)
              {
                if (auto ok = cimpl->fill_u32(d_elastic_radii, num_vertices, 0u); !ok)
                  return std::unexpected(ok.error());
                if (num_triangles > 0)
                {
                  transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                  transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                  transition_uav(cmd, d_elastic_radii);
                  cmd->SetPipelineState(cimpl->pso(ShaderId::VertexAreas));
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_el_areas.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_elastic_radii.gpu_va());
                  cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
                  uav_barrier(cmd, d_elastic_radii.resource.Get());
                }
                transition_uav(cmd, d_elastic_radii);
                cmd->SetPipelineState(cimpl->pso(ShaderId::VertexRadiiFromAreas));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_el_radii.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_elastic_radii.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
                uav_barrier(cmd, d_elastic_radii.resource.Get());
              }

              if (elastic_method == ElasticFilterMethod::BruteForce)
              {
                GpuBuffer &comp_srv = (active_elastic_comp != nullptr) ? *active_elastic_comp : d_pos;
                transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(cmd, filter_rhs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(cmd, d_elastic_radii, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                if (active_elastic_comp != nullptr)
                  transition(cmd, comp_srv, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_dL_d_pos_filtered);
                cmd->SetPipelineState(cimpl->pso(ShaderId::ElasticFilterBrute));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_el_filter.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, filter_rhs.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, d_elastic_radii.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv4, comp_srv.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv5, comp_srv.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_dL_d_pos_filtered.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
              }
              else
              {
                if (auto ok = elastic_filter_accel_record(
                        cimpl, *elastic_filter->impl(), num_vertices, d_pos, num_vertices, d_pos,
                        filter_rhs, d_dL_d_pos_filtered, elastic_opts, &d_elastic_radii,
                        0, num_vertices, true, false, active_elastic_comp, active_elastic_comp);
                    !ok)
                {
                  cmd->Close();
                  return std::unexpected(ok.error());
                }
              }
              uav_barrier(cmd, d_dL_d_pos_filtered.resource.Get());
              copy_default_to_default(cmd, d_dL_d_pos, d_dL_d_pos_filtered, pos_bytes);
              mark_ts();
            }
            else if (update_substeps > 1u && (pass_plan.custom_update || pass_plan.builtin_update) && num_vertices > 0)
            {
              copy_default_to_default(cmd, d_dL_d_pos, d_substep_rhs, pos_bytes);
            }

            // 14. ParameterUpdate (Custom or Built-in Adam / UniformAdam)
            if (pass_plan.custom_update)
            {
              if (auto ok = invoke_stage(GpuStageSlot::ParameterUpdate, s); !ok)
              {
                cmd->Close();
                return std::unexpected(ok.error());
              }
              mark_ts();
            }
            else if (pass_plan.builtin_update)
            {
              if (opt_kind == OptimizerKind::Adam)
              {
                const UINT64 upd_slot =
                    static_cast<UINT64>(local_iter) * static_cast<UINT64>(update_substeps) +
                    static_cast<UINT64>(s);
                transition_uav(cmd, d_pos);
                transition_uav(cmd, d_dL_d_pos);
                transition_uav(cmd, d_adam_mv);
                transition_uav(cmd, cimpl->grad_accum_0);
                cmd->SetPipelineState(cimpl->pso(ShaderId::VertexUpdateFusedI64));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_upd->gpu_va() + upd_slot * kCbStride);
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_adam_mv.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav3, cimpl->grad_accum_0.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_vertices * 3), 1, 1);
                uav_barrier(cmd, d_pos.resource.Get());
              }
              else
              {
                const std::size_t num_elems = (num_vertices * 3ULL) / uadam_opts.vector_dim;
                transition(cmd, d_dL_d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(cmd, d_uadam_g2, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_uadam_state);
                cmd->SetPipelineState(cimpl->pso(ShaderId::UniformAdamReduce));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_uadam.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_dL_d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_uadam_g2.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_uadam_state.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_elems), 1, 1);
                uav_barrier(cmd, d_uadam_state.resource.Get());

                cmd->SetPipelineState(cimpl->pso(ShaderId::UniformAdamStepState));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_uadam.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_uadam_state.gpu_va());
                cmd->Dispatch(1, 1, 1);
                uav_barrier(cmd, d_uadam_state.resource.Get());

                transition(cmd, d_uadam_state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_pos);
                transition_uav(cmd, d_dL_d_pos);
                transition_uav(cmd, d_adam_m);
                transition_uav(cmd, d_uadam_g2);
                cmd->SetPipelineState(cimpl->pso(ShaderId::UniformAdamApply));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_uadam.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_uadam_state.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_dL_d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav2, d_adam_m.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav3, d_uadam_g2.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_elems), 1, 1);
                uav_barrier(cmd, d_pos.resource.Get());
                uav_barrier(cmd, d_dL_d_pos.resource.Get());
              }
              mark_ts();
            }
          } // substep loop
        }

        // Loss & breakdown readback copies (after all pass timestamps for this iter)
        if (need_loss)
        {
          if (run_opts.record_loss_breakdown)
          {
            const UINT64 bd_off = static_cast<UINT64>(local_iter) * kBreakdownStride;
            copy_to_readback_slice(cmd, rb_breakdown, bd_off, d_loss_accum, 0ULL, 20ULL);
            if (use_lap)
              copy_to_readback_slice(cmd, rb_breakdown, bd_off + 20ULL, d_lap_loss_accum, 0ULL, sizeof(float));
            if (use_norm)
              copy_to_readback_slice(cmd, rb_breakdown, bd_off + 24ULL, d_norm_loss_accum, 0ULL, sizeof(float));
          }
          else
          {
            copy_to_readback_slice(
                cmd, *rb_loss_hist, static_cast<UINT64>(local_iter) * sizeof(uint32_t),
                d_loss_accum, 0ULL, sizeof(uint32_t));
          }
        }

        // Snapshot extractions & readback copies (outside timed pass brackets)
        if (is_snap_iter)
        {
          const UINT64 s_idx = static_cast<UINT64>(snap_cursor++);

          if (snap_need_extra_raster)
          {
            if (auto ok = cimpl->fill_u32(d_depth_id, n_pixels * 2ULL, 0x00000000u, z_init_enc, true); !ok)
              return std::unexpected(ok.error());
            if (!covers_full)
            {
              if (auto ok = cimpl->fill_geom_bg(d_geom, n_pixels, bg_depth); !ok)
                return std::unexpected(ok.error());
              if (auto ok = cimpl->fill_u32(d_img, n_pixels * static_cast<UINT64>(attr_channels), 0u); !ok)
                return std::unexpected(ok.error());
            }
            transition(cmd, d_pos, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition(cmd, d_idx, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_depth_id);
            const bool snap_use_proj = !cb_projs.empty();
            const ShaderId snap_depth_shader = select_raster_depth_shader(opts);
            if (!snap_use_proj)
              cmd->SetPipelineState(cimpl->pso(snap_depth_shader));
            if (!cimpl->ensure_large_tile_scratch(65535u))
              return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate large_tile scratch buffers"});
            for (std::size_t cam = 0; cam < mvps.size(); ++cam)
            {
              if (snap_use_proj)
              {
                transition_uav(cmd, d_proj);
                transition_uav(cmd, cimpl->large_tile_args);
                cmd->SetPipelineState(cimpl->pso(ShaderId::ProjectVerticesGeneral));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_projs[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_proj.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav1, cimpl->large_tile_args.gpu_va());
                cmd->Dispatch(dispatch_groups_1d(num_vertices), 1, 1);
                transition(cmd, d_proj, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                uav_barrier(cmd, cimpl->large_tile_args.resource.Get());
                cmd->SetPipelineState(cimpl->pso(snap_depth_shader));
              }
              transition_uav(cmd, cimpl->large_tile_queue);
              if (!snap_use_proj)
                transition_uav(cmd, cimpl->large_tile_args);
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depths[cam].gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv2, snap_use_proj ? d_proj.gpu_va() : d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv4, d_pos.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav1, cimpl->large_tile_queue.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav2, cimpl->large_tile_args.gpu_va());
              cmd->Dispatch(dispatch_groups_1d(num_triangles), 1, 1);
              if (snap_use_proj && cimpl->indirect_dispatch_sig)
              {
                transition(cmd, cimpl->large_tile_queue, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition(cmd, cimpl->large_tile_args, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                cmd->SetPipelineState(cimpl->pso(ShaderId::RasterizeLargeTri));
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_depths[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_proj.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, cimpl->large_tile_queue.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv4, d_pos.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_depth_id.gpu_va());
                cmd->ExecuteIndirect(
                    cimpl->indirect_dispatch_sig.Get(),
                    1,
                    cimpl->large_tile_args.resource.Get(),
                    0,
                    nullptr,
                    0);
                uav_barrier(cmd, d_depth_id.resource.Get());
              }
            }
            transition(cmd, d_depth_id, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_geom);
            cmd->SetPipelineState(cimpl->pso(select_raster_geom_shader(opts)));
            for (std::size_t cam = 0; cam < mvps.size(); ++cam)
            {
              const Viewport &vp = viewports[cam];
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_geoms[cam].gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv2, d_depth_id.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_geom.gpu_va());
              cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
            }
          }

          if (run_opts.capture_positions)
          {
            copy_to_readback_slice(cmd, rb_snap_pos, s_idx * pos_bytes, d_pos, 0ULL, pos_bytes);
          }

          if (run_opts.capture_depth)
          {
            transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            transition_uav(cmd, d_snap_depth);
            cmd->SetPipelineState(cimpl->pso(ShaderId::ExtractGeomChannel));
            cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_ext_depth.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv0, d_geom.gpu_va());
            cmd->SetComputeRootShaderResourceView(kRootSrv1, d_geom.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_snap_depth.gpu_va());
            cmd->SetComputeRootUnorderedAccessView(kRootUav1, d_snap_depth.gpu_va());
            cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
            uav_barrier(cmd, d_snap_depth.resource.Get());
            copy_to_readback_slice(cmd, rb_snap_depth, s_idx * depth_bytes, d_snap_depth, 0ULL, depth_bytes);
          }

          if (run_opts.capture_image)
          {
            if (snap_img_explicit_extract)
            {
              transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition(cmd, d_attr, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_img);
              cmd->SetPipelineState(cimpl->pso(ShaderId::InterpolateFwd));
              for (std::size_t cam = 0; cam < mvps.size(); ++cam)
              {
                const Viewport &vp = viewports[cam];
                cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_interps[cam].gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                cmd->SetComputeRootShaderResourceView(kRootSrv3, d_attr.gpu_va());
                cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_img.gpu_va());
                cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
              }
              if (aa_mode == AntialiasMode::EdgeGradPassthrough)
              {
                copy_default_to_default(cmd, d_aa, d_img, img_bytes);
              }
              else
              {
                if (!covers_full)
                  copy_default_to_default(cmd, d_aa, d_img, img_bytes);
                transition(cmd, d_img, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_aa);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_img.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_aa.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                }
              }
            }
            copy_to_readback_slice(cmd, rb_snap_img, s_idx * img_bytes, d_aa, 0ULL, img_bytes);
          }

          if (run_opts.capture_silhouette)
          {
            GpuBuffer *sil_src = nullptr;
            if (enable_render_loss && use_sil_loss && !fast_path)
            {
              sil_src = (aa_mode == AntialiasMode::AnalyticalBlend) ? &d_sil_aa_1ch : &d_sil_1ch;
            }
            else
            {
              transition(cmd, d_geom, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
              transition_uav(cmd, d_sil_1ch);
              cmd->SetPipelineState(cimpl->pso(ShaderId::ExtractSilhouette));
              cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_ext_sil.gpu_va());
              cmd->SetComputeRootShaderResourceView(kRootSrv0, d_geom.gpu_va());
              cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_sil_1ch.gpu_va());
              cmd->Dispatch(dispatch_groups_1d(n_pixels), 1, 1);
              sil_src = &d_sil_1ch;
              if (aa_mode == AntialiasMode::AnalyticalBlend)
              {
                if (!covers_full)
                  copy_default_to_default(cmd, d_sil_aa_1ch, d_sil_1ch, sil_bytes);
                transition(cmd, d_sil_1ch, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                transition_uav(cmd, d_sil_aa_1ch);
                cmd->SetPipelineState(cimpl->pso(ShaderId::AntialiasFwd));
                for (std::size_t cam = 0; cam < mvps.size(); ++cam)
                {
                  const Viewport &vp = viewports[cam];
                  cmd->SetComputeRootConstantBufferView(kRootCbv0, cb_sil_aas[cam].gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv0, d_pos.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv1, d_idx.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv2, d_geom.gpu_va());
                  cmd->SetComputeRootShaderResourceView(kRootSrv3, d_sil_1ch.gpu_va());
                  cmd->SetComputeRootUnorderedAccessView(kRootUav0, d_sil_aa_1ch.gpu_va());
                  cmd->Dispatch(div_ceil(static_cast<UINT>(vp.width), 8), div_ceil(static_cast<UINT>(vp.height), 8), 1);
                }
                sil_src = &d_sil_aa_1ch;
              }
            }
            copy_to_readback_slice(cmd, rb_snap_sil, s_idx * sil_bytes, *sil_src, 0ULL, sil_bytes);
          }
        }
      } // local_iter loop

      if (ts_heap != nullptr && q_cursor > 0u)
      {
        cmd->ResolveQueryData(
            ts_heap.Get(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            0u,
            q_cursor,
            rb_ts.resource.Get(),
            0ULL);
      }

      if (auto ok = cimpl->submit_and_wait(); !ok)
        return std::unexpected(ok.error());

      if (pass_plan.builtin_update && opt_kind == OptimizerKind::Adam)
        adam_step += static_cast<uint64_t>(chunk_len) * static_cast<uint64_t>(update_substeps);
      out.iterations_completed += chunk_len;

      // Read back per-iteration loss & breakdown
      std::vector<float> chunk_losses(static_cast<std::size_t>(chunk_len), 0.0f);
      if (run_opts.record_loss_breakdown)
      {
        std::vector<uint32_t> raw_bd(static_cast<std::size_t>(chunk_len) * 8ULL, 0u);
        if (auto ok = readback_copy_slice(rb_breakdown, 0ULL, raw_bd.data(), static_cast<UINT64>(chunk_len) * kBreakdownStride); !ok)
          return std::unexpected(ok.error());
        for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
        {
          const uint32_t *wptr = raw_bd.data() + static_cast<std::size_t>(local_iter) * 8ULL;
          LossBreakdown bd{};
          bd.image = u32_bits_to_f32(wptr[2]);
          bd.depth = u32_bits_to_f32(wptr[3]);
          bd.silhouette = u32_bits_to_f32(wptr[4]);
          bd.laplacian = use_lap ? u32_bits_to_f32(wptr[5]) : 0.0f;
          bd.normal = use_norm ? u32_bits_to_f32(wptr[6]) : 0.0f;
          bd.total = u32_bits_to_f32(wptr[0]) + bd.laplacian + bd.normal;
          chunk_losses[static_cast<std::size_t>(local_iter)] = bd.total;
          out.loss_breakdown_history.push_back(bd);
          if (run_opts.record_loss_history)
            out.loss_history.push_back(bd.total);
        }
      }
      else
      {
        const bool any_chunk_loss =
            run_opts.record_loss_history ||
            any_snapshots ||
            (base_iter + chunk_len >= num_iterations);
        if (any_chunk_loss)
        {
          std::vector<uint32_t> raw_l(static_cast<std::size_t>(chunk_len), 0u);
          if (auto ok = readback_copy_slice(*rb_loss_hist, 0ULL, raw_l.data(), static_cast<UINT64>(chunk_len) * sizeof(uint32_t)); !ok)
            return std::unexpected(ok.error());
          for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
          {
            chunk_losses[static_cast<std::size_t>(local_iter)] = u32_bits_to_f32(raw_l[static_cast<std::size_t>(local_iter)]);
            if (run_opts.record_loss_history)
              out.loss_history.push_back(chunk_losses[static_cast<std::size_t>(local_iter)]);
          }
        }
      }
      out.final_loss = chunk_losses[static_cast<std::size_t>(chunk_len - 1)];

      // Accumulate chunk timestamp durations
      if (ts_heap != nullptr && q_cursor > 0u)
      {
        std::vector<uint64_t> ticks(q_cursor, 0ULL);
        if (auto ok = readback_copy_slice(rb_ts, 0ULL, ticks.data(), static_cast<UINT64>(q_cursor) * sizeof(uint64_t)); !ok)
          return std::unexpected(ok.error());
        auto record_pass_ms = [&](std::size_t p, double ms)
        {
          timing_sum_ms[p] += ms;
          if (ms < timing_min_ms[p])
            timing_min_ms[p] = ms;
          if (ms > timing_max_ms[p])
            timing_max_ms[p] = ms;
          out.total_gpu_ms += ms;
        };
        auto interval_ms = [&](std::size_t idx0) -> double
        {
          const uint64_t t0 = ticks[idx0];
          const uint64_t t1 = ticks[idx0 + 1];
          return (t1 >= t0) ? static_cast<double>(t1 - t0) * tick_to_ms : 0.0;
        };
        for (int local_iter = 0; local_iter < chunk_len; ++local_iter)
        {
          std::size_t qcur = static_cast<std::size_t>(local_iter) * queries_per_iter;
          if (fast_path)
          {
            for (std::size_t p = 0; p < num_passes; ++p)
              record_pass_ms(p, interval_ms(qcur + p));
          }
          else
          {
            for (std::size_t p = 0; p < static_cast<std::size_t>(k_pre); ++p)
              record_pass_ms(p, interval_ms(qcur++));
            double filter_ms = 0.0;
            double update_ms = 0.0;
            for (uint32_t s = 0u; s < update_substeps; ++s)
            {
              if (has_filter_pass)
                filter_ms += interval_ms(qcur++);
              if (has_update_pass)
                update_ms += interval_ms(qcur++);
            }
            std::size_t sub_idx = static_cast<std::size_t>(k_pre);
            if (has_filter_pass)
              record_pass_ms(sub_idx++, filter_ms);
            if (has_update_pass)
              record_pass_ms(sub_idx++, update_ms);
          }
        }
      }

      // Build snapshots and invoke on_progress
      bool stop_early = false;
      for (std::size_t s = 0; s < chunk_snaps; ++s)
      {
        const int g_iter = chunk_snap_iters[s];
        const int l_iter = g_iter - base_iter;

        IterationSnapshot snap{};
        snap.iteration = g_iter;
        snap.loss = chunk_losses[static_cast<std::size_t>(l_iter)];
        snap.resolution = res;
        snap.attr_channels = attr_channels;
        snap.num_vertices = num_vertices;

        if (run_opts.capture_positions)
        {
          snap.positions.resize(num_vertices * 3ULL);
          if (auto ok = readback_copy_slice(rb_snap_pos, static_cast<UINT64>(s) * pos_bytes, snap.positions.data(), pos_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_depth)
        {
          snap.depth.resize(static_cast<std::size_t>(n_pixels));
          if (auto ok = readback_copy_slice(rb_snap_depth, static_cast<UINT64>(s) * depth_bytes, snap.depth.data(), depth_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_image)
        {
          snap.image.resize(static_cast<std::size_t>(n_pixels) * static_cast<std::size_t>(attr_channels));
          if (auto ok = readback_copy_slice(rb_snap_img, static_cast<UINT64>(s) * img_bytes, snap.image.data(), img_bytes); !ok)
            return std::unexpected(ok.error());
        }
        if (run_opts.capture_silhouette)
        {
          snap.silhouette.resize(static_cast<std::size_t>(n_pixels));
          if (auto ok = readback_copy_slice(rb_snap_sil, static_cast<UINT64>(s) * sil_bytes, snap.silhouette.data(), sil_bytes); !ok)
            return std::unexpected(ok.error());
        }

        if (on_progress && !on_progress(snap))
          stop_early = true;
        out.snapshots.push_back(std::move(snap));
        if (stop_early)
          break;
      }

      base_iter += chunk_len;
      if (stop_early)
        break;
    } // while base_iter < num_iterations

    if (run_opts.measure_stage_timings && out.iterations_completed > 0 && num_passes > 0)
    {
      out.stage_timings.reserve(num_passes);
      const double denom = static_cast<double>(out.iterations_completed);
      for (std::size_t p = 0; p < num_passes; ++p)
      {
        const double min_ms = std::isfinite(timing_min_ms[p]) ? timing_min_ms[p] : 0.0;
        out.stage_timings.push_back(PassTiming{
            pass_plan.names[p],
            timing_sum_ms[p] / denom,
            timing_sum_ms[p],
            min_ms,
            timing_max_ms[p]});
      }
    }

    return out;
  }
};

Optimizer::Optimizer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Optimizer::~Optimizer() = default;
Optimizer::Optimizer(Optimizer &&) noexcept = default;
Optimizer &Optimizer::operator=(Optimizer &&) noexcept = default;

Result<void> Optimizer::set_pipeline_config(const OptimizerPipelineConfig &config)
{
  if (auto ok = ::barygrad::detail::validate_antialias_mode(config.antialias_mode); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_composite_loss_options(config.loss); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_laplacian_options(config.laplacian); !ok)
    return ok;
  if (impl_->scene_ready && config.enable_regularizers &&
      config.laplacian.weight > 0.0f && config.laplacian.normalize_by_initial_area &&
      impl_->lap_initial_area <= 1e-20f)
  {
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Initial mesh surface area is zero for normalize_by_initial_area"});
  }
  if (auto ok = ::barygrad::detail::validate_normal_options(config.normal); !ok)
    return ok;
  if (config.elastic_filter.enabled)
  {
    if (auto ok = ::barygrad::detail::validate_elastic_filter_options(config.elastic_filter); !ok)
      return ok;
  }
  if (auto ok = ::barygrad::detail::validate_optimizer_kind(config.optimizer_kind); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_adam_options(config.adam); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_uniform_adam_options(config.uniform_adam); !ok)
    return ok;
  if (config.update_substeps == 0u)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "update_substeps must be >= 1"});

  impl_->enable_render_loss = config.enable_render_loss;
  impl_->enable_regularizers = config.enable_regularizers;
  impl_->enable_gradient_filter = config.enable_gradient_filter;
  impl_->enable_parameter_update = config.enable_parameter_update;
  impl_->aa_mode = config.antialias_mode;
  impl_->loss_opts = config.loss;
  impl_->laplacian_opts = config.laplacian;
  impl_->normal_opts = config.normal;
  const bool prev_iso = impl_->elastic_opts.isolate_connected_components;
  impl_->elastic_opts = config.elastic_filter;
  if (prev_iso != config.elastic_filter.isolate_connected_components && impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();
  impl_->opt_kind = config.optimizer_kind;
  impl_->adam_opts = config.adam;
  impl_->uadam_opts = config.uniform_adam;
  impl_->update_substeps = config.update_substeps;
  return {};
}

OptimizerPipelineConfig Optimizer::pipeline_config() const noexcept
{
  OptimizerPipelineConfig cfg{};
  cfg.enable_render_loss = impl_->enable_render_loss;
  cfg.enable_regularizers = impl_->enable_regularizers;
  cfg.enable_gradient_filter = impl_->enable_gradient_filter;
  cfg.enable_parameter_update = impl_->enable_parameter_update;
  cfg.antialias_mode = impl_->aa_mode;
  cfg.loss = impl_->loss_opts;
  cfg.laplacian = impl_->laplacian_opts;
  cfg.normal = impl_->normal_opts;
  cfg.elastic_filter = impl_->elastic_opts;
  cfg.optimizer_kind = impl_->opt_kind;
  cfg.adam = impl_->adam_opts;
  cfg.uniform_adam = impl_->uadam_opts;
  cfg.update_substeps = impl_->update_substeps;
  return cfg;
}

Result<void> Optimizer::set_update_substeps(uint32_t substeps)
{
  if (substeps == 0u)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "update_substeps must be >= 1"});
  impl_->update_substeps = substeps;
  return {};
}

uint32_t Optimizer::update_substeps() const noexcept
{
  return impl_->update_substeps;
}

void Optimizer::set_gpu_stage_callback(GpuStageSlot slot, GpuStageCallback callback)
{
  const auto idx = static_cast<std::size_t>(slot);
  if (idx < impl_->stage_callbacks.size())
    impl_->stage_callbacks[idx] = std::move(callback);
}

void Optimizer::clear_gpu_stage_callback(GpuStageSlot slot) noexcept
{
  const auto idx = static_cast<std::size_t>(slot);
  if (idx < impl_->stage_callbacks.size())
    impl_->stage_callbacks[idx] = {};
}

void Optimizer::clear_all_gpu_stage_callbacks() noexcept
{
  for (auto &cb : impl_->stage_callbacks)
    cb = {};
}

void Optimizer::set_adam_options(const AdamOptions &opts) noexcept
{
  impl_->adam_opts = opts;
}

void Optimizer::set_antialias_mode(AntialiasMode mode) noexcept
{
  impl_->aa_mode = mode;
}

void Optimizer::set_loss_options(const CompositeLossOptions &opts) noexcept
{
  impl_->loss_opts = opts;
}

Result<void> Optimizer::set_target_silhouette(
    std::span<const float> target_silhouette,
    float silhouette_weight,
    LossKind kind)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_target_silhouette during an active batch"});
  if (!std::isfinite(silhouette_weight) || silhouette_weight < 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "silhouette_weight must be finite and non-negative"});
  if (static_cast<uint8_t>(kind) > static_cast<uint8_t>(LossKind::L1))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid LossKind"});
  const std::size_t expected = impl_->res.num_pixels();
  if (target_silhouette.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "target_silhouette span too small"});

  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = expected * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), target_silhouette.data(), bytes);
  if (!up)
    return std::unexpected(up.error());

  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_target_sil, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->loss_opts.silhouette.enabled = (silhouette_weight > 0.0f);
  impl_->loss_opts.silhouette.weight = silhouette_weight;
  impl_->loss_opts.silhouette.kind = kind;
  impl_->target_sil_ready = true;
  return {};
}

Result<void> Optimizer::set_laplacian_options(const LaplacianRegularizerOptions &opts)
{
  if (auto ok = ::barygrad::detail::validate_laplacian_options(opts); !ok)
    return ok;
  if (impl_->scene_ready && opts.weight > 0.0f && opts.normalize_by_initial_area &&
      impl_->lap_initial_area <= 1e-20f)
  {
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Initial mesh surface area is zero for normalize_by_initial_area"});
  }
  impl_->laplacian_opts = opts;
  return {};
}

Result<void> Optimizer::set_normal_options(const NormalRegularizerOptions &opts)
{
  if (auto ok = ::barygrad::detail::validate_normal_options(opts); !ok)
    return ok;
  impl_->normal_opts = opts;
  return {};
}

void Optimizer::set_optimizer_kind(OptimizerKind kind) noexcept
{
  impl_->opt_kind = kind;
}

void Optimizer::set_uniform_adam_options(const UniformAdamOptions &opts) noexcept
{
  impl_->uadam_opts = opts;
}

void Optimizer::set_learning_rate(float lr) noexcept
{
  impl_->adam_opts.lr = lr;
  impl_->uadam_opts.lr = lr;
}

void Optimizer::set_elastic_filter_options(const ElasticFilterOptions &opts) noexcept
{
  if (impl_->elastic_opts.isolate_connected_components != opts.isolate_connected_components &&
      impl_->elastic_filter)
  {
    impl_->elastic_filter->invalidate_topology();
  }
  impl_->elastic_opts = opts;
}

Result<void> Optimizer::set_elastic_filter_radii(std::span<const float> vertex_radii)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_elastic_filter_radii during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::set_elastic_filter_radii"});
  if (vertex_radii.empty())
  {
    impl_->custom_elastic_radii_ready = false;
    return {};
  }
  if (vertex_radii.size() < impl_->num_vertices)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "vertex_radii span too small"});
  for (std::size_t i = 0; i < impl_->num_vertices; ++i)
  {
    if (!std::isfinite(vertex_radii[i]) || vertex_radii[i] <= 0.0f)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "All vertex_radii entries must be finite and positive"});
  }
  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = impl_->num_vertices * sizeof(float);
  auto up = create_upload_buffer(cimpl->device.Get(), vertex_radii.data(), bytes);
  if (!up)
    return std::unexpected(up.error());
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_elastic_radii, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;
  impl_->custom_elastic_radii_ready = true;
  return {};
}

Result<void> Optimizer::set_elastic_filter_components(std::span<const uint32_t> component_ids)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_elastic_filter_components during an active batch"});
  if (component_ids.empty())
  {
    impl_->custom_elastic_comp_ready = false;
    if (impl_->elastic_filter)
      impl_->elastic_filter->invalidate_topology();
    return {};
  }
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::set_elastic_filter_components"});
  if (component_ids.size() != impl_->num_vertices)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "component_ids length must match vertex count"});
  auto *cimpl = impl_->ctx->impl();
  const UINT64 bytes = impl_->num_vertices * sizeof(uint32_t);
  auto up = create_upload_buffer(cimpl->device.Get(), component_ids.data(), bytes);
  if (!up)
    return std::unexpected(up.error());
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_to_default(cimpl->cmd_list.Get(), impl_->d_elastic_custom_comp, *up, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;
  impl_->d_elastic_custom_comp.generation = next_gpu_buffer_generation();
  impl_->custom_elastic_comp_ready = true;
  if (impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();
  return {};
}

Result<uint64_t> Optimizer::read_step_count() const
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::read_step_count during an active batch"});
  if (impl_->opt_kind == OptimizerKind::Adam)
    return impl_->adam_step;
  if (!impl_->scene_ready)
    return 0ULL;
  auto *cimpl = impl_->ctx->impl();
  auto rb = create_readback_buffer(cimpl->device.Get(), kUniformAdamStateBytes);
  if (!rb)
    return std::unexpected(rb.error());
  if (auto ok = cimpl->begin_commands(); !ok)
    return std::unexpected(ok.error());
  copy_to_readback(cimpl->cmd_list.Get(), *rb, impl_->d_uadam_state, kUniformAdamStateBytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return std::unexpected(ok.error());
  std::array<uint32_t, 8> words{};
  if (auto ok = readback_copy(*rb, words.data(), kUniformAdamStateBytes); !ok)
    return std::unexpected(ok.error());
  return static_cast<uint64_t>(words[0]);
}

Result<uint64_t> Optimizer::read_skipped_steps() const
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::read_skipped_steps during an active batch"});
  if (impl_->opt_kind == OptimizerKind::Adam || !impl_->scene_ready)
    return 0ULL;
  auto *cimpl = impl_->ctx->impl();
  auto rb = create_readback_buffer(cimpl->device.Get(), kUniformAdamStateBytes);
  if (!rb)
    return std::unexpected(rb.error());
  if (auto ok = cimpl->begin_commands(); !ok)
    return std::unexpected(ok.error());
  copy_to_readback(cimpl->cmd_list.Get(), *rb, impl_->d_uadam_state, kUniformAdamStateBytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return std::unexpected(ok.error());
  std::array<uint32_t, 8> words{};
  if (auto ok = readback_copy(*rb, words.data(), kUniformAdamStateBytes); !ok)
    return std::unexpected(ok.error());
  return static_cast<uint64_t>(words[1]);
}

Result<void> Optimizer::reset_state()
{
  impl_->adam_step = 0;
  if (impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();
  if (!impl_->scene_ready)
    return {};
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::reset_state during an active batch"});

  auto *cimpl = impl_->ctx->impl();
  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  const UINT64 num_pos_u32 = static_cast<UINT64>(impl_->num_vertices) * 3ULL;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_m, num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_mv, num_pos_u32 * 2ULL, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_uadam_g2, static_cast<UINT64>(impl_->num_vertices), 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_uadam_state, kUniformAdamStateBytes / sizeof(uint32_t), 0u); !ok)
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

  auto alloc_gpu = [&](GpuBuffer &dst, auto res_buf) -> bool
  {
    if (!res_buf)
      return false;
    dst = std::move(*res_buf);
    return true;
  };
  auto alloc_dev = [&](DeviceBuffer &dst, UINT64 size_bytes) -> bool
  {
    auto res_buf = make_uninitialized_device_buffer(dev, static_cast<std::size_t>(size_bytes));
    if (!res_buf)
      return false;
    dst = std::move(*res_buf);
    return true;
  };

  const bool ok =
      alloc_gpu(impl->d_depth_id, create_default_uav_buffer(dev, depth_id_bytes)) &&
      alloc_dev(impl->dev_geom, geom_bytes) &&
      alloc_dev(impl->dev_img, img_bytes) &&
      alloc_dev(impl->dev_aa, img_bytes) &&
      alloc_gpu(impl->d_target_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_gpu(impl->d_target_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_dev(impl->dev_sil_1ch, depth_bytes) &&
      alloc_dev(impl->dev_sil_aa_1ch, depth_bytes) &&
      alloc_gpu(impl->d_target_sil, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_gpu(impl->d_dL_d_aa, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_gpu(impl->d_dL_d_img, create_default_uav_buffer(dev, img_bytes)) &&
      alloc_gpu(impl->d_dL_d_depth, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_gpu(impl->d_dL_d_sil, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_gpu(impl->d_dL_d_sil_img, create_default_uav_buffer(dev, depth_bytes)) &&
      alloc_gpu(impl->d_dL_d_uv, create_default_uav_buffer(dev, uv_bytes)) &&
      alloc_gpu(impl->d_dL_d_attr, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_gpu(impl->d_dL_d_clip_w, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_dev(impl->dev_loss_accum, 8 * sizeof(uint32_t)) &&
      alloc_gpu(impl->d_lap_loss_accum, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_gpu(impl->d_norm_loss_accum, create_default_uav_buffer(dev, sizeof(uint32_t))) &&
      alloc_dev(impl->dev_snap_depth, depth_bytes);

  if (!ok)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer image buffers"});

  return Optimizer(std::move(impl));
}

Result<void> Optimizer::set_scene(
    const MeshView &mesh,
    VertexAttrView vtx_attr,
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports,
    const RasterizeOptions &opts)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_scene during an active batch"});
  if (auto ok = ::barygrad::detail::validate_mesh_indices(mesh); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_rasterize_options(opts); !ok)
    return ok;
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, impl_->res); !ok)
    return ok;
  if (vtx_attr.num_channels != impl_->attr_channels || vtx_attr.num_vertices() < mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "VertexAttrView size mismatch"});
  if (mesh.num_vertices() == 0 || mesh.num_triangles() == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Optimizer::set_scene requires non-empty mesh"});

  std::vector<HlslMat4> n2w(mvps.size());
  if (opts.geometry_mode == GeometryMode::RayPlane)
  {
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const auto inv = ::barygrad::detail::invert_mat4(mvps[cam]);
      if (!inv.has_value())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Singular MVP matrix in GeometryMode::RayPlane"});
      n2w[cam] = to_hlsl_mat4(*inv);
    }
  }

  auto *cimpl = impl_->ctx->impl();
  auto *dev = cimpl->device.Get();

  impl_->num_vertices = mesh.num_vertices();
  impl_->num_triangles = mesh.num_triangles();
  impl_->mvps.assign(mvps.begin(), mvps.end());
  impl_->viewports.assign(viewports.begin(), viewports.end());
  impl_->ndc_to_worlds = std::move(n2w);
  impl_->opts = opts;
  impl_->adam_step = 0;

  auto cpu_lap = ::barygrad::cpu::LaplacianRegularizer::create(mesh);
  auto cpu_norm = ::barygrad::cpu::NormalRegularizer::create(mesh, 1e-12f);
  if (!cpu_lap)
    return std::unexpected(cpu_lap.error());
  if (!cpu_norm)
    return std::unexpected(cpu_norm.error());
  impl_->lap_initial_area = cpu_lap->initial_surface_area();

  std::vector<uint32_t> auto_comp(impl_->num_vertices, 0u);
  if (auto ok = ::barygrad::cpu::extract_connected_components(cpu_lap->csr(), auto_comp); !ok)
    return std::unexpected(ok.error());

  const UINT64 pos_bytes = mesh.positions.size_bytes();
  const UINT64 proj_bytes = static_cast<UINT64>(impl_->num_vertices) * 32ULL;
  const UINT64 idx_bytes = mesh.indices.size_bytes();
  const UINT64 attr_bytes = static_cast<UINT64>(impl_->num_vertices) * static_cast<UINT64>(impl_->attr_channels) * sizeof(float);
  const UINT64 g2_bytes = static_cast<UINT64>(impl_->num_vertices) * sizeof(float);
  const UINT64 comp_bytes = static_cast<UINT64>(std::max<std::size_t>(1, impl_->num_vertices)) * sizeof(uint32_t);

  const uint32_t dummy_nbr = 0u;
  const std::size_t nbr_count = std::max<std::size_t>(1, cpu_lap->csr().idx2vtx.size());
  const UINT64 lap_off_bytes = cpu_lap->csr().vtx2idx_offset.size() * sizeof(uint32_t);
  const UINT64 lap_nbr_bytes = nbr_count * sizeof(uint32_t);
  const UINT64 norm_tri_f3_bytes = std::max<std::size_t>(1, impl_->num_triangles) * 3ULL * sizeof(float);
  const UINT64 norm_mask_bytes = std::max<std::size_t>(1, impl_->num_triangles) * sizeof(float);
  const UINT64 norm_inc_off_bytes = cpu_norm->vtx2inc_offset().size() * sizeof(uint32_t);
  const UINT64 norm_inc_ent_bytes = std::max<std::size_t>(1, cpu_norm->inc2tri_corner().size()) * sizeof(uint32_t);

  auto up_pos = create_upload_buffer(dev, mesh.positions.data(), pos_bytes);
  auto up_idx = create_upload_buffer(dev, mesh.indices.data(), idx_bytes);
  auto up_attr = create_upload_buffer(dev, vtx_attr.data.data(), attr_bytes);
  auto up_lap_off = create_upload_buffer(dev, cpu_lap->csr().vtx2idx_offset.data(), lap_off_bytes);
  auto up_lap_nbr = create_upload_buffer(dev, cpu_lap->csr().idx2vtx.empty() ? &dummy_nbr : cpu_lap->csr().idx2vtx.data(), lap_nbr_bytes);
  auto up_lap_init = create_upload_buffer(dev, cpu_lap->initial_laplacian().data(), pos_bytes);
  auto up_norm_u0 = create_upload_buffer(dev, cpu_norm->initial_unit_normals().data(), norm_tri_f3_bytes);
  auto up_norm_mask = create_upload_buffer(dev, cpu_norm->valid_mask().data(), norm_mask_bytes);
  auto up_norm_inc_off = create_upload_buffer(dev, cpu_norm->vtx2inc_offset().data(), norm_inc_off_bytes);
  auto up_norm_inc_ent = create_upload_buffer(dev, cpu_norm->inc2tri_corner().empty() ? &dummy_nbr : cpu_norm->inc2tri_corner().data(), norm_inc_ent_bytes);
  auto up_auto_comp = create_upload_buffer(dev, auto_comp.empty() ? &dummy_nbr : auto_comp.data(), comp_bytes);

  auto d_pos = make_uninitialized_device_buffer(dev, static_cast<std::size_t>(pos_bytes));
  auto d_proj = create_default_uav_buffer(dev, proj_bytes);
  auto d_idx = make_uninitialized_device_buffer(dev, static_cast<std::size_t>(idx_bytes));
  auto d_attr = make_uninitialized_device_buffer(dev, static_cast<std::size_t>(attr_bytes));
  auto d_gpos = make_uninitialized_device_buffer(dev, static_cast<std::size_t>(pos_bytes));
  auto d_adam_m = create_default_uav_buffer(dev, pos_bytes);
  auto d_adam_mv = create_default_uav_buffer(dev, pos_bytes * 2ULL);
  auto d_uadam_g2 = create_default_uav_buffer(dev, g2_bytes);
  auto d_uadam_state = create_default_uav_buffer(dev, kUniformAdamStateBytes);
  auto d_lap_offsets = create_default_uav_buffer(dev, lap_off_bytes);
  auto d_lap_nbrs = create_default_uav_buffer(dev, lap_nbr_bytes);
  auto d_lap_init = create_default_uav_buffer(dev, pos_bytes);
  auto d_lap_diff = create_default_uav_buffer(dev, pos_bytes);
  auto d_norm_u0 = create_default_uav_buffer(dev, norm_tri_f3_bytes);
  auto d_norm_mask = create_default_uav_buffer(dev, norm_mask_bytes);
  auto d_norm_inc_offsets = create_default_uav_buffer(dev, norm_inc_off_bytes);
  auto d_norm_inc_entries = create_default_uav_buffer(dev, norm_inc_ent_bytes);
  auto d_norm_grad_normals = create_default_uav_buffer(dev, norm_tri_f3_bytes);
  auto d_elastic_radii = create_default_uav_buffer(dev, g2_bytes);
  auto d_elastic_auto_comp = create_default_uav_buffer(dev, comp_bytes);
  auto d_elastic_custom_comp = create_default_uav_buffer(dev, comp_bytes);
  auto d_dL_d_pos_filtered = create_default_uav_buffer(dev, pos_bytes);

  if (!up_pos || !up_idx || !up_attr || !up_lap_off || !up_lap_nbr || !up_lap_init ||
      !up_norm_u0 || !up_norm_mask || !up_norm_inc_off || !up_norm_inc_ent || !up_auto_comp ||
      !d_pos || !d_proj || !d_idx || !d_attr ||
      !d_gpos || !d_adam_m || !d_adam_mv || !d_uadam_g2 || !d_uadam_state ||
      !d_lap_offsets || !d_lap_nbrs || !d_lap_init || !d_lap_diff ||
      !d_norm_u0 || !d_norm_mask || !d_norm_inc_offsets || !d_norm_inc_entries || !d_norm_grad_normals ||
      !d_elastic_radii || !d_elastic_auto_comp || !d_elastic_custom_comp || !d_dL_d_pos_filtered)
    return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate Optimizer scene buffers"});

  impl_->dev_pos = std::move(*d_pos);
  impl_->d_proj = std::move(*d_proj);
  impl_->dev_idx = std::move(*d_idx);
  impl_->dev_attr = std::move(*d_attr);
  impl_->dev_dL_d_pos = std::move(*d_gpos);
  impl_->d_adam_m = std::move(*d_adam_m);
  impl_->d_adam_mv = std::move(*d_adam_mv);
  impl_->d_uadam_g2 = std::move(*d_uadam_g2);
  impl_->d_uadam_state = std::move(*d_uadam_state);
  impl_->d_lap_offsets = std::move(*d_lap_offsets);
  impl_->d_lap_nbrs = std::move(*d_lap_nbrs);
  impl_->d_lap_init = std::move(*d_lap_init);
  impl_->d_lap_diff = std::move(*d_lap_diff);
  impl_->d_norm_u0 = std::move(*d_norm_u0);
  impl_->d_norm_mask = std::move(*d_norm_mask);
  impl_->d_norm_inc_offsets = std::move(*d_norm_inc_offsets);
  impl_->d_norm_inc_entries = std::move(*d_norm_inc_entries);
  impl_->d_norm_grad_normals = std::move(*d_norm_grad_normals);
  impl_->d_elastic_radii = std::move(*d_elastic_radii);
  impl_->d_elastic_auto_comp = std::move(*d_elastic_auto_comp);
  impl_->d_elastic_custom_comp = std::move(*d_elastic_custom_comp);
  impl_->d_dL_d_pos_filtered = std::move(*d_dL_d_pos_filtered);
  if (impl_->d_substep_rhs.size_bytes < pos_bytes)
    impl_->d_substep_rhs = {};
  impl_->custom_elastic_radii_ready = false;
  impl_->custom_elastic_comp_ready = false;
  if (impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();

  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  auto *cmd = cimpl->cmd_list.Get();
  copy_to_default(cmd, raw_gpu(impl_->dev_pos), *up_pos, pos_bytes);
  copy_to_default(cmd, raw_gpu(impl_->dev_idx), *up_idx, idx_bytes);
  copy_to_default(cmd, raw_gpu(impl_->dev_attr), *up_attr, attr_bytes);
  copy_to_default(cmd, impl_->d_lap_offsets, *up_lap_off, lap_off_bytes);
  copy_to_default(cmd, impl_->d_lap_nbrs, *up_lap_nbr, lap_nbr_bytes);
  copy_to_default(cmd, impl_->d_lap_init, *up_lap_init, pos_bytes);
  copy_to_default(cmd, impl_->d_norm_u0, *up_norm_u0, norm_tri_f3_bytes);
  copy_to_default(cmd, impl_->d_norm_mask, *up_norm_mask, norm_mask_bytes);
  copy_to_default(cmd, impl_->d_norm_inc_offsets, *up_norm_inc_off, norm_inc_off_bytes);
  copy_to_default(cmd, impl_->d_norm_inc_entries, *up_norm_inc_ent, norm_inc_ent_bytes);
  copy_to_default(cmd, impl_->d_elastic_auto_comp, *up_auto_comp, comp_bytes);
  impl_->d_elastic_auto_comp.generation = next_gpu_buffer_generation();

  const UINT64 num_pos_u32 = static_cast<UINT64>(impl_->num_vertices) * 3ULL;
  if (auto ok = cimpl->fill_u32(raw_gpu(impl_->dev_dL_d_pos), num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_m, num_pos_u32, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_adam_mv, num_pos_u32 * 2ULL, 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_uadam_g2, static_cast<UINT64>(impl_->num_vertices), 0u); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->d_uadam_state, kUniformAdamStateBytes / sizeof(uint32_t), 0u); !ok)
    return ok;

  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;

  impl_->scene_ready = true;
  return {};
}

Result<void> Optimizer::set_scene(
    const MeshView &mesh,
    VertexAttrView vtx_attr,
    const Mat4 &mvp,
    const RasterizeOptions &opts)
{
  const Viewport vp{0, 0, impl_->res.width, impl_->res.height};
  return set_scene(mesh, vtx_attr, std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1), opts);
}

Result<void> Optimizer::set_camera(const Mat4 &mvp)
{
  const Viewport vp{0, 0, impl_->res.width, impl_->res.height};
  return set_cameras(std::span<const Mat4>(&mvp, 1), std::span<const Viewport>(&vp, 1));
}

Result<void> Optimizer::set_cameras(
    std::span<const Mat4> mvps,
    std::span<const Viewport> viewports)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::set_cameras during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::set_cameras"});
  if (auto ok = ::barygrad::detail::validate_viewports(mvps, viewports, impl_->res); !ok)
    return ok;

  std::vector<HlslMat4> n2w(mvps.size());
  if (impl_->opts.geometry_mode == GeometryMode::RayPlane)
  {
    for (std::size_t cam = 0; cam < mvps.size(); ++cam)
    {
      const auto inv = ::barygrad::detail::invert_mat4(mvps[cam]);
      if (!inv.has_value())
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Singular MVP matrix in GeometryMode::RayPlane"});
      n2w[cam] = to_hlsl_mat4(*inv);
    }
  }

  impl_->mvps.assign(mvps.begin(), mvps.end());
  impl_->viewports.assign(viewports.begin(), viewports.end());
  impl_->ndc_to_worlds = std::move(n2w);
  return {};
}

Result<void> Optimizer::write_positions(std::span<const float> positions)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::write_positions during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::write_positions"});
  const std::size_t expected = impl_->num_vertices * 3ULL;
  if (positions.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions span too small"});

  if (auto ok = impl_->dev_pos.upload(*impl_->ctx, positions.subspan(0, expected)); !ok)
    return ok;
  if (impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();
  return {};
}

Result<void> Optimizer::copy_positions_from_gpu(const DeviceBuffer &src_positions)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::copy_positions_from_gpu during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Call set_scene before Optimizer::copy_positions_from_gpu"});
  const UINT64 bytes = static_cast<UINT64>(impl_->num_vertices) * 3ULL * sizeof(float);
  auto src_buf = validate_dev_buf(*impl_->ctx, &src_positions, static_cast<std::size_t>(bytes), "src_positions");
  if (!src_buf)
    return std::unexpected(src_buf.error());

  auto *cimpl = impl_->ctx->impl();
  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  copy_default_to_default(cimpl->cmd_list.Get(), raw_gpu(impl_->dev_pos), **src_buf, bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;
  if (impl_->elastic_filter)
    impl_->elastic_filter->invalidate_topology();
  return {};
}

Result<void> Optimizer::set_target_image(std::span<const float> target_image)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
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

  impl_->target_img_ready = true;
  return {};
}

Result<void> Optimizer::set_target_depth(std::span<const float> target_depth, float depth_weight)
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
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

  impl_->loss_opts.depth.weight = depth_weight;
  impl_->loss_opts.depth.enabled = (depth_weight > 0.0f);
  impl_->target_depth_ready = true;
  return {};
}

OptimizerGpuBuffers Optimizer::gpu_buffers() noexcept
{
  return impl_->build_gpu_buffers_view(0u, impl_->update_substeps);
}

DeviceBuffer &Optimizer::positions_buffer() noexcept { return impl_->dev_pos; }
const DeviceBuffer &Optimizer::positions_buffer() const noexcept { return impl_->dev_pos; }
const DeviceBuffer &Optimizer::indices_buffer() const noexcept { return impl_->dev_idx; }
DeviceBuffer &Optimizer::attributes_buffer() noexcept { return impl_->dev_attr; }
const DeviceBuffer &Optimizer::attributes_buffer() const noexcept { return impl_->dev_attr; }
DeviceBuffer &Optimizer::gradients_buffer() noexcept { return impl_->dev_dL_d_pos; }
const DeviceBuffer &Optimizer::gradients_buffer() const noexcept { return impl_->dev_dL_d_pos; }
const DeviceBuffer &Optimizer::geometry_buffer() const noexcept { return impl_->dev_geom; }
const DeviceBuffer &Optimizer::image_buffer() const noexcept { return impl_->dev_aa; }
const DeviceBuffer &Optimizer::silhouette_buffer() const noexcept
{
  if (impl_->enable_render_loss && impl_->loss_opts.silhouette.enabled &&
      impl_->loss_opts.silhouette.weight > 0.0f &&
      impl_->aa_mode == AntialiasMode::AnalyticalBlend)
  {
    return impl_->dev_sil_aa_1ch;
  }
  return impl_->dev_sil_1ch;
}

Result<float> Optimizer::run(int num_iterations, float learning_rate)
{
  RunOptions opts{};
  opts.learning_rate = learning_rate;
  auto res = run(num_iterations, opts, {});
  if (!res)
    return std::unexpected(res.error());
  return res->final_loss;
}

Result<RunResult> Optimizer::run(
    int num_iterations,
    const RunOptions &options,
    ProgressCallback on_progress)
{
  if (auto ok = impl_->validate_run_config(num_iterations, options); !ok)
    return std::unexpected(ok.error());
  if (num_iterations <= 0)
    return RunResult{};
  return impl_->execute_iterations(num_iterations, options, std::move(on_progress));
}

Result<RunResult> Optimizer::run_with_options(
    int num_iterations,
    const RunOptions &options,
    ProgressCallback on_progress)
{
  return run(num_iterations, options, std::move(on_progress));
}

Result<std::vector<PassTiming>> Optimizer::profile(int num_iterations, float learning_rate)
{
  if (num_iterations <= 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_iterations must be >= 1"});
  RunOptions opts{};
  opts.learning_rate = learning_rate;
  opts.measure_stage_timings = true;
  auto res = run(num_iterations, opts, {});
  if (!res)
    return std::unexpected(res.error());
  return std::move(res->stage_timings);
}

Result<void> Optimizer::read_positions(std::span<float> out_positions) const
{
  if (impl_->ctx->is_recording_batch() || impl_->ctx->impl()->suppress_batch_tdr_flush)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Cannot call Optimizer::read_positions during an active batch"});
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->num_vertices * 3;
  if (out_positions.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_positions span too small"});

  return impl_->dev_pos.download(*impl_->ctx, out_positions.subspan(0, expected));
}

Result<void> Optimizer::read_depth(std::span<float> out_depth) const
{
  if (auto ok = require_valid_host_op(*impl_->ctx); !ok)
    return ok;
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->res.num_pixels();
  if (out_depth.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_depth span too small"});

  const GpuMeshView gmesh{&impl_->dev_pos, &impl_->dev_idx, impl_->num_vertices, impl_->num_triangles};
  if (auto ok = impl_->ctx->begin_batch(); !ok)
    return ok;
  if (auto ok = rasterize_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, nullptr, impl_->opts); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = extract_depth_gpu(*impl_->ctx, impl_->res, impl_->dev_geom, impl_->dev_snap_depth); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = impl_->ctx->submit_batch(); !ok)
    return ok;
  return impl_->dev_snap_depth.download(*impl_->ctx, out_depth.subspan(0, expected));
}

Result<void> Optimizer::read_image(std::span<float> out_image) const
{
  if (auto ok = require_valid_host_op(*impl_->ctx); !ok)
    return ok;
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->res.num_pixels() * static_cast<std::size_t>(impl_->attr_channels);
  if (out_image.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_image span too small"});

  const GpuMeshView gmesh{&impl_->dev_pos, &impl_->dev_idx, impl_->num_vertices, impl_->num_triangles};
  if (auto ok = impl_->ctx->begin_batch(); !ok)
    return ok;
  if (auto ok = rasterize_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, nullptr, impl_->opts); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = interpolate_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, impl_->dev_attr, impl_->attr_channels, impl_->dev_img, 0.0f, impl_->opts); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = antialias_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, impl_->dev_img, impl_->attr_channels, impl_->dev_aa, impl_->aa_mode, impl_->opts); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = impl_->ctx->submit_batch(); !ok)
    return ok;
  return impl_->dev_aa.download(*impl_->ctx, out_image.subspan(0, expected));
}

Result<void> Optimizer::read_silhouette(std::span<float> out_silhouette) const
{
  if (auto ok = require_valid_host_op(*impl_->ctx); !ok)
    return ok;
  if (!impl_->scene_ready)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Scene not initialized"});
  const std::size_t expected = impl_->res.num_pixels();
  if (out_silhouette.size() < expected)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_silhouette span too small"});

  const GpuMeshView gmesh{&impl_->dev_pos, &impl_->dev_idx, impl_->num_vertices, impl_->num_triangles};
  if (auto ok = impl_->ctx->begin_batch(); !ok)
    return ok;
  if (auto ok = rasterize_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, nullptr, impl_->opts); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  if (auto ok = extract_silhouette_gpu(*impl_->ctx, impl_->res, impl_->dev_geom, impl_->dev_sil_1ch, 1.0f, 0.0f); !ok)
  {
    impl_->ctx->abort_batch();
    return ok;
  }
  const DeviceBuffer *out_buf = &impl_->dev_sil_1ch;
  if (impl_->aa_mode == AntialiasMode::AnalyticalBlend)
  {
    if (auto ok = antialias_gpu(*impl_->ctx, gmesh, impl_->mvps, impl_->viewports, impl_->res, impl_->dev_geom, impl_->dev_sil_1ch, 1, impl_->dev_sil_aa_1ch, impl_->aa_mode, impl_->opts); !ok)
    {
      impl_->ctx->abort_batch();
      return ok;
    }
    out_buf = &impl_->dev_sil_aa_1ch;
  }
  if (auto ok = impl_->ctx->submit_batch(); !ok)
    return ok;
  return out_buf->download(*impl_->ctx, out_silhouette.subspan(0, expected));
}

} // namespace barygrad::d3d12

#endif // _WIN32
