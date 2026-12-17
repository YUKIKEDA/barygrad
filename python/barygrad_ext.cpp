// SPDX-License-Identifier: MIT
// nanobind Python extension for barygrad (CPU + optional Direct3D 12 backend).

#include "barygrad/barygrad.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace
{

    using FloatArrayC = nb::ndarray<const float, nb::c_contig, nb::device::cpu>;
    using FloatArrayMutC = nb::ndarray<float, nb::c_contig, nb::device::cpu>;
    using Uint32ArrayC = nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu>;
    using ResolutionArg = std::variant<barygrad::Resolution, std::pair<int, int>>;

    [[noreturn]] void throw_barygrad_error(const barygrad::Error &err)
    {
        switch (err.code)
        {
        case barygrad::ErrorCode::InvalidArgument:
        case barygrad::ErrorCode::DimensionMismatch:
            throw nb::value_error(err.message.c_str());
        case barygrad::ErrorCode::BackendUnavailable:
        case barygrad::ErrorCode::DeviceError:
        default:
            throw std::runtime_error(err.message);
        }
    }

    template <typename T>
    T unwrap_result(barygrad::Result<T> &&res)
    {
        if (!res.has_value())
            throw_barygrad_error(res.error());
        if constexpr (!std::is_void_v<T>)
            return std::move(*res);
    }

    barygrad::Resolution to_resolution(const ResolutionArg &arg)
    {
        if (std::holds_alternative<barygrad::Resolution>(arg))
            return std::get<barygrad::Resolution>(arg);
        const auto [w, h] = std::get<std::pair<int, int>>(arg);
        return barygrad::Resolution{w, h};
    }

    std::vector<barygrad::Mat4> parse_mvps(const FloatArrayC &arr, bool &out_is_single)
    {
        if ((arr.ndim() == 2 && arr.shape(0) == 4 && arr.shape(1) == 4) ||
            (arr.ndim() == 1 && arr.shape(0) == 16))
        {
            out_is_single = true;
            barygrad::Mat4 m{};
            std::memcpy(m.data(), arr.data(), 16 * sizeof(float));
            return {m};
        }
        if (arr.ndim() == 3 && arr.shape(0) >= 1 && arr.shape(1) == 4 && arr.shape(2) == 4)
        {
            out_is_single = false;
            const std::size_t n = static_cast<std::size_t>(arr.shape(0));
            std::vector<barygrad::Mat4> mvps(n);
            for (std::size_t i = 0; i < n; ++i)
                std::memcpy(mvps[i].data(), arr.data() + i * 16, 16 * sizeof(float));
            return mvps;
        }
        throw nb::value_error("mvp must have shape (4, 4), (16,), or (N, 4, 4)");
    }

    std::vector<barygrad::Viewport> resolve_viewports(
        const std::vector<barygrad::Mat4> &mvps,
        bool is_single_mvp,
        const std::optional<std::vector<barygrad::Viewport>> &vps_opt,
        barygrad::Resolution res,
        const barygrad::GeometryBuffer *geom = nullptr)
    {
        if (vps_opt.has_value())
            return *vps_opt;
        if (geom != nullptr && !geom->viewports.empty())
            return geom->viewports;
        if (is_single_mvp && mvps.size() == 1)
            return {barygrad::Viewport{0, 0, res.width, res.height}};
        throw nb::value_error("viewports must be specified for multi-camera MVP batches");
    }

    barygrad::MeshView to_mesh_view(const FloatArrayC &positions, const Uint32ArrayC &indices)
    {
        if (positions.ndim() != 2 || positions.shape(1) != 3)
            throw nb::value_error("positions must be a contiguous float32 array of shape (V, 3)");
        if (indices.ndim() != 2 || indices.shape(1) != 3)
            throw nb::value_error("indices must be a contiguous uint32 array of shape (T, 3)");
        return barygrad::MeshView{
            std::span<const float>(positions.data(), positions.size()),
            std::span<const uint32_t>(indices.data(), indices.size())};
    }

    barygrad::VertexAttrView to_vtx_attr_view(const FloatArrayC &vtx_attr)
    {
        if (vtx_attr.ndim() != 2 || vtx_attr.shape(1) == 0)
            throw nb::value_error("vtx_attr must be a contiguous float32 array of shape (V, C)");
        return barygrad::VertexAttrView{
            std::span<const float>(vtx_attr.data(), vtx_attr.size()),
            static_cast<int>(vtx_attr.shape(1))};
    }

    barygrad::TextureView to_texture_view(const FloatArrayC &tex)
    {
        if (tex.ndim() != 3 || tex.shape(0) == 0 || tex.shape(1) == 0 || tex.shape(2) == 0)
            throw nb::value_error("tex must be a contiguous float32 array of shape (H, W, C)");
        return barygrad::TextureView{
            std::span<const float>(tex.data(), tex.size()),
            barygrad::Resolution{static_cast<int>(tex.shape(1)), static_cast<int>(tex.shape(0))},
            static_cast<int>(tex.shape(2))};
    }

    barygrad::ImageBuffer to_image_buffer(const FloatArrayC &img, const char *name)
    {
        if (img.ndim() != 3 || img.shape(0) == 0 || img.shape(1) == 0 || img.shape(2) == 0)
        {
            throw nb::value_error((std::string(name) + " must be a contiguous float32 array of shape (H, W, C)").c_str());
        }
        barygrad::ImageBuffer buf;
        buf.resolution = barygrad::Resolution{static_cast<int>(img.shape(1)), static_cast<int>(img.shape(0))};
        buf.num_channels = static_cast<int>(img.shape(2));
        buf.data.assign(img.data(), img.data() + img.size());
        return buf;
    }

    template <typename T>
    nb::ndarray<nb::numpy, T> make_numpy_array(std::vector<T> &&vec, std::initializer_list<std::size_t> shape)
    {
        auto *owner = new std::vector<T>(std::move(vec));
        nb::capsule deleter(owner, [](void *p) noexcept
                            { delete static_cast<std::vector<T> *>(p); });
        return nb::ndarray<nb::numpy, T>(owner->data(), shape.size(), shape.begin(), deleter);
    }

    nb::ndarray<nb::numpy, float> image_to_numpy(barygrad::ImageBuffer &&img)
    {
        const auto h = static_cast<std::size_t>(img.resolution.height);
        const auto w = static_cast<std::size_t>(img.resolution.width);
        const auto c = static_cast<std::size_t>(img.num_channels);
        return make_numpy_array(std::move(img.data), {h, w, c});
    }

    template <typename T>
    nb::ndarray<nb::numpy, T> scalar_to_numpy(barygrad::ScalarBuffer<T> &&buf)
    {
        const auto h = static_cast<std::size_t>(buf.resolution.height);
        const auto w = static_cast<std::size_t>(buf.resolution.width);
        return make_numpy_array(std::move(buf.data), {h, w});
    }

    inline void resolve_component_spans(
        const std::optional<Uint32ArrayC> &component_ids,
        const std::optional<Uint32ArrayC> &source_component_ids,
        const std::optional<Uint32ArrayC> &query_component_ids,
        std::span<const uint32_t> &out_src,
        std::span<const uint32_t> &out_qry)
    {
        if (component_ids.has_value())
        {
            if (source_component_ids.has_value() || query_component_ids.has_value())
                throw nb::value_error("Pass either component_ids or source_component_ids/query_component_ids, not both");
            if (component_ids->ndim() != 1)
                throw nb::value_error("component_ids must be a contiguous 1D uint32 array");
            out_src = std::span<const uint32_t>(component_ids->data(), component_ids->size());
            out_qry = out_src;
            return;
        }
        if (source_component_ids.has_value() != query_component_ids.has_value())
            throw nb::value_error("source_component_ids and query_component_ids must either both be provided or both be None");
        if (source_component_ids.has_value())
        {
            if (source_component_ids->ndim() != 1 || query_component_ids->ndim() != 1)
                throw nb::value_error("source_component_ids and query_component_ids must be contiguous 1D uint32 arrays");
            out_src = std::span<const uint32_t>(source_component_ids->data(), source_component_ids->size());
            out_qry = std::span<const uint32_t>(query_component_ids->data(), query_component_ids->size());
        }
    }

#ifdef BARYGRAD_HAS_D3D12
    struct PyD3D12BatchGuard
    {
        barygrad::d3d12::Context *ctx = nullptr;

        barygrad::d3d12::Context &enter()
        {
            nb::gil_scoped_release release;
            unwrap_result(ctx->begin_batch());
            return *ctx;
        }

        bool exit(nb::handle exc_type, nb::handle, nb::handle)
        {
            const bool has_exc = !exc_type.is_none();
            nb::gil_scoped_release release;
            if (has_exc)
            {
                ctx->abort_batch();
                return false;
            }
            unwrap_result(ctx->submit_batch());
            return false;
        }
    };

    struct PyGpuMeshView
    {
        nb::object positions_owner;
        nb::object indices_owner;
        const barygrad::d3d12::DeviceBuffer *positions = nullptr;
        const barygrad::d3d12::DeviceBuffer *indices = nullptr;
        std::size_t num_vertices = 0;
        std::size_t num_triangles = 0;

        [[nodiscard]] barygrad::d3d12::GpuMeshView to_cpp() const noexcept
        {
            return barygrad::d3d12::GpuMeshView{positions, indices, num_vertices, num_triangles};
        }
    };

    struct PyGpuRasterizeBackwardInput
    {
        nb::object uv_owner;
        nb::object depth_owner;
        nb::object clip_w_owner;
        const barygrad::d3d12::DeviceBuffer *dL_d_uv = nullptr;
        const barygrad::d3d12::DeviceBuffer *dL_d_depth = nullptr;
        const barygrad::d3d12::DeviceBuffer *dL_d_clip_w = nullptr;

        [[nodiscard]] barygrad::d3d12::GpuRasterizeBackwardInput to_cpp() const noexcept
        {
            return barygrad::d3d12::GpuRasterizeBackwardInput{dL_d_uv, dL_d_depth, dL_d_clip_w};
        }
    };

    inline std::shared_ptr<nb::object> wrap_gil_safe_py_object(nb::object obj)
    {
        return std::shared_ptr<nb::object>(
            new nb::object(std::move(obj)),
            [](nb::object *p) noexcept
            {
                if (p != nullptr)
                {
                    if (Py_IsInitialized())
                    {
                        nb::gil_scoped_acquire gil;
                        delete p;
                    }
                    else
                    {
                        (void)p->release();
                        delete p;
                    }
                }
            });
    }

    struct PyD3D12Optimizer
    {
        barygrad::d3d12::Optimizer opt;
        barygrad::Resolution res{};
        int attr_channels = 3;
        std::size_t num_vertices = 0;

        static PyD3D12Optimizer create(barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int attr_channels)
        {
            const auto res = to_resolution(res_arg);
            auto opt_res = barygrad::d3d12::Optimizer::create(ctx, res, attr_channels);
            return PyD3D12Optimizer{unwrap_result(std::move(opt_res)), res, attr_channels, 0};
        }

        void set_pipeline_config(const barygrad::d3d12::OptimizerPipelineConfig &cfg)
        {
            unwrap_result(opt.set_pipeline_config(cfg));
        }

        barygrad::d3d12::OptimizerPipelineConfig pipeline_config() const noexcept
        {
            return opt.pipeline_config();
        }

        void set_update_substeps(uint32_t substeps)
        {
            unwrap_result(opt.set_update_substeps(substeps));
        }

        uint32_t update_substeps() const noexcept
        {
            return opt.update_substeps();
        }

        void set_gpu_stage_callback(barygrad::d3d12::GpuStageSlot slot, nb::object fn)
        {
            if (fn.is_none())
            {
                opt.clear_gpu_stage_callback(slot);
                return;
            }
            auto safe_fn = wrap_gil_safe_py_object(std::move(fn));
            opt.set_gpu_stage_callback(slot, [safe_fn = std::move(safe_fn)](barygrad::d3d12::Context &ctx, barygrad::d3d12::OptimizerGpuBuffers &buffers, int iteration) -> barygrad::Result<void>
            {
                nb::gil_scoped_acquire gil;
                try
                {
                    (*safe_fn)(nb::cast(&ctx, nb::rv_policy::reference), nb::cast(&buffers, nb::rv_policy::reference), iteration);
                    return {};
                }
                catch (const nb::python_error &e)
                {
                    return std::unexpected(barygrad::Error{barygrad::ErrorCode::InvalidArgument, e.what()});
                }
                catch (const std::exception &e)
                {
                    return std::unexpected(barygrad::Error{barygrad::ErrorCode::InvalidArgument, e.what()});
                }
            });
        }

        void clear_gpu_stage_callback(barygrad::d3d12::GpuStageSlot slot) noexcept
        {
            opt.clear_gpu_stage_callback(slot);
        }

        void clear_all_gpu_stage_callbacks() noexcept
        {
            opt.clear_all_gpu_stage_callbacks();
        }

        void set_adam_options(const barygrad::AdamOptions &opts) noexcept
        {
            opt.set_adam_options(opts);
        }

        void set_antialias_mode(barygrad::AntialiasMode mode) noexcept
        {
            opt.set_antialias_mode(mode);
        }

        void set_loss_options(const barygrad::CompositeLossOptions &opts) noexcept
        {
            opt.set_loss_options(opts);
        }

        void set_target_silhouette(const FloatArrayC &target_silhouette, float silhouette_weight, barygrad::LossKind kind)
        {
            const std::span<const float> span(target_silhouette.data(), target_silhouette.size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_target_silhouette(span, silhouette_weight, kind));
        }

        void set_laplacian_options(const barygrad::LaplacianRegularizerOptions &opts)
        {
            unwrap_result(opt.set_laplacian_options(opts));
        }

        void set_normal_options(const barygrad::NormalRegularizerOptions &opts)
        {
            unwrap_result(opt.set_normal_options(opts));
        }

        void set_optimizer_kind(barygrad::OptimizerKind kind) noexcept
        {
            opt.set_optimizer_kind(kind);
        }

        void set_uniform_adam_options(const barygrad::UniformAdamOptions &opts) noexcept
        {
            opt.set_uniform_adam_options(opts);
        }

        void set_learning_rate(float lr) noexcept
        {
            opt.set_learning_rate(lr);
        }

        void set_elastic_filter_options(const barygrad::ElasticFilterOptions &opts) noexcept
        {
            opt.set_elastic_filter_options(opts);
        }

        void set_elastic_filter_radii(const std::optional<FloatArrayC> &vertex_radii)
        {
            if (!vertex_radii.has_value() || vertex_radii->size() == 0)
            {
                unwrap_result(opt.set_elastic_filter_radii({}));
                return;
            }
            const std::span<const float> sp(vertex_radii->data(), vertex_radii->size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_elastic_filter_radii(sp));
        }

        void set_elastic_filter_components(const std::optional<Uint32ArrayC> &component_ids)
        {
            if (!component_ids.has_value() || component_ids->size() == 0)
            {
                unwrap_result(opt.set_elastic_filter_components({}));
                return;
            }
            if (component_ids->ndim() != 1)
                throw nb::value_error("component_ids must be a contiguous 1D uint32 array");
            const std::span<const uint32_t> sp(component_ids->data(), component_ids->size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_elastic_filter_components(sp));
        }

        uint64_t read_step_count() const
        {
            nb::gil_scoped_release release;
            return unwrap_result(opt.read_step_count());
        }

        uint64_t read_skipped_steps() const
        {
            nb::gil_scoped_release release;
            return unwrap_result(opt.read_skipped_steps());
        }

        void reset_state()
        {
            unwrap_result(opt.reset_state());
        }

        void set_scene(
            const FloatArrayC &positions,
            const Uint32ArrayC &indices,
            const FloatArrayC &vtx_attr,
            const FloatArrayC &mvp_arr,
            const barygrad::RasterizeOptions &opts,
            const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
        {
            const auto mesh = to_mesh_view(positions, indices);
            const auto attr = to_vtx_attr_view(vtx_attr);
            bool is_single = false;
            const auto mvps = parse_mvps(mvp_arr, is_single);
            const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.set_scene(mesh, attr, mvps, vps, opts));
            }
            num_vertices = mesh.num_vertices();
        }

        void set_cameras(
            const FloatArrayC &mvp_arr,
            const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
        {
            bool is_single = false;
            const auto mvps = parse_mvps(mvp_arr, is_single);
            const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
            nb::gil_scoped_release release;
            unwrap_result(opt.set_cameras(mvps, vps));
        }

        void write_positions(const FloatArrayC &positions)
        {
            if (positions.ndim() != 2 || positions.shape(1) != 3)
                throw nb::value_error("positions must have shape (N_v, 3)");
            const std::span<const float> sp(positions.data(), positions.size());
            nb::gil_scoped_release release;
            unwrap_result(opt.write_positions(sp));
        }

        void copy_positions_from_gpu(const barygrad::d3d12::DeviceBuffer &src_positions)
        {
            nb::gil_scoped_release release;
            unwrap_result(opt.copy_positions_from_gpu(src_positions));
        }

        barygrad::d3d12::OptimizerGpuBuffers gpu_buffers() noexcept
        {
            return opt.gpu_buffers();
        }

        barygrad::d3d12::DeviceBuffer &positions_buffer() noexcept { return opt.positions_buffer(); }
        const barygrad::d3d12::DeviceBuffer &indices_buffer() const noexcept { return opt.indices_buffer(); }
        barygrad::d3d12::DeviceBuffer &attributes_buffer() noexcept { return opt.attributes_buffer(); }
        barygrad::d3d12::DeviceBuffer &gradients_buffer() noexcept { return opt.gradients_buffer(); }
        const barygrad::d3d12::DeviceBuffer &geometry_buffer() const noexcept { return opt.geometry_buffer(); }
        const barygrad::d3d12::DeviceBuffer &image_buffer() const noexcept { return opt.image_buffer(); }
        const barygrad::d3d12::DeviceBuffer &silhouette_buffer() const noexcept { return opt.silhouette_buffer(); }

        void set_target_image(const FloatArrayC &target_image)
        {
            const std::span<const float> span(target_image.data(), target_image.size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_target_image(span));
        }

        void set_target_depth(const FloatArrayC &target_depth, float depth_weight)
        {
            const std::span<const float> span(target_depth.data(), target_depth.size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_target_depth(span, depth_weight));
        }

        void set_target_depth_layers(
            const FloatArrayC &target_depths,
            const std::optional<FloatArrayC> &layer_weights)
        {
            if (target_depths.ndim() != 1 && target_depths.ndim() != 3)
                throw nb::value_error("target_depths must have shape (K, H, W) or contiguous 1D (K * H * W,)");
            if (target_depths.ndim() == 3 &&
                (target_depths.shape(1) != static_cast<std::size_t>(res.height) ||
                 target_depths.shape(2) != static_cast<std::size_t>(res.width)))
            {
                throw nb::value_error("target_depths spatial dimensions must match Optimizer resolution");
            }
            std::span<const float> lw_span{};
            if (layer_weights.has_value())
            {
                if (layer_weights->ndim() != 1)
                    throw nb::value_error("layer_weights must be a contiguous 1D float32 array");
                lw_span = std::span<const float>(layer_weights->data(), layer_weights->size());
            }
            const std::span<const float> depth_span(target_depths.data(), target_depths.size());
            nb::gil_scoped_release release;
            unwrap_result(opt.set_target_depth_layers(depth_span, lw_span));
        }

        uint32_t target_depth_layer_count() const noexcept
        {
            return opt.target_depth_layer_count();
        }

        void set_over_compositing_options(const barygrad::OverCompositingOptions &opts)
        {
            unwrap_result(opt.set_over_compositing_options(opts));
        }

        barygrad::OverCompositingOptions over_compositing_options() const
        {
            return opt.over_compositing_options();
        }

        float run(int num_iterations, float learning_rate)
        {
            nb::gil_scoped_release release;
            return unwrap_result(opt.run(num_iterations, learning_rate));
        }

        barygrad::d3d12::RunResult run_with_options(
            int num_iterations,
            const barygrad::d3d12::RunOptions &options,
            nb::object on_progress)
        {
            barygrad::d3d12::ProgressCallback cb;
            if (!on_progress.is_none())
            {
                auto safe_cb = wrap_gil_safe_py_object(std::move(on_progress));
                cb = [safe_cb = std::move(safe_cb)](const barygrad::d3d12::IterationSnapshot &snap) -> bool
                {
                    nb::gil_scoped_acquire gil;
                    nb::object ret = (*safe_cb)(snap);
                    if (ret.is_none())
                        return true;
                    return nb::cast<bool>(ret);
                };
            }
            nb::gil_scoped_release release;
            return unwrap_result(opt.run(num_iterations, options, std::move(cb)));
        }

        std::vector<barygrad::d3d12::PassTiming> profile(int num_iterations, float learning_rate)
        {
            nb::gil_scoped_release release;
            return unwrap_result(opt.profile(num_iterations, learning_rate));
        }

        nb::ndarray<nb::numpy, float> read_positions() const
        {
            if (num_vertices == 0)
                throw nb::value_error("set_scene() must be called before read_positions()");
            std::vector<float> out(num_vertices * 3, 0.0f);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.read_positions(out));
            }
            return make_numpy_array(std::move(out), {num_vertices, std::size_t{3}});
        }

        nb::ndarray<nb::numpy, float> read_depth() const
        {
            std::vector<float> out(res.num_pixels(), 0.0f);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.read_depth(out));
            }
            return make_numpy_array(std::move(out), {static_cast<std::size_t>(res.height), static_cast<std::size_t>(res.width)});
        }

        nb::ndarray<nb::numpy, float> read_depth_layers(uint32_t num_layers) const
        {
            if (num_layers == 0u || num_layers > 32u)
                throw nb::value_error("num_layers must be in [1, 32]");
            std::vector<float> out(static_cast<std::size_t>(num_layers) * res.num_pixels(), 0.0f);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.read_depth_layers(num_layers, out));
            }
            return make_numpy_array(
                std::move(out),
                {static_cast<std::size_t>(num_layers), static_cast<std::size_t>(res.height), static_cast<std::size_t>(res.width)});
        }

        nb::ndarray<nb::numpy, float> read_image() const
        {
            std::vector<float> out(res.num_pixels() * static_cast<std::size_t>(attr_channels), 0.0f);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.read_image(out));
            }
            return make_numpy_array(std::move(out), {static_cast<std::size_t>(res.height), static_cast<std::size_t>(res.width), static_cast<std::size_t>(attr_channels)});
        }

        nb::ndarray<nb::numpy, float> read_silhouette() const
        {
            std::vector<float> out(res.num_pixels(), 0.0f);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.read_silhouette(out));
            }
            return make_numpy_array(std::move(out), {static_cast<std::size_t>(res.height), static_cast<std::size_t>(res.width)});
        }
    };
#endif

} // namespace

NB_MODULE(_barygrad, m)
{
    m.doc() = "Barygrad C++23 differentiable rasterizer Python bindings (CPU + optional D3D12)";

    m.attr("VERSION_MAJOR") = barygrad::kVersionMajor;
    m.attr("VERSION_MINOR") = barygrad::kVersionMinor;
    m.attr("VERSION_PATCH") = barygrad::kVersionPatch;
    m.attr("HAS_D3D12") = barygrad::kHasD3D12Backend;

    // ── Enums ────────────────────────────────────────────────────────────────
    nb::enum_<barygrad::CullMode>(m, "CullMode")
        .value("NONE", barygrad::CullMode::None)
        .value("BACK", barygrad::CullMode::Back)
        .value("FRONT", barygrad::CullMode::Front);

    nb::enum_<barygrad::TextureFilterMode>(m, "TextureFilterMode")
        .value("BILINEAR", barygrad::TextureFilterMode::Bilinear)
        .value("NEAREST", barygrad::TextureFilterMode::Nearest);

    nb::enum_<barygrad::TextureBoundaryMode>(m, "TextureBoundaryMode")
        .value("CLAMP", barygrad::TextureBoundaryMode::Clamp)
        .value("WRAP", barygrad::TextureBoundaryMode::Wrap)
        .value("ZERO", barygrad::TextureBoundaryMode::Zero);

    nb::enum_<barygrad::YDirection>(m, "YDirection")
        .value("UP", barygrad::YDirection::Up)
        .value("DOWN", barygrad::YDirection::Down);

    nb::enum_<barygrad::DepthCompare>(m, "DepthCompare")
        .value("LESS", barygrad::DepthCompare::Less)
        .value("GREATER", barygrad::DepthCompare::Greater);

    nb::enum_<barygrad::DepthMapping>(m, "DepthMapping")
        .value("NDC", barygrad::DepthMapping::Ndc)
        .value("ZERO_TO_ONE", barygrad::DepthMapping::ZeroToOne);

    nb::enum_<barygrad::FillRule>(m, "FillRule")
        .value("EDGE_EPSILON", barygrad::FillRule::EdgeEpsilon)
        .value("TOP_LEFT", barygrad::FillRule::TopLeft);

    nb::enum_<barygrad::ClipWMode>(m, "ClipWMode")
        .value("POSITIVE", barygrad::ClipWMode::Positive)
        .value("NEGATIVE", barygrad::ClipWMode::Negative)
        .value("MATRIX_SIGN", barygrad::ClipWMode::MatrixSign);

    nb::enum_<barygrad::GeometryMode>(m, "GeometryMode")
        .value("SCREEN_BARYCENTRIC", barygrad::GeometryMode::ScreenBarycentric)
        .value("RAY_PLANE", barygrad::GeometryMode::RayPlane);

    nb::enum_<barygrad::AntialiasMode>(m, "AntialiasMode")
        .value("ANALYTICAL_BLEND", barygrad::AntialiasMode::AnalyticalBlend)
        .value("EDGE_GRAD_PASSTHROUGH", barygrad::AntialiasMode::EdgeGradPassthrough);

    nb::enum_<barygrad::LossKind>(m, "LossKind")
        .value("L2", barygrad::LossKind::L2)
        .value("L1", barygrad::LossKind::L1);

    nb::enum_<barygrad::LossDenominator>(m, "LossDenominator")
        .value("ALL_PIXELS", barygrad::LossDenominator::AllPixels)
        .value("ALL_ELEMENTS", barygrad::LossDenominator::AllElements)
        .value("FOREGROUND_PIXELS", barygrad::LossDenominator::ForegroundPixels)
        .value("SUM", barygrad::LossDenominator::Sum);

    nb::enum_<barygrad::NonFiniteGradPolicy>(m, "NonFiniteGradPolicy")
        .value("SKIP_ITERATION", barygrad::NonFiniteGradPolicy::SkipIteration)
        .value("SKIP_ELEMENT", barygrad::NonFiniteGradPolicy::SkipElement);

    nb::enum_<barygrad::OptimizerKind>(m, "OptimizerKind")
        .value("ADAM", barygrad::OptimizerKind::Adam)
        .value("UNIFORM_ADAM", barygrad::OptimizerKind::UniformAdam);

    // ── Core types & options ─────────────────────────────────────────────────
    nb::class_<barygrad::Resolution>(m, "Resolution")
        .def(nb::init<int, int>(), "width"_a = 0, "height"_a = 0)
        .def_rw("width", &barygrad::Resolution::width)
        .def_rw("height", &barygrad::Resolution::height)
        .def_prop_ro("num_pixels", &barygrad::Resolution::num_pixels)
        .def("valid", &barygrad::Resolution::valid)
        .def("__repr__", [](const barygrad::Resolution &r)
             { return "Resolution(width=" + std::to_string(r.width) + ", height=" + std::to_string(r.height) + ")"; });

    nb::class_<barygrad::Viewport>(m, "Viewport")
        .def(nb::init<int, int, int, int>(), "x"_a = 0, "y"_a = 0, "width"_a = 0, "height"_a = 0)
        .def_rw("x", &barygrad::Viewport::x)
        .def_rw("y", &barygrad::Viewport::y)
        .def_rw("width", &barygrad::Viewport::width)
        .def_rw("height", &barygrad::Viewport::height)
        .def("__eq__", [](const barygrad::Viewport &a, const barygrad::Viewport &b)
             { return a == b; })
        .def("__repr__", [](const barygrad::Viewport &v)
             { return "Viewport(x=" + std::to_string(v.x) + ", y=" + std::to_string(v.y) +
                      ", width=" + std::to_string(v.width) + ", height=" + std::to_string(v.height) + ")"; });

    nb::class_<barygrad::RasterizeOptions>(m, "RasterizeOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::RasterizeOptions *self,
                            barygrad::CullMode cull_mode,
                            float clear_depth,
                            float edge_epsilon,
                            float min_depth,
                            float max_depth,
                            bool clip_near_plane,
                            float near_w_epsilon,
                            barygrad::YDirection y_direction,
                            barygrad::DepthCompare depth_compare,
                            barygrad::DepthMapping depth_mapping,
                            bool clip_depth_range,
                            std::optional<float> z_buffer_init,
                            std::optional<float> background_depth,
                            float sample_offset_x,
                            float sample_offset_y,
                            barygrad::FillRule fill_rule,
                            barygrad::ClipWMode clip_w_mode,
                            barygrad::GeometryMode geometry_mode)
             { new (self) barygrad::RasterizeOptions{
                   cull_mode, clear_depth, edge_epsilon, min_depth, max_depth,
                   clip_near_plane, near_w_epsilon, y_direction, depth_compare,
                   depth_mapping, clip_depth_range, z_buffer_init, background_depth,
                   sample_offset_x, sample_offset_y, fill_rule, clip_w_mode, geometry_mode}; },
             "cull_mode"_a = barygrad::CullMode::None,
             "clear_depth"_a = 1.0f,
             "edge_epsilon"_a = 1e-6f,
             "min_depth"_a = -1.0f,
             "max_depth"_a = 1.0f,
             "clip_near_plane"_a = false,
             "near_w_epsilon"_a = 1e-4f,
             "y_direction"_a = barygrad::YDirection::Up,
             "depth_compare"_a = barygrad::DepthCompare::Less,
             "depth_mapping"_a = barygrad::DepthMapping::Ndc,
             "clip_depth_range"_a = true,
             "z_buffer_init"_a = nb::none(),
             "background_depth"_a = nb::none(),
             "sample_offset_x"_a = 0.5f,
             "sample_offset_y"_a = 0.5f,
             "fill_rule"_a = barygrad::FillRule::EdgeEpsilon,
             "clip_w_mode"_a = barygrad::ClipWMode::Positive,
             "geometry_mode"_a = barygrad::GeometryMode::ScreenBarycentric)
        .def_rw("cull_mode", &barygrad::RasterizeOptions::cull_mode)
        .def_rw("clear_depth", &barygrad::RasterizeOptions::clear_depth)
        .def_rw("edge_epsilon", &barygrad::RasterizeOptions::edge_epsilon)
        .def_rw("min_depth", &barygrad::RasterizeOptions::min_depth)
        .def_rw("max_depth", &barygrad::RasterizeOptions::max_depth)
        .def_rw("clip_near_plane", &barygrad::RasterizeOptions::clip_near_plane)
        .def_rw("near_w_epsilon", &barygrad::RasterizeOptions::near_w_epsilon)
        .def_rw("y_direction", &barygrad::RasterizeOptions::y_direction)
        .def_rw("depth_compare", &barygrad::RasterizeOptions::depth_compare)
        .def_rw("depth_mapping", &barygrad::RasterizeOptions::depth_mapping)
        .def_rw("clip_depth_range", &barygrad::RasterizeOptions::clip_depth_range)
        .def_rw("z_buffer_init", &barygrad::RasterizeOptions::z_buffer_init)
        .def_rw("background_depth", &barygrad::RasterizeOptions::background_depth)
        .def_rw("sample_offset_x", &barygrad::RasterizeOptions::sample_offset_x)
        .def_rw("sample_offset_y", &barygrad::RasterizeOptions::sample_offset_y)
        .def_rw("fill_rule", &barygrad::RasterizeOptions::fill_rule)
        .def_rw("clip_w_mode", &barygrad::RasterizeOptions::clip_w_mode)
        .def_rw("geometry_mode", &barygrad::RasterizeOptions::geometry_mode)
        .def("effective_background_depth", &barygrad::RasterizeOptions::effective_background_depth);

    nb::class_<barygrad::TextureOptions>(m, "TextureOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::TextureOptions *self,
                            barygrad::TextureFilterMode filter_mode,
                            barygrad::TextureBoundaryMode boundary_mode,
                            float background_value)
             { new (self) barygrad::TextureOptions{filter_mode, boundary_mode, background_value}; },
             "filter_mode"_a = barygrad::TextureFilterMode::Bilinear,
             "boundary_mode"_a = barygrad::TextureBoundaryMode::Clamp,
             "background_value"_a = 0.0f)
        .def_rw("filter_mode", &barygrad::TextureOptions::filter_mode)
        .def_rw("boundary_mode", &barygrad::TextureOptions::boundary_mode)
        .def_rw("background_value", &barygrad::TextureOptions::background_value);

    nb::class_<barygrad::AdamOptions>(m, "AdamOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::AdamOptions *self, float lr, float beta1, float beta2, float eps)
             { new (self) barygrad::AdamOptions{lr, beta1, beta2, eps}; },
             "lr"_a = 1e-2f,
             "beta1"_a = 0.9f,
             "beta2"_a = 0.999f,
             "eps"_a = 1e-8f)
        .def_rw("lr", &barygrad::AdamOptions::lr)
        .def_rw("beta1", &barygrad::AdamOptions::beta1)
        .def_rw("beta2", &barygrad::AdamOptions::beta2)
        .def_rw("eps", &barygrad::AdamOptions::eps);

    nb::class_<barygrad::LossTermConfig>(m, "LossTermConfig")
        .def(nb::init<>())
        .def("__init__", [](barygrad::LossTermConfig *self, bool enabled, barygrad::LossKind kind, barygrad::LossDenominator denominator, float weight, bool foreground_only)
             { new (self) barygrad::LossTermConfig{enabled, kind, denominator, weight, foreground_only}; },
             "enabled"_a = false,
             "kind"_a = barygrad::LossKind::L2,
             "denominator"_a = barygrad::LossDenominator::AllPixels,
             "weight"_a = 1.0f,
             "foreground_only"_a = false)
        .def_rw("enabled", &barygrad::LossTermConfig::enabled)
        .def_rw("kind", &barygrad::LossTermConfig::kind)
        .def_rw("denominator", &barygrad::LossTermConfig::denominator)
        .def_rw("weight", &barygrad::LossTermConfig::weight)
        .def_rw("foreground_only", &barygrad::LossTermConfig::foreground_only);

    nb::class_<barygrad::CompositeLossOptions>(m, "CompositeLossOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::CompositeLossOptions *self, const barygrad::LossTermConfig &image, const barygrad::LossTermConfig &depth, const barygrad::LossTermConfig &silhouette)
             { new (self) barygrad::CompositeLossOptions{image, depth, silhouette}; },
             "image"_a = barygrad::LossTermConfig{true, barygrad::LossKind::L2, barygrad::LossDenominator::AllPixels, 1.0f, false},
             "depth"_a = barygrad::LossTermConfig{false, barygrad::LossKind::L2, barygrad::LossDenominator::AllPixels, 0.0f, true},
             "silhouette"_a = barygrad::LossTermConfig{false, barygrad::LossKind::L1, barygrad::LossDenominator::AllPixels, 0.0f, false})
        .def_rw("image", &barygrad::CompositeLossOptions::image)
        .def_rw("depth", &barygrad::CompositeLossOptions::depth)
        .def_rw("silhouette", &barygrad::CompositeLossOptions::silhouette);

    nb::class_<barygrad::GraphLaplacianCsr>(m, "GraphLaplacianCsr")
        .def(nb::init<>())
        .def_ro("num_vertices", &barygrad::GraphLaplacianCsr::num_vertices)
        .def_prop_ro("vtx2idx_offset", [](const barygrad::GraphLaplacianCsr &c)
                     {
                         std::vector<uint32_t> copy(c.vtx2idx_offset.begin(), c.vtx2idx_offset.end());
                         const std::size_t n = copy.size();
                         return make_numpy_array(std::move(copy), {n});
                     }, nb::rv_policy::move)
        .def_prop_ro("idx2vtx", [](const barygrad::GraphLaplacianCsr &c)
                     {
                         std::vector<uint32_t> copy(c.idx2vtx.begin(), c.idx2vtx.end());
                         const std::size_t n = copy.size();
                         return make_numpy_array(std::move(copy), {n});
                     }, nb::rv_policy::move);

    nb::class_<barygrad::LaplacianRegularizerOptions>(m, "LaplacianRegularizerOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::LaplacianRegularizerOptions *self, float weight, bool normalize_by_initial_area)
             { new (self) barygrad::LaplacianRegularizerOptions{weight, normalize_by_initial_area}; },
             "weight"_a = 1.0f, "normalize_by_initial_area"_a = false)
        .def_rw("weight", &barygrad::LaplacianRegularizerOptions::weight)
        .def_rw("normalize_by_initial_area", &barygrad::LaplacianRegularizerOptions::normalize_by_initial_area);

    nb::class_<barygrad::NormalRegularizerOptions>(m, "NormalRegularizerOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::NormalRegularizerOptions *self, float weight, float eps)
             { new (self) barygrad::NormalRegularizerOptions{weight, eps}; },
             "weight"_a = 1.0f, "eps"_a = 1e-12f)
        .def_rw("weight", &barygrad::NormalRegularizerOptions::weight)
        .def_rw("eps", &barygrad::NormalRegularizerOptions::eps);

    nb::enum_<barygrad::ElasticRadiusMode>(m, "ElasticRadiusMode")
        .value("FIXED", barygrad::ElasticRadiusMode::Fixed)
        .value("PER_VERTEX", barygrad::ElasticRadiusMode::PerVertex);

    nb::enum_<barygrad::ElasticFilterMethod>(m, "ElasticFilterMethod")
        .value("BRUTE_FORCE", barygrad::ElasticFilterMethod::BruteForce)
        .value("BARNES_HUT", barygrad::ElasticFilterMethod::BarnesHut)
        .value("FAST_MULTIPOLE", barygrad::ElasticFilterMethod::FastMultipole)
        .value("AUTO", barygrad::ElasticFilterMethod::Auto);

    nb::class_<barygrad::ElasticFilterOptions>(m, "ElasticFilterOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::ElasticFilterOptions *self, bool enabled, float nu, barygrad::ElasticRadiusMode radius_mode, float fixed_radius, float adaptive_scale, float min_radius, barygrad::ElasticFilterMethod method, float theta, uint32_t multipole_order, uint32_t leaf_size, uint32_t rebuild_interval, bool isolate_connected_components)
             { new (self) barygrad::ElasticFilterOptions{enabled, nu, radius_mode, fixed_radius, adaptive_scale, min_radius, method, theta, multipole_order, leaf_size, rebuild_interval, isolate_connected_components}; },
             "enabled"_a = false,
             "nu"_a = 0.2f,
             "radius_mode"_a = barygrad::ElasticRadiusMode::Fixed,
             "fixed_radius"_a = 1e-2f,
             "adaptive_scale"_a = 2.0f,
             "min_radius"_a = 1e-7f,
             "method"_a = barygrad::ElasticFilterMethod::Auto,
             "theta"_a = 0.5f,
             "multipole_order"_a = 2u,
             "leaf_size"_a = 32u,
             "rebuild_interval"_a = 1u,
             "isolate_connected_components"_a = false)
        .def_rw("enabled", &barygrad::ElasticFilterOptions::enabled)
        .def_rw("nu", &barygrad::ElasticFilterOptions::nu)
        .def_rw("radius_mode", &barygrad::ElasticFilterOptions::radius_mode)
        .def_rw("fixed_radius", &barygrad::ElasticFilterOptions::fixed_radius)
        .def_rw("adaptive_scale", &barygrad::ElasticFilterOptions::adaptive_scale)
        .def_rw("min_radius", &barygrad::ElasticFilterOptions::min_radius)
        .def_rw("method", &barygrad::ElasticFilterOptions::method)
        .def_rw("theta", &barygrad::ElasticFilterOptions::theta)
        .def_rw("multipole_order", &barygrad::ElasticFilterOptions::multipole_order)
        .def_rw("leaf_size", &barygrad::ElasticFilterOptions::leaf_size)
        .def_rw("rebuild_interval", &barygrad::ElasticFilterOptions::rebuild_interval)
        .def_rw("isolate_connected_components", &barygrad::ElasticFilterOptions::isolate_connected_components);

    nb::class_<barygrad::OverCompositingOptions>(m, "OverCompositingOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::OverCompositingOptions *self,
                            bool enabled,
                            uint32_t num_layers,
                            bool alpha_from_vertex_attr,
                            float default_alpha,
                            std::vector<float> layer_alphas,
                            std::array<float, 4> background_color)
             { new (self) barygrad::OverCompositingOptions{
                   enabled, num_layers, alpha_from_vertex_attr, default_alpha, std::move(layer_alphas), background_color}; },
             "enabled"_a = false,
             "num_layers"_a = 1u,
             "alpha_from_vertex_attr"_a = false,
             "default_alpha"_a = 0.5f,
             "layer_alphas"_a = std::vector<float>{},
             "background_color"_a = std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.0f})
        .def_rw("enabled", &barygrad::OverCompositingOptions::enabled)
        .def_rw("num_layers", &barygrad::OverCompositingOptions::num_layers)
        .def_rw("alpha_from_vertex_attr", &barygrad::OverCompositingOptions::alpha_from_vertex_attr)
        .def_rw("default_alpha", &barygrad::OverCompositingOptions::default_alpha)
        .def_rw("layer_alphas", &barygrad::OverCompositingOptions::layer_alphas)
        .def_rw("background_color", &barygrad::OverCompositingOptions::background_color);

    nb::class_<barygrad::ElasticFilterStats>(m, "ElasticFilterStats")
        .def(nb::init<>())
        .def_ro("num_sources", &barygrad::ElasticFilterStats::num_sources)
        .def_ro("num_leaves", &barygrad::ElasticFilterStats::num_leaves)
        .def_ro("num_nodes", &barygrad::ElasticFilterStats::num_nodes)
        .def_ro("workspace_bytes", &barygrad::ElasticFilterStats::workspace_bytes)
        .def_ro("topology_builds", &barygrad::ElasticFilterStats::topology_builds)
        .def_ro("moment_refits", &barygrad::ElasticFilterStats::moment_refits);

    nb::class_<barygrad::UniformAdamOptions>(m, "UniformAdamOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::UniformAdamOptions *self, float lr, float beta1, float beta2, float eps, uint32_t vector_dim, barygrad::NonFiniteGradPolicy non_finite_policy)
             { new (self) barygrad::UniformAdamOptions{lr, beta1, beta2, eps, vector_dim, non_finite_policy}; },
             "lr"_a = 1e-2f,
             "beta1"_a = 0.9f,
             "beta2"_a = 0.999f,
             "eps"_a = 1e-8f,
             "vector_dim"_a = 3u,
             "non_finite_policy"_a = barygrad::NonFiniteGradPolicy::SkipIteration)
        .def_rw("lr", &barygrad::UniformAdamOptions::lr)
        .def_rw("beta1", &barygrad::UniformAdamOptions::beta1)
        .def_rw("beta2", &barygrad::UniformAdamOptions::beta2)
        .def_rw("eps", &barygrad::UniformAdamOptions::eps)
        .def_rw("vector_dim", &barygrad::UniformAdamOptions::vector_dim)
        .def_rw("non_finite_policy", &barygrad::UniformAdamOptions::non_finite_policy);

    // ── GeometryBuffer ───────────────────────────────────────────────────────
    nb::class_<barygrad::GeometryBuffer>(m, "GeometryBuffer")
        .def(nb::init<>())
        .def_prop_ro("width", [](const barygrad::GeometryBuffer &g)
                     { return g.resolution.width; })
        .def_prop_ro("height", [](const barygrad::GeometryBuffer &g)
                     { return g.resolution.height; })
        .def_prop_ro("resolution", [](const barygrad::GeometryBuffer &g)
                     { return g.resolution; })
        .def("uv", [](const barygrad::GeometryBuffer &g)
             {
                 const auto h = static_cast<std::size_t>(g.resolution.height);
                 const auto w = static_cast<std::size_t>(g.resolution.width);
                 std::vector<float> out(h * w * 2);
                 for (std::size_t i = 0; i < g.pixels.size(); ++i)
                 {
                     out[i * 2 + 0] = g.pixels[i].u;
                     out[i * 2 + 1] = g.pixels[i].v;
                 }
                 return make_numpy_array(std::move(out), {h, w, std::size_t{2}});
             })
        .def("depth", [](const barygrad::GeometryBuffer &g)
             {
                 barygrad::ScalarBuffer<float> out;
                 unwrap_result(barygrad::cpu::extract_depth(g, out));
                 return scalar_to_numpy(std::move(out));
             })
        .def("tri_id", [](const barygrad::GeometryBuffer &g)
             {
                 barygrad::ScalarBuffer<uint32_t> out;
                 unwrap_result(barygrad::cpu::extract_tri_id(g, out));
                 return scalar_to_numpy(std::move(out));
             })
        .def("silhouette", [](const barygrad::GeometryBuffer &g, float foreground_value, float background_value)
             {
                 barygrad::ImageBuffer img;
                 unwrap_result(barygrad::cpu::extract_silhouette(g, img, foreground_value, background_value));
                 const auto h = static_cast<std::size_t>(img.resolution.height);
                 const auto w = static_cast<std::size_t>(img.resolution.width);
                 return make_numpy_array(std::move(img.data), {h, w});
             },
             "foreground_value"_a = 1.0f, "background_value"_a = 0.0f)
        .def_rw("options", &barygrad::GeometryBuffer::options)
        .def_rw("viewports", &barygrad::GeometryBuffer::viewports)
        .def("__repr__", [](const barygrad::GeometryBuffer &g)
             { return "GeometryBuffer(width=" + std::to_string(g.resolution.width) +
                      ", height=" + std::to_string(g.resolution.height) + ")"; });

    // ── Adam ─────────────────────────────────────────────────────────────────
    nb::class_<barygrad::Adam>(m, "Adam")
        .def(nb::init<std::size_t, barygrad::AdamOptions>(),
             "num_params"_a,
             "opts"_a = barygrad::AdamOptions{})
        .def("reset", &barygrad::Adam::reset)
        .def("set_lr", &barygrad::Adam::set_lr, "lr"_a)
        .def_prop_ro("options", &barygrad::Adam::options)
        .def_prop_ro("step_count", &barygrad::Adam::step_count)
        .def("step", [](barygrad::Adam &self, FloatArrayMutC params, FloatArrayC grads)
             {
                 std::span<float> p(params.data(), params.size());
                 std::span<const float> g(grads.data(), grads.size());
                 nb::gil_scoped_release release;
                 unwrap_result(self.step(p, g));
             },
             "params"_a, "grads"_a);

    nb::class_<barygrad::UniformAdam>(m, "UniformAdam")
        .def(nb::init<std::size_t, barygrad::UniformAdamOptions>(),
             "num_params"_a,
             "opts"_a = barygrad::UniformAdamOptions{})
        .def("reset", &barygrad::UniformAdam::reset)
        .def("set_lr", &barygrad::UniformAdam::set_lr, "lr"_a)
        .def("set_non_finite_policy", &barygrad::UniformAdam::set_non_finite_policy, "policy"_a)
        .def_prop_ro("options", &barygrad::UniformAdam::options)
        .def_prop_ro("step_count", &barygrad::UniformAdam::step_count)
        .def_prop_ro("skipped_steps", &barygrad::UniformAdam::skipped_steps)
        .def_prop_ro("g1", [](const barygrad::UniformAdam &self)
                     {
                         const auto s = self.g1();
                         std::vector<float> copy(s.begin(), s.end());
                         const std::size_t n = copy.size();
                         return make_numpy_array(std::move(copy), {n});
                     }, nb::rv_policy::move)
        .def_prop_ro("g2", [](const barygrad::UniformAdam &self)
                     {
                         const auto s = self.g2();
                         std::vector<float> copy(s.begin(), s.end());
                         const std::size_t n = copy.size();
                         return make_numpy_array(std::move(copy), {n});
                     }, nb::rv_policy::move)
        .def("step", [](barygrad::UniformAdam &self, FloatArrayMutC params, FloatArrayC grads)
             {
                 std::span<float> p(params.data(), params.size());
                 std::span<const float> g(grads.data(), grads.size());
                 nb::gil_scoped_release release;
                 unwrap_result(self.step(p, g));
             },
             "params"_a, "grads"_a);

    m.def("make_peel_rasterize_options", &barygrad::make_peel_rasterize_options);

    m.def("identity_mat4", []()
          {
              const auto id = barygrad::identity_mat4();
              std::vector<float> vec(id.begin(), id.end());
              return make_numpy_array(std::move(vec), {std::size_t{4}, std::size_t{4}});
          });

    // ── CPU backend submodule ────────────────────────────────────────────────
    auto cpu = m.def_submodule("cpu", "CPU differentiable rasterization backend");

    cpu.def("rasterize", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto res = to_resolution(res_arg);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                barygrad::GeometryBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::rasterize(mesh, mvps, vps, res, out, opts));
                }
                return out;
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    cpu.def("rasterize_layers", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, std::size_t num_layers, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto res = to_resolution(res_arg);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                std::vector<barygrad::GeometryBuffer> layers(num_layers);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::rasterize_layers(mesh, mvps, vps, res, num_layers, layers, opts));
                }
                return layers;
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "num_layers"_a,
            "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    nb::class_<barygrad::cpu::DepthPeeler>(cpu, "DepthPeeler")
        .def_static("create", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
                    {
                        const auto mesh = to_mesh_view(positions, indices);
                        bool is_single = false;
                        const auto mvps = parse_mvps(mvp_arr, is_single);
                        const auto res = to_resolution(res_arg);
                        const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::cpu::DepthPeeler::create(mesh, mvps, vps, res, opts));
                    },
                    "positions"_a, "indices"_a, "mvp"_a, "resolution"_a,
                    "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none())
        .def("valid", &barygrad::cpu::DepthPeeler::valid)
        .def_prop_ro("resolution", &barygrad::cpu::DepthPeeler::resolution)
        .def_prop_ro("layer_index", &barygrad::cpu::DepthPeeler::layer_index)
        .def("next_layer", [](barygrad::cpu::DepthPeeler &self)
             {
                 barygrad::GeometryBuffer g;
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.next_layer(g));
                 }
                 return g;
             });

    cpu.def("interpolate", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, float background_value, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                const auto attr = to_vtx_attr_view(vtx_attr);
                barygrad::ImageBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::interpolate(mesh, mvps, vps, geom, attr, out, background_value));
                }
                return image_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "background_value"_a = 0.0f, "viewports"_a = nb::none());

    cpu.def("texture", [](const FloatArrayC &tex_arr, const FloatArrayC &uv_img_arr, const barygrad::GeometryBuffer &geom, const barygrad::TextureOptions &opts)
            {
                const auto tex = to_texture_view(tex_arr);
                const auto uv_img = to_image_buffer(uv_img_arr, "uv_image");
                barygrad::ImageBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::texture(tex, uv_img, geom, out, opts));
                }
                return image_to_numpy(std::move(out));
            },
            "tex"_a, "uv_image"_a, "geom"_a, "opts"_a = barygrad::TextureOptions{});

    cpu.def("antialias", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, barygrad::AntialiasMode mode, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                const auto img = to_image_buffer(img_arr, "image");
                barygrad::ImageBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::antialias(mesh, mvps, vps, geom, img, out, mode));
                }
                return image_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a,
            "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "viewports"_a = nb::none());

    cpu.def("rasterize_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const std::optional<FloatArrayC> &dL_d_uv, const std::optional<FloatArrayC> &dL_d_depth, const std::optional<FloatArrayC> &dL_d_clip_w, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                barygrad::RasterizeBackwardInput grad_in{};
                if (dL_d_uv.has_value())
                    grad_in.dL_d_uv = std::span<const float>(dL_d_uv->data(), dL_d_uv->size());
                if (dL_d_depth.has_value())
                    grad_in.dL_d_depth = std::span<const float>(dL_d_depth->data(), dL_d_depth->size());
                if (dL_d_clip_w.has_value())
                    grad_in.dL_d_clip_w = std::span<const float>(dL_d_clip_w->data(), dL_d_clip_w->size());
                std::vector<float> dL_d_pos(mesh.num_vertices() * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::rasterize_backward(mesh, mvps, vps, geom, grad_in, dL_d_pos));
                }
                return make_numpy_array(std::move(dL_d_pos), {mesh.num_vertices(), std::size_t{3}});
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a,
            "dL_d_uv"_a = nb::none(), "dL_d_depth"_a = nb::none(), "dL_d_clip_w"_a = nb::none(), "viewports"_a = nb::none());

    cpu.def("interpolate_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                const auto attr = to_vtx_attr_view(vtx_attr);
                const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                const std::size_t V = mesh.num_vertices();
                const auto C = static_cast<std::size_t>(attr.num_channels);
                const auto h = static_cast<std::size_t>(geom.resolution.height);
                const auto w = static_cast<std::size_t>(geom.resolution.width);
                const std::size_t N = mvps.size();

                std::vector<float> g_attr(V * C, 0.0f);
                std::vector<float> g_uv(h * w * 2, 0.0f);
                std::vector<float> g_clip_w(N * V, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::interpolate_backward(
                        mesh, mvps, vps, geom, attr, d_img,
                        barygrad::VertexAttrGradView{g_attr, attr.num_channels},
                        g_uv, g_clip_w));
                }
                auto clip_w_arr = is_single
                                      ? make_numpy_array(std::move(g_clip_w), {V})
                                      : make_numpy_array(std::move(g_clip_w), {N, V});
                return std::make_tuple(
                    make_numpy_array(std::move(g_attr), {V, C}),
                    make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}),
                    std::move(clip_w_arr));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a, "viewports"_a = nb::none());

    cpu.def("interpolate_rasterize_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image, const std::optional<FloatArrayC> &dL_d_depth, bool return_attr_grad, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                const auto attr = to_vtx_attr_view(vtx_attr);
                const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());
                std::span<const float> d_dep{};
                if (dL_d_depth.has_value())
                    d_dep = std::span<const float>(dL_d_depth->data(), dL_d_depth->size());

                const std::size_t V = mesh.num_vertices();
                const auto C = static_cast<std::size_t>(attr.num_channels);
                std::vector<float> g_pos(V * 3, 0.0f);
                std::vector<float> g_attr;
                barygrad::VertexAttrGradView attr_grad{};
                if (return_attr_grad)
                {
                    g_attr.assign(V * C, 0.0f);
                    attr_grad = barygrad::VertexAttrGradView{g_attr, attr.num_channels};
                }
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::interpolate_rasterize_backward(
                        mesh, mvps, vps, geom, attr, d_img, g_pos, attr_grad, d_dep));
                }
                nb::object pos_obj = nb::cast(make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
                if (!return_attr_grad)
                    return pos_obj;
                nb::object attr_obj = nb::cast(make_numpy_array(std::move(g_attr), {V, C}));
                return nb::object(nb::make_tuple(std::move(pos_obj), std::move(attr_obj)));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a,
            "dL_d_depth"_a = nb::none(), "return_attr_grad"_a = false, "viewports"_a = nb::none());

    cpu.def("texture_backward", [](const FloatArrayC &tex_arr, const FloatArrayC &uv_img_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &dL_d_image, const barygrad::TextureOptions &opts)
            {
                const auto tex = to_texture_view(tex_arr);
                const auto uv_img = to_image_buffer(uv_img_arr, "uv_image");
                const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                const auto th = static_cast<std::size_t>(tex.resolution.height);
                const auto tw = static_cast<std::size_t>(tex.resolution.width);
                const auto tc = static_cast<std::size_t>(tex.num_channels);
                const auto h = static_cast<std::size_t>(geom.resolution.height);
                const auto w = static_cast<std::size_t>(geom.resolution.width);

                std::vector<float> g_tex(th * tw * tc, 0.0f);
                std::vector<float> g_uv(h * w * 2, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::texture_backward(
                        tex, uv_img, geom, d_img,
                        barygrad::TextureGradView{g_tex, tex.resolution, tex.num_channels},
                        g_uv, opts));
                }
                return std::make_tuple(
                    make_numpy_array(std::move(g_tex), {th, tw, tc}),
                    make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}));
            },
            "tex"_a, "uv_image"_a, "geom"_a, "dL_d_image"_a, "opts"_a = barygrad::TextureOptions{});

    cpu.def("antialias_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, const FloatArrayC &dL_d_aa, barygrad::AntialiasMode mode, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                const auto img = to_image_buffer(img_arr, "image");
                const std::span<const float> d_aa(dL_d_aa.data(), dL_d_aa.size());

                const auto h = static_cast<std::size_t>(img.resolution.height);
                const auto w = static_cast<std::size_t>(img.resolution.width);
                const auto c = static_cast<std::size_t>(img.num_channels);
                const std::size_t V = mesh.num_vertices();

                std::vector<float> g_img(h * w * c, 0.0f);
                std::vector<float> g_pos(V * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::antialias_backward(mesh, mvps, vps, geom, img, d_aa, g_img, g_pos, mode));
                }
                return std::make_tuple(
                    make_numpy_array(std::move(g_img), {h, w, c}),
                    make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a, "dL_d_aa"_a,
            "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "viewports"_a = nb::none());

    cpu.def("pix2tri", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto res = to_resolution(res_arg);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                barygrad::ScalarBuffer<uint32_t> out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::pix2tri(mesh, mvps, vps, res, out, opts));
                }
                return scalar_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    cpu.def("pix2depth", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
            {
                const auto mesh = to_mesh_view(positions, indices);
                bool is_single = false;
                const auto mvps = parse_mvps(mvp_arr, is_single);
                const auto res = to_resolution(res_arg);
                const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                barygrad::ScalarBuffer<float> out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::pix2depth(mesh, mvps, vps, res, out, opts));
                }
                return scalar_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    cpu.def("extract_tri_id", [](const barygrad::GeometryBuffer &geom)
            {
                barygrad::ScalarBuffer<uint32_t> out;
                unwrap_result(barygrad::cpu::extract_tri_id(geom, out));
                return scalar_to_numpy(std::move(out));
            },
            "geom"_a);

    cpu.def("extract_depth", [](const barygrad::GeometryBuffer &geom)
            {
                barygrad::ScalarBuffer<float> out;
                unwrap_result(barygrad::cpu::extract_depth(geom, out));
                return scalar_to_numpy(std::move(out));
            },
            "geom"_a);

    cpu.def("extract_silhouette", [](const barygrad::GeometryBuffer &geom, float foreground_value, float background_value)
            {
                barygrad::ImageBuffer out;
                unwrap_result(barygrad::cpu::extract_silhouette(geom, out, foreground_value, background_value));
                const auto h = static_cast<std::size_t>(out.resolution.height);
                const auto w = static_cast<std::size_t>(out.resolution.width);
                return make_numpy_array(std::move(out.data), {h, w});
            },
            "geom"_a, "foreground_value"_a = 1.0f, "background_value"_a = 0.0f);

    cpu.def("loss", [](const FloatArrayC &pred, const FloatArrayC &target, barygrad::LossKind kind, barygrad::LossDenominator denominator, float weight, const barygrad::GeometryBuffer *geom, bool foreground_only)
            {
                const bool is_hwc = (pred.ndim() == 3);
                if (pred.ndim() != 2 && pred.ndim() != 3)
                    throw nb::value_error("pred must have shape (H, W) or (H, W, C)");
                if (pred.ndim() != target.ndim() ||
                    pred.shape(0) != target.shape(0) ||
                    pred.shape(1) != target.shape(1) ||
                    (is_hwc && pred.shape(2) != target.shape(2)))
                    throw nb::value_error("pred and target shapes must match");
                const barygrad::Resolution res{static_cast<int>(pred.shape(1)), static_cast<int>(pred.shape(0))};
                const int C = is_hwc ? static_cast<int>(pred.shape(2)) : 1;
                std::vector<float> grad(pred.size(), 0.0f);
                float val = 0.0f;
                {
                    nb::gil_scoped_release release;
                    val = unwrap_result(barygrad::cpu::loss(
                        res, C,
                        std::span<const float>(pred.data(), pred.size()),
                        std::span<const float>(target.data(), target.size()),
                        grad, kind, denominator, weight, geom, foreground_only));
                }
                const auto h = static_cast<std::size_t>(res.height);
                const auto w = static_cast<std::size_t>(res.width);
                auto grad_arr = is_hwc
                                    ? make_numpy_array(std::move(grad), {h, w, static_cast<std::size_t>(C)})
                                    : make_numpy_array(std::move(grad), {h, w});
                return std::make_tuple(val, std::move(grad_arr));
            },
            "pred"_a, "target"_a,
            "kind"_a = barygrad::LossKind::L2,
            "denominator"_a = barygrad::LossDenominator::AllPixels,
            "weight"_a = 1.0f,
            "geom"_a = nb::none(),
            "foreground_only"_a = false);

    cpu.def("composite_loss", [](const ResolutionArg &res_arg, int image_channels, const std::optional<FloatArrayC> &pred_image, const std::optional<FloatArrayC> &target_image, const barygrad::GeometryBuffer *geom, const std::optional<FloatArrayC> &target_depth, const std::optional<FloatArrayC> &pred_silhouette, const std::optional<FloatArrayC> &target_silhouette, const barygrad::CompositeLossOptions &opts)
            {
                const auto res = to_resolution(res_arg);
                const std::size_t n_pix = res.num_pixels();
                barygrad::cpu::CompositeLossInput in{};
                in.resolution = res;
                in.image_channels = image_channels;
                if (pred_image.has_value())
                    in.pred_image = std::span<const float>(pred_image->data(), pred_image->size());
                if (target_image.has_value())
                    in.target_image = std::span<const float>(target_image->data(), target_image->size());
                in.geom = geom;
                if (target_depth.has_value())
                    in.target_depth = std::span<const float>(target_depth->data(), target_depth->size());
                if (pred_silhouette.has_value())
                    in.pred_silhouette = std::span<const float>(pred_silhouette->data(), pred_silhouette->size());
                if (target_silhouette.has_value())
                    in.target_silhouette = std::span<const float>(target_silhouette->data(), target_silhouette->size());

                std::vector<float> g_img((opts.image.enabled && image_channels > 0) ? (n_pix * static_cast<std::size_t>(image_channels)) : 0, 0.0f);
                std::vector<float> g_dep(opts.depth.enabled ? n_pix : 0, 0.0f);
                std::vector<float> g_sil(opts.silhouette.enabled ? n_pix : 0, 0.0f);
                barygrad::cpu::CompositeLossGradOutput gout{g_img, g_dep, g_sil};
                float val = 0.0f;
                {
                    nb::gil_scoped_release release;
                    val = unwrap_result(barygrad::cpu::composite_loss(in, opts, gout));
                }
                const auto h = static_cast<std::size_t>(res.height);
                const auto w = static_cast<std::size_t>(res.width);
                nb::object img_grad_obj = g_img.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_img), {h, w, static_cast<std::size_t>(image_channels)}));
                nb::object dep_grad_obj = g_dep.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_dep), {h, w}));
                nb::object sil_grad_obj = g_sil.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_sil), {h, w}));
                return std::make_tuple(val, img_grad_obj, dep_grad_obj, sil_grad_obj);
            },
            "resolution"_a, "image_channels"_a = 3,
            "pred_image"_a = nb::none(), "target_image"_a = nb::none(),
            "geom"_a = nb::none(), "target_depth"_a = nb::none(),
            "pred_silhouette"_a = nb::none(), "target_silhouette"_a = nb::none(),
            "opts"_a = barygrad::CompositeLossOptions{});

    cpu.def("mesh_surface_area", [](const FloatArrayC &positions, const Uint32ArrayC &indices)
            {
                const auto mesh = to_mesh_view(positions, indices);
                nb::gil_scoped_release release;
                return unwrap_result(barygrad::cpu::mesh_surface_area(mesh));
            },
            "positions"_a, "indices"_a);

    cpu.def("build_graph_laplacian", [](std::size_t num_vertices, const Uint32ArrayC &indices)
            {
                const std::span<const uint32_t> idx(indices.data(), indices.size());
                nb::gil_scoped_release release;
                return unwrap_result(barygrad::cpu::build_graph_laplacian(num_vertices, idx));
            },
            "num_vertices"_a, "indices"_a);

    cpu.def("multiply_graph_laplacian", [](const barygrad::GraphLaplacianCsr &csr, const FloatArrayC &in_vec3)
            {
                if (in_vec3.ndim() != 2 || in_vec3.shape(1) != 3)
                    throw nb::value_error("in_vec3 must have shape (V, 3)");
                std::vector<float> out(in_vec3.shape(0) * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::multiply_graph_laplacian(
                        csr, std::span<const float>(in_vec3.data(), in_vec3.size()), out));
                }
                return make_numpy_array(std::move(out), {in_vec3.shape(0), std::size_t{3}});
            },
            "csr"_a, "in_vec3"_a);

    nb::class_<barygrad::cpu::LaplacianRegularizer>(cpu, "LaplacianRegularizer")
        .def_static("create", [](const FloatArrayC &positions, const Uint32ArrayC &indices)
                    {
                        const auto mesh = to_mesh_view(positions, indices);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::cpu::LaplacianRegularizer::create(mesh));
                    },
                    "positions"_a, "indices"_a)
        .def_prop_ro("num_vertices", &barygrad::cpu::LaplacianRegularizer::num_vertices)
        .def_prop_ro("initial_surface_area", &barygrad::cpu::LaplacianRegularizer::initial_surface_area)
        .def_prop_ro("csr", &barygrad::cpu::LaplacianRegularizer::csr)
        .def_prop_ro("initial_laplacian", [](const barygrad::cpu::LaplacianRegularizer &self)
                     {
                         const auto s = self.initial_laplacian();
                         std::vector<float> copy(s.begin(), s.end());
                         return make_numpy_array(std::move(copy), {self.num_vertices(), std::size_t{3}});
                     }, nb::rv_policy::move)
        .def("forward_backward", [](const barygrad::cpu::LaplacianRegularizer &self, const FloatArrayC &positions, const barygrad::LaplacianRegularizerOptions &opts)
             {
                 const std::size_t nv = self.num_vertices();
                 std::vector<float> grad(nv * 3, 0.0f);
                 float val = 0.0f;
                 {
                     nb::gil_scoped_release release;
                     val = unwrap_result(self.forward_backward(
                         std::span<const float>(positions.data(), positions.size()), grad, opts));
                 }
                 return std::make_tuple(val, make_numpy_array(std::move(grad), {nv, std::size_t{3}}));
             },
             "positions"_a, "opts"_a = barygrad::LaplacianRegularizerOptions{});

    cpu.def("tri_normals", [](const FloatArrayC &positions, const Uint32ArrayC &indices)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const std::size_t nt = mesh.num_triangles();
                std::vector<float> out(nt * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::tri_normals(mesh, out));
                }
                return make_numpy_array(std::move(out), {nt, std::size_t{3}});
            },
            "positions"_a, "indices"_a);

    cpu.def("tri_normals_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &dL_d_normals)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const std::size_t nv = mesh.num_vertices();
                std::vector<float> grad(nv * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::tri_normals_backward(
                        mesh, std::span<const float>(dL_d_normals.data(), dL_d_normals.size()), grad));
                }
                return make_numpy_array(std::move(grad), {nv, std::size_t{3}});
            },
            "positions"_a, "indices"_a, "dL_d_normals"_a);

    nb::class_<barygrad::cpu::NormalRegularizer>(cpu, "NormalRegularizer")
        .def_static("create", [](const FloatArrayC &positions, const Uint32ArrayC &indices, float init_eps)
                    {
                        const auto mesh = to_mesh_view(positions, indices);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::cpu::NormalRegularizer::create(mesh, init_eps));
                    },
                    "positions"_a, "indices"_a, "init_eps"_a = 1e-12f)
        .def_prop_ro("num_vertices", &barygrad::cpu::NormalRegularizer::num_vertices)
        .def_prop_ro("num_triangles", &barygrad::cpu::NormalRegularizer::num_triangles)
        .def_prop_ro("initial_unit_normals", [](const barygrad::cpu::NormalRegularizer &self)
                     {
                         const auto s = self.initial_unit_normals();
                         std::vector<float> copy(s.begin(), s.end());
                         return make_numpy_array(std::move(copy), {self.num_triangles(), std::size_t{3}});
                     }, nb::rv_policy::move)
        .def_prop_ro("valid_mask", [](const barygrad::cpu::NormalRegularizer &self)
                     {
                         const auto s = self.valid_mask();
                         std::vector<float> copy(s.begin(), s.end());
                         return make_numpy_array(std::move(copy), {self.num_triangles()});
                     }, nb::rv_policy::move)
        .def("forward_backward", [](const barygrad::cpu::NormalRegularizer &self, const FloatArrayC &positions, const barygrad::NormalRegularizerOptions &opts)
             {
                 const std::size_t nv = self.num_vertices();
                 std::vector<float> grad(nv * 3, 0.0f);
                 float val = 0.0f;
                 {
                     nb::gil_scoped_release release;
                     val = unwrap_result(self.forward_backward(
                         std::span<const float>(positions.data(), positions.size()), grad, opts));
                 }
                 return std::make_tuple(val, make_numpy_array(std::move(grad), {nv, std::size_t{3}}));
             },
             "positions"_a, "opts"_a = barygrad::NormalRegularizerOptions{});

    cpu.def("vertex_areas", [](const FloatArrayC &positions, const Uint32ArrayC &indices)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const std::size_t nv = mesh.num_vertices();
                std::vector<float> out(nv, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::vertex_areas(mesh, out));
                }
                return make_numpy_array(std::move(out), {nv});
            },
            "positions"_a, "indices"_a);

    cpu.def("adaptive_vertex_radii", [](const FloatArrayC &positions, const Uint32ArrayC &indices, float scale, float min_radius)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const std::size_t nv = mesh.num_vertices();
                std::vector<float> out(nv, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::adaptive_vertex_radii(mesh, scale, out, min_radius));
                }
                return make_numpy_array(std::move(out), {nv});
            },
            "positions"_a, "indices"_a, "scale"_a = 2.0f, "min_radius"_a = 1e-7f);

    cpu.def("extract_connected_components", [](const FloatArrayC &positions, const Uint32ArrayC &indices)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const std::size_t nv = mesh.num_vertices();
                std::vector<uint32_t> comp_ids(nv, 0u);
                std::size_t nc = 0;
                {
                    nb::gil_scoped_release release;
                    nc = unwrap_result(barygrad::cpu::extract_connected_components(mesh, comp_ids));
                }
                return std::make_tuple(make_numpy_array(std::move(comp_ids), {nv}), nc);
            },
            "positions"_a, "indices"_a);

    cpu.def("extract_connected_components", [](std::size_t num_vertices, const Uint32ArrayC &indices)
            {
                if (indices.ndim() == 2)
                {
                    if (indices.shape(1) != 3)
                        throw nb::value_error("indices must have shape (F, 3) or 1D length 3*F");
                }
                else if (indices.ndim() != 1 || (indices.size() % 3) != 0)
                {
                    throw nb::value_error("indices must have shape (F, 3) or 1D length 3*F");
                }
                const std::span<const uint32_t> idx(indices.data(), indices.size());
                std::vector<uint32_t> comp_ids(num_vertices, 0u);
                std::size_t nc = 0;
                {
                    nb::gil_scoped_release release;
                    auto csr = unwrap_result(barygrad::cpu::build_graph_laplacian(num_vertices, idx));
                    nc = unwrap_result(barygrad::cpu::extract_connected_components(csr, comp_ids));
                }
                return std::make_tuple(make_numpy_array(std::move(comp_ids), {num_vertices}), nc);
            },
            "num_vertices"_a, "indices"_a);

    cpu.def("extract_connected_components", [](const barygrad::GraphLaplacianCsr &csr)
            {
                const std::size_t nv = csr.num_vertices;
                std::vector<uint32_t> comp_ids(nv, 0u);
                std::size_t nc = 0;
                {
                    nb::gil_scoped_release release;
                    nc = unwrap_result(barygrad::cpu::extract_connected_components(csr, comp_ids));
                }
                return std::make_tuple(make_numpy_array(std::move(comp_ids), {nv}), nc);
            },
            "csr"_a);

    nb::class_<barygrad::cpu::ElasticFilter>(cpu, "ElasticFilter")
        .def(nb::init<>())
        .def("invalidate_topology", &barygrad::cpu::ElasticFilter::invalidate_topology)
        .def("stats", &barygrad::cpu::ElasticFilter::stats)
        .def("apply", [](barygrad::cpu::ElasticFilter &self, const FloatArrayC &source_positions, const FloatArrayC &in_rhs, const std::optional<FloatArrayC> &query_positions, const barygrad::ElasticFilterOptions &opts, const std::optional<FloatArrayC> &source_radii, const std::optional<Uint32ArrayC> &component_ids, const std::optional<Uint32ArrayC> &source_component_ids, const std::optional<Uint32ArrayC> &query_component_ids)
             {
                 if (source_positions.ndim() != 2 || source_positions.shape(1) != 3)
                     throw nb::value_error("source_positions must be a contiguous float32 array of shape (N_v, 3)");
                 if (in_rhs.ndim() != 2 || in_rhs.shape(1) != 3)
                     throw nb::value_error("in_rhs must be a contiguous float32 array of shape (N_v, 3)");
                 const auto &qry = query_positions.has_value() ? *query_positions : source_positions;
                 if (qry.ndim() != 2 || qry.shape(1) != 3)
                     throw nb::value_error("query_positions must be a contiguous float32 array of shape (N_w, 3)");
                 const std::size_t nw = qry.shape(0);
                 std::span<const float> rad_span{};
                 if (source_radii.has_value())
                 {
                     if (source_radii->ndim() != 1)
                         throw nb::value_error("source_radii must be a contiguous 1D float32 array");
                     rad_span = std::span<const float>(source_radii->data(), source_radii->size());
                 }
                 std::span<const uint32_t> src_comp_span{};
                 std::span<const uint32_t> qry_comp_span{};
                 resolve_component_spans(component_ids, source_component_ids, query_component_ids, src_comp_span, qry_comp_span);
                 std::vector<float> out(nw * 3, 0.0f);
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.apply(
                         std::span<const float>(source_positions.data(), source_positions.size()),
                         std::span<const float>(qry.data(), qry.size()),
                         std::span<const float>(in_rhs.data(), in_rhs.size()),
                         out, opts, rad_span, src_comp_span, qry_comp_span));
                 }
                 return make_numpy_array(std::move(out), {nw, std::size_t{3}});
             },
             "source_positions"_a, "in_rhs"_a, "query_positions"_a = nb::none(),
             "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
             "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none());

    cpu.def("elastic_filter", [](const FloatArrayC &source_positions, const FloatArrayC &in_rhs, const std::optional<FloatArrayC> &query_positions, const barygrad::ElasticFilterOptions &opts, const std::optional<FloatArrayC> &source_radii, const std::optional<Uint32ArrayC> &component_ids, const std::optional<Uint32ArrayC> &source_component_ids, const std::optional<Uint32ArrayC> &query_component_ids)
            {
                if (source_positions.ndim() != 2 || source_positions.shape(1) != 3)
                    throw nb::value_error("source_positions must be a contiguous float32 array of shape (N_v, 3)");
                if (in_rhs.ndim() != 2 || in_rhs.shape(1) != 3)
                    throw nb::value_error("in_rhs must be a contiguous float32 array of shape (N_v, 3)");
                const auto &qry = query_positions.has_value() ? *query_positions : source_positions;
                if (qry.ndim() != 2 || qry.shape(1) != 3)
                    throw nb::value_error("query_positions must be a contiguous float32 array of shape (N_w, 3)");
                const std::size_t nw = qry.shape(0);
                std::span<const float> rad_span{};
                if (source_radii.has_value())
                {
                    if (source_radii->ndim() != 1)
                        throw nb::value_error("source_radii must be a contiguous 1D float32 array");
                    rad_span = std::span<const float>(source_radii->data(), source_radii->size());
                }
                std::span<const uint32_t> src_comp_span{};
                std::span<const uint32_t> qry_comp_span{};
                resolve_component_spans(component_ids, source_component_ids, query_component_ids, src_comp_span, qry_comp_span);
                std::vector<float> out(nw * 3, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::elastic_filter(
                        std::span<const float>(source_positions.data(), source_positions.size()),
                        std::span<const float>(qry.data(), qry.size()),
                        std::span<const float>(in_rhs.data(), in_rhs.size()),
                        out, opts, rad_span, src_comp_span, qry_comp_span));
                }
                return make_numpy_array(std::move(out), {nw, std::size_t{3}});
            },
            "source_positions"_a, "in_rhs"_a, "query_positions"_a = nb::none(),
            "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
            "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none());

    // ── Direct3D 12 backend submodule (Windows) ──────────────────────────────
#ifdef BARYGRAD_HAS_D3D12
    auto d3d12 = m.def_submodule("d3d12", "Direct3D 12 GPU differentiable rasterization backend");

    nb::class_<barygrad::d3d12::AdapterLuid>(d3d12, "AdapterLuid")
        .def(nb::init<>())
        .def(nb::init<uint32_t, int32_t>(), "low"_a, "high"_a)
        .def_rw("low", &barygrad::d3d12::AdapterLuid::low)
        .def_rw("high", &barygrad::d3d12::AdapterLuid::high)
        .def("__eq__", [](const barygrad::d3d12::AdapterLuid &a, const barygrad::d3d12::AdapterLuid &b)
             { return a == b; });

    nb::class_<barygrad::d3d12::AdapterInfo>(d3d12, "AdapterInfo")
        .def_ro("index", &barygrad::d3d12::AdapterInfo::index)
        .def_ro("name", &barygrad::d3d12::AdapterInfo::name)
        .def_ro("vendor_id", &barygrad::d3d12::AdapterInfo::vendor_id)
        .def_ro("device_id", &barygrad::d3d12::AdapterInfo::device_id)
        .def_ro("luid", &barygrad::d3d12::AdapterInfo::luid)
        .def_ro("dedicated_video_memory_bytes", &barygrad::d3d12::AdapterInfo::dedicated_video_memory_bytes)
        .def_ro("shared_system_memory_bytes", &barygrad::d3d12::AdapterInfo::shared_system_memory_bytes)
        .def_ro("is_software", &barygrad::d3d12::AdapterInfo::is_software)
        .def_ro("supports_shader_model_6_6", &barygrad::d3d12::AdapterInfo::supports_shader_model_6_6)
        .def_ro("supports_wave_ops", &barygrad::d3d12::AdapterInfo::supports_wave_ops)
        .def_ro("supports_int64_shader_ops", &barygrad::d3d12::AdapterInfo::supports_int64_shader_ops)
        .def_ro("supports_atomic_int64_group_shared", &barygrad::d3d12::AdapterInfo::supports_atomic_int64_group_shared)
        .def_ro("supports_barygrad", &barygrad::d3d12::AdapterInfo::supports_barygrad)
        .def_prop_ro("driver_version", [](const barygrad::d3d12::AdapterInfo &info) -> nb::object
                     {
                         if (!info.driver_version.has_value())
                             return nb::none();
                         const auto &v = *info.driver_version;
                         return nb::make_tuple(v[0], v[1], v[2], v[3]);
                     })
        .def("__repr__", [](const barygrad::d3d12::AdapterInfo &info)
             {
                 return "AdapterInfo(index=" + std::to_string(info.index) +
                        ", name='" + info.name +
                        "', sm66=" + (info.supports_shader_model_6_6 ? "True" : "False") +
                        ", supported=" + (info.supports_barygrad ? "True" : "False") + ")";
             });

    nb::enum_<barygrad::d3d12::AdapterPreference>(d3d12, "AdapterPreference")
        .value("HighPerformance", barygrad::d3d12::AdapterPreference::HighPerformance)
        .value("ByIndex", barygrad::d3d12::AdapterPreference::ByIndex)
        .value("ByLuid", barygrad::d3d12::AdapterPreference::ByLuid)
        .value("ForceWarp", barygrad::d3d12::AdapterPreference::ForceWarp);

    nb::enum_<barygrad::d3d12::WarpFallbackPolicy>(d3d12, "WarpFallbackPolicy")
        .value("RespectEnv", barygrad::d3d12::WarpFallbackPolicy::RespectEnv)
        .value("Allow", barygrad::d3d12::WarpFallbackPolicy::Allow)
        .value("Forbid", barygrad::d3d12::WarpFallbackPolicy::Forbid);

    nb::class_<barygrad::d3d12::ContextOptions>(d3d12, "ContextOptions")
        .def(nb::init<>())
        .def_rw("preference", &barygrad::d3d12::ContextOptions::preference)
        .def_rw("adapter_index", &barygrad::d3d12::ContextOptions::adapter_index)
        .def_rw("adapter_luid", &barygrad::d3d12::ContextOptions::adapter_luid)
        .def_rw("warp_fallback", &barygrad::d3d12::ContextOptions::warp_fallback)
        .def_rw("max_iterations_per_submit", &barygrad::d3d12::ContextOptions::max_iterations_per_submit)
        .def_rw("disable_group_shared_int64_atomics", &barygrad::d3d12::ContextOptions::disable_group_shared_int64_atomics);

    d3d12.def("enumerate_adapters", []()
              { return unwrap_result(barygrad::d3d12::enumerate_adapters()); });
    m.def("d3d12_enumerate_adapters", []()
          { return unwrap_result(barygrad::d3d12::enumerate_adapters()); });

    nb::class_<PyD3D12BatchGuard>(d3d12, "_BatchGuard")
        .def("__enter__", &PyD3D12BatchGuard::enter, nb::rv_policy::reference_internal)
        .def("__exit__", &PyD3D12BatchGuard::exit, "exc_type"_a.none(), "exc_val"_a.none(), "exc_tb"_a.none());

    nb::class_<barygrad::d3d12::Context>(d3d12, "Context")
        .def("__init__", [](barygrad::d3d12::Context *self, const barygrad::d3d12::ContextOptions &options)
             {
                 auto res = barygrad::d3d12::Context::create(options);
                 new (self) barygrad::d3d12::Context(unwrap_result(std::move(res)));
             },
             "options"_a = barygrad::d3d12::ContextOptions{})
        .def_static("create", [](const barygrad::d3d12::ContextOptions &options)
                    { return unwrap_result(barygrad::d3d12::Context::create(options)); },
                    "options"_a = barygrad::d3d12::ContextOptions{})
        .def("valid", &barygrad::d3d12::Context::valid)
        .def_prop_ro("adapter_info", &barygrad::d3d12::Context::adapter_info, nb::rv_policy::reference_internal)
        .def_prop_ro("is_warp", &barygrad::d3d12::Context::is_warp)
        .def_prop_ro("uses_group_shared_int64_atomics", &barygrad::d3d12::Context::uses_group_shared_int64_atomics)
        .def("begin_batch", [](barygrad::d3d12::Context &self)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.begin_batch());
             })
        .def("submit_batch", [](barygrad::d3d12::Context &self)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.submit_batch());
             })
        .def("abort_batch", &barygrad::d3d12::Context::abort_batch)
        .def_prop_ro("is_recording_batch", &barygrad::d3d12::Context::is_recording_batch)
        .def("batch", [](barygrad::d3d12::Context &self)
             { return PyD3D12BatchGuard{&self}; }, nb::keep_alive<0, 1>());

    nb::class_<barygrad::d3d12::DeviceBuffer>(d3d12, "DeviceBuffer")
        .def_static("create", [](barygrad::d3d12::Context &ctx, std::size_t size_bytes)
                    {
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::d3d12::DeviceBuffer::create(ctx, size_bytes));
                    },
                    "ctx"_a, "size_bytes"_a)
        .def_static("from_numpy", [](barygrad::d3d12::Context &ctx, nb::ndarray<nb::c_contig, nb::device::cpu> arr)
                    {
                        const std::size_t nbytes = arr.size() * arr.itemsize();
                        const std::span<const std::byte> bytes(
                            reinterpret_cast<const std::byte *>(arr.data()), nbytes);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::d3d12::DeviceBuffer::from_bytes(ctx, bytes));
                    },
                    "ctx"_a, "data"_a)
        .def("upload", [](barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx, nb::ndarray<nb::c_contig, nb::device::cpu> arr)
             {
                 const std::size_t nbytes = arr.size() * arr.itemsize();
                 const std::span<const std::byte> bytes(
                     reinterpret_cast<const std::byte *>(arr.data()), nbytes);
                 nb::gil_scoped_release release;
                 unwrap_result(self.upload_bytes(ctx, bytes));
             },
             "ctx"_a, "data"_a)
        .def("download_f32", [](const barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx)
             {
                 if (self.size_bytes() % sizeof(float) != 0)
                     throw nb::value_error("DeviceBuffer size_bytes is not a multiple of 4 for float32");
                 const std::size_t n = self.size_bytes() / sizeof(float);
                 std::vector<float> out(n);
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.download(ctx, std::span<float>(out)));
                 }
                 return make_numpy_array(std::move(out), {n});
             },
             "ctx"_a)
        .def("download_u32", [](const barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx)
             {
                 if (self.size_bytes() % sizeof(uint32_t) != 0)
                     throw nb::value_error("DeviceBuffer size_bytes is not a multiple of 4 for uint32");
                 const std::size_t n = self.size_bytes() / sizeof(uint32_t);
                 std::vector<uint32_t> out(n);
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.download(ctx, std::span<uint32_t>(out)));
                 }
                 return make_numpy_array(std::move(out), {n});
             },
             "ctx"_a)
        .def("download_bytes", [](const barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx)
             {
                 std::vector<std::byte> out(self.size_bytes());
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.download_bytes(ctx, std::span<std::byte>(out)));
                 }
                 return nb::bytes(reinterpret_cast<const char *>(out.data()), out.size());
             },
             "ctx"_a)
        .def("clear_zero", [](barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.clear_zero(ctx));
             },
             "ctx"_a)
        .def("fill_u32", [](barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx, uint32_t value)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.fill_u32(ctx, value));
             },
             "ctx"_a, "value"_a)
        .def_prop_ro("size_bytes", &barygrad::d3d12::DeviceBuffer::size_bytes)
        .def("valid", &barygrad::d3d12::DeviceBuffer::valid)
        .def("download_geometry", [](const barygrad::d3d12::DeviceBuffer &self, barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
             {
                 const auto res = to_resolution(res_arg);
                 const std::size_t expected_bytes = res.num_pixels() * sizeof(barygrad::GeometryPixel);
                 if (self.size_bytes() < expected_bytes)
                     throw nb::value_error("DeviceBuffer size_bytes too small for GeometryBuffer");
                 barygrad::GeometryBuffer g;
                 g.resize(res, opts.effective_background_depth());
                 g.options = opts;
                 if (viewports_opt.has_value())
                     g.viewports = *viewports_opt;
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.download_bytes(ctx, std::as_writable_bytes(std::span<barygrad::GeometryPixel>(g.pixels))));
                 }
                 return g;
             },
             "ctx"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    nb::class_<PyGpuMeshView>(d3d12, "GpuMeshView")
        .def("__init__", [](PyGpuMeshView *self, const nb::object &positions_obj, const nb::object &indices_obj, std::size_t num_vertices, std::size_t num_triangles)
             {
                 auto &pos = nb::cast<const barygrad::d3d12::DeviceBuffer &>(positions_obj);
                 auto &idx = nb::cast<const barygrad::d3d12::DeviceBuffer &>(indices_obj);
                 new (self) PyGpuMeshView{positions_obj, indices_obj, &pos, &idx, num_vertices, num_triangles};
             },
             "positions"_a, "indices"_a, "num_vertices"_a, "num_triangles"_a)
        .def_ro("num_vertices", &PyGpuMeshView::num_vertices)
        .def_ro("num_triangles", &PyGpuMeshView::num_triangles);

    nb::class_<PyGpuRasterizeBackwardInput>(d3d12, "GpuRasterizeBackwardInput")
        .def("__init__", [](PyGpuRasterizeBackwardInput *self, const nb::object &uv_obj, const nb::object &depth_obj, const nb::object &clip_w_obj)
             {
                 const barygrad::d3d12::DeviceBuffer *p_uv = uv_obj.is_none() ? nullptr : &nb::cast<const barygrad::d3d12::DeviceBuffer &>(uv_obj);
                 const barygrad::d3d12::DeviceBuffer *p_depth = depth_obj.is_none() ? nullptr : &nb::cast<const barygrad::d3d12::DeviceBuffer &>(depth_obj);
                 const barygrad::d3d12::DeviceBuffer *p_w = clip_w_obj.is_none() ? nullptr : &nb::cast<const barygrad::d3d12::DeviceBuffer &>(clip_w_obj);
                 new (self) PyGpuRasterizeBackwardInput{uv_obj, depth_obj, clip_w_obj, p_uv, p_depth, p_w};
             },
             "dL_d_uv"_a = nb::none(), "dL_d_depth"_a = nb::none(), "dL_d_clip_w"_a = nb::none());

    nb::class_<barygrad::d3d12::PassTiming>(d3d12, "PassTiming")
        .def_ro("name", &barygrad::d3d12::PassTiming::name)
        .def_ro("gpu_ms", &barygrad::d3d12::PassTiming::gpu_ms)
        .def_ro("total_gpu_ms", &barygrad::d3d12::PassTiming::total_gpu_ms)
        .def_ro("min_gpu_ms", &barygrad::d3d12::PassTiming::min_gpu_ms)
        .def_ro("max_gpu_ms", &barygrad::d3d12::PassTiming::max_gpu_ms)
        .def("__repr__", [](const barygrad::d3d12::PassTiming &t)
             { return "PassTiming(name='" + t.name + "', gpu_ms=" + std::to_string(t.gpu_ms) + ")"; });

    nb::class_<barygrad::d3d12::LossBreakdown>(d3d12, "LossBreakdown")
        .def(nb::init<>())
        .def_ro("total", &barygrad::d3d12::LossBreakdown::total)
        .def_ro("image", &barygrad::d3d12::LossBreakdown::image)
        .def_ro("depth", &barygrad::d3d12::LossBreakdown::depth)
        .def_ro("silhouette", &barygrad::d3d12::LossBreakdown::silhouette)
        .def_ro("laplacian", &barygrad::d3d12::LossBreakdown::laplacian)
        .def_ro("normal", &barygrad::d3d12::LossBreakdown::normal);

    nb::class_<barygrad::d3d12::IterationSnapshot>(d3d12, "IterationSnapshot")
        .def_ro("iteration", &barygrad::d3d12::IterationSnapshot::iteration)
        .def_ro("loss", &barygrad::d3d12::IterationSnapshot::loss)
        .def_ro("resolution", &barygrad::d3d12::IterationSnapshot::resolution)
        .def_ro("attr_channels", &barygrad::d3d12::IterationSnapshot::attr_channels)
        .def_ro("num_vertices", &barygrad::d3d12::IterationSnapshot::num_vertices)
        .def_prop_ro("positions", [](const barygrad::d3d12::IterationSnapshot &s) -> nb::object
                     {
                         if (s.positions.empty())
                             return nb::none();
                         std::vector<float> copy(s.positions.begin(), s.positions.end());
                         return nb::cast(make_numpy_array(std::move(copy), {s.num_vertices, std::size_t{3}}));
                     }, nb::rv_policy::move)
        .def_prop_ro("depth", [](const barygrad::d3d12::IterationSnapshot &s) -> nb::object
                     {
                         if (s.depth.empty())
                             return nb::none();
                         std::vector<float> copy(s.depth.begin(), s.depth.end());
                         return nb::cast(make_numpy_array(std::move(copy), {static_cast<std::size_t>(s.resolution.height), static_cast<std::size_t>(s.resolution.width)}));
                     }, nb::rv_policy::move)
        .def_ro("num_depth_layers", &barygrad::d3d12::IterationSnapshot::num_depth_layers)
        .def_prop_ro("depth_layers", [](const barygrad::d3d12::IterationSnapshot &s) -> nb::object
                     {
                         if (s.depth_layers.empty())
                             return nb::none();
                         std::vector<float> copy(s.depth_layers.begin(), s.depth_layers.end());
                         return nb::cast(make_numpy_array(std::move(copy), {static_cast<std::size_t>(s.num_depth_layers), static_cast<std::size_t>(s.resolution.height), static_cast<std::size_t>(s.resolution.width)}));
                     }, nb::rv_policy::move)
        .def_prop_ro("image", [](const barygrad::d3d12::IterationSnapshot &s) -> nb::object
                     {
                         if (s.image.empty())
                             return nb::none();
                         std::vector<float> copy(s.image.begin(), s.image.end());
                         return nb::cast(make_numpy_array(std::move(copy), {static_cast<std::size_t>(s.resolution.height), static_cast<std::size_t>(s.resolution.width), static_cast<std::size_t>(s.attr_channels)}));
                     }, nb::rv_policy::move)
        .def_prop_ro("silhouette", [](const barygrad::d3d12::IterationSnapshot &s) -> nb::object
                     {
                         if (s.silhouette.empty())
                             return nb::none();
                         std::vector<float> copy(s.silhouette.begin(), s.silhouette.end());
                         return nb::cast(make_numpy_array(std::move(copy), {static_cast<std::size_t>(s.resolution.height), static_cast<std::size_t>(s.resolution.width)}));
                     }, nb::rv_policy::move);

    nb::class_<barygrad::d3d12::RunOptions>(d3d12, "RunOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::d3d12::RunOptions *self,
                            float learning_rate,
                            bool record_loss_history,
                            bool record_loss_breakdown,
                            bool measure_stage_timings,
                            int snapshot_interval,
                            bool snapshot_include_last,
                            std::vector<int> snapshot_iterations,
                            bool capture_positions,
                            bool capture_depth,
                            bool capture_image,
                            bool capture_silhouette)
             { new (self) barygrad::d3d12::RunOptions{
                   learning_rate, record_loss_history, record_loss_breakdown, measure_stage_timings,
                   snapshot_interval, snapshot_include_last, std::move(snapshot_iterations),
                   capture_positions, capture_depth, capture_image, capture_silhouette}; },
             "learning_rate"_a = -1.0f,
             "record_loss_history"_a = false,
             "record_loss_breakdown"_a = false,
             "measure_stage_timings"_a = false,
             "snapshot_interval"_a = 0,
             "snapshot_include_last"_a = false,
             "snapshot_iterations"_a = std::vector<int>{},
             "capture_positions"_a = false,
             "capture_depth"_a = false,
             "capture_image"_a = false,
             "capture_silhouette"_a = false)
        .def_rw("learning_rate", &barygrad::d3d12::RunOptions::learning_rate)
        .def_rw("record_loss_history", &barygrad::d3d12::RunOptions::record_loss_history)
        .def_rw("record_loss_breakdown", &barygrad::d3d12::RunOptions::record_loss_breakdown)
        .def_rw("measure_stage_timings", &barygrad::d3d12::RunOptions::measure_stage_timings)
        .def_rw("snapshot_interval", &barygrad::d3d12::RunOptions::snapshot_interval)
        .def_rw("snapshot_include_last", &barygrad::d3d12::RunOptions::snapshot_include_last)
        .def_rw("snapshot_iterations", &barygrad::d3d12::RunOptions::snapshot_iterations)
        .def_rw("capture_positions", &barygrad::d3d12::RunOptions::capture_positions)
        .def_rw("capture_depth", &barygrad::d3d12::RunOptions::capture_depth)
        .def_rw("capture_image", &barygrad::d3d12::RunOptions::capture_image)
        .def_rw("capture_silhouette", &barygrad::d3d12::RunOptions::capture_silhouette);

    nb::class_<barygrad::d3d12::RunResult>(d3d12, "RunResult")
        .def_ro("final_loss", &barygrad::d3d12::RunResult::final_loss)
        .def_ro("iterations_completed", &barygrad::d3d12::RunResult::iterations_completed)
        .def_ro("total_gpu_ms", &barygrad::d3d12::RunResult::total_gpu_ms)
        .def_prop_ro("loss_history", [](const barygrad::d3d12::RunResult &r)
                     {
                         std::vector<float> copy(r.loss_history.begin(), r.loss_history.end());
                         const std::size_t n = copy.size();
                         return make_numpy_array(std::move(copy), {n});
                     }, nb::rv_policy::move)
        .def_ro("loss_breakdown_history", &barygrad::d3d12::RunResult::loss_breakdown_history)
        .def_ro("snapshots", &barygrad::d3d12::RunResult::snapshots)
        .def_ro("stage_timings", &barygrad::d3d12::RunResult::stage_timings);

    nb::class_<barygrad::d3d12::OptimizerPipelineConfig>(d3d12, "OptimizerPipelineConfig")
        .def(nb::init<>())
        .def_rw("enable_render_loss", &barygrad::d3d12::OptimizerPipelineConfig::enable_render_loss)
        .def_rw("enable_regularizers", &barygrad::d3d12::OptimizerPipelineConfig::enable_regularizers)
        .def_rw("enable_gradient_filter", &barygrad::d3d12::OptimizerPipelineConfig::enable_gradient_filter)
        .def_rw("enable_parameter_update", &barygrad::d3d12::OptimizerPipelineConfig::enable_parameter_update)
        .def_rw("antialias_mode", &barygrad::d3d12::OptimizerPipelineConfig::antialias_mode)
        .def_rw("loss", &barygrad::d3d12::OptimizerPipelineConfig::loss)
        .def_rw("laplacian", &barygrad::d3d12::OptimizerPipelineConfig::laplacian)
        .def_rw("normal", &barygrad::d3d12::OptimizerPipelineConfig::normal)
        .def_rw("elastic_filter", &barygrad::d3d12::OptimizerPipelineConfig::elastic_filter)
        .def_rw("over_compositing", &barygrad::d3d12::OptimizerPipelineConfig::over_compositing)
        .def_rw("optimizer_kind", &barygrad::d3d12::OptimizerPipelineConfig::optimizer_kind)
        .def_rw("adam", &barygrad::d3d12::OptimizerPipelineConfig::adam)
        .def_rw("uniform_adam", &barygrad::d3d12::OptimizerPipelineConfig::uniform_adam)
        .def_rw("update_substeps", &barygrad::d3d12::OptimizerPipelineConfig::update_substeps);

    nb::enum_<barygrad::d3d12::GpuStageSlot>(d3d12, "GpuStageSlot")
        .value("POST_BACKWARD", barygrad::d3d12::GpuStageSlot::PostBackward)
        .value("GRADIENT_FILTER", barygrad::d3d12::GpuStageSlot::GradientFilter)
        .value("PARAMETER_UPDATE", barygrad::d3d12::GpuStageSlot::ParameterUpdate);

    nb::class_<barygrad::d3d12::OptimizerGpuBuffers>(d3d12, "OptimizerGpuBuffers")
        .def_prop_ro("positions", [](barygrad::d3d12::OptimizerGpuBuffers &b) { return b.positions; }, nb::rv_policy::reference)
        .def_prop_ro("indices", [](const barygrad::d3d12::OptimizerGpuBuffers &b) { return b.indices; }, nb::rv_policy::reference)
        .def_prop_ro("vertex_attributes", [](barygrad::d3d12::OptimizerGpuBuffers &b) { return b.vertex_attributes; }, nb::rv_policy::reference)
        .def_prop_ro("position_gradients", [](barygrad::d3d12::OptimizerGpuBuffers &b) { return b.position_gradients; }, nb::rv_policy::reference)
        .def_prop_ro("geometry", [](const barygrad::d3d12::OptimizerGpuBuffers &b) { return b.geometry; }, nb::rv_policy::reference)
        .def_prop_ro("image", [](const barygrad::d3d12::OptimizerGpuBuffers &b) { return b.image; }, nb::rv_policy::reference)
        .def_prop_ro("silhouette", [](const barygrad::d3d12::OptimizerGpuBuffers &b) { return b.silhouette; }, nb::rv_policy::reference)
        .def_prop_ro("loss_accumulator", [](barygrad::d3d12::OptimizerGpuBuffers &b) { return b.loss_accumulator; }, nb::rv_policy::reference)
        .def_ro("resolution", &barygrad::d3d12::OptimizerGpuBuffers::resolution)
        .def_ro("attr_channels", &barygrad::d3d12::OptimizerGpuBuffers::attr_channels)
        .def_ro("num_vertices", &barygrad::d3d12::OptimizerGpuBuffers::num_vertices)
        .def_ro("num_triangles", &barygrad::d3d12::OptimizerGpuBuffers::num_triangles)
        .def_ro("substep", &barygrad::d3d12::OptimizerGpuBuffers::substep)
        .def_ro("num_substeps", &barygrad::d3d12::OptimizerGpuBuffers::num_substeps);

    nb::class_<PyD3D12Optimizer>(d3d12, "Optimizer")
        .def("__init__", [](PyD3D12Optimizer *self, barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int attr_channels)
             { new (self) PyD3D12Optimizer(PyD3D12Optimizer::create(ctx, res_arg, attr_channels)); },
             nb::keep_alive<1, 2>(),
             "ctx"_a, "resolution"_a, "attr_channels"_a = 3)
        .def("set_pipeline_config", &PyD3D12Optimizer::set_pipeline_config, "config"_a)
        .def("pipeline_config", &PyD3D12Optimizer::pipeline_config)
        .def("set_update_substeps", &PyD3D12Optimizer::set_update_substeps, "substeps"_a)
        .def("update_substeps", &PyD3D12Optimizer::update_substeps)
        .def("set_gpu_stage_callback", &PyD3D12Optimizer::set_gpu_stage_callback, "slot"_a, "callback"_a = nb::none())
        .def("clear_gpu_stage_callback", &PyD3D12Optimizer::clear_gpu_stage_callback, "slot"_a)
        .def("clear_all_gpu_stage_callbacks", &PyD3D12Optimizer::clear_all_gpu_stage_callbacks)
        .def("set_adam_options", &PyD3D12Optimizer::set_adam_options, "opts"_a)
        .def("set_antialias_mode", &PyD3D12Optimizer::set_antialias_mode, "mode"_a)
        .def("set_loss_options", &PyD3D12Optimizer::set_loss_options, "opts"_a)
        .def("set_target_silhouette", &PyD3D12Optimizer::set_target_silhouette,
             "target_silhouette"_a, "silhouette_weight"_a = 1.0f, "kind"_a = barygrad::LossKind::L1)
        .def("set_laplacian_options", &PyD3D12Optimizer::set_laplacian_options, "opts"_a)
        .def("set_normal_options", &PyD3D12Optimizer::set_normal_options, "opts"_a)
        .def("set_optimizer_kind", &PyD3D12Optimizer::set_optimizer_kind, "kind"_a)
        .def("set_uniform_adam_options", &PyD3D12Optimizer::set_uniform_adam_options, "opts"_a)
        .def("set_learning_rate", &PyD3D12Optimizer::set_learning_rate, "lr"_a)
        .def("read_step_count", &PyD3D12Optimizer::read_step_count)
        .def("read_skipped_steps", &PyD3D12Optimizer::read_skipped_steps)
        .def("set_elastic_filter_options", &PyD3D12Optimizer::set_elastic_filter_options, "opts"_a)
        .def("set_elastic_filter_radii", &PyD3D12Optimizer::set_elastic_filter_radii, "vertex_radii"_a = nb::none())
        .def("set_elastic_filter_components", &PyD3D12Optimizer::set_elastic_filter_components, "component_ids"_a = nb::none())
        .def("reset_state", &PyD3D12Optimizer::reset_state)
        .def("set_scene", &PyD3D12Optimizer::set_scene,
             "positions"_a, "indices"_a, "vtx_attr"_a, "mvp"_a,
             "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none())
        .def("set_cameras", &PyD3D12Optimizer::set_cameras, "mvp"_a, "viewports"_a = nb::none())
        .def("write_positions", &PyD3D12Optimizer::write_positions, "positions"_a)
        .def("copy_positions_from_gpu", &PyD3D12Optimizer::copy_positions_from_gpu, "src_positions"_a)
        .def("set_target_image", &PyD3D12Optimizer::set_target_image, "target_image"_a)
        .def("set_target_depth", &PyD3D12Optimizer::set_target_depth, "target_depth"_a, "depth_weight"_a = 1.0f)
        .def("set_target_depth_layers", &PyD3D12Optimizer::set_target_depth_layers,
             "target_depths"_a, "layer_weights"_a = nb::none())
        .def("target_depth_layer_count", &PyD3D12Optimizer::target_depth_layer_count)
        .def("set_over_compositing_options", &PyD3D12Optimizer::set_over_compositing_options, "opts"_a)
        .def("over_compositing_options", &PyD3D12Optimizer::over_compositing_options)
        .def("gpu_buffers", &PyD3D12Optimizer::gpu_buffers, nb::rv_policy::reference_internal)
        .def("positions_buffer", &PyD3D12Optimizer::positions_buffer, nb::rv_policy::reference_internal)
        .def("indices_buffer", &PyD3D12Optimizer::indices_buffer, nb::rv_policy::reference_internal)
        .def("attributes_buffer", &PyD3D12Optimizer::attributes_buffer, nb::rv_policy::reference_internal)
        .def("gradients_buffer", &PyD3D12Optimizer::gradients_buffer, nb::rv_policy::reference_internal)
        .def("geometry_buffer", &PyD3D12Optimizer::geometry_buffer, nb::rv_policy::reference_internal)
        .def("image_buffer", &PyD3D12Optimizer::image_buffer, nb::rv_policy::reference_internal)
        .def("silhouette_buffer", &PyD3D12Optimizer::silhouette_buffer, nb::rv_policy::reference_internal)
        .def("run", &PyD3D12Optimizer::run, "num_iterations"_a, "learning_rate"_a = -1.0f)
        .def("run_with_options", &PyD3D12Optimizer::run_with_options,
             "num_iterations"_a, "options"_a = barygrad::d3d12::RunOptions{}, "on_progress"_a = nb::none())
        .def("profile", &PyD3D12Optimizer::profile, "num_iterations"_a = 10, "learning_rate"_a = -1.0f)
        .def("read_positions", &PyD3D12Optimizer::read_positions)
        .def("read_depth", &PyD3D12Optimizer::read_depth)
        .def("read_depth_layers", &PyD3D12Optimizer::read_depth_layers, "num_layers"_a)
        .def("read_image", &PyD3D12Optimizer::read_image)
        .def("read_silhouette", &PyD3D12Optimizer::read_silhouette);

    d3d12.def("rasterize", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  barygrad::GeometryBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize(ctx, mesh, mvps, vps, res, out, opts));
                  }
                  return out;
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a,
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("rasterize_layers", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, std::size_t num_layers, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  std::vector<barygrad::GeometryBuffer> layers(num_layers);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize_layers(ctx, mesh, mvps, vps, res, num_layers, layers, opts));
                  }
                  return layers;
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "num_layers"_a,
              "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    d3d12.def("interpolate", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, float background_value, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  const auto attr = to_vtx_attr_view(vtx_attr);
                  barygrad::ImageBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::interpolate(ctx, mesh, mvps, vps, geom, attr, out, background_value));
                  }
                  return image_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a,
              "background_value"_a = 0.0f, "viewports"_a = nb::none());

    d3d12.def("texture", [](barygrad::d3d12::Context &ctx, const FloatArrayC &tex_arr, const FloatArrayC &uv_img_arr, const barygrad::GeometryBuffer &geom, const barygrad::TextureOptions &opts)
              {
                  const auto tex = to_texture_view(tex_arr);
                  const auto uv_img = to_image_buffer(uv_img_arr, "uv_image");
                  barygrad::ImageBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::texture(ctx, tex, uv_img, geom, out, opts));
                  }
                  return image_to_numpy(std::move(out));
              },
              "ctx"_a, "tex"_a, "uv_image"_a, "geom"_a, "opts"_a = barygrad::TextureOptions{});

    d3d12.def("antialias", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, barygrad::AntialiasMode mode, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  const auto img = to_image_buffer(img_arr, "image");
                  barygrad::ImageBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::antialias(ctx, mesh, mvps, vps, geom, img, out, mode));
                  }
                  return image_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a,
              "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "viewports"_a = nb::none());

    d3d12.def("rasterize_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const std::optional<FloatArrayC> &dL_d_uv, const std::optional<FloatArrayC> &dL_d_depth, const std::optional<FloatArrayC> &dL_d_clip_w, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  barygrad::RasterizeBackwardInput grad_in{};
                  if (dL_d_uv.has_value())
                      grad_in.dL_d_uv = std::span<const float>(dL_d_uv->data(), dL_d_uv->size());
                  if (dL_d_depth.has_value())
                      grad_in.dL_d_depth = std::span<const float>(dL_d_depth->data(), dL_d_depth->size());
                  if (dL_d_clip_w.has_value())
                      grad_in.dL_d_clip_w = std::span<const float>(dL_d_clip_w->data(), dL_d_clip_w->size());
                  std::vector<float> dL_d_pos(mesh.num_vertices() * 3, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize_backward(ctx, mesh, mvps, vps, geom, grad_in, dL_d_pos));
                  }
                  return make_numpy_array(std::move(dL_d_pos), {mesh.num_vertices(), std::size_t{3}});
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a,
              "dL_d_uv"_a = nb::none(), "dL_d_depth"_a = nb::none(), "dL_d_clip_w"_a = nb::none(), "viewports"_a = nb::none());

    d3d12.def("interpolate_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  const auto attr = to_vtx_attr_view(vtx_attr);
                  const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                  const std::size_t V = mesh.num_vertices();
                  const auto C = static_cast<std::size_t>(attr.num_channels);
                  const auto h = static_cast<std::size_t>(geom.resolution.height);
                  const auto w = static_cast<std::size_t>(geom.resolution.width);
                  const std::size_t N = mvps.size();

                  std::vector<float> g_attr(V * C, 0.0f);
                  std::vector<float> g_uv(h * w * 2, 0.0f);
                  std::vector<float> g_clip_w(N * V, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::interpolate_backward(
                          ctx, mesh, mvps, vps, geom, attr, d_img,
                          barygrad::VertexAttrGradView{g_attr, attr.num_channels},
                          g_uv, g_clip_w));
                  }
                  auto clip_w_arr = is_single
                                        ? make_numpy_array(std::move(g_clip_w), {V})
                                        : make_numpy_array(std::move(g_clip_w), {N, V});
                  return std::make_tuple(
                      make_numpy_array(std::move(g_attr), {V, C}),
                      make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}),
                      std::move(clip_w_arr));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a, "viewports"_a = nb::none());

    d3d12.def("interpolate_rasterize_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image, const std::optional<FloatArrayC> &dL_d_depth, bool return_attr_grad, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  const auto attr = to_vtx_attr_view(vtx_attr);
                  const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());
                  std::span<const float> d_dep{};
                  if (dL_d_depth.has_value())
                      d_dep = std::span<const float>(dL_d_depth->data(), dL_d_depth->size());

                  const std::size_t V = mesh.num_vertices();
                  const auto C = static_cast<std::size_t>(attr.num_channels);
                  std::vector<float> g_pos(V * 3, 0.0f);
                  std::vector<float> g_attr;
                  barygrad::VertexAttrGradView attr_grad{};
                  if (return_attr_grad)
                  {
                      g_attr.assign(V * C, 0.0f);
                      attr_grad = barygrad::VertexAttrGradView{g_attr, attr.num_channels};
                  }
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::interpolate_rasterize_backward(
                          ctx, mesh, mvps, vps, geom, attr, d_img, g_pos, attr_grad, d_dep));
                  }
                  nb::object pos_obj = nb::cast(make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
                  if (!return_attr_grad)
                      return pos_obj;
                  nb::object attr_obj = nb::cast(make_numpy_array(std::move(g_attr), {V, C}));
                  return nb::object(nb::make_tuple(std::move(pos_obj), std::move(attr_obj)));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a,
              "dL_d_depth"_a = nb::none(), "return_attr_grad"_a = false, "viewports"_a = nb::none());

    d3d12.def("texture_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &tex_arr, const FloatArrayC &uv_img_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &dL_d_image, const barygrad::TextureOptions &opts)
              {
                  const auto tex = to_texture_view(tex_arr);
                  const auto uv_img = to_image_buffer(uv_img_arr, "uv_image");
                  const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                  const auto th = static_cast<std::size_t>(tex.resolution.height);
                  const auto tw = static_cast<std::size_t>(tex.resolution.width);
                  const auto tc = static_cast<std::size_t>(tex.num_channels);
                  const auto h = static_cast<std::size_t>(geom.resolution.height);
                  const auto w = static_cast<std::size_t>(geom.resolution.width);

                  std::vector<float> g_tex(th * tw * tc, 0.0f);
                  std::vector<float> g_uv(h * w * 2, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::texture_backward(
                          ctx, tex, uv_img, geom, d_img,
                          barygrad::TextureGradView{g_tex, tex.resolution, tex.num_channels},
                          g_uv, opts));
                  }
                  return std::make_tuple(
                      make_numpy_array(std::move(g_tex), {th, tw, tc}),
                      make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}));
              },
              "ctx"_a, "tex"_a, "uv_image"_a, "geom"_a, "dL_d_image"_a, "opts"_a = barygrad::TextureOptions{});

    d3d12.def("antialias_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, const FloatArrayC &dL_d_aa, barygrad::AntialiasMode mode, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, geom.resolution, &geom);
                  const auto img = to_image_buffer(img_arr, "image");
                  const std::span<const float> d_aa(dL_d_aa.data(), dL_d_aa.size());

                  const auto h = static_cast<std::size_t>(img.resolution.height);
                  const auto w = static_cast<std::size_t>(img.resolution.width);
                  const auto c = static_cast<std::size_t>(img.num_channels);
                  const std::size_t V = mesh.num_vertices();

                  std::vector<float> g_img(h * w * c, 0.0f);
                  std::vector<float> g_pos(V * 3, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::antialias_backward(ctx, mesh, mvps, vps, geom, img, d_aa, g_img, g_pos, mode));
                  }
                  return std::make_tuple(
                      make_numpy_array(std::move(g_img), {h, w, c}),
                      make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a, "dL_d_aa"_a,
              "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "viewports"_a = nb::none());

    d3d12.def("pix2tri", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  barygrad::ScalarBuffer<uint32_t> out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::pix2tri(ctx, mesh, mvps, vps, res, out, opts));
                  }
                  return scalar_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a,
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("rasterize_layers", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, std::size_t num_layers, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  std::vector<barygrad::GeometryBuffer> layers(num_layers);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize_layers(ctx, mesh, mvps, vps, res, num_layers, layers, opts));
                  }
                  return layers;
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "num_layers"_a,
              "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    d3d12.def("pix2depth", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  barygrad::ScalarBuffer<float> out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::pix2depth(ctx, mesh, mvps, vps, res, out, opts));
                  }
                  return scalar_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a,
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("rasterize_layers", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, std::size_t num_layers, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  std::vector<barygrad::GeometryBuffer> layers(num_layers);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize_layers(ctx, mesh, mvps, vps, res, num_layers, layers, opts));
                  }
                  return layers;
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "num_layers"_a,
              "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    d3d12.def("extract_silhouette", [](const barygrad::GeometryBuffer &geom, float foreground_value, float background_value)
              {
                  barygrad::ImageBuffer out;
                  unwrap_result(barygrad::d3d12::extract_silhouette(geom, out, foreground_value, background_value));
                  const auto h = static_cast<std::size_t>(out.resolution.height);
                  const auto w = static_cast<std::size_t>(out.resolution.width);
                  return make_numpy_array(std::move(out.data), {h, w});
              },
              "geom"_a, "foreground_value"_a = 1.0f, "background_value"_a = 0.0f);

    // GPU-resident batch-aware ops
    d3d12.def("rasterize_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_geom, barygrad::d3d12::DeviceBuffer *scratch_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::rasterize_gpu(ctx, m, mvps, vps, res, out_geom, scratch_depth_id, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_geom"_a,
              "scratch_depth_id"_a = nb::none(), "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("rasterize_depth_id_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt, const barygrad::d3d12::DeviceBuffer *prev_depth_id)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::rasterize_depth_id_gpu(ctx, m, mvps, vps, res, out_depth_id, opts, prev_depth_id));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_depth_id"_a,
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none(), "prev_depth_id"_a = nb::none());

    d3d12.def("rasterize_peel_layer_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_geom, barygrad::d3d12::DeviceBuffer &out_depth_id, const barygrad::d3d12::DeviceBuffer *prev_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::rasterize_peel_layer_gpu(ctx, m, mvps, vps, res, out_geom, out_depth_id, prev_depth_id, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_geom"_a, "out_depth_id"_a,
              "prev_depth_id"_a = nb::none(), "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    d3d12.def("rasterize_layers_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, nb::sequence out_layers_seq, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  std::vector<barygrad::d3d12::DeviceBuffer *> ptrs;
                  for (nb::handle item : out_layers_seq)
                      ptrs.push_back(&nb::cast<barygrad::d3d12::DeviceBuffer &>(item));
                  const std::size_t num_layers = ptrs.size();
                  if (num_layers == 0)
                      throw nb::value_error("out_layers must contain at least one DeviceBuffer");
                  std::vector<barygrad::d3d12::DeviceBuffer> temp_layers;
                  temp_layers.reserve(num_layers);
                  for (auto *p : ptrs)
                      temp_layers.push_back(std::move(*p));
                  auto restore = [&]() noexcept
                  {
                      for (std::size_t k = 0; k < num_layers; ++k)
                          *ptrs[k] = std::move(temp_layers[k]);
                  };
                  try
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize_layers_gpu(ctx, m, mvps, vps, res, num_layers, temp_layers, opts));
                  }
                  catch (...)
                  {
                      restore();
                      throw;
                  }
                  restore();
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_layers"_a,
              "opts"_a = barygrad::make_peel_rasterize_options(), "viewports"_a = nb::none());

    d3d12.def("interpolate_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &vtx_attr, int num_channels, barygrad::d3d12::DeviceBuffer &out_image, float background_value, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::interpolate_gpu(ctx, m, mvps, vps, res, geom, vtx_attr, num_channels, out_image, background_value, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "vtx_attr"_a, "num_channels"_a, "out_image"_a,
              "background_value"_a = 0.0f, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("texture_gpu", [](barygrad::d3d12::Context &ctx, const barygrad::d3d12::DeviceBuffer &tex, const ResolutionArg &tex_res_arg, int num_channels, const barygrad::d3d12::DeviceBuffer &uv_image, const ResolutionArg &img_res_arg, const barygrad::d3d12::DeviceBuffer &geom, barygrad::d3d12::DeviceBuffer &out_image, const barygrad::TextureOptions &opts)
              {
                  const auto tex_res = to_resolution(tex_res_arg);
                  const auto img_res = to_resolution(img_res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::texture_gpu(ctx, tex, tex_res, num_channels, uv_image, img_res, geom, out_image, opts));
              },
              "ctx"_a, "tex"_a, "tex_resolution"_a, "num_channels"_a, "uv_image"_a, "img_resolution"_a, "geom"_a, "out_image"_a, "opts"_a = barygrad::TextureOptions{});

    d3d12.def("antialias_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &image, int num_channels, barygrad::d3d12::DeviceBuffer &out_aa, barygrad::AntialiasMode mode, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::antialias_gpu(ctx, m, mvps, vps, res, geom, image, num_channels, out_aa, mode, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "image"_a, "num_channels"_a, "out_aa"_a,
              "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("loss_mse_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int num_channels, const barygrad::d3d12::DeviceBuffer &pred_image, const barygrad::d3d12::DeviceBuffer &target_image, barygrad::d3d12::DeviceBuffer &out_dL_d_image, const barygrad::d3d12::DeviceBuffer *geom, const barygrad::d3d12::DeviceBuffer *target_depth, float depth_weight, barygrad::d3d12::DeviceBuffer *out_dL_d_depth, barygrad::d3d12::DeviceBuffer *out_loss_scalar)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::loss_mse_gpu(
                      ctx, res, num_channels, pred_image, target_image, out_dL_d_image,
                      geom, target_depth, depth_weight, out_dL_d_depth, out_loss_scalar));
              },
              "ctx"_a, "resolution"_a, "num_channels"_a, "pred_image"_a, "target_image"_a, "out_dL_d_image"_a,
              "geom"_a = nb::none(), "target_depth"_a = nb::none(), "depth_weight"_a = 0.0f,
              "out_dL_d_depth"_a = nb::none(), "out_loss_scalar"_a = nb::none());

    d3d12.def("rasterize_backward_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const PyGpuRasterizeBackwardInput &grad_in, barygrad::d3d12::DeviceBuffer &dL_d_positions, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  const auto gin = grad_in.to_cpp();
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::rasterize_backward_gpu(ctx, m, mvps, vps, res, geom, gin, dL_d_positions, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "grad_in"_a, "dL_d_positions"_a,
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("interpolate_backward_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &vtx_attr, int num_channels, const barygrad::d3d12::DeviceBuffer &dL_d_image, barygrad::d3d12::DeviceBuffer *dL_d_vtx_attr, barygrad::d3d12::DeviceBuffer &dL_d_uv, barygrad::d3d12::DeviceBuffer *dL_d_clip_w, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::interpolate_backward_gpu(
                      ctx, m, mvps, vps, res, geom, vtx_attr, num_channels, dL_d_image,
                      dL_d_vtx_attr, dL_d_uv, dL_d_clip_w, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "vtx_attr"_a, "num_channels"_a, "dL_d_image"_a,
              "dL_d_vtx_attr"_a.none(), "dL_d_uv"_a, "dL_d_clip_w"_a = nb::none(),
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("interpolate_rasterize_backward_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &vtx_attr, int num_channels, const barygrad::d3d12::DeviceBuffer &dL_d_image, barygrad::d3d12::DeviceBuffer *dL_d_positions, barygrad::d3d12::DeviceBuffer *dL_d_vtx_attr, const barygrad::d3d12::DeviceBuffer *dL_d_depth, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::interpolate_rasterize_backward_gpu(
                      ctx, m, mvps, vps, res, geom, vtx_attr, num_channels, dL_d_image,
                      dL_d_positions, dL_d_vtx_attr, dL_d_depth, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "vtx_attr"_a, "num_channels"_a, "dL_d_image"_a,
              "dL_d_positions"_a.none(), "dL_d_vtx_attr"_a = nb::none(), "dL_d_depth"_a = nb::none(),
              "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("texture_backward_gpu", [](barygrad::d3d12::Context &ctx, const barygrad::d3d12::DeviceBuffer &tex, const ResolutionArg &tex_res_arg, int num_channels, const barygrad::d3d12::DeviceBuffer &uv_image, const ResolutionArg &img_res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &dL_d_image, barygrad::d3d12::DeviceBuffer *dL_d_tex, barygrad::d3d12::DeviceBuffer *dL_d_uv_image, const barygrad::TextureOptions &opts)
              {
                  const auto tex_res = to_resolution(tex_res_arg);
                  const auto img_res = to_resolution(img_res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::texture_backward_gpu(
                      ctx, tex, tex_res, num_channels, uv_image, img_res, geom, dL_d_image,
                      dL_d_tex, dL_d_uv_image, opts));
              },
              "ctx"_a, "tex"_a, "tex_resolution"_a, "num_channels"_a, "uv_image"_a, "img_resolution"_a, "geom"_a, "dL_d_image"_a,
              "dL_d_tex"_a = nb::none(), "dL_d_uv_image"_a = nb::none(), "opts"_a = barygrad::TextureOptions{});

    d3d12.def("antialias_backward_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, const barygrad::d3d12::DeviceBuffer &image, int num_channels, const barygrad::d3d12::DeviceBuffer &dL_d_aa, barygrad::d3d12::DeviceBuffer &dL_d_image, barygrad::d3d12::DeviceBuffer &dL_d_positions, barygrad::AntialiasMode mode, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::antialias_backward_gpu(
                      ctx, m, mvps, vps, res, geom, image, num_channels, dL_d_aa, dL_d_image, dL_d_positions, mode, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "geom"_a, "image"_a, "num_channels"_a, "dL_d_aa"_a, "dL_d_image"_a, "dL_d_positions"_a,
              "mode"_a = barygrad::AntialiasMode::AnalyticalBlend, "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("extract_silhouette_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, barygrad::d3d12::DeviceBuffer &out_silhouette, float foreground_value, float background_value)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::extract_silhouette_gpu(ctx, res, geom, out_silhouette, foreground_value, background_value));
              },
              "ctx"_a, "resolution"_a, "geom"_a, "out_silhouette"_a,
              "foreground_value"_a = 1.0f, "background_value"_a = 0.0f);

    d3d12.def("extract_depth_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, barygrad::d3d12::DeviceBuffer &out_depth)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::extract_depth_gpu(ctx, res, geom, out_depth));
              },
              "ctx"_a, "resolution"_a, "geom"_a, "out_depth"_a);

    d3d12.def("extract_tri_id_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, barygrad::d3d12::DeviceBuffer &out_tri_id)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::extract_tri_id_gpu(ctx, res, geom, out_tri_id));
              },
              "ctx"_a, "resolution"_a, "geom"_a, "out_tri_id"_a);

    d3d12.def("extract_depth_and_tri_id_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, const barygrad::d3d12::DeviceBuffer &geom, barygrad::d3d12::DeviceBuffer &out_depth, barygrad::d3d12::DeviceBuffer &out_tri_id)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::extract_depth_and_tri_id_gpu(ctx, res, geom, out_depth, out_tri_id));
              },
              "ctx"_a, "resolution"_a, "geom"_a, "out_depth"_a, "out_tri_id"_a);

    d3d12.def("pix2tri_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_tri_id, barygrad::d3d12::DeviceBuffer *scratch_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::pix2tri_gpu(ctx, m, mvps, vps, res, out_tri_id, scratch_depth_id, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_tri_id"_a,
              "scratch_depth_id"_a = nb::none(), "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("pix2depth_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_depth, barygrad::d3d12::DeviceBuffer *scratch_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::pix2depth_gpu(ctx, m, mvps, vps, res, out_depth, scratch_depth_id, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_depth"_a,
              "scratch_depth_id"_a = nb::none(), "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("pix2depth_and_tri_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, barygrad::d3d12::DeviceBuffer &out_depth, barygrad::d3d12::DeviceBuffer &out_tri_id, barygrad::d3d12::DeviceBuffer *scratch_depth_id, const barygrad::RasterizeOptions &opts, const std::optional<std::vector<barygrad::Viewport>> &viewports_opt)
              {
                  const auto m = mesh.to_cpp();
                  bool is_single = false;
                  const auto mvps = parse_mvps(mvp_arr, is_single);
                  const auto res = to_resolution(res_arg);
                  const auto vps = resolve_viewports(mvps, is_single, viewports_opt, res);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::pix2depth_and_tri_gpu(ctx, m, mvps, vps, res, out_depth, out_tri_id, scratch_depth_id, opts));
              },
              "ctx"_a, "mesh"_a, "mvp"_a, "resolution"_a, "out_depth"_a, "out_tri_id"_a,
              "scratch_depth_id"_a = nb::none(), "opts"_a = barygrad::RasterizeOptions{}, "viewports"_a = nb::none());

    d3d12.def("adam_step_gpu", [](barygrad::d3d12::Context &ctx, barygrad::d3d12::DeviceBuffer &params, barygrad::d3d12::DeviceBuffer &grads, barygrad::d3d12::DeviceBuffer &exp_avg, barygrad::d3d12::DeviceBuffer &exp_avg_sq, std::size_t num_floats, uint64_t step, const barygrad::AdamOptions &opts, float lr, bool zero_grad)
              {
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::adam_step_gpu(
                      ctx, params, grads, exp_avg, exp_avg_sq, num_floats, step, opts, lr, zero_grad));
              },
              "ctx"_a, "params"_a, "grads"_a, "exp_avg"_a, "exp_avg_sq"_a, "num_floats"_a, "step"_a,
              "opts"_a = barygrad::AdamOptions{}, "lr"_a = -1.0f, "zero_grad"_a = true);

    nb::class_<barygrad::d3d12::UniformAdamStateInfo>(d3d12, "UniformAdamStateInfo")
        .def_ro("step_count", &barygrad::d3d12::UniformAdamStateInfo::step_count)
        .def_ro("skipped_steps", &barygrad::d3d12::UniformAdamStateInfo::skipped_steps);

    d3d12.def("create_uniform_adam_state_gpu", [](barygrad::d3d12::Context &ctx)
              {
                  nb::gil_scoped_release release;
                  return unwrap_result(barygrad::d3d12::create_uniform_adam_state_gpu(ctx));
              },
              "ctx"_a);

    d3d12.def("read_uniform_adam_state", [](barygrad::d3d12::Context &ctx, const barygrad::d3d12::DeviceBuffer &state_buf)
              {
                  nb::gil_scoped_release release;
                  return unwrap_result(barygrad::d3d12::read_uniform_adam_state(ctx, state_buf));
              },
              "ctx"_a, "state_buf"_a);

    d3d12.def("uniform_adam_step_gpu", [](barygrad::d3d12::Context &ctx, barygrad::d3d12::DeviceBuffer &params, barygrad::d3d12::DeviceBuffer &grads, barygrad::d3d12::DeviceBuffer &g1, barygrad::d3d12::DeviceBuffer &g2, barygrad::d3d12::DeviceBuffer &state_buf, std::size_t num_floats, const barygrad::UniformAdamOptions &opts, float lr, bool zero_grad)
              {
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::uniform_adam_step_gpu(
                      ctx, params, grads, g1, g2, state_buf, num_floats, opts, lr, zero_grad));
              },
              "ctx"_a, "params"_a, "grads"_a, "g1"_a, "g2"_a, "state_buf"_a, "num_floats"_a,
              "opts"_a = barygrad::UniformAdamOptions{}, "lr"_a = -1.0f, "zero_grad"_a = true);

    d3d12.def("loss", [](barygrad::d3d12::Context &ctx, const FloatArrayC &pred, const FloatArrayC &target, barygrad::LossKind kind, barygrad::LossDenominator denominator, float weight, const barygrad::GeometryBuffer *geom, bool foreground_only)
              {
                  const bool is_hwc = (pred.ndim() == 3);
                  if (pred.ndim() != 2 && pred.ndim() != 3)
                      throw nb::value_error("pred must have shape (H, W) or (H, W, C)");
                  if (pred.ndim() != target.ndim() ||
                      pred.shape(0) != target.shape(0) ||
                      pred.shape(1) != target.shape(1) ||
                      (is_hwc && pred.shape(2) != target.shape(2)))
                      throw nb::value_error("pred and target shapes must match");
                  const barygrad::Resolution res{static_cast<int>(pred.shape(1)), static_cast<int>(pred.shape(0))};
                  const int C = is_hwc ? static_cast<int>(pred.shape(2)) : 1;
                  std::vector<float> grad(pred.size(), 0.0f);
                  float val = 0.0f;
                  {
                      nb::gil_scoped_release release;
                      val = unwrap_result(barygrad::d3d12::loss(
                          ctx, res, C,
                          std::span<const float>(pred.data(), pred.size()),
                          std::span<const float>(target.data(), target.size()),
                          grad, kind, denominator, weight, geom, foreground_only));
                  }
                  const auto h = static_cast<std::size_t>(res.height);
                  const auto w = static_cast<std::size_t>(res.width);
                  auto grad_arr = is_hwc
                                      ? make_numpy_array(std::move(grad), {h, w, static_cast<std::size_t>(C)})
                                      : make_numpy_array(std::move(grad), {h, w});
                  return std::make_tuple(val, std::move(grad_arr));
              },
              "ctx"_a, "pred"_a, "target"_a,
              "kind"_a = barygrad::LossKind::L2,
              "denominator"_a = barygrad::LossDenominator::AllPixels,
              "weight"_a = 1.0f,
              "geom"_a = nb::none(),
              "foreground_only"_a = false);

    d3d12.def("loss_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int num_channels, const barygrad::d3d12::DeviceBuffer &pred, const barygrad::d3d12::DeviceBuffer &target, barygrad::d3d12::DeviceBuffer *out_grad, barygrad::d3d12::DeviceBuffer *out_loss_scalar, barygrad::LossKind kind, barygrad::LossDenominator denominator, float weight, const barygrad::d3d12::DeviceBuffer *geom, bool foreground_only)
              {
                  const auto res = to_resolution(res_arg);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::loss_gpu(
                      ctx, res, num_channels, pred, target, out_grad, out_loss_scalar,
                      kind, denominator, weight, geom, foreground_only));
              },
              "ctx"_a, "resolution"_a, "num_channels"_a, "pred"_a, "target"_a,
              "out_grad"_a = nb::none(), "out_loss_scalar"_a = nb::none(),
              "kind"_a = barygrad::LossKind::L2,
              "denominator"_a = barygrad::LossDenominator::AllPixels,
              "weight"_a = 1.0f,
              "geom"_a = nb::none(),
              "foreground_only"_a = false);

    d3d12.def("composite_loss", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int image_channels, const std::optional<FloatArrayC> &pred_image, const std::optional<FloatArrayC> &target_image, const barygrad::GeometryBuffer *geom, const std::optional<FloatArrayC> &target_depth, const std::optional<FloatArrayC> &pred_silhouette, const std::optional<FloatArrayC> &target_silhouette, const barygrad::CompositeLossOptions &opts)
              {
                  const auto res = to_resolution(res_arg);
                  const std::size_t n_pix = res.num_pixels();
                  barygrad::cpu::CompositeLossInput in{};
                  in.resolution = res;
                  in.image_channels = image_channels;
                  if (pred_image.has_value())
                      in.pred_image = std::span<const float>(pred_image->data(), pred_image->size());
                  if (target_image.has_value())
                      in.target_image = std::span<const float>(target_image->data(), target_image->size());
                  in.geom = geom;
                  if (target_depth.has_value())
                      in.target_depth = std::span<const float>(target_depth->data(), target_depth->size());
                  if (pred_silhouette.has_value())
                      in.pred_silhouette = std::span<const float>(pred_silhouette->data(), pred_silhouette->size());
                  if (target_silhouette.has_value())
                      in.target_silhouette = std::span<const float>(target_silhouette->data(), target_silhouette->size());

                  std::vector<float> g_img((opts.image.enabled && image_channels > 0) ? (n_pix * static_cast<std::size_t>(image_channels)) : 0, 0.0f);
                  std::vector<float> g_dep(opts.depth.enabled ? n_pix : 0, 0.0f);
                  std::vector<float> g_sil(opts.silhouette.enabled ? n_pix : 0, 0.0f);
                  barygrad::cpu::CompositeLossGradOutput gout{g_img, g_dep, g_sil};
                  float val = 0.0f;
                  {
                      nb::gil_scoped_release release;
                      val = unwrap_result(barygrad::d3d12::composite_loss(ctx, in, opts, gout));
                  }
                  const auto h = static_cast<std::size_t>(res.height);
                  const auto w = static_cast<std::size_t>(res.width);
                  nb::object img_grad_obj = g_img.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_img), {h, w, static_cast<std::size_t>(image_channels)}));
                  nb::object dep_grad_obj = g_dep.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_dep), {h, w}));
                  nb::object sil_grad_obj = g_sil.empty() ? nb::none() : nb::cast(make_numpy_array(std::move(g_sil), {h, w}));
                  return std::make_tuple(val, img_grad_obj, dep_grad_obj, sil_grad_obj);
              },
              "ctx"_a, "resolution"_a, "image_channels"_a = 3,
              "pred_image"_a = nb::none(), "target_image"_a = nb::none(),
              "geom"_a = nb::none(), "target_depth"_a = nb::none(),
              "pred_silhouette"_a = nb::none(), "target_silhouette"_a = nb::none(),
              "opts"_a = barygrad::CompositeLossOptions{});

    d3d12.def("composite_loss_gpu", [](barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int image_channels, const barygrad::d3d12::DeviceBuffer *pred_image, const barygrad::d3d12::DeviceBuffer *target_image, const barygrad::d3d12::DeviceBuffer *geom, const barygrad::d3d12::DeviceBuffer *target_depth, const barygrad::d3d12::DeviceBuffer *pred_silhouette, const barygrad::d3d12::DeviceBuffer *target_silhouette, const barygrad::CompositeLossOptions &opts, barygrad::d3d12::DeviceBuffer *out_dL_d_image, barygrad::d3d12::DeviceBuffer *out_dL_d_depth, barygrad::d3d12::DeviceBuffer *out_dL_d_silhouette, barygrad::d3d12::DeviceBuffer *out_loss_scalar)
              {
                  const auto res = to_resolution(res_arg);
                  barygrad::d3d12::GpuCompositeLossInput in{
                      res, image_channels, pred_image, target_image, geom,
                      target_depth, pred_silhouette, target_silhouette};
                  barygrad::d3d12::GpuCompositeLossGradOutput gout{
                      out_dL_d_image, out_dL_d_depth, out_dL_d_silhouette};
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::composite_loss_gpu(ctx, in, opts, gout, out_loss_scalar));
              },
              "ctx"_a, "resolution"_a, "image_channels"_a = 3,
              "pred_image"_a = nb::none(), "target_image"_a = nb::none(),
              "geom"_a = nb::none(), "target_depth"_a = nb::none(),
              "pred_silhouette"_a = nb::none(), "target_silhouette"_a = nb::none(),
              "opts"_a = barygrad::CompositeLossOptions{},
              "out_dL_d_image"_a = nb::none(), "out_dL_d_depth"_a = nb::none(),
              "out_dL_d_silhouette"_a = nb::none(), "out_loss_scalar"_a = nb::none());

    d3d12.def("multiply_graph_laplacian_gpu", [](barygrad::d3d12::Context &ctx, std::size_t num_vertices, const barygrad::d3d12::DeviceBuffer &vtx2idx_offset, const barygrad::d3d12::DeviceBuffer &idx2vtx, const barygrad::d3d12::DeviceBuffer &in_vec3, barygrad::d3d12::DeviceBuffer &out_vec3)
              {
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::multiply_graph_laplacian_gpu(
                      ctx, num_vertices, vtx2idx_offset, idx2vtx, in_vec3, out_vec3));
              },
              "ctx"_a, "num_vertices"_a, "vtx2idx_offset"_a, "idx2vtx"_a, "in_vec3"_a, "out_vec3"_a);

    nb::class_<barygrad::d3d12::GpuLaplacianRegularizer>(d3d12, "GpuLaplacianRegularizer")
        .def_static("create", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices)
                    {
                        const auto mesh = to_mesh_view(positions, indices);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::d3d12::GpuLaplacianRegularizer::create(ctx, mesh));
                    },
                    "ctx"_a, "positions"_a, "indices"_a)
        .def_prop_ro("num_vertices", &barygrad::d3d12::GpuLaplacianRegularizer::num_vertices)
        .def_prop_ro("initial_surface_area", &barygrad::d3d12::GpuLaplacianRegularizer::initial_surface_area)
        .def("valid", &barygrad::d3d12::GpuLaplacianRegularizer::valid)
        .def("forward_backward_gpu", [](const barygrad::d3d12::GpuLaplacianRegularizer &self, barygrad::d3d12::Context &ctx, const barygrad::d3d12::DeviceBuffer &d_positions, barygrad::d3d12::DeviceBuffer *d_dL_d_positions, const barygrad::LaplacianRegularizerOptions &opts, barygrad::d3d12::DeviceBuffer *out_loss_scalar, bool accumulate_scalar_loss)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.forward_backward_gpu(
                     ctx, d_positions, d_dL_d_positions, opts, out_loss_scalar, accumulate_scalar_loss));
             },
             "ctx"_a, "d_positions"_a, "d_dL_d_positions"_a = nb::none(),
             "opts"_a = barygrad::LaplacianRegularizerOptions{},
             "out_loss_scalar"_a = nb::none(), "accumulate_scalar_loss"_a = false)
        .def("forward_backward", [](const barygrad::d3d12::GpuLaplacianRegularizer &self, barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const barygrad::LaplacianRegularizerOptions &opts)
             {
                 const std::size_t nv = self.num_vertices();
                 std::vector<float> grad(nv * 3, 0.0f);
                 float val = 0.0f;
                 {
                     nb::gil_scoped_release release;
                     val = unwrap_result(self.forward_backward(
                         ctx, std::span<const float>(positions.data(), positions.size()), grad, opts));
                 }
                 return std::make_tuple(val, make_numpy_array(std::move(grad), {nv, std::size_t{3}}));
             },
             "ctx"_a, "positions"_a, "opts"_a = barygrad::LaplacianRegularizerOptions{});

    d3d12.def("tri_normals", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const std::size_t nt = mesh.num_triangles();
                  std::vector<float> out(nt * 3, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::tri_normals(ctx, mesh, out));
                  }
                  return make_numpy_array(std::move(out), {nt, std::size_t{3}});
              },
              "ctx"_a, "positions"_a, "indices"_a);

    d3d12.def("tri_normals_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &dL_d_normals)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const std::size_t nv = mesh.num_vertices();
                  std::vector<float> grad(nv * 3, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::tri_normals_backward(
                          ctx, mesh, std::span<const float>(dL_d_normals.data(), dL_d_normals.size()), grad));
                  }
                  return make_numpy_array(std::move(grad), {nv, std::size_t{3}});
              },
              "ctx"_a, "positions"_a, "indices"_a, "dL_d_normals"_a);

    d3d12.def("tri_normals_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, barygrad::d3d12::DeviceBuffer &out_normals)
              {
                  const auto m = mesh.to_cpp();
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::tri_normals_gpu(ctx, m, out_normals));
              },
              "ctx"_a, "mesh"_a, "out_normals"_a);

    d3d12.def("tri_normals_backward_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, const barygrad::d3d12::DeviceBuffer &dL_d_normals, barygrad::d3d12::DeviceBuffer &dL_d_positions)
              {
                  const auto m = mesh.to_cpp();
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::tri_normals_backward_gpu(ctx, m, dL_d_normals, dL_d_positions));
              },
              "ctx"_a, "mesh"_a, "dL_d_normals"_a, "dL_d_positions"_a);

    nb::class_<barygrad::d3d12::GpuNormalRegularizer>(d3d12, "GpuNormalRegularizer")
        .def_static("create", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, float init_eps)
                    {
                        const auto mesh = to_mesh_view(positions, indices);
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::d3d12::GpuNormalRegularizer::create(ctx, mesh, init_eps));
                    },
                    "ctx"_a, "positions"_a, "indices"_a, "init_eps"_a = 1e-12f)
        .def_prop_ro("num_vertices", &barygrad::d3d12::GpuNormalRegularizer::num_vertices)
        .def_prop_ro("num_triangles", &barygrad::d3d12::GpuNormalRegularizer::num_triangles)
        .def("valid", &barygrad::d3d12::GpuNormalRegularizer::valid)
        .def("forward_backward_gpu", [](const barygrad::d3d12::GpuNormalRegularizer &self, barygrad::d3d12::Context &ctx, const barygrad::d3d12::DeviceBuffer &d_positions, barygrad::d3d12::DeviceBuffer *d_dL_d_positions, const barygrad::NormalRegularizerOptions &opts, barygrad::d3d12::DeviceBuffer *out_loss_scalar, bool accumulate_scalar_loss)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.forward_backward_gpu(
                     ctx, d_positions, d_dL_d_positions, opts, out_loss_scalar, accumulate_scalar_loss));
             },
             "ctx"_a, "d_positions"_a, "d_dL_d_positions"_a = nb::none(),
             "opts"_a = barygrad::NormalRegularizerOptions{},
             "out_loss_scalar"_a = nb::none(), "accumulate_scalar_loss"_a = false)
        .def("forward_backward", [](const barygrad::d3d12::GpuNormalRegularizer &self, barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const barygrad::NormalRegularizerOptions &opts)
             {
                 const std::size_t nv = self.num_vertices();
                 std::vector<float> grad(nv * 3, 0.0f);
                 float val = 0.0f;
                 {
                     nb::gil_scoped_release release;
                     val = unwrap_result(self.forward_backward(
                         ctx, std::span<const float>(positions.data(), positions.size()), grad, opts));
                 }
                 return std::make_tuple(val, make_numpy_array(std::move(grad), {nv, std::size_t{3}}));
             },
             "ctx"_a, "positions"_a, "opts"_a = barygrad::NormalRegularizerOptions{});

    d3d12.def("vertex_areas", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const std::size_t nv = mesh.num_vertices();
                  std::vector<float> out(nv, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::vertex_areas(ctx, mesh, out));
                  }
                  return make_numpy_array(std::move(out), {nv});
              },
              "ctx"_a, "positions"_a, "indices"_a);

    d3d12.def("vertex_areas_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, barygrad::d3d12::DeviceBuffer &out_areas)
              {
                  const auto m = mesh.to_cpp();
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::vertex_areas_gpu(ctx, m, out_areas));
              },
              "ctx"_a, "mesh"_a, "out_areas"_a);

    d3d12.def("adaptive_vertex_radii", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, float scale, float min_radius)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const std::size_t nv = mesh.num_vertices();
                  std::vector<float> out(nv, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::adaptive_vertex_radii(ctx, mesh, scale, out, min_radius));
                  }
                  return make_numpy_array(std::move(out), {nv});
              },
              "ctx"_a, "positions"_a, "indices"_a, "scale"_a = 2.0f, "min_radius"_a = 1e-7f);

    d3d12.def("adaptive_vertex_radii_gpu", [](barygrad::d3d12::Context &ctx, const PyGpuMeshView &mesh, float scale, barygrad::d3d12::DeviceBuffer &out_radii, float min_radius)
              {
                  const auto m = mesh.to_cpp();
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::adaptive_vertex_radii_gpu(ctx, m, scale, out_radii, min_radius));
              },
              "ctx"_a, "mesh"_a, "scale"_a, "out_radii"_a, "min_radius"_a = 1e-7f);

    d3d12.def("elastic_filter", [](barygrad::d3d12::Context &ctx, const FloatArrayC &source_positions, const FloatArrayC &in_rhs, const std::optional<FloatArrayC> &query_positions, const barygrad::ElasticFilterOptions &opts, const std::optional<FloatArrayC> &source_radii, const std::optional<Uint32ArrayC> &component_ids, const std::optional<Uint32ArrayC> &source_component_ids, const std::optional<Uint32ArrayC> &query_component_ids)
              {
                  if (source_positions.ndim() != 2 || source_positions.shape(1) != 3)
                      throw nb::value_error("source_positions must be a contiguous float32 array of shape (N_v, 3)");
                  if (in_rhs.ndim() != 2 || in_rhs.shape(1) != 3)
                      throw nb::value_error("in_rhs must be a contiguous float32 array of shape (N_v, 3)");
                  const auto &qry = query_positions.has_value() ? *query_positions : source_positions;
                  if (qry.ndim() != 2 || qry.shape(1) != 3)
                      throw nb::value_error("query_positions must be a contiguous float32 array of shape (N_w, 3)");
                  const std::size_t nw = qry.shape(0);
                  std::span<const float> rad_span{};
                  if (source_radii.has_value())
                  {
                      if (source_radii->ndim() != 1)
                          throw nb::value_error("source_radii must be a contiguous 1D float32 array");
                      rad_span = std::span<const float>(source_radii->data(), source_radii->size());
                  }
                  std::span<const uint32_t> src_comp_span{};
                  std::span<const uint32_t> qry_comp_span{};
                  resolve_component_spans(component_ids, source_component_ids, query_component_ids, src_comp_span, qry_comp_span);
                  std::vector<float> out(nw * 3, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::elastic_filter(
                          ctx,
                          std::span<const float>(source_positions.data(), source_positions.size()),
                          std::span<const float>(qry.data(), qry.size()),
                          std::span<const float>(in_rhs.data(), in_rhs.size()),
                          out, opts, rad_span, src_comp_span, qry_comp_span));
                  }
                  return make_numpy_array(std::move(out), {nw, std::size_t{3}});
              },
              "ctx"_a, "source_positions"_a, "in_rhs"_a, "query_positions"_a = nb::none(),
              "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
              "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none());

    d3d12.def("elastic_filter_gpu", [](barygrad::d3d12::Context &ctx, std::size_t num_sources, const barygrad::d3d12::DeviceBuffer &source_positions, const barygrad::d3d12::DeviceBuffer &in_rhs, barygrad::d3d12::DeviceBuffer &out_lhs, const std::optional<std::size_t> &num_queries, const barygrad::d3d12::DeviceBuffer *query_positions, const barygrad::ElasticFilterOptions &opts, const barygrad::d3d12::DeviceBuffer *source_radii, const barygrad::d3d12::DeviceBuffer *component_ids, const barygrad::d3d12::DeviceBuffer *source_component_ids, const barygrad::d3d12::DeviceBuffer *query_component_ids)
              {
                  if (component_ids != nullptr && (source_component_ids != nullptr || query_component_ids != nullptr))
                      throw nb::value_error("Pass either component_ids or source_component_ids/query_component_ids, not both");
                  const auto *src_comp = (component_ids != nullptr) ? component_ids : source_component_ids;
                  const auto *qry_comp = (component_ids != nullptr) ? component_ids : query_component_ids;
                  const auto &qry_buf = (query_positions != nullptr) ? *query_positions : source_positions;
                  const std::size_t nq = num_queries.has_value()
                                             ? *num_queries
                                             : (query_positions != nullptr ? (query_positions->size_bytes() / (3ULL * sizeof(float))) : num_sources);
                  nb::gil_scoped_release release;
                  unwrap_result(barygrad::d3d12::elastic_filter_gpu(
                      ctx, num_sources, source_positions, nq, qry_buf, in_rhs, out_lhs, opts, source_radii, src_comp, qry_comp));
              },
              "ctx"_a, "num_sources"_a, "source_positions"_a, "in_rhs"_a, "out_lhs"_a,
              "num_queries"_a = nb::none(), "query_positions"_a = nb::none(),
              "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
              "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none());

    nb::class_<barygrad::d3d12::GpuElasticFilter>(d3d12, "GpuElasticFilter")
        .def_static("create", [](barygrad::d3d12::Context &ctx)
                    {
                        nb::gil_scoped_release release;
                        return unwrap_result(barygrad::d3d12::GpuElasticFilter::create(ctx));
                    },
                    "ctx"_a)
        .def("valid", &barygrad::d3d12::GpuElasticFilter::valid)
        .def("reserve", [](barygrad::d3d12::GpuElasticFilter &self, std::size_t max_sources, std::size_t max_queries)
             {
                 nb::gil_scoped_release release;
                 unwrap_result(self.reserve(max_sources, max_queries));
             },
             "max_sources"_a, "max_queries"_a = 0)
        .def("invalidate_topology", &barygrad::d3d12::GpuElasticFilter::invalidate_topology)
        .def("stats", &barygrad::d3d12::GpuElasticFilter::stats)
        .def("apply_gpu", [](barygrad::d3d12::GpuElasticFilter &self, barygrad::d3d12::Context &ctx, std::size_t num_sources, const barygrad::d3d12::DeviceBuffer &source_positions, const barygrad::d3d12::DeviceBuffer &in_rhs, barygrad::d3d12::DeviceBuffer &out_lhs, const std::optional<std::size_t> &num_queries, const barygrad::d3d12::DeviceBuffer *query_positions, const barygrad::ElasticFilterOptions &opts, const barygrad::d3d12::DeviceBuffer *source_radii, const barygrad::d3d12::DeviceBuffer *component_ids, const barygrad::d3d12::DeviceBuffer *source_component_ids, const barygrad::d3d12::DeviceBuffer *query_component_ids)
             {
                 if (component_ids != nullptr && (source_component_ids != nullptr || query_component_ids != nullptr))
                     throw nb::value_error("Pass either component_ids or source_component_ids/query_component_ids, not both");
                 const auto *src_comp = (component_ids != nullptr) ? component_ids : source_component_ids;
                 const auto *qry_comp = (component_ids != nullptr) ? component_ids : query_component_ids;
                 const auto &qry_buf = (query_positions != nullptr) ? *query_positions : source_positions;
                 const std::size_t nq = num_queries.has_value()
                                            ? *num_queries
                                            : (query_positions != nullptr ? (query_positions->size_bytes() / (3ULL * sizeof(float))) : num_sources);
                 nb::gil_scoped_release release;
                 unwrap_result(self.apply_gpu(
                     ctx, num_sources, source_positions, nq, qry_buf, in_rhs, out_lhs, opts, source_radii, src_comp, qry_comp));
             },
             "ctx"_a, "num_sources"_a, "source_positions"_a, "in_rhs"_a, "out_lhs"_a,
             "num_queries"_a = nb::none(), "query_positions"_a = nb::none(),
             "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
             "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none())
        .def("apply", [](barygrad::d3d12::GpuElasticFilter &self, barygrad::d3d12::Context &ctx, const FloatArrayC &source_positions, const FloatArrayC &in_rhs, const std::optional<FloatArrayC> &query_positions, const barygrad::ElasticFilterOptions &opts, const std::optional<FloatArrayC> &source_radii, const std::optional<Uint32ArrayC> &component_ids, const std::optional<Uint32ArrayC> &source_component_ids, const std::optional<Uint32ArrayC> &query_component_ids)
             {
                 if (source_positions.ndim() != 2 || source_positions.shape(1) != 3)
                     throw nb::value_error("source_positions must be a contiguous float32 array of shape (N_v, 3)");
                 if (in_rhs.ndim() != 2 || in_rhs.shape(1) != 3)
                     throw nb::value_error("in_rhs must be a contiguous float32 array of shape (N_v, 3)");
                 const auto &qry = query_positions.has_value() ? *query_positions : source_positions;
                 if (qry.ndim() != 2 || qry.shape(1) != 3)
                     throw nb::value_error("query_positions must be a contiguous float32 array of shape (N_w, 3)");
                 const std::size_t nw = qry.shape(0);
                 std::span<const float> rad_span{};
                 if (source_radii.has_value())
                 {
                     if (source_radii->ndim() != 1)
                         throw nb::value_error("source_radii must be a contiguous 1D float32 array");
                     rad_span = std::span<const float>(source_radii->data(), source_radii->size());
                 }
                 std::span<const uint32_t> src_comp_span{};
                 std::span<const uint32_t> qry_comp_span{};
                 resolve_component_spans(component_ids, source_component_ids, query_component_ids, src_comp_span, qry_comp_span);
                 std::vector<float> out(nw * 3, 0.0f);
                 {
                     nb::gil_scoped_release release;
                     unwrap_result(self.apply(
                         ctx,
                         std::span<const float>(source_positions.data(), source_positions.size()),
                         std::span<const float>(qry.data(), qry.size()),
                         std::span<const float>(in_rhs.data(), in_rhs.size()),
                         out, opts, rad_span, src_comp_span, qry_comp_span));
                 }
                 return make_numpy_array(std::move(out), {nw, std::size_t{3}});
             },
             "ctx"_a, "source_positions"_a, "in_rhs"_a, "query_positions"_a = nb::none(),
             "opts"_a = barygrad::ElasticFilterOptions{}, "source_radii"_a = nb::none(),
             "component_ids"_a = nb::none(), "source_component_ids"_a = nb::none(), "query_component_ids"_a = nb::none());
#endif
}
