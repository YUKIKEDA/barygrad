// SPDX-License-Identifier: MIT
// nanobind Python extension for barygrad (CPU + optional Direct3D 12 backend).

#include "barygrad/barygrad.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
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

    barygrad::Mat4 to_mat4(const FloatArrayC &arr)
    {
        if (arr.size() != 16)
            throw nb::value_error("mvp must be a float32 array with 16 elements (shape (4, 4) or (16,))");
        if (!((arr.ndim() == 2 && arr.shape(0) == 4 && arr.shape(1) == 4) ||
              (arr.ndim() == 1 && arr.shape(0) == 16)))
        {
            throw nb::value_error("mvp must have shape (4, 4) or (16,)");
        }
        barygrad::Mat4 m{};
        std::memcpy(m.data(), arr.data(), 16 * sizeof(float));
        return m;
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

#ifdef BARYGRAD_HAS_D3D12
    struct PyD3D12Optimizer
    {
        barygrad::d3d12::Optimizer opt;
        std::size_t num_vertices = 0;

        static PyD3D12Optimizer create(barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int attr_channels)
        {
            const auto res = to_resolution(res_arg);
            auto opt_res = barygrad::d3d12::Optimizer::create(ctx, res, attr_channels);
            return PyD3D12Optimizer{unwrap_result(std::move(opt_res)), 0};
        }

        void set_adam_options(const barygrad::AdamOptions &opts) noexcept
        {
            opt.set_adam_options(opts);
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
            const barygrad::RasterizeOptions &opts)
        {
            const auto mesh = to_mesh_view(positions, indices);
            const auto attr = to_vtx_attr_view(vtx_attr);
            const auto mvp = to_mat4(mvp_arr);
            {
                nb::gil_scoped_release release;
                unwrap_result(opt.set_scene(mesh, attr, mvp, opts));
            }
            num_vertices = mesh.num_vertices();
        }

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

        float run(int num_iterations, float learning_rate)
        {
            nb::gil_scoped_release release;
            return unwrap_result(opt.run(num_iterations, learning_rate));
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

    // ── Core types & options ─────────────────────────────────────────────────
    nb::class_<barygrad::Resolution>(m, "Resolution")
        .def(nb::init<int, int>(), "width"_a = 0, "height"_a = 0)
        .def_rw("width", &barygrad::Resolution::width)
        .def_rw("height", &barygrad::Resolution::height)
        .def_prop_ro("num_pixels", &barygrad::Resolution::num_pixels)
        .def("valid", &barygrad::Resolution::valid)
        .def("__repr__", [](const barygrad::Resolution &r)
             { return "Resolution(width=" + std::to_string(r.width) + ", height=" + std::to_string(r.height) + ")"; });

    nb::class_<barygrad::RasterizeOptions>(m, "RasterizeOptions")
        .def(nb::init<>())
        .def("__init__", [](barygrad::RasterizeOptions *self,
                            barygrad::CullMode cull_mode,
                            float clear_depth,
                            float edge_epsilon,
                            float min_depth,
                            float max_depth,
                            bool clip_near_plane,
                            float near_w_epsilon)
             { new (self) barygrad::RasterizeOptions{
                   cull_mode, clear_depth, edge_epsilon, min_depth, max_depth, clip_near_plane, near_w_epsilon}; },
             "cull_mode"_a = barygrad::CullMode::None,
             "clear_depth"_a = 1.0f,
             "edge_epsilon"_a = 1e-6f,
             "min_depth"_a = -1.0f,
             "max_depth"_a = 1.0f,
             "clip_near_plane"_a = false,
             "near_w_epsilon"_a = 1e-4f)
        .def_rw("cull_mode", &barygrad::RasterizeOptions::cull_mode)
        .def_rw("clear_depth", &barygrad::RasterizeOptions::clear_depth)
        .def_rw("edge_epsilon", &barygrad::RasterizeOptions::edge_epsilon)
        .def_rw("min_depth", &barygrad::RasterizeOptions::min_depth)
        .def_rw("max_depth", &barygrad::RasterizeOptions::max_depth)
        .def_rw("clip_near_plane", &barygrad::RasterizeOptions::clip_near_plane)
        .def_rw("near_w_epsilon", &barygrad::RasterizeOptions::near_w_epsilon);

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

    m.def("identity_mat4", []()
          {
              const auto id = barygrad::identity_mat4();
              std::vector<float> vec(id.begin(), id.end());
              return make_numpy_array(std::move(vec), {std::size_t{4}, std::size_t{4}});
          });

    // ── CPU backend submodule ────────────────────────────────────────────────
    auto cpu = m.def_submodule("cpu", "CPU differentiable rasterization backend");

    cpu.def("rasterize", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto res = to_resolution(res_arg);
                barygrad::GeometryBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::rasterize(mesh, mvp, res, out, opts));
                }
                return out;
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});

    cpu.def("interpolate", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, float background_value)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto attr = to_vtx_attr_view(vtx_attr);
                barygrad::ImageBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::interpolate(mesh, mvp, geom, attr, out, background_value));
                }
                return image_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "background_value"_a = 0.0f);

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

    cpu.def("antialias", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto img = to_image_buffer(img_arr, "image");
                barygrad::ImageBuffer out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::antialias(mesh, mvp, geom, img, out));
                }
                return image_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a);

    cpu.def("rasterize_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const std::optional<FloatArrayC> &dL_d_uv, const std::optional<FloatArrayC> &dL_d_depth, const std::optional<FloatArrayC> &dL_d_clip_w)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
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
                    unwrap_result(barygrad::cpu::rasterize_backward(mesh, mvp, geom, grad_in, dL_d_pos));
                }
                return make_numpy_array(std::move(dL_d_pos), {mesh.num_vertices(), std::size_t{3}});
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a,
            "dL_d_uv"_a = nb::none(), "dL_d_depth"_a = nb::none(), "dL_d_clip_w"_a = nb::none());

    cpu.def("interpolate_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto attr = to_vtx_attr_view(vtx_attr);
                const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                const std::size_t V = mesh.num_vertices();
                const auto C = static_cast<std::size_t>(attr.num_channels);
                const auto h = static_cast<std::size_t>(geom.resolution.height);
                const auto w = static_cast<std::size_t>(geom.resolution.width);

                std::vector<float> g_attr(V * C, 0.0f);
                std::vector<float> g_uv(h * w * 2, 0.0f);
                std::vector<float> g_clip_w(V, 0.0f);
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::interpolate_backward(
                        mesh, mvp, geom, attr, d_img,
                        barygrad::VertexAttrGradView{g_attr, attr.num_channels},
                        g_uv, g_clip_w));
                }
                return std::make_tuple(
                    make_numpy_array(std::move(g_attr), {V, C}),
                    make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}),
                    make_numpy_array(std::move(g_clip_w), {V}));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a);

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

    cpu.def("antialias_backward", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, const FloatArrayC &dL_d_aa)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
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
                    unwrap_result(barygrad::cpu::antialias_backward(mesh, mvp, geom, img, d_aa, g_img, g_pos));
                }
                return std::make_tuple(
                    make_numpy_array(std::move(g_img), {h, w, c}),
                    make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
            },
            "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a, "dL_d_aa"_a);

    cpu.def("pix2tri", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto res = to_resolution(res_arg);
                barygrad::ScalarBuffer<uint32_t> out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::pix2tri(mesh, mvp, res, out, opts));
                }
                return scalar_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});

    cpu.def("pix2depth", [](const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
            {
                const auto mesh = to_mesh_view(positions, indices);
                const auto mvp = to_mat4(mvp_arr);
                const auto res = to_resolution(res_arg);
                barygrad::ScalarBuffer<float> out;
                {
                    nb::gil_scoped_release release;
                    unwrap_result(barygrad::cpu::pix2depth(mesh, mvp, res, out, opts));
                }
                return scalar_to_numpy(std::move(out));
            },
            "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});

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

    // ── Direct3D 12 backend submodule (Windows) ──────────────────────────────
#ifdef BARYGRAD_HAS_D3D12
    auto d3d12 = m.def_submodule("d3d12", "Direct3D 12 GPU differentiable rasterization backend");

    nb::class_<barygrad::d3d12::Context>(d3d12, "Context")
        .def("__init__", [](barygrad::d3d12::Context *self)
             {
                 auto res = barygrad::d3d12::Context::create();
                 new (self) barygrad::d3d12::Context(unwrap_result(std::move(res)));
             })
        .def_static("create", []()
                    { return unwrap_result(barygrad::d3d12::Context::create()); })
        .def("valid", &barygrad::d3d12::Context::valid);

    nb::class_<barygrad::d3d12::PassTiming>(d3d12, "PassTiming")
        .def_ro("name", &barygrad::d3d12::PassTiming::name)
        .def_ro("gpu_ms", &barygrad::d3d12::PassTiming::gpu_ms)
        .def("__repr__", [](const barygrad::d3d12::PassTiming &t)
             { return "PassTiming(name='" + t.name + "', gpu_ms=" + std::to_string(t.gpu_ms) + ")"; });

    nb::class_<PyD3D12Optimizer>(d3d12, "Optimizer")
        .def("__init__", [](PyD3D12Optimizer *self, barygrad::d3d12::Context &ctx, const ResolutionArg &res_arg, int attr_channels)
             { new (self) PyD3D12Optimizer(PyD3D12Optimizer::create(ctx, res_arg, attr_channels)); },
             nb::keep_alive<1, 2>(),
             "ctx"_a, "resolution"_a, "attr_channels"_a = 3)
        .def("set_adam_options", &PyD3D12Optimizer::set_adam_options, "opts"_a)
        .def("reset_state", &PyD3D12Optimizer::reset_state)
        .def("set_scene", &PyD3D12Optimizer::set_scene,
             "positions"_a, "indices"_a, "vtx_attr"_a, "mvp"_a, "opts"_a = barygrad::RasterizeOptions{})
        .def("set_target_image", &PyD3D12Optimizer::set_target_image, "target_image"_a)
        .def("set_target_depth", &PyD3D12Optimizer::set_target_depth, "target_depth"_a, "depth_weight"_a = 1.0f)
        .def("run", &PyD3D12Optimizer::run, "num_iterations"_a, "learning_rate"_a = -1.0f)
        .def("profile", &PyD3D12Optimizer::profile, "num_iterations"_a = 10, "learning_rate"_a = -1.0f)
        .def("read_positions", &PyD3D12Optimizer::read_positions);

    d3d12.def("rasterize", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto res = to_resolution(res_arg);
                  barygrad::GeometryBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::rasterize(ctx, mesh, mvp, res, out, opts));
                  }
                  return out;
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});

    d3d12.def("interpolate", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, float background_value)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto attr = to_vtx_attr_view(vtx_attr);
                  barygrad::ImageBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::interpolate(ctx, mesh, mvp, geom, attr, out, background_value));
                  }
                  return image_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "background_value"_a = 0.0f);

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

    d3d12.def("antialias", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto img = to_image_buffer(img_arr, "image");
                  barygrad::ImageBuffer out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::antialias(ctx, mesh, mvp, geom, img, out));
                  }
                  return image_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a);

    d3d12.def("rasterize_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const std::optional<FloatArrayC> &dL_d_uv, const std::optional<FloatArrayC> &dL_d_depth, const std::optional<FloatArrayC> &dL_d_clip_w)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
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
                      unwrap_result(barygrad::d3d12::rasterize_backward(ctx, mesh, mvp, geom, grad_in, dL_d_pos));
                  }
                  return make_numpy_array(std::move(dL_d_pos), {mesh.num_vertices(), std::size_t{3}});
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a,
              "dL_d_uv"_a = nb::none(), "dL_d_depth"_a = nb::none(), "dL_d_clip_w"_a = nb::none());

    d3d12.def("interpolate_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &vtx_attr, const FloatArrayC &dL_d_image)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto attr = to_vtx_attr_view(vtx_attr);
                  const std::span<const float> d_img(dL_d_image.data(), dL_d_image.size());

                  const std::size_t V = mesh.num_vertices();
                  const auto C = static_cast<std::size_t>(attr.num_channels);
                  const auto h = static_cast<std::size_t>(geom.resolution.height);
                  const auto w = static_cast<std::size_t>(geom.resolution.width);

                  std::vector<float> g_attr(V * C, 0.0f);
                  std::vector<float> g_uv(h * w * 2, 0.0f);
                  std::vector<float> g_clip_w(V, 0.0f);
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::interpolate_backward(
                          ctx, mesh, mvp, geom, attr, d_img,
                          barygrad::VertexAttrGradView{g_attr, attr.num_channels},
                          g_uv, g_clip_w));
                  }
                  return std::make_tuple(
                      make_numpy_array(std::move(g_attr), {V, C}),
                      make_numpy_array(std::move(g_uv), {h, w, std::size_t{2}}),
                      make_numpy_array(std::move(g_clip_w), {V}));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "vtx_attr"_a, "dL_d_image"_a);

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

    d3d12.def("antialias_backward", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const barygrad::GeometryBuffer &geom, const FloatArrayC &img_arr, const FloatArrayC &dL_d_aa)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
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
                      unwrap_result(barygrad::d3d12::antialias_backward(ctx, mesh, mvp, geom, img, d_aa, g_img, g_pos));
                  }
                  return std::make_tuple(
                      make_numpy_array(std::move(g_img), {h, w, c}),
                      make_numpy_array(std::move(g_pos), {V, std::size_t{3}}));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "geom"_a, "image"_a, "dL_d_aa"_a);

    d3d12.def("pix2tri", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto res = to_resolution(res_arg);
                  barygrad::ScalarBuffer<uint32_t> out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::pix2tri(ctx, mesh, mvp, res, out, opts));
                  }
                  return scalar_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});

    d3d12.def("pix2depth", [](barygrad::d3d12::Context &ctx, const FloatArrayC &positions, const Uint32ArrayC &indices, const FloatArrayC &mvp_arr, const ResolutionArg &res_arg, const barygrad::RasterizeOptions &opts)
              {
                  const auto mesh = to_mesh_view(positions, indices);
                  const auto mvp = to_mat4(mvp_arr);
                  const auto res = to_resolution(res_arg);
                  barygrad::ScalarBuffer<float> out;
                  {
                      nb::gil_scoped_release release;
                      unwrap_result(barygrad::d3d12::pix2depth(ctx, mesh, mvp, res, out, opts));
                  }
                  return scalar_to_numpy(std::move(out));
              },
              "ctx"_a, "positions"_a, "indices"_a, "mvp"_a, "resolution"_a, "opts"_a = barygrad::RasterizeOptions{});
#endif
}
