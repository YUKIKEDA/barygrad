#pragma once

#include "barygrad/d3d12/context.hpp"
#include "barygrad/types.hpp"

#include <memory>
#include <span>

namespace barygrad::d3d12
{

/// Full-GPU optimization loop (Rasterize -> Interpolate -> AA -> Loss -> Bwd -> Update)
/// recorded into a single D3D12 command list per run() without per-iteration PCIe readbacks.
class Optimizer
{
public:
  [[nodiscard]] static Result<Optimizer> create(Context &ctx, Resolution res, int attr_channels = 3);

  ~Optimizer();
  Optimizer(Optimizer &&) noexcept;
  Optimizer &operator=(Optimizer &&) noexcept;

  Optimizer(const Optimizer &) = delete;
  Optimizer &operator=(const Optimizer &) = delete;

  [[nodiscard]] Result<void> set_scene(
      const MeshView &mesh,
      VertexAttrView vtx_attr,
      const Mat4 &mvp,
      const RasterizeOptions &opts = {});

  [[nodiscard]] Result<void> set_target_image(std::span<const float> target_image);
  [[nodiscard]] Result<void> set_target_depth(std::span<const float> target_depth, float depth_weight = 1.0f);

  [[nodiscard]] Result<float> run(int num_iterations, float learning_rate);
  [[nodiscard]] Result<void> read_positions(std::span<float> out_positions) const;

private:
  struct Impl;
  explicit Optimizer(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

} // namespace barygrad::d3d12
