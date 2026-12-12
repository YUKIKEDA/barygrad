#include <barygrad/barygrad.hpp>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main()
{
#ifndef BARYGRAD_HAS_D3D12
  std::cerr << "This example requires BARYGRAD_ENABLE_D3D12=ON on Windows.\n";
  return 1;
#else
  using namespace barygrad;

  auto ctx_res = d3d12::Context::create();
  if (!ctx_res)
  {
    std::cerr << "Context::create failed: " << ctx_res.error().message << "\n";
    return 1;
  }
  auto &ctx = *ctx_res;

  constexpr Resolution res{64, 64};
  const Mat4 mvp = identity_mat4();

  // Target triangle (shifted in x, y, and z)
  const std::vector<float> target_pos = {
      -0.45f, -0.35f, 0.30f,
       0.50f, -0.40f, 0.40f,
       0.05f,  0.50f, 0.50f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.2f,
      0.2f, 1.0f, 0.2f,
      0.2f, 0.2f, 1.0f,
  };

  // Render ground-truth RGB + depth on GPU
  GeometryBuffer target_geom;
  ImageBuffer target_img;
  ImageBuffer target_aa;
  ScalarBuffer<float> target_depth;

  const MeshView target_mesh{target_pos, indices};
  const VertexAttrView color_view{colors, 3};

  if (auto ok = d3d12::rasterize(ctx, target_mesh, mvp, res, target_geom); !ok)
  {
    std::cerr << "rasterize failed: " << ok.error().message << "\n";
    return 1;
  }
  if (auto ok = d3d12::interpolate(ctx, target_mesh, mvp, target_geom, color_view, target_img); !ok)
  {
    std::cerr << "interpolate failed: " << ok.error().message << "\n";
    return 1;
  }
  if (auto ok = d3d12::antialias(ctx, target_mesh, mvp, target_geom, target_img, target_aa); !ok)
  {
    std::cerr << "antialias failed: " << ok.error().message << "\n";
    return 1;
  }
  if (auto ok = d3d12::extract_depth(target_geom, target_depth); !ok)
  {
    std::cerr << "extract_depth failed: " << ok.error().message << "\n";
    return 1;
  }

  // Initial perturbed positions
  const std::vector<float> init_pos = {
      -0.30f, -0.25f, 0.48f,
       0.35f, -0.25f, 0.48f,
       0.00f,  0.35f, 0.48f,
  };

  auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
  if (!opt_res)
  {
    std::cerr << "Optimizer::create failed: " << opt_res.error().message << "\n";
    return 1;
  }
  auto &opt = *opt_res;

  AdamOptions adam{};
  adam.lr = 0.02f;
  opt.set_adam_options(adam);

  if (auto ok = opt.set_scene(MeshView{init_pos, indices}, color_view, mvp); !ok)
  {
    std::cerr << "set_scene failed: " << ok.error().message << "\n";
    return 1;
  }
  if (auto ok = opt.set_target_image(target_aa.data); !ok)
  {
    std::cerr << "set_target_image failed: " << ok.error().message << "\n";
    return 1;
  }
  if (auto ok = opt.set_target_depth(target_depth.data, 2.0f); !ok)
  {
    std::cerr << "set_target_depth failed: " << ok.error().message << "\n";
    return 1;
  }

  // Execute 100 iterations in 20-iteration batches (single command list per batch)
  for (int batch = 1; batch <= 5; ++batch)
  {
    auto loss = opt.run(20);
    if (!loss)
    {
      std::cerr << "Optimizer::run failed: " << loss.error().message << "\n";
      return 1;
    }
    std::cout << "iter=" << std::setw(3) << (batch * 20)
              << " loss=" << std::fixed << std::setprecision(6) << *loss << "\n";
  }

  std::vector<float> final_pos(init_pos.size(), 0.0f);
  if (auto ok = opt.read_positions(final_pos); !ok)
  {
    std::cerr << "read_positions failed: " << ok.error().message << "\n";
    return 1;
  }

  float max_err = 0.0f;
  for (std::size_t i = 0; i < final_pos.size(); ++i)
    max_err = std::max(max_err, std::fabs(final_pos[i] - target_pos[i]));

  std::cout << "max vertex position error = " << max_err << "\n";
  return 0;
#endif
}
