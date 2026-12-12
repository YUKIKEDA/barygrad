#include <barygrad/barygrad.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main()
{
  using namespace barygrad;

  const Resolution res{32, 32};
  const Mat4 mvp = identity_mat4();

  // Target triangle (shifted in x, y, and z)
  const std::vector<float> target_pos = {
      -0.35f, -0.25f, 0.35f,
       0.40f, -0.30f, 0.45f,
       0.05f,  0.40f, 0.55f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.2f,
      0.2f, 1.0f, 0.2f,
      0.2f, 0.2f, 1.0f,
  };

  GeometryBuffer target_geom;
  ImageBuffer target_img;
  ImageBuffer target_aa;
  ScalarBuffer<float> target_depth;

  const MeshView target_mesh{target_pos, indices};
  const VertexAttrView color_view{colors, 3};

  (void)cpu::rasterize(target_mesh, mvp, res, target_geom);
  (void)cpu::interpolate(target_mesh, mvp, target_geom, color_view, target_img);
  (void)cpu::antialias(target_mesh, mvp, target_geom, target_img, target_aa);
  (void)cpu::extract_depth(target_geom, target_depth);

  // Initial perturbed positions
  std::vector<float> pos = {
      -0.25f, -0.20f, 0.50f,
       0.30f, -0.20f, 0.50f,
       0.00f,  0.30f, 0.50f,
  };

  GeometryBuffer geom;
  ImageBuffer img;
  ImageBuffer aa;
  ScalarBuffer<float> depth;

  const std::size_t n_pix = res.num_pixels();
  std::vector<float> dL_d_aa(n_pix * 3, 0.0f);
  std::vector<float> dL_d_img(n_pix * 3, 0.0f);
  std::vector<float> dL_d_uv(n_pix * 2, 0.0f);
  std::vector<float> dL_d_depth(n_pix, 0.0f);
  std::vector<float> dL_d_clip_w(3, 0.0f);
  std::vector<float> dL_d_pos(pos.size(), 0.0f);

  const float lr = 0.25f;
  const float depth_weight = 2.0f;

  for (int iter = 0; iter < 40; ++iter)
  {
    const MeshView mesh{pos, indices};
    (void)cpu::rasterize(mesh, mvp, res, geom);
    (void)cpu::interpolate(mesh, mvp, geom, color_view, img);
    (void)cpu::antialias(mesh, mvp, geom, img, aa);
    (void)cpu::extract_depth(geom, depth);

    float rgb_loss = 0.0f;
    float depth_loss = 0.0f;
    const float inv_n = 1.0f / static_cast<float>(n_pix);

    for (std::size_t i = 0; i < n_pix * 3; ++i)
    {
      const float diff = aa.data[i] - target_aa.data[i];
      rgb_loss += diff * diff * inv_n;
      dL_d_aa[i] = 2.0f * diff * inv_n;
    }

    for (std::size_t i = 0; i < n_pix; ++i)
    {
      if (geom.pixels[i].tri_id != 0 && target_geom.pixels[i].tri_id != 0)
      {
        const float diff = depth.data[i] - target_depth.data[i];
        depth_loss += diff * diff * inv_n;
        dL_d_depth[i] = depth_weight * 2.0f * diff * inv_n;
      }
      else
      {
        dL_d_depth[i] = 0.0f;
      }
    }

    std::fill(dL_d_uv.begin(), dL_d_uv.end(), 0.0f);
    std::fill(dL_d_clip_w.begin(), dL_d_clip_w.end(), 0.0f);
    std::fill(dL_d_pos.begin(), dL_d_pos.end(), 0.0f);

    (void)cpu::antialias_backward(mesh, mvp, geom, img, dL_d_aa, dL_d_img, dL_d_pos);
    (void)cpu::interpolate_backward(mesh, mvp, geom, color_view, dL_d_img, {}, dL_d_uv, dL_d_clip_w);
    (void)cpu::rasterize_backward(
        mesh, mvp, geom,
        RasterizeBackwardInput{dL_d_uv, dL_d_depth, dL_d_clip_w},
        dL_d_pos);

    for (std::size_t i = 0; i < pos.size(); ++i)
      pos[i] -= lr * dL_d_pos[i];

    if (iter == 0 || iter == 19 || iter == 39)
    {
      std::cout << "iter=" << iter
                << " rgb_loss=" << rgb_loss
                << " depth_loss=" << depth_loss << "\n";
    }
  }

  return 0;
}
