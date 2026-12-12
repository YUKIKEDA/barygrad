#include <barygrad/barygrad.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace barygrad;
namespace fs = std::filesystem;

namespace
{

constexpr int kRefW = 32;
constexpr int kRefH = 32;
constexpr std::size_t kRefPixels = kRefW * kRefH;

fs::path ref_dir()
{
  return fs::path(BARYGRAD_SOURCE_DIR) / "tests" / "data" / "reference";
}

std::vector<float> read_floats(const fs::path &path, std::size_t expected)
{
  std::vector<float> buf(expected);
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs)
    return {};
  ifs.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(expected * sizeof(float)));
  return ifs ? buf : std::vector<float>{};
}

void verify_against_reference(
    const std::string &scenario,
    const std::vector<float> &pos,
    const std::vector<float> &colors,
    const std::vector<uint32_t> &indices)
{
  const auto frame_path = ref_dir() / (scenario + "_ref_frame.bin");
  if (!fs::exists(frame_path))
    GTEST_SKIP() << "Missing reference data for " << scenario;

  const auto ref_frame = read_floats(frame_path, kRefPixels * 3);
  const auto ref_rast = read_floats(ref_dir() / (scenario + "_ref_rast.bin"), kRefPixels * 4);
  const auto ref_grad = read_floats(ref_dir() / (scenario + "_ref_grad.bin"), pos.size());
  ASSERT_FALSE(ref_frame.empty());
  ASSERT_FALSE(ref_rast.empty());
  ASSERT_FALSE(ref_grad.empty());

  const Resolution res{kRefW, kRefH};
  const Mat4 mvp = identity_mat4();
  const MeshView mesh{pos, indices};

  GeometryBuffer geom;
  ImageBuffer img;
  ASSERT_TRUE(cpu::rasterize(mesh, mvp, res, geom, {.edge_epsilon = 0.0f}).has_value());
  ASSERT_TRUE(cpu::interpolate(mesh, mvp, geom, {colors, 3}, img).has_value());

  std::size_t matched = 0;
  for (std::size_t i = 0; i < kRefPixels; ++i)
  {
    const float dr = std::fabs(img.data[3 * i + 0] - ref_frame[3 * i + 0]);
    const float dg = std::fabs(img.data[3 * i + 1] - ref_frame[3 * i + 1]);
    const float db = std::fabs(img.data[3 * i + 2] - ref_frame[3 * i + 2]);
    if (dr < 1e-4f && dg < 1e-4f && db < 1e-4f)
      ++matched;
  }
  const float match_ratio = static_cast<float>(matched) / static_cast<float>(kRefPixels);
  EXPECT_GE(match_ratio, 0.99f) << "scenario=" << scenario;

  // Backward with L = sum(RGB)
  std::vector<float> dL_d_img(kRefPixels * 3, 1.0f);
  std::vector<float> dL_d_uv(kRefPixels * 2, 0.0f);
  std::vector<float> dL_d_clip_w(mesh.num_vertices(), 0.0f);
  std::vector<float> dL_d_pos(pos.size(), 0.0f);

  ASSERT_TRUE(cpu::interpolate_backward(
      mesh, mvp, geom, {colors, 3}, dL_d_img, {}, dL_d_uv, dL_d_clip_w).has_value());
  ASSERT_TRUE(cpu::rasterize_backward(
      mesh, mvp, geom, {dL_d_uv, {}, dL_d_clip_w}, dL_d_pos).has_value());

  for (std::size_t i = 0; i < pos.size(); ++i)
  {
    const float tol = std::max(1e-4f, 0.02f * std::fabs(ref_grad[i]));
    EXPECT_NEAR(dL_d_pos[i], ref_grad[i], tol) << "scenario=" << scenario << " idx=" << i;
  }
}

} // namespace

TEST(ReferenceCompare, MinimalTriangle)
{
  const std::vector<float> pos = {
      -0.2f, -0.2f, 0.5f,
       0.2f, -0.2f, 0.5f,
       0.0f,  0.2f, 0.5f,
  };
  const std::vector<float> colors = {
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
      0.0f, 0.0f, 1.0f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2};
  verify_against_reference("minimal", pos, colors, indices);
}

TEST(ReferenceCompare, TwoTrianglesOcclusion)
{
  const std::vector<float> pos = {
      -0.3f,  -0.3f,  0.8f,
       0.3f,  -0.3f,  0.8f,
       0.0f,   0.3f,  0.8f,
      -0.15f, -0.15f, 0.3f,
       0.15f, -0.15f, 0.3f,
       0.0f,   0.15f, 0.3f,
  };
  const std::vector<float> colors = {
      1.0f, 0.2f, 0.2f,
      1.0f, 0.2f, 0.2f,
      1.0f, 0.2f, 0.2f,
      0.2f, 0.2f, 1.0f,
      0.2f, 0.2f, 1.0f,
      0.2f, 0.2f, 1.0f,
  };
  const std::vector<uint32_t> indices = {0, 1, 2, 3, 4, 5};
  verify_against_reference("two_triangles", pos, colors, indices);
}
