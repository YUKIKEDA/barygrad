#include <barygrad/barygrad.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{

using namespace barygrad;
using Clock = std::chrono::steady_clock;

struct SyntheticScene
{
  std::vector<float> positions;
  std::vector<uint32_t> indices;
  std::vector<float> colors;
  std::vector<float> uvs;
  std::vector<float> tex_data;
  Resolution tex_res{256, 256};
  Mat4 mvp = identity_mat4();
};

// Generates a subdivided grid with (grid_n * grid_n * 2) triangles spanning [-0.85, 0.85]^2.
SyntheticScene make_grid_scene(int grid_n)
{
  SyntheticScene s;
  const int v_side = grid_n + 1;
  const std::size_t nv = static_cast<std::size_t>(v_side * v_side);
  const std::size_t nt = static_cast<std::size_t>(grid_n * grid_n * 2);

  s.positions.resize(nv * 3);
  s.colors.resize(nv * 3);
  s.uvs.resize(nv * 2);
  s.indices.reserve(nt * 3);

  for (int y = 0; y < v_side; ++y)
  {
    const float fy = static_cast<float>(y) / static_cast<float>(grid_n);
    for (int x = 0; x < v_side; ++x)
    {
      const float fx = static_cast<float>(x) / static_cast<float>(grid_n);
      const std::size_t vi = static_cast<std::size_t>(y * v_side + x);
      const float px = -0.85f + 1.70f * fx;
      const float py = -0.85f + 1.70f * fy;
      const float pz = 0.35f + 0.12f * std::sin(fx * 6.283185f) * std::cos(fy * 6.283185f);

      s.positions[3 * vi + 0] = px;
      s.positions[3 * vi + 1] = py;
      s.positions[3 * vi + 2] = pz;

      s.colors[3 * vi + 0] = fx;
      s.colors[3 * vi + 1] = fy;
      s.colors[3 * vi + 2] = 0.5f * (1.0f - fx + fy);

      s.uvs[2 * vi + 0] = fx;
      s.uvs[2 * vi + 1] = fy;
    }
  }

  for (int y = 0; y < grid_n; ++y)
  {
    for (int x = 0; x < grid_n; ++x)
    {
      const uint32_t v00 = static_cast<uint32_t>(y * v_side + x);
      const uint32_t v10 = v00 + 1;
      const uint32_t v01 = v00 + static_cast<uint32_t>(v_side);
      const uint32_t v11 = v01 + 1;
      // CCW winding
      s.indices.push_back(v00);
      s.indices.push_back(v10);
      s.indices.push_back(v11);
      s.indices.push_back(v00);
      s.indices.push_back(v11);
      s.indices.push_back(v01);
    }
  }

  // Procedural 256x256 RGB texture
  s.tex_data.resize(s.tex_res.num_pixels() * 3);
  for (int y = 0; y < s.tex_res.height; ++y)
  {
    for (int x = 0; x < s.tex_res.width; ++x)
    {
      const std::size_t idx = (static_cast<std::size_t>(y) * s.tex_res.width + x) * 3;
      const float u = static_cast<float>(x) / static_cast<float>(s.tex_res.width);
      const float v = static_cast<float>(y) / static_cast<float>(s.tex_res.height);
      s.tex_data[idx + 0] = 0.5f + 0.5f * std::sin(u * 12.56637f);
      s.tex_data[idx + 1] = 0.5f + 0.5f * std::cos(v * 12.56637f);
      s.tex_data[idx + 2] = 0.25f + 0.5f * ((x ^ y) & 31) / 31.0f;
    }
  }

  return s;
}

struct BenchResult
{
  std::string name;
  std::string backend;
  int width = 0;
  int height = 0;
  std::size_t triangles = 0;
  double median_ms = 0.0;
  double mean_ms = 0.0;
  double p95_ms = 0.0;
  double min_ms = 0.0;
  double mpix_per_s = 0.0;
  int samples = 0;
};

template <typename Fn>
BenchResult measure_case(
    std::string name,
    std::string backend,
    Resolution res,
    std::size_t triangles,
    int warmup,
    int samples,
    int inner_iters,
    Fn &&fn)
{
  for (int i = 0; i < warmup; ++i)
    fn();

  std::vector<double> times_ms;
  times_ms.reserve(static_cast<std::size_t>(samples));
  for (int i = 0; i < samples; ++i)
  {
    const auto t0 = Clock::now();
    fn();
    const auto t1 = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() /
                      static_cast<double>(inner_iters);
    times_ms.push_back(ms);
  }

  std::sort(times_ms.begin(), times_ms.end());
  const std::size_t n = times_ms.size();
  const double median = (n % 2 == 1)
                            ? times_ms[n / 2]
                            : 0.5 * (times_ms[n / 2 - 1] + times_ms[n / 2]);
  const double mean = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / static_cast<double>(n);
  const std::size_t p95_idx = std::min(n - 1, static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
  const double p95 = times_ms[p95_idx];
  const double min_ms = times_ms.front();
  const double mpix = (median > 0.0)
                          ? (static_cast<double>(res.num_pixels()) / 1e6) / (median / 1e3)
                          : 0.0;

  return BenchResult{
      std::move(name),
      std::move(backend),
      res.width,
      res.height,
      triangles,
      median,
      mean,
      p95,
      min_ms,
      mpix,
      samples,
  };
}

void write_json_report(const std::string &path, const std::vector<BenchResult> &results)
{
  std::ofstream ofs(path);
  if (!ofs)
  {
    std::cerr << "Failed to open JSON output path: " << path << "\n";
    return;
  }

  ofs << "{\n";
  ofs << "  \"schema_version\": 1,\n";
  ofs << "  \"hardware_concurrency\": " << std::thread::hardware_concurrency() << ",\n";
  ofs << "  \"benchmarks\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i)
  {
    const auto &r = results[i];
    ofs << "    {\n";
    ofs << "      \"name\": \"" << r.name << "\",\n";
    ofs << "      \"backend\": \"" << r.backend << "\",\n";
    ofs << "      \"width\": " << r.width << ",\n";
    ofs << "      \"height\": " << r.height << ",\n";
    ofs << "      \"triangles\": " << r.triangles << ",\n";
    ofs << std::fixed << std::setprecision(4);
    ofs << "      \"median_ms\": " << r.median_ms << ",\n";
    ofs << "      \"mean_ms\": " << r.mean_ms << ",\n";
    ofs << "      \"p95_ms\": " << r.p95_ms << ",\n";
    ofs << "      \"min_ms\": " << r.min_ms << ",\n";
    ofs << "      \"mpix_per_s\": " << r.mpix_per_s << ",\n";
    ofs << "      \"samples\": " << r.samples << "\n";
    ofs << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n";
  ofs << "}\n";
}

void print_table(const std::vector<BenchResult> &results)
{
  std::cout << std::left << std::setw(34) << "Benchmark"
            << std::right << std::setw(12) << "Median(ms)"
            << std::setw(12) << "p95(ms)"
            << std::setw(12) << "Min(ms)"
            << std::setw(12) << "Mpix/s"
            << "\n";
  std::cout << std::string(82, '-') << "\n";
  std::cout << std::fixed;
  for (const auto &r : results)
  {
    std::cout << std::left << std::setw(34) << r.name
              << std::right << std::setprecision(3) << std::setw(12) << r.median_ms
              << std::setw(12) << r.p95_ms
              << std::setw(12) << r.min_ms
              << std::setprecision(1) << std::setw(12) << r.mpix_per_s
              << "\n";
  }
}

struct ProfileRow
{
  std::string name;
  double ms = 0.0;
};

void print_profile_table(std::string_view title, const std::vector<ProfileRow> &rows)
{
  double total_ms = 0.0;
  for (const auto &r : rows)
    total_ms += r.ms;

  std::cout << "\n[" << title << "]\n";
  std::cout << std::left << std::setw(28) << "Pass"
            << std::right << std::setw(12) << "Time(ms)"
            << std::setw(12) << "Time(us)"
            << std::setw(10) << "Share(%)"
            << "\n";
  std::cout << std::string(62, '-') << "\n";
  std::cout << std::fixed;
  for (const auto &r : rows)
  {
    const double pct = (total_ms > 0.0) ? (100.0 * r.ms / total_ms) : 0.0;
    std::cout << std::left << std::setw(28) << r.name
              << std::right << std::setprecision(3) << std::setw(12) << r.ms
              << std::setprecision(1) << std::setw(12) << (r.ms * 1000.0)
              << std::setprecision(1) << std::setw(10) << pct
              << "\n";
  }
  std::cout << std::string(62, '-') << "\n";
  std::cout << std::left << std::setw(28) << "TOTAL"
            << std::right << std::setprecision(3) << std::setw(12) << total_ms
            << std::setprecision(1) << std::setw(12) << (total_ms * 1000.0)
            << std::setprecision(1) << std::setw(10) << 100.0
            << "\n";
}

void run_profile_mode(const std::string &backend, int samples)
{
  auto scene_1k = make_grid_scene(24);
  constexpr Resolution res_256{256, 256};

  if (backend == "all" || backend == "cpu")
  {
    auto pos = scene_1k.positions;
    const VertexAttrView col_1k{scene_1k.colors, 3};
    const std::size_t n_pix = res_256.num_pixels();
    GeometryBuffer geom_256;
    ImageBuffer img_256, aa_256;
    std::vector<float> dL_d_aa(n_pix * 3, 0.001f);
    std::vector<float> dL_d_img(n_pix * 3, 0.0f);
    std::vector<float> dL_d_uv(n_pix * 2, 0.0f);
    std::vector<float> dL_d_w(pos.size() / 3, 0.0f);
    std::vector<float> dL_d_pos(pos.size(), 0.0f);
    Adam adam(pos.size(), {.lr = 1e-4f});

    std::vector<double> acc(7, 0.0);
    const int total_iters = std::max(5, samples);
    for (int it = -3; it < total_iters; ++it)
    {
      const MeshView m{pos, scene_1k.indices};
      auto t0 = Clock::now();
      (void)cpu::rasterize(m, scene_1k.mvp, res_256, geom_256);
      auto t1 = Clock::now();
      (void)cpu::interpolate(m, scene_1k.mvp, geom_256, col_1k, img_256);
      auto t2 = Clock::now();
      (void)cpu::antialias(m, scene_1k.mvp, geom_256, img_256, aa_256);
      auto t3 = Clock::now();
      std::fill(dL_d_uv.begin(), dL_d_uv.end(), 0.0f);
      std::fill(dL_d_w.begin(), dL_d_w.end(), 0.0f);
      std::fill(dL_d_pos.begin(), dL_d_pos.end(), 0.0f);
      (void)cpu::antialias_backward(m, scene_1k.mvp, geom_256, img_256, dL_d_aa, dL_d_img, dL_d_pos);
      auto t4 = Clock::now();
      (void)cpu::interpolate_backward(m, scene_1k.mvp, geom_256, col_1k, dL_d_img, {}, dL_d_uv, dL_d_w);
      auto t5 = Clock::now();
      (void)cpu::rasterize_backward(m, scene_1k.mvp, geom_256, {dL_d_uv, {}, dL_d_w}, dL_d_pos);
      auto t6 = Clock::now();
      (void)adam.step(pos, dL_d_pos);
      auto t7 = Clock::now();

      if (it >= 0)
      {
        acc[0] += std::chrono::duration<double, std::milli>(t1 - t0).count();
        acc[1] += std::chrono::duration<double, std::milli>(t2 - t1).count();
        acc[2] += std::chrono::duration<double, std::milli>(t3 - t2).count();
        acc[3] += std::chrono::duration<double, std::milli>(t4 - t3).count();
        acc[4] += std::chrono::duration<double, std::milli>(t5 - t4).count();
        acc[5] += std::chrono::duration<double, std::milli>(t6 - t5).count();
        acc[6] += std::chrono::duration<double, std::milli>(t7 - t6).count();
      }
    }

    const double inv = 1.0 / static_cast<double>(total_iters);
    print_profile_table(
        "CPU Per-Stage Breakdown: cpu/opt_step_256_1k",
        {
            {"cpu::rasterize", acc[0] * inv},
            {"cpu::interpolate", acc[1] * inv},
            {"cpu::antialias", acc[2] * inv},
            {"cpu::antialias_backward", acc[3] * inv},
            {"cpu::interpolate_backward", acc[4] * inv},
            {"cpu::rasterize_backward", acc[5] * inv},
            {"Adam::step", acc[6] * inv},
        });
  }

#ifdef BARYGRAD_HAS_D3D12
  if (backend == "all" || backend == "d3d12")
  {
    auto ctx_res = d3d12::Context::create();
    if (!ctx_res)
    {
      std::cerr << "Skipping D3D12 profiling: " << ctx_res.error().message << "\n";
      return;
    }
    auto &ctx = *ctx_res;

    auto profile_opt = [&](std::string_view label, const SyntheticScene &sc, Resolution res, int iters)
    {
      auto opt_res = d3d12::Optimizer::create(ctx, res, 3);
      if (!opt_res)
      {
        std::cerr << "Optimizer::create failed for " << label << ": " << opt_res.error().message << "\n";
        return;
      }
      auto &opt = *opt_res;
      const MeshView mesh{sc.positions, sc.indices};
      const VertexAttrView col{sc.colors, 3};
      std::vector<float> target(res.num_pixels() * 3, 0.5f);
      (void)opt.set_scene(mesh, col, sc.mvp);
      (void)opt.set_target_image(target);
      (void)opt.run(3, 1e-4f); // Warmup GPU clocks and caches
      auto prof = opt.profile(iters, 1e-4f);
      if (!prof)
      {
        std::cerr << "Optimizer::profile failed for " << label << ": " << prof.error().message << "\n";
        return;
      }
      std::vector<ProfileRow> rows;
      rows.reserve(prof->size());
      for (const auto &p : *prof)
        rows.push_back(ProfileRow{p.name, p.gpu_ms});
      print_profile_table(label, rows);
    };

    {
      auto scene_10k = make_grid_scene(72);
      profile_opt("D3D12 GPU Timestamp Breakdown: 512x512 / 10k tris", scene_10k, {512, 512}, 20);
    }
    {
      auto scene_50k = make_grid_scene(160);
      profile_opt("D3D12 GPU Timestamp Breakdown: 1920x1080 / 50k tris", scene_50k, {1920, 1080}, 10);
    }
    {
      auto scene_1m = make_grid_scene(708); // ~1.00M tris, 502k verts
      profile_opt("D3D12 GPU Timestamp Breakdown: 1920x1080 / 1M tris", scene_1m, {1920, 1080}, 5);
    }
    {
      auto scene_8m = make_grid_scene(2000); // 8.00M tris, 4.00M verts
      profile_opt("D3D12 GPU Timestamp Breakdown: 1920x1080 / 8M tris", scene_8m, {1920, 1080}, 3);
    }
  }
#endif
}

void run_elastic_scale_bench()
{
#ifdef BARYGRAD_HAS_D3D12
  constexpr std::array<int, 5> kGridNs{31, 99, 315, 999, 3161}; // 1k, 10k, 100k, 1M, 10M verts
  std::cout << "\n[Elastic Filter 1K -> 10M Scaling & Accuracy Comparison]\n";
  std::cout << std::left << std::setw(26) << "Case"
            << std::right << std::setw(10) << "Verts"
            << std::setw(11) << "Build(ms)"
            << std::setw(11) << "Eval(ms)"
            << std::setw(11) << "Total(ms)"
            << std::setw(10) << "VRAM(MB)"
            << std::setw(11) << "RelL2"
            << std::setw(11) << "RelMax"
            << "\n";
  std::cout << std::string(101, '-') << "\n";

  auto rel_errors = [](std::span<const float> approx, std::span<const float> ref) -> std::pair<double, double>
  {
    double diff2 = 0.0, ref2 = 0.0, max_d = 0.0, max_r = 0.0;
    for (std::size_t i = 0; i < approx.size(); ++i)
    {
      const double d = static_cast<double>(approx[i]) - static_cast<double>(ref[i]);
      const double r = static_cast<double>(ref[i]);
      diff2 += d * d;
      ref2 += r * r;
      max_d = std::max(max_d, std::abs(d));
      max_r = std::max(max_r, std::abs(r));
    }
    const double l2 = (ref2 > 0.0) ? std::sqrt(diff2 / ref2) : 0.0;
    const double mx = (max_r > 0.0) ? (max_d / max_r) : 0.0;
    return {l2, mx};
  };

  auto ctx_res = d3d12::Context::create();
  if (!ctx_res)
  {
    std::cerr << "D3D12 unavailable: " << ctx_res.error().message << "\n";
    return;
  }
  auto &ctx = *ctx_res;
  if (ctx.is_warp())
  {
    std::cout << "Skipping 10M D3D12 scale bench on WARP adapter.\n";
    return;
  }

  auto gf_res = d3d12::GpuElasticFilter::create(ctx);
  if (!gf_res)
  {
    std::cerr << "GpuElasticFilter::create failed: " << gf_res.error().message << "\n";
    return;
  }
  auto &gf = *gf_res;

  for (int gn : kGridNs)
  {
    const int side = gn + 1;
    const std::size_t nv = static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
    std::vector<float> pos(nv * 3);
    std::vector<float> rhs(nv * 3);
    for (int y = 0; y < side; ++y)
    {
      const float fy = static_cast<float>(y) / static_cast<float>(gn);
      for (int x = 0; x < side; ++x)
      {
        const float fx = static_cast<float>(x) / static_cast<float>(gn);
        const std::size_t vi = static_cast<std::size_t>(y * side + x);
        pos[3 * vi + 0] = -0.85f + 1.70f * fx;
        pos[3 * vi + 1] = -0.85f + 1.70f * fy;
        pos[3 * vi + 2] = 0.25f * std::sin(fx * 6.283185f) * std::cos(fy * 6.283185f);
        rhs[3 * vi + 0] = std::sin(fx * 3.14159f + fy);
        rhs[3 * vi + 1] = std::cos(fy * 4.0f - fx);
        rhs[3 * vi + 2] = 0.5f * (fx - fy);
      }
    }

    auto d_pos = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(pos));
    auto d_rhs = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(rhs));
    auto d_lhs = d3d12::DeviceBuffer::create(ctx, nv * 3ULL * sizeof(float));
    if (!d_pos || !d_rhs || !d_lhs)
    {
      std::cerr << "Allocation failed at nv=" << nv << "\n";
      break;
    }

    // Exact ground-truth on 256 strided sample vertices
    constexpr std::size_t kSample = 256;
    std::vector<std::size_t> sample_idx(kSample);
    std::vector<float> sample_qpos(kSample * 3);
    for (std::size_t s = 0; s < kSample; ++s)
    {
      const std::size_t vi = (s * nv) / kSample;
      sample_idx[s] = vi;
      sample_qpos[3 * s + 0] = pos[3 * vi + 0];
      sample_qpos[3 * s + 1] = pos[3 * vi + 1];
      sample_qpos[3 * s + 2] = pos[3 * vi + 2];
    }
    auto d_sq = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sample_qpos));
    auto d_sref = d3d12::DeviceBuffer::create(ctx, kSample * 3ULL * sizeof(float));
    std::vector<float> ref_vals(kSample * 3);
    if (d_sq && d_sref)
    {
      ElasticFilterOptions brute{};
      brute.enabled = true;
      brute.method = ElasticFilterMethod::BruteForce;
      brute.fixed_radius = 0.05f;
      (void)d3d12::elastic_filter_gpu(ctx, nv, *d_pos, kSample, *d_sq, *d_rhs, *d_sref, brute);
      (void)d_sref->download(ctx, std::span<float>(ref_vals));
    }

    auto bench_variant = [&](std::string_view label, ElasticFilterMethod m, uint32_t order, uint32_t rebuild_iv)
    {
      ElasticFilterOptions ef{};
      ef.enabled = true;
      ef.method = m;
      ef.theta = 0.5f;
      ef.fixed_radius = 0.05f;
      ef.multipole_order = order;
      ef.rebuild_interval = rebuild_iv;

      gf.invalidate_topology();
      // Warmup / initial topology build
      const auto t_b0 = Clock::now();
      (void)gf.apply_gpu(ctx, nv, *d_pos, *d_rhs, *d_lhs, ef);
      const auto t_b1 = Clock::now();
      const double full_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();

      // Measure reuse (refit + eval) if rebuild_iv > 1, else 2nd full run
      double reuse_ms = full_ms;
      if (rebuild_iv > 1)
      {
        const auto t_r0 = Clock::now();
        (void)gf.apply_gpu(ctx, nv, *d_pos, *d_rhs, *d_lhs, ef);
        const auto t_r1 = Clock::now();
        reuse_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
      }
      else
      {
        const auto t_r0 = Clock::now();
        (void)gf.apply_gpu(ctx, nv, *d_pos, *d_rhs, *d_lhs, ef);
        const auto t_r1 = Clock::now();
        reuse_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();
      }

      std::vector<float> sample_approx(kSample * 3);
      std::vector<float> all_lhs;
      if (nv <= 100'000)
      {
        all_lhs.resize(nv * 3);
        (void)d_lhs->download(ctx, std::span<float>(all_lhs));
        for (std::size_t s = 0; s < kSample; ++s)
          for (int d = 0; d < 3; ++d)
            sample_approx[3 * s + d] = all_lhs[3 * sample_idx[s] + d];
      }
      else
      {
        // Partial verification download via apply_gpu onto sample_qpos
        ElasticFilterOptions ef_q = ef;
        ef_q.rebuild_interval = 1;
        if (d_sq && d_sref)
        {
          (void)gf.apply_gpu(ctx, nv, *d_pos, kSample, *d_sq, *d_rhs, *d_sref, ef_q);
          (void)d_sref->download(ctx, std::span<float>(sample_approx));
        }
      }
      const auto [l2, mx] = rel_errors(sample_approx, ref_vals);
      const auto st = gf.stats();
      const double vram_mb = static_cast<double>(st.workspace_bytes + nv * 36ULL) / (1024.0 * 1024.0);
      const double eval_ms = (rebuild_iv > 1) ? reuse_ms : full_ms;
      const double build_ms = (rebuild_iv > 1) ? std::max(0.0, full_ms - reuse_ms) : 0.0;
      std::cout << std::left << std::setw(26) << label
                << std::right << std::setw(10) << nv
                << std::fixed << std::setprecision(2)
                << std::setw(11) << build_ms
                << std::setw(11) << eval_ms
                << std::setw(11) << (rebuild_iv > 1 ? reuse_ms : full_ms)
                << std::setw(10) << vram_mb
                << std::scientific << std::setprecision(2)
                << std::setw(11) << l2
                << std::setw(11) << mx
                << "\n";
    };

    bench_variant("d3d12/bh_order1", ElasticFilterMethod::BarnesHut, 1, 1);
    bench_variant("d3d12/bh_order2", ElasticFilterMethod::BarnesHut, 2, 1);
    bench_variant("d3d12/fmm_order2", ElasticFilterMethod::FastMultipole, 2, 1);
    bench_variant("d3d12/fmm_topo_reuse", ElasticFilterMethod::FastMultipole, 2, 100);
  }
#else
  std::cout << "\n[Elastic Filter 1K -> 10M Scaling & Accuracy Comparison] Skipped (D3D12 disabled).\n";
#endif
}

template <typename Fn>
double median_wall_ms(int warmup, int samples, Fn &&fn)
{
  for (int i = 0; i < warmup; ++i)
    fn();
  std::vector<double> t;
  t.reserve(static_cast<std::size_t>(samples));
  for (int i = 0; i < samples; ++i)
  {
    const auto a = Clock::now();
    fn();
    const auto b = Clock::now();
    t.push_back(std::chrono::duration<double, std::milli>(b - a).count());
  }
  std::sort(t.begin(), t.end());
  return (t.size() % 2 == 1) ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
}

void run_extended_profile_mode(const std::string &backend, int samples)
{
  const int n_rep = std::max(3, samples / 2);
  if (backend == "all" || backend == "cpu")
  {
    std::cout << "\n=== CPU Standalone Primitive Profile ===\n";
    auto s10k = make_grid_scene(72);
    constexpr Resolution res512{512, 512};
    const MeshView m10k{s10k.positions, s10k.indices};
    const VertexAttrView c10k{s10k.colors, 3};
    GeometryBuffer geom;
    ImageBuffer img, aa;
    (void)cpu::rasterize(m10k, s10k.mvp, res512, geom);
    (void)cpu::interpolate(m10k, s10k.mvp, geom, c10k, img);
    std::vector<float> d_aa(res512.num_pixels() * 3, 0.01f);
    std::vector<float> d_img(res512.num_pixels() * 3, 0.01f);
    std::vector<float> d_pos(s10k.positions.size(), 0.0f);
    std::vector<float> d_attr(s10k.colors.size(), 0.0f);
    VertexAttrGradView attr_grad{d_attr, 3};

    auto print_cpu = [](const char *name, double ms)
    {
      std::cout << "  " << std::left << std::setw(36) << name << std::right << std::fixed << std::setprecision(3) << ms << " ms\n";
    };
    print_cpu("cpu/rasterize_512_10k", median_wall_ms(2, n_rep, [&]() { (void)cpu::rasterize(m10k, s10k.mvp, res512, geom); }));
    print_cpu("cpu/interpolate_512_10k", median_wall_ms(2, n_rep, [&]() { (void)cpu::interpolate(m10k, s10k.mvp, geom, c10k, img); }));
    print_cpu("cpu/antialias_512_10k", median_wall_ms(2, n_rep, [&]() { (void)cpu::antialias(m10k, s10k.mvp, geom, img, aa); }));
    print_cpu("cpu/antialias_bwd_512_10k", median_wall_ms(2, n_rep, [&]() {
      std::fill(d_pos.begin(), d_pos.end(), 0.0f);
      (void)cpu::antialias_backward(m10k, s10k.mvp, geom, img, d_aa, d_img, d_pos);
    }));
    print_cpu("cpu/interp_raster_bwd_512_10k", median_wall_ms(2, n_rep, [&]() {
      std::fill(d_pos.begin(), d_pos.end(), 0.0f);
      std::fill(d_attr.begin(), d_attr.end(), 0.0f);
      (void)cpu::interpolate_rasterize_backward(m10k, s10k.mvp, geom, c10k, d_img, d_pos, attr_grad);
    }));

    auto s100k = make_grid_scene(223); // 99,458 tris, 50,176 verts
    const MeshView m100k{s100k.positions, s100k.indices};
    std::vector<float> nrms(m100k.num_triangles() * 3, 0.0f);
    std::vector<float> d_nrms(m100k.num_triangles() * 3, 0.01f);
    std::vector<float> d_pos_100k(s100k.positions.size(), 0.0f);
    print_cpu("cpu/tri_normals_fwd_100k", median_wall_ms(1, 5, [&]() { (void)cpu::tri_normals(m100k, nrms); }));
    print_cpu("cpu/tri_normals_bwd_100k", median_wall_ms(1, 5, [&]() {
      std::fill(d_pos_100k.begin(), d_pos_100k.end(), 0.0f);
      (void)cpu::tri_normals_backward(m100k, d_nrms, d_pos_100k);
    }));

    auto s_ef_10k = make_grid_scene(99);
    std::vector<float> lhs10k(s_ef_10k.positions.size(), 0.0f);
    cpu::ElasticFilter ef10k;
    ElasticFilterOptions efo{};
    efo.enabled = true;
    efo.method = ElasticFilterMethod::FastMultipole;
    efo.rebuild_interval = 1;
    print_cpu("cpu/elastic_fmm_10k_rebuild", median_wall_ms(1, 5, [&]() {
      ef10k.invalidate_topology();
      (void)ef10k.apply(s_ef_10k.positions, s_ef_10k.colors, lhs10k, efo);
    }));
    efo.rebuild_interval = 100;
    (void)ef10k.apply(s_ef_10k.positions, s_ef_10k.colors, lhs10k, efo);
    print_cpu("cpu/elastic_fmm_10k_reuse", median_wall_ms(1, 5, [&]() {
      (void)ef10k.apply(s_ef_10k.positions, s_ef_10k.colors, lhs10k, efo);
    }));

    auto s_ef_100k = make_grid_scene(315);
    std::vector<float> lhs100k(s_ef_100k.positions.size(), 0.0f);
    cpu::ElasticFilter ef100k;
    efo.rebuild_interval = 1;
    print_cpu("cpu/elastic_fmm_100k_rebuild", median_wall_ms(1, 3, [&]() {
      ef100k.invalidate_topology();
      (void)ef100k.apply(s_ef_100k.positions, s_ef_100k.colors, lhs100k, efo);
    }));
    efo.rebuild_interval = 100;
    (void)ef100k.apply(s_ef_100k.positions, s_ef_100k.colors, lhs100k, efo);
    print_cpu("cpu/elastic_fmm_100k_reuse", median_wall_ms(1, 3, [&]() {
      (void)ef100k.apply(s_ef_100k.positions, s_ef_100k.colors, lhs100k, efo);
    }));
  }

#ifdef BARYGRAD_HAS_D3D12
  if (backend == "all" || backend == "d3d12")
  {
    auto ctx_res = d3d12::Context::create();
    if (ctx_res)
    {
      auto &ctx = *ctx_res;
      ctx.set_profiling_enabled(true);
      std::cout << "\n=== D3D12 Standalone Primitive Profile (GPU Timestamp vs Wall) ===\n";

      auto print_gpu_prof = [&](const char *name, auto &&fn, int iters = 5)
      {
        fn();
        std::vector<double> wall_s, gpu_s;
        d3d12::Context::GpuSubmitProfile sample_prof;
        for (int i = 0; i < iters; ++i)
        {
          const auto t0 = Clock::now();
          fn();
          const auto t1 = Clock::now();
          wall_s.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
          const auto &p = ctx.last_submit_profile();
          gpu_s.push_back(p.gpu_total_ms);
          if (i == iters / 2)
            sample_prof = p;
        }
        std::sort(wall_s.begin(), wall_s.end());
        std::sort(gpu_s.begin(), gpu_s.end());
        std::cout << "  " << std::left << std::setw(34) << name
                  << " wall=" << std::right << std::fixed << std::setprecision(3) << wall_s[wall_s.size() / 2]
                  << " ms  gpu=" << gpu_s[gpu_s.size() / 2] << " ms\n";
        if (!sample_prof.dispatches.empty())
        {
          std::vector<std::pair<std::string, double>> grouped;
          for (const auto &d : sample_prof.dispatches)
          {
            auto it = std::find_if(grouped.begin(), grouped.end(), [&](const auto &kv) { return kv.first == d.name; });
            if (it == grouped.end())
              grouped.emplace_back(d.name, d.gpu_ms);
            else
              it->second += d.gpu_ms;
          }
          for (const auto &kv : grouped)
            std::cout << "      dispatch[" << kv.first << "] = " << std::setprecision(3) << kv.second << " ms\n";
        }
      };

      constexpr Resolution res1080{1920, 1080};
      auto s500k = make_grid_scene(512); // 524,288 tris, 263,169 verts
      auto d_pos = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(s500k.positions));
      auto d_idx = d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(s500k.indices));
      auto d_col = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(s500k.colors));
      const std::size_t np1080 = res1080.num_pixels();
      auto d_geom = d3d12::DeviceBuffer::create(ctx, np1080 * sizeof(GeometryPixel));
      auto d_img = d3d12::DeviceBuffer::create(ctx, np1080 * 3ULL * sizeof(float));
      std::vector<float> h_ones(np1080 * 3ULL, 0.01f);
      auto d_grad_in = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(h_ones));
      auto d_d_img = d3d12::DeviceBuffer::create(ctx, np1080 * 3ULL * sizeof(float));
      auto d_d_pos = d3d12::DeviceBuffer::create(ctx, s500k.positions.size() * sizeof(float));
      auto d_d_col = d3d12::DeviceBuffer::create(ctx, s500k.colors.size() * sizeof(float));
      if (d_pos && d_idx && d_col && d_geom && d_img && d_grad_in && d_d_img && d_d_pos && d_d_col)
      {
        const d3d12::GpuMeshView gm{&*d_pos, &*d_idx, s500k.positions.size() / 3, s500k.indices.size() / 3};
        RasterizeOptions ropts{};
        ropts.clip_near_plane = true;
        print_gpu_prof("d3d12/rasterize_1080p_500k_clip", [&]() {
          (void)d3d12::rasterize_gpu(ctx, gm, s500k.mvp, res1080, *d_geom, nullptr, ropts);
        });
        (void)d3d12::interpolate_gpu(ctx, gm, s500k.mvp, res1080, *d_geom, *d_col, 3, *d_img, 0.0f, ropts);
        print_gpu_prof("d3d12/interp_rast_bwd_1080p_500k", [&]() {
          (void)d3d12::interpolate_rasterize_backward_gpu(ctx, gm, s500k.mvp, res1080, *d_geom, *d_col, 3, *d_grad_in, &*d_d_pos, &*d_d_col, nullptr, ropts);
        });
        print_gpu_prof("d3d12/antialias_bwd_1080p_500k", [&]() {
          (void)d3d12::antialias_backward_gpu(ctx, gm, s500k.mvp, res1080, *d_geom, *d_img, 3, *d_grad_in, *d_d_img, *d_d_pos, AntialiasMode::AnalyticalBlend, ropts);
        });
        print_gpu_prof("d3d12/edgegrad_bwd_1080p_500k", [&]() {
          (void)d3d12::antialias_backward_gpu(ctx, gm, s500k.mvp, res1080, *d_geom, *d_img, 3, *d_grad_in, *d_d_img, *d_d_pos, AntialiasMode::EdgeGradPassthrough, ropts);
        });
      }

      // High-contention texture_bwd (512x512 -> 64x64)
      {
        constexpr Resolution res512{512, 512};
        constexpr Resolution tex64{64, 64};
        std::vector<float> h_tex(tex64.num_pixels() * 3ULL, 0.5f);
        std::vector<float> h_uv(res512.num_pixels() * 2ULL, 0.25f);
        std::vector<float> h_g(res512.num_pixels() * 3ULL, 0.01f);
        auto dt = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(h_tex));
        auto duv = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(h_uv));
        auto dg_s = d3d12::DeviceBuffer::create(ctx, res512.num_pixels() * sizeof(GeometryPixel));
        auto gi = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(h_g));
        auto ddt = d3d12::DeviceBuffer::create(ctx, h_tex.size() * sizeof(float));
        auto dduv = d3d12::DeviceBuffer::create(ctx, h_uv.size() * sizeof(float));
        auto s10k = make_grid_scene(72);
        auto p10k = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(s10k.positions));
        auto i10k = d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(s10k.indices));
        if (dt && duv && dg_s && gi && ddt && dduv && p10k && i10k)
        {
          const d3d12::GpuMeshView gm10k{&*p10k, &*i10k, s10k.positions.size() / 3, s10k.indices.size() / 3};
          (void)d3d12::rasterize_gpu(ctx, gm10k, s10k.mvp, res512, *dg_s);
          TextureOptions topts{};
          print_gpu_prof("d3d12/texture_bwd_512_to_64", [&]() {
            (void)d3d12::texture_backward_gpu(ctx, *dt, tex64, 3, *duv, res512, *dg_s, *gi, &*ddt, &*dduv, topts);
          });
        }
      }

      // tri_normals 1M
      {
        auto s1m = make_grid_scene(708); // ~1.00M tris
        auto p1m = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(s1m.positions));
        auto i1m = d3d12::DeviceBuffer::from_span(ctx, std::span<const uint32_t>(s1m.indices));
        const std::size_t nt = s1m.indices.size() / 3;
        auto n1m = d3d12::DeviceBuffer::create(ctx, nt * 3ULL * sizeof(float));
        std::vector<float> dn(nt * 3ULL, 0.01f);
        auto dn1m = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(dn));
        auto dp1m = d3d12::DeviceBuffer::create(ctx, s1m.positions.size() * sizeof(float));
        if (p1m && i1m && n1m && dn1m && dp1m)
        {
          const d3d12::GpuMeshView gm1m{&*p1m, &*i1m, s1m.positions.size() / 3, nt};
          print_gpu_prof("d3d12/tri_normals_fwd_1m", [&]() { (void)d3d12::tri_normals_gpu(ctx, gm1m, *n1m); });
          print_gpu_prof("d3d12/tri_normals_bwd_1m", [&]() { (void)d3d12::tri_normals_backward_gpu(ctx, gm1m, *dn1m, *dp1m); });
        }
      }

      if (!ctx.is_warp())
      {
        auto gf = d3d12::GpuElasticFilter::create(ctx);
        if (gf)
        {
          for (int gn : {315, 999})
          {
            auto sc = make_grid_scene(gn);
            const std::size_t nv = sc.positions.size() / 3;
            auto dp = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.positions));
            auto dr = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.colors));
            auto dl = d3d12::DeviceBuffer::create(ctx, sc.positions.size() * sizeof(float));
            if (dp && dr && dl)
            {
              ElasticFilterOptions efo{};
              efo.enabled = true;
              efo.method = ElasticFilterMethod::FastMultipole;
              efo.rebuild_interval = 1;
              const char *lbl_r = (gn == 315) ? "d3d12/elastic_fmm_100k_rebuild" : "d3d12/elastic_fmm_1m_rebuild";
              const char *lbl_u = (gn == 315) ? "d3d12/elastic_fmm_100k_reuse" : "d3d12/elastic_fmm_1m_reuse";
              print_gpu_prof(lbl_r, [&]() {
                gf->invalidate_topology();
                (void)gf->apply_gpu(ctx, nv, *dp, *dr, *dl, efo);
              }, 3);
              efo.rebuild_interval = 100;
              (void)gf->apply_gpu(ctx, nv, *dp, *dr, *dl, efo);
              print_gpu_prof(lbl_u, [&]() { (void)gf->apply_gpu(ctx, nv, *dp, *dr, *dl, efo); }, 3);
            }
          }
        }
      }
      ctx.set_profiling_enabled(false);
    }
  }
#endif
}

} // namespace

int main(int argc, char **argv)
{
  std::string json_path;
  std::string filter;
  std::string backend = "all";
  int warmup = 3;
  int samples = 15;
  bool profile_mode = false;
  bool elastic_scale_mode = false;

  for (int i = 1; i < argc; ++i)
  {
    const std::string_view arg = argv[i];
    if (arg == "--json" && i + 1 < argc)
      json_path = argv[++i];
    else if (arg == "--filter" && i + 1 < argc)
      filter = argv[++i];
    else if (arg == "--backend" && i + 1 < argc)
      backend = argv[++i];
    else if (arg == "--warmup" && i + 1 < argc)
      warmup = std::max(0, std::stoi(argv[++i]));
    else if (arg == "--samples" && i + 1 < argc)
      samples = std::max(1, std::stoi(argv[++i]));
    else if (arg == "--profile")
      profile_mode = true;
    else if (arg == "--elastic-scale")
      elastic_scale_mode = true;
    else if (arg == "--help" || arg == "-h")
    {
      std::cout << "Usage: barygrad_bench [--backend all|cpu|d3d12] [--filter substr] "
                   "[--warmup N] [--samples N] [--json out.json] [--profile] [--elastic-scale]\n";
      return 0;
    }
  }

  if (elastic_scale_mode)
  {
    run_elastic_scale_bench();
    return 0;
  }

  if (profile_mode)
  {
    run_profile_mode(backend, samples);
    run_extended_profile_mode(backend, samples);
    return 0;
  }

  auto should_run = [&](std::string_view name, std::string_view be) -> bool
  {
    if (backend != "all" && backend != be)
      return false;
    if (!filter.empty() && name.find(filter) == std::string_view::npos)
      return false;
    return true;
  };

  // Scenes: ~1.1k tris (24x24 grid) and ~10.4k tris (72x72 grid)
  auto scene_1k = make_grid_scene(24);
  auto scene_10k = make_grid_scene(72);

  constexpr Resolution res_256{256, 256};
  constexpr Resolution res_512{512, 512};

  std::vector<BenchResult> results;

  // ── CPU Benchmarks ────────────────────────────────────────────────────────
  if (backend == "all" || backend == "cpu")
  {
    const MeshView mesh_1k{scene_1k.positions, scene_1k.indices};
    const MeshView mesh_10k{scene_10k.positions, scene_10k.indices};
    const VertexAttrView col_1k{scene_1k.colors, 3};
    const VertexAttrView col_10k{scene_10k.colors, 3};
    const VertexAttrView uv_10k{scene_10k.uvs, 2};
    const TextureView tex_10k{scene_10k.tex_data, scene_10k.tex_res, 3};

    GeometryBuffer geom_256, geom_512;
    ImageBuffer img_256, img_512, uv_img_512, tex_out_512, aa_256, aa_512;

    (void)cpu::rasterize(mesh_1k, scene_1k.mvp, res_256, geom_256);
    (void)cpu::interpolate(mesh_1k, scene_1k.mvp, geom_256, col_1k, img_256);
    (void)cpu::rasterize(mesh_10k, scene_10k.mvp, res_512, geom_512);
    (void)cpu::interpolate(mesh_10k, scene_10k.mvp, geom_512, col_10k, img_512);
    (void)cpu::interpolate(mesh_10k, scene_10k.mvp, geom_512, uv_10k, uv_img_512);

    if (should_run("cpu/rasterize_256_1k", "cpu"))
    {
      results.push_back(measure_case(
          "cpu/rasterize_256_1k", "cpu", res_256, mesh_1k.num_triangles(), warmup, samples, 1,
          [&]() { (void)cpu::rasterize(mesh_1k, scene_1k.mvp, res_256, geom_256); }));
    }

    if (should_run("cpu/rasterize_512_10k", "cpu"))
    {
      results.push_back(measure_case(
          "cpu/rasterize_512_10k", "cpu", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
          [&]() { (void)cpu::rasterize(mesh_10k, scene_10k.mvp, res_512, geom_512); }));
    }

    if (should_run("cpu/interpolate_512_10k", "cpu"))
    {
      results.push_back(measure_case(
          "cpu/interpolate_512_10k", "cpu", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
          [&]() { (void)cpu::interpolate(mesh_10k, scene_10k.mvp, geom_512, col_10k, img_512); }));
    }

    if (should_run("cpu/texture_512_bilinear", "cpu"))
    {
      TextureOptions opts{};
      results.push_back(measure_case(
          "cpu/texture_512_bilinear", "cpu", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
          [&]() { (void)cpu::texture(tex_10k, uv_img_512, geom_512, tex_out_512, opts); }));
    }

    if (should_run("cpu/antialias_512_10k", "cpu"))
    {
      results.push_back(measure_case(
          "cpu/antialias_512_10k", "cpu", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
          [&]() { (void)cpu::antialias(mesh_10k, scene_10k.mvp, geom_512, img_512, aa_512); }));
    }

    if (should_run("cpu/backward_256_1k", "cpu"))
    {
      const std::size_t n_pix = res_256.num_pixels();
      std::vector<float> dL_d_aa(n_pix * 3, 0.01f);
      std::vector<float> dL_d_img(n_pix * 3, 0.0f);
      std::vector<float> dL_d_uv(n_pix * 2, 0.0f);
      std::vector<float> dL_d_depth(n_pix, 0.01f);
      std::vector<float> dL_d_w(mesh_1k.num_vertices(), 0.0f);
      std::vector<float> dL_d_pos(scene_1k.positions.size(), 0.0f);

      results.push_back(measure_case(
          "cpu/backward_256_1k", "cpu", res_256, mesh_1k.num_triangles(), warmup, samples, 1,
          [&]()
          {
            std::fill(dL_d_uv.begin(), dL_d_uv.end(), 0.0f);
            std::fill(dL_d_w.begin(), dL_d_w.end(), 0.0f);
            std::fill(dL_d_pos.begin(), dL_d_pos.end(), 0.0f);
            (void)cpu::antialias_backward(mesh_1k, scene_1k.mvp, geom_256, img_256, dL_d_aa, dL_d_img, dL_d_pos);
            (void)cpu::interpolate_backward(mesh_1k, scene_1k.mvp, geom_256, col_1k, dL_d_img, {}, dL_d_uv, dL_d_w);
            (void)cpu::rasterize_backward(mesh_1k, scene_1k.mvp, geom_256, {dL_d_uv, dL_d_depth, dL_d_w}, dL_d_pos);
          }));
    }

    if (should_run("cpu/opt_step_256_1k", "cpu"))
    {
      auto pos = scene_1k.positions;
      const std::size_t n_pix = res_256.num_pixels();
      std::vector<float> dL_d_aa(n_pix * 3, 0.001f);
      std::vector<float> dL_d_img(n_pix * 3, 0.0f);
      std::vector<float> dL_d_uv(n_pix * 2, 0.0f);
      std::vector<float> dL_d_w(mesh_1k.num_vertices(), 0.0f);
      std::vector<float> dL_d_pos(pos.size(), 0.0f);
      Adam adam(pos.size(), {.lr = 1e-4f});

      results.push_back(measure_case(
          "cpu/opt_step_256_1k", "cpu", res_256, mesh_1k.num_triangles(), warmup, samples, 1,
          [&]()
          {
            const MeshView m{pos, scene_1k.indices};
            (void)cpu::rasterize(m, scene_1k.mvp, res_256, geom_256);
            (void)cpu::interpolate(m, scene_1k.mvp, geom_256, col_1k, img_256);
            (void)cpu::antialias(m, scene_1k.mvp, geom_256, img_256, aa_256);
            std::fill(dL_d_uv.begin(), dL_d_uv.end(), 0.0f);
            std::fill(dL_d_w.begin(), dL_d_w.end(), 0.0f);
            std::fill(dL_d_pos.begin(), dL_d_pos.end(), 0.0f);
            (void)cpu::antialias_backward(m, scene_1k.mvp, geom_256, img_256, dL_d_aa, dL_d_img, dL_d_pos);
            (void)cpu::interpolate_backward(m, scene_1k.mvp, geom_256, col_1k, dL_d_img, {}, dL_d_uv, dL_d_w);
            (void)cpu::rasterize_backward(m, scene_1k.mvp, geom_256, {dL_d_uv, {}, dL_d_w}, dL_d_pos);
            (void)adam.step(pos, dL_d_pos);
          }));
    }

    if (should_run("cpu/elastic_filter_1k", "cpu"))
    {
      auto ef_1k = make_grid_scene(31); // 1,024 vertices
      std::vector<float> lhs(ef_1k.positions.size(), 0.0f);
      ElasticFilterOptions ef{};
      ef.enabled = true;
      ef.method = ElasticFilterMethod::BruteForce;
      results.push_back(measure_case(
          "cpu/elastic_filter_1k", "cpu", res_256, ef_1k.indices.size() / 3, warmup, samples, 1,
          [&]() { (void)cpu::elastic_filter(ef_1k.positions, ef_1k.colors, lhs, ef); }));
    }

    if (should_run("cpu/elastic_filter_10k", "cpu"))
    {
      auto ef_10k = make_grid_scene(99); // 10,000 vertices
      std::vector<float> lhs(ef_10k.positions.size(), 0.0f);
      ElasticFilterOptions ef{};
      ef.enabled = true;
      ef.method = ElasticFilterMethod::BruteForce;
      results.push_back(measure_case(
          "cpu/elastic_filter_10k", "cpu", res_512, ef_10k.indices.size() / 3, 1, std::max(3, samples / 5), 1,
          [&]() { (void)cpu::elastic_filter(ef_10k.positions, ef_10k.colors, lhs, ef); }));
    }

    if (should_run("cpu/elastic_fmm_10k", "cpu"))
    {
      auto ef_10k = make_grid_scene(99); // 10,000 vertices
      std::vector<float> lhs(ef_10k.positions.size(), 0.0f);
      ElasticFilterOptions ef{};
      ef.enabled = true;
      ef.method = ElasticFilterMethod::FastMultipole;
      cpu::ElasticFilter filt;
      results.push_back(measure_case(
          "cpu/elastic_fmm_10k", "cpu", res_512, ef_10k.indices.size() / 3, 1, std::max(3, samples / 3), 1,
          [&]() { (void)filt.apply(ef_10k.positions, ef_10k.colors, lhs, ef); }));
    }

    if (should_run("cpu/elastic_fmm_100k", "cpu"))
    {
      auto ef_100k = make_grid_scene(315); // ~100k vertices
      std::vector<float> lhs(ef_100k.positions.size(), 0.0f);
      ElasticFilterOptions ef{};
      ef.enabled = true;
      ef.method = ElasticFilterMethod::FastMultipole;
      cpu::ElasticFilter filt;
      results.push_back(measure_case(
          "cpu/elastic_fmm_100k", "cpu", res_512, ef_100k.indices.size() / 3, 1, 3, 1,
          [&]() { (void)filt.apply(ef_100k.positions, ef_100k.colors, lhs, ef); }));
    }
  }

  // ── D3D12 Benchmarks (Windows only) ───────────────────────────────────────
#ifdef BARYGRAD_HAS_D3D12
  if (backend == "all" || backend == "d3d12")
  {
    auto ctx_res = d3d12::Context::create();
    if (!ctx_res)
    {
      std::cerr << "Skipping D3D12 benchmarks: " << ctx_res.error().message << "\n";
    }
    else
    {
      auto &ctx = *ctx_res;
      const MeshView mesh_1k{scene_1k.positions, scene_1k.indices};
      const MeshView mesh_10k{scene_10k.positions, scene_10k.indices};
      const VertexAttrView col_1k{scene_1k.colors, 3};
      const VertexAttrView col_10k{scene_10k.colors, 3};
      const VertexAttrView uv_10k{scene_10k.uvs, 2};
      const TextureView tex_10k{scene_10k.tex_data, scene_10k.tex_res, 3};

      GeometryBuffer geom_512;
      ImageBuffer img_512, uv_img_512, tex_out_512, aa_512;
      (void)d3d12::rasterize(ctx, mesh_10k, scene_10k.mvp, res_512, geom_512);
      (void)d3d12::interpolate(ctx, mesh_10k, scene_10k.mvp, geom_512, col_10k, img_512);
      (void)d3d12::interpolate(ctx, mesh_10k, scene_10k.mvp, geom_512, uv_10k, uv_img_512);

      if (should_run("d3d12/rasterize_512_10k", "d3d12"))
      {
        results.push_back(measure_case(
            "d3d12/rasterize_512_10k", "d3d12", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
            [&]() { (void)d3d12::rasterize(ctx, mesh_10k, scene_10k.mvp, res_512, geom_512); }));
      }

      if (should_run("d3d12/interpolate_512_10k", "d3d12"))
      {
        results.push_back(measure_case(
            "d3d12/interpolate_512_10k", "d3d12", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
            [&]() { (void)d3d12::interpolate(ctx, mesh_10k, scene_10k.mvp, geom_512, col_10k, img_512); }));
      }

      if (should_run("d3d12/texture_512_bilinear", "d3d12"))
      {
        TextureOptions opts{};
        results.push_back(measure_case(
            "d3d12/texture_512_bilinear", "d3d12", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
            [&]() { (void)d3d12::texture(ctx, tex_10k, uv_img_512, geom_512, tex_out_512, opts); }));
      }

      if (should_run("d3d12/antialias_512_10k", "d3d12"))
      {
        results.push_back(measure_case(
            "d3d12/antialias_512_10k", "d3d12", res_512, mesh_10k.num_triangles(), warmup, samples, 1,
            [&]() { (void)d3d12::antialias(ctx, mesh_10k, scene_10k.mvp, geom_512, img_512, aa_512); }));
      }

      if (should_run("d3d12/opt_iter_256_1k", "d3d12"))
      {
        auto opt_res = d3d12::Optimizer::create(ctx, res_256, 3);
        if (opt_res)
        {
          auto &opt = *opt_res;
          std::vector<float> target(res_256.num_pixels() * 3, 0.5f);
          (void)opt.set_scene(mesh_1k, col_1k, scene_1k.mvp);
          (void)opt.set_target_image(target);
          constexpr int kBatch = 50;
          results.push_back(measure_case(
              "d3d12/opt_iter_256_1k", "d3d12", res_256, mesh_1k.num_triangles(), 1, std::max(3, samples / 3), kBatch,
              [&]() { (void)opt.run(kBatch, 1e-4f); }));
        }
      }

      if (should_run("d3d12/opt_iter_512_10k", "d3d12"))
      {
        auto opt_res = d3d12::Optimizer::create(ctx, res_512, 3);
        if (opt_res)
        {
          auto &opt = *opt_res;
          std::vector<float> target(res_512.num_pixels() * 3, 0.5f);
          (void)opt.set_scene(mesh_10k, col_10k, scene_10k.mvp);
          (void)opt.set_target_image(target);
          constexpr int kBatch = 20;
          results.push_back(measure_case(
              "d3d12/opt_iter_512_10k", "d3d12", res_512, mesh_10k.num_triangles(), 1, std::max(3, samples / 3), kBatch,
              [&]() { (void)opt.run(kBatch, 1e-4f); }));
        }
      }

      if (should_run("d3d12/opt_iter_1080p_50k", "d3d12"))
      {
        auto scene_50k = make_grid_scene(160);
        constexpr Resolution res_1080p{1920, 1080};
        const MeshView mesh_50k{scene_50k.positions, scene_50k.indices};
        const VertexAttrView col_50k{scene_50k.colors, 3};
        auto opt_res = d3d12::Optimizer::create(ctx, res_1080p, 3);
        if (opt_res)
        {
          auto &opt = *opt_res;
          std::vector<float> target(res_1080p.num_pixels() * 3, 0.5f);
          (void)opt.set_scene(mesh_50k, col_50k, scene_50k.mvp);
          (void)opt.set_target_image(target);
          constexpr int kBatch = 10;
          results.push_back(measure_case(
              "d3d12/opt_iter_1080p_50k", "d3d12", res_1080p, mesh_50k.num_triangles(), 1, std::max(3, samples / 3), kBatch,
              [&]() { (void)opt.run(kBatch, 1e-4f); }));
        }
      }

      if (should_run("d3d12/opt_iter_1080p_1m", "d3d12"))
      {
        auto scene_1m = make_grid_scene(708); // ~1.00M tris, 502k verts
        constexpr Resolution res_1080p{1920, 1080};
        const MeshView mesh_1m{scene_1m.positions, scene_1m.indices};
        const VertexAttrView col_1m{scene_1m.colors, 3};
        auto opt_res = d3d12::Optimizer::create(ctx, res_1080p, 3);
        if (opt_res)
        {
          auto &opt = *opt_res;
          std::vector<float> target(res_1080p.num_pixels() * 3, 0.5f);
          (void)opt.set_scene(mesh_1m, col_1m, scene_1m.mvp);
          (void)opt.set_target_image(target);
          constexpr int kBatch = 5;
          results.push_back(measure_case(
              "d3d12/opt_iter_1080p_1m", "d3d12", res_1080p, mesh_1m.num_triangles(), 1, std::max(3, samples / 5), kBatch,
              [&]() { (void)opt.run(kBatch, 1e-4f); }));
        }
      }

      if (should_run("d3d12/opt_iter_1080p_8m", "d3d12"))
      {
        auto scene_8m = make_grid_scene(2000); // 8.00M tris, 4.00M verts
        constexpr Resolution res_1080p{1920, 1080};
        const MeshView mesh_8m{scene_8m.positions, scene_8m.indices};
        const VertexAttrView col_8m{scene_8m.colors, 3};
        auto opt_res = d3d12::Optimizer::create(ctx, res_1080p, 3);
        if (opt_res)
        {
          auto &opt = *opt_res;
          std::vector<float> target(res_1080p.num_pixels() * 3, 0.5f);
          (void)opt.set_scene(mesh_8m, col_8m, scene_8m.mvp);
          (void)opt.set_target_image(target);
          constexpr int kBatch = 3;
          results.push_back(measure_case(
              "d3d12/opt_iter_1080p_8m", "d3d12", res_1080p, mesh_8m.num_triangles(), 1, std::max(3, samples / 5), kBatch,
              [&]() { (void)opt.run(kBatch, 1e-4f); }));
        }
      }

      if (should_run("d3d12/elastic_filter_1k", "d3d12"))
      {
        auto ef_1k = make_grid_scene(31); // 1,024 vertices
        const std::size_t nv = ef_1k.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(ef_1k.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(ef_1k.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, ef_1k.positions.size() * sizeof(float));
        if (d_p && d_r && d_l)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::BruteForce;
          constexpr int kBatch = 20;
          results.push_back(measure_case(
              "d3d12/elastic_filter_1k", "d3d12", res_256, ef_1k.indices.size() / 3, 1, std::max(3, samples / 3), kBatch,
              [&]()
              {
                (void)ctx.begin_batch();
                for (int i = 0; i < kBatch; ++i)
                  (void)d3d12::elastic_filter_gpu(ctx, nv, *d_p, *d_r, *d_l, ef);
                (void)ctx.submit_batch();
              }));
        }
      }

      if (should_run("d3d12/elastic_filter_10k", "d3d12"))
      {
        auto ef_10k = make_grid_scene(99); // 10,000 vertices
        const std::size_t nv = ef_10k.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(ef_10k.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(ef_10k.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, ef_10k.positions.size() * sizeof(float));
        if (d_p && d_r && d_l)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::BruteForce;
          constexpr int kBatch = 5;
          results.push_back(measure_case(
              "d3d12/elastic_filter_10k", "d3d12", res_512, ef_10k.indices.size() / 3, 1, std::max(3, samples / 3), kBatch,
              [&]()
              {
                (void)ctx.begin_batch();
                for (int i = 0; i < kBatch; ++i)
                  (void)d3d12::elastic_filter_gpu(ctx, nv, *d_p, *d_r, *d_l, ef);
                (void)ctx.submit_batch();
              }));
        }
      }

      if (!ctx.is_warp() && should_run("d3d12/elastic_filter_50k", "d3d12"))
      {
        auto scene_50k = make_grid_scene(223); // 50,176 vertices
        const std::size_t nv = scene_50k.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(scene_50k.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(scene_50k.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, scene_50k.positions.size() * sizeof(float));
        if (d_p && d_r && d_l)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::BruteForce;
          results.push_back(measure_case(
              "d3d12/elastic_filter_50k", "d3d12", Resolution{512, 512}, scene_50k.indices.size() / 3, 1, 3, 1,
              [&]() { (void)d3d12::elastic_filter_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));
        }
      }

      if (!ctx.is_warp() && should_run("d3d12/elastic_bh_100k", "d3d12"))
      {
        auto sc = make_grid_scene(315); // ~100k vertices
        const std::size_t nv = sc.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, sc.positions.size() * sizeof(float));
        auto gf = d3d12::GpuElasticFilter::create(ctx);
        if (d_p && d_r && d_l && gf)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::BarnesHut;
          results.push_back(measure_case(
              "d3d12/elastic_bh_100k", "d3d12", Resolution{512, 512}, sc.indices.size() / 3, 1, 5, 1,
              [&]() { (void)gf->apply_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));
        }
      }

      if (!ctx.is_warp() && should_run("d3d12/elastic_fmm_100k", "d3d12"))
      {
        auto sc = make_grid_scene(315);
        const std::size_t nv = sc.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, sc.positions.size() * sizeof(float));
        auto gf = d3d12::GpuElasticFilter::create(ctx);
        if (d_p && d_r && d_l && gf)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::FastMultipole;
          results.push_back(measure_case(
              "d3d12/elastic_fmm_100k", "d3d12", Resolution{512, 512}, sc.indices.size() / 3, 1, 5, 1,
              [&]() { (void)gf->apply_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));
        }
      }

      if (!ctx.is_warp() && should_run("d3d12/elastic_fmm_1m", "d3d12"))
      {
        auto sc = make_grid_scene(999); // 1,000,000 vertices
        const std::size_t nv = sc.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, sc.positions.size() * sizeof(float));
        auto gf = d3d12::GpuElasticFilter::create(ctx);
        if (d_p && d_r && d_l && gf)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::FastMultipole;
          results.push_back(measure_case(
              "d3d12/elastic_fmm_1m", "d3d12", Resolution{512, 512}, sc.indices.size() / 3, 1, 3, 1,
              [&]() { (void)gf->apply_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));
        }
      }

      if (!ctx.is_warp() && should_run("d3d12/elastic_fmm_10m", "d3d12"))
      {
        auto sc = make_grid_scene(3161); // 10,000,000 vertices (3162^2 ~ 9,998,244)
        const std::size_t nv = sc.positions.size() / 3;
        auto d_p = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.positions));
        auto d_r = d3d12::DeviceBuffer::from_span(ctx, std::span<const float>(sc.colors));
        auto d_l = d3d12::DeviceBuffer::create(ctx, sc.positions.size() * sizeof(float));
        auto gf = d3d12::GpuElasticFilter::create(ctx);
        if (d_p && d_r && d_l && gf)
        {
          ElasticFilterOptions ef{};
          ef.enabled = true;
          ef.method = ElasticFilterMethod::FastMultipole;
          results.push_back(measure_case(
              "d3d12/elastic_fmm_10m", "d3d12", Resolution{512, 512}, sc.indices.size() / 3, 1, 3, 1,
              [&]() { (void)gf->apply_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));

          ef.rebuild_interval = 100;
          results.push_back(measure_case(
              "d3d12/elastic_fmm_10m_reuse", "d3d12", Resolution{512, 512}, sc.indices.size() / 3, 1, 3, 1,
              [&]() { (void)gf->apply_gpu(ctx, nv, *d_p, *d_r, *d_l, ef); }));
        }
      }
    }
  }
#endif

  print_table(results);
  if (!json_path.empty())
    write_json_report(json_path, results);

  return 0;
}
