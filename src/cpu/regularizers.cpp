#include "barygrad/cpu/ops.hpp"
#include "core/parallel.hpp"
#include "core/scratch_internal.hpp"
#include "core/validation_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace barygrad::cpu
{

using namespace barygrad::detail;

namespace
{

[[nodiscard]] inline Vec3 load_v3(std::span<const float> data, uint32_t idx) noexcept
{
  const std::size_t base = static_cast<std::size_t>(idx) * 3;
  return Vec3{data[base + 0], data[base + 1], data[base + 2]};
}

[[nodiscard]] inline Vec3 sub3(const Vec3 &a, const Vec3 &b) noexcept
{
  return Vec3{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

[[nodiscard]] inline Vec3 cross3(const Vec3 &a, const Vec3 &b) noexcept
{
  return Vec3{
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]};
}

[[nodiscard]] inline float dot3(const Vec3 &a, const Vec3 &b) noexcept
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

} // namespace

Result<float> mesh_surface_area(const MeshView &mesh)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return std::unexpected(ok.error());
  const std::size_t T = mesh.num_triangles();
  double area_sum = 0.0;
  for (std::size_t t = 0; t < T; ++t)
  {
    const uint32_t i0 = mesh.indices[3 * t + 0];
    const uint32_t i1 = mesh.indices[3 * t + 1];
    const uint32_t i2 = mesh.indices[3 * t + 2];
    const Vec3 p0 = load_v3(mesh.positions, i0);
    const Vec3 p1 = load_v3(mesh.positions, i1);
    const Vec3 p2 = load_v3(mesh.positions, i2);
    const Vec3 n = cross3(sub3(p1, p0), sub3(p2, p0));
    const double len = std::sqrt(
        static_cast<double>(n[0]) * static_cast<double>(n[0]) +
        static_cast<double>(n[1]) * static_cast<double>(n[1]) +
        static_cast<double>(n[2]) * static_cast<double>(n[2]));
    area_sum += 0.5 * len;
  }
  return static_cast<float>(area_sum);
}

Result<GraphLaplacianCsr> build_graph_laplacian(
    std::size_t num_vertices,
    std::span<const uint32_t> indices)
{
  if ((indices.size() % 3) != 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "indices length must be divisible by 3"});
  if (num_vertices > kMaxUint32SafeCount)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "num_vertices exceeds 32-bit limit"});
  const std::size_t T = indices.size() / 3;
  for (const uint32_t idx : indices)
  {
    if (static_cast<std::size_t>(idx) >= num_vertices)
      return std::unexpected(Error{ErrorCode::InvalidArgument, "Triangle index exceeds num_vertices"});
  }

  GraphLaplacianCsr csr;
  csr.num_vertices = num_vertices;
  csr.vtx2idx_offset.assign(num_vertices + 1, 0u);
  if (num_vertices == 0 || T == 0)
    return csr;

  std::vector<std::pair<uint32_t, uint32_t>> edges;
  edges.reserve(T * 6);
  for (std::size_t t = 0; t < T; ++t)
  {
    const uint32_t a = indices[3 * t + 0];
    const uint32_t b = indices[3 * t + 1];
    const uint32_t c = indices[3 * t + 2];
    if (a != b)
    {
      edges.emplace_back(a, b);
      edges.emplace_back(b, a);
    }
    if (b != c)
    {
      edges.emplace_back(b, c);
      edges.emplace_back(c, b);
    }
    if (c != a)
    {
      edges.emplace_back(c, a);
      edges.emplace_back(a, c);
    }
  }

  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  csr.idx2vtx.reserve(edges.size());
  for (const auto &[u, v] : edges)
  {
    ++csr.vtx2idx_offset[static_cast<std::size_t>(u) + 1];
    csr.idx2vtx.push_back(v);
  }
  for (std::size_t i = 0; i < num_vertices; ++i)
    csr.vtx2idx_offset[i + 1] += csr.vtx2idx_offset[i];

  return csr;
}

Result<void> multiply_graph_laplacian(
    const GraphLaplacianCsr &csr,
    std::span<const float> in_vec3,
    std::span<float> out_vec3)
{
  const std::size_t nv = csr.num_vertices;
  if (csr.vtx2idx_offset.size() != nv + 1)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GraphLaplacianCsr offset size mismatch"});
  if (csr.vtx2idx_offset[0] != 0 || csr.vtx2idx_offset.back() != csr.idx2vtx.size())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GraphLaplacianCsr offset bounds"});
  if (in_vec3.size() < nv * 3 || out_vec3.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "multiply_graph_laplacian vector span too small"});
  if (nv == 0)
    return {};

  const uint32_t *offsets = csr.vtx2idx_offset.data();
  const uint32_t *nbrs = csr.idx2vtx.data();
  const float *in_ptr = in_vec3.data();
  float *out_ptr = out_vec3.data();
  const std::size_t n_edges = csr.idx2vtx.size();
  const std::size_t nv_max = nv;
  std::atomic<bool> bad_csr{false};

  parallel_for(nv, [&](std::size_t v_begin, std::size_t v_end) {
    for (std::size_t i = v_begin; i < v_end; ++i)
    {
      const uint32_t row_beg = offsets[i];
      const uint32_t row_end = offsets[i + 1];
      if (row_end < row_beg || static_cast<std::size_t>(row_end) > n_edges)
      {
        bad_csr.store(true, std::memory_order_relaxed);
        return;
      }
      const float deg = static_cast<float>(row_end - row_beg);
      float ox = deg * in_ptr[3 * i + 0];
      float oy = deg * in_ptr[3 * i + 1];
      float oz = deg * in_ptr[3 * i + 2];
      for (uint32_t k = row_beg; k < row_end; ++k)
      {
        const uint32_t j = nbrs[k];
        if (static_cast<std::size_t>(j) >= nv_max)
        {
          bad_csr.store(true, std::memory_order_relaxed);
          return;
        }
        const float *pj = in_ptr + static_cast<std::size_t>(j) * 3ULL;
        ox -= pj[0];
        oy -= pj[1];
        oz -= pj[2];
      }
      float *dst = out_ptr + i * 3ULL;
      dst[0] = ox;
      dst[1] = oy;
      dst[2] = oz;
    }
  });
  if (bad_csr.load(std::memory_order_relaxed))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GraphLaplacianCsr offsets or neighbor index"});
  return {};
}

Result<std::size_t> extract_connected_components(
    const GraphLaplacianCsr &csr,
    std::span<uint32_t> out_component_ids)
{
  const std::size_t nv = csr.num_vertices;
  if (csr.vtx2idx_offset.size() != nv + 1)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "GraphLaplacianCsr offset size mismatch"});
  if (csr.vtx2idx_offset[0] != 0 || csr.vtx2idx_offset.back() != csr.idx2vtx.size())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GraphLaplacianCsr offset bounds"});
  if (out_component_ids.size() != nv)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_component_ids length must equal num_vertices"});
  if (nv == 0)
    return std::size_t{0};

  constexpr uint32_t kUnvisited = (std::numeric_limits<uint32_t>::max)();
  std::fill(out_component_ids.begin(), out_component_ids.end(), kUnvisited);

  std::vector<uint32_t> queue;
  queue.reserve(nv);
  uint32_t next_comp = 0u;
  const uint32_t *offsets = csr.vtx2idx_offset.data();
  const uint32_t *nbrs = csr.idx2vtx.data();
  const std::size_t n_edges = csr.idx2vtx.size();

  for (std::size_t start_v = 0; start_v < nv; ++start_v)
  {
    if (out_component_ids[start_v] != kUnvisited)
      continue;
    const uint32_t cid = next_comp++;
    out_component_ids[start_v] = cid;
    queue.clear();
    queue.push_back(static_cast<uint32_t>(start_v));
    for (std::size_t q_head = 0; q_head < queue.size(); ++q_head)
    {
      const uint32_t u = queue[q_head];
      const uint32_t beg = offsets[u];
      const uint32_t end = offsets[static_cast<std::size_t>(u) + 1ULL];
      if (end < beg || static_cast<std::size_t>(end) > n_edges)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid GraphLaplacianCsr offsets"});
      for (uint32_t e = beg; e < end; ++e)
      {
        const uint32_t w = nbrs[e];
        if (static_cast<std::size_t>(w) >= nv)
          return std::unexpected(Error{ErrorCode::InvalidArgument, "GraphLaplacianCsr neighbor index exceeds num_vertices"});
        if (out_component_ids[w] == kUnvisited)
        {
          out_component_ids[w] = cid;
          queue.push_back(w);
        }
      }
    }
  }
  return static_cast<std::size_t>(next_comp);
}

Result<std::size_t> extract_connected_components(
    const MeshView &mesh,
    std::span<uint32_t> out_component_ids)
{
  if (auto ok = validate_mesh_indices(mesh); !ok)
    return std::unexpected(ok.error());
  if (out_component_ids.size() != mesh.num_vertices())
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_component_ids length must equal num_vertices"});
  auto csr = build_graph_laplacian(mesh.num_vertices(), mesh.indices);
  if (!csr)
    return std::unexpected(csr.error());
  return extract_connected_components(*csr, out_component_ids);
}

Result<LaplacianRegularizer> LaplacianRegularizer::create(const MeshView &initial_mesh)
{
  if (auto ok = validate_mesh_indices(initial_mesh); !ok)
    return std::unexpected(ok.error());
  auto csr_res = build_graph_laplacian(initial_mesh.num_vertices(), initial_mesh.indices);
  if (!csr_res)
    return std::unexpected(csr_res.error());
  auto area_res = mesh_surface_area(initial_mesh);
  if (!area_res)
    return std::unexpected(area_res.error());

  LaplacianRegularizer reg;
  reg.csr_ = std::move(*csr_res);
  reg.initial_area_ = *area_res;
  reg.initial_lap_.assign(reg.csr_.num_vertices * 3, 0.0f);
  if (reg.csr_.num_vertices > 0)
  {
    if (auto ok = multiply_graph_laplacian(reg.csr_, initial_mesh.positions, reg.initial_lap_); !ok)
      return std::unexpected(ok.error());
  }
  return reg;
}

Result<float> LaplacianRegularizer::forward_backward(
    std::span<const float> positions,
    std::span<float> dL_d_positions,
    const LaplacianRegularizerOptions &opts) const
{
  if (auto ok = validate_laplacian_options(opts); !ok)
    return std::unexpected(ok.error());
  const std::size_t nv = csr_.num_vertices;
  if (positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions span too small"});
  if (!dL_d_positions.empty() && dL_d_positions.size() < nv * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (opts.normalize_by_initial_area && initial_area_ <= 1e-20f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Initial mesh surface area is zero for normalize_by_initial_area"});
  if (nv == 0 || opts.weight == 0.0f)
    return 0.0f;

  std::vector<float> diff(nv * 3);
  if (auto ok = multiply_graph_laplacian(csr_, positions, diff); !ok)
    return std::unexpected(ok.error());

  double sq_sum = 0.0;
  for (std::size_t k = 0; k < nv * 3; ++k)
  {
    const float d = diff[k] - initial_lap_[k];
    diff[k] = d;
    sq_sum += static_cast<double>(d) * static_cast<double>(d);
  }

  const double denom = 3.0 * static_cast<double>(nv) *
                       (opts.normalize_by_initial_area ? static_cast<double>(initial_area_) : 1.0);
  const float loss_val = static_cast<float>(static_cast<double>(opts.weight) * sq_sum / denom);

  if (!dL_d_positions.empty())
  {
    std::vector<float> ldiff(nv * 3);
    if (auto ok = multiply_graph_laplacian(csr_, diff, ldiff); !ok)
      return std::unexpected(ok.error());
    const float g_scale = static_cast<float>((2.0 * static_cast<double>(opts.weight)) / denom);
    for (std::size_t k = 0; k < nv * 3; ++k)
      dL_d_positions[k] += g_scale * ldiff[k];
  }
  return loss_val;
}

Result<void> tri_normals(
    const MeshView &mesh,
    std::span<float> out_normals)
{
  if (auto ok = validate_mesh_counts(mesh); !ok)
    return ok;
  const std::size_t T = mesh.num_triangles();
  const std::size_t V = mesh.num_vertices();
  if (T > 0 && V == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView has triangles but zero vertices"});
  if (out_normals.size() < T * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "out_normals span too small"});
  if (T == 0)
    return {};

  const uint32_t *idx_ptr = mesh.indices.data();
  const float *pos_ptr = mesh.positions.data();
  float *out_ptr = out_normals.data();
  std::atomic<bool> bad_idx{false};

  parallel_for(T, [&](std::size_t t_begin, std::size_t t_end) {
    for (std::size_t t = t_begin; t < t_end; ++t)
    {
      const uint32_t i0 = idx_ptr[3 * t + 0];
      const uint32_t i1 = idx_ptr[3 * t + 1];
      const uint32_t i2 = idx_ptr[3 * t + 2];
      if ((static_cast<std::size_t>(i0) >= V) |
          (static_cast<std::size_t>(i1) >= V) |
          (static_cast<std::size_t>(i2) >= V))
      {
        bad_idx.store(true, std::memory_order_relaxed);
        return;
      }
      const Vec3 p0 = load_v3(mesh.positions, i0);
      const Vec3 p1 = load_v3(mesh.positions, i1);
      const Vec3 p2 = load_v3(mesh.positions, i2);
      const Vec3 n = cross3(sub3(p1, p0), sub3(p2, p0));
      float *dst = out_ptr + t * 3ULL;
      dst[0] = n[0];
      dst[1] = n[1];
      dst[2] = n[2];
    }
  });
  (void)pos_ptr;
  if (bad_idx.load(std::memory_order_relaxed))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView contains out-of-range vertex index"});
  return {};
}

Result<void> tri_normals_backward(
    const MeshView &mesh,
    std::span<const float> dL_d_normals,
    std::span<float> dL_d_positions)
{
  if (auto ok = validate_mesh_counts(mesh); !ok)
    return ok;
  const std::size_t T = mesh.num_triangles();
  const std::size_t V = mesh.num_vertices();
  if (T > 0 && V == 0)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView has triangles but zero vertices"});
  if (dL_d_normals.size() < T * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_normals span too small"});
  if (dL_d_positions.size() < V * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});
  if (T == 0 || V == 0)
    return {};

  const std::size_t n_threads = parallel_num_threads();
  if (n_threads <= 1 || T < 512)
  {
    for (std::size_t i = 0; i < mesh.indices.size(); ++i)
    {
      if (static_cast<std::size_t>(mesh.indices[i]) >= V)
        return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView contains out-of-range vertex index"});
    }
    for (std::size_t t = 0; t < T; ++t)
    {
      const uint32_t i0 = mesh.indices[3 * t + 0];
      const uint32_t i1 = mesh.indices[3 * t + 1];
      const uint32_t i2 = mesh.indices[3 * t + 2];
      const Vec3 p0 = load_v3(mesh.positions, i0);
      const Vec3 p1 = load_v3(mesh.positions, i1);
      const Vec3 p2 = load_v3(mesh.positions, i2);
      const Vec3 gn = load_v3(dL_d_normals, static_cast<uint32_t>(t));
      const Vec3 g0 = cross3(sub3(p1, p2), gn);
      const Vec3 g1 = cross3(sub3(p2, p0), gn);
      const Vec3 g2 = cross3(sub3(p0, p1), gn);
      for (std::size_t d = 0; d < 3; ++d)
      {
        dL_d_positions[3 * static_cast<std::size_t>(i0) + d] += g0[d];
        dL_d_positions[3 * static_cast<std::size_t>(i1) + d] += g1[d];
        dL_d_positions[3 * static_cast<std::size_t>(i2) + d] += g2[d];
      }
    }
    return {};
  }

  static CpuGradScratchPool pos_scratch_pool;
  CpuGradScratchPool::Lease lease(pos_scratch_pool, n_threads, V, 3);
  std::atomic<bool> bad_idx{false};

  parallel_for_indexed(T, [&](std::size_t t_begin, std::size_t t_end, std::size_t tid) {
    if (t_begin >= t_end)
      return;
    auto &slot = lease.slot(tid);
    float * __restrict acc = slot.buf.data();
    uint32_t vmin = slot.vmin;
    uint32_t vmax = slot.vmax;

    for (std::size_t t = t_begin; t < t_end; ++t)
    {
      const uint32_t i0 = mesh.indices[3 * t + 0];
      const uint32_t i1 = mesh.indices[3 * t + 1];
      const uint32_t i2 = mesh.indices[3 * t + 2];
      if (static_cast<std::size_t>(i0) >= V ||
          static_cast<std::size_t>(i1) >= V ||
          static_cast<std::size_t>(i2) >= V)
      {
        bad_idx.store(true, std::memory_order_relaxed);
        continue;
      }
      vmin = std::min(vmin, std::min(i0, std::min(i1, i2)));
      vmax = std::max(vmax, std::max(i0, std::max(i1, i2)));
      const Vec3 p0 = load_v3(mesh.positions, i0);
      const Vec3 p1 = load_v3(mesh.positions, i1);
      const Vec3 p2 = load_v3(mesh.positions, i2);
      const Vec3 gn = load_v3(dL_d_normals, static_cast<uint32_t>(t));
      const Vec3 g0 = cross3(sub3(p1, p2), gn);
      const Vec3 g1 = cross3(sub3(p2, p0), gn);
      const Vec3 g2 = cross3(sub3(p0, p1), gn);
      const std::size_t o0 = static_cast<std::size_t>(i0) * 3ULL;
      const std::size_t o1 = static_cast<std::size_t>(i1) * 3ULL;
      const std::size_t o2 = static_cast<std::size_t>(i2) * 3ULL;
      acc[o0 + 0] += g0[0]; acc[o0 + 1] += g0[1]; acc[o0 + 2] += g0[2];
      acc[o1 + 0] += g1[0]; acc[o1 + 1] += g1[1]; acc[o1 + 2] += g1[2];
      acc[o2 + 0] += g2[0]; acc[o2 + 1] += g2[1]; acc[o2 + 2] += g2[2];
    }
    slot.vmin = vmin;
    slot.vmax = vmax;
  });

  if (bad_idx.load(std::memory_order_relaxed))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "MeshView contains out-of-range vertex index"});

  lease.accumulate_and_clear(dL_d_positions, 3);
  return {};
}

Result<NormalRegularizer> NormalRegularizer::create(
    const MeshView &initial_mesh,
    float init_eps)
{
  if (auto ok = validate_mesh_indices(initial_mesh); !ok)
    return std::unexpected(ok.error());
  if (!std::isfinite(init_eps) || init_eps <= 0.0f)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "init_eps must be finite and positive"});

  const std::size_t T = initial_mesh.num_triangles();
  if (T > (std::numeric_limits<uint32_t>::max() >> 2u))
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Triangle count exceeds CSR incidence index limit"});

  NormalRegularizer reg;
  reg.num_vertices_ = initial_mesh.num_vertices();
  reg.indices_.assign(initial_mesh.indices.begin(), initial_mesh.indices.end());
  reg.u0_.assign(T * 3, 0.0f);
  reg.valid_mask_.assign(T, 0.0f);
  reg.vtx2inc_offset_.assign(reg.num_vertices_ + 1, 0u);
  reg.inc2tri_corner_.resize(T * 3);

  for (std::size_t t = 0; t < T; ++t)
  {
    const uint32_t i0 = reg.indices_[3 * t + 0];
    const uint32_t i1 = reg.indices_[3 * t + 1];
    const uint32_t i2 = reg.indices_[3 * t + 2];
    reg.vtx2inc_offset_[i0 + 1] += 1u;
    reg.vtx2inc_offset_[i1 + 1] += 1u;
    reg.vtx2inc_offset_[i2 + 1] += 1u;
    const Vec3 p0 = load_v3(initial_mesh.positions, i0);
    const Vec3 p1 = load_v3(initial_mesh.positions, i1);
    const Vec3 p2 = load_v3(initial_mesh.positions, i2);
    const Vec3 n = cross3(sub3(p1, p0), sub3(p2, p0));
    const float len = std::sqrt(dot3(n, n));
    if (len > init_eps)
    {
      const float inv_len = 1.0f / len;
      reg.u0_[3 * t + 0] = n[0] * inv_len;
      reg.u0_[3 * t + 1] = n[1] * inv_len;
      reg.u0_[3 * t + 2] = n[2] * inv_len;
      reg.valid_mask_[t] = 1.0f;
    }
  }

  for (std::size_t v = 0; v < reg.num_vertices_; ++v)
    reg.vtx2inc_offset_[v + 1] += reg.vtx2inc_offset_[v];

  std::vector<uint32_t> write_pos = reg.vtx2inc_offset_;
  for (std::size_t t = 0; t < T; ++t)
  {
    const uint32_t t_base = static_cast<uint32_t>(t) << 2u;
    for (uint32_t c = 0; c < 3u; ++c)
    {
      const uint32_t vi = reg.indices_[3 * t + c];
      reg.inc2tri_corner_[write_pos[vi]++] = t_base | c;
    }
  }
  return reg;
}

Result<float> NormalRegularizer::forward_backward(
    std::span<const float> positions,
    std::span<float> dL_d_positions,
    const NormalRegularizerOptions &opts) const
{
  if (auto ok = validate_normal_options(opts); !ok)
    return std::unexpected(ok.error());
  if (positions.size() < num_vertices_ * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "positions span too small"});
  if (!dL_d_positions.empty() && dL_d_positions.size() < num_vertices_ * 3)
    return std::unexpected(Error{ErrorCode::DimensionMismatch, "dL_d_positions span too small"});

  const std::size_t T = num_triangles();
  if (T == 0 || opts.weight == 0.0f)
    return 0.0f;

  const double w_inv_3T = static_cast<double>(opts.weight) / (3.0 * static_cast<double>(T));
  const float w_inv_3T_f = static_cast<float>(w_inv_3T);
  const bool need_grad = !dL_d_positions.empty();

  std::vector<float> grad_n;
  if (need_grad)
    grad_n.assign(T * 3, 0.0f);

  const std::size_t n_threads = parallel_num_threads();
  std::vector<double> thread_loss(n_threads, 0.0);

  parallel_for_indexed(T, [&](std::size_t t_begin, std::size_t t_end, std::size_t tid) {
    double acc = 0.0;
    for (std::size_t t = t_begin; t < t_end; ++t)
    {
      if (valid_mask_[t] <= 0.0f)
        continue;

      const uint32_t i0 = indices_[3 * t + 0];
      const uint32_t i1 = indices_[3 * t + 1];
      const uint32_t i2 = indices_[3 * t + 2];
      const Vec3 p0 = load_v3(positions, i0);
      const Vec3 p1 = load_v3(positions, i1);
      const Vec3 p2 = load_v3(positions, i2);
      const Vec3 n = cross3(sub3(p1, p0), sub3(p2, p0));
      const float len = std::sqrt(dot3(n, n));
      const float denom = std::max(len, opts.eps);
      const float inv_len = 1.0f / denom;
      const Vec3 u{n[0] * inv_len, n[1] * inv_len, n[2] * inv_len};
      const Vec3 u0{u0_[3 * t + 0], u0_[3 * t + 1], u0_[3 * t + 2]};
      const Vec3 diff = sub3(u, u0);

      acc += w_inv_3T * static_cast<double>(dot3(diff, diff));

      if (need_grad)
      {
        const Vec3 g_u{
            2.0f * w_inv_3T_f * diff[0],
            2.0f * w_inv_3T_f * diff[1],
            2.0f * w_inv_3T_f * diff[2]};
        Vec3 g_n{};
        if (len > opts.eps)
        {
          const float ug = dot3(u, g_u);
          g_n = Vec3{
              (g_u[0] - u[0] * ug) * inv_len,
              (g_u[1] - u[1] * ug) * inv_len,
              (g_u[2] - u[2] * ug) * inv_len};
        }
        else
        {
          g_n = Vec3{g_u[0] * inv_len, g_u[1] * inv_len, g_u[2] * inv_len};
        }
        grad_n[3 * t + 0] = g_n[0];
        grad_n[3 * t + 1] = g_n[1];
        grad_n[3 * t + 2] = g_n[2];
      }
    }
    thread_loss[tid] += acc;
  });

  double loss_sum = 0.0;
  for (double s : thread_loss)
    loss_sum += s;

  if (need_grad)
  {
    parallel_for(num_vertices_, [&](std::size_t v_begin, std::size_t v_end) {
      for (std::size_t v = v_begin; v < v_end; ++v)
      {
        const uint32_t row_beg = vtx2inc_offset_[v];
        const uint32_t row_end = vtx2inc_offset_[v + 1];
        Vec3 sum{0.0f, 0.0f, 0.0f};
        for (uint32_t k = row_beg; k < row_end; ++k)
        {
          const uint32_t packed = inc2tri_corner_[k];
          const uint32_t t = packed >> 2u;
          const uint32_t c = packed & 3u;
          const uint32_t i0 = indices_[3 * t + 0];
          const uint32_t i1 = indices_[3 * t + 1];
          const uint32_t i2 = indices_[3 * t + 2];
          const uint32_t va = (c == 0u) ? i1 : ((c == 1u) ? i2 : i0);
          const uint32_t vb = (c == 0u) ? i2 : ((c == 1u) ? i0 : i1);
          const Vec3 edge = sub3(load_v3(positions, va), load_v3(positions, vb));
          const Vec3 gn = load_v3(grad_n, t);
          const Vec3 g = cross3(edge, gn);
          sum[0] += g[0];
          sum[1] += g[1];
          sum[2] += g[2];
        }
        dL_d_positions[3 * v + 0] += sum[0];
        dL_d_positions[3 * v + 1] += sum[1];
        dL_d_positions[3 * v + 2] += sum[2];
      }
    });
  }
  return static_cast<float>(loss_sum);
}

} // namespace barygrad::cpu
