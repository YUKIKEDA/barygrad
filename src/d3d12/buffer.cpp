#include "barygrad/d3d12/buffer.hpp"

#ifdef _WIN32

#include "d3d12/d3d12_internal.hpp"

#include <cstdint>
#include <cstring>

namespace barygrad::d3d12
{

using namespace barygrad::d3d12::detail;

namespace
{

inline constexpr UINT64 kMaxPooledTransferBytes = 4ULL * 1024ULL * 1024ULL;
inline constexpr UINT64 kMaxFillableBytes = static_cast<UINT64>(UINT32_MAX) * 4ULL;

[[nodiscard]] Result<void> validate_buffer_and_ctx(const DeviceBuffer::Impl *bimpl, const Context &ctx)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});
  if (bimpl == nullptr || !bimpl->gpu.resource)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid DeviceBuffer"});
  if (ctx.impl()->device.Get() != bimpl->owner_device)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "DeviceBuffer belongs to a different D3D12 Context"});
  return {};
}

} // namespace

DeviceBuffer::DeviceBuffer() noexcept = default;
DeviceBuffer::DeviceBuffer(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
DeviceBuffer::~DeviceBuffer() = default;
DeviceBuffer::DeviceBuffer(DeviceBuffer &&) noexcept = default;
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&) noexcept = default;

std::size_t DeviceBuffer::size_bytes() const noexcept
{
  return impl_ ? impl_->logical_size_bytes : 0;
}

bool DeviceBuffer::valid() const noexcept
{
  return impl_ != nullptr && impl_->gpu.resource != nullptr;
}

Result<DeviceBuffer> DeviceBuffer::create(Context &ctx, std::size_t size_bytes)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});

  const UINT64 alloc_bytes = align_up(size_bytes < 4 ? 4ULL : static_cast<UINT64>(size_bytes), 4ULL);
  if (alloc_bytes > kMaxFillableBytes)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "DeviceBuffer size exceeds 32-bit word limit"});

  auto *cimpl = ctx.impl();
  auto gpu = create_default_uav_buffer(cimpl->device.Get(), alloc_bytes);
  if (!gpu)
    return std::unexpected(gpu.error());

  auto impl = std::make_unique<Impl>();
  impl->gpu = std::move(*gpu);
  impl->logical_size_bytes = size_bytes;
  impl->owner_device = cimpl->device.Get();

  DeviceBuffer buf(std::move(impl));
  if (size_bytes > 0)
  {
    if (auto ok = buf.clear_zero(ctx); !ok)
      return std::unexpected(ok.error());
  }
  return buf;
}

Result<DeviceBuffer> DeviceBuffer::from_bytes(
    Context &ctx,
    std::span<const std::byte> bytes)
{
  if (!ctx.valid())
    return std::unexpected(Error{ErrorCode::InvalidArgument, "Invalid D3D12 Context"});

  const UINT64 alloc_bytes = align_up(bytes.size() < 4 ? 4ULL : static_cast<UINT64>(bytes.size()), 4ULL);
  if (alloc_bytes > kMaxFillableBytes)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "DeviceBuffer size exceeds 32-bit word limit"});

  auto *cimpl = ctx.impl();
  auto gpu = create_default_uav_buffer(cimpl->device.Get(), alloc_bytes);
  if (!gpu)
    return std::unexpected(gpu.error());

  auto impl = std::make_unique<Impl>();
  impl->gpu = std::move(*gpu);
  impl->logical_size_bytes = bytes.size();
  impl->owner_device = cimpl->device.Get();

  DeviceBuffer buf(std::move(impl));
  if (!bytes.empty())
  {
    if (auto ok = buf.upload_bytes(ctx, bytes); !ok)
      return std::unexpected(ok.error());
  }
  return buf;
}

Result<void> DeviceBuffer::upload_bytes(
    Context &ctx,
    std::span<const std::byte> bytes)
{
  if (auto ok = validate_buffer_and_ctx(impl_.get(), ctx); !ok)
    return ok;
  if (bytes.size() > impl_->logical_size_bytes)
  {
    return std::unexpected(Error{
        ErrorCode::DimensionMismatch,
        "upload_bytes source span exceeds DeviceBuffer logical size"});
  }
  if (bytes.empty())
    return {};

  auto *cimpl = ctx.impl();
  if (cimpl->suppress_batch_tdr_flush)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "Cannot perform host upload inside an Optimizer GPU stage callback"});
  }
  const bool was_in_batch = cimpl->in_batch;
  if (was_in_batch)
  {
    auto ok = cimpl->submit_and_wait();
    if (!ok)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(ok.error());
    }
  }

  cimpl->scratch.reset_cursors();
  GpuBuffer transient_up;
  GpuBuffer *up_ptr = nullptr;
  const UINT64 copy_bytes = static_cast<UINT64>(bytes.size());
  if (copy_bytes <= kMaxPooledTransferBytes)
  {
    up_ptr = cimpl->scratch.acquire_upload(cimpl->device.Get(), bytes.data(), copy_bytes);
    if (up_ptr == nullptr)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch upload buffer"});
    }
  }
  else
  {
    auto up_res = create_upload_buffer(cimpl->device.Get(), bytes.data(), copy_bytes);
    if (!up_res)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(up_res.error());
    }
    transient_up = std::move(*up_res);
    up_ptr = &transient_up;
  }

  if (auto ok = cimpl->begin_commands(); !ok)
  {
    cimpl->in_batch = false;
    cimpl->batch_work_units = 0;
    return ok;
  }
  copy_to_default(cimpl->cmd_list.Get(), impl_->gpu, *up_ptr, copy_bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
  {
    cimpl->in_batch = false;
    cimpl->batch_work_units = 0;
    return ok;
  }
  impl_->gpu.generation = next_gpu_buffer_generation();

  if (was_in_batch)
  {
    cimpl->scratch.reset_cursors();
    cimpl->batch_work_units = 0;
    if (auto ok = cimpl->begin_commands(); !ok)
    {
      cimpl->in_batch = false;
      return ok;
    }
  }
  return {};
}

Result<void> DeviceBuffer::download_bytes(
    Context &ctx,
    std::span<std::byte> out_bytes) const
{
  if (auto ok = validate_buffer_and_ctx(impl_.get(), ctx); !ok)
    return ok;
  if (out_bytes.size() < impl_->logical_size_bytes)
  {
    return std::unexpected(Error{
        ErrorCode::DimensionMismatch,
        "download_bytes output span smaller than DeviceBuffer logical size"});
  }
  if (impl_->logical_size_bytes == 0)
    return {};

  auto *cimpl = ctx.impl();
  if (cimpl->suppress_batch_tdr_flush)
  {
    return std::unexpected(Error{
        ErrorCode::InvalidArgument,
        "Cannot perform host download inside an Optimizer GPU stage callback"});
  }
  const bool was_in_batch = cimpl->in_batch;
  if (was_in_batch)
  {
    auto ok = cimpl->submit_and_wait();
    if (!ok)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(ok.error());
    }
  }

  cimpl->scratch.reset_cursors();
  GpuBuffer transient_rb;
  GpuBuffer *rb_ptr = nullptr;
  const UINT64 copy_bytes = static_cast<UINT64>(impl_->logical_size_bytes);
  if (copy_bytes <= kMaxPooledTransferBytes)
  {
    rb_ptr = cimpl->scratch.acquire_readback(cimpl->device.Get(), copy_bytes);
    if (rb_ptr == nullptr)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(Error{ErrorCode::DeviceError, "Failed to allocate scratch readback buffer"});
    }
  }
  else
  {
    auto rb_res = create_readback_buffer(cimpl->device.Get(), copy_bytes);
    if (!rb_res)
    {
      cimpl->in_batch = false;
      cimpl->batch_work_units = 0;
      return std::unexpected(rb_res.error());
    }
    transient_rb = std::move(*rb_res);
    rb_ptr = &transient_rb;
  }

  if (auto ok = cimpl->begin_commands(); !ok)
  {
    cimpl->in_batch = false;
    cimpl->batch_work_units = 0;
    return ok;
  }
  copy_to_readback(cimpl->cmd_list.Get(), *rb_ptr, impl_->gpu, copy_bytes);
  if (auto ok = cimpl->submit_and_wait(); !ok)
  {
    cimpl->in_batch = false;
    cimpl->batch_work_units = 0;
    return ok;
  }
  impl_->gpu.generation = next_gpu_buffer_generation();

  auto rb_ok = readback_copy(*rb_ptr, out_bytes.data(), copy_bytes);
  if (was_in_batch)
  {
    cimpl->scratch.reset_cursors();
    cimpl->batch_work_units = 0;
    if (auto ok = cimpl->begin_commands(); !ok)
    {
      cimpl->in_batch = false;
      return ok;
    }
  }
  return rb_ok;
}

Result<void> DeviceBuffer::clear_zero(Context &ctx)
{
  return fill_u32(ctx, 0u);
}

Result<void> DeviceBuffer::fill_u32(Context &ctx, uint32_t value)
{
  if (auto ok = validate_buffer_and_ctx(impl_.get(), ctx); !ok)
    return ok;
  if (impl_->logical_size_bytes == 0)
    return {};

  auto *cimpl = ctx.impl();
  const UINT64 actual_words = (impl_->gpu.size_bytes + 3ULL) / 4ULL;

  if (cimpl->in_batch)
  {
    if (auto ok = cimpl->maybe_flush_batch_for_tdr(actual_words); !ok)
      return ok;
    if (auto ok = cimpl->fill_u32(impl_->gpu, actual_words, value); !ok)
      return ok;
    impl_->gpu.generation = next_gpu_buffer_generation();
    return {};
  }

  cimpl->scratch.reset_cursors();
  if (auto ok = cimpl->begin_commands(); !ok)
    return ok;
  if (auto ok = cimpl->fill_u32(impl_->gpu, actual_words, value); !ok)
    return ok;
  if (auto ok = cimpl->submit_and_wait(); !ok)
    return ok;
  impl_->gpu.generation = next_gpu_buffer_generation();
  return {};
}

namespace detail
{

DeviceBuffer wrap_uninitialized_device_buffer(
    ID3D12Device *device,
    detail::GpuBuffer gpu,
    std::size_t logical_size_bytes)
{
  auto impl = std::make_unique<DeviceBuffer::Impl>();
  impl->gpu = std::move(gpu);
  impl->logical_size_bytes = logical_size_bytes;
  impl->owner_device = device;
  return DeviceBuffer(std::move(impl));
}

Result<DeviceBuffer> make_uninitialized_device_buffer(
    ID3D12Device *device,
    std::size_t logical_size_bytes)
{
  const UINT64 alloc_bytes = align_up(logical_size_bytes < 4 ? 4ULL : static_cast<UINT64>(logical_size_bytes), 4ULL);
  if (alloc_bytes > kMaxFillableBytes)
    return std::unexpected(Error{ErrorCode::InvalidArgument, "DeviceBuffer size exceeds 32-bit word limit"});
  auto gpu = create_default_uav_buffer(device, alloc_bytes);
  if (!gpu)
    return std::unexpected(gpu.error());
  return wrap_uninitialized_device_buffer(device, std::move(*gpu), logical_size_bytes);
}

} // namespace detail

} // namespace barygrad::d3d12

#endif // _WIN32
