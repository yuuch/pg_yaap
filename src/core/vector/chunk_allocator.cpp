#include "vector/allocator.hpp"

#include <atomic>

namespace yaap::core {

namespace {

void *
HeapCaptureContext() noexcept
{
	return nullptr;
}

void *
HeapAllocAligned(void *, size_t bytes, size_t alignment, bool zero)
{
	const size_t safe_bytes = bytes == 0 ? 1 : bytes;
	const size_t safe_align = alignment < sizeof(void *) ? sizeof(void *) : alignment;
	void *ptr = nullptr;
	if (::posix_memalign(&ptr, safe_align, safe_bytes) != 0 || ptr == nullptr)
		throw std::bad_alloc();
	if (zero)
		std::memset(ptr, 0, safe_bytes);
	return ptr;
}

void
HeapFreePtr(void *, void *ptr) noexcept
{
	std::free(ptr);
}

const ChunkAllocatorOps kHeapAllocatorOps{
	&HeapCaptureContext,
	&HeapAllocAligned,
	&HeapFreePtr,
};

std::atomic<const ChunkAllocatorOps *> g_default_chunk_allocator_ops{&kHeapAllocatorOps};

}  // namespace

const ChunkAllocatorOps &
DefaultChunkAllocatorOps() noexcept
{
	return kHeapAllocatorOps;
}

const ChunkAllocatorOps *
GetDefaultChunkAllocatorOps() noexcept
{
	return g_default_chunk_allocator_ops.load(std::memory_order_acquire);
}

void
SetDefaultChunkAllocatorOps(const ChunkAllocatorOps *ops) noexcept
{
	g_default_chunk_allocator_ops.store(
		ops != nullptr ? ops : &kHeapAllocatorOps,
		std::memory_order_release);
}

}  // namespace yaap::core
