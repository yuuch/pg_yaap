#pragma once

#include "util/concepts.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace yaap::core {

inline constexpr uint16_t DEFAULT_CHUNK_SIZE = kDefaultChunkCapacity;
inline constexpr size_t kVectorSimdAlignment = 64;
/*
 * Bit 15 (0x8000) of a 16-bit expression/chunk slot index is reserved as the
 * scratch-register tag (`kExprScratchSlotTag`), leaving [0, 0x7FFF) = 32767
 * dynamic DataChunk column slots (covering PG's 1664-column single-table max
 * and arbitrary multi-table wide joins without fixed-array overhead) and
 * [0, 32768) dynamic ExprScratchBank registers.
 */
inline constexpr uint16_t kExprScratchSlotTag = 0x8000u;
inline constexpr uint16_t kExprSlotIndexMask = 0x7FFFu;
inline constexpr uint16_t kDataChunkMaxSlots = 0x7FFFu;

/* Matches PostgreSQL MaxAllocSize (1 GiB - 1), the maximum valid varlena payload. */
inline constexpr uint32_t kMaxDataChunkStringBytes = 0x3fffffffu;
/* Soft per-chunk string payload target (8 MiB) so multi-row TOAST scans yield
 * chunks early instead of packing 2048 large varlenas into one DataChunk. */
inline constexpr size_t kTargetDataChunkStringBytes = 8u * 1024u * 1024u;
/* Velox keepAtMostOneStringBuffer threshold (1 MiB) per string ColumnVector. */
inline constexpr uint32_t kMaxRetainedColumnStringBufferBytes = 1u * 1024u * 1024u;
/* Maximum byte arena capacity retained across ChunkByteArena::release_if_oversized(). */
inline constexpr size_t kMaxRetainedChunkStringArenaBytes = 4u * 1024u * 1024u;
/* Threshold (16 MiB) above which ChunkByteArena stops 2x capacity doubling. */
inline constexpr size_t kChunkArenaLinearGrowthThreshold = 16u * 1024u * 1024u;

/*
 * Host-pluggable allocator operations for VectorBufferPool slabs, byte arenas,
 * and expression scratch buffers. Defaults to aligned C++ heap allocation in pure
 * core unit tests and is overridden by the PostgreSQL host to allocate in
 * MemoryContext so PG longjmp cleanup never leaks.
 */
struct ChunkAllocatorOps {
	void *(*capture_context)() noexcept;
	void *(*alloc_aligned)(void *ctx, size_t bytes, size_t alignment, bool zero);
	void (*free_ptr)(void *ctx, void *ptr) noexcept;
};

const ChunkAllocatorOps &DefaultChunkAllocatorOps() noexcept;
const ChunkAllocatorOps *GetDefaultChunkAllocatorOps() noexcept;
void SetDefaultChunkAllocatorOps(const ChunkAllocatorOps *ops) noexcept;

struct ChunkMemoryResource {
	const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
	void *context = nullptr;

	static ChunkMemoryResource Default() noexcept
	{
		const ChunkAllocatorOps *dops = GetDefaultChunkAllocatorOps();
		return ChunkMemoryResource{dops, dops->capture_context()};
	}

	static ChunkMemoryResource FromOps(const ChunkAllocatorOps *alloc_ops,
									   void *ctx = nullptr) noexcept
	{
		const ChunkAllocatorOps *use_ops =
			(alloc_ops != nullptr) ? alloc_ops : GetDefaultChunkAllocatorOps();
		return ChunkMemoryResource{
			use_ops,
			ctx != nullptr ? ctx : use_ops->capture_context()};
	}

	inline void *AllocAligned(size_t bytes, size_t alignment, bool zero) const
	{
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		void *ctx = (context != nullptr) ? context : use_ops->capture_context();
		return use_ops->alloc_aligned(ctx, bytes, alignment, zero);
	}

	inline void Free(void *ptr) const noexcept
	{
		if (ptr == nullptr)
			return;
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		use_ops->free_ptr(context, ptr);
	}

	inline bool operator==(const ChunkMemoryResource &other) const noexcept
	{
		return ops == other.ops && context == other.context;
	}
};

/*
 * Host-allocator-backed base class and STL allocator for core runtime objects
 * (VectorBufferPool, ExprProgram, MaskFrame, HostScalarFunction) so allocations
 * bind to the active PostgreSQL MemoryContext in the extension while falling
 * back to the C++ heap in standalone core unit tests.
 */
class CoreHostObject {
public:
	static constexpr std::size_t kDefaultNewAlign =
#ifdef __STDCPP_DEFAULT_NEW_ALIGNMENT__
		(__STDCPP_DEFAULT_NEW_ALIGNMENT__ > alignof(std::max_align_t))
			? __STDCPP_DEFAULT_NEW_ALIGNMENT__
			: alignof(std::max_align_t);
#else
		alignof(std::max_align_t);
#endif

	static void *operator new(std::size_t size)
	{
		const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
		return ops->alloc_aligned(
			ops->capture_context(), size, kDefaultNewAlign, false);
	}

	static void *operator new(std::size_t size, std::align_val_t al)
	{
		const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
		const size_t align = std::max<size_t>(static_cast<size_t>(al), kDefaultNewAlign);
		return ops->alloc_aligned(ops->capture_context(), size, align, false);
	}

	static void *operator new(std::size_t size, const ChunkAllocatorOps *ops, void *context)
	{
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		void *ctx = (context != nullptr) ? context : use_ops->capture_context();
		return use_ops->alloc_aligned(ctx, size, kDefaultNewAlign, false);
	}

	static void *operator new(std::size_t size, std::align_val_t al,
	                          const ChunkAllocatorOps *ops, void *context)
	{
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		void *ctx = (context != nullptr) ? context : use_ops->capture_context();
		const size_t align = std::max<size_t>(static_cast<size_t>(al), kDefaultNewAlign);
		return use_ops->alloc_aligned(ctx, size, align, false);
	}

	static void *operator new(std::size_t, void *ptr) noexcept
	{
		return ptr;
	}

	static void operator delete(void *, void *) noexcept {}

	static void operator delete(void *ptr, const ChunkAllocatorOps *ops, void *context) noexcept
	{
		if (ptr != nullptr)
		{
			const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
			use_ops->free_ptr(context, ptr);
		}
	}

	static void operator delete(void *ptr, std::align_val_t,
	                            const ChunkAllocatorOps *ops, void *context) noexcept
	{
		if (ptr != nullptr)
		{
			const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
			use_ops->free_ptr(context, ptr);
		}
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}

	static void operator delete(void *ptr, std::align_val_t) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}

	static void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept
	{
		if (ptr != nullptr)
			GetDefaultChunkAllocatorOps()->free_ptr(nullptr, ptr);
	}
};

template <typename T>
class CoreHostAllocator {
public:
	using value_type = T;
	using propagate_on_container_move_assignment = std::true_type;
	using propagate_on_container_swap = std::true_type;

	CoreHostAllocator() noexcept
		: ops_(GetDefaultChunkAllocatorOps()),
		  context_(ops_->capture_context())
	{
	}

	explicit CoreHostAllocator(const ChunkAllocatorOps *ops, void *context = nullptr) noexcept
		: ops_(ops != nullptr ? ops : GetDefaultChunkAllocatorOps()),
		  context_(context != nullptr ? context : ops_->capture_context())
	{
	}

	template <typename U>
	CoreHostAllocator(const CoreHostAllocator<U> &other) noexcept
		: ops_(other.ops()),
		  context_(other.context())
	{
	}

	CoreHostAllocator select_on_container_copy_construction() const noexcept
	{
		return CoreHostAllocator(ops_, context_);
	}

	T *allocate(std::size_t n)
	{
		if (n > (std::numeric_limits<std::size_t>::max() / sizeof(T)))
			throw std::bad_array_new_length();
		const ChunkAllocatorOps *use_ops = (ops_ != nullptr) ? ops_ : GetDefaultChunkAllocatorOps();
		void *ctx = (context_ != nullptr) ? context_ : use_ops->capture_context();
		constexpr size_t kAlign = alignof(T) > sizeof(void *) ? alignof(T) : sizeof(void *);
		return static_cast<T *>(use_ops->alloc_aligned(ctx, n * sizeof(T), kAlign, false));
	}

	void deallocate(T *ptr, std::size_t) noexcept
	{
		if (ptr == nullptr)
			return;
		const ChunkAllocatorOps *use_ops = (ops_ != nullptr) ? ops_ : GetDefaultChunkAllocatorOps();
		use_ops->free_ptr(context_, ptr);
	}

	const ChunkAllocatorOps *ops() const noexcept { return ops_; }
	void *context() const noexcept { return context_; }

	template <typename U>
	bool operator==(const CoreHostAllocator<U> &other) const noexcept
	{
		return ops_ == other.ops() && context_ == other.context();
	}

	template <typename U>
	bool operator!=(const CoreHostAllocator<U> &other) const noexcept
	{
		return !(*this == other);
	}

private:
	template <typename>
	friend class CoreHostAllocator;

	const ChunkAllocatorOps *ops_;
	void *context_;
};

template <typename T>
using CoreHostVector = std::vector<T, CoreHostAllocator<T>>;

static_assert(CoreAllocatorFor<CoreHostAllocator<int>, int>,
			  "CoreHostAllocator must satisfy CoreAllocatorFor");

/* Raw memcpy-backed byte arena bound to a ChunkAllocatorOps instance. */
class ChunkByteArena {
public:
	explicit ChunkByteArena(const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps(),
							void *context = nullptr) noexcept
		: ops_(ops != nullptr ? ops : GetDefaultChunkAllocatorOps()),
		  context_(context != nullptr ? context : ops_->capture_context())
	{
	}

	ChunkByteArena(const ChunkByteArena &other)
		: ops_(other.ops_ != nullptr ? other.ops_ : GetDefaultChunkAllocatorOps()),
		  context_(ops_->capture_context() != nullptr ? ops_->capture_context() : other.context_)
	{
		if (other.size_ > 0)
		{
			reserve(other.size_);
			std::memcpy(data_, other.data_, other.size_);
			size_ = other.size_;
		}
	}

	ChunkByteArena(ChunkByteArena &&other) noexcept
		: data_(other.data_),
		  size_(other.size_),
		  capacity_(other.capacity_),
		  ops_(other.ops_),
		  context_(other.context_)
	{
		other.data_ = nullptr;
		other.size_ = 0;
		other.capacity_ = 0;
	}

	ChunkByteArena &operator=(const ChunkByteArena &other)
	{
		if (this == &other)
			return *this;
		if (other.size_ == 0)
		{
			size_ = 0;
			return *this;
		}
		if (other.size_ > capacity_)
			reserve(other.size_);
		std::memcpy(data_, other.data_, other.size_);
		size_ = other.size_;
		return *this;
	}

	ChunkByteArena &operator=(ChunkByteArena &&other) noexcept
	{
		if (this == &other)
			return *this;
		if (data_ != nullptr)
			ops_->free_ptr(context_, data_);
		data_ = other.data_;
		size_ = other.size_;
		capacity_ = other.capacity_;
		ops_ = other.ops_;
		context_ = other.context_;
		other.data_ = nullptr;
		other.size_ = 0;
		other.capacity_ = 0;
		return *this;
	}

	~ChunkByteArena() noexcept
	{
		if (data_ != nullptr)
			ops_->free_ptr(context_, data_);
	}

	const char *data() const noexcept { return data_; }
	char *data() noexcept { return data_; }
	size_t size() const noexcept { return size_; }
	size_t capacity() const noexcept { return capacity_; }
	bool empty() const noexcept { return size_ == 0; }
	void clear() noexcept { size_ = 0; }

	void release_if_oversized(size_t max_retained_bytes) noexcept
	{
		size_ = 0;
		if (__builtin_expect(capacity_ > max_retained_bytes && data_ != nullptr, 0))
		{
			const ChunkAllocatorOps *use_ops = (ops_ != nullptr) ? ops_ : GetDefaultChunkAllocatorOps();
			use_ops->free_ptr(context_, data_);
			data_ = nullptr;
			capacity_ = 0;
		}
	}

	static size_t compute_next_capacity(size_t current_cap, size_t required) noexcept
	{
		if (required <= kChunkArenaLinearGrowthThreshold)
		{
			const size_t doubled = std::max<size_t>(4096u, current_cap * 2u);
			return std::max<size_t>(
				required,
				std::min<size_t>(doubled, kChunkArenaLinearGrowthThreshold));
		}
		const size_t slack = (current_cap > 0)
			? std::min<size_t>(current_cap / 8u, 4u * 1024u * 1024u)
			: 0u;
		constexpr size_t kAlign = 64u * 1024u;
		size_t target = required + slack;
		if (target < required)
			target = required;
		const size_t aligned = (target + (kAlign - 1u)) & ~(kAlign - 1u);
		if (aligned >= required)
			target = aligned;
		if (required <= kMaxDataChunkStringBytes && target > kMaxDataChunkStringBytes)
			target = kMaxDataChunkStringBytes;
		return target;
	}

	void reserve(size_t new_cap)
	{
		if (new_cap <= capacity_)
			return;
		const ChunkAllocatorOps *use_ops = (ops_ != nullptr) ? ops_ : GetDefaultChunkAllocatorOps();
		void *ctx = (context_ != nullptr) ? context_ : use_ops->capture_context();
		char *next = static_cast<char *>(use_ops->alloc_aligned(ctx, new_cap, sizeof(void *), false));
		if (data_ != nullptr)
		{
			if (size_ > 0)
				std::memcpy(next, data_, size_);
			use_ops->free_ptr(context_, data_);
		}
		data_ = next;
		capacity_ = new_cap;
	}

	void resize(size_t new_size)
	{
		if (new_size > capacity_)
			reserve(new_size);
		size_ = new_size;
	}

	void shrink_to_fit()
	{
		const ChunkAllocatorOps *use_ops = (ops_ != nullptr) ? ops_ : GetDefaultChunkAllocatorOps();
		if (size_ == 0)
		{
			if (data_ != nullptr)
			{
				use_ops->free_ptr(context_, data_);
				data_ = nullptr;
				capacity_ = 0;
			}
			return;
		}
		if (size_ < capacity_)
		{
			void *ctx = (context_ != nullptr) ? context_ : use_ops->capture_context();
			char *next = static_cast<char *>(use_ops->alloc_aligned(ctx, size_, sizeof(void *), false));
			std::memcpy(next, data_, size_);
			use_ops->free_ptr(context_, data_);
			data_ = next;
			capacity_ = size_;
		}
	}

	void append(const char *src, size_t len)
	{
		if (len == 0)
			return;
		const size_t required = size_ + len;
		if (__builtin_expect(required > capacity_, 0))
			reserve(compute_next_capacity(capacity_, required));
		std::memcpy(data_ + size_, src, len);
		size_ = required;
	}

private:
	char *data_ = nullptr;
	size_t size_ = 0;
	size_t capacity_ = 0;
	const ChunkAllocatorOps *ops_ = GetDefaultChunkAllocatorOps();
	void *context_ = nullptr;
};

}  // namespace yaap::core
