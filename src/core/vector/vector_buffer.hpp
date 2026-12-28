#pragma once

#include "vector/allocator.hpp"
#include "types/physical_type.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

namespace yaap::core {

class VectorBufferPool;

enum class VectorBufferKind : uint8_t {
	kPrimaryData = 0,
	kValidity = 1,
	kSelection = 2,
	kStringHeap = 3,
};

inline constexpr uint8_t kUnpooledSizeClass = 0xFFu;

/*
 * Exact 64-byte intrusive slab header placed immediately before the 64-byte
 * SIMD-aligned payload (Velox AlignedBuffer layout).
 *
 * Single-process, single-thread invariant:
 *   DataChunk and ColumnVector never cross PostgreSQL bgworker boundaries
 *   (cross-process transfer uses DSA TupleDataCollection). Thus ref_count is a
 *   plain non-atomic uint32_t, making Reference/Slice/CoW zero-LOCK-prefix fast.
 */
struct alignas(kVectorSimdAlignment) VectorBufferHeader {
	uint32_t ref_count;
	VectorBufferKind kind;
	uint8_t size_class;
	uint16_t _pad0;
	uint32_t capacity_bytes;
	uint32_t used_bytes;
	VectorBufferPool *owner_pool;
	VectorBufferHeader *next_free;
	ChunkMemoryResource resource;
	uint8_t _pad_to_64[64 - 16 - sizeof(void *) * 2 - sizeof(ChunkMemoryResource)];

	inline uint8_t *payload() noexcept
	{
		return reinterpret_cast<uint8_t *>(this + 1);
	}

	inline const uint8_t *payload() const noexcept
	{
		return reinterpret_cast<const uint8_t *>(this + 1);
	}

	template <typename T>
	inline T *as() noexcept
	{
		return reinterpret_cast<T *>(payload());
	}

	template <typename T>
	inline const T *as() const noexcept
	{
		return reinterpret_cast<const T *>(payload());
	}

	inline uint32_t remaining_bytes() const noexcept
	{
		return capacity_bytes >= used_bytes ? (capacity_bytes - used_bytes) : 0u;
	}

	inline char *write_ptr() noexcept
	{
		return reinterpret_cast<char *>(payload()) + used_bytes;
	}
};

static_assert(sizeof(VectorBufferHeader) == kVectorSimdAlignment,
			  "VectorBufferHeader must be exactly 64 bytes to preserve SIMD payload alignment");

void RecycleOrFreeVectorBuffer(VectorBufferHeader *hdr) noexcept;

/*
 * Non-atomic intrusive smart pointer owning a VectorBufferHeader.
 */
class BufferPtr {
public:
	constexpr BufferPtr() noexcept = default;
	constexpr BufferPtr(std::nullptr_t) noexcept : hdr_(nullptr) {}

	static BufferPtr Adopt(VectorBufferHeader *hdr) noexcept
	{
		return BufferPtr(hdr, AdoptTag{});
	}

	static BufferPtr Retain(VectorBufferHeader *hdr) noexcept
	{
		if (hdr != nullptr)
			++hdr->ref_count;
		return BufferPtr(hdr, AdoptTag{});
	}

	BufferPtr(const BufferPtr &other) noexcept : hdr_(other.hdr_)
	{
		if (hdr_ != nullptr)
			++hdr_->ref_count;
	}

	BufferPtr(BufferPtr &&other) noexcept : hdr_(other.hdr_)
	{
		other.hdr_ = nullptr;
	}

	BufferPtr &operator=(const BufferPtr &other) noexcept
	{
		if (hdr_ == other.hdr_)
			return *this;
		if (other.hdr_ != nullptr)
			++other.hdr_->ref_count;
		Reset();
		hdr_ = other.hdr_;
		return *this;
	}

	BufferPtr &operator=(BufferPtr &&other) noexcept
	{
		if (this == &other)
			return *this;
		Reset();
		hdr_ = other.hdr_;
		other.hdr_ = nullptr;
		return *this;
	}

	BufferPtr &operator=(std::nullptr_t) noexcept
	{
		Reset();
		return *this;
	}

	~BufferPtr() noexcept
	{
		Reset();
	}

	inline void Reset() noexcept
	{
		if (hdr_ != nullptr)
		{
			VectorBufferHeader *h = hdr_;
			hdr_ = nullptr;
			assert(h->ref_count > 0);
			if (--h->ref_count == 0)
				RecycleOrFreeVectorBuffer(h);
		}
	}

	inline VectorBufferHeader *header() const noexcept { return hdr_; }
	inline VectorBufferHeader *operator->() const noexcept { return hdr_; }
	inline explicit operator bool() const noexcept { return hdr_ != nullptr; }

	inline uint32_t RefCount() const noexcept
	{
		return hdr_ != nullptr ? hdr_->ref_count : 0u;
	}

	inline bool IsUnique() const noexcept
	{
		return hdr_ != nullptr && hdr_->ref_count == 1u;
	}

	inline uint8_t *data() const noexcept
	{
		return hdr_ != nullptr ? hdr_->payload() : nullptr;
	}

	template <typename T>
	inline T *as() const noexcept
	{
		return hdr_ != nullptr ? hdr_->as<T>() : nullptr;
	}

	inline bool operator==(const BufferPtr &other) const noexcept { return hdr_ == other.hdr_; }
	inline bool operator!=(const BufferPtr &other) const noexcept { return hdr_ != other.hdr_; }
	inline bool operator==(std::nullptr_t) const noexcept { return hdr_ == nullptr; }
	inline bool operator!=(std::nullptr_t) const noexcept { return hdr_ != nullptr; }

private:
	struct AdoptTag {};
	constexpr BufferPtr(VectorBufferHeader *hdr, AdoptTag) noexcept : hdr_(hdr) {}

	VectorBufferHeader *hdr_ = nullptr;
};

/*
 * Size-classed per-context slab cache for ColumnVector buffers.
 *
 * Lifetime contract:
 *   Allocated via CoreHostObject and held via VectorBufferPoolPtr. Even if all
 *   pool handles are dropped while a BufferPtr outlives the pool, the pool object
 *   stays alive (draining idle freelists immediately) until the last outstanding
 *   slab drops to ref_count == 0, preventing dangling owner_pool pointers.
 */
class VectorBufferPool : public CoreHostObject {
public:
	/* Size classes covering ValidityMask<2048> (320B), 1B/2B/4B/8B/16B x 2048
	 * columns, uint16_t[2048] dictionaries (4 KiB), and string slabs up to 1 MiB. */
	static constexpr size_t kNumSizeClasses = 9;
	static constexpr uint32_t kSizeClassBytes[kNumSizeClasses] = {
		static_cast<uint32_t>(sizeof(EvalValidityMask)), /* 320 B  */
		2048u,                                           /* 2 KiB  */
		4096u,                                           /* 4 KiB  */
		8192u,                                           /* 8 KiB  */
		16384u,                                          /* 16 KiB */
		32768u,                                          /* 32 KiB */
		65536u,                                          /* 64 KiB */
		262144u,                                         /* 256 KiB */
		1048576u,                                        /* 1 MiB  */
	};
	static constexpr uint32_t kMaxFreePerClass = 64u;

	static VectorBufferPool *Create(ChunkMemoryResource resource = ChunkMemoryResource::Default());

	void RetainHandle() noexcept { ++handle_refs_; }
	void ReleaseHandle() noexcept;

	BufferPtr Allocate(VectorBufferKind kind, uint32_t min_bytes, bool zero_payload = false);
	BufferPtr AllocatePrimaryData(PhysicalType bank_type, uint16_t capacity, bool zero_payload = false);
	BufferPtr AllocateValidity();
	BufferPtr AllocateSelection(uint16_t capacity = kDefaultChunkCapacity);
	BufferPtr AllocateStringHeap(uint32_t min_bytes);

	void TrimFreeLists() noexcept;

	const ChunkMemoryResource &resource() const noexcept { return resource_; }
	uint32_t outstanding_slabs() const noexcept { return outstanding_slabs_; }

	static uint8_t ClassifyBytes(uint32_t min_bytes) noexcept;
	static uint32_t RequiredPrimaryBytes(PhysicalType bank_type, uint16_t capacity) noexcept;

private:
	friend void RecycleOrFreeVectorBuffer(VectorBufferHeader *hdr) noexcept;

	explicit VectorBufferPool(ChunkMemoryResource resource) noexcept;
	~VectorBufferPool() noexcept;

	void Recycle(VectorBufferHeader *hdr) noexcept;
	void FreeRawSlab(VectorBufferHeader *hdr) noexcept;

	ChunkMemoryResource resource_;
	VectorBufferHeader *free_lists_[kNumSizeClasses]{};
	uint32_t free_counts_[kNumSizeClasses]{};
	uint32_t handle_refs_ = 1;
	uint32_t outstanding_slabs_ = 0;
};

/*
 * Intrusive non-atomic handle to a VectorBufferPool.
 */
class VectorBufferPoolPtr {
public:
	constexpr VectorBufferPoolPtr() noexcept = default;
	constexpr VectorBufferPoolPtr(std::nullptr_t) noexcept : pool_(nullptr) {}

	static VectorBufferPoolPtr Create(ChunkMemoryResource resource = ChunkMemoryResource::Default())
	{
		return VectorBufferPoolPtr(VectorBufferPool::Create(resource), AdoptTag{});
	}

	static VectorBufferPoolPtr Retain(VectorBufferPool *pool) noexcept
	{
		if (pool != nullptr)
			pool->RetainHandle();
		return VectorBufferPoolPtr(pool, AdoptTag{});
	}

	VectorBufferPoolPtr(const VectorBufferPoolPtr &other) noexcept : pool_(other.pool_)
	{
		if (pool_ != nullptr)
			pool_->RetainHandle();
	}

	VectorBufferPoolPtr(VectorBufferPoolPtr &&other) noexcept : pool_(other.pool_)
	{
		other.pool_ = nullptr;
	}

	VectorBufferPoolPtr &operator=(const VectorBufferPoolPtr &other) noexcept
	{
		if (pool_ == other.pool_)
			return *this;
		if (other.pool_ != nullptr)
			other.pool_->RetainHandle();
		Reset();
		pool_ = other.pool_;
		return *this;
	}

	VectorBufferPoolPtr &operator=(VectorBufferPoolPtr &&other) noexcept
	{
		if (this == &other)
			return *this;
		Reset();
		pool_ = other.pool_;
		other.pool_ = nullptr;
		return *this;
	}

	~VectorBufferPoolPtr() noexcept
	{
		Reset();
	}

	void Reset() noexcept
	{
		if (pool_ != nullptr)
		{
			VectorBufferPool *p = pool_;
			pool_ = nullptr;
			p->ReleaseHandle();
		}
	}

	VectorBufferPool *get() const noexcept { return pool_; }
	VectorBufferPool *operator->() const noexcept { return pool_; }
	explicit operator bool() const noexcept { return pool_ != nullptr; }

private:
	struct AdoptTag {};
	constexpr VectorBufferPoolPtr(VectorBufferPool *p, AdoptTag) noexcept : pool_(p) {}

	VectorBufferPool *pool_ = nullptr;
};

/*
 * Inline-1 small list of string heap slabs owned/shared by a ColumnVector or
 * DataChunk. Zero heap allocations in the common case (0 or 1 string slab);
 * never relocates live string slabs when growing so existing YaapStringView
 * pointers never dangle or require pointer rebasing.
 */
class StringBufferList {
public:
	StringBufferList() noexcept = default;

	explicit StringBufferList(const ChunkAllocatorOps *ops, void *ctx = nullptr) noexcept
		: extra_(CoreHostAllocator<BufferPtr>(ops, ctx))
	{
	}

	void RebindAllocator(const ChunkAllocatorOps *ops, void *ctx) noexcept
	{
		CoreHostAllocator<BufferPtr> target(ops, ctx);
		if (extra_.empty() && extra_.get_allocator() != target)
			extra_ = CoreHostVector<BufferPtr>(target);
	}

	bool Empty() const noexcept
	{
		return !primary_ && extra_.empty();
	}

	size_t SlabCount() const noexcept
	{
		return (primary_ ? 1u : 0u) + extra_.size();
	}

	const BufferPtr &primary() const noexcept { return primary_; }
	const CoreHostVector<BufferPtr> &extra() const noexcept { return extra_; }

	void Clear() noexcept
	{
		primary_.Reset();
		extra_.clear();
	}

	/* Velox keepAtMostOneStringBuffer policy: drop extra slabs, and retain
	 * primary_ (with used_bytes = 0) only if uniquely owned and <= max_bytes. */
	void PrepareForReuse(uint32_t max_retained_bytes = kMaxRetainedColumnStringBufferBytes) noexcept
	{
		extra_.clear();
		if (!primary_)
			return;
		if (primary_.IsUnique() && primary_->capacity_bytes <= max_retained_bytes)
		{
			primary_->used_bytes = 0;
			return;
		}
		primary_.Reset();
	}

	bool Contains(const VectorBufferHeader *hdr) const noexcept
	{
		if (hdr == nullptr)
			return true;
		if (primary_.header() == hdr)
			return true;
		for (const BufferPtr &b : extra_)
		{
			if (b.header() == hdr)
				return true;
		}
		return false;
	}

	void AddSharedRef(const BufferPtr &buf)
	{
		if (!buf || Contains(buf.header()))
			return;
		if (!primary_)
			primary_ = buf;
		else
			extra_.push_back(buf);
	}

	void AddSharedRefsFrom(const StringBufferList &other)
	{
		if (other.primary_)
			AddSharedRef(other.primary_);
		for (const BufferPtr &b : other.extra_)
			AddSharedRef(b);
	}

	char *AppendBytes(VectorBufferPool &pool, const char *src, uint32_t len)
	{
		assert(len > 0);
		if (primary_ && primary_.IsUnique() && primary_->remaining_bytes() >= len)
		{
			char *dst = primary_->write_ptr();
			if (src != nullptr)
				std::memcpy(dst, src, len);
			primary_->used_bytes += len;
			return dst;
		}
		return AppendBytesSlow(pool, src, len);
	}

	char *ReserveContiguous(VectorBufferPool &pool, uint32_t min_bytes, uint32_t &out_avail)
	{
		if (primary_ && primary_.IsUnique() && primary_->remaining_bytes() >= min_bytes)
		{
			out_avail = primary_->remaining_bytes();
			return primary_->write_ptr();
		}
		return ReserveContiguousSlow(pool, min_bytes, out_avail);
	}

	void CommitContiguous(uint32_t written_bytes) noexcept
	{
		if (written_bytes == 0)
			return;
		assert(primary_ && primary_.IsUnique());
		assert(written_bytes <= primary_->remaining_bytes());
		primary_->used_bytes += written_bytes;
	}

private:
	char *AppendBytesSlow(VectorBufferPool &pool, const char *src, uint32_t len);
	char *ReserveContiguousSlow(VectorBufferPool &pool, uint32_t min_bytes, uint32_t &out_avail);

	BufferPtr primary_;
	CoreHostVector<BufferPtr> extra_;
};

}  // namespace yaap::core
