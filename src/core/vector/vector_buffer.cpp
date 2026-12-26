#include "vector/vector_buffer.hpp"
#include "vector/string_view.hpp"
#include "types/decimal.hpp"

#include <stdexcept>

namespace yaap::core {

constexpr uint32_t VectorBufferPool::kSizeClassBytes[VectorBufferPool::kNumSizeClasses];

VectorBufferPool *
VectorBufferPool::Create(ChunkMemoryResource resource)
{
	void *mem = resource.AllocAligned(
		sizeof(VectorBufferPool), alignof(VectorBufferPool), false);
	return new (mem) VectorBufferPool(resource);
}

VectorBufferPool::VectorBufferPool(ChunkMemoryResource resource) noexcept
	: resource_(resource)
{
}

VectorBufferPool::~VectorBufferPool() noexcept
{
	TrimFreeLists();
}

void
VectorBufferPool::ReleaseHandle() noexcept
{
	assert(handle_refs_ > 0);
	if (--handle_refs_ == 0)
	{
		TrimFreeLists();
		if (outstanding_slabs_ == 0)
		{
			ChunkMemoryResource res = resource_;
			this->~VectorBufferPool();
			res.Free(this);
		}
	}
}

void
VectorBufferPool::TrimFreeLists() noexcept
{
	for (size_t cls = 0; cls < kNumSizeClasses; ++cls)
	{
		VectorBufferHeader *cur = free_lists_[cls];
		free_lists_[cls] = nullptr;
		free_counts_[cls] = 0;
		while (cur != nullptr)
		{
			VectorBufferHeader *next = cur->next_free;
			cur->next_free = nullptr;
			FreeRawSlab(cur);
			cur = next;
		}
	}
}

uint8_t
VectorBufferPool::ClassifyBytes(uint32_t min_bytes) noexcept
{
	for (uint8_t i = 0; i < kNumSizeClasses; ++i)
	{
		if (min_bytes <= kSizeClassBytes[i])
			return i;
	}
	return kUnpooledSizeClass;
}

uint32_t
VectorBufferPool::RequiredPrimaryBytes(PhysicalType bank_type, uint16_t capacity) noexcept
{
	switch (CanonicalBankType(bank_type))
	{
		case PhysicalType::INT8:    return static_cast<uint32_t>(capacity) * sizeof(uint8_t);
		case PhysicalType::INT16:   return static_cast<uint32_t>(capacity) * sizeof(int16_t);
		case PhysicalType::INT32:   return static_cast<uint32_t>(capacity) * sizeof(int32_t);
		case PhysicalType::UINT32:  return static_cast<uint32_t>(capacity) * sizeof(uint32_t);
		case PhysicalType::INT64:   return static_cast<uint32_t>(capacity) * sizeof(int64_t);
		case PhysicalType::INT128:  return static_cast<uint32_t>(capacity) * sizeof(NumericWideInt);
		case PhysicalType::FLOAT32: return static_cast<uint32_t>(capacity) * sizeof(float);
		case PhysicalType::FLOAT64: return static_cast<uint32_t>(capacity) * sizeof(double);
		case PhysicalType::STRING:  return static_cast<uint32_t>(capacity) * sizeof(YaapStringView);
		default:                    return 0u;
	}
}

BufferPtr
VectorBufferPool::Allocate(VectorBufferKind kind, uint32_t min_bytes, bool zero_payload)
{
	const uint32_t safe_min = (min_bytes == 0) ? 64u : min_bytes;
	const uint8_t cls = ClassifyBytes(safe_min);
	if (cls != kUnpooledSizeClass && free_lists_[cls] != nullptr)
	{
		VectorBufferHeader *hdr = free_lists_[cls];
		free_lists_[cls] = hdr->next_free;
		hdr->next_free = nullptr;
		assert(free_counts_[cls] > 0);
		--free_counts_[cls];
		hdr->ref_count = 1u;
		hdr->kind = kind;
		hdr->used_bytes = 0u;
		if (kind == VectorBufferKind::kValidity)
		{
			new (hdr->payload()) EvalValidityMask();
		}
		else if (zero_payload)
		{
			std::memset(hdr->payload(), 0, safe_min);
		}
		return BufferPtr::Adopt(hdr);
	}

	const uint32_t payload_cap = (cls != kUnpooledSizeClass)
		? kSizeClassBytes[cls]
		: ((safe_min + 63u) & ~63u);
	const size_t total_bytes = sizeof(VectorBufferHeader) + static_cast<size_t>(payload_cap);
	void *raw = resource_.AllocAligned(total_bytes, kVectorSimdAlignment, false);
	auto *hdr = static_cast<VectorBufferHeader *>(raw);
	hdr->ref_count = 1u;
	hdr->kind = kind;
	hdr->size_class = cls;
	hdr->_pad0 = 0;
	hdr->capacity_bytes = payload_cap;
	hdr->used_bytes = 0u;
	hdr->owner_pool = this;
	hdr->next_free = nullptr;
	hdr->resource = resource_;
	++outstanding_slabs_;

	if (kind == VectorBufferKind::kValidity)
	{
		new (hdr->payload()) EvalValidityMask();
	}
	else if (zero_payload)
	{
		std::memset(hdr->payload(), 0, payload_cap);
	}
	return BufferPtr::Adopt(hdr);
}

BufferPtr
VectorBufferPool::AllocatePrimaryData(PhysicalType bank_type,
									  uint16_t capacity,
									  bool zero_payload)
{
	const uint32_t bytes = RequiredPrimaryBytes(bank_type, capacity);
	assert(bytes > 0);
	return Allocate(VectorBufferKind::kPrimaryData, bytes, zero_payload);
}

BufferPtr
VectorBufferPool::AllocateValidity()
{
	return Allocate(VectorBufferKind::kValidity, sizeof(EvalValidityMask), false);
}

BufferPtr
VectorBufferPool::AllocateSelection(uint16_t capacity)
{
	return Allocate(VectorBufferKind::kSelection,
					static_cast<uint32_t>(capacity) * sizeof(uint16_t),
					false);
}

BufferPtr
VectorBufferPool::AllocateStringHeap(uint32_t min_bytes)
{
	const uint32_t target = std::max<uint32_t>(min_bytes, 8192u);
	return Allocate(VectorBufferKind::kStringHeap, target, false);
}

void
VectorBufferPool::FreeRawSlab(VectorBufferHeader *hdr) noexcept
{
	assert(outstanding_slabs_ > 0);
	--outstanding_slabs_;
	ChunkMemoryResource res = hdr->resource;
	res.Free(hdr);
}

void
VectorBufferPool::Recycle(VectorBufferHeader *hdr) noexcept
{
	const uint8_t cls = hdr->size_class;
	if (handle_refs_ > 0 && cls < kNumSizeClasses && free_counts_[cls] < kMaxFreePerClass)
	{
		hdr->used_bytes = 0u;
		hdr->next_free = free_lists_[cls];
		free_lists_[cls] = hdr;
		++free_counts_[cls];
		return;
	}

	FreeRawSlab(hdr);
	if (handle_refs_ == 0 && outstanding_slabs_ == 0)
	{
		ChunkMemoryResource res = resource_;
		this->~VectorBufferPool();
		res.Free(this);
	}
}

void
RecycleOrFreeVectorBuffer(VectorBufferHeader *hdr) noexcept
{
	if (hdr == nullptr)
		return;
	if (hdr->owner_pool != nullptr)
	{
		hdr->owner_pool->Recycle(hdr);
		return;
	}
	ChunkMemoryResource res = hdr->resource;
	res.Free(hdr);
}

namespace {

inline uint32_t
ComputeNextStringSlabBytes(const BufferPtr &current_primary, uint32_t needed)
{
	if (needed > kMaxDataChunkStringBytes)
		throw std::length_error(
			"pg_yaap string length exceeds maximum string payload limit while allocating StringBuffer");
	if (!current_primary)
		return std::max<uint32_t>(needed, 8192u);
	const uint32_t prev_cap = current_primary->capacity_bytes;
	const uint64_t doubled = std::min<uint64_t>(
		static_cast<uint64_t>(prev_cap) * 2ull,
		static_cast<uint64_t>(kMaxRetainedColumnStringBufferBytes));
	return static_cast<uint32_t>(std::max<uint64_t>(needed, std::max<uint64_t>(8192ull, doubled)));
}

}  // namespace

char *
StringBufferList::AppendBytesSlow(VectorBufferPool &pool, const char *src, uint32_t len)
{
	const uint32_t alloc_bytes = ComputeNextStringSlabBytes(primary_, len);
	if (primary_)
	{
		if (!primary_.IsUnique() || primary_->used_bytes > 0)
			extra_.push_back(std::move(primary_));
		else
			primary_.Reset();
	}
	primary_ = pool.AllocateStringHeap(alloc_bytes);
	char *dst = primary_->write_ptr();
	if (src != nullptr)
		std::memcpy(dst, src, len);
	primary_->used_bytes = len;
	return dst;
}

char *
StringBufferList::ReserveContiguousSlow(VectorBufferPool &pool,
										uint32_t min_bytes,
										uint32_t &out_avail)
{
	const uint32_t safe_min = std::max<uint32_t>(min_bytes, 1u);
	const uint32_t alloc_bytes = ComputeNextStringSlabBytes(primary_, safe_min);
	if (primary_)
	{
		if (!primary_.IsUnique() || primary_->used_bytes > 0)
			extra_.push_back(std::move(primary_));
		else
			primary_.Reset();
	}
	primary_ = pool.AllocateStringHeap(alloc_bytes);
	out_avail = primary_->remaining_bytes();
	return primary_->write_ptr();
}

}  // namespace yaap::core
