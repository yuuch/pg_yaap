#pragma once

#include "types/decimal.hpp"
#include "types/physical_type.hpp"
#include "util/bitmask_util.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace yaap::core {

inline constexpr uint16_t DEFAULT_CHUNK_SIZE = kDefaultChunkCapacity;
inline constexpr size_t kVectorSimdAlignment = 64;
inline constexpr uint16_t kDataChunkInlineSlots = 16;
inline constexpr uint16_t kDataChunkMaxSlots = 192;
inline constexpr uint32_t kVecStringInlineOffset = UINT32_MAX;
/* Matches PostgreSQL MaxAllocSize (1 GiB - 1), the maximum valid varlena payload. */
inline constexpr uint32_t kMaxDataChunkStringBytes = 0x3fffffffu;
/* Soft per-chunk string payload target (8 MiB) so multi-row TOAST scans yield
 * chunks early instead of packing 2048 large varlenas into one DataChunk. */
inline constexpr size_t kTargetDataChunkStringBytes = 8u * 1024u * 1024u;
/* Maximum string arena capacity retained across DataChunk::reset_lightweight()
 * (4 MiB); larger transient TOAST buffers are released immediately. */
inline constexpr size_t kMaxRetainedChunkStringArenaBytes = 4u * 1024u * 1024u;
/* Threshold (16 MiB) above which ChunkByteArena stops 2x capacity doubling. */
inline constexpr size_t kChunkArenaLinearGrowthThreshold = 16u * 1024u * 1024u;

/*
 * Host-pluggable allocator operations for DataChunk slabs, byte arenas, and
 * expression scratch buffers. Defaults to aligned C++ heap allocation in pure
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
};

/*
 * Host-allocator-backed base class and STL allocator for core runtime objects
 * (ExprProgram, MaskFrame, HostScalarFunction) so allocations bind to the active
 * PostgreSQL MemoryContext in the extension while falling back to the C++ heap
 * in standalone core unit tests.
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
		return CoreHostAllocator();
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

struct SelectionVector {
	uint16_t row_ids[kDefaultChunkCapacity];
	uint16_t count = 0;

	void clear() noexcept { count = 0; }
	void init_identity(uint16_t n) noexcept
	{
		count = n;
		for (uint16_t i = 0; i < n; ++i)
			row_ids[i] = i;
	}
};

struct VecStringRef {
	uint32_t len = 0;
	uint32_t offset = 0;
	uint64_t prefix = 0;
};
static_assert(sizeof(VecStringRef) == 16, "VecStringRef must remain 16 bytes");

struct VecDictionaryDesc {
	bool active = false;
	uint8_t source_slot = 0;
	PhysicalType ptype = PhysicalType::INVALID;
	uint8_t _pad = 0;
	uint16_t dict_size = 0;
};
static_assert(std::is_trivially_copyable_v<VecDictionaryDesc>);

inline bool
VecStringRefIsInline(const VecStringRef &ref) noexcept
{
	return ref.len > 0 && ref.len <= 8 && ref.offset == kVecStringInlineOffset;
}

inline const char *
VecStringRefDataPtr(const VecStringRef &ref, const char *arena_base) noexcept
{
	if (ref.len == 0)
		return "";
	if (VecStringRefIsInline(ref))
		return reinterpret_cast<const char *>(&ref.prefix);
	if (arena_base == nullptr)
		return nullptr;
	return arena_base + ref.offset;
}

inline const char *
VecStringRefDataPtr(VecStringRef &&, const char *) = delete;

/*
 * Lazy, 64-byte-aligned column bank. Eliminates static inline bloat while
 * reusing allocated column slabs across chunk resets.
 */
template <typename T, uint16_t Capacity>
struct DataChunkColumnBank {
	T *ptrs[kDataChunkMaxSlots];
	uint16_t max_slot_count;
	void *owner_ctx;
	const ChunkAllocatorOps *ops;

	explicit DataChunkColumnBank(const ChunkAllocatorOps *alloc_ops = GetDefaultChunkAllocatorOps()) noexcept
		: max_slot_count(0),
		  owner_ctx((alloc_ops != nullptr ? alloc_ops : GetDefaultChunkAllocatorOps())->capture_context()),
		  ops(alloc_ops != nullptr ? alloc_ops : GetDefaultChunkAllocatorOps())
	{
		std::memset(ptrs, 0, sizeof(ptrs));
	}

	~DataChunkColumnBank() noexcept
	{
		const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
		for (uint16_t i = 0; i < max_slot_count; ++i)
		{
			if (ptrs[i] != nullptr)
			{
				use_ops->free_ptr(owner_ctx, ptrs[i]);
				ptrs[i] = nullptr;
			}
		}
	}

	DataChunkColumnBank(const DataChunkColumnBank &other)
		: max_slot_count(0),
		  owner_ctx((other.ops != nullptr ? other.ops : GetDefaultChunkAllocatorOps())->capture_context()),
		  ops(other.ops != nullptr ? other.ops : GetDefaultChunkAllocatorOps())
	{
		std::memset(ptrs, 0, sizeof(ptrs));
		copy_active_rows(other, Capacity);
	}

	DataChunkColumnBank &operator=(const DataChunkColumnBank &other)
	{
		if (this == &other)
			return *this;
		copy_active_rows(other, Capacity);
		return *this;
	}

	void copy_active_rows(const DataChunkColumnBank &other, uint16_t row_limit)
	{
		const uint16_t n = std::min<uint16_t>(row_limit, Capacity);
		const uint16_t limit = std::max(other.max_slot_count, max_slot_count);
		for (uint16_t i = 0; i < limit; ++i)
		{
			if (i < other.max_slot_count && other.ptrs[i] != nullptr)
			{
				T *dst = (ptrs[i] != nullptr) ? ptrs[i] : allocate_slot(i);
				if (n > 0)
					std::memcpy(dst, other.ptrs[i], sizeof(T) * n);
			}
			else if (i < max_slot_count && ptrs[i] != nullptr && n > 0)
			{
				std::memset(ptrs[i], 0, sizeof(T) * n);
			}
		}
	}

	void copy_slot_rows(const DataChunkColumnBank &other, uint16_t slot, uint16_t row_limit)
	{
		if (slot >= other.max_slot_count || other.ptrs[slot] == nullptr)
			return;
		const uint16_t n = std::min<uint16_t>(row_limit, Capacity);
		if (n > 0)
		{
			T *dst = (ptrs[slot] != nullptr) ? ptrs[slot] : allocate_slot(slot);
			std::memcpy(dst, other.ptrs[slot], sizeof(T) * n);
		}
	}

	T *allocate_slot(uint16_t slot)
	{
		assert(slot < kDataChunkMaxSlots);
		if (ptrs[slot] == nullptr)
		{
			const ChunkAllocatorOps *use_ops = (ops != nullptr) ? ops : GetDefaultChunkAllocatorOps();
			void *ctx = (owner_ctx != nullptr) ? owner_ctx : use_ops->capture_context();
			ptrs[slot] = static_cast<T *>(
				use_ops->alloc_aligned(ctx,
									   sizeof(T) * Capacity,
									   kVectorSimdAlignment,
									   true));
			if constexpr (!std::is_trivially_default_constructible_v<T>)
			{
				for (uint16_t i = 0; i < Capacity; ++i)
					new (&ptrs[slot][i]) T();
			}
			if (slot + 1 > max_slot_count)
				max_slot_count = static_cast<uint16_t>(slot + 1);
		}
		return ptrs[slot];
	}

	inline T *operator[](size_t slot)
	{
		assert(slot < kDataChunkMaxSlots);
		T *p = ptrs[slot];
		if (__builtin_expect(p == nullptr, 0))
			return allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *operator[](size_t slot) const
	{
		assert(slot < kDataChunkMaxSlots);
		const T *p = ptrs[slot];
		if (__builtin_expect(p == nullptr, 0))
			return const_cast<DataChunkColumnBank *>(this)->allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *try_get(uint16_t slot) const noexcept
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline T *try_get(uint16_t slot) noexcept
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline bool has_slot(uint16_t slot) const noexcept
	{
		return slot < max_slot_count && ptrs[slot] != nullptr;
	}

	void zero_all(uint16_t row_limit = Capacity) noexcept
	{
		const uint16_t n = std::min<uint16_t>(row_limit, Capacity);
		if (n == 0)
			return;
		for (uint16_t i = 0; i < max_slot_count; ++i)
		{
			if (ptrs[i] != nullptr)
				std::memset(ptrs[i], 0, sizeof(T) * n);
		}
	}
};

struct VecConstantSlot {
	PhysicalType kind = PhysicalType::INVALID;
	bool is_null = false;
	union {
		uint64_t raw[2];
		uint8_t u8;
		int16_t i16;
		int32_t i32;
		uint32_t u32;
		int64_t i64;
		NumericWideInt i128;
		float f32;
		double f64;
		VecStringRef str;
	} val{{0, 0}};
};
static_assert(std::is_trivially_copyable_v<VecConstantSlot>);

enum class VecEncodingKind : uint8_t {
	FLAT = 0,
	CONSTANT = 1,
	DICTIONARY = 2,
};

/* Unified, zero-allocation descriptor over a single logical column slot so
 * vectorized kernels resolve encoding/null/data pointers once per chunk. */
struct ColumnVectorView {
	PhysicalType physical_type = PhysicalType::INT32;
	VecEncodingKind encoding = VecEncodingKind::FLAT;
	uint8_t slot = 0;
	uint8_t source_slot = 0;
	uint16_t dict_size = 0;
	const void *flat_data = nullptr;
	const ValidityMask<kDefaultChunkCapacity> *validity = nullptr;
	const uint16_t *dict_indices = nullptr;
	const VecConstantSlot *constant = nullptr;
	const char *string_arena_base = nullptr;
};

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
		/* Above 16 MiB, stop blind 2x doubling: align up to 64 KiB with bounded
		 * slack when growing an existing buffer, and avoid crossing MaxAllocSize
		 * unless required itself exceeds kMaxDataChunkStringBytes. */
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

template <uint16_t Capacity = kDefaultChunkCapacity>
struct alignas(kVectorSimdAlignment) DataChunk {
	static void *operator new(std::size_t size)
	{
		const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
		return ops->alloc_aligned(ops->capture_context(), size, alignof(DataChunk), false);
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
		{
			const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
			ops->free_ptr(nullptr, ptr);
		}
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
		{
			const ChunkAllocatorOps *ops = GetDefaultChunkAllocatorOps();
			ops->free_ptr(nullptr, ptr);
		}
	}

	uint16_t count;
	DataChunkColumnBank<uint8_t, Capacity> uint8_columns;
	DataChunkColumnBank<int16_t, Capacity> int16_columns;
	DataChunkColumnBank<int32_t, Capacity> int32_columns;
	DataChunkColumnBank<uint32_t, Capacity> uint32_columns;
	DataChunkColumnBank<int64_t, Capacity> int64_columns;
	DataChunkColumnBank<NumericWideInt, Capacity> int128_columns;
	DataChunkColumnBank<float, Capacity> float32_columns;
	DataChunkColumnBank<double, Capacity> double_columns;
	DataChunkColumnBank<VecStringRef, Capacity> string_columns;
	DataChunkColumnBank<ValidityMask<Capacity>, 1> validity_masks;
	DataChunkColumnBank<uint16_t, Capacity> dict_indices;
	VecDictionaryDesc dict[kDataChunkMaxSlots];
	uint64_t constant_slot_mask[3];
	uint64_t dict_slot_mask[3];
	/* DECIMAL vectors that may hold a special NUMERIC value: bit set = may.
	 * Unknown producers and every reset leave a slot marked "may". */
	uint64_t dec_special_slot_mask[3];
	VecConstantSlot constants[kDataChunkMaxSlots];
	SelectionVector sel;
	bool has_selection;
	bool any_dict_active;
	bool any_cross_slot_dict;
	bool any_const_active;
	ChunkByteArena string_arena;

	explicit DataChunk(const ChunkAllocatorOps *alloc_ops = GetDefaultChunkAllocatorOps())
		: count(0),
		  uint8_columns(alloc_ops),
		  int16_columns(alloc_ops),
		  int32_columns(alloc_ops),
		  uint32_columns(alloc_ops),
		  int64_columns(alloc_ops),
		  int128_columns(alloc_ops),
		  float32_columns(alloc_ops),
		  double_columns(alloc_ops),
		  string_columns(alloc_ops),
		  validity_masks(alloc_ops),
		  dict_indices(alloc_ops),
		  constant_slot_mask{0, 0, 0},
		  dict_slot_mask{0, 0, 0},
		  dec_special_slot_mask{~uint64_t{0}, ~uint64_t{0}, ~uint64_t{0}},
		  has_selection(false),
		  any_dict_active(false),
		  any_cross_slot_dict(false),
		  any_const_active(false),
		  string_arena(alloc_ops)
	{
		std::memset(dict, 0, sizeof(dict));
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
			dict[i].ptype = PhysicalType::INVALID;
	}

	DataChunk(const DataChunk &other)
		: count(0),
		  constant_slot_mask{0, 0, 0},
		  dict_slot_mask{0, 0, 0},
		  dec_special_slot_mask{~uint64_t{0}, ~uint64_t{0}, ~uint64_t{0}},
		  has_selection(false),
		  any_dict_active(false),
		  any_cross_slot_dict(false),
		  any_const_active(false)
	{
		std::memset(dict, 0, sizeof(dict));
		for (uint16_t i = 0; i < kDataChunkMaxSlots; ++i)
			dict[i].ptype = PhysicalType::INVALID;
		copy_from(other);
	}

	DataChunk &operator=(const DataChunk &other)
	{
		if (this != &other)
			copy_from(other);
		return *this;
	}

	void copy_from(const DataChunk &other)
	{
		count = other.count;
		uint8_columns.copy_active_rows(other.uint8_columns, other.count);
		int16_columns.copy_active_rows(other.int16_columns, other.count);
		int32_columns.copy_active_rows(other.int32_columns, other.count);
		uint32_columns.copy_active_rows(other.uint32_columns, other.count);
		int64_columns.copy_active_rows(other.int64_columns, other.count);
		int128_columns.copy_active_rows(other.int128_columns, other.count);
		float32_columns.copy_active_rows(other.float32_columns, other.count);
		double_columns.copy_active_rows(other.double_columns, other.count);
		string_columns.copy_active_rows(other.string_columns, other.count);
		const uint16_t max_vm_slots = std::max(other.validity_masks.max_slot_count,
											   validity_masks.max_slot_count);
		for (uint16_t slot = 0; slot < max_vm_slots; ++slot)
		{
			const ValidityMask<Capacity> *src = other.validity_masks.try_get(slot);
			if (src != nullptr && !src->all_valid)
				validity(static_cast<uint8_t>(slot)).copy_from(*src, other.count);
			else if (ValidityMask<Capacity> *dst = validity_masks.try_get(slot))
				dst->set_all_valid();
		}

		if (any_dict_active)
			clear_dictionaries();
		if (other.any_dict_active)
		{
			const uint16_t dict_rows = other.count;
			std::memcpy(dict_slot_mask, other.dict_slot_mask, sizeof(dict_slot_mask));
			any_dict_active = ((dict_slot_mask[0] | dict_slot_mask[1] | dict_slot_mask[2]) != 0);
			any_cross_slot_dict = other.any_cross_slot_dict;
			other.for_each_dict_slot([&](uint8_t slot) {
				dict[slot] = other.dict[slot];
				dict_indices.copy_slot_rows(other.dict_indices, slot, dict_rows);
				if (dict[slot].dict_size > dict_rows)
				{
					const uint8_t src = dict[slot].source_slot;
					const uint16_t ds = std::min<uint16_t>(dict[slot].dict_size, Capacity);
					switch (dict[slot].ptype)
					{
						case PhysicalType::INT8:    uint8_columns.copy_slot_rows(other.uint8_columns, src, ds); break;
						case PhysicalType::INT16:   int16_columns.copy_slot_rows(other.int16_columns, src, ds); break;
						case PhysicalType::INT32:   int32_columns.copy_slot_rows(other.int32_columns, src, ds); break;
						case PhysicalType::UINT32:  uint32_columns.copy_slot_rows(other.uint32_columns, src, ds); break;
						case PhysicalType::INT64:   int64_columns.copy_slot_rows(other.int64_columns, src, ds); break;
						case PhysicalType::INT128:  int128_columns.copy_slot_rows(other.int128_columns, src, ds); break;
						case PhysicalType::FLOAT32: float32_columns.copy_slot_rows(other.float32_columns, src, ds); break;
						case PhysicalType::FLOAT64: double_columns.copy_slot_rows(other.double_columns, src, ds); break;
						case PhysicalType::STRING:  string_columns.copy_slot_rows(other.string_columns, src, ds); break;
						default: break;
					}
					const ValidityMask<Capacity> *src_vm = other.validity_masks.try_get(src);
					if (src_vm != nullptr && !src_vm->all_valid)
						validity(src).copy_from(*src_vm, ds);
				}
			});
		}

		any_const_active = other.any_const_active;
		std::memcpy(constant_slot_mask, other.constant_slot_mask, sizeof(constant_slot_mask));
		std::memcpy(dec_special_slot_mask, other.dec_special_slot_mask, sizeof(dec_special_slot_mask));
		if (other.any_const_active)
		{
			for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
			{
				if (other.has_constant_bit(static_cast<uint8_t>(slot)))
					constants[slot] = other.constants[slot];
				else
					constants[slot].kind = PhysicalType::INVALID;
			}
		}

		has_selection = other.has_selection;
		if (other.has_selection)
		{
			sel.count = other.sel.count;
			if (sel.count > 0)
				std::memcpy(sel.row_ids, other.sel.row_ids, sel.count * sizeof(uint16_t));
		}
		else
		{
			sel.clear();
		}

		string_arena = other.string_arena;
	}

	inline uint16_t logical_count() const noexcept
	{
		return has_selection ? sel.count : count;
	}

	inline uint16_t physical_row(uint16_t logical_idx) const noexcept
	{
		return has_selection ? sel.row_ids[logical_idx] : logical_idx;
	}

	inline bool has_constant_bit(uint8_t slot) const noexcept
	{
		return (constant_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	inline void set_constant_bit(uint8_t slot) noexcept
	{
		constant_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
		any_const_active = true;
	}

	inline void clear_constant(uint8_t slot) noexcept
	{
		if (!any_const_active || !has_constant_bit(slot))
			return;
		constant_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		constants[slot].kind = PhysicalType::INVALID;
		constants[slot].is_null = false;
		any_const_active =
			((constant_slot_mask[0] | constant_slot_mask[1] | constant_slot_mask[2]) != 0);
	}

	void clear_constants() noexcept
	{
		if (!any_const_active)
			return;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (has_constant_bit(static_cast<uint8_t>(slot)))
			{
				constants[slot].kind = PhysicalType::INVALID;
				constants[slot].is_null = false;
			}
		}
		constant_slot_mask[0] = 0;
		constant_slot_mask[1] = 0;
		constant_slot_mask[2] = 0;
		any_const_active = false;
	}

	inline bool is_constant(uint8_t slot) const noexcept
	{
		return any_const_active && has_constant_bit(slot);
	}

	inline bool has_any_constant() const noexcept
	{
		return any_const_active;
	}

	inline bool has_dec_special_bit(uint8_t slot) const noexcept
	{
		return (dec_special_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	/* This DECIMAL vector may hold a special NUMERIC value. */
	inline void set_dec_may_have_special(uint8_t slot) noexcept
	{
		dec_special_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
	}

	/* Promise: this DECIMAL vector holds no special NUMERIC value. */
	inline void clear_dec_special_bit(uint8_t slot) noexcept
	{
		dec_special_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
	}

	void set_null_constant(uint8_t slot, PhysicalType ptype) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = CanonicalBankType(ptype);
		cs.is_null = true;
		set_constant_bit(slot);
	}

	void set_uint8_constant(uint8_t slot, uint8_t value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::INT8;
		cs.is_null = null_flag;
		cs.val.u8 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int16_constant(uint8_t slot, int16_t value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::INT16;
		cs.is_null = null_flag;
		cs.val.i16 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int32_constant(uint8_t slot, int32_t value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::INT32;
		cs.is_null = null_flag;
		cs.val.i32 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_uint32_constant(uint8_t slot, uint32_t value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::UINT32;
		cs.is_null = null_flag;
		cs.val.u32 = null_flag ? 0 : value;
		set_constant_bit(slot);
	}

	void set_int64_constant(uint8_t slot, int64_t value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::INT64;
		cs.is_null = null_flag;
		cs.val.i64 = null_flag ? 0 : value;
		set_constant_bit(slot);
		dec_special_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		if (!null_flag && IsDecimalSpecial(value))
			set_dec_may_have_special(slot);
	}

	void set_int128_constant(uint8_t slot, NumericWideInt value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::INT128;
		cs.is_null = null_flag;
		cs.val.i128 = null_flag ? WideIntFromInt64(0) : value;
		set_constant_bit(slot);
		dec_special_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		if (!null_flag && IsDecimalSpecial(value))
			set_dec_may_have_special(slot);
	}

	void set_float32_constant(uint8_t slot, float value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::FLOAT32;
		cs.is_null = null_flag;
		cs.val.f32 = null_flag ? 0.0f : value;
		set_constant_bit(slot);
	}

	void set_double_constant(uint8_t slot, double value, bool null_flag = false) noexcept
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::FLOAT64;
		cs.is_null = null_flag;
		cs.val.f64 = null_flag ? 0.0 : value;
		set_constant_bit(slot);
	}

	void set_string_constant(uint8_t slot, const char *data, uint32_t len, bool null_flag = false)
	{
		clear_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = PhysicalType::STRING;
		cs.is_null = null_flag;
		cs.val.str = null_flag ? VecStringRef{0, 0, 0} : store_string_bytes(data, len);
		set_constant_bit(slot);
	}

	void copy_constant_slot(uint8_t dst_slot, uint8_t src_slot) noexcept
	{
		if (dst_slot == src_slot)
			return;
		assert(is_constant(src_slot));
		clear_dictionary(dst_slot);
		constants[dst_slot] = constants[src_slot];
		set_constant_bit(dst_slot);
		if (has_dec_special_bit(src_slot))
			set_dec_may_have_special(dst_slot);
		else
			clear_dec_special_bit(dst_slot);
	}

	inline bool has_dict_bit(uint8_t slot) const noexcept
	{
		return (dict_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	inline void set_dict_bit(uint8_t slot) noexcept
	{
		dict_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
		any_dict_active = true;
	}

	inline void clear_dict_bit(uint8_t slot) noexcept
	{
		dict_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		any_dict_active =
			((dict_slot_mask[0] | dict_slot_mask[1] | dict_slot_mask[2]) != 0);
		if (!any_dict_active)
			any_cross_slot_dict = false;
	}

	template <typename Fn>
	inline void for_each_dict_slot(Fn &&fn) const
	{
		for (uint16_t word_idx = 0; word_idx < 3; ++word_idx)
		{
			uint64_t bits = dict_slot_mask[word_idx];
			while (bits != 0)
			{
				const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(bits));
				const uint8_t slot = static_cast<uint8_t>((word_idx << 6) | bit);
				fn(slot);
				bits &= (bits - 1u);
			}
		}
	}

	void recompute_cross_slot_dict() noexcept
	{
		bool cross = false;
		for_each_dict_slot([&](uint8_t s) {
			if (dict[s].active && dict[s].source_slot != s)
				cross = true;
		});
		any_cross_slot_dict = cross;
	}

	void clear_dictionaries() noexcept
	{
		if (!any_dict_active)
			return;
		for_each_dict_slot([&](uint8_t s) {
			dict[s] = VecDictionaryDesc{false, 0, PhysicalType::INVALID, 0, 0};
		});
		dict_slot_mask[0] = 0;
		dict_slot_mask[1] = 0;
		dict_slot_mask[2] = 0;
		any_dict_active = false;
		any_cross_slot_dict = false;
	}

	inline bool string_budget_reached() const noexcept
	{
		return __builtin_expect(string_arena.size() >= kTargetDataChunkStringBytes, 0);
	}

	void reset_lightweight() noexcept
	{
		count = 0;
		sel.clear();
		has_selection = false;
		clear_dictionaries();
		clear_constants();
		string_arena.release_if_oversized(kMaxRetainedChunkStringArenaBytes);
		for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
		{
			if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
				vm->set_all_valid();
		}
		/* A new batch: nobody has promised anything about the DECIMAL vectors. */
		dec_special_slot_mask[0] = ~uint64_t{0};
		dec_special_slot_mask[1] = ~uint64_t{0};
		dec_special_slot_mask[2] = ~uint64_t{0};
	}

	void reset() noexcept
	{
		reset_lightweight();
	}

	bool has_any_dictionary() const noexcept
	{
		return any_dict_active;
	}

	inline bool has_any_dictionary_on_slot(uint8_t slot) const noexcept
	{
		return __builtin_expect(any_dict_active && has_dict_bit(slot), 0);
	}

	bool is_encoded() const noexcept
	{
		return has_selection || any_const_active || any_dict_active;
	}

	bool has_dictionary(uint8_t slot) const noexcept
	{
		return __builtin_expect(any_dict_active && has_dict_bit(slot), 0) && dict[slot].active;
	}

	inline bool has_int32_dictionary(uint8_t slot) const noexcept
	{
		return has_dictionary(slot) && dict[slot].ptype == PhysicalType::INT32;
	}
	inline bool has_int64_dictionary(uint8_t slot) const noexcept
	{
		return has_dictionary(slot) && dict[slot].ptype == PhysicalType::INT64;
	}
	inline bool has_double_dictionary(uint8_t slot) const noexcept
	{
		return has_dictionary(slot) && dict[slot].ptype == PhysicalType::FLOAT64;
	}
	inline bool has_string_dictionary(uint8_t slot) const noexcept
	{
		return has_dictionary(slot) && dict[slot].ptype == PhysicalType::STRING;
	}

	uint16_t dict_size(uint8_t slot) const noexcept { return dict[slot].dict_size; }
	uint16_t int32_dict_size(uint8_t slot) const noexcept { return dict[slot].dict_size; }
	uint16_t int64_dict_size(uint8_t slot) const noexcept { return dict[slot].dict_size; }
	uint16_t double_dict_size(uint8_t slot) const noexcept { return dict[slot].dict_size; }
	uint16_t string_dict_size(uint8_t slot) const noexcept { return dict[slot].dict_size; }

	void clear_dictionary(uint8_t slot) noexcept
	{
		if (!any_dict_active || !has_dict_bit(slot))
			return;
		dict[slot] = VecDictionaryDesc{false, 0, PhysicalType::INVALID, 0, 0};
		clear_dict_bit(slot);
		if (any_cross_slot_dict)
			recompute_cross_slot_dict();
	}

	void clear_dictionary_slot(uint8_t slot) noexcept
	{
		clear_dictionary(slot);
	}

	void set_dictionary(uint8_t slot,
						PhysicalType ptype,
						uint8_t source_slot,
						const uint16_t *indices,
						uint16_t logical_n,
						uint16_t dict_size_in = 0)
	{
		clear_constant(slot);
		dict[slot] = VecDictionaryDesc{
			true, source_slot, CanonicalBankType(ptype), 0, dict_size_in};
		set_dict_bit(slot);
		if (has_dec_special_bit(source_slot))
			set_dec_may_have_special(slot);
		else
			clear_dec_special_bit(slot);
		if (source_slot != slot)
			any_cross_slot_dict = true;
		else if (any_cross_slot_dict)
			recompute_cross_slot_dict();
		if (indices != nullptr && logical_n > 0)
			std::memcpy(dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}

	void set_int32_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices,
							  uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::INT32, source_slot, indices, logical_n, dict_size_in);
	}

	void set_int64_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices,
							  uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::INT64, source_slot, indices, logical_n, dict_size_in);
	}

	void set_double_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices,
							   uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::FLOAT64, source_slot, indices, logical_n, dict_size_in);
	}

	void set_string_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices,
							   uint16_t logical_n, uint16_t dict_size_in = 0)
	{
		set_dictionary(slot, PhysicalType::STRING, source_slot, indices, logical_n, dict_size_in);
	}

	uint8_t dictionary_source_slot(uint8_t slot) const noexcept
	{
		return dict[slot].source_slot;
	}

	const uint16_t *dictionary_indices(uint8_t slot) const noexcept
	{
		return dict[slot].active ? dict_indices.try_get(slot) : nullptr;
	}

	inline ValidityMask<Capacity> &validity(uint8_t slot)
	{
		return validity_masks[slot][0];
	}

	inline const ValidityMask<Capacity> &validity(uint8_t slot) const
	{
		return validity_masks[slot][0];
	}

	inline void set_null(uint8_t slot, uint16_t row_idx)
	{
		validity(slot).set_null(row_idx);
	}

	inline void set_valid(uint8_t slot, uint16_t row_idx) noexcept
	{
		if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_valid(row_idx);
	}

	inline void set_row_null(uint8_t slot, uint16_t row_idx, bool is_null_flag)
	{
		if (is_null_flag)
			set_null(slot, row_idx);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_valid(row_idx);
	}

	inline bool is_null(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].is_null;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].is_null;
			const ValidityMask<Capacity> *vm = validity_masks.try_get(src);
			return vm != nullptr && vm->row_is_null(idx);
		}
		const ValidityMask<Capacity> *vm = validity_masks.try_get(slot);
		return vm != nullptr && vm->row_is_null(row_idx);
	}

	bool column_has_nulls(uint8_t slot, uint16_t row_count) const
	{
		if (row_count == 0)
			return false;
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].is_null;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src_slot = dict[slot].source_slot;
			const uint16_t *indices = dict_indices.try_get(slot);
			if (indices != nullptr)
			{
				if (src_slot != slot && is_constant(src_slot))
					return constants[src_slot].is_null;
				const ValidityMask<Capacity> *vm = validity_masks.try_get(src_slot);
				if (vm == nullptr || vm->all_valid)
					return false;
				const uint16_t ds = dict[slot].dict_size;
				if (ds > 0 && !vm->has_any_null(ds))
					return false;
				for (uint16_t r = 0; r < row_count; ++r)
				{
					if (vm->row_is_null(indices[r]))
						return true;
				}
				return false;
			}
		}
		const ValidityMask<Capacity> *vm = validity_masks.try_get(slot);
		return vm != nullptr && vm->has_any_null(row_count);
	}

	uint8_t get_uint8(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.u8;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.u8;
			return uint8_columns[src][idx];
		}
		return uint8_columns[slot][row_idx];
	}

	int16_t get_int16(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.i16;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.i16;
			return int16_columns[src][idx];
		}
		return int16_columns[slot][row_idx];
	}

	int32_t get_int32(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.i32;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.i32;
			return int32_columns[src][idx];
		}
		return int32_columns[slot][row_idx];
	}

	uint32_t get_uint32(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.u32;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.u32;
			return uint32_columns[src][idx];
		}
		return uint32_columns[slot][row_idx];
	}

	int64_t get_int64(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.i64;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.i64;
			return int64_columns[src][idx];
		}
		return int64_columns[slot][row_idx];
	}

	NumericWideInt get_int128(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.i128;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.i128;
			return int128_columns[src][idx];
		}
		return int128_columns[slot][row_idx];
	}

	float get_float32(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.f32;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.f32;
			return float32_columns[src][idx];
		}
		return float32_columns[slot][row_idx];
	}

	double get_double(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.f64;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.f64;
			return double_columns[src][idx];
		}
		return double_columns[slot][row_idx];
	}

	const VecStringRef &get_string_ref(uint8_t slot, uint16_t row_idx) const
	{
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
			return constants[slot].val.str;
		if (__builtin_expect(any_dict_active && has_dict_bit(slot), 0))
		{
			const uint8_t src = dict[slot].source_slot;
			const uint16_t idx = dict_indices[slot][row_idx];
			if (src != slot && is_constant(src))
				return constants[src].val.str;
			return string_columns[src][idx];
		}
		return string_columns[slot][row_idx];
	}

	const char *get_string_ptr(uint8_t slot, uint16_t row_idx) const
	{
		return VecStringRefDataPtr(get_string_ref(slot, row_idx), string_arena.data());
	}

	template <typename T>
	void fill_constant_bank(DataChunkColumnBank<T, Capacity> &bank, uint8_t slot, T val, uint16_t n)
	{
		T *dst = bank[slot];
		for (uint16_t r = 0; r < n; ++r)
			dst[r] = val;
	}

	void materialize_constant_slot(uint8_t slot, uint16_t n)
	{
		if (!is_constant(slot))
			return;
		const VecConstantSlot cs = constants[slot];
		clear_constant(slot);
		if (cs.is_null && string_columns.has_slot(slot))
			std::memset(string_columns[slot], 0, n * sizeof(VecStringRef));
		if (cs.is_null)
			validity(slot).set_all_null(n);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_all_valid();
		switch (CanonicalBankType(cs.kind))
		{
			case PhysicalType::INT8:    fill_constant_bank(uint8_columns, slot, cs.val.u8, n); break;
			case PhysicalType::INT16:   fill_constant_bank(int16_columns, slot, cs.val.i16, n); break;
			case PhysicalType::INT32:   fill_constant_bank(int32_columns, slot, cs.val.i32, n); break;
			case PhysicalType::UINT32:  fill_constant_bank(uint32_columns, slot, cs.val.u32, n); break;
			case PhysicalType::INT64:   fill_constant_bank(int64_columns, slot, cs.val.i64, n); break;
			case PhysicalType::INT128:  fill_constant_bank(int128_columns, slot, cs.val.i128, n); break;
			case PhysicalType::FLOAT32: fill_constant_bank(float32_columns, slot, cs.val.f32, n); break;
			case PhysicalType::FLOAT64: fill_constant_bank(double_columns, slot, cs.val.f64, n); break;
			case PhysicalType::STRING:  fill_constant_bank(string_columns, slot, cs.val.str, n); break;
			default: break;
		}
	}

	void materialize_constants()
	{
		if (!any_const_active)
			return;
		const uint16_t n = count;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (has_constant_bit(static_cast<uint8_t>(slot)))
				materialize_constant_slot(static_cast<uint8_t>(slot), n);
		}
		any_const_active = false;
	}

	template <typename T>
	void compact_bank_monotonic(DataChunkColumnBank<T, Capacity> &bank,
								const uint16_t *__restrict sids,
								uint16_t first_diff,
								uint16_t selected)
	{
		for (uint16_t slot = 0; slot < bank.max_slot_count; ++slot)
		{
			const uint8_t s = static_cast<uint8_t>(slot);
			if (!bank.has_slot(slot) || is_constant(s) || has_dict_bit(s))
				continue;
			T *col = bank[slot];
			for (uint16_t w = first_diff; w < selected; ++w)
				col[w] = col[sids[w]];
		}
	}

	template <typename T>
	__attribute__((noinline))
	void compact_bank_gather(DataChunkColumnBank<T, Capacity> &bank,
							 const uint16_t *__restrict sids,
							 uint16_t selected)
	{
		T tmp[Capacity];
		for (uint16_t slot = 0; slot < bank.max_slot_count; ++slot)
		{
			const uint8_t s = static_cast<uint8_t>(slot);
			if (!bank.has_slot(slot) || is_constant(s) || has_dict_bit(s))
				continue;
			T *col = bank[slot];
			for (uint16_t i = 0; i < selected; ++i)
				tmp[i] = col[sids[i]];
			std::memcpy(col, tmp, selected * sizeof(T));
		}
	}

	/* Compacts flat columns in-place using `sel` while leaving Constant
	 * Vectors and self-contained Dictionary tables untouched. */
	void compact_selection()
	{
		if (!has_selection)
			return;
		const uint16_t selected = sel.count;
		if (selected == 0)
		{
			reset_lightweight();
			return;
		}
		if (__builtin_expect(any_cross_slot_dict, 0))
			materialize_dictionaries();

		uint16_t first_diff = 0;
		if (selected <= count)
		{
			while (first_diff < selected && sel.row_ids[first_diff] == first_diff)
				++first_diff;
		}
		const bool is_identity_prefix = (selected <= count && first_diff == selected);

		if (!is_identity_prefix)
		{
			const uint16_t *__restrict sids = sel.row_ids;
			bool monotonic = true;
			for (uint16_t i = first_diff; i < selected; ++i)
			{
				if (sids[i] < i || (i > 0 && sids[i] < sids[i - 1]))
				{
					monotonic = false;
					break;
				}
			}

			if (monotonic)
			{
				compact_bank_monotonic(uint8_columns, sids, first_diff, selected);
				compact_bank_monotonic(int16_columns, sids, first_diff, selected);
				compact_bank_monotonic(int32_columns, sids, first_diff, selected);
				compact_bank_monotonic(uint32_columns, sids, first_diff, selected);
				compact_bank_monotonic(int64_columns, sids, first_diff, selected);
				compact_bank_monotonic(int128_columns, sids, first_diff, selected);
				compact_bank_monotonic(float32_columns, sids, first_diff, selected);
				compact_bank_monotonic(double_columns, sids, first_diff, selected);
				compact_bank_monotonic(string_columns, sids, first_diff, selected);
				if (any_dict_active)
				{
					for_each_dict_slot([&](uint8_t slot) {
						uint16_t *col = dict_indices[slot];
						for (uint16_t w = first_diff; w < selected; ++w)
							col[w] = col[sids[w]];
					});
				}
			}
			else
			{
				compact_bank_gather(uint8_columns, sids, selected);
				compact_bank_gather(int16_columns, sids, selected);
				compact_bank_gather(int32_columns, sids, selected);
				compact_bank_gather(uint32_columns, sids, selected);
				compact_bank_gather(int64_columns, sids, selected);
				compact_bank_gather(int128_columns, sids, selected);
				compact_bank_gather(float32_columns, sids, selected);
				compact_bank_gather(double_columns, sids, selected);
				compact_bank_gather(string_columns, sids, selected);
				if (any_dict_active)
				{
					uint16_t tmp[Capacity];
					for_each_dict_slot([&](uint8_t slot) {
						uint16_t *col = dict_indices[slot];
						for (uint16_t i = 0; i < selected; ++i)
							tmp[i] = col[sids[i]];
						std::memcpy(col, tmp, selected * sizeof(uint16_t));
					});
				}
			}
			for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
			{
				const uint8_t s = static_cast<uint8_t>(slot);
				if (validity_masks.has_slot(slot) && !is_constant(s) && !has_dict_bit(s))
					validity_masks[slot]->compact_selection(sel.row_ids, selected);
			}
		}
		else
		{
			for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
			{
				const uint8_t s = static_cast<uint8_t>(slot);
				if (validity_masks.has_slot(slot) && !is_constant(s) && !has_dict_bit(s))
					validity_masks[slot]->recompute_all_valid(selected);
			}
		}

		count = selected;
		sel.clear();
		has_selection = false;
	}

	void materialize_dictionaries_referencing(uint8_t target_slot, uint16_t row_count)
	{
		if (__builtin_expect(!any_cross_slot_dict || !any_dict_active, 1))
			return;
		const uint64_t snap[3] = {dict_slot_mask[0], dict_slot_mask[1], dict_slot_mask[2]};
		for (uint16_t w = 0; w < 3; ++w)
		{
			uint64_t bits = snap[w];
			while (bits != 0)
			{
				const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(bits));
				const uint8_t other = static_cast<uint8_t>((w << 6) | bit);
				bits &= (bits - 1u);
				if (other == target_slot || !has_dict_bit(other))
					continue;
				if (dict[other].active && dict[other].source_slot == target_slot)
					materialize_dictionary_slot(other, row_count);
			}
		}
	}

	template <typename T, typename GetterFn>
	__attribute__((noinline))
	void materialize_dict_bank_slot(uint8_t slot,
									DataChunkColumnBank<T, Capacity> &bank,
									uint16_t n,
									GetterFn &&getter)
	{
		T tmp[Capacity];
		ValidityMask<Capacity> vtmp;
		for (uint16_t r = 0; r < n; ++r)
		{
			tmp[r] = getter(slot, r);
			if (is_null(slot, r))
				vtmp.set_null(r);
		}
		clear_dictionary(slot);
		if (n > 0)
			std::memcpy(bank[slot], tmp, n * sizeof(T));
		if (!vtmp.all_valid)
			validity(slot).copy_from(vtmp, n);
		else if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
			vm->set_all_valid();
	}

	void materialize_dictionary_slot(uint8_t slot, uint16_t n)
	{
		if (!has_any_dictionary_on_slot(slot))
			return;
		if (__builtin_expect(any_cross_slot_dict, 0))
			materialize_dictionaries_referencing(slot, n);
		if (!has_dictionary(slot))
			return;
		const auto ptype = CanonicalBankType(dict[slot].ptype);
		switch (ptype)
		{
			case PhysicalType::INT8:
				materialize_dict_bank_slot(slot, uint8_columns, n,
					[this](uint8_t s, uint16_t r) { return get_uint8(s, r); });
				break;
			case PhysicalType::INT16:
				materialize_dict_bank_slot(slot, int16_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int16(s, r); });
				break;
			case PhysicalType::INT32:
				materialize_dict_bank_slot(slot, int32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int32(s, r); });
				break;
			case PhysicalType::UINT32:
				materialize_dict_bank_slot(slot, uint32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_uint32(s, r); });
				break;
			case PhysicalType::INT64:
				materialize_dict_bank_slot(slot, int64_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int64(s, r); });
				break;
			case PhysicalType::INT128:
				materialize_dict_bank_slot(slot, int128_columns, n,
					[this](uint8_t s, uint16_t r) { return get_int128(s, r); });
				break;
			case PhysicalType::FLOAT32:
				materialize_dict_bank_slot(slot, float32_columns, n,
					[this](uint8_t s, uint16_t r) { return get_float32(s, r); });
				break;
			case PhysicalType::FLOAT64:
				materialize_dict_bank_slot(slot, double_columns, n,
					[this](uint8_t s, uint16_t r) { return get_double(s, r); });
				break;
			case PhysicalType::STRING:
				materialize_dict_bank_slot(slot, string_columns, n,
					[this](uint8_t s, uint16_t r) { return get_string_ref(s, r); });
				break;
			default:
				clear_dictionary(slot);
				break;
		}
	}

	void materialize_dictionary(uint8_t slot)
	{
		materialize_dictionary_slot(slot, count);
	}

	void materialize_dictionaries()
	{
		if (!any_dict_active)
			return;
		const uint16_t n = count;
		if (__builtin_expect(any_cross_slot_dict, 0))
		{
			const uint64_t snap0[3] = {dict_slot_mask[0], dict_slot_mask[1], dict_slot_mask[2]};
			for (uint16_t w = 0; w < 3; ++w)
			{
				uint64_t bits = snap0[w];
				while (bits != 0)
				{
					const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(bits));
					const uint8_t s = static_cast<uint8_t>((w << 6) | bit);
					bits &= (bits - 1u);
					if (has_dict_bit(s) && dict[s].active && dict[s].source_slot != s)
						materialize_dictionary_slot(s, n);
				}
			}
		}
		const uint64_t snap1[3] = {dict_slot_mask[0], dict_slot_mask[1], dict_slot_mask[2]};
		for (uint16_t w = 0; w < 3; ++w)
		{
			uint64_t bits = snap1[w];
			while (bits != 0)
			{
				const uint8_t bit = static_cast<uint8_t>(__builtin_ctzll(bits));
				const uint8_t s = static_cast<uint8_t>((w << 6) | bit);
				bits &= (bits - 1u);
				if (has_dict_bit(s))
					materialize_dictionary_slot(s, n);
			}
		}
		dict_slot_mask[0] = 0;
		dict_slot_mask[1] = 0;
		dict_slot_mask[2] = 0;
		any_dict_active = false;
		any_cross_slot_dict = false;
	}

	/* Normalizes any SelectionVector, Dictionary Vector, or Constant Vector
	 * into dense [0..count) flat arrays for consumers expecting flat columns. */
	void flatten()
	{
		if (any_dict_active)
			materialize_dictionaries();
		if (has_selection)
			compact_selection();
		if (any_const_active)
			materialize_constants();
	}

	VecStringRef store_string_bytes(const char *data, uint32_t len)
	{
		VecStringRef ref{len, 0, 0};

		if (len == 0 || data == nullptr)
			return ref;
		if (len > kMaxDataChunkStringBytes)
			throw std::length_error("pg_yaap string length exceeds PostgreSQL varlena limit while materializing DataChunk");
		std::memcpy(&ref.prefix, data, len > 8 ? 8 : len);
		if (len <= 8)
		{
			ref.offset = kVecStringInlineOffset;
			return ref;
		}
		if (string_arena.size() >= static_cast<size_t>(kVecStringInlineOffset) ||
			string_arena.size() + static_cast<size_t>(len) > static_cast<size_t>(kVecStringInlineOffset))
		{
			throw std::length_error("pg_yaap DataChunk string arena offset exceeds 32-bit VecStringRef limit");
		}
		ref.offset = static_cast<uint32_t>(string_arena.size());
		string_arena.append(data, len);
		return ref;
	}

	const char *get_string_ptr(const VecStringRef &ref) const noexcept
	{
		return VecStringRefDataPtr(ref, string_arena.data());
	}

	ColumnVectorView vector_view(uint8_t slot, PhysicalType ptype) const noexcept
	{
		const PhysicalType bank = CanonicalBankType(ptype);
		ColumnVectorView v{};
		v.physical_type = bank;
		v.slot = slot;
		v.source_slot = slot;
		v.string_arena_base = string_arena.data();
		if (__builtin_expect(any_const_active && has_constant_bit(slot), 0))
		{
			v.encoding = VecEncodingKind::CONSTANT;
			v.constant = &constants[slot];
			return v;
		}
		if (__builtin_expect(any_dict_active && has_dict_bit(slot) && dict[slot].active, 0))
		{
			v.encoding = VecEncodingKind::DICTIONARY;
			v.source_slot = dict[slot].source_slot;
			v.dict_size = dict[slot].dict_size;
			v.dict_indices = dict_indices.try_get(slot);
		}
		v.validity = validity_masks.try_get(v.source_slot);
		switch (bank)
		{
			case PhysicalType::INT8:    v.flat_data = uint8_columns.try_get(v.source_slot); break;
			case PhysicalType::INT16:   v.flat_data = int16_columns.try_get(v.source_slot); break;
			case PhysicalType::INT32:   v.flat_data = int32_columns.try_get(v.source_slot); break;
			case PhysicalType::UINT32:  v.flat_data = uint32_columns.try_get(v.source_slot); break;
			case PhysicalType::INT64:   v.flat_data = int64_columns.try_get(v.source_slot); break;
			case PhysicalType::INT128:  v.flat_data = int128_columns.try_get(v.source_slot); break;
			case PhysicalType::FLOAT32: v.flat_data = float32_columns.try_get(v.source_slot); break;
			case PhysicalType::FLOAT64: v.flat_data = double_columns.try_get(v.source_slot); break;
			case PhysicalType::STRING:  v.flat_data = string_columns.try_get(v.source_slot); break;
			default: break;
		}
		return v;
	}

	void get_double_ptrs(double **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = double_columns[i]; }
	void get_int64_ptrs(int64_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int64_columns[i]; }
	void get_int32_ptrs(int32_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int32_columns[i]; }
	void get_string_ptrs(VecStringRef **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = string_columns[i]; }
};

static_assert(sizeof(DataChunk<kDefaultChunkCapacity>) < 64u * 1024u,
			  "DataChunk<2048> metadata must remain under 64 KB");

}  // namespace yaap::core