#pragma once

#include "core/types.hpp"
#include "core/memory.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace pg_yaap
{

static constexpr size_t kVectorSimdAlignment = 64;
static constexpr uint16_t kDataChunkInlineSlots = 16;
static constexpr uint16_t kDataChunkMaxSlots = 192;

namespace detail {

#if defined(__aarch64__)
static inline uint16_t
SimdMoveMaskNonZeroU8x16(const uint8_t *bytes)
{
	alignas(16) static constexpr uint8_t kBitWeights[16] = {
		1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
		1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
	};
	const uint8x16_t v = vld1q_u8(bytes);
	const uint8x16_t nz = vcgtq_u8(v, vdupq_n_u8(0));
	const uint8x16_t weighted = vandq_u8(nz, vld1q_u8(kBitWeights));
	const uint8x16_t p1 = vpaddq_u8(weighted, weighted);
	const uint8x16_t p2 = vpaddq_u8(p1, p1);
	const uint8x16_t p3 = vpaddq_u8(p2, p2);
	return vgetq_lane_u16(vreinterpretq_u16_u8(p3), 0);
}
#elif defined(__SSE2__)
static inline uint16_t
SimdMoveMaskNonZeroU8x16(const uint8_t *bytes)
{
	const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes));
	const __m128i eqz = _mm_cmpeq_epi8(v, _mm_setzero_si128());
	return static_cast<uint16_t>((~_mm_movemask_epi8(eqz)) & 0xFFFF);
}
#endif

static inline uint8_t
SwarPackNonZeroBytes8(uint64_t raw)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	if (raw == 0)
		return 0;
	const uint64_t lo7 = raw & UINT64CONST(0x7F7F7F7F7F7F7F7F);
	const uint64_t nz_msb =
		((lo7 + UINT64CONST(0x7F7F7F7F7F7F7F7F)) | raw) & UINT64CONST(0x8080808080808080);
	const uint64_t chunk01 = nz_msb >> 7;
	return static_cast<uint8_t>((chunk01 * UINT64CONST(0x0102040810204080)) >> 56);
#else
	uint8_t mask = 0;
	const uint8_t *p = reinterpret_cast<const uint8_t *>(&raw);
	for (uint8_t i = 0; i < 8; ++i)
		if (p[i] != 0)
			mask |= static_cast<uint8_t>(1u << i);
	return mask;
#endif
}

static inline uint64_t
PackNonZeroBytes64(const uint8_t *bytes, uint16_t limit)
{
	if (limit == 64u)
	{
#if defined(__aarch64__)
		const uint8x16_t v0 = vld1q_u8(bytes + 0);
		const uint8x16_t v1 = vld1q_u8(bytes + 16);
		const uint8x16_t v2 = vld1q_u8(bytes + 32);
		const uint8x16_t v3 = vld1q_u8(bytes + 48);
		const uint8x16_t any = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
		if (vmaxvq_u8(any) == 0)
			return 0;
		return static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 0)) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 16)) << 16) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 32)) << 32) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 48)) << 48);
#elif defined(__SSE2__)
		const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + 0));
		const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + 16));
		const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + 32));
		const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(bytes + 48));
		const __m128i any = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
		if (_mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) == 0xFFFF)
			return 0;
		return static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 0)) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 16)) << 16) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 32)) << 32) |
			(static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + 48)) << 48);
#endif
	}

	uint64_t mask = 0;
	uint16_t bit = 0;
#if defined(__aarch64__) || defined(__SSE2__)
	for (; bit + 16u <= limit; bit += 16u)
		mask |= static_cast<uint64_t>(SimdMoveMaskNonZeroU8x16(bytes + bit)) << bit;
#endif
	for (; bit + 8u <= limit; bit += 8u)
	{
		uint64_t chunk8 = 0;
		std::memcpy(&chunk8, bytes + bit, sizeof(chunk8));
		mask |= static_cast<uint64_t>(SwarPackNonZeroBytes8(chunk8)) << bit;
	}
	for (; bit < limit; ++bit)
	{
		if (bytes[bit] != 0)
			mask |= (uint64_t{1} << bit);
	}
	return mask;
}

static inline void
UnpackMask8ToBytes(uint8_t mask8, uint8_t *dst)
{
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
	const uint64_t bcast = static_cast<uint64_t>(mask8) * UINT64CONST(0x0101010101010101);
	const uint64_t iso = bcast & UINT64CONST(0x8040201008040201);
	const uint64_t out8 =
		((iso + UINT64CONST(0x7F7F7F7F7F7F7F7F)) & UINT64CONST(0x8080808080808080)) >> 7;
	std::memcpy(dst, &out8, sizeof(out8));
#else
	for (uint8_t i = 0; i < 8; ++i)
		dst[i] = (mask8 >> i) & 1u;
#endif
}

} // namespace detail

struct SelectionVector {
	uint16_t row_ids[DEFAULT_CHUNK_SIZE];
	uint16_t count = 0;

	void clear() { count = 0; }
	void init_identity(uint16_t n)
	{
		count = n;
		for (uint16_t i = 0; i < n; ++i)
			row_ids[i] = i;
	}
};

struct VecStringRef { uint32_t len; uint32_t offset; uint64_t prefix; };
struct VecDictionaryDesc { bool active; uint8_t source_slot; uint16_t _pad0; };
static constexpr uint32_t kVecStringInlineOffset = UINT32_MAX;

static inline bool
VecStringRefIsInline(const VecStringRef &ref)
{
	return ref.len > 0 && ref.len <= 8 && ref.offset == kVecStringInlineOffset;
}

static inline const char *
VecStringRefDataPtr(const VecStringRef &ref, const char *arena_base)
{
	if (ref.len == 0)
		return "";
	if (VecStringRefIsInline(ref))
		return reinterpret_cast<const char *>(&ref.prefix);
	if (arena_base == nullptr)
		return nullptr;
	return arena_base + ref.offset;
}

enum class VecOutputStorageKind : uint8_t {
	Int32,
	Int64,
	Double,
	StringRef,
	NumericScaledInt64,
	NumericAvgPair
};

struct VecOutputColMeta {
	Oid sql_type = InvalidOid;
	VecOutputStorageKind storage_kind = VecOutputStorageKind::Int32;
	int scale = 0;
};

/*
 * 64-bit Validity Bitmask (1 = valid / non-null, 0 = NULL), 64B aligned for
 * branchless bitwise propagation across SIMD expression kernels.
 */
template <uint16_t Capacity>
struct alignas(kVectorSimdAlignment) ValidityMask {
	static constexpr uint16_t kWordCount = (Capacity + 63u) / 64u;
	uint64_t words[kWordCount];
	bool all_valid;

	ValidityMask() : all_valid(true)
	{
		std::memset(words, 0xFF, sizeof(words));
	}

	static inline uint64_t tail_mask(uint16_t n)
	{
		const uint16_t rem = n & 63u;
		return rem == 0 ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1u);
	}

	void set_all_valid(uint16_t n = Capacity)
	{
		const uint16_t nwords = (n + 63u) / 64u;
		if (nwords > 0)
			std::memset(words, 0xFF, nwords * sizeof(uint64_t));
		all_valid = true;
	}

	void set_all_null(uint16_t n = Capacity)
	{
		const uint16_t nwords = (n + 63u) / 64u;
		if (nwords > 0)
			std::memset(words, 0, nwords * sizeof(uint64_t));
		all_valid = (n == 0);
	}

	inline bool row_is_valid(uint16_t row) const
	{
		return all_valid || ((words[row >> 6] >> (row & 63u)) & uint64_t{1}) != 0;
	}

	inline bool row_is_null(uint16_t row) const
	{
		return !row_is_valid(row);
	}

	inline void set_valid(uint16_t row)
	{
		words[row >> 6] |= (uint64_t{1} << (row & 63u));
	}

	inline void set_null(uint16_t row)
	{
		words[row >> 6] &= ~(uint64_t{1} << (row & 63u));
		all_valid = false;
	}

	inline void set_row_valid(uint16_t row, bool valid)
	{
		if (valid)
			set_valid(row);
		else
			set_null(row);
	}

	void recompute_all_valid(uint16_t n)
	{
		if (n == 0)
		{
			all_valid = true;
			return;
		}
		const uint16_t full_words = n >> 6;
		for (uint16_t w = 0; w < full_words; ++w)
		{
			if (words[w] != ~uint64_t{0})
			{
				all_valid = false;
				return;
			}
		}
		if ((n & 63u) != 0)
		{
			const uint64_t mask = tail_mask(n);
			if ((words[full_words] & mask) != mask)
			{
				all_valid = false;
				return;
			}
		}
		all_valid = true;
	}

	void combine_and(const ValidityMask &lhs, const ValidityMask &rhs, uint16_t n)
	{
		if (lhs.all_valid && rhs.all_valid)
		{
			set_all_valid(n);
			return;
		}
		if (lhs.all_valid)
		{
			const uint16_t nwords = (n + 63u) / 64u;
			std::memcpy(words, rhs.words, nwords * sizeof(uint64_t));
			all_valid = rhs.all_valid;
			if (!all_valid)
				recompute_all_valid(n);
			return;
		}
		if (rhs.all_valid)
		{
			const uint16_t nwords = (n + 63u) / 64u;
			std::memcpy(words, lhs.words, nwords * sizeof(uint64_t));
			all_valid = lhs.all_valid;
			if (!all_valid)
				recompute_all_valid(n);
			return;
		}
		const uint16_t nwords = (n + 63u) / 64u;
		uint64_t missing = 0;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			words[w] = lhs.words[w] & rhs.words[w];
			const uint64_t expect = (w + 1 == nwords && (n & 63u) != 0)
				? tail_mask(n) : ~uint64_t{0};
			missing |= (~words[w]) & expect;
		}
		all_valid = (missing == 0);
	}

	void from_null_bytes(const uint8_t *null_bytes, uint16_t n)
	{
		if (n == 0 || null_bytes == nullptr)
		{
			set_all_valid(n);
			return;
		}
		uint64_t any_null_bits = 0;
		const uint16_t nwords = (n + 63u) / 64u;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(n - base));
			const uint64_t null_mask = detail::PackNonZeroBytes64(null_bytes + base, limit);
			any_null_bits |= null_mask;
			words[w] = ~null_mask;
		}
		all_valid = (any_null_bits == 0);
	}

	void to_null_bytes(uint8_t *null_bytes, uint16_t n) const
	{
		if (n == 0 || null_bytes == nullptr)
			return;
		if (all_valid)
		{
			std::memset(null_bytes, 0, n);
			return;
		}
		const uint16_t nwords = (n + 63u) / 64u;
		for (uint16_t w = 0; w < nwords; ++w)
		{
			const uint64_t word = words[w];
			const uint16_t base = static_cast<uint16_t>(w * 64u);
			const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(n - base));
			if (word == ~uint64_t{0})
			{
				std::memset(null_bytes + base, 0, limit);
				continue;
			}
			const uint64_t null_word = ~word;
			uint16_t bit = 0;
			for (; bit + 8u <= limit; bit += 8u)
				detail::UnpackMask8ToBytes(static_cast<uint8_t>(null_word >> bit), null_bytes + base + bit);
			for (; bit < limit; ++bit)
				null_bytes[base + bit] = static_cast<uint8_t>((null_word >> bit) & uint64_t{1});
		}
	}
};

/*
 * Lazy, 64-byte-aligned column bank. Eliminates the 1.45 MB per-chunk static
 * inline bloat while reusing allocated column slabs across chunk resets.
 */
template <typename T, uint16_t Capacity>
struct DataChunkColumnBank {
	T *ptrs[kDataChunkMaxSlots];
	uint16_t max_slot_count;
	MemoryContext owner_mcxt;

	DataChunkColumnBank()
		: max_slot_count(0),
		  owner_mcxt(CurrentMemoryContext)
	{
		std::memset(ptrs, 0, sizeof(ptrs));
	}

	~DataChunkColumnBank()
	{
		for (uint16_t i = 0; i < max_slot_count; ++i)
		{
			if (ptrs[i] != nullptr)
			{
				pfree(ptrs[i]);
				ptrs[i] = nullptr;
			}
		}
	}

	DataChunkColumnBank(const DataChunkColumnBank &other)
		: max_slot_count(0),
		  owner_mcxt(CurrentMemoryContext)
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

	T *allocate_slot(uint16_t slot)
	{
		Assert(slot < kDataChunkMaxSlots);
		if (ptrs[slot] == nullptr)
		{
			MemoryContext mcxt = (owner_mcxt != nullptr) ? owner_mcxt : CurrentMemoryContext;
			ptrs[slot] = static_cast<T *>(
				MemoryContextAllocAligned(mcxt,
										  sizeof(T) * Capacity,
										  kVectorSimdAlignment,
										  MCXT_ALLOC_ZERO));
			if (slot + 1 > max_slot_count)
				max_slot_count = static_cast<uint16_t>(slot + 1);
		}
		return ptrs[slot];
	}

	inline T *operator[](size_t slot)
	{
		Assert(slot < kDataChunkMaxSlots);
		T *p = ptrs[slot];
		if (unlikely(p == nullptr))
			return allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *operator[](size_t slot) const
	{
		Assert(slot < kDataChunkMaxSlots);
		const T *p = ptrs[slot];
		if (unlikely(p == nullptr))
			return const_cast<DataChunkColumnBank *>(this)->allocate_slot(static_cast<uint16_t>(slot));
		return p;
	}

	inline const T *try_get(uint16_t slot) const
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline T *try_get(uint16_t slot)
	{
		return slot < kDataChunkMaxSlots ? ptrs[slot] : nullptr;
	}

	inline bool has_slot(uint16_t slot) const
	{
		return slot < max_slot_count && ptrs[slot] != nullptr;
	}

	void zero_all(uint16_t row_limit = Capacity)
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

enum class VecConstantKind : uint8_t {
	NONE = 0,
	INT32 = 1,
	INT64 = 2,
	WIDE128 = 3,
	DOUBLE = 4,
	STRING = 5,
};

struct VecConstantSlot {
	VecConstantKind kind = VecConstantKind::NONE;
	bool is_null = false;
	int32_t i32 = 0;
	int64_t i64 = 0;
	double f64 = 0.0;
	NumericWideInt wide = WideIntFromInt64(0);
	VecStringRef str{0, 0, 0};
};

enum class VecPhysicalType : uint8_t {
	INT32 = 0,
	INT64 = 1,
	WIDE128 = 2,
	DOUBLE = 3,
	STRING_REF = 4,
};

enum class VecEncodingKind : uint8_t {
	FLAT = 0,
	CONSTANT = 1,
	DICTIONARY = 2,
};

/* Unified, zero-allocation descriptor over a single logical column slot so
 * vectorized kernels resolve encoding/null/data pointers once per chunk. */
struct ColumnVectorView {
	VecPhysicalType physical_type = VecPhysicalType::INT32;
	VecEncodingKind encoding = VecEncodingKind::FLAT;
	uint8_t slot = 0;
	uint8_t source_slot = 0;
	const void *flat_data = nullptr;
	const uint8_t *null_bytes = nullptr;
	const uint16_t *dict_indices = nullptr;
	const VecConstantSlot *constant = nullptr;
	const char *string_arena_base = nullptr;
};

template <uint16_t Capacity>
struct alignas(kVectorSimdAlignment) DataChunk {
	static void *operator new(std::size_t size)
	{
		return MemoryContextAllocAligned(CurrentMemoryContext, size, alignof(DataChunk), 0);
	}

	static void operator delete(void *ptr) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	static void operator delete(void *ptr, std::size_t) noexcept
	{
		if (ptr != nullptr)
			pfree(ptr);
	}

	uint16_t count;
	DataChunkColumnBank<double, Capacity> double_columns;
	DataChunkColumnBank<int64_t, Capacity> int64_columns;
	DataChunkColumnBank<int32_t, Capacity> int32_columns;
	DataChunkColumnBank<VecStringRef, Capacity> string_columns;
	DataChunkColumnBank<uint8_t, Capacity> nulls;
	DataChunkColumnBank<ValidityMask<Capacity>, 1> validity_masks;
	DataChunkColumnBank<uint16_t, Capacity> double_dict_indices;
	DataChunkColumnBank<uint16_t, Capacity> int64_dict_indices;
	DataChunkColumnBank<uint16_t, Capacity> int32_dict_indices;
	DataChunkColumnBank<uint16_t, Capacity> string_dict_indices;
	VecDictionaryDesc double_dict[kDataChunkMaxSlots];
	VecDictionaryDesc int64_dict[kDataChunkMaxSlots];
	VecDictionaryDesc int32_dict[kDataChunkMaxSlots];
	VecDictionaryDesc string_dict[kDataChunkMaxSlots];
	uint64_t constant_slot_mask[3];
	VecConstantSlot constants[kDataChunkMaxSlots];
	SelectionVector sel;
	bool has_selection;
	bool any_dict_active;
	bool any_const_active;
	uint64_t wide128_slot_mask[3];
	uint8_t wide128_slot_index[kDataChunkMaxSlots];
	VolVecVector<char> string_arena;
	VolVecVector<NumericWideInt> wide128_arena;

	DataChunk()
		: count(0),
		  constant_slot_mask{0, 0, 0},
		  has_selection(false),
		  any_dict_active(false),
		  any_const_active(false),
		  wide128_slot_mask{0, 0, 0},
		  string_arena(PgMemoryContextAllocator<char>(CurrentMemoryContext)),
		  wide128_arena(PgMemoryContextAllocator<NumericWideInt>(CurrentMemoryContext))
	{
		std::memset(wide128_slot_index, 0xFF, sizeof(wide128_slot_index));
		std::memset(double_dict, 0, sizeof(double_dict));
		std::memset(int64_dict, 0, sizeof(int64_dict));
		std::memset(int32_dict, 0, sizeof(int32_dict));
		std::memset(string_dict, 0, sizeof(string_dict));
	}

	DataChunk(const DataChunk &other)
		: count(0),
		  constant_slot_mask{0, 0, 0},
		  has_selection(false),
		  any_dict_active(false),
		  any_const_active(false),
		  wide128_slot_mask{0, 0, 0},
		  string_arena(PgMemoryContextAllocator<char>(CurrentMemoryContext)),
		  wide128_arena(PgMemoryContextAllocator<NumericWideInt>(CurrentMemoryContext))
	{
		std::memset(wide128_slot_index, 0xFF, sizeof(wide128_slot_index));
		std::memset(double_dict, 0, sizeof(double_dict));
		std::memset(int64_dict, 0, sizeof(int64_dict));
		std::memset(int32_dict, 0, sizeof(int32_dict));
		std::memset(string_dict, 0, sizeof(string_dict));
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
		double_columns.copy_active_rows(other.double_columns, other.count);
		int64_columns.copy_active_rows(other.int64_columns, other.count);
		int32_columns.copy_active_rows(other.int32_columns, other.count);
		string_columns.copy_active_rows(other.string_columns, other.count);
		nulls.copy_active_rows(other.nulls, other.count);
		validity_masks.copy_active_rows(other.validity_masks, 1);

		any_dict_active = other.any_dict_active;
		if (other.any_dict_active)
		{
			const uint16_t dict_rows = other.logical_count();
			double_dict_indices.copy_active_rows(other.double_dict_indices, dict_rows);
			int64_dict_indices.copy_active_rows(other.int64_dict_indices, dict_rows);
			int32_dict_indices.copy_active_rows(other.int32_dict_indices, dict_rows);
			string_dict_indices.copy_active_rows(other.string_dict_indices, dict_rows);
			std::memcpy(double_dict, other.double_dict, sizeof(double_dict));
			std::memcpy(int64_dict, other.int64_dict, sizeof(int64_dict));
			std::memcpy(int32_dict, other.int32_dict, sizeof(int32_dict));
			std::memcpy(string_dict, other.string_dict, sizeof(string_dict));
		}
		else
		{
			clear_dictionaries();
		}

		any_const_active = other.any_const_active;
		std::memcpy(constant_slot_mask, other.constant_slot_mask, sizeof(constant_slot_mask));
		if (other.any_const_active)
		{
			for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
			{
				if (other.has_constant_bit(static_cast<uint8_t>(slot)))
					constants[slot] = other.constants[slot];
				else
					constants[slot].kind = VecConstantKind::NONE;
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

		std::memcpy(wide128_slot_mask, other.wide128_slot_mask, sizeof(wide128_slot_mask));
		std::memcpy(wide128_slot_index, other.wide128_slot_index, sizeof(wide128_slot_index));
		string_arena = other.string_arena;
		wide128_arena = other.wide128_arena;
	}

	inline uint16_t logical_count() const
	{
		return has_selection ? sel.count : count;
	}

	inline uint16_t physical_row(uint16_t logical_idx) const
	{
		return has_selection ? sel.row_ids[logical_idx] : logical_idx;
	}

	inline bool has_constant_bit(uint8_t slot) const
	{
		return (constant_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	inline void set_constant_bit(uint8_t slot)
	{
		constant_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
		any_const_active = true;
	}

	inline void clear_constant(uint8_t slot)
	{
		if (!any_const_active || !has_constant_bit(slot))
			return;
		constant_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
		constants[slot].kind = VecConstantKind::NONE;
		constants[slot].is_null = false;
		any_const_active =
			((constant_slot_mask[0] | constant_slot_mask[1] | constant_slot_mask[2]) != 0);
	}

	void clear_constants()
	{
		if (!any_const_active)
			return;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			if (has_constant_bit(static_cast<uint8_t>(slot)))
			{
				constants[slot].kind = VecConstantKind::NONE;
				constants[slot].is_null = false;
			}
		}
		constant_slot_mask[0] = 0;
		constant_slot_mask[1] = 0;
		constant_slot_mask[2] = 0;
		any_const_active = false;
	}

	inline bool is_constant(uint8_t slot) const
	{
		return any_const_active && has_constant_bit(slot);
	}

	inline bool has_any_constant() const
	{
		return any_const_active;
	}

	void set_int32_constant(uint8_t slot, int32_t value, bool null_flag = false)
	{
		clear_int32_dictionary(slot);
		clear_wide128_bit(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = VecConstantKind::INT32;
		cs.is_null = null_flag;
		cs.i32 = null_flag ? 0 : value;
		cs.i64 = cs.i32;
		cs.wide = WideIntFromInt64(cs.i64);
		set_constant_bit(slot);
	}

	void set_int64_constant(uint8_t slot, int64_t value, bool null_flag = false)
	{
		clear_int64_dictionary(slot);
		clear_wide128_bit(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = VecConstantKind::INT64;
		cs.is_null = null_flag;
		cs.i64 = null_flag ? 0 : value;
		cs.i32 = static_cast<int32_t>(cs.i64);
		cs.wide = WideIntFromInt64(cs.i64);
		set_constant_bit(slot);
	}

	void copy_constant_slot(uint8_t dst_slot, uint8_t src_slot)
	{
		if (dst_slot == src_slot)
			return;
		Assert(is_constant(src_slot));
		clear_int32_dictionary(dst_slot);
		clear_int64_dictionary(dst_slot);
		clear_double_dictionary(dst_slot);
		clear_string_dictionary(dst_slot);
		clear_wide128_bit(dst_slot);
		constants[dst_slot] = constants[src_slot];
		set_constant_bit(dst_slot);
	}

	void set_wide128_constant(uint8_t slot, NumericWideInt value, bool null_flag = false)
	{
		if (!null_flag && WideIntFitsInt64(value))
		{
			set_int64_constant(slot, static_cast<int64_t>(WideIntLow64(value)), false);
			return;
		}
		clear_int64_dictionary(slot);
		clear_wide128_bit(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = VecConstantKind::WIDE128;
		cs.is_null = null_flag;
		cs.wide = null_flag ? WideIntFromInt64(0) : value;
		cs.i64 = static_cast<int64_t>(WideIntLow64(cs.wide));
		set_constant_bit(slot);
	}

	void set_double_constant(uint8_t slot, double value, bool null_flag = false)
	{
		clear_double_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = VecConstantKind::DOUBLE;
		cs.is_null = null_flag;
		cs.f64 = null_flag ? 0.0 : value;
		set_constant_bit(slot);
	}

	void set_string_constant(uint8_t slot, const char *data, uint32_t len, bool null_flag = false)
	{
		clear_string_dictionary(slot);
		VecConstantSlot &cs = constants[slot];
		cs = VecConstantSlot{};
		cs.kind = VecConstantKind::STRING;
		cs.is_null = null_flag;
		cs.str = null_flag ? VecStringRef{0, 0, 0} : store_string_bytes(data, len);
		set_constant_bit(slot);
	}

	void clear_dictionaries()
	{
		if (!any_dict_active)
			return;
		std::memset(double_dict, 0, sizeof(double_dict));
		std::memset(int64_dict, 0, sizeof(int64_dict));
		std::memset(int32_dict, 0, sizeof(int32_dict));
		std::memset(string_dict, 0, sizeof(string_dict));
		any_dict_active = false;
	}

	inline bool has_wide128_bit(uint8_t slot) const
	{
		return (wide128_slot_mask[slot >> 6] & (uint64_t{1} << (slot & 63u))) != 0;
	}

	inline void set_wide128_bit(uint8_t slot)
	{
		wide128_slot_mask[slot >> 6] |= (uint64_t{1} << (slot & 63u));
	}

	inline void clear_wide128_bit(uint8_t slot)
	{
		wide128_slot_mask[slot >> 6] &= ~(uint64_t{1} << (slot & 63u));
	}

	void reset_lightweight()
	{
		count = 0;
		sel.clear();
		has_selection = false;
		if ((wide128_slot_mask[0] | wide128_slot_mask[1] | wide128_slot_mask[2]) != 0)
		{
			wide128_slot_mask[0] = 0;
			wide128_slot_mask[1] = 0;
			wide128_slot_mask[2] = 0;
			std::memset(wide128_slot_index, 0xFF, sizeof(wide128_slot_index));
			wide128_arena.clear();
		}
		clear_dictionaries();
		clear_constants();
		string_arena.clear();
	}

	void reset()
	{
		reset_lightweight();
		nulls.zero_all();
		for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
		{
			if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
				vm->set_all_valid();
		}
	}

	bool has_any_dictionary() const
	{
		return any_dict_active;
	}

	bool is_encoded() const
	{
		return has_selection || any_const_active || any_dict_active;
	}

	bool has_int32_dictionary(uint8_t slot) const { return int32_dict[slot].active; }
	bool has_int64_dictionary(uint8_t slot) const { return int64_dict[slot].active; }
	bool has_double_dictionary(uint8_t slot) const { return double_dict[slot].active; }
	bool has_string_dictionary(uint8_t slot) const { return string_dict[slot].active; }

	void clear_int32_dictionary(uint8_t slot) { int32_dict[slot] = VecDictionaryDesc{false, 0, 0}; }
	void clear_int64_dictionary(uint8_t slot) { int64_dict[slot] = VecDictionaryDesc{false, 0, 0}; }
	void clear_double_dictionary(uint8_t slot) { double_dict[slot] = VecDictionaryDesc{false, 0, 0}; }
	void clear_string_dictionary(uint8_t slot) { string_dict[slot] = VecDictionaryDesc{false, 0, 0}; }

	void set_int32_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices, uint16_t logical_n)
	{
		clear_constant(slot);
		int32_dict[slot] = VecDictionaryDesc{true, source_slot, 0};
		any_dict_active = true;
		std::memcpy(int32_dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}
	void set_int64_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices, uint16_t logical_n)
	{
		clear_constant(slot);
		int64_dict[slot] = VecDictionaryDesc{true, source_slot, 0};
		any_dict_active = true;
		std::memcpy(int64_dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}
	void set_double_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices, uint16_t logical_n)
	{
		clear_constant(slot);
		double_dict[slot] = VecDictionaryDesc{true, source_slot, 0};
		any_dict_active = true;
		std::memcpy(double_dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}
	void set_string_dictionary(uint8_t slot, uint8_t source_slot, const uint16_t *indices, uint16_t logical_n)
	{
		clear_constant(slot);
		string_dict[slot] = VecDictionaryDesc{true, source_slot, 0};
		any_dict_active = true;
		std::memcpy(string_dict_indices[slot], indices, logical_n * sizeof(uint16_t));
	}

	inline ValidityMask<Capacity> &validity(uint8_t slot)
	{
		return validity_masks[slot][0];
	}

	inline const ValidityMask<Capacity> &validity(uint8_t slot) const
	{
		return validity_masks[slot][0];
	}

	ValidityMask<Capacity> &sync_validity_from_nulls(uint8_t slot, uint16_t row_count)
	{
		ValidityMask<Capacity> &vm = validity_masks[slot][0];
		if (is_constant(slot))
		{
			if (constants[slot].is_null)
				vm.set_all_null(row_count);
			else
				vm.set_all_valid(row_count);
			return vm;
		}
		const uint8_t *nb = nulls.try_get(slot);
		vm.from_null_bytes(nb, row_count);
		return vm;
	}

	void sync_nulls_from_validity(uint8_t slot, uint16_t row_count)
	{
		const ValidityMask<Capacity> *vm = validity_masks.try_get(slot);
		if (vm == nullptr)
		{
			std::memset(nulls[slot], 0, row_count);
			return;
		}
		vm->to_null_bytes(nulls[slot], row_count);
	}

	inline bool is_null(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].is_null;
		if (unlikely(any_dict_active))
		{
			if (int32_dict[slot].active)
				return is_null(int32_dict[slot].source_slot, int32_dict_indices[slot][row_idx]);
			if (int64_dict[slot].active)
				return is_null(int64_dict[slot].source_slot, int64_dict_indices[slot][row_idx]);
			if (double_dict[slot].active)
				return is_null(double_dict[slot].source_slot, double_dict_indices[slot][row_idx]);
			if (string_dict[slot].active)
				return is_null(string_dict[slot].source_slot, string_dict_indices[slot][row_idx]);
		}
		const uint8_t *nb = nulls.try_get(slot);
		return nb != nullptr && nb[row_idx] != 0;
	}

	bool column_has_nulls(uint8_t slot, uint16_t row_count) const
	{
		if (row_count == 0)
			return false;
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].is_null;
		const uint8_t *nb = nulls.try_get(slot);
		return nb != nullptr && std::memchr(nb, 1, row_count) != nullptr;
	}

	int32_t get_int32(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].i32;
		if (unlikely(any_dict_active && int32_dict[slot].active))
			return int32_columns[int32_dict[slot].source_slot][int32_dict_indices[slot][row_idx]];
		return int32_columns[slot][row_idx];
	}

	int64_t get_int64(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].i64;
		if (unlikely(any_dict_active && int64_dict[slot].active))
			return int64_columns[int64_dict[slot].source_slot][int64_dict_indices[slot][row_idx]];
		return int64_columns[slot][row_idx];
	}

	bool has_wide128(uint8_t slot) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].kind == VecConstantKind::WIDE128;
		const uint8_t eff_slot = (any_dict_active && int64_dict[slot].active)
			? int64_dict[slot].source_slot : slot;
		return has_wide128_bit(eff_slot);
	}

	void clear_wide128(uint8_t slot)
	{
		clear_wide128_bit(slot);
	}

	NumericWideInt *wide128_slot_data(uint8_t slot)
	{
		if (!has_wide128_bit(slot))
			return nullptr;
		return wide128_arena.data() + static_cast<size_t>(wide128_slot_index[slot]) * Capacity;
	}

	const NumericWideInt *wide128_slot_data(uint8_t slot) const
	{
		if (!has_wide128_bit(slot))
			return nullptr;
		return wide128_arena.data() + static_cast<size_t>(wide128_slot_index[slot]) * Capacity;
	}

	NumericWideInt *ensure_wide128_slot(uint8_t slot, uint16_t backfill_rows)
	{
		if (has_wide128_bit(slot))
			return wide128_arena.data() + static_cast<size_t>(wide128_slot_index[slot]) * Capacity;
		if (wide128_slot_index[slot] == UINT8_MAX)
		{
			const uint8_t slab_idx = static_cast<uint8_t>(wide128_arena.size() / Capacity);
			wide128_arena.resize(wide128_arena.size() + Capacity, WideIntFromInt64(0));
			wide128_slot_index[slot] = slab_idx;
		}
		NumericWideInt *slab = wide128_arena.data() + static_cast<size_t>(wide128_slot_index[slot]) * Capacity;
		const int64_t *src = int64_columns.try_get(slot);
		for (uint16_t r = 0; r < backfill_rows; ++r)
			slab[r] = WideIntFromInt64(src != nullptr ? src[r] : 0);
		set_wide128_bit(slot);
		return slab;
	}

	void set_wide128(uint8_t slot, uint16_t row_idx, NumericWideInt value)
	{
		clear_constant(slot);
		if (!has_wide128_bit(slot) && WideIntFitsInt64(value))
		{
			int64_columns[slot][row_idx] = static_cast<int64_t>(WideIntLow64(value));
			return;
		}
		const uint16_t bf = has_selection ? std::max(row_idx, count) : row_idx;
		NumericWideInt *slab = ensure_wide128_slot(slot, bf);
		slab[row_idx] = value;
		int64_columns[slot][row_idx] = static_cast<int64_t>(WideIntLow64(value));
	}

	NumericWideInt get_wide128(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].wide;
		if (unlikely(any_dict_active && int64_dict[slot].active))
		{
			const uint8_t src = int64_dict[slot].source_slot;
			const uint16_t idx = int64_dict_indices[slot][row_idx];
			if (has_wide128_bit(src))
				return wide128_arena[static_cast<size_t>(wide128_slot_index[src]) * Capacity + idx];
			return WideIntFromInt64(int64_columns[src][idx]);
		}
		if (has_wide128_bit(slot))
			return wide128_arena[static_cast<size_t>(wide128_slot_index[slot]) * Capacity + row_idx];
		return WideIntFromInt64(int64_columns[slot][row_idx]);
	}

	double get_double(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].f64;
		if (unlikely(any_dict_active && double_dict[slot].active))
			return double_columns[double_dict[slot].source_slot][double_dict_indices[slot][row_idx]];
		return double_columns[slot][row_idx];
	}

	VecStringRef get_string_ref(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return constants[slot].str;
		if (unlikely(any_dict_active && string_dict[slot].active))
			return string_columns[string_dict[slot].source_slot][string_dict_indices[slot][row_idx]];
		return string_columns[slot][row_idx];
	}

	const char *get_string_ptr(uint8_t slot, uint16_t row_idx) const
	{
		if (unlikely(any_const_active && has_constant_bit(slot)))
			return VecStringRefDataPtr(constants[slot].str, string_arena.data());
		const VecStringRef *ref = nullptr;
		if (unlikely(any_dict_active && string_dict[slot].active))
			ref = &string_columns[string_dict[slot].source_slot][string_dict_indices[slot][row_idx]];
		else
			ref = &string_columns[slot][row_idx];
		return VecStringRefDataPtr(*ref, string_arena.data());
	}

	void materialize_constant_slot(uint8_t slot, uint16_t n)
	{
		if (!is_constant(slot))
			return;
		const VecConstantSlot cs = constants[slot];
		clear_constant(slot);
		uint8_t *nb = nulls[slot];
		std::memset(nb, cs.is_null ? 1 : 0, n);
		if (cs.is_null && string_columns.has_slot(slot))
			std::memset(string_columns[slot], 0, n * sizeof(VecStringRef));
		if (ValidityMask<Capacity> *vm = validity_masks.try_get(slot))
		{
			if (cs.is_null)
				vm->set_all_null(n);
			else
				vm->set_all_valid(n);
		}
		switch (cs.kind)
		{
			case VecConstantKind::INT32:
			{
				int32_t *dst = int32_columns[slot];
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cs.i32;
				break;
			}
			case VecConstantKind::INT64:
			{
				int64_t *dst = int64_columns[slot];
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cs.i64;
				break;
			}
			case VecConstantKind::WIDE128:
			{
				NumericWideInt *slab = ensure_wide128_slot(slot, 0);
				int64_t *dst = int64_columns[slot];
				const int64_t lo = static_cast<int64_t>(WideIntLow64(cs.wide));
				for (uint16_t r = 0; r < n; ++r)
				{
					slab[r] = cs.wide;
					dst[r] = lo;
				}
				break;
			}
			case VecConstantKind::DOUBLE:
			{
				double *dst = double_columns[slot];
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cs.f64;
				break;
			}
			case VecConstantKind::STRING:
			{
				VecStringRef *dst = string_columns[slot];
				for (uint16_t r = 0; r < n; ++r)
					dst[r] = cs.str;
				break;
			}
			case VecConstantKind::NONE:
				break;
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

	/* Compacts flat/wide columns in-place using `sel` while leaving Constant
	 * Vectors untouched (constants are row-position-invariant). */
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
		if (any_dict_active)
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
			/* Check if row_ids are non-decreasing with row_ids[i] >= i so in-place
			 * column-major forward gather never clobbers a source row needed later. */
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
				for (uint16_t slot = 0; slot < double_columns.max_slot_count; ++slot)
				{
					if (!double_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					double *col = double_columns[slot];
					for (uint16_t w = first_diff; w < selected; ++w)
						col[w] = col[sids[w]];
				}
				for (uint16_t slot = 0; slot < int64_columns.max_slot_count; ++slot)
				{
					if (is_constant(static_cast<uint8_t>(slot)))
						continue;
					if (int64_columns.has_slot(slot))
					{
						int64_t *col = int64_columns[slot];
						for (uint16_t w = first_diff; w < selected; ++w)
							col[w] = col[sids[w]];
					}
					if (NumericWideInt *wcol = wide128_slot_data(static_cast<uint8_t>(slot)))
					{
						for (uint16_t w = first_diff; w < selected; ++w)
							wcol[w] = wcol[sids[w]];
					}
				}
				for (uint16_t slot = 0; slot < int32_columns.max_slot_count; ++slot)
				{
					if (!int32_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					int32_t *col = int32_columns[slot];
					for (uint16_t w = first_diff; w < selected; ++w)
						col[w] = col[sids[w]];
				}
				for (uint16_t slot = 0; slot < string_columns.max_slot_count; ++slot)
				{
					if (!string_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					VecStringRef *col = string_columns[slot];
					for (uint16_t w = first_diff; w < selected; ++w)
						col[w] = col[sids[w]];
				}
				for (uint16_t slot = 0; slot < nulls.max_slot_count; ++slot)
				{
					if (!nulls.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					uint8_t *col = nulls[slot];
					for (uint16_t w = first_diff; w < selected; ++w)
						col[w] = col[sids[w]];
				}
			}
			else
			{
				for (uint16_t slot = 0; slot < double_columns.max_slot_count; ++slot)
				{
					if (!double_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					double tmp[Capacity];
					for (uint16_t i = 0; i < selected; ++i)
						tmp[i] = double_columns[slot][sel.row_ids[i]];
					std::memcpy(double_columns[slot], tmp, selected * sizeof(double));
				}
				for (uint16_t slot = 0; slot < int64_columns.max_slot_count; ++slot)
				{
					if (is_constant(static_cast<uint8_t>(slot)))
						continue;
					if (int64_columns.has_slot(slot))
					{
						int64_t tmp[Capacity];
						for (uint16_t i = 0; i < selected; ++i)
							tmp[i] = int64_columns[slot][sel.row_ids[i]];
						std::memcpy(int64_columns[slot], tmp, selected * sizeof(int64_t));
					}
					if (NumericWideInt *w = wide128_slot_data(static_cast<uint8_t>(slot)))
					{
						NumericWideInt wtmp[Capacity];
						for (uint16_t i = 0; i < selected; ++i)
							wtmp[i] = w[sel.row_ids[i]];
						std::memcpy(w, wtmp, selected * sizeof(NumericWideInt));
					}
				}
				for (uint16_t slot = 0; slot < int32_columns.max_slot_count; ++slot)
				{
					if (!int32_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					int32_t tmp[Capacity];
					for (uint16_t i = 0; i < selected; ++i)
						tmp[i] = int32_columns[slot][sel.row_ids[i]];
					std::memcpy(int32_columns[slot], tmp, selected * sizeof(int32_t));
				}
				for (uint16_t slot = 0; slot < string_columns.max_slot_count; ++slot)
				{
					if (!string_columns.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					VecStringRef tmp[Capacity];
					for (uint16_t i = 0; i < selected; ++i)
						tmp[i] = string_columns[slot][sel.row_ids[i]];
					std::memcpy(string_columns[slot], tmp, selected * sizeof(VecStringRef));
				}
				for (uint16_t slot = 0; slot < nulls.max_slot_count; ++slot)
				{
					if (!nulls.has_slot(slot) || is_constant(static_cast<uint8_t>(slot)))
						continue;
					uint8_t tmp[Capacity];
					for (uint16_t i = 0; i < selected; ++i)
						tmp[i] = nulls[slot][sel.row_ids[i]];
					std::memcpy(nulls[slot], tmp, selected * sizeof(uint8_t));
				}
			}
			for (uint16_t slot = 0; slot < validity_masks.max_slot_count; ++slot)
			{
				if (validity_masks.has_slot(slot) && !is_constant(static_cast<uint8_t>(slot)))
					sync_validity_from_nulls(static_cast<uint8_t>(slot), selected);
			}
		}

		count = selected;
		sel.clear();
		has_selection = false;
	}

	void materialize_dictionaries()
	{
		if (!any_dict_active)
			return;
		const uint16_t n = count;
		for (uint16_t slot = 0; slot < kDataChunkMaxSlots; ++slot)
		{
			const uint8_t s = static_cast<uint8_t>(slot);
			if (int32_dict[slot].active)
			{
				int32_t tmp[Capacity];
				uint8_t ntmp[Capacity];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = get_int32(s, r);
					ntmp[r] = is_null(s, r) ? 1 : 0;
				}
				clear_int32_dictionary(s);
				std::memcpy(int32_columns[slot], tmp, n * sizeof(int32_t));
				std::memcpy(nulls[slot], ntmp, n);
			}
			if (int64_dict[slot].active)
			{
				const bool wide = has_wide128(s);
				uint8_t ntmp[Capacity];
				if (wide)
				{
					NumericWideInt wtmp[Capacity];
					for (uint16_t r = 0; r < n; ++r)
					{
						wtmp[r] = get_wide128(s, r);
						ntmp[r] = is_null(s, r) ? 1 : 0;
					}
					clear_int64_dictionary(s);
					NumericWideInt *slab = ensure_wide128_slot(s, 0);
					for (uint16_t r = 0; r < n; ++r)
					{
						slab[r] = wtmp[r];
						int64_columns[slot][r] = static_cast<int64_t>(WideIntLow64(wtmp[r]));
					}
				}
				else
				{
					int64_t tmp[Capacity];
					for (uint16_t r = 0; r < n; ++r)
					{
						tmp[r] = get_int64(s, r);
						ntmp[r] = is_null(s, r) ? 1 : 0;
					}
					clear_int64_dictionary(s);
					std::memcpy(int64_columns[slot], tmp, n * sizeof(int64_t));
				}
				std::memcpy(nulls[slot], ntmp, n);
			}
			if (double_dict[slot].active)
			{
				double tmp[Capacity];
				uint8_t ntmp[Capacity];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = get_double(s, r);
					ntmp[r] = is_null(s, r) ? 1 : 0;
				}
				clear_double_dictionary(s);
				std::memcpy(double_columns[slot], tmp, n * sizeof(double));
				std::memcpy(nulls[slot], ntmp, n);
			}
			if (string_dict[slot].active)
			{
				VecStringRef tmp[Capacity];
				uint8_t ntmp[Capacity];
				for (uint16_t r = 0; r < n; ++r)
				{
					tmp[r] = get_string_ref(s, r);
					ntmp[r] = is_null(s, r) ? 1 : 0;
				}
				clear_string_dictionary(s);
				std::memcpy(string_columns[slot], tmp, n * sizeof(VecStringRef));
				std::memcpy(nulls[slot], ntmp, n);
			}
		}
		any_dict_active = false;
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
		if (len > 65536)
			elog(ERROR, "pg_yaap suspicious string length %u while materializing DataChunk", len);
		std::memcpy(&ref.prefix, data, len > 8 ? 8 : len);
		if (len <= 8)
		{
			ref.offset = kVecStringInlineOffset;
			return ref;
		}
		ref.offset = static_cast<uint32_t>(string_arena.size());
		string_arena.insert(string_arena.end(), data, data + len);
		return ref;
	}

	const char *get_string_ptr(const VecStringRef &ref) const
	{
		return VecStringRefDataPtr(ref, string_arena.data());
	}

	ColumnVectorView vector_view(uint8_t slot, VecPhysicalType ptype) const
	{
		ColumnVectorView v{};
		v.physical_type = ptype;
		v.slot = slot;
		v.source_slot = slot;
		v.string_arena_base = string_arena.data();
		if (unlikely(any_const_active && has_constant_bit(slot)))
		{
			v.encoding = VecEncodingKind::CONSTANT;
			v.constant = &constants[slot];
			return v;
		}
		if (unlikely(any_dict_active))
		{
			switch (ptype)
			{
				case VecPhysicalType::INT32:
					if (int32_dict[slot].active)
					{
						v.encoding = VecEncodingKind::DICTIONARY;
						v.source_slot = int32_dict[slot].source_slot;
						v.dict_indices = int32_dict_indices.try_get(slot);
					}
					break;
				case VecPhysicalType::INT64:
				case VecPhysicalType::WIDE128:
					if (int64_dict[slot].active)
					{
						v.encoding = VecEncodingKind::DICTIONARY;
						v.source_slot = int64_dict[slot].source_slot;
						v.dict_indices = int64_dict_indices.try_get(slot);
					}
					break;
				case VecPhysicalType::DOUBLE:
					if (double_dict[slot].active)
					{
						v.encoding = VecEncodingKind::DICTIONARY;
						v.source_slot = double_dict[slot].source_slot;
						v.dict_indices = double_dict_indices.try_get(slot);
					}
					break;
				case VecPhysicalType::STRING_REF:
					if (string_dict[slot].active)
					{
						v.encoding = VecEncodingKind::DICTIONARY;
						v.source_slot = string_dict[slot].source_slot;
						v.dict_indices = string_dict_indices.try_get(slot);
					}
					break;
			}
		}
		v.null_bytes = nulls.try_get(v.source_slot);
		switch (ptype)
		{
			case VecPhysicalType::INT32:
				v.flat_data = int32_columns.try_get(v.source_slot);
				break;
			case VecPhysicalType::INT64:
				v.flat_data = int64_columns.try_get(v.source_slot);
				break;
			case VecPhysicalType::WIDE128:
				v.flat_data = has_wide128_bit(v.source_slot)
					? static_cast<const void *>(wide128_slot_data(v.source_slot))
					: static_cast<const void *>(int64_columns.try_get(v.source_slot));
				break;
			case VecPhysicalType::DOUBLE:
				v.flat_data = double_columns.try_get(v.source_slot);
				break;
			case VecPhysicalType::STRING_REF:
				v.flat_data = string_columns.try_get(v.source_slot);
				break;
		}
		return v;
	}

	void get_double_ptrs(double **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = double_columns[i]; }
	void get_int64_ptrs(int64_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int64_columns[i]; }
	void get_int32_ptrs(int32_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = int32_columns[i]; }
	void get_string_ptrs(VecStringRef **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = string_columns[i]; }
	void get_null_ptrs(uint8_t **out) { for (int i = 0; i < kDataChunkInlineSlots; i++) out[i] = nulls[i]; }
};

static constexpr int kMaxDeformTargets = kDataChunkMaxSlots;
enum class DeformDecodeKind : uint8_t {
	kInt16,
	kInt32,
	kInt64,
	kDate32,
	kFloat8,
	kNumeric,
	kStringRef,
	kName,
	kBpchar1,
	kBool1,
	kChar1,
	kUInt32,
	kFloat4ToDouble,
	kFixedBytes,
	kVarlenaRaw,
};
struct DeformTarget {
	int att_index;
	uint16_t dst_col;
	DeformDecodeKind decode_kind;
	uint16_t fixed_byte_len = 0;
};
struct DeformProgram {
	int ntargets;
	int last_att_index;
	DeformTarget targets[kMaxDeformTargets];
	void reset() { ntargets = 0; last_att_index = -1; }
	void add_target(int att, int dst, DeformDecodeKind k, uint16_t fixed_len = 0) {
		if (ntargets < kMaxDeformTargets)
			targets[ntargets++] = {att, static_cast<uint16_t>(dst), k, fixed_len};
	}
	void finalize() {
		for (int i = 1; i < ntargets; i++) {
			DeformTarget key = targets[i];
			int j = i - 1;
			while (j >= 0 && targets[j].att_index > key.att_index) {
				targets[j + 1] = targets[j];
				j--;
			}
			targets[j + 1] = key;
		}
		last_att_index = (ntargets > 0) ? targets[ntargets - 1].att_index : -1;
	}
};
struct DeformBindings { void *columns_data[kMaxDeformTargets]; uint8_t *columns_nulls[kMaxDeformTargets]; int ncolumns; DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk; };
typedef void (*JitDeformFunc)(HeapTupleHeader tuphdr, void **col_data_ptrs, uint8_t **col_null_ptrs, uint32 row_idx, DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);
typedef void (*JitDeformBatchFunc)(const HeapTupleHeader *tuphdrs, uint32 n, void **col_data_ptrs, uint8_t **col_null_ptrs, uint32 base_row_idx, DataChunk<DEFAULT_CHUNK_SIZE> *owner_chunk);

} // namespace pg_yaap
