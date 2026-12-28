#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace yaap::core {

/*
 * German-style 16-byte self-contained string descriptor (DuckDB string_t /
 * Velox StringView layout) used across ColumnVector, DataChunk, EvalBatch,
 * and vectorized expression kernels.
 *
 * Layout (16 bytes):
 *   - [0..3]  uint32_t len
 *   - [4..7]  char     prefix[4]
 *   - [8..15] union:
 *       * len <= 12 (inline): char inlined[8], forming 12 contiguous
 *         zero-padded inline bytes across prefix[0..3] + inlined[0..7].
 *       * len >  12 (heap):   const char *ptr pointing directly to the full
 *         character payload owned by the ColumnVector's StringBufferList.
 *
 * Because unused inline bytes are strictly zero-padded:
 *   1. sv.data() needs NO external arena_base pointer (len <= 12 ? prefix : ptr).
 *   2. Equality executes in two 64-bit integer comparisons for all <= 12B strings,
 *      and rejects length or 4-byte prefix mismatches in one 64-bit comparison.
 *   3. Bytewise ordering compares big-endian bswap32(prefix) before touching ptr.
 */
struct alignas(8) YaapStringView {
	static constexpr uint32_t kPrefixLength = 4;
	static constexpr uint32_t kInlineLength = 12;

	uint32_t len;
	union {
		char inlined_all[kInlineLength];
		struct {
			char prefix[kPrefixLength];
			unsigned char ptr_bytes[sizeof(const char *)];
		} ext;
	} rep;

	constexpr YaapStringView() noexcept
		: len(0), rep{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}
	{
	}

	static inline YaapStringView MakeEmpty() noexcept
	{
		return YaapStringView{};
	}

	static inline YaapStringView MakeInline(const char *src, uint32_t length) noexcept
	{
		assert(length <= kInlineLength);
		YaapStringView out{};
		out.len = length;
		if (length > 0 && src != nullptr)
			std::memcpy(out.rep.inlined_all, src, length);
		return out;
	}

	static inline YaapStringView MakeExternal(const char *external_ptr, uint32_t length) noexcept
	{
		if (length <= kInlineLength)
			return MakeInline(external_ptr, length);
		assert(external_ptr != nullptr);
		YaapStringView out{};
		out.len = length;
		std::memcpy(out.rep.ext.prefix, external_ptr, kPrefixLength);
		std::memcpy(out.rep.ext.ptr_bytes, &external_ptr, sizeof(external_ptr));
		return out;
	}

	constexpr uint32_t size() const noexcept { return len; }
	constexpr bool empty() const noexcept { return len == 0; }
	constexpr bool is_inline() const noexcept { return len <= kInlineLength; }

	inline const char *prefix_bytes() const noexcept
	{
		return rep.inlined_all;
	}

	inline const char *external_ptr() const noexcept
	{
		const char *p = nullptr;
		std::memcpy(&p, rep.ext.ptr_bytes, sizeof(p));
		return p;
	}

	inline void set_external_ptr(const char *p) noexcept
	{
		std::memcpy(rep.ext.ptr_bytes, &p, sizeof(p));
	}

	inline const char *data() const & noexcept
	{
		return len <= kInlineLength ? rep.inlined_all : external_ptr();
	}

	/* Prevent taking an interior inline pointer into a dying rvalue temporary. */
	const char *data() && = delete;

	inline std::string_view sv() const & noexcept
	{
		return std::string_view(data(), len);
	}

	std::string_view sv() && = delete;

	inline uint64_t word0() const noexcept
	{
		uint64_t w = 0;
		std::memcpy(&w, this, sizeof(uint64_t));
		return w;
	}

	inline uint64_t word1() const noexcept
	{
		uint64_t w = 0;
		std::memcpy(&w, reinterpret_cast<const char *>(this) + sizeof(uint64_t), sizeof(uint64_t));
		return w;
	}

	inline uint32_t prefix_u32_le() const noexcept
	{
		uint32_t u = 0;
		std::memcpy(&u, reinterpret_cast<const char *>(this) + sizeof(uint32_t), sizeof(uint32_t));
		return u;
	}

	inline uint32_t prefix_u32_be() const noexcept
	{
		uint32_t u = 0;
		std::memcpy(&u, reinterpret_cast<const char *>(this) + sizeof(uint32_t), sizeof(uint32_t));
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
		return u;
#else
		return __builtin_bswap32(u);
#endif
	}

	inline uint64_t inline_tail_u64_be() const noexcept
	{
		uint64_t u = 0;
		std::memcpy(&u, rep.inlined_all + kPrefixLength, sizeof(uint64_t));
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
		return u;
#else
		return __builtin_bswap64(u);
#endif
	}

	inline bool Equals(const YaapStringView &other) const noexcept
	{
		if (word0() != other.word0())
			return false;
		if (len <= kInlineLength)
			return word1() == other.word1();
		const char *p1 = external_ptr();
		const char *p2 = other.external_ptr();
		return p1 == p2 ||
			   std::memcmp(p1 + kPrefixLength,
						   p2 + kPrefixLength,
						   len - kPrefixLength) == 0;
	}

	inline bool operator==(const YaapStringView &other) const noexcept
	{
		return Equals(other);
	}

	inline bool operator!=(const YaapStringView &other) const noexcept
	{
		return !Equals(other);
	}

	inline int CompareBytewise(const YaapStringView &other) const noexcept
	{
		const uint32_t p1 = prefix_u32_be();
		const uint32_t p2 = other.prefix_u32_be();
		if (p1 != p2)
			return (p1 < p2) ? -1 : 1;

		if (len <= kPrefixLength || other.len <= kPrefixLength)
			return (len < other.len) ? -1 : ((len > other.len) ? 1 : 0);

		if (len <= kInlineLength && other.len <= kInlineLength)
		{
			const uint64_t t1 = inline_tail_u64_be();
			const uint64_t t2 = other.inline_tail_u64_be();
			if (t1 != t2)
				return (t1 < t2) ? -1 : 1;
			return (len < other.len) ? -1 : ((len > other.len) ? 1 : 0);
		}

		const char *d1 = data() + kPrefixLength;
		const char *d2 = other.data() + kPrefixLength;
		const uint32_t rem = std::min(len, other.len) - kPrefixLength;
		const int cmp = std::memcmp(d1, d2, rem);
		if (cmp != 0)
			return cmp < 0 ? -1 : 1;
		return (len < other.len) ? -1 : ((len > other.len) ? 1 : 0);
	}
};

static_assert(sizeof(YaapStringView) == 16, "YaapStringView must remain 16 bytes");
static_assert(offsetof(YaapStringView, len) == 0, "YaapStringView::len must be at offset 0");
static_assert(offsetof(YaapStringView, rep) == 4, "YaapStringView::rep must be at offset 4");
static_assert(std::is_trivially_copyable_v<YaapStringView>,
			  "YaapStringView must remain trivially copyable");

/*
 * Cross-process DSA-safe 16-byte string descriptor for TupleDataCollection,
 * AggregateHashTable, HashJoin partitions, and Window/Sort segments.
 *
 * Never stores process-local virtual pointers:
 *   - len <= 12: identical binary layout to YaapStringView (12 zero-padded
 *     inline bytes across prefix[4] + tail.inlined[8], requiring 0 TDC heap
 *     bytes and 0 spinlock acquisitions!).
 *   - len >  12: prefix[4] caches the first 4 bytes; tail.heap.offset stores
 *     the 32-bit byte offset into TupleDataCollectionHeap(tdc).
 *   - Uninitialized MIN_STRING / MAX_STRING aggregate sentinel:
 *     len == 0 && tail.heap.tag == kUninitializedAggTag.
 */
struct alignas(8) TdcStringRef {
	static constexpr uint32_t kPrefixLength = 4;
	static constexpr uint32_t kInlineLength = 12;
	static constexpr uint32_t kUninitializedAggTag = UINT32_MAX - 1u;

	uint32_t len;
	union {
		char inlined_all[kInlineLength];
		struct {
			char prefix[kPrefixLength];
			struct {
				uint32_t offset;
				uint32_t tag;
			} heap;
		} ext;
	} rep;

	constexpr TdcStringRef() noexcept
		: len(0), rep{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}
	{
	}

	static inline TdcStringRef MakeEmpty() noexcept
	{
		return TdcStringRef{};
	}

	static inline TdcStringRef MakeUninitializedAgg() noexcept
	{
		TdcStringRef r{};
		r.len = 0;
		r.rep.ext.heap.offset = 0;
		r.rep.ext.heap.tag = kUninitializedAggTag;
		return r;
	}

	static inline TdcStringRef MakeInline(const char *src, uint32_t length) noexcept
	{
		assert(length <= kInlineLength);
		TdcStringRef out{};
		out.len = length;
		if (length > 0 && src != nullptr)
			std::memcpy(out.rep.inlined_all, src, length);
		return out;
	}

	static inline TdcStringRef MakeHeap(const char *src,
										uint32_t length,
										uint32_t heap_offset) noexcept
	{
		assert(length > kInlineLength);
		TdcStringRef out{};
		out.len = length;
		if (src != nullptr)
			std::memcpy(out.rep.ext.prefix, src, kPrefixLength);
		out.rep.ext.heap.offset = heap_offset;
		out.rep.ext.heap.tag = 0;
		return out;
	}

	constexpr bool is_inline() const noexcept { return len <= kInlineLength; }

	inline uint32_t heap_offset() const noexcept { return rep.ext.heap.offset; }
	inline void set_heap_offset(uint32_t off) noexcept { rep.ext.heap.offset = off; }

	inline uint32_t prefix_u32_le() const noexcept
	{
		uint32_t u = 0;
		std::memcpy(&u, reinterpret_cast<const char *>(this) + sizeof(uint32_t), sizeof(uint32_t));
		return u;
	}

	inline uint64_t word0() const noexcept
	{
		uint64_t w = 0;
		std::memcpy(&w, this, sizeof(uint64_t));
		return w;
	}

	inline uint64_t word1() const noexcept
	{
		uint64_t w = 0;
		std::memcpy(&w, reinterpret_cast<const char *>(this) + sizeof(uint64_t), sizeof(uint64_t));
		return w;
	}
};

static_assert(sizeof(TdcStringRef) == 16, "TdcStringRef must remain 16 bytes");
static_assert(offsetof(TdcStringRef, len) == 0, "TdcStringRef::len must be at offset 0");
static_assert(offsetof(TdcStringRef, rep) == 4, "TdcStringRef::rep must be at offset 4");
static_assert(std::is_trivially_copyable_v<TdcStringRef>,
			  "TdcStringRef must remain trivially copyable POD");

inline constexpr bool
TdcStringRefIsInline(const TdcStringRef &ref) noexcept
{
	return ref.len > 0 && ref.len <= TdcStringRef::kInlineLength;
}

inline constexpr uint32_t
TdcStringRefHeapBytes(uint32_t len) noexcept
{
	return len > TdcStringRef::kInlineLength ? len : 0u;
}

inline constexpr bool
IsUninitializedTdcStringAgg(const TdcStringRef &ref) noexcept
{
	return ref.len == 0 && ref.rep.ext.heap.tag == TdcStringRef::kUninitializedAggTag;
}

inline const char *
TdcStringRefDataPtr(const TdcStringRef &ref, const char *heap_base) noexcept
{
	if (ref.len == 0)
		return "";
	if (ref.len <= TdcStringRef::kInlineLength)
		return ref.rep.inlined_all;
	if (heap_base == nullptr)
		return nullptr;
	return heap_base + ref.rep.ext.heap.offset;
}

const char *TdcStringRefDataPtr(TdcStringRef &&, const char *) = delete;

inline void
AddTdcStringRefHeapOffset(TdcStringRef &ref, uint32_t delta) noexcept
{
	if (ref.len > TdcStringRef::kInlineLength)
		ref.rep.ext.heap.offset += delta;
}

}  // namespace yaap::core
