#pragma once

/*
 * row_store/prefix_sort.hpp
 *
 * Unified runtime-adaptive PrefixSort kernel for pg_yaap.
 *
 * Encodes sort keys into big-endian unsigned 64-bit prefix words (1, 2, or 3
 * words -> 16B / 24B / 32B SortEntry), enabling cache-local integer
 * comparisons, O(N) presorted/constant-byte detection, in-place MSD radix
 * sorting for fully normalized 8-byte keys, and Bentley-McIlroy 3-way
 * fat-partition introsort for multi-word / tiebreak keys.
 */

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "common/pipeline_types.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "types/temporal_compare.hpp"

namespace pg_yaap {
namespace pipeline {

/* 8-byte row reference compatible with both single-TDC and segmented TDCs. */
struct SortRowRef {
	uint32_t seg_id;      /* 0 for single-segment TupleDataCollection */
	uint32_t row_in_seg;  /* row index within segment or array */
};

static_assert(sizeof(SortRowRef) == 8, "SortRowRef must be 8 bytes");
static_assert(std::is_trivially_copyable_v<SortRowRef>);

template <size_t NWords>
struct PrefixSortEntry {
	static_assert(NWords >= 1 && NWords <= 3, "PrefixSortEntry supports 1, 2, or 3 words");
	uint64_t   words[NWords];
	SortRowRef ref;
};

using SortEntry16 = PrefixSortEntry<1>;
using SortEntry24 = PrefixSortEntry<2>;
using SortEntry32 = PrefixSortEntry<3>;

static_assert(sizeof(SortEntry16) == 16);
static_assert(sizeof(SortEntry24) == 24);
static_assert(sizeof(SortEntry32) == 32);

/* -------------------------------------------------------------------------
 * Order-preserving big-endian byte encoders (ASC order; DESC flips bits).
 * ------------------------------------------------------------------------- */
namespace prefix_detail {

inline void
StoreBE16(uint8_t *dst, uint16_t v) noexcept
{
	dst[0] = static_cast<uint8_t>(v >> 8);
	dst[1] = static_cast<uint8_t>(v);
}

inline void
StoreBE32(uint8_t *dst, uint32_t v) noexcept
{
	dst[0] = static_cast<uint8_t>(v >> 24);
	dst[1] = static_cast<uint8_t>(v >> 16);
	dst[2] = static_cast<uint8_t>(v >> 8);
	dst[3] = static_cast<uint8_t>(v);
}

inline void
StoreBE64(uint8_t *dst, uint64_t v) noexcept
{
	dst[0] = static_cast<uint8_t>(v >> 56);
	dst[1] = static_cast<uint8_t>(v >> 48);
	dst[2] = static_cast<uint8_t>(v >> 40);
	dst[3] = static_cast<uint8_t>(v >> 32);
	dst[4] = static_cast<uint8_t>(v >> 24);
	dst[5] = static_cast<uint8_t>(v >> 16);
	dst[6] = static_cast<uint8_t>(v >> 8);
	dst[7] = static_cast<uint8_t>(v);
}

inline uint64_t
LoadBE64(const uint8_t *src) noexcept
{
	uint64_t v = 0;
	std::memcpy(&v, src, sizeof(v));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
	return __builtin_bswap64(v);
#else
	return v;
#endif
}

inline uint32_t
EncodeFloat32Key(float v) noexcept
{
	uint32_t bits = 0;
	if (::yaap::core::kernels::FloatIsNanBits(v))
	{
		bits = 0x7fc00000U;
	}
	else if (v == 0.0f)
	{
		bits = 0x00000000U;
	}
	else
	{
		std::memcpy(&bits, &v, sizeof(bits));
	}
	return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

inline uint64_t
EncodeFloat64Key(double v) noexcept
{
	uint64_t bits = 0;
	if (::yaap::core::kernels::DoubleIsNanBits(v))
	{
		bits = UINT64_C(0x7ff8000000000000);
	}
	else if (v == 0.0)
	{
		bits = UINT64_C(0);
	}
	else
	{
		std::memcpy(&bits, &v, sizeof(bits));
	}
	return (bits & (UINT64_C(1) << 63)) ? ~bits : (bits ^ (UINT64_C(1) << 63));
}

inline void
EncodeInt128BE(uint8_t *dst, NumericWideInt v) noexcept
{
	const unsigned __int128 u = static_cast<unsigned __int128>(v);
	const uint64_t hi = static_cast<uint64_t>(u >> 64) ^ (UINT64_C(1) << 63);
	const uint64_t lo = static_cast<uint64_t>(u);
	StoreBE64(dst, hi);
	StoreBE64(dst + 8, lo);
}

inline void
EncodeIntervalBE(uint8_t *dst, const char *bytes, uint32_t len) noexcept
{
	const __int128 span = yaap::core::IntervalToSpan128(bytes, len);
	EncodeInt128BE(dst, static_cast<NumericWideInt>(span));
}

inline void
EncodeTimetzBE(uint8_t *dst, const char *bytes, uint32_t len) noexcept
{
	if (bytes == nullptr || len < 12)
	{
		std::memset(dst, 0, 12);
		return;
	}
	int64_t time = 0;
	int32_t zone = 0;
	std::memcpy(&time, bytes, sizeof(time));
	std::memcpy(&zone, bytes + 8, sizeof(zone));
	const int64_t t = time + static_cast<int64_t>(zone) * INT64_C(1000000);
	StoreBE64(dst, static_cast<uint64_t>(t) ^ (UINT64_C(1) << 63));
	StoreBE32(dst + 8, static_cast<uint32_t>(zone) ^ 0x80000000U);
}

inline uint8_t
FixedTypeEncodedBytes(TdcColumnKind kind, uint8_t col_flags) noexcept
{
	switch (kind)
	{
		case TdcColumnKind::UINT8:   return 1;
		case TdcColumnKind::INT16:   return 2;
		case TdcColumnKind::INT32:   return 4;
		case TdcColumnKind::UINT32:  return 4;
		case TdcColumnKind::INT64:   return 8;
		case TdcColumnKind::INT128:  return 16;
		case TdcColumnKind::FLOAT32: return 4;
		case TdcColumnKind::FLOAT64: return 8;
		case TdcColumnKind::STRING_REF:
			if ((col_flags & kTdcColFlagIsInterval) != 0)
				return 16;
			if ((col_flags & kTdcColFlagIsTimetz) != 0)
				return 12;
			return 0; /* variable-length string/bytea */
	}
	return 0;
}

template <size_t NWords>
inline int
ComparePrefixWords(const PrefixSortEntry<NWords> &a, const PrefixSortEntry<NWords> &b) noexcept
{
	if constexpr (NWords == 1)
	{
		return (a.words[0] > b.words[0]) - (a.words[0] < b.words[0]);
	}
	else if constexpr (NWords == 2)
	{
		if (a.words[0] != b.words[0])
			return a.words[0] < b.words[0] ? -1 : 1;
		return (a.words[1] > b.words[1]) - (a.words[1] < b.words[1]);
	}
	else
	{
		if (a.words[0] != b.words[0])
			return a.words[0] < b.words[0] ? -1 : 1;
		if (a.words[1] != b.words[1])
			return a.words[1] < b.words[1] ? -1 : 1;
		return (a.words[2] > b.words[2]) - (a.words[2] < b.words[2]);
	}
}

template <size_t NWords>
inline bool
PrefixLess(const PrefixSortEntry<NWords> &a, const PrefixSortEntry<NWords> &b) noexcept
{
	if constexpr (NWords == 1)
		return a.words[0] < b.words[0];
	else if constexpr (NWords == 2)
		return (a.words[0] != b.words[0]) ? (a.words[0] < b.words[0]) : (a.words[1] < b.words[1]);
	else
	{
		if (a.words[0] != b.words[0]) return a.words[0] < b.words[0];
		if (a.words[1] != b.words[1]) return a.words[1] < b.words[1];
		return a.words[2] < b.words[2];
	}
}

template <size_t NWords>
inline bool
PrefixEqual(const PrefixSortEntry<NWords> &a, const PrefixSortEntry<NWords> &b) noexcept
{
	if constexpr (NWords == 1)
		return a.words[0] == b.words[0];
	else if constexpr (NWords == 2)
		return a.words[0] == b.words[0] && a.words[1] == b.words[1];
	else
		return a.words[0] == b.words[0] && a.words[1] == b.words[1] && a.words[2] == b.words[2];
}

inline void
InvertBytes(uint8_t *buf, uint8_t n) noexcept
{
	for (uint8_t i = 0; i < n; ++i)
		buf[i] = static_cast<uint8_t>(~buf[i]);
}

}  // namespace prefix_detail

/* -------------------------------------------------------------------------
 * Runtime-adaptive PrefixSortPlan (up to 24 prefix bytes = 3 x uint64_t).
 * ------------------------------------------------------------------------- */
struct PrefixSortKeyPlan {
	uint16_t      col_idx = 0;
	uint16_t      src_key_idx = 0;
	TdcColumnKind kind = TdcColumnKind::INT64;
	uint8_t       col_flags = 0;
	uint8_t       prefix_offset = 0;  /* byte offset within [0, 24) */
	uint8_t       value_bytes = 0;    /* number of value bytes encoded */
	Oid           collation_oid = InvalidOid;
	bool          asc = true;
	bool          nulls_first = false;
	bool          has_null = true;
	bool          fully_encoded = false;
	bool          non_c_collation = false;
};

struct PrefixSortPlan {
	static constexpr uint8_t  kMaxPrefixBytes = 24;
	static constexpr uint16_t kMaxEncodedKeys = 24;

	PrefixSortKeyPlan keys[kMaxEncodedKeys];
	uint16_t          n_encoded_keys = 0;
	uint16_t          n_total_keys = 0;
	uint16_t          tiebreak_start_key = 0;
	uint8_t           total_prefix_bytes = 0;
	uint8_t           n_words = 1;            /* 1, 2, or 3 */
	bool              is_fully_normalized = false;

	/*
	 * Build an adaptive prefix plan for (layout, sort_keys[0..n_sort_keys)).
	 * - key_has_null: optional bool[n_sort_keys] from a data prescan; if nullptr,
	 *   conservatively assumes nullable whenever layout->validity_width > 0.
	 * - key_max_str_len: optional uint32_t[n_sort_keys] max byte length for string
	 *   keys (after BPCHAR trim); if nullptr, assumes unbounded.
	 * - key_has_nul_byte: optional bool[n_sort_keys] indicating whether a string
	 *   column contained any 0x00 byte (e.g. BYTEA); if nullptr, assumes true for
	 *   non-collated strings so tiebreak stays safe.
	 * - max_words: cap on prefix words (1 for TopN 8B prefix, 3 for general sort).
	 */
	static PrefixSortPlan Build(const TupleDataLayout *layout,
	                            const SortKeyDesc *sort_keys,
	                            uint16_t n_sort_keys,
	                            const bool *key_has_null = nullptr,
	                            const uint32_t *key_max_str_len = nullptr,
	                            const bool *key_has_nul_byte = nullptr,
	                            uint8_t max_words = 3) noexcept
	{
		PrefixSortPlan plan{};
		plan.n_total_keys = n_sort_keys;
		const uint8_t budget_cap = static_cast<uint8_t>(
			std::min<uint8_t>(3, std::max<uint8_t>(1, max_words)) * 8u);

		uint8_t offset = 0;
		bool all_full = true;
		plan.tiebreak_start_key = n_sort_keys;

		for (uint16_t k = 0; k < n_sort_keys && plan.n_encoded_keys < kMaxEncodedKeys; ++k)
		{
			const SortKeyDesc &sk = sort_keys[k];
			if (layout == nullptr || sk.col_idx >= layout->column_count)
			{
				all_full = false;
				if (plan.tiebreak_start_key == n_sort_keys)
					plan.tiebreak_start_key = k;
				break;
			}
			const TdcColumnDesc &col = layout->columns[sk.col_idx];
			const bool has_null = (key_has_null != nullptr)
				? key_has_null[k]
				: (layout->validity_width > 0);
			const uint8_t null_bytes = has_null ? 1 : 0;

			const bool is_var_str = (col.kind == TdcColumnKind::STRING_REF) &&
				((col.flags & (kTdcColFlagIsInterval | kTdcColFlagIsTimetz)) == 0);
			const bool non_c_coll = is_var_str && OidIsValid(sk.collation_oid);

			if (non_c_coll)
			{
				/* Non-C collation cannot be byte-encoded into raw prefix; stop
				 * prefix packing here and fall back to exact varstr_cmp tiebreak. */
				all_full = false;
				if (plan.tiebreak_start_key == n_sort_keys)
					plan.tiebreak_start_key = k;
				break;
			}

			if (offset + null_bytes >= budget_cap)
			{
				all_full = false;
				if (plan.tiebreak_start_key == n_sort_keys)
					plan.tiebreak_start_key = k;
				break;
			}

			const uint8_t rem = static_cast<uint8_t>(budget_cap - offset - null_bytes);
			PrefixSortKeyPlan kp{};
			kp.col_idx = sk.col_idx;
			kp.src_key_idx = k;
			kp.kind = col.kind;
			kp.col_flags = col.flags;
			kp.collation_oid = sk.collation_oid;
			kp.asc = sk.asc;
			kp.nulls_first = sk.nulls_first;
			kp.has_null = has_null;
			kp.prefix_offset = offset;
			kp.non_c_collation = false;

			if (!is_var_str)
			{
				const uint8_t need = prefix_detail::FixedTypeEncodedBytes(col.kind, col.flags);
				if (need == 0)
				{
					all_full = false;
					if (plan.tiebreak_start_key == n_sort_keys)
						plan.tiebreak_start_key = k;
					break;
				}
				if (need <= rem)
				{
					kp.value_bytes = need;
					kp.fully_encoded = true;
					offset = static_cast<uint8_t>(offset + null_bytes + need);
					plan.keys[plan.n_encoded_keys++] = kp;
				}
				else
				{
					/* Partial fixed-width key (e.g. INT128/Interval/Timetz in remaining bytes):
					 * still order-preserving as a prefix, then tiebreak at this key. */
					kp.value_bytes = rem;
					kp.fully_encoded = false;
					offset = budget_cap;
					plan.keys[plan.n_encoded_keys++] = kp;
					all_full = false;
					if (plan.tiebreak_start_key == n_sort_keys)
						plan.tiebreak_start_key = k;
					break;
				}
			}
			else
			{
				/* Variable-length C/POSIX string or BYTEA. */
				const uint32_t max_len = (key_max_str_len != nullptr)
					? key_max_str_len[k]
					: UINT32_MAX;
				const bool has_nul = (key_has_nul_byte != nullptr)
					? key_has_nul_byte[k]
					: true;

				if (max_len <= rem && !has_nul)
				{
					kp.value_bytes = static_cast<uint8_t>(max_len);
					kp.fully_encoded = true;
					offset = static_cast<uint8_t>(offset + null_bytes + kp.value_bytes);
					plan.keys[plan.n_encoded_keys++] = kp;
				}
				else
				{
					kp.value_bytes = rem;
					kp.fully_encoded = false;
					offset = budget_cap;
					plan.keys[plan.n_encoded_keys++] = kp;
					all_full = false;
					if (plan.tiebreak_start_key == n_sort_keys)
						plan.tiebreak_start_key = k;
					break;
				}
			}
		}

		if (plan.n_encoded_keys < n_sort_keys && all_full)
		{
			/* Could happen if n_sort_keys > kMaxEncodedKeys */
			all_full = false;
			if (plan.tiebreak_start_key == n_sort_keys)
				plan.tiebreak_start_key = plan.n_encoded_keys;
		}

		plan.total_prefix_bytes = offset;
		if (offset <= 8)
			plan.n_words = 1;
		else if (offset <= 16)
			plan.n_words = 2;
		else
			plan.n_words = 3;
		plan.is_fully_normalized = all_full;
		return plan;
	}

	/* Encode a single stored TDC row into `out_words[0..NWords)`. */
	template <size_t NWords>
	inline void EncodeTdcRow(const TupleDataLayout *layout,
	                         const char *heap_base,
	                         const uint8_t *row,
	                         uint64_t out_words[NWords]) const noexcept
	{
		alignas(8) uint8_t buf[NWords * 8];
		std::memset(buf, 0, sizeof(buf));

		for (uint16_t i = 0; i < n_encoded_keys; ++i)
		{
			const PrefixSortKeyPlan &kp = keys[i];
			uint8_t *dst = buf + kp.prefix_offset;
			const bool is_null = kp.has_null && TupleDataLayoutColumnIsNull(layout, row, kp.col_idx);
			if (kp.has_null)
			{
				*dst++ = is_null
					? (kp.nulls_first ? 0x00u : 0x01u)
					: (kp.nulls_first ? 0x01u : 0x00u);
			}
			if (is_null || kp.value_bytes == 0)
				continue;

			const TdcColumnDesc &col = layout->columns[kp.col_idx];
			EncodeRawColumnValue(col.kind, col.flags, row + col.offset, heap_base,
			                     kp.value_bytes, kp.asc, dst);
		}

		for (size_t w = 0; w < NWords; ++w)
			out_words[w] = prefix_detail::LoadBE64(buf + w * 8);
	}

	/* Encode a PipelineChunk row's first 8-byte prefix word (for ExecTopN). */
	inline uint64_t EncodeChunkRowPrefix8(const TupleDataLayout *layout,
	                                      const PipelineChunk &chunk,
	                                      uint16_t row_idx,
	                                      const uint16_t *chunk_slots = nullptr) const noexcept
	{
		alignas(8) uint8_t buf[8] = {0, 0, 0, 0, 0, 0, 0, 0};

		for (uint16_t i = 0; i < n_encoded_keys; ++i)
		{
			const PrefixSortKeyPlan &kp = keys[i];
			if (kp.prefix_offset >= 8)
				break;
			uint8_t *dst = buf + kp.prefix_offset;
			const uint16_t slot = (chunk_slots != nullptr)
				? chunk_slots[kp.col_idx]
				: layout->columns[kp.col_idx].src_col_idx;
			const bool is_null = kp.has_null && chunk.is_null(slot, row_idx);
			if (kp.has_null)
			{
				*dst++ = is_null
					? (kp.nulls_first ? 0x00u : 0x01u)
					: (kp.nulls_first ? 0x01u : 0x00u);
			}
			if (is_null || kp.value_bytes == 0)
				continue;

			const uint8_t avail = static_cast<uint8_t>(
				std::min<uint8_t>(kp.value_bytes, static_cast<uint8_t>(8 - (dst - buf))));
			EncodeChunkColumnValue(kp.kind, kp.col_flags, chunk, slot, row_idx, avail, kp.asc, dst);
		}

		return prefix_detail::LoadBE64(buf);
	}

private:
	static inline void
	EncodeRawColumnValue(TdcColumnKind kind,
	                     uint8_t col_flags,
	                     const uint8_t *col_ptr,
	                     const char *heap_base,
	                     uint8_t value_bytes,
	                     bool asc,
	                     uint8_t *dst) noexcept
	{
		uint8_t tmp[16];
		switch (kind)
		{
			case TdcColumnKind::UINT8:
				dst[0] = *col_ptr;
				break;
			case TdcColumnKind::INT16:
			{
				int16_t v = 0;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE16(tmp, static_cast<uint16_t>(v) ^ 0x8000U);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v = 0;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE32(tmp, static_cast<uint32_t>(v) ^ 0x80000000U);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v = 0;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE32(tmp, v);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v = 0;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE64(tmp, static_cast<uint64_t>(v) ^ (UINT64_C(1) << 63));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = WideIntFromInt64(0);
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::EncodeInt128BE(tmp, v);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v = 0.0f;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE32(tmp, prefix_detail::EncodeFloat32Key(v));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double v = 0.0;
				std::memcpy(&v, col_ptr, sizeof(v));
				prefix_detail::StoreBE64(tmp, prefix_detail::EncodeFloat64Key(v));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				TdcStringRef ref{};
				std::memcpy(&ref, col_ptr, sizeof(ref));
				const char *p = TdcStringRefDataPtr(ref, heap_base);
				uint32_t len = ref.len;
				if ((col_flags & kTdcColFlagIsInterval) != 0)
				{
					prefix_detail::EncodeIntervalBE(tmp, p, len);
					std::memcpy(dst, tmp, value_bytes);
				}
				else if ((col_flags & kTdcColFlagIsTimetz) != 0)
				{
					prefix_detail::EncodeTimetzBE(tmp, p, len);
					std::memcpy(dst, tmp, value_bytes);
				}
				else
				{
					if ((col_flags & kTdcColFlagTrimsTrailingSpaces) != 0 && p != nullptr)
					{
						while (len > 0 && p[len - 1] == ' ')
							--len;
					}
					const uint32_t copy_n = std::min<uint32_t>(len, value_bytes);
					if (copy_n > 0 && p != nullptr)
						std::memcpy(dst, p, copy_n);
					/* Trailing bytes remain 0x00 from buf zero-init. */
				}
				break;
			}
		}
		if (!asc)
			prefix_detail::InvertBytes(dst, value_bytes);
	}

	static inline void
	EncodeChunkColumnValue(TdcColumnKind kind,
	                       uint8_t col_flags,
	                       const PipelineChunk &chunk,
	                       uint16_t slot,
	                       uint16_t row_idx,
	                       uint8_t value_bytes,
	                       bool asc,
	                       uint8_t *dst) noexcept
	{
		uint8_t tmp[16];
		switch (kind)
		{
			case TdcColumnKind::UINT8:
				dst[0] = chunk.get_uint8(slot, row_idx);
				break;
			case TdcColumnKind::INT16:
			{
				const int16_t v = chunk.get_int16(slot, row_idx);
				prefix_detail::StoreBE16(tmp, static_cast<uint16_t>(v) ^ 0x8000U);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT32:
			{
				const int32_t v = chunk.get_int32(slot, row_idx);
				prefix_detail::StoreBE32(tmp, static_cast<uint32_t>(v) ^ 0x80000000U);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::UINT32:
			{
				const uint32_t v = chunk.get_uint32(slot, row_idx);
				prefix_detail::StoreBE32(tmp, v);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT64:
			{
				const int64_t v = chunk.get_int64(slot, row_idx);
				prefix_detail::StoreBE64(tmp, static_cast<uint64_t>(v) ^ (UINT64_C(1) << 63));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt v = chunk.get_int128(slot, row_idx);
				prefix_detail::EncodeInt128BE(tmp, v);
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				const float v = chunk.get_float32(slot, row_idx);
				prefix_detail::StoreBE32(tmp, prefix_detail::EncodeFloat32Key(v));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				const double v = chunk.get_double(slot, row_idx);
				prefix_detail::StoreBE64(tmp, prefix_detail::EncodeFloat64Key(v));
				std::memcpy(dst, tmp, value_bytes);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef ref = chunk.get_string_ref(slot, row_idx);
				const char *p = chunk.get_string_ptr(slot, row_idx);
				uint32_t len = ref.len;
				if ((col_flags & kTdcColFlagIsInterval) != 0)
				{
					prefix_detail::EncodeIntervalBE(tmp, p, len);
					std::memcpy(dst, tmp, value_bytes);
				}
				else if ((col_flags & kTdcColFlagIsTimetz) != 0)
				{
					prefix_detail::EncodeTimetzBE(tmp, p, len);
					std::memcpy(dst, tmp, value_bytes);
				}
				else
				{
					if ((col_flags & kTdcColFlagTrimsTrailingSpaces) != 0 && p != nullptr)
					{
						while (len > 0 && p[len - 1] == ' ')
							--len;
					}
					const uint32_t copy_n = std::min<uint32_t>(len, value_bytes);
					if (copy_n > 0 && p != nullptr)
						std::memcpy(dst, p, copy_n);
				}
				break;
			}
		}
		if (!asc)
			prefix_detail::InvertBytes(dst, value_bytes);
	}
};

/* -------------------------------------------------------------------------
 * PrefixSortKernel:
 *   1. O(N) presorted / reverse-sorted / constant-byte prescan.
 *   2. In-place MSD Radix Sort (American Flag) for 1-word normalized keys.
 *   3. Bentley-McIlroy 3-way Fat-Partition Introsort for multi-word / tiebreak.
 * ------------------------------------------------------------------------- */
class PrefixSortKernel {
public:
	template <size_t NWords, typename TiebreakLess>
	static void Sort(PrefixSortEntry<NWords> *entries,
	                 size_t n,
	                 bool is_fully_normalized,
	                 TiebreakLess &&tiebreak_less)
	{
		if (n <= 1)
			return;

		if (is_fully_normalized)
		{
			auto norm_less = [](const PrefixSortEntry<NWords> &a,
			                    const PrefixSortEntry<NWords> &b) noexcept {
				return prefix_detail::PrefixLess(a, b);
			};

			/* O(N) prescan: detect already-sorted, strictly reverse-sorted, and diff mask. */
			bool sorted = true;
			bool rev_sorted = true;
			uint64_t diff_w0 = 0;
			const uint64_t first_w0 = entries[0].words[0];
			for (size_t i = 1; i < n; ++i)
			{
				diff_w0 |= (entries[i].words[0] ^ first_w0);
				const int c = prefix_detail::ComparePrefixWords(entries[i - 1], entries[i]);
				if (c > 0)
					sorted = false;
				else if (c < 0)
					rev_sorted = false;
			}
			if (sorted)
				return;
			if (rev_sorted)
			{
				std::reverse(entries, entries + n);
				return;
			}

			if constexpr (NWords == 1)
			{
				if (n >= 256 && diff_w0 != 0)
				{
					MsdRadixSort64(entries, n, 56, diff_w0);
					return;
				}
			}

			int depth_limit = 2 * FloorLog2(n);
			IntroSort3Way(entries, n, depth_limit, norm_less);
			return;
		}

		/* Tiebreak path: prefix fast-path + exact fallback when all prefix words match. */
		auto full_less = [&](const PrefixSortEntry<NWords> &a,
		                     const PrefixSortEntry<NWords> &b) {
			const int c = prefix_detail::ComparePrefixWords(a, b);
			if (c != 0)
				return c < 0;
			return tiebreak_less(a.ref, b.ref);
		};

		/* O(N) already-sorted check (common on pre-ordered scans / partitions). */
		bool sorted = true;
		for (size_t i = 1; i < n; ++i)
		{
			if (full_less(entries[i], entries[i - 1]))
			{
				sorted = false;
				break;
			}
		}
		if (sorted)
			return;

		int depth_limit = 2 * FloorLog2(n);
		IntroSort3Way(entries, n, depth_limit, full_less);
	}

private:
	static inline int FloorLog2(size_t n) noexcept
	{
		int l = 0;
		while (n > 1)
		{
			n >>= 1;
			++l;
		}
		return l;
	}

	template <typename Entry, typename LessFn>
	static void InsertionSort(Entry *a, size_t n, LessFn &less)
	{
		for (size_t i = 1; i < n; ++i)
		{
			Entry key = a[i];
			size_t j = i;
			while (j > 0 && less(key, a[j - 1]))
			{
				a[j] = a[j - 1];
				--j;
			}
			a[j] = key;
		}
	}

	/* In-place 8-bit MSD Radix Sort (American Flag Sort) for SortEntry16. */
	static void MsdRadixSort64(SortEntry16 *a, size_t n, int shift, uint64_t diff_mask) noexcept
	{
		while (shift >= 0 && ((diff_mask >> shift) & 0xFFu) == 0)
			shift -= 8;
		if (shift < 0)
			return;

		if (n <= 48)
		{
			auto less = [](const SortEntry16 &x, const SortEntry16 &y) noexcept {
				return x.words[0] < y.words[0];
			};
			InsertionSort(a, n, less);
			return;
		}

		size_t counts[256];
		std::memset(counts, 0, sizeof(counts));
		for (size_t i = 0; i < n; ++i)
			++counts[(a[i].words[0] >> shift) & 0xFFu];

		size_t starts[256];
		size_t next[256];
		size_t total = 0;
		for (size_t b = 0; b < 256; ++b)
		{
			starts[b] = total;
			next[b] = total;
			total += counts[b];
		}

		/* In-place cycle-leader permutation (zero extra allocation). */
		for (size_t b = 0; b < 256; ++b)
		{
			const size_t bucket_end = starts[b] + counts[b];
			while (next[b] < bucket_end)
			{
				size_t cur = next[b];
				SortEntry16 val = a[cur];
				size_t target_b = (val.words[0] >> shift) & 0xFFu;
				if (target_b == b)
				{
					++next[b];
					continue;
				}
				do
				{
					const size_t dst = next[target_b]++;
					std::swap(val, a[dst]);
					target_b = (val.words[0] >> shift) & 0xFFu;
				} while (target_b != b);
				a[cur] = val;
				++next[b];
			}
		}

		if (shift == 0)
			return;

		const int next_shift = shift - 8;
		const uint64_t rem_mask = diff_mask & ((UINT64_C(1) << shift) - 1u);
		if (rem_mask == 0)
			return;

		for (size_t b = 0; b < 256; ++b)
		{
			if (counts[b] > 1)
				MsdRadixSort64(a + starts[b], counts[b], next_shift, rem_mask);
		}
	}

	/* Bentley-McIlroy 3-way Fat-Partition Introsort (handles heavy duplicates in O(N)). */
	template <typename Entry, typename LessFn>
	static void IntroSort3Way(Entry *a, size_t n, int depth_limit, LessFn &less)
	{
		while (n > 24)
		{
			if (depth_limit == 0)
			{
				std::make_heap(a, a + n, less);
				std::sort_heap(a, a + n, less);
				return;
			}
			--depth_limit;

			/* Median-of-3 pivot selection placed at a[0]. */
			const size_t mid = n >> 1;
			if (less(a[mid], a[0]))
				std::swap(a[mid], a[0]);
			if (less(a[n - 1], a[0]))
				std::swap(a[n - 1], a[0]);
			if (less(a[n - 1], a[mid]))
				std::swap(a[n - 1], a[mid]);
			std::swap(a[0], a[mid]);
			const Entry pivot = a[0];

			/* Dutch National Flag 3-way partition:
			 * [0..lt) < pivot, [lt..i) == pivot, (gt..n-1] > pivot. */
			size_t lt = 0;
			size_t i = 1;
			size_t gt = n - 1;
			while (i <= gt)
			{
				if (less(a[i], pivot))
				{
					std::swap(a[lt], a[i]);
					++lt;
					++i;
				}
				else if (less(pivot, a[i]))
				{
					std::swap(a[i], a[gt]);
					--gt;
				}
				else
				{
					++i;
				}
			}

			/* Recurse on smaller partition, tail-loop on larger partition (O(log N) stack). */
			const size_t left_len = lt;
			const size_t right_start = gt + 1;
			const size_t right_len = n - right_start;

			if (left_len < right_len)
			{
				if (left_len > 1)
					IntroSort3Way(a, left_len, depth_limit, less);
				a += right_start;
				n = right_len;
			}
			else
			{
				if (right_len > 1)
					IntroSort3Way(a + right_start, right_len, depth_limit, less);
				n = left_len;
			}
		}

		if (n > 1)
			InsertionSort(a, n, less);
	}
};

/* -------------------------------------------------------------------------
 * PrefixLoserTree<MaxK>:
 *   Cache-resident tournament loser tree for K-way merging (K <= MaxK).
 *   Stores the 8-byte normalized prefix word inline per run so ~95%+ of
 *   comparisons resolve in registers without touching TDC rows.
 *   Deterministic tie-breaker: smaller run index wins.
 * ------------------------------------------------------------------------- */
template <uint32_t MaxK = 32>
class PrefixLoserTree {
	static_assert(MaxK >= 2 && (MaxK & (MaxK - 1)) == 0,
	              "PrefixLoserTree MaxK must be a power of 2 >= 2");
public:
	void Init(uint32_t num_runs, bool is_fully_normalized_8b) noexcept
	{
		assert(num_runs <= MaxK);
		num_runs_ = std::min<uint32_t>(num_runs, MaxK);
		is_fully_normalized_8b_ = is_fully_normalized_8b;
		uint32_t p = 1;
		while (p < num_runs && p < MaxK)
			p <<= 1;
		leaf_count_ = p;
		for (uint32_t i = 0; i < leaf_count_; ++i)
		{
			prefix_[i] = 0;
			exhausted_[i] = true;
			tree_[i] = i;
		}
	}

	inline void SetLeaf(uint32_t run, uint64_t prefix_w0, bool exhausted) noexcept
	{
		prefix_[run] = prefix_w0;
		exhausted_[run] = exhausted;
	}

	template <typename ExactCmp>
	void Build(ExactCmp &&exact_cmp)
	{
		if (num_runs_ == 0 || leaf_count_ == 1)
		{
			tree_[0] = 0;
			return;
		}
		uint32_t win[MaxK];
		const uint32_t half = leaf_count_ >> 1;
		for (uint32_t j = 0; j < half; ++j)
		{
			const uint32_t a = j << 1;
			const uint32_t b = a + 1;
			const uint32_t node = half + j;
			if (Wins(a, b, exact_cmp))
			{
				win[node] = a;
				tree_[node] = b;
			}
			else
			{
				win[node] = b;
				tree_[node] = a;
			}
		}
		for (uint32_t node = half - 1; node >= 1; --node)
		{
			const uint32_t a = win[node << 1];
			const uint32_t b = win[(node << 1) + 1];
			if (Wins(a, b, exact_cmp))
			{
				win[node] = a;
				tree_[node] = b;
			}
			else
			{
				win[node] = b;
				tree_[node] = a;
			}
		}
		tree_[0] = win[1];
	}

	inline bool IsExhausted() const noexcept
	{
		return num_runs_ == 0 || exhausted_[tree_[0]];
	}

	inline uint32_t Winner() const noexcept
	{
		return tree_[0];
	}

	template <typename ExactCmp>
	inline void Replay(uint32_t run, ExactCmp &&exact_cmp)
	{
		if (leaf_count_ <= 1)
		{
			tree_[0] = 0;
			return;
		}
		uint32_t winner = run;
		for (uint32_t p = (leaf_count_ + run) >> 1; p >= 1; p >>= 1)
		{
			const uint32_t challenger = tree_[p];
			if (!Wins(winner, challenger, exact_cmp))
				std::swap(winner, tree_[p]);
		}
		tree_[0] = winner;
	}

private:
	template <typename ExactCmp>
	inline bool Wins(uint32_t a, uint32_t b, ExactCmp &exact_cmp) const
	{
		const bool ea = exhausted_[a];
		const bool eb = exhausted_[b];
		if (ea != eb)
			return !ea;
		if (ea)
			return a < b;
		if (prefix_[a] != prefix_[b])
			return prefix_[a] < prefix_[b];
		if (!is_fully_normalized_8b_)
		{
			const int c = exact_cmp(a, b);
			if (c != 0)
				return c < 0;
		}
		return a < b;
	}

	uint32_t num_runs_ = 0;
	uint32_t leaf_count_ = 1;
	bool     is_fully_normalized_8b_ = false;
	uint32_t tree_[MaxK]{};
	uint64_t prefix_[MaxK]{};
	bool     exhausted_[MaxK]{};
};

/*
 * Exact deterministic K-way Binary Search Rank Split (for parallel Merge Path).
 *
 * Given K sorted runs of lengths `lengths[0..K)` (sum = N) and a target global
 * rank `target_rank` in [0, N], computes exact cut positions `out_cuts[0..K)`
 * such that:
 *   1. sum(out_cuts[0..K)) == target_rank
 *   2. Under the strict total order (cmp(ra, ia, rb, ib), ra < rb), every
 *      element in run[r][0..out_cuts[r]) is strictly less than every element
 *      in run[s][out_cuts[s]..lengths[s]).
 */
template <uint32_t MaxK = 32, typename RowCmp>
inline void
ComputeKWayRankSplit(uint32_t k,
                     const uint64_t *lengths,
                     uint64_t target_rank,
                     uint64_t *out_cuts,
                     RowCmp &&cmp)
{
	assert(k <= MaxK);
	k = std::min<uint32_t>(k, MaxK);
	uint64_t total = 0;
	for (uint32_t r = 0; r < k; ++r)
		total += lengths[r];

	if (target_rank == 0)
	{
		for (uint32_t r = 0; r < k; ++r)
			out_cuts[r] = 0;
		return;
	}
	if (target_rank >= total)
	{
		for (uint32_t r = 0; r < k; ++r)
			out_cuts[r] = lengths[r];
		return;
	}

	uint64_t lo[MaxK];
	uint64_t hi[MaxK];
	uint64_t cnt[MaxK];
	for (uint32_t r = 0; r < k; ++r)
	{
		lo[r] = 0;
		hi[r] = lengths[r];
	}

	for (;;)
	{
		uint32_t pivot_run = 0;
		uint64_t max_span = 0;
		for (uint32_t r = 0; r < k; ++r)
		{
			const uint64_t span = hi[r] - lo[r];
			if (span > max_span)
			{
				max_span = span;
				pivot_run = r;
			}
		}
		if (max_span == 0)
		{
			for (uint32_t r = 0; r < k; ++r)
				out_cuts[r] = lo[r];
			return;
		}

		const uint64_t mid = lo[pivot_run] + (max_span >> 1);
		uint64_t total_less = 0;

		for (uint32_t r = 0; r < k; ++r)
		{
			if (r == pivot_run)
			{
				cnt[r] = mid;
			}
			else
			{
				uint64_t l = lo[r];
				uint64_t h = hi[r];
				while (l < h)
				{
					const uint64_t m = l + ((h - l) >> 1);
					const int c = cmp(r, m, pivot_run, mid);
					const bool less = (c != 0) ? (c < 0) : (r < pivot_run);
					if (less)
						l = m + 1;
					else
						h = m;
				}
				cnt[r] = l;
			}
			total_less += cnt[r];
		}

		if (total_less == target_rank)
		{
			for (uint32_t r = 0; r < k; ++r)
				out_cuts[r] = cnt[r];
			return;
		}
		else if (total_less < target_rank)
		{
			for (uint32_t r = 0; r < k; ++r)
				lo[r] = (r == pivot_run) ? (mid + 1) : cnt[r];
		}
		else
		{
			for (uint32_t r = 0; r < k; ++r)
				hi[r] = (r == pivot_run) ? mid : cnt[r];
		}
	}
}

/* -------------------------------------------------------------------------
 * PG-integrated exact row comparison & high-level sort helpers
 * (implemented in prefix_sort.cpp; linked into pg_yaap.dylib).
 * ------------------------------------------------------------------------- */
int CompareSortStringsPg(const char *lhs_ptr,
                         uint32_t lhs_len,
                         const char *rhs_ptr,
                         uint32_t rhs_len,
                         uint8_t col_flags,
                         Oid collation_oid);

int CompareTdcRowsExact(const TupleDataLayout *layout,
                        const SortKeyDesc *sort_keys,
                        uint16_t n_sort_keys,
                        uint16_t start_key,
                        const TupleDataCollection *lhs_tdc,
                        const uint8_t *lhs_row,
                        const TupleDataCollection *rhs_tdc,
                        const uint8_t *rhs_row);

int CompareChunkRowToTdcRowExact(const TupleDataLayout *layout,
                                 const SortKeyDesc *sort_keys,
                                 uint16_t n_sort_keys,
                                 uint16_t start_key,
                                 const PipelineChunk &chunk,
                                 uint16_t row_idx,
                                 const TupleDataCollection *stored_tdc,
                                 const uint8_t *stored_row,
                                 const uint16_t *chunk_slots = nullptr);

/* Sort `indices[0..count)` referencing rows in `tdc` using adaptive PrefixSort. */
void PrefixSortTdcIndices(const TupleDataLayout *layout,
                          const SortKeyDesc *sort_keys,
                          uint16_t n_sort_keys,
                          const TupleDataCollection *tdc,
                          uint32_t *indices,
                          uint32_t count);

/* Sort a raw row-buffer (used by ExecWindow::PruneLocalTopKBuffer) via PrefixSort. */
void PrefixSortRawRowIndices(const TupleDataLayout *layout,
                             const SortKeyDesc *sort_keys,
                             uint16_t n_sort_keys,
                             const uint8_t *rows_base,
                             const char *heap_base,
                             uint32_t *indices,
                             uint32_t count);

/* Descriptor for a generic row array (used by ExecWindow partition sort). */
struct PrefixSortRowSlice {
	const TupleDataCollection *tdc;
	const uint8_t             *row;
	uint32_t                   seq;
};

void PrefixSortRowSlices(const TupleDataLayout *layout,
                         const SortKeyDesc *sort_keys,
                         uint16_t n_sort_keys,
                         PrefixSortRowSlice *rows,
                         size_t count);

}  // namespace pipeline
}  // namespace pg_yaap
