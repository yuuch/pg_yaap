/*
 * pipeline/tuple_data_ops.cpp
 *
 * Stateless row<->chunk codec + hash/match/agg-update primitives. Spec:
 * .sisyphus/plans/3g2-tuple-data-collection-design.md §3.2, §4, §10 step 2.
 *
 * Layout invariant note: TupleDataLayout advances row offsets by each
 * column's aligned physical width. Scatter writes the exact physical value at
 * `col.offset` (including 16-byte VecStringRef values). HashGroup / MatchGroup
 * use typed comparison for STRING_REF and width-bound byte comparison for
 * fixed-width values.
 * This is critical for Q1 group-by (returnflag,linestatus) being two int32
 * cols: hashing the slot would still be deterministic, but matching
 * against a freshly-zeroed dst row would falsely accept any 4-byte int32
 * value — so we keep both consistently width-bound.
 */

#include "tuple_data_ops.hpp"
#include "tuple_data_layout.hpp"
#include "parallel/pipeline/types.hpp"
#include "core/data_chunk.hpp"

extern "C" {
#include "postgres.h"
#include "catalog/pg_collation_d.h"
#include "utils/elog.h"
#include "utils/varlena.h"
}

#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pg_yaap {
namespace pipeline {

namespace {

constexpr int64_t kAvgNumericScaleFactor = 1000000000000LL;

static constexpr uint16_t AGG_DELTA_HASH_SLOTS = PIPELINE_DEFAULT_CHUNK_SIZE * 2;
static constexpr uint16_t AGG_DELTA_EMPTY_SLOT = UINT16_MAX;

static inline uint64_t
Mix64(uint64_t v)
{
	v ^= v >> 30;
	v *= UINT64CONST(0xbf58476d1ce4e5b9);
	v ^= v >> 27;
	v *= UINT64CONST(0x94d049bb133111eb);
	v ^= v >> 31;
	return v;
}

static inline uint64_t
HashStart()
{
	return UINT64CONST(0x9ae16a3b2f90404f);
}

static inline uint64_t
HashCombine(uint64_t hash, uint64_t value, uint16_t column_index)
{
	const uint64_t lane = value +
		(UINT64CONST(0x9e3779b97f4a7c15) * static_cast<uint64_t>(column_index + 1));
	return Mix64(hash ^ Mix64(lane));
}

static inline uint64_t
HashStringBytes(const VecStringRef &ref, const char *ptr)
{
	const uint64_t len_tag = static_cast<uint64_t>(ref.len) * UINT64CONST(0x9e3779b97f4a7c15);
	if (ref.len == 0)
		return Mix64(0);
	if (ref.len <= 8)
	{
		uint64_t w = 0;
		if (ref.offset == kVecStringInlineOffset)
			w = ref.prefix;
		else
			std::memcpy(&w, ptr, ref.len);
		return Mix64(w ^ len_tag);
	}
	uint64_t h = HashStart() ^ len_tag;
	uint32_t pos = 0;
	while (pos + 8 <= ref.len)
	{
		uint64_t w;
		std::memcpy(&w, ptr + pos, sizeof(w));
		h = (h ^ w) * UINT64CONST(0xbf58476d1ce4e5b9);
		h ^= h >> 29;
		pos += 8;
	}
	if (pos < ref.len)
	{
		uint64_t tail = 0;
		std::memcpy(&tail, ptr + pos, ref.len - pos);
		h = (h ^ tail) * UINT64CONST(0xbf58476d1ce4e5b9);
		h ^= h >> 29;
	}
	return Mix64(h);
}

static inline void
AddInt64At(uint8_t *row_ptr, uint16_t offset, int64_t add)
{
	int64_t acc;
	std::memcpy(&acc, row_ptr + offset, sizeof(acc));
	acc += add;
	std::memcpy(row_ptr + offset, &acc, sizeof(acc));
}

static inline int64_t
ReadInt64At(const uint8_t *row_ptr, uint16_t offset)
{
	int64_t value;
	std::memcpy(&value, row_ptr + offset, sizeof(value));
	return value;
}

static inline void
AddWide128At(uint8_t *row_ptr, uint16_t offset, NumericWideInt add)
{
	NumericWideInt acc;
	std::memcpy(&acc, row_ptr + offset, sizeof(acc));
	acc += add;
	std::memcpy(row_ptr + offset, &acc, sizeof(acc));
}

static inline NumericWideInt
ReadWide128At(const uint8_t *row_ptr, uint16_t offset)
{
	NumericWideInt value;
	std::memcpy(&value, row_ptr + offset, sizeof(value));
	return value;
}

static inline uint64_t
HashWideIntValue(NumericWideInt value)
{
	if (WideIntFitsInt64(value))
		return static_cast<uint64_t>(static_cast<int64_t>(WideIntLow64(value)));
	return Mix64(WideIntLow64(value) ^ Mix64(static_cast<uint64_t>(WideIntHigh64(value))));
}

static inline bool
TdcLayoutNeedsDirectAggUpdate(const TupleDataLayout *layout)
{
	if (TdcLayoutHasStringAgg(layout))
		return true;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (layout->aggregates[a].kind == TdcAggKind::STDDEV_SAMP)
			return true;
	}
	return false;
}

static inline void
UpdateStddevSampAgg(uint8_t *row_ptr, uint16_t offset, double x)
{
	int64_t count = 0;
	double mean = 0.0;
	double m2 = 0.0;
	std::memcpy(&count, row_ptr + offset, sizeof(count));
	std::memcpy(&mean, row_ptr + offset + 8, sizeof(mean));
	std::memcpy(&m2, row_ptr + offset + 16, sizeof(m2));
	count += 1;
	const double delta = x - mean;
	mean += delta / static_cast<double>(count);
	const double delta2 = x - mean;
	m2 += delta * delta2;
	std::memcpy(row_ptr + offset, &count, sizeof(count));
	std::memcpy(row_ptr + offset + 8, &mean, sizeof(mean));
	std::memcpy(row_ptr + offset + 16, &m2, sizeof(m2));
}

static inline void
CombineStddevSampAgg(uint8_t *dst_row, const uint8_t *src_row, uint16_t offset)
{
	int64_t n_b = 0;
	double mean_b = 0.0;
	double m2_b = 0.0;
	std::memcpy(&n_b, src_row + offset, sizeof(n_b));
	if (n_b == 0)
		return;
	std::memcpy(&mean_b, src_row + offset + 8, sizeof(mean_b));
	std::memcpy(&m2_b, src_row + offset + 16, sizeof(m2_b));

	int64_t n_a = 0;
	double mean_a = 0.0;
	double m2_a = 0.0;
	std::memcpy(&n_a, dst_row + offset, sizeof(n_a));
	if (n_a == 0)
	{
		std::memcpy(dst_row + offset, &n_b, sizeof(n_b));
		std::memcpy(dst_row + offset + 8, &mean_b, sizeof(mean_b));
		std::memcpy(dst_row + offset + 16, &m2_b, sizeof(m2_b));
		return;
	}
	std::memcpy(&mean_a, dst_row + offset + 8, sizeof(mean_a));
	std::memcpy(&m2_a, dst_row + offset + 16, sizeof(m2_a));

	const int64_t n = n_a + n_b;
	const double delta = mean_b - mean_a;
	const double mean = mean_a + delta * (static_cast<double>(n_b) / static_cast<double>(n));
	const double m2 = m2_a + m2_b + delta * delta * (static_cast<double>(n_a) * static_cast<double>(n_b) / static_cast<double>(n));
	std::memcpy(dst_row + offset, &n, sizeof(n));
	std::memcpy(dst_row + offset + 8, &mean, sizeof(mean));
	std::memcpy(dst_row + offset + 16, &m2, sizeof(m2));
}

static inline bool
LayoutHasStringColumns(const TupleDataLayout *layout)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return true;
	}
	return false;
}

static inline uint16_t
LayoutGroupRegionWidth(const TupleDataLayout *layout)
{
	uint16_t width = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		width = std::max<uint16_t>(width, col.offset + col.width);
	}
	return width;
}

#if defined(__aarch64__)
static inline uint8_t
NeonLaneMaskEqU32(uint32x4_t cmp)
{
	uint8_t mask = 0;
	if (vgetq_lane_u32(cmp, 0) == UINT32_MAX)
		mask |= 1u << 0;
	if (vgetq_lane_u32(cmp, 1) == UINT32_MAX)
		mask |= 1u << 1;
	if (vgetq_lane_u32(cmp, 2) == UINT32_MAX)
		mask |= 1u << 2;
	if (vgetq_lane_u32(cmp, 3) == UINT32_MAX)
		mask |= 1u << 3;
	return mask;
}

static inline uint8_t
NeonLaneMaskEqU64(uint64x2_t cmp)
{
	uint8_t mask = 0;
	if (vgetq_lane_u64(cmp, 0) == UINT64_MAX)
		mask |= 1u << 0;
	if (vgetq_lane_u64(cmp, 1) == UINT64_MAX)
		mask |= 1u << 1;
	return mask;
}
#endif

static constexpr uint16_t kAggDeltaMaxAggs = 32;

struct AggDelta
{
	uint8_t *row_ptr = nullptr;
	int64_t values[kAggDeltaMaxAggs];
	int64_t counts[kAggDeltaMaxAggs];
};

static inline int
CompareStringAggBytes(const char *a, uint32_t alen, const char *b, uint32_t blen)
{
	const char *sa = a != nullptr ? a : "";
	const char *sb = b != nullptr ? b : "";
	return varstr_cmp(const_cast<char *>(sa), static_cast<int>(alen),
					  const_cast<char *>(sb), static_cast<int>(blen),
					  DEFAULT_COLLATION_OID);
}

static inline bool
IsUninitializedStringAgg(const VecStringRef &ref)
{
	return ref.len == 0 && ref.offset == kTdcMinMaxStringEmptyOffset;
}

static inline void
UpdateStringMinMaxAgg(TupleDataCollection *tdc,
                      uint8_t *row_ptr,
                      uint16_t agg_offset,
                      const char *cand_ptr,
                      uint32_t cand_len,
                      bool is_max)
{
	VecStringRef cur{};
	std::memcpy(&cur, row_ptr + agg_offset, sizeof(cur));
	bool take = IsUninitializedStringAgg(cur);
	if (!take)
	{
		const char *cur_ptr = VecStringRefDataPtr(
			cur,
			tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
		if (cur.len != 0 && cur_ptr == nullptr)
			elog(ERROR, "pg_yaap: MIN/MAX STRING_REF update missing heap backing");
		const int cmp = CompareStringAggBytes(cand_ptr, cand_len, cur_ptr, cur.len);
		take = is_max ? (cmp > 0) : (cmp < 0);
	}
	if (!take)
		return;
	VecStringRef stored{};
	if (cand_len == 0)
	{
		stored = VecStringRef{0, 0, 0};
	}
	else if (cand_len <= 8)
	{
		stored = VecStringRef{cand_len, kVecStringInlineOffset, 0};
		std::memcpy(&stored.prefix, cand_ptr, cand_len);
	}
	else
	{
		if (tdc == nullptr || !TupleDataCollectionStoreStringBytes(tdc, cand_ptr, cand_len, &stored))
			elog(ERROR, "pg_yaap: MIN/MAX STRING_REF update ran out of TDC heap (len=%u)", cand_len);
	}
	std::memcpy(row_ptr + agg_offset, &stored, sizeof(stored));
}

static inline void
InitAggDelta(AggDelta &delta, uint8_t *row_ptr, uint16_t aggregate_count)
{
	delta.row_ptr = row_ptr;
	std::fill_n(delta.values, aggregate_count, int64_t{0});
	std::fill_n(delta.counts, aggregate_count, int64_t{0});
}

static inline void
AccumulateAggDelta(const TupleDataLayout *layout,
                   AggDelta &delta,
                   const PipelineChunk &chunk,
                   uint16_t row_idx)
{
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
					break;
				delta.values[a] += chunk.get_int64(agg.src_col_idx, row_idx);
				delta.counts[a] += 1;
				break;
			case TdcAggKind::SUM_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
					break;
				if (chunk.has_wide128(agg.src_col_idx))
				{
					AddWide128At(delta.row_ptr, agg.offset, chunk.get_wide128(agg.src_col_idx, row_idx));
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = chunk.get_int64(agg.src_col_idx, row_idx);
				int64_t next = 0;
				if (__builtin_add_overflow(delta.values[a], val, &next))
				{
					AddWide128At(delta.row_ptr, agg.offset, WideIntFromInt64(delta.values[a]));
					delta.values[a] = val;
				}
				else
					delta.values[a] = next;
				delta.counts[a] += 1;
				break;
			}
			case TdcAggKind::COUNT_STAR:
				delta.values[a] += 1;
				break;
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] == 0)
					delta.values[a] += 1;
				break;
			case TdcAggKind::AVG_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
					break;
				if (chunk.has_wide128(agg.src_col_idx))
				{
					AddWide128At(delta.row_ptr, agg.offset, chunk.get_wide128(agg.src_col_idx, row_idx));
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = chunk.get_int64(agg.src_col_idx, row_idx);
				int64_t next = 0;
				if (__builtin_add_overflow(delta.values[a], val, &next))
				{
					AddWide128At(delta.row_ptr, agg.offset, WideIntFromInt64(delta.values[a]));
					delta.values[a] = val;
				}
				else
					delta.values[a] = next;
				delta.counts[a] += 1;
				break;
			}
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
					break;
				const int64_t value = chunk.get_int64(agg.src_col_idx, row_idx);
				if (delta.counts[a] == 0 || value < delta.values[a])
					delta.values[a] = value;
				delta.counts[a] = 1;
				break;
			}
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
					break;
				const int64_t value = chunk.get_int64(agg.src_col_idx, row_idx);
				if (delta.counts[a] == 0 || value > delta.values[a])
					delta.values[a] = value;
				delta.counts[a] = 1;
				break;
			}
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
				break;
		}
	}
}

static inline void
ApplyAggDelta(const TupleDataLayout *layout, const AggDelta &delta)
{
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
				if (delta.counts[a] != 0)
				{
					AddInt64At(delta.row_ptr, agg.offset, delta.values[a]);
					AddInt64At(delta.row_ptr, agg.offset + 8, delta.counts[a]);
				}
				break;
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
				AddInt64At(delta.row_ptr, agg.offset, delta.values[a]);
				break;
			case TdcAggKind::SUM_NUMERIC:
				if (delta.counts[a] != 0)
				{
					AddWide128At(delta.row_ptr, agg.offset, WideIntFromInt64(delta.values[a]));
					AddInt64At(delta.row_ptr, agg.offset + 16, delta.counts[a]);
				}
				break;
			case TdcAggKind::AVG_NUMERIC:
				if (delta.counts[a] != 0)
				{
					AddWide128At(delta.row_ptr, agg.offset, WideIntFromInt64(delta.values[a]));
					AddInt64At(delta.row_ptr, agg.offset + 16, delta.counts[a]);
				}
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
				if (delta.counts[a] != 0)
				{
					int64_t current = ReadInt64At(delta.row_ptr, agg.offset);
					if (current == INT64_MAX || delta.values[a] < current)
						std::memcpy(delta.row_ptr + agg.offset, &delta.values[a], sizeof(int64_t));
				}
				break;
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
				if (delta.counts[a] != 0)
				{
					int64_t current = ReadInt64At(delta.row_ptr, agg.offset);
					if (current == INT64_MIN || delta.values[a] > current)
						std::memcpy(delta.row_ptr + agg.offset, &delta.values[a], sizeof(int64_t));
				}
				break;
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
				break;
		}
	}
}

static void
UpdateAggregatesBatchGroupedGeneric(const TupleDataLayout *layout,
                                    uint8_t **row_ptrs,
                                    const PipelineChunk &chunk,
                                    const uint16_t *row_indices,
                                    uint16_t count)
{
	AggDelta deltas[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t delta_slots[AGG_DELTA_HASH_SLOTS];
	uint16_t delta_count = 0;
	std::fill_n(delta_slots, AGG_DELTA_HASH_SLOTS, AGG_DELTA_EMPTY_SLOT);

	for (uint16_t i = 0; i < count; ++i)
	{
		Assert(row_ptrs[i] != nullptr);
		Assert(row_indices[i] < chunk.count);
		const uintptr_t row_key = reinterpret_cast<uintptr_t>(row_ptrs[i]) >> 3;
		uint16_t delta_idx = AGG_DELTA_EMPTY_SLOT;
		uint16_t slot = static_cast<uint16_t>(row_key & (AGG_DELTA_HASH_SLOTS - 1));
		for (;;)
		{
			const uint16_t existing = delta_slots[slot];
			if (existing == AGG_DELTA_EMPTY_SLOT)
			{
				delta_idx = delta_count;
				InitAggDelta(deltas[delta_idx], row_ptrs[i], layout->aggregate_count);
				delta_slots[slot] = delta_idx;
				++delta_count;
				break;
			}
			if (deltas[existing].row_ptr == row_ptrs[i])
			{
				delta_idx = existing;
				break;
			}
			slot = static_cast<uint16_t>((slot + 1) & (AGG_DELTA_HASH_SLOTS - 1));
		}
		AccumulateAggDelta(layout, deltas[delta_idx], chunk, row_indices[i]);
	}

	for (uint16_t i = 0; i < delta_count; ++i)
		ApplyAggDelta(layout, deltas[i]);
}

static void
UpdateAggregatesGatherGroupedGeneric(const TupleDataLayout *layout,
                                     uint8_t *tdc_base,
                                     uint32_t row_width,
                                     const uint32_t *canonical_row_indices,
                                     const PipelineChunk &chunk,
                                     const uint16_t *row_indices,
                                     uint16_t count)
{
	AggDelta deltas[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint32_t delta_row_indices[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t delta_slots[AGG_DELTA_HASH_SLOTS];
	uint16_t delta_count = 0;
	std::fill_n(delta_slots, AGG_DELTA_HASH_SLOTS, AGG_DELTA_EMPTY_SLOT);

	for (uint16_t i = 0; i < count; ++i)
	{
		Assert(row_indices[i] < chunk.count);
		const uint32_t canonical_idx = canonical_row_indices[i];
		uint16_t delta_idx = AGG_DELTA_EMPTY_SLOT;
		uint16_t slot = static_cast<uint16_t>(canonical_idx & (AGG_DELTA_HASH_SLOTS - 1));
		for (;;)
		{
			const uint16_t existing = delta_slots[slot];
			if (existing == AGG_DELTA_EMPTY_SLOT)
			{
				delta_idx = delta_count;
				delta_row_indices[delta_idx] = canonical_idx;
				InitAggDelta(deltas[delta_idx],
				             tdc_base + static_cast<size_t>(canonical_idx) * row_width,
				             layout->aggregate_count);
				delta_slots[slot] = delta_idx;
				++delta_count;
				break;
			}
			if (delta_row_indices[existing] == canonical_idx)
			{
				delta_idx = existing;
				break;
			}
			slot = static_cast<uint16_t>((slot + 1) & (AGG_DELTA_HASH_SLOTS - 1));
		}
		AccumulateAggDelta(layout, deltas[delta_idx], chunk, row_indices[i]);
	}

	for (uint16_t i = 0; i < delta_count; ++i)
		ApplyAggDelta(layout, deltas[i]);
}

}  /* namespace */

static inline void
ScatterGroupColumns(const TupleDataLayout *layout,
                    TupleDataCollection *tdc,
                    uint8_t *row_ptr,
                    const PipelineChunk &chunk,
                    uint16_t row_idx)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && chunk.is_null(static_cast<uint8_t>(col.src_col_idx), row_idx))
		{
			std::memset(row_ptr + col.offset, 0, col.width);
			continue;
		}

			switch (col.kind)
			{
				case TdcColumnKind::INT32:
			{
				int32_t v = chunk.get_int32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v = unlikely(chunk.has_wide128(col.src_col_idx))
					? WideIntToInt64Checked(chunk.get_wide128(col.src_col_idx, row_idx),
						"int64 row store scatter")
					: chunk.get_int64(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = chunk.get_wide128(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
				case TdcColumnKind::DOUBLE:
				{
					double v = chunk.get_double(col.src_col_idx, row_idx);
					std::memcpy(row_ptr + col.offset, &v, sizeof(v));
					break;
				}
				case TdcColumnKind::STRING_REF:
				{
					const VecStringRef src = chunk.get_string_ref(col.src_col_idx, row_idx);
					const char *ptr = chunk.get_string_ptr(col.src_col_idx, row_idx);
					VecStringRef dst;
					if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
						!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
						elog(ERROR,
							"pg_yaap: STRING_REF row-store scatter failed (slot=%u row=%u len=%u offset=%u inline=%d arena=%zu heap_used=%u heap_capacity=%u)",
							static_cast<unsigned>(col.src_col_idx),
							static_cast<unsigned>(row_idx),
							src.len,
							src.offset,
							VecStringRefIsInline(src) ? 1 : 0,
							chunk.string_arena.size(),
							tdc != nullptr ? pg_atomic_read_u32(&tdc->heap_used) : 0,
							tdc != nullptr ? tdc->heap_capacity : 0);
					std::memcpy(row_ptr + col.offset, &dst, sizeof(dst));
					break;
				}
			}
	}
	if (layout->validity_width > 0)
	{
		auto *bitmap = row_ptr + TupleDataLayoutValidityOffset(layout);
		std::memset(bitmap, 0, layout->validity_width);
		for (uint16_t i = 0; i < layout->column_count; ++i)
			if (chunk.is_null(static_cast<uint8_t>(layout->columns[i].src_col_idx), row_idx))
				bitmap[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
	}
}

void
ScatterGroupOnly(const TupleDataLayout *layout,
                 TupleDataCollection *tdc,
                 uint8_t *row_ptr,
                 const PipelineChunk &chunk,
                 uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);
	ScatterGroupColumns(layout, tdc, row_ptr, chunk, row_idx);
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			const int64_t init_min = INT64_MAX;
			std::memcpy(row_ptr + agg.offset, &init_min, sizeof(int64_t));
		}
		else if (agg.kind == TdcAggKind::MAX_INT64 || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t init_max = INT64_MIN;
			std::memcpy(row_ptr + agg.offset, &init_max, sizeof(int64_t));
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			const VecStringRef init_str{0, kTdcMinMaxStringEmptyOffset, 0};
			std::memcpy(row_ptr + agg.offset, &init_str, sizeof(init_str));
		}
	}
}

void
Scatter(const TupleDataLayout *layout,
        TupleDataCollection *tdc,
        uint8_t *row_ptr,
        const PipelineChunk &chunk,
        uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	ScatterGroupColumns(layout, tdc, row_ptr, chunk, row_idx);

	const uint16_t agg_chunk_base = layout->column_count;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const bool is_null = chunk.is_null(static_cast<uint8_t>(agg_chunk_base + a), row_idx);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			const int64_t v = is_null ? 0 : chunk.get_int64(agg_chunk_base + a, row_idx);
			const int64_t cnt = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 8, &cnt, sizeof(cnt));
		}
		else if (agg.kind == TdcAggKind::SUM_NUMERIC)
		{
			const NumericWideInt v = is_null ? WideIntFromInt64(0) : chunk.get_wide128(agg_chunk_base + a, row_idx);
			const int64_t cnt = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &cnt, sizeof(cnt));
		}
		else if (agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			const NumericWideInt v = is_null ? WideIntFromInt64(0) : chunk.get_wide128(agg_chunk_base + a, row_idx);
			const int64_t cnt = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &cnt, sizeof(cnt));
		}
		else if (agg.kind == TdcAggKind::STDDEV_SAMP)
		{
			const int64_t cnt = is_null ? 0 : 1;
			const double mean = is_null ? 0.0 : static_cast<double>(chunk.get_wide128(agg_chunk_base + a, row_idx));
			const double m2 = 0.0;
			std::memcpy(row_ptr + agg.offset, &cnt, sizeof(cnt));
			std::memcpy(row_ptr + agg.offset + 8, &mean, sizeof(mean));
			std::memcpy(row_ptr + agg.offset + 16, &m2, sizeof(m2));
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			const VecStringRef src = chunk.get_string_ref(agg_chunk_base + a, row_idx);
			const char *ptr = chunk.get_string_ptr(agg_chunk_base + a, row_idx);
			VecStringRef dst{};
			if ((ptr == nullptr && src.len != 0) || tdc == nullptr ||
				!TupleDataCollectionStoreStringBytes(tdc, ptr, src.len, &dst))
				elog(ERROR, "pg_yaap: MIN/MAX STRING_REF scatter failed");
			std::memcpy(row_ptr + agg.offset, &dst, sizeof(dst));
		}
		else
		{
			int64_t v = chunk.get_int64(agg_chunk_base + a, row_idx);
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
		}
	}
}

template <bool DenseGroupSlots>
static inline void
GatherImpl(const TupleDataLayout *layout,
           const TupleDataCollection *tdc,
           const uint8_t *row_ptr,
           PipelineChunk &chunk,
           uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(layout->aggregate_count == 0 || layout->column_count + layout->aggregate_count <= kDataChunkMaxSlots);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const uint16_t dst_col = DenseGroupSlots ? i : col.src_col_idx;
		Assert(dst_col < kDataChunkMaxSlots);
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			chunk.nulls[dst_col][row_idx] = 1;
			switch (col.kind)
			{
				case TdcColumnKind::INT32: chunk.int32_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT64: chunk.int64_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT128: chunk.set_wide128(dst_col, row_idx, WideIntFromInt64(0)); break;
				case TdcColumnKind::DOUBLE: chunk.double_columns[dst_col][row_idx] = 0.0; break;
				case TdcColumnKind::STRING_REF: chunk.string_columns[dst_col][row_idx] = VecStringRef{0, 0, 0}; break;
			}
			continue;
		}
		chunk.nulls[dst_col][row_idx] = 0;

		switch (col.kind)
		{
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int64_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.set_wide128(dst_col, row_idx, v);
				break;
			}
			case TdcColumnKind::DOUBLE:
			{
				double v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.double_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				const char *ptr = VecStringRefDataPtr(v,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && v.len != 0)
					elog(ERROR, "pg_yaap: STRING_REF gather missing backing storage");
				chunk.string_columns[dst_col][row_idx] =
					chunk.store_string_bytes(ptr, v.len);
				break;
			}
		}
	}

	/* Aggregate state columns: chunk col N+a = aggregate a. */
	const uint16_t agg_chunk_base = layout->column_count;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const uint16_t out_col = static_cast<uint16_t>(agg_chunk_base + a);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			const int64_t sum = ReadInt64At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 8);
			if (count != 0)
			{
				chunk.int64_columns[out_col][row_idx] = sum;
				chunk.nulls[out_col][row_idx] = 0;
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.nulls[out_col][row_idx] = 1;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::SUM_NUMERIC)
		{
			const NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				chunk.set_wide128(out_col, row_idx, sum);
				chunk.nulls[out_col][row_idx] = 0;
			}
			else
			{
				chunk.set_wide128(out_col, row_idx, WideIntFromInt64(0));
				chunk.nulls[out_col][row_idx] = 1;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			const NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				const NumericWideInt scale = WideIntFromInt64(kAvgNumericScaleFactor);
				const NumericWideInt cnt = WideIntFromInt64(count);
				const NumericWideInt widened = (sum / cnt) * scale + ((sum % cnt) * scale) / cnt;
				chunk.set_wide128(out_col, row_idx, widened);
				chunk.nulls[out_col][row_idx] = 0;
			}
			else
			{
				chunk.set_wide128(out_col, row_idx, WideIntFromInt64(0));
				chunk.nulls[out_col][row_idx] = 1;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::STDDEV_SAMP)
		{
			int64_t count = 0;
			double m2 = 0.0;
			std::memcpy(&count, row_ptr + agg.offset, sizeof(count));
			std::memcpy(&m2, row_ptr + agg.offset + 16, sizeof(m2));
			if (count >= 2)
			{
				const double var = (m2 > 0.0 ? m2 : 0.0) / static_cast<double>(count - 1);
				const double stddev = std::sqrt(var);
				const double scaled_val = stddev * static_cast<double>(kAvgNumericScaleFactor);
				const NumericWideInt widened = static_cast<NumericWideInt>(scaled_val + 0.5);
				chunk.set_wide128(out_col, row_idx, widened);
				chunk.nulls[out_col][row_idx] = 0;
			}
			else
			{
				chunk.set_wide128(out_col, row_idx, WideIntFromInt64(0));
				chunk.nulls[out_col][row_idx] = 1;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MAX)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.nulls[out_col][row_idx] = 1;
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				chunk.nulls[out_col][row_idx] = 0;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MAX_INT64 || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MIN)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.nulls[out_col][row_idx] = 1;
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				chunk.nulls[out_col][row_idx] = 0;
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			VecStringRef ref{};
			std::memcpy(&ref, row_ptr + agg.offset, sizeof(ref));
			if (IsUninitializedStringAgg(ref))
			{
				chunk.string_columns[out_col][row_idx] = VecStringRef{0, 0, 0};
				chunk.nulls[out_col][row_idx] = 1;
			}
			else
			{
				const char *ptr = VecStringRefDataPtr(ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					elog(ERROR, "pg_yaap: MIN/MAX STRING_REF gather missing backing storage");
				chunk.string_columns[out_col][row_idx] =
					chunk.store_string_bytes(ptr, ref.len);
				chunk.nulls[out_col][row_idx] = 0;
			}
			continue;
		}

		int64_t v;
		std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
		chunk.int64_columns[out_col][row_idx] = v;
		chunk.nulls[out_col][row_idx] = 0;
	}
}

void
Gather(const TupleDataLayout *layout,
       const TupleDataCollection *tdc,
       const uint8_t *row_ptr,
       PipelineChunk &chunk,
       uint16_t row_idx)
{
	GatherImpl<false>(layout, tdc, row_ptr, chunk, row_idx);
}

void
GatherDense(const TupleDataLayout *layout,
            const TupleDataCollection *tdc,
            const uint8_t *row_ptr,
            PipelineChunk &chunk,
            uint16_t row_idx)
{
	GatherImpl<true>(layout, tdc, row_ptr, chunk, row_idx);
}

uint64_t
HashGroup(const TupleDataLayout *layout,
          const PipelineChunk &chunk,
          uint16_t row_idx)
{
	Assert(layout != nullptr);
	Assert(row_idx < chunk.count);

	if (layout->column_count == 1 &&
		!(layout->validity_width > 0 && chunk.is_null(static_cast<uint8_t>(layout->columns[0].src_col_idx), row_idx)))
	{
		const TdcColumnDesc &col = layout->columns[0];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		switch (col.kind)
		{
			case TdcColumnKind::INT32:
				return HashSingleGroupInt32Value(chunk.get_int32(col.src_col_idx, row_idx));
			case TdcColumnKind::INT64:
				return HashSingleGroupInt64Value(chunk.get_int64(col.src_col_idx, row_idx));
			case TdcColumnKind::INT128:
				return HashSingleGroupInt64Value(static_cast<int64_t>(HashWideIntValue(chunk.get_wide128(col.src_col_idx, row_idx))));
			default:
				break;
		}
	}

	uint64_t h = HashStart();

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);

		uint64_t value = 0;
		if (layout->validity_width > 0 && chunk.is_null(static_cast<uint8_t>(col.src_col_idx), row_idx))
		{
			value = UINT64CONST(0x9e3779b97f4a7c15);
		}
		else
		{
			switch (col.kind)
			{
				case TdcColumnKind::INT32:
			{
				value = static_cast<uint32_t>(chunk.get_int32(col.src_col_idx, row_idx));
				break;
			}
			case TdcColumnKind::INT64:
			{
				value = static_cast<uint64_t>(chunk.get_int64(col.src_col_idx, row_idx));
				break;
			}
			case TdcColumnKind::INT128:
			{
				value = HashWideIntValue(chunk.get_wide128(col.src_col_idx, row_idx));
				break;
			}
			case TdcColumnKind::DOUBLE:
			{
				double v = chunk.get_double(col.src_col_idx, row_idx);
				std::memcpy(&value, &v, sizeof(value));
				break;
			}
				case TdcColumnKind::STRING_REF:
				{
					const VecStringRef ref = chunk.get_string_ref(col.src_col_idx, row_idx);
					const char *ptr = chunk.get_string_ptr(col.src_col_idx, row_idx);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: STRING_REF chunk hashing missing arena backing");
					value = HashStringBytes(ref, ptr);
					break;
				}
			}
		}
		h = HashCombine(h, value, i);
	}
	return Mix64(h ^ static_cast<uint64_t>(layout->column_count));
}

uint64_t
HashSingleGroupInt32Value(int32_t value)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint32_t>(value), 0);
	return Mix64(h ^ 1u);
}

uint64_t
HashSingleGroupInt64Value(int64_t value)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint64_t>(value), 0);
	return Mix64(h ^ 1u);
}

uint64_t
HashPairGroupInt32Values(int32_t v0, int32_t v1)
{
	uint64_t h = HashStart();
	h = HashCombine(h, static_cast<uint32_t>(v0), 0);
	h = HashCombine(h, static_cast<uint32_t>(v1), 1);
	return Mix64(h ^ 2u);
}

void
HashGroupBatchLogical(const TupleDataLayout *layout,
                      const PipelineChunk &chunk,
                      uint64_t *__restrict out_hashes)
{
	Assert(layout != nullptr && out_hashes != nullptr);
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return;

	const uint16_t ncols = layout->column_count;
	const bool check_nulls = (layout->validity_width > 0);
	const bool dense = !chunk.has_selection;
	const uint16_t *__restrict sel = chunk.sel.row_ids;

	/* Fast fused 1-column INT32 / INT64 single-pass SIMD loops. */
	if (ncols == 1)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const uint8_t s0 = static_cast<uint8_t>(col0.src_col_idx);
		if (col0.kind == TdcColumnKind::INT32 || col0.kind == TdcColumnKind::INT64)
		{
			const VecPhysicalType ptype =
				(col0.kind == TdcColumnKind::INT32) ? VecPhysicalType::INT32 : VecPhysicalType::INT64;
			const ColumnVectorView v0 = chunk.vector_view(s0, ptype);
			const bool has_nulls = check_nulls && chunk.column_has_nulls(s0, chunk.count);
			if (v0.encoding == VecEncodingKind::FLAT && v0.flat_data != nullptr && !has_nulls)
			{
				if (col0.kind == TdcColumnKind::INT32)
				{
					const auto *__restrict data = static_cast<const int32_t *>(v0.flat_data);
					if (dense)
					{
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = HashSingleGroupInt32Value(data[r]);
					}
					else
					{
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = HashSingleGroupInt32Value(data[sel[s]]);
					}
				}
				else
				{
					const auto *__restrict data = static_cast<const int64_t *>(v0.flat_data);
					if (dense)
					{
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = HashSingleGroupInt64Value(data[r]);
					}
					else
					{
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = HashSingleGroupInt64Value(data[sel[s]]);
					}
				}
				return;
			}
		}
	}
	else if (ncols == 2)
	{
		const TdcColumnDesc &c0 = layout->columns[0];
		const TdcColumnDesc &c1 = layout->columns[1];
		if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT32)
		{
			const uint8_t s0 = static_cast<uint8_t>(c0.src_col_idx);
			const uint8_t s1 = static_cast<uint8_t>(c1.src_col_idx);
			const ColumnVectorView v0 = chunk.vector_view(s0, VecPhysicalType::INT32);
			const ColumnVectorView v1 = chunk.vector_view(s1, VecPhysicalType::INT32);
			const bool has_nulls = check_nulls &&
				(chunk.column_has_nulls(s0, chunk.count) || chunk.column_has_nulls(s1, chunk.count));
			if (v0.encoding == VecEncodingKind::FLAT && v1.encoding == VecEncodingKind::FLAT &&
				v0.flat_data != nullptr && v1.flat_data != nullptr && !has_nulls)
			{
				const auto *__restrict d0 = static_cast<const int32_t *>(v0.flat_data);
				const auto *__restrict d1 = static_cast<const int32_t *>(v1.flat_data);
				if (dense)
				{
					for (uint16_t r = 0; r < logical_n; ++r)
						out_hashes[r] = HashPairGroupInt32Values(d0[r], d1[r]);
				}
				else
				{
					for (uint16_t s = 0; s < logical_n; ++s)
					{
						const uint16_t r = sel[s];
						out_hashes[s] = HashPairGroupInt32Values(d0[r], d1[r]);
					}
				}
				return;
			}
		}
	}

	/* General K-column column-at-a-time vectorized hashing. */
	std::fill_n(out_hashes, logical_n, HashStart());
	for (uint16_t i = 0; i < ncols; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const uint8_t slot = static_cast<uint8_t>(col.src_col_idx);
		Assert(slot < kDataChunkMaxSlots);

		VecPhysicalType ptype = VecPhysicalType::INT64;
		switch (col.kind)
		{
			case TdcColumnKind::INT32: ptype = VecPhysicalType::INT32; break;
			case TdcColumnKind::INT64: ptype = VecPhysicalType::INT64; break;
			case TdcColumnKind::INT128: ptype = VecPhysicalType::WIDE128; break;
			case TdcColumnKind::DOUBLE: ptype = VecPhysicalType::DOUBLE; break;
			case TdcColumnKind::STRING_REF: ptype = VecPhysicalType::STRING_REF; break;
		}
		const ColumnVectorView view = chunk.vector_view(slot, ptype);
		const uint64_t col_salt = UINT64CONST(0x9e3779b97f4a7c15) * static_cast<uint64_t>(i + 1);

		if (view.encoding == VecEncodingKind::CONSTANT)
		{
			uint64_t cval = 0;
			if (check_nulls && view.constant->is_null)
			{
				cval = UINT64CONST(0x9e3779b97f4a7c15);
			}
			else
			{
				switch (col.kind)
				{
					case TdcColumnKind::INT32: cval = static_cast<uint32_t>(view.constant->i32); break;
					case TdcColumnKind::INT64: cval = static_cast<uint64_t>(view.constant->i64); break;
					case TdcColumnKind::INT128: cval = HashWideIntValue(view.constant->wide); break;
					case TdcColumnKind::DOUBLE: std::memcpy(&cval, &view.constant->f64, sizeof(cval)); break;
					case TdcColumnKind::STRING_REF:
					{
						const VecStringRef &ref = view.constant->str;
						const char *ptr = VecStringRefDataPtr(ref, view.string_arena_base);
						cval = HashStringBytes(ref, ptr);
						break;
					}
				}
			}
			const uint64_t mixed_lane = Mix64(cval + col_salt);
			for (uint16_t s = 0; s < logical_n; ++s)
				out_hashes[s] = Mix64(out_hashes[s] ^ mixed_lane);
			continue;
		}

		if (view.encoding == VecEncodingKind::DICTIONARY &&
			view.dict_size > 0 &&
			view.dict_size <= PIPELINE_DEFAULT_CHUNK_SIZE &&
			view.dict_indices != nullptr &&
			view.flat_data != nullptr &&
			!(view.source_slot != slot && chunk.is_constant(view.source_slot)))
		{
			uint64_t dict_mixed[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint16_t dsize = view.dict_size;
			const uint8_t *__restrict dnulls = check_nulls ? view.null_bytes : nullptr;
			const uint64_t null_mixed = Mix64(UINT64CONST(0x9e3779b97f4a7c15) + col_salt);
			switch (col.kind)
			{
				case TdcColumnKind::INT32:
				{
					const auto *__restrict dvals = static_cast<const int32_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dnulls != nullptr && dnulls[d] != 0)
							? null_mixed
							: Mix64(static_cast<uint32_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict dvals = static_cast<const int64_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dnulls != nullptr && dnulls[d] != 0)
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT128:
				{
					if (chunk.has_wide128_bit(view.source_slot))
					{
						const auto *__restrict dvals = static_cast<const NumericWideInt *>(view.flat_data);
						for (uint16_t d = 0; d < dsize; ++d)
							dict_mixed[d] = (dnulls != nullptr && dnulls[d] != 0)
								? null_mixed
								: Mix64(HashWideIntValue(dvals[d]) + col_salt);
					}
					else
					{
						const auto *__restrict dvals = static_cast<const int64_t *>(view.flat_data);
						for (uint16_t d = 0; d < dsize; ++d)
							dict_mixed[d] = (dnulls != nullptr && dnulls[d] != 0)
								? null_mixed
								: Mix64(HashWideIntValue(WideIntFromInt64(dvals[d])) + col_salt);
					}
					break;
				}
				case TdcColumnKind::DOUBLE:
				{
					const auto *__restrict dvals = static_cast<const uint64_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dnulls != nullptr && dnulls[d] != 0)
							? null_mixed
							: Mix64(dvals[d] + col_salt);
					break;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict dvals = static_cast<const VecStringRef *>(view.flat_data);
					const char *__restrict arena = view.string_arena_base;
					for (uint16_t d = 0; d < dsize; ++d)
					{
						if (dnulls != nullptr && dnulls[d] != 0)
						{
							dict_mixed[d] = null_mixed;
							continue;
						}
						const VecStringRef &ref = dvals[d];
						const char *ptr = VecStringRefDataPtr(ref, arena);
						if (ptr == nullptr && ref.len != 0)
							elog(ERROR, "pg_yaap: STRING_REF dict chunk hashing missing arena backing");
						dict_mixed[d] = Mix64(HashStringBytes(ref, ptr) + col_salt);
					}
					break;
				}
			}
			const uint16_t *__restrict didx = view.dict_indices;
			if (dense)
			{
				for (uint16_t r = 0; r < logical_n; ++r)
					out_hashes[r] = Mix64(out_hashes[r] ^ dict_mixed[didx[r]]);
			}
			else
			{
				for (uint16_t s = 0; s < logical_n; ++s)
					out_hashes[s] = Mix64(out_hashes[s] ^ dict_mixed[didx[sel[s]]]);
			}
			continue;
		}

		const bool col_has_nulls = check_nulls &&
			view.null_bytes != nullptr &&
			std::memchr(view.null_bytes, 1, chunk.count) != nullptr;
		if (view.encoding == VecEncodingKind::FLAT && view.flat_data != nullptr && !col_has_nulls)
		{
			switch (col.kind)
			{
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint32_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint32_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::DOUBLE:
				{
					const auto *__restrict d = static_cast<const uint64_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(d[r] + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(d[sel[s]] + col_salt));
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const char *__restrict arena = view.string_arena_base;
					if (dense)
					{
						for (uint16_t r = 0; r < logical_n; ++r)
						{
							const VecStringRef &ref = d[r];
							const char *ptr = VecStringRefDataPtr(ref, arena);
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashStringBytes(ref, ptr) + col_salt));
						}
					}
					else
					{
						for (uint16_t s = 0; s < logical_n; ++s)
						{
							const VecStringRef &ref = d[sel[s]];
							const char *ptr = VecStringRefDataPtr(ref, arena);
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashStringBytes(ref, ptr) + col_salt));
						}
					}
					continue;
				}
				default:
					break;
			}
		}

		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = dense ? s : sel[s];
			uint64_t value = 0;
			if (check_nulls && chunk.is_null(slot, row_idx))
			{
				value = UINT64CONST(0x9e3779b97f4a7c15);
			}
			else
			{
				switch (col.kind)
				{
					case TdcColumnKind::INT32:
						value = static_cast<uint32_t>(chunk.get_int32(slot, row_idx));
						break;
					case TdcColumnKind::INT64:
						value = static_cast<uint64_t>(chunk.get_int64(slot, row_idx));
						break;
					case TdcColumnKind::INT128:
						value = HashWideIntValue(chunk.get_wide128(slot, row_idx));
						break;
					case TdcColumnKind::DOUBLE:
					{
						double dv = chunk.get_double(slot, row_idx);
						std::memcpy(&value, &dv, sizeof(value));
						break;
					}
					case TdcColumnKind::STRING_REF:
					{
						const VecStringRef ref = chunk.get_string_ref(slot, row_idx);
						const char *ptr = chunk.get_string_ptr(slot, row_idx);
						if (ptr == nullptr && ref.len != 0)
							elog(ERROR, "pg_yaap: STRING_REF chunk hashing missing arena backing");
						value = HashStringBytes(ref, ptr);
						break;
					}
				}
			}
			out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(value + col_salt));
		}
	}

	const uint64_t count_tag = static_cast<uint64_t>(ncols);
	for (uint16_t s = 0; s < logical_n; ++s)
		out_hashes[s] = Mix64(out_hashes[s] ^ count_tag);
}

void
HashGroupBatchPhysical(const TupleDataLayout *layout,
                       const PipelineChunk &chunk,
                       uint64_t *__restrict out_hashes)
{
	const uint16_t logical_n = chunk.logical_count();
	if (logical_n == 0)
		return;
	if (!chunk.has_selection)
	{
		HashGroupBatchLogical(layout, chunk, out_hashes);
		return;
	}
	uint64_t logical_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
	HashGroupBatchLogical(layout, chunk, logical_hashes);
	const uint16_t *__restrict sel = chunk.sel.row_ids;
	for (uint16_t s = 0; s < logical_n; ++s)
		out_hashes[sel[s]] = logical_hashes[s];
}

uint64_t
HashGroupRow(const TupleDataLayout *layout,
             const TupleDataCollection *tdc,
             const uint8_t *row_ptr)
{
	Assert(layout != nullptr && row_ptr != nullptr);

	if (layout->column_count == 1 &&
		!(layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, 0)))
	{
		const TdcColumnDesc &col = layout->columns[0];
		switch (col.kind)
		{
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(v);
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt64Value(v);
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = ReadWide128At(row_ptr, col.offset);
				return HashSingleGroupInt64Value(static_cast<int64_t>(HashWideIntValue(v)));
			}
			default:
				break;
		}
	}

	uint64_t h = HashStart();
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(i < kDataChunkMaxSlots);

		uint64_t value = 0;
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			value = UINT64CONST(0x9e3779b97f4a7c15);
		}
		else
		{
			switch (col.kind)
			{
				case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				value = static_cast<uint32_t>(v);
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				value = static_cast<uint64_t>(v);
				break;
			}
			case TdcColumnKind::INT128:
			{
				value = HashWideIntValue(ReadWide128At(row_ptr, col.offset));
				break;
			}
				case TdcColumnKind::DOUBLE:
					std::memcpy(&value, row_ptr + col.offset, sizeof(value));
					break;
				case TdcColumnKind::STRING_REF:
				{
					VecStringRef ref;
					std::memcpy(&ref, row_ptr + col.offset, sizeof(ref));
					const char *ptr = VecStringRefDataPtr(ref,
						tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
					if (ptr == nullptr && ref.len != 0)
						elog(ERROR, "pg_yaap: STRING_REF row-store hashing missing heap backing");
					value = HashStringBytes(ref, ptr);
					break;
				}
			}
		}
		h = HashCombine(h, value, i);
	}
	return Mix64(h ^ static_cast<uint64_t>(layout->column_count));
}

bool
MatchGroup(const TupleDataLayout *layout,
           const TupleDataCollection *tdc,
           const uint8_t *row_ptr,
           const PipelineChunk &chunk,
           uint16_t row_idx)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(col.src_col_idx < kDataChunkMaxSlots);
		if (layout->validity_width > 0)
		{
			const bool row_null = TupleDataLayoutColumnIsNull(layout, row_ptr, i);
			const bool chunk_null = chunk.is_null(static_cast<uint8_t>(col.src_col_idx), row_idx);
			if (row_null != chunk_null)
				return false;
			if (row_null)
				continue;
		}

			switch (col.kind)
			{
				case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int64(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt row_v = ReadWide128At(row_ptr, col.offset);
				if (row_v != chunk.get_wide128(col.src_col_idx, row_idx))
					return false;
				break;
			}
				case TdcColumnKind::DOUBLE:
				{
					uint64_t row_v;
					uint64_t chunk_v;
					std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
					double chunk_value = chunk.get_double(col.src_col_idx, row_idx);
					std::memcpy(&chunk_v, &chunk_value, sizeof(chunk_v));
					if (row_v != chunk_v)
						return false;
				break;
			}
				case TdcColumnKind::STRING_REF:
				{
					VecStringRef row_ref = *reinterpret_cast<const VecStringRef *>(row_ptr + col.offset);
					const VecStringRef chunk_ref = chunk.get_string_ref(col.src_col_idx, row_idx);
					if (row_ref.len != chunk_ref.len || row_ref.prefix != chunk_ref.prefix)
						return false;
					const char *row_ptr_data = VecStringRefDataPtr(row_ref,
						tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
					const char *chunk_ptr_data = chunk.get_string_ptr(col.src_col_idx, row_idx);
					if (row_ref.len != 0 && (row_ptr_data == nullptr || chunk_ptr_data == nullptr))
						elog(ERROR, "pg_yaap: STRING_REF row-store match missing backing storage");
					if (row_ref.len > 8 && std::memcmp(row_ptr_data, chunk_ptr_data, row_ref.len) != 0)
						return false;
					break;
				}
			}
	}
	return true;
}

bool
MatchGroupLayouts(const TupleDataLayout *row_layout,
                  const TupleDataCollection *tdc,
                  const uint8_t *row_ptr,
                  const TupleDataLayout *chunk_layout,
                  const PipelineChunk &chunk,
                  uint16_t row_idx)
{
	Assert(row_layout != nullptr && chunk_layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);
	if (row_layout->column_count != chunk_layout->column_count)
		return false;

	if (row_layout->validity_width == 0 && !LayoutHasStringColumns(row_layout) && row_layout->column_count == 1)
	{
		const TdcColumnDesc &row_col = row_layout->columns[0];
		const TdcColumnDesc &chunk_col = chunk_layout->columns[0];
		if ((row_col.kind == TdcColumnKind::INT128 || chunk_col.kind == TdcColumnKind::INT128) &&
			(row_col.kind == TdcColumnKind::INT128 || row_col.kind == TdcColumnKind::INT64) &&
			(chunk_col.kind == TdcColumnKind::INT128 || chunk_col.kind == TdcColumnKind::INT64))
		{
			Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);
			const NumericWideInt row_v = row_col.kind == TdcColumnKind::INT128
				? ReadWide128At(row_ptr, row_col.offset)
				: WideIntFromInt64(ReadInt64At(row_ptr, row_col.offset));
			const NumericWideInt chunk_v = chunk.get_wide128(chunk_col.src_col_idx, row_idx);
			return row_v == chunk_v;
		}
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);
			switch (row_col.kind)
			{
				case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int32(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int64(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT128:
				return ReadWide128At(row_ptr, row_col.offset) ==
					chunk.get_wide128(chunk_col.src_col_idx, row_idx);
			case TdcColumnKind::DOUBLE:
			{
				uint64_t row_v;
				uint64_t chunk_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				double chunk_value = chunk.get_double(chunk_col.src_col_idx, row_idx);
				std::memcpy(&chunk_v, &chunk_value, sizeof(chunk_v));
				return row_v == chunk_v;
			}
			case TdcColumnKind::STRING_REF:
				break;
		}
	}

	if (row_layout->validity_width == 0 && !LayoutHasStringColumns(row_layout) && row_layout->column_count == 2 &&
		row_layout->columns[0].kind == TdcColumnKind::INT32 &&
		row_layout->columns[1].kind == TdcColumnKind::INT32 &&
		chunk_layout->columns[0].kind == TdcColumnKind::INT32 &&
		chunk_layout->columns[1].kind == TdcColumnKind::INT32)
	{
		const TdcColumnDesc &row_col0 = row_layout->columns[0];
		const TdcColumnDesc &row_col1 = row_layout->columns[1];
		const TdcColumnDesc &chunk_col0 = chunk_layout->columns[0];
		const TdcColumnDesc &chunk_col1 = chunk_layout->columns[1];
		int32_t row_v0;
		int32_t row_v1;
		std::memcpy(&row_v0, row_ptr + row_col0.offset, sizeof(row_v0));
		std::memcpy(&row_v1, row_ptr + row_col1.offset, sizeof(row_v1));
		return row_v0 == chunk.get_int32(chunk_col0.src_col_idx, row_idx) &&
			row_v1 == chunk.get_int32(chunk_col1.src_col_idx, row_idx);
	}

	for (uint16_t i = 0; i < row_layout->column_count; ++i)
	{
		const TdcColumnDesc &row_col = row_layout->columns[i];
		const TdcColumnDesc &chunk_col = chunk_layout->columns[i];
		if (row_layout->validity_width > 0)
		{
			const bool row_null = TupleDataLayoutColumnIsNull(row_layout, row_ptr, i);
			const bool chunk_null = chunk.is_null(static_cast<uint8_t>(chunk_col.src_col_idx), row_idx);
			if (row_null != chunk_null)
				return false;
			if (row_null)
				continue;
		}
		if ((row_col.kind == TdcColumnKind::INT128 || chunk_col.kind == TdcColumnKind::INT128) &&
			(row_col.kind == TdcColumnKind::INT128 || row_col.kind == TdcColumnKind::INT64) &&
			(chunk_col.kind == TdcColumnKind::INT128 || chunk_col.kind == TdcColumnKind::INT64))
		{
			Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);
			const NumericWideInt row_v = row_col.kind == TdcColumnKind::INT128
				? ReadWide128At(row_ptr, row_col.offset)
				: WideIntFromInt64(ReadInt64At(row_ptr, row_col.offset));
			if (row_v != chunk.get_wide128(chunk_col.src_col_idx, row_idx))
				return false;
			continue;
		}
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);

		switch (row_col.kind)
		{
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int64(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT128:
			{
				if (ReadWide128At(row_ptr, row_col.offset) != chunk.get_wide128(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::DOUBLE:
			{
				uint64_t row_v;
				uint64_t chunk_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				double chunk_value = chunk.get_double(chunk_col.src_col_idx, row_idx);
				std::memcpy(&chunk_v, &chunk_value, sizeof(chunk_v));
				if (row_v != chunk_v)
					return false;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef row_ref;
				std::memcpy(&row_ref, row_ptr + row_col.offset, sizeof(row_ref));
				const VecStringRef chunk_ref = chunk.get_string_ref(chunk_col.src_col_idx, row_idx);
				if (row_ref.len != chunk_ref.len || row_ref.prefix != chunk_ref.prefix)
					return false;
				const char *row_ptr_data = VecStringRefDataPtr(row_ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				const char *chunk_ptr_data = chunk.get_string_ptr(chunk_col.src_col_idx, row_idx);
				if (row_ref.len != 0 && (row_ptr_data == nullptr || chunk_ptr_data == nullptr))
					elog(ERROR, "pg_yaap: STRING_REF cross-layout match missing backing storage");
				if (row_ref.len > 8 && std::memcmp(row_ptr_data, chunk_ptr_data, row_ref.len) != 0)
					return false;
				break;
			}
		}
	}
	return true;
}

void
MatchGroupBatch(const TupleDataLayout *layout,
                const TupleDataCollection *tdc,
                const uint8_t *const *row_ptrs,
                const PipelineChunk &chunk,
                const uint16_t *row_indices,
                uint16_t count,
                bool *matches)
{
	Assert(layout != nullptr && row_ptrs != nullptr && row_indices != nullptr && matches != nullptr);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);

	if (layout->column_count == 1 &&
		!chunk.has_any_dictionary_on_slot(static_cast<uint8_t>(layout->columns[0].src_col_idx)) &&
		!chunk.is_constant(static_cast<uint8_t>(layout->columns[0].src_col_idx)))
	{
		const TdcColumnDesc &col = layout->columns[0];
		if (col.kind == TdcColumnKind::INT32)
		{
			const int32_t *__restrict cvals = chunk.int32_columns[col.src_col_idx];
			const uint16_t off = col.offset;
			if (layout->validity_width == 0)
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					int32_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[row_indices[i]]);
				}
			}
			else
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const uint8_t *__restrict cnulls = chunk.nulls[col.src_col_idx];
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					const uint16_t ridx = row_indices[i];
					const bool row_null = (rp[val_off] & 1u) != 0;
					const bool chunk_null = cnulls[ridx] != 0;
					if (row_null != chunk_null)
					{
						matches[i] = false;
						continue;
					}
					if (row_null)
					{
						matches[i] = true;
						continue;
					}
					int32_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[ridx]);
				}
			}
			return;
		}
		if (col.kind == TdcColumnKind::INT64 && !chunk.has_wide128(col.src_col_idx))
		{
			const int64_t *__restrict cvals = chunk.int64_columns[col.src_col_idx];
			const uint16_t off = col.offset;
			if (layout->validity_width == 0)
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					int64_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[row_indices[i]]);
				}
			}
			else
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const uint8_t *__restrict cnulls = chunk.nulls[col.src_col_idx];
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr)
					{
						matches[i] = false;
						continue;
					}
					const uint16_t ridx = row_indices[i];
					const bool row_null = (rp[val_off] & 1u) != 0;
					const bool chunk_null = cnulls[ridx] != 0;
					if (row_null != chunk_null)
					{
						matches[i] = false;
						continue;
					}
					if (row_null)
					{
						matches[i] = true;
						continue;
					}
					int64_t rv;
					std::memcpy(&rv, rp + off, sizeof(rv));
					matches[i] = (rv == cvals[ridx]);
				}
			}
			return;
		}
	}

#if defined(__aarch64__)
	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 1)
	{
		const TdcColumnDesc &col = layout->columns[0];
		if (col.kind == TdcColumnKind::INT32)
		{
			uint16_t i = 0;
			for (; i + 4 <= count; i += 4)
			{
				uint32_t row_vals[4] = {};
				uint32_t chunk_vals[4] = {};
				uint8_t valid_mask = 0;
				for (uint16_t lane = 0; lane < 4; ++lane)
				{
					const uint16_t idx = i + lane;
					if (row_ptrs[idx] == nullptr)
						continue;
					int32_t row_v;
					std::memcpy(&row_v, row_ptrs[idx] + col.offset, sizeof(row_v));
					row_vals[lane] = static_cast<uint32_t>(row_v);
					chunk_vals[lane] = static_cast<uint32_t>(chunk.get_int32(col.src_col_idx, row_indices[idx]));
					valid_mask |= static_cast<uint8_t>(1u << lane);
				}
				const uint8_t match_mask = NeonLaneMaskEqU32(
					vceqq_u32(vld1q_u32(row_vals), vld1q_u32(chunk_vals))) & valid_mask;
				for (uint16_t lane = 0; lane < 4; ++lane)
					matches[i + lane] = (match_mask & (1u << lane)) != 0;
			}
			for (; i < count; ++i)
				matches[i] = row_ptrs[i] != nullptr && MatchGroup(layout, tdc, row_ptrs[i], chunk, row_indices[i]);
			return;
		}
		if (col.kind == TdcColumnKind::INT64 || col.kind == TdcColumnKind::DOUBLE)
		{
			uint16_t i = 0;
			for (; i + 2 <= count; i += 2)
			{
				uint64_t row_vals[2] = {};
				uint64_t chunk_vals[2] = {};
				uint8_t valid_mask = 0;
				for (uint16_t lane = 0; lane < 2; ++lane)
				{
					const uint16_t idx = i + lane;
					if (row_ptrs[idx] == nullptr)
						continue;
					std::memcpy(&row_vals[lane], row_ptrs[idx] + col.offset, sizeof(uint64_t));
					if (col.kind == TdcColumnKind::INT64)
						chunk_vals[lane] = static_cast<uint64_t>(chunk.get_int64(col.src_col_idx, row_indices[idx]));
					else
					{
						double chunk_value = chunk.get_double(col.src_col_idx, row_indices[idx]);
						std::memcpy(&chunk_vals[lane], &chunk_value, sizeof(uint64_t));
					}
					valid_mask |= static_cast<uint8_t>(1u << lane);
				}
				const uint8_t match_mask = NeonLaneMaskEqU64(
					vceqq_u64(vld1q_u64(row_vals), vld1q_u64(chunk_vals))) & valid_mask;
				for (uint16_t lane = 0; lane < 2; ++lane)
					matches[i + lane] = (match_mask & (1u << lane)) != 0;
			}
			for (; i < count; ++i)
				matches[i] = row_ptrs[i] != nullptr && MatchGroup(layout, tdc, row_ptrs[i], chunk, row_indices[i]);
			return;
		}
	}

	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 2 &&
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		layout->columns[1].kind == TdcColumnKind::INT32)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const TdcColumnDesc &col1 = layout->columns[1];
		uint16_t i = 0;
		for (; i + 4 <= count; i += 4)
		{
			uint32_t row0[4] = {};
			uint32_t row1[4] = {};
			uint32_t chunk0[4] = {};
			uint32_t chunk1[4] = {};
			uint8_t valid_mask = 0;
			for (uint16_t lane = 0; lane < 4; ++lane)
			{
				const uint16_t idx = i + lane;
				if (row_ptrs[idx] == nullptr)
					continue;
				int32_t row_v0;
				int32_t row_v1;
				std::memcpy(&row_v0, row_ptrs[idx] + col0.offset, sizeof(row_v0));
				std::memcpy(&row_v1, row_ptrs[idx] + col1.offset, sizeof(row_v1));
				row0[lane] = static_cast<uint32_t>(row_v0);
				row1[lane] = static_cast<uint32_t>(row_v1);
				chunk0[lane] = static_cast<uint32_t>(chunk.get_int32(col0.src_col_idx, row_indices[idx]));
				chunk1[lane] = static_cast<uint32_t>(chunk.get_int32(col1.src_col_idx, row_indices[idx]));
				valid_mask |= static_cast<uint8_t>(1u << lane);
			}
			const uint32x4_t cmp0 = vceqq_u32(vld1q_u32(row0), vld1q_u32(chunk0));
			const uint32x4_t cmp1 = vceqq_u32(vld1q_u32(row1), vld1q_u32(chunk1));
			const uint8_t match_mask = NeonLaneMaskEqU32(vandq_u32(cmp0, cmp1)) & valid_mask;
			for (uint16_t lane = 0; lane < 4; ++lane)
				matches[i + lane] = (match_mask & (1u << lane)) != 0;
		}
		for (; i < count; ++i)
			matches[i] = row_ptrs[i] != nullptr && MatchGroup(layout, tdc, row_ptrs[i], chunk, row_indices[i]);
		return;
	}
#endif

	for (uint16_t i = 0; i < count; ++i)
		matches[i] = row_ptrs[i] != nullptr && MatchGroup(layout, tdc, row_ptrs[i], chunk, row_indices[i]);
}

bool
MatchGroupRow(const TupleDataLayout *layout,
              const TupleDataCollection *tdc_a,
              const uint8_t *row_a,
              const TupleDataCollection *tdc_b,
              const uint8_t *row_b)
{
	Assert(layout != nullptr && row_a != nullptr && row_b != nullptr);

	if (layout->column_count == 1)
	{
		const TdcColumnDesc &col = layout->columns[0];
		if (col.kind == TdcColumnKind::INT32)
		{
			if (layout->validity_width > 0)
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool null_a = (row_a[val_off] & 1u) != 0;
				const bool null_b = (row_b[val_off] & 1u) != 0;
				if (null_a != null_b)
					return false;
				if (null_a)
					return true;
			}
			int32_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			return va == vb;
		}
		if (col.kind == TdcColumnKind::INT64)
		{
			if (layout->validity_width > 0)
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool null_a = (row_a[val_off] & 1u) != 0;
				const bool null_b = (row_b[val_off] & 1u) != 0;
				if (null_a != null_b)
					return false;
				if (null_a)
					return true;
			}
			int64_t va, vb;
			std::memcpy(&va, row_a + col.offset, sizeof(va));
			std::memcpy(&vb, row_b + col.offset, sizeof(vb));
			return va == vb;
		}
	}

	if (!LayoutHasStringColumns(layout))
	{
		if (layout->validity_width > 0 &&
			std::memcmp(row_a + TupleDataLayoutValidityOffset(layout),
			            row_b + TupleDataLayoutValidityOffset(layout),
			            layout->validity_width) != 0)
			return false;
		return std::memcmp(row_a, row_b, LayoutGroupRegionWidth(layout)) == 0;
	}

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		Assert(i < kDataChunkMaxSlots);
		if (layout->validity_width > 0)
		{
			const bool null_a = TupleDataLayoutColumnIsNull(layout, row_a, i);
			const bool null_b = TupleDataLayoutColumnIsNull(layout, row_b, i);
			if (null_a != null_b)
				return false;
			if (null_a)
				continue;
		}

		switch (col.kind)
		{
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef ref_a;
				VecStringRef ref_b;
				std::memcpy(&ref_a, row_a + col.offset, sizeof(ref_a));
				std::memcpy(&ref_b, row_b + col.offset, sizeof(ref_b));
				if (ref_a.len != ref_b.len || ref_a.prefix != ref_b.prefix)
					return false;
				const char *ptr_a = VecStringRefDataPtr(ref_a,
					tdc_a != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_a)) : nullptr);
				const char *ptr_b = VecStringRefDataPtr(ref_b,
					tdc_b != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_b)) : nullptr);
				if (ref_a.len != 0 && (ptr_a == nullptr || ptr_b == nullptr))
					elog(ERROR, "pg_yaap: STRING_REF row-store match missing heap backing");
				if (ref_a.len > 8 && std::memcmp(ptr_a, ptr_b, ref_a.len) != 0)
					return false;
				break;
			}
			default:
				if (std::memcmp(row_a + col.offset,
				                row_b + col.offset,
				                col.width) != 0)
					return false;
				break;
		}
	}
	return true;
}

void
UpdateAggregates(const TupleDataLayout *layout,
                 uint8_t *row_ptr,
                 const PipelineChunk &chunk,
                 uint16_t row_idx,
                 TupleDataCollection *tdc)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];

		switch (agg.kind)
		{
		case TdcAggKind::SUM_INT64:
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			AddInt64At(row_ptr,
			           agg.offset,
			           chunk.get_int64(agg.src_col_idx, row_idx));
			AddInt64At(row_ptr, agg.offset + 8, 1);
			break;
		case TdcAggKind::SUM_NUMERIC:
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			AddWide128At(row_ptr,
			             agg.offset,
			             chunk.get_wide128(agg.src_col_idx, row_idx));
			AddInt64At(row_ptr, agg.offset + 16, 1);
			break;
			case TdcAggKind::COUNT_STAR:
				AddInt64At(row_ptr, agg.offset, 1);
				break;
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.nulls[agg.src_col_idx][row_idx] == 0)
					AddInt64At(row_ptr, agg.offset, 1);
				break;
		case TdcAggKind::AVG_NUMERIC:
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			AddWide128At(row_ptr,
			             agg.offset,
			             chunk.get_wide128(agg.src_col_idx, row_idx));
			AddInt64At(row_ptr, agg.offset + 16, 1);
			break;
		case TdcAggKind::STDDEV_SAMP:
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			UpdateStddevSampAgg(row_ptr,
			                    agg.offset,
			                    static_cast<double>(chunk.get_wide128(agg.src_col_idx, row_idx)));
			break;
		case TdcAggKind::MIN_INT64:
		case TdcAggKind::MIN_NUMERIC:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			const int64_t value = chunk.get_int64(agg.src_col_idx, row_idx);
			const int64_t current = ReadInt64At(row_ptr, agg.offset);
			if (current == INT64_MAX || value < current)
				std::memcpy(row_ptr + agg.offset, &value, sizeof(int64_t));
			break;
		}
		case TdcAggKind::MAX_INT64:
		case TdcAggKind::MAX_NUMERIC:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			const int64_t value = chunk.get_int64(agg.src_col_idx, row_idx);
			const int64_t current = ReadInt64At(row_ptr, agg.offset);
			if (current == INT64_MIN || value > current)
				std::memcpy(row_ptr + agg.offset, &value, sizeof(int64_t));
			break;
		}
		case TdcAggKind::MIN_STRING:
		case TdcAggKind::MAX_STRING:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.nulls[agg.src_col_idx][row_idx] != 0)
				break;
			const VecStringRef cand_ref = chunk.get_string_ref(agg.src_col_idx, row_idx);
			const char *cand_ptr = chunk.get_string_ptr(agg.src_col_idx, row_idx);
			UpdateStringMinMaxAgg(tdc, row_ptr, agg.offset, cand_ptr, cand_ref.len,
				agg.kind == TdcAggKind::MAX_STRING);
			break;
		}
	}
}
}

void
UpdateAggregatesBatch(const TupleDataLayout *layout,
                      uint8_t **row_ptrs,
                      const PipelineChunk &chunk,
                      const uint16_t *row_indices,
                      uint16_t count,
                      TupleDataCollection *tdc)
{
	Assert(layout != nullptr && row_ptrs != nullptr);
	Assert(row_indices != nullptr);
	Assert(count <= chunk.count);

	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregates(layout, row_ptrs[i], chunk, row_indices[i], tdc);
		return;
	}
	UpdateAggregatesBatchGroupedGeneric(layout, row_ptrs, chunk, row_indices, count);
}

void
UpdateAggregatesGather(const TupleDataLayout *layout,
                       uint8_t *tdc_base,
                       uint32_t row_width,
                       const uint32_t *canonical_row_indices,
                       const PipelineChunk &chunk,
                       const uint16_t *row_indices,
                       uint16_t count,
                       TupleDataCollection *tdc)
{
	Assert(layout != nullptr && tdc_base != nullptr);
	Assert(canonical_row_indices != nullptr && row_indices != nullptr);
	Assert(row_width == layout->row_width);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);
	if (count == 0 || layout->aggregate_count == 0)
		return;

	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregates(layout,
			                 tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                 chunk,
			                 row_indices[i],
			                 tdc);
		return;
	}

	/* Partitioned HashAggregate calls UpdateAggregatesGather once per partition
	 * per chunk (typically 32-64 rows). Avoid zeroing the 8 KB delta hash table
	 * for small batches by updating worker-local canonical rows directly. */
	if (count <= 128)
	{
		if (layout->aggregate_count == 1)
		{
			const TdcAggregateDesc &agg = layout->aggregates[0];
			const uint16_t agg_off = agg.offset;
			switch (agg.kind)
			{
				case TdcAggKind::SUM_INT64:
				{
					const int64_t *src = chunk.int64_columns[agg.src_col_idx];
					const uint8_t *nulls = chunk.nulls[agg.src_col_idx];
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (nulls[r] != 0)
							continue;
						uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
						AddInt64At(rp, agg_off, src[r]);
						AddInt64At(rp, agg_off + 8, 1);
					}
					return;
				}
				case TdcAggKind::SUM_NUMERIC:
				{
					const uint8_t *nulls = chunk.nulls[agg.src_col_idx];
					if (chunk.has_wide128(agg.src_col_idx))
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (nulls[r] != 0)
								continue;
							uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
							AddWide128At(rp, agg_off, chunk.get_wide128(agg.src_col_idx, r));
							AddInt64At(rp, agg_off + 16, 1);
						}
					}
					else
					{
						const int64_t *src = chunk.int64_columns[agg.src_col_idx];
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (nulls[r] != 0)
								continue;
							uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
							AddWide128At(rp, agg_off, WideIntFromInt64(src[r]));
							AddInt64At(rp, agg_off + 16, 1);
						}
					}
					return;
				}
				case TdcAggKind::COUNT_STAR:
				{
					for (uint16_t i = 0; i < count; ++i)
						AddInt64At(tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
						           agg_off,
						           1);
					return;
				}
				case TdcAggKind::COUNT_NONNULL:
				case TdcAggKind::COUNT_DISTINCT_NONNULL:
				{
					const uint8_t *nulls = chunk.nulls[agg.src_col_idx];
					for (uint16_t i = 0; i < count; ++i)
					{
						if (nulls[row_indices[i]] == 0)
							AddInt64At(tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
							           agg_off,
							           1);
					}
					return;
				}
				default:
					break;
			}
		}
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregates(layout,
			                 tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                 chunk,
			                 row_indices[i]);
		return;
	}

	UpdateAggregatesGatherGroupedGeneric(layout,
		tdc_base,
		row_width,
		canonical_row_indices,
		chunk,
		row_indices,
		count);
}

void
UpdateAggregatesGatherDenseSmall(const TupleDataLayout *layout,
                                 uint8_t *tdc_base,
                                 uint32_t row_width,
                                 const uint32_t *canonical_row_indices,
                                 const PipelineChunk &chunk,
                                 const uint16_t *row_indices,
                                 uint16_t count,
                                 uint32_t distinct_count,
                                 TupleDataCollection *tdc)
{
	Assert(layout != nullptr && tdc_base != nullptr && canonical_row_indices != nullptr);
	Assert(row_width == layout->row_width);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);
	if (count == 0 || layout->aggregate_count == 0)
		return;
	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices != nullptr ? row_indices[i] : i;
			UpdateAggregates(layout,
			                 tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                 chunk, r, tdc);
		}
		return;
	}
	bool agg_slot_encoded = false;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		if (agg.kind == TdcAggKind::COUNT_STAR)
			continue;
		const uint8_t s = static_cast<uint8_t>(agg.src_col_idx);
		if (chunk.has_any_dictionary_on_slot(s) || chunk.is_constant(s))
		{
			agg_slot_encoded = true;
			break;
		}
	}
	if (distinct_count == 0 || distinct_count > 64 || agg_slot_encoded)
	{
		if (row_indices != nullptr)
		{
			UpdateAggregatesGatherGroupedGeneric(layout,
				tdc_base,
				row_width,
				canonical_row_indices,
				chunk,
				row_indices,
				count);
			return;
		}
		uint16_t seq_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
		for (uint16_t i = 0; i < count; ++i)
			seq_rows[i] = i;
		UpdateAggregatesGatherGroupedGeneric(layout,
			tdc_base,
			row_width,
			canonical_row_indices,
			chunk,
			seq_rows,
			count);
		return;
	}

	bool have_group_counts = false;
	int64_t group_counts[64]{};
	static constexpr uint16_t kMaxSmallSumCache = 8;
	uint8_t sum_cache_cols[kMaxSmallSumCache]{};
	int64_t sum_cache_vals[kMaxSmallSumCache][64]{};
	uint8_t sum_cache_count = 0;

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const uint16_t agg_off = agg.offset;
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			{
				const int64_t *const src = chunk.int64_columns[agg.src_col_idx];
				const uint8_t *const nulls = chunk.nulls[agg.src_col_idx];
				int64_t acc[64]{};
				if (std::memchr(nulls, 1, chunk.count) == nullptr)
				{
					if (!have_group_counts)
					{
						for (uint16_t i = 0; i < count; ++i)
							++group_counts[canonical_row_indices[i]];
						have_group_counts = true;
					}
					if (row_indices == nullptr)
					{
						for (uint16_t i = 0; i < count; ++i)
							acc[canonical_row_indices[i]] += src[i];
					}
					else
					{
						for (uint16_t i = 0; i < count; ++i)
							acc[canonical_row_indices[i]] += src[row_indices[i]];
					}
					for (uint32_t g = 0; g < distinct_count; ++g)
					{
						if (group_counts[g] != 0)
						{
							uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
							AddInt64At(rp, agg_off, acc[g]);
							AddInt64At(rp, agg_off + 8, group_counts[g]);
						}
					}
					break;
				}
				int64_t cnt[64]{};
				if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (nulls[i] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						acc[g] += src[i];
						++cnt[g];
					}
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (nulls[r] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						acc[g] += src[r];
						++cnt[g];
					}
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
				{
					if (cnt[g] != 0)
					{
						uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
						AddInt64At(rp, agg_off, acc[g]);
						AddInt64At(rp, agg_off + 8, cnt[g]);
					}
				}
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			{
				const uint8_t *const nulls = chunk.nulls[agg.src_col_idx];
				if (chunk.has_wide128(agg.src_col_idx))
				{
					NumericWideInt acc[64]{};
					int64_t cnt[64]{};
					const NumericWideInt *const wsrc = chunk.wide128_slot_data(agg.src_col_idx);
					if (row_indices == nullptr)
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							if (nulls[i] != 0)
								continue;
							const uint32_t g = canonical_row_indices[i];
							acc[g] += wsrc[i];
							++cnt[g];
						}
					}
					else
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (nulls[r] != 0)
								continue;
							const uint32_t g = canonical_row_indices[i];
							acc[g] += wsrc[r];
							++cnt[g];
						}
					}
					for (uint32_t g = 0; g < distinct_count; ++g)
					{
						if (cnt[g] != 0)
						{
							uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
							AddWide128At(rp, agg_off, acc[g]);
							AddInt64At(rp, agg_off + 16, cnt[g]);
						}
					}
					break;
				}
				const int64_t *const src = chunk.int64_columns[agg.src_col_idx];
				if (std::memchr(nulls, 1, chunk.count) == nullptr)
				{
					if (!have_group_counts)
					{
						for (uint16_t i = 0; i < count; ++i)
							++group_counts[canonical_row_indices[i]];
						have_group_counts = true;
					}
					int8_t cached_slot = -1;
					for (uint8_t c = 0; c < sum_cache_count; ++c)
					{
						if (sum_cache_cols[c] == agg.src_col_idx)
						{
							cached_slot = static_cast<int8_t>(c);
							break;
						}
					}
					if (cached_slot >= 0)
					{
						const int64_t *cached = sum_cache_vals[cached_slot];
						for (uint32_t g = 0; g < distinct_count; ++g)
						{
							if (group_counts[g] != 0)
							{
								uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
								AddWide128At(rp, agg_off, WideIntFromInt64(cached[g]));
								AddInt64At(rp, agg_off + 16, group_counts[g]);
							}
						}
						break;
					}
					uint64_t fold = 0;
					if (row_indices == nullptr)
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							const int64_t v = src[i];
							fold |= static_cast<uint64_t>(v) ^ static_cast<uint64_t>(v >> 63);
						}
					}
					else
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							const int64_t v = src[row_indices[i]];
							fold |= static_cast<uint64_t>(v) ^ static_cast<uint64_t>(v >> 63);
						}
					}
					if (fold < (UINT64CONST(1) << 51))
					{
						int64_t acc64[64]{};
						if (row_indices == nullptr)
						{
							for (uint16_t i = 0; i < count; ++i)
								acc64[canonical_row_indices[i]] += src[i];
						}
						else
						{
							for (uint16_t i = 0; i < count; ++i)
								acc64[canonical_row_indices[i]] += src[row_indices[i]];
						}
						if (sum_cache_count < kMaxSmallSumCache)
						{
							sum_cache_cols[sum_cache_count] = agg.src_col_idx;
							std::memcpy(sum_cache_vals[sum_cache_count], acc64,
								static_cast<size_t>(distinct_count) * sizeof(int64_t));
							++sum_cache_count;
						}
						for (uint32_t g = 0; g < distinct_count; ++g)
						{
							if (group_counts[g] != 0)
							{
								uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
								AddWide128At(rp, agg_off, WideIntFromInt64(acc64[g]));
								AddInt64At(rp, agg_off + 16, group_counts[g]);
							}
						}
						break;
					}
					NumericWideInt acc[64]{};
					if (row_indices == nullptr)
					{
						for (uint16_t i = 0; i < count; ++i)
							acc[canonical_row_indices[i]] += WideIntFromInt64(src[i]);
					}
					else
					{
						for (uint16_t i = 0; i < count; ++i)
							acc[canonical_row_indices[i]] += WideIntFromInt64(src[row_indices[i]]);
					}
					for (uint32_t g = 0; g < distinct_count; ++g)
					{
						if (group_counts[g] != 0)
						{
							uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
							AddWide128At(rp, agg_off, acc[g]);
							AddInt64At(rp, agg_off + 16, group_counts[g]);
						}
					}
					break;
				}
				NumericWideInt acc[64]{};
				int64_t cnt[64]{};
				if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (nulls[i] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						acc[g] += WideIntFromInt64(src[i]);
						++cnt[g];
					}
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (nulls[r] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						acc[g] += WideIntFromInt64(src[r]);
						++cnt[g];
					}
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
				{
					if (cnt[g] != 0)
					{
						uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
						AddWide128At(rp, agg_off, acc[g]);
						AddInt64At(rp, agg_off + 16, cnt[g]);
					}
				}
				break;
			}
			case TdcAggKind::COUNT_STAR:
			{
				if (!have_group_counts)
				{
					for (uint16_t i = 0; i < count; ++i)
						++group_counts[canonical_row_indices[i]];
					have_group_counts = true;
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
					AddInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off, group_counts[g]);
				break;
			}
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
			{
				const uint8_t *const nulls = chunk.nulls[agg.src_col_idx];
				int64_t acc[64]{};
				if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
						acc[canonical_row_indices[i]] += (nulls[i] == 0 ? 1 : 0);
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
						acc[canonical_row_indices[i]] += (nulls[row_indices[i]] == 0 ? 1 : 0);
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
					AddInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off, acc[g]);
				break;
			}
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
			{
				const int64_t *const src = chunk.int64_columns[agg.src_col_idx];
				const uint8_t *const nulls = chunk.nulls[agg.src_col_idx];
				int64_t cur[64];
				for (uint32_t g = 0; g < distinct_count; ++g)
					cur[g] = ReadInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off);
				if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (nulls[i] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						const int64_t v = src[i];
						if (cur[g] == INT64_MAX || v < cur[g])
							cur[g] = v;
					}
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (nulls[r] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						const int64_t v = src[r];
						if (cur[g] == INT64_MAX || v < cur[g])
							cur[g] = v;
					}
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
					std::memcpy(tdc_base + static_cast<size_t>(g) * row_width + agg_off, &cur[g], sizeof(int64_t));
				break;
			}
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
			{
				const int64_t *const src = chunk.int64_columns[agg.src_col_idx];
				const uint8_t *const nulls = chunk.nulls[agg.src_col_idx];
				int64_t cur[64];
				for (uint32_t g = 0; g < distinct_count; ++g)
					cur[g] = ReadInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off);
				if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (nulls[i] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						const int64_t v = src[i];
						if (cur[g] == INT64_MIN || v > cur[g])
							cur[g] = v;
					}
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (nulls[r] != 0)
							continue;
						const uint32_t g = canonical_row_indices[i];
						const int64_t v = src[r];
						if (cur[g] == INT64_MIN || v > cur[g])
							cur[g] = v;
					}
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
					std::memcpy(tdc_base + static_cast<size_t>(g) * row_width + agg_off, &cur[g], sizeof(int64_t));
				break;
			}
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
				break;
		}
	}
}

void
CombineAggregates(const TupleDataLayout *layout,
                  uint8_t *dst_row,
                  const uint8_t *src_row,
                  TupleDataCollection *dst_tdc,
                  const TupleDataCollection *src_tdc)
{
	Assert(layout != nullptr && dst_row != nullptr && src_row != nullptr);

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
				AddInt64At(dst_row, agg.offset, ReadInt64At(src_row, agg.offset));
				AddInt64At(dst_row, agg.offset + 8, ReadInt64At(src_row, agg.offset + 8));
				break;
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
				AddInt64At(dst_row, agg.offset, ReadInt64At(src_row, agg.offset));
				break;
			case TdcAggKind::SUM_NUMERIC:
				AddWide128At(dst_row, agg.offset, ReadWide128At(src_row, agg.offset));
				AddInt64At(dst_row, agg.offset + 16, ReadInt64At(src_row, agg.offset + 16));
				break;
			case TdcAggKind::AVG_NUMERIC:
				AddWide128At(dst_row, agg.offset, ReadWide128At(src_row, agg.offset));
				AddInt64At(dst_row, agg.offset + 16, ReadInt64At(src_row, agg.offset + 16));
				break;
			case TdcAggKind::STDDEV_SAMP:
				CombineStddevSampAgg(dst_row, src_row, agg.offset);
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
			{
				const int64_t src = ReadInt64At(src_row, agg.offset);
				const int64_t dst = ReadInt64At(dst_row, agg.offset);
				if (src != INT64_MAX && (dst == INT64_MAX || src < dst))
					std::memcpy(dst_row + agg.offset, &src, sizeof(int64_t));
				break;
			}
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
			{
				const int64_t src = ReadInt64At(src_row, agg.offset);
				const int64_t dst = ReadInt64At(dst_row, agg.offset);
				if (src != INT64_MIN && (dst == INT64_MIN || src > dst))
					std::memcpy(dst_row + agg.offset, &src, sizeof(int64_t));
				break;
			}
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			{
				VecStringRef src_ref{};
				std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
				if (IsUninitializedStringAgg(src_ref))
					break;
				const char *src_ptr = VecStringRefDataPtr(
					src_ref,
					src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
				if (src_ref.len != 0 && src_ptr == nullptr)
					elog(ERROR, "pg_yaap: MIN/MAX STRING_REF combine missing source heap backing");
				UpdateStringMinMaxAgg(dst_tdc, dst_row, agg.offset, src_ptr, src_ref.len,
					agg.kind == TdcAggKind::MAX_STRING);
				break;
			}
		}
	}

	/* Suppress -Wunused-but-set-variable if asserts compiled out. */
	(void) layout;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
