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

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "functions/aggregate_function.hpp"
#include "tuple_data_ops.hpp"
#include "tuple_data_layout.hpp"
#include "parallel/pipeline/types.hpp"
#include "core/data_chunk.hpp"
#include "util/simd_dispatch.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include <cstring>
#include <cstdint>
#include <cmath>
#include <algorithm>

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

/* One input for the count word of a SUM / AVG state: a finite one is counted,
 * a special one only sets its flag. */
static inline void
AddDecimalSumCountAt(uint8_t *row_ptr, uint16_t offset, int64_t add_count, int64_t add_flags) noexcept
{
	int64_t word = ReadInt64At(row_ptr, offset);
	word = ((word & kDecSumCountMask) + add_count) | (word & kDecSumFlags) | add_flags;
	std::memcpy(row_ptr + offset, &word, sizeof(word));
}

/* Another state's count word merged into this one. */
static inline void
MergeDecimalSumCountAt(uint8_t *row_ptr, uint16_t offset, int64_t src_word) noexcept
{
	int64_t word = ReadInt64At(row_ptr, offset);
	word = ((word & kDecSumCountMask) + (src_word & kDecSumCountMask)) |
		   (word & kDecSumFlags) | (src_word & kDecSumFlags);
	std::memcpy(row_ptr + offset, &word, sizeof(word));
}

/* STDDEV_SAMP saw a special NUMERIC value: PostgreSQL's result is NaN. */
static inline void
MarkStddevSpecialAgg(uint8_t *row_ptr, uint16_t offset) noexcept
{
	int64_t count = ReadInt64At(row_ptr, offset);
	count += 1;
	double m2 = std::numeric_limits<double>::quiet_NaN();
	std::memcpy(row_ptr + offset, &count, sizeof(count));
	std::memcpy(row_ptr + offset + 16, &m2, sizeof(m2));
}

static inline uint64_t
HashWideIntValue(NumericWideInt value)
{
	if (WideIntFitsInt64(value))
		return static_cast<uint64_t>(static_cast<int64_t>(WideIntLow64(value)));
	return Mix64(WideIntLow64(value) ^ Mix64(static_cast<uint64_t>(WideIntHigh64(value))));
}

static inline uint64_t
HashFloat32CanonicalBits(float f) noexcept
{
	if (std::isnan(f))
		return UINT64_C(0x7fc00000);
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	if ((bits & 0x7FFFFFFFu) == 0u)
		return 0u;
	return static_cast<uint64_t>(bits);
}

static inline uint64_t
HashFloat64CanonicalBits(double d) noexcept
{
	if (std::isnan(d))
		return UINT64_C(0x7ff8000000000000);
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	if ((bits & UINT64_C(0x7FFFFFFFFFFFFFFF)) == 0u)
		return 0u;
	return bits;
}

static inline bool
Float32EqualPg(float a, float b) noexcept
{
	return (std::isnan(a) && std::isnan(b)) || a == b;
}

static inline bool
Float64EqualPg(double a, double b) noexcept
{
	return (std::isnan(a) && std::isnan(b)) || a == b;
}

static inline int64_t
ReadChunkSignedInt64(const PipelineChunk &chunk,
                     uint16_t slot,
                     uint16_t row_idx,
                     yaap::core::PhysicalType phys) noexcept
{
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
			return static_cast<int64_t>(chunk.get_uint8(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT16:
			return static_cast<int64_t>(chunk.get_int16(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT32:
			return static_cast<int64_t>(chunk.get_int32(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::UINT32:
			return static_cast<int64_t>(chunk.get_uint32(static_cast<uint8_t>(slot), row_idx));
		case yaap::core::PhysicalType::INT64:
		default:
			return chunk.get_int64(static_cast<uint8_t>(slot), row_idx);
	}
}

static inline NumericWideInt
ReadChunkWideInt(const PipelineChunk &chunk,
                 uint16_t slot,
                 uint16_t row_idx,
                 yaap::core::PhysicalType phys) noexcept
{
	if (yaap::core::CanonicalBankType(phys) == yaap::core::PhysicalType::INT128)
		return chunk.get_int128(static_cast<uint8_t>(slot), row_idx);
	return WideIntFromInt64(ReadChunkSignedInt64(chunk, slot, row_idx, phys));
}

/*
 * A SUM / AVG / STDDEV input read in the 128-bit bank: a DECIMAL of the 64-bit
 * bank keeps -Infinity / Infinity / NaN instead of becoming a huge number.
 */
static inline NumericWideInt
ReadChunkDecimal(const PipelineChunk &chunk,
                 uint16_t slot,
                 uint16_t row_idx,
                 yaap::core::PhysicalType phys) noexcept
{
	if (yaap::core::CanonicalBankType(phys) == yaap::core::PhysicalType::INT128)
		return chunk.get_int128(static_cast<uint8_t>(slot), row_idx);
	return yaap::core::DecimalWiden(ReadChunkSignedInt64(chunk, slot, row_idx, phys));
}

static inline void
WriteChunkFromSignedInt64(PipelineChunk &chunk,
                           uint16_t slot,
                           uint16_t row_idx,
                           yaap::core::PhysicalType phys,
                           int64_t val)
{
	const uint8_t s = static_cast<uint8_t>(slot);
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
			chunk.uint8_columns[s][row_idx] = static_cast<uint8_t>(val);
			break;
		case yaap::core::PhysicalType::INT16:
			chunk.int16_columns[s][row_idx] = static_cast<int16_t>(val);
			break;
		case yaap::core::PhysicalType::INT32:
			chunk.int32_columns[s][row_idx] = static_cast<int32_t>(val);
			break;
		case yaap::core::PhysicalType::UINT32:
			chunk.uint32_columns[s][row_idx] = static_cast<uint32_t>(val);
			break;
		case yaap::core::PhysicalType::INT64:
		default:
			chunk.int64_columns[s][row_idx] = val;
			break;
	}
}

static inline void
UpdateWideMinMaxAgg(uint8_t *row_ptr, uint16_t offset, NumericWideInt val, bool is_max) noexcept
{
	int64_t has_val = 0;
	std::memcpy(&has_val, row_ptr + offset + 16, sizeof(has_val));
	if (has_val == 0)
	{
		std::memcpy(row_ptr + offset, &val, sizeof(val));
		has_val = 1;
		std::memcpy(row_ptr + offset + 16, &has_val, sizeof(has_val));
		return;
	}
	const NumericWideInt cur = ReadWide128At(row_ptr, offset);
	if (is_max ? (val > cur) : (val < cur))
		std::memcpy(row_ptr + offset, &val, sizeof(val));
}

static inline bool
TdcLayoutNeedsDirectAggUpdate(const TupleDataLayout *layout)
{
	if (TdcLayoutHasStringAgg(layout))
		return true;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggKind k = layout->aggregates[a].kind;
		if (k == TdcAggKind::STDDEV_SAMP ||
			k == TdcAggKind::MIN_INT128 ||
			k == TdcAggKind::MAX_INT128 ||
			k == TdcAggKind::GENERIC_CALLBACK)
			return true;
	}
	return false;
}

static inline void
UpdateStddevSampAgg(uint8_t *row_ptr, uint16_t offset, double x, bool special = false)
{
	if (special)
	{
		MarkStddevSpecialAgg(row_ptr, offset);
		return;
	}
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

static inline bool
LayoutHasFloatColumns(const TupleDataLayout *layout)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::FLOAT32 ||
			layout->columns[i].kind == TdcColumnKind::FLOAT64)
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
	return yaap::adapter::postgres::PgEdgeCodec::CompareTextDefaultCollation(a, alen, b, blen);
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

static inline const yaap::core::AggregateFunction *
ResolveGenericCallbackAggOrError(const TdcAggregateDesc &agg)
{
	const auto *fn = yaap::core::AggregateRegistry::Instance().ResolveByHash(agg.agg_hash);
	if (unlikely(fn == nullptr || !fn->is_generic_callback ||
				 fn->init_state == nullptr || fn->update == nullptr ||
				 fn->combine == nullptr || fn->finalize == nullptr))
		elog(ERROR, "pg_yaap: missing generic aggregate callback for hash %llu",
			 static_cast<unsigned long long>(agg.agg_hash));
	return fn;
}

static inline void
UpdateGenericCallbackFromChunkSlot(const yaap::core::AggregateFunction *fn,
                                   uint8_t *state,
                                   const PipelineChunk &chunk,
                                   uint16_t col_idx,
                                   uint16_t row_idx,
                                   yaap::core::PhysicalType phys)
{
	Assert(col_idx < kDataChunkMaxSlots);
	if (chunk.is_null(col_idx, row_idx))
	{
		fn->update(state, nullptr, true);
		return;
	}
	switch (yaap::core::CanonicalBankType(phys))
	{
		case yaap::core::PhysicalType::INT8:
		{
			const uint8_t v = chunk.get_uint8(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT16:
		{
			const int16_t v = chunk.get_int16(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT32:
		{
			const int32_t v = chunk.get_int32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::UINT32:
		{
			const uint32_t v = chunk.get_uint32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT64:
		{
			const int64_t v = chunk.get_int64(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::INT128:
		{
			const NumericWideInt v = chunk.get_int128(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::FLOAT32:
		{
			const float v = chunk.get_float32(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		case yaap::core::PhysicalType::FLOAT64:
		{
			const double v = chunk.get_double(col_idx, row_idx);
			fn->update(state, &v, false);
			break;
		}
		default:
			elog(ERROR, "pg_yaap: unsupported generic aggregate input bank %u",
				 static_cast<unsigned>(phys));
	}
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
				if (chunk.is_null(agg.src_col_idx, row_idx))
					break;
				delta.values[a] += ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
				delta.counts[a] += 1;
				break;
			case TdcAggKind::SUM_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.is_null(agg.src_col_idx, row_idx))
					break;
				if (yaap::core::CanonicalBankType(agg.input_phys) == yaap::core::PhysicalType::INT128)
				{
					AddWide128At(delta.row_ptr, agg.offset, chunk.get_int128(agg.src_col_idx, row_idx));
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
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
				if (!chunk.is_null(agg.src_col_idx, row_idx))
					delta.values[a] += 1;
				break;
			case TdcAggKind::AVG_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.is_null(agg.src_col_idx, row_idx))
					break;
				if (yaap::core::CanonicalBankType(agg.input_phys) == yaap::core::PhysicalType::INT128)
				{
					AddWide128At(delta.row_ptr, agg.offset, chunk.get_int128(agg.src_col_idx, row_idx));
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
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
				if (chunk.is_null(agg.src_col_idx, row_idx))
					break;
				const int64_t value = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
				if (delta.counts[a] == 0 || value < delta.values[a])
					delta.values[a] = value;
				delta.counts[a] = 1;
				break;
			}
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
			{
				Assert(agg.src_col_idx < kDataChunkMaxSlots);
				if (chunk.is_null(agg.src_col_idx, row_idx))
					break;
				const int64_t value = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
				if (delta.counts[a] == 0 || value > delta.values[a])
					delta.values[a] = value;
				delta.counts[a] = 1;
				break;
			}
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::GENERIC_CALLBACK:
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
			case TdcAggKind::MAX_INT64:
				if (delta.counts[a] != 0)
				{
					const int64_t has_val = ReadInt64At(delta.row_ptr, agg.offset + 8);
					const int64_t current = ReadInt64At(delta.row_ptr, agg.offset);
					const bool take = (has_val == 0) ||
						(agg.kind == TdcAggKind::MAX_INT64
							? (delta.values[a] > current)
							: (delta.values[a] < current));
					if (take)
					{
						const int64_t one = 1;
						std::memcpy(delta.row_ptr + agg.offset, &delta.values[a], sizeof(int64_t));
						std::memcpy(delta.row_ptr + agg.offset + 8, &one, sizeof(int64_t));
					}
				}
				break;
			case TdcAggKind::MIN_NUMERIC:
				if (delta.counts[a] != 0)
				{
					int64_t current = ReadInt64At(delta.row_ptr, agg.offset);
					if (current == INT64_MAX || delta.values[a] < current)
						std::memcpy(delta.row_ptr + agg.offset, &delta.values[a], sizeof(int64_t));
				}
				break;
			case TdcAggKind::MAX_NUMERIC:
				if (delta.counts[a] != 0)
				{
					int64_t current = ReadInt64At(delta.row_ptr, agg.offset);
					if (current == INT64_MIN || delta.values[a] > current)
						std::memcpy(delta.row_ptr + agg.offset, &delta.values[a], sizeof(int64_t));
				}
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::GENERIC_CALLBACK:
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

void
InitAggregateRowStates(const TupleDataLayout *layout, uint8_t *row_ptr)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			std::memset(row_ptr + agg.offset, 0, 16);
		}
		else if (agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			const int64_t init_min = INT64_MAX;
			std::memcpy(row_ptr + agg.offset, &init_min, sizeof(int64_t));
		}
		else if (agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t init_max = INT64_MIN;
			std::memcpy(row_ptr + agg.offset, &init_max, sizeof(int64_t));
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			const VecStringRef init_str{0, kTdcMinMaxStringEmptyOffset, 0};
			std::memcpy(row_ptr + agg.offset, &init_str, sizeof(init_str));
		}
		else if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			const auto *fn = ResolveGenericCallbackAggOrError(agg);
			fn->init_state(row_ptr + agg.offset);
		}
	}
}

void
UpdateGenericCallbackAgg(const TdcAggregateDesc &agg,
                         uint8_t *row_ptr,
                         const PipelineChunk &chunk,
                         uint16_t row_idx)
{
	const auto *fn = ResolveGenericCallbackAggOrError(agg);
	UpdateGenericCallbackFromChunkSlot(fn, row_ptr + agg.offset, chunk, agg.src_col_idx, row_idx, agg.input_phys);
}

void
GatherGenericCallbackAgg(const TdcAggregateDesc &agg,
                         const uint8_t *row_ptr,
                         PipelineChunk &chunk,
                         uint16_t out_col,
                         uint16_t row_idx)
{
	const auto *fn = ResolveGenericCallbackAggOrError(agg);
	alignas(16) uint8_t out_buf[16]{};
	const bool is_valid = fn->finalize(row_ptr + agg.offset, out_buf);
	const yaap::core::PhysicalType bank = yaap::core::CanonicalBankType(agg.output_phys);
	if (!is_valid)
	{
		chunk.set_null(out_col, row_idx);
		switch (bank)
		{
			case yaap::core::PhysicalType::INT8:    chunk.uint8_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT16:   chunk.int16_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT32:   chunk.int32_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::UINT32:  chunk.uint32_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT64:   chunk.int64_columns[out_col][row_idx] = 0; break;
			case yaap::core::PhysicalType::INT128:  chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0); break;
			case yaap::core::PhysicalType::FLOAT32: chunk.float32_columns[out_col][row_idx] = 0.0f; break;
			case yaap::core::PhysicalType::FLOAT64: chunk.double_columns[out_col][row_idx] = 0.0; break;
			default: break;
		}
		return;
	}
	chunk.set_valid(out_col, row_idx);
	switch (bank)
	{
		case yaap::core::PhysicalType::INT8:
			std::memcpy(&chunk.uint8_columns[out_col][row_idx], out_buf, sizeof(uint8_t));
			break;
		case yaap::core::PhysicalType::INT16:
			std::memcpy(&chunk.int16_columns[out_col][row_idx], out_buf, sizeof(int16_t));
			break;
		case yaap::core::PhysicalType::INT32:
			std::memcpy(&chunk.int32_columns[out_col][row_idx], out_buf, sizeof(int32_t));
			break;
		case yaap::core::PhysicalType::UINT32:
			std::memcpy(&chunk.uint32_columns[out_col][row_idx], out_buf, sizeof(uint32_t));
			break;
		case yaap::core::PhysicalType::INT64:
			std::memcpy(&chunk.int64_columns[out_col][row_idx], out_buf, sizeof(int64_t));
			break;
		case yaap::core::PhysicalType::INT128:
			std::memcpy(&chunk.int128_columns[out_col][row_idx], out_buf, sizeof(NumericWideInt));
			break;
		case yaap::core::PhysicalType::FLOAT32:
			std::memcpy(&chunk.float32_columns[out_col][row_idx], out_buf, sizeof(float));
			break;
		case yaap::core::PhysicalType::FLOAT64:
			std::memcpy(&chunk.double_columns[out_col][row_idx], out_buf, sizeof(double));
			break;
		default:
			elog(ERROR, "pg_yaap: unsupported generic aggregate output bank %u",
				 static_cast<unsigned>(bank));
	}
}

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
			case TdcColumnKind::UINT8:
			{
				uint8_t v = chunk.get_uint8(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v = chunk.get_int16(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v = chunk.get_int32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v = chunk.get_uint32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v = chunk.get_int64(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v = chunk.get_int128(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v = chunk.get_float32(col.src_col_idx, row_idx);
				std::memcpy(row_ptr + col.offset, &v, sizeof(v));
				break;
			}
			case TdcColumnKind::FLOAT64:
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
	InitAggregateRowStates(layout, row_ptr);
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
		else if (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			/* A special value is the state's flag, as if it had been summed. */
			NumericWideInt v = WideIntFromInt64(0);
			int64_t word = 0;
			if (!is_null)
			{
				v = chunk.get_int128(agg_chunk_base + a, row_idx);
				const int64_t flag = DecimalSumFlagOf(v);
				if (flag != 0)
					v = WideIntFromInt64(0);
				word = 1 | flag;
			}
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &word, sizeof(word));
		}
		else if (agg.kind == TdcAggKind::STDDEV_SAMP)
		{
			const int64_t cnt = is_null ? 0 : 1;
			NumericWideInt raw = WideIntFromInt64(0);
			if (!is_null)
				raw = chunk.get_int128(agg_chunk_base + a, row_idx);
			const double mean = (is_null || !yaap::core::IsDecimalSpecial(raw))
				? static_cast<double>(raw)
				: std::numeric_limits<double>::quiet_NaN();
			const double m2 = 0.0;
			std::memcpy(row_ptr + agg.offset, &cnt, sizeof(cnt));
			std::memcpy(row_ptr + agg.offset + 8, &mean, sizeof(mean));
			std::memcpy(row_ptr + agg.offset + 16, &m2, sizeof(m2));
		}
		else if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			const NumericWideInt v = is_null ? WideIntFromInt64(0) : chunk.get_int128(agg_chunk_base + a, row_idx);
			const int64_t has_val = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 16, &has_val, sizeof(has_val));
		}
		else if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			const int64_t v = is_null
				? 0
				: ReadChunkSignedInt64(chunk, agg_chunk_base + a, row_idx, agg.output_phys);
			const int64_t has_val = is_null ? 0 : 1;
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
			std::memcpy(row_ptr + agg.offset + 8, &has_val, sizeof(has_val));
		}
		else if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = is_null
				? (agg.kind == TdcAggKind::MIN_NUMERIC ? INT64_MAX : INT64_MIN)
				: chunk.get_int64(agg_chunk_base + a, row_idx);
			std::memcpy(row_ptr + agg.offset, &v, sizeof(v));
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
		else if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			const auto *fn = ResolveGenericCallbackAggOrError(agg);
			fn->init_state(row_ptr + agg.offset);
			UpdateGenericCallbackFromChunkSlot(
				fn, row_ptr + agg.offset, chunk, agg_chunk_base + a, row_idx, agg.output_phys);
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
			chunk.set_null(dst_col, row_idx);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:      chunk.uint8_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT16:      chunk.int16_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT32:      chunk.int32_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::UINT32:     chunk.uint32_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT64:      chunk.int64_columns[dst_col][row_idx] = 0; break;
				case TdcColumnKind::INT128:     chunk.int128_columns[dst_col][row_idx] = WideIntFromInt64(0); break;
				case TdcColumnKind::FLOAT32:    chunk.float32_columns[dst_col][row_idx] = 0.0f; break;
				case TdcColumnKind::FLOAT64:    chunk.double_columns[dst_col][row_idx] = 0.0; break;
				case TdcColumnKind::STRING_REF: chunk.string_columns[dst_col][row_idx] = VecStringRef{0, 0, 0}; break;
			}
			continue;
		}
		chunk.set_valid(dst_col, row_idx);

		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint8_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int16_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint32_columns[dst_col][row_idx] = v;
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
				chunk.int128_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.float32_columns[dst_col][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT64:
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
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::SUM_NUMERIC)
		{
			NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				if (DecimalSumHasSpecial(count))
				{
					sum = DecimalSumSpecialResult(count);
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					sum = DecimalSumFiniteResult(sum);
				}
				chunk.int128_columns[out_col][row_idx] = sum;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::AVG_NUMERIC)
		{
			const NumericWideInt sum = ReadWide128At(row_ptr, agg.offset);
			const int64_t count = ReadInt64At(row_ptr, agg.offset + 16);
			if (count != 0)
			{
				NumericWideInt widened = WideIntFromInt64(0);
				if (DecimalSumHasSpecial(count))
				{
					widened = DecimalSumSpecialResult(count);
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					widened = DecimalSumAverage(sum, DecimalSumCount(count), kAvgNumericScaleFactor);
				}
				chunk.int128_columns[out_col][row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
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
				NumericWideInt widened = WideIntFromInt64(0);
				if (std::isnan(m2))
				{
					/* A special input: PostgreSQL's stddev is NaN. */
					widened = yaap::core::kDecimalNaN;
					chunk.set_dec_may_have_special(out_col);
				}
				else
				{
					const double var = (m2 > 0.0 ? m2 : 0.0) / static_cast<double>(count - 1);
					const double stddev = std::sqrt(var);
					const double scaled_val = stddev * static_cast<double>(kAvgNumericScaleFactor);
					widened = static_cast<NumericWideInt>(scaled_val + 0.5);
				}
				chunk.int128_columns[out_col][row_idx] = widened;
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			const int64_t has_val = ReadInt64At(row_ptr, agg.offset + 16);
			if (has_val != 0)
			{
				const NumericWideInt v = ReadWide128At(row_ptr, agg.offset);
				chunk.int128_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			const int64_t has_val = ReadInt64At(row_ptr, agg.offset + 8);
			if (has_val == 0)
			{
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const int64_t v = ReadInt64At(row_ptr, agg.offset);
				WriteChunkFromSignedInt64(chunk, out_col, row_idx, agg.output_phys, v);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MAX)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			const int64_t v = ReadInt64At(row_ptr, agg.offset);
			if (v == INT64_MIN)
			{
				chunk.int64_columns[out_col][row_idx] = 0;
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				chunk.int64_columns[out_col][row_idx] = v;
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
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
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const char *ptr = VecStringRefDataPtr(ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					elog(ERROR, "pg_yaap: MIN/MAX STRING_REF gather missing backing storage");
				chunk.string_columns[out_col][row_idx] =
					chunk.store_string_bytes(ptr, ref.len);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			GatherGenericCallbackAgg(agg, row_ptr, chunk, out_col, row_idx);
			continue;
		}

		int64_t v;
		std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
		chunk.int64_columns[out_col][row_idx] = v;
		chunk.set_valid(out_col, row_idx);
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
			case TdcColumnKind::UINT8:
				return HashSingleGroupInt64Value(static_cast<int64_t>(chunk.get_uint8(col.src_col_idx, row_idx)));
			case TdcColumnKind::INT16:
				return HashSingleGroupInt32Value(static_cast<int32_t>(static_cast<uint16_t>(chunk.get_int16(col.src_col_idx, row_idx))));
			case TdcColumnKind::INT32:
				return HashSingleGroupInt32Value(chunk.get_int32(col.src_col_idx, row_idx));
			case TdcColumnKind::UINT32:
				return HashSingleGroupInt32Value(static_cast<int32_t>(chunk.get_uint32(col.src_col_idx, row_idx)));
			case TdcColumnKind::INT64:
				return HashSingleGroupInt64Value(chunk.get_int64(col.src_col_idx, row_idx));
			case TdcColumnKind::INT128:
				return HashSingleGroupInt64Value(static_cast<int64_t>(HashWideIntValue(chunk.get_int128(col.src_col_idx, row_idx))));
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
				case TdcColumnKind::UINT8:
					value = static_cast<uint64_t>(chunk.get_uint8(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT16:
					value = static_cast<uint16_t>(chunk.get_int16(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT32:
					value = static_cast<uint32_t>(chunk.get_int32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::UINT32:
					value = static_cast<uint64_t>(chunk.get_uint32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT64:
					value = static_cast<uint64_t>(chunk.get_int64(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::INT128:
					value = HashWideIntValue(chunk.get_int128(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::FLOAT32:
					value = HashFloat32CanonicalBits(chunk.get_float32(col.src_col_idx, row_idx));
					break;
				case TdcColumnKind::FLOAT64:
					value = HashFloat64CanonicalBits(chunk.get_double(col.src_col_idx, row_idx));
					break;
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

static inline uint64_t
HashSingleU64(uint64_t value) noexcept
{
	return Mix64(HashCombine(HashStart(), value, 0) ^ uint64_t{1});
}

static inline uint64_t
HashStringValue(const VecStringRef &ref, const char *arena_base, uint16_t /*col_idx*/)
{
	if (ref.len == 0)
		return HashStringBytes(ref, nullptr);
	const char *ptr = VecStringRefDataPtr(ref, arena_base);
	if (ptr == nullptr)
		elog(ERROR, "pg_yaap: STRING_REF chunk hashing missing arena backing");
	return HashStringBytes(ref, ptr);
}

template <typename T, typename ExtractFn>
static inline void
HashSingleFlatColLoop(const T *__restrict data,
					  uint16_t logical_n,
					  bool dense,
					  const uint16_t *__restrict sel,
					  uint64_t *__restrict out_hashes,
					  ExtractFn &&extract) noexcept
{
	if (dense)
	{
		for (uint16_t r = 0; r < logical_n; ++r)
			out_hashes[r] = HashSingleU64(extract(data[r]));
	}
	else
	{
		for (uint16_t s = 0; s < logical_n; ++s)
			out_hashes[s] = HashSingleU64(extract(data[sel[s]]));
	}
}

template <typename T0, typename T1, typename Ext0, typename Ext1>
static inline void
HashPairFlatColLoop(const T0 *__restrict d0,
					const T1 *__restrict d1,
					uint16_t logical_n,
					bool dense,
					const uint16_t *__restrict sel,
					uint64_t *__restrict out_hashes,
					Ext0 &&ext0,
					Ext1 &&ext1) noexcept
{
	if (dense)
	{
		for (uint16_t r = 0; r < logical_n; ++r)
		{
			uint64_t h = HashStart();
			h = HashCombine(h, ext0(d0[r]), 0);
			h = HashCombine(h, ext1(d1[r]), 1);
			out_hashes[r] = Mix64(h ^ uint64_t{2});
		}
	}
	else
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t r = sel[s];
			uint64_t h = HashStart();
			h = HashCombine(h, ext0(d0[r]), 0);
			h = HashCombine(h, ext1(d1[r]), 1);
			out_hashes[s] = Mix64(h ^ uint64_t{2});
		}
	}
}

YAAP_SIMD_HOT_FN void
HashSingleDenseI32Hot(const int32_t *__restrict d, uint16_t n, uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashSingleU64(static_cast<uint32_t>(d[r]));
}

YAAP_SIMD_HOT_FN void
HashSingleDenseI64Hot(const int64_t *__restrict d, uint16_t n, uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashSingleU64(static_cast<uint64_t>(d[r]));
}

YAAP_SIMD_HOT_FN void
HashPairDenseI32Hot(const int32_t *__restrict d0,
					const int32_t *__restrict d1,
					uint16_t n,
					uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = HashPairGroupInt32Values(d0[r], d1[r]);
}

YAAP_SIMD_HOT_FN void
HashPairDenseI64Hot(const int64_t *__restrict d0,
					const int64_t *__restrict d1,
					uint16_t n,
					uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
	{
		uint64_t h = HashStart();
		h = HashCombine(h, static_cast<uint64_t>(d0[r]), 0);
		h = HashCombine(h, static_cast<uint64_t>(d1[r]), 1);
		out[r] = Mix64(h ^ uint64_t{2});
	}
}

YAAP_SIMD_HOT_FN void
HashCombineDenseI32Hot(const int32_t *__restrict d,
					   uint16_t n,
					   uint64_t col_salt,
					   uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = Mix64(out[r] ^ Mix64(static_cast<uint32_t>(d[r]) + col_salt));
}

YAAP_SIMD_HOT_FN void
HashCombineDenseI64Hot(const int64_t *__restrict d,
					   uint16_t n,
					   uint64_t col_salt,
					   uint64_t *__restrict out) noexcept
{
	for (uint16_t r = 0; r < n; ++r)
		out[r] = Mix64(out[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
}

template <typename ExtFn>
static inline void
HashColumnWithNulls(uint16_t logical_n,
					bool dense,
					const uint16_t *__restrict sel,
					const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict validity,
					uint64_t col_salt,
					uint64_t *__restrict out_hashes,
					ExtFn &&extract_val)
{
	static constexpr uint64_t kNullSentinel = UINT64CONST(0x9e3779b97f4a7c15);
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row = dense ? s : sel[s];
		const uint64_t val = validity->row_is_null(row) ? kNullSentinel : extract_val(row);
		out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
	}
}

template <typename ExtFn>
static inline void
HashDictionaryColumnLoop(uint16_t logical_n,
						 bool dense,
						 const uint16_t *__restrict sel,
						 const uint16_t *__restrict dict_idx,
						 const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict validity,
						 bool has_nulls,
						 uint64_t col_salt,
						 uint64_t *__restrict out_hashes,
						 ExtFn &&extract_src_val)
{
	static constexpr uint64_t kNullSentinel = UINT64CONST(0x9e3779b97f4a7c15);
	if (has_nulls)
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row = dense ? s : sel[s];
			const uint16_t src_row = dict_idx[row];
			const uint64_t val = validity->row_is_null(src_row) ? kNullSentinel : extract_src_val(src_row);
			out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
		}
		return;
	}
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row = dense ? s : sel[s];
		const uint64_t val = extract_src_val(dict_idx[row]);
		out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(val + col_salt));
	}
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

	/* Fast fused 1-column flat no-null paths across all 9 TdcColumnKinds. */
	if (ncols == 1)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const uint8_t s0 = static_cast<uint8_t>(col0.src_col_idx);
		const ColumnVectorView v0 = chunk.vector_view(s0, TdcKindToPhysicalType(col0.kind));
		const bool has_nulls = check_nulls && v0.validity != nullptr && v0.validity->has_any_null(chunk.count);
		if (v0.encoding == VecEncodingKind::FLAT && v0.flat_data != nullptr && !has_nulls)
		{
			switch (col0.kind)
			{
				case TdcColumnKind::UINT8:
					HashSingleFlatColLoop(static_cast<const uint8_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](uint8_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT16:
					HashSingleFlatColLoop(static_cast<const int16_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](int16_t v) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(v)); });
					return;
				case TdcColumnKind::INT32:
					if (dense)
						HashSingleDenseI32Hot(static_cast<const int32_t *>(v0.flat_data), logical_n, out_hashes);
					else
						HashSingleFlatColLoop(static_cast<const int32_t *>(v0.flat_data), logical_n, false, sel, out_hashes,
							[](int32_t v) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(v)); });
					return;
				case TdcColumnKind::UINT32:
					HashSingleFlatColLoop(static_cast<const uint32_t *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](uint32_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT64:
					if (dense)
						HashSingleDenseI64Hot(static_cast<const int64_t *>(v0.flat_data), logical_n, out_hashes);
					else
						HashSingleFlatColLoop(static_cast<const int64_t *>(v0.flat_data), logical_n, false, sel, out_hashes,
							[](int64_t v) noexcept { return static_cast<uint64_t>(v); });
					return;
				case TdcColumnKind::INT128:
					HashSingleFlatColLoop(static_cast<const NumericWideInt *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](const NumericWideInt &v) noexcept { return HashWideIntValue(v); });
					return;
				case TdcColumnKind::FLOAT32:
					HashSingleFlatColLoop(static_cast<const float *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](float v) noexcept { return HashFloat32CanonicalBits(v); });
					return;
				case TdcColumnKind::FLOAT64:
					HashSingleFlatColLoop(static_cast<const double *>(v0.flat_data), logical_n, dense, sel, out_hashes,
						[](double v) noexcept { return HashFloat64CanonicalBits(v); });
					return;
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict data = static_cast<const VecStringRef *>(v0.flat_data);
					const char *arena_base = v0.string_arena_base;
					HashSingleFlatColLoop(data, logical_n, dense, sel, out_hashes,
						[arena_base](const VecStringRef &v) { return HashStringValue(v, arena_base, 0); });
					return;
				}
			}
		}
	}
	else if (ncols == 2)
	{
		const TdcColumnDesc &c0 = layout->columns[0];
		const TdcColumnDesc &c1 = layout->columns[1];
		const uint8_t s0 = static_cast<uint8_t>(c0.src_col_idx);
		const uint8_t s1 = static_cast<uint8_t>(c1.src_col_idx);
		const ColumnVectorView v0 = chunk.vector_view(s0, TdcKindToPhysicalType(c0.kind));
		const ColumnVectorView v1 = chunk.vector_view(s1, TdcKindToPhysicalType(c1.kind));
		const bool n0 = check_nulls && v0.validity != nullptr && v0.validity->has_any_null(chunk.count);
		const bool n1 = check_nulls && v1.validity != nullptr && v1.validity->has_any_null(chunk.count);
		if (v0.encoding == VecEncodingKind::FLAT && v1.encoding == VecEncodingKind::FLAT &&
			v0.flat_data != nullptr && v1.flat_data != nullptr && !n0 && !n1)
		{
			auto ext_u8  = [](uint8_t v) noexcept { return static_cast<uint64_t>(v); };
			auto ext_i16 = [](int16_t v) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(v)); };
			auto ext_i32 = [](int32_t v) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(v)); };
			auto ext_i64 = [](int64_t v) noexcept { return static_cast<uint64_t>(v); };

			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT32)
			{
				if (dense)
					HashPairDenseI32Hot(static_cast<const int32_t *>(v0.flat_data),
										static_cast<const int32_t *>(v1.flat_data), logical_n, out_hashes);
				else
					HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
										static_cast<const int32_t *>(v1.flat_data),
										logical_n, false, sel, out_hashes, ext_i32, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT64 && c1.kind == TdcColumnKind::INT64)
			{
				if (dense)
					HashPairDenseI64Hot(static_cast<const int64_t *>(v0.flat_data),
										static_cast<const int64_t *>(v1.flat_data), logical_n, out_hashes);
				else
					HashPairFlatColLoop(static_cast<const int64_t *>(v0.flat_data),
										static_cast<const int64_t *>(v1.flat_data),
										logical_n, false, sel, out_hashes, ext_i64, ext_i64);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT64)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const int64_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_i64);
				return;
			}
			if (c0.kind == TdcColumnKind::INT64 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const int64_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i64, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::UINT8 && c1.kind == TdcColumnKind::UINT8)
			{
				HashPairFlatColLoop(static_cast<const uint8_t *>(v0.flat_data),
									static_cast<const uint8_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_u8, ext_u8);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::UINT8)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const uint8_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_u8);
				return;
			}
			if (c0.kind == TdcColumnKind::UINT8 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const uint8_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_u8, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT16 && c1.kind == TdcColumnKind::INT32)
			{
				HashPairFlatColLoop(static_cast<const int16_t *>(v0.flat_data),
									static_cast<const int32_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i16, ext_i32);
				return;
			}
			if (c0.kind == TdcColumnKind::INT32 && c1.kind == TdcColumnKind::INT16)
			{
				HashPairFlatColLoop(static_cast<const int32_t *>(v0.flat_data),
									static_cast<const int16_t *>(v1.flat_data),
									logical_n, dense, sel, out_hashes, ext_i32, ext_i16);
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

		const ColumnVectorView view = chunk.vector_view(slot, TdcKindToPhysicalType(col.kind));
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
					case TdcColumnKind::UINT8:      cval = static_cast<uint64_t>(view.constant->val.u8); break;
					case TdcColumnKind::INT16:      cval = static_cast<uint16_t>(view.constant->val.i16); break;
					case TdcColumnKind::INT32:      cval = static_cast<uint32_t>(view.constant->val.i32); break;
					case TdcColumnKind::UINT32:     cval = static_cast<uint64_t>(view.constant->val.u32); break;
					case TdcColumnKind::INT64:      cval = static_cast<uint64_t>(view.constant->val.i64); break;
					case TdcColumnKind::INT128:     cval = HashWideIntValue(view.constant->val.i128); break;
					case TdcColumnKind::FLOAT32:    cval = HashFloat32CanonicalBits(view.constant->val.f32); break;
					case TdcColumnKind::FLOAT64:    cval = HashFloat64CanonicalBits(view.constant->val.f64); break;
					case TdcColumnKind::STRING_REF: cval = HashStringValue(view.constant->val.str, view.string_arena_base, i); break;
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
			!(view.source_slot != slot &&
			  (chunk.is_constant(view.source_slot) || chunk.dict[view.source_slot].active)))
		{
			uint64_t dict_mixed[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint16_t dsize = view.dict_size;
			const auto *__restrict dvm = check_nulls ? view.validity : nullptr;
			const bool dict_has_nulls = (dvm != nullptr && dvm->has_any_null(dsize));
			const uint64_t null_mixed = Mix64(UINT64CONST(0x9e3779b97f4a7c15) + col_salt);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict dvals = static_cast<const uint8_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict dvals = static_cast<const int16_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(static_cast<uint16_t>(dvals[d])) + col_salt);
					break;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict dvals = static_cast<const int32_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint32_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict dvals = static_cast<const uint32_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict dvals = static_cast<const int64_t *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(static_cast<uint64_t>(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict dvals = static_cast<const NumericWideInt *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashWideIntValue(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict dvals = static_cast<const float *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashFloat32CanonicalBits(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict dvals = static_cast<const double *>(view.flat_data);
					for (uint16_t d = 0; d < dsize; ++d)
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashFloat64CanonicalBits(dvals[d]) + col_salt);
					break;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict dvals = static_cast<const VecStringRef *>(view.flat_data);
					const char *__restrict arena = view.string_arena_base;
					for (uint16_t d = 0; d < dsize; ++d)
					{
						dict_mixed[d] = (dict_has_nulls && dvm->row_is_null(d))
							? null_mixed
							: Mix64(HashStringValue(dvals[d], arena, i) + col_salt);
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
			view.validity != nullptr &&
			view.validity->has_any_null(chunk.count);
		if (view.encoding == VecEncodingKind::FLAT && view.flat_data != nullptr && !col_has_nulls)
		{
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint16_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint16_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					if (dense)
						HashCombineDenseI32Hot(d, logical_n, col_salt, out_hashes);
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint32_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(static_cast<uint64_t>(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					if (dense)
						HashCombineDenseI64Hot(d, logical_n, col_salt, out_hashes);
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(static_cast<uint64_t>(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashWideIntValue(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashWideIntValue(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashFloat32CanonicalBits(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashFloat32CanonicalBits(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashFloat64CanonicalBits(d[r]) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashFloat64CanonicalBits(d[sel[s]]) + col_salt));
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const char *arena_base = view.string_arena_base;
					if (dense)
						for (uint16_t r = 0; r < logical_n; ++r)
							out_hashes[r] = Mix64(out_hashes[r] ^ Mix64(HashStringValue(d[r], arena_base, i) + col_salt));
					else
						for (uint16_t s = 0; s < logical_n; ++s)
							out_hashes[s] = Mix64(out_hashes[s] ^ Mix64(HashStringValue(d[sel[s]], arena_base, i) + col_salt));
					continue;
				}
			}
		}

		if (view.encoding == VecEncodingKind::FLAT && view.flat_data != nullptr && col_has_nulls)
		{
			const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict vmask = view.validity;
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(d[row])); });
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(d[row])); });
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return static_cast<uint64_t>(d[row]); });
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashWideIntValue(d[row]); });
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashFloat32CanonicalBits(d[row]); });
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d](uint16_t row) noexcept { return HashFloat64CanonicalBits(d[row]); });
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const char *arena_base = view.string_arena_base;
					HashColumnWithNulls(logical_n, dense, sel, vmask, col_salt, out_hashes,
						[d, arena_base, i](uint16_t row) { return HashStringValue(d[row], arena_base, i); });
					continue;
				}
			}
		}

		if (view.encoding == VecEncodingKind::DICTIONARY &&
			view.dict_indices != nullptr &&
			view.flat_data != nullptr &&
			!chunk.is_constant(view.source_slot) &&
			!chunk.dict[view.source_slot].active)
		{
			const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *__restrict vmask = view.validity;
			const bool dict_has_nulls = check_nulls && vmask != nullptr && !vmask->all_valid;
			const uint16_t *__restrict d_idx = view.dict_indices;
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:
				{
					const auto *__restrict d = static_cast<const uint8_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT16:
				{
					const auto *__restrict d = static_cast<const int16_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(static_cast<uint16_t>(d[sr])); });
					continue;
				}
				case TdcColumnKind::INT32:
				{
					const auto *__restrict d = static_cast<const int32_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(static_cast<uint32_t>(d[sr])); });
					continue;
				}
				case TdcColumnKind::UINT32:
				{
					const auto *__restrict d = static_cast<const uint32_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT64:
				{
					const auto *__restrict d = static_cast<const int64_t *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return static_cast<uint64_t>(d[sr]); });
					continue;
				}
				case TdcColumnKind::INT128:
				{
					const auto *__restrict d = static_cast<const NumericWideInt *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashWideIntValue(d[sr]); });
					continue;
				}
				case TdcColumnKind::FLOAT32:
				{
					const auto *__restrict d = static_cast<const float *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashFloat32CanonicalBits(d[sr]); });
					continue;
				}
				case TdcColumnKind::FLOAT64:
				{
					const auto *__restrict d = static_cast<const double *>(view.flat_data);
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d](uint16_t sr) noexcept { return HashFloat64CanonicalBits(d[sr]); });
					continue;
				}
				case TdcColumnKind::STRING_REF:
				{
					const auto *__restrict d = static_cast<const VecStringRef *>(view.flat_data);
					const char *arena_base = view.string_arena_base;
					HashDictionaryColumnLoop(logical_n, dense, sel, d_idx, vmask, dict_has_nulls, col_salt, out_hashes,
						[d, arena_base, i](uint16_t sr) { return HashStringValue(d[sr], arena_base, i); });
					continue;
				}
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
					case TdcColumnKind::UINT8:   value = static_cast<uint64_t>(chunk.get_uint8(slot, row_idx)); break;
					case TdcColumnKind::INT16:   value = static_cast<uint16_t>(chunk.get_int16(slot, row_idx)); break;
					case TdcColumnKind::INT32:   value = static_cast<uint32_t>(chunk.get_int32(slot, row_idx)); break;
					case TdcColumnKind::UINT32:  value = static_cast<uint64_t>(chunk.get_uint32(slot, row_idx)); break;
					case TdcColumnKind::INT64:   value = static_cast<uint64_t>(chunk.get_int64(slot, row_idx)); break;
					case TdcColumnKind::INT128:  value = HashWideIntValue(chunk.get_int128(slot, row_idx)); break;
					case TdcColumnKind::FLOAT32: value = HashFloat32CanonicalBits(chunk.get_float32(slot, row_idx)); break;
					case TdcColumnKind::FLOAT64: value = HashFloat64CanonicalBits(chunk.get_double(slot, row_idx)); break;
					case TdcColumnKind::STRING_REF:
						value = HashStringValue(chunk.get_string_ref(slot, row_idx),
												chunk.string_arena.empty() ? nullptr : chunk.string_arena.data(),
												i);
						break;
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
			case TdcColumnKind::UINT8:
			{
				uint8_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt64Value(static_cast<int64_t>(v));
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(static_cast<int32_t>(static_cast<uint16_t>(v)));
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(v);
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				return HashSingleGroupInt32Value(static_cast<int32_t>(v));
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
				case TdcColumnKind::UINT8:
				{
					uint8_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint64_t>(v);
					break;
				}
				case TdcColumnKind::INT16:
				{
					int16_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint16_t>(v);
					break;
				}
				case TdcColumnKind::INT32:
				{
					int32_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint32_t>(v);
					break;
				}
				case TdcColumnKind::UINT32:
				{
					uint32_t v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = static_cast<uint64_t>(v);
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
				case TdcColumnKind::FLOAT32:
				{
					float v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = HashFloat32CanonicalBits(v);
					break;
				}
				case TdcColumnKind::FLOAT64:
				{
					double v;
					std::memcpy(&v, row_ptr + col.offset, sizeof(v));
					value = HashFloat64CanonicalBits(v);
					break;
				}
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
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint8(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int16(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint32(col.src_col_idx, row_idx))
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
				if (row_v != chunk.get_int128(col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (!Float32EqualPg(row_v, chunk.get_float32(col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + col.offset, sizeof(row_v));
				if (!Float64EqualPg(row_v, chunk.get_double(col.src_col_idx, row_idx)))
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
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);
		switch (row_col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_uint8(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int16(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int32(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_uint32(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT64:
			{
				int64_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return row_v == chunk.get_int64(chunk_col.src_col_idx, row_idx);
			}
			case TdcColumnKind::INT128:
				return ReadWide128At(row_ptr, row_col.offset) ==
					chunk.get_int128(chunk_col.src_col_idx, row_idx);
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return Float32EqualPg(row_v, chunk.get_float32(chunk_col.src_col_idx, row_idx));
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				return Float64EqualPg(row_v, chunk.get_double(chunk_col.src_col_idx, row_idx));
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
		if (row_col.kind != chunk_col.kind || row_col.width != chunk_col.width)
			return false;
		Assert(chunk_col.src_col_idx < kDataChunkMaxSlots);

		switch (row_col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint8(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int16(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_int32(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (row_v != chunk.get_uint32(chunk_col.src_col_idx, row_idx))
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
				if (ReadWide128At(row_ptr, row_col.offset) != chunk.get_int128(chunk_col.src_col_idx, row_idx))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (!Float32EqualPg(row_v, chunk.get_float32(chunk_col.src_col_idx, row_idx)))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double row_v;
				std::memcpy(&row_v, row_ptr + row_col.offset, sizeof(row_v));
				if (!Float64EqualPg(row_v, chunk.get_double(chunk_col.src_col_idx, row_idx)))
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
		const auto *vm = layout->validity_width > 0
			? chunk.validity_masks.try_get(col.src_col_idx)
			: nullptr;
		const bool has_nulls = (vm != nullptr && !vm->all_valid);
		if (col.kind == TdcColumnKind::INT32)
		{
			const int32_t *__restrict cvals = chunk.int32_columns[col.src_col_idx];
			const uint16_t off = col.offset;
			if (!has_nulls)
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool check_row_null = (layout->validity_width > 0);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr || (check_row_null && (rp[val_off] & 1u) != 0))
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
					const bool chunk_null = vm->row_is_null(ridx);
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
		if (col.kind == TdcColumnKind::INT64)
		{
			const int64_t *__restrict cvals = chunk.int64_columns[col.src_col_idx];
			const uint16_t off = col.offset;
			if (!has_nulls)
			{
				const uint16_t val_off = TupleDataLayoutValidityOffset(layout);
				const bool check_row_null = (layout->validity_width > 0);
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint8_t *rp = row_ptrs[i];
					if (rp == nullptr || (check_row_null && (rp[val_off] & 1u) != 0))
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
					const bool chunk_null = vm->row_is_null(ridx);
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
	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 1)
	{
		const TdcColumnDesc &col = layout->columns[0];
		const uint16_t off = col.offset;
		if (!chunk.is_constant(col.src_col_idx) && !chunk.has_dictionary(col.src_col_idx))
		{
			if (col.kind == TdcColumnKind::INT32 && chunk.int32_columns.has_slot(col.src_col_idx))
			{
				const int32_t *__restrict col_data = chunk.int32_columns.try_get(col.src_col_idx);
				for (uint16_t i = 0; i < count; ++i)
				{
					if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
					int32_t row_v;
					std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
					matches[i] = (row_v == col_data[row_indices[i]]);
				}
				return;
			}
			if (col.kind == TdcColumnKind::INT64 && chunk.int64_columns.has_slot(col.src_col_idx))
			{
				const int64_t *__restrict col_data = chunk.int64_columns.try_get(col.src_col_idx);
				for (uint16_t i = 0; i < count; ++i)
				{
					if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
					int64_t row_v;
					std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
					matches[i] = (row_v == col_data[row_indices[i]]);
				}
				return;
			}
			if (col.kind == TdcColumnKind::FLOAT64 && chunk.double_columns.has_slot(col.src_col_idx))
			{
				const double *__restrict col_data = chunk.double_columns.try_get(col.src_col_idx);
				for (uint16_t i = 0; i < count; ++i)
				{
					if (row_ptrs[i] == nullptr) { matches[i] = false; continue; }
					double row_v;
					std::memcpy(&row_v, row_ptrs[i] + off, sizeof(row_v));
					matches[i] = Float64EqualPg(row_v, col_data[row_indices[i]]);
				}
				return;
			}
		}
	}

	if (layout->validity_width == 0 && !LayoutHasStringColumns(layout) && layout->column_count == 2 &&
		layout->columns[0].kind == TdcColumnKind::INT32 &&
		layout->columns[1].kind == TdcColumnKind::INT32)
	{
		const TdcColumnDesc &col0 = layout->columns[0];
		const TdcColumnDesc &col1 = layout->columns[1];
		if (!chunk.is_constant(col0.src_col_idx) && !chunk.has_dictionary(col0.src_col_idx) &&
			chunk.int32_columns.has_slot(col0.src_col_idx) &&
			!chunk.is_constant(col1.src_col_idx) && !chunk.has_dictionary(col1.src_col_idx) &&
			chunk.int32_columns.has_slot(col1.src_col_idx))
		{
			const int32_t *__restrict col0_data = chunk.int32_columns.try_get(col0.src_col_idx);
			const int32_t *__restrict col1_data = chunk.int32_columns.try_get(col1.src_col_idx);
			const uint16_t off0 = col0.offset;
			const uint16_t off1 = col1.offset;
			for (uint16_t i = 0; i < count; ++i)
			{
				if (row_ptrs[i] == nullptr)
				{
					matches[i] = false;
					continue;
				}
				int32_t row_v0;
				int32_t row_v1;
				std::memcpy(&row_v0, row_ptrs[i] + off0, sizeof(row_v0));
				std::memcpy(&row_v1, row_ptrs[i] + off1, sizeof(row_v1));
				const uint16_t r = row_indices[i];
				matches[i] = (row_v0 == col0_data[r]) && (row_v1 == col1_data[r]);
			}
			return;
		}
	}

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

	if (!LayoutHasStringColumns(layout) && !LayoutHasFloatColumns(layout))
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
			case TdcColumnKind::FLOAT32:
			{
				float a, b;
				std::memcpy(&a, row_a + col.offset, sizeof(a));
				std::memcpy(&b, row_b + col.offset, sizeof(b));
				if (!Float32EqualPg(a, b))
					return false;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double a, b;
				std::memcpy(&a, row_a + col.offset, sizeof(a));
				std::memcpy(&b, row_b + col.offset, sizeof(b));
				if (!Float64EqualPg(a, b))
					return false;
				break;
			}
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

/*
 * One aggregate, one input row.  Its SUM / AVG / STDDEV cases are for finite
 * inputs; a chunk that may hold a special NUMERIC value in one of them goes
 * through UpdateAggregatesSpecial.
 *
 * always_inline: the switch has to stand inside the row loops of UpdateAggregates
 * and its callers, where the compiler hoists it out of the loop (the aggregate
 * kind does not change per row).  Left to its own judgement the compiler kept
 * it as one call per aggregate per row, which cost up to 6% in grouped
 * aggregates.
 */
static inline __attribute__((always_inline)) void
UpdateOneAggregate(const TdcAggregateDesc &agg,
                   uint8_t *row_ptr,
                   const PipelineChunk &chunk,
                   uint16_t row_idx,
                   TupleDataCollection *tdc)
{
	switch (agg.kind)
	{
	case TdcAggKind::SUM_INT64:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		AddInt64At(row_ptr,
		           agg.offset,
		           ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys));
		AddInt64At(row_ptr, agg.offset + 8, 1);
		break;
	case TdcAggKind::SUM_NUMERIC:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		AddWide128At(row_ptr,
		             agg.offset,
		             ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys));
		AddInt64At(row_ptr, agg.offset + 16, 1);
		break;
	case TdcAggKind::COUNT_STAR:
		AddInt64At(row_ptr, agg.offset, 1);
		break;
	case TdcAggKind::COUNT_NONNULL:
	case TdcAggKind::COUNT_DISTINCT_NONNULL:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (!chunk.is_null(agg.src_col_idx, row_idx))
			AddInt64At(row_ptr, agg.offset, 1);
		break;
	case TdcAggKind::AVG_NUMERIC:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		AddWide128At(row_ptr,
		             agg.offset,
		             ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys));
		AddInt64At(row_ptr, agg.offset + 16, 1);
		break;
	case TdcAggKind::STDDEV_SAMP:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		UpdateStddevSampAgg(row_ptr,
		                    agg.offset,
		                    static_cast<double>(ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys)));
		break;
	case TdcAggKind::MIN_INT64:
	case TdcAggKind::MAX_INT64:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		const int64_t value = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
		const int64_t has_val = ReadInt64At(row_ptr, agg.offset + 8);
		const int64_t current = ReadInt64At(row_ptr, agg.offset);
		const bool take = (has_val == 0) ||
			(agg.kind == TdcAggKind::MAX_INT64 ? (value > current) : (value < current));
		if (take)
		{
			const int64_t one = 1;
			std::memcpy(row_ptr + agg.offset, &value, sizeof(int64_t));
			std::memcpy(row_ptr + agg.offset + 8, &one, sizeof(int64_t));
		}
		break;
	}
	case TdcAggKind::MIN_NUMERIC:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		const int64_t value = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
		const int64_t current = ReadInt64At(row_ptr, agg.offset);
		if (current == INT64_MAX || value < current)
			std::memcpy(row_ptr + agg.offset, &value, sizeof(int64_t));
		break;
	}
	case TdcAggKind::MAX_NUMERIC:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		const int64_t value = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
		const int64_t current = ReadInt64At(row_ptr, agg.offset);
		if (current == INT64_MIN || value > current)
			std::memcpy(row_ptr + agg.offset, &value, sizeof(int64_t));
		break;
	}
	case TdcAggKind::MIN_INT128:
	case TdcAggKind::MAX_INT128:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		UpdateWideMinMaxAgg(
			row_ptr, agg.offset,
			ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys),
			agg.kind == TdcAggKind::MAX_INT128);
		break;
	case TdcAggKind::MIN_STRING:
	case TdcAggKind::MAX_STRING:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		const VecStringRef cand_ref = chunk.get_string_ref(agg.src_col_idx, row_idx);
		const char *cand_ptr = chunk.get_string_ptr(agg.src_col_idx, row_idx);
		UpdateStringMinMaxAgg(tdc, row_ptr, agg.offset, cand_ptr, cand_ref.len,
			agg.kind == TdcAggKind::MAX_STRING);
		break;
	}
	case TdcAggKind::GENERIC_CALLBACK:
		UpdateGenericCallbackAgg(agg, row_ptr, chunk, row_idx);
		break;
	}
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
		UpdateOneAggregate(layout->aggregates[a], row_ptr, chunk, row_idx, tdc);
}

bool
DecimalAggInputMayHaveSpecial(const TupleDataLayout *layout, const PipelineChunk &chunk) noexcept
{
	if (!yaap::core::decimal_special::Seen())
		return false;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		if ((agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC ||
			 agg.kind == TdcAggKind::STDDEV_SAMP) &&
			agg.src_col_idx < kDataChunkMaxSlots && chunk.has_dec_special_bit(agg.src_col_idx))
			return true;
	}
	return false;
}

void
UpdateAggregateSpecial(const TdcAggregateDesc &agg,
                       uint8_t *row_ptr,
                       const PipelineChunk &chunk,
                       uint16_t row_idx,
                       TupleDataCollection *tdc)
{
	switch (agg.kind)
	{
		case TdcAggKind::SUM_NUMERIC:
		case TdcAggKind::AVG_NUMERIC:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.is_null(agg.src_col_idx, row_idx))
				break;
			const NumericWideInt v = ReadChunkDecimal(chunk, agg.src_col_idx, row_idx, agg.input_phys);
			const int64_t flag = DecimalSumFlagOf(v);
			if (flag == 0)
				AddWide128At(row_ptr, agg.offset, v);
			AddDecimalSumCountAt(row_ptr, agg.offset + 16, flag == 0 ? 1 : 0, flag);
			break;
		}
		case TdcAggKind::STDDEV_SAMP:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.is_null(agg.src_col_idx, row_idx))
				break;
			const NumericWideInt v = ReadChunkDecimal(chunk, agg.src_col_idx, row_idx, agg.input_phys);
			UpdateStddevSampAgg(row_ptr, agg.offset, static_cast<double>(v),
								yaap::core::IsDecimalSpecial(v));
			break;
		}
		default:
		UpdateOneAggregate(agg, row_ptr, chunk, row_idx, tdc);
		break;
	}
}

void
UpdateAggregatesSpecial(const TupleDataLayout *layout,
                        uint8_t *row_ptr,
                        const PipelineChunk &chunk,
                        uint16_t row_idx,
                        TupleDataCollection *tdc)
{
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
		UpdateAggregateSpecial(layout->aggregates[a], row_ptr, chunk, row_idx, tdc);
}

void
ResetAggregateOutputDecimalSpecial(const TupleDataLayout *layout, PipelineChunk &chunk) noexcept
{
	if (!yaap::core::decimal_special::Seen())
		return;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggKind kind = layout->aggregates[a].kind;
		if (kind == TdcAggKind::SUM_NUMERIC || kind == TdcAggKind::AVG_NUMERIC ||
			kind == TdcAggKind::STDDEV_SAMP || kind == TdcAggKind::MIN_NUMERIC ||
			kind == TdcAggKind::MAX_NUMERIC || kind == TdcAggKind::MIN_INT128 ||
			kind == TdcAggKind::MAX_INT128)
			chunk.clear_dec_special_bit(static_cast<uint8_t>(layout->column_count + a));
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

	if (DecimalAggInputMayHaveSpecial(layout, chunk))
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregatesSpecial(layout, row_ptrs[i], chunk, row_indices[i], tdc);
		return;
	}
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

	if (DecimalAggInputMayHaveSpecial(layout, chunk))
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregatesSpecial(layout,
			                        tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                        chunk, row_indices[i], tdc);
		return;
	}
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
		if (layout->aggregate_count == 1 && !chunk.has_any_constant() && !chunk.has_any_dictionary())
		{
			const TdcAggregateDesc &agg = layout->aggregates[0];
			const uint16_t agg_off = agg.offset;
			const yaap::core::PhysicalType in_bank = yaap::core::CanonicalBankType(agg.input_phys);
			switch (agg.kind)
			{
				case TdcAggKind::SUM_INT64:
				{
					if (in_bank != yaap::core::PhysicalType::INT64)
						break;
					const int64_t *src = chunk.int64_columns[agg.src_col_idx];
					const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
					const bool has_nulls = (vm != nullptr && !vm->all_valid);
					for (uint16_t i = 0; i < count; ++i)
					{
						const uint16_t r = row_indices[i];
						if (has_nulls && vm->row_is_null(r))
							continue;
						uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
						AddInt64At(rp, agg_off, src[r]);
						AddInt64At(rp, agg_off + 8, 1);
					}
					return;
				}
				case TdcAggKind::SUM_NUMERIC:
				{
					if (in_bank != yaap::core::PhysicalType::INT128 &&
						in_bank != yaap::core::PhysicalType::INT64)
						break;
					const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
					const bool has_nulls = (vm != nullptr && !vm->all_valid);
					if (in_bank == yaap::core::PhysicalType::INT128)
					{
						const NumericWideInt *src = chunk.int128_columns[agg.src_col_idx];
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (has_nulls && vm->row_is_null(r))
								continue;
							uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
							AddWide128At(rp, agg_off, src[r]);
							AddInt64At(rp, agg_off + 16, 1);
						}
					}
					else
					{
						const int64_t *src = chunk.int64_columns[agg.src_col_idx];
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (has_nulls && vm->row_is_null(r))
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
					const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
					const bool has_nulls = (vm != nullptr && !vm->all_valid);
					for (uint16_t i = 0; i < count; ++i)
					{
						if (!has_nulls || vm->row_is_valid(row_indices[i]))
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

template <typename T>
static inline void
DenseSmallSumInt(uint8_t *tdc_base,
                 uint32_t row_width,
                 uint16_t agg_off,
                 const uint32_t *canonical_row_indices,
                 const uint16_t *row_indices,
                 uint16_t count,
                 uint32_t distinct_count,
                 const T *src,
                 const ::yaap::core::EvalValidityMask *vm,
                 bool &have_group_counts,
                 int64_t *group_counts)
{
	int64_t acc[64]{};
	if (vm == nullptr)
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
				acc[canonical_row_indices[i]] += static_cast<int64_t>(src[i]);
		}
		else
		{
			for (uint16_t i = 0; i < count; ++i)
				acc[canonical_row_indices[i]] += static_cast<int64_t>(src[row_indices[i]]);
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
		return;
	}
	int64_t cnt[64]{};
	if (row_indices == nullptr)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (vm->row_is_null(i))
				continue;
			const uint32_t g = canonical_row_indices[i];
			acc[g] += static_cast<int64_t>(src[i]);
			++cnt[g];
		}
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices[i];
			if (vm->row_is_null(r))
				continue;
			const uint32_t g = canonical_row_indices[i];
			acc[g] += static_cast<int64_t>(src[r]);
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
}

template <typename T>
static inline void
DenseSmallSumWide(uint8_t *tdc_base,
                  uint32_t row_width,
                  uint16_t agg_off,
                  const uint32_t *canonical_row_indices,
                  const uint16_t *row_indices,
                  uint16_t count,
                  uint32_t distinct_count,
                  const T *src,
                  const ::yaap::core::EvalValidityMask *vm,
                  bool &have_group_counts,
                  int64_t *group_counts)
{
	NumericWideInt acc[64]{};
	auto widen = [](T v) -> NumericWideInt {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			return v;
		else
			return WideIntFromInt64(static_cast<int64_t>(v));
	};
	if (vm == nullptr)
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
				acc[canonical_row_indices[i]] += widen(src[i]);
		}
		else
		{
			for (uint16_t i = 0; i < count; ++i)
				acc[canonical_row_indices[i]] += widen(src[row_indices[i]]);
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
		return;
	}
	int64_t cnt[64]{};
	if (row_indices == nullptr)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (vm->row_is_null(i))
				continue;
			const uint32_t g = canonical_row_indices[i];
			acc[g] += widen(src[i]);
			++cnt[g];
		}
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices[i];
			if (vm->row_is_null(r))
				continue;
			const uint32_t g = canonical_row_indices[i];
			acc[g] += widen(src[r]);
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
}

template <typename T, bool IsMax>
static inline void
DenseSmallMinMaxInt(uint8_t *tdc_base,
                    uint32_t row_width,
                    uint16_t agg_off,
                    const uint32_t *canonical_row_indices,
                    const uint16_t *row_indices,
                    uint16_t count,
                    uint32_t distinct_count,
                    const T *src,
                    const ::yaap::core::EvalValidityMask *vm)
{
	const bool has_nulls = (vm != nullptr && !vm->all_valid);
	constexpr int64_t kSentinel = IsMax ? INT64_MIN : INT64_MAX;
	int64_t cur[64];
	for (uint32_t g = 0; g < distinct_count; ++g)
		cur[g] = ReadInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off);
	auto update = [&](uint32_t g, T raw) {
		const int64_t v = static_cast<int64_t>(raw);
		if constexpr (IsMax)
		{
			if (cur[g] == kSentinel || v > cur[g])
				cur[g] = v;
		}
		else
		{
			if (cur[g] == kSentinel || v < cur[g])
				cur[g] = v;
		}
	};
	if (row_indices == nullptr)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (has_nulls && vm->row_is_null(i))
				continue;
			update(canonical_row_indices[i], src[i]);
		}
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices[i];
			if (has_nulls && vm->row_is_null(r))
				continue;
			update(canonical_row_indices[i], src[r]);
		}
	}
	for (uint32_t g = 0; g < distinct_count; ++g)
		std::memcpy(tdc_base + static_cast<size_t>(g) * row_width + agg_off, &cur[g], sizeof(int64_t));
}

template <typename T, bool IsMax>
static inline void
DenseSmallMinMaxIntHasVal(uint8_t *tdc_base,
                          uint32_t row_width,
                          uint16_t agg_off,
                          const uint32_t *canonical_row_indices,
                          const uint16_t *row_indices,
                          uint16_t count,
                          uint32_t distinct_count,
                          const T *src,
                          const ::yaap::core::EvalValidityMask *vm)
{
	const bool has_nulls = (vm != nullptr && !vm->all_valid);
	int64_t cur[64];
	uint8_t has[64];
	for (uint32_t g = 0; g < distinct_count; ++g)
	{
		uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
		cur[g] = ReadInt64At(rp, agg_off);
		has[g] = ReadInt64At(rp, agg_off + 8) != 0 ? 1 : 0;
	}
	auto update = [&](uint32_t g, T raw) {
		const int64_t v = static_cast<int64_t>(raw);
		if constexpr (IsMax)
		{
			if (has[g] == 0 || v > cur[g])
			{
				cur[g] = v;
				has[g] = 1;
			}
		}
		else
		{
			if (has[g] == 0 || v < cur[g])
			{
				cur[g] = v;
				has[g] = 1;
			}
		}
	};
	if (row_indices == nullptr)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (has_nulls && vm->row_is_null(i))
				continue;
			update(canonical_row_indices[i], src[i]);
		}
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices[i];
			if (has_nulls && vm->row_is_null(r))
				continue;
			update(canonical_row_indices[i], src[r]);
		}
	}
	for (uint32_t g = 0; g < distinct_count; ++g)
	{
		if (has[g] != 0)
		{
			uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
			const int64_t one = 1;
			std::memcpy(rp + agg_off, &cur[g], sizeof(int64_t));
			std::memcpy(rp + agg_off + 8, &one, sizeof(int64_t));
		}
	}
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
	if (DecimalAggInputMayHaveSpecial(layout, chunk))
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregatesSpecial(layout,
			                        tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                        chunk,
			                        row_indices != nullptr ? row_indices[i] : i,
			                        tdc);
		return;
	}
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
		const yaap::core::PhysicalType in_bank = yaap::core::CanonicalBankType(agg.input_phys);
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				const uint16_t vm_len = chunk.count;
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(vm_len)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int64_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int32_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int16_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.uint32_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.uint8_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(chunk.count)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT128:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int128_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT64:
					{
						if (eff_vm == nullptr)
						{
							const int64_t *const src = chunk.int64_columns[agg.src_col_idx];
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
						}
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int64_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					}
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int32_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.int16_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.uint32_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.uint8_columns[agg.src_col_idx], eff_vm,
							have_group_counts, group_counts);
						break;
					default:
						Assert(false);
						break;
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
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				const bool has_nulls = (vm != nullptr && !vm->all_valid);
				int64_t acc[64]{};
				if (!has_nulls)
				{
					for (uint16_t i = 0; i < count; ++i)
						++acc[canonical_row_indices[i]];
				}
				else if (row_indices == nullptr)
				{
					for (uint16_t i = 0; i < count; ++i)
						acc[canonical_row_indices[i]] += (vm->row_is_valid(i) ? 1 : 0);
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
						acc[canonical_row_indices[i]] += (vm->row_is_valid(row_indices[i]) ? 1 : 0);
				}
				for (uint32_t g = 0; g < distinct_count; ++g)
					AddInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off, acc[g]);
				break;
			}
			case TdcAggKind::MIN_INT64:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int64_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int16_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint8_columns[agg.src_col_idx], vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int64_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int16_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint8_columns[agg.src_col_idx], vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MAX_INT64:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int64_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int16_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint8_columns[agg.src_col_idx], vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MAX_NUMERIC:
			{
				const auto *vm = chunk.validity_masks.try_get(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int64_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.int16_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint32_columns[agg.src_col_idx], vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.uint8_columns[agg.src_col_idx], vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::GENERIC_CALLBACK:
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
			case TdcAggKind::AVG_NUMERIC:
				AddWide128At(dst_row, agg.offset, ReadWide128At(src_row, agg.offset));
				MergeDecimalSumCountAt(dst_row, agg.offset + 16, ReadInt64At(src_row, agg.offset + 16));
				break;
			case TdcAggKind::STDDEV_SAMP:
				CombineStddevSampAgg(dst_row, src_row, agg.offset);
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
			{
				const int64_t src_has = ReadInt64At(src_row, agg.offset + 8);
				if (src_has != 0)
				{
					const int64_t src = ReadInt64At(src_row, agg.offset);
					const int64_t dst_has = ReadInt64At(dst_row, agg.offset + 8);
					const int64_t dst = ReadInt64At(dst_row, agg.offset);
					const bool take = (dst_has == 0) ||
						(agg.kind == TdcAggKind::MAX_INT64 ? (src > dst) : (src < dst));
					if (take)
					{
						const int64_t one = 1;
						std::memcpy(dst_row + agg.offset, &src, sizeof(int64_t));
						std::memcpy(dst_row + agg.offset + 8, &one, sizeof(int64_t));
					}
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			{
				const int64_t src = ReadInt64At(src_row, agg.offset);
				const int64_t dst = ReadInt64At(dst_row, agg.offset);
				if (src != INT64_MAX && (dst == INT64_MAX || src < dst))
					std::memcpy(dst_row + agg.offset, &src, sizeof(int64_t));
				break;
			}
			case TdcAggKind::MAX_NUMERIC:
			{
				const int64_t src = ReadInt64At(src_row, agg.offset);
				const int64_t dst = ReadInt64At(dst_row, agg.offset);
				if (src != INT64_MIN && (dst == INT64_MIN || src > dst))
					std::memcpy(dst_row + agg.offset, &src, sizeof(int64_t));
				break;
			}
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			{
				const int64_t src_has = ReadInt64At(src_row, agg.offset + 16);
				if (src_has != 0)
					UpdateWideMinMaxAgg(dst_row, agg.offset, ReadWide128At(src_row, agg.offset),
						agg.kind == TdcAggKind::MAX_INT128);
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
			case TdcAggKind::GENERIC_CALLBACK:
			{
				const auto *fn = ResolveGenericCallbackAggOrError(agg);
				fn->combine(dst_row + agg.offset, src_row + agg.offset);
				break;
			}
		}
	}

	/* Suppress -Wunused-but-set-variable if asserts compiled out. */
	(void) layout;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
