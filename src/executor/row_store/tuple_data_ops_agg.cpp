#include "row_store/tuple_data_ops_internal.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace tuple_ops_detail;

namespace {

static constexpr uint16_t AGG_DELTA_HASH_SLOTS = PIPELINE_DEFAULT_CHUNK_SIZE * 2;
static constexpr uint16_t AGG_DELTA_EMPTY_SLOT = UINT16_MAX;


static inline void
AddInt64At(uint8_t *row_ptr, uint16_t offset, int64_t add)
{
	int64_t acc;
	std::memcpy(&acc, row_ptr + offset, sizeof(acc));
	acc += add;
	std::memcpy(row_ptr + offset, &acc, sizeof(acc));
}


static inline void
AddWide128At(uint8_t *row_ptr, uint16_t offset, NumericWideInt add)
{
	NumericWideInt acc;
	std::memcpy(&acc, row_ptr + offset, sizeof(acc));
	acc += add;
	std::memcpy(row_ptr + offset, &acc, sizeof(acc));
}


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
