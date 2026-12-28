#include "functions/kernels/agg_state_kernels.hpp"
#include "row_store/tuple_data_ops_internal.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace tuple_ops_detail;

namespace {

static constexpr uint16_t AGG_DELTA_HASH_SLOTS = PIPELINE_DEFAULT_CHUNK_SIZE * 2;
static constexpr uint16_t AGG_DELTA_EMPTY_SLOT = UINT16_MAX;


static inline void
AddInt64At(uint8_t *row_ptr, uint32_t offset, int64_t add) noexcept
{
	yaap::core::agg_kernels::CountStateOps::Add(row_ptr + offset, add);
}


static inline NumericWideInt
ReadChunkWideInt(const PipelineChunk &chunk,
                 uint16_t slot,
                 uint16_t row_idx,
                 yaap::core::PhysicalType phys) noexcept
{
	if (yaap::core::CanonicalBankType(phys) == yaap::core::PhysicalType::INT128)
		return chunk.get_int128(slot, row_idx);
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
		return chunk.get_int128(slot, row_idx);
	return yaap::core::DecimalWiden(ReadChunkSignedInt64(chunk, slot, row_idx, phys));
}

static inline bool
AggFilterPasses(const TdcAggregateDesc &agg, const PipelineChunk &chunk, uint16_t row_idx) noexcept
{
	if (agg.filter_col_idx == UINT16_MAX)
		return true;
	const uint16_t s = agg.filter_col_idx;
	if (chunk.is_null(s, row_idx))
		return false;
	return chunk.get_uint8(s, row_idx) != 0;
}

static inline bool
TdcLayoutNeedsDirectAggUpdate(const TupleDataLayout *layout)
{
	if (TdcLayoutHasStringAgg(layout) || TdcLayoutHasListAgg(layout) || TdcLayoutHasFilterAgg(layout))
		return true;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const auto &agg = aggs[a];
		const TdcAggKind k = agg.kind;
		if ((agg.agg_flags & kTdcAggFlagDistinct) != 0 ||
			k == TdcAggKind::COUNT_DISTINCT_NONNULL ||
			k == TdcAggKind::STDDEV_SAMP ||
			k == TdcAggKind::STDDEV_POP ||
			k == TdcAggKind::VAR_SAMP ||
			k == TdcAggKind::VAR_POP ||
			k == TdcAggKind::MIN_INT128 ||
			k == TdcAggKind::MAX_INT128 ||
			k == TdcAggKind::GENERIC_CALLBACK)
			return true;
	}
	return false;
}


static constexpr uint16_t kAggDeltaMaxAggs = 32;

struct AggDelta
{
	uint8_t *row_ptr = nullptr;
	int64_t values[kAggDeltaMaxAggs];
	int64_t counts[kAggDeltaMaxAggs];
};

static inline uint32_t
TrimAggTrailingSpacesLen(const char *p, uint32_t len) noexcept
{
	if (p == nullptr)
		return len;
	while (len > 0 && p[len - 1] == ' ')
		--len;
	return len;
}

static inline int
CompareStringAggBytes(const char *a, uint32_t alen, const char *b, uint32_t blen,
                      uint8_t input_flags, uint32_t collation_oid)
{
	if ((input_flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::CompareIntervalBytes(a, alen, b, blen);
	if ((input_flags & kTdcColFlagIsTimetz) != 0)
		return yaap::core::CompareTimetzBytes(a, alen, b, blen);
	if ((input_flags & kTdcColFlagIsVarNumeric) != 0)
		return yaap::core::CompareVarNumericBytes(a, alen, b, blen);
	const char *sa = a != nullptr ? a : "";
	const char *sb = b != nullptr ? b : "";
	if ((input_flags & kTdcColFlagTrimsTrailingSpaces) != 0)
	{
		alen = TrimAggTrailingSpacesLen(sa, alen);
		blen = TrimAggTrailingSpacesLen(sb, blen);
	}
	if (collation_oid != 0)
		return pg_yaap::host_ops::CompareTextCollation(sa, alen, sb, blen, collation_oid);
	const uint32_t min_len = std::min(alen, blen);
	const int cmp = min_len > 0 ? std::memcmp(sa, sb, min_len) : 0;
	if (cmp != 0)
		return cmp < 0 ? -1 : 1;
	return (alen < blen) ? -1 : (alen > blen ? 1 : 0);
}


static inline void
UpdateStringMinMaxAgg(TupleDataCollection *tdc,
                      uint8_t *row_ptr,
                      uint32_t agg_offset,
                      const char *cand_ptr,
                      uint32_t cand_len,
                      bool is_max,
                      uint8_t input_flags,
                      uint32_t collation_oid)
{
	TdcStringRef cur{};
	std::memcpy(&cur, row_ptr + agg_offset, sizeof(cur));
	bool take = IsUninitializedTdcStringAgg(cur);
	if (!take)
	{
		const char *cur_ptr = TdcStringRefDataPtr(
			cur,
			tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
		if (cur.len != 0 && cur_ptr == nullptr)
			YAAP_ERROR("pg_yaap: MIN/MAX STRING_REF update missing heap backing");
		const int cmp = CompareStringAggBytes(
			cand_ptr, cand_len, cur_ptr, cur.len, input_flags, collation_oid);
		take = is_max ? (cmp > 0) : (cmp < 0);
	}
	if (!take)
		return;
	TdcStringRef stored{};
	if (cand_len == 0)
	{
		stored = TdcStringRef::MakeEmpty();
	}
	else if (cand_len <= TdcStringRef::kInlineLength)
	{
		stored = TdcStringRef::MakeInline(cand_ptr, cand_len);
	}
	else
	{
		if (tdc == nullptr || !TupleDataCollectionStoreStringBytes(tdc, cand_ptr, cand_len, &stored))
			YAAP_ERROR("pg_yaap: MIN/MAX STRING_REF update ran out of TDC heap (len=%u)", cand_len);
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
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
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
					yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
						delta.row_ptr + agg.offset, chunk.get_int128(agg.src_col_idx, row_idx), 0);
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
				int64_t next = 0;
				if (__builtin_add_overflow(delta.values[a], val, &next))
				{
					yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
						delta.row_ptr + agg.offset, WideIntFromInt64(delta.values[a]), 0);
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
					yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
						delta.row_ptr + agg.offset, chunk.get_int128(agg.src_col_idx, row_idx), 0);
					delta.counts[a] += 1;
					break;
				}
				const int64_t val = ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys);
				int64_t next = 0;
				if (__builtin_add_overflow(delta.values[a], val, &next))
				{
					yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
						delta.row_ptr + agg.offset, WideIntFromInt64(delta.values[a]), 0);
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
			case TdcAggKind::STDDEV_POP:
			case TdcAggKind::VAR_SAMP:
			case TdcAggKind::VAR_POP:
			case TdcAggKind::GENERIC_CALLBACK:
			case TdcAggKind::LIST_AGG:
				break;
		}
	}
}

static inline void
ApplyAggDelta(const TupleDataLayout *layout, const AggDelta &delta)
{
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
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
			case TdcAggKind::AVG_NUMERIC:
				if (delta.counts[a] != 0)
					yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
						delta.row_ptr + agg.offset, WideIntFromInt64(delta.values[a]), delta.counts[a]);
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
				if (delta.counts[a] != 0)
					yaap::core::agg_kernels::Int64MinMaxOps::UpdateWithFlag(
						delta.row_ptr + agg.offset, delta.values[a], agg.kind == TdcAggKind::MAX_INT64);
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				if (delta.counts[a] != 0)
					yaap::core::agg_kernels::Int64MinMaxOps::UpdateSentinel(
						delta.row_ptr + agg.offset, delta.values[a], agg.kind == TdcAggKind::MAX_NUMERIC);
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::STDDEV_POP:
			case TdcAggKind::VAR_SAMP:
			case TdcAggKind::VAR_POP:
			case TdcAggKind::GENERIC_CALLBACK:
			case TdcAggKind::LIST_AGG:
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
	PgVector<AggDelta> deltas(static_cast<size_t>(count));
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

template <bool UseGroupPtrs>
static inline uint8_t *
DenseSmallGroupRowPtr(uint8_t *tdc_base,
                      uint32_t row_width,
                      uint8_t *const *group_row_ptrs,
                      uint32_t g) noexcept
{
	if constexpr (UseGroupPtrs)
	{
		(void) tdc_base;
		(void) row_width;
		return group_row_ptrs[g];
	}
	else
	{
		(void) group_row_ptrs;
		return tdc_base + static_cast<size_t>(g) * row_width;
	}
}

template <bool UseGroupPtrs = false>
static void
UpdateAggregatesGatherGroupedGeneric(const TupleDataLayout *layout,
                                     uint8_t *tdc_base,
                                     uint32_t row_width,
                                     const uint32_t *canonical_row_indices,
                                     const PipelineChunk &chunk,
                                     const uint16_t *row_indices,
                                     uint16_t count,
                                     uint8_t *const *group_row_ptrs = nullptr)
{
	PgVector<AggDelta> deltas(static_cast<size_t>(count));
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
				             DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, canonical_idx),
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
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			yaap::core::agg_kernels::Int64MinMaxOps::InitWithFlag(row_ptr + agg.offset);
		}
		else if (agg.kind == TdcAggKind::MIN_NUMERIC || agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			yaap::core::agg_kernels::Int64MinMaxOps::InitSentinel(
				row_ptr + agg.offset, agg.kind == TdcAggKind::MAX_NUMERIC);
		}
		else if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			const TdcStringRef init_str = TdcStringRef::MakeUninitializedAgg();
			std::memcpy(row_ptr + agg.offset, &init_str, sizeof(init_str));
		}
		else if (agg.kind == TdcAggKind::GENERIC_CALLBACK)
		{
			const auto *fn = ResolveGenericCallbackAggOrError(agg);
			fn->init_state(row_ptr + agg.offset);
		}
		else if (agg.kind == TdcAggKind::LIST_AGG)
		{
			InitAggListState(row_ptr + agg.offset);
		}
	}
}

void
UpdateGenericCallbackAgg(const TdcAggregateDesc &agg,
                         uint8_t *row_ptr,
                         const PipelineChunk &chunk,
                         uint16_t row_idx)
{
	if (!AggFilterPasses(agg, chunk, row_idx))
		return;
	const auto *fn = ResolveGenericCallbackAggOrError(agg);
	if (fn->num_args == 2 && agg.src_col2_idx != UINT16_MAX)
	{
		alignas(16) uint8_t buf1[16]{};
		alignas(16) uint8_t buf2[16]{};
		const bool n1 = ReadGenericCallbackSlotBytes(chunk, agg.src_col_idx, row_idx, agg.input_phys, buf1);
		const bool n2 = ReadGenericCallbackSlotBytes(chunk, agg.src_col2_idx, row_idx, agg.input2_phys, buf2);
		fn->update2(row_ptr + agg.offset, n1 ? nullptr : buf1, n1, n2 ? nullptr : buf2, n2);
		CheckGenericCallbackAggOverflow(fn, row_ptr + agg.offset);
		return;
	}
	UpdateGenericCallbackFromChunkSlot(fn, row_ptr + agg.offset, chunk, agg.src_col_idx, row_idx, agg.input_phys);
}


/*
 * One aggregate, one input row.  Its SUM / AVG / STDDEV cases are for finite
 * inputs; a chunk that may hold a special NUMERIC value in one of them goes
 * through UpdateAggregatesSpecial.
 */
static inline __attribute__((always_inline)) void
UpdateOneAggregate(const TupleDataLayout *layout,
                   const TdcAggregateDesc &agg,
                   uint8_t *row_ptr,
                   const PipelineChunk &chunk,
                   uint16_t row_idx,
                   TupleDataCollection *tdc,
                   dsa_area *dsa,
                   buffer::YaapBufferSharedState *buffer_state = nullptr)
{
	if (agg.kind == TdcAggKind::LIST_AGG)
	{
		UpdateAggListState(layout, agg, row_ptr, chunk, row_idx, dsa, buffer_state);
		return;
	}
	if (!AggFilterPasses(agg, chunk, row_idx))
		return;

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
		yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
			row_ptr + agg.offset,
			ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys));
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
		yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
			row_ptr + agg.offset,
			ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys));
		break;
	case TdcAggKind::STDDEV_SAMP:
	case TdcAggKind::STDDEV_POP:
	case TdcAggKind::VAR_SAMP:
	case TdcAggKind::VAR_POP:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		yaap::core::agg_kernels::WelfordStddevStateOps::UpdateFinite(
			row_ptr + agg.offset,
			static_cast<double>(ReadChunkWideInt(chunk, agg.src_col_idx, row_idx, agg.input_phys)));
		break;
	case TdcAggKind::MIN_INT64:
	case TdcAggKind::MAX_INT64:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		yaap::core::agg_kernels::Int64MinMaxOps::UpdateWithFlag(
			row_ptr + agg.offset,
			ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys),
			agg.kind == TdcAggKind::MAX_INT64);
		break;
	}
	case TdcAggKind::MIN_NUMERIC:
	case TdcAggKind::MAX_NUMERIC:
	{
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		yaap::core::agg_kernels::Int64MinMaxOps::UpdateSentinel(
			row_ptr + agg.offset,
			ReadChunkSignedInt64(chunk, agg.src_col_idx, row_idx, agg.input_phys),
			agg.kind == TdcAggKind::MAX_NUMERIC);
		break;
	}
	case TdcAggKind::MIN_INT128:
	case TdcAggKind::MAX_INT128:
		Assert(agg.src_col_idx < kDataChunkMaxSlots);
		if (chunk.is_null(agg.src_col_idx, row_idx))
			break;
		yaap::core::agg_kernels::Wide128MinMaxOps::Update(
			row_ptr + agg.offset,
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
			agg.kind == TdcAggKind::MAX_STRING,
			agg.input_flags,
			agg.collation_oid);
		break;
	}
	case TdcAggKind::GENERIC_CALLBACK:
		UpdateGenericCallbackAgg(agg, row_ptr, chunk, row_idx);
		break;
	case TdcAggKind::LIST_AGG:
		break;
	}
}

void
UpdateAggregates(const TupleDataLayout *layout,
                 uint8_t *row_ptr,
                 const PipelineChunk &chunk,
                 uint16_t row_idx,
                 TupleDataCollection *tdc,
                 dsa_area *dsa,
                 buffer::YaapBufferSharedState *buffer_state)
{
	Assert(layout != nullptr && row_ptr != nullptr);
	Assert(row_idx < chunk.count);

	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if ((agg.agg_flags & kTdcAggFlagDistinct) != 0 ||
			agg.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
			continue;
		UpdateOneAggregate(layout, agg, row_ptr, chunk, row_idx, tdc, dsa, buffer_state);
	}
}

bool
DecimalAggInputMayHaveSpecial(const TupleDataLayout *layout, const PipelineChunk &chunk) noexcept
{
	if (!yaap::core::decimal_special::Seen())
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if ((agg.kind == TdcAggKind::SUM_NUMERIC ||
			 agg.kind == TdcAggKind::AVG_NUMERIC ||
			 agg.kind == TdcAggKind::STDDEV_SAMP ||
			 agg.kind == TdcAggKind::STDDEV_POP ||
			 agg.kind == TdcAggKind::VAR_SAMP ||
			 agg.kind == TdcAggKind::VAR_POP) &&
			agg.src_col_idx < kDataChunkMaxSlots && chunk.has_dec_special_bit(agg.src_col_idx))
			return true;
	}
	return false;
}

void
UpdateAggregateSpecial(const TupleDataLayout *layout,
                       const TdcAggregateDesc &agg,
                       uint8_t *row_ptr,
                       const PipelineChunk &chunk,
                       uint16_t row_idx,
                       TupleDataCollection *tdc,
                       dsa_area *dsa,
                       buffer::YaapBufferSharedState *buffer_state)
{
	if (!AggFilterPasses(agg, chunk, row_idx))
	{
		if (agg.kind == TdcAggKind::LIST_AGG)
			UpdateAggListState(layout, agg, row_ptr, chunk, row_idx, dsa, buffer_state);
		return;
	}
	switch (agg.kind)
	{
		case TdcAggKind::SUM_NUMERIC:
		case TdcAggKind::AVG_NUMERIC:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.is_null(agg.src_col_idx, row_idx))
				break;
			yaap::core::agg_kernels::DecimalSumStateOps::AddValue(
				row_ptr + agg.offset, ReadChunkDecimal(chunk, agg.src_col_idx, row_idx, agg.input_phys));
			break;
		}
		case TdcAggKind::STDDEV_SAMP:
		case TdcAggKind::STDDEV_POP:
		case TdcAggKind::VAR_SAMP:
		case TdcAggKind::VAR_POP:
		{
			Assert(agg.src_col_idx < kDataChunkMaxSlots);
			if (chunk.is_null(agg.src_col_idx, row_idx))
				break;
			yaap::core::agg_kernels::WelfordStddevStateOps::UpdateDecimal(
				row_ptr + agg.offset, ReadChunkDecimal(chunk, agg.src_col_idx, row_idx, agg.input_phys));
			break;
		}
		default:
		UpdateOneAggregate(layout, agg, row_ptr, chunk, row_idx, tdc, dsa, buffer_state);
		break;
	}
}

void
UpdateAggregatesSpecial(const TupleDataLayout *layout,
                        uint8_t *row_ptr,
                        const PipelineChunk &chunk,
                        uint16_t row_idx,
                        TupleDataCollection *tdc,
                        dsa_area *dsa,
                        buffer::YaapBufferSharedState *buffer_state)
{
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if ((agg.agg_flags & kTdcAggFlagDistinct) != 0 ||
			agg.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
			continue;
		UpdateAggregateSpecial(layout, agg, row_ptr, chunk, row_idx, tdc, dsa, buffer_state);
	}
}

void
UpdateSingleAggregateRow(const TupleDataLayout *layout,
                         const TdcAggregateDesc &agg,
                         uint8_t *row_ptr,
                         const PipelineChunk &chunk,
                         uint16_t row_idx,
                         TupleDataCollection *tdc,
                         dsa_area *dsa,
                         bool decimal_special_input,
                         buffer::YaapBufferSharedState *buffer_state)
{
	if (decimal_special_input)
		UpdateAggregateSpecial(layout, agg, row_ptr, chunk, row_idx, tdc, dsa, buffer_state);
	else
		UpdateOneAggregate(layout, agg, row_ptr, chunk, row_idx, tdc, dsa, buffer_state);
}

void
ResetAggregateOutputDecimalSpecial(const TupleDataLayout *layout, PipelineChunk &chunk) noexcept
{
	if (!yaap::core::decimal_special::Seen())
		return;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggKind kind = aggs[a].kind;
		if (kind == TdcAggKind::SUM_NUMERIC || kind == TdcAggKind::AVG_NUMERIC ||
			kind == TdcAggKind::STDDEV_SAMP || kind == TdcAggKind::STDDEV_POP ||
			kind == TdcAggKind::VAR_SAMP || kind == TdcAggKind::VAR_POP ||
			kind == TdcAggKind::MIN_NUMERIC || kind == TdcAggKind::MAX_NUMERIC ||
			kind == TdcAggKind::MIN_INT128 || kind == TdcAggKind::MAX_INT128 ||
			(kind == TdcAggKind::LIST_AGG &&
			 (aggs[a].input_flags & kTdcColFlagIsDecimal) != 0))
			chunk.clear_dec_special_bit(static_cast<uint16_t>(layout->column_count + a));
	}
}

void
UpdateAggregatesBatch(const TupleDataLayout *layout,
                      uint8_t **row_ptrs,
                      const PipelineChunk &chunk,
                      const uint16_t *row_indices,
                      uint16_t count,
                      TupleDataCollection *tdc,
                      dsa_area *dsa,
                      buffer::YaapBufferSharedState *buffer_state)
{
	Assert(layout != nullptr && row_ptrs != nullptr);
	Assert(row_indices != nullptr);
	Assert(count <= chunk.count);

	if (DecimalAggInputMayHaveSpecial(layout, chunk))
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregatesSpecial(layout, row_ptrs[i], chunk, row_indices[i], tdc, dsa, buffer_state);
		return;
	}
	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregates(layout, row_ptrs[i], chunk, row_indices[i], tdc, dsa, buffer_state);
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
                       TupleDataCollection *tdc,
                       dsa_area *dsa,
                       buffer::YaapBufferSharedState *buffer_state)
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
			                        chunk, row_indices[i], tdc, dsa, buffer_state);
		return;
	}
	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregates(layout,
			                 tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                 chunk,
			                 row_indices[i],
			                 tdc,
			                 dsa,
			                 buffer_state);
		return;
	}

	/* Partitioned HashAggregate calls UpdateAggregatesGather once per partition
	 * per chunk (typically 32-64 rows). Avoid zeroing the 8 KB delta hash table
	 * for small batches by updating worker-local canonical rows directly. */
	if (count <= 128)
	{
		if (layout->aggregate_count == 1 && !chunk.has_any_constant() && !chunk.has_any_dictionary())
		{
			const TdcAggregateDesc &agg = layout->aggregates()[0];
			const uint32_t agg_off = agg.offset;
			const yaap::core::PhysicalType in_bank = yaap::core::CanonicalBankType(agg.input_phys);
			switch (agg.kind)
			{
				case TdcAggKind::SUM_INT64:
				{
					if (in_bank != yaap::core::PhysicalType::INT64)
						break;
					const int64_t *src = chunk.try_int64_col(agg.src_col_idx);
					const auto *vm = chunk.try_validity(agg.src_col_idx);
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
					const auto *vm = chunk.try_validity(agg.src_col_idx);
					const bool has_nulls = (vm != nullptr && !vm->all_valid);
					if (in_bank == yaap::core::PhysicalType::INT128)
					{
						const NumericWideInt *src = chunk.try_int128_col(agg.src_col_idx);
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (has_nulls && vm->row_is_null(r))
								continue;
							uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
							yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(rp + agg_off, src[r]);
						}
					}
					else
					{
						const int64_t *src = chunk.try_int64_col(agg.src_col_idx);
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices[i];
							if (has_nulls && vm->row_is_null(r))
								continue;
							uint8_t *rp = tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width;
							yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
								rp + agg_off, WideIntFromInt64(src[r]));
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
					const auto *vm = chunk.try_validity(agg.src_col_idx);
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
			                 row_indices[i],
			                 tdc,
			                 dsa,
			                 buffer_state);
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

template <typename T, bool UseGroupPtrs>
static inline void
DenseSmallSumInt(uint8_t *tdc_base,
                 uint32_t row_width,
                 uint8_t *const *group_row_ptrs,
                 uint32_t agg_off,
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
				uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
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
			uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
			AddInt64At(rp, agg_off, acc[g]);
			AddInt64At(rp, agg_off + 8, cnt[g]);
		}
	}
}

template <typename T, bool UseGroupPtrs>
static inline void
DenseSmallSumWide(uint8_t *tdc_base,
                  uint32_t row_width,
                  uint8_t *const *group_row_ptrs,
                  uint32_t agg_off,
                  const uint32_t *canonical_row_indices,
                  const uint16_t *row_indices,
                  uint16_t count,
                  uint32_t distinct_count,
                  const T *src,
                  const ::yaap::core::EvalValidityMask *vm,
                  bool &have_group_counts,
                  int64_t *group_counts)
{
	using AccumType = std::conditional_t<
		std::is_same_v<T, NumericWideInt>,
		yaap::core::agg_kernels::DecimalAccum192,
		NumericWideInt>;
	AccumType acc[64]{};
	auto widen = [](T v) -> NumericWideInt {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			return v;
		else
			return WideIntFromInt64(static_cast<int64_t>(v));
	};
	auto add_to_group = [&](uint32_t g, NumericWideInt v) {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			acc[g].AddWide(v);
		else
			acc[g] += v;
	};
	auto flush_group = [&](uint8_t *rp, uint32_t g, int64_t cnt_g) {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			yaap::core::agg_kernels::DecimalSumStateOps::AddAccum192(rp + agg_off, acc[g], cnt_g);
		else
			yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(rp + agg_off, acc[g], cnt_g);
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
				add_to_group(canonical_row_indices[i], widen(src[i]));
		}
		else
		{
			for (uint16_t i = 0; i < count; ++i)
				add_to_group(canonical_row_indices[i], widen(src[row_indices[i]]));
		}
		for (uint32_t g = 0; g < distinct_count; ++g)
		{
			if (group_counts[g] != 0)
			{
				uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
				flush_group(rp, g, group_counts[g]);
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
			add_to_group(g, widen(src[i]));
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
			add_to_group(g, widen(src[r]));
			++cnt[g];
		}
	}
	for (uint32_t g = 0; g < distinct_count; ++g)
	{
		if (cnt[g] != 0)
		{
			uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
			flush_group(rp, g, cnt[g]);
		}
	}
}

template <typename T, bool IsMax, bool UseGroupPtrs>
static inline void
DenseSmallMinMaxInt(uint8_t *tdc_base,
                    uint32_t row_width,
                    uint8_t *const *group_row_ptrs,
                    uint32_t agg_off,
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
		cur[g] = ReadInt64At(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g), agg_off);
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
		std::memcpy(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g) + agg_off, &cur[g], sizeof(int64_t));
}

template <typename T, bool IsMax, bool UseGroupPtrs>
static inline void
DenseSmallMinMaxIntHasVal(uint8_t *tdc_base,
                          uint32_t row_width,
                          uint8_t *const *group_row_ptrs,
                          uint32_t agg_off,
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
		uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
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
			uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
			const int64_t one = 1;
			std::memcpy(rp + agg_off, &cur[g], sizeof(int64_t));
			std::memcpy(rp + agg_off + 8, &one, sizeof(int64_t));
		}
	}
}

static inline bool
CanDenseSmallHandleEncodedAgg(const TdcAggregateDesc &agg, const PipelineChunk &chunk) noexcept
{
	if (agg.kind == TdcAggKind::COUNT_STAR)
		return true;
	const uint16_t s = agg.src_col_idx;
	if (!chunk.has_any_dictionary_on_slot(s) && !chunk.is_constant(s))
		return true;
	if (agg.kind != TdcAggKind::SUM_INT64 &&
	    agg.kind != TdcAggKind::SUM_NUMERIC &&
	    agg.kind != TdcAggKind::AVG_NUMERIC &&
	    agg.kind != TdcAggKind::COUNT_NONNULL &&
	    agg.kind != TdcAggKind::COUNT_DISTINCT_NONNULL)
		return false;
	const auto in_bank = yaap::core::CanonicalBankType(agg.input_phys);
	if (agg.kind != TdcAggKind::COUNT_NONNULL &&
	    agg.kind != TdcAggKind::COUNT_DISTINCT_NONNULL &&
	    in_bank != yaap::core::PhysicalType::INT8 &&
	    in_bank != yaap::core::PhysicalType::INT16 &&
	    in_bank != yaap::core::PhysicalType::INT32 &&
	    in_bank != yaap::core::PhysicalType::UINT32 &&
	    in_bank != yaap::core::PhysicalType::INT64 &&
	    !(in_bank == yaap::core::PhysicalType::INT128 &&
	      (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)))
		return false;
	const ColumnVector *cv = chunk.try_col(s);
	if (cv == nullptr)
		return false;
	if (cv->is_constant())
		return true;
	return cv->is_dictionary() &&
	       cv->dict_size() > 0 &&
	       cv->dict_size() <= PIPELINE_DEFAULT_CHUNK_SIZE &&
	       cv->dict_indices() != nullptr;
}

template <typename T, bool UseGroupPtrs>
static inline void
DenseSmallSumIntDict(uint8_t *tdc_base,
                     uint32_t row_width,
                     uint8_t *const *group_row_ptrs,
                     uint32_t agg_off,
                     const uint32_t *canonical_row_indices,
                     const uint16_t *row_indices,
                     uint16_t count,
                     uint32_t distinct_count,
                     const ColumnVector &cv,
                     bool &have_group_counts,
                     int64_t *group_counts)
{
	const T *__restrict d_vals = cv.template TryPayloadData<T>();
	const uint16_t *__restrict d_sel = cv.dict_indices();
	const uint16_t dsize = cv.dict_size();
	const auto *d_vm = cv.try_validity();
	const bool has_nulls = (d_vm != nullptr && d_vm->has_any_null(dsize));
	uint64_t acc[64]{};
	if (!has_nulls)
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
			{
				const uint16_t d = d_sel[i];
				Assert(d < dsize);
				acc[canonical_row_indices[i]] += static_cast<uint64_t>(static_cast<int64_t>(d_vals[d]));
			}
		}
		else
		{
			for (uint16_t i = 0; i < count; ++i)
			{
				const uint16_t d = d_sel[row_indices[i]];
				Assert(d < dsize);
				acc[canonical_row_indices[i]] += static_cast<uint64_t>(static_cast<int64_t>(d_vals[d]));
			}
		}
		for (uint32_t g = 0; g < distinct_count; ++g)
		{
			if (group_counts[g] != 0)
			{
				uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
				AddInt64At(rp, agg_off, static_cast<int64_t>(acc[g]));
				AddInt64At(rp, agg_off + 8, group_counts[g]);
			}
		}
		return;
	}
	int64_t cnt[64]{};
	for (uint16_t i = 0; i < count; ++i)
	{
		const uint16_t r = row_indices == nullptr ? i : row_indices[i];
		const uint16_t d = d_sel[r];
		Assert(d < dsize);
		if (d_vm->row_is_null(d))
			continue;
		const uint32_t g = canonical_row_indices[i];
		acc[g] += static_cast<uint64_t>(static_cast<int64_t>(d_vals[d]));
		++cnt[g];
	}
	for (uint32_t g = 0; g < distinct_count; ++g)
	{
		if (cnt[g] != 0)
		{
			uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
			AddInt64At(rp, agg_off, static_cast<int64_t>(acc[g]));
			AddInt64At(rp, agg_off + 8, cnt[g]);
		}
	}
}

template <typename T, bool UseGroupPtrs>
static inline void
DenseSmallSumWideDict(uint8_t *tdc_base,
                      uint32_t row_width,
                      uint8_t *const *group_row_ptrs,
                      uint32_t agg_off,
                      const uint32_t *canonical_row_indices,
                      const uint16_t *row_indices,
                      uint16_t count,
                      uint32_t distinct_count,
                      const ColumnVector &cv,
                      bool &have_group_counts,
                      int64_t *group_counts)
{
	using AccumType = std::conditional_t<
		std::is_same_v<T, NumericWideInt>,
		yaap::core::agg_kernels::DecimalAccum192,
		NumericWideInt>;
	const T *__restrict d_vals = cv.template TryPayloadData<T>();
	const uint16_t *__restrict d_sel = cv.dict_indices();
	const uint16_t dsize = cv.dict_size();
	const auto *d_vm = cv.try_validity();
	const bool has_nulls = (d_vm != nullptr && d_vm->has_any_null(dsize));
	AccumType acc[64]{};
	auto widen = [](T v) -> NumericWideInt {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			return v;
		else
			return WideIntFromInt64(static_cast<int64_t>(v));
	};
	auto add_to_group = [&](uint32_t g, NumericWideInt v) {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			acc[g].AddWide(v);
		else
			acc[g] += v;
	};
	auto flush_group = [&](uint8_t *rp, uint32_t g, int64_t cnt_g) {
		if constexpr (std::is_same_v<T, NumericWideInt>)
			yaap::core::agg_kernels::DecimalSumStateOps::AddAccum192(rp + agg_off, acc[g], cnt_g);
		else
			yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(rp + agg_off, acc[g], cnt_g);
	};
	if (!has_nulls)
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
			{
				const uint16_t d = d_sel[i];
				Assert(d < dsize);
				add_to_group(canonical_row_indices[i], widen(d_vals[d]));
			}
		}
		else
		{
			for (uint16_t i = 0; i < count; ++i)
			{
				const uint16_t d = d_sel[row_indices[i]];
				Assert(d < dsize);
				add_to_group(canonical_row_indices[i], widen(d_vals[d]));
			}
		}
		for (uint32_t g = 0; g < distinct_count; ++g)
		{
			if (group_counts[g] != 0)
			{
				uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
				flush_group(rp, g, group_counts[g]);
			}
		}
		return;
	}
	int64_t cnt[64]{};
	for (uint16_t i = 0; i < count; ++i)
	{
		const uint16_t r = row_indices == nullptr ? i : row_indices[i];
		const uint16_t d = d_sel[r];
		Assert(d < dsize);
		if (d_vm->row_is_null(d))
			continue;
		const uint32_t g = canonical_row_indices[i];
		add_to_group(g, widen(d_vals[d]));
		++cnt[g];
	}
	for (uint32_t g = 0; g < distinct_count; ++g)
	{
		if (cnt[g] != 0)
		{
			uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
			flush_group(rp, g, cnt[g]);
		}
	}
}

template <bool UseGroupPtrs>
static void
UpdateAggregatesGatherDenseSmallImpl(const TupleDataLayout *layout,
                                     uint8_t *tdc_base,
                                     uint32_t row_width,
                                     uint8_t *const *group_row_ptrs,
                                     const uint32_t *canonical_row_indices,
                                     const PipelineChunk &chunk,
                                     const uint16_t *row_indices,
                                     uint16_t count,
                                     uint32_t distinct_count,
                                     TupleDataCollection *tdc,
                                     dsa_area *dsa,
                                     buffer::YaapBufferSharedState *buffer_state)
{
	Assert(layout != nullptr && canonical_row_indices != nullptr);
	Assert(UseGroupPtrs ? (group_row_ptrs != nullptr) : (tdc_base != nullptr));
	Assert(row_width == layout->row_width);
	Assert(count <= PIPELINE_DEFAULT_CHUNK_SIZE);
	if (count == 0 || layout->aggregate_count == 0)
		return;
	if (DecimalAggInputMayHaveSpecial(layout, chunk))
	{
		for (uint16_t i = 0; i < count; ++i)
			UpdateAggregatesSpecial(layout,
			                        DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, canonical_row_indices[i]),
			                        chunk,
			                        row_indices != nullptr ? row_indices[i] : i,
			                        tdc,
			                        dsa,
			                        buffer_state);
		return;
	}
	if (TdcLayoutNeedsDirectAggUpdate(layout) || layout->aggregate_count > kAggDeltaMaxAggs)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint16_t r = row_indices != nullptr ? row_indices[i] : i;
			UpdateAggregates(layout,
			                 DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, canonical_row_indices[i]),
			                 chunk, r, tdc, dsa, buffer_state);
		}
		return;
	}
	bool agg_slot_unsupported_encoded = false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (!CanDenseSmallHandleEncodedAgg(aggs[a], chunk))
		{
			agg_slot_unsupported_encoded = true;
			break;
		}
	}
	if (distinct_count == 0 || distinct_count > 64 || agg_slot_unsupported_encoded)
	{
		if (row_indices != nullptr)
		{
			UpdateAggregatesGatherGroupedGeneric<UseGroupPtrs>(layout,
				tdc_base,
				row_width,
				canonical_row_indices,
				chunk,
				row_indices,
				count,
				group_row_ptrs);
			return;
		}
		uint16_t seq_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
		for (uint16_t i = 0; i < count; ++i)
			seq_rows[i] = i;
		UpdateAggregatesGatherGroupedGeneric<UseGroupPtrs>(layout,
			tdc_base,
			row_width,
			canonical_row_indices,
			chunk,
			seq_rows,
			count,
			group_row_ptrs);
		return;
	}

	bool have_group_counts = false;
	int64_t group_counts[64]{};
	static constexpr uint16_t kMaxSmallSumCache = 8;
	uint16_t sum_cache_cols[kMaxSmallSumCache]{};
	int64_t sum_cache_vals[kMaxSmallSumCache][64]{};
	uint8_t sum_cache_count = 0;

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		const uint32_t agg_off = agg.offset;
		const yaap::core::PhysicalType in_bank = yaap::core::CanonicalBankType(agg.input_phys);
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			{
				const ColumnVector *cv = chunk.try_col(agg.src_col_idx);
				if (cv != nullptr && cv->is_constant())
				{
					if (cv->ConstantIsNull())
						break;
					if (!have_group_counts)
					{
						for (uint16_t i = 0; i < count; ++i)
							++group_counts[canonical_row_indices[i]];
						have_group_counts = true;
					}
					const int64_t cval = ReadChunkSignedInt64(chunk, agg.src_col_idx, 0, agg.input_phys);
					for (uint32_t g = 0; g < distinct_count; ++g)
					{
						if (group_counts[g] != 0)
						{
							uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
							AddInt64At(rp, agg_off, cval * group_counts[g]);
							AddInt64At(rp, agg_off + 8, group_counts[g]);
						}
					}
					break;
				}
				if (cv != nullptr && cv->is_dictionary())
				{
					switch (in_bank)
					{
						case yaap::core::PhysicalType::INT64:
							DenseSmallSumIntDict<int64_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
								row_indices, count, distinct_count, *cv, have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT32:
							DenseSmallSumIntDict<int32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
								row_indices, count, distinct_count, *cv, have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT16:
							DenseSmallSumIntDict<int16_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
								row_indices, count, distinct_count, *cv, have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::UINT32:
							DenseSmallSumIntDict<uint32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
								row_indices, count, distinct_count, *cv, have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT8:
							DenseSmallSumIntDict<uint8_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
								row_indices, count, distinct_count, *cv, have_group_counts, group_counts);
							break;
						default:
							Assert(false);
							YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
							           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
					}
					break;
				}
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				const uint16_t vm_len = chunk.count;
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(vm_len)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallSumInt<int64_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int64_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumInt<int32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumInt<int16_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int16_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumInt<uint32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumInt<uint8_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
				}
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			{
				const ColumnVector *cv = chunk.try_col(agg.src_col_idx);
				if (cv != nullptr && cv->is_constant())
				{
					if (cv->ConstantIsNull())
						break;
					if (!have_group_counts)
					{
						for (uint16_t i = 0; i < count; ++i)
							++group_counts[canonical_row_indices[i]];
						have_group_counts = true;
					}
					const NumericWideInt cval = ReadChunkWideInt(chunk, agg.src_col_idx, 0, agg.input_phys);
					for (uint32_t g = 0; g < distinct_count; ++g)
					{
						if (group_counts[g] == 0)
							continue;
						uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
						yaap::core::agg_kernels::DecimalAccum192 acc192{};
						for (int64_t k = 0; k < group_counts[g]; ++k)
							acc192.AddWide(cval);
						yaap::core::agg_kernels::DecimalSumStateOps::AddAccum192(
							rp + agg_off, acc192, group_counts[g]);
					}
					break;
				}
				if (cv != nullptr && cv->is_dictionary())
				{
					switch (in_bank)
					{
						case yaap::core::PhysicalType::INT128:
							DenseSmallSumWideDict<NumericWideInt, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT64:
							DenseSmallSumWideDict<int64_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT32:
							DenseSmallSumWideDict<int32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT16:
							DenseSmallSumWideDict<int16_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::UINT32:
							DenseSmallSumWideDict<uint32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						case yaap::core::PhysicalType::INT8:
							DenseSmallSumWideDict<uint8_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off,
								canonical_row_indices, row_indices, count, distinct_count, *cv,
								have_group_counts, group_counts);
							break;
						default:
							Assert(false);
							YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
							           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
					}
					break;
				}
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(chunk.count)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT128:
						DenseSmallSumWide<NumericWideInt, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int128_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT64:
					{
						if (eff_vm == nullptr)
						{
							const int64_t *const src = chunk.try_int64_col(agg.src_col_idx);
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
										uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
										yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
											rp + agg_off, WideIntFromInt64(cached[g]), group_counts[g]);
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
										uint8_t *rp = DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g);
										yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
											rp + agg_off, WideIntFromInt64(acc64[g]), group_counts[g]);
									}
								}
								break;
							}
						}
						DenseSmallSumWide<int64_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int64_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					}
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumWide<int32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumWide<int16_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int16_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumWide<uint32_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumWide<uint8_t, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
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
					AddInt64At(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g), agg_off, group_counts[g]);
				break;
			}
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
			{
				const ColumnVector *cv = chunk.try_col(agg.src_col_idx);
				if (cv != nullptr && cv->is_constant())
				{
					if (cv->ConstantIsNull())
						break;
					if (!have_group_counts)
					{
						for (uint16_t i = 0; i < count; ++i)
							++group_counts[canonical_row_indices[i]];
						have_group_counts = true;
					}
					for (uint32_t g = 0; g < distinct_count; ++g)
						AddInt64At(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g), agg_off, group_counts[g]);
					break;
				}
				if (cv != nullptr && cv->is_dictionary())
				{
					const uint16_t *__restrict d_sel = cv->dict_indices();
					const uint16_t dsize = cv->dict_size();
					const auto *d_vm = cv->try_validity();
					const bool has_nulls = (d_vm != nullptr && d_vm->has_any_null(dsize));
					int64_t acc[64]{};
					if (!has_nulls)
					{
						for (uint16_t i = 0; i < count; ++i)
							++acc[canonical_row_indices[i]];
					}
					else
					{
						for (uint16_t i = 0; i < count; ++i)
						{
							const uint16_t r = row_indices == nullptr ? i : row_indices[i];
							const uint16_t d = d_sel[r];
							Assert(d < dsize);
							acc[canonical_row_indices[i]] += (d_vm->row_is_valid(d) ? 1 : 0);
						}
					}
					for (uint32_t g = 0; g < distinct_count; ++g)
						AddInt64At(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g), agg_off, acc[g]);
					break;
				}
				const auto *vm = chunk.try_validity(agg.src_col_idx);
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
					AddInt64At(DenseSmallGroupRowPtr<UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, g), agg_off, acc[g]);
				break;
			}
			case TdcAggKind::MIN_INT64:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, false, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
				}
				break;
			}
			case TdcAggKind::MAX_INT64:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
				}
				break;
			}
			case TdcAggKind::MAX_NUMERIC:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, true, UseGroupPtrs>(tdc_base, row_width, group_row_ptrs, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						YAAP_ERROR("pg_yaap: unsupported physical bank type %u for aggregate kind %u",
						           static_cast<unsigned>(in_bank), static_cast<unsigned>(agg.kind));
				}
				break;
			}
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::STDDEV_POP:
			case TdcAggKind::VAR_SAMP:
			case TdcAggKind::VAR_POP:
			case TdcAggKind::GENERIC_CALLBACK:
			case TdcAggKind::LIST_AGG:
				break;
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
                                 TupleDataCollection *tdc,
                                 dsa_area *dsa,
                                 buffer::YaapBufferSharedState *buffer_state)
{
	UpdateAggregatesGatherDenseSmallImpl<false>(layout,
		tdc_base,
		row_width,
		nullptr,
		canonical_row_indices,
		chunk,
		row_indices,
		count,
		distinct_count,
		tdc,
		dsa,
		buffer_state);
}

void
UpdateAggregatesGatherDenseSmallPtrs(const TupleDataLayout *layout,
                                     uint8_t *const *group_row_ptrs,
                                     const uint32_t *canonical_row_indices,
                                     const PipelineChunk &chunk,
                                     const uint16_t *row_indices,
                                     uint16_t count,
                                     uint32_t distinct_count)
{
	Assert(layout != nullptr && group_row_ptrs != nullptr);
	UpdateAggregatesGatherDenseSmallImpl<true>(layout,
		nullptr,
		layout->row_width,
		group_row_ptrs,
		canonical_row_indices,
		chunk,
		row_indices,
		count,
		distinct_count,
		nullptr,
		nullptr,
		nullptr);
}

void
CombineAggregates(const TupleDataLayout *layout,
                  uint8_t *dst_row,
                  const uint8_t *src_row,
                  TupleDataCollection *dst_tdc,
                  const TupleDataCollection *src_tdc,
                  dsa_area *dsa)
{
	Assert(layout != nullptr && dst_row != nullptr && src_row != nullptr);

	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
				yaap::core::agg_kernels::Int64SumStateOps::Combine(
					dst_row + agg.offset, src_row + agg.offset);
				break;
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
				yaap::core::agg_kernels::CountStateOps::Combine(
					dst_row + agg.offset, src_row + agg.offset);
				break;
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
				yaap::core::agg_kernels::DecimalSumStateOps::Combine(dst_row + agg.offset, src_row + agg.offset);
				break;
			case TdcAggKind::STDDEV_SAMP:
			case TdcAggKind::STDDEV_POP:
			case TdcAggKind::VAR_SAMP:
			case TdcAggKind::VAR_POP:
				yaap::core::agg_kernels::WelfordStddevStateOps::Combine(dst_row + agg.offset, src_row + agg.offset);
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
				yaap::core::agg_kernels::Int64MinMaxOps::CombineWithFlag(
					dst_row + agg.offset, src_row + agg.offset, agg.kind == TdcAggKind::MAX_INT64);
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				yaap::core::agg_kernels::Int64MinMaxOps::CombineSentinel(
					dst_row + agg.offset, src_row + agg.offset, agg.kind == TdcAggKind::MAX_NUMERIC);
				break;
			case TdcAggKind::MIN_INT128:
			case TdcAggKind::MAX_INT128:
				yaap::core::agg_kernels::Wide128MinMaxOps::Combine(
					dst_row + agg.offset, src_row + agg.offset, agg.kind == TdcAggKind::MAX_INT128);
				break;
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			{
				TdcStringRef src_ref{};
				std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
				if (IsUninitializedTdcStringAgg(src_ref))
					break;
				const char *src_ptr = TdcStringRefDataPtr(
					src_ref,
					src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
				if (src_ref.len != 0 && src_ptr == nullptr)
					YAAP_ERROR("pg_yaap: MIN/MAX STRING_REF combine missing source heap backing");
				UpdateStringMinMaxAgg(dst_tdc, dst_row, agg.offset, src_ptr, src_ref.len,
					agg.kind == TdcAggKind::MAX_STRING,
					agg.input_flags,
					agg.collation_oid);
				break;
			}
			case TdcAggKind::GENERIC_CALLBACK:
			{
				const auto *fn = ResolveGenericCallbackAggOrError(agg);
				fn->combine(dst_row + agg.offset, src_row + agg.offset);
				break;
			}
			case TdcAggKind::LIST_AGG:
				CombineAggListState(dst_row + agg.offset,
					const_cast<uint8_t *>(src_row) + agg.offset,
					dsa);
				break;
		}
	}

	/* Suppress -Wunused-but-set-variable if asserts compiled out. */
	(void) layout;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
