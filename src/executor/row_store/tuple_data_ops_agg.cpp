#include "functions/kernels/agg_state_kernels.hpp"
#include "row_store/tuple_data_ops_internal.hpp"
#include "jit/yaap_jit_abi_bridge.hpp"
#include "vector/yaap_jit_kernel_host.hpp"
#include "types/temporal_compare.hpp"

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
                      uint8_t input_flags, Oid collation_oid)
{
	if ((input_flags & kTdcColFlagIsInterval) != 0)
		return yaap::core::CompareIntervalBytes(a, alen, b, blen);
	if ((input_flags & kTdcColFlagIsTimetz) != 0)
		return yaap::core::CompareTimetzBytes(a, alen, b, blen);
	if ((input_flags & kTdcColFlagTrimsTrailingSpaces) != 0)
	{
		alen = TrimAggTrailingSpacesLen(a, alen);
		blen = TrimAggTrailingSpacesLen(b, blen);
	}
	return yaap::postgres::PgEdgeCodec::CompareTextCollation(a, alen, b, blen, collation_oid);
}


static inline void
UpdateStringMinMaxAgg(TupleDataCollection *tdc,
                      uint8_t *row_ptr,
                      uint16_t agg_offset,
                      const char *cand_ptr,
                      uint32_t cand_len,
                      bool is_max,
                      uint8_t input_flags,
                      Oid collation_oid)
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
			elog(ERROR, "pg_yaap: MIN/MAX STRING_REF update missing heap backing");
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



/* Phase 2 + Phase 4: Adaptive TupleDataLayout-Specialized Compiled Aggregation */
static bool
AggPhysToJitInputPhys(yaap::core::PhysicalType pt, uint8_t &out_phys) noexcept
{
	switch (yaap::core::CanonicalBankType(pt))
	{
		case yaap::core::PhysicalType::INT8:   out_phys = YAAP_AGG_IN_UINT8;  return true;
		case yaap::core::PhysicalType::INT16:  out_phys = YAAP_AGG_IN_INT16;  return true;
		case yaap::core::PhysicalType::INT32:  out_phys = YAAP_AGG_IN_INT32;  return true;
		case yaap::core::PhysicalType::UINT32: out_phys = YAAP_AGG_IN_UINT32; return true;
		case yaap::core::PhysicalType::INT64:  out_phys = YAAP_AGG_IN_INT64;  return true;
		default: return false;
	}
}

static bool
BuildAggJitPlan(const TupleDataLayout *layout,
                YaapAggJitDescABI *out_descs,
                uint16_t *out_in_slots,
                uint16_t &out_num_in_cols) noexcept
{
	if (layout == nullptr || layout->aggregate_count < 2 || layout->aggregate_count > kAggDeltaMaxAggs)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	out_num_in_cols = 0;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.filter_col_idx != UINT16_MAX || agg.agg_flags != 0)
			return false;
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_INT64:
			case TdcAggKind::MAX_NUMERIC:
				break;
			default:
				return false;
		}
		YaapAggJitDescABI &d = out_descs[a];
		d.kind = static_cast<uint8_t>(agg.kind);
		d.state_offset = agg.offset;
		if (agg.kind == TdcAggKind::COUNT_STAR)
		{
			d.input_phys = YAAP_AGG_IN_INT64;
			d.src_col_idx = 0;
			continue;
		}
		if (agg.src_col_idx >= kDataChunkMaxSlots)
			return false;
		if (!AggPhysToJitInputPhys(agg.input_phys, d.input_phys))
			return false;
		uint16_t mapped = UINT16_MAX;
		for (uint16_t c = 0; c < out_num_in_cols; ++c)
		{
			if (out_in_slots[c] == agg.src_col_idx)
			{
				mapped = c;
				break;
			}
		}
		if (mapped == UINT16_MAX)
		{
			mapped = out_num_in_cols++;
			out_in_slots[mapped] = agg.src_col_idx;
		}
		d.src_col_idx = mapped;
	}
	return true;
}

struct LocalAggLayoutJitSlot {
	uint64_t                   epoch = 0;
	const TupleDataLayout     *layout_ptr = nullptr;
	uint32_t                   row_width = 0;
	uint16_t                   agg_count = 0;
	uint16_t                   num_in_cols = 0;
	uint64_t                   agg_sig_hash = 0;
	uint64_t                   observed_rows = 0;
	bool                       analyzed = false;
	bool                       eligible = false;
	bool                       compile_failed = false;
	YaapCompiledAggGatherFn    gather_fn = nullptr;
	YaapCompiledAggBatchPtrsFn batch_fn = nullptr;
	uint16_t                   in_slots[kAggDeltaMaxAggs]{};
	YaapAggJitDescABI          descs[kAggDeltaMaxAggs]{};
};

static inline uint64_t
ComputeAggLayoutFastSig(const TupleDataLayout *layout) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	h ^= layout->row_width;
	h *= 1099511628211ULL;
	h ^= layout->aggregate_count;
	h *= 1099511628211ULL;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const uint64_t packed =
			(static_cast<uint64_t>(aggs[a].kind)) |
			(static_cast<uint64_t>(aggs[a].input_phys) << 8) |
			(static_cast<uint64_t>(aggs[a].src_col_idx) << 16) |
			(static_cast<uint64_t>(aggs[a].offset) << 32) |
			(static_cast<uint64_t>(aggs[a].agg_flags) << 48);
		h ^= packed ^ (static_cast<uint64_t>(aggs[a].filter_col_idx) << 24);
		h *= 1099511628211ULL;
	}
	return h;
}

static LocalAggLayoutJitSlot *
ResolveLocalAggJitSlot(const TupleDataLayout *layout, uint16_t batch_rows) noexcept
{
	if (layout == nullptr || layout->aggregate_count < 2 || layout->aggregate_count > kAggDeltaMaxAggs)
		return nullptr;
	static constexpr uint32_t kCacheSlots = 32;
	static LocalAggLayoutJitSlot cache[kCacheSlots]{};

	const uint64_t cur_epoch = pg_yaap_jit_kernel_cache_epoch();
	const uintptr_t raw = reinterpret_cast<uintptr_t>(layout);
	const uint32_t idx0 = static_cast<uint32_t>((raw >> 5) ^ (raw >> 13)) & (kCacheSlots - 1u);
	const uint32_t idx1 = (idx0 + 1u) & (kCacheSlots - 1u);
	const uint64_t sig = ComputeAggLayoutFastSig(layout);

	auto matches = [&](const LocalAggLayoutJitSlot &s) noexcept {
		return s.epoch == cur_epoch &&
			   s.layout_ptr == layout &&
			   s.row_width == layout->row_width &&
			   s.agg_count == layout->aggregate_count &&
			   s.agg_sig_hash == sig;
	};

	LocalAggLayoutJitSlot *slot = nullptr;
	if (matches(cache[idx0]))
		slot = &cache[idx0];
	else if (matches(cache[idx1]))
		slot = &cache[idx1];
	else
	{
		slot = (cache[idx0].epoch != cur_epoch || cache[idx0].observed_rows <= cache[idx1].observed_rows)
			? &cache[idx0] : &cache[idx1];
		*slot = LocalAggLayoutJitSlot{};
		slot->epoch = cur_epoch;
		slot->layout_ptr = layout;
		slot->row_width = layout->row_width;
		slot->agg_count = layout->aggregate_count;
		slot->agg_sig_hash = sig;
		slot->analyzed = true;
		slot->eligible = BuildAggJitPlan(layout, slot->descs, slot->in_slots, slot->num_in_cols);
	}

	if (!slot->eligible || slot->compile_failed)
		return nullptr;

	slot->observed_rows += batch_rows;
	if (slot->gather_fn == nullptr || slot->batch_fn == nullptr)
	{
		/* Count full 2048-row logical chunks rather than per-partition micro-batches
		 * so 32-partition HashAggregate does not prematurely compile on chunk #1. */
		const uint32_t equiv_chunks = static_cast<uint32_t>(
			(slot->observed_rows + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE);
		const bool should_compile = pg_yaap_jit_should_compile_adaptive(equiv_chunks);

		YaapAggJitRequest req{};
		req.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
		req.opt_tier = YAAP_JIT_OPT_LIGHT_O1;
		req.row_width = slot->row_width;
		req.agg_count = slot->agg_count;
		req.num_in_cols = slot->num_in_cols;
		req.aggs = slot->descs;

		if (!pg_yaap_get_or_compile_agg_kernel(
				&req, !should_compile, &slot->gather_fn, &slot->batch_fn) ||
			slot->gather_fn == nullptr || slot->batch_fn == nullptr)
		{
			if (should_compile)
				slot->compile_failed = true;
			return nullptr;
		}
	}
	return slot;
}

static bool
TryUpdateAggregatesJitGather(const TupleDataLayout *layout,
                             uint8_t *tdc_base,
                             const uint32_t *canonical_row_indices,
                             const PipelineChunk &chunk,
                             const uint16_t *row_indices,
                             uint16_t count)
{
	if (!pg_yaap_jit_is_enabled())
		return false;
	LocalAggLayoutJitSlot *slot = ResolveLocalAggJitSlot(layout, count);
	if (slot == nullptr || slot->gather_fn == nullptr)
		return false;

	YaapColumnSliceABI in_slices[kAggDeltaMaxAggs];
	for (uint16_t c = 0; c < slot->num_in_cols; ++c)
		in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, slot->in_slots[c]);

	YaapJitRuntimeContext jctx{};
	jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	return slot->gather_fn(&jctx, tdc_base, canonical_row_indices, in_slices, row_indices, count) == YAAP_JIT_STATUS_OK;
}

static bool
TryUpdateAggregatesJitBatch(const TupleDataLayout *layout,
                            uint8_t **row_ptrs,
                            const PipelineChunk &chunk,
                            const uint16_t *row_indices,
                            uint16_t count)
{
	if (!pg_yaap_jit_is_enabled())
		return false;
	LocalAggLayoutJitSlot *slot = ResolveLocalAggJitSlot(layout, count);
	if (slot == nullptr || slot->batch_fn == nullptr)
		return false;

	YaapColumnSliceABI in_slices[kAggDeltaMaxAggs];
	for (uint16_t c = 0; c < slot->num_in_cols; ++c)
		in_slices[c] = yaap::core::jit::BindReadColumnSlice(chunk, slot->in_slots[c]);

	YaapJitRuntimeContext jctx{};
	jctx.abi_version = YAAP_JIT_RUNTIME_ABI_VERSION;
	return slot->batch_fn(&jctx, row_ptrs, in_slices, row_indices, count) == YAAP_JIT_STATUS_OK;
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
	if (TryUpdateAggregatesJitBatch(layout, row_ptrs, chunk, row_indices, count))
		return;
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

	if (TryUpdateAggregatesJitGather(layout, tdc_base, canonical_row_indices, chunk, row_indices, count))
		return;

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
				uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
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
			uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
			flush_group(rp, g, cnt[g]);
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
                                 TupleDataCollection *tdc,
                                 dsa_area *dsa,
                                 buffer::YaapBufferSharedState *buffer_state)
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
			                 tdc_base + static_cast<size_t>(canonical_row_indices[i]) * row_width,
			                 chunk, r, tdc, dsa, buffer_state);
		}
		return;
	}
	bool agg_slot_encoded = false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = aggs[a];
		if (agg.kind == TdcAggKind::COUNT_STAR)
			continue;
		const uint16_t s = agg.src_col_idx;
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
			if (TryUpdateAggregatesJitGather(layout, tdc_base, canonical_row_indices, chunk, row_indices, count))
				return;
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
		if (TryUpdateAggregatesJitGather(layout, tdc_base, canonical_row_indices, chunk, seq_rows, count))
			return;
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
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				const uint16_t vm_len = chunk.count;
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(vm_len)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int64_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int16_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumInt(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), eff_vm,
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
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				const auto *eff_vm = (vm != nullptr && vm->has_any_null(chunk.count)) ? vm : nullptr;
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT128:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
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
										uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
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
										uint8_t *rp = tdc_base + static_cast<size_t>(g) * row_width;
										yaap::core::agg_kernels::DecimalSumStateOps::AddFinite(
											rp + agg_off, WideIntFromInt64(acc64[g]), group_counts[g]);
									}
								}
								break;
							}
						}
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int64_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					}
					case yaap::core::PhysicalType::INT32:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_int16_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), eff_vm,
							have_group_counts, group_counts);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallSumWide(tdc_base, row_width, agg_off, canonical_row_indices, row_indices,
							count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), eff_vm,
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
					AddInt64At(tdc_base + static_cast<size_t>(g) * row_width, agg_off, acc[g]);
				break;
			}
			case TdcAggKind::MIN_INT64:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, false>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MAX_INT64:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxIntHasVal<int64_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxIntHasVal<int32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxIntHasVal<int16_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxIntHasVal<uint32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxIntHasVal<uint8_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
						break;
					default:
						Assert(false);
						break;
				}
				break;
			}
			case TdcAggKind::MAX_NUMERIC:
			{
				const auto *vm = chunk.try_validity(agg.src_col_idx);
				switch (in_bank)
				{
					case yaap::core::PhysicalType::INT64:
						DenseSmallMinMaxInt<int64_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int64_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT32:
						DenseSmallMinMaxInt<int32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT16:
						DenseSmallMinMaxInt<int16_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_int16_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::UINT32:
						DenseSmallMinMaxInt<uint32_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint32_col(agg.src_col_idx), vm);
						break;
					case yaap::core::PhysicalType::INT8:
						DenseSmallMinMaxInt<uint8_t, true>(tdc_base, row_width, agg_off, canonical_row_indices,
							row_indices, count, distinct_count, chunk.try_uint8_col(agg.src_col_idx), vm);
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
					elog(ERROR, "pg_yaap: MIN/MAX STRING_REF combine missing source heap backing");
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
