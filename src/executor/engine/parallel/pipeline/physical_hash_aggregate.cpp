#include "core/dsa_allocation.hpp"
#include "parallel/pipeline/physical_hash_aggregate.hpp"
#include "parallel/pipeline/physical_perfect_hash_aggregate.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/varlena.h"

extern int pg_yaap_parallel_max_workers;
extern bool pg_yaap_trace_hooks;
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "core/data_chunk.hpp"
#include "parallel/pipeline/cancel.hpp"
#include "parallel/pipeline/dsm_control.hpp"
#include "parallel/pipeline/execution_slots.hpp"
#include "parallel/pipeline/tuple_data_ops.hpp"
#include "parallel/pipeline/types.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr int64_t kDenseAggAvgScaleFactor = 1000000000000LL;
static constexpr uint32_t kMaxSegmentBackedRows = 32768;
static constexpr uint32_t kInitialGlobalPartitionRows = 16384;
/* Small local cardinalities are cheaper in the existing vectorized batch
 * AHT.  The segment-backed row-at-a-time probe is reserved for partitions
 * large enough that avoiding flat growth outweighs its control overhead. */
/* Keep medium-cardinality local aggregation on the batched flat-AHT path.
 * The segmented path spills, but its current per-row probe is much slower
 * than the vectorized batch probe until the implementation gains a batched
 * segmented lookup. */
static constexpr uint32_t kMinLocalSegmentBackedRows = 32768;

static uint32_t PartitionRowCapacity(uint32_t max_groups, uint32_t partition_count);
static uint32_t EffectiveWorkerCount(const ExecCtx &ctx);
static uint32_t InitialPartitionRows(const ExecCtx &ctx, const TupleDataLayout *layout,
	uint32_t estimated_groups, uint32_t partition_count, uint32_t workers);
static void AllocAhtForTdc(ExecCtx &ctx, dsa_pointer tdc_dp, uint32_t row_capacity,
	dsa_pointer *aht_dp, AggregateHashTable **aht_out);
static const TupleDataLayout *ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp);
static TupleDataCollection *ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp);

static inline int64_t
HashAggReadSignedInt64(const PipelineChunk &in,
                       uint8_t slot,
                       uint16_t row,
                       yaap::core::PhysicalType phys)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case PhysicalType::INT8:   return static_cast<int64_t>(in.get_uint8(slot, row));
		case PhysicalType::INT16:  return static_cast<int64_t>(in.get_int16(slot, row));
		case PhysicalType::INT32:  return static_cast<int64_t>(in.get_int32(slot, row));
		case PhysicalType::UINT32: return static_cast<int64_t>(in.get_uint32(slot, row));
		case PhysicalType::INT64:  return in.get_int64(slot, row);
		default:
			elog(ERROR, "pg_yaap: unsupported integer input_phys=%u in hash aggregate",
			     static_cast<unsigned>(phys));
	}
}

static inline NumericWideInt
HashAggReadWideInt(const PipelineChunk &in,
                   uint8_t slot,
                   uint16_t row,
                   yaap::core::PhysicalType phys)
{
	if (yaap::core::CanonicalBankType(phys) == yaap::core::PhysicalType::INT128)
		return in.get_int128(slot, row);
	return WideIntFromInt64(HashAggReadSignedInt64(in, slot, row, phys));
}

static inline double
HashAggReadDouble(const PipelineChunk &in,
                  uint8_t slot,
                  uint16_t row,
                  yaap::core::PhysicalType phys)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case PhysicalType::FLOAT32: return static_cast<double>(in.get_float32(slot, row));
		case PhysicalType::FLOAT64: return in.get_double(slot, row);
		case PhysicalType::INT128:  return static_cast<double>(in.get_int128(slot, row));
		default:
			return static_cast<double>(HashAggReadSignedInt64(in, slot, row, phys));
	}
}

static inline void
HashAggWriteSignedToBank(PipelineChunk &out,
                         uint16_t slot,
                         uint16_t row,
                         yaap::core::PhysicalType phys,
                         int64_t val)
{
	using yaap::core::PhysicalType;
	switch (yaap::core::CanonicalBankType(phys))
	{
		case PhysicalType::INT8:   out.uint8_columns[slot][row] = static_cast<uint8_t>(val); break;
		case PhysicalType::INT16:  out.int16_columns[slot][row] = static_cast<int16_t>(val); break;
		case PhysicalType::INT32:  out.int32_columns[slot][row] = static_cast<int32_t>(val); break;
		case PhysicalType::UINT32: out.uint32_columns[slot][row] = static_cast<uint32_t>(val); break;
		case PhysicalType::INT64:  out.int64_columns[slot][row] = val; break;
		default:
			elog(ERROR, "pg_yaap: unsupported output_phys=%u for integer min/max gather",
			     static_cast<unsigned>(phys));
	}
}

static bool
CollectDistinctCountAggs(const TupleDataLayout *layout,
	uint16_t *out_indices = nullptr,
	uint16_t *out_count = nullptr)
{
	if (out_count != nullptr)
		*out_count = 0;
	if (layout == nullptr)
		return false;
	uint16_t count = 0;
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		if (layout->aggregates[agg_idx].kind != TdcAggKind::COUNT_DISTINCT_NONNULL)
			continue;
		if (count >= kHashAggMaxDistinctAggs)
			elog(ERROR, "pg_yaap: more than %u COUNT(DISTINCT ...) aggregates in one HashAggregate are not supported",
				static_cast<unsigned>(kHashAggMaxDistinctAggs));
		if (out_indices != nullptr)
			out_indices[count] = agg_idx;
		++count;
	}
	if (out_count != nullptr)
		*out_count = count;
	return count > 0;
}

static bool
GetSingleDistinctCountAgg(const TupleDataLayout *layout, uint16_t *out_idx = nullptr)
{
	uint16_t indices[kHashAggMaxDistinctAggs]{};
	uint16_t count = 0;
	if (!CollectDistinctCountAggs(layout, indices, &count))
		return false;
	if (out_idx != nullptr)
		*out_idx = indices[0];
	return true;
}

static bool
IsSingleStateAggregate(const TupleDataLayout *layout)
{
	return layout != nullptr &&
		layout->column_count == 0 &&
		layout->aggregate_count > 0 &&
		!GetSingleDistinctCountAgg(layout);
}

static dsa_pointer
BuildDistinctLayout(dsa_area *dsa, const TupleDataLayout *layout,
	uint16_t distinct_agg_idx)
{
	const TdcAggregateDesc &distinct_agg = layout->aggregates[distinct_agg_idx];
	/* COUNT(DISTINCT) inputs are normalized to int64 slots by aggregate
	 * lowering (int32 inputs receive an INT32_TO_INT64 projection). */
	TupleDataLayout distinct_layout{};
	TupleDataLayoutInit(&distinct_layout);
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		(void) TupleDataLayoutAppendColumn(&distinct_layout, col.kind, col.src_col_idx,
			col.pg_type_oid, col.numeric_scale, col.flags);
	}
	const TdcColumnKind col_kind = PhysicalTypeToTdcKind(distinct_agg.input_phys);
	if (col_kind == TdcColumnKind::STRING_REF)
	{
		(void) TupleDataLayoutAppendColumn(&distinct_layout, TdcColumnKind::STRING_REF,
			distinct_agg.src_col_idx,
			yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(yaap::core::LogicalType::Varchar()),
			0,
			0);
	}
	else
	{
		Oid oid = InvalidOid;
		if (distinct_agg.numeric_scale != 0 || col_kind == TdcColumnKind::INT128)
			oid = yaap::adapter::postgres::PgEdgeCodec::PgTypeOidForLogicalType(yaap::core::LogicalType::Decimal());
		else
		{
			using yaap::adapter::postgres::PgEdgeCodec;
			using yaap::core::LogicalType;
			switch (col_kind)
			{
				case TdcColumnKind::UINT8:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Boolean()); break;
				case TdcColumnKind::INT16:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Smallint()); break;
				case TdcColumnKind::INT32:   oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Integer()); break;
				case TdcColumnKind::UINT32:  oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::UInteger()); break;
				case TdcColumnKind::FLOAT32: oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Real()); break;
				case TdcColumnKind::FLOAT64: oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Double()); break;
				default:                     oid = PgEdgeCodec::PgTypeOidForLogicalType(LogicalType::Bigint()); break;
			}
		}
		(void) TupleDataLayoutAppendColumn(&distinct_layout, col_kind,
			distinct_agg.src_col_idx,
			oid,
			distinct_agg.numeric_scale,
			distinct_agg.numeric_scale != 0 ? kTdcColFlagIsDecimal : 0);
	}
	TupleDataLayoutSeal(&distinct_layout);
	if (layout->validity_width > 0)
		TupleDataLayoutEnableValidity(&distinct_layout);
	return SerializeTupleDataLayout(distinct_layout, dsa);
}

static void
InitDistinctGlobalPartitions(ExecCtx &ctx, HashAggSharedPayload *payload,
	const TupleDataLayout *layout)
{
	uint16_t distinct_indices[kHashAggMaxDistinctAggs]{};
	uint16_t distinct_count = 0;
	if (!CollectDistinctCountAggs(layout, distinct_indices, &distinct_count))
		return;
	payload->distinct_agg_count = distinct_count;
	const uint32_t per_partition_groups = PartitionRowCapacity(payload->max_groups,
		payload->partition_count);
	const uint32_t workers = EffectiveWorkerCount(ctx);
	const uint32_t target_groups = (layout->column_count == 0)
		? std::max<uint32_t>(payload->max_groups, 1u << 20)
		: std::max<uint32_t>(per_partition_groups, 256u) * payload->partition_count;

	for (uint16_t d = 0; d < distinct_count; ++d)
	{
		const uint16_t distinct_agg_idx = distinct_indices[d];
		payload->distinct_agg_indices[d] = distinct_agg_idx;
		const dsa_pointer dlayout_dp = BuildDistinctLayout(ctx.dsa, layout, distinct_agg_idx);
		const TupleDataLayout *distinct_layout = ResolveLayout(ctx.dsa, dlayout_dp);
		if (distinct_layout == nullptr)
			elog(ERROR, "pg_yaap: failed to publish global distinct aggregate layout");
		const dsa_pointer dparts_dp = dsa_allocate0(ctx.dsa,
			static_cast<size_t>(payload->partition_count) * sizeof(HashAggPartition));
		auto *parts = static_cast<HashAggPartition *>(dsa_get_address(ctx.dsa, dparts_dp));
		const uint32_t initial_rows = (layout->column_count == 0)
			? InitialPartitionRows(ctx, distinct_layout, target_groups,
				payload->partition_count, workers)
			: std::max<uint32_t>(1u, std::min(per_partition_groups, kInitialGlobalPartitionRows));
		for (uint32_t part_idx = 0; part_idx < payload->partition_count; ++part_idx)
		{
			HashAggPartition &part = parts[part_idx];
			LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
			const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(distinct_layout,
				initial_rows);
			part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa, initial_rows,
				distinct_layout->row_width, heap_capacity);
			auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			TupleDataCollectionInit(tdc, initial_rows, distinct_layout->row_width,
				dlayout_dp, heap_capacity);
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, initial_rows, &part.aht_dp, &aht);
		}
		payload->distinct_layout_dps[d] = dlayout_dp;
		payload->distinct_partitions_dps[d] = dparts_dp;
	}
	payload->distinct_layout_dp = payload->distinct_layout_dps[0];
	payload->distinct_partitions_dp = payload->distinct_partitions_dps[0];
}

static void
CopyTdcGroupColumns(const TupleDataLayout *layout,
                    const TupleDataCollection *src_tdc,
                    const uint8_t *src_row,
                    TupleDataCollection *dst_tdc,
                    uint8_t *dst_row)
{
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
		{
			std::memset(dst_row + col.offset, 0, col.width);
			continue;
		}
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = VecStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		VecStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: hash aggregate TDC copy ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout),
			layout->validity_width);
}

static void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	CopyTdcGroupColumns(layout, src_tdc, src_row, dst_tdc, dst_row);

	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			VecStringRef src_ref;
			std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
			if (src_ref.len == 0 && src_ref.offset == kTdcMinMaxStringEmptyOffset)
			{
				std::memcpy(dst_row + agg.offset, &src_ref, sizeof(src_ref));
				continue;
			}
			const char *src_ptr = VecStringRefDataPtr(src_ref,
				src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
			VecStringRef dst_ref;
			if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
				elog(ERROR, "pg_yaap: hash aggregate TDC copy ran out of heap (string agg)");
			std::memcpy(dst_row + agg.offset, &dst_ref, sizeof(dst_ref));
			continue;
		}
		const uint16_t width = TupleDataLayoutAggregateWidth(agg.kind);
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, width);
	}
}

static const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	if (!DsaPointerIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp));
}

static AggregateHashTable *
ResolveAht(dsa_area *dsa, dsa_pointer aht_dp)
{
	if (!DsaPointerIsValid(aht_dp))
		return nullptr;
	return static_cast<AggregateHashTable *>(dsa_get_address(dsa, aht_dp));
}

static void
DestroyAht(ExecCtx &ctx, dsa_pointer aht_dp)
{
	if (!DsaPointerIsValid(aht_dp))
		return;
	auto *aht = ResolveAht(ctx.dsa, aht_dp);
	if (aht != nullptr && DsaPointerIsValid(aht->row_refs_dp))
		buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, aht->row_refs_dp);
	dsa_free(ctx.dsa, aht_dp);
}

static HashAggSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (!DsaPointerIsValid(payload_dp))
		return nullptr;
	return static_cast<HashAggSharedPayload *>(dsa_get_address(dsa, payload_dp));
}

static HashAggPartition *
ResolvePartitions(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->partitions_dp))
		return nullptr;
	return static_cast<HashAggPartition *>(dsa_get_address(dsa, payload->partitions_dp));
}

static uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap_parallel_max_workers));
}

static dsa_pointer *
ResolveLocalRegistry(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_partitions_registry_dp))
		return nullptr;
	return static_cast<dsa_pointer *>(dsa_get_address(dsa, payload->local_partitions_registry_dp));
}

static TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

/* Keep startup storage bounded across the global table and every producer.
 * Estimates describe the whole query, not a reservation for each process.
 * Later inserts retain the existing capacity-growth and spill paths. */
static uint32_t
InitialPartitionRows(const ExecCtx &ctx, const TupleDataLayout *layout,
	uint32_t estimated_groups, uint32_t partition_count, uint32_t workers)
{
	uint32_t rows = std::min(PartitionRowCapacity(estimated_groups, partition_count),
		kInitialGlobalPartitionRows);
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr)
		return rows;
	const uint64_t slots = static_cast<uint64_t>(std::max(1u, workers)) + 1u;
	const uint64_t allowance = budget->hard_limit / 8u /
		(slots * std::max(1u, partition_count));
	while (rows > 16u)
	{
		const uint32_t heap = TupleDataCollectionDefaultHeapCapacity(layout, rows);
		const uint64_t bytes = TupleDataCollectionAllocSize(rows, layout->row_width, heap) +
			AggregateHashTableAllocSize(AggregateHashTableChooseCapacity(rows));
		if (bytes <= allowance)
			break;
		rows = std::max(16u, rows / 2u);
	}
	return rows;
}

static bool
CanUseSegmentBackedLocalTdc(const TupleDataLayout *layout, uint32_t partition_count)
{
	if (layout == nullptr || partition_count == 0)
		return false;
	if (TdcLayoutHasStringAgg(layout))
		return false;
	return true;
}

static bool
LayoutHasStringRef(const TupleDataLayout *layout)
{
	return TdcLayoutHasAnyString(layout);
}

static bool
SegmentBackingFits(const ExecCtx &ctx, const TupleDataLayout *layout,
					 uint32_t row_capacity)
{
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr)
		return false;
	if (ctx.control == nullptr || layout == nullptr || row_capacity == 0 ||
		row_capacity > kMaxSegmentBackedRows ||
		!DsaPointerIsValid(ctx.control->shared_segment_arena_root))
		return false;
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, row_capacity);
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
		ctx.control->shared_segment_arena_root);
	if (arena != nullptr && required <= arena->segment_size)
		return true;
	if (!DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
		return false;
	arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
		ctx.control->large_shared_segment_arena_root);
	return arena != nullptr && required <= arena->segment_size;
}

static bool
TryInitSegmentBackedTdc(ExecCtx &ctx, HashAggPartition &part,
						 dsa_pointer layout_dp, const TupleDataLayout *layout,
							 uint32_t partition_count, uint32_t row_capacity,
							 bool allow_wide_worker_strings = false,
							 bool prefer_large_arena = false)
{
	if (!CanUseSegmentBackedLocalTdc(layout, partition_count) ||
		ctx.control == nullptr ||
		!DsaPointerIsValid(ctx.control->shared_segment_arena_root))
		return false;
	if (!allow_wide_worker_strings && LayoutHasStringRef(layout) && EffectiveWorkerCount(ctx) > 4)
		return false;
	while (row_capacity >= 256u && !SegmentBackingFits(ctx, layout, row_capacity))
		row_capacity /= 2u;
	if (row_capacity < 256u || !SegmentBackingFits(ctx, layout, row_capacity))
		return false;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		return false;
	dsa_pointer arena_dp = ctx.control->shared_segment_arena_root;
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	if (arena == nullptr || row_capacity == 0)
		return false;
	uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, row_capacity);
	const uint64_t required_bytes = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	if (required_bytes > arena->segment_size ||
		(prefer_large_arena && DsaPointerIsValid(ctx.control->large_shared_segment_arena_root)))
	{
		dsa_pointer large_dp = ctx.control->large_shared_segment_arena_root;
		auto *large_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, large_dp);
		if (large_arena != nullptr && required_bytes <= large_arena->segment_size)
		{
			arena_dp = large_dp;
			arena = large_arena;
		}
		else if (required_bytes > arena->segment_size)
			return false;
	}
	/* Fill the chosen segment's full capacity proportionally so high-cardinality
	 * string aggregations don't waste the majority of each fixed segment. */
	const uint64_t fixed_hdr = offsetof(TupleDataCollection, rows);
	if (arena->segment_size > fixed_hdr + layout->row_width)
	{
		const uint64_t usable = arena->segment_size - fixed_hdr;
		const uint64_t cur_payload = required_bytes > fixed_hdr ? required_bytes - fixed_hdr : 0;
		if (cur_payload > 0 && cur_payload < usable)
		{
			uint64_t scaled_rows = (static_cast<uint64_t>(row_capacity) * usable) / cur_payload;
			if (scaled_rows > kMaxSegmentBackedRows)
				scaled_rows = kMaxSegmentBackedRows;
			if (LayoutHasStringRef(layout))
			{
				uint64_t scaled_heap = TupleDataCollectionDefaultHeapCapacity(
					layout, static_cast<uint32_t>(scaled_rows));
				while (scaled_rows > row_capacity &&
					   scaled_rows * layout->row_width + scaled_heap > usable)
				{
					scaled_rows = (scaled_rows * 7u) / 8u;
					scaled_heap = TupleDataCollectionDefaultHeapCapacity(
						layout, static_cast<uint32_t>(scaled_rows));
				}
				if (scaled_rows >= row_capacity &&
					scaled_rows * layout->row_width + scaled_heap <= usable)
				{
					row_capacity = static_cast<uint32_t>(scaled_rows);
					heap_capacity = static_cast<uint32_t>(usable - scaled_rows * layout->row_width);
				}
			}
			else if (scaled_rows >= row_capacity &&
					 scaled_rows * layout->row_width <= usable)
			{
				row_capacity = static_cast<uint32_t>(scaled_rows);
			}
		}
	}
	if (state != nullptr && ctx.control != nullptr && buffer::YaapBufferOverSoftLimit(state))
	{
		const uint64_t need = arena != nullptr ? arena->segment_size : (1024u * 1024u);
		uint64_t freed = 0;
		if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
			freed += buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->large_shared_segment_arena_root,
				&ctx.control->spill_fileset, ctx.mcxt, need);
		if (freed < need && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			(void) buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->shared_segment_arena_root,
				&ctx.control->spill_fileset, ctx.mcxt, need - freed);
	}
	const buffer::YaapSegmentHandle handle = buffer::YaapSharedSegmentArenaAllocate(
		ctx.dsa, state, arena_dp, ExecutionTaskSlot(ctx));
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, handle);
	if (segment == nullptr || arena == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment allocation failed")));
	part.segment_arena_dp = arena_dp;
	part.segment_arena_id = arena->arena_id;
	part.segment_first_desc_dp = segment->self_dp;
	part.segment_desc_dp = segment->self_dp;
	part.segment_id = handle.segment_id;
	part.segment_generation = handle.generation;
	part.segment_row_count = 0;
	part.segment_backed = true;
	part.tdc_dp = segment->payload_dp;
	auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	TupleDataCollectionInit(tdc, row_capacity, layout->row_width, layout_dp, heap_capacity);
	return true;
}

static void
PrepareSegmentForRead(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	buffer::YaapSegmentHandle handle{part.segment_arena_id, part.segment_id, part.segment_generation};
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, part.segment_arena_dp, handle);
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate local segment missing")));
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	(void) state;
}

/* Preserve the shared handle and its accounting while evicting immutable local
 * pages.  The combine reader reloads and retires one page at a time; spilling
 * must never turn an entire partition into an uncharged private allocation. */
static void
MaybeSpillLocalPartition(ExecCtx &ctx, HashAggPartition &part, uint32_t partition_id)
{
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || !buffer::YaapBufferOverSoftLimit(state))
		return;
	if (ctx.control == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate spill control missing")));
	buffer::YaapSpillStore store(ctx.mcxt);
	bool store_attached = false;
	for (dsa_pointer dp = part.segment_first_desc_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: hash aggregate local spill descriptor missing")));
		const dsa_pointer next = segment->chain_next_dp;
		if (pg_atomic_read_u32(&segment->state) !=
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			dp = next;
			continue;
		}
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		buffer::YaapSpillStore *store_ptr = nullptr;
		if (segment->spill_extent.file_name[0] == '\0')
		{
			if (!store_attached)
			{
				store.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
				store_attached = true;
			}
			store_ptr = &store;
		}
		buffer::YaapSpillExtent extent{};
		if (!buffer::YaapSharedSegmentSpill(ctx.dsa, state, handle,
			part.segment_arena_dp, store_ptr, &extent))
			ereport(ERROR, (errmsg("pg_yaap: hash aggregate local segment spill failed")));
		dp = next;
	}
}

static void
SpillLocalPartitionPublishedChain(ExecCtx &ctx, HashAggPartition &part,
								  uint32_t partition_id, bool include_tail,
								  uint64_t target_resident,
								  const buffer::YaapSharedSegmentDesc *exclude_seg = nullptr)
{
	(void) partition_id;
	if (!part.segment_backed || ctx.control == nullptr)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || buffer::YaapBufferResidentBytes(state) <= target_resident)
		return;
	if (include_tail)
		PrepareSegmentForRead(ctx, part);
	buffer::YaapSpillStore store(ctx.mcxt);
	bool store_attached = false;
	for (dsa_pointer dp = part.segment_first_desc_dp; DsaPointerIsValid(dp);)
	{
		if (buffer::YaapBufferResidentBytes(state) <= target_resident)
			break;
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			break;
		const dsa_pointer next = segment->chain_next_dp;
		if ((!include_tail && dp == part.segment_desc_dp) || segment == exclude_seg)
		{
			dp = next;
			continue;
		}
		if (pg_atomic_read_u32(&segment->state) !=
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			pg_atomic_read_u32(&segment->readers) != 0)
		{
			dp = next;
			continue;
		}
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		buffer::YaapSpillStore *store_ptr = nullptr;
		if (segment->spill_extent.file_name[0] == '\0')
		{
			if (!store_attached)
			{
				store.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
				store_attached = true;
			}
			store_ptr = &store;
		}
		buffer::YaapSpillExtent extent{};
		buffer::YaapSharedSegmentSpill(ctx.dsa, state, handle,
			part.segment_arena_dp, store_ptr, &extent);
		dp = next;
	}
}

static void
SyncSegmentUsed(ExecCtx &ctx, HashAggPartition &part, const TupleDataCollection *tdc)
{
	if (!part.segment_backed || tdc == nullptr)
		return;
	auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
		dsa_get_address(ctx.dsa, part.segment_desc_dp));
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment descriptor missing")));
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->row_count));
	const uint32_t heap_used = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->heap_used));
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? tdc->row_capacity : row_count) * tdc->row_width +
		heap_used;
	if (used > segment->capacity)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment payload exceeds capacity")));
	segment->used = static_cast<uint32_t>(used);
}

static void
CleanupPartitionSpillState(ExecCtx &ctx, HashAggPartition &part)
{
	while (DsaPointerIsValid(part.local_spill_head_dp))
	{
		const dsa_pointer batch_dp = part.local_spill_head_dp;
		auto *batch = static_cast<HashAggSpilledBatch *>(dsa_get_address(ctx.dsa, batch_dp));
		if (batch == nullptr)
			break;
		const dsa_pointer next_dp = batch->next_dp;
		if (ctx.control != nullptr && batch->extent.file_name[0] != '\0')
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_lflush_cleanup");
			spill.DeleteSharedFile(batch->extent.file_name);
		}
		dsa_free(ctx.dsa, batch_dp);
		part.local_spill_head_dp = next_dp;
	}
	if (DsaPointerIsValid(part.flat_spill_extent_dp))
	{
		auto *extent = static_cast<buffer::YaapSpillExtent *>(
			dsa_get_address(ctx.dsa, part.flat_spill_extent_dp));
		if (extent != nullptr && ctx.control != nullptr && extent->file_name[0] != '\0')
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_flat_cleanup");
			spill.DeleteSharedFile(extent->file_name);
		}
		dsa_free(ctx.dsa, part.flat_spill_extent_dp);
		part.flat_spill_extent_dp = InvalidDsaPointer;
	}
}

static void
ReleasePartitionBacking(ExecCtx &ctx, HashAggPartition &part)
{
	CleanupPartitionSpillState(ctx, part);
	if (DsaPointerIsValid(part.aht_dp))
		DestroyAht(ctx, part.aht_dp);
	if (DsaPointerIsValid(part.tdc_dp) && !part.segment_backed)
		dsa_free(ctx.dsa, part.tdc_dp);
	if (part.segment_backed)
	{
		auto *state = ResolveBufferState(ctx);
		for (dsa_pointer desc_dp = part.segment_first_desc_dp;
			 DsaPointerIsValid(desc_dp);)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, desc_dp));
			if (segment == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment descriptor missing during release")));
			const dsa_pointer next_dp = segment->chain_next_dp;
			const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
				segment->generation};
			if (state == nullptr || !buffer::YaapSharedSegmentRetire(
					ctx.dsa, state, part.segment_arena_dp, handle, true))
				ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment retire failed")));
			desc_dp = next_dp;
		}
	}
	part.aht_dp = InvalidDsaPointer;
	part.tdc_dp = InvalidDsaPointer;
	part.segment_arena_dp = InvalidDsaPointer;
	part.segment_arena_id = 0;
	part.segment_first_desc_dp = InvalidDsaPointer;
	part.segment_desc_dp = InvalidDsaPointer;
	part.segment_row_count = 0;
	part.segment_backed = false;
	part.combine_done = false;
	part.all_spilled = false;
}

static void
RetireSegmentBackingAfterGrow(ExecCtx &ctx, dsa_pointer arena_dp,
							  uint32_t segment_id, uint32_t generation)
{
	auto *state = ResolveBufferState(ctx);
	/* The arena id is encoded in the partition metadata; grow callers use
	 * the old segment's arena and pass it through the dsa pointer below. */
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	if (arena == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment arena missing during grow")));
	buffer::YaapSegmentHandle handle{arena->arena_id, segment_id, generation};
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, handle);
	if (state == nullptr || segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment missing during grow")));
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	if (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, arena_dp, handle, true))
		 ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment retire during grow failed")));
}

/* Append one complete local partition to the stable global segment chain.
 * The writer object is reconstructed from the shared tail on every combine
 * call; only the chain links and row-reference directory are persistent. */
static void
GrowSegmentedAhtToCapacity(ExecCtx &ctx, HashAggPartition &part,
						   uint32_t row_count, const TupleDataLayout *layout,
						   uint32_t target_capacity);

static void
GrowSegmentedLocalAht(ExecCtx &ctx, HashAggPartition &part,
					 uint32_t row_count, const TupleDataLayout *layout);

static inline uint64_t
HashAggCombineResidentTarget(const buffer::YaapBufferSharedState *state)
{
	return state == nullptr ? 0 : std::max<uint64_t>((state->soft_limit * 3u) / 4u, 1u);
}

static bool
EvictIdleGlobalHashAggSegments(ExecCtx &ctx,
							   HashAggPartition *partitions,
							   uint32_t partition_count,
							   uint32_t exclude_part_id,
							   const buffer::YaapSharedSegmentDesc *exclude_seg,
							   uint64_t target_resident,
							   bool only_combine_done);

static void
EvictCompletedGlobalHashAggPartitions(ExecCtx &ctx, HashAggGlobalSinkState &global,
										uint32_t exclude_part_id,
										uint64_t target_resident = UINT64_MAX);

static void
CombineLocalRowsIntoSegmentedGlobal(ExecCtx &ctx,
								 HashAggPartition &global_part,
								 const TupleDataCollection *local_tdc,
								 dsa_pointer layout_dp,
								 const TupleDataLayout *layout,
								 HashAggGlobalSinkState *global = nullptr,
								 uint32_t current_part_id = UINT32_MAX)
{
	if (!global_part.segment_backed || local_tdc == nullptr || layout == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: invalid segmented global hash aggregate state")));
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&local_tdc->row_count));
	if (row_count == 0)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate buffer state missing")));
	auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		dsa_get_address(ctx.dsa, global_part.segment_desc_dp));
	auto *first = static_cast<buffer::YaapSharedSegmentDesc *>(
		dsa_get_address(ctx.dsa, global_part.segment_first_desc_dp));
	if (tail == nullptr || first == nullptr || !DsaPointerIsValid(tail->payload_dp))
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate chain is incomplete")));
	auto *tail_store = static_cast<TupleDataCollection *>(
		dsa_get_address(ctx.dsa, tail->payload_dp));
	if (tail_store == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate tail is missing")));

	buffer::YaapSegmentedTdc writer;
	buffer::YaapSegmentedTdcInit(&writer, global_part.segment_arena_dp,
		layout_dp, ExecutionTaskSlot(ctx),
			tail_store->row_width, tail_store->row_capacity, tail_store->heap_capacity,
			0, "hash aggregate global combine");
	writer.first = buffer::YaapSegmentHandle{first->arena_id, first->segment_id,
		first->generation};
	writer.active = buffer::YaapSegmentHandle{tail->arena_id, tail->segment_id,
		tail->generation};
	writer.segment_count = 1;
	writer.row_count = global_part.segment_row_count;

	constexpr uint32_t kCombineBatch = 64;
	std::array<uint64_t, kCombineBatch> hashes;
	AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
	if (aht == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate AHT missing")));
	const bool global_initially_empty = (global_part.segment_row_count == 0);
	const bool fast_single_key = (layout->column_count == 1 &&
		(layout->columns[0].kind == TdcColumnKind::INT32 ||
		 layout->columns[0].kind == TdcColumnKind::INT64));
	const uint64_t null_key_hash = fast_single_key && layout->validity_width > 0
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
		: 0;

	for (uint32_t base = 0; base < row_count; base += kCombineBatch)
	{
		if (PipelineCancelRequested(ctx))
			return;
		if (global != nullptr &&
			buffer::YaapBufferResidentBytes(state) > HashAggCombineResidentTarget(state))
			EvictCompletedGlobalHashAggPartitions(ctx, *global, current_part_id);
		const uint32_t batch = std::min(kCombineBatch, row_count - base);
		if (fast_single_key)
		{
			const TdcColumnDesc &col0 = layout->columns[0];
			const bool has_val = (layout->validity_width > 0);
			if (col0.kind == TdcColumnKind::INT64)
			{
				for (uint32_t i = 0; i < batch; ++i)
				{
					const uint8_t *src_row = TupleDataCollectionGetRowConst(local_tdc, base + i);
					if (has_val && TupleDataLayoutColumnIsNull(layout, src_row, 0))
						hashes[i] = null_key_hash;
					else
					{
						int64_t v;
						std::memcpy(&v, src_row + col0.offset, sizeof(v));
						hashes[i] = HashSingleGroupInt64Value(v);
					}
				}
			}
			else
			{
				for (uint32_t i = 0; i < batch; ++i)
				{
					const uint8_t *src_row = TupleDataCollectionGetRowConst(local_tdc, base + i);
					if (has_val && TupleDataLayoutColumnIsNull(layout, src_row, 0))
						hashes[i] = null_key_hash;
					else
					{
						int32_t v;
						std::memcpy(&v, src_row + col0.offset, sizeof(v));
						hashes[i] = HashSingleGroupInt32Value(v);
					}
				}
			}
		}
		else
		{
			for (uint32_t i = 0; i < batch; ++i)
			{
				const uint8_t *src_row = TupleDataCollectionGetRowConst(local_tdc, base + i);
				hashes[i] = HashGroupRow(layout, local_tdc, src_row);
			}
		}
		while (static_cast<uint64_t>(global_part.segment_row_count + batch) * 3u >=
			   static_cast<uint64_t>(aht->capacity) * 2u)
		{
			GrowSegmentedLocalAht(ctx, global_part,
				global_part.segment_row_count, layout);
			aht = ResolveAht(ctx.dsa, global_part.aht_dp);
			if (aht == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate AHT missing after grow")));
		}
		AggregateHashTableCombineRowBatchSegmented(aht, ctx.dsa, global_part.segment_arena_dp,
			state, &writer, &global_part.segment_row_count, layout, local_tdc, base, batch,
			hashes.data(), global_initially_empty);
	}
	global_part.segment_desc_dp = buffer::YaapSharedSegmentResolve(ctx.dsa,
		global_part.segment_arena_dp, writer.active)->self_dp;
	auto *new_tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		dsa_get_address(ctx.dsa, global_part.segment_desc_dp));
	global_part.segment_id = new_tail->segment_id;
	global_part.segment_generation = new_tail->generation;
	global_part.tdc_dp = new_tail->payload_dp;
}

static void
SealPublishHashAggGlobalTail(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed || !DsaPointerIsValid(part.segment_desc_dp))
		return;
	auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		dsa_get_address(ctx.dsa, part.segment_desc_dp));
	if (tail == nullptr ||
		pg_atomic_read_u32(&tail->state) !=
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		return;
	auto *store = static_cast<TupleDataCollection *>(
		dsa_get_address(ctx.dsa, tail->payload_dp));
	if (store == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate tail store missing")));
	const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
			pg_atomic_read_u32(&store->row_count)) * store->row_width + heap_used;
	if (used > tail->capacity)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate tail exceeds capacity")));
	buffer::YaapSharedSegmentSetUsed(tail, static_cast<uint32_t>(used));
	buffer::YaapSharedSegmentSeal(tail);
	buffer::YaapSharedSegmentPublish(tail);
}

static bool
SpillHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part,
							uint32_t partition_id,
							uint64_t resident_threshold = UINT64_MAX,
							const buffer::YaapSharedSegmentDesc *exclude_seg = nullptr);

static void
EnsureHashAggGlobalSegmentResident(ExecCtx &ctx,
								   dsa_pointer arena_dp,
								   buffer::YaapSharedSegmentDesc *segment,
								   HashAggPartition *partitions = nullptr,
								   uint32_t partition_count = 0,
								   uint32_t current_part_id = UINT32_MAX,
								   HashAggGlobalSinkState *global = nullptr)
{
	if (segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate global segment is missing")));
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
		segment->generation};
	auto *buffer_state = ResolveBufferState(ctx);
	for (uint32_t attempt = 0; attempt < 256; ++attempt)
	{
		const uint32_t cur_state = pg_atomic_read_u32(&segment->state);
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			if (ctx.control == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: hash aggregate global spill control missing")));
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset,
				segment->spill_extent.file_name);
			if (buffer::YaapSharedSegmentReload(ctx.dsa, buffer_state, handle,
				arena_dp, &spill, segment->spill_extent))
				break;
		}
		const uint32_t after_state = pg_atomic_read_u32(&segment->state);
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			bool freed = false;
			if (buffer_state != nullptr)
			{
				if (ctx.control != nullptr)
				{
					if (DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
						buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, buffer_state,
							ctx.control->shared_segment_arena_root) > 0)
						freed = true;
					if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
						buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, buffer_state,
							ctx.control->large_shared_segment_arena_root) > 0)
						freed = true;
				}
				if (global != nullptr)
				{
					const uint64_t before = buffer::YaapBufferResidentBytes(buffer_state);
					EvictCompletedGlobalHashAggPartitions(ctx, *global, current_part_id, 0);
					freed = freed || buffer::YaapBufferResidentBytes(buffer_state) < before;
				}
				else if (partitions != nullptr && partition_count > 0)
				{
					freed = EvictIdleGlobalHashAggSegments(ctx, partitions, partition_count,
						current_part_id, segment, 0, false) || freed;
				}
				if (!freed && ctx.control != nullptr)
				{
					const buffer::YaapSegmentHandle excl{segment->arena_id, segment->segment_id, segment->generation};
					if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
						buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
							ctx.control->large_shared_segment_arena_root,
							&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, excl) > 0)
						freed = true;
					if (!freed && DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
						buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
							ctx.control->shared_segment_arena_root,
							&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, excl) > 0)
						freed = true;
				}
			}
			if (!freed)
				pg_usleep(200L);
			continue;
		}
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING))
		{
			pg_usleep(100L);
			continue;
		}
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate global spill reload entered invalid state (%u)",
			after_state)));
	}
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	const uint32_t final_state = pg_atomic_read_u32(&segment->state);
	if (final_state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
		!DsaPointerIsValid(segment->payload_dp))
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate global segment is not readable (state=%u payload_valid=%d seg_cap=%u resident=%llu hard=%llu dsa_total=%zu dsa_limit=%llu)",
			final_state, DsaPointerIsValid(segment->payload_dp) ? 1 : 0, segment->capacity,
			(unsigned long long) (buffer_state != nullptr ? buffer::YaapBufferResidentBytes(buffer_state) : 0ULL),
			(unsigned long long) (buffer_state != nullptr ? buffer_state->hard_limit : 0ULL),
			dsa_get_total_size(ctx.dsa),
			(unsigned long long) (ctx.control != nullptr ? ctx.control->dsa_limit_bytes : 0ULL))));
}

static void
RetireHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate source retire state missing")));
	for (dsa_pointer desc_dp = part.segment_first_desc_dp;
		 DsaPointerIsValid(desc_dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, desc_dp));
		if (segment == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: hash aggregate source retire descriptor missing")));
		const dsa_pointer next_dp = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		if (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, part.segment_arena_dp, handle, true))
			ereport(ERROR, (errmsg("pg_yaap: hash aggregate source segment retire failed")));
		desc_dp = next_dp;
	}
	CleanupPartitionSpillState(ctx, part);
	if (DsaPointerIsValid(part.aht_dp))
		DestroyAht(ctx, part.aht_dp);
	part.aht_dp = InvalidDsaPointer;
	part.tdc_dp = InvalidDsaPointer;
	part.segment_arena_dp = InvalidDsaPointer;
	part.segment_first_desc_dp = InvalidDsaPointer;
	part.segment_desc_dp = InvalidDsaPointer;
	part.segment_backed = false;
	part.combine_done = false;
	part.all_spilled = false;
}

static bool
SpillHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part,
							uint32_t partition_id,
							uint64_t resident_threshold,
							const buffer::YaapSharedSegmentDesc *exclude_seg)
{
	if (!part.segment_backed || ctx.control == nullptr)
		return false;
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr)
		return false;
	const uint64_t limit = resident_threshold == UINT64_MAX
		? buffer_state->soft_limit : resident_threshold;
	if (buffer::YaapBufferResidentBytes(buffer_state) <= limit)
		return false;
	(void) partition_id;
	bool spilled_all = true;
	bool evicted_any = false;
	buffer::YaapSpillStore spill(ctx.mcxt);
	bool spill_attached = false;
	for (dsa_pointer dp = part.segment_first_desc_dp; DsaPointerIsValid(dp);)
	{
		if (buffer::YaapBufferResidentBytes(buffer_state) <= limit)
		{
			spilled_all = false;
			break;
		}
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			return evicted_any;
		const dsa_pointer next = segment->chain_next_dp;
		if (segment == exclude_seg)
		{
			spilled_all = false;
			dp = next;
			continue;
		}
		const uint32_t seg_state = pg_atomic_read_u32(&segment->state);
		if (seg_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) &&
			pg_atomic_read_u32(&segment->readers) == 0)
		{
			buffer::YaapSpillStore *spill_ptr = nullptr;
			if (segment->spill_extent.file_name[0] == '\0')
			{
				if (!spill_attached)
				{
					spill.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
					spill_attached = true;
				}
				spill_ptr = &spill;
			}
			buffer::YaapSpillExtent extent{};
			const buffer::YaapSegmentHandle handle{segment->arena_id,
				segment->segment_id, segment->generation};
			const dsa_pointer old_payload_dp = segment->payload_dp;
			if (buffer::YaapSharedSegmentSpill(ctx.dsa, buffer_state, handle,
				part.segment_arena_dp, spill_ptr, &extent))
			{
				if (part.tdc_dp == old_payload_dp)
					part.tdc_dp = InvalidDsaPointer;
				evicted_any = true;
			}
			else
				spilled_all = false;
		}
		else if (seg_state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			spilled_all = false;
		}
		dp = next;
	}
	if (exclude_seg == nullptr && spilled_all)
		part.all_spilled = true;
	return evicted_any;
}

static void
SpillHashAggFlatPartition(ExecCtx &ctx, HashAggPartition &part,
						  uint32_t partition_id, bool force,
						  uint64_t resident_threshold = UINT64_MAX)
{
	if (part.segment_backed || ctx.control == nullptr ||
		!DsaPointerIsValid(part.tdc_dp) || DsaPointerIsValid(part.flat_spill_extent_dp))
		return;
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		return;
	const uint64_t alloc_bytes = TupleDataCollectionAllocSize(
		tdc->row_capacity, tdc->row_width, tdc->heap_capacity);
	auto *buffer_state = ResolveBufferState(ctx);
	const uint64_t limit = (buffer_state == nullptr) ? 0
		: (resident_threshold == UINT64_MAX ? buffer_state->soft_limit : resident_threshold);
	const bool over_limit = buffer_state != nullptr &&
		buffer::YaapBufferResidentBytes(buffer_state) > limit;
	if (!force && !over_limit && alloc_bytes < (1ULL << 20))
		return;
	tdc->finalized = true;
	buffer::YaapSpillStore spill(ctx.mcxt);
	char prefix[64];
	std::snprintf(prefix, sizeof(prefix), "pg_yaap_flatagg_%u", partition_id);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
	buffer::YaapSpillExtent extent{};
	if (!buffer::YaapSegmentedTdcSpill(tdc, &spill, &extent))
		return;
	const dsa_pointer extent_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(buffer::YaapSpillExtent));
	auto *dst = static_cast<buffer::YaapSpillExtent *>(dsa_get_address(ctx.dsa, extent_dp));
	*dst = extent;
	part.flat_spill_extent_dp = extent_dp;
	dsa_free(ctx.dsa, part.tdc_dp);
	part.tdc_dp = InvalidDsaPointer;
	part.all_spilled = true;
}

static bool
EvictIdleGlobalHashAggSegments(ExecCtx &ctx,
							   HashAggPartition *partitions,
							   uint32_t partition_count,
							   uint32_t exclude_part_id,
							   const buffer::YaapSharedSegmentDesc *exclude_seg,
							   uint64_t target_resident,
							   bool only_combine_done)
{
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr || ctx.control == nullptr || partitions == nullptr)
		return false;
	bool evicted_any = false;
	for (uint32_t p = 0; p < partition_count; ++p)
	{
		if (buffer::YaapBufferResidentBytes(buffer_state) <= target_resident)
			break;
		if (p == exclude_part_id && exclude_seg == nullptr)
			continue;
		HashAggPartition &other = partitions[p];
		if (only_combine_done && !LWLockConditionalAcquire(&other.mutex, LW_EXCLUSIVE))
			continue;
		if (!only_combine_done && p != exclude_part_id &&
			!LWLockConditionalAcquire(&other.mutex, LW_EXCLUSIVE))
			continue;
		const bool locked_other = (only_combine_done || p != exclude_part_id);
		PG_TRY();
		{
			if (!only_combine_done || (other.combine_done && !other.all_spilled))
			{
				if (other.segment_backed)
				{
					if (SpillHashAggGlobalPartition(ctx, other, p, target_resident, exclude_seg))
						evicted_any = true;
				}
				else if (only_combine_done)
					SpillHashAggFlatPartition(ctx, other, p, true, target_resident);
			}
		}
		PG_CATCH();
		{
			if (locked_other)
				LWLockRelease(&other.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		if (locked_other)
			LWLockRelease(&other.mutex);
	}
	return evicted_any;
}

static void
EvictCompletedGlobalHashAggPartitions(ExecCtx &ctx, HashAggGlobalSinkState &global,
										uint32_t exclude_part_id,
										uint64_t target_resident)
{
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr || ctx.control == nullptr || global.partitions == nullptr)
		return;
	const uint64_t target = (target_resident == UINT64_MAX)
		? HashAggCombineResidentTarget(buffer_state)
		: target_resident;
	if (ctx.control != nullptr)
	{
		if (DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, buffer_state,
				ctx.control->shared_segment_arena_root);
		if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
			buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, buffer_state,
				ctx.control->large_shared_segment_arena_root);
	}
	if (buffer::YaapBufferResidentBytes(buffer_state) <= target)
		return;

	EvictIdleGlobalHashAggSegments(ctx, global.partitions, global.partition_count,
		exclude_part_id, nullptr, target, true);

	const uint64_t local_target = target;
	if (buffer::YaapBufferResidentBytes(buffer_state) > local_target &&
		global.payload != nullptr &&
		DsaPointerIsValid(global.payload->local_partitions_registry_dp))
	{
		dsa_pointer *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
		for (uint32_t p = 0; p < global.partition_count; ++p)
		{
			if (buffer::YaapBufferResidentBytes(buffer_state) <= local_target)
				break;
			if (p == exclude_part_id)
				continue;
			HashAggPartition &other = global.partitions[p];
			if (!LWLockConditionalAcquire(&other.mutex, LW_EXCLUSIVE))
				continue;
			PG_TRY();
			{
				if (!other.combine_done)
				{
					for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
					{
						if (buffer::YaapBufferResidentBytes(buffer_state) <= local_target)
							break;
						if (registry == nullptr || !DsaPointerIsValid(registry[slot]))
							continue;
						auto *parts = static_cast<HashAggPartition *>(
							dsa_get_address(ctx.dsa, registry[slot]));
						if (parts != nullptr && parts[p].segment_backed)
							SpillLocalPartitionPublishedChain(ctx, parts[p], p, true, local_target);
					}
				}
			}
			PG_CATCH();
			{
				LWLockRelease(&other.mutex);
				PG_RE_THROW();
			}
			PG_END_TRY();
			LWLockRelease(&other.mutex);
		}
	}
}

static void
ReleaseLocalPartitionArrays(ExecCtx &ctx, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_partitions_registry_dp))
		return;
	auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		if (!DsaPointerIsValid(registry[slot]))
			continue;
		dsa_free(ctx.dsa, registry[slot]);
		registry[slot] = InvalidDsaPointer;
	}
}

static void GrowLocalTdc(ExecCtx &ctx,
                         const TupleDataLayout *layout,
                         dsa_pointer layout_dp,
	                         HashAggPartition &part,
	                         uint32_t required_heap_bytes,
	                         uint32_t incoming_rows = 1u);

static inline void
MaterializeAggregateInputsIfEncoded(const TupleDataLayout *layout, PipelineChunk &in)
{
	if (!in.has_any_dictionary() && !in.has_any_constant())
		return;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		if (agg.kind == TdcAggKind::COUNT_STAR)
			continue;
		const uint8_t s = static_cast<uint8_t>(agg.src_col_idx);
		if (in.has_any_dictionary_on_slot(s))
			in.materialize_dictionary_slot(s, in.count);
		if (in.is_constant(s))
			in.materialize_constant_slot(s, in.count);
	}
}

static uint32_t
RequiredHeapBytesForChunkRows(const TupleDataLayout *layout,
							  const PipelineChunk &chunk,
							  const uint16_t *row_indices,
							  uint16_t count);

static bool
PartitionNeedsGrowForChunkBatch(const TupleDataLayout *layout,
								const TupleDataCollection *tdc,
								const PipelineChunk &chunk,
								const uint16_t *row_indices,
								uint16_t count);

static uint32_t
PartitionRowCapacity(uint32_t max_groups, uint32_t partition_count)
{
	const uint32_t n = partition_count < 1 ? 1u : partition_count;
	uint32_t per = (max_groups + n - 1u) / n;
	if (per < 16u)
		per = 16u;
	return per;
}

static bool
CanEncodePerfectHashLayout(const TupleDataLayout *layout)
{
	if (layout == nullptr || layout->column_count == 0 || layout->validity_width != 0)
		return false;
	if (TdcLayoutHasStringAgg(layout))
		return false;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		const bool ok_kind =
			(col.kind == TdcColumnKind::UINT8 && col.width == 1) ||
			(col.kind == TdcColumnKind::INT32 && col.width == 4);
		if (!ok_kind || (col.flags & kTdcColFlagIsSingleByteChar) == 0)
			return false;
	}
	return true;
}

static inline bool
EncodePerfectHashKey(const TupleDataLayout *layout,
                     const PipelineChunk &chunk,
                     uint16_t row_idx,
                     uint32_t *out_key)
{
	uint32_t key = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		int32_t v = 0;
		if (col.kind == TdcColumnKind::UINT8)
		{
			v = static_cast<int32_t>(chunk.get_uint8(col.src_col_idx, row_idx));
		}
		else if (col.kind == TdcColumnKind::INT32)
		{
			v = chunk.get_int32(col.src_col_idx, row_idx);
			if (v < 0 || v > 255)
				return false;
		}
		else
		{
			return false;
		}
		key = (key << 8) | static_cast<uint32_t>(v);
	}
	*out_key = key;
	return true;
}

static inline bool
EncodePerfectHashRowKey(const TupleDataLayout *layout,
                        const uint8_t *row,
                        uint32_t *out_key)
{
	uint32_t key = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		int32_t v = 0;
		if (col.kind == TdcColumnKind::UINT8 && col.width == 1)
		{
			v = static_cast<int32_t>(row[col.offset]);
		}
		else if (col.kind == TdcColumnKind::INT32 && col.width == 4)
		{
			std::memcpy(&v, row + col.offset, sizeof(int32_t));
			if (v < 0 || v > 255)
				return false;
		}
		else
		{
			return false;
		}
		key = (key << 8) | static_cast<uint32_t>(v);
	}
	*out_key = key;
	return true;
}

static void
SinkChunkPerfectHash(ExecCtx &ctx,
                     HashAggLocalSinkState &local,
                     PipelineChunk &in)
{
	HashAggPartition &part = local.local_partitions[0];
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: perfect hash aggregate TDC missing");

	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> canonical_rows;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_rows;
	uint16_t update_count = 0;

	const uint16_t logical_n = in.logical_count();
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return;
		uint32_t key = 0;
		if (!EncodePerfectHashKey(local.layout, in, row_idx, &key) ||
			key >= local.perfect_capacity)
			ereport(ERROR,
			        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
			         errmsg("pg_yaap: perfect hash key out of domain")));

		uint32_t canonical_idx = local.perfect_row_indices[key];
		if (canonical_idx == TDC_INVALID_ROW_INDEX)
		{
			while (pg_atomic_read_u32(&tdc->row_count) >= tdc->row_capacity)
			{
				GrowLocalTdc(ctx, local.layout, local.layout_dp, part, 0);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: perfect hash aggregate TDC missing after grow");
			}
			uint8_t *candidate_row = nullptr;
			canonical_idx = TupleDataCollectionAppendRow(tdc, &candidate_row);
			if (canonical_idx == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: perfect hash aggregate row capacity exceeded");
			ScatterGroupOnly(local.layout, tdc, candidate_row, in, row_idx);
			local.perfect_row_indices[key] = canonical_idx;
		}

		update_rows[update_count] = row_idx;
		canonical_rows[update_count] = canonical_idx;
		++update_count;
	}

	if (update_count > 0)
	{
		tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: perfect hash aggregate TDC missing before update");
		UpdateAggregatesGather(local.layout,
			tdc->rows,
			tdc->row_width,
			canonical_rows.data(),
			in,
			update_rows.data(),
			update_count,
			tdc);
	}
}

static void
SinkChunkSingleState(ExecCtx &ctx,
                     HashAggLocalSinkState &local,
                     PipelineChunk &in)
{
	Assert(IsSingleStateAggregate(local.layout));

	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return;

	HashAggPartition &part = local.local_partitions[0];
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing");

	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	if (row_count > 1)
		elog(ERROR,
			 "pg_yaap: single-state hash aggregate produced %u rows",
			 row_count);

	if (row_count == 0)
	{
		uint8_t *row_ptr = nullptr;
		const uint32_t row_idx = TupleDataCollectionAppendRow(tdc, &row_ptr);
		if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
			elog(ERROR, "pg_yaap: single-state hash aggregate row allocation failed");
		ScatterGroupOnly(local.layout, tdc, row_ptr, in, 0);
	}

	bool all_count_star = local.layout->aggregate_count > 0;
	for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
	{
		if (local.layout->aggregates[a].kind != TdcAggKind::COUNT_STAR)
		{
			all_count_star = false;
			break;
		}
	}
	if (all_count_star)
	{
		uint8_t *row_ptr = TupleDataCollectionGetRow(tdc, 0);
		for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
		{
			int64_t v = 0;
			const uint16_t off = local.layout->aggregates[a].offset;
			std::memcpy(&v, row_ptr + off, sizeof(v));
			v += static_cast<int64_t>(logical_n);
			std::memcpy(row_ptr + off, &v, sizeof(v));
		}
		SyncSegmentUsed(ctx, part, tdc);
		return;
	}

	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> canonical_rows{};
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> row_indices;
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return;
		row_indices[s] = row_idx;
	}

	tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing");
	if (LayoutHasStringRef(local.layout))
	{
		const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout, in,
			row_indices.data(), logical_n);
		while (!TupleDataCollectionHasSpaceForAppend(tdc, req_heap))
		{
			GrowLocalTdc(ctx, local.layout, local.layout_dp, part, req_heap);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: single-state hash aggregate TDC missing after grow");
		}
	}
	UpdateAggregatesGather(local.layout,
		tdc->rows,
		tdc->row_width,
		canonical_rows.data(),
		in,
		row_indices.data(),
		logical_n,
		tdc);
	SyncSegmentUsed(ctx, part, tdc);
}

static void
AllocAhtForTdc(ExecCtx &ctx,
               dsa_pointer tdc_dp,
               uint32_t max_groups,
               dsa_pointer *out_aht_dp,
               AggregateHashTable **out_aht)
{
	const uint32_t capacity = AggregateHashTableChooseCapacity(max_groups);
	*out_aht_dp = YaapDsaAllocateZero(ctx.dsa, AggregateHashTableAllocSize(capacity));
	*out_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, *out_aht_dp));
	AggregateHashTableInit(*out_aht, capacity, tdc_dp);
}

static constexpr uint32_t kMaxSegmentedAhtCapacity = 1u << 26;

static uint32_t
ChooseCombineAhtCapacity(ExecCtx &ctx, uint64_t expected_rows, uint32_t workers)
{
	uint64_t needed = std::max<uint64_t>(1u, expected_rows);
	needed = needed + (needed >> 1) + 1u;
	uint32_t cap = 32u;
	while (cap < needed && cap < kMaxSegmentedAhtCapacity)
		cap <<= 1;

	if (auto *budget = ResolveBufferState(ctx); budget != nullptr && budget->hard_limit > 0)
	{
		const uint64_t max_bytes = std::max<uint64_t>(
			AggregateHashTableAllocSize(32u),
			budget->hard_limit / 4u / std::max<uint64_t>(1u, workers));
		while (cap > 32u && AggregateHashTableAllocSize(cap) > max_bytes)
			cap >>= 1;
	}
	return cap;
}

static void
GrowSegmentedAhtToCapacity(ExecCtx &ctx, HashAggPartition &part,
						   uint32_t row_count, const TupleDataLayout *layout,
						   uint32_t target_capacity)
{
	auto *old_aht = ResolveAht(ctx.dsa, part.aht_dp);
	if (old_aht == nullptr || !DsaPointerIsValid(old_aht->row_refs_dp))
		elog(ERROR, "pg_yaap: segmented aggregate AHT cannot grow without row references");
	if (old_aht->capacity >= kMaxSegmentedAhtCapacity)
		ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("pg_yaap: segmented aggregate exceeds maximum AHT capacity")));
	uint32_t new_capacity = std::max(old_aht->capacity * 2u, target_capacity);
	if (new_capacity > kMaxSegmentedAhtCapacity)
		new_capacity = kMaxSegmentedAhtCapacity;
	const dsa_pointer new_dp = YaapDsaAllocateZero(ctx.dsa,
		AggregateHashTableAllocSize(new_capacity));
	auto *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_dp));
	AggregateHashTableInit(new_aht, new_capacity, InvalidDsaPointer);
	/* Transfer row_refs ownership in O(1) instead of copying every reference. */
	new_aht->row_refs_dp = old_aht->row_refs_dp;
	new_aht->row_ref_capacity = old_aht->row_ref_capacity;
	if (row_count > 0)
	{
		TupleDataCollection row_count_header{};
		pg_atomic_init_u32(&row_count_header.row_count, row_count);
		AggregateHashTableRehashSegmented(new_aht, ctx.dsa, part.segment_arena_dp,
			&row_count_header, layout);
	}
	old_aht->row_refs_dp = InvalidDsaPointer;
	old_aht->row_ref_capacity = 0;
	const dsa_pointer old_dp = part.aht_dp;
	part.aht_dp = new_dp;
	DestroyAht(ctx, old_dp);
}

static void
GrowSegmentedLocalAht(ExecCtx &ctx, HashAggPartition &part,
					 uint32_t row_count, const TupleDataLayout *layout)
{
	GrowSegmentedAhtToCapacity(ctx, part, row_count, layout, 0);
}

static void
ResizeAhtForTdc(ExecCtx &ctx,
                dsa_pointer tdc_dp,
                TupleDataCollection *tdc,
                const TupleDataLayout *layout,
                dsa_pointer *aht_dp,
                uint32_t extra_rows = 0)
{
	dsa_pointer old_aht_dp = *aht_dp;
	AggregateHashTable *old_aht = ResolveAht(ctx.dsa, *aht_dp);
	if (old_aht == nullptr)
		return;
	const uint64_t total_rows = static_cast<uint64_t>(
		pg_atomic_read_u32(&tdc->row_count)) + extra_rows;
	if (total_rows * 3u < static_cast<uint64_t>(old_aht->capacity) * 2u)
		return;

	uint32_t new_capacity = old_aht->capacity << 1;
	while (total_rows * 3u >= static_cast<uint64_t>(new_capacity) * 2u &&
		   new_capacity < (1u << 27))
		new_capacity <<= 1;
	dsa_pointer new_aht_dp = YaapDsaAllocateZero(ctx.dsa, AggregateHashTableAllocSize(new_capacity));
	AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_aht_dp));
	AggregateHashTableInit(new_aht, new_capacity, tdc_dp);
	if (old_aht->row_refs_dp != InvalidDsaPointer)
	{
		new_aht->row_refs_dp = old_aht->row_refs_dp;
		new_aht->row_ref_capacity = old_aht->row_ref_capacity;
		AggregateHashTableRehashSegmented(new_aht, ctx.dsa,
			ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer,
			tdc, layout);
		old_aht->row_refs_dp = InvalidDsaPointer;
		old_aht->row_ref_capacity = 0;
	}
	else
		AggregateHashTableRehash(new_aht, tdc, layout);
	*aht_dp = new_aht_dp;
	DestroyAht(ctx, old_aht_dp);
}

static uint32_t
NextTdcRowCapacity(const TupleDataCollection *old_tdc,
                   uint32_t row_width,
                   uint32_t required_heap_bytes,
                   uint32_t incoming_rows)
{
	const uint32_t old_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&old_tdc->row_count));
	const uint64_t needed = static_cast<uint64_t>(old_count) +
		std::max<uint64_t>(1u, incoming_rows);
	uint64_t new_capacity = old_tdc->row_capacity;
	/* Only grow row_capacity when incoming rows exceed remaining slots;
	 * heap-only overflows must not exponentially bloat sparse row arrays. */
	while (new_capacity < needed && new_capacity <= UINT32_MAX / 2u)
		new_capacity <<= 1;
	if (new_capacity < needed)
		new_capacity = needed > UINT32_MAX ? UINT32_MAX : needed;
	return TupleDataCollectionClampRowCapacity(
		static_cast<uint32_t>(std::min<uint64_t>(new_capacity, UINT32_MAX)),
		row_width,
		required_heap_bytes,
		old_count + 1u);
}

static void
GrowTdcForPartition(ExecCtx &ctx,
                    dsa_pointer layout_dp,
                    const TupleDataLayout *layout,
	                    HashAggPartition &part,
	                    uint32_t required_heap_bytes,
	                    uint32_t incoming_rows = 1u)
{
	dsa_pointer old_tdc_dp = part.tdc_dp;
	dsa_pointer old_aht_dp = part.aht_dp;
	const bool old_segment_backed = part.segment_backed;
	const dsa_pointer old_segment_arena_dp = part.segment_arena_dp;
	const uint32_t old_segment_id = part.segment_id;
	const uint32_t old_segment_generation = part.segment_generation;
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (old_tdc == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate partition TDC missing");

	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width,
		required_heap_bytes,
		incoming_rows);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		layout->row_width,
		heap_capacity);
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, layout->row_width, layout_dp, heap_capacity);

	if (old_count > 0 && !LayoutHasStringRef(layout) && !TdcLayoutHasStringAgg(layout))
	{
		std::memcpy(TupleDataCollectionGetRow(new_tdc, 0),
			TupleDataCollectionGetRowConst(old_tdc, 0),
			static_cast<size_t>(old_count) * layout->row_width);
		pg_atomic_write_u32(&new_tdc->row_count, old_count);
	}
	else
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: hash aggregate TDC grow copy overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(layout, old_tdc, src, new_tdc, dst);
		}
	}

	const uint32_t capacity = AggregateHashTableChooseCapacity(new_capacity);
	dsa_pointer new_aht_dp = YaapDsaAllocateZero(ctx.dsa, AggregateHashTableAllocSize(capacity));
	AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_aht_dp));
	AggregateHashTableInit(new_aht, capacity, new_tdc_dp);
	AggregateHashTableRehash(new_aht, new_tdc, layout);
	part.tdc_dp = new_tdc_dp;
	part.aht_dp = new_aht_dp;
	DestroyAht(ctx, old_aht_dp);
	if (old_segment_backed)
	{
		RetireSegmentBackingAfterGrow(ctx, old_segment_arena_dp,
			old_segment_id, old_segment_generation);
		part.segment_arena_dp = InvalidDsaPointer;
		part.segment_backed = false;
	}
	else
		dsa_free(ctx.dsa, old_tdc_dp);
}

static uint64_t
LocalPartitionFlushBudgetBytes(const ExecCtx &ctx, uint32_t partition_count)
{
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr || budget->hard_limit == 0)
		return UINT64_MAX;
	const uint64_t workers = std::max<uint64_t>(1u, EffectiveWorkerCount(ctx));
	const uint64_t total_parts = workers * std::max<uint64_t>(1u, partition_count);
	/* Bound combined worker-local hash-table footprint to ~25% of query
	 * memory_limit so high-cardinality scans flush early into global
	 * partitions instead of duplicating gigabytes across workers. */
	return std::max<uint64_t>(256u * 1024u, (budget->hard_limit / 4u) / total_parts);
}

static uint64_t
ProjectedLocalGrowBytes(const TupleDataLayout *layout,
						const TupleDataCollection *old_tdc,
						uint32_t required_heap_bytes,
						uint32_t incoming_rows)
{
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width, required_heap_bytes, incoming_rows);
	const uint32_t new_heap = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc, new_capacity, required_heap_bytes);
	const uint32_t new_aht_cap = AggregateHashTableChooseCapacity(new_capacity);
	return TupleDataCollectionAllocSize(new_capacity, layout->row_width, new_heap) +
		AggregateHashTableAllocSize(new_aht_cap);
}

static void
GrowLocalTdc(ExecCtx &ctx,
             const TupleDataLayout *layout,
             dsa_pointer layout_dp,
	             HashAggPartition &part,
	             uint32_t required_heap_bytes,
	             uint32_t incoming_rows)
{
	dsa_pointer old_tdc_dp = part.tdc_dp;
	dsa_pointer old_aht_dp = part.aht_dp;
	const bool old_segment_backed = part.segment_backed;
	const dsa_pointer old_segment_arena_dp = part.segment_arena_dp;
	const uint32_t old_segment_id = part.segment_id;
	const uint32_t old_segment_generation = part.segment_generation;
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (old_tdc == nullptr)
		elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width,
		required_heap_bytes,
		incoming_rows);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		layout->row_width,
		heap_capacity);
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc,
		new_capacity,
		layout->row_width,
		layout_dp,
		heap_capacity);

	if (old_count > 0 && !LayoutHasStringRef(layout) && !TdcLayoutHasStringAgg(layout))
	{
		std::memcpy(TupleDataCollectionGetRow(new_tdc, 0),
			TupleDataCollectionGetRowConst(old_tdc, 0),
			static_cast<size_t>(old_count) * layout->row_width);
		pg_atomic_write_u32(&new_tdc->row_count, old_count);
	}
	else
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: local hash aggregate TDC grow copy overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(layout, old_tdc, src, new_tdc, dst);
		}
	}

	const uint32_t capacity = AggregateHashTableChooseCapacity(new_capacity);
	dsa_pointer new_aht_dp = YaapDsaAllocateZero(ctx.dsa, AggregateHashTableAllocSize(capacity));
	AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_aht_dp));
	AggregateHashTableInit(new_aht, capacity, new_tdc_dp);
	AggregateHashTableRehash(new_aht, new_tdc, layout);
	part.tdc_dp = new_tdc_dp;
	part.aht_dp = new_aht_dp;
	DestroyAht(ctx, old_aht_dp);
	if (old_segment_backed)
	{
		RetireSegmentBackingAfterGrow(ctx, old_segment_arena_dp,
			old_segment_id, old_segment_generation);
		part.segment_arena_dp = InvalidDsaPointer;
		part.segment_backed = false;
	}
	else
		dsa_free(ctx.dsa, old_tdc_dp);
}

static SinkResultType
SinkChunkDistinctCountShared(ExecCtx &ctx, HashAggLocalSinkState &local,
	HashAggGlobalSinkState &global, PipelineChunk &in)
{
	if (global.distinct_agg_count == 0 || global.distinct_partitions == nullptr || global.distinct_layout == nullptr)
		elog(ERROR, "pg_yaap: shared COUNT(DISTINCT) state is not initialized");
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> results;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_rows;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> group_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_results;

	const uint16_t logical_n = in.logical_count();
	HashGroupBatchPhysical(local.layout, in, hashes.data());
	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return SinkResultType::FINISHED;
		partitions[row_idx] = static_cast<uint32_t>(hashes[row_idx] >> local.partition_shift) &
			local.partition_mask;
	}

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		uint16_t count = 0;
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			if (partitions[row_idx] == part_idx)
				rows[count++] = row_idx;
		}
		if (count == 0)
			continue;

		HashAggPartition &group_part = global.partitions[part_idx];
		LWLockAcquire(&group_part.mutex, LW_EXCLUSIVE);
		PG_TRY();
		{
			TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			if (group_tdc == nullptr)
				elog(ERROR, "pg_yaap: shared distinct group TDC is missing");
			while (PartitionNeedsGrowForChunkBatch(local.layout, group_tdc,
				in, rows.data(), count))
			{
				GrowTdcForPartition(ctx, global.layout_dp, local.layout, group_part,
					RequiredHeapBytesForChunkRows(local.layout, in, rows.data(), count),
					count);
				group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			}
			for (uint16_t i = 0; i < count; ++i)
			{
				inputs[i].row_idx = rows[i];
				inputs[i].hash = hashes[rows[i]];
			}
			AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, group_part.aht_dp),
				group_tdc, local.layout, in, inputs.data(), count, results.data());
			if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, group_part.aht_dp), group_tdc))
				ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, local.layout, &group_part.aht_dp);

			/* Update all non-distinct aggregates on the canonical group rows. */
			if (local.layout->aggregate_count > global.distinct_agg_count)
			{
				group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
				/* A SUM / AVG / STDDEV input that may hold a special NUMERIC value
				 * is updated the row-at-a-time way (UpdateAggregateSpecial). */
				const bool decimal_special_input = DecimalAggInputMayHaveSpecial(local.layout, in);
				for (uint16_t i = 0; i < count; ++i)
				{
					uint8_t *row_ptr = group_tdc->rows +
						static_cast<size_t>(results[i].canonical_row_idx) * group_tdc->row_width;
					const uint16_t r = results[i].row_idx;
					if (decimal_special_input)
					{
						for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
						{
							const TdcAggregateDesc &agg = local.layout->aggregates[a];
							if (agg.kind != TdcAggKind::COUNT_DISTINCT_NONNULL)
								UpdateAggregateSpecial(agg, row_ptr, in, r, group_tdc);
						}
						continue;
					}
					for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
					{
						const TdcAggregateDesc &agg = local.layout->aggregates[a];
						if (agg.kind == TdcAggKind::COUNT_DISTINCT_NONNULL)
							continue;
						switch (agg.kind)
						{
							case TdcAggKind::SUM_INT64:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								int64_t cur = 0;
								int64_t cnt = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
								std::memcpy(&cnt, row_ptr + agg.offset + 8, sizeof(int64_t));
								cur += HashAggReadSignedInt64(in, agg.src_col_idx, r, agg.input_phys);
								cnt += 1;
								std::memcpy(row_ptr + agg.offset, &cur, sizeof(int64_t));
								std::memcpy(row_ptr + agg.offset + 8, &cnt, sizeof(int64_t));
								break;
							}
							case TdcAggKind::SUM_NUMERIC:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								NumericWideInt cur{};
								int64_t cnt = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(NumericWideInt));
								std::memcpy(&cnt, row_ptr + agg.offset + 16, sizeof(int64_t));
								cur += HashAggReadWideInt(in, agg.src_col_idx, r, agg.input_phys);
								cnt += 1;
								std::memcpy(row_ptr + agg.offset, &cur, sizeof(NumericWideInt));
								std::memcpy(row_ptr + agg.offset + 16, &cnt, sizeof(int64_t));
								break;
							}
							case TdcAggKind::COUNT_STAR:
							{
								int64_t cur = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
								cur += 1;
								std::memcpy(row_ptr + agg.offset, &cur, sizeof(int64_t));
								break;
							}
							case TdcAggKind::COUNT_NONNULL:
								if (!in.is_null(agg.src_col_idx, r))
								{
									int64_t cur = 0;
									std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
									cur += 1;
									std::memcpy(row_ptr + agg.offset, &cur, sizeof(int64_t));
								}
								break;
							case TdcAggKind::AVG_NUMERIC:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								NumericWideInt cur{};
								int64_t cnt = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(NumericWideInt));
								std::memcpy(&cnt, row_ptr + agg.offset + 16, sizeof(int64_t));
								cur += HashAggReadWideInt(in, agg.src_col_idx, r, agg.input_phys);
								cnt += 1;
								std::memcpy(row_ptr + agg.offset, &cur, sizeof(NumericWideInt));
								std::memcpy(row_ptr + agg.offset + 16, &cnt, sizeof(int64_t));
								break;
							}
							case TdcAggKind::STDDEV_SAMP:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const double x = HashAggReadDouble(in, agg.src_col_idx, r, agg.input_phys);
								int64_t cnt = 0;
								double mean = 0.0;
								double m2 = 0.0;
								std::memcpy(&cnt, row_ptr + agg.offset, sizeof(cnt));
								std::memcpy(&mean, row_ptr + agg.offset + 8, sizeof(mean));
								std::memcpy(&m2, row_ptr + agg.offset + 16, sizeof(m2));
								cnt += 1;
								const double delta = x - mean;
								mean += delta / static_cast<double>(cnt);
								const double delta2 = x - mean;
								m2 += delta * delta2;
								std::memcpy(row_ptr + agg.offset, &cnt, sizeof(cnt));
								std::memcpy(row_ptr + agg.offset + 8, &mean, sizeof(mean));
								std::memcpy(row_ptr + agg.offset + 16, &m2, sizeof(m2));
								break;
							}
							case TdcAggKind::MIN_INT64:
							case TdcAggKind::MAX_INT64:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const int64_t val = HashAggReadSignedInt64(in, agg.src_col_idx, r, agg.input_phys);
								int64_t cur = 0;
								int64_t has_val = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
								std::memcpy(&has_val, row_ptr + agg.offset + 8, sizeof(int64_t));
								const bool take = (has_val == 0) ||
									(agg.kind == TdcAggKind::MAX_INT64 ? (val > cur) : (val < cur));
								if (take)
								{
									const int64_t one = 1;
									std::memcpy(row_ptr + agg.offset, &val, sizeof(int64_t));
									std::memcpy(row_ptr + agg.offset + 8, &one, sizeof(int64_t));
								}
								break;
							}
							case TdcAggKind::MIN_NUMERIC:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const int64_t val = HashAggReadSignedInt64(in, agg.src_col_idx, r, agg.input_phys);
								int64_t cur = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
								if (cur == INT64_MAX || val < cur)
									std::memcpy(row_ptr + agg.offset, &val, sizeof(int64_t));
								break;
							}
							case TdcAggKind::MAX_NUMERIC:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const int64_t val = HashAggReadSignedInt64(in, agg.src_col_idx, r, agg.input_phys);
								int64_t cur = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(int64_t));
								if (cur == INT64_MIN || val > cur)
									std::memcpy(row_ptr + agg.offset, &val, sizeof(int64_t));
								break;
							}
							case TdcAggKind::MIN_INT128:
							case TdcAggKind::MAX_INT128:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const NumericWideInt val = HashAggReadWideInt(in, agg.src_col_idx, r, agg.input_phys);
								NumericWideInt cur{};
								int64_t has_val = 0;
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(cur));
								std::memcpy(&has_val, row_ptr + agg.offset + 16, sizeof(has_val));
								const bool take = (has_val == 0) ||
									(agg.kind == TdcAggKind::MAX_INT128 ? (val > cur) : (val < cur));
								if (take)
								{
									has_val = 1;
									std::memcpy(row_ptr + agg.offset, &val, sizeof(val));
									std::memcpy(row_ptr + agg.offset + 16, &has_val, sizeof(has_val));
								}
								break;
							}
							case TdcAggKind::MIN_STRING:
							case TdcAggKind::MAX_STRING:
							{
								if (in.is_null(agg.src_col_idx, r))
									break;
								const VecStringRef cand_ref = in.get_string_ref(agg.src_col_idx, r);
								const char *cand_ptr = in.get_string_ptr(agg.src_col_idx, r);
								VecStringRef cur{};
								std::memcpy(&cur, row_ptr + agg.offset, sizeof(cur));
								bool take = (cur.len == 0 && cur.offset == kTdcMinMaxStringEmptyOffset);
								if (!take)
								{
									const char *cur_ptr = VecStringRefDataPtr(
										cur, reinterpret_cast<const char *>(TupleDataCollectionHeapConst(group_tdc)));
									const int cmp = yaap::adapter::postgres::PgEdgeCodec::CompareTextDefaultCollation(
										cand_ptr, cand_ref.len, cur_ptr, cur.len);
									take = (agg.kind == TdcAggKind::MAX_STRING) ? (cmp > 0) : (cmp < 0);
								}
								if (take)
								{
									VecStringRef stored{};
									if (!TupleDataCollectionStoreStringBytes(group_tdc, cand_ptr, cand_ref.len, &stored))
										elog(ERROR, "pg_yaap: shared distinct MIN/MAX string heap exhausted");
									std::memcpy(row_ptr + agg.offset, &stored, sizeof(stored));
								}
								break;
							}
							case TdcAggKind::COUNT_DISTINCT_NONNULL:
								break;
							case TdcAggKind::GENERIC_CALLBACK:
								UpdateGenericCallbackAgg(agg, row_ptr, in, r);
								break;
						}
					}
				}
			}

			for (uint16_t d = 0; d < global.distinct_agg_count; ++d)
			{
				const TdcAggregateDesc &distinct_agg = local.layout->aggregates[global.distinct_agg_indices[d]];
				const TupleDataLayout *d_layout = global.distinct_layouts[d];
				const dsa_pointer d_layout_dp = global.distinct_layout_dps[d];
				HashAggPartition &distinct_part = global.distinct_partitions_list[d][part_idx];
				uint16_t distinct_count = 0;
				for (uint16_t i = 0; i < count; ++i)
				{
					const uint16_t row_idx = results[i].row_idx;
					if (in.is_null(distinct_agg.src_col_idx, row_idx))
						continue;
					distinct_rows[distinct_count] = row_idx;
					group_rows[distinct_count] = results[i].canonical_row_idx;
					distinct_inputs[distinct_count].row_idx = row_idx;
					distinct_inputs[distinct_count].hash = HashGroup(d_layout, in, row_idx);
					++distinct_count;
				}
				if (distinct_count > 0)
				{
					TupleDataCollection *distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
					if (distinct_tdc == nullptr)
						elog(ERROR, "pg_yaap: shared distinct-key TDC is missing");
					while (PartitionNeedsGrowForChunkBatch(d_layout, distinct_tdc,
						in, distinct_rows.data(), distinct_count))
					{
						GrowTdcForPartition(ctx, d_layout_dp, d_layout,
							distinct_part,
							RequiredHeapBytesForChunkRows(d_layout, in,
								distinct_rows.data(), distinct_count),
							distinct_count);
						distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
					}
					ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
						d_layout, &distinct_part.aht_dp, distinct_count);
					AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, distinct_part.aht_dp),
						distinct_tdc, d_layout, in, distinct_inputs.data(),
						distinct_count, distinct_results.data());
					if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, distinct_part.aht_dp), distinct_tdc))
						ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
							d_layout, &distinct_part.aht_dp);

					group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
					for (uint16_t i = 0; i < distinct_count; ++i)
					{
						if (!distinct_results[i].inserted)
							continue;
						uint8_t *row_ptr = group_tdc->rows +
							static_cast<size_t>(group_rows[i]) * group_tdc->row_width;
						int64_t cur = 0;
						std::memcpy(&cur, row_ptr + distinct_agg.offset, sizeof(int64_t));
						cur += 1;
						std::memcpy(row_ptr + distinct_agg.offset, &cur, sizeof(int64_t));
					}
				}
			}
		}
		PG_CATCH();
		{
			LWLockRelease(&group_part.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&group_part.mutex);
	}
	return SinkResultType::NEED_MORE_INPUT;
}

static uint32_t
RequiredHeapBytesForChunkRows(const TupleDataLayout *layout,
                              const PipelineChunk &chunk,
                              const uint16_t *row_indices,
                              uint16_t count)
{
	uint64_t required = 0;
	for (uint16_t i = 0; i < count; ++i)
		required += TupleDataCollectionRequiredHeapBytesForChunkRow(layout, chunk, row_indices[i]);
	return required > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(required);
}

static bool
PartitionNeedsGrowForChunkBatch(const TupleDataLayout *layout,
                                const TupleDataCollection *tdc,
                                const PipelineChunk &chunk,
                                const uint16_t *row_indices,
                                uint16_t count)
{
	if (tdc == nullptr)
		return true;
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&tdc->row_count));
	if (static_cast<uint64_t>(row_count) + count > tdc->row_capacity)
		return true;
	if (!LayoutHasStringRef(layout))
		return false;
	return !TupleDataCollectionHasSpaceForAppend(tdc,
		RequiredHeapBytesForChunkRows(layout, chunk, row_indices, count));
}

static void
GatherDenseAggregateOutput(const TupleDataLayout *layout,
	                       const TupleDataCollection *tdc,
	                       const uint8_t *row_ptr,
	                       PipelineChunk &chunk,
	                       uint16_t row_idx)
{
	Assert(layout != nullptr);
	Assert(row_ptr != nullptr);

	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, row_ptr, i))
		{
			chunk.set_null(i, row_idx);
			switch (col.kind)
			{
				case TdcColumnKind::UINT8:      chunk.uint8_columns[i][row_idx] = 0; break;
				case TdcColumnKind::INT16:      chunk.int16_columns[i][row_idx] = 0; break;
				case TdcColumnKind::INT32:      chunk.int32_columns[i][row_idx] = 0; break;
				case TdcColumnKind::UINT32:     chunk.uint32_columns[i][row_idx] = 0; break;
				case TdcColumnKind::INT64:      chunk.int64_columns[i][row_idx] = 0; break;
				case TdcColumnKind::INT128:     chunk.int128_columns[i][row_idx] = WideIntFromInt64(0); break;
				case TdcColumnKind::FLOAT32:    chunk.float32_columns[i][row_idx] = 0.0f; break;
				case TdcColumnKind::FLOAT64:    chunk.double_columns[i][row_idx] = 0.0; break;
				case TdcColumnKind::STRING_REF: chunk.string_columns[i][row_idx] = VecStringRef{0, 0, 0}; break;
			}
			continue;
		}
		chunk.set_valid(i, row_idx);
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint8_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int16_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int32_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.uint32_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int64_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.int128_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.float32_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double v;
				std::memcpy(&v, row_ptr + col.offset, sizeof(v));
				chunk.double_columns[i][row_idx] = v;
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				VecStringRef ref;
				std::memcpy(&ref, row_ptr + col.offset, sizeof(ref));
				const char *ptr = VecStringRefDataPtr(
					ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					elog(ERROR, "pg_yaap: dense hashagg gather missing string backing");
				chunk.string_columns[i][row_idx] = chunk.store_string_bytes(ptr, ref.len);
				break;
			}
		}
	}

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const uint16_t out_col = static_cast<uint16_t>(layout->column_count + a);
		if (agg.kind == TdcAggKind::SUM_INT64)
		{
			int64_t sum = 0;
			int64_t count = 0;
			std::memcpy(&sum, row_ptr + agg.offset, sizeof(sum));
			std::memcpy(&count, row_ptr + agg.offset + 8, sizeof(count));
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
			NumericWideInt sum;
			int64_t count = 0;
			std::memcpy(&sum, row_ptr + agg.offset, sizeof(sum));
			std::memcpy(&count, row_ptr + agg.offset + 16, sizeof(count));
			if (count != 0)
			{
				if (DecimalSumHasSpecial(count))
				{
					/* NaN / +Infinity / -Infinity was summed: PostgreSQL's result. */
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
			NumericWideInt sum;
			int64_t count;
			std::memcpy(&sum, row_ptr + agg.offset, sizeof(sum));
			std::memcpy(&count, row_ptr + agg.offset + 16, sizeof(count));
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
					widened = DecimalSumAverage(sum, DecimalSumCount(count), kDenseAggAvgScaleFactor);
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
					const double scaled_val = stddev * static_cast<double>(kDenseAggAvgScaleFactor);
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
		if (agg.kind == TdcAggKind::MIN_INT64 || agg.kind == TdcAggKind::MAX_INT64)
		{
			int64_t v = 0;
			int64_t has_val = 0;
			std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
			std::memcpy(&has_val, row_ptr + agg.offset + 8, sizeof(has_val));
			if (has_val == 0)
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, v);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_NUMERIC)
		{
			int64_t v = 0;
			std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
			if (v == INT64_MAX)
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, v);
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MAX_NUMERIC)
		{
			int64_t v = 0;
			std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
			if (v == INT64_MIN)
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, 0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				HashAggWriteSignedToBank(chunk, out_col, row_idx, agg.output_phys, v);
				if (yaap::core::IsDecimalSpecial(v))
					chunk.set_dec_may_have_special(out_col);
				chunk.set_valid(out_col, row_idx);
			}
			continue;
		}
		if (agg.kind == TdcAggKind::MIN_INT128 || agg.kind == TdcAggKind::MAX_INT128)
		{
			NumericWideInt v{};
			int64_t has_val = 0;
			std::memcpy(&v, row_ptr + agg.offset, sizeof(v));
			std::memcpy(&has_val, row_ptr + agg.offset + 16, sizeof(has_val));
			if (has_val == 0)
			{
				chunk.int128_columns[out_col][row_idx] = WideIntFromInt64(0);
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				chunk.int128_columns[out_col][row_idx] = v;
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
			if (ref.len == 0 && ref.offset == kTdcMinMaxStringEmptyOffset)
			{
				chunk.string_columns[out_col][row_idx] = VecStringRef{0, 0, 0};
				chunk.set_null(out_col, row_idx);
			}
			else
			{
				const char *ptr = VecStringRefDataPtr(
					ref,
					tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
				if (ptr == nullptr && ref.len != 0)
					elog(ERROR, "pg_yaap: dense hashagg gather missing MIN/MAX string backing");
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

static bool
CanBatchGatherDenseOutput(const TupleDataLayout *layout)
{
	if (layout == nullptr || layout->validity_width != 0)
		return false;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return false;
	}
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggKind kind = layout->aggregates[a].kind;
		if (kind == TdcAggKind::AVG_NUMERIC ||
			kind == TdcAggKind::STDDEV_SAMP ||
			kind == TdcAggKind::MIN_INT128 ||
			kind == TdcAggKind::MAX_INT128 ||
			kind == TdcAggKind::MIN_STRING ||
			kind == TdcAggKind::MAX_STRING ||
			kind == TdcAggKind::COUNT_DISTINCT_NONNULL ||
			kind == TdcAggKind::GENERIC_CALLBACK)
			return false;
	}
	return true;
}

static void
GatherDenseAggregateOutputBatch(const TupleDataLayout *layout,
								const TupleDataCollection *tdc,
								uint32_t start_row,
								uint16_t batch_count,
								PipelineChunk &chunk,
								uint16_t out_row_base)
{
	if (batch_count == 0)
		return;
	const uint32_t row_width = tdc->row_width;
	const uint8_t *const base = TupleDataCollectionGetRowConst(tdc, start_row);

	for (uint16_t c = 0; c < layout->column_count; ++c)
	{
		if (auto *vm = chunk.validity_masks.try_get(static_cast<uint8_t>(c)))
			vm->set_range_valid(out_row_base, batch_count);
		const TdcColumnDesc &col = layout->columns[c];
		const uint8_t *p = base + col.offset;
		switch (col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				uint8_t *const dst = &chunk.uint8_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					dst[r] = *p;
				break;
			}
			case TdcColumnKind::INT16:
			{
				int16_t *const dst = &chunk.int16_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int16_t));
				break;
			}
			case TdcColumnKind::INT32:
			{
				int32_t *const dst = &chunk.int32_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int32_t));
				break;
			}
			case TdcColumnKind::UINT32:
			{
				uint32_t *const dst = &chunk.uint32_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(uint32_t));
				break;
			}
			case TdcColumnKind::INT64:
			{
				int64_t *const dst = &chunk.int64_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(int64_t));
				break;
			}
			case TdcColumnKind::INT128:
			{
				NumericWideInt *const dst = &chunk.int128_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(NumericWideInt));
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				float *const dst = &chunk.float32_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(float));
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				double *const dst = &chunk.double_columns[c][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
					std::memcpy(&dst[r], p, sizeof(double));
				break;
			}
			case TdcColumnKind::STRING_REF:
				break;
		}
	}

	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		const TdcAggregateDesc &agg = layout->aggregates[a];
		const uint16_t out_col = static_cast<uint16_t>(layout->column_count + a);
		const uint8_t *p = base + agg.offset;
		switch (agg.kind)
		{
			case TdcAggKind::SUM_INT64:
			{
				int64_t *const dst = &chunk.int64_columns[out_col][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t sum = 0;
					int64_t cnt = 0;
					std::memcpy(&sum, p, sizeof(sum));
					std::memcpy(&cnt, p + 8, sizeof(cnt));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (cnt != 0)
					{
						dst[r] = sum;
						chunk.set_valid(out_col, out_row);
					}
					else
					{
						dst[r] = 0;
						chunk.set_null(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			{
				NumericWideInt *const dst = &chunk.int128_columns[out_col][out_row_base];
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					NumericWideInt sum;
					int64_t cnt = 0;
					std::memcpy(&sum, p, sizeof(sum));
					std::memcpy(&cnt, p + 16, sizeof(cnt));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (cnt != 0)
					{
						if (DecimalSumHasSpecial(cnt))
						{
							/* NaN / +Infinity / -Infinity was summed: PostgreSQL's result. */
							sum = DecimalSumSpecialResult(cnt);
							chunk.set_dec_may_have_special(out_col);
						}
						else
						{
							sum = DecimalSumFiniteResult(sum);
						}
						dst[r] = sum;
						chunk.set_valid(out_col, out_row);
					}
					else
					{
						dst[r] = WideIntFromInt64(0);
						chunk.set_null(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
			{
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					int64_t has_val = 0;
					std::memcpy(&v, p, sizeof(v));
					std::memcpy(&has_val, p + 8, sizeof(has_val));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (has_val == 0)
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, 0);
						chunk.set_null(out_col, out_row);
					}
					else
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, v);
						chunk.set_valid(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::MIN_NUMERIC:
			{
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (v == INT64_MAX)
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, 0);
						chunk.set_null(out_col, out_row);
					}
					else
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, v);
						if (yaap::core::IsDecimalSpecial(v))
							chunk.set_dec_may_have_special(out_col);
						chunk.set_valid(out_col, out_row);
					}
				}
				break;
			}
			case TdcAggKind::MAX_NUMERIC:
			{
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					const uint16_t out_row = static_cast<uint16_t>(out_row_base + r);
					if (v == INT64_MIN)
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, 0);
						chunk.set_null(out_col, out_row);
					}
					else
					{
						HashAggWriteSignedToBank(chunk, out_col, out_row, agg.output_phys, v);
						if (yaap::core::IsDecimalSpecial(v))
							chunk.set_dec_may_have_special(out_col);
						chunk.set_valid(out_col, out_row);
					}
				}
				break;
			}
			default:
			{
				int64_t *const dst = &chunk.int64_columns[out_col][out_row_base];
				if (auto *vm = chunk.validity_masks.try_get(static_cast<uint8_t>(out_col)))
					vm->set_range_valid(out_row_base, batch_count);
				for (uint16_t r = 0; r < batch_count; ++r, p += row_width)
				{
					int64_t v = 0;
					std::memcpy(&v, p, sizeof(v));
					dst[r] = v;
				}
				break;
			}
		}
	}
}

}  /* namespace */

SinkTaskPlan
PhysicalHashAggregate::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: hash aggregate payload missing during COMBINE scheduling");
	auto *payload = static_cast<HashAggSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	return {payload->partition_count, run_tasks, true};
}

int
PhysicalHashAggregate::MaxThreads(ExecCtx &ctx) const
{
	const uint32_t workers = EffectiveWorkerCount(ctx);
	/* When acting as a finalized source, cap task fan-out to partition_count
	 * so single-partition (e.g. scalar/perfect-hash) sources don't wake idle
	 * workers. Sink fan-out always honors EffectiveWorkerCount(ctx). */
	if (type() == PhysicalOperatorType::HASH_AGGREGATE)
	{
		const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
			? shared_payload_dp_
			: LoadSharedPayloadFromDescriptor(this);
		const HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
		if (payload != nullptr && payload->finalized && payload->partition_count > 0)
			return static_cast<int>(std::max(1u, std::min(workers, payload->partition_count)));
	}
	return static_cast<int>(workers);
}

dsa_pointer
PhysicalHashAggregate::LayoutDpFromDescriptor() const
{
	if (desc_ == nullptr)
		return InvalidDsaPointer;
	return desc_->kind == OpKind::PERFECT_HASH_AGGREGATE
		? desc_->body.perfect_hash_agg.layout
		: desc_->body.hash_agg.layout;
}

dsa_pointer
PhysicalHashAggregate::SharedPayloadDpFromDescriptor() const
{
	if (desc_ == nullptr)
		return InvalidDsaPointer;
	return desc_->kind == OpKind::PERFECT_HASH_AGGREGATE
		? desc_->body.perfect_hash_agg.shared_payload
		: desc_->body.hash_agg.shared_payload;
}

uint32_t
PhysicalHashAggregate::MaxGroupsFromDescriptor() const
{
	if (desc_ == nullptr)
		return 256;
	const uint32_t max_groups = desc_->kind == OpKind::PERFECT_HASH_AGGREGATE
		? desc_->body.perfect_hash_agg.max_groups
		: desc_->body.hash_agg.max_groups;
	return max_groups > 0 ? max_groups : 256;
}

uint32_t
PhysicalHashAggregate::PerfectHashCapacityFromDescriptor() const
{
	if (desc_ == nullptr)
		return 0;
	return desc_->kind == OpKind::PERFECT_HASH_AGGREGATE
		? desc_->body.perfect_hash_agg.perfect_hash_capacity
		: desc_->body.hash_agg.perfect_hash_capacity;
}

void
PhysicalHashAggregate::InitializeSharedSinkState(ExecCtx &ctx)
{
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_) ? layout_dp_ : LayoutDpFromDescriptor();
	const TupleDataLayout *layout = ResolveLayout(ctx.dsa, layout_dp);
	if (layout == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate missing TupleDataLayout");

	dsa_pointer shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ : SharedPayloadDpFromDescriptor();
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	const bool needs_init =
		payload == nullptr ||
		!DsaPointerIsValid(payload->partitions_dp) ||
		payload->partition_count == 0;
	if (!needs_init)
		return;

	uint32_t max_groups = MaxGroupsFromDescriptor();
	const uint32_t perfect_capacity = PerfectHashCapacityFromDescriptor();
	const bool use_perfect_hash = perfect_capacity > 0 &&
		CanEncodePerfectHashLayout(layout);
	const bool use_single_state = !use_perfect_hash &&
		IsSingleStateAggregate(layout);
	const uint32_t workers = EffectiveWorkerCount(ctx);
	if (use_single_state)
		max_groups = 1;
	const bool has_distinct_count = GetSingleDistinctCountAgg(layout);
	const uint32_t max_parts = (max_groups >= 200000u || has_distinct_count ||
		(max_groups >= 32768u && LayoutHasStringRef(layout))) ? 64u : 32u;
	const uint32_t min_parts = (!has_distinct_count &&
		(max_groups >= 200000u ||
		 (max_groups >= 32768u && LayoutHasStringRef(layout)))) ? 64u : 1u;
	const uint32_t partition_count = (use_perfect_hash || use_single_state) ? 1u :
		std::max(min_parts, std::min(max_parts,
			HashAggChoosePartitionCount(workers, layout->row_width)));
	const uint32_t per_partition_groups = PartitionRowCapacity(max_groups, partition_count);
	const uint32_t initial_global_partition_rows = InitialPartitionRows(ctx, layout,
		max_groups, partition_count, workers);

	if (!DsaPointerIsValid(shared_payload_dp))
		shared_payload_dp = dsa_allocate0(ctx.dsa, sizeof(HashAggSharedPayload));
	payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	payload->layout_dp = layout_dp;
	payload->partition_count = partition_count;
	payload->partition_mask = partition_count - 1u;
	payload->max_groups = max_groups;
	payload->local_state_slot_count = workers;
	payload->perfect_hash_capacity = use_perfect_hash ? perfect_capacity : 0;
	payload->finalized = false;
	pg_atomic_init_u32(&payload->source_partition_next, 0);
	payload->partitions_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(partition_count) * sizeof(HashAggPartition));
	payload->local_partitions_registry_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(payload->local_state_slot_count) * sizeof(dsa_pointer));
	payload->publication_dp = InvalidDsaPointer;
	pg_atomic_init_u32(&payload->combine_partitions_done, 0);
	pg_atomic_init_u32(&payload->distinct_saw_input, 0);
	HashAggPartition *partitions = ResolvePartitions(ctx.dsa, payload);
	auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
		registry[slot] = InvalidDsaPointer;

	uint32_t global_aht_init_rows = initial_global_partition_rows;
	if (auto *budget = ResolveBufferState(ctx);
		budget != nullptr && budget->hard_limit > 0 && partition_count > 0)
	{
		const uint64_t aht_budget_divisor = max_groups >= 10000000u ? 8u : 32u;
		const uint32_t aht_cap_rows = max_groups >= 10000000u ? 524288u : 131072u;
		const uint64_t per_part_aht_budget =
			std::max<uint64_t>(AggregateHashTableAllocSize(32u),
				(budget->hard_limit / aht_budget_divisor) / partition_count);
		uint32_t capped = std::min<uint32_t>(per_partition_groups, aht_cap_rows);
		while (capped > initial_global_partition_rows &&
			   AggregateHashTableAllocSize(AggregateHashTableChooseCapacity(capped)) > per_part_aht_budget)
			capped >>= 1;
		if (capped > global_aht_init_rows)
			global_aht_init_rows = capped;
	}
	const bool prefer_large_arena = max_groups >= 200000u;

	for (uint32_t part_idx = 0; part_idx < partition_count; ++part_idx)
	{
		HashAggPartition &part = partitions[part_idx];
		LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
		if (!has_distinct_count && TryInitSegmentBackedTdc(ctx, part, layout_dp, layout,
							partition_count, initial_global_partition_rows, true, prefer_large_arena))
		{
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, global_aht_init_rows,
					   &part.aht_dp, &aht);
			AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, initial_global_partition_rows);
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
			initial_global_partition_rows);
		part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			initial_global_partition_rows,
			layout->row_width,
			heap_capacity);
		auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		TupleDataCollectionInit(tdc,
			initial_global_partition_rows,
			layout->row_width,
			layout_dp,
			heap_capacity);
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_global_partition_rows, &part.aht_dp, &aht);
	}
	InitDistinctGlobalPartitions(ctx, payload, layout);
	if (!has_distinct_count && CanUseSegmentBackedLocalTdc(layout, partition_count) &&
		SegmentBackingFits(ctx, layout, per_partition_groups))
	{
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state != nullptr && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			payload->publication_dp = buffer::YaapSegmentPublicationDirectoryCreate(
				ctx.dsa, buffer_state, 1, partition_count, workers);
	}
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSinkState>
PhysicalHashAggregate::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<HashAggGlobalSinkState>();
	state->dsa = ctx.dsa;
	state->desc = desc_;
	state->layout_dp = DsaPointerIsValid(layout_dp_) ? layout_dp_ : LayoutDpFromDescriptor();
	state->layout = ResolveLayout(ctx.dsa, state->layout_dp);
	state->shared_payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ : SharedPayloadDpFromDescriptor();
	state->max_groups = MaxGroupsFromDescriptor();
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;

	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate missing TupleDataLayout");
	if (state->payload != nullptr && state->payload->distinct_agg_count > 0)
	{
		state->distinct_agg_count = state->payload->distinct_agg_count;
		for (uint16_t d = 0; d < state->distinct_agg_count; ++d)
		{
			state->distinct_agg_indices[d] = state->payload->distinct_agg_indices[d];
			state->distinct_layout_dps[d] = state->payload->distinct_layout_dps[d];
			state->distinct_layouts[d] = ResolveLayout(ctx.dsa, state->distinct_layout_dps[d]);
			if (DsaPointerIsValid(state->payload->distinct_partitions_dps[d]))
			{
				state->distinct_partitions_list[d] = static_cast<HashAggPartition *>(
					dsa_get_address(ctx.dsa, state->payload->distinct_partitions_dps[d]));
			}
		}
		state->distinct_partitions = state->distinct_partitions_list[0];
		state->distinct_layout_dp = state->distinct_layout_dps[0];
		state->distinct_layout = state->distinct_layouts[0];
	}

	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		elog(ERROR, "pg_yaap: hash aggregate global payload not initialized");

	return state;
}

std::unique_ptr<LocalSinkState>
PhysicalHashAggregate::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(gstate);
	auto state = std::make_unique<HashAggLocalSinkState>();
	state->layout = global.layout;
	state->layout_dp = global.layout_dp;
	state->max_groups = global.max_groups;
	state->partition_count = global.partition_count;
	state->partition_mask = global.payload->partition_mask;
	state->partition_shift = HashAggPartitionShift(state->partition_mask);
	state->perfect_capacity = global.payload->perfect_hash_capacity;
	state->use_perfect_hash = state->perfect_capacity > 0;
	state->has_distinct_count = CollectDistinctCountAggs(state->layout,
		state->distinct_agg_indices, &state->distinct_agg_count);
	state->distinct_agg_idx = state->has_distinct_count ? state->distinct_agg_indices[0] : UINT16_MAX;
	const bool local_distinct_mode = state->has_distinct_count &&
		state->distinct_agg_count == 1 &&
		state->layout->aggregate_count == 1;
	if (state->has_distinct_count && !local_distinct_mode)
	{
		state->use_perfect_hash = false;
		state->perfect_capacity = 0;
		state->partition_count = global.partition_count;
		state->partition_mask = global.payload->partition_mask;
		state->partition_shift = HashAggPartitionShift(state->partition_mask);
		state->distinct_layout = global.distinct_layout;
		state->distinct_layout_dp = global.distinct_layout_dp;
		/* Multi-aggregate COUNT(DISTINCT) shares group state directly on
		 * global partitions; skip duplicate local AHT allocations here. */
		return state;
	}
	if (local_distinct_mode)
	{
		state->use_perfect_hash = false;
		state->perfect_capacity = 0;
		state->distinct_layout = global.distinct_layout;
		state->distinct_layout_dp = global.distinct_layout_dp;
	}
	if (state->use_perfect_hash)
	{
		state->partition_count = 1;
		state->partition_mask = 0;
		state->partition_shift = 0;
		state->perfect_row_indices.assign(state->perfect_capacity, TDC_INVALID_ROW_INDEX);
	}
	const TupleDataLayout *local_layout = local_distinct_mode ? state->distinct_layout : state->layout;
	const dsa_pointer local_layout_dp = local_distinct_mode ? state->distinct_layout_dp : global.layout_dp;
	const uint32_t per_partition_groups = PartitionRowCapacity(state->max_groups, state->partition_count);
	/* Cardinality estimates are global upper bounds.  Reserving that capacity
	 * in every worker/partition multiplies a sparse aggregation (Q1 has four
	 * groups) by workers × partitions.  Start bounded and grow on demand. */
	const uint32_t workers = EffectiveWorkerCount(ctx);
	uint32_t local_groups = static_cast<uint32_t>(
		(static_cast<uint64_t>(state->max_groups) + workers - 1u) / workers);
	if (local_distinct_mode && state->layout->column_count == 0)
		local_groups = std::max<uint32_t>(local_groups, 524288u);
	const uint32_t initial_local_partition_rows = InitialPartitionRows(ctx, local_layout,
		local_groups, state->partition_count, workers);
	state->initial_partition_rows = initial_local_partition_rows;

	auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionTaskSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		elog(ERROR, "pg_yaap: hash aggregate local registry missing");

	if (DsaPointerIsValid(registry[slot]))
	{
		state->local_partitions_dp = registry[slot];
		state->local_partitions = static_cast<HashAggPartition *>(
			dsa_get_address(ctx.dsa, state->local_partitions_dp));
		state->segmented_writers.resize(state->partition_count);
		if (state->use_perfect_hash)
		{
			const auto *tdc = ResolveTdc(ctx.dsa, state->local_partitions[0].tdc_dp);
			if (tdc != nullptr)
			{
				const uint32_t existing = pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&tdc->row_count));
				for (uint32_t r = 0; r < existing; ++r)
				{
					uint32_t key = 0;
					if (!EncodePerfectHashRowKey(state->layout,
						TupleDataCollectionGetRowConst(tdc, r), &key) ||
						key >= state->perfect_capacity)
						elog(ERROR, "pg_yaap: hash aggregate perfect reattach key out of domain");
					state->perfect_row_indices[key] = r;
				}
			}
		}
		for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
		{
			HashAggPartition &part = state->local_partitions[part_idx];
			if (!part.segment_backed)
				continue;
			auto *tail_seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, part.segment_desc_dp));
			auto *first_seg = DsaPointerIsValid(part.segment_first_desc_dp)
				? static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, part.segment_first_desc_dp))
				: tail_seg;
			auto *writer_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tail_seg == nullptr || first_seg == nullptr || writer_tdc == nullptr)
				elog(ERROR, "pg_yaap: hash aggregate local segmented partition missing on reattach");
			buffer::YaapSegmentedTdcInit(&state->segmented_writers[part_idx],
				part.segment_arena_dp, global.layout_dp, slot,
				writer_tdc->row_width, writer_tdc->row_capacity, writer_tdc->heap_capacity,
				0, "hash aggregate local writer");
			state->segmented_writers[part_idx].first =
				{first_seg->arena_id, first_seg->segment_id, first_seg->generation};
			state->segmented_writers[part_idx].active =
				{tail_seg->arena_id, tail_seg->segment_id, tail_seg->generation};
			state->segmented_writers[part_idx].segment_count = 1;
			state->segmented_writers[part_idx].row_count = part.segment_row_count;
		}
		return state;
	}

	state->local_partitions_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(state->partition_count) * sizeof(HashAggPartition));
	state->local_partitions = static_cast<HashAggPartition *>(
		dsa_get_address(ctx.dsa, state->local_partitions_dp));
	state->segmented_writers.resize(state->partition_count);

	for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
	{
		HashAggPartition &part = state->local_partitions[part_idx];
		LWLockInitialize(&part.mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
		if (!state->use_perfect_hash && !state->has_distinct_count &&
			!IsSingleStateAggregate(state->layout) &&
			global.partitions != nullptr && global.partitions[part_idx].segment_backed &&
			initial_local_partition_rows >= kMinLocalSegmentBackedRows &&
			TryInitSegmentBackedTdc(ctx, part, global.layout_dp, state->layout,
									 state->partition_count, initial_local_partition_rows))
		{
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows,
						   &part.aht_dp, &aht);
			AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, per_partition_groups);
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, part.segment_desc_dp));
			auto *writer_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			buffer::YaapSegmentedTdcInit(&state->segmented_writers[part_idx],
				part.segment_arena_dp, global.layout_dp,
				slot,
					writer_tdc->row_width, writer_tdc->row_capacity, writer_tdc->heap_capacity,
					0, "hash aggregate local writer");
			state->segmented_writers[part_idx].first =
				{segment->arena_id, segment->segment_id, segment->generation};
			state->segmented_writers[part_idx].active =
				{segment->arena_id, segment->segment_id, segment->generation};
			state->segmented_writers[part_idx].segment_count = 1;
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(local_layout,
			initial_local_partition_rows);
		part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			initial_local_partition_rows,
			local_layout->row_width,
			heap_capacity);
		auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		TupleDataCollectionInit(tdc,
			initial_local_partition_rows,
			local_layout->row_width,
			local_layout_dp,
			heap_capacity);
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows, &part.aht_dp, &aht);
	}
	registry[slot] = state->local_partitions_dp;

	return state;
}

static void
FlushLocalPartitionToGlobal(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx,
                            uint64_t budget_bytes);

static void
InsertNullDistinctGroupRows(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            PipelineChunk &in,
                            const uint16_t *null_rows,
                            uint16_t null_count)
{
	if (null_count == 0 || local.layout->column_count == 0)
		return;
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> results;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> part_rows;
	for (uint16_t i = 0; i < null_count; ++i)
	{
		const uint16_t row_idx = null_rows[i];
		hashes[row_idx] = HashGroup(local.layout, in, row_idx);
		partitions[row_idx] = static_cast<uint32_t>(hashes[row_idx] >> local.partition_shift) &
			local.partition_mask;
	}
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		uint16_t cnt = 0;
		for (uint16_t i = 0; i < null_count; ++i)
		{
			const uint16_t row_idx = null_rows[i];
			if (partitions[row_idx] == part_idx)
				part_rows[cnt++] = row_idx;
		}
		if (cnt == 0)
			continue;
		HashAggPartition &group_part = global.partitions[part_idx];
		LWLockAcquire(&group_part.mutex, LW_EXCLUSIVE);
		PG_TRY();
		{
			TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			while (PartitionNeedsGrowForChunkBatch(local.layout, group_tdc,
				in, part_rows.data(), cnt))
			{
				GrowTdcForPartition(ctx, global.layout_dp, local.layout, group_part,
					RequiredHeapBytesForChunkRows(local.layout, in, part_rows.data(), cnt),
					cnt);
				group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
			}
			for (uint16_t i = 0; i < cnt; ++i)
			{
				inputs[i].row_idx = part_rows[i];
				inputs[i].hash = hashes[part_rows[i]];
			}
			AggregateHashTableFindOrInsertBatch(ResolveAht(ctx.dsa, group_part.aht_dp),
				group_tdc, local.layout, in, inputs.data(), cnt, results.data());
			if (AggregateHashTableShouldResize(ResolveAht(ctx.dsa, group_part.aht_dp), group_tdc))
				ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, local.layout, &group_part.aht_dp);
		}
		PG_CATCH();
		{
			LWLockRelease(&group_part.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&group_part.mutex);
	}
}

static SinkResultType
SinkChunkDistinctLocal(ExecCtx &ctx, HashAggLocalSinkState &local,
                       HashAggGlobalSinkState &global, PipelineChunk &in)
{
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (!local.saw_distinct_input && global.payload != nullptr)
	{
		pg_atomic_write_u32(&global.payload->distinct_saw_input, 1);
		local.saw_distinct_input = true;
	}
	const TdcAggregateDesc &distinct_agg = local.layout->aggregates[local.distinct_agg_idx];
	const bool unkeyed = (local.layout->column_count == 0);
	const bool dedup_unkeyed_empty_str = unkeyed && distinct_agg.input_is_string != 0;
	const VecStringRef *const distinct_strs = dedup_unkeyed_empty_str
		? in.string_columns[distinct_agg.src_col_idx] : nullptr;

	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> distinct_hashes;
	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> group_hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> null_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;

	constexpr uint32_t kInlinePartitionCap = 64;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	uint16_t null_count = 0;

	const auto *distinct_vm = in.validity_masks.try_get(distinct_agg.src_col_idx);
	const bool has_distinct_nulls =
		(distinct_vm != nullptr && distinct_vm->has_any_null(in.count)) ||
		in.has_any_dictionary_on_slot(static_cast<uint8_t>(distinct_agg.src_col_idx)) ||
		in.is_constant(static_cast<uint8_t>(distinct_agg.src_col_idx));
	const bool batch_hash_distinct = !has_distinct_nulls ||
		local.distinct_layout->validity_width > 0 ||
		distinct_agg.input_is_string == 0;
	if (batch_hash_distinct)
		HashGroupBatchPhysical(local.distinct_layout, in, distinct_hashes.data());
	if (!unkeyed)
		HashGroupBatchPhysical(local.layout, in, group_hashes.data());

	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return SinkResultType::FINISHED;
		if (has_distinct_nulls && in.is_null(distinct_agg.src_col_idx, row_idx))
		{
			if (!unkeyed)
				null_rows[null_count++] = row_idx;
			partitions[row_idx] = UINT32_MAX;
			continue;
		}
		if (dedup_unkeyed_empty_str && distinct_strs[row_idx].len == 0)
		{
			if (local.seen_empty_distinct_str)
			{
				partitions[row_idx] = UINT32_MAX;
				continue;
			}
			local.seen_empty_distinct_str = true;
		}
		const uint64_t dh = batch_hash_distinct
			? distinct_hashes[row_idx]
			: (distinct_hashes[row_idx] = HashGroup(local.distinct_layout, in, row_idx));
		const uint64_t ph = unkeyed ? dh : group_hashes[row_idx];
		const uint32_t p = static_cast<uint32_t>(ph >> local.partition_shift) &
			local.partition_mask;
		partitions[row_idx] = p;
		if (use_radix_scatter)
			++part_counts[p];
	}

	if (null_count > 0)
		InsertNullDistinctGroupRows(ctx, global, local, in, null_rows.data(), null_count);

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			const uint32_t p = partitions[row_idx];
			if (p != UINT32_MAX)
				probe_rows[part_write[p]++] = row_idx;
		}
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				if (partitions[row_idx] == part_idx)
					probe_rows[probe_count++] = row_idx;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.distinct_layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.distinct_layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.distinct_layout, tdc, req_heap, probe_count) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.distinct_layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.distinct_layout,
				local.distinct_layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.distinct_layout, in, part_rows, probe_count),
				probe_count);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local distinct hash aggregate TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t row_idx = part_rows[i];
			probe_inputs[i].row_idx = row_idx;
			probe_inputs[i].hash = distinct_hashes[row_idx];
		}
		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.distinct_layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.distinct_layout,
				&part.aht_dp);
		}
	}
	return SinkResultType::NEED_MORE_INPUT;
}

static inline void
ApplyPreAggDelta(const TdcAggregateDesc &agg,
                 uint8_t *row_ptr,
                 NumericWideInt sum128,
                 int64_t sum64,
                 int64_t cnt)
{
	if (cnt == 0)
		return;
	switch (agg.kind)
	{
		case TdcAggKind::SUM_NUMERIC:
		case TdcAggKind::AVG_NUMERIC:
		{
			NumericWideInt s;
			std::memcpy(&s, row_ptr + agg.offset, sizeof(s));
			s += sum128;
			std::memcpy(row_ptr + agg.offset, &s, sizeof(s));
			int64_t c;
			std::memcpy(&c, row_ptr + agg.offset + 16, sizeof(c));
			c += cnt;
			std::memcpy(row_ptr + agg.offset + 16, &c, sizeof(c));
			break;
		}
		case TdcAggKind::SUM_INT64:
		{
			int64_t s;
			std::memcpy(&s, row_ptr + agg.offset, sizeof(s));
			s += sum64;
			std::memcpy(row_ptr + agg.offset, &s, sizeof(s));
			int64_t c;
			std::memcpy(&c, row_ptr + agg.offset + 8, sizeof(c));
			c += cnt;
			std::memcpy(row_ptr + agg.offset + 8, &c, sizeof(c));
			break;
		}
		case TdcAggKind::COUNT_STAR:
		case TdcAggKind::COUNT_NONNULL:
		{
			int64_t c;
			std::memcpy(&c, row_ptr + agg.offset, sizeof(c));
			c += cnt;
			std::memcpy(row_ptr + agg.offset, &c, sizeof(c));
			break;
		}
		default:
			Assert(false);
			break;
	}
}

template <typename InitFn, typename AccumFn, typename StoreFn>
static uint16_t
CollapseConsecutiveInt32Runs(uint16_t n,
                             const int32_t *__restrict keys,
                             const ValidityMask<PIPELINE_DEFAULT_CHUNK_SIZE> *key_vm,
                             int32_t *__restrict run_keys,
                             uint8_t *__restrict run_key_nulls,
                             InitFn &&init_acc,
                             AccumFn &&accum_row,
                             StoreFn &&store_run)
{
	uint16_t run_n = 0;
	if (key_vm == nullptr)
	{
		for (uint16_t i = 0; i < n; )
		{
			const int32_t k = keys[i];
			init_acc();
			do
			{
				accum_row(i);
				++i;
			} while (i < n && keys[i] == k);
			run_keys[run_n] = k;
			run_key_nulls[run_n] = 0;
			store_run(run_n);
			++run_n;
		}
		return run_n;
	}
	for (uint16_t i = 0; i < n; )
	{
		const int32_t k = keys[i];
		const uint8_t kn = key_vm->row_is_null(i) ? 1u : 0u;
		init_acc();
		do
		{
			accum_row(i);
			++i;
			if (i >= n)
				break;
			const uint8_t kn_i = key_vm->row_is_null(i) ? 1u : 0u;
			if (kn_i != kn || (kn == 0 && keys[i] != k))
				break;
		} while (true);
		run_keys[run_n] = k;
		run_key_nulls[run_n] = kn;
		store_run(run_n);
		++run_n;
	}
	return run_n;
}

static SinkResultType
SinkChunkPreAggInt32(ExecCtx &ctx,
                     HashAggLocalSinkState &local,
                     HashAggGlobalSinkState &global,
                     PipelineChunk &in)
{
	const TdcColumnDesc &col0 = local.layout->columns[0];
	const TdcAggregateDesc &agg = local.layout->aggregates[0];
	const uint16_t key_slot = col0.src_col_idx;
	const uint16_t agg_slot = agg.src_col_idx;
	const uint16_t logical_n = in.count;
	const int32_t *__restrict keys = in.int32_columns[key_slot];
	const auto *key_vm = local.layout->validity_width > 0
		? in.validity_masks.try_get(key_slot)
		: nullptr;
	const bool key_has_nulls = (key_vm != nullptr && key_vm->has_any_null(logical_n));
	const auto *eff_key_vm = key_has_nulls ? key_vm : nullptr;

	std::array<int32_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_keys;
	std::array<uint8_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_key_nulls;
	std::array<NumericWideInt, PIPELINE_DEFAULT_CHUNK_SIZE> run_sum128;
	std::array<int64_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_sum64;
	std::array<int64_t, PIPELINE_DEFAULT_CHUNK_SIZE> run_cnt;

	uint16_t run_n = 0;
	if (agg.kind == TdcAggKind::SUM_NUMERIC || agg.kind == TdcAggKind::AVG_NUMERIC)
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.validity_masks.try_get(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		const int64_t *__restrict agg_vals = in.int64_columns[agg_slot];
		NumericWideInt cur_sum = 0;
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveInt32Runs(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_sum = 0; cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
				{
					cur_sum += static_cast<NumericWideInt>(agg_vals[i]);
					++cur_cnt;
				}
			},
			[&](uint16_t r) {
				run_sum128[r] = cur_sum;
				run_cnt[r] = cur_cnt;
			});
	}
	else if (agg.kind == TdcAggKind::SUM_INT64)
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.validity_masks.try_get(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		const int64_t *__restrict agg_vals = in.int64_columns[agg_slot];
		int64_t cur_sum = 0;
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveInt32Runs(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_sum = 0; cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
				{
					cur_sum += agg_vals[i];
					++cur_cnt;
				}
			},
			[&](uint16_t r) {
				run_sum64[r] = cur_sum;
				run_cnt[r] = cur_cnt;
			});
	}
	else if (agg.kind == TdcAggKind::COUNT_STAR)
	{
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveInt32Runs(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_cnt = 0; },
			[&](uint16_t) { ++cur_cnt; },
			[&](uint16_t r) { run_cnt[r] = cur_cnt; });
	}
	else
	{
		Assert(agg_slot < kDataChunkMaxSlots);
		const auto *agg_vm = in.validity_masks.try_get(agg_slot);
		const bool agg_has_nulls = (agg_vm != nullptr && agg_vm->has_any_null(logical_n));
		int64_t cur_cnt = 0;
		run_n = CollapseConsecutiveInt32Runs(
			logical_n, keys, eff_key_vm, run_keys.data(), run_key_nulls.data(),
			[&]() { cur_cnt = 0; },
			[&](uint16_t i) {
				if (!agg_has_nulls || !agg_vm->row_is_null(i))
					++cur_cnt;
			},
			[&](uint16_t r) { run_cnt[r] = cur_cnt; });
	}

	std::memcpy(in.int32_columns[key_slot], run_keys.data(), sizeof(int32_t) * run_n);
	if (key_has_nulls)
		in.validity(static_cast<uint8_t>(key_slot)).from_null_bytes(run_key_nulls.data(), run_n);
	else if (auto *dst_vm = in.validity_masks.try_get(key_slot))
		dst_vm->set_all_valid();
	in.count = run_n;
	in.has_selection = false;

	if (PipelineCancelRequested(ctx))
		return SinkResultType::FINISHED;

	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;

	constexpr uint32_t kInlinePartitionCap = 64;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	const uint32_t shift = local.partition_shift;
	const uint32_t mask = local.partition_mask;

	if (!key_has_nulls)
	{
		for (uint16_t r = 0; r < run_n; ++r)
		{
			const uint64_t h = HashSingleGroupInt32Value(run_keys[r]);
			hashes[r] = h;
			const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
			partitions[r] = p;
			if (use_radix_scatter)
				++part_counts[p];
		}
	}
	else
	{
		for (uint16_t r = 0; r < run_n; ++r)
		{
			const uint64_t h = (run_key_nulls[r] == 0)
				? HashSingleGroupInt32Value(run_keys[r])
				: HashGroup(local.layout, in, r);
			hashes[r] = h;
			const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
			partitions[r] = p;
			if (use_radix_scatter)
				++part_counts[p];
		}
	}

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t r = 0; r < run_n; ++r)
			probe_rows[part_write[partitions[r]]++] = r;
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t r = 0; r < run_n; ++r)
			{
				if (partitions[r] == part_idx)
					probe_rows[probe_count++] = r;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		if (part.segment_backed)
		{
			auto *state = ResolveBufferState(ctx);
			if (state == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate buffer state missing");
			buffer::YaapSegmentedTdc &writer = local.segmented_writers[part_idx];
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint16_t r = part_rows[i];
				TupleDataCollection *row_store = nullptr;
				uint8_t *row = nullptr;
				auto *aht = ResolveAht(ctx.dsa, part.aht_dp);
				if (aht == nullptr)
					elog(ERROR, "pg_yaap: segmented local aggregate AHT missing");
				if (static_cast<uint64_t>(part.segment_row_count + 1u) * 3u >=
					static_cast<uint64_t>(aht->capacity) * 2u)
				{
					GrowSegmentedLocalAht(ctx, part, part.segment_row_count, local.layout);
					aht = ResolveAht(ctx.dsa, part.aht_dp);
				}
				const bool inserted = AggregateHashTableFindOrInsertSegmented(
					aht, ctx.dsa, part.segment_arena_dp,
					state, &writer, &part.segment_row_count, local.layout, in, r,
					hashes[r], &row_store, &row);
				(void) inserted;
				ApplyPreAggDelta(agg, row, run_sum128[r], run_sum64[r], run_cnt[r]);
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				part.segment_arena_dp, writer.active);
			if (tail == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate tail missing");
			part.segment_desc_dp = tail->self_dp;
			part.segment_id = tail->segment_id;
			part.segment_generation = tail->generation;
			part.tdc_dp = tail->payload_dp;
			if (const uint64_t sink_target = state->soft_limit / 2u;
				buffer::YaapBufferResidentBytes(state) > sink_target)
			{
				for (uint32_t sp = 0; sp < local.partition_count; ++sp)
				{
					if (buffer::YaapBufferResidentBytes(state) <= sink_target)
						break;
					if (local.local_partitions[sp].segment_backed)
						SpillLocalPartitionPublishedChain(ctx, local.local_partitions[sp], sp,
							false, sink_target);
				}
			}
			continue;
		}

		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.layout, tdc, req_heap, probe_count) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.layout,
				local.layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.layout, in, part_rows, probe_count),
				probe_count);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t r = part_rows[i];
			probe_inputs[i].row_idx = r;
			probe_inputs[i].hash = hashes[r];
		}

		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.layout,
				&part.aht_dp);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		}

		uint8_t *const rows_base = tdc->rows;
		const uint32_t row_width = tdc->row_width;
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t r = probe_results[i].row_idx;
			uint8_t *row_ptr = rows_base +
				static_cast<size_t>(probe_results[i].canonical_row_idx) * row_width;
			ApplyPreAggDelta(agg, row_ptr, run_sum128[r], run_sum64[r], run_cnt[r]);
		}
	}

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
		if (local.local_partitions[part_idx].segment_backed)
			SyncSegmentUsed(ctx, local.local_partitions[part_idx],
				ResolveTdc(ctx.dsa, local.local_partitions[part_idx].tdc_dp));
	return SinkResultType::NEED_MORE_INPUT;
}

SinkResultType
PhysicalHashAggregate::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSinkState &>(input.local_state);
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (local.has_distinct_count)
	{
		if (local.layout->aggregate_count == 1)
		{
			MaterializeAggregateInputsIfEncoded(local.layout, in);
			return SinkChunkDistinctLocal(ctx, local, global, in);
		}
		if (in.has_any_dictionary())
			in.materialize_dictionaries();
		if (in.has_any_constant())
			in.materialize_constants();
		return SinkChunkDistinctCountShared(ctx, local, global, in);
	}
	MaterializeAggregateInputsIfEncoded(local.layout, in);
	if (pg_yaap_trace_hooks && local.layout->column_count == 0 && local.layout->aggregate_count > 0)
		elog(LOG,
		     "pg_yaap: HashAgg.SinkChunk in_count=%u partitions=%u perfect=%d",
		     in.count,
		     local.partition_count,
		     local.use_perfect_hash ? 1 : 0);
	if (local.use_perfect_hash)
	{
		SinkChunkPerfectHash(ctx, local, in);
		return SinkResultType::NEED_MORE_INPUT;
	}
	if (IsSingleStateAggregate(local.layout))
	{
		SinkChunkSingleState(ctx, local, in);
		return SinkResultType::NEED_MORE_INPUT;
	}

	if (!in.has_selection &&
		logical_n >= 32 &&
		local.layout->column_count == 1 &&
		local.layout->columns[0].kind == TdcColumnKind::INT32 &&
		local.layout->aggregate_count == 1 &&
		!in.has_any_dictionary_on_slot(static_cast<uint8_t>(local.layout->columns[0].src_col_idx)) &&
		!in.is_constant(static_cast<uint8_t>(local.layout->columns[0].src_col_idx)))
	{
		const TdcAggregateDesc &agg0 = local.layout->aggregates[0];
		const bool supported_agg =
			(agg0.kind == TdcAggKind::SUM_NUMERIC ||
			 agg0.kind == TdcAggKind::AVG_NUMERIC ||
			 agg0.kind == TdcAggKind::SUM_INT64 ||
			 agg0.kind == TdcAggKind::COUNT_STAR ||
			 agg0.kind == TdcAggKind::COUNT_NONNULL);
		const bool input_bank_ok =
			(agg0.kind == TdcAggKind::COUNT_STAR || agg0.kind == TdcAggKind::COUNT_NONNULL) ||
			yaap::core::CanonicalBankType(agg0.input_phys) == yaap::core::PhysicalType::INT64;
		if (supported_agg && input_bank_ok && !DecimalAggInputMayHaveSpecial(local.layout, in))
		{
			const uint16_t key_slot = local.layout->columns[0].src_col_idx;
			const int32_t *__restrict keys = in.int32_columns[key_slot];
			const auto *key_vm = local.layout->validity_width > 0
				? in.validity_masks.try_get(key_slot)
				: nullptr;
			const bool key_has_nulls = (key_vm != nullptr && key_vm->has_any_null(logical_n));
			uint32_t adj_matches = 0;
			if (!key_has_nulls)
			{
				for (uint16_t i = 1; i < 32; ++i)
					adj_matches += static_cast<uint32_t>(keys[i] == keys[i - 1]);
			}
			else
			{
				for (uint16_t i = 1; i < 32; ++i)
				{
					const bool prev_null = key_vm->row_is_null(i - 1);
					const bool cur_null = key_vm->row_is_null(i);
					if (prev_null == cur_null && (cur_null || keys[i] == keys[i - 1]))
						++adj_matches;
				}
			}
			if (adj_matches >= 4)
				return SinkChunkPreAggInt32(ctx, local, global, in);
		}
	}

	std::array<uint64_t, PIPELINE_DEFAULT_CHUNK_SIZE> hashes;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> partitions;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> probe_rows;
	std::array<AggregateHashTableBatchProbeInput, PIPELINE_DEFAULT_CHUNK_SIZE> probe_inputs;
	std::array<AggregateHashTableBatchProbeResult, PIPELINE_DEFAULT_CHUNK_SIZE> probe_results;
	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_canonical_rows;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_row_indices;

	constexpr uint32_t kInlinePartitionCap = 64;
	std::array<uint16_t, kInlinePartitionCap> part_counts{};
	std::array<uint16_t, kInlinePartitionCap> part_offsets{};
	std::array<uint16_t, kInlinePartitionCap> part_write{};
	const bool use_radix_scatter = local.partition_count <= kInlinePartitionCap;
	const bool fast_single_key_hash = !in.has_selection &&
		local.layout->column_count == 1 &&
		(local.layout->columns[0].kind == TdcColumnKind::INT32 ||
		 local.layout->columns[0].kind == TdcColumnKind::INT64) &&
		!in.has_any_dictionary_on_slot(static_cast<uint8_t>(local.layout->columns[0].src_col_idx)) &&
		!in.is_constant(static_cast<uint8_t>(local.layout->columns[0].src_col_idx));
	if (fast_single_key_hash)
	{
		if (PipelineCancelRequested(ctx))
			return SinkResultType::FINISHED;
		const TdcColumnDesc &col0 = local.layout->columns[0];
		const auto *vm = in.validity_masks.try_get(col0.src_col_idx);
		const bool has_nulls = (local.layout->validity_width > 0) &&
			(vm != nullptr && vm->has_any_null(logical_n));
		const uint64_t null_hash = has_nulls
			? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
			: 0;
		const uint32_t shift = local.partition_shift;
		const uint32_t mask = local.partition_mask;
		if (col0.kind == TdcColumnKind::INT64)
		{
			const int64_t *__restrict vals = in.int64_columns[col0.src_col_idx];
			if (!has_nulls)
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = HashSingleGroupInt64Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
			else
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = vm->row_is_null(row_idx)
						? null_hash
						: HashSingleGroupInt64Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
		}
		else
		{
			const int32_t *__restrict vals = in.int32_columns[col0.src_col_idx];
			if (!has_nulls)
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = HashSingleGroupInt32Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
			else
			{
				for (uint16_t row_idx = 0; row_idx < logical_n; ++row_idx)
				{
					const uint64_t h = vm->row_is_null(row_idx)
						? null_hash
						: HashSingleGroupInt32Value(vals[row_idx]);
					hashes[row_idx] = h;
					const uint32_t p = static_cast<uint32_t>(h >> shift) & mask;
					partitions[row_idx] = p;
					if (use_radix_scatter)
						++part_counts[p];
				}
			}
		}
	}
	else
	{
		HashGroupBatchPhysical(local.layout, in, hashes.data());
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			if (PipelineCancelRequestedEvery(ctx, s))
				return SinkResultType::FINISHED;
			const uint32_t p = static_cast<uint32_t>(hashes[row_idx] >> local.partition_shift) &
				local.partition_mask;
			partitions[row_idx] = p;
			if (use_radix_scatter)
				++part_counts[p];
		}
	}

	if (use_radix_scatter)
	{
		uint16_t offset = 0;
		for (uint32_t p = 0; p < local.partition_count; ++p)
		{
			part_offsets[p] = offset;
			part_write[p] = offset;
			offset += part_counts[p];
		}
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			probe_rows[part_write[partitions[row_idx]]++] = row_idx;
		}
	}

	const uint64_t local_flush_budget = LocalPartitionFlushBudgetBytes(ctx, local.partition_count);
	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkResultType::FINISHED;
		uint16_t probe_count = 0;
		uint16_t *part_rows = probe_rows.data();
		if (use_radix_scatter)
		{
			probe_count = part_counts[part_idx];
			part_rows = probe_rows.data() + part_offsets[part_idx];
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				if (partitions[row_idx] != part_idx)
					continue;
				probe_rows[probe_count++] = row_idx;
			}
		}
		if (probe_count == 0)
			continue;

		HashAggPartition &part = local.local_partitions[part_idx];
		if (part.segment_backed)
		{
			auto *state = ResolveBufferState(ctx);
			if (state == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate buffer state missing");
			buffer::YaapSegmentedTdc &writer = local.segmented_writers[part_idx];
			const bool decimal_special_input = DecimalAggInputMayHaveSpecial(local.layout, in);
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint16_t row_idx = part_rows[i];
				TupleDataCollection *row_store = nullptr;
				uint8_t *row = nullptr;
				auto *aht = ResolveAht(ctx.dsa, part.aht_dp);
				if (aht == nullptr)
					elog(ERROR, "pg_yaap: segmented local aggregate AHT missing");
				if (static_cast<uint64_t>(part.segment_row_count + 1u) * 3u >=
					static_cast<uint64_t>(aht->capacity) * 2u)
				{
					GrowSegmentedLocalAht(ctx, part, part.segment_row_count, local.layout);
					aht = ResolveAht(ctx.dsa, part.aht_dp);
				}
				const bool inserted = AggregateHashTableFindOrInsertSegmented(
					aht, ctx.dsa, part.segment_arena_dp,
					state, &writer, &part.segment_row_count, local.layout, in, row_idx,
					hashes[row_idx], &row_store, &row);
				(void) inserted;
				if (decimal_special_input)
					UpdateAggregatesSpecial(local.layout, row, in, row_idx, row_store);
				else
					UpdateAggregates(local.layout, row, in, row_idx, row_store);
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				part.segment_arena_dp, writer.active);
			if (tail == nullptr)
				elog(ERROR, "pg_yaap: local segmented hash aggregate tail missing");
			part.segment_desc_dp = tail->self_dp;
			part.segment_id = tail->segment_id;
			part.segment_generation = tail->generation;
			part.tdc_dp = tail->payload_dp;
			if (const uint64_t sink_target = state->soft_limit / 2u;
				buffer::YaapBufferResidentBytes(state) > sink_target)
			{
				for (uint32_t sp = 0; sp < local.partition_count; ++sp)
				{
					if (buffer::YaapBufferResidentBytes(state) <= sink_target)
						break;
					if (local.local_partitions[sp].segment_backed)
						SpillLocalPartitionPublishedChain(ctx, local.local_partitions[sp], sp,
							false, sink_target);
				}
			}
			continue;
		}
		TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr)
			elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		if (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			const uint32_t req_heap = RequiredHeapBytesForChunkRows(local.layout,
				in, part_rows, probe_count);
			if (pg_atomic_read_u32(&tdc->row_count) > 0 &&
				ProjectedLocalGrowBytes(local.layout, tdc, req_heap, probe_count) > local_flush_budget)
			{
				FlushLocalPartitionToGlobal(ctx, global, local, part_idx, local_flush_budget);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after flush");
			}
		}
		while (PartitionNeedsGrowForChunkBatch(local.layout, tdc, in, part_rows, probe_count))
		{
			GrowLocalTdc(ctx,
				local.layout,
				local.layout_dp,
				part,
				RequiredHeapBytesForChunkRows(local.layout, in, part_rows, probe_count),
				probe_count);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing after grow");
		}
		AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
		for (uint16_t i = 0; i < probe_count; ++i)
		{
			const uint16_t row_idx = part_rows[i];
			probe_inputs[i].row_idx = row_idx;
			probe_inputs[i].hash = hashes[row_idx];
		}

		AggregateHashTableFindOrInsertBatch(aht,
			tdc,
			local.layout,
			in,
			probe_inputs.data(),
			probe_count,
			probe_results.data());
		if (AggregateHashTableShouldResize(aht, tdc))
		{
			ResizeAhtForTdc(ctx,
				part.tdc_dp,
				tdc,
				local.layout,
				&part.aht_dp);
			tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (tdc == nullptr)
				elog(ERROR, "pg_yaap: local hash aggregate partition TDC missing");
		}

		if (local.layout->aggregate_count > 0)
		{
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				update_row_indices[i] = probe_results[i].row_idx;
				update_canonical_rows[i] = probe_results[i].canonical_row_idx;
			}
			const uint32_t distinct = pg_atomic_read_u32(&tdc->row_count);
			if (probe_count > 128 && distinct <= 64u)
			{
				UpdateAggregatesGatherDenseSmall(local.layout,
					tdc->rows,
					tdc->row_width,
					update_canonical_rows.data(),
					in,
					update_row_indices.data(),
					probe_count,
					distinct,
					tdc);
			}
			else
			{
				UpdateAggregatesGather(local.layout,
					tdc->rows,
					tdc->row_width,
					update_canonical_rows.data(),
					in,
					update_row_indices.data(),
					probe_count,
					tdc);
			}
		}
	}

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
		if (local.local_partitions[part_idx].segment_backed)
			SyncSegmentUsed(ctx, local.local_partitions[part_idx],
				ResolveTdc(ctx.dsa, local.local_partitions[part_idx].tdc_dp));
	return SinkResultType::NEED_MORE_INPUT;
}

/* The scheduler assigns one COMBINE task per global partition.  The legacy
 * leader-partial path also uses this helper, under the partition LWLock. */
static void
CombineTdcIntoGlobal(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, const TupleDataCollection *local_tdc,
	uint32_t partition_id = UINT32_MAX)
{
	if (global_part.segment_backed)
	{
		CombineLocalRowsIntoSegmentedGlobal(ctx, global_part, local_tdc,
			global.layout_dp, global.layout, &global, partition_id);
		return;
	}
	const uint32_t count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&local_tdc->row_count));
	if (count == 0)
		return;
	const bool has_strings = LayoutHasStringRef(global.layout);
	constexpr uint32_t kCombineBatch = 64;
	std::array<uint64_t, kCombineBatch> hashes;

	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate partition TDC missing");
	AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
	if (aht == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate partition AHT missing");
	const bool global_initially_empty = (pg_atomic_read_u32(&tdc->row_count) == 0);
	const bool fast_single_key = (global.layout->column_count == 1 &&
		(global.layout->columns[0].kind == TdcColumnKind::INT32 ||
		 global.layout->columns[0].kind == TdcColumnKind::INT64));
	const uint64_t null_key_hash = fast_single_key && global.layout->validity_width > 0
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
		: 0;

	for (uint32_t base = 0; base < count; base += kCombineBatch)
	{
		if (PipelineCancelRequested(ctx))
			return;
		const uint32_t batch = std::min(kCombineBatch, count - base);
		uint64_t req_heap_total = 0;
		if (fast_single_key && !has_strings)
		{
			const TdcColumnDesc &col0 = global.layout->columns[0];
			const bool has_val = (global.layout->validity_width > 0);
			if (col0.kind == TdcColumnKind::INT64)
			{
				for (uint32_t i = 0; i < batch; ++i)
				{
					const uint8_t *row = TupleDataCollectionGetRowConst(local_tdc, base + i);
					if (has_val && TupleDataLayoutColumnIsNull(global.layout, row, 0))
						hashes[i] = null_key_hash;
					else
					{
						int64_t v;
						std::memcpy(&v, row + col0.offset, sizeof(v));
						hashes[i] = HashSingleGroupInt64Value(v);
					}
				}
			}
			else
			{
				for (uint32_t i = 0; i < batch; ++i)
				{
					const uint8_t *row = TupleDataCollectionGetRowConst(local_tdc, base + i);
					if (has_val && TupleDataLayoutColumnIsNull(global.layout, row, 0))
						hashes[i] = null_key_hash;
					else
					{
						int32_t v;
						std::memcpy(&v, row + col0.offset, sizeof(v));
						hashes[i] = HashSingleGroupInt32Value(v);
					}
				}
			}
		}
		else
		{
			for (uint32_t i = 0; i < batch; ++i)
			{
				const uint8_t *row = TupleDataCollectionGetRowConst(local_tdc, base + i);
				hashes[i] = HashGroupRow(global.layout, local_tdc, row);
				if (has_strings)
					req_heap_total += TupleDataCollectionRequiredHeapBytesForRow(global.layout, local_tdc, row);
			}
		}
		const uint32_t req_heap = req_heap_total > UINT32_MAX ? UINT32_MAX
			: static_cast<uint32_t>(req_heap_total);
		while (static_cast<uint64_t>(pg_atomic_read_u32(&tdc->row_count)) + batch > tdc->row_capacity ||
			   !TupleDataCollectionHasSpaceForAppend(tdc, req_heap))
		{
			const uint32_t prev_cap = tdc->row_capacity;
			const uint32_t prev_heap = tdc->heap_capacity;
			GrowTdcForPartition(ctx, global.layout_dp, global.layout, global_part, req_heap, batch);
			tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
			aht = ResolveAht(ctx.dsa, global_part.aht_dp);
			if (tdc == nullptr || aht == nullptr)
				elog(ERROR, "pg_yaap: hash aggregate partition TDC/AHT missing after grow");
			if (tdc->row_capacity == prev_cap && tdc->heap_capacity == prev_heap)
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
							 errmsg("pg_yaap: hash aggregate flat TDC cannot grow further")));
		}
		while (static_cast<uint64_t>(pg_atomic_read_u32(&tdc->row_count) + batch) * 3u >=
			   static_cast<uint64_t>(aht->capacity) * 2u)
		{
			const uint32_t new_capacity = aht->capacity << 1;
			dsa_pointer old_aht_dp = global_part.aht_dp;
			dsa_pointer new_aht_dp = YaapDsaAllocateZero(ctx.dsa, AggregateHashTableAllocSize(new_capacity));
			AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(
				dsa_get_address(ctx.dsa, new_aht_dp));
			AggregateHashTableInit(new_aht, new_capacity, global_part.tdc_dp);
			AggregateHashTableRehash(new_aht, tdc, global.layout);
			global_part.aht_dp = new_aht_dp;
			DestroyAht(ctx, old_aht_dp);
			aht = new_aht;
		}
		AggregateHashTableCombineRowBatchFlat(aht, tdc, global.layout, local_tdc,
			base, batch, hashes.data(), nullptr, global_initially_empty);
	}
}

static void
IncrementDistinctGroupsInGlobal(ExecCtx &ctx,
                                HashAggGlobalSinkState &global,
                                HashAggPartition &group_part,
                                const TupleDataCollection *src_tdc,
                                const uint32_t *new_row_indices,
                                uint32_t new_count,
                                uint16_t distinct_agg_idx)
{
	if (new_count == 0)
		return;
	const bool has_group_strings = LayoutHasStringRef(global.layout);
	uint64_t req_group_heap = 0;
	if (has_group_strings)
	{
		for (uint32_t j = 0; j < new_count; ++j)
		{
			const uint8_t *r = TupleDataCollectionGetRowConst(src_tdc, new_row_indices[j]);
			req_group_heap += TupleDataCollectionRequiredHeapBytesForRow(global.layout, src_tdc, r);
		}
	}
	const uint32_t req_heap = req_group_heap > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(req_group_heap);
	TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
	while (static_cast<uint64_t>(pg_atomic_read_u32(&group_tdc->row_count)) + new_count > group_tdc->row_capacity ||
		   !TupleDataCollectionHasSpaceForAppend(group_tdc, req_heap))
	{
		GrowTdcForPartition(ctx, global.layout_dp, global.layout, group_part, req_heap, new_count);
		group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
	}
	ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, global.layout, &group_part.aht_dp, new_count);
	AggregateHashTable *group_aht = ResolveAht(ctx.dsa, group_part.aht_dp);
	const uint32_t mask = group_aht->capacity_mask;
	const uint16_t agg_off = global.layout->aggregates[distinct_agg_idx].offset;

	constexpr uint32_t kPrefetchBatch = 64;
	std::array<const uint8_t *, kPrefetchBatch> src_rows;
	std::array<uint64_t, kPrefetchBatch> group_hashes;
	for (uint32_t base = 0; base < new_count; base += kPrefetchBatch)
	{
		const uint32_t batch = std::min(kPrefetchBatch, new_count - base);
		for (uint32_t k = 0; k < batch; ++k)
		{
			const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, new_row_indices[base + k]);
			src_rows[k] = src_row;
			const uint64_t gh = HashGroupRow(global.layout, src_tdc, src_row);
			group_hashes[k] = gh;
			__builtin_prefetch(&group_aht->entries[static_cast<uint32_t>(gh) & mask], 1, 3);
		}
		for (uint32_t k = 0; k < batch; ++k)
		{
			const uint8_t *src_row = src_rows[k];
			const uint64_t gh = group_hashes[k];
			const uint16_t salt = AggregateHashTableSalt(gh);
			const uint32_t step = AggregateHashTableProbeStep(gh);
			uint32_t slot = static_cast<uint32_t>(gh) & mask;
			bool done = false;
			for (uint32_t tries = 0; tries < group_aht->capacity; ++tries)
			{
				AggHtEntry &e = group_aht->entries[slot];
				if (e.value == AHT_EMPTY_ENTRY_VALUE)
				{
					uint8_t *new_row = nullptr;
					const uint32_t new_idx = TupleDataCollectionAppendRow(group_tdc, &new_row);
					if (new_idx == TDC_INVALID_ROW_INDEX)
						elog(ERROR, "pg_yaap: global distinct group TDC full");
					CopyTdcGroupColumns(global.layout, src_tdc, src_row, group_tdc, new_row);
					int64_t one = 1;
					std::memcpy(new_row + agg_off, &one, sizeof(one));
					e.value = (static_cast<uint64_t>(salt) << 48) |
						(static_cast<uint64_t>(new_idx) & AHT_ROW_INDEX_MASK);
					done = true;
					break;
				}
				if (static_cast<uint16_t>(e.value >> 48) == salt)
				{
					const uint32_t existing_idx = static_cast<uint32_t>(e.value & AHT_ROW_INDEX_MASK);
					uint8_t *existing_ptr = TupleDataCollectionGetRow(group_tdc, existing_idx);
					if (MatchGroupRow(global.layout, src_tdc, src_row, group_tdc, existing_ptr))
					{
						int64_t cur = 0;
						std::memcpy(&cur, existing_ptr + agg_off, sizeof(cur));
						cur += 1;
						std::memcpy(existing_ptr + agg_off, &cur, sizeof(cur));
						done = true;
						break;
					}
				}
				slot = (slot + step) & mask;
			}
			if (!done)
				elog(ERROR, "pg_yaap: global distinct group AHT full (capacity=%u)", group_aht->capacity);
		}
	}
}

static void
CombineDistinctTdcIntoGlobal(ExecCtx &ctx,
                             HashAggGlobalSinkState &global,
                             uint32_t part_idx,
                             const TupleDataCollection *local_distinct_tdc)
{
	if (local_distinct_tdc == nullptr || global.distinct_partitions == nullptr ||
		global.distinct_layout == nullptr)
		return;
	const uint32_t count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&local_distinct_tdc->row_count));
	if (count == 0)
		return;

	uint16_t distinct_agg_idx = UINT16_MAX;
	(void) GetSingleDistinctCountAgg(global.layout, &distinct_agg_idx);
	const bool keyed = (global.layout->column_count > 0);
	const bool has_strings = LayoutHasStringRef(global.distinct_layout);
	HashAggPartition &distinct_part = global.distinct_partitions[part_idx];
	TupleDataCollection *distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
	AggregateHashTable *distinct_aht = ResolveAht(ctx.dsa, distinct_part.aht_dp);
	if (distinct_tdc == nullptr || distinct_aht == nullptr)
		elog(ERROR, "pg_yaap: global distinct partition missing");

	constexpr uint32_t kCombineBatch = 64;
	std::array<uint64_t, kCombineBatch> hashes;
	std::array<uint8_t, kCombineBatch> inserted_flags;
	std::array<uint32_t, kCombineBatch> new_row_indices;

	for (uint32_t base = 0; base < count; base += kCombineBatch)
	{
		if (PipelineCancelRequested(ctx))
			return;
		const uint32_t batch = std::min(kCombineBatch, count - base);
		uint64_t req_heap_total = 0;
		for (uint32_t i = 0; i < batch; ++i)
		{
			const uint8_t *row = TupleDataCollectionGetRowConst(local_distinct_tdc, base + i);
			hashes[i] = HashGroupRow(global.distinct_layout, local_distinct_tdc, row);
			if (has_strings)
				req_heap_total += TupleDataCollectionRequiredHeapBytesForRow(
					global.distinct_layout, local_distinct_tdc, row);
		}
		const uint32_t req_heap = req_heap_total > UINT32_MAX ? UINT32_MAX
			: static_cast<uint32_t>(req_heap_total);
		while (static_cast<uint64_t>(pg_atomic_read_u32(&distinct_tdc->row_count)) + batch > distinct_tdc->row_capacity ||
			   !TupleDataCollectionHasSpaceForAppend(distinct_tdc, req_heap))
		{
			GrowTdcForPartition(ctx, global.distinct_layout_dp, global.distinct_layout,
				distinct_part, req_heap, batch);
			distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
			distinct_aht = ResolveAht(ctx.dsa, distinct_part.aht_dp);
		}
		while (static_cast<uint64_t>(pg_atomic_read_u32(&distinct_tdc->row_count) + batch) * 3u >=
			   static_cast<uint64_t>(distinct_aht->capacity) * 2u)
		{
			ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc, global.distinct_layout,
				&distinct_part.aht_dp, batch);
			distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
			distinct_aht = ResolveAht(ctx.dsa, distinct_part.aht_dp);
		}
		AggregateHashTableCombineRowBatchFlat(distinct_aht, distinct_tdc, global.distinct_layout,
			local_distinct_tdc, base, batch, hashes.data(),
			keyed ? inserted_flags.data() : nullptr);

		if (keyed)
		{
			uint32_t new_count = 0;
			for (uint32_t i = 0; i < batch; ++i)
				if (inserted_flags[i] != 0)
					new_row_indices[new_count++] = base + i;
			if (new_count > 0)
				IncrementDistinctGroupsInGlobal(ctx, global, global.partitions[part_idx],
					local_distinct_tdc, new_row_indices.data(), new_count, distinct_agg_idx);
		}
	}
}

static void
FlushLocalPartitionToGlobal(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx,
                            uint64_t budget_bytes)
{
	HashAggPartition &local_part = local.local_partitions[part_idx];
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
	AggregateHashTable *aht = ResolveAht(ctx.dsa, local_part.aht_dp);
	if (tdc == nullptr || aht == nullptr)
		return;
	const uint32_t prev_rows = pg_atomic_read_u32(&tdc->row_count);
	if (prev_rows == 0)
		return;

	const bool distinct_local_mode = local.has_distinct_count &&
		local.layout->aggregate_count == 1;
	const TupleDataLayout *local_layout = distinct_local_mode ? local.distinct_layout : local.layout;
	const dsa_pointer local_layout_dp = distinct_local_mode ? global.distinct_layout_dp : global.layout_dp;

	const uint32_t global_idx = part_idx & global.payload->partition_mask;
	HashAggPartition &global_part = global.partitions[global_idx];
	if (ctx.control != nullptr)
	{
		buffer::YaapSpillStore spill(ctx.mcxt);
		char prefix[96];
		const uint64_t seq = ++local.spill_seq;
		std::snprintf(prefix, sizeof(prefix), "pg_yaap_lflush_%u_%u_%llu",
			static_cast<unsigned>(MyProcPid), part_idx,
			static_cast<unsigned long long>(seq));
		spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
		buffer::YaapSpillExtent extent{};
		if (!buffer::YaapSegmentedTdcSpill(tdc, &spill, &extent))
			ereport(ERROR, (errmsg("pg_yaap: hash aggregate local flush spill failed")));
		const dsa_pointer batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
		auto *batch = static_cast<HashAggSpilledBatch *>(dsa_get_address(ctx.dsa, batch_dp));
		batch->extent = extent;
		batch->row_count = prev_rows;
		batch->is_distinct = distinct_local_mode;
		LWLockAcquire(&global_part.mutex, LW_EXCLUSIVE);
		batch->next_dp = global_part.local_spill_head_dp;
		global_part.local_spill_head_dp = batch_dp;
		LWLockRelease(&global_part.mutex);
	}
	else
	{
		LWLockAcquire(&global_part.mutex, LW_EXCLUSIVE);
		PG_TRY();
		{
			if (distinct_local_mode)
				CombineDistinctTdcIntoGlobal(ctx, global, global_idx, tdc);
			else
				CombineTdcIntoGlobal(ctx, global, global_part, tdc, global_idx);
		}
		PG_CATCH();
		{
			LWLockRelease(&global_part.mutex);
			PG_RE_THROW();
		}
		PG_END_TRY();
		LWLockRelease(&global_part.mutex);
	}

	const uint64_t current_bytes =
		TupleDataCollectionAllocSize(tdc->row_capacity, tdc->row_width, tdc->heap_capacity) +
		AggregateHashTableAllocSize(aht->capacity);
	if (current_bytes <= budget_bytes)
	{
		/* Clear previously used row slots because flat TDC aggregate states
		 * (COUNT/SUM/AVG) assume zero-initialized backing on append. */
		std::memset(tdc->rows, 0, static_cast<size_t>(prev_rows) * tdc->row_width);
		pg_atomic_write_u32(&tdc->row_count, 0);
		pg_atomic_write_u32(&tdc->heap_used, 0);
		AggregateHashTableInit(aht, aht->capacity, local_part.tdc_dp);
		return;
	}

	/* An oversized local partition (e.g. a single large string batch) must
	 * release its surplus DSA instead of keeping it pinned across workers. */
	ReleasePartitionBacking(ctx, local_part);
	const uint32_t init_rows = local.initial_partition_rows > 0
		? local.initial_partition_rows : 256u;
	const uint32_t init_heap = TupleDataCollectionDefaultHeapCapacity(local_layout, init_rows);
	local_part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa, init_rows,
		local_layout->row_width, init_heap);
	auto *fresh_tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
	TupleDataCollectionInit(fresh_tdc, init_rows, local_layout->row_width,
		local_layout_dp, init_heap);
	AggregateHashTable *fresh_aht = nullptr;
	AllocAhtForTdc(ctx, local_part.tdc_dp, init_rows, &local_part.aht_dp, &fresh_aht);
}

static void
CombineLocalPartition(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, HashAggPartition &local_part, uint32_t partition_id)
{
	PrepareSegmentForRead(ctx, local_part);
	if (!local_part.segment_backed)
	{
		const auto *tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
		if (tdc != nullptr)
			CombineTdcIntoGlobal(ctx, global, global_part, tdc, partition_id);
		ReleasePartitionBacking(ctx, local_part);
		return;
	}
	MaybeSpillLocalPartition(ctx, local_part, partition_id);
	/* The local index is no longer used once the immutable chain is handed to
	 * combine.  Release it before reserving memory for a reload/global growth. */
	if (DsaPointerIsValid(local_part.aht_dp))
		DestroyAht(ctx, local_part.aht_dp);
	local_part.aht_dp = InvalidDsaPointer;
	while (DsaPointerIsValid(local_part.segment_first_desc_dp))
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, local_part.segment_first_desc_dp));
		if (segment == nullptr)
			elog(ERROR, "pg_yaap: local hash aggregate segment chain missing");
		const dsa_pointer next = segment->chain_next_dp;
		EnsureHashAggGlobalSegmentResident(ctx, local_part.segment_arena_dp, segment,
			global.partitions, global.partition_count,
			partition_id & global.payload->partition_mask, &global);
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		buffer::YaapSharedSegmentReadLease lease;
		if (!buffer::YaapSharedSegmentAcquireRead(ctx.dsa, local_part.segment_arena_dp, handle, &lease))
			elog(ERROR, "pg_yaap: local hash aggregate read lease failed");
		PG_TRY();
		{
			CombineTdcIntoGlobal(ctx, global, global_part,
				static_cast<const TupleDataCollection *>(lease.data), partition_id);
		}
		PG_CATCH();
		{
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local_part.segment_arena_dp, &lease);
			PG_RE_THROW();
		}
		PG_END_TRY();
		buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local_part.segment_arena_dp, &lease);
		if (!buffer::YaapSharedSegmentRetire(ctx.dsa, ResolveBufferState(ctx),
			local_part.segment_arena_dp, handle, true))
			elog(ERROR, "pg_yaap: local hash aggregate consumed segment retire failed");
		local_part.segment_first_desc_dp = next;
	}
	ReleasePartitionBacking(ctx, local_part);
}

static void
CombineOneSpilledBatch(ExecCtx &ctx, HashAggGlobalSinkState &global,
					   HashAggPartition &global_part, uint32_t partition_id,
					   const buffer::YaapSpillExtent &extent, bool batch_distinct)
{
	if (ctx.control == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate combine missing spill control")));
	MemoryContext batch_mcxt = AllocSetContextCreate(ctx.mcxt,
		"HashAggSpilledBatchReload", ALLOCSET_DEFAULT_SIZES);
	PG_TRY();
	{
		buffer::YaapSpillStore spill(batch_mcxt);
		spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_lflush_read");
		TupleDataCollection *reloaded = buffer::YaapSegmentedTdcReload(
			extent, &spill, batch_mcxt,
			batch_distinct ? global.distinct_layout_dp : global.layout_dp);
		spill.DeleteSharedFile(extent.file_name);
		if (reloaded != nullptr)
		{
			if (batch_distinct)
				CombineDistinctTdcIntoGlobal(ctx, global, partition_id, reloaded);
			else
				CombineTdcIntoGlobal(ctx, global, global_part, reloaded, partition_id);
		}
	}
	PG_CATCH();
	{
		MemoryContextDelete(batch_mcxt);
		PG_RE_THROW();
	}
	PG_END_TRY();
	MemoryContextDelete(batch_mcxt);
}

SinkCombineResultType
PhysicalHashAggregate::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(input.global_state);
	const bool is_distinct = GetSingleDistinctCountAgg(global.layout);
	if (is_distinct && global.layout->aggregate_count > 1)
		return SinkCombineResultType::FINISHED;

	if (input.partition_id == UINT32_MAX)
	{
		if (input.local_state == nullptr)
			elog(ERROR, "pg_yaap: hash aggregate combine local state missing");
		auto &local = static_cast<HashAggLocalSinkState &>(*input.local_state);
		for (uint32_t idx = 0; idx < local.partition_count; ++idx)
		{
			if (PipelineCancelRequestedEvery(ctx, idx))
				return SinkCombineResultType::FINISHED;
			const uint32_t global_idx = idx & global.payload->partition_mask;
			auto &part = global.partitions[global_idx];
			/* Allocation, spill I/O and ERROR are legal under LWLock, never
			 * under a spinlock.  This path can overlap worker combines. */
			LWLockAcquire(&part.mutex, LW_EXCLUSIVE);
			PG_TRY();
			{
				if (is_distinct)
				{
					HashAggPartition &lp = local.local_partitions[idx];
					const auto *tdc = ResolveTdc(ctx.dsa, lp.tdc_dp);
					if (tdc != nullptr)
						CombineDistinctTdcIntoGlobal(ctx, global, global_idx, tdc);
					ReleasePartitionBacking(ctx, lp);
				}
				else
					CombineLocalPartition(ctx, global, part, local.local_partitions[idx], idx);
			}
			PG_CATCH();
			{
				LWLockRelease(&part.mutex);
				PG_RE_THROW();
			}
			PG_END_TRY();
			LWLockRelease(&part.mutex);
		}
		return SinkCombineResultType::FINISHED;
	}
	if (input.partition_id >= global.partition_count)
		elog(ERROR, "pg_yaap: hash aggregate combine partition %u out of range", input.partition_id);
	dsa_pointer *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	if (registry == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate local registry missing");
	HashAggPartition &global_part = global.partitions[input.partition_id];
	bool cancelled = false;
	LWLockAcquire(&global_part.mutex, LW_EXCLUSIVE);
	PG_TRY();
	{
		/* Pre-size the global partition AHT once using the known total incoming
		 * local rows so high-cardinality combine avoids repeated rehash waves. */
		if (is_distinct && global.distinct_partitions != nullptr &&
			global.distinct_layout != nullptr)
		{
			uint64_t total_incoming_rows = 0;
			uint64_t total_incoming_heap = 0;
			for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
			{
				if (!DsaPointerIsValid(registry[slot]))
					continue;
				auto *parts = static_cast<HashAggPartition *>(dsa_get_address(ctx.dsa, registry[slot]));
				const HashAggPartition &lp = parts[input.partition_id];
				if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
				{
					total_incoming_rows += pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&ltdc->row_count));
					total_incoming_heap += pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&ltdc->heap_used));
				}
			}
			if (total_incoming_rows > 0)
			{
				EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
				HashAggPartition &distinct_part = global.distinct_partitions[input.partition_id];
				TupleDataCollection *distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
				const uint32_t incoming_rows_u32 = static_cast<uint32_t>(
					std::min<uint64_t>(total_incoming_rows, UINT32_MAX / 2u));
				const uint32_t incoming_heap_u32 = static_cast<uint32_t>(
					std::min<uint64_t>(total_incoming_heap, 128ULL * 1024ULL * 1024ULL));
				if (distinct_tdc != nullptr &&
					(static_cast<uint64_t>(pg_atomic_read_u32(&distinct_tdc->row_count)) + incoming_rows_u32 > distinct_tdc->row_capacity ||
					 !TupleDataCollectionHasSpaceForAppend(distinct_tdc, incoming_heap_u32)))
				{
					GrowTdcForPartition(ctx, global.distinct_layout_dp, global.distinct_layout,
						distinct_part, incoming_heap_u32, incoming_rows_u32);
					distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
				}
				if (distinct_tdc != nullptr)
					ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
						global.distinct_layout, &distinct_part.aht_dp, incoming_rows_u32);
				if (global.layout->column_count > 0)
				{
					TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
					if (group_tdc != nullptr)
					{
						const uint32_t est_new_groups = std::min<uint32_t>(incoming_rows_u32, 1u << 20);
						ResizeAhtForTdc(ctx, global_part.tdc_dp, group_tdc,
							global.layout, &global_part.aht_dp, est_new_groups);
					}
				}
			}
		}
		else if (!is_distinct)
		{
			uint64_t total_incoming_rows = 0;
			for (dsa_pointer bdp = global_part.local_spill_head_dp; DsaPointerIsValid(bdp);)
			{
				const auto *batch = static_cast<const HashAggSpilledBatch *>(
					dsa_get_address(ctx.dsa, bdp));
				if (batch == nullptr)
					break;
				total_incoming_rows += batch->row_count;
				bdp = batch->next_dp;
			}
			for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
			{
				if (!DsaPointerIsValid(registry[slot]))
					continue;
				auto *parts = static_cast<HashAggPartition *>(dsa_get_address(ctx.dsa, registry[slot]));
				const HashAggPartition &lp = parts[input.partition_id];
				if (lp.segment_backed)
					total_incoming_rows += lp.segment_row_count;
				else if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
					total_incoming_rows += pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&ltdc->row_count));
			}
			if (total_incoming_rows > 0 && global_part.segment_backed)
			{
				EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
				AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
				const uint32_t desired_cap = ChooseCombineAhtCapacity(
					ctx, global_part.segment_row_count + total_incoming_rows,
					EffectiveWorkerCount(ctx));
				if (aht != nullptr && desired_cap > aht->capacity)
					GrowSegmentedAhtToCapacity(ctx, global_part, global_part.segment_row_count,
						global.layout, desired_cap);
			}
		}
		while (DsaPointerIsValid(global_part.local_spill_head_dp))
		{
			if (PipelineCancelRequested(ctx))
			{
				cancelled = true;
				break;
			}
			const dsa_pointer batch_dp = global_part.local_spill_head_dp;
			auto *batch = static_cast<HashAggSpilledBatch *>(dsa_get_address(ctx.dsa, batch_dp));
			if (batch == nullptr)
			{
				global_part.local_spill_head_dp = InvalidDsaPointer;
				break;
			}
			const buffer::YaapSpillExtent extent = batch->extent;
			const bool batch_distinct = batch->is_distinct;
			global_part.local_spill_head_dp = batch->next_dp;
			dsa_free(ctx.dsa, batch_dp);

			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
			CombineOneSpilledBatch(ctx, global, global_part, input.partition_id,
				extent, batch_distinct);
		}
		for (uint32_t slot = 0; !cancelled && slot < global.payload->local_state_slot_count; ++slot)
		{
			if (PipelineCancelRequestedEvery(ctx, slot))
			{
				cancelled = true;
				break;
			}
			if (!DsaPointerIsValid(registry[slot]))
				continue;
			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
			auto *parts = static_cast<HashAggPartition *>(dsa_get_address(ctx.dsa, registry[slot]));
			if (is_distinct)
			{
				HashAggPartition &lp = parts[input.partition_id];
				const auto *tdc = ResolveTdc(ctx.dsa, lp.tdc_dp);
				if (tdc != nullptr)
					CombineDistinctTdcIntoGlobal(ctx, global, input.partition_id, tdc);
				ReleasePartitionBacking(ctx, lp);
			}
			else
				CombineLocalPartition(ctx, global, global_part, parts[input.partition_id], input.partition_id);
		}

		if (!cancelled && !is_distinct)
		{
			SealPublishHashAggGlobalTail(ctx, global_part);
			if (DsaPointerIsValid(global_part.aht_dp))
			{
				DestroyAht(ctx, global_part.aht_dp);
				global_part.aht_dp = InvalidDsaPointer;
			}
			global_part.combine_done = true;
			const uint64_t target = HashAggCombineResidentTarget(ResolveBufferState(ctx));
			if (global_part.segment_backed)
				SpillHashAggGlobalPartition(ctx, global_part, input.partition_id, target);
			else
				SpillHashAggFlatPartition(ctx, global_part, input.partition_id, false, target);
			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
		}
		else if (!cancelled && is_distinct && global.layout->column_count > 0)
		{
			if (global.distinct_partitions != nullptr)
				ReleasePartitionBacking(ctx, global.distinct_partitions[input.partition_id]);
			if (DsaPointerIsValid(global_part.aht_dp))
			{
				DestroyAht(ctx, global_part.aht_dp);
				global_part.aht_dp = InvalidDsaPointer;
			}
			global_part.combine_done = true;
			const uint64_t target = HashAggCombineResidentTarget(ResolveBufferState(ctx));
			SpillHashAggFlatPartition(ctx, global_part, input.partition_id, false, target);
			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
		}
	}
	PG_CATCH();
	{
		LWLockRelease(&global_part.mutex);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global_part.mutex);
	if (cancelled)
		return SinkCombineResultType::FINISHED;

	const uint32_t completed = pg_atomic_add_fetch_u32(
		&global.payload->combine_partitions_done, 1);
	if (completed == global.partition_count)
	{
		if (DsaPointerIsValid(global.payload->publication_dp))
		{
			auto *buffer_state = ResolveBufferState(ctx);
			if (buffer_state != nullptr)
				buffer::YaapSegmentPublicationDirectoryDestroy(ctx.dsa, buffer_state,
					global.payload->publication_dp);
			global.payload->publication_dp = InvalidDsaPointer;
		}
		ReleaseLocalPartitionArrays(ctx, global.payload);
	}

	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
PhysicalHashAggregate::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(gstate);
	uint16_t distinct_agg_idx = UINT16_MAX;
	if (global.distinct_agg_count == 1 &&
		GetSingleDistinctCountAgg(global.layout, &distinct_agg_idx) &&
		global.layout->aggregate_count == 1 &&
		global.layout->column_count == 0 &&
		global.distinct_partitions != nullptr)
	{
		int64_t total_distinct = 0;
		for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
		{
			const TupleDataCollection *dtdc = ResolveTdc(ctx.dsa,
				global.distinct_partitions[part_idx].tdc_dp);
			if (dtdc != nullptr)
				total_distinct += pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&dtdc->row_count));
		}
		TupleDataCollection *out_tdc = ResolveTdc(global.dsa, global.partitions[0].tdc_dp);
		if (out_tdc != nullptr)
		{
			uint8_t *row_ptr = nullptr;
			if (pg_atomic_read_u32(&out_tdc->row_count) == 0)
			{
				const uint32_t row_idx = TupleDataCollectionAppendRow(out_tdc, &row_ptr);
				if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
					elog(ERROR, "pg_yaap: distinct aggregate output row allocation failed");
			}
			else
				row_ptr = TupleDataCollectionGetRow(out_tdc, 0);
			std::memcpy(row_ptr + global.layout->aggregates[distinct_agg_idx].offset,
				&total_distinct, sizeof(total_distinct));
		}
	}
	if (global.layout != nullptr &&
		global.layout->column_count == 0 &&
		global.layout->aggregate_count > 0 &&
		global.partition_count > 0 &&
		!global.partitions[0].segment_backed)
	{
		uint64_t total_rows = 0;
		for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
		{
			const HashAggPartition &part = global.partitions[part_idx];
			if (part.segment_backed)
				total_rows += part.segment_row_count;
			else
			{
				const TupleDataCollection *ptdc = ResolveTdc(global.dsa, part.tdc_dp);
				if (ptdc != nullptr)
					total_rows += pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&ptdc->row_count));
			}
		}
		TupleDataCollection *out_tdc = ResolveTdc(global.dsa, global.partitions[0].tdc_dp);
		if (total_rows == 0 && out_tdc != nullptr)
		{
			uint8_t *row_ptr = nullptr;
			const uint32_t row_idx = TupleDataCollectionAppendRow(out_tdc, &row_ptr);
			if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
				elog(ERROR, "pg_yaap: ungrouped aggregate empty-input row allocation failed");
			std::memset(row_ptr, 0, global.layout->row_width);
			InitAggregateRowStates(global.layout, row_ptr);
		}
	}
	if (global.distinct_agg_count > 0 && global.layout->aggregate_count > 1)
	{
		for (uint16_t d = 0; d < global.distinct_agg_count; ++d)
		{
			if (global.distinct_partitions_list[d] == nullptr)
				continue;
			for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
				ReleasePartitionBacking(ctx, global.distinct_partitions_list[d][part_idx]);
		}
	}
	for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
	{
		if (PipelineCancelRequestedEvery(ctx, part_idx))
			return SinkFinalizeType::READY;
		HashAggPartition &part = global.partitions[part_idx];
		if (part.segment_backed)
		{
			for (dsa_pointer desc_dp = part.segment_first_desc_dp;
				 DsaPointerIsValid(desc_dp);)
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(global.dsa, desc_dp));
				if (segment == nullptr)
					elog(ERROR, "pg_yaap: hash aggregate global segment missing during finalize");
				if (pg_atomic_read_u32(&segment->state) ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
				{
					/* Combine has already sealed this image.  Source uses the
					 * shared payload's finalized flag after lazy reload. */
					desc_dp = segment->chain_next_dp;
					continue;
				}
				if (!DsaPointerIsValid(segment->payload_dp))
					elog(ERROR, "pg_yaap: hash aggregate global segment payload missing during finalize");
				auto *segment_tdc = static_cast<TupleDataCollection *>(
					dsa_get_address(global.dsa, segment->payload_dp));
				if (pg_atomic_read_u32(&segment->state) ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
				{
					const uint32_t row_count = pg_atomic_read_u32(&segment_tdc->row_count);
					const uint32_t heap_used = pg_atomic_read_u32(&segment_tdc->heap_used);
					const uint64_t used = offsetof(TupleDataCollection, rows) +
						static_cast<uint64_t>(heap_used > 0 ? segment_tdc->row_capacity : row_count) *
						segment_tdc->row_width + heap_used;
					buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
					buffer::YaapSharedSegmentSeal(segment);
					buffer::YaapSharedSegmentPublish(segment);
				}
				segment_tdc->finalized = true;
				desc_dp = segment->chain_next_dp;
			}
			continue;
		}
		TupleDataCollection *tdc = ResolveTdc(global.dsa, part.tdc_dp);
		if (tdc != nullptr)
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: HashAgg.Finalize part=%u rows=%u",
					 part_idx,
					 pg_atomic_read_u32(&tdc->row_count));
			tdc->finalized = true;
		}
	}
	/* Once combine has sealed all global segments, pressure can evict them as
	 * direct page images.  The row-reference directory and logical segment
	 * handles remain unchanged; source reloads the same segment on demand. */
	if (auto *buffer_state = ResolveBufferState(ctx);
		buffer_state != nullptr)
	{
		if (ctx.control != nullptr)
		{
			if (DsaPointerIsValid(ctx.control->shared_segment_arena_root))
				buffer::YaapSharedSegmentArenaReleaseFreePayloads(global.dsa, buffer_state,
					ctx.control->shared_segment_arena_root);
			if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
				buffer::YaapSharedSegmentArenaReleaseFreePayloads(global.dsa, buffer_state,
					ctx.control->large_shared_segment_arena_root);
		}
		if (buffer::YaapBufferResidentBytes(buffer_state) > HashAggCombineResidentTarget(buffer_state))
		{
			const uint64_t finalize_target = 0;
			if (ctx.control == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: hash aggregate global spill control missing")));
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_hashagg_global");
			for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
			{
				if (buffer::YaapBufferResidentBytes(buffer_state) <= finalize_target)
					break;
				HashAggPartition &part = global.partitions[part_idx];
				if (!part.segment_backed)
					continue;
				for (dsa_pointer desc_dp = part.segment_first_desc_dp;
					 DsaPointerIsValid(desc_dp);)
				{
					if (buffer::YaapBufferResidentBytes(buffer_state) <= finalize_target)
						break;
					auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(global.dsa, desc_dp));
					if (segment == nullptr)
						ereport(ERROR, (errmsg("pg_yaap: hash aggregate global spill segment missing")));
					const dsa_pointer next_dp = segment->chain_next_dp;
					if (pg_atomic_read_u32(&segment->state) ==
						static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
					{
						const buffer::YaapSegmentHandle handle{segment->arena_id,
							segment->segment_id, segment->generation};
						buffer::YaapSpillExtent extent{};
						const dsa_pointer old_payload_dp = segment->payload_dp;
						if (!buffer::YaapSharedSegmentSpill(global.dsa, buffer_state, handle,
							part.segment_arena_dp, &spill, &extent))
							ereport(ERROR, (errmsg("pg_yaap: hash aggregate global segment spill failed")));
						if (part.tdc_dp == old_payload_dp)
							part.tdc_dp = InvalidDsaPointer;
					}
					desc_dp = next_dp;
				}
			}
		}
	}
	global.payload->finalized = true;
	global.finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
PhysicalHashAggregate::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<HashAggGlobalSourceState>();
	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_) ? shared_payload_dp_ :
		LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;
	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		elog(ERROR, "pg_yaap: hash aggregate source payload not initialized");
	const dsa_pointer source_layout_dp = DsaPointerIsValid(layout_dp_)
		? layout_dp_ : LayoutDpFromDescriptor();
	state->layout = ResolveLayout(ctx.dsa, source_layout_dp);
	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate source layout missing");
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSourceState>
PhysicalHashAggregate::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<HashAggLocalSourceState>();
}

SourceResultType
PhysicalHashAggregate::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<HashAggGlobalSourceState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSourceState &>(input.local_state);
	out.reset();
	ResetAggregateOutputDecimalSpecial(global.layout, out);

	/* global.finalized is a stale snapshot from GetGlobalSourceState() time;
	 * only the DSA-resident wrapper flag is authoritative across runtimes. */
	if (!global.payload->finalized)
		return SourceResultType::FINISHED;

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		if (PipelineCancelRequestedEvery(ctx, local.source_cursor))
			break;
		if (local.source_partition == UINT32_MAX)
		{
			const uint32_t claimed = pg_atomic_fetch_add_u32(
				&global.payload->source_partition_next, 1);
			if (claimed >= global.partition_count)
				break;
			local.source_partition = claimed;
			local.source_cursor = 0;
			local.source_segment_desc_dp = InvalidDsaPointer;
		}
		HashAggPartition &part = global.partitions[local.source_partition];
		if (part.segment_backed)
		{
			if (!DsaPointerIsValid(local.source_segment_desc_dp))
				local.source_segment_desc_dp = part.segment_first_desc_dp;
			while (DsaPointerIsValid(local.source_segment_desc_dp))
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, local.source_segment_desc_dp));
				if (segment == nullptr)
					elog(ERROR, "pg_yaap: hash aggregate source segment missing");
				EnsureHashAggGlobalSegmentResident(ctx, part.segment_arena_dp, segment,
					global.partitions, global.partition_count, local.source_partition, nullptr);
				auto *segment_tdc = static_cast<TupleDataCollection *>(
					dsa_get_address(ctx.dsa, segment->payload_dp));
				const uint32_t segment_rows = pg_atomic_read_u32(&segment_tdc->row_count);
				buffer::YaapSharedSegmentReadLease lease;
				const buffer::YaapSegmentHandle handle{segment->arena_id,
					segment->segment_id, segment->generation};
				if (!buffer::YaapSharedSegmentAcquireRead(ctx.dsa, part.segment_arena_dp,
					handle, &lease))
					ereport(ERROR, (errmsg("pg_yaap: hash aggregate source segment read lease failed")));
				/* A single lease covers the output window.  Gather copies string
				 * bytes into the output chunk, so the consumed page can retire. */
				PG_TRY();
				{
					if (CanBatchGatherDenseOutput(global.layout))
					{
						const uint32_t avail = segment_rows - local.source_cursor;
						const uint16_t space = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
						const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(avail, space));
						GatherDenseAggregateOutputBatch(global.layout, segment_tdc,
							local.source_cursor, take, out, out.count);
						local.source_cursor += take;
						out.count = static_cast<uint16_t>(out.count + take);
					}
					else
					{
						while (local.source_cursor < segment_rows && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
						{
							const uint8_t *row = TupleDataCollectionGetRowConst(segment_tdc,
								local.source_cursor++);
							GatherDenseAggregateOutput(global.layout, segment_tdc, row, out, out.count++);
						}
					}
				}
				PG_CATCH();
				{
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
					PG_RE_THROW();
				}
				PG_END_TRY();
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
				if (local.source_cursor >= segment_rows)
				{
					const dsa_pointer next = segment->chain_next_dp;
					if (!buffer::YaapSharedSegmentRetire(ctx.dsa, ResolveBufferState(ctx),
						part.segment_arena_dp, handle, true))
						ereport(ERROR, (errmsg("pg_yaap: hash aggregate source consumed segment retire failed")));
					part.segment_first_desc_dp = next;
					local.source_segment_desc_dp = next;
					local.source_cursor = 0;
				}
				if (out.count == PIPELINE_DEFAULT_CHUNK_SIZE)
					break;
			}

			if (!DsaPointerIsValid(local.source_segment_desc_dp))
			{
				RetireHashAggGlobalPartition(ctx, part);
				local.source_partition = UINT32_MAX;
				local.source_cursor = 0;
				continue;
			}
			continue;
		}
		TupleDataCollection *tdc = local.reloaded_tdc != nullptr
			? local.reloaded_tdc : ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr && DsaPointerIsValid(part.flat_spill_extent_dp) && ctx.control != nullptr)
		{
			auto *extent = static_cast<buffer::YaapSpillExtent *>(
				dsa_get_address(ctx.dsa, part.flat_spill_extent_dp));
			if (extent != nullptr)
			{
				if (local.reload_mcxt != nullptr)
				{
					MemoryContextDelete(local.reload_mcxt);
					local.reload_mcxt = nullptr;
					local.reloaded_tdc = nullptr;
				}
				local.reload_mcxt = AllocSetContextCreate(ctx.mcxt,
					"HashAggFlatSourceReload", ALLOCSET_DEFAULT_SIZES);
				buffer::YaapSpillStore spill(local.reload_mcxt);
				spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_flatagg_read");
				local.reloaded_tdc = buffer::YaapSegmentedTdcReload(
					*extent, &spill, local.reload_mcxt,
					DsaPointerIsValid(layout_dp_) ? layout_dp_ : LayoutDpFromDescriptor());
				spill.DeleteSharedFile(extent->file_name);
				if (local.reloaded_tdc != nullptr)
					local.reloaded_tdc->finalized = true;
				tdc = local.reloaded_tdc;
			}
			dsa_free(ctx.dsa, part.flat_spill_extent_dp);
			part.flat_spill_extent_dp = InvalidDsaPointer;
		}
		if (tdc == nullptr || !tdc->finalized)
			return SourceResultType::FINISHED;

		const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
		if (local.source_cursor < row_count && CanBatchGatherDenseOutput(global.layout))
		{
			const uint32_t avail = row_count - local.source_cursor;
			const uint16_t space = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
			const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(avail, space));
			GatherDenseAggregateOutputBatch(global.layout, tdc,
				local.source_cursor, take, out, out.count);
			local.source_cursor += take;
			out.count = static_cast<uint16_t>(out.count + take);
		}
		else
		{
			while (local.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				const uint8_t *row = TupleDataCollectionGetRowConst(tdc, local.source_cursor++);
				GatherDenseAggregateOutput(global.layout, tdc, row, out, out.count++);
			}
		}
		if (local.source_cursor >= row_count)
		{
			if (local.reload_mcxt != nullptr)
			{
				MemoryContextDelete(local.reload_mcxt);
				local.reload_mcxt = nullptr;
				local.reloaded_tdc = nullptr;
			}
			CleanupPartitionSpillState(ctx, part);
			if (DsaPointerIsValid(part.aht_dp))
			{
				DestroyAht(ctx, part.aht_dp);
				part.aht_dp = InvalidDsaPointer;
			}
			if (DsaPointerIsValid(part.tdc_dp))
			{
				dsa_free(ctx.dsa, part.tdc_dp);
				part.tdc_dp = InvalidDsaPointer;
			}
			local.source_partition = UINT32_MAX;
			local.source_cursor = 0;
			local.source_segment_desc_dp = InvalidDsaPointer;
		}
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

std::unique_ptr<OperatorState>
PhysicalHashAggregate::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<HashAggOperatorState>();
}

OperatorResultType
PhysicalHashAggregate::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<HashAggOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (in.is_encoded())
		in.flatten();
	out = in;
	op_state.current_input_drained = out.count > 0;
	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT
	                      : OperatorResultType::NEED_MORE_INPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
