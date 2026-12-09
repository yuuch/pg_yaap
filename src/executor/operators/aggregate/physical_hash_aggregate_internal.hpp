#pragma once

#include "common/dsa_allocation.hpp"
#include "operators/aggregate/physical_hash_aggregate.hpp"
#include "operators/aggregate/physical_perfect_hash_aggregate.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/varlena.h"
}

#include "postgres/compat/pg_yaap_guc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "postgres/types/pg_edge_codec.hpp"
#include "vector/pg_data_chunk.hpp"
#include "common/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "common/pipeline_types.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"


namespace pg_yaap {
namespace pipeline {
namespace hash_agg_detail {

inline constexpr int64_t kDenseAggAvgScaleFactor = 1000000000000LL;
inline constexpr uint32_t kMaxSegmentBackedRows = 32768;
inline constexpr uint32_t kInitialGlobalPartitionRows = 16384;
inline constexpr uint32_t kMinLocalSegmentBackedRows = 32768;

inline bool
IsDistinctAggregate(const TdcAggregateDesc &agg) noexcept
{
	return agg.kind == TdcAggKind::COUNT_DISTINCT_NONNULL ||
		   (agg.agg_flags & kTdcAggFlagDistinct) != 0;
}

inline bool
HasAnyDistinctAgg(const TupleDataLayout *layout) noexcept
{
	if (layout == nullptr)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (IsDistinctAggregate(aggs[a]))
			return true;
	}
	return false;
}

inline bool
CollectDistinctAggs(const TupleDataLayout *layout, PgVector<uint16_t> &out_indices)
{
	out_indices.clear();
	if (layout == nullptr)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		if (IsDistinctAggregate(aggs[agg_idx]))
			out_indices.push_back(agg_idx);
	}
	return !out_indices.empty();
}

inline bool
IsSingleCountDistinctFastPath(const TupleDataLayout *layout, uint16_t *out_idx = nullptr) noexcept
{
	if (layout == nullptr || layout->aggregate_count != 1)
		return false;
	const TdcAggregateDesc &agg = layout->aggregates()[0];
	if (agg.kind != TdcAggKind::COUNT_DISTINCT_NONNULL ||
		agg.filter_col_idx != UINT16_MAX ||
		agg.distinct_col_count > 1 ||
		(agg.agg_flags & kTdcAggFlagDistinctKeepNulls) != 0)
		return false;
	if (out_idx != nullptr)
		*out_idx = 0;
	return true;
}

inline const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	if (!DsaPointerIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp));
}

inline AggregateHashTable *
ResolveAht(dsa_area *dsa, dsa_pointer aht_dp)
{
	if (!DsaPointerIsValid(aht_dp))
		return nullptr;
	return static_cast<AggregateHashTable *>(dsa_get_address(dsa, aht_dp));
}

inline void
DestroyAht(ExecCtx &ctx, dsa_pointer aht_dp)
{
	if (!DsaPointerIsValid(aht_dp))
		return;
	auto *aht = ResolveAht(ctx.dsa, aht_dp);
	if (aht != nullptr && DsaPointerIsValid(aht->row_refs_dp))
		buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, aht->row_refs_dp);
	dsa_free(ctx.dsa, aht_dp);
}

inline HashAggSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (!DsaPointerIsValid(payload_dp))
		return nullptr;
	return static_cast<HashAggSharedPayload *>(dsa_get_address(dsa, payload_dp));
}

inline HashAggPartition *
ResolvePartitions(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->partitions_dp))
		return nullptr;
	return static_cast<HashAggPartition *>(dsa_get_address(dsa, payload->partitions_dp));
}

inline uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap_parallel_max_workers));
}

inline dsa_pointer *
ResolveLocalRegistry(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_partitions_registry_dp))
		return nullptr;
	return static_cast<dsa_pointer *>(dsa_get_address(dsa, payload->local_partitions_registry_dp));
}

inline TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

inline buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

inline bool
LayoutHasStringRef(const TupleDataLayout *layout)
{
	return TdcLayoutHasAnyString(layout);
}

inline uint32_t
PartitionRowCapacity(uint32_t max_groups, uint32_t partition_count)
{
	const uint32_t n = partition_count < 1 ? 1u : partition_count;
	uint32_t per = (max_groups + n - 1u) / n;
	if (per < 16u)
		per = 16u;
	return per;
}


void CopyTdcGroupColumns(const TupleDataLayout *layout,
    const TupleDataCollection *src_tdc,
    const uint8_t *src_row,
    TupleDataCollection *dst_tdc,
    uint8_t *dst_row);
void CopyTdcRow(const TupleDataLayout *layout,
    const TupleDataCollection *src_tdc,
    const uint8_t *src_row,
    TupleDataCollection *dst_tdc,
    uint8_t *dst_row);
uint32_t InitialPartitionRows(const ExecCtx &ctx, const TupleDataLayout *layout,
    uint32_t estimated_groups, uint32_t partition_count, uint32_t workers);
bool CanUseSegmentBackedLocalTdc(const TupleDataLayout *layout, uint32_t partition_count);
bool SegmentBackingFits(const ExecCtx &ctx, const TupleDataLayout *layout,
    uint32_t row_capacity);
bool TryInitSegmentBackedTdc(ExecCtx &ctx, HashAggPartition &part,
    dsa_pointer layout_dp, const TupleDataLayout *layout,
    uint32_t partition_count, uint32_t row_capacity,
    bool allow_wide_worker_strings = false,
    bool prefer_large_arena = false);
void SyncSegmentUsed(ExecCtx &ctx, HashAggPartition &part, const TupleDataCollection *tdc);
void CleanupPartitionSpillState(ExecCtx &ctx, HashAggPartition &part);
void ReleasePartitionBacking(ExecCtx &ctx, HashAggPartition &part);
void SpillLocalPartitionPublishedChain(ExecCtx &ctx, HashAggPartition &part,
    uint32_t partition_id, bool include_tail, uint64_t target_resident,
    const buffer::YaapSharedSegmentDesc *exclude_seg = nullptr);
void GrowSegmentedLocalAht(ExecCtx &ctx, HashAggPartition &part,
    uint32_t row_count, const TupleDataLayout *layout);
void EnsureHashAggGlobalSegmentResident(ExecCtx &ctx,
    dsa_pointer arena_dp,
    buffer::YaapSharedSegmentDesc *segment,
    HashAggPartition *partitions = nullptr,
    uint32_t partition_count = 0,
    uint32_t current_part_id = UINT32_MAX,
    HashAggGlobalSinkState *global = nullptr);
void RetireHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part);
void AllocAhtForTdc(ExecCtx &ctx, dsa_pointer tdc_dp, uint32_t max_groups,
    dsa_pointer *out_aht_dp, AggregateHashTable **out_aht);
void ResizeAhtForTdc(ExecCtx &ctx,
    dsa_pointer tdc_dp,
    TupleDataCollection *tdc,
    const TupleDataLayout *layout,
    dsa_pointer *aht_dp,
    uint32_t extra_rows = 0);
void GrowTdcForPartition(ExecCtx &ctx,
    dsa_pointer layout_dp,
    const TupleDataLayout *layout,
    HashAggPartition &part,
    uint32_t required_heap_bytes,
    uint32_t incoming_rows = 1u);
uint64_t LocalPartitionFlushBudgetBytes(const ExecCtx &ctx, uint32_t partition_count);
uint64_t ProjectedLocalGrowBytes(const TupleDataLayout *layout,
    const TupleDataCollection *old_tdc, uint32_t required_heap_bytes,
    uint32_t incoming_rows, bool with_aht = true);
void GrowLocalTdc(ExecCtx &ctx, const TupleDataLayout *layout,
    dsa_pointer layout_dp, HashAggPartition &part,
    uint32_t required_heap_bytes, uint32_t incoming_rows = 1u);
inline constexpr uint32_t kHashAggBypassSlabBytes = 4u * 1024u * 1024u;
inline constexpr uint32_t kHashAggBypassBlockBytes = 65520u;

inline dsa_pointer *
ResolveLocalBypassSlabs(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_bypass_slabs_dp))
		return nullptr;
	return static_cast<dsa_pointer *>(dsa_get_address(dsa, payload->local_bypass_slabs_dp));
}

void FlushLocalPartitionToGlobal(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t part_idx,
    uint64_t budget_bytes);
void FlushBypassPartitionToSpill(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t part_idx);
void ReleaseWorkerBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload, uint32_t slot);
void ReleaseLocalBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload);

}  /* namespace hash_agg_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
