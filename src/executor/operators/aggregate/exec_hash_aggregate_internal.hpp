#pragma once

#include "common/exec_host_runtime.hpp"

#include "common/dsa_allocation.hpp"
#include "operators/aggregate/exec_hash_aggregate.hpp"
#include "operators/aggregate/exec_perfect_hash_aggregate.hpp"

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/exec_host_ops.hpp"
#include "vector/pipeline_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "common/pipeline_types.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_segment_row_refs.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {
namespace hash_agg_detail {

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
ResolveLayout(YaapShmemArea *dsa, YaapShmemPtr layout_dp)
{
	if (!ShmemPtrIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(YaapShmemGetAddress(dsa, layout_dp));
}

inline AggregateHashTable *
ResolveAht(YaapShmemArea *dsa, YaapShmemPtr aht_dp)
{
	if (!ShmemPtrIsValid(aht_dp))
		return nullptr;
	return static_cast<AggregateHashTable *>(YaapShmemGetAddress(dsa, aht_dp));
}

inline constexpr uint32_t kAhtFlagBudgetCharged = 1u;

inline void
AllocateChargedAht(ExecCtx &ctx,
                   uint32_t capacity,
                   YaapShmemPtr tdc_dp,
                   const char *what,
                   YaapShmemPtr *out_aht_dp,
                   AggregateHashTable **out_aht)
{
	const size_t raw_bytes = AggregateHashTableAllocSize(capacity);
	const uint64_t charged_bytes = YaapDsaSafeAllocBytes(raw_bytes);
	RuntimeAcquireExternalBytes(ctx, charged_bytes, what);
	YaapShmemPtr dp = kInvalidShmemPtr;
	try
	{
		dp = YaapDsaAllocateZero(ctx.dsa, raw_bytes);
	}
	catch (...)
	{
		RuntimeReleaseExternalBytes(ctx, charged_bytes);
		throw;
	}
	auto *aht = static_cast<AggregateHashTable *>(YaapShmemGetAddress(ctx.dsa, dp));
	AggregateHashTableInit(aht, capacity, tdc_dp);
	aht->_pad |= kAhtFlagBudgetCharged;
	*out_aht_dp = dp;
	*out_aht = aht;
}

inline void
DestroyAht(ExecCtx &ctx, YaapShmemPtr aht_dp)
{
	if (!ShmemPtrIsValid(aht_dp))
		return;
	auto *aht = ResolveAht(ctx.dsa, aht_dp);
	uint64_t release_bytes = 0;
	if (aht != nullptr)
	{
		if ((aht->_pad & kAhtFlagBudgetCharged) != 0)
			release_bytes = YaapDsaSafeAllocBytes(AggregateHashTableAllocSize(aht->capacity));
		if (ShmemPtrIsValid(aht->row_refs_dp))
			buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, aht->row_refs_dp);
	}
	YaapShmemFree(ctx.dsa, aht_dp);
	if (release_bytes > 0)
		RuntimeReleaseExternalBytes(ctx, release_bytes);
}

inline HashAggSharedPayload *
ResolvePayload(YaapShmemArea *dsa, YaapShmemPtr payload_dp)
{
	if (!ShmemPtrIsValid(payload_dp))
		return nullptr;
	return static_cast<HashAggSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
}

inline HashAggPartition *
ResolvePartitions(YaapShmemArea *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->partitions_dp))
		return nullptr;
	return static_cast<HashAggPartition *>(YaapShmemGetAddress(dsa, payload->partitions_dp));
}

inline uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap::GetExecRuntimeConfig().parallel_max_workers));
}

inline YaapShmemPtr *
ResolveLocalRegistry(YaapShmemArea *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_partitions_registry_dp))
		return nullptr;
	return static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, payload->local_partitions_registry_dp));
}

inline TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	if (!ShmemPtrIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp));
}

inline buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !ShmemPtrIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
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
    YaapShmemPtr layout_dp, const TupleDataLayout *layout,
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
bool AcquireHashAggSegmentReadOrReload(ExecCtx &ctx,
    YaapShmemPtr arena_dp,
    buffer::YaapSharedSegmentDesc *segment,
    const buffer::YaapSegmentHandle &handle,
    buffer::YaapSharedSegmentReadLease *lease,
    const char *err_ctx,
    HashAggPartition *partitions = nullptr,
    uint32_t partition_count = 0,
    uint32_t current_part_id = UINT32_MAX,
    HashAggGlobalSinkState *global = nullptr);
void RetireHashAggSegmentWithRetry(ExecCtx &ctx,
    buffer::YaapBufferSharedState *buffer_state,
    YaapShmemPtr arena_dp,
    buffer::YaapSharedSegmentDesc *segment,
    const buffer::YaapSegmentHandle &handle,
    bool discard_resident,
    const char *err_ctx);
void RetireHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part);
void AllocAhtForTdc(ExecCtx &ctx, YaapShmemPtr tdc_dp, uint32_t max_groups,
    YaapShmemPtr *out_aht_dp, AggregateHashTable **out_aht);
void ResizeAhtForTdc(ExecCtx &ctx,
    YaapShmemPtr tdc_dp,
    TupleDataCollection *tdc,
    const TupleDataLayout *layout,
    YaapShmemPtr *aht_dp,
    uint32_t extra_rows = 0,
    YaapShmemPtr segment_arena_dp = kInvalidShmemPtr);
void GrowTdcForPartition(ExecCtx &ctx,
    YaapShmemPtr layout_dp,
    const TupleDataLayout *layout,
    HashAggPartition &part,
    uint32_t required_heap_bytes,
    uint32_t incoming_rows = 1u);
uint64_t LocalPartitionFlushBudgetBytes(const ExecCtx &ctx, uint32_t partition_count);
uint64_t ProjectedLocalGrowBytes(const TupleDataLayout *layout,
    const TupleDataCollection *old_tdc, uint32_t required_heap_bytes,
    uint32_t incoming_rows, bool with_aht = true);
void GrowLocalTdc(ExecCtx &ctx, const TupleDataLayout *layout,
    YaapShmemPtr layout_dp, HashAggPartition &part,
    uint32_t required_heap_bytes, uint32_t incoming_rows = 1u);
inline constexpr uint32_t kHashAggBypassSlabBytes = 4u * 1024u * 1024u;
inline constexpr uint32_t kHashAggBypassBlockBytes = 65520u;

inline YaapShmemPtr *
ResolveLocalBypassSlabs(YaapShmemArea *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_bypass_slabs_dp))
		return nullptr;
	return static_cast<YaapShmemPtr *>(YaapShmemGetAddress(dsa, payload->local_bypass_slabs_dp));
}

void FlushLocalPartitionToGlobal(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t part_idx,
    uint64_t budget_bytes);
void FlushWorkerLocalPartitionsUnderPressure(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t exclude_part_idx,
    uint64_t target_resident,
    uint64_t local_flush_budget,
    bool clear_topn_on_flush);
void FlushSegmentedLocalPartitionToSpill(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t part_idx,
    uint64_t target_resident);
void FlushBypassPartitionToSpill(ExecCtx &ctx,
    HashAggGlobalSinkState &global,
    HashAggLocalSinkState &local,
    uint32_t part_idx);
void ReleaseWorkerBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload, uint32_t slot);
void ReleaseLocalBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload);

}  /* namespace hash_agg_detail */
}  /* namespace pipeline */
}  /* namespace pg_yaap */
