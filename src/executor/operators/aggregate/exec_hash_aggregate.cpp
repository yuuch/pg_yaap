#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/memory.hpp"
#include "common/exec_host_ops.hpp"
#include "common/dsa_allocation.hpp"
#include "operators/aggregate/exec_hash_aggregate_internal.hpp"

#include "common/trace_probe.hpp"
#include "operators/aggregate/hash_aggregate_fast_paths.hpp"
#include "operators/aggregate/pre_aggregation_policy.hpp"
namespace pg_yaap {
namespace pipeline {

using namespace hash_agg_detail;

SinkTaskPlan
ExecHashAggregate::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	YaapShmemPtr payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!ShmemPtrIsValid(payload_dp))
		YaapThrowInternalError("pg_yaap: hash aggregate payload missing during COMBINE scheduling");
	auto *payload = static_cast<HashAggSharedPayload *>(YaapShmemGetAddress(ctx.dsa, payload_dp));
	uint32_t worker_cap = std::max<uint32_t>(1u, std::min<uint32_t>(run_tasks, payload->partition_count));
	auto *budget = ResolveBufferState(ctx);
	const TupleDataLayout *lay = layout();
	if (worker_cap > 1u && budget != nullptr && budget->hard_limit > 0 &&
		lay != nullptr && payload->partition_count > 0 &&
		ShmemPtrIsValid(payload->partitions_dp))
	{
		const auto *gparts = ResolvePartitions(ctx.dsa, payload);
		const YaapShmemPtr *registry = ResolveLocalRegistry(ctx.dsa, payload);
		uint64_t max_part_est_bytes = 0;
		for (uint32_t p = 0; p < payload->partition_count; ++p)
		{
			uint64_t part_rows = gparts[p].segment_backed ? gparts[p].segment_row_count : 0ULL;
			uint64_t global_resident_bytes = 0;
			if (gparts[p].segment_backed)
			{
				for (YaapShmemPtr sdp = gparts[p].segment_first_desc_dp; ShmemPtrIsValid(sdp);)
				{
					const auto *seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
						YaapShmemGetAddress(ctx.dsa, sdp));
					if (seg == nullptr)
						break;
					const uint32_t st = YaapAtomicRead(&seg->state);
					if (st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
						st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) &&
						st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::FREE))
						global_resident_bytes += seg->capacity;
					sdp = seg->chain_next_dp;
				}
			}
			else if (const auto *gtdc = ResolveTdc(ctx.dsa, gparts[p].tdc_dp); gtdc != nullptr)
			{
				const uint32_t r = YaapAtomicRead(&gtdc->row_count);
				const uint32_t h = YaapAtomicRead(&gtdc->heap_used);
				part_rows += r;
				global_resident_bytes += static_cast<uint64_t>(r) * lay->row_width + h;
			}
			/* Spilled local batches live on disk until Combine reads them one at a
			 * time, but their distinct rows accumulate into gparts[p]'s non-evictable
			 * SEALED_LOCAL global chain while the current batch buffer is also resident. */
			uint64_t spill_bytes = 0;
			uint64_t max_spill_batch_bytes = 0;
			for (YaapShmemPtr bdp = gparts[p].local_spill_head_dp; ShmemPtrIsValid(bdp);)
			{
				const auto *b = static_cast<const HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, bdp));
				if (b == nullptr)
					break;
				part_rows += b->row_count;
				spill_bytes += b->extent.bytes;
				max_spill_batch_bytes = std::max<uint64_t>(max_spill_batch_bytes, b->extent.bytes);
				bdp = b->next_dp;
			}
			uint64_t local_bytes = 0;
			uint64_t max_local_slot_bytes = 0;
			if (registry != nullptr)
			{
				for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
				{
					if (!ShmemPtrIsValid(registry[slot]))
						continue;
					const auto *lparts = static_cast<const HashAggPartition *>(
						YaapShmemGetAddress(ctx.dsa, registry[slot]));
					if (lparts == nullptr)
						continue;
					const HashAggPartition &lp = lparts[p];
					uint64_t slot_bytes = 0;
					if (lp.segment_backed)
					{
						part_rows += lp.segment_row_count;
						for (YaapShmemPtr sdp = lp.segment_first_desc_dp; ShmemPtrIsValid(sdp);)
						{
							const auto *seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
								YaapShmemGetAddress(ctx.dsa, sdp));
							if (seg == nullptr)
								break;
							slot_bytes += seg->used > 0 ? seg->used : seg->capacity;
							sdp = seg->chain_next_dp;
						}
					}
					else
					{
						if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
						{
							const uint32_t r = YaapAtomicRead(&ltdc->row_count);
							const uint32_t h = YaapAtomicRead(&ltdc->heap_used);
							part_rows += r;
							slot_bytes += static_cast<uint64_t>(r) * lay->row_width + h;
						}
						part_rows += lp.bypass_row_count;
						slot_bytes += static_cast<uint64_t>(lp.bypass_row_count) * lay->row_width;
					}
					local_bytes += slot_bytes;
					max_local_slot_bytes = std::max(max_local_slot_bytes, slot_bytes);
				}
			}
			/* Active segmented Combine holds gparts[p]'s existing and newly built
			 * non-evictable SEALED_LOCAL pages, the transient input currently being
			 * merged, and the partition AHT + row-ref directory until Combine finishes. */
			const uint64_t part_bytes = global_resident_bytes + spill_bytes + local_bytes +
				std::max(max_spill_batch_bytes, max_local_slot_bytes);
			const uint64_t aht_est = AggregateHashTableAllocSize(
				AggregateHashTableChooseCapacity(
					static_cast<uint32_t>(std::min<uint64_t>(part_rows, 1u << 24)))) +
				part_rows * 12ULL;
			max_part_est_bytes = std::max(max_part_est_bytes, part_bytes + aht_est);
		}
		if (max_part_est_bytes > 0)
		{
			const uint64_t combine_budget = (budget->hard_limit * 5u) / 8u;
			const uint32_t safe_workers = static_cast<uint32_t>(
				std::max<uint64_t>(1u, combine_budget / max_part_est_bytes));
			worker_cap = std::min(worker_cap, safe_workers);
		}
	}
	return {payload->partition_count, worker_cap, true};
}

int
ExecHashAggregate::MaxThreads(ExecCtx &ctx) const
{
	const uint32_t workers = EffectiveWorkerCount(ctx);
	/* When acting as a finalized source, cap task fan-out to partition_count
	 * so single-partition (e.g. scalar/perfect-hash) sources don't wake idle
	 * workers. Sink fan-out always honors EffectiveWorkerCount(ctx). */
	if (type() == ExecOperatorType::HASH_AGGREGATE)
	{
		const YaapShmemPtr payload_dp = ShmemPtrIsValid(shared_payload_dp_)
			? shared_payload_dp_
			: LoadSharedPayloadFromDescriptor(this);
		const HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
		if (payload != nullptr && payload->finalized && payload->partition_count > 0)
			return static_cast<int>(std::max(1u, std::min(workers, payload->partition_count)));
	}
	return static_cast<int>(workers);
}

YaapShmemPtr
ExecHashAggregate::ResolveSharedPayloadDp() const
{
	return ShmemPtrIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
}

void
ExecHashAggregate::InitializeSharedSinkState(ExecCtx &ctx)
{
	const YaapShmemPtr layout_dp = layout_dp_;
	const TupleDataLayout *layout = layout_;
	if (layout == nullptr || !ShmemPtrIsValid(layout_dp))
		YaapThrowInternalError("pg_yaap: hash aggregate missing TupleDataLayout");

	YaapShmemPtr shared_payload_dp = ResolveSharedPayloadDp();
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	const bool needs_init =
		payload == nullptr ||
		!ShmemPtrIsValid(payload->partitions_dp) ||
		payload->partition_count == 0;
	if (!needs_init)
		return;

	uint32_t max_groups = max_groups_ > 0 ? max_groups_ : 256;
	const bool use_single_state = IsSingleStateAggregate(layout);
	const uint32_t workers = EffectiveWorkerCount(ctx);
	if (use_single_state)
		max_groups = 1;
	const bool has_any_distinct = HasAnyDistinctAgg(layout);
	const bool single_count_distinct_fast = IsSingleCountDistinctFastPath(layout);
	const uint32_t max_parts = (max_groups >= 200000u || has_any_distinct ||
		(max_groups >= 32768u && TdcLayoutHasAnyString(layout))) ? 64u : 32u;
	const uint32_t min_parts = (!has_any_distinct &&
		(max_groups >= 200000u ||
		 (max_groups >= 32768u && TdcLayoutHasAnyString(layout)))) ? 64u : 1u;
	const bool ungrouped_shared_distinct =
		(layout->column_count == 0 && has_any_distinct && !single_count_distinct_fast);
	auto *budget = ResolveBufferState(ctx);
	uint64_t small_seg_bytes = 262336u;
	uint64_t large_seg_bytes = 1048752u;
	if (ctx.control != nullptr)
	{
		if (ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
		{
			if (const auto *a = buffer::YaapSharedSegmentArenaResolve(
					ctx.dsa, ctx.control->shared_segment_arena_root);
				a != nullptr && a->segment_size > 0)
				small_seg_bytes = a->segment_size;
		}
		if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
		{
			if (const auto *a = buffer::YaapSharedSegmentArenaResolve(
					ctx.dsa, ctx.control->large_shared_segment_arena_root);
				a != nullptr && a->segment_size > 0)
				large_seg_bytes = a->segment_size;
		}
	}

	uint32_t partition_count =
		(use_single_state || ungrouped_shared_distinct) ? 1u :
		std::max(min_parts, std::min(max_parts,
			HashAggChoosePartitionCount(workers, layout->row_width)));
	if (!has_any_distinct && budget != nullptr && budget->hard_limit > 0)
	{
		while (partition_count > 1u &&
			   static_cast<uint64_t>(partition_count) * small_seg_bytes >
				   budget->hard_limit / 6u)
		{
			partition_count >>= 1;
		}
	}
	const uint32_t per_partition_groups = PartitionRowCapacity(max_groups, partition_count);
	const uint32_t initial_global_partition_rows = InitialPartitionRows(ctx, layout,
		max_groups, partition_count, workers);

	if (!ShmemPtrIsValid(shared_payload_dp))
	{
		shared_payload_dp = ([&]() {
			return YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSharedPayload));
		})();
	}
	payload = ResolvePayload(ctx.dsa, shared_payload_dp);
	payload->layout_dp = layout_dp;
	payload->partition_count = partition_count;
	payload->partition_mask = partition_count - 1u;
	payload->max_groups = max_groups;
	payload->local_state_slot_count = workers;
	payload->finalized = false;
	YaapAtomicInit(&payload->source_partition_next, 0);
	([&]() {
		payload->partitions_dp = YaapDsaAllocateZero(ctx.dsa,
			static_cast<size_t>(partition_count) * sizeof(HashAggPartition));
		payload->local_partitions_registry_dp = YaapDsaAllocateZero(ctx.dsa,
			static_cast<size_t>(payload->local_state_slot_count) * sizeof(YaapShmemPtr));
		payload->local_bypass_slabs_dp = YaapDsaAllocateZero(ctx.dsa,
			static_cast<size_t>(payload->local_state_slot_count) * sizeof(YaapShmemPtr));
	})();
	YaapAtomicInit(&payload->topn_bound_w0, UINT64_MAX);
	YaapAtomicInit(&payload->combine_partitions_done, 0);
	YaapAtomicInit(&payload->distinct_saw_input, 0);
	HashAggPartition *partitions = ResolvePartitions(ctx.dsa, payload);
	auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
	auto *bypass_slabs = ResolveLocalBypassSlabs(ctx.dsa, payload);
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		registry[slot] = kInvalidShmemPtr;
		if (bypass_slabs != nullptr)
			bypass_slabs[slot] = kInvalidShmemPtr;
	}

	uint32_t global_aht_init_rows = initial_global_partition_rows;
	if (budget != nullptr && budget->hard_limit > 0 && partition_count > 0)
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
	const bool prefer_large_arena =
		(max_groups >= 200000u) &&
		(budget == nullptr || budget->hard_limit == 0 ||
		 static_cast<uint64_t>(partition_count) * large_seg_bytes <= budget->hard_limit / 4u);

	const bool global_seg_budget_ok =
		budget == nullptr || budget->hard_limit == 0 ||
		static_cast<uint64_t>(partition_count) * small_seg_bytes <= budget->hard_limit / 6u;
	/* partition_count is already capped to small_seg_bytes * partition_count <= hard_limit / 6u
	 * above. InitialPartitionRows() scales by hard_limit / 8 / ((workers + 1) * partition_count)
	 * (~98-131 KiB for flat TDC sizing), which drops wide string layouts below TryInitSegmentBackedTdc's
	 * 256-row floor and silently disables segmented global spilling at every memory_limit. */
	const uint32_t global_seg_init_rows = global_seg_budget_ok
		? std::max<uint32_t>(initial_global_partition_rows,
			std::min<uint32_t>(per_partition_groups, 256u))
		: initial_global_partition_rows;
	for (uint32_t part_idx = 0; part_idx < partition_count; ++part_idx)
	{
		HashAggPartition &part = partitions[part_idx];
		YaapRwLockInit(&part.mutex);
		if (!has_any_distinct && TryInitSegmentBackedTdc(ctx, part, layout_dp, layout,
							partition_count, global_seg_init_rows, true, prefer_large_arena))
		{
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, global_aht_init_rows,
					   &part.aht_dp, &aht);
			AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, initial_global_partition_rows,
				ctx.control != nullptr ? ctx.control->buffer_state_root : kInvalidShmemPtr);
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
			initial_global_partition_rows);
		part.tdc_dp = AllocateChargedTdc(ctx,
			initial_global_partition_rows,
			layout->row_width,
			layout_dp,
			heap_capacity,
			"hash aggregate global TDC");
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_global_partition_rows, &part.aht_dp, &aht);
	}
	InitDistinctGlobalPartitions(ctx, payload, layout);
	StoreSharedPayloadOnDescriptor(this, shared_payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecHashAggregate::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = MakePgUnique<HashAggGlobalSinkState>(ctx.mcxt, ctx.mcxt);
	state->dsa = ctx.dsa;
	state->layout_dp = layout_dp_;
	state->layout = layout_;
	state->shared_payload_dp = ResolveSharedPayloadDp();
	state->max_groups = max_groups_ > 0 ? max_groups_ : 256;
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;

	if (state->layout == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate missing TupleDataLayout");
	if (state->payload != nullptr && state->payload->distinct_agg_count > 0)
	{
		const uint16_t dc = state->payload->distinct_agg_count;
		state->distinct_agg_count = dc;
		state->distinct_agg_indices.resize(dc);
		state->distinct_layout_dps.resize(dc, kInvalidShmemPtr);
		state->distinct_layouts.resize(dc, nullptr);
		state->distinct_partitions_list.resize(dc, nullptr);
		const auto *d_indices = ShmemPtrIsValid(state->payload->distinct_agg_indices_dp)
			? static_cast<const uint16_t *>(YaapShmemGetAddress(ctx.dsa, state->payload->distinct_agg_indices_dp))
			: nullptr;
		const auto *d_layout_dps = ShmemPtrIsValid(state->payload->distinct_layout_dps_dp)
			? static_cast<const YaapShmemPtr *>(YaapShmemGetAddress(ctx.dsa, state->payload->distinct_layout_dps_dp))
			: nullptr;
		const auto *d_part_dps = ShmemPtrIsValid(state->payload->distinct_partitions_dps_dp)
			? static_cast<const YaapShmemPtr *>(YaapShmemGetAddress(ctx.dsa, state->payload->distinct_partitions_dps_dp))
			: nullptr;
		for (uint16_t d = 0; d < dc; ++d)
		{
			state->distinct_agg_indices[d] = d_indices != nullptr ? d_indices[d] : UINT16_MAX;
			state->distinct_layout_dps[d] = d_layout_dps != nullptr ? d_layout_dps[d] : kInvalidShmemPtr;
			if (ShmemPtrIsValid(state->distinct_layout_dps[d]))
				state->distinct_layouts[d] = ResolveLayout(ctx.dsa, state->distinct_layout_dps[d]);
			if (d_part_dps != nullptr && ShmemPtrIsValid(d_part_dps[d]))
			{
				state->distinct_partitions_list[d] = static_cast<HashAggPartition *>(
					YaapShmemGetAddress(ctx.dsa, d_part_dps[d]));
			}
		}
		state->distinct_partitions = state->distinct_partitions_list[0];
		state->distinct_layout_dp = state->distinct_layout_dps[0];
		state->distinct_layout = state->distinct_layouts[0];
	}

	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		YaapThrowInternalError("pg_yaap: hash aggregate global payload not initialized");

	return state;
}

std::unique_ptr<LocalSinkState>
ExecHashAggregate::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(gstate);
	auto state = MakePgUnique<HashAggLocalSinkState>(ctx.mcxt, ctx.mcxt);
	state->layout = global.layout;
	state->layout_dp = global.layout_dp;
	state->can_single_state_filtered_fast_path =
		CanLayoutUseSingleStateFilteredFastPath(state->layout);
	state->max_groups = global.max_groups;
	state->partition_count = global.partition_count;
	state->partition_mask = global.payload->partition_mask;
	state->partition_shift = HashAggPartitionShift(state->partition_mask);
	state->has_distinct_count = CollectDistinctAggs(state->layout, state->distinct_agg_indices);
	state->distinct_agg_count = static_cast<uint16_t>(state->distinct_agg_indices.size());
	state->distinct_agg_idx = state->has_distinct_count ? state->distinct_agg_indices[0] : UINT16_MAX;
	const bool local_distinct_mode = IsSingleCountDistinctFastPath(state->layout);
	if (state->has_distinct_count && !local_distinct_mode)
	{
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
		state->distinct_layout = global.distinct_layout;
		state->distinct_layout_dp = global.distinct_layout_dp;
	}
	const TupleDataLayout *local_layout = local_distinct_mode ? state->distinct_layout : state->layout;
	const YaapShmemPtr local_layout_dp = local_distinct_mode ? state->distinct_layout_dp : global.layout_dp;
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
	const uint32_t slot = ExecutionPartialSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		YaapThrowInternalError("pg_yaap: hash aggregate local registry missing");

	if (ShmemPtrIsValid(registry[slot]))
	{
		state->topn_can_record = false;
		state->local_partitions_dp = registry[slot];
		state->local_partitions = static_cast<HashAggPartition *>(
			YaapShmemGetAddress(ctx.dsa, state->local_partitions_dp));
		state->segmented_writers.resize(state->partition_count);
		bool any_bypass = false;
		bool any_frozen = false;
		bool any_segment_backed = false;
		for (uint32_t p = 0; p < state->partition_count; ++p)
		{
			const HashAggLocalMode lmode = state->local_partitions[p].local_mode;
			any_bypass |= (lmode == HashAggLocalMode::BYPASS_AHT);
			any_frozen |= (lmode == HashAggLocalMode::FROZEN_AHT);
			any_segment_backed |= state->local_partitions[p].segment_backed;
		}
		if (any_bypass || any_frozen)
		{
			if (any_frozen)
				state->local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::FROZEN;
			else
			{
				state->local_aht_state = HashAggLocalSinkState::HashAggLocalAdaptiveState::BYPASS;
				for (uint32_t p = 0; p < state->partition_count; ++p)
					YAAP_ASSERT(state->local_partitions[p].local_mode == HashAggLocalMode::BYPASS_AHT);
			}
			if (auto *slabs = ResolveLocalBypassSlabs(ctx.dsa, global.payload);
				slabs != nullptr && slot < global.payload->local_state_slot_count)
			{
				uint64_t existing_bytes = 0;
				for (YaapShmemPtr sdp = slabs[slot]; ShmemPtrIsValid(sdp);)
				{
					existing_bytes += kHashAggBypassSlabBytes;
					auto *hdr = static_cast<HashAggBypassSlabHeader *>(
						YaapShmemGetAddress(ctx.dsa, sdp));
					sdp = hdr != nullptr ? hdr->next_slab_dp : kInvalidShmemPtr;
				}
				state->bypass_slab_bytes = existing_bytes;
			}
		}
		for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
		{
			HashAggPartition &part = state->local_partitions[part_idx];
			if (!part.segment_backed)
				continue;
			auto *writer_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			if (writer_tdc == nullptr)
				YaapThrowInternalError("pg_yaap: hash aggregate local segmented partition missing on reattach");
			const YaapShmemPtr first_dp = ShmemPtrIsValid(part.segment_first_desc_dp)
				? part.segment_first_desc_dp
				: part.segment_desc_dp;
			buffer::YaapSegmentedTdcReattachChain(
				ctx.dsa,
				&state->segmented_writers[part_idx],
				part.segment_arena_dp,
				global.layout_dp,
				slot,
				first_dp,
				part.segment_desc_dp,
				writer_tdc->row_width,
				writer_tdc->row_capacity,
				writer_tdc->heap_capacity,
				part.segment_row_count,
				0,
				"hash aggregate local writer");
			state->segmented_writers[part_idx].publish_on_rotate = false;
		}
		state->direct_short_str_eligible =
			!state->has_distinct_count &&
			(state->local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::UNDECIDED ||
			 state->local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::PREAGGREGATE) &&
			!any_segment_backed &&
			IsLayoutDirectShortStringEligible(state->layout);
		return state;
	}

	state->local_partitions_dp = ([&]() {
		return YaapDsaAllocateZero(ctx.dsa,
			static_cast<size_t>(state->partition_count) * sizeof(HashAggPartition));
	})();
	state->local_partitions = static_cast<HashAggPartition *>(
		YaapShmemGetAddress(ctx.dsa, state->local_partitions_dp));
	state->segmented_writers.resize(state->partition_count);

	auto *local_budget = ResolveBufferState(ctx);
	uint64_t local_small_seg_bytes = 262336u;
	if (ctx.control != nullptr && ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
	{
		if (const auto *a = buffer::YaapSharedSegmentArenaResolve(
				ctx.dsa, ctx.control->shared_segment_arena_root);
			a != nullptr && a->segment_size > 0)
			local_small_seg_bytes = a->segment_size;
	}
	const uint32_t local_slots = global.payload != nullptr
		? std::max<uint32_t>(1u, global.payload->local_state_slot_count)
		: EffectiveWorkerCount(ctx);
	const uint64_t local_seg_footprint =
		static_cast<uint64_t>(local_slots + 1u) *
		state->partition_count * local_small_seg_bytes;
	const bool allow_local_segment_backed =
		(local_budget == nullptr || local_budget->hard_limit == 0 ||
		 local_seg_footprint <= local_budget->hard_limit / 2u) &&
		(local_budget == nullptr || local_budget->soft_limit == 0 ||
		 local_seg_footprint <= std::max<uint64_t>(
			 local_budget->soft_limit * 2u,
			 local_budget->hard_limit > 0 ? local_budget->hard_limit / 3u : 0u));

	bool any_segment_backed = false;
	for (uint32_t part_idx = 0; part_idx < state->partition_count; ++part_idx)
	{
		HashAggPartition &part = state->local_partitions[part_idx];
		YaapRwLockInit(&part.mutex);
		if (allow_local_segment_backed &&
			!state->has_distinct_count &&
			!IsSingleStateAggregate(state->layout) &&
			global.partitions != nullptr && global.partitions[part_idx].segment_backed &&
			initial_local_partition_rows >= kMinLocalSegmentBackedRows &&
			TryInitSegmentBackedTdc(ctx, part, global.layout_dp, state->layout,
									 state->partition_count, initial_local_partition_rows))
		{
			any_segment_backed = true;
			AggregateHashTable *aht = nullptr;
			AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows,
						   &part.aht_dp, &aht);
			AggregateHashTableEnableSegmentRefs(ctx.dsa, aht, per_partition_groups,
				ctx.control != nullptr ? ctx.control->buffer_state_root : kInvalidShmemPtr);
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				YaapShmemGetAddress(ctx.dsa, part.segment_desc_dp));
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
			state->segmented_writers[part_idx].publish_on_rotate = false;
			continue;
		}
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(local_layout,
			initial_local_partition_rows);
		part.tdc_dp = AllocateChargedTdc(ctx,
			initial_local_partition_rows,
			local_layout->row_width,
			local_layout_dp,
			heap_capacity,
			"hash aggregate local TDC");
		AggregateHashTable *aht = nullptr;
		AllocAhtForTdc(ctx, part.tdc_dp, initial_local_partition_rows, &part.aht_dp, &aht);
	}
	registry[slot] = state->local_partitions_dp;
	state->direct_short_str_eligible =
		!state->has_distinct_count &&
		(state->local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::UNDECIDED ||
		 state->local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::PREAGGREGATE) &&
		!any_segment_backed &&
		IsLayoutDirectShortStringEligible(state->layout);

	return state;
}

SinkResultType
ExecHashAggregate::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSinkState &>(input.local_state);
	uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (local.has_distinct_count)
	{
		if (IsSingleCountDistinctFastPath(local.layout))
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
	if (pg_yaap::GetExecRuntimeConfig().trace_hooks && local.layout->column_count == 0 && local.layout->aggregate_count > 0)
		pg_yaap::host_ops::TraceLogf("pg_yaap: HashAgg.SinkChunk in_count=%u partitions=%u",
		     in.count,
		     local.partition_count);
	if (IsSingleStateAggregate(local.layout))
	{
		SinkChunkSingleState(ctx, local, in);
		return SinkResultType::NEED_MORE_INPUT;
	}

	if (topn_filter_.enabled != 0)
	{
		logical_n = ScreenHashAggChunkByTopNBound(topn_filter_, global, local, in);
		if (logical_n == 0)
			return SinkResultType::NEED_MORE_INPUT;
	}

	MaterializeAggregateInputsIfEncoded(local.layout, in);

	if (local.direct_short_str_eligible &&
	    !local.direct_short_str_disabled &&
	    topn_filter_.enabled == 0 &&
	    TrySinkChunkDirectShortString(ctx, local, in))
	{
		return SinkResultType::NEED_MORE_INPUT;
	}

	{
		SinkResultType preagg_res = SinkResultType::NEED_MORE_INPUT;
		if (TrySinkChunkPreAggConsecutiveInt(ctx, local, global, in, topn_filter_, preagg_res))
			return preagg_res;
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
		!in.has_any_dictionary_on_slot(local.layout->columns[0].src_col_idx) &&
		!in.is_constant(local.layout->columns[0].src_col_idx);
	if (fast_single_key_hash)
	{
		if (PipelineCancelRequested(ctx))
			return SinkResultType::FINISHED;
		const TdcColumnDesc &col0 = local.layout->columns[0];
		const auto *vm = in.try_validity(col0.src_col_idx);
		const bool has_nulls = (local.layout->validity_width > 0) &&
			(vm != nullptr && vm->has_any_null(logical_n));
		const uint64_t null_hash = has_nulls
			? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64_C(0x9e3779b97f4a7c15)))
			: 0;
		const uint32_t shift = local.partition_shift;
		const uint32_t mask = local.partition_mask;
		if (col0.kind == TdcColumnKind::INT64)
		{
			const int64_t *__restrict vals = in.try_int64_col(col0.src_col_idx);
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
			const int32_t *__restrict vals = in.try_int32_col(col0.src_col_idx);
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
				YaapThrowInternalError("pg_yaap: local segmented hash aggregate buffer state missing");
			buffer::YaapSegmentedTdc &writer = local.segmented_writers[part_idx];
			const bool decimal_special_input = DecimalAggInputMayHaveSpecial(local.layout, in);
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint16_t row_idx = part_rows[i];
				TupleDataCollection *row_store = nullptr;
				uint8_t *row = nullptr;
				auto *aht = ResolveAht(ctx.dsa, part.aht_dp);
				if (aht == nullptr)
					YaapThrowInternalError("pg_yaap: segmented local aggregate AHT missing");
				if (AggregateHashTableNeedsResizeForCount(
					aht->capacity, static_cast<uint64_t>(part.segment_row_count) + 1u))
				{
					GrowSegmentedLocalAht(ctx, part, part.segment_row_count, local.layout);
					aht = ResolveAht(ctx.dsa, part.aht_dp);
				}
				const bool inserted = AggregateHashTableFindOrInsertSegmented(
					aht, ctx.dsa, part.segment_arena_dp,
					state, &writer, &part.segment_row_count, local.layout, in, row_idx,
					hashes[row_idx], &row_store, &row);
				if (inserted && topn_filter_.enabled != 0 &&
				    topn_filter_.group_col_idx < local.layout->column_count)
				{
					RecordInsertedHashAggTopNKey(
						topn_filter_, global, local, in,
						local.layout->columns[topn_filter_.group_col_idx].src_col_idx,
						row_idx);
				}
				if (decimal_special_input)
					UpdateAggregatesSpecial(local.layout, row, in, row_idx, row_store, ctx.dsa,
						ResolveBufferState(ctx));
				else
					UpdateAggregates(local.layout, row, in, row_idx, row_store, ctx.dsa,
						ResolveBufferState(ctx));
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				part.segment_arena_dp, writer.active);
			if (tail == nullptr)
				YaapThrowInternalError("pg_yaap: local segmented hash aggregate tail missing");
			part.segment_desc_dp = tail->self_dp;
			part.segment_id = tail->segment_id;
			part.segment_generation = tail->generation;
			part.tdc_dp = tail->payload_dp;
			if (const uint64_t sink_target = state->soft_limit / 2u;
				buffer::YaapBufferResidentBytes(state) > sink_target)
			{
				local.topn_can_record = false;
				for (uint32_t sp = 0; sp < local.partition_count; ++sp)
				{
					if (buffer::YaapBufferResidentBytes(state) <= sink_target)
						break;
					if (local.local_partitions[sp].segment_backed)
						FlushSegmentedLocalPartitionToSpill(ctx, global, local, sp, sink_target);
				}
			}
			continue;
		}
		if (part.local_mode == HashAggLocalMode::BYPASS_AHT)
		{
			const bool has_aggs = local.layout->aggregate_count > 0;
			const bool decimal_special_input = has_aggs && DecimalAggInputMayHaveSpecial(local.layout, in);
			auto *buf_state = ResolveBufferState(ctx);
			uint16_t done = 0;
			while (done < probe_count)
			{
				HashAggBypassBlock *block = AcquireBypassBlockForAppend(ctx, global, local, part_idx);
				TupleDataCollection *btdc = &block->tdc;
				const uint32_t row_count = YaapAtomicRead(&btdc->row_count);
				const uint32_t avail = btdc->row_capacity - row_count;
				const uint16_t take = static_cast<uint16_t>(
					std::min<uint32_t>(avail, probe_count - done));
				const uint32_t row_width = btdc->row_width;
				uint8_t *dst_base = btdc->rows + static_cast<size_t>(row_count) * row_width;
				std::memset(dst_base, 0, static_cast<size_t>(take) * row_width);
				for (uint16_t i = 0; i < take; ++i)
				{
					const uint16_t row_idx = part_rows[done + i];
					uint8_t *cand_row = dst_base + static_cast<size_t>(i) * row_width;
					ScatterGroupOnly(local.layout, btdc, cand_row, in, row_idx);
					if (has_aggs)
					{
						if (decimal_special_input)
							UpdateAggregatesSpecial(local.layout, cand_row, in, row_idx,
								btdc, ctx.dsa, buf_state);
						else
							UpdateAggregates(local.layout, cand_row, in, row_idx,
								btdc, ctx.dsa, buf_state);
					}
				}
				YaapAtomicWrite(&btdc->row_count, row_count + take);
				done += take;
			}
			if (topn_filter_.enabled != 0 &&
			    topn_filter_.group_col_idx < local.layout->column_count)
			{
				const uint16_t tf_slot = local.layout->columns[topn_filter_.group_col_idx].src_col_idx;
				for (uint16_t i = 0; i < probe_count; ++i)
					RecordCandidateHashAggTopNKey(topn_filter_, global, local, in, tf_slot, part_rows[i]);
			}
			part.bypass_row_count += probe_count;
			continue;
		}
		if (part.local_mode == HashAggLocalMode::FROZEN_AHT)
		{
			TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
			const AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
			if (tdc == nullptr || aht == nullptr)
				YaapThrowInternalError("pg_yaap: frozen local hash aggregate partition TDC/AHT missing");
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint16_t row_idx = part_rows[i];
				probe_inputs[i].row_idx = row_idx;
				probe_inputs[i].hash = hashes[row_idx];
			}
			const uint16_t hits = AggregateHashTableProbeOnlyBatch(
				aht, tdc, local.layout, in, probe_inputs.data(), probe_count, probe_results.data());
			if (local.local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::FROZEN)
			{
				local.frozen_probe_count += probe_count;
				local.frozen_hit_count += hits;
			}

			std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> miss_rows;
			uint16_t hit_count = 0;
			uint16_t miss_count = 0;
			for (uint16_t i = 0; i < probe_count; ++i)
			{
				const uint32_t canon = probe_results[i].canonical_row_idx;
				if (canon != AHT_INVALID_ROW_INDEX)
				{
					update_row_indices[hit_count] = probe_results[i].row_idx;
					update_canonical_rows[hit_count] = canon;
					++hit_count;
				}
				else
				{
					miss_rows[miss_count++] = probe_results[i].row_idx;
				}
			}

			auto *buf_state = ResolveBufferState(ctx);
			if (hit_count > 0 && local.layout->aggregate_count > 0)
			{
				UpdateAggregatesGather(local.layout,
					tdc->rows,
					tdc->row_width,
					update_canonical_rows.data(),
					in,
					update_row_indices.data(),
					hit_count,
					tdc,
					ctx.dsa,
					buf_state);
			}

			if (miss_count > 0)
			{
				if (topn_filter_.enabled != 0 &&
				    topn_filter_.group_col_idx < local.layout->column_count)
				{
					const uint16_t tf_slot = local.layout->columns[topn_filter_.group_col_idx].src_col_idx;
					for (uint16_t i = 0; i < miss_count; ++i)
						RecordCandidateHashAggTopNKey(topn_filter_, global, local, in, tf_slot, miss_rows[i]);
				}
				const bool has_aggs = local.layout->aggregate_count > 0;
				const bool decimal_special_input = has_aggs && DecimalAggInputMayHaveSpecial(local.layout, in);
				uint16_t done = 0;
				while (done < miss_count)
				{
					HashAggBypassBlock *block = AcquireBypassBlockForAppend(ctx, global, local, part_idx);
					TupleDataCollection *btdc = &block->tdc;
					const uint32_t row_count = YaapAtomicRead(&btdc->row_count);
					const uint32_t avail = btdc->row_capacity - row_count;
					const uint16_t take = static_cast<uint16_t>(
						std::min<uint32_t>(avail, miss_count - done));
					const uint32_t brow_width = btdc->row_width;
					uint8_t *dst_base = btdc->rows + static_cast<size_t>(row_count) * brow_width;
					std::memset(dst_base, 0, static_cast<size_t>(take) * brow_width);
					for (uint16_t i = 0; i < take; ++i)
					{
						const uint16_t row_idx = miss_rows[done + i];
						uint8_t *cand_row = dst_base + static_cast<size_t>(i) * brow_width;
						ScatterGroupOnly(local.layout, btdc, cand_row, in, row_idx);
						if (has_aggs)
						{
							if (decimal_special_input)
								UpdateAggregatesSpecial(local.layout, cand_row, in, row_idx,
									btdc, ctx.dsa, buf_state);
							else
								UpdateAggregates(local.layout, cand_row, in, row_idx,
									btdc, ctx.dsa, buf_state);
						}
					}
					YaapAtomicWrite(&btdc->row_count, row_count + take);
					done += take;
				}
				part.bypass_row_count += miss_count;
			}
			continue;
		}
		const bool has_strings = TdcLayoutHasAnyString(local.layout);
		const uint64_t sub_heap_cap = local_flush_budget == UINT64_MAX
			? UINT64_MAX
			: std::max<uint64_t>(64u * 1024u, local_flush_budget / 2u);
		uint16_t done = 0;
		while (done < probe_count)
		{
			uint16_t sub_count = static_cast<uint16_t>(probe_count - done);
			if (has_strings && sub_count > 1 && sub_heap_cap != UINT64_MAX)
			{
				const TupleDataCollection *cur_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				const uint32_t total_req = RequiredHeapBytesForChunkRows(
					local.layout, in, part_rows + done, sub_count);
				const bool fits_now = cur_tdc != nullptr &&
					static_cast<uint64_t>(YaapAtomicRead(&cur_tdc->row_count)) + sub_count <= cur_tdc->row_capacity &&
					TupleDataCollectionHasSpaceForAppend(cur_tdc, total_req);
				if (!fits_now && total_req > sub_heap_cap)
				{
					uint64_t acc_heap = 0;
					uint16_t take = 0;
					while (take < sub_count)
					{
						const uint32_t row_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
							local.layout, in, part_rows[done + take]);
						if (take > 0 && acc_heap + row_heap > sub_heap_cap)
							break;
						acc_heap += row_heap;
						++take;
					}
					sub_count = take;
				}
			}
			const uint16_t *sub_rows = part_rows + done;
			TupleDataCollection *tdc = EnsureLocalPartitionTdcCapacity(
				ctx, global, local, part_idx, part,
				local.layout, local.layout_dp,
				in, sub_rows, sub_count,
				local_flush_budget, part.local_mode != HashAggLocalMode::BYPASS_AHT, true,
				"local hash aggregate partition");
			AggregateHashTable *aht = ResolveAht(ctx.dsa, part.aht_dp);
			for (uint16_t i = 0; i < sub_count; ++i)
			{
				const uint16_t row_idx = sub_rows[i];
				probe_inputs[i].row_idx = row_idx;
				probe_inputs[i].hash = hashes[row_idx];
			}

			AggregateHashTableFindOrInsertBatch(aht,
				tdc,
				local.layout,
				in,
				probe_inputs.data(),
				sub_count,
				probe_results.data());
			if (topn_filter_.enabled != 0 &&
			    topn_filter_.group_col_idx < local.layout->column_count)
			{
				const uint16_t tf_slot = local.layout->columns[topn_filter_.group_col_idx].src_col_idx;
				for (uint16_t i = 0; i < sub_count; ++i)
				{
					if (probe_results[i].inserted)
						RecordInsertedHashAggTopNKey(topn_filter_, global, local, in, tf_slot, probe_results[i].row_idx);
				}
			}
			if (local.local_aht_state == HashAggLocalSinkState::HashAggLocalAdaptiveState::UNDECIDED)
			{
				local.local_probe_count += sub_count;
				for (uint16_t i = 0; i < sub_count; ++i)
					local.local_insert_count += probe_results[i].inserted ? 1u : 0u;
			}
			if (AggregateHashTableShouldResize(aht, tdc))
			{
				ResizeAhtForTdc(ctx,
					part.tdc_dp,
					tdc,
					local.layout,
					&part.aht_dp,
					0,
					part.segment_arena_dp);
				tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (tdc == nullptr)
					YaapThrowInternalError("pg_yaap: local hash aggregate partition TDC missing");
			}

			if (local.layout->aggregate_count > 0)
			{
				for (uint16_t i = 0; i < sub_count; ++i)
				{
					update_row_indices[i] = probe_results[i].row_idx;
					update_canonical_rows[i] = probe_results[i].canonical_row_idx;
				}
				const uint32_t distinct = YaapAtomicRead(&tdc->row_count);
				if (sub_count > 128 && distinct <= 64u)
				{
					UpdateAggregatesGatherDenseSmall(local.layout,
						tdc->rows,
						tdc->row_width,
						update_canonical_rows.data(),
						in,
						update_row_indices.data(),
						sub_count,
						distinct,
						tdc,
						ctx.dsa,
						ResolveBufferState(ctx));
				}
				else
				{
					UpdateAggregatesGather(local.layout,
						tdc->rows,
						tdc->row_width,
						update_canonical_rows.data(),
						in,
						update_row_indices.data(),
						sub_count,
						tdc,
						ctx.dsa,
						ResolveBufferState(ctx));
				}
			}
			done = static_cast<uint16_t>(done + sub_count);
		}
	}

	MaybeEnableLocalAhtBypass(ctx, local, 32768u);
	MaybePromoteFrozenLocalAhtToBypass(ctx, local);

	for (uint32_t part_idx = 0; part_idx < local.partition_count; ++part_idx)
		if (local.local_partitions[part_idx].segment_backed)
			SyncSegmentUsed(ctx, local.local_partitions[part_idx],
				ResolveTdc(ctx.dsa, local.local_partitions[part_idx].tdc_dp));
	return SinkResultType::NEED_MORE_INPUT;
}

std::unique_ptr<GlobalSourceState>
ExecHashAggregate::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<HashAggGlobalSourceState>(ctx.mcxt);
	YaapShmemPtr payload_dp = ResolveSharedPayloadDp();
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;
	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		YaapThrowInternalError("pg_yaap: hash aggregate source payload not initialized");
	state->layout = layout_;
	if (state->layout == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate source layout missing");
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSourceState>
ExecHashAggregate::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) gstate;
	return MakePgUnique<HashAggLocalSourceState>(ctx.mcxt);
}

SourceResultType
ExecHashAggregate::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<HashAggGlobalSourceState &>(input.global_state);
	auto &local = static_cast<HashAggLocalSourceState &>(input.local_state);
	out.reset();
	ResetAggregateOutputDecimalSpecial(global.layout, out);

	/* global.finalized is a stale snapshot from GetGlobalSourceState() time;
	 * only the DSA-resident wrapper flag is authoritative across runtimes. */
	if (!global.payload->finalized)
		return SourceResultType::FINISHED;

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		if (PipelineCancelRequestedEvery(ctx, local.source_cursor))
			break;
		if (local.source_partition == UINT32_MAX)
		{
			const uint32_t claimed = YaapAtomicFetchAdd(
				&global.payload->source_partition_next, 1);
			if (claimed >= global.partition_count)
				break;
			local.source_partition = claimed;
			local.source_cursor = 0;
			local.source_segment_desc_dp = kInvalidShmemPtr;
			HashAggPartition &claimed_part = global.partitions[claimed];
			YaapRwLockAcquireTraced(
				&claimed_part.mutex, YaapRwLockMode::EXCLUSIVE,
				::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			claimed_part.source_claimed = true;
			if (claimed_part.segment_backed)
				local.source_segment_desc_dp = claimed_part.segment_first_desc_dp;
			YaapRwLockRelease(&claimed_part.mutex);
		}
		HashAggPartition &part = global.partitions[local.source_partition];
		if (part.segment_backed)
		{
			while (ShmemPtrIsValid(local.source_segment_desc_dp))
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					YaapShmemGetAddress(ctx.dsa, local.source_segment_desc_dp));
				if (segment == nullptr)
					YaapThrowInternalError("pg_yaap: hash aggregate source segment missing");
				const buffer::YaapSegmentHandle handle{segment->arena_id,
					segment->segment_id, segment->generation};
				buffer::YaapSharedSegmentReadLease lease;
				if (!AcquireHashAggSegmentReadOrReload(
						ctx, part.segment_arena_dp, segment, handle, &lease,
						"hash aggregate source segment",
						global.partitions, global.partition_count,
						local.source_partition, nullptr))
					return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT
					                     : SourceResultType::FINISHED;
				/* Never dereference segment->payload_dp before AcquireRead:
				 * another worker evicting under memory pressure may spill and
				 * free the segment payload right up until readers > 0. */
				auto *segment_tdc = const_cast<TupleDataCollection *>(
					static_cast<const TupleDataCollection *>(lease.data));
				const uint32_t segment_rows = YaapAtomicRead(&segment_tdc->row_count);
				struct SegmentReadLeaseGuard
				{
					YaapShmemArea *dsa;
					YaapShmemPtr arena_dp;
					buffer::YaapSharedSegmentReadLease *lease;
					~SegmentReadLeaseGuard() noexcept
					{
						if (lease != nullptr)
						{
							RunCleanupNoThrow([&]() {
								buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, lease);
							});
						}
					}
				} lease_guard{ctx.dsa, part.segment_arena_dp, &lease};
				/* A single lease covers the output window. Gather copies string
				 * bytes into the output chunk, so the consumed page can retire. */
				if (local.source_cursor < segment_rows)
				{
					if (CanBatchGatherDenseOutput(global.layout))
					{
						if (out.count == 0 || !out.string_budget_reached())
						{
							const uint32_t avail = segment_rows - local.source_cursor;
							const uint16_t space = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out.count);
							const uint16_t take = static_cast<uint16_t>(std::min<uint32_t>(avail, space));
							GatherDenseAggregateOutputBatch(global.layout, segment_tdc,
								local.source_cursor, take, out, out.count);
							local.source_cursor += take;
							out.count = static_cast<uint16_t>(out.count + take);
						}
					}
					else
					{
						while (local.source_cursor < segment_rows && out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
						       (out.count == 0 || !out.string_budget_reached()))
						{
							const uint8_t *row = TupleDataCollectionGetRowConst(segment_tdc,
								local.source_cursor++);
							GatherDense(global.layout, segment_tdc, row, out, out.count++, ctx.dsa, &ctx.runtime_params);
						}
					}
				}
				if (local.source_cursor >= segment_rows)
					FreeAggListBlocksForTdc(ctx.dsa, global.layout, segment_tdc,
						ResolveBufferState(ctx));
				const YaapShmemPtr next = segment->chain_next_dp;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
				lease_guard.lease = nullptr;
				if (local.source_cursor >= segment_rows)
				{
					auto *buffer_state = ResolveBufferState(ctx);
					const bool discard_resident = (buffer_state == nullptr ||
						buffer::YaapBufferOverSoftLimit(buffer_state));
					YaapRwLockAcquireTraced(
						&part.mutex, YaapRwLockMode::EXCLUSIVE,
						::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
					part.segment_first_desc_dp = next;
					YaapRwLockRelease(&part.mutex);
					RetireHashAggSegmentWithRetry(ctx, buffer_state,
						part.segment_arena_dp, segment, handle, discard_resident,
						"hash aggregate source consumed segment");
					local.source_segment_desc_dp = next;
					local.source_cursor = 0;
				}
				if (out.count == PIPELINE_DEFAULT_CHUNK_SIZE ||
				    (out.count > 0 && out.string_budget_reached()))
					break;
			}

			if (!ShmemPtrIsValid(local.source_segment_desc_dp))
			{
				YaapRwLockAcquireTraced(
					&part.mutex, YaapRwLockMode::EXCLUSIVE,
					::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
				RunWithErrorCleanup(
					[&]() { RetireHashAggGlobalPartition(ctx, part); },
					[&]() { YaapRwLockRelease(&part.mutex); });
				YaapRwLockRelease(&part.mutex);
				local.source_partition = UINT32_MAX;
				local.source_cursor = 0;
				continue;
			}
			continue;
		}
		TupleDataCollection *tdc = local.reloaded_tdc != nullptr
			? local.reloaded_tdc : ResolveTdc(ctx.dsa, part.tdc_dp);
		if (tdc == nullptr && ShmemPtrIsValid(part.flat_spill_extent_dp) && ctx.control != nullptr)
		{
			YaapRwLockAcquireTraced(
				&part.mutex, YaapRwLockMode::EXCLUSIVE,
				::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			RunWithErrorCleanup(
				[&]() {
					if (ShmemPtrIsValid(part.flat_spill_extent_dp))
					{
						const YaapShmemPtr extent_dp = part.flat_spill_extent_dp;
						auto *extent = static_cast<buffer::YaapSpillExtent *>(
							YaapShmemGetAddress(ctx.dsa, extent_dp));
						if (extent != nullptr)
						{
							local.reloaded_tdc = nullptr;
							local.reload_mcxt = ScopedHostMemoryContext::Create(
								ctx.mcxt, "HashAggFlatSourceReload");
							buffer::YaapSpillStore spill(local.reload_mcxt.get());
							spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
							local.reloaded_tdc = ([&]() {
								return buffer::YaapSegmentedTdcReload(
									*extent, &spill, local.reload_mcxt.get(), layout_dp_);
							})();
							([&]() {
								spill.DeleteSharedFile(extent->file_name);
							})();
							if (local.reloaded_tdc != nullptr)
								local.reloaded_tdc->finalized = true;
							tdc = local.reloaded_tdc;
						}
						part.flat_spill_extent_dp = kInvalidShmemPtr;
						([&]() {
							YaapShmemFree(ctx.dsa, extent_dp);
						})();
					}
				},
				[&]() { YaapRwLockRelease(&part.mutex); });
			YaapRwLockRelease(&part.mutex);
		}
		if (tdc == nullptr || !tdc->finalized)
			return SourceResultType::FINISHED;

		const uint32_t row_count = YaapAtomicRead(&tdc->row_count);
		if (local.source_cursor < row_count && CanBatchGatherDenseOutput(global.layout))
		{
			if (out.count > 0 && out.string_budget_reached())
				break;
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
			while (local.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
			       (out.count == 0 || !out.string_budget_reached()))
			{
				const uint8_t *row = TupleDataCollectionGetRowConst(tdc, local.source_cursor++);
				GatherDense(global.layout, tdc, row, out, out.count++, ctx.dsa, &ctx.runtime_params);
			}
		}
		if (local.source_cursor >= row_count)
		{
			FreeAggListBlocksForTdc(ctx.dsa, global.layout, tdc, ResolveBufferState(ctx));
			local.reloaded_tdc = nullptr;
			local.reload_mcxt.Reset();
			YaapRwLockAcquireTraced(
				&part.mutex, YaapRwLockMode::EXCLUSIVE,
				::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			RunWithErrorCleanup(
				[&]() {
					CleanupPartitionSpillState(ctx, part);
					if (ShmemPtrIsValid(part.aht_dp))
					{
						DestroyAht(ctx, part.aht_dp);
						part.aht_dp = kInvalidShmemPtr;
					}
					if (ShmemPtrIsValid(part.tdc_dp))
					{
						FreeChargedTdc(ctx, part.tdc_dp);
						part.tdc_dp = kInvalidShmemPtr;
					}
					part.source_claimed = false;
				},
				[&]() { YaapRwLockRelease(&part.mutex); });
			YaapRwLockRelease(&part.mutex);
			local.source_partition = UINT32_MAX;
			local.source_cursor = 0;
			local.source_segment_desc_dp = kInvalidShmemPtr;
		}
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

std::unique_ptr<OperatorState>
ExecHashAggregate::GetOperatorState(ExecCtx &ctx)
{
	return MakePgUnique<HashAggOperatorState>(ctx.mcxt);
}

OperatorResultType
ExecHashAggregate::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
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
	out.Reference(in);
	op_state.current_input_drained = out.count > 0;
	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT
	                      : OperatorResultType::NEED_MORE_INPUT;
}

void
ExecHashAggregate::ReleaseHashAggSharedResources(ExecCtx &ctx)
{
	if (type() != ExecOperatorType::HASH_AGGREGATE || ctx.dsa == nullptr)
		return;
	YaapShmemPtr payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!ShmemPtrIsValid(payload_dp))
		payload_dp = shared_payload_dp_;
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;

	if (HashAggPartition *parts = ResolvePartitions(ctx.dsa, payload))
	{
		for (uint32_t p = 0; p < payload->partition_count; ++p)
			ReleasePartitionBacking(ctx, parts[p]);
		YaapShmemFree(ctx.dsa, payload->partitions_dp);
		payload->partitions_dp = kInvalidShmemPtr;
	}

	if (ShmemPtrIsValid(payload->distinct_partitions_dps_dp) &&
		payload->distinct_agg_count > 0)
	{
		auto *parts_dps = static_cast<YaapShmemPtr *>(
			YaapShmemGetAddress(ctx.dsa, payload->distinct_partitions_dps_dp));
		if (parts_dps != nullptr)
		{
			for (uint16_t d = 0; d < payload->distinct_agg_count; ++d)
			{
				if (!ShmemPtrIsValid(parts_dps[d]))
					continue;
				auto *dparts = static_cast<HashAggPartition *>(
					YaapShmemGetAddress(ctx.dsa, parts_dps[d]));
				if (dparts != nullptr)
				{
					for (uint32_t p = 0; p < payload->partition_count; ++p)
						ReleasePartitionBacking(ctx, dparts[p]);
				}
				if (parts_dps[d] == payload->distinct_partitions_dp)
					payload->distinct_partitions_dp = kInvalidShmemPtr;
				YaapShmemFree(ctx.dsa, parts_dps[d]);
				parts_dps[d] = kInvalidShmemPtr;
			}
		}
		YaapShmemFree(ctx.dsa, payload->distinct_partitions_dps_dp);
		payload->distinct_partitions_dps_dp = kInvalidShmemPtr;
	}
	if (ShmemPtrIsValid(payload->distinct_partitions_dp))
	{
		auto *dparts = static_cast<HashAggPartition *>(
			YaapShmemGetAddress(ctx.dsa, payload->distinct_partitions_dp));
		if (dparts != nullptr)
		{
			for (uint32_t p = 0; p < payload->partition_count; ++p)
				ReleasePartitionBacking(ctx, dparts[p]);
		}
		YaapShmemFree(ctx.dsa, payload->distinct_partitions_dp);
		payload->distinct_partitions_dp = kInvalidShmemPtr;
	}

	if (ShmemPtrIsValid(payload->local_partitions_registry_dp))
	{
		auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
		if (registry != nullptr)
		{
			for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
			{
				if (!ShmemPtrIsValid(registry[slot]))
					continue;
				auto *lparts = static_cast<HashAggPartition *>(
					YaapShmemGetAddress(ctx.dsa, registry[slot]));
				if (lparts != nullptr)
				{
					for (uint32_t p = 0; p < payload->partition_count; ++p)
						ReleasePartitionBacking(ctx, lparts[p]);
				}
				YaapShmemFree(ctx.dsa, registry[slot]);
				registry[slot] = kInvalidShmemPtr;
			}
		}
		YaapShmemFree(ctx.dsa, payload->local_partitions_registry_dp);
		payload->local_partitions_registry_dp = kInvalidShmemPtr;
	}

	ReleaseLocalBypassSlabs(ctx, payload);
	if (ShmemPtrIsValid(payload->local_bypass_slabs_dp))
	{
		YaapShmemFree(ctx.dsa, payload->local_bypass_slabs_dp);
		payload->local_bypass_slabs_dp = kInvalidShmemPtr;
	}
}

void
ExecHashAggregate::ReleaseAfterConsumerRun(ExecCtx &ctx)
{
	ReleaseHashAggSharedResources(ctx);
}

void
ExecHashAggregate::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	ReleaseHashAggSharedResources(ctx);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
