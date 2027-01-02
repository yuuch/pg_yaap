#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/memory.hpp"
#include "common/exec_host_ops.hpp"
#include "common/dsa_allocation.hpp"
#include "operators/aggregate/exec_hash_aggregate_internal.hpp"
#include "common/trace_probe.hpp"
namespace pg_yaap {
namespace pipeline {

namespace hash_agg_detail {

namespace {

static void
GrowSegmentedAhtToCapacity(ExecCtx &ctx, HashAggPartition &part,
						   uint32_t row_count, const TupleDataLayout *layout,
						   uint32_t target_capacity);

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

static bool
SpillHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part,
							uint32_t partition_id,
							uint64_t resident_threshold = UINT64_MAX,
							const buffer::YaapSharedSegmentDesc *exclude_seg = nullptr);

static void
PrepareSegmentForRead(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed)
		return;
	for (YaapShmemPtr dp = part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, dp));
		if (segment == nullptr)
			YaapThrowInternalError("pg_yaap: hash aggregate local segment missing");
		const YaapShmemPtr next = segment->chain_next_dp;
		const uint32_t st = YaapAtomicRead(&segment->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			if (ShmemPtrIsValid(segment->payload_dp))
			{
				if (auto *store = static_cast<TupleDataCollection *>(
						YaapShmemGetAddress(ctx.dsa, segment->payload_dp)))
				{
					const uint32_t heap_used = YaapAtomicRead(&store->heap_used);
					const uint64_t used = offsetof(TupleDataCollection, rows) +
						static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
							YaapAtomicRead(&store->row_count)) * store->row_width + heap_used;
					if (used <= segment->capacity)
						buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
				}
			}
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
		}
		else if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL))
		{
			buffer::YaapSharedSegmentPublish(segment);
		}
		dp = next;
	}
}

/* Preserve the shared handle and its accounting while evicting immutable local
 * pages.  The combine reader reloads and retires one page at a time; spilling
 * must never turn an entire partition into an uncharged private allocation. */
static void
MaybeSpillLocalPartition(ExecCtx &ctx, HashAggPartition &part, uint32_t partition_id)
{
	(void) partition_id;
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || !buffer::YaapBufferOverSoftLimit(state))
		return;
	if (ctx.control == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate spill control missing");
	buffer::YaapSpillStore store(ctx.mcxt);
	bool store_attached = false;
	for (YaapShmemPtr dp = part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(YaapShmemGetAddress(ctx.dsa, dp));
		if (segment == nullptr)
			YaapThrowInternalError("pg_yaap: hash aggregate local spill descriptor missing");
		const YaapShmemPtr next = segment->chain_next_dp;
		if (YaapAtomicRead(&segment->state) !=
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
				store.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
				store_attached = true;
			}
			store_ptr = &store;
		}
		buffer::YaapSpillExtent extent{};
		if (!buffer::YaapSharedSegmentSpill(ctx.dsa, state, handle,
			part.segment_arena_dp, store_ptr, &extent))
		{
			const uint32_t after_st = YaapAtomicReadMembarrier(&segment->state);
			if (after_st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) &&
				after_st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
				after_st != static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED))
				YaapThrowInternalError("pg_yaap: hash aggregate local segment spill failed");
		}
		dp = next;
	}
}

static void
RetireSegmentBackingAfterGrow(ExecCtx &ctx, YaapShmemPtr arena_dp,
							  uint32_t segment_id, uint32_t generation)
{
	auto *state = ResolveBufferState(ctx);
	/* The arena id is encoded in the partition metadata; grow callers use
	 * the old segment's arena and pass it through the dsa pointer below. */
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	if (arena == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate segment arena missing during grow");
	buffer::YaapSegmentHandle handle{arena->arena_id, segment_id, generation};
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, handle);
	if (state == nullptr || segment == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate segment missing during grow");
	if (YaapAtomicRead(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	const bool discard_resident = buffer::YaapBufferOverSoftLimit(state);
	if (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, arena_dp, handle, discard_resident))
		 YaapThrowInternalError("pg_yaap: hash aggregate segment retire during grow failed");
}

/* Append one complete local partition to the stable global segment chain.
 * The writer object is reconstructed from the shared tail on every combine
 * call; only the chain links and row-reference directory are persistent. */
static void
CombineLocalRowsIntoSegmentedGlobal(ExecCtx &ctx,
								 HashAggPartition &global_part,
								 const TupleDataCollection *local_tdc,
								 YaapShmemPtr layout_dp,
								 const TupleDataLayout *layout,
								 HashAggGlobalSinkState *global = nullptr,
								 uint32_t current_part_id = UINT32_MAX,
								 bool src_rows_unique = true)
{
	if (!global_part.segment_backed || local_tdc == nullptr || layout == nullptr)
		YaapThrowInternalError("pg_yaap: invalid segmented global hash aggregate state");
	const uint32_t row_count = YaapAtomicRead(&local_tdc->row_count);
	if (row_count == 0)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		YaapThrowInternalError("pg_yaap: segmented global hash aggregate buffer state missing");
	auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, global_part.segment_desc_dp));
	auto *first = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, global_part.segment_first_desc_dp));
	if (tail == nullptr || first == nullptr || !ShmemPtrIsValid(tail->payload_dp))
		YaapThrowInternalError("pg_yaap: segmented global hash aggregate chain is incomplete");
	auto *tail_store = static_cast<TupleDataCollection *>(
		YaapShmemGetAddress(ctx.dsa, tail->payload_dp));
	if (tail_store == nullptr)
		YaapThrowInternalError("pg_yaap: segmented global hash aggregate tail is missing");

	buffer::YaapSegmentedTdc writer;
	buffer::YaapSegmentedTdcInit(&writer, global_part.segment_arena_dp,
		layout_dp, ExecutionTaskSlot(ctx),
			tail_store->row_width, tail_store->row_capacity, tail_store->heap_capacity,
			0, "hash aggregate global combine");
	/* Keep rotated non-tail pages in SEALED_LOCAL while global_part.aht_dp is
	 * live so arena eviction can never spill a page still probed/mutated by AHT. */
	writer.publish_on_rotate = false;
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
		YaapThrowInternalError("pg_yaap: segmented global hash aggregate AHT missing");
	const bool fast_unique_insert = src_rows_unique && (global_part.segment_row_count == 0);
	const bool fast_single_key = (layout->column_count == 1 &&
		(layout->columns[0].kind == TdcColumnKind::INT32 ||
		 layout->columns[0].kind == TdcColumnKind::INT64));
	const uint64_t null_key_hash = fast_single_key && layout->validity_width > 0
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64_C(0x9e3779b97f4a7c15)))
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
		while (AggregateHashTableNeedsResizeForCount(
			   aht->capacity, static_cast<uint64_t>(global_part.segment_row_count) + batch))
		{
			GrowSegmentedLocalAht(ctx, global_part,
				global_part.segment_row_count, layout);
			aht = ResolveAht(ctx.dsa, global_part.aht_dp);
			if (aht == nullptr)
				YaapThrowInternalError("pg_yaap: segmented global hash aggregate AHT missing after grow");
		}
		AggregateHashTableCombineRowBatchSegmented(aht, ctx.dsa, global_part.segment_arena_dp,
			state, &writer, &global_part.segment_row_count, layout, local_tdc, base, batch,
			hashes.data(), fast_unique_insert);
	}
	global_part.segment_desc_dp = buffer::YaapSharedSegmentResolve(ctx.dsa,
		global_part.segment_arena_dp, writer.active)->self_dp;
	auto *new_tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, global_part.segment_desc_dp));
	global_part.segment_id = new_tail->segment_id;
	global_part.segment_generation = new_tail->generation;
	global_part.tdc_dp = new_tail->payload_dp;
}

static void
SealPublishHashAggGlobalTail(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed || !ShmemPtrIsValid(part.segment_first_desc_dp))
		return;
	for (YaapShmemPtr dp = part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
	{
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, dp));
		if (seg == nullptr)
			YaapThrowInternalError("pg_yaap: segmented global hash aggregate segment descriptor missing");
		const YaapShmemPtr next = seg->chain_next_dp;
		const uint32_t st = YaapAtomicRead(&seg->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			auto *store = static_cast<TupleDataCollection *>(
				YaapShmemGetAddress(ctx.dsa, seg->payload_dp));
			if (store == nullptr)
				YaapThrowInternalError("pg_yaap: segmented global hash aggregate tail store missing");
			const uint32_t heap_used = YaapAtomicRead(&store->heap_used);
			const uint64_t used = offsetof(TupleDataCollection, rows) +
				static_cast<uint64_t>(heap_used > 0 ? store->row_capacity :
					YaapAtomicRead(&store->row_count)) * store->row_width + heap_used;
			if (used > seg->capacity)
				YaapThrowInternalError("pg_yaap: segmented global hash aggregate tail exceeds capacity");
			buffer::YaapSharedSegmentSetUsed(seg, static_cast<uint32_t>(used));
			buffer::YaapSharedSegmentSeal(seg);
			buffer::YaapSharedSegmentPublish(seg);
		}
		else if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL))
		{
			buffer::YaapSharedSegmentPublish(seg);
		}
		dp = next;
	}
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
	for (YaapShmemPtr dp = part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
	{
		if (buffer::YaapBufferResidentBytes(buffer_state) <= limit)
		{
			spilled_all = false;
			break;
		}
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, dp));
		if (segment == nullptr)
			return evicted_any;
		const YaapShmemPtr next = segment->chain_next_dp;
		if (segment == exclude_seg)
		{
			spilled_all = false;
			dp = next;
			continue;
		}
		const uint32_t seg_state = YaapAtomicRead(&segment->state);
		if (seg_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) &&
			YaapAtomicRead(&segment->readers) == 0)
		{
			buffer::YaapSpillStore *spill_ptr = nullptr;
			if (segment->spill_extent.file_name[0] == '\0')
			{
				if (!spill_attached)
				{
					spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
					spill_attached = true;
				}
				spill_ptr = &spill;
			}
			buffer::YaapSpillExtent extent{};
			const buffer::YaapSegmentHandle handle{segment->arena_id,
				segment->segment_id, segment->generation};
			const YaapShmemPtr old_payload_dp = segment->payload_dp;
			if (buffer::YaapSharedSegmentSpill(ctx.dsa, buffer_state, handle,
				part.segment_arena_dp, spill_ptr, &extent))
			{
				if (part.tdc_dp == old_payload_dp)
					part.tdc_dp = kInvalidShmemPtr;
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
		!ShmemPtrIsValid(part.tdc_dp) || ShmemPtrIsValid(part.flat_spill_extent_dp))
		return;
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (tdc == nullptr)
		return;
	const TupleDataLayout *layout = ResolveLayout(ctx.dsa, tdc->layout_dp);
	if (TdcLayoutHasListAgg(layout))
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
	spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
	buffer::YaapSpillExtent extent{};
	if (!buffer::YaapSegmentedTdcSpill(tdc, &spill, &extent))
		return;
	const YaapShmemPtr extent_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(buffer::YaapSpillExtent));
	auto *dst = static_cast<buffer::YaapSpillExtent *>(YaapShmemGetAddress(ctx.dsa, extent_dp));
	*dst = extent;
	part.flat_spill_extent_dp = extent_dp;
	FreeChargedTdc(ctx, part.tdc_dp);
	part.tdc_dp = kInvalidShmemPtr;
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
		HashAggPartition *volatile other = &partitions[p];
		if (only_combine_done && !YaapRwLockTryAcquire(&other->mutex, YaapRwLockMode::EXCLUSIVE))
			continue;
		if (!only_combine_done && p != exclude_part_id &&
			!YaapRwLockTryAcquire(&other->mutex, YaapRwLockMode::EXCLUSIVE))
			continue;
		const volatile bool locked_other = (only_combine_done || p != exclude_part_id);
		RunWithErrorCleanup(
			[&]() {
				if (!other->source_claimed &&
					(!only_combine_done || (other->combine_done && !other->all_spilled)))
				{
					if (other->segment_backed)
					{
						if (SpillHashAggGlobalPartition(ctx, *other, p, target_resident, exclude_seg))
							evicted_any = true;
					}
					else if (only_combine_done)
						SpillHashAggFlatPartition(ctx, *other, p, true, target_resident);
				}
			
					},
			[&]() {
			if (locked_other)
				YaapRwLockRelease(&other->mutex);
					});
		if (locked_other)
			YaapRwLockRelease(&other->mutex);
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
	const volatile uint64_t target = (target_resident == UINT64_MAX)
		? HashAggCombineResidentTarget(buffer_state)
		: target_resident;
	if (buffer::YaapBufferResidentBytes(buffer_state) <= target)
		return;
	if (ctx.control != nullptr)
	{
		if (ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
			buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, buffer_state,
				ctx.control->shared_segment_arena_root);
		if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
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
		ShmemPtrIsValid(global.payload->local_partitions_registry_dp))
	{
		YaapShmemPtr *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
		for (uint32_t p = 0; p < global.partition_count; ++p)
		{
			if (buffer::YaapBufferResidentBytes(buffer_state) <= local_target)
				break;
			if (p == exclude_part_id)
				continue;
			HashAggPartition &other = global.partitions[p];
			if (!YaapRwLockTryAcquire(&other.mutex, YaapRwLockMode::EXCLUSIVE))
				continue;
			RunWithErrorCleanup(
				[&]() {
					if (!other.combine_done)
					{
						for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
						{
							if (buffer::YaapBufferResidentBytes(buffer_state) <= local_target)
								break;
							if (registry == nullptr || !ShmemPtrIsValid(registry[slot]))
								continue;
							auto *parts = static_cast<HashAggPartition *>(
								YaapShmemGetAddress(ctx.dsa, registry[slot]));
							if (parts == nullptr)
								continue;
							if (parts[p].segment_backed)
							{
								SpillLocalPartitionPublishedChain(ctx, parts[p], p, true, local_target);
							}
							else if (ShmemPtrIsValid(parts[p].tdc_dp) &&
								global.layout != nullptr &&
								!HasAnyDistinctAgg(global.layout) &&
								!TdcLayoutHasListAgg(global.layout))
							{
								auto *ltdc = ResolveTdc(ctx.dsa, parts[p].tdc_dp);
								const uint32_t lrows = ltdc != nullptr
									? YaapAtomicRead(&ltdc->row_count) : 0u;
								if (lrows > 0)
								{
									buffer::YaapSpillStore spill(ctx.mcxt);
									spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
									buffer::YaapSpillExtent extent{};
									if (!buffer::YaapSegmentedTdcSpill(ltdc, &spill, &extent))
										YaapThrowInternalError("pg_yaap: hash aggregate uncombined flat local spill failed");
									YaapShmemPtr batch_dp = kInvalidShmemPtr;
									try
									{
										batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
									}
									catch (...)
									{
										RunCleanupNoThrow([&]() {
											spill.DeleteSharedFile(extent.file_name);
										});
										throw;
									}
									auto *batch = static_cast<HashAggSpilledBatch *>(
										YaapShmemGetAddress(ctx.dsa, batch_dp));
									batch->extent = extent;
									batch->row_count = lrows;
									batch->is_distinct = false;
									batch->rows_unique = (parts[p].local_mode != HashAggLocalMode::BYPASS_AHT);
									batch->next_dp = other.local_spill_head_dp;
									other.local_spill_head_dp = batch_dp;
								}
								if (!ShmemPtrIsValid(parts[p].bypass_head_dp))
								{
									ReleasePartitionBacking(ctx, parts[p]);
								}
								else
								{
									if (ShmemPtrIsValid(parts[p].aht_dp))
									{
										DestroyAht(ctx, parts[p].aht_dp);
										parts[p].aht_dp = kInvalidShmemPtr;
									}
									FreeChargedTdc(ctx, parts[p].tdc_dp);
									parts[p].tdc_dp = kInvalidShmemPtr;
								}
							}
						}
					}
				
							},
				[&]() {
				YaapRwLockRelease(&other.mutex);
							});
			YaapRwLockRelease(&other.mutex);
		}
	}
}

static void
ReleaseLocalPartitionArrays(ExecCtx &ctx, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_partitions_registry_dp))
		return;
	auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		if (!ShmemPtrIsValid(registry[slot]))
			continue;
		YaapShmemFree(ctx.dsa, registry[slot]);
		registry[slot] = kInvalidShmemPtr;
	}
}

static constexpr uint32_t kMaxSegmentedAhtCapacity = 1u << 26;

static uint32_t
ChooseCombineAhtCapacity(ExecCtx &ctx, uint64_t expected_rows, uint32_t workers)
{
	uint64_t needed = std::max<uint64_t>(1u, expected_rows);
	needed = needed + (needed >> 2) + 1u;
	uint32_t cap = 32u;
	while (cap < needed && cap < kMaxSegmentedAhtCapacity)
		cap <<= 1;

	if (auto *budget = ResolveBufferState(ctx); budget != nullptr && budget->hard_limit > 0)
	{
		const uint64_t max_bytes = std::max<uint64_t>(
			YaapDsaSafeAllocBytes(AggregateHashTableAllocSize(32u)),
			budget->hard_limit / 4u / std::max<uint64_t>(1u, workers));
		while (cap > 32u && YaapDsaSafeAllocBytes(AggregateHashTableAllocSize(cap)) > max_bytes)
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
	if (old_aht == nullptr || !ShmemPtrIsValid(old_aht->row_refs_dp))
		YaapThrowInternalError("pg_yaap: segmented aggregate AHT cannot grow without row references");
	if (old_aht->capacity >= kMaxSegmentedAhtCapacity)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: segmented aggregate exceeds maximum AHT capacity");
	uint32_t new_capacity = std::max(old_aht->capacity * 2u, target_capacity);
	if (new_capacity > kMaxSegmentedAhtCapacity)
		new_capacity = kMaxSegmentedAhtCapacity;
	YaapShmemPtr new_dp = kInvalidShmemPtr;
	AggregateHashTable *new_aht = nullptr;
	AllocateChargedAht(ctx, new_capacity, kInvalidShmemPtr,
		"segmented aggregate hash table", &new_dp, &new_aht);
	/* Transfer row_refs ownership in O(1) instead of copying every reference. */
	new_aht->row_refs_dp = old_aht->row_refs_dp;
	new_aht->row_ref_capacity = old_aht->row_ref_capacity;
	if (row_count > 0)
	{
		TupleDataCollection row_count_header{};
		YaapAtomicInit(&row_count_header.row_count, row_count);
		AggregateHashTableRehashSegmented(new_aht, ctx.dsa, part.segment_arena_dp,
			&row_count_header, layout);
	}
	old_aht->row_refs_dp = kInvalidShmemPtr;
	old_aht->row_ref_capacity = 0;
	const YaapShmemPtr old_dp = part.aht_dp;
	part.aht_dp = new_dp;
	DestroyAht(ctx, old_dp);
}

static uint32_t
NextTdcRowCapacity(const TupleDataCollection *old_tdc,
                   uint32_t row_width,
                   uint32_t required_heap_bytes,
                   uint32_t incoming_rows)
{
	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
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

}  /* namespace */

void
ReleasePartitionBacking(ExecCtx &ctx, HashAggPartition &part)
{
	auto *state = ResolveBufferState(ctx);
	CleanupPartitionSpillState(ctx, part);
	if (ShmemPtrIsValid(part.aht_dp))
		DestroyAht(ctx, part.aht_dp);
	if (ShmemPtrIsValid(part.tdc_dp) && !part.segment_backed)
	{
		if (TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp))
			FreeAggListBlocksForTdc(ctx.dsa, ResolveLayout(ctx.dsa, tdc->layout_dp), tdc, state);
		FreeChargedTdc(ctx, part.tdc_dp);
	}
	if (part.segment_backed)
	{
		for (YaapShmemPtr desc_dp = part.segment_first_desc_dp;
			 ShmemPtrIsValid(desc_dp);)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				YaapShmemGetAddress(ctx.dsa, desc_dp));
			if (segment == nullptr)
				YaapThrowInternalError("pg_yaap: hash aggregate segment descriptor missing during release");
			const YaapShmemPtr next_dp = segment->chain_next_dp;
			const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
				segment->generation};
			const uint32_t cur_seg_state = YaapAtomicReadMembarrier(&segment->state);
			if (cur_seg_state ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) ||
				segment->generation != handle.generation)
			{
				desc_dp = next_dp;
				continue;
			}
			if ((cur_seg_state ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) ||
				 cur_seg_state ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL)) &&
				ShmemPtrIsValid(segment->payload_dp))
			{
				if (auto *seg_tdc = ResolveTdc(ctx.dsa, segment->payload_dp))
					FreeAggListBlocksForTdc(ctx.dsa,
						ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
			}
			else if (cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
			{
				buffer::YaapSharedSegmentReadLease lease;
				if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, part.segment_arena_dp, handle, &lease))
				{
					auto *seg_tdc = const_cast<TupleDataCollection *>(
						static_cast<const TupleDataCollection *>(lease.data));
					RunWithErrorCleanup(
						[&]() {
							FreeAggListBlocksForTdc(ctx.dsa,
								ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
						},
						[&]() {
							buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
						});
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
				}
			}
			const bool discard_resident = (state == nullptr || buffer::YaapBufferOverSoftLimit(state));
			RetireHashAggSegmentWithRetry(ctx, state, part.segment_arena_dp,
				segment, handle, discard_resident, "hash aggregate partition release segment");
			desc_dp = next_dp;
		}
	}
	part.aht_dp = kInvalidShmemPtr;
	part.tdc_dp = kInvalidShmemPtr;
	part.segment_arena_dp = kInvalidShmemPtr;
	part.segment_arena_id = 0;
	part.segment_first_desc_dp = kInvalidShmemPtr;
	part.segment_desc_dp = kInvalidShmemPtr;
	part.segment_row_count = 0;
	part.segment_backed = false;
	part.combine_done = false;
	part.all_spilled = false;
	part.source_claimed = false;
	part.local_mode = HashAggLocalMode::PREAGGREGATE;
	part.bypass_head_dp = kInvalidShmemPtr;
	part.bypass_tail_dp = kInvalidShmemPtr;
	part.bypass_row_count = 0;
}

uint32_t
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

bool
CanUseSegmentBackedLocalTdc(const TupleDataLayout *layout, uint32_t partition_count)
{
	if (layout == nullptr || layout->column_count == 0 || partition_count == 0)
		return false;
	if (TdcLayoutHasStringAgg(layout) || TdcLayoutHasListAgg(layout))
		return false;
	return true;
}

bool
SegmentBackingFits(const ExecCtx &ctx, const TupleDataLayout *layout,
					 uint32_t row_capacity)
{
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr)
		return false;
	if (ctx.control == nullptr || layout == nullptr || row_capacity == 0 ||
		row_capacity > kMaxSegmentBackedRows ||
		!ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
		return false;
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, row_capacity);
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
		ctx.control->shared_segment_arena_root);
	if (arena != nullptr && required <= arena->segment_size)
		return true;
	if (!ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
		return false;
	arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
		ctx.control->large_shared_segment_arena_root);
	return arena != nullptr && required <= arena->segment_size;
}

bool
TryInitSegmentBackedTdc(ExecCtx &ctx, HashAggPartition &part,
						 YaapShmemPtr layout_dp, const TupleDataLayout *layout,
							 uint32_t partition_count, uint32_t row_capacity,
							 bool allow_wide_worker_strings,
							 bool prefer_large_arena)
{
	if (!CanUseSegmentBackedLocalTdc(layout, partition_count) ||
		ctx.control == nullptr ||
		!ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
		return false;
	if (!allow_wide_worker_strings && TdcLayoutHasAnyString(layout) && EffectiveWorkerCount(ctx) > 4)
		return false;
	while (row_capacity >= 256u && !SegmentBackingFits(ctx, layout, row_capacity))
		row_capacity /= 2u;
	if (row_capacity < 256u || !SegmentBackingFits(ctx, layout, row_capacity))
		return false;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		return false;
	YaapShmemPtr arena_dp = ctx.control->shared_segment_arena_root;
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
	if (arena == nullptr || row_capacity == 0)
		return false;
	uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, row_capacity);
	const uint64_t required_bytes = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	if (required_bytes > arena->segment_size ||
		(prefer_large_arena && ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root)))
	{
		YaapShmemPtr large_dp = ctx.control->large_shared_segment_arena_root;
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
			if (TdcLayoutHasAnyString(layout))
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
		if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
			freed += buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->large_shared_segment_arena_root,
				ctx.control->spill_fileset_ptr(), ctx.mcxt, need);
		if (freed < need && ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
			(void) buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->shared_segment_arena_root,
				ctx.control->spill_fileset_ptr(), ctx.mcxt, need - freed);
	}
	const buffer::YaapSegmentHandle handle = buffer::YaapSharedSegmentArenaAllocate(
		ctx.dsa, state, arena_dp, ExecutionTaskSlot(ctx));
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, handle);
	if (segment == nullptr || arena == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate segment allocation failed");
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

void
SpillLocalPartitionPublishedChain(ExecCtx &ctx, HashAggPartition &part,
								  uint32_t partition_id, bool include_tail,
								  uint64_t target_resident,
								  const buffer::YaapSharedSegmentDesc *exclude_seg)
{
	(void) partition_id;
	if (!part.segment_backed || ctx.control == nullptr)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || buffer::YaapBufferResidentBytes(state) <= target_resident)
		return;
	if (include_tail)
	{
		if (ShmemPtrIsValid(part.aht_dp))
		{
			DestroyAht(ctx, part.aht_dp);
			part.aht_dp = kInvalidShmemPtr;
		}
		PrepareSegmentForRead(ctx, part);
	}
	buffer::YaapSpillStore store(ctx.mcxt);
	bool store_attached = false;
	for (YaapShmemPtr dp = part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
	{
		if (buffer::YaapBufferResidentBytes(state) <= target_resident)
			break;
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(YaapShmemGetAddress(ctx.dsa, dp));
		if (segment == nullptr)
			break;
		const YaapShmemPtr next = segment->chain_next_dp;
		if ((!include_tail && dp == part.segment_desc_dp) || segment == exclude_seg)
		{
			dp = next;
			continue;
		}
		if (YaapAtomicRead(&segment->state) !=
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			YaapAtomicRead(&segment->readers) != 0)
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
				store.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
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

void
SyncSegmentUsed(ExecCtx &ctx, HashAggPartition &part, const TupleDataCollection *tdc)
{
	if (!part.segment_backed || tdc == nullptr)
		return;
	auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, part.segment_desc_dp));
	if (segment == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate segment descriptor missing");
	const uint32_t row_count = YaapAtomicRead(&tdc->row_count);
	const uint32_t heap_used = YaapAtomicRead(&tdc->heap_used);
	const uint64_t used = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(heap_used > 0 ? tdc->row_capacity : row_count) * tdc->row_width +
		heap_used;
	if (used > segment->capacity)
		YaapThrowInternalError("pg_yaap: hash aggregate segment payload exceeds capacity");
	segment->used = static_cast<uint32_t>(used);
}

void
CleanupPartitionSpillState(ExecCtx &ctx, HashAggPartition &part)
{
	while (ShmemPtrIsValid(part.local_spill_head_dp))
	{
		const YaapShmemPtr batch_dp = part.local_spill_head_dp;
		auto *batch = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, batch_dp));
		if (batch == nullptr)
			break;
		const YaapShmemPtr next_dp = batch->next_dp;
		if (ctx.control != nullptr && batch->extent.file_name[0] != '\0')
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
			spill.DeleteSharedFile(batch->extent.file_name);
		}
		YaapShmemFree(ctx.dsa, batch_dp);
		part.local_spill_head_dp = next_dp;
	}
	if (ShmemPtrIsValid(part.flat_spill_extent_dp))
	{
		auto *extent = static_cast<buffer::YaapSpillExtent *>(
			YaapShmemGetAddress(ctx.dsa, part.flat_spill_extent_dp));
		if (extent != nullptr && ctx.control != nullptr && extent->file_name[0] != '\0')
		{
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
			spill.DeleteSharedFile(extent->file_name);
		}
		YaapShmemFree(ctx.dsa, part.flat_spill_extent_dp);
		part.flat_spill_extent_dp = kInvalidShmemPtr;
	}
}

bool
AcquireHashAggSegmentReadOrReload(ExecCtx &ctx,
								  YaapShmemPtr arena_dp,
								  buffer::YaapSharedSegmentDesc *segment,
								  const buffer::YaapSegmentHandle &handle,
								  buffer::YaapSharedSegmentReadLease *lease,
								  const char *err_ctx,
								  HashAggPartition *partitions,
								  uint32_t partition_count,
								  uint32_t current_part_id,
								  HashAggGlobalSinkState *global)
{
	if (segment == nullptr || lease == nullptr)
		YaapThrowInternalError("pg_yaap: %s is missing", err_ctx != nullptr ? err_ctx : "hash aggregate segment");
	if (PipelineCancelRequested(ctx))
		return false;
	auto *buffer_state = ResolveBufferState(ctx);
	const YaapShmemPtr large_arena_dp = ctx.control != nullptr
		? ctx.control->large_shared_segment_arena_root : kInvalidShmemPtr;
	const YaapShmemPtr std_arena_dp = ctx.control != nullptr
		? ctx.control->shared_segment_arena_root : arena_dp;
	YaapSpillFileSet *fileset = ctx.control != nullptr ? ctx.control->spill_fileset_ptr() : nullptr;
	struct CancelSignal {};
	try
	{
		buffer::YaapSegmentAcquireReadOrReload(
			ctx.dsa, buffer_state, arena_dp, large_arena_dp, std_arena_dp,
			fileset, ctx.mcxt, segment, handle, lease,
			[&]() {
				if (PipelineCancelRequested(ctx))
					throw CancelSignal{};
				YaapCheckForInterrupts();
				ctx.PollLeaderWork();
				YaapSleepMicros(100L);
			},
			err_ctx != nullptr ? err_ctx : "hash aggregate segment",
			10000u,
			[&]() -> bool {
				if (buffer_state == nullptr)
					return false;
				if (global != nullptr)
				{
					const uint64_t before = buffer::YaapBufferResidentBytes(buffer_state);
					EvictCompletedGlobalHashAggPartitions(ctx, *global, current_part_id, 0);
					return buffer::YaapBufferResidentBytes(buffer_state) < before;
				}
				if (partitions != nullptr && partition_count > 0)
				{
					return EvictIdleGlobalHashAggSegments(ctx, partitions, partition_count,
						current_part_id, segment, 0, false);
				}
				return false;
			});
		return true;
	}
	catch (const CancelSignal &)
	{
		return false;
	}
}

void
RetireHashAggSegmentWithRetry(ExecCtx &ctx,
							  buffer::YaapBufferSharedState *buffer_state,
							  YaapShmemPtr arena_dp,
							  buffer::YaapSharedSegmentDesc *segment,
							  const buffer::YaapSegmentHandle &handle,
							  bool discard_resident,
							  const char *err_ctx)
{
	const char *label = err_ctx != nullptr ? err_ctx : "hash aggregate segment";
	if (buffer_state == nullptr || segment == nullptr || !ShmemPtrIsValid(arena_dp))
		YaapThrowInternalError("pg_yaap: %s retire state missing", label);
	for (uint32_t attempt = 0; attempt < 10000; ++attempt)
	{
		buffer::YaapSegmentSealPublishIfWritable(segment);
		if (buffer::YaapSharedSegmentRetire(ctx.dsa, buffer_state, arena_dp, handle, discard_resident))
			return;
		const uint32_t st = YaapAtomicReadMembarrier(&segment->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) ||
			segment->generation != handle.generation)
			return;
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING))
		{
			if (!PipelineCancelRequested(ctx))
				YaapCheckForInterrupts();
			ctx.PollLeaderWork();
			YaapSleepMicros(100L);
			continue;
		}
		break;
	}
	YaapThrowInternalError("pg_yaap: %s retire failed", label);
}

void
RetireHashAggGlobalPartition(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate source retire state missing");
	for (YaapShmemPtr desc_dp = part.segment_first_desc_dp;
		 ShmemPtrIsValid(desc_dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, desc_dp));
		if (segment == nullptr)
			YaapThrowInternalError("pg_yaap: hash aggregate source retire descriptor missing");
		const YaapShmemPtr next_dp = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		const uint32_t cur_seg_state = YaapAtomicReadMembarrier(&segment->state);
		if (cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) ||
			segment->generation != handle.generation)
		{
			desc_dp = next_dp;
			continue;
		}
		if ((cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) ||
			 cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL)) &&
			ShmemPtrIsValid(segment->payload_dp))
		{
			if (auto *seg_tdc = ResolveTdc(ctx.dsa, segment->payload_dp))
				FreeAggListBlocksForTdc(ctx.dsa,
					ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
		}
		else if (cur_seg_state ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			buffer::YaapSharedSegmentReadLease lease;
			if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, part.segment_arena_dp, handle, &lease))
			{
				auto *seg_tdc = const_cast<TupleDataCollection *>(
					static_cast<const TupleDataCollection *>(lease.data));
				RunWithErrorCleanup(
					[&]() {
						FreeAggListBlocksForTdc(ctx.dsa,
							ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
					},
					[&]() {
						buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
					});
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
			}
		}
		const bool discard_resident = buffer::YaapBufferOverSoftLimit(state);
		RetireHashAggSegmentWithRetry(ctx, state, part.segment_arena_dp,
			segment, handle, discard_resident, "hash aggregate source retire segment");
		desc_dp = next_dp;
	}
	CleanupPartitionSpillState(ctx, part);
	if (ShmemPtrIsValid(part.aht_dp))
		DestroyAht(ctx, part.aht_dp);
	part.aht_dp = kInvalidShmemPtr;
	part.tdc_dp = kInvalidShmemPtr;
	part.segment_arena_dp = kInvalidShmemPtr;
	part.segment_first_desc_dp = kInvalidShmemPtr;
	part.segment_desc_dp = kInvalidShmemPtr;
	part.segment_backed = false;
	part.combine_done = false;
	part.all_spilled = false;
	part.source_claimed = false;
	part.local_mode = HashAggLocalMode::PREAGGREGATE;
	part.bypass_head_dp = kInvalidShmemPtr;
	part.bypass_tail_dp = kInvalidShmemPtr;
	part.bypass_row_count = 0;
}

void
AllocAhtForTdc(ExecCtx &ctx,
               YaapShmemPtr tdc_dp,
               uint32_t max_groups,
               YaapShmemPtr *out_aht_dp,
               AggregateHashTable **out_aht)
{
	const uint32_t capacity = AggregateHashTableChooseCapacity(max_groups);
	AllocateChargedAht(ctx, capacity, tdc_dp, "aggregate hash table", out_aht_dp, out_aht);
}

void
GrowSegmentedLocalAht(ExecCtx &ctx, HashAggPartition &part,
					 uint32_t row_count, const TupleDataLayout *layout)
{
	GrowSegmentedAhtToCapacity(ctx, part, row_count, layout, 0);
}

void
ResizeAhtForTdc(ExecCtx &ctx,
                YaapShmemPtr tdc_dp,
                TupleDataCollection *tdc,
                const TupleDataLayout *layout,
                YaapShmemPtr *aht_dp,
                uint32_t extra_rows,
                YaapShmemPtr segment_arena_dp)
{
	YaapShmemPtr old_aht_dp = *aht_dp;
	AggregateHashTable *old_aht = ResolveAht(ctx.dsa, *aht_dp);
	if (old_aht == nullptr)
		return;
	const uint64_t total_rows = static_cast<uint64_t>(
		YaapAtomicRead(&tdc->row_count)) + extra_rows;
	if (!AggregateHashTableNeedsResizeForCount(old_aht->capacity, total_rows))
		return;

	if (old_aht->capacity >= kMaxSegmentedAhtCapacity)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: aggregate exceeds maximum AHT capacity");
	uint32_t new_capacity = old_aht->capacity << 1;
	while (AggregateHashTableNeedsResizeForCount(new_capacity, total_rows) &&
		   new_capacity < kMaxSegmentedAhtCapacity)
		new_capacity <<= 1;
	if (new_capacity > kMaxSegmentedAhtCapacity)
		new_capacity = kMaxSegmentedAhtCapacity;
	YaapShmemPtr new_aht_dp = kInvalidShmemPtr;
	AggregateHashTable *new_aht = nullptr;
	AllocateChargedAht(ctx, new_capacity, tdc_dp, "aggregate hash table resize",
		&new_aht_dp, &new_aht);
	if (old_aht->row_refs_dp != kInvalidShmemPtr)
	{
		if (!ShmemPtrIsValid(segment_arena_dp))
			YaapThrowInternalError("pg_yaap: segmented AHT resize missing owning segment arena");
		new_aht->row_refs_dp = old_aht->row_refs_dp;
		new_aht->row_ref_capacity = old_aht->row_ref_capacity;
		AggregateHashTableRehashSegmented(new_aht, ctx.dsa, segment_arena_dp, tdc, layout);
		old_aht->row_refs_dp = kInvalidShmemPtr;
		old_aht->row_ref_capacity = 0;
	}
	else
		AggregateHashTableRehash(new_aht, tdc, layout);
	*aht_dp = new_aht_dp;
	DestroyAht(ctx, old_aht_dp);
}

void
GrowTdcForPartition(ExecCtx &ctx,
                    YaapShmemPtr layout_dp,
                    const TupleDataLayout *layout,
	                    HashAggPartition &part,
	                    uint32_t required_heap_bytes,
	                    uint32_t incoming_rows)
{
	YaapShmemPtr old_tdc_dp = part.tdc_dp;
	YaapShmemPtr old_aht_dp = part.aht_dp;
	const bool old_segment_backed = part.segment_backed;
	const YaapShmemPtr old_segment_arena_dp = part.segment_arena_dp;
	const uint32_t old_segment_id = part.segment_id;
	const uint32_t old_segment_generation = part.segment_generation;
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (old_tdc == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate partition TDC missing");

	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width,
		required_heap_bytes,
		incoming_rows);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	YaapShmemPtr new_tdc_dp = AllocateChargedTdc(ctx,
		new_capacity,
		layout->row_width,
		layout_dp,
		heap_capacity,
		"hash aggregate partition TDC grow");
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);

	if (old_count > 0 && !TdcLayoutHasAnyString(layout) && !TdcLayoutHasStringAgg(layout))
	{
		std::memcpy(TupleDataCollectionGetRow(new_tdc, 0),
			TupleDataCollectionGetRowConst(old_tdc, 0),
			static_cast<size_t>(old_count) * layout->row_width);
		YaapAtomicWrite(&new_tdc->row_count, old_count);
	}
	else
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: hash aggregate TDC grow copy overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(layout, old_tdc, src, new_tdc, dst);
		}
	}

	const uint32_t capacity = AggregateHashTableChooseCapacity(new_capacity);
	YaapShmemPtr new_aht_dp = kInvalidShmemPtr;
	AggregateHashTable *new_aht = nullptr;
	AllocateChargedAht(ctx, capacity, new_tdc_dp, "aggregate partition hash table",
		&new_aht_dp, &new_aht);
	AggregateHashTableRehash(new_aht, new_tdc, layout);
	part.tdc_dp = new_tdc_dp;
	part.aht_dp = new_aht_dp;
	DestroyAht(ctx, old_aht_dp);
	if (old_segment_backed)
	{
		RetireSegmentBackingAfterGrow(ctx, old_segment_arena_dp,
			old_segment_id, old_segment_generation);
		part.segment_arena_dp = kInvalidShmemPtr;
		part.segment_backed = false;
	}
	else
		FreeChargedTdc(ctx, old_tdc_dp);
}

uint64_t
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

uint64_t
ProjectedLocalGrowBytes(const TupleDataLayout *layout,
						const TupleDataCollection *old_tdc,
						uint32_t required_heap_bytes,
						uint32_t incoming_rows,
						bool with_aht)
{
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width, required_heap_bytes, incoming_rows);
	const uint32_t new_heap = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc, new_capacity, required_heap_bytes);
	uint64_t bytes = TupleDataCollectionAllocSize(new_capacity, layout->row_width, new_heap);
	if (with_aht)
	{
		const uint32_t new_aht_cap = AggregateHashTableChooseCapacity(new_capacity);
		bytes += AggregateHashTableAllocSize(new_aht_cap);
	}
	return bytes;
}

void
GrowLocalTdc(ExecCtx &ctx,
             const TupleDataLayout *layout,
             YaapShmemPtr layout_dp,
	             HashAggPartition &part,
	             uint32_t required_heap_bytes,
	             uint32_t incoming_rows)
{
	YaapShmemPtr old_tdc_dp = part.tdc_dp;
	YaapShmemPtr old_aht_dp = part.aht_dp;
	const bool old_segment_backed = part.segment_backed;
	const YaapShmemPtr old_segment_arena_dp = part.segment_arena_dp;
	const uint32_t old_segment_id = part.segment_id;
	const uint32_t old_segment_generation = part.segment_generation;
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
	if (old_tdc == nullptr)
		YaapThrowInternalError("pg_yaap: local hash aggregate partition TDC missing");
	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
	const uint32_t new_capacity = NextTdcRowCapacity(old_tdc,
		layout->row_width,
		required_heap_bytes,
		incoming_rows);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);

	/* When the partition is empty (e.g. immediately after FlushLocalPartitionToGlobal),
	 * release the old TDC/AHT before allocating the larger backing so tight
	 * query memory budgets never double-charge old and new flat buffers. */
	if (old_count == 0)
	{
		part.tdc_dp = kInvalidShmemPtr;
		part.aht_dp = kInvalidShmemPtr;
		if (ShmemPtrIsValid(old_aht_dp))
			DestroyAht(ctx, old_aht_dp);
		if (old_segment_backed)
		{
			RetireSegmentBackingAfterGrow(ctx, old_segment_arena_dp,
				old_segment_id, old_segment_generation);
			part.segment_arena_dp = kInvalidShmemPtr;
			part.segment_backed = false;
		}
		else if (ShmemPtrIsValid(old_tdc_dp))
		{
			FreeChargedTdc(ctx, old_tdc_dp);
		}
		old_tdc_dp = kInvalidShmemPtr;
		old_aht_dp = kInvalidShmemPtr;
		old_tdc = nullptr;
	}

	YaapShmemPtr new_tdc_dp = AllocateChargedTdc(ctx,
		new_capacity,
		layout->row_width,
		layout_dp,
		heap_capacity,
		"local hash aggregate TDC grow");
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);

	if (old_count > 0 && !TdcLayoutHasAnyString(layout) && !TdcLayoutHasStringAgg(layout))
	{
		std::memcpy(TupleDataCollectionGetRow(new_tdc, 0),
			TupleDataCollectionGetRowConst(old_tdc, 0),
			static_cast<size_t>(old_count) * layout->row_width);
		YaapAtomicWrite(&new_tdc->row_count, old_count);
	}
	else if (old_count > 0)
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: local hash aggregate TDC grow copy overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(layout, old_tdc, src, new_tdc, dst);
		}
	}

	part.tdc_dp = new_tdc_dp;
	if (part.local_mode == HashAggLocalMode::BYPASS_AHT)
	{
		part.aht_dp = kInvalidShmemPtr;
		if (ShmemPtrIsValid(old_aht_dp))
			DestroyAht(ctx, old_aht_dp);
	}
	else
	{
		const uint32_t capacity = AggregateHashTableChooseCapacity(new_capacity);
		YaapShmemPtr new_aht_dp = kInvalidShmemPtr;
		AggregateHashTable *new_aht = nullptr;
		AllocateChargedAht(ctx, capacity, new_tdc_dp, "local aggregate hash table",
			&new_aht_dp, &new_aht);
		if (old_count > 0)
			AggregateHashTableRehash(new_aht, new_tdc, layout);
		part.aht_dp = new_aht_dp;
		if (ShmemPtrIsValid(old_aht_dp))
			DestroyAht(ctx, old_aht_dp);
	}
	if (ShmemPtrIsValid(old_tdc_dp))
	{
		if (old_segment_backed)
		{
			RetireSegmentBackingAfterGrow(ctx, old_segment_arena_dp,
				old_segment_id, old_segment_generation);
			part.segment_arena_dp = kInvalidShmemPtr;
			part.segment_backed = false;
		}
		else
			FreeChargedTdc(ctx, old_tdc_dp);
	}
}

void
CopyTdcGroupColumns(const TupleDataLayout *layout,
                    const TupleDataCollection *src_tdc,
                    const uint8_t *src_row,
                    TupleDataCollection *dst_tdc,
                    uint8_t *dst_row)
{
	CopyGroupColumns(layout, src_tdc, src_row, dst_tdc, dst_row, "hash aggregate TDC group copy");
}

void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row, "hash aggregate TDC row copy");
}

}  /* namespace hash_agg_detail */

using namespace hash_agg_detail;

namespace {

/* The scheduler assigns one COMBINE task per global partition.  The legacy
 * leader-partial path also uses this helper, under the partition YaapSharedRwLock. */
static void
CombineTdcIntoGlobal(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, const TupleDataCollection *local_tdc,
	uint32_t partition_id = UINT32_MAX, bool src_rows_unique = true)
{
	if (global_part.segment_backed)
	{
		CombineLocalRowsIntoSegmentedGlobal(ctx, global_part, local_tdc,
			global.layout_dp, global.layout, &global, partition_id, src_rows_unique);
		return;
	}
	const uint32_t count = YaapAtomicRead(&local_tdc->row_count);
	if (count == 0)
		return;
	const bool has_strings = TdcLayoutHasAnyString(global.layout);
	constexpr uint32_t kCombineBatch = 64;
	std::array<uint64_t, kCombineBatch> hashes;

	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
	if (tdc == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate partition TDC missing");
	AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
	if (aht == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate partition AHT missing");
	const bool fast_unique_insert = src_rows_unique && (YaapAtomicRead(&tdc->row_count) == 0);
	const bool fast_single_key = (global.layout->column_count == 1 &&
		(global.layout->columns[0].kind == TdcColumnKind::INT32 ||
		 global.layout->columns[0].kind == TdcColumnKind::INT64));
	const uint64_t null_key_hash = fast_single_key && global.layout->validity_width > 0
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64_C(0x9e3779b97f4a7c15)))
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
		while (static_cast<uint64_t>(YaapAtomicRead(&tdc->row_count)) + batch > tdc->row_capacity ||
			   !TupleDataCollectionHasSpaceForAppend(tdc, req_heap))
		{
			if (partition_id != UINT32_MAX)
				EvictCompletedGlobalHashAggPartitions(ctx, global, partition_id);
			const uint32_t prev_cap = tdc->row_capacity;
			const uint32_t prev_heap = tdc->heap_capacity;
			GrowTdcForPartition(ctx, global.layout_dp, global.layout, global_part, req_heap, batch);
			tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
			aht = ResolveAht(ctx.dsa, global_part.aht_dp);
			if (tdc == nullptr || aht == nullptr)
				YaapThrowInternalError("pg_yaap: hash aggregate partition TDC/AHT missing after grow");
			if (tdc->row_capacity == prev_cap && tdc->heap_capacity == prev_heap)
				YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: hash aggregate flat TDC cannot grow further");
		}
		while (AggregateHashTableNeedsResizeForCount(
			   aht->capacity, static_cast<uint64_t>(YaapAtomicRead(&tdc->row_count)) + batch))
		{
			if (aht->capacity >= kMaxSegmentedAhtCapacity)
				YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: hash aggregate combine exceeds maximum AHT capacity");
			const uint32_t new_capacity = aht->capacity << 1;
			YaapShmemPtr old_aht_dp = global_part.aht_dp;
			YaapShmemPtr new_aht_dp = kInvalidShmemPtr;
			AggregateHashTable *new_aht = nullptr;
			AllocateChargedAht(ctx, new_capacity, global_part.tdc_dp,
				"aggregate combine hash table", &new_aht_dp, &new_aht);
			AggregateHashTableRehash(new_aht, tdc, global.layout);
			global_part.aht_dp = new_aht_dp;
			DestroyAht(ctx, old_aht_dp);
			aht = new_aht;
		}
		AggregateHashTableCombineRowBatchFlat(aht, tdc, global.layout, local_tdc,
			base, batch, hashes.data(), nullptr, fast_unique_insert, ctx.dsa);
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
	const bool has_group_strings = TdcLayoutHasAnyString(global.layout);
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
	while (static_cast<uint64_t>(YaapAtomicRead(&group_tdc->row_count)) + new_count > group_tdc->row_capacity ||
		   !TupleDataCollectionHasSpaceForAppend(group_tdc, req_heap))
	{
		GrowTdcForPartition(ctx, global.layout_dp, global.layout, group_part, req_heap, new_count);
		group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
	}
	ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, global.layout, &group_part.aht_dp, new_count,
		group_part.segment_arena_dp);
	AggregateHashTable *group_aht = ResolveAht(ctx.dsa, group_part.aht_dp);
	const uint32_t mask = group_aht->capacity_mask;
	const uint32_t agg_off = global.layout->aggregates()[distinct_agg_idx].offset;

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
			AggregateHashTablePrefetchGroup(group_aht, static_cast<uint32_t>(gh) & mask);
		}
		for (uint32_t k = 0; k < batch; ++k)
		{
			const uint8_t *src_row = src_rows[k];
			const uint64_t gh = group_hashes[k];
			const bool done = AggregateHashTableProbeOrClaimSlot(
				group_aht,
				gh,
				[&](uint32_t existing_idx) -> bool {
					uint8_t *existing_ptr = TupleDataCollectionGetRow(group_tdc, existing_idx);
					if (!MatchGroupRow(global.layout, src_tdc, src_row, group_tdc, existing_ptr))
						return false;
					int64_t cur = 0;
					std::memcpy(&cur, existing_ptr + agg_off, sizeof(cur));
					cur += 1;
					std::memcpy(existing_ptr + agg_off, &cur, sizeof(cur));
					return true;
				},
				[&](uint32_t slot, uint16_t tag) {
					uint8_t *new_row = nullptr;
					const uint32_t new_idx = TupleDataCollectionAppendRow(group_tdc, &new_row);
					if (new_idx == TDC_INVALID_ROW_INDEX)
						YaapThrowInternalError("pg_yaap: global distinct group TDC full");
					CopyTdcGroupColumns(global.layout, src_tdc, src_row, group_tdc, new_row);
					int64_t one = 1;
					std::memcpy(new_row + agg_off, &one, sizeof(one));
					AggregateHashTableSetSlot(group_aht, slot, tag, new_idx);
				});
			if (!done)
				YaapThrowInternalError("pg_yaap: global distinct group AHT full (capacity=%u)", group_aht->capacity);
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
	const uint32_t count = YaapAtomicRead(&local_distinct_tdc->row_count);
	if (count == 0)
		return;

	uint16_t distinct_agg_idx = UINT16_MAX;
	(void) IsSingleCountDistinctFastPath(global.layout, &distinct_agg_idx);
	const bool keyed = (global.layout->column_count > 0);
	const bool has_strings = TdcLayoutHasAnyString(global.distinct_layout);
	HashAggPartition &distinct_part = global.distinct_partitions[part_idx];
	TupleDataCollection *distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
	AggregateHashTable *distinct_aht = ResolveAht(ctx.dsa, distinct_part.aht_dp);
	if (distinct_tdc == nullptr || distinct_aht == nullptr)
		YaapThrowInternalError("pg_yaap: global distinct partition missing");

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
		while (static_cast<uint64_t>(YaapAtomicRead(&distinct_tdc->row_count)) + batch > distinct_tdc->row_capacity ||
			   !TupleDataCollectionHasSpaceForAppend(distinct_tdc, req_heap))
		{
			GrowTdcForPartition(ctx, global.distinct_layout_dp, global.distinct_layout,
				distinct_part, req_heap, batch);
			distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
			distinct_aht = ResolveAht(ctx.dsa, distinct_part.aht_dp);
		}
		while (AggregateHashTableNeedsResizeForCount(
			   distinct_aht->capacity, static_cast<uint64_t>(YaapAtomicRead(&distinct_tdc->row_count)) + batch))
		{
			ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc, global.distinct_layout,
				&distinct_part.aht_dp, batch, distinct_part.segment_arena_dp);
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

template <typename EmitTdcFn>
static void
ForEachLocalPartitionTdc(ExecCtx &ctx, HashAggGlobalSinkState &global,
						 HashAggPartition &local_part, uint32_t partition_id,
						 EmitTdcFn &&emit_tdc)
{
	if (!local_part.segment_backed)
	{
		const auto *tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
		if (tdc != nullptr)
			emit_tdc(tdc, local_part.local_mode != HashAggLocalMode::BYPASS_AHT);
		for (YaapShmemPtr bdp = local_part.bypass_head_dp; ShmemPtrIsValid(bdp);)
		{
			auto *block = static_cast<const HashAggBypassBlock *>(YaapShmemGetAddress(ctx.dsa, bdp));
			if (block == nullptr)
				break;
			if (YaapAtomicRead(&block->tdc.row_count) > 0)
				emit_tdc(&block->tdc, false);
			bdp = block->next_dp;
		}
		ReleasePartitionBacking(ctx, local_part);
		return;
	}
	/* Destroy the local AHT before publishing any segment on the chain so no
	 * live AHT ever references a PUBLISHED/evictable segment. */
	if (ShmemPtrIsValid(local_part.aht_dp))
		DestroyAht(ctx, local_part.aht_dp);
	local_part.aht_dp = kInvalidShmemPtr;
	PrepareSegmentForRead(ctx, local_part);
	MaybeSpillLocalPartition(ctx, local_part, partition_id);
	auto *buffer_state = ResolveBufferState(ctx);
	const uint32_t current_part_id = partition_id & global.payload->partition_mask;
	while (ShmemPtrIsValid(local_part.segment_first_desc_dp))
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, local_part.segment_first_desc_dp));
		if (segment == nullptr)
			YaapThrowInternalError("pg_yaap: local hash aggregate segment chain missing");
		const YaapShmemPtr next = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		buffer::YaapSharedSegmentReadLease lease;
		if (!AcquireHashAggSegmentReadOrReload(
				ctx, local_part.segment_arena_dp, segment, handle, &lease,
				"local hash aggregate segment",
				global.partitions, global.partition_count,
				current_part_id, &global))
			break;
		struct SegmentLeaseGuard
		{
			YaapShmemArea *dsa;
			YaapShmemPtr arena_dp;
			buffer::YaapSharedSegmentReadLease *lease;
			~SegmentLeaseGuard() noexcept
			{
				if (lease != nullptr)
				{
					RunCleanupNoThrow([&]() {
						buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, lease);
					});
				}
			}
		} lease_guard{ctx.dsa, local_part.segment_arena_dp, &lease};
		emit_tdc(static_cast<const TupleDataCollection *>(lease.data), true);
		buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local_part.segment_arena_dp, &lease);
		lease_guard.lease = nullptr;
		local_part.segment_first_desc_dp = next;
		const bool discard_resident = (buffer_state == nullptr || buffer::YaapBufferOverSoftLimit(buffer_state));
		RetireHashAggSegmentWithRetry(ctx, buffer_state, local_part.segment_arena_dp,
			segment, handle, discard_resident, "local hash aggregate consumed segment");
	}
	ReleasePartitionBacking(ctx, local_part);
}

static void
CombineLocalPartition(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, HashAggPartition &local_part, uint32_t partition_id)
{
	ForEachLocalPartitionTdc(ctx, global, local_part, partition_id,
		[&](const TupleDataCollection *tdc, bool rows_unique) {
			CombineTdcIntoGlobal(ctx, global, global_part, tdc, partition_id, rows_unique);
		});
}

static void
CombineOneSpilledBatch(ExecCtx &ctx, HashAggGlobalSinkState &global,
					   HashAggPartition &global_part, uint32_t partition_id,
					   const buffer::YaapSpillExtent &extent, bool batch_distinct,
					   bool rows_unique)
{
	if (ctx.control == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate combine missing spill control");
	ScopedHostMemoryContext batch_mcxt =
		ScopedHostMemoryContext::Create(
			ctx.mcxt, "HashAggSpilledBatchReload");
	buffer::YaapSpillStore spill(batch_mcxt.get());
	spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
	TupleDataCollection *reloaded = buffer::YaapSegmentedTdcReload(
		extent, &spill, batch_mcxt.get(),
		batch_distinct ? global.distinct_layout_dp : global.layout_dp);
	spill.DeleteSharedFile(extent.file_name);
	if (reloaded != nullptr)
	{
		if (batch_distinct)
			CombineDistinctTdcIntoGlobal(ctx, global, partition_id, reloaded);
		else
			CombineTdcIntoGlobal(ctx, global, global_part, reloaded, partition_id, rows_unique);
	}
	spill.Close();
}

static constexpr uint32_t kMaxAggSubPartDepth = 4u;
static constexpr uint32_t kMinAggSubPartRows = 4096u;
static constexpr uint32_t kMaxAggSubPartFanout = 16u;

static inline uint64_t
MixAggSubPartHash(uint64_t h, uint32_t depth) noexcept
{
	uint64_t z = h ^ (UINT64_C(0x9e3779b97f4a7c15) * (static_cast<uint64_t>(depth) + 1u));
	z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
	z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
	return z ^ (z >> 31);
}

struct AggSubPartBucket
{
	TupleDataCollection *stage = nullptr;
	uint32_t row_count = 0;
	uint64_t total_bytes = 0;
	PgVector<buffer::YaapSpillExtent> extents;

	explicit AggSubPartBucket(YaapMemoryContext mcxt)
		: extents(PgMemoryContextAllocator<buffer::YaapSpillExtent>(mcxt)) {}
};

static uint64_t
ComputeAggCombineBudgetBytes(const ExecCtx &ctx)
{
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr || budget->hard_limit == 0)
		return UINT64_MAX;
	const uint64_t workers = std::max<uint64_t>(1u, EffectiveWorkerCount(ctx));
	/* Keep each leaf sub-partition comfortably below hard_limit / (6 * workers)
	 * so concurrent worker combines, TDC doubling, and power-of-two DSA rounding
	 * stay well within query memory_limit. */
	return std::max<uint64_t>(512ULL << 10, (budget->hard_limit / 6u) / workers);
}

static uint64_t
EstimateAggPartitionCombineBytes(const TupleDataLayout *layout,
								 uint64_t total_rows,
								 uint64_t raw_payload_bytes)
{
	if (layout == nullptr || total_rows == 0)
		return 0;
	const uint32_t est_rows = static_cast<uint32_t>(
		std::min<uint64_t>(total_rows, kMaxSegmentedAhtCapacity));
	const uint32_t est_cap = AggregateHashTableChooseCapacity(est_rows);
	const uint64_t aht_bytes = YaapDsaSafeAllocBytes(AggregateHashTableAllocSize(est_cap)) +
		static_cast<uint64_t>(est_rows) * sizeof(buffer::YaapSegmentRowRef);
	const uint64_t min_row_bytes = static_cast<uint64_t>(total_rows) * layout->row_width;
	return std::max(raw_payload_bytes, min_row_bytes) + aht_bytes;
}

static void
FlushAggSubPartBucket(AggSubPartBucket &bucket,
					  buffer::YaapSpillStore &spill,
					  YaapMemoryContext level_mcxt)
{
	if (bucket.stage == nullptr)
		return;
	const uint32_t rows = YaapAtomicRead(&bucket.stage->row_count);
	if (rows == 0)
		return;
	ScopedHostMemoryContextSwitch sw(level_mcxt);
	buffer::YaapSpillExtent extent{};
	if (!buffer::YaapSegmentedTdcSpill(bucket.stage, &spill, &extent))
		YaapThrowInternalError("pg_yaap: hash aggregate sub-partition spill failed");
	bucket.extents.push_back(extent);
	bucket.row_count += rows;
	bucket.total_bytes += extent.bytes;
	YaapAtomicWrite(&bucket.stage->row_count, 0);
	YaapAtomicWrite(&bucket.stage->heap_used, 0);
}

static void
RouteTdcToAggSubPartBuckets(const TupleDataLayout *layout,
							YaapShmemPtr layout_dp,
							const TupleDataCollection *src_tdc,
							PgVector<AggSubPartBucket> &buckets,
							uint32_t bucket_mask,
							uint32_t depth,
							buffer::YaapSpillStore &spill,
							YaapMemoryContext level_mcxt)
{
	if (src_tdc == nullptr)
		return;
	const uint32_t count = YaapAtomicRead(&src_tdc->row_count);
	const bool has_strings = TdcLayoutHasAnyString(layout);
	for (uint32_t i = 0; i < count; ++i)
	{
		const uint8_t *src_row = TupleDataCollectionGetRowConst(src_tdc, i);
		const uint64_t h = MixAggSubPartHash(HashGroupRow(layout, src_tdc, src_row), depth);
		AggSubPartBucket &bucket = buckets[static_cast<uint32_t>(h) & bucket_mask];
		const uint32_t req_heap = has_strings
			? TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row)
			: 0u;
		TupleDataCollection *stage = bucket.stage;
		if (req_heap > stage->heap_capacity)
		{
			FlushAggSubPartBucket(bucket, spill, level_mcxt);
			ScopedHostMemoryContext row_mcxt =
				ScopedHostMemoryContext::Create(
					level_mcxt, "HashAggSubPartOversizedRow");
			const uint64_t sz = TupleDataCollectionAllocSize(1u, layout->row_width, req_heap);
			auto *single = ([&]() {
				const uint32_t flags = kHostAllocZero | ((sz > kYaapMaxStandardAllocBytes) ? kHostAllocHuge : 0);
				return static_cast<TupleDataCollection *>(
					YaapMcxtAlloc(row_mcxt.get(), sz, flags));
			})();
			TupleDataCollectionInit(single, 1u, layout->row_width, layout_dp, req_heap);
			uint8_t *dst = nullptr;
			if (TupleDataCollectionAppendRow(single, &dst) == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: hash aggregate oversized sub-partition row append failed");
			CopyTdcRow(layout, src_tdc, src_row, single, dst);
			ScopedHostMemoryContextSwitch sw(level_mcxt);
			buffer::YaapSpillExtent extent{};
			if (!buffer::YaapSegmentedTdcSpill(single, &spill, &extent))
				YaapThrowInternalError("pg_yaap: hash aggregate oversized sub-partition row spill failed");
			bucket.extents.push_back(extent);
			bucket.row_count += 1u;
			bucket.total_bytes += extent.bytes;
			continue;
		}
		if (YaapAtomicRead(&stage->row_count) >= stage->row_capacity ||
			(has_strings && !TupleDataCollectionHasSpaceForAppend(stage, req_heap)))
			FlushAggSubPartBucket(bucket, spill, level_mcxt);
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(stage, &dst) == TDC_INVALID_ROW_INDEX)
			YaapThrowInternalError("pg_yaap: hash aggregate sub-partition staging overflow");
		CopyTdcRow(layout, src_tdc, src_row, stage, dst);
	}
}

static void
CombineSubPartExtentsLeaf(ExecCtx &ctx,
						  HashAggGlobalSinkState &global,
						  HashAggPartition &global_part,
						  uint32_t partition_id,
						  buffer::YaapSegmentedTdc &global_writer,
						  const AggSubPartBucket &bucket,
						  buffer::YaapSpillStore &level_spill)
{
	EvictCompletedGlobalHashAggPartitions(ctx, global, partition_id);
	struct ScopedTmpPart {
		ExecCtx &ctx;
		HashAggPartition part{};
		~ScopedTmpPart() {
			try { ReleasePartitionBacking(ctx, part); } catch (...) {}
		}
	} tmp{ctx};
	YaapRwLockInit(&tmp.part.mutex);

	const bool has_strings = TdcLayoutHasAnyString(global.layout);
	const uint32_t init_rows = std::max<uint32_t>(16u,
		std::min<uint32_t>(bucket.row_count, 65536u));
	uint32_t init_heap = 0;
	if (has_strings)
	{
		const uint64_t row_bytes = static_cast<uint64_t>(bucket.row_count) * global.layout->row_width;
		const uint64_t est_heap = bucket.total_bytes > row_bytes ? (bucket.total_bytes - row_bytes) : 0u;
		const uint64_t default_heap = TupleDataCollectionDefaultHeapCapacity(global.layout, init_rows);
		const uint64_t scaled_heap = est_heap + std::max<uint64_t>(est_heap / 8u, 16ULL << 10);
		init_heap = static_cast<uint32_t>(std::min<uint64_t>(
			std::max<uint64_t>(scaled_heap, 16ULL << 10),
			std::max<uint64_t>(default_heap, 16ULL << 10)));
	}
	tmp.part.tdc_dp = AllocateChargedTdc(ctx, init_rows, global.layout->row_width,
		global.layout_dp, init_heap, "hash aggregate sub-partition TDC");
	AggregateHashTable *tmp_aht = nullptr;
	AllocAhtForTdc(ctx, tmp.part.tdc_dp, init_rows, &tmp.part.aht_dp, &tmp_aht);

	for (size_t i = 0; i < bucket.extents.size(); ++i)
	{
		if (PipelineCancelRequestedEvery(ctx, static_cast<uint32_t>(i)))
			return;
		ScopedHostMemoryContext batch_mcxt =
			ScopedHostMemoryContext::Create(
				ctx.mcxt, "HashAggSubPartLeafReload");
		TupleDataCollection *reloaded = buffer::YaapSegmentedTdcReload(
			bucket.extents[i], &level_spill, batch_mcxt.get(), global.layout_dp);
		if (reloaded != nullptr)
			CombineTdcIntoGlobal(ctx, global, tmp.part, reloaded, partition_id, false);
	}
	if (ShmemPtrIsValid(tmp.part.aht_dp))
	{
		DestroyAht(ctx, tmp.part.aht_dp);
		tmp.part.aht_dp = kInvalidShmemPtr;
	}

	const auto *final_tdc = ResolveTdc(ctx.dsa, tmp.part.tdc_dp);
	const uint32_t out_rows = final_tdc != nullptr
		? YaapAtomicRead(&final_tdc->row_count)
		: 0u;
	if (out_rows > 0)
	{
		auto *state = ResolveBufferState(ctx);
		buffer::YaapSegmentedTdcSpillRetryOptions opts;
		opts.spill_fileset = ctx.control->spill_fileset_ptr();
		opts.mcxt = ctx.mcxt;
		opts.file_prefix_tag = "hash_agg_subpart";
		opts.rotate_policy = buffer::YaapSegmentedTdcRotatePolicy::SINGLE_ON_SOFT_LIMIT;
		opts.large_arena_dp = ctx.control->large_shared_segment_arena_root;
		opts.std_arena_dp = ctx.control->shared_segment_arena_root;
		opts.oom_err_msg = "hash aggregate sub-partition global append exceeded memory limit";
		opts.on_oom_reclaim = [&]() {
			EvictCompletedGlobalHashAggPartitions(ctx, global, partition_id);
		};
		for (uint32_t i = 0; i < out_rows; ++i)
		{
			const uint8_t *src_row = TupleDataCollectionGetRowConst(final_tdc, i);
			const uint32_t req_heap = has_strings
				? TupleDataCollectionRequiredHeapBytesForRow(global.layout, final_tdc, src_row)
				: 0u;
			buffer::YaapSegmentedRowHandle handle{};
			TupleDataCollection *store = nullptr;
			uint8_t *dst_row = nullptr;
			buffer::YaapSegmentedTdcAppendWithSpillRetry(ctx.dsa, state, &global_writer,
				req_heap, opts, &handle, &store, &dst_row);
			CopyTdcRow(global.layout, final_tdc, src_row, store, dst_row);
		}
		if (auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				global_part.segment_arena_dp, global_writer.active);
			tail != nullptr)
		{
			global_part.segment_desc_dp = tail->self_dp;
			global_part.tdc_dp = tail->payload_dp;
			global_part.segment_row_count = global_writer.row_count;
			global_part.all_spilled = false;
		}
	}
	ReleasePartitionBacking(ctx, tmp.part);

	const uint64_t target = HashAggCombineResidentTarget(ResolveBufferState(ctx));
	auto *tail_seg = buffer::YaapSharedSegmentResolve(ctx.dsa,
		global_part.segment_arena_dp, global_writer.active);
	SpillHashAggGlobalPartition(ctx, global_part, partition_id, target, tail_seg);
	EvictCompletedGlobalHashAggPartitions(ctx, global, partition_id);
}

static void
SplitAndCombineAggSubPartitions(ExecCtx &ctx,
								HashAggGlobalSinkState &global,
								HashAggPartition &global_part,
								uint32_t partition_id,
								buffer::YaapSegmentedTdc &global_writer,
								uint32_t depth,
								uint64_t combine_budget,
								const AggSubPartBucket *parent_bucket,
								buffer::YaapSpillStore *parent_spill,
								YaapShmemPtr *registry,
								bool *cancelled)
{
	const uint32_t fanout = (combine_budget < (4ULL << 20)) ? 8u : kMaxAggSubPartFanout;
	const uint32_t bucket_mask = fanout - 1u;
	ScopedHostMemoryContext level_mcxt =
		ScopedHostMemoryContext::Create(
			ctx.mcxt, "HashAggSubPartLevel");
	/* Private local spill file per recursion level: write-all during routing,
	 * then read-only while draining buckets; auto-closed & unlinked on exit. */
	buffer::YaapSpillStore level_spill(level_mcxt.get());
	PgVector<AggSubPartBucket> buckets(
		(PgMemoryContextAllocator<AggSubPartBucket>(level_mcxt.get())));
	buckets.reserve(fanout);

	const uint64_t per_stage_target = std::min<uint64_t>(
		128ULL << 10,
		std::max<uint64_t>(32ULL << 10, combine_budget / (static_cast<uint64_t>(fanout) * 4u)));
	const uint32_t per_row_est = std::max<uint32_t>(1u,
		global.layout->row_width + TupleDataCollectionDefaultHeapCapacity(global.layout, 1u));
	const uint32_t stage_rows = static_cast<uint32_t>(
		std::clamp<uint64_t>(per_stage_target / per_row_est, 16u, 1024u));
	const uint32_t stage_heap = TupleDataCollectionDefaultHeapCapacity(global.layout, stage_rows);
	const size_t stage_alloc = TupleDataCollectionAllocSize(
		stage_rows, global.layout->row_width, stage_heap);
	for (uint32_t b = 0; b < fanout; ++b)
	{
		buckets.emplace_back(level_mcxt.get());
		buckets.back().stage = ([&]() {
			const uint32_t flags = kHostAllocZero | ((stage_alloc > kYaapMaxStandardAllocBytes) ? kHostAllocHuge : 0);
			return static_cast<TupleDataCollection *>(
				YaapMcxtAlloc(level_mcxt.get(), stage_alloc, flags));
		})();
		TupleDataCollectionInit(buckets.back().stage, stage_rows, global.layout->row_width,
			global.layout_dp, stage_heap);
	}

	auto route_tdc = [&](const TupleDataCollection *src_tdc) {
		RouteTdcToAggSubPartBuckets(global.layout, global.layout_dp, src_tdc,
			buckets, bucket_mask, depth, level_spill, level_mcxt.get());
	};

	if (parent_bucket != nullptr)
	{
		for (size_t i = 0; i < parent_bucket->extents.size(); ++i)
		{
			if (PipelineCancelRequestedEvery(ctx, static_cast<uint32_t>(i)))
			{
				*cancelled = true;
				return;
			}
			ScopedHostMemoryContext batch_mcxt =
				ScopedHostMemoryContext::Create(
					level_mcxt.get(), "HashAggSubPartSplitReload");
			TupleDataCollection *reloaded = buffer::YaapSegmentedTdcReload(
				parent_bucket->extents[i], parent_spill, batch_mcxt.get(), global.layout_dp);
			if (reloaded != nullptr)
				route_tdc(reloaded);
		}
	}
	else
	{
		buffer::YaapSpillStore input_spill(level_mcxt.get());
		input_spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
		while (ShmemPtrIsValid(global_part.local_spill_head_dp))
		{
			if (PipelineCancelRequested(ctx))
			{
				*cancelled = true;
				return;
			}
			const YaapShmemPtr batch_dp = global_part.local_spill_head_dp;
			auto *batch = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, batch_dp));
			if (batch == nullptr)
			{
				global_part.local_spill_head_dp = kInvalidShmemPtr;
				break;
			}
			const buffer::YaapSpillExtent extent = batch->extent;
			global_part.local_spill_head_dp = batch->next_dp;
			YaapShmemFree(ctx.dsa, batch_dp);

			ScopedHostMemoryContext batch_mcxt =
				ScopedHostMemoryContext::Create(
					level_mcxt.get(), "HashAggSubPartInputReload");
			TupleDataCollection *reloaded = buffer::YaapSegmentedTdcReload(
				extent, &input_spill, batch_mcxt.get(), global.layout_dp);
			input_spill.DeleteSharedFile(extent.file_name);
			if (reloaded != nullptr)
				route_tdc(reloaded);
		}
		input_spill.Close();
		for (uint32_t slot = 0; !*cancelled && slot < global.payload->local_state_slot_count; ++slot)
		{
			if (PipelineCancelRequestedEvery(ctx, slot))
			{
				*cancelled = true;
				return;
			}
			if (!ShmemPtrIsValid(registry[slot]))
				continue;
			auto *parts = static_cast<HashAggPartition *>(YaapShmemGetAddress(ctx.dsa, registry[slot]));
			ForEachLocalPartitionTdc(ctx, global, parts[partition_id], partition_id,
				[&](const TupleDataCollection *tdc, bool) { route_tdc(tdc); });
		}
	}
	if (*cancelled)
		return;

	uint32_t non_empty = 0;
	for (uint32_t b = 0; b < fanout; ++b)
	{
		FlushAggSubPartBucket(buckets[b], level_spill, level_mcxt.get());
		if (buckets[b].row_count > 0)
			++non_empty;
	}
	for (uint32_t b = 0; b < fanout && !*cancelled; ++b)
	{
		if (buckets[b].row_count == 0)
			continue;
		const uint64_t est = EstimateAggPartitionCombineBytes(global.layout,
			buckets[b].row_count, buckets[b].total_bytes);
		if (non_empty <= 1u || est <= combine_budget ||
			depth + 1u >= kMaxAggSubPartDepth || buckets[b].row_count < kMinAggSubPartRows)
		{
			CombineSubPartExtentsLeaf(ctx, global, global_part, partition_id,
				global_writer, buckets[b], level_spill);
		}
		else
		{
			SplitAndCombineAggSubPartitions(ctx, global, global_part, partition_id,
				global_writer, depth + 1u, combine_budget, &buckets[b], &level_spill,
				nullptr, cancelled);
		}
	}
	level_spill.Close();
}

static bool
CombinePartitionViaSubPartitions(ExecCtx &ctx,
								 HashAggGlobalSinkState &global,
								 HashAggPartition &global_part,
								 uint32_t partition_id,
								 YaapShmemPtr *registry,
								 uint64_t combine_budget)
{
	if (!global_part.segment_backed || global_part.segment_row_count != 0 ||
		ctx.control == nullptr || TdcLayoutHasListAgg(global.layout))
		return false;

	if (ShmemPtrIsValid(global_part.aht_dp))
	{
		DestroyAht(ctx, global_part.aht_dp);
		global_part.aht_dp = kInvalidShmemPtr;
	}

	auto *first = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, global_part.segment_first_desc_dp));
	auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, global_part.segment_desc_dp));
	if (first == nullptr || tail == nullptr || !ShmemPtrIsValid(tail->payload_dp))
		YaapThrowInternalError("pg_yaap: hash aggregate sub-partition global segment chain missing");
	auto *tail_store = static_cast<TupleDataCollection *>(
		YaapShmemGetAddress(ctx.dsa, tail->payload_dp));
	buffer::YaapSegmentedTdc global_writer;
	buffer::YaapSegmentedTdcInit(&global_writer, global_part.segment_arena_dp,
		global.layout_dp, ExecutionTaskSlot(ctx),
		tail_store->row_width, tail_store->row_capacity, tail_store->heap_capacity,
		0, "hash aggregate global sub-partition");
	global_writer.first = buffer::YaapSegmentHandle{first->arena_id, first->segment_id, first->generation};
	global_writer.active = buffer::YaapSegmentHandle{tail->arena_id, tail->segment_id, tail->generation};
	global_writer.segment_count = 1;
	global_writer.row_count = 0;

	bool cancelled = false;
	SplitAndCombineAggSubPartitions(ctx, global, global_part, partition_id,
		global_writer, 0u, combine_budget, nullptr, nullptr, registry, &cancelled);
	return cancelled;
}

}  /* namespace */

namespace hash_agg_detail {
void
FlushLocalPartitionToGlobal(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx,
                            uint64_t budget_bytes)
{
	HashAggPartition &local_part = local.local_partitions[part_idx];
	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
	AggregateHashTable *aht = ResolveAht(ctx.dsa, local_part.aht_dp);
	if (tdc == nullptr || (local_part.local_mode != HashAggLocalMode::BYPASS_AHT && aht == nullptr))
		return;
	const uint32_t prev_rows = YaapAtomicRead(&tdc->row_count);
	if (prev_rows == 0)
		return;

	const bool distinct_local_mode = IsSingleCountDistinctFastPath(local.layout);
	const bool rows_unique = local_part.local_mode != HashAggLocalMode::BYPASS_AHT;
	const TupleDataLayout *local_layout = distinct_local_mode ? local.distinct_layout : local.layout;
	const YaapShmemPtr local_layout_dp = distinct_local_mode ? global.distinct_layout_dp : global.layout_dp;

	const uint32_t global_idx = part_idx & global.payload->partition_mask;
	HashAggPartition &global_part = global.partitions[global_idx];
	if (ctx.control != nullptr && !TdcLayoutHasListAgg(local_layout))
	{
		buffer::YaapSpillStore spill(ctx.mcxt);
		char prefix[96];
		const uint64_t seq = ++local.spill_seq;
		std::snprintf(prefix, sizeof(prefix), "pg_yaap_lflush_%u_%u_%llu",
			static_cast<unsigned>(GetExecHostRuntimeOps().current_process_pid()), part_idx,
			static_cast<unsigned long long>(seq));
		spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
		buffer::YaapSpillExtent extent{};
		if (!buffer::YaapSegmentedTdcSpill(tdc, &spill, &extent))
			YaapThrowInternalError("pg_yaap: hash aggregate local flush spill failed");
		const YaapShmemPtr batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
		auto *batch = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, batch_dp));
		batch->extent = extent;
		batch->row_count = prev_rows;
		batch->is_distinct = distinct_local_mode;
		batch->rows_unique = rows_unique;
		YaapRwLockAcquireTraced(&global_part.mutex, YaapRwLockMode::EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
		batch->next_dp = global_part.local_spill_head_dp;
		global_part.local_spill_head_dp = batch_dp;
		YaapRwLockRelease(&global_part.mutex);
	}
	else
	{
		YaapRwLockAcquireTraced(&global_part.mutex, YaapRwLockMode::EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
		RunWithErrorCleanup(
			[&]() {
				if (distinct_local_mode)
					CombineDistinctTdcIntoGlobal(ctx, global, global_idx, tdc);
				else
					CombineTdcIntoGlobal(ctx, global, global_part, tdc, global_idx, rows_unique);
			
					},
			[&]() {
			YaapRwLockRelease(&global_part.mutex);
					});
		YaapRwLockRelease(&global_part.mutex);
	}

	const uint64_t current_bytes =
		TupleDataCollectionAllocSize(tdc->row_capacity, tdc->row_width, tdc->heap_capacity) +
		(aht != nullptr ? AggregateHashTableAllocSize(aht->capacity) : 0ULL);
	if (current_bytes <= budget_bytes)
	{
		/* Clear previously used row slots because flat TDC aggregate states
		 * (COUNT/SUM/AVG) assume zero-initialized backing on append. */
		FreeAggListBlocksForTdc(ctx.dsa, local_layout, tdc, ResolveBufferState(ctx));
		std::memset(tdc->rows, 0, static_cast<size_t>(prev_rows) * tdc->row_width);
		YaapAtomicWrite(&tdc->row_count, 0);
		YaapAtomicWrite(&tdc->heap_used, 0);
		if (aht != nullptr)
			AggregateHashTableInit(aht, aht->capacity, local_part.tdc_dp);
		return;
	}

	/* An oversized local partition (e.g. a single large string batch) must
	 * release its surplus DSA instead of keeping it pinned across workers. */
	const HashAggLocalMode keep_mode = local_part.local_mode == HashAggLocalMode::BYPASS_AHT
		? HashAggLocalMode::BYPASS_AHT
		: HashAggLocalMode::PREAGGREGATE;
	ReleasePartitionBacking(ctx, local_part);
	local_part.local_mode = keep_mode;
	const uint32_t init_rows = local.initial_partition_rows > 0
		? local.initial_partition_rows : 256u;
	const uint32_t init_heap = TupleDataCollectionDefaultHeapCapacity(local_layout, init_rows);
	local_part.tdc_dp = AllocateChargedTdc(ctx, init_rows,
		local_layout->row_width, local_layout_dp, init_heap,
		"local hash aggregate fresh TDC");
	if (keep_mode != HashAggLocalMode::BYPASS_AHT)
	{
		AggregateHashTable *fresh_aht = nullptr;
		AllocAhtForTdc(ctx, local_part.tdc_dp, init_rows, &local_part.aht_dp, &fresh_aht);
	}
}

void
FlushWorkerLocalPartitionsUnderPressure(ExecCtx &ctx,
                                        HashAggGlobalSinkState &global,
                                        HashAggLocalSinkState &local,
                                        uint32_t exclude_part_idx,
                                        uint64_t target_resident,
                                        uint64_t local_flush_budget,
                                        bool clear_topn_on_flush)
{
	auto *budget = ResolveBufferState(ctx);
	if (budget == nullptr || budget->hard_limit == 0 || local.local_partitions == nullptr)
		return;
	if (buffer::YaapBufferResidentBytes(budget) <= target_resident)
		return;

	const bool distinct_local_mode = IsSingleCountDistinctFastPath(local.layout);
	const TupleDataLayout *local_layout = distinct_local_mode ? local.distinct_layout : local.layout;
	const YaapShmemPtr local_layout_dp = distinct_local_mode ? global.distinct_layout_dp : global.layout_dp;

	for (uint32_t p = 0; p < local.partition_count; ++p)
	{
		if (buffer::YaapBufferResidentBytes(budget) <= target_resident)
			return;
		if (p == exclude_part_idx)
			continue;
		HashAggPartition &other = local.local_partitions[p];
		if (other.segment_backed)
		{
			FlushSegmentedLocalPartitionToSpill(ctx, global, local, p, target_resident);
			continue;
		}
		if (other.local_mode == HashAggLocalMode::FROZEN_AHT)
			continue;
		TupleDataCollection *other_tdc = ResolveTdc(ctx.dsa, other.tdc_dp);
		if (other_tdc == nullptr)
			continue;
		const uint32_t rows = YaapAtomicRead(&other_tdc->row_count);
		if (rows > 0u)
		{
			if (clear_topn_on_flush)
				local.topn_can_record = false;
			/* Pass budget_bytes = 0 so oversized flat local partitions shrink back
			 * to initial_partition_rows and release surplus DSA immediately. */
			FlushLocalPartitionToGlobal(ctx, global, local, p, 0u);
		}
		else if (local_layout != nullptr)
		{
			const AggregateHashTable *other_aht = ResolveAht(ctx.dsa, other.aht_dp);
			const uint64_t cur_bytes =
				TupleDataCollectionAllocSize(other_tdc->row_capacity, other_tdc->row_width, other_tdc->heap_capacity) +
				(other_aht != nullptr ? AggregateHashTableAllocSize(other_aht->capacity) : 0ULL);
			const uint32_t init_rows = local.initial_partition_rows > 0 ? local.initial_partition_rows : 256u;
			const uint32_t init_heap = TupleDataCollectionDefaultHeapCapacity(local_layout, init_rows);
			const uint64_t fresh_bytes =
				TupleDataCollectionAllocSize(init_rows, local_layout->row_width, init_heap) +
				(other.local_mode != HashAggLocalMode::BYPASS_AHT
					? AggregateHashTableAllocSize(AggregateHashTableChooseCapacity(init_rows))
					: 0ULL);
			if (cur_bytes > std::max(local_flush_budget, fresh_bytes * 2u))
			{
				const HashAggLocalMode keep_mode = other.local_mode == HashAggLocalMode::BYPASS_AHT
					? HashAggLocalMode::BYPASS_AHT
					: HashAggLocalMode::PREAGGREGATE;
				ReleasePartitionBacking(ctx, other);
				other.local_mode = keep_mode;
				other.tdc_dp = AllocateChargedTdc(ctx, init_rows,
					local_layout->row_width, local_layout_dp, init_heap,
					"local hash aggregate fresh TDC");
				if (keep_mode != HashAggLocalMode::BYPASS_AHT)
				{
					AggregateHashTable *fresh_aht = nullptr;
					AllocAhtForTdc(ctx, other.tdc_dp, init_rows, &other.aht_dp, &fresh_aht);
				}
			}
		}
	}

	if (buffer::YaapBufferResidentBytes(budget) > target_resident && ctx.control != nullptr)
	{
		if (ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
			buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, budget,
				ctx.control->shared_segment_arena_root);
		if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
			buffer::YaapSharedSegmentArenaReleaseFreePayloads(ctx.dsa, budget,
				ctx.control->large_shared_segment_arena_root);
		const uint64_t resident_after = buffer::YaapBufferResidentBytes(budget);
		if (resident_after > target_resident)
		{
			const uint64_t want_free = resident_after - target_resident;
			YaapSpillFileSet *spill_fs = ctx.control->spill_fileset_initialized != 0
				? ctx.control->spill_fileset_ptr()
				: nullptr;
			uint64_t freed = 0;
			if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
			{
				freed += buffer::YaapSharedSegmentArenaEvictPublished(
					ctx.dsa, budget, ctx.control->large_shared_segment_arena_root,
					spill_fs, ctx.mcxt, want_free);
			}
			if (freed < want_free && ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
			{
				(void) buffer::YaapSharedSegmentArenaEvictPublished(
					ctx.dsa, budget, ctx.control->shared_segment_arena_root,
					spill_fs, ctx.mcxt, want_free - freed);
			}
		}
	}
}

void
FlushSegmentedLocalPartitionToSpill(ExecCtx &ctx,
                                    HashAggGlobalSinkState &global,
                                    HashAggLocalSinkState &local,
                                    uint32_t part_idx,
                                    uint64_t target_resident)
{
	if (ctx.control == nullptr || local.local_partitions == nullptr ||
		local.layout == nullptr || part_idx >= local.partition_count ||
		part_idx >= local.segmented_writers.size())
		return;
	if (TdcLayoutHasStringAgg(local.layout) || TdcLayoutHasListAgg(local.layout))
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || buffer::YaapBufferResidentBytes(state) <= target_resident)
		return;
	HashAggPartition &local_part = local.local_partitions[part_idx];
	if (!local_part.segment_backed || local_part.segment_row_count == 0 ||
		!ShmemPtrIsValid(local_part.segment_first_desc_dp))
		return;
	auto *first_seg = static_cast<buffer::YaapSharedSegmentDesc *>(
		YaapShmemGetAddress(ctx.dsa, local_part.segment_first_desc_dp));
	/* Only flush segmented local partitions that have rotated past their first
	 * page; single-page partitions stay resident for continued preaggregation. */
	if (first_seg == nullptr || !ShmemPtrIsValid(first_seg->chain_next_dp))
		return;

	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
	YaapShmemPtr new_head_dp = kInvalidShmemPtr;
	YaapShmemPtr new_tail_dp = kInvalidShmemPtr;
	try
	{
		for (YaapShmemPtr dp = local_part.segment_first_desc_dp; ShmemPtrIsValid(dp);)
		{
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				YaapShmemGetAddress(ctx.dsa, dp));
			if (seg == nullptr)
				YaapThrowInternalError("pg_yaap: segmented local hash aggregate descriptor missing on flush");
			const YaapShmemPtr next_dp = seg->chain_next_dp;
			if (!ShmemPtrIsValid(seg->payload_dp))
				YaapThrowInternalError("pg_yaap: segmented local hash aggregate payload missing on flush");
			auto *seg_tdc = ResolveTdc(ctx.dsa, seg->payload_dp);
			const uint32_t seg_rows = seg_tdc != nullptr
				? YaapAtomicRead(&seg_tdc->row_count) : 0u;
			if (seg_rows > 0)
			{
				++local.spill_seq;
				buffer::YaapSpillExtent extent{};
				if (!buffer::YaapSegmentedTdcSpill(seg_tdc, &spill, &extent))
					YaapThrowInternalError("pg_yaap: segmented local hash aggregate flush spill failed");
				YaapShmemPtr batch_dp = kInvalidShmemPtr;
				try
				{
					batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
				}
				catch (...)
				{
					RunCleanupNoThrow([&]() {
						spill.DeleteSharedFile(extent.file_name);
					});
					throw;
				}
				auto *batch = static_cast<HashAggSpilledBatch *>(
					YaapShmemGetAddress(ctx.dsa, batch_dp));
				batch->extent = extent;
				batch->row_count = seg_rows;
				batch->is_distinct = false;
				batch->rows_unique = true;
				batch->next_dp = new_head_dp;
				new_head_dp = batch_dp;
				if (!ShmemPtrIsValid(new_tail_dp))
					new_tail_dp = batch_dp;
			}
			dp = next_dp;
		}
	}
	catch (...)
	{
		RunCleanupNoThrow([&]() {
			for (YaapShmemPtr bdp = new_head_dp; ShmemPtrIsValid(bdp);)
			{
				auto *b = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, bdp));
				const YaapShmemPtr next_bdp = b != nullptr ? b->next_dp : kInvalidShmemPtr;
				if (b != nullptr && b->extent.file_name[0] != '\0')
					spill.DeleteSharedFile(b->extent.file_name);
				YaapShmemFree(ctx.dsa, bdp);
				bdp = next_bdp;
			}
		});
		throw;
	}

	if (ShmemPtrIsValid(new_head_dp))
	{
		const uint32_t global_idx = part_idx & global.payload->partition_mask;
		HashAggPartition &global_part = global.partitions[global_idx];
		auto *tail_batch = static_cast<HashAggSpilledBatch *>(
			YaapShmemGetAddress(ctx.dsa, new_tail_dp));
		YaapRwLockAcquireTraced(
			&global_part.mutex, YaapRwLockMode::EXCLUSIVE,
			::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
		tail_batch->next_dp = global_part.local_spill_head_dp;
		global_part.local_spill_head_dp = new_head_dp;
		YaapRwLockRelease(&global_part.mutex);
	}

	/* Tear down the old local AHT and retire all non-tail pages immediately so
	 * resident segment bytes drop below target_resident. */
	if (ShmemPtrIsValid(local_part.aht_dp))
	{
		DestroyAht(ctx, local_part.aht_dp);
		local_part.aht_dp = kInvalidShmemPtr;
	}

	while (ShmemPtrIsValid(local_part.segment_first_desc_dp) &&
		   local_part.segment_first_desc_dp != local_part.segment_desc_dp)
	{
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, local_part.segment_first_desc_dp));
		if (seg == nullptr)
			YaapThrowInternalError("pg_yaap: segmented local hash aggregate chain broken on flush");
		const YaapShmemPtr next_dp = seg->chain_next_dp;
		const buffer::YaapSegmentHandle handle{seg->arena_id, seg->segment_id, seg->generation};
		local_part.segment_first_desc_dp = next_dp;
		RetireHashAggSegmentWithRetry(ctx, state, local_part.segment_arena_dp,
			seg, handle, /*discard_resident=*/true,
			"hash aggregate local flushed segment");
	}

	const uint32_t init_rows = local.initial_partition_rows > 0
		? local.initial_partition_rows : 256u;
	auto *tail_seg = ShmemPtrIsValid(local_part.segment_desc_dp)
		? static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, local_part.segment_desc_dp))
		: nullptr;
	const auto *arena = ShmemPtrIsValid(local_part.segment_arena_dp)
		? buffer::YaapSharedSegmentArenaResolve(ctx.dsa, local_part.segment_arena_dp)
		: nullptr;
	const bool reuse_std_tail = tail_seg != nullptr && arena != nullptr &&
		tail_seg->capacity == arena->segment_size &&
		YaapAtomicRead(&tail_seg->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) &&
		ShmemPtrIsValid(tail_seg->payload_dp);

	if (reuse_std_tail)
	{
		auto *tail_tdc = ResolveTdc(ctx.dsa, tail_seg->payload_dp);
		const uint32_t prev_tail_rows = YaapAtomicRead(&tail_tdc->row_count);
		if (tail_tdc->row_capacity < 16u)
		{
			uint32_t std_rows = init_rows;
			uint32_t std_heap = 0;
			buffer::YaapSegmentedTdcComputeDefaultGeometry(
				local.layout, tail_seg->capacity, std_rows,
				/*fill_slack_heap=*/false, &std_rows, &std_heap);
			TupleDataCollectionInit(tail_tdc, std_rows, local.layout->row_width,
				global.layout_dp, std_heap);
		}
		else
		{
			if (prev_tail_rows > 0)
				std::memset(tail_tdc->rows, 0,
					static_cast<size_t>(prev_tail_rows) * tail_tdc->row_width);
			YaapAtomicWrite(&tail_tdc->row_count, 0);
			YaapAtomicWrite(&tail_tdc->heap_used, 0);
		}
		buffer::YaapSharedSegmentSetUsed(tail_seg, 0);
		tail_seg->chain_next_dp = kInvalidShmemPtr;
		local_part.segment_first_desc_dp = tail_seg->self_dp;
		local_part.segment_desc_dp = tail_seg->self_dp;
		local_part.segment_id = tail_seg->segment_id;
		local_part.segment_generation = tail_seg->generation;
		local_part.tdc_dp = tail_seg->payload_dp;
		local_part.segment_row_count = 0;
	}
	else
	{
		if (tail_seg != nullptr)
		{
			const buffer::YaapSegmentHandle handle{tail_seg->arena_id,
				tail_seg->segment_id, tail_seg->generation};
			RetireHashAggSegmentWithRetry(ctx, state, local_part.segment_arena_dp,
				tail_seg, handle, /*discard_resident=*/true,
				"hash aggregate local jumbo tail segment");
		}
		const HashAggLocalMode keep_mode = local_part.local_mode;
		local_part.tdc_dp = kInvalidShmemPtr;
		local_part.segment_arena_dp = kInvalidShmemPtr;
		local_part.segment_arena_id = 0;
		local_part.segment_first_desc_dp = kInvalidShmemPtr;
		local_part.segment_desc_dp = kInvalidShmemPtr;
		local_part.segment_row_count = 0;
		local_part.segment_backed = false;
		if (!TryInitSegmentBackedTdc(ctx, local_part, global.layout_dp, local.layout,
				local.partition_count, init_rows))
		{
			const uint32_t init_heap = TupleDataCollectionDefaultHeapCapacity(
				local.layout, init_rows);
			local_part.tdc_dp = AllocateChargedTdc(ctx, init_rows,
				local.layout->row_width, global.layout_dp, init_heap,
				"local hash aggregate fallback TDC");
		}
		local_part.local_mode = keep_mode;
	}

	AggregateHashTable *fresh_aht = nullptr;
	AllocAhtForTdc(ctx, local_part.tdc_dp, init_rows, &local_part.aht_dp, &fresh_aht);
	if (local_part.segment_backed)
	{
		const uint32_t per_part_groups = std::max<uint32_t>(
			init_rows, PartitionRowCapacity(local.max_groups, local.partition_count));
		AggregateHashTableEnableSegmentRefs(ctx.dsa, fresh_aht, per_part_groups,
			ctx.control != nullptr ? ctx.control->buffer_state_root : kInvalidShmemPtr);
		auto *active_seg = static_cast<buffer::YaapSharedSegmentDesc *>(
			YaapShmemGetAddress(ctx.dsa, local_part.segment_desc_dp));
		auto *writer_tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
		auto &writer = local.segmented_writers[part_idx];
		buffer::YaapSegmentedTdcInit(&writer, local_part.segment_arena_dp,
			global.layout_dp, ExecutionPartialSlot(ctx),
			writer_tdc->row_width, writer_tdc->row_capacity, writer_tdc->heap_capacity,
			0, "hash aggregate local writer");
		writer.first = {active_seg->arena_id, active_seg->segment_id, active_seg->generation};
		writer.active = writer.first;
		writer.segment_count = 1;
		writer.row_count = 0;
		writer.publish_on_rotate = false;
	}
	else
	{
		local.segmented_writers[part_idx] = buffer::YaapSegmentedTdc{};
	}
}

void
FlushBypassPartitionToSpill(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx)
{
	HashAggPartition &local_part = local.local_partitions[part_idx];
	if (!ShmemPtrIsValid(local_part.bypass_head_dp))
		return;
	const uint32_t global_idx = part_idx & global.payload->partition_mask;
	HashAggPartition &global_part = global.partitions[global_idx];

	if (ctx.control != nullptr)
	{
		uint64_t total_rows = 0;
		uint32_t row_width = local.layout != nullptr ? local.layout->row_width : 0;
		for (YaapShmemPtr bdp = local_part.bypass_head_dp; ShmemPtrIsValid(bdp);)
		{
			auto *block = static_cast<HashAggBypassBlock *>(YaapShmemGetAddress(ctx.dsa, bdp));
			if (block == nullptr)
				break;
			const uint32_t rows = YaapAtomicRead(&block->tdc.row_count);
			if (rows > 0)
			{
				total_rows += rows;
				if (row_width == 0)
					row_width = block->tdc.row_width;
			}
			bdp = block->next_dp;
		}
		if (total_rows > 0 && row_width > 0)
		{
			if (local.layout != nullptr &&
				(TdcLayoutHasAnyString(local.layout) ||
				 TdcLayoutHasStringAgg(local.layout) ||
				 TdcLayoutHasListAgg(local.layout)))
				YaapThrowInternalError("pg_yaap: bypass partition spill encountered heap-backed layout");

			/* Coalesce 64 KiB bypass blocks in bounded <= 8 MiB spill chunks so
			 * row_count never overflows uint32_t and transient palloc stays bounded. */
			constexpr size_t kMaxBypassSpillChunkBytes = 8u * 1024u * 1024u;
			const uint32_t max_chunk_rows = static_cast<uint32_t>(std::min<uint64_t>(
				total_rows,
				std::min<uint64_t>(UINT32_MAX,
					std::max<uint64_t>(1u, kMaxBypassSpillChunkBytes / row_width))));
			const size_t merged_bytes = offsetof(TupleDataCollection, rows) +
				static_cast<size_t>(max_chunk_rows) * row_width;
			auto *merged = ([&]() {
				const uint32_t flags = (merged_bytes > kYaapMaxStandardAllocBytes) ? kHostAllocHuge : 0;
				return static_cast<TupleDataCollection *>(
					YaapMcxtAlloc(YaapCurrentMemoryContext(), merged_bytes, flags));
			})();
			ScopedHostMcxtPtr<TupleDataCollection> merged_guard(merged);
			TupleDataCollectionInit(merged, max_chunk_rows, row_width, local.layout_dp, 0);

			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
			YaapShmemPtr new_head_dp = kInvalidShmemPtr;
			YaapShmemPtr new_tail_dp = kInvalidShmemPtr;
			try
			{
				uint32_t chunk_rows = 0;
				auto flush_merged_chunk = [&]() {
					if (chunk_rows == 0)
						return;
					YaapAtomicWrite(&merged->row_count, chunk_rows);
					++local.spill_seq;
					buffer::YaapSpillExtent extent{};
					if (!buffer::YaapSegmentedTdcSpill(merged, &spill, &extent))
						YaapThrowInternalError("pg_yaap: hash aggregate bypass spill failed");
					YaapShmemPtr batch_dp = kInvalidShmemPtr;
					try
					{
						batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
					}
					catch (...)
					{
						RunCleanupNoThrow([&]() {
							spill.DeleteSharedFile(extent.file_name);
						});
						throw;
					}
					auto *batch = static_cast<HashAggSpilledBatch *>(
						YaapShmemGetAddress(ctx.dsa, batch_dp));
					batch->extent = extent;
					batch->row_count = chunk_rows;
					batch->is_distinct = false;
					batch->rows_unique = false;
					batch->next_dp = new_head_dp;
					new_head_dp = batch_dp;
					if (!ShmemPtrIsValid(new_tail_dp))
						new_tail_dp = batch_dp;
					chunk_rows = 0;
				};

				for (YaapShmemPtr bdp = local_part.bypass_head_dp; ShmemPtrIsValid(bdp);)
				{
					auto *block = static_cast<HashAggBypassBlock *>(YaapShmemGetAddress(ctx.dsa, bdp));
					if (block == nullptr)
						break;
					const uint32_t rows = YaapAtomicRead(&block->tdc.row_count);
					uint32_t offset = 0;
					while (offset < rows)
					{
						const uint32_t take = std::min<uint32_t>(rows - offset,
							max_chunk_rows - chunk_rows);
						std::memcpy(
							merged->rows + static_cast<size_t>(chunk_rows) * row_width,
							block->tdc.rows + static_cast<size_t>(offset) * row_width,
							static_cast<size_t>(take) * row_width);
						chunk_rows += take;
						offset += take;
						if (chunk_rows == max_chunk_rows)
							flush_merged_chunk();
					}
					YaapAtomicWrite(&block->tdc.row_count, 0);
					bdp = block->next_dp;
				}
				flush_merged_chunk();
			}
			catch (...)
			{
				RunCleanupNoThrow([&]() {
					for (YaapShmemPtr bdp = new_head_dp; ShmemPtrIsValid(bdp);)
					{
						auto *b = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, bdp));
						const YaapShmemPtr next_bdp = b != nullptr ? b->next_dp : kInvalidShmemPtr;
						if (b != nullptr && b->extent.file_name[0] != '\0')
							spill.DeleteSharedFile(b->extent.file_name);
						YaapShmemFree(ctx.dsa, bdp);
						bdp = next_bdp;
					}
				});
				throw;
			}

			if (ShmemPtrIsValid(new_head_dp))
			{
				auto *tail_batch = static_cast<HashAggSpilledBatch *>(
					YaapShmemGetAddress(ctx.dsa, new_tail_dp));
				YaapRwLockAcquireTraced(
					&global_part.mutex, YaapRwLockMode::EXCLUSIVE,
					::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
				tail_batch->next_dp = global_part.local_spill_head_dp;
				global_part.local_spill_head_dp = new_head_dp;
				YaapRwLockRelease(&global_part.mutex);
			}
		}
	}
	else
	{
		for (YaapShmemPtr bdp = local_part.bypass_head_dp; ShmemPtrIsValid(bdp);)
		{
			auto *block = static_cast<HashAggBypassBlock *>(YaapShmemGetAddress(ctx.dsa, bdp));
			if (block == nullptr)
				break;
			const uint32_t rows = YaapAtomicRead(&block->tdc.row_count);
			if (rows > 0)
			{
				YaapRwLockAcquireTraced(&global_part.mutex, YaapRwLockMode::EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
				RunWithErrorCleanup(
					[&]() {
						CombineTdcIntoGlobal(ctx, global, global_part, &block->tdc, global_idx, false);
					
									},
					[&]() {
					YaapRwLockRelease(&global_part.mutex);
									});
				YaapRwLockRelease(&global_part.mutex);
				YaapAtomicWrite(&block->tdc.row_count, 0);
			}
			bdp = block->next_dp;
		}
	}
	local_part.bypass_head_dp = kInvalidShmemPtr;
	local_part.bypass_tail_dp = kInvalidShmemPtr;
	local_part.bypass_row_count = 0;
}

void
ReleaseWorkerBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload, uint32_t slot)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_bypass_slabs_dp) ||
		slot >= payload->local_state_slot_count)
		return;
	auto *slabs = ResolveLocalBypassSlabs(ctx.dsa, payload);
	if (slabs == nullptr)
		return;
	YaapShmemPtr slab_dp = slabs[slot];
	slabs[slot] = kInvalidShmemPtr;
	auto *buf_state = ResolveBufferState(ctx);
	while (ShmemPtrIsValid(slab_dp))
	{
		auto *hdr = static_cast<HashAggBypassSlabHeader *>(YaapShmemGetAddress(ctx.dsa, slab_dp));
		const YaapShmemPtr next_dp = hdr != nullptr ? hdr->next_slab_dp : kInvalidShmemPtr;
		YaapShmemFree(ctx.dsa, slab_dp);
		if (buf_state != nullptr)
			buffer::YaapBufferReleaseExternalBytes(buf_state, kHashAggBypassSlabBytes);
		slab_dp = next_dp;
	}
}

void
ReleaseLocalBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_bypass_slabs_dp))
		return;
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
		ReleaseWorkerBypassSlabs(ctx, payload, slot);
}

}  /* namespace hash_agg_detail */

SinkCombineResultType
ExecHashAggregate::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(input.global_state);
	const bool has_distinct = HasAnyDistinctAgg(global.layout);
	const volatile bool is_distinct = IsSingleCountDistinctFastPath(global.layout);
	if (has_distinct && !is_distinct)
		return SinkCombineResultType::FINISHED;

	if (input.partition_id == UINT32_MAX)
	{
		if (input.local_state == nullptr)
			YaapThrowInternalError("pg_yaap: hash aggregate combine local state missing");
		auto &local = static_cast<HashAggLocalSinkState &>(*input.local_state);
		for (uint32_t idx = 0; idx < local.partition_count; ++idx)
		{
			const uint32_t cur_idx = idx;
			if (PipelineCancelRequestedEvery(ctx, cur_idx))
				return SinkCombineResultType::FINISHED;
			const uint32_t global_idx = cur_idx & global.payload->partition_mask;
			auto &part = global.partitions[global_idx];
			/* Allocation, spill I/O and ERROR are legal under YaapSharedRwLock, never
			 * under a spinlock.  This path can overlap worker combines. */
			YaapRwLockAcquireTraced(&part.mutex, YaapRwLockMode::EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			RunWithErrorCleanup(
				[&]() {
					if (is_distinct)
					{
						HashAggPartition &lp = local.local_partitions[cur_idx];
						const auto *tdc = ResolveTdc(ctx.dsa, lp.tdc_dp);
						if (tdc != nullptr)
							CombineDistinctTdcIntoGlobal(ctx, global, global_idx, tdc);
						ReleasePartitionBacking(ctx, lp);
					}
					else
						CombineLocalPartition(ctx, global, part, local.local_partitions[cur_idx], cur_idx);
				
							},
				[&]() {
				YaapRwLockRelease(&part.mutex);
							});
			YaapRwLockRelease(&part.mutex);
		}
		ReleaseWorkerBypassSlabs(ctx, global.payload, ExecutionPartialSlot(ctx));
		local.bypass_slab_dp = kInvalidShmemPtr;
		local.bypass_slab_base = nullptr;
		local.bypass_slab_offset = 0;
		local.bypass_slab_capacity = 0;
		local.bypass_slab_bytes = 0;
		return SinkCombineResultType::FINISHED;
	}
	if (input.partition_id >= global.partition_count)
		YaapThrowInternalError("pg_yaap: hash aggregate combine partition %u out of range", input.partition_id);
	YaapShmemPtr *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	if (registry == nullptr)
		YaapThrowInternalError("pg_yaap: hash aggregate local registry missing");
	HashAggPartition &global_part = global.partitions[input.partition_id];
	volatile bool cancelled = false;
	volatile bool used_subpart = false;
	YaapRwLockAcquireTraced(&global_part.mutex, YaapRwLockMode::EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
	RunWithErrorCleanup(
		[&]() {
		/* Pre-size the global partition AHT once using the known total incoming
		 * local rows so high-cardinality combine avoids repeated rehash waves. */
		if (is_distinct && global.distinct_partitions != nullptr &&
			global.distinct_layout != nullptr)
		{
			uint64_t total_incoming_rows = 0;
			uint64_t total_incoming_heap = 0;
			for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
			{
				if (!ShmemPtrIsValid(registry[slot]))
					continue;
				auto *parts = static_cast<HashAggPartition *>(YaapShmemGetAddress(ctx.dsa, registry[slot]));
				const HashAggPartition &lp = parts[input.partition_id];
				if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
				{
					total_incoming_rows += YaapAtomicRead(&ltdc->row_count);
					total_incoming_heap += YaapAtomicRead(&ltdc->heap_used);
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
					(static_cast<uint64_t>(YaapAtomicRead(&distinct_tdc->row_count)) + incoming_rows_u32 > distinct_tdc->row_capacity ||
					 !TupleDataCollectionHasSpaceForAppend(distinct_tdc, incoming_heap_u32)))
				{
					GrowTdcForPartition(ctx, global.distinct_layout_dp, global.distinct_layout,
						distinct_part, incoming_heap_u32, incoming_rows_u32);
					distinct_tdc = ResolveTdc(ctx.dsa, distinct_part.tdc_dp);
				}
				if (distinct_tdc != nullptr)
					ResizeAhtForTdc(ctx, distinct_part.tdc_dp, distinct_tdc,
						global.distinct_layout, &distinct_part.aht_dp, incoming_rows_u32,
						distinct_part.segment_arena_dp);
				if (global.layout->column_count > 0)
				{
					TupleDataCollection *group_tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
					if (group_tdc != nullptr)
					{
						const uint32_t est_new_groups = std::min<uint32_t>(incoming_rows_u32, 1u << 20);
						ResizeAhtForTdc(ctx, global_part.tdc_dp, group_tdc,
							global.layout, &global_part.aht_dp, est_new_groups,
							global_part.segment_arena_dp);
					}
				}
			}
		}
		else if (!is_distinct)
		{
			uint64_t total_incoming_rows = 0;
			uint64_t total_incoming_bytes = 0;
			for (YaapShmemPtr bdp = global_part.local_spill_head_dp; ShmemPtrIsValid(bdp);)
			{
				const auto *batch = static_cast<const HashAggSpilledBatch *>(
					YaapShmemGetAddress(ctx.dsa, bdp));
				if (batch == nullptr)
					break;
				total_incoming_rows += batch->row_count;
				total_incoming_bytes += batch->extent.bytes;
				bdp = batch->next_dp;
			}
			for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
			{
				if (!ShmemPtrIsValid(registry[slot]))
					continue;
				auto *parts = static_cast<HashAggPartition *>(YaapShmemGetAddress(ctx.dsa, registry[slot]));
				const HashAggPartition &lp = parts[input.partition_id];
				if (lp.segment_backed)
				{
					total_incoming_rows += lp.segment_row_count;
					total_incoming_bytes += static_cast<uint64_t>(lp.segment_row_count) *
						(global.layout->row_width + TupleDataCollectionDefaultHeapCapacity(global.layout, 1u));
				}
				else
				{
					if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
					{
						const uint32_t lrows = YaapAtomicRead(&ltdc->row_count);
						const uint32_t lheap = YaapAtomicRead(&ltdc->heap_used);
						total_incoming_rows += lrows;
						total_incoming_bytes += static_cast<uint64_t>(lrows) * ltdc->row_width + lheap;
					}
					total_incoming_rows += lp.bypass_row_count;
					total_incoming_bytes += static_cast<uint64_t>(lp.bypass_row_count) * global.layout->row_width;
				}
			}
			const uint64_t combine_budget = ComputeAggCombineBudgetBytes(ctx);
			const uint64_t est_combine_bytes = EstimateAggPartitionCombineBytes(
				global.layout, total_incoming_rows, total_incoming_bytes);
			if (!global_part.segment_backed &&
				ctx.control != nullptr &&
				!TdcLayoutHasListAgg(global.layout) &&
				total_incoming_rows >= kMinAggSubPartRows &&
				est_combine_bytes > combine_budget)
			{
				const auto *flat_tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
				const uint32_t flat_rows = flat_tdc != nullptr
					? YaapAtomicRead(&flat_tdc->row_count)
					: 0u;
				if (flat_rows == 0)
				{
					/* Underestimated max_groups can leave global partitions flat
					 * (segment_backed=false) even when millions of rows arrive at
					 * Combine time. Upgrade the empty flat partition to segment-backed
					 * so recursive sub-partitioned spilling engages cleanly instead of
					 * growing an unspillable multi-tens-of-MiB contiguous flat TDC. */
					EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
					HashAggPartition upgraded{};
					const uint32_t seg_rows = static_cast<uint32_t>(
						std::min<uint64_t>(std::max<uint64_t>(total_incoming_rows, 256u),
										   kMaxSegmentBackedRows));
					if (TryInitSegmentBackedTdc(ctx, upgraded, global.layout_dp, global.layout,
												global.partition_count, seg_rows, true, false))
					{
						if (ShmemPtrIsValid(global_part.aht_dp))
						{
							DestroyAht(ctx, global_part.aht_dp);
							global_part.aht_dp = kInvalidShmemPtr;
						}
						if (ShmemPtrIsValid(global_part.tdc_dp))
						{
							FreeChargedTdc(ctx, global_part.tdc_dp);
							global_part.tdc_dp = kInvalidShmemPtr;
						}
						global_part.segment_arena_dp = upgraded.segment_arena_dp;
						global_part.segment_arena_id = upgraded.segment_arena_id;
						global_part.segment_first_desc_dp = upgraded.segment_first_desc_dp;
						global_part.segment_desc_dp = upgraded.segment_desc_dp;
						global_part.segment_id = upgraded.segment_id;
						global_part.segment_generation = upgraded.segment_generation;
						global_part.segment_row_count = 0;
						global_part.segment_backed = true;
						global_part.tdc_dp = upgraded.tdc_dp;
					}
				}
			}
			if (global_part.segment_backed &&
				global_part.segment_row_count == 0 &&
				ctx.control != nullptr &&
				!TdcLayoutHasListAgg(global.layout) &&
				total_incoming_rows >= kMinAggSubPartRows &&
				est_combine_bytes > combine_budget)
			{
				used_subpart = true;
				cancelled = CombinePartitionViaSubPartitions(
					ctx, global, global_part, input.partition_id, registry, combine_budget);
			}
			else if (total_incoming_rows > 0 && global_part.segment_backed)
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
		while (!used_subpart && !cancelled && ShmemPtrIsValid(global_part.local_spill_head_dp))
		{
			if (PipelineCancelRequested(ctx))
			{
				cancelled = true;
				break;
			}
			const YaapShmemPtr batch_dp = global_part.local_spill_head_dp;
			auto *batch = static_cast<HashAggSpilledBatch *>(YaapShmemGetAddress(ctx.dsa, batch_dp));
			if (batch == nullptr)
			{
				global_part.local_spill_head_dp = kInvalidShmemPtr;
				break;
			}
			const buffer::YaapSpillExtent extent = batch->extent;
			const bool batch_distinct = batch->is_distinct;
			const bool batch_rows_unique = batch->rows_unique;
			global_part.local_spill_head_dp = batch->next_dp;
			YaapShmemFree(ctx.dsa, batch_dp);

			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
			CombineOneSpilledBatch(ctx, global, global_part, input.partition_id,
				extent, batch_distinct, batch_rows_unique);
		}
		for (uint32_t slot = 0; !used_subpart && !cancelled && slot < global.payload->local_state_slot_count; ++slot)
		{
			if (PipelineCancelRequestedEvery(ctx, slot))
			{
				cancelled = true;
				break;
			}
			if (!ShmemPtrIsValid(registry[slot]))
				continue;
			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
			auto *parts = static_cast<HashAggPartition *>(YaapShmemGetAddress(ctx.dsa, registry[slot]));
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
			if (ShmemPtrIsValid(global_part.aht_dp))
			{
				DestroyAht(ctx, global_part.aht_dp);
				global_part.aht_dp = kInvalidShmemPtr;
			}
			SealPublishHashAggGlobalTail(ctx, global_part);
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
			if (ShmemPtrIsValid(global_part.aht_dp))
			{
				DestroyAht(ctx, global_part.aht_dp);
				global_part.aht_dp = kInvalidShmemPtr;
			}
			global_part.combine_done = true;
			const uint64_t target = HashAggCombineResidentTarget(ResolveBufferState(ctx));
			SpillHashAggFlatPartition(ctx, global_part, input.partition_id, false, target);
			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
		}
		
			},
		[&]() {
		YaapRwLockRelease(&global_part.mutex);
			});
	YaapRwLockRelease(&global_part.mutex);
	if (cancelled)
		return SinkCombineResultType::FINISHED;

	const uint32_t completed = YaapAtomicAddFetch(
		&global.payload->combine_partitions_done, 1);
	if (completed == global.partition_count)
	{
		ReleaseLocalBypassSlabs(ctx, global.payload);
		ReleaseLocalPartitionArrays(ctx, global.payload);
	}

	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecHashAggregate::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashAggGlobalSinkState &>(gstate);
	uint16_t distinct_agg_idx = UINT16_MAX;
	if (global.distinct_agg_count == 1 &&
		IsSingleCountDistinctFastPath(global.layout, &distinct_agg_idx) &&
		global.layout->column_count == 0 &&
		global.distinct_partitions != nullptr)
	{
		int64_t total_distinct = 0;
		for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
		{
			const TupleDataCollection *dtdc = ResolveTdc(ctx.dsa,
				global.distinct_partitions[part_idx].tdc_dp);
			if (dtdc != nullptr)
				total_distinct += YaapAtomicRead(&dtdc->row_count);
		}
		TupleDataCollection *out_tdc = ResolveTdc(global.dsa, global.partitions[0].tdc_dp);
		if (out_tdc != nullptr)
		{
			uint8_t *row_ptr = nullptr;
			if (YaapAtomicRead(&out_tdc->row_count) == 0)
			{
				const uint32_t row_idx = TupleDataCollectionAppendRow(out_tdc, &row_ptr);
				if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
					YaapThrowInternalError("pg_yaap: distinct aggregate output row allocation failed");
			}
			else
				row_ptr = TupleDataCollectionGetRow(out_tdc, 0);
			std::memcpy(row_ptr + global.layout->aggregates()[distinct_agg_idx].offset,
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
					total_rows += YaapAtomicRead(&ptdc->row_count);
			}
		}
		TupleDataCollection *out_tdc = ResolveTdc(global.dsa, global.partitions[0].tdc_dp);
		if (total_rows == 0 && out_tdc != nullptr)
		{
			uint8_t *row_ptr = nullptr;
			const uint32_t row_idx = TupleDataCollectionAppendRow(out_tdc, &row_ptr);
			if (row_idx == TDC_INVALID_ROW_INDEX || row_ptr == nullptr)
				YaapThrowInternalError("pg_yaap: ungrouped aggregate empty-input row allocation failed");
			std::memset(row_ptr, 0, global.layout->row_width);
			InitAggregateRowStates(global.layout, row_ptr);
		}
	}
	if (global.distinct_agg_count > 0 && !IsSingleCountDistinctFastPath(global.layout))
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
			for (YaapShmemPtr desc_dp = part.segment_first_desc_dp;
				 ShmemPtrIsValid(desc_dp);)
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					YaapShmemGetAddress(global.dsa, desc_dp));
				if (segment == nullptr)
					YaapThrowInternalError("pg_yaap: hash aggregate global segment missing during finalize");
				const YaapShmemPtr next_dp = segment->chain_next_dp;
				const uint32_t seg_state = YaapAtomicReadMembarrier(&segment->state);
				if (seg_state ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
				{
					if (!ShmemPtrIsValid(segment->payload_dp))
						YaapThrowInternalError("pg_yaap: hash aggregate global segment payload missing during finalize");
					auto *segment_tdc = static_cast<TupleDataCollection *>(
						YaapShmemGetAddress(global.dsa, segment->payload_dp));
					const uint32_t row_count = YaapAtomicRead(&segment_tdc->row_count);
					const uint32_t heap_used = YaapAtomicRead(&segment_tdc->heap_used);
					const uint64_t used = offsetof(TupleDataCollection, rows) +
						static_cast<uint64_t>(heap_used > 0 ? segment_tdc->row_capacity : row_count) *
						segment_tdc->row_width + heap_used;
					segment_tdc->finalized = true;
					buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
					buffer::YaapSharedSegmentSeal(segment);
					buffer::YaapSharedSegmentPublish(segment);
				}
				else if (seg_state ==
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL))
				{
					if (!ShmemPtrIsValid(segment->payload_dp))
						YaapThrowInternalError("pg_yaap: hash aggregate global segment payload missing during finalize");
					auto *segment_tdc = static_cast<TupleDataCollection *>(
						YaapShmemGetAddress(global.dsa, segment->payload_dp));
					segment_tdc->finalized = true;
					buffer::YaapSharedSegmentPublish(segment);
				}
				/* Already-published/spilling/spilled/reloading segments were sealed by
				 * Combine; Source checks global.payload->finalized under a read lease. */
				desc_dp = next_dp;
			}
			continue;
		}
		TupleDataCollection *tdc = ResolveTdc(global.dsa, part.tdc_dp);
		if (tdc != nullptr)
		{
			if (pg_yaap::GetExecRuntimeConfig().trace_hooks)
				pg_yaap::host_ops::TraceLogf("pg_yaap: HashAgg.Finalize part=%u rows=%u",
					 part_idx,
					 YaapAtomicRead(&tdc->row_count));
			tdc->finalized = true;
		}
	}
	/* Once combine has sealed all global segments, pressure can evict them as
	 * direct page images.  The row-reference directory and logical segment
	 * handles remain unchanged; source reloads the same segment on demand. */
	auto *buffer_state = ResolveBufferState(ctx);
	const uint64_t combine_target = buffer_state != nullptr
		? HashAggCombineResidentTarget(buffer_state) : 0;
	if (buffer_state != nullptr &&
		buffer::YaapBufferResidentBytes(buffer_state) > combine_target)
	{
		if (ctx.control != nullptr)
		{
			if (ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
				buffer::YaapSharedSegmentArenaReleaseFreePayloads(global.dsa, buffer_state,
					ctx.control->shared_segment_arena_root);
			if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
				buffer::YaapSharedSegmentArenaReleaseFreePayloads(global.dsa, buffer_state,
					ctx.control->large_shared_segment_arena_root);
		}
		if (buffer::YaapBufferResidentBytes(buffer_state) > combine_target)
		{
			const uint64_t finalize_target = 0;
			if (ctx.control == nullptr)
				YaapThrowInternalError("pg_yaap: hash aggregate global spill control missing");
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
			for (uint32_t part_idx = 0; part_idx < global.partition_count; ++part_idx)
			{
				if (buffer::YaapBufferResidentBytes(buffer_state) <= finalize_target)
					break;
				HashAggPartition &part = global.partitions[part_idx];
				if (!part.segment_backed)
					continue;
				for (YaapShmemPtr desc_dp = part.segment_first_desc_dp;
					 ShmemPtrIsValid(desc_dp);)
				{
					if (buffer::YaapBufferResidentBytes(buffer_state) <= finalize_target)
						break;
					auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
						YaapShmemGetAddress(global.dsa, desc_dp));
					if (segment == nullptr)
						YaapThrowInternalError("pg_yaap: hash aggregate global spill segment missing");
					const YaapShmemPtr next_dp = segment->chain_next_dp;
					if (YaapAtomicRead(&segment->state) ==
						static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
					{
						const buffer::YaapSegmentHandle handle{segment->arena_id,
							segment->segment_id, segment->generation};
						buffer::YaapSpillExtent extent{};
						const YaapShmemPtr old_payload_dp = segment->payload_dp;
						if (!buffer::YaapSharedSegmentSpill(global.dsa, buffer_state, handle,
							part.segment_arena_dp, &spill, &extent))
							YaapThrowInternalError("pg_yaap: hash aggregate global segment spill failed");
						if (part.tdc_dp == old_payload_dp)
							part.tdc_dp = kInvalidShmemPtr;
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

}  /* namespace pipeline */
}  /* namespace pg_yaap */
