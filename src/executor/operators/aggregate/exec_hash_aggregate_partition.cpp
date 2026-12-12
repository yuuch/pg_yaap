#include "operators/aggregate/exec_hash_aggregate_internal.hpp"
#include "common/trace_probe.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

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
	const bool discard_resident = buffer::YaapBufferOverSoftLimit(state);
	if (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, arena_dp, handle, discard_resident))
		 ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment retire during grow failed")));
}

struct HashAggDirectPackedCombineCtx
{
	static constexpr uint32_t kMaxSegs = 4096u;
	dsa_area *dsa = nullptr;
	dsa_pointer arena_dp = InvalidDsaPointer;
	uint32_t seg_count = 0;
	std::vector<TupleDataCollection *> seg_stores;
	std::vector<buffer::YaapSharedSegmentReadLease> seg_leases;

	void ReleaseLeases() noexcept
	{
		if (dsa == nullptr || !DsaPointerIsValid(arena_dp))
			return;
		const uint32_t n = std::min<uint32_t>(
			static_cast<uint32_t>(seg_leases.size()), seg_count);
		seg_count = 0;
		for (uint32_t i = 0; i < n; ++i)
		{
			if (seg_leases[i].IsValid())
				buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &seg_leases[i]);
		}
	}

	~HashAggDirectPackedCombineCtx() { ReleaseLeases(); }
};

/* Append one complete local partition to the stable global segment chain.
 * The writer object is reconstructed from the shared tail on every combine
 * call; only the chain links and row-reference directory are persistent. */
static void
CombineLocalRowsIntoSegmentedGlobal(ExecCtx &ctx,
								 HashAggPartition &global_part,
								 const TupleDataCollection *local_tdc,
								 dsa_pointer layout_dp,
								 const TupleDataLayout *layout,
								 HashAggGlobalSinkState *global = nullptr,
								 uint32_t current_part_id = UINT32_MAX,
								 bool src_rows_unique = true,
								 HashAggDirectPackedCombineCtx *direct_ctx = nullptr)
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

	const bool needs_zero_payload = TdcLayoutHasAnyString(layout) || TdcLayoutHasListAgg(layout);
	buffer::YaapSegmentedTdc writer;
	buffer::YaapSegmentedTdcInit(&writer, global_part.segment_arena_dp,
		layout_dp, ExecutionTaskSlot(ctx),
			tail_store->row_width, tail_store->row_capacity, tail_store->heap_capacity,
			0, "hash aggregate global combine", needs_zero_payload);
	writer.first = buffer::YaapSegmentHandle{first->arena_id, first->segment_id,
		first->generation};
	writer.active = buffer::YaapSegmentHandle{tail->arena_id, tail->segment_id,
		tail->generation};
	writer.segment_count = 1;
	writer.row_count = global_part.segment_row_count;

	constexpr uint32_t kDirectCombineBatch = 256;
	const uint32_t combine_batch = (direct_ctx != nullptr) ? kDirectCombineBatch : 64u;
	std::array<uint64_t, kDirectCombineBatch> hashes;
	AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
	if (aht == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate AHT missing")));
	if (direct_ctx == nullptr && !DsaPointerIsValid(aht->row_refs_dp))
		AggregateHashTableEnableSegmentRefs(ctx.dsa, aht,
			std::max<uint32_t>(256u, tail_store->row_capacity));
	const bool fast_unique_insert = src_rows_unique && (global_part.segment_row_count == 0);
	const bool fast_single_key = (layout->column_count == 1 &&
		(layout->columns[0].kind == TdcColumnKind::INT32 ||
		 layout->columns[0].kind == TdcColumnKind::INT64));
	const uint64_t null_key_hash = fast_single_key && layout->validity_width > 0
		? HashSingleGroupInt64Value(static_cast<int64_t>(UINT64CONST(0x9e3779b97f4a7c15)))
		: 0;

	for (uint32_t base = 0; base < row_count; base += combine_batch)
	{
		if (PipelineCancelRequested(ctx))
			return;
		if (global != nullptr &&
			buffer::YaapBufferResidentBytes(state) > HashAggCombineResidentTarget(state))
			EvictCompletedGlobalHashAggPartitions(ctx, *global, current_part_id);
		const uint32_t batch = std::min(combine_batch, row_count - base);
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
		if (direct_ctx != nullptr)
		{
			while (AggregateHashTableNeedsResizeForCount(
				   aht->capacity, static_cast<uint64_t>(global_part.segment_row_count) + batch))
			{
				if (aht->capacity >= (1u << 26))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
								 errmsg("pg_yaap: direct packed segmented aggregate exceeds maximum AHT capacity")));
				const uint32_t new_capacity = std::min<uint32_t>(1u << 26, aht->capacity * 2u);
				const dsa_pointer new_dp = YaapDsaAllocate(ctx.dsa,
					AggregateHashTableAllocSize(new_capacity));
				auto *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_dp));
				AggregateHashTableInit(new_aht, new_capacity, InvalidDsaPointer);
				AggregateHashTableRehashDirectPacked(new_aht,
					direct_ctx->seg_stores.data(), direct_ctx->seg_count, layout);
				const dsa_pointer old_dp = global_part.aht_dp;
				global_part.aht_dp = new_dp;
				DestroyAht(ctx, old_dp);
				aht = new_aht;
			}
			AggregateHashTableCombineBatchDirectPacked(
				aht, ctx.dsa, global_part.segment_arena_dp, state, &writer,
				direct_ctx->seg_stores.data(), direct_ctx->seg_leases.data(),
				&direct_ctx->seg_count, static_cast<uint32_t>(direct_ctx->seg_stores.size()),
				&global_part.segment_row_count, layout, local_tdc, base, batch,
				hashes.data(), fast_unique_insert);
		}
		else
		{
			while (AggregateHashTableNeedsResizeForCount(
				   aht->capacity, static_cast<uint64_t>(global_part.segment_row_count) + batch))
			{
				GrowSegmentedLocalAht(ctx, global_part,
					global_part.segment_row_count, layout);
				aht = ResolveAht(ctx.dsa, global_part.aht_dp);
				if (aht == nullptr)
					ereport(ERROR, (errmsg("pg_yaap: segmented global hash aggregate AHT missing after grow")));
			}
			AggregateHashTableCombineRowBatchSegmented(aht, ctx.dsa, global_part.segment_arena_dp,
				state, &writer, &global_part.segment_row_count, layout, local_tdc, base, batch,
				hashes.data(), fast_unique_insert);
		}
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
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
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
			});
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
	if (buffer::YaapBufferResidentBytes(buffer_state) <= target)
		return;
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
				yaap::postgres::InvokeWithCppToPgBridge([&]() {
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
				});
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
	if (old_aht == nullptr || (row_count > 0 && !DsaPointerIsValid(old_aht->row_refs_dp)))
		elog(ERROR, "pg_yaap: segmented aggregate AHT cannot grow without row references");
	if (old_aht->capacity >= kMaxSegmentedAhtCapacity)
		ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("pg_yaap: segmented aggregate exceeds maximum AHT capacity")));
	uint32_t new_capacity = std::max(old_aht->capacity * 2u, target_capacity);
	if (new_capacity > kMaxSegmentedAhtCapacity)
		new_capacity = kMaxSegmentedAhtCapacity;
	const dsa_pointer new_dp = YaapDsaAllocate(ctx.dsa,
		AggregateHashTableAllocSize(new_capacity));
	auto *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_dp));
	AggregateHashTableInit(new_aht, new_capacity, InvalidDsaPointer);
	if (!DsaPointerIsValid(old_aht->row_refs_dp))
	{
		uint32_t init_refs = kInitialGlobalPartitionRows;
		if (DsaPointerIsValid(part.tdc_dp))
		{
			if (const auto *tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				tdc != nullptr && tdc->row_capacity > 0)
				init_refs = std::max<uint32_t>(256u, tdc->row_capacity);
		}
		AggregateHashTableEnableSegmentRefs(ctx.dsa, new_aht, init_refs);
	}
	else
	{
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
	}
	const dsa_pointer old_dp = part.aht_dp;
	part.aht_dp = new_dp;
	DestroyAht(ctx, old_dp);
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

}  /* namespace */

static uint64_t
FreePartitionBypassBlocks(ExecCtx &ctx, HashAggPartition &part)
{
	auto *buf_state = ResolveBufferState(ctx);
	uint64_t freed_bytes = 0;
	while (DsaPointerIsValid(part.bypass_head_dp))
	{
		const dsa_pointer bdp = part.bypass_head_dp;
		auto *block = static_cast<const HashAggBypassBlock *>(dsa_get_address(ctx.dsa, bdp));
		const dsa_pointer next_dp = block != nullptr ? block->next_dp : InvalidDsaPointer;
		part.bypass_head_dp = next_dp;
		dsa_free(ctx.dsa, bdp);
		if (buf_state != nullptr)
			buffer::YaapBufferReleaseExternalBytes(buf_state, kHashAggBypassBlockBytes);
		freed_bytes += kHashAggBypassBlockBytes;
	}
	part.bypass_tail_dp = InvalidDsaPointer;
	part.bypass_row_count = 0;
	return freed_bytes;
}

void
ReleasePartitionBacking(ExecCtx &ctx, HashAggPartition &part)
{
	auto *state = ResolveBufferState(ctx);
	CleanupPartitionSpillState(ctx, part);
	(void) FreePartitionBypassBlocks(ctx, part);
	if (DsaPointerIsValid(part.aht_dp))
		DestroyAht(ctx, part.aht_dp);
	if (DsaPointerIsValid(part.tdc_dp) && !part.segment_backed)
	{
		if (TupleDataCollection *tdc = ResolveTdc(ctx.dsa, part.tdc_dp))
			FreeAggListBlocksForTdc(ctx.dsa, ResolveLayout(ctx.dsa, tdc->layout_dp), tdc, state);
		dsa_free(ctx.dsa, part.tdc_dp);
	}
	if (part.segment_backed)
	{
		for (dsa_pointer desc_dp = part.segment_first_desc_dp;
			 DsaPointerIsValid(desc_dp);)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, desc_dp));
			if (segment == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: hash aggregate segment descriptor missing during release")));
			const dsa_pointer next_dp = segment->chain_next_dp;
			const uint32_t cur_seg_state = pg_atomic_read_u32(&segment->state);
			if (cur_seg_state !=
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
				cur_seg_state !=
					static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) &&
				DsaPointerIsValid(segment->payload_dp))
			{
				if (auto *seg_tdc = ResolveTdc(ctx.dsa, segment->payload_dp))
					FreeAggListBlocksForTdc(ctx.dsa,
						ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
			}
			if (cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			{
				buffer::YaapSharedSegmentSeal(segment);
				buffer::YaapSharedSegmentPublish(segment);
			}
			else if (cur_seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::SEALED_LOCAL))
			{
				buffer::YaapSharedSegmentPublish(segment);
			}
			else if (cur_seg_state !=
						 static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) &&
					 cur_seg_state !=
						 static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
			{
				desc_dp = next_dp;
				continue;
			}
			const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
				segment->generation};
			const bool discard_resident = (state == nullptr || buffer::YaapBufferOverSoftLimit(state));
			if (state == nullptr || !buffer::YaapSharedSegmentRetire(
					ctx.dsa, state, part.segment_arena_dp, handle, discard_resident))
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
	part.bypass_local_aht = false;
	part.bypass_head_dp = InvalidDsaPointer;
	part.bypass_tail_dp = InvalidDsaPointer;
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
	if (layout == nullptr || partition_count == 0)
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

bool
TryInitSegmentBackedTdc(ExecCtx &ctx, HashAggPartition &part,
						 dsa_pointer layout_dp, const TupleDataLayout *layout,
							 uint32_t partition_count, uint32_t row_capacity,
							 bool allow_wide_worker_strings,
							 bool prefer_large_arena)
{
	if (!CanUseSegmentBackedLocalTdc(layout, partition_count) ||
		ctx.control == nullptr ||
		!DsaPointerIsValid(ctx.control->shared_segment_arena_root))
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
		if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
			freed += buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->large_shared_segment_arena_root,
				&ctx.control->spill_fileset, ctx.mcxt, need);
		if (freed < need && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			(void) buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, state,
				ctx.control->shared_segment_arena_root,
				&ctx.control->spill_fileset, ctx.mcxt, need - freed);
	}
	const bool needs_zero_payload = TdcLayoutHasAnyString(layout) || TdcLayoutHasListAgg(layout);
	const buffer::YaapSegmentHandle handle = buffer::YaapSharedSegmentArenaAllocate(
		ctx.dsa, state, arena_dp, ExecutionTaskSlot(ctx), 0, needs_zero_payload);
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

void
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

void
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


void
EnsureHashAggGlobalSegmentResident(ExecCtx &ctx,
								   dsa_pointer arena_dp,
								   buffer::YaapSharedSegmentDesc *segment,
								   HashAggPartition *partitions,
								   uint32_t partition_count,
								   uint32_t current_part_id,
								   HashAggGlobalSinkState *global)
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

void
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
		if (pg_atomic_read_u32(&segment->state) !=
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
			DsaPointerIsValid(segment->payload_dp))
		{
			if (auto *seg_tdc = ResolveTdc(ctx.dsa, segment->payload_dp))
				FreeAggListBlocksForTdc(ctx.dsa,
					ResolveLayout(ctx.dsa, seg_tdc->layout_dp), seg_tdc, state);
		}
		const dsa_pointer next_dp = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
			segment->generation};
		const bool discard_resident = buffer::YaapBufferOverSoftLimit(state);
		if (!buffer::YaapSharedSegmentRetire(ctx.dsa, state, part.segment_arena_dp, handle, discard_resident))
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
	part.bypass_local_aht = false;
	part.bypass_head_dp = InvalidDsaPointer;
	part.bypass_tail_dp = InvalidDsaPointer;
	part.bypass_row_count = 0;
}


void
AllocAhtForTdc(ExecCtx &ctx,
               dsa_pointer tdc_dp,
               uint32_t max_groups,
               dsa_pointer *out_aht_dp,
               AggregateHashTable **out_aht)
{
	const uint32_t capacity = AggregateHashTableChooseCapacity(max_groups);
	*out_aht_dp = YaapDsaAllocate(ctx.dsa, AggregateHashTableAllocSize(capacity));
	*out_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, *out_aht_dp));
	AggregateHashTableInit(*out_aht, capacity, tdc_dp);
}


void
GrowSegmentedLocalAht(ExecCtx &ctx, HashAggPartition &part,
					 uint32_t row_count, const TupleDataLayout *layout)
{
	GrowSegmentedAhtToCapacity(ctx, part, row_count, layout, 0);
}

void
ResizeAhtForTdc(ExecCtx &ctx,
                dsa_pointer tdc_dp,
                TupleDataCollection *tdc,
                const TupleDataLayout *layout,
                dsa_pointer *aht_dp,
                uint32_t extra_rows)
{
	dsa_pointer old_aht_dp = *aht_dp;
	AggregateHashTable *old_aht = ResolveAht(ctx.dsa, *aht_dp);
	if (old_aht == nullptr)
		return;
	const uint64_t total_rows = static_cast<uint64_t>(
		pg_atomic_read_u32(&tdc->row_count)) + extra_rows;
	if (!AggregateHashTableNeedsResizeForCount(old_aht->capacity, total_rows))
		return;

	uint32_t new_capacity = old_aht->capacity << 1;
	while (AggregateHashTableNeedsResizeForCount(new_capacity, total_rows) &&
		   new_capacity < (1u << 27))
		new_capacity <<= 1;
	dsa_pointer new_aht_dp = YaapDsaAllocate(ctx.dsa, AggregateHashTableAllocSize(new_capacity));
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


void
GrowTdcForPartition(ExecCtx &ctx,
                    dsa_pointer layout_dp,
                    const TupleDataLayout *layout,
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

	if (old_count > 0 && !TdcLayoutHasAnyString(layout) && !TdcLayoutHasStringAgg(layout))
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
	dsa_pointer new_aht_dp = YaapDsaAllocate(ctx.dsa, AggregateHashTableAllocSize(capacity));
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

	if (old_count > 0 && !TdcLayoutHasAnyString(layout) && !TdcLayoutHasStringAgg(layout))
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

	part.tdc_dp = new_tdc_dp;
	if (part.bypass_local_aht)
	{
		part.aht_dp = InvalidDsaPointer;
		if (DsaPointerIsValid(old_aht_dp))
			DestroyAht(ctx, old_aht_dp);
	}
	else
	{
		const uint32_t capacity = AggregateHashTableChooseCapacity(new_capacity);
		dsa_pointer new_aht_dp = YaapDsaAllocate(ctx.dsa, AggregateHashTableAllocSize(capacity));
		AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(dsa_get_address(ctx.dsa, new_aht_dp));
		AggregateHashTableInit(new_aht, capacity, new_tdc_dp);
		AggregateHashTableRehash(new_aht, new_tdc, layout);
		part.aht_dp = new_aht_dp;
		DestroyAht(ctx, old_aht_dp);
	}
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


void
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

		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = TdcStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		TdcStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: hash aggregate TDC copy ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout),
			layout->validity_width);
}

void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	CopyTdcGroupColumns(layout, src_tdc, src_row, dst_tdc, dst_row);

	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = aggs[agg_idx];
		if (agg.kind == TdcAggKind::MIN_STRING || agg.kind == TdcAggKind::MAX_STRING)
		{
			TdcStringRef src_ref;
			std::memcpy(&src_ref, src_row + agg.offset, sizeof(src_ref));
			if (IsUninitializedTdcStringAgg(src_ref))
			{
				std::memcpy(dst_row + agg.offset, &src_ref, sizeof(src_ref));
				continue;
			}
			const char *src_ptr = TdcStringRefDataPtr(src_ref,
				src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
			TdcStringRef dst_ref;
			if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
				elog(ERROR, "pg_yaap: hash aggregate TDC copy ran out of heap (string agg)");
			std::memcpy(dst_row + agg.offset, &dst_ref, sizeof(dst_ref));
			continue;
		}
		const uint16_t width = TupleDataLayoutAggregateWidth(agg.kind);
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, width);
	}
}

}  /* namespace hash_agg_detail */

using namespace hash_agg_detail;

namespace {

/* The scheduler assigns one COMBINE task per global partition.  The legacy
 * leader-partial path also uses this helper, under the partition LWLock. */
static void
CombineTdcIntoGlobal(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, const TupleDataCollection *local_tdc,
	uint32_t partition_id = UINT32_MAX, bool src_rows_unique = true,
	hash_agg_detail::HashAggDirectPackedCombineCtx *direct_ctx = nullptr)
{
	if (global_part.segment_backed)
	{
		CombineLocalRowsIntoSegmentedGlobal(ctx, global_part, local_tdc,
			global.layout_dp, global.layout, &global, partition_id, src_rows_unique,
			direct_ctx);
		return;
	}
	const uint32_t count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&local_tdc->row_count));
	if (count == 0)
		return;
	const bool has_strings = TdcLayoutHasAnyString(global.layout);
	constexpr uint32_t kCombineBatch = 64;
	std::array<uint64_t, kCombineBatch> hashes;

	TupleDataCollection *tdc = ResolveTdc(ctx.dsa, global_part.tdc_dp);
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate partition TDC missing");
	AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
	if (aht == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate partition AHT missing");
	const bool fast_unique_insert = src_rows_unique && (pg_atomic_read_u32(&tdc->row_count) == 0);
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
		while (AggregateHashTableNeedsResizeForCount(
			   aht->capacity, static_cast<uint64_t>(pg_atomic_read_u32(&tdc->row_count)) + batch))
		{
			const uint32_t new_capacity = aht->capacity << 1;
			dsa_pointer old_aht_dp = global_part.aht_dp;
			dsa_pointer new_aht_dp = YaapDsaAllocate(ctx.dsa, AggregateHashTableAllocSize(new_capacity));
			AggregateHashTable *new_aht = static_cast<AggregateHashTable *>(
				dsa_get_address(ctx.dsa, new_aht_dp));
			AggregateHashTableInit(new_aht, new_capacity, global_part.tdc_dp);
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
	while (static_cast<uint64_t>(pg_atomic_read_u32(&group_tdc->row_count)) + new_count > group_tdc->row_capacity ||
		   !TupleDataCollectionHasSpaceForAppend(group_tdc, req_heap))
	{
		GrowTdcForPartition(ctx, global.layout_dp, global.layout, group_part, req_heap, new_count);
		group_tdc = ResolveTdc(ctx.dsa, group_part.tdc_dp);
	}
	ResizeAhtForTdc(ctx, group_part.tdc_dp, group_tdc, global.layout, &group_part.aht_dp, new_count);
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
						elog(ERROR, "pg_yaap: global distinct group TDC full");
					CopyTdcGroupColumns(global.layout, src_tdc, src_row, group_tdc, new_row);
					int64_t one = 1;
					std::memcpy(new_row + agg_off, &one, sizeof(one));
					AggregateHashTableSetSlot(group_aht, slot, tag, new_idx);
				});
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
	(void) IsSingleCountDistinctFastPath(global.layout, &distinct_agg_idx);
	const bool keyed = (global.layout->column_count > 0);
	const bool has_strings = TdcLayoutHasAnyString(global.distinct_layout);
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
		while (AggregateHashTableNeedsResizeForCount(
			   distinct_aht->capacity, static_cast<uint64_t>(pg_atomic_read_u32(&distinct_tdc->row_count)) + batch))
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
CombineLocalPartition(ExecCtx &ctx, HashAggGlobalSinkState &global,
	HashAggPartition &global_part, HashAggPartition &local_part, uint32_t partition_id,
	hash_agg_detail::HashAggDirectPackedCombineCtx *direct_ctx = nullptr)
{
	PrepareSegmentForRead(ctx, local_part);
	if (!local_part.segment_backed)
	{
		const auto *tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
		if (tdc != nullptr)
			CombineTdcIntoGlobal(ctx, global, global_part, tdc, partition_id,
				true, direct_ctx);
		auto *buf_state = ResolveBufferState(ctx);
		while (DsaPointerIsValid(local_part.bypass_head_dp))
		{
			const dsa_pointer bdp = local_part.bypass_head_dp;
			auto *block = static_cast<const HashAggBypassBlock *>(dsa_get_address(ctx.dsa, bdp));
			if (block == nullptr)
			{
				local_part.bypass_head_dp = InvalidDsaPointer;
				break;
			}
			const dsa_pointer next_dp = block->next_dp;
			if (pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&block->tdc.row_count)) > 0)
				CombineTdcIntoGlobal(ctx, global, global_part, &block->tdc, partition_id,
					false, direct_ctx);
			local_part.bypass_head_dp = next_dp;
			if (!DsaPointerIsValid(next_dp))
				local_part.bypass_tail_dp = InvalidDsaPointer;
			dsa_free(ctx.dsa, bdp);
			if (buf_state != nullptr)
				buffer::YaapBufferReleaseExternalBytes(buf_state, kHashAggBypassBlockBytes);
		}
		local_part.bypass_tail_dp = InvalidDsaPointer;
		local_part.bypass_row_count = 0;
		ReleasePartitionBacking(ctx, local_part);
		return;
	}
	MaybeSpillLocalPartition(ctx, local_part, partition_id);
	/* The local index is no longer used once the immutable chain is handed to
	 * combine.  Release it before reserving memory for a reload/global growth. */
	if (DsaPointerIsValid(local_part.aht_dp))
		DestroyAht(ctx, local_part.aht_dp);
	local_part.aht_dp = InvalidDsaPointer;
	auto *buffer_state = ResolveBufferState(ctx);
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
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
				CombineTdcIntoGlobal(ctx, global, global_part,
					static_cast<const TupleDataCollection *>(lease.data), partition_id,
					!local_part.bypass_local_aht, direct_ctx);
			});
		}
		PG_CATCH();
		{
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local_part.segment_arena_dp, &lease);
			PG_RE_THROW();
		}
		PG_END_TRY();
		buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local_part.segment_arena_dp, &lease);
		const bool discard_resident = (buffer_state == nullptr || buffer::YaapBufferOverSoftLimit(buffer_state));
		if (!buffer::YaapSharedSegmentRetire(ctx.dsa, buffer_state,
			local_part.segment_arena_dp, handle, discard_resident))
			elog(ERROR, "pg_yaap: local hash aggregate consumed segment retire failed");
		local_part.segment_first_desc_dp = next;
	}
	ReleasePartitionBacking(ctx, local_part);
}

static void
CombineOneSpilledBatch(ExecCtx &ctx, HashAggGlobalSinkState &global,
					   HashAggPartition &global_part, uint32_t partition_id,
					   const buffer::YaapSpillExtent &extent, bool batch_distinct,
					   bool rows_unique,
					   hash_agg_detail::HashAggDirectPackedCombineCtx *direct_ctx = nullptr)
{
	if (ctx.control == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: hash aggregate combine missing spill control")));
	MemoryContext batch_mcxt = AllocSetContextCreate(ctx.mcxt,
		"HashAggSpilledBatchReload", ALLOCSET_DEFAULT_SIZES);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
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
					CombineTdcIntoGlobal(ctx, global, global_part, reloaded, partition_id,
						rows_unique, direct_ctx);
			}
		});
	}
	PG_CATCH();
	{
		MemoryContextDelete(batch_mcxt);
		PG_RE_THROW();
	}
	PG_END_TRY();
	MemoryContextDelete(batch_mcxt);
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
	if (tdc == nullptr || (!local_part.bypass_local_aht && aht == nullptr))
		return;
	const uint32_t prev_rows = pg_atomic_read_u32(&tdc->row_count);
	if (prev_rows == 0)
		return;

	const bool distinct_local_mode = IsSingleCountDistinctFastPath(local.layout);
	const bool rows_unique = !local_part.bypass_local_aht;
	const TupleDataLayout *local_layout = distinct_local_mode ? local.distinct_layout : local.layout;
	const dsa_pointer local_layout_dp = distinct_local_mode ? global.distinct_layout_dp : global.layout_dp;

	const uint32_t global_idx = part_idx & global.payload->partition_mask;
	HashAggPartition &global_part = global.partitions[global_idx];
	if (ctx.control != nullptr && !TdcLayoutHasListAgg(local_layout))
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
		batch->rows_unique = rows_unique;
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
		batch->next_dp = global_part.local_spill_head_dp;
		global_part.local_spill_head_dp = batch_dp;
		LWLockRelease(&global_part.mutex);
	}
	else
	{
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
				if (distinct_local_mode)
					CombineDistinctTdcIntoGlobal(ctx, global, global_idx, tdc);
				else
					CombineTdcIntoGlobal(ctx, global, global_part, tdc, global_idx, rows_unique);
			});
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
		(aht != nullptr ? AggregateHashTableAllocSize(aht->capacity) : 0ULL);
	if (current_bytes <= budget_bytes)
	{
		/* Clear previously used row slots because flat TDC aggregate states
		 * (COUNT/SUM/AVG) assume zero-initialized backing on append. */
		FreeAggListBlocksForTdc(ctx.dsa, local_layout, tdc, ResolveBufferState(ctx));
		std::memset(tdc->rows, 0, static_cast<size_t>(prev_rows) * tdc->row_width);
		pg_atomic_write_u32(&tdc->row_count, 0);
		pg_atomic_write_u32(&tdc->heap_used, 0);
		if (aht != nullptr)
			AggregateHashTableInit(aht, aht->capacity, local_part.tdc_dp);
		return;
	}

	/* An oversized local partition (e.g. a single large string batch) must
	 * release its surplus DSA instead of keeping it pinned across workers. */
	const bool keep_bypass = local_part.bypass_local_aht;
	ReleasePartitionBacking(ctx, local_part);
	local_part.bypass_local_aht = keep_bypass;
	const uint32_t init_rows = local.initial_partition_rows > 0
		? local.initial_partition_rows : 256u;
	const uint32_t init_heap = TupleDataCollectionDefaultHeapCapacity(local_layout, init_rows);
	local_part.tdc_dp = TupleDataCollectionAllocate(ctx.dsa, init_rows,
		local_layout->row_width, init_heap);
	auto *fresh_tdc = ResolveTdc(ctx.dsa, local_part.tdc_dp);
	TupleDataCollectionInit(fresh_tdc, init_rows, local_layout->row_width,
		local_layout_dp, init_heap);
	if (!keep_bypass)
	{
		AggregateHashTable *fresh_aht = nullptr;
		AllocAhtForTdc(ctx, local_part.tdc_dp, init_rows, &local_part.aht_dp, &fresh_aht);
	}
}

void
FlushBypassPartitionToSpill(ExecCtx &ctx,
                            HashAggGlobalSinkState &global,
                            HashAggLocalSinkState &local,
                            uint32_t part_idx)
{
	HashAggPartition &local_part = local.local_partitions[part_idx];
	if (!DsaPointerIsValid(local_part.bypass_head_dp))
		return;
	const uint32_t global_idx = part_idx & global.payload->partition_mask;
	HashAggPartition &global_part = global.partitions[global_idx];

	if (ctx.control != nullptr)
	{
		uint64_t total_rows = 0;
		uint32_t row_width = local.layout != nullptr ? local.layout->row_width : 0;
		for (dsa_pointer bdp = local_part.bypass_head_dp; DsaPointerIsValid(bdp);)
		{
			auto *block = static_cast<HashAggBypassBlock *>(dsa_get_address(ctx.dsa, bdp));
			if (block == nullptr)
				break;
			const uint32_t rows = pg_atomic_read_u32(&block->tdc.row_count);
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
			/* Coalesce all 64 KiB bypass blocks for this partition into a single
			 * contiguous TDC spill file (<= 64 files per flush instead of
			 * thousands of tiny 64 KiB files). */
			const uint32_t merged_rows = static_cast<uint32_t>(total_rows);
			const size_t merged_bytes = offsetof(TupleDataCollection, rows) +
				static_cast<size_t>(merged_rows) * row_width;
			auto *volatile merged = static_cast<TupleDataCollection *>(
				MemoryContextAllocHuge(CurrentMemoryContext, merged_bytes));
			TupleDataCollectionInit(merged, merged_rows, row_width, local.layout_dp, 0);
			uint8_t *dst = merged->rows;
			for (dsa_pointer bdp = local_part.bypass_head_dp; DsaPointerIsValid(bdp);)
			{
				auto *block = static_cast<HashAggBypassBlock *>(dsa_get_address(ctx.dsa, bdp));
				if (block == nullptr)
					break;
				const uint32_t rows = pg_atomic_read_u32(&block->tdc.row_count);
				if (rows > 0)
				{
					const size_t bytes = static_cast<size_t>(rows) * row_width;
					std::memcpy(dst, block->tdc.rows, bytes);
					dst += bytes;
					pg_atomic_write_u32(&block->tdc.row_count, 0);
				}
				bdp = block->next_dp;
			}
			pg_atomic_write_u32(&merged->row_count, merged_rows);

			buffer::YaapSpillExtent extent{};
			PG_TRY();
			{
				buffer::YaapSpillStore spill(ctx.mcxt);
				char prefix[96];
				const uint64_t seq = ++local.spill_seq;
				std::snprintf(prefix, sizeof(prefix), "pg_yaap_lbypass_%u_%u_%llu",
					static_cast<unsigned>(MyProcPid), part_idx,
					static_cast<unsigned long long>(seq));
				spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
				if (!buffer::YaapSegmentedTdcSpill(merged, &spill, &extent))
					ereport(ERROR, (errmsg("pg_yaap: hash aggregate bypass spill failed")));
			}
			PG_CATCH();
			{
				pfree(merged);
				PG_RE_THROW();
			}
			PG_END_TRY();
			pfree(merged);

			const dsa_pointer batch_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(HashAggSpilledBatch));
			auto *batch = static_cast<HashAggSpilledBatch *>(dsa_get_address(ctx.dsa, batch_dp));
			batch->extent = extent;
			batch->row_count = merged_rows;
			batch->is_distinct = false;
			batch->rows_unique = false;
			::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			batch->next_dp = global_part.local_spill_head_dp;
			global_part.local_spill_head_dp = batch_dp;
			LWLockRelease(&global_part.mutex);
		}
	}
	else
	{
		for (dsa_pointer bdp = local_part.bypass_head_dp; DsaPointerIsValid(bdp);)
		{
			auto *block = static_cast<HashAggBypassBlock *>(dsa_get_address(ctx.dsa, bdp));
			if (block == nullptr)
				break;
			const uint32_t rows = pg_atomic_read_u32(&block->tdc.row_count);
			if (rows > 0)
			{
				::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
				PG_TRY();
				{
					yaap::postgres::InvokeWithCppToPgBridge([&]() {
						CombineTdcIntoGlobal(ctx, global, global_part, &block->tdc, global_idx, false);
					});
				}
				PG_CATCH();
				{
					LWLockRelease(&global_part.mutex);
					PG_RE_THROW();
				}
				PG_END_TRY();
				LWLockRelease(&global_part.mutex);
				pg_atomic_write_u32(&block->tdc.row_count, 0);
			}
			bdp = block->next_dp;
		}
	}
	const uint64_t freed_bytes = FreePartitionBypassBlocks(ctx, local_part);
	local.bypass_slab_bytes = (local.bypass_slab_bytes > freed_bytes)
		? (local.bypass_slab_bytes - freed_bytes)
		: 0;
}

void
ReleaseWorkerBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload, uint32_t slot)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_bypass_slabs_dp) ||
		slot >= payload->local_state_slot_count)
		return;
	auto *slabs = ResolveLocalBypassSlabs(ctx.dsa, payload);
	if (slabs == nullptr)
		return;
	dsa_pointer slab_dp = slabs[slot];
	slabs[slot] = InvalidDsaPointer;
	auto *buf_state = ResolveBufferState(ctx);
	while (DsaPointerIsValid(slab_dp))
	{
		auto *hdr = static_cast<HashAggBypassSlabHeader *>(dsa_get_address(ctx.dsa, slab_dp));
		const dsa_pointer next_dp = hdr != nullptr ? hdr->next_slab_dp : InvalidDsaPointer;
		dsa_free(ctx.dsa, slab_dp);
		if (buf_state != nullptr)
			buffer::YaapBufferReleaseExternalBytes(buf_state, kHashAggBypassSlabBytes);
		slab_dp = next_dp;
	}
}

void
ReleaseLocalBypassSlabs(ExecCtx &ctx, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_bypass_slabs_dp))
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
	const bool is_distinct = IsSingleCountDistinctFastPath(global.layout);
	if (has_distinct && !is_distinct)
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
			::pg_yaap::pipeline::YaapLWLockAcquireTraced(&part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
			PG_TRY();
			{
				yaap::postgres::InvokeWithCppToPgBridge([&]() {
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
				});
			}
			PG_CATCH();
			{
				LWLockRelease(&part.mutex);
				PG_RE_THROW();
			}
			PG_END_TRY();
			LWLockRelease(&part.mutex);
		}
		ReleaseWorkerBypassSlabs(ctx, global.payload, ExecutionTaskSlot(ctx));
		local.bypass_slab_dp = InvalidDsaPointer;
		local.bypass_slab_base = nullptr;
		local.bypass_slab_offset = 0;
		local.bypass_slab_capacity = 0;
		local.bypass_slab_bytes = 0;
		return SinkCombineResultType::FINISHED;
	}
	if (input.partition_id >= global.partition_count)
		elog(ERROR, "pg_yaap: hash aggregate combine partition %u out of range", input.partition_id);
	dsa_pointer *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	if (registry == nullptr)
		elog(ERROR, "pg_yaap: hash aggregate local registry missing");
	HashAggPartition &global_part = global.partitions[input.partition_id];
	bool cancelled = false;
	HashAggDirectPackedCombineCtx direct_ctx;
	HashAggDirectPackedCombineCtx *direct_ptr = nullptr;
	::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global_part.mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_AGGREGATE_PARTITION);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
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
				else
				{
					if (const auto *ltdc = ResolveTdc(ctx.dsa, lp.tdc_dp); ltdc != nullptr)
						total_incoming_rows += pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&ltdc->row_count));
					total_incoming_rows += lp.bypass_row_count;
				}
			}
			if (total_incoming_rows > 0 && global_part.segment_backed)
			{
				EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
				AggregateHashTable *aht = ResolveAht(ctx.dsa, global_part.aht_dp);
				const uint32_t desired_cap = ChooseCombineAhtCapacity(
					ctx, global_part.segment_row_count + total_incoming_rows,
					EffectiveWorkerCount(ctx));
				auto *buf_state = ResolveBufferState(ctx);
				auto *tail = DsaPointerIsValid(global_part.segment_desc_dp)
					? static_cast<buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(ctx.dsa, global_part.segment_desc_dp))
					: nullptr;
				auto *tail_store = (tail != nullptr && DsaPointerIsValid(tail->payload_dp))
					? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, tail->payload_dp))
					: nullptr;
				const uint64_t max_needed_segs = (tail_store != nullptr && tail_store->row_capacity > 0)
					? (1ULL + (total_incoming_rows + tail_store->row_capacity - 1ULL) / tail_store->row_capacity)
					: UINT64_MAX;
				const uint64_t est_part_bytes =
					total_incoming_rows * (global.layout != nullptr ? global.layout->row_width : 0ULL) +
					AggregateHashTableAllocSize(std::max<uint32_t>(
						aht != nullptr ? aht->capacity : 32u, desired_cap));
				const bool can_direct_packed =
					aht != nullptr &&
					!DsaPointerIsValid(aht->row_refs_dp) &&
					global_part.segment_row_count == 0 &&
					global_part.segment_first_desc_dp == global_part.segment_desc_dp &&
					global.layout != nullptr &&
					!TdcLayoutHasAnyString(global.layout) &&
					!TdcLayoutHasListAgg(global.layout) &&
					tail != nullptr &&
					pg_atomic_read_u32(&tail->state) ==
						static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) &&
					tail_store != nullptr &&
					tail_store->row_capacity > 0 &&
					tail_store->row_capacity <= 65536u &&
					pg_atomic_read_u32(&tail_store->row_count) == 0 &&
					max_needed_segs <= HashAggDirectPackedCombineCtx::kMaxSegs &&
					buf_state != nullptr &&
					est_part_bytes <= std::max<uint64_t>(buf_state->soft_limit / 4u, 2ULL * 1024ULL * 1024ULL);

				if (can_direct_packed)
				{
					if (desired_cap > aht->capacity)
					{
						const dsa_pointer new_dp = YaapDsaAllocate(ctx.dsa,
							AggregateHashTableAllocSize(desired_cap));
						auto *new_aht = static_cast<AggregateHashTable *>(
							dsa_get_address(ctx.dsa, new_dp));
						AggregateHashTableInit(new_aht, desired_cap, InvalidDsaPointer);
						const dsa_pointer old_dp = global_part.aht_dp;
						global_part.aht_dp = new_dp;
						DestroyAht(ctx, old_dp);
						aht = new_aht;
					}
					const uint32_t init_segs = static_cast<uint32_t>(
						std::min<uint64_t>(HashAggDirectPackedCombineCtx::kMaxSegs,
							std::max<uint64_t>(32u, max_needed_segs + 16u)));
					direct_ctx.dsa = ctx.dsa;
					direct_ctx.arena_dp = global_part.segment_arena_dp;
					direct_ctx.seg_stores.assign(init_segs, nullptr);
					direct_ctx.seg_leases.resize(init_segs);
					direct_ctx.seg_stores[0] = tail_store;
					direct_ctx.seg_count = 1u;
					direct_ptr = &direct_ctx;
				}
				else if (aht != nullptr && desired_cap > aht->capacity)
				{
					GrowSegmentedAhtToCapacity(ctx, global_part, global_part.segment_row_count,
						global.layout, desired_cap);
				}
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
			const bool batch_rows_unique = batch->rows_unique;
			global_part.local_spill_head_dp = batch->next_dp;
			dsa_free(ctx.dsa, batch_dp);

			EvictCompletedGlobalHashAggPartitions(ctx, global, input.partition_id);
			CombineOneSpilledBatch(ctx, global, global_part, input.partition_id,
				extent, batch_distinct, batch_rows_unique,
				batch_distinct ? nullptr : direct_ptr);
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
				CombineLocalPartition(ctx, global, global_part, parts[input.partition_id],
					input.partition_id, direct_ptr);
		}

		direct_ctx.ReleaseLeases();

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
		});
	}
	PG_CATCH();
	{
		direct_ctx.ReleaseLeases();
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

}  /* namespace pipeline */
}  /* namespace pg_yaap */
