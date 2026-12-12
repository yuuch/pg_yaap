#include "operators/join/exec_hash_join_internal.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/runtime_dsm.hpp"
#include "common/trace_probe.hpp"

namespace pg_yaap {
namespace pipeline {

using namespace hash_join_detail;

namespace {

static uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap_parallel_max_workers));
}

static uint32_t
HashJoinChoosePartitionCount(const ExecCtx &ctx,
							 uint32_t workers,
							 uint64_t estimated_rows = 0,
							 dsa_pointer arena_dp = InvalidDsaPointer,
							 bool build_rows_use_keys = false)
{
	if (workers <= 1)
		return 1;
	uint32_t target;
	if (estimated_rows > 0 && estimated_rows <= 2048u)
		target = 2u;
	else if (estimated_rows > 0 && estimated_rows <= 16384u)
		target = 4u;
	else if (estimated_rows > 0 && estimated_rows <= 262144u)
		target = 8u;
	else if (estimated_rows > 0 && estimated_rows <= 2500000u)
		target = 16u;
	else
		target = std::min<uint32_t>(16u, std::max<uint32_t>(8u, workers));

	uint32_t partitions = 2u;
	while (partitions < target)
		partitions <<= 1;
	partitions = std::min<uint32_t>(32u, std::max<uint32_t>(2u, partitions));

	/* A producer may hold a key and (when not unified) payload tail for every
	 * radix partition. Bound that initial working set across execution processes. */
	if (ctx.control != nullptr && DsaPointerIsValid(ctx.control->buffer_state_root))
	{
		auto *budget = static_cast<buffer::YaapBufferSharedState *>(
			dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
		const dsa_pointer eff_arena_dp = DsaPointerIsValid(arena_dp)
			? arena_dp : ctx.control->large_shared_segment_arena_root;
		auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, eff_arena_dp);
		if (budget != nullptr && arena != nullptr)
		{
			const uint64_t writers = build_rows_use_keys ? 1u : 2u;
			const uint64_t tail_bytes = static_cast<uint64_t>(workers) *
				writers * arena->segment_size;
			while (partitions > 2u && tail_bytes * partitions > budget->hard_limit / 2u)
				partitions >>= 1;
		}
	}
	return partitions;
}

static uint32_t
HashJoinPartitionShift(uint32_t partition_count)
{
	uint32_t bits = 0;
	for (uint32_t n = partition_count; n > 1; n >>= 1)
		++bits;
	return 64u - bits;
}

static uint32_t
HashJoinInitialRows(uint32_t estimated_rows)
{
	return std::max<uint32_t>(1024u, std::min<uint32_t>(estimated_rows, HASH_JOIN_MAX_INITIAL_ROWS));
}

static void
InitializeRuntimeFilterStorage(ExecCtx &ctx, HashJoinRuntimeFilter *rf)
{
	if (rf == nullptr || DsaPointerIsValid(rf->words_dp))
		return;
	const uint64_t est = std::max<uint64_t>(rf->estimated_rows, 1024u);
	/* Target ~16 bits/key (est / 4 uint64 words), clamped to [2 KB, 8 MB]
	 * and capped at hard_limit / 16 so tight-memory queries never OOM. */
	uint64_t max_bytes = UINT64_C(8) * 1024 * 1024;
	if (ctx.control != nullptr && DsaPointerIsValid(ctx.control->buffer_state_root))
	{
		const auto *budget = static_cast<const buffer::YaapBufferSharedState *>(
			dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
		if (budget != nullptr && budget->hard_limit > 0)
			max_bytes = std::min(max_bytes, budget->hard_limit / 16u);
	}
	const uint64_t max_words = max_bytes / sizeof(uint64_t);
	if (max_words < 256u)
		return;
	const uint64_t target_words = std::max<uint64_t>(256u, est / 4u);
	uint32_t words = 256u;
	while (words < target_words && static_cast<uint64_t>(words) * 2u <= max_words)
		words <<= 1;
	dsa_pointer words_dp = dsa_allocate_extended(
		ctx.dsa,
		static_cast<size_t>(words) * sizeof(uint64_t),
		DSA_ALLOC_ZERO | DSA_ALLOC_NO_OOM);
	if (!DsaPointerIsValid(words_dp))
		return;
	rf->words_dp = words_dp;
	rf->num_words = words;
	rf->word_mask = words - 1u;
}

static void
PublishLocalRuntimeFilter(HashJoinGlobalSinkState &global, HashJoinLocalSinkState &local)
{
	for (uint8_t rfi = 0;
	     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
	     ++rfi)
	{
		auto *rf = global.runtime_filters[rfi];
		auto &lrfs = local.rf_states[rfi];
		if (rf == nullptr || lrfs.published)
			continue;
		lrfs.published = true;
		if (lrfs.rows == 0)
			continue;
		SpinLockAcquire(&rf->mutex);
		if (lrfs.min_val < rf->min_val)
			rf->min_val = lrfs.min_val;
		if (lrfs.max_val > rf->max_val)
			rf->max_val = lrfs.max_val;
		rf->total_rows += lrfs.rows;
		SpinLockRelease(&rf->mutex);
	}
}

static void
PublishLocalKeyRange(HashJoinGlobalSinkState &global, HashJoinLocalSinkState &local)
{
	if (global.payload == nullptr || global.payload->build_key_range_tracked == 0 || local.key_range_published)
		return;
	local.key_range_published = true;
	if (local.local_non_null_key_rows == 0)
		return;
	LWLockAcquire(&global.payload->mutex, LW_EXCLUSIVE);
	if (local.local_key_min < global.payload->build_key_min)
		global.payload->build_key_min = local.local_key_min;
	if (local.local_key_max > global.payload->build_key_max)
		global.payload->build_key_max = local.local_key_max;
	global.payload->build_non_null_key_rows += local.local_non_null_key_rows;
	LWLockRelease(&global.payload->mutex);
}

static void
FinalizeRuntimeFilter(HashJoinRuntimeFilter *rf)
{
	if (rf == nullptr || pg_atomic_read_u32(&rf->ready) != 0)
		return;
	rf->empty_build = (rf->total_rows == 0) ? 1 : 0;
	rf->has_minmax = (rf->total_rows > 0) ? 1 : 0;
	rf->bloom_usable = (rf->total_rows > 0 &&
	                    DsaPointerIsValid(rf->words_dp) &&
	                    rf->num_words > 0 &&
	                    rf->total_rows <= static_cast<uint64_t>(rf->num_words) * 24u) ? 1 : 0;
	pg_write_barrier();
	pg_atomic_write_u32(&rf->ready, 1u);
}

static void
FinalizeAllRuntimeFilters(HashJoinGlobalSinkState &global)
{
	for (uint8_t rfi = 0;
	     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
	     ++rfi)
		FinalizeRuntimeFilter(global.runtime_filters[rfi]);
}

static void
CopyBuildRow(const TupleDataLayout *layout,
	         const TupleDataCollection *src_tdc,
	         const uint8_t *src_row,
	         TupleDataCollection *dst_tdc,
	         uint8_t *dst_row)
{
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, src_row, col_idx))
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
			elog(ERROR, "pg_yaap: hash join build-row copy ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout),
			layout->validity_width);
}

static buffer::YaapSpillStore *
EnsureLocalSpillStore(ExecCtx &ctx, HashJoinLocalSinkState &local)
{
	if (ctx.control == nullptr)
		return nullptr;
	if (!local.spill_store)
	{
		local.spill_store = std::make_unique<buffer::YaapSpillStore>(ctx.mcxt);
		local.spill_store->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	return local.spill_store.get();
}

static bool
PartitionedHashJoinShouldSpill(buffer::YaapBufferSharedState *state)
{
	if (state == nullptr)
		return false;
	const uint64_t threshold = std::min<uint64_t>(state->soft_limit,
		(state->hard_limit * 5u) / 8u);
	return buffer::YaapBufferResidentBytes(state) > threshold;
}


static dsa_pointer
SelectHashJoinSegmentArena(const ExecCtx &ctx,
						   const TupleDataLayout *key_layout,
						   const TupleDataLayout *row_layout,
						   uint64_t estimated_rows = 0)
{
	if (ctx.control == nullptr || key_layout == nullptr || row_layout == nullptr)
		return InvalidDsaPointer;
	const uint64_t key_bytes_per_row = static_cast<uint64_t>(key_layout->row_width) +
		TupleDataCollectionDefaultHeapCapacity(key_layout, 1);
	const uint64_t row_bytes_per_row = static_cast<uint64_t>(row_layout->row_width) +
		TupleDataCollectionDefaultHeapCapacity(row_layout, 1);
	const uint64_t bytes_per_row = std::max(key_bytes_per_row, row_bytes_per_row);
	const uint64_t header_bytes = offsetof(TupleDataCollection, rows);
	if ((estimated_rows == 0 || estimated_rows <= 4000000u) &&
		DsaPointerIsValid(ctx.control->shared_segment_arena_root) && bytes_per_row > 0)
	{
		auto *small_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
			ctx.control->shared_segment_arena_root);
		if (small_arena != nullptr && small_arena->segment_size > header_bytes &&
			(small_arena->segment_size - header_bytes) / bytes_per_row >= 512u)
			return ctx.control->shared_segment_arena_root;
	}
	return ctx.control->large_shared_segment_arena_root;
}

static uint32_t
DirectHashJoinSegmentRows(const ExecCtx &ctx,
						  const TupleDataLayout *key_layout,
						  const TupleDataLayout *row_layout,
						  dsa_pointer arena_dp = InvalidDsaPointer,
						  uint64_t estimated_rows = 0,
						  bool build_rows_use_keys = false)
{
	if (ctx.control == nullptr || key_layout == nullptr || row_layout == nullptr)
		return 0;
	auto *buffer_state = ResolveBufferState(ctx);
	const dsa_pointer effective_arena_dp = DsaPointerIsValid(arena_dp)
		? arena_dp : SelectHashJoinSegmentArena(ctx, key_layout, row_layout, estimated_rows);
	auto *arena = buffer_state != nullptr && DsaPointerIsValid(effective_arena_dp)
		? buffer::YaapSharedSegmentArenaResolve(ctx.dsa, effective_arena_dp) : nullptr;
	if (arena == nullptr)
		return 0;
	/* A narrow TDC must fill its segment, rather than sealing a segment
	 * allocation after only 8192 small rows. Heap reservations are linear
	 * in row count; use the wider of the key and payload geometries so
	 * both writers fit without changing row-reference or spill layouts. */
	const uint64_t key_bytes_per_row = static_cast<uint64_t>(key_layout->row_width) +
		TupleDataCollectionDefaultHeapCapacity(key_layout, 1);
	const uint64_t row_bytes_per_row = static_cast<uint64_t>(row_layout->row_width) +
		TupleDataCollectionDefaultHeapCapacity(row_layout, 1);
	const uint64_t bytes_per_row = std::max(key_bytes_per_row, row_bytes_per_row);
	const uint64_t header_bytes = offsetof(TupleDataCollection, rows);
	if (bytes_per_row == 0 || arena->segment_size <= header_bytes)
		return 0;
	uint32_t rows = (arena->segment_size - header_bytes) / bytes_per_row;
	/* With a small query budget, partial partition tails must fill early
	 * enough for the existing build spill policy to reclaim them. */
	const uint64_t writers = build_rows_use_keys ? 1u : 2u;
	const uint64_t tail_bytes = static_cast<uint64_t>(EffectiveWorkerCount(ctx)) *
		HashJoinChoosePartitionCount(ctx, EffectiveWorkerCount(ctx), estimated_rows,
			effective_arena_dp, build_rows_use_keys) *
		writers * arena->segment_size;
	if (rows == 0)
		return 0;
	if (buffer_state->hard_limit < tail_bytes * 4u)
	{
		rows = std::min<uint32_t>(rows, 8192u);
		uint32_t rounded = 1u;
		while (rounded <= rows / 2u) rounded *= 2u;
		rows = rounded;
	}
	return rows;
}

static void
SpillDirectHashJoinTail(ExecCtx &ctx, buffer::YaapSegmentedTdc &tdc,
						const char *kind, bool force = false,
						buffer::YaapSpillStore *shared_spill = nullptr)
{
	if (ctx.control == nullptr || !tdc.active.IsValid())
		return;
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr ||
		(!force && !buffer::YaapBufferOverSoftLimit(buffer_state)))
		return;
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, tdc.arena_dp, tdc.active);
	if (segment == nullptr || pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		return;
	auto *store = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa,
		segment->payload_dp));
	if (store == nullptr || pg_atomic_read_u32(&store->row_count) == 0)
		return;
	/* Spill before the next append can force a successor allocation.  Waiting
	 * for half a segment is unsafe at the hard limit because one input chunk
	 * may consume the remaining space and require two resident segments. */
	buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &tdc);
	buffer::YaapSpillExtent extent{};
	const buffer::YaapSegmentHandle handle{segment->arena_id,
		segment->segment_id, segment->generation};
	auto spill_or_already_evicted = [&](buffer::YaapSpillStore *s) -> bool {
		if (buffer::YaapSharedSegmentSpill(ctx.dsa, buffer_state, handle,
			tdc.arena_dp, s, &extent))
			return true;
		const uint32_t state = pg_atomic_read_u32(&segment->state);
		return state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) ||
			state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED);
	};
	if (shared_spill != nullptr)
	{
		if (!spill_or_already_evicted(shared_spill))
			ereport(ERROR, (errmsg("pg_yaap: hash join tail spill failed")));
		return;
	}
	buffer::YaapSpillStore spill(ctx.mcxt);
	char prefix[128];
	std::snprintf(prefix, sizeof(prefix), "pg_yaap_hj_%u_%p_%u_%u_%s",
		static_cast<unsigned>(MyProcPid), static_cast<void *>(&tdc),
		segment->segment_id, segment->generation,
		kind != nullptr ? kind : "data");
	spill.AttachSharedFileSet(&ctx.control->spill_fileset, prefix);
	if (!spill_or_already_evicted(&spill))
		ereport(ERROR, (errmsg("pg_yaap: hash join tail spill failed")));
}

static void
SpillDirectHashJoinPublishedSegments(ExecCtx &ctx, buffer::YaapSegmentedTdc &tdc,
									const char *kind, bool force = false,
									buffer::YaapSpillStore *shared_spill = nullptr)
{
	if (ctx.control == nullptr || !tdc.first.IsValid())
		return;
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr)
		return;
	/* Cap resident published segments so wide rows cannot outrun soft-limit
	 * checks, while scaling with memory budget to avoid spilling at 8 MB. */
	const uint32_t max_resident_published = std::max<uint32_t>(
		32u,
		static_cast<uint32_t>(std::min<uint64_t>(
			UINT32_MAX, (buffer_state->soft_limit / 4u) / (256u * 1024u))));
	if (!force && !buffer::YaapBufferOverSoftLimit(buffer_state) &&
		tdc.segment_count <= max_resident_published)
		return;
	auto *first = buffer::YaapSharedSegmentResolve(ctx.dsa, tdc.arena_dp, tdc.first);
	if (first == nullptr)
		return;
	(void) kind;
	dsa_pointer start_dp = DsaPointerIsValid(tdc.spill_cursor_dp)
		? tdc.spill_cursor_dp : first->self_dp;
	std::unique_ptr<buffer::YaapSpillStore> fallback_spill;
	buffer::YaapSpillStore *spill_ptr = shared_spill;
	for (dsa_pointer dp = start_dp; DsaPointerIsValid(dp);)
	{
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, dp));
		if (segment == nullptr)
			return;
		const dsa_pointer next = segment->chain_next_dp;
		const uint32_t state = pg_atomic_read_u32(&segment->state);
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			if (spill_ptr == nullptr)
			{
				fallback_spill = std::make_unique<buffer::YaapSpillStore>(ctx.mcxt);
				fallback_spill->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
				spill_ptr = fallback_spill.get();
			}
			buffer::YaapSpillExtent extent{};
			const buffer::YaapSegmentHandle handle{segment->arena_id,
				segment->segment_id, segment->generation};
			if (!buffer::YaapSharedSegmentSpill(ctx.dsa, buffer_state, handle,
				tdc.arena_dp, spill_ptr, &extent))
			{
				tdc.spill_cursor_dp = dp;
				return;
			}
			tdc.spill_cursor_dp = DsaPointerIsValid(next) ? next : dp;
		}
		else if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			tdc.spill_cursor_dp = dp;
			break;
		}
		else
		{
			tdc.spill_cursor_dp = DsaPointerIsValid(next) ? next : dp;
		}
		dp = next;
	}
}

static bool
CanUseDirectSegmentedHashJoin(const ExecCtx &ctx,
								 const HashJoinGlobalSinkState &global,
								 dsa_pointer arena_dp,
								 uint64_t estimated_rows)
{
	if (!kEnableDirectSegmentedHashJoin)
		return false;
	if (ctx.control == nullptr || global.payload == nullptr ||
		global.build_key_layout == nullptr || global.build_layout == nullptr ||
		global.build_key_layout->column_count == 0 || global.build_key_layout->row_width == 0 ||
		global.build_layout->row_width == 0)
		return false;
	return DirectHashJoinSegmentRows(ctx, global.build_key_layout, global.build_layout,
		arena_dp, estimated_rows, global.payload->build_rows_use_keys) != 0;
}

static bool
SameHashJoinSpillExtent(const buffer::YaapSpillExtent &left,
						const buffer::YaapSpillExtent &right)
{
	return left.fileno == right.fileno && left.offset == right.offset &&
		left.bytes == right.bytes &&
		std::strcmp(left.file_name, right.file_name) == 0;
}

static inline bool
TdcNeedsGrowForChunkRow(const TupleDataLayout *layout,
	                  const TupleDataCollection *tdc,
	                  const PipelineChunk &chunk,
	                  uint16_t row_idx)
{
	return !TupleDataCollectionHasSpaceForAppend(
		tdc,
		TupleDataCollectionRequiredHeapBytesForChunkRow(layout, chunk, row_idx));
}

static inline bool
TdcNeedsGrowForStoredRow(const TupleDataLayout *layout,
	                    const TupleDataCollection *tdc,
	                    const TupleDataCollection *src_tdc,
	                    const uint8_t *src_row)
{
	return !TupleDataCollectionHasSpaceForAppend(
		tdc,
		TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row));
}


static void
GrowJoinTdc(ExecCtx &ctx,
	       const TupleDataLayout *layout,
	       dsa_pointer layout_dp,
	       dsa_pointer *tdc_dp,
	       uint32_t required_heap_bytes)
{
	dsa_pointer old_tdc_dp = *tdc_dp;
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, *tdc_dp);
	if (old_tdc == nullptr)
		elog(ERROR, "pg_yaap: hash join TDC missing during grow");

	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	uint32_t new_capacity = std::max(old_tdc->row_capacity * 2u, old_count + 1u);
	new_capacity = TupleDataCollectionClampRowCapacity(new_capacity,
		layout->row_width,
		required_heap_bytes,
		old_count + 1u);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	if (pg_yaap_trace_execution_path)
		ereport(LOG,
			(errmsg("pg_yaap hashjoin tdc grow old_count=%u old_capacity=%u new_capacity=%u row_width=%u heap_capacity=%u required_heap=%u",
				old_count,
				old_tdc->row_capacity,
				new_capacity,
				layout->row_width,
				heap_capacity,
				required_heap_bytes)));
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

	for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
		if (copied_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: hash join TDC grow overflow");
		const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
		CopyBuildRow(layout, old_tdc, src, new_tdc, dst);
	}

	*tdc_dp = new_tdc_dp;
	dsa_free(ctx.dsa, old_tdc_dp);
}

static void
UpdateHashJoinLocalBuildRegistry(ExecCtx &ctx,
	                            HashJoinSharedPayload *payload,
	                            HashJoinLocalSinkState &local)
{
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	if (registry == nullptr || ExecutionTaskSlot(ctx) >= payload->local_state_slot_count)
		elog(ERROR, "pg_yaap: hash join local build registry missing during grow");
	registry[ExecutionTaskSlot(ctx)].build_keys_dp = local.build_keys_dp;
	registry[ExecutionTaskSlot(ctx)].build_rows_dp = local.build_rows_dp;
}

static void
EnsureJoinLocalCapacity(ExecCtx &ctx,
	                  HashJoinSharedPayload *payload,
	                  dsa_pointer key_layout_dp,
	                  const TupleDataLayout *key_layout,
	                  dsa_pointer row_layout_dp,
	                  const TupleDataLayout *row_layout,
	                  HashJoinLocalSinkState &local,
	                  const PipelineChunk &chunk,
	                  uint16_t row_idx)
{
	while (TdcNeedsGrowForChunkRow(key_layout, local.build_keys, chunk, row_idx) ||
	       (!payload->build_rows_use_keys &&
	        TdcNeedsGrowForChunkRow(row_layout, local.build_rows, chunk, row_idx)))
	{
		if (TdcNeedsGrowForChunkRow(key_layout, local.build_keys, chunk, row_idx))
			GrowJoinTdc(ctx,
				key_layout,
				key_layout_dp,
				&local.build_keys_dp,
				TupleDataCollectionRequiredHeapBytesForChunkRow(key_layout, chunk, row_idx));
		if (!payload->build_rows_use_keys &&
			TdcNeedsGrowForChunkRow(row_layout, local.build_rows, chunk, row_idx))
			GrowJoinTdc(ctx,
				row_layout,
				row_layout_dp,
				&local.build_rows_dp,
				TupleDataCollectionRequiredHeapBytesForChunkRow(row_layout, chunk, row_idx));
		if (payload->build_rows_use_keys)
			local.build_rows_dp = local.build_keys_dp;
		local.build_keys = ResolveTdc(ctx.dsa, local.build_keys_dp);
		local.build_rows = payload->build_rows_use_keys
			? local.build_keys
			: ResolveTdc(ctx.dsa, local.build_rows_dp);
		if (local.build_keys == nullptr || local.build_rows == nullptr)
			elog(ERROR, "pg_yaap: hash join local build rows missing after grow");
		UpdateHashJoinLocalBuildRegistry(ctx, payload, local);
	}
}

static void
EnsureJoinGlobalCapacity(ExecCtx &ctx,
	                   HashJoinGlobalSinkState &global,
	                   const uint8_t *src_key_row,
	                   const TupleDataCollection *src_key_tdc,
	                   const uint8_t *src_row,
	                   const TupleDataCollection *src_row_tdc)
{
	const TupleDataLayout *store_key_layout =
		HashJoinStoredKeyLayout(global.build_key_layout, global.build_layout);
	const dsa_pointer store_key_layout_dp =
		HashJoinStoredKeyLayoutDp(global.build_key_layout, global.build_layout,
			global.build_key_layout_dp, global.build_layout_dp);
	global.build_keys = ResolveTdc(ctx.dsa, global.payload->build_keys_dp);
	global.build_rows = global.payload->build_rows_use_keys
		? global.build_keys
		: ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
	if (global.build_keys == nullptr || global.build_rows == nullptr)
		elog(ERROR, "pg_yaap: hash join global build rows missing before grow");
	while (TdcNeedsGrowForStoredRow(store_key_layout,
			global.build_keys,
			src_key_tdc,
			src_key_row) ||
	       (!global.payload->build_rows_use_keys &&
	        TdcNeedsGrowForStoredRow(global.build_layout,
			global.build_rows,
			src_row_tdc,
			src_row)))
	{
		if (TdcNeedsGrowForStoredRow(store_key_layout,
				global.build_keys,
				src_key_tdc,
				src_key_row))
			GrowJoinTdc(ctx,
				store_key_layout,
				store_key_layout_dp,
				&global.payload->build_keys_dp,
				TupleDataCollectionRequiredHeapBytesForRow(store_key_layout,
					src_key_tdc,
					src_key_row));
		if (!global.payload->build_rows_use_keys &&
			TdcNeedsGrowForStoredRow(global.build_layout,
				global.build_rows,
				src_row_tdc,
				src_row))
			GrowJoinTdc(ctx,
				global.build_layout,
				global.build_layout_dp,
				&global.payload->build_rows_dp,
				TupleDataCollectionRequiredHeapBytesForRow(global.build_layout,
					src_row_tdc,
					src_row));
		if (global.payload->build_rows_use_keys)
			global.payload->build_rows_dp = global.payload->build_keys_dp;
		global.build_keys = ResolveTdc(ctx.dsa, global.payload->build_keys_dp);
		global.build_rows = global.payload->build_rows_use_keys
			? global.build_keys
			: ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
		if (global.build_keys == nullptr || global.build_rows == nullptr)
			elog(ERROR, "pg_yaap: hash join global build rows missing after grow");
	}
}

static void
EnsureJoinPartitionCapacity(ExecCtx &ctx, HashJoinSharedPayload *payload,
		HashJoinPartition &part, const TupleDataLayout *key_layout,
		dsa_pointer key_layout_dp, const TupleDataLayout *row_layout,
		dsa_pointer row_layout_dp, const TupleDataCollection *src_keys,
		const uint8_t *src_key, const TupleDataCollection *src_rows, const uint8_t *src_row)
{
	auto *keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
	auto *rows = payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
	if (keys == nullptr || rows == nullptr)
		elog(ERROR, "pg_yaap: hash join partition build store missing");
	while (TdcNeedsGrowForStoredRow(key_layout, keys, src_keys, src_key) ||
		(!payload->build_rows_use_keys && TdcNeedsGrowForStoredRow(row_layout, rows, src_rows, src_row)))
	{
		if (TdcNeedsGrowForStoredRow(key_layout, keys, src_keys, src_key))
			GrowJoinTdc(ctx, key_layout, key_layout_dp, &part.build_keys_dp,
				TupleDataCollectionRequiredHeapBytesForRow(key_layout, src_keys, src_key));
		if (!payload->build_rows_use_keys && TdcNeedsGrowForStoredRow(row_layout, rows, src_rows, src_row))
			GrowJoinTdc(ctx, row_layout, row_layout_dp, &part.build_rows_dp,
				TupleDataCollectionRequiredHeapBytesForRow(row_layout, src_rows, src_row));
		if (payload->build_rows_use_keys)
			part.build_rows_dp = part.build_keys_dp;
		keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
		rows = payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
	}
}

static const uint8_t *
AcquireSegmentedHashJoinRow(ExecCtx &ctx, const HashJoinSharedPayload *payload,
								uint32_t row_idx, bool key, HashJoinReadWindow *window,
								TupleDataCollection **store)
{
	if (payload == nullptr || row_idx >= payload->segmented_row_count)
		return nullptr;
	return AcquireSegmentedHashJoinRowFromRefs(ctx, payload,
		key ? payload->build_key_refs_dp : payload->build_row_refs_dp,
		row_idx, window, key, store);
}

}  /* namespace */

namespace hash_join_detail {

bool
EvictOneHashJoinSegment(ExecCtx &ctx, const buffer::YaapSegmentHandle &exclude,
						uint64_t owner_tag)
{
	if (ctx.control == nullptr)
		return false;
	auto *buffer_state = ResolveBufferState(ctx);
	if (buffer_state == nullptr)
		return false;
	if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
		buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
			ctx.control->large_shared_segment_arena_root,
			&ctx.control->spill_fileset, ctx.mcxt, 1u, exclude, owner_tag) > 0)
		return true;
	if (DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
		buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
			ctx.control->shared_segment_arena_root,
			&ctx.control->spill_fileset, ctx.mcxt, 1u, exclude, owner_tag) > 0)
		return true;
	return false;
}


const uint8_t *
AcquireSegmentedHashJoinRowFromRefs(ExecCtx &ctx,
									const HashJoinSharedPayload *payload,
									dsa_pointer refs_dp,
									uint32_t row_idx,
									HashJoinReadWindow *window,
									bool key_row,
									TupleDataCollection **store,
									bool direct_reload_lease)
{
	if (payload == nullptr || window == nullptr || store == nullptr ||
		!DsaPointerIsValid(refs_dp) || !DsaPointerIsValid(payload->segment_arena_dp))
		return nullptr;
	auto *refs = static_cast<const buffer::YaapSegmentRowRefTable *>(
		dsa_get_address(ctx.dsa, refs_dp));
	const buffer::YaapSegmentRowRef *ref = buffer::YaapSegmentRowRefGet(ctx.dsa, refs, row_idx);
	if (ref == nullptr)
		return nullptr;
	auto *lease = window->Lease(key_row, ref->segment);
	if (lease == nullptr)
		return nullptr;
	if (lease->IsValid() && lease->handle.arena_id == ref->segment.arena_id &&
		lease->handle.segment_id == ref->segment.segment_id &&
		lease->handle.generation == ref->segment.generation)
	{
		*store = const_cast<TupleDataCollection *>(
			static_cast<const TupleDataCollection *>(lease->data));
		return TupleDataCollectionGetRowConst(*store, ref->row_index);
	}
	buffer::YaapSharedSegmentReleaseRead(ctx.dsa, payload->segment_arena_dp, lease);
	buffer::YaapSharedSegmentDesc *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
		payload->segment_arena_dp, ref->segment);
	if (segment == nullptr)
		return nullptr;
	for (uint32_t attempt = 0; attempt < 10000; ++attempt)
	{
		const uint32_t state = pg_atomic_read_u32(&segment->state);
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		{
			const bool acquired = buffer::YaapSharedSegmentAcquireRead(ctx.dsa,
				payload->segment_arena_dp, ref->segment, lease);
			if (acquired)
			{
				*store = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa,
					segment->payload_dp));
				if (*store == nullptr)
					ereport(ERROR, (errmsg("pg_yaap: hash join segment %u has no resident TDC after lease",
					segment->segment_id)));
				const uint8_t *row = TupleDataCollectionGetRowConst(*store, ref->row_index);
				if (row == nullptr)
					ereport(ERROR, (errmsg("pg_yaap: hash join segment %u ref row %u exceeds row_count %u",
					segment->segment_id, ref->row_index,
					pg_atomic_read_u32(&(*store)->row_count))));
				return row;
			}
			/* A spiller may have claimed the segment just before this reader. */
			CHECK_FOR_INTERRUPTS();
			continue;
		}
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
			continue;
		}
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING))
		{
			CHECK_FOR_INTERRUPTS();
			pg_usleep(kHashJoinSegmentWaitPollUs);
			continue;
		}
		if (state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
			return nullptr;
		if (ctx.control == nullptr)
			return nullptr;
		const buffer::YaapSpillExtent spill_extent = segment->spill_extent;
		const bool reloaded = buffer::YaapSharedSegmentReload(ctx.dsa,
			ResolveBufferState(ctx), ref->segment,
			payload->segment_arena_dp, &window->spill_store, spill_extent,
			direct_reload_lease ? lease : nullptr);
		if (reloaded)
		{
			if (direct_reload_lease)
			{
				*store = const_cast<TupleDataCollection *>(
					static_cast<const TupleDataCollection *>(lease->data));
				const uint8_t *row = TupleDataCollectionGetRowConst(*store,
					ref->row_index);
				if (row == nullptr)
					ereport(ERROR, (errmsg("pg_yaap: reloaded hash join segment row is missing")));
				return row;
			}
			continue;
		}
		const uint32_t retry_state = pg_atomic_read_u32(&segment->state);
		if (retry_state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
			continue; /* Another reader already owns or completed this reload. */
		if (!SameHashJoinSpillExtent(spill_extent, segment->spill_extent))
			continue; /* The segment was re-spilled to a different extent. */
		/* A reload can fail because other segments are pinned by this chunk's
		 * locality cache. Drop those leases before asking the arena to evict a
		 * victim, otherwise our own cache can make the retry impossible. */
		window->ReleaseLeases();
		const bool evicted = EvictOneHashJoinSegment(ctx, ref->segment, 0);
		if (evicted)
			continue; /* Retry now that a resident victim has been spilled. */
		CHECK_FOR_INTERRUPTS();
		pg_usleep(kHashJoinSegmentWaitPollUs);
	}
	ereport(ERROR, (errmsg("pg_yaap: hash join timed out waiting for segment %u to become readable; state=%u",
		segment->segment_id, pg_atomic_read_u32(&segment->state))));
	return nullptr;
}


}  /* namespace hash_join_detail */

SinkTaskPlan
ExecHashJoin::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: hash join payload missing during COMBINE scheduling");
	auto *payload = static_cast<HashJoinSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	/* Segmented writers finish publication within their complete RUN task.
	 * Flat builds retain the RUN barrier before computing shared offsets. */
	if (payload->direct_segmented_build)
		return {0, 0, false};
	if (payload->build_partition_count <= 1)
		return {run_tasks, run_tasks, false};
	return {payload->build_partition_count, run_tasks, true};
}

SinkTaskPlan
ExecHashJoin::GetFinalizeTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: hash join payload missing during FINALIZE scheduling");
	auto *payload = static_cast<HashJoinSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (!payload->direct_segmented_build || payload->build_partition_count <= 1 ||
		payload->partition_probe_mode)
		return {1, 1, false};

	/* Each partition directory builder holds up to four segment leases.
	 * Bound concurrent builders using the largest partition and headroom. */
	uint64_t largest_rows = 0;
	auto *registry = static_cast<const HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(ctx.dsa, payload->local_build_registry_dp));
	if (registry == nullptr)
		elog(ERROR, "pg_yaap: hash join finalize registry missing");
	for (uint32_t part = 0; part < payload->build_partition_count; ++part)
	{
		uint64_t rows = 0;
		for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
		{
			if (!DsaPointerIsValid(registry[slot].partition_state_dp))
				continue;
			const auto *parts = static_cast<const HashJoinLocalPartitionState *>(
				dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
			rows += parts[part].row_count;
		}
		largest_rows = std::max(largest_rows, rows);
	}
	uint64_t buckets = 1;
	while (buckets < largest_rows * 2u)
		buckets <<= 1;
	auto *budget = static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, payload->segment_arena_dp);
	if (budget == nullptr || arena == nullptr)
		elog(ERROR, "pg_yaap: hash join finalize memory budget missing");
	const uint64_t task_bytes = buckets * sizeof(uint32_t) +
		largest_rows * (sizeof(uint32_t) * 3u + sizeof(int64_t)) +
		4u * static_cast<uint64_t>(arena->segment_size);
	const uint64_t headroom = budget->hard_limit > budget->soft_limit
		? budget->hard_limit - budget->soft_limit : budget->hard_limit / 4u;
	const uint32_t workers = static_cast<uint32_t>(std::max<uint64_t>(1u,
		std::min<uint64_t>(run_tasks, headroom / task_bytes)));
	return {payload->build_partition_count, workers, true};
}

int
ExecHashJoin::MaxThreads(ExecCtx &ctx) const
{
	dsa_pointer payload_dp = shared_payload_dp();
	HashJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return 1;
	uint32_t workers = std::max(1u, payload->local_state_slot_count);
	if (payload->direct_segmented_build && payload->build_partition_count > 1)
	{
		auto *budget = ResolveBufferState(ctx);
		auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, payload->segment_arena_dp);
		if (budget != nullptr && arena != nullptr)
		{
			const uint64_t writers = payload->build_rows_use_keys ? 1u : 2u;
			const uint64_t worker_bytes = static_cast<uint64_t>(payload->build_partition_count) *
				writers * (arena->segment_size + sizeof(buffer::YaapSharedSegmentDesc));
			/* Active tails cannot be evicted by another process. Keep their
			 * worst-case footprint within half the budget, including when the
			 * minimum two radix partitions already exceed the target fan-out. */
			workers = static_cast<uint32_t>(std::max<uint64_t>(1u,
				std::min<uint64_t>(workers, budget->hard_limit / 2u / worker_bytes)));
		}
	}
	return static_cast<int>(workers);
}


dsa_pointer
ExecHashJoin::shared_payload_dp() const
{
	return shared_channel() != nullptr ? LoadSharedPayloadFromDescriptor(this) : shared_payload_dp_;
}

void
ExecHashJoin::InitializeSharedSinkState(ExecCtx &ctx)
{
	const uint8_t n_rf = n_runtime_filters();
	for (uint8_t rfi = 0; rfi < n_rf && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS; ++rfi)
	{
		const dsa_pointer rf_dp = runtime_filter_dp(rfi);
		if (auto *rf = ResolveRuntimeFilter(ctx.dsa, rf_dp); rf != nullptr)
			InitializeRuntimeFilterStorage(ctx, rf);
	}

	const dsa_pointer probe_key_layout_dp = left_key_layout_dp_;
	const dsa_pointer build_key_layout_dp = right_key_layout_dp_;
	const dsa_pointer build_layout_dp = right_payload_layout_dp_;

	const TupleDataLayout *probe_key_layout = left_key_layout_;
	const TupleDataLayout *build_key_layout = right_key_layout_;
	const TupleDataLayout *build_layout = right_payload_layout_;
	if (probe_key_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing probe-side key layout");
	if (build_key_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing build-side key layout");
	if (build_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing build-side payload layout");

	dsa_pointer payload_dp = shared_payload_dp();
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(payload_dp))
		return;

	HashJoinGlobalSinkState init_state;
	init_state.dsa = ctx.dsa;
	init_state.probe_key_layout_dp = probe_key_layout_dp;
	init_state.build_key_layout_dp = build_key_layout_dp;
	init_state.build_layout_dp = build_layout_dp;
	init_state.probe_key_layout = probe_key_layout;
	init_state.build_key_layout = build_key_layout;
	init_state.build_layout = build_layout;

	payload_dp = dsa_allocate0(ctx.dsa, sizeof(HashJoinSharedPayload));
	HashJoinSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	init_state.shared_payload_dp = payload_dp;
	init_state.payload = payload;
	payload->local_state_slot_count = EffectiveWorkerCount(ctx);
	const uint32_t eff_max_rows = max_rows_;
	const HashJoinMatchMode join_mode = join_mode_;
	const bool has_partition_probe = has_partition_probe_;
	const HashJoinOutputColumnDesc *output_columns = output_columns_;
	const uint16_t output_column_count = output_column_count_;
	const uint16_t n_filter_inputs = n_filter_inputs_;
	const bool payload_rows_unused =
		(join_mode == HashJoinMatchMode::ANTI ||
		 join_mode == HashJoinMatchMode::SEMI) &&
		!OutputColumnsReferenceRight(output_columns, output_column_count) &&
		n_filter_inputs == 0 &&
		filter_program_.Empty();
	const bool prefix_unified_keys =
		TupleDataKeyLayoutIsPrefixOfPayload(build_key_layout, build_layout);
	payload->build_rows_use_keys =
		prefix_unified_keys ||
		payload_rows_unused;
	const TupleDataLayout *store_key_layout =
		prefix_unified_keys ? build_layout : build_key_layout;
	const dsa_pointer store_key_layout_dp =
		prefix_unified_keys ? build_layout_dp : build_key_layout_dp;
	const dsa_pointer selected_arena_dp = SelectHashJoinSegmentArena(ctx,
		store_key_layout, build_layout, eff_max_rows);
	payload->build_partition_count = HashJoinChoosePartitionCount(
		ctx, payload->local_state_slot_count, eff_max_rows, selected_arena_dp,
		payload->build_rows_use_keys);
	if ((has_partition_probe || HashJoinScansBuildResults(join_mode)) &&
		payload->build_partition_count < 2)
		payload->build_partition_count = 2;
	payload->hash_table_capacity = 0;
	payload->radix_bits = 64u - HashJoinPartitionShift(
		payload->build_partition_count);
	payload->partition_mask = payload->build_partition_count - 1u;
	payload->partition_shift = HashJoinPartitionShift(
		payload->build_partition_count);
	payload->partitions_dp = InvalidDsaPointer;
	pg_atomic_init_u32(&payload->combine_partitions_done, 0);
	pg_atomic_init_u32(&payload->finalize_partitions_done, 0);
	payload->combined = false;
	payload->finalized = false;
	pg_atomic_init_u32(&payload->release_state, 0);
	pg_atomic_init_u32(&payload->build_has_null_key, 0);
	pg_atomic_init_u32(&payload->combine_prepare_state, 0);
	payload->combined_row_count = 0;
	payload->combined_key_heap_used = 0;
	payload->combined_row_heap_used = 0;
	LWLockInitialize(&payload->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
	payload->build_key_min = INT64_MAX;
	payload->build_key_max = INT64_MIN;
	payload->build_non_null_key_rows = 0;
	payload->build_key_range_tracked =
		(build_key_layout->column_count == 1 &&
		 (build_key_layout->columns[0].kind == TdcColumnKind::INT32 ||
		  build_key_layout->columns[0].kind == TdcColumnKind::INT64)) ? 1 : 0;
	payload->direct_segmented_build = false;
	payload->owner_tag = static_cast<uint64_t>(payload_dp);
	payload->local_build_registry_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(payload->local_state_slot_count) * sizeof(HashJoinLocalBuildRegistryEntry));
	const uint32_t initial_rows = HashJoinInitialRows(max_rows_);
	const uint64_t per_worker_rows =
		(initial_rows + payload->local_state_slot_count - 1) / payload->local_state_slot_count;
	const uint64_t initial_global_rows = per_worker_rows * payload->local_state_slot_count;
	const uint32_t global_row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1024u, initial_global_rows));
	const uint32_t key_heap_capacity = TupleDataCollectionDefaultHeapCapacity(store_key_layout,
		global_row_capacity);
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(build_layout,
		global_row_capacity);
	payload->direct_segmented_build =
		CanUseDirectSegmentedHashJoin(ctx, init_state, selected_arena_dp, eff_max_rows);
	payload->partition_probe_mode = has_partition_probe &&
		payload->direct_segmented_build && payload->build_partition_count > 1;
	if (pg_yaap_trace_execution_path)
		ereport(LOG,
			(errmsg("pg_yaap hashjoin partitions=%u radix_bits=%u workers=%u segmented=%d",
				payload->build_partition_count,
				static_cast<unsigned>(payload->radix_bits),
				payload->local_state_slot_count,
				payload->direct_segmented_build ? 1 : 0)));
	if (payload->direct_segmented_build)
		payload->segment_arena_dp = selected_arena_dp;
	if (payload->build_partition_count > 1)
	{
		const uint32_t partition_capacity = std::max<uint32_t>(1024u,
			global_row_capacity / payload->build_partition_count);
		payload->partitions_dp = dsa_allocate0(ctx.dsa,
			static_cast<size_t>(payload->build_partition_count) * sizeof(HashJoinPartition));
		auto *partitions = ResolveHashJoinPartitions(ctx.dsa, payload);
		if (partitions == nullptr)
			elog(ERROR, "pg_yaap: hash join partition payload allocation failed");
		for (uint32_t partition_id = 0; partition_id < payload->build_partition_count; ++partition_id)
		{
			HashJoinPartition &part = partitions[partition_id];
			part.build_keys_dp = InvalidDsaPointer;
			part.build_rows_dp = InvalidDsaPointer;
			part.build_key_refs_dp = InvalidDsaPointer;
			part.build_row_refs_dp = InvalidDsaPointer;
			part.build_row_slots_dp = InvalidDsaPointer;
			part.build_row_local_idxs_dp = InvalidDsaPointer;
			part.hash_table_dp = InvalidDsaPointer;
			part.hash_links_dp = InvalidDsaPointer;
			part.hash_salts_dp = InvalidDsaPointer;
			part.hash_table_capacity = 0;
			part.row_count = 0;
			if (payload->direct_segmented_build)
				continue;
			const uint32_t part_key_heap =
				TupleDataCollectionDefaultHeapCapacity(store_key_layout, partition_capacity);
			part.build_keys_dp = TupleDataCollectionAllocate(ctx.dsa, partition_capacity,
				store_key_layout->row_width, part_key_heap);
			part.build_rows_dp = payload->build_rows_use_keys ? part.build_keys_dp :
				TupleDataCollectionAllocate(ctx.dsa, partition_capacity, build_layout->row_width,
					TupleDataCollectionDefaultHeapCapacity(build_layout, partition_capacity));
			auto *keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
			auto *rows = payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
			TupleDataCollectionInit(keys, partition_capacity, store_key_layout->row_width,
				store_key_layout_dp, part_key_heap);
			if (!payload->build_rows_use_keys)
				TupleDataCollectionInit(rows, partition_capacity, build_layout->row_width,
					build_layout_dp, TupleDataCollectionDefaultHeapCapacity(build_layout, partition_capacity));
		}
	}
	else if (!payload->direct_segmented_build)
	{
		payload->build_keys_dp = TupleDataCollectionAllocate(ctx.dsa,
			global_row_capacity, store_key_layout->row_width, key_heap_capacity);
		if (payload->build_rows_use_keys)
			payload->build_rows_dp = payload->build_keys_dp;
		else
			payload->build_rows_dp = TupleDataCollectionAllocate(ctx.dsa,
				global_row_capacity, build_layout->row_width, heap_capacity);
		auto *build_keys = ResolveTdc(ctx.dsa, payload->build_keys_dp);
		auto *build_rows = payload->build_rows_use_keys
			? build_keys : ResolveTdc(ctx.dsa, payload->build_rows_dp);
		TupleDataCollectionInit(build_keys, global_row_capacity,
			store_key_layout->row_width, store_key_layout_dp, key_heap_capacity);
		if (!payload->build_rows_use_keys)
			TupleDataCollectionInit(build_rows, global_row_capacity,
				build_layout->row_width, build_layout_dp, heap_capacity);
	}
	else
	{
		payload->build_keys_dp = InvalidDsaPointer;
		payload->build_rows_dp = InvalidDsaPointer;
	}
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecHashJoin::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<HashJoinGlobalSinkState>();
	state->dsa = ctx.dsa;
	state->probe_key_layout_dp = left_key_layout_dp_;
	state->build_key_layout_dp = right_key_layout_dp_;
	state->build_layout_dp = right_payload_layout_dp_;
	state->shared_payload_dp = shared_payload_dp();
	const uint8_t n_rf = n_runtime_filters();
	state->n_runtime_filters = n_rf;
	for (uint8_t rfi = 0; rfi < n_rf && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS; ++rfi)
	{
		state->runtime_filter_dps[rfi] = runtime_filter_dp(rfi);
		state->runtime_filter_key_idx[rfi] = runtime_filter_key_idx(rfi);
		state->runtime_filters[rfi] = ResolveRuntimeFilter(ctx.dsa, state->runtime_filter_dps[rfi]);
	}
	state->probe_key_layout = left_key_layout_;
	state->build_key_layout = right_key_layout_;
	state->build_layout = right_payload_layout_;
	state->output_column_count = output_column_count_;
	state->output_columns = state->output_column_count > 0 ? output_columns_ : nullptr;
	if (state->probe_key_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing probe-side key layout");
	if (state->build_key_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing build-side key layout");
	if (state->build_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join missing build-side payload layout");

	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);

	if (state->payload == nullptr)
		elog(ERROR, "pg_yaap: hash join shared payload not initialized");

	state->build_keys = ResolveTdc(ctx.dsa, state->payload->build_keys_dp);
	state->build_rows = state->payload->build_rows_use_keys
		? state->build_keys
		: ResolveTdc(ctx.dsa, state->payload->build_rows_dp);
	if (state->build_keys == nullptr && state->payload->build_partition_count == 1 && !state->payload->segmented_build &&
		!state->payload->direct_segmented_build)
		elog(ERROR, "pg_yaap: hash join global build keys not initialized");
	if (state->build_rows == nullptr && state->payload->build_partition_count == 1 && !state->payload->segmented_build &&
		!state->payload->direct_segmented_build)
		elog(ERROR, "pg_yaap: hash join global build rows not initialized");

	state->local_state_slot_count = state->payload->local_state_slot_count;
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSinkState>
ExecHashJoin::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(gstate);
	auto state = std::make_unique<HashJoinLocalSinkState>();
	state->build_key_layout = global.build_key_layout;
	state->build_layout = global.build_layout;
	const bool prefix_unified_keys =
		TupleDataKeyLayoutIsPrefixOfPayload(state->build_key_layout, state->build_layout);
	const TupleDataLayout *store_key_layout =
		prefix_unified_keys ? state->build_layout : state->build_key_layout;
	const dsa_pointer store_key_layout_dp =
		prefix_unified_keys ? global.build_layout_dp : global.build_key_layout_dp;
	const uint32_t initial_rows = HashJoinInitialRows(max_rows_);
	uint32_t local_capacity = initial_rows;
	if (global.local_state_slot_count > 0)
		local_capacity = (initial_rows + global.local_state_slot_count - 1) / global.local_state_slot_count;
	local_capacity = std::max<uint32_t>(1024u, local_capacity);
	const uint32_t key_heap_capacity = TupleDataCollectionDefaultHeapCapacity(store_key_layout,
		local_capacity);
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(state->build_layout,
		local_capacity);
	const uint32_t slot = ExecutionTaskSlot(ctx);
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		elog(ERROR, "pg_yaap: hash join local build registry missing");

	if (global.payload->direct_segmented_build &&
		global.payload->build_partition_count > 1)
	{
		const uint32_t partition_count = global.payload->build_partition_count;
		state->partition_key_segmented.resize(partition_count);
		if (!global.payload->build_rows_use_keys)
			state->partition_row_segmented.resize(partition_count);
		if (DsaPointerIsValid(registry[slot].partition_state_dp))
		{
			state->partition_state_dp = registry[slot].partition_state_dp;
			state->segmented_writer_initialized = true;
			return state;
		}
		state->partition_state_dp = dsa_allocate0(ctx.dsa,
			static_cast<size_t>(partition_count) * sizeof(HashJoinLocalPartitionState));
		auto *partition_state = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, state->partition_state_dp));
		if (partition_state == nullptr)
			elog(ERROR, "pg_yaap: segmented hash join local partition state missing");
		for (uint32_t partition_id = 0; partition_id < partition_count; ++partition_id)
		{
			partition_state[partition_id].build_key_segment_desc_dp = InvalidDsaPointer;
			partition_state[partition_id].build_row_segment_desc_dp = InvalidDsaPointer;
			partition_state[partition_id].build_key_refs_dp = InvalidDsaPointer;
			partition_state[partition_id].build_row_refs_dp = InvalidDsaPointer;
			partition_state[partition_id].row_count = 0;
		}
		registry[slot].partition_state_dp = state->partition_state_dp;
		state->segmented_writer_initialized = true;
		return state;
	}
	if (!global.payload->direct_segmented_build && DsaPointerIsValid(registry[slot].build_keys_dp))
	{
		state->build_keys_dp = registry[slot].build_keys_dp;
		state->build_rows_dp = global.payload->build_rows_use_keys
			? state->build_keys_dp : registry[slot].build_rows_dp;
		state->build_keys = ResolveTdc(ctx.dsa, state->build_keys_dp);
		state->build_rows = global.payload->build_rows_use_keys
			? state->build_keys : ResolveTdc(ctx.dsa, state->build_rows_dp);
		return state;
	}
	if (global.payload->direct_segmented_build)
	{
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state == nullptr || ctx.control == nullptr)
			elog(ERROR, "pg_yaap: direct segmented hash join buffer state missing");
		const dsa_pointer arena_dp = global.payload->segment_arena_dp;
		/* A later hash join may need its first segment while an earlier join
		 * already has published build segments.  Reclaim those victims before
		 * the allocation below can hit the hard resident limit. */
			/* Breaker data from sibling join pipelines shares this query-wide
			 * budget. Spill any published large segment with no readers instead
			 * of considering only this operator's own build chain. */
			while (buffer::YaapBufferOverSoftLimit(buffer_state) &&
				EvictOneHashJoinSegment(ctx, buffer::YaapSegmentHandle{}, 0))
			;
		const uint32_t segment_rows = DirectHashJoinSegmentRows(ctx,
			store_key_layout, state->build_layout, arena_dp, max_rows_,
			global.payload->build_rows_use_keys);
		if (segment_rows == 0)
			elog(ERROR, "pg_yaap: direct segmented hash join row capacity unavailable");
		const uint32_t key_heap = TupleDataCollectionDefaultHeapCapacity(store_key_layout,
			segment_rows);
		const auto key_handle = buffer::YaapSharedSegmentArenaAllocate(ctx.dsa, buffer_state,
			arena_dp, ExecutionTaskSlot(ctx),
			global.payload->owner_tag, false);
		auto *key_segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, key_handle);
		if (key_segment == nullptr)
			elog(ERROR, "pg_yaap: direct segmented hash join key segment missing");
		state->build_keys_dp = key_segment->payload_dp;
		state->build_keys = ResolveTdc(ctx.dsa, state->build_keys_dp);
		TupleDataCollectionInit(state->build_keys, segment_rows,
			store_key_layout->row_width, store_key_layout_dp, key_heap);
		buffer::YaapSegmentedTdcInit(&state->key_segmented, arena_dp, store_key_layout_dp,
			ExecutionTaskSlot(ctx),
				store_key_layout->row_width, segment_rows, key_heap,
				0, "hash join local key writer", false);
		state->key_segmented.owner_tag = global.payload->owner_tag;
		state->key_segmented.first = key_handle;
		state->key_segmented.active = key_handle;
		state->key_segmented.segment_count = 1;
		state->key_refs_dp = DsaPointerIsValid(registry[slot].build_key_refs_dp)
			? registry[slot].build_key_refs_dp
			: buffer::YaapSegmentRowRefTableCreate(ctx.dsa, segment_rows);
		if (global.payload->build_rows_use_keys)
		{
			state->build_rows_dp = state->build_keys_dp;
			state->build_rows = state->build_keys;
			state->row_segmented = state->key_segmented;
			state->row_refs_dp = state->key_refs_dp;
		}
		else
		{
			const uint32_t row_heap = TupleDataCollectionDefaultHeapCapacity(state->build_layout,
				segment_rows);
			const auto row_handle = buffer::YaapSharedSegmentArenaAllocate(ctx.dsa, buffer_state,
				arena_dp, slot,
				global.payload->owner_tag, false);
			auto *row_segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, row_handle);
			if (row_segment == nullptr)
				elog(ERROR, "pg_yaap: direct segmented hash join payload segment missing");
			state->build_rows_dp = row_segment->payload_dp;
			state->build_rows = ResolveTdc(ctx.dsa, state->build_rows_dp);
			TupleDataCollectionInit(state->build_rows, segment_rows,
				state->build_layout->row_width, global.build_layout_dp, row_heap);
			buffer::YaapSegmentedTdcInit(&state->row_segmented, arena_dp, global.build_layout_dp,
				slot,
					state->build_layout->row_width, segment_rows, row_heap,
					0, "hash join local payload writer", false);
			state->row_segmented.owner_tag = global.payload->owner_tag;
			state->row_segmented.first = row_handle;
			state->row_segmented.active = row_handle;
			state->row_segmented.segment_count = 1;
			state->row_refs_dp = DsaPointerIsValid(registry[slot].build_row_refs_dp)
				? registry[slot].build_row_refs_dp
				: buffer::YaapSegmentRowRefTableCreate(ctx.dsa, segment_rows);
		}
		state->segmented_writer_initialized = true;
	}
	else
	{
	state->build_keys_dp = TupleDataCollectionAllocate(ctx.dsa,
		local_capacity, store_key_layout->row_width, key_heap_capacity);
	if (global.payload->build_rows_use_keys)
		state->build_rows_dp = state->build_keys_dp;
	else
		state->build_rows_dp = TupleDataCollectionAllocate(ctx.dsa,
			local_capacity, state->build_layout->row_width, heap_capacity);
	state->build_keys = ResolveTdc(ctx.dsa, state->build_keys_dp);
	state->build_rows = global.payload->build_rows_use_keys
		? state->build_keys
		: ResolveTdc(ctx.dsa, state->build_rows_dp);
	TupleDataCollectionInit(state->build_keys,
		local_capacity,
		store_key_layout->row_width,
		store_key_layout_dp,
		key_heap_capacity);
	if (!global.payload->build_rows_use_keys)
		TupleDataCollectionInit(state->build_rows,
			local_capacity,
			state->build_layout->row_width,
			global.build_layout_dp,
			heap_capacity);
	}

	{
		registry[slot].build_keys_dp = state->build_keys_dp;
		registry[slot].build_rows_dp = state->build_rows_dp;
		registry[slot].build_key_refs_dp = state->key_refs_dp;
		registry[slot].build_row_refs_dp = state->row_refs_dp;
		registry[ExecutionTaskSlot(ctx)].row_count = 0;
		registry[ExecutionTaskSlot(ctx)].key_heap_used = 0;
		registry[ExecutionTaskSlot(ctx)].row_heap_used = 0;
		registry[ExecutionTaskSlot(ctx)].global_row_offset = 0;
		registry[ExecutionTaskSlot(ctx)].global_key_heap_offset = 0;
		registry[ExecutionTaskSlot(ctx)].global_row_heap_offset = 0;
		if (pg_yaap_trace_execution_path)
			ereport(LOG,
				(errmsg("pg_yaap hashjoin registry slot=%d keys=" UINT64_FORMAT " rows=" UINT64_FORMAT,
					ctx.worker_index,
					(uint64) state->build_keys_dp,
					(uint64) state->build_rows_dp)));
	}

	return state;
}

SinkResultType
ExecHashJoin::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(input.global_state);
	auto &local = static_cast<HashJoinLocalSinkState &>(input.local_state);
	const bool local_partitioned_segmented = global.payload->direct_segmented_build &&
		global.payload->build_partition_count > 1;
	if ((!local_partitioned_segmented &&
		(local.build_keys == nullptr || local.build_rows == nullptr)) ||
		local.build_key_layout == nullptr || local.build_layout == nullptr)
		elog(ERROR, "pg_yaap: hash join local build rows not initialized");
	const bool prefix_unified_keys =
		TupleDataKeyLayoutIsPrefixOfPayload(local.build_key_layout, local.build_layout);
	const TupleDataLayout *store_key_layout =
		prefix_unified_keys ? local.build_layout : local.build_key_layout;
	const dsa_pointer store_key_layout_dp =
		prefix_unified_keys ? global.build_layout_dp : global.build_key_layout_dp;
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (in.has_any_dictionary())
		in.materialize_dictionaries();
	if (in.has_any_constant())
		in.materialize_constants();
	bool chunk_has_null_key = false;
	if (pg_atomic_read_u32(&global.payload->build_has_null_key) == 0)
	{
		for (uint16_t key_idx = 0; key_idx < local.build_key_layout->column_count; ++key_idx)
		{
			const uint16_t slot = local.build_key_layout->columns[key_idx].src_col_idx;
			if (slot >= kDataChunkMaxSlots)
				elog(ERROR, "pg_yaap: hash join build key chunk slot out of range");
			if (!in.has_selection)
			{
				const auto *vm = in.try_validity(slot);
				if (vm != nullptr && vm->has_any_null(in.count))
				{
					chunk_has_null_key = true;
					break;
				}
				continue;
			}
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = in.physical_row(s);
				if (in.is_null(slot, row_idx))
				{
					chunk_has_null_key = true;
					break;
				}
			}
			if (chunk_has_null_key)
				break;
		}
		if (chunk_has_null_key)
			(void) pg_atomic_fetch_or_u32(&global.payload->build_has_null_key, 1u);
	}
	if (global.n_runtime_filters > 0 && local.build_key_layout != nullptr)
	{
		for (uint8_t rfi = 0;
		     rfi < global.n_runtime_filters && rfi < MAX_HASH_JOIN_RUNTIME_FILTERS;
		     ++rfi)
		{
			auto *rf = global.runtime_filters[rfi];
			const uint8_t kidx = global.runtime_filter_key_idx[rfi];
			if (rf == nullptr || kidx >= local.build_key_layout->column_count)
				continue;
			const auto &kcol = local.build_key_layout->columns[kidx];
			const uint16_t slot = kcol.src_col_idx;
			if (slot >= kDataChunkMaxSlots)
				continue;
			const bool encoded = in.is_constant(slot) || in.has_any_dictionary_on_slot(slot);
			const auto *vm = encoded ? nullptr : in.try_validity(slot);
			const bool has_nulls = !encoded && (vm != nullptr && !vm->all_valid);
			auto *words = DsaPointerIsValid(rf->words_dp)
				? static_cast<pg_atomic_uint64 *>(dsa_get_address(ctx.dsa, rf->words_dp))
				: nullptr;
			const uint32_t wmask = rf->word_mask;
			auto &lrfs = local.rf_states[rfi];
			int64_t lmin = lrfs.min_val;
			int64_t lmax = lrfs.max_val;
			uint64_t lrows = lrfs.rows;
			auto insert_rf = [&](int64_t v) {
				if (v < lmin) lmin = v;
				if (v > lmax) lmax = v;
				++lrows;
				if (words != nullptr)
				{
					const uint64_t h = RuntimeFilterHashKey(v);
					const uint32_t idx = static_cast<uint32_t>(h >> 32) & wmask;
					const uint64_t mask = RuntimeFilterWordMask(h);
					if ((pg_atomic_read_u64(&words[idx]) & mask) != mask)
						(void) pg_atomic_fetch_or_u64(&words[idx], mask);
				}
			};
			auto insert_rf_col = [&](const auto *vals, auto &&getter) {
				if (!encoded && !has_nulls && !in.has_selection && vals != nullptr)
				{
					if (words != nullptr)
					{
						for (uint16_t s = 0; s < logical_n; ++s)
						{
							if (s + 8u < logical_n)
							{
								const uint64_t ph = RuntimeFilterHashKey(static_cast<int64_t>(vals[s + 8u]));
								__builtin_prefetch(&words[static_cast<uint32_t>(ph >> 32) & wmask], 0, 1);
							}
							insert_rf(static_cast<int64_t>(vals[s]));
						}
					}
					else
					{
						for (uint16_t s = 0; s < logical_n; ++s)
						{
							const int64_t v = static_cast<int64_t>(vals[s]);
							if (v < lmin) lmin = v;
							if (v > lmax) lmax = v;
						}
						lrows += logical_n;
					}
					return;
				}
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (encoded ? in.is_null(slot, r) : (has_nulls && vm->row_is_null(r)))
						continue;
					insert_rf(static_cast<int64_t>(encoded ? getter(slot, r) : vals[r]));
				}
			};
			switch (kcol.kind)
			{
				case TdcColumnKind::UINT8:
					insert_rf_col(encoded ? nullptr : in.try_uint8_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_uint8(cs, cr); });
					break;
				case TdcColumnKind::INT16:
					insert_rf_col(encoded ? nullptr : in.try_int16_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int16(cs, cr); });
					break;
				case TdcColumnKind::INT32:
					insert_rf_col(encoded ? nullptr : in.try_int32_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int32(cs, cr); });
					break;
				case TdcColumnKind::UINT32:
					insert_rf_col(encoded ? nullptr : in.try_uint32_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_uint32(cs, cr); });
					break;
				case TdcColumnKind::INT64:
					insert_rf_col(encoded ? nullptr : in.try_int64_col(slot),
						[&](uint16_t cs, uint16_t cr) { return in.get_int64(cs, cr); });
					break;
				default: break;
			}
			lrfs.min_val = lmin;
			lrfs.max_val = lmax;
			lrfs.rows = lrows;
		}
	}
	if (global.payload->build_key_range_tracked != 0 && local.build_key_layout != nullptr)
	{
		const auto &kcol = local.build_key_layout->columns[0];
		const uint16_t slot = kcol.src_col_idx;
		if (slot < kDataChunkMaxSlots)
		{
			const auto *vm = in.try_validity(slot);
			const bool has_nulls = (vm != nullptr && !vm->all_valid);
			int64_t lmin = local.local_key_min;
			int64_t lmax = local.local_key_max;
			uint64_t lrows = local.local_non_null_key_rows;
			if (kcol.kind == TdcColumnKind::INT32)
			{
				const int32_t *vals = in.try_int32_col(slot);
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (has_nulls && vm->row_is_null(r))
						continue;
					const int64_t v = vals != nullptr ? vals[r] : in.get_int32(slot, r);
					if (v < lmin) lmin = v;
					if (v > lmax) lmax = v;
					++lrows;
				}
			}
			else if (kcol.kind == TdcColumnKind::INT64)
			{
				const int64_t *vals = in.try_int64_col(slot);
				for (uint16_t s = 0; s < logical_n; ++s)
				{
					const uint16_t r = in.physical_row(s);
					if (has_nulls && vm->row_is_null(r))
						continue;
					const int64_t v = vals != nullptr ? vals[r] : in.get_int64(slot, r);
					if (v < lmin) lmin = v;
					if (v > lmax) lmax = v;
					++lrows;
				}
			}
			local.local_key_min = lmin;
			local.local_key_max = lmax;
			local.local_non_null_key_rows = lrows;
		}
	}
	if (global.payload->direct_segmented_build)
	{
		if (global.payload->build_partition_count > 1)
		{
			auto *buffer_state = ResolveBufferState(ctx);
			auto *local_partitions = DsaPointerIsValid(local.partition_state_dp)
				? static_cast<HashJoinLocalPartitionState *>(dsa_get_address(ctx.dsa,
					local.partition_state_dp)) : nullptr;
			if (buffer_state == nullptr || local_partitions == nullptr || ctx.control == nullptr)
				elog(ERROR, "pg_yaap: partitioned segmented hash join local state missing");

			/* Segments are partition-local. Hybrid batches reconstruct row
			 * references from their chains, avoiding permanent per-row directories.
			 * Spill completed blocks periodically;
			 * only spill an active tail when the next input chunk could overflow it. */
			if ((local.spill_scan_ticks++ % 8u) == 0u &&
				PartitionedHashJoinShouldSpill(buffer_state))
			{
				buffer::YaapSpillStore *local_spill = EnsureLocalSpillStore(ctx, local);
				const bool hard_pressure =
					buffer::YaapBufferResidentBytes(buffer_state) >=
					(buffer_state->hard_limit * 3u) / 4u;
				for (uint32_t part_idx = 0; part_idx < global.payload->build_partition_count; ++part_idx)
				{
					auto spill_writer = [&](buffer::YaapSegmentedTdc &writer,
											const char *kind)
					{
						if (writer.active.IsValid())
						{
							auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
								writer.arena_dp, writer.active);
							if (segment != nullptr && pg_atomic_read_u32(&segment->state) ==
								static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
							{
								auto *store = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa,
									segment->payload_dp));
								if (store != nullptr)
								{
									const uint32_t row_count = pg_atomic_read_u32(&store->row_count);
									const uint32_t heap_used = pg_atomic_read_u32(&store->heap_used);
									const bool half_full =
										(store->row_capacity > 0 &&
										 row_count >= std::max<uint32_t>(1u, store->row_capacity / 2u)) ||
										(store->heap_capacity > 0 && heap_used >= store->heap_capacity / 2u);
									const bool hard_pressure_partial = hard_pressure &&
										(row_count >= std::max<uint32_t>(1u, store->row_capacity / 8u) ||
										 (store->heap_capacity > 0 && heap_used >= store->heap_capacity / 8u));
									if (half_full || hard_pressure_partial)
										SpillDirectHashJoinTail(ctx, writer, kind, true, local_spill);
								}
							}
						}
						SpillDirectHashJoinPublishedSegments(ctx, writer, kind, true, local_spill);
					};
					spill_writer(local.partition_key_segmented[part_idx], "key");
					if (!global.payload->build_rows_use_keys)
						spill_writer(local.partition_row_segmented[part_idx], "row");
				}
			}

			const uint32_t segment_rows = DirectHashJoinSegmentRows(ctx,
				store_key_layout, local.build_layout,
				global.payload->segment_arena_dp, max_rows_,
				global.payload->build_rows_use_keys);
			if (segment_rows == 0)
				elog(ERROR, "pg_yaap: partitioned segmented hash join row capacity unavailable");
			auto initialize_writer = [&](buffer::YaapSegmentedTdc &writer,
										const TupleDataLayout *layout,
										dsa_pointer layout_dp,
										const char *name)
			{
				if (DsaPointerIsValid(writer.arena_dp))
					return;
				const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
					segment_rows);
				buffer::YaapSegmentedTdcInit(&writer, global.payload->segment_arena_dp,
					layout_dp, ExecutionTaskSlot(ctx),
					layout->row_width, segment_rows, heap_capacity, 0, name, false);
				writer.owner_tag = global.payload->owner_tag;
			};
			auto *build_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
				global.payload->segment_arena_dp);
			const uint64_t seg_alloc_bytes = build_arena != nullptr
				? (static_cast<uint64_t>(build_arena->segment_size) + sizeof(buffer::YaapSharedSegmentDesc))
				: (1024u * 1024u);
			const uint64_t allocation_headroom = std::min<uint64_t>(
				static_cast<uint64_t>(std::max<uint32_t>(1u, global.local_state_slot_count)) * seg_alloc_bytes,
				std::max<uint64_t>(seg_alloc_bytes, buffer_state->hard_limit / 4u));
			auto ensure_headroom_for_append = [&](buffer::YaapSegmentedTdc &writer,
												 uint32_t required_heap,
												 const char *kind)
			{
				bool needs_segment = !writer.active.IsValid();
				if (!needs_segment)
				{
					auto *seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
					if (seg == nullptr || pg_atomic_read_u32(&seg->state) !=
						static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
					{
						needs_segment = true;
					}
					else
					{
						auto *store = static_cast<TupleDataCollection *>(
							dsa_get_address(ctx.dsa, seg->payload_dp));
						if (store == nullptr || !TupleDataCollectionHasSpaceForAppend(store, required_heap))
						{
							needs_segment = true;
							if (PartitionedHashJoinShouldSpill(buffer_state))
								SpillDirectHashJoinTail(ctx, writer, kind, true,
									EnsureLocalSpillStore(ctx, local));
						}
					}
				}
				if (!needs_segment)
					return;
				if (buffer::YaapBufferResidentBytes(buffer_state) + allocation_headroom <= buffer_state->hard_limit)
					return;
				/* Evict published segments across all shared arenas (including sibling
				 * joins and other workers) using the shared spill fileset before allocating. */
				uint64_t freed = 0;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, buffer_state, ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom);
				if (freed < allocation_headroom && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, buffer_state, ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom - freed);
				if (buffer::YaapBufferResidentBytes(buffer_state) + allocation_headroom > buffer_state->hard_limit)
				{
					buffer::YaapSpillStore *local_spill = EnsureLocalSpillStore(ctx, local);
					for (uint32_t pi = 0; pi < global.payload->build_partition_count; ++pi)
					{
						SpillDirectHashJoinTail(ctx, local.partition_key_segmented[pi], "key", true, local_spill);
						SpillDirectHashJoinPublishedSegments(ctx, local.partition_key_segmented[pi], "key", true, local_spill);
						if (!global.payload->build_rows_use_keys)
						{
							SpillDirectHashJoinTail(ctx, local.partition_row_segmented[pi], "row", true, local_spill);
							SpillDirectHashJoinPublishedSegments(ctx, local.partition_row_segmented[pi], "row", true, local_spill);
						}
						if (buffer::YaapBufferResidentBytes(buffer_state) + allocation_headroom <= buffer_state->hard_limit)
							break;
					}
				}
			};
			if (PipelineCancelRequested(ctx))
				return SinkResultType::FINISHED;

			const uint32_t pcount = global.payload->build_partition_count;
			if (pcount > 64u)
				elog(ERROR, "pg_yaap: hash join partition count %u exceeds 64", pcount);

			uint64_t batch_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
			HashGroupBatchLogical(local.build_key_layout, in, batch_hashes);

			/* Single-pass counting sort by radix partition_id so each partition's
			 * YaapSegmentedTdc active tail is reserved & scattered contiguously. */
			uint16_t part_counts[64]{};
			uint8_t row_parts[PIPELINE_DEFAULT_CHUNK_SIZE];
			const uint32_t pshift = global.payload->partition_shift;
			const uint32_t pmask = global.payload->partition_mask;
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint32_t pid = static_cast<uint32_t>(batch_hashes[s] >> pshift) & pmask;
				row_parts[s] = static_cast<uint8_t>(pid);
				++part_counts[pid];
			}
			uint16_t part_offsets[65]{};
			uint16_t part_cursors[64]{};
			uint16_t acc = 0;
			for (uint32_t pid = 0; pid < pcount; ++pid)
			{
				part_offsets[pid] = acc;
				part_cursors[pid] = acc;
				acc = static_cast<uint16_t>(acc + part_counts[pid]);
			}
			part_offsets[pcount] = acc;
			uint16_t grouped_phys_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
			if (!in.has_selection)
			{
				for (uint16_t s = 0; s < logical_n; ++s)
					grouped_phys_rows[part_cursors[row_parts[s]]++] = s;
			}
			else
			{
				const uint16_t *sel = in.sel_rows();
				for (uint16_t s = 0; s < logical_n; ++s)
					grouped_phys_rows[part_cursors[row_parts[s]]++] = sel[s];
			}

			const bool jit_on = pg_yaap_jit_is_enabled();
			LocalTdcGroupJitSlot *key_jit = jit_on
				? ResolveTdcGroupJitSlot(store_key_layout, logical_n) : nullptr;
			LocalTdcGroupJitSlot *row_jit = (jit_on && !global.payload->build_rows_use_keys)
				? ResolveTdcGroupJitSlot(local.build_layout, logical_n) : nullptr;
			YaapColumnSliceABI key_slices[kMaxTdcGroupJitCols];
			YaapColumnSliceABI row_slices[kMaxTdcGroupJitCols];
			if (key_jit != nullptr && key_jit->scatter_init_fn != nullptr)
			{
				for (uint16_t c = 0; c < key_jit->num_in_cols; ++c)
					key_slices[c] = yaap::core::jit::BindReadColumnSlice(in, key_jit->in_slots[c]);
			}
			if (row_jit != nullptr && row_jit->scatter_init_fn != nullptr)
			{
				for (uint16_t c = 0; c < row_jit->num_in_cols; ++c)
					row_slices[c] = yaap::core::jit::BindReadColumnSlice(in, row_jit->in_slots[c]);
			}
			bool allow_key_jit_scatter = (key_jit != nullptr && key_jit->scatter_init_fn != nullptr);
			bool allow_row_jit_scatter = (row_jit != nullptr && row_jit->scatter_init_fn != nullptr);

			auto scatter_batch_into_writer = [&](buffer::YaapSegmentedTdc &writer,
												 const TupleDataLayout *layout,
												 LocalTdcGroupJitSlot *jit_slot,
												 bool &allow_jit_scatter,
												 const YaapColumnSliceABI *slices,
												 const uint16_t *phys_list,
												 uint16_t cnt,
												 dsa_pointer refs_dp,
												 const char *kind_lbl)
			{
				const bool has_strings = TdcLayoutHasAnyString(layout);
				const size_t row_w = layout->row_width;
				const bool is_1col_fixed = !has_strings &&
					layout->column_count == 1 &&
					layout->aggregate_count == 0 &&
					layout->columns[0].src_col_idx < kDataChunkMaxSlots;
				const uint16_t col0_slot = is_1col_fixed ? layout->columns[0].src_col_idx : 0u;
				const uint32_t col0_off = is_1col_fixed ? layout->columns[0].offset : 0u;
				const uint32_t col0_width = is_1col_fixed ? layout->columns[0].width : 0u;
				const bool layout_has_val = (layout->validity_width > 0);
				const uint32_t val_off = layout_has_val ? TupleDataLayoutValidityOffset(layout) : 0u;
				const auto *col0_vec = is_1col_fixed ? in.try_col(col0_slot) : nullptr;
				const uint8_t *col0_raw = (col0_vec != nullptr && col0_vec->is_active() && col0_vec->is_flat())
					? static_cast<const uint8_t *>(col0_vec->raw_data()) : nullptr;
				const auto *col0_vm = is_1col_fixed ? in.try_validity(col0_slot) : nullptr;
				const bool col0_has_nulls = layout_has_val && col0_vm != nullptr && !col0_vm->all_valid;

				auto append_refs_range = [&](const buffer::YaapSegmentHandle &seg, uint32_t first_idx, uint32_t n)
				{
					if (!DsaPointerIsValid(refs_dp) || n == 0)
						return;
					for (uint32_t k = 0; k < n; ++k)
					{
						auto *rt = static_cast<buffer::YaapSegmentRowRefTable *>(
							dsa_get_address(ctx.dsa, refs_dp));
						if (buffer::YaapSegmentRowRefAppend(ctx.dsa, rt,
								buffer::YaapSegmentRowRef{seg, first_idx + k}) ==
							buffer::YAAP_INVALID_SEGMENT_ROW_REF)
							ereport(ERROR, (errmsg("pg_yaap: local radix build-%s reference append failed", kind_lbl)));
					}
				};

				uint32_t jit_fail_streak = 0;
				uint16_t done = 0;
				while (done < cnt)
				{
					const uint16_t rem = static_cast<uint16_t>(cnt - done);
					if (!has_strings || (allow_jit_scatter && jit_slot != nullptr && jit_slot->scatter_init_fn != nullptr))
					{
						ensure_headroom_for_append(writer, 0u, kind_lbl);
						buffer::YaapSegmentedRowHandle first_h{};
						TupleDataCollection *store = nullptr;
						uint8_t *first_row = nullptr;
						const uint32_t take = buffer::YaapSegmentedTdcReserveZeroHeapBatch(
							ctx.dsa, buffer_state, &writer, rem, &first_h, &store, &first_row);
						if (take == 0)
							ereport(ERROR, (errmsg("pg_yaap: local radix build-%s batch append failed", kind_lbl)));

						if (allow_jit_scatter && jit_slot != nullptr && jit_slot->scatter_init_fn != nullptr)
						{
							uint32_t ok = 0;
							bool rolled_back = false;
							for (; ok < take; ++ok)
							{
								const uint16_t r_idx = phys_list[done + ok];
								uint8_t *dst = first_row + static_cast<size_t>(ok) * row_w;
								if (allow_jit_scatter && jit_slot->scatter_init_fn(slices, r_idx, dst) > 0)
								{
									jit_fail_streak = 0;
									continue;
								}
								if (++jit_fail_streak >= 8u)
									allow_jit_scatter = false;
								const uint32_t req_h = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, r_idx);
								if (TupleDataCollectionHasSpaceForAppend(store, req_h))
								{
									std::memset(dst, 0, row_w);
									ScatterGroupOnly(layout, store, dst, in, r_idx);
									continue;
								}
								buffer::YaapSegmentedTdcRollbackReservedTail(
									&writer, store, first_h.row_index + ok, take - ok);
								append_refs_range(first_h.segment, first_h.row_index, ok);
								done = static_cast<uint16_t>(done + ok);
								ensure_headroom_for_append(writer, req_h, kind_lbl);
								buffer::YaapSegmentedRowHandle sh{};
								TupleDataCollection *ss = nullptr;
								uint8_t *sr = nullptr;
								if (!buffer::YaapSegmentedTdcAppendWithHeap(
										ctx.dsa, buffer_state, &writer, req_h, &sh, &ss, &sr))
									ereport(ERROR, (errmsg("pg_yaap: local radix build-%s append failed", kind_lbl)));
								std::memset(sr, 0, row_w);
								ScatterGroupOnly(layout, ss, sr, in, r_idx);
								append_refs_range(sh.segment, sh.row_index, 1u);
								++done;
								rolled_back = true;
								break;
							}
							if (!rolled_back)
							{
								append_refs_range(first_h.segment, first_h.row_index, take);
								done = static_cast<uint16_t>(done + take);
							}
							continue;
						}

						if (is_1col_fixed && col0_raw != nullptr &&
							(col0_width == 1u || col0_width == 2u || col0_width == 4u ||
							 col0_width == 8u || col0_width == 16u))
						{
							std::memset(first_row, 0, static_cast<size_t>(take) * row_w);
							if (!col0_has_nulls)
							{
								if (col0_width == 4u)
								{
									const auto *src32 = reinterpret_cast<const uint32_t *>(col0_raw);
									for (uint32_t k = 0; k < take; ++k)
									{
										const uint32_t v = src32[phys_list[done + k]];
										std::memcpy(first_row + static_cast<size_t>(k) * row_w + col0_off, &v, 4u);
									}
								}
								else if (col0_width == 8u)
								{
									const auto *src64 = reinterpret_cast<const uint64_t *>(col0_raw);
									for (uint32_t k = 0; k < take; ++k)
									{
										const uint64_t v = src64[phys_list[done + k]];
										std::memcpy(first_row + static_cast<size_t>(k) * row_w + col0_off, &v, 8u);
									}
								}
								else
								{
									for (uint32_t k = 0; k < take; ++k)
									{
										const size_t sr = static_cast<size_t>(phys_list[done + k]) * col0_width;
										std::memcpy(first_row + static_cast<size_t>(k) * row_w + col0_off,
											col0_raw + sr, col0_width);
									}
								}
							}
							else
							{
								for (uint32_t k = 0; k < take; ++k)
								{
									const uint16_t r_idx = phys_list[done + k];
									uint8_t *dst = first_row + static_cast<size_t>(k) * row_w;
									if (col0_vm->row_is_null(r_idx))
										dst[val_off] |= 1u;
									else
										std::memcpy(dst + col0_off,
											col0_raw + static_cast<size_t>(r_idx) * col0_width, col0_width);
								}
							}
						}
						else
						{
							std::memset(first_row, 0, static_cast<size_t>(take) * row_w);
							for (uint32_t k = 0; k < take; ++k)
								ScatterGroupOnly(layout, store,
									first_row + static_cast<size_t>(k) * row_w,
									in, phys_list[done + k]);
						}
						append_refs_range(first_h.segment, first_h.row_index, take);
						done = static_cast<uint16_t>(done + take);
						continue;
					}

					/* Fallback for string-bearing layouts when JIT is disabled */
					const uint16_t r_idx = phys_list[done];
					const uint32_t req_h = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, r_idx);
					ensure_headroom_for_append(writer, req_h, kind_lbl);
					buffer::YaapSegmentedRowHandle sh{};
					TupleDataCollection *ss = nullptr;
					uint8_t *sr = nullptr;
					if (!buffer::YaapSegmentedTdcAppendWithHeap(
							ctx.dsa, buffer_state, &writer, req_h, &sh, &ss, &sr))
						ereport(ERROR, (errmsg("pg_yaap: local radix build-%s append failed", kind_lbl)));
					std::memset(sr, 0, row_w);
					ScatterGroupOnly(layout, ss, sr, in, r_idx);
					append_refs_range(sh.segment, sh.row_index, 1u);
					++done;
				}
			};

			for (uint32_t partition_id = 0; partition_id < pcount; ++partition_id)
			{
				const uint16_t p_cnt = part_counts[partition_id];
				if (p_cnt == 0)
					continue;
				const uint16_t *p_rows = grouped_phys_rows + part_offsets[partition_id];
				auto &part = local_partitions[partition_id];
				if (!global.payload->partition_probe_mode && !DsaPointerIsValid(part.build_key_refs_dp))
					part.build_key_refs_dp = buffer::YaapSegmentRowRefTableCreate(ctx.dsa, 8192u);
				auto &key_writer = local.partition_key_segmented[partition_id];
				initialize_writer(key_writer, store_key_layout,
					store_key_layout_dp, "hash join local radix key writer");
				const dsa_pointer krefs_dp = global.payload->partition_probe_mode
					? InvalidDsaPointer : part.build_key_refs_dp;
				scatter_batch_into_writer(
					key_writer, store_key_layout, key_jit, allow_key_jit_scatter, key_slices,
					p_rows, p_cnt, krefs_dp, "key");

				if (global.payload->build_rows_use_keys)
				{
					part.build_row_refs_dp = part.build_key_refs_dp;
				}
				else
				{
					if (!global.payload->partition_probe_mode && !DsaPointerIsValid(part.build_row_refs_dp))
						part.build_row_refs_dp = buffer::YaapSegmentRowRefTableCreate(ctx.dsa, 8192u);
					auto &row_writer = local.partition_row_segmented[partition_id];
					initialize_writer(row_writer, local.build_layout,
						global.build_layout_dp, "hash join local radix payload writer");
					const dsa_pointer rrefs_dp = global.payload->partition_probe_mode
						? InvalidDsaPointer : part.build_row_refs_dp;
					scatter_batch_into_writer(
						row_writer, local.build_layout, row_jit, allow_row_jit_scatter, row_slices,
						p_rows, p_cnt, rrefs_dp, "payload");
				}
				part.row_count += p_cnt;
			}
			local.build_input_rows += logical_n;
			return SinkResultType::NEED_MORE_INPUT;
		}
		/* Direct hash-join rows are referenced by both finalize and probe.
		 * Keep them resident until the consumer cleanup; there is no safe
		 * eviction victim inside this operator while those references remain
		 * live, so spilling here would make reload fail at the hard limit. */
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state == nullptr)
			elog(ERROR, "pg_yaap: direct segmented hash join buffer state missing");
		buffer::YaapSpillStore *local_spill = nullptr;
		const uint32_t max_resident_published = std::max<uint32_t>(
			32u,
			static_cast<uint32_t>(std::min<uint64_t>(
				UINT32_MAX, (buffer_state->soft_limit / 4u) / (256u * 1024u))));
		if (buffer::YaapBufferOverSoftLimit(buffer_state) ||
			local.key_segmented.segment_count > max_resident_published ||
			(!global.payload->build_rows_use_keys &&
			 local.row_segmented.segment_count > max_resident_published))
			local_spill = EnsureLocalSpillStore(ctx, local);
		SpillDirectHashJoinTail(ctx, local.key_segmented, "key", false, local_spill);
		if (!global.payload->build_rows_use_keys)
			SpillDirectHashJoinTail(ctx, local.row_segmented, "row", false, local_spill);
		/* Bound the resident build window at one input chunk.  Keeping dozens
		 * of published segments resident defeats eviction for wide Q10 rows. */
		SpillDirectHashJoinPublishedSegments(ctx, local.key_segmented, "key", false, local_spill);
		if (!global.payload->build_rows_use_keys)
			SpillDirectHashJoinPublishedSegments(ctx, local.row_segmented, "row", false, local_spill);
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			if (PipelineCancelRequestedEvery(ctx, s))
				return SinkResultType::FINISHED;
			buffer::YaapSegmentedRowHandle key_handle;
			TupleDataCollection *key_store = nullptr;
			uint8_t *key_row = nullptr;
				const uint32_t key_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
					store_key_layout, in, row_idx);
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, buffer_state,
				&local.key_segmented,
					key_heap, &key_handle, &key_store, &key_row))
				{
					auto *active = buffer::YaapSharedSegmentResolve(ctx.dsa,
						local.key_segmented.arena_dp, local.key_segmented.active);
					auto *store = active != nullptr && DsaPointerIsValid(active->payload_dp)
						? static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, active->payload_dp))
						: nullptr;
					ereport(ERROR, (errmsg("pg_yaap: direct segmented hash join key append failed (active=%u generation=%u state=%u row_capacity=%u rows=%u heap_need=%u heap_capacity=%u segment_used=%u segment_capacity=%u resident=%llu hard=%llu)",
						local.key_segmented.active.segment_id,
						local.key_segmented.active.generation,
						active != nullptr ? pg_atomic_read_u32(&active->state) : UINT32_MAX,
						store != nullptr ? store->row_capacity : 0,
						store != nullptr ? pg_atomic_read_u32(&store->row_count) : 0,
						key_heap,
						store != nullptr ? store->heap_capacity : 0,
						active != nullptr ? active->used : 0,
						active != nullptr ? active->capacity : 0,
						(unsigned long long) buffer::YaapBufferResidentBytes(buffer_state),
						(unsigned long long) buffer_state->hard_limit)));
				}
			std::memset(key_row, 0, store_key_layout->row_width);
			ScatterGroupOnly(store_key_layout, key_store, key_row, in, row_idx);
				auto *key_segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
					local.key_segmented.arena_dp, key_handle.segment);
			if (key_segment == nullptr || buffer::YaapSegmentRowRefAppend(ctx.dsa,
				static_cast<buffer::YaapSegmentRowRefTable *>(dsa_get_address(ctx.dsa,
					local.key_refs_dp)), buffer::YaapSegmentRowRef{key_handle.segment,
						key_handle.row_index}) == buffer::YAAP_INVALID_SEGMENT_ROW_REF)
				ereport(ERROR, (errmsg("pg_yaap: direct segmented hash join key reference failed")));
			if (!global.payload->build_rows_use_keys)
			{
				buffer::YaapSegmentedRowHandle row_handle;
				TupleDataCollection *row_store = nullptr;
				uint8_t *row = nullptr;
				if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, buffer_state,
					&local.row_segmented,
					TupleDataCollectionRequiredHeapBytesForChunkRow(local.build_layout,
						in, row_idx), &row_handle, &row_store, &row))
					ereport(ERROR, (errmsg("pg_yaap: direct segmented hash join payload append failed")));
				std::memset(row, 0, local.build_layout->row_width);
				ScatterGroupOnly(local.build_layout, row_store, row, in, row_idx);
					auto *row_segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
					local.row_segmented.arena_dp, row_handle.segment);
				if (row_segment == nullptr || buffer::YaapSegmentRowRefAppend(ctx.dsa,
					static_cast<buffer::YaapSegmentRowRefTable *>(dsa_get_address(ctx.dsa,
						local.row_refs_dp)), buffer::YaapSegmentRowRef{row_handle.segment,
							row_handle.row_index}) == buffer::YAAP_INVALID_SEGMENT_ROW_REF)
					ereport(ERROR, (errmsg("pg_yaap: direct segmented hash join payload reference failed")));
			}
		}
		local.build_input_rows += logical_n;
		local.build_keys_dp = local.key_segmented.active.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, local.key_segmented.arena_dp,
				local.key_segmented.active)->payload_dp : InvalidDsaPointer;
		local.build_keys = ResolveTdc(ctx.dsa, local.build_keys_dp);
		if (!global.payload->build_rows_use_keys)
		{
			local.build_rows_dp = buffer::YaapSharedSegmentResolve(ctx.dsa,
				local.row_segmented.arena_dp, local.row_segmented.active)->payload_dp;
			local.build_rows = ResolveTdc(ctx.dsa, local.build_rows_dp);
		}
		return SinkResultType::NEED_MORE_INPUT;
	}

	for (uint16_t s = 0; s < logical_n; ++s)
	{
		const uint16_t row_idx = in.physical_row(s);
		if (PipelineCancelRequestedEvery(ctx, s))
			return SinkResultType::FINISHED;
		EnsureJoinLocalCapacity(ctx,
			global.payload,
			store_key_layout_dp,
			store_key_layout,
			global.build_layout_dp,
			local.build_layout,
			local,
			in,
			row_idx);
		uint8_t *key_row_ptr = nullptr;
		uint8_t *row_ptr = nullptr;
		const uint32_t key_appended = TupleDataCollectionAppendRow(local.build_keys, &key_row_ptr);
		const uint32_t appended = global.payload->build_rows_use_keys
			? key_appended
			: TupleDataCollectionAppendRow(local.build_rows, &row_ptr);
		if (key_appended == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: hash join local build key row capacity exceeded");
		if (appended == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: hash join local build row capacity exceeded");
		if (global.payload->build_rows_use_keys)
			row_ptr = key_row_ptr;
		ScatterGroupOnly(store_key_layout, local.build_keys, key_row_ptr, in, row_idx);
		if (!global.payload->build_rows_use_keys)
			ScatterGroupOnly(local.build_layout, local.build_rows, row_ptr, in, row_idx);
	}

	(void) ctx;
	local.build_input_rows += logical_n;
	return SinkResultType::NEED_MORE_INPUT;
}

static dsa_pointer
AppendOrPublishSegmentedDesc(dsa_area *dsa,
                             dsa_pointer existing_desc_dp,
                             const buffer::YaapSegmentedTdc &writer)
{
	if (!DsaPointerIsValid(existing_desc_dp))
		return buffer::YaapSegmentedTdcPublishDesc(dsa, writer);
	auto *desc = static_cast<buffer::YaapSegmentedTdcSharedDesc *>(
		dsa_get_address(dsa, existing_desc_dp));
	auto *new_first = buffer::YaapSharedSegmentResolve(dsa, writer.arena_dp, writer.first);
	if (desc == nullptr || new_first == nullptr)
		elog(ERROR, "pg_yaap: hash join segmented descriptor append failed");
	if (!DsaPointerIsValid(desc->first_desc_dp))
	{
		desc->first_desc_dp = new_first->self_dp;
	}
	else
	{
		auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(dsa, desc->first_desc_dp));
		while (DsaPointerIsValid(tail->chain_next_dp))
			tail = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(dsa, tail->chain_next_dp));
		tail->chain_next_dp = new_first->self_dp;
	}
	desc->row_count += writer.row_count;
	return existing_desc_dp;
}

SinkCombineResultType
ExecHashJoin::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(input.global_state);
	if (input.local_state != nullptr)
	{
		PublishLocalRuntimeFilter(global, static_cast<HashJoinLocalSinkState &>(*input.local_state));
		PublishLocalKeyRange(global, static_cast<HashJoinLocalSinkState &>(*input.local_state));
	}
	if (global.payload != nullptr && global.payload->direct_segmented_build &&
		global.payload->build_partition_count > 1)
	{
		if (input.partition_id != UINT32_MAX || input.local_state == nullptr ||
			ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: partitioned segmented hash join expects one producer Combine task per worker");
		auto &local = static_cast<HashJoinLocalSinkState &>(*input.local_state);
		auto *local_parts = DsaPointerIsValid(local.partition_state_dp)
			? static_cast<HashJoinLocalPartitionState *>(dsa_get_address(ctx.dsa,
				local.partition_state_dp)) : nullptr;
		auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
		if (local_parts == nullptr || registry == nullptr ||
			ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: partitioned segmented hash join Combine state missing");

		for (uint32_t part_idx = 0; part_idx < global.payload->build_partition_count; ++part_idx)
		{
			auto &key_writer = local.partition_key_segmented[part_idx];
			auto &part = local_parts[part_idx];
			if (key_writer.first.IsValid())
			{
				buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &key_writer);
				part.build_key_segment_desc_dp = AppendOrPublishSegmentedDesc(
					ctx.dsa, part.build_key_segment_desc_dp, key_writer);
				if (PartitionedHashJoinShouldSpill(ResolveBufferState(ctx)))
					SpillDirectHashJoinPublishedSegments(ctx, key_writer, "radix-key", true,
						EnsureLocalSpillStore(ctx, local));
			}
			if (global.payload->build_rows_use_keys)
			{
				part.build_row_segment_desc_dp = part.build_key_segment_desc_dp;
				part.build_row_refs_dp = part.build_key_refs_dp;
			}
			else
			{
				auto &row_writer = local.partition_row_segmented[part_idx];
				if (row_writer.first.IsValid())
				{
					buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &row_writer);
					part.build_row_segment_desc_dp = AppendOrPublishSegmentedDesc(
						ctx.dsa, part.build_row_segment_desc_dp, row_writer);
					if (PartitionedHashJoinShouldSpill(ResolveBufferState(ctx)))
						SpillDirectHashJoinPublishedSegments(ctx, row_writer, "radix-payload", true,
							EnsureLocalSpillStore(ctx, local));
				}
			}
			if (global.payload->partition_probe_mode && DsaPointerIsValid(part.build_key_segment_desc_dp))
			{
				const uint64_t published_key_rows =
					buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_key_segment_desc_dp)->row_count;
				const uint64_t published_row_rows = global.payload->build_rows_use_keys
					? published_key_rows
					: (DsaPointerIsValid(part.build_row_segment_desc_dp)
						? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_row_segment_desc_dp)->row_count
						: 0);
				if (published_key_rows != part.row_count || published_row_rows != part.row_count)
					elog(ERROR, "pg_yaap: local radix writer row count mismatch");
			}
			if (DsaPointerIsValid(part.build_key_refs_dp))
				part.row_count = pg_atomic_read_u32(
					&static_cast<buffer::YaapSegmentRowRefTable *>(
						dsa_get_address(ctx.dsa, part.build_key_refs_dp))->count);
		}
		if (local.spill_store)
			local.spill_store->Close();
		registry[ExecutionTaskSlot(ctx)].partition_state_dp = local.partition_state_dp;
		return SinkCombineResultType::FINISHED;
	}
	if (global.payload != nullptr && global.payload->build_partition_count > 1)
	{
		const TupleDataLayout *store_key_layout =
			HashJoinStoredKeyLayout(global.build_key_layout, global.build_layout);
		const dsa_pointer store_key_layout_dp =
			HashJoinStoredKeyLayoutDp(global.build_key_layout, global.build_layout,
				global.build_key_layout_dp, global.build_layout_dp);
		/* The leader's optional Run contribution is combined inline during
		 * Finalize, after all partition-owner tasks have completed. */
		if (input.partition_id == UINT32_MAX)
		{
			if (input.local_state == nullptr)
				elog(ERROR, "pg_yaap: hash join leader partition combine state missing");
			auto &leader_local = static_cast<HashJoinLocalSinkState &>(*input.local_state);
			auto *parts = ResolveHashJoinPartitions(ctx.dsa, global.payload);
			if (parts == nullptr || leader_local.build_keys == nullptr || leader_local.build_rows == nullptr)
				elog(ERROR, "pg_yaap: hash join leader partition state missing");
			const uint32_t count = pg_atomic_read_u32(&leader_local.build_keys->row_count);
			for (uint32_t row_idx = 0; row_idx < count; ++row_idx)
			{
				const uint8_t *src_key = TupleDataCollectionGetRowConst(leader_local.build_keys, row_idx);
				const uint8_t *src_row = TupleDataCollectionGetRowConst(leader_local.build_rows, row_idx);
				uint64_t hash = 0;
				if (!TryHashSingleJoinKeyRow(global.build_key_layout, leader_local.build_keys, src_key, hash))
					hash = HashGroupRow(global.build_key_layout, leader_local.build_keys, src_key);
				HashJoinPartition &part = parts[HashJoinPartitionIndex(hash, global.payload)];
				EnsureJoinPartitionCapacity(ctx, global.payload, part,
					store_key_layout, store_key_layout_dp, global.build_layout,
					global.build_layout_dp, leader_local.build_keys, src_key,
					leader_local.build_rows, src_row);
				auto *keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
				auto *rows = global.payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
				uint8_t *dst_key = nullptr;
				uint8_t *dst_row = nullptr;
				if (TupleDataCollectionAppendRow(keys, &dst_key) == TDC_INVALID_ROW_INDEX ||
					(!global.payload->build_rows_use_keys && TupleDataCollectionAppendRow(rows, &dst_row) == TDC_INVALID_ROW_INDEX))
					elog(ERROR, "pg_yaap: hash join leader partition append failed");
				if (global.payload->build_rows_use_keys)
					dst_row = dst_key;
				CopyBuildRow(store_key_layout, leader_local.build_keys, src_key, keys, dst_key);
				if (!global.payload->build_rows_use_keys)
					CopyBuildRow(global.build_layout, leader_local.build_rows, src_row, rows, dst_row);
			}
			return SinkCombineResultType::FINISHED;
		}
		if (input.partition_id >= global.payload->build_partition_count)
			elog(ERROR, "pg_yaap: hash join combine partition %u out of range", input.partition_id);
		auto *partitions = ResolveHashJoinPartitions(ctx.dsa, global.payload);
		auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
		if (partitions == nullptr || registry == nullptr)
			elog(ERROR, "pg_yaap: hash join partition state missing during combine");
		HashJoinPartition &part = partitions[input.partition_id];
		for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
		{
			auto *local_keys = ResolveTdc(ctx.dsa, registry[slot].build_keys_dp);
			auto *local_rows = global.payload->build_rows_use_keys ? local_keys :
				ResolveTdc(ctx.dsa, registry[slot].build_rows_dp);
			if (local_keys == nullptr || local_rows == nullptr)
				continue;
			const uint32_t local_count = pg_atomic_read_u32(&local_keys->row_count);
			for (uint32_t row_idx = 0; row_idx < local_count; ++row_idx)
			{
				const uint8_t *src_key = TupleDataCollectionGetRowConst(local_keys, row_idx);
				uint64_t hash = 0;
				if (!TryHashSingleJoinKeyRow(global.build_key_layout, local_keys, src_key, hash))
					hash = HashGroupRow(global.build_key_layout, local_keys, src_key);
				if (HashJoinPartitionIndex(hash, global.payload) != input.partition_id)
					continue;
				const uint8_t *src_row = TupleDataCollectionGetRowConst(local_rows, row_idx);
				EnsureJoinPartitionCapacity(ctx, global.payload, part,
					store_key_layout, store_key_layout_dp,
					global.build_layout, global.build_layout_dp,
					local_keys, src_key, local_rows, src_row);
				auto *keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
				auto *rows = global.payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
				uint8_t *dst_key = nullptr;
				uint8_t *dst_row = nullptr;
				if (TupleDataCollectionAppendRow(keys, &dst_key) == TDC_INVALID_ROW_INDEX ||
					(!global.payload->build_rows_use_keys &&
					 TupleDataCollectionAppendRow(rows, &dst_row) == TDC_INVALID_ROW_INDEX))
					elog(ERROR, "pg_yaap: hash join partition append failed");
				if (global.payload->build_rows_use_keys)
					dst_row = dst_key;
				CopyBuildRow(store_key_layout, local_keys, src_key, keys, dst_key);
				if (!global.payload->build_rows_use_keys)
					CopyBuildRow(global.build_layout, local_rows, src_row, rows, dst_row);
			}
		}
		part.row_count = pg_atomic_read_u32(&ResolveTdc(ctx.dsa, part.build_keys_dp)->row_count);
		pg_atomic_add_fetch_u32(&global.payload->combine_partitions_done, 1);
		return SinkCombineResultType::FINISHED;
	}
	/* A flat single-partition COMBINE can be claimed by any executor.
	 * Rebuild its producer view from DSA handles, not process-private RUN state. */
	HashJoinLocalSinkState published;
	LocalSinkState *local_state = input.local_state;
	if (local_state == nullptr)
	{
		auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
		if (registry == nullptr || ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: hash join published producer slot missing");
		const auto &entry = registry[ExecutionTaskSlot(ctx)];
		if (!DsaPointerIsValid(entry.build_keys_dp) && entry.row_count == 0)
			return SinkCombineResultType::FINISHED;
		published.build_keys_dp = entry.build_keys_dp;
		published.build_rows_dp = global.payload->build_rows_use_keys
			? entry.build_keys_dp : entry.build_rows_dp;
		published.build_keys = ResolveTdc(ctx.dsa, published.build_keys_dp);
		published.build_rows = ResolveTdc(ctx.dsa, published.build_rows_dp);
		published.build_key_layout = global.build_key_layout;
		published.build_layout = global.build_layout;
		local_state = &published;
	}
	auto &local = static_cast<HashJoinLocalSinkState &>(*local_state);
	if (local.build_keys == nullptr || local.build_rows == nullptr)
		elog(ERROR, "pg_yaap: hash join combine local build rows missing");
	if (global.payload->direct_segmented_build)
	{
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &local.key_segmented);
		if (!global.payload->build_rows_use_keys)
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &local.row_segmented);
		auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
		if (registry == nullptr || ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: direct segmented hash join registry missing");
		HashJoinLocalBuildRegistryEntry &entry = registry[ExecutionTaskSlot(ctx)];
		if (local.key_segmented.row_count > 0 || !DsaPointerIsValid(entry.build_key_segment_desc_dp))
		{
			entry.build_key_segment_desc_dp = AppendOrPublishSegmentedDesc(ctx.dsa,
				entry.build_key_segment_desc_dp, local.key_segmented);
			entry.build_row_segment_desc_dp = global.payload->build_rows_use_keys
				? entry.build_key_segment_desc_dp
				: AppendOrPublishSegmentedDesc(ctx.dsa,
					entry.build_row_segment_desc_dp, local.row_segmented);
		}
		else if (!global.payload->build_rows_use_keys && DsaPointerIsValid(local.row_segmented.arena_dp))
		{
			/* Retire empty preallocated wave-2 segments when wave 2 received 0 rows. */
			auto *buf = ResolveBufferState(ctx);
			buffer::YaapSegmentedTdcDestroy(ctx.dsa, buf, &local.key_segmented);
			buffer::YaapSegmentedTdcDestroy(ctx.dsa, buf, &local.row_segmented);
		}
		else if (DsaPointerIsValid(local.key_segmented.arena_dp))
		{
			buffer::YaapSegmentedTdcDestroy(ctx.dsa, ResolveBufferState(ctx), &local.key_segmented);
		}
		entry.build_key_refs_dp = local.key_refs_dp;
		entry.build_row_refs_dp = global.payload->build_rows_use_keys
			? local.key_refs_dp : local.row_refs_dp;
		if (local.spill_store)
			local.spill_store->Close();
		/* Each producer owns its registry slot. Finalize merges only after all
		 * producers have published, avoiding allocation while holding a spinlock. */
		return SinkCombineResultType::FINISHED;
	}

	const TupleDataLayout *store_key_layout =
		HashJoinStoredKeyLayout(global.build_key_layout, global.build_layout);
	if (TdcLayoutHasAnyString(store_key_layout))
	{
		const uint32_t local_row_count = pg_atomic_read_u32(&local.build_keys->row_count);
		if (local_row_count != pg_atomic_read_u32(&local.build_rows->row_count))
			elog(ERROR, "pg_yaap: hash join local build key/payload row counts diverged");
		uint32_t row_idx = 0;
		while (row_idx < local_row_count)
		{
			if (PipelineCancelRequested(ctx))
				return SinkCombineResultType::FINISHED;
			const uint32_t batch_end = std::min(row_idx + 64u, local_row_count);
			::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global.payload->mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::HASH_JOIN);
			PG_TRY();
			{
				yaap::postgres::InvokeWithCppToPgBridge([&]() {
					for (; row_idx < batch_end; ++row_idx)
					{
						const uint8_t *src_key_row = TupleDataCollectionGetRowConst(local.build_keys, row_idx);
						const uint8_t *src_row = TupleDataCollectionGetRowConst(local.build_rows, row_idx);
						EnsureJoinGlobalCapacity(ctx,
							global,
							src_key_row,
							local.build_keys,
							src_row,
							local.build_rows);
						uint8_t *dst_key_row = nullptr;
						uint8_t *dst_row = nullptr;
						const uint32_t key_appended = TupleDataCollectionAppendRow(global.build_keys, &dst_key_row);
						const uint32_t appended = global.payload->build_rows_use_keys
							? key_appended
							: TupleDataCollectionAppendRow(global.build_rows, &dst_row);
						if (key_appended == TDC_INVALID_ROW_INDEX)
							elog(ERROR, "pg_yaap: hash join global build key row capacity exceeded during combine");
						if (appended == TDC_INVALID_ROW_INDEX)
							elog(ERROR, "pg_yaap: hash join global build row capacity exceeded during combine");
						if (global.payload->build_rows_use_keys)
							dst_row = dst_key_row;
						CopyBuildRow(store_key_layout, local.build_keys, src_key_row, global.build_keys, dst_key_row);
						if (!global.payload->build_rows_use_keys)
							CopyBuildRow(global.build_layout, local.build_rows, src_row, global.build_rows, dst_row);
					}
				});
			}
			PG_CATCH();
			{
				LWLockRelease(&global.payload->mutex);
				PG_RE_THROW();
			}
			PG_END_TRY();
			LWLockRelease(&global.payload->mutex);
		}

		global.payload->combined = true;
		return SinkCombineResultType::FINISHED;
	}

	return ExecuteHashJoinCombine(ctx, global, local);
}

SinkCombineResultType
ExecHashJoin::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(input.global_state);
	if (input.local_state != nullptr)
	{
		PublishLocalRuntimeFilter(global, static_cast<HashJoinLocalSinkState &>(*input.local_state));
		PublishLocalKeyRange(global, static_cast<HashJoinLocalSinkState &>(*input.local_state));
	}
	if (global.payload != nullptr && global.payload->direct_segmented_build)
		return Combine(ctx, input);
	/* Flat DSA rows are already registered, including any growth. Their
	 * shared offsets can only be prepared after every RUN has completed. */
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecHashJoin::FinalizePartition(ExecCtx &ctx,
									GlobalSinkState &gstate,
									uint32_t partition_id)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(gstate);
	auto *payload = global.payload;
	if (payload == nullptr || !payload->direct_segmented_build ||
		payload->build_partition_count <= 1 || partition_id >= payload->build_partition_count)
		elog(ERROR, "pg_yaap: invalid partitioned segmented hash join finalize request");
	auto *partitions = ResolveHashJoinPartitions(ctx.dsa, payload);
	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	if (partitions == nullptr || registry == nullptr)
		elog(ERROR, "pg_yaap: partitioned segmented hash join finalize state missing");
	HashJoinPartition &part = partitions[partition_id];
	uint64_t total_rows = 0;
	uint64_t all_partition_rows = payload->partition_probe_mode ? payload->segmented_row_count : 0;
	for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
	{
		if (!DsaPointerIsValid(registry[slot].partition_state_dp))
			continue;
		auto *local_parts = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		if (local_parts == nullptr)
			elog(ERROR, "pg_yaap: local radix partition registry is unmapped");
		if (!payload->partition_probe_mode)
			for (uint32_t i = 0; i < payload->build_partition_count; ++i)
				all_partition_rows += local_parts[i].row_count;
		const auto &local_part = local_parts[partition_id];
		if (DsaPointerIsValid(local_part.build_key_refs_dp))
		{
			auto *local_refs = static_cast<const buffer::YaapSegmentRowRefTable *>(
				dsa_get_address(ctx.dsa, local_part.build_key_refs_dp));
			total_rows += pg_atomic_read_u32(
				const_cast<pg_atomic_uint32 *>(&local_refs->count));
		}
	}
	if (total_rows > UINT32_MAX / 2u)
		ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
			errmsg("pg_yaap: hash join partition %u exceeds the supported row-index range",
				partition_id)));
	if (total_rows > 0)
	{
		part.row_count = static_cast<uint32_t>(total_rows);
		uint32_t capacity = 1;
		while (capacity < part.row_count * 2u)
			capacity <<= 1;
		part.hash_table_capacity = capacity;
		auto *buffer_state = ResolveBufferState(ctx);
		const auto &key_col = global.build_key_layout->columns[0];
		const bool integer_key = global.build_key_layout->column_count == 1 &&
			(key_col.kind == TdcColumnKind::INT32 || key_col.kind == TdcColumnKind::INT64);
		/* Exact scalar keys replace the salt array, avoiding key-segment I/O
		 * on probe. Bound the extra resident directory bytes for this join;
		 * larger builds retain the ordinary spillable-key path. */
		const bool nkm = null_keys_match_;
		const bool cache_keys = !nkm && integer_key && buffer_state != nullptr &&
			all_partition_rows * (key_col.width - sizeof(uint16_t)) <= buffer_state->hard_limit / 16u;
		const uint32_t entry_bytes = cache_keys ? key_col.width : sizeof(uint16_t);
		const uint64_t directory_bytes = static_cast<uint64_t>(capacity) * sizeof(uint32_t) +
			static_cast<uint64_t>(part.row_count) * (sizeof(uint32_t) * 3u + entry_bytes);
		if (buffer_state == nullptr)
			elog(ERROR, "pg_yaap: partitioned segmented hash join buffer state missing during finalize");
		if (directory_bytes > buffer_state->hard_limit)
			ereport(ERROR, (errmsg("pg_yaap: partitioned segmented hash join directory exceeds query memory limit (partition=%u rows=%u bytes=%llu hard=%llu)",
				partition_id, part.row_count, (unsigned long long) directory_bytes,
				(unsigned long long) buffer_state->hard_limit)));
		/* Reserve atomically before allocating maps or arrays. Several
		 * partition builders can reach this point concurrently. */
		RuntimeAcquireExternalBytes(ctx, directory_bytes, "radix hash join partition directory");
		part.directory_charged_bytes = directory_bytes;
		part.build_row_slots_dp = YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(part.row_count) * sizeof(uint32_t));
		part.build_row_local_idxs_dp = YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(part.row_count) * sizeof(uint32_t));
		auto *row_slots = static_cast<uint32_t *>(dsa_get_address(ctx.dsa,
			part.build_row_slots_dp));
		auto *row_local_idxs = static_cast<uint32_t *>(dsa_get_address(ctx.dsa,
			part.build_row_local_idxs_dp));
		uint32_t offset = 0;
		for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
		{
			if (!DsaPointerIsValid(registry[slot].partition_state_dp))
				continue;
			auto *local_parts = static_cast<HashJoinLocalPartitionState *>(
				dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
			const auto &local_part = local_parts[partition_id];
			if (!DsaPointerIsValid(local_part.build_key_refs_dp))
				continue;
			const auto *local_keys = static_cast<const buffer::YaapSegmentRowRefTable *>(
				dsa_get_address(ctx.dsa, local_part.build_key_refs_dp));
			const uint32_t count = pg_atomic_read_u32(
				const_cast<pg_atomic_uint32 *>(&local_keys->count));
			for (uint32_t local_idx = 0; local_idx < count; ++local_idx)
			{
				row_slots[offset] = slot;
				row_local_idxs[offset] = local_idx;
				++offset;
			}
		}
		if (offset != part.row_count)
			elog(ERROR, "pg_yaap: radix hash join row mapping count mismatch");
		part.hash_table_dp = YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(capacity) * sizeof(uint32_t));
		part.hash_links_dp = YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(part.row_count) * sizeof(uint32_t));
		part.hash_key_values_dp = cache_keys ? YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(part.row_count) * key_col.width) : InvalidDsaPointer;
		part.hash_salts_dp = cache_keys ? InvalidDsaPointer : YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(part.row_count) * sizeof(uint16_t));
		auto *heads = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, part.hash_table_dp));
		auto *links = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, part.hash_links_dp));
		auto *salts = cache_keys ? nullptr :
			static_cast<uint16_t *>(dsa_get_address(ctx.dsa, part.hash_salts_dp));
		auto *key_values = cache_keys ?
			static_cast<uint8_t *>(dsa_get_address(ctx.dsa, part.hash_key_values_dp)) : nullptr;
		std::memset(heads, 0xFF, static_cast<size_t>(capacity) * sizeof(uint32_t));

		HashJoinReadWindow window(ctx, payload->segment_arena_dp);
		PG_ENSURE_ERROR_CLEANUP(ReleaseHashJoinReadWindow, PointerGetDatum(&window));
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
				uint32_t row_idx = 0;
				for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
				{
					if (!DsaPointerIsValid(registry[slot].partition_state_dp))
						continue;
					const auto *local_parts = static_cast<const HashJoinLocalPartitionState *>(
						dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
					const auto &local_part = local_parts[partition_id];
					if (!DsaPointerIsValid(local_part.build_key_refs_dp))
						continue;
					/* Same slot-major order as the row mapping above. Resolve the
					 * local block once instead of redoing the mapping for every key. */
					for (uint32_t local_idx = 0; local_idx < local_part.row_count; ++local_idx, ++row_idx)
					{
						if ((local_idx & 1023u) == 0)
							CHECK_FOR_INTERRUPTS();
						TupleDataCollection *key_store = nullptr;
						const uint8_t *key_row = AcquireSegmentedHashJoinRowFromRefs(ctx,
							payload, local_part.build_key_refs_dp, local_idx, &window, true, &key_store);
						if (key_store == nullptr || key_row == nullptr || row_idx >= part.row_count)
							elog(ERROR, "pg_yaap: partitioned segmented hash join key row unavailable");
						uint64_t hash = 0;
						if (!TryHashSingleJoinKeyRow(global.build_key_layout, key_store, key_row, hash))
							hash = HashGroupRow(global.build_key_layout, key_store, key_row);
						if (HashJoinPartitionIndex(hash, payload) != partition_id)
							elog(ERROR, "pg_yaap: build row assigned to the wrong radix partition");
						if (cache_keys)
							std::memcpy(key_values + static_cast<size_t>(row_idx) * key_col.width,
								key_row + key_col.offset, key_col.width);
						else
							salts[row_idx] = HashJoinSalt(hash);
						const uint32_t bucket = static_cast<uint32_t>(hash) & (capacity - 1u);
						links[row_idx] = heads[bucket];
						heads[bucket] = row_idx;
					}
				}
				if (row_idx != part.row_count)
					elog(ERROR, "pg_yaap: hash join finalize row count mismatch");
			});
		}
		PG_END_ENSURE_ERROR_CLEANUP(ReleaseHashJoinReadWindow, PointerGetDatum(&window));
		window.Release();
		/* Finalize has to read spilled build segments to compute hashes. Keep
		 * those reloads transient so the completed radix partition still leaves
		 * room for its non-spillable directory and later hash-join builds. */
		while (!payload->partition_probe_mode && buffer::YaapBufferOverSoftLimit(buffer_state) &&
			EvictOneHashJoinSegment(ctx, buffer::YaapSegmentHandle{}, 0))
		;
	}
	else
	{
		part.row_count = 0;
		part.hash_table_capacity = 0;
		part.hash_table_dp = InvalidDsaPointer;
		part.hash_links_dp = InvalidDsaPointer;
		part.hash_salts_dp = InvalidDsaPointer;
		part.hash_key_values_dp = InvalidDsaPointer;
		part.build_key_refs_dp = InvalidDsaPointer;
		part.build_row_refs_dp = InvalidDsaPointer;
	}

	const uint32_t completed = pg_atomic_add_fetch_u32(&payload->finalize_partitions_done, 1);
	if (completed == payload->build_partition_count && !payload->partition_probe_mode)
	{
		uint64_t total_rows = 0;
		for (uint32_t i = 0; i < payload->build_partition_count; ++i)
			total_rows += partitions[i].row_count;
		if (total_rows > UINT32_MAX)
			elog(ERROR, "pg_yaap: partitioned segmented hash join row count overflow");
		payload->segmented_row_count = static_cast<uint32_t>(total_rows);
		payload->combined = true;
		payload->segmented_build = true;
		FinalizeAllRuntimeFilters(global);
		payload->finalized = true;
		global.finalized = true;
	}
	return SinkFinalizeType::READY;
}

SinkFinalizeType
ExecHashJoin::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<HashJoinGlobalSinkState &>(gstate);
	if (global.payload != nullptr && global.payload->direct_segmented_build &&
		global.payload->build_partition_count > 1)
	{
		if (global.payload->partition_probe_mode)
		{
			/* The paired probe source finalizes only its admitted partition. */
			auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
			uint64_t rows = 0;
			for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
			{
				if (!DsaPointerIsValid(registry[slot].partition_state_dp)) continue;
				const auto *parts = static_cast<const HashJoinLocalPartitionState *>(
					dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
				for (uint32_t part = 0; part < global.payload->build_partition_count; ++part)
					rows += parts[part].row_count;
			}
			if (rows > UINT32_MAX) elog(ERROR, "pg_yaap: paired build row count overflow");
			global.payload->segmented_row_count = static_cast<uint32_t>(rows);
			global.payload->segmented_build = true;
			global.payload->combined = true;
			FinalizeAllRuntimeFilters(global);
			global.payload->finalized = true;
			global.finalized = true;
			return SinkFinalizeType::READY;
		}
		/* Partition directories were built by worker FINALIZE tasks. */
		if (!global.payload->finalized)
			elog(ERROR, "pg_yaap: partitioned segmented hash join finalized on the leader before its workers");
		FinalizeAllRuntimeFilters(global);
		global.finalized = true;
		return SinkFinalizeType::READY;
	}
	if (global.payload != nullptr && global.payload->build_partition_count > 1)
	{
		auto *partitions = ResolveHashJoinPartitions(ctx.dsa, global.payload);
		if (partitions == nullptr)
			elog(ERROR, "pg_yaap: hash join partition state missing during finalize");
		for (uint32_t partition_id = 0; partition_id < global.payload->build_partition_count; ++partition_id)
		{
			HashJoinPartition &part = partitions[partition_id];
			auto *keys = ResolveTdc(ctx.dsa, part.build_keys_dp);
			if (keys == nullptr)
				elog(ERROR, "pg_yaap: hash join partition keys missing during finalize");
			const uint32_t row_count = pg_atomic_read_u32(&keys->row_count);
			part.row_count = row_count;
			if (row_count == 0)
				continue;
			uint32_t capacity = 1;
			while (capacity < row_count * 2u)
				capacity <<= 1;
			part.hash_table_capacity = capacity;
			const uint64_t directory_bytes = static_cast<uint64_t>(capacity) * sizeof(uint32_t) +
				static_cast<uint64_t>(row_count) * (sizeof(uint32_t) + sizeof(uint16_t));
			buffer::YaapBufferChargeExternalBytes(ResolveBufferState(ctx), directory_bytes,
				"hash join partition directory");
			global.payload->directory_charged_bytes += directory_bytes;
			part.hash_table_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(capacity) * sizeof(uint32_t));
			part.hash_links_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(row_count) * sizeof(uint32_t));
			part.hash_salts_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(row_count) * sizeof(uint16_t));
			auto *heads = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, part.hash_table_dp));
			auto *links = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, part.hash_links_dp));
			auto *salts = static_cast<uint16_t *>(dsa_get_address(ctx.dsa, part.hash_salts_dp));
			std::memset(heads, 0xFF, static_cast<size_t>(capacity) * sizeof(uint32_t));
			for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
			{
				const uint8_t *row = TupleDataCollectionGetRowConst(keys, row_idx);
				uint64_t hash = 0;
				if (!TryHashSingleJoinKeyRow(global.build_key_layout, keys, row, hash))
					hash = HashGroupRow(global.build_key_layout, keys, row);
				if (HashJoinPartitionIndex(hash, global.payload) != partition_id)
					elog(ERROR, "pg_yaap: hash join row placed in wrong partition");
				salts[row_idx] = HashJoinSalt(hash);
				const uint32_t bucket = static_cast<uint32_t>(hash) & (capacity - 1u);
				links[row_idx] = heads[bucket];
				heads[bucket] = row_idx;
			}
			keys->finalized = true;
			auto *rows = global.payload->build_rows_use_keys ? keys : ResolveTdc(ctx.dsa, part.build_rows_dp);
			if (rows != nullptr)
				rows->finalized = true;
		}
		global.payload->combined = true;
		FinalizeAllRuntimeFilters(global);
		global.payload->finalized = true;
		global.finalized = true;
		return SinkFinalizeType::READY;
	}
	if (global.payload != nullptr && global.payload->direct_segmented_build)
	{
		auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
		if (registry == nullptr)
			elog(ERROR, "pg_yaap: direct segmented hash join registry missing during finalize");
		global.payload->segmented_row_count = 0;
		for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
		{
				auto &entry = registry[slot];
			if (!DsaPointerIsValid(entry.build_key_refs_dp))
				continue;
			if (!DsaPointerIsValid(global.payload->build_key_refs_dp))
				global.payload->build_key_refs_dp = buffer::YaapSegmentRowRefTableCreate(ctx.dsa,
					8192u);
			if (!global.payload->build_rows_use_keys &&
				!DsaPointerIsValid(global.payload->build_row_refs_dp))
				global.payload->build_row_refs_dp = buffer::YaapSegmentRowRefTableCreate(ctx.dsa,
					8192u);
			if (global.payload->build_rows_use_keys)
				global.payload->build_row_refs_dp = global.payload->build_key_refs_dp;
			auto *key_src = static_cast<const buffer::YaapSegmentRowRefTable *>(
				dsa_get_address(ctx.dsa, entry.build_key_refs_dp));
			auto *key_dst = static_cast<buffer::YaapSegmentRowRefTable *>(
				dsa_get_address(ctx.dsa, global.payload->build_key_refs_dp));
			const uint32_t local_count = pg_atomic_read_u32(
				const_cast<pg_atomic_uint32 *>(&key_src->count));
			for (uint32_t i = 0; i < local_count; ++i)
			{
				const auto *ref = buffer::YaapSegmentRowRefGet(ctx.dsa, key_src, i);
					if (ref == nullptr)
						ereport(ERROR, (errmsg("pg_yaap: direct hash join key ref %u/%u missing from worker %u (capacity=%u)",
							i, local_count, slot, key_src->capacity)));
					if (buffer::YaapSegmentRowRefAppend(ctx.dsa, key_dst, *ref) ==
						buffer::YAAP_INVALID_SEGMENT_ROW_REF)
						ereport(ERROR, (errmsg("pg_yaap: direct hash join key ref append rejected (row=%u segment=%u generation=%u dst_count=%u dst_capacity=%u)",
							ref->row_index, ref->segment.segment_id, ref->segment.generation,
							pg_atomic_read_u32(&key_dst->count), key_dst->capacity)));
			}
			if (!global.payload->build_rows_use_keys)
			{
				auto *row_src = static_cast<const buffer::YaapSegmentRowRefTable *>(
					dsa_get_address(ctx.dsa, entry.build_row_refs_dp));
				auto *row_dst = static_cast<buffer::YaapSegmentRowRefTable *>(
					dsa_get_address(ctx.dsa, global.payload->build_row_refs_dp));
				const uint32_t row_count = pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&row_src->count));
				for (uint32_t i = 0; i < row_count; ++i)
				{
					const auto *ref = buffer::YaapSegmentRowRefGet(ctx.dsa, row_src, i);
						if (ref == nullptr)
							ereport(ERROR, (errmsg("pg_yaap: direct hash join payload ref %u/%u missing from worker %u (capacity=%u)",
								i, row_count, slot, row_src->capacity)));
						if (buffer::YaapSegmentRowRefAppend(ctx.dsa, row_dst, *ref) ==
							buffer::YAAP_INVALID_SEGMENT_ROW_REF)
							ereport(ERROR, (errmsg("pg_yaap: direct hash join payload ref append rejected (row=%u segment=%u generation=%u dst_count=%u dst_capacity=%u)",
								ref->row_index, ref->segment.segment_id, ref->segment.generation,
								pg_atomic_read_u32(&row_dst->count), row_dst->capacity)));
				}
			}
			if (local_count > UINT32_MAX - global.payload->segmented_row_count)
				elog(ERROR, "pg_yaap: segmented hash join row count exceeds uint32 range");
			global.payload->segmented_row_count += local_count;
				/* Finalize has copied this producer's immutable row directory.
				 * Retire the producer-side directory now; retaining both copies
				 * across Probe needlessly doubles DSA metadata for large builds. */
				if (DsaPointerIsValid(entry.build_key_refs_dp))
					buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, entry.build_key_refs_dp);
				if (DsaPointerIsValid(entry.build_row_refs_dp) &&
					entry.build_row_refs_dp != entry.build_key_refs_dp)
					buffer::YaapSegmentRowRefTableDestroy(ctx.dsa, entry.build_row_refs_dp);
				entry.build_key_refs_dp = InvalidDsaPointer;
				entry.build_row_refs_dp = InvalidDsaPointer;
		}

		const uint32_t row_count = global.payload->segmented_row_count;
		global.payload->segmented_build = true;
		/* The directory stays resident while payload segments may spill. Its
		 * lifetime ends after the consuming pipeline RUN barrier. */
		if (row_count > 0)
		{
			uint32_t hash_capacity = 1;
			while (hash_capacity < row_count * 2u)
				hash_capacity <<= 1;
			global.payload->hash_table_capacity = hash_capacity;
			const uint64_t directory_bytes = static_cast<uint64_t>(hash_capacity) * sizeof(uint32_t) +
				static_cast<uint64_t>(row_count) * (sizeof(uint32_t) + sizeof(uint16_t));
				auto *buffer_state = ResolveBufferState(ctx);
				if (buffer_state == nullptr || directory_bytes > buffer_state->hard_limit)
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						errmsg("pg_yaap: hash join directory exceeds query memory limit")));
				/* The build-row index is needed while its payload remains
				 * spillable. Evict published build pages as needed before
				 * reserving this non-spillable directory, then reload on probe. */
				RuntimeAcquireExternalBytes(ctx, directory_bytes, "hash join directory");
			global.payload->directory_charged_bytes += directory_bytes;
			global.payload->hash_table_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(hash_capacity) * sizeof(uint32_t));
			global.payload->hash_links_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(row_count) * sizeof(uint32_t));
			global.payload->hash_salts_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(row_count) * sizeof(uint16_t));
			auto *heads = static_cast<uint32_t *>(dsa_get_address(ctx.dsa,
				global.payload->hash_table_dp));
			auto *links = static_cast<uint32_t *>(dsa_get_address(ctx.dsa,
				global.payload->hash_links_dp));
			auto *salts = static_cast<uint16_t *>(dsa_get_address(ctx.dsa,
				global.payload->hash_salts_dp));
			std::memset(heads, 0xFF, static_cast<size_t>(hash_capacity) * sizeof(uint32_t));
			auto *refs = static_cast<const buffer::YaapSegmentRowRefTable *>(
				dsa_get_address(ctx.dsa, global.payload->build_key_refs_dp));
			HashJoinReadWindow window(ctx, global.payload->segment_arena_dp);
			PG_ENSURE_ERROR_CLEANUP(ReleaseHashJoinReadWindow, PointerGetDatum(&window));
			{
				yaap::postgres::InvokeWithCppToPgBridge([&]() {
					for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
					{
						const auto *ref = buffer::YaapSegmentRowRefGet(ctx.dsa, refs, row_idx);
						if (ref == nullptr)
							elog(ERROR, "pg_yaap: direct segmented hash join key ref missing during finalize");
						TupleDataCollection *tdc = nullptr;
						const uint8_t *row = AcquireSegmentedHashJoinRow(ctx, global.payload, row_idx,
							true, &window, &tdc);
						if (tdc == nullptr || row == nullptr)
							elog(ERROR, "pg_yaap: direct segmented hash join key row missing during finalize");
						uint64_t hash = 0;
						if (!TryHashSingleJoinKeyRow(global.build_key_layout, tdc, row, hash))
							hash = HashGroupRow(global.build_key_layout, tdc, row);
						salts[row_idx] = HashJoinSalt(hash);
						const uint32_t bucket = static_cast<uint32_t>(hash) & (hash_capacity - 1u);
						links[row_idx] = heads[bucket];
						heads[bucket] = row_idx;
					}
				});
			}
			PG_END_ENSURE_ERROR_CLEANUP(ReleaseHashJoinReadWindow, PointerGetDatum(&window));
			window.Release();
		}
		global.payload->combined = true;
		FinalizeAllRuntimeFilters(global);
		global.payload->finalized = true;
		global.finalized = true;
		return SinkFinalizeType::READY;
	}
	if (global.payload != nullptr)
	{
		PublishHashJoinCombinedRows(global);
		global.build_keys = ResolveTdc(ctx.dsa, global.payload->build_keys_dp);
		global.build_rows = ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
	}
	if (global.build_keys == nullptr || global.build_rows == nullptr)
		elog(ERROR, "pg_yaap: hash join finalize missing global build rows");
	const uint32_t row_count = pg_atomic_read_u32(&global.build_keys->row_count);
	if (!global.payload->build_rows_use_keys &&
		row_count != pg_atomic_read_u32(&global.build_rows->row_count))
		elog(ERROR, "pg_yaap: hash join finalize key/payload row counts diverged");
	if (pg_yaap_trace_execution_path)
		ereport(LOG,
			(errmsg("pg_yaap hashjoin finalize build_rows=%u key_width=%u payload_width=%u hash_capacity_pre=%u",
				row_count,
				global.build_key_layout != nullptr ? global.build_key_layout->row_width : 0,
				global.build_layout != nullptr ? global.build_layout->row_width : 0,
				row_count > 0 ? 1u : 0u)));
	if (row_count > 0)
	{
		uint32_t hash_capacity = global.payload->hash_table_capacity;
		if (!DsaPointerIsValid(global.payload->hash_table_dp) ||
			!DsaPointerIsValid(global.payload->hash_links_dp) ||
			!DsaPointerIsValid(global.payload->hash_salts_dp))
		{
			hash_capacity = global.payload->hash_table_capacity;
			if (hash_capacity == 0)
			{
				hash_capacity = 1;
				while (hash_capacity < row_count * 2u)
				{
					if (PipelineCancelRequested(ctx))
						return SinkFinalizeType::READY;
					hash_capacity <<= 1;
				}
			}
			global.payload->hash_table_capacity = hash_capacity;
			const uint64_t directory_bytes = static_cast<uint64_t>(hash_capacity) * sizeof(uint32_t) +
				static_cast<uint64_t>(row_count) * (sizeof(uint32_t) + sizeof(uint16_t));
			buffer::YaapBufferChargeExternalBytes(ResolveBufferState(ctx), directory_bytes,
				"hash join directory");
			global.payload->directory_charged_bytes += directory_bytes;
			global.payload->hash_table_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(hash_capacity) * sizeof(uint32_t));
			global.payload->hash_links_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(row_count) * sizeof(uint32_t));
			global.payload->hash_salts_dp = YaapDsaAllocate(ctx.dsa,
				static_cast<size_t>(row_count) * sizeof(uint16_t));
			auto *bucket_heads = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, global.payload->hash_table_dp));
			auto *buckets = DsaPointerIsValid(global.payload->hash_buckets_dp)
				? static_cast<const uint32_t *>(dsa_get_address(ctx.dsa, global.payload->hash_buckets_dp))
				: nullptr;
			auto *links = static_cast<uint32_t *>(dsa_get_address(ctx.dsa, global.payload->hash_links_dp));
			auto *salts = static_cast<uint16_t *>(dsa_get_address(ctx.dsa, global.payload->hash_salts_dp));
			std::memset(bucket_heads, 0xFF, static_cast<size_t>(hash_capacity) * sizeof(uint32_t));

			for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
			{
				if (PipelineCancelRequestedEvery(ctx, row_idx, 1023u))
					return SinkFinalizeType::READY;
				uint32_t bucket = 0;
				if (buckets != nullptr)
				{
					bucket = buckets[row_idx];
				}
				else
				{
					const uint8_t *row_ptr = TupleDataCollectionGetRowConst(global.build_keys, row_idx);
					uint64_t hash = 0;
					if (!TryHashSingleJoinKeyRow(global.build_key_layout, global.build_keys, row_ptr, hash))
						hash = HashGroupRow(global.build_key_layout, global.build_keys, row_ptr);
					salts[row_idx] = HashJoinSalt(hash);
					bucket = static_cast<uint32_t>(hash) & (hash_capacity - 1u);
				}
				links[row_idx] = bucket_heads[bucket];
				bucket_heads[bucket] = row_idx;
			}
		}
	}
	else
	{
		global.payload->hash_table_capacity = 0;
		global.payload->hash_table_dp = InvalidDsaPointer;
		global.payload->hash_buckets_dp = InvalidDsaPointer;
		global.payload->hash_links_dp = InvalidDsaPointer;
		global.payload->hash_salts_dp = InvalidDsaPointer;
	}
	if (global.build_keys != nullptr)
		TupleDataCollectionResetScan(global.build_keys);
	if (global.build_rows != nullptr)
		TupleDataCollectionResetScan(global.build_rows);
	if (global.build_keys != nullptr)
		global.build_keys->finalized = true;
	if (global.build_rows != nullptr)
		global.build_rows->finalized = true;
	FinalizeAllRuntimeFilters(global);
	global.payload->finalized = true;
	global.finalized = true;
	return SinkFinalizeType::READY;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
