#include "operators/join/hash_join_batch_manager.hpp"
#include "operators/join/hash_join_repartition.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

#include <bit>

namespace pg_yaap::pipeline::hash_join_hybrid {

namespace {

uint64_t
BuildPartitionRows(ExecCtx &ctx, HashJoinSharedPayload *build, uint32_t part)
{
	auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(ctx.dsa, build->local_build_registry_dp));
	uint64_t rows = 0;
	for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
		if (!DsaPointerIsValid(registry[slot].partition_state_dp))
			continue;
		auto *parts = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		rows += parts[part].row_count;
	}
	return rows;
}

bool
CanUsePerfectHashBatch(const ExecHashJoin &join,
                       const HashJoinSharedPayload *build,
                       uint64_t mask,
                       uint64_t plan_rows,
                       int64_t &out_min,
                       uint32_t &out_range)
{
	if (build == nullptr || !IsHashJoinSegmentedBuild(build) ||
	    build->build_key_range_tracked == 0 ||
	    build->build_non_null_key_rows == 0 || plan_rows == 0 ||
	    build->build_non_null_key_rows > plan_rows || join.null_keys_match())
		return false;
	if (pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&build->build_has_null_key)) == 0 &&
	    build->build_non_null_key_rows != plan_rows)
		return false;
	const uint64_t all_mask = build->build_partition_count == 64
		? UINT64_MAX
		: (UINT64_C(1) << build->build_partition_count) - 1u;
	if (mask != all_mask)
		return false;
	const auto *lkey = join.left_key_layout();
	const auto *rkey = join.right_key_layout();
	if (lkey == nullptr || rkey == nullptr ||
	    lkey->column_count != 1 || rkey->column_count != 1 ||
	    lkey->columns[0].kind != rkey->columns[0].kind ||
	    lkey->columns[0].width != rkey->columns[0].width ||
	    (rkey->columns[0].kind != TdcColumnKind::INT32 &&
	     rkey->columns[0].kind != TdcColumnKind::INT64))
		return false;
	switch (join.join_mode()) {
		case HashJoinMatchMode::INNER:
		case HashJoinMatchMode::SEMI:
		case HashJoinMatchMode::LEFT:
		case HashJoinMatchMode::RIGHT:
		case HashJoinMatchMode::BUILD_SEMI:
		case HashJoinMatchMode::BUILD_ANTI:
			break;
		default:
			return false;
	}
	if (build->build_key_max < build->build_key_min)
		return false;
	const uint64_t diff = static_cast<uint64_t>(build->build_key_max) -
	                      static_cast<uint64_t>(build->build_key_min);
	static constexpr uint64_t kMaxPerfectSpan = 4u * 1024u * 1024u;
	if (diff >= kMaxPerfectSpan)
		return false;
	const uint64_t span = diff + 1u;
	if (span > std::max<uint64_t>(262144ULL, plan_rows * 4ULL))
		return false;
	out_min = build->build_key_min;
	out_range = static_cast<uint32_t>(span);
	return true;
}

}  // namespace

void
AcquireHybridSegment(ExecCtx &ctx,
                     ExecHashJoin &join,
                     dsa_pointer arena,
                     buffer::YaapSharedSegmentDesc *segment,
                     buffer::YaapSpillStore &spill,
                     buffer::YaapSharedSegmentReadLease *lease,
                     dsa_pointer extra_evict_arena)
{
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
	for (uint32_t attempt = 0; attempt < 100000; ++attempt) {
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		if (PipelineCancelRequested(ctx))
			YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: paired probe canceled");
		if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, arena, handle, lease))
			return;
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED)) {
			const bool loaded = yaap::postgres::InvokePgKernelCall([&]() {
				return buffer::YaapSharedSegmentReload(
					ctx.dsa, Budget(ctx), handle, arena, &spill, segment->spill_extent, lease);
			});
			if (loaded)
				return;
			if (join.EvictUnusedBuildSegment(ctx, handle))
				continue;
			if (ctx.control != nullptr) {
				auto *budget = Budget(ctx);
				if (DsaPointerIsValid(arena) &&
				    arena != ctx.control->large_shared_segment_arena_root &&
				    arena != ctx.control->shared_segment_arena_root &&
				    yaap::postgres::InvokePgKernelCall([&]() {
					    return buffer::YaapSharedSegmentArenaEvictPublished(
						    ctx.dsa, budget, arena, &ctx.control->spill_fileset, ctx.mcxt, 1u, handle);
				    }) > 0)
					continue;
				if (DsaPointerIsValid(extra_evict_arena) &&
				    extra_evict_arena != arena &&
				    extra_evict_arena != ctx.control->large_shared_segment_arena_root &&
				    extra_evict_arena != ctx.control->shared_segment_arena_root &&
				    yaap::postgres::InvokePgKernelCall([&]() {
					    return buffer::YaapSharedSegmentArenaEvictPublished(
						    ctx.dsa, budget, extra_evict_arena, &ctx.control->spill_fileset, ctx.mcxt, 1u, handle);
				    }) > 0)
					continue;
			}
		}
		ctx.PollLeaderWork();
		pg_usleep(100L);
	}
	YAAP_ERROR("pg_yaap: paired hash join could not acquire segment %u", segment->segment_id);
}

void
RetireHybridSegment(ExecCtx &ctx, dsa_pointer arena, const buffer::YaapSegmentHandle &handle)
{
	for (uint32_t attempt = 0; attempt < 100000; ++attempt) {
		yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
		const bool retired = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSharedSegmentRetire(ctx.dsa, Budget(ctx), arena, handle, true);
		});
		if (retired)
			return;
		if (PipelineCancelRequested(ctx))
			YAAP_ERROR_CODE(ERRCODE_QUERY_CANCELED, "pg_yaap: probe retirement canceled");
		ctx.PollLeaderWork();
		pg_usleep(100L);
	}
	YAAP_ERROR("pg_yaap: probe partition retirement failed");
}

void
SpillHybridSegment(ExecCtx &ctx,
                   dsa_pointer arena,
                   buffer::YaapSharedSegmentDesc *segment,
                   buffer::YaapSpillStore &spill)
{
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
	buffer::YaapSpillExtent extent{};
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		return;
	const bool spilled = yaap::postgres::InvokePgKernelCall([&]() {
		return buffer::YaapSharedSegmentSpill(ctx.dsa, Budget(ctx), handle, arena, &spill, &extent);
	});
	if (!spilled) {
		const uint32_t state = pg_atomic_read_u32(&segment->state);
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
		    state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) ||
		    state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED))
			return;
		YAAP_ERROR("pg_yaap: probe partition spill failed");
	}
}

uint64_t
AdmissionBudget(ExecCtx &ctx, ProbePayload *p, bool hard_mode)
{
	auto *budget = Budget(ctx);
	uint64_t evictable = 0;
	auto add_evictable = [&](dsa_pointer arena_dp) {
		if (!DsaPointerIsValid(arena_dp))
			return;
		auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
		if (arena == nullptr)
			return;
		for (dsa_pointer dp = arena->first_segment_dp; DsaPointerIsValid(dp);) {
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
			if (pg_atomic_read_u32(&segment->state) ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) &&
				pg_atomic_read_u32(&segment->readers) == 0 &&
				DsaPointerIsValid(segment->payload_dp))
				evictable += segment->capacity;
			dp = segment->next_dp;
		}
	};
	if (ctx.control != nullptr) {
		add_evictable(ctx.control->large_shared_segment_arena_root);
		add_evictable(ctx.control->shared_segment_arena_root);
	}
	if (p != nullptr && DsaPointerIsValid(p->arena_dp))
		add_evictable(p->arena_dp);
	const uint64_t eff_hard = buffer::YaapBufferEffectiveHardLimit(budget);
	const uint64_t resident = buffer::YaapBufferResidentBytes(budget);
	const uint64_t fixed = resident > evictable ? resident - evictable : 0;
	const uint64_t reserve = hard_mode
		? std::min<uint64_t>(eff_hard / 16u, 8u * 1024u * 1024u)
		: eff_hard / 4u;
	const uint64_t available = eff_hard > fixed ? eff_hard - fixed : 0;
	const uint64_t cap = hard_mode ? eff_hard : std::min(p->budget, eff_hard);
	return std::min(cap, available > reserve ? available - reserve : 0);
}

BatchPlan
DescribeBatch(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, uint64_t mask)
{
	BatchPlan plan;
	for (uint32_t part = 0; part < build->build_partition_count; ++part) {
		plan.offsets[part] = static_cast<uint32_t>(plan.rows);
		if (((mask >> part) & 1u) == 0)
			continue;
		const uint64_t rows = BuildPartitionRows(ctx, build, part);
		plan.rows += rows;
		if (plan.rows > UINT32_MAX / 2u) {
			plan.directory_bytes = UINT64_MAX;
			return plan;
		}
		uint64_t buckets = 16; /* Ranges are cache-line sized, including empty partitions. */
		while (buckets < rows * 2u)
			buckets <<= 1;
		if (buckets > UINT32_MAX - plan.capacity) {
			plan.directory_bytes = UINT64_MAX;
			return plan;
		}
		plan.bucket_offsets[part] = plan.capacity;
		plan.bucket_masks[part] = static_cast<uint32_t>(buckets - 1u);
		plan.capacity += static_cast<uint32_t>(buckets);
		ForEachBuildPartitionSegment(ctx, join, build, part, false,
			[&](buffer::YaapSharedSegmentDesc *segment) {
				++plan.segments;
				plan.segment_bytes += segment->capacity;
				plan.map_count = std::max(plan.map_count, segment->segment_id + 1);
			});
	}
	int64_t pmin = 0;
	uint32_t prange = 0;
	if (CanUsePerfectHashBatch(join, build, mask, plan.rows, pmin, prange)) {
		plan.perfect_hash = true;
		plan.perfect_min_key = pmin;
		plan.perfect_range = prange;
		plan.capacity = prange;
	}
	plan.capacity = std::max(1u, plan.capacity);
	const uint64_t entries = std::max<uint64_t>(1, plan.rows);
	if (HashJoinTracksBuildMatches(join.join_mode()))
		plan.matched_word_count = static_cast<uint32_t>((entries + 31u) / 32u);
	const uint64_t hash_table_bytes = static_cast<uint64_t>(plan.capacity) * sizeof(pg_atomic_uint32);
	const uint64_t hash_links_bytes = entries * sizeof(uint32_t);
	const uint64_t hash_salts_bytes = plan.perfect_hash ? 0u : entries * sizeof(uint16_t);
	const uint64_t row_refs_bytes = entries * sizeof(HashJoinBatchRowRef);
	const uint64_t ref_array_count = (build->build_rows_use_keys || plan.perfect_hash) ? 1u : 2u;
	const uint64_t matched_bytes = static_cast<uint64_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32);
	const uint64_t segments_bytes = static_cast<uint64_t>(plan.segments) * sizeof(HashJoinBatchSegment);
	const uint64_t map_bytes = static_cast<uint64_t>(plan.map_count) * sizeof(uint32_t);
	if (hash_table_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		hash_links_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		hash_salts_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		row_refs_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		matched_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		segments_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
		map_bytes > kYaapMaxSafeDsaSingleAllocBytes) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	plan.directory_bytes =
		YaapDsaSafeAllocBytes(sizeof(HashJoinBatch)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_table_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_links_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(hash_salts_bytes)) +
		ref_array_count * YaapDsaSafeAllocBytes(static_cast<size_t>(row_refs_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(matched_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(segments_bytes)) +
		YaapDsaSafeAllocBytes(static_cast<size_t>(map_bytes));
	return plan;
}

uint64_t
ChooseBatch(ExecCtx &ctx,
            ExecHashJoin &join,
            HashJoinSharedPayload *build,
            uint64_t candidates,
            uint64_t limit)
{
	uint64_t mask = 0;
	for (uint32_t part = 0; part < build->build_partition_count; ++part) {
		if (((candidates >> part) & 1u) == 0)
			continue;
		const uint64_t candidate = mask | (UINT64_C(1) << part);
		if (BatchFootprint(DescribeBatch(ctx, join, build, candidate)) <= limit)
			mask = candidate;
	}
	return mask;
}

void
ChargeBatchDirectory(ExecCtx &ctx, ExecHashJoin &join, uint64_t bytes)
{
	(void) join;
	yaap::postgres::InvokePgKernelCall([&]() {
		RuntimeAcquireExternalBytes(ctx, bytes, "batch hash directory");
	});
}

dsa_pointer
CreateBatch(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, uint64_t mask)
{
	if (mask == 0)
		return InvalidDsaPointer;
	const auto plan = DescribeBatch(ctx, join, build, mask);
	if (plan.directory_bytes == UINT64_MAX)
		YAAP_ERROR("pg_yaap: batch hash table exceeds row-index range");
	ChargeBatchDirectory(ctx, join, plan.directory_bytes);
	dsa_pointer dp = InvalidDsaPointer;
	try {
		dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(HashJoinBatch));
		});
	} catch (...) {
		buffer::YaapBufferReleaseExternalBytes(Budget(ctx), plan.directory_bytes);
		throw;
	}
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	batch->partition_mask = mask;
	batch->charged_bytes = plan.directory_bytes;
	batch->row_count = static_cast<uint32_t>(plan.rows);
	batch->hash_capacity = plan.capacity;
	batch->segment_count = plan.segments;
	batch->segment_map_count = plan.map_count;
	batch->perfect_hash_enabled = plan.perfect_hash ? 1 : 0;
	batch->perfect_min_key = plan.perfect_min_key;
	batch->perfect_range = plan.perfect_range;
	pg_atomic_init_u32(&batch->perfect_has_duplicates, 0);
	try {
		auto alloc_dsa = [&](size_t sz) -> dsa_pointer {
			return yaap::postgres::InvokePgKernelCall([&]() {
				return YaapDsaAllocate(ctx.dsa, sz);
			});
		};
		if (plan.matched_word_count > 0)
			batch->matched_bitmap_dp = alloc_dsa(
				static_cast<size_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32));
		std::memcpy(batch->partition_offsets, plan.offsets, sizeof(plan.offsets));
		std::memcpy(batch->bucket_offsets, plan.bucket_offsets, sizeof(plan.bucket_offsets));
		std::memcpy(batch->bucket_masks, plan.bucket_masks, sizeof(plan.bucket_masks));
		pg_atomic_init_u32(&batch->next_pin, 0);
		pg_atomic_init_u32(&batch->next_partition, 0);
		pg_atomic_init_u32(&batch->unmatched_cursor, 0);
		pg_atomic_init_u32(&batch->matched_build_rows, 0);
		if (plan.matched_word_count > 0) {
			auto *matched_words = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa,
				batch->matched_bitmap_dp));
			for (uint32_t i = 0; i < plan.matched_word_count; ++i)
				pg_atomic_init_u32(&matched_words[i], 0);
		}
		const size_t entries = std::max<uint32_t>(1, batch->row_count);
		batch->hash_table_dp = alloc_dsa(static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
		batch->hash_links_dp = alloc_dsa(entries * sizeof(uint32_t));
		batch->hash_salts_dp = plan.perfect_hash
			? InvalidDsaPointer
			: alloc_dsa(entries * sizeof(uint16_t));
		if (build->build_rows_use_keys) {
			batch->key_refs_dp = alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
			batch->row_refs_dp = batch->key_refs_dp;
		} else if (plan.perfect_hash) {
			batch->key_refs_dp = InvalidDsaPointer;
			batch->row_refs_dp = alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
		} else {
			batch->key_refs_dp = alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
			batch->row_refs_dp = alloc_dsa(entries * sizeof(HashJoinBatchRowRef));
		}
		if (plan.segments)
			batch->segments_dp = alloc_dsa(static_cast<size_t>(plan.segments) * sizeof(HashJoinBatchSegment));
		if (plan.map_count)
			batch->segment_map_dp = alloc_dsa(static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
		auto *heads = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->hash_table_dp));
		for (uint32_t i = 0; i < plan.capacity; ++i)
			pg_atomic_init_u32(&heads[i], UINT32_MAX);
		auto *segments = plan.segments
			? static_cast<HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp))
			: nullptr;
		auto *map = plan.map_count
			? static_cast<uint32_t *>(dsa_get_address(ctx.dsa, batch->segment_map_dp))
			: nullptr;
		if (map)
			std::memset(map, 0xFF, static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
		uint32_t index = 0;
		for (uint32_t part = 0; part < build->build_partition_count; ++part) {
			if (((mask >> part) & 1u) == 0)
				continue;
			ForEachBuildPartitionSegment(ctx, join, build, part, false,
				[&](buffer::YaapSharedSegmentDesc *segment) {
					if (index >= plan.segments || segment->segment_id >= plan.map_count ||
						map[segment->segment_id] != UINT32_MAX)
						YAAP_ERROR("pg_yaap: invalid or duplicate batch segment");
					segments[index] = HashJoinBatchSegment{
						segment->self_dp,
						InvalidDsaPointer,
						segment->arena_id,
						segment->segment_id,
						segment->generation,
						segment->capacity
					};
					map[segment->segment_id] = index++;
				});
		}
		if (index != plan.segments)
			YAAP_ERROR("pg_yaap: batch segment count changed");
		ValidateHashJoinBatch(batch);
	} catch (...) {
		DestroyBatch(ctx, build->segment_arena_dp, dp);
		throw;
	}
	return dp;
}

void
DestroyBatch(ExecCtx &ctx, dsa_pointer build_arena_dp, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp))
		return;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	if (batch->charged_bytes != 0) {
		if (DsaPointerIsValid(batch->segments_dp) && DsaPointerIsValid(build_arena_dp)) {
			auto *segments = static_cast<HashJoinBatchSegment *>(
				dsa_get_address(ctx.dsa, batch->segments_dp));
			for (uint32_t i = 0; i < batch->segment_count; ++i) {
				if (!DsaPointerIsValid(segments[i].payload_dp))
					continue;
				buffer::YaapSharedSegmentReadLease lease;
				lease.handle = buffer::YaapSegmentHandle{
					segments[i].arena_id, segments[i].segment_id, segments[i].generation};
				lease.data = dsa_get_address(ctx.dsa, segments[i].payload_dp);
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build_arena_dp, &lease);
				segments[i].payload_dp = InvalidDsaPointer;
			}
		}
		if (batch->row_refs_dp == batch->key_refs_dp)
			batch->row_refs_dp = InvalidDsaPointer;
		dsa_pointer *arrays[] = {
			&batch->matched_bitmap_dp,
			&batch->segments_dp,
			&batch->segment_map_dp,
			&batch->hash_table_dp,
			&batch->hash_links_dp,
			&batch->hash_salts_dp,
			&batch->key_refs_dp,
			&batch->row_refs_dp
		};
		for (auto *array : arrays) {
			if (DsaPointerIsValid(*array)) {
				const dsa_pointer to_free = *array;
				yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, to_free); });
			}
			*array = InvalidDsaPointer;
		}
		buffer::YaapBufferReleaseExternalBytes(Budget(ctx), batch->charged_bytes);
		batch->charged_bytes = 0;
	}
	yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, dp); });
}

dsa_pointer
CreateDeferredBatch(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p)
{
	auto *build = BuildPayload(ctx, join);
	auto hard_admission_budget = [&]() -> uint64_t {
		return AdmissionBudget(ctx, p, /*hard_mode=*/true);
	};
	auto evict_all_unused = [&]() {
		while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
		if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
			auto *budget = Budget(ctx);
			while (yaap::postgres::InvokePgKernelCall([&]() {
				return buffer::YaapSharedSegmentArenaEvictPublished(
					ctx.dsa, budget, p->arena_dp,
					&ctx.control->spill_fileset, ctx.mcxt, 1u);
			}) > 0) {}
		}
	};
	for (;;) {
		if (IsSkewWindowActive(p)) {
			if (p->skew_chunk_idx < p->skew_chunk_count)
				return CreateSkewChunkBatch(ctx, join, build, p);
			ReleaseActiveSkewWindow(ctx, build, p, false);
		}
		/* First drain any recursively repartitioned sub-partitions (DFS order). */
		if (p->sub_stack_size > 0) {
			SubPartitionItem item = p->sub_stack[--p->sub_stack_size];
			const uint64_t footprint = BatchFootprint(
				DescribeSubPartitionBatch(ctx, join, build, item));
			if (footprint > hard_admission_budget())
				evict_all_unused();
			const uint64_t hard_avail = hard_admission_budget();
			if (footprint <= hard_avail)
				return CreateSubPartitionBatch(ctx, join, build, p, item);
			if (item.unbreakable_skew != 0 ||
				item.depth >= kMaxRepartitionDepth ||
				p->sub_stack_size + kRepartitionFanout > kMaxSubPartitionStack) {
				StartSkewedSubPartitionChunks(ctx, join, build, p, item, hard_avail);
				continue;
			}
			RepartitionAndPushSubItems(ctx, join, build, p,
				item.root_part, item.depth + 1u, false, &item);
			continue;
		}
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		const uint64_t candidates = all & ~p->completed_mask;
		if (candidates == 0)
			return InvalidDsaPointer;
		uint64_t mask = ChooseBatch(ctx, join, build, candidates, AdmissionBudget(ctx, p));
		if (mask == 0) {
			evict_all_unused();
			const uint64_t hard_available = hard_admission_budget();
			uint32_t first_candidate = UINT32_MAX;
			for (uint32_t part = 0; part < p->partitions; ++part) {
				if (((candidates >> part) & 1u) == 0)
					continue;
				if (first_candidate == UINT32_MAX)
					first_candidate = part;
				if (BatchFootprint(DescribeBatch(ctx, join, build, UINT64_C(1) << part)) <= hard_available) {
					mask = UINT64_C(1) << part;
					break;
				}
			}
			if (mask == 0) {
				/* No remaining partition fits in memory: recursively repartition
				 * the first oversized partition into kRepartitionFanout sub-partitions. */
				p->completed_mask |= (UINT64_C(1) << first_candidate);
				RepartitionAndPushSubItems(ctx, join, build, p, first_candidate, 1u, true, nullptr);
				continue;
			}
		}
		auto *pairs = Pairs(ctx, p);
		for (uint32_t part = 0; part < p->partitions; ++part)
			if ((mask >> part) & 1u)
				pairs[part].state = 0;
		return CreateBatch(ctx, join, build, mask);
	}
}

void
PinBatchSegments(ExecCtx &ctx,
                 ExecHashJoin &join,
                 ProbePayload *p,
                 dsa_pointer build_arena_dp,
                 dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp) || !HybridLive(ctx, p))
		return;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	if (batch->segment_count == 0)
		return;
	auto *segments = static_cast<HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp));
	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset);
	while (HybridLive(ctx, p)) {
		const uint32_t idx = pg_atomic_fetch_add_u32(&batch->next_pin, 1);
		if (idx >= batch->segment_count)
			break;
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, segments[idx].descriptor_dp));
		buffer::YaapSharedSegmentReadLease lease;
		AcquireHybridSegment(ctx, join, build_arena_dp, segment, spill, &lease, p->arena_dp);
		if (segment->generation != segments[idx].generation ||
			!DsaPointerIsValid(segment->payload_dp) ||
			pg_atomic_read_u32(&segment->readers) == 0) {
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build_arena_dp, &lease);
			YAAP_ERROR("pg_yaap: batch segment is not pinned before build");
		}
		/* Batch owns this single read pin until DestroyBatch releases it. */
		segments[idx].payload_dp = segment->payload_dp;
		pg_write_barrier();
	}
}

void
BuildBatchPartitions(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p, dsa_pointer dp)
{
	if (!DsaPointerIsValid(dp) || !HybridLive(ctx, p))
		return;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	while (HybridLive(ctx, p)) {
		const uint32_t part = pg_atomic_fetch_add_u32(&batch->next_partition, 1);
		if (part >= p->partitions)
			break;
		if (((batch->partition_mask >> part) & 1u) == 0)
			continue;
		join.BuildBatchPartition(ctx, dp, part);
	}
}

void
ConsumeProbePayload(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p)
{
	if (p == nullptr || p->consumed)
		return;
	if (p->hybrid && !PipelineCancelRequested(ctx) &&
		pg_atomic_read_u32(&p->abandoned) == 0 &&
		(p->stage_phase != HybridStagePhase::COMPLETE || p->active_pairs != 0))
		YAAP_ERROR("pg_yaap: hybrid hash join cleanup before complete drain");

	auto *b = BuildPayload(ctx, join);
	const dsa_pointer build_arena_dp = b != nullptr ? b->segment_arena_dp : InvalidDsaPointer;
	if (DsaPointerIsValid(p->initial_batch_dp)) {
		if (p->current_batch_dp == p->initial_batch_dp)
			p->current_batch_dp = InvalidDsaPointer;
		DestroyBatch(ctx, build_arena_dp, p->initial_batch_dp);
		p->initial_batch_dp = InvalidDsaPointer;
	}
	if (DsaPointerIsValid(p->current_batch_dp)) {
		auto *cur_batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->current_batch_dp));
		if (cur_batch != nullptr && cur_batch->charged_bytes != 0 && IsSubPartitionBatch(cur_batch)) {
			const dsa_pointer sk = cur_batch->sub_build_key_first_dp;
			const dsa_pointer sr = cur_batch->sub_build_row_first_dp;
			DestroyBatch(ctx, build_arena_dp, p->current_batch_dp);
			if (b != nullptr)
				RetireSubPartitionBuild(ctx, b, sk, sr);
		} else {
			DestroyBatch(ctx, build_arena_dp, p->current_batch_dp);
		}
		p->current_batch_dp = InvalidDsaPointer;
	}
	if (IsSkewWindowActive(p))
		ReleaseActiveSkewWindow(ctx, b, p, true);
	if (b != nullptr) {
		while (p->sub_stack_size > 0) {
			const auto &item = p->sub_stack[--p->sub_stack_size];
			RetireSubPartitionBuild(ctx, b, item.build_key_first_dp, item.build_row_first_dp);
			if (DsaPointerIsValid(item.probe_first_dp))
				RetireSegmentChain(ctx, p->arena_dp, item.probe_first_dp);
		}
	}
	if (DsaPointerIsValid(p->chains_dp) && DsaPointerIsValid(p->arena_dp)) {
		auto *chains = Chains(ctx, p);
		for (uint32_t i = 0; i < p->slots * p->partitions; ++i) {
			for (dsa_pointer dp = chains[i].first; DsaPointerIsValid(dp);) {
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
				const dsa_pointer next = segment->chain_next_dp;
				const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
				RetireHybridSegment(ctx, p->arena_dp, handle);
				dp = next;
			}
			chains[i].first = InvalidDsaPointer;
		}
	}
	if (p->initial_bytes != 0) {
		pg_atomic_fetch_sub_u64(&ctx.control->hybrid_resident_bytes, p->initial_bytes);
		p->initial_bytes = 0;
	}
	p->consumed = true;
	if (DsaPointerIsValid(p->arena_dp)) {
		const dsa_pointer adp = p->arena_dp;
		yaap::postgres::InvokePgKernelCall([&]() {
			buffer::YaapSharedSegmentArenaDestroy(ctx.dsa, Budget(ctx), adp);
		});
		p->arena_dp = InvalidDsaPointer;
	}
}

void
ExecuteBuildPrepInitInWorker(ExecCtx &ctx, ExecHashJoin &join)
{
	if (PayloadFromJoin(ctx, join) != nullptr)
		return;
	auto *build = BuildPayload(ctx, join);
	if (build == nullptr || !build->finalized)
		YAAP_ERROR("pg_yaap: hybrid build prep ran before build finalize completed");
	if (!IsHashJoinSegmentedBuild(build) || build->build_partition_count <= 1)
		YAAP_ERROR("pg_yaap: hybrid hash join requires a radix-segmented equality-key build");

	const dsa_pointer dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(ProbePayload));
	});
	auto *p = static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp));
	SpinLockInit(&p->mutex);
	p->slots = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx));
	p->partitions = build->build_partition_count;
	if (p->partitions > 64)
		YAAP_ERROR("pg_yaap: invalid hybrid hash join partition count %u", p->partitions);

	const uint64_t tail_page_budget = Budget(ctx)->hard_limit /
		(static_cast<uint64_t>(p->slots) * p->partitions * 8u);
	uint32_t page_bytes = p->partitions <= 8 ? (256u * 1024u) : (1024u * 1024u);
	while (page_bytes > 16u * 1024u && page_bytes > tail_page_budget)
		page_bytes /= 2;
	const uint32_t arena_id = pg_atomic_fetch_add_u32(&ctx.control->next_partition_probe_arena_id, 1);
	if (arena_id < 3)
		YAAP_ERROR("pg_yaap: probe arena identifier overflow");
	p->arena_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return buffer::YaapSharedSegmentArenaCreate(ctx.dsa, Budget(ctx), arena_id, page_bytes);
	});
	p->chains_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(ProbeChain) * p->slots * p->partitions);
	});
	p->pairs_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(ProbePair) * p->partitions);
	});
	const TupleDataLayout *input_layout = join.left_payload_layout();
	p->layout_dp = CloneTupleDataLayoutInDsa(input_layout, ctx.dsa);
	const auto *layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, p->layout_dp));
	if (layout->column_count > 0 && layout->validity_width == 0)
		YAAP_ERROR("pg_yaap: hybrid hash join probe layout missing validity bitmap");
	p->budget = Budget(ctx)->soft_limit;
	p->hybrid = true;
	p->participants = p->slots;
	pg_atomic_init_u32(&p->abandoned, 0);

	/* Account for all hybrid operators sharing this query, including any
	 * upstream/downstream resident directories not yet retired. */
	const uint64_t reserved = pg_atomic_read_u64(&ctx.control->hybrid_resident_bytes);
	const uint64_t available = AdmissionBudget(ctx, p);
	const uint64_t limit = available > reserved ? available - reserved : 0;
	const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
	p->initial_mask = ChooseBatch(ctx, join, build, all, limit);
	p->initial_bytes = p->initial_mask
		? BatchFootprint(DescribeBatch(ctx, join, build, p->initial_mask))
		: 0;
	p->initial_batch_dp = CreateBatch(ctx, join, build, p->initial_mask);
	p->current_batch_dp = InvalidDsaPointer;
	auto *pairs = Pairs(ctx, p);
	for (uint32_t part = 0; part < p->partitions; ++part) {
		if ((p->initial_mask >> part) & 1u)
			pairs[part].state = 2;
	}
	if (p->initial_bytes != 0)
		pg_atomic_fetch_add_u64(&ctx.control->hybrid_resident_bytes, p->initial_bytes);
	p->stage_phase = DsaPointerIsValid(p->initial_batch_dp)
		? HybridStagePhase::BUILD_PREP_ALLOCATED
		: HybridStagePhase::STREAMING;

	StoreProbePayloadDp(join.secondary_channel(), dp);
}

void
PrepareNextDeferredBatchInWorker(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p)
{
	auto *build = BuildPayload(ctx, join);
	if (p == nullptr || build == nullptr || !HybridLive(ctx, p))
		return;

	if (DsaPointerIsValid(p->initial_batch_dp)) {
		DestroyBatch(ctx, build->segment_arena_dp, p->initial_batch_dp);
		p->initial_batch_dp = InvalidDsaPointer;
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if ((p->initial_mask >> part) & 1u)
				join.ReleaseBuildPartitionAfterProbe(ctx, part);
		}
		p->completed_mask |= p->initial_mask;
		if (p->initial_bytes != 0) {
			pg_atomic_fetch_sub_u64(&ctx.control->hybrid_resident_bytes, p->initial_bytes);
			p->initial_bytes = 0;
		}
	} else if ((p->completed_mask & p->initial_mask) != p->initial_mask) {
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if ((p->initial_mask >> part) & 1u)
				join.ReleaseBuildPartitionAfterProbe(ctx, part);
		}
		p->completed_mask |= p->initial_mask;
	}

	if (DsaPointerIsValid(p->current_batch_dp)) {
		auto *prev_batch = static_cast<HashJoinBatch *>(
			dsa_get_address(ctx.dsa, p->current_batch_dp));
		const uint64_t mask = prev_batch->partition_mask;
		const bool is_sub = IsSubPartitionBatch(prev_batch);
		const dsa_pointer sub_key_first = prev_batch->sub_build_key_first_dp;
		const dsa_pointer sub_row_first = prev_batch->sub_build_row_first_dp;
		DestroyBatch(ctx, build->segment_arena_dp, p->current_batch_dp);
		p->current_batch_dp = InvalidDsaPointer;
		if (is_sub) {
			RetireSubPartitionBuild(ctx, build, sub_key_first, sub_row_first);
			if (IsSkewWindowActive(p) && p->skew_chunk_idx >= p->skew_chunk_count)
				ReleaseActiveSkewWindow(ctx, build, p, false);
		} else {
			for (uint32_t part = 0; part < p->partitions; ++part) {
				if ((mask >> part) & 1u)
					join.ReleaseBuildPartitionAfterProbe(ctx, part);
			}
			p->completed_mask |= mask;
		}
	}

	const bool right_outer = HashJoinNeedsUnmatchedBuildRows(join.join_mode());
	if (!right_outer) {
		auto *pairs = Pairs(ctx, p);
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if (((p->completed_mask >> part) & 1u) == 0 && pairs[part].rows == 0) {
				join.ReleaseBuildPartitionAfterProbe(ctx, part);
				p->completed_mask |= (UINT64_C(1) << part);
			}
		}
	}

	p->current_batch_dp = CreateDeferredBatch(ctx, join, p);
	p->stage_phase = DsaPointerIsValid(p->current_batch_dp)
		? HybridStagePhase::BATCH_CREATED
		: HybridStagePhase::COMPLETE;
}

SourceWavePlan
PlanHashJoinSourceNextWave(ExecCtx &ctx,
                           const ExecOperator &source_op,
                           ExecHashJoin &join,
                           uint32_t max_prep_workers,
                           uint32_t max_emit_workers,
                           bool sink_saturated)
{
	auto *p = PayloadFromOp(ctx, source_op);
	auto *build = BuildPayload(ctx, join);
	if (p == nullptr || !p->hybrid || build == nullptr ||
	    p->stage_phase == HybridStagePhase::COMPLETE)
		return {};
	if (sink_saturated || !HybridLive(ctx, p)) {
		pg_atomic_write_u32(&p->abandoned, 1);
		p->stage_phase = HybridStagePhase::COMPLETE;
		return {};
	}

	max_prep_workers = std::max<uint32_t>(1u, max_prep_workers);
	max_emit_workers = std::max<uint32_t>(1u, max_emit_workers);

	/* All upstream probe pipelines in this MetaPipeline have completed
	 * FinalExecute before this child source pipeline activates. Aggregate the
	 * deferred probe partition counts once in O(slots * partitions). */
	if (!p->finalized) {
		auto *pairs = Pairs(ctx, p);
		auto *chains = Chains(ctx, p);
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if ((p->initial_mask >> part) & 1u)
				continue;
			for (uint32_t slot = 0; slot < p->slots; ++slot)
				pairs[part].rows += chains[slot * p->partitions + part].rows;
		}
		p->finalized = true;
	}

	const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;

	if (p->stage_phase == HybridStagePhase::STREAMING) {
		if (HashJoinScansBuildResults(join.join_mode()) && DsaPointerIsValid(p->initial_batch_dp)) {
			auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->initial_batch_dp));
			if (batch->row_count > 0) {
				pg_atomic_write_u32(&batch->unmatched_cursor, 0);
				p->stage_phase = HybridStagePhase::DRAIN_INITIAL_UNMATCHED;
				const uint32_t chunks =
					(batch->row_count + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE;
				const uint32_t n = std::min(max_emit_workers, std::max<uint32_t>(1u, chunks));
				return {n, n, 0, /*is_stream_wave=*/true, false};
			}
		}
		p->stage_phase = HybridStagePhase::DRAIN_INITIAL_UNMATCHED;
	}

	if (p->stage_phase == HybridStagePhase::DRAIN_INITIAL_UNMATCHED) {
		const bool right_outer = HashJoinNeedsUnmatchedBuildRows(join.join_mode());
		bool has_deferred_work = (p->sub_stack_size > 0);
		if (!has_deferred_work && (all & ~p->initial_mask) != 0) {
			if (right_outer) {
				has_deferred_work = true;
			} else {
				const auto *pairs = Pairs(ctx, p);
				for (uint32_t part = 0; part < p->partitions; ++part) {
					if (((p->initial_mask >> part) & 1u) == 0 && pairs[part].rows > 0) {
						has_deferred_work = true;
						break;
					}
				}
			}
		}
		if (!has_deferred_work) {
			p->completed_mask = all;
			p->stage_phase = HybridStagePhase::COMPLETE;
			return {};
		}
		p->stage_phase = HybridStagePhase::PREPARE_NEXT_BATCH;
		return {1u, 1u, kHjWorkPrepareNextBatch, /*is_stream_wave=*/false, false};
	}

	if (!DsaPointerIsValid(p->current_batch_dp)) {
		p->stage_phase = HybridStagePhase::COMPLETE;
		return {};
	}
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->current_batch_dp));

	if (p->stage_phase == HybridStagePhase::BATCH_CREATED) {
		if (batch->segment_count > 0) {
			pg_atomic_write_u32(&batch->next_pin, 0);
			p->stage_phase = HybridStagePhase::BATCH_PIN;
			const uint32_t n = std::min(max_prep_workers, batch->segment_count);
			return {n, n, kHjWorkPinDeferredBatch, /*is_stream_wave=*/false, false};
		}
		p->stage_phase = HybridStagePhase::BATCH_PIN;
	}

	if (p->stage_phase == HybridStagePhase::BATCH_PIN) {
		const uint32_t active_parts =
			static_cast<uint32_t>(std::popcount(batch->partition_mask));
		if (active_parts > 0) {
			pg_atomic_write_u32(&batch->next_partition, 0);
			p->stage_phase = HybridStagePhase::BATCH_BUILD;
			const uint32_t n = std::min(max_prep_workers, active_parts);
			return {n, n, kHjWorkBuildDeferredBatch, /*is_stream_wave=*/false, false};
		}
		p->stage_phase = HybridStagePhase::BATCH_BUILD;
	}

	if (p->stage_phase == HybridStagePhase::BATCH_BUILD) {
		auto *pairs = Pairs(ctx, p);
		auto *chains = Chains(ctx, p);
		uint64_t total_probe_rows = 0;
		uint32_t active_chains = 0;
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if (((batch->partition_mask >> part) & 1u) == 0)
				continue;
			total_probe_rows += pairs[part].rows;
			if (pairs[part].rows > 0) {
				for (uint32_t s = 0; s < p->slots; ++s) {
					if (DsaPointerIsValid(chains[s * p->partitions + part].first))
						++active_chains;
				}
			}
		}
		if (total_probe_rows > 0 && active_chains > 0) {
			p->stage_phase = HybridStagePhase::BATCH_PROBE;
			const uint32_t n = std::min(max_emit_workers, active_chains);
			return {n, n, 0, /*is_stream_wave=*/true, false};
		}
		for (uint32_t part = 0; part < p->partitions; ++part) {
			if ((batch->partition_mask >> part) & 1u)
				pairs[part].state = 2;
		}
		p->stage_phase = HybridStagePhase::BATCH_PROBE;
	}

	if (p->stage_phase == HybridStagePhase::BATCH_PROBE) {
		if (HashJoinScansBuildResults(join.join_mode()) && batch->row_count > 0) {
			pg_atomic_write_u32(&batch->unmatched_cursor, 0);
			p->stage_phase = HybridStagePhase::BATCH_UNMATCHED;
			const uint32_t chunks =
				(batch->row_count + PIPELINE_DEFAULT_CHUNK_SIZE - 1u) / PIPELINE_DEFAULT_CHUNK_SIZE;
			const uint32_t n = std::min(max_emit_workers, std::max<uint32_t>(1u, chunks));
			return {n, n, 0, /*is_stream_wave=*/true, false};
		}
		p->stage_phase = HybridStagePhase::BATCH_UNMATCHED;
	}

	if (p->stage_phase == HybridStagePhase::BATCH_UNMATCHED) {
		const uint64_t done_if_top = IsSubPartitionBatch(batch)
			? p->completed_mask
			: (p->completed_mask | batch->partition_mask);
		const bool more_skew_chunks = (IsSkewWindowActive(p) && p->skew_chunk_idx < p->skew_chunk_count);
		if (!more_skew_chunks && p->sub_stack_size == 0 && (all & ~done_if_top) == 0) {
			p->completed_mask = all;
			p->stage_phase = HybridStagePhase::COMPLETE;
			return {};
		}
		p->stage_phase = HybridStagePhase::PREPARE_NEXT_BATCH;
		return {1u, 1u, kHjWorkPrepareNextBatch, /*is_stream_wave=*/false, false};
	}

	return {};
}

void
ExecuteHashJoinSourceWorkTask(ExecCtx &ctx,
                              const ExecOperator &source_op,
                              ExecHashJoin &join,
                              uint8_t op_work_kind)
{
	auto *p = PayloadFromOp(ctx, source_op);
	auto *build = BuildPayload(ctx, join);
	if (p == nullptr || build == nullptr || !HybridLive(ctx, p))
		return;

	switch (op_work_kind) {
		case kHjWorkPrepareNextBatch:
			PrepareNextDeferredBatchInWorker(ctx, join, p);
			break;
		case kHjWorkPinDeferredBatch:
			PinBatchSegments(ctx, join, p, build->segment_arena_dp, p->current_batch_dp);
			break;
		case kHjWorkBuildDeferredBatch:
			BuildBatchPartitions(ctx, join, p, p->current_batch_dp);
			break;
		default:
			break;
	}
}

}  // namespace pg_yaap::pipeline::hash_join_hybrid

namespace pg_yaap::pipeline {

using namespace hash_join_hybrid;

OperatorWorkBatchPlan
PlanHashJoinBuildPrepWork(ExecCtx &ctx, ExecHashJoin &join, uint32_t max_workers)
{
	if (!join.has_partition_probe() || join.secondary_channel() == nullptr)
		return {};
	max_workers = std::max<uint32_t>(1u, max_workers);

	ProbePayload *p = PayloadFromJoin(ctx, join);
	if (p == nullptr)
		return {1u, 1u, kHjWorkBuildPrepInit, false};
	if (!HybridLive(ctx, p)) {
		p->stage_phase = HybridStagePhase::STREAMING;
		return {};
	}
	if (!DsaPointerIsValid(p->initial_batch_dp)) {
		p->stage_phase = HybridStagePhase::STREAMING;
		return {};
	}

	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->initial_batch_dp));
	if (p->stage_phase == HybridStagePhase::BUILD_PREP_ALLOCATED) {
		if (batch->segment_count > 0) {
			pg_atomic_write_u32(&batch->next_pin, 0);
			p->stage_phase = HybridStagePhase::PRE_PIN;
			const uint32_t n = std::min(max_workers, batch->segment_count);
			return {n, n, kHjWorkPinInitial, false};
		}
		p->stage_phase = HybridStagePhase::PRE_PIN;
	}
	if (p->stage_phase == HybridStagePhase::PRE_PIN) {
		const uint32_t active_parts =
			static_cast<uint32_t>(std::popcount(batch->partition_mask));
		if (active_parts > 0) {
			pg_atomic_write_u32(&batch->next_partition, 0);
			p->stage_phase = HybridStagePhase::PRE_BUILD;
			const uint32_t n = std::min(max_workers, active_parts);
			return {n, n, kHjWorkBuildInitial, false};
		}
		p->stage_phase = HybridStagePhase::PRE_BUILD;
	}
	p->stage_phase = HybridStagePhase::STREAMING;
	return {};
}

void
ExecuteHashJoinBuildPrepWorkTask(ExecCtx &ctx,
                                 ExecHashJoin &join,
                                 uint8_t op_work_kind,
                                 uint16_t generation,
                                 uint32_t task_index,
                                 uint32_t partition_id)
{
	(void) generation;
	(void) task_index;
	(void) partition_id;
	if (op_work_kind == kHjWorkBuildPrepInit) {
		ExecuteBuildPrepInitInWorker(ctx, join);
		return;
	}
	ProbePayload *p = PayloadFromJoin(ctx, join);
	auto *build = BuildPayload(ctx, join);
	if (p == nullptr || build == nullptr || !HybridLive(ctx, p))
		return;
	if (op_work_kind == kHjWorkPinInitial)
		PinBatchSegments(ctx, join, p, build->segment_arena_dp, p->initial_batch_dp);
	else if (op_work_kind == kHjWorkBuildInitial)
		BuildBatchPartitions(ctx, join, p, p->initial_batch_dp);
}

void
ReleaseHashJoinProbePayloadAtQueryEnd(ExecCtx &ctx, ExecHashJoin &join)
{
	if (ctx.dsa == nullptr || join.secondary_channel() == nullptr)
		return;
	const dsa_pointer dp = LoadProbePayloadDp(join.secondary_channel());
	if (!DsaPointerIsValid(dp))
		return;
	auto *p = static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp));
	if (p != nullptr) {
		if (!p->consumed) {
			pg_atomic_write_u32(&p->abandoned, 1);
			p->stage_phase = HybridStagePhase::COMPLETE;
			ConsumeProbePayload(ctx, join, p);
		}
		if (DsaPointerIsValid(p->chains_dp)) {
			const dsa_pointer to_free = p->chains_dp;
			yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, to_free); });
			p->chains_dp = InvalidDsaPointer;
		}
		if (DsaPointerIsValid(p->pairs_dp)) {
			const dsa_pointer to_free = p->pairs_dp;
			yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, to_free); });
			p->pairs_dp = InvalidDsaPointer;
		}
		if (DsaPointerIsValid(p->layout_dp)) {
			const dsa_pointer to_free = p->layout_dp;
			yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, to_free); });
			p->layout_dp = InvalidDsaPointer;
		}
	}
	StoreProbePayloadDp(join.secondary_channel(), InvalidDsaPointer);
	yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, dp); });
}

}  // namespace pg_yaap::pipeline
