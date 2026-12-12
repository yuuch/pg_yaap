#include "common/dsa_allocation.hpp"
#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "operators/join/exec_hash_join_probe.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "vector/yaap_jit_kernel_host.hpp"

extern "C" {
#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/spin.h"
}

#include <algorithm>
#include <cstring>

#include "vector/pg_data_chunk.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"
#include "runtime/cancel.hpp"
#include "row_store/tuple_data_ops.hpp"

namespace pg_yaap {
namespace pipeline {
namespace {

/* Worker-task op_work_kind tags for Hybrid Hash Join Build Prep & Child Source. */
static constexpr uint8_t kHjWorkBuildPrepInit       = 1;
static constexpr uint8_t kHjWorkPinInitial          = 2;
static constexpr uint8_t kHjWorkBuildInitial        = 3;
static constexpr uint8_t kHjWorkPrepareNextBatch    = 4;
static constexpr uint8_t kHjWorkPinDeferredBatch    = 5;
static constexpr uint8_t kHjWorkBuildDeferredBatch  = 6;

struct ProbeChain { dsa_pointer first; uint64_t rows; };
struct ProbePair { uint32_t state; uint32_t next_slot; uint32_t active_chains; uint64_t rows; };
static constexpr uint32_t kRepartitionFanout = 8;
static constexpr uint32_t kMaxRepartitionDepth = 4;
static constexpr uint32_t kMaxSubPartitionStack = 64;

struct SubPartitionItem {
	uint32_t    root_part;
	uint32_t    depth;
	uint32_t    build_rows;
	uint32_t    _pad0;
	uint64_t    probe_rows;
	dsa_pointer build_key_first_dp;
	dsa_pointer build_row_first_dp;
	dsa_pointer probe_first_dp;
};

enum class HybridStagePhase : uint8_t {
	UNINITIALIZED = 0,
	BUILD_PREP_ALLOCATED,
	PRE_PIN,
	PRE_BUILD,
	STREAMING,
	DRAIN_INITIAL_UNMATCHED,
	PREPARE_NEXT_BATCH,
	BATCH_CREATED,
	BATCH_PIN,
	BATCH_BUILD,
	BATCH_PROBE,
	BATCH_UNMATCHED,
	COMPLETE,
};

struct ProbePayload {
	slock_t mutex;
	dsa_pointer arena_dp;
	dsa_pointer chains_dp;
	dsa_pointer pairs_dp;
	dsa_pointer layout_dp;
	uint32_t slots;
	uint32_t partitions;
	uint32_t null_offset;
	uint64_t budget;
	uint32_t active_pairs;
	uint32_t participants;
	uint64_t initial_mask;
	uint64_t completed_mask;
	dsa_pointer initial_batch_dp;
	dsa_pointer current_batch_dp;
	uint64_t initial_bytes;
	pg_atomic_uint32 abandoned;
	HybridStagePhase stage_phase;
	bool hybrid;
	bool finalized;
	bool consumed;
	uint32_t sub_stack_size;
	SubPartitionItem sub_stack[kMaxSubPartitionStack];
};

struct ProbeWriterGlobal {
	ProbePayload *payload = nullptr;
	HashJoinSharedPayload *build = nullptr;
	const TupleDataLayout *layout = nullptr;
	const TupleDataLayout *keys = nullptr;
};

struct ProbeWriterLocal {
	PgVector<buffer::YaapSegmentedTdc> writers;
	PgVector<uint64_t> last_used;
	uint64_t clock = 0;
	uint32_t active_tails = 0;
	uint32_t slot = 0;
	bool selected = false;
	uint16_t selection_count = 0;
	uint16_t selection[PIPELINE_DEFAULT_CHUNK_SIZE];
	std::unique_ptr<buffer::YaapSpillStore> spill_store;

	ProbeWriterLocal(ExecCtx &ctx, uint32_t n_partitions)
		: writers(n_partitions, buffer::YaapSegmentedTdc{},
		          PgMemoryContextAllocator<buffer::YaapSegmentedTdc>(ctx.mcxt))
		, last_used(n_partitions, 0,
		            PgMemoryContextAllocator<uint64_t>(ctx.mcxt))
		, slot(ExecutionTaskSlot(ctx)) {}
};

struct ProbeSourceGlobal final : GlobalSourceState {
	ProbePayload *payload = nullptr;
	HashJoinSharedPayload *build = nullptr;
	const TupleDataLayout *layout = nullptr;
};

struct ProbeSourceLocal final : LocalSourceState {
	dsa_area *dsa = nullptr;
	dsa_pointer arena = InvalidDsaPointer;
	dsa_pointer probe_arena = InvalidDsaPointer;
	bool is_unmatched_scan = false;
	uint32_t unmatched_cursor = 0;
	uint32_t unmatched_end = 0;
	uint32_t partition = UINT32_MAX;
	uint32_t slot = 0;
	uint32_t slot_end = 0;
	dsa_pointer batch_dp = InvalidDsaPointer;
	static constexpr uint32_t kPrefetchSegments = 4;
	static constexpr uint64_t kPrefetchBytes = 4u * 1024u * 1024u;
	dsa_pointer prefetch_cursor = InvalidDsaPointer;
	uint32_t prefetch_head = 0;
	uint32_t prefetch_count = 0;
	uint64_t prefetch_bytes = 0;
	uint64_t prefetch_charges[kPrefetchSegments]{};
	uint32_t row = 0;
	dsa_pointer segment = InvalidDsaPointer;
	buffer::YaapSharedSegmentReadLease probe_lease;
	std::unique_ptr<PipelineChunk> chunk;
	std::unique_ptr<OperatorState> join_state;
	buffer::YaapSpillStore spill;
	bool have_input = false;

	explicit ProbeSourceLocal(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer probe_arena_dp)
		: dsa(ctx.dsa)
		, arena(arena_dp)
		, probe_arena(probe_arena_dp)
		, spill(ctx.mcxt) {
		if (ctx.control != nullptr)
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	void ReleaseReads() {
		buffer::YaapSharedSegmentReleaseRead(dsa, probe_arena, &probe_lease);
	}
	~ProbeSourceLocal() override { ReleaseReads(); }
};

buffer::YaapBufferSharedState *Budget(ExecCtx &ctx) {
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

HashJoinSharedPayload *BuildPayload(ExecCtx &ctx, ExecHashJoin &join) {
	const dsa_pointer dp = join.shared_payload_dp();
	return DsaPointerIsValid(dp)
		? static_cast<HashJoinSharedPayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

dsa_pointer LoadProbePayloadDp(const SharedChannelState *ch) noexcept {
	if (ch == nullptr)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(
		pg_atomic_read_membarrier_u64(const_cast<pg_atomic_uint64 *>(&ch->payload_dp)));
}

void StoreProbePayloadDp(SharedChannelState *ch, dsa_pointer dp) noexcept {
	if (ch != nullptr)
		pg_atomic_write_membarrier_u64(&ch->payload_dp, static_cast<uint64>(dp));
}

ProbePayload *PayloadFromJoin(ExecCtx &ctx, const ExecHashJoin &join) {
	const dsa_pointer dp = LoadProbePayloadDp(join.secondary_channel());
	return (ctx.dsa != nullptr && DsaPointerIsValid(dp))
		? static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

ProbePayload *PayloadFromOp(ExecCtx &ctx, const ExecOperator &op) {
	const dsa_pointer dp = LoadSharedPayloadFromDescriptor(&op);
	return (ctx.dsa != nullptr && DsaPointerIsValid(dp))
		? static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

ProbeChain *Chains(ExecCtx &ctx, ProbePayload *p) {
	return static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->chains_dp));
}

ProbePair *Pairs(ExecCtx &ctx, ProbePayload *p) {
	return static_cast<ProbePair *>(dsa_get_address(ctx.dsa, p->pairs_dp));
}

uint32_t Partition(uint64_t hash, const HashJoinSharedPayload *p) {
	return p->build_partition_count == 1 ? 0 :
		static_cast<uint32_t>(hash >> p->partition_shift) & p->partition_mask;
}

bool HybridLive(ExecCtx &ctx, ProbePayload *p) {
	return !PipelineCancelRequested(ctx) && pg_atomic_read_u32(&p->abandoned) == 0;
}

void ErrorRelease(int, Datum arg) {
	auto *local = reinterpret_cast<ProbeSourceLocal *>(DatumGetPointer(arg));
	local->ReleaseReads();
	local->spill.Close();
}

void Acquire(ExecCtx &ctx, ExecHashJoin &join, dsa_pointer arena,
             buffer::YaapSharedSegmentDesc *segment, buffer::YaapSpillStore &spill,
             buffer::YaapSharedSegmentReadLease *lease,
             dsa_pointer extra_evict_arena = InvalidDsaPointer) {
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
	for (uint32_t attempt = 0; attempt < 100000; ++attempt) {
		CHECK_FOR_INTERRUPTS();
		if (PipelineCancelRequested(ctx))
			ereport(ERROR, (errcode(ERRCODE_QUERY_CANCELED), errmsg("pg_yaap: paired probe canceled")));
		if (buffer::YaapSharedSegmentAcquireRead(ctx.dsa, arena, handle, lease))
			return;
		if (pg_atomic_read_u32(&segment->state) == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED)) {
			const bool loaded = buffer::YaapSharedSegmentReload(ctx.dsa, Budget(ctx), handle, arena,
				&spill, segment->spill_extent, lease);
			if (loaded) return;
			if (join.EvictUnusedBuildSegment(ctx, handle)) continue;
			if (ctx.control != nullptr) {
				auto *budget = Budget(ctx);
				if (DsaPointerIsValid(arena) &&
				    arena != ctx.control->large_shared_segment_arena_root &&
				    arena != ctx.control->shared_segment_arena_root &&
				    buffer::YaapSharedSegmentArenaEvictPublished(
					    ctx.dsa, budget, arena, &ctx.control->spill_fileset, ctx.mcxt, 1u, handle) > 0)
					continue;
				if (DsaPointerIsValid(extra_evict_arena) &&
				    extra_evict_arena != arena &&
				    extra_evict_arena != ctx.control->large_shared_segment_arena_root &&
				    extra_evict_arena != ctx.control->shared_segment_arena_root &&
				    buffer::YaapSharedSegmentArenaEvictPublished(
					    ctx.dsa, budget, extra_evict_arena, &ctx.control->spill_fileset, ctx.mcxt, 1u, handle) > 0)
					continue;
			}
		}
		pg_usleep(100L);
	}
	elog(ERROR, "pg_yaap: paired hash join could not acquire segment %u", segment->segment_id);
}

void Retire(ExecCtx &ctx, dsa_pointer arena, const buffer::YaapSegmentHandle &handle) {
	for (uint32_t attempt = 0; attempt < 100000; ++attempt) {
		CHECK_FOR_INTERRUPTS();
		if (buffer::YaapSharedSegmentRetire(ctx.dsa, Budget(ctx), arena, handle, true)) return;
		if (PipelineCancelRequested(ctx))
			ereport(ERROR, (errcode(ERRCODE_QUERY_CANCELED), errmsg("pg_yaap: probe retirement canceled")));
		pg_usleep(100L);
	}
	elog(ERROR, "pg_yaap: probe partition retirement failed");
}

void Spill(ExecCtx &ctx, dsa_pointer arena, buffer::YaapSharedSegmentDesc *segment,
           buffer::YaapSpillStore &spill) {
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
	buffer::YaapSpillExtent extent{};
	if (pg_atomic_read_u32(&segment->state) != static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
		return;
	if (!buffer::YaapSharedSegmentSpill(ctx.dsa, Budget(ctx), handle, arena, &spill, &extent)) {
		/* Another worker's arena-level eviction may have concurrently spilled or retired
		 * this segment after SealPublish; treat those terminal/in-flight states as benign. */
		const uint32_t state = pg_atomic_read_u32(&segment->state);
		if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
		    state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) ||
		    state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED))
			return;
		elog(ERROR, "pg_yaap: probe partition spill failed");
	}
}

/* All local chains of one radix partition are stable after Build COMBINE. */
template<class Callback>
void BuildSegments(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build,
                   uint32_t partition, bool needed_only, Callback callback) {
	if (!build->direct_segmented_build || build->build_partition_count <= 1)
		return;
	auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(ctx.dsa, build->local_build_registry_dp));
	auto *parts = static_cast<HashJoinPartition *>(dsa_get_address(ctx.dsa, build->partitions_dp));
	bool keys_needed = !DsaPointerIsValid(parts[partition].hash_key_values_dp);
	bool rows_needed = join.n_filter_inputs() > 0;
	const HashJoinOutputColumnDesc *outputs = join.output_columns();
	for (uint16_t i = 0; i < join.output_column_count(); ++i)
		rows_needed |= outputs[i].side == HashJoinOutputSide::RIGHT && outputs[i].is_valid();
	for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
		if (!DsaPointerIsValid(registry[slot].partition_state_dp)) continue;
		auto *locals = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		const auto &part = locals[partition];
		dsa_pointer descs[2] = {part.build_key_segment_desc_dp, part.build_row_segment_desc_dp};
		for (uint32_t kind = 0; kind < 2; ++kind) {
			if (!DsaPointerIsValid(descs[kind])) continue;
			if (kind == 1 && descs[1] == descs[0]) continue;
			if (needed_only && kind == 0 && !keys_needed && !(rows_needed && descs[1] == descs[0])) continue;
			if (needed_only && kind == 1 && !rows_needed) continue;
			const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, descs[kind]);
			for (dsa_pointer dp = desc->first_desc_dp; DsaPointerIsValid(dp);) {
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
				const dsa_pointer next = segment->chain_next_dp;
				callback(segment);
				dp = next;
			}
		}
	}
}

void CompletePair(ExecCtx &ctx, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	local.ReleaseReads();
	/* The batch owns its table and Build leases until every worker finishes. */
	auto *pairs = Pairs(ctx, global.payload);
	SpinLockAcquire(&global.payload->mutex);
	--global.payload->active_pairs;
	auto &pair = pairs[local.partition];
	Assert(pair.active_chains > 0);
	--pair.active_chains;
	if (pair.next_slot == global.payload->slots && pair.active_chains == 0)
		pair.state = 2;
	SpinLockRelease(&global.payload->mutex);
	local.partition = UINT32_MAX;
	local.join_state.reset();
	local.have_input = false;
}

uint64_t AdmissionBudget(ExecCtx &ctx, ProbePayload *p, bool hard_mode = false) {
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
			if (pg_atomic_read_u32(&segment->state) == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) &&
				pg_atomic_read_u32(&segment->readers) == 0 && DsaPointerIsValid(segment->payload_dp))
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
	const uint64_t resident = buffer::YaapBufferResidentBytes(budget);
	const uint64_t fixed = resident > evictable ? resident - evictable : 0;
	const uint64_t reserve = hard_mode
		? std::min<uint64_t>(budget->hard_limit / 16u, 8u * 1024u * 1024u)
		: budget->hard_limit / 4u;
	const uint64_t available = budget->hard_limit > fixed ? budget->hard_limit - fixed : 0;
	const uint64_t cap = hard_mode ? budget->hard_limit : p->budget;
	return std::min(cap, available > reserve ? available - reserve : 0);
}

struct BatchPlan {
	uint64_t rows = 0;
	uint64_t segment_bytes = 0;
	uint64_t directory_bytes = 0;
	uint32_t segments = 0;
	uint32_t map_count = 0;
	uint32_t capacity = 0;
	uint32_t matched_word_count = 0;
	uint32_t offsets[64]{};
	uint32_t bucket_offsets[64]{};
	uint32_t bucket_masks[64]{};
	bool perfect_hash = false;
	int64_t perfect_min_key = 0;
	uint32_t perfect_range = 0;
};

uint64_t BuildPartitionRows(ExecCtx &ctx, HashJoinSharedPayload *build, uint32_t part) {
	auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(ctx.dsa, build->local_build_registry_dp));
	uint64_t rows = 0;
	for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
		if (!DsaPointerIsValid(registry[slot].partition_state_dp)) continue;
		auto *parts = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		rows += parts[part].row_count;
	}
	return rows;
}

bool CanUsePerfectHashBatch(const ExecHashJoin &join, const HashJoinSharedPayload *build,
                            uint64_t mask, uint64_t plan_rows,
                            int64_t &out_min, uint32_t &out_range) {
	if (build == nullptr || !build->direct_segmented_build ||
	    build->build_key_range_tracked == 0 ||
	    build->build_non_null_key_rows == 0 || plan_rows == 0 ||
	    build->build_non_null_key_rows > plan_rows || join.null_keys_match())
		return false;
	if (pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&build->build_has_null_key)) == 0 &&
	    build->build_non_null_key_rows != plan_rows)
		return false;
	const uint64_t all_mask = build->build_partition_count == 64
		? UINT64_MAX : (UINT64_C(1) << build->build_partition_count) - 1u;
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

BatchPlan DescribeBatch(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, uint64_t mask) {
	BatchPlan plan;
	for (uint32_t part = 0; part < build->build_partition_count; ++part) {
		plan.offsets[part] = static_cast<uint32_t>(plan.rows);
		if (((mask >> part) & 1u) == 0) continue;
		const uint64_t rows = BuildPartitionRows(ctx, build, part);
		plan.rows += rows;
		if (plan.rows > UINT32_MAX / 2u) {
			plan.directory_bytes = UINT64_MAX;
			return plan;
		}
		uint64_t buckets = 16; /* Ranges are cache-line sized, including empty partitions. */
		while (buckets < rows * 2u) buckets <<= 1;
		if (buckets > UINT32_MAX - plan.capacity) {
			plan.directory_bytes = UINT64_MAX;
			return plan;
		}
		plan.bucket_offsets[part] = plan.capacity;
		plan.bucket_masks[part] = static_cast<uint32_t>(buckets - 1u);
		plan.capacity += static_cast<uint32_t>(buckets);
		BuildSegments(ctx, join, build, part, false, [&](buffer::YaapSharedSegmentDesc *segment) {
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
	plan.directory_bytes = hash_table_bytes + hash_links_bytes + hash_salts_bytes +
		ref_array_count * row_refs_bytes +
		matched_bytes + segments_bytes + map_bytes;
	return plan;
}

uint64_t BatchFootprint(const BatchPlan &plan) {
	return plan.directory_bytes == UINT64_MAX ? UINT64_MAX : plan.segment_bytes + plan.directory_bytes;
}

uint64_t ChooseBatch(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build,
                     uint64_t candidates, uint64_t limit) {
	if (candidates == 0 || build == nullptr || build->build_partition_count == 0)
		return 0;

	struct PartitionSummary {
		uint64_t rows = 0;
		uint64_t buckets = 0;
		uint64_t segment_bytes = 0;
		uint32_t segments = 0;
		uint32_t map_count = 0;
	};
	PartitionSummary psum[64]{};
	const uint32_t pcount = std::min<uint32_t>(64u, build->build_partition_count);
	for (uint32_t part = 0; part < pcount; ++part) {
		if (((candidates >> part) & 1u) == 0) continue;
		const uint64_t rows = BuildPartitionRows(ctx, build, part);
		psum[part].rows = rows;
		uint64_t buckets = 16;
		if (rows <= UINT32_MAX / 2u) {
			while (buckets < rows * 2u) buckets <<= 1;
		} else {
			buckets = UINT64_C(1) << 33;
		}
		psum[part].buckets = buckets;
		BuildSegments(ctx, join, build, part, false, [&](buffer::YaapSharedSegmentDesc *segment) {
			++psum[part].segments;
			psum[part].segment_bytes += segment->capacity;
			psum[part].map_count = std::max(psum[part].map_count, segment->segment_id + 1u);
		});
	}

	const bool tracks_matches = HashJoinTracksBuildMatches(join.join_mode());
	auto eval_footprint = [&](uint64_t mask) -> uint64_t {
		uint64_t rows = 0;
		uint64_t capacity64 = 0;
		uint64_t segment_bytes = 0;
		uint32_t segments = 0;
		uint32_t map_count = 0;
		for (uint32_t part = 0; part < pcount; ++part) {
			if (((mask >> part) & 1u) == 0) continue;
			rows += psum[part].rows;
			if (rows > UINT32_MAX / 2u) return UINT64_MAX;
			capacity64 += psum[part].buckets;
			if (capacity64 > UINT32_MAX) return UINT64_MAX;
			segments += psum[part].segments;
			segment_bytes += psum[part].segment_bytes;
			map_count = std::max(map_count, psum[part].map_count);
		}
		uint32_t capacity = static_cast<uint32_t>(capacity64);
		int64_t pmin = 0;
		uint32_t prange = 0;
		const bool perfect_hash = CanUsePerfectHashBatch(join, build, mask, rows, pmin, prange);
		if (perfect_hash) capacity = prange;
		capacity = std::max(1u, capacity);
		const uint64_t entries = std::max<uint64_t>(1u, rows);
		const uint32_t matched_words = tracks_matches ? static_cast<uint32_t>((entries + 31u) / 32u) : 0u;
		const uint64_t hash_table_bytes = static_cast<uint64_t>(capacity) * sizeof(pg_atomic_uint32);
		const uint64_t hash_links_bytes = entries * sizeof(uint32_t);
		const uint64_t hash_salts_bytes = perfect_hash ? 0u : entries * sizeof(uint16_t);
		const uint64_t row_refs_bytes = entries * sizeof(HashJoinBatchRowRef);
		const uint64_t ref_array_count = (build->build_rows_use_keys || perfect_hash) ? 1u : 2u;
		const uint64_t matched_bytes = static_cast<uint64_t>(matched_words) * sizeof(pg_atomic_uint32);
		const uint64_t segments_bytes = static_cast<uint64_t>(segments) * sizeof(HashJoinBatchSegment);
		const uint64_t map_bytes = static_cast<uint64_t>(map_count) * sizeof(uint32_t);
		if (hash_table_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			hash_links_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			hash_salts_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			row_refs_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			matched_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			segments_bytes > kYaapMaxSafeDsaSingleAllocBytes ||
			map_bytes > kYaapMaxSafeDsaSingleAllocBytes)
			return UINT64_MAX;
		const uint64_t dir_bytes = hash_table_bytes + hash_links_bytes + hash_salts_bytes +
			ref_array_count * row_refs_bytes + matched_bytes + segments_bytes + map_bytes;
		return segment_bytes + dir_bytes;
	};

	const uint64_t valid_candidates = (pcount == 64u)
		? candidates
		: (candidates & ((UINT64_C(1) << pcount) - 1u));
	if (eval_footprint(valid_candidates) <= limit)
		return valid_candidates;

	uint64_t mask = 0;
	for (uint32_t part = 0; part < pcount; ++part) {
		if (((valid_candidates >> part) & 1u) == 0) continue;
		const uint64_t candidate = mask | (UINT64_C(1) << part);
		if (eval_footprint(candidate) <= limit) mask = candidate;
	}
	return mask;
}

void ChargeBatchDirectory(ExecCtx &ctx, ExecHashJoin &join, uint64_t bytes) {
	(void) join;
	RuntimeAcquireExternalBytes(ctx, bytes, "batch hash directory");
}

dsa_pointer CreateBatch(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, uint64_t mask) {
	if (mask == 0) return InvalidDsaPointer;
	const auto plan = DescribeBatch(ctx, join, build, mask);
	if (plan.directory_bytes == UINT64_MAX)
		elog(ERROR, "pg_yaap: batch hash table exceeds row-index range");
	ChargeBatchDirectory(ctx, join, plan.directory_bytes);
	const dsa_pointer dp = dsa_allocate0(ctx.dsa, sizeof(HashJoinBatch));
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
	if (plan.matched_word_count > 0)
		batch->matched_bitmap_dp = YaapDsaAllocate(ctx.dsa,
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
		static_assert(sizeof(pg_atomic_uint32) == sizeof(uint32_t));
		std::memset(matched_words, 0, static_cast<size_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32));
	}
	const size_t entries = std::max<uint32_t>(1, batch->row_count);
	batch->hash_table_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
	batch->hash_links_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(uint32_t));
	batch->hash_salts_dp = plan.perfect_hash ? InvalidDsaPointer
		: YaapDsaAllocate(ctx.dsa, entries * sizeof(uint16_t));
	if (build->build_rows_use_keys) {
		batch->key_refs_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
		batch->row_refs_dp = batch->key_refs_dp;
	} else if (plan.perfect_hash) {
		batch->key_refs_dp = InvalidDsaPointer;
		batch->row_refs_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
	} else {
		batch->key_refs_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
		batch->row_refs_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
	}
	if (plan.segments)
		batch->segments_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.segments) * sizeof(HashJoinBatchSegment));
	if (plan.map_count)
		batch->segment_map_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
	auto *heads = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->hash_table_dp));
	std::memset(heads, 0xFF, static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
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
		if (((mask >> part) & 1u) == 0) continue;
		BuildSegments(ctx, join, build, part, false, [&](buffer::YaapSharedSegmentDesc *segment) {
			if (index >= plan.segments || segment->segment_id >= plan.map_count || map[segment->segment_id] != UINT32_MAX)
				elog(ERROR, "pg_yaap: invalid or duplicate batch segment");
			segments[index] = HashJoinBatchSegment{segment->self_dp, InvalidDsaPointer,
				segment->arena_id, segment->segment_id, segment->generation, segment->capacity};
			map[segment->segment_id] = index++;
		});
	}
	if (index != plan.segments)
		elog(ERROR, "pg_yaap: batch segment count changed");
	return dp;
}

void DestroyBatch(ExecCtx &ctx, dsa_pointer build_arena_dp, dsa_pointer dp) {
	if (!DsaPointerIsValid(dp)) return;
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
		dsa_pointer *arrays[] = {&batch->matched_bitmap_dp, &batch->segments_dp, &batch->segment_map_dp,
			&batch->hash_table_dp, &batch->hash_links_dp, &batch->hash_salts_dp,
			&batch->key_refs_dp, &batch->row_refs_dp};
		for (auto *array : arrays) {
			if (DsaPointerIsValid(*array)) dsa_free(ctx.dsa, *array);
			*array = InvalidDsaPointer;
		}
		buffer::YaapBufferReleaseExternalBytes(Budget(ctx), batch->charged_bytes);
		batch->charged_bytes = 0;
	}
	dsa_free(ctx.dsa, dp);
}

uint32_t RepartitionSubBucket(uint64_t hash, uint32_t depth) {
	uint64_t x = hash ^ (static_cast<uint64_t>(depth) * UINT64_C(0x9e3779b97f4a7c15));
	x ^= x >> 30;
	x *= UINT64_C(0xbf58476d1ce4e5b9);
	x ^= x >> 27;
	x *= UINT64_C(0x94d049bb133111eb);
	x ^= x >> 31;
	return static_cast<uint32_t>(x) & (kRepartitionFanout - 1u);
}

uint32_t RequiredHeapBytesForTdcRow(const TupleDataLayout *layout, const uint8_t *row) {
	uint32_t total = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i) {
		const auto &col = layout->columns[i];
		if (col.kind != TdcColumnKind::STRING_REF) continue;
		VecStringRef ref;
		std::memcpy(&ref, row + col.offset, sizeof(ref));
		if (ref.len > 8) total += ref.len;
	}
	return total;
}

void CopyTdcRow(const TupleDataLayout *layout,
                const TupleDataCollection *src_tdc,
                const uint8_t *src_row,
                TupleDataCollection *dst_tdc,
                uint8_t *dst_row) {
	std::memcpy(dst_row, src_row, layout->row_width);
	for (uint16_t i = 0; i < layout->column_count; ++i) {
		const auto &col = layout->columns[i];
		if (col.kind != TdcColumnKind::STRING_REF)
			continue;
		if (layout->validity_width > 0 && TupleDataLayoutColumnIsNull(layout, src_row, i))
			continue;
		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		if (TdcStringRefIsInline(src_ref))
			continue;
		const char *src_ptr = TdcStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		TdcStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: hash join repartition row copy ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}
}

void RetireSegmentChain(ExecCtx &ctx, dsa_pointer arena_dp, dsa_pointer first_dp) {
	for (dsa_pointer dp = first_dp; DsaPointerIsValid(dp);) {
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		const dsa_pointer next = segment->chain_next_dp;
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
		Retire(ctx, arena_dp, handle);
		dp = next;
	}
}

void RetireSubPartitionBuild(ExecCtx &ctx, HashJoinSharedPayload *build,
                             dsa_pointer key_first_dp, dsa_pointer row_first_dp) {
	if (DsaPointerIsValid(key_first_dp))
		RetireSegmentChain(ctx, build->segment_arena_dp, key_first_dp);
	if (DsaPointerIsValid(row_first_dp) && row_first_dp != key_first_dp)
		RetireSegmentChain(ctx, build->segment_arena_dp, row_first_dp);
}

BatchPlan DescribeSubPartitionBatch(ExecCtx &ctx, ExecHashJoin &join,
                                    HashJoinSharedPayload *build, const SubPartitionItem &item) {
	BatchPlan plan;
	const uint32_t part = item.root_part;
	plan.rows = item.build_rows;
	if (plan.rows > UINT32_MAX / 2u) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	uint64_t buckets = 16;
	while (buckets < plan.rows * 2u) buckets <<= 1;
	if (buckets > UINT32_MAX) {
		plan.directory_bytes = UINT64_MAX;
		return plan;
	}
	plan.offsets[part] = 0;
	plan.bucket_offsets[part] = 0;
	plan.bucket_masks[part] = static_cast<uint32_t>(buckets - 1u);
	plan.capacity = static_cast<uint32_t>(buckets);
	auto scan_chain = [&](dsa_pointer first_dp) {
		for (dsa_pointer dp = first_dp; DsaPointerIsValid(dp);) {
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
			++plan.segments;
			plan.segment_bytes += segment->capacity;
			plan.map_count = std::max(plan.map_count, segment->segment_id + 1);
			dp = segment->chain_next_dp;
		}
	};
	if (DsaPointerIsValid(item.build_key_first_dp))
		scan_chain(item.build_key_first_dp);
	if (!build->build_rows_use_keys && DsaPointerIsValid(item.build_row_first_dp) &&
		item.build_row_first_dp != item.build_key_first_dp)
		scan_chain(item.build_row_first_dp);
	const uint64_t entries = std::max<uint64_t>(1, plan.rows);
	if (HashJoinTracksBuildMatches(join.join_mode()))
		plan.matched_word_count = static_cast<uint32_t>((entries + 31u) / 32u);
	const uint64_t hash_table_bytes = static_cast<uint64_t>(plan.capacity) * sizeof(pg_atomic_uint32);
	const uint64_t hash_links_bytes = entries * sizeof(uint32_t);
	const uint64_t hash_salts_bytes = entries * sizeof(uint16_t);
	const uint64_t row_refs_bytes = entries * sizeof(HashJoinBatchRowRef);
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
	plan.directory_bytes = hash_table_bytes + hash_links_bytes + hash_salts_bytes +
		(build->build_rows_use_keys ? 1u : 2u) * row_refs_bytes +
		matched_bytes + segments_bytes + map_bytes;
	return plan;
}

dsa_pointer CreateSubPartitionBatch(ExecCtx &ctx, ExecHashJoin &join,
                                    HashJoinSharedPayload *build, ProbePayload *p,
                                    const SubPartitionItem &item) {
	const uint32_t part = item.root_part;
	const uint64_t mask = UINT64_C(1) << part;
	const auto plan = DescribeSubPartitionBatch(ctx, join, build, item);
	if (plan.directory_bytes == UINT64_MAX)
		elog(ERROR, "pg_yaap: sub-partition batch hash table exceeds row-index range");
	ChargeBatchDirectory(ctx, join, plan.directory_bytes);
	const dsa_pointer dp = dsa_allocate0(ctx.dsa, sizeof(HashJoinBatch));
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	batch->partition_mask = mask;
	batch->charged_bytes = plan.directory_bytes;
	batch->row_count = static_cast<uint32_t>(plan.rows);
	batch->hash_capacity = plan.capacity;
	batch->segment_count = plan.segments;
	batch->segment_map_count = plan.map_count;
	batch->is_subpartition = 1;
	batch->sub_build_key_first_dp = item.build_key_first_dp;
	batch->sub_build_row_first_dp = build->build_rows_use_keys ? item.build_key_first_dp : item.build_row_first_dp;
	if (plan.matched_word_count > 0) {
		batch->matched_bitmap_dp = YaapDsaAllocate(ctx.dsa,
			static_cast<size_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32));
		auto *matched_words = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->matched_bitmap_dp));
		std::memset(matched_words, 0, static_cast<size_t>(plan.matched_word_count) * sizeof(pg_atomic_uint32));
	}
	std::memcpy(batch->partition_offsets, plan.offsets, sizeof(plan.offsets));
	std::memcpy(batch->bucket_offsets, plan.bucket_offsets, sizeof(plan.bucket_offsets));
	std::memcpy(batch->bucket_masks, plan.bucket_masks, sizeof(plan.bucket_masks));
	pg_atomic_init_u32(&batch->next_pin, 0);
	pg_atomic_init_u32(&batch->next_partition, 0);
	pg_atomic_init_u32(&batch->unmatched_cursor, 0);
	pg_atomic_init_u32(&batch->matched_build_rows, 0);
	const size_t entries = std::max<uint32_t>(1, batch->row_count);
	batch->hash_table_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
	batch->hash_links_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(uint32_t));
	batch->hash_salts_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(uint16_t));
	batch->key_refs_dp = YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
	batch->row_refs_dp = build->build_rows_use_keys ? batch->key_refs_dp
		: YaapDsaAllocate(ctx.dsa, entries * sizeof(HashJoinBatchRowRef));
	if (plan.segments)
		batch->segments_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.segments) * sizeof(HashJoinBatchSegment));
	if (plan.map_count)
		batch->segment_map_dp = YaapDsaAllocate(ctx.dsa, static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
	auto *heads = static_cast<pg_atomic_uint32 *>(dsa_get_address(ctx.dsa, batch->hash_table_dp));
	std::memset(heads, 0xFF, static_cast<size_t>(plan.capacity) * sizeof(pg_atomic_uint32));
	auto *segments = plan.segments
		? static_cast<HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp))
		: nullptr;
	auto *map = plan.map_count
		? static_cast<uint32_t *>(dsa_get_address(ctx.dsa, batch->segment_map_dp))
		: nullptr;
	if (map)
		std::memset(map, 0xFF, static_cast<size_t>(plan.map_count) * sizeof(uint32_t));
	uint32_t index = 0;
	auto add_chain = [&](dsa_pointer first_dp) {
		for (dsa_pointer sdp = first_dp; DsaPointerIsValid(sdp);) {
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, sdp));
			if (index >= plan.segments || segment->segment_id >= plan.map_count || map[segment->segment_id] != UINT32_MAX)
				elog(ERROR, "pg_yaap: invalid or duplicate sub-partition batch segment");
			segments[index] = HashJoinBatchSegment{segment->self_dp, InvalidDsaPointer,
				segment->arena_id, segment->segment_id, segment->generation, segment->capacity};
			map[segment->segment_id] = index++;
			sdp = segment->chain_next_dp;
		}
	};
	if (DsaPointerIsValid(item.build_key_first_dp))
		add_chain(item.build_key_first_dp);
	if (!build->build_rows_use_keys && DsaPointerIsValid(item.build_row_first_dp) &&
		item.build_row_first_dp != item.build_key_first_dp)
		add_chain(item.build_row_first_dp);
	if (index != plan.segments)
		elog(ERROR, "pg_yaap: sub-partition batch segment count changed");

	/* Distribute the sub-partition's probe segments round-robin across p->slots
	 * so all workers can probe the sub-partition in parallel. */
	auto *chains = Chains(ctx, p);
	for (uint32_t s = 0; s < p->slots; ++s)
		chains[s * p->partitions + part] = ProbeChain{InvalidDsaPointer, 0};
	uint32_t rr = 0;
	for (dsa_pointer pdp = item.probe_first_dp; DsaPointerIsValid(pdp);) {
		auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, pdp));
		const dsa_pointer next = seg->chain_next_dp;
		auto &dst_chain = chains[rr * p->partitions + part];
		seg->chain_next_dp = dst_chain.first;
		dst_chain.first = pdp;
		dst_chain.rows += 1;
		rr = (rr + 1u) % p->slots;
		pdp = next;
	}
	auto *pairs = Pairs(ctx, p);
	pairs[part] = ProbePair{0, 0, 0, item.probe_rows};
	return dp;
}

void RepartitionAndPushSubItems(ExecCtx &ctx, ExecHashJoin &join,
                                HashJoinSharedPayload *build, ProbePayload *p,
                                uint32_t root_part, uint32_t new_depth,
                                bool from_top_level, const SubPartitionItem *parent_item) {
	if (new_depth > kMaxRepartitionDepth)
		elog(ERROR, "pg_yaap: hash join build partition exceeds memory_limit even after max recursive repartitioning depth (%u)",
			kMaxRepartitionDepth);
	if (p->sub_stack_size + kRepartitionFanout > kMaxSubPartitionStack)
		elog(ERROR, "pg_yaap: hash join recursive repartition stack overflow");

	const TupleDataLayout *build_key_layout = join.right_key_layout();
	const TupleDataLayout *build_row_layout = join.right_payload_layout();
	const bool prefix_unified_keys =
		TupleDataKeyLayoutIsPrefixOfPayload(build_key_layout, build_row_layout);
	const TupleDataLayout *store_key_layout =
		prefix_unified_keys ? build_row_layout : build_key_layout;
	const dsa_pointer store_key_layout_dp =
		prefix_unified_keys ? join.right_payload_layout_dp() : join.right_key_layout_dp();
	const auto *probe_layout = static_cast<const TupleDataLayout *>(
		dsa_get_address(ctx.dsa, p->layout_dp));
	const TupleDataLayout *probe_key_layout = join.left_key_layout();
	const auto *build_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, build->segment_arena_dp);
	const auto *probe_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, p->arena_dp);

	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);

	auto compute_segment_rows = [](const TupleDataLayout *layout, uint32_t seg_size) -> uint32_t {
		uint32_t rows = 8192;
		while (rows > 1 && offsetof(TupleDataCollection, rows) +
			static_cast<uint64_t>(rows) * layout->row_width +
			TupleDataCollectionDefaultHeapCapacity(layout, rows) > seg_size)
			rows /= 2;
		return std::max<uint32_t>(1, rows);
	};

	const uint32_t build_key_seg_rows = compute_segment_rows(store_key_layout, build_arena->segment_size);
	const uint32_t build_row_seg_rows = build->build_rows_use_keys ? build_key_seg_rows
		: compute_segment_rows(build_row_layout, build_arena->segment_size);
	const uint32_t probe_seg_rows = compute_segment_rows(probe_layout, probe_arena->segment_size);

	auto seal_and_spill_writer = [&](buffer::YaapSegmentedTdc &writer) {
		if (!writer.active.IsValid()) return;
		auto *seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
		if (seg != nullptr &&
			pg_atomic_read_u32(&seg->state) == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL)) {
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			Spill(ctx, writer.arena_dp, seg, spill);
		}
	};

	auto append_with_spill = [&](buffer::YaapSegmentedTdc writers[kRepartitionFanout],
	                             uint32_t sub, dsa_pointer arena_dp, dsa_pointer layout_dp,
	                             const TupleDataLayout *layout, uint32_t seg_rows,
	                             uint32_t heap, const char *label,
	                             TupleDataCollection **out_tdc, uint8_t **out_row) {
		auto &w = writers[sub];
		if (!DsaPointerIsValid(w.arena_dp)) {
			buffer::YaapSegmentedTdcInit(&w, arena_dp, layout_dp, ExecutionTaskSlot(ctx),
				layout->row_width, seg_rows,
				TupleDataCollectionDefaultHeapCapacity(layout, seg_rows),
				build->owner_tag, label);
		}
		if (w.active.IsValid()) {
			auto *seg = buffer::YaapSharedSegmentResolve(ctx.dsa, w.arena_dp, w.active);
			if (seg != nullptr &&
				pg_atomic_read_u32(&seg->state) == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL)) {
				auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, seg->payload_dp));
				if (tdc != nullptr && !TupleDataCollectionHasSpaceForAppend(tdc, heap))
					seal_and_spill_writer(w);
			}
		}
		const bool needs_seg = !w.active.IsValid() ||
			pg_atomic_read_u32(&buffer::YaapSharedSegmentResolve(ctx.dsa, w.arena_dp, w.active)->state) !=
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL);
		if (needs_seg) {
			auto *budget = Budget(ctx);
			auto *a = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, arena_dp);
			const uint64_t need = (a != nullptr ? a->segment_size : 1024u * 1024u) +
				sizeof(buffer::YaapSharedSegmentDesc) + 64u * 1024u;
			if (buffer::YaapBufferResidentBytes(budget) + need > budget->hard_limit) {
				for (uint32_t k = 0; k < kRepartitionFanout; ++k)
					seal_and_spill_writer(writers[k]);
				while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
				if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
					while (buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, budget, p->arena_dp,
						&ctx.control->spill_fileset, ctx.mcxt, 1u) > 0) {}
				}
			}
		}
		buffer::YaapSegmentedRowHandle handle;
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, Budget(ctx), &w, heap, &handle, out_tdc, out_row)) {
			for (uint32_t k = 0; k < kRepartitionFanout; ++k)
				seal_and_spill_writer(writers[k]);
			while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
			if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
				auto *budget = Budget(ctx);
				while (buffer::YaapSharedSegmentArenaEvictPublished(
					ctx.dsa, budget, p->arena_dp,
					&ctx.control->spill_fileset, ctx.mcxt, 1u) > 0) {}
			}
			if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, Budget(ctx), &w, heap, &handle, out_tdc, out_row))
				elog(ERROR, "pg_yaap: hash join recursive repartition writer ran out of memory");
		}
	};

	/* 1. Repartition build segments into kRepartitionFanout sub-chains. */
	buffer::YaapSegmentedTdc key_writers[kRepartitionFanout]{};
	buffer::YaapSegmentedTdc row_writers[kRepartitionFanout]{};
	uint32_t sub_build_rows[kRepartitionFanout]{};
	uint64_t total_build_rows = 0;

	struct StreamingChainReader {
		dsa_pointer next_dp = InvalidDsaPointer;
		dsa_pointer current_dp = InvalidDsaPointer;
		buffer::YaapSharedSegmentReadLease lease;
		const TupleDataCollection *tdc = nullptr;
		uint32_t row = 0;
		uint32_t count = 0;
	};
	auto advance_reader = [&](StreamingChainReader &r, dsa_pointer arena_dp) -> bool {
		while (r.row == r.count) {
			if (r.lease.IsValid()) {
				const auto handle = r.lease.handle;
				buffer::YaapSharedSegmentReleaseRead(ctx.dsa, arena_dp, &r.lease);
				Retire(ctx, arena_dp, handle);
				r.tdc = nullptr;
			}
			if (!DsaPointerIsValid(r.next_dp)) return false;
			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, r.next_dp));
			r.current_dp = r.next_dp;
			r.next_dp = seg->chain_next_dp;
			Acquire(ctx, join, arena_dp, seg, spill, &r.lease, p->arena_dp);
			r.tdc = static_cast<const TupleDataCollection *>(r.lease.data);
			r.count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&r.tdc->row_count));
			r.row = 0;
		}
		return true;
	};
	auto close_reader = [&](StreamingChainReader &r, dsa_pointer arena_dp) {
		if (r.lease.IsValid()) {
			const auto handle = r.lease.handle;
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, arena_dp, &r.lease);
			Retire(ctx, arena_dp, handle);
			r.tdc = nullptr;
		}
	};

	auto split_build_pair = [&](dsa_pointer key_first_dp, dsa_pointer row_first_dp) {
		StreamingChainReader kr, rr;
		kr.next_dp = key_first_dp;
		if (!build->build_rows_use_keys) rr.next_dp = row_first_dp;
		uint32_t checks = 0;
		while (advance_reader(kr, build->segment_arena_dp)) {
			if ((checks++ & 1023u) == 0) CHECK_FOR_INTERRUPTS();
			const uint8_t *krow = TupleDataCollectionGetRowConst(kr.tdc, kr.row++);
			const uint8_t *prow = nullptr;
			if (!build->build_rows_use_keys) {
				if (!advance_reader(rr, build->segment_arena_dp))
					elog(ERROR, "pg_yaap: repartition build payload chain ended early");
				prow = TupleDataCollectionGetRowConst(rr.tdc, rr.row++);
			}
			const uint64_t hash = HashGroupRow(build_key_layout, kr.tdc, krow);
			const uint32_t sub = RepartitionSubBucket(hash, new_depth);
			TupleDataCollection *dst_ktdc = nullptr;
			uint8_t *dst_krow = nullptr;
			const uint32_t kheap = RequiredHeapBytesForTdcRow(store_key_layout, krow);
			append_with_spill(key_writers, sub, build->segment_arena_dp, store_key_layout_dp,
				store_key_layout, build_key_seg_rows, kheap, "hash join repartition build keys",
				&dst_ktdc, &dst_krow);
			CopyTdcRow(store_key_layout, kr.tdc, krow, dst_ktdc, dst_krow);
			if (!build->build_rows_use_keys) {
				TupleDataCollection *dst_rtdc = nullptr;
				uint8_t *dst_rrow = nullptr;
				const uint32_t rheap = RequiredHeapBytesForTdcRow(build_row_layout, prow);
				append_with_spill(row_writers, sub, build->segment_arena_dp, join.right_payload_layout_dp(),
					build_row_layout, build_row_seg_rows, rheap, "hash join repartition build rows",
					&dst_rtdc, &dst_rrow);
				CopyTdcRow(build_row_layout, rr.tdc, prow, dst_rtdc, dst_rrow);
			}
			++sub_build_rows[sub];
			++total_build_rows;
		}
		close_reader(kr, build->segment_arena_dp);
		if (!build->build_rows_use_keys)
			close_reader(rr, build->segment_arena_dp);
	};

	if (from_top_level) {
		auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
			dsa_get_address(ctx.dsa, build->local_build_registry_dp));
		for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
			if (!DsaPointerIsValid(registry[slot].partition_state_dp)) continue;
			auto *locals = static_cast<HashJoinLocalPartitionState *>(
				dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
			auto &part = locals[root_part];
			if (part.row_count == 0) continue;
			const auto *kdesc = DsaPointerIsValid(part.build_key_segment_desc_dp)
				? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_key_segment_desc_dp) : nullptr;
			const auto *rdesc = (!build->build_rows_use_keys && DsaPointerIsValid(part.build_row_segment_desc_dp))
				? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, part.build_row_segment_desc_dp) : nullptr;
			if (kdesc != nullptr)
				split_build_pair(kdesc->first_desc_dp, rdesc != nullptr ? rdesc->first_desc_dp : InvalidDsaPointer);
			part.build_key_segment_desc_dp = InvalidDsaPointer;
			part.build_row_segment_desc_dp = InvalidDsaPointer;
			part.row_count = 0;
		}
	} else {
		split_build_pair(parent_item->build_key_first_dp, parent_item->build_row_first_dp);
	}

	dsa_pointer sub_build_key_first[kRepartitionFanout]{};
	dsa_pointer sub_build_row_first[kRepartitionFanout]{};
	uint32_t max_sub_build_rows = 0;
	for (uint32_t k = 0; k < kRepartitionFanout; ++k) {
		seal_and_spill_writer(key_writers[k]);
		if (key_writers[k].first.IsValid())
			sub_build_key_first[k] = buffer::YaapSharedSegmentResolve(
				ctx.dsa, key_writers[k].arena_dp, key_writers[k].first)->self_dp;
		else
			sub_build_key_first[k] = InvalidDsaPointer;
		if (!build->build_rows_use_keys) {
			seal_and_spill_writer(row_writers[k]);
			if (row_writers[k].first.IsValid())
				sub_build_row_first[k] = buffer::YaapSharedSegmentResolve(
					ctx.dsa, row_writers[k].arena_dp, row_writers[k].first)->self_dp;
			else
				sub_build_row_first[k] = InvalidDsaPointer;
		} else {
			sub_build_row_first[k] = sub_build_key_first[k];
		}
		if (sub_build_rows[k] > max_sub_build_rows)
			max_sub_build_rows = sub_build_rows[k];
	}

	/* Detect unbreakable skew: if all rows landed in a single sub-bucket,
	 * further hashing cannot shrink the partition. */
	if (total_build_rows > 0 && max_sub_build_rows == total_build_rows) {
		for (uint32_t k = 0; k < kRepartitionFanout; ++k)
			RetireSubPartitionBuild(ctx, build, sub_build_key_first[k], sub_build_row_first[k]);
		elog(ERROR, "pg_yaap: hash join build partition exceeds memory_limit due to extreme key skew (%llu identical-hash rows)",
			(unsigned long long) total_build_rows);
	}

	/* 2. Repartition probe segments into matching kRepartitionFanout sub-chains. */
	buffer::YaapSegmentedTdc probe_writers[kRepartitionFanout]{};
	uint64_t sub_probe_rows[kRepartitionFanout]{};
	auto scratch_chunk = std::make_unique<PipelineChunk>();

	auto split_probe_chain = [&](dsa_pointer probe_first_dp) {
		StreamingChainReader pr;
		pr.next_dp = probe_first_dp;
		uint32_t checks = 0;
		while (advance_reader(pr, p->arena_dp)) {
			if ((checks++ & 1023u) == 0) CHECK_FOR_INTERRUPTS();
			const uint8_t *prow = TupleDataCollectionGetRowConst(pr.tdc, pr.row++);
			scratch_chunk->reset();
			Gather(probe_layout, pr.tdc, prow, *scratch_chunk, 0);
			if (probe_layout->validity_width == 0) {
				for (uint16_t i = 0; i < probe_layout->column_count; ++i) {
					const uint16_t slot = probe_layout->columns[i].src_col_idx;
					scratch_chunk->set_row_null(slot, 0, prow[p->null_offset + i] != 0);
				}
			}
			scratch_chunk->count = 1;
			const uint64_t hash = HashGroup(probe_key_layout, *scratch_chunk, 0);
			const uint32_t sub = RepartitionSubBucket(hash, new_depth);
			TupleDataCollection *dst_ptdc = nullptr;
			uint8_t *dst_prow = nullptr;
			const uint32_t pheap = RequiredHeapBytesForTdcRow(probe_layout, prow);
			append_with_spill(probe_writers, sub, p->arena_dp, p->layout_dp,
				probe_layout, probe_seg_rows, pheap, "hash join repartition probe rows",
				&dst_ptdc, &dst_prow);
			CopyTdcRow(probe_layout, pr.tdc, prow, dst_ptdc, dst_prow);
			if (probe_layout->validity_width == 0 && probe_layout->column_count > 0)
				std::memcpy(dst_prow + p->null_offset, prow + p->null_offset, probe_layout->column_count);
			++sub_probe_rows[sub];
		}
		close_reader(pr, p->arena_dp);
	};

	if (from_top_level) {
		auto *chains = Chains(ctx, p);
		for (uint32_t s = 0; s < p->slots; ++s) {
			auto &chain = chains[s * p->partitions + root_part];
			if (DsaPointerIsValid(chain.first)) {
				split_probe_chain(chain.first);
				chain.first = InvalidDsaPointer;
				chain.rows = 0;
			}
		}
	} else {
		if (DsaPointerIsValid(parent_item->probe_first_dp))
			split_probe_chain(parent_item->probe_first_dp);
	}

	const bool needs_unmatched_build = HashJoinNeedsUnmatchedBuildRows(join.join_mode());
	const bool preserves_unmatched_probe =
		join.join_mode() == HashJoinMatchMode::LEFT ||
		join.join_mode() == HashJoinMatchMode::SINGLE ||
		join.join_mode() == HashJoinMatchMode::FULL ||
		join.join_mode() == HashJoinMatchMode::ANTI ||
		join.join_mode() == HashJoinMatchMode::MARK ||
		join.join_mode() == HashJoinMatchMode::MARK_FILTER_NOT;

	uint32_t pushed = 0;
	for (uint32_t k = 0; k < kRepartitionFanout; ++k) {
		seal_and_spill_writer(probe_writers[k]);
		dsa_pointer probe_first = probe_writers[k].first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, probe_writers[k].arena_dp, probe_writers[k].first)->self_dp
			: InvalidDsaPointer;
		if (sub_build_rows[k] == 0 && !preserves_unmatched_probe) {
			if (DsaPointerIsValid(probe_first))
				RetireSegmentChain(ctx, p->arena_dp, probe_first);
			RetireSubPartitionBuild(ctx, build, sub_build_key_first[k], sub_build_row_first[k]);
			continue;
		}
		if (sub_probe_rows[k] == 0 && !needs_unmatched_build) {
			RetireSubPartitionBuild(ctx, build, sub_build_key_first[k], sub_build_row_first[k]);
			continue;
		}
		p->sub_stack[p->sub_stack_size++] = SubPartitionItem{
			root_part,
			new_depth,
			sub_build_rows[k],
			0,
			sub_probe_rows[k],
			sub_build_key_first[k],
			sub_build_row_first[k],
			probe_first
		};
		++pushed;
	}
	elog(DEBUG1,
		 "pg_yaap: hash join recursive repartition part=%u depth=%u build_rows=%llu -> %u sub-partitions",
		 root_part, new_depth, (unsigned long long) total_build_rows, pushed);
}

dsa_pointer CreateDeferredBatch(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p) {
	auto *build = BuildPayload(ctx, join);
	auto hard_admission_budget = [&]() -> uint64_t {
		return AdmissionBudget(ctx, p, /*hard_mode=*/true);
	};
	auto evict_all_unused = [&]() {
		while (join.EvictUnusedBuildSegment(ctx, buffer::YaapSegmentHandle{})) {}
		if (ctx.control != nullptr && DsaPointerIsValid(p->arena_dp)) {
			auto *budget = Budget(ctx);
			while (buffer::YaapSharedSegmentArenaEvictPublished(
				ctx.dsa, budget, p->arena_dp,
				&ctx.control->spill_fileset, ctx.mcxt, 1u) > 0) {}
		}
	};
	for (;;) {
		/* First drain any recursively repartitioned sub-partitions (DFS order). */
		if (p->sub_stack_size > 0) {
			SubPartitionItem item = p->sub_stack[--p->sub_stack_size];
			const uint64_t footprint = BatchFootprint(
				DescribeSubPartitionBatch(ctx, join, build, item));
			if (footprint > hard_admission_budget())
				evict_all_unused();
			if (footprint <= hard_admission_budget())
				return CreateSubPartitionBatch(ctx, join, build, p, item);
			RepartitionAndPushSubItems(ctx, join, build, p,
				item.root_part, item.depth + 1u, false, &item);
			continue;
		}
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		const uint64_t candidates = all & ~p->completed_mask;
		if (candidates == 0) return InvalidDsaPointer;
		uint64_t mask = ChooseBatch(ctx, join, build, candidates, AdmissionBudget(ctx, p));
		if (mask == 0) {
			evict_all_unused();
			const uint64_t hard_available = hard_admission_budget();
			uint32_t first_candidate = UINT32_MAX;
			for (uint32_t part = 0; part < p->partitions; ++part) {
				if (((candidates >> part) & 1u) == 0) continue;
				if (first_candidate == UINT32_MAX) first_candidate = part;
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
			if ((mask >> part) & 1u) pairs[part].state = 0;
		return CreateBatch(ctx, join, build, mask);
	}
}

enum class PairClaimResult { CLAIMED, EXHAUSTED };

PairClaimResult ClaimPair(ExecCtx &ctx, ExecHashJoin &join, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	auto *p = global.payload;
	auto *pairs = Pairs(ctx, p);
	if (!DsaPointerIsValid(p->current_batch_dp)) return PairClaimResult::EXHAUSTED;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, p->current_batch_dp));
	local.batch_dp = p->current_batch_dp;
	uint32_t chosen = UINT32_MAX;
	uint32_t chosen_slot = 0;
	auto *chains = Chains(ctx, p);
	SpinLockAcquire(&p->mutex);
	for (uint32_t i = 0; i < p->partitions; ++i) {
		if (((batch->partition_mask >> i) & 1u) == 0 || pairs[i].state == 2) continue;
		auto &pair = pairs[i];
		while (pair.next_slot < p->slots &&
			!DsaPointerIsValid(chains[pair.next_slot * p->partitions + i].first)) ++pair.next_slot;
		if (pair.next_slot == p->slots) {
			if (pair.active_chains == 0) pair.state = 2;
			continue;
		}
		chosen = i;
		chosen_slot = pair.next_slot++;
		pair.state = 1;
		++pair.active_chains;
		++p->active_pairs;
		break;
	}
	SpinLockRelease(&p->mutex);
	if (chosen == UINT32_MAX) return PairClaimResult::EXHAUSTED;
	local.partition = chosen;
	/* Producer chains are disjoint immutable probe input. Many workers may
	 * read the same batch table while each owns exactly one probe chain. */
	local.slot = chosen_slot;
	local.slot_end = chosen_slot + 1;
	local.prefetch_cursor = chains[chosen_slot * p->partitions + chosen].first;
	local.prefetch_head = local.prefetch_count = 0;
	local.prefetch_bytes = 0;
	local.segment = InvalidDsaPointer;
	local.row = 0;
	if (!local.chunk)
		local.chunk = std::make_unique<PipelineChunk>();
	local.join_state = join.GetOperatorState(ctx);
	join.SetProbeBatch(*local.join_state, p->current_batch_dp);
	return PairClaimResult::CLAIMED;
}

void PrefetchProbeWindow(ExecCtx &ctx, ProbeSourceLocal &local) {
	/* This cursor belongs to one producer chain of a selected batch partition.
	 * Do not prefetch another partition or reload/pin DSM ahead of demand. */
	while (local.prefetch_count < ProbeSourceLocal::kPrefetchSegments &&
		DsaPointerIsValid(local.prefetch_cursor)) {
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, local.prefetch_cursor));
		const uint64_t bytes = segment->spill_extent.bytes;
		const bool advise = pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED) &&
			bytes > 0 && bytes <= ProbeSourceLocal::kPrefetchBytes;
		if (advise && bytes > ProbeSourceLocal::kPrefetchBytes - local.prefetch_bytes) break;
		uint64_t charged = 0;
		if (advise) {
			charged = bytes; /* Bound requests even when the OS rejects a hint. */
			(void) local.spill.PrefetchBlock(segment->spill_extent);
		}
		const uint32_t slot = (local.prefetch_head + local.prefetch_count) % ProbeSourceLocal::kPrefetchSegments;
		local.prefetch_charges[slot] = charged;
		local.prefetch_bytes += charged;
		++local.prefetch_count;
		local.prefetch_cursor = segment->chain_next_dp;
	}
}

bool ReadProbeChunk(ExecCtx &ctx, ExecHashJoin &join, ProbeSourceGlobal &global, ProbeSourceLocal &local) {
	auto *p = global.payload;
	auto *chains = Chains(ctx, p);
	local.chunk->reset();
	while (local.chunk->count < PIPELINE_DEFAULT_CHUNK_SIZE && local.slot < local.slot_end) {
		auto &chain = chains[local.slot * p->partitions + local.partition];
		if (!DsaPointerIsValid(local.segment)) {
			local.segment = chain.first;
			local.row = 0;
			if (!DsaPointerIsValid(local.segment)) { ++local.slot; continue; }
		}
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, local.segment));
		if (!local.probe_lease.IsValid()) {
			PrefetchProbeWindow(ctx, local);
			Acquire(ctx, join, global.payload->arena_dp, segment, local.spill, &local.probe_lease);
		}
		auto *tdc = static_cast<const TupleDataCollection *>(local.probe_lease.data);
		if (local.row == pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&tdc->row_count))) {
			const dsa_pointer next = segment->chain_next_dp;
			const auto handle = local.probe_lease.handle;
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, global.payload->arena_dp, &local.probe_lease);
			Retire(ctx, global.payload->arena_dp, handle);
			if (local.prefetch_count != 0) {
				local.prefetch_bytes -= local.prefetch_charges[local.prefetch_head];
				local.prefetch_head = (local.prefetch_head + 1) % ProbeSourceLocal::kPrefetchSegments;
				--local.prefetch_count;
			}
			chain.first = next;
			local.segment = next;
			local.row = 0;
			if (!DsaPointerIsValid(next)) ++local.slot;
			continue;
		}
		const uint8_t *row = TupleDataCollectionGetRowConst(tdc, local.row++);
		const uint16_t out_row = local.chunk->count;
		Gather(global.layout, tdc, row, *local.chunk, out_row);
		if (global.layout->validity_width == 0) {
			for (uint16_t i = 0; i < global.layout->column_count; ++i) {
				const uint16_t slot = global.layout->columns[i].src_col_idx;
				local.chunk->set_row_null(slot, out_row, row[p->null_offset + i] != 0);
			}
		}
		++local.chunk->count;
	}
	return local.chunk->count != 0;
}

void PinBatchSegments(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p,
                      dsa_pointer build_arena_dp, dsa_pointer dp) {
	if (!DsaPointerIsValid(dp) || !HybridLive(ctx, p)) return;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	if (batch->segment_count == 0) return;
	auto *segments = static_cast<HashJoinBatchSegment *>(dsa_get_address(ctx.dsa, batch->segments_dp));
	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	while (HybridLive(ctx, p)) {
		const uint32_t idx = pg_atomic_fetch_add_u32(&batch->next_pin, 1);
		if (idx >= batch->segment_count) break;
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
			dsa_get_address(ctx.dsa, segments[idx].descriptor_dp));
		buffer::YaapSharedSegmentReadLease lease;
		Acquire(ctx, join, build_arena_dp, segment, spill, &lease, p->arena_dp);
		if (segment->generation != segments[idx].generation ||
			!DsaPointerIsValid(segment->payload_dp) ||
			pg_atomic_read_u32(&segment->readers) == 0) {
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, build_arena_dp, &lease);
			elog(ERROR, "pg_yaap: batch segment is not pinned before build");
		}
		/* Batch owns this single read pin until DestroyBatch releases it. */
		segments[idx].payload_dp = segment->payload_dp;
		pg_write_barrier();
	}
}

void BuildBatchPartitions(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p, dsa_pointer dp) {
	if (!DsaPointerIsValid(dp) || !HybridLive(ctx, p)) return;
	auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, dp));
	while (HybridLive(ctx, p)) {
		const uint32_t part = pg_atomic_fetch_add_u32(&batch->next_partition, 1);
		if (part >= p->partitions) break;
		if (((batch->partition_mask >> part) & 1u) == 0) continue;
		join.BuildBatchPartition(ctx, dp, part);
	}
}

buffer::YaapSpillStore *EnsureProbeLocalSpillStore(ExecCtx &ctx, ProbeWriterLocal &local) {
	if (ctx.control == nullptr)
		return nullptr;
	if (!local.spill_store) {
		local.spill_store = std::make_unique<buffer::YaapSpillStore>(ctx.mcxt);
		local.spill_store->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	return local.spill_store.get();
}

void AppendDeferredProbeRows(ExecCtx &ctx,
                             const ProbeWriterGlobal &global,
                             ProbeWriterLocal &local,
                             PipelineChunk &in) {
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, global.payload->arena_dp);
	const uint32_t tail_limit = std::max<uint32_t>(1, std::min<uint64_t>(global.payload->partitions,
		Budget(ctx)->hard_limit / (static_cast<uint64_t>(global.payload->slots) * arena->segment_size * 8u)));
	const uint64_t allocation_headroom = std::max<uint64_t>(
		static_cast<uint64_t>(global.payload->slots) *
			(arena->segment_size + sizeof(buffer::YaapSharedSegmentDesc)) * 2u,
		4u * 1024u * 1024u);
	const uint16_t item_count = local.selected ? local.selection_count : in.logical_count();
	if (!local.selected && item_count > 0) {
		if (in.has_any_dictionary()) in.materialize_dictionaries();
		if (in.has_any_constant()) in.materialize_constants();
	}
	uint64_t batch_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
	const bool use_batch_hashes = (!local.selected && item_count > 0);
	if (use_batch_hashes)
		HashGroupBatchLogical(global.keys, in, batch_hashes);
	for (uint16_t item = 0; item < item_count; ++item) {
		const uint16_t row_idx = local.selected ? local.selection[item] : in.physical_row(item);
		if ((item & 1023u) == 0) CHECK_FOR_INTERRUPTS();
		const uint64_t hash = use_batch_hashes
			? batch_hashes[item]
			: HashGroup(global.keys, in, row_idx);
		const uint32_t part = Partition(hash, global.build);
		auto &writer = local.writers[part];
		if (!DsaPointerIsValid(writer.arena_dp)) {
			uint32_t capacity = 8192;
			while (capacity > 1 && offsetof(TupleDataCollection, rows) +
				static_cast<uint64_t>(capacity) * global.layout->row_width +
				TupleDataCollectionDefaultHeapCapacity(global.layout, capacity) > arena->segment_size)
				capacity /= 2;
			buffer::YaapSegmentedTdcInit(&writer, global.payload->arena_dp,
				global.payload->layout_dp, local.slot, global.layout->row_width, capacity,
				TupleDataCollectionDefaultHeapCapacity(global.layout, capacity), global.build->owner_tag,
				"hash join radix probe input");
		}
		const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row_idx);
		if (writer.active.IsValid()) {
			auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
			if (pg_atomic_read_u32(&segment->state) == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL)) {
				auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, segment->payload_dp));
				if (!TupleDataCollectionHasSpaceForAppend(tdc, heap)) {
					buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
					Spill(ctx, writer.arena_dp, segment, *EnsureProbeLocalSpillStore(ctx, local));
					--local.active_tails;
				}
			}
		}
		const bool needs_segment = !writer.active.IsValid() ||
			pg_atomic_read_u32(&buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active)->state) !=
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL);
		while (needs_segment && HashJoinProbeShouldSpillTail(local.active_tails, tail_limit,
			buffer::YaapBufferResidentBytes(Budget(ctx)), Budget(ctx)->hard_limit, allocation_headroom)) {
			uint32_t oldest = UINT32_MAX;
			for (uint32_t i = 0; i < local.writers.size(); ++i) {
				const auto &candidate = local.writers[i];
				if (!candidate.active.IsValid()) continue;
				auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, candidate.arena_dp, candidate.active);
				if (pg_atomic_read_u32(&segment->state) != static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL)) continue;
				if (oldest == UINT32_MAX || local.last_used[i] < local.last_used[oldest]) oldest = i;
			}
			if (oldest == UINT32_MAX) elog(ERROR, "pg_yaap: probe tail accounting mismatch");
			auto &victim = local.writers[oldest];
			auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, victim.arena_dp, victim.active);
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &victim);
			Spill(ctx, victim.arena_dp, segment, *EnsureProbeLocalSpillStore(ctx, local));
			--local.active_tails;
		}
		if (needs_segment && ctx.control != nullptr) {
			auto *budget = Budget(ctx);
			if (buffer::YaapBufferResidentBytes(budget) + allocation_headroom > budget->hard_limit) {
				uint64_t freed = 0;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, budget, ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom);
				if (freed < allocation_headroom && DsaPointerIsValid(ctx.control->shared_segment_arena_root))
					freed += buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, budget, ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom - freed);
				if (freed < allocation_headroom && DsaPointerIsValid(writer.arena_dp))
					(void) buffer::YaapSharedSegmentArenaEvictPublished(
						ctx.dsa, budget, writer.arena_dp,
						&ctx.control->spill_fileset, ctx.mcxt, allocation_headroom - freed);
			}
		}
		buffer::YaapSegmentedRowHandle handle;
		TupleDataCollection *tdc = nullptr;
		uint8_t *row = nullptr;
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, Budget(ctx), &writer, heap, &handle, &tdc, &row))
			elog(ERROR, "pg_yaap: probe partition append failed");
		if (needs_segment) ++local.active_tails;
		local.last_used[part] = ++local.clock;
		ScatterGroupOnly(global.layout, tdc, row, in, row_idx);
		if (global.layout->validity_width == 0) {
			for (uint16_t i = 0; i < global.layout->column_count; ++i) {
				const uint16_t slot = global.layout->columns[i].src_col_idx;
				row[global.payload->null_offset + i] = in.is_null(slot, row_idx) ? 1 : 0;
			}
		}
	}
}

void PublishLocalDeferredProbeChains(ExecCtx &ctx,
                                     const ProbeWriterGlobal &global,
                                     ProbeWriterLocal &local) {
	auto *chains = Chains(ctx, global.payload);
	for (uint32_t part = 0; part < global.payload->partitions; ++part) {
		auto &writer = local.writers[part];
		if (!writer.first.IsValid()) continue;
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
		auto *active_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.active);
		Spill(ctx, writer.arena_dp, active_seg, *EnsureProbeLocalSpillStore(ctx, local));
		auto *first_seg = buffer::YaapSharedSegmentResolve(ctx.dsa, writer.arena_dp, writer.first);
		auto &chain = chains[local.slot * global.payload->partitions + part];
		if (DsaPointerIsValid(chain.first))
			active_seg->chain_next_dp = chain.first;
		chain.first = first_seg->self_dp;
		chain.rows += writer.row_count;
		writer = buffer::YaapSegmentedTdc{};
	}
	if (local.spill_store)
		local.spill_store->Close();
}

struct FusedJoinProbePairPlan {
	ExecHashJoin *paired_join1 = nullptr;
	bool checked = false;
	bool eligible = false;
	bool mid_active = false;
	PgVector<HashJoinResolvedOutputColumn> mid_required_cols;
	PgVector<HashJoinResolvedOutputColumn> fused_left_and_r0_cols;
	PgVector<HashJoinResolvedOutputColumn> fused_r1_cols;
	std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> mid_left_phys{};
	std::array<const uint8_t *, PIPELINE_DEFAULT_CHUNK_SIZE> mid_r0_rows{};
	std::array<const TupleDataCollection *, PIPELINE_DEFAULT_CHUNK_SIZE> mid_r0_tdcs{};
};

/* Process-private state; only the POD ProbePayload is shared across workers. */
struct HybridProbeState final : OperatorState {
	ProbePayload *payload;
	buffer::YaapBufferSharedState *buffer_budget;
	ProbeWriterGlobal writer_global;
	ProbeWriterLocal writer_local;
	std::unique_ptr<OperatorState> stream_join;
	std::unique_ptr<PipelineChunk> stream_chunk;
	std::unique_ptr<FusedJoinProbePairPlan> fused_pair;
	PipelineChunk *stream_input = nullptr;
	uint64_t chunk_charged_bytes = 0;
	bool have_stream_input = false;
	bool eof_published = false;

	HybridProbeState(ExecCtx &ctx, ExecHashJoin &join, HashJoinSharedPayload *build, ProbePayload *p)
		: payload(p)
		, buffer_budget(Budget(ctx))
		, writer_local(ctx, p->partitions) {
		writer_global.payload = p;
		writer_global.build = build;
		writer_global.layout = static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, p->layout_dp));
		writer_global.keys = join.left_key_layout();
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		if (p->initial_mask != 0 && p->initial_mask != all) {
			const uint64_t need = sizeof(PipelineChunk);
			RuntimeAcquireExternalBytes(ctx, need, "hybrid input chunk");
			chunk_charged_bytes = need;
			stream_chunk = std::make_unique<PipelineChunk>();
		}
	}
	~HybridProbeState() override {
		buffer::YaapBufferReleaseExternalBytes(buffer_budget, chunk_charged_bytes);
	}
};

void CopyHybridInputRow(ExecCtx &ctx, ExecHashJoin &join, HybridProbeState &state,
                        const TupleDataLayout *layout, const PipelineChunk &in,
                        uint16_t row, PipelineChunk &out) {
	const uint16_t dst = out.count;
	for (uint16_t i = 0; i < layout->column_count; ++i) {
		const auto &col = layout->columns[i];
		const uint16_t slot = col.src_col_idx;
		const bool row_is_null = in.is_null(slot, row);
		out.set_row_null(slot, dst, row_is_null);
		switch (col.kind) {
			case TdcColumnKind::UINT8:   out.uint8_col(slot)[dst] = in.get_uint8(slot, row); break;
			case TdcColumnKind::INT16:   out.int16_col(slot)[dst] = in.get_int16(slot, row); break;
			case TdcColumnKind::INT32:   out.int32_col(slot)[dst] = in.get_int32(slot, row); break;
			case TdcColumnKind::UINT32:  out.uint32_col(slot)[dst] = in.get_uint32(slot, row); break;
			case TdcColumnKind::INT64:   out.int64_col(slot)[dst] = in.get_int64(slot, row); break;
			case TdcColumnKind::INT128:  out.int128_col(slot)[dst] = in.get_int128(slot, row); break;
			case TdcColumnKind::FLOAT32: out.float32_col(slot)[dst] = in.get_float32(slot, row); break;
			case TdcColumnKind::FLOAT64: out.double_col(slot)[dst] = in.get_double(slot, row); break;
			case TdcColumnKind::STRING_REF:
				if (row_is_null) out.string_col(slot)[dst] = VecStringRef::MakeEmpty();
				else {
					const auto ref = in.get_string_ref(slot, row);
					if (!ref.is_inline()) {
						const uint64_t charge = static_cast<uint64_t>(ref.len);
						(void) join;
						RuntimeAcquireExternalBytes(ctx, charge, "hybrid string chunk");
						state.chunk_charged_bytes += charge;
					}
					out.string_col(slot)[dst] = out.store_column_string_bytes(slot, in.get_string_ptr(slot, row), ref.len);
				}
				break;
		}
	}
	++out.count;
}

void ConsumeProbePayloadImpl(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p) {
	if (p == nullptr || p->consumed)
		return;
	if (p->hybrid && pg_atomic_read_u32(&p->abandoned) == 0 &&
		(p->stage_phase != HybridStagePhase::COMPLETE || p->active_pairs != 0))
		elog(ERROR, "pg_yaap: hybrid hash join cleanup before complete drain");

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
		if (cur_batch != nullptr && cur_batch->charged_bytes != 0 && cur_batch->is_subpartition != 0) {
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
				Retire(ctx, p->arena_dp, handle);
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
		buffer::YaapSharedSegmentArenaDestroy(ctx.dsa, Budget(ctx), p->arena_dp);
		p->arena_dp = InvalidDsaPointer;
	}
}

void ExecuteBuildPrepInitInWorker(ExecCtx &ctx, ExecHashJoin &join) {
	if (PayloadFromJoin(ctx, join) != nullptr)
		return;
	auto *build = BuildPayload(ctx, join);
	if (build == nullptr || !build->finalized)
		elog(ERROR, "pg_yaap: hybrid build prep ran before build finalize completed");
	if (!build->direct_segmented_build || build->build_partition_count <= 1)
		elog(ERROR, "pg_yaap: hybrid hash join requires a radix-segmented equality-key build");

	const dsa_pointer dp = dsa_allocate0(ctx.dsa, sizeof(ProbePayload));
	auto *p = static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp));
	SpinLockInit(&p->mutex);
	p->slots = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx));
	p->partitions = build->build_partition_count;
	if (p->partitions > 64)
		elog(ERROR, "pg_yaap: invalid hybrid hash join partition count %u", p->partitions);

	const uint64_t tail_page_budget = Budget(ctx)->hard_limit /
		(static_cast<uint64_t>(p->slots) * p->partitions * 8u);
	uint32_t page_bytes = p->partitions <= 8 ? (256u * 1024u) : (1024u * 1024u);
	while (page_bytes > 16u * 1024u && page_bytes > tail_page_budget)
		page_bytes /= 2;
	const uint32_t arena_id = pg_atomic_fetch_add_u32(&ctx.control->next_partition_probe_arena_id, 1);
	if (arena_id < 3)
		elog(ERROR, "pg_yaap: probe arena identifier overflow");
	p->arena_dp = buffer::YaapSharedSegmentArenaCreate(ctx.dsa, Budget(ctx), arena_id, page_bytes);
	p->chains_dp = dsa_allocate0(ctx.dsa, sizeof(ProbeChain) * p->slots * p->partitions);
	p->pairs_dp = dsa_allocate0(ctx.dsa, sizeof(ProbePair) * p->partitions);
	const TupleDataLayout *input_layout = join.left_payload_layout();
	p->layout_dp = CloneTupleDataLayoutInDsa(input_layout, ctx.dsa);
	auto *layout = static_cast<TupleDataLayout *>(dsa_get_address(ctx.dsa, p->layout_dp));
	if (layout->validity_width == 0) {
		p->null_offset = layout->row_width;
		layout->row_width += (static_cast<uint32_t>(layout->column_count) + 7u) & ~7u;
	} else {
		p->null_offset = 0;
	}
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

void PrepareNextDeferredBatchInWorker(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p) {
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
		const bool is_sub = (prev_batch->is_subpartition != 0);
		const dsa_pointer sub_key_first = prev_batch->sub_build_key_first_dp;
		const dsa_pointer sub_row_first = prev_batch->sub_build_row_first_dp;
		DestroyBatch(ctx, build->segment_arena_dp, p->current_batch_dp);
		p->current_batch_dp = InvalidDsaPointer;
		if (is_sub) {
			RetireSubPartitionBuild(ctx, build, sub_key_first, sub_row_first);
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

} // namespace

/* ----------------------------------------------------------------
 * Role 1: Build Prep helpers (O(1) scheduler planning + worker-task execution)
 * ---------------------------------------------------------------- */

OperatorWorkBatchPlan
PlanHashJoinBuildPrepWork(ExecCtx &ctx, ExecHashJoin &join, uint32_t max_workers) {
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
			static_cast<uint32_t>(__builtin_popcountll(batch->partition_mask));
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
                                 uint32_t partition_id) {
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
ReleaseHashJoinProbePayloadAtQueryEnd(ExecCtx &ctx, ExecHashJoin &join) {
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
			ConsumeProbePayloadImpl(ctx, join, p);
		}
		if (DsaPointerIsValid(p->chains_dp)) {
			dsa_free(ctx.dsa, p->chains_dp);
			p->chains_dp = InvalidDsaPointer;
		}
		if (DsaPointerIsValid(p->pairs_dp)) {
			dsa_free(ctx.dsa, p->pairs_dp);
			p->pairs_dp = InvalidDsaPointer;
		}
		if (DsaPointerIsValid(p->layout_dp)) {
			dsa_free(ctx.dsa, p->layout_dp);
			p->layout_dp = InvalidDsaPointer;
		}
	}
	StoreProbePayloadDp(join.secondary_channel(), InvalidDsaPointer);
	dsa_free(ctx.dsa, dp);
}

/* ----------------------------------------------------------------
 * Role 2: ExecHashJoinProbe (Pure Streaming Probe Mid-Operator)
 * ---------------------------------------------------------------- */

int ExecHashJoinProbe::MaxThreads(ExecCtx &ctx) const {
	return join_->MaxThreads(ctx);
}

std::unique_ptr<OperatorState> ExecHashJoinProbe::GetOperatorState(ExecCtx &ctx) {
	auto *p = PayloadFromOp(ctx, *this);
	auto *build = BuildPayload(ctx, *join_);
	if (p == nullptr || !p->hybrid || build == nullptr || !build->finalized)
		elog(ERROR, "pg_yaap: hybrid hash join probe ran before build preparation completed");
	auto state = std::make_unique<HybridProbeState>(ctx, *join_, build, p);
	state->stream_join = join_->GetOperatorState(ctx);
	if (DsaPointerIsValid(p->initial_batch_dp))
		join_->SetProbeBatch(*state->stream_join, p->initial_batch_dp);
	return state;
}

OperatorResultType ExecHashJoinProbe::Execute(ExecCtx &ctx, PipelineChunk &in,
                                              PipelineChunk &out, OperatorState &op_state) {
	auto &state = static_cast<HybridProbeState &>(op_state);
	auto *p = state.payload;
	if (!HybridLive(ctx, p))
		return OperatorResultType::FINISHED;
	OperatorResultType result = OperatorResultType::NEED_MORE_INPUT;
	if (!state.have_stream_input) {
		const uint16_t in_logical = in.logical_count();
		if (in_logical == 0) {
			out.reset();
			return OperatorResultType::NEED_MORE_INPUT;
		}
		auto &global = state.writer_global;
		auto &local = state.writer_local;
		const uint64_t all = p->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p->partitions) - 1;
		uint16_t direct_rows = 0;
		local.selection_count = 0;
		if (p->initial_mask == all) {
			/* All partitions fit: probe the original input (preserving any
			 * lazy SelectionVector, Dictionary, or Constant vectors). */
			state.stream_input = &in;
			direct_rows = in_logical;
		} else {
			if (in.has_any_dictionary()) in.materialize_dictionaries();
			if (in.has_any_constant()) in.materialize_constants();
			if (p->initial_mask == 0) {
				state.stream_input = nullptr;
				for (uint16_t lrow = 0; lrow < in_logical; ++lrow)
					local.selection[local.selection_count++] = in.physical_row(lrow);
			} else {
				state.stream_chunk->reset();
				uint64_t batch_hashes[PIPELINE_DEFAULT_CHUNK_SIZE];
				HashGroupBatchLogical(global.keys, in, batch_hashes);
				for (uint16_t lrow = 0; lrow < in_logical; ++lrow) {
					const uint16_t prow = in.physical_row(lrow);
					if ((lrow & 1023u) == 0) CHECK_FOR_INTERRUPTS();
					const uint32_t part = Partition(batch_hashes[lrow], global.build);
					if ((p->initial_mask >> part) & 1u)
						CopyHybridInputRow(ctx, *join_, state, global.layout, in, prow, *state.stream_chunk);
					else
						local.selection[local.selection_count++] = prow;
				}
				state.stream_input = state.stream_chunk.get();
				direct_rows = state.stream_chunk->count;
			}
		}
		if (local.selection_count != 0) {
			local.selected = true;
			AppendDeferredProbeRows(ctx, global, local, in);
			local.selected = false;
		}
		state.have_stream_input = direct_rows != 0;
	}
	if (state.have_stream_input) {
		result = join_->Execute(ctx, *state.stream_input, out, *state.stream_join);
		if (result == OperatorResultType::NEED_MORE_INPUT)
			state.have_stream_input = false;
	}
	return result;
}

OperatorResultType ExecHashJoinProbe::FinalExecute(ExecCtx &ctx, PipelineChunk &out,
                                                   OperatorState &op_state) {
	(void) out;
	auto &state = static_cast<HybridProbeState &>(op_state);
	auto *p = state.payload;
	if (!HybridLive(ctx, p))
		return OperatorResultType::FINISHED;
	if (!state.eof_published) {
		if (state.have_stream_input)
			elog(ERROR, "pg_yaap: hybrid EOF reached with resumable output pending");
		PublishLocalDeferredProbeChains(ctx, state.writer_global, state.writer_local);
		state.stream_join.reset();
		state.stream_chunk.reset();
		state.stream_input = nullptr;
		buffer::YaapBufferReleaseExternalBytes(state.buffer_budget, state.chunk_charged_bytes);
		state.chunk_charged_bytes = 0;
		state.eof_published = true;
	}
	return OperatorResultType::NEED_MORE_INPUT;
}

void ExecHashJoinProbe::ReleaseAtQueryEnd(ExecCtx &ctx) {
	ReleaseHashJoinProbePayloadAtQueryEnd(ctx, *join_);
	join_->ReleaseBuildPayloadAtQueryEnd(ctx);
}

bool
TryExecuteFusedJoinProbePair(ExecCtx &ctx,
                             ExecHashJoinProbe &probe0,
                             OperatorState &op_state0,
                             ExecHashJoinProbe &probe1,
                             OperatorState &op_state1,
                             PipelineChunk &in,
                             PipelineChunk &mid_scratch,
                             PipelineChunk &out1,
                             uint64_t *out_op0_rows,
                             bool *out_drained,
                             OperatorResultType *out_result)
{
	auto &state0 = static_cast<HybridProbeState &>(op_state0);
	auto &state1 = static_cast<HybridProbeState &>(op_state1);
	auto *p0 = state0.payload;
	auto *p1 = state1.payload;
	if (p0 == nullptr || p1 == nullptr ||
		state0.stream_join == nullptr || state1.stream_join == nullptr)
		return false;

	if (!HybridLive(ctx, p0) || !HybridLive(ctx, p1))
	{
		if (state0.fused_pair)
			state0.fused_pair->mid_active = false;
		state0.have_stream_input = false;
		state1.have_stream_input = false;
		*out_op0_rows = 0;
		*out_drained = true;
		*out_result = OperatorResultType::FINISHED;
		return true;
	}

	const uint64_t all0 = p0->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p0->partitions) - 1u;
	const uint64_t all1 = p1->partitions == 64 ? UINT64_MAX : (UINT64_C(1) << p1->partitions) - 1u;
	if (p0->initial_mask != all0 || p1->initial_mask != all1 ||
		!DsaPointerIsValid(p0->initial_batch_dp) || !DsaPointerIsValid(p1->initial_batch_dp))
		return false;

	ExecHashJoin &join0 = probe0.join();
	ExecHashJoin &join1 = probe1.join();
	HashJoinProbeCursorState *cursor0 = nullptr;
	HashJoinProbeCursorState *cursor1 = nullptr;
	const HashJoinFastProbeState *fp0 = join0.PrepareBatchFastProbe(ctx, *state0.stream_join, &cursor0);
	const HashJoinFastProbeState *fp1 = join1.PrepareBatchFastProbe(ctx, *state1.stream_join, &cursor1);
	if (fp0 == nullptr || fp1 == nullptr || cursor0 == nullptr || cursor1 == nullptr)
		return false;

	if (!state0.fused_pair || state0.fused_pair->paired_join1 != &join1)
	{
		state0.fused_pair = std::make_unique<FusedJoinProbePairPlan>();
		state0.fused_pair->paired_join1 = &join1;
	}
	FusedJoinProbePairPlan &fp = *state0.fused_pair;

	if (!fp.checked)
	{
		fp.checked = true;
		fp.eligible = false;

		auto find_res0_by_out_slot = [&](uint16_t slot) -> const HashJoinResolvedOutputColumn * {
			for (uint16_t i = 0; i < fp0->output_column_count; ++i)
			{
				const auto &c0 = fp0->resolved_output_columns[i];
				if (c0.is_valid() && c0.output_chunk_slot == slot &&
					(c0.side == HashJoinOutputSide::LEFT || c0.side == HashJoinOutputSide::RIGHT))
					return &c0;
			}
			return nullptr;
		};

		bool plan_ok = true;
		uint16_t req_mid_slots[8]{};
		uint16_t n_req_mid = 0;
		auto add_req_mid_slot = [&](uint16_t slot) -> bool {
			if (slot >= kDataChunkMaxSlots)
				return false;
			for (uint16_t i = 0; i < n_req_mid; ++i)
			{
				if (req_mid_slots[i] == slot)
					return true;
			}
			if (n_req_mid >= 4u)
				return false;
			req_mid_slots[n_req_mid++] = slot;
			return true;
		};

		const TupleDataLayout *lk1 = join1.left_key_layout();
		if (lk1 == nullptr || lk1->column_count == 0)
		{
			plan_ok = false;
		}
		else
		{
			for (uint16_t k = 0; k < lk1->column_count; ++k)
			{
				if (lk1->columns[k].kind == TdcColumnKind::STRING_REF ||
					!add_req_mid_slot(lk1->columns[k].src_col_idx))
				{
					plan_ok = false;
					break;
				}
			}
		}

		if (plan_ok && !join1.filter_program().Empty() && join1.filter_inputs() != nullptr)
		{
			const auto *fi1 = join1.filter_inputs();
			for (uint16_t f = 0; f < join1.n_filter_inputs(); ++f)
			{
				if (fi1[f].side != HashJoinOutputSide::LEFT)
					continue;
				if (yaap::core::CanonicalBankType(fi1[f].storage_phys) == yaap::core::PhysicalType::STRING ||
					!add_req_mid_slot(fi1[f].input_chunk_slot))
				{
					plan_ok = false;
					break;
				}
			}
		}

		if (plan_ok && n_req_mid > 0)
		{
			fp.mid_required_cols.reserve(n_req_mid);
			for (uint16_t i = 0; i < n_req_mid; ++i)
			{
				const auto *c0 = find_res0_by_out_slot(req_mid_slots[i]);
				if (c0 == nullptr ||
					yaap::core::CanonicalBankType(c0->storage_phys) == yaap::core::PhysicalType::STRING)
				{
					plan_ok = false;
					break;
				}
				fp.mid_required_cols.push_back(*c0);
			}
		}
		else
		{
			plan_ok = false;
		}

		if (plan_ok)
		{
			for (uint16_t i = 0; i < fp1->output_column_count; ++i)
			{
				const auto &c1 = fp1->resolved_output_columns[i];
				if (!c1.is_valid() || c1.side == HashJoinOutputSide::MARK)
				{
					plan_ok = false;
					break;
				}
				if (c1.side == HashJoinOutputSide::RIGHT)
				{
					fp.fused_r1_cols.push_back(c1);
				}
				else
				{
					const auto *c0 = find_res0_by_out_slot(c1.input_chunk_slot);
					if (c0 == nullptr ||
						yaap::core::CanonicalBankType(c0->storage_phys) !=
							yaap::core::CanonicalBankType(c1.storage_phys))
					{
						plan_ok = false;
						break;
					}
					HashJoinResolvedOutputColumn mapped = *c0;
					mapped.output_chunk_slot = c1.output_chunk_slot;
					mapped.storage_phys = c1.storage_phys;
					mapped.flags = c1.flags;
					fp.fused_left_and_r0_cols.push_back(mapped);
				}
			}
		}

		if (!plan_ok)
		{
			fp.mid_required_cols.clear();
			fp.fused_left_and_r0_cols.clear();
			fp.fused_r1_cols.clear();
		}
		fp.eligible = plan_ok;
	}

	if (!fp.eligible)
		return false;

	/* Before starting a fresh chunk, ensure neither stage will bail out mid-chunk
	 * due to cold warmup on a JIT-only (fast_key_kind == 4) composite key. */
	if (!fp.mid_active && !cursor0->active_probe)
	{
		if (state0.have_stream_input || state1.have_stream_input)
			return false;
		auto jit_only_ready = [](const HashJoinFastProbeState *s) -> bool {
			if ((s->jit_filter_uses_decimal && yaap::core::decimal_special::Seen()))
				return s->fast_key_kind != 4;
			if (s->fast_key_kind != 4)
				return true;
			if (!pg_yaap_jit_is_enabled() || s->jit_compile_failed)
				return false;
			if (s->jit_hash_batch_fn != nullptr && s->jit_match_key_fn != nullptr)
				return true;
			return pg_yaap_jit_should_compile_adaptive(s->jit_observed_chunks + 1u);
		};
		if (!jit_only_ready(fp0) || !jit_only_ready(fp1))
			return false;

		if (in.logical_count() == 0)
		{
			out1.reset();
			*out_op0_rows = 0;
			*out_drained = true;
			*out_result = OperatorResultType::NEED_MORE_INPUT;
			return true;
		}
	}

	out1.reset();
	uint64_t op0_emitted = 0;
	uint16_t m1_mid_idx[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *m1_r1_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *m1_r1_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
	uint16_t final_in_phys[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint8_t *final_r0_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const TupleDataCollection *final_r0_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];

	for (;;)
	{
		if (PipelineCancelRequested(ctx))
		{
			fp.mid_active = false;
			cursor0->active_probe = false;
			cursor0->current_input_drained = false;
			cursor1->active_probe = false;
			cursor1->current_input_drained = false;
			state0.have_stream_input = false;
			state1.have_stream_input = false;
			out1.count = 0;
			*out_op0_rows = op0_emitted;
			*out_drained = true;
			*out_result = OperatorResultType::FINISHED;
			return true;
		}

		if (!fp.mid_active)
		{
			HashJoinRawMatchSink raw0{};
			raw0.probe_phys = fp.mid_left_phys.data();
			raw0.right_rows = fp.mid_r0_rows.data();
			raw0.right_tdcs = fp.mid_r0_tdcs.data();
			raw0.count = 0;
			raw0.capacity = PIPELINE_DEFAULT_CHUNK_SIZE;

			uint32_t m0_cnt = 0;
			if (!join0.ProbeBatchRaw(ctx, in, *state0.stream_join, raw0, m0_cnt))
			{
				if (out1.count == 0 && op0_emitted == 0 && !cursor0->active_probe)
					return false;
				elog(ERROR, "pg_yaap: fused hash join stage 0 unexpected fallback mid-chunk");
			}
			cursor0->current_input_drained = false;
			op0_emitted += raw0.count;

			if (raw0.count == 0)
			{
				/* Stage 0 produced 0 matches; input chunk is drained. */
				break;
			}

			mid_scratch.reset();
			CopyRowsByResolvedMappingBatch(
				in,
				fp.mid_left_phys.data(),
				fp.mid_r0_tdcs.data(),
				fp.mid_r0_rows.data(),
				fp.mid_required_cols.data(),
				static_cast<uint16_t>(fp.mid_required_cols.size()),
				mid_scratch,
				0,
				raw0.count);
			mid_scratch.count = raw0.count;
			cursor1->active_probe = false;
			cursor1->current_input_drained = false;
			cursor1->have_build_cursor = false;
			cursor1->build_row_idx = UINT32_MAX;
			fp.mid_active = true;
		}

		while (fp.mid_active && out1.count < PIPELINE_DEFAULT_CHUNK_SIZE && !out1.string_budget_reached())
		{
			const uint16_t room = static_cast<uint16_t>(PIPELINE_DEFAULT_CHUNK_SIZE - out1.count);
			HashJoinRawMatchSink raw1{};
			raw1.probe_phys = m1_mid_idx;
			raw1.right_rows = m1_r1_rows;
			raw1.right_tdcs = m1_r1_tdcs;
			raw1.count = 0;
			raw1.capacity = room;

			uint32_t m1_cnt = 0;
			if (!join1.ProbeBatchRaw(ctx, mid_scratch, *state1.stream_join, raw1, m1_cnt))
				elog(ERROR, "pg_yaap: fused hash join stage 1 unexpected fallback mid-chunk");
			cursor1->current_input_drained = false;

			if (raw1.count > 0)
			{
				for (uint16_t b = 0; b < raw1.count; ++b)
				{
					const uint16_t mid_i = m1_mid_idx[b];
					final_in_phys[b] = fp.mid_left_phys[mid_i];
					final_r0_rows[b] = fp.mid_r0_rows[mid_i];
					final_r0_tdcs[b] = fp.mid_r0_tdcs[mid_i];
				}
				if (!fp.fused_left_and_r0_cols.empty())
				{
					CopyRowsByResolvedMappingBatch(
						in,
						final_in_phys,
						final_r0_tdcs,
						final_r0_rows,
						fp.fused_left_and_r0_cols.data(),
						static_cast<uint16_t>(fp.fused_left_and_r0_cols.size()),
						out1,
						out1.count,
						raw1.count);
				}
				if (!fp.fused_r1_cols.empty())
				{
					CopyUnmatchedBuildRowsBatch(
						m1_r1_tdcs,
						m1_r1_rows,
						fp.fused_r1_cols.data(),
						static_cast<uint16_t>(fp.fused_r1_cols.size()),
						out1,
						out1.count,
						raw1.count);
				}
				out1.count = static_cast<uint16_t>(out1.count + raw1.count);
			}

			if (!cursor1->active_probe)
				fp.mid_active = false;
		}

		if (out1.count >= PIPELINE_DEFAULT_CHUNK_SIZE || out1.string_budget_reached())
			break;
		if (!cursor0->active_probe && !fp.mid_active)
			break;
	}

	const bool all_drained = (!fp.mid_active && !cursor0->active_probe);
	state0.have_stream_input = !all_drained;
	state1.have_stream_input = fp.mid_active;
	*out_op0_rows = op0_emitted;
	*out_drained = all_drained;
	*out_result = (out1.count > 0)
		? OperatorResultType::HAVE_MORE_OUTPUT
		: OperatorResultType::NEED_MORE_INPUT;
	return true;
}

/* ----------------------------------------------------------------
 * Role 3: ExecHashJoinSource (Genuine Child Source Pipeline Operator)
 * ---------------------------------------------------------------- */

int ExecHashJoinSource::MaxThreads(ExecCtx &ctx) const {
	return join_->MaxThreads(ctx);
}

SourceWavePlan
ExecHashJoinSource::PlanNextSourceWave(ExecCtx &ctx,
                                       uint32_t max_prep_workers,
                                       uint32_t max_emit_workers,
                                       bool sink_saturated) {
	auto *p = PayloadFromOp(ctx, *this);
	auto *build = BuildPayload(ctx, *join_);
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
		if (HashJoinScansBuildResults(join_->join_mode()) && DsaPointerIsValid(p->initial_batch_dp)) {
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
		const bool right_outer = HashJoinNeedsUnmatchedBuildRows(join_->join_mode());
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
			static_cast<uint32_t>(__builtin_popcountll(batch->partition_mask));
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
		if (HashJoinScansBuildResults(join_->join_mode()) && batch->row_count > 0) {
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
		const uint64_t done_if_top = batch->is_subpartition != 0
			? p->completed_mask
			: (p->completed_mask | batch->partition_mask);
		if (p->sub_stack_size == 0 && (all & ~done_if_top) == 0) {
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
ExecHashJoinSource::ExecuteOperatorWorkTask(ExecCtx &ctx,
                                            uint8_t op_work_kind,
                                            uint16_t generation,
                                            uint32_t task_index,
                                            uint32_t partition_id) {
	(void) generation;
	(void) task_index;
	(void) partition_id;
	auto *p = PayloadFromOp(ctx, *this);
	auto *build = BuildPayload(ctx, *join_);
	if (p == nullptr || build == nullptr || !HybridLive(ctx, p))
		return;

	switch (op_work_kind) {
		case kHjWorkPrepareNextBatch:
			PrepareNextDeferredBatchInWorker(ctx, *join_, p);
			break;
		case kHjWorkPinDeferredBatch:
			PinBatchSegments(ctx, *join_, p, build->segment_arena_dp, p->current_batch_dp);
			break;
		case kHjWorkBuildDeferredBatch:
			BuildBatchPartitions(ctx, *join_, p, p->current_batch_dp);
			break;
		default:
			break;
	}
}

std::unique_ptr<GlobalSourceState> ExecHashJoinSource::GetGlobalSourceState(ExecCtx &ctx) {
	auto global = std::make_unique<ProbeSourceGlobal>();
	global->payload = PayloadFromOp(ctx, *this);
	global->build = BuildPayload(ctx, *join_);
	if (global->payload == nullptr ||
	    (!global->payload->consumed && global->build == nullptr))
		elog(ERROR, "pg_yaap: hybrid hash join source ran before probe state initialization");
	global->layout = DsaPointerIsValid(global->payload->layout_dp)
		? static_cast<const TupleDataLayout *>(dsa_get_address(ctx.dsa, global->payload->layout_dp))
		: nullptr;
	return global;
}

std::unique_ptr<LocalSourceState>
ExecHashJoinSource::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &state) {
	auto &global = static_cast<ProbeSourceGlobal &>(state);
	auto *p = global.payload;
	const dsa_pointer build_arena_dp = global.build != nullptr
		? global.build->segment_arena_dp
		: InvalidDsaPointer;
	auto local = std::make_unique<ProbeSourceLocal>(ctx, build_arena_dp, p->arena_dp);
	if (p == nullptr || !HybridLive(ctx, p))
		return local;
	if (p->stage_phase == HybridStagePhase::DRAIN_INITIAL_UNMATCHED ||
	    p->stage_phase == HybridStagePhase::BATCH_UNMATCHED) {
		local->is_unmatched_scan = true;
		local->batch_dp = (p->stage_phase == HybridStagePhase::DRAIN_INITIAL_UNMATCHED)
			? p->initial_batch_dp
			: p->current_batch_dp;
		local->join_state = join_->GetOperatorState(ctx);
	}
	return local;
}

SourceResultType
ExecHashJoinSource::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) {
	auto &global = static_cast<ProbeSourceGlobal &>(input.global_state);
	auto &local = static_cast<ProbeSourceLocal &>(input.local_state);
	auto *p = global.payload;
	if (p == nullptr || p->consumed || !HybridLive(ctx, p))
		return SourceResultType::FINISHED;

	if (local.is_unmatched_scan) {
		if (!DsaPointerIsValid(local.batch_dp) || local.join_state == nullptr)
			return SourceResultType::FINISHED;
		auto *batch = static_cast<HashJoinBatch *>(dsa_get_address(ctx.dsa, local.batch_dp));
		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE) {
			if (local.unmatched_cursor >= local.unmatched_end) {
				if (!HybridLive(ctx, p))
					break;
				const uint32_t start = pg_atomic_fetch_add_u32(
					&batch->unmatched_cursor, PIPELINE_DEFAULT_CHUNK_SIZE);
				if (start >= batch->row_count)
					break;
				local.unmatched_cursor = start;
				local.unmatched_end = std::min(batch->row_count, start + PIPELINE_DEFAULT_CHUNK_SIZE);
			}
			join_->DrainBuildResultRows(ctx, local.batch_dp,
				local.unmatched_cursor, local.unmatched_end,
				*local.join_state, out);
		}
		return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
	}

	if (p->stage_phase != HybridStagePhase::BATCH_PROBE)
		return SourceResultType::FINISHED;

	SourceResultType result = SourceResultType::FINISHED;
	PG_ENSURE_ERROR_CLEANUP(ErrorRelease, PointerGetDatum(&local));
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
			for (;;) {
				CHECK_FOR_INTERRUPTS();
				if (!HybridLive(ctx, p))
					break;
				if (local.partition == UINT32_MAX) {
					const auto claim = ClaimPair(ctx, *join_, global, local);
					if (claim == PairClaimResult::EXHAUSTED)
						break;
					if (Pairs(ctx, p)[local.partition].rows == 0) {
						CompletePair(ctx, global, local);
						continue;
					}
				}
				if (local.have_input) {
					const auto r = join_->Execute(ctx, *local.chunk, out, *local.join_state);
					if (r == OperatorResultType::HAVE_MORE_OUTPUT) {
						result = SourceResultType::HAVE_MORE_OUTPUT;
						break;
					}
					local.have_input = false;
				}
				if (ReadProbeChunk(ctx, *join_, global, local)) {
					local.have_input = true;
					continue;
				}
				CompletePair(ctx, global, local);
			}
		});
	}
	PG_END_ENSURE_ERROR_CLEANUP(ErrorRelease, PointerGetDatum(&local));
	return result;
}

void ExecHashJoinSource::ReleaseAfterConsumerRun(ExecCtx &ctx) {
	auto *p = PayloadFromOp(ctx, *this);
	if (p != nullptr && !p->consumed)
		ConsumeProbePayloadImpl(ctx, *join_, p);
	join_->ReleaseBuildPayloadAfterConsumerRun(ctx);
}

void ExecHashJoinSource::ReleaseAtQueryEnd(ExecCtx &ctx) {
	ReleaseHashJoinProbePayloadAtQueryEnd(ctx, *join_);
	join_->ReleaseBuildPayloadAtQueryEnd(ctx);
}

} // namespace pipeline
} // namespace pg_yaap
