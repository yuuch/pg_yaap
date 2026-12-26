#pragma once

/*
 * operators/join/hash_join_batch_manager.hpp
 *
 * Hybrid Hash Join batch admission, memory budgeting, directory allocation /
 * retirement, and HybridStagePhase scheduling state machine.
 */

#include "common/dsa_allocation.hpp"
#include "operators/join/exec_hash_join_probe.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

extern "C" {
#include "miscadmin.h"
#include "storage/ipc.h"
#include "storage/spin.h"
}

#include <algorithm>
#include <cstring>

#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"

namespace pg_yaap::pipeline::hash_join_hybrid {

/* Worker-task op_work_kind tags for Hybrid Hash Join Build Prep & Child Source. */
inline constexpr uint8_t kHjWorkBuildPrepInit      = 1;
inline constexpr uint8_t kHjWorkPinInitial         = 2;
inline constexpr uint8_t kHjWorkBuildInitial       = 3;
inline constexpr uint8_t kHjWorkPrepareNextBatch   = 4;
inline constexpr uint8_t kHjWorkPinDeferredBatch   = 5;
inline constexpr uint8_t kHjWorkBuildDeferredBatch = 6;

inline constexpr uint32_t kRepartitionFanout     = 8;
inline constexpr uint32_t kMaxRepartitionDepth   = 4;
inline constexpr uint32_t kMaxSubPartitionStack  = 64;

struct ProbeChain {
	dsa_pointer first;
	uint64_t    rows;
};

struct ProbePair {
	uint32_t state;
	uint32_t next_slot;
	uint32_t active_chains;
	uint64_t rows;
};

struct SubPartitionItem {
	uint32_t    root_part;
	uint32_t    depth;
	uint32_t    build_rows;
	uint32_t    unbreakable_skew;
	uint64_t    probe_rows;
	dsa_pointer build_key_first_dp;
	dsa_pointer build_row_first_dp;
	dsa_pointer probe_first_dp;
};

struct SkewBuildChunkDesc {
	dsa_pointer build_key_first_dp;
	dsa_pointer build_row_first_dp;
	uint32_t    build_rows;
	uint32_t    _pad0;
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
	slock_t          mutex;
	dsa_pointer      arena_dp;
	dsa_pointer      chains_dp;
	dsa_pointer      pairs_dp;
	dsa_pointer      layout_dp;
	uint32_t         slots;
	uint32_t         partitions;
	uint64_t         budget;
	uint32_t         active_pairs;
	uint32_t         participants;
	uint64_t         initial_mask;
	uint64_t         completed_mask;
	dsa_pointer      initial_batch_dp;
	dsa_pointer      current_batch_dp;
	uint64_t         initial_bytes;
	pg_atomic_uint32 abandoned;
	HybridStagePhase stage_phase;
	bool             hybrid;
	bool             finalized;
	bool             consumed;
	uint8_t          _skew_pad;
	uint32_t         skew_root_part;
	uint32_t         skew_chunk_idx;
	uint32_t         skew_chunk_count;
	uint64_t         skew_probe_rows;
	uint64_t         skew_probe_state_words;
	uint64_t         skew_state_charged_bytes;
	dsa_pointer      skew_chunks_dp;
	dsa_pointer      skew_saved_chains_dp;
	dsa_pointer      skew_saved_base_ords_dp;
	dsa_pointer      skew_probe_state_dp;
	uint32_t         sub_stack_size;
	SubPartitionItem sub_stack[kMaxSubPartitionStack];
};

inline bool
IsSkewWindowActive(const ProbePayload *p) noexcept
{
	return p != nullptr && DsaPointerIsValid(p->skew_chunks_dp);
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
	bool     perfect_hash = false;
	int64_t  perfect_min_key = 0;
	uint32_t perfect_range = 0;
};

inline uint64_t
BatchFootprint(const BatchPlan &plan) noexcept
{
	return plan.directory_bytes == UINT64_MAX
		? UINT64_MAX
		: plan.segment_bytes + plan.directory_bytes;
}

inline buffer::YaapBufferSharedState *
Budget(ExecCtx &ctx)
{
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

inline HashJoinSharedPayload *
BuildPayload(ExecCtx &ctx, ExecHashJoin &join)
{
	const dsa_pointer dp = join.shared_payload_dp();
	return DsaPointerIsValid(dp)
		? static_cast<HashJoinSharedPayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

inline dsa_pointer
LoadProbePayloadDp(const SharedChannelState *ch) noexcept
{
	if (ch == nullptr)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(
		pg_atomic_read_membarrier_u64(const_cast<pg_atomic_uint64 *>(&ch->payload_dp)));
}

inline void
StoreProbePayloadDp(SharedChannelState *ch, dsa_pointer dp) noexcept
{
	if (ch != nullptr)
		pg_atomic_write_membarrier_u64(&ch->payload_dp, static_cast<uint64>(dp));
}

inline ProbePayload *
PayloadFromJoin(ExecCtx &ctx, const ExecHashJoin &join)
{
	const dsa_pointer dp = LoadProbePayloadDp(join.secondary_channel());
	return (ctx.dsa != nullptr && DsaPointerIsValid(dp))
		? static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

inline ProbePayload *
PayloadFromOp(ExecCtx &ctx, const ExecOperator &op)
{
	const dsa_pointer dp = LoadSharedPayloadFromDescriptor(&op);
	return (ctx.dsa != nullptr && DsaPointerIsValid(dp))
		? static_cast<ProbePayload *>(dsa_get_address(ctx.dsa, dp))
		: nullptr;
}

inline ProbeChain *
Chains(ExecCtx &ctx, ProbePayload *p)
{
	return static_cast<ProbeChain *>(dsa_get_address(ctx.dsa, p->chains_dp));
}

inline ProbePair *
Pairs(ExecCtx &ctx, ProbePayload *p)
{
	return static_cast<ProbePair *>(dsa_get_address(ctx.dsa, p->pairs_dp));
}

inline uint32_t
Partition(uint64_t hash, const HashJoinSharedPayload *p) noexcept
{
	return p->build_partition_count == 1
		? 0
		: (static_cast<uint32_t>(hash >> p->partition_shift) & p->partition_mask);
}

inline bool
HybridLive(ExecCtx &ctx, ProbePayload *p)
{
	return !PipelineCancelRequested(ctx) && pg_atomic_read_u32(&p->abandoned) == 0;
}

/* All local chains of one radix partition are stable after Build COMBINE. */
template <class Callback>
inline void
ForEachBuildPartitionSegment(ExecCtx &ctx,
                             ExecHashJoin &join,
                             HashJoinSharedPayload *build,
                             uint32_t partition,
                             bool needed_only,
                             Callback callback)
{
	if (!IsHashJoinSegmentedBuild(build) || build->build_partition_count <= 1)
		return;
	auto *registry = static_cast<HashJoinLocalBuildRegistryEntry *>(
		dsa_get_address(ctx.dsa, build->local_build_registry_dp));
	auto *parts = static_cast<HashJoinPartition *>(
		dsa_get_address(ctx.dsa, build->partitions_dp));
	bool keys_needed = !DsaPointerIsValid(parts[partition].hash_key_values_dp);
	bool rows_needed = join.n_filter_inputs() > 0;
	const HashJoinOutputColumnDesc *outputs = join.output_columns();
	for (uint16_t i = 0; i < join.output_column_count(); ++i)
		rows_needed |= outputs[i].side == HashJoinOutputSide::RIGHT && outputs[i].is_valid();
	for (uint32_t slot = 0; slot < build->local_state_slot_count; ++slot) {
		if (!DsaPointerIsValid(registry[slot].partition_state_dp))
			continue;
		auto *locals = static_cast<HashJoinLocalPartitionState *>(
			dsa_get_address(ctx.dsa, registry[slot].partition_state_dp));
		const auto &part = locals[partition];
		dsa_pointer descs[2] = {part.build_key_segment_desc_dp, part.build_row_segment_desc_dp};
		for (uint32_t kind = 0; kind < 2; ++kind) {
			if (!DsaPointerIsValid(descs[kind]))
				continue;
			if (kind == 1 && descs[1] == descs[0])
				continue;
			if (needed_only && kind == 0 && !keys_needed && !(rows_needed && descs[1] == descs[0]))
				continue;
			if (needed_only && kind == 1 && !rows_needed)
				continue;
			const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, descs[kind]);
			for (dsa_pointer dp = desc->first_desc_dp; DsaPointerIsValid(dp);) {
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, dp));
				const dsa_pointer next = segment->chain_next_dp;
				callback(segment);
				dp = next;
			}
		}
	}
}

void AcquireHybridSegment(ExecCtx &ctx,
                          ExecHashJoin &join,
                          dsa_pointer arena,
                          buffer::YaapSharedSegmentDesc *segment,
                          buffer::YaapSpillStore &spill,
                          buffer::YaapSharedSegmentReadLease *lease,
                          dsa_pointer extra_evict_arena = InvalidDsaPointer);

void RetireHybridSegment(ExecCtx &ctx,
                         dsa_pointer arena,
                         const buffer::YaapSegmentHandle &handle);

void SpillHybridSegment(ExecCtx &ctx,
                        dsa_pointer arena,
                        buffer::YaapSharedSegmentDesc *segment,
                        buffer::YaapSpillStore &spill);

uint64_t AdmissionBudget(ExecCtx &ctx, ProbePayload *p, bool hard_mode = false);

BatchPlan DescribeBatch(ExecCtx &ctx,
                        ExecHashJoin &join,
                        HashJoinSharedPayload *build,
                        uint64_t mask);

uint64_t ChooseBatch(ExecCtx &ctx,
                     ExecHashJoin &join,
                     HashJoinSharedPayload *build,
                     uint64_t candidates,
                     uint64_t limit);

void ChargeBatchDirectory(ExecCtx &ctx, ExecHashJoin &join, uint64_t bytes);

dsa_pointer CreateBatch(ExecCtx &ctx,
                        ExecHashJoin &join,
                        HashJoinSharedPayload *build,
                        uint64_t mask);

void DestroyBatch(ExecCtx &ctx, dsa_pointer build_arena_dp, dsa_pointer dp);

dsa_pointer CreateDeferredBatch(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p);

void PinBatchSegments(ExecCtx &ctx,
                      ExecHashJoin &join,
                      ProbePayload *p,
                      dsa_pointer build_arena_dp,
                      dsa_pointer dp);

void BuildBatchPartitions(ExecCtx &ctx,
                          ExecHashJoin &join,
                          ProbePayload *p,
                          dsa_pointer dp);

void ConsumeProbePayload(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p);

void ExecuteBuildPrepInitInWorker(ExecCtx &ctx, ExecHashJoin &join);

void PrepareNextDeferredBatchInWorker(ExecCtx &ctx, ExecHashJoin &join, ProbePayload *p);

SourceWavePlan PlanHashJoinSourceNextWave(ExecCtx &ctx,
                                          const ExecOperator &source_op,
                                          ExecHashJoin &join,
                                          uint32_t max_prep_workers,
                                          uint32_t max_emit_workers,
                                          bool sink_saturated);

void ExecuteHashJoinSourceWorkTask(ExecCtx &ctx,
                                   const ExecOperator &source_op,
                                   ExecHashJoin &join,
                                   uint8_t op_work_kind);

}  // namespace pg_yaap::pipeline::hash_join_hybrid
