#pragma once

/*
 * runtime/shared_channel_state.hpp
 *
 * Mutable per-stage and per-channel shared-memory runtime slots and arena
 * pointer resolution helpers instantiated during PublishPlanImage / execution.
 */

#include <cstdint>

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/pipeline_spec.hpp"

namespace pg_yaap::pipeline {

struct OpRuntimeStats {
	YaapAtomicU64 rows_out;
	YaapAtomicU64 elapsed_ns;
	YaapAtomicU64 calls;
};

/* Per-stage mutable execution slot in shared memory, indexed by OpDescriptor::stage_id. */
struct StageExecSlot {
	OperatorId     operator_id;
	int32_t        pipeline_id;
	YaapShmemPtr   aux_dp; /* per-stage mutable state (e.g. MaterializeScanShared) */
	OpRuntimeStats stats;
};

/* Cross-stage mutable shared-state channel in shared memory, indexed by SharedChannelId. */
struct SharedChannelState {
	OperatorId    owner_operator_id;
	StageId       producer_stage_id;
	StageId       last_consumer_stage_id;
	uint32_t      payload_borrowed;
	YaapAtomicU32 remaining_consumers;
	YaapAtomicU32 short_circuited_empty;
	YaapAtomicU64 payload_dp;
};

inline YaapShmemPtr
LookupChannelPayload(const SharedChannelState *channels,
                     uint32_t num_channels,
                     SharedChannelId cid) noexcept
{
	if (channels == nullptr || cid >= num_channels)
		return kInvalidShmemPtr;
	return YaapAtomicReadMembarrier(&channels[cid].payload_dp);
}

inline YaapShmemPtr
ResolveArenaDsaPointer(YaapShmemPtr aligned_base_dp, yaap::core::RelOffset off) noexcept
{
	return (!off.empty() && ShmemPtrIsValid(aligned_base_dp))
		? static_cast<YaapShmemPtr>(aligned_base_dp + off.byte_offset)
		: kInvalidShmemPtr;
}

}  // namespace pg_yaap::pipeline
