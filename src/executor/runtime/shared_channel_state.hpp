#pragma once

/*
 * runtime/shared_channel_state.hpp
 *
 * Mutable per-stage and per-channel DSA runtime slots and arena dsa_pointer
 * resolution helpers instantiated during PublishPlanImage / execution.
 */

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>

#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/pipeline_spec.hpp"

namespace pg_yaap::pipeline {

struct OpRuntimeStats {
	pg_atomic_uint64 rows_out;
	pg_atomic_uint64 elapsed_ns;
	pg_atomic_uint64 calls;
};

/* Per-stage mutable execution slot in DSA, indexed by OpDescriptor::stage_id. */
struct StageExecSlot {
	OperatorId     operator_id;
	int32_t        pipeline_id;
	dsa_pointer    aux_dp; /* per-stage mutable state (e.g. MaterializeScanShared) */
	OpRuntimeStats stats;
};

/* Cross-stage mutable shared-state channel in DSA, indexed by SharedChannelId. */
struct SharedChannelState {
	OperatorId       owner_operator_id;
	StageId          producer_stage_id;
	StageId          last_consumer_stage_id;
	uint32_t         payload_borrowed;
	pg_atomic_uint32 remaining_consumers;
	pg_atomic_uint32 short_circuited_empty;
	pg_atomic_uint64 payload_dp;
};

inline dsa_pointer
LookupChannelPayload(const SharedChannelState *channels,
                     uint32_t num_channels,
                     SharedChannelId cid) noexcept
{
	if (channels == nullptr || cid >= num_channels)
		return InvalidDsaPointer;
	return static_cast<dsa_pointer>(
		pg_atomic_read_membarrier_u64(
			const_cast<pg_atomic_uint64 *>(&channels[cid].payload_dp)));
}

inline dsa_pointer
ResolveArenaDsaPointer(dsa_pointer aligned_base_dp, yaap::core::RelOffset off) noexcept
{
	return (!off.empty() && DsaPointerIsValid(aligned_base_dp))
		? static_cast<dsa_pointer>(aligned_base_dp + off.byte_offset)
		: InvalidDsaPointer;
}

template <typename T>
inline dsa_pointer
ResolveArenaSliceDsaPointer(dsa_pointer aligned_base_dp, yaap::core::RelSlice<T> slice) noexcept
{
	return (!slice.empty() && DsaPointerIsValid(aligned_base_dp))
		? static_cast<dsa_pointer>(aligned_base_dp + slice.byte_offset)
		: InvalidDsaPointer;
}

}  // namespace pg_yaap::pipeline
