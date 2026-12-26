#pragma once

/*
 * runtime/plan/pipeline_spec.hpp
 *
 * Immutable Pipeline, MetaPipeline, and SharedChannel descriptors packed inside
 * a frozen CompiledPlanImage, plus per-stage and per-channel DSA runtime slots.
 */

#include "postgres/compat/pg_yaap_postgres.h"

extern "C" {
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <type_traits>

#include "plan/compiled_plan_arena.hpp"

namespace pg_yaap::pipeline {

using OperatorId      = uint32_t;
using StageId         = uint32_t;
using SharedChannelId = uint32_t;
using MetaPipelineId  = uint32_t;
inline constexpr uint32_t kInvalidRuntimeId = UINT32_MAX;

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

/* Per-pipeline scheduling flags packed inside PipelineSpec.
 * kPipelineFlagExclusiveRun is not armed by any compiler lowering today;
 * it drives the TaskScheduler's generic exclusive-run mutual exclusion and
 * is exercised via PipelineGraphBuilder in tests/pipeline_event_dag.cpp. */
inline constexpr uint8_t kPipelineFlagExclusiveRun = 1u << 0;

/* Immutable per-pipeline descriptor packed inside CompiledPlanImage. */
struct PipelineSpec {
	int32_t                        pipeline_id;
	uint32_t                       stage_offset;
	uint32_t                       stage_count;
	MetaPipelineId                 meta_pipeline_id;
	yaap::core::RelSlice<uint32_t> depends_on;
	yaap::core::RelSlice<uint32_t> gate_channels;
	uint32_t                       max_workers; /* 0 = unconstrained, >0 = hard cap */
	uint8_t                        flags;       /* kPipelineFlag* */
	uint8_t                        _pad0[3];
};

static_assert(std::is_trivially_copyable_v<PipelineSpec>);
static_assert(std::is_standard_layout_v<PipelineSpec>);

/* Immutable shared-sink lifecycle group packed inside CompiledPlanImage. */
struct MetaPipelineSpec {
	MetaPipelineId                 meta_pipeline_id;
	int32_t                        sink_pipeline_id;
	SharedChannelId                sink_channel_id;
	OperatorId                     sink_operator_id;
	uint32_t                       completion_event_id;
	uint32_t                       _pad0;
	yaap::core::RelSlice<uint32_t> pipelines;
};

static_assert(std::is_trivially_copyable_v<MetaPipelineSpec>);
static_assert(std::is_standard_layout_v<MetaPipelineSpec>);

/* Declarative runtime shared-payload kind materialized by PublishPlanImage.
 * Operator-private payloads use NONE and initialize their own shared state
 * inside InitializeShared{Source,Operator,Sink}State. */
inline constexpr uint64_t kEpochOutputSpoolExternalKey = UINT64_MAX;

enum class SharedPayloadKind : uint8_t {
	NONE                 = 0,
	MATERIALIZE          = 1,
	EXTERNAL_MATERIALIZE = 2, /* external_key = key into ExternalSpoolMap */
	OUTPUT               = 3,
};

/* Immutable cross-stage channel specification packed inside CompiledPlanImage. */
struct SharedChannelSpec {
	OperatorId        owner_operator_id;
	StageId           producer_stage_id;
	StageId           last_consumer_stage_id;
	uint32_t          consumer_count;
	SharedPayloadKind payload_kind;
	uint8_t           _pad0[3];
	uint32_t          _pad1;
	uint64_t          external_key;
};

static_assert(std::is_trivially_copyable_v<SharedChannelSpec>);
static_assert(std::is_standard_layout_v<SharedChannelSpec>);

}  // namespace pg_yaap::pipeline
