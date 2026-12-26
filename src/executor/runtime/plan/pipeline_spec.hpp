#pragma once

/*
 * runtime/plan/pipeline_spec.hpp
 *
 * Host-neutral immutable Pipeline, MetaPipeline, and SharedChannel descriptors
 * packed inside a frozen CompiledPlanImage.
 */

#include <cstdint>
#include <type_traits>

#include "plan/compiled_plan_arena.hpp"

namespace pg_yaap::pipeline {

using OperatorId      = uint32_t;
using StageId         = uint32_t;
using SharedChannelId = uint32_t;
using MetaPipelineId  = uint32_t;
inline constexpr uint32_t kInvalidRuntimeId = UINT32_MAX;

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
