#pragma once

/*
 * runtime/plan/event_spec.hpp
 *
 * Host-neutral compiled Event DAG node descriptor and action/role enums packed
 * inside CompiledPlanImage.
 */

#include <cstdint>
#include <type_traits>

#include "plan/compiled_plan_arena.hpp"
#include "runtime/plan/pipeline_spec.hpp"

namespace pg_yaap::pipeline {

/* Generic EventAction shared by EventSpec, EventShmState, and TaskDescriptor.
 * Keep this set small and operator-agnostic; algorithm-internal phases belong
 * to operator state, never to the global scheduler action enum. */
enum class EventAction : uint8_t {
	PIPELINE_RUN  = 1,
	OPERATOR_WORK = 2,
	SINK_COMBINE  = 3,
	SINK_FINALIZE = 4,
	BARRIER       = 5,
};

enum class EventStageRole : uint8_t {
	SOURCE = 0,
	MID_OP = 1,
	SINK   = 2,
};

inline constexpr const char *
EventActionName(EventAction action) noexcept
{
	switch (action)
	{
		case EventAction::PIPELINE_RUN:  return "RUN";
		case EventAction::OPERATOR_WORK: return "OP_WORK";
		case EventAction::SINK_COMBINE:  return "COMBINE";
		case EventAction::SINK_FINALIZE: return "FINALIZE";
		case EventAction::BARRIER:       return "BARRIER";
	}
	return "TASK";
}

/* Explicit compiled Event DAG node packed inside CompiledPlanImage.
 * Decouples Event count/topology from Pipeline count. */
struct EventSpec {
	uint32_t                       event_id;
	int32_t                        pipeline_id;
	MetaPipelineId                 meta_pipeline_id;
	StageId                        target_stage_id;
	OperatorId                     operator_id;
	uint32_t                       initial_deps;
	EventAction                    action;
	EventStageRole                 stage_role;
	uint16_t                       stage_op_idx;
	yaap::core::RelSlice<uint32_t> successors;
};

static_assert(std::is_trivially_copyable_v<EventSpec>);
static_assert(std::is_standard_layout_v<EventSpec>);

}  // namespace pg_yaap::pipeline
