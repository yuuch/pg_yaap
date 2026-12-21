#pragma once

/*
 * common/pipeline_types.hpp
 *
 * Core pipeline chunk alias, whole-task operator result enums, and per-worker
 * execution context (`ExecCtx`).
 *
 * Whole-task non-resumable execution contract:
 *   The `BLOCKED` enumerator on `{Operator,Source,Sink,SinkCombine,SinkFinalize}ResultType`
 *   is a RESERVED protocol slot for potential future cooperative task suspension.
 *   Under the current whole-task execution model, operators wait internally
 *   (invoking `ctx.PollLeaderWork()` + `CHECK_FOR_INTERRUPTS()`) and MUST NOT
 *   return `BLOCKED`; `runtime/task.cpp` enforces this contract via
 *   `RaiseBlockedForbidden()`.
 */

#include <cstdint>

#include "eval/eval_batch.hpp"

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

namespace yaap::core {

template <uint16_t Capacity> struct DataChunk;

}  // namespace yaap::core

namespace pg_yaap {

template <uint16_t Capacity = 2048>
using DataChunk = ::yaap::core::DataChunk<Capacity>;

constexpr uint16_t PIPELINE_DEFAULT_CHUNK_SIZE = 2048;

namespace pipeline {

struct PipelineSharedControl;

using PipelineChunk = DataChunk<PIPELINE_DEFAULT_CHUNK_SIZE>;

enum class OperatorResultType : uint8_t {
	NEED_MORE_INPUT,
	HAVE_MORE_OUTPUT,
	FINISHED,
	BLOCKED, /* Reserved protocol slot; forbidden under whole-task execution. */
};

enum class SourceResultType : uint8_t {
	HAVE_MORE_OUTPUT,
	FINISHED,
	BLOCKED, /* Reserved protocol slot; forbidden under whole-task execution. */
};

enum class SinkResultType : uint8_t {
	NEED_MORE_INPUT,
	FINISHED,
	BLOCKED, /* Reserved protocol slot; forbidden under whole-task execution. */
};

enum class SinkCombineResultType : uint8_t {
	FINISHED,
	BLOCKED, /* Reserved protocol slot; forbidden under whole-task execution. */
};

enum class SinkFinalizeType : uint8_t {
	READY,
	NO_OUTPUT_POSSIBLE,
	BLOCKED, /* Reserved protocol slot; forbidden under whole-task execution. */
};

using PipelineId = uint16_t;
constexpr PipelineId INVALID_PIPELINE_ID = static_cast<PipelineId>(-1);
using EventId = uint32_t;
constexpr EventId INVALID_EVENT_ID = static_cast<EventId>(-1);
constexpr int LEADER_WORKER_INDEX = -1;

struct ExecCtx {
	MemoryContext          mcxt;
	dsa_area              *dsa;
	int                    worker_index;
	PipelineSharedControl *control = nullptr;
	/* Scheduled logical task index within the active Event [0, event.task_count),
	 * independent of the OS worker process or MetaPipeline partial-state lease. */
	uint32_t               task_index = UINT32_MAX;
	/* Exclusive MetaPipeline partial-state slot index [0, meta.slot_capacity)
	 * leased during PIPELINE_RUN (or bound to an unpartitioned per-slot
	 * SINK_COMBINE task). Kept distinct from `task_index` so leasing a shared
	 * sink slot never overwrites the task's scheduled logical identity. */
	uint32_t               partial_slot_index = UINT32_MAX;
	/* Optional per-pipeline source worker budget (0 = unconstrained). */
	uint32_t               pipeline_max_workers = 0;
	/* Resolved once per epoch in Leader and Workers from PipelineSharedControl. */
	yaap::core::RuntimeParamTableView runtime_params{};
	/* Optional leader-only callback invoked during blocking operator polls
	 * (e.g. segment reload/retire or window pinner-admission waits) so the
	 * participating leader drains OutputRing and unblocks workers holding pins. */
	void                 (*poll_leader_hook)(void *arg) = nullptr;
	void                  *poll_leader_arg = nullptr;

	inline void PollLeaderWork() const {
		if (poll_leader_hook != nullptr)
			poll_leader_hook(poll_leader_arg);
	}
};

}  // namespace pipeline
}  // namespace pg_yaap
