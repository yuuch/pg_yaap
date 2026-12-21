#pragma once

/*
 * runtime/execution_slots.hpp
 *
 * Distinct execution identity helpers:
 *   - ExecutionWorkerCount(ctx): active parallel cohort size (`num_workers`).
 *   - ExecutionWorkerSlot(ctx): process-bound fallback slot from `worker_index`.
 *   - ExecutionTaskSlot(ctx): scheduled logical task index (`ctx.task_index`).
 *   - ExecutionPartialSlot(ctx): MetaPipeline partial-state slot (`ctx.partial_slot_index`),
 *     falling back to `ExecutionTaskSlot(ctx)` when no MetaPipeline slot is leased.
 */

#include <algorithm>

#include "common/pipeline_types.hpp"
#include "runtime/dsm_control.hpp"

namespace pg_yaap {
namespace pipeline {

inline uint32_t
ExecutionWorkerCount(const ExecCtx &ctx) noexcept
{
	if (ctx.control == nullptr)
		return 1;
	return static_cast<uint32_t>(ctx.control->num_workers);
}

inline uint32_t
PipelineWorkerBudget(const ExecCtx &ctx) noexcept
{
	const uint32_t cohort = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx));
	if (ctx.pipeline_max_workers > 0)
		return std::min(cohort, ctx.pipeline_max_workers);
	return cohort;
}

inline uint32_t
ExecutionWorkerSlot(const ExecCtx &ctx) noexcept
{
	return ctx.worker_index == LEADER_WORKER_INDEX && ctx.control != nullptr
		? static_cast<uint32_t>(ctx.control->num_workers)
		: static_cast<uint32_t>(std::max(ctx.worker_index, 0));
}

inline uint32_t
ExecutionTaskSlot(const ExecCtx &ctx) noexcept
{
	if (ctx.task_index != UINT32_MAX)
		return ctx.task_index;
	return ExecutionWorkerSlot(ctx);
}

inline uint32_t
ExecutionPartialSlot(const ExecCtx &ctx) noexcept
{
	if (ctx.partial_slot_index != UINT32_MAX)
		return ctx.partial_slot_index;
	return ExecutionTaskSlot(ctx);
}

}  // namespace pipeline
}  // namespace pg_yaap
