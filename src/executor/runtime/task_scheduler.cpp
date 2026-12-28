#include "runtime/task_scheduler.hpp"

extern "C" {
#include "miscadmin.h"
#include "storage/latch.h"
#include "storage/proc.h"
#include "storage/procarray.h"
}

#include <algorithm>
#include <limits>
#include <utility>

#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/shared_channel_state.hpp"

namespace pg_yaap::pipeline {

namespace {

bool Stopping(PipelineSharedControl *control)
{
	return pg_atomic_read_u32(&control->shutdown_requested) != 0;
}

bool PipelineNeedsExclusiveRun(const Pipeline &pipeline)
{
	if (pipeline.exclusive_run)
		return true;
	if (pipeline.source->RequiresExclusivePipelineRun() ||
		pipeline.sink->RequiresExclusivePipelineRun())
		return true;
	return std::any_of(pipeline.ops.begin(), pipeline.ops.end(),
		[](const ExecOperator *op) {
			return op->RequiresExclusivePipelineRun();
		});
}

struct ScopedPipelineMaxWorkersGuard {
	ExecCtx &ctx;
	uint32_t previous;

	ScopedPipelineMaxWorkersGuard(ExecCtx &exec_ctx, uint32_t cap) noexcept
		: ctx(exec_ctx), previous(exec_ctx.pipeline_max_workers)
	{
		ctx.pipeline_max_workers = cap;
	}

	~ScopedPipelineMaxWorkersGuard() noexcept
	{
		ctx.pipeline_max_workers = previous;
	}

	ScopedPipelineMaxWorkersGuard(const ScopedPipelineMaxWorkersGuard &) = delete;
	ScopedPipelineMaxWorkersGuard &operator=(const ScopedPipelineMaxWorkersGuard &) = delete;
};

void ReleaseRunInputs(ExecCtx &ctx, Pipeline &pipeline)
{
	pipeline.source->ReleaseAfterConsumerRun(ctx);
	for (auto *op : pipeline.ops)
		op->ReleaseAfterConsumerRun(ctx);
}

bool IsPipelineZeroRowGated(ExecCtx &ctx, const Pipeline &pipeline)
{
	for (SharedChannelState *ch : pipeline.gate_channels)
	{
		if (ch != nullptr && pg_atomic_read_u32(&ch->short_circuited_empty) != 0)
			return true;
	}
	if (pipeline.source != nullptr && pipeline.source->IsZeroOutputShortCircuited(ctx))
		return true;
	return false;
}

}  /* namespace */

void
TaskScheduler::BuildEvents(const void *plan_image_base,
                           uint32_t plan_image_bytes,
                           ExecCtx &ctx)
{
	/* Wrap C++ containers inside InvokeWithCppToPgBridge and throw YaapPgError
	 * via YAAP_ERROR(...) so destructors unwind cleanly before siglongjmp. */
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		if (plan_image_base == nullptr || plan_image_bytes < sizeof(CompiledPlanHeader))
			YAAP_ERROR("pg_yaap: CompiledPlanImage is missing during BuildEvents");

		const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
		if (hdr->magic != yaap::core::kCompiledPlanMagic ||
		    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
		    hdr->total_bytes != plan_image_bytes ||
		    hdr->num_pipelines == 0 ||
		    hdr->num_meta_pipelines == 0 ||
		    hdr->num_events == 0)
			YAAP_ERROR("pg_yaap: invalid CompiledPlanHeader during BuildEvents");

		const auto pipelines = hdr->pipelines.ResolveSpan(plan_image_base, plan_image_bytes);
		const auto meta_specs = hdr->meta_pipelines.ResolveSpan(plan_image_base, plan_image_bytes);
		const auto event_specs = hdr->events.ResolveSpan(plan_image_base, plan_image_bytes);
		const auto stages = hdr->stages.ResolveSpan(plan_image_base, plan_image_bytes);
		if (pipelines.empty() || meta_specs.empty() || event_specs.empty() || stages.empty())
			YAAP_ERROR("pg_yaap: CompiledPlanImage missing descriptors during BuildEvents");

		for (const PipelineSpec &ps : pipelines)
		{
			if (ps.stage_count < 2 || ps.stage_offset + ps.stage_count > hdr->num_stages)
				YAAP_ERROR("pg_yaap: pipeline %d is missing source or sink", ps.pipeline_id);
			if (ps.meta_pipeline_id >= hdr->num_meta_pipelines)
				YAAP_ERROR("pg_yaap: pipeline %d references invalid MetaPipeline %u",
				           ps.pipeline_id, ps.meta_pipeline_id);
		}

		auto *control = ctx.control;
		const uint32_t meta_count = hdr->num_meta_pipelines;
		const uint32_t slot_cap = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx));
		control->meta_pipeline_count = meta_count;
		control->meta_pipeline_states_root = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(
				ctx.dsa, static_cast<size_t>(meta_count) * sizeof(MetaPipelineShmState));
		});
		control->meta_slot_locks_root = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(
				ctx.dsa, static_cast<size_t>(meta_count) * slot_cap * sizeof(pg_atomic_uint32));
		});
		auto *metas = static_cast<MetaPipelineShmState *>(
			dsa_get_address(ctx.dsa, control->meta_pipeline_states_root));
		auto *slot_locks = static_cast<pg_atomic_uint32 *>(
			dsa_get_address(ctx.dsa, control->meta_slot_locks_root));

		for (uint32_t m = 0; m < meta_count; ++m)
		{
			const MetaPipelineSpec &ms = meta_specs[m];
			if (ms.meta_pipeline_id != m ||
			    ms.sink_pipeline_id < 0 ||
			    static_cast<uint32_t>(ms.sink_pipeline_id) >= hdr->num_pipelines)
				YAAP_ERROR("pg_yaap: invalid MetaPipelineSpec %u", m);
			auto &meta = metas[m];
			meta.meta_pipeline_id = m;
			meta.sink_pipeline_id = ms.sink_pipeline_id;
			meta.slot_capacity = slot_cap;
			meta.slot_locks_offset = m * slot_cap;
			pg_atomic_init_u32(&meta.used_slot_count, 0);
			pg_atomic_init_u32(&meta.sink_saturated, 0);
			pg_atomic_init_u32(&meta.finalized_once, 0);
			for (uint32_t s = 0; s < slot_cap; ++s)
				pg_atomic_init_u32(&slot_locks[m * slot_cap + s], 0);
		}

		const EventId count = hdr->num_events;
		size_t total_edges = 0;
		for (EventId id = 0; id < count; ++id)
		{
			const EventSpec &es = event_specs[id];
			if (es.event_id != id)
				YAAP_ERROR("pg_yaap: non-dense EventSpec id %u at index %u", es.event_id, id);
			if (es.pipeline_id >= 0 && static_cast<uint32_t>(es.pipeline_id) >= hdr->num_pipelines)
				YAAP_ERROR("pg_yaap: EventSpec %u references invalid pipeline %d", id, es.pipeline_id);
			if (es.meta_pipeline_id != kInvalidRuntimeId && es.meta_pipeline_id >= meta_count)
				YAAP_ERROR("pg_yaap: EventSpec %u references invalid MetaPipeline %u", id, es.meta_pipeline_id);
			total_edges += es.successors.count;
		}

		control->event_states_root = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, static_cast<size_t>(count) * sizeof(EventShmState));
		});
		auto *events = static_cast<EventShmState *>(dsa_get_address(ctx.dsa, control->event_states_root));
		control->event_successors_root = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate(ctx.dsa, std::max<size_t>(1u, total_edges) * sizeof(EventId));
		});
		auto *successors = static_cast<EventId *>(dsa_get_address(ctx.dsa, control->event_successors_root));
		control->event_drain_order_root = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate(ctx.dsa, static_cast<size_t>(count) * sizeof(EventId));
		});
		auto *drain_order = static_cast<EventId *>(dsa_get_address(ctx.dsa, control->event_drain_order_root));

		uint32_t edge_cursor = 0;
		for (EventId id = 0; id < count; ++id)
		{
			const EventSpec &es = event_specs[id];
			auto &ev = events[id];
			ev.pipeline_id = es.pipeline_id;
			ev.meta_pipeline_id = es.meta_pipeline_id;
			ev.target_stage_id = es.target_stage_id;
			ev.operator_id = es.operator_id;
			ev.phase = SharedEventPhase::WAITING;
			ev.action = es.action;
			ev.stage_role = es.stage_role;
			ev.partitioned = false;
			ev.stage_op_idx = es.stage_op_idx;
			ev.current_generation = 0;
			ev.current_dispatch_action = static_cast<uint8_t>(es.action);
			ev.current_op_work_kind = 0;
			ev.task_count = 0;
			ev.next_task = 0;
			ev.max_concurrency = 0;
			ev.stream_task_count = 0;
			ev.distance_to_sink = 0;
			ev.activated_by = -1;
			ev.completed_by = -1;
			pg_atomic_init_u32(&ev.tasks_remaining, 0);
			pg_atomic_init_u32(&ev.tasks_in_flight, 0);
			pg_atomic_init_u32(&ev.pipeline_early_finished, 0);

			ev.successor_offset = edge_cursor;
			ev.successor_count = es.successors.count;
			if (!es.successors.empty())
			{
				const auto succ_ids = es.successors.ResolveSpan(plan_image_base, plan_image_bytes);
				if (succ_ids.empty())
					YAAP_ERROR("pg_yaap: invalid successors slice on EventSpec %u", id);
				for (const EventId succ : succ_ids)
				{
					if (succ >= count)
						YAAP_ERROR("pg_yaap: EventSpec %u successor %u out of range", id, succ);
					successors[edge_cursor++] = succ;
					++events[succ].dependencies_remaining;
				}
			}
		}

		PgVector<uint32_t> indegree(count);
		PgVector<EventId> ready;
		ready.reserve(count);
		for (EventId id = 0; id < count; ++id)
		{
			if (events[id].dependencies_remaining != event_specs[id].initial_deps)
				YAAP_ERROR("pg_yaap: EventSpec %u initial_deps mismatch (%u vs %u)",
				           id, events[id].dependencies_remaining, event_specs[id].initial_deps);
			indegree[id] = events[id].dependencies_remaining;
			if (indegree[id] == 0)
				ready.push_back(id);
		}
		for (size_t visited = 0; visited < ready.size(); ++visited)
		{
			const auto &ev = events[ready[visited]];
			for (uint32_t j = 0; j < ev.successor_count; ++j)
			{
				const EventId next = successors[ev.successor_offset + j];
				if (--indegree[next] == 0)
					ready.push_back(next);
			}
		}
		if (ready.size() != count)
			YAAP_ERROR("pg_yaap: compiled event graph contains a dependency cycle");

		uint32_t terminal_events = 0;
		for (EventId id = 0; id < count; ++id)
			if (events[id].successor_count == 0)
				++terminal_events;
		if (terminal_events == 0)
			YAAP_ERROR("pg_yaap: compiled event graph has no terminal event");

		/* Reverse-topological distance to terminal event(s) (0 = terminal root). */
		for (size_t r = ready.size(); r > 0; --r)
		{
			const EventId id = ready[r - 1];
			auto &ev = events[id];
			if (ev.successor_count == 0)
			{
				ev.distance_to_sink = 0;
				continue;
			}
			uint32_t best = std::numeric_limits<uint32_t>::max() - 1u;
			for (uint32_t j = 0; j < ev.successor_count; ++j)
			{
				const EventId succ = successors[ev.successor_offset + j];
				best = std::min(best, events[succ].distance_to_sink);
			}
			ev.distance_to_sink = best + 1u;
		}

		for (EventId id = 0; id < count; ++id)
			drain_order[id] = id;
		std::sort(drain_order, drain_order + count, [&](EventId a, EventId b) {
			if (events[a].distance_to_sink != events[b].distance_to_sink)
				return events[a].distance_to_sink < events[b].distance_to_sink;
			return a > b;
		});

		control->event_count = count;
		control->active_exclusive_run = INVALID_EVENT_ID;
		pg_atomic_init_u32(&control->events_remaining, count);
		Assert(!EpochStateIsActive(pg_atomic_read_membarrier_u32(&control->epoch_state)));
		pg_atomic_init_u32(&control->scheduler_busy, 0);
		pg_atomic_init_u32(&control->scheduler_dirty, 0);
	});
}

TaskScheduler::TaskScheduler(ExecCtx &ctx, DsmTaskQueue &queue,
                             const PipelineDsmLookup<Pipeline> &pipelines)
	: ctx_(ctx), queue_(queue), pipelines_(pipelines),
	  meta_pipelines_(DsaPointerIsValid(ctx.control->meta_pipeline_states_root)
		  ? static_cast<MetaPipelineShmState *>(dsa_get_address(ctx.dsa, ctx.control->meta_pipeline_states_root))
		  : nullptr),
	  events_(static_cast<EventShmState *>(dsa_get_address(ctx.dsa, ctx.control->event_states_root))),
	  successors_(static_cast<const EventId *>(dsa_get_address(ctx.dsa, ctx.control->event_successors_root))),
	  drain_order_(DsaPointerIsValid(ctx.control->event_drain_order_root)
		  ? static_cast<const EventId *>(dsa_get_address(ctx.dsa, ctx.control->event_drain_order_root))
		  : nullptr)
{
}

bool
TaskScheduler::IsMetaPipelineSaturated(uint32_t meta_pipeline_id) const noexcept
{
	if (meta_pipelines_ == nullptr || meta_pipeline_id >= ctx_.control->meta_pipeline_count)
		return false;
	return pg_atomic_read_u32(&meta_pipelines_[meta_pipeline_id].sink_saturated) != 0;
}

ExecOperator *
TaskScheduler::ResolveEventOperator(Pipeline &pipeline, const EventShmState &event) const
{
	switch (event.stage_role)
	{
		case EventStageRole::SOURCE:
			return pipeline.source;
		case EventStageRole::MID_OP:
			if (event.stage_op_idx >= pipeline.ops.size())
				YAAP_ERROR("pg_yaap: event stage_op_idx %u out of bounds (%zu)",
				           static_cast<unsigned>(event.stage_op_idx), pipeline.ops.size());
			return pipeline.ops[event.stage_op_idx];
		case EventStageRole::SINK:
			return pipeline.sink;
	}
	return nullptr;
}

bool
TaskScheduler::AdvanceOperatorWorkWave(EventId id)
{
	auto &event = events_[id];
	if (event.pipeline_id < 0)
		return false;
	Pipeline *pipeline = pipelines_.Resolve(static_cast<PipelineId>(event.pipeline_id));
	Assert(pipeline != nullptr);
	ExecOperator *target = ResolveEventOperator(*pipeline, event);
	Assert(target != nullptr);

	ScopedPipelineMaxWorkersGuard cap_guard(ctx_, pipeline->max_workers);
	uint32_t max_workers = ExecutionWorkerCount(ctx_);
	if (pipeline->max_workers > 0)
		max_workers = std::min(max_workers, pipeline->max_workers);
	if (const int cap = target->MaxThreads(ctx_); cap > 0)
		max_workers = std::min(max_workers, static_cast<uint32_t>(cap));
	max_workers = std::max<uint32_t>(1u, max_workers);

	const OperatorWorkBatchPlan batch = target->PlanNextOperatorWork(ctx_, max_workers);
	if (batch.task_count == 0)
		return false;

	const uint32_t concurrency = batch.max_concurrency > 0
		? std::min(batch.max_concurrency, max_workers)
		: std::min(batch.task_count, max_workers);
	++event.current_generation;
	event.current_dispatch_action = static_cast<uint8_t>(EventAction::OPERATOR_WORK);
	event.current_op_work_kind = batch.op_work_kind;
	event.partitioned = batch.partitioned;
	event.task_count = batch.task_count;
	event.next_task = 0;
	event.max_concurrency = std::max<uint32_t>(1u, concurrency);
	pg_atomic_write_u32(&event.tasks_remaining, batch.task_count);
	return true;
}

static void
NotifyPipelineShortCircuited(ExecCtx &ctx, const Pipeline &pipeline)
{
	if (pipeline.source != nullptr)
		pipeline.source->OnPipelineShortCircuited(ctx);
	for (auto *op : pipeline.ops)
	{
		if (op != nullptr)
			op->OnPipelineShortCircuited(ctx);
	}
	if (pipeline.sink != nullptr)
		pipeline.sink->OnPipelineShortCircuited(ctx);
}

bool
TaskScheduler::AdvanceSourceWave(EventId id)
{
	auto &event = events_[id];
	Assert(event.action == EventAction::PIPELINE_RUN && event.pipeline_id >= 0);
	Pipeline *pipeline = pipelines_.Resolve(static_cast<PipelineId>(event.pipeline_id));
	Assert(pipeline != nullptr && pipeline->source != nullptr && pipeline->sink != nullptr);
	if (!pipeline->source->HasMultiWaveSource())
		return false;
	if (IsPipelineZeroRowGated(ctx_, *pipeline))
	{
		NotifyPipelineShortCircuited(ctx_, *pipeline);
		return false;
	}

	ScopedPipelineMaxWorkersGuard cap_guard(ctx_, pipeline->max_workers);
	const uint32_t worker_budget = std::max<uint32_t>(1u, ExecutionWorkerCount(ctx_));
	uint32_t max_prep = pipeline->max_workers > 0
		? std::min(worker_budget, pipeline->max_workers)
		: worker_budget;
	if (const int cap = pipeline->source->MaxThreads(ctx_); cap > 0)
		max_prep = std::min(max_prep, static_cast<uint32_t>(cap));
	const uint32_t max_emit = std::max<uint32_t>(1u, event.stream_task_count);
	const bool saturated =
		IsMetaPipelineSaturated(event.meta_pipeline_id) ||
		pg_atomic_read_u32(&event.pipeline_early_finished) != 0 ||
		pipeline->sink->IsSinkSaturated(ctx_);

	const SourceWavePlan wave = pipeline->source->PlanNextSourceWave(
		ctx_, max_prep, max_emit, saturated);
	if (wave.task_count == 0)
		return false;

	const uint32_t cap = wave.is_stream_wave ? max_emit : max_prep;
	const uint32_t concurrency = wave.max_concurrency > 0
		? std::min(wave.max_concurrency, cap)
		: std::min(wave.task_count, cap);
	++event.current_generation;
	event.current_dispatch_action = static_cast<uint8_t>(
		wave.is_stream_wave ? EventAction::PIPELINE_RUN : EventAction::OPERATOR_WORK);
	event.current_op_work_kind = wave.is_stream_wave ? 0u : wave.op_work_kind;
	event.partitioned = wave.partitioned;
	event.task_count = wave.task_count;
	event.next_task = 0;
	event.max_concurrency = std::max<uint32_t>(1u, concurrency);
	pg_atomic_write_u32(&event.tasks_remaining, wave.task_count);
	return true;
}

bool
TaskScheduler::Activate(EventId id)
{
	if (id >= ctx_.control->event_count) [[unlikely]]
		YAAP_ERROR("pg_yaap: Activate event_id %u out of range (%u)",
		           id, ctx_.control->event_count);
	auto &event = events_[id];
	if (event.phase != SharedEventPhase::WAITING || event.dependencies_remaining != 0) [[unlikely]]
		YAAP_ERROR("pg_yaap: invalid event activation transition on event %u (phase=%u, deps=%u)",
		           id, static_cast<unsigned>(event.phase), event.dependencies_remaining);
	const uint32_t trace_pid = event.pipeline_id >= 0
		? static_cast<uint32_t>(event.pipeline_id)
		: YAAP_TRACE_INVALID_ID;

	switch (event.action)
	{
		case EventAction::BARRIER:
		{
			event.task_count = 0;
			event.next_task = 0;
			event.max_concurrency = 0;
			event.partitioned = false;
			event.current_dispatch_action = static_cast<uint8_t>(EventAction::BARRIER);
			event.current_op_work_kind = 0;
			event.phase = SharedEventPhase::RUNNING;
			event.activated_by = ctx_.worker_index;
			pg_atomic_write_u32(&event.tasks_remaining, 0);
			YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   trace_pid, id,
			                   YaapTracePackEventArg(static_cast<uint8_t>(event.action), 0));
			return true;
		}

		case EventAction::OPERATOR_WORK:
		{
			if (ctx_.control->active_exclusive_run != INVALID_EVENT_ID)
				return false;
			event.phase = SharedEventPhase::RUNNING;
			event.activated_by = ctx_.worker_index;
			if (!AdvanceOperatorWorkWave(id))
			{
				event.task_count = 0;
				event.next_task = 0;
				event.max_concurrency = 0;
				pg_atomic_write_u32(&event.tasks_remaining, 0);
			}
			YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   trace_pid, id,
			                   YaapTracePackEventArg(static_cast<uint8_t>(event.action), event.task_count));
			return true;
		}

		case EventAction::PIPELINE_RUN:
		{
			Assert(event.pipeline_id >= 0);
			const PipelineId pid = static_cast<PipelineId>(event.pipeline_id);
			Pipeline *pipeline = pipelines_.Resolve(pid);
			Assert(pipeline != nullptr && pipeline->source != nullptr && pipeline->sink != nullptr);

			const bool exclusive = PipelineNeedsExclusiveRun(*pipeline);
			if (exclusive)
			{
				if (ctx_.control->active_exclusive_run != INVALID_EVENT_ID)
					return false;
				ctx_.control->active_exclusive_run = id;
			}

			{
				ScopedPipelineMaxWorkersGuard cap_guard(ctx_, pipeline->max_workers);
				pipeline->source->InitializeSharedSourceState(ctx_);
			}
			for (auto *op : pipeline->ops)
				op->InitializeSharedOperatorState(ctx_);
			pipeline->sink->InitializeSharedSinkState(ctx_);

			uint32_t tasks = ExecutionWorkerCount(ctx_);
			auto limit = [&](int cap) {
				if (cap > 0)
					tasks = std::min(tasks, static_cast<uint32_t>(cap));
			};
			if (pipeline->max_workers > 0)
				tasks = std::min(tasks, pipeline->max_workers);
			{
				ScopedPipelineMaxWorkersGuard cap_guard(ctx_, pipeline->max_workers);
				limit(pipeline->source->ParallelSource() ? pipeline->source->MaxThreads(ctx_) : 1);
			}
			for (auto *op : pipeline->ops)
				limit(op->MaxThreads(ctx_));
			limit(pipeline->sink->MaxThreads(ctx_));
			tasks = std::max<uint32_t>(1u, tasks);

			event.stream_task_count = tasks;
			event.phase = SharedEventPhase::RUNNING;
			event.activated_by = ctx_.worker_index;

			if (IsPipelineZeroRowGated(ctx_, *pipeline))
			{
				NotifyPipelineShortCircuited(ctx_, *pipeline);
				event.task_count = 0;
				event.next_task = 0;
				event.max_concurrency = 0;
				event.partitioned = false;
				pg_atomic_write_u32(&event.tasks_remaining, 0);
			}
			else if (pipeline->source->HasMultiWaveSource())
			{
				if (!AdvanceSourceWave(id))
				{
					NotifyPipelineShortCircuited(ctx_, *pipeline);
					event.task_count = 0;
					event.next_task = 0;
					event.max_concurrency = 0;
					pg_atomic_write_u32(&event.tasks_remaining, 0);
				}
			}
			else if (IsMetaPipelineSaturated(event.meta_pipeline_id) ||
			         pipeline->sink->IsSinkSaturated(ctx_))
			{
				NotifyPipelineShortCircuited(ctx_, *pipeline);
				event.task_count = 0;
				event.next_task = 0;
				event.max_concurrency = 0;
				event.partitioned = false;
				pg_atomic_write_u32(&event.tasks_remaining, 0);
			}
			else
			{
				++event.current_generation;
				event.current_dispatch_action = static_cast<uint8_t>(EventAction::PIPELINE_RUN);
				event.current_op_work_kind = 0;
				event.partitioned = false;
				event.task_count = tasks;
				event.next_task = 0;
				event.max_concurrency = tasks;
				pg_atomic_write_u32(&event.tasks_remaining, tasks);
			}

			YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_READY,
			                   YaapTraceCategory::EXECUTION,
			                   pid, YAAP_TRACE_INVALID_ID, 0);
			YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   pid, id,
			                   YaapTracePackEventArg(static_cast<uint8_t>(event.action), event.task_count));
			YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   pid, YAAP_TRACE_INVALID_ID, event.task_count);
			return true;
		}

		case EventAction::SINK_COMBINE:
		case EventAction::SINK_FINALIZE:
		{
			if (ctx_.control->active_exclusive_run != INVALID_EVENT_ID)
				return false;
			Assert(event.pipeline_id >= 0);
			const PipelineId pid = static_cast<PipelineId>(event.pipeline_id);
			Pipeline *pipeline = pipelines_.Resolve(pid);
			Assert(pipeline != nullptr && pipeline->sink != nullptr);

			/* Ensure shared sink state exists even if every producer pipeline in
			 * the MetaPipeline short-circuited with 0 tasks. */
			pipeline->sink->InitializeSharedSinkState(ctx_);

			MetaPipelineShmState *meta =
				(meta_pipelines_ != nullptr && event.meta_pipeline_id < ctx_.control->meta_pipeline_count)
					? &meta_pipelines_[event.meta_pipeline_id]
					: nullptr;
			const uint32_t used_slots = meta != nullptr
				? pg_atomic_read_u32(&meta->used_slot_count)
				: ExecutionWorkerCount(ctx_);

			SinkTaskPlan plan{0, 0, false};
			if (event.action == EventAction::SINK_COMBINE)
			{
				if (!pipeline->sink->CombineIsTrivial() && used_slots > 0)
					plan = pipeline->sink->GetCombineTaskPlan(ctx_, used_slots);
			}
			else
			{
				if (meta != nullptr && pg_atomic_exchange_u32(&meta->finalized_once, 1) != 0)
					YAAP_ERROR("pg_yaap: SINK_FINALIZE activated more than once for MetaPipeline %u",
					           event.meta_pipeline_id);
				plan = pipeline->sink->GetFinalizeTaskPlan(ctx_, std::max<uint32_t>(1u, used_slots));
			}

			if (plan.task_count != 0 &&
			    (plan.worker_count == 0 || plan.worker_count > ExecutionWorkerCount(ctx_)))
				YAAP_ERROR("pg_yaap: operator returned an invalid sink task plan");

			++event.current_generation;
			event.current_dispatch_action = static_cast<uint8_t>(event.action);
			event.current_op_work_kind = 0;
			event.task_count = plan.task_count;
			event.next_task = 0;
			event.max_concurrency = plan.worker_count;
			event.partitioned = plan.partitioned;
			event.phase = SharedEventPhase::RUNNING;
			event.activated_by = ctx_.worker_index;
			pg_atomic_write_u32(&event.tasks_remaining, plan.task_count);
			YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   pid, id,
			                   YaapTracePackEventArg(static_cast<uint8_t>(event.action), plan.task_count));
			return true;
		}
	}
	return false;
}

void
TaskScheduler::FinishEvent(EventId id)
{
	if (id >= ctx_.control->event_count) [[unlikely]]
		YAAP_ERROR("pg_yaap: FinishEvent event_id %u out of range (%u)",
		           id, ctx_.control->event_count);
	auto &event = events_[id];
	if (event.phase != SharedEventPhase::RUNNING) [[unlikely]]
		YAAP_ERROR("pg_yaap: invalid event finish transition on event %u (phase=%u)",
		           id, static_cast<unsigned>(event.phase));
	const uint32_t rem_tasks = pg_atomic_read_membarrier_u32(&event.tasks_remaining);
	const uint32_t inflight_tasks = pg_atomic_read_membarrier_u32(&event.tasks_in_flight);
	if (rem_tasks != 0 || inflight_tasks != 0) [[unlikely]]
		YAAP_ERROR("pg_yaap: finishing event %u with active tasks (remaining=%u, in_flight=%u)",
		           id, rem_tasks, inflight_tasks);
	const uint32_t trace_pid = event.pipeline_id >= 0
		? static_cast<uint32_t>(event.pipeline_id)
		: YAAP_TRACE_INVALID_ID;

	if (event.action == EventAction::PIPELINE_RUN && event.pipeline_id >= 0)
	{
		ReleaseRunInputs(ctx_, *pipelines_.Resolve(static_cast<PipelineId>(event.pipeline_id)));
		if (ctx_.control->active_exclusive_run == id)
			ctx_.control->active_exclusive_run = INVALID_EVENT_ID;
	}

	/* Keep event phase, successor dependencies, and events_remaining in sync
	 * even when Stopping() is set so no event is left half-finished. */
	event.phase = SharedEventPhase::FINISHED;
	event.completed_by = ctx_.worker_index;
	YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_FINISH,
	                   YaapTraceCategory::SCHEDULER,
	                   trace_pid, id,
	                   YaapTracePackEventArg(static_cast<uint8_t>(event.action), event.task_count));
	const bool is_non_sink_member_run =
		event.action == EventAction::PIPELINE_RUN &&
		event.pipeline_id >= 0 &&
		meta_pipelines_ != nullptr &&
		event.meta_pipeline_id < ctx_.control->meta_pipeline_count &&
		meta_pipelines_[event.meta_pipeline_id].sink_pipeline_id != event.pipeline_id;
	if ((event.action == EventAction::SINK_FINALIZE && event.pipeline_id >= 0) ||
	    is_non_sink_member_run)
	{
		YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_FINISH,
		                   YaapTraceCategory::EXECUTION,
		                   trace_pid, YAAP_TRACE_INVALID_ID, 0);
	}
	for (uint32_t j = 0; j < event.successor_count; ++j)
	{
		const EventId succ_id = successors_[event.successor_offset + j];
		auto &next = events_[succ_id];
		if (next.dependencies_remaining == 0 || next.phase != SharedEventPhase::WAITING) [[unlikely]]
			YAAP_ERROR("pg_yaap: invalid successor state on event %u from %u (phase=%u, deps=%u)",
			           succ_id, id, static_cast<unsigned>(next.phase), next.dependencies_remaining);
		--next.dependencies_remaining;
	}
	const uint32_t prev_events_rem = pg_atomic_fetch_sub_u32(&ctx_.control->events_remaining, 1);
	if (prev_events_rem == 0) [[unlikely]]
		YAAP_ERROR("pg_yaap: events_remaining underflow on event %u", id);
	if (prev_events_rem == 1)
		WakeProcessCached(ctx_.control->leader_pid, ctx_.control->leader_proc);
}

bool
TaskScheduler::DispatchReadyTasks()
{
	uint32_t pushed_count = 0;
	const uint32_t total_events = ctx_.control->event_count;
	/* Prioritize barrier-completing work (SINK_FINALIZE -> SINK_COMBINE ->
	 * OPERATOR_WORK -> PIPELINE_RUN) and within each action prioritize events
	 * closer to the terminal output sink (drain_order_). */
	static constexpr EventAction kDispatchOrder[4] = {
		EventAction::SINK_FINALIZE,
		EventAction::SINK_COMBINE,
		EventAction::OPERATOR_WORK,
		EventAction::PIPELINE_RUN,
	};
	for (EventAction want_action : kDispatchOrder)
	{
		for (uint32_t ord = 0; ord < total_events && !Stopping(ctx_.control); ++ord)
		{
			const EventId id = (drain_order_ != nullptr)
				? drain_order_[ord]
				: static_cast<EventId>(total_events - 1u - ord);
			auto &event = events_[id];
			if (event.phase != SharedEventPhase::RUNNING ||
			    static_cast<EventAction>(event.current_dispatch_action) != want_action)
				continue;
			while (event.next_task < event.task_count &&
			       pg_atomic_read_membarrier_u32(&event.tasks_in_flight) < event.max_concurrency)
			{
				const uint32_t index = event.next_task;
				TaskDescriptor desc{};
				desc.pipeline_id = static_cast<uint32_t>(event.pipeline_id);
				desc.event_id = id;
				desc.partition_id = event.partitioned ? index : UINT32_MAX;
				desc.task_index = index;
				desc.stage_op_idx = event.stage_op_idx;
				desc.generation = event.current_generation;
				desc.action = event.current_dispatch_action;
				desc.op_work_kind = event.current_op_work_kind;
				desc.stage_role = static_cast<uint8_t>(event.stage_role);
				desc.flags = 0;
				pg_atomic_add_fetch_u32(&event.tasks_in_flight, 1);
				if (!queue_.TryPush(desc, false))
				{
					pg_atomic_sub_fetch_u32(&event.tasks_in_flight, 1);
					if (pushed_count > 0)
						queue_.WakeIdleWorkers(pushed_count);
					return pushed_count > 0;
				}
				YAAP_TRACE_INSTANT(YaapTraceEventType::TASK_ENQUEUE,
				                   YaapTraceCategory::SCHEDULER,
				                   desc.pipeline_id, desc.task_index,
				                   YaapTracePackTaskArg(desc.event_id, desc.action, desc.partition_id));
				++event.next_task;
				++pushed_count;
			}
		}
	}
	if (pushed_count > 0)
		queue_.WakeIdleWorkers(pushed_count);
	return pushed_count > 0;
}

bool
TaskScheduler::Advance()
{
	auto *control = ctx_.control;
	volatile bool progress = false;

	for (;;)
	{
		if (!EpochStateIsActive(pg_atomic_read_membarrier_u32(&control->epoch_state)) ||
			pg_atomic_read_u32(&control->events_remaining) == 0 || Stopping(control))
			return progress;
		uint32_t expected = 0;
		if (!pg_atomic_compare_exchange_u32(&control->scheduler_busy, &expected, 1))
			return progress;

		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
			const uint32_t worker_budget = ExecutionWorkerCount(ctx_);
			const uint32_t total_events = control->event_count;
			do
			{
				pg_atomic_write_membarrier_u32(&control->scheduler_dirty, 0);
				bool changed;
				do
				{
					changed = false;
					bool any_running = false;
					uint32_t running_concurrency = 0;
					for (EventId id = 0; id < total_events && !Stopping(control); ++id)
					{
						auto &event = events_[id];
						if (event.phase == SharedEventPhase::WAITING &&
							event.dependencies_remaining == 0 &&
							event.action != EventAction::PIPELINE_RUN)
						{
							changed |= Activate(id);
						}
						if (event.phase == SharedEventPhase::RUNNING &&
							pg_atomic_read_membarrier_u32(&event.tasks_remaining) == 0)
						{
							if (event.action == EventAction::OPERATOR_WORK && AdvanceOperatorWorkWave(id))
							{
								changed = true;
							}
							else if (event.action == EventAction::PIPELINE_RUN && AdvanceSourceWave(id))
							{
								changed = true;
							}
							else
							{
								FinishEvent(id);
								changed = true;
							}
						}
						if (event.phase == SharedEventPhase::RUNNING)
						{
							any_running = true;
							running_concurrency += event.max_concurrency;
						}
					}

					const bool over_soft_memory = PipelineMemoryOverSoftLimit(ctx_.dsa, control);
					const bool can_admit_run = !Stopping(control) &&
						(!any_running ||
						 (control->active_exclusive_run == INVALID_EVENT_ID &&
						  !over_soft_memory &&
						  running_concurrency < worker_budget));

					if (can_admit_run)
					{
						/* Explicit topological drain-first priority (smallest
						 * distance_to_sink first via drain_order_). */
						for (uint32_t ord = 0; ord < total_events && !Stopping(control); ++ord)
						{
							const EventId id = (drain_order_ != nullptr)
								? drain_order_[ord]
								: static_cast<EventId>(total_events - 1u - ord);
							auto &event = events_[id];
							if (event.phase != SharedEventPhase::WAITING ||
								event.dependencies_remaining != 0 ||
								event.action != EventAction::PIPELINE_RUN ||
								event.pipeline_id < 0)
								continue;

							const Pipeline *candidate =
								pipelines_.Resolve(static_cast<PipelineId>(event.pipeline_id));
							const bool candidate_exclusive =
								candidate != nullptr && PipelineNeedsExclusiveRun(*candidate);
							if (candidate_exclusive && any_running)
								continue;

							if (Activate(id))
							{
								changed = true;
								if (event.phase == SharedEventPhase::RUNNING &&
								    pg_atomic_read_membarrier_u32(&event.tasks_remaining) > 0)
								{
									any_running = true;
									running_concurrency += event.max_concurrency;
									if (candidate_exclusive || over_soft_memory ||
									    running_concurrency >= worker_budget)
										break;
								}
							}
						}
					}
					progress |= changed;
				} while (changed && !Stopping(control));
				progress |= DispatchReadyTasks();
			} while (!Stopping(control) &&
			         pg_atomic_exchange_u32(&control->scheduler_dirty, 0) != 0);
			});
		}
		PG_CATCH();
		{
			if (control->active_exclusive_run != INVALID_EVENT_ID)
				control->active_exclusive_run = INVALID_EVENT_ID;
			pg_atomic_write_membarrier_u32(&control->shutdown_requested, 1);
			pg_atomic_write_membarrier_u32(&control->scheduler_busy, 0);
			queue_.WakeRegisteredWorkers();
			WakeProcessCached(control->leader_pid, control->leader_proc);
			PG_RE_THROW();
		}
		PG_END_TRY();
		pg_atomic_write_membarrier_u32(&control->scheduler_busy, 0);

		/* Close the dirty-publication vs. busy-release window: if a worker set
		 * scheduler_dirty after our final exchange(scheduler_dirty, 0) == 0 but
		 * before scheduler_busy dropped to 0, that worker lost the CAS on
		 * scheduler_busy and may have gone to sleep (and a non-participating
		 * leader does not re-call Advance() before WaitLatch). Re-check dirty
		 * after the full barrier above and iteratively re-acquire ownership. */
		if (Stopping(control) ||
		    !EpochStateIsActive(pg_atomic_read_membarrier_u32(&control->epoch_state)) ||
		    pg_atomic_read_u32(&control->events_remaining) == 0 ||
		    pg_atomic_read_membarrier_u32(&control->scheduler_dirty) == 0)
			break;
	}
	return progress;
}

void
TaskScheduler::CompleteTask(EventId id)
{
	if (id >= ctx_.control->event_count) [[unlikely]]
		YAAP_ERROR("pg_yaap: CompleteTask event_id %u out of range (%u)",
		           id, ctx_.control->event_count);
	auto &event = events_[id];
	const uint32_t prev_in_flight = pg_atomic_fetch_sub_u32(&event.tasks_in_flight, 1);
	const uint32_t prev_rem = pg_atomic_fetch_sub_u32(&event.tasks_remaining, 1);
	if (prev_in_flight == 0 || prev_rem == 0) [[unlikely]]
		YAAP_ERROR("pg_yaap: CompleteTask counter underflow on event %u (prev_in_flight=%u, prev_rem=%u)",
		           id, prev_in_flight, prev_rem);
	const uint32_t in_flight = prev_in_flight - 1u;
	const uint32_t rem = prev_rem - 1u;
	if (rem == 0 || rem > in_flight)
	{
		pg_atomic_write_membarrier_u32(&ctx_.control->scheduler_dirty, 1);
	}
}

}  /* namespace pg_yaap::pipeline */
