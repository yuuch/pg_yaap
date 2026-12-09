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
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"

namespace pg_yaap::pipeline {

namespace {

constexpr uint32_t kEventsPerPipeline = 3;

PipelineId EventPipeline(EventId id)
{
	return static_cast<PipelineId>(id / kEventsPerPipeline);
}

TaskKind EventKind(EventId id)
{
	return static_cast<TaskKind>(id % kEventsPerPipeline + 1);
}

bool Stopping(PipelineSharedControl *control)
{
	return pg_atomic_read_u32(&control->shutdown_requested) != 0;
}

bool PipelineNeedsExclusiveRun(const Pipeline &pipeline)
{
	if (pipeline.source->RequiresExclusivePipelineRun() ||
		pipeline.sink->RequiresExclusivePipelineRun())
		return true;
	return std::any_of(pipeline.ops.begin(), pipeline.ops.end(),
		[](const ExecOperator *op) {
			return op->RequiresExclusivePipelineRun();
		});
}

void ReleaseRunInputs(ExecCtx &ctx, Pipeline &pipeline)
{
	pipeline.source->ReleaseAfterConsumerRun(ctx);
	for (auto *op : pipeline.ops)
		op->ReleaseAfterConsumerRun(ctx);
}

}  /* namespace */

void
TaskScheduler::BuildEvents(const void *plan_image_base,
                           uint32_t plan_image_bytes,
                           ExecCtx &ctx)
{
	/* Wrap C++ containers (PgVector, PgUnorderedMap) inside InvokeWithCppToPgBridge
	 * and throw YaapPgError via YAAP_ERROR(...) so all destructors unwind cleanly
	 * BEFORE PostgreSQL ereport(ERROR) siglongjmps (AGENTS.md §7(a)). */
	yaap::postgres::InvokeWithCppToPgBridge([&]() {
		if (plan_image_base == nullptr || plan_image_bytes < sizeof(CompiledPlanHeader))
			YAAP_ERROR("pg_yaap: CompiledPlanImage is missing during BuildEvents");

		const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_image_base);
		if (hdr->magic != yaap::core::kCompiledPlanMagic ||
		    hdr->binary_abi_tag != kCompiledPlanBinaryAbiTag ||
		    hdr->total_bytes != plan_image_bytes ||
		    hdr->num_pipelines == 0)
			YAAP_ERROR("pg_yaap: invalid CompiledPlanHeader during BuildEvents");

		const PipelineSpec *pipelines = hdr->pipelines.Resolve(plan_image_base, plan_image_bytes);
		const OpDescriptor *stages = hdr->stages.Resolve(plan_image_base, plan_image_bytes);
		if (pipelines == nullptr || stages == nullptr)
			YAAP_ERROR("pg_yaap: CompiledPlanImage missing pipelines or stages during BuildEvents");

		const auto count = static_cast<EventId>(hdr->num_pipelines) * kEventsPerPipeline;
		Assert(count > 0);
		auto *control = ctx.control;

		PgVector<std::pair<EventId, EventId>> edges;
		PgUnorderedMap<OperatorId, PipelineId> sink_owners;
		for (uint32_t idx = 0; idx < hdr->num_pipelines; ++idx)
		{
			const PipelineSpec &ps = pipelines[idx];
			if (ps.stage_count < 2 || ps.stage_offset + ps.stage_count > hdr->num_stages)
				YAAP_ERROR("pg_yaap: pipeline %d is missing source or sink", ps.pipeline_id);
			const PipelineId pid = static_cast<PipelineId>(ps.pipeline_id);
			const OperatorId sink_op_id = stages[ps.stage_offset + ps.stage_count - 1].operator_id;
			const auto [it, inserted] = sink_owners.emplace(sink_op_id, pid);
			if (!inserted)
				YAAP_ERROR("pg_yaap: sink operator shared by pipelines %u and %u without a shared sink-group contract",
					it->second, pid);
			const EventId run = static_cast<EventId>(pid) * kEventsPerPipeline;
			edges.emplace_back(run, run + 1);
			edges.emplace_back(run + 1, run + 2);
			if (!ps.depends_on.empty())
			{
				const uint32_t *deps = ps.depends_on.Resolve(plan_image_base, plan_image_bytes);
				if (deps == nullptr)
					YAAP_ERROR("pg_yaap: invalid depends_on slice on pipeline %u", pid);
				for (uint32_t d = 0; d < ps.depends_on.count; ++d)
				{
					const uint32_t dep = deps[d];
					if (dep >= hdr->num_pipelines)
						YAAP_ERROR("pg_yaap: invalid pipeline dependency %u", dep);
					edges.emplace_back(static_cast<EventId>(dep) * kEventsPerPipeline + 2, run);
				}
			}
		}
		std::sort(edges.begin(), edges.end());
		edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

		control->event_states_root = dsa_allocate0(ctx.dsa, count * sizeof(EventShmState));
		auto *events = static_cast<EventShmState *>(dsa_get_address(ctx.dsa, control->event_states_root));
		control->event_successors_root = dsa_allocate(ctx.dsa, edges.size() * sizeof(EventId));
		auto *successors = static_cast<EventId *>(dsa_get_address(ctx.dsa, control->event_successors_root));
		control->event_drain_order_root = dsa_allocate(ctx.dsa, count * sizeof(EventId));
		auto *drain_order = static_cast<EventId *>(dsa_get_address(ctx.dsa, control->event_drain_order_root));

		for (size_t index = 0; index < edges.size(); ++index)
		{
			const auto [from, to] = edges[index];
			auto &event = events[from];
			if (event.successor_count++ == 0)
				event.successor_offset = static_cast<uint32_t>(index);
			successors[index] = to;
			++events[to].dependencies_remaining;
		}

		PgVector<uint32_t> indegree(count);
		PgVector<EventId> ready;
		ready.reserve(count);
		for (EventId id = 0; id < count; ++id)
		{
			auto &event = events[id];
			event.distance_to_sink = 0;
			event.phase = SharedEventPhase::WAITING;
			event.activated_by = -1;
			event.completed_by = -1;
			pg_atomic_init_u32(&event.sink_saturated, 0);
			pg_atomic_init_u32(&event.tasks_remaining, 0);
			pg_atomic_init_u32(&event.tasks_in_flight, 0);
			indegree[id] = event.dependencies_remaining;
			if (indegree[id] == 0)
				ready.push_back(id);
		}
		for (size_t visited = 0; visited < ready.size(); ++visited)
		{
			const auto &event = events[ready[visited]];
			for (uint32_t j = 0; j < event.successor_count; ++j)
			{
				const EventId next = successors[event.successor_offset + j];
				if (--indegree[next] == 0)
					ready.push_back(next);
			}
		}
		if (ready.size() != count)
			YAAP_ERROR("pg_yaap: pipeline event graph contains a dependency cycle");
		uint32_t terminal_events = 0;
		for (EventId id = 0; id < count; ++id)
			if (events[id].successor_count == 0)
				++terminal_events;
		if (terminal_events == 0)
			YAAP_ERROR("pg_yaap: pipeline event graph has no terminal event");

		/* Compute explicit reverse-topological distance to terminal sink(s)
		 * (0 = terminal root FINALIZE; smaller = closer to final output).
		 * This removes any implicit assumption about PipelineCompiler's
		 * PipelineId numbering direction and guarantees true drain-first priority. */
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
		pg_atomic_init_u32(&control->scheduler_started, 0);
		pg_atomic_init_u32(&control->scheduler_busy, 0);
		pg_atomic_init_u32(&control->scheduler_dirty, 0);
	});
}

TaskScheduler::TaskScheduler(ExecCtx &ctx, DsmTaskQueue &queue,
                             const PipelineDsmLookup<Pipeline> &pipelines)
	: ctx_(ctx), queue_(queue), pipelines_(pipelines),
	  events_(static_cast<EventShmState *>(dsa_get_address(ctx.dsa, ctx.control->event_states_root))),
	  successors_(static_cast<const EventId *>(dsa_get_address(ctx.dsa, ctx.control->event_successors_root))),
	  drain_order_(DsaPointerIsValid(ctx.control->event_drain_order_root)
		  ? static_cast<const EventId *>(dsa_get_address(ctx.dsa, ctx.control->event_drain_order_root))
		  : nullptr)
{
}

bool
TaskScheduler::AdvanceRunStage(EventId id)
{
	auto &event = events_[id];
	const PipelineId pid = EventPipeline(id);
	auto *pipeline = pipelines_.Resolve(pid);
	Assert(pipeline != nullptr);
	const uint32_t worker_budget = ExecutionWorkerCount(ctx_);

	auto arm_wave = [&](RunSubKind sub_kind, uint8_t stage_op, uint32_t wave_tasks) {
		Assert(wave_tasks > 0 && wave_tasks <= worker_budget);
		event.run_sub_kind = static_cast<uint8_t>(sub_kind);
		event.run_stage_op = stage_op;
		event.partitioned = false;
		event.task_count = wave_tasks;
		event.next_task = 0;
		event.max_concurrency = wave_tasks;
		if (sub_kind != RunSubKind::OP_PREPARE)
			event.sink_task_count = std::max(event.sink_task_count, wave_tasks);
		pg_atomic_write_u32(&event.tasks_remaining, wave_tasks);
	};

	if (event.run_phase == 0)
	{
		while (event.run_stage_op < pipeline->ops.size())
		{
			auto *op = pipeline->ops[event.run_stage_op];
			uint32_t max_prep = worker_budget;
			if (const int cap = op->MaxThreads(ctx_); cap > 0)
				max_prep = std::min(max_prep, static_cast<uint32_t>(cap));
			const OperatorSubStagePlan sub = op->NextPreStreamSubStage(ctx_, max_prep);
			if (sub.task_count > 0)
			{
				arm_wave(sub.sub_kind, event.run_stage_op, std::min(sub.task_count, max_prep));
				return true;
			}
			++event.run_stage_op;
		}
		event.run_phase = 1;
		event.run_stage_op = 0;
		arm_wave(RunSubKind::STREAM_SOURCE, 0, event.stream_task_count);
		return true;
	}

	if (event.run_phase == 1)
	{
		event.run_phase = 2;
		event.run_stage_op = 0;
	}

	if (pg_atomic_read_u32(&event.sink_saturated) != 0 ||
		pipeline->sink->IsSinkSaturated(ctx_))
	{
		for (size_t i = event.run_stage_op; i < pipeline->ops.size(); ++i)
			pipeline->ops[i]->AbandonPostStreamDrain(ctx_);
		event.run_stage_op = static_cast<uint8_t>(pipeline->ops.size());
		return false;
	}

	while (event.run_stage_op < pipeline->ops.size())
	{
		const uint8_t op_idx = event.run_stage_op;
		auto *op = pipeline->ops[op_idx];
		uint32_t max_prep = worker_budget;
		if (const int cap = op->MaxThreads(ctx_); cap > 0)
			max_prep = std::min(max_prep, static_cast<uint32_t>(cap));

		uint32_t max_emit = worker_budget;
		auto limit_emit = [&](int cap) {
			if (cap > 0)
				max_emit = std::min(max_emit, static_cast<uint32_t>(cap));
		};
		for (size_t k = op_idx; k < pipeline->ops.size(); ++k)
			limit_emit(pipeline->ops[k]->MaxThreads(ctx_));
		limit_emit(pipeline->sink->MaxThreads(ctx_));

		const OperatorSubStagePlan sub = op->NextPostStreamSubStage(ctx_, max_prep, max_emit);
		if (sub.task_count > 0)
		{
			const uint32_t cap = (sub.sub_kind == RunSubKind::OP_PREPARE) ? max_prep : max_emit;
			arm_wave(sub.sub_kind, op_idx, std::min(sub.task_count, cap));
			return true;
		}
		++event.run_stage_op;
	}
	return false;
}

bool
TaskScheduler::Activate(EventId id)
{
	auto &event = events_[id];
	const PipelineId pid = EventPipeline(id);
	auto *pipeline = pipelines_.Resolve(pid);
	Assert(pipeline != nullptr && pipeline->source != nullptr && pipeline->sink != nullptr);
	const TaskKind kind = EventKind(id);
	SinkTaskPlan plan{0, 0, false};
	switch (kind)
	{
		case TaskKind::RUN:
		{
			const bool exclusive = PipelineNeedsExclusiveRun(*pipeline);
			if (exclusive)
			{
				if (ctx_.control->active_exclusive_run != INVALID_EVENT_ID)
					return false;
				ctx_.control->active_exclusive_run = id;
			}

			pipeline->source->InitializeSharedSourceState(ctx_);
			for (auto *op : pipeline->ops)
				op->InitializeSharedOperatorState(ctx_);
			pipeline->sink->InitializeSharedSinkState(ctx_);
			uint32_t tasks = ExecutionWorkerCount(ctx_);
			auto limit = [&](int cap) {
				if (cap > 0)
					tasks = std::min(tasks, static_cast<uint32_t>(cap));
			};
			limit(pipeline->source->ParallelSource() ? pipeline->source->MaxThreads(ctx_) : 1);
			for (auto *op : pipeline->ops)
				limit(op->MaxThreads(ctx_));
			limit(pipeline->sink->MaxThreads(ctx_));
			if (pipeline->ops.size() > UINT8_MAX)
				YAAP_ERROR("pg_yaap: pipeline operator chain exceeds stage index range");
			for (auto *op : pipeline->ops)
				op->ActivateOperatorRun(ctx_, tasks);
			event.stream_task_count = tasks;
			event.sink_task_count = tasks;
			event.run_phase = 0;
			event.run_stage_op = 0;
			event.run_sub_kind = static_cast<uint8_t>(RunSubKind::STREAM_SOURCE);
			pg_atomic_write_u32(&event.sink_saturated, 0);
			event.phase = SharedEventPhase::RUNNING;
			event.activated_by = ctx_.worker_index;
			if (!AdvanceRunStage(id))
				pg_atomic_write_u32(&event.tasks_remaining, 0);
			YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_READY,
			                   YaapTraceCategory::EXECUTION,
			                   pid, YAAP_TRACE_INVALID_ID, 0);
			YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   pid, id,
			                   YaapTracePackEventArg(static_cast<uint8_t>(kind), event.stream_task_count));
			YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_SCHEDULE,
			                   YaapTraceCategory::SCHEDULER,
			                   pid, YAAP_TRACE_INVALID_ID, event.stream_task_count);
			return true;
		}
		case TaskKind::COMBINE:
			if (!pipeline->sink->CombineIsTrivial())
				plan = pipeline->sink->GetCombineTaskPlan(ctx_, events_[id - 1].sink_task_count);
			break;
		case TaskKind::FINALIZE:
			plan = pipeline->sink->GetFinalizeTaskPlan(ctx_, events_[id - 2].sink_task_count);
			break;
	}

	if (plan.task_count != 0 &&
		(plan.worker_count == 0 || plan.worker_count > ExecutionWorkerCount(ctx_)))
		YAAP_ERROR("pg_yaap: operator returned an invalid sink task plan");
	event.task_count = plan.task_count;
	event.next_task = 0;
	event.max_concurrency = plan.worker_count;
	event.partitioned = plan.partitioned;
	event.run_sub_kind = 0;
	event.run_stage_op = 0;
	event.phase = SharedEventPhase::RUNNING;
	event.activated_by = ctx_.worker_index;
	/* The complete logical count precedes publication of the first task. */
	pg_atomic_write_u32(&event.tasks_remaining, plan.task_count);
	YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_SCHEDULE,
	                   YaapTraceCategory::SCHEDULER,
	                   pid, id,
	                   YaapTracePackEventArg(static_cast<uint8_t>(kind), plan.task_count));
	return true;
}

void
TaskScheduler::FinishEvent(EventId id)
{
	auto &event = events_[id];
	const PipelineId pid = EventPipeline(id);
	const TaskKind kind = EventKind(id);
	if (kind == TaskKind::RUN)
	{
		ReleaseRunInputs(ctx_, *pipelines_.Resolve(pid));
		if (ctx_.control->active_exclusive_run == id)
			ctx_.control->active_exclusive_run = INVALID_EVENT_ID;
		dsa_trim(ctx_.dsa);
	}

	if (Stopping(ctx_.control))
		return;
	event.phase = SharedEventPhase::FINISHED;
	event.completed_by = ctx_.worker_index;
	const uint32_t finish_tasks = (kind == TaskKind::RUN) ? event.sink_task_count : event.task_count;
	YAAP_TRACE_INSTANT(YaapTraceEventType::EVENT_FINISH,
	                   YaapTraceCategory::SCHEDULER,
	                   pid, id,
	                   YaapTracePackEventArg(static_cast<uint8_t>(kind), finish_tasks));
	if (kind == TaskKind::FINALIZE)
	{
		YAAP_TRACE_INSTANT(YaapTraceEventType::PIPELINE_FINISH,
		                   YaapTraceCategory::EXECUTION,
		                   pid, YAAP_TRACE_INVALID_ID, 0);
	}
	for (uint32_t j = 0; j < event.successor_count; ++j)
	{
		auto &next = events_[successors_[event.successor_offset + j]];
		Assert(next.dependencies_remaining > 0 && next.phase == SharedEventPhase::WAITING);
		--next.dependencies_remaining;
	}
	if (pg_atomic_sub_fetch_u32(&ctx_.control->events_remaining, 1) == 0)
		WakeProcessCached(ctx_.control->leader_pid, ctx_.control->leader_proc);
}

bool
TaskScheduler::DispatchReadyTasks()
{
	uint32_t pushed_count = 0;
	const uint32_t total_events = ctx_.control->event_count;
	/* Prioritize barrier-completing work (FINALIZE -> COMBINE -> RUN) and
	 * within each kind prioritize events closer to the terminal sink
	 * (drain_order_) so lightweight completions and downstream consumers
	 * never queue behind heavy upstream scans. */
	static constexpr TaskKind kDispatchOrder[3] = {
		TaskKind::FINALIZE,
		TaskKind::COMBINE,
		TaskKind::RUN,
	};
	for (TaskKind want_kind : kDispatchOrder)
	{
		for (uint32_t ord = 0; ord < total_events && !Stopping(ctx_.control); ++ord)
		{
			const EventId id = (drain_order_ != nullptr)
				? drain_order_[ord]
				: static_cast<EventId>(total_events - 1u - ord);
			if (EventKind(id) != want_kind)
				continue;
			auto &event = events_[id];
			if (event.phase != SharedEventPhase::RUNNING)
				continue;
			while (event.next_task < event.task_count &&
			       pg_atomic_read_membarrier_u32(&event.tasks_in_flight) < event.max_concurrency)
			{
				const uint32_t index = event.next_task;
				TaskDescriptor desc{};
				desc.pipeline_id = EventPipeline(id);
				desc.event_id = id;
				desc.partition_id = event.partitioned ? index : UINT32_MAX;
				desc.task_index = index;
				desc.kind = static_cast<uint8_t>(want_kind);
				desc.sub_kind = (want_kind == TaskKind::RUN) ? event.run_sub_kind : 0;
				desc.stage_op = (want_kind == TaskKind::RUN) ? event.run_stage_op : 0;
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
				                   YaapTracePackTaskArg(desc.event_id, desc.kind, desc.partition_id));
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
	if (pg_atomic_read_membarrier_u32(&control->scheduler_started) == 0 ||
		pg_atomic_read_u32(&control->events_remaining) == 0 || Stopping(control))
		return false;
	uint32_t expected = 0;
	if (!pg_atomic_compare_exchange_u32(&control->scheduler_busy, &expected, 1))
		return false;

	/* ERROR aborts the entire query; clear the election token on either exit. */
	volatile bool progress = false;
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
						EventKind(id) != TaskKind::RUN)
					{
						changed |= Activate(id);
					}
					if (event.phase == SharedEventPhase::RUNNING &&
						pg_atomic_read_membarrier_u32(&event.tasks_remaining) == 0)
					{
						if (EventKind(id) == TaskKind::RUN && AdvanceRunStage(id))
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
						const uint32_t event_concurrency = (EventKind(id) == TaskKind::RUN)
							? std::max<uint32_t>(event.max_concurrency, event.stream_task_count)
							: event.max_concurrency;
						running_concurrency += event_concurrency;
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
					 * distance_to_sink first via drain_order_) so downstream
					 * consumers drain and release shared payloads before admitting
					 * deeper upstream leaf builds. */
					for (uint32_t ord = 0; ord < total_events && !Stopping(control); ++ord)
					{
						const EventId id = (drain_order_ != nullptr)
							? drain_order_[ord]
							: static_cast<EventId>(total_events - 1u - ord);
						auto &event = events_[id];
						if (event.phase != SharedEventPhase::WAITING ||
							event.dependencies_remaining != 0 ||
							EventKind(id) != TaskKind::RUN)
							continue;

						const Pipeline *candidate = pipelines_.Resolve(EventPipeline(id));
						const bool candidate_exclusive =
							candidate != nullptr && PipelineNeedsExclusiveRun(*candidate);
						if (candidate_exclusive && any_running)
							continue;

						if (Activate(id))
						{
							changed = true;
							any_running = true;
							const uint32_t event_concurrency = (EventKind(id) == TaskKind::RUN)
								? std::max<uint32_t>(event.max_concurrency, event.stream_task_count)
								: event.max_concurrency;
							running_concurrency += event_concurrency;
							if (candidate_exclusive || over_soft_memory ||
								running_concurrency >= worker_budget)
								break;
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
		/* Prevent another worker from advancing a partially activated event. */
		pg_atomic_write_membarrier_u32(&control->shutdown_requested, 1);
		pg_atomic_write_membarrier_u32(&control->scheduler_busy, 0);
		PG_RE_THROW();
	}
	PG_END_TRY();
	pg_atomic_write_membarrier_u32(&control->scheduler_busy, 0);
	return progress;
}

void
TaskScheduler::CompleteTask(EventId id)
{
	auto &event = events_[id];
	const uint32_t in_flight = pg_atomic_sub_fetch_u32(&event.tasks_in_flight, 1);
	const uint32_t rem = pg_atomic_sub_fetch_u32(&event.tasks_remaining, 1);
	/* Only wake when this completion either finishes the event (rem == 0) or
	 * frees an in-flight slot while unpushed tasks remain (rem > in_flight). */
	if (rem == 0 || rem > in_flight)
	{
		pg_atomic_write_membarrier_u32(&ctx_.control->scheduler_dirty, 1);
		queue_.WakeIdleWorkers(1);
	}
}

}  /* namespace pg_yaap::pipeline */
