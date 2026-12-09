#include "runtime/task.hpp"

#include <algorithm>
#include <cstdint>

extern "C" {
#include "miscadmin.h"
#include "portability/instr_time.h"
}

#include "vector/pg_data_chunk.hpp"
#include "common/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/runtime_dsm.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

[[noreturn]] void
RaiseBlockedForbidden()
{
	Assert(false);
	ereport(ERROR,
	        (errmsg("pg_yaap pipeline returned BLOCKED in 3g.2 (forbidden)")));
}

bool
CanPropagateEarlySaturationFrom(const Pipeline &pipeline, size_t op_idx) noexcept
{
	for (size_t k = op_idx + 1; k < pipeline.ops.size(); ++k)
	{
		if (pipeline.ops[k]->BlocksUpstreamEarlySaturation())
			return false;
	}
	return true;
}

void
EnsureSharedStates(ProcessPipelineSharedState &shared, Pipeline &pipeline, ExecCtx &ctx)
{
	if (shared.global_source == nullptr)
		shared.global_source = pipeline.source->GetGlobalSourceState(ctx);
	if (shared.global_sink == nullptr)
		shared.global_sink = pipeline.sink->GetGlobalSinkState(ctx);
	if (shared.global_ops.empty())
	{
		shared.global_ops.reserve(pipeline.ops.size());
		for (ExecOperator *op : pipeline.ops)
			shared.global_ops.push_back(op->GetGlobalOperatorState(ctx));
	}
}

void
InitRunLocalStates(RunTaskExecState &run,
                   ProcessPipelineSharedState &shared,
                   Pipeline &pipeline,
                   ExecCtx &ctx)
{
	Assert(shared.global_source != nullptr);
	Assert(shared.global_sink != nullptr);
	run.local_source = pipeline.source->GetLocalSourceState(ctx, *shared.global_source);
	run.local_sink = pipeline.sink->GetLocalSinkState(ctx, *shared.global_sink);
	run.local_ops.clear();
	run.local_ops.reserve(pipeline.ops.size());
	for (ExecOperator *op : pipeline.ops)
		run.local_ops.push_back(op->GetOperatorState(ctx));
}

void
EnsureRunChunks(WorkerTaskRuntime &rt, RunTaskExecState &run, Pipeline &pipeline)
{
	if (!run.run_src_chunk.IsValid())
		run.run_src_chunk = rt.chunk_pool.Acquire();

	if (pipeline.ops.empty())
		return;

	if (run.run_op_outputs.empty())
	{
		size_t non_inplace_count = 0;
		for (const ExecOperator *op : pipeline.ops)
		{
			if (!op->SupportsInPlace())
				++non_inplace_count;
		}
		if (non_inplace_count > 0)
		{
			const uint64_t bytes = non_inplace_count * sizeof(PipelineChunk);
			RuntimeAcquireExternalBytes(rt.exec_ctx, bytes, "pipeline operator output chunks");
			run.run_op_output_bytes = bytes;
		}
		run.run_op_outputs.resize(pipeline.ops.size());
	}

	for (size_t i = 0; i < pipeline.ops.size(); ++i)
	{
		if (!pipeline.ops[i]->SupportsInPlace() && !run.run_op_outputs[i].IsValid())
			run.run_op_outputs[i] = rt.chunk_pool.Acquire();
	}
}

void
ReleaseRunChunks(WorkerTaskRuntime &rt, RunTaskExecState &run)
{
	rt.chunk_pool.Release(&run.run_src_chunk);
	for (auto &lease : run.run_op_outputs)
		rt.chunk_pool.Release(&lease);
	if (run.run_op_output_bytes != 0)
	{
		RuntimeReleaseExternalBytes(rt.exec_ctx, run.run_op_output_bytes);
		run.run_op_output_bytes = 0;
	}
}

void
TrimLocalScratchIfUnderPressure(WorkerTaskRuntime &rt)
{
	if (RuntimeOverSoftMemoryLimit(rt.exec_ctx))
		rt.chunk_pool.TrimStringArenas(256u * 1024u);
}

class TaskIndexGuard
{
public:
	TaskIndexGuard(ExecCtx &ctx, uint32_t task_index)
		: ctx_(ctx), previous_task_(ctx.task_index)
	{
		ctx_.task_index = task_index;
	}

	~TaskIndexGuard()
	{
		ctx_.task_index = previous_task_;
	}

	TaskIndexGuard(const TaskIndexGuard &) = delete;
	TaskIndexGuard &operator=(const TaskIndexGuard &) = delete;

private:
	ExecCtx &ctx_;
	uint32_t previous_task_;
};

inline void
RecordOpStatsShared(ExecCtx &ctx,
                    const ExecOperator *op,
                    uint64_t rows,
                    bool has_start,
                    const instr_time &start)
{
	if (ctx.control == nullptr || ctx.control->instrument_enabled == 0)
		return;
	if (!DsaPointerIsValid(ctx.control->stage_slots_root))
		return;
	if (op == nullptr || op->stage_id() >= ctx.control->num_stages)
		return;
	auto *slots = static_cast<StageExecSlot *>(
		dsa_get_address(ctx.dsa, ctx.control->stage_slots_root));
	if (slots == nullptr)
		return;
	OpRuntimeStats &stats = slots[op->stage_id()].stats;
	pg_atomic_fetch_add_u64(&stats.calls, 1);
	if (rows > 0)
		pg_atomic_fetch_add_u64(&stats.rows_out, rows);
	if (has_start)
	{
		instr_time end;
		INSTR_TIME_SET_CURRENT(end);
		INSTR_TIME_SUBTRACT(end, start);
		pg_atomic_fetch_add_u64(&stats.elapsed_ns,
								static_cast<uint64_t>(INSTR_TIME_GET_NANOSEC(end)));
	}
}

inline void
RecordOpStatsLocal(ExecCtx &ctx,
                   RunTaskExecState &run,
                   const ExecOperator *op,
                   uint64_t rows,
                   bool has_start,
                   const instr_time &start)
{
	if (ctx.control == nullptr || ctx.control->instrument_enabled == 0)
		return;
	if (op == nullptr || op->stage_id() >= run.local_stage_stats.size())
		return;
	LocalStageStatDelta &delta = run.local_stage_stats[op->stage_id()];
	delta.calls += 1;
	delta.rows_out += rows;
	if (has_start)
	{
		instr_time end;
		INSTR_TIME_SET_CURRENT(end);
		INSTR_TIME_SUBTRACT(end, start);
		delta.elapsed_ns += static_cast<uint64_t>(INSTR_TIME_GET_NANOSEC(end));
	}
}

class LocalStageStatsFlushGuard
{
public:
	LocalStageStatsFlushGuard(ExecCtx &ctx, RunTaskExecState &run, bool enabled)
		: ctx_(ctx), run_(run), active_(enabled && ctx.control != nullptr && ctx.control->num_stages > 0)
	{
		if (active_)
			run_.local_stage_stats.assign(ctx_.control->num_stages, LocalStageStatDelta{});
	}

	~LocalStageStatsFlushGuard() noexcept
	{
		Flush();
	}

	void Flush() noexcept
	{
		if (!active_)
			return;
		active_ = false;
		if (ctx_.control == nullptr || !DsaPointerIsValid(ctx_.control->stage_slots_root))
			return;
		auto *slots = static_cast<StageExecSlot *>(
			dsa_get_address(ctx_.dsa, ctx_.control->stage_slots_root));
		if (slots == nullptr)
			return;
		const size_t limit = std::min<size_t>(run_.local_stage_stats.size(), ctx_.control->num_stages);
		for (size_t sid = 0; sid < limit; ++sid)
		{
			const LocalStageStatDelta &d = run_.local_stage_stats[sid];
			if (d.calls == 0 && d.rows_out == 0 && d.elapsed_ns == 0)
				continue;
			OpRuntimeStats &stats = slots[sid].stats;
			if (d.calls > 0)
				pg_atomic_fetch_add_u64(&stats.calls, d.calls);
			if (d.rows_out > 0)
				pg_atomic_fetch_add_u64(&stats.rows_out, d.rows_out);
			if (d.elapsed_ns > 0)
				pg_atomic_fetch_add_u64(&stats.elapsed_ns, d.elapsed_ns);
		}
	}

	LocalStageStatsFlushGuard(const LocalStageStatsFlushGuard &) = delete;
	LocalStageStatsFlushGuard &operator=(const LocalStageStatsFlushGuard &) = delete;

private:
	ExecCtx &ctx_;
	RunTaskExecState &run_;
	bool active_ = false;
};

enum class DrainResult : uint8_t {
	NEED_MORE_INPUT,
	FINISHED,
};

DrainResult
DrainOperatorSuffix(ExecCtx &ctx,
                    Pipeline &pipeline,
                    ProcessPipelineSharedState &shared,
                    RunTaskExecState &run,
                    size_t op_idx,
                    PipelineChunk &input,
                    bool *out_sink_saturated = nullptr)
{
	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);
	if (op_idx >= pipeline.ops.size())
	{
		if (!pipeline.sink->AcceptsEncodedVectors() && input.is_encoded())
		{
			input.flatten();
			if (input.count == 0)
				return DrainResult::NEED_MORE_INPUT;
		}
		OperatorSinkInput sink_in{*shared.global_sink, *run.local_sink};
		const uint64_t in_rows = input.logical_count();
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const SinkResultType kres = pipeline.sink->SinkChunk(ctx, input, sink_in);
		if (inst)
			RecordOpStatsLocal(ctx, run, pipeline.sink, in_rows, timing, start);
		if (kres == SinkResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (kres == SinkResultType::FINISHED)
		{
			if (out_sink_saturated != nullptr && !PipelineCancelRequested(ctx))
				*out_sink_saturated = true;
			return DrainResult::FINISHED;
		}
		return DrainResult::NEED_MORE_INPUT;
	}

	ExecOperator *op = pipeline.ops[op_idx];
	if (!op->AcceptsEncodedVectors() && input.is_encoded())
	{
		input.flatten();
		if (input.count == 0)
			return DrainResult::NEED_MORE_INPUT;
	}
	OperatorState &op_state = *run.local_ops[op_idx];
	if (op->SupportsInPlace())
	{
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const OperatorResultType ores = op->ExecuteInPlace(ctx, input, op_state);
		if (inst)
		{
			const uint64_t rows = (ores == OperatorResultType::HAVE_MORE_OUTPUT) ? input.logical_count() : 0;
			RecordOpStatsLocal(ctx, run, op, rows, timing, start);
		}
		if (ores == OperatorResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (ores == OperatorResultType::FINISHED)
		{
			if (op->EmitsEarlySaturationOnFinish() &&
				out_sink_saturated != nullptr &&
				!PipelineCancelRequested(ctx) &&
				CanPropagateEarlySaturationFrom(pipeline, op_idx))
			{
				*out_sink_saturated = true;
			}
			return DrainResult::FINISHED;
		}
		if (ores == OperatorResultType::NEED_MORE_INPUT)
			return DrainResult::NEED_MORE_INPUT;
		return DrainOperatorSuffix(ctx,
			pipeline,
			shared,
			run,
			op_idx + 1,
			input,
			out_sink_saturated);
	}

	Assert(op_idx < run.run_op_outputs.size() && run.run_op_outputs[op_idx].IsValid());
	PipelineChunk *out = run.run_op_outputs[op_idx].chunk;
	Assert(out != nullptr && out != &input);
	for (;;)
	{
		if (PipelineCancelRequested(ctx))
			return DrainResult::FINISHED;
		out->reset();
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const OperatorResultType ores = op->Execute(ctx, input, *out, op_state);
		if (inst)
		{
			const uint64_t rows = (ores == OperatorResultType::HAVE_MORE_OUTPUT) ? out->logical_count() : 0;
			RecordOpStatsLocal(ctx, run, op, rows, timing, start);
		}
		if (ores == OperatorResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (ores == OperatorResultType::FINISHED)
		{
			if (op->EmitsEarlySaturationOnFinish() &&
				out_sink_saturated != nullptr &&
				!PipelineCancelRequested(ctx) &&
				CanPropagateEarlySaturationFrom(pipeline, op_idx))
			{
				*out_sink_saturated = true;
			}
			return DrainResult::FINISHED;
		}
		if (ores == OperatorResultType::NEED_MORE_INPUT)
			return DrainResult::NEED_MORE_INPUT;

		DrainResult downstream = DrainOperatorSuffix(ctx,
			pipeline,
			shared,
			run,
			op_idx + 1,
			*out,
			out_sink_saturated);
		if (downstream == DrainResult::FINISHED)
			return DrainResult::FINISHED;
	}
}

}  /* namespace */

Task::Task(EventId event_id, TaskKind kind, Pipeline *pipeline,
           WorkerTaskRuntime *runtime, uint32_t task_index,
           uint32_t partition_id)
    : event_id_(event_id)
    , kind_(kind)
    , pipeline_(pipeline)
    , runtime_(runtime)
    , task_index_(task_index)
    , partition_id_(partition_id) {}

PipelineRunTask::PipelineRunTask(EventId event_id, Pipeline *pipeline,
                                 WorkerTaskRuntime *runtime,
                                 uint32_t task_index,
                                 RunSubKind sub_kind,
                                 uint8_t stage_op)
    : Task(event_id, TaskKind::RUN, pipeline, runtime, task_index)
    , sub_kind_(sub_kind)
    , stage_op_(stage_op) {}

TaskExecutionResult
PipelineRunTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	/* This thread reports and reads the query's special NUMERIC values. */
	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);

	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);

	if (sub_kind_ == RunSubKind::OP_PREPARE)
	{
		if (rt.control != nullptr &&
			pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
			return TaskExecutionResult::TASK_FINISHED;
		Assert(stage_op_ < pipeline_->ops.size());
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		pipeline_->ops[stage_op_]->ExecutePrepareTask(ctx, task_index_);
		if (inst)
			RecordOpStatsShared(ctx, pipeline_->ops[stage_op_], 0, timing, start);
		return TaskExecutionResult::TASK_FINISHED;
	}

	TrimLocalScratchIfUnderPressure(rt);

	auto mark_sink_saturated = [&]() {
		if (rt.control != nullptr && DsaPointerIsValid(rt.control->event_states_root))
		{
			auto *events = static_cast<EventShmState *>(
				dsa_get_address(ctx.dsa, rt.control->event_states_root));
			if (event_id_ < rt.control->event_count)
				pg_atomic_write_u32(&events[event_id_].sink_saturated, 1);
		}
	};

	auto is_sink_saturated = [&]() -> bool {
		if (rt.control != nullptr && DsaPointerIsValid(rt.control->event_states_root))
		{
			auto *events = static_cast<EventShmState *>(
				dsa_get_address(ctx.dsa, rt.control->event_states_root));
			if (event_id_ < rt.control->event_count &&
				pg_atomic_read_u32(&events[event_id_].sink_saturated) != 0)
				return true;
		}
		return false;
	};

	if (sub_kind_ == RunSubKind::OP_DRAIN)
	{
		Assert(stage_op_ < pipeline_->ops.size());
		ProcessPipelineSharedState shared;
		RunTaskExecState run;
		LocalStageStatsFlushGuard stats_guard(ctx, run, inst);
		shared.global_sink = pipeline_->sink->GetGlobalSinkState(ctx);
		run.local_sink = pipeline_->sink->GetLocalSinkState(ctx, *shared.global_sink);
		run.local_ops.resize(pipeline_->ops.size());
		for (size_t k = static_cast<size_t>(stage_op_) + 1; k < pipeline_->ops.size(); ++k)
			run.local_ops[k] = pipeline_->ops[k]->GetOperatorState(ctx);
		std::unique_ptr<LocalSourceState> drain_state =
			pipeline_->ops[stage_op_]->GetDrainState(ctx);
		EnsureRunChunks(rt, run, *pipeline_);
		run.final_op_index = static_cast<size_t>(stage_op_) + 1;

		PipelineChunk &src_chunk = *run.run_src_chunk.chunk;

		auto finish_drain = [&]() {
			if (rt.control == nullptr || pg_atomic_read_u32(&rt.control->shutdown_requested) == 0)
			{
				OperatorSinkCombineInput local{run.local_sink.get(), *shared.global_sink, UINT32_MAX};
				instr_time start{};
				if (timing)
					INSTR_TIME_SET_CURRENT(start);
				const SinkCombineResultType cres = pipeline_->sink->FinishLocalSink(ctx, local);
				if (inst)
					RecordOpStatsLocal(ctx, run, pipeline_->sink, 0, timing, start);
				if (cres != SinkCombineResultType::FINISHED)
					RaiseBlockedForbidden();
			}
			stats_guard.Flush();
			drain_state.reset();
			run.local_ops.clear();
			ReleaseRunChunks(rt, run);
			return TaskExecutionResult::TASK_FINISHED;
		};

		bool sink_saturated = false;
		for (;;)
		{
			if (rt.control != nullptr &&
				pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
				return finish_drain();
			CHECK_FOR_INTERRUPTS();
			if (rt.poll_leader_hook != nullptr)
				rt.poll_leader_hook(rt.poll_leader_arg);
			if (is_sink_saturated())
				return finish_drain();

			if (run.source_exhausted)
			{
				while (run.final_op_index < pipeline_->ops.size() &&
					!pipeline_->ops[run.final_op_index]->HasFinalExecute())
					++run.final_op_index;
				if (run.final_op_index == pipeline_->ops.size())
					return finish_drain();
				ExecOperator *op = pipeline_->ops[run.final_op_index];
				src_chunk.reset();
				instr_time start{};
				if (timing)
					INSTR_TIME_SET_CURRENT(start);
				const OperatorResultType ores = op->FinalExecute(
					ctx, src_chunk, *run.local_ops[run.final_op_index]);
				if (inst)
				{
					const uint64_t rows = (ores == OperatorResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
					RecordOpStatsLocal(ctx, run, op, rows, timing, start);
				}
				if (ores == OperatorResultType::BLOCKED)
					RaiseBlockedForbidden();
				if (ores == OperatorResultType::FINISHED)
					return finish_drain();
				if (ores == OperatorResultType::NEED_MORE_INPUT)
				{
					++run.final_op_index;
					continue;
				}
				if (DrainOperatorSuffix(ctx, *pipeline_, shared, run, run.final_op_index + 1,
					src_chunk, &sink_saturated) == DrainResult::FINISHED)
				{
					if (sink_saturated)
						mark_sink_saturated();
					return finish_drain();
				}
				continue;
			}

			src_chunk.reset();
			instr_time start{};
			if (timing)
				INSTR_TIME_SET_CURRENT(start);
			const SourceResultType sres =
				pipeline_->ops[stage_op_]->DrainOutput(ctx, src_chunk, *drain_state);
			if (inst)
			{
				const uint64_t rows = (sres == SourceResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
				RecordOpStatsLocal(ctx, run, pipeline_->ops[stage_op_], rows, timing, start);
			}
			if (sres == SourceResultType::BLOCKED)
				RaiseBlockedForbidden();
			if (sres == SourceResultType::FINISHED)
			{
				run.source_exhausted = true;
				continue;
			}
			if (DrainOperatorSuffix(ctx, *pipeline_, shared, run,
				static_cast<size_t>(stage_op_) + 1, src_chunk,
				&sink_saturated) == DrainResult::FINISHED)
			{
				if (sink_saturated)
					mark_sink_saturated();
				return finish_drain();
			}
		}
	}

	/* Re-resolve fresh process-local shared views per RUN activation, while
	 * keeping task-owned local operators/chunks strictly isolated in `run`. */
	ProcessPipelineSharedState shared;
	RunTaskExecState run;
	LocalStageStatsFlushGuard stats_guard(ctx, run, inst);
	EnsureSharedStates(shared, *pipeline_, ctx);
	InitRunLocalStates(run, shared, *pipeline_, ctx);
	EnsureRunChunks(rt, run, *pipeline_);

	PipelineChunk &src_chunk = *run.run_src_chunk.chunk;

	auto finish_run = [&]() {
		if (rt.control == nullptr || pg_atomic_read_u32(&rt.control->shutdown_requested) == 0)
		{
			OperatorSinkCombineInput local{run.local_sink.get(), *shared.global_sink, UINT32_MAX};
			instr_time start{};
			if (timing)
				INSTR_TIME_SET_CURRENT(start);
			const SinkCombineResultType cres = pipeline_->sink->FinishLocalSink(ctx, local);
			if (inst)
				RecordOpStatsLocal(ctx, run, pipeline_->sink, 0, timing, start);
			if (cres != SinkCombineResultType::FINISHED)
				RaiseBlockedForbidden();
		}
		stats_guard.Flush();
		run.local_ops.clear();
		run.local_source.reset();
		ReleaseRunChunks(rt, run);
		return TaskExecutionResult::TASK_FINISHED;
	};

	/* Short-circuit LIMIT 0 before pulling from source (lazy SQL semantics, e.g.
	 * SELECT * FROM (VALUES (1, 1/0)) v LIMIT 0). */
	for (size_t op_i = 0; op_i < pipeline_->ops.size(); ++op_i)
	{
		if (!pipeline_->ops[op_i]->CanShortCircuitBeforeSource())
			continue;
		if (CanPropagateEarlySaturationFrom(*pipeline_, op_i))
		{
			mark_sink_saturated();
			return finish_run();
		}
	}

	bool sink_saturated = false;
	for (;;)
	{
		if (rt.control != nullptr &&
			pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
		{
			return finish_run();
		}
		CHECK_FOR_INTERRUPTS();
		if (rt.poll_leader_hook != nullptr)
			rt.poll_leader_hook(rt.poll_leader_arg);
		if (is_sink_saturated())
			return finish_run();

		if (run.source_exhausted)
		{
			/* Flush left to right via the operator FinalExecute contract. */
			while (run.final_op_index < pipeline_->ops.size() &&
				!pipeline_->ops[run.final_op_index]->HasFinalExecute())
				++run.final_op_index;
			if (run.final_op_index == pipeline_->ops.size())
				return finish_run();
			ExecOperator *op = pipeline_->ops[run.final_op_index];
			src_chunk.reset();
			instr_time start{};
			if (timing)
				INSTR_TIME_SET_CURRENT(start);
			const OperatorResultType ores = op->FinalExecute(
				ctx, src_chunk, *run.local_ops[run.final_op_index]);
			if (inst)
			{
				const uint64_t rows = (ores == OperatorResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
				RecordOpStatsLocal(ctx, run, op, rows, timing, start);
			}
			if (ores == OperatorResultType::BLOCKED)
				RaiseBlockedForbidden();
			if (ores == OperatorResultType::FINISHED)
				return finish_run();
			if (ores == OperatorResultType::NEED_MORE_INPUT)
			{
				++run.final_op_index;
				continue;
			}
			if (DrainOperatorSuffix(ctx, *pipeline_, shared, run, run.final_op_index + 1,
				src_chunk, &sink_saturated) == DrainResult::FINISHED)
			{
				if (sink_saturated)
					mark_sink_saturated();
				return finish_run();
			}
			continue;
		}

		OperatorSourceInput src_in{*shared.global_source, *run.local_source};
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const SourceResultType sres = pipeline_->source->GetData(ctx, src_chunk, src_in);
		if (inst)
		{
			const uint64_t rows = (sres == SourceResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
			RecordOpStatsLocal(ctx, run, pipeline_->source, rows, timing, start);
		}

		if (sres == SourceResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (sres == SourceResultType::FINISHED)
		{
			run.source_exhausted = true;
			continue;
		}

		if (DrainOperatorSuffix(ctx, *pipeline_, shared, run, 0, src_chunk,
			&sink_saturated) == DrainResult::FINISHED)
		{
			if (sink_saturated)
				mark_sink_saturated();
			return finish_run();
		}
	}
}

PipelineCombineTask::PipelineCombineTask(EventId event_id,
                                          Pipeline *pipeline,
                                          WorkerTaskRuntime *runtime,
                                          uint32_t task_index,
                                          uint32_t partition_id)
    : Task(event_id, TaskKind::COMBINE, pipeline, runtime, task_index, partition_id) {}

TaskExecutionResult
PipelineCombineTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);
	auto &shared = rt.GetOrCreatePipelineState(pipeline_->id);
	if (shared.global_sink == nullptr)
		shared.global_sink = pipeline_->sink->GetGlobalSinkState(ctx);
	OperatorSinkCombineInput in{nullptr, *shared.global_sink, partition_id_};
	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);
	instr_time start{};
	if (timing)
		INSTR_TIME_SET_CURRENT(start);
	const SinkCombineResultType cres = pipeline_->sink->Combine(ctx, in);
	if (inst)
		RecordOpStatsShared(ctx, pipeline_->sink, 0, timing, start);
	if (cres == SinkCombineResultType::BLOCKED)
		RaiseBlockedForbidden();
	return TaskExecutionResult::TASK_FINISHED;
}

PipelineFinalizeTask::PipelineFinalizeTask(EventId event_id,
                                           Pipeline *pipeline,
                                           WorkerTaskRuntime *runtime,
                                           uint32_t task_index,
                                           uint32_t partition_id)
    : Task(event_id, TaskKind::FINALIZE, pipeline, runtime, task_index, partition_id) {}

TaskExecutionResult
PipelineFinalizeTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);
	/* COMBINE may have replaced shared storage; refresh the cached sink view
	 * after its publication barrier before invoking Finalize/FinalizePartition. */
	auto &shared = rt.GetOrCreatePipelineState(pipeline_->id);
	shared.global_sink = pipeline_->sink->GetGlobalSinkState(ctx);

	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);
	instr_time start{};
	if (timing)
		INSTR_TIME_SET_CURRENT(start);
	const SinkFinalizeType fres = (partition_id_ != UINT32_MAX)
		? pipeline_->sink->FinalizePartition(ctx, *shared.global_sink, partition_id_)
		: pipeline_->sink->Finalize(ctx, *shared.global_sink);
	if (inst)
		RecordOpStatsShared(ctx, pipeline_->sink, 0, timing, start);
	if (fres == SinkFinalizeType::BLOCKED)
		RaiseBlockedForbidden();
	return TaskExecutionResult::TASK_FINISHED;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
