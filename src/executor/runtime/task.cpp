#include "runtime/task.hpp"

#include <algorithm>
#include <cstdint>

extern "C" {
#include "miscadmin.h"
}

#include "vector/data_chunk.hpp"
#include "common/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/pipeline.hpp"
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
		for (PhysicalOperator *op : pipeline.ops)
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
	for (PhysicalOperator *op : pipeline.ops)
		run.local_ops.push_back(op->GetOperatorState(ctx));
}

void
EnsureRunChunks(WorkerTaskRuntime &rt, RunTaskExecState &run, Pipeline &pipeline)
{
	if (!run.run_src_chunk.IsValid())
		run.run_src_chunk = rt.chunk_pool.Acquire();

	const bool needs_stable_outputs = std::any_of(
		pipeline.ops.begin(), pipeline.ops.end(),
		[](const PhysicalOperator *op) { return op->RequiresStableOperatorOutput(); });

	if (needs_stable_outputs)
	{
		if (run.run_op_outputs.empty())
		{
			const uint64_t bytes = pipeline.ops.size() * sizeof(PipelineChunk);
			RuntimeAcquireExternalBytes(rt.exec_ctx, bytes, "pipeline operator output chunks");
			run.run_op_output_bytes = bytes;
			run.run_op_outputs.resize(pipeline.ops.size());
		}
		for (auto &lease : run.run_op_outputs)
			if (!lease.IsValid())
				lease = rt.chunk_pool.Acquire();
	}
	else
	{
		if (!run.run_scratch_a.IsValid())
			run.run_scratch_a = rt.chunk_pool.Acquire();
		if (!run.run_scratch_b.IsValid())
			run.run_scratch_b = rt.chunk_pool.Acquire();
	}
}

void
ReleaseRunChunks(WorkerTaskRuntime &rt, RunTaskExecState &run)
{
	rt.chunk_pool.Release(&run.run_src_chunk);
	rt.chunk_pool.Release(&run.run_scratch_a);
	rt.chunk_pool.Release(&run.run_scratch_b);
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
                    PipelineChunk &scratch_a,
                    PipelineChunk &scratch_b,
                    bool *out_sink_saturated = nullptr)
{
	if (op_idx >= pipeline.ops.size())
	{
		if (!pipeline.sink->AcceptsEncodedVectors() && input.is_encoded())
		{
			input.flatten();
			if (input.count == 0)
				return DrainResult::NEED_MORE_INPUT;
		}
		OperatorSinkInput sink_in{*shared.global_sink, *run.local_sink};
		const SinkResultType kres = pipeline.sink->SinkChunk(ctx, input, sink_in);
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

	PhysicalOperator *op = pipeline.ops[op_idx];
	if (!op->AcceptsEncodedVectors() && input.is_encoded())
	{
		input.flatten();
		if (input.count == 0)
			return DrainResult::NEED_MORE_INPUT;
	}
	OperatorState &op_state = *run.local_ops[op_idx];
	if (op->SupportsInPlace())
	{
		const OperatorResultType ores = op->ExecuteInPlace(ctx, input, op_state);
		if (ores == OperatorResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (ores == OperatorResultType::FINISHED)
		{
			if (op->type() == PhysicalOperatorType::LIMIT &&
				out_sink_saturated != nullptr && !PipelineCancelRequested(ctx))
			{
				bool has_stateful_downstream = false;
				for (size_t k = op_idx + 1; k < pipeline.ops.size(); ++k)
				{
					const PhysicalOperator *down = pipeline.ops[k];
					const PhysicalOperatorType dtype = down->type();
					if (down->HasFinalExecute() ||
						dtype == PhysicalOperatorType::HASH_JOIN_PROBE ||
						dtype == PhysicalOperatorType::HASH_JOIN ||
						dtype == PhysicalOperatorType::CROSS_PRODUCT)
					{
						has_stateful_downstream = true;
						break;
					}
				}
				if (!has_stateful_downstream)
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
			scratch_a,
			scratch_b,
			out_sink_saturated);
	}
	PipelineChunk *out = run.run_op_outputs.empty()
		? ((&input == &scratch_a) ? &scratch_b : &scratch_a)
		: run.run_op_outputs[op_idx].chunk;
	for (;;)
	{
		if (PipelineCancelRequested(ctx))
			return DrainResult::FINISHED;
		out->reset();
		const OperatorResultType ores = op->Execute(ctx, input, *out, op_state);
		if (ores == OperatorResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (ores == OperatorResultType::FINISHED)
		{
			if (op->type() == PhysicalOperatorType::LIMIT &&
				out_sink_saturated != nullptr && !PipelineCancelRequested(ctx))
			{
				bool has_stateful_downstream = false;
				for (size_t k = op_idx + 1; k < pipeline.ops.size(); ++k)
				{
					const PhysicalOperator *down = pipeline.ops[k];
					const PhysicalOperatorType dtype = down->type();
					if (down->HasFinalExecute() ||
						dtype == PhysicalOperatorType::HASH_JOIN_PROBE ||
						dtype == PhysicalOperatorType::HASH_JOIN ||
						dtype == PhysicalOperatorType::CROSS_PRODUCT)
					{
						has_stateful_downstream = true;
						break;
					}
				}
				if (!has_stateful_downstream)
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
			scratch_a,
			scratch_b,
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
	yaap::core::decimal_special::Attach(pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);

	if (sub_kind_ == RunSubKind::OP_PREPARE)
	{
		if (rt.control != nullptr &&
			pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
			return TaskExecutionResult::TASK_FINISHED;
		Assert(stage_op_ < pipeline_->ops.size());
		pipeline_->ops[stage_op_]->ExecutePrepareTask(ctx, task_index_);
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
		PipelineChunk &scratch_a = *(run.run_op_outputs.empty()
			? run.run_scratch_a.chunk : run.run_op_outputs.front().chunk);
		PipelineChunk &scratch_b = *(run.run_op_outputs.empty()
			? run.run_scratch_b.chunk : run.run_op_outputs.back().chunk);

		auto finish_drain = [&]() {
			if (rt.control == nullptr || pg_atomic_read_u32(&rt.control->shutdown_requested) == 0)
			{
				OperatorSinkCombineInput local{run.local_sink.get(), *shared.global_sink, UINT32_MAX};
				if (pipeline_->sink->FinishLocalSink(ctx, local) != SinkCombineResultType::FINISHED)
					RaiseBlockedForbidden();
			}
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
				PhysicalOperator *op = pipeline_->ops[run.final_op_index];
				src_chunk.reset();
				const OperatorResultType ores = op->FinalExecute(
					ctx, src_chunk, *run.local_ops[run.final_op_index]);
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
					src_chunk, scratch_a, scratch_b, &sink_saturated) == DrainResult::FINISHED)
				{
					if (sink_saturated)
						mark_sink_saturated();
					return finish_drain();
				}
				continue;
			}

			src_chunk.reset();
			const SourceResultType sres =
				pipeline_->ops[stage_op_]->DrainOutput(ctx, src_chunk, *drain_state);
			if (sres == SourceResultType::BLOCKED)
				RaiseBlockedForbidden();
			if (sres == SourceResultType::FINISHED)
			{
				run.source_exhausted = true;
				continue;
			}
			if (DrainOperatorSuffix(ctx, *pipeline_, shared, run,
				static_cast<size_t>(stage_op_) + 1, src_chunk, scratch_a, scratch_b,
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
	EnsureSharedStates(shared, *pipeline_, ctx);
	InitRunLocalStates(run, shared, *pipeline_, ctx);
	EnsureRunChunks(rt, run, *pipeline_);

	PipelineChunk &src_chunk = *run.run_src_chunk.chunk;
	PipelineChunk &scratch_a = *(run.run_op_outputs.empty()
		? run.run_scratch_a.chunk : run.run_op_outputs.front().chunk);
	PipelineChunk &scratch_b = *(run.run_op_outputs.empty()
		? run.run_scratch_b.chunk : run.run_op_outputs.back().chunk);

	auto finish_run = [&]() {
		if (rt.control == nullptr || pg_atomic_read_u32(&rt.control->shutdown_requested) == 0)
		{
			OperatorSinkCombineInput local{run.local_sink.get(), *shared.global_sink, UINT32_MAX};
			if (pipeline_->sink->FinishLocalSink(ctx, local) != SinkCombineResultType::FINISHED)
				RaiseBlockedForbidden();
		}
		run.local_ops.clear();
		run.local_source.reset();
		ReleaseRunChunks(rt, run);
		return TaskExecutionResult::TASK_FINISHED;
	};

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
			PhysicalOperator *op = pipeline_->ops[run.final_op_index];
			src_chunk.reset();
			const OperatorResultType ores = op->FinalExecute(
				ctx, src_chunk, *run.local_ops[run.final_op_index]);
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
				src_chunk, scratch_a, scratch_b, &sink_saturated) == DrainResult::FINISHED)
			{
				if (sink_saturated)
					mark_sink_saturated();
				return finish_run();
			}
			continue;
		}

		OperatorSourceInput src_in{*shared.global_source, *run.local_source};
		const SourceResultType sres = pipeline_->source->GetData(ctx, src_chunk, src_in);

		if (sres == SourceResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (sres == SourceResultType::FINISHED)
		{
			run.source_exhausted = true;
			continue;
		}

		if (DrainOperatorSuffix(ctx, *pipeline_, shared, run, 0, src_chunk, scratch_a, scratch_b,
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
	yaap::core::decimal_special::Attach(pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);
	auto &shared = rt.GetOrCreatePipelineState(pipeline_->id);
	if (shared.global_sink == nullptr)
		shared.global_sink = pipeline_->sink->GetGlobalSinkState(ctx);
	OperatorSinkCombineInput in{nullptr, *shared.global_sink, partition_id_};
	const SinkCombineResultType cres = pipeline_->sink->Combine(ctx, in);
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
	yaap::core::decimal_special::Attach(pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);
	/* COMBINE may have replaced shared storage; refresh the cached sink view
	 * after its publication barrier before invoking Finalize/FinalizePartition. */
	auto &shared = rt.GetOrCreatePipelineState(pipeline_->id);
	shared.global_sink = pipeline_->sink->GetGlobalSinkState(ctx);

	const SinkFinalizeType fres = (partition_id_ != UINT32_MAX)
		? pipeline_->sink->FinalizePartition(ctx, *shared.global_sink, partition_id_)
		: pipeline_->sink->Finalize(ctx, *shared.global_sink);
	if (fres == SinkFinalizeType::BLOCKED)
		RaiseBlockedForbidden();
	return TaskExecutionResult::TASK_FINISHED;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
