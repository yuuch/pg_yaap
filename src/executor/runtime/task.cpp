#include "runtime/task.hpp"

#include <algorithm>
#include <cstdint>

extern "C" {
#include "miscadmin.h"
#include "portability/instr_time.h"
#include "storage/s_lock.h"
}

#include "vector/pg_data_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/runtime_dsm.hpp"
#include "operators/filter_proj/exec_filter.hpp"
#include "operators/filter_proj/exec_projection.hpp"
#include "operators/join/exec_hash_join_probe.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

[[noreturn]] void
RaiseBlockedForbidden()
{
	Assert(false);
	ereport(ERROR,
	        (errmsg("pg_yaap pipeline returned BLOCKED (forbidden)")));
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

	const size_t n_ops = pipeline.ops.size();
	if (run.stage_inputs.size() < n_ops)
		run.stage_inputs.assign(n_ops, nullptr);
	run.in_process_ops.reserve(n_ops);

	if (n_ops == 0)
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
		run.run_op_outputs.resize(n_ops);
	}

	for (size_t i = 0; i < n_ops; ++i)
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

/* Exclusive MetaPipeline partial-state slot lease [0, slot_capacity).
 * Guarantees multiple producer pipelines sharing one Sink in a MetaPipeline
 * never collide on local registry slot indices while keeping leased slot IDs
 * dense in [0, used_slot_count). */
class MetaSlotLeaseGuard
{
public:
	MetaSlotLeaseGuard(ExecCtx &ctx,
	                   PipelineSharedControl *control,
	                   uint32_t meta_pipeline_id,
	                   uint32_t fallback_slot)
		: ctx_(ctx), previous_task_(ctx.task_index), slot_(fallback_slot)
	{
		if (control != nullptr &&
		    DsaPointerIsValid(control->meta_pipeline_states_root) &&
		    DsaPointerIsValid(control->meta_slot_locks_root) &&
		    meta_pipeline_id < control->meta_pipeline_count)
		{
			auto *metas = static_cast<MetaPipelineShmState *>(
				dsa_get_address(ctx.dsa, control->meta_pipeline_states_root));
			auto *all_locks = static_cast<pg_atomic_uint32 *>(
				dsa_get_address(ctx.dsa, control->meta_slot_locks_root));
			MetaPipelineShmState &meta = metas[meta_pipeline_id];
			const uint32_t cap = std::max<uint32_t>(1u, meta.slot_capacity);
			pg_atomic_uint32 *locks = all_locks + meta.slot_locks_offset;
			for (;;)
			{
				bool acquired = false;
				for (uint32_t s = 0; s < cap; ++s)
				{
					uint32_t expected = 0;
					if (pg_atomic_compare_exchange_u32(&locks[s], &expected, 1))
					{
						lock_ = &locks[s];
						slot_ = s;
						acquired = true;
						break;
					}
				}
				if (acquired)
					break;
				CHECK_FOR_INTERRUPTS();
				pg_spin_delay();
			}
			uint32_t cur_used = pg_atomic_read_u32(&meta.used_slot_count);
			while (slot_ + 1u > cur_used &&
			       !pg_atomic_compare_exchange_u32(&meta.used_slot_count, &cur_used, slot_ + 1u))
			{
			}
		}
		ctx_.task_index = slot_;
	}

	~MetaSlotLeaseGuard() noexcept
	{
		Release();
	}

	void Release() noexcept
	{
		if (lock_ != nullptr)
		{
			pg_atomic_write_membarrier_u32(lock_, 0);
			lock_ = nullptr;
		}
		ctx_.task_index = previous_task_;
	}

	uint32_t slot() const noexcept { return slot_; }

	MetaSlotLeaseGuard(const MetaSlotLeaseGuard &) = delete;
	MetaSlotLeaseGuard &operator=(const MetaSlotLeaseGuard &) = delete;

private:
	ExecCtx &ctx_;
	uint32_t previous_task_;
	uint32_t slot_;
	pg_atomic_uint32 *lock_ = nullptr;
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

enum class PushResult : uint8_t {
	NEED_MORE_INPUT,
	FINISHED,
};

/* DuckDB-style iterative PipelineExecutor push loop with explicit in_process_ops
 * backtracking stack for multi-output intermediate operators (Join, ExpandRows). */
PushResult
PushChunkThroughPipeline(ExecCtx &ctx,
                         Pipeline &pipeline,
                         ProcessPipelineSharedState &shared,
                         RunTaskExecState &run,
                         size_t start_op_idx,
                         PipelineChunk &root_chunk,
                         bool *out_sink_saturated,
                         bool *out_pipeline_finished)
{
	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);
	const size_t n_ops = pipeline.ops.size();

	run.in_process_ops.clear();
	size_t cur_idx = start_op_idx;
	PipelineChunk *cur_chunk = &root_chunk;

	auto backtrack = [&]() -> bool {
		if (run.in_process_ops.empty())
			return false;
		cur_idx = run.in_process_ops.back();
		run.in_process_ops.pop_back();
		cur_chunk = run.stage_inputs[cur_idx];
		return true;
	};

	for (;;)
	{
		if (PipelineCancelRequested(ctx))
			return PushResult::FINISHED;

		if (cur_idx >= n_ops)
		{
			bool skip_sink = false;
			if (!pipeline.sink->AcceptsEncodedVectors() && cur_chunk->is_encoded())
			{
				cur_chunk->flatten();
				if (cur_chunk->count == 0)
					skip_sink = true;
			}
			if (!skip_sink)
			{
				OperatorSinkInput sink_in{*shared.global_sink, *run.local_sink};
				const uint64_t in_rows = cur_chunk->logical_count();
				instr_time start{};
				if (timing)
					INSTR_TIME_SET_CURRENT(start);
				const SinkResultType kres = pipeline.sink->SinkChunk(ctx, *cur_chunk, sink_in);
				if (inst)
					RecordOpStatsLocal(ctx, run, pipeline.sink, in_rows, timing, start);
				if (kres == SinkResultType::BLOCKED)
					RaiseBlockedForbidden();
				if (kres == SinkResultType::FINISHED)
				{
					if (out_sink_saturated != nullptr && !PipelineCancelRequested(ctx))
						*out_sink_saturated = true;
					return PushResult::FINISHED;
				}
			}
			if (!backtrack())
				return PushResult::NEED_MORE_INPUT;
			continue;
		}

		ExecOperator *op = pipeline.ops[cur_idx];
		if (!op->AcceptsEncodedVectors() && cur_chunk->is_encoded())
		{
			cur_chunk->flatten();
			if (cur_chunk->count == 0)
			{
				if (!backtrack())
					return PushResult::NEED_MORE_INPUT;
				continue;
			}
		}

		/* Step 2: Cross-operator fused [Filter?] -> [Projection?] -> Aggregate Sink fast path. */
		if (cur_chunk->logical_count() > 0)
		{
			ExecFilter *flt_op = nullptr;
			ExecProjection *prj_op = nullptr;
			ExprEvalScratchState *flt_scratch = nullptr;
			ExprEvalScratchState *prj_scratch = nullptr;
			if (op->type() == ExecOperatorType::FILTER &&
				cur_idx + 2 == n_ops &&
				pipeline.ops[cur_idx + 1]->type() == ExecOperatorType::PROJECTION)
			{
				flt_op = static_cast<ExecFilter *>(op);
				prj_op = static_cast<ExecProjection *>(pipeline.ops[cur_idx + 1]);
				flt_scratch = &static_cast<FilterOperatorState &>(*run.local_ops[cur_idx]).eval_state;
				prj_scratch = &static_cast<ProjectionOperatorState &>(*run.local_ops[cur_idx + 1]).eval_state;
			}
			else if (op->type() == ExecOperatorType::PROJECTION && cur_idx + 1 == n_ops)
			{
				prj_op = static_cast<ExecProjection *>(op);
				prj_scratch = &static_cast<ProjectionOperatorState &>(*run.local_ops[cur_idx]).eval_state;
			}
			else if (op->type() == ExecOperatorType::FILTER && cur_idx + 1 == n_ops)
			{
				flt_op = static_cast<ExecFilter *>(op);
				flt_scratch = &static_cast<FilterOperatorState &>(*run.local_ops[cur_idx]).eval_state;
			}

			if (flt_scratch != nullptr || prj_scratch != nullptr)
			{
				OperatorSinkInput sink_in{*shared.global_sink, *run.local_sink};
				uint64_t matched_rows = 0;
				instr_time start{};
				if (timing)
					INSTR_TIME_SET_CURRENT(start);
				if (pipeline.sink->TrySinkFusedFilterProjection(
						ctx, *cur_chunk, sink_in, flt_scratch, prj_scratch, &matched_rows))
				{
					if (inst)
					{
						if (flt_op != nullptr)
							RecordOpStatsLocal(ctx, run, flt_op, matched_rows, false, start);
						if (prj_op != nullptr)
							RecordOpStatsLocal(ctx, run, prj_op, matched_rows, false, start);
						RecordOpStatsLocal(ctx, run, pipeline.sink, matched_rows, timing, start);
					}
					if (!backtrack())
						return PushResult::NEED_MORE_INPUT;
					continue;
				}
			}
		}

		/* Phase 1: Fused Filter -> Projection JIT fast path. */
		if (op->type() == ExecOperatorType::FILTER &&
		    cur_idx + 1 < n_ops &&
		    pipeline.ops[cur_idx + 1]->type() == ExecOperatorType::PROJECTION &&
		    cur_chunk->logical_count() > 0)
		{
			auto *filter_op = static_cast<ExecFilter *>(op);
			auto *proj_op = static_cast<ExecProjection *>(pipeline.ops[cur_idx + 1]);
			if (!filter_op->program().Empty() && !proj_op->program().Empty())
			{
				auto &fstate = static_cast<FilterOperatorState &>(*run.local_ops[cur_idx]);
				uint16_t selected_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
				instr_time start{};
				if (timing)
					INSTR_TIME_SET_CURRENT(start);
				const int32_t matched = TryEvalFusedFilterProjectionJit(
					ctx, *cur_chunk, fstate.eval_state, proj_op->program(), selected_rows);
				if (matched >= 0)
				{
					if (inst)
					{
						RecordOpStatsLocal(ctx, run, filter_op, static_cast<uint64_t>(matched), timing, start);
						RecordOpStatsLocal(ctx, run, proj_op, static_cast<uint64_t>(matched), false, start);
					}
					if (matched == 0)
					{
						cur_chunk->reset_lightweight();
						if (!backtrack())
							return PushResult::NEED_MORE_INPUT;
						continue;
					}
					if (cur_chunk->has_selection || static_cast<uint16_t>(matched) < cur_chunk->count)
						cur_chunk->set_selection(selected_rows, static_cast<uint16_t>(matched));
					cur_idx += 2;
					continue;
				}
			}
		}

		/* Step 4B: Multi-table Resident Hash Join Probe Chain Fusion (op0 -> op1). */
		if (op->type() == ExecOperatorType::HASH_JOIN_PROBE &&
		    cur_idx + 1 < n_ops &&
		    pipeline.ops[cur_idx + 1]->type() == ExecOperatorType::HASH_JOIN_PROBE)
		{
			Assert(cur_idx + 1 < run.run_op_outputs.size() &&
			       run.run_op_outputs[cur_idx].IsValid() &&
			       run.run_op_outputs[cur_idx + 1].IsValid());
			auto *probe0 = static_cast<ExecHashJoinProbe *>(op);
			auto *probe1 = static_cast<ExecHashJoinProbe *>(pipeline.ops[cur_idx + 1]);
			PipelineChunk *mid_scratch = run.run_op_outputs[cur_idx].chunk;
			PipelineChunk *out1 = run.run_op_outputs[cur_idx + 1].chunk;
			Assert(mid_scratch != nullptr && out1 != nullptr &&
			       mid_scratch != cur_chunk && out1 != cur_chunk);
			run.stage_inputs[cur_idx] = cur_chunk;

			uint64_t op0_rows = 0;
			bool pair_drained = true;
			OperatorResultType pair_res = OperatorResultType::NEED_MORE_INPUT;
			instr_time start{};
			if (timing)
				INSTR_TIME_SET_CURRENT(start);
			if (TryExecuteFusedJoinProbePair(
					ctx, *probe0, *run.local_ops[cur_idx],
					*probe1, *run.local_ops[cur_idx + 1],
					*cur_chunk, *mid_scratch, *out1,
					&op0_rows, &pair_drained, &pair_res))
			{
				if (inst)
				{
					const uint64_t out1_rows =
						(pair_res == OperatorResultType::HAVE_MORE_OUTPUT) ? out1->logical_count() : 0;
					RecordOpStatsLocal(ctx, run, probe0, op0_rows, timing, start);
					RecordOpStatsLocal(ctx, run, probe1, out1_rows, false, start);
				}
				if (pair_res == OperatorResultType::BLOCKED)
					RaiseBlockedForbidden();
				if (pair_res == OperatorResultType::FINISHED)
					return PushResult::FINISHED;
				if (pair_res == OperatorResultType::NEED_MORE_INPUT)
				{
					if (!backtrack())
						return PushResult::NEED_MORE_INPUT;
					continue;
				}
				if (!pair_drained)
					run.in_process_ops.push_back(cur_idx);
				cur_chunk = out1;
				cur_idx += 2;
				continue;
			}
		}

		OperatorState &op_state = *run.local_ops[cur_idx];
		if (op->SupportsInPlace())
		{
			instr_time start{};
			if (timing)
				INSTR_TIME_SET_CURRENT(start);
			const OperatorResultType ores = op->ExecuteInPlace(ctx, *cur_chunk, op_state);
			if (inst)
			{
				const uint64_t rows =
					(ores == OperatorResultType::HAVE_MORE_OUTPUT) ? cur_chunk->logical_count() : 0;
				RecordOpStatsLocal(ctx, run, op, rows, timing, start);
			}
			if (ores == OperatorResultType::BLOCKED)
				RaiseBlockedForbidden();
			if (ores == OperatorResultType::FINISHED)
			{
				if (op->EmitsEarlySaturationOnFinish() &&
				    out_pipeline_finished != nullptr &&
				    !PipelineCancelRequested(ctx) &&
				    CanPropagateEarlySaturationFrom(pipeline, cur_idx))
				{
					*out_pipeline_finished = true;
				}
				return PushResult::FINISHED;
			}
			if (ores == OperatorResultType::NEED_MORE_INPUT)
			{
				if (!backtrack())
					return PushResult::NEED_MORE_INPUT;
				continue;
			}
			++cur_idx;
			continue;
		}

		Assert(cur_idx < run.run_op_outputs.size() && run.run_op_outputs[cur_idx].IsValid());
		PipelineChunk *out = run.run_op_outputs[cur_idx].chunk;
		Assert(out != nullptr && out != cur_chunk);
		run.stage_inputs[cur_idx] = cur_chunk;
		out->reset();
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const OperatorResultType ores = op->Execute(ctx, *cur_chunk, *out, op_state);
		if (inst)
		{
			const uint64_t rows =
				(ores == OperatorResultType::HAVE_MORE_OUTPUT) ? out->logical_count() : 0;
			RecordOpStatsLocal(ctx, run, op, rows, timing, start);
		}
		if (ores == OperatorResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (ores == OperatorResultType::FINISHED)
		{
			if (op->EmitsEarlySaturationOnFinish() &&
			    out_pipeline_finished != nullptr &&
			    !PipelineCancelRequested(ctx) &&
			    CanPropagateEarlySaturationFrom(pipeline, cur_idx))
			{
				*out_pipeline_finished = true;
			}
			return PushResult::FINISHED;
		}
		if (ores == OperatorResultType::NEED_MORE_INPUT)
		{
			if (!backtrack())
				return PushResult::NEED_MORE_INPUT;
			continue;
		}
		run.in_process_ops.push_back(cur_idx);
		cur_chunk = out;
		++cur_idx;
	}
}

}  /* namespace */

Task::Task(EventId event_id, EventAction action, Pipeline *pipeline,
           WorkerTaskRuntime *runtime, uint32_t task_index,
           uint32_t partition_id)
	: event_id_(event_id)
	, action_(action)
	, pipeline_(pipeline)
	, runtime_(runtime)
	, task_index_(task_index)
	, partition_id_(partition_id) {}

PipelineRunTask::PipelineRunTask(EventId event_id, Pipeline *pipeline,
                                 WorkerTaskRuntime *runtime,
                                 uint32_t task_index)
	: Task(event_id, EventAction::PIPELINE_RUN, pipeline, runtime, task_index) {}

TaskExecutionResult
PipelineRunTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));

	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);

	TrimLocalScratchIfUnderPressure(rt);

	auto mark_sink_saturated = [&]() {
		if (rt.control != nullptr &&
		    DsaPointerIsValid(rt.control->meta_pipeline_states_root) &&
		    pipeline_->meta_pipeline_id < rt.control->meta_pipeline_count)
		{
			auto *metas = static_cast<MetaPipelineShmState *>(
				dsa_get_address(ctx.dsa, rt.control->meta_pipeline_states_root));
			pg_atomic_write_u32(&metas[pipeline_->meta_pipeline_id].sink_saturated, 1);
		}
	};

	auto is_sink_saturated = [&]() -> bool {
		if (rt.control != nullptr &&
		    DsaPointerIsValid(rt.control->meta_pipeline_states_root) &&
		    pipeline_->meta_pipeline_id < rt.control->meta_pipeline_count)
		{
			auto *metas = static_cast<MetaPipelineShmState *>(
				dsa_get_address(ctx.dsa, rt.control->meta_pipeline_states_root));
			if (pg_atomic_read_u32(&metas[pipeline_->meta_pipeline_id].sink_saturated) != 0)
				return true;
		}
		return pipeline_->sink->IsSinkSaturated(ctx);
	};

	auto mark_pipeline_finished = [&]() {
		if (rt.control != nullptr &&
		    DsaPointerIsValid(rt.control->event_states_root) &&
		    event_id_ < rt.control->event_count)
		{
			auto *events = static_cast<EventShmState *>(
				dsa_get_address(ctx.dsa, rt.control->event_states_root));
			pg_atomic_write_u32(&events[event_id_].pipeline_early_finished, 1);
		}
	};

	auto is_pipeline_finished = [&]() -> bool {
		if (rt.control != nullptr &&
		    DsaPointerIsValid(rt.control->event_states_root) &&
		    event_id_ < rt.control->event_count)
		{
			auto *events = static_cast<EventShmState *>(
				dsa_get_address(ctx.dsa, rt.control->event_states_root));
			if (pg_atomic_read_u32(&events[event_id_].pipeline_early_finished) != 0)
				return true;
		}
		return false;
	};

	if (rt.control != nullptr && pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
		return TaskExecutionResult::TASK_FINISHED;
	if (is_sink_saturated() || is_pipeline_finished())
		return TaskExecutionResult::TASK_FINISHED;

	/* Short-circuit LIMIT 0 before pulling from source or leasing a sink slot
	 * (lazy SQL semantics, e.g. SELECT * FROM (VALUES (1, 1/0)) v LIMIT 0).
	 * Mark only this pipeline event finished so sibling pipelines in the same
	 * MetaPipeline (e.g. other UNION ALL branches) still run. */
	for (size_t op_i = 0; op_i < pipeline_->ops.size(); ++op_i)
	{
		if (!pipeline_->ops[op_i]->CanShortCircuitBeforeSource())
			continue;
		if (CanPropagateEarlySaturationFrom(*pipeline_, op_i))
		{
			mark_pipeline_finished();
			return TaskExecutionResult::TASK_FINISHED;
		}
	}

	MetaSlotLeaseGuard slot_guard(ctx, rt.control, pipeline_->meta_pipeline_id, task_index_);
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
		run.local_sink.reset();
		ReleaseRunChunks(rt, run);
		slot_guard.Release();
		return TaskExecutionResult::TASK_FINISHED;
	};

	bool sink_saturated = false;
	bool pipeline_finished = false;
	for (;;)
	{
		if (rt.control != nullptr &&
		    pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
			return finish_run();
		CHECK_FOR_INTERRUPTS();
		if (rt.poll_leader_hook != nullptr)
			rt.poll_leader_hook(rt.poll_leader_arg);
		if (is_sink_saturated() || is_pipeline_finished())
			return finish_run();

		if (run.source_exhausted)
		{
			/* Flush intermediate operators left to right via FinalExecute. */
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
				const uint64_t rows =
					(ores == OperatorResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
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
			if (PushChunkThroughPipeline(ctx, *pipeline_, shared, run,
			                             run.final_op_index + 1, src_chunk,
			                             &sink_saturated, &pipeline_finished) == PushResult::FINISHED)
			{
				if (sink_saturated)
					mark_sink_saturated();
				if (pipeline_finished)
					mark_pipeline_finished();
				return finish_run();
			}
			continue;
		}

		OperatorSourceInput src_in{*shared.global_source, *run.local_source};
		src_chunk.reset();
		instr_time start{};
		if (timing)
			INSTR_TIME_SET_CURRENT(start);
		const SourceResultType sres = pipeline_->source->GetData(ctx, src_chunk, src_in);
		if (inst)
		{
			const uint64_t rows =
				(sres == SourceResultType::HAVE_MORE_OUTPUT) ? src_chunk.logical_count() : 0;
			RecordOpStatsLocal(ctx, run, pipeline_->source, rows, timing, start);
		}
		if (sres == SourceResultType::BLOCKED)
			RaiseBlockedForbidden();
		if (sres == SourceResultType::FINISHED)
		{
			run.source_exhausted = true;
			continue;
		}

		if (PushChunkThroughPipeline(ctx, *pipeline_, shared, run, 0, src_chunk,
		                             &sink_saturated, &pipeline_finished) == PushResult::FINISHED)
		{
			if (sink_saturated)
				mark_sink_saturated();
			if (pipeline_finished)
				mark_pipeline_finished();
			return finish_run();
		}
	}
}

OperatorWorkTask::OperatorWorkTask(EventId event_id,
                                   Pipeline *pipeline,
                                   WorkerTaskRuntime *runtime,
                                   uint32_t task_index,
                                   uint32_t partition_id,
                                   EventStageRole stage_role,
                                   uint16_t stage_op_idx,
                                   uint8_t op_work_kind,
                                   uint16_t generation)
	: Task(event_id, EventAction::OPERATOR_WORK, pipeline, runtime, task_index, partition_id)
	, stage_role_(stage_role)
	, stage_op_idx_(stage_op_idx)
	, op_work_kind_(op_work_kind)
	, generation_(generation) {}

TaskExecutionResult
OperatorWorkTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	if (rt.control != nullptr && pg_atomic_read_u32(&rt.control->shutdown_requested) != 0)
		return TaskExecutionResult::TASK_FINISHED;

	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);

	ExecOperator *target = nullptr;
	switch (stage_role_)
	{
		case EventStageRole::SOURCE:
			target = pipeline_->source;
			break;
		case EventStageRole::MID_OP:
			Assert(stage_op_idx_ < pipeline_->ops.size());
			target = pipeline_->ops[stage_op_idx_];
			break;
		case EventStageRole::SINK:
			target = pipeline_->sink;
			break;
	}
	if (target == nullptr)
		return TaskExecutionResult::TASK_ERROR;

	const bool inst = (ctx.control != nullptr && ctx.control->instrument_enabled != 0);
	const bool timing = inst && (ctx.control->instrument_timing != 0);
	instr_time start{};
	if (timing)
		INSTR_TIME_SET_CURRENT(start);
	target->ExecuteOperatorWorkTask(ctx, op_work_kind_, generation_, task_index_, partition_id_);
	if (inst)
		RecordOpStatsShared(ctx, target, 0, timing, start);
	return TaskExecutionResult::TASK_FINISHED;
}

PipelineCombineTask::PipelineCombineTask(EventId event_id,
                                         Pipeline *pipeline,
                                         WorkerTaskRuntime *runtime,
                                         uint32_t task_index,
                                         uint32_t partition_id)
	: Task(event_id, EventAction::SINK_COMBINE, pipeline, runtime, task_index, partition_id) {}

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
	: Task(event_id, EventAction::SINK_FINALIZE, pipeline, runtime, task_index, partition_id) {}

TaskExecutionResult
PipelineFinalizeTask::Execute()
{
	auto &rt = *runtime_;
	auto &ctx = rt.exec_ctx;
	yaap::core::decimal_special::ScopedAttach decimal_special_scope(
		pipeline::DecimalSpecialSharedFlag(rt.control));
	TaskIndexGuard task_guard(ctx, partition_id_ == UINT32_MAX ? task_index_ : UINT32_MAX);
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
