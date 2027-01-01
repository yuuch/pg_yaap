#pragma once

/* Complete tasks are claimed from the shared queue by any idle executor.
 * PIPELINE_RUN leases an exclusive MetaPipeline partial-state slot [0, W),
 * runs an iterative DuckDB-style push PipelineExecutor loop, publishes sink
 * partials, and releases the slot before completing the event counter. */

#include <cstdint>
#include <memory>

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "common/yaap_atomics.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/operator.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "vector/chunk_pool.hpp"
#include "vector/pipeline_chunk.hpp"

namespace pg_yaap {
namespace pipeline {

struct Pipeline;
struct PipelineSharedControl;

/* Process-local views over shared pipeline state (reusable across tasks). */
struct ProcessPipelineSharedState : PgMemoryContextObject {
	explicit ProcessPipelineSharedState(YaapMemoryContext mcxt)
		: global_ops(PgMemoryContextAllocator<std::unique_ptr<GlobalOperatorState>>(mcxt))
	{
	}

	std::unique_ptr<GlobalSourceState> global_source;
	std::unique_ptr<GlobalSinkState> global_sink;
	PgVector<std::unique_ptr<GlobalOperatorState>> global_ops;
};

struct LocalStageStatDelta {
	uint64_t rows_out = 0;
	uint64_t elapsed_ns = 0;
	uint64_t calls = 0;
};

/* Private execution state owned exclusively by one claimed PIPELINE_RUN task. */
struct RunTaskExecState : PgMemoryContextObject {
	explicit RunTaskExecState(YaapMemoryContext mcxt)
		: local_ops(PgMemoryContextAllocator<std::unique_ptr<OperatorState>>(mcxt)),
		  run_op_outputs(PgMemoryContextAllocator<ChunkLease>(mcxt)),
		  stage_inputs(PgMemoryContextAllocator<PipelineChunk *>(mcxt)),
		  in_process_ops(PgMemoryContextAllocator<size_t>(mcxt)),
		  local_stage_stats(PgMemoryContextAllocator<LocalStageStatDelta>(mcxt))
	{
	}

	std::unique_ptr<LocalSourceState> local_source;
	std::unique_ptr<LocalSinkState> local_sink;
	PgVector<std::unique_ptr<OperatorState>> local_ops;
	ChunkLease run_src_chunk;
	/* Every non-in-place intermediate operator owns a dedicated output chunk
	 * so downstream operators never alias or clobber a resumable input batch. */
	PgVector<ChunkLease> run_op_outputs;
	PgVector<PipelineChunk *> stage_inputs;
	PgVector<size_t> in_process_ops;
	PgVector<LocalStageStatDelta> local_stage_stats;
	uint64_t run_op_output_bytes = 0;
	bool source_exhausted = false;
	size_t final_op_index = 0;
};

struct WorkerTaskRuntime {
	explicit WorkerTaskRuntime(ExecCtx ctx, PipelineSharedControl *ctl = nullptr)
		: exec_ctx(ctx),
		  control(ctl),
		  per_pipeline(PgMemoryContextAllocator<std::unique_ptr<ProcessPipelineSharedState>>(ctx.mcxt)),
		  chunk_pool(ctx.mcxt)
	{
	}

	ExecCtx exec_ctx;
	PipelineSharedControl *control;
	PgVector<std::unique_ptr<ProcessPipelineSharedState>> per_pipeline;
	LocalChunkPool chunk_pool;
	void (*poll_leader_hook)(void *arg) = nullptr;
	void *poll_leader_arg = nullptr;

	ProcessPipelineSharedState &GetOrCreatePipelineState(PipelineId pipeline_id)
	{
		YAAP_ASSERT(pipeline_id != INVALID_PIPELINE_ID);
		const size_t idx = static_cast<size_t>(pipeline_id);
		if (per_pipeline.size() <= idx)
			per_pipeline.resize(idx + 1);
		if (!per_pipeline[idx])
			per_pipeline[idx] = MakePgUnique<ProcessPipelineSharedState>(exec_ctx.mcxt, exec_ctx.mcxt);
		return *per_pipeline[idx];
	}
};

enum class TaskExecutionResult : uint8_t {
	TASK_FINISHED,
	TASK_ERROR,
};

class Task : public PgMemoryContextObject {
public:
	Task(EventId event_id, EventAction action, Pipeline *pipeline,
	     WorkerTaskRuntime *runtime, uint32_t task_index,
	     uint32_t partition_id = UINT32_MAX);
	virtual ~Task() = default;

	Task(const Task &)            = delete;
	Task &operator=(const Task &) = delete;

	virtual TaskExecutionResult Execute() = 0;

	EventId event_id() const { return event_id_; }
	EventAction action() const { return action_; }
	Pipeline *pipeline() const { return pipeline_; }
	WorkerTaskRuntime *runtime() const { return runtime_; }
	uint32_t task_index() const { return task_index_; }
	uint32_t partition_id() const { return partition_id_; }

protected:
	EventId event_id_;
	EventAction action_;
	Pipeline *pipeline_;
	WorkerTaskRuntime *runtime_;
	uint32_t task_index_;
	uint32_t partition_id_;
};

class PipelineRunTask final : public Task {
public:
	PipelineRunTask(EventId event_id, Pipeline *pipeline,
	                WorkerTaskRuntime *runtime, uint32_t task_index);

	TaskExecutionResult Execute() override;
};

class OperatorWorkTask final : public Task {
public:
	OperatorWorkTask(EventId event_id, Pipeline *pipeline,
	                 WorkerTaskRuntime *runtime, uint32_t task_index,
	                 uint32_t partition_id, EventStageRole stage_role,
	                 uint16_t stage_op_idx, uint8_t op_work_kind,
	                 uint16_t generation);

	TaskExecutionResult Execute() override;

private:
	EventStageRole stage_role_;
	uint16_t stage_op_idx_;
	uint8_t op_work_kind_;
	uint16_t generation_;
};

class PipelineCombineTask final : public Task {
public:
	PipelineCombineTask(EventId event_id, Pipeline *pipeline,
	                    WorkerTaskRuntime *runtime, uint32_t task_index,
	                    uint32_t partition_id);

	TaskExecutionResult Execute() override;
};

class PipelineFinalizeTask final : public Task {
public:
	PipelineFinalizeTask(EventId event_id, Pipeline *pipeline,
	                     WorkerTaskRuntime *runtime, uint32_t task_index,
	                     uint32_t partition_id = UINT32_MAX);

	TaskExecutionResult Execute() override;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
