#pragma once

/* Complete tasks are claimed from the shared queue by any idle executor.
 * RUN owns its private state until completion and publishes sink partials before
 * completing the event counter. Subsequent COMBINE tasks resolve shared data;
 * they never depend on the process that executed RUN. */

#include <cstdint>
#include <memory>

extern "C" {
#include "postgres.h"
}

#include "common/memory.hpp"
#include "vector/pg_data_chunk.hpp"
#include "vector/chunk_pool.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/operator.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

struct Pipeline;
struct PipelineSharedControl;

/* Process-local views over shared pipeline state (reusable across tasks). */
struct ProcessPipelineSharedState : PgMemoryContextObject {
	std::unique_ptr<GlobalSourceState> global_source;
	std::unique_ptr<GlobalSinkState> global_sink;
	PgVector<std::unique_ptr<GlobalOperatorState>> global_ops;
};

struct LocalStageStatDelta {
	uint64_t rows_out = 0;
	uint64_t elapsed_ns = 0;
	uint64_t calls = 0;
};

/* Private execution state owned exclusively by one claimed RUN task. */
struct RunTaskExecState : PgMemoryContextObject {
	std::unique_ptr<LocalSourceState> local_source;
	std::unique_ptr<LocalSinkState> local_sink;
	PgVector<std::unique_ptr<OperatorState>> local_ops;
	ChunkLease run_src_chunk;
	/* Every non-in-place intermediate operator owns a dedicated output chunk
	 * so downstream operators never alias or clobber a resumable input batch. */
	PgVector<ChunkLease> run_op_outputs;
	PgVector<LocalStageStatDelta> local_stage_stats;
	uint64_t run_op_output_bytes = 0;
	bool source_exhausted = false;
	size_t final_op_index = 0;
};

struct WorkerTaskRuntime {
	ExecCtx exec_ctx;
	PipelineSharedControl *control;
	PgVector<std::unique_ptr<ProcessPipelineSharedState>> per_pipeline;
	LocalChunkPool chunk_pool;
	void (*poll_leader_hook)(void *arg) = nullptr;
	void *poll_leader_arg = nullptr;

	ProcessPipelineSharedState &GetOrCreatePipelineState(PipelineId pipeline_id)
	{
		Assert(pipeline_id != INVALID_PIPELINE_ID);
		const size_t idx = static_cast<size_t>(pipeline_id);
		if (per_pipeline.size() <= idx)
			per_pipeline.resize(idx + 1);
		if (!per_pipeline[idx])
			per_pipeline[idx] = std::make_unique<ProcessPipelineSharedState>();
		return *per_pipeline[idx];
	}
};

enum class TaskExecutionResult : uint8_t {
	TASK_FINISHED,
	TASK_ERROR,
};

class Task : public PgMemoryContextObject {
public:
	Task(EventId event_id, TaskKind kind, Pipeline *pipeline,
	     WorkerTaskRuntime *runtime, uint32_t task_index,
	     uint32_t partition_id = UINT32_MAX);
	virtual ~Task() = default;

	Task(const Task &)            = delete;
	Task &operator=(const Task &) = delete;

	virtual TaskExecutionResult Execute() = 0;

	EventId event_id() const { return event_id_; }
	TaskKind kind() const { return kind_; }
	Pipeline *pipeline() const { return pipeline_; }
	WorkerTaskRuntime *runtime() const { return runtime_; }
	uint32_t task_index() const { return task_index_; }
	uint32_t partition_id() const { return partition_id_; }

protected:
	EventId event_id_;
	TaskKind kind_;
	Pipeline *pipeline_;
	WorkerTaskRuntime *runtime_;
	uint32_t task_index_;
	uint32_t partition_id_;
};

class PipelineRunTask final : public Task {
public:
	PipelineRunTask(EventId event_id, Pipeline *pipeline,
	                WorkerTaskRuntime *runtime, uint32_t task_index,
	                RunSubKind sub_kind = RunSubKind::STREAM_SOURCE,
	                uint8_t stage_op = 0);

	TaskExecutionResult Execute() override;

private:
	RunSubKind sub_kind_ = RunSubKind::STREAM_SOURCE;
	uint8_t stage_op_ = 0;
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
