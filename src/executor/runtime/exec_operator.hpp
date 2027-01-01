#pragma once

/*
 * runtime/exec_operator.hpp
 *
 * Unified ExecOperator base class fusing Source / Operator / Sink roles with
 * explicit capability contracts and lifecycle boundaries.
 *
 * Execution model invariant:
 *   pg_yaap runs a whole-task, non-resumable execution model. Every operator
 *   entry point (GetData, Execute, ExecuteInPlace, FinalExecute, SinkChunk,
 *   FinishLocalSink, Combine, Finalize, FinalizePartition) MUST run to a
 *   definitive progress state and MUST NOT return `BLOCKED` (reserved only for
 *   future cooperative task suspension; returning `BLOCKED` aborts in task.cpp).
 */

#include <cstdint>
#include <memory>

#include "common/exec_error.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/leader_output_session.hpp"
#include "runtime/operator.hpp"
#include "runtime/runtime_filter_state.hpp"
#include "runtime/shared_channel_state.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"

namespace pg_yaap {
namespace pipeline {

enum class ExecOperatorType : uint8_t {
	SEQ_SCAN,
	BITMAP_HEAP_SCAN,
	INDEX_SCAN,
	INDEX_ONLY_SCAN,
	DUMMY_SCAN,
	VALUES_SCAN,
	DELIM_SCAN,
	MATERIALIZE,
	HASH_AGGREGATE,
	PERFECT_HASH_AGGREGATE,
	HASH_JOIN,
	CROSS_PRODUCT,
	ORDER,
	TOP_N,
	OUTPUT,
	FILTER,
	LIMIT,
	EXPAND_ROWS,
	PROJECTION,
	HASH_JOIN_PROBE,
	HASH_JOIN_SOURCE,
	WINDOW,
	STREAMING_WINDOW,
	RANGE_JOIN,
	HEAP_FETCH,
};

struct Pipeline;

/* Lightweight metadata-only work batch returned by an operator during an
 * OPERATOR_WORK event. Actual computation/I/O runs in ExecuteOperatorWorkTask. */
struct OperatorWorkBatchPlan {
	uint32_t task_count = 0;
	uint32_t max_concurrency = 0;
	uint8_t  op_work_kind = 0;
	bool     partitioned = false;
};

/* Lightweight metadata-only wave plan returned by a multi-wave Source (such as
 * ExecHashJoinSource or ExecBitmapHeapScan). Either dispatches an OPERATOR_WORK
 * preparation wave on the source operator or dispatches a PIPELINE_RUN wave. */
struct SourceWavePlan {
	uint32_t task_count = 0;
	uint32_t max_concurrency = 0;
	uint8_t  op_work_kind = 0;
	bool     is_stream_wave = true;
	bool     partitioned = false;
};

class ExecOperator : public PgMemoryContextObject {
public:
	explicit ExecOperator(ExecOperatorType type) : type_(type) {}
	virtual ~ExecOperator() = default;

	ExecOperatorType type() const noexcept { return type_; }

	/* ---------------------------------------------------------------------
	 * 1. Role & Vector Encoding Capabilities
	 *    Queried by TaskScheduler::Activate and PipelineRunTask before
	 *    allocating per-stage chunks or choosing task fan-out.
	 * --------------------------------------------------------------------- */
	virtual bool IsSource() const { return false; }
	virtual bool IsSink() const { return false; }
	virtual bool ParallelSource() const { return false; }
	virtual bool SupportsInPlace() const { return false; }
	virtual bool AcceptsEncodedVectors() const { return false; }
	virtual bool RequiresExclusivePipelineRun() const { return false; }
	/* Worker count hint for the scheduler (0 = unbounded up to num_workers). */
	virtual int MaxThreads(ExecCtx &ctx) const {
		(void) ctx;
		return 0;
	}

	/* ---------------------------------------------------------------------
	 * 2. Early Termination & Zero-Row Gate Capabilities
	 *    Lifecycle:
	 *      - CanShortCircuitBeforeSource(): checked before pulling from source
	 *        or leasing a MetaPipeline partial slot (e.g. LIMIT 0).
	 *      - EmitsEarlySaturationOnFinish() / BlocksUpstreamEarlySaturation():
	 *        controls propagation of mid-pipeline FINISHED (e.g. LIMIT N) when
	 *        downstream stateful operators (HasFinalExecute()) must drain first.
	 *      - IsSinkSaturated(): checked between chunks to stop upstream sources.
	 *      - IsZeroOutputShortCircuited() / OnPipelineShortCircuited(): invoked
	 *        by TaskScheduler when a pipeline is gated off with 0 tasks.
	 * --------------------------------------------------------------------- */
	virtual bool HasFinalExecute() const { return false; }
	virtual bool BlocksUpstreamEarlySaturation() const { return HasFinalExecute(); }
	virtual bool EmitsEarlySaturationOnFinish() const { return false; }
	virtual bool CanShortCircuitBeforeSource() const { return false; }
	virtual bool IsSinkSaturated(ExecCtx &ctx) const {
		(void) ctx;
		return false;
	}
	virtual bool IsZeroOutputShortCircuited(ExecCtx &ctx) const {
		(void) ctx;
		return false;
	}
	virtual void OnPipelineShortCircuited(ExecCtx &ctx) { (void) ctx; }

	/* ---------------------------------------------------------------------
	 * 3. Multi-Wave & Operator-Owned Background Work Capabilities
	 *    Lifecycle:
	 *      - PlanNextOperatorWork() / PlanNextSourceWave() run under the
	 *        scheduler mutex and MUST remain O(1)/metadata-only (never perform
	 *        tuple copying, hash building, or disk I/O).
	 *      - ExecuteOperatorWorkTask() executes the scheduled wave concurrently
	 *        across workers for EventAction::OPERATOR_WORK.
	 * --------------------------------------------------------------------- */
	virtual bool HasMultiWaveSource() const { return false; }
	virtual OperatorWorkBatchPlan PlanNextOperatorWork(ExecCtx &ctx, uint32_t max_workers) {
		(void) ctx;
		(void) max_workers;
		return {};
	}
	virtual SourceWavePlan PlanNextSourceWave(ExecCtx &ctx,
	                                          uint32_t max_prep_workers,
	                                          uint32_t max_emit_workers,
	                                          bool sink_saturated) {
		(void) ctx;
		(void) max_prep_workers;
		(void) max_emit_workers;
		(void) sink_saturated;
		return {};
	}
	virtual void ExecuteOperatorWorkTask(ExecCtx &ctx,
	                                     uint8_t op_work_kind,
	                                     uint16_t generation,
	                                     uint32_t task_index,
	                                     uint32_t partition_id) {
		(void) ctx;
		(void) op_work_kind;
		(void) generation;
		(void) task_index;
		(void) partition_id;
	}

	/* ---------------------------------------------------------------------
	 * 4. Shared Resource Lifecycle & Leader Output Session Binding
	 *    Lifecycle:
	 *      - InitializeShared{Source,Operator,Sink}State(): called once under
	 *        TaskScheduler::Activate before dispatching tasks for the stage.
	 *      - ReleaseAfterConsumerRun(): called when the last consumer pipeline
	 *        run finishes so large intermediate DSA structures free eagerly.
	 *      - ReleaseAtQueryEnd(): idempotent final teardown at epoch/query end.
	 * --------------------------------------------------------------------- */
	virtual void InitializeSharedSourceState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedOperatorState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedSinkState(ExecCtx &ctx) { (void) ctx; }
	virtual void ReleaseAfterConsumerRun(ExecCtx &ctx) { (void) ctx; }
	virtual void ReleaseAtQueryEnd(ExecCtx &ctx) { (void) ctx; }
	virtual void BindLeaderOutputSession(AbstractLeaderOutputSession *session) {
		(void) session;
	}

	/* ---------------------------------------------------------------------
	 * 5. Source Role Dataflow
	 * --------------------------------------------------------------------- */
	virtual std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) {
		(void) ctx;
		return nullptr;
	}
	virtual std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) {
		(void) ctx; (void) gstate;
		return nullptr;
	}
	virtual SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) {
		(void) ctx; (void) out; (void) input;
		return SourceResultType::FINISHED;
	}

	/* ---------------------------------------------------------------------
	 * 6. Intermediate Streaming Operator Role Dataflow
	 * --------------------------------------------------------------------- */
	virtual std::unique_ptr<GlobalOperatorState> GetGlobalOperatorState(ExecCtx &ctx) {
		(void) ctx;
		return nullptr;
	}
	virtual std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) {
		(void) ctx;
		return nullptr;
	}
	virtual OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) {
		(void) ctx; (void) in; (void) out; (void) state;
		return OperatorResultType::FINISHED;
	}
	virtual OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) {
		(void) ctx; (void) chunk; (void) state;
		return OperatorResultType::FINISHED;
	}
	virtual OperatorResultType FinalExecute(ExecCtx &ctx, PipelineChunk &out, OperatorState &state) {
		(void) ctx; (void) out; (void) state;
		return OperatorResultType::NEED_MORE_INPUT;
	}

	/* ---------------------------------------------------------------------
	 * 7. Sink Role Dataflow (SinkChunk -> FinishLocalSink -> Combine -> Finalize)
	 * --------------------------------------------------------------------- */
	virtual std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &ctx) {
		(void) ctx;
		return nullptr;
	}
	virtual std::unique_ptr<LocalSinkState> GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) {
		(void) ctx; (void) gstate;
		return nullptr;
	}
	virtual SinkResultType SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) {
		(void) ctx; (void) in; (void) input;
		return SinkResultType::FINISHED;
	}
	/* Complete the RUN's process-private sink writers before publishing task
	 * completion. Later COMBINE tasks must depend only on shared payloads. */
	virtual SinkCombineResultType FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) {
		(void) ctx; (void) input;
		return SinkCombineResultType::FINISHED;
	}
	virtual SinkCombineResultType Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) {
		(void) ctx; (void) input;
		return SinkCombineResultType::FINISHED;
	}
	virtual SinkFinalizeType Finalize(ExecCtx &ctx, GlobalSinkState &gstate) {
		(void) ctx; (void) gstate;
		return SinkFinalizeType::READY;
	}
	virtual SinkFinalizeType FinalizePartition(ExecCtx &ctx, GlobalSinkState &gstate, uint32_t partition_id) {
		(void) ctx; (void) gstate; (void) partition_id;
		YaapThrowInternalError("pg_yaap: partitioned FINALIZE task is not supported by sink operator");
		return SinkFinalizeType::BLOCKED;
	}
	virtual SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const {
		(void) ctx;
		return {run_tasks, run_tasks, false};
	}
	virtual SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const {
		(void) ctx; (void) run_tasks;
		return {1, 1, false};
	}
	virtual bool CombineIsTrivial() const { return false; }

	/* ---------------------------------------------------------------------
	 * 8. Stage Identity & Cross-Pipeline Shared Channel Attachment
	 * --------------------------------------------------------------------- */
	uint32_t operator_id() const noexcept { return operator_id_; }
	uint32_t stage_id() const noexcept { return stage_id_; }
	void BindStageIdentity(uint32_t op_id, uint32_t st_id) noexcept {
		operator_id_ = op_id;
		stage_id_ = st_id;
	}

	struct SharedChannelState *shared_channel() const noexcept { return shared_channel_; }
	struct SharedChannelState *secondary_channel() const noexcept { return secondary_channel_; }
	virtual struct SharedChannelState *payload_channel() const noexcept { return shared_channel_; }
	void BindSharedChannels(struct SharedChannelState *primary,
	                        struct SharedChannelState *secondary = nullptr) noexcept {
		shared_channel_ = primary;
		secondary_channel_ = secondary;
	}

protected:
	ExecOperatorType type_;

private:
	uint32_t                   operator_id_ = UINT32_MAX;
	uint32_t                   stage_id_ = UINT32_MAX;
	struct SharedChannelState *shared_channel_ = nullptr;
	struct SharedChannelState *secondary_channel_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
