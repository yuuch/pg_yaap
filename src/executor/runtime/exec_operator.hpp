#pragma once

/*
 * runtime/exec_operator.hpp
 *
 * Unified ExecOperator base class fusing Source / Operator / Sink roles
 * via IsSource() / IsSink() flags, plus lightweight metadata-only work batch
 * planning for EventAction::OPERATOR_WORK and multi-wave Source operators.
 */

#include <cstdint>
#include <memory>

#include "common/memory.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/operator.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "common/pipeline_types.hpp"

extern "C" {
struct QueryDesc;
}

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
 * ExecHashJoinSource). Either dispatches an OPERATOR_WORK preparation wave on
 * the source operator or dispatches a standard PIPELINE_RUN streaming wave. */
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

	ExecOperatorType type() const { return type_; }

	virtual bool IsSource() const { return false; }
	virtual bool IsSink() const { return false; }
	virtual bool ParallelSource() const { return false; }
	virtual bool HasMultiWaveSource() const { return false; }
	virtual bool SupportsInPlace() const { return false; }
	virtual bool AcceptsEncodedVectors() const { return false; }
	virtual bool RequiresExclusivePipelineRun() const { return false; }
	virtual bool HasFinalExecute() const { return false; }
	/* Stateful operators downstream of LIMIT must finish draining current
	 * state before the MetaPipeline marks sink_saturated. */
	virtual bool BlocksUpstreamEarlySaturation() const { return HasFinalExecute(); }
	virtual bool EmitsEarlySaturationOnFinish() const { return false; }
	virtual bool CanShortCircuitBeforeSource() const { return false; }

	virtual void InitializeSharedSourceState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedOperatorState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedSinkState(ExecCtx &ctx) { (void) ctx; }

	/* Generic operator-owned work batch planner (MUST NOT perform heavy I/O,
	 * tuple copying, repartitioning, or hash construction). */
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

	virtual bool IsSinkSaturated(ExecCtx &ctx) const {
		(void) ctx;
		return false;
	}
	virtual void ReleaseAfterConsumerRun(ExecCtx &ctx) { (void) ctx; }
	virtual void ReleaseAtQueryEnd(ExecCtx &ctx) { (void) ctx; }
	virtual void BindLeaderOutputSession(class LeaderOutputSession *session) {
		(void) session;
	}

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
	/* Step 2: Optional cross-operator fused [Filter?] -> [Projection?] -> Sink fast path. */
	virtual bool TrySinkFusedFilterProjection(ExecCtx &ctx,
											  PipelineChunk &in,
											  OperatorSinkInput &input,
											  struct ExprEvalScratchState *filter_scratch,
											  struct ExprEvalScratchState *proj_scratch,
											  uint64_t *out_matched_rows) {
		(void) ctx; (void) in; (void) input;
		(void) filter_scratch; (void) proj_scratch; (void) out_matched_rows;
		return false;
	}
	virtual SinkCombineResultType Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) {
		(void) ctx; (void) input;
		return SinkCombineResultType::FINISHED;
	}
	/* Complete the RUN's process-private sink writers before publishing task
	 * completion. Later COMBINE tasks must depend only on shared payloads. */
	virtual SinkCombineResultType FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) {
		(void) ctx; (void) input;
		return SinkCombineResultType::FINISHED;
	}
	virtual SinkFinalizeType Finalize(ExecCtx &ctx, GlobalSinkState &gstate) {
		(void) ctx; (void) gstate;
		return SinkFinalizeType::READY;
	}
	virtual SinkFinalizeType FinalizePartition(ExecCtx &ctx, GlobalSinkState &gstate, uint32_t partition_id) {
		(void) ctx; (void) gstate; (void) partition_id;
		elog(ERROR, "pg_yaap: partitioned FINALIZE task is not supported by sink operator");
		return SinkFinalizeType::BLOCKED;
	}
	/* Operators own their stage partitioning and memory-concurrency policy.
	 * The scheduler expands this plan into freely claimable shared tasks. */
	virtual SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const {
		(void) ctx;
		return {run_tasks, run_tasks, false};
	}
	virtual SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const {
		(void) ctx; (void) run_tasks;
		return {1, 1, false};
	}

	virtual bool CombineIsTrivial() const { return false; }

	/* Worker count hint for the scheduler. Single-threaded ops return 1. */
	virtual int MaxThreads(ExecCtx &ctx) const {
		(void) ctx;
		return 0;
	}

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
	ExecOperatorType                                  type_;

private:
	uint32_t                                              operator_id_ = UINT32_MAX;
	uint32_t                                              stage_id_ = UINT32_MAX;
	struct SharedChannelState                            *shared_channel_ = nullptr;
	struct SharedChannelState                            *secondary_channel_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
