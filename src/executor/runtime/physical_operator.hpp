#pragma once

/*
 * runtime/physical_operator.hpp
 *
 * Unified PhysicalOperator base class fusing Source / Operator / Sink roles
 * via IsSource() / IsSink() flags.
 */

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

enum class PhysicalOperatorType : uint8_t {
	SEQ_SCAN,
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
	WINDOW,
};

class MetaPipeline;
struct Pipeline;

struct OperatorSubStagePlan {
	RunSubKind sub_kind = RunSubKind::STREAM_SOURCE;
	uint32_t   task_count = 0;
};

class PhysicalOperator : public PgMemoryContextObject {
public:
	explicit PhysicalOperator(PhysicalOperatorType type) : type_(type) {}
	virtual ~PhysicalOperator() = default;

	PhysicalOperatorType type() const { return type_; }
	const PgVector<std::unique_ptr<PhysicalOperator>> &children() const { return children_; }
	std::unique_ptr<PhysicalOperator> TakeChild(size_t idx) { return std::move(children_[idx]); }

	void AddChild(std::unique_ptr<PhysicalOperator> child) { children_.push_back(std::move(child)); }

	virtual bool IsSource() const { return false; }
	virtual bool IsSink() const { return false; }
	virtual bool ParallelSource() const { return false; }
	virtual bool SupportsInPlace() const { return false; }
	virtual bool AcceptsEncodedVectors() const { return false; }
	virtual bool RequiresExclusivePipelineRun() const { return false; }
	virtual bool RequiresStableOperatorOutput() const { return false; }
	virtual bool HasFinalExecute() const { return false; }

	/* Pipeline-breakers split MetaPipeline construction. HashAggregate / Order = true. */
	virtual bool IsPipelineBreaker() const { return IsSink(); }

	virtual void InitializeSharedSourceState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedOperatorState(ExecCtx &ctx) { (void) ctx; }
	virtual void InitializeSharedSinkState(ExecCtx &ctx) { (void) ctx; }

	virtual void ActivateOperatorRun(ExecCtx &ctx, uint32_t run_tasks) {
		(void) ctx;
		(void) run_tasks;
	}
	virtual OperatorSubStagePlan NextPreStreamSubStage(ExecCtx &ctx, uint32_t max_workers) {
		(void) ctx;
		(void) max_workers;
		return {RunSubKind::STREAM_SOURCE, 0};
	}
	virtual OperatorSubStagePlan NextPostStreamSubStage(ExecCtx &ctx,
	                                                    uint32_t max_prep_workers,
	                                                    uint32_t max_emit_workers) {
		(void) ctx;
		(void) max_prep_workers;
		(void) max_emit_workers;
		return {RunSubKind::STREAM_SOURCE, 0};
	}
	virtual void ExecutePrepareTask(ExecCtx &ctx, uint32_t task_index) {
		(void) ctx;
		(void) task_index;
	}
	virtual std::unique_ptr<LocalSourceState> GetDrainState(ExecCtx &ctx) {
		(void) ctx;
		return nullptr;
	}
	virtual SourceResultType DrainOutput(ExecCtx &ctx, PipelineChunk &out, LocalSourceState &state) {
		(void) ctx;
		(void) out;
		(void) state;
		return SourceResultType::FINISHED;
	}
	virtual void AbandonPostStreamDrain(ExecCtx &ctx) { (void) ctx; }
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

	/*
	 * BuildPipelines — DuckDB-faithful default implementation that slices the
	 * PhysicalOperator tree into Pipelines at IsSink() boundaries.
	 *
	 * Behaviour (mirrors duckdb/src/parallel/physical_operator.cpp lines
	 * 285-325 of `BuildPipelines`):
	 *
	 *   - I am a Sink (pipeline-breaker): close the current pipeline using me
	 *     as its sink, open a NEW child pipeline whose source is also me
	 *     (dual-role), and recurse into my single child as the producer of
	 *     that new pipeline's sink.
	 *   - I am a pure Source (no children): set me as the source of the
	 *     current pipeline; recursion stops.
	 *   - I am a streaming Operator (single child, neither Sink nor Source):
	 *     append me to the current pipeline's ops and recurse into my child.
	 *
	 * Concrete operators override this when they need custom dependency
	 * wiring beyond the standard child-walk (e.g. joins, aggregates, CTEs).
	 *
	 * Defined out-of-line in physical_operator.cpp because the body needs the
	 * full MetaPipeline definition.
	 */
	virtual void BuildPipelines(Pipeline &current, MetaPipeline &meta);

	struct SharedChannelState *shared_channel() const noexcept { return shared_channel_; }
	struct SharedChannelState *secondary_channel() const noexcept { return secondary_channel_; }
	void BindSharedChannels(struct SharedChannelState *primary,
	                        struct SharedChannelState *secondary = nullptr) noexcept {
		shared_channel_ = primary;
		secondary_channel_ = secondary;
	}

protected:
	PhysicalOperatorType                                  type_;

private:
	PgVector<std::unique_ptr<PhysicalOperator>>           children_;
	struct SharedChannelState                            *shared_channel_ = nullptr;
	struct SharedChannelState                            *secondary_channel_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
