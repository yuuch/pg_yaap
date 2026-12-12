#pragma once

#include "operators/join/exec_hash_join.hpp"

namespace pg_yaap {
namespace pipeline {

/* Tail quotas bound writable partition buffers independently of unrelated
 * operators. Global pressure only forces a partial flush near the hard limit. */
constexpr bool HashJoinProbeShouldSpillTail(uint32_t active, uint32_t limit,
                                           uint64_t resident, uint64_t hard_limit,
                                           uint64_t allocation_headroom) {
	return active > 0 && (active >= limit || allocation_headroom >= hard_limit ||
		resident > hard_limit - allocation_headroom);
}

/* Role 1 (Build Prep) helpers invoked by ExecHashJoin's explicit compiled
 * OPERATOR_WORK event after Build SINK_FINALIZE completes. */
OperatorWorkBatchPlan PlanHashJoinBuildPrepWork(ExecCtx &ctx,
                                                ExecHashJoin &join,
                                                uint32_t max_workers);
void ExecuteHashJoinBuildPrepWorkTask(ExecCtx &ctx,
                                      ExecHashJoin &join,
                                      uint8_t op_work_kind,
                                      uint16_t generation,
                                      uint32_t task_index,
                                      uint32_t partition_id);
void ReleaseHashJoinProbePayloadAtQueryEnd(ExecCtx &ctx, ExecHashJoin &join);

/* Role 2 (Pure Streaming Probe Mid-Operator):
 * Probes the initial resident batch during streaming execution, appends
 * non-resident probe rows to local segmented partition writers, and seals/
 * publishes deferred probe segment chains in FinalExecute. */
class ExecHashJoinProbe final : public ExecOperator {
public:
	explicit ExecHashJoinProbe(std::unique_ptr<ExecHashJoin> join)
		: ExecOperator(ExecOperatorType::HASH_JOIN_PROBE)
		, owned_join_(std::move(join))
		, join_(owned_join_.get()) {}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool AcceptsEncodedVectors() const override { return true; }
	bool HasFinalExecute() const override { return true; }
	bool BlocksUpstreamEarlySaturation() const override { return true; }
	int MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out,
	                           OperatorState &state) override;
	OperatorResultType FinalExecute(ExecCtx &ctx, PipelineChunk &out,
	                                OperatorState &state) override;

	/* ExecHashJoinSource owns post-probe batch & build payload retirement. */
	void ReleaseAfterConsumerRun(ExecCtx &ctx) override { (void) ctx; }
	void ReleaseAtQueryEnd(ExecCtx &ctx) override;

	struct SharedChannelState *payload_channel() const noexcept override {
		return secondary_channel();
	}

	ExecHashJoin &join() const { return *join_; }

private:
	std::unique_ptr<ExecHashJoin> owned_join_;
	ExecHashJoin *join_;
};

/* Step 4B: Pairwise Multi-Table Resident Hash Join Probe Chain Fusion.
 * Probes join0 -> join1 without intermediate full DataChunk materialization,
 * gathering surviving LEFT + RIGHT_0 + RIGHT_1 columns once into out1. */
bool TryExecuteFusedJoinProbePair(ExecCtx &ctx,
                                  ExecHashJoinProbe &probe0,
                                  OperatorState &op_state0,
                                  ExecHashJoinProbe &probe1,
                                  OperatorState &op_state1,
                                  PipelineChunk &in,
                                  PipelineChunk &mid_scratch,
                                  PipelineChunk &out1,
                                  uint64_t *out_op0_rows,
                                  bool *out_drained,
                                  OperatorResultType *out_result);

/* Role 3 (Genuine Child Source Pipeline Operator):
 * Compiler-generated child source pipeline in the same MetaPipeline as the
 * probe pipeline(s). Drives unmatched initial-batch scans and external/deferred
 * partition batches (including worker-task recursive repartitioning, segment
 * pinning, hash building, deferred probing, and unmatched build-side scans)
 * through downstream operators and into the shared MetaPipeline Sink. */
class ExecHashJoinSource final : public ExecOperator {
public:
	explicit ExecHashJoinSource(std::unique_ptr<ExecHashJoin> join)
		: ExecOperator(ExecOperatorType::HASH_JOIN_SOURCE)
		, owned_join_(std::move(join))
		, join_(owned_join_.get()) {}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return false; }
	bool ParallelSource() const override { return true; }
	bool HasMultiWaveSource() const override { return true; }
	int MaxThreads(ExecCtx &ctx) const override;

	SourceWavePlan PlanNextSourceWave(ExecCtx &ctx,
	                                  uint32_t max_prep_workers,
	                                  uint32_t max_emit_workers,
	                                  bool sink_saturated) override;
	void ExecuteOperatorWorkTask(ExecCtx &ctx,
	                             uint8_t op_work_kind,
	                             uint16_t generation,
	                             uint32_t task_index,
	                             uint32_t partition_id) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &state) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	void ReleaseAfterConsumerRun(ExecCtx &ctx) override;
	void ReleaseAtQueryEnd(ExecCtx &ctx) override;

	struct SharedChannelState *payload_channel() const noexcept override {
		return secondary_channel();
	}

	ExecHashJoin &join() const { return *join_; }

private:
	std::unique_ptr<ExecHashJoin> owned_join_;
	ExecHashJoin *join_;
};

} // namespace pipeline
} // namespace pg_yaap
