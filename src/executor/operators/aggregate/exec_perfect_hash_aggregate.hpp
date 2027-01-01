#pragma once

#include "common/exec_host_runtime.hpp"

#include "operators/aggregate/exec_hash_aggregate.hpp"

namespace pg_yaap {
namespace pipeline {

class PerfectHashAggGlobalSinkState final : public GlobalSinkState {
public:
	YaapShmemArea                    *dsa = nullptr;
	YaapShmemPtr                  layout_dp = kInvalidShmemPtr;
	const TupleDataLayout       *layout = nullptr;
	YaapShmemPtr                  shared_payload_dp = kInvalidShmemPtr;
	PerfectHashAggSharedPayload *payload = nullptr;
	TupleDataCollection         *global_tdc = nullptr;
	uint32_t                    *global_index = nullptr;
	uint32_t                     max_groups = 256;
	uint32_t                     local_state_slot_count = 0;
	bool                         finalized = false;
};

class PerfectHashAggGlobalSourceState final : public GlobalSourceState {
public:
	const TupleDataLayout       *layout = nullptr;
	PerfectHashAggSharedPayload *payload = nullptr;
	TupleDataCollection         *global_tdc = nullptr;
	uint32_t                     source_cursor = 0;
	bool                         finalized = false;
};

class PerfectHashAggLocalSinkState final : public LocalSinkState {
public:
	explicit PerfectHashAggLocalSinkState(YaapMemoryContext mcxt)
		: perfect_row_indices(PgMemoryContextAllocator<uint32_t>(mcxt))
	{
	}

	YaapShmemPtr              local_tdc_dp = kInvalidShmemPtr;
	uint64_t                 local_charged_bytes = 0;
	TupleDataCollection     *local_tdc = nullptr;
	const TupleDataLayout   *layout = nullptr;
	YaapShmemPtr              layout_dp = kInvalidShmemPtr;
	uint32_t                 max_groups = 256;
	uint32_t                 perfect_capacity = 0;
	PgVector<uint32_t>       perfect_row_indices;
};

class PerfectHashAggLocalSourceState final : public LocalSourceState {
public:
	bool initialized = false;
};

class PerfectHashAggOperatorState final : public OperatorState {
public:
	bool initialized = false;
	bool current_input_drained = false;
};

class ExecPerfectHashAggregate final : public ExecOperator {
public:
	ExecPerfectHashAggregate(const TupleDataLayout *layout,
	                            YaapShmemPtr layout_dp,
	                            YaapShmemPtr shared_payload_dp,
	                            uint32_t max_groups = 256,
	                            uint32_t perfect_hash_capacity = 0)
		: ExecOperator(ExecOperatorType::PERFECT_HASH_AGGREGATE)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, shared_payload_dp_(shared_payload_dp)
		, max_groups_(max_groups)
		, perfect_hash_capacity_(perfect_hash_capacity)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return false; }
	bool IsSink() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }

	SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	std::unique_ptr<OperatorState>     GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType                 Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;

	const TupleDataLayout             *layout() const { return layout_; }
	YaapShmemPtr                        layout_dp() const { return layout_dp_; }
	YaapShmemPtr                        shared_payload_dp() const { return shared_payload_dp_; }
	uint32_t                           max_groups() const { return max_groups_; }
	uint32_t                           perfect_hash_capacity() const { return perfect_hash_capacity_; }

private:
	YaapShmemPtr ResolveSharedPayloadDp() const {
		return ShmemPtrIsValid(shared_payload_dp_)
			? shared_payload_dp_
			: LoadSharedPayloadFromDescriptor(this);
	}

	const TupleDataLayout *layout_ = nullptr;
	YaapShmemPtr            layout_dp_;
	YaapShmemPtr            shared_payload_dp_;
	uint32_t               max_groups_;
	uint32_t               perfect_hash_capacity_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
