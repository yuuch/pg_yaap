#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class CrossProductGlobalSinkState final : public GlobalSinkState {
public:
	dsa_area                  *dsa = nullptr;
	dsa_pointer                right_layout_dp = InvalidDsaPointer;
	dsa_pointer                shared_payload_dp = InvalidDsaPointer;
	const TupleDataLayout     *right_layout = nullptr;
	CrossProductSharedPayload *payload = nullptr;
	TupleDataCollection       *build_rows = nullptr;
};

class CrossProductLocalSinkState final : public LocalSinkState {
public:
	dsa_pointer            build_layout_dp = InvalidDsaPointer;
	dsa_pointer            build_rows_dp = InvalidDsaPointer;
	const TupleDataLayout *build_layout = nullptr;
	TupleDataCollection   *build_rows = nullptr;
	uint64_t               build_input_rows = 0;
};

class ExecCrossProduct final : public ExecOperator {
public:
	ExecCrossProduct(const TupleDataLayout *right_payload_layout,
	                     dsa_pointer right_payload_layout_dp,
	                     const HashJoinOutputColumnDesc *output_columns,
	                     uint16_t output_column_count,
	                     dsa_pointer shared_payload_dp,
	                     uint32_t max_rows = 1024)
		: ExecOperator(ExecOperatorType::CROSS_PRODUCT)
		, right_payload_layout_(right_payload_layout)
		, right_payload_layout_dp_(right_payload_layout_dp)
		, output_columns_(output_columns)
		, output_column_count_(output_column_count)
		, shared_payload_dp_(shared_payload_dp)
		, max_rows_(max_rows)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return true; }
	bool BlocksUpstreamEarlySaturation() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;
	SinkCombineResultType FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;

	void                             InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState> GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                  SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType           Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	void ReleaseAfterConsumerRun(ExecCtx &ctx) override { ReleaseBuildPayloadAfterConsumerRun(ctx); }
	void ReleaseAtQueryEnd(ExecCtx &ctx) override { ReleaseBuildPayloadAtQueryEnd(ctx); }
	void ReleaseBuildPayloadAfterConsumerRun(ExecCtx &ctx);
	void ReleaseBuildPayloadAtQueryEnd(ExecCtx &ctx);
	void ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end);

	const TupleDataLayout          *right_payload_layout() const { return right_payload_layout_; }
	dsa_pointer                     right_payload_layout_dp() const { return right_payload_layout_dp_; }
	const HashJoinOutputColumnDesc *output_columns() const { return output_columns_; }
	uint16_t                        output_column_count() const { return output_column_count_; }
	dsa_pointer                     shared_payload_dp() const;
	uint32_t                        max_rows() const { return max_rows_; }

private:
	const TupleDataLayout          *right_payload_layout_ = nullptr;
	dsa_pointer                     right_payload_layout_dp_;
	const HashJoinOutputColumnDesc *output_columns_ = nullptr;
	uint16_t                        output_column_count_;
	dsa_pointer                     shared_payload_dp_;
	uint32_t                        max_rows_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
