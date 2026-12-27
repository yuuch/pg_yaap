#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <span>

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct CrossProductLocalBuildRegistryEntry {
	dsa_pointer build_rows_dp;
	uint64_t    charged_bytes;
	uint32_t    row_count;
	uint32_t    _pad;
};

struct CrossProductSharedPayload {
	LWLock           mutex;
	uint32_t         local_state_slot_count;
	bool             finalized;
	uint8_t          _pad0[3];
	pg_atomic_uint32 release_state;
	uint32_t         combined_row_count;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_rows_dp;
	uint64_t         build_rows_charged_bytes;
	dsa_pointer      segment_arena_dp;
	dsa_pointer      segment_first_desc_dp;
	dsa_pointer      segment_desc_dp;
	uint32_t         segment_id;
	uint32_t         segment_generation;
	uint32_t         segment_row_count;
	bool             segment_backed;
	uint8_t          _segment_pad[3];
};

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
	uint64_t               charged_bytes = 0;
	const TupleDataLayout *build_layout = nullptr;
	TupleDataCollection   *build_rows = nullptr;
	uint64_t               build_input_rows = 0;
};

class ExecCrossProduct final : public ExecOperator {
public:
	ExecCrossProduct(const TupleDataLayout *right_payload_layout,
	                     dsa_pointer right_payload_layout_dp,
	                     std::span<const HashJoinOutputColumnDesc> output_columns,
	                     dsa_pointer shared_payload_dp,
	                     uint32_t max_rows = 1024)
		: ExecOperator(ExecOperatorType::CROSS_PRODUCT)
		, right_payload_layout_(right_payload_layout)
		, right_payload_layout_dp_(right_payload_layout_dp)
		, output_columns_(output_columns.data())
		, output_column_count_(static_cast<uint16_t>(output_columns.size()))
		, shared_payload_dp_(shared_payload_dp)
		, max_rows_(max_rows)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return true; }
	bool BlocksUpstreamEarlySaturation() const override { return true; }
	bool IsZeroOutputShortCircuited(ExecCtx &ctx) const override;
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
