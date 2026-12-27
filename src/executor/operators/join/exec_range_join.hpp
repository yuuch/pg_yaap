#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <span>
#include <utility>

#include "expression/expr_executor.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"

namespace pg_yaap {
namespace pipeline {

struct RangeJoinLocalBuildRegistryEntry {
	dsa_pointer build_rows_dp;
	uint64_t    charged_bytes;
	uint32_t    row_count;
	uint32_t    _pad0;
};

struct RangeJoinSharedPayload {
	LWLock           mutex;
	uint64_t         global_tdc_charged_bytes;
	uint64_t         finalize_charged_bytes;
	uint32_t         local_state_slot_count;
	bool             finalized;
	uint8_t          mode; /* 1 = PMJ, 2 = IEJoin */
	uint8_t          _pad0[2];
	pg_atomic_uint32 release_state;
	uint32_t         combined_row_count;
	dsa_pointer      local_build_registry_dp;
	dsa_pointer      build_rows_dp;
	dsa_pointer      sorted_l1_dp;
	dsa_pointer      sorted_l2_dp;
	dsa_pointer      perm_p_dp;
	dsa_pointer      prefix_l1_dp;
	dsa_pointer      prefix_l2_dp;
};

class RangeJoinGlobalSinkState final : public GlobalSinkState {
public:
	dsa_area               *dsa = nullptr;
	dsa_pointer             right_layout_dp = InvalidDsaPointer;
	dsa_pointer             shared_payload_dp = InvalidDsaPointer;
	const TupleDataLayout  *right_layout = nullptr;
	RangeJoinSharedPayload *payload = nullptr;
	TupleDataCollection    *build_rows = nullptr;
};

class RangeJoinLocalSinkState final : public LocalSinkState {
public:
	dsa_pointer            build_layout_dp = InvalidDsaPointer;
	dsa_pointer            build_rows_dp = InvalidDsaPointer;
	const TupleDataLayout *build_layout = nullptr;
	TupleDataCollection   *build_rows = nullptr;
	uint64_t               build_input_rows = 0;
	uint32_t               registry_slot = UINT32_MAX;
};

/*
 * Dedicated Inequality / Range Join operator supporting:
 *   - Piecewise Merge Join (PMJ) for 1 inequality predicate (<, <=, >, >=).
 *   - IEJoin (Dual Sorted Arrays L1/L2 + Permutation Array P + 2-level Bitset)
 *     for 2 inequality predicates / range-overlap joins.
 *
 * Reuses PrefixSort (PrefixSortTdcIndices + PrefixSortPlan 8B prefix words),
 * TupleDataCollection, and CopyRowsByResolvedMappingBatch.
 */
class ExecRangeJoin final : public ExecOperator {
public:
	ExecRangeJoin(const TupleDataLayout *right_payload_layout,
	              dsa_pointer right_payload_layout_dp,
	              std::span<const HashJoinOutputColumnDesc> output_columns,
	              std::span<const HashJoinFilterInputDesc> filter_inputs,
	              yaap::core::ExprProgram filter_program,
	              std::span<const RangeJoinPredDesc> preds,
	              dsa_pointer shared_payload_dp,
	              uint32_t max_rows = 1024)
		: ExecOperator(ExecOperatorType::RANGE_JOIN)
		, right_payload_layout_(right_payload_layout)
		, right_payload_layout_dp_(right_payload_layout_dp)
		, output_columns_(output_columns.data())
		, output_column_count_(static_cast<uint16_t>(output_columns.size()))
		, filter_inputs_(filter_inputs.data())
		, n_filter_inputs_(static_cast<uint16_t>(filter_inputs.size()))
		, filter_program_(std::move(filter_program))
		, n_preds_(static_cast<uint8_t>(preds.size() > 2 ? 2 : preds.size()))
		, shared_payload_dp_(shared_payload_dp)
		, max_rows_(max_rows)
	{
		for (uint8_t i = 0; i < n_preds_; ++i)
			preds_[i] = preds[i];
	}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return true; }
	bool BlocksUpstreamEarlySaturation() const override { return true; }
	bool IsZeroOutputShortCircuited(ExecCtx &ctx) const override;
	int  MaxThreads(ExecCtx &ctx) const override;

	SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;
	SinkCombineResultType FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;

	void                             InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>  GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                   SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType            Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                 Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType             Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;

	void ReleaseAfterConsumerRun(ExecCtx &ctx) override { ReleaseBuildPayloadImpl(ctx, false); }
	void ReleaseAtQueryEnd(ExecCtx &ctx) override { ReleaseBuildPayloadImpl(ctx, true); }
	void ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end);

	const TupleDataLayout          *right_payload_layout() const { return right_payload_layout_; }
	const HashJoinOutputColumnDesc *output_columns() const { return output_columns_; }
	uint16_t                        output_column_count() const { return output_column_count_; }
	const HashJoinFilterInputDesc  *filter_inputs() const { return filter_inputs_; }
	uint16_t                        n_filter_inputs() const { return n_filter_inputs_; }
	const yaap::core::ExprProgram  &filter_program() const { return filter_program_; }
	uint8_t                         n_preds() const { return n_preds_; }
	const RangeJoinPredDesc        &pred(uint8_t i) const { return preds_[i]; }
	dsa_pointer                     shared_payload_dp() const;

private:
	const TupleDataLayout          *right_payload_layout_ = nullptr;
	dsa_pointer                     right_payload_layout_dp_;
	const HashJoinOutputColumnDesc *output_columns_ = nullptr;
	uint16_t                        output_column_count_ = 0;
	const HashJoinFilterInputDesc  *filter_inputs_ = nullptr;
	uint16_t                        n_filter_inputs_ = 0;
	yaap::core::ExprProgram         filter_program_;
	RangeJoinPredDesc               preds_[2]{};
	uint8_t                         n_preds_ = 0;
	dsa_pointer                     shared_payload_dp_;
	uint32_t                        max_rows_ = 1024;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
