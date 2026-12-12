#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;
struct HashJoinFastProbeState;
struct HashJoinProbeCursorState;
struct HashJoinRawMatchSink;

class HashJoinGlobalSinkState final : public GlobalSinkState {
public:
	dsa_area              *dsa = nullptr;
	dsa_pointer            shared_payload_dp = InvalidDsaPointer;
	dsa_pointer            probe_key_layout_dp = InvalidDsaPointer;
	dsa_pointer            build_key_layout_dp = InvalidDsaPointer;
	dsa_pointer            build_layout_dp = InvalidDsaPointer;
	HashJoinSharedPayload *payload = nullptr;
	const TupleDataLayout *probe_key_layout = nullptr;
	const TupleDataLayout *build_key_layout = nullptr;
	const TupleDataLayout *build_layout = nullptr;
	const HashJoinOutputColumnDesc *output_columns = nullptr;
	uint16_t               output_column_count = 0;
	TupleDataCollection   *build_keys = nullptr;
	TupleDataCollection   *build_rows = nullptr;
	uint32_t               local_state_slot_count = 0;
	bool                   finalized = false;
	uint8_t                n_runtime_filters = 0;
	dsa_pointer            runtime_filter_dps[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
	uint8_t                runtime_filter_key_idx[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
	HashJoinRuntimeFilter *runtime_filters[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
};

class HashJoinLocalSinkState final : public LocalSinkState {
public:
	struct LocalRuntimeFilterState {
		int64_t  min_val = INT64_MAX;
		int64_t  max_val = INT64_MIN;
		uint64_t rows = 0;
		bool     published = false;
	};
	dsa_pointer            build_keys_dp = InvalidDsaPointer;
	dsa_pointer            build_rows_dp = InvalidDsaPointer;
	const TupleDataLayout *build_key_layout = nullptr;
	const TupleDataLayout *build_layout = nullptr;
	TupleDataCollection   *build_keys = nullptr;
	TupleDataCollection   *build_rows = nullptr;
	buffer::YaapSegmentedTdc key_segmented;
	buffer::YaapSegmentedTdc row_segmented;
	PgVector<buffer::YaapSegmentedTdc> partition_key_segmented;
	PgVector<buffer::YaapSegmentedTdc> partition_row_segmented;
	dsa_pointer partition_state_dp = InvalidDsaPointer;
	dsa_pointer key_refs_dp = InvalidDsaPointer;
	dsa_pointer row_refs_dp = InvalidDsaPointer;
	bool segmented_writer_initialized = false;
	uint32_t spill_scan_ticks = 0;
	uint64_t build_input_rows = 0;
	std::unique_ptr<buffer::YaapSpillStore> spill_store;
	LocalRuntimeFilterState rf_states[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
	int64_t local_key_min = INT64_MAX;
	int64_t local_key_max = INT64_MIN;
	uint64_t local_non_null_key_rows = 0;
	bool key_range_published = false;
};

class ExecHashJoin final : public ExecOperator {
public:
	ExecHashJoin(const TupleDataLayout *left_key_layout,
	                 dsa_pointer left_key_layout_dp,
	                 const TupleDataLayout *right_key_layout,
	                 dsa_pointer right_key_layout_dp,
	                 const TupleDataLayout *left_payload_layout,
	                 const TupleDataLayout *right_payload_layout,
	                 dsa_pointer right_payload_layout_dp,
	                 const HashJoinOutputColumnDesc *output_columns,
	                 uint16_t output_column_count,
	                 const HashJoinFilterInputDesc *filter_inputs,
	                 uint16_t n_filter_inputs,
	                 yaap::core::ExprProgram filter_program,
	                 HashJoinMatchMode join_mode,
	                 dsa_pointer shared_payload_dp,
	                 uint16_t n_left_keys,
	                 uint16_t n_right_keys,
	                 uint32_t max_rows = 1024)
		: ExecOperator(ExecOperatorType::HASH_JOIN)
		, left_key_layout_(left_key_layout)
		, left_key_layout_dp_(left_key_layout_dp)
		, right_key_layout_(right_key_layout)
		, right_key_layout_dp_(right_key_layout_dp)
		, left_payload_layout_(left_payload_layout)
		, right_payload_layout_(right_payload_layout)
		, right_payload_layout_dp_(right_payload_layout_dp)
		, output_columns_(output_columns)
		, output_column_count_(output_column_count)
		, filter_inputs_(filter_inputs)
		, n_filter_inputs_(n_filter_inputs)
		, filter_program_(std::move(filter_program))
		, join_mode_(join_mode)
		, shared_payload_dp_(shared_payload_dp)
		, n_left_keys_(n_left_keys)
		, n_right_keys_(n_right_keys)
		, max_rows_(max_rows)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }
	bool BlocksUpstreamEarlySaturation() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;
	SinkCombineResultType FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;

	void                             InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState> GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                  SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType           Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkFinalizeType                FinalizePartition(ExecCtx &ctx,
										 GlobalSinkState &gstate,
										 uint32_t partition_id) override;

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	void SetProbeBatch(OperatorState &state, dsa_pointer batch_dp);
	void BuildBatchPartition(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t partition_id);
	bool IsBatchBuildRowMatched(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t row_idx) const;
	void EmitBuildResultRow(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t row_idx,
						OperatorState &state, PipelineChunk &out);
	void DrainBuildResultRows(ExecCtx &ctx, dsa_pointer batch_dp, uint32_t &cursor,
						  uint32_t end, OperatorState &state, PipelineChunk &out);
	OperatorWorkBatchPlan PlanNextOperatorWork(ExecCtx &ctx, uint32_t max_workers) override;
	void ExecuteOperatorWorkTask(ExecCtx &ctx,
	                             uint8_t op_work_kind,
	                             uint16_t generation,
	                             uint32_t task_index,
	                             uint32_t partition_id) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	const HashJoinFastProbeState *PrepareBatchFastProbe(ExecCtx &ctx,
	                                                    OperatorState &state,
	                                                    HashJoinProbeCursorState **out_cursor);
	bool ProbeBatchRaw(ExecCtx &ctx,
	                   PipelineChunk &in,
	                   OperatorState &state,
	                   HashJoinRawMatchSink &raw_sink,
	                   uint32_t &matched_rows);
	void ReleaseAfterConsumerRun(ExecCtx &ctx) override { ReleaseBuildPayloadAfterConsumerRun(ctx); }
	void ReleaseAtQueryEnd(ExecCtx &ctx) override;
	void ReleaseBuildPayloadAfterConsumerRun(ExecCtx &ctx);
	void ReleaseBuildPayloadAtQueryEnd(ExecCtx &ctx);
	void ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end);
	bool EvictUnusedBuildSegment(ExecCtx &ctx, const buffer::YaapSegmentHandle &exclude);
	void ReleaseBuildPartitionAfterProbe(ExecCtx &ctx, uint32_t partition_id);

	const TupleDataLayout *left_key_layout() const { return left_key_layout_; }
	dsa_pointer left_key_layout_dp() const { return left_key_layout_dp_; }
	const TupleDataLayout *right_key_layout() const { return right_key_layout_; }
	dsa_pointer right_key_layout_dp() const { return right_key_layout_dp_; }
	const TupleDataLayout *left_payload_layout() const { return left_payload_layout_; }
	const TupleDataLayout *right_payload_layout() const { return right_payload_layout_; }
	dsa_pointer right_payload_layout_dp() const { return right_payload_layout_dp_; }
	const HashJoinOutputColumnDesc *output_columns() const { return output_columns_; }
	uint16_t output_column_count() const { return output_column_count_; }
	const HashJoinFilterInputDesc *filter_inputs() const { return filter_inputs_; }
	uint16_t n_filter_inputs() const { return n_filter_inputs_; }
	const yaap::core::ExprProgram &filter_program() const { return filter_program_; }
	HashJoinMatchMode join_mode() const { return join_mode_; }
	bool null_keys_match() const { return null_keys_match_; }
	void set_null_keys_match(bool v) { null_keys_match_ = v; }
	bool null_aware_mark() const { return null_aware_mark_; }
	void set_null_aware_mark(bool v) { null_aware_mark_ = v; }
	bool has_partition_probe() const { return has_partition_probe_; }
	void set_has_partition_probe(bool v) { has_partition_probe_ = v; }
	dsa_pointer shared_payload_dp() const;
	uint8_t n_runtime_filters() const { return n_runtime_filters_; }
	dsa_pointer runtime_filter_dp(uint8_t idx) const {
		return idx < n_runtime_filters_ ? runtime_filter_dps_[idx] : InvalidDsaPointer;
	}
	uint8_t runtime_filter_key_idx(uint8_t idx) const {
		return idx < n_runtime_filters_ ? runtime_filter_key_idx_[idx] : 0;
	}
	bool AddRuntimeFilter(dsa_pointer dp, uint8_t key_idx) {
		if (n_runtime_filters_ >= MAX_HASH_JOIN_RUNTIME_FILTERS || !DsaPointerIsValid(dp))
			return false;
		runtime_filter_dps_[n_runtime_filters_] = dp;
		runtime_filter_key_idx_[n_runtime_filters_] = key_idx;
		++n_runtime_filters_;
		return true;
	}
	uint16_t n_left_keys() const { return n_left_keys_; }
	uint16_t n_right_keys() const { return n_right_keys_; }
	uint32_t max_rows() const { return max_rows_; }

private:
	const TupleDataLayout          *left_key_layout_ = nullptr;
	dsa_pointer                     left_key_layout_dp_;
	const TupleDataLayout          *right_key_layout_ = nullptr;
	dsa_pointer                     right_key_layout_dp_;
	const TupleDataLayout          *left_payload_layout_ = nullptr;
	const TupleDataLayout          *right_payload_layout_ = nullptr;
	dsa_pointer                     right_payload_layout_dp_;
	const HashJoinOutputColumnDesc *output_columns_ = nullptr;
	uint16_t                        output_column_count_;
	const HashJoinFilterInputDesc  *filter_inputs_ = nullptr;
	uint16_t                        n_filter_inputs_;
	yaap::core::ExprProgram         filter_program_;
	HashJoinMatchMode               join_mode_;
	bool                            null_keys_match_ = false;
	bool                            null_aware_mark_ = false;
	bool                            has_partition_probe_ = false;
	dsa_pointer                     shared_payload_dp_;
	uint8_t                         n_runtime_filters_ = 0;
	dsa_pointer                     runtime_filter_dps_[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
	uint8_t                         runtime_filter_key_idx_[MAX_HASH_JOIN_RUNTIME_FILTERS]{};
	uint16_t                        n_left_keys_;
	uint16_t                        n_right_keys_;
	uint32_t                        max_rows_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
