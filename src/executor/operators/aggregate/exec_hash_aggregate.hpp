#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include "jit/yaap_jit_abi.h"
#include "row_store/aggregate_hash_table.hpp"
#include "runtime/operator.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class HashAggGlobalSinkState final : public GlobalSinkState {
public:
	dsa_area              *dsa = nullptr;
	dsa_pointer            layout_dp = InvalidDsaPointer;
	const TupleDataLayout *layout = nullptr;
	dsa_pointer            shared_payload_dp = InvalidDsaPointer;
	HashAggSharedPayload  *payload = nullptr;
	HashAggPartition      *partitions = nullptr;
	HashAggPartition      *distinct_partitions = nullptr;
	const TupleDataLayout *distinct_layout = nullptr;
	dsa_pointer            distinct_layout_dp = InvalidDsaPointer;
	uint16_t                   distinct_agg_count = 0;
	PgVector<uint16_t>         distinct_agg_indices;
	PgVector<HashAggPartition *> distinct_partitions_list;
	PgVector<const TupleDataLayout *> distinct_layouts;
	PgVector<dsa_pointer>      distinct_layout_dps;
	uint32_t               partition_count = 0;
	uint32_t               max_groups = 256;
	bool                   finalized = false;
};

class HashAggGlobalSourceState final : public GlobalSourceState {
public:
	const TupleDataLayout *layout = nullptr;
	HashAggSharedPayload *payload = nullptr;
	HashAggPartition     *partitions = nullptr;
	uint32_t              partition_count = 0;
	bool                  finalized = false;
};

class HashAggLocalSinkState final : public LocalSinkState {
public:
	static constexpr uint32_t kL1PreAggCapacity = 512u;
	static constexpr uint32_t kL1PreAggMask = kL1PreAggCapacity - 1u;

	~HashAggLocalSinkState() override;

	inline void InvalidateL1PreAggTable() noexcept
	{
		if (!l1_preagg_table.empty())
			std::memset(l1_preagg_table.data(), 0,
						l1_preagg_table.size() * sizeof(YaapPreAggL1SlotABI));
	}

	/* Per-worker local sink state is partition-major; the runtime still owns a
	 * single LocalSinkState object, but HashAgg routes each row to one local
	 * radix partition before dedupe/update. */
	dsa_pointer          local_partitions_dp = InvalidDsaPointer;
	HashAggPartition    *local_partitions = nullptr;
	PgVector<buffer::YaapSegmentedTdc> segmented_writers;
	const TupleDataLayout *layout = nullptr;
	dsa_pointer          layout_dp = InvalidDsaPointer;
	uint32_t             partition_count = 0;
	uint32_t             partition_mask = 0;
	uint32_t             partition_shift = 64;
	uint32_t             max_groups = 256;
	uint32_t             initial_partition_rows = 0;
	bool                 has_distinct_count = false;
	bool                 saw_distinct_input = false;
	bool                 seen_empty_distinct_str = false;
	uint16_t             distinct_agg_idx = UINT16_MAX;
	uint16_t             distinct_agg_count = 0;
	PgVector<uint16_t>   distinct_agg_indices;
	dsa_pointer          distinct_layout_dp = InvalidDsaPointer;
	const TupleDataLayout *distinct_layout = nullptr;
	dsa_pointer          distinct_partitions_dp = InvalidDsaPointer;
	HashAggPartition    *distinct_partitions = nullptr;
	uint64_t             spill_seq = 0;
	uint64_t             local_probe_count = 0;
	uint64_t             local_insert_count = 0;
	bool                 local_aht_checked = false;
	bool                 local_aht_bypassed = false;
	dsa_pointer          bypass_slab_dp = InvalidDsaPointer;
	uint8_t             *bypass_slab_base = nullptr;
	uint32_t             bypass_slab_offset = 0;
	uint32_t             bypass_slab_capacity = 0;
	uint64_t             bypass_slab_bytes = 0;
	PgVector<YaapPreAggL1SlotABI> l1_preagg_table;
	const uint64_t      *active_miss_tag_hashes = nullptr;
	uint64_t             l1_preagg_observed_rows = 0;
	uint64_t             l1_preagg_hit_rows = 0;
	bool                 l1_preagg_bypassed = false;
	std::unique_ptr<struct FusedPreAggPlanCache> fused_preagg_cache;

};

class HashAggLocalSourceState final : public LocalSourceState {
public:
	~HashAggLocalSourceState() override {
		if (reload_mcxt != nullptr) {
			MemoryContextDelete(reload_mcxt);
			reload_mcxt = nullptr;
			reloaded_tdc = nullptr;
		}
	}

	bool initialized = false;
	uint32_t source_partition = UINT32_MAX;
	uint32_t source_cursor = 0;
	dsa_pointer source_segment_desc_dp = InvalidDsaPointer;
	MemoryContext reload_mcxt = nullptr;
	TupleDataCollection *reloaded_tdc = nullptr;
};

class HashAggOperatorState final : public OperatorState {
public:
	bool initialized = false;
	bool current_input_drained = false;
};

class ExecHashAggregate : public ExecOperator {
public:
	ExecHashAggregate(const TupleDataLayout *layout,
	                      dsa_pointer layout_dp,
	                      dsa_pointer shared_payload_dp,
	                      uint32_t max_groups = 256)
		: ExecOperator(ExecOperatorType::HASH_AGGREGATE)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, shared_payload_dp_(shared_payload_dp)
		, max_groups_(max_groups)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	bool IsSink() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	SinkTaskPlan GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const override;

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	bool                               TrySinkFusedFilterProjection(ExecCtx &ctx,
	                                                                PipelineChunk &in,
	                                                                OperatorSinkInput &input,
	                                                                struct ExprEvalScratchState *filter_scratch,
	                                                                struct ExprEvalScratchState *proj_scratch,
	                                                                uint64_t *out_matched_rows) override;
	SinkCombineResultType              Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	std::unique_ptr<OperatorState>     GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType                 Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	void                               ReleaseAfterConsumerRun(ExecCtx &ctx) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;

	const TupleDataLayout             *layout() const { return layout_; }
	dsa_pointer                        layout_dp() const { return layout_dp_; }
	dsa_pointer                        shared_payload_dp() const { return shared_payload_dp_; }
	uint32_t                           max_groups() const { return max_groups_; }

private:
	dsa_pointer ResolveSharedPayloadDp() const;
	void ReleaseHashAggSharedResources(ExecCtx &ctx);

	const TupleDataLayout *layout_ = nullptr;
	dsa_pointer            layout_dp_;
	dsa_pointer            shared_payload_dp_;
	uint32_t               max_groups_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
