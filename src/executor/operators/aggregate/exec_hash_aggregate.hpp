#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include <array>
#include <unordered_set>

#include "operators/aggregate/hash_aggregate_shared_state.hpp"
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
	explicit HashAggGlobalSinkState(MemoryContext mcxt)
		: distinct_agg_indices(PgMemoryContextAllocator<uint16_t>(mcxt)),
		  distinct_partitions_list(PgMemoryContextAllocator<HashAggPartition *>(mcxt)),
		  distinct_layouts(PgMemoryContextAllocator<const TupleDataLayout *>(mcxt)),
		  distinct_layout_dps(PgMemoryContextAllocator<dsa_pointer>(mcxt))
	{
	}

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
	explicit HashAggLocalSinkState(MemoryContext mcxt)
		: segmented_writers(PgMemoryContextAllocator<buffer::YaapSegmentedTdc>(mcxt)),
		  distinct_agg_indices(PgMemoryContextAllocator<uint16_t>(mcxt)),
		  topn_distinct_heap(PgMemoryContextAllocator<uint64_t>(mcxt)),
		  topn_seen_w0(PgMemoryContextAllocator<uint64_t>(mcxt)),
		  direct_code_to_slot(PgMemoryContextAllocator<uint8_t>(mcxt))
	{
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
	/* Worker-level adaptive pre-aggregation phase (summarizes per-partition
	 * HashAggPartition::local_mode; mixed FROZEN_AHT/BYPASS_AHT partitions
	 * report FROZEN / FROZEN_VERIFIED while individual partitions stay authoritative). */
	enum class HashAggLocalAdaptiveState : uint8_t {
		UNDECIDED       = 0,  /* not yet evaluated (still preaggregating) */
		PREAGGREGATE    = 1,  /* evaluated, staying in full merging local AHT */
		FROZEN          = 2,  /* >= 1 partition frozen, awaiting hit-rate check */
		FROZEN_VERIFIED = 3,  /* frozen working set hit rate verified >= 5% */
		BYPASS          = 4,  /* all partitions in pure bypass mode */
	};
	uint64_t                  local_probe_count = 0;
	uint64_t                  local_insert_count = 0;
	uint64_t                  frozen_probe_count = 0;
	uint64_t                  frozen_hit_count = 0;
	HashAggLocalAdaptiveState local_aht_state = HashAggLocalAdaptiveState::UNDECIDED;
	dsa_pointer          bypass_slab_dp = InvalidDsaPointer;
	uint8_t             *bypass_slab_base = nullptr;
	uint32_t             bypass_slab_offset = 0;
	uint32_t             bypass_slab_capacity = 0;
	uint64_t             bypass_slab_bytes = 0;
	PgVector<uint64_t>   topn_distinct_heap;
	PgUnorderedSet<uint64_t> topn_seen_w0;
	uint64_t             topn_cached_bound = UINT64_MAX;
	bool                 topn_can_record = true;
	bool                 topn_seen_w0_seeded = false;
	bool                 can_single_state_filtered_fast_path = false;

	struct DirectShortStrSlot {
		uint32_t part_idx = 0;
		uint32_t row_idx = 0;
	};
	static constexpr uint32_t kDirectShortStrRadix = 258u; /* 0..255 1-byte, 256 empty, 257 NULL */
	static constexpr uint8_t  kDirectShortStrMaxSlots = 64u;
	static constexpr uint8_t  kDirectShortStrEmptySlot = 0xFFu;
	bool                 direct_short_str_eligible = false;
	bool                 direct_short_str_disabled = false;
	uint8_t              direct_short_str_count = 0;
	PgVector<uint8_t>    direct_code_to_slot;
	std::array<DirectShortStrSlot, kDirectShortStrMaxSlots> direct_short_str_slots{};

};

class HashAggLocalSourceState final : public LocalSourceState {
public:
	~HashAggLocalSourceState() override {
		if (reload_mcxt != nullptr) {
			MemoryContext mcxt = reload_mcxt;
			reload_mcxt = nullptr;
			reloaded_tdc = nullptr;
			yaap::postgres::InvokePgCleanupNoThrow([mcxt]() { MemoryContextDelete(mcxt); });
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
	void AttachTopNFilter(const HashAggTopNFilterSpec &tf) { topn_filter_ = tf; }
	const HashAggTopNFilterSpec       &topn_filter() const { return topn_filter_; }

private:
	dsa_pointer ResolveSharedPayloadDp() const;
	void ReleaseHashAggSharedResources(ExecCtx &ctx);

	const TupleDataLayout *layout_ = nullptr;
	dsa_pointer            layout_dp_;
	dsa_pointer            shared_payload_dp_;
	uint32_t               max_groups_;
	HashAggTopNFilterSpec  topn_filter_{};
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
