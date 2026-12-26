#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>

#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "common/memory.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

/*
 * Sort indices array stored at the head of auxiliary DSA allocations.
 * Shared with ExecTopN.
 */
struct OrderSortIndices {
	uint32_t count;
	uint32_t _pad;
	uint32_t indices[];
};

/* Per-segment metadata for O(log S) rank lookup in Merge Path, O(1) OFFSET skip,
 * and generation-safe idempotent segment retirement. */
struct OrderRunSegEntry {
	buffer::YaapSegmentHandle handle{};
	dsa_pointer               seg_desc_dp = InvalidDsaPointer;
	uint32_t                  row_count = 0;
	uint8_t                   retired = 0;
	uint8_t                   _pad[3] = {0, 0, 0};
	uint64_t                  prefix_row_offset = 0;
};

/* Descriptor for one sorted run backed by a chain of YaapSharedSegmentDesc. */
struct OrderRunDesc {
	dsa_pointer arena_dp = InvalidDsaPointer;
	dsa_pointer first_seg_dp = InvalidDsaPointer;
	dsa_pointer seg_table_dp = InvalidDsaPointer;
	uint32_t    seg_count = 0;
	uint8_t     has_spilled = 0;
	uint8_t     retired = 0;
	uint8_t     _pad[2] = {0, 0};
	uint64_t    row_count = 0;
};

/* Lock-free CAS linked-list node pushed by workers during SinkChunk / FinishLocalSink. */
struct OrderSortedRunNode {
	OrderRunDesc run;
	dsa_pointer  next = InvalidDsaPointer;
};

enum class OrderSourcePhase : uint8_t {
	INIT = 0,
	MERGE_GROUPS = 1,
	MERGE_PATH = 2,
	EMIT_STREAM = 3,
	COMPLETE = 4,
};

struct OrderSharedPayload {
	pg_atomic_uint64 runs_head;
	dsa_pointer      arena_dp = InvalidDsaPointer;
	dsa_pointer      active_runs_dp = InvalidDsaPointer;
	dsa_pointer      next_runs_dp = InvalidDsaPointer;
	dsa_pointer      merged_parts_dp = InvalidDsaPointer;
	uint32_t         active_run_count = 0;
	uint32_t         next_run_count = 0;
	uint32_t         merged_part_count = 0;
	uint32_t         _pad0 = 0;
	uint64_t         total_rows = 0;
	OrderSourcePhase phase = OrderSourcePhase::INIT;
	bool             finalized = false;
	bool             use_merged_parts = false;
	uint8_t          _pad1 = 0;
};

enum class OrderLimitMode : uint8_t {
	NONE      = 0,
	EXACT     = 1,
	WITH_TIES = 2,
};

class OrderGlobalState final : public GlobalSinkState, public GlobalSourceState {
public:
	dsa_area              *dsa = nullptr;
	dsa_pointer            payload_layout_dp = InvalidDsaPointer;
	dsa_pointer            shared_payload_dp = InvalidDsaPointer;
	OrderSharedPayload    *shared_payload = nullptr;
	const SortKeyDesc     *sort_keys = nullptr;
	uint16_t               n_sort_keys = 0;
	const TupleDataLayout *key_layout = nullptr;
	const TupleDataLayout *payload_layout = nullptr;
	uint32_t               max_rows = 256;
	uint64_t               limit_count = 0;
	uint64_t               limit_offset = 0;
	OrderLimitMode         limit_mode = OrderLimitMode::NONE;
};

class OrderLocalSinkState final : public LocalSinkState {
public:
	PgVector<uint8_t> row_bytes;
	PgVector<char>    str_heap;
	uint32_t          row_count = 0;
	size_t            flush_bytes_threshold = 8u * 1024u * 1024u;
};

/* Forward-declared streaming merge state owned by OrderLocalSourceState. */
struct OrderMergeStreamState;

class OrderLocalSourceState final : public LocalSourceState {
public:
	~OrderLocalSourceState() override;

	uint64_t seen_rows = 0;
	uint64_t emitted_rows = 0;
	bool     initialized = false;
	bool     done = false;
	TupleDataCollection *tie_anchor = nullptr;
	std::unique_ptr<OrderMergeStreamState> stream;
};

class ExecOrder final : public ExecOperator {
public:
	explicit ExecOrder(const SortKeyDesc *sort_keys = nullptr,
	                   uint16_t n_sort_keys = 0,
	                   const TupleDataLayout *key_layout = nullptr,
	                   const TupleDataLayout *payload_layout = nullptr,
	                   dsa_pointer payload_layout_dp = InvalidDsaPointer,
	                   dsa_pointer shared_payload_dp = InvalidDsaPointer,
	                   uint32_t max_rows = 256,
	                   uint64_t limit_count = 0,
	                   uint64_t limit_offset = 0,
	                   bool limit_with_ties = false,
	                   bool has_limit = false,
	                   uint16_t limit_param_slot = UINT16_MAX,
	                   uint16_t offset_param_slot = UINT16_MAX)
		: ExecOperator(ExecOperatorType::ORDER)
		, sort_keys_(sort_keys)
		, n_sort_keys_(n_sort_keys)
		, key_layout_(key_layout)
		, payload_layout_(payload_layout)
		, payload_layout_dp_(payload_layout_dp)
		, shared_payload_dp_(shared_payload_dp)
		, max_rows_(max_rows)
		, limit_count_(limit_count)
		, limit_offset_(limit_offset)
		, limit_param_slot_(limit_param_slot)
		, offset_param_slot_(offset_param_slot)
		, limit_with_ties_(limit_with_ties)
		, has_limit_(has_limit)
	{}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return true; }
	bool HasMultiWaveSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;
	bool CombineIsTrivial() const override { return true; }

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkCombineResultType              Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	SourceWavePlan                     PlanNextSourceWave(ExecCtx &ctx,
	                                                      uint32_t max_prep_workers,
	                                                      uint32_t max_emit_workers,
	                                                      bool sink_saturated) override;
	void                               ExecuteOperatorWorkTask(ExecCtx &ctx,
	                                                           uint8_t op_work_kind,
	                                                           uint16_t generation,
	                                                           uint32_t task_index,
	                                                           uint32_t partition_id) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	void                               ReleaseAfterConsumerRun(ExecCtx &ctx) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;
	void                               ClearSharedPayloadHandle() { shared_payload_dp_ = InvalidDsaPointer; }

	const SortKeyDesc                 *sort_keys() const { return sort_keys_; }
	uint16_t                           n_sort_keys() const { return n_sort_keys_; }
	const TupleDataLayout             *key_layout() const { return key_layout_; }
	const TupleDataLayout             *payload_layout() const { return payload_layout_; }
	dsa_pointer                        payload_layout_dp() const { return payload_layout_dp_; }
	dsa_pointer                        shared_payload_dp() const { return shared_payload_dp_; }
	uint32_t                           max_rows() const { return max_rows_; }
	uint64_t                           limit_count() const { return limit_count_; }
	uint64_t                           limit_offset() const { return limit_offset_; }
	uint16_t                           limit_param_slot() const { return limit_param_slot_; }
	uint16_t                           offset_param_slot() const { return offset_param_slot_; }
	bool                               limit_with_ties() const { return limit_with_ties_; }
	bool                               has_limit() const { return has_limit_; }

private:
	const SortKeyDesc     *sort_keys_ = nullptr;
	uint16_t               n_sort_keys_;
	const TupleDataLayout *key_layout_ = nullptr;
	const TupleDataLayout *payload_layout_ = nullptr;
	dsa_pointer            payload_layout_dp_;
	dsa_pointer            shared_payload_dp_;
	uint32_t               max_rows_;
	uint64_t               limit_count_;
	uint64_t               limit_offset_;
	uint16_t               limit_param_slot_;
	uint16_t               offset_param_slot_;
	bool                   limit_with_ties_;
	bool                   has_limit_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
