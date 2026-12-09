#pragma once

extern "C" {
#include "postgres.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include "runtime/operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/sink.hpp"
#include "runtime/source.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "buffer_manager/yaap_segmented_tdc.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

/* Backend-local PG external sort. Only TDC rows and descriptors cross backends. */
class TdcExternalSorter : public PgMemoryContextObject {
public:
 TdcExternalSorter(ExecCtx &ctx, const TupleDataLayout *payload_layout,
                   const TupleDataLayout *key_layout, const SortKeyDesc *keys,
                   uint16_t nkeys, bool sequential_keys);
 ~TdcExternalSorter();
 void Put(const TupleDataCollection *tdc, const uint8_t *row);
 void Perform();
 const TupleDataCollection *Next();
private:
 struct State;
 State *state_;
};

void SpillCompletedTdcSegments(ExecCtx &ctx, dsa_pointer arena_dp,
                              dsa_pointer first_dp, const char *prefix);


struct OrderSharedPayload
{
	LWLock mutex;
	dsa_pointer tdc_dp = InvalidDsaPointer;
	dsa_pointer segment_arena_dp = InvalidDsaPointer;
	dsa_pointer segment_first_desc_dp = InvalidDsaPointer;
	uint32_t segment_id = UINT32_MAX;
	uint32_t segment_generation = 0;
	uint32_t segment_row_count = 0;
	bool segment_backed = false;
	bool finalized = false;
	bool segments_retired = false;
	uint8_t _pad[1] = {0};
};

class OrderGlobalState final : public GlobalSinkState, public GlobalSourceState {
public:
	dsa_area             *dsa = nullptr;
	dsa_pointer           payload_layout_dp = InvalidDsaPointer;
	dsa_pointer           shared_payload_dp = InvalidDsaPointer;
	OrderSharedPayload   *shared_payload = nullptr;
	const SortKeyDesc    *sort_keys = nullptr;
	uint16_t              n_sort_keys = 0;
	const TupleDataLayout *key_layout = nullptr;
	const TupleDataLayout *payload_layout = nullptr;
	TupleDataCollection  *payload = nullptr;
	uint32_t              max_rows = 256;
	uint64_t              limit_count = 0;
	uint64_t              limit_offset = 0;
	bool                  limit_with_ties = false;
	bool                  has_limit = false;
	bool                  segment_retired = false;
	buffer::YaapSegmentedTdc segmented_writer;
	bool                  segmented_writer_initialized = false;
};

class OrderLocalState final : public LocalSinkState, public LocalSourceState {
public:
	~OrderLocalState() override
	{
		if (tie_anchor != nullptr)
		{
			pfree(tie_anchor);
			tie_anchor = nullptr;
		}
	}

	uint32_t source_cursor = 0;
	uint64_t seen_rows = 0;
	uint64_t emitted_rows = 0;
	bool done = false;
	TupleDataCollection *tie_anchor = nullptr;
	std::unique_ptr<TdcExternalSorter> sorter;
};

/*
 * Sort indices array stored at the head of the OrderGlobalState's auxiliary
 * DSA allocation. Built in Finalize, consumed in GetData.
 */
struct OrderSortIndices {
	uint32_t count;
	uint32_t _pad;
	uint32_t indices[];
};

class PhysicalOrder final : public PhysicalOperator {
public:
	explicit PhysicalOrder(const SortKeyDesc *sort_keys = nullptr,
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
		: PhysicalOperator(PhysicalOperatorType::ORDER)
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
	int  MaxThreads(ExecCtx &ctx) const override;
	bool CombineIsTrivial() const override { return true; }

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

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
