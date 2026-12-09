#pragma once

extern "C" {
#include "postgres.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include "runtime/physical_operator.hpp"
#include "operators/sort_window/physical_order.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct TopNSharedPayload
{
	LWLock      mutex;
	dsa_pointer tdc_dp;
	dsa_pointer sort_indices_dp;
	bool        finalized;
	uint8_t     _pad[3];
	uint32_t    offset_rows;
};

class TopNGlobalState final : public GlobalSinkState, public GlobalSourceState {
public:
	dsa_area                *dsa = nullptr;
	dsa_pointer              layout_dp = InvalidDsaPointer;
	dsa_pointer              shared_payload_dp = InvalidDsaPointer;
	const SchemaDescriptor  *input_schema = nullptr;
	const TupleDataLayout   *layout = nullptr;
	const SortKeyDesc       *sort_keys = nullptr;
	TopNSharedPayload       *payload = nullptr;
	TupleDataCollection     *global_tdc = nullptr;
	dsa_pointer              sort_indices_dp = InvalidDsaPointer;
	uint16_t                 n_sort_keys = 0;
	uint32_t                 max_rows = 0;
};

class TopNLocalSinkState final : public LocalSinkState {
public:
	TupleDataCollection *local_tdc = nullptr;
	PgVector<uint32_t>     heap;
	bool                 use_local = false;
};

class TopNLocalSourceState final : public LocalSourceState {
public:
	uint32_t source_cursor = 0;
	bool     initialized = false;
};

class PhysicalTopN final : public PhysicalOperator {
public:
	PhysicalTopN(const SchemaDescriptor *input_schema,
	             const TupleDataLayout *layout,
	             dsa_pointer layout_dp,
	             const SortKeyDesc *sort_keys,
	             uint16_t n_sort_keys,
	             dsa_pointer shared_payload_dp,
	             uint32_t max_rows,
	             uint32_t offset_rows = 0)
		: PhysicalOperator(PhysicalOperatorType::TOP_N)
		, input_schema_(input_schema)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, sort_keys_(sort_keys)
		, n_sort_keys_(n_sort_keys)
		, shared_payload_dp_(shared_payload_dp)
		, max_rows_(max_rows)
		, offset_rows_(offset_rows)
	{}

	bool IsSource() const override { return true; }
	bool IsSink() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkCombineResultType              Combine(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;
	bool                               CombineIsTrivial() const override { return true; }

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;

	const SchemaDescriptor            *input_schema() const { return input_schema_; }
	const TupleDataLayout             *layout() const { return layout_; }
	dsa_pointer                        layout_dp() const { return layout_dp_; }
	const SortKeyDesc                 *sort_keys() const { return sort_keys_; }
	uint16_t                           n_sort_keys() const { return n_sort_keys_; }
	dsa_pointer                        shared_payload_dp() const { return shared_payload_dp_; }
	uint32_t                           max_rows() const { return max_rows_; }

private:
	const SchemaDescriptor *input_schema_ = nullptr;
	const TupleDataLayout  *layout_ = nullptr;
	dsa_pointer             layout_dp_;
	const SortKeyDesc      *sort_keys_ = nullptr;
	uint16_t                n_sort_keys_;
	dsa_pointer             shared_payload_dp_;
	uint32_t                max_rows_;
	uint32_t                offset_rows_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
