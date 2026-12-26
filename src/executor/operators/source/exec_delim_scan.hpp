#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <memory>
#include <utility>

#include "operators/aggregate/hash_aggregate_shared_state.hpp"
#include "row_store/aggregate_hash_table.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class DelimScanGlobalSourceState final : public GlobalSourceState {
public:
	HashAggSharedPayload *payload = nullptr;
	HashAggPartition     *partitions = nullptr;
	dsa_pointer           layout_dp = InvalidDsaPointer;
	const TupleDataLayout *layout = nullptr;
	uint32_t              partition_count = 0;
};

class DelimScanLocalSourceState final : public LocalSourceState {
public:
	~DelimScanLocalSourceState() override { ResetReload(); }

	void ResetReload() {
		if (reload_mcxt != nullptr) {
			MemoryContextDelete(reload_mcxt);
			reload_mcxt = nullptr;
			reloaded_tdc = nullptr;
		}
	}

	uint32_t            source_partition = UINT32_MAX;
	uint32_t            source_cursor = 0;
	uint32_t            row_count = 0;
	TupleDataCollection *tdc = nullptr;
	dsa_pointer         segment_desc_dp = InvalidDsaPointer;
	uint32_t            segment_row_cursor = 0;
	bool                segment_backed = false;
	MemoryContext       reload_mcxt = nullptr;
	TupleDataCollection *reloaded_tdc = nullptr;
};

class ExecDelimScan final : public ExecOperator {
public:
	explicit ExecDelimScan(dsa_pointer shared_payload_dp)
		: ExecOperator(ExecOperatorType::DELIM_SCAN)
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }

private:
	dsa_pointer shared_payload_dp_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
