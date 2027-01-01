#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"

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
	YaapShmemPtr           layout_dp = kInvalidShmemPtr;
	const TupleDataLayout *layout = nullptr;
	uint32_t              partition_count = 0;
};

class DelimScanLocalSourceState final : public LocalSourceState {
public:
	~DelimScanLocalSourceState() override { ResetReload(); }

	void ResetReload() noexcept {
		reloaded_tdc = nullptr;
		reload_mcxt.Reset();
	}

	ScopedHostMemoryContext reload_mcxt;
	uint32_t            source_partition = UINT32_MAX;
	uint32_t            source_cursor = 0;
	uint32_t            row_count = 0;
	TupleDataCollection *tdc = nullptr;
	YaapShmemPtr         segment_desc_dp = kInvalidShmemPtr;
	uint32_t            segment_row_cursor = 0;
	bool                segment_backed = false;
	TupleDataCollection *reloaded_tdc = nullptr;
};

class ExecDelimScan final : public ExecOperator {
public:
	explicit ExecDelimScan(YaapShmemPtr shared_payload_dp)
		: ExecOperator(ExecOperatorType::DELIM_SCAN)
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	YaapShmemPtr shared_payload_dp() const { return shared_payload_dp_; }

private:
	YaapShmemPtr shared_payload_dp_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
