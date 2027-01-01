#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

#include <memory>

#include "row_store/tuple_data_layout.hpp"
#include "runtime/exec_operator.hpp"

namespace pg_yaap {
namespace pipeline {

/* Immutable, budgeted query-lifetime spool. Each source has an independent reader. */
struct MaterializeShared {
	YaapAtomicU64 chains_head;
	YaapAtomicU32 remaining_consumers;
	uint32_t         retain_until_query_end;
	YaapShmemPtr      arena_dp;
	YaapAtomicU64 total_rows;
};

struct MaterializeScanShared {
	YaapAtomicU32 next_chain;
};

YaapShmemPtr CreateMaterializeShared(YaapShmemArea *dsa);
YaapShmemPtr CreateMaterializeScan(YaapShmemArea *dsa);
void RetireMaterializeShared(ExecCtx &ctx, YaapShmemPtr payload_dp);
void FreeMaterializeChainNodesOnly(YaapShmemArea *dsa, YaapShmemPtr payload_dp);
void AppendMaterializeChainsCopy(YaapShmemArea *dsa, YaapShmemPtr dst_payload_dp, YaapShmemPtr src_payload_dp);

class ExecMaterialize final : public ExecOperator {
public:
	ExecMaterialize(const TupleDataLayout *layout,
	                YaapShmemPtr layout_dp,
	                YaapShmemPtr payload,
	                YaapShmemPtr scan = kInvalidShmemPtr,
	                bool sink_only = false)
		: ExecOperator(ExecOperatorType::MATERIALIZE)
		, layout(layout)
		, layout_dp(layout_dp)
		, payload_dp(payload)
		, scan_dp(scan)
		, sink_only_(sink_only)
	{}

	bool IsSource() const override { return !sink_only_; }
	bool IsSink() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &) const override { return 0; }
	bool CombineIsTrivial() const override { return true; }

	void                               InitializeSharedSinkState(ExecCtx &) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &, GlobalSinkState &) override;
	SinkResultType                     SinkChunk(ExecCtx &, PipelineChunk &, OperatorSinkInput &) override;
	SinkCombineResultType              FinishLocalSink(ExecCtx &, OperatorSinkCombineInput &) override;
	SinkFinalizeType                   Finalize(ExecCtx &, GlobalSinkState &) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &, GlobalSourceState &) override;
	SourceResultType                   GetData(ExecCtx &, PipelineChunk &, OperatorSourceInput &) override;
	void                               ReleaseAfterConsumerRun(ExecCtx &ctx) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;

	const TupleDataLayout *layout = nullptr;
	YaapShmemPtr            layout_dp;
	YaapShmemPtr            payload_dp;
	YaapShmemPtr            scan_dp;

	bool sink_only() const { return sink_only_; }

private:
	bool sink_only_ = false;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
