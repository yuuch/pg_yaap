#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <memory>

#include "row_store/tuple_data_layout.hpp"
#include "runtime/exec_operator.hpp"

namespace pg_yaap {
namespace pipeline {

/* Immutable, budgeted query-lifetime spool. Each source has an independent reader. */
struct MaterializeShared {
	pg_atomic_uint64 chains_head;
	pg_atomic_uint32 remaining_consumers;
	uint32_t         retain_until_query_end;
	dsa_pointer      arena_dp;
	pg_atomic_uint64 total_rows;
};

struct MaterializeScanShared {
	pg_atomic_uint32 next_chain;
};

dsa_pointer CreateMaterializeShared(dsa_area *dsa);
dsa_pointer CreateMaterializeScan(dsa_area *dsa);
void RetireMaterializeShared(ExecCtx &ctx, dsa_pointer payload_dp);
void FreeMaterializeChainNodesOnly(dsa_area *dsa, dsa_pointer payload_dp);
void AppendMaterializeChainsCopy(dsa_area *dsa, dsa_pointer dst_payload_dp, dsa_pointer src_payload_dp);

class ExecMaterialize final : public ExecOperator {
public:
	ExecMaterialize(const TupleDataLayout *layout,
	                dsa_pointer layout_dp,
	                dsa_pointer payload,
	                dsa_pointer scan = InvalidDsaPointer,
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
	dsa_pointer            layout_dp;
	dsa_pointer            payload_dp;
	dsa_pointer            scan_dp;

	bool sink_only() const { return sink_only_; }

private:
	bool sink_only_ = false;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
