#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <memory>
#include <utility>
#include <vector>

#include "row_store/aggregate_hash_table.hpp"
#include "runtime/physical_operator.hpp"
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

class PhysicalDelimScan final : public PhysicalOperator {
public:
	PhysicalDelimScan(dsa_pointer input_schema_dp,
	                  dsa_pointer shared_payload_dp,
	                  const OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::DELIM_SCAN)
		, input_schema_dp_(input_schema_dp)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer input_schema_dp() const { return input_schema_dp_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	const OpDescriptor *desc() const { return desc_; }

private:
	dsa_pointer                       input_schema_dp_;
	dsa_pointer                       shared_payload_dp_;
	const OpDescriptor                     *desc_ = nullptr;

};

}  /* namespace pipeline */
}  /* namespace pg_yaap */

namespace pg_yaap::pipeline {
/* Immutable, budgeted query-lifetime spool. Each source has an independent reader. */
struct MaterializeShared {
 pg_atomic_uint64 chains_head;
 pg_atomic_uint32 remaining_consumers;
 uint32_t retain_until_query_end;
 dsa_pointer arena_dp;
 pg_atomic_uint64 total_rows;
};
struct MaterializeScanShared { pg_atomic_uint32 next_chain; };
dsa_pointer CreateMaterializeShared(dsa_area *dsa);
dsa_pointer CreateMaterializeScan(dsa_area *dsa);
void RetireMaterializeShared(ExecCtx &ctx, dsa_pointer payload_dp);
void FreeMaterializeChainNodesOnly(dsa_area *dsa, dsa_pointer payload_dp);
void AppendMaterializeChainsCopy(dsa_area *dsa, dsa_pointer dst_payload_dp, dsa_pointer src_payload_dp);
class PhysicalMaterialize final : public PhysicalOperator {
public:
 PhysicalMaterialize(dsa_pointer layout, dsa_pointer payload,
                     dsa_pointer scan = InvalidDsaPointer,
                     const OpDescriptor *desc = nullptr,
                     bool sink_only = false)
 : PhysicalOperator(PhysicalOperatorType::MATERIALIZE), layout_dp(layout), payload_dp(payload), scan_dp(scan), desc_(desc), sink_only_(sink_only) {}
 bool IsSource() const override { return !sink_only_; }
 bool IsSink() const override { return true; }
 bool ParallelSource() const override { return true; }
 int MaxThreads(ExecCtx &) const override { return 0; }
 bool CombineIsTrivial() const override { return true; }
 std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &) override;
 std::unique_ptr<LocalSinkState> GetLocalSinkState(ExecCtx &, GlobalSinkState &) override;
 SinkResultType SinkChunk(ExecCtx &, PipelineChunk &, OperatorSinkInput &) override;
 SinkCombineResultType FinishLocalSink(ExecCtx &, OperatorSinkCombineInput &) override;
 std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &) override;
 std::unique_ptr<LocalSourceState> GetLocalSourceState(ExecCtx &, GlobalSourceState &) override;
 SourceResultType GetData(ExecCtx &, PipelineChunk &, OperatorSourceInput &) override;
 void ReleaseAfterConsumerRun(ExecCtx &ctx) override;
 dsa_pointer layout_dp, payload_dp, scan_dp;
 const OpDescriptor *desc() const { return desc_; }
 bool sink_only() const { return sink_only_; }

private:
 const OpDescriptor *desc_ = nullptr;
 bool sink_only_ = false;
};
}
