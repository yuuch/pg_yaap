#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

#include <memory>

#include "row_store/tuple_data_collection.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct DummyScanSharedPayload {
	YaapAtomicU32 emitted;
	uint32_t         _pad;
};

struct ValuesScanSharedPayload {
	YaapAtomicU32 next_row;
	uint32_t         total_rows;
};

class ExecDummyScan final : public ExecOperator {
public:
	explicit ExecDummyScan(YaapShmemPtr shared_payload_dp = kInvalidShmemPtr)
		: ExecOperator(ExecOperatorType::DUMMY_SCAN)
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	void                               InitializeSharedSourceState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	YaapShmemPtr shared_payload_dp() const { return shared_payload_dp_; }

private:
	YaapShmemPtr shared_payload_dp_;
};

class ExecValuesScan final : public ExecOperator {
public:
	ExecValuesScan(const SchemaDescriptor *output_schema,
					   PgVector<yaap::core::ExprProgram> row_programs,
					   YaapShmemPtr shared_payload_dp = kInvalidShmemPtr)
		: ExecOperator(ExecOperatorType::VALUES_SCAN)
		, output_schema_(output_schema)
		, row_programs_(std::move(row_programs))
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	void                               InitializeSharedSourceState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	const SchemaDescriptor *output_schema() const { return output_schema_; }
	const PgVector<yaap::core::ExprProgram> &row_programs() const { return row_programs_; }
	YaapShmemPtr shared_payload_dp() const { return shared_payload_dp_; }

private:
	const SchemaDescriptor           *output_schema_ = nullptr;
	PgVector<yaap::core::ExprProgram> row_programs_;
	YaapShmemPtr                       shared_payload_dp_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
