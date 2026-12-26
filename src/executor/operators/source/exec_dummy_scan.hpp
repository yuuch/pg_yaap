#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <memory>

#include "row_store/tuple_data_collection.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct DummyScanSharedPayload {
	pg_atomic_uint32 emitted;
	uint32_t         _pad;
};

struct ValuesScanSharedPayload {
	pg_atomic_uint32 next_row;
	uint32_t         total_rows;
};

class ExecDummyScan final : public ExecOperator {
public:
	explicit ExecDummyScan(dsa_pointer shared_payload_dp = InvalidDsaPointer)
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

	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }

private:
	dsa_pointer shared_payload_dp_;
};

class ExecValuesScan final : public ExecOperator {
public:
	ExecValuesScan(const SchemaDescriptor *output_schema,
					   PgVector<yaap::core::ExprProgram> row_programs,
					   dsa_pointer shared_payload_dp = InvalidDsaPointer)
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
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }

private:
	const SchemaDescriptor           *output_schema_ = nullptr;
	PgVector<yaap::core::ExprProgram> row_programs_;
	dsa_pointer                       shared_payload_dp_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
