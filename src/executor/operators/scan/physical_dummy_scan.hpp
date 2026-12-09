#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <memory>

#include "row_store/tuple_data_collection.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class PhysicalDummyScan final : public PhysicalOperator {
public:
	PhysicalDummyScan(dsa_pointer output_schema_dp,
					  dsa_pointer shared_payload_dp = InvalidDsaPointer,
					  const OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::DUMMY_SCAN)
		, output_schema_dp_(output_schema_dp)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer output_schema_dp() const { return output_schema_dp_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	const OpDescriptor *desc() const { return desc_; }

private:
	dsa_pointer              output_schema_dp_;
	dsa_pointer              shared_payload_dp_;
	const OpDescriptor            *desc_ = nullptr;

};

class PhysicalValuesScan final : public PhysicalOperator {
public:
	PhysicalValuesScan(dsa_pointer output_schema_dp,
					   PgVector<yaap::core::ExprProgram> row_programs,
					   dsa_pointer shared_payload_dp = InvalidDsaPointer,
					   const OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::VALUES_SCAN)
		, output_schema_dp_(output_schema_dp)
		, row_programs_(std::move(row_programs))
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer output_schema_dp() const { return output_schema_dp_; }
	const PgVector<yaap::core::ExprProgram> &row_programs() const { return row_programs_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	const OpDescriptor *desc() const { return desc_; }

private:
	dsa_pointer                       output_schema_dp_;
	PgVector<yaap::core::ExprProgram> row_programs_;
	dsa_pointer                       shared_payload_dp_;
	const OpDescriptor               *desc_ = nullptr;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
