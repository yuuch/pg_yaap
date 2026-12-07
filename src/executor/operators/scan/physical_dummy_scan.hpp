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
					  OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::DUMMY_SCAN)
		, output_schema_dp_(output_schema_dp)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;
	void BuildPipelines(Pipeline &current, MetaPipeline &meta) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer output_schema_dp() const { return output_schema_dp_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	OpDescriptor *desc() const { return desc_; }
	const PgVector<OpDescriptor *> &descs() const { return desc_list_; }
	void AttachDescriptor(OpDescriptor *desc) { desc_ = desc; desc_list_.push_back(desc); }

private:
	dsa_pointer              output_schema_dp_;
	dsa_pointer              shared_payload_dp_;
	OpDescriptor            *desc_ = nullptr;
	PgVector<OpDescriptor *> desc_list_;
};

class PhysicalValuesScan final : public PhysicalOperator {
public:
	PhysicalValuesScan(dsa_pointer output_schema_dp,
					   dsa_pointer layout_dp,
					   dsa_pointer tdc_dp,
					   dsa_pointer shared_payload_dp = InvalidDsaPointer,
					   OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::VALUES_SCAN)
		, output_schema_dp_(output_schema_dp)
		, layout_dp_(layout_dp)
		, tdc_dp_(tdc_dp)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;
	void BuildPipelines(Pipeline &current, MetaPipeline &meta) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer output_schema_dp() const { return output_schema_dp_; }
	dsa_pointer layout_dp() const { return layout_dp_; }
	dsa_pointer tdc_dp() const { return tdc_dp_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	OpDescriptor *desc() const { return desc_; }
	const PgVector<OpDescriptor *> &descs() const { return desc_list_; }
	void AttachDescriptor(OpDescriptor *desc) { desc_ = desc; desc_list_.push_back(desc); }

private:
	dsa_pointer              output_schema_dp_;
	dsa_pointer              layout_dp_;
	dsa_pointer              tdc_dp_;
	dsa_pointer              shared_payload_dp_;
	OpDescriptor            *desc_ = nullptr;
	PgVector<OpDescriptor *> desc_list_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
