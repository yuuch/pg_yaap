#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>

#include "runtime/physical_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;
struct SchemaDescriptor;

class ExpandRowsOperatorState final : public OperatorState {
public:
	uint16_t          cur_row = 0;
	int64_t           remaining = 0;
	bool              chunk_done = false;
	SchemaDescriptor *schema = nullptr;
};

class PhysicalExpandRows final : public PhysicalOperator {
public:
	PhysicalExpandRows(dsa_pointer schema_dp,
	                   uint16_t count_slot,
	                   OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::EXPAND_ROWS)
		, schema_dp_(schema_dp)
		, count_slot_(count_slot)
		, desc_(desc)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool IsPipelineBreaker() const override { return false; }
	bool SupportsInPlace() const override { return false; }
	bool AcceptsEncodedVectors() const override { return false; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;

	dsa_pointer schema_dp() const { return schema_dp_; }
	uint16_t    count_slot() const { return count_slot_; }
	OpDescriptor *desc() const { return desc_; }
	void        AttachDescriptor(OpDescriptor *desc) { desc_ = desc; }

private:
	dsa_pointer   schema_dp_;
	uint16_t      count_slot_;
	OpDescriptor *desc_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
