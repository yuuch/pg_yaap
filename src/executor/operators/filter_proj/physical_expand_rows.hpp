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
	uint16_t                cur_row = 0;
	int64_t                 remaining = 0;
	bool                    chunk_done = false;
	const SchemaDescriptor *schema = nullptr;
};

class PhysicalExpandRows final : public PhysicalOperator {
public:
	PhysicalExpandRows(const SchemaDescriptor *schema,
	                   uint16_t count_slot)
		: PhysicalOperator(PhysicalOperatorType::EXPAND_ROWS)
		, schema_(schema)
		, count_slot_(count_slot)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return false; }
	bool AcceptsEncodedVectors() const override { return false; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;

	const SchemaDescriptor *schema() const { return schema_; }
	uint16_t                count_slot() const { return count_slot_; }

private:
	const SchemaDescriptor *schema_;
	uint16_t                count_slot_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
