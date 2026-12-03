#pragma once

#include "core/data_chunk.hpp"
#include "expression/expr_executor.hpp"
#include "parallel/pipeline/physical_operator.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/pipeline_expr_eval.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class FilterOperatorState final : public OperatorState {
public:
	bool current_input_drained = false;
	ExprEvalScratchState eval_state{};
};

class PhysicalFilter final : public PhysicalOperator {
public:
	PhysicalFilter(dsa_pointer input_schema_dp,
	               yaap::core::ExprProgram program,
	               OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::FILTER)
		, input_schema_dp_(input_schema_dp)
		, program_(std::move(program))
		, desc_(desc)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool IsPipelineBreaker() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;

	dsa_pointer input_schema_dp() const { return input_schema_dp_; }
	const yaap::core::ExprProgram &program() const { return program_; }
	OpDescriptor *desc() const { return desc_; }

private:
	dsa_pointer             input_schema_dp_;
	yaap::core::ExprProgram program_;
	OpDescriptor           *desc_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
