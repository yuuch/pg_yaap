#pragma once

#include "vector/pg_data_chunk.hpp"
#include "expression/expr_executor.hpp"
#include "runtime/physical_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_expr_eval.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class ProjectionOperatorState final : public OperatorState {
public:
	bool current_input_drained = false;
	ExprEvalScratchState eval_state{};
};

class PhysicalProjection final : public PhysicalOperator {
public:
	explicit PhysicalProjection(yaap::core::ExprProgram program)
		: PhysicalOperator(PhysicalOperatorType::PROJECTION)
		, program_(std::move(program))
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;

	const yaap::core::ExprProgram &program() const { return program_; }

private:
	yaap::core::ExprProgram program_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
