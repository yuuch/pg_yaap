#pragma once

#include "vector/pipeline_chunk.hpp"
#include "expression/expr_executor.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_expr_eval.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class FilterOperatorState final : public OperatorState {
public:
	bool current_input_drained = false;
	ExprEvalScratchState eval_state{};
};

class ExecFilter final : public ExecOperator {
public:
	explicit ExecFilter(yaap::core::ExprProgram program)
		: ExecOperator(ExecOperatorType::FILTER)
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
