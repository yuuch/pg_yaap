#include "operators/filter_proj/physical_projection.hpp"

extern "C" {
#include "postgres.h"
#include "utils/memutils.h"
}

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
PhysicalProjection::GetOperatorState(ExecCtx &ctx)
{
	auto st = std::make_unique<ProjectionOperatorState>();
	MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	st->eval_state.Init(parent, program_);
	return st;
}

OperatorResultType
PhysicalProjection::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (chunk.logical_count() == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	EvalExprProgramExecute(ctx, chunk, op_state.eval_state);
	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
PhysicalProjection::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<ProjectionOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out.Reference(in);
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
