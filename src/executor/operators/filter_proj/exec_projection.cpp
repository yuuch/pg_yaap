#include "common/exec_host_runtime.hpp"
#include "operators/filter_proj/exec_projection.hpp"

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
ExecProjection::GetOperatorState(ExecCtx &ctx)
{
	YaapMemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : YaapCurrentMemoryContext();
	auto st = MakePgUnique<ProjectionOperatorState>(parent);
	st->eval_state.Init(parent, program_);
	return st;
}

OperatorResultType
ExecProjection::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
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
ExecProjection::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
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
