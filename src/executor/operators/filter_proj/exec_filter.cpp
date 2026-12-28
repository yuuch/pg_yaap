#include "operators/filter_proj/exec_filter.hpp"

extern "C" {
#include "postgres.h"
#include "utils/memutils.h"
}

#include <cstring>

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
ExecFilter::GetOperatorState(ExecCtx &ctx)
{
	MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	auto st = MakePgUnique<FilterOperatorState>(parent);
	st->eval_state.Init(parent, program_);
	return st;
}

OperatorResultType
ExecFilter::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	auto &op_state = static_cast<FilterOperatorState &>(state);
	const uint16_t in_logical = chunk.logical_count();
	if (in_logical == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (program_.Empty())
		return OperatorResultType::HAVE_MORE_OUTPUT;

	uint16_t selected_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint16_t selected_count =
		EvalExprProgramSelect(ctx, chunk, op_state.eval_state, selected_rows);

	if (selected_count == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	/* Lazy SelectionVector emission: zero column copying when filtering! */
	if (chunk.has_selection || selected_count < chunk.count)
	{
		chunk.set_selection(selected_rows, selected_count);
	}
	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
ExecFilter::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<FilterOperatorState &>(state);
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
