#include "operators/filter_proj/physical_filter.hpp"

extern "C" {
#include "postgres.h"
#include "utils/memutils.h"
}

#include <cstring>

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
PhysicalFilter::GetOperatorState(ExecCtx &ctx)
{
	auto st = std::make_unique<FilterOperatorState>();
	MemoryContext parent = ctx.mcxt != nullptr ? ctx.mcxt : CurrentMemoryContext;
	st->eval_state.Init(parent, program_);
	return st;
}

OperatorResultType
PhysicalFilter::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	auto &op_state = static_cast<FilterOperatorState &>(state);
	const uint16_t in_logical = chunk.logical_count();
	if (in_logical == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (program_.exprs.empty())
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
		std::memcpy(chunk.sel.row_ids, selected_rows, selected_count * sizeof(uint16_t));
		chunk.sel.count = selected_count;
		chunk.has_selection = true;
	}
	return OperatorResultType::HAVE_MORE_OUTPUT;
}

OperatorResultType
PhysicalFilter::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<FilterOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	out = in;
	const OperatorResultType res = ExecuteInPlace(ctx, out, state);
	op_state.current_input_drained = (res == OperatorResultType::HAVE_MORE_OUTPUT);
	return res;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
