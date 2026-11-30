#include "parallel/pipeline/physical_filter.hpp"

#include <cstring>

namespace pg_yaap {
namespace pipeline {

std::unique_ptr<OperatorState>
PhysicalFilter::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<FilterOperatorState>();
}

OperatorResultType
PhysicalFilter::ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<FilterOperatorState &>(state);
	const uint16_t in_logical = chunk.logical_count();
	if (in_logical == 0)
	{
		chunk.reset_lightweight();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	if (chunk.has_any_dictionary())
		chunk.materialize_dictionaries();
	if (filter_exprs_.empty())
		return OperatorResultType::HAVE_MORE_OUTPUT;

	uint16_t selected_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
	const uint16_t selected_count = EvalFilterProgramVectorized(
		filter_inputs_.empty() ? nullptr : filter_inputs_.data(),
		static_cast<uint16_t>(filter_inputs_.size()),
		FilterInputSlotMode::DIRECT_OPERATOR_CHUNK,
		filter_exprs_.data(),
		static_cast<uint16_t>(filter_exprs_.size()),
		filter_steps_.empty() ? nullptr : filter_steps_.data(),
		static_cast<uint16_t>(filter_steps_.size()),
		filter_string_consts_.empty() ? nullptr : filter_string_consts_.data(),
		chunk,
		op_state.eval_ws,
		selected_rows);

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
