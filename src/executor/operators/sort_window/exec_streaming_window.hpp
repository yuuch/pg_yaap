#pragma once

/*
 * operators/sort_window/exec_streaming_window.hpp
 *
 * ExecStreamingWindow: O(1)-memory streaming window mid-operator for
 * ordered window queries (n_order_keys > 0, optional n_partition_keys prefix
 * of order_keys) fed directly by a parallel ExecOrder source.
 */

#include <cstdint>
#include <memory>
#include <span>

#include "row_store/tuple_data_layout.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap::pipeline {

class ExecStreamingWindow final : public ExecOperator {
public:
	ExecStreamingWindow(const TupleDataLayout *layout,
	                    uint16_t n_partition_keys,
	                    std::span<const SortKeyDesc> order_keys,
	                    std::span<const WindowFuncDesc> window_funcs)
		: ExecOperator(ExecOperatorType::STREAMING_WINDOW)
		, layout_(layout)
		, n_partition_keys_(n_partition_keys)
		, order_keys_(order_keys.data())
		, n_order_keys_(static_cast<uint16_t>(order_keys.size()))
		, window_funcs_(window_funcs.data())
		, n_window_funcs_(static_cast<uint16_t>(window_funcs.size()))
		, needs_peer_buffer_(ComputeNeedsPeerBuffer(n_partition_keys, order_keys, window_funcs))
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return !needs_peer_buffer_; }
	bool HasFinalExecute() const override { return needs_peer_buffer_; }
	bool AcceptsEncodedVectors() const override { return false; }
	int  MaxThreads(ExecCtx &ctx) const override { (void) ctx; return 1; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType             ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;
	OperatorResultType             Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType             FinalExecute(ExecCtx &ctx, PipelineChunk &out, OperatorState &state) override;

	const TupleDataLayout *layout() const { return layout_; }
	uint16_t               n_partition_keys() const { return n_partition_keys_; }
	const SortKeyDesc     *order_keys() const { return order_keys_; }
	uint16_t               n_order_keys() const { return n_order_keys_; }
	const WindowFuncDesc  *window_funcs() const { return window_funcs_; }
	uint16_t               n_window_funcs() const { return n_window_funcs_; }

private:
	static bool ComputeNeedsPeerBuffer(uint16_t n_partition_keys,
	                                   std::span<const SortKeyDesc> order_keys,
	                                   std::span<const WindowFuncDesc> window_funcs) noexcept;

	const TupleDataLayout *layout_ = nullptr;
	uint16_t               n_partition_keys_ = 0;
	const SortKeyDesc     *order_keys_ = nullptr;
	uint16_t               n_order_keys_ = 0;
	const WindowFuncDesc  *window_funcs_ = nullptr;
	uint16_t               n_window_funcs_ = 0;
	bool                   needs_peer_buffer_ = false;
};

}  // namespace pg_yaap::pipeline
