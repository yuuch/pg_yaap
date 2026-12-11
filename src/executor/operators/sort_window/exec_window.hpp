#pragma once

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <memory>
#include <utility>
#include <vector>

#include "buffer_manager/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct WindowPartitionShared {
	pg_atomic_uint64 chains_head;
};

struct WindowSharedPayload {
	uint32_t         partition_count;
	uint32_t         partition_mask;
	bool             finalized;
	uint8_t          _pad[3];
	pg_atomic_uint32 next_partition;
	pg_atomic_uint32 active_pinners;
	pg_atomic_uint64 pinned_bytes;
	dsa_pointer      partitions_dp; /* WindowPartitionShared[partition_count] */
	dsa_pointer      arena_dp;
};

class WindowGlobalSinkState final : public GlobalSinkState {
public:
	dsa_pointer            layout_dp = InvalidDsaPointer;
	const TupleDataLayout *layout = nullptr;
	const uint16_t        *partition_keys = nullptr;
	uint16_t               n_partition_keys = 0;
	const SortKeyDesc     *order_keys = nullptr;
	uint16_t               n_order_keys = 0;
	const WindowFuncDesc  *window_funcs = nullptr;
	uint16_t               n_window_funcs = 0;
	uint64_t               rank_limit = 0;
	bool                   use_local_topk = false;
	dsa_pointer            shared_payload_dp = InvalidDsaPointer;
	WindowSharedPayload   *payload = nullptr;
	WindowPartitionShared *partitions = nullptr;
};

struct WindowLocalTopKBuffer {
	PgVector<uint8_t> row_bytes;
	PgVector<char>    str_heap;
	uint32_t          row_count = 0;
	size_t            next_prune_at = 4096;
};

class WindowLocalSinkState final : public LocalSinkState {
public:
	~WindowLocalSinkState() override;

	dsa_area *dsa = nullptr;
	buffer::YaapBufferSharedState *budget = nullptr;
	PgVector<buffer::YaapSegmentedTdc> writers;
	PgVector<uint8_t> initialized;
	PgVector<WindowLocalTopKBuffer> topk_bufs;
};

class WindowGlobalSourceState final : public GlobalSourceState {
public:
	const TupleDataLayout *layout = nullptr;
	const uint16_t        *partition_keys = nullptr;
	uint16_t               n_partition_keys = 0;
	const SortKeyDesc     *order_keys = nullptr;
	uint16_t               n_order_keys = 0;
	const WindowFuncDesc  *window_funcs = nullptr;
	uint16_t               n_window_funcs = 0;
	WindowSharedPayload   *payload = nullptr;
	WindowPartitionShared *partitions = nullptr;
};

struct WindowRowPtr {
	const TupleDataCollection *tdc = nullptr;
	const uint8_t             *row = nullptr;
	uint32_t                   seq = 0;
};

struct WindowPinnedSeg {
	dsa_pointer arena_dp = InvalidDsaPointer;
	buffer::YaapSegmentHandle handle{};
	buffer::YaapSharedSegmentReadLease lease{};
	bool leased = false;
};

struct WindowFuncOutputCol {
	PgVector<int64_t> int64_vals;
	PgVector<NumericWideInt> wide_vals;
	PgVector<double> double_vals;
	PgVector<std::pair<const char *, uint32_t>> str_vals;
	PgVector<uint8_t> nulls;
};

class WindowLocalSourceState final : public LocalSourceState {
public:
	explicit WindowLocalSourceState(dsa_area *dsa, WindowSharedPayload *payload = nullptr)
		: dsa_(dsa), payload_(payload) {}
	~WindowLocalSourceState() override { ReleaseCurrentPartition(false, nullptr); }

	void ReleaseCurrentPartition(bool retire_segments, buffer::YaapBufferSharedState *budget);

	dsa_area *dsa_ = nullptr;
	WindowSharedPayload *payload_ = nullptr;
	bool holding_pinner_ = false;
	uint64_t reserved_pin_bytes_ = 0;
	PgVector<WindowPinnedSeg> pinned_segs;
	PgVector<WindowRowPtr> rows;
	PgVector<WindowFuncOutputCol> func_outputs;
	size_t emit_cursor = 0;
	bool active = false;
	bool finished = false;
};

class ExecWindow final : public ExecOperator {
public:
	ExecWindow(const TupleDataLayout *layout,
	               dsa_pointer layout_dp,
	               const uint16_t *partition_keys,
	               uint16_t n_partition_keys,
	               const SortKeyDesc *order_keys,
	               uint16_t n_order_keys,
	               const WindowFuncDesc *window_funcs,
	               uint16_t n_window_funcs,
	               dsa_pointer shared_payload_dp = InvalidDsaPointer,
	               uint64_t rank_limit = 0)
		: ExecOperator(ExecOperatorType::WINDOW)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, partition_keys_(partition_keys)
		, n_partition_keys_(n_partition_keys)
		, order_keys_(order_keys)
		, n_order_keys_(n_order_keys)
		, window_funcs_(window_funcs)
		, n_window_funcs_(n_window_funcs)
		, shared_payload_dp_(shared_payload_dp)
		, rank_limit_(rank_limit)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	bool IsSink() const override { return true; }
	bool CombineIsTrivial() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;
	void                               ReleaseAtQueryEnd(ExecCtx &ctx) override;

	const TupleDataLayout *layout() const { return layout_; }
	dsa_pointer            layout_dp() const { return layout_dp_; }
	const uint16_t        *partition_keys() const { return partition_keys_; }
	uint16_t               n_partition_keys() const { return n_partition_keys_; }
	const SortKeyDesc     *order_keys() const { return order_keys_; }
	uint16_t               n_order_keys() const { return n_order_keys_; }
	const WindowFuncDesc  *window_funcs() const { return window_funcs_; }
	uint16_t               n_window_funcs() const { return n_window_funcs_; }
	dsa_pointer            shared_payload_dp() const { return shared_payload_dp_; }
	uint64_t               rank_limit() const { return rank_limit_; }

private:
	const TupleDataLayout *layout_ = nullptr;
	dsa_pointer            layout_dp_;
	const uint16_t        *partition_keys_ = nullptr;
	uint16_t               n_partition_keys_;
	const SortKeyDesc     *order_keys_ = nullptr;
	uint16_t               n_order_keys_;
	const WindowFuncDesc  *window_funcs_ = nullptr;
	uint16_t               n_window_funcs_;
	dsa_pointer            shared_payload_dp_;
	uint64_t               rank_limit_ = 0;
};

/*
 * ExecStreamingWindow: O(1)-memory streaming window mid-operator for global-order
 * window queries (n_partition_keys == 0, n_order_keys > 0) fed directly by a
 * parallel ExecOrder source. Supports ROW_NUMBER, RANK, DENSE_RANK, FIRST_VALUE
 * (UNBOUNDED PRECEDING .. CURRENT ROW / FOLLOWING), ROWS running prefix
 * SUM/COUNT/AVG/MIN/MAX, and bounded-offset LAG in-place without full-dataset
 * materialization or segment pinning.
 */
class ExecStreamingWindow final : public ExecOperator {
public:
	ExecStreamingWindow(const TupleDataLayout *layout,
	                    const SortKeyDesc *order_keys,
	                    uint16_t n_order_keys,
	                    const WindowFuncDesc *window_funcs,
	                    uint16_t n_window_funcs)
		: ExecOperator(ExecOperatorType::STREAMING_WINDOW)
		, layout_(layout)
		, order_keys_(order_keys)
		, n_order_keys_(n_order_keys)
		, window_funcs_(window_funcs)
		, n_window_funcs_(n_window_funcs)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return false; }
	int  MaxThreads(ExecCtx &ctx) const override { (void) ctx; return 1; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType             ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;

	const TupleDataLayout *layout() const { return layout_; }
	const SortKeyDesc     *order_keys() const { return order_keys_; }
	uint16_t               n_order_keys() const { return n_order_keys_; }
	const WindowFuncDesc  *window_funcs() const { return window_funcs_; }
	uint16_t               n_window_funcs() const { return n_window_funcs_; }

private:
	const TupleDataLayout *layout_ = nullptr;
	const SortKeyDesc     *order_keys_ = nullptr;
	uint16_t               n_order_keys_ = 0;
	const WindowFuncDesc  *window_funcs_ = nullptr;
	uint16_t               n_window_funcs_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
