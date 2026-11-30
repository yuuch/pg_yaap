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
#include "parallel/pipeline/physical_operator.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/tuple_data_collection.hpp"
#include "parallel/pipeline/tuple_data_layout.hpp"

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

dsa_pointer CreateWindowSharedPayload(dsa_area *dsa, uint16_t n_partition_keys);

class WindowGlobalSinkState final : public GlobalSinkState {
public:
	dsa_pointer          layout_dp = InvalidDsaPointer;
	const TupleDataLayout *layout = nullptr;
	dsa_pointer          partition_keys_dp = InvalidDsaPointer;
	const uint16_t      *partition_keys = nullptr;
	uint16_t             n_partition_keys = 0;
	const SortKeyDesc   *order_keys = nullptr;
	uint16_t             n_order_keys = 0;
	const WindowFuncDesc *window_funcs = nullptr;
	uint16_t             n_window_funcs = 0;
	uint64_t             rank_limit = 0;
	bool                 use_local_topk = false;
	dsa_pointer          shared_payload_dp = InvalidDsaPointer;
	WindowSharedPayload *payload = nullptr;
	WindowPartitionShared *partitions = nullptr;
};

struct WindowLocalTopKBuffer {
	std::vector<uint8_t> row_bytes;
	std::vector<char>    str_heap;
	uint32_t             row_count = 0;
	size_t               next_prune_at = 4096;
};

class WindowLocalSinkState final : public LocalSinkState {
public:
	std::vector<buffer::YaapSegmentedTdc> writers;
	std::vector<bool> initialized;
	std::vector<WindowLocalTopKBuffer> topk_bufs;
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
	std::vector<int64_t> int64_vals;
	std::vector<NumericWideInt> wide_vals;
	std::vector<double> double_vals;
	std::vector<std::pair<const char *, uint32_t>> str_vals;
	std::vector<uint8_t> nulls;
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
	std::vector<WindowPinnedSeg> pinned_segs;
	std::vector<WindowRowPtr> rows;
	std::vector<WindowFuncOutputCol> func_outputs;
	size_t emit_cursor = 0;
	bool active = false;
	bool finished = false;
};

class PhysicalWindow final : public PhysicalOperator {
public:
	PhysicalWindow(dsa_pointer layout_dp,
	               dsa_pointer partition_keys_dp,
	               uint16_t n_partition_keys,
	               dsa_pointer order_keys_dp,
	               uint16_t n_order_keys,
	               dsa_pointer window_funcs_dp,
	               uint16_t n_window_funcs,
	               dsa_pointer shared_payload_dp = InvalidDsaPointer,
	               OpDescriptor *desc = nullptr,
	               uint64_t rank_limit = 0)
		: PhysicalOperator(PhysicalOperatorType::WINDOW)
		, layout_dp_(layout_dp)
		, partition_keys_dp_(partition_keys_dp)
		, n_partition_keys_(n_partition_keys)
		, order_keys_dp_(order_keys_dp)
		, n_order_keys_(n_order_keys)
		, window_funcs_dp_(window_funcs_dp)
		, n_window_funcs_(n_window_funcs)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
		, rank_limit_(rank_limit)
	{}

	bool IsSource() const override { return true; }
	bool ParallelSource() const override { return true; }
	bool IsSink() const override { return true; }
	bool IsPipelineBreaker() const override { return true; }
	bool CombineIsTrivial() const override { return true; }
	int  MaxThreads(ExecCtx &ctx) const override;
	void BuildPipelines(Pipeline &current, MetaPipeline &meta) override;

	void AddUnionBranch(std::unique_ptr<PhysicalOperator> branch_op, dsa_pointer branch_layout_dp) {
		auto sink = std::make_unique<PhysicalWindow>(
			branch_layout_dp,
			partition_keys_dp_, n_partition_keys_,
			order_keys_dp_, n_order_keys_,
			window_funcs_dp_, n_window_funcs_,
			shared_payload_dp_, nullptr, rank_limit_);
		sink->AddChild(std::move(branch_op));
		union_branch_sinks_.push_back(std::move(sink));
	}

	void                               InitializeSharedSinkState(ExecCtx &ctx) override;
	std::unique_ptr<GlobalSinkState>   GetGlobalSinkState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSinkState>    GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate) override;
	SinkResultType                     SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input) override;
	SinkCombineResultType              FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input) override;
	SinkFinalizeType                   Finalize(ExecCtx &ctx, GlobalSinkState &gstate) override;

	std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &ctx) override;
	std::unique_ptr<LocalSourceState>  GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate) override;
	SourceResultType                   GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input) override;

	dsa_pointer layout_dp() const { return layout_dp_; }
	dsa_pointer partition_keys_dp() const { return partition_keys_dp_; }
	uint16_t    n_partition_keys() const { return n_partition_keys_; }
	dsa_pointer order_keys_dp() const { return order_keys_dp_; }
	uint16_t    n_order_keys() const { return n_order_keys_; }
	dsa_pointer window_funcs_dp() const { return window_funcs_dp_; }
	uint16_t    n_window_funcs() const { return n_window_funcs_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	uint64_t    rank_limit() const { return rank_limit_; }
	OpDescriptor *desc() const { return desc_; }
	const PgVector<OpDescriptor *> &descs() const { return desc_list_; }
	void AttachDescriptor(OpDescriptor *desc) { desc_ = desc; desc_list_.push_back(desc); }

private:
	dsa_pointer   layout_dp_;
	dsa_pointer   partition_keys_dp_;
	uint16_t      n_partition_keys_;
	dsa_pointer   order_keys_dp_;
	uint16_t      n_order_keys_;
	dsa_pointer   window_funcs_dp_;
	uint16_t      n_window_funcs_;
	dsa_pointer   shared_payload_dp_;
	OpDescriptor *desc_;
	uint64_t      rank_limit_ = 0;
	PgVector<OpDescriptor *> desc_list_;
	std::vector<std::unique_ptr<PhysicalWindow>> union_branch_sinks_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
