#pragma once

#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_spill_store.hpp"
#include "operators/sort_window/window_unordered_key_counter.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct WindowPartitionShared {
	YaapAtomicU64 chains_head;
};

struct WindowSharedPayload {
	uint32_t         partition_count;
	uint32_t         partition_mask;
	bool             finalized;
	uint8_t          _pad[3];
	YaapAtomicU32 next_partition;
	YaapAtomicU32 active_pinners;
	YaapAtomicU64 pinned_bytes;
	YaapShmemPtr      partitions_dp; /* WindowPartitionShared[partition_count] */
	YaapShmemPtr      arena_dp;
};

class WindowGlobalSinkState final : public GlobalSinkState {
public:
	YaapShmemPtr            layout_dp = kInvalidShmemPtr;
	const TupleDataLayout *layout = nullptr;
	const uint16_t        *partition_keys = nullptr;
	uint16_t               n_partition_keys = 0;
	const SortKeyDesc     *order_keys = nullptr;
	uint16_t               n_order_keys = 0;
	const WindowFuncDesc  *window_funcs = nullptr;
	uint16_t               n_window_funcs = 0;
	uint64_t               rank_limit = 0;
	bool                   use_local_topk = false;
	YaapShmemPtr            shared_payload_dp = kInvalidShmemPtr;
	WindowSharedPayload   *payload = nullptr;
	WindowPartitionShared *partitions = nullptr;
};

struct WindowLocalTopKBuffer {
	explicit WindowLocalTopKBuffer(YaapMemoryContext mcxt)
		: row_bytes(PgMemoryContextAllocator<uint8_t>(mcxt)),
		  str_heap(PgMemoryContextAllocator<char>(mcxt))
	{
	}

	PgVector<uint8_t> row_bytes;
	PgVector<char>    str_heap;
	uint32_t          row_count = 0;
	size_t            next_prune_at = 4096;
};

class WindowLocalSinkState final : public LocalSinkState {
public:
	explicit WindowLocalSinkState(YaapMemoryContext mcxt)
		: writers(PgMemoryContextAllocator<buffer::YaapSegmentedTdc>(mcxt)),
		  initialized(PgMemoryContextAllocator<uint8_t>(mcxt)),
		  last_used(PgMemoryContextAllocator<uint64_t>(mcxt)),
		  topk_bufs(PgMemoryContextAllocator<WindowLocalTopKBuffer>(mcxt)),
		  unordered_key_counts(mcxt)
	{
	}

	~WindowLocalSinkState() override;

	YaapShmemArea *dsa = nullptr;
	buffer::YaapBufferSharedState *budget = nullptr;
	PgVector<buffer::YaapSegmentedTdc> writers;
	PgVector<uint8_t> initialized;
	PgVector<uint64_t> last_used;
	uint64_t lru_clock = 0;
	PgVector<WindowLocalTopKBuffer> topk_bufs;
	WindowUnorderedKeyCounter unordered_key_counts;
	uint64_t unordered_null_count = 0;
	size_t topk_bucket_max_bytes = 8u * 1024u * 1024u;
	size_t topk_base_prune_thresh = 4096u;
	std::optional<buffer::YaapSpillStore> spill_store;
};

class WindowGlobalSourceState final : public GlobalSourceState {
public:
	const TupleDataLayout *layout = nullptr;
	YaapShmemPtr            layout_dp = kInvalidShmemPtr;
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
	YaapShmemPtr arena_dp = kInvalidShmemPtr;
	buffer::YaapSegmentHandle handle{};
	buffer::YaapSharedSegmentReadLease lease{};
	bool leased = false;
};

struct WindowOwnedByteArena {
	static constexpr size_t kDefaultSlabBytes = 16384;
	PgVector<PgVector<char>> slabs;
	size_t tail_used = 0;

	explicit WindowOwnedByteArena(YaapMemoryContext mcxt)
		: slabs(PgMemoryContextAllocator<PgVector<char>>(mcxt))
	{
	}

	void clear() noexcept
	{
		slabs.clear();
		tail_used = 0;
	}

	const char *Store(const char *data, uint32_t len)
	{
		if (len == 0)
			return "";
		if (slabs.empty() || tail_used + len > slabs.back().size())
		{
			const size_t cap = std::max<size_t>(kDefaultSlabBytes, len);
			PgVector<char> slab(cap, PgMemoryContextAllocator<char>(slabs.get_allocator().context()));
			slabs.push_back(std::move(slab));
			tail_used = 0;
		}
		char *dst = slabs.back().data() + tail_used;
		if (data != nullptr)
			std::memcpy(dst, data, len);
		tail_used += len;
		return dst;
	}
};

struct WindowFuncOutputCol {
	explicit WindowFuncOutputCol(YaapMemoryContext mcxt)
		: int64_vals(PgMemoryContextAllocator<int64_t>(mcxt)),
		  wide_vals(PgMemoryContextAllocator<NumericWideInt>(mcxt)),
		  double_vals(PgMemoryContextAllocator<double>(mcxt)),
		  str_vals(PgMemoryContextAllocator<std::pair<const char *, uint32_t>>(mcxt)),
		  owned_arena(mcxt),
		  nulls(PgMemoryContextAllocator<uint8_t>(mcxt))
	{
	}

	PgVector<int64_t> int64_vals;
	PgVector<NumericWideInt> wide_vals;
	PgVector<double> double_vals;
	PgVector<std::pair<const char *, uint32_t>> str_vals;
	WindowOwnedByteArena owned_arena;
	PgVector<uint8_t> nulls;

	std::pair<const char *, uint32_t> StoreOwnedBytes(const char *data, uint32_t len)
	{
		return {owned_arena.Store(data, len), len};
	}
};

struct WindowPendingSubPart {
	YaapShmemPtr arena_dp = kInvalidShmemPtr;
	YaapShmemPtr first_desc_dp = kInvalidShmemPtr;
	uint64_t    bytes = 0;
	uint32_t    rehash_depth = 0;
};

class WindowLocalSourceState final : public LocalSourceState {
public:
	explicit WindowLocalSourceState(YaapMemoryContext mcxt,
	                                YaapShmemArea *dsa,
	                                WindowSharedPayload *payload = nullptr,
	                                buffer::YaapBufferSharedState *budget = nullptr)
		: dsa_(dsa),
		  payload_(payload),
		  budget_(budget),
		  pinned_segs(PgMemoryContextAllocator<WindowPinnedSeg>(mcxt)),
		  pending_sub_parts(PgMemoryContextAllocator<WindowPendingSubPart>(mcxt)),
		  rows(PgMemoryContextAllocator<WindowRowPtr>(mcxt)),
		  func_outputs(PgMemoryContextAllocator<WindowFuncOutputCol>(mcxt)),
		  stream_chains(PgMemoryContextAllocator<std::pair<YaapShmemPtr, YaapShmemPtr>>(mcxt)) {}
	~WindowLocalSourceState() override;

	void ReleaseCurrentPartition(bool retire_segments, buffer::YaapBufferSharedState *budget);

	YaapShmemArea *dsa_ = nullptr;
	WindowSharedPayload *payload_ = nullptr;
	buffer::YaapBufferSharedState *budget_ = nullptr;
	bool holding_pinner_ = false;
	uint64_t reserved_pin_bytes_ = 0;
	uint64_t charged_working_bytes_ = 0;
	PgVector<WindowPinnedSeg> pinned_segs;
	PgVector<WindowPendingSubPart> pending_sub_parts;
	PgVector<WindowRowPtr> rows;
	PgVector<WindowFuncOutputCol> func_outputs;
	size_t emit_cursor = 0;
	bool active = false;
	bool finished = false;
	/* 2-pass O(1)-memory streaming state for oversized unordered full-partition aggs */
	bool stream_active = false;
	PgVector<std::pair<YaapShmemPtr, YaapShmemPtr>> stream_chains;
	size_t stream_chain_idx = 0;
	YaapShmemPtr stream_seg_dp = kInvalidShmemPtr;
	WindowPinnedSeg stream_seg{};
	uint32_t stream_row_idx = 0;
	std::optional<buffer::YaapSpillStore> spill_store;
};

class ExecWindow final : public ExecOperator {
public:
	ExecWindow(const TupleDataLayout *layout,
	               YaapShmemPtr layout_dp,
	               std::span<const uint16_t> partition_keys,
	               std::span<const SortKeyDesc> order_keys,
	               std::span<const WindowFuncDesc> window_funcs,
	               YaapShmemPtr shared_payload_dp = kInvalidShmemPtr,
	               uint64_t rank_limit = 0)
		: ExecOperator(ExecOperatorType::WINDOW)
		, layout_(layout)
		, layout_dp_(layout_dp)
		, partition_keys_(partition_keys.data())
		, n_partition_keys_(static_cast<uint16_t>(partition_keys.size()))
		, order_keys_(order_keys.data())
		, n_order_keys_(static_cast<uint16_t>(order_keys.size()))
		, window_funcs_(window_funcs.data())
		, n_window_funcs_(static_cast<uint16_t>(window_funcs.size()))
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
	YaapShmemPtr            layout_dp() const { return layout_dp_; }
	const uint16_t        *partition_keys() const { return partition_keys_; }
	uint16_t               n_partition_keys() const { return n_partition_keys_; }
	const SortKeyDesc     *order_keys() const { return order_keys_; }
	uint16_t               n_order_keys() const { return n_order_keys_; }
	const WindowFuncDesc  *window_funcs() const { return window_funcs_; }
	uint16_t               n_window_funcs() const { return n_window_funcs_; }
	YaapShmemPtr            shared_payload_dp() const { return shared_payload_dp_; }
	uint64_t               rank_limit() const { return rank_limit_; }

private:
	const TupleDataLayout *layout_ = nullptr;
	YaapShmemPtr            layout_dp_;
	const uint16_t        *partition_keys_ = nullptr;
	uint16_t               n_partition_keys_;
	const SortKeyDesc     *order_keys_ = nullptr;
	uint16_t               n_order_keys_;
	const WindowFuncDesc  *window_funcs_ = nullptr;
	uint16_t               n_window_funcs_;
	YaapShmemPtr            shared_payload_dp_;
	uint64_t               rank_limit_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */

#include "operators/sort_window/exec_streaming_window.hpp"
