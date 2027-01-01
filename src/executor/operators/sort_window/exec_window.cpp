#include "postgres/compat/pg_yaap_postgres.h"
#include "operators/sort_window/exec_window.hpp"
#include "operators/sort_window/window_frame.hpp"
#include "operators/sort_window/window_kernels.hpp"
#include "operators/sort_window/window_partition.hpp"
#include "operators/sort_window/window_peer_index.hpp"
#include "operators/sort_window/window_topk.hpp"

extern "C" {
#include "miscadmin.h"
#include "utils/elog.h"
}

#include "common/dsa_allocation.hpp"
#include "row_store/prefix_sort.hpp"
#include "row_store/row_copy.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "vector/pipeline_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/runtime_dsm.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

#include <algorithm>

namespace pg_yaap::pipeline {

using namespace window_detail;

WindowLocalSinkState::~WindowLocalSinkState()
{
	unordered_key_counts.Release();
	if (dsa == nullptr)
		return;
	for (size_t p = 0; p < writers.size() && p < initialized.size(); ++p)
	{
		if (initialized[p] != 0)
		{
			buffer::YaapSegmentedTdcDestroyNoThrow(dsa, budget, &writers[p]);
			initialized[p] = 0;
		}
	}
}

WindowLocalSourceState::~WindowLocalSourceState()
{
	yaap::postgres::InvokePgCleanupNoThrow([&]() {
		ReleaseCurrentPartition(false, nullptr);
		if (dsa_ != nullptr && budget_ != nullptr)
		{
			for (const auto &sp : pending_sub_parts)
			{
				for (dsa_pointer seg_dp = sp.first_desc_dp; DsaPointerIsValid(seg_dp);)
				{
					auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(dsa_, seg_dp));
					const dsa_pointer next_seg = segment != nullptr ? segment->chain_next_dp : InvalidDsaPointer;
					if (segment != nullptr)
					{
						const buffer::YaapSegmentHandle handle{
							segment->arena_id, segment->segment_id, segment->generation};
						(void) buffer::YaapSharedSegmentRetire(dsa_, budget_, sp.arena_dp, handle, true);
					}
					seg_dp = next_seg;
				}
			}
		}
	});
	pending_sub_parts.clear();
}

void
WindowLocalSourceState::ReleaseCurrentPartition(bool retire_segments, buffer::YaapBufferSharedState *budget)
{
	buffer::YaapBufferSharedState *eff_budget = budget != nullptr ? budget : budget_;
	if (stream_seg.leased)
	{
		buffer::YaapSharedSegmentReleaseRead(dsa_, stream_seg.arena_dp, &stream_seg.lease);
		stream_seg.leased = false;
		if (retire_segments && eff_budget != nullptr && DsaPointerIsValid(stream_seg.arena_dp))
			(void) buffer::YaapSharedSegmentRetire(dsa_, eff_budget, stream_seg.arena_dp, stream_seg.handle, true);
	}
	if (retire_segments && eff_budget != nullptr && dsa_ != nullptr && stream_active)
	{
		auto retire_from = [&](dsa_pointer arena_dp, dsa_pointer seg_dp) {
			for (; DsaPointerIsValid(seg_dp);)
			{
				auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(dsa_, seg_dp));
				const dsa_pointer next_seg = seg != nullptr ? seg->chain_next_dp : InvalidDsaPointer;
				if (seg != nullptr)
				{
					const buffer::YaapSegmentHandle h{seg->arena_id, seg->segment_id, seg->generation};
					(void) buffer::YaapSharedSegmentRetire(dsa_, eff_budget, arena_dp, h, true);
				}
				seg_dp = next_seg;
			}
		};
		size_t next_chain = stream_chain_idx;
		if (DsaPointerIsValid(stream_seg_dp) && stream_chain_idx < stream_chains.size())
		{
			retire_from(stream_chains[stream_chain_idx].first, stream_seg_dp);
			next_chain = stream_chain_idx + 1;
		}
		for (size_t c = next_chain; c < stream_chains.size(); ++c)
			retire_from(stream_chains[c].first, stream_chains[c].second);
	}
	stream_chains.clear();
	stream_chain_idx = 0;
	stream_seg_dp = InvalidDsaPointer;
	stream_seg = WindowPinnedSeg{};
	stream_row_idx = 0;
	stream_active = false;
	for (auto &seg : pinned_segs)
	{
		if (seg.leased)
		{
			buffer::YaapSharedSegmentReleaseRead(dsa_, seg.arena_dp, &seg.lease);
			seg.leased = false;
		}
		if (retire_segments && eff_budget != nullptr && DsaPointerIsValid(seg.arena_dp))
		{
			(void) buffer::YaapSharedSegmentRetire(dsa_, eff_budget, seg.arena_dp, seg.handle, true);
		}
	}
	PgVector<WindowPinnedSeg>(pinned_segs.get_allocator()).swap(pinned_segs);
	PgVector<WindowRowPtr>(rows.get_allocator()).swap(rows);
	PgVector<WindowFuncOutputCol>(func_outputs.get_allocator()).swap(func_outputs);
	if (charged_working_bytes_ > 0)
	{
		if (eff_budget != nullptr)
			buffer::YaapBufferReleaseExternalBytes(eff_budget, charged_working_bytes_);
		charged_working_bytes_ = 0;
	}
	emit_cursor = 0;
	active = false;
	if (holding_pinner_ && payload_ != nullptr)
	{
		if (reserved_pin_bytes_ > 0)
		{
			pg_atomic_sub_fetch_u64(&payload_->pinned_bytes, reserved_pin_bytes_);
			reserved_pin_bytes_ = 0;
		}
		pg_atomic_sub_fetch_u32(&payload_->active_pinners, 1);
		holding_pinner_ = false;
	}
}

int
ExecWindow::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		return n_partition_keys_ == 0 ? 1 : static_cast<int>(ExecutionWorkerCount(ctx));
	auto *payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (payload == nullptr || payload->partition_count <= 1)
		return 1;
	return std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)),
		static_cast<int>(payload->partition_count)));
}

static dsa_pointer
SelectWindowSegmentArena(const ExecCtx &ctx, uint32_t parts)
{
	if (ctx.control == nullptr)
		return InvalidDsaPointer;
	auto *budget = ResolveWindowBufferState(ctx);
	if (budget != nullptr && DsaPointerIsValid(ctx.control->large_shared_segment_arena_root))
	{
		auto *large_arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
			ctx.control->large_shared_segment_arena_root);
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		const uint64_t worst_tail_bytes = workers * std::max<uint64_t>(1u, parts) *
			(large_arena != nullptr ? large_arena->segment_size : (1024u * 1024u));
		if (large_arena != nullptr && worst_tail_bytes <= budget->hard_limit / 8u)
			return ctx.control->large_shared_segment_arena_root;
	}
	return ctx.control->shared_segment_arena_root;
}

void
ExecWindow::InitializeSharedSinkState(ExecCtx &ctx)
{
	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(payload_dp))
		return;

	const uint16_t n_part_keys = n_partition_keys_;
	uint32_t parts = 1;
	if (n_part_keys > 0)
	{
		parts = 64u;
		auto *budget = ResolveWindowBufferState(ctx);
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		if (budget != nullptr && budget->hard_limit > 0 && ctx.control != nullptr)
		{
			/* Bound worst-case concurrent writable tails (workers * parts * seg_bytes)
			 * to <= min(25% of hard_limit, soft_limit) while preserving 64 buckets
			 * whenever headroom allows. */
			const dsa_pointer base_arena = ctx.control->shared_segment_arena_root;
			const auto *arena = DsaPointerIsValid(base_arena)
				? buffer::YaapSharedSegmentArenaResolve(ctx.dsa, base_arena)
				: nullptr;
			const uint64_t seg_bytes = (arena != nullptr && arena->segment_size > 0)
				? static_cast<uint64_t>(arena->segment_size)
				: (256ULL * 1024ULL);
			uint64_t max_tail_bytes = budget->hard_limit / 4u;
			if (budget->soft_limit > 0 && budget->soft_limit < max_tail_bytes)
				max_tail_bytes = budget->soft_limit;
			const uint64_t denom = workers * seg_bytes;
			const uint64_t fit_parts = (denom > 0) ? (max_tail_bytes / denom) : 64u;
			while (parts > 4u && parts > fit_parts)
				parts >>= 1;
		}
	}
	payload_dp = YaapDsaAllocateZero(ctx.dsa, sizeof(WindowSharedPayload));
	auto *payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	payload->partition_count = parts;
	payload->partition_mask = parts - 1u;
	payload->finalized = false;
	pg_atomic_init_u32(&payload->next_partition, 0);
	pg_atomic_init_u32(&payload->active_pinners, 0);
	pg_atomic_init_u64(&payload->pinned_bytes, 0);
	payload->partitions_dp = YaapDsaAllocateZero(ctx.dsa, static_cast<size_t>(parts) * sizeof(WindowPartitionShared));
	payload->arena_dp = SelectWindowSegmentArena(ctx, parts);
	auto *part_arr = static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, payload->partitions_dp));
	for (uint32_t p = 0; p < parts; ++p)
		pg_atomic_init_u64(&part_arr[p].chains_head, InvalidDsaPointer);
	shared_payload_dp_ = payload_dp;
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecWindow::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = MakePgUnique<WindowGlobalSinkState>(ctx.mcxt);
	state->layout_dp = layout_dp_;
	state->layout = layout_;
	state->n_partition_keys = n_partition_keys_;
	state->partition_keys = state->n_partition_keys > 0 ? partition_keys_ : nullptr;

	state->n_order_keys = n_order_keys_;
	state->order_keys = state->n_order_keys > 0 ? order_keys_ : nullptr;

	state->n_window_funcs = n_window_funcs_;
	state->window_funcs = state->n_window_funcs > 0 ? window_funcs_ : nullptr;

	state->rank_limit = rank_limit_;
	state->use_local_topk = (state->rank_limit > 0 &&
		state->n_window_funcs == 1 &&
		state->window_funcs != nullptr &&
		(state->window_funcs[0].kind == WindowFuncKind::ROW_NUMBER ||
		 (state->n_order_keys > 0 &&
		  (state->window_funcs[0].kind == WindowFuncKind::RANK ||
		   state->window_funcs[0].kind == WindowFuncKind::DENSE_RANK))));

	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		YAAP_ERROR("pg_yaap: window shared payload not initialized");
	state->shared_payload_dp = payload_dp;
	state->payload = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	state->partitions = static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, state->payload->partitions_dp));
	return state;
}

std::unique_ptr<LocalSinkState>
ExecWindow::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<WindowGlobalSinkState &>(gstate);
	auto local = MakePgUnique<WindowLocalSinkState>(ctx.mcxt, ctx.mcxt);
	local->dsa = ctx.dsa;
	local->budget = ResolveWindowBufferState(ctx);
	const uint32_t nparts = global.payload->partition_count;
	local->writers.resize(nparts);
	local->initialized.assign(nparts, 0);
	local->last_used.assign(nparts, 0);
	if (global.use_local_topk)
	{
		local->topk_bufs.reserve(nparts);
		for (uint32_t i = 0; i < nparts; ++i)
			local->topk_bufs.emplace_back(ctx.mcxt);
		const uint64_t workers = std::max<uint64_t>(1u, ExecutionWorkerCount(ctx));
		const uint64_t hard = (local->budget != nullptr && local->budget->hard_limit > 0)
			? local->budget->hard_limit
			: (256ULL * 1024ULL * 1024ULL);
		const uint64_t per_bucket_cap =
			hard / (workers * std::max<uint64_t>(1u, nparts) * 4u);
		local->topk_bucket_max_bytes = static_cast<size_t>(
			std::clamp<uint64_t>(per_bucket_cap, 64ULL * 1024ULL, 8ULL * 1024ULL * 1024ULL));
		const size_t row_w = std::max<size_t>(
			16u, global.layout != nullptr ? global.layout->row_width : 32u);
		const size_t budget_rows = std::max<size_t>(256u, local->topk_bucket_max_bytes / row_w);
		const size_t rank_thresh = std::max<size_t>(
			256u, static_cast<size_t>(std::min<uint64_t>(global.rank_limit, 4096u)) * 16u);
		local->topk_base_prune_thresh = std::min<size_t>(rank_thresh, budget_rows);
		for (auto &b : local->topk_bufs)
			b.next_prune_at = local->topk_base_prune_thresh;
	}
	return local;
}

SinkResultType
ExecWindow::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &global = static_cast<WindowGlobalSinkState &>(input.global_state);
	auto &local = static_cast<WindowLocalSinkState &>(input.local_state);
	const TupleDataLayout *layout = global.layout;
	if (layout == nullptr)
		YAAP_ERROR("pg_yaap: window layout missing during sink");
	const dsa_pointer arena_dp =
		(global.payload != nullptr && DsaPointerIsValid(global.payload->arena_dp))
			? global.payload->arena_dp
			: (ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer);
	if (!DsaPointerIsValid(arena_dp))
		YAAP_ERROR("pg_yaap: window requires shared segment arena");
	auto *budget = ResolveWindowBufferState(ctx);
	local.dsa = ctx.dsa;
	local.budget = budget;
	const uint32_t mask = global.payload->partition_mask;

	if (global.use_local_topk)
	{
		const WindowFuncKind wf_kind = global.window_funcs[0].kind;
		/*
		 * Fast path for unordered ROW_NUMBER() OVER (PARTITION BY single_fixed_key) <= K
		 * (the dominant shape from decorrelated unordered LATERAL ... LIMIT K):
		 * track per-key counts in O(1) and skip already-full partitions without
		 * scattering or sorting rejected rows.
		 */
		if (global.n_order_keys == 0 &&
			wf_kind == WindowFuncKind::ROW_NUMBER &&
			global.n_partition_keys == 1)
		{
			const TdcColumnDesc &pk_col = layout->columns[global.partition_keys[0]];
			const bool fixed_key =
				pk_col.kind == TdcColumnKind::UINT8 ||
				pk_col.kind == TdcColumnKind::INT16 ||
				pk_col.kind == TdcColumnKind::INT32 ||
				pk_col.kind == TdcColumnKind::UINT32 ||
				pk_col.kind == TdcColumnKind::INT64;
			if (fixed_key)
			{
				const uint16_t pk_slot = pk_col.src_col_idx;
				auto *local_spill = EnsureWindowSpillStore(ctx, local.spill_store);
				uint16_t i = 0;
				for (; i < in.count; ++i)
				{
					if (PipelineCancelRequestedEvery(ctx, i))
						return SinkResultType::FINISHED;
					if (in.is_null(pk_slot, i))
					{
						if (local.unordered_null_count >= global.rank_limit)
							continue;
						++local.unordered_null_count;
					}
					else
					{
						uint64_t key_bits = 0;
						switch (pk_col.kind)
						{
							case TdcColumnKind::UINT8:
								key_bits = static_cast<uint64_t>(in.get_uint8(pk_slot, i));
								break;
							case TdcColumnKind::INT16:
								key_bits = static_cast<uint64_t>(static_cast<uint16_t>(in.get_int16(pk_slot, i)));
								break;
							case TdcColumnKind::INT32:
								key_bits = static_cast<uint64_t>(static_cast<uint32_t>(in.get_int32(pk_slot, i)));
								break;
							case TdcColumnKind::UINT32:
								key_bits = static_cast<uint64_t>(in.get_uint32(pk_slot, i));
								break;
							case TdcColumnKind::INT64:
								key_bits = static_cast<uint64_t>(in.get_int64(pk_slot, i));
								break;
							default:
								break;
						}
						if (!local.unordered_key_counts.TryAdmit(key_bits, global.rank_limit, budget))
							continue;
					}
					const uint32_t part = static_cast<uint32_t>(
						HashChunkPartitionKeys(layout, global.partition_keys, 1, in, i) & mask);
					const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, i);
					EnsureWindowWriterInitialized(ctx, global, local, part, arena_dp, heap);
					TupleDataCollection *store = nullptr;
					uint8_t *row = nullptr;
					AcquireWindowTdcAppendSlot(ctx, budget, local, part, heap, &store, &row, local_spill);
					Scatter(layout, store, row, in, i);
				}
				return SinkResultType::NEED_MORE_INPUT;
			}
		}
		const size_t base_prune_thresh = local.topk_base_prune_thresh;
		const size_t bucket_cap_bytes = local.topk_bucket_max_bytes;
		for (uint16_t i = 0; i < in.count; ++i)
		{
			if (PipelineCancelRequestedEvery(ctx, i))
				return SinkResultType::FINISHED;
			const uint32_t part = (global.n_partition_keys == 0)
				? 0u
				: static_cast<uint32_t>(HashChunkPartitionKeys(
					layout, global.partition_keys, global.n_partition_keys, in, i) & mask);
			auto &buf = local.topk_bufs[part];
			const uint32_t row_str_bytes = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, i);
			if (buf.row_count > 0 &&
			    buf.str_heap.size() + static_cast<size_t>(row_str_bytes) > UINT32_MAX - 1024ULL)
			{
				PruneLocalTopKBuffer(layout, global.partition_keys, global.n_partition_keys,
					global.order_keys, global.n_order_keys, wf_kind, global.rank_limit, buf);
				if (buf.str_heap.size() + static_cast<size_t>(row_str_bytes) > UINT32_MAX - 1024ULL)
				{
					FlushLocalTopKBufferToWriter(ctx, global, local, part, arena_dp, budget);
					buf.next_prune_at = base_prune_thresh;
				}
			}
			ScatterChunkRowToLocalBuffer(layout, in, i, buf);
			if (buf.row_count >= buf.next_prune_at ||
			    buf.row_bytes.size() + buf.str_heap.size() >= bucket_cap_bytes)
			{
				PruneLocalTopKBuffer(layout, global.partition_keys, global.n_partition_keys,
					global.order_keys, global.n_order_keys, wf_kind, global.rank_limit, buf);
				if (buf.row_bytes.size() + buf.str_heap.size() >= bucket_cap_bytes)
				{
					FlushLocalTopKBufferToWriter(ctx, global, local, part, arena_dp, budget);
					buf.next_prune_at = base_prune_thresh;
				}
			}
		}
		return SinkResultType::NEED_MORE_INPUT;
	}

	for (uint16_t i = 0; i < in.count; ++i)
	{
		if (PipelineCancelRequestedEvery(ctx, i))
			return SinkResultType::FINISHED;
		const uint32_t part = (global.n_partition_keys == 0)
			? 0u
			: static_cast<uint32_t>(HashChunkPartitionKeys(
				layout, global.partition_keys, global.n_partition_keys, in, i) & mask);

		const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(layout, in, i);
		EnsureWindowWriterInitialized(ctx, global, local, part, arena_dp, heap);
		TupleDataCollection *store = nullptr;
		uint8_t *row = nullptr;
		AcquireWindowTdcAppendSlot(ctx, budget, local, part, heap, &store, &row,
			EnsureWindowSpillStore(ctx, local.spill_store));
		Scatter(layout, store, row, in, i);
	}
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecWindow::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (input.local_state == nullptr)
		return SinkCombineResultType::FINISHED;
	auto &global = static_cast<WindowGlobalSinkState &>(input.global_state);
	auto &local = static_cast<WindowLocalSinkState &>(*input.local_state);
	local.unordered_key_counts.Release();
	const uint32_t nparts = global.payload->partition_count;
	const dsa_pointer arena_dp =
		(global.payload != nullptr && DsaPointerIsValid(global.payload->arena_dp))
			? global.payload->arena_dp
			: (ctx.control != nullptr ? ctx.control->shared_segment_arena_root : InvalidDsaPointer);
	auto *budget = ResolveWindowBufferState(ctx);
	for (uint32_t p = 0; p < nparts; ++p)
	{
		if (global.use_local_topk && p < local.topk_bufs.size() && local.topk_bufs[p].row_count > 0)
		{
			PruneLocalTopKBuffer(global.layout, global.partition_keys, global.n_partition_keys,
				global.order_keys, global.n_order_keys, global.window_funcs[0].kind,
				global.rank_limit, local.topk_bufs[p]);
			FlushLocalTopKBufferToWriter(ctx, global, local, p, arena_dp, budget);
		}
		if (!local.initialized[p])
			continue;
		auto &writer = local.writers[p];
		(void) buffer::YaapSegmentedTdcSpillChain(
			ctx.dsa, budget, &writer,
			ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr,
			ctx.mcxt, "win", /*force=*/false,
			/*stop_when_under_soft_limit=*/false,
			EnsureWindowSpillStore(ctx, local.spill_store),
			/*seal_active=*/true);
		const dsa_pointer node_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(WindowChainNode));
		});
		auto *node = static_cast<WindowChainNode *>(dsa_get_address(ctx.dsa, node_dp));
		node->data_desc = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSegmentedTdcPublishDesc(ctx.dsa, writer);
		});
		uint64_t head = pg_atomic_read_u64(&global.partitions[p].chains_head);
		do { node->next = static_cast<dsa_pointer>(head); }
		while (!pg_yaap_atomic_compare_exchange_u64(&global.partitions[p].chains_head, &head, node_dp));
		local.initialized[p] = 0;
	}
	PgVector<WindowLocalTopKBuffer>(local.topk_bufs.get_allocator()).swap(local.topk_bufs);
	if (local.spill_store)
		local.spill_store->Close();
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecWindow::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	(void) ctx;
	auto &global = static_cast<WindowGlobalSinkState &>(gstate);
	if (global.payload != nullptr)
		global.payload->finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecWindow::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<WindowGlobalSourceState>(ctx.mcxt);
	state->layout = layout_;
	state->layout_dp = layout_dp_;
	state->n_partition_keys = n_partition_keys_;
	state->partition_keys = state->n_partition_keys > 0 ? partition_keys_ : nullptr;

	state->n_order_keys = n_order_keys_;
	state->order_keys = state->n_order_keys > 0 ? order_keys_ : nullptr;

	state->n_window_funcs = n_window_funcs_;
	state->window_funcs = state->n_window_funcs > 0 ? window_funcs_ : nullptr;

	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_ : LoadSharedPayloadFromDescriptor(this);
	state->payload = DsaPointerIsValid(payload_dp)
		? static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp)) : nullptr;
	state->partitions = (state->payload != nullptr && DsaPointerIsValid(state->payload->partitions_dp))
		? static_cast<WindowPartitionShared *>(dsa_get_address(ctx.dsa, state->payload->partitions_dp)) : nullptr;

	if (state->layout == nullptr || state->payload == nullptr || state->partitions == nullptr)
		YAAP_ERROR("pg_yaap: window source state not initialized");
	return state;
}

std::unique_ptr<LocalSourceState>
ExecWindow::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	auto &global = static_cast<WindowGlobalSourceState &>(gstate);
	return MakePgUnique<WindowLocalSourceState>(
		ctx.mcxt, ctx.mcxt, ctx.dsa, global.payload, ResolveWindowBufferState(ctx));
}

/* Write precomputed window function outputs for row `idx` into `out[dst_row]`. */
static void
WriteWindowFuncOutputs(PipelineChunk &out,
                       uint16_t dst_row,
                       const WindowGlobalSourceState &global,
                       const PgVector<WindowFuncOutputCol> &func_outputs,
                       size_t idx)
{
	for (uint16_t w = 0; w < global.n_window_funcs; ++w)
	{
		const WindowFuncDesc &wf = global.window_funcs[w];
		const auto &fo = func_outputs[w];
		const uint16_t slot = wf.out_chunk_slot;
		if (dst_row == 0)
		{
			out.ensure_column(slot, wf.out_storage_phys);
			/* A new output chunk: no special value until a row writes one. */
			if (wf.out_is_decimal != 0)
				out.clear_dec_special_bit(slot);
		}
		const uint8_t is_null = fo.nulls[idx];
		out.set_row_null(slot, dst_row, is_null != 0);
		const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
		if (is_null)
		{
			if (out_bank == yaap::core::PhysicalType::INT128)
				out.int128_col(slot)[dst_row] = WideIntFromInt64(0);
			else if (out_bank == yaap::core::PhysicalType::STRING)
				out.string_col(slot)[dst_row] = VecStringRef::MakeEmpty();
			continue;
		}
		if (wf.out_is_decimal != 0 &&
			(out_bank == yaap::core::PhysicalType::INT128 ||
			 out_bank == yaap::core::PhysicalType::INT64) &&
			yaap::core::IsDecimalSpecial(fo.wide_vals[idx]))
			out.set_dec_may_have_special(slot);
		switch (out_bank)
		{
			case yaap::core::PhysicalType::INT8:
				out.uint8_col(slot)[dst_row] = static_cast<uint8_t>(fo.int64_vals[idx]);
				break;
			case yaap::core::PhysicalType::INT16:
				out.int16_col(slot)[dst_row] = static_cast<int16_t>(fo.int64_vals[idx]);
				break;
			case yaap::core::PhysicalType::INT32:
				out.int32_col(slot)[dst_row] = static_cast<int32_t>(fo.int64_vals[idx]);
				break;
			case yaap::core::PhysicalType::UINT32:
				out.uint32_col(slot)[dst_row] = static_cast<uint32_t>(fo.int64_vals[idx]);
				break;
			case yaap::core::PhysicalType::INT64:
				out.int64_col(slot)[dst_row] = (wf.out_is_decimal != 0)
					? WindowDecimalTo64(fo.wide_vals[idx])
					: fo.int64_vals[idx];
				break;
			case yaap::core::PhysicalType::INT128:
				out.int128_col(slot)[dst_row] = (wf.out_is_decimal != 0)
					? WindowDecimal128(fo.wide_vals[idx])
					: fo.wide_vals[idx];
				break;
			case yaap::core::PhysicalType::FLOAT32:
				out.float32_col(slot)[dst_row] = static_cast<float>(fo.double_vals[idx]);
				break;
			case yaap::core::PhysicalType::FLOAT64:
				out.double_col(slot)[dst_row] = fo.double_vals[idx];
				break;
			case yaap::core::PhysicalType::STRING:
			{
				const auto &sv = fo.str_vals[idx];
				out.string_col(slot)[dst_row] = out.store_column_string_bytes(slot, sv.first, sv.second);
				break;
			}
			default:
				out.int64_col(slot)[dst_row] = fo.int64_vals[idx];
				break;
		}
	}
}

enum class UnorderedStreamResult : uint8_t {
	kIneligible,
	kEmpty,
	kStarted,
	kCanceled,
};

/*
 * 2-pass O(1)-memory streaming evaluator for an oversized unordered
 * full-partition aggregate (e.g. MAX(x) OVER () or MAX(x) OVER (PARTITION BY p)
 * with a single huge partition exceeding memory_limit).
 *
 * Pass 1 scans `input_chains` one leased segment at a time, verifies all rows
 * share row 0's partition key (when `n_partition_keys > 0`), gathers batches
 * into a scratch chunk, and reuses `AccumulateStreamingAggRow` /
 * `FinalizeStreamingAggToOutputCol` to compute each window function's scalar
 * result into `local.func_outputs` (size 1 per function).
 */
static UnorderedStreamResult
TryStartUnorderedFullPartStream(
	ExecCtx &ctx,
	const WindowGlobalSourceState &global,
	WindowLocalSourceState &local,
	const PgVector<std::pair<dsa_pointer, dsa_pointer>> &input_chains)
{
	if (global.n_order_keys != 0 || global.layout == nullptr)
		return UnorderedStreamResult::kIneligible;

	for (uint16_t w = 0; w < global.n_window_funcs; ++w)
	{
		const WindowFuncDesc &wf = global.window_funcs[w];
		if (wf.frame_exclude != WindowFrameExcludeDesc::NO_OTHERS ||
		    wf.frame_start != WindowFrameBoundDesc::UNBOUNDED_PRECEDING ||
		    (wf.frame_end != WindowFrameBoundDesc::UNBOUNDED_FOLLOWING &&
		     wf.frame_end != WindowFrameBoundDesc::CURRENT_ROW))
			return UnorderedStreamResult::kIneligible;
		const auto out_bank = yaap::core::CanonicalBankType(wf.out_storage_phys);
		switch (wf.kind)
		{
			case WindowFuncKind::COUNT:
			case WindowFuncKind::MIN:
			case WindowFuncKind::MAX:
				break;
			case WindowFuncKind::SUM:
			case WindowFuncKind::AVG:
				/* VarNumeric SUM/AVG (STRING bank) requires EvalVarNumericStatAgg */
				if (out_bank == yaap::core::PhysicalType::STRING)
					return UnorderedStreamResult::kIneligible;
				break;
			default:
				return UnorderedStreamResult::kIneligible;
		}
	}

	const TupleDataLayout *layout = global.layout;
	PgVector<StreamingWinFuncState> accs{PgMemoryContextAllocator<StreamingWinFuncState>(ctx.mcxt)};
	accs.reserve(global.n_window_funcs);
	for (uint16_t w = 0; w < global.n_window_funcs; ++w)
		accs.emplace_back(ctx.mcxt);

	auto scratch = MakePgDataChunk(ctx.mcxt);
	auto flush_scratch = [&]() {
		for (uint16_t r = 0; r < scratch->count; ++r)
		{
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
				AccumulateStreamingAggRow(layout, global.window_funcs[w], *scratch, r, accs[w]);
		}
		scratch->reset();
	};

	/* Saved copy of row 0 for partition-key homogeneity verification when n_partition_keys > 0. */
	PgVector<uint64_t> first_row_buf{PgMemoryContextAllocator<uint64_t>(ctx.mcxt)};
	const TupleDataCollection *first_row_tdc = nullptr;
	const uint8_t *first_row_ptr = nullptr;
	uint64_t total_rows = 0;

	auto *spill_ptr = EnsureWindowSpillStore(ctx, local.spill_store);
	for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
	{
		for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
		{
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			if (PipelineCancelRequested(ctx))
				return UnorderedStreamResult::kCanceled;

			auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, seg_dp));
			const dsa_pointer next_seg = seg != nullptr ? seg->chain_next_dp : InvalidDsaPointer;
			if (seg != nullptr)
			{
				buffer::YaapSharedSegmentReadLease lease{};
				AcquireWindowSegmentRead(ctx, in_arena_dp, seg, &lease, spill_ptr);
				struct LeaseGuard {
					dsa_area *dsa;
					dsa_pointer arena_dp;
					buffer::YaapSharedSegmentReadLease *lease;
					~LeaseGuard() { buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, lease); }
				} guard{ctx.dsa, in_arena_dp, &lease};

				const auto *store = static_cast<const TupleDataCollection *>(lease.data);
				const uint32_t seg_rows = pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&store->row_count));
				const char *seg_heap = reinterpret_cast<const char *>(
					TupleDataCollectionHeapConst(store));

				for (uint32_t r = 0; r < seg_rows; ++r)
				{
					const uint8_t *row_ptr = TupleDataCollectionGetRowConst(store, r);
					if (global.n_partition_keys > 0)
					{
						if (first_row_ptr == nullptr)
						{
							uint32_t heap_need = 0;
							for (uint16_t c = 0; c < layout->column_count; ++c)
							{
								if (layout->columns[c].kind != TdcColumnKind::STRING_REF ||
								    TupleDataLayoutColumnIsNull(layout, row_ptr, c))
									continue;
								TdcStringRef ref{};
								std::memcpy(&ref, row_ptr + layout->columns[c].offset, sizeof(ref));
								if (!TdcStringRefIsInline(ref))
									heap_need += ref.len;
							}
							const uint32_t heap_cap = heap_need + 64u;
							const size_t alloc_bytes =
								TupleDataCollectionAllocSize(1u, layout->row_width, heap_cap);
							first_row_buf.assign((alloc_bytes + 7u) / 8u, 0u);
							auto *dst_tdc = reinterpret_cast<TupleDataCollection *>(first_row_buf.data());
							TupleDataCollectionInit(dst_tdc, 1u, layout->row_width,
							                        global.layout_dp, heap_cap);
							uint8_t *dst_row = TupleDataCollectionGetRow(dst_tdc, 0u);
							CopyRowWithHeap(layout, seg_heap, row_ptr, dst_tdc, dst_row,
							                "window stream first-row");
							pg_atomic_write_u32(&dst_tdc->row_count, 1u);
							first_row_tdc = dst_tdc;
							first_row_ptr = dst_row;
						}
						else if (!SameKeyColumns(layout, global.partition_keys, global.n_partition_keys,
						                         WindowRowPtr{first_row_tdc, first_row_ptr, 0u},
						                         WindowRowPtr{store, row_ptr, 0u}))
						{
							/* Multiple distinct partition keys collided in this bucket. */
							return UnorderedStreamResult::kIneligible;
						}
					}

					if (scratch->count >= PIPELINE_DEFAULT_CHUNK_SIZE ||
					    (scratch->count > 0 && scratch->string_budget_reached()))
						flush_scratch();
					const uint16_t dst_row = scratch->count++;
					Gather(layout, store, row_ptr, *scratch, dst_row);
					++total_rows;
				}
			}
			seg_dp = next_seg;
		}
	}
	if (scratch->count > 0)
		flush_scratch();

	if (total_rows == 0)
		return UnorderedStreamResult::kEmpty;

	/* Finalize the single scalar result per window function into local.func_outputs[w][0]. */
	while (local.func_outputs.size() > global.n_window_funcs)
		local.func_outputs.pop_back();
	local.func_outputs.reserve(global.n_window_funcs);
	while (local.func_outputs.size() < global.n_window_funcs)
		local.func_outputs.emplace_back(ctx.mcxt);

	for (uint16_t w = 0; w < global.n_window_funcs; ++w)
		FinalizeStreamingAggToOutputCol(global.window_funcs[w], accs[w], local.func_outputs[w]);

	local.stream_chains.assign(input_chains.begin(), input_chains.end());
	local.stream_chain_idx = 0;
	local.stream_seg_dp = InvalidDsaPointer;
	local.stream_seg = WindowPinnedSeg{};
	local.stream_row_idx = 0;
	local.stream_active = true;
	local.active = true;
	return UnorderedStreamResult::kStarted;
}

SourceResultType
ExecWindow::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<WindowGlobalSourceState &>(input.global_state);
	auto &local = static_cast<WindowLocalSourceState &>(input.local_state);
	out.reset();
	if (local.finished || !global.payload->finalized)
		return SourceResultType::FINISHED;

	auto *budget = ResolveWindowBufferState(ctx);
	const TupleDataLayout *layout = global.layout;

	uint32_t loop_iter = 0;
	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		if (PipelineCancelRequestedEvery(ctx, loop_iter++))
			break;

		if (!local.active)
		{
			PgVector<std::pair<dsa_pointer, dsa_pointer>> input_chains;
			uint64_t part_bytes = 0;
			uint32_t rehash_depth = 0;

			if (!local.pending_sub_parts.empty())
			{
				const WindowPendingSubPart sp = local.pending_sub_parts.back();
				local.pending_sub_parts.pop_back();
				input_chains.emplace_back(sp.arena_dp, sp.first_desc_dp);
				part_bytes = sp.bytes;
				rehash_depth = sp.rehash_depth;
			}
			else
			{
				const uint32_t part = pg_atomic_fetch_add_u32(&global.payload->next_partition, 1);
				if (part >= global.payload->partition_count)
				{
					local.finished = true;
					break;
				}
				const dsa_pointer chains_head = static_cast<dsa_pointer>(
					pg_atomic_read_u64(&global.partitions[part].chains_head));
				if (!DsaPointerIsValid(chains_head))
					continue;
				/* Collect chain nodes in FIFO publication order (FinishLocalSink
				 * prepends onto chains_head in LIFO order). */
				PgVector<const WindowChainNode *> chain_nodes;
				for (dsa_pointer ndp = chains_head; DsaPointerIsValid(ndp);)
				{
					const auto *node = static_cast<const WindowChainNode *>(dsa_get_address(ctx.dsa, ndp));
					chain_nodes.push_back(node);
					ndp = node->next;
				}
				for (auto it = chain_nodes.rbegin(); it != chain_nodes.rend(); ++it)
				{
					const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, (*it)->data_desc);
					if (desc != nullptr && DsaPointerIsValid(desc->first_desc_dp))
					{
						input_chains.emplace_back(desc->arena_dp, desc->first_desc_dp);
						for (dsa_pointer sdp = desc->first_desc_dp; DsaPointerIsValid(sdp);)
						{
							auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, sdp));
							part_bytes += seg->capacity;
							sdp = seg->chain_next_dp;
						}
					}
				}
				if (input_chains.empty())
					continue;
			}
			local.ReleaseCurrentPartition(false, nullptr);

			uint64_t per_row_working_bytes = sizeof(WindowRowPtr);
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				const auto bank = yaap::core::CanonicalBankType(
					global.window_funcs[w].out_storage_phys);
				const bool is_dec = (bank == yaap::core::PhysicalType::INT128 ||
									 (bank == yaap::core::PhysicalType::INT64 &&
									  global.window_funcs[w].out_is_decimal != 0));
				per_row_working_bytes += 1u; /* nulls */
				if (bank == yaap::core::PhysicalType::STRING)
					per_row_working_bytes += sizeof(std::pair<const char *, uint32_t>);
				else if (is_dec)
					per_row_working_bytes += sizeof(NumericWideInt);
				else
					per_row_working_bytes += sizeof(int64_t);
			}
			const uint64_t est_rows_in_part = part_bytes /
				std::max<uint64_t>(8u, layout != nullptr ? layout->row_width : 16u);
			const uint64_t est_total_part_bytes =
				part_bytes + est_rows_in_part * per_row_working_bytes;

			/* If an oversized hash bucket exceeds 3/4 of the hard memory limit
			 * (e.g. multiple partition keys hash-colliding into one bucket),
			 * stream-repartition it one segment at a time using an independent
			 * hash seed so each sub-bucket fits cleanly in memory. */
			if (budget != nullptr && global.n_partition_keys > 0 &&
				rehash_depth < 3u &&
				est_total_part_bytes > (budget->hard_limit * 3u) / 4u)
			{
				PgVector<WindowPendingSubPart> split_parts;
				RepartitionOversizedWindowBucket(
					ctx, global, local, input_chains, rehash_depth, split_parts);
				if (split_parts.size() > 1u)
				{
					for (auto it = split_parts.rbegin(); it != split_parts.rend(); ++it)
						local.pending_sub_parts.push_back(*it);
					continue;
				}
				if (split_parts.size() == 1u)
				{
					input_chains.clear();
					input_chains.emplace_back(split_parts[0].arena_dp, split_parts[0].first_desc_dp);
					part_bytes = split_parts[0].bytes;
					rehash_depth = split_parts[0].rehash_depth;
				}
				else
				{
					continue;
				}
			}

			const uint64_t final_est_rows = part_bytes /
				std::max<uint64_t>(8u, layout != nullptr ? layout->row_width : 16u);
			uint64_t final_est_bytes =
				part_bytes + final_est_rows * per_row_working_bytes;

			/* Before failing fast on the rough part_bytes / row_width estimate
			 * (which badly overcounts rows for wide STRING_REF payloads whose
			 * heap bytes are excluded from layout->row_width), compute the exact
			 * row count across input_chains one segment at a time. */
			if (budget != nullptr && final_est_bytes > budget->hard_limit &&
				part_bytes <= budget->hard_limit)
			{
				uint64_t exact_rows = 0;
				auto *spill_ptr = EnsureWindowSpillStore(ctx, local.spill_store);
				for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
				{
					for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
					{
						auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
							dsa_get_address(ctx.dsa, seg_dp));
						const dsa_pointer next_seg = seg != nullptr ? seg->chain_next_dp : InvalidDsaPointer;
						if (seg != nullptr)
						{
							buffer::YaapSharedSegmentReadLease lease{};
							AcquireWindowSegmentRead(ctx, in_arena_dp, seg, &lease, spill_ptr);
							const auto *store = static_cast<const TupleDataCollection *>(lease.data);
							exact_rows += pg_atomic_read_u32(
								const_cast<pg_atomic_uint32 *>(&store->row_count));
							buffer::YaapSharedSegmentReleaseRead(ctx.dsa, in_arena_dp, &lease);
						}
						seg_dp = next_seg;
					}
				}
				final_est_bytes = part_bytes + exact_rows * per_row_working_bytes;
			}

			/* Oversized single partition exceeding hard memory_limit: try the
			 * 2-pass O(1)-memory streaming path for unordered full-partition
			 * aggregates (e.g. MAX(x) OVER () or MAX(x) OVER (PARTITION BY p))
			 * before failing fast with ERRCODE_OUT_OF_MEMORY. */
			if (budget != nullptr && final_est_bytes > budget->hard_limit)
			{
				const UnorderedStreamResult stream_res =
					TryStartUnorderedFullPartStream(ctx, global, local, input_chains);
				if (stream_res == UnorderedStreamResult::kCanceled)
					return SourceResultType::FINISHED;
				if (stream_res == UnorderedStreamResult::kStarted)
					continue;
				if (stream_res == UnorderedStreamResult::kEmpty)
				{
					for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
					{
						for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
						{
							auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
								dsa_get_address(ctx.dsa, seg_dp));
							const dsa_pointer next_seg = seg != nullptr ? seg->chain_next_dp : InvalidDsaPointer;
							if (seg != nullptr)
							{
								const buffer::YaapSegmentHandle handle{
									seg->arena_id, seg->segment_id, seg->generation};
								(void) buffer::YaapSharedSegmentRetire(ctx.dsa, budget, in_arena_dp, handle, true);
							}
							seg_dp = next_seg;
						}
					}
					continue;
				}
				for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
				{
					for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
					{
						auto *seg = static_cast<buffer::YaapSharedSegmentDesc *>(
							dsa_get_address(ctx.dsa, seg_dp));
						const dsa_pointer next_seg = seg != nullptr ? seg->chain_next_dp : InvalidDsaPointer;
						if (seg != nullptr)
						{
							const buffer::YaapSegmentHandle handle{
								seg->arena_id, seg->segment_id, seg->generation};
							(void) buffer::YaapSharedSegmentRetire(ctx.dsa, budget, in_arena_dp, handle, true);
						}
						seg_dp = next_seg;
					}
				}
				YAAP_ERROR_CODE(ERRCODE_OUT_OF_MEMORY,
				                "pg_yaap: window partition (%llu bytes) exceeds memory_limit (%llu bytes)",
				                static_cast<unsigned long long>(final_est_bytes),
				                static_cast<unsigned long long>(budget->hard_limit));
			}

			const uint64_t pin_cap = (budget != nullptr && budget->soft_limit > 0)
				? (budget->soft_limit / 2u) : UINT64_MAX;
			/* Dead peers trigger PipelineCancelRequested within <=1s; cap sleeps
			 * at 5 min as a backstop so a live slow partition is not aborted early. */
			static constexpr uint32_t kMaxWindowPinnerWaitAttempts = 600000u;
			uint32_t pinner_wait_attempts = 0;
			for (;;)
			{
				const uint32_t cur_pinners = pg_atomic_read_u32(&global.payload->active_pinners);
				if (cur_pinners == 0)
				{
					uint32_t expected_pinners = 0;
					if (pg_atomic_compare_exchange_u32(&global.payload->active_pinners,
						&expected_pinners, 1u))
					{
						pg_atomic_add_fetch_u64(&global.payload->pinned_bytes, final_est_bytes);
						local.holding_pinner_ = true;
						local.reserved_pin_bytes_ = final_est_bytes;
						break;
					}
					continue;
				}
				const uint64_t cur_pinned = pg_atomic_read_u64(&global.payload->pinned_bytes);
				const bool under_pressure = budget != nullptr && buffer::YaapBufferOverSoftLimit(budget);
				if (!under_pressure && cur_pinned + final_est_bytes <= pin_cap)
				{
					uint64_t expected_bytes = cur_pinned;
					if (pg_yaap_atomic_compare_exchange_u64(&global.payload->pinned_bytes,
						&expected_bytes, cur_pinned + final_est_bytes))
					{
						pg_atomic_add_fetch_u32(&global.payload->active_pinners, 1);
						local.holding_pinner_ = true;
						local.reserved_pin_bytes_ = final_est_bytes;
						break;
					}
					continue;
				}
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				if (PipelineCancelRequested(ctx))
					return SourceResultType::FINISHED;
				if (++pinner_wait_attempts >= kMaxWindowPinnerWaitAttempts)
					YAAP_ERROR("pg_yaap: timed out waiting for window pinner admission");
				ctx.PollLeaderWork();
				pg_usleep(500L);
			}

			uint32_t seq = 0;
			for (const auto &[in_arena_dp, first_seg_dp] : input_chains)
			{
				for (dsa_pointer seg_dp = first_seg_dp; DsaPointerIsValid(seg_dp);)
				{
					auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(ctx.dsa, seg_dp));
					const dsa_pointer next_seg = segment->chain_next_dp;
					WindowPinnedSeg ps{};
					ps.arena_dp = in_arena_dp;
					ps.handle = buffer::YaapSegmentHandle{segment->arena_id, segment->segment_id, segment->generation};
					AcquireWindowSegmentRead(ctx, in_arena_dp, segment, &ps.lease,
						EnsureWindowSpillStore(ctx, local.spill_store));
					ps.leased = true;
					const auto *store = static_cast<const TupleDataCollection *>(ps.lease.data);
					const uint32_t nrows = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
					local.rows.reserve(local.rows.size() + nrows);
					for (uint32_t r = 0; r < nrows; ++r)
					{
						local.rows.push_back(WindowRowPtr{store, TupleDataCollectionGetRowConst(store, r), seq++});
					}
					local.pinned_segs.push_back(ps);
					seg_dp = next_seg;
				}
			}

			if (local.rows.empty())
			{
				local.ReleaseCurrentPartition(true, budget);
				continue;
			}

			/* Sort partition by (partition_keys ASC, order_keys [asc/desc, nulls_first]) via PrefixSort */
			if (global.n_partition_keys > 0 || global.n_order_keys > 0)
			{
				static_assert(sizeof(WindowRowPtr) == sizeof(PrefixSortRowSlice),
				              "WindowRowPtr must match PrefixSortRowSlice size");
				static_assert(offsetof(WindowRowPtr, tdc) == offsetof(PrefixSortRowSlice, tdc) &&
				              offsetof(WindowRowPtr, row) == offsetof(PrefixSortRowSlice, row) &&
				              offsetof(WindowRowPtr, seq) == offsetof(PrefixSortRowSlice, seq),
				              "WindowRowPtr layout must match PrefixSortRowSlice");
				PgVector<SortKeyDesc> combined_keys;
				combined_keys.reserve(static_cast<size_t>(global.n_partition_keys) + global.n_order_keys);
				for (uint16_t k = 0; k < global.n_partition_keys; ++k)
					combined_keys.push_back(SortKeyDesc{0u, global.partition_keys[k], true, false, 0});
				for (uint16_t k = 0; k < global.n_order_keys; ++k)
					combined_keys.push_back(global.order_keys[k]);
				PrefixSortRowSlices(layout,
				                    combined_keys.data(),
				                    static_cast<uint16_t>(combined_keys.size()),
				                    reinterpret_cast<PrefixSortRowSlice *>(local.rows.data()),
				                    local.rows.size());
			}

			/* Allocate window function output arrays and charge working buffers */
			const size_t nrows = local.rows.size();
			const uint64_t actual_working_bytes =
				static_cast<uint64_t>(nrows) * per_row_working_bytes;
			RuntimeAcquireExternalBytes(ctx, actual_working_bytes, "window partition working buffers");
			local.charged_working_bytes_ = actual_working_bytes;
			while (local.func_outputs.size() > global.n_window_funcs)
				local.func_outputs.pop_back();
			local.func_outputs.reserve(global.n_window_funcs);
			while (local.func_outputs.size() < global.n_window_funcs)
				local.func_outputs.emplace_back(ctx.mcxt);
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				auto &fo = local.func_outputs[w];
				const auto bank = yaap::core::CanonicalBankType(global.window_funcs[w].out_storage_phys);
				const bool is_dec = (bank == yaap::core::PhysicalType::INT128 ||
									 (bank == yaap::core::PhysicalType::INT64 &&
									  global.window_funcs[w].out_is_decimal != 0));
				fo.nulls.assign(nrows, 0);
				if (bank == yaap::core::PhysicalType::STRING)
				{
					fo.owned_arena.clear();
					fo.str_vals.resize(nrows);
				}
				else if (bank == yaap::core::PhysicalType::FLOAT32 ||
				         bank == yaap::core::PhysicalType::FLOAT64)
					fo.double_vals.resize(nrows, 0.0);
				else if (is_dec)
					fo.wide_vals.resize(nrows, WideIntFromInt64(0));
				else
					fo.int64_vals.resize(nrows, 0);
			}

			/* Walk equal-partition-key runs and evaluate all window functions */
			bool need_peer_info = false;
			for (uint16_t w = 0; w < global.n_window_funcs; ++w)
			{
				const WindowFuncDesc &wf = global.window_funcs[w];
				if (wf.kind == WindowFuncKind::PERCENT_RANK ||
					wf.kind == WindowFuncKind::CUME_DIST ||
					wf.frame_mode == WindowFrameModeDesc::GROUPS ||
					wf.frame_exclude == WindowFrameExcludeDesc::GROUP ||
					wf.frame_exclude == WindowFrameExcludeDesc::TIES)
				{
					need_peer_info = true;
					break;
				}
			}
			WindowRunPeerInfo peer_info{ctx.mcxt};
			WindowAccelScratch accel_scratch{ctx.mcxt};
			size_t run_start = 0;
			while (run_start < nrows)
			{
				size_t run_end = nrows;
				if (global.n_partition_keys > 0)
				{
					run_end = run_start + 1;
					while (run_end < nrows &&
						   SameKeyColumns(layout, global.partition_keys, global.n_partition_keys,
								local.rows[run_start], local.rows[run_end]))
						++run_end;
				}
				if (need_peer_info)
					BuildRunPeerInfo(layout, global.order_keys, global.n_order_keys,
						local.rows, run_start, run_end, peer_info);
				for (uint16_t w = 0; w < global.n_window_funcs; ++w)
				{
					EvaluateWindowFuncOnRun(layout, global.order_keys, global.n_order_keys,
						global.window_funcs[w], local.rows, run_start, run_end,
						need_peer_info ? &peer_info : nullptr, accel_scratch, local.func_outputs[w]);
				}
				run_start = run_end;
			}

			local.emit_cursor = 0;
			local.active = true;
		}

		if (local.stream_active)
		{
			auto *spill_ptr = EnsureWindowSpillStore(ctx, local.spill_store);
			while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
			       (out.count == 0 || !out.string_budget_reached()))
			{
				if (!local.stream_seg.leased)
				{
					while (!DsaPointerIsValid(local.stream_seg_dp) &&
					       local.stream_chain_idx < local.stream_chains.size())
					{
						local.stream_seg_dp = local.stream_chains[local.stream_chain_idx].second;
						if (!DsaPointerIsValid(local.stream_seg_dp))
							++local.stream_chain_idx;
					}
					if (local.stream_chain_idx >= local.stream_chains.size())
						break;
					const dsa_pointer arena_dp = local.stream_chains[local.stream_chain_idx].first;
					auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
						dsa_get_address(ctx.dsa, local.stream_seg_dp));
					local.stream_seg_dp = segment->chain_next_dp;
					if (!DsaPointerIsValid(local.stream_seg_dp))
						++local.stream_chain_idx;
					local.stream_seg = WindowPinnedSeg{};
					local.stream_seg.arena_dp = arena_dp;
					local.stream_seg.handle = buffer::YaapSegmentHandle{
						segment->arena_id, segment->segment_id, segment->generation};
					AcquireWindowSegmentRead(ctx, arena_dp, segment, &local.stream_seg.lease, spill_ptr);
					local.stream_seg.leased = true;
					local.stream_row_idx = 0;
				}
				const auto *store = static_cast<const TupleDataCollection *>(local.stream_seg.lease.data);
				const uint32_t seg_rows = pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&store->row_count));
				while (local.stream_row_idx < seg_rows &&
				       out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
				       (out.count == 0 || !out.string_budget_reached()))
				{
					const uint8_t *row_ptr = TupleDataCollectionGetRowConst(store, local.stream_row_idx++);
					const uint16_t dst_row = out.count++;
					Gather(layout, store, row_ptr, out, dst_row);
					WriteWindowFuncOutputs(out, dst_row, global, local.func_outputs, 0u);
				}
				if (local.stream_row_idx >= seg_rows)
				{
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, local.stream_seg.arena_dp, &local.stream_seg.lease);
					local.stream_seg.leased = false;
					if (budget != nullptr && DsaPointerIsValid(local.stream_seg.arena_dp))
						(void) buffer::YaapSharedSegmentRetire(
							ctx.dsa, budget, local.stream_seg.arena_dp, local.stream_seg.handle, true);
				}
			}
			if (!local.stream_seg.leased &&
			    !DsaPointerIsValid(local.stream_seg_dp) &&
			    local.stream_chain_idx >= local.stream_chains.size())
			{
				local.ReleaseCurrentPartition(true, budget);
			}
			if (out.count > 0 && out.string_budget_reached())
				break;
			continue;
		}

		/* Stream pass-through columns + window output columns */
		while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE && local.emit_cursor < local.rows.size() &&
		       (out.count == 0 || !out.string_budget_reached()))
		{
			const size_t idx = local.emit_cursor++;
			const uint16_t dst_row = out.count++;
			const WindowRowPtr &rp = local.rows[idx];
			Gather(layout, rp.tdc, rp.row, out, dst_row);
			WriteWindowFuncOutputs(out, dst_row, global, local.func_outputs, idx);
		}

		if (local.emit_cursor >= local.rows.size())
		{
			local.ReleaseCurrentPartition(true, budget);
		}
		if (out.count > 0 && out.string_budget_reached())
			break;
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecWindow::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		return;
	auto *wp = static_cast<WindowSharedPayload *>(dsa_get_address(ctx.dsa, payload_dp));
	if (wp == nullptr)
		return;
	if (DsaPointerIsValid(wp->partitions_dp))
	{
		auto *parts = static_cast<WindowPartitionShared *>(
			dsa_get_address(ctx.dsa, wp->partitions_dp));
		auto *budget = ResolveWindowBufferState(ctx);
		if (parts != nullptr)
		{
			for (uint32_t p = 0; p < wp->partition_count; ++p)
			{
				const dsa_pointer head = static_cast<dsa_pointer>(
					pg_atomic_exchange_u64(&parts[p].chains_head, InvalidDsaPointer));
				for (dsa_pointer node_dp = head; DsaPointerIsValid(node_dp);)
				{
					auto *node = static_cast<const WindowChainNode *>(
						dsa_get_address(ctx.dsa, node_dp));
					const dsa_pointer next_node = node != nullptr ? node->next : InvalidDsaPointer;
					if (node != nullptr && DsaPointerIsValid(node->data_desc))
					{
						const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
						if (desc != nullptr && DsaPointerIsValid(desc->arena_dp) && budget != nullptr)
						{
							for (dsa_pointer seg_dp = desc->first_desc_dp; DsaPointerIsValid(seg_dp);)
							{
								auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
									dsa_get_address(ctx.dsa, seg_dp));
								const dsa_pointer next_seg = segment != nullptr
									? segment->chain_next_dp
									: InvalidDsaPointer;
								if (segment != nullptr)
								{
									const buffer::YaapSegmentHandle handle{
										segment->arena_id, segment->segment_id, segment->generation};
									(void) buffer::YaapSharedSegmentRetire(
										ctx.dsa, budget, desc->arena_dp, handle, true);
								}
								seg_dp = next_seg;
							}
						}
						yaap::postgres::InvokePgKernelCall([&]() {
							dsa_free(ctx.dsa, node->data_desc);
						});
					}
					yaap::postgres::InvokePgKernelCall([&]() {
						dsa_free(ctx.dsa, node_dp);
					});
					node_dp = next_node;
				}
			}
		}
		const dsa_pointer pdp = wp->partitions_dp;
		wp->partitions_dp = InvalidDsaPointer;
		yaap::postgres::InvokePgCleanupNoThrow([&]() {
			dsa_free(ctx.dsa, pdp);
		});
	}
	ClearSharedPayloadOnDescriptor(this);
	shared_payload_dp_ = InvalidDsaPointer;
	yaap::postgres::InvokePgCleanupNoThrow([&]() {
		dsa_free(ctx.dsa, payload_dp);
	});
}

}  // namespace pg_yaap::pipeline
