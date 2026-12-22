#include "operators/scan/exec_materialize.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
}

#include <algorithm>
#include <cstddef>

#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/plan/pipeline_spec.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

/* Immutable publication nodes; chains are retired once the last consumer RUN finishes. */
struct MaterializeChain {
	dsa_pointer data_desc;
	dsa_pointer next;
};

struct MaterializeSinkState final : GlobalSinkState {};

struct MaterializeLocalSink final : LocalSinkState {
	buffer::YaapSegmentedTdc                writer;
	uint64_t                                row_count = 0;
	bool                                    initialized = false;
	std::unique_ptr<buffer::YaapSpillStore> spill_store;
};

struct MaterializeSourceState final : GlobalSourceState {};

struct MaterializeLocalSource final : LocalSourceState {
	explicit MaterializeLocalSource(dsa_area *dsa) : dsa(dsa) {}
	~MaterializeLocalSource() override { CloseLease(); }

	void CloseLease()
	{
		if (has_lease)
		{
			buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);
			has_lease = false;
		}
	}

	dsa_area                               *dsa;
	dsa_pointer                             arena_dp = InvalidDsaPointer;
	dsa_pointer                             current_desc_dp = InvalidDsaPointer;
	buffer::YaapSharedSegmentReadLease      lease{};
	uint32_t                                row_index = 0;
	bool                                    has_lease = false;
	bool                                    chain_active = false;
	bool                                    finished = false;
	std::unique_ptr<buffer::YaapSpillStore> spill_store;
};

static buffer::YaapSpillStore *
EnsureMaterializeSpillStore(ExecCtx &ctx, std::unique_ptr<buffer::YaapSpillStore> &slot)
{
	if (ctx.control == nullptr)
		return nullptr;
	if (!slot)
	{
		slot = std::make_unique<buffer::YaapSpillStore>(ctx.mcxt);
		slot->AttachSharedFileSet(&ctx.control->spill_fileset, nullptr);
	}
	return slot.get();
}

static void
SpillMaterializeSegments(ExecCtx &ctx, dsa_pointer arena_dp,
                         dsa_pointer first_desc_dp, bool force,
                         buffer::YaapSpillStore *shared_spill = nullptr)
{
	if (ctx.control == nullptr)
		return;
	(void) buffer::YaapSegmentSpillPublishedChain(
		ctx.dsa,
		ResolveBufferState(ctx),
		arena_dp,
		first_desc_dp,
		&ctx.control->spill_fileset,
		ctx.mcxt,
		"materialize",
		force,
		/*stop_when_under_soft_limit=*/false,
		shared_spill);
}

static void
AcquireMaterializeSegmentRead(ExecCtx &ctx, dsa_pointer arena_dp,
                              dsa_pointer chains_head_dp,
                              buffer::YaapSharedSegmentDesc *segment,
                              buffer::YaapSharedSegmentReadLease *lease,
                              buffer::YaapSpillStore *shared_spill = nullptr)
{
	if (segment == nullptr || lease == nullptr || !DsaPointerIsValid(arena_dp))
		YAAP_ERROR("pg_yaap: materialize segment descriptor missing");
	const buffer::YaapSegmentHandle handle{
		segment->arena_id, segment->segment_id, segment->generation};
	auto *budget = ResolveBufferState(ctx);
	const dsa_pointer large_arena_dp = ctx.control != nullptr
		? ctx.control->large_shared_segment_arena_root
		: InvalidDsaPointer;
	const dsa_pointer std_arena_dp = ctx.control != nullptr
		? ctx.control->shared_segment_arena_root
		: InvalidDsaPointer;
	SharedFileSet *spill_fs = ctx.control != nullptr
		? &ctx.control->spill_fileset
		: nullptr;

	buffer::YaapSegmentAcquireReadOrReload(
		ctx.dsa,
		budget,
		arena_dp,
		large_arena_dp,
		std_arena_dp,
		spill_fs,
		ctx.mcxt,
		segment,
		handle,
		lease,
		[&]() {
			yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			ctx.PollLeaderWork();
			pg_usleep(100L);
		},
		"materialize segment",
		20000u,
		[&]() -> bool {
			if (!DsaPointerIsValid(chains_head_dp) || spill_fs == nullptr)
				return false;
			for (dsa_pointer cdp = chains_head_dp; DsaPointerIsValid(cdp);)
			{
				auto *chain = static_cast<MaterializeChain *>(dsa_get_address(ctx.dsa, cdp));
				if (chain == nullptr)
					break;
				const dsa_pointer next_chain = chain->next;
				const auto *cdesc = DsaPointerIsValid(chain->data_desc)
					? buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, chain->data_desc)
					: nullptr;
				if (cdesc != nullptr && DsaPointerIsValid(cdesc->arena_dp))
				{
					for (dsa_pointer sdp = cdesc->first_desc_dp; DsaPointerIsValid(sdp);)
					{
						auto *other = static_cast<buffer::YaapSharedSegmentDesc *>(
							dsa_get_address(ctx.dsa, sdp));
						if (other == nullptr)
							break;
						const dsa_pointer next_seg = other->chain_next_dp;
						if (other != segment &&
						    pg_atomic_read_u32(&other->readers) == 0 &&
						    buffer::YaapSegmentSpillSingleIfPublished(
								ctx.dsa, budget, cdesc->arena_dp, other,
								spill_fs, ctx.mcxt, "materialize", shared_spill))
						{
							return true;
						}
						sdp = next_seg;
					}
				}
				cdp = next_chain;
			}
			return false;
		},
		shared_spill);
}

}  /* namespace */

dsa_pointer
CreateMaterializeShared(dsa_area *dsa)
{
	const dsa_pointer dp = dsa_allocate0(dsa, sizeof(MaterializeShared));
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(dsa, dp));
	pg_atomic_init_u64(&shared->chains_head, InvalidDsaPointer);
	pg_atomic_init_u32(&shared->remaining_consumers, 0);
	shared->retain_until_query_end = 0;
	shared->arena_dp = InvalidDsaPointer;
	pg_atomic_init_u64(&shared->total_rows, 0);
	return dp;
}

dsa_pointer
CreateMaterializeScan(dsa_area *dsa)
{
	const dsa_pointer dp = dsa_allocate0(dsa, sizeof(MaterializeScanShared));
	auto *scan = static_cast<MaterializeScanShared *>(dsa_get_address(dsa, dp));
	pg_atomic_init_u32(&scan->next_chain, 0);
	return dp;
}

void
RetireMaterializeShared(ExecCtx &ctx, dsa_pointer payload_dp)
{
	if (ctx.dsa == nullptr || !DsaPointerIsValid(payload_dp))
		return;
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
	if (shared == nullptr)
		return;
	auto *budget = ResolveBufferState(ctx);
	const dsa_pointer head = static_cast<dsa_pointer>(
		pg_atomic_exchange_u64(&shared->chains_head, InvalidDsaPointer));
	for (dsa_pointer node_dp = head; DsaPointerIsValid(node_dp);)
	{
		auto *node = static_cast<const MaterializeChain *>(dsa_get_address(ctx.dsa, node_dp));
		const dsa_pointer next_node = node != nullptr ? node->next : InvalidDsaPointer;
		if (node != nullptr && DsaPointerIsValid(node->data_desc))
		{
			const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
			if (desc != nullptr && DsaPointerIsValid(desc->arena_dp))
			{
				const uint32_t unretired = buffer::YaapSegmentRetireChain(
					ctx.dsa, budget, desc->arena_dp, desc->first_desc_dp,
					/*discard_payload=*/false,
					/*on_retry_poll=*/{},
					/*max_attempts_per_segment=*/50000,
					"materialize scan chain");
				if (unretired > 0)
					elog(WARNING,
					     "pg_yaap: materialize scan cleanup left %u pinned segment(s) unretired",
					     unretired);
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

void
FreeMaterializeChainNodesOnly(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (dsa == nullptr || !DsaPointerIsValid(payload_dp))
		return;
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(dsa, payload_dp));
	if (shared == nullptr)
		return;
	const dsa_pointer head = static_cast<dsa_pointer>(
		pg_atomic_exchange_u64(&shared->chains_head, InvalidDsaPointer));
	for (dsa_pointer node_dp = head; DsaPointerIsValid(node_dp);)
	{
		auto *node = static_cast<const MaterializeChain *>(dsa_get_address(dsa, node_dp));
		const dsa_pointer next_node = node != nullptr ? node->next : InvalidDsaPointer;
		dsa_free(dsa, node_dp);
		node_dp = next_node;
	}
}

void
AppendMaterializeChainsCopy(dsa_area *dsa, dsa_pointer dst_payload_dp, dsa_pointer src_payload_dp)
{
	if (dsa == nullptr || !DsaPointerIsValid(dst_payload_dp) || !DsaPointerIsValid(src_payload_dp))
		return;
	auto *dst = static_cast<MaterializeShared *>(dsa_get_address(dsa, dst_payload_dp));
	auto *src = static_cast<MaterializeShared *>(dsa_get_address(dsa, src_payload_dp));
	if (dst == nullptr || src == nullptr)
		return;
	src->retain_until_query_end = 1;
	if (!DsaPointerIsValid(dst->arena_dp) && DsaPointerIsValid(src->arena_dp))
		dst->arena_dp = src->arena_dp;
	const dsa_pointer src_head = static_cast<dsa_pointer>(pg_atomic_read_u64(&src->chains_head));
	for (dsa_pointer node_dp = src_head; DsaPointerIsValid(node_dp);)
	{
		auto *src_node = static_cast<const MaterializeChain *>(dsa_get_address(dsa, node_dp));
		const dsa_pointer next_dp = src_node->next;
		const dsa_pointer data_desc = src_node->data_desc;
		const dsa_pointer new_dp = dsa_allocate0(dsa, sizeof(MaterializeChain));
		auto *new_node = static_cast<MaterializeChain *>(dsa_get_address(dsa, new_dp));
		new_node->data_desc = data_desc;
		uint64_t head = pg_atomic_read_u64(&dst->chains_head);
		do
		{
			new_node->next = static_cast<dsa_pointer>(head);
		}
		while (!pg_atomic_compare_exchange_u64(&dst->chains_head, &head, new_dp));
		node_dp = next_dp;
	}
	const uint64_t added = pg_atomic_read_u64(&src->total_rows);
	if (added > 0)
		(void) pg_atomic_add_fetch_u64(&dst->total_rows, added);
}

std::unique_ptr<GlobalSinkState>
ExecMaterialize::GetGlobalSinkState(ExecCtx &)
{
	return std::make_unique<MaterializeSinkState>();
}

std::unique_ptr<LocalSinkState>
ExecMaterialize::GetLocalSinkState(ExecCtx &, GlobalSinkState &)
{
	return std::make_unique<MaterializeLocalSink>();
}

SinkResultType
ExecMaterialize::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &local = static_cast<MaterializeLocalSink &>(input.local_state);
	const TupleDataLayout *row_layout = this->layout;
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
	if (in.is_encoded())
		in.flatten();
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (!local.initialized)
	{
		if (!ctx.control || !DsaPointerIsValid(ctx.control->shared_segment_arena_root))
			YAAP_ERROR("pg_yaap: materialize requires shared segment arena");
		shared->arena_dp = ctx.control->shared_segment_arena_root;
		const auto *arena = buffer::YaapSharedSegmentArenaResolve(
			ctx.dsa, ctx.control->shared_segment_arena_root);
		const uint32_t row_w = std::max<uint32_t>(1u, row_layout->row_width);
		const size_t usable = arena->segment_size > offsetof(TupleDataCollection, rows)
			? arena->segment_size - offsetof(TupleDataCollection, rows)
			: 0;
		const uint32_t first_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(row_layout, in, 0);
		uint32_t rows = 1u;
		uint32_t heap_cap = 0u;
		if (first_heap == 0u)
		{
			rows = static_cast<uint32_t>(
				std::min<size_t>(65535u, std::max<size_t>(1u, usable / row_w)));
		}
		else
		{
			const size_t est_row = static_cast<size_t>(row_w) + static_cast<size_t>(first_heap);
			const size_t base_rows = std::max<size_t>(1u, usable / std::max<size_t>(1u, est_row));
			const size_t mixed_cap = std::max<size_t>(1u, (usable / 8u) / row_w);
			rows = static_cast<uint32_t>(std::min<size_t>(
				65535u, std::max<size_t>(base_rows, std::min<size_t>(base_rows * 4u, mixed_cap))));
			const size_t fixed = offsetof(TupleDataCollection, rows) +
				static_cast<size_t>(rows) * row_layout->row_width;
			if (arena->segment_size > fixed)
				heap_cap = static_cast<uint32_t>(arena->segment_size - fixed);
		}
		buffer::YaapSegmentedTdcInit(&local.writer, ctx.control->shared_segment_arena_root,
			layout_dp, ExecutionPartialSlot(ctx), row_layout->row_width,
			rows, heap_cap, 0, "materialize");
		local.initialized = true;
	}
	auto *budget = ResolveBufferState(ctx);
	auto *local_spill = EnsureMaterializeSpillStore(ctx, local.spill_store);
	for (uint16_t i = 0; i < in.count; ++i)
	{
		if (PipelineCancelRequestedEvery(ctx, i))
			return SinkResultType::FINISHED;
		const uint32_t heap = TupleDataCollectionRequiredHeapBytesForChunkRow(row_layout, in, i);
		if (local.writer.active.IsValid())
		{
			auto *active_store = buffer::YaapSegmentedTdcResolveStore(ctx.dsa,
				buffer::YaapSegmentedRowHandle{local.writer.active, 0}, local.writer.arena_dp);
			if (active_store != nullptr && !TupleDataCollectionHasSpaceForAppend(active_store, heap))
			{
				const buffer::YaapSegmentHandle prev_active = local.writer.active;
				buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &local.writer);
				if (budget != nullptr && ctx.control != nullptr &&
				    buffer::YaapBufferOverSoftLimit(budget))
				{
					auto *prev_seg = buffer::YaapSharedSegmentResolve(
						ctx.dsa, local.writer.arena_dp, prev_active);
					if (prev_seg != nullptr)
					{
						(void) buffer::YaapSegmentSpillSingleIfPublished(
							ctx.dsa, budget, local.writer.arena_dp, prev_seg,
							&ctx.control->spill_fileset, ctx.mcxt, "materialize", local_spill);
					}
				}
			}
		}
		buffer::YaapSegmentedRowHandle handle;
		TupleDataCollection *store = nullptr;
		uint8_t *row = nullptr;
		const bool appended = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSegmentedTdcAppendWithHeap(
				ctx.dsa, budget, &local.writer, heap, &handle, &store, &row);
		});
		if (!appended)
		{
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &local.writer);
			auto *first_seg = local.writer.first.IsValid()
				? buffer::YaapSharedSegmentResolve(ctx.dsa, local.writer.arena_dp, local.writer.first)
				: nullptr;
			if (first_seg != nullptr)
				SpillMaterializeSegments(ctx, local.writer.arena_dp, first_seg->self_dp, true, local_spill);
			const bool retried = yaap::postgres::InvokePgKernelCall([&]() {
				return buffer::YaapSegmentedTdcAppendWithHeap(
					ctx.dsa, budget, &local.writer, heap, &handle, &store, &row);
			});
			if (!retried)
				YAAP_ERROR("pg_yaap: materialize memory budget exhausted");
		}
		Scatter(row_layout, store, row, in, i);
	}
	local.row_count += in.count;
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecMaterialize::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (input.local_state == nullptr)
		YAAP_ERROR("pg_yaap: materialize RUN-local publication has no writer state");
	auto &local = static_cast<MaterializeLocalSink &>(*input.local_state);
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
	if (local.initialized)
	{
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &local.writer);
		auto *first_seg = local.writer.first.IsValid()
			? buffer::YaapSharedSegmentResolve(ctx.dsa, local.writer.arena_dp, local.writer.first)
			: nullptr;
		if (first_seg != nullptr)
			SpillMaterializeSegments(ctx, local.writer.arena_dp, first_seg->self_dp, false,
				EnsureMaterializeSpillStore(ctx, local.spill_store));
		const dsa_pointer node_dp = yaap::postgres::InvokePgKernelCall([&]() {
			return dsa_allocate0(ctx.dsa, sizeof(MaterializeChain));
		});
		auto *node = static_cast<MaterializeChain *>(dsa_get_address(ctx.dsa, node_dp));
		node->data_desc = yaap::postgres::InvokePgKernelCall([&]() {
			return buffer::YaapSegmentedTdcPublishDesc(ctx.dsa, local.writer);
		});
		uint64_t head = pg_atomic_read_u64(&shared->chains_head);
		do
		{
			node->next = static_cast<dsa_pointer>(head);
		}
		while (!pg_atomic_compare_exchange_u64(&shared->chains_head, &head, node_dp));
	}
	if (local.row_count > 0)
		(void) pg_atomic_add_fetch_u64(&shared->total_rows, local.row_count);
	if (local.spill_store)
		local.spill_store->Close();
	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecMaterialize::Finalize(ExecCtx &ctx, GlobalSinkState &)
{
	if (DsaPointerIsValid(payload_dp) && shared_channel() != nullptr)
	{
		auto *shared =
			static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
		if (shared != nullptr && pg_atomic_read_u64(&shared->total_rows) == 0)
		{
			pg_write_barrier();
			pg_atomic_write_u32(&shared_channel()->short_circuited_empty, 1);
		}
	}
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecMaterialize::GetGlobalSourceState(ExecCtx &)
{
	return std::make_unique<MaterializeSourceState>();
}

std::unique_ptr<LocalSourceState>
ExecMaterialize::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &)
{
	return std::make_unique<MaterializeLocalSource>(ctx.dsa);
}

SourceResultType
ExecMaterialize::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &local = static_cast<MaterializeLocalSource &>(input.local_state);
	out.reset();
	if (local.finished)
		return SourceResultType::FINISHED;
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
	auto *scan = static_cast<MaterializeScanShared *>(dsa_get_address(ctx.dsa, scan_dp));
	const TupleDataLayout *row_layout = this->layout;
	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		if (!local.chain_active)
		{
			/* Each source has its own shared cursor; workers within that source divide
			 * the immutable writer chains, while other consumers replay all chains. */
			uint32_t index = pg_atomic_fetch_add_u32(&scan->next_chain, 1);
			dsa_pointer node_dp = static_cast<dsa_pointer>(pg_atomic_read_u64(&shared->chains_head));
			while (index-- && DsaPointerIsValid(node_dp))
				node_dp = static_cast<const MaterializeChain *>(dsa_get_address(ctx.dsa, node_dp))->next;
			if (!DsaPointerIsValid(node_dp))
			{
				local.finished = true;
				break;
			}
			const auto *node = static_cast<const MaterializeChain *>(dsa_get_address(ctx.dsa, node_dp));
			const auto *desc = buffer::YaapSegmentedTdcResolveDesc(ctx.dsa, node->data_desc);
			if (desc == nullptr || !DsaPointerIsValid(desc->first_desc_dp))
				continue;
			local.arena_dp = desc->arena_dp;
			local.current_desc_dp = desc->first_desc_dp;
			local.row_index = 0;
			local.chain_active = true;
		}
		if (!local.has_lease)
		{
			if (!DsaPointerIsValid(local.current_desc_dp))
			{
				local.chain_active = false;
				continue;
			}
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, local.current_desc_dp));
			AcquireMaterializeSegmentRead(ctx, local.arena_dp,
				pg_atomic_read_u64(&shared->chains_head), segment, &local.lease,
				EnsureMaterializeSpillStore(ctx, local.spill_store));
			local.has_lease = true;
			local.row_index = 0;
		}
		auto *store = const_cast<TupleDataCollection *>(
			static_cast<const TupleDataCollection *>(local.lease.data));
		const uint32_t rows = pg_atomic_read_u32(&store->row_count);
		if (local.row_index >= rows)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, local.current_desc_dp));
			const dsa_pointer next_dp = segment->chain_next_dp;
			local.CloseLease();
			auto *budget = ResolveBufferState(ctx);
			if (budget != nullptr && ctx.control != nullptr &&
			    buffer::YaapBufferOverSoftLimit(budget))
			{
				(void) buffer::YaapSegmentSpillSingleIfPublished(
					ctx.dsa, budget, local.arena_dp, segment,
					&ctx.control->spill_fileset, ctx.mcxt, "materialize",
					EnsureMaterializeSpillStore(ctx, local.spill_store));
			}
			local.current_desc_dp = next_dp;
			if (!DsaPointerIsValid(next_dp))
				local.chain_active = false;
			continue;
		}
		const uint8_t *row = TupleDataCollectionGetRowConst(store, local.row_index++);
		Gather(row_layout, store, row, out, out.count);
		++out.count;
	}
	return out.count ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecMaterialize::ReleaseAfterConsumerRun(ExecCtx &ctx)
{
	if (!DsaPointerIsValid(payload_dp))
		return;
	auto *shared = static_cast<MaterializeShared *>(dsa_get_address(ctx.dsa, payload_dp));
	if (shared == nullptr)
		return;
	if (shared->retain_until_query_end != 0)
	{
		uint32_t cur = pg_atomic_read_u32(&shared->remaining_consumers);
		while (cur > 0 &&
		       !pg_atomic_compare_exchange_u32(&shared->remaining_consumers, &cur, cur - 1))
		{
		}
		return;
	}
	const uint32_t prev = pg_atomic_fetch_sub_u32(&shared->remaining_consumers, 1);
	Assert(prev > 0);
	if (prev != 1)
		return;
	RetireMaterializeShared(ctx, payload_dp);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
