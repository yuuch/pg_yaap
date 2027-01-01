#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/memory.hpp"
#include "common/exec_host_ops.hpp"
#include "runtime/execution_slots.hpp"
#include "operators/source/exec_delim_scan.hpp"

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static HashAggSharedPayload *
ResolvePayload(YaapShmemArea *dsa, YaapShmemPtr payload_dp)
{
	return ShmemPtrIsValid(payload_dp)
		? static_cast<HashAggSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp))
		: nullptr;
}

static HashAggPartition *
ResolvePartitions(YaapShmemArea *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->partitions_dp))
		return nullptr;
	return static_cast<HashAggPartition *>(YaapShmemGetAddress(dsa, payload->partitions_dp));
}

static TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	return ShmemPtrIsValid(tdc_dp)
		? static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp))
		: nullptr;
}

static const TupleDataLayout *
ResolveLayout(YaapShmemArea *dsa, YaapShmemPtr layout_dp)
{
	return ShmemPtrIsValid(layout_dp)
		? static_cast<const TupleDataLayout *>(YaapShmemGetAddress(dsa, layout_dp))
		: nullptr;
}

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !ShmemPtrIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
}

static bool
EnsureDelimSegmentResident(ExecCtx &ctx, YaapShmemPtr arena_dp,
							   buffer::YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr)
		YaapThrowInternalError("pg_yaap: delim segment descriptor missing");
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
		segment->generation};
	auto *buffer_state = ResolveBufferState(ctx);
	for (uint32_t attempt = 0; attempt < 10000; ++attempt)
	{
		if (PipelineCancelRequested(ctx))
			return false;
		const uint32_t cur_state = YaapAtomicRead(&segment->state);
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			if (ctx.control == nullptr)
				YaapThrowInternalError("pg_yaap: delim spill control missing");
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
			if (buffer::YaapSharedSegmentReload(ctx.dsa, buffer_state, handle,
				arena_dp, &spill, segment->spill_extent))
				break;
			if (buffer_state != nullptr && ctx.control != nullptr)
			{
				bool freed = false;
				if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
						ctx.control->large_shared_segment_arena_root,
						ctx.control->spill_fileset_ptr(), ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (!freed && ShmemPtrIsValid(ctx.control->shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
						ctx.control->shared_segment_arena_root,
						ctx.control->spill_fileset_ptr(), ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (freed)
					continue;
			}
		}
		const uint32_t after_state = YaapAtomicRead(&segment->state);
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			ctx.PollLeaderWork();
			YaapSleepMicros(100L);
			continue;
		}
		YaapThrowInternalError("pg_yaap: delim segment reload entered invalid state");
	}
	if (YaapAtomicRead(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	if (YaapAtomicRead(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
		!ShmemPtrIsValid(segment->payload_dp))
		YaapThrowInternalError("pg_yaap: delim segment is not readable");
	return true;
}

static bool
AcquireDelimSegmentLease(ExecCtx &ctx,
                         YaapShmemPtr arena_dp,
                         buffer::YaapSharedSegmentDesc *segment,
                         const buffer::YaapSegmentHandle &handle,
                         buffer::YaapSharedSegmentReadLease *lease)
{
	if (segment == nullptr || lease == nullptr)
		YaapThrowInternalError("pg_yaap: delim segment descriptor missing");
	if (PipelineCancelRequested(ctx))
		return false;
	const YaapShmemPtr large_arena_dp = ctx.control != nullptr
		? ctx.control->large_shared_segment_arena_root : kInvalidShmemPtr;
	const YaapShmemPtr std_arena_dp = ctx.control != nullptr
		? ctx.control->shared_segment_arena_root : arena_dp;
	YaapSpillFileSet *fileset = ctx.control != nullptr ? ctx.control->spill_fileset_ptr() : nullptr;
	struct CancelSignal {};
	try
	{
		buffer::YaapSegmentAcquireReadOrReload(
			ctx.dsa, ResolveBufferState(ctx),
			arena_dp, large_arena_dp, std_arena_dp,
			fileset, ctx.mcxt, segment, handle, lease,
			[&]() {
				if (PipelineCancelRequested(ctx))
					throw CancelSignal{};
				YaapCheckForInterrupts();
				ctx.PollLeaderWork();
				YaapSleepMicros(100L);
			},
			"delim scan segment");
		return true;
	}
	catch (const CancelSignal &)
	{
		return false;
	}
}

static void
RetireDelimSegmentChain(ExecCtx &ctx, HashAggPartition &part)
{
	if (!part.segment_backed)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr)
		YaapThrowInternalError("pg_yaap: delim segment retire state missing");
	const YaapShmemPtr first_dp = part.segment_first_desc_dp;
	/* Clear segment & TDC pointers before changing segment_backed=false so
	 * ReleasePartitionBacking never mistakes a retired segment payload_dp
	 * for a flat charged TDC (double-free + buffer accounting underflow). */
	part.tdc_dp = kInvalidShmemPtr;
	part.segment_first_desc_dp = kInvalidShmemPtr;
	part.segment_desc_dp = kInvalidShmemPtr;
	part.segment_backed = false;
	const uint32_t unretired = buffer::YaapSegmentRetireChain(
		ctx.dsa,
		state,
		part.segment_arena_dp,
		first_dp,
		/*discard_payload=*/buffer::YaapBufferOverSoftLimit(state),
		[&]() {
			if (!PipelineCancelRequested(ctx))
				YaapCheckForInterrupts();
			ctx.PollLeaderWork();
			YaapSleepMicros(100L);
		},
		/*max_attempts_per_segment=*/10000,
		"delim segment chain");
	YAAP_ASSERT(unretired == 0);
	(void) unretired;
}

}  // namespace

int
ExecDelimScan::MaxThreads(ExecCtx &ctx) const
{
	const YaapShmemPtr payload_dp = ShmemPtrIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	HashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr || payload->partition_count == 0)
		return 1;
	return std::max(1, std::min(static_cast<int>(ExecutionWorkerCount(ctx)),
		static_cast<int>(payload->partition_count)));
}

std::unique_ptr<GlobalSourceState>
ExecDelimScan::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<DelimScanGlobalSourceState>(ctx.mcxt);
	const YaapShmemPtr payload_dp = ShmemPtrIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;
	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		YaapThrowInternalError("pg_yaap: delim scan source payload not initialized");

	state->layout_dp = state->payload->layout_dp;
	state->layout = ResolveLayout(ctx.dsa, state->layout_dp);
	if (state->layout == nullptr)
	{
		if (state->partitions[0].segment_backed &&
			ShmemPtrIsValid(state->partitions[0].segment_first_desc_dp))
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				YaapShmemGetAddress(ctx.dsa, state->partitions[0].segment_first_desc_dp));
			if (!EnsureDelimSegmentResident(ctx, state->partitions[0].segment_arena_dp, segment))
				return state;
			TupleDataCollection *seg_tdc = segment != nullptr && ShmemPtrIsValid(segment->payload_dp)
				? ResolveTdc(ctx.dsa, segment->payload_dp)
				: nullptr;
			if (seg_tdc != nullptr)
			{
				state->layout_dp = seg_tdc->layout_dp;
				state->layout = ResolveLayout(ctx.dsa, state->layout_dp);
			}
		}
		else if (!state->partitions[0].segment_backed)
		{
			TupleDataCollection *first_tdc = ResolveTdc(ctx.dsa, state->partitions[0].tdc_dp);
			if (first_tdc != nullptr)
			{
				state->layout_dp = first_tdc->layout_dp;
				state->layout = ResolveLayout(ctx.dsa, state->layout_dp);
			}
		}
	}
	if (state->layout == nullptr && !PipelineCancelRequested(ctx))
		YaapThrowInternalError("pg_yaap: delim scan source layout missing");
	return state;
}

std::unique_ptr<LocalSourceState>
ExecDelimScan::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) gstate;
	return MakePgUnique<DelimScanLocalSourceState>(ctx.mcxt);
}

SourceResultType
ExecDelimScan::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<DelimScanGlobalSourceState &>(input.global_state);
	auto &local = static_cast<DelimScanLocalSourceState &>(input.local_state);
	out.reset();
	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		pg_yaap::host_ops::TraceLogf("pg_yaap delim scan enter op=%p source_partition=%u partition_count=%u finalized=%d",
			 static_cast<void *>(this),
			 local.source_partition,
			 global.partition_count,
			 global.payload != nullptr && global.payload->finalized ? 1 : 0);

	/* Like DuckDB's delim scan, the producer side must be fully finalized
	 * before consumer workers start claiming partitions. */
	if (!global.payload->finalized || global.layout == nullptr || PipelineCancelRequested(ctx))
		return SourceResultType::FINISHED;

	while (out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		if (local.segment_backed && local.source_partition != UINT32_MAX &&
			!ShmemPtrIsValid(local.segment_desc_dp))
		{
			RetireDelimSegmentChain(ctx, global.partitions[local.source_partition]);
			local.segment_backed = false;
		}
		if (!ShmemPtrIsValid(local.segment_desc_dp) &&
		    (local.tdc == nullptr || local.source_cursor >= local.row_count))
		{
			local.ResetReload();
			const uint32_t claimed = YaapAtomicFetchAdd(&global.payload->source_partition_next, 1);
			if (claimed >= global.partition_count)
				break;
			local.source_partition = claimed;
			local.source_cursor = 0;
			local.row_count = 0;
			local.tdc = nullptr;
			local.segment_desc_dp = kInvalidShmemPtr;
			local.segment_row_cursor = 0;
			local.segment_backed = global.partitions[claimed].segment_backed;
			if (local.segment_backed)
				local.segment_desc_dp = global.partitions[claimed].segment_first_desc_dp;
			else
			{
				HashAggPartition &part = global.partitions[claimed];
				local.tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (local.tdc == nullptr &&
					ShmemPtrIsValid(part.flat_spill_extent_dp) &&
					ctx.control != nullptr)
				{
					auto *extent = static_cast<buffer::YaapSpillExtent *>(
						YaapShmemGetAddress(ctx.dsa, part.flat_spill_extent_dp));
					if (extent != nullptr)
					{
						local.reloaded_tdc = nullptr;
						local.reload_mcxt = ScopedHostMemoryContext::Create(
							ctx.mcxt, "DelimFlatSourceReload");
						buffer::YaapSpillStore spill(local.reload_mcxt.get());
						spill.AttachSharedFileSet(ctx.control->spill_fileset_ptr());
						local.reloaded_tdc = buffer::YaapSegmentedTdcReload(
							*extent, &spill, local.reload_mcxt.get(), global.layout_dp);
						spill.DeleteSharedFile(extent->file_name);
						if (local.reloaded_tdc != nullptr)
							local.reloaded_tdc->finalized = true;
						local.tdc = local.reloaded_tdc;
					}
					YaapShmemFree(ctx.dsa, part.flat_spill_extent_dp);
					part.flat_spill_extent_dp = kInvalidShmemPtr;
				}
				if (local.tdc == nullptr)
					YaapThrowInternalError("pg_yaap: delim scan partition payload missing");
				if (!local.tdc->finalized)
					YaapThrowInternalError("pg_yaap: delim scan partition not finalized before scan");
				local.row_count = YaapAtomicRead(&local.tdc->row_count);
			}
		}

		if (ShmemPtrIsValid(local.segment_desc_dp))
		{
			HashAggPartition &part = global.partitions[local.source_partition];
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				YaapShmemGetAddress(ctx.dsa, local.segment_desc_dp));
			if (segment == nullptr)
				YaapThrowInternalError("pg_yaap: delim segment descriptor missing");
			const buffer::YaapSegmentHandle handle{segment->arena_id,
				segment->segment_id, segment->generation};
			buffer::YaapSharedSegmentReadLease lease;
			if (!AcquireDelimSegmentLease(ctx, part.segment_arena_dp, segment, handle, &lease))
				break;
			auto *segment_tdc = const_cast<TupleDataCollection *>(
				static_cast<const TupleDataCollection *>(lease.data));
			const uint32_t segment_rows = YaapAtomicRead(&segment_tdc->row_count);
			RunWithErrorCleanup(
				[&]() {
					while (local.segment_row_cursor < segment_rows &&
						   out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
						   (out.count == 0 || !out.string_budget_reached()))
					{
						const uint8_t *row = TupleDataCollectionGetRowConst(segment_tdc,
							local.segment_row_cursor++);
						Gather(global.layout, segment_tdc, row, out, out.count++);
					}
				},
				[&]() {
					buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
				});
			const YaapShmemPtr next_seg_dp = segment->chain_next_dp;
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, part.segment_arena_dp, &lease);
			if (local.segment_row_cursor >= segment_rows)
			{
				local.segment_desc_dp = next_seg_dp;
				local.segment_row_cursor = 0;
			}
			continue;
		}

		if (local.source_cursor >= local.row_count)
		{
			local.tdc = nullptr;
			continue;
		}

		const uint8_t *row = TupleDataCollectionGetRowConst(local.tdc, local.source_cursor++);
		Gather(global.layout, local.tdc, row, out, out.count);
		++out.count;
	}

	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
