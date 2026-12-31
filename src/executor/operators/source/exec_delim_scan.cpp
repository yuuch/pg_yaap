#include "runtime/execution_slots.hpp"
#include "operators/source/exec_delim_scan.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "common/exec_runtime_config.hpp"

#include <algorithm>

#include "postgres/compat/pg_cpp_guard.hpp"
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
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	return DsaPointerIsValid(payload_dp)
		? static_cast<HashAggSharedPayload *>(dsa_get_address(dsa, payload_dp))
		: nullptr;
}

static HashAggPartition *
ResolvePartitions(dsa_area *dsa, HashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->partitions_dp))
		return nullptr;
	return static_cast<HashAggPartition *>(dsa_get_address(dsa, payload->partitions_dp));
}

static TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	return DsaPointerIsValid(tdc_dp)
		? static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp))
		: nullptr;
}

static const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	return DsaPointerIsValid(layout_dp)
		? static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp))
		: nullptr;
}

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

static bool
EnsureDelimSegmentResident(ExecCtx &ctx, dsa_pointer arena_dp,
							   buffer::YaapSharedSegmentDesc *segment)
{
	if (segment == nullptr)
		YAAP_ERROR("pg_yaap: delim segment descriptor missing");
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
		segment->generation};
	auto *buffer_state = ResolveBufferState(ctx);
	for (uint32_t attempt = 0; attempt < 10000; ++attempt)
	{
		if (PipelineCancelRequested(ctx))
			return false;
		const uint32_t cur_state = pg_atomic_read_u32(&segment->state);
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (cur_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			if (ctx.control == nullptr)
				YAAP_ERROR("pg_yaap: delim spill control missing");
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset);
			if (buffer::YaapSharedSegmentReload(ctx.dsa, buffer_state, handle,
				arena_dp, &spill, segment->spill_extent))
				break;
			if (buffer_state != nullptr && ctx.control != nullptr)
			{
				bool freed = false;
				if (DsaPointerIsValid(ctx.control->large_shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
						ctx.control->large_shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (!freed && DsaPointerIsValid(ctx.control->shared_segment_arena_root) &&
					buffer::YaapSharedSegmentArenaEvictPublished(ctx.dsa, buffer_state,
						ctx.control->shared_segment_arena_root,
						&ctx.control->spill_fileset, ctx.mcxt, segment->capacity, handle) > 0)
					freed = true;
				if (freed)
					continue;
			}
		}
		const uint32_t after_state = pg_atomic_read_u32(&segment->state);
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			break;
		if (after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			after_state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
		{
			ctx.PollLeaderWork();
			pg_usleep(100L);
			continue;
		}
		YAAP_ERROR("pg_yaap: delim segment reload entered invalid state");
	}
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
		!DsaPointerIsValid(segment->payload_dp))
		YAAP_ERROR("pg_yaap: delim segment is not readable");
	return true;
}

static bool
AcquireDelimSegmentLease(ExecCtx &ctx,
                         dsa_pointer arena_dp,
                         buffer::YaapSharedSegmentDesc *segment,
                         const buffer::YaapSegmentHandle &handle,
                         buffer::YaapSharedSegmentReadLease *lease)
{
	if (segment == nullptr || lease == nullptr)
		YAAP_ERROR("pg_yaap: delim segment descriptor missing");
	if (PipelineCancelRequested(ctx))
		return false;
	const dsa_pointer large_arena_dp = ctx.control != nullptr
		? ctx.control->large_shared_segment_arena_root : InvalidDsaPointer;
	const dsa_pointer std_arena_dp = ctx.control != nullptr
		? ctx.control->shared_segment_arena_root : arena_dp;
	SharedFileSet *fileset = ctx.control != nullptr ? &ctx.control->spill_fileset : nullptr;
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
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				ctx.PollLeaderWork();
				pg_usleep(100L);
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
		YAAP_ERROR("pg_yaap: delim segment retire state missing");
	const dsa_pointer first_dp = part.segment_first_desc_dp;
	/* Clear segment & TDC pointers before changing segment_backed=false so
	 * ReleasePartitionBacking never mistakes a retired segment payload_dp
	 * for a flat charged TDC (double-free + buffer accounting underflow). */
	part.tdc_dp = InvalidDsaPointer;
	part.segment_first_desc_dp = InvalidDsaPointer;
	part.segment_desc_dp = InvalidDsaPointer;
	part.segment_backed = false;
	const uint32_t unretired = buffer::YaapSegmentRetireChain(
		ctx.dsa,
		state,
		part.segment_arena_dp,
		first_dp,
		/*discard_payload=*/buffer::YaapBufferOverSoftLimit(state),
		[&]() {
			if (!PipelineCancelRequested(ctx))
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
			ctx.PollLeaderWork();
			pg_usleep(100L);
		},
		/*max_attempts_per_segment=*/10000,
		"delim segment chain");
	Assert(unretired == 0);
	(void) unretired;
}

}  // namespace

int
ExecDelimScan::MaxThreads(ExecCtx &ctx) const
{
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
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
	const dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp_)
		? shared_payload_dp_
		: LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	state->partitions = ResolvePartitions(ctx.dsa, state->payload);
	state->partition_count = state->payload != nullptr ? state->payload->partition_count : 0;
	if (state->payload == nullptr || state->partitions == nullptr || state->partition_count == 0)
		YAAP_ERROR("pg_yaap: delim scan source payload not initialized");

	state->layout_dp = state->payload->layout_dp;
	state->layout = ResolveLayout(ctx.dsa, state->layout_dp);
	if (state->layout == nullptr)
	{
		if (state->partitions[0].segment_backed &&
			DsaPointerIsValid(state->partitions[0].segment_first_desc_dp))
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, state->partitions[0].segment_first_desc_dp));
			if (!EnsureDelimSegmentResident(ctx, state->partitions[0].segment_arena_dp, segment))
				return state;
			TupleDataCollection *seg_tdc = segment != nullptr && DsaPointerIsValid(segment->payload_dp)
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
		YAAP_ERROR("pg_yaap: delim scan source layout missing");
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
		elog(DEBUG1,
			 "pg_yaap delim scan enter op=%p source_partition=%u partition_count=%u finalized=%d",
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
			!DsaPointerIsValid(local.segment_desc_dp))
		{
			RetireDelimSegmentChain(ctx, global.partitions[local.source_partition]);
			local.segment_backed = false;
		}
		if (!DsaPointerIsValid(local.segment_desc_dp) &&
		    (local.tdc == nullptr || local.source_cursor >= local.row_count))
		{
			local.ResetReload();
			const uint32_t claimed = pg_atomic_fetch_add_u32(&global.payload->source_partition_next, 1);
			if (claimed >= global.partition_count)
				break;
			local.source_partition = claimed;
			local.source_cursor = 0;
			local.row_count = 0;
			local.tdc = nullptr;
			local.segment_desc_dp = InvalidDsaPointer;
			local.segment_row_cursor = 0;
			local.segment_backed = global.partitions[claimed].segment_backed;
			if (local.segment_backed)
				local.segment_desc_dp = global.partitions[claimed].segment_first_desc_dp;
			else
			{
				HashAggPartition &part = global.partitions[claimed];
				local.tdc = ResolveTdc(ctx.dsa, part.tdc_dp);
				if (local.tdc == nullptr &&
					DsaPointerIsValid(part.flat_spill_extent_dp) &&
					ctx.control != nullptr)
				{
					auto *extent = static_cast<buffer::YaapSpillExtent *>(
						dsa_get_address(ctx.dsa, part.flat_spill_extent_dp));
					if (extent != nullptr)
					{
						local.reloaded_tdc = nullptr;
						local.reload_mcxt = yaap::postgres::ScopedMemoryContext::Create(
							ctx.mcxt, "DelimFlatSourceReload", ALLOCSET_DEFAULT_SIZES);
						buffer::YaapSpillStore spill(local.reload_mcxt.get());
						spill.AttachSharedFileSet(&ctx.control->spill_fileset);
						local.reloaded_tdc = buffer::YaapSegmentedTdcReload(
							*extent, &spill, local.reload_mcxt.get(), global.layout_dp);
						spill.DeleteSharedFile(extent->file_name);
						if (local.reloaded_tdc != nullptr)
							local.reloaded_tdc->finalized = true;
						local.tdc = local.reloaded_tdc;
					}
					dsa_free(ctx.dsa, part.flat_spill_extent_dp);
					part.flat_spill_extent_dp = InvalidDsaPointer;
				}
				if (local.tdc == nullptr)
					YAAP_ERROR("pg_yaap: delim scan partition payload missing");
				if (!local.tdc->finalized)
					YAAP_ERROR("pg_yaap: delim scan partition not finalized before scan");
				local.row_count = pg_atomic_read_u32(&local.tdc->row_count);
			}
		}

		if (DsaPointerIsValid(local.segment_desc_dp))
		{
			HashAggPartition &part = global.partitions[local.source_partition];
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, local.segment_desc_dp));
			if (segment == nullptr)
				YAAP_ERROR("pg_yaap: delim segment descriptor missing");
			const buffer::YaapSegmentHandle handle{segment->arena_id,
				segment->segment_id, segment->generation};
			buffer::YaapSharedSegmentReadLease lease;
			if (!AcquireDelimSegmentLease(ctx, part.segment_arena_dp, segment, handle, &lease))
				break;
			auto *segment_tdc = const_cast<TupleDataCollection *>(
				static_cast<const TupleDataCollection *>(lease.data));
			const uint32_t segment_rows = pg_atomic_read_u32(&segment_tdc->row_count);
			yaap::postgres::InvokePgTryWithCleanup(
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
			const dsa_pointer next_seg_dp = segment->chain_next_dp;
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
