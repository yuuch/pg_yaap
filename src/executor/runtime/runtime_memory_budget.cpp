#include "runtime/runtime_memory_budget.hpp"

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "common/dsa_allocation.hpp"
#include "common/exec_error.hpp"
#include "common/trace_probe.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/plan_publication.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>

namespace pg_yaap::pipeline {

void
RuntimeAcquireExternalBytes(ExecCtx &ctx, uint64_t bytes, const char *what)
{
	if (bytes == 0 || ctx.dsa == nullptr || ctx.control == nullptr ||
	    !ShmemPtrIsValid(ctx.control->buffer_state_root))
		return;

	auto *budget = static_cast<buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
	if (budget == nullptr)
		return;

	uint32_t empty_retries = 0;
	while (!buffer::YaapBufferTryChargeExternalBytes(budget, bytes))
	{
		YaapCheckForInterrupts();
		uint64_t freed = 0;
		const uint64_t target = std::max<uint64_t>(bytes, 8u * 1024u * 1024u);
		YaapSpillFileSet *spill_fs = ctx.control->spill_fileset_initialized != 0
			? ctx.control->spill_fileset_ptr()
			: nullptr;
		if (ShmemPtrIsValid(ctx.control->large_shared_segment_arena_root))
		{
			freed += buffer::YaapSharedSegmentArenaEvictPublished(
				ctx.dsa,
				budget,
				ctx.control->large_shared_segment_arena_root,
				spill_fs,
				ctx.mcxt,
				target);
		}
		if (freed < target && ShmemPtrIsValid(ctx.control->shared_segment_arena_root))
		{
			freed += buffer::YaapSharedSegmentArenaEvictPublished(
				ctx.dsa,
				budget,
				ctx.control->shared_segment_arena_root,
				spill_fs,
				ctx.mcxt,
				target - freed);
		}
		if (freed > 0)
		{
			empty_retries = 0;
			continue;
		}
		if (++empty_retries >= 100)
		{
			YaapThrowError(
				YaapSqlState::kOutOfMemory,
				"pg_yaap: %s exceeds query memory limit (req=%llu res=%llu hard=%llu)",
				what != nullptr ? what : "runtime reservation",
				static_cast<unsigned long long>(bytes),
				static_cast<unsigned long long>(buffer::YaapBufferResidentBytes(budget)),
				static_cast<unsigned long long>(budget->hard_limit));
		}
		YaapTraceWaitScope backoff_scope = YaapTraceWaitBegin(
			YaapTraceCategory::MEMORY,
			YaapTraceWaitKind::MEMORY_RESERVATION_BACKOFF,
			bytes);
		std::this_thread::sleep_for(std::chrono::microseconds(200));
		YaapTraceWaitEnd(&backoff_scope);
	}
}

void
RuntimeReleaseExternalBytes(ExecCtx &ctx, uint64_t bytes)
{
	if (bytes == 0 || ctx.dsa == nullptr || ctx.control == nullptr ||
	    !ShmemPtrIsValid(ctx.control->buffer_state_root))
		return;

	auto *budget = static_cast<buffer::YaapBufferSharedState *>(
		YaapShmemGetAddress(ctx.dsa, ctx.control->buffer_state_root));
	if (budget != nullptr)
		buffer::YaapBufferReleaseExternalBytes(budget, bytes);
}

bool
RuntimeOverSoftMemoryLimit(const ExecCtx &ctx)
{
	return PipelineMemoryOverSoftLimit(ctx.dsa, ctx.control);
}

static constexpr uint8_t kTdcFlagBudgetCharged = 1u;

YaapShmemPtr
AllocateChargedTdc(ExecCtx &ctx,
                   uint32_t row_capacity,
                   uint32_t row_width,
                   YaapShmemPtr layout_dp,
                   uint32_t heap_capacity,
                   const char *what)
{
	const size_t raw_bytes = TupleDataCollectionCheckedAllocSize(
		row_capacity, row_width, heap_capacity);
	const uint64_t charged_bytes = YaapDsaSafeAllocBytes(raw_bytes);
	RuntimeAcquireExternalBytes(ctx, charged_bytes, what);
	YaapShmemPtr dp = kInvalidShmemPtr;
	try
	{
		dp = TupleDataCollectionAllocate(ctx.dsa, row_capacity, row_width, heap_capacity);
	}
	catch (...)
	{
		RuntimeReleaseExternalBytes(ctx, charged_bytes);
		throw;
	}
	auto *tdc = static_cast<TupleDataCollection *>(YaapShmemGetAddress(ctx.dsa, dp));
	TupleDataCollectionInit(tdc, row_capacity, row_width, layout_dp, heap_capacity);
	tdc->_pad[0] = kTdcFlagBudgetCharged;
	return dp;
}

void
FreeChargedTdc(ExecCtx &ctx, YaapShmemPtr tdc_dp)
{
	if (ctx.dsa == nullptr || !ShmemPtrIsValid(tdc_dp))
		return;
	auto *tdc = static_cast<TupleDataCollection *>(YaapShmemGetAddress(ctx.dsa, tdc_dp));
	uint64_t release_bytes = 0;
	if (tdc != nullptr && (tdc->_pad[0] & kTdcFlagBudgetCharged) != 0)
	{
		release_bytes = YaapDsaSafeAllocBytes(TupleDataCollectionAllocSize(
			tdc->row_capacity, tdc->row_width, tdc->heap_capacity));
	}
	YaapShmemFree(ctx.dsa, tdc_dp);
	if (release_bytes > 0)
		RuntimeReleaseExternalBytes(ctx, release_bytes);
}

YaapShmemPtr
SerializeTupleDataLayout(const TupleDataLayoutSpec &spec, YaapShmemArea *dsa)
{
	const uint32_t bytes = TupleDataLayoutSerializedBytes(spec);
	const YaapShmemPtr layout_dp = YaapDsaAllocateZero(dsa, bytes);
	TupleDataLayoutSerializeTo(spec, YaapShmemGetAddress(dsa, layout_dp), bytes);
	return layout_dp;
}

YaapShmemPtr
CloneTupleDataLayoutInDsa(const TupleDataLayout *src, YaapShmemArea *dsa)
{
	if (src == nullptr || src->total_bytes < offsetof(TupleDataLayout, columns))
		YaapThrowInternalError("pg_yaap: CloneTupleDataLayoutInDsa invalid source layout");
	const YaapShmemPtr layout_dp = YaapDsaAllocateZero(dsa, src->total_bytes);
	std::memcpy(YaapShmemGetAddress(dsa, layout_dp), src, src->total_bytes);
	return layout_dp;
}

void
StoreSharedPayloadOnDescriptor(const ExecOperator *op, YaapShmemPtr payload_dp)
{
	if (op == nullptr)
		return;
	SharedChannelState *ch = op->payload_channel();
	if (ch != nullptr)
		YaapAtomicWriteMembarrier(&ch->payload_dp, payload_dp);
}

void
ClearSharedPayloadOnDescriptor(const ExecOperator *op)
{
	StoreSharedPayloadOnDescriptor(op, kInvalidShmemPtr);
}

YaapShmemPtr
LoadSharedPayloadFromDescriptor(const ExecOperator *op)
{
	if (op == nullptr)
		return kInvalidShmemPtr;
	SharedChannelState *ch = op->payload_channel();
	if (ch == nullptr)
		return kInvalidShmemPtr;
	return YaapAtomicReadMembarrier(&ch->payload_dp);
}

}  // namespace pg_yaap::pipeline
