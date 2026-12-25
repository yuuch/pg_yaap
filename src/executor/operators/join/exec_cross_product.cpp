#include "operators/join/exec_cross_product.hpp"
#include "common/trace_probe.hpp"

extern "C" {
#include "postgres.h"
#include "miscadmin.h"
#include "utils/elog.h"
}

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <cstring>

#include "runtime/cancel.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"
#include "operators/join/exec_hash_join_fast_probe.hpp"
#include "runtime/pipeline.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "row_store/yaap_segmented_tdc.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static constexpr uint32_t kInitialCrossProductRows = 16384;

static uint32_t
EffectiveWorkerCount(const ExecCtx &ctx)
{
	if (ctx.control != nullptr && ctx.control->num_workers > 0)
		return ExecutionWorkerCount(ctx);
	return static_cast<uint32_t>(std::max(1, pg_yaap::GetExecRuntimeConfig().parallel_max_workers));
}

static CrossProductSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (!DsaPointerIsValid(payload_dp))
		return nullptr;
	return static_cast<CrossProductSharedPayload *>(dsa_get_address(dsa, payload_dp));
}



static TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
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
CrossProductSegmentFits(const ExecCtx &ctx, const TupleDataLayout *layout,
							uint32_t row_capacity, dsa_pointer *arena_dp)
{
	if (ctx.control == nullptr || layout == nullptr || arena_dp == nullptr ||
		!DsaPointerIsValid(ctx.control->shared_segment_arena_root))
		return false;
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, row_capacity);
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	dsa_pointer candidate = ctx.control->shared_segment_arena_root;
	auto *arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, candidate);
	if (arena == nullptr || required > arena->segment_size)
	{
		candidate = ctx.control->large_shared_segment_arena_root;
		arena = buffer::YaapSharedSegmentArenaResolve(ctx.dsa, candidate);
	}
	if (arena == nullptr || required > arena->segment_size)
		return false;
	*arena_dp = candidate;
	return true;
}

static void
InitCrossProductGlobalSegment(ExecCtx &ctx, CrossProductSharedPayload *payload,
								  dsa_pointer layout_dp, const TupleDataLayout *layout,
								  uint32_t row_capacity)
{
	auto *state = ResolveBufferState(ctx);
	dsa_pointer arena_dp = InvalidDsaPointer;
	if (state == nullptr || !CrossProductSegmentFits(ctx, layout, row_capacity, &arena_dp))
		return;
	const auto handle = yaap::postgres::InvokePgKernelCall([&]() {
		return buffer::YaapSharedSegmentArenaAllocate(ctx.dsa, state, arena_dp,
			ExecutionTaskSlot(ctx));
	});
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, handle);
	if (segment == nullptr)
		YAAP_ERROR("pg_yaap: cross product segment allocation failed");
	auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, segment->payload_dp));
	TupleDataCollectionInit(tdc, row_capacity, layout->row_width, layout_dp,
		TupleDataCollectionDefaultHeapCapacity(layout, row_capacity));
	payload->segment_arena_dp = arena_dp;
	payload->segment_first_desc_dp = segment->self_dp;
	payload->segment_desc_dp = segment->self_dp;
	payload->segment_id = handle.segment_id;
	payload->segment_generation = handle.generation;
	payload->segment_row_count = 0;
	payload->segment_backed = true;
}

static void
AcquireCrossProductSegmentRead(ExecCtx &ctx,
							   const CrossProductSharedPayload *payload,
							   buffer::YaapSharedSegmentDesc *segment,
							   buffer::YaapSharedSegmentReadLease *lease)
{
	if (payload == nullptr || segment == nullptr || lease == nullptr ||
		!DsaPointerIsValid(payload->segment_arena_dp))
		YAAP_ERROR("pg_yaap: cross product segment is missing");
	const dsa_pointer arena_dp = payload->segment_arena_dp;
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
		segment->generation};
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
		"cross product segment",
		20000u,
		[&]() -> bool {
			if (spill_fs == nullptr)
				return false;
			for (dsa_pointer sdp = payload->segment_first_desc_dp; DsaPointerIsValid(sdp);)
			{
				auto *other = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, sdp));
				if (other == nullptr)
					break;
				const dsa_pointer next_seg = other->chain_next_dp;
				if (other != segment &&
				    pg_atomic_read_u32(&other->readers) == 0 &&
				    buffer::YaapSegmentSpillSingleIfPublished(
						ctx.dsa, budget, arena_dp, other,
						spill_fs, ctx.mcxt, "crossproduct"))
				{
					return true;
				}
				sdp = next_seg;
			}
			return false;
		});
}

static CrossProductLocalBuildRegistryEntry *
ResolveLocalBuildRegistry(dsa_area *dsa, CrossProductSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_build_registry_dp))
		return nullptr;
	return static_cast<CrossProductLocalBuildRegistryEntry *>(
		dsa_get_address(dsa, payload->local_build_registry_dp));
}

static void
FreeDsaPointerIfValid(dsa_area *dsa, dsa_pointer *dp)
{
	if (dp != nullptr && DsaPointerIsValid(*dp))
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			dsa_free(dsa, *dp);
		});
		*dp = InvalidDsaPointer;
	}
}


static inline void
CopyBuildRow(const TupleDataLayout *layout,
	         const TupleDataCollection *src_tdc,
	         const uint8_t *src_row,
	         TupleDataCollection *dst_tdc,
	         uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row, "cross product build-row copy");
}

static bool
TdcNeedsGrowForChunkRow(const TupleDataLayout *layout,
	                   const TupleDataCollection *tdc,
	                   const PipelineChunk &chunk,
	                   uint16_t row_idx)
{
	return !TupleDataCollectionHasSpaceForAppend(
		tdc,
		TupleDataCollectionRequiredHeapBytesForChunkRow(layout, chunk, row_idx));
}

static bool
TdcNeedsGrowForStoredRow(const TupleDataLayout *layout,
	                    const TupleDataCollection *tdc,
	                    const TupleDataCollection *src_tdc,
	                    const uint8_t *src_row)
{
	return !TupleDataCollectionHasSpaceForAppend(
		tdc,
		TupleDataCollectionRequiredHeapBytesForRow(layout, src_tdc, src_row));
}

static dsa_pointer
AllocateChargedCrossProductTdc(ExecCtx &ctx,
                               uint32_t row_capacity,
                               uint32_t row_width,
                               uint32_t heap_capacity,
                               uint64_t *out_bytes,
                               const char *what)
{
	const uint64_t bytes = TupleDataCollectionCheckedAllocSize(
		row_capacity, row_width, heap_capacity);
	RuntimeAcquireExternalBytes(ctx, bytes, what);
	dsa_pointer dp = InvalidDsaPointer;
	try
	{
		dp = yaap::postgres::InvokePgKernelCall([&]() {
			return TupleDataCollectionAllocate(ctx.dsa, row_capacity, row_width, heap_capacity);
		});
	}
	catch (...)
	{
		RuntimeReleaseExternalBytes(ctx, bytes);
		throw;
	}
	if (out_bytes != nullptr)
		*out_bytes = bytes;
	return dp;
}

static TupleDataCollection *
GrowTdcCopyRows(ExecCtx &ctx,
	           const TupleDataLayout *layout,
	           dsa_pointer layout_dp,
	           TupleDataCollection *old_tdc,
	           uint32_t minimum_row_capacity,
	           uint32_t required_heap_bytes,
	           dsa_pointer *root_dp,
	           uint64_t *charged_bytes)
{
	if (layout == nullptr || old_tdc == nullptr)
		YAAP_ERROR("pg_yaap: cross product grow TDC missing layout/state");
	const uint32_t row_count = pg_atomic_read_u32(&old_tdc->row_count);
	const uint32_t old_capacity = old_tdc->row_capacity;
	uint32_t new_capacity = old_capacity;
	if (row_count >= old_capacity || minimum_row_capacity > old_capacity)
	{
		new_capacity = std::max<uint32_t>(
			minimum_row_capacity,
			old_capacity < (1u << 30) ? old_capacity * 2u : old_capacity);
	}
	const uint32_t min_rows = std::max<uint32_t>(row_count + 1u, 1u);
	new_capacity = TupleDataCollectionClampRowCapacity(
		new_capacity, layout->row_width, required_heap_bytes, min_rows);
	const uint32_t heap_capacity = TdcLayoutHasAnyString(layout)
		? TupleDataCollectionGrowHeapCapacity(layout, old_tdc, new_capacity, required_heap_bytes)
		: 0;
	if (new_capacity == old_tdc->row_capacity && heap_capacity == old_tdc->heap_capacity)
		YAAP_ERROR("pg_yaap: cross product TDC cannot grow further");
	uint64_t new_bytes = 0;
	dsa_pointer new_tdc_dp = AllocateChargedCrossProductTdc(ctx,
		new_capacity,
		layout->row_width,
		heap_capacity,
		&new_bytes,
		"cross product build TDC");
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, layout->row_width, layout_dp, heap_capacity);
	try
	{
		for (uint32_t row_idx = 0; row_idx < row_count; ++row_idx)
		{
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			uint8_t *dst = nullptr;
			if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
				YAAP_ERROR("pg_yaap: cross product grow TDC capacity copy failed");
			CopyBuildRow(layout, old_tdc, src, new_tdc, dst);
		}
	}
	catch (...)
	{
		yaap::postgres::InvokePgKernelCall([&]() { dsa_free(ctx.dsa, new_tdc_dp); });
		RuntimeReleaseExternalBytes(ctx, new_bytes);
		throw;
	}
	const dsa_pointer old_dp = *root_dp;
	const uint64_t old_bytes = charged_bytes != nullptr ? *charged_bytes : 0;
	*root_dp = new_tdc_dp;
	if (charged_bytes != nullptr)
		*charged_bytes = new_bytes;
	if (DsaPointerIsValid(old_dp))
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			dsa_free(ctx.dsa, old_dp);
		});
	}
	RuntimeReleaseExternalBytes(ctx, old_bytes);
	return new_tdc;
}

class CrossProductOperatorState final : public OperatorState {
public:
	bool initialized = false;
	bool current_input_drained = false;
	uint16_t probe_row_idx = 0;
	uint32_t build_row_idx = 0;
	dsa_pointer segment_desc_dp = InvalidDsaPointer;
	uint32_t segment_row_idx = 0;
	HashJoinFastProbeState output_state;
};

}  // namespace

SinkTaskPlan
ExecCrossProduct::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	(void) ctx; (void) run_tasks;
	/* Each complete RUN merges its private rows before it reports completion. */
	return {0, 0, false};
}

int
ExecCrossProduct::MaxThreads(ExecCtx &ctx) const
{
	dsa_pointer payload_dp = shared_payload_dp();
	CrossProductSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return 1;
	return std::max(1, static_cast<int>(payload->local_state_slot_count));
}


dsa_pointer
ExecCrossProduct::shared_payload_dp() const
{
	return shared_channel() != nullptr ? LoadSharedPayloadFromDescriptor(this) : shared_payload_dp_;
}

void
ExecCrossProduct::InitializeSharedSinkState(ExecCtx &ctx)
{
	const TupleDataLayout *right_layout = right_payload_layout_;
	if (right_layout == nullptr)
		YAAP_ERROR("pg_yaap: cross product missing build-side payload layout");

	dsa_pointer payload_dp = shared_payload_dp();
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (DsaPointerIsValid(payload_dp))
		return;

	payload_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa, sizeof(CrossProductSharedPayload));
	});
	CrossProductSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	payload->local_state_slot_count = EffectiveWorkerCount(ctx);
	payload->finalized = false;
	pg_atomic_init_u32(&payload->release_state, 0);
	payload->combined_row_count = 0;
	LWLockInitialize(&payload->mutex, LWTRANCHE_PARALLEL_QUERY_DSA);
	payload->local_build_registry_dp = yaap::postgres::InvokePgKernelCall([&]() {
		return dsa_allocate0(ctx.dsa,
			static_cast<size_t>(payload->local_state_slot_count) * sizeof(CrossProductLocalBuildRegistryEntry));
	});
	const uint32_t global_row_capacity =
		TupleDataCollectionInitialRowCapacity(max_rows_, 1u, kInitialCrossProductRows);
	InitCrossProductGlobalSegment(ctx, payload, right_payload_layout_dp_,
		right_layout, global_row_capacity);
	if (!payload->segment_backed)
	{
		const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(right_layout,
			global_row_capacity);
		payload->build_rows_dp = AllocateChargedCrossProductTdc(ctx,
			global_row_capacity,
			right_layout->row_width,
			heap_capacity,
			&payload->build_rows_charged_bytes,
			"cross product global build TDC");
		TupleDataCollectionInit(ResolveTdc(ctx.dsa, payload->build_rows_dp),
			global_row_capacity,
			right_layout->row_width,
			right_payload_layout_dp_,
			heap_capacity);
	}
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecCrossProduct::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<CrossProductGlobalSinkState>();
	state->dsa = ctx.dsa;
	state->right_layout_dp = right_payload_layout_dp_;
	state->shared_payload_dp = shared_payload_dp();
	if (!DsaPointerIsValid(state->shared_payload_dp))
		state->shared_payload_dp = LoadSharedPayloadFromDescriptor(this);
	state->right_layout = right_payload_layout_;
	if (state->right_layout == nullptr)
		YAAP_ERROR("pg_yaap: cross product missing build-side payload layout");

	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);
	if (state->payload == nullptr)
		YAAP_ERROR("pg_yaap: cross product shared payload missing");
	state->build_rows = state->payload->segment_backed ? nullptr :
		ResolveTdc(ctx.dsa, state->payload->build_rows_dp);
	if (!state->payload->segment_backed && state->build_rows == nullptr)
		YAAP_ERROR("pg_yaap: cross product global build rows missing");
	return state;
}

std::unique_ptr<LocalSinkState>
ExecCrossProduct::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<CrossProductGlobalSinkState &>(gstate);
	if (global.payload == nullptr || global.right_layout == nullptr)
		YAAP_ERROR("pg_yaap: cross product local sink state missing global payload");

	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionPartialSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		YAAP_ERROR("pg_yaap: cross product local build registry missing");

	auto state = std::make_unique<CrossProductLocalSinkState>();
	state->build_layout_dp = global.right_layout_dp;
	state->build_layout = global.right_layout;
	if (DsaPointerIsValid(registry[slot].build_rows_dp))
	{
		state->build_rows_dp = registry[slot].build_rows_dp;
		state->charged_bytes = registry[slot].charged_bytes;
		state->build_rows = ResolveTdc(ctx.dsa, state->build_rows_dp);
		if (state->build_rows == nullptr)
			YAAP_ERROR("pg_yaap: cross product registered local build rows missing");
		return state;
	}

	const uint32_t local_slot_count = std::max<uint32_t>(1, global.payload->local_state_slot_count);
	const uint32_t local_row_capacity =
		TupleDataCollectionInitialRowCapacity(max_rows_, local_slot_count, kInitialCrossProductRows);
	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(state->build_layout,
		local_row_capacity);
	state->build_rows_dp = AllocateChargedCrossProductTdc(ctx,
		local_row_capacity,
		state->build_layout->row_width,
		heap_capacity,
		&state->charged_bytes,
		"cross product local build TDC");
	state->build_rows = ResolveTdc(ctx.dsa, state->build_rows_dp);
	TupleDataCollectionInit(state->build_rows,
		local_row_capacity,
		state->build_layout->row_width,
		state->build_layout_dp,
		heap_capacity);
	if (state->build_rows == nullptr)
		YAAP_ERROR("pg_yaap: cross product local build rows allocation failed");

	registry[slot].build_rows_dp = state->build_rows_dp;
	registry[slot].charged_bytes = state->charged_bytes;
	return state;
}

SinkResultType
ExecCrossProduct::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	(void) ctx;
	auto &local = static_cast<CrossProductLocalSinkState &>(input.local_state);
	if (local.build_rows == nullptr || local.build_layout == nullptr)
		YAAP_ERROR("pg_yaap: cross product sink missing build rows/layout");

	for (uint16_t row_idx = 0; row_idx < in.count; ++row_idx)
	{
		if (TdcNeedsGrowForChunkRow(local.build_layout, local.build_rows, in, row_idx))
		{
			const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
				local.build_layout, in, row_idx);
			const uint32_t cur_rows = pg_atomic_read_u32(&local.build_rows->row_count);
			local.build_rows = GrowTdcCopyRows(ctx, local.build_layout, local.build_layout_dp,
				local.build_rows, cur_rows + 1u, req_heap, &local.build_rows_dp,
				&local.charged_bytes);
			auto &global = static_cast<CrossProductGlobalSinkState &>(input.global_state);
			auto *registry = ResolveLocalBuildRegistry(ctx.dsa, global.payload);
			const uint32_t slot = ExecutionPartialSlot(ctx);
			if (registry == nullptr || slot >= global.payload->local_state_slot_count)
				YAAP_ERROR("pg_yaap: cross product local registry missing after growth");
			registry[slot].build_rows_dp = local.build_rows_dp;
			registry[slot].charged_bytes = local.charged_bytes;
		}
		uint8_t *row_ptr = nullptr;
		if (TupleDataCollectionAppendRow(local.build_rows, &row_ptr) == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: cross product local build row capacity exceeded");
		ScatterGroupOnly(local.build_layout, local.build_rows, row_ptr, in, row_idx);
	}

	local.build_input_rows += in.count;
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecCrossProduct::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<CrossProductGlobalSinkState &>(input.global_state);
	if (input.local_state == nullptr)
		YAAP_ERROR("pg_yaap: cross product combine local state missing");
	auto &local = static_cast<CrossProductLocalSinkState &>(*input.local_state);
	if (local.build_rows == nullptr || global.payload == nullptr)
		YAAP_ERROR("pg_yaap: cross product combine build rows missing");

	const uint32_t local_row_count = pg_atomic_read_u32(&local.build_rows->row_count);
	if (global.payload->segment_backed)
	{
		if (local_row_count == 0)
			return SinkCombineResultType::FINISHED;
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global.payload->mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::CROSS_PRODUCT);
		yaap::postgres::InvokePgTryWithCleanup(
			[&]() {
				auto *first = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, global.payload->segment_first_desc_dp));
				auto *tail = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, global.payload->segment_desc_dp));
				if (first == nullptr || tail == nullptr)
					YAAP_ERROR("pg_yaap: cross product segment chain missing");
				uint32_t row_width = global.right_layout->row_width;
				uint32_t row_cap = std::min<uint32_t>(
					std::max<uint32_t>(1024u, max_rows_), kInitialCrossProductRows);
				uint32_t heap_cap = TupleDataCollectionDefaultHeapCapacity(
					global.right_layout, row_cap);
				if (pg_atomic_read_u32(&tail->state) ==
						static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL) &&
					DsaPointerIsValid(tail->payload_dp))
				{
					auto *tail_store = static_cast<TupleDataCollection *>(
						dsa_get_address(ctx.dsa, tail->payload_dp));
					row_width = tail_store->row_width;
					row_cap = tail_store->row_capacity;
					heap_cap = tail_store->heap_capacity;
				}
				buffer::YaapSegmentedTdc writer;
				buffer::YaapSegmentedTdcInit(&writer, global.payload->segment_arena_dp,
					global.right_layout_dp, ExecutionTaskSlot(ctx),
					row_width, row_cap, heap_cap);
				writer.first = {first->arena_id, first->segment_id, first->generation};
				writer.active = {tail->arena_id, tail->segment_id, tail->generation};
				writer.segment_count = 1;
				writer.row_count = global.payload->segment_row_count;
				for (uint32_t row_idx = 0; row_idx < local_row_count; ++row_idx)
				{
					const uint8_t *src_row = TupleDataCollectionGetRowConst(local.build_rows, row_idx);
					buffer::YaapSegmentedRowHandle handle;
					TupleDataCollection *dst_store = nullptr;
					uint8_t *dst_row = nullptr;
					const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
						global.right_layout, local.build_rows, src_row);
					const bool appended = yaap::postgres::InvokePgKernelCall([&]() {
						return buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, ResolveBufferState(ctx),
							&writer, req_heap, &handle, &dst_store, &dst_row);
					});
					if (!appended)
						YAAP_ERROR("pg_yaap: cross product segmented build append failed");
					CopyBuildRow(global.right_layout, local.build_rows, src_row, dst_store, dst_row);
					++global.payload->segment_row_count;
				}
				buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
				auto *new_tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
					global.payload->segment_arena_dp, writer.active);
				global.payload->segment_desc_dp = new_tail->self_dp;
				global.payload->segment_id = new_tail->segment_id;
				global.payload->segment_generation = new_tail->generation;
			
					},
			[&]() {
			LWLockRelease(&global.payload->mutex);
					});
		LWLockRelease(&global.payload->mutex);
		pg_atomic_write_u32(&local.build_rows->row_count, 0);
		pg_atomic_write_u32(&local.build_rows->heap_used, 0);
		return SinkCombineResultType::FINISHED;
	}
	volatile uint32_t row_idx = 0;
	while (row_idx < local_row_count)
	{
		if (PipelineCancelRequested(ctx))
			return SinkCombineResultType::FINISHED;
		const uint32_t batch_end = std::min(static_cast<uint32_t>(row_idx) + 64u, local_row_count);
		::pg_yaap::pipeline::YaapLWLockAcquireTraced(&global.payload->mutex, LW_EXCLUSIVE, ::pg_yaap::pipeline::YaapTraceLockSite::CROSS_PRODUCT);
		yaap::postgres::InvokePgTryWithCleanup(
			[&]() {
				/* Another completed RUN may have grown the shared TDC. The shared
				 * root is authoritative, not this task's earlier wrapper snapshot. */
				global.build_rows = ResolveTdc(ctx.dsa, global.payload->build_rows_dp);
				for (uint32_t cur = row_idx; cur < batch_end; ++cur, row_idx = cur)
				{
					const uint8_t *src_row = TupleDataCollectionGetRowConst(local.build_rows, cur);
					while (TdcNeedsGrowForStoredRow(global.right_layout,
							global.build_rows,
							local.build_rows,
							src_row))
					{
						const uint32_t req_heap = TupleDataCollectionRequiredHeapBytesForRow(
							global.right_layout, local.build_rows, src_row);
						const uint32_t cur_rows = pg_atomic_read_u32(&global.build_rows->row_count);
						global.build_rows = GrowTdcCopyRows(ctx, global.right_layout, global.right_layout_dp,
							global.build_rows, cur_rows + 1u, req_heap,
							&global.payload->build_rows_dp,
							&global.payload->build_rows_charged_bytes);
					}
					uint8_t *dst_row = nullptr;
					if (TupleDataCollectionAppendRow(global.build_rows, &dst_row) == TDC_INVALID_ROW_INDEX)
						YAAP_ERROR("pg_yaap: cross product global build row capacity exceeded during combine");
					CopyBuildRow(global.right_layout, local.build_rows, src_row, global.build_rows, dst_row);
				}
			
					},
			[&]() {
			LWLockRelease(&global.payload->mutex);
					});
		LWLockRelease(&global.payload->mutex);
	}
	pg_atomic_write_u32(&local.build_rows->row_count, 0);
	pg_atomic_write_u32(&local.build_rows->heap_used, 0);
	return SinkCombineResultType::FINISHED;
}

SinkCombineResultType
ExecCrossProduct::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	return Combine(ctx, input);
}

SinkFinalizeType
ExecCrossProduct::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<CrossProductGlobalSinkState &>(gstate);
	if (global.payload == nullptr || (!global.payload->segment_backed && global.build_rows == nullptr))
		YAAP_ERROR("pg_yaap: cross product finalize missing global state");
	global.payload->combined_row_count = global.payload->segment_backed
		? global.payload->segment_row_count
		: pg_atomic_read_u32(&global.build_rows->row_count);
	if (global.payload->segment_backed)
	{
		for (dsa_pointer desc_dp = global.payload->segment_first_desc_dp;
			 DsaPointerIsValid(desc_dp);)
		{
			auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, desc_dp));
			if (segment == nullptr)
				YAAP_ERROR("pg_yaap: cross product segment missing during finalize");
			const dsa_pointer next_dp = segment->chain_next_dp;
			const uint32_t seg_state = pg_atomic_read_u32(&segment->state);
			if (seg_state ==
				static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
			{
				if (!DsaPointerIsValid(segment->payload_dp))
					YAAP_ERROR("pg_yaap: cross product segment missing payload during finalize");
				auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa,
					segment->payload_dp));
				const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
				const uint32_t heap_used = pg_atomic_read_u32(&tdc->heap_used);
				const uint64_t used = offsetof(TupleDataCollection, rows) +
					static_cast<uint64_t>(heap_used > 0 ? tdc->row_capacity : row_count) *
						tdc->row_width +
					heap_used;
				tdc->finalized = true;
				buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
				buffer::YaapSharedSegmentSeal(segment);
				buffer::YaapSharedSegmentPublish(segment);
			}
			desc_dp = next_dp;
		}
	}
	else
	{
		TupleDataCollectionResetScan(global.build_rows);
		global.build_rows->finalized = true;
	}
	if (auto *buffer_state = ResolveBufferState(ctx);
		buffer_state != nullptr && buffer::YaapBufferOverSoftLimit(buffer_state) &&
		global.payload->segment_backed)
	{
		if (ctx.control == nullptr)
			YAAP_ERROR("pg_yaap: cross product spill control missing");
		(void) buffer::YaapSegmentSpillPublishedChain(
			ctx.dsa,
			buffer_state,
			global.payload->segment_arena_dp,
			global.payload->segment_first_desc_dp,
			&ctx.control->spill_fileset,
			ctx.mcxt,
			"crossproduct_global",
			/*force=*/true,
			/*stop_when_under_soft_limit=*/false);
	}
	pg_write_barrier();
	global.payload->finalized = true;
	if (global.payload->combined_row_count == 0 && shared_channel() != nullptr)
		pg_atomic_write_u32(&shared_channel()->short_circuited_empty, 1);
	if (pg_yaap::GetExecRuntimeConfig().trace_execution_path)
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			ereport(LOG,
				(errmsg("pg_yaap crossproduct finalize build_rows=%u payload_width=%u",
					global.payload->combined_row_count,
					global.right_layout != nullptr ? global.right_layout->row_width : 0)));
		});
	}
	(void) ctx;
	return SinkFinalizeType::READY;
}

bool
ExecCrossProduct::IsZeroOutputShortCircuited(ExecCtx &ctx) const
{
	if (shared_channel() != nullptr &&
	    pg_atomic_read_u32(&shared_channel()->short_circuited_empty) != 0)
		return true;
	const CrossProductSharedPayload *p = ResolvePayload(ctx.dsa, shared_payload_dp());
	if (p == nullptr || !p->finalized)
		return false;
	pg_read_barrier();
	return p->segment_backed ? (p->segment_row_count == 0) : (p->combined_row_count == 0);
}

std::unique_ptr<OperatorState>
ExecCrossProduct::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<CrossProductOperatorState>();
}

void
ExecCrossProduct::ReleaseBuildPayloadImpl(ExecCtx &ctx, bool force_at_query_end)
{
	dsa_pointer payload_dp = shared_payload_dp();
	CrossProductSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;
	if (!force_at_query_end && shared_channel() != nullptr)
	{
		uint32 cur = pg_atomic_read_u32(&shared_channel()->remaining_consumers);
		while (cur > 0)
		{
			if (pg_atomic_compare_exchange_u32(&shared_channel()->remaining_consumers, &cur, cur - 1))
			{
				if (cur > 1)
					return;
				break;
			}
		}
	}

	uint32 expected = 0;
	if (!pg_atomic_compare_exchange_u32(&payload->release_state, &expected, 1))
		return;

	auto *registry = ResolveLocalBuildRegistry(ctx.dsa, payload);
	if (registry != nullptr)
	{
		for (uint32_t i = 0; i < payload->local_state_slot_count; ++i)
		{
			const uint64_t lbytes = registry[i].charged_bytes;
			registry[i].charged_bytes = 0;
			FreeDsaPointerIfValid(ctx.dsa, &registry[i].build_rows_dp);
			RuntimeReleaseExternalBytes(ctx, lbytes);
		}
	}
	FreeDsaPointerIfValid(ctx.dsa, &payload->local_build_registry_dp);
	if (payload->segment_backed)
	{
		const uint32_t unretired = buffer::YaapSegmentRetireChain(
			ctx.dsa,
			ResolveBufferState(ctx),
			payload->segment_arena_dp,
			payload->segment_first_desc_dp,
			/*discard_payload=*/false,
			/*on_retry_poll=*/{},
			/*max_attempts_per_segment=*/50000,
			"cross product build chain");
		if (unretired > 0)
			elog(WARNING,
			     "pg_yaap: cross product build cleanup left %u pinned segment(s) unretired",
			     unretired);
	}
	else
	{
		const uint64_t gbytes = payload->build_rows_charged_bytes;
		payload->build_rows_charged_bytes = 0;
		FreeDsaPointerIfValid(ctx.dsa, &payload->build_rows_dp);
		RuntimeReleaseExternalBytes(ctx, gbytes);
	}
	ClearSharedPayloadOnDescriptor(this);
	shared_payload_dp_ = InvalidDsaPointer;
	pg_atomic_write_u32(&payload->release_state, 2);
	yaap::postgres::InvokePgKernelCall([&]() {
		dsa_free(ctx.dsa, payload_dp);
	});
}

void
ExecCrossProduct::ReleaseBuildPayloadAfterConsumerRun(ExecCtx &ctx)
{
	ReleaseBuildPayloadImpl(ctx, false);
}

void
ExecCrossProduct::ReleaseBuildPayloadAtQueryEnd(ExecCtx &ctx)
{
	ReleaseBuildPayloadImpl(ctx, true);
}

OperatorResultType
ExecCrossProduct::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	auto &op_state = static_cast<CrossProductOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}

	dsa_pointer payload_dp = shared_payload_dp();
	CrossProductSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr || !payload->finalized)
		YAAP_ERROR("pg_yaap: cross product probe ran before build/finalize completed");
	if (pg_atomic_read_u32(&payload->release_state) != 0)
		YAAP_ERROR("pg_yaap: cross product payload used after release");
	TupleDataCollection *build_rows = payload->segment_backed ? nullptr :
		ResolveTdc(ctx.dsa, payload->build_rows_dp);
	if (!payload->segment_backed && build_rows == nullptr)
		YAAP_ERROR("pg_yaap: cross product probe missing finalized build rows");
	const TupleDataLayout *build_row_layout = right_payload_layout_;
	if (build_row_layout == nullptr)
		YAAP_ERROR("pg_yaap: cross product probe missing build payload layout");
	const HashJoinOutputColumnDesc *output_columns = output_columns_;
	const uint16_t output_column_count = output_column_count_;
	if (output_columns == nullptr || output_column_count == 0)
		YAAP_ERROR("pg_yaap: cross product probe missing output column mapping");

	InitializeHashJoinFastProbeState(op_state.output_state,
		output_columns,
		output_column_count,
		build_row_layout,
		nullptr,
		nullptr,
		HashJoinMatchMode::INNER,
		false);
	const uint16_t probe_logical_count = in.logical_count();
	const uint16_t *probe_sel = in.has_selection ? in.sel_rows() : nullptr;
	struct SegmentReadLeaseGuard {
		dsa_area *dsa = nullptr;
		dsa_pointer arena_dp = InvalidDsaPointer;
		buffer::YaapSharedSegmentReadLease lease{};
		bool active = false;
		~SegmentReadLeaseGuard()
		{
			Release();
		}
		void Release() noexcept
		{
			if (active)
			{
				buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);
				active = false;
			}
		}
	};

	if (payload->segment_backed)
	{
		out.reset();
		if (DsaPointerIsValid(payload->segment_first_desc_dp))
		{
			auto *first_seg = static_cast<buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, payload->segment_first_desc_dp));
			if (first_seg != nullptr && !DsaPointerIsValid(first_seg->chain_next_dp))
			{
				SegmentReadLeaseGuard lease_guard{ctx.dsa, payload->segment_arena_dp, {}, false};
				AcquireCrossProductSegmentRead(ctx, payload, first_seg, &lease_guard.lease);
				lease_guard.active = true;
				auto *segment_tdc = const_cast<TupleDataCollection *>(
					static_cast<const TupleDataCollection *>(lease_guard.lease.data));
				const uint32_t row_count = pg_atomic_read_u32(&segment_tdc->row_count);
				uint16_t batch_count = 0;
				uint16_t matched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint8_t *matched_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
				const TupleDataCollection *matched_build_row_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
				if (row_count == 0)
				{
					op_state.probe_row_idx = probe_logical_count;
					op_state.segment_row_idx = 0;
				}
				while (op_state.probe_row_idx < probe_logical_count &&
					   batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
				{
					if (PipelineCancelRequestedEvery(ctx, op_state.probe_row_idx))
						break;
					const uint16_t phys_probe_row =
						(probe_sel != nullptr) ? probe_sel[op_state.probe_row_idx] : op_state.probe_row_idx;
					while (op_state.segment_row_idx < row_count &&
						   batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
					{
						matched_probe_rows[batch_count] = phys_probe_row;
						matched_build_rows[batch_count] =
							TupleDataCollectionGetRowConst(segment_tdc, op_state.segment_row_idx++);
						matched_build_row_tdcs[batch_count] = segment_tdc;
						++batch_count;
					}
					if (op_state.segment_row_idx >= row_count)
					{
						op_state.segment_row_idx = 0;
						++op_state.probe_row_idx;
					}
				}
				if (batch_count > 0)
				{
					CopyRowsByResolvedMappingBatch(in, matched_probe_rows, matched_build_row_tdcs,
						matched_build_rows, op_state.output_state.resolved_output_columns.data(),
						op_state.output_state.output_column_count, out, 0, batch_count);
					out.count = batch_count;
				}
				lease_guard.Release();
				if (op_state.probe_row_idx >= probe_logical_count)
				{
					op_state.probe_row_idx = 0;
					op_state.segment_desc_dp = InvalidDsaPointer;
					op_state.segment_row_idx = 0;
					op_state.current_input_drained = out.count > 0;
				}
				return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT
									 : OperatorResultType::NEED_MORE_INPUT;
			}
		}
		while (op_state.probe_row_idx < probe_logical_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
		{
			if (PipelineCancelRequestedEvery(ctx, op_state.probe_row_idx))
				break;
			if (!DsaPointerIsValid(op_state.segment_desc_dp))
				op_state.segment_desc_dp = payload->segment_first_desc_dp;
			const uint16_t phys_probe_row =
				(probe_sel != nullptr) ? probe_sel[op_state.probe_row_idx] : op_state.probe_row_idx;
			while (DsaPointerIsValid(op_state.segment_desc_dp) &&
				   out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
			{
				auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, op_state.segment_desc_dp));
				if (segment == nullptr)
					YAAP_ERROR("pg_yaap: cross product probe segment missing");
				SegmentReadLeaseGuard lease_guard{ctx.dsa, payload->segment_arena_dp, {}, false};
				AcquireCrossProductSegmentRead(ctx, payload, segment, &lease_guard.lease);
				lease_guard.active = true;
				auto *segment_tdc = const_cast<TupleDataCollection *>(
					static_cast<const TupleDataCollection *>(lease_guard.lease.data));
				const uint32_t row_count = pg_atomic_read_u32(&segment_tdc->row_count);
				if (op_state.segment_row_idx >= row_count)
				{
					lease_guard.Release();
					op_state.segment_desc_dp = segment->chain_next_dp;
					op_state.segment_row_idx = 0;
					continue;
				}
				uint16_t batch_count = 0;
				uint16_t matched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
				const uint8_t *matched_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
				const TupleDataCollection *matched_build_row_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
				while (op_state.segment_row_idx < row_count &&
					   out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
				{
					matched_probe_rows[batch_count] = phys_probe_row;
					matched_build_rows[batch_count] =
						TupleDataCollectionGetRowConst(segment_tdc, op_state.segment_row_idx++);
					matched_build_row_tdcs[batch_count] = segment_tdc;
					++batch_count;
				}
				if (batch_count > 0)
				{
					CopyRowsByResolvedMappingBatch(in, matched_probe_rows, matched_build_row_tdcs,
						matched_build_rows, op_state.output_state.resolved_output_columns.data(),
						op_state.output_state.output_column_count, out, out.count, batch_count);
					out.count += batch_count;
				}
				lease_guard.Release();
				if (op_state.segment_row_idx >= row_count)
				{
					op_state.segment_desc_dp = segment->chain_next_dp;
					op_state.segment_row_idx = 0;
				}
			}
			if (!DsaPointerIsValid(op_state.segment_desc_dp))
			{
				op_state.probe_row_idx++;
				op_state.segment_row_idx = 0;
			}
		}
		if (op_state.probe_row_idx >= probe_logical_count)
		{
			op_state.probe_row_idx = 0;
			op_state.segment_desc_dp = InvalidDsaPointer;
			op_state.segment_row_idx = 0;
			op_state.current_input_drained = out.count > 0;
		}
		return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
	}

	out.reset();
	const uint32_t build_row_count = pg_atomic_read_u32(&build_rows->row_count);
	while (op_state.probe_row_idx < probe_logical_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		if (PipelineCancelRequestedEvery(ctx, op_state.probe_row_idx))
			break;
		const uint16_t phys_probe_row =
			(probe_sel != nullptr) ? probe_sel[op_state.probe_row_idx] : op_state.probe_row_idx;
		uint16_t batch_count = 0;
		uint16_t matched_probe_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
		const uint8_t *matched_build_rows[PIPELINE_DEFAULT_CHUNK_SIZE];
		const TupleDataCollection *matched_build_row_tdcs[PIPELINE_DEFAULT_CHUNK_SIZE];
		while (op_state.build_row_idx < build_row_count &&
			   out.count + batch_count < PIPELINE_DEFAULT_CHUNK_SIZE)
		{
			matched_probe_rows[batch_count] = phys_probe_row;
			matched_build_rows[batch_count] = TupleDataCollectionGetRowConst(build_rows, op_state.build_row_idx);
			matched_build_row_tdcs[batch_count] = build_rows;
			++batch_count;
			++op_state.build_row_idx;
		}
		if (batch_count > 0)
		{
			CopyRowsByResolvedMappingBatch(in,
				matched_probe_rows,
				matched_build_row_tdcs,
				matched_build_rows,
				op_state.output_state.resolved_output_columns.data(),
				op_state.output_state.output_column_count,
				out,
				out.count,
				batch_count);
			out.count += batch_count;
		}
		if (op_state.build_row_idx >= build_row_count)
		{
			op_state.build_row_idx = 0;
			++op_state.probe_row_idx;
		}
	}

	if (op_state.probe_row_idx >= probe_logical_count)
	{
		op_state.probe_row_idx = 0;
		op_state.build_row_idx = 0;
		op_state.current_input_drained = out.count > 0;
	}

	if (out.count > 0 && pg_yaap::GetExecRuntimeConfig().trace_execution_path)
		ereport(LOG,
			(errmsg("pg_yaap crossproduct execute worker=%d probe_rows=%u out_rows=%u build_rows=%u",
				ctx.worker_index,
				in.count,
				out.count,
				build_row_count)));
	return out.count > 0 ? OperatorResultType::HAVE_MORE_OUTPUT : OperatorResultType::NEED_MORE_INPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
