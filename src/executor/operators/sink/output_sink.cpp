#include "operators/sink/output_sink.hpp"

#include <algorithm>
#include <cstring>

extern "C" {
#include "postgres.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "miscadmin.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
}

#include "operators/sink/output_codec.hpp"
#include "operators/sink/output_ring.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/runtime_dsm.hpp"
#include "vector/pg_data_chunk.hpp"

namespace pg_yaap {
namespace pipeline {

/* ----------------------------------------------------------------
 * LeaderOutputSession
 * ---------------------------------------------------------------- */

LeaderOutputSession::~LeaderOutputSession()
{
	ReleaseSlotAndRowContext();
}

void
LeaderOutputSession::Init(ExecCtx ctx,
                          QueryDesc *query_desc,
                          PipelineSharedControl *control,
                          DsmTaskQueue *queue,
                          uint32_t output_meta_pipeline_id,
                          bool ring_needed,
                          const SchemaDescriptor *input_schema,
                          const TupleDataLayout *layout,
                          dsa_pointer layout_dp,
                          dsa_pointer shared_payload_dp)
{
	ctx_ = ctx;
	query_desc_ = query_desc;
	dest_ = query_desc != nullptr ? query_desc->dest : nullptr;
	tupdesc_ = query_desc != nullptr ? query_desc->tupDesc : nullptr;
	operation_ = query_desc != nullptr ? static_cast<int>(query_desc->operation) : 0;
	snapshot_ = query_desc != nullptr ? query_desc->snapshot : nullptr;
	control_ = control;
	queue_ = queue;
	output_meta_pipeline_id_ = output_meta_pipeline_id;
	schema_ = input_schema;
	layout_ = layout;
	layout_dp_ = layout_dp;
	shared_payload_dp_ = shared_payload_dp;

	if (schema_ == nullptr || layout_ == nullptr ||
	    !DsaPointerIsValid(layout_dp_) ||
	    !DsaPointerIsValid(shared_payload_dp_) ||
	    ctx_.dsa == nullptr)
		YAAP_ERROR("pg_yaap: LeaderOutputSession missing descriptors");

	shared_payload_ = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx_.dsa, shared_payload_dp_));
	if (shared_payload_ == nullptr)
		YAAP_ERROR("pg_yaap: LeaderOutputSession failed to resolve DSA payload");

	shared_payload_->ring_needed = ring_needed ? 1 : 0;
	phase_ = Phase::INITIALIZED;
}

void
LeaderOutputSession::SetRingNeeded(bool ring_needed)
{
	if (phase_ >= Phase::INITIALIZED && shared_payload_ != nullptr && shared_payload_->ring_initialized == 0)
		shared_payload_->ring_needed = ring_needed ? 1 : 0;
}

void
LeaderOutputSession::ReleaseSlotAndRowContext()
{
	if (phase_ == Phase::CLEANED_UP)
		return;
	phase_ = Phase::CLEANED_UP;

	MemoryContext prev = CurrentMemoryContext;
	if (slot_ != nullptr)
	{
		TupleTableSlot *s = slot_;
		slot_ = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([s]() { ExecDropSingleTupleTableSlot(s); });
	}
	if (row_context_ != nullptr)
	{
		MemoryContext rc = row_context_;
		row_context_ = nullptr;
		if (prev == rc)
			MemoryContextSwitchTo(receiver_mcxt_ != nullptr ? receiver_mcxt_ : TopMemoryContext);
		yaap::postgres::InvokePgCleanupNoThrow([rc]() { MemoryContextDelete(rc); });
	}
	if (out_specs_ != nullptr)
	{
		auto *p = out_specs_;
		out_specs_ = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([p]() { pfree(p); });
	}
	if (out_scales_ != nullptr)
	{
		auto *p = out_scales_;
		out_scales_ = nullptr;
		yaap::postgres::InvokePgCleanupNoThrow([p]() { pfree(p); });
	}
}

void
LeaderOutputSession::Startup()
{
	if (phase_ != Phase::INITIALIZED)
		return;
	if (dest_ == nullptr)
		return;
	if (tupdesc_ == nullptr)
		YAAP_ERROR("pg_yaap: output tupdesc is null");

	receiver_mcxt_ = (query_desc_ != nullptr && query_desc_->estate != nullptr)
		? query_desc_->estate->es_query_cxt
		: CurrentMemoryContext;

	const uint16_t natts = schema_->n_columns;
	emit_natts_ = std::min<uint16_t>(natts, static_cast<uint16_t>(tupdesc_->natts));

	MemoryContext caller_mcxt = MemoryContextSwitchTo(receiver_mcxt_);
	struct CallerMcxtRestoreGuard {
		MemoryContext saved;
		~CallerMcxtRestoreGuard() noexcept { MemoryContextSwitchTo(saved); }
	} mcxt_guard{caller_mcxt};

	yaap::postgres::InvokePgKernelCall([&]() {
		if (emit_natts_ > 0)
		{
			out_specs_ = static_cast<yaap::postgres::PgColumnCodecSpec *>(
				palloc0(sizeof(yaap::postgres::PgColumnCodecSpec) * emit_natts_));
			out_scales_ = static_cast<int16_t *>(
				palloc0(sizeof(int16_t) * emit_natts_));
			for (uint16_t c = 0; c < emit_natts_; ++c)
			{
				const ColumnSchema &col = schema_->columns[c];
				out_specs_[c] = ResolveOutputCodecSpec(col, TupleDescAttr(tupdesc_, c));
				const TdcColumnDesc *layout_col = nullptr;
				const TdcAggregateDesc *layout_agg = nullptr;
				const TdcColumnKind expected_kind = PhysicalTypeToTdcKind(col.storage_phys);
				if (!ResolveOutputRowValueLocation(layout_, col.chunk_slot, expected_kind, layout_col, layout_agg))
					YAAP_ERROR("pg_yaap: output chunk slot %u not present in row layout",
					           static_cast<unsigned>(col.chunk_slot));
				out_scales_[c] = layout_col != nullptr
					? layout_col->numeric_scale
					: layout_agg->numeric_scale;
			}
		}

		slot_ = MakeSingleTupleTableSlot(tupdesc_, &TTSOpsVirtual);
		row_context_ = AllocSetContextCreate(receiver_mcxt_,
			"YAAP output row", ALLOCSET_SMALL_SIZES);
	});

	bool pushed_snapshot = false;
	if (snapshot_ != nullptr &&
	    !yaap::postgres::InvokePgKernelCall([]() { return ActiveSnapshotSet(); }))
	{
		yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(snapshot_); });
		pushed_snapshot = true;
	}
	try
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			dest_->rStartup(dest_, operation_, tupdesc_);
		});
	}
	catch (...)
	{
		if (pushed_snapshot)
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
		throw;
	}
	if (pushed_snapshot)
		yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });

	phase_ = Phase::STARTED;
}

void
LeaderOutputSession::SignalReceiverDoneLocked()
{
	receiver_done_ = true;
	pg_atomic_write_u32(&shared_payload_->receiver_done, 1);

	/* Return any queued unconsumed slots to free_stack so waiters can exit. */
	while (shared_payload_->ready_count > 0)
	{
		const uint32_t s = shared_payload_->ready_ring[shared_payload_->ready_head];
		shared_payload_->ready_head =
			(shared_payload_->ready_head + 1) % shared_payload_->slot_count;
		shared_payload_->ready_count--;
		if (auto *tdc = ResolveOutputRingTdc(ctx_.dsa, shared_payload_->slot_tdcs[s]))
			ResetOutputRingSlotTdc(tdc);
		shared_payload_->free_stack[shared_payload_->free_count++] = s;
	}
	pg_atomic_write_u32(&shared_payload_->ready_slots_approx, 0);

	if (control_ != nullptr && DsaPointerIsValid(control_->meta_pipeline_states_root) &&
	    output_meta_pipeline_id_ < control_->meta_pipeline_count)
	{
		auto *metas = static_cast<MetaPipelineShmState *>(
			dsa_get_address(ctx_.dsa, control_->meta_pipeline_states_root));
		pg_atomic_write_u32(&metas[output_meta_pipeline_id_].sink_saturated, 1);
	}
}

void
LeaderOutputSession::SignalReceiverDone()
{
	if (shared_payload_ == nullptr)
	{
		receiver_done_ = true;
		return;
	}
	YaapLWLockAcquireTraced(&shared_payload_->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
	SignalReceiverDoneLocked();
	const bool wake = (pg_atomic_read_u32(&shared_payload_->waiting_workers) > 0);
	LWLockRelease(&shared_payload_->mutex);

	if (wake && queue_ != nullptr)
		queue_->WakeRegisteredWorkers();
}

bool
LeaderOutputSession::EmitChunkDirectInternal(PipelineChunk &in,
											 uint16_t start_row,
											 uint16_t *out_next_row,
											 bool *out_interrupted)
{
	MemoryContext caller_mcxt = CurrentMemoryContext;
	const uint16_t logical = in.logical_count();
	*out_interrupted = false;

	for (uint16_t r = start_row; r < logical; ++r)
	{
		if (unlikely(InterruptPending))
		{
			/* Exit InvokePgKernelCall cleanly; caller calls CHECK_FOR_INTERRUPTS()
			 * inside its own InvokePgKernelCall so no C++ exception crosses PG_TRY. */
			*out_next_row = r;
			*out_interrupted = true;
			return true;
		}
		const uint16_t phys_r = in.physical_row(r);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		for (uint16_t c = 0; c < emit_natts_; ++c)
		{
			const ColumnSchema &col = schema_->columns[c];
			const bool is_null = in.is_null(col.chunk_slot, phys_r);
			slot_->tts_isnull[c] = is_null;
			slot_->tts_values[c] = is_null
				? (Datum) 0
				: EncodeOutputColumnFromChunk(col, out_specs_[c], out_scales_[c], in, phys_r);
		}
		for (int c = emit_natts_; c < tupdesc_->natts; ++c)
		{
			slot_->tts_isnull[c] = true;
			slot_->tts_values[c] = (Datum) 0;
		}
		ExecStoreVirtualTuple(slot_);
		MemoryContextSwitchTo(receiver_mcxt_);
		const bool cont = dest_->receiveSlot(slot_, dest_);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		MemoryContextSwitchTo(caller_mcxt);
		MemoryContextReset(row_context_);

		if (!cont)
		{
			*out_next_row = static_cast<uint16_t>(r + 1);
			SignalReceiverDone();
			return false;
		}
	}
	*out_next_row = logical;
	return true;
}

bool
LeaderOutputSession::EmitChunkDirect(PipelineChunk &in)
{
	if (phase_ != Phase::STARTED || receiver_done_ || dest_ == nullptr)
		return false;
	const uint16_t logical = in.logical_count();
	if (logical == 0)
		return true;

	auto run_loop = [&]() -> bool {
		uint16_t next_row = 0;
		while (next_row < logical)
		{
			bool interrupted = false;
			const bool cont = yaap::postgres::InvokePgKernelCall([&]() {
				return EmitChunkDirectInternal(in, next_row, &next_row, &interrupted);
			});
			if (unlikely(interrupted))
			{
				yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
				continue;
			}
			if (!cont)
				return false;
		}
		return true;
	};

	YaapTraceScoped emit_scope(YaapTraceEventType::OUTPUT_EMIT, YaapTraceCategory::EXECUTION);
	if (snapshot_ != nullptr &&
	    !yaap::postgres::InvokePgKernelCall([]() { return ActiveSnapshotSet(); }))
	{
		MemoryContext caller_mcxt = CurrentMemoryContext;
		yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(snapshot_); });
		bool result = true;
		try
		{
			result = run_loop();
		}
		catch (...)
		{
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
			MemoryContextSwitchTo(caller_mcxt);
			throw;
		}
		yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
		MemoryContextSwitchTo(caller_mcxt);
		return result;
	}
	return run_loop();
}

bool
LeaderOutputSession::DrainOneSlot(TupleDataCollection *store,
								  uint32_t start_row,
								  uint32_t *out_next_row,
								  bool *out_interrupted)
{
	const uint32_t count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&store->row_count));
	MemoryContext caller_mcxt = CurrentMemoryContext;
	*out_interrupted = false;

	for (uint32_t r = start_row; r < count; ++r)
	{
		if (unlikely(InterruptPending))
		{
			*out_next_row = r;
			*out_interrupted = true;
			return true;
		}
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(store, r);

		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		for (uint16_t c = 0; c < emit_natts_; ++c)
		{
			const ColumnSchema &col = schema_->columns[c];
			const bool is_null = TupleDataLayoutColumnIsNull(layout_, row_ptr, c);
			slot_->tts_isnull[c] = is_null;
			slot_->tts_values[c] = is_null
				? (Datum) 0
				: EncodeOutputColumnFromRow(col, out_specs_[c], layout_, store, row_ptr);
		}
		for (int c = emit_natts_; c < tupdesc_->natts; ++c)
		{
			slot_->tts_isnull[c] = true;
			slot_->tts_values[c] = (Datum) 0;
		}
		ExecStoreVirtualTuple(slot_);
		MemoryContextSwitchTo(receiver_mcxt_);
		const bool cont = dest_->receiveSlot(slot_, dest_);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		MemoryContextSwitchTo(caller_mcxt);
		MemoryContextReset(row_context_);

		if (!cont)
		{
			*out_next_row = r + 1;
			return false;
		}
	}
	*out_next_row = count;
	return true;
}

bool
LeaderOutputSession::DrainReadyRingSlotsInternal()
{
	for (;;)
	{
		uint32_t slot_idx = UINT32_MAX;
		dsa_pointer tdc_dp = InvalidDsaPointer;

		YaapLWLockAcquireTraced(&shared_payload_->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
		if (shared_payload_->ready_count > 0 && !receiver_done_)
		{
			slot_idx = shared_payload_->ready_ring[shared_payload_->ready_head];
			shared_payload_->ready_head =
				(shared_payload_->ready_head + 1) % shared_payload_->slot_count;
			shared_payload_->ready_count--;
			pg_atomic_write_u32(&shared_payload_->ready_slots_approx,
				shared_payload_->ready_count);
			tdc_dp = shared_payload_->slot_tdcs[slot_idx];
		}
		LWLockRelease(&shared_payload_->mutex);

		if (slot_idx == UINT32_MAX)
			break;

		YaapTraceScoped emit_scope(YaapTraceEventType::OUTPUT_EMIT, YaapTraceCategory::EXECUTION);
		auto *store = ResolveOutputRingTdc(ctx_.dsa, tdc_dp);
		auto release_slot_on_error = [&]() {
			if (store != nullptr)
				ResetOutputRingSlotTdc(store);
			YaapLWLockAcquireTraced(&shared_payload_->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
			shared_payload_->free_stack[shared_payload_->free_count++] = slot_idx;
			SignalReceiverDoneLocked();
			const bool wake = (pg_atomic_read_u32(&shared_payload_->waiting_workers) > 0);
			LWLockRelease(&shared_payload_->mutex);
			if (wake && queue_ != nullptr)
				queue_->WakeRegisteredWorkers();
		};
		bool cont = true;
		try
		{
			if (store != nullptr)
			{
				const uint32_t row_count = pg_atomic_read_u32(
					const_cast<pg_atomic_uint32 *>(&store->row_count));
				uint32_t next_row = 0;
				while (next_row < row_count)
				{
					bool interrupted = false;
					cont = yaap::postgres::InvokePgKernelCall([&]() {
						return DrainOneSlot(store, next_row, &next_row, &interrupted);
					});
					if (unlikely(interrupted))
					{
						yaap::postgres::InvokePgKernelCall([]() { CHECK_FOR_INTERRUPTS(); });
						continue;
					}
					if (!cont)
						break;
				}
			}
		}
		catch (...)
		{
			release_slot_on_error();
			throw;
		}
		if (!cont)
		{
			release_slot_on_error();
			return false;
		}

		dsa_pointer shrink_old_dp = InvalidDsaPointer;
		dsa_pointer shrink_new_dp = InvalidDsaPointer;
		const bool oversized = store != nullptr &&
			store->heap_capacity > shared_payload_->default_heap_capacity;
		if (oversized)
		{
			try
			{
				shrink_new_dp = AllocateChargedTdc(
					ctx_, kOutputRingSlotRowCapacity,
					layout_->row_width, layout_dp_,
					shared_payload_->default_heap_capacity,
					"output ring slot shrink");
			}
			catch (const yaap::postgres::PgKernelErrorException &e)
			{
				if (e.sqlerrcode() == ERRCODE_OUT_OF_MEMORY)
				{
					shrink_new_dp = InvalidDsaPointer;
				}
				else
				{
					release_slot_on_error();
					throw;
				}
			}
			catch (const yaap::postgres::YaapPgError &e)
			{
				if (e.sqlstate() == ERRCODE_OUT_OF_MEMORY)
				{
					shrink_new_dp = InvalidDsaPointer;
				}
				else
				{
					release_slot_on_error();
					throw;
				}
			}
			catch (...)
			{
				release_slot_on_error();
				throw;
			}
			if (DsaPointerIsValid(shrink_new_dp))
			{
				shrink_old_dp = tdc_dp;
			}
			else
			{
				ResetOutputRingSlotTdc(store);
			}
		}
		else if (store != nullptr)
		{
			ResetOutputRingSlotTdc(store);
		}

		YaapLWLockAcquireTraced(&shared_payload_->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
		if (DsaPointerIsValid(shrink_old_dp) && DsaPointerIsValid(shrink_new_dp))
			shared_payload_->slot_tdcs[slot_idx] = shrink_new_dp;
		shared_payload_->free_stack[shared_payload_->free_count++] = slot_idx;
		const bool wake = (pg_atomic_read_u32(&shared_payload_->waiting_workers) > 0);
		LWLockRelease(&shared_payload_->mutex);

		if (DsaPointerIsValid(shrink_old_dp))
			FreeChargedTdc(ctx_, shrink_old_dp);
		if (wake && queue_ != nullptr)
			queue_->WakeRegisteredWorkers();
	}
	return !receiver_done_;
}

bool
LeaderOutputSession::DrainReadyRingSlots()
{
	if (phase_ != Phase::STARTED || receiver_done_ || dest_ == nullptr ||
	    shared_payload_ == nullptr || shared_payload_->ring_initialized == 0)
		return !receiver_done_;

	if (pg_atomic_read_u32(&shared_payload_->ready_slots_approx) == 0)
		return true;

	if (snapshot_ != nullptr &&
	    !yaap::postgres::InvokePgKernelCall([]() { return ActiveSnapshotSet(); }))
	{
		MemoryContext caller_mcxt = CurrentMemoryContext;
		yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(snapshot_); });
		bool result = true;
		try
		{
			result = DrainReadyRingSlotsInternal();
		}
		catch (...)
		{
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
			MemoryContextSwitchTo(caller_mcxt);
			throw;
		}
		yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
		MemoryContextSwitchTo(caller_mcxt);
		return result;
	}
	return DrainReadyRingSlotsInternal();
}

void
LeaderOutputSession::Shutdown()
{
	if (phase_ >= Phase::FINISHED)
		return;
	const bool was_started = (phase_ == Phase::STARTED);
	phase_ = Phase::FINISHED;

	if (was_started && dest_ != nullptr)
	{
		MemoryContext caller_mcxt = MemoryContextSwitchTo(receiver_mcxt_);
		bool pushed_snapshot = false;
		if (snapshot_ != nullptr &&
		    !yaap::postgres::InvokePgKernelCall([]() { return ActiveSnapshotSet(); }))
		{
			yaap::postgres::InvokePgKernelCall([&]() { PushActiveSnapshot(snapshot_); });
			pushed_snapshot = true;
		}
		try
		{
			yaap::postgres::InvokePgKernelCall([&]() {
				dest_->rShutdown(dest_);
			});
		}
		catch (...)
		{
			if (pushed_snapshot)
				yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
			MemoryContextSwitchTo(caller_mcxt);
			throw;
		}
		if (pushed_snapshot)
			yaap::postgres::InvokePgKernelCall([]() { PopActiveSnapshot(); });
		MemoryContextSwitchTo(caller_mcxt);
	}

	ReleaseSlotAndRowContext();
}

void
LeaderOutputSession::CleanupOnError()
{
	if (phase_ < Phase::FINISHED)
		phase_ = Phase::FINISHED;
	ReleaseSlotAndRowContext();
}

/* ----------------------------------------------------------------
 * OutputSink
 * ---------------------------------------------------------------- */

int
OutputSink::MaxThreads(ExecCtx &ctx) const
{
	return static_cast<int>(ExecutionWorkerCount(ctx));
}

bool
OutputSink::IsSinkSaturated(ExecCtx &ctx) const
{
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = shared_payload_dp_;
	if (!DsaPointerIsValid(payload_dp) || ctx.dsa == nullptr)
		return false;

	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	return payload != nullptr && pg_atomic_read_u32(&payload->receiver_done) != 0;
}

void
OutputSink::InitializeSharedSinkState(ExecCtx &ctx)
{
	const TupleDataLayout *layout = layout_;
	const dsa_pointer layout_dp = layout_dp_;
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = shared_payload_dp_;
	if (layout == nullptr || !DsaPointerIsValid(layout_dp) || !DsaPointerIsValid(payload_dp))
		YAAP_ERROR("pg_yaap: OutputSink::InitializeSharedSinkState missing references");

	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (payload == nullptr)
		YAAP_ERROR("pg_yaap: OutputSink::InitializeSharedSinkState resolve failed");

	if (payload->ring_needed == 0)
		return;

	YaapLWLockAcquireTraced(&payload->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
	try
	{
		yaap::postgres::InvokePgKernelCall([&]() {
			InitializeOutputRingLocked(ctx, payload, layout, layout_dp);
		});
	}
	catch (...)
	{
		LWLockRelease(&payload->mutex);
		throw;
	}
	LWLockRelease(&payload->mutex);
}

std::unique_ptr<GlobalSinkState>
OutputSink::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<OutputGlobalState>();
	const dsa_pointer layout_dp = layout_dp_;
	dsa_pointer payload_dp = LoadSharedPayloadFromDescriptor(this);
	if (!DsaPointerIsValid(payload_dp))
		payload_dp = shared_payload_dp_;

	if (input_schema_ == nullptr || layout_ == nullptr ||
	    !DsaPointerIsValid(layout_dp) || !DsaPointerIsValid(payload_dp))
		YAAP_ERROR("pg_yaap: OutputSink::GetGlobalSinkState missing references");

	state->input_schema = input_schema_;
	state->layout = layout_;
	state->layout_dp = layout_dp;
	state->shared_payload_dp = payload_dp;
	state->shared_payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (state->shared_payload == nullptr)
		YAAP_ERROR("pg_yaap: OutputSink::GetGlobalSinkState resolve failed");

	return state;
}

std::unique_ptr<LocalSinkState>
OutputSink::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<OutputLocalState>();
}

SinkResultType
OutputSink::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	if (leader_session_ != nullptr)
	{
		return leader_session_->EmitChunkDirect(in)
			? SinkResultType::NEED_MORE_INPUT
			: SinkResultType::FINISHED;
	}

	auto &global = static_cast<OutputGlobalState &>(input.global_state);
	auto &local = static_cast<OutputLocalState &>(input.local_state);
	OutputSharedPayload *payload = global.shared_payload;

	if (pg_atomic_read_u32(&payload->receiver_done) != 0)
	{
		(void) PublishOutputRingLeasedSlot(ctx, payload, local);
		return SinkResultType::FINISHED;
	}
	if (in.logical_count() == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (in.is_encoded())
		in.flatten();
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (payload->ring_initialized == 0)
		YAAP_ERROR("pg_yaap: worker SinkChunk called before output ring initialized");

	for (uint16_t r = 0; r < in.count; ++r)
	{
		const uint32_t need_heap = TupleDataCollectionRequiredHeapBytesForChunkRow(
			global.layout, in, r);

		if (local.leased_tdc != nullptr)
		{
			const uint32_t cur_rows = pg_atomic_read_u32(&local.leased_tdc->row_count);
			if (cur_rows >= local.leased_tdc->row_capacity ||
			    !TupleDataCollectionHasSpaceForAppend(local.leased_tdc, need_heap))
			{
				if (!PublishOutputRingLeasedSlot(ctx, payload, local))
					return SinkResultType::FINISHED;
			}
		}

		if (local.leased_slot == UINT32_MAX)
		{
			if (!AcquireOutputRingFreeSlot(ctx, payload, local))
				return SinkResultType::FINISHED;
		}

		if (!TupleDataCollectionHasSpaceForAppend(local.leased_tdc, need_heap))
		{
			Assert(pg_atomic_read_u32(&local.leased_tdc->row_count) == 0);
			const uint32_t new_rows = TupleDataCollectionClampRowCapacity(
				kOutputRingSlotRowCapacity, global.layout->row_width, need_heap, 1);
			const uint32_t new_heap = std::max<uint32_t>(payload->default_heap_capacity, need_heap);
			const dsa_pointer new_dp = AllocateChargedTdc(
				ctx, new_rows, global.layout->row_width, global.layout_dp,
				new_heap, "output ring oversized slot");
			if (!DsaPointerIsValid(new_dp))
				YAAP_ERROR("pg_yaap: failed to allocate oversized output ring slot");
			auto *new_tdc = ResolveOutputRingTdc(ctx.dsa, new_dp);

			YaapLWLockAcquireTraced(&payload->mutex, LW_EXCLUSIVE, YaapTraceLockSite::OUTPUT_SINK);
			const dsa_pointer old_dp = payload->slot_tdcs[local.leased_slot];
			payload->slot_tdcs[local.leased_slot] = new_dp;
			LWLockRelease(&payload->mutex);

			if (DsaPointerIsValid(old_dp))
				FreeChargedTdc(ctx, old_dp);
			local.leased_tdc = new_tdc;
			local.leased_oversized = true;
		}

		uint8_t *row_ptr = nullptr;
		const uint32_t row_idx = TupleDataCollectionAppendRow(local.leased_tdc, &row_ptr);
		if (row_idx == TDC_INVALID_ROW_INDEX)
			YAAP_ERROR("pg_yaap: output ring slot unexpectedly full");
		std::memset(row_ptr, 0, global.layout->row_width);
		Scatter(global.layout, local.leased_tdc, row_ptr, in, r);
	}

	if (local.leased_tdc != nullptr &&
	    (local.leased_oversized ||
	     pg_atomic_read_u32(&local.leased_tdc->row_count) >= kOutputRingSlotRowCapacity ||
	     payload->slot_count <= ExecutionWorkerCount(ctx) ||
	     pg_atomic_read_u32(&payload->waiting_workers) > 0))
	{
		if (!PublishOutputRingLeasedSlot(ctx, payload, local))
			return SinkResultType::FINISHED;
	}

	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
OutputSink::FinishLocalSink(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	if (leader_session_ != nullptr)
		return SinkCombineResultType::FINISHED;

	if (input.local_state == nullptr)
		return SinkCombineResultType::FINISHED;
	auto &global = static_cast<OutputGlobalState &>(input.global_state);
	auto &local = *static_cast<OutputLocalState *>(input.local_state);
	(void) PublishOutputRingLeasedSlot(ctx, global.shared_payload, local);
	return SinkCombineResultType::FINISHED;
}

SinkCombineResultType
OutputSink::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	(void) ctx;
	(void) input;
	return SinkCombineResultType::FINISHED;
}

void
OutputSink::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	dsa_pointer payload_dp = shared_channel() != nullptr
		? LoadSharedPayloadFromDescriptor(this)
		: shared_payload_dp_;
	shared_payload_dp_ = InvalidDsaPointer;
	if (!DsaPointerIsValid(payload_dp) || ctx.dsa == nullptr)
		return;

	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	ReleaseOutputRingSlots(ctx, payload);

	ClearSharedPayloadOnDescriptor(this);
	dsa_free(ctx.dsa, payload_dp);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
