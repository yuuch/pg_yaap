#include "operators/sink/output_sink.hpp"

#include <algorithm>
#include <cstring>

extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "port/atomics.h"
#include "storage/ipc.h"
#include "storage/latch.h"
#include "storage/lwlock.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/snapmgr.h"
#include "utils/wait_event.h"
}

#include "postgres/compat/pg_cpp_guard.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "vector/pg_data_chunk.hpp"
#include "common/cancel.hpp"
#include "common/dsa_allocation.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

constexpr uint32_t kOutputRingSlotRowCapacity = 2048;
static uint32 wait_event_output = 0;

static inline bool
ResolveRowValueLocation(const TupleDataLayout *layout,
	                    uint16_t chunk_slot,
	                    TdcColumnKind expected_kind,
	                    const TdcColumnDesc *&column,
	                    const TdcAggregateDesc *&aggregate)
{
	column = nullptr;
	aggregate = nullptr;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].src_col_idx == chunk_slot &&
			layout->columns[i].kind == expected_kind)
		{
			column = &layout->columns[i];
			return true;
		}
	}
	if (chunk_slot >= layout->column_count)
	{
		const uint16_t agg_idx = chunk_slot - layout->column_count;
		if (agg_idx < layout->aggregate_count)
		{
			aggregate = &layout->aggregates[agg_idx];
			return true;
		}
	}
	return false;
}

static yaap::postgres::PgColumnCodecSpec
ResolveOutputCodecSpec(const ColumnSchema &col, Form_pg_attribute attr)
{
	using yaap::postgres::ClassifyPgTypeOidCodec;
	using yaap::postgres::PgCodecKind;
	using yaap::postgres::PgColumnCodecSpec;
	using yaap::core::PhysicalType;

	PgColumnCodecSpec spec = col.codec;
	if (attr == nullptr)
		return spec;

	const Oid out_oid = attr->atttypid;
	const int32 out_typmod = attr->atttypmod;
	if (spec.kind != PgCodecKind::kNone &&
		spec.pg_type_oid == static_cast<uint32_t>(out_oid) &&
		spec.pg_typmod == out_typmod)
		return spec;

	spec.pg_type_oid = static_cast<uint32_t>(out_oid);
	spec.pg_typmod = out_typmod;
	if (attr->attbyval && attr->attlen > 0)
		spec.byval_len = static_cast<uint8_t>(attr->attlen);
	else if (!attr->attbyval && attr->attlen > 0)
		spec.fixed_len = static_cast<uint16_t>(attr->attlen);

	if (col.logical_type.IsValid())
	{
		spec.physical_type = static_cast<uint8_t>(col.logical_type.physical_type);
		spec.scale = col.logical_type.scale;
		if (col.logical_type.fixed_byte_len > 0)
			spec.fixed_len = col.logical_type.fixed_byte_len;
	}
	else if (col.codec.kind == PgCodecKind::kNone)
	{
		spec.physical_type = static_cast<uint8_t>(yaap::core::CanonicalBankType(col.storage_phys));
	}

	const PhysicalType phys = static_cast<PhysicalType>(spec.physical_type);
	spec.kind = ClassifyPgTypeOidCodec(
		static_cast<uint32_t>(out_oid), phys, spec.fixed_len, spec.byval_len);
	if (spec.kind == PgCodecKind::kNone)
	{
		int32 base_mod = out_typmod;
		Oid base_oid = getBaseTypeAndTypmod(out_oid, &base_mod);
		if (OidIsValid(base_oid) && base_oid != out_oid)
		{
			spec.pg_type_oid = static_cast<uint32_t>(base_oid);
			spec.pg_typmod = base_mod;
			spec.kind = ClassifyPgTypeOidCodec(
				static_cast<uint32_t>(base_oid), phys, spec.fixed_len, spec.byval_len);
		}
	}
	return spec;
}

static inline Datum
EncodeInt64OutputValue(const ColumnSchema &col,
                       const yaap::postgres::PgColumnCodecSpec &spec,
                       int16_t scale,
                       int64_t value)
{
	if (ColumnSchemaIsDecimal(col))
		return yaap::postgres::PgEdgeCodec::EncodeScaledInt64SlotDatum(spec, value, scale);
	if (spec.kind == yaap::postgres::PgCodecKind::kNumericScaled)
		return yaap::postgres::PgEdgeCodec::EncodeScaledInt64SlotDatum(spec, value, 0);
	return yaap::postgres::PgEdgeCodec::EncodeInt64SlotDatum(spec, value);
}

static Datum
EncodeColumnFromRow(const ColumnSchema &col,
                    const yaap::postgres::PgColumnCodecSpec &spec,
                    const TupleDataLayout *layout,
                    const TupleDataCollection *tdc,
                    const uint8_t *row_ptr)
{
	using yaap::postgres::PgEdgeCodec;
	using yaap::core::PhysicalType;

	const TdcColumnDesc *layout_col = nullptr;
	const TdcAggregateDesc *layout_agg = nullptr;
	const TdcColumnKind expected_kind = PhysicalTypeToTdcKind(col.storage_phys);
	if (!ResolveRowValueLocation(layout, col.chunk_slot, expected_kind, layout_col, layout_agg))
		elog(ERROR, "pg_yaap: output chunk slot %u not present in row layout",
		     static_cast<unsigned>(col.chunk_slot));

	const uint16_t offset = layout_col != nullptr ? layout_col->offset : layout_agg->offset;
	auto read_agg_or_col = [&](auto *out_val) {
		using T = std::remove_pointer_t<decltype(out_val)>;
		if (layout_col != nullptr)
			std::memcpy(out_val, row_ptr + offset, sizeof(T));
		else
		{
			int64_t tmp = 0;
			std::memcpy(&tmp, row_ptr + offset, sizeof(tmp));
			*out_val = static_cast<T>(tmp);
		}
	};

	switch (yaap::core::CanonicalBankType(col.storage_phys))
	{
		case PhysicalType::INT8:
		{
			uint8_t value = 0;
			read_agg_or_col(&value);
			return PgEdgeCodec::EncodeUInt8SlotDatum(spec, value);
		}
		case PhysicalType::INT16:
		{
			int16_t value = 0;
			read_agg_or_col(&value);
			return PgEdgeCodec::EncodeInt16SlotDatum(spec, value);
		}
		case PhysicalType::INT32:
		{
			int32_t value = 0;
			read_agg_or_col(&value);
			return PgEdgeCodec::EncodeInt32SlotDatum(spec, value);
		}
		case PhysicalType::UINT32:
		{
			uint32_t value = 0;
			read_agg_or_col(&value);
			return PgEdgeCodec::EncodeUInt32SlotDatum(spec, value);
		}
		case PhysicalType::INT64:
		{
			int64_t value = 0;
			std::memcpy(&value, row_ptr + offset, sizeof(value));
			const int16_t scale = layout_col != nullptr
				? layout_col->numeric_scale
				: layout_agg->numeric_scale;
			return EncodeInt64OutputValue(col, spec, scale, value);
		}
		case PhysicalType::INT128:
		{
			NumericWideInt value{};
			std::memcpy(&value, row_ptr + offset, sizeof(value));
			const int16_t scale = layout_col != nullptr
				? layout_col->numeric_scale
				: layout_agg->numeric_scale;
			return PgEdgeCodec::EncodeWide128SlotDatum(spec, value, scale);
		}
		case PhysicalType::FLOAT32:
		{
			float value = 0.0f;
			if (layout_col == nullptr)
				elog(ERROR, "pg_yaap: float32 output slot %u missing row column",
				     static_cast<unsigned>(col.chunk_slot));
			std::memcpy(&value, row_ptr + offset, sizeof(value));
			return PgEdgeCodec::EncodeFloat32SlotDatum(spec, value);
		}
		case PhysicalType::FLOAT64:
		{
			double value = 0.0;
			if (layout_col == nullptr)
				elog(ERROR, "pg_yaap: float64 output slot %u missing row column",
				     static_cast<unsigned>(col.chunk_slot));
			std::memcpy(&value, row_ptr + offset, sizeof(value));
			return PgEdgeCodec::EncodeDoubleSlotDatum(spec, value);
		}
		case PhysicalType::STRING:
		{
			TdcStringRef ref{};
			std::memcpy(&ref, row_ptr + offset, sizeof(ref));
			const char *ptr = TdcStringRefDataPtr(ref,
				tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
			return PgEdgeCodec::EncodeStringSlotDatum(spec, ptr, ref.len);
		}
		default:
			break;
	}
	elog(ERROR, "pg_yaap: unknown storage_phys %u", static_cast<unsigned>(col.storage_phys));
	return (Datum) 0;
}

static inline Datum
EncodeColumnFromChunk(const ColumnSchema &col,
                      const yaap::postgres::PgColumnCodecSpec &spec,
                      int16_t scale,
                      const PipelineChunk &chunk,
                      uint16_t row_idx)
{
	using yaap::postgres::PgEdgeCodec;
	using yaap::core::PhysicalType;

	const uint8_t s = static_cast<uint8_t>(col.chunk_slot);
	switch (yaap::core::CanonicalBankType(col.storage_phys))
	{
		case PhysicalType::INT8:
			return PgEdgeCodec::EncodeUInt8SlotDatum(spec, chunk.get_uint8(s, row_idx));
		case PhysicalType::INT16:
			return PgEdgeCodec::EncodeInt16SlotDatum(spec, chunk.get_int16(s, row_idx));
		case PhysicalType::INT32:
			return PgEdgeCodec::EncodeInt32SlotDatum(spec, chunk.get_int32(s, row_idx));
		case PhysicalType::UINT32:
			return PgEdgeCodec::EncodeUInt32SlotDatum(spec, chunk.get_uint32(s, row_idx));
		case PhysicalType::INT64:
			return EncodeInt64OutputValue(col, spec, scale, chunk.get_int64(s, row_idx));
		case PhysicalType::INT128:
			return PgEdgeCodec::EncodeWide128SlotDatum(spec, chunk.get_int128(s, row_idx), scale);
		case PhysicalType::FLOAT32:
			return PgEdgeCodec::EncodeFloat32SlotDatum(spec, chunk.get_float32(s, row_idx));
		case PhysicalType::FLOAT64:
			return PgEdgeCodec::EncodeDoubleSlotDatum(spec, chunk.get_double(s, row_idx));
		case PhysicalType::STRING:
		{
			const VecStringRef &ref = chunk.get_string_ref(s, row_idx);
			const char *ptr = chunk.get_string_ptr(ref);
			return PgEdgeCodec::EncodeStringSlotDatum(spec, ptr, ref.len);
		}
		default:
			break;
	}
	elog(ERROR, "pg_yaap: unknown storage_phys %u", static_cast<unsigned>(col.storage_phys));
	return (Datum) 0;
}

static inline const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	return static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp));
}

static inline TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

static inline void
ResetSlotTdc(TupleDataCollection *tdc)
{
	pg_atomic_write_u32(&tdc->row_count, 0);
	pg_atomic_write_u32(&tdc->heap_used, 0);
	pg_atomic_write_u32(&tdc->scan_cursor, 0);
	tdc->finalized = false;
}

static inline void
WakeLeaderProcess(ExecCtx &ctx)
{
	if (ctx.control == nullptr || ctx.control->leader_pid == 0 ||
		ctx.control->leader_pid == MyProcPid)
		return;
	PGPROC *leader = BackendPidGetProc(ctx.control->leader_pid);
	if (leader != nullptr)
		SetLatch(&leader->procLatch);
}

static inline uint32_t
ComputeRingSlotCount(ExecCtx &ctx)
{
	return std::clamp<uint32_t>(2u * ExecutionWorkerCount(ctx), 4u, kMaxOutputRingSlots);
}

static void
InitializeOutputRingLocked(ExecCtx &ctx,
                           OutputSharedPayload *payload,
                           const TupleDataLayout *layout,
                           dsa_pointer layout_dp)
{
	if (payload->ring_initialized != 0 || payload->ring_needed == 0)
		return;

	const uint32_t slot_count = ComputeRingSlotCount(ctx);
	const uint32_t default_heap = TupleDataCollectionDefaultHeapCapacity(
		layout, kOutputRingSlotRowCapacity);

	payload->slot_count = slot_count;
	payload->default_heap_capacity = default_heap;
	payload->free_count = 0;
	payload->ready_head = 0;
	payload->ready_tail = 0;
	payload->ready_count = 0;
	payload->waiting_workers = 0;
	pg_atomic_write_u32(&payload->ready_slots_approx, 0);

	for (uint32_t i = 0; i < slot_count; ++i)
	{
		const dsa_pointer tdc_dp = TupleDataCollectionAllocate(
			ctx.dsa, kOutputRingSlotRowCapacity, layout->row_width, default_heap);
		if (!DsaPointerIsValid(tdc_dp))
			elog(ERROR, "pg_yaap: failed to allocate output ring slot %u", i);
		auto *tdc = ResolveTdc(ctx.dsa, tdc_dp);
		TupleDataCollectionInit(tdc, kOutputRingSlotRowCapacity,
			layout->row_width, layout_dp, default_heap);
		payload->slot_tdcs[i] = tdc_dp;
		payload->free_stack[i] = i;
		payload->free_count = i + 1;
	}
	payload->ring_initialized = 1;
}

static bool
AcquireFreeSlot(ExecCtx &ctx,
                OutputSharedPayload *payload,
                OutputLocalState &local)
{
	if (wait_event_output == 0)
		wait_event_output = WaitEventExtensionNew("pg_yaap output");

	for (;;)
	{
		if (pg_atomic_read_u32(&payload->receiver_done) != 0 || PipelineCancelRequested(ctx))
			return false;

		LWLockAcquire(&payload->mutex, LW_EXCLUSIVE);
		if (pg_atomic_read_u32(&payload->receiver_done) != 0)
		{
			LWLockRelease(&payload->mutex);
			return false;
		}
		if (payload->free_count > 0)
		{
			const uint32_t slot_idx = payload->free_stack[--payload->free_count];
			const dsa_pointer tdc_dp = payload->slot_tdcs[slot_idx];
			LWLockRelease(&payload->mutex);

			local.leased_slot = slot_idx;
			local.leased_tdc = ResolveTdc(ctx.dsa, tdc_dp);
			local.leased_oversized =
				local.leased_tdc->heap_capacity > payload->default_heap_capacity;
			return true;
		}

		/* Reset MyLatch before registering wait so any concurrent Leader
		 * WakeRegisteredWorkers() arriving after unlock cannot be missed. */
		ResetLatch(MyLatch);
		payload->waiting_workers++;
		LWLockRelease(&payload->mutex);

		WakeLeaderProcess(ctx);

		const int rc = WaitLatch(MyLatch,
			WL_LATCH_SET | WL_TIMEOUT | WL_EXIT_ON_PM_DEATH,
			1L,
			wait_event_output);
		ResetLatch(MyLatch);

		LWLockAcquire(&payload->mutex, LW_EXCLUSIVE);
		if (payload->waiting_workers > 0)
			payload->waiting_workers--;
		LWLockRelease(&payload->mutex);

		if (rc & WL_POSTMASTER_DEATH)
			proc_exit(1);

		CHECK_FOR_INTERRUPTS();
		if (ctx.control != nullptr && ctx.control->leader_pid != 0 &&
			ctx.control->leader_pid != MyProcPid &&
			BackendPidGetProc(ctx.control->leader_pid) == nullptr)
			return false;
	}
}

static bool
PublishLeasedSlot(ExecCtx &ctx,
                  OutputSharedPayload *payload,
                  OutputLocalState &local)
{
	if (local.leased_slot == UINT32_MAX)
		return pg_atomic_read_u32(&payload->receiver_done) == 0;

	const uint32_t slot_idx = local.leased_slot;
	TupleDataCollection *tdc = local.leased_tdc;
	const uint32_t rows = tdc != nullptr ? pg_atomic_read_u32(&tdc->row_count) : 0;

	bool wake_leader = false;
	bool keep_running = true;

	LWLockAcquire(&payload->mutex, LW_EXCLUSIVE);
	const bool done = pg_atomic_read_u32(&payload->receiver_done) != 0;
	if (done || rows == 0)
	{
		if (tdc != nullptr)
			ResetSlotTdc(tdc);
		payload->free_stack[payload->free_count++] = slot_idx;
		keep_running = !done;
	}
	else
	{
		const uint32_t prev_ready = payload->ready_count;
		payload->ready_ring[payload->ready_tail] = slot_idx;
		payload->ready_tail = (payload->ready_tail + 1) % payload->slot_count;
		payload->ready_count++;
		pg_atomic_write_u32(&payload->ready_slots_approx, payload->ready_count);
		wake_leader = (prev_ready == 0 || payload->free_count <= 1);
	}
	LWLockRelease(&payload->mutex);

	local.leased_slot = UINT32_MAX;
	local.leased_tdc = nullptr;
	local.leased_oversized = false;

	if (wake_leader)
		WakeLeaderProcess(ctx);
	return keep_running;
}

}  /* namespace */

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
                          uint32_t output_run_event_id,
                          bool ring_needed,
                          dsa_pointer input_schema_dp,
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
	output_run_event_id_ = output_run_event_id;
	input_schema_dp_ = input_schema_dp;
	layout_dp_ = layout_dp;
	shared_payload_dp_ = shared_payload_dp;

	if (!DsaPointerIsValid(input_schema_dp_) ||
		!DsaPointerIsValid(layout_dp_) ||
		!DsaPointerIsValid(shared_payload_dp_) ||
		ctx_.dsa == nullptr)
		elog(ERROR, "pg_yaap: LeaderOutputSession missing DSA descriptors");

	schema_ = static_cast<const SchemaDescriptor *>(
		dsa_get_address(ctx_.dsa, input_schema_dp_));
	layout_ = ResolveLayout(ctx_.dsa, layout_dp_);
	shared_payload_ = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx_.dsa, shared_payload_dp_));
	if (schema_ == nullptr || layout_ == nullptr || shared_payload_ == nullptr)
		elog(ERROR, "pg_yaap: LeaderOutputSession failed to resolve DSA descriptors");

	shared_payload_->ring_needed = ring_needed ? 1 : 0;
	initialized_ = true;
}

void
LeaderOutputSession::SetRingNeeded(bool ring_needed)
{
	if (initialized_ && shared_payload_ != nullptr && shared_payload_->ring_initialized == 0)
		shared_payload_->ring_needed = ring_needed ? 1 : 0;
}

void
LeaderOutputSession::ReleaseSlotAndRowContext()
{
	if (cleaned_up_)
		return;
	cleaned_up_ = true;

	MemoryContext prev = CurrentMemoryContext;
	if (slot_ != nullptr)
	{
		ExecDropSingleTupleTableSlot(slot_);
		slot_ = nullptr;
	}
	if (row_context_ != nullptr)
	{
		if (prev == row_context_)
			MemoryContextSwitchTo(receiver_mcxt_ != nullptr ? receiver_mcxt_ : TopMemoryContext);
		MemoryContextDelete(row_context_);
		row_context_ = nullptr;
	}
	if (out_specs_ != nullptr)
	{
		pfree(out_specs_);
		out_specs_ = nullptr;
	}
	if (out_scales_ != nullptr)
	{
		pfree(out_scales_);
		out_scales_ = nullptr;
	}
}

void
LeaderOutputSession::Startup()
{
	if (!initialized_ || started_)
		return;
	if (dest_ == nullptr)
		return;
	if (tupdesc_ == nullptr)
		elog(ERROR, "pg_yaap: output tupdesc is null");

	receiver_mcxt_ = (query_desc_ != nullptr && query_desc_->estate != nullptr)
		? query_desc_->estate->es_query_cxt
		: CurrentMemoryContext;

	const uint16_t natts = schema_->n_columns;
	emit_natts_ = std::min<uint16_t>(natts, static_cast<uint16_t>(tupdesc_->natts));

	MemoryContext caller_mcxt = MemoryContextSwitchTo(receiver_mcxt_);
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
			if (!ResolveRowValueLocation(layout_, col.chunk_slot, expected_kind, layout_col, layout_agg))
				elog(ERROR, "pg_yaap: output chunk slot %u not present in row layout",
				     static_cast<unsigned>(col.chunk_slot));
			out_scales_[c] = layout_col != nullptr
				? layout_col->numeric_scale
				: layout_agg->numeric_scale;
		}
	}

	slot_ = MakeSingleTupleTableSlot(tupdesc_, &TTSOpsVirtual);
	row_context_ = AllocSetContextCreate(receiver_mcxt_,
		"YAAP output row", ALLOCSET_SMALL_SIZES);

	bool pushed_snapshot = false;
	if (snapshot_ != nullptr && !ActiveSnapshotSet())
	{
		PushActiveSnapshot(snapshot_);
		pushed_snapshot = true;
	}
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
			dest_->rStartup(dest_, operation_, tupdesc_);
		});
	}
	PG_FINALLY();
	{
		if (pushed_snapshot)
			PopActiveSnapshot();
		MemoryContextSwitchTo(caller_mcxt);
	}
	PG_END_TRY();

	started_ = true;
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
		if (auto *tdc = ResolveTdc(ctx_.dsa, shared_payload_->slot_tdcs[s]))
			ResetSlotTdc(tdc);
		shared_payload_->free_stack[shared_payload_->free_count++] = s;
	}
	pg_atomic_write_u32(&shared_payload_->ready_slots_approx, 0);

	if (control_ != nullptr && DsaPointerIsValid(control_->event_states_root) &&
		output_run_event_id_ < control_->event_count)
	{
		auto *events = static_cast<EventShmState *>(
			dsa_get_address(ctx_.dsa, control_->event_states_root));
		pg_atomic_write_u32(&events[output_run_event_id_].sink_saturated, 1);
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
	LWLockAcquire(&shared_payload_->mutex, LW_EXCLUSIVE);
	SignalReceiverDoneLocked();
	const bool wake = (shared_payload_->waiting_workers > 0);
	LWLockRelease(&shared_payload_->mutex);

	if (wake && queue_ != nullptr)
		queue_->WakeRegisteredWorkers();
}

bool
LeaderOutputSession::EmitChunkDirectInternal(PipelineChunk &in)
{
	YaapTraceScoped emit_scope(YaapTraceEventType::OUTPUT_EMIT, YaapTraceCategory::EXECUTION);
	MemoryContext caller_mcxt = CurrentMemoryContext;
	const uint16_t logical = in.logical_count();

	for (uint16_t r = 0; r < logical; ++r)
	{
		CHECK_FOR_INTERRUPTS();
		const uint16_t phys_r = in.physical_row(r);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		for (uint16_t c = 0; c < emit_natts_; ++c)
		{
			const ColumnSchema &col = schema_->columns[c];
			const bool is_null = in.is_null(static_cast<uint8_t>(col.chunk_slot), phys_r);
			slot_->tts_isnull[c] = is_null;
			slot_->tts_values[c] = is_null
				? (Datum) 0
				: EncodeColumnFromChunk(col, out_specs_[c], out_scales_[c], in, phys_r);
		}
		ExecStoreVirtualTuple(slot_);
		/* Switch to receiver_mcxt_ before receiveSlot so printtup caches under
		 * es_query_cxt while row_context_ retains temporary encoded Datums. */
		MemoryContextSwitchTo(receiver_mcxt_);
		const bool cont = dest_->receiveSlot(slot_, dest_);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		MemoryContextSwitchTo(caller_mcxt);
		MemoryContextReset(row_context_);

		if (!cont)
		{
			SignalReceiverDone();
			return false;
		}
	}
	return true;
}

bool
LeaderOutputSession::EmitChunkDirect(PipelineChunk &in)
{
	if (!started_ || finished_ || receiver_done_ || dest_ == nullptr)
		return false;
	if (in.logical_count() == 0)
		return true;

	if (snapshot_ != nullptr && !ActiveSnapshotSet())
	{
		MemoryContext caller_mcxt = CurrentMemoryContext;
		bool result = true;
		PushActiveSnapshot(snapshot_);
		PG_TRY();
		{
			result = yaap::postgres::InvokeWithCppToPgBridge([&]() {
				return EmitChunkDirectInternal(in);
			});
		}
		PG_FINALLY();
		{
			PopActiveSnapshot();
			MemoryContextSwitchTo(caller_mcxt);
		}
		PG_END_TRY();
		return result;
	}
	return EmitChunkDirectInternal(in);
}

bool
LeaderOutputSession::DrainOneSlot(TupleDataCollection *store)
{
	const uint32_t count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&store->row_count));
	MemoryContext caller_mcxt = CurrentMemoryContext;

	for (uint32_t r = 0; r < count; ++r)
	{
		CHECK_FOR_INTERRUPTS();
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
				: EncodeColumnFromRow(col, out_specs_[c], layout_, store, row_ptr);
		}
		ExecStoreVirtualTuple(slot_);
		MemoryContextSwitchTo(receiver_mcxt_);
		const bool cont = dest_->receiveSlot(slot_, dest_);
		MemoryContextSwitchTo(row_context_);
		ExecClearTuple(slot_);
		MemoryContextSwitchTo(caller_mcxt);
		MemoryContextReset(row_context_);

		if (!cont)
			return false;
	}
	return true;
}

bool
LeaderOutputSession::DrainReadyRingSlotsInternal()
{
	for (;;)
	{
		uint32_t slot_idx = UINT32_MAX;
		dsa_pointer tdc_dp = InvalidDsaPointer;

		LWLockAcquire(&shared_payload_->mutex, LW_EXCLUSIVE);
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
		auto *store = ResolveTdc(ctx_.dsa, tdc_dp);
		const bool cont = store != nullptr ? DrainOneSlot(store) : true;
		if (!cont)
		{
			if (store != nullptr)
				ResetSlotTdc(store);
			LWLockAcquire(&shared_payload_->mutex, LW_EXCLUSIVE);
			shared_payload_->free_stack[shared_payload_->free_count++] = slot_idx;
			SignalReceiverDoneLocked();
			const bool wake = (shared_payload_->waiting_workers > 0);
			LWLockRelease(&shared_payload_->mutex);

			if (wake && queue_ != nullptr)
				queue_->WakeRegisteredWorkers();
			return false;
		}

		dsa_pointer shrink_old_dp = InvalidDsaPointer;
		dsa_pointer shrink_new_dp = InvalidDsaPointer;
		const bool oversized = store != nullptr &&
			store->heap_capacity > shared_payload_->default_heap_capacity;
		if (oversized)
		{
			shrink_new_dp = TupleDataCollectionAllocate(
				ctx_.dsa, kOutputRingSlotRowCapacity,
				layout_->row_width, shared_payload_->default_heap_capacity);
			if (DsaPointerIsValid(shrink_new_dp))
			{
				auto *fresh = ResolveTdc(ctx_.dsa, shrink_new_dp);
				TupleDataCollectionInit(fresh, kOutputRingSlotRowCapacity,
					layout_->row_width, layout_dp_, shared_payload_->default_heap_capacity);
				shrink_old_dp = tdc_dp;
			}
			else
			{
				ResetSlotTdc(store);
			}
		}
		else if (store != nullptr)
		{
			ResetSlotTdc(store);
		}

		LWLockAcquire(&shared_payload_->mutex, LW_EXCLUSIVE);
		if (DsaPointerIsValid(shrink_old_dp) && DsaPointerIsValid(shrink_new_dp))
			shared_payload_->slot_tdcs[slot_idx] = shrink_new_dp;
		shared_payload_->free_stack[shared_payload_->free_count++] = slot_idx;
		const bool wake = (shared_payload_->waiting_workers > 0);
		LWLockRelease(&shared_payload_->mutex);

		if (DsaPointerIsValid(shrink_old_dp))
			dsa_free(ctx_.dsa, shrink_old_dp);
		if (wake && queue_ != nullptr)
			queue_->WakeRegisteredWorkers();
	}
	return !receiver_done_;
}

bool
LeaderOutputSession::DrainReadyRingSlots()
{
	if (!started_ || finished_ || receiver_done_ || dest_ == nullptr ||
		shared_payload_ == nullptr || shared_payload_->ring_initialized == 0)
		return !receiver_done_;

	if (pg_atomic_read_u32(&shared_payload_->ready_slots_approx) == 0)
		return true;

	if (snapshot_ != nullptr && !ActiveSnapshotSet())
	{
		MemoryContext caller_mcxt = CurrentMemoryContext;
		bool result = true;
		PushActiveSnapshot(snapshot_);
		PG_TRY();
		{
			result = yaap::postgres::InvokeWithCppToPgBridge([&]() {
				return DrainReadyRingSlotsInternal();
			});
		}
		PG_FINALLY();
		{
			PopActiveSnapshot();
			MemoryContextSwitchTo(caller_mcxt);
		}
		PG_END_TRY();
		return result;
	}
	return DrainReadyRingSlotsInternal();
}

void
LeaderOutputSession::Shutdown()
{
	if (finished_)
		return;
	finished_ = true;

	if (started_ && dest_ != nullptr)
	{
		MemoryContext caller_mcxt = MemoryContextSwitchTo(receiver_mcxt_);
		bool pushed_snapshot = false;
		if (snapshot_ != nullptr && !ActiveSnapshotSet())
		{
			PushActiveSnapshot(snapshot_);
			pushed_snapshot = true;
		}
		PG_TRY();
		{
			yaap::postgres::InvokeWithCppToPgBridge([&]() {
				dest_->rShutdown(dest_);
			});
		}
		PG_FINALLY();
		{
			if (pushed_snapshot)
				PopActiveSnapshot();
			MemoryContextSwitchTo(caller_mcxt);
		}
		PG_END_TRY();
	}

	ReleaseSlotAndRowContext();
}

void
LeaderOutputSession::CleanupOnError()
{
	finished_ = true;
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
	const dsa_pointer payload_dp =
		(desc_ && DsaPointerIsValid(desc_->body.output.shared_payload))
			? desc_->body.output.shared_payload
			: shared_payload_dp_;
	if (!DsaPointerIsValid(payload_dp) || ctx.dsa == nullptr)
		return false;

	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	return payload != nullptr && pg_atomic_read_u32(&payload->receiver_done) != 0;
}

void
OutputSink::InitializeSharedSinkState(ExecCtx &ctx)
{
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_)
		? layout_dp_ : (desc_ ? desc_->body.output.layout : InvalidDsaPointer);
	const dsa_pointer payload_dp =
		(desc_ && DsaPointerIsValid(desc_->body.output.shared_payload))
			? desc_->body.output.shared_payload
			: shared_payload_dp_;
	if (!DsaPointerIsValid(layout_dp) || !DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: OutputSink::InitializeSharedSinkState missing DSA references");

	const auto *layout = ResolveLayout(ctx.dsa, layout_dp);
	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (layout == nullptr || payload == nullptr)
		elog(ERROR, "pg_yaap: OutputSink::InitializeSharedSinkState resolve failed");

	if (payload->ring_needed == 0)
		return;

	LWLockAcquire(&payload->mutex, LW_EXCLUSIVE);
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
			InitializeOutputRingLocked(ctx, payload, layout, layout_dp);
		});
	}
	PG_FINALLY();
	{
		LWLockRelease(&payload->mutex);
	}
	PG_END_TRY();
}

std::unique_ptr<GlobalSinkState>
OutputSink::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<OutputGlobalState>();
	const dsa_pointer schema_dp = DsaPointerIsValid(input_schema_dp_)
		? input_schema_dp_ : (desc_ ? desc_->body.output.input_schema : InvalidDsaPointer);
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_)
		? layout_dp_ : (desc_ ? desc_->body.output.layout : InvalidDsaPointer);
	const dsa_pointer payload_dp =
		(desc_ && DsaPointerIsValid(desc_->body.output.shared_payload))
			? desc_->body.output.shared_payload
			: shared_payload_dp_;

	if (!DsaPointerIsValid(schema_dp) || !DsaPointerIsValid(layout_dp) ||
		!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: OutputSink::GetGlobalSinkState missing DSA references");

	state->input_schema = static_cast<const SchemaDescriptor *>(
		dsa_get_address(ctx.dsa, schema_dp));
	state->layout = ResolveLayout(ctx.dsa, layout_dp);
	state->layout_dp = layout_dp;
	state->shared_payload_dp = payload_dp;
	state->shared_payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (state->input_schema == nullptr || state->layout == nullptr ||
		state->shared_payload == nullptr)
		elog(ERROR, "pg_yaap: OutputSink::GetGlobalSinkState resolve failed");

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
		(void) PublishLeasedSlot(ctx, payload, local);
		return SinkResultType::FINISHED;
	}
	if (in.logical_count() == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (in.is_encoded())
		in.flatten();
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	if (payload->ring_initialized == 0)
		elog(ERROR, "pg_yaap: worker SinkChunk called before output ring initialized");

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
				if (!PublishLeasedSlot(ctx, payload, local))
					return SinkResultType::FINISHED;
			}
		}

		if (local.leased_slot == UINT32_MAX)
		{
			if (!AcquireFreeSlot(ctx, payload, local))
				return SinkResultType::FINISHED;
		}

		if (!TupleDataCollectionHasSpaceForAppend(local.leased_tdc, need_heap))
		{
			Assert(pg_atomic_read_u32(&local.leased_tdc->row_count) == 0);
			const uint32_t new_rows = TupleDataCollectionClampRowCapacity(
				kOutputRingSlotRowCapacity, global.layout->row_width, need_heap, 1);
			const uint32_t new_heap = std::max<uint32_t>(payload->default_heap_capacity, need_heap);
			const dsa_pointer new_dp = TupleDataCollectionAllocate(
				ctx.dsa, new_rows, global.layout->row_width, new_heap);
			if (!DsaPointerIsValid(new_dp))
				elog(ERROR, "pg_yaap: failed to allocate oversized output ring slot");
			auto *new_tdc = ResolveTdc(ctx.dsa, new_dp);
			TupleDataCollectionInit(new_tdc, new_rows,
				global.layout->row_width, global.layout_dp, new_heap);

			LWLockAcquire(&payload->mutex, LW_EXCLUSIVE);
			const dsa_pointer old_dp = payload->slot_tdcs[local.leased_slot];
			payload->slot_tdcs[local.leased_slot] = new_dp;
			LWLockRelease(&payload->mutex);

			if (DsaPointerIsValid(old_dp))
				dsa_free(ctx.dsa, old_dp);
			local.leased_tdc = new_tdc;
			local.leased_oversized = true;
		}

		uint8_t *row_ptr = nullptr;
		const uint32_t row_idx = TupleDataCollectionAppendRow(local.leased_tdc, &row_ptr);
		if (row_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: output ring slot unexpectedly full");
		std::memset(row_ptr, 0, global.layout->row_width);
		Scatter(global.layout, local.leased_tdc, row_ptr, in, r);
	}

	if (local.leased_tdc != nullptr &&
		(local.leased_oversized ||
		 pg_atomic_read_u32(&local.leased_tdc->row_count) >= kOutputRingSlotRowCapacity))
	{
		if (!PublishLeasedSlot(ctx, payload, local))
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
	(void) PublishLeasedSlot(ctx, global.shared_payload, local);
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
	const dsa_pointer payload_dp =
		(desc_ != nullptr && DsaPointerIsValid(desc_->body.output.shared_payload))
			? desc_->body.output.shared_payload
			: shared_payload_dp_;
	if (!DsaPointerIsValid(payload_dp) || ctx.dsa == nullptr)
		return;

	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (payload != nullptr && payload->ring_initialized != 0)
	{
		for (uint32_t i = 0; i < payload->slot_count && i < kMaxOutputRingSlots; ++i)
		{
			if (DsaPointerIsValid(payload->slot_tdcs[i]))
			{
				dsa_free(ctx.dsa, payload->slot_tdcs[i]);
				payload->slot_tdcs[i] = InvalidDsaPointer;
			}
		}
		payload->ring_initialized = 0;
	}

	shared_payload_dp_ = InvalidDsaPointer;
	ClearSharedPayloadOnDescriptor(this);
	dsa_free(ctx.dsa, payload_dp);
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
