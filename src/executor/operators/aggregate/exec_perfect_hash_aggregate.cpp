#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/yaap_atomics.hpp"
#include "common/dsa_allocation.hpp"
#include "operators/aggregate/exec_perfect_hash_aggregate.hpp"

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <array>
#include <cstring>

#include "vector/pipeline_chunk.hpp"
#include "runtime/cancel.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/runtime_dsm.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_spill_store.hpp"
namespace pg_yaap {
namespace pipeline {

namespace {

static inline void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	CopyRowWithHeap(layout, src_tdc, src_row, dst_tdc, dst_row, "perfect hash TDC copy");
}

static TupleDataCollection *
ResolveTdc(YaapShmemArea *dsa, YaapShmemPtr tdc_dp)
{
	if (!ShmemPtrIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(YaapShmemGetAddress(dsa, tdc_dp));
}

static PerfectHashAggSharedPayload *
ResolvePayload(YaapShmemArea *dsa, YaapShmemPtr payload_dp)
{
	if (!ShmemPtrIsValid(payload_dp))
		return nullptr;
	return static_cast<PerfectHashAggSharedPayload *>(YaapShmemGetAddress(dsa, payload_dp));
}

static PerfectHashLocalRegistryEntry *
ResolveLocalRegistry(YaapShmemArea *dsa, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->local_partitions_registry_dp))
		return nullptr;
	return static_cast<PerfectHashLocalRegistryEntry *>(
		YaapShmemGetAddress(dsa, payload->local_partitions_registry_dp));
}

static YaapShmemPtr
AllocateChargedPerfectHashTdc(ExecCtx &ctx,
                              uint32_t row_capacity,
                              uint32_t row_width,
                              uint32_t heap_capacity,
                              uint64_t *out_bytes,
                              const char *what)
{
	const uint64_t bytes = YaapDsaSafeAllocBytes(TupleDataCollectionCheckedAllocSize(
		row_capacity, row_width, heap_capacity));
	RuntimeAcquireExternalBytes(ctx, bytes, what);
	YaapShmemPtr dp = kInvalidShmemPtr;
	try
	{
		dp = ([&]() {
			return TupleDataCollectionAllocate(ctx.dsa, row_capacity, row_width, heap_capacity);
		})();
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

static uint32_t *
ResolveGlobalIndex(YaapShmemArea *dsa, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !ShmemPtrIsValid(payload->global_index_dp))
		return nullptr;
	return static_cast<uint32_t *>(YaapShmemGetAddress(dsa, payload->global_index_dp));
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
AcquirePerfectHashSegmentLease(ExecCtx &ctx,
                               PerfectHashAggSharedPayload *payload,
                               buffer::YaapSharedSegmentReadLease *lease)
{
	if (payload == nullptr || !payload->segment_backed || lease == nullptr)
		return false;
	if (PipelineCancelRequested(ctx))
		return false;
	const buffer::YaapSegmentHandle handle{payload->segment_arena_id,
		payload->segment_id, payload->segment_generation};
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, payload->segment_arena_dp, handle);
	if (segment == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash segment missing");
	struct CancelSignal {};
	const YaapShmemPtr large_arena_dp = ctx.control != nullptr
		? ctx.control->large_shared_segment_arena_root : kInvalidShmemPtr;
	const YaapShmemPtr std_arena_dp = ctx.control != nullptr
		? ctx.control->shared_segment_arena_root : payload->segment_arena_dp;
	YaapSpillFileSet *fileset = ctx.control != nullptr ? ctx.control->spill_fileset_ptr() : nullptr;
	try
	{
		buffer::YaapSegmentAcquireReadOrReload(
			ctx.dsa, ResolveBufferState(ctx),
			payload->segment_arena_dp, large_arena_dp, std_arena_dp,
			fileset, ctx.mcxt, segment, handle, lease,
			[&]() {
				if (PipelineCancelRequested(ctx))
					throw CancelSignal{};
				YaapCheckForInterrupts();
				ctx.PollLeaderWork();
				YaapSleepMicros(100L);
			},
			"perfect hash segment");
		return true;
	}
	catch (const CancelSignal &)
	{
		return false;
	}
}

static void
RetirePerfectHashSegmentWithRetry(ExecCtx &ctx, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !payload->segment_backed || payload->segment_retired)
		return;
	auto *state = ResolveBufferState(ctx);
	if (state == nullptr || !ShmemPtrIsValid(payload->segment_arena_dp))
		YaapThrowInternalError("pg_yaap: perfect hash segment retire missing buffer state");
	const buffer::YaapSegmentHandle handle{payload->segment_arena_id,
		payload->segment_id, payload->segment_generation};
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, payload->segment_arena_dp, handle);
	if (segment == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash segment descriptor missing on retire");
	for (uint32_t attempt = 0; attempt < 10000; ++attempt)
	{
		buffer::YaapSegmentSealPublishIfWritable(segment);
		if (buffer::YaapSharedSegmentRetire(ctx.dsa, state, payload->segment_arena_dp, handle))
		{
			payload->segment_retired = true;
			payload->global_tdc_dp = kInvalidShmemPtr;
			return;
		}
		const uint32_t st = YaapAtomicReadMembarrier(&segment->state);
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RETIRED) ||
			segment->generation != handle.generation)
		{
			payload->segment_retired = true;
			payload->global_tdc_dp = kInvalidShmemPtr;
			return;
		}
		if (st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLING) ||
			st == static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING))
		{
			if (!PipelineCancelRequested(ctx))
				YaapCheckForInterrupts();
			ctx.PollLeaderWork();
			YaapSleepMicros(100L);
			continue;
		}
		break;
	}
	YaapThrowInternalError("pg_yaap: perfect hash segment retire failed");
}

static constexpr uint32_t kPerfectHashRadix = 257u;    /* 0..255 + NULL code */
static constexpr uint32_t kPerfectHashNullCode = 256u;

static inline bool
EncodePerfectHashRowKey(const TupleDataLayout *layout,
                        const uint8_t *row,
                        uint32_t *out_key)
{
	const bool check_nulls = (layout->validity_width > 0);
	uint32_t key = 0;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		const TdcColumnDesc &col = layout->columns[i];
		uint32_t code = 0;
		if (check_nulls && TupleDataLayoutColumnIsNull(layout, row, i))
		{
			code = kPerfectHashNullCode;
		}
		else if (col.kind == TdcColumnKind::UINT8 && col.width == 1)
		{
			code = static_cast<uint32_t>(row[col.offset]);
		}
		else if (col.kind == TdcColumnKind::INT32 && col.width == 4)
		{
			int32_t v = 0;
			std::memcpy(&v, row + col.offset, sizeof(int32_t));
			if (v < 0 || v > 255)
				return false;
			code = static_cast<uint32_t>(v);
		}
		else
		{
			return false;
		}
		key = key * kPerfectHashRadix + code;
	}
	*out_key = key;
	return true;
}

static void
GrowLocalTdc(ExecCtx &ctx, PerfectHashAggLocalSinkState &local)
{
	TupleDataCollection *old_tdc = ResolveTdc(ctx.dsa, local.local_tdc_dp);
	if (old_tdc == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash local TDC missing");
	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
	const uint32_t new_capacity = std::max<uint32_t>(old_tdc->row_capacity * 2u, old_count + 1u);
	const uint32_t heap_capacity = old_tdc->heap_capacity > 0 ? old_tdc->heap_capacity * 2u :
		TupleDataCollectionDefaultHeapCapacity(local.layout, new_capacity);
	uint64_t new_bytes = 0;
	YaapShmemPtr new_tdc_dp = AllocateChargedPerfectHashTdc(ctx,
		new_capacity,
		local.layout->row_width,
		heap_capacity,
		&new_bytes,
		"perfect hash local TDC");
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, local.layout->row_width, local.layout_dp, heap_capacity);
	try
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: perfect hash local TDC grow overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(local.layout, old_tdc, src, new_tdc, dst);
		}
	}
	catch (...)
	{
		([&]() { YaapShmemFree(ctx.dsa, new_tdc_dp); })();
		RuntimeReleaseExternalBytes(ctx, new_bytes);
		throw;
	}
	const YaapShmemPtr old_dp = local.local_tdc_dp;
	const uint64_t old_bytes = local.local_charged_bytes;
	local.local_tdc_dp = new_tdc_dp;
	local.local_charged_bytes = new_bytes;
	local.local_tdc = new_tdc;
	if (ShmemPtrIsValid(old_dp))
		([&]() { YaapShmemFree(ctx.dsa, old_dp); })();
	RuntimeReleaseExternalBytes(ctx, old_bytes);
}

static void
GrowGlobalTdc(ExecCtx &ctx, PerfectHashAggGlobalSinkState &global)
{
	if (global.payload != nullptr && global.payload->segment_backed)
		YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash segment capacity exceeded");
	TupleDataCollection *old_tdc = global.global_tdc;
	if (old_tdc == nullptr || global.payload == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash global TDC missing");
	const uint32_t old_count = YaapAtomicRead(&old_tdc->row_count);
	const uint32_t new_capacity = std::max<uint32_t>(old_tdc->row_capacity * 2u, old_count + 1u);
	const uint32_t heap_capacity = old_tdc->heap_capacity > 0 ? old_tdc->heap_capacity * 2u :
		TupleDataCollectionDefaultHeapCapacity(global.layout, new_capacity);
	uint64_t new_bytes = 0;
	YaapShmemPtr new_tdc_dp = AllocateChargedPerfectHashTdc(ctx,
		new_capacity,
		global.layout->row_width,
		heap_capacity,
		&new_bytes,
		"perfect hash global TDC");
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, global.layout->row_width, global.layout_dp, heap_capacity);
	try
	{
		for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
		{
			uint8_t *dst = nullptr;
			const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
			if (copied_idx == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: perfect hash global TDC grow overflow");
			const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
			CopyTdcRow(global.layout, old_tdc, src, new_tdc, dst);
		}
	}
	catch (...)
	{
		([&]() { YaapShmemFree(ctx.dsa, new_tdc_dp); })();
		RuntimeReleaseExternalBytes(ctx, new_bytes);
		throw;
	}
	const YaapShmemPtr old_dp = global.payload->global_tdc_dp;
	const uint64_t old_bytes = global.payload->global_tdc_charged_bytes;
	global.payload->global_tdc_dp = new_tdc_dp;
	global.payload->global_tdc_charged_bytes = new_bytes;
	global.global_tdc = new_tdc;
	if (ShmemPtrIsValid(old_dp))
		([&]() { YaapShmemFree(ctx.dsa, old_dp); })();
	RuntimeReleaseExternalBytes(ctx, old_bytes);
}

static void
SinkChunkPerfectHash(ExecCtx &ctx,
                     PerfectHashAggLocalSinkState &local,
                     PipelineChunk &in)
{
	TupleDataCollection *tdc = local.local_tdc;
	if (tdc == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash local TDC missing");
	const uint16_t logical_n = in.logical_count();
	if (logical_n == 0)
		return;

	if (in.has_any_dictionary() || in.has_any_constant())
	{
		auto materialize_slot = [&](uint16_t slot) {
			if (slot >= kDataChunkMaxSlots)
				return;
			const uint16_t s = slot;
			if (in.has_any_dictionary_on_slot(s))
				in.materialize_dictionary_slot(s, in.count);
			if (in.is_constant(s))
				in.materialize_constant_slot(s, in.count);
		};
		const TdcAggregateDesc *aggs = local.layout->aggregates();
		for (uint16_t a = 0; a < local.layout->aggregate_count; ++a)
		{
			const TdcAggregateDesc &agg = aggs[a];
			const auto in_bank = yaap::core::CanonicalBankType(agg.input_phys);
			const bool dict_aware_agg =
				agg.src_col2_idx == UINT16_MAX &&
				agg.filter_col_idx == UINT16_MAX &&
				(agg.kind == TdcAggKind::COUNT_STAR ||
				 agg.kind == TdcAggKind::COUNT_NONNULL ||
				 ((agg.kind == TdcAggKind::SUM_INT64 ||
				   agg.kind == TdcAggKind::SUM_NUMERIC ||
				   agg.kind == TdcAggKind::AVG_NUMERIC) &&
				  (in_bank == yaap::core::PhysicalType::INT8 ||
				   in_bank == yaap::core::PhysicalType::INT16 ||
				   in_bank == yaap::core::PhysicalType::INT32 ||
				   in_bank == yaap::core::PhysicalType::UINT32 ||
				   in_bank == yaap::core::PhysicalType::INT64 ||
				   (in_bank == yaap::core::PhysicalType::INT128 &&
				    agg.kind != TdcAggKind::SUM_INT64))));
			if (!dict_aware_agg)
			{
				if (agg.kind != TdcAggKind::COUNT_STAR)
					materialize_slot(agg.src_col_idx);
				materialize_slot(agg.src_col2_idx);
			}
		}
	}

	std::array<uint32_t, PIPELINE_DEFAULT_CHUNK_SIZE> canonical_rows;
	bool keys_flat = true;
	for (uint16_t k = 0; k < local.layout->column_count; ++k)
	{
		const uint16_t ks = local.layout->columns[k].src_col_idx;
		if (in.has_any_dictionary_on_slot(ks) || in.is_constant(ks))
		{
			keys_flat = false;
			break;
		}
	}
	const bool dense_flat = !in.has_selection && keys_flat;

	auto insert_or_lookup = [&](uint16_t row_idx, uint32_t key) -> uint32_t {
		uint32_t canonical_idx = local.perfect_row_indices[key];
		if (YAAP_UNLIKELY(canonical_idx == TDC_INVALID_ROW_INDEX))
		{
			while (YaapAtomicRead(&tdc->row_count) >= tdc->row_capacity)
			{
				GrowLocalTdc(ctx, local);
				tdc = local.local_tdc;
			}
			uint8_t *candidate_row = nullptr;
			canonical_idx = TupleDataCollectionAppendRow(tdc, &candidate_row);
			if (canonical_idx == TDC_INVALID_ROW_INDEX)
				YaapThrowInternalError("pg_yaap: perfect hash local row capacity exceeded");
			ScatterGroupOnly(local.layout, tdc, candidate_row, in, row_idx);
			local.perfect_row_indices[key] = canonical_idx;
		}
		return canonical_idx;
	};

	const bool check_nulls = (local.layout->validity_width > 0);
	const bool col0_uint8 = local.layout->column_count >= 1 &&
		local.layout->columns[0].kind == TdcColumnKind::UINT8;
	const bool col1_uint8 = local.layout->column_count >= 2 &&
		local.layout->columns[1].kind == TdcColumnKind::UINT8;
	const uint8_t *c0 = nullptr;
	const uint8_t *c1 = nullptr;

	auto fill_1col = [&](bool dense, const uint16_t *__restrict sel) {
		const uint16_t s0 = local.layout->columns[0].src_col_idx;
		const auto *vm0 = in.try_validity(s0);
		const bool has_null0 = check_nulls && vm0 != nullptr && vm0->has_any_null(in.count);
		if (!has_null0)
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = dense ? s : sel[s];
				const uint32_t key = static_cast<uint32_t>(c0[row_idx]);
				if (YAAP_UNLIKELY(key >= local.perfect_capacity))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canonical_rows[s] = insert_or_lookup(row_idx, key);
			}
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = dense ? s : sel[s];
				const uint32_t key = vm0->row_is_null(row_idx)
					? kPerfectHashNullCode
					: static_cast<uint32_t>(c0[row_idx]);
				if (YAAP_UNLIKELY(key >= local.perfect_capacity))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canonical_rows[s] = insert_or_lookup(row_idx, key);
			}
		}
	};

	auto fill_2col = [&](bool dense, const uint16_t *__restrict sel) {
		const uint16_t s0 = local.layout->columns[0].src_col_idx;
		const uint16_t s1 = local.layout->columns[1].src_col_idx;
		const auto *vm0 = in.try_validity(s0);
		const auto *vm1 = in.try_validity(s1);
		const bool has_null0 = check_nulls && vm0 != nullptr && vm0->has_any_null(in.count);
		const bool has_null1 = check_nulls && vm1 != nullptr && vm1->has_any_null(in.count);
		if (!has_null0 && !has_null1)
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = dense ? s : sel[s];
				const uint32_t key = static_cast<uint32_t>(c0[row_idx]) * kPerfectHashRadix +
					static_cast<uint32_t>(c1[row_idx]);
				if (YAAP_UNLIKELY(key >= local.perfect_capacity))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canonical_rows[s] = insert_or_lookup(row_idx, key);
			}
		}
		else
		{
			for (uint16_t s = 0; s < logical_n; ++s)
			{
				const uint16_t row_idx = dense ? s : sel[s];
				const uint32_t v0 = (has_null0 && vm0->row_is_null(row_idx))
					? kPerfectHashNullCode
					: static_cast<uint32_t>(c0[row_idx]);
				const uint32_t v1 = (has_null1 && vm1->row_is_null(row_idx))
					? kPerfectHashNullCode
					: static_cast<uint32_t>(c1[row_idx]);
				const uint32_t key = v0 * kPerfectHashRadix + v1;
				if (YAAP_UNLIKELY(key >= local.perfect_capacity))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canonical_rows[s] = insert_or_lookup(row_idx, key);
			}
		}
	};

	if (dense_flat && local.layout->column_count == 1 && col0_uint8 &&
		(c0 = in.try_uint8_col(local.layout->columns[0].src_col_idx)) != nullptr)
	{
		fill_1col(true, nullptr);
	}
	else if (dense_flat && local.layout->column_count == 2 && col0_uint8 && col1_uint8 &&
		(c0 = in.try_uint8_col(local.layout->columns[0].src_col_idx)) != nullptr &&
		(c1 = in.try_uint8_col(local.layout->columns[1].src_col_idx)) != nullptr)
	{
		fill_2col(true, nullptr);
	}
	else if (in.has_selection && keys_flat &&
		local.layout->column_count == 1 && col0_uint8 &&
		(c0 = in.try_uint8_col(local.layout->columns[0].src_col_idx)) != nullptr)
	{
		fill_1col(false, in.sel_rows());
	}
	else if (in.has_selection && keys_flat &&
		local.layout->column_count == 2 && col0_uint8 && col1_uint8 &&
		(c0 = in.try_uint8_col(local.layout->columns[0].src_col_idx)) != nullptr &&
		(c1 = in.try_uint8_col(local.layout->columns[1].src_col_idx)) != nullptr)
	{
		fill_2col(false, in.sel_rows());
	}
	else if (!in.has_selection &&
	         local.layout->column_count == 2 &&
	         local.layout->columns[0].kind == TdcColumnKind::INT32 &&
	         local.layout->columns[1].kind == TdcColumnKind::INT32 &&
	         in.has_int32_dictionary(local.layout->columns[0].src_col_idx) &&
	         in.has_int32_dictionary(local.layout->columns[1].src_col_idx) &&
	         in.dict_size(local.layout->columns[0].src_col_idx) > 0 &&
	         in.dict_size(local.layout->columns[1].src_col_idx) > 0 &&
	         in.dict_size(local.layout->columns[0].src_col_idx) <= PIPELINE_DEFAULT_CHUNK_SIZE &&
	         in.dict_size(local.layout->columns[1].src_col_idx) <= PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		const uint16_t s0 = local.layout->columns[0].src_col_idx;
		const uint16_t s1 = local.layout->columns[1].src_col_idx;
		const ColumnVector &cv0 = in.col(s0);
		const ColumnVector &cv1 = in.col(s1);
		const uint16_t d0_size = cv0.dict_size();
		const uint16_t d1_size = cv1.dict_size();
		const int32_t *const vals0 = cv0.TryPayloadData<int32_t>();
		const int32_t *const vals1 = cv1.TryPayloadData<int32_t>();
		const uint16_t *__restrict i0 = cv0.dict_indices();
		const uint16_t *__restrict i1 = cv1.dict_indices();
		const auto *vm0 = check_nulls ? cv0.try_validity() : nullptr;
		const auto *vm1 = check_nulls ? cv1.try_validity() : nullptr;
		const bool has_null0 = (vm0 != nullptr && vm0->has_any_null(d0_size));
		const bool has_null1 = (vm1 != nullptr && vm1->has_any_null(d1_size));
		uint32_t d0_scaled[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint32_t d1_vals[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint8_t d0_ok[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint8_t d1_ok[PIPELINE_DEFAULT_CHUNK_SIZE];
		for (uint16_t a = 0; a < d0_size; ++a)
		{
			if (has_null0 && vm0->row_is_null(a))
			{
				d0_ok[a] = 1;
				d0_scaled[a] = kPerfectHashNullCode * kPerfectHashRadix;
			}
			else
			{
				const int32_t v = vals0[a];
				const bool ok = (v >= 0 && v <= 255);
				d0_ok[a] = ok ? 1 : 0;
				d0_scaled[a] = ok ? (static_cast<uint32_t>(v) * kPerfectHashRadix) : 0;
			}
		}
		for (uint16_t b = 0; b < d1_size; ++b)
		{
			if (has_null1 && vm1->row_is_null(b))
			{
				d1_ok[b] = 1;
				d1_vals[b] = kPerfectHashNullCode;
			}
			else
			{
				const int32_t v = vals1[b];
				const bool ok = (v >= 0 && v <= 255);
				d1_ok[b] = ok ? 1 : 0;
				d1_vals[b] = ok ? static_cast<uint32_t>(v) : 0;
			}
		}
		if (d0_size <= 32 && d1_size <= 32)
		{
			uint32_t pair_cache[1024];
			const uint16_t stride = d1_size;
			for (uint16_t a = 0; a < d0_size; ++a)
				for (uint16_t b = 0; b < stride; ++b)
					pair_cache[static_cast<uint32_t>(a) * stride + b] = TDC_INVALID_ROW_INDEX;
			for (uint16_t r = 0; r < logical_n; ++r)
			{
				const uint16_t k0 = i0[r];
				const uint16_t k1 = i1[r];
				YAAP_ASSERT(k0 < d0_size && k1 < d1_size);
				uint32_t canon = pair_cache[static_cast<uint32_t>(k0) * stride + k1];
				if (YAAP_UNLIKELY(canon == TDC_INVALID_ROW_INDEX))
				{
					if (YAAP_UNLIKELY(!d0_ok[k0] || !d1_ok[k1]))
						YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
					const uint32_t key = d0_scaled[k0] + d1_vals[k1];
					if (YAAP_UNLIKELY(key >= local.perfect_capacity))
						YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
					canon = insert_or_lookup(r, key);
					pair_cache[static_cast<uint32_t>(k0) * stride + k1] = canon;
				}
				canonical_rows[r] = canon;
			}
		}
		else
		{
			for (uint16_t r = 0; r < logical_n; ++r)
			{
				const uint16_t k0 = i0[r];
				const uint16_t k1 = i1[r];
				YAAP_ASSERT(k0 < d0_size && k1 < d1_size);
				if (YAAP_UNLIKELY(!d0_ok[k0] || !d1_ok[k1]))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				const uint32_t key = d0_scaled[k0] + d1_vals[k1];
				if (YAAP_UNLIKELY(key >= local.perfect_capacity))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canonical_rows[r] = insert_or_lookup(r, key);
			}
		}
	}
	else if (!in.has_selection &&
	         local.layout->column_count == 1 &&
	         local.layout->columns[0].kind == TdcColumnKind::INT32 &&
	         in.has_int32_dictionary(local.layout->columns[0].src_col_idx) &&
	         in.dict_size(local.layout->columns[0].src_col_idx) > 0 &&
	         in.dict_size(local.layout->columns[0].src_col_idx) <= PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		const uint16_t s0 = local.layout->columns[0].src_col_idx;
		const ColumnVector &cv0 = in.col(s0);
		const uint16_t d0_size = cv0.dict_size();
		const int32_t *const vals0 = cv0.TryPayloadData<int32_t>();
		const uint16_t *__restrict i0 = cv0.dict_indices();
		const auto *vm0 = check_nulls ? cv0.try_validity() : nullptr;
		const bool has_null0 = (vm0 != nullptr && vm0->has_any_null(d0_size));
		uint32_t d0_keys[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint8_t d0_ok[PIPELINE_DEFAULT_CHUNK_SIZE];
		uint32_t single_cache[PIPELINE_DEFAULT_CHUNK_SIZE];
		for (uint16_t a = 0; a < d0_size; ++a)
		{
			if (has_null0 && vm0->row_is_null(a))
			{
				const uint32_t key = kPerfectHashNullCode;
				const bool ok = (key < local.perfect_capacity);
				d0_ok[a] = ok ? 1 : 0;
				d0_keys[a] = ok ? key : 0;
			}
			else
			{
				const int32_t v = vals0[a];
				const uint32_t key = static_cast<uint32_t>(v);
				const bool ok = (v >= 0 && v <= 255 && key < local.perfect_capacity);
				d0_ok[a] = ok ? 1 : 0;
				d0_keys[a] = ok ? key : 0;
			}
			single_cache[a] = TDC_INVALID_ROW_INDEX;
		}
		for (uint16_t r = 0; r < logical_n; ++r)
		{
			const uint16_t k0 = i0[r];
			YAAP_ASSERT(k0 < d0_size);
			uint32_t canon = single_cache[k0];
			if (YAAP_UNLIKELY(canon == TDC_INVALID_ROW_INDEX))
			{
				if (YAAP_UNLIKELY(!d0_ok[k0]))
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				canon = insert_or_lookup(r, d0_keys[k0]);
				single_cache[k0] = canon;
			}
			canonical_rows[r] = canon;
		}
	}
	else
	{
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t row_idx = in.physical_row(s);
			uint32_t key = 0;
			for (uint16_t i = 0; i < local.layout->column_count; ++i)
			{
				const TdcColumnDesc &col = local.layout->columns[i];
				uint32_t code = 0;
				if (check_nulls && in.is_null(col.src_col_idx, row_idx))
				{
					code = kPerfectHashNullCode;
				}
				else if (col.kind == TdcColumnKind::UINT8)
				{
					code = static_cast<uint32_t>(in.get_uint8(col.src_col_idx, row_idx));
				}
				else if (col.kind == TdcColumnKind::INT32)
				{
					const int32_t v = in.get_int32(col.src_col_idx, row_idx);
					if (v < 0 || v > 255)
					{
						YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
					}
					code = static_cast<uint32_t>(v);
				}
				else
				{
					YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
				}
				key = key * kPerfectHashRadix + code;
			}
			if (key >= local.perfect_capacity)
			{
				YaapThrowError(YaapSqlState::kProgramLimitExceeded, "pg_yaap: perfect hash key out of domain");
			}
			canonical_rows[s] = insert_or_lookup(row_idx, key);
		}
	}

	if (TdcLayoutHasStringAgg(local.layout))
	{
		uint64_t req_heap_total = 0;
		const uint16_t *const sel_rows = in.has_selection ? in.sel_rows() : nullptr;
		for (uint16_t s = 0; s < logical_n; ++s)
		{
			const uint16_t r = sel_rows != nullptr ? sel_rows[s] : s;
			req_heap_total += TupleDataCollectionRequiredHeapBytesForChunkRow(local.layout, in, r);
		}
		const uint32_t req_heap = req_heap_total > UINT32_MAX
			? UINT32_MAX : static_cast<uint32_t>(req_heap_total);
		while (!TupleDataCollectionHasSpaceForAppend(tdc, req_heap))
		{
			GrowLocalTdc(ctx, local);
			tdc = local.local_tdc;
		}
	}

	auto *buf_state = ResolveBufferState(ctx);
	const uint32_t distinct = YaapAtomicRead(&tdc->row_count);
	const uint16_t *const active_rows = in.has_selection ? in.sel_rows() : nullptr;
	if (distinct <= 64u)
	{
		UpdateAggregatesGatherDenseSmall(local.layout,
			tdc->rows,
			tdc->row_width,
			canonical_rows.data(),
			in,
			active_rows,
			logical_n,
			distinct,
			tdc,
			ctx.dsa,
			buf_state);
	}
	else if (active_rows != nullptr)
	{
		UpdateAggregatesGather(local.layout,
			tdc->rows,
			tdc->row_width,
			canonical_rows.data(),
			in,
			active_rows,
			logical_n,
			tdc,
			ctx.dsa,
			buf_state);
	}
	else
	{
		std::array<uint16_t, PIPELINE_DEFAULT_CHUNK_SIZE> update_rows;
		for (uint16_t i = 0; i < logical_n; ++i)
			update_rows[i] = i;
		UpdateAggregatesGather(local.layout,
			tdc->rows,
			tdc->row_width,
			canonical_rows.data(),
			in,
			update_rows.data(),
			logical_n,
			tdc,
			ctx.dsa,
			buf_state);
	}
}

}  /* namespace */

SinkTaskPlan
ExecPerfectHashAggregate::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	(void) ctx; (void) run_tasks;
	if (!ShmemPtrIsValid(LoadSharedPayloadFromDescriptor(this)))
		YaapThrowInternalError("pg_yaap: perfect hash aggregate payload missing during COMBINE scheduling");
	/* One owner merges every producer's shared perfect-hash partial. */
	return {1, 1, false};
}

void
ExecPerfectHashAggregate::InitializeSharedSinkState(ExecCtx &ctx)
{
	const YaapShmemPtr layout_dp_val = layout_dp();
	const TupleDataLayout *layout = this->layout();
	if (layout == nullptr || !ShmemPtrIsValid(layout_dp_val))
		YaapThrowInternalError("pg_yaap: perfect hash aggregate missing TupleDataLayout");

	YaapShmemPtr payload_dp = ResolveSharedPayloadDp();
	if (ShmemPtrIsValid(payload_dp))
		return;

	const uint32_t max_groups = this->max_groups() > 0 ? this->max_groups() : 256;
	const uint32_t local_state_slot_count = ExecutionWorkerCount(ctx);
	const uint32_t perfect_capacity = perfect_hash_capacity();
	if (perfect_capacity == 0)
		YaapThrowInternalError("pg_yaap: perfect hash aggregate missing perfect capacity");

	payload_dp = ([&]() {
		return YaapDsaAllocateZero(ctx.dsa, sizeof(PerfectHashAggSharedPayload));
	})();
	PerfectHashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	payload->max_groups = max_groups;
	payload->local_state_slot_count = local_state_slot_count;
	payload->perfect_hash_capacity = perfect_capacity;
	payload->finalized = false;
	try
	{
		const size_t global_index_bytes = static_cast<size_t>(perfect_capacity) * sizeof(uint32_t);
		RuntimeAcquireExternalBytes(ctx, global_index_bytes, "perfect hash global index");
		payload->global_index_charged_bytes = global_index_bytes;
		payload->global_index_dp = ([&]() {
			return YaapDsaAllocateZero(ctx.dsa, global_index_bytes);
		})();
		payload->local_partitions_registry_dp = ([&]() {
			return YaapDsaAllocateZero(ctx.dsa,
				static_cast<size_t>(local_state_slot_count) * sizeof(PerfectHashLocalRegistryEntry));
		})();
		const uint32_t row_capacity = std::min<uint32_t>(max_groups, 16384u);
		uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
			row_capacity);
		auto *buffer_state = ResolveBufferState(ctx);
		auto *arena = buffer_state != nullptr && ctx.control != nullptr
			? buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
				ctx.control->shared_segment_arena_root) : nullptr;
		const uint64_t required = offsetof(TupleDataCollection, rows) +
			static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
		if (buffer_state != nullptr && arena != nullptr &&
			!TdcLayoutHasStringAgg(layout) && !TdcLayoutHasListAgg(layout) &&
			required <= arena->segment_size)
		{
			const auto handle = ([&]() {
				return buffer::YaapSharedSegmentArenaAllocate(ctx.dsa,
					buffer_state, ctx.control->shared_segment_arena_root,
					ExecutionTaskSlot(ctx));
			})();
			auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
				ctx.control->shared_segment_arena_root, handle);
			if (segment == nullptr)
				YaapThrowInternalError("pg_yaap: perfect hash segment allocation failed");
			payload->global_tdc_dp = segment->payload_dp;
			payload->global_tdc_charged_bytes = 0;
			payload->segment_arena_dp = ctx.control->shared_segment_arena_root;
			payload->segment_desc_dp = segment->self_dp;
			payload->segment_arena_id = handle.arena_id;
			payload->segment_id = handle.segment_id;
			payload->segment_generation = handle.generation;
			payload->segment_backed = true;
		}
		else
		{
			heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, max_groups);
			payload->global_tdc_dp = AllocateChargedPerfectHashTdc(ctx,
				max_groups,
				layout->row_width,
				heap_capacity,
				&payload->global_tdc_charged_bytes,
				"perfect hash global TDC");
		}
		TupleDataCollection *global_tdc = ResolveTdc(ctx.dsa, payload->global_tdc_dp);
		TupleDataCollectionInit(global_tdc,
			payload->segment_backed ? row_capacity : max_groups,
			layout->row_width,
			layout_dp_val,
			heap_capacity);
		uint32_t *global_index = ResolveGlobalIndex(ctx.dsa, payload);
		for (uint32_t i = 0; i < perfect_capacity; ++i)
			global_index[i] = TDC_INVALID_ROW_INDEX;
		auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
		for (uint32_t slot = 0; slot < local_state_slot_count; ++slot)
			registry[slot] = PerfectHashLocalRegistryEntry{kInvalidShmemPtr, 0};
		StoreSharedPayloadOnDescriptor(this, payload_dp);
	}
	catch (...)
	{
		RunCleanupNoThrow([&]() {
			if (payload->segment_backed)
			{
				auto *state = ResolveBufferState(ctx);
				if (state != nullptr && ShmemPtrIsValid(payload->segment_arena_dp))
				{
					const buffer::YaapSegmentHandle handle{payload->segment_arena_id,
						payload->segment_id, payload->segment_generation};
					(void) buffer::YaapSharedSegmentRetire(ctx.dsa, state,
						payload->segment_arena_dp, handle);
				}
			}
			else if (ShmemPtrIsValid(payload->global_tdc_dp))
			{
				YaapShmemFree(ctx.dsa, payload->global_tdc_dp);
			}
			if (payload->global_tdc_charged_bytes != 0)
				RuntimeReleaseExternalBytes(ctx, payload->global_tdc_charged_bytes);
			if (ShmemPtrIsValid(payload->local_partitions_registry_dp))
				YaapShmemFree(ctx.dsa, payload->local_partitions_registry_dp);
			if (ShmemPtrIsValid(payload->global_index_dp))
				YaapShmemFree(ctx.dsa, payload->global_index_dp);
			if (payload->global_index_charged_bytes != 0)
				RuntimeReleaseExternalBytes(ctx, payload->global_index_charged_bytes);
			YaapShmemFree(ctx.dsa, payload_dp);
		});
		throw;
	}
}

std::unique_ptr<GlobalSinkState>
ExecPerfectHashAggregate::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = MakePgUnique<PerfectHashAggGlobalSinkState>(ctx.mcxt);
	state->dsa = ctx.dsa;
	state->layout_dp = layout_dp();
	state->layout = layout();
	state->shared_payload_dp = ResolveSharedPayloadDp();
	state->max_groups = max_groups() > 0 ? max_groups() : 256;
	state->local_state_slot_count = ExecutionWorkerCount(ctx);

	if (state->layout == nullptr || !ShmemPtrIsValid(state->layout_dp))
		YaapThrowInternalError("pg_yaap: perfect hash aggregate missing TupleDataLayout");

	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);

	if (state->payload == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash aggregate global payload not initialized");
	state->global_tdc = ResolveTdc(ctx.dsa, state->payload->global_tdc_dp);
	state->global_index = ResolveGlobalIndex(ctx.dsa, state->payload);
	if (state->global_tdc == nullptr || state->global_index == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash aggregate global state not initialized");

	return state;
}

std::unique_ptr<LocalSinkState>
ExecPerfectHashAggregate::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<PerfectHashAggGlobalSinkState &>(gstate);
	auto state = MakePgUnique<PerfectHashAggLocalSinkState>(ctx.mcxt, ctx.mcxt);
	state->layout = global.layout;
	state->layout_dp = global.layout_dp;
	state->max_groups = global.max_groups;
	state->perfect_capacity = global.payload->perfect_hash_capacity;
	state->perfect_row_indices.assign(state->perfect_capacity, TDC_INVALID_ROW_INDEX);
	auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionPartialSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		YaapThrowInternalError("pg_yaap: perfect hash local registry missing");

	if (ShmemPtrIsValid(registry[slot].tdc_dp))
	{
		state->local_tdc_dp = registry[slot].tdc_dp;
		state->local_charged_bytes = registry[slot].charged_bytes;
		state->local_tdc = ResolveTdc(ctx.dsa, state->local_tdc_dp);
		if (state->local_tdc == nullptr)
			YaapThrowInternalError("pg_yaap: perfect hash registered local TDC missing");
		const uint32_t existing = YaapAtomicRead(&state->local_tdc->row_count);
		for (uint32_t r = 0; r < existing; ++r)
		{
			uint32_t key = 0;
			const uint8_t *row = TupleDataCollectionGetRowConst(state->local_tdc, r);
			if (!EncodePerfectHashRowKey(state->layout, row, &key) ||
				key >= state->perfect_capacity)
				YaapThrowInternalError("pg_yaap: perfect hash reattach row key out of domain");
			state->perfect_row_indices[key] = r;
		}
		return state;
	}

	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(state->layout,
		state->max_groups);
	state->local_tdc_dp = AllocateChargedPerfectHashTdc(ctx,
		state->max_groups,
		state->layout->row_width,
		heap_capacity,
		&state->local_charged_bytes,
		"perfect hash local TDC");
	state->local_tdc = ResolveTdc(ctx.dsa, state->local_tdc_dp);
	TupleDataCollectionInit(state->local_tdc,
		state->max_groups,
		state->layout->row_width,
		state->layout_dp,
		heap_capacity);
	registry[slot].tdc_dp = state->local_tdc_dp;
	registry[slot].charged_bytes = state->local_charged_bytes;

	return state;
}

SinkResultType
ExecPerfectHashAggregate::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &local = static_cast<PerfectHashAggLocalSinkState &>(input.local_state);
	const YaapShmemPtr before = local.local_tdc_dp;
	SinkChunkPerfectHash(ctx, local, in);
	if (local.local_tdc_dp != before)
	{
		auto &global = static_cast<PerfectHashAggGlobalSinkState &>(input.global_state);
		auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
		const uint32_t slot = ExecutionPartialSlot(ctx);
		if (registry == nullptr || slot >= global.payload->local_state_slot_count)
			YaapThrowInternalError("pg_yaap: perfect hash local registry missing after grow");
		registry[slot].tdc_dp = local.local_tdc_dp;
		registry[slot].charged_bytes = local.local_charged_bytes;
	}
	return SinkResultType::NEED_MORE_INPUT;
}

SinkCombineResultType
ExecPerfectHashAggregate::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	auto &global = static_cast<PerfectHashAggGlobalSinkState &>(input.global_state);
	if (input.partition_id != UINT32_MAX)
		return SinkCombineResultType::FINISHED;

	/* This stage has one owner. Every producer has already completed RUN
	 * and published its DSA partial, including the optional leader slot.
	 * input.local_state is only this owner's private wrapper; merging it
	 * alone would discard every other process's contribution. */

	auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	if (registry == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash local registry missing");
	for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
	{
		if (!ShmemPtrIsValid(registry[slot].tdc_dp))
			continue;
		const YaapShmemPtr local_dp = registry[slot].tdc_dp;
		const uint64_t local_charged = registry[slot].charged_bytes;
		auto *local_tdc = ResolveTdc(ctx.dsa, local_dp);
		if (local_tdc == nullptr)
			YaapThrowInternalError("pg_yaap: perfect hash registered local TDC missing");
		const uint32_t local_row_count = YaapAtomicRead(&local_tdc->row_count);
		for (uint32_t row_idx = 0; row_idx < local_row_count; ++row_idx)
		{
			const uint8_t *src_row = TupleDataCollectionGetRowConst(local_tdc, row_idx);
			uint32_t key = 0;
			if (!EncodePerfectHashRowKey(global.layout, src_row, &key) ||
				key >= global.payload->perfect_hash_capacity)
			{
				YaapThrowInternalError("pg_yaap: perfect hash combine row key out of domain");
			}

			uint32_t canonical_idx = global.global_index[key];
			const uint32_t req_heap = (TdcLayoutHasAnyString(global.layout) || TdcLayoutHasStringAgg(global.layout))
				? TupleDataCollectionRequiredHeapBytesForRow(global.layout, local_tdc, src_row)
				: 0u;
			if (canonical_idx == TDC_INVALID_ROW_INDEX)
			{
				while (YaapAtomicRead(&global.global_tdc->row_count) >= global.global_tdc->row_capacity ||
					   !TupleDataCollectionHasSpaceForAppend(global.global_tdc, req_heap))
					GrowGlobalTdc(ctx, global);
				uint8_t *dst_row = nullptr;
				canonical_idx = TupleDataCollectionAppendRow(global.global_tdc, &dst_row);
				if (canonical_idx == TDC_INVALID_ROW_INDEX)
					YaapThrowInternalError("pg_yaap: perfect hash global row capacity exceeded");
				CopyTdcRow(global.layout, local_tdc, src_row, global.global_tdc, dst_row);
				if (TdcLayoutHasListAgg(global.layout))
				{
					uint8_t *mut_src = TupleDataCollectionGetRow(local_tdc, row_idx);
					const TdcAggregateDesc *aggs = global.layout->aggregates();
					for (uint16_t a = 0; a < global.layout->aggregate_count; ++a)
					{
						if (aggs[a].kind != TdcAggKind::LIST_AGG)
							continue;
						AggListState st{};
						std::memcpy(&st, mut_src + aggs[a].offset, sizeof(st));
						st.head_block_dp = kInvalidShmemPtr;
						st.tail_block_dp = kInvalidShmemPtr;
						st.count = 0;
						std::memcpy(mut_src + aggs[a].offset, &st, sizeof(st));
					}
				}
				global.global_index[key] = canonical_idx;
			}
			else
			{
				while (!TupleDataCollectionHasSpaceForAppend(global.global_tdc, req_heap))
					GrowGlobalTdc(ctx, global);
				uint8_t *dst_row = TupleDataCollectionGetRow(global.global_tdc, canonical_idx);
				CombineAggregates(global.layout, dst_row, src_row,
					global.global_tdc, local_tdc, ctx.dsa);
			}
		}
		FreeAggListBlocksForTdc(ctx.dsa, global.layout, local_tdc, ResolveBufferState(ctx));
		/* RUN is behind the event barrier and no producer may touch these
		 * rows again. Its private state owns only a non-owning DSA pointer. */
		registry[slot] = PerfectHashLocalRegistryEntry{kInvalidShmemPtr, 0};
		([&]() { YaapShmemFree(ctx.dsa, local_dp); })();
		RuntimeReleaseExternalBytes(ctx, local_charged);
	}
	if (input.local_state != nullptr)
	{
		auto &local = static_cast<PerfectHashAggLocalSinkState &>(*input.local_state);
		local.local_tdc = nullptr;
		local.local_tdc_dp = kInvalidShmemPtr;
		local.local_charged_bytes = 0;
	}

	return SinkCombineResultType::FINISHED;
}

SinkFinalizeType
ExecPerfectHashAggregate::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<PerfectHashAggGlobalSinkState &>(gstate);
	if (global.global_tdc != nullptr)
		global.global_tdc->finalized = true;
	if (global.payload != nullptr && global.payload->segment_backed)
	{
		const buffer::YaapSegmentHandle handle{global.payload->segment_arena_id,
			global.payload->segment_id, global.payload->segment_generation};
		auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
			global.payload->segment_arena_dp, handle);
		if (segment == nullptr)
			YaapThrowInternalError("pg_yaap: perfect hash segment missing during finalize");
		const uint64_t used = offsetof(TupleDataCollection, rows) +
			static_cast<uint64_t>(YaapAtomicRead(&global.global_tdc->row_count)) *
			global.global_tdc->row_width + YaapAtomicRead(&global.global_tdc->heap_used);
		buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
		/* Clear unpinned TDC pointers before any worker can spill this segment. */
		global.payload->global_tdc_dp = kInvalidShmemPtr;
		global.global_tdc = nullptr;
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state != nullptr && buffer::YaapBufferOverSoftLimit(buffer_state))
		{
			if (ctx.control == nullptr)
				YaapThrowInternalError("pg_yaap: perfect hash spill control missing");
			(void) buffer::YaapSegmentSpillSingleIfPublished(
				ctx.dsa, buffer_state, global.payload->segment_arena_dp, segment,
				ctx.control->spill_fileset_ptr(), ctx.mcxt, "perfect hash segment");
		}
	}
	global.payload->finalized = true;
	global.finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecPerfectHashAggregate::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = MakePgUnique<PerfectHashAggGlobalSourceState>(ctx.mcxt);
	YaapShmemPtr payload_dp = ShmemPtrIsValid(shared_payload_dp()) ? shared_payload_dp() :
		LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash source payload not initialized");
	state->layout = layout();
	if (state->layout == nullptr)
		YaapThrowInternalError("pg_yaap: perfect hash source layout missing");
	if (!state->payload->segment_backed)
	{
		state->global_tdc = ResolveTdc(ctx.dsa, state->payload->global_tdc_dp);
		if (state->global_tdc == nullptr && !PipelineCancelRequested(ctx))
			YaapThrowInternalError("pg_yaap: perfect hash source TDC missing");
	}
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSourceState>
ExecPerfectHashAggregate::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) gstate;
	return MakePgUnique<PerfectHashAggLocalSourceState>(ctx.mcxt);
}

SourceResultType
ExecPerfectHashAggregate::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<PerfectHashAggGlobalSourceState &>(input.global_state);
	(void) input.local_state;
	out.reset();
	ResetAggregateOutputDecimalSpecial(global.layout, out);
	if (!global.payload->finalized)
		return SourceResultType::FINISHED;

	if (global.payload->segment_backed)
	{
		if (global.payload->segment_retired)
			return SourceResultType::FINISHED;
		buffer::YaapSharedSegmentReadLease lease;
		if (!AcquirePerfectHashSegmentLease(ctx, global.payload, &lease))
			return SourceResultType::FINISHED;
		struct SegmentLeaseGuard
		{
			YaapShmemArea *dsa;
			YaapShmemPtr arena_dp;
			buffer::YaapSharedSegmentReadLease *lease;
			~SegmentLeaseGuard() noexcept
			{
				if (lease != nullptr)
				{
					RunCleanupNoThrow([&]() {
						buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, lease);
					});
				}
			}
		} lease_guard{ctx.dsa, global.payload->segment_arena_dp, &lease};

		auto *seg_tdc = const_cast<TupleDataCollection *>(
			static_cast<const TupleDataCollection *>(lease.data));
		const uint32_t row_count = YaapAtomicRead(&seg_tdc->row_count);
		while (global.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
		       (out.count == 0 || !out.string_budget_reached()))
		{
			const uint8_t *row = TupleDataCollectionGetRowConst(seg_tdc, global.source_cursor++);
			GatherDense(global.layout, seg_tdc, row, out, out.count, ctx.dsa, &ctx.runtime_params);
			++out.count;
		}
		buffer::YaapSharedSegmentReleaseRead(ctx.dsa, global.payload->segment_arena_dp, &lease);
		lease_guard.lease = nullptr;
		if (global.source_cursor >= row_count && !global.payload->segment_retired)
			RetirePerfectHashSegmentWithRetry(ctx, global.payload);
		return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
	}

	if (global.global_tdc == nullptr || !global.global_tdc->finalized)
		return SourceResultType::FINISHED;

	const uint32_t row_count = YaapAtomicRead(&global.global_tdc->row_count);
	while (global.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE &&
	       (out.count == 0 || !out.string_budget_reached()))
	{
		const uint8_t *row = TupleDataCollectionGetRowConst(global.global_tdc, global.source_cursor++);
		GatherDense(global.layout, global.global_tdc, row, out, out.count, ctx.dsa, &ctx.runtime_params);
		++out.count;
	}
	if (global.source_cursor >= row_count)
		FreeAggListBlocksForTdc(ctx.dsa, global.layout, global.global_tdc, ResolveBufferState(ctx));
	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecPerfectHashAggregate::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const YaapShmemPtr payload_dp = ResolveSharedPayloadDp();
	PerfectHashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;
	auto *buf_state = ResolveBufferState(ctx);

	if (payload->segment_backed)
	{
		if (!payload->segment_retired)
		{
			if (buf_state != nullptr && ShmemPtrIsValid(payload->segment_arena_dp))
			{
				const buffer::YaapSegmentHandle handle{payload->segment_arena_id,
					payload->segment_id, payload->segment_generation};
				(void) buffer::YaapSharedSegmentRetire(ctx.dsa, buf_state,
					payload->segment_arena_dp, handle);
			}
			payload->segment_retired = true;
		}
		payload->global_tdc_dp = kInvalidShmemPtr;
	}
	else if (ShmemPtrIsValid(payload->global_tdc_dp))
	{
		if (auto *gtdc = ResolveTdc(ctx.dsa, payload->global_tdc_dp))
			FreeAggListBlocksForTdc(ctx.dsa, layout(), gtdc, buf_state);
		const YaapShmemPtr gdp = payload->global_tdc_dp;
		const uint64_t gbytes = payload->global_tdc_charged_bytes;
		payload->global_tdc_dp = kInvalidShmemPtr;
		payload->global_tdc_charged_bytes = 0;
		([&]() { YaapShmemFree(ctx.dsa, gdp); })();
		RuntimeReleaseExternalBytes(ctx, gbytes);
	}

	if (ShmemPtrIsValid(payload->global_index_dp))
	{
		const YaapShmemPtr idp = payload->global_index_dp;
		const uint64_t ibytes = payload->global_index_charged_bytes;
		payload->global_index_dp = kInvalidShmemPtr;
		payload->global_index_charged_bytes = 0;
		([&]() { YaapShmemFree(ctx.dsa, idp); })();
		RuntimeReleaseExternalBytes(ctx, ibytes);
	}

	if (ShmemPtrIsValid(payload->local_partitions_registry_dp))
	{
		auto *registry = ResolveLocalRegistry(ctx.dsa, payload);
		if (registry != nullptr)
		{
			for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
			{
				if (ShmemPtrIsValid(registry[slot].tdc_dp))
				{
					if (auto *ltdc = ResolveTdc(ctx.dsa, registry[slot].tdc_dp))
						FreeAggListBlocksForTdc(ctx.dsa, layout(), ltdc, buf_state);
					const YaapShmemPtr ldp = registry[slot].tdc_dp;
					const uint64_t lbytes = registry[slot].charged_bytes;
					registry[slot] = PerfectHashLocalRegistryEntry{kInvalidShmemPtr, 0};
					([&]() { YaapShmemFree(ctx.dsa, ldp); })();
					RuntimeReleaseExternalBytes(ctx, lbytes);
				}
			}
		}
		const YaapShmemPtr rdp = payload->local_partitions_registry_dp;
		payload->local_partitions_registry_dp = kInvalidShmemPtr;
		([&]() { YaapShmemFree(ctx.dsa, rdp); })();
	}
}

std::unique_ptr<OperatorState>
ExecPerfectHashAggregate::GetOperatorState(ExecCtx &ctx)
{
	return MakePgUnique<PerfectHashAggOperatorState>(ctx.mcxt);
}

OperatorResultType
ExecPerfectHashAggregate::Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state)
{
	(void) ctx;
	auto &op_state = static_cast<PerfectHashAggOperatorState &>(state);
	if (op_state.current_input_drained)
	{
		op_state.current_input_drained = false;
		out.reset();
		return OperatorResultType::NEED_MORE_INPUT;
	}
	out.Reference(in);
	const bool non_empty = out.logical_count() > 0;
	op_state.current_input_drained = non_empty;
	return non_empty ? OperatorResultType::HAVE_MORE_OUTPUT
	                 : OperatorResultType::NEED_MORE_INPUT;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
