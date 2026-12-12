#include "operators/aggregate/exec_perfect_hash_aggregate.hpp"
#include "operators/aggregate/fused_preagg_jit.hpp"

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "postgres/compat/pg_yaap_guc.h"

#include <array>
#include <cstring>

#include "vector/pg_data_chunk.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

static void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		TdcStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = TdcStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		TdcStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: perfect hash TDC copy ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}

	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = aggs[agg_idx];
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, agg.width);
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout),
			layout->validity_width);
}



static TupleDataCollection *
ResolveTdc(dsa_area *dsa, dsa_pointer tdc_dp)
{
	if (!DsaPointerIsValid(tdc_dp))
		return nullptr;
	return static_cast<TupleDataCollection *>(dsa_get_address(dsa, tdc_dp));
}

static PerfectHashAggSharedPayload *
ResolvePayload(dsa_area *dsa, dsa_pointer payload_dp)
{
	if (!DsaPointerIsValid(payload_dp))
		return nullptr;
	return static_cast<PerfectHashAggSharedPayload *>(dsa_get_address(dsa, payload_dp));
}

static dsa_pointer *
ResolveLocalRegistry(dsa_area *dsa, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->local_partitions_registry_dp))
		return nullptr;
	return static_cast<dsa_pointer *>(dsa_get_address(dsa, payload->local_partitions_registry_dp));
}

static uint32_t *
ResolveGlobalIndex(dsa_area *dsa, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !DsaPointerIsValid(payload->global_index_dp))
		return nullptr;
	return static_cast<uint32_t *>(dsa_get_address(dsa, payload->global_index_dp));
}

static buffer::YaapBufferSharedState *
ResolveBufferState(const ExecCtx &ctx)
{
	if (ctx.control == nullptr || !DsaPointerIsValid(ctx.control->buffer_state_root))
		return nullptr;
	return static_cast<buffer::YaapBufferSharedState *>(
		dsa_get_address(ctx.dsa, ctx.control->buffer_state_root));
}

static void
ReloadPerfectHashSegment(ExecCtx &ctx, PerfectHashAggSharedPayload *payload)
{
	if (payload == nullptr || !payload->segment_backed ||
		DsaPointerIsValid(payload->global_tdc_dp))
		return;
	auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa, payload->segment_arena_dp,
		buffer::YaapSegmentHandle{1, payload->segment_id, payload->segment_generation});
	if (segment == nullptr || ctx.control == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: perfect hash spilled segment missing")));
	buffer::YaapSpillStore spill(ctx.mcxt);
	spill.AttachSharedFileSet(&ctx.control->spill_fileset, segment->spill_extent.file_name);
	const buffer::YaapSegmentHandle handle{1, payload->segment_id, payload->segment_generation};
	if (!buffer::YaapSharedSegmentReload(ctx.dsa, ResolveBufferState(ctx), handle,
		payload->segment_arena_dp, &spill, segment->spill_extent))
	{
		for (uint32_t retry = 0; retry < 1000; ++retry)
		{
			const uint32_t state = pg_atomic_read_u32(&segment->state);
			if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
				break;
			if (state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
				ereport(ERROR, (errmsg("pg_yaap: perfect hash segment reload entered invalid state")));
			pg_usleep(100L);
		}
	}
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
	{
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
	}
	payload->global_tdc_dp = segment->payload_dp;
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
		elog(ERROR, "pg_yaap: perfect hash local TDC missing");
	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	const uint32_t new_capacity = Max(old_tdc->row_capacity * 2u, old_count + 1u);
	const uint32_t heap_capacity = old_tdc->heap_capacity > 0 ? old_tdc->heap_capacity * 2u :
		TupleDataCollectionDefaultHeapCapacity(local.layout, new_capacity);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		local.layout->row_width,
		heap_capacity);
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, local.layout->row_width, local.layout_dp, heap_capacity);
	for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
		if (copied_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: perfect hash local TDC grow overflow");
		const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
		CopyTdcRow(local.layout, old_tdc, src, new_tdc, dst);
	}
	dsa_free(ctx.dsa, local.local_tdc_dp);
	local.local_tdc_dp = new_tdc_dp;
	local.local_tdc = new_tdc;
}

static void
GrowGlobalTdc(ExecCtx &ctx, PerfectHashAggGlobalSinkState &global)
{
	if (global.payload != nullptr && global.payload->segment_backed)
		ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("pg_yaap: perfect hash segment capacity exceeded")));
	TupleDataCollection *old_tdc = global.global_tdc;
	if (old_tdc == nullptr)
		elog(ERROR, "pg_yaap: perfect hash global TDC missing");
	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	const uint32_t new_capacity = Max(old_tdc->row_capacity * 2u, old_count + 1u);
	const uint32_t heap_capacity = old_tdc->heap_capacity > 0 ? old_tdc->heap_capacity * 2u :
		TupleDataCollectionDefaultHeapCapacity(global.layout, new_capacity);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		global.layout->row_width,
		heap_capacity);
	auto *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc, new_capacity, global.layout->row_width, global.layout_dp, heap_capacity);
	for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
		if (copied_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: perfect hash global TDC grow overflow");
		const uint8_t *src = TupleDataCollectionGetRowConst(old_tdc, row_idx);
		CopyTdcRow(global.layout, old_tdc, src, new_tdc, dst);
	}
	global.payload->global_tdc_dp = new_tdc_dp;
	global.global_tdc = new_tdc;
}

static void
SinkChunkPerfectHash(ExecCtx &ctx,
                     PerfectHashAggLocalSinkState &local,
                     PipelineChunk &in)
{
	TupleDataCollection *tdc = local.local_tdc;
	if (tdc == nullptr)
		elog(ERROR, "pg_yaap: perfect hash local TDC missing");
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
			if (agg.kind != TdcAggKind::COUNT_STAR)
				materialize_slot(agg.src_col_idx);
			materialize_slot(agg.src_col2_idx);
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
		if (unlikely(canonical_idx == TDC_INVALID_ROW_INDEX))
		{
			while (pg_atomic_read_u32(&tdc->row_count) >= tdc->row_capacity)
			{
				GrowLocalTdc(ctx, local);
				tdc = local.local_tdc;
			}
			uint8_t *candidate_row = nullptr;
			canonical_idx = TupleDataCollectionAppendRow(tdc, &candidate_row);
			if (canonical_idx == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: perfect hash local row capacity exceeded");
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
				if (unlikely(key >= local.perfect_capacity))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
				if (unlikely(key >= local.perfect_capacity))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
				if (unlikely(key >= local.perfect_capacity))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
				if (unlikely(key >= local.perfect_capacity))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
				uint32_t canon = pair_cache[static_cast<uint32_t>(k0) * stride + k1];
				if (unlikely(canon == TDC_INVALID_ROW_INDEX))
				{
					if (unlikely(!d0_ok[k0] || !d1_ok[k1]))
						ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
					const uint32_t key = d0_scaled[k0] + d1_vals[k1];
					if (unlikely(key >= local.perfect_capacity))
						ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
				if (unlikely(!d0_ok[k0] || !d1_ok[k1]))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
				const uint32_t key = d0_scaled[k0] + d1_vals[k1];
				if (unlikely(key >= local.perfect_capacity))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
			uint32_t canon = single_cache[k0];
			if (unlikely(canon == TDC_INVALID_ROW_INDEX))
			{
				if (unlikely(!d0_ok[k0]))
					ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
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
						ereport(ERROR,
						        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
						         errmsg("pg_yaap: perfect hash key out of domain")));
					}
					code = static_cast<uint32_t>(v);
				}
				else
				{
					ereport(ERROR,
					        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					         errmsg("pg_yaap: perfect hash key out of domain")));
				}
				key = key * kPerfectHashRadix + code;
			}
			if (key >= local.perfect_capacity)
			{
				ereport(ERROR,
				        (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				         errmsg("pg_yaap: perfect hash key out of domain")));
			}
			canonical_rows[s] = insert_or_lookup(row_idx, key);
		}
	}

	const uint32_t distinct = pg_atomic_read_u32(&tdc->row_count);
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
			distinct);
	}
	else if (active_rows != nullptr)
	{
		UpdateAggregatesGather(local.layout,
			tdc->rows,
			tdc->row_width,
			canonical_rows.data(),
			in,
			active_rows,
			logical_n);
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
			logical_n);
	}
}

}  /* namespace */

SinkTaskPlan
ExecPerfectHashAggregate::GetCombineTaskPlan(ExecCtx &ctx, uint32_t run_tasks) const
{
	(void) ctx; (void) run_tasks;
	if (!DsaPointerIsValid(LoadSharedPayloadFromDescriptor(this)))
		elog(ERROR, "pg_yaap: perfect hash aggregate payload missing during COMBINE scheduling");
	/* One owner merges every producer's shared perfect-hash partial. */
	return {1, 1, false};
}

void
ExecPerfectHashAggregate::InitializeSharedSinkState(ExecCtx &ctx)
{
	const dsa_pointer layout_dp_val = layout_dp();
	const TupleDataLayout *layout = this->layout();
	if (layout == nullptr || !DsaPointerIsValid(layout_dp_val))
		elog(ERROR, "pg_yaap: perfect hash aggregate missing TupleDataLayout");

	dsa_pointer payload_dp = ResolveSharedPayloadDp();
	if (DsaPointerIsValid(payload_dp))
		return;

	const uint32_t max_groups = this->max_groups() > 0 ? this->max_groups() : 256;
	const uint32_t local_state_slot_count = ExecutionWorkerCount(ctx);
	const uint32_t perfect_capacity = perfect_hash_capacity();
	if (perfect_capacity == 0)
		elog(ERROR, "pg_yaap: perfect hash aggregate missing perfect capacity");

	payload_dp = dsa_allocate0(ctx.dsa, sizeof(PerfectHashAggSharedPayload));
	PerfectHashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	payload->max_groups = max_groups;
	payload->local_state_slot_count = local_state_slot_count;
	payload->perfect_hash_capacity = perfect_capacity;
	payload->finalized = false;
	payload->global_index_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(perfect_capacity) * sizeof(uint32_t));
	payload->local_partitions_registry_dp = dsa_allocate0(ctx.dsa,
		static_cast<size_t>(local_state_slot_count) * sizeof(dsa_pointer));
	const uint32_t row_capacity = std::min<uint32_t>(max_groups, 16384u);
	uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout,
		row_capacity);
	auto *buffer_state = ResolveBufferState(ctx);
	auto *arena = buffer_state != nullptr && ctx.control != nullptr
		? buffer::YaapSharedSegmentArenaResolve(ctx.dsa,
			ctx.control->shared_segment_arena_root) : nullptr;
	const uint64_t required = offsetof(TupleDataCollection, rows) +
		static_cast<uint64_t>(row_capacity) * layout->row_width + heap_capacity;
	if (buffer_state != nullptr && arena != nullptr && required <= arena->segment_size)
	{
		const auto handle = buffer::YaapSharedSegmentArenaAllocate(ctx.dsa,
			buffer_state, ctx.control->shared_segment_arena_root,
			ExecutionTaskSlot(ctx));
		auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
			ctx.control->shared_segment_arena_root, handle);
		if (segment == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: perfect hash segment allocation failed")));
		payload->global_tdc_dp = segment->payload_dp;
		payload->segment_arena_dp = ctx.control->shared_segment_arena_root;
		payload->segment_desc_dp = segment->self_dp;
		payload->segment_id = handle.segment_id;
		payload->segment_generation = handle.generation;
		payload->segment_backed = true;
	}
	else
	{
		payload->global_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
			max_groups, layout->row_width,
			TupleDataCollectionDefaultHeapCapacity(layout, max_groups));
		heap_capacity = TupleDataCollectionDefaultHeapCapacity(layout, max_groups);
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
		registry[slot] = InvalidDsaPointer;
	StoreSharedPayloadOnDescriptor(this, payload_dp);
}

std::unique_ptr<GlobalSinkState>
ExecPerfectHashAggregate::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<PerfectHashAggGlobalSinkState>();
	state->dsa = ctx.dsa;
	state->layout_dp = layout_dp();
	state->layout = layout();
	state->shared_payload_dp = ResolveSharedPayloadDp();
	state->max_groups = max_groups() > 0 ? max_groups() : 256;
	state->local_state_slot_count = ExecutionWorkerCount(ctx);

	if (state->layout == nullptr || !DsaPointerIsValid(state->layout_dp))
		elog(ERROR, "pg_yaap: perfect hash aggregate missing TupleDataLayout");

	state->payload = ResolvePayload(ctx.dsa, state->shared_payload_dp);

	if (state->payload == nullptr)
		elog(ERROR, "pg_yaap: perfect hash aggregate global payload not initialized");
	state->global_tdc = ResolveTdc(ctx.dsa, state->payload->global_tdc_dp);
	state->global_index = ResolveGlobalIndex(ctx.dsa, state->payload);
	if (state->global_tdc == nullptr || state->global_index == nullptr)
		elog(ERROR, "pg_yaap: perfect hash aggregate global state not initialized");

	return state;
}

std::unique_ptr<LocalSinkState>
ExecPerfectHashAggregate::GetLocalSinkState(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<PerfectHashAggGlobalSinkState &>(gstate);
	auto state = std::make_unique<PerfectHashAggLocalSinkState>();
	state->layout = global.layout;
	state->layout_dp = global.layout_dp;
	state->max_groups = global.max_groups;
	state->perfect_capacity = global.payload->perfect_hash_capacity;
	state->perfect_row_indices.assign(state->perfect_capacity, TDC_INVALID_ROW_INDEX);
	auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	const uint32_t slot = ExecutionTaskSlot(ctx);
	if (registry == nullptr || slot >= global.payload->local_state_slot_count)
		elog(ERROR, "pg_yaap: perfect hash local registry missing");

	if (DsaPointerIsValid(registry[slot]))
	{
		state->local_tdc_dp = registry[slot];
		state->local_tdc = ResolveTdc(ctx.dsa, state->local_tdc_dp);
		if (state->local_tdc == nullptr)
			elog(ERROR, "pg_yaap: perfect hash registered local TDC missing");
		const uint32_t existing = pg_atomic_read_u32(&state->local_tdc->row_count);
		for (uint32_t r = 0; r < existing; ++r)
		{
			uint32_t key = 0;
			const uint8_t *row = TupleDataCollectionGetRowConst(state->local_tdc, r);
			if (!EncodePerfectHashRowKey(state->layout, row, &key) ||
				key >= state->perfect_capacity)
				elog(ERROR, "pg_yaap: perfect hash reattach row key out of domain");
			state->perfect_row_indices[key] = r;
		}
		return state;
	}

	const uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(state->layout,
		state->max_groups);
	state->local_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		state->max_groups,
		state->layout->row_width,
		heap_capacity);
	state->local_tdc = ResolveTdc(ctx.dsa, state->local_tdc_dp);
	TupleDataCollectionInit(state->local_tdc,
		state->max_groups,
		state->layout->row_width,
		state->layout_dp,
		heap_capacity);
	registry[slot] = state->local_tdc_dp;

	return state;
}

PerfectHashAggLocalSinkState::~PerfectHashAggLocalSinkState() = default;

SinkResultType
ExecPerfectHashAggregate::SinkChunk(ExecCtx &ctx, PipelineChunk &in, OperatorSinkInput &input)
{
	auto &local = static_cast<PerfectHashAggLocalSinkState &>(input.local_state);
	const dsa_pointer before = local.local_tdc_dp;
	SinkChunkPerfectHash(ctx, local, in);
	if (local.local_tdc_dp != before)
	{
		auto &global = static_cast<PerfectHashAggGlobalSinkState &>(input.global_state);
		auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
		if (registry == nullptr || ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: perfect hash local registry missing after grow");
		registry[ExecutionTaskSlot(ctx)] = local.local_tdc_dp;
	}
	return SinkResultType::NEED_MORE_INPUT;
}

bool
ExecPerfectHashAggregate::TrySinkFusedFilterProjection(ExecCtx &ctx,
													   PipelineChunk &in,
													   OperatorSinkInput &input,
													   ExprEvalScratchState *filter_scratch,
													   ExprEvalScratchState *proj_scratch,
													   uint64_t *out_matched_rows)
{
	auto &local = static_cast<PerfectHashAggLocalSinkState &>(input.local_state);
	if (local.local_tdc == nullptr || local.layout == nullptr || in.logical_count() == 0)
		return false;
	if (!local.fused_preagg_cache)
		local.fused_preagg_cache = std::make_unique<FusedPreAggPlanCache>();
	auto &st = *local.fused_preagg_cache;

	if (!fused_preagg_detail::EnsureFusedPreAggCompiled(
			local.layout, YAAP_PREAGG_PERFECT_HASH, local.perfect_capacity,
			filter_scratch, proj_scratch, st))
		return false;

	const uint16_t n_in = static_cast<uint16_t>(st.prefix_plan.in_chunk_slots.size());
	const uint16_t n_out = static_cast<uint16_t>(st.prefix_plan.out_slots.size());
	YaapColumnSliceABI in_stack[32];
	std::vector<YaapColumnSliceABI> in_heap;
	YaapColumnSliceABI *in_slices = in_stack;
	if (n_in > 32) { in_heap.resize(n_in); in_slices = in_heap.data(); }

	YaapColumnSliceABI out_stack[16];
	std::vector<YaapColumnSliceABI> out_heap;
	YaapColumnSliceABI *out_slices = (n_out > 0) ? out_stack : nullptr;
	if (n_out > 16) { out_heap.resize(n_out); out_slices = out_heap.data(); }

	bool all_dense_nonnull = false;
	if (!fused_preagg_detail::BindFusedPreAggSlices(
			ctx, in, st, in_slices, out_slices, all_dense_nonnull))
		return false;

	yaap::core::EvalCtx eval_ctx{};
	eval_ctx.host_exec_state = ctx.control;
	eval_ctx.partial_selection = in.has_selection;
	eval_ctx.runtime_params = ctx.runtime_params;

	YaapJitErrorSlotABI err_slot{};
	YaapJitRuntimeContext jctx =
		yaap::core::jit::MakeJitRuntimeContext(eval_ctx, &in, &err_slot);

	const uint16_t active_count = in.logical_count();
	const uint16_t *sel_in = in.has_selection ? in.sel_rows() : nullptr;
	YaapCompiledFusedPreAggFn fn = all_dense_nonnull ? st.dense_fn : st.general_fn;

	const dsa_pointer before_dp = local.local_tdc_dp;
	const bool check_nulls = (local.layout->validity_width > 0);

	YaapFusedPreAggRuntimeArgsABI agg_args{};
	agg_args.perfect_table = local.perfect_row_indices.data();
	agg_args.perfect_capacity = local.perfect_capacity;
	agg_args.start_idx = 0;

	while (agg_args.start_idx < active_count)
	{
		agg_args.tdc_rows_base = local.local_tdc->rows;
		const int32_t status = fn(&jctx, in_slices, out_slices, sel_in, active_count, &agg_args);
		if (__builtin_expect(status == YAAP_JIT_STATUS_OK, 1))
			break;
		if (status == YAAP_JIT_STATUS_PREAGG_GROUP_MISS)
		{
			const uint16_t resume_pos = agg_args.out_resume_or_misses;
			const uint16_t phys_row = in.physical_row(resume_pos);
			if (!all_dense_nonnull && n_out > 0)
			{
				for (uint16_t i = 0; i < n_out; ++i)
				{
					ColumnVector *col = in.try_col(st.prefix_plan.out_slots[i].chunk_slot);
					if (col != nullptr && col->try_validity() != nullptr)
						const_cast<yaap::core::EvalValidityMask *>(col->try_validity())->recompute_all_valid(in.count);
				}
			}
			uint32_t key = 0;
			for (uint16_t k = 0; k < local.layout->column_count; ++k)
			{
				const TdcColumnDesc &col = local.layout->columns[k];
				const uint32_t code = (check_nulls && in.is_null(col.src_col_idx, phys_row))
					? kPerfectHashNullCode
					: static_cast<uint32_t>(in.get_uint8(col.src_col_idx, phys_row));
				key = key * kPerfectHashRadix + code;
			}
			if (key >= local.perfect_capacity)
				ereport(ERROR, (errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED), errmsg("pg_yaap: perfect hash key out of domain")));
			if (local.perfect_row_indices[key] == TDC_INVALID_ROW_INDEX)
			{
				while (pg_atomic_read_u32(&local.local_tdc->row_count) >= local.local_tdc->row_capacity)
					GrowLocalTdc(ctx, local);
				uint8_t *cand_row = nullptr;
				const uint32_t canon = TupleDataCollectionAppendRow(local.local_tdc, &cand_row);
				if (canon == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: perfect hash local row capacity exceeded");
				ScatterGroupOnly(local.layout, local.local_tdc, cand_row, in, phys_row);
				local.perfect_row_indices[key] = canon;
			}
			agg_args.start_idx = resume_pos;
			continue;
		}
		if ((status == YAAP_JIT_STATUS_DECIMAL_SPECIAL_FALLBACK ||
			 status == YAAP_JIT_STATUS_ENCODED_VECTOR_FALLBACK) &&
			agg_args.start_idx == 0 && agg_args.out_matched_rows == 0)
		{
			return false;
		}
		fused_preagg_detail::ReportFusedPreAggKernelError(status, err_slot);
	}

	if (local.local_tdc_dp != before_dp)
	{
		auto &global = static_cast<PerfectHashAggGlobalSinkState &>(input.global_state);
		auto *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
		if (registry == nullptr || ExecutionTaskSlot(ctx) >= global.payload->local_state_slot_count)
			elog(ERROR, "pg_yaap: perfect hash local registry missing after grow");
		registry[ExecutionTaskSlot(ctx)] = local.local_tdc_dp;
	}
	if (out_matched_rows != nullptr)
		*out_matched_rows = agg_args.out_matched_rows;
	return true;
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

	dsa_pointer *registry = ResolveLocalRegistry(ctx.dsa, global.payload);
	if (registry == nullptr)
		elog(ERROR, "pg_yaap: perfect hash local registry missing");
	for (uint32_t slot = 0; slot < global.payload->local_state_slot_count; ++slot)
	{
		if (!DsaPointerIsValid(registry[slot]))
			continue;
		const dsa_pointer local_dp = registry[slot];
		auto *local_tdc = ResolveTdc(ctx.dsa, local_dp);
		if (local_tdc == nullptr)
			elog(ERROR, "pg_yaap: perfect hash registered local TDC missing");
		const uint32_t local_row_count = pg_atomic_read_u32(&local_tdc->row_count);
		for (uint32_t row_idx = 0; row_idx < local_row_count; ++row_idx)
		{
			const uint8_t *src_row = TupleDataCollectionGetRowConst(local_tdc, row_idx);
			uint32_t key = 0;
			if (!EncodePerfectHashRowKey(global.layout, src_row, &key) ||
				key >= global.payload->perfect_hash_capacity)
			{
				elog(ERROR, "pg_yaap: perfect hash combine row key out of domain");
			}

			uint32_t canonical_idx = global.global_index[key];
			if (canonical_idx == TDC_INVALID_ROW_INDEX)
			{
				while (pg_atomic_read_u32(&global.global_tdc->row_count) >= global.global_tdc->row_capacity)
					GrowGlobalTdc(ctx, global);
				uint8_t *dst_row = nullptr;
				canonical_idx = TupleDataCollectionAppendRow(global.global_tdc, &dst_row);
				if (canonical_idx == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: perfect hash global row capacity exceeded");
				std::memcpy(dst_row, src_row, global.layout->row_width);
				global.global_index[key] = canonical_idx;
			}
			else
			{
				uint8_t *dst_row = TupleDataCollectionGetRow(global.global_tdc, canonical_idx);
				CombineAggregates(global.layout, dst_row, src_row);
			}
		}
		/* RUN is behind the event barrier and no producer may touch these
		 * rows again. Its private state owns only a non-owning DSA pointer. */
		dsa_free(ctx.dsa, local_dp);
		registry[slot] = InvalidDsaPointer;
	}
	if (input.local_state != nullptr)
	{
		auto &local = static_cast<PerfectHashAggLocalSinkState &>(*input.local_state);
		local.local_tdc = nullptr;
		local.local_tdc_dp = InvalidDsaPointer;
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
		auto *segment = buffer::YaapSharedSegmentResolve(ctx.dsa,
			global.payload->segment_arena_dp,
			buffer::YaapSegmentHandle{1, global.payload->segment_id,
				global.payload->segment_generation});
		if (segment == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: perfect hash segment missing during finalize")));
		const uint64_t used = offsetof(TupleDataCollection, rows) +
			static_cast<uint64_t>(pg_atomic_read_u32(&global.global_tdc->row_count)) *
			global.global_tdc->row_width + pg_atomic_read_u32(&global.global_tdc->heap_used);
		buffer::YaapSharedSegmentSetUsed(segment, static_cast<uint32_t>(used));
		buffer::YaapSharedSegmentSeal(segment);
		buffer::YaapSharedSegmentPublish(segment);
		auto *buffer_state = ResolveBufferState(ctx);
		if (buffer_state != nullptr && buffer::YaapBufferOverSoftLimit(buffer_state))
		{
			if (ctx.control == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: perfect hash spill control missing")));
			buffer::YaapSpillStore spill(ctx.mcxt);
			spill.AttachSharedFileSet(&ctx.control->spill_fileset, "pg_yaap_perfect_hash");
			if (!buffer::YaapSharedSegmentSpill(ctx.dsa, buffer_state,
				buffer::YaapSegmentHandle{1, global.payload->segment_id,
					global.payload->segment_generation}, global.payload->segment_arena_dp,
				&spill, &segment->spill_extent))
				ereport(ERROR, (errmsg("pg_yaap: perfect hash segment spill failed")));
			global.payload->global_tdc_dp = InvalidDsaPointer;
			global.global_tdc = nullptr;
		}
	}
	global.payload->finalized = true;
	global.finalized = true;
	return SinkFinalizeType::READY;
}

std::unique_ptr<GlobalSourceState>
ExecPerfectHashAggregate::GetGlobalSourceState(ExecCtx &ctx)
{
	auto state = std::make_unique<PerfectHashAggGlobalSourceState>();
	dsa_pointer payload_dp = DsaPointerIsValid(shared_payload_dp()) ? shared_payload_dp() :
		LoadSharedPayloadFromDescriptor(this);
	state->payload = ResolvePayload(ctx.dsa, payload_dp);
	if (state->payload == nullptr)
		elog(ERROR, "pg_yaap: perfect hash source payload not initialized");
	ReloadPerfectHashSegment(ctx, state->payload);
	state->global_tdc = ResolveTdc(ctx.dsa, state->payload->global_tdc_dp);
	if (state->global_tdc == nullptr)
		elog(ERROR, "pg_yaap: perfect hash source TDC missing");
	state->layout = layout();
	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: perfect hash source layout missing");
	state->finalized = state->payload->finalized;
	return state;
}

std::unique_ptr<LocalSourceState>
ExecPerfectHashAggregate::GetLocalSourceState(ExecCtx &ctx, GlobalSourceState &gstate)
{
	(void) ctx;
	(void) gstate;
	return std::make_unique<PerfectHashAggLocalSourceState>();
}

SourceResultType
ExecPerfectHashAggregate::GetData(ExecCtx &ctx, PipelineChunk &out, OperatorSourceInput &input)
{
	auto &global = static_cast<PerfectHashAggGlobalSourceState &>(input.global_state);
	(void) input.local_state;
	(void) ctx;
	out.reset();
	ResetAggregateOutputDecimalSpecial(global.layout, out);
	if (!global.payload->finalized)
		return SourceResultType::FINISHED;
	if (global.global_tdc == nullptr || !global.global_tdc->finalized)
		return SourceResultType::FINISHED;

	const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
	while (global.source_cursor < row_count && out.count < PIPELINE_DEFAULT_CHUNK_SIZE)
	{
		const uint8_t *row = TupleDataCollectionGetRowConst(global.global_tdc, global.source_cursor++);
		GatherDense(global.layout, global.global_tdc, row, out, out.count, ctx.dsa, &ctx.runtime_params);
		++out.count;
	}

	if (out.count == 0 && global.payload->segment_backed &&
		!global.segment_retired && !global.payload->segment_retired)
	{
		auto *state = ResolveBufferState(ctx);
		const buffer::YaapSegmentHandle handle{1, global.payload->segment_id,
			global.payload->segment_generation};
		if (state == nullptr || !buffer::YaapSharedSegmentRetire(ctx.dsa, state,
			global.payload->segment_arena_dp, handle))
			ereport(ERROR, (errmsg("pg_yaap: perfect hash segment retire failed")));
		global.segment_retired = true;
		global.payload->segment_retired = true;
	}
	return out.count > 0 ? SourceResultType::HAVE_MORE_OUTPUT : SourceResultType::FINISHED;
}

void
ExecPerfectHashAggregate::ReleaseAtQueryEnd(ExecCtx &ctx)
{
	if (ctx.dsa == nullptr)
		return;
	const dsa_pointer payload_dp = ResolveSharedPayloadDp();
	PerfectHashAggSharedPayload *payload = ResolvePayload(ctx.dsa, payload_dp);
	if (payload == nullptr)
		return;

	if (payload->segment_backed)
	{
		if (!payload->segment_retired)
		{
			auto *state = ResolveBufferState(ctx);
			if (state != nullptr && DsaPointerIsValid(payload->segment_arena_dp))
			{
				const buffer::YaapSegmentHandle handle{1, payload->segment_id,
					payload->segment_generation};
				(void) buffer::YaapSharedSegmentRetire(ctx.dsa, state,
					payload->segment_arena_dp, handle);
			}
			payload->segment_retired = true;
		}
		payload->global_tdc_dp = InvalidDsaPointer;
	}
	else if (DsaPointerIsValid(payload->global_tdc_dp))
	{
		dsa_free(ctx.dsa, payload->global_tdc_dp);
		payload->global_tdc_dp = InvalidDsaPointer;
	}

	if (DsaPointerIsValid(payload->global_index_dp))
	{
		dsa_free(ctx.dsa, payload->global_index_dp);
		payload->global_index_dp = InvalidDsaPointer;
	}

	if (DsaPointerIsValid(payload->local_partitions_registry_dp))
	{
		dsa_pointer *registry = ResolveLocalRegistry(ctx.dsa, payload);
		if (registry != nullptr)
		{
			for (uint32_t slot = 0; slot < payload->local_state_slot_count; ++slot)
			{
				if (DsaPointerIsValid(registry[slot]))
				{
					dsa_free(ctx.dsa, registry[slot]);
					registry[slot] = InvalidDsaPointer;
				}
			}
		}
		dsa_free(ctx.dsa, payload->local_partitions_registry_dp);
		payload->local_partitions_registry_dp = InvalidDsaPointer;
	}
}

std::unique_ptr<OperatorState>
ExecPerfectHashAggregate::GetOperatorState(ExecCtx &ctx)
{
	(void) ctx;
	return std::make_unique<PerfectHashAggOperatorState>();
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
