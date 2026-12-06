#include "parallel/pipeline/output_sink.hpp"

#include <algorithm>
#include <cstring>

extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "executor/executor.h"
#include "executor/tuptable.h"
#include "port/atomics.h"
#include "storage/lwlock.h"
#include "utils/date.h"
#include "utils/timestamp.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/lsyscache.h"
#include "utils/numeric.h"
#include "utils/builtins.h"
}

#include <vector>

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "core/data_chunk.hpp"
#include "core/dsa_allocation.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"
#include "parallel/pipeline/tuple_data_collection.hpp"
#include "parallel/pipeline/tuple_data_layout.hpp"
#include "parallel/pipeline/tuple_data_ops.hpp"
#include "parallel/pipeline/dsm_control.hpp"
#include "parallel/pipeline/execution_slots.hpp"
#include "parallel/pipeline/cancel.hpp"
#include "parallel/pipeline/physical_order.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_spill_store.hpp"

namespace pg_yaap {
namespace pipeline {

extern "C" {
extern bool pg_yaap_trace_hooks;
}

namespace {

static inline bool
LayoutHasStringColumns(const TupleDataLayout *layout)
{
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return true;
	}
	return false;
}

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

static yaap::adapter::postgres::PgColumnCodecSpec
ResolveOutputCodecSpec(const ColumnSchema &col, Form_pg_attribute attr)
{
	using yaap::adapter::postgres::ClassifyPgTypeOidCodec;
	using yaap::adapter::postgres::PgCodecKind;
	using yaap::adapter::postgres::PgColumnCodecSpec;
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

static Datum
EncodeColumnFromRow(const ColumnSchema &col,
	                const yaap::adapter::postgres::PgColumnCodecSpec &spec,
	                const TupleDataLayout *layout,
	                const TupleDataCollection *tdc,
	                const uint8_t *row_ptr)
{
	using yaap::adapter::postgres::PgCodecKind;
	using yaap::adapter::postgres::PgEdgeCodec;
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
			if (ColumnSchemaIsDecimal(col))
			{
				const int16_t scale = layout_col != nullptr
					? layout_col->numeric_scale
					: layout_agg->numeric_scale;
				return PgEdgeCodec::EncodeScaledInt64SlotDatum(spec, value, scale);
			}
			if (spec.kind == PgCodecKind::kNumericScaled)
				return PgEdgeCodec::EncodeScaledInt64SlotDatum(spec, value, 0);
			return PgEdgeCodec::EncodeInt64SlotDatum(spec, value);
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
			VecStringRef ref{};
			std::memcpy(&ref, row_ptr + offset, sizeof(ref));
			const char *ptr = VecStringRefDataPtr(ref,
				tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc)) : nullptr);
			return PgEdgeCodec::EncodeStringSlotDatum(spec, ptr, ref.len);
		}
		default:
			break;
	}
	elog(ERROR, "pg_yaap: unknown storage_phys %u", static_cast<unsigned>(col.storage_phys));
	return (Datum) 0;
}

static const TupleDataLayout *
ResolveLayout(dsa_area *dsa, dsa_pointer layout_dp)
{
	if (!DsaPointerIsValid(layout_dp))
		return nullptr;
	return static_cast<const TupleDataLayout *>(dsa_get_address(dsa, layout_dp));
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

static void
EnsureOutputSegmentResident(ExecCtx &ctx, OutputSharedPayload *payload,
								buffer::YaapSharedSegmentDesc *segment)
{
	if (payload == nullptr || segment == nullptr)
		ereport(ERROR, (errmsg("pg_yaap: output segment descriptor missing")));
	const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id,
		segment->generation};
	if (pg_atomic_read_u32(&segment->state) ==
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::SPILLED))
	{
		if (ctx.control == nullptr)
			ereport(ERROR, (errmsg("pg_yaap: output spill control missing")));
		buffer::YaapSpillStore spill(ctx.mcxt);
		spill.AttachSharedFileSet(&ctx.control->spill_fileset,
			segment->spill_extent.file_name);
		if (!buffer::YaapSharedSegmentReload(ctx.dsa, ResolveBufferState(ctx), handle,
			payload->segment_arena_dp, &spill, segment->spill_extent))
		{
			for (uint32_t retry = 0; retry < 1000; ++retry)
			{
				const uint32_t state = pg_atomic_read_u32(&segment->state);
				if (state == static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED))
					break;
				if (state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::RELOADING) &&
					state != static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
					ereport(ERROR, (errmsg("pg_yaap: output segment reload entered invalid state")));
				pg_usleep(100L);
			}
		}
		if (pg_atomic_read_u32(&segment->state) ==
			static_cast<uint32_t>(buffer::YaapSharedSegmentState::WRITABLE_LOCAL))
		{
			buffer::YaapSharedSegmentSeal(segment);
			buffer::YaapSharedSegmentPublish(segment);
		}
	}
	if (pg_atomic_read_u32(&segment->state) !=
		static_cast<uint32_t>(buffer::YaapSharedSegmentState::PUBLISHED) ||
		!DsaPointerIsValid(segment->payload_dp))
		ereport(ERROR, (errmsg("pg_yaap: output segment is not readable")));
}

static int
CompareOutputKeyColumns(const TupleDataCollection *tdc_a,
	                   const TupleDataCollection *tdc_b,
	                   const TdcColumnDesc &col,
	                   const uint8_t *row_a,
	                   const uint8_t *row_b)
{
	const uint8_t *a = row_a + col.offset;
	const uint8_t *b = row_b + col.offset;

	switch (col.kind)
	{
		case TdcColumnKind::UINT8:
		{
			uint8_t va, vb;
			std::memcpy(&va, a, sizeof(va));
			std::memcpy(&vb, b, sizeof(vb));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::INT16:
		{
			int16_t va, vb;
			std::memcpy(&va, a, sizeof(va));
			std::memcpy(&vb, b, sizeof(vb));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::INT32:
		{
			int32_t va, vb;
			std::memcpy(&va, a, sizeof(int32_t));
			std::memcpy(&vb, b, sizeof(int32_t));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::UINT32:
		{
			uint32_t va, vb;
			std::memcpy(&va, a, sizeof(va));
			std::memcpy(&vb, b, sizeof(vb));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::INT64:
		{
			int64_t va, vb;
			std::memcpy(&va, a, sizeof(int64_t));
			std::memcpy(&vb, b, sizeof(int64_t));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::INT128:
		{
			NumericWideInt va, vb;
			std::memcpy(&va, a, sizeof(NumericWideInt));
			std::memcpy(&vb, b, sizeof(NumericWideInt));
			return (va < vb) ? -1 : (va > vb) ? 1 : 0;
		}
		case TdcColumnKind::FLOAT32:
		{
			float va, vb;
			std::memcpy(&va, a, sizeof(va));
			std::memcpy(&vb, b, sizeof(vb));
			return ::yaap::core::kernels::CompareFloatPg(va, vb);
		}
		case TdcColumnKind::FLOAT64:
		{
			double va, vb;
			std::memcpy(&va, a, sizeof(double));
			std::memcpy(&vb, b, sizeof(double));
			return ::yaap::core::kernels::CompareDoublePg(va, vb);
		}
		case TdcColumnKind::STRING_REF:
		{
			VecStringRef ref_a;
			VecStringRef ref_b;
			std::memcpy(&ref_a, a, sizeof(ref_a));
			std::memcpy(&ref_b, b, sizeof(ref_b));
			const char *base_a = tdc_a != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_a)) : nullptr;
			const char *base_b = tdc_b != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc_b)) : nullptr;
			const char *ptr_a = VecStringRefDataPtr(ref_a, base_a);
			const char *ptr_b = VecStringRefDataPtr(ref_b, base_b);
			const uint32_t cmp_len = ref_a.len < ref_b.len ? ref_a.len : ref_b.len;
			const int cmp = cmp_len > 0 ? std::memcmp(ptr_a, ptr_b, cmp_len) : 0;
			if (cmp != 0)
				return cmp < 0 ? -1 : 1;
			return (ref_a.len < ref_b.len) ? -1 : (ref_a.len > ref_b.len) ? 1 : 0;
		}
	}

	return 0;
}

static int
CompareStoredOutputRowsBySortKey(const TupleDataLayout *layout,
	                             const SortKeyDesc *sort_keys,
	                             uint16_t n_sort_keys,
	                             const TupleDataCollection *tdc_a,
	                             const uint8_t *row_a,
	                             const TupleDataCollection *tdc_b,
	                             const uint8_t *row_b)
{
	for (uint16_t i = 0; i < n_sort_keys; ++i)
	{
		const SortKeyDesc &key = sort_keys[i];
		if (key.col_idx >= layout->column_count)
			continue;
		const bool null_a = TupleDataLayoutColumnIsNull(layout, row_a, key.col_idx);
		const bool null_b = TupleDataLayoutColumnIsNull(layout, row_b, key.col_idx);
		if (null_a != null_b)
			return null_a == key.nulls_first ? -1 : 1;
		if (null_a)
			continue;
		const int cmp = CompareOutputKeyColumns(tdc_a,
			tdc_b,
			layout->columns[key.col_idx],
			row_a,
			row_b);
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

static int
CompareStoredOutputRows(const OutputGlobalState &global,
	                    const uint8_t *row_a,
	                    const uint8_t *row_b)
{
	return CompareStoredOutputRowsBySortKey(global.layout,
		global.sort_keys,
		global.n_sort_keys,
		global.global_tdc,
		row_a,
		global.global_tdc,
		row_b);
}

/* Two rows are peers when every final sort key compares equal.  Peers are the
 * rows `FETCH FIRST n ROWS WITH TIES` adds to the LIMIT window; the rows may
 * live in different collections (sorted output vs. a snapshot of the window's
 * last row). */
static inline bool
StoredOutputRowsArePeers(const TupleDataLayout *layout,
	                       const SortKeyDesc *sort_keys,
	                       uint16_t n_sort_keys,
	                       const TupleDataCollection *tdc_a,
	                       const uint8_t *row_a,
	                       const TupleDataCollection *tdc_b,
	                       const uint8_t *row_b)
{
	return CompareStoredOutputRowsBySortKey(layout,
		sort_keys,
		n_sort_keys,
		tdc_a,
		row_a,
		tdc_b,
		row_b) == 0;
}

static int
CompareChunkRowToStoredRow(const OutputGlobalState &global,
	                       const PipelineChunk &chunk,
	                       uint16_t row_idx,
	                       const uint8_t *stored_row)
{
	for (uint16_t i = 0; i < global.n_sort_keys; ++i)
	{
		const SortKeyDesc &key = global.sort_keys[i];
		if (key.col_idx >= global.layout->column_count ||
			key.col_idx >= global.input_schema->n_columns)
			continue;

		const ColumnSchema &schema_col = global.input_schema->columns[key.col_idx];
		const TdcColumnDesc &layout_col = global.layout->columns[key.col_idx];
		const bool lhs_null = chunk.is_null(schema_col.chunk_slot, row_idx);
		const bool rhs_null = TupleDataLayoutColumnIsNull(global.layout, stored_row, key.col_idx);
		if (lhs_null != rhs_null)
			return lhs_null == key.nulls_first ? -1 : 1;
		if (lhs_null)
			continue;
		int cmp = 0;
		switch (layout_col.kind)
		{
			case TdcColumnKind::UINT8:
			{
				const uint8_t lhs = chunk.get_uint8(schema_col.chunk_slot, row_idx);
				uint8_t rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT16:
			{
				const int16_t lhs = chunk.get_int16(schema_col.chunk_slot, row_idx);
				int16_t rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT32:
			{
				const int32_t lhs = chunk.get_int32(schema_col.chunk_slot, row_idx);
				int32_t rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::UINT32:
			{
				const uint32_t lhs = chunk.get_uint32(schema_col.chunk_slot, row_idx);
				uint32_t rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT64:
			{
				const int64_t lhs = chunk.get_int64(schema_col.chunk_slot, row_idx);
				int64_t rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::INT128:
			{
				const NumericWideInt lhs = chunk.get_int128(schema_col.chunk_slot, row_idx);
				NumericWideInt rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = (lhs < rhs) ? -1 : (lhs > rhs) ? 1 : 0;
				break;
			}
			case TdcColumnKind::FLOAT32:
			{
				const float lhs = chunk.get_float32(schema_col.chunk_slot, row_idx);
				float rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareFloatPg(lhs, rhs);
				break;
			}
			case TdcColumnKind::FLOAT64:
			{
				const double lhs = chunk.get_double(schema_col.chunk_slot, row_idx);
				double rhs = 0;
				std::memcpy(&rhs, stored_row + layout_col.offset, sizeof(rhs));
				cmp = ::yaap::core::kernels::CompareDoublePg(lhs, rhs);
				break;
			}
			case TdcColumnKind::STRING_REF:
			{
				const VecStringRef lhs_ref = chunk.get_string_ref(schema_col.chunk_slot, row_idx);
				const char *lhs_ptr = chunk.get_string_ptr(schema_col.chunk_slot, row_idx);
				VecStringRef rhs_ref;
				std::memcpy(&rhs_ref, stored_row + layout_col.offset, sizeof(rhs_ref));
				const char *rhs_ptr = VecStringRefDataPtr(rhs_ref,
					reinterpret_cast<const char *>(TupleDataCollectionHeapConst(global.global_tdc)));
				const uint32_t cmp_len = lhs_ref.len < rhs_ref.len ? lhs_ref.len : rhs_ref.len;
				cmp = cmp_len > 0 ? std::memcmp(lhs_ptr, rhs_ptr, cmp_len) : 0;
				if (cmp != 0)
					cmp = cmp < 0 ? -1 : 1;
				else
					cmp = (lhs_ref.len < rhs_ref.len) ? -1 : (lhs_ref.len > rhs_ref.len) ? 1 : 0;
				break;
			}
		}
		if (cmp != 0)
			return key.asc ? cmp : -cmp;
	}
	return 0;
}

static uint32_t
FindWorstTopNRowIndex(const OutputGlobalState &global)
{
	const uint32_t row_count = pg_atomic_read_u32(
		const_cast<pg_atomic_uint32 *>(&global.global_tdc->row_count));
	uint32_t worst_idx = 0;
	for (uint32_t row_idx = 1; row_idx < row_count; ++row_idx)
	{
		const uint8_t *candidate = TupleDataCollectionGetRowConst(global.global_tdc, row_idx);
		const uint8_t *worst = TupleDataCollectionGetRowConst(global.global_tdc, worst_idx);
		if (CompareStoredOutputRows(global, candidate, worst) > 0)
			worst_idx = row_idx;
	}
	return worst_idx;
}

static void
CopyTdcRow(const TupleDataLayout *layout,
	       const TupleDataCollection *src_tdc,
	       const uint8_t *src_row,
	       TupleDataCollection *dst_tdc,
	       uint8_t *dst_row)
{
	if (!LayoutHasStringColumns(layout))
	{
		std::memcpy(dst_row, src_row, layout->row_width);
		return;
	}

	for (uint16_t col_idx = 0; col_idx < layout->column_count; ++col_idx)
	{
		const TdcColumnDesc &col = layout->columns[col_idx];
		if (col.kind != TdcColumnKind::STRING_REF)
		{
			std::memcpy(dst_row + col.offset, src_row + col.offset, col.width);
			continue;
		}

		VecStringRef src_ref;
		std::memcpy(&src_ref, src_row + col.offset, sizeof(src_ref));
		const char *src_ptr = VecStringRefDataPtr(src_ref,
			src_tdc != nullptr ? reinterpret_cast<const char *>(TupleDataCollectionHeapConst(src_tdc)) : nullptr);
		VecStringRef dst_ref;
		if (!TupleDataCollectionStoreStringBytes(dst_tdc, src_ptr, src_ref.len, &dst_ref))
			elog(ERROR, "pg_yaap: output TDC grow ran out of heap");
		std::memcpy(dst_row + col.offset, &dst_ref, sizeof(dst_ref));
	}

	for (uint16_t agg_idx = 0; agg_idx < layout->aggregate_count; ++agg_idx)
	{
		const TdcAggregateDesc &agg = layout->aggregates[agg_idx];
		const uint16_t width = TupleDataLayoutAggregateWidth(agg.kind);
		std::memcpy(dst_row + agg.offset, src_row + agg.offset, width);
	}
	if (layout->validity_width > 0)
		std::memcpy(dst_row + TupleDataLayoutValidityOffset(layout),
			src_row + TupleDataLayoutValidityOffset(layout), layout->validity_width);
}

static inline void
AppendChunkRowToTdc(const OutputGlobalState &global,
	                TupleDataCollection *tdc,
	                uint8_t *row_ptr,
	                const PipelineChunk &chunk,
	                uint16_t row_idx)
{
	Scatter(global.layout, tdc, row_ptr, chunk, row_idx);
}

static dsa_pointer
GrowOutputTdc(ExecCtx &ctx, OutputGlobalState &global, uint32_t required_heap_bytes)
{
	dsa_pointer old_tdc_dp = global.shared_payload != nullptr
		? global.shared_payload->tdc_dp : InvalidDsaPointer;
	TupleDataCollection *old_tdc = global.global_tdc;
	if (old_tdc == nullptr || global.layout == nullptr)
		elog(ERROR, "pg_yaap: output TDC missing during grow");
	const uint32_t old_count = pg_atomic_read_u32(&old_tdc->row_count);
	uint32_t new_capacity = std::max(old_tdc->row_capacity * 2u, old_count + 1u);
	new_capacity = TupleDataCollectionClampRowCapacity(new_capacity,
		old_tdc->row_width,
		required_heap_bytes,
		old_count + 1u);
	const uint32_t heap_capacity = TupleDataCollectionGrowHeapCapacity(global.layout,
		old_tdc,
		new_capacity,
		required_heap_bytes);
	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		new_capacity,
		old_tdc->row_width,
		heap_capacity);
	TupleDataCollection *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc,
		new_capacity,
		old_tdc->row_width,
		old_tdc->layout_dp,
		heap_capacity);
	for (uint32_t row_idx = 0; row_idx < old_count; ++row_idx)
	{
		uint8_t *dst = nullptr;
		const uint32_t copied_idx = TupleDataCollectionAppendRow(new_tdc, &dst);
		if (copied_idx == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: output TDC grow copy overflow");
		CopyTdcRow(global.layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, row_idx),
			new_tdc,
			dst);
	}
	global.global_tdc = new_tdc;
	if (global.shared_payload != nullptr)
		global.shared_payload->tdc_dp = new_tdc_dp;
	if (DsaPointerIsValid(old_tdc_dp))
		dsa_free(ctx.dsa, old_tdc_dp);
	return global.shared_payload_dp;
}

static dsa_pointer
ReplaceWorstTopNRow(ExecCtx &ctx,
	                OutputGlobalState &global,
	                const PipelineChunk &chunk,
	                uint16_t row_idx,
	                uint32_t worst_idx)
{
	dsa_pointer old_tdc_dp = global.shared_payload != nullptr
		? global.shared_payload->tdc_dp : InvalidDsaPointer;
	TupleDataCollection *old_tdc = global.global_tdc;
	if (old_tdc == nullptr || global.layout == nullptr)
		elog(ERROR, "pg_yaap: top-N output TDC missing during replacement");

	const uint32_t row_capacity = old_tdc->row_capacity;
	const uint32_t row_count = pg_atomic_read_u32(&old_tdc->row_count);
	uint64_t heap_needed = TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, chunk, row_idx);
	for (uint32_t existing_idx = 0; existing_idx < row_count; ++existing_idx)
	{
		if (existing_idx == worst_idx)
			continue;
		heap_needed += TupleDataCollectionRequiredHeapBytesForRow(global.layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, existing_idx));
	}
	uint32_t heap_capacity = TupleDataCollectionDefaultHeapCapacity(global.layout, row_capacity);
	if (heap_needed > heap_capacity)
		heap_capacity = static_cast<uint32_t>(heap_needed);
	TupleDataCollectionCheckFlatAllocSize(row_capacity, old_tdc->row_width, heap_capacity);

	dsa_pointer new_tdc_dp = TupleDataCollectionAllocate(ctx.dsa,
		row_capacity,
		old_tdc->row_width,
		heap_capacity);
	TupleDataCollection *new_tdc = ResolveTdc(ctx.dsa, new_tdc_dp);
	TupleDataCollectionInit(new_tdc,
		row_capacity,
		old_tdc->row_width,
		old_tdc->layout_dp,
		heap_capacity);
	for (uint32_t existing_idx = 0; existing_idx < row_count; ++existing_idx)
	{
		if (existing_idx == worst_idx)
			continue;
		uint8_t *dst = nullptr;
		if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
			elog(ERROR, "pg_yaap: top-N output replacement overflow while copying survivors");
		CopyTdcRow(global.layout,
			old_tdc,
			TupleDataCollectionGetRowConst(old_tdc, existing_idx),
			new_tdc,
			dst);
	}
	uint8_t *dst = nullptr;
	if (TupleDataCollectionAppendRow(new_tdc, &dst) == TDC_INVALID_ROW_INDEX)
		elog(ERROR, "pg_yaap: top-N output replacement overflow while appending new row");
	AppendChunkRowToTdc(global, new_tdc, dst, chunk, row_idx);
	global.global_tdc = new_tdc;
	if (global.shared_payload != nullptr)
		global.shared_payload->tdc_dp = new_tdc_dp;
	if (DsaPointerIsValid(old_tdc_dp))
		dsa_free(ctx.dsa, old_tdc_dp);
	return global.shared_payload_dp;
}

}

bool
OutputSink::IsSinkSaturated(ExecCtx &ctx) const
{
	const uint64 max_emit = max_emit_rows_ > 0 ? max_emit_rows_ :
		(desc_ ? desc_->body.output.max_emit_rows : 0);
	const uint16_t n_sort = n_final_sort_keys_ > 0 ? n_final_sort_keys_ :
		(desc_ ? desc_->body.output.n_sort_keys : 0);
	if (max_emit == 0 || n_sort != 0 || ctx.dsa == nullptr)
		return false;
	const dsa_pointer payload_dp = (desc_ && DsaPointerIsValid(desc_->body.output.shared_payload)) ?
		desc_->body.output.shared_payload : shared_payload_dp_;
	if (!DsaPointerIsValid(payload_dp))
		return false;
	auto *payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (payload == nullptr)
		return false;
	const uint64 skip_rows = payload->skip_emit_rows > 0 ? payload->skip_emit_rows : skip_emit_rows_;
	const uint64 row_cap_limit = (skip_rows <= UINT64_MAX - max_emit)
		? skip_rows + max_emit : UINT64_MAX;
	bool saturated = false;
	LWLockAcquire(&payload->write_lock, LW_SHARED);
	if (payload->segment_backed)
		saturated = payload->segment_row_count >= row_cap_limit;
	else if (DsaPointerIsValid(payload->tdc_dp))
	{
		auto *tdc = static_cast<TupleDataCollection *>(dsa_get_address(ctx.dsa, payload->tdc_dp));
		saturated = (tdc != nullptr && pg_atomic_read_u32(&tdc->row_count) >= row_cap_limit);
	}
	LWLockRelease(&payload->write_lock);
	return saturated;
}

int
OutputSink::MaxThreads(ExecCtx &ctx) const
{
	const uint64 max_emit = max_emit_rows_ > 0 ? max_emit_rows_ :
		(desc_ ? desc_->body.output.max_emit_rows : 0);
	const uint16_t n_sort = n_final_sort_keys_ > 0 ? n_final_sort_keys_ :
		(desc_ ? desc_->body.output.n_sort_keys : 0);
	if (max_emit > 0 && n_sort == 0)
		return 1;
	return static_cast<int>(ExecutionWorkerCount(ctx));
}

static void
SyncOutputGlobalStateFromPayload(ExecCtx &ctx, OutputGlobalState &global)
{
	if (global.shared_payload == nullptr)
		return;
	auto *payload = global.shared_payload;
	global.global_tdc = ResolveTdc(ctx.dsa, payload->tdc_dp);
	if (global.global_tdc == nullptr)
		elog(ERROR, "pg_yaap: output sink global TDC resolve failed");
	if (payload->segment_backed && global.segmented_writer_initialized &&
		DsaPointerIsValid(payload->segment_arena_dp) && ctx.control != nullptr)
	{
		const uint32_t arena_id =
			(payload->segment_arena_dp == ctx.control->shared_segment_arena_root) ? 1u : 0u;
		if (payload->segment_id != UINT32_MAX)
			global.segmented_writer.active = {
				arena_id, payload->segment_id, payload->segment_generation};
		if (DsaPointerIsValid(payload->segment_first_desc_dp))
		{
			const auto *first_seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(ctx.dsa, payload->segment_first_desc_dp));
			if (first_seg != nullptr)
				global.segmented_writer.first = {
					first_seg->arena_id, first_seg->segment_id, first_seg->generation};
		}
		global.segmented_writer.row_count = payload->segment_row_count;
	}
}

std::unique_ptr<GlobalSinkState>
OutputSink::GetGlobalSinkState(ExecCtx &ctx)
{
	auto state = std::make_unique<OutputGlobalState>();

	/* Resolve descriptor-resident DSA references shared across workers + leader.
	 * Prefer translator-set member dps; fall back to the descriptor (workers
	 * reconstruct OutputSink with the same dps but the descriptor is the
	 * canonical publish point — see pipeline_descriptor.cpp:240-244).
	 *
	 * desc_ may legitimately be nullptr on the leader path (translator passes
	 * desc=nullptr in the 6-arg leader ctor; the descriptor is built later and
	 * never re-attached to the leader's OutputSink). When member dps are all
	 * valid the descriptor fallback is never consulted, so a null desc_ is
	 * fine. We only fault if a member dp is missing AND desc_ is also null. */
	const dsa_pointer schema_dp = DsaPointerIsValid(input_schema_dp_) ?
		input_schema_dp_ : (desc_ ? desc_->body.output.input_schema : InvalidDsaPointer);
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_) ?
		layout_dp_ : (desc_ ? desc_->body.output.layout : InvalidDsaPointer);
	const dsa_pointer sort_keys_dp = DsaPointerIsValid(final_sort_keys_dp_) ?
		final_sort_keys_dp_ : (desc_ ? desc_->body.output.sort_keys : InvalidDsaPointer);
	dsa_pointer payload_dp = (desc_ && DsaPointerIsValid(desc_->body.output.shared_payload)) ?
		desc_->body.output.shared_payload : shared_payload_dp_;

	if (!DsaPointerIsValid(schema_dp))
		elog(ERROR, "pg_yaap: output sink missing input_schema");
	if (!DsaPointerIsValid(layout_dp))
		elog(ERROR, "pg_yaap: output sink missing TupleDataLayout");

	state->input_schema = static_cast<const SchemaDescriptor *>(
		dsa_get_address(ctx.dsa, schema_dp));
	state->layout = ResolveLayout(ctx.dsa, layout_dp);
	state->n_sort_keys = n_final_sort_keys_ > 0 ? n_final_sort_keys_ :
		(desc_ ? desc_->body.output.n_sort_keys : 0);
	if (DsaPointerIsValid(sort_keys_dp) && state->n_sort_keys > 0)
		state->sort_keys = static_cast<const SortKeyDesc *>(dsa_get_address(ctx.dsa, sort_keys_dp));
	if (state->layout == nullptr)
		elog(ERROR, "pg_yaap: output sink layout resolve failed");

	/* Global TDC is pre-allocated + Init'd by Translator at descriptor-build
	 * time and either threaded directly through shared_payload_dp_ (leader
	 * ctor path) or republished via desc_->body.output.shared_payload (worker
	 * ctor path); both leader and workers only attach here. See translator.cpp
	 * around the OutputSink ctor for the alloc site and rationale (OUTPUT
	 * pipeline RUN tasks fan out across all workers, so no leader-first gate
	 * is available at attach time). */
	if (!DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: output sink shared_payload not published by translator");
	state->shared_payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	if (state->shared_payload == nullptr)
		elog(ERROR, "pg_yaap: output sink shared payload wrapper resolve failed");
	/* WITH TIES is also published with the shared payload: the sink state that
	 * finalizes the output can belong to a reconstructed (descriptor-built)
	 * instance that never saw the translator's setter. */
	state->limit_with_ties = limit_with_ties_ || state->shared_payload->limit_with_ties;
	state->max_emit_rows = max_emit_rows_ > 0 ? max_emit_rows_ :
		(desc_ ? desc_->body.output.max_emit_rows : 0);
	LWLockAcquire(&state->shared_payload->write_lock, LW_SHARED);
	PG_TRY();
	{
		state->global_tdc = ResolveTdc(ctx.dsa, state->shared_payload->tdc_dp);
		state->skip_emit_rows = state->shared_payload->skip_emit_rows > 0
			? state->shared_payload->skip_emit_rows : skip_emit_rows_;

		if (state->global_tdc == nullptr)
			elog(ERROR, "pg_yaap: output sink global TDC resolve failed");
		if (state->shared_payload->segment_backed && !state->segmented_writer_initialized)
		{
			if (ctx.control == nullptr || !DsaPointerIsValid(state->shared_payload->segment_arena_dp))
				elog(ERROR, "pg_yaap: output segmented writer missing shared arena");
			if (state->layout->row_width == 0 || state->global_tdc->row_width == 0 ||
				state->layout->row_width != state->global_tdc->row_width)
				ereport(ERROR, (errmsg("pg_yaap: output layout/TDC width mismatch (layout=%u columns=%u tdc=%u capacity=%u layout_dp=%llu)",
					state->layout->row_width, state->layout->column_count,
					state->global_tdc->row_width, state->global_tdc->row_capacity,
					(unsigned long long) layout_dp)));
			const uint32_t arena_id = state->shared_payload->segment_arena_dp == ctx.control->shared_segment_arena_root
				? 1u : 0u;
			const auto handle = buffer::YaapSegmentHandle{
				arena_id,
				state->shared_payload->segment_id,
				state->shared_payload->segment_generation};
			buffer::YaapSharedSegmentDesc *segment = buffer::YaapSharedSegmentResolve(
				ctx.dsa, state->shared_payload->segment_arena_dp, handle);
			if (segment == nullptr)
				elog(ERROR, "pg_yaap: output segmented writer tail resolve failed");
			auto first_handle = handle;
			if (DsaPointerIsValid(state->shared_payload->segment_first_desc_dp))
			{
				const auto *first_seg = static_cast<const buffer::YaapSharedSegmentDesc *>(
					dsa_get_address(ctx.dsa, state->shared_payload->segment_first_desc_dp));
				if (first_seg != nullptr)
					first_handle = buffer::YaapSegmentHandle{first_seg->arena_id, first_seg->segment_id, first_seg->generation};
			}
			buffer::YaapSegmentedTdcInit(&state->segmented_writer,
				state->shared_payload->segment_arena_dp, layout_dp,
				static_cast<uint32_t>(std::max(ctx.worker_index, 0)),
				state->layout->row_width, state->global_tdc->row_capacity,
				TupleDataCollectionDefaultHeapCapacity(state->layout, state->global_tdc->row_capacity),
				0, "output attach");
			state->segmented_writer.first = first_handle;
			state->segmented_writer.active = handle;
			state->segmented_writer.segment_count = 1;
			state->segmented_writer.row_count = state->shared_payload->segment_row_count;
			state->segmented_writer_initialized = true;
		}
	}
	PG_CATCH();
	{
		LWLockRelease(&state->shared_payload->write_lock);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&state->shared_payload->write_lock);
	state->shared_payload_dp = payload_dp;

	/* Leader-only artifacts: dest/tupdesc/slot are owned in the leader process
	 * and consumed by EmitGlobalTdcToDest after FINALIZE; workers leave these
	 * null and only stage rows into the shared TDC. */
	if (ctx.worker_index == LEADER_WORKER_INDEX && dest_ != nullptr)
	{
		state->dest = dest_;
		state->tupdesc = tupdesc_;
		state->slot = MakeSingleTupleTableSlot(tupdesc_, &TTSOpsVirtual);
	}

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
	auto &global = static_cast<OutputGlobalState &>(input.global_state);
	auto &local = static_cast<OutputLocalState &>(input.local_state);

	if (global.global_tdc == nullptr || global.layout == nullptr || global.shared_payload == nullptr)
		elog(ERROR, "pg_yaap: output sink not initialized");
	if (in.count == 0)
		return SinkResultType::NEED_MORE_INPUT;
	const uint64 row_cap_limit = (global.max_emit_rows > 0 && global.n_sort_keys == 0)
		? (global.skip_emit_rows <= UINT64_MAX - global.max_emit_rows
			? global.skip_emit_rows + global.max_emit_rows
			: UINT64_MAX)
		: 0;

	SinkResultType result = SinkResultType::NEED_MORE_INPUT;
	LWLockAcquire(&global.shared_payload->write_lock, LW_EXCLUSIVE);
	PG_TRY();
	{
		SyncOutputGlobalStateFromPayload(ctx, global);
		if (global.shared_payload->segment_backed)
		{
			if (!global.segmented_writer_initialized)
				elog(ERROR, "pg_yaap: output segmented writer not initialized");
			auto *buffer_state = ResolveBufferState(ctx);
			bool hit_limit = false;
			for (uint16_t row = 0; row < in.count; ++row)
			{
				if (PipelineCancelRequestedEvery(ctx, row))
				{
					hit_limit = true;
					break;
				}
				if (row_cap_limit > 0 && global.shared_payload->segment_row_count >= row_cap_limit)
				{
					hit_limit = true;
					break;
				}
				if (!TupleDataCollectionHasSpaceForAppend(global.global_tdc,
					TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row))) {
					buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &global.segmented_writer);
					SpillCompletedTdcSegments(ctx, global.shared_payload->segment_arena_dp,
						global.shared_payload->segment_first_desc_dp, "pg_yaap_output");
				}
				buffer::YaapSegmentedRowHandle handle;
				TupleDataCollection *store = nullptr;
				uint8_t *row_ptr = nullptr;
				if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, buffer_state,
					&global.segmented_writer,
					TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row),
					&handle, &store, &row_ptr))
					ereport(ERROR, (errmsg("pg_yaap: output segmented row append failed")));
				AppendChunkRowToTdc(global, store, row_ptr, in, row);
				global.global_tdc = store;
				++global.shared_payload->segment_row_count;
				++local.emitted_rows;
			}
			auto *tail = buffer::YaapSharedSegmentResolve(ctx.dsa,
				global.shared_payload->segment_arena_dp, global.segmented_writer.active);
			if (tail == nullptr)
				ereport(ERROR, (errmsg("pg_yaap: output segmented tail missing")));
			global.shared_payload->segment_desc_dp = tail->self_dp;
			global.shared_payload->segment_id = tail->segment_id;
			global.shared_payload->segment_generation = tail->generation;
			global.shared_payload->tdc_dp = tail->payload_dp;
			global.global_tdc = ResolveTdc(ctx.dsa, tail->payload_dp);
			result = (hit_limit || (row_cap_limit > 0 && global.shared_payload->segment_row_count >= row_cap_limit))
				? SinkResultType::FINISHED
				: SinkResultType::NEED_MORE_INPUT;
		}
		else
		{
			for (uint16_t row = 0; row < in.count; ++row)
			{
				if (row_cap_limit > 0 &&
					pg_atomic_read_u32(&global.global_tdc->row_count) >= row_cap_limit)
				{
					result = SinkResultType::FINISHED;
					break;
				}
				/* In-memory top-N pruning keeps the best rows of the final order.
				 * It cannot be used for WITH TIES: a row ranked below the current
				 * window may still be a peer of the window's last row, so every
				 * row has to survive until the final sort.  The window covers
				 * the OFFSET rows as well, because emission starts after
				 * skip_emit_rows. */
				if (global.max_emit_rows > 0 && global.n_sort_keys > 0 && !global.limit_with_ties)
				{
					const uint32_t row_count = pg_atomic_read_u32(&global.global_tdc->row_count);
					const uint64 keep_rows = global.skip_emit_rows <= UINT64_MAX - global.max_emit_rows
						? global.skip_emit_rows + global.max_emit_rows
						: UINT64_MAX;
					if (row_count >= keep_rows)
					{
						const uint32_t worst_idx = FindWorstTopNRowIndex(global);
						const uint8_t *worst_row = TupleDataCollectionGetRowConst(global.global_tdc, worst_idx);
						if (CompareChunkRowToStoredRow(global, in, row, worst_row) < 0)
						{
							shared_payload_dp_ = ReplaceWorstTopNRow(ctx, global, in, row, worst_idx);
							StoreSharedPayloadOnDescriptor(this, shared_payload_dp_);
							++local.emitted_rows;
						}
						continue;
					}
				}
				while (!TupleDataCollectionHasSpaceForAppend(global.global_tdc,
					TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row)))
				{
					shared_payload_dp_ = GrowOutputTdc(ctx,
						global,
						TupleDataCollectionRequiredHeapBytesForChunkRow(global.layout, in, row));
					StoreSharedPayloadOnDescriptor(this, shared_payload_dp_);
				}
				uint8_t *row_ptr = nullptr;
				const uint32_t row_idx = TupleDataCollectionAppendRow(global.global_tdc, &row_ptr);
				if (row_idx == TDC_INVALID_ROW_INDEX)
					elog(ERROR, "pg_yaap: output sink row capacity %u exceeded",
					     global.global_tdc->row_capacity);

				/* OutputSink layout has columns only (no aggregates); Scatter writes
				 * exactly layout->columns[0..N-1] from the input chunk slots, matching
				 * the column-decode metadata in the parallel SchemaDescriptor. */
				AppendChunkRowToTdc(global, global.global_tdc, row_ptr, in, row);
				++local.emitted_rows;
				if (row_cap_limit > 0 &&
					pg_atomic_read_u32(&global.global_tdc->row_count) >= row_cap_limit)
				{
					result = SinkResultType::FINISHED;
					break;
				}
			}
		}
	}
	PG_CATCH();
	{
		LWLockRelease(&global.shared_payload->write_lock);
		PG_RE_THROW();
	}
	PG_END_TRY();
	LWLockRelease(&global.shared_payload->write_lock);

	return result;
}

SinkCombineResultType
OutputSink::Combine(ExecCtx &ctx, OperatorSinkCombineInput &input)
{
	/* Single shared TDC: workers append directly under the TDC spinlock, so
	 * there is no per-thread local payload to merge. Combine is a no-op. */
	(void) ctx;
	(void) input;
	return SinkCombineResultType::FINISHED;
}

/* Both finalization and result delivery have exclusive ownership of their
 * input chain. Retire each page only after its consumer has copied the rows. */
template <typename Consume>
static void
ConsumeOutputSegments(ExecCtx &ctx, OutputSharedPayload &payload, Consume consume)
{
	auto *budget = ResolveBufferState(ctx);
	for (dsa_pointer dp = payload.segment_first_desc_dp; DsaPointerIsValid(dp);)
	{
		CHECK_FOR_INTERRUPTS();
		auto *segment = static_cast<buffer::YaapSharedSegmentDesc *>(dsa_get_address(ctx.dsa, dp));
		dp = segment->chain_next_dp;
		EnsureOutputSegmentResident(ctx, &payload, segment);
		const buffer::YaapSegmentHandle handle{segment->arena_id, segment->segment_id, segment->generation};
		buffer::YaapSharedSegmentReadLease lease;
		if (!buffer::YaapSharedSegmentAcquireRead(ctx.dsa, payload.segment_arena_dp, handle, &lease))
			ereport(ERROR, (errmsg("pg_yaap: output segment read lease failed")));
		const auto *store = static_cast<const TupleDataCollection *>(lease.data);
		PG_TRY();
		{
			consume(store);
		}
		PG_CATCH();
		{
			buffer::YaapSharedSegmentReleaseRead(ctx.dsa, payload.segment_arena_dp, &lease);
			PG_RE_THROW();
		}
		PG_END_TRY();
		buffer::YaapSharedSegmentReleaseRead(ctx.dsa, payload.segment_arena_dp, &lease);
		if (!buffer::YaapSharedSegmentRetire(ctx.dsa, budget, payload.segment_arena_dp, handle))
			ereport(ERROR, (errmsg("pg_yaap: output consumed segment retire failed")));
	}
}

static void
SortOutputSegments(ExecCtx &ctx, OutputGlobalState &global)
{
	auto &payload = *global.shared_payload;
	auto *budget = ResolveBufferState(ctx);
	const dsa_pointer arena_dp = payload.segment_arena_dp;

	/* Reclaim the unsorted pages before producing the new chain. PG tuplesort
	 * bounds the sort workspace and spills its private runs as needed. */
	SpillCompletedTdcSegments(ctx, arena_dp, payload.segment_first_desc_dp, "pg_yaap_output");
	TdcExternalSorter sorter(ctx, global.layout, global.layout, global.sort_keys,
		global.n_sort_keys, false);
	ConsumeOutputSegments(ctx, payload, [&](const TupleDataCollection *store) {
		const uint32_t count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
		for (uint32_t row = 0; row < count; ++row)
		{
			CHECK_FOR_INTERRUPTS();
			sorter.Put(store, TupleDataCollectionGetRowConst(store, row));
		}
	});

	const auto &input_writer = global.segmented_writer;
	buffer::YaapSegmentedTdc writer;
	buffer::YaapSegmentedTdcInit(&writer, arena_dp, input_writer.layout_dp,
		input_writer.owner_worker, input_writer.row_width, input_writer.row_capacity,
		input_writer.heap_capacity, input_writer.owner_tag, "sorted output");
	dsa_pointer first_dp = InvalidDsaPointer;
	TupleDataCollection *target = nullptr;
	sorter.Perform();
	/* Rows are now in final order, so this is where a LIMIT cuts: keep the
	 * OFFSET window plus the LIMIT window.  With WITH TIES every peer of the
	 * window's last row is kept too; the anchor row is snapshotted into a
	 * one-row collection because the source collection is recycled by the
	 * sorter. */
	uint64 window_rows = UINT64_MAX;
	if (global.max_emit_rows > 0)
		window_rows = global.skip_emit_rows <= UINT64_MAX - global.max_emit_rows
			? global.skip_emit_rows + global.max_emit_rows
			: UINT64_MAX;
	dsa_pointer tie_anchor_dp = InvalidDsaPointer;
	while (window_rows == UINT64_MAX || writer.row_count < window_rows ||
	       DsaPointerIsValid(tie_anchor_dp))
	{
		CHECK_FOR_INTERRUPTS();
		const auto *source = sorter.Next();
		if (source == nullptr)
			break;
		const uint8_t *row = TupleDataCollectionGetRowConst(source, 0);
		if (DsaPointerIsValid(tie_anchor_dp))
		{
			const auto *anchor = static_cast<const TupleDataCollection *>(
				dsa_get_address(ctx.dsa, tie_anchor_dp));
			if (!StoredOutputRowsArePeers(global.layout,
			                              global.sort_keys,
			                              global.n_sort_keys,
			                              anchor,
			                              TupleDataCollectionGetRowConst(anchor, 0),
			                              source,
			                              row))
				break;
		}
		else if (global.limit_with_ties && writer.row_count + 1 == window_rows)
		{
			const uint32_t heap_capacity = TupleDataCollectionRequiredHeapBytesForRow(
				global.layout, source, row);
			tie_anchor_dp = TupleDataCollectionAllocate(ctx.dsa,
				1,
				global.layout->row_width,
				heap_capacity);
			if (!DsaPointerIsValid(tie_anchor_dp))
				elog(ERROR, "pg_yaap: output WITH TIES anchor allocation failed");
			auto *anchor = static_cast<TupleDataCollection *>(
				dsa_get_address(ctx.dsa, tie_anchor_dp));
			TupleDataCollectionInit(anchor,
				1,
				global.layout->row_width,
				input_writer.layout_dp,
				heap_capacity);
			uint8_t *anchor_row = nullptr;
			if (TupleDataCollectionAppendRow(anchor, &anchor_row) == TDC_INVALID_ROW_INDEX)
				elog(ERROR, "pg_yaap: output WITH TIES anchor append failed");
			CopyTdcRow(global.layout, source, row, anchor, anchor_row);
		}
		const uint32_t heap_bytes = TupleDataCollectionRequiredHeapBytesForRow(global.layout, source, row);
		if (target != nullptr && !TupleDataCollectionHasSpaceForAppend(target, heap_bytes))
		{
			buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
			SpillCompletedTdcSegments(ctx, arena_dp, first_dp, "pg_yaap_sorted_output");
		}
		buffer::YaapSegmentedRowHandle handle;
		uint8_t *dst = nullptr;
		if (!buffer::YaapSegmentedTdcAppendWithHeap(ctx.dsa, budget, &writer, heap_bytes, &handle, &target, &dst))
			ereport(ERROR, (errmsg("pg_yaap: sorted output row append failed")));
		CopyTdcRow(global.layout, source, row, target, dst);
		if (!DsaPointerIsValid(first_dp))
			first_dp = buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, writer.first)->self_dp;
	}
	if (DsaPointerIsValid(tie_anchor_dp))
		dsa_free(ctx.dsa, tie_anchor_dp);
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: sorted output window_rows=%llu kept=%llu first_valid=%d layout_cols=%u row_width=%u",
			 (unsigned long long) window_rows, (unsigned long long) writer.row_count,
			 DsaPointerIsValid(first_dp) ? 1 : 0,
			 (unsigned) global.layout->column_count, global.layout->row_width);
	buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &writer);
	payload.segment_first_desc_dp = first_dp;
	payload.segment_row_count = writer.row_count;
	const auto *tail = writer.active.IsValid()
		? buffer::YaapSharedSegmentResolve(ctx.dsa, arena_dp, writer.active) : nullptr;
	payload.segment_desc_dp = tail != nullptr ? tail->self_dp : InvalidDsaPointer;
	payload.segment_id = writer.active.segment_id;
	payload.segment_generation = writer.active.generation;
	payload.tdc_dp = tail != nullptr ? tail->payload_dp : InvalidDsaPointer;
	global.global_tdc = target;
}

SinkFinalizeType
OutputSink::Finalize(ExecCtx &ctx, GlobalSinkState &gstate)
{
	auto &global = static_cast<OutputGlobalState &>(gstate);

	auto &payload = *global.shared_payload;
	if (pg_yaap_trace_hooks)
		elog(LOG, "pg_yaap: output finalize max_emit=%llu skip=%llu with_ties=%d sort_keys=%u segment=%d",
			 (unsigned long long) global.max_emit_rows, (unsigned long long) global.skip_emit_rows,
			 global.limit_with_ties ? 1 : 0, (unsigned) global.n_sort_keys, payload.segment_backed ? 1 : 0);
	if (global.n_sort_keys != 0 && global.sort_keys == nullptr)
		elog(ERROR, "pg_yaap: output finalization missing sort keys");
	SyncOutputGlobalStateFromPayload(ctx, global);

	if (payload.segment_backed)
	{
		buffer::YaapSegmentedTdcSealPublish(ctx.dsa, &global.segmented_writer);
		if (global.n_sort_keys != 0)
			SortOutputSegments(ctx, global);
		SpillCompletedTdcSegments(ctx, payload.segment_arena_dp,
			payload.segment_first_desc_dp, "pg_yaap_output");
	}
	else
	{
		if (global.n_sort_keys != 0)
		{
			const uint32_t count = pg_atomic_read_u32(&global.global_tdc->row_count);
			const dsa_pointer order_dp = YaapDsaAllocateZero(ctx.dsa,
				sizeof(OrderSortIndices) + static_cast<Size>(count) * sizeof(uint32_t));
			auto *order = static_cast<OrderSortIndices *>(dsa_get_address(ctx.dsa, order_dp));
			order->count = count;
			for (uint32_t i = 0; i < count; ++i)
				order->indices[i] = i;
			std::sort(order->indices, order->indices + count, [&](uint32_t lhs, uint32_t rhs) {
				return CompareStoredOutputRows(global,
					TupleDataCollectionGetRowConst(global.global_tdc, lhs),
					TupleDataCollectionGetRowConst(global.global_tdc, rhs)) < 0;
			});
			payload.sort_indices_dp = order_dp;
		}
		global.global_tdc->finalized = true;
	}
	payload.finalized = true;
	global.finalized = true;

	return SinkFinalizeType::READY;
}

void
OutputSink::EmitGlobalTdcToDest(ExecCtx &ctx)
{
	if (dest_ == nullptr)
		return;  /* Worker-side reconstruct never has a dest; leader-only path. */

	const dsa_pointer schema_dp = DsaPointerIsValid(input_schema_dp_) ?
		input_schema_dp_ : (desc_ ? desc_->body.output.input_schema : InvalidDsaPointer);
	const dsa_pointer layout_dp = DsaPointerIsValid(layout_dp_) ?
		layout_dp_ : (desc_ ? desc_->body.output.layout : InvalidDsaPointer);
	const dsa_pointer payload_dp = (desc_ && DsaPointerIsValid(desc_->body.output.shared_payload)) ?
		desc_->body.output.shared_payload : shared_payload_dp_;

	if (!DsaPointerIsValid(schema_dp) || !DsaPointerIsValid(layout_dp) ||
	    !DsaPointerIsValid(payload_dp))
		elog(ERROR, "pg_yaap: EmitGlobalTdcToDest missing DSA references");

	const auto *schema = static_cast<const SchemaDescriptor *>(
		dsa_get_address(ctx.dsa, schema_dp));
	const auto *layout = ResolveLayout(ctx.dsa, layout_dp);
	auto *shared_payload = static_cast<OutputSharedPayload *>(
		dsa_get_address(ctx.dsa, payload_dp));
	auto *tdc = shared_payload != nullptr
		? ResolveTdc(ctx.dsa, shared_payload->tdc_dp) : nullptr;
	if (schema == nullptr || layout == nullptr || shared_payload == nullptr ||
		(!shared_payload->segment_backed && tdc == nullptr))
		elog(ERROR, "pg_yaap: EmitGlobalTdcToDest resolve failed");
	if (!shared_payload->finalized || (!shared_payload->segment_backed && !tdc->finalized))
		elog(ERROR, "pg_yaap: EmitGlobalTdcToDest invoked before TDC finalized");
	const bool limit_with_ties = limit_with_ties_ || shared_payload->limit_with_ties;

	const uint16_t natts = schema->n_columns;
	if (tupdesc_ == nullptr)
		elog(ERROR, "pg_yaap: output tupdesc is null");
	const uint16_t emit_natts = std::min<uint16_t>(natts, static_cast<uint16_t>(tupdesc_->natts));
	std::vector<yaap::adapter::postgres::PgColumnCodecSpec> out_specs(emit_natts);
	for (uint16_t c = 0; c < emit_natts; ++c)
		out_specs[c] = ResolveOutputCodecSpec(schema->columns[c], TupleDescAttr(tupdesc_, c));

	TupleTableSlot *slot = MakeSingleTupleTableSlot(tupdesc_, &TTSOpsVirtual);

	/* DestReceiver lifecycle: ExecutorRun normally calls rStartup before the
	 * first row and rShutdown after the last. We bypass standard_ExecutorRun,
	 * so we MUST drive it here, otherwise printtup never sends RowDescription
	 * ('T') and libpq drops every data row. */
	dest_->rStartup(dest_, operation_, tupdesc_);
	if (shared_payload->segment_backed)
	{
        uint64 seen = 0;
        uint64 emitted = 0;
        bool receiver_done = false;
        MemoryContext row_context = AllocSetContextCreate(ctx.mcxt,
            "YAAP output row", ALLOCSET_SMALL_SIZES);
		auto emit_row = [&](const TupleDataCollection *store, const uint8_t *row) {
            /* WITH TIES rows were already selected when the sorted output was
			 * cut: after the OFFSET everything that remains is emitted. */
			if (receiver_done ||
			    (!limit_with_ties && max_emit_rows_ > 0 && emitted >= max_emit_rows_)) return;
            if (seen < skip_emit_rows_) { ++seen; return; }
            ++seen;
            MemoryContext old = MemoryContextSwitchTo(row_context);
            ExecClearTuple(slot);
            for (uint16_t c = 0; c < emit_natts; ++c) {
                const ColumnSchema &col = schema->columns[c];
				slot->tts_isnull[c] = TupleDataLayoutColumnIsNull(layout, row, c);
				slot->tts_values[c] = slot->tts_isnull[c]
					? (Datum) 0 : EncodeColumnFromRow(col, out_specs[c], layout, store, row);
            }
            ExecStoreVirtualTuple(slot);
            /* printtup builds myinfo on its first receiveSlot call and keeps
             * it until rShutdown. Do not let that receiver cache allocations
             * in the per-row context that is reset immediately after this
             * callback. The slot Datums remain valid in row_context while
             * the receiver runs under the stable query context. */
            MemoryContextSwitchTo(old);
            receiver_done = !dest_->receiveSlot(slot, dest_);
            ++emitted;
            MemoryContextSwitchTo(row_context);
            ExecClearTuple(slot);
            MemoryContextSwitchTo(old);
            MemoryContextReset(row_context);
        };
        ConsumeOutputSegments(ctx, *shared_payload, [&](const TupleDataCollection *store) {
            const uint32_t count = pg_atomic_read_u32(const_cast<pg_atomic_uint32 *>(&store->row_count));
            for (uint32_t r = 0; r < count && !receiver_done &&
                 (limit_with_ties || max_emit_rows_ == 0 || emitted < max_emit_rows_); ++r) {
                CHECK_FOR_INTERRUPTS();
                emit_row(store, TupleDataCollectionGetRowConst(store, r));
            }
        });
        MemoryContextDelete(row_context);
        dest_->rShutdown(dest_);
        ExecDropSingleTupleTableSlot(slot);
        dsa_free(ctx.dsa, payload_dp);
        shared_payload_dp_ = InvalidDsaPointer;
        for (OpDescriptor *desc : desc_list_)
            if (desc != nullptr) desc->body.output.shared_payload = InvalidDsaPointer;
        if (desc_ != nullptr) desc_->body.output.shared_payload = InvalidDsaPointer;
        return;
	}

	const uint32_t row_count = pg_atomic_read_u32(&tdc->row_count);
	const auto *order = DsaPointerIsValid(shared_payload->sort_indices_dp)
		? static_cast<const OrderSortIndices *>(dsa_get_address(ctx.dsa, shared_payload->sort_indices_dp))
		: nullptr;
	if (order != nullptr && order->count != row_count)
		elog(ERROR, "pg_yaap: output sort index does not match row count");
	const uint32_t start_idx =
		(skip_emit_rows_ < row_count) ? static_cast<uint32_t>(skip_emit_rows_) : row_count;
	const uint32_t remaining_rows = row_count - start_idx;
	uint32_t emit_count =
		(max_emit_rows_ > 0 && max_emit_rows_ < remaining_rows)
			? static_cast<uint32_t>(max_emit_rows_)
			: remaining_rows;
	/* `FETCH FIRST n ROWS WITH TIES`: extend the window with every row that
	 * follows and compares equal to its last row on all sort keys. */
	if (limit_with_ties && order != nullptr && emit_count > 0 && emit_count < remaining_rows &&
	    n_final_sort_keys_ > 0 && DsaPointerIsValid(final_sort_keys_dp_))
	{
		const auto *sort_keys = static_cast<const SortKeyDesc *>(
			dsa_get_address(ctx.dsa, final_sort_keys_dp_));
		while (emit_count < remaining_rows &&
		       StoredOutputRowsArePeers(layout,
		                                sort_keys,
		                                n_final_sort_keys_,
		                                tdc,
		                                TupleDataCollectionGetRowConst(tdc, order->indices[start_idx + emit_count]),
		                                tdc,
		                                TupleDataCollectionGetRowConst(tdc, order->indices[start_idx + emit_count - 1])))
			++emit_count;
	}
	MemoryContext row_context = AllocSetContextCreate(ctx.mcxt,
		"YAAP flat output row", ALLOCSET_SMALL_SIZES);
	for (uint32_t i = 0; i < emit_count; ++i)
	{
		CHECK_FOR_INTERRUPTS();
		const uint32_t row_idx = order != nullptr ? order->indices[start_idx + i] : (start_idx + i);
		const uint8_t *row_ptr = TupleDataCollectionGetRowConst(tdc, row_idx);

		MemoryContext old = MemoryContextSwitchTo(row_context);
		ExecClearTuple(slot);
		for (uint16_t c = 0; c < emit_natts; ++c)
		{
			const ColumnSchema &col = schema->columns[c];
			slot->tts_isnull[c] = TupleDataLayoutColumnIsNull(layout, row_ptr, c);
			slot->tts_values[c] = slot->tts_isnull[c]
				? (Datum) 0 : EncodeColumnFromRow(col, out_specs[c], layout, tdc, row_ptr);
		}
		ExecStoreVirtualTuple(slot);
		MemoryContextSwitchTo(old);
		const bool keep_going = dest_->receiveSlot(slot, dest_);
		MemoryContextSwitchTo(row_context);
		ExecClearTuple(slot);
		MemoryContextSwitchTo(old);
		MemoryContextReset(row_context);
		if (!keep_going)
			break;
	}
	MemoryContextDelete(row_context);

	dest_->rShutdown(dest_);

	ExecDropSingleTupleTableSlot(slot);

	/* The leader is the sole reader of the final output TDC.  Once the
	 * receiver has been shut down, no worker can reference this payload: the
	 * OUTPUT pipeline has already completed its FINALIZE barrier.  Reclaim it
	 * now instead of retaining the entire result until DSM teardown. */
	if (DsaPointerIsValid(payload_dp))
	{
		if (DsaPointerIsValid(shared_payload->sort_indices_dp))
			dsa_free(ctx.dsa, shared_payload->sort_indices_dp);
		if (DsaPointerIsValid(shared_payload->tdc_dp))
			dsa_free(ctx.dsa, shared_payload->tdc_dp);
		dsa_free(ctx.dsa, payload_dp);
		shared_payload_dp_ = InvalidDsaPointer;
		for (OpDescriptor *desc : desc_list_)
			if (desc != nullptr)
				desc->body.output.shared_payload = InvalidDsaPointer;
		if (desc_ != nullptr)
			desc_->body.output.shared_payload = InvalidDsaPointer;
	}
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
