#include "operators/sink/output_codec.hpp"

#include <cstring>
#include <type_traits>

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

#include "row_store/tuple_data_ops.hpp"
#include "vector/pg_data_chunk.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"

namespace pg_yaap::pipeline {

namespace {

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

}  // namespace

bool
ResolveOutputRowValueLocation(const TupleDataLayout *layout,
                              uint16_t chunk_slot,
                              TdcColumnKind expected_kind,
                              const TdcColumnDesc *&column,
                              const TdcAggregateDesc *&aggregate) noexcept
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
			aggregate = &layout->aggregates()[agg_idx];
			return true;
		}
	}
	return false;
}

yaap::postgres::PgColumnCodecSpec
ResolveOutputCodecSpec(const ColumnSchema &col, Form_pg_attribute attr)
{
	using yaap::core::PhysicalType;
	using yaap::postgres::ClassifyPgTypeOidCodec;
	using yaap::postgres::PgCodecKind;
	using yaap::postgres::PgColumnCodecSpec;

	PgColumnCodecSpec spec = col.codec;
	if (attr == nullptr)
		return spec;

	const Oid out_oid = attr->atttypid;
	const int32 out_typmod = attr->atttypmod;
	if (spec.kind != PgCodecKind::kNone &&
	    spec.host_type_tag == static_cast<uint32_t>(out_oid) &&
	    spec.host_type_mod == out_typmod)
		return spec;

	spec.host_type_tag = static_cast<uint32_t>(out_oid);
	spec.host_type_mod = out_typmod;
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
			spec.host_type_tag = static_cast<uint32_t>(base_oid);
			spec.host_type_mod = base_mod;
			spec.kind = ClassifyPgTypeOidCodec(
				static_cast<uint32_t>(base_oid), phys, spec.fixed_len, spec.byval_len);
		}
	}
	return spec;
}

Datum
EncodeOutputColumnFromRow(const ColumnSchema &col,
                          const yaap::postgres::PgColumnCodecSpec &spec,
                          const TupleDataLayout *layout,
                          const TupleDataCollection *tdc,
                          const uint8_t *row_ptr)
{
	using yaap::core::PhysicalType;
	using yaap::postgres::PgEdgeCodec;

	const TdcColumnDesc *layout_col = nullptr;
	const TdcAggregateDesc *layout_agg = nullptr;
	const TdcColumnKind expected_kind = PhysicalTypeToTdcKind(col.storage_phys);
	if (!ResolveOutputRowValueLocation(layout, col.chunk_slot, expected_kind, layout_col, layout_agg))
		YAAP_ERROR("pg_yaap: output chunk slot %u not present in row layout",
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
				YAAP_ERROR("pg_yaap: float32 output slot %u missing row column",
				     static_cast<unsigned>(col.chunk_slot));
			std::memcpy(&value, row_ptr + offset, sizeof(value));
			return PgEdgeCodec::EncodeFloat32SlotDatum(spec, value);
		}
		case PhysicalType::FLOAT64:
		{
			double value = 0.0;
			if (layout_col == nullptr)
				YAAP_ERROR("pg_yaap: float64 output slot %u missing row column",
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
	YAAP_ERROR("pg_yaap: unknown storage_phys %u", static_cast<unsigned>(col.storage_phys));
	return (Datum) 0;
}

Datum
EncodeOutputColumnFromChunk(const ColumnSchema &col,
                            const yaap::postgres::PgColumnCodecSpec &spec,
                            int16_t scale,
                            const PipelineChunk &chunk,
                            uint16_t row_idx)
{
	using yaap::core::PhysicalType;
	using yaap::postgres::PgEdgeCodec;

	const uint16_t s = col.chunk_slot;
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
	YAAP_ERROR("pg_yaap: unknown storage_phys %u", static_cast<unsigned>(col.storage_phys));
	return (Datum) 0;
}

}  // namespace pg_yaap::pipeline
