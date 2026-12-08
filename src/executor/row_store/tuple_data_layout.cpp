/*
 * row_store/tuple_data_layout.cpp
 *
 * TupleDataLayout offset/alignment helpers (columns, optional validity
 * bitmap, and aggregate states).
 */

#include "row_store/tuple_data_layout.hpp"
#include "vector/pg_data_chunk.hpp"

#include <algorithm>

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
}

namespace pg_yaap {
namespace pipeline {

uint16_t
TupleDataLayoutColumnWidth(TdcColumnKind kind)
{
	switch (kind)
	{
	case TdcColumnKind::UINT8:      return 1;
	case TdcColumnKind::INT16:      return 2;
	case TdcColumnKind::INT32:      return 4;
	case TdcColumnKind::UINT32:     return 4;
	case TdcColumnKind::INT64:      return 8;
	case TdcColumnKind::INT128:     return sizeof(NumericWideInt);
	case TdcColumnKind::FLOAT32:    return 4;
	case TdcColumnKind::FLOAT64:    return 8;
	case TdcColumnKind::STRING_REF: return sizeof(VecStringRef);
	}
	elog(ERROR, "pg_yaap: TupleDataLayoutColumnWidth: unknown TdcColumnKind %u",
		 static_cast<unsigned>(kind));
	return 0;
}

uint16_t
TupleDataLayoutAggregateWidth(TdcAggKind kind)
{
	switch (kind)
	{
		case TdcAggKind::SUM_INT64:    return 16;
		case TdcAggKind::COUNT_STAR:   return 8;
		case TdcAggKind::COUNT_NONNULL:return 8;
		case TdcAggKind::COUNT_DISTINCT_NONNULL:return 8;
		case TdcAggKind::SUM_NUMERIC:  return static_cast<uint16_t>(yaap::core::agg_kernels::DecimalSumStateOps::kStateSize);
		case TdcAggKind::AVG_NUMERIC:  return static_cast<uint16_t>(yaap::core::agg_kernels::DecimalSumStateOps::kStateSize);
		case TdcAggKind::MIN_INT64:    return 16;
		case TdcAggKind::MIN_NUMERIC:  return 8;
		case TdcAggKind::MAX_INT64:    return 16;
		case TdcAggKind::MAX_NUMERIC:  return 8;
		case TdcAggKind::MIN_INT128:   return 24;
		case TdcAggKind::MAX_INT128:   return 24;
		case TdcAggKind::MIN_STRING:   return sizeof(VecStringRef);
		case TdcAggKind::MAX_STRING:   return sizeof(VecStringRef);
		case TdcAggKind::STDDEV_SAMP:  return 24;
		case TdcAggKind::GENERIC_CALLBACK: return 0;
		case TdcAggKind::STDDEV_POP:   return 24;
		case TdcAggKind::VAR_SAMP:     return 24;
		case TdcAggKind::VAR_POP:      return 24;
		case TdcAggKind::LIST_AGG:     return sizeof(AggListState);
	}
	elog(ERROR, "pg_yaap: TupleDataLayoutAggregateWidth: unknown TdcAggKind %u",
		 static_cast<unsigned>(kind));
	return 0;
}

void
TupleDataLayoutInit(TupleDataLayout *layout)
{
	Assert(layout != nullptr);
	layout->column_count           = 0;
	layout->aggregate_count        = 0;
	layout->row_width              = 0;
	layout->validity_width         = 0;
	layout->agg_order_key_count    = 0;
	layout->agg_distinct_col_count = 0;
	for (uint16_t i = 0; i < TUPLE_DATA_MAX_COLUMNS; ++i)
	{
		layout->columns[i]    = TdcColumnDesc{};
		layout->aggregates[i] = TdcAggregateDesc{};
	}
	for (uint16_t i = 0; i < TUPLE_DATA_MAX_AGG_ORDER_KEYS; ++i)
		layout->agg_order_keys[i] = TdcAggOrderKeyDesc{};
	for (uint16_t i = 0; i < TUPLE_DATA_MAX_AGG_DISTINCT_COLS; ++i)
		layout->agg_distinct_cols[i] = TdcAggDistinctColDesc{};
}

uint16_t
TupleDataLayoutAppendColumn(TupleDataLayout *layout,
							TdcColumnKind kind,
							uint16_t src_col_idx,
							Oid pg_type_oid,
							int16_t numeric_scale,
							uint8_t flags)
{
	Assert(layout != nullptr);
	if (layout->column_count >= TUPLE_DATA_MAX_COLUMNS)
		elog(ERROR, "pg_yaap: TupleDataLayout column overflow (max %u)",
			 static_cast<unsigned>(TUPLE_DATA_MAX_COLUMNS));

	const uint16_t idx    = layout->column_count;
	const uint16_t width  = TupleDataLayoutColumnWidth(kind);
	TdcColumnDesc &col    = layout->columns[idx];
	col.kind          = kind;
	col.flags         = flags;
	col.offset        = layout->row_width;
	col.width         = width;
	col.src_col_idx   = src_col_idx;
	col.numeric_scale = numeric_scale;
	col.pg_type_oid   = pg_type_oid;

	const uint16_t advance = static_cast<uint16_t>((width + 7u) & ~7u);
	layout->row_width   = static_cast<uint16_t>(layout->row_width + advance);
	layout->column_count = static_cast<uint16_t>(idx + 1);
	return idx;
}

uint16_t
TupleDataLayoutAppendAggregate(TupleDataLayout *layout,
							   TdcAggKind kind,
							   uint16_t src_col_idx,
							   Oid pg_agg_oid,
							   int16_t numeric_scale,
							   yaap::core::PhysicalType input_phys,
							   yaap::core::PhysicalType output_phys,
							   uint16_t custom_state_width,
							   uint16_t custom_state_align,
							   uint64_t agg_hash,
							   Oid collation_oid)
{
	Assert(layout != nullptr);
	if (layout->aggregate_count >= TUPLE_DATA_MAX_COLUMNS)
		elog(ERROR, "pg_yaap: TupleDataLayout aggregate overflow (max %u)",
			 static_cast<unsigned>(TUPLE_DATA_MAX_COLUMNS));

	const uint16_t idx     = layout->aggregate_count;
	const uint16_t width   = (kind == TdcAggKind::GENERIC_CALLBACK)
		? custom_state_width
		: TupleDataLayoutAggregateWidth(kind);
	if (width == 0)
		elog(ERROR, "pg_yaap: TupleDataLayoutAppendAggregate zero width for kind %u",
			 static_cast<unsigned>(kind));
	const uint16_t align   = std::max<uint16_t>(8u, custom_state_align);
	if (align > 8u)
	{
		const uint16_t rem = static_cast<uint16_t>(layout->row_width % align);
		if (rem != 0)
			layout->row_width = static_cast<uint16_t>(layout->row_width + (align - rem));
	}
	const uint16_t advance = static_cast<uint16_t>((width + 7u) & ~7u);
	TdcAggregateDesc &agg      = layout->aggregates[idx];
	agg                        = TdcAggregateDesc{};
	agg.kind                   = kind;
	agg.offset                 = layout->row_width;
	agg.width                  = width;
	agg.state_align            = align;
	agg.src_col_idx            = src_col_idx;
	agg.src_col2_idx           = UINT16_MAX;
	agg.filter_col_idx         = UINT16_MAX;
	agg.direct_col_idx         = UINT16_MAX;
	agg.numeric_scale          = numeric_scale;
	agg.input_numeric_scale    = numeric_scale;
	agg.input_phys             = yaap::core::CanonicalBankType(input_phys);
	agg.input2_phys            = yaap::core::PhysicalType::INT64;
	agg.output_phys            = yaap::core::CanonicalBankType(output_phys);
	agg.list_subkind           = TdcListAggSubkind::NONE;
	agg.input_flags            = 0;
	agg.input2_flags           = 0;
	agg.agg_flags              = 0;
	agg.order_key_offset       = 0;
	agg.order_key_count        = 0;
	agg.distinct_col_offset    = 0;
	agg.distinct_col_count     = 0;
	agg.pg_agg_oid             = pg_agg_oid;
	agg.collation_oid          = collation_oid;
	agg.elem_type_oid          = InvalidOid;
	agg.elem_typmod            = -1;
	agg.agg_hash               = agg_hash;
	agg.const_direct_f64       = 0.0;

	layout->row_width       = static_cast<uint16_t>(layout->row_width + advance);
	layout->aggregate_count = static_cast<uint16_t>(idx + 1);
	return idx;
}

void
TupleDataLayoutSeal(TupleDataLayout *layout)
{
	Assert(layout != nullptr);
	const uint16_t rem = static_cast<uint16_t>(layout->row_width % 8);
	if (rem != 0)
		layout->row_width = static_cast<uint16_t>(layout->row_width + (8 - rem));
}

void
TupleDataLayoutEnableValidity(TupleDataLayout *layout)
{
	Assert(layout != nullptr);
	if (layout->column_count == 0 || layout->validity_width != 0)
		return;
	TupleDataLayoutSeal(layout);
	layout->validity_width = static_cast<uint16_t>((layout->column_count + 7u) / 8u);
	layout->row_width = static_cast<uint16_t>(layout->row_width +
		TupleDataLayoutValidityStorageWidth(layout));
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
