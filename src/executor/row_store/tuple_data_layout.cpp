/*
 * row_store/tuple_data_layout.cpp
 *
 * Host-neutral dynamic TupleDataLayoutSpec builder and contiguous
 * variable-length TupleDataLayout serialization helpers.
 */

#include "row_store/tuple_data_layout.hpp"

#include <algorithm>
#include <cstring>
#include <string>

namespace pg_yaap {
namespace pipeline {

namespace {

constexpr uint32_t
AlignUp8U32(uint32_t v) noexcept
{
	return (v + 7u) & ~7u;
}

inline void
RequireLayoutSpec(const TupleDataLayoutSpec *spec, const char *fn)
{
	if (spec == nullptr) [[unlikely]]
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			std::string("pg_yaap: ") + fn + ": null TupleDataLayoutSpec");
}

void
ComputeSectionOffsets(const TupleDataLayoutSpec &spec,
                      uint32_t &out_aggs_off,
                      uint32_t &out_order_off,
                      uint32_t &out_distinct_off,
                      uint32_t &out_total_bytes) noexcept
{
	const uint32_t cols_off = static_cast<uint32_t>(offsetof(TupleDataLayout, columns));
	const uint32_t cols_bytes =
		static_cast<uint32_t>(spec.columns.size() * sizeof(TdcColumnDesc));
	out_aggs_off = AlignUp8U32(cols_off + cols_bytes);

	const uint32_t aggs_bytes =
		static_cast<uint32_t>(spec.aggregates.size() * sizeof(TdcAggregateDesc));
	out_order_off = AlignUp8U32(out_aggs_off + aggs_bytes);

	const uint32_t order_bytes =
		static_cast<uint32_t>(spec.agg_order_keys.size() * sizeof(TdcAggOrderKeyDesc));
	out_distinct_off = AlignUp8U32(out_order_off + order_bytes);

	const uint32_t distinct_bytes =
		static_cast<uint32_t>(spec.agg_distinct_cols.size() * sizeof(TdcAggDistinctColDesc));
	out_total_bytes = AlignUp8U32(out_distinct_off + distinct_bytes);
}

}  // namespace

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
		case TdcColumnKind::INT128:     return sizeof(yaap::core::NumericWideInt);
		case TdcColumnKind::FLOAT32:    return 4;
		case TdcColumnKind::FLOAT64:    return 8;
		case TdcColumnKind::STRING_REF: return sizeof(yaap::core::YaapStringView);
	}
	throw yaap::core::CoreEvalError(
		yaap::core::CoreErrorCode::INTERNAL,
		"pg_yaap: TupleDataLayoutColumnWidth: unknown TdcColumnKind " +
			std::to_string(static_cast<unsigned>(kind)));
}

uint16_t
TupleDataLayoutAggregateWidth(TdcAggKind kind)
{
	switch (kind)
	{
		case TdcAggKind::SUM_INT64:               return 16;
		case TdcAggKind::COUNT_STAR:              return 8;
		case TdcAggKind::COUNT_NONNULL:           return 8;
		case TdcAggKind::COUNT_DISTINCT_NONNULL:  return 8;
		case TdcAggKind::SUM_NUMERIC:             return static_cast<uint16_t>(yaap::core::agg_kernels::DecimalSumStateOps::kStateSize);
		case TdcAggKind::AVG_NUMERIC:             return static_cast<uint16_t>(yaap::core::agg_kernels::DecimalSumStateOps::kStateSize);
		case TdcAggKind::MIN_INT64:               return 16;
		case TdcAggKind::MIN_NUMERIC:             return 8;
		case TdcAggKind::MAX_INT64:               return 16;
		case TdcAggKind::MAX_NUMERIC:             return 8;
		case TdcAggKind::MIN_INT128:              return 24;
		case TdcAggKind::MAX_INT128:              return 24;
		case TdcAggKind::MIN_STRING:              return sizeof(yaap::core::YaapStringView);
		case TdcAggKind::MAX_STRING:              return sizeof(yaap::core::YaapStringView);
		case TdcAggKind::STDDEV_SAMP:             return static_cast<uint16_t>(yaap::core::agg_kernels::WelfordStddevStateOps::kStateSize);
		case TdcAggKind::GENERIC_CALLBACK:        return 0;
		case TdcAggKind::STDDEV_POP:              return static_cast<uint16_t>(yaap::core::agg_kernels::WelfordStddevStateOps::kStateSize);
		case TdcAggKind::VAR_SAMP:                return static_cast<uint16_t>(yaap::core::agg_kernels::WelfordStddevStateOps::kStateSize);
		case TdcAggKind::VAR_POP:                 return static_cast<uint16_t>(yaap::core::agg_kernels::WelfordStddevStateOps::kStateSize);
		case TdcAggKind::LIST_AGG:                return sizeof(AggListState);
	}
	throw yaap::core::CoreEvalError(
		yaap::core::CoreErrorCode::INTERNAL,
		"pg_yaap: TupleDataLayoutAggregateWidth: unknown TdcAggKind " +
			std::to_string(static_cast<unsigned>(kind)));
}

void
TupleDataLayoutInit(TupleDataLayoutSpec *spec)
{
	RequireLayoutSpec(spec, "TupleDataLayoutInit");
	spec->row_width = 0;
	spec->validity_width = 0;
	spec->columns.clear();
	spec->aggregates.clear();
	spec->agg_order_keys.clear();
	spec->agg_distinct_cols.clear();
}

uint16_t
TupleDataLayoutAppendColumn(TupleDataLayoutSpec *spec,
                            TdcColumnKind kind,
                            uint16_t src_col_idx,
                            int16_t numeric_scale,
                            uint8_t flags)
{
	RequireLayoutSpec(spec, "TupleDataLayoutAppendColumn");
	if (spec->columns.size() >= UINT16_MAX)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: TupleDataLayout column count overflow");

	const uint16_t idx = static_cast<uint16_t>(spec->columns.size());
	const uint16_t width = TupleDataLayoutColumnWidth(kind);
	TdcColumnDesc col{};
	col.kind          = kind;
	col.flags         = flags;
	col.width         = width;
	col.src_col_idx   = src_col_idx;
	col.numeric_scale = numeric_scale;
	col.offset        = spec->row_width;
	spec->columns.push_back(col);

	const uint32_t advance = AlignUp8U32(width);
	spec->row_width += advance;
	return idx;
}

uint16_t
TupleDataLayoutAppendAggregate(TupleDataLayoutSpec *spec,
                               TdcAggKind kind,
                               uint16_t src_col_idx,
                               int16_t numeric_scale,
                               yaap::core::PhysicalType input_phys,
                               yaap::core::PhysicalType output_phys,
                               uint16_t custom_state_width,
                               uint16_t custom_state_align,
                               uint64_t agg_hash,
                               uint32_t collation_oid)
{
	RequireLayoutSpec(spec, "TupleDataLayoutAppendAggregate");
	if (spec->aggregates.size() >= UINT16_MAX)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: TupleDataLayout aggregate count overflow");

	const uint16_t idx = static_cast<uint16_t>(spec->aggregates.size());
	const uint16_t width = (kind == TdcAggKind::GENERIC_CALLBACK)
		? custom_state_width
		: TupleDataLayoutAggregateWidth(kind);
	if (width == 0)
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: TupleDataLayoutAppendAggregate zero width for kind " +
				std::to_string(static_cast<unsigned>(kind)));
	const uint16_t align = std::max<uint16_t>(8u, custom_state_align);
	if (align > 8u)
	{
		const uint32_t rem = spec->row_width % align;
		if (rem != 0)
			spec->row_width += (align - rem);
	}
	const uint32_t advance = AlignUp8U32(width);
	TdcAggregateDesc agg{};
	agg.kind                   = kind;
	agg.width                  = width;
	agg.offset                 = spec->row_width;
	agg.state_align            = align;
	agg.src_col_idx            = src_col_idx;
	agg.src_col2_idx           = UINT16_MAX;
	agg.filter_col_idx         = UINT16_MAX;
	agg.direct_col_idx         = UINT16_MAX;
	agg.direct_param_slot      = UINT16_MAX;
	agg.numeric_scale          = numeric_scale;
	agg.input_numeric_scale    = numeric_scale;
	agg.input_phys             = yaap::core::CanonicalBankType(input_phys);
	agg.input2_phys            = yaap::core::PhysicalType::INT64;
	agg.output_phys            = yaap::core::CanonicalBankType(output_phys);
	agg.list_subkind           = TdcListAggSubkind::NONE;
	agg.collation_oid          = collation_oid;
	agg.elem_type_oid          = 0;
	agg.elem_typmod            = -1;
	agg.agg_hash               = agg_hash;
	agg.const_direct_f64       = 0.0;
	spec->aggregates.push_back(agg);

	spec->row_width += advance;
	return idx;
}

void
TupleDataLayoutSeal(TupleDataLayoutSpec *spec)
{
	RequireLayoutSpec(spec, "TupleDataLayoutSeal");
	spec->row_width = AlignUp8U32(spec->row_width);
}

void
TupleDataLayoutEnableValidity(TupleDataLayoutSpec *spec)
{
	RequireLayoutSpec(spec, "TupleDataLayoutEnableValidity");
	if (spec->columns.empty() || spec->validity_width != 0)
		return;
	TupleDataLayoutSeal(spec);
	spec->validity_width = static_cast<uint32_t>((spec->columns.size() + 7u) / 8u);
	spec->row_width += AlignUp8U32(spec->validity_width);
}

uint32_t
TupleDataLayoutSerializedBytes(const TupleDataLayoutSpec &spec) noexcept
{
	uint32_t aggs_off = 0;
	uint32_t order_off = 0;
	uint32_t distinct_off = 0;
	uint32_t total_bytes = 0;
	ComputeSectionOffsets(spec, aggs_off, order_off, distinct_off, total_bytes);
	return total_bytes;
}

void
TupleDataLayoutSerializeTo(const TupleDataLayoutSpec &spec, void *dst, uint32_t dst_bytes)
{
	uint32_t aggs_off = 0;
	uint32_t order_off = 0;
	uint32_t distinct_off = 0;
	uint32_t total_bytes = 0;
	ComputeSectionOffsets(spec, aggs_off, order_off, distinct_off, total_bytes);
	if (dst == nullptr || dst_bytes < total_bytes) [[unlikely]]
		throw yaap::core::CoreEvalError(
			yaap::core::CoreErrorCode::INTERNAL,
			"pg_yaap: TupleDataLayoutSerializeTo: destination buffer too small");

	std::memset(dst, 0, total_bytes);
	auto *out = static_cast<TupleDataLayout *>(dst);
	out->column_count           = static_cast<uint16_t>(spec.columns.size());
	out->aggregate_count        = static_cast<uint16_t>(spec.aggregates.size());
	out->agg_order_key_count    = static_cast<uint16_t>(spec.agg_order_keys.size());
	out->agg_distinct_col_count = static_cast<uint16_t>(spec.agg_distinct_cols.size());
	out->total_bytes            = total_bytes;
	out->row_width              = spec.row_width;
	out->validity_width         = spec.validity_width;
	out->aggregates_byte_off    = aggs_off;
	out->agg_order_keys_byte_off = order_off;
	out->agg_distinct_byte_off  = distinct_off;

	auto *base = static_cast<uint8_t *>(dst);
	if (!spec.columns.empty())
		std::memcpy(base + offsetof(TupleDataLayout, columns),
		            spec.columns.data(),
		            spec.columns.size() * sizeof(TdcColumnDesc));
	if (!spec.aggregates.empty())
		std::memcpy(base + aggs_off,
		            spec.aggregates.data(),
		            spec.aggregates.size() * sizeof(TdcAggregateDesc));
	if (!spec.agg_order_keys.empty())
		std::memcpy(base + order_off,
		            spec.agg_order_keys.data(),
		            spec.agg_order_keys.size() * sizeof(TdcAggOrderKeyDesc));
	if (!spec.agg_distinct_cols.empty())
		std::memcpy(base + distinct_off,
		            spec.agg_distinct_cols.data(),
		            spec.agg_distinct_cols.size() * sizeof(TdcAggDistinctColDesc));
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
