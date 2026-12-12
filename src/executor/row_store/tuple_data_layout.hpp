#pragma once

/*
 * row_store/tuple_data_layout.hpp
 *
 * Variable-length Arena/DSA-resident POD describing row formats for
 * TupleDataCollection and AggregateHashTable, paired with a dynamic
 * compile-time builder (TupleDataLayoutSpec).
 *
 * Memory layout of serialized TupleDataLayout (8-byte aligned):
 *   [0 .. 32)                        TupleDataLayout fixed header
 *   [32 .. aggregates_byte_off)      TdcColumnDesc[column_count]
 *   [aggregates_byte_off .. )        TdcAggregateDesc[aggregate_count]
 *   [agg_order_keys_byte_off .. )    TdcAggOrderKeyDesc[agg_order_key_count]
 *   [agg_distinct_byte_off .. total) TdcAggDistinctColDesc[agg_distinct_col_count]
 *
 * Placing `columns` immediately after the 32-byte header preserves a
 * compile-time constant base offset (`offsetof(TupleDataLayout, columns)`)
 * for all column hot loops (`layout->columns[i]`) with zero pointer-chasing
 * indirection and zero fixed-512 array bloat.
 */

extern "C" {
#include "postgres.h"
#include "utils/dsa.h"
#include "utils/elog.h"
#include "utils/errcodes.h"
}

#include "functions/kernels/agg_state_kernels.hpp"
#include "types/decimal.hpp"
#include "types/physical_type.hpp"
#include "vector/string_view.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace pg_yaap {
namespace pipeline {

enum class TdcColumnKind : uint8_t {
	UINT8      = 0,
	INT16      = 1,
	INT32      = 2,
	UINT32     = 3,
	INT64      = 4,
	INT128     = 5,
	FLOAT32    = 6,
	FLOAT64    = 7,
	STRING_REF = 8,
};

inline TdcColumnKind
PhysicalTypeToTdcKind(yaap::core::PhysicalType ptype) noexcept
{
	switch (yaap::core::CanonicalBankType(ptype))
	{
		case yaap::core::PhysicalType::INT8:    return TdcColumnKind::UINT8;
		case yaap::core::PhysicalType::INT16:   return TdcColumnKind::INT16;
		case yaap::core::PhysicalType::INT32:   return TdcColumnKind::INT32;
		case yaap::core::PhysicalType::UINT32:  return TdcColumnKind::UINT32;
		case yaap::core::PhysicalType::INT64:   return TdcColumnKind::INT64;
		case yaap::core::PhysicalType::INT128:  return TdcColumnKind::INT128;
		case yaap::core::PhysicalType::FLOAT32: return TdcColumnKind::FLOAT32;
		case yaap::core::PhysicalType::FLOAT64: return TdcColumnKind::FLOAT64;
		case yaap::core::PhysicalType::STRING:  return TdcColumnKind::STRING_REF;
		default:                                return TdcColumnKind::INT64;
	}
}

inline yaap::core::PhysicalType
TdcKindToPhysicalType(TdcColumnKind kind) noexcept
{
	switch (kind)
	{
		case TdcColumnKind::UINT8:      return yaap::core::PhysicalType::INT8;
		case TdcColumnKind::INT16:      return yaap::core::PhysicalType::INT16;
		case TdcColumnKind::INT32:      return yaap::core::PhysicalType::INT32;
		case TdcColumnKind::UINT32:     return yaap::core::PhysicalType::UINT32;
		case TdcColumnKind::INT64:      return yaap::core::PhysicalType::INT64;
		case TdcColumnKind::INT128:     return yaap::core::PhysicalType::INT128;
		case TdcColumnKind::FLOAT32:    return yaap::core::PhysicalType::FLOAT32;
		case TdcColumnKind::FLOAT64:    return yaap::core::PhysicalType::FLOAT64;
		case TdcColumnKind::STRING_REF: return yaap::core::PhysicalType::STRING;
		default:                        return yaap::core::PhysicalType::INVALID;
	}
}

enum class TdcAggKind : uint8_t {
	SUM_INT64    = 0,
	COUNT_STAR   = 1,
	COUNT_NONNULL = 2,
	COUNT_DISTINCT_NONNULL = 3,
	SUM_NUMERIC  = 4,
	AVG_NUMERIC  = 5,
	MIN_INT64    = 6,
	MIN_NUMERIC  = 7,
	MAX_INT64    = 8,
	MAX_NUMERIC  = 9,
	MIN_STRING   = 10,
	MAX_STRING   = 11,
	STDDEV_SAMP  = 12,
	MIN_INT128   = 13,
	MAX_INT128   = 14,
	GENERIC_CALLBACK = 15,
	STDDEV_POP   = 16,
	VAR_SAMP     = 17,
	VAR_POP      = 18,
	LIST_AGG     = 19,
};

enum TdcAggFlag : uint16_t {
	kTdcAggFlagDistinct          = 1u << 0,
	kTdcAggFlagDistinctKeepNulls = 1u << 1,
	kTdcAggFlagOrderedSet        = 1u << 2,
	kTdcAggFlagArg2IsString      = 1u << 3,
	kTdcAggFlagDirectIsConst     = 1u << 4,
	kTdcAggFlagDirectIsNull      = 1u << 5,
};

enum class TdcListAggSubkind : uint8_t {
	NONE            = 0,
	STRING_AGG      = 1,
	ARRAY_AGG       = 2,
	PERCENTILE_CONT = 3,
	PERCENTILE_DISC = 4,
	MODE            = 5,
};

struct AggListState {
	dsa_pointer head_block_dp;
	dsa_pointer tail_block_dp;
	uint64_t    count;
	double      direct_f64;
	uint8_t     direct_seen;
	uint8_t     _pad[7];
};
static_assert(sizeof(AggListState) == 40 && alignof(AggListState) == 8);

struct AggListBlock {
	dsa_pointer next_dp;
	uint32_t    used;
	uint32_t    capacity;
	uint32_t    entry_cnt;
	uint32_t    _pad;
};
static_assert(sizeof(AggListBlock) == 24 && alignof(AggListBlock) == 8);

struct TdcAggOrderKeyDesc {
	uint16_t      src_col_idx;
	TdcColumnKind col_kind;
	uint8_t       flags;
	uint8_t       ascending;
	uint8_t       nulls_first;
	int16_t       numeric_scale;
	Oid           collation_oid;
	Oid           pg_type_oid;
};

struct TdcAggDistinctColDesc {
	uint16_t      src_col_idx;
	TdcColumnKind col_kind;
	uint8_t       flags;
	int16_t       numeric_scale;
	Oid           pg_type_oid;
};

struct SortKeyDesc {
	Oid      collation_oid;
	uint16_t col_idx;
	bool     asc;
	bool     nulls_first;
	uint32_t _pad;
};

static constexpr uint32_t kTdcMinMaxStringEmptyOffset = yaap::core::TdcStringRef::kUninitializedAggTag;

constexpr int64_t kDecSumFlagNaN      = yaap::core::agg_kernels::DecimalSumStateOps::kFlagNaN;
constexpr int64_t kDecSumFlagPosInf   = yaap::core::agg_kernels::DecimalSumStateOps::kFlagPosInf;
constexpr int64_t kDecSumFlagNegInf   = yaap::core::agg_kernels::DecimalSumStateOps::kFlagNegInf;
constexpr int64_t kDecSumCountMask    = yaap::core::agg_kernels::DecimalSumStateOps::kCountMask;
constexpr int64_t kDecSumFlags        = yaap::core::agg_kernels::DecimalSumStateOps::kFlagsMask;

inline int64_t
DecimalSumFlagOf(yaap::core::NumericWideInt value) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::FlagOf(value);
}

inline bool
DecimalSumHasSpecial(int64_t word) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::HasSpecial(word);
}

inline int64_t
DecimalSumCount(int64_t word) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::CountOf(word);
}

inline yaap::core::NumericWideInt
DecimalSumFiniteResult(yaap::core::NumericWideInt sum)
{
	if (!yaap::core::DecimalFitsBank128(sum))
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("numeric value out of range for 128-bit decimal")));
	return sum;
}

inline yaap::core::NumericWideInt
DecimalSumAverage(yaap::core::NumericWideInt sum, int64_t cnt, int64_t scale_factor)
{
	yaap::core::NumericWideInt res = yaap::core::WideIntFromInt64(0);
	if (!yaap::core::agg_kernels::DecimalSumStateOps::TryAverage(sum, cnt, scale_factor, res))
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("numeric value out of range for 128-bit decimal")));
	return res;
}

inline yaap::core::NumericWideInt
DecimalSumSpecialResult(int64_t word) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::SpecialResult(word);
}

enum TdcColFlags : uint8_t {
	kTdcColFlagNone                = 0,
	kTdcColFlagTrimsTrailingSpaces = 1 << 0,
	kTdcColFlagIsSingleByteChar    = 1 << 1,
	kTdcColFlagIsDecimal           = 1 << 2,
	kTdcColFlagIsInterval          = 1 << 3,
	kTdcColFlagIsTimetz            = 1 << 4,
};

struct TdcColumnDesc {
	TdcColumnKind kind = TdcColumnKind::INT64;
	uint8_t       flags = 0;
	uint16_t      width = 0;
	uint16_t      src_col_idx = 0;
	int16_t       numeric_scale = 0;
	uint32_t      offset = 0;
	Oid           pg_type_oid = InvalidOid;
};
static_assert(sizeof(TdcColumnDesc) == 16 && alignof(TdcColumnDesc) == 4);

struct TdcAggregateDesc {
	TdcAggKind               kind = TdcAggKind::SUM_INT64;
	uint8_t                  input_is_string = 0;
	uint16_t                 width = 0;
	uint32_t                 offset = 0;
	uint16_t                 state_align = 8;
	uint16_t                 src_col_idx = 0;
	uint16_t                 src_col2_idx = UINT16_MAX;
	uint16_t                 filter_col_idx = UINT16_MAX;
	uint16_t                 direct_col_idx = UINT16_MAX;
	uint16_t                 direct_param_slot = UINT16_MAX;
	int16_t                  numeric_scale = 0;
	int16_t                  input_numeric_scale = 0;
	yaap::core::PhysicalType input_phys = yaap::core::PhysicalType::INT64;
	yaap::core::PhysicalType input2_phys = yaap::core::PhysicalType::INT64;
	yaap::core::PhysicalType output_phys = yaap::core::PhysicalType::INT64;
	TdcListAggSubkind        list_subkind = TdcListAggSubkind::NONE;
	uint8_t                  input_flags = 0;
	uint8_t                  input2_flags = 0;
	uint16_t                 agg_flags = 0;
	uint16_t                 order_key_offset = 0;
	uint16_t                 order_key_count = 0;
	uint16_t                 distinct_col_offset = 0;
	uint16_t                 distinct_col_count = 0;
	Oid                      collation_oid = InvalidOid;
	Oid                      elem_type_oid = InvalidOid;
	int32_t                  elem_typmod = -1;
	uint64_t                 agg_hash = 0;
	double                   const_direct_f64 = 0.0;
};

/*
 * Variable-length flat POD stored inside CompiledPlanArena or DSA.
 */
struct alignas(8) TupleDataLayout {
	uint16_t      column_count;
	uint16_t      aggregate_count;
	uint16_t      agg_order_key_count;
	uint16_t      agg_distinct_col_count;
	uint32_t      total_bytes;
	uint32_t      row_width;
	uint32_t      validity_width;
	uint32_t      aggregates_byte_off;
	uint32_t      agg_order_keys_byte_off;
	uint32_t      agg_distinct_byte_off;
	TdcColumnDesc columns[FLEXIBLE_ARRAY_MEMBER];

	inline const TdcAggregateDesc *aggregates() const noexcept
	{
		return reinterpret_cast<const TdcAggregateDesc *>(
			reinterpret_cast<const uint8_t *>(this) + aggregates_byte_off);
	}
	inline TdcAggregateDesc *aggregates() noexcept
	{
		return reinterpret_cast<TdcAggregateDesc *>(
			reinterpret_cast<uint8_t *>(this) + aggregates_byte_off);
	}
	inline const TdcAggOrderKeyDesc *agg_order_keys() const noexcept
	{
		return reinterpret_cast<const TdcAggOrderKeyDesc *>(
			reinterpret_cast<const uint8_t *>(this) + agg_order_keys_byte_off);
	}
	inline TdcAggOrderKeyDesc *agg_order_keys() noexcept
	{
		return reinterpret_cast<TdcAggOrderKeyDesc *>(
			reinterpret_cast<uint8_t *>(this) + agg_order_keys_byte_off);
	}
	inline const TdcAggDistinctColDesc *agg_distinct_cols() const noexcept
	{
		return reinterpret_cast<const TdcAggDistinctColDesc *>(
			reinterpret_cast<const uint8_t *>(this) + agg_distinct_byte_off);
	}
	inline TdcAggDistinctColDesc *agg_distinct_cols() noexcept
	{
		return reinterpret_cast<TdcAggDistinctColDesc *>(
			reinterpret_cast<uint8_t *>(this) + agg_distinct_byte_off);
	}
};
static_assert(offsetof(TupleDataLayout, columns) == 32);

/*
 * Dynamic compile-time builder (no fixed column/aggregate/key array limits).
 */
struct TupleDataLayoutSpec {
	uint32_t                           row_width = 0;
	uint32_t                           validity_width = 0;
	std::vector<TdcColumnDesc>         columns;
	std::vector<TdcAggregateDesc>      aggregates;
	std::vector<TdcAggOrderKeyDesc>    agg_order_keys;
	std::vector<TdcAggDistinctColDesc> agg_distinct_cols;
};

void     TupleDataLayoutInit(TupleDataLayoutSpec *spec);
uint16_t TupleDataLayoutAppendColumn(TupleDataLayoutSpec *spec,
                                     TdcColumnKind kind,
                                     uint16_t src_col_idx,
                                     Oid pg_type_oid,
                                     int16_t numeric_scale,
                                     uint8_t flags = 0);
uint16_t TupleDataLayoutAppendAggregate(TupleDataLayoutSpec *spec,
                                        TdcAggKind kind,
                                        uint16_t src_col_idx,
                                        int16_t numeric_scale,
                                        yaap::core::PhysicalType input_phys = yaap::core::PhysicalType::INT64,
                                        yaap::core::PhysicalType output_phys = yaap::core::PhysicalType::INT64,
                                        uint16_t custom_state_width = 0,
                                        uint16_t custom_state_align = 8,
                                        uint64_t agg_hash = 0,
                                        Oid collation_oid = InvalidOid);
uint16_t TupleDataLayoutAggregateWidth(TdcAggKind kind);
void     TupleDataLayoutSeal(TupleDataLayoutSpec *spec);
void     TupleDataLayoutEnableValidity(TupleDataLayoutSpec *spec);

uint32_t TupleDataLayoutSerializedBytes(const TupleDataLayoutSpec &spec) noexcept;
void     TupleDataLayoutSerializeTo(const TupleDataLayoutSpec &spec, void *dst, uint32_t dst_bytes) noexcept;

static inline uint32_t
TupleDataLayoutValidityStorageWidth(const TupleDataLayout *layout) noexcept
{
	return layout->validity_width == 0 ? 0u : ((layout->validity_width + 7u) & ~7u);
}

static inline uint32_t
TupleDataLayoutValidityOffset(const TupleDataLayout *layout) noexcept
{
	return layout->row_width - TupleDataLayoutValidityStorageWidth(layout);
}

static inline bool
TupleDataLayoutColumnIsNull(const TupleDataLayout *layout, const uint8_t *row, uint16_t column) noexcept
{
	if (layout->validity_width == 0 || column >= layout->column_count)
		return false;
	const uint8_t *bitmap = row + TupleDataLayoutValidityOffset(layout);
	return (bitmap[column >> 3] & (uint8_t(1u) << (column & 7u))) != 0;
}

static inline bool
TdcLayoutHasStringAgg(const TupleDataLayout *layout) noexcept
{
	if (layout == nullptr)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (aggs[a].kind == TdcAggKind::MIN_STRING ||
			aggs[a].kind == TdcAggKind::MAX_STRING)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasListAgg(const TupleDataLayout *layout) noexcept
{
	if (layout == nullptr)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (aggs[a].kind == TdcAggKind::LIST_AGG)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasFilterAgg(const TupleDataLayout *layout) noexcept
{
	if (layout == nullptr)
		return false;
	const TdcAggregateDesc *aggs = layout->aggregates();
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (aggs[a].filter_col_idx != UINT16_MAX)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasAnyString(const TupleDataLayout *layout) noexcept
{
	if (layout == nullptr)
		return false;
	for (uint16_t i = 0; i < layout->column_count; ++i)
	{
		if (layout->columns[i].kind == TdcColumnKind::STRING_REF)
			return true;
	}
	return TdcLayoutHasStringAgg(layout);
}

uint16_t TupleDataLayoutColumnWidth(TdcColumnKind kind);

/*
 * Returns true when `key_layout` describes the exact leading key-column prefix
 * of `row_layout` with identical row stride and validity bitmap geometry, so a
 * single stored `row_layout` tuple is simultaneously valid as a `key_layout`
 * tuple (for key hashing, key null tests, and C++/PIC JIT key matching) and as
 * a `row_layout` tuple (for payload output gather and residual filters).
 */
static inline bool
TupleDataKeyLayoutIsPrefixOfPayload(const TupleDataLayout *key_layout,
                                    const TupleDataLayout *row_layout) noexcept
{
	if (key_layout == row_layout)
		return true;
	if (key_layout == nullptr || row_layout == nullptr)
		return false;
	if (key_layout->column_count == 0 ||
		key_layout->column_count > row_layout->column_count ||
		key_layout->aggregate_count != 0 ||
		row_layout->aggregate_count != 0 ||
		key_layout->row_width != row_layout->row_width ||
		key_layout->validity_width != row_layout->validity_width)
		return false;
	return std::memcmp(key_layout->columns,
		row_layout->columns,
		sizeof(TdcColumnDesc) * key_layout->column_count) == 0;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
