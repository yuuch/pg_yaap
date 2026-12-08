#pragma once

/*
 * row_store/tuple_data_layout.hpp
 *
 * DSA-resident POD describing row formats for TupleDataCollection and
 * AggregateHashTable, supporting fixed-width banks, INT128, STRING_REF
 * variable-length strings, optional validity bitmaps, and aggregate states.
 * Sized without a flexible array member so one descriptor can be allocated
 * in DSA with dsa_allocate0(sizeof(TupleDataLayout)) and mapped by workers.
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

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

/*
 * Compile-time cap on per-operator column counts.
 */
static constexpr uint16_t TUPLE_DATA_MAX_COLUMNS = 512;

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

/*
 * Aggregate kind. Drives UpdateAggregates / CombineAggregates dispatch in
 * tuple_data_ops.cpp.
 *
 * SUM_INT64    : accumulator is int64; update reads input col as scaled
 *                int64; combine is dst += src.
 * COUNT_STAR   : accumulator is int64; update is += 1; combine is dst += src.
 * COUNT_NONNULL: accumulator is int64; update is += 1 for non-null input rows;
 *                combine is dst += src.
 * COUNT_DISTINCT_NONNULL:
 *                accumulator is int64; PhysicalHashAggregate first deduplicates
 *                distinct keys, then update/combine are the same as COUNT_NONNULL.
 *
 * TODO(Q3+): AVG (sum+count pair), STRING_AGG.
 */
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

static constexpr uint16_t TUPLE_DATA_MAX_AGG_ORDER_KEYS = 64;
static constexpr uint16_t TUPLE_DATA_MAX_AGG_DISTINCT_COLS = 64;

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

static constexpr uint32_t kTdcMinMaxStringEmptyOffset = yaap::core::TdcStringRef::kUninitializedAggTag;

/*
 * SUM_NUMERIC / AVG_NUMERIC state (32 bytes): an exact signed 192-bit sum of
 * finite inputs at `offset` (24 bytes), then a 64-bit word at offset + 24.
 * Its low 61 bits count the finite inputs; the top three say that an input was
 * NaN, +Infinity or -Infinity.
 *
 * PostgreSQL keeps those apart from the finite sum too (NumericAggState): a NaN
 * input makes the result NaN, so does meeting both infinities, one kind of
 * infinity alone makes the result that infinity, and otherwise the finite inputs
 * decide (SUM is their sum, AVG their average).  Accumulating in 192-bit avoids
 * scan-order or worker-combine-order overflow sensitivity when large finite
 * values cancel.
 *
 * An update that knows its input is finite only adds to the 192-bit sum and
 * to the low bits of the word, which keeps flags that are already there.
 */
constexpr int64_t kDecSumFlagNaN      = yaap::core::agg_kernels::DecimalSumStateOps::kFlagNaN;
constexpr int64_t kDecSumFlagPosInf   = yaap::core::agg_kernels::DecimalSumStateOps::kFlagPosInf;
constexpr int64_t kDecSumFlagNegInf   = yaap::core::agg_kernels::DecimalSumStateOps::kFlagNegInf;
constexpr int64_t kDecSumCountMask    = yaap::core::agg_kernels::DecimalSumStateOps::kCountMask;
constexpr int64_t kDecSumFlags        = yaap::core::agg_kernels::DecimalSumStateOps::kFlagsMask;

/* The flag of a special value (a 128-bit-bank code); 0 for a finite one. */
inline int64_t
DecimalSumFlagOf(yaap::core::NumericWideInt value) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::FlagOf(value);
}

/* The state saw a special input: the result is a special value, not the sum. */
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

/*
 * The finite sum of a SUM / AVG state as a result.  A sum this large is beyond
 * the 128-bit bank: it would take the code of -Infinity / Infinity / NaN (or has
 * wrapped onto one), so it is reported out of range instead of being read as a
 * special value.
 */
inline yaap::core::NumericWideInt
DecimalSumFiniteResult(yaap::core::NumericWideInt sum)
{
	if (!yaap::core::DecimalFitsBank128(sum))
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("numeric value out of range for 128-bit decimal")));
	return sum;
}

/*
 * AVG of `cnt` finite inputs whose sum is `sum`.
 */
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

/* The special value PostgreSQL returns for this state (128-bit-bank code). */
inline yaap::core::NumericWideInt
DecimalSumSpecialResult(int64_t word) noexcept
{
	return yaap::core::agg_kernels::DecimalSumStateOps::SpecialResult(word);
}

/*
 * Per-column descriptor.
 *
 *   kind          - drives scatter/gather byte width and read/write ops.
 *   offset        - byte offset within the row.
 *   width         - bytes occupied by the column (4 or 8 in v1).
 *   src_col_idx   - source/output chunk column index used by Scatter/Gather.
 *   pg_type_oid   - PG type Oid (kept for diagnostics; v1 dispatch is on
 *                   TdcColumnKind, not pg_type_oid).
 *   numeric_scale - non-zero only for NUMERIC carried as scaled int64.
 *                   POW10[scale] is the multiplicative factor between the
 *                   PG NUMERIC value and the in-row int64. Valid scales for
 *                   Q1 are 0/2/4/6.
 */
enum TdcColFlags : uint8_t {
	kTdcColFlagNone                = 0,
	kTdcColFlagTrimsTrailingSpaces = 1 << 0,
	kTdcColFlagIsSingleByteChar    = 1 << 1,
	kTdcColFlagIsDecimal           = 1 << 2,
	kTdcColFlagIsInterval          = 1 << 3,
	kTdcColFlagIsTimetz            = 1 << 4,
};

struct TdcColumnDesc {
	TdcColumnKind kind;
	uint8_t       flags;
	uint16_t      offset;
	uint16_t      width;
	uint16_t      src_col_idx;
	int16_t       numeric_scale;
	Oid           pg_type_oid;
};

/*
 * Per-aggregate descriptor.
 *
 *   kind         - drives update/combine dispatch.
 *   offset       - byte offset within the row (after group cols).
 *   width        - 8 bytes for v1.
 *   src_col_idx  - input chunk column supplying values to update().
 *                  Ignored for COUNT_STAR.
 *   pg_agg_oid   - PG aggregate function Oid (diagnostics only in v1).
 */
struct TdcAggregateDesc {
	TdcAggKind               kind = TdcAggKind::SUM_INT64;
	uint8_t                  input_is_string = 0;
	uint16_t                 offset = 0;
	uint16_t                 width = 0;
	uint16_t                 state_align = 8;
	uint16_t                 src_col_idx = 0;
	uint16_t                 src_col2_idx = UINT16_MAX;
	uint16_t                 filter_col_idx = UINT16_MAX;
	uint16_t                 direct_col_idx = UINT16_MAX;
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
	Oid                      pg_agg_oid = InvalidOid;
	Oid                      collation_oid = InvalidOid;
	Oid                      elem_type_oid = InvalidOid;
	int32_t                  elem_typmod = -1;
	uint64_t                 agg_hash = 0;
	double                   const_direct_f64 = 0.0;
};

/*
 * Row layout (v1):
 *
 *   | col_0 | col_1 | ... | col_N | agg_0 | ... | agg_M | padding-to-8 |
 *   ^                                                                 ^
 *   0                                                          row_width
 *
 * Field ordering:
 *   - Group/payload columns first (column_count entries).
 *   - Aggregate state columns next (aggregate_count entries).
 *   - Trailing pad to align row_width up to 8 bytes.
 *
 *   column_count    + aggregate_count ≤ TUPLE_DATA_MAX_COLUMNS each.
 *   validity_width  is 0 for non-null layouts, otherwise ceil(column_count / 8).
 *   row_width       always 8-byte aligned.
 */
struct TupleDataLayout {
	uint16_t              column_count;
	uint16_t              aggregate_count;
	uint16_t              row_width;
	uint16_t              validity_width;     /* bytes in the trailing NULL bitmap */
	uint16_t              agg_order_key_count;
	uint16_t              agg_distinct_col_count;
	TdcColumnDesc         columns[TUPLE_DATA_MAX_COLUMNS];
	TdcAggregateDesc      aggregates[TUPLE_DATA_MAX_COLUMNS];
	TdcAggOrderKeyDesc    agg_order_keys[TUPLE_DATA_MAX_AGG_ORDER_KEYS];
	TdcAggDistinctColDesc agg_distinct_cols[TUPLE_DATA_MAX_AGG_DISTINCT_COLS];
};

/*
 * Layout builder helpers. Implemented in tuple_data_layout.cpp.
 *
 * BuildLayoutInPlace:
 *   Reset the layout to empty (column_count=aggregate_count=0,
 *   row_width=0). Caller then calls AppendColumn / AppendAggregate / Seal
 *   in order. Must be called on a zero-initialized struct or one returned
 *   from a previous Seal().
 *
 * AppendColumn / AppendAggregate:
 *   Append a column/aggregate at the next 8-byte-aligned offset, bump
 *   row_width by `width` (which v1 forces to 8 for both — see body).
 *   Returns the column / aggregate index just appended.
 *   Errors via elog(ERROR) on overflow past TUPLE_DATA_MAX_COLUMNS.
 *
 * Seal:
 *   Round row_width up to the next multiple of 8. Idempotent.
 */
void   TupleDataLayoutInit(TupleDataLayout *layout);
uint16_t TupleDataLayoutAppendColumn(TupleDataLayout *layout,
                                      TdcColumnKind kind,
                                      uint16_t src_col_idx,
                                      Oid pg_type_oid,
                                      int16_t numeric_scale,
                                      uint8_t flags = 0);
uint16_t TupleDataLayoutAppendAggregate(TupleDataLayout *layout,
                                        TdcAggKind kind,
                                        uint16_t src_col_idx,
                                        Oid pg_agg_oid,
                                        int16_t numeric_scale,
                                        yaap::core::PhysicalType input_phys = yaap::core::PhysicalType::INT64,
                                        yaap::core::PhysicalType output_phys = yaap::core::PhysicalType::INT64,
                                        uint16_t custom_state_width = 0,
                                        uint16_t custom_state_align = 8,
                                        uint64_t agg_hash = 0,
                                        Oid collation_oid = InvalidOid);
uint16_t TupleDataLayoutAggregateWidth(TdcAggKind kind);
void   TupleDataLayoutSeal(TupleDataLayout *layout);
void   TupleDataLayoutEnableValidity(TupleDataLayout *layout);

static inline uint16_t
TupleDataLayoutValidityStorageWidth(const TupleDataLayout *layout)
{
	return layout->validity_width == 0 ? 0 :
		static_cast<uint16_t>((layout->validity_width + 7u) & ~7u);
}

static inline uint16_t
TupleDataLayoutValidityOffset(const TupleDataLayout *layout)
{
	return static_cast<uint16_t>(layout->row_width - TupleDataLayoutValidityStorageWidth(layout));
}

static inline bool
TupleDataLayoutColumnIsNull(const TupleDataLayout *layout, const uint8_t *row, uint16_t column)
{
	if (layout->validity_width == 0 || column >= layout->column_count)
		return false;
	const uint8_t *bitmap = row + TupleDataLayoutValidityOffset(layout);
	return (bitmap[column >> 3] & (uint8_t(1u) << (column & 7u))) != 0;
}

static inline bool
TdcLayoutHasStringAgg(const TupleDataLayout *layout)
{
	if (layout == nullptr)
		return false;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (layout->aggregates[a].kind == TdcAggKind::MIN_STRING ||
			layout->aggregates[a].kind == TdcAggKind::MAX_STRING)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasListAgg(const TupleDataLayout *layout)
{
	if (layout == nullptr)
		return false;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (layout->aggregates[a].kind == TdcAggKind::LIST_AGG)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasFilterAgg(const TupleDataLayout *layout)
{
	if (layout == nullptr)
		return false;
	for (uint16_t a = 0; a < layout->aggregate_count; ++a)
	{
		if (layout->aggregates[a].filter_col_idx != UINT16_MAX)
			return true;
	}
	return false;
}

static inline bool
TdcLayoutHasAnyString(const TupleDataLayout *layout)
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

/*
 * Width helper — returns the in-row byte width for a column kind.
 * v2: INT32=4, INT64=8, DOUBLE=8, STRING_REF=sizeof(TdcStringRef) (16B, 12B inline).
 */
uint16_t TupleDataLayoutColumnWidth(TdcColumnKind kind);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
