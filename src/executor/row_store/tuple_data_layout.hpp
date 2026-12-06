#pragma once

/*
 * pipeline/tuple_data_layout.hpp
 *
 * 3g.2-final — DSA-resident, fixed-width-only POD describing the row format
 * used by TupleDataCollection (HashAggregate sink, Order sink) and by the
 * scatter/gather routines in tuple_data_ops.cpp.
 *
 * Modeled on duckdb::TupleDataLayout (commit 617dfd0,
 * src/include/duckdb/common/types/row/tuple_data_layout.hpp), collapsed for
 * v1 scope:
 *   - Fixed-width columns only (int32 / int64 / double; NUMERIC → scaled int64).
 *   - NOT NULL only (no validity bitmap).
 *   - Single segment / single chunk (no spilling, no segment merging).
 *   - At most TUPLE_DATA_MAX_COLUMNS group cols + TUPLE_DATA_MAX_COLUMNS aggs.
 *
 * Out of scope (TODO(Q3+)):
 *   - VARCHAR/blob (would need a heap area + per-row heap_size_offset).
 *   - Optional trailing NULL bitmap (validity_width bytes).
 *   - INT128 / Wide128 (interpreter-only types per project convention).
 *
 * Sizing: this struct is fixed-size (no FAM). One layout per operator;
 * leader allocates with `dsa_allocate0(sizeof(TupleDataLayout))` at
 * Translator time. Workers `dsa_get_address` to map.
 *
 * Spec: .sisyphus/plans/3g2-tuple-data-collection-design.md §3.1.
 */

extern "C" {
#include "postgres.h"
#include "utils/elog.h"
#include "utils/errcodes.h"
}

#include "types/decimal.hpp"
#include "types/physical_type.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

/*
 * Compile-time cap on per-operator column counts.
 */
static constexpr uint16_t TUPLE_DATA_MAX_COLUMNS = 192;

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
};

static constexpr uint32_t kTdcMinMaxStringEmptyOffset = UINT32_MAX - 1;

/*
 * SUM_NUMERIC / AVG_NUMERIC state: the 128-bit sum of the finite inputs at
 * `offset`, then a 64-bit word at offset + 16.  Its low 61 bits count the finite
 * inputs; the top three say that an input was NaN, +Infinity or -Infinity.
 *
 * PostgreSQL keeps those apart from the finite sum too (NumericAggState): a NaN
 * input makes the result NaN, so does meeting both infinities, one kind of
 * infinity alone makes the result that infinity, and otherwise the finite inputs
 * decide (SUM is their sum, AVG their average).  The state stays 24 bytes and
 * needs no alignment change.
 *
 * An update that knows its input is finite only adds to the sum and to the low
 * bits of the word, which keeps flags that are already there.
 */
constexpr int64_t kDecSumFlagNaN    = INT64_C(1) << 63;
constexpr int64_t kDecSumFlagPosInf = INT64_C(1) << 62;
constexpr int64_t kDecSumFlagNegInf = INT64_C(1) << 61;
constexpr int64_t kDecSumCountMask  = (INT64_C(1) << 61) - 1;
constexpr int64_t kDecSumFlags      = kDecSumFlagNaN | kDecSumFlagPosInf | kDecSumFlagNegInf;

/* The flag of a special value (a 128-bit-bank code); 0 for a finite one. */
inline int64_t
DecimalSumFlagOf(yaap::core::NumericWideInt value) noexcept
{
	switch (yaap::core::DecimalClassify(value))
	{
		case yaap::core::DecimalSpecial::kNaN:    return kDecSumFlagNaN;
		case yaap::core::DecimalSpecial::kPosInf: return kDecSumFlagPosInf;
		case yaap::core::DecimalSpecial::kNegInf: return kDecSumFlagNegInf;
		default:                                  return 0;
	}
}

/* The state saw a special input: the result is a special value, not the sum. */
inline bool
DecimalSumHasSpecial(int64_t word) noexcept
{
	return (word & kDecSumFlags) != 0;
}

inline int64_t
DecimalSumCount(int64_t word) noexcept
{
	return word & kDecSumCountMask;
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
 * AVG of `cnt` finite inputs whose sum is `sum`:
 * (sum / cnt) * scale_factor + ((sum % cnt) * scale_factor) / cnt.
 * Every step is checked: an average of large 128-bit values does not fit the
 * bank once it is brought to the extra decimals of the result (it used to wrap
 * onto a wrong number).
 */
inline yaap::core::NumericWideInt
DecimalSumAverage(yaap::core::NumericWideInt sum, int64_t cnt, int64_t scale_factor)
{
	const yaap::core::NumericWideInt cnt_w = yaap::core::WideIntFromInt64(cnt);
	const yaap::core::NumericWideInt factor = yaap::core::WideIntFromInt64(scale_factor);
	yaap::core::NumericWideInt whole = yaap::core::WideIntFromInt64(0);
	yaap::core::NumericWideInt rest = yaap::core::WideIntFromInt64(0);
	yaap::core::NumericWideInt res = yaap::core::WideIntFromInt64(0);
	bool overflow = false;
#if defined(__SIZEOF_INT128__)
	overflow = __builtin_mul_overflow(sum / cnt_w, factor, &whole) ||
			   __builtin_mul_overflow(sum % cnt_w, factor, &rest) ||
			   __builtin_add_overflow(whole, rest / cnt_w, &res);
	if (!overflow)
		overflow = !yaap::core::DecimalFitsBank128(res);
#else
	res = (sum / cnt_w) * factor + ((sum % cnt_w) * factor) / cnt_w;
#endif
	if (overflow)
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("numeric value out of range for 128-bit decimal")));
	return res;
}

/* The special value PostgreSQL returns for this state (128-bit-bank code). */
inline yaap::core::NumericWideInt
DecimalSumSpecialResult(int64_t word) noexcept
{
	const bool both_infinities =
		(word & kDecSumFlagPosInf) != 0 && (word & kDecSumFlagNegInf) != 0;
	if ((word & kDecSumFlagNaN) != 0 || both_infinities)
		return yaap::core::kDecimalNaN;
	if ((word & kDecSumFlagPosInf) != 0)
		return yaap::core::kDecimalInfinity;
	return yaap::core::kDecimalNegInfinity;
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
	TdcAggKind               kind;
	uint8_t                  input_is_string;
	uint16_t                 offset;
	uint16_t                 width;
	uint16_t                 state_align;
	uint16_t                 src_col_idx;
	int16_t                  numeric_scale;
	yaap::core::PhysicalType input_phys;
	yaap::core::PhysicalType output_phys;
	uint16_t                 _pad;
	Oid                      pg_agg_oid;
	uint64_t                 agg_hash;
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
	uint16_t         column_count;
	uint16_t         aggregate_count;
	uint16_t         row_width;
	uint16_t         validity_width;     /* bytes in the trailing NULL bitmap */
	uint32_t         _pad;
	TdcColumnDesc    columns[TUPLE_DATA_MAX_COLUMNS];
	TdcAggregateDesc aggregates[TUPLE_DATA_MAX_COLUMNS];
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
                                        uint64_t agg_hash = 0);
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
 * v1: INT32=4, INT64=8, DOUBLE=8, STRING_REF=sizeof(VecStringRef).
 */
uint16_t TupleDataLayoutColumnWidth(TdcColumnKind kind);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
