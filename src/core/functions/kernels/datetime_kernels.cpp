#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace yaap::core::kernels {

namespace {

inline constexpr int32_t kPostgresEpochJDate = 2451545;
inline constexpr int32_t kUnixEpochJDate = 2440588;
inline constexpr int64_t kUsecPerSec = 1000000LL;
inline constexpr int64_t kUsecPerMin = 60LL * kUsecPerSec;
inline constexpr int64_t kUsecPerHour = 3600LL * kUsecPerSec;
inline constexpr int64_t kUsecPerDay = 86400LL * kUsecPerSec;
/* Offset from PostgreSQL's timestamp origin (2000-01-01) to the Unix epoch. */
inline constexpr int64_t kUnixEpochOffsetUs =
	(static_cast<int64_t>(kPostgresEpochJDate) - kUnixEpochJDate) * kUsecPerDay;

/* PostgreSQL stores the infinite date / timestamp values as these sentinels,
 * and the host passes them through unchanged. */
inline constexpr int32_t kPgDateInfinity = std::numeric_limits<int32_t>::max();
inline constexpr int32_t kPgDateNegInfinity = std::numeric_limits<int32_t>::min();
inline constexpr int64_t kPgTimestampInfinity = std::numeric_limits<int64_t>::max();
inline constexpr int64_t kPgTimestampNegInfinity = std::numeric_limits<int64_t>::min();

inline bool
DateIsInfinite(int32_t pg_date) noexcept
{
	return pg_date == kPgDateInfinity || pg_date == kPgDateNegInfinity;
}

inline bool
TimestampIsInfinite(int64_t ts) noexcept
{
	return ts == kPgTimestampInfinity || ts == kPgTimestampNegInfinity;
}

/*
 * The dates PostgreSQL accepts, in its own numbering (days since 2000-01-01).
 * Its date +/- integer functions reject any result outside this range with
 * "date out of range" (IS_VALID_DATE: [DATETIME_MIN_JULIAN, DATE_END_JULIAN)).
 * The int32 overflow check alone is not enough: DATE_END_JULIAN is a few days
 * short of INT32_MAX, and INT32_MAX / INT32_MIN themselves are the sentinels.
 */
inline constexpr int64_t kPgDateMin = -static_cast<int64_t>(kPostgresEpochJDate);
inline constexpr int64_t kPgDateEnd = 2147483494LL - kPostgresEpochJDate; /* exclusive */

inline bool
DateIsInValidRange(int64_t pg_date) noexcept
{
	return pg_date >= kPgDateMin && pg_date < kPgDateEnd;
}

/*
 * EXTRACT from an infinite timestamp reports NULL for the units that oscillate
 * (month, day, clock fields, weekday, ...) and +/-Infinity for the monotonically
 * increasing ones (year, epoch), exactly like PostgreSQL.  The infinite results
 * are carried as the DECIMAL infinities of the 128-bit bank; a 64-bit output
 * bank cannot hold them.
 */
inline bool
ExtractFieldIsMonotonic(DatetimeField field) noexcept
{
	return field == DatetimeField::YEAR || field == DatetimeField::EPOCH;
}

inline const char *
DatetimeFieldName(DatetimeField field) noexcept
{
	switch (field)
	{
		case DatetimeField::YEAR:   return "year";
		case DatetimeField::MONTH:  return "month";
		case DatetimeField::DAY:    return "day";
		case DatetimeField::HOUR:   return "hour";
		case DatetimeField::MINUTE: return "minute";
		case DatetimeField::SECOND: return "second";
		case DatetimeField::DOW:    return "dow";
		case DatetimeField::DOY:    return "doy";
		case DatetimeField::EPOCH:  return "epoch";
	}
	return "field";
}

inline NumericWideInt
InfiniteExtractValue(int64_t in_v) noexcept
{
	return DecimalInfinity(in_v > 0);
}

/* The same infinity in the 64-bit DECIMAL bank. */
inline int64_t
InfiniteExtractValue64(int64_t in_v) noexcept
{
	return (in_v > 0) ? kDecimal64Infinity : kDecimal64NegInfinity;
}

/* Only for a result that is not a DECIMAL (those carry the infinity). */
[[noreturn]] inline void
ThrowInfiniteExtractNarrow(DatetimeField field, bool is_timestamp)
{
	throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
						std::string("EXTRACT(") + DatetimeFieldName(field) +
							") from an infinite " + (is_timestamp ? "timestamp" : "date") +
							" is infinite, which an integer result cannot hold");
}

/* Exact PostgreSQL datetime.c Julian calendar conversions. */
inline int32_t
Date2J(int y, int m, int d) noexcept
{
	int julian;
	int century;
	if (m > 2)
	{
		m += 1;
		y += 4800;
	}
	else
	{
		m += 13;
		y += 4799;
	}
	century = y / 100;
	julian = y * 365 - 32167;
	julian += y / 4 - century + century / 4;
	julian += 7834 * m / 256 + d;
	return julian;
}

inline void
J2Date(int jd, int *year, int *month, int *day) noexcept
{
	unsigned int julian = static_cast<unsigned int>(jd);
	julian += 32044;
	unsigned int quad = julian / 146097;
	unsigned int extra = (julian - quad * 146097) * 4 + 3;
	julian += 60 + quad * 3 + extra / 146097;
	quad = julian / 1461;
	julian -= quad * 1461;
	int y = static_cast<int>(julian * 4 / 1461);
	julian = ((y != 0) ? ((julian + 305) % 365) : ((julian + 306) % 366)) + 123;
	y += static_cast<int>(quad * 4);
	*year = y - 4800;
	quad = julian * 2141 / 65536;
	*day = static_cast<int>(julian - 7834 * quad / 256);
	*month = static_cast<int>((quad + 10) % 12 + 1);
}

inline int
J2Day(int date) noexcept
{
	unsigned int julian = static_cast<unsigned int>(date) + 1;
	return static_cast<int>(julian % 7);
}

inline int64_t
ExtractDateFieldVal(int32_t pg_date, DatetimeField field)
{
	const int32_t jdate = pg_date + kPostgresEpochJDate;
	int year = 0, month = 0, day = 0;
	J2Date(jdate, &year, &month, &day);
	switch (field)
	{
		/* J2Date yields the internal calendar year, where 1 BC is 0 and 2 BC is
		 * -1 (PostgreSQL: "there is no year zero in AD/BC notation").  EXTRACT
		 * reports the AD/BC year instead: 1 BC is -1, 2 BC is -2, and so on. */
		case DatetimeField::YEAR:  return (year > 0) ? year : year - 1;
		case DatetimeField::MONTH: return month;
		case DatetimeField::DAY:   return day;
		case DatetimeField::DOW:   return J2Day(jdate);
		case DatetimeField::DOY:   return static_cast<int64_t>(jdate - Date2J(year, 1, 1) + 1);
		case DatetimeField::EPOCH:
			return (static_cast<int64_t>(pg_date) + (kPostgresEpochJDate - kUnixEpochJDate)) * 86400LL;
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL,
								"unsupported EXTRACT date field " +
									std::to_string(static_cast<unsigned>(field)));
	}
}

inline int64_t
ExtractTimestampFieldVal(int64_t ts, DatetimeField field)
{
	switch (field)
	{
		case DatetimeField::HOUR:
		{
			int64_t rem = ts % kUsecPerDay;
			if (rem < 0) rem += kUsecPerDay;
			return rem / kUsecPerHour;
		}
		case DatetimeField::MINUTE:
		{
			int64_t rem = ts % kUsecPerHour;
			if (rem < 0) rem += kUsecPerHour;
			return rem / kUsecPerMin;
		}
		case DatetimeField::SECOND:
		{
			int64_t rem = ts % kUsecPerMin;
			if (rem < 0) rem += kUsecPerMin;
			return rem / kUsecPerSec;
		}
		case DatetimeField::EPOCH:
			return (ts / kUsecPerSec) +
				static_cast<int64_t>(kPostgresEpochJDate - kUnixEpochJDate) * 86400LL;
		default:
		{
			int64_t days = ts / kUsecPerDay;
			if (ts < 0 && (ts % kUsecPerDay) != 0)
				--days;
			return ExtractDateFieldVal(static_cast<int32_t>(days), field);
		}
	}
}

/*
 * EXTRACT result of `field` in a timestamp, already scaled by 10^out_scale.
 *
 * SECOND and EPOCH keep the microsecond fraction: PostgreSQL reports both with
 * six decimals (EXTRACT(second FROM '12:05:06.789') = 6.789000, and the epoch
 * of '1970-01-01 00:00:00.000001' is 0.000001).  Dropping it used to move
 * values by up to a second, in the wrong direction for pre-2000 timestamps
 * because the integer division truncated toward zero.  Any other scale keeps
 * the whole-unit value.
 */
inline NumericWideInt
ExtractTimestampFieldScaledVal(int64_t ts, DatetimeField field, int8_t out_scale)
{
	if (out_scale == 6 &&
		(field == DatetimeField::SECOND || field == DatetimeField::EPOCH))
	{
		/* Value in microseconds.  The epoch of the last representable timestamp
		 * (9.2e18 us) overflows int64, hence 128-bit arithmetic. */
		if (field == DatetimeField::SECOND)
		{
			int64_t sec_us = ts % kUsecPerMin;
			if (sec_us < 0)
				sec_us += kUsecPerMin;
			return WideIntFromInt64(sec_us);
		}
		return WideIntFromInt64(ts) + WideIntFromInt64(kUnixEpochOffsetUs);
	}
	const NumericWideInt w = WideIntFromInt64(ExtractTimestampFieldVal(ts, field));
	return (out_scale > 0) ? (w * Pow10WideInt(out_scale)) : w;
}

inline int64_t
DateTruncTimestampVal(int64_t ts, DateTruncUnit unit)
{
	/* date_trunc() of an infinite timestamp is the timestamp itself. */
	if (TimestampIsInfinite(ts))
		return ts;
	int64_t unit_us = 0;
	switch (unit)
	{
		case DateTruncUnit::SECOND: unit_us = kUsecPerSec; break;
		case DateTruncUnit::MINUTE: unit_us = kUsecPerMin; break;
		case DateTruncUnit::HOUR:   unit_us = kUsecPerHour; break;
		case DateTruncUnit::DAY:    unit_us = kUsecPerDay; break;
		default: unit_us = 0; break;
	}
	if (unit_us > 0)
	{
		int64_t rem = ts % unit_us;
		if (rem < 0)
			rem += unit_us;
		return ts - rem;
	}
	int64_t days = ts / kUsecPerDay;
	if (ts < 0 && (ts % kUsecPerDay) != 0)
		--days;
	if (unit == DateTruncUnit::WEEK)
	{
		int64_t dow = (days + 5) % 7;
		if (dow < 0)
			dow += 7;
		return (days - dow) * kUsecPerDay;
	}
	if (unit == DateTruncUnit::MONTH || unit == DateTruncUnit::YEAR)
	{
		int year = 0, month = 0, day = 0;
		J2Date(static_cast<int>(days) + kPostgresEpochJDate, &year, &month, &day);
		const int trunc_month = (unit == DateTruncUnit::YEAR) ? 1 : month;
		const int64_t trunc_days = static_cast<int64_t>(Date2J(year, trunc_month, 1) - kPostgresEpochJDate);
		return trunc_days * kUsecPerDay;
	}
	throw CoreEvalError(CoreErrorCode::INTERNAL,
						"unsupported date_trunc unit " + std::to_string(static_cast<unsigned>(unit)));
}

inline void
EmitIntConstResult(EvalBatchArena &arena, const StepOperand &out, int64_t val, bool is_null)
{
	switch (out.BankType())
	{
		case PhysicalType::INT32:  arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null); break;
		case PhysicalType::INT128: arena.SetInt128Constant(out.slot, WideIntFromInt64(val), is_null); break;
		case PhysicalType::FLOAT64: arena.SetDoubleConstant(out.slot, static_cast<double>(val), is_null); break;
		default:                   arena.SetInt64Constant(out.slot, val, is_null); break;
	}
}

struct DateAddOp {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) + static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "date out of range"); }
};

struct DateSubOp {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) - static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "date out of range"); }
};

template <typename Op>
void
DateAddSubDaysFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &date_op = program.GetArg(step, 0);
	const StepOperand &days_op = program.GetArg(step, 1);
	EvalBatchArena &arena = *batch.arena;
	const bool d_const = arena.IsConstant(date_op.slot);
	const bool n_const = arena.IsConstant(days_op.slot);
	auto eval_scalar = [](int32_t d, int32_t delta) -> int32_t {
		/* Adding or subtracting days leaves an infinite date unchanged. */
		if (DateIsInfinite(d))
			return d;
		int32_t out = 0;
		if (YAAP_UNLIKELY(Op::Overflow(d, delta, &out)) ||
			YAAP_UNLIKELY(!DateIsInValidRange(out)))
			Op::ThrowOverflow();
		return out;
	};
	/*
	 * Smallest and largest non-null value of an int32 operand (a constant counts
	 * as one value).  False if the slot is not readable as a flat int32 column.
	 */
	auto operand_range = [&](const StepOperand &op, bool is_const, int64_t &lo, int64_t &hi) -> bool {
		lo = INT64_MAX;
		hi = INT64_MIN;
		if (is_const)
		{
			if (!arena.ConstantIsNull(op.slot))
			{
				const int64_t v = static_cast<int32_t>(ReadIntFromOperandRow(arena, op, 0));
				lo = hi = v;
			}
			return true;
		}
		EnsureMaterializedFlat(arena, op);
		const int32_t *vals = arena.TryInt32Slot(op.slot);
		if (vals == nullptr)
			return false;
		const EvalValidityMask *v = arena.TryValiditySlot(op.slot);
		const bool has_nulls = ColumnHasNulls(v, batch.physical_count);
		for (uint16_t row = 0; row < batch.physical_count; ++row)
		{
			if (has_nulls && v->row_is_null(row))
				continue;
			const int64_t val = vals[row];
			lo = (val < lo) ? val : lo;
			hi = (val > hi) ? val : hi;
		}
		return true;
	};
	/*
	 * The generic vectorized path applies the operation unchecked, so it is
	 * only correct when every result of the batch is a finite, valid date that
	 * cannot overflow int32: that excludes the +/-infinity sentinels and dates
	 * pushed past the ends of the range, which need the checks above.
	 */
	int64_t d_lo = 0, d_hi = 0, n_lo = 0, n_hi = 0;
	if (date_op.BankType() == PhysicalType::INT32 &&
		days_op.BankType() == PhysicalType::INT32 &&
		step.out.BankType() == PhysicalType::INT32 &&
		operand_range(date_op, d_const, d_lo, d_hi) &&
		operand_range(days_op, n_const, n_lo, n_hi) &&
		d_lo <= d_hi && n_lo <= n_hi &&
		DateIsInValidRange(d_lo) && DateIsInValidRange(d_hi))
	{
		const bool is_add = std::is_same_v<Op, DateAddOp>;
		const int64_t lo = is_add ? d_lo + n_lo : d_lo - n_hi;
		const int64_t hi = is_add ? d_hi + n_hi : d_hi - n_lo;
		if (DateIsInValidRange(lo) && DateIsInValidRange(hi))
		{
			BinaryExecuteChecked<Op, int32_t>(ctx, batch, date_op, days_op, step.out);
			return;
		}
	}

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && d_const && n_const)
	{
		if (arena.ConstantIsNull(date_op.slot) || arena.ConstantIsNull(days_op.slot))
		{
			EmitIntConstResult(arena, step.out, 0, true);
			return;
		}
		const int32_t d = static_cast<int32_t>(ReadIntFromOperandRow(arena, date_op, 0));
		const int32_t delta = static_cast<int32_t>(ReadIntFromOperandRow(arena, days_op, 0));
		EmitIntConstResult(arena, step.out, static_cast<int64_t>(eval_scalar(d, delta)), false);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		((d_const && arena.ConstantIsNull(date_op.slot)) ||
		 (n_const && arena.ConstantIsNull(days_op.slot))))
	{
		EmitIntConstResult(arena, step.out, 0, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!d_const) EnsureMaterializedFlat(arena, date_op);
	if (!n_const) EnsureMaterializedFlat(arena, days_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *d_v = d_const ? nullptr : arena.TryValiditySlot(date_op.slot);
	const EvalValidityMask *n_v = n_const ? nullptr : arena.TryValiditySlot(days_op.slot);
	const bool d_has = !d_const && ColumnHasNulls(d_v, batch.physical_count);
	const bool n_has = !n_const && ColumnHasNulls(n_v, batch.physical_count);
	const bool dc_null = d_const && arena.ConstantIsNull(date_op.slot);
	const bool nc_null = n_const && arena.ConstantIsNull(days_op.slot);
	int32_t *op32 = (step.out.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (dc_null || nc_null || (d_has && d_v->row_is_null(row)) || (n_has && n_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const int32_t d = static_cast<int32_t>(ReadIntFromOperandRow(arena, date_op, row));
		const int32_t delta = static_cast<int32_t>(ReadIntFromOperandRow(arena, days_op, row));
		const int32_t res = eval_scalar(d, delta);
		if (op32) op32[row] = res; else op64[row] = static_cast<int64_t>(res);
		out_v->set_valid(row);
	});
}

template <bool IsTimestamp>
void
ExtractFieldFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const DatetimeField field = step.bind_data.AsDatetimeField();
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t out_scale = (step.out.type.id == LogicalTypeId::DECIMAL && step.out.type.scale > 0)
		? step.out.type.scale
		: 0;
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	auto input_is_infinite = [](int64_t in_v) {
		return IsTimestamp ? TimestampIsInfinite(in_v)
						   : DateIsInfinite(static_cast<int32_t>(in_v));
	};
	/* Whole-unit value, used by the non-decimal output banks. */
	auto whole_val = [field](int64_t in_v) -> int64_t {
		return IsTimestamp ? ExtractTimestampFieldVal(in_v, field)
						   : ExtractDateFieldVal(static_cast<int32_t>(in_v), field);
	};
	/* DECIMAL value, already scaled by 10^out_scale. */
	auto scaled_val = [field, out_scale](int64_t in_v) -> NumericWideInt {
		if (IsTimestamp)
			return ExtractTimestampFieldScaledVal(in_v, field, out_scale);
		const NumericWideInt w = WideIntFromInt64(ExtractDateFieldVal(static_cast<int32_t>(in_v), field));
		return (out_scale > 0) ? (w * Pow10WideInt(out_scale)) : w;
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		const int64_t in_v = ReadIntFromOperandRow(arena, in_op, 0);
		if (YAAP_UNLIKELY(input_is_infinite(in_v)))
		{
			if (!ExtractFieldIsMonotonic(field))
			{
				arena.SetNullConstant(step.out.slot, out_bank);
				return;
			}
			if (out_is_128)
			{
				arena.SetInt128Constant(step.out.slot, InfiniteExtractValue(in_v), false);
				NoteDecimalSpecialProduced(ctx);
				return;
			}
			if (out_bank == PhysicalType::FLOAT64)
			{
				arena.SetDoubleConstant(step.out.slot, (in_v > 0) ? std::numeric_limits<double>::infinity()
																  : -std::numeric_limits<double>::infinity(), false);
				return;
			}
			if (out_bank == PhysicalType::INT64 && step.out.type.id == LogicalTypeId::DECIMAL)
			{
				/* An infinity has a code of its own in the 64-bit bank too. */
				arena.SetInt64Constant(step.out.slot, InfiniteExtractValue64(in_v), false);
				NoteDecimalSpecialProduced(ctx);
				return;
			}
			ThrowInfiniteExtractNarrow(field, IsTimestamp);
		}
		if (out_is_128)
		{
			arena.SetInt128Constant(step.out.slot, scaled_val(in_v), false);
		}
		else if (out_scale > 0 && out_bank == PhysicalType::INT64)
		{
			const NumericWideInt w = scaled_val(in_v);
			const bool fits = (step.out.type.id == LogicalTypeId::DECIMAL)
				? DecimalFitsBank64(w)
				: WideIntFitsInt64(w);
			if (YAAP_UNLIKELY(!fits))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "extract decimal out of int64 range");
			arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(WideIntLow64(w)), false);
		}
		else if (out_bank == PhysicalType::FLOAT64)
		{
			arena.SetDoubleConstant(step.out.slot, static_cast<double>(whole_val(in_v)), false);
		}
		else
		{
			EmitIntConstResult(arena, step.out, whole_val(in_v), false);
		}
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic_val = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;

	if (batch.IsDenseFlat(ctx) && !in_const &&
		!IsTimestamp &&
		(field == DatetimeField::YEAR || field == DatetimeField::MONTH || field == DatetimeField::DAY) &&
		out_scale == 0 && (out_bank == PhysicalType::INT64 || out_bank == PhysicalType::INT128) &&
		ip32 != nullptr)
	{
		PropagateUnaryNullsKnown(out_v, in_v, in_has, count);
		bool saw_special = false;
		const int32_t *__restrict d_ptr = ip32;
		if (out_is_128)
		{
			NumericWideInt *__restrict out_ptr = arena.EnsureInt128Slot(step.out.slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_has && !out_v->row_is_valid(row))
					continue;
				const int32_t dv = d_ptr[row];
				if (YAAP_UNLIKELY(DateIsInfinite(dv)))
				{
					/* EXTRACT from an infinite date: year is infinite, month/day are NULL. */
					if (field != DatetimeField::YEAR)
					{
						out_v->set_null(row);
						continue;
					}
					out_ptr[row] = InfiniteExtractValue(dv);
					saw_special = true;
					continue;
				}
				out_ptr[row] = WideIntFromInt64(ExtractDateFieldVal(dv, field));
			}
		}
		else
		{
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_has && !out_v->row_is_valid(row))
					continue;
				const int32_t dv = d_ptr[row];
				if (YAAP_UNLIKELY(DateIsInfinite(dv)))
				{
					if (field != DatetimeField::YEAR)
					{
						out_v->set_null(row);
						continue;
					}
					if (step.out.type.id != LogicalTypeId::DECIMAL)
						ThrowInfiniteExtractNarrow(field, false);
					out_ptr[row] = InfiniteExtractValue64(dv);
					saw_special = true;
					continue;
				}
				out_ptr[row] = ExtractDateFieldVal(dv, field);
			}
		}
		arena.SetDecimalMayHaveSpecial(step.out.slot, saw_special);
		if (saw_special)
			NoteDecimalSpecialProduced(ctx);
		return;
	}

	double *op_dbl = (out_bank == PhysicalType::FLOAT64) ? arena.EnsureDoubleSlot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	NumericWideInt *op128 = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	bool saw_special = false;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const int64_t in_v_scalar = in_const ? ic_val : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		if (YAAP_UNLIKELY(input_is_infinite(in_v_scalar)))
		{
			/* EXTRACT from an infinite value: monotonic units are infinite, the rest NULL. */
			if (!ExtractFieldIsMonotonic(field))
			{
				out_v->set_null(row);
				return;
			}
			if (op128 != nullptr)
			{
				op128[row] = InfiniteExtractValue(in_v_scalar);
				saw_special = true;
				out_v->set_valid(row);
				return;
			}
			if (op_dbl != nullptr)
			{
				op_dbl[row] = (in_v_scalar > 0) ? std::numeric_limits<double>::infinity()
												 : -std::numeric_limits<double>::infinity();
				out_v->set_valid(row);
				return;
			}
			if (op64 != nullptr && step.out.type.id == LogicalTypeId::DECIMAL)
			{
				op64[row] = InfiniteExtractValue64(in_v_scalar);
				saw_special = true;
				out_v->set_valid(row);
				return;
			}
			ThrowInfiniteExtractNarrow(field, IsTimestamp);
		}
		if (op128 != nullptr)
		{
			op128[row] = scaled_val(in_v_scalar);
		}
		else if (op_dbl != nullptr)
		{
			op_dbl[row] = static_cast<double>(whole_val(in_v_scalar));
		}
		else if (op32 != nullptr)
		{
			op32[row] = static_cast<int32_t>(whole_val(in_v_scalar));
		}
		else
		{
			const NumericWideInt wval = scaled_val(in_v_scalar);
			const bool fits = (step.out.type.id == LogicalTypeId::DECIMAL)
				? DecimalFitsBank64(wval)
				: WideIntFitsInt64(wval);
			if (YAAP_UNLIKELY(!fits))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "extract decimal out of int64 range");
			op64[row] = static_cast<int64_t>(WideIntLow64(wval));
		}
		out_v->set_valid(row);
	});
	arena.SetDecimalMayHaveSpecial(step.out.slot, saw_special);
	if (saw_special)
		NoteDecimalSpecialProduced(ctx);
}

void
DateTruncTimestampFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const DateTruncUnit unit = step.bind_data.AsDateTruncUnit();
	const InputView<int64_t> in = ExtractInputView<int64_t>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		arena.SetInt64Constant(step.out.slot, DateTruncTimestampVal(in.const_val, unit), false);
		return;
	}

	OutputView<int64_t> out = PrepareOutputView<int64_t>(arena, step.out);
	const int64_t *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	int64_t *op = out.data;
	EvalValidityMask *ov = out.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			ov->set_null(row);
			return;
		}
		op[row] = DateTruncTimestampVal(in.is_const ? in.const_val : ip[row], unit);
		ov->set_valid(row);
	});
}

}  // namespace

void
RegisterDatetimeKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kDateAddDays, "dt.date_add_days", DateAddSubDaysFn<DateAddOp>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDateSubDays, "dt.date_sub_days", DateAddSubDaysFn<DateSubOp>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kExtractDateField, "dt.extract_date", ExtractFieldFn<false>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kExtractTimestampField, "dt.extract_timestamp", ExtractFieldFn<true>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kDateTruncTimestamp, "dt.date_trunc_timestamp", DateTruncTimestampFn, kPureNoThrow);

	reg.RegisterOverload("date_add", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE,
						 NativeKernelId::kDateAddDays);
	reg.RegisterOverload("date_sub", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE,
						 NativeKernelId::kDateSubDays);
	reg.RegisterOverload("extract", {LogicalTypeId::DATE}, LogicalTypeId::DOUBLE,
						 NativeKernelId::kExtractDateField);
	reg.RegisterOverload("extract", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::DOUBLE,
						 NativeKernelId::kExtractTimestampField);
	reg.RegisterOverload("date_trunc", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::TIMESTAMP,
						 NativeKernelId::kDateTruncTimestamp);
}

}  // namespace yaap::core::kernels
