#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cstdint>
#include <string>

namespace yaap::core::kernels {

namespace {

inline constexpr int32_t kPostgresEpochJDate = 2451545;
inline constexpr int32_t kUnixEpochJDate = 2440588;
inline constexpr int64_t kUsecPerSec = 1000000LL;
inline constexpr int64_t kUsecPerMin = 60LL * kUsecPerSec;
inline constexpr int64_t kUsecPerHour = 3600LL * kUsecPerSec;
inline constexpr int64_t kUsecPerDay = 86400LL * kUsecPerSec;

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
		case DatetimeField::YEAR:  return year;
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

inline int64_t
DateTruncTimestampVal(int64_t ts, DateTruncUnit unit)
{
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
	if (out.bank == BatchVectorBank::INT32)
		arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null);
	else
		arena.SetInt64Constant(out.slot, val, is_null);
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
	if (date_op.bank == BatchVectorBank::INT32 &&
		days_op.bank == BatchVectorBank::INT32 &&
		step.out.bank == BatchVectorBank::INT32)
	{
		BinaryExecuteChecked<Op, int32_t>(ctx, batch, date_op, days_op, step.out);
		return;
	}

	EvalBatchArena &arena = *batch.arena;
	const bool d_const = arena.IsConstant(date_op.slot);
	const bool n_const = arena.IsConstant(days_op.slot);
	auto eval_scalar = [](int32_t d, int32_t delta) -> int32_t {
		int32_t out = 0;
		if (YAAP_UNLIKELY(Op::Overflow(d, delta, &out)))
			Op::ThrowOverflow();
		return out;
	};

	if (ctx.active_rows_override == nullptr && d_const && n_const)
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
	if (ctx.active_rows_override == nullptr &&
		((d_const && arena.ConstantIsNull(date_op.slot)) ||
		 (n_const && arena.ConstantIsNull(days_op.slot))))
	{
		EmitIntConstResult(arena, step.out, 0, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	if (!d_const) EnsureMaterializedFlat(arena, date_op);
	if (!n_const) EnsureMaterializedFlat(arena, days_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *d_nulls = d_const ? nullptr : arena.TryNullsSlot(date_op.slot);
	const uint8_t *n_nulls = n_const ? nullptr : arena.TryNullsSlot(days_op.slot);
	const bool d_has = !d_const && ColumnHasNulls(d_nulls, batch.physical_count);
	const bool n_has = !n_const && ColumnHasNulls(n_nulls, batch.physical_count);
	const bool dc_null = d_const && arena.ConstantIsNull(date_op.slot);
	const bool nc_null = n_const && arena.ConstantIsNull(days_op.slot);
	const int32_t *dp32 = (!d_const && date_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(date_op.slot) : nullptr;
	const int64_t *dp64 = (!d_const && date_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(date_op.slot) : nullptr;
	const int32_t *np32 = (!n_const && days_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(days_op.slot) : nullptr;
	const int64_t *np64 = (!n_const && days_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(days_op.slot) : nullptr;
	const int32_t dc = (d_const && !dc_null) ? static_cast<int32_t>(ReadIntFromOperandRow(arena, date_op, 0)) : 0;
	const int32_t nc = (n_const && !nc_null) ? static_cast<int32_t>(ReadIntFromOperandRow(arena, days_op, 0)) : 0;
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (dc_null || nc_null || (d_has && d_nulls[row] != 0) || (n_has && n_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int32_t d = d_const ? dc : (dp32 != nullptr ? dp32[row] : static_cast<int32_t>(dp64[row]));
		const int32_t delta = n_const ? nc : (np32 != nullptr ? np32[row] : static_cast<int32_t>(np64[row]));
		const int32_t res = eval_scalar(d, delta);
		if (op32) op32[row] = res; else op64[row] = static_cast<int64_t>(res);
		out_nulls[row] = 0;
	});
}

template <bool IsTimestamp>
void
ExtractFieldFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const DatetimeField field = static_cast<DatetimeField>(step.op_param);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t out_scale = (step.out.type.id == LogicalTypeId::DECIMAL && step.out.type.scale > 0)
		? step.out.type.scale
		: 0;

	if (ctx.active_rows_override == nullptr && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			if (step.out.bank == BatchVectorBank::DOUBLE)
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
			else
				EmitIntConstResult(arena, step.out, 0, true);
			return;
		}
		const int64_t in_v = ReadIntFromOperandRow(arena, in_op, 0);
		const int64_t raw_val = IsTimestamp
			? ExtractTimestampFieldVal(in_v, field)
			: ExtractDateFieldVal(static_cast<int32_t>(in_v), field);
		if (out_scale > 0 && step.out.bank == BatchVectorBank::INT64)
		{
			NumericWideInt w = WideIntFromInt64(raw_val) * Pow10WideInt(out_scale);
			if (WideIntFitsInt64(w))
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(w), false);
			else
				arena.SetWide128Constant(step.out.slot, w, false);
		}
		else if (step.out.bank == BatchVectorBank::DOUBLE)
		{
			arena.SetDoubleConstant(step.out.slot, static_cast<double>(raw_val), false);
		}
		else
		{
			EmitIntConstResult(arena, step.out, raw_val, false);
		}
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic_val = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;

	if (batch.IsDenseFlat(ctx) && !in_const &&
		!IsTimestamp &&
		(field == DatetimeField::YEAR || field == DatetimeField::MONTH || field == DatetimeField::DAY) &&
		out_scale == 0 && step.out.bank == BatchVectorBank::INT64 &&
		in_op.bank == BatchVectorBank::INT32)
	{
		PropagateUnaryNullsKnown(out_nulls, in_nulls, in_has, count);
		const int32_t *__restrict d_ptr = ip32;
		int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);
		if (!in_has)
		{
			for (uint16_t row = 0; row < count; ++row)
				out_ptr[row] = ExtractDateFieldVal(d_ptr[row], field);
		}
		else
		{
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] == 0)
					out_ptr[row] = ExtractDateFieldVal(d_ptr[row], field);
			}
		}
		return;
	}

	double *op_dbl = (step.out.bank == BatchVectorBank::DOUBLE) ? arena.EnsureDoubleSlot(step.out.slot) : nullptr;
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	const bool wide_out = (out_scale > 0 && step.out.bank == BatchVectorBank::INT64);
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	NumericWideInt *op_wide = nullptr;
	const NumericWideInt scale_mul = (out_scale > 0) ? Pow10WideInt(out_scale) : WideIntFromInt64(1);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t in_v = in_const ? ic_val : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		const int64_t raw_val = IsTimestamp
			? ExtractTimestampFieldVal(in_v, field)
			: ExtractDateFieldVal(static_cast<int32_t>(in_v), field);
		if (wide_out)
		{
			const NumericWideInt wval = WideIntFromInt64(raw_val) * scale_mul;
			if (YAAP_UNLIKELY(op_wide == nullptr && !WideIntFitsInt64(wval)))
				op_wide = arena.EnsureWide128Slot(step.out.slot, count);
			if (YAAP_UNLIKELY(op_wide != nullptr))
				op_wide[row] = wval;
			op64[row] = static_cast<int64_t>(WideIntLow64(wval));
		}
		else if (op_dbl != nullptr)
			op_dbl[row] = static_cast<double>(raw_val);
		else if (op32 != nullptr)
			op32[row] = static_cast<int32_t>(raw_val);
		else
			op64[row] = raw_val;
		out_nulls[row] = 0;
	});
}

void
DateTruncTimestampFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const DateTruncUnit unit = static_cast<DateTruncUnit>(step.op_param);
	const InputView<int64_t> in = ExtractInputView<int64_t>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && in.is_const)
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
	const uint8_t *in_n = in.nulls;
	int64_t *op = out.data;
	uint8_t *on = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			on[row] = 1;
			return;
		}
		op[row] = DateTruncTimestampVal(in.is_const ? in.const_val : ip[row], unit);
		on[row] = 0;
	});
}

}  // namespace

void
RegisterDatetimeKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{true, true, true, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{true, true, false, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kDateAddDays, DateAddSubDaysFn<DateAddOp>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDateSubDays, DateAddSubDaysFn<DateSubOp>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kExtractDateField, ExtractFieldFn<false>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kExtractTimestampField, ExtractFieldFn<true>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kDateTruncTimestamp, DateTruncTimestampFn, kPureNoThrow);
}

}  // namespace yaap::core::kernels
