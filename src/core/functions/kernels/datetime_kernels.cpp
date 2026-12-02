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
	if (date_op.BankType() == PhysicalType::INT32 &&
		days_op.BankType() == PhysicalType::INT32 &&
		step.out.BankType() == PhysicalType::INT32)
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		const int64_t in_v = ReadIntFromOperandRow(arena, in_op, 0);
		const int64_t raw_val = IsTimestamp
			? ExtractTimestampFieldVal(in_v, field)
			: ExtractDateFieldVal(static_cast<int32_t>(in_v), field);
		if (out_is_128)
		{
			const NumericWideInt w = (out_scale > 0)
				? (WideIntFromInt64(raw_val) * Pow10WideInt(out_scale))
				: WideIntFromInt64(raw_val);
			arena.SetInt128Constant(step.out.slot, w, false);
		}
		else if (out_scale > 0 && out_bank == PhysicalType::INT64)
		{
			NumericWideInt w = WideIntFromInt64(raw_val) * Pow10WideInt(out_scale);
			if (YAAP_UNLIKELY(!WideIntFitsInt64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "extract decimal out of int64 range");
			arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(WideIntLow64(w)), false);
		}
		else if (out_bank == PhysicalType::FLOAT64)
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
		const int32_t *__restrict d_ptr = ip32;
		if (out_is_128)
		{
			NumericWideInt *__restrict out_ptr = arena.EnsureInt128Slot(step.out.slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (!in_has || out_v->row_is_valid(row))
					out_ptr[row] = WideIntFromInt64(ExtractDateFieldVal(d_ptr[row], field));
			}
		}
		else
		{
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (!in_has || out_v->row_is_valid(row))
					out_ptr[row] = ExtractDateFieldVal(d_ptr[row], field);
			}
		}
		return;
	}

	double *op_dbl = (out_bank == PhysicalType::FLOAT64) ? arena.EnsureDoubleSlot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	NumericWideInt *op128 = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	const NumericWideInt scale_mul = (out_scale > 0) ? Pow10WideInt(out_scale) : WideIntFromInt64(1);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const int64_t in_v_scalar = in_const ? ic_val : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		const int64_t raw_val = IsTimestamp
			? ExtractTimestampFieldVal(in_v_scalar, field)
			: ExtractDateFieldVal(static_cast<int32_t>(in_v_scalar), field);
		if (op128 != nullptr)
		{
			op128[row] = (out_scale > 0) ? (WideIntFromInt64(raw_val) * scale_mul) : WideIntFromInt64(raw_val);
		}
		else if (op_dbl != nullptr)
		{
			op_dbl[row] = static_cast<double>(raw_val);
		}
		else if (op32 != nullptr)
		{
			op32[row] = static_cast<int32_t>(raw_val);
		}
		else
		{
			const NumericWideInt wval = (out_scale > 0) ? (WideIntFromInt64(raw_val) * scale_mul) : WideIntFromInt64(raw_val);
			if (YAAP_UNLIKELY(!WideIntFitsInt64(wval)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "extract decimal out of int64 range");
			op64[row] = static_cast<int64_t>(WideIntLow64(wval));
		}
		out_v->set_valid(row);
	});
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
