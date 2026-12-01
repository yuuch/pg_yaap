#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cstdint>
#include <limits>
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
	int day = static_cast<int>(julian % 7);
	return day;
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
		/* ISO week starts Monday; PostgreSQL epoch 2000-01-01 was Saturday (offset 5). */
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
WriteIntResult(EvalBatchArena &arena, const StepOperand &out, uint16_t row, int64_t val)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.EnsureInt32Slot(out.slot)[row] = static_cast<int32_t>(val);
	else
		arena.EnsureInt64Slot(out.slot)[row] = val;
}

inline void
EmitIntConstResult(EvalBatchArena &arena, const StepOperand &out, int64_t val, bool is_null)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null);
	else
		arena.SetInt64Constant(out.slot, val, is_null);
}

class DateAddSubDaysKernel final : public NativeScalarFunction {
public:
	explicit DateAddSubDaysKernel(bool is_sub)
		: NativeScalarFunction(is_sub ? NativeKernelId::kDateSubDays : NativeKernelId::kDateAddDays,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}),
		  is_sub_(is_sub) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &date_op = program.GetArg(step, 0);
		const StepOperand &days_op = program.GetArg(step, 1);
		const bool d_const = arena.IsConstant(date_op.slot);
		const bool n_const = arena.IsConstant(days_op.slot);

		auto eval_scalar = [&](int32_t d, int32_t delta) -> int32_t {
			int32_t out = 0;
			const bool ov = is_sub_ ? __builtin_sub_overflow(d, delta, &out)
									: __builtin_add_overflow(d, delta, &out);
			if (YAAP_UNLIKELY(ov))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "date out of range");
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
		const uint8_t *d_nulls = d_const ? nullptr : arena.EnsureNullsSlot(date_op.slot);
		const uint8_t *n_nulls = n_const ? nullptr : arena.EnsureNullsSlot(days_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((d_const && arena.ConstantIsNull(date_op.slot)) ||
				(!d_const && d_nulls[row] != 0) ||
				(n_const && arena.ConstantIsNull(days_op.slot)) ||
				(!n_const && n_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int32_t d = static_cast<int32_t>(ReadIntFromOperandRow(arena, date_op, row));
			const int32_t delta = static_cast<int32_t>(ReadIntFromOperandRow(arena, days_op, row));
			WriteIntResult(arena, step.out, row, static_cast<int64_t>(eval_scalar(d, delta)));
			out_nulls[row] = 0;
		});
	}

private:
	bool is_sub_;
};

class ExtractFieldKernel final : public NativeScalarFunction {
public:
	explicit ExtractFieldKernel(bool is_timestamp)
		: NativeScalarFunction(is_timestamp ? NativeKernelId::kExtractTimestampField
											: NativeKernelId::kExtractDateField,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  is_timestamp_(is_timestamp) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const DatetimeField field = static_cast<DatetimeField>(step.op_param);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t out_scale = (step.out.type.id == LogicalTypeId::DECIMAL && step.out.type.scale > 0)
			? step.out.type.scale
			: 0;

		auto store_val = [&](uint16_t row, int64_t raw_val) {
			if (out_scale > 0 && step.out.bank == BatchVectorBank::INT64)
			{
				NumericWideInt w = WideIntFromInt64(raw_val) * Pow10WideInt(out_scale);
				StoreWideOrInt64(arena, step.out.slot, row, w);
			}
			else if (step.out.bank == BatchVectorBank::DOUBLE)
			{
				arena.EnsureDoubleSlot(step.out.slot)[row] = static_cast<double>(raw_val);
			}
			else
			{
				WriteIntResult(arena, step.out, row, raw_val);
			}
		};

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
			const int64_t raw_val = is_timestamp_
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

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		if (batch.IsDenseFlat(ctx) && !in_const &&
			!is_timestamp_ &&
			(field == DatetimeField::YEAR || field == DatetimeField::MONTH || field == DatetimeField::DAY) &&
			out_scale == 0 && step.out.bank == BatchVectorBank::INT64 &&
			in_op.bank == BatchVectorBank::INT32)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			const int32_t *__restrict d_ptr = arena.EnsureInt32Slot(in_op.slot);
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t row = 0; row < count; ++row)
			{
				if (in_nulls[row] == 0)
					out_ptr[row] = ExtractDateFieldVal(d_ptr[row], field);
			}
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t in_v = ReadIntFromOperandRow(arena, in_op, row);
			const int64_t raw_val = is_timestamp_
				? ExtractTimestampFieldVal(in_v, field)
				: ExtractDateFieldVal(static_cast<int32_t>(in_v), field);
			store_val(row, raw_val);
			out_nulls[row] = 0;
		});
	}

private:
	bool is_timestamp_;
};

class DateTruncTimestampKernel final : public NativeScalarFunction {
public:
	DateTruncTimestampKernel()
		: NativeScalarFunction(NativeKernelId::kDateTruncTimestamp,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const DateTruncUnit unit = static_cast<DateTruncUnit>(step.op_param);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int64_t ts = ReadIntFromOperandRow(arena, in_op, 0);
			arena.SetInt64Constant(step.out.slot, DateTruncTimestampVal(ts, unit), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t ts = ReadIntFromOperandRow(arena, in_op, row);
			arena.EnsureInt64Slot(step.out.slot)[row] = DateTruncTimestampVal(ts, unit);
			out_nulls[row] = 0;
		});
	}
};

}  // namespace

void
RegisterDatetimeKernels(const RegisterKernelFn &reg)
{
	auto date_add = std::make_shared<DateAddSubDaysKernel>(false);
	auto date_sub = std::make_shared<DateAddSubDaysKernel>(true);
	auto extract_d = std::make_shared<ExtractFieldKernel>(false);
	auto extract_t = std::make_shared<ExtractFieldKernel>(true);
	auto trunc_ts = std::make_shared<DateTruncTimestampKernel>();

	reg("date_add_days", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE, date_add, false);
	reg("date_sub_days", {LogicalTypeId::DATE, LogicalTypeId::INTEGER}, LogicalTypeId::DATE, date_sub, false);

	reg("extract_date", {LogicalTypeId::DATE}, LogicalTypeId::BIGINT, extract_d, false);
	reg("extract_date", {LogicalTypeId::DATE}, LogicalTypeId::DECIMAL, extract_d, false);
	reg("extract_ts", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::BIGINT, extract_t, false);
	reg("extract_ts", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::DECIMAL, extract_t, false);
	reg("date_trunc_ts", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::TIMESTAMP, trunc_ts, false);
}

}  // namespace yaap::core::kernels
