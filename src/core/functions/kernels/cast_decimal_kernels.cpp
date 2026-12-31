#include "functions/kernels/cast_common.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>

namespace yaap::core::kernels {

using namespace detail;

namespace {

void
CastIntToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t to_scale = step.out.type.scale;
	const uint8_t typmod_prec = step.bind_data.AsNumericTypmodPrecision();
	const bool check_prec = (typmod_prec >= 1 && typmod_prec <= 38);
	const NumericWideInt prec_limit = check_prec ? Pow10WideInt(typmod_prec) : WideIntFromInt64(0);
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);
	/* An integer is always a finite decimal. */
	arena.SetDecimalMayHaveSpecial(step.out.slot, false);

	auto convert = [&](int64_t v) -> NumericWideInt {
		const NumericWideInt w = (in_op.type.id == LogicalTypeId::UINTEGER)
			? WideIntFromInt64(static_cast<int64_t>(static_cast<uint32_t>(v)))
			: WideIntFromInt64(v);
		const NumericWideInt res = RescaleWideChecked(w, 0, to_scale);
		CheckDecimalTypmodPrecision(res, check_prec, prec_limit);
		return res;
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		WriteDecResultChecked(arena, step.out, convert(ReadLogicalSignedInt(arena, in_op, 0)), true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, count);

	int64_t factor = 1;
	if (batch.IsDenseFlat(ctx) && !in_const &&
		!check_prec &&
		!out_is_128 &&
		in_op.type.id != LogicalTypeId::UINTEGER &&
		in_op.BankType() == PhysicalType::INT32 &&
		out_bank == PhysicalType::INT64 &&
		to_scale >= 0 && to_scale <= 9 &&
		Pow10Int64(to_scale, factor))
	{
		PropagateUnaryNullsKnown(out_v, in_v, in_has, count);
		const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
		int64_t *__restrict op = arena.EnsureInt64Slot(step.out.slot);
		for (uint16_t i = 0; i < count; ++i)
			op[i] = static_cast<int64_t>(ip[i]) * factor;
		return;
	}

	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int64_t ic = (in_const && !ic_null) ? ReadLogicalSignedInt(arena, in_op, 0) : 0;
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt w = convert(in_const ? ic : ReadLogicalSignedInt(arena, in_op, row));
		if (out_is_128)
		{
			wdst[row] = w;
		}
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			idst[row] = static_cast<int64_t>(WideIntLow64(w));
		}
		out_v->set_valid(row);
	});
}

void
CastDecToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t from_scale = in_op.type.scale;

	auto convert = [&](NumericWideInt w) -> int64_t {
		if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
		{
			/* PostgreSQL: "cannot convert infinity to integer",
			 * "cannot convert NaN to bi" "gint". */
			const char *what = IsDecimalNaN(w) ? "NaN" : "infinity";
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								std::string("cannot convert ") + what + " to " +
									IntTargetTypeName(step.out.type));
		}
		const NumericWideInt rounded = RoundHalfAwayDivWide(w, from_scale);
		if (!WideIntFitsInt64(rounded))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric out of integer range");
		return NarrowOrConvertInt(
			static_cast<int64_t>(rounded), LogicalTypeId::BIGINT, step.out.type.id);
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			EmitIntConstOperand(arena, step.out, 0, true);
			return;
		}
		EmitIntConstOperand(arena, step.out, convert(ReadWideFromOperand(arena, in_op, 0)), false);
		return;
	}

	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	IntSlotWriter writer;
	writer.Init(arena, step.out);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const NumericWideInt c_wide = (in_const && !ic_null) ? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt w = in_const ? c_wide : ReadWideFromOperand(arena, in_op, row);
		writer.Write(row, convert(w));
		out_v->set_valid(row);
	});
}

void
CastDecToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t from_scale = in_op.type.scale;
	const int8_t to_scale = step.out.type.scale;
	const uint8_t typmod_prec = step.bind_data.AsNumericTypmodPrecision();
	const bool check_prec = (typmod_prec >= 1 && typmod_prec <= 38);
	const NumericWideInt prec_limit = check_prec ? Pow10WideInt(typmod_prec) : WideIntFromInt64(0);
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);
	/* A rescale keeps -Infinity / Infinity / NaN and every finite value finite:
	 * the output has the input's property. */
	const bool in_may = DecimalOperandMayHaveSpecial(ctx, arena, in_op);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			arena.SetDecimalMayHaveSpecial(step.out.slot, false);
			return;
		}
		const NumericWideInt res = RescaleWideChecked(
			ReadWideFromOperand(arena, in_op, 0), from_scale, to_scale);
		CheckDecimalTypmodPrecision(res, check_prec, prec_limit);
		WriteDecResultChecked(arena, step.out, res, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);
	arena.SetDecimalMayHaveSpecial(step.out.slot, in_may);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const NumericWideInt c_wide = (in_const && !ic_null) ? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt src_w = in_const ? c_wide : ReadWideFromOperand(arena, in_op, row);
		const NumericWideInt res = RescaleWideChecked(src_w, from_scale, to_scale);
		CheckDecimalTypmodPrecision(res, check_prec, prec_limit);
		if (out_is_128)
		{
			wdst[row] = res;
		}
		else if (YAAP_UNLIKELY(IsDecimalSpecial(res)))
		{
			/* The 64-bit bank has its own codes for -Infinity / Infinity / NaN. */
			idst[row] = DecimalNarrowTo64(res);
		}
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(res)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			idst[row] = static_cast<int64_t>(WideIntLow64(res));
		}
		out_v->set_valid(row);
	});
}

inline double
DecimalWideToDouble(NumericWideInt w, int8_t scale, bool to_real)
{
	if (IsDecimalSpecial(w))
	{
		if (IsDecimalNaN(w))
			return std::numeric_limits<double>::quiet_NaN();
		return (w > WideIntFromInt64(0)) ? std::numeric_limits<double>::infinity()
										  : -std::numeric_limits<double>::infinity();
	}
	if (scale >= 0 && scale <= 15 && WideIntFitsInt64(w))
	{
		int64_t p10 = 1;
		Pow10Int64(scale, p10);
		double d = static_cast<double>(static_cast<int64_t>(w)) / static_cast<double>(p10);
		if (to_real)
		{
			const float f = static_cast<float>(d);
			if (Float32IsNonFiniteBits(f))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "type real out of range");
			return static_cast<double>(f);
		}
		return d;
	}
	const std::string s = FormatWideIntDecimal(w, scale);
	double d = std::strtod(s.c_str(), nullptr);
	if (DoubleIsNonFiniteBits(d))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "float out of range");
	if (to_real)
	{
		const float f = static_cast<float>(d);
		if (Float32IsNonFiniteBits(f))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "type real out of range");
		return static_cast<double>(f);
	}
	return d;
}

void
CastDecToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int8_t scale = in_op.type.scale;
	const bool to_real = (step.out.BankType() == PhysicalType::FLOAT32 || step.out.type.id == LogicalTypeId::REAL);
	const bool out_f32 = (step.out.BankType() == PhysicalType::FLOAT32);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, step.out.BankType());
			return;
		}
		const double d = DecimalWideToDouble(ReadWideFromOperand(arena, in_op, 0), scale, to_real);
		if (out_f32)
			arena.SetFloat32Constant(step.out.slot, static_cast<float>(d), false);
		else
			arena.SetDoubleConstant(step.out.slot, d, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	float *op_f32 = out_f32 ? arena.EnsureFloat32Slot(step.out.slot) : nullptr;
	double *op_f64 = out_f32 ? nullptr : arena.EnsureDoubleSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const double d = DecimalWideToDouble(ReadWideFromOperand(arena, in_op, row), scale, to_real);
		if (out_f32)
			op_f32[row] = static_cast<float>(d);
		else
			op_f64[row] = d;
		out_v->set_valid(row);
	});
}

inline NumericWideInt
DoubleToDecimalWide(double d, int8_t target_scale, bool is_real)
{
	/* PostgreSQL: 'NaN'::float8::numeric is NaN, 'inf'::float8::numeric is Infinity. */
	if (DoubleIsNonFiniteBits(d))
	{
		if (std::isnan(d))
			return kDecimalNaN;
		return (d > 0.0) ? kDecimalInfinity : kDecimalNegInfinity;
	}
	char buf[64];
	std::snprintf(buf, sizeof(buf), "%.*g", is_real ? FLT_DIG : DBL_DIG, d);
	int8_t out_scale = 0;
	int64_t i64 = 0;
	NumericWideInt w = WideIntFromInt64(0);
	bool is_wide = false;
	if (!ParseDecimalStringScaled(std::string(buf), target_scale, false, out_scale, i64, w, is_wide))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "float to decimal conversion overflow");
	const NumericWideInt result = is_wide ? w : WideIntFromInt64(i64);
	CheckDecimalFitsBank128(result);
	return result;
}

void
CastFloatToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_f32 = (in_op.BankType() == PhysicalType::FLOAT32);
	const bool is_real = in_f32 || (in_op.type.id == LogicalTypeId::REAL);
	const int8_t to_scale = step.out.type.scale;
	const uint8_t typmod_prec = step.bind_data.AsNumericTypmodPrecision();
	const bool check_prec = (typmod_prec >= 1 && typmod_prec <= 38);
	const NumericWideInt prec_limit = check_prec ? Pow10WideInt(typmod_prec) : WideIntFromInt64(0);
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	auto exec_typed = [&](const auto &in) {
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
		{
			if (in.is_const_null)
			{
				arena.SetNullConstant(step.out.slot, out_bank);
				return;
			}
			const NumericWideInt w = DoubleToDecimalWide(static_cast<double>(in.const_val), to_scale, is_real);
			CheckDecimalTypmodPrecision(w, check_prec, prec_limit);
			if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
				NoteDecimalSpecialProduced(ctx);
			WriteDecResultChecked(arena, step.out, w, true);
			return;
		}
		arena.ClearConstant(step.out.slot);
		EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
		const auto *ip = in.data;
		const EvalValidityMask *in_v = in.validity;
		NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
		int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);
		bool saw_special = false;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
			{
				out_v->set_null(row);
				return;
			}
			const double d = static_cast<double>(in.is_const ? in.const_val : ip[row]);
			const NumericWideInt w = DoubleToDecimalWide(d, to_scale, is_real);
			CheckDecimalTypmodPrecision(w, check_prec, prec_limit);
			if (out_is_128)
			{
				wdst[row] = w;
			}
			else
			{
				if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
					idst[row] = DecimalNarrowTo64(w);
				else
				{
					if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
						throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
					idst[row] = static_cast<int64_t>(WideIntLow64(w));
				}
			}
			saw_special |= IsDecimalSpecial(w);
			out_v->set_valid(row);
		});
		arena.SetDecimalMayHaveSpecial(step.out.slot, saw_special);
		if (saw_special)
			NoteDecimalSpecialProduced(ctx);
	};

	if (in_f32)
		exec_typed(ExtractInputView<float>(arena, in_op, batch.physical_count));
	else
		exec_typed(ExtractInputView<double>(arena, in_op, batch.physical_count));
}

}  // namespace

namespace detail {

void
RegisterCastDecimalKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kCastIntToDec, "cast.int_to_dec", CastIntToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToInt, "cast.dec_to_int", CastDecToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToDec, "cast.dec_to_dec", CastDecToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToFloat, "cast.dec_to_float", CastDecToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToDec, "cast.float_to_dec", CastFloatToDecFn, kPureThrow);
}

}  // namespace detail

}  // namespace yaap::core::kernels
