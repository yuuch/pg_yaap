#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace yaap::core::kernels {

namespace {

inline bool
DoubleIsNonFiniteBits(double d) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	return (bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL;
}

inline NumericWideInt
ReadWideFromOperand(const EvalBatchArena &arena, const StepOperand &op, uint16_t row)
{
	if (arena.IsConstant(op.slot))
	{
		if (arena.ConstantIsWide128(op.slot))
			return arena.ConstantWide128(op.slot);
		if (op.bank == BatchVectorBank::INT32)
			return WideIntFromInt64(static_cast<int64_t>(arena.ConstantInt32(op.slot)));
		return WideIntFromInt64(arena.ConstantInt64(op.slot));
	}
	if (op.bank == BatchVectorBank::INT64 && arena.HasWide128(op.slot))
		return arena.GetWide128(op.slot, row);
	return WideIntFromInt64(ReadIntFromOperandRow(arena, op, row));
}

inline void
WriteIntOperand(EvalBatchArena &arena, const StepOperand &out, uint16_t row, int64_t val)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.EnsureInt32Slot(out.slot)[row] = static_cast<int32_t>(val);
	else
		arena.EnsureInt64Slot(out.slot)[row] = val;
}

inline void
EmitIntConstOperand(EvalBatchArena &arena, const StepOperand &out, int64_t val, bool is_null)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null);
	else
		arena.SetInt64Constant(out.slot, val, is_null);
}

inline int64_t
NarrowOrConvertInt(int64_t v, LogicalTypeId src_id, LogicalTypeId dst_id)
{
	const int64_t logical_v = (src_id == LogicalTypeId::UINTEGER)
		? static_cast<int64_t>(static_cast<uint32_t>(v))
		: v;

	switch (dst_id)
	{
		case LogicalTypeId::BOOLEAN:
			return logical_v != 0 ? 1 : 0;
		case LogicalTypeId::TINYINT:
			if (logical_v < std::numeric_limits<int8_t>::min() ||
				logical_v > std::numeric_limits<int8_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "tinyint out of range");
			return static_cast<int8_t>(logical_v);
		case LogicalTypeId::SMALLINT:
			if (logical_v < std::numeric_limits<int16_t>::min() ||
				logical_v > std::numeric_limits<int16_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
			return static_cast<int16_t>(logical_v);
		case LogicalTypeId::INTEGER:
			if (src_id == LogicalTypeId::UINTEGER)
				return static_cast<int32_t>(static_cast<uint32_t>(logical_v));
			if (logical_v < std::numeric_limits<int32_t>::min() ||
				logical_v > std::numeric_limits<int32_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
			return static_cast<int32_t>(logical_v);
		case LogicalTypeId::UINTEGER:
			return static_cast<int64_t>(static_cast<uint32_t>(logical_v));
		case LogicalTypeId::BIGINT:
		default:
			return logical_v;
	}
}

inline NumericWideInt
RoundHalfAwayDivWide(NumericWideInt v, int scale_diff)
{
	if (scale_diff <= 0)
		return v;
	if (scale_diff > 38)
		return WideIntFromInt64(0);
	const NumericWideInt div = Pow10WideInt(scale_diff);
#if defined(__SIZEOF_INT128__)
	const bool neg = v < 0;
	unsigned __int128 mag = neg
		? static_cast<unsigned __int128>(-(v + static_cast<NumericWideInt>(1))) + 1u
		: static_cast<unsigned __int128>(v);
	const unsigned __int128 udiv = static_cast<unsigned __int128>(div);
	const unsigned __int128 q = (mag + (udiv >> 1)) / udiv;
	if (neg)
		return -static_cast<NumericWideInt>(q);
	return static_cast<NumericWideInt>(q);
#else
	const NumericWideInt half = div / WideIntFromInt64(2);
	return (v >= WideIntFromInt64(0)) ? ((v + half) / div) : -((-v + half) / div);
#endif
}

inline NumericWideInt
RescaleWideChecked(NumericWideInt v, int8_t from_scale, int8_t to_scale)
{
	if (from_scale == to_scale)
		return v;
	if (to_scale < from_scale)
		return RoundHalfAwayDivWide(v, from_scale - to_scale);
	const int delta = to_scale - from_scale;
	if (delta > 38)
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric scale overflow");
	const NumericWideInt factor = Pow10WideInt(delta);
#if defined(__SIZEOF_INT128__)
	NumericWideInt res = 0;
	if (__builtin_mul_overflow(v, factor, &res))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow");
	return res;
#else
	return v * factor;
#endif
}

/* -------------------------------------------------------------------------
 * Cast Kernels
 * ------------------------------------------------------------------------- */

class CastIntToIntKernel final : public NativeScalarFunction {
public:
	CastIntToIntKernel()
		: NativeScalarFunction(NativeKernelId::kCastIntToInt,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				EmitIntConstOperand(arena, step.out, 0, true);
				return;
			}
			const int64_t v = ReadIntFromOperandRow(arena, in_op, 0);
			EmitIntConstOperand(
				arena, step.out, NarrowOrConvertInt(v, in_op.type.id, step.out.type.id), false);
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
			step.out.type.id == LogicalTypeId::BIGINT &&
			in_op.bank == BatchVectorBank::INT32 &&
			step.out.bank == BatchVectorBank::INT64 &&
			in_op.type.id != LogicalTypeId::UINTEGER)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
			int64_t *__restrict op = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t i = 0; i < count; ++i)
				op[i] = static_cast<int64_t>(ip[i]);
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t v = ReadIntFromOperandRow(arena, in_op, row);
			WriteIntOperand(arena, step.out, row, NarrowOrConvertInt(v, in_op.type.id, step.out.type.id));
			out_nulls[row] = 0;
		});
	}
};

class CastIntToDecKernel final : public NativeScalarFunction {
public:
	CastIntToDecKernel()
		: NativeScalarFunction(NativeKernelId::kCastIntToDec,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t to_scale = step.out.type.scale;

		auto convert = [&](int64_t v) -> NumericWideInt {
			const NumericWideInt w = (in_op.type.id == LogicalTypeId::UINTEGER)
				? WideIntFromInt64(static_cast<int64_t>(static_cast<uint32_t>(v)))
				: WideIntFromInt64(v);
			return RescaleWideChecked(w, 0, to_scale);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const NumericWideInt res = convert(ReadIntFromOperandRow(arena, in_op, 0));
			if (WideIntFitsInt64(res))
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(res), false);
			else
				arena.SetWide128Constant(step.out.slot, res, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		int64_t factor = 1;
		if (batch.IsDenseFlat(ctx) && !in_const &&
			in_op.type.id != LogicalTypeId::UINTEGER &&
			in_op.bank == BatchVectorBank::INT32 &&
			step.out.bank == BatchVectorBank::INT64 &&
			Pow10Int64(to_scale, factor) && to_scale <= 9)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
			int64_t *__restrict op = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t i = 0; i < count; ++i)
				op[i] = static_cast<int64_t>(ip[i]) * factor;
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const NumericWideInt res = convert(ReadIntFromOperandRow(arena, in_op, row));
			StoreWideOrInt64(arena, step.out.slot, row, res);
			out_nulls[row] = 0;
		});
	}
};

class CastDecToIntKernel final : public NativeScalarFunction {
public:
	CastDecToIntKernel()
		: NativeScalarFunction(NativeKernelId::kCastDecToInt,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t from_scale = in_op.type.scale;

		auto convert = [&](NumericWideInt w) -> int64_t {
			const NumericWideInt rounded = RoundHalfAwayDivWide(w, from_scale);
			if (!WideIntFitsInt64(rounded))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric out of integer range");
			return NarrowOrConvertInt(
				static_cast<int64_t>(rounded), LogicalTypeId::BIGINT, step.out.type.id);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				EmitIntConstOperand(arena, step.out, 0, true);
				return;
			}
			EmitIntConstOperand(arena, step.out, convert(ReadWideFromOperand(arena, in_op, 0)), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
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
			WriteIntOperand(arena, step.out, row, convert(ReadWideFromOperand(arena, in_op, row)));
			out_nulls[row] = 0;
		});
	}
};

class CastDecToDecKernel final : public NativeScalarFunction {
public:
	CastDecToDecKernel()
		: NativeScalarFunction(NativeKernelId::kCastDecToDec,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t from_scale = in_op.type.scale;
		const int8_t to_scale = step.out.type.scale;

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const NumericWideInt res = RescaleWideChecked(
				ReadWideFromOperand(arena, in_op, 0), from_scale, to_scale);
			if (WideIntFitsInt64(res))
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(res), false);
			else
				arena.SetWide128Constant(step.out.slot, res, false);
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
			const NumericWideInt res = RescaleWideChecked(
				ReadWideFromOperand(arena, in_op, row), from_scale, to_scale);
			StoreWideOrInt64(arena, step.out.slot, row, res);
			out_nulls[row] = 0;
		});
	}
};

class CastIntToFloatKernel final : public NativeScalarFunction {
public:
	CastIntToFloatKernel()
		: NativeScalarFunction(NativeKernelId::kCastIntToFloat,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const bool to_real = (step.out.type.id == LogicalTypeId::REAL);

		auto conv = [&](int64_t raw) -> double {
			const double d = (in_op.type.id == LogicalTypeId::UINTEGER)
				? static_cast<double>(static_cast<uint32_t>(raw))
				: static_cast<double>(raw);
			return to_real ? static_cast<double>(static_cast<float>(d)) : d;
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			arena.SetDoubleConstant(step.out.slot, conv(ReadIntFromOperandRow(arena, in_op, 0)), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);

		if (batch.IsDenseFlat(ctx) && !in_const && in_op.type.id != LogicalTypeId::UINTEGER && !to_real)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			if (in_op.bank == BatchVectorBank::INT32)
			{
				const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
				for (uint16_t i = 0; i < count; ++i)
					out_ptr[i] = static_cast<double>(ip[i]);
			}
			else
			{
				const int64_t *__restrict ip = arena.EnsureInt64Slot(in_op.slot);
				for (uint16_t i = 0; i < count; ++i)
					out_ptr[i] = static_cast<double>(ip[i]);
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
			out_ptr[row] = conv(ReadIntFromOperandRow(arena, in_op, row));
			out_nulls[row] = 0;
		});
	}
};

class CastFloatToIntKernel final : public NativeScalarFunction {
public:
	CastFloatToIntKernel()
		: NativeScalarFunction(NativeKernelId::kCastFloatToInt,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		auto conv = [&](double d) -> int64_t {
			if (DoubleIsNonFiniteBits(d))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
			const double r = std::nearbyint(d);
			/* 9223372036854775808.0 == 2^63 is the first float >= INT64_MAX+1 */
			if (r >= 9223372036854775808.0 || r < -9223372036854775808.0)
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
			return NarrowOrConvertInt(static_cast<int64_t>(r), LogicalTypeId::BIGINT, step.out.type.id);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				EmitIntConstOperand(arena, step.out, 0, true);
				return;
			}
			EmitIntConstOperand(arena, step.out, conv(arena.ConstantDouble(in_op.slot)), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const double *in_ptr = in_const ? nullptr : arena.EnsureDoubleSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const double d = in_const ? arena.ConstantDouble(in_op.slot) : in_ptr[row];
			WriteIntOperand(arena, step.out, row, conv(d));
			out_nulls[row] = 0;
		});
	}
};

class CastFloatToFloatKernel final : public NativeScalarFunction {
public:
	CastFloatToFloatKernel()
		: NativeScalarFunction(NativeKernelId::kCastFloatToFloat,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const bool to_real = (step.out.type.id == LogicalTypeId::REAL);

		auto conv = [&](double d) -> double {
			if (!to_real)
				return d;
			const bool was_finite = !DoubleIsNonFiniteBits(d);
			const float f = static_cast<float>(d);
			const double out = static_cast<double>(f);
			if (was_finite && DoubleIsNonFiniteBits(out))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "type real out of range");
			return out;
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			arena.SetDoubleConstant(step.out.slot, conv(arena.ConstantDouble(in_op.slot)), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const double *in_ptr = in_const ? nullptr : arena.EnsureDoubleSlot(in_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			out_ptr[row] = conv(in_const ? arena.ConstantDouble(in_op.slot) : in_ptr[row]);
			out_nulls[row] = 0;
		});
	}
};

inline double
DecimalWideToDouble(NumericWideInt w, int8_t scale, bool to_real)
{
	if (scale >= 0 && scale <= 15 && WideIntFitsInt64(w))
	{
		int64_t p10 = 1;
		Pow10Int64(scale, p10);
		double d = static_cast<double>(static_cast<int64_t>(w)) / static_cast<double>(p10);
		if (to_real)
			return static_cast<double>(static_cast<float>(d));
		return d;
	}
	const std::string s = FormatWideIntDecimal(w, scale);
	double d = std::strtod(s.c_str(), nullptr);
	if (DoubleIsNonFiniteBits(d))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "float out of range");
	if (to_real)
	{
		const float f = static_cast<float>(d);
		const double df = static_cast<double>(f);
		if (DoubleIsNonFiniteBits(df))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "real out of range");
		return df;
	}
	return d;
}

class CastDecToFloatKernel final : public NativeScalarFunction {
public:
	CastDecToFloatKernel()
		: NativeScalarFunction(NativeKernelId::kCastDecToFloat,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t scale = in_op.type.scale;
		const bool to_real = (step.out.type.id == LogicalTypeId::REAL);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			arena.SetDoubleConstant(
				step.out.slot,
				DecimalWideToDouble(ReadWideFromOperand(arena, in_op, 0), scale, to_real),
				false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			out_ptr[row] = DecimalWideToDouble(ReadWideFromOperand(arena, in_op, row), scale, to_real);
			out_nulls[row] = 0;
		});
	}
};

inline NumericWideInt
DoubleToDecimalWide(double d, int8_t target_scale)
{
	if (DoubleIsNonFiniteBits(d))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "cannot cast non-finite float to decimal");
	char buf[64];
	std::snprintf(buf, sizeof(buf), "%.17g", d);
	int8_t out_scale = 0;
	int64_t i64 = 0;
	NumericWideInt w = WideIntFromInt64(0);
	bool is_wide = false;
	if (!ParseDecimalStringScaled(std::string(buf), target_scale, false, out_scale, i64, w, is_wide))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "float to decimal conversion overflow");
	return is_wide ? w : WideIntFromInt64(i64);
}

class CastFloatToDecKernel final : public NativeScalarFunction {
public:
	CastFloatToDecKernel()
		: NativeScalarFunction(NativeKernelId::kCastFloatToDec,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t to_scale = step.out.type.scale;

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const NumericWideInt w = DoubleToDecimalWide(arena.ConstantDouble(in_op.slot), to_scale);
			if (WideIntFitsInt64(w))
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(w), false);
			else
				arena.SetWide128Constant(step.out.slot, w, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const double *in_ptr = in_const ? nullptr : arena.EnsureDoubleSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const double d = in_const ? arena.ConstantDouble(in_op.slot) : in_ptr[row];
			StoreWideOrInt64(arena, step.out.slot, row, DoubleToDecimalWide(d, to_scale));
			out_nulls[row] = 0;
		});
	}
};

class CastIntToStrKernel final : public NativeScalarFunction {
public:
	CastIntToStrKernel()
		: NativeScalarFunction(NativeKernelId::kCastIntToStr,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		auto format_int = [&](int64_t raw, char (&buf)[32]) -> uint32_t {
			if (in_op.type.id == LogicalTypeId::UINTEGER)
			{
				auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), static_cast<uint32_t>(raw));
				(void) ec;
				return static_cast<uint32_t>(ptr - buf);
			}
			auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), raw);
			(void) ec;
			return static_cast<uint32_t>(ptr - buf);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			char buf[32];
			const uint32_t n = format_int(ReadIntFromOperandRow(arena, in_op, 0), buf);
			arena.SetStringConstant(step.out.slot, buf, n, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			char buf[32];
			const uint32_t n = format_int(ReadIntFromOperandRow(arena, in_op, row), buf);
			out_ptr[row] = arena.StoreStringBytes(buf, n);
			out_nulls[row] = 0;
		});
	}
};

class CastDecToStrKernel final : public NativeScalarFunction {
public:
	CastDecToStrKernel()
		: NativeScalarFunction(NativeKernelId::kCastDecToStr,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int scale = in_op.type.scale;

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, 0), scale);
			arena.SetStringConstant(step.out.slot, s.data(), static_cast<uint32_t>(s.size()), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, row), scale);
			out_ptr[row] = arena.StoreStringBytes(s.data(), static_cast<uint32_t>(s.size()));
			out_nulls[row] = 0;
		});
	}
};

inline uint32_t
FormatFloatPg(double d, bool is_real, char (&buf)[64]) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	if ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL)
	{
		if ((bits & 0x000FFFFFFFFFFFFFULL) != 0)
		{
			std::memcpy(buf, "NaN", 3);
			return 3;
		}
		if ((bits >> 63) != 0)
		{
			std::memcpy(buf, "-Infinity", 9);
			return 9;
		}
		std::memcpy(buf, "Infinity", 8);
		return 8;
	}
	/* Normalize -0.0 -> 0 for clean PostgreSQL output if sign bit set on zero */
	if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0)
		d = 0.0;
	const int n = std::snprintf(buf, sizeof(buf), is_real ? "%.7g" : "%.15g", d);
	return n > 0 ? static_cast<uint32_t>(n) : 0;
}

class CastFloatToStrKernel final : public NativeScalarFunction {
public:
	CastFloatToStrKernel()
		: NativeScalarFunction(NativeKernelId::kCastFloatToStr,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const bool is_real = (in_op.type.id == LogicalTypeId::REAL);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			char buf[64];
			const uint32_t n = FormatFloatPg(arena.ConstantDouble(in_op.slot), is_real, buf);
			arena.SetStringConstant(step.out.slot, buf, n, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const double *in_ptr = in_const ? nullptr : arena.EnsureDoubleSlot(in_op.slot);
		EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			char buf[64];
			const double d = in_const ? arena.ConstantDouble(in_op.slot) : in_ptr[row];
			const uint32_t n = FormatFloatPg(d, is_real, buf);
			out_ptr[row] = arena.StoreStringBytes(buf, n);
			out_nulls[row] = 0;
		});
	}
};

class CastBoolToStrKernel final : public NativeScalarFunction {
public:
	CastBoolToStrKernel()
		: NativeScalarFunction(NativeKernelId::kCastBoolToStr,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const bool short_tf = (step.op_param == 1);
		const char *true_s = short_tf ? "t" : "true";
		const uint32_t true_n = short_tf ? 1u : 4u;
		const char *false_s = short_tf ? "f" : "false";
		const uint32_t false_n = short_tf ? 1u : 5u;

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const bool b = (ReadIntFromOperandRow(arena, in_op, 0) != 0);
			arena.SetStringConstant(step.out.slot, b ? true_s : false_s, b ? true_n : false_n, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const bool b = (ReadIntFromOperandRow(arena, in_op, row) != 0);
			out_ptr[row] = arena.StoreStringBytes(b ? true_s : false_s, b ? true_n : false_n);
			out_nulls[row] = 0;
		});
	}
};

class CastDateToTimestampKernel final : public NativeScalarFunction {
public:
	CastDateToTimestampKernel()
		: NativeScalarFunction(NativeKernelId::kCastDateToTimestamp,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		static constexpr int64_t kUsecPerDay = 86400000000LL;
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		auto conv = [](int32_t d) -> int64_t {
			int64_t out = 0;
			if (__builtin_mul_overflow(static_cast<int64_t>(d), kUsecPerDay, &out))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "timestamp out of range");
			return out;
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			arena.SetInt64Constant(
				step.out.slot, conv(static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, 0))), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		if (batch.IsDenseFlat(ctx) && !in_const &&
			in_op.bank == BatchVectorBank::INT32 && step.out.bank == BatchVectorBank::INT64)
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNulls(out_nulls, in_nulls, count);
			const int32_t *__restrict dp = arena.EnsureInt32Slot(in_op.slot);
			int64_t *__restrict tp = arena.EnsureInt64Slot(step.out.slot);
			for (uint16_t i = 0; i < count; ++i)
				tp[i] = static_cast<int64_t>(dp[i]) * kUsecPerDay;
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int32_t d = static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, row));
			arena.EnsureInt64Slot(step.out.slot)[row] = conv(d);
			out_nulls[row] = 0;
		});
	}
};

class CastTimestampToDateKernel final : public NativeScalarFunction {
public:
	CastTimestampToDateKernel()
		: NativeScalarFunction(NativeKernelId::kCastTimestampToDate,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		static constexpr int64_t kUsecPerDay = 86400000000LL;
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		auto conv = [](int64_t ts) -> int32_t {
			int64_t days = ts / kUsecPerDay;
			if (ts < 0 && (ts % kUsecPerDay) != 0)
				--days;
			return static_cast<int32_t>(days);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				EmitIntConstOperand(arena, step.out, 0, true);
				return;
			}
			EmitIntConstOperand(arena, step.out, conv(ReadIntFromOperandRow(arena, in_op, 0)), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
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
			WriteIntOperand(arena, step.out, row, conv(ReadIntFromOperandRow(arena, in_op, row)));
			out_nulls[row] = 0;
		});
	}
};

inline bool
EqualsIgnoreCaseAscii(const char *p, size_t n, const char *lit) noexcept
{
	const size_t ln = std::strlen(lit);
	if (n != ln)
		return false;
	for (size_t i = 0; i < n; ++i)
	{
		unsigned char a = static_cast<unsigned char>(p[i]);
		if (a >= 'A' && a <= 'Z')
			a = static_cast<unsigned char>(a + ('a' - 'A'));
		if (a != static_cast<unsigned char>(lit[i]))
			return false;
	}
	return true;
}

inline int64_t
ParseStringToTargetInt(const char *data, uint32_t len, LogicalTypeId dst_id)
{
	if (data == nullptr)
		data = "";
	size_t b = 0;
	size_t e = len;
	while (b < e && std::isspace(static_cast<unsigned char>(data[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(data[e - 1])))
		--e;
	if (b == e)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION, "invalid empty integer string");

	if (dst_id == LogicalTypeId::BOOLEAN)
	{
		const size_t n = e - b;
		const char *p = data + b;
		if (EqualsIgnoreCaseAscii(p, n, "t") || EqualsIgnoreCaseAscii(p, n, "true") ||
			EqualsIgnoreCaseAscii(p, n, "y") || EqualsIgnoreCaseAscii(p, n, "yes") ||
			EqualsIgnoreCaseAscii(p, n, "on") || EqualsIgnoreCaseAscii(p, n, "1"))
			return 1;
		if (EqualsIgnoreCaseAscii(p, n, "f") || EqualsIgnoreCaseAscii(p, n, "false") ||
			EqualsIgnoreCaseAscii(p, n, "n") || EqualsIgnoreCaseAscii(p, n, "no") ||
			EqualsIgnoreCaseAscii(p, n, "off") || EqualsIgnoreCaseAscii(p, n, "0"))
			return 0;
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							"invalid input syntax for type boolean: \"" + std::string(p, n) + "\"");
	}

	if (dst_id == LogicalTypeId::UINTEGER)
	{
		/* PostgreSQL oid syntax allows leading optional digits; use strtoul behavior on 32-bit unsigned */
		if (data[b] == '+')
			++b;
		if (b == e || !std::isdigit(static_cast<unsigned char>(data[b])))
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for integer");
		uint64_t val = 0;
		for (size_t i = b; i < e; ++i)
		{
			unsigned char ch = static_cast<unsigned char>(data[i]);
			if (!std::isdigit(ch))
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									"invalid input syntax for uinteger");
			val = val * 10u + static_cast<uint64_t>(ch - '0');
			if (val > std::numeric_limits<uint32_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of uint32 range");
		}
		return static_cast<int64_t>(static_cast<uint32_t>(val));
	}

	bool neg = false;
	if (data[b] == '-')
	{
		neg = true;
		++b;
	}
	else if (data[b] == '+')
	{
		++b;
	}
	if (b == e)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION, "invalid input syntax for integer");

	uint64_t mag = 0;
	const uint64_t limit = neg
		? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
		: static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
	for (size_t i = b; i < e; ++i)
	{
		unsigned char ch = static_cast<unsigned char>(data[i]);
		if (!std::isdigit(ch))
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type integer: \"" +
									std::string(data, len) + "\"");
		const uint64_t digit = static_cast<uint64_t>(ch - '0');
		if (mag > (limit - digit) / 10ULL)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"value \"" + std::string(data, len) + "\" is out of range for integer");
		mag = mag * 10ULL + digit;
	}
	const int64_t parsed = neg
		? (mag == limit ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(mag))
		: static_cast<int64_t>(mag);
	return NarrowOrConvertInt(parsed, LogicalTypeId::BIGINT, dst_id);
}

class CastStrToIntKernel final : public NativeScalarFunction {
public:
	CastStrToIntKernel()
		: NativeScalarFunction(NativeKernelId::kCastStrToInt,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				EmitIntConstOperand(arena, step.out, 0, true);
				return;
			}
			const EvalStringRef ref = arena.ConstantString(in_op.slot);
			const char *ptr = batch.GetStringPtr(ref);
			EmitIntConstOperand(
				arena, step.out, ParseStringToTargetInt(ptr, ref.len, step.out.type.id), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_ptr = in_const ? nullptr : arena.EnsureStringSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef ref = in_const ? arena.ConstantString(in_op.slot) : in_ptr[row];
			const char *ptr = batch.GetStringPtr(ref);
			WriteIntOperand(
				arena, step.out, row, ParseStringToTargetInt(ptr, ref.len, step.out.type.id));
			out_nulls[row] = 0;
		});
	}
};

class CastStrToDecKernel final : public NativeScalarFunction {
public:
	CastStrToDecKernel()
		: NativeScalarFunction(NativeKernelId::kCastStrToDec,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const int8_t to_scale = step.out.type.scale;

		auto parse_dec = [&](const char *ptr, uint32_t len) -> NumericWideInt {
			if (ptr == nullptr)
				ptr = "";
			int8_t out_scale = 0;
			int64_t i64 = 0;
			NumericWideInt w = WideIntFromInt64(0);
			bool is_wide = false;
			if (!ParseDecimalStringScaled(std::string(ptr, len), to_scale, false, out_scale, i64, w, is_wide))
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									"invalid input syntax for type numeric: \"" +
										std::string(ptr, len) + "\"");
			return is_wide ? w : WideIntFromInt64(i64);
		};

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const EvalStringRef ref = arena.ConstantString(in_op.slot);
			const NumericWideInt w = parse_dec(batch.GetStringPtr(ref), ref.len);
			if (WideIntFitsInt64(w))
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(w), false);
			else
				arena.SetWide128Constant(step.out.slot, w, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_ptr = in_const ? nullptr : arena.EnsureStringSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef ref = in_const ? arena.ConstantString(in_op.slot) : in_ptr[row];
			StoreWideOrInt64(arena, step.out.slot, row, parse_dec(batch.GetStringPtr(ref), ref.len));
			out_nulls[row] = 0;
		});
	}
};

inline double
MakeDoubleFromBits(uint64_t bits) noexcept
{
	double d = 0.0;
	std::memcpy(&d, &bits, sizeof(d));
	return d;
}

inline double
ParseStringToFloat(const char *data, uint32_t len, bool to_real)
{
	if (data == nullptr)
		data = "";
	size_t b = 0;
	size_t e = len;
	while (b < e && std::isspace(static_cast<unsigned char>(data[b])))
		++b;
	while (e > b && std::isspace(static_cast<unsigned char>(data[e - 1])))
		--e;
	if (b == e)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION, "invalid input syntax for float");

	const size_t n = e - b;
	const char *p = data + b;
	if (EqualsIgnoreCaseAscii(p, n, "nan"))
		return MakeDoubleFromBits(0x7FF8000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "inf") || EqualsIgnoreCaseAscii(p, n, "+inf") ||
		EqualsIgnoreCaseAscii(p, n, "infinity") || EqualsIgnoreCaseAscii(p, n, "+infinity"))
		return MakeDoubleFromBits(0x7FF0000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "-inf") || EqualsIgnoreCaseAscii(p, n, "-infinity"))
		return MakeDoubleFromBits(0xFFF0000000000000ULL);

	std::string tmp(p, n);
	errno = 0;
	char *endptr = nullptr;
	const double val = std::strtod(tmp.c_str(), &endptr);
	if (endptr == tmp.c_str() || *endptr != '\0')
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							"invalid input syntax for type double precision: \"" + tmp + "\"");
	if (errno == ERANGE && DoubleIsNonFiniteBits(val))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"\"" + tmp + "\" is out of range for double precision");
	if (to_real)
	{
		const float f = static_cast<float>(val);
		const double df = static_cast<double>(f);
		if (!DoubleIsNonFiniteBits(val) && DoubleIsNonFiniteBits(df))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"\"" + tmp + "\" is out of range for real");
		return df;
	}
	return val;
}

class CastStrToFloatKernel final : public NativeScalarFunction {
public:
	CastStrToFloatKernel()
		: NativeScalarFunction(NativeKernelId::kCastStrToFloat,
							   FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);
		const bool to_real = (step.out.type.id == LogicalTypeId::REAL);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			const EvalStringRef ref = arena.ConstantString(in_op.slot);
			arena.SetDoubleConstant(
				step.out.slot, ParseStringToFloat(batch.GetStringPtr(ref), ref.len, to_real), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_ptr = in_const ? nullptr : arena.EnsureStringSlot(in_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef ref = in_const ? arena.ConstantString(in_op.slot) : in_ptr[row];
			out_ptr[row] = ParseStringToFloat(batch.GetStringPtr(ref), ref.len, to_real);
			out_nulls[row] = 0;
		});
	}
};

class CastBpcharTrimKernel final : public NativeScalarFunction {
public:
	CastBpcharTrimKernel()
		: NativeScalarFunction(NativeKernelId::kCastBpcharTrim,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			const EvalStringRef ref = arena.ConstantString(in_op.slot);
			const char *ptr = batch.GetStringPtr(ref);
			const uint32_t tlen = TrimTrailingSpacesLen(ptr, ref.len);
			arena.SetStringConstant(step.out.slot, ptr, tlen, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!in_const)
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		const EvalStringRef *in_ptr = in_const ? nullptr : arena.EnsureStringSlot(in_op.slot);
		EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const EvalStringRef ref = in_const ? arena.ConstantString(in_op.slot) : in_ptr[row];
			const char *ptr = batch.GetStringPtr(ref);
			const uint32_t tlen = TrimTrailingSpacesLen(ptr, ref.len);
			out_ptr[row] = arena.StoreStringBytes(ptr, tlen);
			out_nulls[row] = 0;
		});
	}
};

class CastReinterpretKernel final : public NativeScalarFunction {
public:
	CastReinterpretKernel()
		: NativeScalarFunction(NativeKernelId::kCastReinterpret,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (in_op.bank == step.out.bank)
			{
				arena.CopyConstantSlot(step.out.slot, in_op.slot);
				return;
			}
			if (arena.ConstantIsNull(in_op.slot))
			{
				switch (step.out.bank)
				{
					case BatchVectorBank::INT32: arena.SetInt32Constant(step.out.slot, 0, true); break;
					case BatchVectorBank::INT64: arena.SetInt64Constant(step.out.slot, 0, true); break;
					case BatchVectorBank::DOUBLE: arena.SetDoubleConstant(step.out.slot, 0.0, true); break;
					case BatchVectorBank::STRING: arena.SetStringConstant(step.out.slot, "", 0, true); break;
				}
				return;
			}
			if (step.out.bank == BatchVectorBank::INT32 || step.out.bank == BatchVectorBank::INT64)
			{
				EmitIntConstOperand(arena, step.out, ReadIntFromOperandRow(arena, in_op, 0), false);
				return;
			}
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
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
			switch (step.out.bank)
			{
				case BatchVectorBank::INT32:
				case BatchVectorBank::INT64:
					if (in_op.bank == BatchVectorBank::INT64 && arena.HasWide128(in_op.slot))
						StoreWideOrInt64(arena, step.out.slot, row, ReadWideFromOperand(arena, in_op, row));
					else
						WriteIntOperand(arena, step.out, row, ReadIntFromOperandRow(arena, in_op, row));
					break;
				case BatchVectorBank::DOUBLE:
					arena.EnsureDoubleSlot(step.out.slot)[row] = in_const
						? arena.ConstantDouble(in_op.slot)
						: arena.EnsureDoubleSlot(in_op.slot)[row];
					break;
				case BatchVectorBank::STRING:
				{
					const EvalStringRef ref = in_const
						? arena.ConstantString(in_op.slot)
						: arena.EnsureStringSlot(in_op.slot)[row];
					const char *ptr = batch.GetStringPtr(ref);
					arena.EnsureStringSlot(step.out.slot)[row] = arena.StoreStringBytes(ptr, ref.len);
					break;
				}
			}
			out_nulls[row] = 0;
		});
	}
};

}  // namespace

void
RegisterCastKernels(const RegisterKernelFn &reg)
{
	auto i2i = std::make_shared<CastIntToIntKernel>();
	auto i2d = std::make_shared<CastIntToDecKernel>();
	auto d2i = std::make_shared<CastDecToIntKernel>();
	auto d2d = std::make_shared<CastDecToDecKernel>();
	auto i2f = std::make_shared<CastIntToFloatKernel>();
	auto f2i = std::make_shared<CastFloatToIntKernel>();
	auto f2f = std::make_shared<CastFloatToFloatKernel>();
	auto d2f = std::make_shared<CastDecToFloatKernel>();
	auto f2d = std::make_shared<CastFloatToDecKernel>();
	auto i2s = std::make_shared<CastIntToStrKernel>();
	auto d2s = std::make_shared<CastDecToStrKernel>();
	auto f2s = std::make_shared<CastFloatToStrKernel>();
	auto b2s = std::make_shared<CastBoolToStrKernel>();
	auto dt2ts = std::make_shared<CastDateToTimestampKernel>();
	auto ts2dt = std::make_shared<CastTimestampToDateKernel>();
	auto s2i = std::make_shared<CastStrToIntKernel>();
	auto s2d = std::make_shared<CastStrToDecKernel>();
	auto s2f = std::make_shared<CastStrToFloatKernel>();
	auto bptrim = std::make_shared<CastBpcharTrimKernel>();
	auto reint = std::make_shared<CastReinterpretKernel>();

	const LogicalTypeId int_types[] = {
		LogicalTypeId::BOOLEAN, LogicalTypeId::TINYINT, LogicalTypeId::SMALLINT,
		LogicalTypeId::INTEGER, LogicalTypeId::BIGINT, LogicalTypeId::UINTEGER
	};
	for (LogicalTypeId src : int_types)
	{
		for (LogicalTypeId dst : int_types)
			reg("cast", {src}, dst, i2i, false);
		if (src != LogicalTypeId::BOOLEAN)
		{
			reg("cast", {src}, LogicalTypeId::DECIMAL, i2d, false);
			reg("cast", {src}, LogicalTypeId::REAL, i2f, false);
			reg("cast", {src}, LogicalTypeId::DOUBLE, i2f, false);
			reg("cast", {src}, LogicalTypeId::VARCHAR, i2s, false);
		}
	}

	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::SMALLINT, d2i, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::INTEGER, d2i, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::BIGINT, d2i, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL, d2d, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::REAL, d2f, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::DOUBLE, d2f, false);
	reg("cast", {LogicalTypeId::DECIMAL}, LogicalTypeId::VARCHAR, d2s, false);

	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::SMALLINT, f2i, false);
	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::INTEGER, f2i, false);
	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::BIGINT, f2i, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::SMALLINT, f2i, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::INTEGER, f2i, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::BIGINT, f2i, false);
	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::DOUBLE, f2f, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::REAL, f2f, false);
	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::DECIMAL, f2d, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::DECIMAL, f2d, false);
	reg("cast", {LogicalTypeId::REAL}, LogicalTypeId::VARCHAR, f2s, false);
	reg("cast", {LogicalTypeId::DOUBLE}, LogicalTypeId::VARCHAR, f2s, false);

	reg("cast", {LogicalTypeId::BOOLEAN}, LogicalTypeId::VARCHAR, b2s, false);
	reg("cast", {LogicalTypeId::DATE}, LogicalTypeId::TIMESTAMP, dt2ts, false);
	reg("cast", {LogicalTypeId::TIMESTAMP}, LogicalTypeId::DATE, ts2dt, false);

	reg("cast", {LogicalTypeId::VARCHAR}, LogicalTypeId::INTEGER, s2i, false);
	reg("cast", {LogicalTypeId::VARCHAR}, LogicalTypeId::BIGINT, s2i, false);
	reg("cast", {LogicalTypeId::VARCHAR}, LogicalTypeId::DECIMAL, s2d, false);
	reg("cast", {LogicalTypeId::VARCHAR}, LogicalTypeId::DOUBLE, s2f, false);
	reg("cast", {LogicalTypeId::BPCHAR}, LogicalTypeId::VARCHAR, bptrim, false);
	reg("reinterpret", {LogicalTypeId::EXTERNAL}, LogicalTypeId::EXTERNAL, reint, false);
}

}  // namespace yaap::core::kernels
