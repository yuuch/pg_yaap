#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"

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

/* =========================================================================
 * Scalar Cast Ops for UnaryExecute / UnaryExecuteChecked
 * ========================================================================= */
struct IdentityIntOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline T Apply(T v) noexcept { return v; }
};

struct SignExtI32ToI64Op {
	static constexpr bool kCanThrow = false;
	static inline int64_t Apply(int32_t v) noexcept { return static_cast<int64_t>(v); }
};

struct U32ToI64Op {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int64_t Apply(In v) noexcept
	{
		return static_cast<int64_t>(static_cast<uint32_t>(v));
	}
};

template <bool SrcIsU32>
struct ToU32Op {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int64_t Apply(In v) noexcept
	{
		return static_cast<int64_t>(static_cast<uint32_t>(v));
	}
};

struct CastToBoolOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int32_t Apply(In v) noexcept { return v != 0 ? 1 : 0; }
};

struct CastTruncToI32Op {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int32_t Apply(In v) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(v)); }
};

template <bool SrcIsU32>
struct NarrowToI8Op {
	template <typename In>
	static inline int64_t Logical(In v) noexcept
	{
		return SrcIsU32 ? static_cast<int64_t>(static_cast<uint32_t>(v)) : static_cast<int64_t>(v);
	}
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = Logical(v);
		return lv < std::numeric_limits<int8_t>::min() || lv > std::numeric_limits<int8_t>::max();
	}
	template <typename In>
	static inline int32_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int32_t>(static_cast<int8_t>(Logical(v)));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "tinyint out of range");
	}
};

template <bool SrcIsU32>
struct NarrowToI16Op {
	template <typename In>
	static inline int64_t Logical(In v) noexcept
	{
		return SrcIsU32 ? static_cast<int64_t>(static_cast<uint32_t>(v)) : static_cast<int64_t>(v);
	}
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = Logical(v);
		return lv < std::numeric_limits<int16_t>::min() || lv > std::numeric_limits<int16_t>::max();
	}
	template <typename In>
	static inline int32_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int32_t>(static_cast<int16_t>(Logical(v)));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
	}
};

struct NarrowI64ToI32Op {
	static inline bool WillOverflow(int64_t v) noexcept
	{
		return v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max();
	}
	static inline int32_t ApplyUnchecked(int64_t v) noexcept { return static_cast<int32_t>(v); }
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename In, bool SrcIsU32>
void
ExecuteCastIntToIntTyped(EvalCtx &ctx,
						 EvalBatch &batch,
						 const StepOperand &in_op,
						 const StepOperand &out_op,
						 LogicalTypeId dst_id)
{
	if (out_op.bank == BatchVectorBank::INT32)
	{
		switch (dst_id)
		{
			case LogicalTypeId::BOOLEAN:
				UnaryExecute<CastToBoolOp, In, int32_t>(ctx, batch, in_op, out_op);
				return;
			case LogicalTypeId::TINYINT:
				UnaryExecuteChecked<NarrowToI8Op<SrcIsU32>, In, int32_t>(ctx, batch, in_op, out_op);
				return;
			case LogicalTypeId::SMALLINT:
				UnaryExecuteChecked<NarrowToI16Op<SrcIsU32>, In, int32_t>(ctx, batch, in_op, out_op);
				return;
			case LogicalTypeId::INTEGER:
				if constexpr (SrcIsU32)
					UnaryExecute<CastTruncToI32Op, In, int32_t>(ctx, batch, in_op, out_op);
				else if constexpr (std::is_same_v<In, int32_t>)
					UnaryExecute<IdentityIntOp, int32_t, int32_t>(ctx, batch, in_op, out_op);
				else
					UnaryExecuteChecked<NarrowI64ToI32Op, int64_t, int32_t>(ctx, batch, in_op, out_op);
				return;
			case LogicalTypeId::UINTEGER:
				UnaryExecute<CastTruncToI32Op, In, int32_t>(ctx, batch, in_op, out_op);
				return;
			case LogicalTypeId::BIGINT:
			default:
				if constexpr (SrcIsU32)
					UnaryExecute<U32ToI64Op, In, int32_t>(ctx, batch, in_op, out_op);
				else
					UnaryExecute<IdentityIntOp, In, int32_t>(ctx, batch, in_op, out_op);
				return;
		}
	}
	switch (dst_id)
	{
		case LogicalTypeId::BOOLEAN:
			UnaryExecute<CastToBoolOp, In, int64_t>(ctx, batch, in_op, out_op);
			return;
		case LogicalTypeId::TINYINT:
			UnaryExecuteChecked<NarrowToI8Op<SrcIsU32>, In, int64_t>(ctx, batch, in_op, out_op);
			return;
		case LogicalTypeId::SMALLINT:
			UnaryExecuteChecked<NarrowToI16Op<SrcIsU32>, In, int64_t>(ctx, batch, in_op, out_op);
			return;
		case LogicalTypeId::INTEGER:
			if constexpr (SrcIsU32)
				UnaryExecute<CastTruncToI32Op, In, int64_t>(ctx, batch, in_op, out_op);
			else if constexpr (std::is_same_v<In, int32_t>)
				UnaryExecute<SignExtI32ToI64Op, int32_t, int64_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecuteChecked<NarrowI64ToI32Op, int64_t, int64_t>(ctx, batch, in_op, out_op);
			return;
		case LogicalTypeId::UINTEGER:
			UnaryExecute<ToU32Op<SrcIsU32>, In, int64_t>(ctx, batch, in_op, out_op);
			return;
		case LogicalTypeId::BIGINT:
		default:
			if constexpr (SrcIsU32)
				UnaryExecute<U32ToI64Op, In, int64_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecute<IdentityIntOp, In, int64_t>(ctx, batch, in_op, out_op);
			return;
	}
}

void
CastIntToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool src_u32 = (in_op.type.id == LogicalTypeId::UINTEGER);
	if (in_op.bank == BatchVectorBank::INT32)
	{
		if (src_u32)
			ExecuteCastIntToIntTyped<int32_t, true>(ctx, batch, in_op, step.out, step.out.type.id);
		else
			ExecuteCastIntToIntTyped<int32_t, false>(ctx, batch, in_op, step.out, step.out.type.id);
		return;
	}
	if (src_u32)
		ExecuteCastIntToIntTyped<int64_t, true>(ctx, batch, in_op, step.out, step.out.type.id);
	else
		ExecuteCastIntToIntTyped<int64_t, false>(ctx, batch, in_op, step.out, step.out.type.id);
}

void
CastIntToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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

	const uint16_t count = batch.physical_count;
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, count);

	int64_t factor = 1;
	if (batch.IsDenseFlat(ctx) && !in_const &&
		in_op.type.id != LogicalTypeId::UINTEGER &&
		in_op.bank == BatchVectorBank::INT32 &&
		step.out.bank == BatchVectorBank::INT64 &&
		to_scale >= 0 && to_scale <= 9 &&
		Pow10Int64(to_scale, factor))
	{
		PropagateUnaryNullsKnown(out_nulls, in_nulls, in_has, count);
		const int32_t *__restrict ip = arena.EnsureInt32Slot(in_op.slot);
		int64_t *__restrict op = arena.EnsureInt64Slot(step.out.slot);
		for (uint16_t i = 0; i < count; ++i)
			op[i] = static_cast<int64_t>(ip[i]) * factor;
		return;
	}

	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
	FlatWideWriter writer(arena, step.out.slot, count);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t raw = in_const ? ic : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		writer.Write(row, convert(raw));
		out_nulls[row] = 0;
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const NumericWideInt c_wide = (in_const && !ic_null) ? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);
	const bool use_wide = !in_const && in_op.bank == BatchVectorBank::INT64 && arena.HasWide128(in_op.slot);
	const NumericWideInt *ip_wide = use_wide ? arena.TryWide128Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.TryInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && ip_wide == nullptr && in_op.bank == BatchVectorBank::INT64)
		? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		NumericWideInt w = WideIntFromInt64(0);
		if (in_const)
			w = c_wide;
		else if (ip_wide != nullptr)
			w = ip_wide[row];
		else if (ip32 != nullptr)
			w = WideIntFromInt64(ip32[row]);
		else
			w = WideIntFromInt64(ip64[row]);
		const int64_t res = convert(w);
		if (op32 != nullptr) op32[row] = static_cast<int32_t>(res);
		else op64[row] = res;
		out_nulls[row] = 0;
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
	if (step.out.slot != in_op.slot)
		arena.ClearWide128(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const bool in_is_wide = !in_const && in_op.bank == BatchVectorBank::INT64 && arena.HasWide128(in_op.slot);
	FlatWideWriter writer(arena, step.out.slot, batch.physical_count, in_is_wide);
	const NumericWideInt *ip_wide = in_is_wide ? arena.TryWide128Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.TryInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && ip_wide == nullptr && in_op.bank == BatchVectorBank::INT64)
		? arena.TryInt64Slot(in_op.slot) : nullptr;
	const NumericWideInt c_wide = (in_const && !ic_null) ? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const NumericWideInt src_w = in_const
			? c_wide
			: (ip_wide != nullptr ? ip_wide[row]
			   : (ip32 != nullptr ? WideIntFromInt64(ip32[row])
			      : (ip64 != nullptr ? WideIntFromInt64(ip64[row]) : WideIntFromInt64(0))));
		writer.Write(row, RescaleWideChecked(src_w, from_scale, to_scale));
		out_nulls[row] = 0;
	});
}

template <bool SrcIsU32, bool ToReal>
struct CastIntToFloatOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline double Apply(In v) noexcept
	{
		const double d = SrcIsU32
			? static_cast<double>(static_cast<uint32_t>(v))
			: static_cast<double>(v);
		if constexpr (ToReal)
			return static_cast<double>(static_cast<float>(d));
		else
			return d;
	}
};

void
CastIntToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool to_real = (step.out.type.id == LogicalTypeId::REAL);
	const bool src_u32 = (in_op.type.id == LogicalTypeId::UINTEGER);
	if (in_op.bank == BatchVectorBank::INT32)
	{
		if (src_u32)
		{
			if (to_real) UnaryExecute<CastIntToFloatOp<true, true>, int32_t, double>(ctx, batch, in_op, step.out);
			else UnaryExecute<CastIntToFloatOp<true, false>, int32_t, double>(ctx, batch, in_op, step.out);
		}
		else
		{
			if (to_real) UnaryExecute<CastIntToFloatOp<false, true>, int32_t, double>(ctx, batch, in_op, step.out);
			else UnaryExecute<CastIntToFloatOp<false, false>, int32_t, double>(ctx, batch, in_op, step.out);
		}
		return;
	}
	if (src_u32)
	{
		if (to_real) UnaryExecute<CastIntToFloatOp<true, true>, int64_t, double>(ctx, batch, in_op, step.out);
		else UnaryExecute<CastIntToFloatOp<true, false>, int64_t, double>(ctx, batch, in_op, step.out);
	}
	else
	{
		if (to_real) UnaryExecute<CastIntToFloatOp<false, true>, int64_t, double>(ctx, batch, in_op, step.out);
		else UnaryExecute<CastIntToFloatOp<false, false>, int64_t, double>(ctx, batch, in_op, step.out);
	}
}

template <LogicalTypeId DstId>
struct CastFloatToIntOp {
	static inline bool WillOverflow(double d) noexcept
	{
		if (DoubleIsNonFiniteBits(d))
			return true;
		const double r = std::nearbyint(d);
		if (r >= 9223372036854775808.0 || r < -9223372036854775808.0)
			return true;
		const int64_t iv = static_cast<int64_t>(r);
		if constexpr (DstId == LogicalTypeId::TINYINT)
			return iv < std::numeric_limits<int8_t>::min() || iv > std::numeric_limits<int8_t>::max();
		else if constexpr (DstId == LogicalTypeId::SMALLINT)
			return iv < std::numeric_limits<int16_t>::min() || iv > std::numeric_limits<int16_t>::max();
		else if constexpr (DstId == LogicalTypeId::INTEGER)
			return iv < std::numeric_limits<int32_t>::min() || iv > std::numeric_limits<int32_t>::max();
		else
			return false;
	}
	static inline int64_t ApplyUnchecked(double d) noexcept
	{
		const int64_t iv = static_cast<int64_t>(std::nearbyint(d));
		if constexpr (DstId == LogicalTypeId::BOOLEAN)
			return iv != 0 ? 1 : 0;
		else if constexpr (DstId == LogicalTypeId::TINYINT)
			return static_cast<int8_t>(iv);
		else if constexpr (DstId == LogicalTypeId::SMALLINT)
			return static_cast<int16_t>(iv);
		else if constexpr (DstId == LogicalTypeId::INTEGER)
			return static_cast<int32_t>(iv);
		else if constexpr (DstId == LogicalTypeId::UINTEGER)
			return static_cast<int64_t>(static_cast<uint32_t>(iv));
		else
			return iv;
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename Out>
inline void
DispatchCastFloatToIntOut(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (out_op.type.id)
	{
		case LogicalTypeId::BOOLEAN:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BOOLEAN>, double, Out>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::TINYINT:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::TINYINT>, double, Out>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::SMALLINT: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::SMALLINT>, double, Out>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::INTEGER:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::INTEGER>, double, Out>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::UINTEGER: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::UINTEGER>, double, Out>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::BIGINT:
		default:                      UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BIGINT>, double, Out>(ctx, batch, in_op, out_op); break;
	}
}

void
CastFloatToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.bank == BatchVectorBank::INT32)
		DispatchCastFloatToIntOut<int32_t>(ctx, batch, in_op, step.out);
	else
		DispatchCastFloatToIntOut<int64_t>(ctx, batch, in_op, step.out);
}

struct IdentityDoubleOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double d) noexcept { return d; }
};

struct CastDoubleToRealOp {
	static inline bool WillOverflow(double d) noexcept
	{
		if (DoubleIsNonFiniteBits(d))
			return false;
		const double out = static_cast<double>(static_cast<float>(d));
		return DoubleIsNonFiniteBits(out);
	}
	static inline double ApplyUnchecked(double d) noexcept
	{
		return static_cast<double>(static_cast<float>(d));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "type real out of range");
	}
};

void
CastFloatToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.type.id == LogicalTypeId::REAL)
		UnaryExecuteChecked<CastDoubleToRealOp, double, double>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<IdentityDoubleOp, double, double>(ctx, batch, in_op, step.out);
}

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

void
CastDecToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		out_ptr[row] = DecimalWideToDouble(ReadWideFromOperand(arena, in_op, row), scale, to_real);
		out_nulls[row] = 0;
	});
}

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

void
CastFloatToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<double> in = ExtractInputView<double>(arena, in_op, batch.physical_count);
	const int8_t to_scale = step.out.type.scale;

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const NumericWideInt w = DoubleToDecimalWide(in.const_val, to_scale);
		if (WideIntFitsInt64(w))
			arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(w), false);
		else
			arena.SetWide128Constant(step.out.slot, w, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const double *ip = in.data;
	const uint8_t *in_n = in.nulls;
	FlatWideWriter writer(arena, step.out.slot, batch.physical_count);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const double d = in.is_const ? in.const_val : ip[row];
		writer.Write(row, DoubleToDecimalWide(d, to_scale));
		out_nulls[row] = 0;
	});
}

void
CastIntToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		char buf[32];
		const int64_t raw = in_const ? ic : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
		const uint32_t n = format_int(raw, buf);
		out_ptr[row] = arena.StoreStringBytes(buf, n);
		out_nulls[row] = 0;
	});
}

void
CastDecToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, row), scale);
		out_ptr[row] = arena.StoreStringBytes(s.data(), static_cast<uint32_t>(s.size()));
		out_nulls[row] = 0;
	});
}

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
	if ((bits & 0x7FFFFFFFFFFFFFFFULL) == 0)
		d = 0.0;
	const int n = std::snprintf(buf, sizeof(buf), is_real ? "%.7g" : "%.15g", d);
	return n > 0 ? static_cast<uint32_t>(n) : 0;
}

void
CastFloatToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<double> in = ExtractInputView<double>(arena, in_op, batch.physical_count);
	const bool is_real = (in_op.type.id == LogicalTypeId::REAL);

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		char buf[64];
		const uint32_t n = FormatFloatPg(in.const_val, is_real, buf);
		arena.SetStringConstant(step.out.slot, buf, n, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const double *ip = in.data;
	const uint8_t *in_n = in.nulls;
	EvalStringRef *op_ptr = out.data;
	uint8_t *on = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			on[row] = 1;
			return;
		}
		char buf[64];
		const uint32_t n = FormatFloatPg(in.is_const ? in.const_val : ip[row], is_real, buf);
		op_ptr[row] = arena.StoreStringBytes(buf, n);
		on[row] = 0;
	});
}

void
CastBoolToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const bool ic_val = (in_const && !ic_null) ? (ReadIntFromOperandRow(arena, in_op, 0) != 0) : false;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const bool b = in_const ? ic_val : ((ip32 != nullptr ? ip32[row] != 0 : ip64[row] != 0));
		out_ptr[row] = arena.StoreStringBytes(b ? true_s : false_s, b ? true_n : false_n);
		out_nulls[row] = 0;
	});
}

struct DateToTimestampOp {
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	static inline bool WillOverflow(int32_t d) noexcept
	{
		int64_t tmp = 0;
		return __builtin_mul_overflow(static_cast<int64_t>(d), kUsecPerDay, &tmp);
	}
	static inline int64_t ApplyUnchecked(int32_t d) noexcept
	{
		return static_cast<int64_t>(d) * kUsecPerDay;
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "timestamp out of range");
	}
};

void
CastDateToTimestampFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.bank == BatchVectorBank::INT32 && step.out.bank == BatchVectorBank::INT64)
	{
		UnaryExecuteChecked<DateToTimestampOp, int32_t, int64_t>(ctx, batch, in_op, step.out);
		return;
	}
	EvalBatchArena &arena = *batch.arena;
	const InputView<int64_t> in = ExtractInputView<int64_t>(arena, in_op, batch.physical_count);
	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const int32_t d = static_cast<int32_t>(in.const_val);
		if (DateToTimestampOp::WillOverflow(d))
			DateToTimestampOp::ThrowOverflow();
		arena.SetInt64Constant(step.out.slot, DateToTimestampOp::ApplyUnchecked(d), false);
		return;
	}
	OutputView<int64_t> out = PrepareOutputView<int64_t>(arena, step.out);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in.nulls[row] != 0))
		{
			out.nulls[row] = 1;
			return;
		}
		const int32_t d = static_cast<int32_t>(in.is_const ? in.const_val : in.data[row]);
		if (DateToTimestampOp::WillOverflow(d))
			DateToTimestampOp::ThrowOverflow();
		out.data[row] = DateToTimestampOp::ApplyUnchecked(d);
		out.nulls[row] = 0;
	});
}

struct TimestampToDateOp {
	static constexpr bool kCanThrow = false;
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	static inline int32_t Apply(int64_t ts) noexcept
	{
		int64_t days = ts / kUsecPerDay;
		if (ts < 0 && (ts % kUsecPerDay) != 0)
			--days;
		return static_cast<int32_t>(days);
	}
};

void
CastTimestampToDateFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.bank == BatchVectorBank::INT32)
		UnaryExecute<TimestampToDateOp, int64_t, int32_t>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<TimestampToDateOp, int64_t, int64_t>(ctx, batch, in_op, step.out);
}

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

void
CastStrToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			EmitIntConstOperand(arena, step.out, 0, true);
			return;
		}
		const char *ptr = batch.GetStringPtr(in.const_val);
		EmitIntConstOperand(
			arena, step.out, ParseStringToTargetInt(ptr, in.const_val.len, step.out.type.id), false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = batch.GetStringPtr(ref);
		const int64_t v = ParseStringToTargetInt(ptr, ref.len, step.out.type.id);
		if (op32 != nullptr) op32[row] = static_cast<int32_t>(v);
		else op64[row] = v;
		out_nulls[row] = 0;
	});
}

void
CastStrToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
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

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const NumericWideInt w = parse_dec(batch.GetStringPtr(in.const_val), in.const_val.len);
		if (WideIntFitsInt64(w))
			arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(w), false);
		else
			arena.SetWide128Constant(step.out.slot, w, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	arena.ClearWide128(step.out.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;
	FlatWideWriter writer(arena, step.out.slot, batch.physical_count);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		writer.Write(row, parse_dec(batch.GetStringPtr(ref), ref.len));
		out_nulls[row] = 0;
	});
}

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

void
CastStrToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const bool to_real = (step.out.type.id == LogicalTypeId::REAL);

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetDoubleConstant(step.out.slot, 0.0, true);
			return;
		}
		arena.SetDoubleConstant(
			step.out.slot, ParseStringToFloat(batch.GetStringPtr(in.const_val), in.const_val.len, to_real), false);
		return;
	}

	OutputView<double> out = PrepareOutputView<double>(arena, step.out);
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;
	double *op_ptr = out.data;
	uint8_t *on = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			on[row] = 1;
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		op_ptr[row] = ParseStringToFloat(batch.GetStringPtr(ref), ref.len, to_real);
		on[row] = 0;
	});
}

void
CastBpcharTrimFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		const char *ptr = batch.GetStringPtr(in.const_val);
		const uint32_t tlen = TrimTrailingSpacesLen(ptr, in.const_val.len);
		arena.SetStringConstant(step.out.slot, ptr, tlen, false);
		return;
	}

	OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
	const EvalStringRef *ip = in.data;
	const uint8_t *in_n = in.nulls;
	EvalStringRef *op_ptr = out.data;
	uint8_t *on = out.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_n[row] != 0))
		{
			on[row] = 1;
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = batch.GetStringPtr(ref);
		const uint32_t tlen = TrimTrailingSpacesLen(ptr, ref.len);
		op_ptr[row] = arena.StoreStringBytes(ptr, tlen);
		on[row] = 0;
	});
}

void
CastReinterpretFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);

	if (step.out.bank == BatchVectorBank::INT32)
	{
		int32_t *op32 = arena.EnsureInt32Slot(step.out.slot);
		const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.TryInt32Slot(in_op.slot) : nullptr;
		const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.TryInt64Slot(in_op.slot) : nullptr;
		const int32_t ic32 = (in_const && !ic_null) ? static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, 0)) : 0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (ic_null || (in_has && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			op32[row] = in_const ? ic32 : (ip32 != nullptr ? ip32[row] : static_cast<int32_t>(ip64[row]));
			out_nulls[row] = 0;
		});
		return;
	}
	if (step.out.bank == BatchVectorBank::INT64)
	{
		const bool in_wide = (in_op.bank == BatchVectorBank::INT64) &&
			(in_const ? arena.ConstantIsWide128(in_op.slot) : arena.HasWide128(in_op.slot));
		if (in_wide)
		{
			FlatWideWriter writer(arena, step.out.slot, batch.physical_count, true);
			const NumericWideInt *iw = !in_const ? arena.TryWide128Slot(in_op.slot) : nullptr;
			const NumericWideInt icw = (in_const && !ic_null) ? arena.ConstantWide128(in_op.slot) : WideIntFromInt64(0);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_nulls[row] != 0))
				{
					out_nulls[row] = 1;
					return;
				}
				writer.Write(row, in_const ? icw : iw[row]);
				out_nulls[row] = 0;
			});
			return;
		}
		int64_t *op64 = arena.EnsureInt64Slot(step.out.slot);
		const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.TryInt32Slot(in_op.slot) : nullptr;
		const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.TryInt64Slot(in_op.slot) : nullptr;
		const int64_t ic64 = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (ic_null || (in_has && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			op64[row] = in_const ? ic64 : (ip32 != nullptr ? static_cast<int64_t>(ip32[row]) : ip64[row]);
			out_nulls[row] = 0;
		});
		return;
	}
	if (step.out.bank == BatchVectorBank::DOUBLE)
	{
		double *op_dbl = arena.EnsureDoubleSlot(step.out.slot);
		const double *ip_dbl = !in_const ? arena.EnsureDoubleSlot(in_op.slot) : nullptr;
		const double ic_dbl = (in_const && !ic_null) ? arena.ConstantDouble(in_op.slot) : 0.0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (ic_null || (in_has && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			op_dbl[row] = in_const ? ic_dbl : ip_dbl[row];
			out_nulls[row] = 0;
		});
		return;
	}
	EvalStringRef *op_str = arena.EnsureStringSlot(step.out.slot);
	const EvalStringRef *ip_str = !in_const ? arena.EnsureStringSlot(in_op.slot) : nullptr;
	const EvalStringRef ic_str = (in_const && !ic_null) ? arena.ConstantString(in_op.slot) : EvalStringRef{};
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const EvalStringRef ref = in_const ? ic_str : ip_str[row];
		const char *ptr = batch.GetStringPtr(ref);
		op_str[row] = arena.StoreStringBytes(ptr, ref.len);
		out_nulls[row] = 0;
	});
}

}  // namespace

void
RegisterCastKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{true, true, true, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{true, true, false, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kCastIntToInt, CastIntToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToDec, CastIntToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToInt, CastDecToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToDec, CastDecToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToFloat, CastIntToFloatFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToInt, CastFloatToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToFloat, CastFloatToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToFloat, CastDecToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToDec, CastFloatToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToStr, CastIntToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToStr, CastDecToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToStr, CastFloatToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastBoolToStr, CastBoolToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDateToTimestamp, CastDateToTimestampFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastTimestampToDate, CastTimestampToDateFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToInt, CastStrToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToDec, CastStrToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToFloat, CastStrToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastBpcharTrim, CastBpcharTrimFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastReinterpret, CastReinterpretFn, kPureNoThrow);
}

}  // namespace yaap::core::kernels
