#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"

#include <cctype>
#include <cerrno>
#include <cfloat>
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

inline bool
Float32IsNonFiniteBits(float f) noexcept
{
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	return (bits & 0x7F800000U) == 0x7F800000U;
}

inline NumericWideInt
ReadWideFromOperand(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.BankType() == PhysicalType::INT128)
	{
		return arena.IsConstant(op.slot)
			? arena.ConstantInt128(op.slot)
			: arena.TryInt128Slot(op.slot)[row];
	}
	/* A 64-bit-bank DECIMAL keeps the meaning of -Infinity / Infinity / NaN. */
	return DecimalOperandWiden(op, ReadIntFromOperandRow(arena, op, row));
}

inline int64_t
ReadLogicalSignedInt(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.type.id == LogicalTypeId::TINYINT && op.BankType() == PhysicalType::INT8)
	{
		const uint8_t u = arena.IsConstant(op.slot)
			? arena.ConstantUInt8(op.slot)
			: arena.TryUInt8Slot(op.slot)[row];
		return static_cast<int64_t>(static_cast<int8_t>(u));
	}
	return ReadIntFromOperandRow(arena, op, row);
}

inline void
EmitIntConstOperand(EvalBatchArena &arena, const StepOperand &out, int64_t val, bool is_null)
{
	switch (out.BankType())
	{
		case PhysicalType::INT8:   arena.SetUInt8Constant(out.slot, static_cast<uint8_t>(val), is_null); break;
		case PhysicalType::INT16:  arena.SetInt16Constant(out.slot, static_cast<int16_t>(val), is_null); break;
		case PhysicalType::INT32:  arena.SetInt32Constant(out.slot, static_cast<int32_t>(val), is_null); break;
		case PhysicalType::UINT32: arena.SetUInt32Constant(out.slot, static_cast<uint32_t>(val), is_null); break;
		case PhysicalType::INT128: arena.SetInt128Constant(out.slot, WideIntFromInt64(val), is_null); break;
		default:                   arena.SetInt64Constant(out.slot, val, is_null); break;
	}
}

struct IntSlotWriter {
	uint8_t *u8 = nullptr;
	int16_t *i16 = nullptr;
	int32_t *i32 = nullptr;
	uint32_t *u32 = nullptr;
	int64_t *i64 = nullptr;

	void Init(EvalBatchArena &arena, const StepOperand &out)
	{
		arena.ClearConstant(out.slot);
		switch (out.BankType())
		{
			case PhysicalType::INT8:   u8 = arena.EnsureUInt8Slot(out.slot); break;
			case PhysicalType::INT16:  i16 = arena.EnsureInt16Slot(out.slot); break;
			case PhysicalType::INT32:  i32 = arena.EnsureInt32Slot(out.slot); break;
			case PhysicalType::UINT32: u32 = arena.EnsureUInt32Slot(out.slot); break;
			default:                   i64 = arena.EnsureInt64Slot(out.slot); break;
		}
	}

	inline void Write(uint16_t row, int64_t val) noexcept
	{
		if (u8) u8[row] = static_cast<uint8_t>(val);
		else if (i16) i16[row] = static_cast<int16_t>(val);
		else if (i32) i32[row] = static_cast<int32_t>(val);
		else if (u32) u32[row] = static_cast<uint32_t>(val);
		else i64[row] = val;
	}
};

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
			return static_cast<int64_t>(static_cast<uint8_t>(static_cast<int8_t>(logical_v)));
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

/* A finite number that may take none of the 128-bit bank's special codes
 * (see DecimalFitsBank128): beyond the bank it is out of range. */
inline void
CheckDecimalFitsBank128(NumericWideInt v)
{
	if (YAAP_UNLIKELY(!DecimalFitsBank128(v)))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"numeric value out of range for 128-bit decimal");
}

/* Enforce explicit declared NUMERIC(p, s) precision when attached via typmod.
 * PostgreSQL (apply_typmod_special) permits NaN in NUMERIC(p, s) but rejects
 * +/-Infinity with "numeric field overflow". */
inline void
CheckDecimalTypmodPrecision(NumericWideInt w, bool check_prec, NumericWideInt prec_limit)
{
	if (YAAP_UNLIKELY(check_prec &&
					  (IsDecimalInfinity(w) ||
					   (!IsDecimalNaN(w) && (w >= prec_limit || w <= -prec_limit)))))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric field overflow");
}

inline NumericWideInt
RescaleWideChecked(NumericWideInt v, int8_t from_scale, int8_t to_scale)
{
	/* -Infinity / Infinity / NaN are the same value at every scale. */
	if (from_scale == to_scale || IsDecimalSpecial(v))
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
	CheckDecimalFitsBank128(res);
	return res;
#else
	CheckDecimalFitsBank128(v * factor);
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

template <typename Out>
struct WidenIntOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline Out Apply(In v) noexcept { return static_cast<Out>(v); }
};

struct CastToBoolOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline uint8_t Apply(In v) noexcept { return v != 0 ? 1u : 0u; }
};

/* PostgreSQL: `int8 -> oid` is a real cast function (i8tooid) that rejects
 * values outside [0, 2^32-1] with "OID out of range", whereas `int4 -> oid`
 * (and int2 via int4) is a plain binary coercion that wraps.  Truncating a
 * bigint silently would hand back a different, valid-looking OID. */
template <typename In>
struct CheckedToU32Op {
	static inline bool WillOverflow(In v) noexcept
	{
		if constexpr (std::is_same_v<In, int64_t>)
			return v < 0 || v > static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
		else
			return false;
	}
	static inline uint32_t ApplyUnchecked(In v) noexcept { return static_cast<uint32_t>(v); }
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "OID out of range");
	}
};

struct U32ToI32TruncOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline int32_t Apply(In v) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(v)); }
};

struct TinyintByteToI8Op {
	static inline int64_t Decode(uint8_t v) noexcept { return static_cast<int64_t>(static_cast<int8_t>(v)); }
};

struct SignedScalarDecode {
	template <typename In>
	static inline int64_t Decode(In v) noexcept { return static_cast<int64_t>(v); }
};

struct U32ScalarDecode {
	template <typename In>
	static inline int64_t Decode(In v) noexcept { return static_cast<int64_t>(static_cast<uint32_t>(v)); }
};

template <typename DecodePolicy>
struct NarrowToUInt8I8Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int8_t>::min() || lv > std::numeric_limits<int8_t>::max();
	}
	template <typename In>
	static inline uint8_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<uint8_t>(static_cast<int8_t>(DecodePolicy::Decode(v)));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "tinyint out of range");
	}
};

template <typename DecodePolicy>
struct NarrowToI16Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int16_t>::min() || lv > std::numeric_limits<int16_t>::max();
	}
	template <typename In>
	static inline int16_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int16_t>(DecodePolicy::Decode(v));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
	}
};

template <typename DecodePolicy>
struct NarrowToI32Op {
	template <typename In>
	static inline bool WillOverflow(In v) noexcept
	{
		const int64_t lv = DecodePolicy::Decode(v);
		return lv < std::numeric_limits<int32_t>::min() || lv > std::numeric_limits<int32_t>::max();
	}
	template <typename In>
	static inline int32_t ApplyUnchecked(In v) noexcept
	{
		return static_cast<int32_t>(DecodePolicy::Decode(v));
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename In>
struct TinyintWidenI16 {
	static constexpr bool kCanThrow = false;
	static inline int16_t Apply(In v) noexcept { return static_cast<int16_t>(static_cast<int8_t>(v)); }
};

struct U8OrI8ToI32 {
	static constexpr bool kCanThrow = false;
	static inline int32_t Apply(uint8_t v, bool s) noexcept
	{
		return s ? static_cast<int32_t>(static_cast<int8_t>(v)) : static_cast<int32_t>(v);
	}
};

struct U8OrI8ToI64 {
	static constexpr bool kCanThrow = false;
	static inline int64_t Apply(uint8_t v, bool s) noexcept
	{
		return s ? static_cast<int64_t>(static_cast<int8_t>(v)) : static_cast<int64_t>(v);
	}
};

template <typename In, typename DecodePolicy>
void
ExecuteCastIntToIntTyped(EvalCtx &ctx,
						 EvalBatch &batch,
						 const StepOperand &in_op,
						 const StepOperand &out_op,
						 LogicalTypeId dst_id)
{
	switch (out_op.BankType())
	{
		case PhysicalType::INT8:
			if (dst_id == LogicalTypeId::BOOLEAN)
				UnaryExecute<CastToBoolOp, In, uint8_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecuteChecked<NarrowToUInt8I8Op<DecodePolicy>, In, uint8_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT16:
			if constexpr (std::is_same_v<In, uint8_t> || std::is_same_v<In, int16_t>)
			{
				if (in_op.type.id == LogicalTypeId::TINYINT)
					UnaryExecute<TinyintWidenI16<In>, In, int16_t>(ctx, batch, in_op, out_op);
				else
					UnaryExecute<WidenIntOp<int16_t>, In, int16_t>(ctx, batch, in_op, out_op);
			}
			else
			{
				UnaryExecuteChecked<NarrowToI16Op<DecodePolicy>, In, int16_t>(ctx, batch, in_op, out_op);
			}
			return;
		case PhysicalType::INT32:
			if constexpr (std::is_same_v<In, uint32_t>)
				UnaryExecute<U32ToI32TruncOp, In, int32_t>(ctx, batch, in_op, out_op);
			else if constexpr (std::is_same_v<In, uint8_t>)
				UnaryExecute<U8OrI8ToI32, uint8_t, int32_t>(
					ctx, batch, in_op, out_op, in_op.type.id == LogicalTypeId::TINYINT);
			else if constexpr (std::is_same_v<In, int16_t> || std::is_same_v<In, int32_t>)
				UnaryExecute<WidenIntOp<int32_t>, In, int32_t>(ctx, batch, in_op, out_op);
			else
				UnaryExecuteChecked<NarrowToI32Op<DecodePolicy>, In, int32_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::UINT32:
			UnaryExecuteChecked<CheckedToU32Op<In>, In, uint32_t>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT64:
		default:
			if constexpr (std::is_same_v<In, uint8_t>)
				UnaryExecute<U8OrI8ToI64, uint8_t, int64_t>(
					ctx, batch, in_op, out_op, in_op.type.id == LogicalTypeId::TINYINT);
			else
				UnaryExecute<WidenIntOp<int64_t>, In, int64_t>(ctx, batch, in_op, out_op);
			return;
	}
}

void
CastIntToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	switch (in_op.BankType())
	{
		case PhysicalType::INT8:
			if (in_op.type.id == LogicalTypeId::TINYINT)
				ExecuteCastIntToIntTyped<uint8_t, TinyintByteToI8Op>(ctx, batch, in_op, step.out, step.out.type.id);
			else
				ExecuteCastIntToIntTyped<uint8_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT16:
			ExecuteCastIntToIntTyped<int16_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT32:
			ExecuteCastIntToIntTyped<int32_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::UINT32:
			ExecuteCastIntToIntTyped<uint32_t, U32ScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
		case PhysicalType::INT64:
		default:
			ExecuteCastIntToIntTyped<int64_t, SignedScalarDecode>(ctx, batch, in_op, step.out, step.out.type.id);
			return;
	}
}

inline void
WriteDecResultChecked(EvalBatchArena &arena,
					  const StepOperand &out,
					  NumericWideInt w,
					  bool is_const)
{
	if (is_const)
	{
		if (out.BankType() == PhysicalType::INT128)
			arena.SetInt128Constant(out.slot, w, false);
		else if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
			arena.SetInt64Constant(out.slot, DecimalNarrowTo64(w), false);
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			arena.SetInt64Constant(out.slot, static_cast<int64_t>(WideIntLow64(w)), false);
		}
	}
}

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

/* PostgreSQL names the target type when it refuses an infinite numeric or
 * rejects/overflows integer text input. */
inline const char *
IntTargetTypeName(LogicalTypeId id) noexcept
{
	if (id == LogicalTypeId::SMALLINT)
		return "smallint";
	if (id == LogicalTypeId::BIGINT)
		return "bigint";
	if (id == LogicalTypeId::TINYINT)
		return "tinyint";
	if (id == LogicalTypeId::UINTEGER)
		return "oid";
	return "integer";
}

inline const char *
IntTargetTypeName(const LogicalType &t) noexcept
{
	return IntTargetTypeName(t.id);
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

template <bool SrcIsU32, bool SrcTinyint, typename OutFloat>
struct CastIntToFloatOp {
	static constexpr bool kCanThrow = false;
	template <typename In>
	static inline OutFloat Apply(In v) noexcept
	{
		if constexpr (SrcTinyint)
			return static_cast<OutFloat>(static_cast<int8_t>(v));
		else if constexpr (SrcIsU32)
			return static_cast<OutFloat>(static_cast<uint32_t>(v));
		else
			return static_cast<OutFloat>(v);
	}
};

template <typename OutFloat>
inline void
CastIntToFloatOutDispatch(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (in_op.BankType())
	{
		case PhysicalType::INT8:
			if (in_op.type.id == LogicalTypeId::TINYINT)
				UnaryExecute<CastIntToFloatOp<false, true, OutFloat>, uint8_t, OutFloat>(ctx, batch, in_op, out_op);
			else
				UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, uint8_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT16:
			UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int16_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT32:
			UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int32_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::UINT32:
			UnaryExecute<CastIntToFloatOp<true, false, OutFloat>, uint32_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
		case PhysicalType::INT64:
		default:
			if (in_op.type.id == LogicalTypeId::UINTEGER)
				UnaryExecute<CastIntToFloatOp<true, false, OutFloat>, int64_t, OutFloat>(ctx, batch, in_op, out_op);
			else
				UnaryExecute<CastIntToFloatOp<false, false, OutFloat>, int64_t, OutFloat>(ctx, batch, in_op, out_op);
			return;
	}
}

void
CastIntToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (step.out.BankType() == PhysicalType::FLOAT32)
		CastIntToFloatOutDispatch<float>(ctx, batch, in_op, step.out);
	else
		CastIntToFloatOutDispatch<double>(ctx, batch, in_op, step.out);
}

template <LogicalTypeId DstId, typename OutInt>
struct CastFloatToIntOp {
	template <typename InFloat>
	static inline bool WillOverflow(InFloat d) noexcept
	{
		if constexpr (std::is_same_v<InFloat, float>)
		{
			if (Float32IsNonFiniteBits(d))
				return true;
		}
		else
		{
			if (DoubleIsNonFiniteBits(d))
				return true;
		}
		const double r = std::nearbyint(static_cast<double>(d));
		if (r >= 9223372036854775808.0 || r < -9223372036854775808.0)
			return true;
		const int64_t iv = static_cast<int64_t>(r);
		if constexpr (DstId == LogicalTypeId::TINYINT)
			return iv < std::numeric_limits<int8_t>::min() || iv > std::numeric_limits<int8_t>::max();
		else if constexpr (DstId == LogicalTypeId::SMALLINT)
			return iv < std::numeric_limits<int16_t>::min() || iv > std::numeric_limits<int16_t>::max();
		else if constexpr (DstId == LogicalTypeId::INTEGER)
			return iv < std::numeric_limits<int32_t>::min() || iv > std::numeric_limits<int32_t>::max();
		else if constexpr (DstId == LogicalTypeId::UINTEGER)
			return iv < 0 || iv > std::numeric_limits<uint32_t>::max();
		else
			return false;
	}
	template <typename InFloat>
	static inline OutInt ApplyUnchecked(InFloat d) noexcept
	{
		const int64_t iv = static_cast<int64_t>(std::nearbyint(static_cast<double>(d)));
		if constexpr (DstId == LogicalTypeId::BOOLEAN)
			return static_cast<OutInt>(iv != 0 ? 1 : 0);
		else if constexpr (DstId == LogicalTypeId::TINYINT)
			return static_cast<OutInt>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
		else
			return static_cast<OutInt>(iv);
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
	}
};

template <typename InFloat, typename OutInt>
inline void
DispatchCastFloatToIntOut(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (out_op.type.id)
	{
		case LogicalTypeId::BOOLEAN:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BOOLEAN, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::TINYINT:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::TINYINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::SMALLINT: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::SMALLINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::INTEGER:  UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::INTEGER, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::UINTEGER: UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::UINTEGER, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
		case LogicalTypeId::BIGINT:
		default:                      UnaryExecuteChecked<CastFloatToIntOp<LogicalTypeId::BIGINT, OutInt>, InFloat, OutInt>(ctx, batch, in_op, out_op); break;
	}
}

template <typename InFloat>
inline void
DispatchCastFloatToIntIn(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	switch (out_op.BankType())
	{
		case PhysicalType::INT8:   DispatchCastFloatToIntOut<InFloat, uint8_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::INT16:  DispatchCastFloatToIntOut<InFloat, int16_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::INT32:  DispatchCastFloatToIntOut<InFloat, int32_t>(ctx, batch, in_op, out_op); break;
		case PhysicalType::UINT32: DispatchCastFloatToIntOut<InFloat, uint32_t>(ctx, batch, in_op, out_op); break;
		default:                   DispatchCastFloatToIntOut<InFloat, int64_t>(ctx, batch, in_op, out_op); break;
	}
}

void
CastFloatToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.BankType() == PhysicalType::FLOAT32)
		DispatchCastFloatToIntIn<float>(ctx, batch, in_op, step.out);
	else
		DispatchCastFloatToIntIn<double>(ctx, batch, in_op, step.out);
}

struct IdentityFloat32Op {
	static constexpr bool kCanThrow = false;
	static inline float Apply(float f) noexcept { return f; }
};

struct IdentityDoubleOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double d) noexcept { return d; }
};

struct Float32ToDoubleOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(float f) noexcept { return static_cast<double>(f); }
};

struct CastDoubleToRealOp {
	static inline bool WillOverflow(double d) noexcept
	{
		if (DoubleIsNonFiniteBits(d))
			return false;
		const float f = static_cast<float>(d);
		return Float32IsNonFiniteBits(f) || (f == 0.0f && d != 0.0);
	}
	static inline float ApplyUnchecked(double d) noexcept
	{
		return static_cast<float>(d);
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range for type real");
	}
};

void
CastFloatToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_f32 = (in_op.BankType() == PhysicalType::FLOAT32);
	const bool out_f32 = (step.out.BankType() == PhysicalType::FLOAT32);
	if (in_f32 && out_f32)
		UnaryExecute<IdentityFloat32Op, float, float>(ctx, batch, in_op, step.out);
	else if (in_f32 && !out_f32)
		UnaryExecute<Float32ToDoubleOp, float, double>(ctx, batch, in_op, step.out);
	else if (!in_f32 && out_f32)
		UnaryExecuteChecked<CastDoubleToRealOp, double, float>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<IdentityDoubleOp, double, double>(ctx, batch, in_op, step.out);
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetStringConstant(step.out.slot, "", 0, true);
			return;
		}
		char buf[32];
		const uint32_t n = format_int(ReadLogicalSignedInt(arena, in_op, 0), buf);
		arena.SetStringConstant(step.out.slot, buf, n, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int64_t ic = (in_const && !ic_null) ? ReadLogicalSignedInt(arena, in_op, 0) : 0;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);
	FlatStringWriter writer(arena, step.out.slot);

	const PhysicalType in_bank = in_op.BankType();
	const uint8_t *ip8 = (!in_const && in_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(in_op.slot) : nullptr;
	const int16_t *ip16 = (!in_const && in_bank == PhysicalType::INT16) ? arena.EnsureInt16Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const uint32_t *iu32 = (!in_const && in_bank == PhysicalType::UINT32) ? arena.EnsureUInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const bool is_tinyint = (in_op.type.id == LogicalTypeId::TINYINT);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		int64_t raw = ic;
		if (!in_const)
		{
			if (ip32 != nullptr) raw = static_cast<int64_t>(ip32[row]);
			else if (ip64 != nullptr) raw = ip64[row];
			else if (ip16 != nullptr) raw = static_cast<int64_t>(ip16[row]);
			else if (iu32 != nullptr) raw = static_cast<int64_t>(iu32[row]);
			else if (ip8 != nullptr) raw = is_tinyint ? static_cast<int64_t>(static_cast<int8_t>(ip8[row])) : static_cast<int64_t>(ip8[row]);
			else raw = ReadLogicalSignedInt(arena, in_op, row);
		}
		char buf[32];
		const uint32_t n = format_int(raw, buf);
		out_ptr[row] = writer.Store(buf, n);
		out_v->set_valid(row);
	});
}

void
CastDecToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const int scale = in_op.type.scale;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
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

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const std::string s = FormatWideIntDecimal(ReadWideFromOperand(arena, in_op, row), scale);
		out_ptr[row] = writer.Store(s.data(), static_cast<uint32_t>(s.size()));
		out_v->set_valid(row);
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
	const bool is_real = (in_op.type.id == LogicalTypeId::REAL);
	const bool in_f32 = (in_op.BankType() == PhysicalType::FLOAT32);

	auto exec_typed = [&](const auto &in) {
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
		{
			if (in.is_const_null)
			{
				arena.SetStringConstant(step.out.slot, "", 0, true);
				return;
			}
			char buf[64];
			const uint32_t n = FormatFloatPg(static_cast<double>(in.const_val), is_real, buf);
			arena.SetStringConstant(step.out.slot, buf, n, false);
			return;
		}

		OutputView<EvalStringRef> out = PrepareOutputView<EvalStringRef>(arena, step.out);
		const auto *ip = in.data;
		const EvalValidityMask *in_v = in.validity;
		EvalStringRef *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;
		FlatStringWriter writer(arena, step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
			{
				ov->set_null(row);
				return;
			}
			char buf[64];
			const double val = static_cast<double>(in.is_const ? in.const_val : ip[row]);
			const uint32_t n = FormatFloatPg(val, is_real, buf);
			op_ptr[row] = writer.Store(buf, n);
			ov->set_valid(row);
		});
	};

	if (in_f32)
		exec_typed(ExtractInputView<float>(arena, in_op, batch.physical_count));
	else
		exec_typed(ExtractInputView<double>(arena, in_op, batch.physical_count));
}

void
CastBoolToStrFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const bool short_tf = step.bind_data.AsBoolShortTf();
	const char *true_s = short_tf ? "t" : "true";
	const uint32_t true_n = short_tf ? 1u : 4u;
	const char *false_s = short_tf ? "f" : "false";
	const uint32_t false_n = short_tf ? 1u : 5u;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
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

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const PhysicalType in_bank = in_op.BankType();
	const uint8_t *ip8 = (!in_const && in_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (!in_const && in_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const bool ic_val = (in_const && !ic_null) ? (ReadIntFromOperandRow(arena, in_op, 0) != 0) : false;
	EvalStringRef *out_ptr = arena.EnsureStringSlot(step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		bool b = ic_val;
		if (!in_const)
		{
			if (ip8 != nullptr) b = (ip8[row] != 0);
			else if (ip32 != nullptr) b = (ip32[row] != 0);
			else if (ip64 != nullptr) b = (ip64[row] != 0);
			else b = (ReadIntFromOperandRow(arena, in_op, row) != 0);
		}
		out_ptr[row] = MakeInlineStringRef(b ? true_s : false_s, b ? true_n : false_n);
		out_v->set_valid(row);
	});
}

struct DateToTimestampOp {
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	/* Match PostgreSQL date2timestamp_opt_overflow:
	 * [DATETIME_MIN_JULIAN - POSTGRES_EPOCH_JDATE, TIMESTAMP_END_JULIAN - POSTGRES_EPOCH_JDATE)
	 * = [-2451545, 106751983). Infinity sentinels map directly to timestamp +/-infinity. */
	static constexpr int32_t kPgTimestampMinDay = -2451545;
	static constexpr int32_t kPgTimestampEndDay = 106751983;
	static inline bool WillOverflow(int32_t d) noexcept
	{
		if (d == std::numeric_limits<int32_t>::min() || d == std::numeric_limits<int32_t>::max())
			return false;
		return d < kPgTimestampMinDay || d >= kPgTimestampEndDay;
	}
	static inline int64_t ApplyUnchecked(int32_t d) noexcept
	{
		if (d == std::numeric_limits<int32_t>::min())
			return std::numeric_limits<int64_t>::min();
		if (d == std::numeric_limits<int32_t>::max())
			return std::numeric_limits<int64_t>::max();
		return static_cast<int64_t>(d) * kUsecPerDay;
	}
	[[noreturn]] static inline void ThrowOverflow()
	{
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "date out of range for timestamp");
	}
};

void
CastDateToTimestampFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.BankType() == PhysicalType::INT32 && step.out.BankType() == PhysicalType::INT64)
	{
		UnaryExecuteChecked<DateToTimestampOp, int32_t, int64_t>(ctx, batch, in_op, step.out);
		return;
	}
	EvalBatchArena &arena = *batch.arena;
	const InputView<int64_t> in = ExtractInputView<int64_t>(arena, in_op, batch.physical_count);
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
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
		if (in.is_const_null || (in.has_nulls && in.validity->row_is_null(row)))
		{
			out.validity->set_null(row);
			return;
		}
		const int32_t d = static_cast<int32_t>(in.is_const ? in.const_val : in.data[row]);
		if (DateToTimestampOp::WillOverflow(d))
			DateToTimestampOp::ThrowOverflow();
		out.data[row] = DateToTimestampOp::ApplyUnchecked(d);
		out.validity->set_valid(row);
	});
}

struct TimestampToDateOp {
	static constexpr bool kCanThrow = false;
	static constexpr int64_t kUsecPerDay = 86400000000LL;
	static inline int32_t Apply(int64_t ts) noexcept
	{
		if (ts == std::numeric_limits<int64_t>::min())
			return std::numeric_limits<int32_t>::min();
		if (ts == std::numeric_limits<int64_t>::max())
			return std::numeric_limits<int32_t>::max();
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
	if (step.out.BankType() == PhysicalType::INT32)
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

inline bool
IsPrefixIgnoreCaseAscii(const char *p, size_t n, const char *lit, size_t min_len) noexcept
{
	const size_t ln = std::strlen(lit);
	if (n < min_len || n > ln)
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
	const std::string raw(data, len);
	const char *const type_name = IntTargetTypeName(dst_id);
	if (b == e)
	{
		if (dst_id == LogicalTypeId::BOOLEAN)
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type boolean: \"" + raw + "\"");
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");
	}

	if (dst_id == LogicalTypeId::BOOLEAN)
	{
		const size_t n = e - b;
		const char *p = data + b;
		if (IsPrefixIgnoreCaseAscii(p, n, "true", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "yes", 1) ||
			EqualsIgnoreCaseAscii(p, n, "on") ||
			(n == 1 && p[0] == '1'))
			return 1;
		if (IsPrefixIgnoreCaseAscii(p, n, "false", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "no", 1) ||
			IsPrefixIgnoreCaseAscii(p, n, "off", 2) ||
			(n == 1 && p[0] == '0'))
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
								std::string("invalid input syntax for type ") + type_name +
									": \"" + raw + "\"");
		uint64_t val = 0;
		for (size_t i = b; i < e; ++i)
		{
			unsigned char ch = static_cast<unsigned char>(data[i]);
			if (!std::isdigit(ch))
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									std::string("invalid input syntax for type ") + type_name +
										": \"" + raw + "\"");
			val = val * 10u + static_cast<uint64_t>(ch - '0');
			if (val > std::numeric_limits<uint32_t>::max())
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
									"value \"" + raw + "\" is out of range for type " + type_name);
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
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");

	uint64_t base = 10;
	bool allow_leading_underscore = false;
	if (b + 1 < e && data[b] == '0')
	{
		const char prefix = data[b + 1];
		if (prefix == 'x' || prefix == 'X')
		{
			base = 16;
			allow_leading_underscore = true;
			b += 2;
		}
		else if (prefix == 'o' || prefix == 'O')
		{
			base = 8;
			allow_leading_underscore = true;
			b += 2;
		}
		else if (prefix == 'b' || prefix == 'B')
		{
			base = 2;
			allow_leading_underscore = true;
			b += 2;
		}
	}

	auto decode_digit = [&](unsigned char ch, uint64_t &digit) noexcept -> bool {
		if (base == 16)
		{
			if (ch >= '0' && ch <= '9') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			if (ch >= 'a' && ch <= 'f') { digit = static_cast<uint64_t>(10 + (ch - 'a')); return true; }
			if (ch >= 'A' && ch <= 'F') { digit = static_cast<uint64_t>(10 + (ch - 'A')); return true; }
			return false;
		}
		if (base == 8)
		{
			if (ch >= '0' && ch <= '7') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			return false;
		}
		if (base == 2)
		{
			if (ch == '0' || ch == '1') { digit = static_cast<uint64_t>(ch - '0'); return true; }
			return false;
		}
		if (ch >= '0' && ch <= '9') { digit = static_cast<uint64_t>(ch - '0'); return true; }
		return false;
	};

	uint64_t limit = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
	if (dst_id == LogicalTypeId::TINYINT)
		limit = neg ? 128ULL : 127ULL;
	else if (dst_id == LogicalTypeId::SMALLINT)
		limit = neg ? 32768ULL : 32767ULL;
	else if (dst_id == LogicalTypeId::INTEGER)
		limit = neg ? 2147483648ULL : 2147483647ULL;
	else
		limit = neg ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
					: static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

	uint64_t mag = 0;
	bool saw_digit = false;
	bool prev_underscore_allowed = allow_leading_underscore;
	for (size_t i = b; i < e; ++i)
	{
		unsigned char ch = static_cast<unsigned char>(data[i]);
		if (ch == '_')
		{
			uint64_t next_digit = 0;
			if (!prev_underscore_allowed || (i + 1 >= e) ||
				!decode_digit(static_cast<unsigned char>(data[i + 1]), next_digit))
			{
				throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
									std::string("invalid input syntax for type ") + type_name +
										": \"" + raw + "\"");
			}
			prev_underscore_allowed = false;
			continue;
		}
		uint64_t digit = 0;
		if (!decode_digit(ch, digit))
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								std::string("invalid input syntax for type ") + type_name +
									": \"" + raw + "\"");
		saw_digit = true;
		prev_underscore_allowed = true;
		if (mag > (limit - digit) / base)
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"value \"" + raw + "\" is out of range for type " + type_name);
		mag = mag * base + digit;
	}
	if (!saw_digit)
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							std::string("invalid input syntax for type ") + type_name +
								": \"" + raw + "\"");
	const int64_t parsed = neg
		? ((mag == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
			   ? std::numeric_limits<int64_t>::min()
			   : -static_cast<int64_t>(mag))
		: static_cast<int64_t>(mag);
	return NarrowOrConvertInt(parsed, LogicalTypeId::BIGINT, dst_id);
}

void
CastStrToIntFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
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
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	IntSlotWriter writer;
	writer.Init(arena, step.out);
	const EvalStringRef *ip = in.data;
	const EvalValidityMask *in_v = in.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = batch.GetStringPtr(ref);
		writer.Write(row, ParseStringToTargetInt(ptr, ref.len, step.out.type.id));
		out_v->set_valid(row);
	});
}

void
CastStrToDecFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const int8_t to_scale = step.out.type.scale;
	const uint8_t typmod_prec = step.bind_data.AsNumericTypmodPrecision();
	const bool check_prec = (typmod_prec >= 1 && typmod_prec <= 38);
	const NumericWideInt prec_limit = check_prec ? Pow10WideInt(typmod_prec) : WideIntFromInt64(0);
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	auto parse_dec = [&](const char *ptr, uint32_t len) -> NumericWideInt {
		if (ptr == nullptr)
			ptr = "";
		/* PostgreSQL numeric_in reads NaN / Infinity (also "inf") in any case. */
		DecimalSpecial kind = DecimalSpecial::kNone;
		if (ParseDecimalSpecial(std::string(ptr, len), kind))
		{
			const NumericWideInt sp = DecimalSpecialValue(kind);
			CheckDecimalTypmodPrecision(sp, check_prec, prec_limit);
			return sp;
		}
		int8_t out_scale = 0;
		int64_t i64 = 0;
		NumericWideInt w = WideIntFromInt64(0);
		bool is_wide = false;
		bool overflow = false;
		if (!ParseDecimalStringScaled(std::string(ptr, len), to_scale, false,
									  out_scale, i64, w, is_wide, &overflow))
		{
			if (overflow)
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
									"value overflows numeric format");
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type numeric: \"" +
									std::string(ptr, len) + "\"");
		}
		const NumericWideInt result = is_wide ? w : WideIntFromInt64(i64);
		CheckDecimalFitsBank128(result);
		CheckDecimalTypmodPrecision(result, check_prec, prec_limit);
		return result;
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		const NumericWideInt w = parse_dec(batch.GetStringPtr(in.const_val), in.const_val.len);
		if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
			NoteDecimalSpecialProduced(ctx);
		WriteDecResultChecked(arena, step.out, w, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalStringRef *ip = in.data;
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
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const NumericWideInt w = parse_dec(batch.GetStringPtr(ref), ref.len);
		if (out_is_128)
		{
			wdst[row] = w;
		}
		else if (YAAP_UNLIKELY(IsDecimalSpecial(w)))
		{
			/* The 64-bit bank has its own codes for -Infinity / Infinity / NaN. */
			idst[row] = DecimalNarrowTo64(w);
		}
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
				throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "numeric overflow for 64-bit decimal");
			idst[row] = static_cast<int64_t>(WideIntLow64(w));
		}
		saw_special |= IsDecimalSpecial(w);
		out_v->set_valid(row);
	});
	arena.SetDecimalMayHaveSpecial(step.out.slot, saw_special);
	if (saw_special)
		NoteDecimalSpecialProduced(ctx);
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
	if (EqualsIgnoreCaseAscii(p, n, "nan") ||
		EqualsIgnoreCaseAscii(p, n, "+nan") ||
		EqualsIgnoreCaseAscii(p, n, "-nan"))
		return MakeDoubleFromBits(0x7FF8000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "inf") || EqualsIgnoreCaseAscii(p, n, "+inf") ||
		EqualsIgnoreCaseAscii(p, n, "infinity") || EqualsIgnoreCaseAscii(p, n, "+infinity"))
		return MakeDoubleFromBits(0x7FF0000000000000ULL);
	if (EqualsIgnoreCaseAscii(p, n, "-inf") || EqualsIgnoreCaseAscii(p, n, "-infinity"))
		return MakeDoubleFromBits(0xFFF0000000000000ULL);

	std::string tmp(p, n);
	errno = 0;
	char *endptr = nullptr;
	if (to_real)
	{
		const float val = std::strtof(tmp.c_str(), &endptr);
		if (endptr == tmp.c_str() || *endptr != '\0')
			throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
								"invalid input syntax for type real: \"" + tmp + "\"");
		if (errno == ERANGE && (val == 0.0f || std::isinf(val)))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
								"\"" + tmp + "\" is out of range for type real");
		return std::isnan(val) ? MakeDoubleFromBits(0x7FF8000000000000ULL)
							   : static_cast<double>(val);
	}
	const double val = std::strtod(tmp.c_str(), &endptr);
	if (endptr == tmp.c_str() || *endptr != '\0')
		throw CoreEvalError(CoreErrorCode::INVALID_TEXT_REPRESENTATION,
							"invalid input syntax for type double precision: \"" + tmp + "\"");
	if (errno == ERANGE && (val == 0.0 || std::isinf(val)))
		throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
							"\"" + tmp + "\" is out of range for type double precision");
	return std::isnan(val) ? MakeDoubleFromBits(0x7FF8000000000000ULL) : val;
}

void
CastStrToFloatFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);
	const bool to_real = (step.out.type.id == LogicalTypeId::REAL);
	const bool out_f32 = (step.out.BankType() == PhysicalType::FLOAT32);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			arena.SetNullConstant(step.out.slot, step.out.BankType());
			return;
		}
		const double v = ParseStringToFloat(batch.GetStringPtr(in.const_val), in.const_val.len, to_real);
		if (out_f32)
			arena.SetFloat32Constant(step.out.slot, static_cast<float>(v), false);
		else
			arena.SetDoubleConstant(step.out.slot, v, false);
		return;
	}

	auto exec_out = [&](auto out) {
		using OutT = std::decay_t<decltype(*out.data)>;
		const EvalStringRef *ip = in.data;
		const EvalValidityMask *in_v = in.validity;
		OutT *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
			{
				ov->set_null(row);
				return;
			}
			const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
			op_ptr[row] = static_cast<OutT>(ParseStringToFloat(batch.GetStringPtr(ref), ref.len, to_real));
			ov->set_valid(row);
		});
	};

	if (out_f32)
		exec_out(PrepareOutputView<float>(arena, step.out));
	else
		exec_out(PrepareOutputView<double>(arena, step.out));
}

void
CastBpcharTrimFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const InputView<EvalStringRef> in = ExtractInputView<EvalStringRef>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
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
	const EvalValidityMask *in_v = in.validity;
	EvalStringRef *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;
	FlatStringWriter writer(arena, step.out.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in.is_const_null || (in.has_nulls && in_v->row_is_null(row)))
		{
			ov->set_null(row);
			return;
		}
		const EvalStringRef ref = in.is_const ? in.const_val : ip[row];
		const char *ptr = EvalStringDataPtr(ref, writer.ArenaBase());
		const uint32_t tlen = TrimTrailingSpacesLen(ptr, ref.len);
		op_ptr[row] = writer.Store(ptr, tlen);
		ov->set_valid(row);
	});
}

void
CastReinterpretFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const PhysicalType in_bank = in_op.BankType();
	const PhysicalType out_bank = step.out.BankType();
	const bool in_const = arena.IsConstant(in_op.slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (in_bank == out_bank)
		{
			arena.CopyConstantSlot(step.out.slot, in_op.slot);
			return;
		}
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		switch (out_bank)
		{
			case PhysicalType::INT8:
			case PhysicalType::INT16:
			case PhysicalType::INT32:
			case PhysicalType::UINT32:
			case PhysicalType::INT64:
				EmitIntConstOperand(arena, step.out, ReadIntFromOperandRow(arena, in_op, 0), false);
				return;
			case PhysicalType::INT128:
				arena.SetInt128Constant(step.out.slot, ReadWideFromOperand(arena, in_op, 0), false);
				return;
			case PhysicalType::FLOAT32:
			{
				const float v = (in_bank == PhysicalType::FLOAT64)
					? static_cast<float>(arena.ConstantDouble(in_op.slot))
					: arena.ConstantFloat32(in_op.slot);
				arena.SetFloat32Constant(step.out.slot, v, false);
				return;
			}
			case PhysicalType::FLOAT64:
			{
				const double v = (in_bank == PhysicalType::FLOAT32)
					? static_cast<double>(arena.ConstantFloat32(in_op.slot))
					: arena.ConstantDouble(in_op.slot);
				arena.SetDoubleConstant(step.out.slot, v, false);
				return;
			}
			case PhysicalType::STRING:
				break;
			default:
				break;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);

	switch (out_bank)
	{
		case PhysicalType::INT8:
		case PhysicalType::INT16:
		case PhysicalType::INT32:
		case PhysicalType::UINT32:
		case PhysicalType::INT64:
		{
			IntSlotWriter writer;
			writer.Init(arena, step.out);
			const int64_t ic = (in_const && !ic_null) ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				writer.Write(row, in_const ? ic : ReadIntFromOperandRow(arena, in_op, row));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::INT128:
		{
			NumericWideInt *op128 = arena.EnsureInt128Slot(step.out.slot);
			const NumericWideInt *ip128 = (!in_const && in_bank == PhysicalType::INT128)
				? arena.TryInt128Slot(in_op.slot) : nullptr;
			const NumericWideInt ic128 = (in_const && !ic_null)
				? ReadWideFromOperand(arena, in_op, 0) : WideIntFromInt64(0);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op128[row] = in_const ? ic128 : (ip128 != nullptr ? ip128[row] : ReadWideFromOperand(arena, in_op, row));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::FLOAT32:
		{
			float *op_f32 = arena.EnsureFloat32Slot(step.out.slot);
			const float *ip_f32 = (!in_const && in_bank == PhysicalType::FLOAT32)
				? arena.EnsureFloat32Slot(in_op.slot) : nullptr;
			const double *ip_f64 = (!in_const && in_bank == PhysicalType::FLOAT64)
				? arena.EnsureDoubleSlot(in_op.slot) : nullptr;
			const float ic_f32 = (in_const && !ic_null)
				? (in_bank == PhysicalType::FLOAT64 ? static_cast<float>(arena.ConstantDouble(in_op.slot))
													: arena.ConstantFloat32(in_op.slot))
				: 0.0f;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op_f32[row] = in_const ? ic_f32 : (ip_f32 != nullptr ? ip_f32[row] : static_cast<float>(ip_f64[row]));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::FLOAT64:
		{
			double *op_dbl = arena.EnsureDoubleSlot(step.out.slot);
			const double *ip_dbl = (!in_const && in_bank == PhysicalType::FLOAT64)
				? arena.EnsureDoubleSlot(in_op.slot) : nullptr;
			const float *ip_f32 = (!in_const && in_bank == PhysicalType::FLOAT32)
				? arena.EnsureFloat32Slot(in_op.slot) : nullptr;
			const double ic_dbl = (in_const && !ic_null)
				? (in_bank == PhysicalType::FLOAT32 ? static_cast<double>(arena.ConstantFloat32(in_op.slot))
													: arena.ConstantDouble(in_op.slot))
				: 0.0;
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				op_dbl[row] = in_const ? ic_dbl : (ip_dbl != nullptr ? ip_dbl[row] : static_cast<double>(ip_f32[row]));
				out_v->set_valid(row);
			});
			return;
		}
		case PhysicalType::STRING:
		default:
		{
			EvalStringRef *op_str = arena.EnsureStringSlot(step.out.slot);
			const EvalStringRef *ip_str = !in_const ? arena.ReadFlatTypedSlot<EvalStringRef>(in_op.slot, batch.physical_count) : nullptr;
			const EvalStringRef ic_str = (in_const && !ic_null) ? arena.ConstantString(in_op.slot) : EvalStringRef{};
			FlatStringWriter writer(arena, step.out.slot);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (ic_null || (in_has && in_v->row_is_null(row)))
				{
					out_v->set_null(row);
					return;
				}
				const EvalStringRef ref = in_const ? ic_str : ip_str[row];
				const char *ptr = EvalStringDataPtr(ref, writer.ArenaBase());
				op_str[row] = writer.Store(ptr, ref.len);
				out_v->set_valid(row);
			});
			return;
		}
	}
}

}  // namespace

void
RegisterCastKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kCastIntToInt, "cast.int_to_int", CastIntToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToDec, "cast.int_to_dec", CastIntToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToInt, "cast.dec_to_int", CastDecToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToDec, "cast.dec_to_dec", CastDecToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToFloat, "cast.int_to_float", CastIntToFloatFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToInt, "cast.float_to_int", CastFloatToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToFloat, "cast.float_to_float", CastFloatToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToFloat, "cast.dec_to_float", CastDecToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToDec, "cast.float_to_dec", CastFloatToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastIntToStr, "cast.int_to_str", CastIntToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDecToStr, "cast.dec_to_str", CastDecToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastFloatToStr, "cast.float_to_str", CastFloatToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastBoolToStr, "cast.bool_to_str", CastBoolToStrFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastDateToTimestamp, "cast.date_to_timestamp", CastDateToTimestampFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastTimestampToDate, "cast.timestamp_to_date", CastTimestampToDateFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToInt, "cast.str_to_int", CastStrToIntFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToDec, "cast.str_to_dec", CastStrToDecFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastStrToFloat, "cast.str_to_float", CastStrToFloatFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCastBpcharTrim, "cast.bpchar_trim", CastBpcharTrimFn, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCastReinterpret, "cast.reinterpret", CastReinterpretFn, kPureNoThrow);
}

}  // namespace yaap::core::kernels
