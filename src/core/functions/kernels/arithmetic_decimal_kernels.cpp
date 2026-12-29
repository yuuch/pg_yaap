#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"
#include "util/simd_dispatch.hpp"

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace yaap::core::kernels {

namespace {

enum class ArithOp : uint8_t {
	ADD = 0,
	SUB = 1,
	MUL = 2,
	DIV = 3,
	MOD = 4,
};


/* =========================================================================
 * Decimal Scaled Int64 / Native Int128 Kernels
 * ========================================================================= */
/*
 * A row body that has to stay inside its loop.  Left to its own judgement the
 * compiler kept the body of the unary DECIMAL kernel as one call per row as
 * soon as it grew by a few instructions (the range check of a result).
 */
#if defined(__clang__) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11)
#define YAAP_ROW_BODY __attribute__((always_inline))
#else
#define YAAP_ROW_BODY
#endif

[[noreturn]] static inline void
ThrowDecOverflow64()
{
	ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
					   "numeric value out of range for 64-bit decimal");
}

/* Overflow of the 128-bit bank (a result beyond DECIMAL(38), or one that would
 * take the code of a special value): PostgreSQL would return the exact value,
 * which this bank cannot hold. */
[[noreturn]] static inline void
ThrowDecOverflow128()
{
	ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
					   "numeric value out of range for 128-bit decimal");
}

/* The row loops test one pair of bounds and leave the choice of the message to
 * this one call. */
[[noreturn]] static inline void
ThrowDecimalBankOverflow(bool bank128)
{
	if (bank128)
		ThrowDecOverflow128();
	ThrowDecOverflow64();
}

/*
 * A finite DECIMAL result for its bank: clear of that bank's special codes
 * (see DecimalFitsBank64 / DecimalFitsBank128), with the common case first: a
 * value that fits an int64 only has to be looked at in the 64-bit bank.
 */
inline bool
DecimalFitsBank(NumericWideInt value, bool bank128) noexcept
{
	if (WideIntFitsInt64(value))
	{
		const int64_t low = static_cast<int64_t>(WideIntLow64(value));
		return bank128 || Decimal64IsFinite(low);
	}
	return bank128 && value > kDecimalNegInfinity && value < kDecimalInfinity;
}

/* A DECIMAL result (computed in the 128-bit bank) stored as a constant in `out`.
 * A special value has a code of its own in the 64-bit bank. */
inline void
EmitDecimalConstant(EvalBatchArena &arena, const StepOperand &out, NumericWideInt val)
{
	if (out.BankType() == PhysicalType::INT128)
	{
		/* Only a finite value has to stay clear of the special codes. */
		if (YAAP_UNLIKELY(!IsDecimalSpecial(val) && !DecimalFitsBank128(val)))
			ThrowDecOverflow128();
		arena.SetInt128Constant(out.slot, val, false);
		return;
	}
	if (YAAP_UNLIKELY(IsDecimalSpecial(val)))
	{
		arena.SetInt64Constant(out.slot, DecimalNarrowTo64(val), false);
		return;
	}
	if (YAAP_UNLIKELY(!DecimalFitsBank64(val)))
		ThrowDecOverflow64();
	arena.SetInt64Constant(out.slot, static_cast<int64_t>(WideIntLow64(val)), false);
}

inline NumericWideInt
ReadDecimalConst(const EvalBatchArena &arena, const StepOperand &op) noexcept
{
	return ReadDecimalOperandConst(arena, op);
}

/* Column reader of a DECIMAL operand (or of an integer-bank operand). */
struct DecimalFlatReader {
	const NumericWideInt *w = nullptr;
	const int64_t *i64 = nullptr;
	const int32_t *i32 = nullptr;
	const int16_t *i16 = nullptr;
	const uint8_t *u8 = nullptr;
	const uint32_t *u32 = nullptr;
	/* A DECIMAL of the 64-bit bank: its special values keep their meaning. */
	bool dec64 = false;

	void Init(EvalBatchArena &arena, const StepOperand &op)
	{
		switch (op.BankType())
		{
			case PhysicalType::INT128: w = arena.TryInt128Slot(op.slot); break;
			case PhysicalType::INT64:  i64 = arena.TryInt64Slot(op.slot); break;
			case PhysicalType::INT32:  i32 = arena.TryInt32Slot(op.slot); break;
			case PhysicalType::INT16:  i16 = arena.TryInt16Slot(op.slot); break;
			case PhysicalType::INT8:   u8 = arena.TryUInt8Slot(op.slot); break;
			case PhysicalType::UINT32: u32 = arena.TryUInt32Slot(op.slot); break;
			default: break;
		}
		dec64 = (op.type.id == LogicalTypeId::DECIMAL && op.BankType() == PhysicalType::INT64);
	}

	/* HasSpecial: the 64-bit-bank codes of -Infinity / Infinity / NaN become the
	 * 128-bit-bank codes, instead of the huge finite numbers they look like. */
	template <bool HasSpecial>
	inline NumericWideInt Read(uint16_t row) const noexcept
	{
		if (w != nullptr)
			return w[row];
		if (i64 != nullptr)
			return (HasSpecial && dec64) ? DecimalWiden(i64[row]) : WideIntFromInt64(i64[row]);
		if (i32 != nullptr)
			return WideIntFromInt64(i32[row]);
		if (i16 != nullptr)
			return WideIntFromInt64(i16[row]);
		if (u8 != nullptr)
			return WideIntFromInt64(u8[row]);
		if (u32 != nullptr)
			return WideIntFromInt64(u32[row]);
		return WideIntFromInt64(0);
	}
};

/*
 * DECIMAL + - * / % on plain scaled integers, in the 128-bit bank.
 */
#define YAAP_DEC_ADD_CHECKED(a, b, out) (__builtin_add_overflow((a), (b), &(out)))
#define YAAP_DEC_SUB_CHECKED(a, b, out) (__builtin_sub_overflow((a), (b), &(out)))
#define YAAP_DEC_MUL_CHECKED(a, b, out) (WideIntMulOverflow((a), (b), &(out)))

/*
 * Quotient and remainder of (value * 10^exp) / divisor, truncated toward zero,
 * for 0 <= exp <= 38 and divisor != 0.  PostgreSQL's NUMERIC division scales
 * the dividend before it divides and has no width limit; here value * 10^exp
 * can need more than 128 bits while the quotient fits, so nothing multiplies
 * blindly.  A quotient that does not fit the bank raises instead of wrapping.
 */
struct DecimalDivQR {
	NumericWideInt q;
	NumericWideInt r;
};

inline unsigned __int128
DecimalMagnitude(NumericWideInt v) noexcept
{
	return v < 0 ? static_cast<unsigned __int128>(-(v + static_cast<NumericWideInt>(1))) + 1u
				 : static_cast<unsigned __int128>(v);
}

inline DecimalDivQR
DecimalScaledDiv(NumericWideInt value, int exp, NumericWideInt divisor)
{
	const bool neg = (value < 0) != (divisor < 0);
	const unsigned __int128 mag = DecimalMagnitude(value);
	const unsigned __int128 d = DecimalMagnitude(divisor);
	/* The largest magnitude of a finite number of the bank (the codes of
	 * Infinity and NaN are above it, and a quotient may not take them). */
	constexpr unsigned __int128 kBankMax = static_cast<unsigned __int128>(kDecimalInfinity) - 1u;
	constexpr unsigned __int128 kUnsignedMax = ~static_cast<unsigned __int128>(0);
	const auto finish = [&](unsigned __int128 q, unsigned __int128 rem) {
		const NumericWideInt sq = static_cast<NumericWideInt>(q);
		const NumericWideInt sr = static_cast<NumericWideInt>(rem);
		return DecimalDivQR{neg ? -sq : sq, value < 0 ? -sr : sr};
	};

	/* value * 10^exp in the unsigned range, one bit more than the bank. */
	unsigned __int128 scaled = 0;
	if (!WideUIntMulOverflow(mag, static_cast<unsigned __int128>(Pow10WideInt(exp)), &scaled))
	{
		const unsigned __int128 q = scaled / d;
		if (q > kBankMax)
			ThrowDecOverflow128();
		return finish(q, scaled % d);
	}

	/* value * 10^exp needs more than 128 bits, so exp is at least 1. */
	if (exp == 1)
	{
		/* The exponent cannot be split further; instead of scaling the dividend:
		 *   10 * mag / d = (mag / d) * 10 + (mag % d) * 10 / d,
		 * where the second term is a single decimal digit. */
		const unsigned __int128 whole = mag / d;
		const unsigned __int128 rest = mag % d;
		if (whole > kBankMax / 10)
			ThrowDecOverflow128();
		unsigned __int128 extra = 0;
		unsigned __int128 rem = 0;
		if (rest <= kUnsignedMax / 10)
		{
			extra = (rest * 10) / d;
			rem = (rest * 10) % d;
		}
		else
		{
			/* rest * 10 does not fit either (so d > rest > 10).  With
			 * d = 10 * tens + unit:
			 * q * d <= 10 * rest  <=>  q * tens + ceil(q * unit / 10) <= rest.
			 * rest / tens is at most a handful above that quotient. */
			const unsigned __int128 tens = d / 10;
			const unsigned __int128 unit = d % 10;
			unsigned __int128 q = rest / tens;
			while (q > 0 && q * tens + (q * unit + 9) / 10 > rest)
				--q;
			extra = q;
			rem = 10 * (rest - q * tens) - q * unit;
		}
		const unsigned __int128 q = whole * 10 + extra;
		if (q > kBankMax)
			ThrowDecOverflow128();
		return finish(q, rem);
	}

	/* Split the exponent (both halves are at least 1, so this terminates):
	 * v * 10^(a+b) / d = ((v * 10^a) / d) * 10^b + ((v * 10^a) % d) * 10^b / d. */
	const int low = exp / 2;
	const int high = exp - low;
	const DecimalDivQR head = DecimalScaledDiv(value, low, divisor);
	NumericWideInt q = WideIntFromInt64(0);
	if (WideIntMulOverflow(head.q, Pow10WideInt(high), &q))
		ThrowDecOverflow128();
	const DecimalDivQR tail = DecimalScaledDiv(head.r, high, divisor);
	if (__builtin_add_overflow(q, tail.q, &q) || q > kDecimalInfinity)
		ThrowDecOverflow128();
	return {q, tail.r};
}

/* value * 10^up in the 128-bit bank: a product beyond it raises instead of
 * wrapping (an operand brought to the scale of the result can be just as large
 * as a result). */
inline NumericWideInt
RescaleDecimalUpChecked(NumericWideInt value, int up)
{
	NumericWideInt res = value;
	if (YAAP_DEC_MUL_CHECKED(value, Pow10WideInt(up), res))
		ThrowDecOverflow128();
	return res;
}

/*
 * The divisions whose dividend l * 10^factor_exp cannot be formed as a plain
 * product.  Out of line on purpose: with this code inside, the finite
 * evaluation was too large for the compiler to keep it in the row loop, and
 * the common division paid one call more per row.
 */
inline NumericWideInt
RoundDecimalDivHalfAway(const DecimalDivQR &qr, NumericWideInt l, NumericWideInt r, unsigned __int128 d_mag)
{
	constexpr unsigned __int128 kBankMax = static_cast<unsigned __int128>(kDecimalInfinity) - 1u;
	const unsigned __int128 rem_mag = DecimalMagnitude(qr.r);
	unsigned __int128 q_mag = DecimalMagnitude(qr.q);
	if (rem_mag >= d_mag - rem_mag)
	{
		if (q_mag >= kBankMax)
			ThrowDecOverflow128();
		++q_mag;
	}
	const bool neg = (l < 0) != (r < 0);
	const NumericWideInt sq = static_cast<NumericWideInt>(q_mag);
	return neg ? -sq : sq;
}

__attribute__((noinline)) inline NumericWideInt
DecimalDivSlow(NumericWideInt l, NumericWideInt r, int factor_exp)
{
	if (factor_exp >= 0)
	{
		const DecimalDivQR qr = DecimalScaledDiv(l, factor_exp, r);
		return RoundDecimalDivHalfAway(qr, l, r, DecimalMagnitude(r));
	}
	const NumericWideInt scaled_r = RescaleDecimalUpChecked(r, -factor_exp);
	const DecimalDivQR qr = DecimalScaledDiv(l, 0, scaled_r);
	return RoundDecimalDivHalfAway(qr, l, scaled_r, DecimalMagnitude(scaled_r));
}

template <ArithOp Op>
inline NumericWideInt
DecimalBinOpEvalFiniteRaw(NumericWideInt l, NumericWideInt r, int lhs_scale, int rhs_scale, int out_scale)
{
	NumericWideInt res = WideIntFromInt64(0);
	if constexpr (Op == ArithOp::ADD)
	{
		if (lhs_scale < out_scale)
			l = RescaleDecimalUpChecked(l, out_scale - lhs_scale);
		if (rhs_scale < out_scale)
			r = RescaleDecimalUpChecked(r, out_scale - rhs_scale);
		if (YAAP_DEC_ADD_CHECKED(l, r, res))
			ThrowDecOverflow128();
		return res;
	}
	else if constexpr (Op == ArithOp::SUB)
	{
		if (lhs_scale < out_scale)
			l = RescaleDecimalUpChecked(l, out_scale - lhs_scale);
		if (rhs_scale < out_scale)
			r = RescaleDecimalUpChecked(r, out_scale - rhs_scale);
		if (YAAP_DEC_SUB_CHECKED(l, r, res))
			ThrowDecOverflow128();
		return res;
	}
	else if constexpr (Op == ArithOp::MUL)
	{
		if (YAAP_DEC_MUL_CHECKED(l, r, res))
			ThrowDecOverflow128();
		const int prod_scale = lhs_scale + rhs_scale;
		if (prod_scale > out_scale)
			return res / Pow10WideInt(prod_scale - out_scale);
		if (out_scale > prod_scale)
			return RescaleDecimalUpChecked(res, out_scale - prod_scale);
		return res;
	}
	else if constexpr (Op == ArithOp::DIV)
	{
		if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		const int factor_exp = out_scale + rhs_scale - lhs_scale;
		/* (l * 10^factor_exp) / r rounded half away from zero (PostgreSQL
		 * numeric_div semantics) when that product cannot overflow: a 64-bit
		 * magnitude times at most 10^18 fits the bank. */
		if (factor_exp >= 0 && WideIntFitsInt64(l) && factor_exp <= 18)
		{
			const NumericWideInt num = WideIntMul(l, Pow10WideSmall(factor_exp));
			NumericWideInt q = num / r;
			const NumericWideInt rem = num % r;
			const unsigned __int128 rem_mag = DecimalMagnitude(rem);
			const unsigned __int128 d_mag = DecimalMagnitude(r);
			if (rem_mag >= d_mag - rem_mag)
			{
				const bool neg = (l < 0) != (r < 0);
				q = neg ? (q - WideIntFromInt64(1)) : (q + WideIntFromInt64(1));
			}
			return q;
		}
		return DecimalDivSlow(l, r, factor_exp);
	}
	else
	{
		if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (lhs_scale < out_scale)
			l = RescaleDecimalUpChecked(l, out_scale - lhs_scale);
		if (rhs_scale < out_scale)
			r = RescaleDecimalUpChecked(r, out_scale - rhs_scale);
		return l % r;
	}
}

/*
 * The finite operands are plain scaled integers, so the result is a number; it
 * must also stay clear of the bank's special codes (see DecimalFitsBank128),
 * which a result beyond DECIMAL(38) can reach.
 */
template <ArithOp Op>
inline NumericWideInt
DecimalBinOpEvalFinite(NumericWideInt l, NumericWideInt r, int lhs_scale, int rhs_scale, int out_scale)
{
	const NumericWideInt res = DecimalBinOpEvalFiniteRaw<Op>(l, r, lhs_scale, rhs_scale, out_scale);
	if (YAAP_UNLIKELY(!DecimalFitsBank128(res)))
		ThrowDecOverflow128();
	return res;
}

/*
 * DECIMAL + - * / % with an operand that is -Infinity, Infinity or NaN, by
 * PostgreSQL's rules:
 *
 *   NaN op anything = NaN          Inf + Inf = Inf        Inf - Inf = NaN
 *   Inf + finite = Inf             finite - Inf = -Inf    Inf * 0 = NaN
 *   Inf * Inf = Inf of the sign    Inf / finite = Inf     Inf / Inf = NaN
 *   finite / Inf = 0               Inf % anything = NaN   finite % Inf = finite
 *   Inf / 0 and Inf % 0 raise "division by zero"; NaN / 0 and NaN % 0 are NaN
 *
 * Operands and result are 128-bit-bank codes.
 */
template <ArithOp Op>
inline NumericWideInt
DecimalSpecialArith(NumericWideInt l, NumericWideInt r, int lhs_scale, int out_scale)
{
	const DecimalSpecial ls = DecimalClassify(l);
	const DecimalSpecial rs = DecimalClassify(r);
	const bool l_special = ls != DecimalSpecial::kNone;
	const bool r_special = rs != DecimalSpecial::kNone;
	/* The sign that the result of an operation with an infinity takes: that of
	 * the infinity, or of the finite operand. */
	const bool l_pos = l_special ? (ls == DecimalSpecial::kPosInf) : (l > WideIntFromInt64(0));
	const bool r_pos = r_special ? (rs == DecimalSpecial::kPosInf) : (r > WideIntFromInt64(0));
	const bool any_nan = ls == DecimalSpecial::kNaN || rs == DecimalSpecial::kNaN;
	constexpr NumericWideInt kNaN = kDecimalNaN;
	/* Only called with at least one special operand. */
	if constexpr (Op == ArithOp::ADD)
	{
		if (any_nan)
			return kNaN;
		if (l_special && r_special)
			return l_pos == r_pos ? DecimalInfinity(l_pos) : kNaN;
		return l_special ? l : r;
	}
	else if constexpr (Op == ArithOp::SUB)
	{
		if (any_nan)
			return kNaN;
		if (l_special && r_special)
			return l_pos == r_pos ? kNaN : DecimalInfinity(l_pos);
		return l_special ? l : DecimalInfinity(!r_pos);
	}
	else if constexpr (Op == ArithOp::MUL)
	{
		if (any_nan)
			return kNaN;
		if (l_special && r_special)
			return DecimalInfinity(l_pos == r_pos);
		if (l_special)
			return (r == WideIntFromInt64(0)) ? kNaN : DecimalInfinity(l_pos == r_pos);
		if (l == WideIntFromInt64(0))
			return kNaN;
		return DecimalInfinity(r_pos == l_pos);
	}
	else if constexpr (Op == ArithOp::DIV)
	{
		if (any_nan)
			return kNaN;
		if (r == WideIntFromInt64(0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (l_special)
			return r_special ? kNaN : DecimalInfinity(l_pos == r_pos);
		return WideIntFromInt64(0);
	}
	else
	{
		if (any_nan)
			return kNaN;
		if (r == WideIntFromInt64(0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (l_special)
			return kNaN;
		/* finite % Infinity is the finite value, at the scale of the result. */
		NumericWideInt res = l;
		if (lhs_scale < out_scale)
			res = RescaleDecimalUpChecked(res, out_scale - lhs_scale);
		return res;
	}
}

/* HasSpecial: an operand may be -Infinity / Infinity / NaN (128-bit-bank codes). */
template <ArithOp Op, bool HasSpecial>
inline NumericWideInt
DecimalBinOpEval(NumericWideInt l, NumericWideInt r, int lhs_scale, int rhs_scale, int out_scale)
{
	if constexpr (HasSpecial)
	{
		if (YAAP_UNLIKELY(IsDecimalSpecial(l) || IsDecimalSpecial(r)))
			return DecimalSpecialArith<Op>(l, r, lhs_scale, out_scale);
	}
	return DecimalBinOpEvalFinite<Op>(l, r, lhs_scale, rhs_scale, out_scale);
}

/* Row at a time DECIMAL + - * / %: the batches the tight loops do not take, and
 * every batch once an operand may hold a special value (HasSpecial). */
template <ArithOp Op, bool HasSpecial>
static inline void
DecimalBinaryFnRows(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step,
					const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const int lhs_scale = lhs_op.type.scale;
	const int rhs_scale = rhs_op.type.scale;
	const int out_scale = step.out.type.scale;
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	const NumericWideInt lc_wide = (l_const && !lc_null) ? ReadDecimalConst(arena, lhs_op) : WideIntFromInt64(0);
	const NumericWideInt rc_wide = (r_const && !rc_null) ? ReadDecimalConst(arena, rhs_op) : WideIntFromInt64(0);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, batch.physical_count);
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);
	DecimalFlatReader l_reader;
	DecimalFlatReader r_reader;
	if (!l_const)
		l_reader.Init(arena, lhs_op);
	if (!r_const)
		r_reader.Init(arena, rhs_op);
	bool any_special = false;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) YAAP_ROW_BODY {
		if (lc_null || rc_null || (l_has && l_v->row_is_null(row)) || (r_has && r_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt lv = l_const ? lc_wide : l_reader.Read<HasSpecial>(row);
		const NumericWideInt rv = r_const ? rc_wide : r_reader.Read<HasSpecial>(row);
		const NumericWideInt res = DecimalBinOpEval<Op, HasSpecial>(lv, rv, lhs_scale, rhs_scale, out_scale);
		if constexpr (HasSpecial)
			any_special |= IsDecimalSpecial(res);
		if (out_is_128)
		{
			wdst[row] = res;
		}
		else if constexpr (HasSpecial)
		{
			if (YAAP_UNLIKELY(IsDecimalSpecial(res)))
			{
				/* The 64-bit bank has its own codes for -Infinity / Infinity / NaN. */
				idst[row] = DecimalNarrowTo64(res);
			}
			else
			{
				if (YAAP_UNLIKELY(!DecimalFitsBank64(res)))
					ThrowDecOverflow64();
				idst[row] = static_cast<int64_t>(WideIntLow64(res));
			}
		}
		else
		{
			if (YAAP_UNLIKELY(!DecimalFitsBank64(res)))
				ThrowDecOverflow64();
			idst[row] = static_cast<int64_t>(WideIntLow64(res));
		}
		out_v->set_valid(row);
	});
	if constexpr (HasSpecial)
		arena.SetDecimalMayHaveSpecial(step.out.slot, any_special);
}

/*
 * DECIMAL + - * / % on plain scaled integers: the tight loops for the 64-bit and
 * the 128-bit bank.  Nothing in it knows a special NUMERIC value, so it is only
 * entered for operands that hold none (see DecimalBinaryFn).
 */
template <ArithOp Op>
void
DecimalBinaryFnFast(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const int lhs_scale = lhs_op.type.scale;
	const int rhs_scale = rhs_op.type.scale;
	const int out_scale = step.out.type.scale;
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		EmitDecimalConstant(arena, step.out,
						   DecimalBinOpEvalFinite<Op>(ReadDecimalConst(arena, lhs_op), ReadDecimalConst(arena, rhs_op),
												 lhs_scale, rhs_scale, out_scale));
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		arena.SetNullConstant(step.out.slot, out_bank);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();
	const bool exact_aligned =
		(Op == ArithOp::MUL && lhs_scale + rhs_scale == out_scale) ||
		((Op == ArithOp::ADD || Op == ArithOp::SUB) &&
		 lhs_scale == out_scale && rhs_scale == out_scale);

	int64_t lc_orig = 0, lc_scaled = 0;
	int64_t rc_orig = 0, rc_scaled = 0;
	bool add_sub_const_rescaled = false;
	if constexpr (Op == ArithOp::ADD || Op == ArithOp::SUB)
	{
		if (!out_is_128 && l_bank == PhysicalType::INT64 && r_bank == PhysicalType::INT64 && l_const != r_const)
		{
			if (!l_const && r_const && lhs_scale == out_scale && rhs_scale < out_scale &&
				!arena.ConstantIsNull(rhs_op.slot))
			{
				rc_orig = arena.ConstantInt64(rhs_op.slot);
				int64_t mult = 1;
				add_sub_const_rescaled =
					Pow10Int64(out_scale - rhs_scale, mult) &&
					!__builtin_mul_overflow(rc_orig, mult, &rc_scaled);
			}
			else if (l_const && !r_const && rhs_scale == out_scale && lhs_scale < out_scale &&
					 !arena.ConstantIsNull(lhs_op.slot))
			{
				lc_orig = arena.ConstantInt64(lhs_op.slot);
				int64_t mult = 1;
				add_sub_const_rescaled =
					Pow10Int64(out_scale - lhs_scale, mult) &&
					!__builtin_mul_overflow(lc_orig, mult, &lc_scaled);
			}
		}
	}

	const uint16_t count = batch.physical_count;
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, count);
	const bool dense = batch.IsDenseForArithmetic(ctx);
	const bool in_place = (!l_const && step.out.slot == lhs_op.slot) ||
						  (!r_const && step.out.slot == rhs_op.slot);

	if constexpr (Op == ArithOp::ADD || Op == ArithOp::SUB || Op == ArithOp::MUL)
	{
		if (dense && !out_is_128 && (exact_aligned || add_sub_const_rescaled) &&
			l_bank == PhysicalType::INT64 && r_bank == PhysicalType::INT64)
		{
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);

			if (!l_const && !r_const)
			{
				PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (Op == ArithOp::MUL)
					? (SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					/* Below 2^61 (not 2^62): a sum of two such magnitudes then stays
					 * clear of the 64-bit bank's special codes as well. */
					: ((fold_l | fold_r) < (1ULL << 61));
				if (YAAP_LIKELY(safe))
				{
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] * rp[r];
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] + rp[r];
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] - rp[r];
					return;
				}
				if (!in_place)
				{
					uint8_t ov = 0;
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_mul_overflow(lp[r], rp[r], &out_ptr[r]));
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_add_overflow(lp[r], rp[r], &out_ptr[r]));
					else
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_sub_overflow(lp[r], rp[r], &out_ptr[r]));
					/* No int64 overflow is not enough: a result can still be one of
					 * the 64-bit bank's special codes (a magnitude that reaches
					 * Infinity's), which the row-wise evaluation below rejects. */
					if (YAAP_UNLIKELY(ov != 0 ||
						MaxSignMagnitudeFold(out_ptr, count) >= static_cast<uint64_t>(kDecimal64Infinity)))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_v->row_is_valid(row))
							{
								const NumericWideInt w = DecimalBinOpEvalFinite<Op>(
									WideIntFromInt64(lp[row]), WideIntFromInt64(rp[row]),
									lhs_scale, rhs_scale, out_scale);
								if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
									ThrowDecOverflow64();
								out_ptr[row] = static_cast<int64_t>(WideIntLow64(w));
							}
						});
					}
					return;
				}
			}
			else if (!l_const && r_const)
			{
				PropagateUnaryNullsKnown(out_v, l_v, l_has, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t r_orig = add_sub_const_rescaled ? rc_orig : arena.ConstantInt64(rhs_op.slot);
				const int64_t rc = add_sub_const_rescaled ? rc_scaled : r_orig;
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = FoldInt64SignMagnitude(rc);
				const bool safe = (Op == ArithOp::MUL)
					? (rc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					/* Below 2^61 (not 2^62): a sum of two such magnitudes then stays
					 * clear of the 64-bit bank's special codes as well. */
					: ((fold_l | fold_r) < (1ULL << 61));
				if (YAAP_LIKELY(safe))
				{
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] * rc;
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] + rc;
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] - rc;
					return;
				}
				if (!in_place)
				{
					uint8_t ov = 0;
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_mul_overflow(lp[r], rc, &out_ptr[r]));
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_add_overflow(lp[r], rc, &out_ptr[r]));
					else
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_sub_overflow(lp[r], rc, &out_ptr[r]));
					/* No int64 overflow is not enough: a result can still be one of
					 * the 64-bit bank's special codes (a magnitude that reaches
					 * Infinity's), which the row-wise evaluation below rejects. */
					if (YAAP_UNLIKELY(ov != 0 ||
						MaxSignMagnitudeFold(out_ptr, count) >= static_cast<uint64_t>(kDecimal64Infinity)))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_v->row_is_valid(row))
							{
								const NumericWideInt w = DecimalBinOpEvalFinite<Op>(
									WideIntFromInt64(lp[row]), WideIntFromInt64(r_orig),
									lhs_scale, rhs_scale, out_scale);
								if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
									ThrowDecOverflow64();
								out_ptr[row] = static_cast<int64_t>(WideIntLow64(w));
							}
						});
					}
					return;
				}
			}
			else if (l_const && !r_const)
			{
				PropagateUnaryNullsKnown(out_v, r_v, r_has, count);
				const int64_t l_orig = add_sub_const_rescaled ? lc_orig : arena.ConstantInt64(lhs_op.slot);
				const int64_t lc = add_sub_const_rescaled ? lc_scaled : l_orig;
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = FoldInt64SignMagnitude(lc);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (Op == ArithOp::MUL)
					? (lc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					/* Below 2^61 (not 2^62): a sum of two such magnitudes then stays
					 * clear of the 64-bit bank's special codes as well. */
					: ((fold_l | fold_r) < (1ULL << 61));
				if (YAAP_LIKELY(safe))
				{
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc * rp[r];
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc + rp[r];
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc - rp[r];
					return;
				}
				if (!in_place)
				{
					uint8_t ov = 0;
					if constexpr (Op == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_mul_overflow(lc, rp[r], &out_ptr[r]));
					else if constexpr (Op == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_add_overflow(lc, rp[r], &out_ptr[r]));
					else
						for (uint16_t r = 0; r < count; ++r) ov |= static_cast<uint8_t>(__builtin_sub_overflow(lc, rp[r], &out_ptr[r]));
					/* No int64 overflow is not enough: a result can still be one of
					 * the 64-bit bank's special codes (a magnitude that reaches
					 * Infinity's), which the row-wise evaluation below rejects. */
					if (YAAP_UNLIKELY(ov != 0 ||
						MaxSignMagnitudeFold(out_ptr, count) >= static_cast<uint64_t>(kDecimal64Infinity)))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_v->row_is_valid(row))
							{
								const NumericWideInt w = DecimalBinOpEvalFinite<Op>(
									WideIntFromInt64(l_orig), WideIntFromInt64(rp[row]),
									lhs_scale, rhs_scale, out_scale);
								if (YAAP_UNLIKELY(!DecimalFitsBank64(w)))
									ThrowDecOverflow64();
								out_ptr[row] = static_cast<int64_t>(WideIntLow64(w));
							}
						});
					}
					return;
				}
			}
		}
		else if (dense && out_is_128 && exact_aligned)
		{
			NumericWideInt *__restrict out_ptr = arena.EnsureInt128Slot(step.out.slot);
			auto wide_fits_i64 = [](const NumericWideInt *__restrict wp, uint16_t n) noexcept -> bool {
				uint64_t hi_or = 0;
				for (uint16_t r = 0; r < n; ++r)
				{
					const int64_t lo = static_cast<int64_t>(wp[r]);
					const int64_t hi = static_cast<int64_t>(static_cast<unsigned __int128>(wp[r]) >> 64);
					hi_or |= static_cast<uint64_t>(hi ^ (lo >> 63));
				}
				return hi_or == 0;
			};

			if constexpr (Op == ArithOp::MUL)
			{
				if (l_bank == PhysicalType::INT64 && r_bank == PhysicalType::INT64)
				{
					if (!l_const && !r_const)
					{
						PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
						const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
						const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
						for (uint16_t r = 0; r < count; ++r)
							out_ptr[r] = static_cast<NumericWideInt>(lp[r]) * static_cast<NumericWideInt>(rp[r]);
						return;
					}
					if (!l_const && r_const && !arena.ConstantIsNull(rhs_op.slot))
					{
						PropagateUnaryNullsKnown(out_v, l_v, l_has, count);
						const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
						const NumericWideInt rc = static_cast<NumericWideInt>(arena.ConstantInt64(rhs_op.slot));
						for (uint16_t r = 0; r < count; ++r)
							out_ptr[r] = static_cast<NumericWideInt>(lp[r]) * rc;
						return;
					}
					if (l_const && !r_const && !arena.ConstantIsNull(lhs_op.slot))
					{
						PropagateUnaryNullsKnown(out_v, r_v, r_has, count);
						const NumericWideInt lc = static_cast<NumericWideInt>(arena.ConstantInt64(lhs_op.slot));
						const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
						for (uint16_t r = 0; r < count; ++r)
							out_ptr[r] = lc * static_cast<NumericWideInt>(rp[r]);
						return;
					}
				}
				else if (!l_const && !r_const &&
						 ((l_bank == PhysicalType::INT128 && r_bank == PhysicalType::INT64) ||
						  (l_bank == PhysicalType::INT64 && r_bank == PhysicalType::INT128)))
				{
					const NumericWideInt *__restrict wp = (l_bank == PhysicalType::INT128)
						? arena.EnsureInt128Slot(lhs_op.slot)
						: arena.EnsureInt128Slot(rhs_op.slot);
					const int64_t *__restrict ip = (l_bank == PhysicalType::INT64)
						? arena.EnsureInt64Slot(lhs_op.slot)
						: arena.EnsureInt64Slot(rhs_op.slot);
					if (YAAP_LIKELY(wide_fits_i64(wp, count)))
					{
						PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
						for (uint16_t r = 0; r < count; ++r)
							out_ptr[r] = static_cast<NumericWideInt>(static_cast<int64_t>(wp[r])) *
										 static_cast<NumericWideInt>(ip[r]);
						return;
					}
				}
			}
			else if constexpr (Op == ArithOp::ADD || Op == ArithOp::SUB)
			{
				if (!l_const && !r_const &&
					l_bank == PhysicalType::INT128 && r_bank == PhysicalType::INT128)
				{
					const NumericWideInt *__restrict lp = arena.EnsureInt128Slot(lhs_op.slot);
					const NumericWideInt *__restrict rp = arena.EnsureInt128Slot(rhs_op.slot);
					if (YAAP_LIKELY(wide_fits_i64(lp, count) && wide_fits_i64(rp, count)))
					{
						PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
						if constexpr (Op == ArithOp::ADD)
						{
							for (uint16_t r = 0; r < count; ++r)
								out_ptr[r] = lp[r] + rp[r];
						}
						else
						{
							for (uint16_t r = 0; r < count; ++r)
								out_ptr[r] = lp[r] - rp[r];
						}
						return;
					}
				}
			}
		}
	}

	DecimalBinaryFnRows<Op, false>(ctx, batch, step, program);
}

template <ArithOp Op>
void
DecimalBinaryFnSlow(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const int lhs_scale = lhs_op.type.scale;
	const int rhs_scale = rhs_op.type.scale;
	const int out_scale = step.out.type.scale;
	const PhysicalType out_bank = step.out.BankType();
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			arena.SetDecimalMayHaveSpecial(step.out.slot, false);
			return;
		}
		const NumericWideInt res = DecimalBinOpEval<Op, true>(
			ReadDecimalConst(arena, lhs_op), ReadDecimalConst(arena, rhs_op),
			lhs_scale, rhs_scale, out_scale);
		EmitDecimalConstant(arena, step.out, res);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		arena.SetNullConstant(step.out.slot, out_bank);
		arena.SetDecimalMayHaveSpecial(step.out.slot, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!l_const)
		EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const)
		EnsureMaterializedFlat(arena, rhs_op);
	DecimalBinaryFnRows<Op, true>(ctx, batch, step, program);
}

enum class DecimalUnaryKind : uint8_t { NEG, ABS, ROUND, FLOOR, CEIL, RESCALE };

/* -x, abs(x), round(x[, n]), floor(x), ceil(x) and the rescale of a cast, for a
 * finite scaled integer (128-bit-bank value). */
template <DecimalUnaryKind Kind>
static inline NumericWideInt
DecimalUnaryEvalFinite(NumericWideInt v, int in_scale, int out_scale, int target_digits)
{
	if constexpr (Kind == DecimalUnaryKind::NEG)
	{
		return -v;
	}
	else if constexpr (Kind == DecimalUnaryKind::ABS)
	{
		return v < WideIntFromInt64(0) ? -v : v;
	}
	else if constexpr (Kind == DecimalUnaryKind::RESCALE)
	{
		if (out_scale == in_scale)
			return v;
		if (out_scale > in_scale)
			return RescaleDecimalUpChecked(v, out_scale - in_scale);
		return v / Pow10WideInt(in_scale - out_scale);
	}
	else if constexpr (Kind == DecimalUnaryKind::FLOOR || Kind == DecimalUnaryKind::CEIL)
	{
		if (in_scale <= 0)
			return v;
		const NumericWideInt div = Pow10WideInt(in_scale);
		NumericWideInt q = v / div;
		const NumericWideInt r = v % div;
		if constexpr (Kind == DecimalUnaryKind::FLOOR)
		{
			if (r < WideIntFromInt64(0))
				q = q - WideIntFromInt64(1);
		}
		else
		{
			if (r > WideIntFromInt64(0))
				q = q + WideIntFromInt64(1);
		}
		if (out_scale > 0)
			q = RescaleDecimalUpChecked(q, out_scale);
		return q;
	}
	else
	{
		/* The rounding halves use quotient + remainder comparison so large
		 * scale-38 values near the 128-bit ceiling cannot overflow (abs_v + half).
		 * Clamp target_digits to out_scale and rescale up to out_scale when
		 * rounding to fewer fractional digits than the output slot's scale. */
		const int eff_digits = std::min(target_digits, out_scale);
		const int res_scale = std::max(0, eff_digits);
		NumericWideInt res;
		if (eff_digits >= in_scale)
		{
			res = RescaleDecimalUpChecked(v, eff_digits - in_scale);
		}
		else
		{
			const bool is_neg = (v < WideIntFromInt64(0));
			const NumericWideInt abs_v = is_neg ? -v : v;
			if (eff_digits >= 0)
			{
				const int diff = in_scale - eff_digits;
				if (diff >= 39)
					res = WideIntFromInt64(0);
				else
				{
					const NumericWideInt div = Pow10WideInt(diff);
					const NumericWideInt half = div / WideIntFromInt64(2);
					NumericWideInt q = abs_v / div;
					if (abs_v % div >= half)
						q = q + WideIntFromInt64(1);
					res = is_neg ? -q : q;
				}
			}
			else
			{
				const int64_t neg_digits64 = -static_cast<int64_t>(eff_digits);
				if (static_cast<int64_t>(in_scale) + neg_digits64 >= 39)
					res = WideIntFromInt64(0);
				else
				{
					const int neg_digits = static_cast<int>(neg_digits64);
					const NumericWideInt div = Pow10WideInt(in_scale + neg_digits);
					const NumericWideInt half = div / WideIntFromInt64(2);
					NumericWideInt mag_q = abs_v / div;
					if (abs_v % div >= half)
						mag_q = mag_q + WideIntFromInt64(1);
					const NumericWideInt q = is_neg ? -mag_q : mag_q;
					res = RescaleDecimalUpChecked(q, neg_digits);
				}
			}
		}
		if (out_scale > res_scale)
			res = RescaleDecimalUpChecked(res, out_scale - res_scale);
		return res;
	}
}

/* -Infinity / Infinity / NaN through a unary DECIMAL operation: negation swaps
 * the sign of an infinity (-INT128_MIN would otherwise wrap onto itself), abs()
 * of NaN is NaN and of an infinity +Infinity, rounding and rescaling keep both. */
template <DecimalUnaryKind Kind>
inline NumericWideInt
DecimalUnarySpecial(NumericWideInt v) noexcept
{
	if constexpr (Kind == DecimalUnaryKind::NEG)
		return DecimalClassify(v) == DecimalSpecial::kNaN ? kDecimalNaN
														  : DecimalInfinity(v < WideIntFromInt64(0));
	else if constexpr (Kind == DecimalUnaryKind::ABS)
		return DecimalClassify(v) == DecimalSpecial::kNaN ? kDecimalNaN : kDecimalInfinity;
	else
		return v;
}

/* The rows of a unary DECIMAL operation whose input may hold a special value. */
template <DecimalUnaryKind Kind>
static inline void
DecimalUnaryRowsSpecial(EvalCtx &ctx,
						EvalBatch &batch,
						const StepOperand &in_op,
						const StepOperand &out,
						const EvalValidityMask *in_v,
						bool in_has,
						int in_scale,
						int out_scale,
						int target_digits)
{
	EvalBatchArena &arena = *batch.arena;
	EvalValidityMask *out_v = arena.EnsureValiditySlot(out.slot);
	const bool out_is_128 = (out.BankType() == PhysicalType::INT128);
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(out.slot);
	DecimalFlatReader in_reader;
	in_reader.Init(arena, in_op);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in_has && in_v->row_is_null(row))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt v = in_reader.Read<true>(row);
		const bool v_special = IsDecimalSpecial(v);
		const NumericWideInt res = v_special
			? DecimalUnarySpecial<Kind>(v)
			: DecimalUnaryEvalFinite<Kind>(v, in_scale, out_scale, target_digits);
		if (out_is_128)
		{
			/* Only a finite result has to stay clear of the special codes. */
			if (YAAP_UNLIKELY(!v_special && !DecimalFitsBank128(res)))
				ThrowDecOverflow128();
			wdst[row] = res;
		}
		else
		{
			idst[row] = DecimalNarrowTo64(res);
		}
		out_v->set_valid(row);
	});
}

/*
 * DECIMAL -x, abs(x), round(x[, n]), floor(x), ceil(x) and the rescale of a
 * cast, row at a time.  The loop is the one for finite inputs; an input vector
 * that may hold a special NUMERIC value takes DecimalUnaryRowsSpecial.  -NaN is
 * NaN, -(-Infinity) is Infinity, abs(NaN) is NaN, abs(-Infinity) is Infinity,
 * and rounding and rescaling keep both, as in PostgreSQL.
 */
template <DecimalUnaryKind Kind>
void
DecimalUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const int in_scale = in_op.type.scale;
	const int out_scale = step.out.type.scale;
	const PhysicalType out_bank = step.out.BankType();
	const bool out_is_128 = (out_bank == PhysicalType::INT128);
	int target_digits = 0;
	if constexpr (Kind == DecimalUnaryKind::ROUND)
	{
		if (step.n_args >= 2)
		{
			const StepOperand &dig_op = program.GetArg(step, 1);
			if (arena.IsConstant(dig_op.slot))
			{
				if (arena.ConstantIsNull(dig_op.slot))
				{
					if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
					{
						arena.SetNullConstant(step.out.slot, out_bank);
					}
					else
					{
						EvalValidityMask *ov = arena.EnsureValiditySlot(step.out.slot);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) { ov->set_null(row); });
					}
					return;
				}
				target_digits = static_cast<int>(ReadIntFromOperandRow(arena, dig_op, 0));
			}
			else
			{
				/* Defensive kernel path for direct 2-arg kRoundDec with non-constant
				 * digits: evaluate per-row digits and propagate per-row NULLs.
				 * (FunctionBinder currently routes variable-digit ROUND(numeric, int)
				 * to PG host dispatch because PostgreSQL numeric preserves per-row dscale.) */
				arena.ClearConstant(step.out.slot);
				if (arena.IsConstant(in_op.slot))
					arena.MaterializeConstant(in_op.slot);
				EnsureMaterializedFlat(arena, in_op);
				EnsureMaterializedFlat(arena, dig_op);
				const EvalValidityMask *in_v = arena.TryValiditySlot(in_op.slot);
				const EvalValidityMask *dig_v = arena.TryValiditySlot(dig_op.slot);
				const bool in_has = ColumnHasNulls(in_v, batch.physical_count);
				const bool dig_has = ColumnHasNulls(dig_v, batch.physical_count);
				const bool in_may = DecimalOperandMayHaveSpecial(ctx, arena, in_op);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
				int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);
				DecimalFlatReader in_reader;
				in_reader.Init(arena, in_op);
				bool overflow = false;
				batch.ForEachActiveRow(ctx, [&](uint16_t row) YAAP_ROW_BODY {
					if ((in_has && in_v->row_is_null(row)) ||
						(dig_has && dig_v->row_is_null(row)))
					{
						out_v->set_null(row);
						return;
					}
					const int row_digits = static_cast<int>(ReadIntFromOperandRow(arena, dig_op, row));
					NumericWideInt res;
					if (in_may)
					{
						const NumericWideInt raw = in_reader.Read<true>(row);
						res = IsDecimalSpecial(raw)
							? DecimalUnarySpecial<Kind>(raw)
							: DecimalUnaryEvalFinite<Kind>(raw, in_scale, out_scale, row_digits);
						if (IsDecimalSpecial(res))
						{
							if (out_is_128)
								wdst[row] = res;
							else
								idst[row] = DecimalNarrowTo64(res);
							out_v->set_valid(row);
							return;
						}
					}
					else
					{
						res = DecimalUnaryEvalFinite<Kind>(
							in_reader.Read<false>(row), in_scale, out_scale, row_digits);
					}
					if (YAAP_UNLIKELY(!DecimalFitsBank(res, out_is_128)))
					{
						overflow = true;
						return;
					}
					if (out_is_128)
						wdst[row] = res;
					else
						idst[row] = static_cast<int64_t>(WideIntLow64(res));
					out_v->set_valid(row);
				});
				if (in_may)
					arena.SetDecimalMayHaveSpecial(step.out.slot, true);
				if (YAAP_UNLIKELY(overflow))
					ThrowDecimalBankOverflow(out_is_128);
				return;
			}
		}
		else
		{
			target_digits = step.bind_data.AsRoundDigits();
		}
	}

	/* The finite value of one row (the same evaluation as in the row-at-a-time
	 * path for special values, checked steps included). */
	auto eval_val = [&](NumericWideInt v) -> NumericWideInt {
		return DecimalUnaryEvalFinite<Kind>(v, in_scale, out_scale, target_digits);
	};

	/* Only an input that may hold a special NUMERIC value looks for one. */
	const bool in_may = DecimalOperandMayHaveSpecial(ctx, arena, in_op);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && arena.IsConstant(in_op.slot))
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, out_bank);
			return;
		}
		if (in_may)
		{
			const NumericWideInt c = ReadDecimalConst(arena, in_op);
			EmitDecimalConstant(arena, step.out,
								IsDecimalSpecial(c) ? DecimalUnarySpecial<Kind>(c) : eval_val(c));
			return;
		}
		EmitDecimalConstant(arena, step.out, eval_val(ReadDecimalConst(arena, in_op)));
		return;
	}

	arena.ClearConstant(step.out.slot);
	/*
	 * Inside a CASE mask a constant input takes the row loop as well, and the
	 * reader takes its rows from the column: fill the column first.  (Left as a
	 * constant it read the column's stale content, so `coalesce(abs(-3.1::numeric), 5)`
	 * gave 0 and `case .. else round(3.14159::numeric, 1) end` gave 0.000.)
	 */
	if (arena.IsConstant(in_op.slot))
		arena.MaterializeConstant(in_op.slot);
	EnsureMaterializedFlat(arena, in_op);
	const EvalValidityMask *in_v = arena.TryValiditySlot(in_op.slot);
	const bool in_has = ColumnHasNulls(in_v, batch.physical_count);
	if (in_may)
	{
		DecimalUnaryRowsSpecial<Kind>(ctx, batch, in_op, step.out, in_v, in_has,
									  in_scale, out_scale, target_digits);
		/* A special value maps to a special value, a finite one to a finite one. */
		arena.SetDecimalMayHaveSpecial(step.out.slot, true);
		return;
	}
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	NumericWideInt *wdst = out_is_128 ? arena.EnsureInt128Slot(step.out.slot) : nullptr;
	int64_t *idst = out_is_128 ? nullptr : arena.EnsureInt64Slot(step.out.slot);
	DecimalFlatReader in_reader;
	in_reader.Init(arena, in_op);
	/* Raised after the loop: with the call out of the row body the compiler
	 * keeps the body inline (it was one call per row otherwise). */
	bool overflow = false;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) YAAP_ROW_BODY {
		if (in_has && in_v->row_is_null(row))
		{
			out_v->set_null(row);
			return;
		}
		const NumericWideInt res = eval_val(in_reader.Read<false>(row));
		if (YAAP_UNLIKELY(!DecimalFitsBank(res, out_is_128)))
		{
			overflow = true;
			return;
		}
		if (out_is_128)
		{
			wdst[row] = res;
		}
		else
		{
			idst[row] = static_cast<int64_t>(WideIntLow64(res));
		}
		out_v->set_valid(row);
	});
	if (YAAP_UNLIKELY(overflow))
		ThrowDecimalBankOverflow(out_is_128);
}


/*
 * DECIMAL + - * / %.
 *
 * Two paths, chosen once per batch from the vectors' property.  Neither operand
 * may hold a special NUMERIC value (the common case, and always so while the
 * query has not produced one): DecimalBinaryFnFast, whose tight loops only know
 * plain scaled integers.  Otherwise DecimalBinaryFnSlow, row at a time with the
 * PostgreSQL rules for -Infinity / Infinity / NaN.
 */
template <ArithOp Op>
void
DecimalBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_may = DecimalOperandMayHaveSpecial(ctx, arena, lhs_op);
	const bool r_may = DecimalOperandMayHaveSpecial(ctx, arena, rhs_op);
	if (!l_may && !r_may)
	{
		DecimalBinaryFnFast<Op>(ctx, batch, step, program);
		/* Finite op finite is finite: the output holds no special value either. */
		arena.SetDecimalMayHaveSpecial(step.out.slot, false);
		return;
	}
	DecimalBinaryFnSlow<Op>(ctx, batch, step, program);
}

}  // namespace

void RegisterArithmeticIntKernels(FunctionRegistry &reg);
void RegisterArithmeticFloatKernels(FunctionRegistry &reg);

void
RegisterArithmeticKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	RegisterArithmeticIntKernels(reg);
	RegisterArithmeticFloatKernels(reg);

	/* DECIMAL (scaled int64 + native INT128) */
	reg.RegisterKernel(NativeKernelId::kAddDec, "arith.add_dec", DecimalBinaryFn<ArithOp::ADD>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubDec, "arith.sub_dec", DecimalBinaryFn<ArithOp::SUB>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulDec, "arith.mul_dec", DecimalBinaryFn<ArithOp::MUL>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivDec, "arith.div_dec", DecimalBinaryFn<ArithOp::DIV>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModDec, "arith.mod_dec", DecimalBinaryFn<ArithOp::MOD>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegDec, "arith.neg_dec", DecimalUnaryFn<DecimalUnaryKind::NEG>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsDec, "arith.abs_dec", DecimalUnaryFn<DecimalUnaryKind::ABS>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kRoundDec, "arith.round_dec", DecimalUnaryFn<DecimalUnaryKind::ROUND>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kFloorDec, "arith.floor_dec", DecimalUnaryFn<DecimalUnaryKind::FLOOR>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kCeilDec, "arith.ceil_dec", DecimalUnaryFn<DecimalUnaryKind::CEIL>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kRescaleDec, "arith.rescale_dec", DecimalUnaryFn<DecimalUnaryKind::RESCALE>, kPureThrow);


	/* Core arithmetic overloads for binder / optimizer resolution */
	auto reg_bin = [&](LogicalTypeId tid, NativeKernelId add_k, NativeKernelId sub_k,
					   NativeKernelId mul_k, NativeKernelId div_k) {
		reg.RegisterOverload("+", {tid, tid}, tid, add_k);
		reg.RegisterOverload("-", {tid, tid}, tid, sub_k);
		reg.RegisterOverload("*", {tid, tid}, tid, mul_k);
		reg.RegisterOverload("/", {tid, tid}, tid, div_k);
	};
	reg_bin(LogicalTypeId::SMALLINT, NativeKernelId::kAddI16Checked, NativeKernelId::kSubI16Checked,
			NativeKernelId::kMulI16Checked, NativeKernelId::kDivI16Checked);
	reg_bin(LogicalTypeId::INTEGER, NativeKernelId::kAddI32Checked, NativeKernelId::kSubI32Checked,
			NativeKernelId::kMulI32Checked, NativeKernelId::kDivI32Checked);
	reg_bin(LogicalTypeId::BIGINT, NativeKernelId::kAddI64Checked, NativeKernelId::kSubI64Checked,
			NativeKernelId::kMulI64Checked, NativeKernelId::kDivI64Checked);
	reg_bin(LogicalTypeId::DECIMAL, NativeKernelId::kAddDec, NativeKernelId::kSubDec,
			NativeKernelId::kMulDec, NativeKernelId::kDivDec);
	reg_bin(LogicalTypeId::REAL, NativeKernelId::kAddF32, NativeKernelId::kSubF32,
			NativeKernelId::kMulF32, NativeKernelId::kDivF32);
	reg_bin(LogicalTypeId::DOUBLE, NativeKernelId::kAddF64, NativeKernelId::kSubF64,
			NativeKernelId::kMulF64, NativeKernelId::kDivF64);
	reg.RegisterOverload("%", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
						 NativeKernelId::kModI32Checked);
	reg.RegisterOverload("%", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
						 NativeKernelId::kModI64Checked);
	reg.RegisterOverload("abs", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER, NativeKernelId::kAbsI32Checked);
	reg.RegisterOverload("abs", {LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT, NativeKernelId::kAbsI64Checked);
	reg.RegisterOverload("abs", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL, NativeKernelId::kAbsDec);
	reg.RegisterOverload("abs", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE, NativeKernelId::kAbsF64);
	reg.RegisterOverload("-", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER, NativeKernelId::kNegI32Checked);
	reg.RegisterOverload("-", {LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT, NativeKernelId::kNegI64Checked);
	reg.RegisterOverload("-", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL, NativeKernelId::kNegDec);
	reg.RegisterOverload("-", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE, NativeKernelId::kNegF64);
}

}  // namespace yaap::core::kernels
