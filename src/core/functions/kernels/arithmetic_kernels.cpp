#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"

#include <cmath>
#include <limits>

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
 * Scalar Ops for Integer and Floating Arithmetic
 * ========================================================================= */
struct AddI32Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) + static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct SubI32Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) - static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct MulI32Op {
	static constexpr bool kIsMul = true;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_mul_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) * static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct DivI32Op {
	static constexpr bool kCanThrow = true;
	static inline int32_t Apply(int32_t l, int32_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
		return l / r;
	}
};

struct ModI32Op {
	static constexpr bool kCanThrow = true;
	static inline int32_t Apply(int32_t l, int32_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
			return 0;
		return l % r;
	}
};

struct NegI32Op {
	static inline bool WillOverflow(int32_t v) noexcept { return v == std::numeric_limits<int32_t>::min(); }
	static inline int32_t ApplyUnchecked(int32_t v) noexcept { return static_cast<int32_t>(0u - static_cast<uint32_t>(v)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct AbsI32Op {
	static inline bool WillOverflow(int32_t v) noexcept { return v == std::numeric_limits<int32_t>::min(); }
	static inline int32_t ApplyUnchecked(int32_t v) noexcept { return v < 0 ? static_cast<int32_t>(0u - static_cast<uint32_t>(v)) : v; }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct AddI64Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) + static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct SubI64Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) - static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct MulI64Op {
	static constexpr bool kIsMul = true;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_mul_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) * static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct DivI64Op {
	static constexpr bool kCanThrow = true;
	static inline int64_t Apply(int64_t l, int64_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
		return l / r;
	}
};

struct ModI64Op {
	static constexpr bool kCanThrow = true;
	static inline int64_t Apply(int64_t l, int64_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
			return 0;
		return l % r;
	}
};

struct NegI64Op {
	static inline bool WillOverflow(int64_t v) noexcept { return v == std::numeric_limits<int64_t>::min(); }
	static inline int64_t ApplyUnchecked(int64_t v) noexcept { return static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)); }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct AbsI64Op {
	static inline bool WillOverflow(int64_t v) noexcept { return v == std::numeric_limits<int64_t>::min(); }
	static inline int64_t ApplyUnchecked(int64_t v) noexcept { return v < 0 ? static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)) : v; }
	[[noreturn]] static inline void ThrowOverflow() { throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct AddF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double l, double r) noexcept { return l + r; }
};

struct SubF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double l, double r) noexcept { return l - r; }
};

struct MulF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double l, double r) noexcept { return l * r; }
};

struct DivF64UncheckedOp {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double l, double r) noexcept { return l / r; }
};

struct DivF64Op {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		if (YAAP_UNLIKELY(r == 0.0))
			throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		return l / r;
	}
};

struct NegF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double v) noexcept { return -v; }
};

struct AbsF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double v) noexcept { return std::fabs(v); }
};

struct RoundF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double v) noexcept { return std::rint(v); }
};

struct FloorF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double v) noexcept { return std::floor(v); }
};

struct CeilF64Op {
	static constexpr bool kCanThrow = false;
	static inline double Apply(double v) noexcept { return std::ceil(v); }
};

/* =========================================================================
 * Fallback helper for mixed INT32 / INT64 operand banks on integer kernels
 * ========================================================================= */
template <typename ScalarFn>
void
ExecuteMixedBankInt32Binary(EvalCtx &ctx,
							EvalBatch &batch,
							const StepOperand &lhs_op,
							const StepOperand &rhs_op,
							const StepOperand &out_op,
							ScalarFn &&fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);

	auto emit_c = [&](int32_t v, bool is_null) {
		if (out_op.bank == BatchVectorBank::INT32)
			arena.SetInt32Constant(out_op.slot, v, is_null);
		else
			arena.SetInt64Constant(out_op.slot, static_cast<int64_t>(v), is_null);
	};

	if (ctx.active_rows_override == nullptr && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			emit_c(0, true);
			return;
		}
		const int32_t l = static_cast<int32_t>(ReadIntFromOperandRow(arena, lhs_op, 0));
		const int32_t r = static_cast<int32_t>(ReadIntFromOperandRow(arena, rhs_op, 0));
		emit_c(fn(l, r), false);
		return;
	}
	if (ctx.active_rows_override == nullptr &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		emit_c(0, true);
		return;
	}

	arena.ClearConstant(out_op.slot);
	if (out_op.bank == BatchVectorBank::INT64)
		arena.ClearWide128(out_op.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(out_op.slot);
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(lhs_op.slot);
	const uint8_t *r_nulls = r_const ? nullptr : arena.TryNullsSlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_nulls, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	const int32_t *lp32 = (!l_const && lhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(lhs_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && lhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(lhs_op.slot) : nullptr;
	const int32_t *rp32 = (!r_const && rhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(rhs_op.slot) : nullptr;
	const int64_t *rp64 = (!r_const && rhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(rhs_op.slot) : nullptr;
	const int32_t lc = l_const && !lc_null ? static_cast<int32_t>(ReadIntFromOperandRow(arena, lhs_op, 0)) : 0;
	const int32_t rc = r_const && !rc_null ? static_cast<int32_t>(ReadIntFromOperandRow(arena, rhs_op, 0)) : 0;
	int32_t *op32 = (out_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(out_op.slot) : nullptr;
	int64_t *op64 = (out_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(out_op.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (lc_null || rc_null || (l_has && l_nulls[row] != 0) || (r_has && r_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int32_t l = l_const ? lc : (lp32 ? lp32[row] : static_cast<int32_t>(lp64[row]));
		const int32_t r = r_const ? rc : (rp32 ? rp32[row] : static_cast<int32_t>(rp64[row]));
		const int32_t res = fn(l, r);
		if (op32 != nullptr)
			op32[row] = res;
		else
			op64[row] = static_cast<int64_t>(res);
		out_nulls[row] = 0;
	});
}

template <typename ScalarFn>
void
ExecuteMixedBankInt32Unary(EvalCtx &ctx,
						   EvalBatch &batch,
						   const StepOperand &in_op,
						   const StepOperand &out_op,
						   ScalarFn &&fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool in_const = arena.IsConstant(in_op.slot);
	auto emit_c = [&](int32_t v, bool is_null) {
		if (out_op.bank == BatchVectorBank::INT32)
			arena.SetInt32Constant(out_op.slot, v, is_null);
		else
			arena.SetInt64Constant(out_op.slot, static_cast<int64_t>(v), is_null);
	};

	if (ctx.active_rows_override == nullptr && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			emit_c(0, true);
			return;
		}
		emit_c(fn(static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, 0))), false);
		return;
	}

	arena.ClearConstant(out_op.slot);
	if (out_op.bank == BatchVectorBank::INT64)
		arena.ClearWide128(out_op.slot);
	if (!in_const) EnsureMaterializedFlat(arena, in_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(out_op.slot);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_const && in_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(in_op.slot) : nullptr;
	const int32_t ic = in_const && !ic_null ? static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, 0)) : 0;
	int32_t *op32 = (out_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(out_op.slot) : nullptr;
	int64_t *op64 = (out_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(out_op.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int32_t v = in_const ? ic : (ip32 ? ip32[row] : static_cast<int32_t>(ip64[row]));
		const int32_t res = fn(v);
		if (op32 != nullptr)
			op32[row] = res;
		else
			op64[row] = static_cast<int64_t>(res);
		out_nulls[row] = 0;
	});
}

template <typename ScalarFn>
void
ExecuteMixedBankInt64Binary(EvalCtx &ctx,
							EvalBatch &batch,
							const StepOperand &lhs_op,
							const StepOperand &rhs_op,
							const StepOperand &out_op,
							ScalarFn &&fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);

	if (ctx.active_rows_override == nullptr && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			arena.SetInt64Constant(out_op.slot, 0, true);
			return;
		}
		arena.SetInt64Constant(
			out_op.slot,
			fn(ReadIntFromOperandRow(arena, lhs_op, 0), ReadIntFromOperandRow(arena, rhs_op, 0)),
			false);
		return;
	}
	if (ctx.active_rows_override == nullptr &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		arena.SetInt64Constant(out_op.slot, 0, true);
		return;
	}

	arena.ClearConstant(out_op.slot);
	arena.ClearWide128(out_op.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(out_op.slot);
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(lhs_op.slot);
	const uint8_t *r_nulls = r_const ? nullptr : arena.TryNullsSlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_nulls, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	const int32_t *lp32 = (!l_const && lhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(lhs_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && lhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(lhs_op.slot) : nullptr;
	const int32_t *rp32 = (!r_const && rhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(rhs_op.slot) : nullptr;
	const int64_t *rp64 = (!r_const && rhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(rhs_op.slot) : nullptr;
	const int64_t lc = l_const && !lc_null ? ReadIntFromOperandRow(arena, lhs_op, 0) : 0;
	const int64_t rc = r_const && !rc_null ? ReadIntFromOperandRow(arena, rhs_op, 0) : 0;
	int64_t *out_ptr = arena.EnsureInt64Slot(out_op.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (lc_null || rc_null || (l_has && l_nulls[row] != 0) || (r_has && r_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t l = l_const ? lc : (lp32 ? static_cast<int64_t>(lp32[row]) : lp64[row]);
		const int64_t r = r_const ? rc : (rp32 ? static_cast<int64_t>(rp32[row]) : rp64[row]);
		out_ptr[row] = fn(l, r);
		out_nulls[row] = 0;
	});
}

/* =========================================================================
 * Int32 / Int64 / Double KernelFn entry points
 * ========================================================================= */
template <typename Op>
void
Int32CheckedBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.bank == BatchVectorBank::INT32 &&
		rhs_op.bank == BatchVectorBank::INT32 &&
		step.out.bank == BatchVectorBank::INT32)
	{
		BinaryExecuteChecked<Op, int32_t>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankInt32Binary(ctx, batch, lhs_op, rhs_op, step.out, [](int32_t l, int32_t r) {
		int32_t res = 0;
		if (YAAP_UNLIKELY(Op::Overflow(l, r, &res)))
			Op::ThrowOverflow();
		return res;
	});
}

template <typename Op>
void
Int32BinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.bank == BatchVectorBank::INT32 &&
		rhs_op.bank == BatchVectorBank::INT32 &&
		step.out.bank == BatchVectorBank::INT32)
	{
		BinaryExecute<Op, int32_t, int32_t, int32_t>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankInt32Binary(ctx, batch, lhs_op, rhs_op, step.out, Op::Apply);
}

template <typename Op>
void
Int32CheckedUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.bank == BatchVectorBank::INT32 && step.out.bank == BatchVectorBank::INT32)
	{
		UnaryExecuteChecked<Op, int32_t, int32_t>(ctx, batch, in_op, step.out);
		return;
	}
	ExecuteMixedBankInt32Unary(ctx, batch, in_op, step.out, [](int32_t v) {
		if (YAAP_UNLIKELY(Op::WillOverflow(v)))
			Op::ThrowOverflow();
		return Op::ApplyUnchecked(v);
	});
}

template <typename Op>
void
Int64CheckedBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.bank == BatchVectorBank::INT64 &&
		rhs_op.bank == BatchVectorBank::INT64 &&
		step.out.bank == BatchVectorBank::INT64)
	{
		BinaryExecuteChecked<Op, int64_t>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankInt64Binary(ctx, batch, lhs_op, rhs_op, step.out, [](int64_t l, int64_t r) {
		int64_t res = 0;
		if (YAAP_UNLIKELY(Op::Overflow(l, r, &res)))
			Op::ThrowOverflow();
		return res;
	});
}

template <typename Op>
void
Int64BinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.bank == BatchVectorBank::INT64 &&
		rhs_op.bank == BatchVectorBank::INT64 &&
		step.out.bank == BatchVectorBank::INT64)
	{
		BinaryExecute<Op, int64_t, int64_t, int64_t>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankInt64Binary(ctx, batch, lhs_op, rhs_op, step.out, Op::Apply);
}

template <typename Op>
void
Int64CheckedUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.bank == BatchVectorBank::INT64 && step.out.bank == BatchVectorBank::INT64)
	{
		UnaryExecuteChecked<Op, int64_t, int64_t>(ctx, batch, in_op, step.out);
		return;
	}
	EvalBatchArena &arena = *batch.arena;
	const bool in_const = arena.IsConstant(in_op.slot);
	if (ctx.active_rows_override == nullptr && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const int64_t v = ReadIntFromOperandRow(arena, in_op, 0);
		if (YAAP_UNLIKELY(Op::WillOverflow(v)))
			Op::ThrowOverflow();
		arena.SetInt64Constant(step.out.slot, Op::ApplyUnchecked(v), false);
		return;
	}
	arena.ClearConstant(step.out.slot);
	arena.ClearWide128(step.out.slot);
	if (!in_const) EnsureMaterializedFlat(arena, in_op);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int64_t *out_ptr = arena.EnsureInt64Slot(step.out.slot);
	const int32_t *ip32 = (!in_const && in_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(in_op.slot) : nullptr;
	const int64_t ic = in_const && !ic_null ? ReadIntFromOperandRow(arena, in_op, 0) : 0;
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const int64_t v = in_const ? ic : static_cast<int64_t>(ip32[row]);
		if (YAAP_UNLIKELY(Op::WillOverflow(v)))
			Op::ThrowOverflow();
		out_ptr[row] = Op::ApplyUnchecked(v);
		out_nulls[row] = 0;
	});
}

template <typename Op>
void
DoubleBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	BinaryExecute<Op, double, double, double>(
		ctx, batch, program.GetArg(step, 0), program.GetArg(step, 1), step.out);
}

void
DoubleDivFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (arena.IsConstant(rhs_op.slot) &&
		!arena.ConstantIsNull(rhs_op.slot) &&
		arena.ConstantDouble(rhs_op.slot) != 0.0)
	{
		BinaryExecute<DivF64UncheckedOp, double, double, double>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	BinaryExecute<DivF64Op, double, double, double>(ctx, batch, lhs_op, rhs_op, step.out);
}

template <typename Op>
void
DoubleUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	UnaryExecute<Op, double, double>(ctx, batch, program.GetArg(step, 0), step.out);
}

/* =========================================================================
 * Decimal Scaled Int64 / Automatic Wide128 Promotion Kernels (Specialized)
 * ========================================================================= */
template <ArithOp Op>
void
DecimalBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const int lhs_scale = lhs_op.type.scale;
	const int rhs_scale = rhs_op.type.scale;
	const int out_scale = step.out.type.scale;

	auto eval_wide = [&](NumericWideInt l, NumericWideInt r) -> NumericWideInt {
		if constexpr (Op == ArithOp::ADD)
		{
			if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
			if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
			return l + r;
		}
		else if constexpr (Op == ArithOp::SUB)
		{
			if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
			if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
			return l - r;
		}
		else if constexpr (Op == ArithOp::MUL)
		{
			NumericWideInt prod = l * r;
			const int prod_scale = lhs_scale + rhs_scale;
			if (prod_scale > out_scale)
				return prod / Pow10WideInt(prod_scale - out_scale);
			if (out_scale > prod_scale)
				return RescaleWideIntUp(prod, out_scale - prod_scale);
			return prod;
		}
		else if constexpr (Op == ArithOp::DIV)
		{
			if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
				throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
			const int factor_exp = out_scale + rhs_scale - lhs_scale;
			if (factor_exp >= 0)
				return RescaleWideIntUp(l, factor_exp) / r;
			return l / RescaleWideIntUp(r, -factor_exp);
		}
		else
		{
			if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
				throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
			if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
			if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
			return l % r;
		}
	};

	auto read_wide_const = [&](const StepOperand &op) -> NumericWideInt {
		if (op.bank == BatchVectorBank::INT32)
			return WideIntFromInt64(arena.ConstantInt32(op.slot));
		return arena.ConstantWide128(op.slot);
	};

	if (ctx.active_rows_override == nullptr && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		arena.SetWide128Constant(step.out.slot,
								 eval_wide(read_wide_const(lhs_op), read_wide_const(rhs_op)),
								 false);
		return;
	}
	if (ctx.active_rows_override == nullptr &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		arena.SetInt64Constant(step.out.slot, 0, true);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	const bool any_wide =
		(l_const ? arena.ConstantIsWide128(lhs_op.slot) : arena.HasWide128(lhs_op.slot)) ||
		(r_const ? arena.ConstantIsWide128(rhs_op.slot) : arena.HasWide128(rhs_op.slot));
	const bool exact_aligned =
		(Op == ArithOp::MUL && lhs_scale + rhs_scale == out_scale) ||
		((Op == ArithOp::ADD || Op == ArithOp::SUB) &&
		 lhs_scale == out_scale && rhs_scale == out_scale);

	int64_t lc_orig = 0, lc_scaled = 0;
	int64_t rc_orig = 0, rc_scaled = 0;
	bool add_sub_const_rescaled = false;
	if constexpr (Op == ArithOp::ADD || Op == ArithOp::SUB)
	{
		if (!any_wide && l_const != r_const)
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
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(lhs_op.slot);
	const uint8_t *r_nulls = r_const ? nullptr : arena.TryNullsSlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, count);
	const bool r_has = !r_const && ColumnHasNulls(r_nulls, count);
	const bool dense = batch.IsDenseForArithmetic(ctx);
	const bool in_place = (!l_const && step.out.slot == lhs_op.slot) ||
						  (!r_const && step.out.slot == rhs_op.slot);

	if constexpr (Op == ArithOp::ADD || Op == ArithOp::SUB || Op == ArithOp::MUL)
	{
		if (dense && !any_wide && (exact_aligned || add_sub_const_rescaled) &&
			lhs_op.bank == BatchVectorBank::INT64 &&
			rhs_op.bank == BatchVectorBank::INT64)
		{
			arena.ClearWide128(step.out.slot);
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);

			if (!l_const && !r_const)
			{
				PropagateBinaryNullsKnown(out_nulls, l_nulls, l_has, r_nulls, r_has, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (Op == ArithOp::MUL)
					? (SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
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
					if (YAAP_UNLIKELY(ov != 0))
					{
						FlatWideWriter writer(arena, step.out.slot, count, true);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								writer.Write(row, eval_wide(WideIntFromInt64(lp[row]), WideIntFromInt64(rp[row])));
						});
					}
					return;
				}
			}
			else if (!l_const && r_const)
			{
				PropagateUnaryNullsKnown(out_nulls, l_nulls, l_has, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t r_orig = add_sub_const_rescaled ? rc_orig : arena.ConstantInt64(rhs_op.slot);
				const int64_t rc = add_sub_const_rescaled ? rc_scaled : r_orig;
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = FoldInt64SignMagnitude(rc);
				const bool safe = (Op == ArithOp::MUL)
					? (rc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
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
					if (YAAP_UNLIKELY(ov != 0))
					{
						FlatWideWriter writer(arena, step.out.slot, count, true);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								writer.Write(row, eval_wide(WideIntFromInt64(lp[row]), WideIntFromInt64(r_orig)));
						});
					}
					return;
				}
			}
			else if (l_const && !r_const)
			{
				PropagateUnaryNullsKnown(out_nulls, r_nulls, r_has, count);
				const int64_t l_orig = add_sub_const_rescaled ? lc_orig : arena.ConstantInt64(lhs_op.slot);
				const int64_t lc = add_sub_const_rescaled ? lc_scaled : l_orig;
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = FoldInt64SignMagnitude(lc);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (Op == ArithOp::MUL)
					? (lc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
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
					if (YAAP_UNLIKELY(ov != 0))
					{
						FlatWideWriter writer(arena, step.out.slot, count, true);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								writer.Write(row, eval_wide(WideIntFromInt64(l_orig), WideIntFromInt64(rp[row])));
						});
					}
					return;
				}
			}
		}
	}

	if (!in_place)
		arena.ClearWide128(step.out.slot);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	const bool l_is_wide = !l_const && lhs_op.bank == BatchVectorBank::INT64 && arena.HasWide128(lhs_op.slot);
	const bool r_is_wide = !r_const && rhs_op.bank == BatchVectorBank::INT64 && arena.HasWide128(rhs_op.slot);
	/* Ensure/backfill output wide buffer before hoisting input wide pointers (arena reallocation). */
	FlatWideWriter writer(arena, step.out.slot, count, l_is_wide || r_is_wide);
	const NumericWideInt *lw = l_is_wide ? arena.TryWide128Slot(lhs_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && lw == nullptr && lhs_op.bank == BatchVectorBank::INT64)
		? arena.TryInt64Slot(lhs_op.slot) : nullptr;
	const int32_t *lp32 = (!l_const && lhs_op.bank == BatchVectorBank::INT32)
		? arena.TryInt32Slot(lhs_op.slot) : nullptr;
	const NumericWideInt *rw = r_is_wide ? arena.TryWide128Slot(rhs_op.slot) : nullptr;
	const int64_t *rp64 = (!r_const && rw == nullptr && rhs_op.bank == BatchVectorBank::INT64)
		? arena.TryInt64Slot(rhs_op.slot) : nullptr;
	const int32_t *rp32 = (!r_const && rhs_op.bank == BatchVectorBank::INT32)
		? arena.TryInt32Slot(rhs_op.slot) : nullptr;
	const NumericWideInt lc_wide = (l_const && !lc_null) ? read_wide_const(lhs_op) : WideIntFromInt64(0);
	const NumericWideInt rc_wide = (r_const && !rc_null) ? read_wide_const(rhs_op) : WideIntFromInt64(0);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (lc_null || rc_null || (l_has && l_nulls[row] != 0) || (r_has && r_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		const NumericWideInt lv = l_const
			? lc_wide
			: (lw != nullptr ? lw[row]
			   : (lp64 != nullptr ? WideIntFromInt64(lp64[row])
			      : (lp32 != nullptr ? WideIntFromInt64(lp32[row]) : WideIntFromInt64(0))));
		const NumericWideInt rv = r_const
			? rc_wide
			: (rw != nullptr ? rw[row]
			   : (rp64 != nullptr ? WideIntFromInt64(rp64[row])
			      : (rp32 != nullptr ? WideIntFromInt64(rp32[row]) : WideIntFromInt64(0))));
		writer.Write(row, eval_wide(lv, rv));
		out_nulls[row] = 0;
	});
}

enum class DecimalUnaryKind : uint8_t { NEG, ABS, ROUND, FLOOR, CEIL, RESCALE };

template <DecimalUnaryKind Kind>
void
DecimalUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const int in_scale = in_op.type.scale;
	const int out_scale = step.out.type.scale;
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
					if (ctx.active_rows_override == nullptr)
						arena.SetInt64Constant(step.out.slot, 0, true);
					else
					{
						uint8_t *on = arena.EnsureNullsSlot(step.out.slot);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) { on[row] = 1; });
					}
					return;
				}
				target_digits = static_cast<int>(ReadIntFromOperandRow(arena, dig_op, 0));
			}
			else
			{
				target_digits = static_cast<int>(static_cast<int32_t>(step.op_param));
			}
		}
		else
		{
			target_digits = static_cast<int>(static_cast<int32_t>(step.op_param));
		}
	}

	auto eval_val = [&](NumericWideInt v) -> NumericWideInt {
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
				return RescaleWideIntUp(v, out_scale - in_scale);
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
				q = RescaleWideIntUp(q, out_scale);
			return q;
		}
		else
		{
			if (target_digits >= in_scale)
				return RescaleWideIntUp(v, target_digits - in_scale);
			if (target_digits >= 0)
			{
				const NumericWideInt div = Pow10WideInt(in_scale - target_digits);
				const NumericWideInt half = div / WideIntFromInt64(2);
				return (v >= WideIntFromInt64(0))
					? ((v + half) / div)
					: -((-v + half) / div);
			}
			const int neg_digits = -target_digits;
			const NumericWideInt div = Pow10WideInt(in_scale + neg_digits);
			const NumericWideInt half = div / WideIntFromInt64(2);
			const NumericWideInt q = (v >= WideIntFromInt64(0))
				? ((v + half) / div)
				: -((-v + half) / div);
			return q * Pow10WideInt(neg_digits);
		}
	};

	if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}
		const NumericWideInt v = (in_op.bank == BatchVectorBank::INT32)
			? WideIntFromInt64(arena.ConstantInt32(in_op.slot))
			: arena.ConstantWide128(in_op.slot);
		arena.SetWide128Constant(step.out.slot, eval_val(v), false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.slot != in_op.slot)
		arena.ClearWide128(step.out.slot);
	EnsureMaterializedFlat(arena, in_op);
	const uint8_t *in_nulls = arena.TryNullsSlot(in_op.slot);
	const bool in_has = ColumnHasNulls(in_nulls, batch.physical_count);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const bool in_is_wide = (in_op.bank == BatchVectorBank::INT64) && arena.HasWide128(in_op.slot);
	/* Ensure/backfill output wide buffer before hoisting input wide pointer. */
	FlatWideWriter writer(arena, step.out.slot, batch.physical_count, in_is_wide);
	const NumericWideInt *iw = in_is_wide ? arena.TryWide128Slot(in_op.slot) : nullptr;
	const int64_t *ip64 = (!in_is_wide && in_op.bank == BatchVectorBank::INT64)
		? arena.TryInt64Slot(in_op.slot) : nullptr;
	const int32_t *ip32 = (in_op.bank == BatchVectorBank::INT32)
		? arena.TryInt32Slot(in_op.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (in_has && in_nulls[row] != 0)
		{
			out_nulls[row] = 1;
			return;
		}
		const NumericWideInt v = (iw != nullptr)
			? iw[row]
			: (ip64 != nullptr ? WideIntFromInt64(ip64[row])
			   : (ip32 != nullptr ? WideIntFromInt64(ip32[row]) : WideIntFromInt64(0)));
		writer.Write(row, eval_val(v));
		out_nulls[row] = 0;
	});
}

}  // namespace

void
RegisterArithmeticKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{true, true, true, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{true, true, false, ExecutionPlacement::ANY_WORKER};

	/* INTEGER (32-bit checked) */
	reg.RegisterKernel(NativeKernelId::kAddI32Checked, Int32CheckedBinaryFn<AddI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubI32Checked, Int32CheckedBinaryFn<SubI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulI32Checked, Int32CheckedBinaryFn<MulI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivI32Checked, Int32BinaryFn<DivI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModI32Checked, Int32BinaryFn<ModI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegI32Checked, Int32CheckedUnaryFn<NegI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsI32Checked, Int32CheckedUnaryFn<AbsI32Op>, kPureThrow);

	/* BIGINT (64-bit checked) */
	reg.RegisterKernel(NativeKernelId::kAddI64Checked, Int64CheckedBinaryFn<AddI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubI64Checked, Int64CheckedBinaryFn<SubI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulI64Checked, Int64CheckedBinaryFn<MulI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivI64Checked, Int64BinaryFn<DivI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModI64Checked, Int64BinaryFn<ModI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegI64Checked, Int64CheckedUnaryFn<NegI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsI64Checked, Int64CheckedUnaryFn<AbsI64Op>, kPureThrow);

	/* DECIMAL (scaled int64 + automatic Wide128 overflow promotion) */
	reg.RegisterKernel(NativeKernelId::kAddDec, DecimalBinaryFn<ArithOp::ADD>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kSubDec, DecimalBinaryFn<ArithOp::SUB>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kMulDec, DecimalBinaryFn<ArithOp::MUL>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kDivDec, DecimalBinaryFn<ArithOp::DIV>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModDec, DecimalBinaryFn<ArithOp::MOD>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegDec, DecimalUnaryFn<DecimalUnaryKind::NEG>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kAbsDec, DecimalUnaryFn<DecimalUnaryKind::ABS>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kRoundDec, DecimalUnaryFn<DecimalUnaryKind::ROUND>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kFloorDec, DecimalUnaryFn<DecimalUnaryKind::FLOOR>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCeilDec, DecimalUnaryFn<DecimalUnaryKind::CEIL>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kRescaleDec, DecimalUnaryFn<DecimalUnaryKind::RESCALE>, kPureNoThrow);

	/* DOUBLE */
	reg.RegisterKernel(NativeKernelId::kAddF64, DoubleBinaryFn<AddF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kSubF64, DoubleBinaryFn<SubF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kMulF64, DoubleBinaryFn<MulF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kDivF64, DoubleDivFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegF64, DoubleUnaryFn<NegF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kAbsF64, DoubleUnaryFn<AbsF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kRoundF64, DoubleUnaryFn<RoundF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kFloorF64, DoubleUnaryFn<FloorF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCeilF64, DoubleUnaryFn<CeilF64Op>, kPureNoThrow);
}

}  // namespace yaap::core::kernels
