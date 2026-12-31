#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"
#include "util/simd_dispatch.hpp"

#include <limits>
#include <type_traits>

namespace yaap::core::kernels {

namespace {

/* =========================================================================
 * Scalar Ops for Checked Integer Arithmetic
 * ========================================================================= */
struct AddI16Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int16_t l, int16_t r, int16_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int16_t ApplyUnchecked(int16_t l, int16_t r) noexcept { return static_cast<int16_t>(static_cast<uint16_t>(l) + static_cast<uint16_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range"); }
};

struct SubI16Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int16_t l, int16_t r, int16_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int16_t ApplyUnchecked(int16_t l, int16_t r) noexcept { return static_cast<int16_t>(static_cast<uint16_t>(l) - static_cast<uint16_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range"); }
};

struct MulI16Op {
	static constexpr bool kIsMul = true;
	static inline bool Overflow(int16_t l, int16_t r, int16_t *out) noexcept { return __builtin_mul_overflow(l, r, out); }
	static inline int16_t ApplyUnchecked(int16_t l, int16_t r) noexcept { return static_cast<int16_t>(static_cast<uint16_t>(l) * static_cast<uint16_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range"); }
};

struct DivI16Op {
	static constexpr bool kCanThrow = true;
	static inline int16_t Apply(int16_t l, int16_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int16_t>::min() && r == -1))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range");
		return static_cast<int16_t>(l / r);
	}
};

struct ModI16Op {
	static constexpr bool kCanThrow = true;
	static inline int16_t Apply(int16_t l, int16_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int16_t>::min() && r == -1))
			return 0;
		return static_cast<int16_t>(l % r);
	}
};

struct NegI16Op {
	static inline bool WillOverflow(int16_t v) noexcept { return v == std::numeric_limits<int16_t>::min(); }
	static inline int16_t ApplyUnchecked(int16_t v) noexcept { return static_cast<int16_t>(0u - static_cast<uint16_t>(v)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range"); }
};

struct AbsI16Op {
	static inline bool WillOverflow(int16_t v) noexcept { return v == std::numeric_limits<int16_t>::min(); }
	static inline int16_t ApplyUnchecked(int16_t v) noexcept { return v < 0 ? static_cast<int16_t>(0u - static_cast<uint16_t>(v)) : v; }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "smallint out of range"); }
};

struct AddI32Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) + static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct SubI32Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) - static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct MulI32Op {
	static constexpr bool kIsMul = true;
	static inline bool Overflow(int32_t l, int32_t r, int32_t *out) noexcept { return __builtin_mul_overflow(l, r, out); }
	static inline int32_t ApplyUnchecked(int32_t l, int32_t r) noexcept { return static_cast<int32_t>(static_cast<uint32_t>(l) * static_cast<uint32_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct DivI32Op {
	static constexpr bool kCanThrow = true;
	static inline int32_t Apply(int32_t l, int32_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
		return l / r;
	}
};

struct ModI32Op {
	static constexpr bool kCanThrow = true;
	static inline int32_t Apply(int32_t l, int32_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
			return 0;
		return l % r;
	}
};

struct NegI32Op {
	static inline bool WillOverflow(int32_t v) noexcept { return v == std::numeric_limits<int32_t>::min(); }
	static inline int32_t ApplyUnchecked(int32_t v) noexcept { return static_cast<int32_t>(0u - static_cast<uint32_t>(v)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct AbsI32Op {
	static inline bool WillOverflow(int32_t v) noexcept { return v == std::numeric_limits<int32_t>::min(); }
	static inline int32_t ApplyUnchecked(int32_t v) noexcept { return v < 0 ? static_cast<int32_t>(0u - static_cast<uint32_t>(v)) : v; }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range"); }
};

struct AddI64Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_add_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) + static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct SubI64Op {
	static constexpr bool kIsMul = false;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_sub_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) - static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct MulI64Op {
	static constexpr bool kIsMul = true;
	static inline bool Overflow(int64_t l, int64_t r, int64_t *out) noexcept { return __builtin_mul_overflow(l, r, out); }
	static inline int64_t ApplyUnchecked(int64_t l, int64_t r) noexcept { return static_cast<int64_t>(static_cast<uint64_t>(l) * static_cast<uint64_t>(r)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct DivI64Op {
	static constexpr bool kCanThrow = true;
	static inline int64_t Apply(int64_t l, int64_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
		return l / r;
	}
};

struct ModI64Op {
	static constexpr bool kCanThrow = true;
	static inline int64_t Apply(int64_t l, int64_t r)
	{
		if (YAAP_UNLIKELY(r == 0))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
			return 0;
		return l % r;
	}
};

struct NegI64Op {
	static inline bool WillOverflow(int64_t v) noexcept { return v == std::numeric_limits<int64_t>::min(); }
	static inline int64_t ApplyUnchecked(int64_t v) noexcept { return static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)); }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

struct AbsI64Op {
	static inline bool WillOverflow(int64_t v) noexcept { return v == std::numeric_limits<int64_t>::min(); }
	static inline int64_t ApplyUnchecked(int64_t v) noexcept { return v < 0 ? static_cast<int64_t>(0ULL - static_cast<uint64_t>(v)) : v; }
	[[noreturn]] static inline void ThrowOverflow() { ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range"); }
};

/* =========================================================================
 * Fallback helper for mixed integer operand banks on integer kernels
 * ========================================================================= */
template <typename IntT, typename ScalarFn>
void
ExecuteMixedBankIntBinary(EvalCtx &ctx,
						  EvalBatch &batch,
						  const StepOperand &lhs_op,
						  const StepOperand &rhs_op,
						  const StepOperand &out_op,
						  ScalarFn &&fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);

	auto emit_c = [&](IntT v, bool is_null) {
		switch (out_op.BankType())
		{
			case PhysicalType::INT16: arena.SetInt16Constant(out_op.slot, static_cast<int16_t>(v), is_null); break;
			case PhysicalType::INT32: arena.SetInt32Constant(out_op.slot, static_cast<int32_t>(v), is_null); break;
			default:                  arena.SetInt64Constant(out_op.slot, static_cast<int64_t>(v), is_null); break;
		}
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
		{
			emit_c(0, true);
			return;
		}
		const IntT l = static_cast<IntT>(ReadIntFromOperandRow(arena, lhs_op, 0));
		const IntT r = static_cast<IntT>(ReadIntFromOperandRow(arena, rhs_op, 0));
		emit_c(fn(l, r), false);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		emit_c(0, true);
		return;
	}

	arena.ClearConstant(out_op.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(out_op.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	int16_t *op16 = (out_op.BankType() == PhysicalType::INT16) ? arena.EnsureInt16Slot(out_op.slot) : nullptr;
	int32_t *op32 = (out_op.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(out_op.slot) : nullptr;
	int64_t *op64 = (out_op.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(out_op.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (lc_null || rc_null || (l_has && l_v->row_is_null(row)) || (r_has && r_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const IntT l = static_cast<IntT>(ReadIntFromOperandRow(arena, lhs_op, row));
		const IntT r = static_cast<IntT>(ReadIntFromOperandRow(arena, rhs_op, row));
		const IntT res = fn(l, r);
		if (op16 != nullptr)
			op16[row] = static_cast<int16_t>(res);
		else if (op32 != nullptr)
			op32[row] = static_cast<int32_t>(res);
		else
			op64[row] = static_cast<int64_t>(res);
		out_v->set_valid(row);
	});
}

template <typename IntT, typename ScalarFn>
void
ExecuteMixedBankIntUnary(EvalCtx &ctx,
						 EvalBatch &batch,
						 const StepOperand &in_op,
						 const StepOperand &out_op,
						 ScalarFn &&fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool in_const = arena.IsConstant(in_op.slot);
	auto emit_c = [&](IntT v, bool is_null) {
		switch (out_op.BankType())
		{
			case PhysicalType::INT16: arena.SetInt16Constant(out_op.slot, static_cast<int16_t>(v), is_null); break;
			case PhysicalType::INT32: arena.SetInt32Constant(out_op.slot, static_cast<int32_t>(v), is_null); break;
			default:                  arena.SetInt64Constant(out_op.slot, static_cast<int64_t>(v), is_null); break;
		}
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (arena.ConstantIsNull(in_op.slot))
		{
			emit_c(0, true);
			return;
		}
		emit_c(fn(static_cast<IntT>(ReadIntFromOperandRow(arena, in_op, 0))), false);
		return;
	}

	arena.ClearConstant(out_op.slot);
	if (!in_const) EnsureMaterializedFlat(arena, in_op);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(out_op.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	int16_t *op16 = (out_op.BankType() == PhysicalType::INT16) ? arena.EnsureInt16Slot(out_op.slot) : nullptr;
	int32_t *op32 = (out_op.BankType() == PhysicalType::INT32) ? arena.EnsureInt32Slot(out_op.slot) : nullptr;
	int64_t *op64 = (out_op.BankType() == PhysicalType::INT64) ? arena.EnsureInt64Slot(out_op.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		const IntT v = static_cast<IntT>(ReadIntFromOperandRow(arena, in_op, row));
		const IntT res = fn(v);
		if (op16 != nullptr)
			op16[row] = static_cast<int16_t>(res);
		else if (op32 != nullptr)
			op32[row] = static_cast<int32_t>(res);
		else
			op64[row] = static_cast<int64_t>(res);
		out_v->set_valid(row);
	});
}

template <typename Op, typename IntT, PhysicalType ExpectedBank>
inline void
ExecIntCheckedBinaryImpl(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank &&
		step.out.BankType() == ExpectedBank)
	{
		BinaryExecuteChecked<Op, IntT>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankIntBinary<IntT>(ctx, batch, lhs_op, rhs_op, step.out, [](IntT l, IntT r) {
		IntT res = 0;
		if (YAAP_UNLIKELY(Op::Overflow(l, r, &res)))
			Op::ThrowOverflow();
		return res;
	});
}

YAAP_SIMD_HOT_FN void
ExecAddI32Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<AddI32Op, int32_t>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecSubI32Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<SubI32Op, int32_t>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecMulI32Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<MulI32Op, int32_t>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecAddI64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<AddI64Op, int64_t>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecSubI64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<SubI64Op, int64_t>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecMulI64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecuteChecked<MulI64Op, int64_t>(ctx, batch, l, r, out);
}

template <typename IntT, PhysicalType ExpectedBank, typename Op>
void
IntCheckedBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank &&
		step.out.BankType() == ExpectedBank)
	{
		if constexpr (std::is_same_v<Op, AddI32Op>)
			ExecAddI32Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else if constexpr (std::is_same_v<Op, SubI32Op>)
			ExecSubI32Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else if constexpr (std::is_same_v<Op, MulI32Op>)
			ExecMulI32Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else if constexpr (std::is_same_v<Op, AddI64Op>)
			ExecAddI64Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else if constexpr (std::is_same_v<Op, SubI64Op>)
			ExecSubI64Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else if constexpr (std::is_same_v<Op, MulI64Op>)
			ExecMulI64Hot(ctx, batch, lhs_op, rhs_op, step.out);
		else
			BinaryExecuteChecked<Op, IntT>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecIntCheckedBinaryImpl<Op, IntT, ExpectedBank>(ctx, batch, step, program);
}

template <typename IntT, PhysicalType ExpectedBank, typename Op>
void
IntBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	if (lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank &&
		step.out.BankType() == ExpectedBank)
	{
		BinaryExecute<Op, IntT, IntT, IntT>(ctx, batch, lhs_op, rhs_op, step.out);
		return;
	}
	ExecuteMixedBankIntBinary<IntT>(ctx, batch, lhs_op, rhs_op, step.out, Op::Apply);
}

template <typename IntT, PhysicalType ExpectedBank, typename Op>
void
IntCheckedUnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.BankType() == ExpectedBank && step.out.BankType() == ExpectedBank)
	{
		UnaryExecuteChecked<Op, IntT, IntT>(ctx, batch, in_op, step.out);
		return;
	}
	ExecuteMixedBankIntUnary<IntT>(ctx, batch, in_op, step.out, [](IntT v) {
		if (YAAP_UNLIKELY(Op::WillOverflow(v)))
			Op::ThrowOverflow();
		return Op::ApplyUnchecked(v);
	});
}

}  // namespace

void
RegisterArithmeticIntKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	/* SMALLINT (16-bit checked) */
	reg.RegisterKernel(NativeKernelId::kAddI16Checked, "arith.add_i16_checked", IntCheckedBinaryFn<int16_t, PhysicalType::INT16, AddI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubI16Checked, "arith.sub_i16_checked", IntCheckedBinaryFn<int16_t, PhysicalType::INT16, SubI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulI16Checked, "arith.mul_i16_checked", IntCheckedBinaryFn<int16_t, PhysicalType::INT16, MulI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivI16Checked, "arith.div_i16_checked", IntBinaryFn<int16_t, PhysicalType::INT16, DivI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModI16Checked, "arith.mod_i16_checked", IntBinaryFn<int16_t, PhysicalType::INT16, ModI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegI16Checked, "arith.neg_i16_checked", IntCheckedUnaryFn<int16_t, PhysicalType::INT16, NegI16Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsI16Checked, "arith.abs_i16_checked", IntCheckedUnaryFn<int16_t, PhysicalType::INT16, AbsI16Op>, kPureThrow);

	/* INTEGER (32-bit checked) */
	reg.RegisterKernel(NativeKernelId::kAddI32Checked, "arith.add_i32_checked", IntCheckedBinaryFn<int32_t, PhysicalType::INT32, AddI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubI32Checked, "arith.sub_i32_checked", IntCheckedBinaryFn<int32_t, PhysicalType::INT32, SubI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulI32Checked, "arith.mul_i32_checked", IntCheckedBinaryFn<int32_t, PhysicalType::INT32, MulI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivI32Checked, "arith.div_i32_checked", IntBinaryFn<int32_t, PhysicalType::INT32, DivI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModI32Checked, "arith.mod_i32_checked", IntBinaryFn<int32_t, PhysicalType::INT32, ModI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegI32Checked, "arith.neg_i32_checked", IntCheckedUnaryFn<int32_t, PhysicalType::INT32, NegI32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsI32Checked, "arith.abs_i32_checked", IntCheckedUnaryFn<int32_t, PhysicalType::INT32, AbsI32Op>, kPureThrow);

	/* BIGINT (64-bit checked) */
	reg.RegisterKernel(NativeKernelId::kAddI64Checked, "arith.add_i64_checked", IntCheckedBinaryFn<int64_t, PhysicalType::INT64, AddI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubI64Checked, "arith.sub_i64_checked", IntCheckedBinaryFn<int64_t, PhysicalType::INT64, SubI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulI64Checked, "arith.mul_i64_checked", IntCheckedBinaryFn<int64_t, PhysicalType::INT64, MulI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivI64Checked, "arith.div_i64_checked", IntBinaryFn<int64_t, PhysicalType::INT64, DivI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kModI64Checked, "arith.mod_i64_checked", IntBinaryFn<int64_t, PhysicalType::INT64, ModI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegI64Checked, "arith.neg_i64_checked", IntCheckedUnaryFn<int64_t, PhysicalType::INT64, NegI64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kAbsI64Checked, "arith.abs_i64_checked", IntCheckedUnaryFn<int64_t, PhysicalType::INT64, AbsI64Op>, kPureThrow);
}

}  // namespace yaap::core::kernels
