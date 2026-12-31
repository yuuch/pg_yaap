#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"
#include "util/simd_dispatch.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace yaap::core::kernels {

namespace {

inline bool
Float32IsInfBits(float f) noexcept
{
	uint32_t bits = 0;
	std::memcpy(&bits, &f, sizeof(bits));
	return (bits & 0x7FFFFFFFU) == 0x7F800000U;
}

inline bool
DoubleIsInfBits(double d) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
	return (bits & 0x7FFFFFFFFFFFFFFFULL) == 0x7FF0000000000000ULL;
}

struct AddF32Op {
	static constexpr bool kCanThrow = true;
	static inline float Apply(float l, float r)
	{
		const float res = l + r;
		if (YAAP_UNLIKELY(Float32IsInfBits(res) && !Float32IsInfBits(l) && !Float32IsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		return res;
	}
};

struct SubF32Op {
	static constexpr bool kCanThrow = true;
	static inline float Apply(float l, float r)
	{
		const float res = l - r;
		if (YAAP_UNLIKELY(Float32IsInfBits(res) && !Float32IsInfBits(l) && !Float32IsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		return res;
	}
};

struct MulF32Op {
	static constexpr bool kCanThrow = true;
	static inline float Apply(float l, float r)
	{
		const float res = l * r;
		if (YAAP_UNLIKELY(Float32IsInfBits(res) && !Float32IsInfBits(l) && !Float32IsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		if (YAAP_UNLIKELY(res == 0.0f && l != 0.0f && r != 0.0f))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: underflow");
		return res;
	}
};

struct DivF32Op {
	static constexpr bool kCanThrow = true;
	static inline float Apply(float l, float r)
	{
		if (YAAP_UNLIKELY(r == 0.0f && !FloatIsNanBits(l)))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		const float res = l / r;
		if (YAAP_UNLIKELY(Float32IsInfBits(res) && !Float32IsInfBits(l)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		if (YAAP_UNLIKELY(res == 0.0f && l != 0.0f && !Float32IsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: underflow");
		return res;
	}
};

struct NegF32Op {
	static constexpr bool kCanThrow = false;
	static inline float Apply(float v) noexcept { return -v; }
};

struct AbsF32Op {
	static constexpr bool kCanThrow = false;
	static inline float Apply(float v) noexcept { return std::fabs(v); }
};

struct AddF64Op {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		const double res = l + r;
		if (YAAP_UNLIKELY(DoubleIsInfBits(res) && !DoubleIsInfBits(l) && !DoubleIsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		return res;
	}
};

struct SubF64Op {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		const double res = l - r;
		if (YAAP_UNLIKELY(DoubleIsInfBits(res) && !DoubleIsInfBits(l) && !DoubleIsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		return res;
	}
};

struct MulF64Op {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		const double res = l * r;
		if (YAAP_UNLIKELY(DoubleIsInfBits(res) && !DoubleIsInfBits(l) && !DoubleIsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		if (YAAP_UNLIKELY(res == 0.0 && l != 0.0 && r != 0.0))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: underflow");
		return res;
	}
};

struct DivF64NonZeroRhsOp {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		const double res = l / r;
		if (YAAP_UNLIKELY(DoubleIsInfBits(res) && !DoubleIsInfBits(l)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		if (YAAP_UNLIKELY(res == 0.0 && l != 0.0 && !DoubleIsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: underflow");
		return res;
	}
};

struct DivF64Op {
	static constexpr bool kCanThrow = true;
	static inline double Apply(double l, double r)
	{
		if (YAAP_UNLIKELY(r == 0.0 && !DoubleIsNanBits(l)))
			ThrowCoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
		const double res = l / r;
		if (YAAP_UNLIKELY(DoubleIsInfBits(res) && !DoubleIsInfBits(l)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: overflow");
		if (YAAP_UNLIKELY(res == 0.0 && l != 0.0 && !DoubleIsInfBits(r)))
			ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "value out of range: underflow");
		return res;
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

template <typename Op>
void
Float32BinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	BinaryExecute<Op, float, float, float>(
		ctx, batch, program.GetArg(step, 0), program.GetArg(step, 1), step.out);
}

template <typename Op>
void
Float32UnaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	UnaryExecute<Op, float, float>(ctx, batch, program.GetArg(step, 0), step.out);
}

YAAP_SIMD_HOT_FN void
ExecAddF64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecute<AddF64Op, double, double, double>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecSubF64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecute<SubF64Op, double, double, double>(ctx, batch, l, r, out);
}

YAAP_SIMD_HOT_FN void
ExecMulF64Hot(EvalCtx &ctx, EvalBatch &batch, const StepOperand &l, const StepOperand &r, const StepOperand &out)
{
	BinaryExecute<MulF64Op, double, double, double>(ctx, batch, l, r, out);
}

template <typename Op>
void
DoubleBinaryFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &l = program.GetArg(step, 0);
	const StepOperand &r = program.GetArg(step, 1);
	if constexpr (std::is_same_v<Op, AddF64Op>)
		ExecAddF64Hot(ctx, batch, l, r, step.out);
	else if constexpr (std::is_same_v<Op, SubF64Op>)
		ExecSubF64Hot(ctx, batch, l, r, step.out);
	else if constexpr (std::is_same_v<Op, MulF64Op>)
		ExecMulF64Hot(ctx, batch, l, r, step.out);
	else
		BinaryExecute<Op, double, double, double>(ctx, batch, l, r, step.out);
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
		BinaryExecute<DivF64NonZeroRhsOp, double, double, double>(ctx, batch, lhs_op, rhs_op, step.out);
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

}  // namespace

void
RegisterArithmeticFloatKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kPureThrow{
		true, true, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kPureNoThrow{
		true, true, false, true, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	/* REAL (FLOAT32 checked for overflow / underflow / div0) */
	reg.RegisterKernel(NativeKernelId::kAddF32, "arith.add_f32", Float32BinaryFn<AddF32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubF32, "arith.sub_f32", Float32BinaryFn<SubF32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulF32, "arith.mul_f32", Float32BinaryFn<MulF32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivF32, "arith.div_f32", Float32BinaryFn<DivF32Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegF32, "arith.neg_f32", Float32UnaryFn<NegF32Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kAbsF32, "arith.abs_f32", Float32UnaryFn<AbsF32Op>, kPureNoThrow);

	/* DOUBLE (checked for overflow / underflow / div0 matching PostgreSQL) */
	reg.RegisterKernel(NativeKernelId::kAddF64, "arith.add_f64", DoubleBinaryFn<AddF64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kSubF64, "arith.sub_f64", DoubleBinaryFn<SubF64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kMulF64, "arith.mul_f64", DoubleBinaryFn<MulF64Op>, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kDivF64, "arith.div_f64", DoubleDivFn, kPureThrow);
	reg.RegisterKernel(NativeKernelId::kNegF64, "arith.neg_f64", DoubleUnaryFn<NegF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kAbsF64, "arith.abs_f64", DoubleUnaryFn<AbsF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kRoundF64, "arith.round_f64", DoubleUnaryFn<RoundF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kFloorF64, "arith.floor_f64", DoubleUnaryFn<FloorF64Op>, kPureNoThrow);
	reg.RegisterKernel(NativeKernelId::kCeilF64, "arith.ceil_f64", DoubleUnaryFn<CeilF64Op>, kPureNoThrow);
}

}  // namespace yaap::core::kernels
