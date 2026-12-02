#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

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
 * Checked 32-bit Integer Arithmetic (matches PostgreSQL int4 overflow)
 * ========================================================================= */
class Int32CheckedBinaryKernel final : public NativeScalarFunction {
public:
	Int32CheckedBinaryKernel(NativeKernelId id, ArithOp op)
		: NativeScalarFunction(id, FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}),
		  op_(op) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);

		if (ctx.active_rows_override == nullptr && l_const && r_const)
		{
			if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
			{
				if (step.out.bank == BatchVectorBank::INT32)
					arena.SetInt32Constant(step.out.slot, 0, true);
				else
					arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int32_t l = static_cast<int32_t>(ReadIntFromOperandRow(arena, lhs_op, 0));
			const int32_t r = static_cast<int32_t>(ReadIntFromOperandRow(arena, rhs_op, 0));
			const int32_t res = EvalScalar(l, r);
			if (step.out.bank == BatchVectorBank::INT32)
				arena.SetInt32Constant(step.out.slot, res, false);
			else
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(res), false);
			return;
		}
		if (ctx.active_rows_override == nullptr &&
			((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
			 (r_const && arena.ConstantIsNull(rhs_op.slot))))
		{
			if (step.out.bank == BatchVectorBank::INT32)
				arena.SetInt32Constant(step.out.slot, 0, true);
			else
				arena.SetInt64Constant(step.out.slot, 0, true);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);

		if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
		if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *l_nulls = l_const ? nullptr : arena.EnsureNullsSlot(lhs_op.slot);
		const uint8_t *r_nulls = r_const ? nullptr : arena.EnsureNullsSlot(rhs_op.slot);

		const uint16_t count = batch.physical_count;
		const bool dense = batch.IsDenseForArithmetic(ctx);

		if (dense && !l_const && !r_const &&
			lhs_op.bank == BatchVectorBank::INT32 &&
			rhs_op.bank == BatchVectorBank::INT32 &&
			step.out.bank == BatchVectorBank::INT32 &&
			(op_ == ArithOp::ADD || op_ == ArithOp::SUB || op_ == ArithOp::MUL))
		{
			bool any_null = false;
			PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
			const int32_t *__restrict lp = arena.EnsureInt32Slot(lhs_op.slot);
			const int32_t *__restrict rp = arena.EnsureInt32Slot(rhs_op.slot);
			int32_t *__restrict op_ptr = arena.EnsureInt32Slot(step.out.slot);
			bool ov = false;
			if (op_ == ArithOp::ADD)
			{
				for (uint16_t row = 0; row < count; ++row)
					ov |= __builtin_add_overflow(lp[row], rp[row], &op_ptr[row]);
			}
			else if (op_ == ArithOp::SUB)
			{
				for (uint16_t row = 0; row < count; ++row)
					ov |= __builtin_sub_overflow(lp[row], rp[row], &op_ptr[row]);
			}
			else
			{
				for (uint16_t row = 0; row < count; ++row)
					ov |= __builtin_mul_overflow(lp[row], rp[row], &op_ptr[row]);
			}
			if (YAAP_UNLIKELY(ov))
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					if (out_nulls[row] == 0)
						(void) EvalScalar(lp[row], rp[row]);
				});
			}
			return;
		}

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
				(r_const && arena.ConstantIsNull(rhs_op.slot)) ||
				(!l_const && l_nulls[row] != 0) ||
				(!r_const && r_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int32_t l = static_cast<int32_t>(ReadIntFromOperandRow(arena, lhs_op, row));
			const int32_t r = static_cast<int32_t>(ReadIntFromOperandRow(arena, rhs_op, row));
			const int32_t res = EvalScalar(l, r);
			if (step.out.bank == BatchVectorBank::INT32)
				arena.EnsureInt32Slot(step.out.slot)[row] = res;
			else
				arena.EnsureInt64Slot(step.out.slot)[row] = static_cast<int64_t>(res);
			out_nulls[row] = 0;
		});
	}

private:
	inline int32_t EvalScalar(int32_t l, int32_t r) const
	{
		int32_t res = 0;
		switch (op_)
		{
			case ArithOp::ADD:
				if (YAAP_UNLIKELY(__builtin_add_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
				return res;
			case ArithOp::SUB:
				if (YAAP_UNLIKELY(__builtin_sub_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
				return res;
			case ArithOp::MUL:
				if (YAAP_UNLIKELY(__builtin_mul_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
				return res;
			case ArithOp::DIV:
				if (YAAP_UNLIKELY(r == 0))
					throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
				if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
				return l / r;
			case ArithOp::MOD:
				if (YAAP_UNLIKELY(r == 0))
					throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
				if (YAAP_UNLIKELY(l == std::numeric_limits<int32_t>::min() && r == -1))
					return 0;
				return l % r;
		}
		return 0;
	}

	ArithOp op_;
};

class Int32CheckedUnaryKernel final : public NativeScalarFunction {
public:
	Int32CheckedUnaryKernel(NativeKernelId id, bool is_abs)
		: NativeScalarFunction(id, FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}),
		  is_abs_(is_abs) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				if (step.out.bank == BatchVectorBank::INT32)
					arena.SetInt32Constant(step.out.slot, 0, true);
				else
					arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int32_t v = static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, 0));
			const int32_t res = EvalScalar(v);
			if (step.out.bank == BatchVectorBank::INT32)
				arena.SetInt32Constant(step.out.slot, res, false);
			else
				arena.SetInt64Constant(step.out.slot, static_cast<int64_t>(res), false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			const int32_t v = static_cast<int32_t>(ReadIntFromOperandRow(arena, in_op, row));
			const int32_t res = EvalScalar(v);
			if (step.out.bank == BatchVectorBank::INT32)
				arena.EnsureInt32Slot(step.out.slot)[row] = res;
			else
				arena.EnsureInt64Slot(step.out.slot)[row] = static_cast<int64_t>(res);
			out_nulls[row] = 0;
		});
	}

private:
	inline int32_t EvalScalar(int32_t v) const
	{
		if (YAAP_UNLIKELY(v == std::numeric_limits<int32_t>::min()))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "integer out of range");
		return is_abs_ ? (v < 0 ? -v : v) : -v;
	}

	bool is_abs_;
};

/* =========================================================================
 * Checked 64-bit Integer Arithmetic (matches PostgreSQL int8 overflow)
 * ========================================================================= */
class Int64CheckedBinaryKernel final : public NativeScalarFunction {
public:
	Int64CheckedBinaryKernel(NativeKernelId id, ArithOp op)
		: NativeScalarFunction(id, FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}),
		  op_(op) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);

		if (ctx.active_rows_override == nullptr && l_const && r_const)
		{
			if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int64_t l = ReadIntFromOperandRow(arena, lhs_op, 0);
			const int64_t r = ReadIntFromOperandRow(arena, rhs_op, 0);
			arena.SetInt64Constant(step.out.slot, EvalScalar(l, r), false);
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
		arena.ClearWide128(step.out.slot);
		if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
		if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *l_nulls = l_const ? nullptr : arena.EnsureNullsSlot(lhs_op.slot);
		const uint8_t *r_nulls = r_const ? nullptr : arena.EnsureNullsSlot(rhs_op.slot);
		const uint16_t count = batch.physical_count;
		const bool dense = batch.IsDenseForArithmetic(ctx);

		if (dense &&
			lhs_op.bank == BatchVectorBank::INT64 &&
			rhs_op.bank == BatchVectorBank::INT64 &&
			(op_ == ArithOp::ADD || op_ == ArithOp::SUB || op_ == ArithOp::MUL))
		{
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);
			if (!l_const && !r_const)
			{
				bool any_null = false;
				PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				bool ov = false;
				if (op_ == ArithOp::ADD)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_add_overflow(lp[row], rp[row], &out_ptr[row]);
				else if (op_ == ArithOp::SUB)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_sub_overflow(lp[row], rp[row], &out_ptr[row]);
				else
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_mul_overflow(lp[row], rp[row], &out_ptr[row]);
				if (YAAP_UNLIKELY(ov))
				{
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (out_nulls[row] == 0)
							(void) EvalScalar(lp[row], rp[row]);
					});
				}
				return;
			}
			if (!l_const && r_const)
			{
				PropagateUnaryNulls(out_nulls, l_nulls, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t rc = arena.ConstantInt64(rhs_op.slot);
				bool ov = false;
				if (op_ == ArithOp::ADD)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_add_overflow(lp[row], rc, &out_ptr[row]);
				else if (op_ == ArithOp::SUB)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_sub_overflow(lp[row], rc, &out_ptr[row]);
				else
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_mul_overflow(lp[row], rc, &out_ptr[row]);
				if (YAAP_UNLIKELY(ov))
				{
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (out_nulls[row] == 0)
							(void) EvalScalar(lp[row], rc);
					});
				}
				return;
			}
			if (l_const && !r_const)
			{
				PropagateUnaryNulls(out_nulls, r_nulls, count);
				const int64_t lc = arena.ConstantInt64(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				bool ov = false;
				if (op_ == ArithOp::ADD)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_add_overflow(lc, rp[row], &out_ptr[row]);
				else if (op_ == ArithOp::SUB)
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_sub_overflow(lc, rp[row], &out_ptr[row]);
				else
					for (uint16_t row = 0; row < count; ++row)
						ov |= __builtin_mul_overflow(lc, rp[row], &out_ptr[row]);
				if (YAAP_UNLIKELY(ov))
				{
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (out_nulls[row] == 0)
							(void) EvalScalar(lc, rp[row]);
					});
				}
				return;
			}
		}

		int64_t *out_ptr = arena.EnsureInt64Slot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
				(r_const && arena.ConstantIsNull(rhs_op.slot)) ||
				(!l_const && l_nulls[row] != 0) ||
				(!r_const && r_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t l = ReadIntFromOperandRow(arena, lhs_op, row);
			const int64_t r = ReadIntFromOperandRow(arena, rhs_op, row);
			out_ptr[row] = EvalScalar(l, r);
			out_nulls[row] = 0;
		});
	}

private:
	inline int64_t EvalScalar(int64_t l, int64_t r) const
	{
		int64_t res = 0;
		switch (op_)
		{
			case ArithOp::ADD:
				if (YAAP_UNLIKELY(__builtin_add_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
				return res;
			case ArithOp::SUB:
				if (YAAP_UNLIKELY(__builtin_sub_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
				return res;
			case ArithOp::MUL:
				if (YAAP_UNLIKELY(__builtin_mul_overflow(l, r, &res)))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
				return res;
			case ArithOp::DIV:
				if (YAAP_UNLIKELY(r == 0))
					throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
				if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
					throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
				return l / r;
			case ArithOp::MOD:
				if (YAAP_UNLIKELY(r == 0))
					throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
				if (YAAP_UNLIKELY(l == std::numeric_limits<int64_t>::min() && r == -1))
					return 0;
				return l % r;
		}
		return 0;
	}

	ArithOp op_;
};

class Int64CheckedUnaryKernel final : public NativeScalarFunction {
public:
	Int64CheckedUnaryKernel(NativeKernelId id, bool is_abs)
		: NativeScalarFunction(id, FunctionProperties{true, true, true, ExecutionPlacement::ANY_WORKER}),
		  is_abs_(is_abs) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetInt64Constant(step.out.slot, 0, true);
				return;
			}
			const int64_t v = ReadIntFromOperandRow(arena, in_op, 0);
			arena.SetInt64Constant(step.out.slot, EvalScalar(v), false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		arena.ClearWide128(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		int64_t *out_ptr = arena.EnsureInt64Slot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			const int64_t v = ReadIntFromOperandRow(arena, in_op, row);
			out_ptr[row] = EvalScalar(v);
			out_nulls[row] = 0;
		});
	}

private:
	inline int64_t EvalScalar(int64_t v) const
	{
		if (YAAP_UNLIKELY(v == std::numeric_limits<int64_t>::min()))
			throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE, "bigint out of range");
		return is_abs_ ? (v < 0 ? -v : v) : -v;
	}

	bool is_abs_;
};

/* =========================================================================
 * Decimal Scaled Int64 / Automatic Wide128 Promotion Kernels
 * ========================================================================= */
class DecimalBinaryKernel final : public NativeScalarFunction {
public:
	DecimalBinaryKernel(NativeKernelId id, ArithOp op)
		: NativeScalarFunction(id, FunctionProperties{
			  true, true, (op == ArithOp::DIV || op == ArithOp::MOD),
			  ExecutionPlacement::ANY_WORKER}),
		  op_(op) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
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
			switch (op_)
			{
				case ArithOp::ADD:
					if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
					if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
					return l + r;
				case ArithOp::SUB:
					if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
					if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
					return l - r;
				case ArithOp::MUL:
				{
					NumericWideInt prod = l * r;
					const int prod_scale = lhs_scale + rhs_scale;
					if (prod_scale > out_scale)
						return prod / Pow10WideInt(prod_scale - out_scale);
					if (out_scale > prod_scale)
						return RescaleWideIntUp(prod, out_scale - prod_scale);
					return prod;
				}
				case ArithOp::DIV:
				{
					if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
						throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
					const int factor_exp = out_scale + rhs_scale - lhs_scale;
					if (factor_exp >= 0)
						return RescaleWideIntUp(l, factor_exp) / r;
					return l / RescaleWideIntUp(r, -factor_exp);
				}
				case ArithOp::MOD:
				{
					if (YAAP_UNLIKELY(r == WideIntFromInt64(0)))
						throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
					if (lhs_scale < out_scale) l = RescaleWideIntUp(l, out_scale - lhs_scale);
					if (rhs_scale < out_scale) r = RescaleWideIntUp(r, out_scale - rhs_scale);
					return l % r;
				}
			}
			return WideIntFromInt64(0);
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
			(op_ == ArithOp::MUL && lhs_scale + rhs_scale == out_scale) ||
			((op_ == ArithOp::ADD || op_ == ArithOp::SUB) &&
			 lhs_scale == out_scale && rhs_scale == out_scale);

		int64_t lc_orig = 0, lc_scaled = 0;
		int64_t rc_orig = 0, rc_scaled = 0;
		bool add_sub_const_rescaled = false;
		if ((op_ == ArithOp::ADD || op_ == ArithOp::SUB) && !any_wide && l_const != r_const)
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

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *l_nulls = l_const ? nullptr : arena.EnsureNullsSlot(lhs_op.slot);
		const uint8_t *r_nulls = r_const ? nullptr : arena.EnsureNullsSlot(rhs_op.slot);
		const uint16_t count = batch.physical_count;
		const bool dense = batch.IsDenseForArithmetic(ctx);
		const bool in_place = (!l_const && step.out.slot == lhs_op.slot) ||
							  (!r_const && step.out.slot == rhs_op.slot);

		if (dense && !any_wide && (exact_aligned || add_sub_const_rescaled) &&
			lhs_op.bank == BatchVectorBank::INT64 &&
			rhs_op.bank == BatchVectorBank::INT64)
		{
			arena.ClearWide128(step.out.slot);
			int64_t *__restrict out_ptr = arena.EnsureInt64Slot(step.out.slot);

			if (!l_const && !r_const)
			{
				bool any_null = false;
				PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (op_ == ArithOp::MUL)
					? (SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
				if (YAAP_LIKELY(safe))
				{
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] * rp[r];
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] + rp[r];
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] - rp[r];
					return;
				}
				if (!in_place)
				{
					bool ov = false;
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_mul_overflow(lp[r], rp[r], &out_ptr[r]);
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_add_overflow(lp[r], rp[r], &out_ptr[r]);
					else
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_sub_overflow(lp[r], rp[r], &out_ptr[r]);
					if (YAAP_UNLIKELY(ov))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								StoreWideOrInt64(arena, step.out.slot, row,
												 eval_wide(WideIntFromInt64(lp[row]), WideIntFromInt64(rp[row])));
						});
					}
					return;
				}
			}
			else if (!l_const && r_const)
			{
				PropagateUnaryNulls(out_nulls, l_nulls, count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t r_orig = add_sub_const_rescaled ? rc_orig : arena.ConstantInt64(rhs_op.slot);
				const int64_t rc = add_sub_const_rescaled ? rc_scaled : r_orig;
				const uint64_t fold_l = MaxSignMagnitudeFold(lp, count);
				const uint64_t fold_r = FoldInt64SignMagnitude(rc);
				const bool safe = (op_ == ArithOp::MUL)
					? (rc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
				if (YAAP_LIKELY(safe))
				{
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] * rc;
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] + rc;
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] - rc;
					return;
				}
				if (!in_place)
				{
					bool ov = false;
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_mul_overflow(lp[r], rc, &out_ptr[r]);
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_add_overflow(lp[r], rc, &out_ptr[r]);
					else
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_sub_overflow(lp[r], rc, &out_ptr[r]);
					if (YAAP_UNLIKELY(ov))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								StoreWideOrInt64(arena, step.out.slot, row,
												 eval_wide(WideIntFromInt64(lp[row]), WideIntFromInt64(r_orig)));
						});
					}
					return;
				}
			}
			else if (l_const && !r_const)
			{
				PropagateUnaryNulls(out_nulls, r_nulls, count);
				const int64_t l_orig = add_sub_const_rescaled ? lc_orig : arena.ConstantInt64(lhs_op.slot);
				const int64_t lc = add_sub_const_rescaled ? lc_scaled : l_orig;
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				const uint64_t fold_l = FoldInt64SignMagnitude(lc);
				const uint64_t fold_r = MaxSignMagnitudeFold(rp, count);
				const bool safe = (op_ == ArithOp::MUL)
					? (lc == 0 || SignMagnitudeBitsFromFold(fold_l) + SignMagnitudeBitsFromFold(fold_r) <= 62)
					: ((fold_l | fold_r) < (1ULL << 62));
				if (YAAP_LIKELY(safe))
				{
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc * rp[r];
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc + rp[r];
					else
						for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lc - rp[r];
					return;
				}
				if (!in_place)
				{
					bool ov = false;
					if (op_ == ArithOp::MUL)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_mul_overflow(lc, rp[r], &out_ptr[r]);
					else if (op_ == ArithOp::ADD)
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_add_overflow(lc, rp[r], &out_ptr[r]);
					else
						for (uint16_t r = 0; r < count; ++r) ov |= __builtin_sub_overflow(lc, rp[r], &out_ptr[r]);
					if (YAAP_UNLIKELY(ov))
					{
						batch.ForEachActiveRow(ctx, [&](uint16_t row) {
							if (out_nulls[row] == 0)
								StoreWideOrInt64(arena, step.out.slot, row,
												 eval_wide(WideIntFromInt64(l_orig), WideIntFromInt64(rp[row])));
						});
					}
					return;
				}
			}
		}

		if (!in_place)
			arena.ClearWide128(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
				(r_const && arena.ConstantIsNull(rhs_op.slot)) ||
				(!l_const && l_nulls[row] != 0) ||
				(!r_const && r_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			const NumericWideInt lv = l_const
				? read_wide_const(lhs_op)
				: (lhs_op.bank == BatchVectorBank::INT32
					   ? WideIntFromInt64(arena.TryInt32Slot(lhs_op.slot)[row])
					   : arena.GetWide128(lhs_op.slot, row));
			const NumericWideInt rv = r_const
				? read_wide_const(rhs_op)
				: (rhs_op.bank == BatchVectorBank::INT32
					   ? WideIntFromInt64(arena.TryInt32Slot(rhs_op.slot)[row])
					   : arena.GetWide128(rhs_op.slot, row));
			StoreWideOrInt64(arena, step.out.slot, row, eval_wide(lv, rv));
			out_nulls[row] = 0;
		});
	}

private:
	ArithOp op_;
};

class DecimalUnaryKernel final : public NativeScalarFunction {
public:
	enum class Kind : uint8_t { NEG, ABS, ROUND, FLOOR, CEIL, RESCALE };

	DecimalUnaryKernel(NativeKernelId id, Kind kind)
		: NativeScalarFunction(id, FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  kind_(kind) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const int in_scale = in_op.type.scale;
		const int out_scale = step.out.type.scale;
		int target_digits = 0;
		if (kind_ == Kind::ROUND)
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
			switch (kind_)
			{
				case Kind::NEG:
					return -v;
				case Kind::ABS:
					return v < WideIntFromInt64(0) ? -v : v;
				case Kind::RESCALE:
				{
					if (out_scale == in_scale)
						return v;
					if (out_scale > in_scale)
						return RescaleWideIntUp(v, out_scale - in_scale);
					return v / Pow10WideInt(in_scale - out_scale);
				}
				case Kind::FLOOR:
				case Kind::CEIL:
				{
					if (in_scale <= 0)
						return v;
					const NumericWideInt div = Pow10WideInt(in_scale);
					NumericWideInt q = v / div;
					const NumericWideInt r = v % div;
					if (kind_ == Kind::FLOOR && r < WideIntFromInt64(0))
						q = q - WideIntFromInt64(1);
					else if (kind_ == Kind::CEIL && r > WideIntFromInt64(0))
						q = q + WideIntFromInt64(1);
					if (out_scale > 0)
						q = RescaleWideIntUp(q, out_scale);
					return q;
				}
				case Kind::ROUND:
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
			}
			return v;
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
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			const NumericWideInt v = (in_op.bank == BatchVectorBank::INT32)
				? WideIntFromInt64(arena.TryInt32Slot(in_op.slot)[row])
				: arena.GetWide128(in_op.slot, row);
			StoreWideOrInt64(arena, step.out.slot, row, eval_val(v));
			out_nulls[row] = 0;
		});
	}

private:
	Kind kind_;
};

/* =========================================================================
 * IEEE-754 Double Arithmetic
 * ========================================================================= */
class DoubleBinaryKernel final : public NativeScalarFunction {
public:
	DoubleBinaryKernel(NativeKernelId id, ArithOp op)
		: NativeScalarFunction(id, FunctionProperties{true, true, op == ArithOp::DIV, ExecutionPlacement::ANY_WORKER}),
		  op_(op) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);

		auto eval_f64 = [&](double l, double r) -> double {
			switch (op_)
			{
				case ArithOp::ADD: return l + r;
				case ArithOp::SUB: return l - r;
				case ArithOp::MUL: return l * r;
				case ArithOp::DIV:
					if (YAAP_UNLIKELY(r == 0.0))
						throw CoreEvalError(CoreErrorCode::DIVISION_BY_ZERO, "division by zero");
					return l / r;
				default: return 0.0;
			}
		};

		if (ctx.active_rows_override == nullptr && l_const && r_const)
		{
			if (arena.ConstantIsNull(lhs_op.slot) || arena.ConstantIsNull(rhs_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			arena.SetDoubleConstant(step.out.slot,
									eval_f64(arena.ConstantDouble(lhs_op.slot),
											 arena.ConstantDouble(rhs_op.slot)),
									false);
			return;
		}
		if (ctx.active_rows_override == nullptr &&
			((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
			 (r_const && arena.ConstantIsNull(rhs_op.slot))))
		{
			arena.SetDoubleConstant(step.out.slot, 0.0, true);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
		if (!r_const) EnsureMaterializedFlat(arena, rhs_op);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *l_nulls = l_const ? nullptr : arena.EnsureNullsSlot(lhs_op.slot);
		const uint8_t *r_nulls = r_const ? nullptr : arena.EnsureNullsSlot(rhs_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);
		const uint16_t count = batch.physical_count;

		if (batch.IsDenseForArithmetic(ctx) && op_ != ArithOp::DIV && !l_const && !r_const)
		{
			bool any_null = false;
			PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
			const double *__restrict lp = arena.EnsureDoubleSlot(lhs_op.slot);
			const double *__restrict rp = arena.EnsureDoubleSlot(rhs_op.slot);
			if (op_ == ArithOp::ADD)
				for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] + rp[r];
			else if (op_ == ArithOp::SUB)
				for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] - rp[r];
			else
				for (uint16_t r = 0; r < count; ++r) out_ptr[r] = lp[r] * rp[r];
			return;
		}

		const double *lp = l_const ? nullptr : arena.EnsureDoubleSlot(lhs_op.slot);
		const double *rp = r_const ? nullptr : arena.EnsureDoubleSlot(rhs_op.slot);
		const double lc = l_const ? arena.ConstantDouble(lhs_op.slot) : 0.0;
		const double rc = r_const ? arena.ConstantDouble(rhs_op.slot) : 0.0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
				(r_const && arena.ConstantIsNull(rhs_op.slot)) ||
				(!l_const && l_nulls[row] != 0) ||
				(!r_const && r_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			out_ptr[row] = eval_f64(l_const ? lc : lp[row], r_const ? rc : rp[row]);
			out_nulls[row] = 0;
		});
	}

private:
	ArithOp op_;
};

class DoubleUnaryKernel final : public NativeScalarFunction {
public:
	enum class Kind : uint8_t { NEG, ABS, ROUND, FLOOR, CEIL };

	DoubleUnaryKernel(NativeKernelId id, Kind kind)
		: NativeScalarFunction(id, FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}),
		  kind_(kind) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		auto eval_val = [&](double v) -> double {
			switch (kind_)
			{
				case Kind::NEG:   return -v;
				case Kind::ABS:   return std::fabs(v);
				case Kind::ROUND: return std::rint(v);
				case Kind::FLOOR: return std::floor(v);
				case Kind::CEIL:  return std::ceil(v);
			}
			return v;
		};
		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
		{
			if (arena.ConstantIsNull(in_op.slot))
			{
				arena.SetDoubleConstant(step.out.slot, 0.0, true);
				return;
			}
			arena.SetDoubleConstant(step.out.slot, eval_val(arena.ConstantDouble(in_op.slot)), false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		EnsureMaterializedFlat(arena, in_op);
		const uint8_t *in_nulls = arena.EnsureNullsSlot(in_op.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const double *in_ptr = arena.EnsureDoubleSlot(in_op.slot);
		double *out_ptr = arena.EnsureDoubleSlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_nulls[row] != 0)
			{
				out_nulls[row] = 1;
				return;
			}
			out_ptr[row] = eval_val(in_ptr[row]);
			out_nulls[row] = 0;
		});
	}

private:
	Kind kind_;
};

}  // namespace

void
RegisterArithmeticKernels(const RegisterKernelFn &reg)
{
	/* INTEGER (32-bit checked) */
	reg("add_checked", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedBinaryKernel>(NativeKernelId::kAddI32Checked, ArithOp::ADD), false);
	reg("subtract_checked", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedBinaryKernel>(NativeKernelId::kSubI32Checked, ArithOp::SUB), false);
	reg("multiply_checked", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedBinaryKernel>(NativeKernelId::kMulI32Checked, ArithOp::MUL), false);
	reg("divide_checked", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedBinaryKernel>(NativeKernelId::kDivI32Checked, ArithOp::DIV), false);
	reg("modulo_checked", {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedBinaryKernel>(NativeKernelId::kModI32Checked, ArithOp::MOD), false);
	reg("negate_checked", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedUnaryKernel>(NativeKernelId::kNegI32Checked, false), false);
	reg("abs", {LogicalTypeId::INTEGER}, LogicalTypeId::INTEGER,
		std::make_shared<Int32CheckedUnaryKernel>(NativeKernelId::kAbsI32Checked, true), false);

	/* BIGINT (64-bit checked) */
	reg("add_checked", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedBinaryKernel>(NativeKernelId::kAddI64Checked, ArithOp::ADD), false);
	reg("subtract_checked", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedBinaryKernel>(NativeKernelId::kSubI64Checked, ArithOp::SUB), false);
	reg("multiply_checked", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedBinaryKernel>(NativeKernelId::kMulI64Checked, ArithOp::MUL), false);
	reg("divide_checked", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedBinaryKernel>(NativeKernelId::kDivI64Checked, ArithOp::DIV), false);
	reg("modulo_checked", {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedBinaryKernel>(NativeKernelId::kModI64Checked, ArithOp::MOD), false);
	reg("negate_checked", {LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedUnaryKernel>(NativeKernelId::kNegI64Checked, false), false);
	reg("abs", {LogicalTypeId::BIGINT}, LogicalTypeId::BIGINT,
		std::make_shared<Int64CheckedUnaryKernel>(NativeKernelId::kAbsI64Checked, true), false);

	/* DECIMAL (scaled int64 + automatic Wide128 overflow promotion) */
	reg("add", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalBinaryKernel>(NativeKernelId::kAddDec, ArithOp::ADD), false);
	reg("subtract", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalBinaryKernel>(NativeKernelId::kSubDec, ArithOp::SUB), false);
	reg("multiply", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalBinaryKernel>(NativeKernelId::kMulDec, ArithOp::MUL), false);
	reg("divide", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalBinaryKernel>(NativeKernelId::kDivDec, ArithOp::DIV), false);
	reg("modulo", {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalBinaryKernel>(NativeKernelId::kModDec, ArithOp::MOD), false);
	reg("negate", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kNegDec, DecimalUnaryKernel::Kind::NEG), false);
	reg("abs", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kAbsDec, DecimalUnaryKernel::Kind::ABS), false);
	reg("round", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kRoundDec, DecimalUnaryKernel::Kind::ROUND), false);
	reg("round", {LogicalTypeId::DECIMAL, LogicalTypeId::INTEGER}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kRoundDec, DecimalUnaryKernel::Kind::ROUND), false);
	reg("floor", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kFloorDec, DecimalUnaryKernel::Kind::FLOOR), false);
	reg("ceil", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kCeilDec, DecimalUnaryKernel::Kind::CEIL), false);
	reg("rescale", {LogicalTypeId::DECIMAL}, LogicalTypeId::DECIMAL,
		std::make_shared<DecimalUnaryKernel>(NativeKernelId::kRescaleDec, DecimalUnaryKernel::Kind::RESCALE), false);

	/* DOUBLE */
	reg("add", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleBinaryKernel>(NativeKernelId::kAddF64, ArithOp::ADD), false);
	reg("subtract", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleBinaryKernel>(NativeKernelId::kSubF64, ArithOp::SUB), false);
	reg("multiply", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleBinaryKernel>(NativeKernelId::kMulF64, ArithOp::MUL), false);
	reg("divide", {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleBinaryKernel>(NativeKernelId::kDivF64, ArithOp::DIV), false);
	reg("negate", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleUnaryKernel>(NativeKernelId::kNegF64, DoubleUnaryKernel::Kind::NEG), false);
	reg("abs", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleUnaryKernel>(NativeKernelId::kAbsF64, DoubleUnaryKernel::Kind::ABS), false);
	reg("round", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleUnaryKernel>(NativeKernelId::kRoundF64, DoubleUnaryKernel::Kind::ROUND), false);
	reg("floor", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleUnaryKernel>(NativeKernelId::kFloorF64, DoubleUnaryKernel::Kind::FLOOR), false);
	reg("ceil", {LogicalTypeId::DOUBLE}, LogicalTypeId::DOUBLE,
		std::make_shared<DoubleUnaryKernel>(NativeKernelId::kCeilF64, DoubleUnaryKernel::Kind::CEIL), false);
}

}  // namespace yaap::core::kernels
