#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <algorithm>
#include <cstring>

namespace yaap::core::kernels {

namespace {

template <typename T, typename ReadFn, typename CmpFn>
inline void
ExecuteScalarCmp(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program,
				 CmpKind kind,
				 ReadFn &&read_val,
				 CmpFn &&cmp_fn)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);

	auto eval_nulls = [&](bool ln, bool rn) -> bool {
		if (kind == CmpKind::IS_DISTINCT)
			return ln != rn;
		if (kind == CmpKind::IS_NOT_DISTINCT)
			return ln == rn;
		return false;
	};

	if (ctx.active_rows_override == nullptr && l_const && r_const)
	{
		const bool ln = arena.ConstantIsNull(lhs_op.slot);
		const bool rn = arena.ConstantIsNull(rhs_op.slot);
		if (ln || rn)
		{
			if (!null_aware)
				EmitBoolConstant(arena, step.out, false, true);
			else
				EmitBoolConstant(arena, step.out, eval_nulls(ln, rn), false);
			return;
		}
		const T l = read_val(lhs_op, 0);
		const T r = read_val(rhs_op, 0);
		EmitBoolConstant(arena, step.out, EvalCmpResult(cmp_fn(l, r), kind), false);
		return;
	}
	if (!null_aware && ctx.active_rows_override == nullptr &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		EmitBoolConstant(arena, step.out, false, true);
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

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? arena.ConstantIsNull(lhs_op.slot) : (l_nulls[row] != 0);
		const bool rn = r_const ? arena.ConstantIsNull(rhs_op.slot) : (r_nulls[row] != 0);
		if (ln || rn)
		{
			if (!null_aware)
			{
				out_nulls[row] = 1;
				return;
			}
			WriteOutBool(arena, step.out, row, eval_nulls(ln, rn));
			out_nulls[row] = 0;
			return;
		}
		const T l = read_val(lhs_op, row);
		const T r = read_val(rhs_op, row);
		WriteOutBool(arena, step.out, row, EvalCmpResult(cmp_fn(l, r), kind));
		out_nulls[row] = 0;
	});
}

class Int32CmpKernel final : public NativeScalarFunction {
public:
	Int32CmpKernel()
		: NativeScalarFunction(NativeKernelId::kCmpI32,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		ExecuteScalarCmp<int32_t>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> int32_t {
				return static_cast<int32_t>(ReadIntFromOperandRow(arena, op, row));
			},
			[](int32_t l, int32_t r) -> int { return (l > r) - (l < r); });
	}
};

class Int64CmpKernel final : public NativeScalarFunction {
public:
	Int64CmpKernel()
		: NativeScalarFunction(NativeKernelId::kCmpI64,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);

		/* Dense SIMD fast path when flat int64 + constant int64 (or two flat int64s). */
		if (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT &&
			batch.IsDenseFlat(ctx) &&
			lhs_op.bank == BatchVectorBank::INT64 &&
			rhs_op.bank == BatchVectorBank::INT64 &&
			step.out.bank == BatchVectorBank::INT64 &&
			!arena.HasDictionary(lhs_op.slot, BatchVectorBank::INT64) &&
			!arena.HasDictionary(rhs_op.slot, BatchVectorBank::INT64))
		{
			const bool l_const = arena.IsConstant(lhs_op.slot);
			const bool r_const = arena.IsConstant(rhs_op.slot);
			const uint16_t count = batch.physical_count;
			if (!l_const && r_const && !arena.ConstantIsNull(rhs_op.slot))
			{
				arena.ClearConstant(step.out.slot);
				arena.ClearWide128(step.out.slot);
				uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
				PropagateUnaryNulls(out_nulls, arena.EnsureNullsSlot(lhs_op.slot), count);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				int64_t *__restrict out_p = arena.EnsureInt64Slot(step.out.slot);
				const int64_t rc = arena.ConstantInt64(rhs_op.slot);
				switch (kind)
				{
					case CmpKind::EQ: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] == rc) ? 1 : 0; break;
					case CmpKind::NE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] != rc) ? 1 : 0; break;
					case CmpKind::LT: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] < rc) ? 1 : 0; break;
					case CmpKind::LE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] <= rc) ? 1 : 0; break;
					case CmpKind::GT: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] > rc) ? 1 : 0; break;
					case CmpKind::GE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] >= rc) ? 1 : 0; break;
					default: break;
				}
				return;
			}
			if (!l_const && !r_const)
			{
				arena.ClearConstant(step.out.slot);
				arena.ClearWide128(step.out.slot);
				uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
				bool any_null = false;
				PropagateBinaryNulls(out_nulls, arena.EnsureNullsSlot(lhs_op.slot),
									 arena.EnsureNullsSlot(rhs_op.slot), count, any_null);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				int64_t *__restrict out_p = arena.EnsureInt64Slot(step.out.slot);
				switch (kind)
				{
					case CmpKind::EQ: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] == rp[i]) ? 1 : 0; break;
					case CmpKind::NE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] != rp[i]) ? 1 : 0; break;
					case CmpKind::LT: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] < rp[i]) ? 1 : 0; break;
					case CmpKind::LE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] <= rp[i]) ? 1 : 0; break;
					case CmpKind::GT: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] > rp[i]) ? 1 : 0; break;
					case CmpKind::GE: for (uint16_t i = 0; i < count; ++i) out_p[i] = (lp[i] >= rp[i]) ? 1 : 0; break;
					default: break;
				}
				return;
			}
		}

		ExecuteScalarCmp<int64_t>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> int64_t {
				return ReadIntFromOperandRow(arena, op, row);
			},
			[](int64_t l, int64_t r) -> int { return (l > r) - (l < r); });
	}
};

class UInt32CmpKernel final : public NativeScalarFunction {
public:
	UInt32CmpKernel()
		: NativeScalarFunction(NativeKernelId::kCmpU32,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		ExecuteScalarCmp<uint32_t>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> uint32_t {
				return static_cast<uint32_t>(ReadIntFromOperandRow(arena, op, row));
			},
			[](uint32_t l, uint32_t r) -> int { return (l > r) - (l < r); });
	}
};

inline CmpKind
FlipCmpKind(CmpKind kind) noexcept
{
	switch (kind)
	{
		case CmpKind::LT: return CmpKind::GT;
		case CmpKind::LE: return CmpKind::GE;
		case CmpKind::GT: return CmpKind::LT;
		case CmpKind::GE: return CmpKind::LE;
		default:          return kind;
	}
}

template <typename CmpOp>
inline void
FillBoolInt32Cmp(uint16_t count, int32_t *__restrict out_p, CmpKind kind, CmpOp &&val_pair)
{
	switch (kind)
	{
		case CmpKind::EQ: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l == r) ? 1 : 0; } break;
		case CmpKind::NE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l != r) ? 1 : 0; } break;
		case CmpKind::LT: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l < r) ? 1 : 0; } break;
		case CmpKind::LE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l <= r) ? 1 : 0; } break;
		case CmpKind::GT: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l > r) ? 1 : 0; } break;
		case CmpKind::GE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_p[i] = (l >= r) ? 1 : 0; } break;
		default: break;
	}
}

inline bool
CheckSafeScaledInt64(const int64_t *__restrict vals,
					 const uint8_t *__restrict nulls,
					 uint16_t count,
					 int scale_diff,
					 int64_t &mult_out) noexcept
{
	if (scale_diff == 0)
	{
		mult_out = 1;
		return true;
	}
	if (scale_diff < 0 || scale_diff > 12)
		return false;
	if (!Pow10Int64(scale_diff, mult_out))
		return false;
	uint64_t fold = 0;
	if (!ColumnHasNulls(nulls, count))
	{
		fold = MaxSignMagnitudeFold(vals, count);
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (nulls[i] == 0)
				fold |= FoldInt64SignMagnitude(vals[i]);
		}
	}
	const uint64_t mfold = FoldInt64SignMagnitude(mult_out);
	return SignMagnitudeBitsFromFold(fold) + SignMagnitudeBitsFromFold(mfold) <= 61;
}

class DecimalCmpKernel final : public NativeScalarFunction {
public:
	DecimalCmpKernel()
		: NativeScalarFunction(NativeKernelId::kCmpDec,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const int l_scale = lhs_op.type.scale;
		const int r_scale = rhs_op.type.scale;
		const int common_scale = std::max(l_scale, r_scale);
		const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);
		const bool any_wide =
			(l_const ? arena.ConstantIsWide128(lhs_op.slot) : arena.HasWide128(lhs_op.slot)) ||
			(r_const ? arena.ConstantIsWide128(rhs_op.slot) : arena.HasWide128(rhs_op.slot));

		if (!null_aware && !any_wide && batch.IsDenseFlat(ctx) &&
			lhs_op.bank == BatchVectorBank::INT64 &&
			rhs_op.bank == BatchVectorBank::INT64 &&
			step.out.bank == BatchVectorBank::INT32 &&
			!arena.HasDictionary(lhs_op.slot, BatchVectorBank::INT64) &&
			!arena.HasDictionary(rhs_op.slot, BatchVectorBank::INT64))
		{
			const uint16_t count = batch.physical_count;
			if (l_const != r_const)
			{
				const StepOperand &col_op = l_const ? rhs_op : lhs_op;
				const StepOperand &cst_op = l_const ? lhs_op : rhs_op;
				const int col_scale = l_const ? r_scale : l_scale;
				const int cst_scale = l_const ? l_scale : r_scale;
				const CmpKind eff_kind = l_const ? FlipCmpKind(kind) : kind;

				if (arena.ConstantIsNull(cst_op.slot))
				{
					EmitBoolConstant(arena, step.out, false, true);
					return;
				}
				const uint8_t *col_nulls = arena.EnsureNullsSlot(col_op.slot);
				const int64_t *__restrict cp = arena.EnsureInt64Slot(col_op.slot);
				const int64_t c_orig = arena.ConstantInt64(cst_op.slot);
				int64_t c_scaled = c_orig;
				int64_t col_mult = 1;
				bool fast_ok = false;

				if (col_scale == cst_scale)
				{
					fast_ok = true;
				}
				else if (cst_scale < col_scale && col_scale - cst_scale <= 12)
				{
					int64_t m = 1;
					fast_ok = Pow10Int64(col_scale - cst_scale, m) &&
							  !__builtin_mul_overflow(c_orig, m, &c_scaled);
				}
				else if (col_scale < cst_scale &&
						 CheckSafeScaledInt64(cp, col_nulls, count, cst_scale - col_scale, col_mult))
				{
					fast_ok = true;
				}

				if (fast_ok)
				{
					arena.ClearConstant(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					PropagateUnaryNulls(out_nulls, col_nulls, count);
					int32_t *__restrict out_p = arena.EnsureInt32Slot(step.out.slot);
					if (col_mult == 1)
					{
						FillBoolInt32Cmp(count, out_p, eff_kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{cp[i], c_scaled};
						});
					}
					else
					{
						const bool has_nulls = ColumnHasNulls(col_nulls, count);
						if (!has_nulls)
						{
							FillBoolInt32Cmp(count, out_p, eff_kind, [&](uint16_t i) {
								return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled};
							});
						}
						else
						{
							FillBoolInt32Cmp(count, out_p, eff_kind, [&](uint16_t i) {
								const int64_t v = (col_nulls[i] == 0) ? (cp[i] * col_mult) : 0;
								return std::pair<int64_t, int64_t>{v, c_scaled};
							});
						}
					}
					return;
				}
			}
			else if (!l_const && !r_const)
			{
				const uint8_t *l_nulls = arena.EnsureNullsSlot(lhs_op.slot);
				const uint8_t *r_nulls = arena.EnsureNullsSlot(rhs_op.slot);
				const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
				const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
				int64_t l_mult = 1;
				int64_t r_mult = 1;
				const bool fast_ok =
					(l_scale == r_scale) ||
					(l_scale < r_scale && CheckSafeScaledInt64(lp, l_nulls, count, r_scale - l_scale, l_mult)) ||
					(r_scale < l_scale && CheckSafeScaledInt64(rp, r_nulls, count, l_scale - r_scale, r_mult));
				if (fast_ok)
				{
					arena.ClearConstant(step.out.slot);
					uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
					bool any_null = false;
					PropagateBinaryNulls(out_nulls, l_nulls, r_nulls, count, any_null);
					int32_t *__restrict out_p = arena.EnsureInt32Slot(step.out.slot);
					if (l_mult == 1 && r_mult == 1)
					{
						FillBoolInt32Cmp(count, out_p, kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{lp[i], rp[i]};
						});
					}
					else if (!any_null)
					{
						FillBoolInt32Cmp(count, out_p, kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
						});
					}
					else
					{
						FillBoolInt32Cmp(count, out_p, kind, [&](uint16_t i) {
							if (out_nulls[i] != 0)
								return std::pair<int64_t, int64_t>{0, 0};
							return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
						});
					}
					return;
				}
			}
		}

		ExecuteScalarCmp<NumericWideInt>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> NumericWideInt {
				NumericWideInt v = arena.IsConstant(op.slot)
					? (op.bank == BatchVectorBank::INT32
						   ? WideIntFromInt64(arena.ConstantInt32(op.slot))
						   : arena.ConstantWide128(op.slot))
					: (op.bank == BatchVectorBank::INT32
						   ? WideIntFromInt64(arena.TryInt32Slot(op.slot)[row])
						   : arena.GetWide128(op.slot, row));
				if (op.type.scale < common_scale)
					v = RescaleWideIntUp(v, common_scale - op.type.scale);
				return v;
			},
			[](NumericWideInt l, NumericWideInt r) -> int {
				return (l > r) ? 1 : (l < r ? -1 : 0);
			});
	}
};

class DoubleCmpKernel final : public NativeScalarFunction {
public:
	DoubleCmpKernel()
		: NativeScalarFunction(NativeKernelId::kCmpF64,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		ExecuteScalarCmp<double>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> double {
				return arena.IsConstant(op.slot)
					? arena.ConstantDouble(op.slot)
					: arena.EnsureDoubleSlot(op.slot)[row];
			},
			CompareDoublePg);
	}
};

class StringBytesCmpKernel final : public NativeScalarFunction {
public:
	StringBytesCmpKernel(NativeKernelId id, bool trim_bpchar)
		: NativeScalarFunction(id, FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}),
		  trim_bpchar_(trim_bpchar) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const CmpKind kind = static_cast<CmpKind>(step.op_param);
		const StepOperand &lhs_op = program.GetArg(step, 0);
		const StepOperand &rhs_op = program.GetArg(step, 1);
		const bool trim = trim_bpchar_ ||
			lhs_op.type.TrimsTrailingSpaces() ||
			rhs_op.type.TrimsTrailingSpaces();
		const bool eq_ne_only =
			(kind == CmpKind::EQ || kind == CmpKind::NE ||
			 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
		const bool l_const = arena.IsConstant(lhs_op.slot);
		const bool r_const = arena.IsConstant(rhs_op.slot);

		/* Dense prefix-accelerated EQ/NE fast path for column-vs-constant strings/bpchar. */
		if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
			batch.IsDenseFlat(ctx) &&
			l_const != r_const &&
			step.out.bank == BatchVectorBank::INT32)
		{
			const StepOperand &col_op = l_const ? rhs_op : lhs_op;
			const StepOperand &cst_op = l_const ? lhs_op : rhs_op;
			if (!arena.HasDictionary(col_op.slot, BatchVectorBank::STRING))
			{
				if (arena.ConstantIsNull(cst_op.slot))
				{
					EmitBoolConstant(arena, step.out, false, true);
					return;
				}
				const EvalStringRef rr = arena.ConstantString(cst_op.slot);
				const char *rp = batch.GetStringPtr(rr);
				const uint32_t rlen = trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
				const uint16_t count = batch.physical_count;
				arena.ClearConstant(step.out.slot);
				const uint8_t *c_nulls = arena.EnsureNullsSlot(col_op.slot);
				uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
				PropagateUnaryNulls(out_nulls, c_nulls, count);
				const bool has_nulls = ColumnHasNulls(c_nulls, count);
				const EvalStringRef *__restrict refs = arena.EnsureStringSlot(col_op.slot);
				int32_t *__restrict out_p = arena.EnsureInt32Slot(step.out.slot);
				const int32_t t_val = (kind == CmpKind::EQ) ? 1 : 0;
				const int32_t f_val = 1 - t_val;

				uint64_t prefix_mask = 0;
				if (rlen > 0)
					std::memset(&prefix_mask, 0xff, std::min<uint32_t>(rlen, 8u));
				const uint64_t r_masked_prefix = rr.prefix & prefix_mask;

				auto check_eq = [&](const EvalStringRef &lr) noexcept -> bool {
					if (!trim)
					{
						if (lr.len != rlen)
							return false;
						if (rlen == 0)
							return true;
						if (lr.prefix != rr.prefix)
							return false;
						if (rlen <= 8)
							return true;
						const char *lp = batch.GetStringPtr(lr);
						return lp != nullptr && std::memcmp(lp + 8, rp + 8, rlen - 8) == 0;
					}
					if (lr.len < rlen)
						return false;
					if (rlen == 0)
					{
						if (lr.len == 0)
							return true;
						const char *lp = batch.GetStringPtr(lr);
						return TrimTrailingSpacesLen(lp ? lp : "", lr.len) == 0;
					}
					if (((lr.prefix ^ r_masked_prefix) & prefix_mask) != 0)
						return false;
					if (lr.len == rlen)
					{
						if (rlen <= 8)
							return true;
						const char *lp = batch.GetStringPtr(lr);
						return lp != nullptr && std::memcmp(lp + 8, rp + 8, rlen - 8) == 0;
					}
					const char *lp = batch.GetStringPtr(lr);
					if (lp == nullptr)
						return false;
					if (rlen > 8 && std::memcmp(lp + 8, rp + 8, rlen - 8) != 0)
						return false;
					return TrimTrailingSpacesLen(lp + rlen, lr.len - rlen) == 0;
				};

				if (!has_nulls)
				{
					for (uint16_t i = 0; i < count; ++i)
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
				else
				{
					for (uint16_t i = 0; i < count; ++i)
					{
						if (c_nulls[i] != 0)
							continue;
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
					}
				}
				return;
			}
		}

		auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
			const char *lp = batch.GetStringPtr(lr);
			const char *rp = batch.GetStringPtr(rr);
			const uint32_t llen = trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
			const uint32_t rlen = trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
			if (eq_ne_only)
			{
				if (llen != rlen)
					return 1;
				if (llen == 0)
					return 0;
				if ((!trim || llen >= 8) && lr.prefix != rr.prefix)
					return 1;
				return std::memcmp(lp, rp, llen) == 0 ? 0 : 1;
			}
			const uint32_t min_len = std::min(llen, rlen);
			if (min_len > 0)
			{
				const int c = std::memcmp(lp, rp, min_len);
				if (c != 0)
					return c;
			}
			return (llen > rlen) - (llen < rlen);
		};

		ExecuteScalarCmp<EvalStringRef>(
			ctx, batch, step, program, kind,
			[&](const StepOperand &op, uint16_t row) -> EvalStringRef {
				return arena.IsConstant(op.slot)
					? arena.ConstantString(op.slot)
					: arena.EnsureStringSlot(op.slot)[row];
			},
			cmp_refs);
	}

private:
	bool trim_bpchar_;
};

}  // namespace

void
RegisterComparisonKernels(const RegisterKernelFn &reg)
{
	auto int32_k = std::make_shared<Int32CmpKernel>();
	auto int64_k = std::make_shared<Int64CmpKernel>();
	auto uint32_k = std::make_shared<UInt32CmpKernel>();
	auto dec_k = std::make_shared<DecimalCmpKernel>();
	auto f64_k = std::make_shared<DoubleCmpKernel>();
	auto str_eq_k = std::make_shared<StringBytesCmpKernel>(NativeKernelId::kCmpStrEqNe, false);
	auto str_ord_k = std::make_shared<StringBytesCmpKernel>(NativeKernelId::kCmpStrOrder, false);
	auto bytes_eq_k = std::make_shared<StringBytesCmpKernel>(NativeKernelId::kCmpBytesEqNe, false);
	auto bytes_ord_k = std::make_shared<StringBytesCmpKernel>(NativeKernelId::kCmpBytesOrder, false);

	const char *cmp_names[] = {"eq", "ne", "lt", "le", "gt", "ge", "is_distinct", "is_not_distinct"};
	for (const char *name : cmp_names)
	{
		reg(name, {LogicalTypeId::INTEGER, LogicalTypeId::INTEGER}, LogicalTypeId::BOOLEAN, int32_k, false);
		reg(name, {LogicalTypeId::DATE, LogicalTypeId::DATE}, LogicalTypeId::BOOLEAN, int32_k, false);
		reg(name, {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, int32_k, false);
		reg(name, {LogicalTypeId::BIGINT, LogicalTypeId::BIGINT}, LogicalTypeId::BOOLEAN, int64_k, false);
		reg(name, {LogicalTypeId::TIMESTAMP, LogicalTypeId::TIMESTAMP}, LogicalTypeId::BOOLEAN, int64_k, false);
		reg(name, {LogicalTypeId::TIMESTAMPTZ, LogicalTypeId::TIMESTAMPTZ}, LogicalTypeId::BOOLEAN, int64_k, false);
		reg(name, {LogicalTypeId::TIME, LogicalTypeId::TIME}, LogicalTypeId::BOOLEAN, int64_k, false);
		reg(name, {LogicalTypeId::UINTEGER, LogicalTypeId::UINTEGER}, LogicalTypeId::BOOLEAN, uint32_k, false);
		reg(name, {LogicalTypeId::DECIMAL, LogicalTypeId::DECIMAL}, LogicalTypeId::BOOLEAN, dec_k, false);
		reg(name, {LogicalTypeId::DOUBLE, LogicalTypeId::DOUBLE}, LogicalTypeId::BOOLEAN, f64_k, false);
		reg(name, {LogicalTypeId::UUID, LogicalTypeId::UUID}, LogicalTypeId::BOOLEAN, bytes_ord_k, false);
		reg(name, {LogicalTypeId::VARBINARY, LogicalTypeId::VARBINARY}, LogicalTypeId::BOOLEAN, bytes_ord_k, false);
	}

	reg("eq", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_eq_k, false);
	reg("ne", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_eq_k, false);
	reg("is_distinct", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_eq_k, false);
	reg("is_not_distinct", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_eq_k, false);
	reg("lt", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_ord_k, false);
	reg("le", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_ord_k, false);
	reg("gt", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_ord_k, false);
	reg("ge", {LogicalTypeId::VARCHAR, LogicalTypeId::VARCHAR}, LogicalTypeId::BOOLEAN, str_ord_k, false);

	/* Fixed/var external bytes equality/order kernels for ResolveKernel(id) lookup */
	reg("bytes_eq", {LogicalTypeId::EXTERNAL, LogicalTypeId::EXTERNAL}, LogicalTypeId::BOOLEAN, bytes_eq_k, false);
	reg("bytes_cmp", {LogicalTypeId::EXTERNAL, LogicalTypeId::EXTERNAL}, LogicalTypeId::BOOLEAN, bytes_ord_k, false);
}

}  // namespace yaap::core::kernels
