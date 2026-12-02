#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <utility>

namespace yaap::core::kernels {

namespace {

template <typename CmpOp, typename L, typename R>
inline void
DispatchCmpOutBank(EvalCtx &ctx,
				   EvalBatch &batch,
				   const InputView<L> &l,
				   const InputView<R> &r,
				   const StepOperand &out_op)
{
	if (out_op.bank == BatchVectorBank::INT32)
		BinaryExecuteViews<CmpOp, L, R, int32_t>(ctx, batch, l, r, out_op);
	else
		BinaryExecuteViews<CmpOp, L, R, int64_t>(ctx, batch, l, r, out_op);
}

template <typename L, typename R, bool WrapU32>
inline void
DispatchStandardCmpViews(CmpKind kind,
					   EvalCtx &ctx,
					   EvalBatch &batch,
					   const InputView<L> &l,
					   const InputView<R> &r,
					   const StepOperand &out_op)
{
	if constexpr (WrapU32)
	{
		switch (kind)
		{
			case CmpKind::EQ: DispatchCmpOutBank<U32CmpOp<EqOp>, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::NE: DispatchCmpOutBank<U32CmpOp<NeOp>, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::LT: DispatchCmpOutBank<U32CmpOp<LtOp>, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::LE: DispatchCmpOutBank<U32CmpOp<LeOp>, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::GT: DispatchCmpOutBank<U32CmpOp<GtOp>, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::GE: DispatchCmpOutBank<U32CmpOp<GeOp>, L, R>(ctx, batch, l, r, out_op); break;
			default: break;
		}
	}
	else
	{
		switch (kind)
		{
			case CmpKind::EQ: DispatchCmpOutBank<EqOp, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::NE: DispatchCmpOutBank<NeOp, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::LT: DispatchCmpOutBank<LtOp, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::LE: DispatchCmpOutBank<LeOp, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::GT: DispatchCmpOutBank<GtOp, L, R>(ctx, batch, l, r, out_op); break;
			case CmpKind::GE: DispatchCmpOutBank<GeOp, L, R>(ctx, batch, l, r, out_op); break;
			default: break;
		}
	}
}

template <typename T, typename CmpFn>
inline void
ExecuteCmpScalarFromViews(EvalCtx &ctx,
						  EvalBatch &batch,
						  const InputView<T> &l,
						  const InputView<T> &r,
						  const StepOperand &out_op,
						  CmpKind kind,
						  CmpFn &&cmp_fn)
{
	EvalBatchArena &arena = *batch.arena;
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);

	auto eval_nulls = [&](bool ln, bool rn) -> bool {
		if (kind == CmpKind::IS_DISTINCT)
			return ln != rn;
		if (kind == CmpKind::IS_NOT_DISTINCT)
			return ln == rn;
		return false;
	};

	if (ctx.active_rows_override == nullptr && l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			if (!null_aware)
				EmitBoolConstant(arena, out_op, false, true);
			else
				EmitBoolConstant(arena, out_op, eval_nulls(l.is_const_null, r.is_const_null), false);
			return;
		}
		EmitBoolConstant(arena, out_op, EvalCmpResult(cmp_fn(l.const_val, r.const_val), kind), false);
		return;
	}
	if (!null_aware && ctx.active_rows_override == nullptr && (l.is_const_null || r.is_const_null))
	{
		EmitBoolConstant(arena, out_op, false, true);
		return;
	}

	arena.ClearConstant(out_op.slot);
	if (out_op.bank == BatchVectorBank::INT64)
		arena.ClearWide128(out_op.slot);
	uint8_t *on = arena.EnsureNullsSlot(out_op.slot);
	int32_t *op32 = (out_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(out_op.slot) : nullptr;
	int64_t *op64 = (out_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(out_op.slot) : nullptr;
	auto write_bool = [&](uint16_t row, bool val) {
		if (op32 != nullptr) op32[row] = val ? 1 : 0;
		else op64[row] = val ? 1 : 0;
	};

	const T *lp = l.data;
	const T *rp = r.data;
	const uint8_t *ln_arr = l.nulls;
	const uint8_t *rn_arr = r.nulls;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l.is_const ? l.is_const_null : (l.has_nulls && ln_arr[row] != 0);
		const bool rn = r.is_const ? r.is_const_null : (r.has_nulls && rn_arr[row] != 0);
		if (ln || rn)
		{
			if (!null_aware)
			{
				on[row] = 1;
				return;
			}
			write_bool(row, eval_nulls(ln, rn));
			on[row] = 0;
			return;
		}
		const T lv = l.is_const ? l.const_val : lp[row];
		const T rv = r.is_const ? r.const_val : rp[row];
		write_bool(row, EvalCmpResult(cmp_fn(lv, rv), kind));
		on[row] = 0;
	});
}

template <typename T, typename ReadLhsFn, typename ReadRhsFn, typename CmpFn>
inline void
ExecuteScalarCmpPair(EvalCtx &ctx,
					 EvalBatch &batch,
					 const SerializedExprStep &step,
					 const ExprProgram &program,
					 CmpKind kind,
					 ReadLhsFn &&read_lhs,
					 ReadRhsFn &&read_rhs,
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
		const T l = read_lhs(0);
		const T r = read_rhs(0);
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
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(lhs_op.slot);
	const uint8_t *r_nulls = r_const ? nullptr : arena.TryNullsSlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_nulls, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? lc_null : (l_has && l_nulls[row] != 0);
		const bool rn = r_const ? rc_null : (r_has && r_nulls[row] != 0);
		if (ln || rn)
		{
			if (!null_aware)
			{
				out_nulls[row] = 1;
				return;
			}
			const bool res = eval_nulls(ln, rn);
			if (op32 != nullptr) op32[row] = res ? 1 : 0;
			else op64[row] = res ? 1 : 0;
			out_nulls[row] = 0;
			return;
		}
		const T l = read_lhs(row);
		const T r = read_rhs(row);
		const bool res = EvalCmpResult(cmp_fn(l, r), kind);
		if (op32 != nullptr) op32[row] = res ? 1 : 0;
		else op64[row] = res ? 1 : 0;
		out_nulls[row] = 0;
	});
}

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
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	ExecuteScalarCmpPair<T>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> T { return read_val(lhs_op, row); },
		[&](uint16_t row) -> T { return read_val(rhs_op, row); },
		cmp_fn);
}

template <typename IntT, bool WrapU32>
void
IntCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = static_cast<CmpKind>(step.op_param);
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);

	const bool standard_cmp = (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT);
	if (standard_cmp &&
		lhs_op.bank == rhs_op.bank &&
		(lhs_op.bank == BatchVectorBank::INT32 || lhs_op.bank == BatchVectorBank::INT64))
	{
		if (lhs_op.bank == BatchVectorBank::INT32)
		{
			const InputView<int32_t> l = ExtractInputView<int32_t>(arena, lhs_op, batch.physical_count);
			const InputView<int32_t> r = ExtractInputView<int32_t>(arena, rhs_op, batch.physical_count);
			DispatchStandardCmpViews<int32_t, int32_t, WrapU32>(kind, ctx, batch, l, r, step.out);
		}
		else
		{
			const InputView<int64_t> l = ExtractInputView<int64_t>(arena, lhs_op, batch.physical_count);
			const InputView<int64_t> r = ExtractInputView<int64_t>(arena, rhs_op, batch.physical_count);
			DispatchStandardCmpViews<int64_t, int64_t, WrapU32>(kind, ctx, batch, l, r, step.out);
		}
		return;
	}

	if (!arena.IsConstant(lhs_op.slot)) EnsureMaterializedFlat(arena, lhs_op);
	if (!arena.IsConstant(rhs_op.slot)) EnsureMaterializedFlat(arena, rhs_op);
	ExecuteScalarCmp<IntT>(
		ctx, batch, step, program, kind,
		[&](const StepOperand &op, uint16_t row) -> IntT {
			return static_cast<IntT>(ReadIntFromOperandRow(arena, op, row));
		},
		[](IntT l, IntT r) -> int { return (l > r) - (l < r); });
}

void
DoubleCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = static_cast<CmpKind>(step.op_param);
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;

	const InputView<double> l = ExtractInputView<double>(arena, lhs_op, count);
	const InputView<double> r = ExtractInputView<double>(arena, rhs_op, count);

	if (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT &&
		(batch.IsDenseForArithmetic(ctx) || (l.is_const && r.is_const)))
	{
		const bool l_has_nan = l.is_const
			? (!l.is_const_null && DoubleIsNanBits(l.const_val))
			: BatchHasAnyNan(l.data, count);
		const bool r_has_nan = r.is_const
			? (!r.is_const_null && DoubleIsNanBits(r.const_val))
			: BatchHasAnyNan(r.data, count);
		if (YAAP_LIKELY(!l_has_nan && !r_has_nan))
		{
			DispatchStandardCmpViews<double, double, false>(kind, ctx, batch, l, r, step.out);
			return;
		}
	}

	ExecuteCmpScalarFromViews<double>(ctx, batch, l, r, step.out, kind, CompareDoublePg);
}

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

void
DecimalCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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

	if (!null_aware && !any_wide && batch.IsDenseForArithmetic(ctx) &&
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
			const uint8_t *col_nulls = arena.TryNullsSlot(col_op.slot);
			const bool has_nulls = ColumnHasNulls(col_nulls, count);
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
				PropagateUnaryNullsKnown(out_nulls, col_nulls, has_nulls, count);
				int32_t *__restrict out_p = arena.EnsureInt32Slot(step.out.slot);
				if (col_mult == 1)
				{
					FillBoolInt32Cmp(count, out_p, eff_kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{cp[i], c_scaled};
					});
				}
				else if (!has_nulls)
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
				return;
			}
		}
		else if (!l_const && !r_const)
		{
			const uint8_t *l_nulls = arena.TryNullsSlot(lhs_op.slot);
			const uint8_t *r_nulls = arena.TryNullsSlot(rhs_op.slot);
			const bool l_has = ColumnHasNulls(l_nulls, count);
			const bool r_has = ColumnHasNulls(r_nulls, count);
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
				const bool any_null = l_has || r_has;
				PropagateBinaryNullsKnown(out_nulls, l_nulls, l_has, r_nulls, r_has, count);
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

	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	struct DecSideReader {
		bool is_const = false;
		uint8_t rescale = 0;
		NumericWideInt cval = WideIntFromInt64(0);
		const NumericWideInt *wide = nullptr;
		const int64_t *i64 = nullptr;
		const int32_t *i32 = nullptr;

		inline NumericWideInt Read(uint16_t row) const noexcept
		{
			NumericWideInt v = is_const
				? cval
				: (wide != nullptr ? wide[row]
				   : (i32 != nullptr ? WideIntFromInt64(i32[row])
				      : (i64 != nullptr ? WideIntFromInt64(i64[row]) : WideIntFromInt64(0))));
			return rescale > 0 ? RescaleWideIntUp(v, rescale) : v;
		}
	};
	auto make_side = [&](const StepOperand &op, bool is_c) -> DecSideReader {
		DecSideReader s;
		s.is_const = is_c;
		s.rescale = (op.type.scale < common_scale) ? static_cast<uint8_t>(common_scale - op.type.scale) : 0;
		if (is_c)
		{
			if (!arena.ConstantIsNull(op.slot))
			{
				s.cval = (op.bank == BatchVectorBank::INT32)
					? WideIntFromInt64(arena.ConstantInt32(op.slot))
					: arena.ConstantWide128(op.slot);
			}
		}
		else if (op.bank == BatchVectorBank::INT32)
		{
			s.i32 = arena.TryInt32Slot(op.slot);
		}
		else if (arena.HasWide128(op.slot))
		{
			s.wide = arena.TryWide128Slot(op.slot);
		}
		else
		{
			s.i64 = arena.TryInt64Slot(op.slot);
		}
		return s;
	};
	const DecSideReader lhs_side = make_side(lhs_op, l_const);
	const DecSideReader rhs_side = make_side(rhs_op, r_const);

	ExecuteScalarCmpPair<NumericWideInt>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> NumericWideInt { return lhs_side.Read(row); },
		[&](uint16_t row) -> NumericWideInt { return rhs_side.Read(row); },
		[](NumericWideInt l, NumericWideInt r) -> int {
			return (l > r) ? 1 : (l < r ? -1 : 0);
		});
}

void
StringBytesCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = static_cast<CmpKind>(step.op_param);
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool trim = lhs_op.type.TrimsTrailingSpaces() || rhs_op.type.TrimsTrailingSpaces();
	const bool eq_ne_only =
		(kind == CmpKind::EQ || kind == CmpKind::NE ||
		 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const uint16_t count = batch.physical_count;

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	/* Prefix-accelerated EQ/NE fast path for column-vs-constant strings/bpchar. */
	if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
		ctx.active_rows_override == nullptr &&
		l.is_const != r.is_const &&
		step.out.bank == BatchVectorBank::INT32)
	{
		const InputView<EvalStringRef> &col = l.is_const ? r : l;
		const InputView<EvalStringRef> &cst = l.is_const ? l : r;
		if (cst.is_const_null)
		{
			EmitBoolConstant(arena, step.out, false, true);
			return;
		}
		const EvalStringRef rr = cst.const_val;
		const char *rp = batch.GetStringPtr(rr);
		const uint32_t rlen = trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		arena.ClearConstant(step.out.slot);
		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const EvalStringRef *__restrict refs = col.data;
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

		if (batch.IsDenseFlat(ctx))
		{
			PropagateUnaryNullsKnown(out_nulls, col.nulls, col.has_nulls, count);
			if (!col.has_nulls)
			{
				for (uint16_t i = 0; i < count; ++i)
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
			}
			else
			{
				const uint8_t *cn = col.nulls;
				for (uint16_t i = 0; i < count; ++i)
				{
					if (cn[i] != 0)
						continue;
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			return;
		}
		if (batch.has_selection)
		{
			const uint16_t *__restrict rows = batch.sel_rows;
			const uint16_t n = batch.sel_count;
			if (!col.has_nulls)
			{
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					out_nulls[i] = 0;
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			else
			{
				const uint8_t *cn = col.nulls;
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					const uint8_t is_n = cn[i];
					out_nulls[i] = is_n;
					if (is_n == 0)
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

	ExecuteCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, step.out, kind, cmp_refs);
}

}  // namespace

void
RegisterComparisonKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kCmpProps{true, false, false, ExecutionPlacement::ANY_WORKER};
	reg.RegisterKernel(NativeKernelId::kCmpI32, IntCmpKernelFn<int32_t, false>, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpI64, IntCmpKernelFn<int64_t, false>, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpU32, IntCmpKernelFn<uint32_t, true>, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpDec, DecimalCmpKernelFn, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpF64, DoubleCmpKernelFn, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpStrEqNe, StringBytesCmpKernelFn, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpStrOrder, StringBytesCmpKernelFn, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpBytesEqNe, StringBytesCmpKernelFn, kCmpProps);
	reg.RegisterKernel(NativeKernelId::kCmpBytesOrder, StringBytesCmpKernelFn, kCmpProps);
}

}  // namespace yaap::core::kernels
