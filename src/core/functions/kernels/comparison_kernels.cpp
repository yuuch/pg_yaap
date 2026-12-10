#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/in_const_set.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "types/temporal_compare.hpp"
#include "util/bitmask_util.hpp"
#include "util/simd_dispatch.hpp"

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
	switch (out_op.BankType())
	{
		case PhysicalType::INT8:
			BinaryExecuteViews<CmpOp, L, R, uint8_t>(ctx, batch, l, r, out_op);
			break;
		case PhysicalType::INT32:
			BinaryExecuteViews<CmpOp, L, R, int32_t>(ctx, batch, l, r, out_op);
			break;
		case PhysicalType::INT64:
			BinaryExecuteViews<CmpOp, L, R, int64_t>(ctx, batch, l, r, out_op);
			break;
		default:
			BinaryExecuteViews<CmpOp, L, R, uint8_t>(ctx, batch, l, r, out_op);
			break;
	}
}

template <typename L, typename R>
inline void
DispatchStandardCmpViews(CmpKind kind,
					   EvalCtx &ctx,
					   EvalBatch &batch,
					   const InputView<L> &l,
					   const InputView<R> &r,
					   const StepOperand &out_op)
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

struct BoolSlotWriter {
	uint8_t *u8 = nullptr;
	int32_t *i32 = nullptr;
	int64_t *i64 = nullptr;

	void Init(EvalBatchArena &arena, const StepOperand &out)
	{
		arena.ClearConstant(out.slot);
		switch (out.BankType())
		{
			case PhysicalType::INT8:  u8 = arena.EnsureUInt8Slot(out.slot); break;
			case PhysicalType::INT32: i32 = arena.EnsureInt32Slot(out.slot); break;
			case PhysicalType::INT64: i64 = arena.EnsureInt64Slot(out.slot); break;
			default:                  u8 = arena.EnsureUInt8Slot(out.slot); break;
		}
	}

	inline void Write(uint16_t row, bool val) noexcept
	{
		const uint8_t b = val ? 1u : 0u;
		if (u8 != nullptr) u8[row] = b;
		else if (i32 != nullptr) i32[row] = static_cast<int32_t>(b);
		else if (i64 != nullptr) i64[row] = static_cast<int64_t>(b);
	}
};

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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l.is_const && r.is_const)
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
	if (!null_aware && ctx.active_rows_override == nullptr && !ctx.partial_selection && (l.is_const_null || r.is_const_null))
	{
		EmitBoolConstant(arena, out_op, false, true);
		return;
	}

	BoolSlotWriter writer;
	writer.Init(arena, out_op);
	EvalValidityMask *ov = arena.EnsureValiditySlot(out_op.slot);

	const T *lp = l.data;
	const T *rp = r.data;
	const EvalValidityMask *lv = l.validity;
	const EvalValidityMask *rv = r.validity;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l.is_const ? l.is_const_null : (l.has_nulls && lv->row_is_null(row));
		const bool rn = r.is_const ? r.is_const_null : (r.has_nulls && rv->row_is_null(row));
		if (ln || rn)
		{
			if (!null_aware)
			{
				ov->set_null(row);
				return;
			}
			writer.Write(row, eval_nulls(ln, rn));
			ov->set_valid(row);
			return;
		}
		const T lval = l.is_const ? l.const_val : lp[row];
		const T rval = r.is_const ? r.const_val : rp[row];
		writer.Write(row, EvalCmpResult(cmp_fn(lval, rval), kind));
		ov->set_valid(row);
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

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l_const && r_const)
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
	if (!null_aware && ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		EmitBoolConstant(arena, step.out, false, true);
		return;
	}

	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	BoolSlotWriter writer;
	writer.Init(arena, step.out);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? lc_null : (l_has && l_v->row_is_null(row));
		const bool rn = r_const ? rc_null : (r_has && r_v->row_is_null(row));
		if (ln || rn)
		{
			if (!null_aware)
			{
				out_v->set_null(row);
				return;
			}
			writer.Write(row, eval_nulls(ln, rn));
			out_v->set_valid(row);
			return;
		}
		const T l = read_lhs(row);
		const T r = read_rhs(row);
		writer.Write(row, EvalCmpResult(cmp_fn(l, r), kind));
		out_v->set_valid(row);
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

template <typename IntT, PhysicalType ExpectedBank>
void
IntCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);

	const bool standard_cmp = (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT);
	if (standard_cmp &&
		lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank)
	{
		const InputView<IntT> l = ExtractInputView<IntT>(arena, lhs_op, batch.physical_count);
		const InputView<IntT> r = ExtractInputView<IntT>(arena, rhs_op, batch.physical_count);
		DispatchStandardCmpViews<IntT, IntT>(kind, ctx, batch, l, r, step.out);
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

template <typename FloatT, bool (*IsNanFn)(FloatT), int (*CmpPgFn)(FloatT, FloatT)>
void
FloatCmpKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;

	const InputView<FloatT> l = ExtractInputView<FloatT>(arena, lhs_op, count);
	const InputView<FloatT> r = ExtractInputView<FloatT>(arena, rhs_op, count);

	if (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT &&
		(batch.IsDenseForArithmetic(ctx) || (l.is_const && r.is_const)))
	{
		const bool l_has_nan = l.is_const
			? (!l.is_const_null && IsNanFn(l.const_val))
			: BatchHasAnyNan(l.data, count);
		const bool r_has_nan = r.is_const
			? (!r.is_const_null && IsNanFn(r.const_val))
			: BatchHasAnyNan(r.data, count);
		if (YAAP_LIKELY(!l_has_nan && !r_has_nan))
		{
			DispatchStandardCmpViews<FloatT, FloatT>(kind, ctx, batch, l, r, step.out);
			return;
		}
	}

	ExecuteCmpScalarFromViews<FloatT>(ctx, batch, l, r, step.out, kind, CmpPgFn);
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

template <typename BoolOutT, typename CmpOp>
inline void
FillBoolCmp(uint16_t count, BoolOutT *__restrict out_p, CmpKind kind, CmpOp &&val_pair)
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
					 const EvalValidityMask *__restrict validity,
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
	if (!ColumnHasNulls(validity, count))
	{
		fold = MaxSignMagnitudeFold(vals, count);
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			if (validity->row_is_valid(i))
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
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const int l_scale = lhs_op.type.scale;
	const int r_scale = rhs_op.type.scale;
	const int common_scale = std::max(l_scale, r_scale);
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();

	if (!null_aware && batch.IsDenseForArithmetic(ctx) &&
		l_bank == PhysicalType::INT64 &&
		r_bank == PhysicalType::INT64 &&
		step.out.BankType() == PhysicalType::INT8 &&
		!arena.HasDictionary(lhs_op.slot) &&
		!arena.HasDictionary(rhs_op.slot))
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
			const EvalValidityMask *col_v = arena.TryValiditySlot(col_op.slot);
			const bool has_nulls = ColumnHasNulls(col_v, count);
			const int64_t *__restrict cp = arena.EnsureInt64Slot(col_op.slot);
			const int64_t c_orig = arena.ConstantInt64(cst_op.slot);
			int64_t c_scaled = c_orig;
			int64_t col_mult = 1;
			bool fast_ok = false;

			/* -Infinity / Infinity / NaN order the same at every scale: a special
			 * constant is compared as it is (its code must not be rescaled).  The
			 * column is only rescaled when every one of its values survives that,
			 * so a special code in it never is. */
			const bool cst_special = (cst_op.type.id == LogicalTypeId::DECIMAL &&
									  IsDecimalSpecial(c_orig));
			if (col_scale == cst_scale || cst_special)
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
					 CheckSafeScaledInt64(cp, col_v, count, cst_scale - col_scale, col_mult))
			{
				fast_ok = true;
			}

			if (fast_ok)
			{
				arena.ClearConstant(step.out.slot);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				PropagateUnaryNullsKnown(out_v, col_v, has_nulls, count);
				uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
				if (col_mult == 1)
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{cp[i], c_scaled};
					});
				}
				else if (!has_nulls)
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled};
					});
				}
				else
				{
					FillBoolCmp(count, out_p, eff_kind, [&](uint16_t i) {
						const int64_t v = out_v->row_is_valid(i) ? (cp[i] * col_mult) : 0;
						return std::pair<int64_t, int64_t>{v, c_scaled};
					});
				}
				return;
			}
		}
		else if (!l_const && !r_const)
		{
			const EvalValidityMask *l_v = arena.TryValiditySlot(lhs_op.slot);
			const EvalValidityMask *r_v = arena.TryValiditySlot(rhs_op.slot);
			const bool l_has = ColumnHasNulls(l_v, count);
			const bool r_has = ColumnHasNulls(r_v, count);
			const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
			const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
			int64_t l_mult = 1;
			int64_t r_mult = 1;
			const bool fast_ok =
				(l_scale == r_scale) ||
				(l_scale < r_scale && CheckSafeScaledInt64(lp, l_v, count, r_scale - l_scale, l_mult)) ||
				(r_scale < l_scale && CheckSafeScaledInt64(rp, r_v, count, l_scale - r_scale, r_mult));
			if (fast_ok)
			{
				arena.ClearConstant(step.out.slot);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				const bool any_null = l_has || r_has;
				PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
				uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
				if (l_mult == 1 && r_mult == 1)
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{lp[i], rp[i]};
					});
				}
				else if (!any_null)
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
					});
				}
				else
				{
					FillBoolCmp(count, out_p, kind, [&](uint16_t i) {
						if (out_v->row_is_null(i))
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
		const int16_t *i16 = nullptr;
		const uint8_t *u8 = nullptr;
		const uint32_t *u32 = nullptr;
		/* A DECIMAL of the 64-bit bank: -Infinity / Infinity / NaN are coded
		 * there too and become the 128-bit-bank codes when read. */
		bool dec64 = false;

		inline NumericWideInt Read(uint16_t row) const noexcept
		{
			NumericWideInt v = WideIntFromInt64(0);
			if (is_const)            v = cval;
			else if (wide != nullptr) v = wide[row];
			else if (i64 != nullptr)  v = dec64 ? DecimalWiden(i64[row]) : WideIntFromInt64(i64[row]);
			else if (i32 != nullptr)  v = WideIntFromInt64(i32[row]);
			else if (i16 != nullptr)  v = WideIntFromInt64(i16[row]);
			else if (u8 != nullptr)   v = WideIntFromInt64(u8[row]);
			else if (u32 != nullptr)  v = WideIntFromInt64(u32[row]);
			/* -Infinity / Infinity / NaN order the same at every scale, and
			 * rescaling their codes would overflow: compare them as they are. */
			return (rescale > 0 && !IsDecimalSpecial(v)) ? RescaleWideIntUp(v, rescale) : v;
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
				s.cval = ReadDecimalOperandConst(arena, op);
			}
			return s;
		}
		switch (op.BankType())
		{
			case PhysicalType::INT128: s.wide = arena.TryInt128Slot(op.slot); break;
			case PhysicalType::INT64:  s.i64 = arena.TryInt64Slot(op.slot); break;
			case PhysicalType::INT32:  s.i32 = arena.TryInt32Slot(op.slot); break;
			case PhysicalType::INT16:  s.i16 = arena.TryInt16Slot(op.slot); break;
			case PhysicalType::INT8:   s.u8 = arena.TryUInt8Slot(op.slot); break;
			case PhysicalType::UINT32: s.u32 = arena.TryUInt32Slot(op.slot); break;
			default: break;
		}
		s.dec64 = (op.type.id == LogicalTypeId::DECIMAL && op.BankType() == PhysicalType::INT64);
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
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_trim = lhs_op.type.TrimsTrailingSpaces();
	const bool r_trim = rhs_op.type.TrimsTrailingSpaces();
	const bool eq_ne_only =
		(kind == CmpKind::EQ || kind == CmpKind::NE ||
		 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const uint16_t count = batch.physical_count;

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	/* Prefix-accelerated EQ/NE fast path for column-vs-constant strings/bpchar. */
	if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
		l.is_const != r.is_const &&
		step.out.BankType() == PhysicalType::INT8)
	{
		const InputView<EvalStringRef> &col = l.is_const ? r : l;
		const InputView<EvalStringRef> &cst = l.is_const ? l : r;
		if (cst.is_const_null)
		{
			if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			{
				EmitBoolConstant(arena, step.out, false, true);
				return;
			}
			arena.ClearConstant(step.out.slot);
			EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_v->set_null(row); });
			return;
		}
		const EvalStringRef rr = cst.const_val;
		const char *rp = batch.GetStringPtr(rr);
		const bool col_trim = l.is_const ? r_trim : l_trim;
		const bool cst_trim = l.is_const ? l_trim : r_trim;
		const uint32_t rlen = cst_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		const bool cst_ends_space = (rlen > 0 && rp != nullptr && rp[rlen - 1] == ' ');
		arena.ClearConstant(step.out.slot);
		EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
		const EvalStringRef *__restrict refs = col.data;
		uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
		const uint8_t t_val = (kind == CmpKind::EQ) ? 1u : 0u;
		const uint8_t f_val = static_cast<uint8_t>(1u - t_val);

		uint32_t prefix_mask = 0;
		if (rlen > 0)
			std::memset(&prefix_mask, 0xff, std::min<uint32_t>(rlen, EvalStringRef::kPrefixLength));
		const uint32_t r_masked_prefix = rr.prefix_u32_le() & prefix_mask;
		const EvalStringRef inline_target = (!col_trim && rlen <= EvalStringRef::kInlineLength)
			? EvalStringRef::MakeInline(rp, rlen)
			: EvalStringRef{};
		const uint64_t target_w0 = inline_target.word0();
		const uint64_t target_w1 = inline_target.word1();

		auto check_eq = [&](const EvalStringRef &lr) noexcept -> bool {
			if (!col_trim)
			{
				if (rlen <= EvalStringRef::kInlineLength)
					return lr.word0() == target_w0 && lr.word1() == target_w1;
				if (lr.len != rlen || lr.prefix_u32_le() != r_masked_prefix)
					return false;
				const char *lp = lr.tail.ptr;
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			if (cst_ends_space)
				return false;
			if (lr.len < rlen)
				return false;
			if (rlen == 0)
			{
				if (lr.len == 0)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return TrimTrailingSpacesLen(lp ? lp : "", lr.len) == 0;
			}
			if (((lr.prefix_u32_le() ^ r_masked_prefix) & prefix_mask) != 0)
				return false;
			if (lr.len == rlen)
			{
				if (rlen <= EvalStringRef::kPrefixLength)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			const char *lp = batch.GetStringPtr(lr);
			if (lp == nullptr)
				return false;
			if (rlen > EvalStringRef::kPrefixLength &&
				std::memcmp(lp + EvalStringRef::kPrefixLength,
							rp + EvalStringRef::kPrefixLength,
							rlen - EvalStringRef::kPrefixLength) != 0)
				return false;
			return TrimTrailingSpacesLen(lp + rlen, lr.len - rlen) == 0;
		};

		if (batch.IsDenseFlat(ctx))
		{
			PropagateUnaryNullsKnown(out_v, col.validity, col.has_nulls, count);
			if (!col.has_nulls)
			{
				for (uint16_t i = 0; i < count; ++i)
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
			}
			else
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (out_v->row_is_null(i))
						continue;
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			return;
		}
		if (ctx.active_rows_override != nullptr || ctx.partial_selection)
		{
			if (!col.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t i) {
					out_v->set_valid(i);
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				});
			}
			else
			{
				const EvalValidityMask *cv = col.validity;
				batch.ForEachActiveRow(ctx, [&](uint16_t i) {
					const bool is_n = cv->row_is_null(i);
					out_v->set_row_null(i, is_n);
					if (!is_n)
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				});
			}
			return;
		}
		if (batch.has_selection)
		{
			const uint16_t *__restrict rows = batch.sel_rows;
			const uint16_t n = batch.sel_count;
			if (!col.has_nulls)
			{
				out_v->set_all_valid();
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			else
			{
				const EvalValidityMask *cv = col.validity;
				for (uint16_t k = 0; k < n; ++k)
				{
					const uint16_t i = rows[k];
					const bool is_n = cv->row_is_null(i);
					out_v->set_row_null(i, is_n);
					if (!is_n)
						out_p[i] = check_eq(refs[i]) ? t_val : f_val;
				}
			}
			return;
		}
	}

	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		const uint32_t llen = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
		const uint32_t rlen = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		if (eq_ne_only)
		{
			if (llen != rlen)
				return 1;
			if (llen == 0)
				return 0;
			if (((!l_trim && !r_trim) || llen >= EvalStringRef::kPrefixLength) && lr.prefix_u32_le() != rr.prefix_u32_le())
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

template <typename CmpOp>
struct SwapCmpOpTrait {
	using Swapped = CmpOp;
};
template <> struct SwapCmpOpTrait<LtOp> { using Swapped = GtOp; };
template <> struct SwapCmpOpTrait<LeOp> { using Swapped = GeOp; };
template <> struct SwapCmpOpTrait<GtOp> { using Swapped = LtOp; };
template <> struct SwapCmpOpTrait<GeOp> { using Swapped = LeOp; };

template <typename CmpOp, typename T>
inline uint16_t
SelectDenseBitmaskChunk(const InputView<T> &l,
						const InputView<T> &r,
						uint16_t n,
						uint16_t *__restrict out_sel) noexcept
{
	const T *__restrict lp = l.data;
	const T *__restrict rp = r.data;
	const EvalValidityMask *__restrict lv = l.validity;
	const EvalValidityMask *__restrict rv = r.validity;
	const bool l_const = l.is_const;
	const bool r_const = r.is_const;
	const bool l_has_nulls = l.has_nulls;
	const bool r_has_nulls = r.has_nulls;
	const T lc = l.const_val;
	const T rc = r.const_val;
	uint16_t out_n = 0;

	for (uint16_t base = 0, w = 0; base < n; base += 64u, ++w)
	{
		const uint16_t lim = std::min<uint16_t>(64u, static_cast<uint16_t>(n - base));
		uint64_t mask = 0;
		if (!l_const && r_const)
			mask = CompareConstToMask64<CmpOp, T>(lp + base, rc, lim);
		else if (l_const && !r_const)
			mask = CompareConstToMask64<typename SwapCmpOpTrait<CmpOp>::Swapped, T>(rp + base, lc, lim);
		else
			mask = CompareVarToMask64<CmpOp, T>(lp + base, rp + base, lim);

		if (l_has_nulls)
			mask &= lv->words[w];
		if (r_has_nulls)
			mask &= rv->words[w];
		bitmask_util::ExtractMask64ToSel(mask, base, lim, out_sel, out_n);
	}
	return out_n;
}

template <typename T>
inline uint16_t
SelectDenseBitmaskDispatch(CmpKind kind,
						   const InputView<T> &l,
						   const InputView<T> &r,
						   uint16_t n,
						   uint16_t *__restrict out_sel) noexcept
{
	switch (kind)
	{
		case CmpKind::EQ: return SelectDenseBitmaskChunk<EqOp, T>(l, r, n, out_sel);
		case CmpKind::NE: return SelectDenseBitmaskChunk<NeOp, T>(l, r, n, out_sel);
		case CmpKind::LT: return SelectDenseBitmaskChunk<LtOp, T>(l, r, n, out_sel);
		case CmpKind::LE: return SelectDenseBitmaskChunk<LeOp, T>(l, r, n, out_sel);
		case CmpKind::GT: return SelectDenseBitmaskChunk<GtOp, T>(l, r, n, out_sel);
		case CmpKind::GE: return SelectDenseBitmaskChunk<GeOp, T>(l, r, n, out_sel);
		default:          return 0;
	}
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskI32Hot(CmpKind kind,
						 const InputView<int32_t> &l,
						 const InputView<int32_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<int32_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskU32Hot(CmpKind kind,
						 const InputView<uint32_t> &l,
						 const InputView<uint32_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<uint32_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskI64Hot(CmpKind kind,
						 const InputView<int64_t> &l,
						 const InputView<int64_t> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<int64_t>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskF64Hot(CmpKind kind,
						 const InputView<double> &l,
						 const InputView<double> &r,
						 uint16_t n,
						 uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<double>(kind, l, r, n, out_sel);
}

YAAP_SIMD_HOT_FN uint16_t
SelectDenseBitmaskU8Hot(CmpKind kind,
						const InputView<uint8_t> &l,
						const InputView<uint8_t> &r,
						uint16_t n,
						uint16_t *__restrict out_sel) noexcept
{
	return SelectDenseBitmaskDispatch<uint8_t>(kind, l, r, n, out_sel);
}

template <typename CmpOp, typename T>
inline uint16_t
SelectCmpOpViews(EvalCtx &ctx,
				 EvalBatch &batch,
				 const InputView<T> &l,
				 const InputView<T> &r,
				 uint16_t *out_sel)
{
	if (l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
			return 0;
		return CmpOp::Apply(l.const_val, r.const_val) != 0
			? CopyActiveRowsForSelect(ctx, batch, out_sel)
			: 0;
	}
	if (l.is_const_null || r.is_const_null)
		return 0;

	const T *__restrict lp = l.data;
	const T *__restrict rp = r.data;
	const EvalValidityMask *__restrict lv = l.validity;
	const EvalValidityMask *__restrict rv = r.validity;
	uint16_t out_n = 0;

	if (batch.IsDenseFlat(ctx))
		return SelectDenseBitmaskChunk<CmpOp, T>(l, r, batch.physical_count, out_sel);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l.is_const ? false : (l.has_nulls && lv->row_is_null(row));
		const bool rn = r.is_const ? false : (r.has_nulls && rv->row_is_null(row));
		if (ln || rn)
			return;
		const T lval = l.is_const ? l.const_val : lp[row];
		const T rval = r.is_const ? r.const_val : rp[row];
		if (CmpOp::Apply(lval, rval))
			out_sel[out_n++] = row;
	});
	return out_n;
}

template <typename T>
inline uint16_t
SelectStandardCmpViews(CmpKind kind,
					   EvalCtx &ctx,
					   EvalBatch &batch,
					   const InputView<T> &l,
					   const InputView<T> &r,
					   uint16_t *out_sel)
{
	if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int32_t> ||
				  std::is_same_v<T, uint32_t> || std::is_same_v<T, int64_t> ||
				  std::is_same_v<T, double>)
	{
		if (batch.IsDenseFlat(ctx) &&
			!(l.is_const && r.is_const) &&
			!l.is_const_null &&
			!r.is_const_null)
		{
			if constexpr (std::is_same_v<T, uint8_t>)
				return SelectDenseBitmaskU8Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, int32_t>)
				return SelectDenseBitmaskI32Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, uint32_t>)
				return SelectDenseBitmaskU32Hot(kind, l, r, batch.physical_count, out_sel);
			else if constexpr (std::is_same_v<T, int64_t>)
				return SelectDenseBitmaskI64Hot(kind, l, r, batch.physical_count, out_sel);
			else
				return SelectDenseBitmaskF64Hot(kind, l, r, batch.physical_count, out_sel);
		}
	}
	switch (kind)
	{
		case CmpKind::EQ: return SelectCmpOpViews<EqOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::NE: return SelectCmpOpViews<NeOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::LT: return SelectCmpOpViews<LtOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::LE: return SelectCmpOpViews<LeOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::GT: return SelectCmpOpViews<GtOp, T>(ctx, batch, l, r, out_sel);
		case CmpKind::GE: return SelectCmpOpViews<GeOp, T>(ctx, batch, l, r, out_sel);
		default:          return 0;
	}
}

template <typename T, typename CmpFn>
inline uint16_t
SelectCmpScalarFromViews(EvalCtx &ctx,
						 EvalBatch &batch,
						 const InputView<T> &l,
						 const InputView<T> &r,
						 CmpKind kind,
						 CmpFn &&cmp_fn,
						 uint16_t *out_sel)
{
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	auto eval_nulls = [&](bool ln, bool rn) -> bool {
		if (kind == CmpKind::IS_DISTINCT)
			return ln != rn;
		if (kind == CmpKind::IS_NOT_DISTINCT)
			return ln == rn;
		return false;
	};

	if (l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			if (!null_aware)
				return 0;
			return eval_nulls(l.is_const_null, r.is_const_null)
				? CopyActiveRowsForSelect(ctx, batch, out_sel)
				: 0;
		}
		return EvalCmpResult(cmp_fn(l.const_val, r.const_val), kind)
			? CopyActiveRowsForSelect(ctx, batch, out_sel)
			: 0;
	}
	if (!null_aware && (l.is_const_null || r.is_const_null))
		return 0;

	const T *lp = l.data;
	const T *rp = r.data;
	const EvalValidityMask *lv = l.validity;
	const EvalValidityMask *rv = r.validity;
	uint16_t out_n = 0;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l.is_const ? l.is_const_null : (l.has_nulls && lv->row_is_null(row));
		const bool rn = r.is_const ? r.is_const_null : (r.has_nulls && rv->row_is_null(row));
		if (ln || rn)
		{
			if (null_aware && eval_nulls(ln, rn))
				out_sel[out_n++] = row;
			return;
		}
		const T lval = l.is_const ? l.const_val : lp[row];
		const T rval = r.is_const ? r.const_val : rp[row];
		if (EvalCmpResult(cmp_fn(lval, rval), kind))
			out_sel[out_n++] = row;
	});
	return out_n;
}

template <typename T, typename ReadLhsFn, typename ReadRhsFn, typename CmpFn>
inline uint16_t
SelectScalarCmpPair(EvalCtx &ctx,
					EvalBatch &batch,
					const SerializedExprStep &step,
					const ExprProgram &program,
					CmpKind kind,
					ReadLhsFn &&read_lhs,
					ReadRhsFn &&read_rhs,
					CmpFn &&cmp_fn,
					uint16_t *out_sel)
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

	if (l_const && r_const)
	{
		const bool ln = arena.ConstantIsNull(lhs_op.slot);
		const bool rn = arena.ConstantIsNull(rhs_op.slot);
		if (ln || rn)
		{
			if (!null_aware)
				return 0;
			return eval_nulls(ln, rn) ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;
		}
		return EvalCmpResult(cmp_fn(read_lhs(0), read_rhs(0)), kind)
			? CopyActiveRowsForSelect(ctx, batch, out_sel)
			: 0;
	}
	if (!null_aware &&
		((l_const && arena.ConstantIsNull(lhs_op.slot)) ||
		 (r_const && arena.ConstantIsNull(rhs_op.slot))))
	{
		return 0;
	}

	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);
	uint16_t out_n = 0;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? lc_null : (l_has && l_v->row_is_null(row));
		const bool rn = r_const ? rc_null : (r_has && r_v->row_is_null(row));
		if (ln || rn)
		{
			if (null_aware && eval_nulls(ln, rn))
				out_sel[out_n++] = row;
			return;
		}
		if (EvalCmpResult(cmp_fn(read_lhs(row), read_rhs(row)), kind))
			out_sel[out_n++] = row;
	});
	return out_n;
}

template <typename IntT, PhysicalType ExpectedBank>
uint16_t
IntCmpSelectFn(EvalCtx &ctx,
			   EvalBatch &batch,
			   const SerializedExprStep &step,
			   const ExprProgram &program,
			   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);

	const bool standard_cmp = (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT);
	if (standard_cmp &&
		lhs_op.BankType() == ExpectedBank &&
		rhs_op.BankType() == ExpectedBank)
	{
		const InputView<IntT> l = ExtractInputView<IntT>(arena, lhs_op, batch.physical_count);
		const InputView<IntT> r = ExtractInputView<IntT>(arena, rhs_op, batch.physical_count);
		return SelectStandardCmpViews<IntT>(kind, ctx, batch, l, r, out_sel);
	}

	if (!arena.IsConstant(lhs_op.slot)) EnsureMaterializedFlat(arena, lhs_op);
	if (!arena.IsConstant(rhs_op.slot)) EnsureMaterializedFlat(arena, rhs_op);
	return SelectScalarCmpPair<IntT>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> IntT { return static_cast<IntT>(ReadIntFromOperandRow(arena, lhs_op, row)); },
		[&](uint16_t row) -> IntT { return static_cast<IntT>(ReadIntFromOperandRow(arena, rhs_op, row)); },
		[](IntT l, IntT r) -> int { return (l > r) - (l < r); },
		out_sel);
}

template <typename FloatT, bool (*IsNanFn)(FloatT), int (*CmpPgFn)(FloatT, FloatT)>
uint16_t
FloatCmpSelectFn(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program,
				 uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;

	const InputView<FloatT> l = ExtractInputView<FloatT>(arena, lhs_op, count);
	const InputView<FloatT> r = ExtractInputView<FloatT>(arena, rhs_op, count);

	if (kind != CmpKind::IS_DISTINCT && kind != CmpKind::IS_NOT_DISTINCT &&
		(batch.IsDenseForArithmetic(ctx) || (l.is_const && r.is_const)))
	{
		const bool l_has_nan = l.is_const
			? (!l.is_const_null && IsNanFn(l.const_val))
			: BatchHasAnyNan(l.data, count);
		const bool r_has_nan = r.is_const
			? (!r.is_const_null && IsNanFn(r.const_val))
			: BatchHasAnyNan(r.data, count);
		if (YAAP_LIKELY(!l_has_nan && !r_has_nan))
			return SelectStandardCmpViews<FloatT>(kind, ctx, batch, l, r, out_sel);
	}

	return SelectCmpScalarFromViews<FloatT>(ctx, batch, l, r, kind, CmpPgFn, out_sel);
}

template <typename PairFn>
inline uint16_t
SelectDenseBoolCmp(uint16_t count,
				   uint16_t *__restrict out_sel,
				   CmpKind kind,
				   PairFn &&val_pair)
{
	uint16_t out_n = 0;
	switch (kind)
	{
		case CmpKind::EQ: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l == r) ? 1 : 0; } break;
		case CmpKind::NE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l != r) ? 1 : 0; } break;
		case CmpKind::LT: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l < r) ? 1 : 0; } break;
		case CmpKind::LE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l <= r) ? 1 : 0; } break;
		case CmpKind::GT: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l > r) ? 1 : 0; } break;
		case CmpKind::GE: for (uint16_t i = 0; i < count; ++i) { auto [l, r] = val_pair(i); out_sel[out_n] = i; out_n += (l >= r) ? 1 : 0; } break;
		default: break;
	}
	return out_n;
}

template <typename PairFn>
inline uint16_t
SelectActiveRowsBoolCmp(EvalCtx &ctx,
						EvalBatch &batch,
						const EvalValidityMask *l_v,
						bool l_has,
						const EvalValidityMask *r_v,
						bool r_has,
						CmpKind kind,
						PairFn &&val_pair,
						uint16_t *__restrict out_sel)
{
	uint16_t out_n = 0;
	auto run = [&](auto op_tag) {
		using Op = decltype(op_tag);
		if (!l_has && !r_has)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t i) {
				auto [l, r] = val_pair(i);
				if (Op::Apply(l, r))
					out_sel[out_n++] = i;
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t i) {
				if ((l_has && l_v->row_is_null(i)) || (r_has && r_v->row_is_null(i)))
					return;
				auto [l, r] = val_pair(i);
				if (Op::Apply(l, r))
					out_sel[out_n++] = i;
			});
		}
	};
	switch (kind)
	{
		case CmpKind::EQ: run(EqOp{}); break;
		case CmpKind::NE: run(NeOp{}); break;
		case CmpKind::LT: run(LtOp{}); break;
		case CmpKind::LE: run(LeOp{}); break;
		case CmpKind::GT: run(GtOp{}); break;
		case CmpKind::GE: run(GeOp{}); break;
		default: break;
	}
	return out_n;
}

uint16_t
DecimalCmpSelectFn(EvalCtx &ctx,
				   EvalBatch &batch,
				   const SerializedExprStep &step,
				   const ExprProgram &program,
				   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const int l_scale = lhs_op.type.scale;
	const int r_scale = rhs_op.type.scale;
	const int common_scale = std::max(l_scale, r_scale);
	const bool null_aware = (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();

	if (!null_aware &&
		l_bank == PhysicalType::INT64 &&
		r_bank == PhysicalType::INT64 &&
		!arena.HasDictionary(lhs_op.slot) &&
		!arena.HasDictionary(rhs_op.slot))
	{
		const uint16_t count = batch.physical_count;
		const bool dense_flat = batch.IsDenseFlat(ctx);
		if (l_const != r_const)
		{
			const StepOperand &col_op = l_const ? rhs_op : lhs_op;
			const StepOperand &cst_op = l_const ? lhs_op : rhs_op;
			const int col_scale = l_const ? r_scale : l_scale;
			const int cst_scale = l_const ? l_scale : r_scale;
			const CmpKind eff_kind = l_const ? FlipCmpKind(kind) : kind;

			if (arena.ConstantIsNull(cst_op.slot))
				return 0;
			const EvalValidityMask *col_v = arena.TryValiditySlot(col_op.slot);
			const bool has_nulls = ColumnHasNulls(col_v, count);
			const int64_t *__restrict cp = arena.EnsureInt64Slot(col_op.slot);
			const int64_t c_orig = arena.ConstantInt64(cst_op.slot);
			int64_t c_scaled = c_orig;
			int64_t col_mult = 1;
			bool fast_ok = false;

			/* -Infinity / Infinity / NaN order the same at every scale: a special
			 * constant is compared as it is (its code must not be rescaled).  The
			 * column is only rescaled when every one of its values survives that,
			 * so a special code in it never is. */
			const bool cst_special = (cst_op.type.id == LogicalTypeId::DECIMAL &&
									  IsDecimalSpecial(c_orig));
			if (col_scale == cst_scale || cst_special)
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
					 CheckSafeScaledInt64(cp, col_v, count, cst_scale - col_scale, col_mult))
			{
				fast_ok = true;
			}

			if (fast_ok)
			{
				if (dense_flat)
				{
					if (!has_nulls)
					{
						if (col_mult == 1)
						{
							return SelectDenseBoolCmp(count, out_sel, eff_kind, [&](uint16_t i) {
								return std::pair<int64_t, int64_t>{cp[i], c_scaled};
							});
						}
						return SelectDenseBoolCmp(count, out_sel, eff_kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled};
						});
					}
					uint16_t out_n = 0;
					for (uint16_t i = 0; i < count; ++i)
					{
						if (col_v->row_is_null(i))
							continue;
						const int64_t lv = cp[i] * col_mult;
						const int cmp = (lv > c_scaled) - (lv < c_scaled);
						if (EvalCmpResult(cmp, eff_kind))
							out_sel[out_n++] = i;
					}
					return out_n;
				}
				if (col_mult == 1)
				{
					return SelectActiveRowsBoolCmp(ctx, batch, col_v, has_nulls, nullptr, false,
						eff_kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{cp[i], c_scaled}; }, out_sel);
				}
				return SelectActiveRowsBoolCmp(ctx, batch, col_v, has_nulls, nullptr, false,
					eff_kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{cp[i] * col_mult, c_scaled}; }, out_sel);
			}
		}
		else if (!l_const && !r_const)
		{
			const EvalValidityMask *l_v = arena.TryValiditySlot(lhs_op.slot);
			const EvalValidityMask *r_v = arena.TryValiditySlot(rhs_op.slot);
			const bool l_has = ColumnHasNulls(l_v, count);
			const bool r_has = ColumnHasNulls(r_v, count);
			const int64_t *__restrict lp = arena.EnsureInt64Slot(lhs_op.slot);
			const int64_t *__restrict rp = arena.EnsureInt64Slot(rhs_op.slot);
			int64_t l_mult = 1;
			int64_t r_mult = 1;
			const bool fast_ok =
				(l_scale == r_scale) ||
				(l_scale < r_scale && CheckSafeScaledInt64(lp, l_v, count, r_scale - l_scale, l_mult)) ||
				(r_scale < l_scale && CheckSafeScaledInt64(rp, r_v, count, l_scale - r_scale, r_mult));
			if (fast_ok)
			{
				if (dense_flat)
				{
					if (!l_has && !r_has)
					{
						if (l_mult == 1 && r_mult == 1)
						{
							return SelectDenseBoolCmp(count, out_sel, kind, [&](uint16_t i) {
								return std::pair<int64_t, int64_t>{lp[i], rp[i]};
							});
						}
						return SelectDenseBoolCmp(count, out_sel, kind, [&](uint16_t i) {
							return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult};
						});
					}
					uint16_t out_n = 0;
					for (uint16_t i = 0; i < count; ++i)
					{
						if ((l_has && l_v->row_is_null(i)) || (r_has && r_v->row_is_null(i)))
							continue;
						const int64_t lv = lp[i] * l_mult;
						const int64_t rv = rp[i] * r_mult;
						const int cmp = (lv > rv) - (lv < rv);
						if (EvalCmpResult(cmp, kind))
							out_sel[out_n++] = i;
					}
					return out_n;
				}
				if (l_mult == 1 && r_mult == 1)
				{
					return SelectActiveRowsBoolCmp(ctx, batch, l_v, l_has, r_v, r_has,
						kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{lp[i], rp[i]}; }, out_sel);
				}
				return SelectActiveRowsBoolCmp(ctx, batch, l_v, l_has, r_v, r_has,
					kind, [&](uint16_t i) { return std::pair<int64_t, int64_t>{lp[i] * l_mult, rp[i] * r_mult}; }, out_sel);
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
		const int16_t *i16 = nullptr;
		const uint8_t *u8 = nullptr;
		const uint32_t *u32 = nullptr;
		/* A DECIMAL of the 64-bit bank: -Infinity / Infinity / NaN are coded
		 * there too and become the 128-bit-bank codes when read. */
		bool dec64 = false;

		inline NumericWideInt Read(uint16_t row) const noexcept
		{
			NumericWideInt v = WideIntFromInt64(0);
			if (is_const)             v = cval;
			else if (wide != nullptr) v = wide[row];
			else if (i64 != nullptr)  v = dec64 ? DecimalWiden(i64[row]) : WideIntFromInt64(i64[row]);
			else if (i32 != nullptr)  v = WideIntFromInt64(i32[row]);
			else if (i16 != nullptr)  v = WideIntFromInt64(i16[row]);
			else if (u8 != nullptr)   v = WideIntFromInt64(u8[row]);
			else if (u32 != nullptr)  v = WideIntFromInt64(u32[row]);
			/* -Infinity / Infinity / NaN order the same at every scale, and
			 * rescaling their codes would overflow: compare them as they are. */
			return (rescale > 0 && !IsDecimalSpecial(v)) ? RescaleWideIntUp(v, rescale) : v;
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
				s.cval = ReadDecimalOperandConst(arena, op);
			}
			return s;
		}
		switch (op.BankType())
		{
			case PhysicalType::INT128: s.wide = arena.TryInt128Slot(op.slot); break;
			case PhysicalType::INT64:  s.i64 = arena.TryInt64Slot(op.slot); break;
			case PhysicalType::INT32:  s.i32 = arena.TryInt32Slot(op.slot); break;
			case PhysicalType::INT16:  s.i16 = arena.TryInt16Slot(op.slot); break;
			case PhysicalType::INT8:   s.u8 = arena.TryUInt8Slot(op.slot); break;
			case PhysicalType::UINT32: s.u32 = arena.TryUInt32Slot(op.slot); break;
			default: break;
		}
		s.dec64 = (op.type.id == LogicalTypeId::DECIMAL && op.BankType() == PhysicalType::INT64);
		return s;
	};
	const DecSideReader lhs_side = make_side(lhs_op, l_const);
	const DecSideReader rhs_side = make_side(rhs_op, r_const);

	return SelectScalarCmpPair<NumericWideInt>(
		ctx, batch, step, program, kind,
		[&](uint16_t row) -> NumericWideInt { return lhs_side.Read(row); },
		[&](uint16_t row) -> NumericWideInt { return rhs_side.Read(row); },
		[](NumericWideInt l, NumericWideInt r) -> int {
			return (l > r) ? 1 : (l < r ? -1 : 0);
		},
		out_sel);
}

uint16_t
StringBytesCmpSelectFn(EvalCtx &ctx,
					   EvalBatch &batch,
					   const SerializedExprStep &step,
					   const ExprProgram &program,
					   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_trim = lhs_op.type.TrimsTrailingSpaces();
	const bool r_trim = rhs_op.type.TrimsTrailingSpaces();
	const bool eq_ne_only =
		(kind == CmpKind::EQ || kind == CmpKind::NE ||
		 kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT);
	const uint16_t count = batch.physical_count;

	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);

	if ((kind == CmpKind::EQ || kind == CmpKind::NE) &&
		l.is_const != r.is_const)
	{
		const InputView<EvalStringRef> &col = l.is_const ? r : l;
		const InputView<EvalStringRef> &cst = l.is_const ? l : r;
		if (cst.is_const_null)
			return 0;

		const EvalStringRef rr = cst.const_val;
		const char *rp = batch.GetStringPtr(rr);
		const bool col_trim = l.is_const ? r_trim : l_trim;
		const bool cst_trim = l.is_const ? l_trim : r_trim;
		const uint32_t rlen = cst_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		const bool cst_ends_space = (rlen > 0 && rp != nullptr && rp[rlen - 1] == ' ');
		const EvalStringRef *__restrict refs = col.data;
		const bool want_eq = (kind == CmpKind::EQ);

		uint32_t prefix_mask = 0;
		if (rlen > 0)
			std::memset(&prefix_mask, 0xff, std::min<uint32_t>(rlen, EvalStringRef::kPrefixLength));
		const uint32_t r_masked_prefix = rr.prefix_u32_le() & prefix_mask;
		const EvalStringRef inline_target = (!col_trim && rlen <= EvalStringRef::kInlineLength)
			? EvalStringRef::MakeInline(rp, rlen)
			: EvalStringRef{};
		const uint64_t target_w0 = inline_target.word0();
		const uint64_t target_w1 = inline_target.word1();

		auto check_eq = [&](const EvalStringRef &lr) noexcept -> bool {
			if (!col_trim)
			{
				if (rlen <= EvalStringRef::kInlineLength)
					return lr.word0() == target_w0 && lr.word1() == target_w1;
				if (lr.len != rlen || lr.prefix_u32_le() != r_masked_prefix)
					return false;
				const char *lp = lr.tail.ptr;
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			if (cst_ends_space)
				return false;
			if (lr.len < rlen)
				return false;
			if (rlen == 0)
			{
				if (lr.len == 0)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return TrimTrailingSpacesLen(lp ? lp : "", lr.len) == 0;
			}
			if (((lr.prefix_u32_le() ^ r_masked_prefix) & prefix_mask) != 0)
				return false;
			if (lr.len == rlen)
			{
				if (rlen <= EvalStringRef::kPrefixLength)
					return true;
				const char *lp = batch.GetStringPtr(lr);
				return lp != nullptr && std::memcmp(lp + EvalStringRef::kPrefixLength,
													 rp + EvalStringRef::kPrefixLength,
													 rlen - EvalStringRef::kPrefixLength) == 0;
			}
			const char *lp = batch.GetStringPtr(lr);
			if (lp == nullptr)
				return false;
			if (rlen > EvalStringRef::kPrefixLength &&
				std::memcmp(lp + EvalStringRef::kPrefixLength,
							rp + EvalStringRef::kPrefixLength,
							rlen - EvalStringRef::kPrefixLength) != 0)
				return false;
			return TrimTrailingSpacesLen(lp + rlen, lr.len - rlen) == 0;
		};

		uint16_t out_n = 0;
		const EvalValidityMask *cv = col.validity;
		if (batch.IsDenseFlat(ctx))
		{
			if (!col.has_nulls)
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (check_eq(refs[i]) == want_eq)
						out_sel[out_n++] = i;
				}
			}
			else
			{
				for (uint16_t i = 0; i < count; ++i)
				{
					if (cv->row_is_valid(i) && (check_eq(refs[i]) == want_eq))
						out_sel[out_n++] = i;
				}
			}
			return out_n;
		}
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (col.has_nulls && cv->row_is_null(row))
				return;
			if (check_eq(refs[row]) == want_eq)
				out_sel[out_n++] = row;
		});
		return out_n;
	}

	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		const uint32_t llen = l_trim ? TrimTrailingSpacesLen(lp ? lp : "", lr.len) : lr.len;
		const uint32_t rlen = r_trim ? TrimTrailingSpacesLen(rp ? rp : "", rr.len) : rr.len;
		if (eq_ne_only)
		{
			if (llen != rlen)
				return 1;
			if (llen == 0)
				return 0;
			if (((!l_trim && !r_trim) || llen >= EvalStringRef::kPrefixLength) && lr.prefix_u32_le() != rr.prefix_u32_le())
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

	return SelectCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, kind, cmp_refs, out_sel);
}

template <int (*CmpFn)(const char *, uint32_t, const char *, uint32_t) noexcept>
void
TemporalBytesCmpKernelFn(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);
	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		return CmpFn(lp, lr.len, rp, rr.len);
	};
	ExecuteCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, step.out, kind, cmp_refs);
}

template <int (*CmpFn)(const char *, uint32_t, const char *, uint32_t) noexcept>
uint16_t
TemporalBytesCmpSelectFn(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program,
						 uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const CmpKind kind = step.bind_data.AsCmpKind();
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const uint16_t count = batch.physical_count;
	const InputView<EvalStringRef> l = ExtractInputView<EvalStringRef>(arena, lhs_op, count);
	const InputView<EvalStringRef> r = ExtractInputView<EvalStringRef>(arena, rhs_op, count);
	auto cmp_refs = [&](const EvalStringRef &lr, const EvalStringRef &rr) -> int {
		const char *lp = batch.GetStringPtr(lr);
		const char *rp = batch.GetStringPtr(rr);
		return CmpFn(lp, lr.len, rp, rr.len);
	};
	return SelectCmpScalarFromViews<EvalStringRef>(ctx, batch, l, r, kind, cmp_refs, out_sel);
}

struct InConstSetView {
	InConstSetHeader hdr{};
	const uint8_t *occ = nullptr;
	const char *table = nullptr;
	const char *str_blob = nullptr;
	uint32_t str_blob_len = 0;

	bool Init(const SerializedExprStep &step, const ExprProgram &program)
	{
		const auto cb = program.ConstBytesView();
		if (step.const_len < sizeof(InConstSetHeader) ||
			static_cast<size_t>(step.const_offset) + step.const_len > cb.size())
			return false;
		const char *base = cb.data() + step.const_offset;
		std::memcpy(&hdr, base, sizeof(hdr));
		if (hdr.table_cap == 0)
		{
			if (hdr.elem_count != 0 || hdr.table_mask != 0)
				return false;
			return true;
		}
		if ((hdr.table_cap & (hdr.table_cap - 1u)) != 0 ||
			hdr.table_mask != hdr.table_cap - 1u ||
			hdr.elem_count >= hdr.table_cap)
			return false;

		const size_t occ_off = sizeof(InConstSetHeader);
		const size_t tbl_off = occ_off + hdr.table_cap;
		size_t entry_sz = 0;
		switch (static_cast<InConstSetElemKind>(hdr.elem_kind))
		{
			case InConstSetElemKind::INT64:  entry_sz = sizeof(int64_t); break;
			case InConstSetElemKind::INT128: entry_sz = sizeof(NumericWideInt); break;
			case InConstSetElemKind::BYTES:  entry_sz = sizeof(InConstSetBytesSlot); break;
			default: return false;
		}
		const size_t need = tbl_off + static_cast<size_t>(hdr.table_cap) * entry_sz;
		if (need > step.const_len)
			return false;
		occ = reinterpret_cast<const uint8_t *>(base + occ_off);
		table = base + tbl_off;
		str_blob = base + need;
		str_blob_len = static_cast<uint32_t>(step.const_len - need);
		return true;
	}

	inline bool ProbeInt64(int64_t v) const noexcept
	{
		if (hdr.table_cap == 0)
			return false;
		uint32_t slot = static_cast<uint32_t>(InConstHash64(static_cast<uint64_t>(v))) & hdr.table_mask;
		for (;;)
		{
			if (occ[slot] == 0)
				return false;
			int64_t sv = 0;
			std::memcpy(&sv, table + static_cast<size_t>(slot) * sizeof(int64_t), sizeof(int64_t));
			if (sv == v)
				return true;
			slot = (slot + 1u) & hdr.table_mask;
		}
	}

	inline bool ProbeInt128(NumericWideInt v) const noexcept
	{
		if (hdr.table_cap == 0)
			return false;
		uint32_t slot = static_cast<uint32_t>(InConstHashWide128(v)) & hdr.table_mask;
		for (;;)
		{
			if (occ[slot] == 0)
				return false;
			NumericWideInt sv{};
			std::memcpy(&sv, table + static_cast<size_t>(slot) * sizeof(NumericWideInt), sizeof(NumericWideInt));
			if (sv == v)
				return true;
			slot = (slot + 1u) & hdr.table_mask;
		}
	}

	inline bool ProbeBytes(const char *p, uint32_t len) const noexcept
	{
		if (hdr.table_cap == 0)
			return false;
		if (hdr.rtrim_spaces != 0 && p != nullptr)
			len = InConstRtrimmedLen(p, len);
		const uint32_t h = InConstHashBytes(p ? p : "", len);
		uint32_t slot = h & hdr.table_mask;
		for (;;)
		{
			if (occ[slot] == 0)
				return false;
			InConstSetBytesSlot bs{};
			std::memcpy(&bs, table + static_cast<size_t>(slot) * sizeof(InConstSetBytesSlot), sizeof(bs));
			if (bs.hash == h && bs.byte_len == len)
			{
				if (len == 0)
					return true;
				if (bs.byte_off <= str_blob_len &&
					bs.byte_len <= str_blob_len - bs.byte_off &&
					p != nullptr &&
					std::memcmp(str_blob + bs.byte_off, p, len) == 0)
					return true;
			}
			slot = (slot + 1u) & hdr.table_mask;
		}
	}
};

inline bool
EvalInConstSetConstSlot(const InConstSetView &view,
						const EvalBatchArena &arena,
						const StepOperand &lhs_op)
{
	switch (static_cast<InConstSetElemKind>(view.hdr.elem_kind))
	{
		case InConstSetElemKind::INT64:
		{
			int64_t v = 0;
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:   v = static_cast<int64_t>(arena.ConstantUInt8(lhs_op.slot)); break;
				case PhysicalType::INT16:  v = static_cast<int64_t>(arena.ConstantInt16(lhs_op.slot)); break;
				case PhysicalType::INT32:  v = static_cast<int64_t>(arena.ConstantInt32(lhs_op.slot)); break;
				case PhysicalType::UINT32: v = static_cast<int64_t>(arena.ConstantUInt32(lhs_op.slot)); break;
				case PhysicalType::INT64:  v = arena.ConstantInt64(lhs_op.slot); break;
				default: throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT64 unsupported lhs constant bank");
			}
			return view.ProbeInt64(v);
		}
		case InConstSetElemKind::INT128:
		{
			NumericWideInt v{};
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:   v = WideIntFromInt64(static_cast<int64_t>(arena.ConstantUInt8(lhs_op.slot))); break;
				case PhysicalType::INT16:  v = WideIntFromInt64(static_cast<int64_t>(arena.ConstantInt16(lhs_op.slot))); break;
				case PhysicalType::INT32:  v = WideIntFromInt64(static_cast<int64_t>(arena.ConstantInt32(lhs_op.slot))); break;
				case PhysicalType::UINT32: v = WideIntFromInt64(static_cast<int64_t>(arena.ConstantUInt32(lhs_op.slot))); break;
				case PhysicalType::INT64:
				{
					const int64_t c = arena.ConstantInt64(lhs_op.slot);
					v = (lhs_op.type.id == LogicalTypeId::DECIMAL) ? DecimalWiden(c) : WideIntFromInt64(c);
					break;
				}
				case PhysicalType::INT128: v = arena.ConstantInt128(lhs_op.slot); break;
				default: throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT128 unsupported lhs constant bank");
			}
			return view.ProbeInt128(v);
		}
		case InConstSetElemKind::BYTES:
		{
			const EvalStringRef ref = arena.ConstantString(lhs_op.slot);
			const char *ptr = EvalStringDataPtr(ref, arena.StringArenaData());
			return view.ProbeBytes(ptr, ref.len);
		}
		default:
			return false;
	}
}

void
InConstSetKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	InConstSetView view;
	if (!view.Init(step, program) || step.n_args != 1)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "invalid kInConstSet step");

	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const bool is_not_in = (view.hdr.is_not_in != 0);
	const bool has_null = (view.hdr.has_null != 0);

	if (arena.IsConstant(lhs_op.slot))
	{
		bool out_is_null = false;
		uint8_t out_val = 0;
		if (arena.ConstantIsNull(lhs_op.slot))
		{
			out_is_null = true;
		}
		else
		{
			const bool found = EvalInConstSetConstSlot(view, arena, lhs_op);
			if (found)
				out_val = is_not_in ? 0 : 1;
			else if (has_null)
				out_is_null = true;
			else
				out_val = is_not_in ? 1 : 0;
		}
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			if (out_is_null)
				arena.SetNullConstant(step.out.slot, PhysicalType::INT8);
			else
				arena.SetUInt8Constant(step.out.slot, out_val, false);
			return;
		}
		arena.ClearConstant(step.out.slot);
		uint8_t *dst = arena.EnsureUInt8Slot(step.out.slot);
		EvalValidityMask *dst_v = arena.EnsureValiditySlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (out_is_null)
				dst_v->set_null(row);
			else
			{
				dst[row] = out_val;
				dst_v->set_valid(row);
			}
		});
		return;
	}

	if (arena.HasDictionary(lhs_op.slot))
		arena.MaterializeDictionary(lhs_op.slot, batch.physical_count);

	arena.ClearConstant(step.out.slot);
	uint8_t *__restrict out_p = arena.EnsureUInt8Slot(step.out.slot);
	EvalValidityMask *__restrict out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *__restrict in_v = arena.TryValiditySlot(lhs_op.slot);
	const uint16_t phys_count = batch.physical_count;
	const bool has_in_nulls = (in_v != nullptr && in_v->has_any_null(phys_count));
	const bool dense = batch.IsDenseFlat(ctx);

	auto emit_row = [&](uint16_t row, bool found) {
		if (found)
		{
			out_p[row] = is_not_in ? 0 : 1;
			out_v->set_valid(row);
		}
		else if (has_null)
		{
			out_v->set_null(row);
		}
		else
		{
			out_p[row] = is_not_in ? 1 : 0;
			out_v->set_valid(row);
		}
	};

	auto run_typed = [&](auto &&read_fn) {
		if (dense && !has_in_nulls)
		{
			if (!has_null)
				out_v->set_all_valid();
			for (uint16_t row = 0; row < phys_count; ++row)
			{
				const bool found = read_fn(row);
				if (found)
				{
					out_p[row] = is_not_in ? 0 : 1;
					if (has_null) out_v->set_valid(row);
				}
				else if (has_null)
				{
					out_v->set_null(row);
				}
				else
				{
					out_p[row] = is_not_in ? 1 : 0;
				}
			}
			return;
		}
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (has_in_nulls && in_v->row_is_null(row))
			{
				out_v->set_null(row);
				return;
			}
			emit_row(row, read_fn(row));
		});
	};

	switch (static_cast<InConstSetElemKind>(view.hdr.elem_kind))
	{
		case InConstSetElemKind::INT64:
		{
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:
				{
					const uint8_t *p = arena.EnsureUInt8Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT16:
				{
					const int16_t *p = arena.EnsureInt16Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT32:
				{
					const int32_t *p = arena.EnsureInt32Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::UINT32:
				{
					const uint32_t *p = arena.EnsureUInt32Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT64:
				{
					const int64_t *p = arena.EnsureInt64Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt64(p[r]); });
					break;
				}
				default:
					throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT64 unsupported lhs bank");
			}
			break;
		}
		case InConstSetElemKind::INT128:
		{
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:
				{
					const uint8_t *p = arena.EnsureUInt8Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT16:
				{
					const int16_t *p = arena.EnsureInt16Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT32:
				{
					const int32_t *p = arena.EnsureInt32Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::UINT32:
				{
					const uint32_t *p = arena.EnsureUInt32Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT64:
				{
					const int64_t *p = arena.EnsureInt64Slot(lhs_op.slot);
					const bool dec64 = (lhs_op.type.id == LogicalTypeId::DECIMAL);
					run_typed([&](uint16_t r) {
						return view.ProbeInt128(dec64 ? DecimalWiden(p[r]) : WideIntFromInt64(p[r]));
					});
					break;
				}
				case PhysicalType::INT128:
				{
					const NumericWideInt *p = arena.EnsureInt128Slot(lhs_op.slot);
					run_typed([&](uint16_t r) { return view.ProbeInt128(p[r]); });
					break;
				}
				default:
					throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT128 unsupported lhs bank");
			}
			break;
		}
		case InConstSetElemKind::BYTES:
		{
			const EvalStringRef *p = arena.EnsureStringSlot(lhs_op.slot);
			const char *arena_base = arena.StringArenaData();
			run_typed([&](uint16_t r) {
				const char *ptr = EvalStringDataPtr(p[r], arena_base);
				return view.ProbeBytes(ptr, p[r].len);
			});
			break;
		}
	}
}

uint16_t
InConstSetSelectFn(EvalCtx &ctx,
				   EvalBatch &batch,
				   const SerializedExprStep &step,
				   const ExprProgram &program,
				   uint16_t *out_sel)
{
	InConstSetView view;
	if (!view.Init(step, program) || step.n_args != 1)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "invalid kInConstSet select step");

	const bool is_not_in = (view.hdr.is_not_in != 0);
	const bool has_null = (view.hdr.has_null != 0);
	if (is_not_in && has_null)
		return 0;

	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);

	if (arena.IsConstant(lhs_op.slot))
	{
		if (arena.ConstantIsNull(lhs_op.slot))
			return 0;
		const bool found = EvalInConstSetConstSlot(view, arena, lhs_op);
		const bool pass = is_not_in ? !found : found;
		return pass ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;
	}

	if (arena.HasDictionary(lhs_op.slot))
		arena.MaterializeDictionary(lhs_op.slot, batch.physical_count);

	const EvalValidityMask *__restrict in_v = arena.TryValiditySlot(lhs_op.slot);
	const uint16_t phys_count = batch.physical_count;
	const bool has_in_nulls = (in_v != nullptr && in_v->has_any_null(phys_count));
	const bool dense = batch.IsDenseFlat(ctx);
	uint16_t out_n = 0;

	auto select_typed = [&](auto &&probe_fn) {
		if (dense && !has_in_nulls)
		{
			for (uint16_t row = 0; row < phys_count; ++row)
			{
				const bool found = probe_fn(row);
				if (found != is_not_in)
					out_sel[out_n++] = row;
			}
			return;
		}
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (has_in_nulls && in_v->row_is_null(row))
				return;
			if (probe_fn(row) != is_not_in)
				out_sel[out_n++] = row;
		});
	};

	switch (static_cast<InConstSetElemKind>(view.hdr.elem_kind))
	{
		case InConstSetElemKind::INT64:
		{
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:
				{
					const uint8_t *p = arena.EnsureUInt8Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT16:
				{
					const int16_t *p = arena.EnsureInt16Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT32:
				{
					const int32_t *p = arena.EnsureInt32Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::UINT32:
				{
					const uint32_t *p = arena.EnsureUInt32Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt64(static_cast<int64_t>(p[r])); });
					break;
				}
				case PhysicalType::INT64:
				{
					const int64_t *p = arena.EnsureInt64Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt64(p[r]); });
					break;
				}
				default:
					throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT64 unsupported select bank");
			}
			break;
		}
		case InConstSetElemKind::INT128:
		{
			switch (lhs_op.BankType())
			{
				case PhysicalType::INT8:
				{
					const uint8_t *p = arena.EnsureUInt8Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT16:
				{
					const int16_t *p = arena.EnsureInt16Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT32:
				{
					const int32_t *p = arena.EnsureInt32Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::UINT32:
				{
					const uint32_t *p = arena.EnsureUInt32Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt128(WideIntFromInt64(p[r])); });
					break;
				}
				case PhysicalType::INT64:
				{
					const int64_t *p = arena.EnsureInt64Slot(lhs_op.slot);
					const bool dec64 = (lhs_op.type.id == LogicalTypeId::DECIMAL);
					select_typed([&](uint16_t r) {
						return view.ProbeInt128(dec64 ? DecimalWiden(p[r]) : WideIntFromInt64(p[r]));
					});
					break;
				}
				case PhysicalType::INT128:
				{
					const NumericWideInt *p = arena.EnsureInt128Slot(lhs_op.slot);
					select_typed([&](uint16_t r) { return view.ProbeInt128(p[r]); });
					break;
				}
				default:
					throw CoreEvalError(CoreErrorCode::INTERNAL, "InConstSet INT128 unsupported select bank");
			}
			break;
		}
		case InConstSetElemKind::BYTES:
		{
			const EvalStringRef *p = arena.EnsureStringSlot(lhs_op.slot);
			const char *arena_base = arena.StringArenaData();
			select_typed([&](uint16_t r) {
				const char *ptr = EvalStringDataPtr(p[r], arena_base);
				return view.ProbeBytes(ptr, p[r].len);
			});
			break;
		}
	}
	return out_n;
}

}  // namespace

void
RegisterComparisonKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kCmpProps{
		true, false, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	reg.RegisterKernel(NativeKernelId::kCmpU8, "cmp.u8", IntCmpKernelFn<uint8_t, PhysicalType::INT8>, kCmpProps,
					   IntCmpSelectFn<uint8_t, PhysicalType::INT8>);
	reg.RegisterKernel(NativeKernelId::kCmpI16, "cmp.i16", IntCmpKernelFn<int16_t, PhysicalType::INT16>, kCmpProps,
					   IntCmpSelectFn<int16_t, PhysicalType::INT16>);
	reg.RegisterKernel(NativeKernelId::kCmpI32, "cmp.i32", IntCmpKernelFn<int32_t, PhysicalType::INT32>, kCmpProps,
					   IntCmpSelectFn<int32_t, PhysicalType::INT32>);
	reg.RegisterKernel(NativeKernelId::kCmpI64, "cmp.i64", IntCmpKernelFn<int64_t, PhysicalType::INT64>, kCmpProps,
					   IntCmpSelectFn<int64_t, PhysicalType::INT64>);
	reg.RegisterKernel(NativeKernelId::kCmpU32, "cmp.u32", IntCmpKernelFn<uint32_t, PhysicalType::UINT32>, kCmpProps,
					   IntCmpSelectFn<uint32_t, PhysicalType::UINT32>);
	reg.RegisterKernel(NativeKernelId::kCmpDec, "cmp.dec", DecimalCmpKernelFn, kCmpProps, DecimalCmpSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpF32, "cmp.f32", FloatCmpKernelFn<float, FloatIsNanBits, CompareFloatPg>,
					   kCmpProps, FloatCmpSelectFn<float, FloatIsNanBits, CompareFloatPg>);
	reg.RegisterKernel(NativeKernelId::kCmpF64, "cmp.f64", FloatCmpKernelFn<double, DoubleIsNanBits, CompareDoublePg>,
					   kCmpProps, FloatCmpSelectFn<double, DoubleIsNanBits, CompareDoublePg>);
	reg.RegisterKernel(NativeKernelId::kCmpStrEqNe, "cmp.str_eq_ne", StringBytesCmpKernelFn, kCmpProps,
					   StringBytesCmpSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpStrOrder, "cmp.str_order", StringBytesCmpKernelFn, kCmpProps,
					   StringBytesCmpSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpBytesEqNe, "cmp.bytes_eq_ne", StringBytesCmpKernelFn, kCmpProps,
					   StringBytesCmpSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpBytesOrder, "cmp.bytes_order", StringBytesCmpKernelFn, kCmpProps,
					   StringBytesCmpSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpInterval, "cmp.interval",
					   TemporalBytesCmpKernelFn<CompareIntervalBytes>, kCmpProps,
					   TemporalBytesCmpSelectFn<CompareIntervalBytes>);
	reg.RegisterKernel(NativeKernelId::kCmpTimetz, "cmp.timetz",
					   TemporalBytesCmpKernelFn<CompareTimetzBytes>, kCmpProps,
					   TemporalBytesCmpSelectFn<CompareTimetzBytes>);
	reg.RegisterKernel(NativeKernelId::kInConstSet, "cmp.in_const_set", InConstSetKernelFn, kCmpProps,
					   InConstSetSelectFn);

	auto reg_cmp_ops = [&](LogicalTypeId tid, NativeKernelId eq_kid, NativeKernelId ord_kid) {
		reg.RegisterOverload("=", {tid, tid}, LogicalTypeId::BOOLEAN, eq_kid, KernelBindData::Cmp(CmpKind::EQ));
		reg.RegisterOverload("<>", {tid, tid}, LogicalTypeId::BOOLEAN, eq_kid, KernelBindData::Cmp(CmpKind::NE));
		reg.RegisterOverload("<", {tid, tid}, LogicalTypeId::BOOLEAN, ord_kid, KernelBindData::Cmp(CmpKind::LT));
		reg.RegisterOverload("<=", {tid, tid}, LogicalTypeId::BOOLEAN, ord_kid, KernelBindData::Cmp(CmpKind::LE));
		reg.RegisterOverload(">", {tid, tid}, LogicalTypeId::BOOLEAN, ord_kid, KernelBindData::Cmp(CmpKind::GT));
		reg.RegisterOverload(">=", {tid, tid}, LogicalTypeId::BOOLEAN, ord_kid, KernelBindData::Cmp(CmpKind::GE));
	};
	reg_cmp_ops(LogicalTypeId::BOOLEAN, NativeKernelId::kCmpU8, NativeKernelId::kCmpU8);
	reg_cmp_ops(LogicalTypeId::SMALLINT, NativeKernelId::kCmpI16, NativeKernelId::kCmpI16);
	reg_cmp_ops(LogicalTypeId::INTEGER, NativeKernelId::kCmpI32, NativeKernelId::kCmpI32);
	reg_cmp_ops(LogicalTypeId::BIGINT, NativeKernelId::kCmpI64, NativeKernelId::kCmpI64);
	reg_cmp_ops(LogicalTypeId::DECIMAL, NativeKernelId::kCmpDec, NativeKernelId::kCmpDec);
	reg_cmp_ops(LogicalTypeId::REAL, NativeKernelId::kCmpF32, NativeKernelId::kCmpF32);
	reg_cmp_ops(LogicalTypeId::DOUBLE, NativeKernelId::kCmpF64, NativeKernelId::kCmpF64);
	reg_cmp_ops(LogicalTypeId::VARCHAR, NativeKernelId::kCmpStrEqNe, NativeKernelId::kCmpStrOrder);
	reg_cmp_ops(LogicalTypeId::INTERVAL, NativeKernelId::kCmpInterval, NativeKernelId::kCmpInterval);
	reg_cmp_ops(LogicalTypeId::TIMETZ, NativeKernelId::kCmpTimetz, NativeKernelId::kCmpTimetz);
}

}  // namespace yaap::core::kernels
