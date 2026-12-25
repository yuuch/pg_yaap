#pragma once

#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cstdint>

namespace yaap::core::kernels::detail {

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

template <typename L, typename R>
inline bool
TryEvalCmpOnDictionaryDomain(CmpKind kind,
                             EvalCtx &ctx,
                             EvalBatch &batch,
                             const StepOperand &lhs_op,
                             const StepOperand &rhs_op,
                             const StepOperand &out_op)
{
	if (kind == CmpKind::IS_DISTINCT || kind == CmpKind::IS_NOT_DISTINCT)
		return false;
	auto dispatch_out = [&](auto &&cmp_pair) -> bool {
		switch (out_op.BankType())
		{
			case PhysicalType::INT32:
				return TryEvalBinaryOnDictionaryDomain<L, R, int32_t>(
					ctx, batch, lhs_op, rhs_op, out_op,
					[&](const L &lv, const R &rv) -> int32_t { return cmp_pair(lv, rv) ? 1 : 0; });
			case PhysicalType::INT64:
				return TryEvalBinaryOnDictionaryDomain<L, R, int64_t>(
					ctx, batch, lhs_op, rhs_op, out_op,
					[&](const L &lv, const R &rv) -> int64_t { return cmp_pair(lv, rv) ? 1 : 0; });
			default:
				return TryEvalBinaryOnDictionaryDomain<L, R, uint8_t>(
					ctx, batch, lhs_op, rhs_op, out_op,
					[&](const L &lv, const R &rv) -> uint8_t { return cmp_pair(lv, rv) ? 1u : 0u; });
		}
	};
	switch (kind)
	{
		case CmpKind::EQ: return dispatch_out([](const L &a, const R &b) { return a == b; });
		case CmpKind::NE: return dispatch_out([](const L &a, const R &b) { return a != b; });
		case CmpKind::LT: return dispatch_out([](const L &a, const R &b) { return a < b; });
		case CmpKind::LE: return dispatch_out([](const L &a, const R &b) { return a <= b; });
		case CmpKind::GT: return dispatch_out([](const L &a, const R &b) { return a > b; });
		case CmpKind::GE: return dispatch_out([](const L &a, const R &b) { return a >= b; });
		default: return false;
	}
}

template <typename IntT, PhysicalType ExpectedBank>
inline void
IntCmpKernelFnImpl(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection &&
		    ((arena.IsConstant(lhs_op.slot) && arena.ConstantIsNull(lhs_op.slot)) ||
		     (arena.IsConstant(rhs_op.slot) && arena.ConstantIsNull(rhs_op.slot))))
		{
			EmitBoolConstant(arena, step.out, false, true);
			return;
		}
		if (TryEvalCmpOnDictionaryDomain<IntT, IntT>(kind, ctx, batch, lhs_op, rhs_op, step.out))
			return;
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
inline void
FloatCmpKernelFnImpl(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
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

/* Internal non-template entry points wired together in RegisterComparisonKernels. */
void CmpU8KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpI16KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpI32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpI64KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpU32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpF32KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
void CmpF64KernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);

uint16_t CmpU8SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpI16SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpI32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpI64SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpU32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpF32SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
uint16_t CmpF64SelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);

void CmpDecimalKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
uint16_t CmpDecimalSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
void CmpStringBytesKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
uint16_t CmpStringBytesSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
void CmpIntervalKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
uint16_t CmpIntervalSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
void CmpTimetzKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
uint16_t CmpTimetzSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);
void CmpVarNumericKernelFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program);
uint16_t CmpVarNumericSelectFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program, uint16_t *out_sel);

}  // namespace yaap::core::kernels::detail
