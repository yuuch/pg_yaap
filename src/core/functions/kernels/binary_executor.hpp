#pragma once

#include "functions/kernels/kernel_common.hpp"
#include "util/bitmask_util.hpp"

#include <cstdint>
#include <limits>
#include <type_traits>

namespace yaap::core::kernels {

/* Shared scalar comparison ops used by both Projection and Filter bitmask kernels. */
struct EqOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l == r ? 1u : 0u; }
};

struct NeOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l != r ? 1u : 0u; }
};

struct LtOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l < r ? 1u : 0u; }
};

struct LeOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l <= r ? 1u : 0u; }
};

struct GtOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l > r ? 1u : 0u; }
};

struct GeOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept { return l >= r ? 1u : 0u; }
};

template <typename BaseCmpOp>
struct U32CmpOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T l, T r) noexcept
	{
		return BaseCmpOp::Apply(static_cast<uint32_t>(l), static_cast<uint32_t>(r));
	}
};

/* Two-step Filter bitmask helpers (vectorizable comparison -> SWAR 64-bit pack). */
template <typename Op, typename T>
inline uint64_t
CompareConstToMask64(const T *__restrict data, T rhs, uint16_t limit) noexcept
{
	if (limit == 64u)
	{
		alignas(64) uint8_t tmp[64];
		for (int i = 0; i < 64; ++i)
			tmp[i] = Op::Apply(data[i], rhs);
		return bitmask_util::PackBoolBytes64(tmp);
	}
	uint64_t mask = 0;
	for (uint16_t i = 0; i < limit; ++i)
	{
		if (Op::Apply(data[i], rhs))
			mask |= (uint64_t{1} << i);
	}
	return mask;
}

template <typename Op, typename T>
inline uint64_t
CompareVarToMask64(const T *__restrict lcol, const T *__restrict rcol, uint16_t limit) noexcept
{
	if (limit == 64u)
	{
		alignas(64) uint8_t tmp[64];
		for (int i = 0; i < 64; ++i)
			tmp[i] = Op::Apply(lcol[i], rcol[i]);
		return bitmask_util::PackBoolBytes64(tmp);
	}
	uint64_t mask = 0;
	for (uint16_t i = 0; i < limit; ++i)
	{
		if (Op::Apply(lcol[i], rcol[i]))
			mask |= (uint64_t{1} << i);
	}
	return mask;
}

namespace detail {

template <typename Op, typename L, typename R, typename Out>
inline void
RunDenseBinCC(const L *__restrict lp, const R *__restrict rp, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<Out>(Op::Apply(lp[i], rp[i]));
}

template <typename Op, typename R, typename Out>
inline void
RunDenseBinInPlaceL(Out *__restrict lo, const R *__restrict rp, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		lo[i] = static_cast<Out>(Op::Apply(lo[i], rp[i]));
}

template <typename Op, typename L, typename Out>
inline void
RunDenseBinInPlaceR(const L *__restrict lp, Out *__restrict ro, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		ro[i] = static_cast<Out>(Op::Apply(lp[i], ro[i]));
}

template <typename Op, typename Out>
inline void
RunDenseBinInPlaceBoth(Out *__restrict io, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
	{
		const Out v = io[i];
		io[i] = static_cast<Out>(Op::Apply(v, v));
	}
}

template <typename Op, typename L, typename R, typename Out>
inline void
RunDenseBinCR(const L *__restrict lp, R rc, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<Out>(Op::Apply(lp[i], rc));
}

template <typename Op, typename R, typename Out>
inline void
RunDenseBinCRInPlace(Out *__restrict lo, R rc, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		lo[i] = static_cast<Out>(Op::Apply(lo[i], rc));
}

template <typename Op, typename L, typename R, typename Out>
inline void
RunDenseBinRC(L lc, const R *__restrict rp, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<Out>(Op::Apply(lc, rp[i]));
}

template <typename Op, typename L, typename Out>
inline void
RunDenseBinRCInPlace(L lc, Out *__restrict ro, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		ro[i] = static_cast<Out>(Op::Apply(lc, ro[i]));
}

template <typename CheckedOp>
struct UncheckedBinaryAdapter {
	static constexpr bool kCanThrow = false;

	template <typename T>
	static inline T Apply(T l, T r) noexcept
	{
		return CheckedOp::ApplyUnchecked(l, r);
	}
};

template <typename Op, typename T>
inline bool
Stage1CheckedCC(const T *__restrict lp, const T *__restrict rp, T *__restrict op, uint16_t count) noexcept
{
	uint8_t any_ov = 0;
	for (uint16_t i = 0; i < count; ++i)
		any_ov |= static_cast<uint8_t>(Op::Overflow(lp[i], rp[i], &op[i]));
	return any_ov != 0;
}

template <typename Op, typename T>
inline bool
Stage1CheckedCR(const T *__restrict lp, T rc, T *__restrict op, uint16_t count) noexcept
{
	uint8_t any_ov = 0;
	for (uint16_t i = 0; i < count; ++i)
		any_ov |= static_cast<uint8_t>(Op::Overflow(lp[i], rc, &op[i]));
	return any_ov != 0;
}

template <typename Op, typename T>
inline bool
Stage1CheckedRC(T lc, const T *__restrict rp, T *__restrict op, uint16_t count) noexcept
{
	uint8_t any_ov = 0;
	for (uint16_t i = 0; i < count; ++i)
		any_ov |= static_cast<uint8_t>(Op::Overflow(lc, rp[i], &op[i]));
	return any_ov != 0;
}

template <typename T>
inline bool
IsSafeRangeCC(const T *__restrict lp, const T *__restrict rp, uint16_t count, bool is_mul) noexcept
{
	if constexpr (std::is_same_v<T, int16_t>)
	{
		if (!is_mul)
			return MaxSignMagnitudeFoldOr2_16(lp, rp, count) < (uint16_t{1} << 14);
		const uint16_t fl = MaxSignMagnitudeFold16(lp, count);
		const uint16_t fr = MaxSignMagnitudeFold16(rp, count);
		return SignMagnitudeBitsFromFold16(fl) + SignMagnitudeBitsFromFold16(fr) <= 14;
	}
	else if constexpr (std::is_same_v<T, int32_t>)
	{
		if (!is_mul)
			return MaxSignMagnitudeFoldOr2_32(lp, rp, count) < (uint32_t{1} << 30);
		const uint32_t fl = MaxSignMagnitudeFold32(lp, count);
		const uint32_t fr = MaxSignMagnitudeFold32(rp, count);
		return SignMagnitudeBitsFromFold32(fl) + SignMagnitudeBitsFromFold32(fr) <= 30;
	}
	else
	{
		if (!is_mul)
			return MaxSignMagnitudeFoldOr2_64(lp, rp, count) < (uint64_t{1} << 62);
		const uint64_t fl = MaxSignMagnitudeFold(lp, count);
		const uint64_t fr = MaxSignMagnitudeFold(rp, count);
		return SignMagnitudeBitsFromFold(fl) + SignMagnitudeBitsFromFold(fr) <= 62;
	}
}

template <typename T>
inline bool
IsSafeRangeCR(const T *__restrict lp, T rc, uint16_t count, bool is_mul) noexcept
{
	if (is_mul && rc == 0)
		return true;
	if constexpr (std::is_same_v<T, int16_t>)
	{
		const uint16_t fl = MaxSignMagnitudeFold16(lp, count);
		const uint16_t fr = FoldInt16SignMagnitude(rc);
		return is_mul
			? (SignMagnitudeBitsFromFold16(fl) + SignMagnitudeBitsFromFold16(fr) <= 14)
			: ((fl | fr) < (uint16_t{1} << 14));
	}
	else if constexpr (std::is_same_v<T, int32_t>)
	{
		const uint32_t fl = MaxSignMagnitudeFold32(lp, count);
		const uint32_t fr = FoldInt32SignMagnitude(rc);
		return is_mul
			? (SignMagnitudeBitsFromFold32(fl) + SignMagnitudeBitsFromFold32(fr) <= 30)
			: ((fl | fr) < (uint32_t{1} << 30));
	}
	else
	{
		const uint64_t fl = MaxSignMagnitudeFold(lp, count);
		const uint64_t fr = FoldInt64SignMagnitude(rc);
		return is_mul
			? (SignMagnitudeBitsFromFold(fl) + SignMagnitudeBitsFromFold(fr) <= 62)
			: ((fl | fr) < (uint64_t{1} << 62));
	}
}

}  // namespace detail

template <typename Op, typename L, typename R, typename Out>
inline void
BinaryExecuteViews(EvalCtx &ctx,
				   EvalBatch &batch,
				   const InputView<L> &l,
				   const InputView<R> &r,
				   const StepOperand &out_op)
{
	EvalBatchArena &arena = *batch.arena;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			EmitConstant<Out>(arena, out_op.slot, Out{}, true);
			return;
		}
		const Out res = static_cast<Out>(Op::Apply(l.const_val, r.const_val));
		EmitConstant<Out>(arena, out_op.slot, res, false);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && (l.is_const_null || r.is_const_null))
	{
		EmitConstant<Out>(arena, out_op.slot, Out{}, true);
		return;
	}

	OutputView<Out> out = PrepareOutputView<Out>(arena, out_op);

	if (l.is_const_null || r.is_const_null)
	{
		EvalValidityMask *ov = out.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) { ov->set_null(row); });
		return;
	}
	if (l.is_const && r.is_const)
	{
		if (batch.ActiveCount(ctx) == 0)
			return;
		const Out res = static_cast<Out>(Op::Apply(l.const_val, r.const_val));
		Out *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = res;
			ov->set_valid(row);
		});
		return;
	}

	if constexpr (!Op::kCanThrow)
	{
		if (batch.IsDenseForArithmetic(ctx))
		{
			const uint16_t count = batch.physical_count;
			if (!l.is_const && !r.is_const)
			{
				PropagateBinaryNullsKnown(out.validity, l.validity, l.has_nulls, r.validity, r.has_nulls, count);
				const bool same_l = static_cast<const void *>(out.data) == static_cast<const void *>(l.data);
				const bool same_r = static_cast<const void *>(out.data) == static_cast<const void *>(r.data);
				if constexpr (std::is_same_v<L, Out> && std::is_same_v<R, Out>)
				{
					if (same_l && same_r)
					{
						detail::RunDenseBinInPlaceBoth<Op, Out>(out.data, count);
						return;
					}
				}
				if constexpr (std::is_same_v<L, Out>)
				{
					if (same_l)
					{
						detail::RunDenseBinInPlaceL<Op, R, Out>(out.data, r.data, count);
						return;
					}
				}
				if constexpr (std::is_same_v<R, Out>)
				{
					if (same_r)
					{
						detail::RunDenseBinInPlaceR<Op, L, Out>(l.data, out.data, count);
						return;
					}
				}
				detail::RunDenseBinCC<Op, L, R, Out>(l.data, r.data, out.data, count);
				return;
			}
			if (!l.is_const)
			{
				PropagateUnaryNullsKnown(out.validity, l.validity, l.has_nulls, count);
				if constexpr (std::is_same_v<L, Out>)
				{
					if (out.data == l.data)
					{
						detail::RunDenseBinCRInPlace<Op, R, Out>(out.data, r.const_val, count);
						return;
					}
				}
				detail::RunDenseBinCR<Op, L, R, Out>(l.data, r.const_val, out.data, count);
				return;
			}
			PropagateUnaryNullsKnown(out.validity, r.validity, r.has_nulls, count);
			if constexpr (std::is_same_v<R, Out>)
			{
				if (out.data == r.data)
				{
					detail::RunDenseBinRCInPlace<Op, L, Out>(l.const_val, out.data, count);
					return;
				}
			}
			detail::RunDenseBinRC<Op, L, R, Out>(l.const_val, r.data, out.data, count);
			return;
		}
	}

	const L *lp = l.data;
	const R *rp = r.data;
	const EvalValidityMask *lv = l.validity;
	const EvalValidityMask *rv = r.validity;
	const L lc = l.const_val;
	const R rc = r.const_val;
	Out *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;

	if (!l.is_const && !r.is_const)
	{
		if constexpr (!Op::kCanThrow)
		{
			if (l.has_nulls && r.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					const bool is_n = lv->row_is_null(row) || rv->row_is_null(row);
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_row_null(row, is_n);
				});
			}
			else if (l.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					const bool is_n = lv->row_is_null(row);
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_row_null(row, is_n);
				});
			}
			else if (r.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					const bool is_n = rv->row_is_null(row);
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_row_null(row, is_n);
				});
			}
			else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			{
				ov->set_all_valid();
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
				});
			}
			else
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_valid(row);
				});
			}
		}
		else if (l.has_nulls || r.has_nulls)
		{
			if (l.has_nulls && r.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					if (lv->row_is_null(row) || rv->row_is_null(row)) { ov->set_null(row); return; }
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_valid(row);
				});
			}
			else if (l.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					if (lv->row_is_null(row)) { ov->set_null(row); return; }
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_valid(row);
				});
			}
			else
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					if (rv->row_is_null(row)) { ov->set_null(row); return; }
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
					ov->set_valid(row);
				});
			}
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rp[row]));
				ov->set_valid(row);
			});
		}
		return;
	}

	if (!l.is_const)
	{
		if constexpr (!Op::kCanThrow)
		{
			if (l.has_nulls)
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					const bool is_n = lv->row_is_null(row);
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
					ov->set_row_null(row, is_n);
				});
			}
			else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			{
				ov->set_all_valid();
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
				});
			}
			else
			{
				batch.ForEachActiveRow(ctx, [&](uint16_t row) {
					op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
					ov->set_valid(row);
				});
			}
		}
		else if (l.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (lv->row_is_null(row)) { ov->set_null(row); return; }
				op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
				ov->set_valid(row);
			});
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lp[row], rc));
				ov->set_valid(row);
			});
		}
		return;
	}

	if constexpr (!Op::kCanThrow)
	{
		if (r.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				const bool is_n = rv->row_is_null(row);
				op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
				ov->set_row_null(row, is_n);
			});
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
				ov->set_valid(row);
			});
		}
	}
	else if (r.has_nulls)
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (rv->row_is_null(row)) { ov->set_null(row); return; }
			op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
			ov->set_valid(row);
		});
	}
	else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
	{
		ov->set_all_valid();
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
		});
	}
	else
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = static_cast<Out>(Op::Apply(lc, rp[row]));
			ov->set_valid(row);
		});
	}
}

template <typename Op, typename L, typename R, typename Out>
inline void
BinaryExecute(EvalCtx &ctx,
			  EvalBatch &batch,
			  const StepOperand &lhs_op,
			  const StepOperand &rhs_op,
			  const StepOperand &out_op)
{
	EvalBatchArena &arena = *batch.arena;
	const InputView<L> l = ExtractInputView<L>(arena, lhs_op, batch.physical_count);
	const InputView<R> r = ExtractInputView<R>(arena, rhs_op, batch.physical_count);
	BinaryExecuteViews<Op, L, R, Out>(ctx, batch, l, r, out_op);
}

template <typename Op, typename T>
inline void
BinaryExecuteChecked(EvalCtx &ctx,
					 EvalBatch &batch,
					 const StepOperand &lhs_op,
					 const StepOperand &rhs_op,
					 const StepOperand &out_op)
{
	EvalBatchArena &arena = *batch.arena;
	const InputView<T> l = ExtractInputView<T>(arena, lhs_op, batch.physical_count);
	const InputView<T> r = ExtractInputView<T>(arena, rhs_op, batch.physical_count);

	auto eval_scalar_checked = [&](T a, T b) -> T {
		T res = 0;
		if (YAAP_UNLIKELY(Op::Overflow(a, b, &res)))
			Op::ThrowOverflow();
		return res;
	};

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l.is_const && r.is_const)
	{
		if (l.is_const_null || r.is_const_null)
		{
			EmitConstant<T>(arena, out_op.slot, T{}, true);
			return;
		}
		EmitConstant<T>(arena, out_op.slot, eval_scalar_checked(l.const_val, r.const_val), false);
		return;
	}
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && (l.is_const_null || r.is_const_null))
	{
		EmitConstant<T>(arena, out_op.slot, T{}, true);
		return;
	}

	OutputView<T> out = PrepareOutputView<T>(arena, out_op);

	if (l.is_const_null || r.is_const_null)
	{
		EvalValidityMask *ov = out.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) { ov->set_null(row); });
		return;
	}
	if (l.is_const && r.is_const)
	{
		if (batch.ActiveCount(ctx) == 0)
			return;
		const T res = eval_scalar_checked(l.const_val, r.const_val);
		T *op_ptr = out.data;
		EvalValidityMask *ov = out.validity;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = res;
			ov->set_valid(row);
		});
		return;
	}

	if (batch.IsDenseForArithmetic(ctx))
	{
		const uint16_t count = batch.physical_count;
		constexpr bool kSkipSafeRangeFor64BitMul = std::is_same_v<T, int64_t> && Op::kIsMul;
		if (!l.is_const && !r.is_const)
		{
			const bool in_place = (out.data == l.data) || (out.data == r.data);
			if (!(kSkipSafeRangeFor64BitMul && !in_place) &&
				YAAP_LIKELY(detail::IsSafeRangeCC(l.data, r.data, count, Op::kIsMul)))
			{
				PropagateBinaryNullsKnown(out.validity, l.validity, l.has_nulls, r.validity, r.has_nulls, count);
				using UncheckedOp = detail::UncheckedBinaryAdapter<Op>;
				if (out.data == l.data && out.data == r.data)
					detail::RunDenseBinInPlaceBoth<UncheckedOp, T>(out.data, count);
				else if (out.data == l.data)
					detail::RunDenseBinInPlaceL<UncheckedOp, T, T>(out.data, r.data, count);
				else if (out.data == r.data)
					detail::RunDenseBinInPlaceR<UncheckedOp, T, T>(l.data, out.data, count);
				else
					detail::RunDenseBinCC<UncheckedOp, T, T, T>(l.data, r.data, out.data, count);
				return;
			}
			if (!in_place)
			{
				PropagateBinaryNullsKnown(out.validity, l.validity, l.has_nulls, r.validity, r.has_nulls, count);
				const bool ov_flag = detail::Stage1CheckedCC<Op, T>(l.data, r.data, out.data, count);
				if (YAAP_UNLIKELY(ov_flag))
				{
					const T *lp = l.data;
					const T *rp = r.data;
					const EvalValidityMask *ov = out.validity;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (ov->row_is_valid(row))
							(void) eval_scalar_checked(lp[row], rp[row]);
					});
				}
				return;
			}
		}
		else if (!l.is_const)
		{
			const bool in_place = (out.data == l.data);
			if (!(kSkipSafeRangeFor64BitMul && !in_place) &&
				YAAP_LIKELY(detail::IsSafeRangeCR(l.data, r.const_val, count, Op::kIsMul)))
			{
				PropagateUnaryNullsKnown(out.validity, l.validity, l.has_nulls, count);
				using UncheckedOp = detail::UncheckedBinaryAdapter<Op>;
				if (in_place)
					detail::RunDenseBinCRInPlace<UncheckedOp, T, T>(out.data, r.const_val, count);
				else
					detail::RunDenseBinCR<UncheckedOp, T, T, T>(l.data, r.const_val, out.data, count);
				return;
			}
			if (!in_place)
			{
				PropagateUnaryNullsKnown(out.validity, l.validity, l.has_nulls, count);
				const bool ov_flag = detail::Stage1CheckedCR<Op, T>(l.data, r.const_val, out.data, count);
				if (YAAP_UNLIKELY(ov_flag))
				{
					const T *lp = l.data;
					const T rc = r.const_val;
					const EvalValidityMask *ov = out.validity;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (ov->row_is_valid(row))
							(void) eval_scalar_checked(lp[row], rc);
					});
				}
				return;
			}
		}
		else
		{
			const bool in_place = (out.data == r.data);
			if (!(kSkipSafeRangeFor64BitMul && !in_place) &&
				YAAP_LIKELY(detail::IsSafeRangeCR(r.data, l.const_val, count, Op::kIsMul)))
			{
				PropagateUnaryNullsKnown(out.validity, r.validity, r.has_nulls, count);
				using UncheckedOp = detail::UncheckedBinaryAdapter<Op>;
				if (in_place)
					detail::RunDenseBinRCInPlace<UncheckedOp, T, T>(l.const_val, out.data, count);
				else
					detail::RunDenseBinRC<UncheckedOp, T, T, T>(l.const_val, r.data, out.data, count);
				return;
			}
			if (!in_place)
			{
				PropagateUnaryNullsKnown(out.validity, r.validity, r.has_nulls, count);
				const bool ov_flag = detail::Stage1CheckedRC<Op, T>(l.const_val, r.data, out.data, count);
				if (YAAP_UNLIKELY(ov_flag))
				{
					const T lc = l.const_val;
					const T *rp = r.data;
					const EvalValidityMask *ov = out.validity;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						if (ov->row_is_valid(row))
							(void) eval_scalar_checked(lc, rp[row]);
					});
				}
				return;
			}
		}
	}

	const T *lp = l.data;
	const T *rp = r.data;
	const EvalValidityMask *lv = l.validity;
	const EvalValidityMask *rv = r.validity;
	const T lc = l.const_val;
	const T rc = r.const_val;
	T *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;

	if (!l.is_const && !r.is_const)
	{
		if (l.has_nulls && r.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (lv->row_is_null(row) || rv->row_is_null(row)) { ov->set_null(row); return; }
				op_ptr[row] = eval_scalar_checked(lp[row], rp[row]);
				ov->set_valid(row);
			});
		}
		else if (l.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (lv->row_is_null(row)) { ov->set_null(row); return; }
				op_ptr[row] = eval_scalar_checked(lp[row], rp[row]);
				ov->set_valid(row);
			});
		}
		else if (r.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (rv->row_is_null(row)) { ov->set_null(row); return; }
				op_ptr[row] = eval_scalar_checked(lp[row], rp[row]);
				ov->set_valid(row);
			});
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = eval_scalar_checked(lp[row], rp[row]);
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = eval_scalar_checked(lp[row], rp[row]);
				ov->set_valid(row);
			});
		}
		return;
	}

	if (!l.is_const)
	{
		if (l.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				if (lv->row_is_null(row)) { ov->set_null(row); return; }
				op_ptr[row] = eval_scalar_checked(lp[row], rc);
				ov->set_valid(row);
			});
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = eval_scalar_checked(lp[row], rc);
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = eval_scalar_checked(lp[row], rc);
				ov->set_valid(row);
			});
		}
		return;
	}

	if (r.has_nulls)
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (rv->row_is_null(row)) { ov->set_null(row); return; }
			op_ptr[row] = eval_scalar_checked(lc, rp[row]);
			ov->set_valid(row);
		});
	}
	else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
	{
		ov->set_all_valid();
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = eval_scalar_checked(lc, rp[row]);
		});
	}
	else
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = eval_scalar_checked(lc, rp[row]);
			ov->set_valid(row);
		});
	}
}

}  // namespace yaap::core::kernels
