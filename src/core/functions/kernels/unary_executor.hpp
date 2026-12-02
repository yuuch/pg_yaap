#pragma once

#include "functions/kernels/kernel_common.hpp"

#include <cstdint>
#include <type_traits>

namespace yaap::core::kernels {

namespace detail {

template <typename Op, typename In, typename Out>
inline void
RunDenseUnary(const In *__restrict in, Out *__restrict out, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		out[i] = static_cast<Out>(Op::Apply(in[i]));
}

template <typename Op, typename T>
inline void
RunDenseUnaryInPlace(T *__restrict io, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		io[i] = static_cast<T>(Op::Apply(io[i]));
}

template <typename CheckedOp, typename In>
inline uint8_t
ScanDenseUnaryOverflow(const In *__restrict in, uint16_t count) noexcept
{
	uint8_t any_ov = 0;
	for (uint16_t i = 0; i < count; ++i)
		any_ov |= static_cast<uint8_t>(CheckedOp::WillOverflow(in[i]));
	return any_ov;
}

template <typename CheckedOp>
struct UncheckedUnaryAdapter {
	static constexpr bool kCanThrow = false;

	template <typename In>
	static inline auto Apply(In v) noexcept
	{
		return CheckedOp::ApplyUnchecked(v);
	}
};

}  // namespace detail

template <typename Op, typename In, typename Out, typename... Args>
inline void
UnaryExecuteViews(EvalCtx &ctx,
				  EvalBatch &batch,
				  const InputView<In> &in,
				  const StepOperand &out_op,
				  Args &&...args)
{
	EvalBatchArena &arena = *batch.arena;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			EmitConstant<Out>(arena, out_op.slot, Out{}, true);
			return;
		}
		const Out res = static_cast<Out>(Op::Apply(in.const_val, args...));
		EmitConstant<Out>(arena, out_op.slot, res, false);
		return;
	}

	OutputView<Out> out = PrepareOutputView<Out>(arena, out_op);

	if (in.is_const)
	{
		EvalValidityMask *ov = out.validity;
		if (in.is_const_null)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { ov->set_null(row); });
			return;
		}
		if (batch.ActiveCount(ctx) == 0)
			return;
		const Out res = static_cast<Out>(Op::Apply(in.const_val, args...));
		Out *op_ptr = out.data;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = res;
			ov->set_valid(row);
		});
		return;
	}

	if constexpr (!Op::kCanThrow && sizeof...(Args) == 0)
	{
		if (batch.IsDenseForArithmetic(ctx))
		{
			const uint16_t count = batch.physical_count;
			PropagateUnaryNullsKnown(out.validity, in.validity, in.has_nulls, count);
			if constexpr (std::is_same_v<In, Out>)
			{
				if (in.data == out.data)
				{
					detail::RunDenseUnaryInPlace<Op, Out>(out.data, count);
					return;
				}
			}
			detail::RunDenseUnary<Op, In, Out>(in.data, out.data, count);
			return;
		}
	}

	const In *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	Out *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;
	if constexpr (!Op::kCanThrow)
	{
		if (in.has_nulls)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				const bool is_n = in_v->row_is_null(row);
				op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
				ov->set_row_null(row, is_n);
			});
		}
		else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			ov->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
			});
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
				ov->set_valid(row);
			});
		}
		return;
	}
	if (in.has_nulls)
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_v->row_is_null(row))
			{
				ov->set_null(row);
				return;
			}
			op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
			ov->set_valid(row);
		});
	}
	else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
	{
		ov->set_all_valid();
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
		});
	}
	else
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = static_cast<Out>(Op::Apply(ip[row], args...));
			ov->set_valid(row);
		});
	}
}

template <typename Op, typename In, typename Out, typename... Args>
inline void
UnaryExecute(EvalCtx &ctx,
			 EvalBatch &batch,
			 const StepOperand &in_op,
			 const StepOperand &out_op,
			 Args &&...args)
{
	EvalBatchArena &arena = *batch.arena;
	const InputView<In> in = ExtractInputView<In>(arena, in_op, batch.physical_count);
	UnaryExecuteViews<Op, In, Out>(ctx, batch, in, out_op, args...);
}

template <typename Op, typename In, typename Out, typename... Args>
inline void
UnaryExecuteChecked(EvalCtx &ctx,
					EvalBatch &batch,
					const StepOperand &in_op,
					const StepOperand &out_op,
					Args &&...args)
{
	EvalBatchArena &arena = *batch.arena;
	const InputView<In> in = ExtractInputView<In>(arena, in_op, batch.physical_count);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in.is_const)
	{
		if (in.is_const_null)
		{
			EmitConstant<Out>(arena, out_op.slot, Out{}, true);
			return;
		}
		if (YAAP_UNLIKELY(Op::WillOverflow(in.const_val, args...)))
			Op::ThrowOverflow();
		const Out res = static_cast<Out>(Op::ApplyUnchecked(in.const_val, args...));
		EmitConstant<Out>(arena, out_op.slot, res, false);
		return;
	}

	OutputView<Out> out = PrepareOutputView<Out>(arena, out_op);

	if (in.is_const)
	{
		EvalValidityMask *ov = out.validity;
		if (in.is_const_null)
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { ov->set_null(row); });
			return;
		}
		if (batch.ActiveCount(ctx) > 0 && YAAP_UNLIKELY(Op::WillOverflow(in.const_val, args...)))
			Op::ThrowOverflow();
		const Out res = static_cast<Out>(Op::ApplyUnchecked(in.const_val, args...));
		Out *op_ptr = out.data;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			op_ptr[row] = res;
			ov->set_valid(row);
		});
		return;
	}

	if constexpr (sizeof...(Args) == 0)
	{
		if (batch.IsDenseForArithmetic(ctx))
		{
			const uint16_t count = batch.physical_count;
			const uint8_t any_ov = detail::ScanDenseUnaryOverflow<Op, In>(in.data, count);
			if (YAAP_LIKELY(any_ov == 0))
			{
				PropagateUnaryNullsKnown(out.validity, in.validity, in.has_nulls, count);
				if constexpr (std::is_same_v<In, Out>)
				{
					if (in.data == out.data)
					{
						detail::RunDenseUnaryInPlace<detail::UncheckedUnaryAdapter<Op>, Out>(out.data, count);
						return;
					}
				}
				detail::RunDenseUnary<detail::UncheckedUnaryAdapter<Op>, In, Out>(in.data, out.data, count);
				return;
			}
		}
	}

	const In *ip = in.data;
	const EvalValidityMask *in_v = in.validity;
	Out *op_ptr = out.data;
	EvalValidityMask *ov = out.validity;
	if (in.has_nulls)
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (in_v->row_is_null(row))
			{
				ov->set_null(row);
				return;
			}
			const In v = ip[row];
			if (YAAP_UNLIKELY(Op::WillOverflow(v, args...)))
				Op::ThrowOverflow();
			op_ptr[row] = static_cast<Out>(Op::ApplyUnchecked(v, args...));
			ov->set_valid(row);
		});
	}
	else if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
	{
		ov->set_all_valid();
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			const In v = ip[row];
			if (YAAP_UNLIKELY(Op::WillOverflow(v, args...)))
				Op::ThrowOverflow();
			op_ptr[row] = static_cast<Out>(Op::ApplyUnchecked(v, args...));
		});
	}
	else
	{
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			const In v = ip[row];
			if (YAAP_UNLIKELY(Op::WillOverflow(v, args...)))
				Op::ThrowOverflow();
			op_ptr[row] = static_cast<Out>(Op::ApplyUnchecked(v, args...));
			ov->set_valid(row);
		});
	}
}

}  // namespace yaap::core::kernels
