#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "types/temporal_compare.hpp"
#include "types/varnumeric_compare.hpp"
#include "util/bitmask_util.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace yaap::core::kernels {

namespace {

inline bool
ReadBoolRow(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	return ReadIntFromOperandRow(arena, op, row) != 0;
}

struct BoolNotOp {
	static constexpr bool kCanThrow = false;
	template <typename T>
	static inline uint8_t Apply(T v) noexcept { return v == 0 ? 1u : 0u; }
};

template <typename In, typename Out>
inline void
ExecBoolNotTyped(EvalCtx &ctx, EvalBatch &batch, const StepOperand &in_op, const StepOperand &out_op)
{
	UnaryExecute<BoolNotOp, In, Out>(ctx, batch, in_op, out_op);
}

void
BoolNotFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	const PhysicalType in_bank = in_op.BankType();
	const PhysicalType out_bank = step.out.BankType();
	if (in_bank == PhysicalType::INT8 && out_bank == PhysicalType::INT8)
		ExecBoolNotTyped<uint8_t, uint8_t>(ctx, batch, in_op, step.out);
	else if (in_bank == PhysicalType::INT8 && out_bank == PhysicalType::INT32)
		ExecBoolNotTyped<uint8_t, int32_t>(ctx, batch, in_op, step.out);
	else if (in_bank == PhysicalType::INT32 && out_bank == PhysicalType::INT8)
		ExecBoolNotTyped<int32_t, uint8_t>(ctx, batch, in_op, step.out);
	else if (in_bank == PhysicalType::INT32 && out_bank == PhysicalType::INT32)
		ExecBoolNotTyped<int32_t, int32_t>(ctx, batch, in_op, step.out);
	else if (in_bank == PhysicalType::INT64 && out_bank == PhysicalType::INT8)
		ExecBoolNotTyped<int64_t, uint8_t>(ctx, batch, in_op, step.out);
	else if (in_bank == PhysicalType::INT8 && out_bank == PhysicalType::INT64)
		ExecBoolNotTyped<uint8_t, int64_t>(ctx, batch, in_op, step.out);
	else
		ExecBoolNotTyped<int64_t, int64_t>(ctx, batch, in_op, step.out);
}

template <typename Out, bool Invert>
inline void
RunDenseIsNull(const EvalValidityMask *in_v, Out *__restrict op, uint16_t count) noexcept
{
	const uint16_t nwords = (count + 63u) / 64u;
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint64_t word = in_v->words[w];
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(count - base));
		if (word == ~uint64_t{0})
		{
			const Out val = Invert ? Out{1} : Out{0};
			for (uint16_t bit = 0; bit < limit; ++bit)
				op[base + bit] = val;
			continue;
		}
		const uint64_t val_bits = Invert ? word : (~word);
		for (uint16_t bit = 0; bit < limit; ++bit)
			op[base + bit] = static_cast<Out>((val_bits >> bit) & uint64_t{1});
	}
}

template <typename Out, bool Invert>
inline void
RunDenseConstBool(Out *__restrict op, uint16_t count) noexcept
{
	const Out val = Invert ? Out{1} : Out{0};
	for (uint16_t i = 0; i < count; ++i)
		op[i] = val;
}

template <bool Invert>
void
IsNullFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		const bool is_null = arena.ConstantIsNull(in_op.slot);
		EmitBoolConstant(arena, step.out, Invert ? !is_null : is_null, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const PhysicalType out_bank = step.out.BankType();
	uint8_t *op8 = (out_bank == PhysicalType::INT8 || (out_bank != PhysicalType::INT32 && out_bank != PhysicalType::INT64))
		? arena.EnsureUInt8Slot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	auto write_res = [&](uint16_t row, bool val) {
		const uint8_t b = val ? 1u : 0u;
		if (op8 != nullptr) op8[row] = b;
		else if (op32 != nullptr) op32[row] = static_cast<int32_t>(b);
		else op64[row] = static_cast<int64_t>(b);
	};

	if (!in_const && batch.IsDenseForArithmetic(ctx))
	{
		if (!in_has)
		{
			if (op8 != nullptr) RunDenseConstBool<uint8_t, Invert>(op8, count);
			else if (op32 != nullptr) RunDenseConstBool<int32_t, Invert>(op32, count);
			else RunDenseConstBool<int64_t, Invert>(op64, count);
		}
		else
		{
			/* Read in_v BEFORE resetting out_v so out.slot == in.slot aliasing is safe. */
			if (op8 != nullptr) RunDenseIsNull<uint8_t, Invert>(in_v, op8, count);
			else if (op32 != nullptr) RunDenseIsNull<int32_t, Invert>(in_v, op32, count);
			else RunDenseIsNull<int64_t, Invert>(in_v, op64, count);
		}
		out_v->set_all_valid();
		return;
	}

	if (in_const)
	{
		const bool res = Invert ? !ic_null : ic_null;
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			out_v->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { write_res(row, res); });
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				write_res(row, res);
				out_v->set_valid(row);
			});
		}
		return;
	}

	if (!in_has)
	{
		const bool res = Invert;
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			out_v->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { write_res(row, res); });
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				write_res(row, res);
				out_v->set_valid(row);
			});
		}
		return;
	}

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool is_null = in_v->row_is_null(row);
		write_res(row, Invert ? !is_null : is_null);
		out_v->set_valid(row);
	});
}

template <bool Invert>
void
IsFalseFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		const bool ic_null = arena.ConstantIsNull(in_op.slot);
		const bool ic_val = !ic_null && ReadBoolRow(arena, in_op, 0);
		const bool res = Invert ? (ic_null || ic_val) : (!ic_null && !ic_val);
		EmitBoolConstant(arena, step.out, res, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, count);
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const PhysicalType out_bank = step.out.BankType();
	uint8_t *op8 = (out_bank == PhysicalType::INT8 || (out_bank != PhysicalType::INT32 && out_bank != PhysicalType::INT64))
		? arena.EnsureUInt8Slot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	auto write_res = [&](uint16_t row, bool val) {
		const uint8_t b = val ? 1u : 0u;
		if (op8 != nullptr) op8[row] = b;
		else if (op32 != nullptr) op32[row] = static_cast<int32_t>(b);
		else op64[row] = static_cast<int64_t>(b);
	};

	if (in_const)
	{
		const bool ic_null = arena.ConstantIsNull(in_op.slot);
		const bool ic_val = !ic_null && ReadBoolRow(arena, in_op, 0);
		const bool res = Invert ? (ic_null || ic_val) : (!ic_null && !ic_val);
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
		{
			out_v->set_all_valid();
			batch.ForEachActiveRow(ctx, [&](uint16_t row) { write_res(row, res); });
		}
		else
		{
			batch.ForEachActiveRow(ctx, [&](uint16_t row) {
				write_res(row, res);
				out_v->set_valid(row);
			});
		}
		return;
	}

	if (batch.IsDenseForArithmetic(ctx))
	{
		for (uint16_t row = 0; row < count; ++row)
		{
			const bool is_null = in_has && in_v->row_is_null(row);
			const bool bval = !is_null && ReadBoolRow(arena, in_op, row);
			write_res(row, Invert ? (is_null || bval) : (!is_null && !bval));
		}
		out_v->set_all_valid();
		return;
	}

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool is_null = in_has && in_v->row_is_null(row);
		const bool bval = !is_null && ReadBoolRow(arena, in_op, row);
		write_res(row, Invert ? (is_null || bval) : (!is_null && !bval));
		out_v->set_valid(row);
	});
}

template <typename In, typename Out>
inline void
RunDenseBoolAndNoNulls(const In *__restrict lp, const In *__restrict rp, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<Out>((lp[i] != 0) & (rp[i] != 0));
}

template <typename In, typename Out>
inline void
RunDenseBoolOrNoNulls(const In *__restrict lp, const In *__restrict rp, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<Out>((lp[i] | rp[i]) != 0);
}

template <typename T, bool IsOr, bool HasLNull, bool HasRNull>
inline void
RunDenseBool3Val(const T *__restrict lp,
				 const T *__restrict rp,
				 const EvalValidityMask *__restrict lv,
				 const EvalValidityMask *__restrict rv,
				 T *__restrict op,
				 EvalValidityMask *__restrict ov,
				 uint16_t count) noexcept
{
	if (count == 0)
	{
		ov->set_all_valid();
		return;
	}
	const uint16_t nwords = (count + 63u) / 64u;
	uint64_t missing = 0;
	for (uint16_t w = 0; w < nwords; ++w)
	{
		const uint16_t base = static_cast<uint16_t>(w * 64u);
		const uint16_t limit = std::min<uint16_t>(64u, static_cast<uint16_t>(count - base));
		const uint64_t l_valid_w = HasLNull ? lv->words[w] : ~uint64_t{0};
		const uint64_t r_valid_w = HasRNull ? rv->words[w] : ~uint64_t{0};
		uint64_t l_nz = 0;
		uint64_t r_nz = 0;
		if (limit == 64u)
		{
			alignas(64) uint8_t lb[64];
			alignas(64) uint8_t rb[64];
			for (int b = 0; b < 64; ++b)
			{
				lb[b] = static_cast<uint8_t>(lp[base + b] != 0);
				rb[b] = static_cast<uint8_t>(rp[base + b] != 0);
			}
			l_nz = bitmask_util::PackBoolBytes64(lb);
			r_nz = bitmask_util::PackBoolBytes64(rb);
		}
		else
		{
			for (uint16_t b = 0; b < limit; ++b)
			{
				if (lp[base + b] != 0)
					l_nz |= (uint64_t{1} << b);
				if (rp[base + b] != 0)
					r_nz |= (uint64_t{1} << b);
			}
		}
		const uint64_t l_true = l_valid_w & l_nz;
		const uint64_t r_true = r_valid_w & r_nz;
		const uint64_t l_false = l_valid_w & (~l_nz);
		const uint64_t r_false = r_valid_w & (~r_nz);
		const uint64_t out_true = IsOr ? (l_true | r_true) : (l_true & r_true);
		const uint64_t out_valid = IsOr
			? (out_true | (l_false & r_false))
			: (out_true | l_false | r_false);

		for (uint16_t b = 0; b < limit; ++b)
			op[base + b] = static_cast<T>((out_true >> b) & uint64_t{1});

		const uint64_t tail = (w + 1 == nwords) ? EvalValidityMask::tail_mask(count) : ~uint64_t{0};
		const uint64_t vw = out_valid | (~tail);
		ov->words[w] = vw;
		missing |= ~vw;
	}
	if (nwords < EvalValidityMask::kWordCount)
		std::memset(ov->words + nwords, 0xFF, (EvalValidityMask::kWordCount - nwords) * sizeof(uint64_t));
	ov->all_valid = (missing == 0);
}

template <bool IsOr>
void
ExecuteBoolAndOr(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	const bool l_cnull = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool r_cnull = r_const && arena.ConstantIsNull(rhs_op.slot);
	const bool l_cval = (l_const && !l_cnull) ? ReadBoolRow(arena, lhs_op, 0) : false;
	const bool r_cval = (r_const && !r_cnull) ? ReadBoolRow(arena, rhs_op, 0) : false;

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
	{
		const bool short_val = IsOr ? true : false;
		if ((l_const && !l_cnull && l_cval == short_val) ||
			(r_const && !r_cnull && r_cval == short_val))
		{
			EmitBoolConstant(arena, step.out, short_val, false);
			return;
		}
		if (l_const && r_const)
		{
			if (l_cnull || r_cnull)
				EmitBoolConstant(arena, step.out, false, true);
			else
				EmitBoolConstant(arena, step.out, !short_val, false);
			return;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	const uint16_t count = batch.physical_count;
	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, count);
	const PhysicalType l_bank = lhs_op.BankType();
	const PhysicalType r_bank = rhs_op.BankType();
	const PhysicalType out_bank = step.out.BankType();

	if (batch.IsDenseForArithmetic(ctx) && !l_const && !r_const &&
		l_bank == PhysicalType::INT8 && r_bank == PhysicalType::INT8 &&
		out_bank == PhysicalType::INT8 &&
		step.out.slot != lhs_op.slot && step.out.slot != rhs_op.slot)
	{
		const uint8_t *__restrict lp = arena.EnsureUInt8Slot(lhs_op.slot);
		const uint8_t *__restrict rp = arena.EnsureUInt8Slot(rhs_op.slot);
		uint8_t *__restrict op = arena.EnsureUInt8Slot(step.out.slot);
		if (!l_has && !r_has)
		{
			out_v->set_all_valid();
			if constexpr (IsOr)
				RunDenseBoolOrNoNulls(lp, rp, op, count);
			else
				RunDenseBoolAndNoNulls(lp, rp, op, count);
			return;
		}
		if (l_has && r_has)
			RunDenseBool3Val<uint8_t, IsOr, true, true>(lp, rp, l_v, r_v, op, out_v, count);
		else if (l_has)
			RunDenseBool3Val<uint8_t, IsOr, true, false>(lp, rp, l_v, r_v, op, out_v, count);
		else
			RunDenseBool3Val<uint8_t, IsOr, false, true>(lp, rp, l_v, r_v, op, out_v, count);
		return;
	}

	uint8_t *op8 = (out_bank == PhysicalType::INT8 || (out_bank != PhysicalType::INT32 && out_bank != PhysicalType::INT64))
		? arena.EnsureUInt8Slot(step.out.slot) : nullptr;
	int32_t *op32 = (out_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (out_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;
	const uint8_t *lp8 = (!l_const && l_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(lhs_op.slot) : nullptr;
	const int32_t *lp32 = (!l_const && l_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(lhs_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && l_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(lhs_op.slot) : nullptr;
	const uint8_t *rp8 = (!r_const && r_bank == PhysicalType::INT8) ? arena.EnsureUInt8Slot(rhs_op.slot) : nullptr;
	const int32_t *rp32 = (!r_const && r_bank == PhysicalType::INT32) ? arena.EnsureInt32Slot(rhs_op.slot) : nullptr;
	const int64_t *rp64 = (!r_const && r_bank == PhysicalType::INT64) ? arena.EnsureInt64Slot(rhs_op.slot) : nullptr;

	auto write_res = [&](uint16_t row, uint8_t val) {
		if (op8 != nullptr) op8[row] = val;
		else if (op32 != nullptr) op32[row] = static_cast<int32_t>(val);
		else op64[row] = static_cast<int64_t>(val);
	};

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? l_cnull : (l_has && l_v->row_is_null(row));
		const bool rn = r_const ? r_cnull : (r_has && r_v->row_is_null(row));
		const bool lv = !ln && (l_const ? l_cval
			: (lp8 != nullptr ? lp8[row] != 0
			   : (lp32 != nullptr ? lp32[row] != 0
			      : (lp64 != nullptr ? lp64[row] != 0 : ReadBoolRow(arena, lhs_op, row)))));
		const bool rv = !rn && (r_const ? r_cval
			: (rp8 != nullptr ? rp8[row] != 0
			   : (rp32 != nullptr ? rp32[row] != 0
			      : (rp64 != nullptr ? rp64[row] != 0 : ReadBoolRow(arena, rhs_op, row)))));
		if constexpr (IsOr)
		{
			if (lv || rv)
			{
				write_res(row, 1);
				out_v->set_valid(row);
			}
			else if (ln || rn)
			{
				out_v->set_null(row);
			}
			else
			{
				write_res(row, 0);
				out_v->set_valid(row);
			}
		}
		else
		{
			if ((!ln && !lv) || (!rn && !rv))
			{
				write_res(row, 0);
				out_v->set_valid(row);
			}
			else if (ln || rn)
			{
				out_v->set_null(row);
			}
			else
			{
				write_res(row, 1);
				out_v->set_valid(row);
			}
		}
	});
}

inline NumericWideInt
ReadWideRowOrConst(EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.BankType() == PhysicalType::INT128)
	{
		return arena.IsConstant(op.slot)
			? arena.ConstantInt128(op.slot)
			: arena.TryInt128Slot(op.slot)[row];
	}
	/* A 64-bit-bank DECIMAL keeps the meaning of -Infinity / Infinity / NaN. */
	return DecimalOperandWiden(op, ReadIntFromOperandRow(arena, op, row));
}

inline double
ReadDoubleRowOrConst(EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.BankType() == PhysicalType::FLOAT32)
	{
		return arena.IsConstant(op.slot)
			? static_cast<double>(arena.ConstantFloat32(op.slot))
			: static_cast<double>(arena.TryFloat32Slot(op.slot)[row]);
	}
	return arena.IsConstant(op.slot)
		? arena.ConstantDouble(op.slot)
		: arena.TryDoubleSlot(op.slot)[row];
}

inline float
ReadFloat32RowOrConst(EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (op.BankType() == PhysicalType::FLOAT32)
	{
		return arena.IsConstant(op.slot)
			? arena.ConstantFloat32(op.slot)
			: arena.TryFloat32Slot(op.slot)[row];
	}
	return static_cast<float>(ReadDoubleRowOrConst(arena, op, row));
}

inline bool
EqualRowValues(EvalBatchArena &arena,
			   const EvalBatch &batch,
			   const StepOperand &lhs_op,
			   const StepOperand &rhs_op,
			   uint16_t row)
{
	const PhysicalType lbank = lhs_op.BankType();
	if (lhs_op.type.id == LogicalTypeId::DECIMAL || rhs_op.type.id == LogicalTypeId::DECIMAL)
	{
		const NumericWideInt lw = ReadWideRowOrConst(arena, lhs_op, row);
		const NumericWideInt rw = ReadWideRowOrConst(arena, rhs_op, row);
		return CompareScaledDecimalWide(lw, lhs_op.type.scale, rw, rhs_op.type.scale) == 0;
	}
	switch (lbank)
	{
		case PhysicalType::INT8:
		case PhysicalType::INT16:
		case PhysicalType::INT32:
		case PhysicalType::UINT32:
		case PhysicalType::INT64:
			return ReadIntFromOperandRow(arena, lhs_op, row) == ReadIntFromOperandRow(arena, rhs_op, row);
		case PhysicalType::INT128:
			return ReadWideRowOrConst(arena, lhs_op, row) == ReadWideRowOrConst(arena, rhs_op, row);
		case PhysicalType::FLOAT32:
			if (rhs_op.BankType() == PhysicalType::FLOAT32)
				return CompareFloatPg(ReadFloat32RowOrConst(arena, lhs_op, row),
									  ReadFloat32RowOrConst(arena, rhs_op, row)) == 0;
			return CompareDoublePg(ReadDoubleRowOrConst(arena, lhs_op, row),
								   ReadDoubleRowOrConst(arena, rhs_op, row)) == 0;
		case PhysicalType::FLOAT64:
			return CompareDoublePg(ReadDoubleRowOrConst(arena, lhs_op, row),
								   ReadDoubleRowOrConst(arena, rhs_op, row)) == 0;
		case PhysicalType::STRING:
		{
			const EvalStringRef lref = arena.IsConstant(lhs_op.slot)
				? arena.ConstantString(lhs_op.slot)
				: arena.EnsureStringSlot(lhs_op.slot)[row];
			const EvalStringRef rref = arena.IsConstant(rhs_op.slot)
				? arena.ConstantString(rhs_op.slot)
				: arena.EnsureStringSlot(rhs_op.slot)[row];
			const char *lp = batch.GetStringPtr(lref);
			const char *rp = batch.GetStringPtr(rref);
			if (lhs_op.type.id == LogicalTypeId::VARNUMERIC || rhs_op.type.id == LogicalTypeId::VARNUMERIC)
				return CompareVarNumericBytes(lp, lref.len, rp, rref.len) == 0;
			if (lhs_op.type.id == LogicalTypeId::INTERVAL || rhs_op.type.id == LogicalTypeId::INTERVAL)
				return CompareIntervalBytes(lp, lref.len, rp, rref.len) == 0;
			if (lhs_op.type.id == LogicalTypeId::TIMETZ || rhs_op.type.id == LogicalTypeId::TIMETZ)
				return CompareTimetzBytes(lp, lref.len, rp, rref.len) == 0;
			const uint32_t ll = lhs_op.type.TrimsTrailingSpaces()
				? TrimTrailingSpacesLen(lp, lref.len)
				: lref.len;
			const uint32_t rl = rhs_op.type.TrimsTrailingSpaces()
				? TrimTrailingSpacesLen(rp, rref.len)
				: rref.len;
			const uint32_t coll_tag = (lhs_op.type.collation_tag != 0)
				? lhs_op.type.collation_tag
				: rhs_op.type.collation_tag;
			if ((!lhs_op.type.SupportsByteHashEq() || !rhs_op.type.SupportsByteHashEq()) &&
				coll_tag != 0)
			{
				if (const HostRuntimeBridge *bridge = GetHostRuntimeBridge())
					return bridge->CompareTextCollation(lp, ll, rp, rl, coll_tag) == 0;
			}
			return ll == rl && (ll == 0 || std::memcmp(lp, rp, ll) == 0);
		}
		default:
			return false;
	}
}

inline void
CopySingleOperandRowToOut(EvalBatchArena &arena,
						  const EvalBatch &batch,
						  const StepOperand &src,
						  const StepOperand &dst,
						  uint16_t row)
{
	const bool s_const = arena.IsConstant(src.slot);
	switch (dst.BankType())
	{
		case PhysicalType::INT8:
			arena.EnsureUInt8Slot(dst.slot)[row] =
				static_cast<uint8_t>(ReadIntFromOperandRow(arena, src, row));
			break;
		case PhysicalType::INT16:
			arena.EnsureInt16Slot(dst.slot)[row] =
				static_cast<int16_t>(ReadIntFromOperandRow(arena, src, row));
			break;
		case PhysicalType::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] =
				static_cast<int32_t>(ReadIntFromOperandRow(arena, src, row));
			break;
		case PhysicalType::UINT32:
			arena.EnsureUInt32Slot(dst.slot)[row] =
				static_cast<uint32_t>(ReadIntFromOperandRow(arena, src, row));
			break;
		case PhysicalType::INT64:
			arena.EnsureInt64Slot(dst.slot)[row] = ReadIntFromOperandRow(arena, src, row);
			break;
		case PhysicalType::INT128:
			arena.EnsureInt128Slot(dst.slot)[row] = ReadWideRowOrConst(arena, src, row);
			break;
		case PhysicalType::FLOAT32:
			arena.EnsureFloat32Slot(dst.slot)[row] = ReadFloat32RowOrConst(arena, src, row);
			break;
		case PhysicalType::FLOAT64:
			arena.EnsureDoubleSlot(dst.slot)[row] = ReadDoubleRowOrConst(arena, src, row);
			break;
		case PhysicalType::STRING:
		{
			arena.ShareStringBuffers(dst.slot, src.slot);
			const EvalStringRef ref = s_const
				? arena.ConstantString(src.slot)
				: arena.ReadFlatTypedSlot<EvalStringRef>(src.slot, batch.physical_count)[row];
			arena.EnsureStringSlot(dst.slot)[row] = ref;
			break;
		}
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported CopySingleOperandRowToOut bank");
	}
}

void
NullIfFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &lhs_op = program.GetArg(step, 0);
	const StepOperand &rhs_op = program.GetArg(step, 1);
	const bool l_const = arena.IsConstant(lhs_op.slot);
	const bool r_const = arena.IsConstant(rhs_op.slot);
	/* The output is the left operand or NULL: it has the left operand's property. */
	const bool l_may = DecimalOperandMayHaveSpecial(ctx, arena, lhs_op);

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) ||
			(!arena.ConstantIsNull(rhs_op.slot) && EqualRowValues(arena, batch, lhs_op, rhs_op, 0)))
		{
			arena.SetNullConstant(step.out.slot, step.out.BankType());
			arena.SetDecimalMayHaveSpecial(step.out.slot, false);
			return;
		}
		if (lhs_op.BankType() == step.out.BankType())
		{
			arena.CopyConstantSlot(step.out.slot, lhs_op.slot);
			return;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);
	arena.SetDecimalMayHaveSpecial(step.out.slot, l_may);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *l_v = l_const ? nullptr : arena.TryValiditySlot(lhs_op.slot);
	const EvalValidityMask *r_v = r_const ? nullptr : arena.TryValiditySlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_v, batch.physical_count);
	const bool r_has = !r_const && ColumnHasNulls(r_v, batch.physical_count);
	const bool lc_null = l_const && arena.ConstantIsNull(lhs_op.slot);
	const bool rc_null = r_const && arena.ConstantIsNull(rhs_op.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? lc_null : (l_has && l_v->row_is_null(row));
		if (ln)
		{
			out_v->set_null(row);
			return;
		}
		const bool rn = r_const ? rc_null : (r_has && r_v->row_is_null(row));
		if (!rn && EqualRowValues(arena, batch, lhs_op, rhs_op, row))
		{
			out_v->set_null(row);
			return;
		}
		CopySingleOperandRowToOut(arena, batch, lhs_op, step.out, row);
		out_v->set_valid(row);
	});
}

void
CoalesceFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	arena.ClearConstant(step.out.slot);

	struct ArgMeta {
		const StepOperand *op = nullptr;
		const EvalValidityMask *validity = nullptr;
		bool is_const = false;
		bool const_null = false;
		bool has_nulls = false;
	};
	ArgMeta inline_metas[kSigMaxInlineArgs]{};
	std::vector<ArgMeta> extra_metas;
	ArgMeta *metas = inline_metas;
	if (step.n_args > kSigMaxInlineArgs)
	{
		extra_metas.resize(step.n_args);
		metas = extra_metas.data();
	}

	for (uint8_t i = 0; i < step.n_args; ++i)
	{
		const StepOperand &op = program.GetArg(step, i);
		ArgMeta &m = metas[i];
		m.op = &op;
		m.is_const = arena.IsConstant(op.slot);
		if (m.is_const)
		{
			m.const_null = arena.ConstantIsNull(op.slot);
		}
		else
		{
			EnsureMaterializedFlat(arena, op);
			m.validity = arena.TryValiditySlot(op.slot);
			m.has_nulls = ColumnHasNulls(m.validity, batch.physical_count);
		}
	}

	/* Every output value is the value of one of the arguments. */
	bool any_may = false;
	for (uint8_t i = 0; i < step.n_args; ++i)
		any_may |= DecimalOperandMayHaveSpecial(ctx, arena, *metas[i].op);
	arena.SetDecimalMayHaveSpecial(step.out.slot, any_may);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		for (uint8_t i = 0; i < step.n_args; ++i)
		{
			const ArgMeta &m = metas[i];
			const bool is_null = m.is_const ? m.const_null : (m.has_nulls && m.validity->row_is_null(row));
			if (!is_null)
			{
				CopySingleOperandRowToOut(arena, batch, *m.op, step.out, row);
				out_v->set_valid(row);
				return;
			}
		}
		out_v->set_null(row);
	});
}

void
MinMaxFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	arena.ClearConstant(step.out.slot);
	if (step.n_args == 0)
	{
		EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_v->set_null(row); });
		return;
	}

	struct ArgMeta {
		const StepOperand *op = nullptr;
		const EvalValidityMask *validity = nullptr;
		const EvalStringRef *str_col = nullptr;
		bool is_const = false;
		bool const_null = false;
		bool has_nulls = false;
	};
	ArgMeta inline_metas[kSigMaxInlineArgs]{};
	std::vector<ArgMeta> extra_metas;
	ArgMeta *metas = inline_metas;
	if (step.n_args > kSigMaxInlineArgs)
	{
		extra_metas.resize(step.n_args);
		metas = extra_metas.data();
	}

	const PhysicalType bank = step.out.BankType();
	bool any_may = false;
	for (uint8_t i = 0; i < step.n_args; ++i)
	{
		const StepOperand &op = program.GetArg(step, i);
		ArgMeta &m = metas[i];
		m.op = &op;
		m.is_const = arena.IsConstant(op.slot);
		if (m.is_const)
		{
			m.const_null = arena.ConstantIsNull(op.slot);
		}
		else
		{
			EnsureMaterializedFlat(arena, op);
			m.validity = arena.TryValiditySlot(op.slot);
			m.has_nulls = ColumnHasNulls(m.validity, batch.physical_count);
			if (bank == PhysicalType::STRING)
				m.str_col = arena.EnsureStringSlot(op.slot);
		}
		any_may |= DecimalOperandMayHaveSpecial(ctx, arena, op);
	}
	arena.SetDecimalMayHaveSpecial(step.out.slot, any_may);

	const bool is_least = (step.bind_data.sub_op != 0);
	const bool trim_spaces = ((step.bind_data.flags & 0x1u) != 0);
	const bool use_collation = ((step.bind_data.flags & 0x2u) != 0);
	const bool is_interval = ((step.bind_data.flags & 0x4u) != 0);
	const bool is_timetz = ((step.bind_data.flags & 0x8u) != 0);
	const bool is_varnumeric = ((step.bind_data.flags & 0x10u) != 0) ||
		(step.out.type.id == LogicalTypeId::VARNUMERIC);
	const uint32_t coll_tag = static_cast<uint32_t>(step.bind_data.i64);
	const HostRuntimeBridge *bridge = use_collation ? GetHostRuntimeBridge() : nullptr;

	auto cmp_rows = [&](uint8_t a_idx, uint8_t b_idx, uint16_t row) -> int {
		const StepOperand &aop = *metas[a_idx].op;
		const StepOperand &bop = *metas[b_idx].op;
		switch (bank)
		{
			case PhysicalType::INT8:
			{
				if (aop.type.id == LogicalTypeId::TINYINT && bop.type.id == LogicalTypeId::TINYINT)
				{
					const int8_t av = static_cast<int8_t>(ReadIntFromOperandRow(arena, aop, row));
					const int8_t bv = static_cast<int8_t>(ReadIntFromOperandRow(arena, bop, row));
					return (av < bv) ? -1 : (av > bv ? 1 : 0);
				}
				const uint8_t av = static_cast<uint8_t>(ReadIntFromOperandRow(arena, aop, row));
				const uint8_t bv = static_cast<uint8_t>(ReadIntFromOperandRow(arena, bop, row));
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::INT16:
			{
				const int16_t av = static_cast<int16_t>(ReadIntFromOperandRow(arena, aop, row));
				const int16_t bv = static_cast<int16_t>(ReadIntFromOperandRow(arena, bop, row));
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::INT32:
			{
				const int32_t av = static_cast<int32_t>(ReadIntFromOperandRow(arena, aop, row));
				const int32_t bv = static_cast<int32_t>(ReadIntFromOperandRow(arena, bop, row));
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::UINT32:
			{
				const uint32_t av = static_cast<uint32_t>(ReadIntFromOperandRow(arena, aop, row));
				const uint32_t bv = static_cast<uint32_t>(ReadIntFromOperandRow(arena, bop, row));
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::INT64:
			{
				const int64_t av = ReadIntFromOperandRow(arena, aop, row);
				const int64_t bv = ReadIntFromOperandRow(arena, bop, row);
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::INT128:
			{
				const NumericWideInt av = ReadWideRowOrConst(arena, aop, row);
				const NumericWideInt bv = ReadWideRowOrConst(arena, bop, row);
				return (av < bv) ? -1 : (av > bv ? 1 : 0);
			}
			case PhysicalType::FLOAT32:
				return CompareFloatPg(ReadFloat32RowOrConst(arena, aop, row),
									  ReadFloat32RowOrConst(arena, bop, row));
			case PhysicalType::FLOAT64:
				return CompareDoublePg(ReadDoubleRowOrConst(arena, aop, row),
									   ReadDoubleRowOrConst(arena, bop, row));
			case PhysicalType::STRING:
			{
				const EvalStringRef aref = metas[a_idx].is_const
					? arena.ConstantString(aop.slot)
					: metas[a_idx].str_col[row];
				const EvalStringRef bref = metas[b_idx].is_const
					? arena.ConstantString(bop.slot)
					: metas[b_idx].str_col[row];
				const char *ap = batch.GetStringPtr(aref);
				const char *bp = batch.GetStringPtr(bref);
				if (is_interval)
					return CompareIntervalBytes(ap, aref.len, bp, bref.len);
				if (is_timetz)
					return CompareTimetzBytes(ap, aref.len, bp, bref.len);
				if (is_varnumeric)
					return CompareVarNumericBytes(ap, aref.len, bp, bref.len);
				const uint32_t alen = trim_spaces ? TrimTrailingSpacesLen(ap, aref.len) : aref.len;
				const uint32_t blen = trim_spaces ? TrimTrailingSpacesLen(bp, bref.len) : bref.len;
				if (use_collation)
				{
					if (bridge == nullptr)
						throw CoreEvalError(CoreErrorCode::INTERNAL,
											"host runtime bridge not registered for collated min/max");
					return bridge->CompareTextCollation(ap, alen, bp, blen, coll_tag);
				}
				const uint32_t mlen = std::min(alen, blen);
				const int c = mlen > 0 ? std::memcmp(ap, bp, mlen) : 0;
				if (c != 0)
					return c < 0 ? -1 : 1;
				return (alen < blen) ? -1 : (alen > blen ? 1 : 0);
			}
			default:
				throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported MinMaxFn bank");
		}
	};

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		int best = -1;
		for (uint8_t i = 0; i < step.n_args; ++i)
		{
			const ArgMeta &m = metas[i];
			const bool is_null = m.is_const ? m.const_null : (m.has_nulls && m.validity->row_is_null(row));
			if (is_null)
				continue;
			if (best < 0)
			{
				best = static_cast<int>(i);
				continue;
			}
			const int cmp = cmp_rows(i, static_cast<uint8_t>(best), row);
			if (is_least ? (cmp < 0) : (cmp > 0))
				best = static_cast<int>(i);
		}
		if (best < 0)
		{
			out_v->set_null(row);
			return;
		}
		CopySingleOperandRowToOut(arena, batch, *metas[best].op, step.out, row);
		out_v->set_valid(row);
	});
}

void
CopySlotFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	const bool in_may = DecimalOperandMayHaveSpecial(ctx, arena, in_op);
	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && in_const)
	{
		if (in_op.BankType() == step.out.BankType())
		{
			arena.CopyConstantSlot(step.out.slot, in_op.slot);
			return;
		}
		if (arena.ConstantIsNull(in_op.slot))
		{
			arena.SetNullConstant(step.out.slot, step.out.BankType());
			arena.SetDecimalMayHaveSpecial(step.out.slot, false);
			return;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);
	arena.SetDecimalMayHaveSpecial(step.out.slot, in_may);

	EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
	const EvalValidityMask *in_v = in_const ? nullptr : arena.TryValiditySlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_v, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_v->row_is_null(row)))
		{
			out_v->set_null(row);
			return;
		}
		CopySingleOperandRowToOut(arena, batch, in_op, step.out, row);
		out_v->set_valid(row);
	});
}

template <bool Invert>
uint16_t
IsNullSelectFn(EvalCtx &ctx,
			   EvalBatch &batch,
			   const SerializedExprStep &step,
			   const ExprProgram &program,
			   uint16_t *out_sel)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	if (arena.IsConstant(in_op.slot))
	{
		const bool is_null = arena.ConstantIsNull(in_op.slot);
		const bool res = Invert ? !is_null : is_null;
		return res ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;
	}

	EnsureMaterializedFlat(arena, in_op);
	const uint16_t count = batch.physical_count;
	const EvalValidityMask *in_v = arena.TryValiditySlot(in_op.slot);
	if (!ColumnHasNulls(in_v, count))
		return Invert ? CopyActiveRowsForSelect(ctx, batch, out_sel) : 0;

	uint16_t out_n = 0;
	if (batch.IsDenseFlat(ctx))
	{
		for (uint16_t base = 0, w = 0; base < count; base += 64u, ++w)
		{
			const uint16_t lim = std::min<uint16_t>(64u, static_cast<uint16_t>(count - base));
			const uint64_t mask = Invert ? in_v->words[w] : ~in_v->words[w];
			bitmask_util::ExtractMask64ToSel(mask, base, lim, out_sel, out_n);
		}
		return out_n;
	}
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (Invert ? in_v->row_is_valid(row) : in_v->row_is_null(row))
			out_sel[out_n++] = row;
	});
	return out_n;
}

}  // namespace

void
RegisterControlKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kStrictProps{
		true, true, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kNullAwareProps{
		true, false, false, true, false, kFuncEnvDepNone, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kBoolAnd, "ctrl.bool_and", ExecuteBoolAndOr<false>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kBoolOr, "ctrl.bool_or", ExecuteBoolAndOr<true>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kBoolNot, "ctrl.bool_not", BoolNotFn, kStrictProps);
	reg.RegisterKernel(NativeKernelId::kIsNull, "ctrl.is_null", IsNullFn<false>, kNullAwareProps,
					   IsNullSelectFn<false>);
	reg.RegisterKernel(NativeKernelId::kIsNotNull, "ctrl.is_not_null", IsNullFn<true>, kNullAwareProps,
					   IsNullSelectFn<true>);
	reg.RegisterKernel(NativeKernelId::kIsFalse, "ctrl.is_false", IsFalseFn<false>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kIsNotFalse, "ctrl.is_not_false", IsFalseFn<true>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kNullIf, "ctrl.nullif", NullIfFn, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kCoalesce, "ctrl.coalesce", CoalesceFn, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kMinMax, "ctrl.min_max", MinMaxFn, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kCopySlot, "ctrl.copy_slot", CopySlotFn, kStrictProps);

	reg.RegisterOverload("and", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kBoolAnd);
	reg.RegisterOverload("or", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN,
						 NativeKernelId::kBoolOr);
	reg.RegisterOverload("not", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, NativeKernelId::kBoolNot);
	reg.RegisterOverload("is_null", {LogicalTypeId::INVALID}, LogicalTypeId::BOOLEAN, NativeKernelId::kIsNull);
	reg.RegisterOverload("is_not_null", {LogicalTypeId::INVALID}, LogicalTypeId::BOOLEAN, NativeKernelId::kIsNotNull);
	reg.RegisterOverload("is_false", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, NativeKernelId::kIsFalse);
	reg.RegisterOverload("is_not_false", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, NativeKernelId::kIsNotFalse);
}

}  // namespace yaap::core::kernels
