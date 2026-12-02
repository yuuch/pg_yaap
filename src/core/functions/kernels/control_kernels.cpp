#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/unary_executor.hpp"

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

void
BoolNotFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	const StepOperand &in_op = program.GetArg(step, 0);
	if (in_op.bank == BatchVectorBank::INT32 && step.out.bank == BatchVectorBank::INT32)
		UnaryExecute<BoolNotOp, int32_t, int32_t>(ctx, batch, in_op, step.out);
	else if (in_op.bank == BatchVectorBank::INT32 && step.out.bank == BatchVectorBank::INT64)
		UnaryExecute<BoolNotOp, int32_t, int64_t>(ctx, batch, in_op, step.out);
	else if (in_op.bank == BatchVectorBank::INT64 && step.out.bank == BatchVectorBank::INT32)
		UnaryExecute<BoolNotOp, int64_t, int32_t>(ctx, batch, in_op, step.out);
	else
		UnaryExecute<BoolNotOp, int64_t, int64_t>(ctx, batch, in_op, step.out);
}

template <typename Out, bool Invert>
inline void
RunDenseIsNull(const uint8_t *__restrict in_n, Out *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
	{
		const uint8_t nz = static_cast<uint8_t>(in_n[i] != 0);
		if constexpr (Invert)
			op[i] = static_cast<Out>(nz ^ 1u);
		else
			op[i] = static_cast<Out>(nz);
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

	if (ctx.active_rows_override == nullptr && in_const)
	{
		const bool is_null = arena.ConstantIsNull(in_op.slot);
		EmitBoolConstant(arena, step.out, Invert ? !is_null : is_null, false);
		return;
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	const uint16_t count = batch.physical_count;
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	if (!in_const && batch.IsDenseForArithmetic(ctx))
	{
		if (!in_has)
		{
			if (op32 != nullptr) RunDenseConstBool<int32_t, Invert>(op32, count);
			else RunDenseConstBool<int64_t, Invert>(op64, count);
		}
		else
		{
			if (op32 != nullptr) RunDenseIsNull<int32_t, Invert>(in_nulls, op32, count);
			else RunDenseIsNull<int64_t, Invert>(in_nulls, op64, count);
		}
		std::memset(out_nulls, 0, count);
		return;
	}

	if (in_const)
	{
		const int64_t res = (Invert ? !ic_null : ic_null) ? 1 : 0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (op32 != nullptr) op32[row] = static_cast<int32_t>(res);
			else op64[row] = res;
			out_nulls[row] = 0;
		});
		return;
	}

	if (!in_has)
	{
		const int64_t res = Invert ? 1 : 0;
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (op32 != nullptr) op32[row] = static_cast<int32_t>(res);
			else op64[row] = res;
			out_nulls[row] = 0;
		});
		return;
	}

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool is_null = (in_nulls[row] != 0);
		const int64_t res = (Invert ? !is_null : is_null) ? 1 : 0;
		if (op32 != nullptr) op32[row] = static_cast<int32_t>(res);
		else op64[row] = res;
		out_nulls[row] = 0;
	});
}

template <typename In>
inline void
RunDenseBoolAndNoNulls(const In *__restrict lp, const In *__restrict rp, int32_t *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<int32_t>((lp[i] != 0) & (rp[i] != 0));
}

template <typename In>
inline void
RunDenseBoolOrNoNulls(const In *__restrict lp, const In *__restrict rp, int32_t *__restrict op, uint16_t count) noexcept
{
	for (uint16_t i = 0; i < count; ++i)
		op[i] = static_cast<int32_t>((lp[i] | rp[i]) != 0);
}

template <bool IsOr, bool HasLNull, bool HasRNull>
inline void
RunDenseBool3Val(const int32_t *__restrict lp,
			   const int32_t *__restrict rp,
			   const uint8_t *__restrict ln,
			   const uint8_t *__restrict rn,
			   int32_t *__restrict op,
			   uint8_t *__restrict on,
			   uint16_t count) noexcept
{
	if constexpr (IsOr)
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint8_t lnull = HasLNull ? static_cast<uint8_t>(ln[i] != 0) : 0u;
			const uint8_t rnull = HasRNull ? static_cast<uint8_t>(rn[i] != 0) : 0u;
			const uint8_t l_true = (lnull ^ 1u) & static_cast<uint8_t>(lp[i] != 0);
			const uint8_t r_true = (rnull ^ 1u) & static_cast<uint8_t>(rp[i] != 0);
			const uint8_t any_true = l_true | r_true;
			const uint8_t both_false = (lnull ^ 1u) & (rnull ^ 1u) &
				static_cast<uint8_t>(lp[i] == 0) & static_cast<uint8_t>(rp[i] == 0);
			op[i] = static_cast<int32_t>(any_true);
			on[i] = static_cast<uint8_t>((any_true | both_false) ^ 1u);
		}
	}
	else
	{
		for (uint16_t i = 0; i < count; ++i)
		{
			const uint8_t lnull = HasLNull ? static_cast<uint8_t>(ln[i] != 0) : 0u;
			const uint8_t rnull = HasRNull ? static_cast<uint8_t>(rn[i] != 0) : 0u;
			const uint8_t l_false = (lnull ^ 1u) & static_cast<uint8_t>(lp[i] == 0);
			const uint8_t r_false = (rnull ^ 1u) & static_cast<uint8_t>(rp[i] == 0);
			const uint8_t both_true = (lnull ^ 1u) & (rnull ^ 1u) &
				static_cast<uint8_t>(lp[i] != 0) & static_cast<uint8_t>(rp[i] != 0);
			op[i] = static_cast<int32_t>(both_true);
			on[i] = static_cast<uint8_t>((l_false | r_false | both_true) ^ 1u);
		}
	}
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

	if (ctx.active_rows_override == nullptr)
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
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	if (!l_const) EnsureMaterializedFlat(arena, lhs_op);
	if (!r_const) EnsureMaterializedFlat(arena, rhs_op);

	const uint16_t count = batch.physical_count;
	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *l_nulls = l_const ? nullptr : arena.TryNullsSlot(lhs_op.slot);
	const uint8_t *r_nulls = r_const ? nullptr : arena.TryNullsSlot(rhs_op.slot);
	const bool l_has = !l_const && ColumnHasNulls(l_nulls, count);
	const bool r_has = !r_const && ColumnHasNulls(r_nulls, count);

	if (batch.IsDenseForArithmetic(ctx) && !l_const && !r_const &&
		lhs_op.bank == BatchVectorBank::INT32 && rhs_op.bank == BatchVectorBank::INT32 &&
		step.out.bank == BatchVectorBank::INT32 &&
		step.out.slot != lhs_op.slot && step.out.slot != rhs_op.slot)
	{
		const int32_t *__restrict lp = arena.EnsureInt32Slot(lhs_op.slot);
		const int32_t *__restrict rp = arena.EnsureInt32Slot(rhs_op.slot);
		int32_t *__restrict op = arena.EnsureInt32Slot(step.out.slot);
		if (!l_has && !r_has)
		{
			std::memset(out_nulls, 0, count);
			if constexpr (IsOr)
				RunDenseBoolOrNoNulls(lp, rp, op, count);
			else
				RunDenseBoolAndNoNulls(lp, rp, op, count);
			return;
		}
		if (l_has && r_has)
			RunDenseBool3Val<IsOr, true, true>(lp, rp, l_nulls, r_nulls, op, out_nulls, count);
		else if (l_has)
			RunDenseBool3Val<IsOr, true, false>(lp, rp, l_nulls, r_nulls, op, out_nulls, count);
		else
			RunDenseBool3Val<IsOr, false, true>(lp, rp, l_nulls, r_nulls, op, out_nulls, count);
		return;
	}

	const int32_t *lp32 = (!l_const && lhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(lhs_op.slot) : nullptr;
	const int64_t *lp64 = (!l_const && lhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(lhs_op.slot) : nullptr;
	const int32_t *rp32 = (!r_const && rhs_op.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(rhs_op.slot) : nullptr;
	const int64_t *rp64 = (!r_const && rhs_op.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(rhs_op.slot) : nullptr;
	int32_t *op32 = (step.out.bank == BatchVectorBank::INT32) ? arena.EnsureInt32Slot(step.out.slot) : nullptr;
	int64_t *op64 = (step.out.bank == BatchVectorBank::INT64) ? arena.EnsureInt64Slot(step.out.slot) : nullptr;

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? l_cnull : (l_has && l_nulls[row] != 0);
		const bool rn = r_const ? r_cnull : (r_has && r_nulls[row] != 0);
		const bool lv = !ln && (l_const ? l_cval : ((lp32 != nullptr ? lp32[row] != 0 : lp64[row] != 0)));
		const bool rv = !rn && (r_const ? r_cval : ((rp32 != nullptr ? rp32[row] != 0 : rp64[row] != 0)));
		if constexpr (IsOr)
		{
			if (lv || rv)
			{
				if (op32) op32[row] = 1; else op64[row] = 1;
				out_nulls[row] = 0;
			}
			else if (ln || rn)
			{
				out_nulls[row] = 1;
			}
			else
			{
				if (op32) op32[row] = 0; else op64[row] = 0;
				out_nulls[row] = 0;
			}
		}
		else
		{
			if ((!ln && !lv) || (!rn && !rv))
			{
				if (op32) op32[row] = 0; else op64[row] = 0;
				out_nulls[row] = 0;
			}
			else if (ln || rn)
			{
				out_nulls[row] = 1;
			}
			else
			{
				if (op32) op32[row] = 1; else op64[row] = 1;
				out_nulls[row] = 0;
			}
		}
	});
}

inline bool
EqualRowValues(EvalBatchArena &arena,
			   const EvalBatch &batch,
			   const StepOperand &lhs_op,
			   const StepOperand &rhs_op,
			   uint16_t row)
{
	switch (lhs_op.type.physical_type)
	{
		case PhysicalType::BOOL:
		case PhysicalType::INT8:
		case PhysicalType::INT16:
		case PhysicalType::INT32:
		case PhysicalType::INT64:
		case PhysicalType::UINT32:
		{
			if (lhs_op.type.id == LogicalTypeId::DECIMAL || rhs_op.type.id == LogicalTypeId::DECIMAL)
			{
				auto read_w = [&](const StepOperand &op) -> NumericWideInt {
					if (arena.IsConstant(op.slot))
					{
						if (arena.ConstantIsWide128(op.slot))
							return arena.ConstantWide128(op.slot);
						return WideIntFromInt64(ReadIntFromOperandRow(arena, op, 0));
					}
					if (op.bank == BatchVectorBank::INT64)
					{
						if (const NumericWideInt *w = arena.TryWide128Slot(op.slot))
							return w[row];
					}
					return WideIntFromInt64(ReadIntFromOperandRow(arena, op, row));
				};
				NumericWideInt lw = read_w(lhs_op);
				NumericWideInt rw = read_w(rhs_op);
				if (lhs_op.type.scale < rhs_op.type.scale)
					lw = RescaleWideIntUp(lw, rhs_op.type.scale - lhs_op.type.scale);
				else if (rhs_op.type.scale < lhs_op.type.scale)
					rw = RescaleWideIntUp(rw, lhs_op.type.scale - rhs_op.type.scale);
				return lw == rw;
			}
			return ReadIntFromOperandRow(arena, lhs_op, row) == ReadIntFromOperandRow(arena, rhs_op, row);
		}
		case PhysicalType::INT128:
		{
			auto read_w = [&](const StepOperand &op) -> NumericWideInt {
				if (arena.IsConstant(op.slot))
					return arena.ConstantIsWide128(op.slot)
						? arena.ConstantWide128(op.slot)
						: WideIntFromInt64(arena.ConstantInt64(op.slot));
				if (const NumericWideInt *w = arena.TryWide128Slot(op.slot))
					return w[row];
				return WideIntFromInt64(arena.EnsureInt64Slot(op.slot)[row]);
			};
			return read_w(lhs_op) == read_w(rhs_op);
		}
		case PhysicalType::FLOAT32:
		case PhysicalType::FLOAT64:
		{
			const double l = arena.IsConstant(lhs_op.slot)
				? arena.ConstantDouble(lhs_op.slot)
				: arena.EnsureDoubleSlot(lhs_op.slot)[row];
			const double r = arena.IsConstant(rhs_op.slot)
				? arena.ConstantDouble(rhs_op.slot)
				: arena.EnsureDoubleSlot(rhs_op.slot)[row];
			return CompareDoublePg(l, r) == 0;
		}
		case PhysicalType::STRING:
		case PhysicalType::FIXED_BYTES:
		case PhysicalType::VAR_BYTES:
		{
			const EvalStringRef lref = arena.IsConstant(lhs_op.slot)
				? arena.ConstantString(lhs_op.slot)
				: arena.EnsureStringSlot(lhs_op.slot)[row];
			const EvalStringRef rref = arena.IsConstant(rhs_op.slot)
				? arena.ConstantString(rhs_op.slot)
				: arena.EnsureStringSlot(rhs_op.slot)[row];
			const char *lp = batch.GetStringPtr(lref);
			const char *rp = batch.GetStringPtr(rref);
			const uint32_t ll = lhs_op.type.TrimsTrailingSpaces()
				? TrimTrailingSpacesLen(lp, lref.len)
				: lref.len;
			const uint32_t rl = rhs_op.type.TrimsTrailingSpaces()
				? TrimTrailingSpacesLen(rp, rref.len)
				: rref.len;
			return ll == rl && (ll == 0 || std::memcmp(lp, rp, ll) == 0);
		}
	}
	return false;
}

inline void
CopySingleOperandRowToOut(EvalBatchArena &arena,
						  const EvalBatch &batch,
						  const StepOperand &src,
						  const StepOperand &dst,
						  uint16_t row)
{
	const bool s_const = arena.IsConstant(src.slot);
	switch (dst.bank)
	{
		case BatchVectorBank::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] =
				static_cast<int32_t>(ReadIntFromOperandRow(arena, src, row));
			break;
		case BatchVectorBank::INT64:
			if (src.bank == BatchVectorBank::INT64 &&
				((s_const && arena.ConstantIsWide128(src.slot)) || (!s_const && arena.HasWide128(src.slot))))
			{
				const NumericWideInt *wsrc = s_const ? nullptr : arena.TryWide128Slot(src.slot);
				const NumericWideInt w = s_const
					? arena.ConstantWide128(src.slot)
					: (wsrc != nullptr ? wsrc[row] : arena.GetWide128(src.slot, row));
				NumericWideInt *wdst = arena.EnsureWide128Slot(dst.slot, batch.physical_count);
				wdst[row] = w;
				arena.EnsureInt64Slot(dst.slot)[row] = static_cast<int64_t>(WideIntLow64(w));
			}
			else if (arena.HasWide128(dst.slot))
			{
				const int64_t v = ReadIntFromOperandRow(arena, src, row);
				NumericWideInt *wdst = arena.EnsureWide128Slot(dst.slot, batch.physical_count);
				wdst[row] = WideIntFromInt64(v);
				arena.EnsureInt64Slot(dst.slot)[row] = v;
			}
			else
			{
				arena.EnsureInt64Slot(dst.slot)[row] = ReadIntFromOperandRow(arena, src, row);
			}
			break;
		case BatchVectorBank::DOUBLE:
			arena.EnsureDoubleSlot(dst.slot)[row] = s_const
				? arena.ConstantDouble(src.slot)
				: arena.EnsureDoubleSlot(src.slot)[row];
			break;
		case BatchVectorBank::STRING:
		{
			const EvalStringRef ref = s_const
				? arena.ConstantString(src.slot)
				: arena.EnsureStringSlot(src.slot)[row];
			const char *ptr = batch.GetStringPtr(ref);
			arena.EnsureStringSlot(dst.slot)[row] = arena.StoreStringBytes(ptr, ref.len);
			break;
		}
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

	if (ctx.active_rows_override == nullptr && l_const && r_const)
	{
		if (arena.ConstantIsNull(lhs_op.slot) ||
			(!arena.ConstantIsNull(rhs_op.slot) && EqualRowValues(arena, batch, lhs_op, rhs_op, 0)))
		{
			switch (step.out.bank)
			{
				case BatchVectorBank::INT32: arena.SetInt32Constant(step.out.slot, 0, true); break;
				case BatchVectorBank::INT64: arena.SetInt64Constant(step.out.slot, 0, true); break;
				case BatchVectorBank::DOUBLE: arena.SetDoubleConstant(step.out.slot, 0.0, true); break;
				case BatchVectorBank::STRING: arena.SetStringConstant(step.out.slot, "", 0, true); break;
			}
			return;
		}
		if (lhs_op.bank == step.out.bank)
		{
			arena.CopyConstantSlot(step.out.slot, lhs_op.slot);
			return;
		}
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

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool ln = l_const ? lc_null : (l_has && l_nulls[row] != 0);
		if (ln)
		{
			out_nulls[row] = 1;
			return;
		}
		const bool rn = r_const ? rc_null : (r_has && r_nulls[row] != 0);
		if (!rn && EqualRowValues(arena, batch, lhs_op, rhs_op, row))
		{
			out_nulls[row] = 1;
			return;
		}
		CopySingleOperandRowToOut(arena, batch, lhs_op, step.out, row);
		out_nulls[row] = 0;
	});
}

void
CoalesceFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);

	struct ArgMeta {
		const StepOperand *op = nullptr;
		const uint8_t *nulls = nullptr;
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
			m.nulls = arena.TryNullsSlot(op.slot);
			m.has_nulls = ColumnHasNulls(m.nulls, batch.physical_count);
		}
	}

	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		for (uint8_t i = 0; i < step.n_args; ++i)
		{
			const ArgMeta &m = metas[i];
			const bool is_null = m.is_const ? m.const_null : (m.has_nulls && m.nulls[row] != 0);
			if (!is_null)
			{
				CopySingleOperandRowToOut(arena, batch, *m.op, step.out, row);
				out_nulls[row] = 0;
				return;
			}
		}
		out_nulls[row] = 1;
	});
}

void
CopySlotFn(EvalCtx &ctx, EvalBatch &batch, const SerializedExprStep &step, const ExprProgram &program)
{
	EvalBatchArena &arena = *batch.arena;
	const StepOperand &in_op = program.GetArg(step, 0);
	const bool in_const = arena.IsConstant(in_op.slot);
	if (ctx.active_rows_override == nullptr && in_const)
	{
		if (in_op.bank == step.out.bank)
		{
			arena.CopyConstantSlot(step.out.slot, in_op.slot);
			return;
		}
		if (arena.ConstantIsNull(in_op.slot))
		{
			switch (step.out.bank)
			{
				case BatchVectorBank::INT32: arena.SetInt32Constant(step.out.slot, 0, true); break;
				case BatchVectorBank::INT64: arena.SetInt64Constant(step.out.slot, 0, true); break;
				case BatchVectorBank::DOUBLE: arena.SetDoubleConstant(step.out.slot, 0.0, true); break;
				case BatchVectorBank::STRING: arena.SetStringConstant(step.out.slot, "", 0, true); break;
			}
			return;
		}
	}

	arena.ClearConstant(step.out.slot);
	if (step.out.bank == BatchVectorBank::INT64)
		arena.ClearWide128(step.out.slot);
	if (!in_const)
		EnsureMaterializedFlat(arena, in_op);

	uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
	const uint8_t *in_nulls = in_const ? nullptr : arena.TryNullsSlot(in_op.slot);
	const bool in_has = !in_const && ColumnHasNulls(in_nulls, batch.physical_count);
	const bool ic_null = in_const && arena.ConstantIsNull(in_op.slot);

	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (ic_null || (in_has && in_nulls[row] != 0))
		{
			out_nulls[row] = 1;
			return;
		}
		CopySingleOperandRowToOut(arena, batch, in_op, step.out, row);
		out_nulls[row] = 0;
	});
}

}  // namespace

void
RegisterControlKernels(FunctionRegistry &reg)
{
	static constexpr FunctionProperties kStrictProps{true, true, false, ExecutionPlacement::ANY_WORKER};
	static constexpr FunctionProperties kNullAwareProps{true, false, false, ExecutionPlacement::ANY_WORKER};

	reg.RegisterKernel(NativeKernelId::kBoolAnd, ExecuteBoolAndOr<false>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kBoolOr, ExecuteBoolAndOr<true>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kBoolNot, BoolNotFn, kStrictProps);
	reg.RegisterKernel(NativeKernelId::kIsNull, IsNullFn<false>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kIsNotNull, IsNullFn<true>, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kNullIf, NullIfFn, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kCoalesce, CoalesceFn, kNullAwareProps);
	reg.RegisterKernel(NativeKernelId::kCopySlot, CopySlotFn, kStrictProps);
}

}  // namespace yaap::core::kernels
