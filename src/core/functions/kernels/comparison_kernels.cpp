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
				if (!trim && lr.prefix != rr.prefix)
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
