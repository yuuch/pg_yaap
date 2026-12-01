#include "functions/kernels/builtin_kernels.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cstring>

namespace yaap::core::kernels {

namespace {

inline bool
ReadBoolRow(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	return ReadIntFromOperandRow(arena, op, row) != 0;
}

class BoolAndKernel final : public NativeScalarFunction {
public:
	BoolAndKernel()
		: NativeScalarFunction(NativeKernelId::kBoolAnd,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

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

		if (ctx.active_rows_override == nullptr)
		{
			if (l_const && !arena.ConstantIsNull(lhs_op.slot) && !ReadBoolRow(arena, lhs_op, 0))
			{
				EmitBoolConstant(arena, step.out, false, false);
				return;
			}
			if (r_const && !arena.ConstantIsNull(rhs_op.slot) && !ReadBoolRow(arena, rhs_op, 0))
			{
				EmitBoolConstant(arena, step.out, false, false);
				return;
			}
			if (l_const && r_const)
			{
				const bool ln = arena.ConstantIsNull(lhs_op.slot);
				const bool rn = arena.ConstantIsNull(rhs_op.slot);
				if (ln || rn)
					EmitBoolConstant(arena, step.out, false, true);
				else
					EmitBoolConstant(arena, step.out, true, false);
				return;
			}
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
			const bool lv = !ln && ReadBoolRow(arena, lhs_op, row);
			const bool rv = !rn && ReadBoolRow(arena, rhs_op, row);
			if ((!ln && !lv) || (!rn && !rv))
			{
				WriteOutBool(arena, step.out, row, false);
				out_nulls[row] = 0;
			}
			else if (ln || rn)
			{
				out_nulls[row] = 1;
			}
			else
			{
				WriteOutBool(arena, step.out, row, true);
				out_nulls[row] = 0;
			}
		});
	}
};

class BoolOrKernel final : public NativeScalarFunction {
public:
	BoolOrKernel()
		: NativeScalarFunction(NativeKernelId::kBoolOr,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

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

		if (ctx.active_rows_override == nullptr)
		{
			if (l_const && !arena.ConstantIsNull(lhs_op.slot) && ReadBoolRow(arena, lhs_op, 0))
			{
				EmitBoolConstant(arena, step.out, true, false);
				return;
			}
			if (r_const && !arena.ConstantIsNull(rhs_op.slot) && ReadBoolRow(arena, rhs_op, 0))
			{
				EmitBoolConstant(arena, step.out, true, false);
				return;
			}
			if (l_const && r_const)
			{
				const bool ln = arena.ConstantIsNull(lhs_op.slot);
				const bool rn = arena.ConstantIsNull(rhs_op.slot);
				if (ln || rn)
					EmitBoolConstant(arena, step.out, false, true);
				else
					EmitBoolConstant(arena, step.out, false, false);
				return;
			}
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
			const bool lv = !ln && ReadBoolRow(arena, lhs_op, row);
			const bool rv = !rn && ReadBoolRow(arena, rhs_op, row);
			if (lv || rv)
			{
				WriteOutBool(arena, step.out, row, true);
				out_nulls[row] = 0;
			}
			else if (ln || rn)
			{
				out_nulls[row] = 1;
			}
			else
			{
				WriteOutBool(arena, step.out, row, false);
				out_nulls[row] = 0;
			}
		});
	}
};

class BoolNotKernel final : public NativeScalarFunction {
public:
	BoolNotKernel()
		: NativeScalarFunction(NativeKernelId::kBoolNot,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			if (arena.ConstantIsNull(in_op.slot))
				EmitBoolConstant(arena, step.out, false, true);
			else
				EmitBoolConstant(arena, step.out, !ReadBoolRow(arena, in_op, 0), false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!in_const) EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((in_const && arena.ConstantIsNull(in_op.slot)) ||
				(!in_const && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			WriteOutBool(arena, step.out, row, !ReadBoolRow(arena, in_op, row));
			out_nulls[row] = 0;
		});
	}
};

class IsNullKernel final : public NativeScalarFunction {
public:
	explicit IsNullKernel(bool invert)
		: NativeScalarFunction(invert ? NativeKernelId::kIsNotNull : NativeKernelId::kIsNull,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}),
		  invert_(invert) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		const bool in_const = arena.IsConstant(in_op.slot);

		if (ctx.active_rows_override == nullptr && in_const)
		{
			const bool is_null = arena.ConstantIsNull(in_op.slot);
			EmitBoolConstant(arena, step.out, invert_ ? !is_null : is_null, false);
			return;
		}

		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);
		if (!in_const) EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = in_const ? nullptr : arena.EnsureNullsSlot(in_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			const bool is_null = in_const ? arena.ConstantIsNull(in_op.slot) : (in_nulls[row] != 0);
			WriteOutBool(arena, step.out, row, invert_ ? !is_null : is_null);
			out_nulls[row] = 0;
		});
	}

private:
	bool invert_;
};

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
					if (op.bank == BatchVectorBank::INT64 && arena.HasWide128(op.slot))
						return arena.GetWide128(op.slot, row);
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
				return arena.HasWide128(op.slot)
					? arena.GetWide128(op.slot, row)
					: WideIntFromInt64(arena.EnsureInt64Slot(op.slot)[row]);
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
				const NumericWideInt w = s_const ? arena.ConstantWide128(src.slot) : arena.GetWide128(src.slot, row);
				arena.SetWide128(dst.slot, row, w);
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

class NullIfKernel final : public NativeScalarFunction {
public:
	NullIfKernel()
		: NativeScalarFunction(NativeKernelId::kNullIf,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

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
		const uint8_t *l_nulls = l_const ? nullptr : arena.EnsureNullsSlot(lhs_op.slot);
		const uint8_t *r_nulls = r_const ? nullptr : arena.EnsureNullsSlot(rhs_op.slot);

		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			const bool ln = l_const ? arena.ConstantIsNull(lhs_op.slot) : (l_nulls[row] != 0);
			if (ln)
			{
				out_nulls[row] = 1;
				return;
			}
			const bool rn = r_const ? arena.ConstantIsNull(rhs_op.slot) : (r_nulls[row] != 0);
			if (!rn && EqualRowValues(arena, batch, lhs_op, rhs_op, row))
			{
				out_nulls[row] = 1;
				return;
			}
			CopySingleOperandRowToOut(arena, batch, lhs_op, step.out, row);
			out_nulls[row] = 0;
		});
	}
};

class CoalesceKernel final : public NativeScalarFunction {
public:
	CoalesceKernel()
		: NativeScalarFunction(NativeKernelId::kCoalesce,
							   FunctionProperties{true, false, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		arena.ClearConstant(step.out.slot);
		if (step.out.bank == BatchVectorBank::INT64)
			arena.ClearWide128(step.out.slot);

		for (uint8_t i = 0; i < step.n_args; ++i)
		{
			const StepOperand &op = program.GetArg(step, i);
			if (!arena.IsConstant(op.slot))
				EnsureMaterializedFlat(arena, op);
		}

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			for (uint8_t i = 0; i < step.n_args; ++i)
			{
				const StepOperand &op = program.GetArg(step, i);
				const bool is_null = arena.IsConstant(op.slot)
					? arena.ConstantIsNull(op.slot)
					: (arena.EnsureNullsSlot(op.slot)[row] != 0);
				if (!is_null)
				{
					CopySingleOperandRowToOut(arena, batch, op, step.out, row);
					out_nulls[row] = 0;
					return;
				}
			}
			out_nulls[row] = 1;
		});
	}
};

class CopySlotKernel final : public NativeScalarFunction {
public:
	CopySlotKernel()
		: NativeScalarFunction(NativeKernelId::kCopySlot,
							   FunctionProperties{true, true, false, ExecutionPlacement::ANY_WORKER}) {}

	void Execute(EvalCtx &ctx,
				 EvalBatch &batch,
				 const SerializedExprStep &step,
				 const ExprProgram &program) const override
	{
		EvalBatchArena &arena = *batch.arena;
		const StepOperand &in_op = program.GetArg(step, 0);
		if (ctx.active_rows_override == nullptr && arena.IsConstant(in_op.slot))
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
		if (!arena.IsConstant(in_op.slot))
			EnsureMaterializedFlat(arena, in_op);

		uint8_t *out_nulls = arena.EnsureNullsSlot(step.out.slot);
		const uint8_t *in_nulls = arena.IsConstant(in_op.slot) ? nullptr : arena.EnsureNullsSlot(in_op.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if ((arena.IsConstant(in_op.slot) && arena.ConstantIsNull(in_op.slot)) ||
				(!arena.IsConstant(in_op.slot) && in_nulls[row] != 0))
			{
				out_nulls[row] = 1;
				return;
			}
			CopySingleOperandRowToOut(arena, batch, in_op, step.out, row);
			out_nulls[row] = 0;
		});
	}
};

}  // namespace

void
RegisterControlKernels(const RegisterKernelFn &reg)
{
	auto k_and = std::make_shared<BoolAndKernel>();
	auto k_or = std::make_shared<BoolOrKernel>();
	auto k_not = std::make_shared<BoolNotKernel>();
	auto k_isnull = std::make_shared<IsNullKernel>(false);
	auto k_isnotnull = std::make_shared<IsNullKernel>(true);
	auto k_nullif = std::make_shared<NullIfKernel>();
	auto k_coalesce = std::make_shared<CoalesceKernel>();
	auto k_copy = std::make_shared<CopySlotKernel>();

	reg("bool_and", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, k_and, false);
	reg("bool_or", {LogicalTypeId::BOOLEAN, LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, k_or, false);
	reg("bool_not", {LogicalTypeId::BOOLEAN}, LogicalTypeId::BOOLEAN, k_not, false);
	reg("is_null", {LogicalTypeId::INVALID}, LogicalTypeId::BOOLEAN, k_isnull, false);
	reg("is_not_null", {LogicalTypeId::INVALID}, LogicalTypeId::BOOLEAN, k_isnotnull, false);

	const LogicalTypeId nullif_types[] = {
		LogicalTypeId::BOOLEAN, LogicalTypeId::SMALLINT, LogicalTypeId::INTEGER,
		LogicalTypeId::BIGINT, LogicalTypeId::UINTEGER, LogicalTypeId::DECIMAL,
		LogicalTypeId::REAL, LogicalTypeId::DOUBLE, LogicalTypeId::DATE,
		LogicalTypeId::TIMESTAMP, LogicalTypeId::TIMESTAMPTZ, LogicalTypeId::TIME,
		LogicalTypeId::VARCHAR, LogicalTypeId::BPCHAR, LogicalTypeId::UUID,
		LogicalTypeId::VARBINARY, LogicalTypeId::EXTERNAL
	};
	for (LogicalTypeId t : nullif_types)
		reg("nullif", {t, t}, t, k_nullif, false);

	reg("coalesce", {LogicalTypeId::INVALID}, LogicalTypeId::INVALID, k_coalesce, true);
	reg("copy_slot", {LogicalTypeId::INVALID}, LogicalTypeId::INVALID, k_copy, false);
}

}  // namespace yaap::core::kernels
