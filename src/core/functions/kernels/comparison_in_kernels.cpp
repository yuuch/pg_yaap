#include "functions/kernels/comparison_common.hpp"
#include "functions/kernels/in_const_set.hpp"

#include <cstring>

namespace yaap::core::kernels {

using namespace detail;

namespace {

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
	reg.RegisterKernel(NativeKernelId::kCmpU8, "cmp.u8", detail::CmpU8KernelFn, kCmpProps, detail::CmpU8SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpI16, "cmp.i16", detail::CmpI16KernelFn, kCmpProps, detail::CmpI16SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpI32, "cmp.i32", detail::CmpI32KernelFn, kCmpProps, detail::CmpI32SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpI64, "cmp.i64", detail::CmpI64KernelFn, kCmpProps, detail::CmpI64SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpU32, "cmp.u32", detail::CmpU32KernelFn, kCmpProps, detail::CmpU32SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpDec, "cmp.dec", detail::CmpDecimalKernelFn, kCmpProps, detail::CmpDecimalSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpF32, "cmp.f32", detail::CmpF32KernelFn, kCmpProps, detail::CmpF32SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpF64, "cmp.f64", detail::CmpF64KernelFn, kCmpProps, detail::CmpF64SelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpStrEqNe, "cmp.str_eq_ne", detail::CmpStringBytesKernelFn, kCmpProps, detail::CmpStringBytesSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpStrOrder, "cmp.str_order", detail::CmpStringBytesKernelFn, kCmpProps, detail::CmpStringBytesSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpBytesEqNe, "cmp.bytes_eq_ne", detail::CmpStringBytesKernelFn, kCmpProps, detail::CmpStringBytesSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpBytesOrder, "cmp.bytes_order", detail::CmpStringBytesKernelFn, kCmpProps, detail::CmpStringBytesSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpInterval, "cmp.interval", detail::CmpIntervalKernelFn, kCmpProps, detail::CmpIntervalSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpTimetz, "cmp.timetz", detail::CmpTimetzKernelFn, kCmpProps, detail::CmpTimetzSelectFn);
	reg.RegisterKernel(NativeKernelId::kCmpVarNumeric, "cmp.varnumeric", detail::CmpVarNumericKernelFn, kCmpProps, detail::CmpVarNumericSelectFn);
	reg.RegisterKernel(NativeKernelId::kInConstSet, "cmp.in_const_set", InConstSetKernelFn, kCmpProps, InConstSetSelectFn);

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
	reg_cmp_ops(LogicalTypeId::VARNUMERIC, NativeKernelId::kCmpVarNumeric, NativeKernelId::kCmpVarNumeric);
}

}  // namespace yaap::core::kernels
