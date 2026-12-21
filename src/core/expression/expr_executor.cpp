#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <cstring>

namespace yaap::core {

namespace {

static constexpr uint16_t kMaxChunkRows = kMaxMaskChunkRows;

static inline void
EmitNullConstant(EvalBatchArena &arena, const StepOperand &out)
{
	arena.SetNullConstant(out.slot, out.BankType());
}

static inline void
EnsureFlatSlotInitialized(EvalBatchArena &arena, const StepOperand &out)
{
	auto &col = arena.Col(out.slot);
	const PhysicalType bank = out.BankType();
	if (!col.is_active() || !col.is_flat() || col.ptype() != bank || !col.data_buf())
		col.InitializeFlat(bank, false);
}

template <typename T>
static void
CopySameBankRows(const EvalCtx &ctx,
				 const EvalBatch &batch,
				 const EvalValidityMask *src_v,
				 EvalValidityMask *dst_v,
				 bool src_has_nulls,
				 const T *in_ptr,
				 T *out_ptr)
{
	const uint16_t count = batch.physical_count;
	if (batch.IsDenseFlat(ctx))
	{
		if (src_has_nulls)
			dst_v->copy_from(*src_v, count);
		else
			dst_v->set_all_valid();
		std::memcpy(out_ptr, in_ptr, static_cast<size_t>(count) * sizeof(T));
		return;
	}
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		const bool is_n = src_has_nulls && src_v->row_is_null(row);
		dst_v->set_row_null(row, is_n);
		if (!is_n)
			out_ptr[row] = in_ptr[row];
	});
}

/*
 * Copies into the 64-bit bank: a DECIMAL source keeps -Infinity / Infinity / NaN
 * as their 64-bit-bank codes (and must fit when finite); a value of another
 * type is cut to its low 64 bits as it always was.
 *
 * The row loops only need the first test, so the error and the special codes
 * stay out of line.
 */
static int64_t
NarrowCopyToInt64Slow(NumericWideInt w)
{
	if (IsDecimalSpecial(w))
	{
		switch (DecimalClassify(w))
		{
			case DecimalSpecial::kNegInf: return kDecimal64NegInfinity;
			case DecimalSpecial::kPosInf: return kDecimal64Infinity;
			default:                      return kDecimal64NaN;
		}
	}
	throw CoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
						"numeric value out of range for 64-bit decimal");
}

static inline int64_t
NarrowCopyToInt64(const StepOperand &src, NumericWideInt w)
{
	const int64_t low = static_cast<int64_t>(WideIntLow64(w));
	if (src.type.id != LogicalTypeId::DECIMAL)
		return low;
	if (DecimalFitsBank64(w))
		return low;
	return NarrowCopyToInt64Slow(w);
}

/* Read a 64-bit-bank value in the 128-bit bank; a DECIMAL keeps the meaning of
 * its -Infinity / Infinity / NaN codes instead of becoming a huge number. */
inline NumericWideInt
WidenCopyFromInt64(const StepOperand &src, int64_t v) noexcept
{
	return src.type.id == LogicalTypeId::DECIMAL ? DecimalWiden(v) : WideIntFromInt64(v);
}

static NumericWideInt
ReadConstantAsInt128(const EvalBatchArena &arena, const StepOperand &src) noexcept
{
	switch (src.BankType())
	{
		case PhysicalType::INT8:   return WideIntFromInt64(static_cast<int64_t>(arena.ConstantUInt8(src.slot)));
		case PhysicalType::INT16:  return WideIntFromInt64(static_cast<int64_t>(arena.ConstantInt16(src.slot)));
		case PhysicalType::INT32:  return WideIntFromInt64(static_cast<int64_t>(arena.ConstantInt32(src.slot)));
		case PhysicalType::UINT32: return WideIntFromInt64(static_cast<int64_t>(arena.ConstantUInt32(src.slot)));
		case PhysicalType::INT64:  return WidenCopyFromInt64(src, arena.ConstantInt64(src.slot));
		case PhysicalType::INT128: return arena.ConstantInt128(src.slot);
		default:                   return WideIntFromInt64(0);
	}
}

static NumericWideInt
ReadFlatAsInt128(const EvalBatchArena &arena, const StepOperand &src, uint16_t row) noexcept
{
	switch (src.BankType())
	{
		case PhysicalType::INT8:   return WideIntFromInt64(static_cast<int64_t>(arena.TryUInt8Slot(src.slot)[row]));
		case PhysicalType::INT16:  return WideIntFromInt64(static_cast<int64_t>(arena.TryInt16Slot(src.slot)[row]));
		case PhysicalType::INT32:  return WideIntFromInt64(static_cast<int64_t>(arena.TryInt32Slot(src.slot)[row]));
		case PhysicalType::UINT32: return WideIntFromInt64(static_cast<int64_t>(arena.TryUInt32Slot(src.slot)[row]));
		case PhysicalType::INT64:  return WidenCopyFromInt64(src, arena.TryInt64Slot(src.slot)[row]);
		case PhysicalType::INT128: return arena.TryInt128Slot(src.slot)[row];
		default:                   return WideIntFromInt64(0);
	}
}

static double
ReadConstantAsDouble(const EvalBatchArena &arena, const StepOperand &src) noexcept
{
	return (src.BankType() == PhysicalType::FLOAT32)
		? static_cast<double>(arena.ConstantFloat32(src.slot))
		: arena.ConstantDouble(src.slot);
}

static double
ReadFlatAsDouble(const EvalBatchArena &arena, const StepOperand &src, uint16_t row) noexcept
{
	return (src.BankType() == PhysicalType::FLOAT32)
		? static_cast<double>(arena.TryFloat32Slot(src.slot)[row])
		: arena.TryDoubleSlot(src.slot)[row];
}

template <typename DstT, DstT *(EvalBatchArena::*EnsureFn)(uint16_t)>
static void
FillConstantScalarRows(EvalBatchArena &arena,
					   const EvalBatch &batch,
					   const EvalCtx &ctx,
					   uint16_t slot,
					   DstT val,
					   EvalValidityMask *dst_v)
{
	DstT *out_ptr = (arena.*EnsureFn)(slot);
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		out_ptr[row] = val;
		dst_v->set_valid(row);
	});
}

static void
CopySlotActiveRows(const EvalCtx &ctx,
				   const EvalBatch &batch,
				   const StepOperand &src,
				   const StepOperand &dst)
{
	EvalBatchArena *arena = batch.arena;
	const PhysicalType src_bank = src.BankType();
	const PhysicalType dst_bank = dst.BankType();

	/*
	 * The DECIMAL special-value property travels with the copied rows.  A copy
	 * over the whole batch hands the destination the source's promise; inside a
	 * CASE mask it only adds rows, so it can only turn "may" on: a branch that
	 * holds no special value must not undo what another branch promised.
	 */
	if (dst.type.id == LogicalTypeId::DECIMAL)
	{
		const bool src_may = src.type.id == LogicalTypeId::DECIMAL && ctx.decimal_special_seen &&
							 arena->DecimalMayHaveSpecial(src.slot);
		if (ctx.active_rows_override == nullptr)
			arena->SetDecimalMayHaveSpecial(dst.slot, src_may);
		else if (src_may)
			arena->SetDecimalMayHaveSpecial(dst.slot, true);
	}

	if (src.slot == dst.slot && src_bank == dst_bank)
	{
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			return;
		if (arena->IsConstant(src.slot))
			arena->MaterializeConstant(src.slot, batch.physical_count);
		return;
	}

	if (ctx.active_rows_override == nullptr && !ctx.partial_selection && arena->IsConstant(src.slot))
	{
		if (src_bank == dst_bank)
		{
			arena->CopyConstantSlot(dst.slot, src.slot);
			return;
		}
		if (arena->ConstantIsNull(src.slot))
		{
			EmitNullConstant(*arena, dst);
			return;
		}
		if (dst_bank == PhysicalType::FLOAT64)
		{
			arena->SetDoubleConstant(dst.slot, ReadConstantAsDouble(*arena, src), false);
			return;
		}
		if (dst_bank == PhysicalType::FLOAT32)
		{
			arena->SetFloat32Constant(dst.slot, static_cast<float>(ReadConstantAsDouble(*arena, src)), false);
			return;
		}
		if (dst_bank != PhysicalType::STRING)
		{
			const NumericWideInt w = ReadConstantAsInt128(*arena, src);
			switch (dst_bank)
			{
				case PhysicalType::INT8:   arena->SetUInt8Constant(dst.slot, static_cast<uint8_t>(WideIntLow64(w)), false); return;
				case PhysicalType::INT16:  arena->SetInt16Constant(dst.slot, static_cast<int16_t>(WideIntLow64(w)), false); return;
				case PhysicalType::INT32:  arena->SetInt32Constant(dst.slot, static_cast<int32_t>(WideIntLow64(w)), false); return;
				case PhysicalType::UINT32: arena->SetUInt32Constant(dst.slot, static_cast<uint32_t>(WideIntLow64(w)), false); return;
				case PhysicalType::INT64:  arena->SetInt64Constant(dst.slot, NarrowCopyToInt64(src, w), false); return;
				case PhysicalType::INT128: arena->SetInt128Constant(dst.slot, w, false); return;
				default: break;
			}
		}
	}

	if (arena->IsConstant(src.slot) && arena->ConstantIsNull(src.slot))
	{
		EnsureFlatSlotInitialized(*arena, dst);
		EvalValidityMask *dst_v = arena->EnsureValiditySlot(dst.slot);
		batch.ForEachActiveRow(ctx, [&](uint16_t row) { dst_v->set_null(row); });
		return;
	}

	arena->ClearConstant(dst.slot);
	EvalValidityMask *dst_v = arena->EnsureValiditySlot(dst.slot);

	if (arena->IsConstant(src.slot))
	{
		switch (dst_bank)
		{
			case PhysicalType::INT8:
				FillConstantScalarRows<uint8_t, &EvalBatchArena::EnsureUInt8Slot>(
					*arena, batch, ctx, dst.slot, static_cast<uint8_t>(WideIntLow64(ReadConstantAsInt128(*arena, src))), dst_v);
				break;
			case PhysicalType::INT16:
				FillConstantScalarRows<int16_t, &EvalBatchArena::EnsureInt16Slot>(
					*arena, batch, ctx, dst.slot, static_cast<int16_t>(WideIntLow64(ReadConstantAsInt128(*arena, src))), dst_v);
				break;
			case PhysicalType::INT32:
				FillConstantScalarRows<int32_t, &EvalBatchArena::EnsureInt32Slot>(
					*arena, batch, ctx, dst.slot, static_cast<int32_t>(WideIntLow64(ReadConstantAsInt128(*arena, src))), dst_v);
				break;
			case PhysicalType::UINT32:
				FillConstantScalarRows<uint32_t, &EvalBatchArena::EnsureUInt32Slot>(
					*arena, batch, ctx, dst.slot, static_cast<uint32_t>(WideIntLow64(ReadConstantAsInt128(*arena, src))), dst_v);
				break;
			case PhysicalType::INT64:
				FillConstantScalarRows<int64_t, &EvalBatchArena::EnsureInt64Slot>(
					*arena, batch, ctx, dst.slot, NarrowCopyToInt64(src, ReadConstantAsInt128(*arena, src)), dst_v);
				break;
			case PhysicalType::INT128:
				FillConstantScalarRows<NumericWideInt, &EvalBatchArena::EnsureInt128Slot>(
					*arena, batch, ctx, dst.slot, ReadConstantAsInt128(*arena, src), dst_v);
				break;
			case PhysicalType::FLOAT32:
				FillConstantScalarRows<float, &EvalBatchArena::EnsureFloat32Slot>(
					*arena, batch, ctx, dst.slot, static_cast<float>(ReadConstantAsDouble(*arena, src)), dst_v);
				break;
			case PhysicalType::FLOAT64:
				FillConstantScalarRows<double, &EvalBatchArena::EnsureDoubleSlot>(
					*arena, batch, ctx, dst.slot, ReadConstantAsDouble(*arena, src), dst_v);
				break;
			case PhysicalType::STRING:
				arena->ShareStringBuffers(dst.slot, src.slot);
				FillConstantScalarRows<EvalStringRef, &EvalBatchArena::EnsureStringSlot>(
					*arena, batch, ctx, dst.slot, arena->ConstantString(src.slot), dst_v);
				break;
			default:
				throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported CopySlotActiveRows constant target bank");
		}
		return;
	}

	if (arena->HasDictionary(src.slot))
	{
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection && src_bank == dst_bank)
		{
			arena->Col(dst.slot).Reference(arena->Col(src.slot));
			if (dst_bank == PhysicalType::STRING)
				arena->ShareStringBuffers(dst.slot, src.slot);
			return;
		}
		arena->MaterializeDictionary(src.slot, batch.physical_count);
	}

	const EvalValidityMask *src_v = arena->TryValiditySlot(src.slot);
	const uint16_t count = batch.physical_count;
	const bool src_has_nulls = (src_v != nullptr) && src_v->has_any_null(count);

	if (src_bank == dst_bank)
	{
		switch (dst_bank)
		{
			case PhysicalType::INT8:
				CopySameBankRows<uint8_t>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<uint8_t>(src.slot, count), arena->EnsureUInt8Slot(dst.slot));
				return;
			case PhysicalType::INT16:
				CopySameBankRows<int16_t>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<int16_t>(src.slot, count), arena->EnsureInt16Slot(dst.slot));
				return;
			case PhysicalType::INT32:
				CopySameBankRows<int32_t>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<int32_t>(src.slot, count), arena->EnsureInt32Slot(dst.slot));
				return;
			case PhysicalType::UINT32:
				CopySameBankRows<uint32_t>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<uint32_t>(src.slot, count), arena->EnsureUInt32Slot(dst.slot));
				return;
			case PhysicalType::INT64:
				CopySameBankRows<int64_t>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<int64_t>(src.slot, count), arena->EnsureInt64Slot(dst.slot));
				return;
			case PhysicalType::INT128:
				CopySameBankRows<NumericWideInt>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<NumericWideInt>(src.slot, count), arena->EnsureInt128Slot(dst.slot));
				return;
			case PhysicalType::FLOAT32:
				CopySameBankRows<float>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<float>(src.slot, count), arena->EnsureFloat32Slot(dst.slot));
				return;
			case PhysicalType::FLOAT64:
				CopySameBankRows<double>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<double>(src.slot, count), arena->EnsureDoubleSlot(dst.slot));
				return;
			case PhysicalType::STRING:
				arena->ShareStringBuffers(dst.slot, src.slot);
				CopySameBankRows<EvalStringRef>(ctx, batch, src_v, dst_v, src_has_nulls,
					arena->ReadFlatTypedSlot<EvalStringRef>(src.slot, count), arena->EnsureStringSlot(dst.slot));
				return;
			default:
				throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported CopySlotActiveRows bank");
		}
	}

	auto copy_converted = [&](auto &&write_fn) {
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			const bool is_n = src_has_nulls && src_v->row_is_null(row);
			dst_v->set_row_null(row, is_n);
			if (!is_n)
				write_fn(row);
		});
	};

	switch (dst_bank)
	{
		case PhysicalType::INT8:
		{
			uint8_t *out_ptr = arena->EnsureUInt8Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = static_cast<uint8_t>(WideIntLow64(ReadFlatAsInt128(*arena, src, row)));
			});
			break;
		}
		case PhysicalType::INT16:
		{
			int16_t *out_ptr = arena->EnsureInt16Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = static_cast<int16_t>(WideIntLow64(ReadFlatAsInt128(*arena, src, row)));
			});
			break;
		}
		case PhysicalType::INT32:
		{
			int32_t *out_ptr = arena->EnsureInt32Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = static_cast<int32_t>(WideIntLow64(ReadFlatAsInt128(*arena, src, row)));
			});
			break;
		}
		case PhysicalType::UINT32:
		{
			uint32_t *out_ptr = arena->EnsureUInt32Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = static_cast<uint32_t>(WideIntLow64(ReadFlatAsInt128(*arena, src, row)));
			});
			break;
		}
		case PhysicalType::INT64:
		{
			int64_t *out_ptr = arena->EnsureInt64Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = NarrowCopyToInt64(src, ReadFlatAsInt128(*arena, src, row));
			});
			break;
		}
		case PhysicalType::INT128:
		{
			NumericWideInt *out_ptr = arena->EnsureInt128Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = ReadFlatAsInt128(*arena, src, row);
			});
			break;
		}
		case PhysicalType::FLOAT32:
		{
			float *out_ptr = arena->EnsureFloat32Slot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = static_cast<float>(ReadFlatAsDouble(*arena, src, row));
			});
			break;
		}
		case PhysicalType::FLOAT64:
		{
			double *out_ptr = arena->EnsureDoubleSlot(dst.slot);
			copy_converted([&](uint16_t row) {
				out_ptr[row] = ReadFlatAsDouble(*arena, src, row);
			});
			break;
		}
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported cross-bank CopySlotActiveRows");
	}
}

static void
WriteSingleRowFromConstant(EvalBatchArena &arena,
						   const StepOperand &src,
						   const StepOperand &dst,
						   uint16_t row,
						   EvalValidityMask *dst_v)
{
	if (arena.ConstantIsNull(src.slot))
	{
		dst_v->set_null(row);
		return;
	}
	dst_v->set_valid(row);
	switch (dst.BankType())
	{
		case PhysicalType::INT8:
			arena.EnsureUInt8Slot(dst.slot)[row] = static_cast<uint8_t>(WideIntLow64(ReadConstantAsInt128(arena, src)));
			break;
		case PhysicalType::INT16:
			arena.EnsureInt16Slot(dst.slot)[row] = static_cast<int16_t>(WideIntLow64(ReadConstantAsInt128(arena, src)));
			break;
		case PhysicalType::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] = static_cast<int32_t>(WideIntLow64(ReadConstantAsInt128(arena, src)));
			break;
		case PhysicalType::UINT32:
			arena.EnsureUInt32Slot(dst.slot)[row] = static_cast<uint32_t>(WideIntLow64(ReadConstantAsInt128(arena, src)));
			break;
		case PhysicalType::INT64:
			arena.EnsureInt64Slot(dst.slot)[row] = NarrowCopyToInt64(src, ReadConstantAsInt128(arena, src));
			break;
		case PhysicalType::INT128:
			arena.EnsureInt128Slot(dst.slot)[row] = ReadConstantAsInt128(arena, src);
			break;
		case PhysicalType::FLOAT32:
			arena.EnsureFloat32Slot(dst.slot)[row] = static_cast<float>(ReadConstantAsDouble(arena, src));
			break;
		case PhysicalType::FLOAT64:
			arena.EnsureDoubleSlot(dst.slot)[row] = ReadConstantAsDouble(arena, src);
			break;
		case PhysicalType::STRING:
			arena.ShareStringBuffers(dst.slot, src.slot);
			arena.EnsureStringSlot(dst.slot)[row] = arena.ConstantString(src.slot);
			break;
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported WriteSingleRowFromConstant bank");
	}
}

static void
WriteSingleRowFromFlat(EvalBatchArena &arena,
					   const StepOperand &src,
					   const StepOperand &dst,
					   uint16_t row)
{
	switch (dst.BankType())
	{
		case PhysicalType::INT8:
			arena.EnsureUInt8Slot(dst.slot)[row] = static_cast<uint8_t>(WideIntLow64(ReadFlatAsInt128(arena, src, row)));
			break;
		case PhysicalType::INT16:
			arena.EnsureInt16Slot(dst.slot)[row] = static_cast<int16_t>(WideIntLow64(ReadFlatAsInt128(arena, src, row)));
			break;
		case PhysicalType::INT32:
			arena.EnsureInt32Slot(dst.slot)[row] = static_cast<int32_t>(WideIntLow64(ReadFlatAsInt128(arena, src, row)));
			break;
		case PhysicalType::UINT32:
			arena.EnsureUInt32Slot(dst.slot)[row] = static_cast<uint32_t>(WideIntLow64(ReadFlatAsInt128(arena, src, row)));
			break;
		case PhysicalType::INT64:
			arena.EnsureInt64Slot(dst.slot)[row] = NarrowCopyToInt64(src, ReadFlatAsInt128(arena, src, row));
			break;
		case PhysicalType::INT128:
			arena.EnsureInt128Slot(dst.slot)[row] = ReadFlatAsInt128(arena, src, row);
			break;
		case PhysicalType::FLOAT32:
			arena.EnsureFloat32Slot(dst.slot)[row] = static_cast<float>(ReadFlatAsDouble(arena, src, row));
			break;
		case PhysicalType::FLOAT64:
			arena.EnsureDoubleSlot(dst.slot)[row] = ReadFlatAsDouble(arena, src, row);
			break;
		case PhysicalType::STRING:
			arena.ShareStringBuffers(dst.slot, src.slot);
			arena.EnsureStringSlot(dst.slot)[row] = arena.TryStringSlot(src.slot)[row];
			break;
		default:
			throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported WriteSingleRowFromFlat bank");
	}
}

template <typename T>
static void
SplitCaseTakenRows(MaskFrame &frame,
				   const EvalValidityMask *c_v,
				   bool c_all_valid,
				   const T *c_vals) noexcept
{
	uint16_t new_rem = 0;
	for (uint16_t i = 0; i < frame.remaining_count; ++i)
	{
		const uint16_t row = frame.remaining[i];
		if ((c_all_valid || c_v->row_is_valid(row)) && c_vals[row] != 0)
			frame.taken[frame.taken_count++] = row;
		else
			frame.remaining[new_rem++] = row;
	}
	frame.remaining_count = new_rem;
}

struct SelectionCtxGuard {
	EvalCtx &ctx;
	const uint16_t *saved_override;
	uint16_t saved_count;
	bool saved_partial;

	explicit SelectionCtxGuard(EvalCtx &c) noexcept
		: ctx(c),
		  saved_override(c.active_rows_override),
		  saved_count(c.active_count_override),
		  saved_partial(c.partial_selection) {}

	~SelectionCtxGuard() noexcept
	{
		ctx.active_rows_override = saved_override;
		ctx.active_count_override = saved_count;
		ctx.partial_selection = saved_partial;
	}
};

static uint16_t
CopyActiveRowsToSel(const EvalCtx &ctx, const EvalBatch &batch, uint16_t *dst_sel) noexcept
{
	if (ctx.active_rows_override != nullptr)
	{
		const uint16_t n = ctx.active_count_override;
		if (n > 0 && dst_sel != ctx.active_rows_override)
			std::memcpy(dst_sel, ctx.active_rows_override, static_cast<size_t>(n) * sizeof(uint16_t));
		return n;
	}
	if (batch.has_selection)
	{
		const uint16_t n = batch.sel_count;
		if (n > 0 && dst_sel != batch.sel_rows)
			std::memcpy(dst_sel, batch.sel_rows, static_cast<size_t>(n) * sizeof(uint16_t));
		return n;
	}
	const uint16_t n = batch.physical_count;
	for (uint16_t r = 0; r < n; ++r)
		dst_sel[r] = r;
	return n;
}

static bool
ReadConstantSlotAsBool(const EvalBatchArena &arena, uint16_t slot)
{
	if (arena.ConstantIsNull(slot))
		return false;
	switch (arena.ConstantBankType(slot))
	{
		case PhysicalType::INT8:   return arena.ConstantUInt8(slot) != 0;
		case PhysicalType::INT16:  return arena.ConstantInt16(slot) != 0;
		case PhysicalType::INT32:  return arena.ConstantInt32(slot) != 0;
		case PhysicalType::UINT32: return arena.ConstantUInt32(slot) != 0;
		case PhysicalType::INT64:  return arena.ConstantInt64(slot) != 0;
		case PhysicalType::INT128: return WideIntLow64(arena.ConstantInt128(slot)) != 0;
		default:                   return false;
	}
}

template <typename SlotT>
static uint16_t
CompactNonZeroActiveRows(const EvalCtx &ctx,
						 EvalBatch &batch,
						 const EvalValidityMask *bv,
						 bool has_nulls,
						 const SlotT *ptr,
						 uint16_t *dst_sel)
{
	uint16_t out_n = 0;
	if (!has_nulls)
	{
		if (batch.IsDenseFlat(ctx))
		{
			const uint16_t n = batch.physical_count;
			for (uint16_t r = 0; r < n; ++r)
			{
				dst_sel[out_n] = r;
				out_n += (ptr[r] != 0) ? 1 : 0;
			}
			return out_n;
		}
		batch.ForEachActiveRow(ctx, [&](uint16_t row) {
			if (ptr[row] != 0)
				dst_sel[out_n++] = row;
		});
		return out_n;
	}
	batch.ForEachActiveRow(ctx, [&](uint16_t row) {
		if (bv->row_is_valid(row) && ptr[row] != 0)
			dst_sel[out_n++] = row;
	});
	return out_n;
}

static uint16_t
SelectFromBoolSlot(const EvalCtx &ctx,
				   EvalBatch &batch,
				   EvalBatchArena &arena,
				   uint16_t bool_slot,
				   const StepOperand *out_op,
				   uint16_t *dst_sel)
{
	if (arena.HasDictionary(bool_slot))
		arena.MaterializeDictionary(bool_slot, batch.physical_count);
	const EvalValidityMask *bv = arena.TryValiditySlot(bool_slot);
	const bool has_nulls = (bv != nullptr && !bv->is_all_valid());

	const PhysicalType hint_bank =
		(out_op != nullptr) ? out_op->BankType() : PhysicalType::INT8;
	if (hint_bank == PhysicalType::INT8)
	{
		if (const uint8_t *p = arena.TryUInt8Slot(bool_slot))
			return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	}
	else if (hint_bank == PhysicalType::INT16)
	{
		if (const int16_t *p = arena.TryInt16Slot(bool_slot))
			return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	}
	else if (hint_bank == PhysicalType::INT32)
	{
		if (const int32_t *p = arena.TryInt32Slot(bool_slot))
			return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	}
	else if (hint_bank == PhysicalType::UINT32)
	{
		if (const uint32_t *p = arena.TryUInt32Slot(bool_slot))
			return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	}
	else if (hint_bank == PhysicalType::INT64)
	{
		if (const int64_t *p = arena.TryInt64Slot(bool_slot))
			return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	}

	if (const uint8_t *p = arena.TryUInt8Slot(bool_slot))
		return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	if (const int32_t *p = arena.TryInt32Slot(bool_slot))
		return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	if (const int64_t *p = arena.TryInt64Slot(bool_slot))
		return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	if (const int16_t *p = arena.TryInt16Slot(bool_slot))
		return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	if (const uint32_t *p = arena.TryUInt32Slot(bool_slot))
		return CompactNonZeroActiveRows(ctx, batch, bv, has_nulls, p, dst_sel);
	return 0;
}

static void
ExecuteRangeImpl(EvalCtx &ctx,
				 EvalBatch &batch,
				 const ExprProgram &program,
				 uint16_t first_step,
				 uint16_t n_steps,
				 uint8_t precomputed_slice_flags);

}  // namespace

uint16_t
ExprExecutor::Select(EvalCtx &ctx,
					 EvalBatch &batch,
					 const ExprProgram &program,
					 uint16_t *out_sel)
{
	const uint16_t initial_count = batch.ActiveCount(ctx);
	if (initial_count == 0 || batch.arena == nullptr || out_sel == nullptr)
		return 0;
	if (batch.physical_count > kMaxChunkRows)
		throw CoreEvalError(CoreErrorCode::INTERNAL, "EvalBatch physical_count exceeds kMaxChunkRows");
	const auto exprs = program.ExprsView();
	const auto steps = program.StepsView();
	if (exprs.empty())
		return CopyActiveRowsToSel(ctx, batch, out_sel);

	ctx.decimal_special_seen = decimal_special::Seen();
	SelectionCtxGuard guard(ctx);
	EvalBatchArena &arena = *batch.arena;
	uint16_t buf_a[kMaxChunkRows];
	uint16_t buf_b[kMaxChunkRows];
	uint16_t *cur_sel = nullptr;
	uint16_t cur_count = initial_count;

	const size_t n_exprs = exprs.size();
	for (size_t i = 0; i < n_exprs; ++i)
	{
		const BoundExprDesc &expr = exprs[i];
		if (static_cast<size_t>(expr.first_step_idx) + expr.n_steps > steps.size())
			throw CoreEvalError(CoreErrorCode::INTERNAL, "expression step range exceeds program tape");

		const uint8_t slice_flags = program.GetExprSliceFlags(i);
		const bool is_last = (i + 1 == n_exprs);
		const bool out_aliases_input =
			(out_sel == ctx.active_rows_override) ||
			(ctx.active_rows_override == nullptr && batch.has_selection && out_sel == batch.sel_rows);
		uint16_t *dst_sel = (is_last && !out_aliases_input)
			? out_sel
			: ((cur_sel == buf_a) ? buf_b : buf_a);

		if (expr.n_steps > 0)
		{
			const SerializedExprStep &last_step =
				steps[static_cast<size_t>(expr.first_step_idx) + expr.n_steps - 1];
			if (last_step.kind == StepKind::CALL_SCALAR)
			{
				if (last_step.func_binding_idx >= program.resolved_funcs.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "unresolved scalar function binding");
				const ResolvedFuncTarget &target = program.resolved_funcs[last_step.func_binding_idx];
				if (target.select_fn != nullptr && (slice_flags & kExprSliceAny) == 0)
				{
					if (expr.n_steps > 1)
					{
						ExecuteRangeImpl(ctx,
										 batch,
										 program,
										 expr.first_step_idx,
										 static_cast<uint16_t>(expr.n_steps - 1),
										 kExprSliceNone);
					}
					const uint16_t new_count =
						target.select_fn(ctx, batch, last_step, program, dst_sel);
					if (new_count == 0)
						return 0;
					cur_sel = dst_sel;
					cur_count = new_count;
					if (!is_last)
					{
						ctx.active_rows_override = cur_sel;
						ctx.active_count_override = cur_count;
						ctx.partial_selection = true;
					}
					continue;
				}
			}
			ExecuteRangeImpl(ctx, batch, program, expr.first_step_idx, expr.n_steps, slice_flags);
		}

		const StepOperand *last_out_op = (expr.n_steps > 0)
			? &steps[static_cast<size_t>(expr.first_step_idx) + expr.n_steps - 1].out
			: nullptr;
		const uint16_t bool_slot = (last_out_op != nullptr)
			? last_out_op->slot
			: expr.output_slot;

		if (arena.IsConstant(bool_slot))
		{
			if (!ReadConstantSlotAsBool(arena, bool_slot))
				return 0;
			if (!is_last)
				continue;
			if (cur_sel != nullptr)
			{
				if (cur_sel != out_sel)
					std::memcpy(out_sel, cur_sel, static_cast<size_t>(cur_count) * sizeof(uint16_t));
				return cur_count;
			}
			return CopyActiveRowsToSel(ctx, batch, out_sel);
		}

		const uint16_t new_count =
			SelectFromBoolSlot(ctx, batch, arena, bool_slot, last_out_op, dst_sel);
		if (new_count == 0)
			return 0;
		cur_sel = dst_sel;
		cur_count = new_count;
		if (!is_last)
		{
			ctx.active_rows_override = cur_sel;
			ctx.active_count_override = cur_count;
			ctx.partial_selection = true;
		}
	}

	if (cur_sel == nullptr)
		return CopyActiveRowsToSel(ctx, batch, out_sel);
	if (cur_sel != out_sel)
		std::memcpy(out_sel, cur_sel, static_cast<size_t>(cur_count) * sizeof(uint16_t));
	return cur_count;
}

void
ExprExecutor::ExecuteExpr(EvalCtx &ctx,
						  EvalBatch &batch,
						  const ExprProgram &program,
						  size_t expr_idx)
{
	if (batch.ActiveCount(ctx) == 0 || batch.arena == nullptr)
		return;
	const auto exprs = program.ExprsView();
	const auto steps = program.StepsView();
	if (expr_idx >= exprs.size())
		throw CoreEvalError(CoreErrorCode::INTERNAL, "expression index exceeds program table");
	const BoundExprDesc &expr = exprs[expr_idx];
	if (static_cast<size_t>(expr.first_step_idx) + expr.n_steps > steps.size())
		throw CoreEvalError(CoreErrorCode::INTERNAL, "expression step range exceeds program tape");
	if (expr.n_steps == 0)
		return;
	ExecuteRangeImpl(
		ctx, batch, program, expr.first_step_idx, expr.n_steps, program.GetExprSliceFlags(expr_idx));
}

void
ExprExecutor::Execute(EvalCtx &ctx, EvalBatch &batch, const ExprProgram &program)
{
	if (batch.ActiveCount(ctx) == 0 || batch.arena == nullptr)
		return;

	const auto exprs = program.ExprsView();
	for (size_t i = 0; i < exprs.size(); ++i)
		ExecuteExpr(ctx, batch, program, i);
}

void
ExprExecutor::ExecuteRange(EvalCtx &ctx,
						   EvalBatch &batch,
						   const ExprProgram &program,
						   uint16_t first_step,
						   uint16_t n_steps)
{
	ExecuteRangeImpl(
		ctx, batch, program, first_step, n_steps, program.ComputeRangeSliceFlags(first_step, n_steps));
}

namespace {

void
ExecuteRangeImpl(EvalCtx &ctx,
				 EvalBatch &batch,
				 const ExprProgram &program,
				 uint16_t first_step,
				 uint16_t n_steps,
				 uint8_t precomputed_slice_flags)
{
	const uint16_t active_n = batch.ActiveCount(ctx);
	if (n_steps == 0 || active_n == 0 || batch.arena == nullptr)
		return;

	const auto steps = program.StepsView();
	const auto const_bytes = program.ConstBytesView();
	if (static_cast<size_t>(first_step) + n_steps > steps.size())
		throw CoreEvalError(CoreErrorCode::INTERNAL, "expression step range exceeds program tape");
	const uint16_t end_step = static_cast<uint16_t>(first_step + n_steps);

	/*
	 * PostgreSQL evaluates expressions tuple-at-a-time: when a single expression
	 * contains two or more potentially-throwing scalar calls (e.g.
	 * `convert_from(convert_to(x, enc_a), enc_b)`), row 0's outer error must take
	 * precedence over row r > 0's inner error.
	 * - When any step is a HOST_ADAPTER call (or writes over an external input
	 *   slot), slice 1 active row at a time upfront (host calls already execute
	 *   per-row and never emit DICTIONARY vectors).
	 * - For pure-native programs, keep full vectorized and dictionary-domain
	 *   execution on the fast path, and replay 1 row at a time only if a
	 *   CoreEvalError is actually thrown on a multi-row batch.
	 */
	bool need_native_error_order_replay = false;
	auto run_sliced_per_row = [&]() {
		if (batch.physical_count > kMaxChunkRows)
			throw CoreEvalError(CoreErrorCode::INTERNAL,
								"EvalBatch physical_count exceeds kMaxChunkRows");
		EvalBatchArena &slice_arena = *batch.arena;
		uint16_t rows[kMaxChunkRows];
		const uint16_t n = CopyActiveRowsToSel(ctx, batch, rows);

		std::vector<uint16_t> live_in_slots;
		std::vector<uint16_t> written_slots;
		std::vector<uint16_t> internal_scratch_slots;
		std::vector<std::pair<uint16_t, ColumnVector>> saved_clobbered_inputs;
		auto contains_u16 = [](const std::vector<uint16_t> &vec, uint16_t v) noexcept {
			return std::find(vec.begin(), vec.end(), v) != vec.end();
		};
		for (uint16_t idx = first_step; idx < end_step; ++idx)
		{
			const SerializedExprStep &st = steps[idx];
			for (uint8_t a = 0; a < st.n_args; ++a)
			{
				const uint16_t aslot = program.GetArg(st, a).slot;
				if (!contains_u16(written_slots, aslot) && !contains_u16(live_in_slots, aslot))
					live_in_slots.push_back(aslot);
			}
			const uint16_t oslot = st.out.slot;
			if (!contains_u16(written_slots, oslot))
				written_slots.push_back(oslot);
			if (contains_u16(live_in_slots, oslot))
			{
				bool already_saved = false;
				for (const auto &kv : saved_clobbered_inputs)
				{
					if (kv.first == oslot)
					{
						already_saved = true;
						break;
					}
				}
				if (!already_saved)
				{
					ColumnVector snap;
					snap.Reference(slice_arena.Col(oslot));
					saved_clobbered_inputs.emplace_back(oslot, std::move(snap));
				}
			}
			else if (IsExprScratchSlot(oslot) && !contains_u16(internal_scratch_slots, oslot))
			{
				internal_scratch_slots.push_back(oslot);
			}
		}

		const StepOperand &final_out = steps[end_step - 1].out;
		const PhysicalType final_bank = final_out.BankType();
		ColumnVector &orig_final = slice_arena.Col(final_out.slot);
		ColumnVector acc_col(orig_final.pool(), final_bank, orig_final.capacity());
		const bool preserve_inactive_final =
			!IsExprScratchSlot(final_out.slot) &&
			orig_final.is_active() &&
			orig_final.ptype() == final_bank &&
			n < batch.physical_count;
		if (preserve_inactive_final)
		{
			acc_col.DeepCopyFrom(orig_final, batch.physical_count);
			acc_col.Flatten(batch.physical_count);
			acc_col.set_dec_may_have_special(orig_final.dec_may_have_special());
		}
		else
		{
			acc_col.InitializeFlat(final_bank, false);
			acc_col.set_dec_may_have_special(false);
		}
		bool acc_has_null = acc_col.HasNulls(batch.physical_count);

		SelectionCtxGuard slice_guard(ctx);
		for (uint16_t i = 0; i < n; ++i)
		{
			for (const auto &kv : saved_clobbered_inputs)
				slice_arena.Col(kv.first).Reference(kv.second);
			for (uint16_t s : internal_scratch_slots)
			{
				if (ColumnVector *sc = slice_arena.TryCol(s))
					sc->PrepareForReuse();
			}
			if (!IsExprScratchSlot(final_out.slot) && !contains_u16(live_in_slots, final_out.slot))
			{
				slice_arena.ClearConstant(final_out.slot);
				EnsureFlatSlotInitialized(slice_arena, final_out);
			}

			const uint16_t r = rows[i];
			ctx.active_rows_override = &rows[i];
			ctx.active_count_override = 1;
			ctx.partial_selection = true;
			ExecuteRangeImpl(ctx, batch, program, first_step, n_steps, kExprSliceNone);

			const ColumnVector &cur_out = slice_arena.Col(final_out.slot);
			if (cur_out.dec_may_have_special())
				acc_col.set_dec_may_have_special(true);
			if (!cur_out.is_active() || cur_out.IsNull(r))
			{
				acc_col.SetNull(r);
				acc_has_null = true;
				continue;
			}
			if (acc_has_null)
				acc_col.SetValid(r);
			switch (final_bank)
			{
				case PhysicalType::INT8:
					acc_col.EnsureWritableFlat<uint8_t>()[r] = cur_out.GetValue<uint8_t>(r);
					break;
				case PhysicalType::INT16:
					acc_col.EnsureWritableFlat<int16_t>()[r] = cur_out.GetValue<int16_t>(r);
					break;
				case PhysicalType::INT32:
					acc_col.EnsureWritableFlat<int32_t>()[r] = cur_out.GetValue<int32_t>(r);
					break;
				case PhysicalType::UINT32:
					acc_col.EnsureWritableFlat<uint32_t>()[r] = cur_out.GetValue<uint32_t>(r);
					break;
				case PhysicalType::INT64:
					acc_col.EnsureWritableFlat<int64_t>()[r] = cur_out.GetValue<int64_t>(r);
					break;
				case PhysicalType::INT128:
					acc_col.EnsureWritableFlat<NumericWideInt>()[r] = cur_out.GetValue<NumericWideInt>(r);
					break;
				case PhysicalType::FLOAT32:
					acc_col.EnsureWritableFlat<float>()[r] = cur_out.GetValue<float>(r);
					break;
				case PhysicalType::FLOAT64:
					acc_col.EnsureWritableFlat<double>()[r] = cur_out.GetValue<double>(r);
					break;
				case PhysicalType::STRING:
				{
					const YaapStringView sv = cur_out.GetStringRef(r);
					acc_col.EnsureWritableFlat<YaapStringView>()[r] =
						sv.is_inline() ? sv : acc_col.StoreString(sv.data(), sv.len);
					break;
				}
				default:
					throw CoreEvalError(CoreErrorCode::INTERNAL,
										"unsupported final bank in run_sliced_per_row");
			}
		}
		slice_arena.Col(final_out.slot) = std::move(acc_col);
	};
	if (active_n > 1 && ctx.active_count_override != 1)
	{
		if ((precomputed_slice_flags & kExprSliceNeedsPerRow) != 0)
		{
			run_sliced_per_row();
			return;
		}
		need_native_error_order_replay =
			(precomputed_slice_flags & kExprSliceNeedsNativeErrReplay) != 0;
	}

	try
	{

	ctx.decimal_special_seen = decimal_special::Seen();
	SelectionCtxGuard sel_guard(ctx);
	EvalBatchArena &arena = *batch.arena;
	MaskFramePool local_mask_pool;
	MaskFramePool *pool = (ctx.mask_frame_pool != nullptr) ? ctx.mask_frame_pool : &local_mask_pool;
	const size_t base_mask_depth = pool->depth;
	struct MaskFrameDepthGuard {
		MaskFramePool *p;
		size_t d;
		~MaskFrameDepthGuard() noexcept { p->ResetDepth(d); }
	} mask_depth_guard{pool, base_mask_depth};
	auto active_frame = [&]() -> MaskFrame * {
		return pool->Top(base_mask_depth);
	};
	const uint16_t range_final_out_slot = steps[end_step - 1].out.slot;
	auto can_emit_const_slot = [&](uint16_t slot) noexcept -> bool {
		if (ctx.active_rows_override == nullptr && !ctx.partial_selection)
			return true;
		if (!IsExprScratchSlot(slot) || slot == range_final_out_slot)
			return false;
		for (size_t fi = base_mask_depth; fi < pool->depth; ++fi)
		{
			if (pool->frames[fi]->out_slot == slot)
				return false;
		}
		return true;
	};

	/* Defense in depth for the per-vector property: once the query has a special
	 * NUMERIC value, every DECIMAL step output starts as "may hold one" and the
	 * kernels promise "holds none" as they write.  An output slot that is also an
	 * input of its own step (in place) keeps the promise of its producer. */
	if (ctx.decimal_special_seen)
	{
		for (uint16_t idx = first_step; idx < end_step; ++idx)
		{
			const SerializedExprStep &step = steps[idx];
			if (step.out.type.id != LogicalTypeId::DECIMAL)
				continue;
			bool in_place = false;
			for (uint8_t a = 0; a < step.n_args; ++a)
				in_place |= (program.GetArg(step, a).slot == step.out.slot);
			if (!in_place)
				arena.SetDecimalMayHaveSpecial(step.out.slot, true);
		}
	}

	for (uint16_t idx = first_step; idx < end_step; ++idx)
	{
		const SerializedExprStep &step = steps[idx];
		switch (step.kind)
		{
			case StepKind::CONST_UINT8:
			{
				const uint8_t c = static_cast<uint8_t>(step.imm_u64);
				if (can_emit_const_slot(step.out.slot))
					arena.SetUInt8Constant(step.out.slot, c, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<uint8_t, &EvalBatchArena::EnsureUInt8Slot>(
						arena, batch, ctx, step.out.slot, c, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_INT16:
			{
				const int16_t c = static_cast<int16_t>(step.imm_u64);
				if (can_emit_const_slot(step.out.slot))
					arena.SetInt16Constant(step.out.slot, c, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<int16_t, &EvalBatchArena::EnsureInt16Slot>(
						arena, batch, ctx, step.out.slot, c, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_INT32:
			{
				const int32_t c = static_cast<int32_t>(step.imm_u64);
				if (can_emit_const_slot(step.out.slot))
					arena.SetInt32Constant(step.out.slot, c, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<int32_t, &EvalBatchArena::EnsureInt32Slot>(
						arena, batch, ctx, step.out.slot, c, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_UINT32:
			{
				const uint32_t c = static_cast<uint32_t>(step.imm_u64);
				if (can_emit_const_slot(step.out.slot))
					arena.SetUInt32Constant(step.out.slot, c, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<uint32_t, &EvalBatchArena::EnsureUInt32Slot>(
						arena, batch, ctx, step.out.slot, c, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_INT64:
			{
				const int64_t c = static_cast<int64_t>(step.imm_u64);
				const bool is_decimal = (step.out.type.id == LogicalTypeId::DECIMAL);
				if (is_decimal && IsDecimalSpecial(c))
					decimal_special::Note();
				if (can_emit_const_slot(step.out.slot))
					arena.SetInt64Constant(step.out.slot, c, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<int64_t, &EvalBatchArena::EnsureInt64Slot>(
						arena, batch, ctx, step.out.slot, c, arena.EnsureValiditySlot(step.out.slot));
					if (is_decimal)
						arena.SetDecimalMayHaveSpecial(step.out.slot, IsDecimalSpecial(c));
				}
				if (is_decimal && IsDecimalSpecial(c))
					ctx.decimal_special_seen = true;
				break;
			}

			case StepKind::CONST_INT128:
			{
				if (static_cast<size_t>(step.const_offset) + sizeof(NumericWideInt) > const_bytes.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "CONST_INT128 offset out of bounds");
				NumericWideInt w{};
				std::memcpy(&w, const_bytes.data() + step.const_offset, sizeof(NumericWideInt));
				const bool is_decimal = (step.out.type.id == LogicalTypeId::DECIMAL);
				if (is_decimal && IsDecimalSpecial(w))
					decimal_special::Note();
				if (can_emit_const_slot(step.out.slot))
					arena.SetInt128Constant(step.out.slot, w, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<NumericWideInt, &EvalBatchArena::EnsureInt128Slot>(
						arena, batch, ctx, step.out.slot, w, arena.EnsureValiditySlot(step.out.slot));
					if (is_decimal)
						arena.SetDecimalMayHaveSpecial(step.out.slot, IsDecimalSpecial(w));
				}
				if (is_decimal && IsDecimalSpecial(w))
					ctx.decimal_special_seen = true;
				break;
			}

			case StepKind::CONST_FLOAT32:
			{
				const uint32_t bits = static_cast<uint32_t>(step.imm_u64);
				float f = 0.0f;
				std::memcpy(&f, &bits, sizeof(float));
				if (can_emit_const_slot(step.out.slot))
					arena.SetFloat32Constant(step.out.slot, f, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<float, &EvalBatchArena::EnsureFloat32Slot>(
						arena, batch, ctx, step.out.slot, f, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_FLOAT64:
			{
				double d = 0.0;
				std::memcpy(&d, &step.imm_u64, sizeof(double));
				if (can_emit_const_slot(step.out.slot))
					arena.SetDoubleConstant(step.out.slot, d, false);
				else
				{
					arena.ClearConstant(step.out.slot);
					FillConstantScalarRows<double, &EvalBatchArena::EnsureDoubleSlot>(
						arena, batch, ctx, step.out.slot, d, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_BYTES:
			{
				if (step.const_len > 0 &&
					static_cast<size_t>(step.const_offset) + step.const_len > const_bytes.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "CONST_BYTES offset out of bounds");
				const char *ptr = step.const_len > 0 ? (const_bytes.data() + step.const_offset) : "";
				if (can_emit_const_slot(step.out.slot))
				{
					arena.SetStringConstant(step.out.slot, ptr, step.const_len, false);
				}
				else
				{
					arena.ClearConstant(step.out.slot);
					const EvalStringRef ref = arena.StoreColumnStringBytes(step.out.slot, ptr, step.const_len);
					FillConstantScalarRows<EvalStringRef, &EvalBatchArena::EnsureStringSlot>(
						arena, batch, ctx, step.out.slot, ref, arena.EnsureValiditySlot(step.out.slot));
				}
				break;
			}

			case StepKind::CONST_NULL:
				if (can_emit_const_slot(step.out.slot))
				{
					EmitNullConstant(arena, step.out);
				}
				else
				{
					EnsureFlatSlotInitialized(arena, step.out);
					EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
					batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_v->set_null(row); });
				}
				break;

			case StepKind::LOAD_RUNTIME_PARAM:
			{
				if (ctx.runtime_params.entries == nullptr ||
					step.imm_u64 >= ctx.runtime_params.count)
					throw CoreEvalError(CoreErrorCode::INTERNAL,
										"LOAD_RUNTIME_PARAM slot out of bounds");
				const RuntimeParamEntry &ent = ctx.runtime_params.entries[step.imm_u64];
				if (ent.is_null != 0)
				{
					if (can_emit_const_slot(step.out.slot))
					{
						EmitNullConstant(arena, step.out);
					}
					else
					{
						EnsureFlatSlotInitialized(arena, step.out);
						EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
						batch.ForEachActiveRow(ctx, [&](uint16_t row) { out_v->set_null(row); });
					}
					break;
				}
				const PhysicalType out_bank = step.out.BankType();
				const bool is_decimal = (step.out.type.id == LogicalTypeId::DECIMAL);
				switch (out_bank)
				{
					case PhysicalType::INT8:
						if (can_emit_const_slot(step.out.slot))
							arena.SetUInt8Constant(step.out.slot, ent.val.u8, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<uint8_t, &EvalBatchArena::EnsureUInt8Slot>(
								arena, batch, ctx, step.out.slot, ent.val.u8,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::INT16:
						if (can_emit_const_slot(step.out.slot))
							arena.SetInt16Constant(step.out.slot, ent.val.i16, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<int16_t, &EvalBatchArena::EnsureInt16Slot>(
								arena, batch, ctx, step.out.slot, ent.val.i16,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::INT32:
						if (can_emit_const_slot(step.out.slot))
							arena.SetInt32Constant(step.out.slot, ent.val.i32, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<int32_t, &EvalBatchArena::EnsureInt32Slot>(
								arena, batch, ctx, step.out.slot, ent.val.i32,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::UINT32:
						if (can_emit_const_slot(step.out.slot))
							arena.SetUInt32Constant(step.out.slot, ent.val.u32, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<uint32_t, &EvalBatchArena::EnsureUInt32Slot>(
								arena, batch, ctx, step.out.slot, ent.val.u32,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::INT64:
					{
						const int64_t c = ent.val.i64;
						const bool sp = is_decimal && (ent.is_decimal_special != 0 || IsDecimalSpecial(c));
						if (sp)
							decimal_special::Note();
						if (can_emit_const_slot(step.out.slot))
							arena.SetInt64Constant(step.out.slot, c, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<int64_t, &EvalBatchArena::EnsureInt64Slot>(
								arena, batch, ctx, step.out.slot, c,
								arena.EnsureValiditySlot(step.out.slot));
							if (is_decimal)
								arena.SetDecimalMayHaveSpecial(step.out.slot, sp);
						}
						if (sp)
							ctx.decimal_special_seen = true;
						break;
					}
					case PhysicalType::INT128:
					{
						const NumericWideInt w = ent.val.i128;
						const bool sp = is_decimal && (ent.is_decimal_special != 0 || IsDecimalSpecial(w));
						if (sp)
							decimal_special::Note();
						if (can_emit_const_slot(step.out.slot))
							arena.SetInt128Constant(step.out.slot, w, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<NumericWideInt, &EvalBatchArena::EnsureInt128Slot>(
								arena, batch, ctx, step.out.slot, w,
								arena.EnsureValiditySlot(step.out.slot));
							if (is_decimal)
								arena.SetDecimalMayHaveSpecial(step.out.slot, sp);
						}
						if (sp)
							ctx.decimal_special_seen = true;
						break;
					}
					case PhysicalType::FLOAT32:
						if (can_emit_const_slot(step.out.slot))
							arena.SetFloat32Constant(step.out.slot, ent.val.f32, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<float, &EvalBatchArena::EnsureFloat32Slot>(
								arena, batch, ctx, step.out.slot, ent.val.f32,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::FLOAT64:
						if (can_emit_const_slot(step.out.slot))
							arena.SetDoubleConstant(step.out.slot, ent.val.f64, false);
						else
						{
							arena.ClearConstant(step.out.slot);
							FillConstantScalarRows<double, &EvalBatchArena::EnsureDoubleSlot>(
								arena, batch, ctx, step.out.slot, ent.val.f64,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					case PhysicalType::STRING:
					{
						if (ent.str_len > 0 &&
							(ctx.runtime_params.str_blob == nullptr ||
							 static_cast<size_t>(ent.str_offset) + ent.str_len >
								 ctx.runtime_params.str_blob_len))
							throw CoreEvalError(CoreErrorCode::INTERNAL,
												"LOAD_RUNTIME_PARAM string slice out of bounds");
						const char *ptr = ent.str_len > 0
							? (ctx.runtime_params.str_blob + ent.str_offset)
							: "";
						if (can_emit_const_slot(step.out.slot))
						{
							arena.SetStringConstant(step.out.slot, ptr, ent.str_len, false);
						}
						else
						{
							arena.ClearConstant(step.out.slot);
							const EvalStringRef ref =
								arena.StoreColumnStringBytes(step.out.slot, ptr, ent.str_len);
							FillConstantScalarRows<EvalStringRef, &EvalBatchArena::EnsureStringSlot>(
								arena, batch, ctx, step.out.slot, ref,
								arena.EnsureValiditySlot(step.out.slot));
						}
						break;
					}
					default:
						throw CoreEvalError(CoreErrorCode::INTERNAL,
											"LOAD_RUNTIME_PARAM unsupported bank type");
				}
				break;
			}

			case StepKind::COPY_SLOT:
				if (step.n_args >= 1)
					CopySlotActiveRows(ctx, batch, program.GetArg(step, 0), step.out);
				break;

			case StepKind::CALL_SCALAR:
			{
				if (step.func_binding_idx >= program.resolved_funcs.size())
					throw CoreEvalError(CoreErrorCode::INTERNAL, "unresolved scalar function binding");
				const ResolvedFuncTarget &target = program.resolved_funcs[step.func_binding_idx];
				if (target.native_fn != nullptr)
					target.native_fn(ctx, batch, step, program);
				else if (target.host_fn != nullptr)
				{
					target.host_fn->Execute(ctx, batch, step, program);
					ctx.decimal_special_seen = decimal_special::Seen();
				}
				else
					throw CoreEvalError(CoreErrorCode::INTERNAL, "unresolved scalar function binding");
				break;
			}

			case StepKind::MASK_CASE_BEGIN:
			{
				MaskFrame *frame = pool->Push();
				frame->parent_override = ctx.active_rows_override;
				frame->parent_count = ctx.active_count_override;
				frame->parent_partial = ctx.partial_selection;
				frame->out_slot = step.out.slot;
				frame->taken_count = 0;

				arena.ClearConstant(step.out.slot);
				EnsureFlatSlotInitialized(arena, step.out);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);
				/* Every row starts out NULL; each commit merges what its branch may hold. */
				arena.SetDecimalMayHaveSpecial(step.out.slot, false);

				if (batch.IsDenseFlat(ctx))
				{
					const uint16_t n = batch.physical_count;
					for (uint16_t i = 0; i < n; ++i)
						frame->remaining[i] = i;
					frame->remaining_count = n;
					out_v->set_all_null(n);
				}
				else
				{
					uint16_t rem = 0;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						frame->remaining[rem++] = row;
					});
					frame->remaining_count = rem;
					for (uint16_t i = 0; i < rem; ++i)
						out_v->set_null(frame->remaining[i]);
				}

				ctx.active_rows_override = frame->remaining;
				ctx.active_count_override = frame->remaining_count;
				ctx.partial_selection = true;
				break;
			}

			case StepKind::MASK_CASE_THEN:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_THEN without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				const StepOperand &cond_op = program.GetArg(step, 0);
				frame.taken_count = 0;

				if (arena.IsConstant(cond_op.slot))
				{
					const bool cond_true = !arena.ConstantIsNull(cond_op.slot) &&
						(WideIntLow64(ReadConstantAsInt128(arena, cond_op)) != 0);
					if (cond_true)
					{
						std::memcpy(frame.taken,
									frame.remaining,
									frame.remaining_count * sizeof(uint16_t));
						frame.taken_count = frame.remaining_count;
						frame.remaining_count = 0;
					}
				}
				else
				{
					if (arena.HasDictionary(cond_op.slot))
						arena.MaterializeDictionary(cond_op.slot, batch.physical_count);
					const EvalValidityMask *c_v = arena.TryValiditySlot(cond_op.slot);
					const bool c_all_valid = (c_v == nullptr || c_v->is_all_valid());
					switch (cond_op.BankType())
					{
						case PhysicalType::INT8:
							SplitCaseTakenRows(frame, c_v, c_all_valid, arena.ReadFlatTypedSlot<uint8_t>(cond_op.slot, batch.physical_count));
							break;
						case PhysicalType::INT16:
							SplitCaseTakenRows(frame, c_v, c_all_valid, arena.ReadFlatTypedSlot<int16_t>(cond_op.slot, batch.physical_count));
							break;
						case PhysicalType::INT32:
							SplitCaseTakenRows(frame, c_v, c_all_valid, arena.ReadFlatTypedSlot<int32_t>(cond_op.slot, batch.physical_count));
							break;
						case PhysicalType::INT64:
							SplitCaseTakenRows(frame, c_v, c_all_valid, arena.ReadFlatTypedSlot<int64_t>(cond_op.slot, batch.physical_count));
							break;
						default:
							throw CoreEvalError(CoreErrorCode::INTERNAL, "unsupported MASK_CASE_THEN condition bank");
					}
				}

				if (frame.taken_count == 0)
				{
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.imm_u64));
					ctx.active_rows_override = frame.remaining;
					ctx.active_count_override = frame.remaining_count;
				}
				else
				{
					ctx.active_rows_override = frame.taken;
					ctx.active_count_override = frame.taken_count;
				}
				break;
			}

			case StepKind::MASK_CASE_COMMIT_BRANCH:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_COMMIT_BRANCH without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				if (step.n_args >= 1 && ctx.active_count_override > 0)
				{
					const StepOperand &val_op = program.GetArg(step, 0);
					CopySlotActiveRows(ctx, batch, val_op, step.out);
					if ((ctx.decimal_special_seen && val_op.type.id == LogicalTypeId::DECIMAL &&
						   arena.DecimalMayHaveSpecial(val_op.slot)))
						arena.SetDecimalMayHaveSpecial(step.out.slot, true);
				}
				ctx.active_rows_override = frame.remaining;
				ctx.active_count_override = frame.remaining_count;
				if (frame.remaining_count == 0 && step.imm_u64 > 0)
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.imm_u64));
				break;
			}

			case StepKind::MASK_COALESCE_COMMIT:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_COALESCE_COMMIT without MASK_CASE_BEGIN");
				MaskFrame &frame = *fp;
				const StepOperand &cand_op = program.GetArg(step, 0);
				EvalValidityMask *dst_v = arena.EnsureValiditySlot(step.out.slot);

				if (arena.IsConstant(cand_op.slot))
				{
					if (!arena.ConstantIsNull(cand_op.slot))
					{
						for (uint16_t i = 0; i < frame.remaining_count; ++i)
							WriteSingleRowFromConstant(arena, cand_op, step.out, frame.remaining[i], dst_v);
						frame.remaining_count = 0;
					}
				}
				else
				{
					if (arena.HasDictionary(cand_op.slot))
						arena.MaterializeDictionary(cand_op.slot, batch.physical_count);
					const EvalValidityMask *c_v = arena.TryValiditySlot(cand_op.slot);
					const bool c_all_valid = (c_v == nullptr || c_v->is_all_valid());
					uint16_t new_rem = 0;
					for (uint16_t i = 0; i < frame.remaining_count; ++i)
					{
						const uint16_t row = frame.remaining[i];
						if (c_all_valid || c_v->row_is_valid(row))
						{
							WriteSingleRowFromFlat(arena, cand_op, step.out, row);
							dst_v->set_valid(row);
						}
						else
						{
							frame.remaining[new_rem++] = row;
						}
					}
					frame.remaining_count = new_rem;
				}
				if ((ctx.decimal_special_seen && cand_op.type.id == LogicalTypeId::DECIMAL &&
						   arena.DecimalMayHaveSpecial(cand_op.slot)))
					arena.SetDecimalMayHaveSpecial(step.out.slot, true);

				ctx.active_rows_override = frame.remaining;
				ctx.active_count_override = frame.remaining_count;
				if (frame.remaining_count == 0 && step.imm_u64 > 0)
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.imm_u64));
				break;
			}

			case StepKind::MASK_CASE_END:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_CASE_END without MASK_CASE_BEGIN");
				ctx.active_rows_override = fp->parent_override;
				ctx.active_count_override = fp->parent_count;
				ctx.partial_selection = fp->parent_partial;
				pool->Pop(base_mask_depth);
				break;
			}

			case StepKind::MASK_BOOL_BEGIN:
			{
				const bool is_or = (step.imm_u64 != 0);
				const uint8_t init_val = is_or ? uint8_t{0} : uint8_t{1};
				MaskFrame *frame = pool->Push();
				frame->parent_override = ctx.active_rows_override;
				frame->parent_count = ctx.active_count_override;
				frame->parent_partial = ctx.partial_selection;
				frame->out_slot = step.out.slot;
				frame->taken_count = 0;

				arena.ClearConstant(step.out.slot);
				uint8_t *dst = arena.EnsureUInt8Slot(step.out.slot);
				EvalValidityMask *out_v = arena.EnsureValiditySlot(step.out.slot);

				if (batch.IsDenseFlat(ctx))
				{
					const uint16_t n = batch.physical_count;
					for (uint16_t i = 0; i < n; ++i)
						frame->remaining[i] = i;
					if (n > 0)
						std::memset(dst, init_val, n);
					frame->remaining_count = n;
					out_v->set_all_valid(n);
				}
				else
				{
					uint16_t rem = 0;
					batch.ForEachActiveRow(ctx, [&](uint16_t row) {
						frame->remaining[rem++] = row;
						dst[row] = init_val;
						out_v->set_valid(row);
					});
					frame->remaining_count = rem;
				}

				ctx.active_rows_override = frame->remaining;
				ctx.active_count_override = frame->remaining_count;
				ctx.partial_selection = true;
				break;
			}

			case StepKind::MASK_BOOL_STEP:
			{
				MaskFrame *fp = active_frame();
				if (fp == nullptr)
					throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_BOOL_STEP without MASK_BOOL_BEGIN");
				MaskFrame &frame = *fp;
				const bool is_or = (step.out.flags != 0);
				const StepOperand &cand_op = program.GetArg(step, 0);
				uint8_t *dst = arena.EnsureUInt8Slot(step.out.slot);
				EvalValidityMask *dst_v = arena.EnsureValiditySlot(step.out.slot);

				if (arena.IsConstant(cand_op.slot))
				{
					if (arena.ConstantIsNull(cand_op.slot))
					{
						for (uint16_t i = 0; i < frame.remaining_count; ++i)
							dst_v->set_null(frame.remaining[i]);
					}
					else
					{
						const bool b = ReadConstantSlotAsBool(arena, cand_op.slot);
						if (is_or ? b : !b)
						{
							const uint8_t done_val = is_or ? uint8_t{1} : uint8_t{0};
							for (uint16_t i = 0; i < frame.remaining_count; ++i)
							{
								const uint16_t row = frame.remaining[i];
								dst[row] = done_val;
								dst_v->set_valid(row);
							}
							frame.remaining_count = 0;
						}
					}
				}
				else if (frame.remaining_count > 0)
				{
					if (arena.HasDictionary(cand_op.slot))
						arena.MaterializeDictionary(cand_op.slot, batch.physical_count);
					const EvalValidityMask *c_v = arena.TryValiditySlot(cand_op.slot);
					const bool c_all_valid = (c_v == nullptr || c_v->is_all_valid());
					const uint8_t *c_vals = arena.TryUInt8Slot(cand_op.slot);
					const uint8_t done_val = is_or ? uint8_t{1} : uint8_t{0};
					uint16_t new_rem = 0;
					for (uint16_t i = 0; i < frame.remaining_count; ++i)
					{
						const uint16_t row = frame.remaining[i];
						if (!c_all_valid && c_v->row_is_null(row))
						{
							dst_v->set_null(row);
							frame.remaining[new_rem++] = row;
						}
						else
						{
							if (c_vals == nullptr)
								throw CoreEvalError(CoreErrorCode::INTERNAL, "MASK_BOOL_STEP requires UINT8 operand");
							if (is_or ? (c_vals[row] != 0) : (c_vals[row] == 0))
							{
								dst[row] = done_val;
								dst_v->set_valid(row);
							}
							else
							{
								frame.remaining[new_rem++] = row;
							}
						}
					}
					frame.remaining_count = new_rem;
				}

				ctx.active_rows_override = frame.remaining;
				ctx.active_count_override = frame.remaining_count;
				if (frame.remaining_count == 0 && step.imm_u64 > 0)
					idx = static_cast<uint16_t>(idx + static_cast<uint16_t>(step.imm_u64));
				break;
			}
		}
	}
	}
	catch (const CoreEvalError &)
	{
		if (need_native_error_order_replay)
			run_sliced_per_row();
		throw;
	}
}

}  // namespace

}  // namespace yaap::core
