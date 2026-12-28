#pragma once

#include "functions/expr_program.hpp"
#include "eval/eval_batch.hpp"
#include "functions/scalar_function.hpp"
#include "types/decimal.hpp"
#include "util/bitmask_util.hpp"
#include "util/validity_mask.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace yaap::core::kernels {

#if defined(__GNUC__) || defined(__clang__)
#define YAAP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define YAAP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define YAAP_LIKELY(x)   (x)
#define YAAP_UNLIKELY(x) (x)
#endif

inline bool
ColumnHasNulls(const EvalValidityMask *v, uint16_t count) noexcept
{
	return v != nullptr && v->has_any_null(count);
}

inline void
PropagateUnaryNullsKnown(EvalValidityMask *out_v,
					   const EvalValidityMask *in_v,
					   bool in_has_nulls,
					   uint16_t count) noexcept
{
	if (count == 0 || !in_has_nulls || in_v == nullptr)
	{
		out_v->set_all_valid();
		return;
	}
	out_v->copy_from(*in_v, count);
}

inline void
PropagateUnaryNulls(EvalValidityMask *out_v, const EvalValidityMask *in_v, uint16_t count) noexcept
{
	PropagateUnaryNullsKnown(out_v, in_v, ColumnHasNulls(in_v, count), count);
}

inline void
PropagateBinaryNullsKnown(EvalValidityMask *out_v,
						const EvalValidityMask *l_v,
						bool l_has,
						const EvalValidityMask *r_v,
						bool r_has,
						uint16_t count) noexcept
{
	if (count == 0 || (!l_has && !r_has))
	{
		out_v->set_all_valid();
		return;
	}
	if (!r_has)
	{
		out_v->copy_from(*l_v, count);
		return;
	}
	if (!l_has)
	{
		out_v->copy_from(*r_v, count);
		return;
	}
	out_v->combine_and(*l_v, *r_v, count);
}

inline void
PropagateBinaryNulls(EvalValidityMask *out_v,
					 const EvalValidityMask *l_v,
					 const EvalValidityMask *r_v,
					 uint16_t count,
					 bool &any_null_out) noexcept
{
	if (count == 0)
	{
		any_null_out = false;
		out_v->set_all_valid();
		return;
	}
	const bool l_has = ColumnHasNulls(l_v, count);
	const bool r_has = ColumnHasNulls(r_v, count);
	any_null_out = l_has || r_has;
	PropagateBinaryNullsKnown(out_v, l_v, l_has, r_v, r_has, count);
}

inline uint16_t
FoldInt16SignMagnitude(int16_t v) noexcept
{
	const uint16_t u = static_cast<uint16_t>(v);
	return static_cast<uint16_t>(u ^ -(u >> 15));
}

inline uint16_t
MaxSignMagnitudeFold16(const int16_t *__restrict arr, uint16_t count) noexcept
{
	uint16_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt16SignMagnitude(arr[r]);
	return acc;
}

inline uint16_t
MaxSignMagnitudeFoldOr2_16(const int16_t *__restrict lp,
						   const int16_t *__restrict rp,
						   uint16_t count) noexcept
{
	uint16_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt16SignMagnitude(lp[r]) | FoldInt16SignMagnitude(rp[r]);
	return acc;
}

inline constexpr uint8_t
SignMagnitudeBitsFromFold16(uint16_t fold) noexcept
{
	return static_cast<uint8_t>(std::bit_width(fold));
}

inline uint32_t
FoldInt32SignMagnitude(int32_t v) noexcept
{
	const uint32_t u = static_cast<uint32_t>(v);
	return u ^ -(u >> 31);
}

inline uint32_t
MaxSignMagnitudeFold32(const int32_t *__restrict arr, uint16_t count) noexcept
{
	uint32_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt32SignMagnitude(arr[r]);
	return acc;
}

inline uint32_t
MaxSignMagnitudeFoldOr2_32(const int32_t *__restrict lp,
						   const int32_t *__restrict rp,
						   uint16_t count) noexcept
{
	uint32_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt32SignMagnitude(lp[r]) | FoldInt32SignMagnitude(rp[r]);
	return acc;
}

inline constexpr uint8_t
SignMagnitudeBitsFromFold32(uint32_t fold) noexcept
{
	return static_cast<uint8_t>(std::bit_width(fold));
}

inline uint64_t
FoldInt64SignMagnitude(int64_t v) noexcept
{
	const uint64_t u = static_cast<uint64_t>(v);
	return u ^ -(u >> 63);
}

inline uint64_t
MaxSignMagnitudeFold(const int64_t *__restrict arr, uint16_t count) noexcept
{
	uint64_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt64SignMagnitude(arr[r]);
	return acc;
}

inline uint64_t
MaxSignMagnitudeFoldOr2_64(const int64_t *__restrict lp,
						   const int64_t *__restrict rp,
						   uint16_t count) noexcept
{
	uint64_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt64SignMagnitude(lp[r]) | FoldInt64SignMagnitude(rp[r]);
	return acc;
}

inline constexpr uint8_t
SignMagnitudeBitsFromFold(uint64_t fold) noexcept
{
	return static_cast<uint8_t>(std::bit_width(fold));
}

inline bool
BatchHasAnyNan(const float *__restrict p, uint16_t n) noexcept
{
	uint8_t any = 0;
	for (uint16_t i = 0; i < n; ++i)
		any |= static_cast<uint8_t>(p[i] != p[i]);
	return any != 0;
}

inline bool
BatchHasAnyNan(const double *__restrict p, uint16_t n) noexcept
{
	uint8_t any = 0;
	for (uint16_t i = 0; i < n; ++i)
		any |= static_cast<uint8_t>(p[i] != p[i]);
	return any != 0;
}

inline void
EnsureMaterializedFlat(EvalBatchArena &arena, const StepOperand &op, uint16_t logical_count)
{
	if (arena.HasDictionary(op.slot))
		arena.MaterializeDictionary(op.slot, logical_count);
}

inline void
EnsureMaterializedFlat(EvalBatchArena &arena, const StepOperand &op)
{
	if (arena.HasDictionary(op.slot))
		arena.MaterializeDictionary(op.slot);
}

inline int64_t
ReadIntFromOperandRow(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	const PhysicalType bank = op.BankType();
	if (arena.IsConstant(op.slot))
	{
		switch (bank)
		{
			case PhysicalType::INT8:   return static_cast<int64_t>(arena.ConstantUInt8(op.slot));
			case PhysicalType::INT16:  return static_cast<int64_t>(arena.ConstantInt16(op.slot));
			case PhysicalType::INT32:  return static_cast<int64_t>(arena.ConstantInt32(op.slot));
			case PhysicalType::UINT32: return static_cast<int64_t>(arena.ConstantUInt32(op.slot));
			case PhysicalType::INT64:  return arena.ConstantInt64(op.slot);
			case PhysicalType::INT128: return static_cast<int64_t>(WideIntLow64(arena.ConstantInt128(op.slot)));
			default:                   return arena.ConstantInt64(op.slot);
		}
	}
	switch (bank)
	{
		case PhysicalType::INT8:   return static_cast<int64_t>(arena.TryUInt8Slot(op.slot)[row]);
		case PhysicalType::INT16:  return static_cast<int64_t>(arena.TryInt16Slot(op.slot)[row]);
		case PhysicalType::INT32:  return static_cast<int64_t>(arena.TryInt32Slot(op.slot)[row]);
		case PhysicalType::UINT32: return static_cast<int64_t>(arena.TryUInt32Slot(op.slot)[row]);
		case PhysicalType::INT64:  return arena.TryInt64Slot(op.slot)[row];
		case PhysicalType::INT128: return static_cast<int64_t>(WideIntLow64(arena.TryInt128Slot(op.slot)[row]));
		default:                   return arena.TryInt64Slot(op.slot)[row];
	}
}

/*
 * Special NUMERIC values (-Infinity / Infinity / NaN) of DECIMAL operands.
 *
 * DecimalOperandMayHaveSpecial() is the batch-level switch between a kernel's
 * fast path and its special-aware path.  It is false for a non-DECIMAL operand,
 * false while the query has not produced a special value (then no vector can
 * hold one: EvalCtx::decimal_special_seen) and false for a vector whose producer
 * promised that it holds none.  The common case costs one byte test.
 */
inline bool
DecimalOperandMayHaveSpecial(const EvalCtx &ctx,
							 const EvalBatchArena &arena,
							 const StepOperand &op) noexcept
{
	return ctx.decimal_special_seen && op.type.id == LogicalTypeId::DECIMAL &&
		   arena.DecimalMayHaveSpecial(op.slot);
}

/*
 * A kernel that created -Infinity / Infinity / NaN from a value of another type
 * (a timestamp, a float, a text).  Marks the query, for every process of it,
 * and the steps that follow in this program.  Propagating a special value from
 * a DECIMAL operand needs no such note: the query is marked already.
 */
inline void
NoteDecimalSpecialProduced(EvalCtx &ctx) noexcept
{
	decimal_special::Note();
	ctx.decimal_special_seen = true;
}

/*
 * A DECIMAL value of the 64-bit bank read in the 128-bit bank: a special value
 * keeps its meaning (a plain widening would turn its code into a huge finite
 * number).  A 64-bit value of another logical type (BIGINT, DATE, ...) widens
 * as is.
 */
inline NumericWideInt
DecimalOperandWiden(const StepOperand &op, int64_t value) noexcept
{
	return op.type.id == LogicalTypeId::DECIMAL ? DecimalWiden(value) : WideIntFromInt64(value);
}

/* A DECIMAL constant (or any integer-bank constant) read in the 128-bit bank. */
inline NumericWideInt
ReadDecimalOperandConst(const EvalBatchArena &arena, const StepOperand &op) noexcept
{
	switch (op.BankType())
	{
		case PhysicalType::INT128: return arena.ConstantInt128(op.slot);
		case PhysicalType::INT64:  return DecimalOperandWiden(op, arena.ConstantInt64(op.slot));
		default:                   return WideIntFromInt64(ReadIntFromOperandRow(arena, op, 0));
	}
}

/*
 * Store a DECIMAL result computed in the 128-bit bank into the 64-bit bank: a
 * special value gets its 64-bit code, a finite value must fit.
 */
inline int64_t
DecimalNarrowTo64(NumericWideInt value)
{
	if (YAAP_UNLIKELY(IsDecimalSpecial(value)))
	{
		switch (DecimalClassify(value))
		{
			case DecimalSpecial::kNegInf: return kDecimal64NegInfinity;
			case DecimalSpecial::kPosInf: return kDecimal64Infinity;
			default:                      return kDecimal64NaN;
		}
	}
	if (YAAP_UNLIKELY(!DecimalFitsBank64(value)))
		ThrowCoreEvalError(CoreErrorCode::NUMERIC_OUT_OF_RANGE,
						   "numeric value out of range for 64-bit decimal");
	return static_cast<int64_t>(WideIntLow64(value));
}

/* IEEE-754 float/double NaN-aware comparisons matching PostgreSQL
 * float4_cmp_internal / float8_cmp_internal:
 * - NaN == NaN is true; NaN > any non-NaN;
 * - -0.0 == +0.0 is true (safe under -ffast-math via bit inspection). */
inline constexpr bool
FloatIsNanBits(float f) noexcept
{
	const uint32_t bits = std::bit_cast<uint32_t>(f);
	return ((bits & 0x7F800000U) == 0x7F800000U) &&
		   ((bits & 0x007FFFFFU) != 0);
}

inline int
CompareFloatPg(float a, float b) noexcept
{
	const bool a_nan = FloatIsNanBits(a);
	const bool b_nan = FloatIsNanBits(b);
	if (YAAP_UNLIKELY(a_nan || b_nan))
	{
		if (a_nan && b_nan)
			return 0;
		return a_nan ? 1 : -1;
	}
	if (a < b)
		return -1;
	if (a > b)
		return 1;
	return 0;
}

inline constexpr bool
DoubleIsNanBits(double d) noexcept
{
	const uint64_t bits = std::bit_cast<uint64_t>(d);
	return ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
		   ((bits & 0x000FFFFFFFFFFFFFULL) != 0);
}

inline int
CompareDoublePg(double a, double b) noexcept
{
	const bool a_nan = DoubleIsNanBits(a);
	const bool b_nan = DoubleIsNanBits(b);
	if (YAAP_UNLIKELY(a_nan || b_nan))
	{
		if (a_nan && b_nan)
			return 0;
		return a_nan ? 1 : -1;
	}
	if (a < b)
		return -1;
	if (a > b)
		return 1;
	return 0;
}

inline bool
EvalCmpResult(int cmp, CmpKind kind) noexcept
{
	switch (kind)
	{
		case CmpKind::EQ:
		case CmpKind::IS_NOT_DISTINCT:
			return cmp == 0;
		case CmpKind::NE:
		case CmpKind::IS_DISTINCT:
			return cmp != 0;
		case CmpKind::LT: return cmp < 0;
		case CmpKind::LE: return cmp <= 0;
		case CmpKind::GT: return cmp > 0;
		case CmpKind::GE: return cmp >= 0;
	}
	return false;
}

inline uint32_t
TrimTrailingSpacesLen(const char *data, uint32_t len) noexcept
{
	while (len > 0 && data[len - 1] == ' ')
		--len;
	return len;
}

inline uint16_t
CopyActiveRowsForSelect(const EvalCtx &ctx, const EvalBatch &batch, uint16_t *out_sel) noexcept
{
	if (ctx.active_rows_override != nullptr)
	{
		const uint16_t n = ctx.active_count_override;
		if (n > 0 && out_sel != ctx.active_rows_override)
			std::memcpy(out_sel, ctx.active_rows_override, static_cast<size_t>(n) * sizeof(uint16_t));
		return n;
	}
	if (batch.has_selection)
	{
		const uint16_t n = batch.sel_count;
		if (n > 0 && out_sel != batch.sel_rows)
			std::memcpy(out_sel, batch.sel_rows, static_cast<size_t>(n) * sizeof(uint16_t));
		return n;
	}
	const uint16_t n = batch.physical_count;
	for (uint16_t r = 0; r < n; ++r)
		out_sel[r] = r;
	return n;
}

inline void
WriteOutBool(EvalBatchArena &arena,
			 const StepOperand &out,
			 uint16_t row,
			 bool value)
{
	const uint8_t b = value ? 1u : 0u;
	switch (out.BankType())
	{
		case PhysicalType::INT8:  arena.EnsureUInt8Slot(out.slot)[row] = b; break;
		case PhysicalType::INT32: arena.EnsureInt32Slot(out.slot)[row] = static_cast<int32_t>(b); break;
		case PhysicalType::INT64: arena.EnsureInt64Slot(out.slot)[row] = static_cast<int64_t>(b); break;
		default:                  arena.EnsureUInt8Slot(out.slot)[row] = b; break;
	}
}

inline void
EmitBoolConstant(EvalBatchArena &arena,
				 const StepOperand &out,
				 bool value,
				 bool is_null)
{
	const uint8_t b = value ? 1u : 0u;
	switch (out.BankType())
	{
		case PhysicalType::INT8:  arena.SetUInt8Constant(out.slot, b, is_null); break;
		case PhysicalType::INT32: arena.SetInt32Constant(out.slot, static_cast<int32_t>(b), is_null); break;
		case PhysicalType::INT64: arena.SetInt64Constant(out.slot, static_cast<int64_t>(b), is_null); break;
		default:                  arena.SetUInt8Constant(out.slot, b, is_null); break;
	}
}

template <typename T>
inline T *
EnsureTypedSlot(EvalBatchArena &arena, uint16_t slot)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		return arena.EnsureUInt8Slot(slot);
	else if constexpr (std::is_same_v<T, int16_t>)
		return arena.EnsureInt16Slot(slot);
	else if constexpr (std::is_same_v<T, int32_t>)
		return arena.EnsureInt32Slot(slot);
	else if constexpr (std::is_same_v<T, uint32_t>)
		return arena.EnsureUInt32Slot(slot);
	else if constexpr (std::is_same_v<T, int64_t>)
		return arena.EnsureInt64Slot(slot);
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		return arena.EnsureInt128Slot(slot);
	else if constexpr (std::is_same_v<T, float>)
		return arena.EnsureFloat32Slot(slot);
	else if constexpr (std::is_same_v<T, double>)
		return arena.EnsureDoubleSlot(slot);
	else
		return arena.EnsureStringSlot(slot);
}

template <typename T>
inline const T *
ReadInputTypedSlot(EvalBatchArena &arena, uint16_t slot, uint16_t count)
{
	return arena.ReadFlatTypedSlot<T>(slot, count);
}

template <typename T>
inline T
ReadConstantValue(const EvalBatchArena &arena, const StepOperand &op) noexcept
{
	const PhysicalType bank = op.BankType();
	if constexpr (std::is_same_v<T, EvalStringRef>)
	{
		return arena.ConstantString(op.slot);
	}
	else if constexpr (std::is_same_v<T, float>)
	{
		return (bank == PhysicalType::FLOAT32)
			? arena.ConstantFloat32(op.slot)
			: static_cast<float>(arena.ConstantDouble(op.slot));
	}
	else if constexpr (std::is_same_v<T, double>)
	{
		return (bank == PhysicalType::FLOAT64)
			? arena.ConstantDouble(op.slot)
			: static_cast<double>(arena.ConstantFloat32(op.slot));
	}
	else if constexpr (std::is_same_v<T, NumericWideInt>)
	{
		if (bank == PhysicalType::INT128)
			return arena.ConstantInt128(op.slot);
		const int64_t v = ReadIntFromOperandRow(arena, op, 0);
		return (op.type.id == LogicalTypeId::DECIMAL) ? DecimalWiden(v) : WideIntFromInt64(v);
	}
	else
	{
		if (bank == PhysicalType::INT8)
			return static_cast<T>(arena.ConstantUInt8(op.slot));
		if (bank == PhysicalType::INT16)
			return static_cast<T>(arena.ConstantInt16(op.slot));
		if (bank == PhysicalType::INT32)
			return static_cast<T>(arena.ConstantInt32(op.slot));
		if (bank == PhysicalType::UINT32)
			return static_cast<T>(arena.ConstantUInt32(op.slot));
		if (bank == PhysicalType::INT128)
			return static_cast<T>(WideIntLow64(arena.ConstantInt128(op.slot)));
		return static_cast<T>(arena.ConstantInt64(op.slot));
	}
}

template <typename T>
inline void
EmitConstant(EvalBatchArena &arena, uint16_t slot, T val, bool is_null)
{
	if constexpr (std::is_same_v<T, uint8_t>)
		arena.SetUInt8Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, int16_t>)
		arena.SetInt16Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, int32_t>)
		arena.SetInt32Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, uint32_t>)
		arena.SetUInt32Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, int64_t>)
		arena.SetInt64Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, NumericWideInt>)
		arena.SetInt128Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, float>)
		arena.SetFloat32Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, double>)
		arena.SetDoubleConstant(slot, val, is_null);
}

template <typename T>
struct InputView {
	const T *__restrict data = nullptr;
	const EvalValidityMask *validity = nullptr;
	T const_val{};
	bool is_const = false;
	bool is_const_null = false;
	bool has_nulls = false;
};

template <typename T>
struct OutputView {
	T *__restrict data = nullptr;
	EvalValidityMask *validity = nullptr;
};

template <typename T>
inline InputView<T>
ExtractInputView(EvalBatchArena &arena, const StepOperand &op, uint16_t count)
{
	InputView<T> view{};
	if (arena.IsConstant(op.slot))
	{
		view.is_const = true;
		view.is_const_null = arena.ConstantIsNull(op.slot);
		if (!view.is_const_null)
			view.const_val = ReadConstantValue<T>(arena, op);
		return view;
	}
	EnsureMaterializedFlat(arena, op, count);
	view.data = ReadInputTypedSlot<T>(arena, op.slot, count);
	const EvalValidityMask *v = arena.TryValiditySlot(op.slot);
	view.has_nulls = ColumnHasNulls(v, count);
	view.validity = view.has_nulls ? v : nullptr;
	return view;
}

template <typename T>
inline OutputView<T>
PrepareOutputView(EvalBatchArena &arena, const StepOperand &out)
{
	arena.ClearConstant(out.slot);
	OutputView<T> view{};
	view.data = EnsureTypedSlot<T>(arena, out.slot);
	view.validity = arena.EnsureValiditySlot(out.slot);
	return view;
}

/*
 * Evaluates a deterministic unary transformation `eval_entry(const In &v) -> Out`
 * directly over the distinct referenced entries of a DICTIONARY input vector,
 * reattaching the input's selection buffer to the output vector in O(1).
 *
 * Safety & exception semantics:
 *   Builds a stack bitmap of dictionary indices actually referenced by
 *   `sel[0 .. count)` so unreferenced dictionary domain entries are never
 *   evaluated (preventing spurious division/overflow/UTF-8 errors) and skips
 *   dictionary-domain evaluation whenever distinct referenced entries exceed
 *   `count / 2` (< 2x replication).
 */
template <typename In, typename Out, typename EvalFn>
inline bool
TryEvalUnaryOnDictionaryDomain(EvalCtx &ctx,
                               EvalBatch &batch,
                               const StepOperand &in_op,
                               const StepOperand &out_op,
                               EvalFn &&eval_entry)
{
	if (ctx.active_rows_override != nullptr || batch.has_selection ||
	    ctx.partial_selection || in_op.slot == out_op.slot)
		return false;

	const uint16_t count = batch.physical_count;
	if (count < 64)
		return false;

	EvalBatchArena &arena = *batch.arena;
	if (!arena.HasDictionary(in_op.slot))
		return false;

	const ColumnVector *in_cv = arena.TryCol(in_op.slot);
	if (in_cv == nullptr || !in_cv->is_dictionary())
		return false;

	const uint16_t dsize = in_cv->dict_size();
	const uint16_t *__restrict sel = in_cv->dict_indices();
	const In *__restrict dict_vals = in_cv->template TryPayloadData<In>();
	if (dsize == 0 || dsize > kDefaultChunkCapacity || sel == nullptr || dict_vals == nullptr)
		return false;

	static constexpr uint16_t kMaxWords = static_cast<uint16_t>((kDefaultChunkCapacity + 63u) >> 6);
	const uint16_t n_words = static_cast<uint16_t>((dsize + 63u) >> 6);
	uint64_t ref_words[kMaxWords];
	std::memset(ref_words, 0, static_cast<size_t>(n_words) * sizeof(uint64_t));

	for (uint16_t r = 0; r < count; ++r)
	{
		const uint16_t idx = sel[r];
		if (YAAP_UNLIKELY(idx >= dsize))
			return false;
		ref_words[idx >> 6] |= (uint64_t{1} << (idx & 63u));
	}

	uint32_t unique_refs = 0;
	for (uint16_t w = 0; w < n_words; ++w)
		unique_refs += static_cast<uint32_t>(std::popcount(ref_words[w]));
	if (unique_refs == 0 || unique_refs * 2u > static_cast<uint32_t>(count))
		return false;

	BufferPtr saved_sel = in_cv->sel_buf();
	const EvalValidityMask *in_v = in_cv->try_validity();
	const bool in_has_nulls = (in_v != nullptr && !in_v->all_valid);

	/* Output slot is guaranteed disjoint from in_op.slot and covers the full
	 * dense batch: reset any prior DICTIONARY/CONSTANT/string-buffer state
	 * before allocating writable storage so EnsureWritableFlat never triggers
	 * a spurious 2048-row Flatten on dead values. */
	ColumnVector &out_cv = arena.Col(out_op.slot);
	out_cv.PrepareForReuse();
	Out *__restrict out_data = out_cv.template EnsureWritableFlat<Out>(0, false);
	EvalValidityMask *out_v = nullptr;

	if constexpr (std::is_same_v<Out, EvalStringRef>)
	{
		/* Zero-init [0..dsize) so any unreferenced dictionary domain slot holds
		 * an empty inline YaapStringView (safe for ColumnVector::DeepCopyFrom). */
		std::fill_n(out_data, static_cast<size_t>(dsize), EvalStringRef{});
	}

	for (uint16_t w = 0; w < n_words; ++w)
	{
		uint64_t bits = ref_words[w];
		while (bits != 0)
		{
			const uint16_t bit = static_cast<uint16_t>(std::countr_zero(bits));
			const uint16_t d = static_cast<uint16_t>((w << 6) + bit);
			bits &= (bits - 1u);
			if (in_has_nulls && in_v->row_is_null(d))
			{
				if (out_v == nullptr)
					out_v = &out_cv.EnsureWritableValidity(0);
				out_v->set_null(d);
				if constexpr (!std::is_same_v<Out, EvalStringRef>)
					out_data[d] = Out{};
			}
			else
			{
				out_data[d] = eval_entry(dict_vals[d]);
			}
		}
	}

	out_cv.AttachDictionarySelection(saved_sel, dsize);
	return true;
}

/*
 * Evaluates a deterministic binary transformation `eval_pair(const L &lv, const R &rv) -> Out`
 * directly over dictionary domain entries for:
 *   1) DICTIONARY x non-null CONSTANT
 *   2) non-null CONSTANT x DICTIONARY
 *   3) DICTIONARY x DICTIONARY sharing identical selection buffer & dict_size
 *      (e.g. two probe-side columns lazily sliced by HashJoin fast probe).
 *
 * Uses the same active-reference bitmap (`ref_words`) as `TryEvalUnaryOnDictionaryDomain`
 * so unreferenced or NULL dictionary entries are never evaluated.
 */
template <typename L, typename R, typename Out, typename EvalFn>
inline bool
TryEvalBinaryOnDictionaryDomain(EvalCtx &ctx,
                                EvalBatch &batch,
                                const StepOperand &lhs_op,
                                const StepOperand &rhs_op,
                                const StepOperand &out_op,
                                EvalFn &&eval_pair)
{
	if (ctx.active_rows_override != nullptr || batch.has_selection || ctx.partial_selection ||
	    out_op.slot == lhs_op.slot || out_op.slot == rhs_op.slot)
		return false;
	const uint16_t count = batch.physical_count;
	if (count < 64)
		return false;

	EvalBatchArena &arena = *batch.arena;
	const bool l_dict = arena.HasDictionary(lhs_op.slot);
	const bool r_dict = arena.HasDictionary(rhs_op.slot);
	if (!l_dict && !r_dict)
		return false;

	if (l_dict && arena.IsConstant(rhs_op.slot))
	{
		if (arena.ConstantIsNull(rhs_op.slot))
			return false;
		const R rc = ReadConstantValue<R>(arena, rhs_op);
		return TryEvalUnaryOnDictionaryDomain<L, Out>(
			ctx, batch, lhs_op, out_op,
			[&](const L &lv) -> Out { return eval_pair(lv, rc); });
	}

	if (r_dict && arena.IsConstant(lhs_op.slot))
	{
		if (arena.ConstantIsNull(lhs_op.slot))
			return false;
		const L lc = ReadConstantValue<L>(arena, lhs_op);
		return TryEvalUnaryOnDictionaryDomain<R, Out>(
			ctx, batch, rhs_op, out_op,
			[&](const R &rv) -> Out { return eval_pair(lc, rv); });
	}

	if (!l_dict || !r_dict ||
	    out_op.slot == lhs_op.slot || out_op.slot == rhs_op.slot ||
	    !arena.SameDictionarySelection(lhs_op.slot, rhs_op.slot))
		return false;

	const ColumnVector *l_cv = arena.TryCol(lhs_op.slot);
	const ColumnVector *r_cv = arena.TryCol(rhs_op.slot);
	if (l_cv == nullptr || r_cv == nullptr || !l_cv->is_dictionary() || !r_cv->is_dictionary())
		return false;

	const uint16_t dsize = l_cv->dict_size();
	const uint16_t *__restrict sel = l_cv->dict_indices();
	const L *__restrict l_vals = l_cv->template TryPayloadData<L>();
	const R *__restrict r_vals = r_cv->template TryPayloadData<R>();
	if (dsize == 0 || dsize > kDefaultChunkCapacity ||
	    sel == nullptr || l_vals == nullptr || r_vals == nullptr)
		return false;

	static constexpr uint16_t kMaxWords = static_cast<uint16_t>((kDefaultChunkCapacity + 63u) >> 6);
	const uint16_t n_words = static_cast<uint16_t>((dsize + 63u) >> 6);
	uint64_t ref_words[kMaxWords];
	std::memset(ref_words, 0, static_cast<size_t>(n_words) * sizeof(uint64_t));

	for (uint16_t r = 0; r < count; ++r)
	{
		const uint16_t idx = sel[r];
		if (YAAP_UNLIKELY(idx >= dsize))
			return false;
		ref_words[idx >> 6] |= (uint64_t{1} << (idx & 63u));
	}

	uint32_t unique_refs = 0;
	for (uint16_t w = 0; w < n_words; ++w)
		unique_refs += static_cast<uint32_t>(std::popcount(ref_words[w]));
	if (unique_refs == 0 || unique_refs * 2u > static_cast<uint32_t>(count))
		return false;

	BufferPtr saved_sel = l_cv->sel_buf();
	const EvalValidityMask *l_v = l_cv->try_validity();
	const EvalValidityMask *r_v = r_cv->try_validity();
	const bool l_has_nulls = (l_v != nullptr && !l_v->all_valid);
	const bool r_has_nulls = (r_v != nullptr && !r_v->all_valid);

	ColumnVector &out_cv = arena.Col(out_op.slot);
	out_cv.PrepareForReuse();
	Out *__restrict out_data = out_cv.template EnsureWritableFlat<Out>(0, false);
	EvalValidityMask *out_v = nullptr;

	if constexpr (std::is_same_v<Out, EvalStringRef>)
	{
		std::fill_n(out_data, static_cast<size_t>(dsize), EvalStringRef{});
	}

	for (uint16_t w = 0; w < n_words; ++w)
	{
		uint64_t bits = ref_words[w];
		while (bits != 0)
		{
			const uint16_t bit = static_cast<uint16_t>(std::countr_zero(bits));
			const uint16_t d = static_cast<uint16_t>((w << 6) + bit);
			bits &= (bits - 1u);
			if ((l_has_nulls && l_v->row_is_null(d)) ||
			    (r_has_nulls && r_v->row_is_null(d)))
			{
				if (out_v == nullptr)
					out_v = &out_cv.EnsureWritableValidity(0);
				out_v->set_null(d);
				if constexpr (!std::is_same_v<Out, EvalStringRef>)
					out_data[d] = Out{};
			}
			else
			{
				out_data[d] = eval_pair(l_vals[d], r_vals[d]);
			}
		}
	}

	out_cv.AttachDictionarySelection(saved_sel, dsize);
	return true;
}

inline EvalStringRef
MakeInlineStringRef(const char *data, uint32_t len) noexcept
{
	return EvalStringRef::MakeInline(data, len);
}

/*
 * Batched per-column string heap writer for DataChunk 2.0.
 * Inlines strings <= 12 bytes with zero heap traffic, and reserves contiguous
 * non-relocating slabs directly on the target ColumnVector's StringBufferList
 * for strings > 12 bytes, committing the exact written byte count on Flush().
 */
class FlatStringWriter {
public:
	FlatStringWriter(EvalBatchArena &arena, uint16_t out_slot) noexcept
		: arena_(arena), target_col_(&arena.Col(out_slot)) {}

	explicit FlatStringWriter(EvalBatchArena &arena) noexcept
		: arena_(arena), target_col_(nullptr) {}

	FlatStringWriter(const FlatStringWriter &) = delete;
	FlatStringWriter &operator=(const FlatStringWriter &) = delete;

	~FlatStringWriter() { Flush(); }

	const char *ArenaBase() const noexcept { return nullptr; }

	void Flush() noexcept
	{
		if (target_col_ != nullptr && reserved_)
		{
			target_col_->CommitStringHeap(written_in_reservation_);
			reserved_ = false;
			write_ptr_ = nullptr;
			remaining_ = 0;
			written_in_reservation_ = 0;
		}
	}

	EvalStringRef Store(const char *data, uint32_t len)
	{
		if (len == 0)
			return EvalStringRef::MakeEmpty();
		if (len <= EvalStringRef::kInlineLength)
			return EvalStringRef::MakeInline(data, len);
		if (YAAP_UNLIKELY(target_col_ == nullptr))
			return arena_.StoreStringBytes(data, len);
		if (YAAP_UNLIKELY(!reserved_ || len > remaining_))
		{
			Flush();
			uint32_t avail = 0;
			write_ptr_ = target_col_->ReserveStringHeap(std::max<uint32_t>(len, 4096u), avail);
			remaining_ = avail;
			written_in_reservation_ = 0;
			reserved_ = true;
		}
		char *dst = write_ptr_;
		std::memcpy(dst, data, len);
		write_ptr_ += len;
		remaining_ -= len;
		written_in_reservation_ += len;
		return EvalStringRef::MakeExternal(dst, len);
	}

private:
	EvalBatchArena &arena_;
	ColumnVector   *target_col_ = nullptr;
	char           *write_ptr_ = nullptr;
	uint32_t        remaining_ = 0;
	uint32_t        written_in_reservation_ = 0;
	bool            reserved_ = false;
};

}  // namespace yaap::core::kernels
