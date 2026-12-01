#pragma once

#include "expression/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "functions/scalar_function.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace yaap::core::kernels {

#if defined(__GNUC__) || defined(__clang__)
#define YAAP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define YAAP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define YAAP_LIKELY(x)   (x)
#define YAAP_UNLIKELY(x) (x)
#endif

inline bool
ColumnHasNulls(const uint8_t *nulls, uint16_t count) noexcept
{
	return count != 0 && nulls != nullptr && std::memchr(nulls, 1, count) != nullptr;
}

inline void
PropagateUnaryNulls(uint8_t *out_nulls, const uint8_t *in_nulls, uint16_t count) noexcept
{
	if (count == 0)
		return;
	if (!ColumnHasNulls(in_nulls, count))
	{
		if (out_nulls != in_nulls)
			std::memset(out_nulls, 0, count);
		return;
	}
	if (out_nulls != in_nulls)
		std::memcpy(out_nulls, in_nulls, count);
}

inline void
PropagateBinaryNulls(uint8_t *out_nulls,
					 const uint8_t *l_nulls,
					 const uint8_t *r_nulls,
					 uint16_t count,
					 bool &any_null_out) noexcept
{
	if (count == 0)
	{
		any_null_out = false;
		return;
	}
	const bool l_has = ColumnHasNulls(l_nulls, count);
	const bool r_has = ColumnHasNulls(r_nulls, count);
	if (!l_has && !r_has)
	{
		any_null_out = false;
		std::memset(out_nulls, 0, count);
		return;
	}
	any_null_out = true;
	if (!r_has)
	{
		if (out_nulls != l_nulls)
			std::memcpy(out_nulls, l_nulls, count);
		return;
	}
	if (!l_has)
	{
		if (out_nulls != r_nulls)
			std::memcpy(out_nulls, r_nulls, count);
		return;
	}
	for (uint16_t r = 0; r < count; ++r)
		out_nulls[r] = static_cast<uint8_t>(l_nulls[r] | r_nulls[r]);
}

inline uint64_t
FoldInt64SignMagnitude(int64_t v) noexcept
{
	return static_cast<uint64_t>(v) ^ static_cast<uint64_t>(v >> 63);
}

inline uint64_t
MaxSignMagnitudeFold(const int64_t *__restrict arr, uint16_t count) noexcept
{
	uint64_t acc = 0;
	for (uint16_t r = 0; r < count; ++r)
		acc |= FoldInt64SignMagnitude(arr[r]);
	return acc;
}

inline uint8_t
SignMagnitudeBitsFromFold(uint64_t fold) noexcept
{
	return fold == 0 ? 0 : static_cast<uint8_t>(64 - __builtin_clzll(fold));
}

inline void
EnsureMaterializedFlat(EvalBatchArena &arena, const StepOperand &op)
{
	if (arena.HasDictionary(op.slot, op.bank))
		arena.MaterializeDictionary(op.slot, op.bank);
}

inline int64_t
ReadIntFromOperandRow(const EvalBatchArena &arena, const StepOperand &op, uint16_t row) noexcept
{
	if (arena.IsConstant(op.slot))
	{
		return op.bank == BatchVectorBank::INT32
			? static_cast<int64_t>(arena.ConstantInt32(op.slot))
			: arena.ConstantInt64(op.slot);
	}
	return op.bank == BatchVectorBank::INT32
		? static_cast<int64_t>(arena.TryInt32Slot(op.slot)[row])
		: arena.TryInt64Slot(op.slot)[row];
}

inline void
StoreWideOrInt64(EvalBatchArena &arena, uint8_t slot, uint16_t row, NumericWideInt val)
{
	if (YAAP_UNLIKELY(!WideIntFitsInt64(val)))
		arena.SetWide128(slot, row, val);
	else if (YAAP_UNLIKELY(arena.HasWide128(slot)))
		arena.SetWide128(slot, row, val);
	else
		arena.EnsureInt64Slot(slot)[row] = static_cast<int64_t>(val);
}

/* IEEE-754 double NaN-aware comparison matching PostgreSQL float8_cmp_internal:
 * - NaN == NaN is true; NaN > any non-NaN;
 * - -0.0 == +0.0 is true (safe under -ffast-math via bit inspection). */
inline bool
DoubleIsNanBits(double d) noexcept
{
	uint64_t bits = 0;
	std::memcpy(&bits, &d, sizeof(bits));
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

inline void
WriteOutBool(EvalBatchArena &arena,
			 const StepOperand &out,
			 uint16_t row,
			 bool value)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.EnsureInt32Slot(out.slot)[row] = value ? 1 : 0;
	else
		arena.EnsureInt64Slot(out.slot)[row] = value ? 1 : 0;
}

inline void
EmitBoolConstant(EvalBatchArena &arena,
				 const StepOperand &out,
				 bool value,
				 bool is_null)
{
	if (out.bank == BatchVectorBank::INT32)
		arena.SetInt32Constant(out.slot, value ? 1 : 0, is_null);
	else
		arena.SetInt64Constant(out.slot, value ? 1 : 0, is_null);
}

}  // namespace yaap::core::kernels
