#pragma once

#include "expression/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "functions/scalar_function.hpp"
#include "types/decimal.hpp"
#include "util/bitmask_util.hpp"

#include <algorithm>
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

namespace detail {

inline void
OrNullsInPlace(uint8_t *__restrict dst, const uint8_t *__restrict src, uint16_t count) noexcept
{
	for (uint16_t r = 0; r < count; ++r)
		dst[r] = static_cast<uint8_t>(dst[r] | src[r]);
}

inline void
OrNullsDistinct(uint8_t *__restrict dst,
				const uint8_t *__restrict l,
				const uint8_t *__restrict r,
				uint16_t count) noexcept
{
	for (uint16_t row = 0; row < count; ++row)
		dst[row] = static_cast<uint8_t>(l[row] | r[row]);
}

}  // namespace detail

inline bool
ColumnHasNulls(const uint8_t *nulls, uint16_t count) noexcept
{
	return bitmask_util::AnyNonZero(nulls, count);
}

inline void
PropagateUnaryNullsKnown(uint8_t *out_nulls,
					   const uint8_t *in_nulls,
					   bool in_has_nulls,
					   uint16_t count) noexcept
{
	if (count == 0)
		return;
	if (!in_has_nulls)
	{
		if (out_nulls != in_nulls)
			std::memset(out_nulls, 0, count);
		return;
	}
	if (out_nulls != in_nulls)
		std::memcpy(out_nulls, in_nulls, count);
}

inline void
PropagateUnaryNulls(uint8_t *out_nulls, const uint8_t *in_nulls, uint16_t count) noexcept
{
	PropagateUnaryNullsKnown(out_nulls, in_nulls, ColumnHasNulls(in_nulls, count), count);
}

inline void
PropagateBinaryNullsKnown(uint8_t *out_nulls,
						const uint8_t *l_nulls,
						bool l_has,
						const uint8_t *r_nulls,
						bool r_has,
						uint16_t count) noexcept
{
	if (count == 0)
		return;
	if (!l_has && !r_has)
	{
		if (out_nulls != l_nulls && out_nulls != r_nulls)
			std::memset(out_nulls, 0, count);
		return;
	}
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
	if (out_nulls == l_nulls && out_nulls == r_nulls)
		return;
	if (out_nulls == l_nulls)
	{
		detail::OrNullsInPlace(out_nulls, r_nulls, count);
		return;
	}
	if (out_nulls == r_nulls)
	{
		detail::OrNullsInPlace(out_nulls, l_nulls, count);
		return;
	}
	detail::OrNullsDistinct(out_nulls, l_nulls, r_nulls, count);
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
	any_null_out = l_has || r_has;
	PropagateBinaryNullsKnown(out_nulls, l_nulls, l_has, r_nulls, r_has, count);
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

inline uint8_t
SignMagnitudeBitsFromFold32(uint32_t fold) noexcept
{
	return fold == 0 ? 0 : static_cast<uint8_t>(32 - __builtin_clz(fold));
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

inline uint8_t
SignMagnitudeBitsFromFold(uint64_t fold) noexcept
{
	return fold == 0 ? 0 : static_cast<uint8_t>(64 - __builtin_clzll(fold));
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

struct FlatWideWriter {
	EvalBatchArena &arena;
	uint8_t slot;
	uint16_t physical_count;
	int64_t *i64;
	NumericWideInt *wide;

	FlatWideWriter(EvalBatchArena &a, uint8_t s, uint16_t phys_count, bool start_wide = false)
		: arena(a),
		  slot(s),
		  physical_count(phys_count),
		  i64(a.EnsureInt64Slot(s)),
		  wide((start_wide || a.HasWide128(s)) ? a.EnsureWide128Slot(s, phys_count) : nullptr)
	{}

	inline bool Write(uint16_t row, NumericWideInt val)
	{
		if (YAAP_UNLIKELY(wide != nullptr))
		{
			wide[row] = val;
			i64[row] = static_cast<int64_t>(WideIntLow64(val));
			return false;
		}
		if (YAAP_UNLIKELY(!WideIntFitsInt64(val)))
		{
			wide = arena.EnsureWide128Slot(slot, physical_count);
			wide[row] = val;
			i64[row] = static_cast<int64_t>(WideIntLow64(val));
			return true;
		}
		i64[row] = static_cast<int64_t>(WideIntLow64(val));
		return false;
	}
};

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

template <typename T>
constexpr BatchVectorBank
BankFor() noexcept
{
	if constexpr (std::is_same_v<T, int32_t>)
		return BatchVectorBank::INT32;
	else if constexpr (std::is_same_v<T, int64_t>)
		return BatchVectorBank::INT64;
	else if constexpr (std::is_same_v<T, double>)
		return BatchVectorBank::DOUBLE;
	else
		return BatchVectorBank::STRING;
}

template <typename T>
inline T *
EnsureTypedSlot(EvalBatchArena &arena, uint8_t slot)
{
	if constexpr (std::is_same_v<T, int32_t>)
		return arena.EnsureInt32Slot(slot);
	else if constexpr (std::is_same_v<T, int64_t>)
		return arena.EnsureInt64Slot(slot);
	else if constexpr (std::is_same_v<T, double>)
		return arena.EnsureDoubleSlot(slot);
	else
		return arena.EnsureStringSlot(slot);
}

template <typename T>
inline T
ReadConstantValue(const EvalBatchArena &arena, const StepOperand &op) noexcept
{
	if constexpr (std::is_same_v<T, int32_t>)
	{
		return op.bank == BatchVectorBank::INT32
			? arena.ConstantInt32(op.slot)
			: static_cast<int32_t>(arena.ConstantInt64(op.slot));
	}
	else if constexpr (std::is_same_v<T, int64_t>)
	{
		return op.bank == BatchVectorBank::INT32
			? static_cast<int64_t>(arena.ConstantInt32(op.slot))
			: arena.ConstantInt64(op.slot);
	}
	else if constexpr (std::is_same_v<T, double>)
	{
		return arena.ConstantDouble(op.slot);
	}
	else
	{
		return arena.ConstantString(op.slot);
	}
}

template <typename T>
inline void
EmitConstant(EvalBatchArena &arena, uint8_t slot, T val, bool is_null)
{
	if constexpr (std::is_same_v<T, int32_t>)
		arena.SetInt32Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, int64_t>)
		arena.SetInt64Constant(slot, val, is_null);
	else if constexpr (std::is_same_v<T, double>)
		arena.SetDoubleConstant(slot, val, is_null);
}

template <typename T>
struct InputView {
	const T *__restrict data = nullptr;
	const uint8_t *__restrict nulls = nullptr;
	T const_val{};
	bool is_const = false;
	bool is_const_null = false;
	bool has_nulls = false;
};

template <typename T>
struct OutputView {
	T *__restrict data = nullptr;
	uint8_t *__restrict nulls = nullptr;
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
	EnsureMaterializedFlat(arena, op);
	view.data = EnsureTypedSlot<T>(arena, op.slot);
	const uint8_t *n = arena.TryNullsSlot(op.slot);
	view.has_nulls = ColumnHasNulls(n, count);
	view.nulls = view.has_nulls ? n : nullptr;
	return view;
}

template <typename T>
inline OutputView<T>
PrepareOutputView(EvalBatchArena &arena, const StepOperand &out)
{
	arena.ClearConstant(out.slot);
	if constexpr (std::is_same_v<T, int64_t>)
		arena.ClearWide128(out.slot);
	OutputView<T> view{};
	view.data = EnsureTypedSlot<T>(arena, out.slot);
	view.nulls = arena.EnsureNullsSlot(out.slot);
	return view;
}

}  // namespace yaap::core::kernels
