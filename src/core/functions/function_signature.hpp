#pragma once

#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace yaap::core {

inline constexpr uint64_t
Fnv1a64(std::string_view sv) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	for (unsigned char c : sv)
	{
		h ^= static_cast<uint64_t>(c);
		h *= 1099511628211ULL;
	}
	return h;
}

static constexpr uint8_t kSigMaxInlineArgs = 16;

enum class ExecutionPlacement : uint8_t {
	ANY_WORKER = 0,
	LEADER_ONLY = 1,
};

enum class FunctionProviderKind : uint8_t {
	NATIVE = 0,
	HOST_ADAPTER = 1,
};

enum class NativeKernelId : uint16_t {
	kNone = 0,

	/* Integer / Decimal / Floating arithmetic */
	kAddI16Checked,
	kSubI16Checked,
	kMulI16Checked,
	kDivI16Checked,
	kModI16Checked,
	kNegI16Checked,
	kAbsI16Checked,

	kAddI32Checked,
	kSubI32Checked,
	kMulI32Checked,
	kDivI32Checked,
	kModI32Checked,
	kNegI32Checked,
	kAbsI32Checked,

	kAddI64Checked,
	kSubI64Checked,
	kMulI64Checked,
	kDivI64Checked,
	kModI64Checked,
	kNegI64Checked,
	kAbsI64Checked,

	kAddDec,
	kSubDec,
	kMulDec,
	kDivDec,
	kModDec,
	kNegDec,
	kAbsDec,
	kRoundDec,
	kFloorDec,
	kCeilDec,
	kRescaleDec,

	kAddF32,
	kSubF32,
	kMulF32,
	kDivF32,
	kNegF32,
	kAbsF32,

	kAddF64,
	kSubF64,
	kMulF64,
	kDivF64,
	kNegF64,
	kAbsF64,
	kRoundF64,
	kFloorF64,
	kCeilF64,

	/* Comparisons (CmpKind encoded in step.bind_data) */
	kCmpU8,
	kCmpI16,
	kCmpI32,
	kCmpI64,
	kCmpU32,
	kCmpDec,
	kCmpF32,
	kCmpF64,
	kCmpStrEqNe,
	kCmpStrOrder,
	kCmpBytesEqNe,
	kCmpBytesOrder,
	kCmpInterval,
	kCmpTimetz,
	kCmpVarNumeric,
	kInConstSet,

	/* Three-valued boolean & NULL helpers */
	kBoolAnd,
	kBoolOr,
	kBoolNot,
	kIsNull,
	kIsNotNull,
	kIsFalse,
	kIsNotFalse,
	kNullIf,
	kCoalesce,
	kMinMax,

	/* String & byte-slice kernels */
	kStrLike,
	kStrILike,
	kStrNotLike,
	kStrNotILike,
	kStrPrefixLike,
	kStrPrefixSlice,
	kStrSubstring,
	kStrLength,
	kStrBtrim,
	kStrLtrim,
	kStrRtrim,
	kStrReplace,
	kStrLower,
	kStrUpper,
	kStrConcat,
	kStrByteLen,

	/* Datetime kernels */
	kDateAddDays,
	kDateSubDays,
	kExtractDateField,
	kExtractTimestampField,
	kDateTruncTimestamp,

	/* Explicit casts */
	kCastIntToInt,
	kCastIntToDec,
	kCastDecToInt,
	kCastDecToDec,
	kCastIntToFloat,
	kCastFloatToInt,
	kCastFloatToFloat,
	kCastDecToFloat,
	kCastFloatToDec,
	kCastIntToStr,
	kCastDecToStr,
	kCastFloatToStr,
	kCastBoolToStr,
	kCastDateToTimestamp,
	kCastTimestampToDate,
	kCastStrToInt,
	kCastStrToDec,
	kCastStrToFloat,
	kCastBpcharTrim,
	kCastReinterpret,
	kChar1ByteToStr,

	/* Slot copy */
	kCopySlot,

	kCount,
};

enum class CmpKind : uint8_t {
	EQ = 0,
	NE = 1,
	LT = 2,
	LE = 3,
	GT = 4,
	GE = 5,
	IS_DISTINCT = 6,
	IS_NOT_DISTINCT = 7,
};

enum class DatetimeField : uint8_t {
	YEAR = 0,
	MONTH = 1,
	DAY = 2,
	HOUR = 3,
	MINUTE = 4,
	SECOND = 5,
	DOW = 6,
	DOY = 7,
	EPOCH = 8,
};

enum class DateTruncUnit : uint8_t {
	SECOND = 0,
	MINUTE = 1,
	HOUR = 2,
	DAY = 3,
	MONTH = 4,
	YEAR = 5,
	WEEK = 6,
};

enum class BindDataKind : uint8_t {
	NONE = 0,
	CMP = 1,
	DATETIME_FIELD = 2,
	DATE_TRUNC = 3,
	ROUND_DIGITS = 4,
	BOOL_STR_FORMAT = 5,
	NUMERIC_TYPMOD = 6,
};

/* Strongly typed 16-byte POD replacing raw uint64_t op_param across
 * BoundFunction, SerializedFunctionBinding, and SerializedExprStep. */
struct KernelBindData {
	BindDataKind kind = BindDataKind::NONE;
	uint8_t flags = 0;
	int8_t scale = 0;
	uint8_t sub_op = 0;
	int32_t i32 = 0;
	int64_t i64 = 0;

	static constexpr KernelBindData None() noexcept { return KernelBindData{}; }

	static constexpr KernelBindData Cmp(CmpKind cmp) noexcept
	{
		return KernelBindData{
			BindDataKind::CMP, 0, 0, static_cast<uint8_t>(cmp), static_cast<int32_t>(cmp), 0};
	}

	static constexpr KernelBindData Datetime(DatetimeField field) noexcept
	{
		return KernelBindData{
			BindDataKind::DATETIME_FIELD, 0, 0, static_cast<uint8_t>(field), static_cast<int32_t>(field), 0};
	}

	static constexpr KernelBindData DateTrunc(DateTruncUnit unit) noexcept
	{
		return KernelBindData{
			BindDataKind::DATE_TRUNC, 0, 0, static_cast<uint8_t>(unit), static_cast<int32_t>(unit), 0};
	}

	static constexpr KernelBindData RoundDigits(int32_t digits) noexcept
	{
		return KernelBindData{BindDataKind::ROUND_DIGITS, 0, 0, 0, digits, static_cast<int64_t>(digits)};
	}

	static constexpr KernelBindData BoolStrFormat(bool short_tf) noexcept
	{
		return KernelBindData{
			BindDataKind::BOOL_STR_FORMAT, static_cast<uint8_t>(short_tf ? 1 : 0), 0, 0, short_tf ? 1 : 0, 0};
	}

	static constexpr KernelBindData NumericTypmod(uint8_t precision, int8_t scale) noexcept
	{
		return KernelBindData{
			BindDataKind::NUMERIC_TYPMOD, precision, scale, 0, static_cast<int32_t>(precision), 0};
	}

	constexpr CmpKind AsCmpKind() const noexcept
	{
		return static_cast<CmpKind>(sub_op);
	}

	constexpr DatetimeField AsDatetimeField() const noexcept
	{
		return static_cast<DatetimeField>(sub_op);
	}

	constexpr DateTruncUnit AsDateTruncUnit() const noexcept
	{
		return static_cast<DateTruncUnit>(sub_op);
	}

	constexpr int32_t AsRoundDigits() const noexcept
	{
		return (kind == BindDataKind::ROUND_DIGITS) ? i32 : 0;
	}

	constexpr bool AsBoolShortTf() const noexcept
	{
		return (kind == BindDataKind::BOOL_STR_FORMAT) && (flags != 0 || i32 != 0);
	}

	constexpr uint8_t AsNumericTypmodPrecision() const noexcept
	{
		return (kind == BindDataKind::NUMERIC_TYPMOD) ? flags : 0;
	}

	constexpr bool operator==(const KernelBindData &o) const noexcept
	{
		return kind == o.kind && flags == o.flags && scale == o.scale &&
			   sub_op == o.sub_op && i32 == o.i32 && i64 == o.i64;
	}

	constexpr bool operator!=(const KernelBindData &o) const noexcept
	{
		return !(*this == o);
	}

	constexpr uint64_t Hash() const noexcept
	{
		uint64_t h = 14695981039346656037ULL;
		auto mix = [&](uint64_t v) noexcept {
			h ^= v;
			h *= 1099511628211ULL;
		};
		mix(static_cast<uint64_t>(kind));
		mix(static_cast<uint64_t>(flags));
		mix(static_cast<uint64_t>(static_cast<uint8_t>(scale)));
		mix(static_cast<uint64_t>(sub_op));
		mix(static_cast<uint64_t>(static_cast<uint32_t>(i32)));
		mix(static_cast<uint64_t>(i64));
		return h;
	}
};

static_assert(sizeof(KernelBindData) == 16, "KernelBindData must stay compact 16-byte POD");
static_assert(std::is_trivially_copyable_v<KernelBindData>,
			  "KernelBindData must remain trivially copyable");

enum FunctionEnvDepFlags : uint8_t {
	kFuncEnvDepNone       = 0,
	kFuncEnvDepCollation  = 1 << 0,
	kFuncEnvDepTimezone   = 1 << 1,
	kFuncEnvDepSessionGuc = 1 << 2,
	kFuncEnvDepNullIfEq   = 1 << 3,
};

struct FunctionSignature {
	std::string name;
	std::vector<LogicalType> arg_types;
	LogicalType return_type = LogicalType::Invalid();
};

struct FunctionProperties {
	bool deterministic = true;
	bool default_null_behavior = true;
	bool can_throw_on_active_row = false;
	bool leakproof = false;
	/* True when static/plan-time domain validation on non-null constant
	 * arguments may reject the call even when another argument is NULL. */
	bool validates_const_args_on_null = false;
	uint8_t env_deps = kFuncEnvDepNone;
	ExecutionPlacement placement = ExecutionPlacement::ANY_WORKER;
};

static_assert(std::is_trivially_copyable_v<FunctionProperties>,
			  "FunctionProperties must remain trivially copyable");

inline constexpr bool
IsNativeCastKernel(NativeKernelId kid) noexcept
{
	switch (kid)
	{
		case NativeKernelId::kCastIntToInt:
		case NativeKernelId::kCastIntToDec:
		case NativeKernelId::kCastDecToInt:
		case NativeKernelId::kCastDecToDec:
		case NativeKernelId::kCastIntToFloat:
		case NativeKernelId::kCastFloatToInt:
		case NativeKernelId::kCastFloatToFloat:
		case NativeKernelId::kCastDecToFloat:
		case NativeKernelId::kCastFloatToDec:
		case NativeKernelId::kCastIntToStr:
		case NativeKernelId::kCastDecToStr:
		case NativeKernelId::kCastFloatToStr:
		case NativeKernelId::kCastBoolToStr:
		case NativeKernelId::kCastDateToTimestamp:
		case NativeKernelId::kCastTimestampToDate:
		case NativeKernelId::kCastStrToInt:
		case NativeKernelId::kCastStrToDec:
		case NativeKernelId::kCastStrToFloat:
		case NativeKernelId::kCastBpcharTrim:
		case NativeKernelId::kCastReinterpret:
		case NativeKernelId::kChar1ByteToStr:
		case NativeKernelId::kCopySlot:
			return true;
		default:
			return false;
	}
}

inline constexpr bool
IsNativeUnaryMinusKernel(NativeKernelId kid) noexcept
{
	switch (kid)
	{
		case NativeKernelId::kNegI16Checked:
		case NativeKernelId::kNegI32Checked:
		case NativeKernelId::kNegI64Checked:
		case NativeKernelId::kNegDec:
		case NativeKernelId::kNegF32:
		case NativeKernelId::kNegF64:
			return true;
		default:
			return false;
	}
}

inline constexpr bool
IsNativeComparisonKernel(NativeKernelId kid) noexcept
{
	switch (kid)
	{
		case NativeKernelId::kCmpU8:
		case NativeKernelId::kCmpI16:
		case NativeKernelId::kCmpI32:
		case NativeKernelId::kCmpI64:
		case NativeKernelId::kCmpU32:
		case NativeKernelId::kCmpDec:
		case NativeKernelId::kCmpF32:
		case NativeKernelId::kCmpF64:
		case NativeKernelId::kCmpStrEqNe:
		case NativeKernelId::kCmpStrOrder:
		case NativeKernelId::kCmpBytesEqNe:
		case NativeKernelId::kCmpBytesOrder:
		case NativeKernelId::kCmpInterval:
		case NativeKernelId::kCmpTimetz:
		case NativeKernelId::kCmpVarNumeric:
			return true;
		default:
			return false;
	}
}

inline constexpr bool
IsNativeLikeKernel(NativeKernelId kid) noexcept
{
	switch (kid)
	{
		case NativeKernelId::kStrLike:
		case NativeKernelId::kStrILike:
		case NativeKernelId::kStrNotLike:
		case NativeKernelId::kStrNotILike:
		case NativeKernelId::kStrPrefixLike:
			return true;
		default:
			return false;
	}
}

inline constexpr bool
IsNativeHeavyStringKernel(NativeKernelId kid) noexcept
{
	if (IsNativeLikeKernel(kid))
		return true;
	switch (kid)
	{
		case NativeKernelId::kStrSubstring:
		case NativeKernelId::kStrBtrim:
		case NativeKernelId::kStrLtrim:
		case NativeKernelId::kStrRtrim:
		case NativeKernelId::kStrReplace:
		case NativeKernelId::kStrLower:
		case NativeKernelId::kStrUpper:
		case NativeKernelId::kStrConcat:
			return true;
		default:
			return false;
	}
}

inline constexpr bool
IsNativeNonStrictKernel(NativeKernelId kid, const KernelBindData &bd) noexcept
{
	switch (kid)
	{
		case NativeKernelId::kIsNull:
		case NativeKernelId::kIsNotNull:
		case NativeKernelId::kIsFalse:
		case NativeKernelId::kIsNotFalse:
		case NativeKernelId::kNullIf:
		case NativeKernelId::kCoalesce:
		case NativeKernelId::kMinMax:
		case NativeKernelId::kBoolAnd:
		case NativeKernelId::kBoolOr:
		case NativeKernelId::kInConstSet:
			return true;
		default:
			break;
	}
	return bd.kind == BindDataKind::CMP &&
		   (bd.AsCmpKind() == CmpKind::IS_DISTINCT ||
			bd.AsCmpKind() == CmpKind::IS_NOT_DISTINCT);
}

}  // namespace yaap::core
