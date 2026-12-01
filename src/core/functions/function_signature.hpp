#pragma once

#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace yaap::core {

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

	kAddF64,
	kSubF64,
	kMulF64,
	kDivF64,
	kNegF64,
	kAbsF64,
	kRoundF64,
	kFloorF64,
	kCeilF64,

	/* Comparisons (CmpKind encoded in step.op_param) */
	kCmpI32,
	kCmpI64,
	kCmpU32,
	kCmpDec,
	kCmpF64,
	kCmpStrEqNe,
	kCmpStrOrder,
	kCmpBytesEqNe,
	kCmpBytesOrder,

	/* Three-valued boolean & NULL helpers */
	kBoolAnd,
	kBoolOr,
	kBoolNot,
	kIsNull,
	kIsNotNull,
	kNullIf,
	kCoalesce,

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

struct FunctionSignature {
	std::string name;
	std::vector<LogicalTypeId> arg_types;
	LogicalTypeId return_type = LogicalTypeId::INVALID;
	bool variadic_last = false;

	bool Matches(const std::string &target_name,
				 const std::vector<LogicalTypeId> &call_args) const noexcept
	{
		if (name != target_name)
			return false;
		if (!variadic_last)
		{
			if (arg_types.size() != call_args.size())
				return false;
			for (size_t i = 0; i < arg_types.size(); ++i)
			{
				if (arg_types[i] != LogicalTypeId::INVALID && arg_types[i] != call_args[i])
					return false;
			}
			return true;
		}
		if (arg_types.empty() || call_args.size() < arg_types.size() - 1)
			return false;
		const size_t fixed = arg_types.size() - 1;
		for (size_t i = 0; i < fixed; ++i)
		{
			if (call_args[i] != arg_types[i])
				return false;
		}
		const LogicalTypeId var_type = arg_types.back();
		for (size_t i = fixed; i < call_args.size(); ++i)
		{
			if (var_type != LogicalTypeId::INVALID && call_args[i] != var_type)
				return false;
		}
		return true;
	}
};

struct FunctionProperties {
	bool deterministic = true;
	bool default_null_behavior = true;
	bool can_throw_on_active_row = false;
	ExecutionPlacement placement = ExecutionPlacement::ANY_WORKER;
};

}  // namespace yaap::core
