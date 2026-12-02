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

	/* Comparisons (CmpKind encoded in step.op_param) */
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

struct FunctionSignature {
	std::string name;
	std::vector<LogicalTypeId> arg_types;
	LogicalTypeId return_type = LogicalTypeId::INVALID;
};

struct FunctionProperties {
	bool deterministic = true;
	bool default_null_behavior = true;
	bool can_throw_on_active_row = false;
	ExecutionPlacement placement = ExecutionPlacement::ANY_WORKER;
};

}  // namespace yaap::core
