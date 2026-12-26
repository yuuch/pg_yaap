#pragma once

/*
 * core/types/codec_spec.hpp
 *
 * Host-neutral POD wire-codec descriptors and packed 32-bit numeric typmod
 * arithmetic shared across Core, Executor descriptors/compiler, and Host
 * edge codecs. Contains zero host backend headers.
 */

#include "types/decimal.hpp"

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace yaap::core {

inline constexpr int kCompactNumericDecDigits = 4;
inline constexpr int kCompactNumericNBase = 10000;
inline constexpr int32_t kPackedTypmodHeaderBias = 4;

inline int
GetNumericScaleFromPackedTypmod(int32_t typmod) noexcept
{
	if (typmod < kPackedTypmodHeaderBias)
		return kDefaultNumericScale;
	return ((((typmod - kPackedTypmodHeaderBias) & 0x7ff) ^ 1024) - 1024);
}

inline int
GetNumericPrecisionFromPackedTypmod(int32_t typmod) noexcept
{
	if (typmod < kPackedTypmodHeaderBias)
		return -1;
	return ((typmod - kPackedTypmodHeaderBias) >> 16) & 0xffff;
}

inline bool
DecodePackedNumericTypmod(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept
{
	if (typmod < kPackedTypmodHeaderBias)
	{
		prec = static_cast<uint8_t>(kDefaultNumericPrecision);
		scale = static_cast<int8_t>(kDefaultNumericScale);
		return true;
	}
	const uint32_t raw = static_cast<uint32_t>(typmod - kPackedTypmodHeaderBias);
	const int raw_prec = static_cast<int>((raw >> 16) & 0xFFFF);
	const int raw_scale = static_cast<int>(((raw & 0x7FF) ^ 1024) - 1024);
	if (raw_scale < 0 || raw_scale > 18 || raw_prec > 38)
		return false;
	prec = static_cast<uint8_t>(std::max(0, raw_prec));
	scale = static_cast<int8_t>(raw_scale);
	return true;
}

inline int32_t
MakePackedNumericTypmod(int precision, int scale) noexcept
{
	return ((precision << 16) | (scale & 0x7ff)) + kPackedTypmodHeaderBias;
}

enum class DeformDecodeKind : uint8_t {
	kInt16 = 0,
	kInt32,
	kInt64,
	kDate32,
	kFloat8,
	kNumeric,
	kNumeric128,
	kStringRef,
	kName,
	kBpchar1,
	kBool1,
	kChar1,
	kUInt32,
	kFloat4,
	kFixedBytes,
	kVarlenaRaw,
};

struct DeformDecodeSpec {
	DeformDecodeKind kind = DeformDecodeKind::kInt64;
	uint16_t         fixed_byte_len = 0;
};

static_assert(std::is_trivially_copyable_v<DeformDecodeSpec>);

enum class ColumnCodecKind : uint8_t {
	kNone = 0,
	kBool,
	kChar1,
	kInt2,
	kInt4,
	kInt8,
	kUInt32Oid,
	kFloat4,
	kFloat8,
	kNumericScaled,
	kDate,
	kTime,
	kTimestamp,
	kTimestamptz,
	kText,
	kVarchar,
	kBpchar,
	kName,
	kUuid,
	kBytea,
	kByValPassThrough,
	kFixedPassThrough,
	kVarlenaPassThrough,
	kCString,
};

inline constexpr uint8_t kCodecFlagAllowNumericRound = 1u << 0;

enum class VarNumericAggOp : uint8_t {
	kSum = 0,
	kAvg = 1,
	kStddevSamp = 2,
	kStddevPop = 3,
	kVarSamp = 4,
	kVarPop = 5,
};

struct ColumnCodecSpec {
	uint32_t        host_type_tag = 0;
	int32_t         host_type_mod = -1;
	ColumnCodecKind kind = ColumnCodecKind::kNone;
	uint8_t         physical_type = 0; /* yaap::core::PhysicalType */
	uint8_t         byval_len = 0;
	int8_t          scale = 0;
	uint16_t        fixed_len = 0;
	uint8_t         flags = 0;
	uint8_t         _pad = 0;
};

static_assert(std::is_trivially_copyable_v<ColumnCodecSpec>);

}  // namespace yaap::core
