#pragma once

/*
 * core/types/codec_spec.hpp
 *
 * Host-neutral POD wire-codec descriptors and packed 32-bit numeric typmod
 * arithmetic shared across Core, Executor descriptors/compiler, and Host
 * edge codecs. Contains zero host backend headers.
 */

#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"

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

inline ColumnCodecSpec
BuildDefaultColumnCodecSpec(const LogicalType &type, const TypeRegistry &reg) noexcept
{
	ColumnCodecSpec spec{};
	spec.physical_type = static_cast<uint8_t>(type.physical_type);
	spec.scale = type.scale;
	if (type.IsUnconstrainedDecimal())
		spec.flags |= kCodecFlagAllowNumericRound;
	spec.fixed_len = type.fixed_byte_len;
	spec.byval_len = static_cast<uint8_t>(PhysicalTypeByteWidth(type.physical_type));

	if (type.ext_handle != kInvalidTypeHandle && !type.IsNested())
	{
		if (const ExternalTypeDescriptor *ext = reg.Find(type.ext_handle))
		{
			spec.host_type_tag = ext->host_type_tag;
			spec.host_type_mod = ext->host_type_mod;
		}
	}

	switch (type.id)
	{
		case LogicalTypeId::BOOLEAN:     spec.kind = ColumnCodecKind::kBool; break;
		case LogicalTypeId::CHAR1:       spec.kind = ColumnCodecKind::kChar1; break;
		case LogicalTypeId::TINYINT:
		case LogicalTypeId::SMALLINT:    spec.kind = ColumnCodecKind::kInt2; break;
		case LogicalTypeId::INTEGER:     spec.kind = ColumnCodecKind::kInt4; break;
		case LogicalTypeId::BIGINT:      spec.kind = ColumnCodecKind::kInt8; break;
		case LogicalTypeId::UINTEGER:    spec.kind = ColumnCodecKind::kUInt32Oid; break;
		case LogicalTypeId::REAL:        spec.kind = ColumnCodecKind::kFloat4; break;
		case LogicalTypeId::DOUBLE:      spec.kind = ColumnCodecKind::kFloat8; break;
		case LogicalTypeId::DECIMAL:
			spec.kind = ColumnCodecKind::kNumericScaled;
			if (type.precision > 0 && spec.host_type_mod < kPackedTypmodHeaderBias)
				spec.host_type_mod = MakePackedNumericTypmod(type.precision, type.scale);
			break;
		case LogicalTypeId::DATE:        spec.kind = ColumnCodecKind::kDate; break;
		case LogicalTypeId::TIME:        spec.kind = ColumnCodecKind::kTime; break;
		case LogicalTypeId::TIMETZ:
			spec.kind = ColumnCodecKind::kFixedPassThrough;
			spec.fixed_len = 12;
			break;
		case LogicalTypeId::TIMESTAMP:   spec.kind = ColumnCodecKind::kTimestamp; break;
		case LogicalTypeId::TIMESTAMPTZ: spec.kind = ColumnCodecKind::kTimestamptz; break;
		case LogicalTypeId::INTERVAL:
			spec.kind = ColumnCodecKind::kFixedPassThrough;
			spec.fixed_len = 16;
			break;
		case LogicalTypeId::VARCHAR:     spec.kind = ColumnCodecKind::kText; break;
		case LogicalTypeId::BPCHAR:
			spec.kind = ColumnCodecKind::kBpchar;
			if (type.fixed_byte_len > 0 && spec.host_type_mod < kPackedTypmodHeaderBias)
				spec.host_type_mod = static_cast<int32_t>(type.fixed_byte_len) + kPackedTypmodHeaderBias;
			break;
		case LogicalTypeId::UUID:
			spec.kind = ColumnCodecKind::kUuid;
			spec.fixed_len = 16;
			break;
		case LogicalTypeId::VARBINARY:   spec.kind = ColumnCodecKind::kBytea; break;
		case LogicalTypeId::VARNUMERIC:  spec.kind = ColumnCodecKind::kVarlenaPassThrough; break;
		default:
			if (spec.byval_len > 0)
				spec.kind = ColumnCodecKind::kByValPassThrough;
			else if (spec.fixed_len > 0)
				spec.kind = ColumnCodecKind::kFixedPassThrough;
			break;
	}
	return spec;
}

}  // namespace yaap::core
