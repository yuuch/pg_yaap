#pragma once

/*
 * executor/common/codec_spec.hpp
 *
 * Host-neutral POD wire-codec descriptor contract shared between the pipeline
 * compiler / frozen plan descriptors and the host edge codec adapter.
 * Contains zero host backend headers and zero host wire/typmod bit-encodings.
 */

#include "types/external_type.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <type_traits>

namespace pg_yaap {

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
BuildDefaultColumnCodecSpec(const yaap::core::LogicalType &type,
                            const yaap::core::TypeRegistry &reg) noexcept
{
	using yaap::core::ExternalTypeDescriptor;
	using yaap::core::kInvalidTypeHandle;
	using yaap::core::LogicalTypeId;

	ColumnCodecSpec spec{};
	spec.physical_type = static_cast<uint8_t>(type.physical_type);
	spec.scale = type.scale;
	if (type.IsUnconstrainedDecimal())
		spec.flags |= kCodecFlagAllowNumericRound;
	spec.fixed_len = type.fixed_byte_len;
	spec.byval_len = static_cast<uint8_t>(yaap::core::PhysicalTypeByteWidth(type.physical_type));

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
		case LogicalTypeId::DECIMAL:     spec.kind = ColumnCodecKind::kNumericScaled; break;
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
		case LogicalTypeId::BPCHAR:      spec.kind = ColumnCodecKind::kBpchar; break;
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

}  // namespace pg_yaap
