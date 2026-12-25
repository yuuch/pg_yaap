#pragma once

#include "types/physical_type.hpp"

#include <cstdint>
#include <string>
#include <type_traits>

namespace yaap::core {

enum class LogicalTypeId : uint8_t {
	INVALID = 0,
	UNTYPED_NULL = 1,
	BOOLEAN = 2,
	TINYINT = 3,
	SMALLINT = 4,
	INTEGER = 5,
	BIGINT = 6,
	HUGEINT = 7,
	UINTEGER = 8,
	REAL = 9,
	DOUBLE = 10,
	DECIMAL = 11,
	DATE = 12,
	TIME = 13,
	TIMESTAMP = 14,
	TIMESTAMPTZ = 15,
	INTERVAL = 16,
	VARCHAR = 17,
	BPCHAR = 18,
	UUID = 19,
	VARBINARY = 20,
	EXTERNAL = 21,
	TIMETZ = 22,
	LIST = 23,
	STRUCT = 24,
	ARRAY = 25,
	CHAR1 = 26,
	VARNUMERIC = 27,
};

enum TypeCapabilityFlags : uint8_t {
	kCapNone = 0,
	kCapPassThroughSafe = 1 << 0,
	kCapByteHashEq = 1 << 1,
	kCapByteOrderable = 1 << 2,
};

enum LogicalTypeFlags : uint8_t {
	kFlagNone                 = 0,
	kFlagBpcharSingleByte     = 1 << 0,
	kFlagTrimSpaces           = 1 << 1,
	kFlagUnconstrainedDecimal = 1 << 2,
};

using TypeHandle = uint32_t;
inline constexpr TypeHandle kInvalidTypeHandle = 0;
inline constexpr TypeHandle kFirstExternalTypeHandle = 100;
inline constexpr TypeHandle kFirstNestedTypeHandle = 0x40000000u;

struct TypeTraits {
	uint8_t  capabilities = kCapNone;
	uint8_t  flags = kFlagNone;
	uint32_t collation_tag = 0;

	constexpr bool operator==(const TypeTraits &other) const noexcept
	{
		return capabilities == other.capabilities &&
			   flags == other.flags &&
			   collation_tag == other.collation_tag;
	}

	constexpr bool operator!=(const TypeTraits &other) const noexcept
	{
		return !(*this == other);
	}
};

struct LogicalType {
	LogicalTypeId id = LogicalTypeId::INVALID;
	PhysicalType  physical_type = PhysicalType::INT32;
	uint8_t       capabilities = kCapNone;
	uint8_t       precision = 0;
	int8_t        scale = 0;
	uint8_t       flags = kFlagNone;
	uint16_t      fixed_byte_len = 0;
	TypeHandle    ext_handle = kInvalidTypeHandle;
	uint32_t      collation_tag = 0;

	static constexpr uint8_t kFullCaps =
		kCapPassThroughSafe | kCapByteHashEq | kCapByteOrderable;

	static constexpr LogicalType Invalid() noexcept { return LogicalType{}; }

	static constexpr LogicalType UntypedNull() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::UNTYPED_NULL;
		t.physical_type = PhysicalType::INT64;
		t.capabilities = kCapPassThroughSafe;
		return t;
	}

	static constexpr LogicalType Boolean() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::BOOLEAN;
		t.physical_type = PhysicalType::BOOL;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Tinyint() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::TINYINT;
		t.physical_type = PhysicalType::INT8;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType SingleByteChar() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::CHAR1;
		t.physical_type = PhysicalType::INT8;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Smallint() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::SMALLINT;
		t.physical_type = PhysicalType::INT16;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Integer() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::INTEGER;
		t.physical_type = PhysicalType::INT32;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Bigint() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::BIGINT;
		t.physical_type = PhysicalType::INT64;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Hugeint() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::HUGEINT;
		t.physical_type = PhysicalType::INT128;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType UInteger() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::UINTEGER;
		t.physical_type = PhysicalType::UINT32;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Real() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::REAL;
		t.physical_type = PhysicalType::FLOAT32;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Double() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::DOUBLE;
		t.physical_type = PhysicalType::FLOAT64;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Decimal(uint8_t prec = 18, int8_t sc = 3) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::DECIMAL;
		t.physical_type = (prec > 18) ? PhysicalType::INT128 : PhysicalType::INT64;
		t.capabilities = kFullCaps;
		t.precision = prec;
		t.scale = sc;
		return t;
	}

	static constexpr LogicalType Date() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::DATE;
		t.physical_type = PhysicalType::INT32;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Time() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::TIME;
		t.physical_type = PhysicalType::INT64;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Timestamp() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::TIMESTAMP;
		t.physical_type = PhysicalType::INT64;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Timestamptz() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::TIMESTAMPTZ;
		t.physical_type = PhysicalType::INT64;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType Varchar(uint32_t coll_tag = 0,
										 uint8_t caps = kFullCaps) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::VARCHAR;
		t.physical_type = PhysicalType::STRING;
		t.capabilities = caps;
		t.collation_tag = coll_tag;
		return t;
	}

	static constexpr LogicalType Bpchar(uint16_t max_len = 0,
										uint32_t coll_tag = 0,
										uint8_t caps = kFullCaps,
										bool single_byte_encoding = false) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::BPCHAR;
		t.physical_type = PhysicalType::STRING;
		t.capabilities = caps;
		t.flags = kFlagTrimSpaces |
			((single_byte_encoding && max_len == 1 && (caps & kCapByteOrderable) != 0)
				? kFlagBpcharSingleByte
				: kFlagNone);
		t.fixed_byte_len = max_len;
		t.collation_tag = coll_tag;
		return t;
	}

	static constexpr LogicalType Uuid() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::UUID;
		t.physical_type = PhysicalType::FIXED_BYTES;
		t.capabilities = kFullCaps;
		t.fixed_byte_len = 16;
		return t;
	}

	static constexpr LogicalType Varbinary() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::VARBINARY;
		t.physical_type = PhysicalType::VAR_BYTES;
		t.capabilities = kFullCaps;
		return t;
	}

	static constexpr LogicalType VarNumeric() noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::VARNUMERIC;
		t.physical_type = PhysicalType::VAR_BYTES;
		t.capabilities = kCapPassThroughSafe;
		return t;
	}

	static constexpr LogicalType Interval(uint8_t caps = kCapPassThroughSafe) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::INTERVAL;
		t.physical_type = PhysicalType::FIXED_BYTES;
		t.capabilities = caps;
		t.fixed_byte_len = 16;
		return t;
	}

	static constexpr LogicalType Timetz(uint8_t caps = kCapPassThroughSafe | kCapByteHashEq) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::TIMETZ;
		t.physical_type = PhysicalType::FIXED_BYTES;
		t.capabilities = caps;
		t.fixed_byte_len = 12;
		return t;
	}

	static constexpr LogicalType List(TypeHandle child_table_handle,
									  uint8_t caps = kCapPassThroughSafe) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::LIST;
		t.physical_type = PhysicalType::VAR_BYTES;
		t.capabilities = caps;
		t.ext_handle = child_table_handle;
		return t;
	}

	static constexpr LogicalType Array(TypeHandle child_table_handle,
									   uint8_t caps = kCapPassThroughSafe) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::ARRAY;
		t.physical_type = PhysicalType::VAR_BYTES;
		t.capabilities = caps;
		t.ext_handle = child_table_handle;
		return t;
	}

	static constexpr LogicalType Struct(TypeHandle child_table_handle,
										uint8_t caps = kCapPassThroughSafe) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::STRUCT;
		t.physical_type = PhysicalType::VAR_BYTES;
		t.capabilities = caps;
		t.ext_handle = child_table_handle;
		return t;
	}

	static constexpr LogicalType External(TypeHandle handle,
										  PhysicalType phys,
										  uint16_t fixed_len,
										  uint8_t caps,
										  uint32_t coll_tag = 0,
										  uint8_t extra_flags = kFlagNone) noexcept
	{
		LogicalType t;
		t.id = LogicalTypeId::EXTERNAL;
		t.physical_type = phys;
		t.capabilities = caps;
		t.flags = extra_flags;
		t.fixed_byte_len = fixed_len;
		t.ext_handle = handle;
		t.collation_tag = coll_tag;
		return t;
	}

	constexpr bool IsValid() const noexcept { return id != LogicalTypeId::INVALID; }
	constexpr bool IsPassThroughSafe() const noexcept { return (capabilities & kCapPassThroughSafe) != 0; }
	constexpr bool SupportsByteHashEq() const noexcept { return (capabilities & kCapByteHashEq) != 0; }
	constexpr bool SupportsByteOrder() const noexcept { return (capabilities & kCapByteOrderable) != 0; }
	constexpr bool SupportsHashEq() const noexcept
	{
		return SupportsByteHashEq() ||
			   id == LogicalTypeId::INTERVAL ||
			   id == LogicalTypeId::TIMETZ ||
			   id == LogicalTypeId::VARNUMERIC;
	}
	constexpr bool SupportsOrder() const noexcept
	{
		return SupportsByteOrder() ||
			   id == LogicalTypeId::INTERVAL ||
			   id == LogicalTypeId::TIMETZ ||
			   id == LogicalTypeId::VARNUMERIC;
	}
	constexpr bool IsStringLike() const noexcept
	{
		return id == LogicalTypeId::VARCHAR || id == LogicalTypeId::BPCHAR ||
			   (id == LogicalTypeId::EXTERNAL && physical_type == PhysicalType::STRING);
	}
	constexpr bool IsSignedIntegral() const noexcept
	{
		return id == LogicalTypeId::TINYINT || id == LogicalTypeId::SMALLINT ||
			   id == LogicalTypeId::INTEGER || id == LogicalTypeId::BIGINT;
	}
	constexpr bool IsIntegral() const noexcept
	{
		return IsSignedIntegral() || id == LogicalTypeId::UINTEGER || id == LogicalTypeId::HUGEINT;
	}
	constexpr bool IsFloatingPoint() const noexcept
	{
		return id == LogicalTypeId::REAL || id == LogicalTypeId::DOUBLE;
	}
	constexpr bool IsNumericOrInt() const noexcept
	{
		return IsIntegral() || IsFloatingPoint() || id == LogicalTypeId::DECIMAL;
	}
	constexpr bool IsDateOrTimestamp() const noexcept
	{
		return id == LogicalTypeId::DATE || id == LogicalTypeId::TIMESTAMP ||
			   id == LogicalTypeId::TIMESTAMPTZ || id == LogicalTypeId::TIME ||
			   id == LogicalTypeId::TIMETZ;
	}
	constexpr bool IsUnconstrainedDecimal() const noexcept
	{
		return id == LogicalTypeId::DECIMAL && (flags & kFlagUnconstrainedDecimal) != 0;
	}
	constexpr bool IsNested() const noexcept
	{
		return id == LogicalTypeId::LIST || id == LogicalTypeId::STRUCT || id == LogicalTypeId::ARRAY;
	}
	constexpr bool IsSingleByteChar() const noexcept
	{
		return id == LogicalTypeId::CHAR1 ||
			   (id == LogicalTypeId::BPCHAR && (flags & kFlagBpcharSingleByte) != 0);
	}
	constexpr bool TrimsTrailingSpaces() const noexcept
	{
		return id == LogicalTypeId::BPCHAR || (flags & kFlagTrimSpaces) != 0;
	}
	constexpr PhysicalType StoragePhysicalType() const noexcept
	{
		return IsSingleByteChar() ? PhysicalType::INT8
								  : CanonicalBankType(physical_type);
	}

	constexpr TypeTraits Traits() const noexcept
	{
		return TypeTraits{capabilities, flags, collation_tag};
	}

	constexpr bool operator==(const LogicalType &other) const noexcept
	{
		return id == other.id &&
			   physical_type == other.physical_type &&
			   precision == other.precision &&
			   scale == other.scale &&
			   fixed_byte_len == other.fixed_byte_len &&
			   ext_handle == other.ext_handle;
	}

	constexpr bool operator!=(const LogicalType &other) const noexcept { return !(*this == other); }

	constexpr bool ExactEquals(const LogicalType &other) const noexcept
	{
		return (*this == other) && (Traits() == other.Traits());
	}

	bool SameLogicalKind(const LogicalType &other) const noexcept
	{
		if (id != other.id)
			return false;
		if (id == LogicalTypeId::EXTERNAL || IsNested())
			return ext_handle == other.ext_handle;
		return true;
	}

	std::string ToString() const;
	std::string ExactToString() const;
};

static_assert(sizeof(LogicalType) == 16, "LogicalType must stay compact 16-byte POD");
static_assert(std::is_trivially_copyable_v<LogicalType>,
			  "LogicalType must remain trivially copyable for DSA descriptors");

const char *LogicalTypeIdName(LogicalTypeId id) noexcept;

}  // namespace yaap::core
