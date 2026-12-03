#pragma once

#include <cstdint>

namespace yaap::core {

enum class PhysicalType : uint8_t {
	BOOL = 0,
	INT8 = 1,
	INT16 = 2,
	INT32 = 3,
	INT64 = 4,
	INT128 = 5,
	UINT32 = 6,
	FLOAT32 = 7,
	FLOAT64 = 8,
	STRING = 9,
	FIXED_BYTES = 10,
	VAR_BYTES = 11,
	INVALID = 255,
};

inline constexpr bool
PhysicalTypeIsFixedWidth(PhysicalType p) noexcept
{
	return p != PhysicalType::STRING &&
		   p != PhysicalType::VAR_BYTES &&
		   p != PhysicalType::INVALID;
}

inline constexpr uint16_t
PhysicalTypeByteWidth(PhysicalType p) noexcept
{
	switch (p)
	{
		case PhysicalType::BOOL:
		case PhysicalType::INT8:
			return 1;
		case PhysicalType::INT16:
			return 2;
		case PhysicalType::INT32:
		case PhysicalType::UINT32:
		case PhysicalType::FLOAT32:
			return 4;
		case PhysicalType::INT64:
		case PhysicalType::FLOAT64:
			return 8;
		case PhysicalType::INT128:
			return 16;
		case PhysicalType::STRING:
		case PhysicalType::FIXED_BYTES:
		case PhysicalType::VAR_BYTES:
		case PhysicalType::INVALID:
			return 0;
	}
	return 0;
}

inline constexpr bool
PhysicalTypeUsesStringBank(PhysicalType p) noexcept
{
	return p == PhysicalType::STRING ||
		   p == PhysicalType::FIXED_BYTES ||
		   p == PhysicalType::VAR_BYTES;
}

/* Map any PhysicalType onto one of the 9 canonical vectorized column banks:
 * INT8 (uint8_t for BOOL, INT8, single-byte BPCHAR), INT16, INT32, UINT32,
 * INT64, INT128, FLOAT32, FLOAT64, STRING. */
inline constexpr PhysicalType
CanonicalBankType(PhysicalType p) noexcept
{
	switch (p)
	{
		case PhysicalType::BOOL:
		case PhysicalType::INT8:
			return PhysicalType::INT8;
		case PhysicalType::INT16:
			return PhysicalType::INT16;
		case PhysicalType::INT32:
			return PhysicalType::INT32;
		case PhysicalType::UINT32:
			return PhysicalType::UINT32;
		case PhysicalType::INT64:
			return PhysicalType::INT64;
		case PhysicalType::INT128:
			return PhysicalType::INT128;
		case PhysicalType::FLOAT32:
			return PhysicalType::FLOAT32;
		case PhysicalType::FLOAT64:
			return PhysicalType::FLOAT64;
		case PhysicalType::STRING:
		case PhysicalType::FIXED_BYTES:
		case PhysicalType::VAR_BYTES:
			return PhysicalType::STRING;
		case PhysicalType::INVALID:
			return PhysicalType::INVALID;
	}
	return PhysicalType::INVALID;
}

inline const char *
PhysicalTypeName(PhysicalType p) noexcept
{
	switch (p)
	{
		case PhysicalType::BOOL:        return "BOOL";
		case PhysicalType::INT8:        return "INT8";
		case PhysicalType::INT16:       return "INT16";
		case PhysicalType::INT32:       return "INT32";
		case PhysicalType::INT64:       return "INT64";
		case PhysicalType::INT128:      return "INT128";
		case PhysicalType::UINT32:      return "UINT32";
		case PhysicalType::FLOAT32:     return "FLOAT32";
		case PhysicalType::FLOAT64:     return "FLOAT64";
		case PhysicalType::STRING:      return "STRING";
		case PhysicalType::FIXED_BYTES: return "FIXED_BYTES";
		case PhysicalType::VAR_BYTES:   return "VAR_BYTES";
		case PhysicalType::INVALID:     return "INVALID";
	}
	return "UNKNOWN";
}

}  // namespace yaap::core
