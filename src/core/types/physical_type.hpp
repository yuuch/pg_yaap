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
};

enum class BatchVectorBank : uint8_t {
	INT32 = 0,
	INT64 = 1,
	DOUBLE = 2,
	STRING = 3,
};

inline constexpr bool
PhysicalTypeIsFixedWidth(PhysicalType p) noexcept
{
	return p != PhysicalType::STRING && p != PhysicalType::VAR_BYTES;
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

inline constexpr BatchVectorBank
PhysicalTypeToBatchBank(PhysicalType p) noexcept
{
	switch (p)
	{
		case PhysicalType::BOOL:
		case PhysicalType::INT8:
		case PhysicalType::INT16:
		case PhysicalType::INT32:
			return BatchVectorBank::INT32;
		case PhysicalType::UINT32:
		case PhysicalType::INT64:
		case PhysicalType::INT128:
			return BatchVectorBank::INT64;
		case PhysicalType::FLOAT32:
		case PhysicalType::FLOAT64:
			return BatchVectorBank::DOUBLE;
		case PhysicalType::STRING:
		case PhysicalType::FIXED_BYTES:
		case PhysicalType::VAR_BYTES:
			return BatchVectorBank::STRING;
	}
	return BatchVectorBank::INT64;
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
	}
	return "UNKNOWN";
}

}  // namespace yaap::core
