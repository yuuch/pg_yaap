#pragma once

#include "types/logical_type.hpp"

#include <cstdint>

namespace yaap {

enum class WindowFunctionKind : uint8_t {
	UNKNOWN = 0,
	ROW_NUMBER,
	RANK,
	DENSE_RANK,
	SUM,
	COUNT_STAR,
	COUNT,
	AVG,
	MIN,
	MAX,
	LAG,
	LEAD,
	FIRST_VALUE,
	LAST_VALUE,
	NTH_VALUE,
	NTILE,
	PERCENT_RANK,
	CUME_DIST,
};

inline constexpr bool
IsWindowSumAvgSupportedArgType(const core::LogicalType &lt) noexcept
{
	switch (lt.id)
	{
		case core::LogicalTypeId::SMALLINT:
		case core::LogicalTypeId::INTEGER:
		case core::LogicalTypeId::BIGINT:
		case core::LogicalTypeId::HUGEINT:
		case core::LogicalTypeId::UINTEGER:
		case core::LogicalTypeId::REAL:
		case core::LogicalTypeId::DOUBLE:
		case core::LogicalTypeId::DECIMAL:
		case core::LogicalTypeId::VARNUMERIC:
			return true;
		default:
			return false;
	}
}

}  // namespace yaap
