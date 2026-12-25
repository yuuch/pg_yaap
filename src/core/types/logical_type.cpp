#include "types/logical_type.hpp"

namespace yaap::core {

const char *
LogicalTypeIdName(LogicalTypeId id) noexcept
{
	switch (id)
	{
		case LogicalTypeId::INVALID:      return "INVALID";
		case LogicalTypeId::UNTYPED_NULL: return "NULL";
		case LogicalTypeId::BOOLEAN:      return "BOOLEAN";
		case LogicalTypeId::TINYINT:      return "TINYINT";
		case LogicalTypeId::SMALLINT:     return "SMALLINT";
		case LogicalTypeId::INTEGER:      return "INTEGER";
		case LogicalTypeId::BIGINT:       return "BIGINT";
		case LogicalTypeId::HUGEINT:      return "HUGEINT";
		case LogicalTypeId::UINTEGER:     return "UINTEGER";
		case LogicalTypeId::REAL:         return "REAL";
		case LogicalTypeId::DOUBLE:       return "DOUBLE";
		case LogicalTypeId::DECIMAL:      return "DECIMAL";
		case LogicalTypeId::DATE:         return "DATE";
		case LogicalTypeId::TIME:         return "TIME";
		case LogicalTypeId::TIMESTAMP:    return "TIMESTAMP";
		case LogicalTypeId::TIMESTAMPTZ:  return "TIMESTAMPTZ";
		case LogicalTypeId::INTERVAL:     return "INTERVAL";
		case LogicalTypeId::VARCHAR:      return "VARCHAR";
		case LogicalTypeId::BPCHAR:       return "BPCHAR";
		case LogicalTypeId::UUID:         return "UUID";
		case LogicalTypeId::VARBINARY:    return "VARBINARY";
		case LogicalTypeId::EXTERNAL:     return "EXTERNAL";
		case LogicalTypeId::TIMETZ:       return "TIMETZ";
		case LogicalTypeId::LIST:         return "LIST";
		case LogicalTypeId::STRUCT:       return "STRUCT";
		case LogicalTypeId::ARRAY:        return "ARRAY";
		case LogicalTypeId::CHAR1:        return "CHAR1";
		case LogicalTypeId::VARNUMERIC:   return "VARNUMERIC";
	}
	return "UNKNOWN";
}

std::string
LogicalType::ToString() const
{
	std::string s = LogicalTypeIdName(id);
	if (id == LogicalTypeId::DECIMAL)
	{
		s += "(" + std::to_string(precision) + "," + std::to_string(scale) + ")";
	}
	else if (id == LogicalTypeId::BPCHAR && fixed_byte_len > 0)
	{
		s += "(" + std::to_string(fixed_byte_len) + ")";
	}
	else if (id == LogicalTypeId::EXTERNAL || IsNested())
	{
		s += "#" + std::to_string(ext_handle) + "(" + PhysicalTypeName(physical_type);
		if (fixed_byte_len > 0)
			s += ":" + std::to_string(fixed_byte_len);
		s += ")";
	}
	return s;
}

std::string
LogicalType::ExactToString() const
{
	std::string s = ToString();
	s += "[p=" + std::to_string(static_cast<unsigned>(physical_type)) +
		 ",f=" + std::to_string(static_cast<unsigned>(flags)) +
		 ",cap=" + std::to_string(static_cast<unsigned>(capabilities)) +
		 ",coll=" + std::to_string(collation_tag) + "]";
	return s;
}

}  // namespace yaap::core
