#pragma once

#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"

#include <cstdint>

namespace yaap::adapter::postgres {

struct TypeBindResult {
	yaap::core::LogicalType logical_type = yaap::core::LogicalType::Invalid();
	PgColumnCodecSpec codec{};
	uint32_t canonical_oid = 0;
	int32_t canonical_typmod = -1;
};

class TypeBinder {
public:
	static TypeBindResult BindType(uint32_t type_oid,
								   int32_t typmod,
								   uint32_t collation_oid,
								   yaap::core::TypeRegistry &reg);

	static bool TryBindType(uint32_t type_oid,
							int32_t typmod,
							uint32_t collation_oid,
							yaap::core::TypeRegistry &reg,
							TypeBindResult &out);

	static bool ExtractNumericPrecScale(int32_t typmod, uint8_t &prec, int8_t &scale) noexcept;
};

}  // namespace yaap::adapter::postgres
