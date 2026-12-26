#pragma once

#include "optimizer/access_path_provider.hpp"

#include <cstdint>

namespace yaap::postgres {

inline constexpr uint64_t kPgIndexKeyBindingMagic = UINT64_C(0x50474944584B4559); /* PGIDXKEY */

struct PgIndexKeyBinding {
	uint64_t magic = kPgIndexKeyBindingMagic;
	int16_t  strategy_num = 0;
	uint32_t subtype_oid = 0;
	uint32_t collation_oid = 0;
	uint32_t op_func_oid = 0;
	uint32_t rhs_type_oid = 0;
	int32_t  rhs_typmod = -1;
	int16_t  rhs_typlen = 0;
	bool     rhs_typbyval = false;
	char     rhs_typalign = 'i';
	uint32_t array_type_oid = 0;
};

inline const PgIndexKeyBinding *
ExtractPgIndexKeyBinding(const void *raw_handle) noexcept
{
	if (raw_handle == nullptr)
		return nullptr;
	const auto *binding = static_cast<const PgIndexKeyBinding *>(raw_handle);
	return (binding->magic == kPgIndexKeyBindingMagic) ? binding : nullptr;
}

inline const PgIndexKeyBinding *
ExtractPgIndexKeyBinding(const yaap::IndexScanKeyBound &bound) noexcept
{
	return ExtractPgIndexKeyBinding(bound.host_key_binding.get());
}

class PgAccessPathProvider final : public yaap::AccessPathProvider {
public:
	static const PgAccessPathProvider &Instance() noexcept;

	bool SelectTableAccessPath(
		const yaap::TableAccessPathRequest &request,
		yaap::TableAccessPath &out_path) const override;
};

}  // namespace yaap::postgres
