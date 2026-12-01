#pragma once

#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace yaap::core {

struct ExternalTypeDescriptor {
	TypeHandle handle = kInvalidTypeHandle;
	std::string name;
	PhysicalType physical_type = PhysicalType::VAR_BYTES;
	uint16_t fixed_byte_len = 0;
	uint8_t capabilities = kCapNone;
	uint8_t flags = kFlagNone;
	uint32_t collation_tag = 0;
	uint32_t host_type_tag = 0;
	int32_t host_type_mod = -1;
};

/* Query-scoped registry for host external types. Never assigns persistent IDs
 * across queries or database restarts. */
class TypeRegistry {
public:
	LogicalType RegisterExternal(const std::string &name,
								 PhysicalType physical_type,
								 uint16_t fixed_byte_len,
								 uint8_t capabilities,
								 uint8_t flags,
								 uint32_t collation_tag,
								 uint32_t host_type_tag,
								 int32_t host_type_mod);

	const ExternalTypeDescriptor *Find(TypeHandle handle) const noexcept;
	size_t Size() const noexcept { return descriptors_.size(); }

private:
	struct DedupKey {
		uint32_t host_type_tag;
		int32_t host_type_mod;
		uint32_t collation_tag;
		uint8_t capabilities;
		uint8_t flags;
		PhysicalType physical_type;
		uint16_t fixed_byte_len;

		bool operator==(const DedupKey &o) const noexcept
		{
			return host_type_tag == o.host_type_tag &&
				   host_type_mod == o.host_type_mod &&
				   collation_tag == o.collation_tag &&
				   capabilities == o.capabilities &&
				   flags == o.flags &&
				   physical_type == o.physical_type &&
				   fixed_byte_len == o.fixed_byte_len;
		}
	};

	struct DedupKeyHash {
		size_t operator()(const DedupKey &k) const noexcept;
	};

	std::vector<ExternalTypeDescriptor> descriptors_;
	std::unordered_map<DedupKey, TypeHandle, DedupKeyHash> dedup_;
};

}  // namespace yaap::core
