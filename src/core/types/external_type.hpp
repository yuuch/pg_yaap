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

struct StructFieldDesc {
	std::string name;
	LogicalType type{};
};

struct NestedTypeDescriptor {
	TypeHandle handle = kInvalidTypeHandle;
	LogicalTypeId kind = LogicalTypeId::INVALID;
	std::vector<StructFieldDesc> children;
};

/* Query-scoped registry for host external types and nested child type tables.
 * Never assigns persistent IDs across queries or database restarts. */
class TypeRegistry {
public:
	TypeRegistry() = default;
	TypeRegistry(TypeRegistry &&) = default;
	TypeRegistry &operator=(TypeRegistry &&) = default;
	TypeRegistry(const TypeRegistry &) = delete;
	TypeRegistry &operator=(const TypeRegistry &) = delete;
	~TypeRegistry() = default;

	LogicalType RegisterExternal(const std::string &name,
								 PhysicalType physical_type,
								 uint16_t fixed_byte_len,
								 uint8_t capabilities,
								 uint8_t flags,
								 uint32_t collation_tag,
								 uint32_t host_type_tag,
								 int32_t host_type_mod);

	LogicalType RegisterList(const LogicalType &element_type);
	LogicalType RegisterArray(const LogicalType &element_type);
	LogicalType RegisterStruct(std::vector<StructFieldDesc> fields);

	const ExternalTypeDescriptor *Find(TypeHandle handle) const noexcept;
	const NestedTypeDescriptor *FindNested(TypeHandle handle) const noexcept;
	size_t Size() const noexcept { return descriptors_.size(); }
	size_t NestedSize() const noexcept { return nested_descriptors_.size(); }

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

	TypeHandle RegisterNestedDesc(LogicalTypeId kind, std::vector<StructFieldDesc> children);

	std::vector<ExternalTypeDescriptor> descriptors_;
	std::unordered_map<DedupKey, TypeHandle, DedupKeyHash> dedup_;
	std::vector<NestedTypeDescriptor> nested_descriptors_;
};

}  // namespace yaap::core
