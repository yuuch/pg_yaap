#include "types/external_type.hpp"

namespace yaap::core {

size_t
TypeRegistry::DedupKeyHash::operator()(const DedupKey &k) const noexcept
{
	size_t h = static_cast<size_t>(k.host_type_tag) * 2654435761u;
	h ^= static_cast<size_t>(static_cast<uint32_t>(k.host_type_mod)) + 0x9e3779b9u + (h << 6) + (h >> 2);
	h ^= static_cast<size_t>(k.collation_tag) + 0x9e3779b9u + (h << 6) + (h >> 2);
	h ^= (static_cast<size_t>(k.capabilities) << 16) |
		 (static_cast<size_t>(k.flags) << 8) |
		 static_cast<size_t>(k.physical_type);
	h ^= static_cast<size_t>(k.fixed_byte_len) << 24;
	return h;
}

LogicalType
TypeRegistry::RegisterExternal(const std::string &name,
							   PhysicalType physical_type,
							   uint16_t fixed_byte_len,
							   uint8_t capabilities,
							   uint8_t flags,
							   uint32_t collation_tag,
							   uint32_t host_type_tag,
							   int32_t host_type_mod)
{
	const DedupKey key{
		host_type_tag,
		host_type_mod,
		collation_tag,
		capabilities,
		flags,
		physical_type,
		fixed_byte_len,
	};
	auto it = dedup_.find(key);
	if (it != dedup_.end())
	{
		return LogicalType::External(
			it->second, physical_type, fixed_byte_len, capabilities, collation_tag, flags);
	}

	const TypeHandle handle = kFirstExternalTypeHandle + static_cast<TypeHandle>(descriptors_.size());
	ExternalTypeDescriptor desc;
	desc.handle = handle;
	desc.name = name;
	desc.physical_type = physical_type;
	desc.fixed_byte_len = fixed_byte_len;
	desc.capabilities = capabilities;
	desc.flags = flags;
	desc.collation_tag = collation_tag;
	desc.host_type_tag = host_type_tag;
	desc.host_type_mod = host_type_mod;
	descriptors_.push_back(std::move(desc));
	dedup_.emplace(key, handle);

	return LogicalType::External(
		handle, physical_type, fixed_byte_len, capabilities, collation_tag, flags);
}

const ExternalTypeDescriptor *
TypeRegistry::Find(TypeHandle handle) const noexcept
{
	if (handle < kFirstExternalTypeHandle)
		return nullptr;
	const size_t idx = static_cast<size_t>(handle - kFirstExternalTypeHandle);
	if (idx >= descriptors_.size())
		return nullptr;
	return &descriptors_[idx];
}

}  // namespace yaap::core
