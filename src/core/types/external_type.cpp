#include "types/external_type.hpp"

#include <stdexcept>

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

	if (descriptors_.size() >= (kFirstNestedTypeHandle - kFirstExternalTypeHandle))
		throw std::overflow_error("TypeRegistry::RegisterExternal handle space exhausted");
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
	if (handle < kFirstExternalTypeHandle || handle >= kFirstNestedTypeHandle)
		return nullptr;
	const size_t idx = static_cast<size_t>(handle - kFirstExternalTypeHandle);
	if (idx >= descriptors_.size())
		return nullptr;
	return &descriptors_[idx];
}

TypeHandle
TypeRegistry::RegisterNestedDesc(LogicalTypeId kind, std::vector<StructFieldDesc> children)
{
	for (const auto &existing : nested_descriptors_)
	{
		if (existing.kind != kind || existing.children.size() != children.size())
			continue;
		bool match = true;
		for (size_t i = 0; i < children.size(); ++i)
		{
			if (existing.children[i].name != children[i].name ||
				!existing.children[i].type.ExactEquals(children[i].type))
			{
				match = false;
				break;
			}
		}
		if (match)
			return existing.handle;
	}
	const TypeHandle handle = kFirstNestedTypeHandle + static_cast<TypeHandle>(nested_descriptors_.size());
	NestedTypeDescriptor desc;
	desc.handle = handle;
	desc.kind = kind;
	desc.children = std::move(children);
	nested_descriptors_.push_back(std::move(desc));
	return handle;
}

LogicalType
TypeRegistry::RegisterList(const LogicalType &element_type)
{
	const TypeHandle h = RegisterNestedDesc(LogicalTypeId::LIST, {{"element", element_type}});
	return LogicalType::List(h);
}

LogicalType
TypeRegistry::RegisterArray(const LogicalType &element_type)
{
	const TypeHandle h = RegisterNestedDesc(LogicalTypeId::ARRAY, {{"element", element_type}});
	return LogicalType::Array(h);
}

LogicalType
TypeRegistry::RegisterStruct(std::vector<StructFieldDesc> fields)
{
	const TypeHandle h = RegisterNestedDesc(LogicalTypeId::STRUCT, std::move(fields));
	return LogicalType::Struct(h);
}

const NestedTypeDescriptor *
TypeRegistry::FindNested(TypeHandle handle) const noexcept
{
	if (handle < kFirstNestedTypeHandle)
		return nullptr;
	const size_t idx = static_cast<size_t>(handle - kFirstNestedTypeHandle);
	if (idx >= nested_descriptors_.size())
		return nullptr;
	return &nested_descriptors_[idx];
}

}  // namespace yaap::core
