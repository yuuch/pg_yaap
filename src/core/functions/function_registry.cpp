#include "functions/function_registry.hpp"
#include "functions/kernels/builtin_kernels.hpp"

#include <stdexcept>
#include <utility>

namespace yaap::core {

const FunctionRegistry &
FunctionRegistry::Instance()
{
	static const FunctionRegistry instance;
	return instance;
}

FunctionRegistry::FunctionRegistry()
{
	RegisterBuiltinKernels();
}

void
FunctionRegistry::RegisterKernel(NativeKernelId kernel_id,
								 const char *canonical_name,
								 KernelFn fn,
								 FunctionProperties props,
								 SelectFn select_fn)
{
	if (fn == nullptr || canonical_name == nullptr || canonical_name[0] == '\0')
		throw std::invalid_argument("FunctionRegistry::RegisterKernel received null fn or canonical_name");
	const size_t idx = static_cast<size_t>(kernel_id);
	if (kernel_id == NativeKernelId::kNone || idx >= kernels_.size())
		throw std::out_of_range("FunctionRegistry::RegisterKernel invalid NativeKernelId");
	if (kernels_[idx].fn != nullptr)
		throw std::logic_error("FunctionRegistry::RegisterKernel duplicate NativeKernelId " +
							   std::to_string(static_cast<unsigned>(kernel_id)));
	const uint64_t h = Fnv1a64(canonical_name);
	if (h == 0)
		throw std::logic_error("FunctionRegistry::RegisterKernel zero FNV1a hash for " +
							   std::string(canonical_name));
	auto [it, inserted] = hash_to_kernel_.emplace(h, kernel_id);
	if (!inserted)
		throw std::logic_error("FunctionRegistry::RegisterKernel hash collision for " +
							   std::string(canonical_name));
	kernels_[idx] = NativeKernelMeta{canonical_name, h, fn, props, select_fn};
}

void
FunctionRegistry::RegisterOverload(const char *name,
								   std::vector<LogicalTypeId> arg_types,
								   LogicalTypeId return_type,
								   NativeKernelId kernel_id,
								   KernelBindData default_bind)
{
	if (name == nullptr || name[0] == '\0')
		throw std::invalid_argument("FunctionRegistry::RegisterOverload received empty name");
	overloads_.push_back(FunctionOverloadEntry{
		std::string(name),
		std::move(arg_types),
		return_type,
		kernel_id,
		default_bind,
	});
}

void
FunctionRegistry::RegisterBuiltinKernels()
{
	kernels::RegisterArithmeticKernels(*this);
	kernels::RegisterComparisonKernels(*this);
	kernels::RegisterStringKernels(*this);
	kernels::RegisterDatetimeKernels(*this);
	kernels::RegisterCastKernels(*this);
	kernels::RegisterControlKernels(*this);
}

const NativeKernelMeta *
FunctionRegistry::ResolveKernel(NativeKernelId kernel_id) const noexcept
{
	const size_t idx = static_cast<size_t>(kernel_id);
	if (idx >= kernels_.size() || kernels_[idx].fn == nullptr)
		return nullptr;
	return &kernels_[idx];
}

const NativeKernelMeta *
FunctionRegistry::ResolveByHash(uint64_t kernel_hash, std::string_view canonical_name) const noexcept
{
	if (kernel_hash == 0 || canonical_name.empty())
		return nullptr;
	auto it = hash_to_kernel_.find(kernel_hash);
	if (it == hash_to_kernel_.end())
		return nullptr;
	const NativeKernelMeta *meta = ResolveKernel(it->second);
	if (meta == nullptr || meta->canonical_name == nullptr)
		return nullptr;
	if (std::string_view(meta->canonical_name) != canonical_name)
		return nullptr;
	return meta;
}

BoundFunction
FunctionRegistry::MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalType> arg_types,
										  LogicalType return_type,
										  KernelBindData bind_data) const
{
	const NativeKernelMeta *meta = ResolveKernel(kernel_id);
	if (meta == nullptr)
		throw std::runtime_error("unknown NativeKernelId " +
								 std::to_string(static_cast<unsigned>(kernel_id)));

	BoundFunction bf;
	bf.provider = FunctionProviderKind::NATIVE;
	bf.native_kernel_id = kernel_id;
	bf.canonical_name = meta->canonical_name != nullptr ? meta->canonical_name : "";
	bf.kernel_hash = meta->kernel_hash;
	bf.signature.name = name;
	bf.signature.arg_types = std::move(arg_types);
	bf.signature.return_type = return_type;
	bf.properties = meta->props;
	bf.bind_data = bind_data;
	return bf;
}

BoundFunction
FunctionRegistry::ResolveOverload(const std::string &name,
								  const std::vector<LogicalType> &arg_types,
								  LogicalType return_type,
								  KernelBindData bind_data,
								  bool *found) const
{
	if (found != nullptr)
		*found = false;
	for (const FunctionOverloadEntry &entry : overloads_)
	{
		if (entry.name != name || entry.arg_types.size() != arg_types.size())
			continue;
		if (entry.return_type != LogicalTypeId::INVALID && return_type.IsValid() &&
			entry.return_type != return_type.id)
			continue;
		bool match = true;
		for (size_t i = 0; i < arg_types.size(); ++i)
		{
			if (entry.arg_types[i] != LogicalTypeId::INVALID &&
				entry.arg_types[i] != arg_types[i].id)
			{
				match = false;
				break;
			}
		}
		if (!match)
			continue;
		if (found != nullptr)
			*found = true;
		const KernelBindData resolved_bind =
			(bind_data.kind != BindDataKind::NONE) ? bind_data : entry.default_bind;
		return MakeNativeBoundFunction(entry.kernel_id, name, arg_types, return_type, resolved_bind);
	}
	return BoundFunction{};
}

}  // namespace yaap::core
