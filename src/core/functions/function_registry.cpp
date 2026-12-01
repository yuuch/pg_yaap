#include "functions/function_registry.hpp"
#include "functions/kernels/builtin_kernels.hpp"

#include <stdexcept>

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
FunctionRegistry::Register(const std::string &name,
						   std::vector<LogicalTypeId> arg_types,
						   LogicalTypeId return_type,
						   std::shared_ptr<const ScalarFunction> kernel,
						   bool variadic_last)
{
	NativeFunctionEntry entry;
	entry.handle = static_cast<FunctionHandle>(entries_.size() + 1);
	entry.signature.name = name;
	entry.signature.arg_types = std::move(arg_types);
	entry.signature.return_type = return_type;
	entry.signature.variadic_last = variadic_last;
	entry.properties = kernel ? kernel->Properties() : FunctionProperties{};
	entry.kernel = std::move(kernel);

	entries_.push_back(std::move(entry));
}

void
FunctionRegistry::RegisterBuiltinKernels()
{
	auto reg = [this](const std::string &name,
					  std::vector<LogicalTypeId> arg_types,
					  LogicalTypeId return_type,
					  std::shared_ptr<const ScalarFunction> kernel,
					  bool variadic_last) {
		this->Register(name, std::move(arg_types), return_type, std::move(kernel), variadic_last);
	};

	kernels::RegisterArithmeticKernels(reg);
	kernels::RegisterComparisonKernels(reg);
	kernels::RegisterStringKernels(reg);
	kernels::RegisterDatetimeKernels(reg);
	kernels::RegisterCastKernels(reg);
	kernels::RegisterControlKernels(reg);

	size_t max_kid = 0;
	for (const auto &entry : entries_)
	{
		if (entry.kernel)
		{
			const size_t kid = static_cast<size_t>(entry.kernel->KernelId());
			if (kid > max_kid)
				max_kid = kid;
		}
	}
	by_kernel_id_.assign(max_kid + 1, nullptr);
	for (const auto &entry : entries_)
	{
		if (entry.kernel)
		{
			const size_t kid = static_cast<size_t>(entry.kernel->KernelId());
			if (kid < by_kernel_id_.size() && by_kernel_id_[kid] == nullptr)
				by_kernel_id_[kid] = &entry;
		}
	}
}

const NativeFunctionEntry *
FunctionRegistry::FindBySignature(const std::string &name,
								  const std::vector<LogicalTypeId> &arg_types) const noexcept
{
	for (const auto &entry : entries_)
	{
		if (entry.signature.Matches(name, arg_types))
			return &entry;
	}
	return nullptr;
}

const NativeFunctionEntry *
FunctionRegistry::FindByKernelId(NativeKernelId kernel_id) const noexcept
{
	const size_t idx = static_cast<size_t>(kernel_id);
	if (idx >= by_kernel_id_.size())
		return nullptr;
	return by_kernel_id_[idx];
}

const ScalarFunction *
FunctionRegistry::ResolveKernel(NativeKernelId kernel_id) const noexcept
{
	const NativeFunctionEntry *entry = FindByKernelId(kernel_id);
	return entry != nullptr ? entry->kernel.get() : nullptr;
}

BoundFunction
FunctionRegistry::MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param) const
{
	const NativeFunctionEntry *entry = FindByKernelId(kernel_id);
	if (entry == nullptr || entry->kernel == nullptr)
		throw std::runtime_error("unknown NativeKernelId " +
								 std::to_string(static_cast<unsigned>(kernel_id)));

	BoundFunction bf;
	bf.handle = entry->handle;
	bf.provider = FunctionProviderKind::NATIVE;
	bf.native_kernel_id = kernel_id;
	bf.signature.name = name;
	bf.signature.arg_types = std::move(arg_types);
	bf.signature.return_type = return_type;
	bf.properties = entry->properties;
	bf.op_param = op_param;
	return bf;
}

}  // namespace yaap::core
