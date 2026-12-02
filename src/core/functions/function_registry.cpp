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
FunctionRegistry::RegisterKernel(std::unique_ptr<const ScalarFunction> kernel)
{
	if (!kernel)
		throw std::invalid_argument("FunctionRegistry::RegisterKernel received null kernel");
	const NativeKernelId kid = kernel->KernelId();
	const size_t idx = static_cast<size_t>(kid);
	if (kid == NativeKernelId::kNone || idx >= kernels_.size())
		throw std::out_of_range("FunctionRegistry::RegisterKernel invalid NativeKernelId");
	if (kernels_[idx] != nullptr)
		throw std::logic_error("FunctionRegistry::RegisterKernel duplicate NativeKernelId " +
							   std::to_string(static_cast<unsigned>(kid)));
	kernels_[idx] = std::move(kernel);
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

const ScalarFunction *
FunctionRegistry::ResolveKernel(NativeKernelId kernel_id) const noexcept
{
	const size_t idx = static_cast<size_t>(kernel_id);
	if (idx >= kernels_.size())
		return nullptr;
	return kernels_[idx].get();
}

BoundFunction
FunctionRegistry::MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param) const
{
	const ScalarFunction *fn = ResolveKernel(kernel_id);
	if (fn == nullptr)
		throw std::runtime_error("unknown NativeKernelId " +
								 std::to_string(static_cast<unsigned>(kernel_id)));

	BoundFunction bf;
	bf.provider = FunctionProviderKind::NATIVE;
	bf.native_kernel_id = kernel_id;
	bf.signature.name = name;
	bf.signature.arg_types = std::move(arg_types);
	bf.signature.return_type = return_type;
	bf.properties = fn->Properties();
	bf.op_param = op_param;
	return bf;
}

}  // namespace yaap::core
