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
FunctionRegistry::RegisterKernel(NativeKernelId kernel_id, KernelFn fn, FunctionProperties props)
{
	if (fn == nullptr)
		throw std::invalid_argument("FunctionRegistry::RegisterKernel received null kernel function");
	const size_t idx = static_cast<size_t>(kernel_id);
	if (kernel_id == NativeKernelId::kNone || idx >= kernels_.size())
		throw std::out_of_range("FunctionRegistry::RegisterKernel invalid NativeKernelId");
	if (kernels_[idx].fn != nullptr)
		throw std::logic_error("FunctionRegistry::RegisterKernel duplicate NativeKernelId " +
							   std::to_string(static_cast<unsigned>(kernel_id)));
	kernels_[idx] = NativeKernelMeta{fn, props};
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

BoundFunction
FunctionRegistry::MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param) const
{
	const NativeKernelMeta *meta = ResolveKernel(kernel_id);
	if (meta == nullptr)
		throw std::runtime_error("unknown NativeKernelId " +
								 std::to_string(static_cast<unsigned>(kernel_id)));

	BoundFunction bf;
	bf.provider = FunctionProviderKind::NATIVE;
	bf.native_kernel_id = kernel_id;
	bf.signature.name = name;
	bf.signature.arg_types = std::move(arg_types);
	bf.signature.return_type = return_type;
	bf.properties = meta->props;
	bf.op_param = op_param;
	return bf;
}

}  // namespace yaap::core
