#pragma once

#include "functions/bound_function.hpp"
#include "functions/scalar_function.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace yaap::core {

class FunctionRegistry {
public:
	static const FunctionRegistry &Instance();

	const NativeKernelMeta *ResolveKernel(NativeKernelId kernel_id) const noexcept;

	BoundFunction MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param = 0) const;

	void RegisterKernel(NativeKernelId kernel_id, KernelFn fn, FunctionProperties props);

private:
	FunctionRegistry();
	void RegisterBuiltinKernels();

	std::array<NativeKernelMeta, static_cast<size_t>(NativeKernelId::kCount)> kernels_{};
};

}  // namespace yaap::core
