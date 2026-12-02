#pragma once

#include "functions/bound_function.hpp"
#include "functions/scalar_function.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace yaap::core {

class FunctionRegistry {
public:
	static const FunctionRegistry &Instance();

	const ScalarFunction *ResolveKernel(NativeKernelId kernel_id) const noexcept;

	BoundFunction MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param = 0) const;

	void RegisterKernel(std::unique_ptr<const ScalarFunction> kernel);

private:
	FunctionRegistry();
	void RegisterBuiltinKernels();

	std::array<std::unique_ptr<const ScalarFunction>,
			   static_cast<size_t>(NativeKernelId::kCount)> kernels_{};
};

}  // namespace yaap::core
