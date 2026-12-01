#pragma once

#include "functions/bound_function.hpp"
#include "functions/scalar_function.hpp"

#include <memory>
#include <string>
#include <vector>

namespace yaap::core {

struct NativeFunctionEntry {
	FunctionHandle handle = kInvalidFunctionHandle;
	FunctionSignature signature;
	FunctionProperties properties;
	std::shared_ptr<const ScalarFunction> kernel;
};

class FunctionRegistry {
public:
	static const FunctionRegistry &Instance();

	const NativeFunctionEntry *FindBySignature(const std::string &name,
											   const std::vector<LogicalTypeId> &arg_types) const noexcept;
	const NativeFunctionEntry *FindByKernelId(NativeKernelId kernel_id) const noexcept;
	const ScalarFunction *ResolveKernel(NativeKernelId kernel_id) const noexcept;

	BoundFunction MakeNativeBoundFunction(NativeKernelId kernel_id,
										  const std::string &name,
										  std::vector<LogicalTypeId> arg_types,
										  LogicalTypeId return_type,
										  uint64_t op_param = 0) const;

private:
	FunctionRegistry();
	void Register(const std::string &name,
				  std::vector<LogicalTypeId> arg_types,
				  LogicalTypeId return_type,
				  std::shared_ptr<const ScalarFunction> kernel,
				  bool variadic_last = false);
	void RegisterBuiltinKernels();

	std::vector<NativeFunctionEntry> entries_;
	std::vector<const NativeFunctionEntry *> by_kernel_id_;
};

}  // namespace yaap::core
