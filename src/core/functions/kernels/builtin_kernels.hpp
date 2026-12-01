#pragma once

#include "functions/function_signature.hpp"
#include "functions/scalar_function.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace yaap::core::kernels {

using RegisterKernelFn = std::function<void(
	const std::string &name,
	std::vector<LogicalTypeId> arg_types,
	LogicalTypeId return_type,
	std::shared_ptr<const ScalarFunction> kernel,
	bool variadic_last)>;

void RegisterArithmeticKernels(const RegisterKernelFn &reg);
void RegisterComparisonKernels(const RegisterKernelFn &reg);
void RegisterStringKernels(const RegisterKernelFn &reg);
void RegisterDatetimeKernels(const RegisterKernelFn &reg);
void RegisterCastKernels(const RegisterKernelFn &reg);
void RegisterControlKernels(const RegisterKernelFn &reg);

}  // namespace yaap::core::kernels
