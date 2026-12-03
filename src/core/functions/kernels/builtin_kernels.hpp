#pragma once

#include "functions/function_registry.hpp"

namespace yaap::core::kernels {

void RegisterArithmeticKernels(FunctionRegistry &reg);
void RegisterComparisonKernels(FunctionRegistry &reg);
void RegisterStringKernels(FunctionRegistry &reg);
void RegisterDatetimeKernels(FunctionRegistry &reg);
void RegisterCastKernels(FunctionRegistry &reg);
void RegisterControlKernels(FunctionRegistry &reg);

}  // namespace yaap::core::kernels
