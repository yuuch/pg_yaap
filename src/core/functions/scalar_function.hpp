#pragma once

#include "expression/eval_batch.hpp"
#include "functions/function_signature.hpp"

#include <cstdint>

namespace yaap::core {

struct SerializedExprStep;
struct ExprProgram;

using KernelFn = void (*)(EvalCtx &,
						  EvalBatch &,
						  const SerializedExprStep &,
						  const ExprProgram &);

struct NativeKernelMeta {
	KernelFn fn = nullptr;
	FunctionProperties props{};
};

class HostScalarFunction {
public:
	explicit HostScalarFunction(FunctionProperties props) : props_(props) {}
	virtual ~HostScalarFunction() = default;

	virtual void Execute(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program) const = 0;

	const FunctionProperties &Properties() const noexcept { return props_; }

protected:
	FunctionProperties props_;
};

}  // namespace yaap::core
