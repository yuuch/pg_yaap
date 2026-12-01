#pragma once

#include "expression/eval_batch.hpp"
#include "functions/function_signature.hpp"

#include <cstdint>

namespace yaap::core {

struct SerializedExprStep;
struct ExprProgram;

class ScalarFunction {
public:
	virtual ~ScalarFunction() = default;

	virtual void Execute(EvalCtx &ctx,
						 EvalBatch &batch,
						 const SerializedExprStep &step,
						 const ExprProgram &program) const = 0;

	virtual const FunctionProperties &Properties() const noexcept = 0;
	virtual NativeKernelId KernelId() const noexcept { return NativeKernelId::kNone; }
};

class NativeScalarFunction : public ScalarFunction {
public:
	NativeScalarFunction(NativeKernelId kernel_id, FunctionProperties props)
		: kernel_id_(kernel_id), props_(props) {}

	const FunctionProperties &Properties() const noexcept override { return props_; }
	NativeKernelId KernelId() const noexcept override { return kernel_id_; }

protected:
	NativeKernelId kernel_id_;
	FunctionProperties props_;
};

class HostScalarFunction : public ScalarFunction {
public:
	explicit HostScalarFunction(FunctionProperties props) : props_(props) {}

	const FunctionProperties &Properties() const noexcept override { return props_; }
	NativeKernelId KernelId() const noexcept override { return NativeKernelId::kNone; }

protected:
	FunctionProperties props_;
};

}  // namespace yaap::core
