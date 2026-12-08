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

using SelectFn = uint16_t (*)(EvalCtx &,
							  EvalBatch &,
							  const SerializedExprStep &,
							  const ExprProgram &,
							  uint16_t *);

struct NativeKernelMeta {
	const char *canonical_name = nullptr;
	uint64_t kernel_hash = 0;
	KernelFn fn = nullptr;
	FunctionProperties props{};
	SelectFn select_fn = nullptr;
};

class HostScalarFunction : public CoreHostObject {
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
