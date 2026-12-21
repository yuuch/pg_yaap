#pragma once

#include "functions/expr_program.hpp"

namespace yaap::core {

class ExprExecutor {
public:
	static void Execute(EvalCtx &ctx, EvalBatch &batch, const ExprProgram &program);
	static void ExecuteExpr(EvalCtx &ctx,
							EvalBatch &batch,
							const ExprProgram &program,
							size_t expr_idx);
	static void ExecuteRange(EvalCtx &ctx,
							 EvalBatch &batch,
							 const ExprProgram &program,
							 uint16_t first_step,
							 uint16_t n_steps);
	static uint16_t Select(EvalCtx &ctx,
						   EvalBatch &batch,
						   const ExprProgram &program,
						   uint16_t *out_sel);
};

}  // namespace yaap::core
