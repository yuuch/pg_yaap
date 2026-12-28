#pragma once

#include "vector/pipeline_chunk.hpp"
#include "eval/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/exec_operator.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct ExprEvalScratchState {
	static constexpr uint16_t kScratchSlotBase = ::yaap::core::kExprScratchSlotBase;
	static constexpr uint16_t kMaxScratchSlots = ::yaap::core::kExprMaxScratchSlots;

	bool initialized = false;
	/* Declared before local_program and bank so reverse-order destruction
	 * tears down all containers/bindings before deleting either MemoryContext. */
	yaap::postgres::ScopedMemoryContext scratch_mcxt;
	yaap::postgres::ScopedMemoryContext buf_mcxt;
	yaap::core::ExprProgram local_program;
	yaap::core::ExprScratchBank bank;

	ExprEvalScratchState() = default;
	ExprEvalScratchState(const ExprEvalScratchState &) = delete;
	ExprEvalScratchState &operator=(const ExprEvalScratchState &) = delete;
	~ExprEvalScratchState();

	void Init(MemoryContext parent_mcxt, const yaap::core::ExprProgram &program);
	void ResetScratchEphemeralState() noexcept;
	void Destroy() noexcept;
};

int SqlStateForCoreError(yaap::core::CoreErrorCode code) noexcept;

void EvalExprProgramExecute(ExecCtx &ctx, PipelineChunk &chunk, ExprEvalScratchState &scratch);

uint16_t EvalExprProgramSelect(ExecCtx &ctx,
							   PipelineChunk &chunk,
							   ExprEvalScratchState &scratch,
							   uint16_t *out_rows);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
