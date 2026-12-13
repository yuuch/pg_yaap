#pragma once

#include "vector/pg_data_chunk.hpp"
#include "expression/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "jit/expr_jit_lowering.hpp"
#include "runtime/exec_operator.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct ExprEvalScratchState {
	static constexpr uint16_t kScratchSlotBase = ::yaap::core::kExprScratchSlotBase;
	static constexpr uint16_t kMaxScratchSlots = ::yaap::core::kExprMaxScratchSlots;

	bool initialized = false;
	MemoryContext scratch_mcxt = nullptr;
	MemoryContext buf_mcxt = nullptr;
	yaap::core::ExprProgram local_program;
	yaap::core::ExprScratchBank bank;

	/* Phase 1 + Phase 4: Adaptive PIC Expression JIT state */
	uint64_t jit_epoch = 0;
	bool jit_analyzed = false;
	bool jit_compile_failed = false;
	uint32_t jit_observed_chunks = 0;
	yaap::core::jit::LoweredExprJitPlan jit_plan;
	YaapCompiledBatchKernelFn jit_dense_fn = nullptr;
	YaapCompiledBatchKernelFn jit_general_fn = nullptr;

	/* Phase 1: Fused Filter -> Projection micro-kernel cache */
	uint64_t jit_fused_epoch = 0;
	bool jit_fused_analyzed = false;
	bool jit_fused_failed = false;
	uint32_t jit_fused_observed_chunks = 0;
	yaap::core::jit::LoweredExprJitPlan jit_fused_plan;
	YaapCompiledBatchKernelFn jit_fused_dense_fn = nullptr;
	YaapCompiledBatchKernelFn jit_fused_general_fn = nullptr;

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

/* Returns >= 0 (matched row count) if fused Filter+Projection JIT ran; returns -1 to fall back. */
int32_t TryEvalFusedFilterProjectionJit(ExecCtx &ctx,
										PipelineChunk &chunk,
										ExprEvalScratchState &filter_scratch,
										const yaap::core::ExprProgram &proj_program,
										uint16_t *out_rows);

uint16_t EvalExprProgramSelect(ExecCtx &ctx,
							   PipelineChunk &chunk,
							   ExprEvalScratchState &scratch,
							   uint16_t *out_rows);

}  /* namespace pipeline */
}  /* namespace pg_yaap */
