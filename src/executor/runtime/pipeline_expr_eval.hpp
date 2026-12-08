#pragma once

#include "vector/pg_data_chunk.hpp"
#include "expression/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "runtime/physical_operator.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct ExprEvalScratchState {
	static constexpr uint16_t kScratchSlotBase = ::yaap::core::kExprScratchSlotBase;
	static constexpr uint16_t kScratchSlotCount = ::yaap::core::kExprScratchSlotCount;
	static_assert(kScratchSlotBase == kDataChunkMaxSlots,
				  "ExprExecutor scratch base must match chunk slot count");

	bool initialized = false;
	MemoryContext scratch_mcxt = nullptr;
	MemoryContext buf_mcxt = nullptr;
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
