#pragma once

#include "core/data_chunk.hpp"
#include "expression/eval_batch.hpp"
#include "expression/expr_executor.hpp"
#include "parallel/pipeline/physical_operator.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct ExprEvalScratchState {
	static constexpr uint16_t kScratchSlotBase = kDataChunkMaxSlots;
	static constexpr uint16_t kScratchSlotCount = 64;
	static_assert(kScratchSlotBase == 192, "ExprExecutor scratch constant rule assumes base 192");

	bool initialized = false;
	MemoryContext scratch_mcxt = nullptr;
	MemoryContext buf_mcxt = nullptr;
	yaap::core::ExprProgram local_program;

	uint8_t *scratch_u8[kScratchSlotCount]{};
	int16_t *scratch_i16[kScratchSlotCount]{};
	int32_t *scratch_i32[kScratchSlotCount]{};
	uint32_t *scratch_u32[kScratchSlotCount]{};
	int64_t *scratch_i64[kScratchSlotCount]{};
	yaap::core::NumericWideInt *scratch_i128[kScratchSlotCount]{};
	float *scratch_f32[kScratchSlotCount]{};
	double *scratch_f64[kScratchSlotCount]{};
	yaap::core::EvalStringRef *scratch_str[kScratchSlotCount]{};
	yaap::core::EvalValidityMask *scratch_validity[kScratchSlotCount]{};

	uint64_t scratch_const_mask = 0;
	uint64_t scratch_validity_dirty_mask = 0;
	/* Scratch DECIMAL vectors that may hold a special NUMERIC value (bit set):
	 * all of them until the kernel that writes one promises otherwise. */
	uint64_t dec_special_mask = ~uint64_t{0};
	VecConstantSlot scratch_const[kScratchSlotCount]{};
	yaap::core::MaskFramePool mask_frame_pool;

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
