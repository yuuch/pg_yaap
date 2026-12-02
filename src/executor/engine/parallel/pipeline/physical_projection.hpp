#pragma once

#include "core/data_chunk.hpp"
#include "expression/expr_executor.hpp"
#include "parallel/pipeline/physical_operator.hpp"
#include "parallel/pipeline/pipeline_descriptor.hpp"

#include <cstdint>

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

class ProjectionOperatorState final : public OperatorState {
public:
	static constexpr uint16_t kScratchSlotBase = kDataChunkMaxSlots;
	static constexpr uint16_t kScratchSlotCount = 64;

	bool initialized = false;
	bool current_input_drained = false;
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
	VecConstantSlot scratch_const[kScratchSlotCount]{};

	void ResetScratchEphemeralState() noexcept
	{
		scratch_const_mask = 0;
		for (uint16_t i = 0; i < kScratchSlotCount; ++i)
		{
			if (scratch_validity[i] != nullptr)
				scratch_validity[i]->set_all_valid();
		}
	}

	~ProjectionOperatorState() override
	{
		local_program.ClearResolvedBindings();
		if (buf_mcxt != nullptr)
		{
			MemoryContextDelete(buf_mcxt);
			buf_mcxt = nullptr;
		}
		if (scratch_mcxt != nullptr)
		{
			MemoryContextDelete(scratch_mcxt);
			scratch_mcxt = nullptr;
		}
	}
};

class PhysicalProjection final : public PhysicalOperator {
public:
	PhysicalProjection(dsa_pointer input_schema_dp,
	                   dsa_pointer output_schema_dp,
	                   yaap::core::ExprProgram program,
	                   OpDescriptor *desc = nullptr)
		: PhysicalOperator(PhysicalOperatorType::PROJECTION)
		, input_schema_dp_(input_schema_dp)
		, output_schema_dp_(output_schema_dp)
		, program_(std::move(program))
		, desc_(desc)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool IsPipelineBreaker() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }

	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;

	dsa_pointer input_schema_dp() const { return input_schema_dp_; }
	dsa_pointer output_schema_dp() const { return output_schema_dp_; }
	const yaap::core::ExprProgram &program() const { return program_; }
	OpDescriptor *desc() const { return desc_; }

private:
	dsa_pointer             input_schema_dp_;
	dsa_pointer             output_schema_dp_;
	yaap::core::ExprProgram program_;
	OpDescriptor           *desc_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
