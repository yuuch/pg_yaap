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

	enum class ScratchConstKind : uint8_t {
		NONE = 0,
		INT32 = 1,
		INT64 = 2,
		WIDE128 = 3,
		DOUBLE = 4,
		STRING = 5,
	};

	bool initialized = false;
	bool current_input_drained = false;
	MemoryContext scratch_mcxt = nullptr;
	MemoryContext buf_mcxt = nullptr;
	yaap::core::ExprProgram local_program;

	int32_t *scratch_i32[kScratchSlotCount]{};
	int64_t *scratch_i64[kScratchSlotCount]{};
	double *scratch_f64[kScratchSlotCount]{};
	yaap::core::EvalStringRef *scratch_str[kScratchSlotCount]{};
	uint8_t *scratch_nulls[kScratchSlotCount]{};
	yaap::core::NumericWideInt *scratch_wide[kScratchSlotCount]{};

	uint64_t scratch_const_mask = 0;
	uint64_t scratch_wide_mask = 0;
	ScratchConstKind scratch_const_kind[kScratchSlotCount]{};
	bool scratch_const_is_null[kScratchSlotCount]{};
	int32_t scratch_const_i32[kScratchSlotCount]{};
	int64_t scratch_const_i64[kScratchSlotCount]{};
	yaap::core::NumericWideInt scratch_const_wide[kScratchSlotCount]{};
	double scratch_const_f64[kScratchSlotCount]{};
	yaap::core::EvalStringRef scratch_const_str[kScratchSlotCount]{};

	void ResetScratchEphemeralState() noexcept
	{
		scratch_const_mask = 0;
		scratch_wide_mask = 0;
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
