#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>

#include "runtime/exec_operator.hpp"
#include "runtime/pipeline_descriptor.hpp"

namespace pg_yaap {
namespace pipeline {

struct OpDescriptor;

struct LimitSharedPayload
{
	pg_atomic_uint64 claimed_rows;
};

class LimitOperatorState final : public OperatorState {
public:
	bool current_input_drained = false;
	bool has_limit = true;
	uint64_t limit_count = 0;
	uint64_t limit_offset = 0;
	LimitSharedPayload *shared_payload = nullptr;
};

class ExecLimit final : public ExecOperator {
public:
	ExecLimit(uint64_t limit_count,
	              uint64_t limit_offset,
	              dsa_pointer shared_payload_dp = InvalidDsaPointer,
	              LimitMode limit_mode = LimitMode::STATIC,
	              uint16_t limit_param_slot = UINT16_MAX,
	              uint16_t offset_param_slot = UINT16_MAX)
		: ExecOperator(ExecOperatorType::LIMIT)
		, limit_count_(limit_count)
		, limit_offset_(limit_offset)
		, limit_param_slot_(limit_param_slot)
		, offset_param_slot_(offset_param_slot)
		, limit_mode_(limit_mode)
		, shared_payload_dp_(shared_payload_dp)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }
	bool EmitsEarlySaturationOnFinish() const override { return true; }
	bool CanShortCircuitBeforeSource() const override
	{
		return limit_mode_ == LimitMode::STATIC && limit_count_ == 0;
	}

	void InitializeSharedOperatorState(ExecCtx &ctx) override;
	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;
	void ReleaseAtQueryEnd(ExecCtx &ctx) override;

	uint64_t limit_count() const { return limit_count_; }
	uint64_t limit_offset() const { return limit_offset_; }
	uint16_t limit_param_slot() const { return limit_param_slot_; }
	uint16_t offset_param_slot() const { return offset_param_slot_; }
	LimitMode limit_mode() const { return limit_mode_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }

private:
	uint64_t limit_count_;
	uint64_t limit_offset_;
	uint16_t limit_param_slot_;
	uint16_t offset_param_slot_;
	LimitMode limit_mode_;
	dsa_pointer shared_payload_dp_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
