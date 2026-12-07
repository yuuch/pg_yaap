#pragma once

extern "C" {
#include "postgres.h"
#include "port/atomics.h"
#include "utils/dsa.h"
}

#include <cstdint>
#include <memory>

#include "runtime/physical_operator.hpp"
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
	LimitSharedPayload *shared_payload = nullptr;
};

class PhysicalLimit final : public PhysicalOperator {
public:
	PhysicalLimit(uint64_t limit_count,
	              uint64_t limit_offset,
	              dsa_pointer shared_payload_dp = InvalidDsaPointer,
	              OpDescriptor *desc = nullptr,
	              bool has_limit = true)
		: PhysicalOperator(PhysicalOperatorType::LIMIT)
		, limit_count_(limit_count)
		, limit_offset_(limit_offset)
		, has_limit_(has_limit)
		, shared_payload_dp_(shared_payload_dp)
		, desc_(desc)
	{}

	bool IsSource() const override { return false; }
	bool IsSink() const override { return false; }
	bool IsPipelineBreaker() const override { return false; }
	bool SupportsInPlace() const override { return true; }
	bool AcceptsEncodedVectors() const override { return true; }

	void InitializeSharedOperatorState(ExecCtx &ctx) override;
	std::unique_ptr<OperatorState> GetOperatorState(ExecCtx &ctx) override;
	OperatorResultType Execute(ExecCtx &ctx, PipelineChunk &in, PipelineChunk &out, OperatorState &state) override;
	OperatorResultType ExecuteInPlace(ExecCtx &ctx, PipelineChunk &chunk, OperatorState &state) override;
	void ReleaseAtQueryEnd(ExecCtx &ctx) override;

	uint64_t limit_count() const { return limit_count_; }
	uint64_t limit_offset() const { return limit_offset_; }
	bool has_limit() const { return has_limit_; }
	dsa_pointer shared_payload_dp() const { return shared_payload_dp_; }
	OpDescriptor *desc() const { return desc_; }
	const PgVector<OpDescriptor *> &descs() const { return desc_list_; }
	void AttachDescriptor(OpDescriptor *desc) { desc_ = desc; desc_list_.push_back(desc); }

private:
	uint64_t limit_count_;
	uint64_t limit_offset_;
	bool has_limit_;
	dsa_pointer shared_payload_dp_;
	OpDescriptor *desc_;
	PgVector<OpDescriptor *> desc_list_;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
