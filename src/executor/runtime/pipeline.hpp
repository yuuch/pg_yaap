#pragma once

/*
 * runtime/pipeline.hpp
 *
 * Pipeline aggregate: a maximal chain of PhysicalOperators executable without
 * a blocking boundary (one source, zero or more streaming operators, one sink),
 * belonging to a MetaPipeline that owns the shared sink lifecycle.
 */

#include <cstdint>
#include <memory>
#include <utility>

#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "runtime/exec_operator.hpp"

namespace pg_yaap {
namespace pipeline {

struct SharedChannelState;

struct Pipeline : public PgMemoryContextObject {
	Pipeline() = default;
	explicit Pipeline(YaapMemoryContext mcxt)
		: ops(PgMemoryContextAllocator<ExecOperator *>(mcxt)),
		  gate_channels(PgMemoryContextAllocator<SharedChannelState *>(mcxt)),
		  owned_stages(PgMemoryContextAllocator<std::unique_ptr<ExecOperator>>(mcxt))
	{
	}

	PipelineId                              id               = INVALID_PIPELINE_ID;
	uint32_t                                meta_pipeline_id = UINT32_MAX;
	uint32_t                                max_workers      = 0;
	bool                                    exclusive_run    = false;
	ExecOperator                           *source           = nullptr;
	PgVector<ExecOperator *>                ops;
	ExecOperator                           *sink             = nullptr;
	PgVector<SharedChannelState *>          gate_channels;
	PgVector<std::unique_ptr<ExecOperator>> owned_stages;

	ExecOperator *OwnStage(std::unique_ptr<ExecOperator> op)
	{
		ExecOperator *raw = op.get();
		if (raw != nullptr)
			owned_stages.push_back(std::move(op));
		return raw;
	}
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
