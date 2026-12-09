#pragma once

/*
 * runtime/pipeline.hpp
 *
 * Pipeline aggregate: a maximal chain of PhysicalOperators executable without
 * a blocking boundary (one source, zero or more streaming operators, one sink).
 * Reconstructed stage operators are owned by `owned_stages` so their virtual
 * destructors execute deterministically before the owning MemoryContext is
 * reset or deleted.
 */

#include <cstdint>
#include <memory>
#include <utility>

#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "runtime/exec_operator.hpp"

namespace pg_yaap {
namespace pipeline {

struct Pipeline : public PgMemoryContextObject {
	PipelineId                                  id     = INVALID_PIPELINE_ID;
	ExecOperator                           *source = nullptr;
	PgVector<ExecOperator *>                ops;
	ExecOperator                           *sink   = nullptr;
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
