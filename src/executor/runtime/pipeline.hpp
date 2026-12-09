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
#include "runtime/physical_operator.hpp"

namespace pg_yaap {
namespace pipeline {

struct Pipeline : public PgMemoryContextObject {
	PipelineId                                  id     = INVALID_PIPELINE_ID;
	PhysicalOperator                           *source = nullptr;
	PgVector<PhysicalOperator *>                ops;
	PhysicalOperator                           *sink   = nullptr;
	PgVector<std::unique_ptr<PhysicalOperator>> owned_stages;

	PhysicalOperator *OwnStage(std::unique_ptr<PhysicalOperator> op)
	{
		PhysicalOperator *raw = op.get();
		if (raw != nullptr)
			owned_stages.push_back(std::move(op));
		return raw;
	}
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
