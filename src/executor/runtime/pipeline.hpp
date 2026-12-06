#pragma once

/*
 * runtime/pipeline.hpp
 *
 * Pipeline aggregate: a maximal chain of PhysicalOperators executable without
 * a blocking boundary (one source, zero or more streaming operators, one sink).
 * Pipelines are built by MetaPipeline::Build at IsPipelineBreaker boundaries;
 * `depends_on` forms the inter-pipeline DAG.
 *
 * All PhysicalOperator* references here are non-owning views into the tree
 * owned by the MetaPipelineBundle (see meta_pipeline.hpp).
 */

#include <cstdint>

#include "common/memory.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

class PhysicalOperator;

struct Pipeline : public PgMemoryContextObject {
	PipelineId                       id          = INVALID_PIPELINE_ID;
	PhysicalOperator                *source      = nullptr;
	PgVector<PhysicalOperator *>     ops;
	PhysicalOperator                *sink        = nullptr;
	PgVector<PipelineId>             depends_on;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
