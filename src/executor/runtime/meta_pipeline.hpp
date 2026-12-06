#pragma once

/*
 * runtime/meta_pipeline.hpp
 *
 * MetaPipeline: slices a PhysicalOperator tree into a DAG of Pipelines at
 * IsPipelineBreaker() boundaries.
 *
 * Ownership model:
 *   - MetaPipelineBundle owns the PhysicalOperator tree (root unique_ptr)
 *     AND the unique_ptr<Pipeline> vector for the query runtime lifetime.
 *   - Pipeline references PhysicalOperator* as non-owning views into the
 *     tree owned by the bundle.
 *   - depends_on[i] is the list of Pipeline ids whose sink must Finalize
 *     before pipeline i may Run. The first build slot (id 0) is always the
 *     leaf-most producer pipeline (deepest sink).
 */

#include <memory>

#include "common/memory.hpp"
#include "runtime/pipeline.hpp"
#include "common/pipeline_types.hpp"

namespace pg_yaap {
namespace pipeline {

class PhysicalOperator;

struct MetaPipelineBundle : public PgMemoryContextObject {
	std::unique_ptr<PhysicalOperator>  root;
	PgVector<std::unique_ptr<Pipeline>> pipelines;
};

class MetaPipeline {
public:
	static std::unique_ptr<MetaPipelineBundle>
	Build(std::unique_ptr<PhysicalOperator> root);

	/*
	 * Mutator API used by PhysicalOperator::BuildPipelines. Concrete
	 * pipeline breakers (joins, CTEs, etc.) use these to wire child
	 * pipelines while keeping MetaPipelineBundle as the single owner.
	 */
	Pipeline &CreatePipeline();
	Pipeline &CreateChildPipeline(Pipeline &parent, PhysicalOperator &sink);
	void      AddOperator(Pipeline &p, PhysicalOperator &op);
	void      SetSource  (Pipeline &p, PhysicalOperator &source);
	void      SetSink    (Pipeline &p, PhysicalOperator &sink);

	MetaPipelineBundle &bundle() { return *bundle_; }

private:
	MetaPipeline() : bundle_(std::make_unique<MetaPipelineBundle>()) {}

	std::unique_ptr<MetaPipelineBundle>  bundle_;
	PipelineId                           next_id_ = 0;
};

}  /* namespace pipeline */
}  /* namespace pg_yaap */
