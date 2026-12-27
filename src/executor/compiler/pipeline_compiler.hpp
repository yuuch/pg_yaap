#pragma once

/*
 * compiler/pipeline_compiler.hpp
 *
 * Direct PhysicalOperator -> FrozenCompiledPlan compiler interface.
 * Strictly free of host executor descriptors and runtime DSM/DSA handles.
 */

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "compiler/optimizer_plan_bundle.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/plan/operator_descriptor.hpp"

namespace pg_yaap {

struct ExternalCteSpool {
	pipeline::TupleDataLayoutSpec       layout{};
	uint64_t                            payload_dp = 0;
	uint64_t                            external_key = 0;
	std::vector<pipeline::ColumnSchema> output_schema;
	uint32_t                            estimated_groups = 0;
};

yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(const OptimizerPlanBundle &bundle,
                     bool force_leader_only,
                     const yaap::core::RuntimeValueResolver *runtime_resolver,
                     std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
                     std::string *out_failure_reason = nullptr);

yaap::core::FrozenCompiledPlan
CompileOptimizerPlanWithExternalCtes(
    const OptimizerPlanBundle &bundle,
    bool force_leader_only,
    const yaap::core::RuntimeValueResolver *runtime_resolver,
    const std::map<size_t, ExternalCteSpool> *external_ctes,
    std::vector<yaap::core::RuntimeParamSpec> &out_param_specs,
    std::string *out_failure_reason = nullptr);

bool
PreCompileOptimizerPlan(
	OptimizerPlanBundle &bundle,
	std::string *out_failure_reason = nullptr,
	yaap::core::ChunkMemoryResource plan_cache_res =
		yaap::core::ChunkMemoryResource::FromOps(
			&yaap::core::DefaultChunkAllocatorOps(), nullptr));

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
