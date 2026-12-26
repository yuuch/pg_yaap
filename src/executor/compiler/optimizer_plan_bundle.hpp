#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "expression/expr_compiler.hpp"
#include "physical/physical_plan.hpp"

namespace pg_yaap {

struct PreCompiledPlanCache;

using RuntimePartitionPruneFn = std::vector<yaap::PartitionLeafSpec> (*)(
	uint32_t parent_relid,
	const std::vector<yaap::Expression *> &filters,
	yaap::TableIndex scan_table_index,
	const yaap::core::TypeRegistry &type_registry,
	const std::vector<yaap::PartitionLeafSpec> &in_partitions,
	const yaap::core::RuntimeValueResolver *runtime_resolver);

struct OptimizerPlanBundle {
	yaap::PhysicalPlan physical_plan;
	std::string cached_explain_text;
	std::shared_ptr<PreCompiledPlanCache> precompiled_cache;
	RuntimePartitionPruneFn runtime_partition_prune_fn = nullptr;
	bool requires_leader_only = false;
};

}  // namespace pg_yaap
