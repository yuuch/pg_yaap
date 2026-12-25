#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "expression/expr_compiler.hpp"
#include "physical/physical_plan.hpp"
#include "types/external_type.hpp"

namespace pg_yaap {

struct PreCompiledPlanCache;

using RuntimePartitionPruneFn = std::vector<yaap::PartitionLeafSpec> (*)(
	uint32_t parent_relid,
	const std::vector<yaap::Expression *> &filters,
	yaap::TableIndex scan_table_index,
	const yaap::core::TypeRegistry &type_registry,
	const std::vector<yaap::PartitionLeafSpec> &in_partitions,
	const yaap::core::RuntimeValueResolver *runtime_resolver);

struct PlanCompileTimings {
	uint64_t logical_opt_ns = 0;
	uint64_t physical_plan_ns = 0;
	uint64_t physical_compile_ns = 0;
};

struct OptimizerPlanBundle {
	yaap::core::TypeRegistry type_registry;
	std::unique_ptr<yaap::PhysicalOperator> physical_plan;
	std::vector<uint32_t> relation_oids;
	std::vector<uint32_t> inval_func_oids;
	std::vector<uint32_t> acl_check_func_oids;
	std::vector<uint32_t> inval_type_oids;
	std::vector<uint32_t> inval_collation_oids;
	std::string cached_explain_text;
	std::shared_ptr<PreCompiledPlanCache> precompiled_cache;
	RuntimePartitionPruneFn runtime_partition_prune_fn = nullptr;
	PlanCompileTimings timings{};
	uint8_t compiled_numeric_mode = 0;
	bool requires_leader_only = false;
	bool transient_plan = false;
};

}  // namespace pg_yaap
