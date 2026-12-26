#pragma once

/*
 * compiler/runtime_param_binding.hpp
 *
 * Host-free AST runtime parameter and SQLValueFunction slot collector for
 * PipelineCompiler. Contains zero PostgreSQL backend headers or runtime
 * DSM/DSA dependencies.
 */

#include <cstdint>
#include <vector>

#include "expression/expr_compiler.hpp"
#include "optimizer/physical/physical_plan.hpp"

namespace pg_yaap::compiler_detail {

struct RuntimeParamCollector {
	std::vector<yaap::core::RuntimeParamSpec> specs;

	bool Bind(const yaap::Expression &expr,
	          uint32_t &out_slot_idx,
	          yaap::core::LogicalType &out_type);
};

void CollectParamsFromPlan(const yaap::PhysicalOperator *op,
                           RuntimeParamCollector &collector);

bool PlanRequiresRuntimeCompile(const yaap::PhysicalOperator *op);

}  // namespace pg_yaap::compiler_detail
