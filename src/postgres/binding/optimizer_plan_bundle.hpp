#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "optimizer/logical_operator.hpp"
#include "physical/physical_plan.hpp"
#include "types/external_type.hpp"

namespace pg_yaap {

struct OptimizerPlanBundle {
	yaap::core::TypeRegistry type_registry;
	std::unique_ptr<yaap::LogicalOperator> logical_plan;
	std::unique_ptr<yaap::PhysicalOperator> physical_plan;
	std::vector<uint32_t> relation_oids;
	std::vector<uint32_t> inval_func_oids;
	bool requires_leader_only = false;
};

void AppendUniquePlanOid(std::vector<uint32_t> &dst, uint32_t oid);
void CollectOptimizerPlanDeps(const yaap::PhysicalOperator *root, OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
