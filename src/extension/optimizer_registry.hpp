#pragma once

#include <cstdint>
#include <memory>
#include <vector>

extern "C" {
#include "nodes/parsenodes.h"
#include "nodes/plannodes.h"
}

#include "optimizer/logical_operator.hpp"
#include "optimizer_registry.h"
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

OptimizerPlanBundle *LookupOptimizerPlanBundle(PlannedStmt *plannedstmt);

}  // namespace pg_yaap
