#pragma once

#include <cstdint>
#include <vector>

#include "optimizer_registry.h"

#include "compiler/optimizer_plan_bundle.hpp"

namespace pg_yaap {

struct PlanCompileTimings {
	uint64_t logical_opt_ns = 0;
	uint64_t physical_plan_ns = 0;
	uint64_t physical_compile_ns = 0;
};

struct PgPlanHostMetadata {
	std::vector<uint32_t> relation_oids;
	std::vector<uint32_t> inval_func_oids;
	std::vector<uint32_t> acl_check_func_oids;
	std::vector<uint32_t> inval_type_oids;
	std::vector<uint32_t> inval_collation_oids;
	PlanCompileTimings timings{};
	uint8_t compiled_numeric_mode = 0;
	bool transient_plan = false;
};

struct RegisteredOptimizerPlan {
	OptimizerPlanBundle bundle;
	PgPlanHostMetadata host_meta;
};

RegisteredOptimizerPlan *LookupRegisteredOptimizerPlan(PlannedStmt *plannedstmt);
OptimizerPlanBundle *LookupOptimizerPlanBundle(PlannedStmt *plannedstmt);

}  // namespace pg_yaap
