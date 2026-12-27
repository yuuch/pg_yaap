#pragma once

#include <memory>
#include <string>

#include "physical/physical_plan.hpp"

namespace pg_yaap {

struct PreCompiledPlanCache;

struct OptimizerPlanBundle {
	yaap::PhysicalPlan physical_plan;
	std::string cached_explain_text;
	std::shared_ptr<PreCompiledPlanCache> precompiled_cache;
	bool requires_leader_only = false;
};

}  // namespace pg_yaap
