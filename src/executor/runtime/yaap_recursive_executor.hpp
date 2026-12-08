#pragma once

extern "C" {
#include "executor/execdesc.h"
}

#include "postgres/binding/optimizer_plan_bundle.hpp"
#include "common/query_state.hpp"

namespace pg_yaap {

bool
PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle);

bool
ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
							  pg_yaap::PgYaapQueryState *state,
							  const OptimizerPlanBundle &bundle,
							  const char **failure_reason);

}  // namespace pg_yaap
