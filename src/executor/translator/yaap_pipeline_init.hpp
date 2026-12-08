#pragma once

#include <memory>
#include <string>

extern "C" {
#include "executor/execdesc.h"
}

#include "postgres/binding/optimizer_plan_bundle.hpp"
#include "runtime/physical_operator.hpp"
#include "common/query_state.hpp"

namespace pg_yaap {

/*
 * Authoritative optimizer->pipeline init/lowering entry. The optimizer-owned
 * physical plan is the only supported execution input on the YAAP path.
 */
std::unique_ptr<pg_yaap::pipeline::PhysicalOperator>
BuildPipelineFromOptimizerPlan(QueryDesc *queryDesc,
							   pg_yaap::PgYaapQueryState *state,
							   const OptimizerPlanBundle &bundle);

bool
PlanContainsRecursiveCte(const OptimizerPlanBundle &bundle);

bool
ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
							  pg_yaap::PgYaapQueryState *state,
							  const OptimizerPlanBundle &bundle,
							  const char **failure_reason);

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
