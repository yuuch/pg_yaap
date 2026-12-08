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

/*
 * Plan-time pre-compilation pass invoked from planner_hook
 * (TryBuildOptimizerPlanCpp). Populates bundle.cached_explain_text and
 * bundle.precompiled_cache (runtime param specs + precompiled expression cache).
 */
void
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle);

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
