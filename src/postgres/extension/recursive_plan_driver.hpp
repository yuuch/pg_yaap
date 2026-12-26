#pragma once

/*
 * postgres/extension/recursive_plan_driver.hpp
 *
 * Host-level orchestrator that bridges WITH RECURSIVE OptimizerPlanBundles,
 * host runtime parameter evaluation/publication, PipelineCompiler branch
 * compilation, and runtime/recursive/ multi-epoch execution.
 */

extern "C" {
#include "postgres.h"
#include "executor/execdesc.h"
}

#include "common/query_state.hpp"
#include "compiler/optimizer_plan_bundle.hpp"

namespace pg_yaap {

bool ExecuteRecursiveOptimizerPlan(QueryDesc *queryDesc,
                                   PgYaapQueryState *state,
                                   const OptimizerPlanBundle &bundle,
                                   const char **failure_reason);

}  // namespace pg_yaap
