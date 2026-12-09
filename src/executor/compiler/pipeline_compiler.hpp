#pragma once

#include <string>

extern "C" {
#include "executor/execdesc.h"
}

#include "common/query_state.hpp"
#include "plan/compiled_plan_arena.hpp"
#include "postgres/binding/optimizer_plan_bundle.hpp"

namespace pg_yaap {

/*
 * Direct optimizer->CompiledPhysicalPlan compiler entry. Consumes YAAP's
 * optimizer-owned PhysicalOperator tree and emits a 64B-aligned relocatable
 * FrozenCompiledPlan without constructing any intermediate runtime operator
 * tree.
 */
yaap::core::FrozenCompiledPlan
CompileOptimizerPlan(QueryDesc *queryDesc,
                     pg_yaap::PgYaapQueryState *state,
                     const OptimizerPlanBundle &bundle,
                     std::string *out_failure_reason = nullptr);

/*
 * Plan-time pre-compilation pass invoked from planner_hook
 * (TryBuildOptimizerPlanCpp). Populates bundle.cached_explain_text and
 * bundle.precompiled_cache (runtime param specs + precompiled expression cache).
 */
bool
PreCompileOptimizerPlan(OptimizerPlanBundle &bundle,
                        std::string *out_failure_reason = nullptr);

std::string
DescribeOptimizerPlan(const OptimizerPlanBundle &bundle);

}  // namespace pg_yaap
