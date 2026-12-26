#pragma once

/*
 * postgres/extension/runtime_param_publisher.hpp
 *
 * Host-side runtime parameter and SQLValueFunction evaluation + DSA table
 * publication for compiled YAAP plans. Kept strictly in src/postgres/extension/
 * so src/executor/compiler/ stays free of PostgreSQL EState, QueryDesc,
 * ParamListInfo, and DSM/DSA attachment internals.
 */

extern "C" {
#include "postgres.h"
#include "executor/execdesc.h"
}

#include <vector>

#include "common/query_state.hpp"
#include "expression/expr_compiler.hpp"
#include "types/external_type.hpp"
#include "types/value.hpp"

namespace pg_yaap {

bool EvalOptimizerRuntimeExpr(QueryDesc *queryDesc,
                              const yaap::core::TypeRegistry &reg,
                              const yaap::Expression &expr,
                              yaap::core::Value &out_val);

bool BindAndPublishRuntimeParams(QueryDesc *queryDesc,
                                 PgYaapQueryState *state,
                                 const yaap::core::TypeRegistry &reg,
                                 const std::vector<yaap::core::RuntimeParamSpec> &specs);

}  // namespace pg_yaap
