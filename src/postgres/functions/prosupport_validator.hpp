#pragma once

#include "expression/expression.hpp"

namespace yaap::postgres {

/*
 * Post-optimization read-only validator: runs PostgreSQL's SupportRequestSimplify
 * callback for a bound HOST_ADAPTER function (if registered in pg_proc.prosupport)
 * inside a short-lived scratch MemoryContext and ResourceOwner solely to detect
 * invalid constant arguments (e.g. out-of-range typmod) and delegate to PostgreSQL.
 * Never rewrites or returns PG AST nodes.
 */
bool VerifyBoundFuncProsupportSimplify(const yaap::BoundFunctionExpression &fn);

}  // namespace yaap::postgres
