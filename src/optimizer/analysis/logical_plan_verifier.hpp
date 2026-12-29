#pragma once

#include "optimizer/logical_operator.hpp"

namespace yaap {

struct LogicalPlanVerifyOptions {
	bool allow_dependent_joins = false;
	bool check_types = true;
};

/*
 * Verifies structural, lexical-scope, TableIndex-uniqueness, and column-binding
 * invariants across a LogicalOperator tree. Throws InternalPlanInvariantException
 * with the failing stage/pass name on any violation.
 */
void VerifyLogicalPlan(const LogicalOperator &root,
					   const char *stage_name,
					   const LogicalPlanVerifyOptions &opts = {});

}  // namespace yaap
