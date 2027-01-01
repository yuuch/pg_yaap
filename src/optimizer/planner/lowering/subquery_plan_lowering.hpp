#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Lowers BoundSubqueryExpression and BoundLetExpression nodes across the entire
 * logical plan tree into explicit dependent/uncorrelated LogicalComparisonJoins
 * (SEMI, ANTI, MARK, SINGLE), array_agg wrappers, and branch-short-circuit guards.
 */
void LowerSubqueriesInPlan(std::unique_ptr<LogicalOperator> &plan,
						   size_t &next_table_index);

}  // namespace yaap
