#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Lowers high-level algebraic relational operators into canonical physical-ready
 * logical primitives:
 *   1. 0-group, 0-aggregate bare-HAVING LogicalAggregate -> LogicalDummyScan (or
 *      dummy COUNT(*) when the input subplan may throw).
 *   2. UNION (distinct) and INTERSECT / EXCEPT [ALL] LogicalSetOperation ->
 *      UNION ALL + LogicalDistinct, null-safe SEMI/ANTI join + LogicalDistinct,
 *      or COUNT(*) multiplicity join + LogicalExpandRows.
 *   3. DISTINCT ON LogicalDistinct -> ROW_NUMBER() LogicalWindow (rank_limit=1)
 *      + LogicalFilter (rn = 1) + output-restoring LogicalProjection.
 */
void LowerAlgebraicConstructsInPlan(std::unique_ptr<LogicalOperator> &plan,
									size_t &next_table_index);

}  // namespace yaap
