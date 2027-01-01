#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * Expands LogicalAggregate nodes with GROUPING SETS / ROLLUP / CUBE / GROUPING()
 * into either a chained ROLLUP MaterializedCTE hierarchy or a single-scan
 * MaterializedCTE + UNION ALL tree, remapping parent ColumnBindings cleanly.
 */
void LowerGroupingSetsInPlan(std::unique_ptr<LogicalOperator> &plan,
							 size_t &next_table_index);

}  // namespace yaap
