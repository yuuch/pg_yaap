#pragma once

#include "optimizer/logical_operator.hpp"

namespace yaap {

void ForceSubtreeScansEmpty(LogicalOperator *op,
							bool preserve_limit_barrier = false,
							bool clear_onetime_gates = false);
void ForceSubtreeScansEmptyIfSafe(LogicalOperator *op);
void PropagateEmptySubtreesIfSafe(LogicalOperator *op);

}  // namespace yaap
