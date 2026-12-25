#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

/*
 * Post-generation physical plan normalization:
 * 1. Aligns PhysicalHashJoin equi-join key storage types and extracts
 *    expression / cast key pre-projections.
 * 2. Extracts PhysicalHashAggregate and PhysicalWindow pre-projections.
 * 3. Performs physical column pruning across the operator tree.
 */
void NormalizePhysicalPlan(PhysicalOperator &root);
void PrunePhysicalColumns(PhysicalOperator &root);

}  // namespace yaap
