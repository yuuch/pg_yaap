#pragma once

#include "optimizer/physical/physical_plan.hpp"

namespace yaap {

/*
 * Post-generation physical plan normalization:
 * 1. Aligns PhysicalHashJoin equi-join key storage types and extracts
 *    expression / cast key pre-projections.
 * 2. Extracts PhysicalHashAggregate and PhysicalWindow pre-projections.
 * 3. Optionally performs physical column pruning across the operator tree.
 */
void CollectMaxPhysicalTableIndex(const PhysicalOperator &op, size_t &max_idx);
void NormalizePhysicalPlan(PhysicalOperator &root, bool prune_columns = true);
void PrunePhysicalColumns(PhysicalOperator &root);

}  // namespace yaap
