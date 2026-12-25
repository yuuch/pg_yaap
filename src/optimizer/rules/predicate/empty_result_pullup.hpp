#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>

namespace yaap {

/*
 * EmptyResultPullup:
 * Single-responsibility pass for static contradiction & empty-subtree pruning:
 *  1. Collapses contradictory filter conjunctions (e.g. x < x, a = 1 AND a = 2,
 *     constant FALSE / NULL) and zeroes safe non-throwing subtrees.
 *  2. Eliminates statically false UNION ALL branches into a single-branch
 *     LogicalProjection preserving the SetOp's output TableIndex.
 *  3. Propagates static emptiness across CROSS_PRODUCT and JOIN operators.
 */
class EmptyResultPullup : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;
};

}  // namespace yaap
