#pragma once

#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>

namespace yaap {

/*
 * First-class algebraic optimization pass for SEMI / ANTI / MARK joins:
 * - Strips redundant LIMIT / DISTINCT under duplicate-insensitive right children.
 * - Folds statically empty non-throwing SEMI / ANTI right subtrees.
 * - Bounds unused uncorrelated duplicate-insensitive branches with LIMIT 1.
 */
class SemiJoinSimplification : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan,
											  bool &changed) override;
};

}  // namespace yaap
