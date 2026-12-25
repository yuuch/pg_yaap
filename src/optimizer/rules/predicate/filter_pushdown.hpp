#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <memory>
#include <vector>

namespace yaap {

class Expression;

/*
 * FilterPushdown:
 * Pure single-responsibility predicate pushdown rule. Splits conjunctions,
 * drops statically true conjuncts, merges adjacent filters, pushes join ON
 * conditions into owning children, and pushes WHERE/HAVING filters down
 * through Projection, CrossProduct, Join, Aggregate, SetOperation, Order,
 * Distinct, ExpandRows, and partitioned Window operators.
 */
class FilterPushdown : public OptimizerRule {
public:
	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	std::unique_ptr<LogicalOperator> PushIntoCrossProduct(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoProjection(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoAggregate(
		std::unique_ptr<LogicalOperator> filter_plan);
	std::unique_ptr<LogicalOperator> PushIntoSetOperation(
		std::unique_ptr<LogicalOperator> filter_plan);
	void SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions);
};

}  // namespace yaap
