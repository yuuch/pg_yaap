#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>
#include <set>

namespace yaap {

/*
 * SingleJoinPlacement:
 * Pure relational-algebra placement rule for uncorrelated scalar subqueries
 * (JOIN_SINGLE):
 *  1. Hoists pure scalar LogicalProjection operators above uncorrelated
 *     JOIN_SINGLE chains when outer consumers do not reference the scalar
 *     subquery outputs.
 *  2. Pushes uncorrelated JOIN_SINGLE chains + referencing filters into the
 *     owning arm of an underlying CROSS_PRODUCT, COMPARISON_JOIN, or DELIM_JOIN
 *     whenever cardinality and exception-safety invariants permit.
 *
 * One-time gate synthesis (0-table and single-only predicates) lives in
 * OnetimeGateExtraction.
 */
class SingleJoinPlacement : public OptimizerRule {
public:
	SingleJoinPlacement() noexcept = default;

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	std::unique_ptr<LogicalOperator> Rewrite(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PlaceFilterOverSingleJoinChain(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
};

}  // namespace yaap
