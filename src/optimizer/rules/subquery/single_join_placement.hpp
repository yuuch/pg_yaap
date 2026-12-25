#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

class Expression;

/*
 * SingleJoinPlacement:
 * Dedicated single-responsibility pass for scalar subquery (JOIN_SINGLE) and
 * zero-table One-Time Gate operator placement:
 *  1. Extracts 0-table and uncorrelated JOIN_SINGLE-only predicates into an
 *     explicit 1-row LogicalDummyScan gate so they evaluate once ahead of the
 *     base relation.
 *  2. Hoists pure scalar LogicalProjection operators above uncorrelated
 *     JOIN_SINGLE chains when outer consumers do not reference the scalar
 *     subquery outputs.
 *  3. Pushes uncorrelated JOIN_SINGLE chains + referencing filters into the
 *     owning arm of an underlying CROSS_PRODUCT, COMPARISON_JOIN, or DELIM_JOIN
 *     whenever cardinality and exception-safety invariants permit.
 */
class SingleJoinPlacement : public OptimizerRule {
public:
	explicit SingleJoinPlacement(size_t *shared_next_table_index = nullptr) noexcept
		: shared_next_table_index_(shared_next_table_index)
	{
	}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;

private:
	TableIndex AllocTableIndex() noexcept
	{
		size_t &counter =
			shared_next_table_index_ ? *shared_next_table_index_ : local_next_table_index_;
		return TableIndex{counter++};
	}

	std::unique_ptr<LogicalOperator> Rewrite(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PlaceFilterOverProjection(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PlaceFilterOverSingleJoinChain(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> AttachDummyOnetimeGate(
		std::unique_ptr<LogicalOperator> base_plan,
		std::vector<std::unique_ptr<LogicalOperator>> extracted_singles,
		std::vector<std::unique_ptr<Expression>> gate_filters,
		const std::set<size_t> &gate_ancestors);

	size_t *shared_next_table_index_ = nullptr;
	size_t local_next_table_index_ = 1;
};

}  // namespace yaap
