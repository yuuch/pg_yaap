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
 * OnetimeGateExtraction:
 * Dedicated single-responsibility pass that extracts 0-table pseudoconstant
 * predicates and uncorrelated JOIN_SINGLE-only predicates into an explicit
 * 1-row LogicalDummyScan gate (coupled via LogicalCrossProduct) so they are
 * evaluated at most once ahead of the base relation.
 */
class OnetimeGateExtraction : public OptimizerRule {
public:
	explicit OnetimeGateExtraction(size_t *shared_next_table_index = nullptr) noexcept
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
	std::unique_ptr<LogicalOperator> ExtractFromFilterOverProjection(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> ExtractFromFilterOverSingleJoinChain(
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
