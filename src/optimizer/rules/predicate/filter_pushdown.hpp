#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

class Expression;

class FilterPushdown : public OptimizerRule {
public:
	explicit FilterPushdown(size_t *shared_next_table_index = nullptr) noexcept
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

	std::unique_ptr<LogicalOperator> OptimizeSubplan(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> Rewrite(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PushIntoCrossProduct(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PushIntoProjection(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PushIntoAggregate(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	std::unique_ptr<LogicalOperator> PushIntoSetOperation(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables);
	void CheckMarkToSemi(LogicalOperator *plan, std::set<size_t> table_bindings);
	void SplitConjunctions(std::vector<std::unique_ptr<Expression>> &expressions);

	size_t *shared_next_table_index_ = nullptr;
	size_t local_next_table_index_ = 1;
};

}  // namespace yaap
