#pragma once

#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/optimizer_rule.hpp"

#include <cstddef>
#include <memory>

namespace yaap {

/*
 * WindowRankPushdown:
 *   1. Derives LogicalWindow::rank_limit from enclosing equality/upper-bound
 *      predicates over ROW_NUMBER() or ordered RANK()/DENSE_RANK().
 *   2. Pushes unordered partitioned ROW_NUMBER() <= K caps through an
 *      underlying CROSS_PRODUCT(U, C) where U is disjoint from the partition
 *      keys and C supplies all partition keys:
 *        min(|C_g| * |U|, K) == min(min(|C_g|, K) * min(|U|, K), K).
 */
class WindowRankPushdown : public OptimizerRule {
public:
	explicit WindowRankPushdown(size_t *shared_next_table_index = nullptr) noexcept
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

	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	void TryCapCrossProductUnderUnorderedRankWindow(LogicalWindow &win);

	size_t *shared_next_table_index_ = nullptr;
	size_t local_next_table_index_ = 1;
};

}  // namespace yaap
