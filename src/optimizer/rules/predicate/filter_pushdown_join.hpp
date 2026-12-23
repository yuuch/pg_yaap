#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

/*
 * Stateless join-pushdown helper interface shared between filter_pushdown.cpp
 * and filter_pushdown_join.cpp. Keeps FilterPushdown re-entrant by threading
 * ancestor-referenced table sets explicitly instead of mutating rule fields.
 */
class FilterPushdownJoinContext {
public:
	virtual ~FilterPushdownJoinContext() = default;
	virtual TableIndex AllocTableIndex() noexcept = 0;
	virtual std::unique_ptr<LogicalOperator> OptimizeSubplan(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables) = 0;
	virtual std::unique_ptr<LogicalOperator> RewriteSubplan(
		std::unique_ptr<LogicalOperator> plan,
		const std::set<size_t> &ancestor_tables) = 0;
	virtual std::unique_ptr<LogicalOperator> PushIntoCrossProductSubplan(
		std::unique_ptr<LogicalOperator> filter_plan,
		const std::set<size_t> &ancestor_tables) = 0;
};

void SplitFiltersByChildTables(
	std::vector<std::unique_ptr<Expression>> &expressions,
	const std::set<size_t> &left_tables,
	const std::set<size_t> &right_tables,
	bool route_non_left_to_right,
	std::vector<std::unique_ptr<Expression>> &keep_filters,
	std::vector<std::unique_ptr<Expression>> &left_filters,
	std::vector<std::unique_ptr<Expression>> &right_filters);

std::unique_ptr<LogicalOperator> PushJoinConditionFilters(
	FilterPushdownJoinContext &ctx,
	std::unique_ptr<LogicalOperator> join_plan,
	const std::set<size_t> &ancestor_tables);

std::unique_ptr<LogicalOperator> PushFilterIntoComparisonJoin(
	FilterPushdownJoinContext &ctx,
	std::unique_ptr<LogicalOperator> filter_plan,
	const std::set<size_t> &ancestor_tables);

}  // namespace yaap
