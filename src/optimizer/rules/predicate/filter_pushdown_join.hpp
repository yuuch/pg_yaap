#pragma once

#include "optimizer/logical_operator.hpp"

#include <memory>

namespace yaap {

class FilterPushdownJoinContext {
public:
	virtual ~FilterPushdownJoinContext() = default;
	virtual std::unique_ptr<LogicalOperator> RewriteSubplan(
		std::unique_ptr<LogicalOperator> plan) = 0;
};

std::unique_ptr<LogicalOperator> PushJoinConditionFilters(
	FilterPushdownJoinContext &ctx,
	std::unique_ptr<LogicalOperator> join_plan);

std::unique_ptr<LogicalOperator> PushFilterIntoComparisonJoin(
	FilterPushdownJoinContext &ctx,
	std::unique_ptr<LogicalOperator> filter_plan);

}  // namespace yaap
